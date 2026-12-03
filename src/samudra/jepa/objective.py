# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Training objective of the pure JEPA over free-rollout windows."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.utils.checkpoint
from torch.nn import functional as F

from samudra.jepa.config import PureJEPATrainConfig
from samudra.jepa.data import HFDS, SO, STEP_SECONDS, THETAO, Cache
from samudra.jepa.model import Forcing, PureJEPA, State


@dataclass
class ContentScales:
    """(19,) temporal std over training frames of each level's global heat / salt content."""

    heat: torch.Tensor
    salt: torch.Tensor

    @classmethod
    def from_cache(cls, cache: Cache, model: PureJEPA) -> "ContentScales":
        frames = cache.train_indices[::7]
        scales = []
        for coef, levels in ((model.heat_coef, THETAO), (model.salt_coef, SO)):
            c = coef.double().cpu().numpy()
            content = np.stack(
                [
                    (np.asarray(cache.anchors[t, levels], dtype=np.float64) * c).sum(
                        (-2, -1)
                    )
                    for t in frames
                ]
            )
            scales.append(
                torch.tensor(
                    content.std(0), dtype=torch.float32, device=coef.device
                ).clamp_min(1e-6)
            )
        return cls(*scales)


def encoder_vicreg(
    model: PureJEPA, frames: torch.Tensor, gamma: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """VICReg on the ONLINE encoder's latents of true frames at different dates.

    Per ocean pixel and channel the std across samples must reach ``gamma``; the
    channel covariance of the sample anomalies is pushed to be diagonal. Keeps the
    representation informative instead of merely predictable.

    Returns:
        The variance loss, the covariance loss and the mean std.
    """
    z = model.encoder(frames).float()
    ocean = model.weight[0] > 0
    anom = (z - z.mean(0, keepdim=True))[:, :, ocean]  # (n, c, pixels)
    std = torch.sqrt(anom.square().mean(0) + 1e-4)
    variance = F.relu(gamma - std).mean()
    feat = anom.permute(0, 2, 1).reshape(-1, z.shape[1])[::7]
    cov = feat.T @ feat / max(len(feat) - 1, 1)
    off = cov - torch.diag_embed(torch.diagonal(cov))
    return variance, off.square().sum() / z.shape[1], std.mean()


def _cat(state: State, other: State) -> State:
    """Stack two latent states along the batch."""
    return (
        torch.cat((state[0], other[0].to(state[0].dtype))),
        torch.cat((state[1], other[1].to(state[1].dtype))),
    )


def _toward_zero(x: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(x, torch.zeros_like(x))


def objective(
    model: PureJEPA,
    a: torch.Tensor,
    f: torch.Tensor,
    phase: torch.Tensor,
    cfg: PureJEPATrainConfig,
    scales: ContentScales | None = None,
    replay_state: State | None = None,
    keep_step: int | None = None,
) -> tuple[torch.Tensor, dict[str, float], State | None]:
    """Loss over a batch of free-rollout windows.

    The first ``b - len(replay_state)`` rows start from truth (frames 0 and 1);
    the rest start from the given detached latent states.

    Args:
        model: The model being trained.
        a: (b, steps + 2, 77, H, W) anomaly fields; two initial frames, then targets.
        f: (b, steps + 2, 3, H, W) forcing of the same frames.
        phase: (b, steps + 2) pentad of the year of the same frames.
        cfg: Loss weights and rollout options.
        scales: Needed by the layer heat/salt terms.
        replay_state: Latent states the last rows of the batch start from.
        keep_step: Number of steps after which the replay rows' state is returned.

    Returns:
        The total loss, its parts as floats, and the detached state of the replay
        rows after ``keep_step`` steps (None without replay rows).
    """
    lw = cfg.loss
    hr = lw.heat_response
    physics = bool(lw.layer_heat or lw.layer_salt or (hr and hr.weight))
    if (lw.layer_heat or lw.layer_salt) and scales is None:
        raise ValueError("layer heat/salt losses need ContentScales")
    nr = 0 if replay_state is None else replay_state[0].shape[0]
    b = a.shape[0]
    nt = b - nr
    steps = a.shape[1] - 2
    if replay_state is None:
        state = model.initialize(a[:, 0], a[:, 1])
    elif nt:
        state = _cat(model.initialize(a[:nt, 0], a[:nt, 1]), replay_state)
    else:
        state = replay_state
    with torch.no_grad():
        frames = a[:, 2:].flatten(0, 1)
        targets = torch.cat([model.teacher(x) for x in frames.split(16)]).unflatten(
            0, a[:, 2:].shape[:2]
        )
        # one-step change of the teacher latent, the unit of the normalized latent loss
        previous = torch.cat((model.teacher(a[:, 1])[:, None], targets[:, :-1]), 1)
        unit = (
            model.area_mean((targets - previous).flatten(0, 1).float().square())
            .mean()
            .clamp_min(1e-8)
        )

    # heat response: the first `npert` truth rows run again with hfds + dF on every wet cell
    npert = hr.rows if hr and hr.weight else 0
    if npert > nt:
        raise ValueError(
            f"heat_response.rows={npert} exceeds the {nt} truth windows of the batch"
        )
    if npert:
        assert hr is not None
        mag = (
            torch.rand(npert, device=a.device) * (hr.max_w_m2 - hr.min_w_m2)
            + hr.min_w_m2
        )
        dF = mag * torch.where(torch.rand(npert, device=a.device) < 0.5, -1.0, 1.0)
        bump = torch.zeros_like(f[:npert])
        bump[:, :, HFDS] = (dF / model.hfds_std)[:, None, None, None] * (
            model.surface_area > 0
        )
        state = _cat(state, (state[0][:npert], state[1][:npert]))
        f, phase = torch.cat((f, f[:npert] + bump)), torch.cat((phase, phase[:npert]))
        # ZJ per step per W/m2
        per_step = float(model.surface_area.sum()) * STEP_SECONDS * 1e-21

    zero = torch.zeros((), device=a.device)
    losses = dict(latent=zero, layer_heat=zero, layer_salt=zero, heat_response=zero)
    decoded_error = zero
    gain = float("nan")
    kept = None

    def one_step(
        state: State, forcing: Forcing, phase: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # predict and (for physics terms) decode inside one checkpoint, so no
        # per-step decoder activations are kept for the backward pass
        z = model.predict(state, forcing, phase)
        return (z, model.decode(z, frozen=True)) if physics else (z, None)

    for k in range(steps):
        forcing = (f[:, k], f[:, k + 1], f[:, k + 2])
        if cfg.checkpoint_steps and torch.is_grad_enabled():
            z_all, p_all = torch.utils.checkpoint.checkpoint(
                one_step, state, forcing, phase[:, k + 2], use_reentrant=False
            )
        else:
            z_all, p_all = one_step(state, forcing, phase[:, k + 2])
        z, target = z_all[:b], a[:, k + 2]
        if lw.latent_metric == "normalized_mse":
            losses["latent"] = (
                losses["latent"]
                + model.area_mean((z - targets[:, k]).float().square()).mean() / unit
            )
        else:
            losses["latent"] = losses["latent"] + F.smooth_l1_loss(z, targets[:, k])
        if p_all is not None:
            p = p_all[:b]
            if lw.layer_heat or lw.layer_salt:
                assert scales is not None
                heat_error = (model.heat_coef * (p[:, THETAO] - target[:, THETAO])).sum(
                    (-2, -1)
                ) / scales.heat
                salt_error = (model.salt_coef * (p[:, SO] - target[:, SO])).sum(
                    (-2, -1)
                ) / scales.salt
                losses["layer_heat"] = losses["layer_heat"] + _toward_zero(heat_error)
                losses["layer_salt"] = losses["layer_salt"] + _toward_zero(salt_error)
            if npert:
                assert hr is not None
                # decoded heat anomaly, ZJ
                heat = (model.heat_coef * p_all[:, THETAO].float()).sum((1, 2, 3))
                response = heat[b:] - heat[:npert]
                expected = dF * (k + 1) * per_step
                losses["heat_response"] = losses["heat_response"] + _toward_zero(
                    (response - expected) / (hr.max_w_m2 * (k + 1) * per_step)
                )
                if k == steps - 1:
                    gain = float((response / expected).mean().detach())
        else:
            with torch.no_grad():
                p = model.decode(z)
        with torch.no_grad():
            decoded_error = decoded_error + model.field_error(p.float(), target.float())
        state = model.advance(state, z_all)
        if keep_step is not None and k + 1 == keep_step and nr:
            kept = (state[0][nt:b].detach().float(), state[1][nt:b].detach().float())
    losses = {k: v / steps for k, v in losses.items()}

    # readout: decoder trained on DETACHED teacher latents of true frames only
    every = lw.sample_every
    losses["readout"] = model.field_error(
        model.decoder(targets[:, ::every].flatten(0, 1)), a[:, 2::every].flatten(0, 1)
    )
    losses["vicreg_variance"], losses["vicreg_covariance"], latent_std = encoder_vicreg(
        model, a[:, 1::every].flatten(0, 1), lw.vicreg_std_target
    )
    weights = dict(
        latent=lw.latent,
        readout=lw.readout,
        vicreg_variance=lw.vicreg_variance,
        vicreg_covariance=lw.vicreg_covariance,
        layer_heat=lw.layer_heat,
        layer_salt=lw.layer_salt,
        heat_response=hr.weight if hr else 0.0,
    )
    total = sum((w * losses[k] for k, w in weights.items() if w), zero)
    parts = {k: float(v.detach()) for k, v in losses.items()}
    parts.update(
        decoded_error=float(decoded_error) / steps,
        latent_std=float(latent_std.detach()),
        heat_gain=gain,
    )
    return total, parts, kept
