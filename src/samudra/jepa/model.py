# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Pure JEPA ocean emulator at native 1 degree.

The rollout lives in the latent only:

* an encoder maps the 77 anomaly fields of a frame to a latent map
  (``latent_channels`` x H x W); an EMA copy of it (the teacher) produces the
  targets;
* the predictor (a 3-level U-Net at 1, 2 and 4 degrees with a dilated 4-degree
  core) sees the two latest latents, forcing at t-2, t-1 and t, geography and
  calendar (never the fields) and returns a residual latent update;
* a readout decoder maps latents back to fields. It is trained on DETACHED
  teacher latents of true frames, so it never shapes the representation.

There is no grid state and no conservation: fields are re-decoded from the
latent every step.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from samudra.jepa.config import JEPAModelConfig
from samudra.jepa.data import FORCING, N_FIELDS, PENTADS, Cache

State = tuple[torch.Tensor, torch.Tensor]  # (latent at t-1, latent at t)
Forcing = tuple[torch.Tensor, torch.Tensor, torch.Tensor]  # forcing at t-2, t-1, t


def autocast(device: torch.device) -> torch.autocast:
    """bfloat16 autocast on CUDA; disabled elsewhere."""
    return torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    )


class PeriodicConv(nn.Conv2d):
    """Circular in longitude, replicate at the poles; padding follows the dilation."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.dilation[0] * (self.kernel_size[0] // 2)
        x = F.pad(x, (p, p, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, p, p), mode="replicate")
        return super().forward(x)


class Block(nn.Module):
    """Depthwise 3x3 (periodic) -> GroupNorm -> 1x1 MLP, scaled residual."""

    def __init__(self, width: int, dilation: int = 1):
        super().__init__()
        self.conv = PeriodicConv(width, width, 3, groups=width, dilation=dilation)
        self.norm = nn.GroupNorm(8, width)
        self.up = nn.Conv2d(width, 2 * width, 1)
        self.down = nn.Conv2d(2 * width, width, 1)
        self.scale = nn.Parameter(torch.full((1, width, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.down(F.gelu(self.up(self.norm(self.conv(x)))))


class UNet(nn.Module):
    """Widths (w0, w1, w2) at 1, 2, 4 degrees; ``blocks`` per level per side; dilated 4-degree core.

    Four 3x3 blocks at 1 degree would see only +-4 cells per step, less than a
    Kelvin wave crosses in 5 days; the dilated core reaches about +-84 degrees.
    """

    def __init__(
        self,
        in_channels: int,
        widths: tuple[int, int, int],
        blocks: int,
        core_dilations: list[int],
    ):
        super().__init__()
        w0, w1, w2 = widths
        self.input = nn.Conv2d(in_channels, w0, 1)
        self.enc0 = nn.Sequential(*[Block(w0) for _ in range(blocks)])
        self.down1 = nn.Conv2d(w0, w1, 2, stride=2)
        self.enc1 = nn.Sequential(*[Block(w1) for _ in range(blocks)])
        self.down2 = nn.Conv2d(w1, w2, 2, stride=2)
        self.core = nn.Sequential(*[Block(w2, d) for d in core_dilations])
        self.up2 = nn.Conv2d(w2, w1, 1)
        self.dec1 = nn.Sequential(*[Block(w1) for _ in range(blocks)])
        self.up1 = nn.Conv2d(w1, w0, 1)
        self.dec0 = nn.Sequential(*[Block(w0) for _ in range(blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.enc0(self.input(x))
        x1 = self.enc1(self.down1(x0))
        x2 = self.core(self.down2(x1))
        y1 = self.dec1(x1 + self.up2(F.interpolate(x2, scale_factor=2, mode="nearest")))
        return self.dec0(
            x0 + self.up1(F.interpolate(y1, scale_factor=2, mode="nearest"))
        )


def channel_norm(x: torch.Tensor) -> torch.Tensor:
    """Per-pixel layer norm over channels without affine: the latent lives on a fixed-norm shell."""
    return F.layer_norm(x.permute(0, 2, 3, 1), x.shape[1:2]).permute(0, 3, 1, 2)


class Encoder(nn.Module):
    """1x1 embedding, ``blocks`` dilated blocks and a 1x1 projection to the latent."""

    def __init__(self, width: int, channels: int, blocks: int, norm: bool):
        super().__init__()
        self.norm = norm
        self.net = nn.Sequential(
            nn.Conv2d(N_FIELDS, width, 1),
            *[Block(width, 2**i) for i in range(blocks)],
            nn.Conv2d(width, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        return channel_norm(y) if self.norm else y


@dataclass
class Geometry:
    """Grid constants the model and losses need, all derived from the cache."""

    delta_scale: np.ndarray  # (77,) typical one-step change of each anomaly field
    weight: np.ndarray  # (77, H, W) wet cos-latitude weights
    geography: np.ndarray  # (4, H, W) sin/cos of lat and lon
    heat_coef: np.ndarray  # (19, H, W) ZJ per unit thetao anomaly
    salt_coef: np.ndarray  # (19, H, W) psu 1e15 m3 per unit so anomaly
    surface_area: np.ndarray  # (H, W) wet surface area, m2
    hfds_std: float  # W/m2 per unit hfds forcing anomaly

    @classmethod
    def from_cache(cls, cache: Cache) -> "Geometry":
        g = cache.geometry
        lat, lon = np.meshgrid(
            np.deg2rad(g["lat"]), np.deg2rad(g["lon"]), indexing="ij"
        )
        return cls(
            delta_scale=cache.delta_std,
            weight=(g["mask"] * g["area"][None]).astype(np.float32),
            geography=np.stack(
                (np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon))
            ).astype(np.float32),
            heat_coef=cache.heat_coefficients().astype(np.float32),
            salt_coef=cache.salt_coefficients().astype(np.float32),
            surface_area=(cache.cell_area_m2() * g["mask"][0]).astype(np.float32),
            hfds_std=cache.hfds_std,
        )


class PureJEPA(nn.Module):
    """Encoder, EMA teacher, latent predictor and readout decoder."""

    delta_scale: torch.Tensor
    weight: torch.Tensor
    geography: torch.Tensor
    heat_coef: torch.Tensor
    salt_coef: torch.Tensor
    surface_area: torch.Tensor
    hfds_std: torch.Tensor

    def __init__(self, cfg: JEPAModelConfig, geometry: Geometry):
        super().__init__()
        self.cfg = cfg
        ch = cfg.latent_channels
        self.encoder = Encoder(
            cfg.encoder_width, ch, cfg.encoder_blocks, cfg.latent_norm
        )
        self.teacher = Encoder(
            cfg.encoder_width, ch, cfg.encoder_blocks, cfg.latent_norm
        ).requires_grad_(False)
        self.teacher.load_state_dict(self.encoder.state_dict())
        # two latents, forcing at t-2, t-1 and the target time, geography (4), calendar (2)
        in_channels = 2 * ch + 3 * len(FORCING) + 4 + 2
        self.predictor = UNet(
            in_channels,
            cfg.predictor_widths,
            cfg.predictor_blocks_per_level,
            cfg.predictor_core_dilations,
        )
        self.embedding_head = nn.Conv2d(cfg.predictor_widths[0], ch, 1)
        for q in self.embedding_head.parameters():
            nn.init.zeros_(q)
        dw = cfg.decoder_width
        self.decoder = nn.Sequential(
            nn.Conv2d(ch, dw, 1),
            *[Block(dw, 2 ** (i % 3)) for i in range(cfg.decoder_blocks)],
            nn.Conv2d(dw, N_FIELDS, 1),
        )
        for name in (
            "delta_scale",
            "weight",
            "geography",
            "heat_coef",
            "salt_coef",
            "surface_area",
        ):
            self.register_buffer(
                name, torch.as_tensor(getattr(geometry, name), dtype=torch.float32)
            )
        self.register_buffer("hfds_std", torch.tensor(float(geometry.hfds_std)))

    def initialize(self, previous: torch.Tensor, current: torch.Tensor) -> State:
        """Latent state from two true frames (online encoder)."""
        return self.encoder(previous), self.encoder(current)

    def predict(
        self, state: State, forcing: Forcing, phase: torch.Tensor
    ) -> torch.Tensor:
        """Latent at the target time from ``forcing`` = (f[t-2], f[t-1], f[t]) and the target pentad phase."""
        z_prev, z = state
        b, _, h, w = z.shape
        angle = 2 * torch.pi * phase / PENTADS
        calendar = torch.stack((torch.sin(angle), torch.cos(angle)), 1)
        context = torch.cat(
            (
                z_prev,
                z,
                *forcing,
                self.geography.expand(b, -1, -1, -1),
                calendar[:, :, None, None].expand(-1, -1, h, w),
            ),
            1,
        )
        z_next = z + self.cfg.latent_step_scale * self.embedding_head(
            self.predictor(context)
        )
        return channel_norm(z_next) if self.cfg.latent_norm else z_next

    def decode(self, z: torch.Tensor, frozen: bool = False) -> torch.Tensor:
        """Fields from latents. ``frozen``: no gradient reaches the decoder's parameters."""
        if not frozen:
            return self.decoder(z)
        params = {n: q.detach() for n, q in self.decoder.named_parameters()}
        return torch.func.functional_call(self.decoder, params, (z,))

    @staticmethod
    def advance(state: State, z_next: torch.Tensor) -> State:
        return state[1], z_next

    def step(
        self, state: State, forcing: Forcing, phase: torch.Tensor
    ) -> tuple[torch.Tensor, State]:
        """One 5-day free-run step: (decoded fields at the target time, new state)."""
        z_next = self.predict(state, forcing, phase)
        return self.decode(z_next), self.advance(state, z_next)

    @torch.no_grad()
    def update_teacher(self, decay: float) -> None:
        """Move the teacher toward the online encoder: teacher = decay * teacher + (1 - decay) * encoder."""
        for t, s in zip(self.teacher.parameters(), self.encoder.parameters()):
            t.lerp_(s, 1 - decay)

    def area_mean(self, x: torch.Tensor) -> torch.Tensor:
        """Wet-area mean over (H, W) per channel, then over channels, for (b, c, H, W) latents."""
        area = self.weight[0]
        return (x * area).sum((-2, -1)).mean(1) / area.sum().clamp_min(1e-8)

    def field_error(self, p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Area-weighted MSE of anomaly fields in units of each field's typical one-step change."""
        square = (
            (p - t) / self.delta_scale[None, :, None, None].clamp_min(0.01)
        ).square()
        return (
            (square * self.weight).sum((-2, -1))
            / self.weight.sum((-2, -1)).clamp_min(1e-8)
        ).mean()


# Submodules a campaign checkpoint shares with ``PureJEPA``; its other heads are unused here.
CAMPAIGN_MODULES = ("encoder.", "teacher.", "predictor.", "embedding_head.", "decoder.")


def load_checkpoint(
    path: Path, cache: Cache, device: torch.device
) -> tuple[PureJEPA, dict[str, Any]]:
    """Load a checkpoint written by ``samudra.jepa.train``.

    Also accepts checkpoints of the original campaign scripts (the 2026-10
    native 1-degree JEPA campaign, config key ``pure_jepa``): their pure-JEPA
    submodules have the same names and shapes, so only those are kept.

    Returns:
        The model in eval mode on ``device`` and the checkpoint dictionary.
    """
    # Checkpoints carry the run config (campaign ones also NumPy RNG state), so they
    # are not weights-only.
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    if "pure_jepa" in cfg:
        if not cfg["pure_jepa"]:
            raise ValueError(f"{path} is not a pure JEPA checkpoint")
        if cfg.get("noise_channels"):
            raise ValueError(
                "Stochastic-latent campaign checkpoints (PJ7/PJ7B) are not supported"
            )
        model_cfg = JEPAModelConfig(
            latent_channels=cfg["embedding_channels"],
            encoder_width=cfg["encoder_width"],
            encoder_blocks=cfg.get("encoder_blocks", 1),
            latent_norm=cfg.get("latent_norm", False),
            predictor_widths=tuple(cfg["widths"]),
            predictor_blocks_per_level=cfg["blocks_per_level"],
            predictor_core_dilations=cfg["core_dilations"],
            decoder_width=cfg.get("decoder_width", cfg["encoder_width"]),
            decoder_blocks=cfg.get("decoder_blocks", 2),
        )
        weights = {
            k: v for k, v in ck["state_dict"].items() if k.startswith(CAMPAIGN_MODULES)
        }
    else:
        model_cfg = JEPAModelConfig(**cfg["model"])
        weights = ck["state_dict"]
    model = PureJEPA(model_cfg, Geometry.from_cache(cache))
    # Geometry buffers come from the cache, so a campaign checkpoint may omit them.
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if unexpected or any(k.startswith(CAMPAIGN_MODULES) for k in missing):
        raise ValueError(
            f"Checkpoint mismatch: missing {missing}, unexpected {unexpected}"
        )
    return model.to(device).eval(), ck
