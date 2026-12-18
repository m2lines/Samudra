# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""A temperature update that moves heat between neighbouring cells and creates none.

This is "level C" of the heat-conservation plan: where :class:`HeatBudgetClosure`
fixes only the global total after a free prediction, here the network never
predicts temperatures at all. It predicts how much of each cell's water moves to
each neighbour in one step, and the new temperatures follow from that. The idea
is MC-LSTM's redistribution matrix (Hoedt et al. 2021), weighted by cell volume.

For a transport plan T, with T[p→q] ≥ 0 the volume that cell p sends to its
neighbour q (or keeps, q = p), and V the cell volumes:

    θ'_q = c + Σ_p T[p→q] (θ_p − c) / V_q

with c the ocean's volume-weighted mean temperature. Any constant c gives the
same answer when the plan is balanced; this one keeps the residual error below
small, since it scales with θ − c. Two conditions give two
guarantees:

* **Sources send exactly what they hold**, Σ_q T[p→q] = V_p. Then Σ_q V_q θ'_q =
  Σ_p V_p θ_p: global heat is conserved exactly, for any T that meets it.
* **Destinations receive what they hold**, Σ_p T[p→q] = V_q. Then each θ'_q is
  a weighted average of its neighbours' θ_p: no new extremes (a discrete
  maximum principle), the property real advection and mixing have.

A few Sinkhorn iterations scale the network's proposals to meet both. They end on
the first condition, so conservation is exact however many iterations run; the
second holds to the iterations' residual. With E = :meth:`Redistribution.imbalance`,
each substep overshoots its neighbourhood's range by at most E × max |θ − c|, and
the bound is tight. Eight iterations leave E around 1e-2 for proposals of unit
spread (0.3 °C at |θ − c| = 30 °C) and more for sharper ones, so the iteration
count is a real trade-off between cost and that bound. Applying the plan ``substeps`` times reaches ``substeps`` cells; water at
1 m/s crosses about four 1° cells in five days.

The surface heat flux enters separately, through :func:`surface_input`: each
column's flux times the step, shared over its top levels by learned weights. Add
it *before* redistributing, ``Redistribution(surface_input(θ, ...), logits)``, so a
step can carry surface heat sideways. OM4's river mouths take up to ~20 kW/m² that
leaves the cell within a step; added afterwards, down its own column only, that
heat can be cancelled only by an unbalanced plan.

Everything is in physical units (°C, m³, J); land cells and the domain's edges
take part in nothing. The stencil is a 3 × 3 × 3 box on a rectilinear grid,
periodic in longitude. A tripolar or LLC grid needs its own neighbour map.
"""

import itertools

import torch
from jaxtyping import Bool, Float

from samudra.conservation import RHO0_CP

# The 26 neighbours of a cell, as (level, lat, lon) offsets; the cell itself is
# kept separately.
OFFSETS: tuple[tuple[int, int, int], ...] = tuple(
    (dl, dy, dx)
    for dl, dy, dx in itertools.product((-1, 0, 1), repeat=3)
    if (dl, dy, dx) != (0, 0, 0)
)
NUM_OFFSETS = len(OFFSETS)


def _shift(
    x: Float[torch.Tensor, "... level lat lon"],
    offset: tuple[int, int, int],
    fill: float,
) -> Float[torch.Tensor, "... level lat lon"]:
    """``x`` at each cell's neighbour ``offset`` away; ``fill`` past the edges.

    Longitude wraps; level and latitude don't.
    """
    dl, dy, dx = offset
    out = torch.roll(x, shifts=-dx, dims=-1) if dx else x
    for dim, d in ((-3, dl), (-2, dy)):
        if d == 0:
            continue
        n = out.shape[dim]
        kept = out.narrow(dim, d, n - d) if d > 0 else out.narrow(dim, 0, n + d)
        pad_shape = list(out.shape)
        pad_shape[dim] = abs(d)
        pad = out.new_full(pad_shape, fill)
        out = torch.cat((kept, pad) if d > 0 else (pad, kept), dim=dim)
    return out


def _unshift(
    x: Float[torch.Tensor, "... level lat lon"],
    offset: tuple[int, int, int],
    fill: float,
) -> Float[torch.Tensor, "... level lat lon"]:
    """The inverse of :func:`_shift`: move a value held at the source back to it."""
    return _shift(x, (-offset[0], -offset[1], -offset[2]), fill)


class Redistribution(torch.nn.Module):
    """Move heat between neighbouring wet cells, conserving it exactly.

    Args:
        volume: each cell's ocean volume (m³), zero on land, (level, lat, lon).
        iterations: Sinkhorn iterations balancing inflow and outflow.
        substeps: how many times one plan is applied per call.
    """

    volume: torch.Tensor
    wet: torch.Tensor
    log_volume: torch.Tensor
    edge_ok: torch.Tensor

    def __init__(
        self,
        volume: Float[torch.Tensor, "level lat lon"],
        *,
        iterations: int = 8,
        substeps: int = 1,
    ) -> None:
        super().__init__()
        if volume.ndim != 3:
            raise ValueError(
                f"volume must be (level, lat, lon), got {tuple(volume.shape)}"
            )
        if not bool(torch.isfinite(volume).all()) or bool((volume < 0).any()):
            raise ValueError("Cell volumes must be finite and non-negative")
        if iterations < 1 or substeps < 1:
            raise ValueError(
                f"Need iterations ≥ 1 and substeps ≥ 1, got {iterations}, {substeps}"
            )
        self.iterations = iterations
        self.substeps = substeps
        volume = volume.to(torch.float64)
        wet = volume > 0
        self.register_buffer("volume", volume, persistent=False)
        self.register_buffer("wet", wet, persistent=False)
        self.register_buffer(
            "log_volume",
            torch.where(wet, volume.clamp_min(1e-300).log(), 0.0),
            persistent=False,
        )
        # edge_ok[o, p]: p and its neighbour p + o are both wet cells in the domain.
        self.register_buffer(
            "edge_ok",
            torch.stack([wet & _shift(wet, o, False) for o in OFFSETS]),
            persistent=False,
        )

    def plan(
        self, logits: Float[torch.Tensor, "batch offset level lat lon"]
    ) -> tuple[
        Float[torch.Tensor, "batch offset level lat lon"],
        Float[torch.Tensor, "batch level lat lon"],
    ]:
        """The transport plan for proposals ``logits``, in log space.

        ``logits[:, o, p]`` scores sending water from p to its neighbour
        ``OFFSETS[o]``, against keeping it (score 0). Returns log T for each
        offset and log T for the water each cell keeps, with every wet cell's
        outflow summing to its volume.
        """
        if logits.ndim != 5 or logits.shape[1] != NUM_OFFSETS:
            raise ValueError(
                f"logits must be (batch, {NUM_OFFSETS}, level, lat, lon), got "
                f"{tuple(logits.shape)}"
            )
        if logits.shape[2:] != self.volume.shape:
            raise ValueError(
                f"logits' grid {tuple(logits.shape[2:])} isn't the volume's "
                f"{tuple(self.volume.shape)}"
            )
        neg = torch.finfo(torch.float64).min / 4
        k_move = torch.where(self.edge_ok, logits.to(torch.float64), neg)
        k_stay = torch.zeros_like(k_move[:, 0])
        log_v = self.log_volume
        # Sinkhorn on T = diag(u) K diag(v): source sums V, destination sums V.
        log_u = torch.zeros_like(k_stay)
        log_v_dest = torch.zeros_like(k_stay)
        for _ in range(self.iterations):
            # Destinations: what each cell receives, from itself and its neighbours.
            received = [k_stay + log_u]
            for o, offset in enumerate(OFFSETS):
                # Source p = q - offset sends to q.
                received.append(_unshift(k_move[:, o] + log_u, offset, neg))
            log_v_dest = log_v - torch.logsumexp(torch.stack(received), dim=0)
            log_u = self._source_scale(k_move, k_stay, log_v_dest, log_v, neg)
        log_t_move = torch.stack(
            [
                log_u + k_move[:, o] + _shift(log_v_dest, offset, neg)
                for o, offset in enumerate(OFFSETS)
            ],
            dim=1,
        )
        log_t_stay = log_u + k_stay + log_v_dest
        return log_t_move, log_t_stay

    def transport(
        self, logits: Float[torch.Tensor, "batch offset level lat lon"]
    ) -> tuple[
        Float[torch.Tensor, "batch offset level lat lon"],
        Float[torch.Tensor, "batch level lat lon"],
    ]:
        """The plan as volumes (m³), each wet cell's outflow rescaled to sum to its
        volume exactly: log space loses about |logit| × 1e-16 of it.
        """
        log_t_move, log_t_stay = self.plan(logits)
        t_move, t_stay = log_t_move.exp(), log_t_stay.exp()
        sent = t_stay + t_move.sum(dim=1)
        scale = torch.where(self.wet, self.volume / sent.clamp_min(1e-300), 0.0)
        return t_move * scale[:, None], t_stay * scale

    @staticmethod
    def _source_scale(k_move, k_stay, log_v_dest, log_v, neg):
        sent = [k_stay + log_v_dest]
        for o, offset in enumerate(OFFSETS):
            sent.append(k_move[:, o] + _shift(log_v_dest, offset, neg))
        return log_v - torch.logsumexp(torch.stack(sent), dim=0)

    def imbalance(
        self, logits: Float[torch.Tensor, "batch offset level lat lon"]
    ) -> Float[torch.Tensor, " batch"]:
        """The largest |received / V − 1| over wet cells: how far the plan is
        from the maximum principle.
        """
        t_move, t_stay = self.transport(logits)
        received = t_stay
        for o, offset in enumerate(OFFSETS):
            received = received + _unshift(t_move[:, o], offset, 0.0)
        ratio = torch.where(self.wet, received / self.volume.clamp_min(1e-300), 1.0)
        return (ratio - 1).abs().amax(dim=(-3, -2, -1))

    def forward(
        self,
        theta: Float[torch.Tensor, "batch level lat lon"],
        logits: Float[torch.Tensor, "batch offset level lat lon"],
    ) -> Float[torch.Tensor, "batch level lat lon"]:
        """Temperatures (°C) after ``substeps`` applications of the plan."""
        if theta.shape[1:] != self.volume.shape:
            raise ValueError(
                f"theta's grid {tuple(theta.shape[1:])} isn't the volume's "
                f"{tuple(self.volume.shape)}"
            )
        dtype = theta.dtype
        t_move, t_stay = self.transport(logits)
        x = theta.to(torch.float64)
        for _ in range(self.substeps):
            ref = self.mean(x)
            anomaly = torch.where(self.wet, x - ref, 0.0)
            heat = t_stay * anomaly
            for o, offset in enumerate(OFFSETS):
                heat = heat + _unshift(t_move[:, o] * anomaly, offset, 0.0)
            x = torch.where(self.wet, ref + heat / self.volume.clamp_min(1e-300), x)
        return x.to(dtype)

    def mean(
        self, theta: Float[torch.Tensor, "batch level lat lon"]
    ) -> Float[torch.Tensor, "batch 1 1 1"]:
        """The ocean's volume-weighted mean temperature."""
        v = self.volume
        wet_theta = torch.where(self.wet, theta, 0.0)  # land may hold NaN
        return ((wet_theta * v).sum(dim=(-3, -2, -1)) / v.sum())[:, None, None, None]


def surface_input(
    theta: Float[torch.Tensor, "batch level lat lon"],
    flux: Float[torch.Tensor, "batch lat lon"],
    gate_logits: Float[torch.Tensor, "batch gate lat lon"],
    *,
    volume: Float[torch.Tensor, "level lat lon"],
    surface_area: Float[torch.Tensor, "lat lon"],
    step_seconds: float,
) -> Float[torch.Tensor, "batch level lat lon"]:
    """Add each column's surface heat, flux × area × step, to its top levels.

    ``gate_logits`` has one channel per level that can take heat, from the
    surface down. Each column's heat is shared over its wet levels among those in
    proportion to volume × exp(logit), so equal logits warm those levels equally
    (sharing by count would heat a thin partial cell far more than a full one).
    The column's heat change is exactly its flux times the step.
    """
    n_gate = gate_logits.shape[1]
    if not 1 <= n_gate <= volume.shape[0]:
        raise ValueError(f"Need 1 to {volume.shape[0]} gate levels, got {n_gate}")
    if bool(((surface_area > 0) & (volume[0] <= 0)).any()):
        raise ValueError("Some columns have surface area but a dry top level")
    v = volume[:n_gate].to(torch.float64)
    wet: Bool[torch.Tensor, "gate lat lon"] = v > 0
    logits = torch.where(
        wet,
        gate_logits.to(torch.float64) + v.clamp_min(1e-300).log(),
        torch.finfo(torch.float64).min,
    )
    share = torch.where(wet, torch.softmax(logits, dim=1), 0.0)
    joules = flux.to(torch.float64) * surface_area.to(torch.float64) * step_seconds
    kelvin = torch.where(
        wet, joules[:, None] * share / (RHO0_CP * v.clamp_min(1e-300)), 0.0
    )
    out = theta.clone()
    out[:, :n_gate] = (theta[:, :n_gate].to(torch.float64) + kelvin).to(theta.dtype)
    return out
