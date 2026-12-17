# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Replay buffer of the model's own free-run latent states."""

from typing import Any

import numpy as np
import torch

from samudra.jepa.config import ReplayConfig
from samudra.jepa.data import Cache, contiguous_starts
from samudra.jepa.model import PureJEPA, State


class Replay:
    """Per-rank buffer (see ``ReplayConfig``).

    An entry is the detached latent state (z[t-1], z[t]) of the model's own
    rollout at t = source + lead; its training window is frames t-1 .. t+steps
    of truth. The buffer is not checkpointed: it refills from truth on resume.
    """

    def __init__(
        self,
        cache: Cache,
        indices: np.ndarray,
        cfg: ReplayConfig,
        steps: int,
        seed: int,
    ):
        self.cache, self.cfg, self.steps = cache, cfg, steps
        self.starts = contiguous_starts(
            indices, 1, cfg.lead_cap_steps + cfg.advance_steps + steps
        )
        if not len(self.starts):
            raise ValueError("No training start leaves room for the replay lead cap")
        self.rng = np.random.default_rng(seed)
        self.entries: list[dict[str, Any]] = []

    @torch.no_grad()
    def _seed(self, model: PureJEPA, device: torch.device) -> dict[str, Any]:
        s = int(self.rng.choice(self.starts))
        a = self.cache.tensor(self.cache.anchors[s - 1 : s + 1], device)
        state = model.initialize(a[:1], a[1:])
        return dict(state=tuple(x[0].float().cpu() for x in state), source=s, lead=0)

    def fill(self, model: PureJEPA, device: torch.device) -> None:
        """Seed every empty slot from a random true training frame."""
        while len(self.entries) < self.cfg.buffer_size:
            self.entries.append(self._seed(model, device))

    def sample(
        self, device: torch.device
    ) -> tuple[list[int], State, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(slots, state, anchors, forcing, phase) for ``windows_per_rank`` distinct entries."""
        slots = self.rng.choice(
            self.cfg.buffer_size, size=self.cfg.windows_per_rank, replace=False
        ).tolist()
        es = [self.entries[i] for i in slots]
        state = (
            torch.stack([e["state"][0] for e in es]).to(device),
            torch.stack([e["state"][1] for e in es]).to(device),
        )
        windows = [self.cache.window(e["source"] + e["lead"], self.steps) for e in es]
        a, f, ph = (torch.as_tensor(np.stack(x), device=device) for x in zip(*windows))
        return slots, state, a, f, ph

    def update(
        self, slots: list[int], kept: State, model: PureJEPA, device: torch.device
    ) -> None:
        """Store each slot's state ``advance_steps`` later, or reseed from truth past the cap."""
        for i, slot in enumerate(slots):
            e = self.entries[slot]
            if e["lead"] + 2 * self.cfg.advance_steps > self.cfg.lead_cap_steps:
                self.entries[slot] = self._seed(model, device)
            else:
                self.entries[slot] = dict(
                    state=tuple(x[i].cpu() for x in kept),
                    source=e["source"],
                    lead=e["lead"] + self.cfg.advance_steps,
                )

    def mean_lead(self) -> float:
        """Mean lead (5-day steps past the truth start) of the buffer entries."""
        return float(np.mean([e["lead"] for e in self.entries]))
