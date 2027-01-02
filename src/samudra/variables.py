# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""What each channel of a tensor is: a variable, a depth level and a step."""

import dataclasses
from collections.abc import Sequence
from typing import Self


def _split(channel: str) -> tuple[str, int | None]:
    """``"thetao_3"`` is ``("thetao", 3)``; ``"zos"`` is ``("zos", None)``."""
    name, separator, suffix = channel.rpartition("_")
    if separator and suffix.isdigit():
        return name, int(suffix)
    return channel, None


@dataclasses.dataclass(frozen=True)
class VariableView:
    """The channels of one tensor layout: ``steps`` time steps of the same
    channels, time-major (oldest step first), as Samudra stacks them.

    Ask the view of the tensor you index: a prediction's channel ``k`` is not
    a history's or the forcing's. Indices are plain ints, for any tensor's
    channel axis.

    - ``names``: each channel's name (``"thetao_3"``), for every step.
    - ``levels``: each channel's depth level, for every step; a variable
      without depth is on level 0, the surface.
    - ``steps``: how many time steps the layout stacks.
    """

    channels: tuple[str, ...]
    steps: int

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"a layout has at least one step, got {self.steps}")
        if len(set(self.channels)) != len(self.channels):
            raise ValueError(f"channel names repeat: {self.channels}")

    @classmethod
    def of(cls, channels: Sequence[str], *, steps: int) -> Self:
        return cls(tuple(channels), steps)

    @property
    def names(self) -> tuple[str, ...]:
        return self.channels * self.steps

    @property
    def levels(self) -> tuple[int, ...]:
        return tuple(level or 0 for _, level in map(_split, self.channels)) * self.steps

    @property
    def variables(self) -> tuple[str, ...]:
        """Each variable once, in channel order."""
        return tuple(dict.fromkeys(name for name, _ in map(_split, self.channels)))

    def levels_of(self, variable: str) -> tuple[int, ...]:
        """The depth levels ``variable`` has in one step, in channel order."""
        return tuple(self.levels[index] for index in self._channels_of(variable))

    def indices(self, variable: str, *, step: int | None = None) -> list[int]:
        """Every channel of ``variable``: of one ``step`` (negative counts from
        the newest), or of every step, time-major, when ``step`` is ``None``.
        """
        own = self._channels_of(variable)
        steps = range(self.steps) if step is None else [self._step(step)]
        width = len(self.channels)
        return [s * width + index for s in steps for index in own]

    def index(
        self, variable: str, *, depth_level: int | None = None, step: int | None = None
    ) -> int:
        """The channel of ``variable`` at ``depth_level`` and ``step``.

        ``depth_level`` is required for a variable with depth and refused for
        one without. ``step`` (negative counts from the newest, so ``-1`` is
        the newest) is required when the layout stacks several steps.
        """
        own = self._channels_of(variable)
        has_depth = _split(self.channels[own[0]])[1] is not None
        if has_depth and depth_level is None:
            raise ValueError(f"{variable} has depth: give its depth_level")
        if not has_depth and depth_level is not None:
            raise ValueError(f"{variable} has no depth, so no depth_level")
        if step is None and self.steps > 1:
            raise ValueError(
                f"this layout stacks {self.steps} steps: give a step "
                "(-1 for the newest)"
            )
        if has_depth:
            matches = [i for i in own if _split(self.channels[i])[1] == depth_level]
            if not matches:
                raise ValueError(f"{variable} has no depth level {depth_level}")
            (channel,) = matches
        else:
            (channel,) = own
        return self._step(0 if step is None else step) * len(self.channels) + channel

    def _channels_of(self, variable: str) -> list[int]:
        own = [
            index
            for index, channel in enumerate(self.channels)
            if _split(channel)[0] == variable
        ]
        if not own:
            raise ValueError(f"no variable {variable!r} among {self.variables}")
        return own

    def _step(self, step: int) -> int:
        if not -self.steps <= step < self.steps:
            raise ValueError(f"step {step} is outside this layout's {self.steps}")
        return step % self.steps


@dataclasses.dataclass(frozen=True, kw_only=True)
class Variables:
    """What each channel is, for each tensor layout a step sees.

    - ``prediction``: a model call's output and its label, ``output_steps``
      steps of the prognostic variables.
    - ``history``: the input states, ``input_steps`` steps of them.
    - ``forcing``: the forcing tensor's channels, ``input_steps`` steps of
      the boundary variables, as batches carry it today.
    """

    prediction: VariableView
    history: VariableView
    forcing: VariableView

    @classmethod
    def of(
        cls,
        *,
        prognostic: Sequence[str],
        forcing: Sequence[str],
        input_steps: int,
        output_steps: int,
    ) -> Self:
        return cls(
            prediction=VariableView.of(prognostic, steps=output_steps),
            history=VariableView.of(prognostic, steps=input_steps),
            forcing=VariableView.of(forcing, steps=input_steps),
        )
