# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Samudra: neural emulators of the ocean, as a library.

A typical run builds data, a network wrapped in an emulator, and a trainer::

    import samudra as sam

    data = sam.data.om4("om4_twodeg", train=(...), val=(...))
    emulator = sam.Emulator.for_data(sam.models.samudra2(data), data)
    trainer = sam.Trainer(emulator, sam.Rollout(sam.losses.mse), data,
                          curriculum=sam.Curriculum.constant(length=1, batch_size=8))
    trainer.fit(epochs=1)
    forecast = emulator.forecast(data, steps=6)

Names here load on first use, so ``import samudra`` stays cheap for the CLI.
"""

import importlib
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

try:
    __version__ = version("samudra")
except PackageNotFoundError:  # not installed (e.g. running from a bare source tree)
    __version__ = "0.0.0+unknown"

# Each public name, and the module that defines it.
_OBJECTS = {
    "BatchCounts": "samudra.utils.train_progress",
    "BatchGrid": "samudra.utils.ctx",
    "Callback": "samudra.callbacks",
    "Curriculum": "samudra.curriculum",
    "EMA": "samudra.utils.ema",
    "EMATracker": "samudra.utils.ema",
    "Emulator": "samudra.emulator",
    "Geometry": "samudra.geometry",
    "ForecastStep": "samudra.emulator",
    "ModelBatch": "samudra.datasets",
    "NetworkSpec": "samudra.models.network_spec",
    "ObjectiveSpec": "samudra.objective",
    "OceanData": "samudra.data",
    "Rollout": "samudra.objective",
    "RolloutState": "samudra.emulator",
    "RolloutStep": "samudra.constants",
    "StepContext": "samudra.utils.ctx",
    "TrainBatchOutput": "samudra.objective",
    "TrainBatchProgress": "samudra.utils.train_progress",
    "TrainStage": "samudra.curriculum",
    "Trainer": "samudra.train",
    "VariableView": "samudra.variables",
    "Variables": "samudra.variables",
    "new_registry": "samudra.registry",
    "register_callback": "samudra.config",
    "register_data_source": "samudra.config",
    "register_loss": "samudra.config",
    "register_model": "samudra.config",
    "register_objective": "samudra.config",
    "register_optimizer": "samudra.config",
    "register_padding": "samudra.config",
    "register_target": "samudra.config",
    "register_schedule": "samudra.utils.schedule",
}
_MODULES = (
    "callbacks",
    "config",
    "data",
    "losses",
    "models",
    "objective",
    "registry",
    "targets",
)

__all__ = ["__version__", *_OBJECTS, *_MODULES]


def __getattr__(name: str) -> Any:
    if name in _OBJECTS:
        return getattr(importlib.import_module(_OBJECTS[name]), name)
    if name in _MODULES:
        return importlib.import_module(f"samudra.{name}")
    raise AttributeError(f"module 'samudra' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


if TYPE_CHECKING:
    from samudra import (
        callbacks,
        config,
        data,
        losses,
        models,
        objective,
        registry,
        targets,
    )
    from samudra.callbacks import Callback
    from samudra.config import (
        register_callback,
        register_data_source,
        register_loss,
        register_model,
        register_objective,
        register_optimizer,
        register_padding,
        register_target,
    )
    from samudra.constants import RolloutStep
    from samudra.curriculum import Curriculum, TrainStage
    from samudra.data import OceanData
    from samudra.datasets import ModelBatch
    from samudra.emulator import Emulator, ForecastStep, RolloutState
    from samudra.geometry import Geometry
    from samudra.models.network_spec import NetworkSpec
    from samudra.objective import ObjectiveSpec, Rollout, TrainBatchOutput
    from samudra.registry import new_registry
    from samudra.train import Trainer
    from samudra.utils.ctx import BatchGrid, StepContext
    from samudra.utils.ema import EMA, EMATracker
    from samudra.utils.schedule import register_schedule
    from samudra.utils.train_progress import BatchCounts, TrainBatchProgress
    from samudra.variables import Variables, VariableView
