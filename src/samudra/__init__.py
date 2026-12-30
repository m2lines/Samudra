# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Samudra: neural emulators of the ocean, as a library.

A typical run builds data, a network wrapped in an emulator, and a trainer::

    import samudra as sam

    data = sam.data.om4("om4_twodeg", train=(...), val=(...))
    emulator = sam.Emulator.for_data(sam.models.samudra2(data), data)
    trainer = sam.Trainer(emulator, sam.objective.Rollout(sam.losses.mse), data,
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
    "Callback": "samudra.callbacks",
    "Curriculum": "samudra.curriculum",
    "EMA": "samudra.utils.ema",
    "Emulator": "samudra.emulator",
    "LoadStats": "samudra.utils.data",
    "ModelBatch": "samudra.datasets",
    "OceanData": "samudra.data",
    "RolloutState": "samudra.emulator",
    "RolloutStep": "samudra.constants",
    "StageLoaders": "samudra.data",
    "StepContext": "samudra.utils.ctx",
    "TrainBatch": "samudra.datasets",
    "TrainBatchLoader": "samudra.datasets",
    "TrainBatchOutput": "samudra.objective",
    "TrainBatchProgress": "samudra.utils.train_progress",
    "TrainData": "samudra.data",
    "Trainer": "samudra.train",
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
    from samudra.curriculum import Curriculum
    from samudra.data import OceanData, StageLoaders, TrainData
    from samudra.datasets import ModelBatch, TrainBatch, TrainBatchLoader
    from samudra.emulator import Emulator, RolloutState
    from samudra.objective import TrainBatchOutput
    from samudra.registry import new_registry
    from samudra.train import Trainer
    from samudra.utils.ctx import StepContext
    from samudra.utils.data import LoadStats
    from samudra.utils.ema import EMA
    from samudra.utils.schedule import register_schedule
    from samudra.utils.train_progress import TrainBatchProgress
