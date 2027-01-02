# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Registered types (models, targets, losses, objectives, optimizers, schedules,
callbacks): picked by ``type:``, from a script, ``plugins:`` or an installed
package's entry point."""

import importlib
import importlib.metadata
import re
import sys
import textwrap
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, cast

import pytest
import torch
import torch.nn.functional as F
import yaml
from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    TypeAdapter,
    ValidationError,
)

import samudra as sam
from samudra import registry
from samudra.callbacks import Callback, Checkpoint, WandBLogging
from samudra.cli import main
from samudra.config import (
    MODELS,
    OPTIMIZERS,
    AdamConfig,
    AdamWConfig,
    BaseModelConfig,
    CallbackConfig,
    DynamicLossConfig,
    MAELossConfig,
    MSELossConfig,
    Om4DataSourceConfig,
    OptimizerConfig,
    PaddingConfig,
    RolloutObjectiveConfig,
    SamudraConfig,
    SamudraMiniConfig,
    SamudraMultiConfig,
    TargetConfig,
    TrainConfig,
)
from samudra.config_base import BaseConfig, TopLevelConfig
from samudra.emulator import Emulator
from samudra.models import Padding
from samudra.objective import Rollout
from samudra.targets import States
from samudra.train import build_trainer
from samudra.utils.multiton import MultitonScope
from samudra.utils.schedule import (
    CosineSchedulerConfig,
    CosineWithWarmupConfig,
    LinearCooldownSchedulerConfig,
    ScheduleConfig,
)
from tests.conftest import DEFAULT_CONFIG, TEST_CONFIGS_DIR


@pytest.fixture(autouse=True)
def registrations():
    """Undo the registrations a test makes, and the plugins it loads."""
    with registry.isolated():
        yield


class Gained(Emulator):
    """An emulator of its own: its network's output scaled by a weight."""

    def __init__(self, network: torch.nn.Module, *, gain: float, **kwargs: Any) -> None:
        super().__init__(network, **kwargs)
        self.gain = torch.nn.Parameter(torch.tensor(gain))

    def predict(self, state, forcing, ctx, **inputs):
        output, memory = super().predict(state, forcing, ctx, **inputs)
        return self.gain * output, memory


def register_gained(name: str = "gained", **kwargs: Any) -> type[SamudraConfig]:
    @sam.register_model(name, **kwargs)
    class GainedConfig(SamudraConfig):
        gain: float = 1.0

        def build_emulator(self, network, *, data, target):
            return Gained(
                network,
                gain=self.gain,
                out_channels=data.out_channels,
                input_steps=data.input_steps,
                output_steps=data.output_steps,
                target=target,
                precision=self.precision,
            )

    return GainedConfig


def write_config(tmp_path, **changes: Any) -> str:
    """The default test config, with top-level keys changed."""
    with open(TEST_CONFIGS_DIR / DEFAULT_CONFIG) as f:
        values = yaml.safe_load(f)
    values.update(changes)
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(values))
    return str(path)


def model_of(path: str) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)["model"]


def test_a_registered_model_takes_its_fields_from_yaml_and_the_command_line(
    tmp_path,
):
    config = register_gained()
    path = write_config(tmp_path)
    model = {**model_of(path), "type": "gained", "gain": 2.0}
    path = write_config(tmp_path, model=model)

    # An option before the config path, as argparse allows.
    cfg = TrainConfig.from_yaml_and_cli(["--model.gain", "3.0", path])

    assert type(cfg.model) is config
    assert cast(Any, cfg.model).gain == 3.0
    assert cast(Any, cfg.model).unet.ch_width == [2, 2]  # Samudra's own fields


@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_registered_types_build_the_trainer_s_parts(train_config):
    class Marker(Callback):
        pass

    @sam.register_loss("marked_mse")
    class MarkedLossConfig(MSELossConfig):
        def callbacks(self, loss, data):
            return [Marker()]

    @sam.register_optimizer("sgd")
    class SGDConfig(OptimizerConfig):
        momentum: float = 0.5

        def build(self, learning_rate):
            return partial(torch.optim.SGD, lr=learning_rate, momentum=self.momentum)

    @sam.register_schedule("constant")
    class ConstantConfig(ScheduleConfig):
        def build(self, optimizer, epochs):
            return torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)

    class MarkedStates(States):
        pass

    @sam.register_target("marked_states")
    class MarkedStatesConfig(TargetConfig):
        def build(self, data):
            return MarkedStates()

    class MarkedRollout(Rollout):
        pass

    specs: list[sam.ObjectiveSpec] = []

    @sam.register_objective("marked_rollout")
    class MarkedRolloutConfig(RolloutObjectiveConfig):
        def build(self, loss, data, spec):
            specs.append(spec)
            return MarkedRollout(loss, detach_every=self.detach_every)

    class Writes(Callback):
        def __init__(self, output_dir):
            self.output_dir = output_dir

    @sam.register_callback("writes")
    class WritesConfig(CallbackConfig):
        def build(self, data, output_dir):
            return Writes(output_dir)

    @sam.register_data_source("om4_mirror")
    class MirrorConfig(Om4DataSourceConfig):
        pass

    gained = register_gained()
    data = train_config.data.model_dump()
    cfg = TrainConfig.model_validate(
        {
            **train_config.model_dump(),
            "data": {
                **data,
                "sources": [{**data["sources"][0], "type": "om4_mirror"}],
            },
            "model": {
                **train_config.model.model_dump(),
                "type": "gained",
                "target": "marked_states",
            },
            "loss": "marked_mse",
            "objective": {"type": "marked_rollout", "detach_every": 2},
            "optimizer": {"type": "sgd", "momentum": 0.25},
            "scheduler": "constant",
            "callbacks": ["writes"],
        }
    )
    assert type(cfg.model) is gained
    assert type(cfg.data.sources[0]) is MirrorConfig

    with MultitonScope():
        trainer = build_trainer(cfg)

    assert isinstance(trainer.model, Gained)
    assert any(isinstance(callback, Marker) for callback in trainer.callbacks)
    assert type(trainer.optimizer) is torch.optim.SGD
    assert trainer.optimizer.defaults["momentum"] == 0.25
    assert type(trainer.scheduler) is torch.optim.lr_scheduler.ConstantLR
    assert type(trainer.model.target) is MarkedStates
    assert type(trainer.objective) is MarkedRollout
    assert trainer.objective.detach_every == 2
    assert specs == [
        sam.ObjectiveSpec(curriculum=cfg.curriculum(), seed=cfg.experiment.rand_seed)
    ]
    assert specs[0].curriculum is trainer.curriculum  # the one the trainer follows
    (writes,) = [c for c in trainer.callbacks if isinstance(c, Writes)]
    assert writes.output_dir == cfg.experiment.output_dir
    # The checkpoint and the logger see the metrics a config's callbacks add.
    order = [type(c) for c in trainer.callbacks]
    assert order.index(Writes) < order.index(Checkpoint) < order.index(WandBLogging)


@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_an_emulator_built_without_the_model_s_precision_fails(train_config):
    @sam.register_model("fp32_only")
    class Fp32OnlyConfig(SamudraConfig):
        def build_emulator(self, network, *, data, target):
            return Gained(
                network,
                gain=1.0,
                out_channels=data.out_channels,
                input_steps=data.input_steps,
                output_steps=data.output_steps,
                target=target,
            )

    cfg = TrainConfig.model_validate(
        {
            **train_config.model_dump(),
            "model": {
                **train_config.model.model_dump(),
                "type": "fp32_only",
                "precision": "bf16",
            },
        }
    )
    with MultitonScope(), pytest.raises(ValueError, match="precision=self.precision"):
        build_trainer(cfg)


@pytest.mark.parametrize(
    "args,field,expected",
    [
        (["--loss", "mae"], "loss", MAELossConfig),  # a name alone
        ([], "loss", MSELossConfig),
        (["--optimizer", '{"betas": [0.9, 0.95]}'], "optimizer", AdamConfig),
        (["--optimizer", "adamw"], "optimizer", AdamWConfig),
        (["--scheduler", "cosine"], "scheduler", CosineSchedulerConfig),
        # JSON for an optional field, which the command line must decode.
        (
            ["--scheduler", '{"type": "linear_cooldown", "final_lr": 1e-6}'],
            "scheduler",
            LinearCooldownSchedulerConfig,
        ),
        # Written before these had a type: picked by their fields.
        (
            ["--loss", '{"limit": 20}', "--validation_score=one_step_rmse"],
            "loss",
            DynamicLossConfig,
        ),
        (["--scheduler", '{"target_epochs": 3}'], "scheduler", CosineSchedulerConfig),
        (
            ["--scheduler", '{"warmup_epochs": 1, "target_epochs": 3}'],
            "scheduler",
            CosineWithWarmupConfig,
        ),
    ],
)
def test_loss_optimizer_and_schedule_load_as_configs_spelled_them(
    args, field, expected
):
    cfg = TrainConfig.from_yaml_and_cli([str(TEST_CONFIGS_DIR / DEFAULT_CONFIG), *args])
    assert type(getattr(cfg, field)) is expected


def test_a_replaced_built_in_is_the_default_too():
    # The default optimizer is Adam: replacing "adam" replaces the default.
    @sam.register_optimizer("adam", replace=True)
    class TunedAdam(AdamConfig):
        pass

    cfg = TrainConfig.from_yaml(TEST_CONFIGS_DIR / DEFAULT_CONFIG)
    assert type(cfg.optimizer) is TunedAdam


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({}, SamudraConfig),
        ({"perceiver": {}}, SamudraMiniConfig),
        ({"embedding_dim": 64}, SamudraMultiConfig),  # also SamudraMini's
    ],
)
def test_a_model_without_a_type_is_the_built_in_its_fields_name(
    tmp_path, fields, expected
):
    path = write_config(tmp_path)
    model = {k: v for k, v in model_of(path).items() if k == "residual"}
    cfg = TrainConfig.from_yaml_and_cli([write_config(tmp_path, model=model | fields)])
    assert type(cfg.model) is expected


def run_cell(source: str, namespace: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run ``source`` as a notebook runs a cell: as module ``__main__``, in the
    notebook's ``namespace``.
    """
    namespace = {"__name__": "__main__"} if namespace is None else namespace
    exec(textwrap.dedent(source), namespace)
    return namespace


SGD_CELL = """
from functools import partial

import torch

import samudra as sam
from samudra.config import OptimizerConfig


@sam.register_optimizer("sgd")
class SGDConfig(OptimizerConfig):
    momentum: float = {momentum}

    def build(self, learning_rate):
        return partial(torch.optim.SGD, lr=learning_rate, momentum=self.momentum)
"""


def test_a_notebook_cell_run_again_replaces_its_type_for_yaml_configs(tmp_path):
    run_cell(SGD_CELL.format(momentum=0.9))
    cell = run_cell(SGD_CELL.format(momentum=0.5))

    cfg = TrainConfig.from_yaml(write_config(tmp_path, optimizer="sgd"))

    assert type(cfg.optimizer) is cell["SGDConfig"]
    assert cast(Any, cfg.optimizer).momentum == 0.5


def test_another_definition_under_a_taken_name_raises_unless_replaced():
    register_gained()
    # A class made in a function is a new definition each call.
    with pytest.raises(ValueError, match="already registered by module tests"):
        register_gained()
    # A notebook's class named like a built-in isn't the built-in run again.
    with pytest.raises(ValueError, match="as samudra.config.AdamConfig"):
        cell = SGD_CELL.format(momentum=0.9).replace('"sgd"', '"adam"')
        run_cell(cell.replace("SGDConfig", "AdamConfig"))
    assert OPTIMIZERS["adam"] is AdamConfig

    other = type("GainedConfig", (SamudraConfig,), {})
    assert sam.register_model("gained", replace=True)(other) is MODELS["gained"]
    with pytest.raises(ValueError, match="already registered as 'gained'"):
        sam.register_model("alias")(other)


def test_a_registry_made_again_in_a_notebook_takes_the_types_registered_after():
    notebook: dict[str, Any] = {"__name__": "__main__"}
    make_registry = """
        import samudra as sam
        from samudra.config_base import BaseConfig

        class PenaltyConfig(BaseConfig):
            type: str = ""

        PENALTIES = sam.new_registry("samudra_test_penalty", PenaltyConfig)
    """
    register_power = """
        @PENALTIES.register("power")
        class PowerConfig(PenaltyConfig):
            exponent: float = {exponent}
    """
    run_cell(make_registry, notebook)
    run_cell(register_power.format(exponent=2.0), notebook)
    # A config holding the registry's slot, whose cell doesn't run again.
    run_cell(
        """
        from typing import Annotated
        from samudra.config import LossConfig

        @sam.register_loss("pointwise")
        class PointwiseConfig(LossConfig):
            penalty: Annotated[PenaltyConfig, PENALTIES.slot]

            def build(self, data, model, device): ...

        @sam.register_loss("pointwise_power")
        class DefaultedConfig(LossConfig):
            penalty: Annotated[PenaltyConfig, PENALTIES.slot] = PowerConfig()

            def build(self, data, model, device): ...
        """,
        notebook,
    )
    pointwise = notebook["PointwiseConfig"]
    defaulted = notebook["DefaultedConfig"]

    run_cell(make_registry, notebook)
    with pytest.raises(ValidationError, match="registered types are \\[\\]"):
        pointwise.model_validate({"penalty": "power"})
    # The default's type is gone too, whether the field is left out or set.
    for value in ({}, {"penalty": {"type": "power"}}):
        with pytest.raises(ValueError, match="registered types are \\[\\]"):
            defaulted.model_validate(value)
    run_cell(register_power.format(exponent=3.0), notebook)

    penalty = pointwise.model_validate({"penalty": "power"}).penalty
    assert type(penalty) is notebook["PowerConfig"] and penalty.exponent == 3.0


def test_isolated_restores_a_replaced_type_and_its_class_s_name():
    class PartConfig(BaseConfig):
        type: str = ""

    with registry.isolated():
        parts = sam.new_registry("samudra_test_part", PartConfig)

        @parts.register("original")
        class Original(PartConfig):
            pass

        with registry.isolated():
            parts.register("original", replace=True)(type("Other", (PartConfig,), {}))
            parts.register("renamed")(Original)

        assert (
            type(TypeAdapter(parts.annotation()).validate_python({"type": "original"}))
            is Original
        )


def test_a_module_that_makes_an_existing_registry_again_does_so_in_each_block(
    tmp_path, monkeypatch
):
    (tmp_path / "samudra_test_plugin_defs.py").write_text(
        textwrap.dedent(
            """
            import samudra as sam
            from pydantic import BaseModel

            class StyleConfig(BaseModel):
                type: str

            STYLES = sam.new_registry("samudra_test_remade", StyleConfig)
            STYLES.register("kept")(type("KeptConfig", (StyleConfig,), {}))
            """
        )
    )
    (tmp_path / "samudra_test_plugin_remakes.py").write_text(
        textwrap.dedent(
            """
            import samudra as sam
            from samudra_test_plugin_defs import StyleConfig

            STYLES = sam.new_registry("samudra_test_remade", StyleConfig)
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    with registry.isolated():
        import samudra_test_plugin_defs as defs  # type: ignore

        for _ in range(2):
            with registry.isolated():
                import samudra_test_plugin_remakes  # type: ignore  # noqa: F401

                assert defs.STYLES.names() == []
            assert defs.STYLES.names() == ["kept"]


def test_isolated_undoes_its_block_even_if_it_raises():
    class PartConfig(BaseConfig):
        type: str = ""

    with pytest.raises(RuntimeError, match="in the block"), registry.isolated():
        register_gained()
        sam.register_optimizer("adam", replace=True)(type("Tuned", (AdamConfig,), {}))
        sam.new_registry("samudra_test_part", PartConfig)
        raise RuntimeError("in the block")

    assert "gained" not in MODELS
    assert "samudra_test_part" not in [r.category for r in registry.registries()]
    # Configs see the restored types again.
    assert type(TrainConfig.from_yaml(TEST_CONFIGS_DIR / DEFAULT_CONFIG).optimizer) is (
        AdamConfig
    )


def test_an_unknown_type_names_the_registered_types_and_how_to_add_one(tmp_path):
    path = write_config(tmp_path)
    path = write_config(tmp_path, model={**model_of(path), "type": "missing"})
    with pytest.raises(ValidationError, match="Unknown model type 'missing'") as error:
        TrainConfig.from_yaml_and_cli([path])
    assert "'samudra'" in str(error.value)
    assert "plugins:" in str(error.value)


PLUGIN = """
import samudra as sam
from samudra.config import SamudraConfig


@sam.register_model("{name}")
class PluginConfig(SamudraConfig):
    carry: bool = True
"""


def write_plugin(tmp_path, monkeypatch, module: str, name: str) -> None:
    (tmp_path / f"{module}.py").write_text(textwrap.dedent(PLUGIN.format(name=name)))
    monkeypatch.syspath_prepend(str(tmp_path))


def test_a_config_s_plugins_load_before_it_validates(tmp_path, monkeypatch):
    write_plugin(tmp_path, monkeypatch, "samudra_test_plugin_listed", "listed")
    path = write_config(tmp_path)
    path = write_config(
        tmp_path,
        plugins=["samudra_test_plugin_listed"],
        model={**model_of(path), "type": "listed"},
    )

    # After `--`, the path is still the config, and its plugins load.
    assert "listed" in TrainConfig.from_yaml_and_cli(["--", path]).model.type
    cfg = TrainConfig.from_yaml_and_cli([path, "--model.carry=false"])
    assert cast(Any, cfg.model).carry is False


def test_a_plugin_file_loads_from_a_path_relative_to_the_config(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    (tmp_path / "exp").mkdir()
    # The plugin imports a module beside it, as a script would.
    (tmp_path / "exp/samudra_test_beside.py").write_text("")
    (tmp_path / "exp/samudra_test_by_path.py").write_text(
        "import samudra_test_beside  # noqa: F401\n"
        + textwrap.dedent(PLUGIN.format(name="by_path"))
    )
    (tmp_path / "configs").mkdir()
    path = write_config(tmp_path / "configs")
    path = write_config(
        tmp_path / "configs",
        plugins=["../exp/samudra_test_by_path.py"],
        model={**model_of(path), "type": "by_path"},
    )
    monkeypatch.chdir(tmp_path / "exp")

    cfg = TrainConfig.from_yaml_and_cli([path])
    assert cfg.model.type == "by_path"
    # The saved config names the file wherever it is read from.
    cfg.save_yaml(tmp_path / "saved.yaml")
    assert TrainConfig.from_yaml(tmp_path / "saved.yaml").plugins == [
        str(tmp_path / "exp/samudra_test_by_path.py")
    ]


def test_the_command_line_adds_plugins_relative_to_the_working_directory(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(sys, "path", list(sys.path))
    (tmp_path / "samudra_test_from_cli.py").write_text(
        textwrap.dedent(PLUGIN.format(name="from_cli"))
    )
    path = write_config(tmp_path)
    monkeypatch.chdir(tmp_path)

    # A control config needn't list the plugin its arm's model comes from.
    cfg = TrainConfig.from_yaml_and_cli(
        [path, "--plugins", "samudra_test_from_cli.py", "--model.type=from_cli"]
    )
    assert cfg.model.type == "from_cli"
    assert cfg.plugins == [str(tmp_path / "samudra_test_from_cli.py")]
    with pytest.raises(ValueError, match="--plugin_sources can't be set"):
        TrainConfig.from_yaml_and_cli([path, "--plugin_sources={}"])


def test_a_plugin_file_named_like_an_imported_module_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    (tmp_path / "json.py").write_text("")
    with pytest.raises(ImportError, match="Rename the file"):
        registry.import_plugins([str(tmp_path / "json.py")])
    (tmp_path / "model.v2.py").write_text("")
    with pytest.raises(ValueError, match="Python identifier"):
        registry.import_plugins([str(tmp_path / "model.v2.py")])


def test_a_plugin_s_own_registry_picks_its_types_by_name(tmp_path, monkeypatch):
    # The plugin guide's example, run as written.
    guide = (Path(__file__).parents[1] / "docs/config.md").read_text()
    section = guide.split("### A plugin's own registry")[1]
    code = re.search(r"```python\n(.*?)```", section, re.DOTALL)
    assert code is not None
    (tmp_path / "samudra_test_plugin_penalties.py").write_text(code.group(1))
    monkeypatch.syspath_prepend(str(tmp_path))
    path = write_config(tmp_path, plugins=["samudra_test_plugin_penalties"])

    def loss_from(penalty: Any) -> Any:
        values = yaml.safe_load(Path(path).read_text())
        values["loss"] = {"type": "pointwise", "penalty": penalty}
        Path(path).write_text(yaml.safe_dump(values))
        return TrainConfig.from_yaml(path).loss

    assert type(loss_from("power").penalty).__name__ == "PowerConfig"
    loss = loss_from({"type": "huber", "delta": 0.5})
    assert cast(Any, loss).penalty.delta == 0.5
    fn = loss.build(cast(Any, None), cast(Any, None), torch.device("cpu"))
    ctx = SimpleNamespace(label_mask=torch.ones(1, 1, 2, 2))
    # Huber with delta 0.5 at an error of 2: 0.5 * (2 - 0.5 / 2).
    assert (
        fn(torch.full((1, 1, 2, 2), 2.0), torch.zeros(1, 1, 2, 2), ctx).item() == 0.875
    )
    with pytest.raises(ValidationError, match="Unknown penalty type 'cubic'") as error:
        loss_from("cubic")
    assert "penalty registry's `register` decorator" in str(error.value)
    with pytest.raises(TypeError):
        sam.new_registry("not_a_config", cast(Any, lambda: None))  # mypy rejects it too
    with pytest.raises(ValueError, match="already exists"):
        existing = registry.registries()[0]
        sam.new_registry(existing.category, existing.base)


def test_plugins_loaded_in_an_isolated_block_load_again_in_the_next(
    tmp_path, monkeypatch
):
    (tmp_path / "samudra_test_plugin_pkg").mkdir()
    (tmp_path / "samudra_test_plugin_pkg/__init__.py").write_text("")
    (tmp_path / "samudra_test_plugin_pkg/models.py").write_text(
        textwrap.dedent(PLUGIN.format(name="packaged"))
    )
    write_plugin(tmp_path, monkeypatch, "samudra_test_plugin_installed", "installed")
    entry_point = SimpleNamespace(
        module="samudra_test_plugin_installed",
        dist=None,
        load=lambda: importlib.import_module("samudra_test_plugin_installed"),
    )
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [entry_point])
    monkeypatch.setattr(registry, "_entry_points_loaded", False)

    for _ in range(2):
        with registry.isolated():
            # The form that reads the package's attribute before sys.modules.
            from samudra_test_plugin_pkg import models  # type: ignore  # noqa: F401

            registry.load_entry_points()
            assert "packaged" in MODELS and "installed" in MODELS


def test_a_module_that_only_makes_a_registry_makes_it_again_in_the_next_block(
    tmp_path, monkeypatch
):
    (tmp_path / "samudra_test_plugin_declares.py").write_text(
        textwrap.dedent(
            """
            import samudra as sam
            from pydantic import BaseModel

            class StyleConfig(BaseModel):
                type: str

            STYLES = sam.new_registry("samudra_test_style", StyleConfig)
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    for _ in range(2):
        with registry.isolated():
            import samudra_test_plugin_declares as declares  # type: ignore

            assert declares.STYLES in registry.registries()


def test_an_installed_package_s_entry_point_registers_and_is_recorded(
    tmp_path, monkeypatch
):
    write_plugin(tmp_path, monkeypatch, "samudra_test_plugin_installed", "installed")
    # An installed package's entry point, as importlib.metadata lists it.
    entry_point = SimpleNamespace(
        module="samudra_test_plugin_installed",
        dist=SimpleNamespace(name="ocean-memory", version="0.1.0"),
        load=lambda: importlib.import_module("samudra_test_plugin_installed"),
    )
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda group: [entry_point] if group == registry.ENTRY_POINT_GROUP else [],
    )
    monkeypatch.setattr(registry, "_entry_points_loaded", False)
    path = write_config(tmp_path)
    path = write_config(tmp_path, model={**model_of(path), "type": "installed"})

    cfg = TrainConfig.from_yaml_and_cli([path])
    cfg.save_yaml(tmp_path / "saved.yaml")

    with open(tmp_path / "saved.yaml") as f:
        saved = yaml.safe_load(f)
    assert saved["plugin_sources"] == {
        "model/installed": "ocean-memory 0.1.0 (module samudra_test_plugin_installed)"
    }
    assert TrainConfig.from_yaml(tmp_path / "saved.yaml").model == cfg.model


def test_samudra_plugins_lists_each_type_and_where_it_came_from(
    tmp_path, monkeypatch, capsys
):
    write_plugin(tmp_path, monkeypatch, "samudra_test_plugin_cli", "from_cli")
    monkeypatch.setattr(sys, "argv", ["samudra", "plugins", "samudra_test_plugin_cli"])

    main()

    listed = capsys.readouterr().out
    assert "from_cli             module samudra_test_plugin_cli" in listed
    assert "samudra_mini" in listed

    monkeypatch.setattr(sys, "argv", ["samudra", "plugins", "--help"])
    with pytest.raises(SystemExit) as exit_:
        main()
    assert exit_.value.code == 0
    assert "usage: samudra plugins" in capsys.readouterr().out


def test_an_installed_plugin_that_fails_to_load_fails_every_load(tmp_path, monkeypatch):
    def fail():
        raise ImportError("broken plugin")

    broken = SimpleNamespace(module="broken", dist=None, load=fail)
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: [broken])
    monkeypatch.setattr(registry, "_entry_points_loaded", False)
    path = write_config(tmp_path)

    for _ in range(2):
        with pytest.raises(ImportError, match="broken plugin"):
            TrainConfig.from_yaml(path)


def test_a_plugin_s_modules_are_those_that_register_its_types(tmp_path, monkeypatch):
    # A fresh process imports these to know the plugin's types, so they must be
    # the modules that register them, not only those that define them.
    (tmp_path / "samudra_test_plugin_defs.py").write_text(
        "from samudra.config import SamudraConfig\n\n\n"
        "class DefinedConfig(SamudraConfig):\n    pass\n"
    )
    # A module that replaces one of them partway through the module that
    # registers them: a fresh process must import the registering module first.
    (tmp_path / "samudra_test_plugin_a_override.py").write_text(
        "import samudra as sam\n"
        "from samudra_test_plugin_defs import DefinedConfig\n\n"
        'sam.register_model("defined", replace=True)(\n'
        '    type("OverrideConfig", (DefinedConfig,), {})\n'
        ")\n"
    )
    (tmp_path / "samudra_test_plugin_regs.py").write_text(
        "import samudra as sam\n"
        "from samudra_test_plugin_defs import DefinedConfig\n\n"
        'sam.register_model("defined")(DefinedConfig)\n'
        "import samudra_test_plugin_a_override\n"
        'sam.register_model("kept")(type("KeptConfig", (DefinedConfig,), {}))\n'
    )
    # And a module whose only type another replaces wholly, later: a fresh
    # process still imports it, first, or importing it again collides.
    write_plugin(tmp_path, monkeypatch, "samudra_test_plugin_z_whole", "whole")
    (tmp_path / "samudra_test_plugin_b_replacer.py").write_text(
        "import samudra as sam\n"
        "from samudra_test_plugin_defs import DefinedConfig\n\n"
        'sam.register_model("whole", replace=True)(\n'
        '    type("ReplacerConfig", (DefinedConfig,), {})\n'
        ")\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    registry.import_plugins(
        [
            "samudra_test_plugin_regs",
            "samudra_test_plugin_z_whole",
            "samudra_test_plugin_b_replacer",
        ]
    )

    assert registry.plugin_modules() == [
        "samudra_test_plugin_regs",
        "samudra_test_plugin_a_override",
        "samudra_test_plugin_z_whole",
        "samudra_test_plugin_b_replacer",
    ]


def test_a_plugin_that_fails_partway_registers_nothing(tmp_path, monkeypatch):
    # So a fixed copy loads in the same process without colliding with itself.
    # A type it registers through a chain of imports (partway imports middle,
    # which imports helper, which registers) is taken back with it.
    write_plugin(tmp_path, monkeypatch, "samudra_test_plugin_helper", "helper")
    (tmp_path / "samudra_test_plugin_middle.py").write_text(
        "import samudra_test_plugin_helper\n"
    )
    write_plugin(tmp_path, monkeypatch, "samudra_test_plugin_partway", "partway")
    module = tmp_path / "samudra_test_plugin_partway.py"
    fixed = (
        "import samudra_test_plugin_middle\n"
        + module.read_text()
        + "\nfrom samudra.config_base import BaseConfig\n"
        + "\nclass PartConfig(BaseConfig):\n    type: str = ''\n"
        + "\nPARTS = sam.new_registry('samudra_test_part', PartConfig)\n"
    )
    module.write_text(fixed + "\nraise RuntimeError('typo')\n")
    categories = lambda: [r.category for r in registry.registries()]  # noqa: E731

    with pytest.raises(RuntimeError, match="typo"):
        registry.import_plugins(["samudra_test_plugin_partway"])
    assert "partway" not in MODELS and "helper" not in MODELS
    assert "samudra_test_part" not in categories()

    module.write_text(fixed)
    registry.import_plugins(["samudra_test_plugin_partway"])
    assert "partway" in MODELS and "helper" in MODELS
    assert categories().count("samudra_test_part") == 1


def test_a_model_may_build_its_own_emulator_without_a_network_hook(tmp_path):
    @sam.register_model("own_build")
    class OwnBuildConfig(BaseModelConfig):
        def build(self, data):
            return "built"

    cfg = TrainConfig.from_yaml(write_config(tmp_path, model={"type": "own_build"}))
    assert cfg.model.build(cast(Any, None)) == "built"


@pytest.mark.parametrize(
    "data_source,config_name",
    [("mock-om4", "train_default_2step.yaml")],
    indirect=True,
)
def test_a_plugin_network_is_built_for_the_data_s_channels_steps_and_grid(
    train_config,
):
    specs: list[sam.NetworkSpec] = []

    @sam.register_model("pointwise")
    class PointwiseConfig(BaseModelConfig):
        def build_network(self, spec):
            specs.append(spec)
            return torch.nn.Conv2d(
                spec.history_channels + spec.forcing_channels, spec.out_channels, 1
            )

    cfg = TrainConfig.model_validate(
        {
            **train_config.model_dump(),
            # Two input steps, so history and output channels differ.
            "data": {**train_config.data.model_dump(), "input_steps": 2},
            "model": {"type": "pointwise"},
        }
    )
    data = cfg.data.build(cfg.experiment.resolved_data_root, include_inference=False)
    with MultitonScope():
        emulator = cfg.model.build(data)

    prognostic = len(data.layout.prognostic_var_names)
    forcing = len(data.layout.boundary_var_names)
    assert specs == [
        sam.NetworkSpec(
            history_channels=2 * prognostic,
            forcing_channels=2 * forcing,
            out_channels=data.output_steps * prognostic,
            input_steps=2,
            output_steps=data.output_steps,
            grid_shapes=(
                (data.primary_source.grid_size[0], data.primary_source.grid_size[1]),
            ),
            grid_type=data.layout.grid_type,
        )
    ]
    assert isinstance(emulator.network, torch.nn.Conv2d)


def test_a_spec_for_data_takes_its_steps_and_grid_from_the_data():
    layout = SimpleNamespace(
        prognostic_var_names=["thetao_0", "so_0"],
        boundary_var_names=["tauuo"],
        grid_type="tripolar",
    )
    data = SimpleNamespace(
        layout=layout,
        input_steps=2,
        output_steps=2,
        in_channels=6,
        out_channels=4,
        train_sources=[SimpleNamespace(grid_size=[3, 5])],
    )

    spec = sam.NetworkSpec.for_data(data)  # type: ignore[arg-type]

    assert (spec.history_channels, spec.forcing_channels, spec.out_channels) == (
        4,
        2,
        4,
    )
    assert (spec.input_steps, spec.output_steps) == (2, 2)
    assert spec.grid_shapes == ((3, 5),)
    assert spec.grid_type == "tripolar"


@pytest.mark.parametrize(
    "change",
    [
        {"input_steps": True},
        {"grid_shapes": ((4, 8, 2),)},
        {"grid_shapes": ((4.5, 8),)},
        {"grid_type": "healpix"},
    ],
    ids=["bool-steps", "3d-shape", "float-size", "grid-type"],
)
def test_a_spec_refuses_fields_that_disagree(change):
    fields = dict(
        history_channels=2,
        forcing_channels=1,
        out_channels=2,
        input_steps=1,
        output_steps=2,
        grid_shapes=((4, 8),),
        grid_type="gaussian",
    )
    with pytest.raises(ValueError):
        sam.NetworkSpec(**{**fields, **change})


def test_a_registered_padding_is_built_for_the_network_s_grid_and_reaches_every_block():
    class OpenBoundaries(Padding):
        def forward(self, x, n):
            return F.pad(x, (n, n, n, n), mode="replicate") if n else x

    specs: list[sam.NetworkSpec] = []

    @sam.register_padding("open")
    class OpenConfig(PaddingConfig):
        def build(self, spec):
            specs.append(spec)
            return OpenBoundaries()

    config = SamudraConfig.model_validate(
        {"unet": {"ch_width": [2], "dilation": [1], "n_layers": [1]}, "pad": "open"}
    )
    spec = sam.NetworkSpec(
        history_channels=1,
        forcing_channels=1,
        out_channels=1,
        input_steps=1,
        output_steps=1,
        grid_shapes=((4, 8),),
        grid_type="tripolar",
    )
    network = config.build_network(spec)

    assert specs == [spec]
    paddings = [m for m in network.modules() if isinstance(m, Padding)]
    assert paddings and all(isinstance(m, OpenBoundaries) for m in paddings)
    assert SamudraConfig.model_validate(config.model_dump()) == config


def register_open_padding() -> None:
    @sam.register_padding("open")
    class OpenConfig(PaddingConfig):
        def build(self, spec):
            raise NotImplementedError


def test_a_command_line_object_of_another_type_replaces_the_config_s(tmp_path):
    register_open_padding()
    # A model and a padding without `type:`, as the presets write them; their
    # fields would fail another type's validation if they merged into it.
    model = model_of(write_config(tmp_path)) | {"pad": {"mode": "reflect"}}
    path = write_config(tmp_path, model=model)
    arm = tmp_path / "arm.yaml"
    arm.write_text(yaml.safe_dump({"type": "samudra_mini"}))

    assert type(TrainConfig.from_yaml_and_cli([path, f"--model=@{arm}"]).model) is (
        SamudraMiniConfig
    )
    cfg = TrainConfig.from_yaml_and_cli([path, "--model.pad.type=open"])
    assert cast(Any, cfg.model).pad.type == "open"
    assert cast(Any, cfg.model).last_kernel_size == 3  # The model's other fields


def test_a_command_line_type_keeps_the_fields_it_shares_with_the_config_s(tmp_path):
    path = write_config(tmp_path, optimizer={"weight_decay": 0.05})

    cfg = TrainConfig.from_yaml_and_cli([path, "--optimizer.type=adamw"])

    assert type(cfg.optimizer) is AdamWConfig
    assert cfg.optimizer.weight_decay == 0.05


def test_a_command_line_object_of_the_type_a_config_infers_merges_into_it(tmp_path):
    model = model_of(write_config(tmp_path)) | {"pad": {"mode": "reflect"}}
    path = write_config(tmp_path, model=model)

    cfg = TrainConfig.from_yaml_and_cli(
        [path, '--model={"type": "samudra", "last_kernel_size": 5}']
    )

    assert cast(Any, cfg.model).last_kernel_size == 5
    assert cast(Any, cfg.model).pad.mode == "reflect"


def test_a_slot_keeps_its_field_settings_when_types_are_added():
    def gained_by_default(value: Any) -> Any:
        return {"type": "gained", **value} if isinstance(value, dict) else value

    def not_mini(value: Any) -> Any:
        assert not isinstance(value, SamudraMiniConfig), "no mini"
        return value

    NotMini = Annotated[BaseModelConfig, MODELS.slot, AfterValidator(not_mini)]

    class Run(TopLevelConfig):
        architecture: Annotated[
            BaseModelConfig, MODELS.slot, BeforeValidator(gained_by_default)
        ] = Field(alias="arch")
        spare: NotMini | None = None
        others: list[NotMini] = []

    registry._rebuild_configs()
    register_gained()

    # The alias stays, and the field's validator still sees the input first.
    run = Run.model_validate({"arch": {}})
    assert type(run.architecture).__name__ == "GainedConfig"
    # Validators beside optional and list slots still apply to each type.
    for checked in ({"spare": "samudra_mini"}, {"others": ["samudra_mini"]}):
        with pytest.raises(ValidationError, match="no mini"):
            Run.model_validate({"arch": {}, **checked})
    assert Run.model_validate({"arch": {}, "spare": None}).spare is None


def test_a_slot_default_takes_updates_of_its_own_type_only():
    class Run(TopLevelConfig):
        optimizer: Annotated[OptimizerConfig, OPTIMIZERS.slot] = AdamConfig(
            weight_decay=0.3
        )

    registry._rebuild_configs()

    assert Run().optimizer == AdamConfig(weight_decay=0.3)
    assert Run.model_validate({"optimizer": {"eps": 1e-6}}).optimizer == AdamConfig(
        weight_decay=0.3, eps=1e-6
    )
    assert (
        Run.model_validate({"optimizer": {"type": "adamw"}}).optimizer == AdamWConfig()
    )


def test_old_objective_settings_configure_the_rollout_objective(tmp_path):
    path = write_config(tmp_path)
    model = {**model_of(path), "gradient_detach_interval": 3}
    path = write_config(tmp_path, model=model, delayed_loss_estimate=True)

    objective = TrainConfig.from_yaml(path).objective

    assert objective == RolloutObjectiveConfig(
        detach_every=3, delayed_loss_estimate=True
    )
    path = write_config(
        tmp_path,
        model=model,
        objective={"type": "rollout", "detach_every": 2},
    )
    with pytest.raises(ValidationError, match="old spelling says 3"):
        TrainConfig.from_yaml(path)
