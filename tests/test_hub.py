# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""Sharing emulators: save_pretrained, push_to_hub and from_pretrained."""

import shutil
import textwrap

import huggingface_hub
import pytest
import torch

import samudra as sam
import samudra.testing
from samudra.config import TrainConfig

PLUGIN = textwrap.dedent(
    """
    import torch
    from torch import nn

    import samudra as sam
    from samudra.config import BaseModelConfig


    class Pointwise(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.net = nn.Conv2d(in_channels, out_channels, 1)

        def forward(self, history, forcing, ctx):
            return self.net(torch.cat([history, forcing], dim=1))


    @sam.register_model("hub_test_pointwise")
    class PointwiseConfig(BaseModelConfig):
        def build_network(self, spec):
            return Pointwise(spec.history_channels + spec.forcing_channels, spec.out_channels)
    """
)


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    return samudra.testing.mock_om4(tmp_path_factory.getbasetemp().parent / "data")


def _built(cfg: TrainConfig):
    data = cfg.data.build(cfg.experiment.resolved_data_root, include_inference=False)
    emulator = cfg.model.build(data)
    with torch.no_grad():  # Distinct from a fresh build's weights.
        for parameter in emulator.parameters():
            parameter.add_(torch.randn_like(parameter))
    return data, emulator


def _same_weights(a: torch.nn.Module, b: torch.nn.Module) -> None:
    left, right = dict(a.named_parameters()), dict(b.named_parameters())
    assert left.keys() == right.keys()
    for name in left:
        torch.testing.assert_close(left[name], right[name], msg=name)


def test_a_saved_emulator_loads_with_its_weights_and_data(data_root, tmp_path):
    cfg = samudra.testing.mock_train_config(data_root, tmp_path / "run")
    data, emulator = _built(cfg)
    emulator.save_pretrained(tmp_path / "pretrained", config=cfg)

    loaded_data = sam.OceanData.from_pretrained(
        tmp_path / "pretrained", data_root=data_root
    )
    loaded = sam.Emulator.from_pretrained(
        tmp_path / "pretrained", data=loaded_data, data_root=data_root
    )

    _same_weights(emulator, loaded)
    assert not loaded.training
    assert loaded_data.layout == data.layout


def test_a_plugin_s_model_travels_with_it_but_loads_only_when_trusted(
    data_root, tmp_path
):
    plugin = tmp_path / "plugin_src" / "hub_test_plugin.py"
    plugin.parent.mkdir()
    plugin.write_text(PLUGIN)
    with sam.registry.isolated():
        cfg = samudra.testing.mock_train_config(
            data_root,
            tmp_path / "run",
            [f"--plugins={plugin}", "--model.type=hub_test_pointwise"],
        )
        _, emulator = _built(cfg)
        emulator.save_pretrained(tmp_path / "pretrained", config=cfg)
    # The original file is gone: the repo's copy is what loads.
    shutil.rmtree(plugin.parent)

    with sam.registry.isolated():
        with pytest.raises(ValueError, match="trust_remote_code"):
            sam.Emulator.from_pretrained(tmp_path / "pretrained", data_root=data_root)
        loaded = sam.Emulator.from_pretrained(
            tmp_path / "pretrained", data_root=data_root, trust_remote_code=True
        )
        _same_weights(emulator, loaded)


def test_a_type_defined_in_a_script_can_t_be_saved(data_root, tmp_path):
    with sam.registry.isolated():
        # As a notebook cell does: the registering module is __main__.
        exec(PLUGIN, {"__name__": "__main__"})
        cfg = samudra.testing.mock_train_config(
            data_root, tmp_path / "run", ["--model.type=hub_test_pointwise"]
        )
        _, emulator = _built(cfg)
        with pytest.raises(ValueError, match="plugin"):
            emulator.save_pretrained(tmp_path / "pretrained", config=cfg)


def test_an_emulator_pushed_to_the_hub_loads_from_it_by_name(
    data_root, tmp_path, monkeypatch
):
    hub = tmp_path / "hub"

    class FakeApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, repo_id, private=None, exist_ok=False):
            (hub / repo_id).mkdir(parents=True, exist_ok=exist_ok)

        def upload_folder(self, repo_id, folder_path, revision=None, commit_message=""):
            shutil.copytree(folder_path, hub / repo_id, dirs_exist_ok=True)
            return f"https://huggingface.co/{repo_id}/commit/0"

    def snapshot_download(repo_id, revision=None, token=None):
        return str(hub / repo_id)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    cfg = samudra.testing.mock_train_config(data_root, tmp_path / "run")
    _, emulator = _built(cfg)

    emulator.push_to_hub("me/mock-emulator", config=cfg)

    assert "from_pretrained" in (hub / "me/mock-emulator/README.md").read_text()
    _same_weights(
        emulator, sam.Emulator.from_pretrained("me/mock-emulator", data_root=data_root)
    )
