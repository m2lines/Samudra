# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import samudra.testing
from samudra.train import build_trainer
from samudra.utils.multiton import MultitonScope
from tests.conftest import cache_dir


def test_a_plugin_s_tests_train_on_the_mock_data_with_the_test_config(
    pytestconfig, tmp_path
):
    data_root = samudra.testing.mock_om4(cache_dir(pytestconfig))
    cfg = samudra.testing.mock_train_config(
        data_root,
        tmp_path,
        ["--epochs=1", "--experiment.name=plugin", "--data.loading.num_workers=0"],
    )
    with MultitonScope():
        trainer = build_trainer(cfg)
        trainer.fit(cfg.epochs)

    assert (tmp_path / "plugin" / "saved_nets" / "ckpt.pt").is_file()
