# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The names ``samudra`` exports, which load on first use."""

import samudra as sam


def test_every_public_name_loads():
    assert {"ModelBatch", "TrainBatchOutput", "new_registry"} <= set(sam.__all__)
    for name in sam.__all__:
        assert getattr(sam, name) is not None, name
