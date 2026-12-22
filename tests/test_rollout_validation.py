# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from samudra.utils.rollout_validation import RolloutValidationSpec


def test_rollout_validation_spec_resolves_day_horizon_to_model_steps():
    target_times = np.array(
        [
            np.datetime64("2026-01-02"),
            np.datetime64("2026-01-03"),
            np.datetime64("2026-01-04"),
            np.datetime64("2026-01-05"),
        ]
    )

    spec = RolloutValidationSpec.from_day_horizon(
        days=3,
        start_time=np.datetime64("2026-01-01"),
        target_times=target_times,
        output_steps=2,
    )

    assert spec == RolloutValidationSpec(
        label="3d",
        model_steps=1,
        target_timesteps=2,
        first_lead_days=1.0,
        last_lead_days=2.0,  # Day 3 is the first half of the next model call.
    )


@pytest.mark.parametrize("requested,model_steps,last_lead", [(1, 1, 2.0), (-1, 2, 4.0)])
def test_rollout_validation_spec_records_leads_for_model_steps(
    requested, model_steps, last_lead
):
    start_time = np.datetime64("2026-01-01")
    spec = RolloutValidationSpec.from_model_steps(
        requested_steps=requested,
        available_steps=2,
        start_time=start_time,
        # The fifth time doesn't fill a third model call, so it is never scored.
        target_times=start_time + np.arange(1, 6) * np.timedelta64(1, "D"),
        output_steps=2,
    )

    assert spec == RolloutValidationSpec(
        label="steps",
        model_steps=model_steps,
        target_timesteps=model_steps * 2,
        first_lead_days=1.0,
        last_lead_days=last_lead,
    )


def test_rollout_validation_spec_rejects_uncovered_day_horizon():
    with pytest.raises(ValueError, match="val_time only covers"):
        RolloutValidationSpec.from_day_horizon(
            days=10,
            start_time=np.datetime64("2026-01-01"),
            target_times=np.array([np.datetime64("2026-01-02")]),
            output_steps=1,
        )


@pytest.mark.parametrize("chunk_sizes", [[3], [1, 2]])
def test_rollout_score_averages_normalized_rmse_over_times_and_channels(chunk_sizes):
    from types import SimpleNamespace
    from typing import Any, cast

    import torch
    import xarray as xr

    from samudra.aggregator.validate.rollout import RolloutValidationAggregator
    from samudra.utils.output import ModelInferenceOutput

    # Different raw scales must not change equal weighting in normalized space.
    preprocessor = SimpleNamespace(
        prognostic_mask=torch.tensor([[[True, False]], [[True, False]]]),
        unnormalize_tensor_prognostic=lambda x, **kwargs: (
            x * torch.tensor([2.0, 100.0]).reshape(1, 1, 2, 1, 1)
        ),
    )
    aggregator = RolloutValidationAggregator(
        output_steps=2,
        area_weights=torch.ones(1, 2),
        preprocessor=cast(Any, preprocessor),
        data_layout=cast(Any, None),  # Surface variables need no depth metadata.
        prognostic_var_names=cast(Any, ("zos", "hfds")),
        distributed_reduce=False,
    )
    prediction = (
        torch.arange(1.0, 13.0).reshape(3, 4, 1, 1).expand(-1, -1, -1, 2).clone()
    )
    prediction[..., 1] = float("nan")  # Land does not contribute.
    start = 0
    for size in chunk_sizes:
        chunk = prediction[start : start + size]
        aggregator.record_batch(
            ModelInferenceOutput(chunk, torch.zeros_like(chunk), xr.DataArray())
        )
        start += size
    logs = aggregator.get_logs("rollout_val/360d")
    assert logs["rollout_val/360d/normalized_rmse/channel_mean"] == pytest.approx(6.5)
    assert (
        logs["rollout_val/360d/weighted_rmse/zos"]
        != logs["rollout_val/360d/weighted_rmse/hfds"]
    )

    prediction[0, 0, 0, 0] = float("nan")  # Invalid ocean values invalidate the score.
    aggregator.record_batch(
        ModelInferenceOutput(
            prediction[:1], torch.zeros_like(prediction[:1]), xr.DataArray()
        )
    )
    assert not np.isfinite(
        aggregator.get_logs("rollout_val")["rollout_val/normalized_rmse/channel_mean"]
    )


def test_rollout_global_mean_error_cancels_opposite_errors_that_rmse_counts():
    from types import SimpleNamespace
    from typing import Any, cast

    import torch
    import xarray as xr

    from samudra.aggregator.validate.rollout import RolloutValidationAggregator
    from samudra.utils.output import ModelInferenceOutput

    preprocessor = SimpleNamespace(
        prognostic_mask=torch.ones((2, 1, 2), dtype=torch.bool),
        unnormalize_tensor_prognostic=lambda x, **kwargs: x
        * torch.tensor([2.0, 100.0]).reshape(1, 1, 2, 1, 1),
    )
    aggregator = RolloutValidationAggregator(
        output_steps=1,
        area_weights=torch.ones(1, 2),
        preprocessor=cast(Any, preprocessor),
        data_layout=cast(Any, None),
        prognostic_var_names=cast(Any, ("zos", "hfds")),
        distributed_reduce=False,
    )
    # zos errs +1 and -1 (cancelling); hfds errs +1 everywhere (shared).
    prediction = torch.tensor([[[[1.0, -1.0]], [[1.0, 1.0]]]]).repeat(3, 1, 1, 1)
    aggregator.record_batch(
        ModelInferenceOutput(prediction, torch.zeros_like(prediction), xr.DataArray())
    )
    logs = aggregator.get_logs("v")
    assert logs["v/weighted_rmse/zos"] == pytest.approx(2.0)
    assert logs["v/global_mean_error/zos"] == pytest.approx(0.0)
    assert logs["v/global_mean_error/hfds"] == pytest.approx(100.0)
    assert logs["v/normalized_global_mean_error/channel_rms"] == pytest.approx(0.5**0.5)

    prediction[0, 0, 0, 0] = float("nan")  # A NaN ocean value is not skipped.
    aggregator.record_batch(
        ModelInferenceOutput(
            prediction[:1], torch.zeros_like(prediction[:1]), xr.DataArray()
        )
    )
    assert not np.isfinite(aggregator.get_logs("v")["v/global_mean_error/zos"])


def test_rollout_global_mean_error_skips_a_fully_dry_level():
    from types import SimpleNamespace
    from typing import Any, cast

    import torch
    import xarray as xr

    from samudra.aggregator.validate.rollout import RolloutValidationAggregator
    from samudra.utils.output import ModelInferenceOutput

    mask = torch.ones((2, 1, 2), dtype=torch.bool)
    mask[1] = False  # thetao_1 has no ocean.
    preprocessor = SimpleNamespace(
        prognostic_mask=mask,
        unnormalize_tensor_prognostic=lambda x, **kwargs: x.masked_fill(
            ~mask, float("nan")
        ),
    )
    aggregator = RolloutValidationAggregator(
        output_steps=1,
        area_weights=torch.ones(1, 2),
        preprocessor=cast(Any, preprocessor),
        data_layout=cast(
            Any, SimpleNamespace(depth_levels=[5.0, 15.0], depth_thickness=[10.0, 10.0])
        ),
        prognostic_var_names=cast(Any, ("thetao_0", "thetao_1")),
        distributed_reduce=False,
    )
    prediction = torch.zeros((3, 2, 1, 2))
    aggregator.record_batch(
        ModelInferenceOutput(prediction, torch.zeros_like(prediction), xr.DataArray())
    )
    logs = aggregator.get_logs("v")
    assert logs["v/global_mean_error/thetao/depth_band/upper"] == 0.0
    assert logs["v/normalized_global_mean_error/channel_rms"] == 0.0
    assert "v/global_mean_error/thetao_1" not in logs
