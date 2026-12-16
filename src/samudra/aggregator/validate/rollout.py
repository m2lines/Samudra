# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

import re

import torch
from einops import rearrange

from samudra.aggregator.metrics import area_weighted_mean, area_weighted_rmse
from samudra.constants import DataLayout, PrognosticVarNames
from samudra.utils.data import BatchPreprocessor
from samudra.utils.device import get_device
from samudra.utils.distributed import all_reduce_mean
from samudra.utils.output import ModelInferenceOutput


class _MeanStepAreaWeightedRmse:
    """Accumulates the mean of per-step area-weighted RMSE values."""

    def __init__(self, area_weights: torch.Tensor, *, distributed_reduce: bool = True):
        self._area_weights = area_weights
        self._distributed_reduce = distributed_reduce
        self._rmse_sum = torch.tensor(0.0, device=get_device())
        self._n_steps = torch.tensor(0.0, device=get_device())

    def record(self, target: torch.Tensor, gen: torch.Tensor):
        if target.shape != gen.shape:
            raise RuntimeError(
                f"target and gen must have the same shape, got {target.shape} "
                f"and {gen.shape}"
            )
        rmse_by_step = area_weighted_rmse(target, gen, self._area_weights)
        finite_rmse = rmse_by_step[torch.isfinite(rmse_by_step)]

        self._rmse_sum = self._rmse_sum.to(rmse_by_step.device)
        self._n_steps = self._n_steps.to(rmse_by_step.device)
        self._rmse_sum += finite_rmse.sum()
        self._n_steps += finite_rmse.numel()

    def rmse(self) -> torch.Tensor:
        rmse_sum = self._rmse_sum.detach()
        n_steps = self._n_steps.detach()
        if self._distributed_reduce:
            rmse_sum = all_reduce_mean(rmse_sum)
            n_steps = all_reduce_mean(n_steps)
        if n_steps == 0:
            return torch.tensor(float("nan"), device=rmse_sum.device)
        return rmse_sum / n_steps


class _MeanStepAreaWeightedBias:
    """Accumulates the mean over steps of the area-weighted global-mean error.

    Unlike RMSE, the signed global mean lets errors of opposite sign cancel, as
    they do in an integral such as heat content, so it shows drift that RMSE
    hides under weather-scale error.
    """

    def __init__(self, area_weights: torch.Tensor, *, distributed_reduce: bool = True):
        self._area_weights = area_weights
        self._distributed_reduce = distributed_reduce
        self._bias_sum = torch.tensor(0.0, device=get_device())
        self._n_steps = torch.tensor(0.0, device=get_device())

    def record(self, target: torch.Tensor, gen: torch.Tensor):
        if target.shape != gen.shape:
            raise RuntimeError(
                f"target and gen must have the same shape, got {target.shape} "
                f"and {gen.shape}"
            )
        bias_by_step = area_weighted_mean(
            gen - target, self._area_weights.to(target.device)
        )
        self._bias_sum = self._bias_sum.to(bias_by_step.device) + bias_by_step.sum()
        self._n_steps = self._n_steps.to(bias_by_step.device) + bias_by_step.numel()

    def bias(self) -> torch.Tensor:
        bias_sum, n_steps = self._bias_sum.detach(), self._n_steps.detach()
        if self._distributed_reduce:
            bias_sum = all_reduce_mean(bias_sum)
            n_steps = all_reduce_mean(n_steps)
        if n_steps == 0:
            return torch.tensor(float("nan"), device=bias_sum.device)
        return bias_sum / n_steps


def _split_depth_name(name: str) -> tuple[str, str | None]:
    match = re.match(r"^(?P<base>.+)_(?P<depth>[0-9]+)$", name)
    if match is None:
        return name, None
    return match.group("base"), match.group("depth")


def _depth_band(depth_index: int | None, data_layout: DataLayout) -> str:
    if depth_index is None:
        return "surface"
    depth = data_layout.depth_levels[depth_index]
    if depth < 700:
        return "upper"
    if depth < 2000:
        return "middle"
    return "deep"


def _depth_weight(depth_index: int | None, data_layout: DataLayout) -> float:
    if depth_index is None:
        return 1.0
    return float(data_layout.depth_thickness[depth_index])


def _get_raw_rollout_dict(
    data: torch.Tensor,
    *,
    output_steps: int,
    preprocessor: BatchPreprocessor,
    field_names: tuple[str, ...],
) -> dict[str, torch.Tensor]:
    data_reshaped = rearrange(
        data,
        "n (hi c) h w -> (n hi) c h w",
        hi=output_steps,
    ).unsqueeze(0)
    data_unnorm = preprocessor.unnormalize_tensor_prognostic(
        data_reshaped,
        fill_value=float("nan"),
    )
    if data_unnorm.shape[2] != len(field_names):
        raise RuntimeError(
            f"Expected {len(field_names)} prognostic channels, got "
            f"{data_unnorm.shape[2]}"
        )
    return {
        name: data_unnorm[:, :, channel] for channel, name in enumerate(field_names)
    }


class RolloutValidationAggregator:
    """Aggregates raw-field RMSE over an autoregressive validation rollout."""

    def __init__(
        self,
        *,
        output_steps: int,
        area_weights: torch.Tensor,
        preprocessor: BatchPreprocessor,
        data_layout: DataLayout,
        prognostic_var_names: PrognosticVarNames,
        distributed_reduce: bool = True,
    ):
        self._area_weights = area_weights
        self._distributed_reduce = distributed_reduce
        self._normalized_rmse_sum = torch.tensor(0.0, device=area_weights.device)
        self._normalized_rmse_count = 0
        self.output_steps = output_steps
        self._preprocessor = preprocessor
        self._data_layout = data_layout
        self._raw_field_names = tuple(prognostic_var_names)
        self._field_metrics = {
            name: _MeanStepAreaWeightedRmse(
                area_weights, distributed_reduce=distributed_reduce
            )
            for name in self._raw_field_names
        }
        self._field_biases = {
            name: _MeanStepAreaWeightedBias(
                area_weights, distributed_reduce=distributed_reduce
            )
            for name in self._raw_field_names
        }
        # Every rank holds a sum, so all of them enter the same reductions.
        self._normalized_bias_sum = torch.zeros(
            len(self._raw_field_names), device=area_weights.device
        )
        self._normalized_bias_steps = 0
        # Each channel's wet area, so depth bands can weight levels by volume.
        wet = preprocessor.prognostic_mask.to(area_weights.device).float()
        self._wet_area = (wet * area_weights).sum(dim=(-2, -1))

    def record_batch(self, data: ModelInferenceOutput):
        if len(data.prediction) == 0:
            raise ValueError("No prediction values in data")
        if len(data.target) == 0:
            raise ValueError("No target values in data")

        # Inputs are already normalized. Reduce space first, then average RMSE
        # equally over channels and target times (not an RMSE of pooled errors).
        error = rearrange(
            data.prediction - data.target,
            "n (t c) h w -> (n t) c h w",
            t=self.output_steps,
        )
        wet = self._preprocessor.prognostic_mask.to(error.device).bool()
        # Non-finite ocean predictions must never improve a checkpoint score.
        error = torch.where(torch.isfinite(error), error, float("inf"))
        error = error.masked_fill(~wet, float("nan"))
        rmse = area_weighted_rmse(torch.zeros_like(error), error, self._area_weights)
        self._normalized_rmse_sum = (
            self._normalized_rmse_sum.to(error.device) + rmse.sum()
        )
        self._normalized_rmse_count += rmse.numel()
        bias = area_weighted_mean(error, self._area_weights.to(error.device))
        self._normalized_bias_sum = self._normalized_bias_sum.to(
            bias.device
        ) + bias.sum(dim=0)
        self._normalized_bias_steps += bias.shape[0]

        target_unnorm = _get_raw_rollout_dict(
            data.target,
            output_steps=self.output_steps,
            preprocessor=self._preprocessor,
            field_names=self._raw_field_names,
        )
        gen_unnorm = _get_raw_rollout_dict(
            data.prediction,
            output_steps=self.output_steps,
            preprocessor=self._preprocessor,
            field_names=self._raw_field_names,
        )

        for name in self._raw_field_names:
            self._field_metrics[name].record(
                target=target_unnorm[name],
                gen=gen_unnorm[name],
            )
            self._field_biases[name].record(
                target=target_unnorm[name],
                gen=gen_unnorm[name],
            )

    def get_logs(self, label: str) -> dict[str, float]:
        total = self._normalized_rmse_sum.detach()
        count = torch.tensor(float(self._normalized_rmse_count), device=total.device)
        if self._distributed_reduce:
            total = all_reduce_mean(total)
            count = all_reduce_mean(count)
        logs: dict[str, float] = {
            f"{label}/normalized_rmse/channel_mean": float((total / count).cpu().item())
        }
        # Root mean square over channels of each channel's time-mean global
        # error, in normalized units.
        bias_sum = self._normalized_bias_sum.detach()
        steps = torch.tensor(float(self._normalized_bias_steps), device=bias_sum.device)
        if self._distributed_reduce:
            bias_sum = all_reduce_mean(bias_sum)
            steps = all_reduce_mean(steps)
        normalized_bias = bias_sum / steps
        # A channel with no ocean (a fully dry level) has no global mean.
        has_ocean = self._wet_area.to(normalized_bias.device) > 0
        logs[f"{label}/normalized_global_mean_error/channel_rms"] = float(
            normalized_bias[has_ocean].square().mean().sqrt().cpu().item()
        )
        channel_of = {name: c for c, name in enumerate(self._raw_field_names)}
        biases_by_depth_band: dict[
            str, dict[str, list[tuple[torch.Tensor, float]]]
        ] = {}
        for name, bias_metric in sorted(self._field_biases.items()):
            if not has_ocean[channel_of[name]]:
                continue
            bias = bias_metric.bias()
            # Raw fields mark land with NaN, so a NaN ocean prediction would
            # vanish from the raw mean; the normalized error keeps it.
            if not torch.isfinite(normalized_bias[channel_of[name]]):
                bias = torch.full_like(bias, float("inf"))
            logs[f"{label}/global_mean_error/{name}"] = float(bias.cpu().item())
            base_var, depth = _split_depth_name(name)
            depth_index = int(depth) if depth is not None else None
            biases_by_depth_band.setdefault(base_var, {}).setdefault(
                _depth_band(depth_index, self._data_layout), []
            ).append(
                (
                    bias,
                    _depth_weight(depth_index, self._data_layout)
                    * float(self._wet_area[channel_of[name]]),
                )
            )
        for base_var, bands in sorted(biases_by_depth_band.items()):
            for band, weighted_values in sorted(bands.items()):
                # Volume-weighted (thickness x wet area), so for thetao this is
                # the band's mean temperature error, proportional to its
                # heat-content error.
                band_biases = torch.stack([value for value, _ in weighted_values])
                weights = torch.tensor(
                    [weight for _, weight in weighted_values],
                    dtype=band_biases.dtype,
                    device=band_biases.device,
                )
                logs[f"{label}/global_mean_error/{base_var}/depth_band/{band}"] = float(
                    ((band_biases * weights).sum() / weights.sum()).cpu().item()
                )

        values_by_base_var: dict[str, list[torch.Tensor]] = {}
        values_by_depth_band: dict[
            str, dict[str, list[tuple[torch.Tensor, float]]]
        ] = {}
        for name, metric in sorted(self._field_metrics.items()):
            rmse = metric.rmse()
            base_var, depth = _split_depth_name(name)
            depth_index = int(depth) if depth is not None else None
            band = _depth_band(depth_index, self._data_layout)
            weight = _depth_weight(depth_index, self._data_layout)
            values_by_base_var.setdefault(base_var, []).append(rmse)
            values_by_depth_band.setdefault(base_var, {}).setdefault(band, []).append(
                (rmse, weight)
            )
            logs[f"{label}/weighted_rmse/{name}"] = float(rmse.cpu().item())
            if depth is not None:
                logs[f"{label}/weighted_rmse/{base_var}/depth_{depth}"] = float(
                    rmse.cpu().item()
                )

        for base_var, values in sorted(values_by_base_var.items()):
            if len(values) > 1:
                mean_rmse = torch.stack(values).mean()
                logs[f"{label}/weighted_rmse/{base_var}/mean_depths"] = float(
                    mean_rmse.cpu().item()
                )

        for base_var, bands in sorted(values_by_depth_band.items()):
            for band, weighted_values in sorted(bands.items()):
                band_values = torch.stack([value for value, _ in weighted_values])
                weights = torch.tensor(
                    [weight for _, weight in weighted_values],
                    dtype=band_values.dtype,
                    device=band_values.device,
                )
                band_rmse = (band_values * weights).sum() / weights.sum()
                logs[f"{label}/weighted_rmse/{base_var}/depth_band/{band}"] = float(
                    band_rmse.cpu().item()
                )

        return logs
