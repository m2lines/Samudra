# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0

"""The step context: the geometry a step predicts on, and what each channel is."""

import dataclasses
import math

import pytest
import torch

import samudra as sam
from samudra.config import TrainConfig
from samudra.geometry import Geometry
from samudra.metrics.kernels import EARTH_RADIUS_M
from samudra.utils.ctx import BatchGrid
from samudra.variables import Variables, VariableView
from tests.conftest import DEFAULT_CONFIG


def _global_grid(ny: int = 6, nx: int = 8, levels: int = 2) -> Geometry:
    lat = (torch.arange(ny) + 0.5) * (180.0 / ny) - 90.0
    lon = torch.arange(nx) * (360.0 / nx)
    wet = torch.ones(levels, ny, nx, dtype=torch.bool)
    wet[1, :, : nx // 2] = False  # the deeper level is dry on half the grid
    return Geometry.from_grid(
        lat=lat, lon=lon, wet=wet, thickness=[10.0, 20.0], grid_type="gaussian"
    )


def test_a_rectilinear_grid_s_cells_tile_the_sphere():
    geometry = _global_grid()
    lat, lon, area = geometry.lat, geometry.lon, geometry.area
    assert lat is not None and lon is not None and area is not None

    assert area.sum().item() == pytest.approx(4 * math.pi * EARTH_RADIUS_M**2, rel=1e-5)
    assert lat.shape == lon.shape == area.shape == (1, 6, 8)


@pytest.mark.parametrize(
    "lon",
    [
        torch.arange(10, dtype=torch.float32) + 0.5,
        # The same width across 0/360, in another dtype than lat's.
        (torch.arange(10, dtype=torch.float64) + 355.5) % 360,
    ],
)
def test_a_regional_grid_s_cells_cover_only_its_region(lon):
    # Latitude centers 0.5..9.5: the region spans 0..10 degrees each way.
    lat = torch.arange(10, dtype=torch.float64) + 0.5
    wet = torch.ones(1, 10, 10, dtype=torch.bool)

    geometry = Geometry.from_grid(
        lat=lat, lon=lon, wet=wet, thickness=[1.0], grid_type="gaussian"
    )

    band = math.radians(10.0) * (math.sin(math.radians(10.0)) - 0.0)
    assert geometry.area is not None
    assert geometry.area.sum().item() == pytest.approx(
        EARTH_RADIUS_M**2 * band, rel=1e-5
    )


def test_reductions_weight_by_area_over_each_level_s_wet_cells():
    geometry = _global_grid()
    levels = [0, 1]
    # Uniform within each channel's wet cells; land holds NaN, which must not leak.
    x = torch.tensor([3.0, 5.0]).view(1, 2, 1, 1).expand(2, 2, 6, 8).clone()
    x[:, 1, :, :4] = float("nan")

    mean = geometry.mean(x, levels=levels)
    volume = geometry.volume(levels)
    heat = geometry.integral(x, over="volume", levels=levels)

    torch.testing.assert_close(mean, torch.tensor([[3.0, 5.0], [3.0, 5.0]]))
    sphere = 4 * math.pi * EARTH_RADIUS_M**2
    torch.testing.assert_close(
        volume, torch.tensor([[sphere * 10.0, sphere / 2 * 20.0]]), rtol=1e-5, atol=0
    )
    torch.testing.assert_close(
        heat, (volume * torch.tensor([3.0, 5.0])).expand(2, 2), rtol=1e-5, atol=0
    )


def test_a_store_s_nan_area_on_land_never_reaches_a_sum():
    geometry = _global_grid()
    wet = geometry.wet.clone()
    wet[:, :, 0, 0] = False
    assert geometry.area is not None
    area = geometry.area.clone()
    area[:, 0, 0] = float("nan")  # as areacello often is on land
    land = dataclasses.replace(geometry, wet=wet, area=area)

    assert torch.isfinite(land.mean(torch.ones(1, 2, 6, 8), levels=[0, 1])).all()
    assert torch.isfinite(land.volume([0, 1])).all()


def test_a_channel_with_no_wet_cell_has_a_mean_of_zero():
    geometry = _global_grid()
    dry = dataclasses.replace(geometry, wet=torch.zeros_like(geometry.wet))

    assert dry.mean(torch.ones(1, 1, 6, 8), levels=[1]).item() == 0.0


_CURVED = torch.meshgrid(torch.arange(3.0), torch.arange(4.0), indexing="ij")


@pytest.mark.parametrize(
    "lat, lon, grid_type",
    [
        (*_CURVED, "tripolar"),  # 2-D coordinates, no store areas
        (torch.arange(3.0), torch.arange(4.0), "tripolar"),  # x/y index axes
        (torch.zeros(1), torch.arange(4.0), "gaussian"),  # a strip of one row
    ],
)
def test_a_grid_it_can_t_measure_still_masks(lat, lon, grid_type):
    wet = torch.ones(1, len(lat), 4, dtype=torch.bool)

    geometry = Geometry.from_grid(
        lat=lat, lon=lon, wet=wet, thickness=[1.0], grid_type=grid_type
    )

    assert geometry.area is None
    assert geometry.wet_at([0]).shape == (1, 1, len(lat), 4)
    with pytest.raises(ValueError, match="areas are unknown"):
        geometry.mean(torch.ones(1, 1, len(lat), 4), levels=[0])


def _faces_context() -> sam.StepContext:
    """A context built by hand for a lat-lon-cap grid: its 13 faces are the
    batch's windows, each a curved 3 x 4 grid with its store's areas."""
    faces, levels = 13, 2
    lat, lon = torch.meshgrid(torch.arange(3.0), torch.arange(4.0), indexing="ij")
    wet = torch.ones(faces, levels, 3, 4, dtype=torch.bool)
    wet[:, 1, 0] = False  # the deeper level is dry along each face's first row
    geometry = Geometry.from_grid(
        lat=lat.expand(faces, 3, 4),
        lon=lon.expand(faces, 3, 4),
        area=torch.ones(faces, 3, 4),
        wet=wet,
        thickness=[10.0, 20.0],
        grid_type="llc",
    )
    variables = Variables.of(
        prognostic=["thetao_0", "thetao_1"],
        forcing=["hfds"],
        input_steps=1,
        output_steps=1,
    )
    cells = (torch.arange(3.0), torch.arange(4.0))  # indices: the axes aren't lat/lon
    return sam.StepContext(
        geometry=geometry, variables=variables, grid=BatchGrid(cells, cells)
    )


def test_a_context_built_by_hand_can_hold_a_grid_per_window():
    ctx = _faces_context()

    mean = ctx.geometry.mean(
        torch.ones(13, 2, 3, 4), levels=ctx.variables.prediction.levels
    )

    assert ctx.label_mask.shape == (13, 2, 3, 4)
    assert not ctx.label_mask[:, 1, 0].any()
    torch.testing.assert_close(mean, torch.ones(13, 2))


def test_an_extended_context_keeps_its_parts_and_moves_its_own_tensors():
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class NoisyContext(sam.StepContext):
        phase: torch.Tensor
        scales: dict[str, torch.Tensor]
        generator: torch.Generator
        phase_squared: torch.Tensor = dataclasses.field(init=False)

        def __post_init__(self):
            object.__setattr__(self, "phase_squared", self.phase**2)

    base = _faces_context()
    generator = torch.Generator()

    ctx = NoisyContext.from_context(
        base, phase=torch.zeros(13), scales={"u": torch.ones(2)}, generator=generator
    )
    moved = ctx.to(torch.device("meta"))

    assert ctx.geometry is base.geometry and ctx.variables is base.variables
    assert torch.equal(ctx.label_mask, base.label_mask)
    assert type(moved) is NoisyContext and moved.generator is generator
    assert moved.phase.is_meta and moved.scales["u"].is_meta
    assert moved.phase_squared.is_meta
    assert NoisyContext.from_context(ctx).phase is ctx.phase
    assert moved.label_mask.is_meta
    assert any(tensor is ctx.phase for tensor in ctx.tensors())
    assert any(tensor is ctx.scales["u"] for tensor in ctx.tensors())
    assert any(tensor is ctx.phase_squared for tensor in ctx.tensors())


def test_a_view_indexes_channels_by_variable_level_and_step():
    variables = Variables.of(
        prognostic=["thetao_0", "thetao_1", "zos"],
        forcing=["tauuo", "hfds"],
        input_steps=2,
        output_steps=1,
    )

    assert variables.prediction.index("thetao", depth_level=1) == 1
    assert variables.history.index("zos", step=-1) == 5  # newest step, after 3 channels
    assert variables.history.indices("thetao") == [0, 1, 3, 4]
    assert variables.forcing.index("hfds", step=0) == 1
    assert variables.prediction.levels == (0, 1, 0)
    assert variables.history.levels_of("thetao") == (0, 1)


@pytest.mark.parametrize(
    "misuse",
    [
        lambda view: view.index("thetao", step=0),  # which depth?
        lambda view: view.index("zos", depth_level=0, step=0),  # zos has no depth
        lambda view: view.index("zos"),  # which of the two steps?
        lambda view: view.index("so", depth_level=0, step=0),  # not a variable here
        lambda view: view.index("zos", step=2),  # past the newest step
    ],
)
def test_a_view_refuses_an_index_it_would_have_to_guess(misuse):
    view = VariableView.of(["thetao_0", "thetao_1", "zos"], steps=2)

    with pytest.raises(ValueError):
        misuse(view)


@pytest.mark.parametrize("config_name", [DEFAULT_CONFIG], indirect=True)
def test_the_data_s_context_masks_each_channel_as_its_source_does(
    train_config: TrainConfig,
):
    cfg = train_config
    data = cfg.data.build(cfg.experiment.resolved_data_root, include_inference=False)

    ctx = data.context()

    expected = data.primary_source.masks.prognostic_for_steps(data.output_steps)
    assert ctx.label_mask.shape == (1, *expected.shape)
    assert torch.equal(ctx.label_mask[0], expected)
    # Moving the context moves the mask too, though it was already read here.
    assert ctx.to(torch.device("meta")).label_mask.device.type == "meta"
    assert ctx.variables.prediction.names[
        : len(data.layout.prognostic_var_names)
    ] == tuple(data.layout.prognostic_var_names)
