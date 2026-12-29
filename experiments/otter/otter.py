# SPDX-FileCopyrightText: 2026 Cristiana Diaconu
# SPDX-FileCopyrightText: 2026 Samudra Authors
#
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: MIT

"""Otter Weather's Swin U-Net in place of Samudra's ConvNeXt U-Net, as a plugin.

Otter Weather (Diaconu, Scholz, et al. 2026, arXiv 2606.26421;
https://github.com/cambridge-mlg/otter) is a medium-range weather model that
trains in under 3.5 A100-days. Its network is a Swin transformer shaped as a
U-Net: a strided-convolution tokeniser, stages of shifted-window attention with
2-D rotary position embeddings and SwiGLU (or mixture-of-experts)
feed-forward layers, 2x2 convolutions down and up between stages, skips fused
by concatenation and a 1x1 convolution, and a transposed convolution back to
the grid. A Fourier embedding of the date joins the inputs as channels, and
the network predicts the change from the newest input.

This file registers two model types and an objective, and changes nothing in
``samudra``:

- ``otter``: that network in Samudra's ``Emulator``, with Samudra's targets,
  data, losses and trainer;
- ``samudra_swin``: Samudra's own U-Net with Otter's Swin blocks appended to
  some of its stages, through the U-Net's stage API;
- objective ``rollout_with_aux``: the rollout loss plus the mixture-of-experts
  load-balancing loss, for ``otter`` with ``feedforward: moe``.

A config loads them with ``plugins: [otter]``, when this directory is on the
import path (``PYTHONPATH=experiments/otter``). ``python otter.py CONFIG...``
prints each model config's parameter count and forward FLOPs at 1°.

Code marked "Adapted from otter/..." is adapted from Otter, Copyright (c) 2026
Cristiana Diaconu, under the MIT License (LICENSES/MIT.txt). Every piece the
library should arguably provide is marked ``# Library gap:``.
"""

import functools
import math
import sys
from typing import Any, Literal

import pydantic
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

import samudra as sam
from samudra.config import (
    BaseModelConfig,
    OptimizerConfig,
    RolloutObjectiveConfig,
    SamudraConfig,
)
from samudra.constants import Boundary, GridSize, Prognostic
from samudra.objective import TrainBatchOutput
from samudra.utils.ctx import BatchGrid
from samudra.utils.device import autocast
from samudra.utils.schedule import ScheduleConfig

SECONDS_PER_DAY = 86_400.0


# --- Feed-forward layers -------------------------------------------------------


class SwiGLU(nn.Module):
    """SwiGLU feed-forward: ``W3 (SiLU(x W1) * x W2)``. The hidden width is
    ``ratio`` times the input's, rounded up to a multiple of 128.

    Adapted from otter/models/architectures/mlp.py (SwiGLUMLP). Like every
    feed-forward layer here, it returns ``(output, aux)``, where ``aux`` is an
    auxiliary loss or ``None``.
    """

    def __init__(self, dim: int, ratio: float, dropout: float) -> None:
        super().__init__()
        hidden = (int(dim * ratio) + 127) // 128 * 128
        self.w1_w2 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        gate, value = self.w1_w2(x).chunk(2, dim=-1)
        return self.w3(self.dropout(F.silu(gate) * value)), None

    def zero_output(self) -> None:
        with torch.no_grad():
            self.w3.weight.zero_()
            self.w3.bias.zero_()


class MixtureOfExperts(nn.Module):
    """Noisily gated top-``k`` mixture of GELU MLP experts (Shazeer et al.
    2017), with its load-balancing loss as ``aux``: the squared coefficients of
    variation of each expert's importance (summed gate probability) and of its
    load (smoothed count of tokens routed to it).

    Adapted from otter/models/architectures/moe.py (MixtureOfExperts), with
    Otter's defaults: top-k then softmax, no gating bias.
    """

    def __init__(
        self,
        dim: int,
        experts: int,
        k: int,
        hidden: int,
        hidden_layers: int,
        w_importance: float,
        w_load: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if not 0 < k < experts:
            raise ValueError(f"need 0 < k < experts, got k={k}, experts={experts}")

        def expert() -> nn.Sequential:
            layers: list[nn.Module] = []
            for i in range(hidden_layers):
                layers += [nn.Linear(dim if i == 0 else hidden, hidden), nn.GELU()]
                layers.append(nn.Dropout(dropout))
            return nn.Sequential(*layers, nn.Linear(hidden, dim))

        self.experts = nn.ModuleList(expert() for _ in range(experts))
        self.gate = nn.Linear(dim, experts, bias=False)
        self.gate_noise = nn.Linear(dim, experts, bias=False)
        self.k, self.w_importance, self.w_load = k, w_importance, w_load

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        tokens = x.reshape(-1, x.shape[-1])
        clean = self.gate(tokens)
        noise_std = F.softplus(self.gate_noise(tokens))
        logits = clean
        if self.training:
            scale = len(self.experts) ** -0.5
            logits = clean + torch.randn_like(clean) * scale * noise_std
        top_logits, top_index = logits.topk(self.k, dim=1)
        probs = torch.zeros_like(logits).scatter(1, top_index, top_logits.softmax(1))
        chosen = torch.zeros_like(logits, dtype=torch.bool).scatter(1, top_index, True)

        output = torch.zeros_like(tokens)
        for i, expert in enumerate(self.experts):
            routed = chosen[:, i].nonzero(as_tuple=True)[0]
            contribution = expert(tokens[routed]) * probs[routed, i, None]
            output = output.index_add(0, routed, contribution)

        if self.training:
            # P(expert i stays in the top k if its noise is redrawn): the
            # k-th largest other logit is the (k+1)-th overall if i is chosen.
            kth = logits.topk(self.k + 1, dim=1).values
            threshold = torch.where(chosen, kth[:, -1:], kth[:, -2:-1])
            normal = torch.distributions.Normal(0.0, 1.0)
            load = normal.cdf((clean - threshold) / noise_std).sum(0)
        else:
            load = chosen.sum(0).to(logits.dtype)
        aux = self.w_importance * _cv_squared(probs.sum(0)) + self.w_load * _cv_squared(
            load
        )
        return output.reshape(x.shape), aux

    def zero_output(self) -> None:
        with torch.no_grad():
            for expert in self.experts:
                last = list(expert.children())[-1]
                assert isinstance(last, nn.Linear)
                last.weight.zero_()
                last.bias.zero_()


def _cv_squared(x: torch.Tensor) -> torch.Tensor:
    return x.var() / (x.mean() ** 2 + 1e-10)


class FeedForwardConfig(pydantic.BaseModel):
    """Otter's feed-forward choice: SwiGLU, or a mixture of experts.

    Otter's defaults: SwiGLU with ratio 8/3; ten experts, two per token, each
    a two-hidden-layer MLP, with both load-balancing weights 1.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    type: Literal["swiglu", "moe"] = "swiglu"
    ratio: float = pydantic.Field(default=8 / 3, gt=0, description="SwiGLU width.")
    experts: int = pydantic.Field(default=10, ge=2)
    k: int = pydantic.Field(default=2, ge=1)
    expert_hidden_ratio: float = pydantic.Field(
        default=16 / 9,
        gt=0,
        description="Each expert's hidden width, as a multiple of the token width "
        "(Otter: 4096 / 2304).",
    )
    expert_hidden_layers: int = pydantic.Field(default=2, ge=1)
    w_importance: float = pydantic.Field(default=1.0, ge=0)
    w_load: float = pydantic.Field(default=1.0, ge=0)

    def build(self, dim: int, dropout: float) -> SwiGLU | MixtureOfExperts:
        if self.type == "swiglu":
            return SwiGLU(dim, self.ratio, dropout)
        return MixtureOfExperts(
            dim,
            experts=self.experts,
            k=self.k,
            hidden=int(dim * self.expert_hidden_ratio),
            hidden_layers=self.expert_hidden_layers,
            w_importance=self.w_importance,
            w_load=self.w_load,
            dropout=dropout,
        )


# --- Shifted-window attention --------------------------------------------------


def rope_2d(head_dim: int, window: int, theta: float = 10_000.0) -> torch.Tensor:
    """2-D rotary angles for a ``window x window`` window, ``(window**2,
    head_dim // 2)``, row-major over the window.

    The first half of each head's channel pairs rotates with the token's row,
    the second half with its column, so attention between two tokens depends
    only on their offset within the window. Adapted from
    otter/models/architectures/rope.py (precompute_freqs_cis_2d), as angles
    rather than complex numbers, so every buffer is real.
    """
    if head_dim % 4:
        raise ValueError(f"2-D RoPE needs a head width divisible by 4, got {head_dim}")
    quarter = head_dim // 4
    freqs = theta ** (-torch.arange(quarter, dtype=torch.float64) * 4 / head_dim)
    position = torch.arange(window, dtype=torch.float64)
    rows = torch.outer(position, freqs)[:, None, :].expand(window, window, quarter)
    cols = torch.outer(position, freqs)[None, :, :].expand(window, window, quarter)
    return torch.cat((rows, cols), dim=-1).reshape(window**2, 2 * quarter).float()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent channel pairs of ``x`` (batch, tokens, heads, head_dim)."""
    even, odd = x[..., 0::2], x[..., 1::2]
    cos, sin = cos[:, None, :], sin[:, None, :]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)


class WindowAttention(nn.Module):
    """Multi-head self-attention within each window, with 2-D RoPE.

    Adapted from otter/models/architectures/attention.py
    (EfficientMultiHeadAttention), with PyTorch's scaled-dot-product attention
    in place of xformers.
    """

    def __init__(
        self, dim: int, heads: int, window: int, attn_dropout: float, dropout: float
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"heads ({heads}) must divide the token width ({dim})")
        self.heads, self.attn_dropout = heads, attn_dropout
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.proj_dropout = nn.Dropout(dropout)
        angles = rope_2d(dim // heads, window)
        self.cos: torch.Tensor
        self.sin: torch.Tensor
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, allowed: torch.Tensor | None) -> torch.Tensor:
        """``x`` is (windows, tokens, dim); ``allowed`` (windows, tokens,
        tokens) says which keys each query may attend to, or is ``None``.
        """
        b, n, d = x.shape
        shape = (b, n, self.heads, d // self.heads)
        q = _rotate(self.q(x).view(shape), self.cos, self.sin)
        k = _rotate(self.k(x).view(shape), self.cos, self.sin)
        v = self.v(x).view(shape)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=None if allowed is None else allowed[:, None],
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        return self.proj_dropout(self.proj(out.transpose(1, 2).reshape(b, n, d)))


class TransformerBlock(nn.Module):
    """Pre-norm attention and feed-forward, each residual, with drop-path that
    skips the whole block for the whole batch.

    Adapted from otter/models/architectures/transformer_blocks.py
    (TransformerBlock).
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        window: int,
        feedforward: FeedForwardConfig,
        dropout: float,
        attn_dropout: float,
        drop_path: float,
    ) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, heads, window, attn_dropout, dropout)
        self.ffn = feedforward.build(dim, dropout)
        self.drop_path = drop_path

    def forward(
        self, x: torch.Tensor, allowed: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        scale = 1.0
        if self.training and self.drop_path > 0:
            if torch.rand(()) < self.drop_path:
                return x, None
            scale = 1.0 / (1.0 - self.drop_path)
        x = x + self.attn(self.norm1(x), allowed) * scale
        update, aux = self.ffn(self.norm2(x))
        return x + update * scale, aux

    def start_as_identity(self) -> None:
        """Zero both residual updates, so the block returns its input."""
        with torch.no_grad():
            self.attn.proj.weight.zero_()
            self.attn.proj.bias.zero_()
        self.ffn.zero_output()


def _windows(x: torch.Tensor, window: int) -> torch.Tensor:
    """(batch, H, W, D) to (batch * H/S * W/S, S*S, D), windows row-major."""
    b, h, w, d = x.shape
    x = x.reshape(b, h // window, window, w // window, window, d)
    return x.transpose(2, 3).reshape(-1, window * window, d)


def _unwindows(x: torch.Tensor, b: int, h: int, w: int, window: int) -> torch.Tensor:
    """The inverse of ``_windows``."""
    x = x.reshape(b, h // window, w // window, window, window, -1)
    return x.transpose(2, 3).reshape(b, h, w, -1)


def window_mask(
    h: int,
    w: int,
    window: int,
    *,
    shifted: bool,
    pole_mask: bool,
    wet: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor | None:
    """Which keys each query may attend to, (H/S * W/S, S*S, S*S), or
    ``None`` for all.

    A shifted grid is rolled by S//2 rows and columns, so its first row of
    windows holds the last S//2 rows (one pole) above the first ones (the
    other). With ``pole_mask``, those two groups don't attend to each other,
    as Otter's ``use_attention_mask``; a single row of windows spans both poles
    whatever the shift, so it isn't masked, as in Otter. The roll in longitude
    wraps the globe, so it needs no mask. ``wet`` (H, W), already rolled with
    the grid, marks tokens that hold ocean: a query attends only to wet keys,
    unless its window, within its pole group, has none.

    The pole part is adapted from otter/models/architectures/
    transformer_blocks.py (shifted_window_pole_bias).
    """
    n = window * window
    windows = (h // window) * (w // window)
    allowed = torch.ones(windows, n, n, dtype=torch.bool, device=device)
    masked = False
    if pole_mask and shifted and h > window:
        rows = torch.zeros(h, dtype=torch.long, device=device)
        rows[: window // 2] = 1
        rows[window // 2 : window] = 2
        labels = _windows(rows[None, :, None, None].expand(1, h, w, 1), window)[..., 0]
        allowed = labels[:, :, None] == labels[:, None, :]
        masked = True
    if wet is not None:
        keys = _windows(wet[None, :, :, None], window)[..., 0]
        with_wet_keys = allowed & keys[:, None, :]
        allowed = torch.where(
            with_wet_keys.any(-1, keepdim=True), with_wet_keys, allowed
        )
        masked = True
    return allowed if masked else None


class SwinBlock(nn.Module):
    """Window attention, then shifted-window attention: two transformer blocks
    on (batch, H, W, D) tokens, the second with the grid rolled by half a window.

    Adapted from otter/models/architectures/transformer_blocks.py
    (SwinTransformerBlock).
    """

    def __init__(
        self, dim: int, heads: int, window: int, pole_mask: bool, **block: Any
    ):
        super().__init__()
        self.window, self.pole_mask = window, pole_mask
        self.first = TransformerBlock(dim, heads, window, **block)
        self.second = TransformerBlock(dim, heads, window, **block)

    def forward(
        self, x: torch.Tensor, wet: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, h, w, _ = x.shape
        s, shift = self.window, self.window // 2
        if h % s or w % s:
            raise ValueError(f"window {s} doesn't divide the {h}x{w} token grid")
        mask = window_mask(
            h, w, s, shifted=False, pole_mask=self.pole_mask, wet=wet, device=x.device
        )
        y, aux1 = self.first(_windows(x, s), _batched(mask, b))
        x = _unwindows(y, b, h, w, s).roll((shift, shift), dims=(1, 2))
        if wet is not None:
            wet = wet.roll((shift, shift), dims=(0, 1))
        mask = window_mask(
            h, w, s, shifted=True, pole_mask=self.pole_mask, wet=wet, device=x.device
        )
        y, aux2 = self.second(_windows(x, s), _batched(mask, b))
        x = _unwindows(y, b, h, w, s).roll((-shift, -shift), dims=(1, 2))
        return x, _add(aux1, aux2)

    def start_as_identity(self) -> "SwinBlock":
        self.first.start_as_identity()
        self.second.start_as_identity()
        return self


def _batched(mask: torch.Tensor | None, batch: int) -> torch.Tensor | None:
    # Windows are batch-major, and the grid's mask is the same for every sample.
    return None if mask is None else mask.repeat(batch, 1, 1)


def _add(a: torch.Tensor | None, b: torch.Tensor | None) -> torch.Tensor | None:
    if a is None or b is None:
        return b if a is None else a
    return a + b


# --- Embeddings ----------------------------------------------------------------


def fourier(x: torch.Tensor, periods: torch.Tensor) -> torch.Tensor:
    """``[sin(2 pi x / p), cos(2 pi x / p)]`` over ``periods``, in float64.

    Adapted from otter/models/architectures/embeddings.py
    (FourierExpansionEmbedding).
    """
    phase = 2 * math.pi * x.double()[..., None] / periods.double()
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


def log_periods(count: int, shortest: float, longest: float) -> torch.Tensor:
    return torch.logspace(math.log10(shortest), math.log10(longest), count)


class TokenPositions(nn.Module):
    """Otter's absolute position embedding: Fourier features of each token's
    latitude and longitude (``scales // 2`` periods each, 0.1° to 720°),
    projected to the token width and added to the tokens.

    Adapted from otter/models/architectures/embeddings.py (SpatialEmbedding),
    which spaces latitudes evenly from pole to pole; this reads the grid's
    coordinates from the step context and averages them over each patch.
    """

    def __init__(self, scales: int, dim: int, patch: int) -> None:
        super().__init__()
        self.patch = patch
        self.periods: torch.Tensor
        self.register_buffer(
            "periods", log_periods(scales // 2, 0.1, 720.0), persistent=False
        )
        self.linear = nn.Linear(4 * (scales // 2), dim)

    def forward(self, ctx: BatchGrid) -> torch.Tensor:
        # Library gap: the step context carries only 1-D latitude and longitude
        # axes (BatchGrid.input_resolution_cpu), so a curvilinear grid's 2-D
        # coordinates can't reach a network; this embedding, like Otter's, is
        # right only for rectilinear grids.
        # The coordinates live on the CPU; the periods, on the model's device.
        lat, lon = (
            torch.as_tensor(c, dtype=torch.float64, device=self.periods.device)
            for c in ctx.input_resolution_cpu
        )
        lat = lat.reshape(-1, self.patch).mean(1)
        radians = torch.deg2rad(lon.reshape(-1, self.patch))
        # A circular mean, in [0, 360) as Otter's longitudes are.
        mean = torch.atan2(radians.sin().mean(1), radians.cos().mean(1))
        lon = torch.rad2deg(mean) % 360
        lat_features = fourier(lat, self.periods)[:, None, :]
        lon_features = fourier(lon, self.periods)[None, :, :]
        h, w = lat_features.shape[0], lon_features.shape[1]
        features = torch.cat(
            (lat_features.expand(h, w, -1), lon_features.expand(h, w, -1)), dim=-1
        )
        return self.linear(features.to(self.linear.weight))


# --- Otter's network -----------------------------------------------------------


class SwinUNet(nn.Module):
    """Otter's Swin U-Net, as a Samudra network.

    ``forward(prognostic, boundary, ctx, time=...)`` maps the stacked input
    history and forcing, (batch, channels, lat, lon), to the next state's
    channels on the same grid. ``time`` is the date of the state the step
    predicts, as the emulator's ``inputs`` supply it; Otter embeds it and
    concatenates the embedding to the inputs at every cell.

    The token grid is the data's grid divided by ``patch``; each of
    ``len(blocks_per_stage)`` stages halves it, and the bottom stage runs at
    the coarsest. The window must divide every stage's grid.

    Adapted from otter/models/architectures/transformer.py (SwinTransformer)
    and otter/models/forecasting_model.py (ForecastingModel), whose residual
    connection to the newest input is Samudra's ``Increments`` target here.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        patch: int,
        dim: int,
        heads: int,
        window: int,
        blocks_per_stage: list[int],
        bottom_blocks: int,
        feedforward: FeedForwardConfig,
        time_scales: int,
        time_periods_days: tuple[float, float],
        position_scales: int,
        pole_mask: bool,
        land_mask: bool,
        dropout: float,
        attn_dropout: float,
        drop_path: float,
        checkpoint: bool,
        bfloat16: bool = False,
    ) -> None:
        super().__init__()
        self.patch, self.land_mask, self.checkpoint = patch, land_mask, checkpoint
        self.use_bfloat16 = bfloat16
        self.uses_moe = feedforward.type == "moe"
        self.time_periods: torch.Tensor | None
        if time_scales > 0:
            periods = log_periods(time_scales, *time_periods_days)
            self.register_buffer("time_periods", periods, persistent=False)
        else:
            self.time_periods = None
        self.tokeniser = nn.Conv2d(
            in_channels + 2 * time_scales, dim, kernel_size=patch, stride=patch
        )
        self.positions = (
            TokenPositions(position_scales, dim, patch) if position_scales > 0 else None
        )

        def stage(blocks: int) -> nn.ModuleList:
            return nn.ModuleList(
                SwinBlock(
                    dim,
                    heads,
                    window,
                    pole_mask,
                    feedforward=feedforward,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    drop_path=drop_path,
                )
                for _ in range(blocks)
            )

        self.down_stages = nn.ModuleList(stage(n) for n in blocks_per_stage)
        self.downsamplers = nn.ModuleList(
            nn.Conv2d(dim, dim, kernel_size=2, stride=2) for _ in blocks_per_stage
        )
        self.bottom = stage(bottom_blocks)
        self.upsamplers = nn.ModuleList(
            nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2)
            for _ in blocks_per_stage
        )
        self.fusions = nn.ModuleList(
            nn.Conv2d(2 * dim, dim, 1) for _ in blocks_per_stage
        )
        self.up_stages = nn.ModuleList(stage(n) for n in reversed(blocks_per_stage))
        self.head = nn.ConvTranspose2d(
            dim, out_channels, kernel_size=patch, stride=patch
        )
        # Library gap: an emulator's predict returns only the output and the
        # memory, and an objective sees only predictions, so an auxiliary loss
        # made inside the network (the experts' load balancing) reaches the
        # objective through this list, which `RolloutWithAux` sets and reads.
        self.aux_sink: list[torch.Tensor] | None = None

    def forward(
        self,
        prognostic: Prognostic,
        boundary: Boundary,
        ctx: BatchGrid,
        time: torch.Tensor | None = None,
    ) -> Prognostic:
        x = torch.cat((prognostic, boundary), dim=1)
        if self.time_periods is not None:
            if time is None:
                raise TypeError(
                    "this network embeds the date: wrap it in an emulator that "
                    "declares inputs = ('time',), as type: otter builds"
                )
            # time: (batch, output_steps) seconds since 1970 in the data's
            # calendar, of the states the step predicts; Otter embeds one date.
            days = time[:, 0].double() / SECONDS_PER_DAY
            embedding = fourier(days, self.time_periods).to(x.dtype)
            x = torch.cat(
                (x, embedding[:, :, None, None].expand(-1, -1, *x.shape[2:])), 1
            )

        # Library gap: mixed precision is a `type: samudra` setting
        # (`Samudra.autocast`), not the trainer's, so a new network repeats it.
        # In bfloat16, scaled_dot_product_attention uses flash kernels.
        with autocast(enabled=self.use_bfloat16, dtype=torch.bfloat16):
            return self._swin(x, ctx).float()

    def _swin(self, x: torch.Tensor, ctx: BatchGrid) -> torch.Tensor:
        """Tokenise, run the Swin U-Net, and project back to the grid."""
        tokens = self.tokeniser(x).permute(0, 2, 3, 1)
        if self.positions is not None:
            tokens = tokens + self.positions(ctx)
        wet = self._wet_tokens(ctx, len(self.down_stages) + 1)
        aux: list[torch.Tensor] = []

        skips = []
        for s, (blocks, down) in enumerate(zip(self.down_stages, self.downsamplers)):
            tokens = self._stage(blocks, tokens, wet[s], aux)
            skips.append(tokens)
            tokens = _channels_last(down, tokens)
        tokens = self._stage(self.bottom, tokens, wet[-1], aux)
        for i, (up, fuse, blocks) in enumerate(
            zip(self.upsamplers, self.fusions, self.up_stages)
        ):
            tokens = _channels_last(up, tokens)
            tokens = _channels_last(fuse, torch.cat((tokens, skips[-1 - i]), dim=-1))
            tokens = self._stage(blocks, tokens, wet[-2 - i], aux)

        if self.aux_sink is not None:
            self.aux_sink.append(
                torch.stack(aux).sum() if aux else tokens.new_zeros(())
            )
        elif self.uses_moe and self.training and torch.is_grad_enabled():
            raise RuntimeError(
                "training a mixture of experts without its load-balancing loss: "
                "use `objective: {type: rollout_with_aux}`"
            )
        return self.head(tokens.permute(0, 3, 1, 2))

    def _wet_tokens(self, ctx: BatchGrid, stages: int) -> list[torch.Tensor | None]:
        """Each stage's tokens that hold any ocean cell, (H, W), or ``None``s."""
        if not self.land_mask:
            return [None] * stages
        # Masks nest with depth, so a cell wet in any output channel is wet at
        # the surface.
        wet = ctx.label_mask.any(dim=0)[None, None].float()
        return [
            F.max_pool2d(wet, self.patch * 2**s)[0, 0].bool() for s in range(stages)
        ]

    def _stage(
        self,
        blocks: nn.Module,
        tokens: torch.Tensor,
        wet: torch.Tensor | None,
        aux: list[torch.Tensor],
    ) -> torch.Tensor:
        for block in blocks.children():
            if self.checkpoint:
                tokens, loss = torch.utils.checkpoint.checkpoint(
                    block, tokens, wet, use_reentrant=False
                )
            else:
                tokens, loss = block(tokens, wet)
            if loss is not None:
                aux.append(loss)
        return tokens


def _channels_last(conv: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class DatedEmulator(sam.Emulator):
    """Samudra's emulator, asking the data for each step's date.

    It changes nothing else: the default ``predict`` passes the date to the
    network as ``time=``.
    """

    # Library gap: what a step needs besides history and forcing is the
    # emulator's class attribute `inputs`, not something a network declares,
    # so a network that reads the date needs an emulator subclass for this one
    # line, and its config must override `build` as well as `build_network`.
    inputs = ("time",)


@sam.register_model("otter")
class OtterConfig(BaseModelConfig):
    """Otter's Swin U-Net in Samudra's emulator.

    The defaults are Otter's (otter/experiment/config/base.yaml) except the
    sizes, which are scaled to the ocean (see README.md), and the masks:
    Otter's base config lets shifted windows wrap across the poles and has no
    land.
    """

    patch_size: int = pydantic.Field(default=2, ge=1)
    dim: int = pydantic.Field(default=720, ge=4, description="Token width.")
    heads: int = pydantic.Field(default=12, ge=1)
    window: int = pydantic.Field(
        default=15, ge=2, description="Window side, in tokens."
    )
    blocks_per_stage: list[int] = pydantic.Field(
        default=[1],
        min_length=1,
        description="Swin blocks (each two attention layers) at each downward "
        "stage, finest first; the upward stages mirror them.",
    )
    bottom_blocks: int = pydantic.Field(default=4, ge=1)
    feedforward: FeedForwardConfig = FeedForwardConfig()
    time_scales: int = pydantic.Field(
        default=16, ge=0, description="Periods in the date embedding; 0 omits it."
    )
    time_periods_days: tuple[float, float] = pydantic.Field(
        default=(10.0, 365.25),
        description="Shortest and longest period of the date embedding. Otter's "
        "run from 3 hours to 365 days for 6-hourly steps; periods shorter than "
        "two five-day steps alias.",
    )
    position_scales: int = pydantic.Field(
        default=128, ge=0, description="Otter's Fourier position embedding; 0 omits it."
    )
    pole_mask: bool = pydantic.Field(
        default=True, description="Block shifted-window attention across the poles."
    )
    land_mask: bool = pydantic.Field(
        default=True,
        description="Keep queries from attending to tokens with no ocean cell.",
    )
    dropout: float = pydantic.Field(default=0.1, ge=0, lt=1)
    attn_dropout: float = pydantic.Field(default=0.0, ge=0, lt=1)
    drop_path: float = pydantic.Field(default=0.1, ge=0, lt=1)
    bfloat16: bool = pydantic.Field(
        default=False,
        description="Run the Swin U-Net in bfloat16 autocast; the output is float32.",
    )

    @pydantic.model_validator(mode="after")
    def _check(self) -> "OtterConfig":
        if self.dim % self.heads or (self.dim // self.heads) % 4:
            raise ValueError(
                f"heads ({self.heads}) must divide dim ({self.dim}) into head "
                "widths divisible by 4, for 2-D RoPE"
            )
        # Library gap: BaseModelConfig carries the U-Net's settings, which
        # every model inherits whether or not it has a U-Net.
        if (
            self.add_3d_coordinates
            or self.last_kernel_size != 3
            or self.pad != "circular"
        ):
            raise ValueError(
                "type: otter has no use for add_3d_coordinates, last_kernel_size "
                "or pad; leave them at their defaults"
            )
        if self.checkpointing == "simple":
            raise ValueError(
                "type: otter checkpoints each Swin block: use 'all' or null"
            )
        return self

    def build(self, data: "sam.OceanData") -> sam.Emulator:
        layout = data.layout
        network = self.build_network(
            prog_channels=data.input_steps * len(layout.prognostic_var_names),
            boundary_channels=data.input_steps * len(layout.boundary_var_names),
            out_channels=data.out_channels,
            input_steps=data.input_steps,
            grid_sizes=[source.grid_size for source in data.train_sources],
        )
        emulator = DatedEmulator if self.time_scales > 0 else sam.Emulator
        return emulator(
            network,
            out_channels=data.out_channels,
            input_steps=data.input_steps,
            target=self.target.build(data),
        )

    def build_network(
        self,
        prog_channels: int,
        boundary_channels: int,
        out_channels: int,
        input_steps: int,
        grid_sizes: list[GridSize],
    ) -> SwinUNet:
        if len(grid_sizes) != 1:
            raise ValueError(
                "type: otter trains on one grid: configure one data source"
            )
        self.check_grid(grid_sizes[0])
        return SwinUNet(
            prog_channels + boundary_channels,
            out_channels,
            patch=self.patch_size,
            dim=self.dim,
            heads=self.heads,
            window=self.window,
            blocks_per_stage=self.blocks_per_stage,
            bottom_blocks=self.bottom_blocks,
            feedforward=self.feedforward,
            time_scales=self.time_scales,
            time_periods_days=self.time_periods_days,
            position_scales=self.position_scales,
            pole_mask=self.pole_mask,
            land_mask=self.land_mask,
            dropout=self.dropout,
            attn_dropout=self.attn_dropout,
            drop_path=self.drop_path,
            checkpoint=self.checkpointing == "all",
            bfloat16=self.bfloat16,
        )

    def check_grid(self, grid: GridSize) -> None:
        """Raise unless every stage's token grid is whole windows, unpadded.

        The token grid is the data grid over ``patch_size``, halved at each
        downward stage, so each side must be a multiple of ``patch_size *
        2**stages * window``. That is also the longitude roll, in cells, the
        network commutes with when it has no position embedding.
        """
        multiple = self.patch_size * 2 ** len(self.blocks_per_stage) * self.window
        if grid[0] % multiple or grid[1] % multiple:
            raise ValueError(
                f"a {grid[0]}x{grid[1]} grid doesn't split into whole windows: "
                f"patch {self.patch_size}, {len(self.blocks_per_stage)} downward "
                f"stages and window {self.window} need multiples of {multiple}"
            )


# --- Otter's blocks in Samudra's U-Net -----------------------------------------


class SwinStage(nn.Module):
    """Swin blocks on a U-Net stage's features, (batch, channels, lat, lon).

    Each cell is a token, so the window must divide the stage's grid.
    """

    def __init__(
        self, channels: int, head_dim: int, window: int, blocks: int, pole_mask: bool
    ) -> None:
        super().__init__()
        if channels % head_dim:
            raise ValueError(f"head_dim {head_dim} doesn't divide {channels} channels")
        self.blocks = nn.ModuleList(
            SwinBlock(
                channels,
                channels // head_dim,
                window,
                pole_mask,
                feedforward=FeedForwardConfig(),
                dropout=0.0,
                attn_dropout=0.0,
                drop_path=0.0,
            ).start_as_identity()
            for _ in range(blocks)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.permute(0, 2, 3, 1)
        for block in self.blocks:
            # Library gap: a U-Net block receives one tensor and returns one,
            # so it can't see the land mask (wet=None: attention reads land
            # cells) or return an auxiliary loss (no mixture of experts here).
            tokens, _ = block(tokens, None)
        return tokens.permute(0, 3, 1, 2)


@sam.register_model("samudra_swin")
class SwinSamudraConfig(SamudraConfig):
    """Samudra's U-Net with Otter's Swin blocks after some stages' blocks.

    Every ``type: samudra`` field applies. The Swin blocks start as the
    identity, so at initialization the network computes what ``type:
    samudra`` does with the same seed.
    """

    swin_levels: list[int] = pydantic.Field(
        default=[2],
        min_length=1,
        description="Downward levels (finest first) to add Swin blocks after; "
        "each upward level at the same resolution gets them too.",
    )
    swin_blocks: int = pydantic.Field(default=1, ge=1)
    swin_window: int = pydantic.Field(default=15, ge=2)
    swin_head_dim: int = pydantic.Field(
        default=20,
        ge=4,
        description="Channels per head; must divide every chosen stage's width "
        "(Samudra 2's are 280, 380, 480, 520) and be divisible by 4.",
    )
    pole_mask: bool = True

    def build_network(
        self,
        prog_channels: int,
        boundary_channels: int,
        out_channels: int,
        input_steps: int,
        grid_sizes: list[GridSize],
    ) -> sam.models.Samudra:
        network = super().build_network(
            prog_channels, boundary_channels, out_channels, input_steps, grid_sizes
        )
        unet = network.unet
        (h, w), n = grid_sizes[0], unet.num_steps
        for i in self.swin_levels:
            if not 0 <= i < n:
                raise ValueError(
                    f"swin_levels holds {i}; the U-Net has levels 0..{n - 1}"
                )
            # Library gap: the stages report widths but not grid sizes, so this
            # repeats the pooling's arithmetic (each level floors half the last).
            grid = (h // 2**i, w // 2**i)
            if grid[0] % self.swin_window or grid[1] % self.swin_window:
                raise ValueError(
                    f"level {i} runs at {grid[0]}x{grid[1]}, which window "
                    f"{self.swin_window} doesn't divide"
                )
            for stage in (unet.levels[i], unet.up_levels[n - 1 - i]):
                swin = SwinStage(
                    stage.channels,
                    self.swin_head_dim,
                    self.swin_window,
                    self.swin_blocks,
                    self.pole_mask,
                )
                # As in experiments/axial-attention: a stage can replace its
                # block but not append to it, so its parameters gain a `.0.`.
                stage.block = nn.Sequential(stage.block, swin)
        return network


# --- The load-balancing loss ---------------------------------------------------


class RolloutWithAux(sam.objective.Rollout):
    """The rollout loss plus the network's auxiliary loss, averaged over steps
    as Otter does (otter/models/losses/loss_fn.py, gather_load_balancing_losses).
    """

    def loss(self, emulator: sam.Emulator, batch: Any) -> TrainBatchOutput:
        network = emulator.network
        if not isinstance(network, SwinUNet):
            raise TypeError(f"rollout_with_aux needs type: otter, not {type(network)}")
        network.aux_sink = []
        try:
            output = super().loss(emulator, batch)
            aux = torch.stack(network.aux_sink).mean()
        finally:
            network.aux_sink = None
        # Library gap: TrainBatchOutput has one loss and a per-channel
        # breakdown, so the auxiliary term is neither logged apart nor shown
        # to the dynamic loss; it only joins the total.
        return TrainBatchOutput(output.loss + aux, output.loss_per_channel)


@sam.register_objective("rollout_with_aux")
class RolloutWithAuxConfig(RolloutObjectiveConfig):
    """``rollout``, plus the network's auxiliary (load-balancing) loss."""

    def build(self, loss: Any, data: "sam.OceanData") -> RolloutWithAux:
        return RolloutWithAux(
            loss,
            detach_every=self.detach_every,
            delayed_loss_estimate=self.delayed_loss_estimate,
        )


# --- Otter's optimizer -----------------------------------------------------------


class MuonAdamW(torch.optim.Optimizer):
    """Muon for the 2-D weight matrices and AdamW for everything else, as Otter
    trains. Adapted from otter/experiment/utils.py (``get_muon_optimizer``).

    Muon orthogonalises each matrix's momentum (five Newton-Schulz steps), and
    ``adjust_lr_fn="match_rms_adamw"`` scales its step so one learning rate and
    weight decay serve both halves. Convolutions, norms and biases aren't 2-D
    and go to AdamW.

    It is one optimizer, so Samudra's trainer, schedules and checkpoints use it
    unchanged: ``param_groups`` are the two inner optimizers' own groups, so a
    schedule that sets ``lr`` sets both.
    """

    def __init__(
        self,
        params: Any,
        *,
        lr: float,
        momentum: float,
        betas: tuple[float, float],
        weight_decay: float,
    ) -> None:
        params = [p for p in params if p.requires_grad]
        matrices = [p for p in params if p.ndim == 2]
        rest = [p for p in params if p.ndim != 2]
        if not matrices or not rest:
            raise ValueError("MuonAdamW needs both 2-D and other parameters")
        super().__init__(params, {"lr": lr})
        self.muon = torch.optim.Muon(
            matrices,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            adjust_lr_fn="match_rms_adamw",
        )
        self.adamw = torch.optim.AdamW(
            rest, lr=lr, betas=betas, weight_decay=weight_decay
        )
        self.param_groups = self.muon.param_groups + self.adamw.param_groups

    @torch.no_grad()
    def step(self, closure: Any = None) -> None:  # type: ignore[override]
        if closure is not None:
            raise ValueError("MuonAdamW takes no closure")
        self.muon.step()
        self.adamw.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:  # type: ignore[override]
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:  # type: ignore[override]
        self.muon.load_state_dict(state_dict["muon"])
        self.adamw.load_state_dict(state_dict["adamw"])


@sam.register_optimizer("muon_adamw")
class MuonAdamWConfig(OptimizerConfig):
    """Otter's optimizer: Muon for matrices, AdamW for the rest."""

    momentum: float = pydantic.Field(default=0.95, gt=0, lt=1)
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = pydantic.Field(default=0.1, ge=0)

    def build(self, learning_rate: float) -> Any:
        return functools.partial(
            MuonAdamW,
            lr=learning_rate,
            momentum=self.momentum,
            betas=self.betas,
            weight_decay=self.weight_decay,
        )


@sam.register_schedule("warmup_cosine")
class WarmupCosineConfig(ScheduleConfig):
    """A linear warmup from ``start_factor`` times the learning rate, then a
    cosine decay to zero, stepped per epoch like Samudra's other schedules.

    Otter warms up over 500 optimizer steps; at 1° an epoch is about 180
    steps, so the default is 3 epochs.
    """

    # Library gap: `cosine_with_warmup` asserts a single parameter group, and
    # schedules step per epoch only, so a warmup in optimizer steps (Otter's)
    # can only be approximated in whole epochs.
    warmup_epochs: int = pydantic.Field(default=3, ge=1)
    start_factor: float = pydantic.Field(default=0.1, gt=0, le=1)

    def build(
        self, optimizer: torch.optim.Optimizer, epochs: int
    ) -> torch.optim.lr_scheduler.LRScheduler:
        total = self.target_epochs if self.target_epochs is not None else epochs
        if self.warmup_epochs >= total:
            raise ValueError("warmup_epochs must be fewer than the run's epochs")
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=self.start_factor, total_iters=self.warmup_epochs
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total - self.warmup_epochs
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[self.warmup_epochs]
        )


# --- Sizes ---------------------------------------------------------------------


def describe(model: BaseModelConfig, grid: GridSize = (180, 360)) -> str:
    """Parameters and forward FLOPs per call, for the 1° residual 2→1 inputs
    (two states of 77 channels and two of 4 forcing channels, one state out).
    """
    from torch.utils.flop_counter import FlopCounterMode

    prog, boundary, out = 2 * 77, 2 * 4, 77
    with torch.device("meta"):
        network: nn.Module = model.build_network(
            prog_channels=prog,
            boundary_channels=boundary,
            out_channels=out,
            input_steps=2,
            grid_sizes=[grid],
        ).eval()
    params = sum(p.numel() for p in network.parameters())
    if isinstance(model, OtterConfig) and model.feedforward.type == "moe":
        # Routing depends on the data, which meta tensors don't hold.
        return f"{params / 1e6:.2f} M parameters (FLOPs depend on the routing)"
    with torch.device("meta"):
        ctx = BatchGrid(
            label_mask=torch.ones(out, *grid, dtype=torch.bool),
            input_resolution_cpu=(
                torch.linspace(-89.5, 89.5, grid[0], device="cpu"),
                torch.linspace(0.5, 359.5, grid[1], device="cpu"),
            ),
            output_resolution_cpu=(torch.zeros(grid[0]), torch.zeros(grid[1])),
        )
        inputs = (torch.zeros(1, prog, *grid), torch.zeros(1, boundary, *grid), ctx)
        time = {"time": torch.zeros(1, 1, dtype=torch.long)}
        counter = FlopCounterMode(display=False)
        with counter, torch.no_grad():
            network(*inputs, **(time if isinstance(network, SwinUNet) else {}))
    return (
        f"{params / 1e6:.2f} M parameters, {counter.get_total_flops() / 1e12:.2f} TFLOP"
    )


if __name__ == "__main__":
    import yaml

    import samudra.config_base  # noqa: F401 (lets yaml.safe_load read !include)

    for path in sys.argv[1:]:
        with open(path) as f:
            values = yaml.safe_load(f)
        config = sam.config.MODELS[values["type"]].model_validate(values)
        print(f"{path}: {describe(config)}")
