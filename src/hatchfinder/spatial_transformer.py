import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _window_bands(length: int, window: int, shifted: bool):
    """Runs of equal-size windows along one axis, with clipped edge windows."""
    if length <= window:
        return [(0, length, length)]
    start = window // 2 if shifted else 0
    end = start + (length - start) // window * window
    bands = []
    if start:
        bands.append((0, start, start))
    if end > start:
        bands.append((start, end, window))
    if end < length:
        bands.append((end, length, length - end))
    return bands


def _window_attention(x: torch.Tensor, layer: nn.Module, window: int, shifted: bool) -> torch.Tensor:
    # Batch windows of equal shape. Edge tokens attend only to real neighbours.
    batch, height, width, channels = x.shape
    x_bands = _window_bands(width, window, shifted)
    rows = []
    for top, bottom, wh in _window_bands(height, window, shifted):
        cols = []
        for left, right, ww in x_bands:
            nh, nw = (bottom - top) // wh, (right - left) // ww
            tile = x[:, top:bottom, left:right].reshape(batch, nh, wh, nw, ww, channels)
            tokens = tile.transpose(2, 3).reshape(batch * nh * nw, wh * ww, channels)
            updated = layer(tokens).reshape(batch, nh, nw, wh, ww, channels)
            cols.append(updated.transpose(2, 3).reshape(batch, bottom - top, right - left, channels))
        rows.append(cols[0] if len(cols) == 1 else torch.cat(cols, dim=2))
    return rows[0] if len(rows) == 1 else torch.cat(rows, dim=1)


class SpatialTransformer(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        num_blocks: int = 1,
        downsample: int = 1,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        initial_gate: float = 0.01,
        min_axis_tokens: int | None = None,
        window_size: int | None = None,
        global_downsample: int | None = None,
    ):
        super().__init__()

        if channels % num_heads != 0:
            raise ValueError(
                f"channels ({channels}) must be divisible by "
                f"num_heads ({num_heads})"
            )

        if channels % 4 != 0:
            raise ValueError(
                "channels must be divisible by 4 for 2D positional encoding"
            )

        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")

        if downsample < 1:
            raise ValueError("downsample must be >= 1")

        self.channels = channels
        self.downsample = downsample
        self.min_axis_tokens = min_axis_tokens
        self.window_size = window_size
        self.global_downsample = 4 if global_downsample is None else global_downsample

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=channels,
            nhead=num_heads,
            dim_feedforward=int(channels * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_blocks,
            enable_nested_tensor=False,
        )

        # Transformer изначально не влияет на CNN features.
        self.gate = nn.Parameter(
            torch.tensor(float(initial_gate))
        )

    def _positional_encoding(
        self,
        height: int,
        width: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:

        quarter_dim = self.channels // 4

        y = torch.arange(
            height,
            device=device,
            dtype=torch.float32,
        )

        x = torch.arange(
            width,
            device=device,
            dtype=torch.float32,
        )

        frequencies = torch.exp(
            torch.arange(
                quarter_dim,
                device=device,
                dtype=torch.float32,
            )
            * (-math.log(10000.0) / max(quarter_dim - 1, 1))
        )

        y = y[:, None] * frequencies[None, :]
        x = x[:, None] * frequencies[None, :]

        y_encoding = torch.cat(
            [torch.sin(y), torch.cos(y)],
            dim=1,
        )

        x_encoding = torch.cat(
            [torch.sin(x), torch.cos(x)],
            dim=1,
        )

        y_encoding = y_encoding[:, None, :].expand(
            height,
            width,
            -1,
        )

        x_encoding = x_encoding[None, :, :].expand(
            height,
            width,
            -1,
        )

        encoding = torch.cat(
            [y_encoding, x_encoding],
            dim=-1,
        )

        encoding = encoding.reshape(
            1,
            height * width,
            self.channels,
        )

        return encoding.to(dtype=dtype)

    def _windowed_transformer(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, _, channels = tokens.shape
        spatial = tokens.reshape(batch, height, width, channels)
        for index in range(len(self.transformer.layers) - 1):
            spatial = _window_attention(spatial, self.transformer.layers[index], self.window_size,
                                        shifted=index % 2 == 1)
        detail = spatial.permute(0, 3, 1, 2)
        stride = tuple(min(self.global_downsample, n) for n in (height, width))
        if stride == (1, 1):
            return self.transformer.layers[-1](spatial.reshape(batch, -1, channels))
        coarse = F.avg_pool2d(detail, stride, ceil_mode=True, count_include_pad=False)
        summary = coarse.flatten(2).transpose(1, 2)
        delta = (self.transformer.layers[-1](summary) - summary).transpose(1, 2).reshape_as(coarse)
        detail = detail + F.interpolate(delta, size=(height, width), mode="bilinear", align_corners=False)
        return detail.flatten(2).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        identity = x

        # [B, C, H, W] -> [B, C, h, w]
        if self.downsample > 1:
            size = x.shape[-2:]
            stride = tuple(min(self.downsample, n) for n in size)
            if self.min_axis_tokens is not None:
                stride = tuple(min(self.downsample, max(1, n // self.min_axis_tokens)) for n in size)
            if stride != (1, 1):
                x = F.avg_pool2d(x, stride, ceil_mode=True, count_include_pad=False)

        batch_size, channels, height, width = x.shape

        # [B, C, H, W] -> [B, H*W, C]
        x = x.flatten(2).transpose(1, 2)

        positional_encoding = self._positional_encoding(
            height=height,
            width=width,
            device=x.device,
            dtype=x.dtype,
        )

        x = x + positional_encoding

        # [B, N, C] -> [B, N, C]
        if self.window_size is None:
            x = self.transformer(x)
        else:
            x = self._windowed_transformer(x, height, width)

        # [B, N, C] -> [B, C, H, W]
        x = x.transpose(1, 2).reshape(
            batch_size,
            channels,
            height,
            width,
        )

        # Возвращаем исходное spatial resolution.
        if x.shape[-2:] != identity.shape[-2:]:
            x = F.interpolate(
                x,
                size=identity.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        return identity + self.gate * x
