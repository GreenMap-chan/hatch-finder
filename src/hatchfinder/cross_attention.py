import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import CrossAttentionBlockSettings


def spatial_token_grid(height: int, width: int, budget: int) -> tuple[int, int]:
    """Fit the feature map's aspect ratio within the available token count."""
    if height * width <= budget:
        return height, width
    if height == width:
        return math.isqrt(budget), math.isqrt(budget)
    short, long = sorted((height, width))
    max_short = min(short, math.isqrt(budget))
    min_short = min(2, max_short)
    short_grid = max(min_short, min(max_short, round(math.sqrt(budget * short / long))))
    long_grid = min(long, budget // short_grid, round(math.sqrt(budget * long / short)))
    return (short_grid, long_grid) if height <= width else (long_grid, short_grid)


class CrossAttention(nn.Module):
    """Match drawing queries to pooled hatch tokens without a global collapse."""

    def __init__(
        self,
        hatch_channels: int,
        match_dim: int,
        output_dim: int,
        settings: CrossAttentionBlockSettings,
        multiscale: bool = False,
    ):
        super().__init__()
        self.downsample = settings.downsample
        self.token_budget = settings.token_budget
        self.num_heads = settings.num_heads
        if match_dim % self.num_heads:
            raise ValueError("cross_attention match_dim must be divisible by num_heads")
        self.head_dim = match_dim // self.num_heads
        self.dropout = settings.dropout
        self.hatch_projection = nn.Linear(hatch_channels, match_dim)
        self.position_projection = nn.Linear(2, match_dim, bias=False)
        self.query_norm = nn.LayerNorm(match_dim)
        self.hatch_norm = nn.LayerNorm(match_dim)
        self.query_projection = nn.Linear(match_dim, match_dim)
        self.key_value_projection = nn.Linear(match_dim, 2 * match_dim)
        self.context_projection = nn.Linear(match_dim, match_dim)
        self.drawing_comparison = nn.Linear(match_dim, match_dim)
        self.hatch_comparison = nn.Linear(3 * match_dim, match_dim, bias=False)
        self.match_output = nn.Linear(match_dim, output_dim)
        self.gate = nn.Parameter(torch.tensor(float(settings.initial_gate)))
        self.scale_score = nn.Linear(output_dim, 1) if multiscale else None
        if self.scale_score is not None:
            nn.init.zeros_(self.scale_score.weight)
            nn.init.zeros_(self.scale_score.bias)

    def encode_hatch(self, feature: torch.Tensor) -> torch.Tensor:
        grid = spatial_token_grid(*feature.shape[-2:], self.token_budget)
        pooled = feature if grid == feature.shape[-2:] else F.adaptive_avg_pool2d(feature, grid)
        tokens = self.hatch_projection(pooled.flatten(2).transpose(1, 2))
        height, width = grid
        # Cell centers in units of the longest original feature-map side.
        h, w = feature.shape[-2:]
        y = ((torch.arange(height, device=feature.device) + 0.5) * (2 / height) - 1) * (h / max(h, w))
        x = ((torch.arange(width, device=feature.device) + 0.5) * (2 / width) - 1) * (w / max(h, w))
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        coords = torch.stack((yy, xx), dim=-1).reshape(1, -1, 2)
        tokens = self.hatch_norm(tokens + self.position_projection(coords.to(dtype=tokens.dtype)))
        return self.key_value_projection(tokens)

    def _heads(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, length, _ = tokens.shape
        return tokens.reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, drawing: torch.Tensor, hatch: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
        # A feature map is also accepted when using the block on its own.
        token_sets = [self.encode_hatch(hatch)] if isinstance(hatch, torch.Tensor) else hatch
        spatial_size = drawing.shape[-2:]
        if self.downsample > 1:
            drawing = F.avg_pool2d(
                drawing,
                kernel_size=tuple(min(self.downsample, size) for size in spatial_size),
                stride=self.downsample,
                ceil_mode=True,
                count_include_pad=False,
            )
        batch, _, height, width = drawing.shape
        queries = drawing.flatten(2).transpose(1, 2)
        query_heads = self._heads(self.query_projection(self.query_norm(queries)))
        drawing_evidence = self.drawing_comparison(queries)
        matches = []
        for tokens in token_sets:
            keys, values = tokens.chunk(2, dim=-1)
            attended = F.scaled_dot_product_attention(
                query_heads, self._heads(keys), self._heads(values),
                dropout_p=self.dropout if self.training else 0.0,
            )
            context = self.context_projection(attended.transpose(1, 2).reshape_as(queries))
            comparison = torch.cat((context, (queries - context).abs(), queries * context), dim=-1)
            matches.append(self.match_output(F.gelu(drawing_evidence + self.hatch_comparison(comparison))))
        if self.scale_score is None:
            result = matches[0]
        else:
            scores = [self.scale_score(match) for match in matches]
            # The last candidate has zero evidence. Its weight can suppress all scales.
            scores.append(torch.zeros_like(scores[0]))
            scores = torch.cat(scores, dim=-1)
            weights = scores.softmax(dim=-1, dtype=torch.float32 if scores.dtype != torch.float64 else scores.dtype)
            weights = weights.to(matches[0].dtype)
            result = matches[0] * weights[..., :1]
            for i, match in enumerate(matches[1:], 1):
                result = torch.addcmul(result, match, weights[..., i:i + 1])
        result = result.transpose(1, 2).reshape(batch, -1, height, width)
        if self.downsample > 1:
            result = F.interpolate(result, size=spatial_size, mode="bilinear", align_corners=False)
        return self.gate * result
