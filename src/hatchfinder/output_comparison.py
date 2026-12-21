
from typing import Any

import torch
import torch.nn as nn

from .config import ModelSettings


class LightweightMatcher(nn.Module):
    def __init__(self, drawing_dim: int, hatch_dim: int, output_dim: int):
        super().__init__()
        self.drawing = nn.Identity() if drawing_dim == output_dim else nn.Conv2d(drawing_dim, output_dim, 1)
        self.hatch = nn.Linear(hatch_dim, output_dim)

    def forward(self, drawing: torch.Tensor, hatch: torch.Tensor) -> torch.Tensor:
        return self.drawing(drawing) * self.hatch(hatch)[:, :, None, None]

class OutputComparison(nn.Module):
    def __init__(self, config: ModelSettings, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.config = config

        self.matchers = nn.ModuleDict({
            str(level): (
                LightweightMatcher(config.drawing_match_dim(level), match.dim, match.feature_dim)
                if match.lightweight
                else self._create_matcher(match.dim, config.matcher_hidden_channels(level), match.feature_dim)
            )
            for level, stage in enumerate(config.levels) if (match := stage.enabled_matching) is not None
        })

    def _create_matcher(
        self,
        match_dim: int,
        hidden_channels: list[int],
        output_dim: int,
    ):
        layers = []
        in_channels = match_dim * 4

        for out_channels in hidden_channels:
            layers.extend([
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                ),
                nn.GELU(),
            ])
            in_channels = out_channels

        layers.append(
            nn.Conv2d(
                in_channels,
                output_dim,
                kernel_size=1,
            )
        )

        return nn.Sequential(*layers)

    def _compare(
        self,
        drawing_vectors: torch.Tensor,
        hatch_vector: torch.Tensor,
        matcher: nn.Module,
    ) -> torch.Tensor:
        hatch_map = hatch_vector[:, :, None, None].expand(
            -1,
            -1,
            drawing_vectors.shape[2],
            drawing_vectors.shape[3],
        )

        comparison = torch.cat(
            [
                drawing_vectors,
                hatch_map,
                torch.abs(drawing_vectors - hatch_map),
                drawing_vectors * hatch_map,
            ],
            dim=1,
        )

        return matcher(comparison)

    def forward(
        self,
        drawing_vectors: list[torch.Tensor | None],
        hatch_vectors: list[torch.Tensor | None],
    ) -> list[torch.Tensor | None]:
        matching_maps: list[torch.Tensor | None] = [None] * len(drawing_vectors)

        for level, (drawing_vector, hatch_vector) in enumerate(zip(
            drawing_vectors,
            hatch_vectors,
        )):
            key = str(level)
            if key not in self.matchers:
                continue
            if drawing_vector is None or hatch_vector is None:
                raise RuntimeError(f"Missing vectors for enabled matching level {level}")

            matcher = self.matchers[key]
            if isinstance(matcher, LightweightMatcher):
                matching_maps[level] = matcher(drawing_vector, hatch_vector)
            else:
                matching_maps[level] = self._compare(drawing_vector, hatch_vector, matcher)

        return matching_maps
