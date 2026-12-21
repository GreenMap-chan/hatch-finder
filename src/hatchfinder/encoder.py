import torch
from torch import nn

from .config import EncoderLevelSettings, ModelSettings
from .residual_block import FeatureGroupNorm, ResidualBlock
from .spatial_transformer import SpatialTransformer


class FeatureEncoder(nn.Module):
    """Build an independent feature pyramid for one input branch."""

    def __init__(self, config: ModelSettings, levels: list[EncoderLevelSettings], *, in_channels: int, groups: int):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.transformers = nn.ModuleDict()
        kernel = config.kernel_size

        for index, stage in enumerate(levels):
            channels = stage.channels
            stride = 1 if index == 0 else config.downsample_stride
            self.blocks.append(nn.Sequential(
                nn.Conv2d(in_channels, channels, kernel, stride=stride, padding=kernel // 2),
                FeatureGroupNorm(groups, channels),
                nn.GELU(),
                nn.Conv2d(channels, channels, kernel, padding=kernel // 2),
                FeatureGroupNorm(groups, channels),
                nn.GELU(),
                *(ResidualBlock(channels=channels, num_groups=groups, kernel_size=kernel)
                  for _ in range(stage.residual_blocks)),
            ))
            in_channels = channels

        # Keep initialization and registration order stable across both branches.
        for index, stage in enumerate(levels):
            if stage.transformer is not None:
                self.transformers[str(index)] = SpatialTransformer(
                    channels=stage.channels, **stage.transformer.model_dump(),
                )

    def forward(self, x: torch.Tensor, *, last_level: int | None = None) -> list[torch.Tensor]:
        features = []
        for level, block in enumerate(self.blocks):
            x = block(x)
            key = str(level)
            if key in self.transformers:
                x = self.transformers[key](x)
            features.append(x)
            if level == last_level:
                break
        return features
