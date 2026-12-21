import torch
import torch.nn as nn

from .residual_block import FeatureGroupNorm, ResidualBlock
from .spatial_transformer import SpatialTransformer

from .config import ModelSettings



class HatchEncoder(nn.Module):
    def __init__(self, config: ModelSettings):
        super().__init__()

        self.blocks = nn.ModuleList()
        self.transformers = nn.ModuleDict()

        in_channels = 3

        for i, stage in enumerate(config.levels):
            out_channels = stage.hatch.channels
            layers = [
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=config.kernel_size,
                    stride=1 if i == 0 else config.downsample_stride,
                    padding=config.kernel_size // 2,
                ),
                FeatureGroupNorm(
                    num_groups=config.group_norm_groups_hatchings,
                    num_channels=out_channels,
                ),
                nn.GELU(),

                nn.Conv2d(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=config.kernel_size,
                    stride=1,
                    padding=config.kernel_size // 2,
                ),
                FeatureGroupNorm(
                    num_groups=config.group_norm_groups_hatchings,
                    num_channels=out_channels,
                ),
                nn.GELU(),
            ]

            for _ in range(stage.hatch.residual_blocks):
                layers.append(
                    ResidualBlock(
                        channels=out_channels,
                        num_groups=config.group_norm_groups_hatchings,
                        kernel_size=config.kernel_size,
                    )
                )

            self.blocks.append(nn.Sequential(*layers))
            in_channels = out_channels

        for level, stage in enumerate(config.levels):
            if stage.hatch.transformer is not None:
                self.transformers[str(level)] = SpatialTransformer(
                    channels=stage.hatch.channels,
                    **stage.hatch.transformer.model_dump(exclude={"level"}),
                )

    def forward(self, hatch: torch.Tensor, *, last_level: int | None = None):
        features = []

        x = hatch

        for level, block in enumerate(self.blocks):
            x = block(x)
            if str(level) in self.transformers:
                x = self.transformers[str(level)](x)
            features.append(x)
            if level == last_level:
                break

        return features
