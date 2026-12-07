
import torch
import torch.nn as nn


class FeatureGroupNorm(nn.GroupNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # A tiny scaled crop can leave one value per group. Its variance is zero.
        if x.numel() == self.num_groups:
            return torch.group_norm(
                x, self.num_groups, self.weight, self.bias, self.eps, torch.backends.cudnn.enabled
            )
        return super().forward(x)


class ResidualBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        num_groups: int,
        kernel_size: int,
    ):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            FeatureGroupNorm(
                num_groups=num_groups,
                num_channels=channels,
            ),
            nn.GELU(),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            FeatureGroupNorm(
                num_groups=num_groups,
                num_channels=channels,
            ),
        )

        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(
            x + self.block(x)
        )
