import torch

from .config import ModelSettings
from .encoder import FeatureEncoder


class DrawingEncoder(FeatureEncoder):
    def __init__(self, config: ModelSettings):
        super().__init__(config, [stage.drawing for stage in config.levels],
                         in_channels=4, groups=config.group_norm_groups_drawings)

    def forward(self, drawing: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
        return super().forward(torch.cat([drawing, mask], dim=1))
