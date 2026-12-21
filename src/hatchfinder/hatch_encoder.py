from .config import ModelSettings
from .encoder import FeatureEncoder


class HatchEncoder(FeatureEncoder):
    def __init__(self, config: ModelSettings):
        super().__init__(config, [stage.hatch for stage in config.levels],
                         in_channels=3, groups=config.group_norm_groups_hatchings)
