from importlib.metadata import PackageNotFoundError, version

from .config import (
    AugmentationSettings,
    Config,
    CrossAttentionConfig,
    CrossAttentionBlockSettings,
    CrossAttentionSettings,
    DataSettings,
    ModelSettings,
    ModelLevelSettings,
    PixelCorrelationSettings,
    OutputSettings,
    RuntimeSettings,
    SearchMaskGenerationSettings,
    TrainingSettings,
    TransformerBlockSettings,
    load_config,
    save_config,
)
from .hatch_finder import HatchFinder
from .train import Train
from .checkpoint import convert_checkpoint_to_model


__all__ = [
    "AugmentationSettings",
    "Config",
    "CrossAttentionConfig",
    "CrossAttentionBlockSettings",
    "CrossAttentionSettings",
    "DataSettings",
    "HatchFinder",
    "ModelSettings",
    "ModelLevelSettings",
    "PixelCorrelationSettings",
    "OutputSettings",
    "RuntimeSettings",
    "SearchMaskGenerationSettings",
    "Train",
    "TrainingSettings",
    "TransformerBlockSettings",
    "load_config",
    "save_config",
    "convert_checkpoint_to_model",
]

try:
    __version__ = version("hatchfinder")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"
