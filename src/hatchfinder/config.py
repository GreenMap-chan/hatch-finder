from pathlib import Path
from typing import Annotated, Literal

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator


PT_FORMAT_VERSION = 1
ResizeInterpolation = Literal["nearest", "bilinear", "bicubic", "lanczos", "random"]
ImageSide = Annotated[int, Field(strict=True, gt=0)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ImageAugmentationOverrides(StrictModel):
    """None means inherit the shared augmentation setting."""

    enabled: bool | None = None
    horizontal_flip_probability: float | None = None
    vertical_flip_probability: float | None = None
    rotate_90_probability: float | None = None
    affine_probability: float | None = None
    affine_angle_degrees: float | None = None
    affine_translate_percent: float | None = None
    affine_scale_min: float | None = None
    affine_scale_max: float | None = None
    resize_probability: float | None = None
    resize_scale_min: float | None = None
    resize_scale_max: float | None = None
    resize_min_side: int | None = None
    resize_interpolation: ResizeInterpolation | None = None
    brightness_probability: float | None = None
    brightness_min: float | None = None
    brightness_max: float | None = None
    contrast_probability: float | None = None
    contrast_min: float | None = None
    contrast_max: float | None = None
    gamma_probability: float | None = None
    gamma_min: float | None = None
    gamma_max: float | None = None
    blur_probability: float | None = None
    blur_kernel_size: int | None = None
    blur_sigma_min: float | None = None
    blur_sigma_max: float | None = None
    noise_probability: float | None = None
    noise_std_min: float | None = None
    noise_std_max: float | None = None
    color_overlay_probability: float | None = None
    color_overlay_alpha_min: float | None = None
    color_overlay_alpha_max: float | None = None


class AugmentationSettings(StrictModel):
    enabled: bool = True
    seed: int = 42
    max_retries: int = Field(default=5, ge=1)
    horizontal_flip_probability: float = Field(default=0.5, ge=0.0, le=1.0)
    vertical_flip_probability: float = Field(default=0.5, ge=0.0, le=1.0)
    rotate_90_probability: float = Field(default=0.75, ge=0.0, le=1.0)
    affine_probability: float = Field(default=0.5, ge=0.0, le=1.0)
    affine_angle_degrees: float = Field(default=2.0, ge=0.0)
    affine_translate_percent: float = Field(default=0.02, ge=0.0)
    affine_scale_min: float = Field(default=0.95, gt=0.0)
    affine_scale_max: float = Field(default=1.05, gt=0.0)
    resize_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    resize_scale_min: float = Field(default=0.5, gt=0.0, allow_inf_nan=False)
    resize_scale_max: float = Field(default=1.5, gt=0.0, allow_inf_nan=False)
    resize_min_side: int = Field(default=1, ge=1)
    resize_interpolation: ResizeInterpolation = "nearest"
    brightness_probability: float = Field(default=0.3, ge=0.0, le=1.0)
    brightness_min: float = Field(default=0.9, ge=0.0)
    brightness_max: float = Field(default=1.1, ge=0.0)
    contrast_probability: float = Field(default=0.3, ge=0.0, le=1.0)
    contrast_min: float = Field(default=0.85, ge=0.0)
    contrast_max: float = Field(default=1.15, ge=0.0)
    gamma_probability: float = Field(default=0.2, ge=0.0, le=1.0)
    gamma_min: float = Field(default=0.9, gt=0.0)
    gamma_max: float = Field(default=1.1, gt=0.0)
    blur_probability: float = Field(default=0.15, ge=0.0, le=1.0)
    blur_kernel_size: int = Field(default=3, gt=0)
    blur_sigma_min: float = Field(default=0.1, gt=0.0)
    blur_sigma_max: float = Field(default=0.8, gt=0.0)
    noise_probability: float = Field(default=0.2, ge=0.0, le=1.0)
    noise_std_min: float = Field(default=0.002, ge=0.0)
    noise_std_max: float = Field(default=0.015, ge=0.0)
    color_overlay_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    color_overlay_alpha_min: float = Field(default=0.02, ge=0.0, le=1.0)
    color_overlay_alpha_max: float = Field(default=0.15, ge=0.0, le=1.0)
    drawing: ImageAugmentationOverrides | None = None
    hatch: ImageAugmentationOverrides | None = None

    @model_validator(mode="before")
    @classmethod
    def migrate_rotation_settings(cls, data):
        """Old per-input rotation names remain explicitly independent overrides."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        for branch in ("drawing", "hatch"):
            key = f"{branch}_rotate_90_probability"
            if key not in data:
                continue
            value = data.pop(key)
            if value is None:
                continue
            overrides = data.get(branch)
            if isinstance(overrides, ImageAugmentationOverrides):
                overrides = overrides.model_dump(exclude_none=True)
            if overrides is not None and not isinstance(overrides, dict):
                raise ValueError(f"augmentation.{branch} must be a mapping")
            overrides = dict(overrides or {})
            existing = overrides.get("rotate_90_probability")
            if existing is not None and existing != value:
                raise ValueError(f"Conflicting {key} and {branch}.rotate_90_probability")
            overrides["rotate_90_probability"] = value
            data[branch] = overrides
        return data

    def independent_transform(self, branch: Literal["drawing", "hatch"], transform: str) -> bool:
        overrides = getattr(self, branch)
        return overrides is not None and any(
            field.startswith(transform + "_") and getattr(overrides, field) is not None
            for field in ImageAugmentationOverrides.model_fields
        )

    def for_branch(self, branch: Literal["drawing", "hatch"]) -> "AugmentationSettings":
        """Resolve partial overrides, validating ranges after inheritance."""
        data = self.model_dump(exclude={"drawing", "hatch"})
        overrides = getattr(self, branch)
        if overrides is not None:
            patch = overrides.model_dump(exclude_none=True)
            data.update(patch)
        # The global switch always wins, including over branch enabled: true.
        data["enabled"] = self.enabled and data["enabled"]
        return AugmentationSettings.model_validate(data)

    @model_validator(mode="after")
    def validate_ranges(self) -> "AugmentationSettings":
        if self.blur_kernel_size % 2 == 0:
            raise ValueError("blur_kernel_size must be odd")
        ranges = (
            ("affine_scale", self.affine_scale_min, self.affine_scale_max),
            ("resize_scale", self.resize_scale_min, self.resize_scale_max),
            ("brightness", self.brightness_min, self.brightness_max),
            ("contrast", self.contrast_min, self.contrast_max),
            ("gamma", self.gamma_min, self.gamma_max),
            ("blur_sigma", self.blur_sigma_min, self.blur_sigma_max),
            ("noise_std", self.noise_std_min, self.noise_std_max),
            ("color_overlay_alpha", self.color_overlay_alpha_min, self.color_overlay_alpha_max),
        )
        for name, minimum, maximum in ranges:
            if minimum > maximum:
                raise ValueError(f"{name}_min must not exceed {name}_max")
        for branch in ("drawing", "hatch"):
            if getattr(self, branch) is not None:
                try:
                    self.for_branch(branch)
                except ValueError as error:
                    raise ValueError(f"augmentation.{branch}: {error}") from error
        return self

class TransformerSettings(StrictModel):
    level: int = Field(ge=0)
    num_heads: int = Field(default=8, gt=0)
    num_blocks: int = Field(default=1, ge=1)
    downsample: int = Field(default=1, ge=1)
    min_axis_tokens: int | None = Field(default=None, ge=1)
    window_size: int | None = Field(default=None, ge=1)
    global_downsample: int | None = Field(default=None, ge=1)
    mlp_ratio: float = Field(default=4.0, gt=0.0, allow_inf_nan=False)
    dropout: float = Field(default=0.0, ge=0.0, le=1.0)
    initial_gate: float = Field(default=0.01, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_windows(self) -> "TransformerSettings":
        if self.global_downsample is not None and self.window_size is None:
            raise ValueError("global_downsample requires window_size")
        if self.window_size is not None and self.num_blocks < 2:
            raise ValueError("window_size requires at least one local and one global block")
        return self

class CrossAttentionSettings(StrictModel):
    """Attention parameters for one matching level."""
    level: int = Field(ge=0)
    num_heads: int = Field(default=8, gt=0)
    downsample: int = Field(default=1, ge=1)
    token_budget: int = Field(default=36, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, le=1.0)
    initial_gate: float = Field(default=0.01, allow_inf_nan=False)


class CrossAttentionConfig(StrictModel):
    """Legend scales shared by the enabled matching levels."""
    hatch_scales: list[Annotated[float, Field(gt=0, allow_inf_nan=False)]] = Field(
        default_factory=lambda: [1.0], min_length=1
    )
    levels: list[CrossAttentionSettings] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_scales(self) -> "CrossAttentionConfig":
        if len(set(self.hatch_scales)) != len(self.hatch_scales):
            raise ValueError("cross_attention.hatch_scales must be distinct")
        if self.hatch_scales != [1.0] and not self.levels:
            raise ValueError("cross_attention.hatch_scales other than [1.0] require cross_attention.levels")
        return self


def _normalize_cross_attention(settings: dict) -> dict:
    """Move legacy fields without filling defaults, so partial overrides can inherit."""
    attention = settings.get("cross_attention", {})
    if isinstance(attention, (list, tuple)):
        attention = {"levels": attention}
    elif "hatch_scales" not in settings:
        return settings
    result = dict(settings)
    if "hatch_scales" in result:
        if isinstance(attention, CrossAttentionConfig):
            attention = attention.model_dump(exclude_unset=True)
        if not isinstance(attention, dict):
            raise ValueError("cross_attention must be a mapping or a list of levels")
        scales = result.pop("hatch_scales")
        if "hatch_scales" in attention and scales != attention["hatch_scales"]:
            raise ValueError("Conflicting model.hatch_scales and model.cross_attention.hatch_scales")
        attention = {**attention, "hatch_scales": scales}
    result["cross_attention"] = attention
    return result


class PixelCorrelationSettings(StrictModel):
    enabled: bool = False
    hidden_channels: int = Field(default=16, gt=0)
    downsample: int = Field(default=4, gt=0)


class ModelSettings(StrictModel):
    pixel_correlation: PixelCorrelationSettings = Field(default_factory=PixelCorrelationSettings)
    drawing_channels: list[int] = Field(default_factory=lambda: [32, 64, 128])
    hatch_channels: list[int] = Field(default_factory=lambda: [32, 64, 128])
    hatch_pool_sizes: list[int] = Field(default_factory=lambda: [2, 4, 6])
    lightweight_matching_levels: list[int] = Field(default_factory=list)
    match_dims: list[int] = Field(default_factory=lambda: [64, 128, 256])
    match_feature_dims: list[int] = Field(default_factory=lambda: [8, 16, 32])
    match_gate_initial_values: list[float] = Field(
        default_factory=lambda: [0.01, 0.01, 1.0]
    )
    matcher_channels: list[int] = Field(default_factory=lambda: [256, 64])
    drawing_residual_blocks: list[int] = Field(default_factory=lambda: [1, 1, 1])
    hatch_residual_blocks: list[int] = Field(default_factory=lambda: [1, 1, 1])
    group_norm_groups_drawings: int = Field(default=8, gt=0)
    group_norm_groups_hatchings: int = Field(default=8, gt=0)
    kernel_size: int = Field(default=3, gt=0)
    downsample_stride: int = Field(default=2, gt=0)

    transformers: list[TransformerSettings] = Field(default_factory=list)
    hatch_transformers: list[TransformerSettings] = Field(default_factory=list)
    cross_attention: CrossAttentionConfig = Field(default_factory=CrossAttentionConfig)

    def __setattr__(self, name: str, value: object) -> None:
        if name == "cross_attention" and not isinstance(value, CrossAttentionConfig):
            # Existing Python callers can assign a list of levels after loading a config.
            if isinstance(value, (list, tuple)):
                value = {"levels": value, "hatch_scales": self.cross_attention.hatch_scales}
            value = CrossAttentionConfig.model_validate(value)
        super().__setattr__(name, value)

    def with_overrides(self, overrides: dict) -> "ModelSettings":
        overrides = _normalize_cross_attention(overrides)
        attention = overrides.get("cross_attention")
        if isinstance(attention, dict):
            # Scales and levels can still be overridden independently through HatchFinder kwargs.
            overrides = {
                **overrides, "cross_attention": {**self.cross_attention.model_dump(), **attention},
            }
        return type(self).model_validate({**self.model_dump(), **overrides})

    def drawing_match_dim(self, level: int) -> int:
        if level in self.lightweight_matching_levels and all(a.level != level for a in self.cross_attention.levels):
            return self.match_feature_dims[level]
        return self.match_dims[level]

    @model_validator(mode="before")
    @classmethod
    def normalize_legacy_settings(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        data = _normalize_cross_attention(data)
        # Older configs omit gate initialization values
        if "match_gate_initial_values" not in data:
            match_dims = data.get("match_dims")
            if isinstance(match_dims, (list, tuple)) and match_dims:
                return {
                    **data,
                    "match_gate_initial_values": [0.01] * (len(match_dims) - 1) + [1.0],
                }
        return data

    @model_validator(mode="after")
    def validate_architecture(self) -> "ModelSettings":
        levels = len(self.match_dims)
        if levels == 0:
            raise ValueError("model must contain at least one matching level")
        fields = {
            "drawing_channels": self.drawing_channels,
            "hatch_channels": self.hatch_channels,
            "hatch_pool_sizes": self.hatch_pool_sizes,
            "match_feature_dims": self.match_feature_dims,
            "match_gate_initial_values": self.match_gate_initial_values,
            "drawing_residual_blocks": self.drawing_residual_blocks,
            "hatch_residual_blocks": self.hatch_residual_blocks,
        }
        for name, values in fields.items():
            if len(values) != levels:
                raise ValueError(f"{name} must contain {levels} levels")
        if any(value <= 0 for value in self.drawing_channels + self.hatch_channels):
            raise ValueError("encoder channel counts must be positive")
        if any(value <= 0 for value in self.hatch_pool_sizes):
            raise ValueError("hatch_pool_sizes values must be positive")
        if any(value < 0 for value in self.match_dims + self.match_feature_dims):
            raise ValueError("matching dimensions must be non-negative")
        if any(value <= 0 for value in self.matcher_channels):
            raise ValueError("matcher_channels values must be positive")
        if any(value < 0 for value in self.drawing_residual_blocks + self.hatch_residual_blocks):
            raise ValueError("residual block counts must be non-negative")
        if self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        if any(m > 0 and f == 0 for m, f in zip(self.match_dims, self.match_feature_dims)):
            raise ValueError("enabled matching levels must have positive match_feature_dims")
        if self.match_dims[-1] == 0:
            raise ValueError("the deepest matching level must be enabled")
        if len(set(self.lightweight_matching_levels)) != len(self.lightweight_matching_levels):
            raise ValueError("duplicate lightweight_matching_levels")
        for level in self.lightweight_matching_levels:
            if not 0 <= level < levels or not self.match_dims[level]:
                raise ValueError("lightweight_matching_levels requires enabled matching levels")
        if any(c % self.group_norm_groups_drawings for c in self.drawing_channels):
            raise ValueError("drawing channels must be divisible by their GroupNorm groups")
        if any(c % self.group_norm_groups_hatchings for c in self.hatch_channels):
            raise ValueError("hatch channels must be divisible by their GroupNorm groups")
        for name, transformers, encoder_channels in (
            ("transformer", self.transformers, self.drawing_channels),
            ("hatch transformer", self.hatch_transformers, self.hatch_channels),
        ):
            transformer_levels = set()
            for transformer in transformers:
                level = transformer.level
                if level >= levels:
                    raise ValueError(f"{name} level must be smaller than {levels}")
                if level in transformer_levels:
                    raise ValueError(f"duplicate {name} level: {level}")
                transformer_levels.add(level)
                channels = encoder_channels[level]
                if channels % transformer.num_heads:
                    raise ValueError(f"{name} channels must be divisible by num_heads")
                if channels % 4:
                    raise ValueError(f"{name} channels must be divisible by 4")
                if channels * transformer.mlp_ratio < 1:
                    raise ValueError(f"{name} feedforward dimension must be at least 1")
        cross_attention_levels = set()
        for attention in self.cross_attention.levels:
            level = attention.level
            if level >= levels:
                raise ValueError("cross_attention level must be smaller than the number of levels")
            if level in cross_attention_levels:
                raise ValueError(f"duplicate cross_attention level: {level}")
            cross_attention_levels.add(level)
            if self.match_dims[level] == 0:
                raise ValueError("cross_attention requires an enabled matching level")
            if self.match_dims[level] % attention.num_heads:
                raise ValueError("cross_attention match_dim must be divisible by num_heads")
        return self

class TrainingSettings(StrictModel):
    load_new_model_config: bool = False
    pixel_correlation_lr_multiplier: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    learning_rate: float = Field(default=0.00003, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    loss: Literal["bce_dice", "bce_tversky"] = "bce_dice"
    tversky_fp_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    tversky_fn_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    epochs: int = Field(default=150, gt=0)
    validation_interval: float = Field(default=1.0, gt=0, le=1, strict=True)
    freeze_epochs: dict[str, Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]] = Field(
        default_factory=dict
    )
    batch_size: int = Field(default=1, gt=0)
    gradient_accumulation_steps: int = Field(default=16, gt=0)
    max_consecutive_skipped_updates: int = Field(default=0, ge=0, strict=True)
    patience: int = Field(default=8, gt=0)
    num_workers: int = Field(default=4, ge=0)
    metric: Literal["val_loss"] = "val_loss"
    warmup_epochs: int = Field(default=0, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    seed: int = 42
    bf16: bool = True
    eta_min: float = Field(default=1e-6, ge=0.0)
    load_model_path: Path | None = None
    checkpoint_path: Path | None = None

    @model_validator(mode="before")
    @classmethod
    def discard_legacy_decay_parameters(cls, data: object) -> object:
        # Accept old configs, but no longer expose or use name-based filtering.
        if isinstance(data, dict) and "decay_parameters" in data:
            return {key: value for key, value in data.items() if key != "decay_parameters"}
        return data

    @model_validator(mode="after")
    def validate_training(self) -> "TrainingSettings":
        if self.load_new_model_config and self.load_model_path and self.checkpoint_path:
            raise ValueError("Specify only one of load_model_path and checkpoint_path")
        if abs(self.tversky_fp_weight + self.tversky_fn_weight - 1.0) > 1e-6:
            raise ValueError("tversky_fp_weight and tversky_fn_weight must sum to 1")
        if self.warmup_epochs >= self.epochs:
            raise ValueError("warmup_epochs must be smaller than epochs")
        if self.eta_min > self.learning_rate:
            raise ValueError("eta_min must not exceed learning_rate")
        if self.eta_min > self.learning_rate * self.pixel_correlation_lr_multiplier:
            raise ValueError("eta_min must not exceed the correlation branch initial learning rate")
        return self


class SearchMaskGenerationSettings(StrictModel):
    enabled: bool = False
    negative_fraction: float = Field(default=0.20, ge=0, le=1)
    outside_window_share_of_negatives: float = Field(default=0.50, ge=0, le=1)
    min_margin_fraction: float = Field(default=0, ge=0, lt=0.5)
    area_fraction_min: float = Field(default=0.15, gt=0, le=1)
    area_fraction_max: float = Field(default=0.65, gt=0, le=1)
    aspect_ratio_min: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    aspect_ratio_max: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    min_positive_pixels: int = Field(default=32, ge=1)
    full_tile_probability: float = Field(default=0, ge=0, le=1)

    @model_validator(mode="after")
    def validate_ranges(self) -> "SearchMaskGenerationSettings":
        if self.area_fraction_min > self.area_fraction_max:
            raise ValueError("area_fraction_min must not exceed area_fraction_max")
        if self.aspect_ratio_min > self.aspect_ratio_max:
            raise ValueError("aspect_ratio_min must not exceed aspect_ratio_max")
        return self


class DataSettings(StrictModel):
    dataset: Path | None = None
    imgsz: ImageSide | tuple[ImageSide, ImageSide] | None = None
    rect: bool = True
    load_dataset_examples: int = Field(default=16, gt=0)
    search_mask_generation: SearchMaskGenerationSettings = Field(default_factory=SearchMaskGenerationSettings)

    @model_validator(mode="before")
    @classmethod
    def discard_legacy_drawing_pad_multiple(cls, data: object) -> object:
        if isinstance(data, dict) and "drawing_pad_multiple" in data:
            return {key: value for key, value in data.items() if key != "drawing_pad_multiple"}
        return data


class OutputSettings(StrictModel):
    directory: Path | None = None
    unique_run_directory: bool = True
    log_file_name: str = Field(default="log.txt", min_length=1)


class RuntimeSettings(StrictModel):
    device: Literal["auto", "cpu", "cuda"] = "auto"
    enable_cudnn_sdp: bool | None = Field(default=None, strict=True)

    def apply_cudnn_sdp(self, device: torch.device) -> None:
        if self.enable_cudnn_sdp is None or device.type != "cuda":
            return
        setter = getattr(torch.backends.cuda, "enable_cudnn_sdp", None)
        if setter is None:
            raise RuntimeError(
                "runtime.enable_cudnn_sdp requires torch.backends.cuda.enable_cudnn_sdp "
                f"(unavailable in PyTorch {torch.__version__})"
            )
        if torch.backends.cuda.cudnn_sdp_enabled() != self.enable_cudnn_sdp:
            setter(self.enable_cudnn_sdp)

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested in config, but it is not available")
        return torch.device(self.device)


class Config(StrictModel):
    model: ModelSettings = Field(default_factory=ModelSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    data: DataSettings = Field(default_factory=DataSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)
    augmentation: AugmentationSettings = Field(default_factory=AugmentationSettings)
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)

    @model_validator(mode="before")
    @classmethod
    def inherit_model_settings(cls, data, info: ValidationInfo):
        if not isinstance(data, dict):
            return data
        training = data.get("training", {})
        if isinstance(training, TrainingSettings):
            training = training.model_dump()
        if not isinstance(training, dict) or not training.get("load_new_model_config"):
            return data
        if training.get("load_model_path") and training.get("checkpoint_path"):
            raise ValueError("Specify only one of load_model_path and checkpoint_path")
        model = data.get("model", {})
        if isinstance(model, ModelSettings):
            model = model.model_dump(exclude_unset=True)
        if not isinstance(model, dict):
            return data  # Let the normal field validator describe malformed model data.
        # Saved configurations are complete and must remain usable without the source file.
        if info.context and info.context.get("saved_checkpoint"):
            return data
        model = _normalize_cross_attention(model)
        attention = model.get("cross_attention")
        attention_complete = isinstance(attention, CrossAttentionConfig) or (
            isinstance(attention, dict) and CrossAttentionConfig.model_fields.keys() <= attention.keys()
        )
        if ModelSettings.model_fields.keys() <= model.keys() and attention_complete:
            return data
        source = training.get("load_model_path") or training.get("checkpoint_path")
        if source:
            saved = model_config_from_pt_data(torch.load(source, map_location="cpu", weights_only=True))
            if saved is None:
                raise ValueError("Architecture transfer requires a .pt file with model configuration")
            return {**data, "model": merge_model_settings(saved, model)}
        return data


def merge_model_settings(saved: ModelSettings, overrides: dict) -> dict:
    """Merge mappings recursively; lists are complete replacements."""
    def merge(base, patch):
        result = dict(base)
        for key, value in patch.items():
            result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
        return result
    return merge(saved.model_dump(), _normalize_cross_attention(overrides))


def config_from_pt_data(data: object) -> Config | None:
    if not isinstance(data, dict) or "config" not in data:
        return None

    format_version = data.get("format_version", 1)
    if format_version != PT_FORMAT_VERSION:
        raise ValueError(f"Unsupported .pt format version: {format_version}")

    return Config.model_validate(data["config"], context={"saved_checkpoint": True})


def model_config_from_pt_data(data: object) -> ModelSettings | None:
    if not isinstance(data, dict):
        return None
    if "model_config" in data:
        format_version = data.get("format_version", 1)
        if format_version != PT_FORMAT_VERSION:
            raise ValueError(f"Unsupported .pt format version: {format_version}")
        return ModelSettings.model_validate(data["model_config"])

    config = config_from_pt_data(data)
    return config.model if config is not None else None


def load_config(path: Path) -> Config:
    path = path.resolve()
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Config must contain a YAML mapping: {path}")
    if isinstance(data.get("training"), dict):
        for name in ("load_model_path", "checkpoint_path"):
            if data["training"].get(name) is not None:
                data["training"][name] = _resolve_path(Path(data["training"][name]), path.parent)
    config = Config.model_validate(data)
    if config.data.dataset is not None:
        config.data.dataset = _resolve_path(config.data.dataset, path.parent)
    if config.output.directory is not None:
        config.output.directory = _resolve_path(config.output.directory, path.parent)
    if config.training.load_model_path is not None:
        config.training.load_model_path = _resolve_path(config.training.load_model_path, path.parent)
    if config.training.checkpoint_path is not None:
        config.training.checkpoint_path = _resolve_path(config.training.checkpoint_path, path.parent)
    return config


def save_config(config: Config, path: Path) -> None:
    path.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def _resolve_path(path: Path, base: Path) -> Path:
    return path if path.is_absolute() else (base / path).resolve()
