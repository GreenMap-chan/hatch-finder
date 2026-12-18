from pathlib import Path
from typing import Annotated, Literal

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_serializer, model_validator


PT_FORMAT_VERSION = 1
ResizeInterpolation = Literal["nearest", "bilinear", "bicubic", "lanczos", "random"]
ImageSide = Annotated[int, Field(strict=True, gt=0)]
MatcherChannel = Annotated[int, Field(strict=True, gt=0)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


def odd_kernel(size: int) -> bool:
    return size % 2 == 1


def divisible_width(width: int, divisor: int) -> bool:
    return divisor > 0 and width % divisor == 0


def transformer_width(width: int, heads: int) -> bool:
    return divisible_width(width, heads) and width % 4 == 0


def supports_window_attention(num_blocks: int, window_size: int | None) -> bool:
    return window_size is None or num_blocks >= 2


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

class TransformerBlockSettings(StrictModel):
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
    def validate_windows(self) -> "TransformerBlockSettings":
        if self.global_downsample is not None and self.window_size is None:
            raise ValueError("global_downsample requires window_size")
        if not supports_window_attention(self.num_blocks, self.window_size):
            raise ValueError("window_size requires at least one local and one global block")
        return self

class TransformerSettings(TransformerBlockSettings):
    """Indexed entry in the original transformer list."""
    level: int = Field(ge=0)


class CrossAttentionBlockSettings(StrictModel):
    """Attention parameters for one matching level."""
    num_heads: int = Field(default=8, gt=0)
    downsample: int = Field(default=1, ge=1)
    token_budget: int = Field(default=36, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, le=1.0)
    initial_gate: float = Field(default=0.01, allow_inf_nan=False)


class CrossAttentionSettings(CrossAttentionBlockSettings):
    level: int = Field(ge=0)


class CrossAttentionScales(StrictModel):
    """Legend scales shared by the enabled matching levels."""
    hatch_scales: list[Annotated[float, Field(gt=0, allow_inf_nan=False)]] = Field(
        default_factory=lambda: [1.0], min_length=1
    )
    @model_validator(mode="after")
    def validate_scales(self):
        if len(set(self.hatch_scales)) != len(self.hatch_scales):
            raise ValueError("cross_attention.hatch_scales must be distinct")
        return self


class CrossAttentionConfig(CrossAttentionScales):
    """Global options and indexed entries used by the original config format."""
    levels: list[CrossAttentionSettings] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_enabled(self):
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
    """The correction head can run with or without the two template similarity maps."""

    enabled: bool = False
    compute_maps: bool = Field(default=True, strict=True)
    hidden_channels: int = Field(default=16, gt=0)
    downsample: int = Field(default=4, gt=0)

    @property
    def uses_maps(self) -> bool:
        return self.enabled and self.compute_maps


class _SharedModelSettings(StrictModel):
    pixel_correlation: PixelCorrelationSettings = Field(default_factory=PixelCorrelationSettings)
    matcher_channels: list[Annotated[int, Field(gt=0)]] = Field(default_factory=lambda: [256, 64])
    group_norm_groups_drawings: int = Field(default=8, gt=0)
    group_norm_groups_hatchings: int = Field(default=8, gt=0)
    kernel_size: int = Field(default=3, gt=0)
    downsample_stride: int = Field(default=2, gt=0)


class LegacyModelSettings(_SharedModelSettings):
    """Reader for parallel arrays in previously saved YAML, studies and checkpoints."""
    drawing_channels: list[int] = Field(default_factory=lambda: [32, 64, 128])
    hatch_channels: list[int] = Field(default_factory=lambda: [32, 64, 128])
    hatch_pool_sizes: list[int] = Field(default_factory=lambda: [2, 4, 6])
    lightweight_matching_levels: list[int] = Field(default_factory=list)
    match_dims: list[int] = Field(default_factory=lambda: [64, 128, 256])
    match_feature_dims: list[int] = Field(default_factory=lambda: [8, 16, 32])
    match_hidden_channels: list[list[MatcherChannel] | None] | None = None
    match_gate_initial_values: list[float] = Field(
        default_factory=lambda: [0.01, 0.01, 1.0]
    )
    drawing_residual_blocks: list[int] = Field(default_factory=lambda: [1, 1, 1])
    hatch_residual_blocks: list[int] = Field(default_factory=lambda: [1, 1, 1])

    transformers: list[TransformerSettings] = Field(default_factory=list)
    hatch_transformers: list[TransformerSettings] = Field(default_factory=list)
    cross_attention: CrossAttentionConfig = Field(default_factory=CrossAttentionConfig)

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

    def to_levels(self) -> dict:
        depth = len(self.match_dims)
        stages = [{"drawing": {}, "hatch": {}, "matching": {}} for _ in range(depth)]
        for field, (branch, name) in LEVEL_FIELDS.items():
            values = getattr(self, field)
            if values is None:
                continue
            if len(values) != depth:
                raise ValueError(f"{field} must contain {depth} levels")
            for stage, value in zip(stages, values):
                stage[branch][name] = value
        for index in self.lightweight_matching_levels:
            if not 0 <= index < depth or stages[index]["matching"].get("lightweight"):
                raise ValueError("invalid or duplicate lightweight_matching_levels")
            stages[index]["matching"]["lightweight"] = True
        for branch, name, entries, description in (
            ("drawing", "transformer", self.transformers, "transformer"),
            ("hatch", "transformer", self.hatch_transformers, "hatch transformer"),
            ("matching", "cross_attention", self.cross_attention.levels, "cross_attention"),
        ):
            for block in entries:
                if block.level >= depth:
                    raise ValueError(f"{description} level must be smaller than {depth}")
                target = stages[block.level][branch]
                if name in target:
                    raise ValueError(f"duplicate {description} level: {block.level}")
                target[name] = block.model_dump(exclude={"level"}, exclude_unset=True)
        shared = self.model_dump(include=set(_SharedModelSettings.model_fields), exclude_unset=True)
        return {**shared, "levels": stages, "cross_attention": {"hatch_scales": self.cross_attention.hatch_scales}}


LEVEL_FIELDS = {
    "drawing_channels": ("drawing", "channels"),
    "hatch_channels": ("hatch", "channels"),
    "hatch_pool_sizes": ("hatch", "pool_size"),
    "drawing_residual_blocks": ("drawing", "residual_blocks"),
    "hatch_residual_blocks": ("hatch", "residual_blocks"),
    "match_dims": ("matching", "dim"),
    "match_feature_dims": ("matching", "feature_dim"),
    "match_hidden_channels": ("matching", "hidden_channels"),
    "match_gate_initial_values": ("matching", "initial_gate"),
}
LEGACY_LEVEL_KEYS = set(LEVEL_FIELDS) | {"lightweight_matching_levels", "transformers", "hatch_transformers"}


def uses_legacy_levels(data: dict) -> bool:
    attention = data.get("cross_attention")
    return bool(LEGACY_LEVEL_KEYS.intersection(data) or "hatch_scales" in data
                or isinstance(attention, (list, tuple, CrossAttentionConfig))
                or isinstance(attention, dict) and "levels" in attention)


class EncoderLevelSettings(StrictModel):
    model_config = ConfigDict(validate_assignment=True)
    channels: int = Field(gt=0)
    residual_blocks: int = Field(default=1, ge=0)
    transformer: TransformerBlockSettings | None = None


class HatchLevelSettings(EncoderLevelSettings):
    pool_size: int = Field(gt=0)


class MatchingLevelSettings(StrictModel):
    model_config = ConfigDict(validate_assignment=True)
    enabled: bool = Field(default=True, strict=True)
    dim: int = Field(ge=0)
    feature_dim: int = Field(ge=0)
    hidden_channels: list[MatcherChannel] | None = None
    initial_gate: float = Field(default=0.01, allow_inf_nan=False)
    lightweight: bool = False
    cross_attention: CrossAttentionBlockSettings | None = None

    @model_validator(mode="wrap")
    @classmethod
    def validate_switch(cls, data, handler):
        # A disabled block may have no widths yet. Keep those fields unset
        # so a partial architecture override can inherit its trained widths.
        missing = set()
        if isinstance(data, dict) and data.get("enabled") is False:
            missing = {"dim", "feature_dim"} - data.keys()
            data = {**dict.fromkeys(missing, 0), **data}
        block = handler(data)
        block.model_fields_set.difference_update(missing)
        if block.enabled and "enabled" in block.model_fields_set and (not block.dim or not block.feature_dim):
            raise ValueError("matching.enabled: true requires positive dim and feature_dim")
        return block

    @model_serializer(mode="wrap")
    def serialize_switch(self, handler):
        data = handler(self)
        # Preserve the representation of existing configs and saved search domains.
        if "enabled" not in self.model_fields_set:
            data.pop("enabled", None)
        if "hidden_channels" not in self.model_fields_set:
            data.pop("hidden_channels", None)
        if not self.enabled:
            for name in ("dim", "feature_dim"):
                if name not in self.model_fields_set:
                    data.pop(name, None)
        return data

    def __setattr__(self, name, value):
        if name in {"enabled", "dim", "feature_dim"}:
            # Pydantic runs model-level checks after mutating an instance on assignment.
            # Validate the proposed fields first so a rejected toggle leaves the block intact.
            type(self).model_validate({**self.model_dump(exclude_unset=True), name: value})
        super().__setattr__(name, value)


_LEGACY_DISABLED_MATCHING = MatchingLevelSettings(dim=0, feature_dim=0)


class ModelLevelSettings(StrictModel):
    model_config = ConfigDict(validate_assignment=True)
    drawing: EncoderLevelSettings
    hatch: HatchLevelSettings
    matching: MatchingLevelSettings | None = None

    @property
    def enabled_matching(self) -> MatchingLevelSettings | None:
        # Older configs can retain widths and gate settings on a zero-width matcher.
        match = self.matching
        return match if match is not None and match.enabled and match.dim > 0 else None


def _indexed_blocks(levels, branch, name):
    """Provide the original indexed Python view onto the same mutable block settings."""
    entries = []
    for index, stage in enumerate(levels):
        owner = stage.enabled_matching if branch == "matching" else getattr(stage, branch)
        block = getattr(owner, name, None)
        if block is not None:
            # Location is derived from the list and is not a serialized block field.
            object.__setattr__(block, "level", index)
            entries.append(block)
    return entries


class SharedCrossAttention(CrossAttentionScales):
    @property
    def levels(self):
        return _indexed_blocks(getattr(self, "_stages", ()), "matching", "cross_attention")


def _default_levels():
    return [ModelLevelSettings(
        drawing={"channels": channels}, hatch={"channels": channels, "pool_size": pool},
        matching={"dim": dim, "feature_dim": dim // 8, "initial_gate": gate},
    ) for channels, pool, dim, gate in ((32, 2, 64, .01), (64, 4, 128, .01), (128, 6, 256, 1.0))]


class ModelSettings(_SharedModelSettings):
    levels: list[ModelLevelSettings] = Field(default_factory=_default_levels, min_length=1)
    cross_attention: SharedCrossAttention = Field(default_factory=SharedCrossAttention)

    @model_validator(mode="wrap")
    @classmethod
    def read_layout(cls, data, handler):
        if isinstance(data, dict) and uses_legacy_levels(data):
            if "levels" in data:
                raise ValueError("specify either model.levels or the legacy per-level settings")
            old = LegacyModelSettings.model_validate(data)
            result = handler(old.to_levels())
            # A caller can enable architecture transfer later via Train kwargs.
            # Remember which columns were supplied so defaults never overwrite trained levels.
            fields = old.model_fields_set & LEGACY_LEVEL_KEYS
            attention = old.cross_attention.model_fields_set if "cross_attention" in old.model_fields_set else set()
            object.__setattr__(result, "_legacy_selection", (fields, attention))
            order = {}
            for branch, blocks in (("drawing", old.transformers), ("hatch", old.hatch_transformers),
                                   ("matching", old.cross_attention.levels)):
                indices = [block.level for block in blocks]
                if indices != sorted(indices):
                    order[branch] = indices
            if order:
                # Legacy tuning axes address positions in these lists, including unsorted lists.
                object.__setattr__(result, "_legacy_block_order", order)
            return result
        return handler(data)

    @model_validator(mode="after")
    def validate_architecture(self):
        if not odd_kernel(self.kernel_size):
            raise ValueError("kernel_size must be odd")
        for index, stage in enumerate(self.levels):
            for name, encoder, groups in (
                ("drawing", stage.drawing, self.group_norm_groups_drawings),
                ("hatch", stage.hatch, self.group_norm_groups_hatchings),
            ):
                if not divisible_width(encoder.channels, groups):
                    raise ValueError(f"level {index}: {name} channels must be divisible by their GroupNorm groups")
                block = encoder.transformer
                if block is not None:
                    if not transformer_width(encoder.channels, block.num_heads):
                        raise ValueError(f"level {index}: {name} transformer channels must be divisible by 4 and num_heads")
                    if encoder.channels * block.mlp_ratio < 1:
                        raise ValueError(f"level {index}: transformer feedforward dimension must be at least 1")
            match = stage.matching
            if match is None or not match.enabled:
                continue
            if match.dim and not match.feature_dim:
                raise ValueError(f"level {index}: enabled matching levels must have positive feature_dim")
            if not match.dim and (match.lightweight or match.cross_attention is not None):
                raise ValueError(f"level {index}: lightweight and cross_attention require an enabled matching level")
            if match.cross_attention is not None and not divisible_width(match.dim, match.cross_attention.num_heads):
                raise ValueError(f"level {index}: cross_attention match_dim must be divisible by num_heads")
        if self.levels[-1].enabled_matching is None:
            raise ValueError("the deepest matching level must be enabled")
        if self.cross_attention.hatch_scales != [1.0] and not any(
            s.matching is not None and s.matching.cross_attention is not None for s in self.levels
        ):
            raise ValueError("cross_attention.hatch_scales other than [1.0] require a level with cross_attention")
        object.__setattr__(self.cross_attention, "_stages", self.levels)
        return self

    def __getattr__(self, name):
        if name in LEVEL_FIELDS:
            branch, field = LEVEL_FIELDS[name]
            blocks = [getattr(stage, branch) for stage in self.levels]
            if branch == "matching":
                blocks = [block if block is not None and block.enabled else _LEGACY_DISABLED_MATCHING for block in blocks]
            return [getattr(block, field) for block in blocks]
        if name == "lightweight_matching_levels":
            return [i for i, stage in enumerate(self.levels) if (match := stage.enabled_matching) and match.lightweight]
        if name in ("transformers", "hatch_transformers"):
            return _indexed_blocks(self.levels, "drawing" if name == "transformers" else "hatch", "transformer")
        return super().__getattr__(name)

    def __setattr__(self, name, value):
        if name in LEGACY_LEVEL_KEYS or (name == "cross_attention" and isinstance(value, (list, tuple, CrossAttentionConfig))):
            # A legacy assignment replaces that column. Validate before changing any level.
            old = self.as_legacy_dict()
            if name == "cross_attention" and isinstance(value, (list, tuple)):
                value = {**old[name], "levels": value}
            old[name] = value
            updated = type(self).model_validate(old)
            object.__setattr__(self, "_legacy_block_order", getattr(updated, "_legacy_block_order", {}))
            if name in ("transformers", "hatch_transformers", "cross_attention"):
                branch = {"transformers": "drawing", "hatch_transformers": "hatch", "cross_attention": "matching"}[name]
                field = "cross_attention" if branch == "matching" else "transformer"
            else:
                branch, field = LEVEL_FIELDS.get(name, ("matching", "lightweight"))
            for stage, replacement in zip(self.levels, updated.levels):
                current = getattr(stage, branch)
                new = getattr(replacement, branch)
                if current is not None:
                    setattr(current, field, getattr(new, field))
                elif new != _LEGACY_DISABLED_MATCHING:
                    stage.matching = new
            if name == "cross_attention":
                self.cross_attention.hatch_scales = updated.cross_attention.hatch_scales
            selection = getattr(self, "_legacy_selection", None)
            if selection is not None or "levels" not in self.model_fields_set:
                fields, attention = selection or (set(), set())
                if name == "cross_attention":
                    attention.update(("hatch_scales", "levels"))
                else:
                    fields.add(name)
                object.__setattr__(self, "_legacy_selection", (fields, attention))
            self.__pydantic_fields_set__.add("levels")
            return
        if name == "cross_attention" and isinstance(value, dict):
            if "levels" in value:
                self.cross_attention = CrossAttentionConfig.model_validate(value)
                return
            value = SharedCrossAttention.model_validate(value)
        if name == "levels":
            value = self.with_overrides({"levels": value}).levels
            self.__dict__.pop("_legacy_selection", None)
            self.__dict__.pop("_legacy_block_order", None)
        super().__setattr__(name, value)
        if name in {"levels", "cross_attention"}:
            object.__setattr__(self.cross_attention, "_stages", self.levels)

    def as_legacy_dict(self) -> dict:
        data = self.model_dump(exclude={"levels", "cross_attention"})
        for field in LEVEL_FIELDS:
            data[field] = getattr(self, field)
        if all(widths is None for widths in data["match_hidden_channels"]):
            del data["match_hidden_channels"]
        data["lightweight_matching_levels"] = self.lightweight_matching_levels

        def indexed(branch, name):
            blocks = {block.level: block for block in _indexed_blocks(self.levels, branch, name)}
            old_order = getattr(self, "_legacy_block_order", {}).get(branch, ())
            indices = dict.fromkeys((*old_order, *blocks))
            return [{**blocks[i].model_dump(), "level": i} for i in indices if i in blocks]

        data["transformers"] = indexed("drawing", "transformer")
        data["hatch_transformers"] = indexed("hatch", "transformer")
        attention = indexed("matching", "cross_attention")
        data["cross_attention"] = {"hatch_scales": self.cross_attention.hatch_scales if attention else [1.0],
                                   "levels": attention}
        return data

    def transfer_overrides(self) -> dict:
        selection = getattr(self, "_legacy_selection", None)
        if selection is None:
            return self.model_dump(exclude_unset=True)
        fields, attention = selection
        old = self.as_legacy_dict()
        overrides = self.model_dump(include=set(_SharedModelSettings.model_fields), exclude_unset=True)
        overrides.update({field: old.get(field) for field in fields})
        if attention:
            overrides["cross_attention"] = {key: old["cross_attention"][key] for key in attention}
        return overrides

    def with_overrides(self, overrides: dict) -> "ModelSettings":
        return type(self).model_validate(merge_model_settings(self, overrides))

    def matcher_hidden_channels(self, index: int) -> list[int]:
        match = self.levels[index].matching
        if match is not None and match.hidden_channels is not None:
            return match.hidden_channels
        return self.matcher_channels

    def drawing_match_dim(self, index: int) -> int:
        matching = self.levels[index].enabled_matching
        if matching is None:
            return 0
        return matching.feature_dim if matching.lightweight and matching.cross_attention is None else matching.dim

    def architecture_dict(self, *, exclude=None) -> dict:
        """Effective configuration for comparing weights, including legacy disabled stages."""
        data = self.model_dump(exclude=exclude)
        data.pop("matcher_channels", None)
        for index, (stage, settings) in enumerate(zip(self.levels, data["levels"])):
            if stage.enabled_matching is None:
                settings["matching"] = None
            elif isinstance(settings.get("matching"), dict):
                settings["matching"].pop("enabled", None)
                if stage.matching.lightweight:
                    settings["matching"].pop("hidden_channels", None)
                else:
                    settings["matching"]["hidden_channels"] = self.matcher_hidden_channels(index)
        if "hatch_scales" in data.get("cross_attention", {}) and not self.cross_attention.levels:
            data["cross_attention"]["hatch_scales"] = [1.0]
        return data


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
            model = model.transfer_overrides()
        if not isinstance(model, dict):
            return data  # Let the normal field validator describe malformed model data.
        # Saved configurations are complete and must remain usable without the source file.
        if info.context and info.context.get("saved_checkpoint"):
            return data
        # A partial level in an override may inherit individual nested fields.
        if ModelSettings.model_fields.keys() <= model.keys() and isinstance(model["levels"], list):
            try:
                complete = ModelSettings.model_validate(model).model_dump()
            except ValueError:
                complete = None
            if complete == model:
                return data
        if uses_legacy_levels(model):
            model = _normalize_cross_attention(model)
            attention = model.get("cross_attention")
            if (LegacyModelSettings.model_fields.keys() - {"match_hidden_channels"}) <= model.keys() and (
                isinstance(attention, CrossAttentionConfig)
                or isinstance(attention, dict) and CrossAttentionConfig.model_fields.keys() <= attention.keys()
            ):
                return {**data, "model": model}
        source = training.get("load_model_path") or training.get("checkpoint_path")
        if source:
            saved = model_config_from_pt_data(torch.load(source, map_location="cpu", weights_only=True))
            if saved is None:
                raise ValueError("Architecture transfer requires a .pt file with model configuration")
            return {**data, "model": merge_model_settings(saved, model)}
        return data


def merge_model_settings(saved: ModelSettings, overrides: dict) -> dict:
    """A supplied level list sets depth. Existing positions inherit unspecified fields."""
    def merge(base, patch):
        result = dict(base)
        for key, value in patch.items():
            result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
        return result
    if uses_legacy_levels(overrides):
        if "levels" in overrides:
            raise ValueError("specify either model.levels or the legacy per-level settings")
        old = saved.as_legacy_dict()
        if ("match_hidden_channels" in old and "match_hidden_channels" not in overrides
                and isinstance(overrides.get("match_dims"), (list, tuple))):
            depth = len(overrides["match_dims"])
            widths = old["match_hidden_channels"]
            old["match_hidden_channels"] = widths[:depth] + [None] * max(0, depth - len(widths))
        return merge(old, _normalize_cross_attention(overrides))
    base = saved.model_dump()
    result = merge(base, overrides)
    if isinstance(overrides.get("levels"), (list, tuple)):
        result["levels"] = [
            merge(base["levels"][i], item) if i < len(base["levels"]) and isinstance(item, dict) else item
            for i, item in enumerate(overrides["levels"])
        ]
    return result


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
