import json
import math
import re
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
from types import UnionType
from typing import Annotated, Literal, Union, get_args, get_origin

import yaml
import torch
from pydantic import Field, JsonValue, TypeAdapter, ValidationError, model_validator

from ..config import (
    Config, ImageAugmentationOverrides, LegacyModelSettings, MatcherChannel, MatchingLevelSettings, ModelLevelSettings,
    LEGACY_LEVEL_KEYS, StrictModel, load_config,
)
from ..hatch_finder import HatchFinder
from ..train import Train, UNSET
from .conditions import (
    ATTENTION, DEPTH, HAS_ATTENTION, HAS_SHARED_MATCHER, INHERITED_SWITCHES, LEVEL_LISTS, SHARED_MATCHER_CHANNELS, STAGES,
    TRANSFORMERS, augmentation_key, conditions, effective_value, is_branch, is_matcher_widths, is_matching_switch,
)
from .constraints import ArchitectureConstraints


def value_key(value) -> str:
    """Canonical JSON for comparing trial parameters and study signatures."""
    def normalize(item):
        if isinstance(item, float) and item.is_integer():
            return int(item)
        if isinstance(item, (list, tuple)):
            return [normalize(v) for v in item]
        if isinstance(item, dict):
            # Old studies and whole pixel_correlation choices implicitly computed both maps.
            if "enabled" in item and item.get("compute_maps") is True:
                item = {k: v for k, v in item.items() if k != "compute_maps"}
            return {k: normalize(v) for k, v in item.items()}
        return item
    return json.dumps(normalize(value), sort_keys=True, allow_nan=False, separators=(",", ":"))


def _field_errors(path: str, error: ValidationError) -> str:
    issues = []
    for issue in error.errors():
        suffix = "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in issue["loc"])
        issues.append(f"{path}{suffix}: {issue['msg']}")
    return "\n".join(issues)


def _omit_default_match_gates(value, serialized):
    # A complete level or matcher choice can set its own gate. Preserve omission
    # so the tuner can fill it after selecting the depth of this trial.
    entries = zip(value, serialized) if isinstance(value, list) else [(value, serialized)]
    for block, data in entries:
        if isinstance(block, ModelLevelSettings):
            block, data = block.matching, data["matching"]
        if isinstance(block, MatchingLevelSettings) and "initial_gate" not in block.model_fields_set:
            data.pop("initial_gate", None)


class NumericRange(StrictModel):
    min: float = Field(allow_inf_nan=False)
    max: float = Field(allow_inf_nan=False)
    scale: Literal["linear", "log"] = "linear"
    step: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_range(self):
        if self.min > self.max:
            raise ValueError("range.min must not exceed range.max")
        if self.scale == "log" and (self.min <= 0 or self.step is not None):
            raise ValueError("log ranges require min > 0 and no additive step; use values for a log grid")
        if self.step is not None and not (self.min.is_integer() and self.step.is_integer()):
            if self.step < max(math.ulp(self.min), math.ulp(self.max)):
                raise ValueError("range.step is too small to distinguish adjacent floating-point values")
        return self

    @property
    def size(self) -> int | None:
        if self.min == self.max:
            return 1
        if self.step is None:
            return None
        span = Fraction(str(self.max)) - Fraction(str(self.min))
        return span // Fraction(str(self.step)) + 1


class Parameter(StrictModel):
    paths: list[str] = Field(min_length=1)
    values: list[JsonValue] | None = Field(default=None, min_length=1)
    range: NumericRange | None = None

    @model_validator(mode="after")
    def check_domain(self):
        if (self.values is None) == (self.range is None):
            raise ValueError("provide either values or range for each parameter")
        if self.values and len({value_key(v) for v in self.values}) != len(self.values):
            raise ValueError(f"duplicate values for {self.paths}")
        return self

    @property
    def size(self) -> int | None:
        return len(self.values) if self.values is not None else self.range.size

    def at(self, index: int):
        if self.values is not None:
            return self.values[index]
        r = self.range
        if r.step is None and r.min == r.max:
            return r.min
        value = Fraction(str(r.min)) + index * Fraction(str(r.step))
        return int(value) if value.denominator == 1 else float(value)

    def first_value(self):
        return self.at(0) if self.size is not None else self.range.min

    def index(self, value) -> int | None:
        if self.values is not None:
            needle = value_key(value)
            return next((i for i, v in enumerate(self.values) if value_key(v) == needle), None)
        if type(value) not in (int, float) or self.size is None:
            return None
        r = self.range
        if r.step is None:
            return 0 if value == r.min else None
        offset = (Fraction(str(value)) - Fraction(str(r.min))) / Fraction(str(r.step))
        index = round(offset)
        if 0 <= index < self.size and self.at(index) == value:
            return index
        return None

    def encode(self, value):
        if self.size is not None:
            return self.index(value)
        if type(value) in (int, float) and self.range.min <= value <= self.range.max:
            return value
        return None

    def check_field(self, adapter: TypeAdapter, path: str, *, role_gates: bool = False):
        domain = self.range
        if domain is not None and domain.step is None:
            # Nullable fields and fields such as imgsz can offer several input
            # types. Only the scalar numeric alternatives matter for a range.
            schema = adapter.json_schema()
            types = {option.get("type") for option in schema.get("anyOf", [schema])}
            if "integer" in types and "number" not in types:
                if domain.scale == "log":
                    raise ValueError(f"{path}: use explicit values for logarithmically spaced integers")
                if not (domain.min.is_integer() and domain.max.is_integer()):
                    raise ValueError(f"{path}: an integer range without step requires integer min and max")
                self.range = domain.model_copy(update={"step": 1.0})
        if self.values is not None:
            samples = self.values
        elif self.size is not None:
            samples = [self.at(i) for i in {0, min(1, self.size - 1), self.size - 1}]
        else:
            # A continuous domain must also accept values *between* integer endpoints.
            samples = [self.range.min, math.nextafter(self.range.min, self.range.max), self.range.max]
        normalized = []
        for sample in samples:
            try:
                value = adapter.validate_python(sample)
            except ValidationError as error:
                raise ValueError(f"invalid search value {sample!r} for {_field_errors(path, error)}") from error
            if self.values is None and type(value) not in (int, float):
                raise ValueError(f"{path} requires explicit values rather than a numeric range")
            serialized = adapter.dump_python(value, mode="json")
            if role_gates:
                _omit_default_match_gates(value, serialized)
            normalized.append(serialized)
        if self.values is not None:
            if len({value_key(v) for v in normalized}) != len(normalized):
                raise ValueError(f"{path}: duplicate values after training config validation")
            self.values = normalized


class TpeOptions(StrictModel):
    startup_trials: int = Field(default=6, ge=1)


class EvolutionOptions(StrictModel):
    population_size: int = Field(default=6, ge=2)
    mutation_probability: float = Field(default=0.3, ge=0, le=1)
    crossover_alpha: float = Field(default=0.2, ge=0, allow_inf_nan=False)
    mutation_sigma_start: float = Field(default=0.2, gt=0, allow_inf_nan=False)
    mutation_sigma_end: float = Field(default=0.1, gt=0, allow_inf_nan=False)
    mutation_decay_trials: int = Field(default=300, ge=1)
    random_mutation_probability: float = Field(default=0.2, ge=0, le=1)

    @model_validator(mode="after")
    def check_decay(self):
        if self.mutation_sigma_end > self.mutation_sigma_start:
            raise ValueError("mutation_sigma_end must not exceed mutation_sigma_start")
        return self

    def sigma(self, completed: int) -> float:
        """Decay after the initial population, independently of the trial budget."""
        elapsed = max(0, completed - self.population_size)
        if elapsed >= self.mutation_decay_trials:
            return self.mutation_sigma_end
        return self.mutation_sigma_start + (self.mutation_sigma_end - self.mutation_sigma_start) * (
            elapsed / self.mutation_decay_trials
        )


class CoordinateOptions(StrictModel):
    min_delta: float = Field(default=0, ge=0, allow_inf_nan=False)


class MatchingInitialGates(StrictModel):
    intermediate: float = Field(allow_inf_nan=False)
    deepest: float = Field(allow_inf_nan=False)


class TuneSettings(StrictModel):
    base_config: Path
    output_dir: Path
    algorithm: Literal["coordinate", "random", "evolution", "tpe"]
    devices: list[Annotated[int, Field(strict=True, ge=0)] | Literal["cpu"]] = Field(min_length=1)
    max_trials: int | None = Field(gt=0, strict=True)
    max_attempts: int | None = Field(default=None, gt=0, strict=True)
    max_model_parameters: int | None = Field(default=None, gt=0, strict=True)
    matching_initial_gates: MatchingInitialGates | None = None
    seed: int = 42
    resume: bool = True
    parameters: list[Parameter] = Field(min_length=1)
    coordinate: CoordinateOptions = Field(default_factory=CoordinateOptions)
    evolution: EvolutionOptions = Field(default_factory=EvolutionOptions)
    tpe: TpeOptions = Field(default_factory=TpeOptions)

    @property
    def attempt_limit(self) -> int | None:
        if self.max_attempts is not None or self.max_trials is None:
            return self.max_attempts
        return self.max_trials + (self.max_trials + 3) // 4

    @model_validator(mode="after")
    def check_study(self):
        if len(set(self.devices)) != len(self.devices) or ("cpu" in self.devices and len(self.devices) > 1):
            raise ValueError("devices must be distinct GPU indices or [cpu]")
        return self


def load_settings(path: Path) -> tuple[TuneSettings, bytes]:
    original = path.read_bytes()
    document = yaml.safe_load(original)
    if not isinstance(document, dict) or set(document) != {"tune"}:
        raise ValueError("expected a YAML mapping with a tune section")
    settings = TuneSettings.model_validate(document["tune"])
    settings.base_config = (path.parent / settings.base_config).resolve()
    settings.output_dir = (path.parent / settings.output_dir).resolve()
    return settings, original


def _parts(path: str) -> tuple:
    if not re.fullmatch(r"[a-zA-Z_]\w*(?:\.[a-zA-Z_0-9]\w*|\[\d+\])*", path):
        raise ValueError(f"invalid parameter path: {path}")
    if path.startswith("training.freeze_epochs."):
        return ("training", "freeze_epochs", path.removeprefix("training.freeze_epochs."))
    return tuple(int(index) if index else name for name, index in
                 re.findall(r"([a-zA-Z_0-9]\w*)|\[(\d+)\]", path))


def _freeze_duration(rules, name):
    while name:
        if name in rules:
            return rules[name]
        name = name.rpartition(".")[0]
    return 0.0


def _field_adapter(config: Config, parts: tuple, legacy_model=None, max_levels=0):
    node, annotation = config, Config
    for i, part in enumerate(parts):
        if node is None and parts[:i] in (("augmentation", "drawing"), ("augmentation", "hatch")):
            node = ImageAugmentationOverrides()
        if i == 1 and parts[0] == "model" and legacy_model is not None:
            node = legacy_model
        if node is None and parts[:2] == STAGES:
            # Optional blocks and new levels have a schema even when absent from the baseline.
            inner = get_args(annotation) if get_origin(annotation) in (Union, UnionType) else (annotation,)
            model = next((t for t in inner if isinstance(t, type) and issubclass(t, StrictModel)), None)
            if model is not None:
                node = model.model_construct()
        try:
            if len(parts) == 6 and i == 5 and is_matcher_widths(parts) and isinstance(part, int):
                # The selected list, including an inherited one, determines which indices exist per trial.
                return TypeAdapter(MatcherChannel)
            if isinstance(node, StrictModel):
                annotation = type(node).model_fields[part].rebuild_annotation()
                node = getattr(node, part, None)
                continue
            if get_origin(annotation) is Annotated:
                annotation = get_args(annotation)[0]
            if get_origin(annotation) in (Union, UnionType):
                annotation = next(t for t in get_args(annotation) if get_origin(t) is type(node))
            if isinstance(node, dict):
                annotation = get_args(annotation)[1]
                node = _freeze_duration(node, part)  # training.freeze_epochs is the config's dynamic map.
            elif isinstance(node, (tuple, list)) and isinstance(part, int):
                annotation = get_args(annotation)[0]
                if part >= len(node) and (parts[:i] in LEVEL_LISTS or parts[:i] == STAGES and part < max_levels):
                    # The baseline can disable this list. Its item schema still
                    # validates child domains before any trial enables the branch.
                    node = annotation.model_construct()
                else:
                    node = node[part]
            else:
                raise KeyError(part)
        except (TypeError, KeyError, IndexError, StopIteration):
            raise ValueError(f"unknown parameter path: {parts}") from None
    return TypeAdapter(annotation)


def _read(node, parts):
    for part in parts:
        if isinstance(node, dict):
            node = node.get(part)
        elif isinstance(node, list) and isinstance(part, int) and part < len(node):
            node = node[part]
        else:
            return None
    return node


def _matcher_for_switch(index, base, axes, alternatives):
    """Resolve the settings to use if an enabled trial starts from an empty matching block."""
    fallback = dict(base or {})
    for field in ("dim", "feature_dim"):
        axis = axes.get(("matching", field))
        if axis is not None:
            width = axis.first_value()
            if width == 0:
                width = max(axis.values) if axis.values is not None else axis.at(axis.size - 1)
            if width > 0:
                if not fallback.get(field):
                    fallback[field] = width
                continue
        elif fallback.get(field):
            continue
        elif alternatives and all(match and match.get(field) for match in alternatives):
            fallback[field] = alternatives[0][field]
            continue
        raise ValueError(f"model.levels[{index}].matching.{field} needs a positive value to enable matching")
    # A complete section choice may itself supply the widths.
    example = next((match for match in alternatives if match), {})
    return MatchingLevelSettings.model_validate({**example, **fallback, "enabled": True}).model_dump(mode="json")


def _new_level_defaults(index: int, axes: dict, can_be_deepest: bool) -> tuple[dict, dict]:
    """Build the stage from its own domains. The schema supplies optional defaults."""
    defaults = {path: axis.first_value() for path, axis in axes.items()}
    stage = {"drawing": {}, "hatch": {}}
    switch = axes.get(("matching", "enabled"))
    can_enable = switch is not None and True in switch.values
    prefix = f"model.levels[{index}]"
    if switch is not None and can_be_deepest and not can_enable:
        raise ValueError(f"{prefix}.matching.enabled must allow true at the deepest level")
    if can_enable:
        defaults[("matching", "enabled")] = True
    if can_be_deepest or can_enable:
        stage["matching"] = {}
        # A depth-only proposal (e.g. a coordinate step) needs a usable
        # matcher. Explicitly sampled alternatives still override these values.
        def match_rank(match):
            if match is None:
                return 0
            usable = (can_enable or match.get("enabled", True)) and all(
                match.get(field, 0) > 0 or ("matching", field) in axes for field in ("dim", "feature_dim")
            )
            return 2 if usable else 1

        if () in axes:
            defaults[()] = max(axes[()].values, key=lambda stage: match_rank(stage["matching"]))
        if ("matching",) in axes:
            defaults[("matching",)] = max(axes[("matching",)].values, key=match_rank)
        for field in ("dim", "feature_dim"):
            path = ("matching", field)
            if defaults.get(path) == 0:
                axis = axes[path]
                defaults[path] = max(axis.values) if axis.values is not None else axis.at(axis.size - 1)

    for path, value in sorted(defaults.items(), key=lambda entry: len(entry[0])):
        if not path:
            stage = deepcopy(value)
        elif len(path) == 1:
            stage[path[0]] = deepcopy(value)
        elif len(path) == 2:
            # Optional blocks carry their own defaults. Their children are
            # applied by project() only when their parent is enabled.
            if path[0] == "matching" and can_enable and stage.get("matching") is None:
                stage["matching"] = {}
            section = stage.setdefault(path[0], {})
            if section is not None:
                section[path[1]] = deepcopy(value)

    if can_be_deepest and (stage["matching"] is None or not stage["matching"].get("enabled", True)):
        raise ValueError(f"{prefix}.matching must be available at the deepest level")
    try:
        level = ModelLevelSettings.model_validate(stage)
    except ValidationError as error:
        raise ValueError(f"Invalid new level in tune.parameters: {_field_errors(prefix, error)}") from error
    if can_be_deepest:
        for field in ("dim", "feature_dim"):
            if getattr(level.matching, field) == 0:
                raise ValueError(f"{prefix}.matching.{field} needs a positive value at the deepest level")
    return level.model_dump(mode="json"), defaults


class SearchSpace:
    def __init__(self, settings: TuneSettings):
        base = load_config(settings.base_config)
        source = base.training.load_model_path or base.training.checkpoint_path
        if source is not None and not source.is_file():
            raise ValueError(f"starting weights do not exist: {source}")
        if base.training.checkpoint_path and not base.training.load_new_model_config:
            raise ValueError("new trials require fresh optimizers; use load_model_path or load_new_model_config")
        self.matching_initial_gates = settings.matching_initial_gates
        if self.matching_initial_gates is not None and source and not base.training.load_new_model_config:
            raise ValueError("set training.load_new_model_config: true to change matcher initialization from weights")
        if base.data.dataset is None:
            raise ValueError("the base config must specify data.dataset")
        for split in ("train", "valid"):
            manifest = base.data.dataset / split / "manifest.jsonl"
            if not manifest.is_file():
                raise ValueError(f"missing dataset manifest: {manifest}")
        # In ordinary fine-tuning the saved architecture supplies defaults (including dropout).
        base, _ = Train._prepare_config(base, UNSET, UNSET, UNSET, {})
        self.base = base.model_dump(mode="json")
        # An unset backend switch preserves both the snapshot and signature of older studies.
        self.base["runtime"] = base.runtime.model_dump(mode="json", exclude_none=True)
        self.parameters = settings.parameters
        all_parts = {_parts(p) for parameter in self.parameters for p in parameter.paths}
        self.legacy = any(p[:3] == ATTENTION + ("levels",) or
                          (len(p) > 1 and p[0] == "model" and p[1] in LEGACY_LEVEL_KEYS) for p in all_parts)
        # A complete cross_attention section was also a supported legacy search axis.
        self.legacy |= any("model.cross_attention" in p.paths and any(
            isinstance(v, dict) and "levels" in v for v in p.values or []
        ) for p in self.parameters)
        if self.legacy and any(p[:2] in (STAGES, DEPTH) for p in all_parts):
            raise ValueError("use one model level layout within a search space")
        self.legacy_base = base.model.as_legacy_dict()
        legacy_model = None
        if self.legacy:
            self.base["model"] = self.legacy_base
            legacy_model = LegacyModelSettings.model_validate(self.legacy_base)
        self.base_depth = len(base.model.levels)
        self.max_depth = self.base_depth
        depth = next((p for p in self.parameters if "model.num_levels" in p.paths), None)
        if depth is not None:
            if STAGES in all_parts:
                raise ValueError("choose either model.num_levels or complete model.levels alternatives")
            depth.check_field(TypeAdapter(Annotated[int, Field(strict=True, ge=1)]), "model.num_levels")
            last = max(depth.values) if depth.values is not None else depth.at(depth.size - 1)
            self.max_depth = max(self.base_depth, last)
        elif STAGES in all_parts:
            self.max_depth = max([self.max_depth] + [
                len(v) for p in self.parameters if "model.levels" in p.paths for v in p.values or [] if isinstance(v, list)
            ])
        self.parts = {}
        stage_axes = {}
        sections = {"training", "model", "augmentation", "data", "runtime"}
        fixed = {"training.checkpoint_path", "training.load_model_path", "training.load_new_model_config",
                 "training.seed", "augmentation.seed", "data.dataset", "runtime.device"}
        for param in self.parameters:
            for path in param.paths:
                parts = _parts(path)
                if len(parts) < 2 or parts[0] not in sections or path in fixed:
                    raise ValueError(f"{path} cannot vary within a study")
                for other in self.parts.values():
                    parent, child = sorted((parts, other), key=len)
                    if child[:len(parent)] == parent and (child == parent or not is_branch(parent)):
                        raise ValueError(f"duplicate or overlapping search path: {path}")
                if (parts[0] == "model" and source and not base.training.load_new_model_config
                        and path != "model.pixel_correlation.compute_maps"):
                    if not re.fullmatch(r"model\.(?:(?:hatch_transformers|transformers)\[\d+\]|levels\[\d+\]\.(?:drawing|hatch)\.transformer)\.dropout", path):
                        raise ValueError(f"set training.load_new_model_config: true to tune {path} from weights")
                self.parts[path] = parts
                if parts != DEPTH:
                    adapter = _field_adapter(base, parts, legacy_model, self.max_depth)
                    param.check_field(adapter, path, role_gates=self.matching_initial_gates is not None)
                if parts[:2] == STAGES and len(parts) > 2:
                    stage_axes.setdefault(parts[2], {})[parts[3:]] = param
            if settings.algorithm == "coordinate" and param.size is None:
                raise ValueError(f"coordinate search requires values or an explicit step for {', '.join(param.paths)}")
        self._level_defaults = list(self.base["model"].get("levels", ()))
        self._new_axis_defaults = {}
        if depth is not None:
            for index in range(self.base_depth, self.max_depth):
                stage, choices = _new_level_defaults(
                    index, stage_axes.get(index, {}), can_be_deepest=depth.encode(index + 1) is not None,
                )
                self._level_defaults.append(stage)
                self._new_axis_defaults.update({(*STAGES, index, *path): value for path, value in choices.items()})
        self.names = {parts: path for path, parts in self.parts.items()}
        self.tunes_shared_channels = any(parts[:2] == SHARED_MATCHER_CHANNELS for parts in self.names)
        stage_choices = next((p.values for p in self.parameters if "model.levels" in p.paths), None)
        self._enabled_matchers = {}
        for i, axes in stage_axes.items():
            switch = axes.get(("matching", "enabled"))
            if switch is None:
                continue
            layouts = stage_choices or [self._level_defaults]
            can_end = (depth.encode(i + 1) is not None if depth is not None
                       else any(len(stages) == i + 1 for stages in layouts))
            if True not in switch.values:
                if can_end:
                    raise ValueError(f"model.levels[{i}].matching.enabled must allow true at the deepest level")
                continue
            stages = axes[()].values if () in axes else [stages[i] for stages in layouts if i < len(stages)]
            matches = axes[("matching",)].values if ("matching",) in axes else [s.get("matching") for s in stages]
            self._enabled_matchers[i] = _matcher_for_switch(i, _read(self._level_defaults, (i, "matching")), axes, matches)
        self.guards = {path: tuple(conditions(parts, legacy=self.legacy)) for path, parts in self.parts.items()}
        self.tunes_augmentation = any(parts[0] == "augmentation" for parts in self.parts.values())
        self.sampling_order, self.model_first_order, self.model_prefix_length = self._sampling_orders()
        self.has_section_choices = any(is_branch(parts) for parts in self.parts.values())
        self.baseline = self.project({})
        self._parameter_counts: dict[str, int] = {}
        self.constraints = ArchitectureConstraints(self)
        self.constraints.check_ranges()

    def _sampling_orders(self):
        # A controller can itself be set by a whole-section categorical choice.
        owner = {self.parts[path]: i for i, param in enumerate(self.parameters) for path in param.paths}
        dependencies = []
        for i, param in enumerate(self.parameters):
            controls = [key for path in param.paths for guard in self.guards[path] for key in guard.controls]
            if HAS_ATTENTION in controls:
                controls.extend((*STAGES, i, "matching", field) for i in range(self.max_depth)
                                for field in ("cross_attention", "dim", "enabled"))
                controls.append(DEPTH)
            if HAS_SHARED_MATCHER in controls:
                controls.extend((*STAGES, level, "matching", field) for level in range(self.max_depth)
                                for field in ("enabled", "dim", "lightweight", "hidden_channels"))
                controls.append(DEPTH)
            if DEPTH in controls:
                controls.append(STAGES)
            if any(len(self.parts[path]) == 6 and is_matcher_widths(self.parts[path]) for path in param.paths):
                controls.extend(path for path in owner if path[:2] == SHARED_MATCHER_CHANNELS)
            controls.extend(self.parts[path][:-1] for path in param.paths)
            needs = {owner[ancestor] for control in controls for ancestor in owner if control[:len(ancestor)] == ancestor}
            dependencies.append(needs - {i})
        order = []
        while len(order) < len(dependencies):
            ready = next((i for i, needs in enumerate(dependencies) if i not in order and needs.issubset(order)), None)
            if ready is None:
                raise ValueError("linked search paths have circular branch dependencies; use separate parameters")
            order.append(ready)
        # Once the model choices and their controllers are fixed, an oversized
        # branch can be skipped for every learning rate and augmentation.
        model_axes = {i for i in order if any(self.parts[p][0] == "model" for p in self.parameters[i].paths)}
        for i in reversed(order):
            if i in model_axes:
                model_axes.update(dependencies[i])
        first = sorted(order, key=lambda i: i not in model_axes)
        self.controllers = {}
        for i in order:
            parents = {self.parameters[j].paths[0] for j in dependencies[i]}
            self.controllers[self.parameters[i].paths[0]] = parents.union(*(self.controllers[p] for p in parents))
        return [self.parameters[i] for i in order], [self.parameters[i] for i in first], len(model_axes)

    def model_key(self, point):
        return self.key(point, model_only=True)

    def parameter_count(self, config: Config) -> int:
        key = config.model.model_dump_json()
        if key not in self._parameter_counts:
            with torch.device("meta"):
                self._parameter_counts[key] = HatchFinder(config).get_model_size()
        return self._parameter_counts[key]

    def _matching_on(self, index, match):
        fallback = self._enabled_matchers[index]
        if match is None:
            return fallback
        if match.get("dim") and match.get("feature_dim"):
            return match
        return {**match, **{k: fallback[k] for k in ("dim", "feature_dim") if not match.get(k)}}

    def _trial_gate(self, index, depth, point):
        parts = (("model", "match_gate_initial_values", index) if self.legacy
                 else (*STAGES, index, "matching", "initial_gate"))
        for n in range(len(parts), 1, -1):
            path = self.names.get(parts[:n])
            if path in point:
                override = _read(point[path], parts[n:])
                if override is not None:
                    return override
                break
        gates = self.matching_initial_gates
        return gates.deepest if index == depth - 1 else gates.intermediate

    def _value(self, parts, point):
        if self.matching_initial_gates is not None:
            if parts[:2] == STAGES and parts[3:] == ("matching", "initial_gate"):
                return self._trial_gate(parts[2], self._value(DEPTH, point), point)
            if parts[:2] == ("model", "match_gate_initial_values"):
                depth = len(self._stored_value(("model", "match_dims"), point))
                if len(parts) == 2:
                    return [self._trial_gate(i, depth, point) for i in range(depth)]
                return self._trial_gate(parts[2], depth, point)
        if parts == HAS_SHARED_MATCHER:
            for i in range(self._value(DEPTH, point)):
                match = (*STAGES, i, "matching")
                if (self._value((*match, "enabled"), point) and self._value((*match, "dim"), point)
                        and not self._value((*match, "lightweight"), point)
                        and self._stored_value((*match, "hidden_channels"), point) is None):
                    return True
            return False
        if is_matcher_widths(parts):
            name = self.names.get(parts)
            if len(parts) == 6 and name in point:
                return point[name]
            widths = self._stored_value(parts[:5], point)
            if widths is None:
                shared = self._stored_value(SHARED_MATCHER_CHANNELS, point)
                widths = [point.get(self.names.get((*SHARED_MATCHER_CHANNELS, i)), value)
                          for i, value in enumerate(shared)]
            return _read(widths, parts[5:])
        return self._stored_value(parts, point)

    def _stored_value(self, parts, point):
        if is_matching_switch(parts):
            name = self.names.get(parts)
            if name is not None and parts[2] + 1 == self._value(DEPTH, point):
                return True
            if name in point:
                return point[name]
            match = self._value(parts[:-1], point)
            if match is None:
                return False
            # Legacy dim=0 can itself be tuned back on when no flag is requested.
            return match.get("enabled", bool(match.get("dim")) if name else True)
        for n in range(len(parts), 0, -1):
            if (n == 4 and len(parts) > 4 and parts[:2] == STAGES and parts[3] == "matching"
                    and parts[2] in self._enabled_matchers and self._value((*parts[:4], "enabled"), point)):
                match = self._matching_on(parts[2], self._value(parts[:4], point))
                return _read(match, parts[4:])
            name = self.names.get(parts[:n])
            if name in point:
                return _read(point[name], parts[n:])
        if parts == DEPTH:
            return len(self._value(STAGES, point))
        if parts == HAS_ATTENTION:
            return any(self._value((*STAGES, i, "matching", "enabled"), point)
                       and self._value((*STAGES, i, "matching", "dim"), point)
                       and self._value((*STAGES, i, "matching", "cross_attention"), point) is not None
                       for i in range(self._value(DEPTH, point)))
        if parts[:2] == STAGES and len(parts) > 2:
            return _read(self._level_defaults, parts[2:])
        if parts[:2] == ("training", "freeze_epochs") and len(parts) == 3:
            return _freeze_duration(self.base["training"]["freeze_epochs"], parts[2])
        return _read(self.base, parts)

    def active_paths(self, parameter, point):
        def read(control):
            return self._value(control, point)

        return [path for path in parameter.paths if all(g.active(read) for g in self.guards[path])]

    def project(self, point, *, in_domain=False):
        """Return the active trial settings, filling children of a newly enabled branch."""
        context = dict(point)
        result = {}
        for parameter in self.sampling_order:
            active = self.active_paths(parameter, context)
            for path in active:
                if path in context:
                    value = context[path]
                else:
                    peer = next((p for p in active if p in point), None)
                    parts = self.parts[path]
                    if peer is not None:
                        value = point[peer]
                    elif parts in self._new_axis_defaults:
                        value = self._new_axis_defaults[parts]
                    elif (len(parts) == 5 and is_matcher_widths(parts)
                          and (self.tunes_shared_channels or None in parameter.values)):
                        # Explicit inheritance may itself be a choice, or activate shared width axes.
                        value = self._stored_value(parts, context)
                    else:
                        value = self._value(parts, context)
                    if in_domain and parameter.encode(value) is None:
                        value = parameter.first_value()
                context[path] = value
                result[path] = value
        return result

    def encode_axis(self, parameter, active, point):
        if any(self.parts[path] in INHERITED_SWITCHES for path in active):
            # A linked peer may distinguish None and True even if an image-specific
            # augmentation switch inherits True. Match the candidate at each path.
            for i, candidate in enumerate(parameter.values):
                if all(value_key(effective_value(self.parts[path], point[path])) ==
                       value_key(effective_value(self.parts[path], candidate)) for path in active):
                    return i
            return None
        value = point[active[0]]
        if any(value_key(point[path]) != value_key(value) for path in active[1:]):
            return None
        return parameter.encode(value)

    def key(self, point, *, model_only=False):
        active = self.project(point)
        resolve_augmentation = self.tunes_augmentation and not model_only
        signature = {path: effective_value(self.parts[path], value) for path, value in active.items()
                     if self.parts[path][0] != "augmentation" and (not model_only or self.parts[path][0] == "model")}
        sections = [path for path in signature if is_branch(self.parts[path])]
        resolve_shared = self.tunes_shared_channels and not self.legacy
        if not sections and not resolve_shared and not resolve_augmentation:
            return value_key(signature)
        # Two section alternatives may differ only inside a disabled branch or in
        # a field overwritten by a separate axis. Compare their effective settings.
        data = self._config_data(active)
        if resolve_augmentation:
            signature["augmentation"] = augmentation_key(data["augmentation"])
            if not sections and not resolve_shared:
                return value_key(signature)
        dense_widths = {}
        for i, stage in enumerate(data["model"].get("levels", ())):
            match = stage.get("matching")
            if match is not None and not match.pop("enabled", True):
                stage["matching"] = None
            elif match is not None and not match.get("lightweight"):
                if match.get("hidden_channels") is None:
                    match["hidden_channels"] = data["model"]["matcher_channels"]
                dense_widths[i] = match["hidden_channels"]

        def controller(path):
            if path in (DEPTH, HAS_ATTENTION, HAS_SHARED_MATCHER):
                return self._value(path, active)
            if is_matching_switch(path):
                match = _read(data, path[:-1])
                return match is not None and match.get("enabled", True)
            return _read(data, path)

        def effective(parts, value):
            if isinstance(value, dict):
                return {k: effective((*parts, k), v) for k, v in value.items()
                        if all(g.active(controller) for g in conditions((*parts, k), legacy=self.legacy))}
            if isinstance(value, list):
                return [effective((*parts, i), v) for i, v in enumerate(value)]
            return effective_value(parts, value)

        # A legacy dim=0 axis and a null block can produce the same trial.
        for path in active:
            parts = self.parts[path]
            if resolve_shared and (parts[:2] == SHARED_MATCHER_CHANNELS or is_matcher_widths(parts)):
                signature.pop(path, None)
            elif len(parts) > 4 and parts[:2] == STAGES and parts[3] == "matching" and _read(data, parts[:4]) is None:
                signature.pop(path, None)
            elif path in sections:
                signature[path] = effective(parts, _read(data, parts))
        if resolve_shared:
            # Inherited and explicit widths can describe exactly the same set of matchers.
            signature["model.matcher_channels"] = dense_widths
        return value_key(signature)

    def _config_data(self, active):
        data = deepcopy(self.base)
        if DEPTH in self.names:
            count = active.get(self.names[DEPTH], self.base_depth)
            levels = data["model"]["levels"]
            del levels[count:]
            levels.extend(deepcopy(self._level_defaults[self.base_depth:count]))
        if self._enabled_matchers:
            last = self._value(DEPTH, active) - 1
            switch = self.names.get((*STAGES, last, "matching", "enabled"))
            if switch is not None and last in self._enabled_matchers:
                active = {**active, switch: True}
        # A child freeze rule may explicitly keep its original duration when its parent changes.
        for path in sorted(active, key=lambda p: (len(self.parts[p]), not is_matching_switch(self.parts[p]), p.count("."))):
            value = active[path]
            parts = self.parts[path]
            if parts == DEPTH:
                continue
            if is_matching_switch(parts):
                stage = data["model"]["levels"][parts[2]]
                match = stage.get("matching")
                if value:
                    if not match or not match.get("dim") or not match.get("feature_dim"):
                        match = stage["matching"] = deepcopy(self._matching_on(parts[2], match))
                    match["enabled"] = True
                elif match is not None:
                    match["enabled"] = False
                continue
            if parts[:2] == ("training", "freeze_epochs") and len(parts) == 3:
                rules = data["training"]["freeze_epochs"]
                if value != _freeze_duration(rules, parts[2]):
                    rules[parts[2]] = value
                continue
            if len(parts) == 6 and is_matcher_widths(parts):
                match = _read(data, parts[:4])
                if match.get("hidden_channels") is None:
                    shared = data["model"]["matcher_channels"]
                    if shared[parts[-1]] == value:
                        continue
                    match["hidden_channels"] = shared.copy()
            if value_key(value) == value_key(_read(data, parts)):
                continue
            node = data
            for part in parts[:-1]:
                if node[part] is None:
                    node[part] = {}
                node = node[part]
            node[parts[-1]] = deepcopy(value)
        attention = data["model"]["cross_attention"]
        if self.legacy:
            if self.matching_initial_gates is not None:
                dims = data["model"]["match_dims"]
                gates = data["model"]["match_gate_initial_values"]
                for i, width in enumerate(dims):
                    if width and i < len(gates):
                        gates[i] = self._trial_gate(i, len(dims), active)
            has_attention = bool(attention.get("levels"))
            blocks = [block for levels in TRANSFORMERS for block in _read(data, levels)]
        else:
            levels = data["model"]["levels"]
            for i, stage in enumerate(levels):
                match = stage.get("matching")
                if match is not None and "enabled" not in match and match.get("dim") == 0:
                    stage["matching"] = None
                elif self.matching_initial_gates is not None and match and match.get("enabled", True):
                    match["initial_gate"] = self._trial_gate(i, len(levels), active)
            # Preserve the configured scales when their only block is temporarily disabled.
            has_attention = any(s.get("matching") is not None and s["matching"].get("cross_attention") is not None
                                for s in levels)
            blocks = [s[branch]["transformer"] for s in levels for branch in ("drawing", "hatch")
                      if s[branch].get("transformer") is not None]
        if not has_attention:
            attention["hatch_scales"] = [1.0]
        for block in blocks:
            if block.get("window_size") is None:
                block["global_downsample"] = None
        training = data["training"]
        if not data["model"]["pixel_correlation"].get("enabled") and (
            training["eta_min"] > training["learning_rate"] * training["pixel_correlation_lr_multiplier"]
        ):
            # With no such optimizer group the trainer uses multiplier 1.
            training["pixel_correlation_lr_multiplier"] = 1.0
        return data

    def config(self, point: dict) -> Config:
        data = self._config_data(self.project(point))
        config = Config.model_validate(data)
        if config.model.pixel_correlation.uses_maps and config.training.batch_size != 1:
            raise ValueError("pixel correlation requires training.batch_size=1")
        return config
