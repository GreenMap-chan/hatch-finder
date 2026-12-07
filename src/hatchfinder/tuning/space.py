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
from pydantic import Field, JsonValue, TypeAdapter, model_validator

from ..config import Config, ImageAugmentationOverrides, StrictModel, load_config
from ..hatch_finder import HatchFinder
from ..train import Train, UNSET
from .conditions import BRANCH_PATHS, INHERITED_SWITCHES, LEVEL_LISTS, TRANSFORMERS, conditions, effective_value


def value_key(value) -> str:
    """Canonical JSON also equates integer and float spellings of a number."""
    def normalize(item):
        if isinstance(item, float) and item.is_integer():
            return int(item)
        if isinstance(item, list):
            return [normalize(v) for v in item]
        if isinstance(item, dict):
            return {k: normalize(v) for k, v in item.items()}
        return item
    return json.dumps(normalize(value), sort_keys=True, allow_nan=False, separators=(",", ":"))


class NumericRange(StrictModel):
    min: float = Field(allow_inf_nan=False)
    max: float = Field(allow_inf_nan=False)
    scale: Literal["linear", "log"] = "linear"
    step: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_range(self):
        if self.min >= self.max:
            raise ValueError("range.min must be less than range.max")
        if self.scale == "log" and (self.min <= 0 or self.step is not None):
            raise ValueError("log ranges require min > 0 and no additive step; use values for a log grid")
        if self.step is not None and not (self.min.is_integer() and self.step.is_integer()):
            if self.step < max(math.ulp(self.min), math.ulp(self.max)):
                raise ValueError("range.step is too small to distinguish adjacent floating-point values")
        return self

    @property
    def size(self) -> int | None:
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
        value = Fraction(str(r.min)) + index * Fraction(str(r.step))
        return int(value) if value.denominator == 1 else float(value)

    def index(self, value) -> int | None:
        if self.values is not None:
            needle = value_key(value)
            return next((i for i, v in enumerate(self.values) if value_key(v) == needle), None)
        if type(value) not in (int, float) or self.size is None:
            return None
        r = self.range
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

    def check_field(self, adapter: TypeAdapter, path: str):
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
            except ValueError as error:
                raise ValueError(f"{path}: invalid search value {sample!r}: {error}") from error
            if self.values is None and type(value) not in (int, float):
                raise ValueError(f"{path} requires explicit values rather than a numeric range")
            normalized.append(adapter.dump_python(value, mode="json"))
        if self.values is not None:
            if len({value_key(v) for v in normalized}) != len(normalized):
                raise ValueError(f"{path}: duplicate values after training config validation")
            self.values = normalized


class TpeOptions(StrictModel):
    startup_trials: int = Field(default=6, ge=1)


class EvolutionOptions(StrictModel):
    population_size: int = Field(default=6, ge=2)
    mutation_probability: float = Field(default=0.3, ge=0, le=1)


class CoordinateOptions(StrictModel):
    min_delta: float = Field(default=0, ge=0, allow_inf_nan=False)


class TuneSettings(StrictModel):
    base_config: Path
    output_dir: Path
    algorithm: Literal["coordinate", "random", "evolution", "tpe"]
    devices: list[Annotated[int, Field(strict=True, ge=0)] | Literal["cpu"]] = Field(min_length=1)
    max_trials: int = Field(gt=0, strict=True)
    max_attempts: int | None = Field(default=None, gt=0, strict=True)
    max_model_parameters: int | None = Field(default=None, gt=0, strict=True)
    seed: int = 42
    resume: bool = True
    parameters: list[Parameter] = Field(min_length=1)
    coordinate: CoordinateOptions = Field(default_factory=CoordinateOptions)
    evolution: EvolutionOptions = Field(default_factory=EvolutionOptions)
    tpe: TpeOptions = Field(default_factory=TpeOptions)

    @property
    def attempt_limit(self) -> int:
        if self.max_attempts is not None:
            return self.max_attempts
        return self.max_trials + (self.max_trials + 3) // 4

    @model_validator(mode="after")
    def check_study(self):
        if len(set(self.devices)) != len(self.devices) or ("cpu" in self.devices and len(self.devices) > 1):
            raise ValueError("devices must be distinct GPU indices or [cpu]")
        if self.algorithm == "coordinate" and any(p.size is None for p in self.parameters):
            raise ValueError("coordinate search requires values or a range with step")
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


def _field_adapter(config: Config, parts: tuple):
    node, annotation = config, Config
    for i, part in enumerate(parts):
        if node is None and parts[:i] in (("augmentation", "drawing"), ("augmentation", "hatch")):
            node = ImageAugmentationOverrides()
        try:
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
                if part >= len(node) and parts[:i] in LEVEL_LISTS:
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


class SearchSpace:
    def __init__(self, settings: TuneSettings):
        base = load_config(settings.base_config)
        source = base.training.load_model_path or base.training.checkpoint_path
        if source is not None and not source.is_file():
            raise ValueError(f"starting weights do not exist: {source}")
        if base.training.checkpoint_path and not base.training.load_new_model_config:
            raise ValueError("new trials require fresh optimizers; use load_model_path or load_new_model_config")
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
        self.parts = {}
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
                    if child[:len(parent)] == parent and (child == parent or parent not in BRANCH_PATHS):
                        raise ValueError(f"duplicate or overlapping search path: {path}")
                if parts[0] == "model" and source and not base.training.load_new_model_config:
                    if not re.fullmatch(r"model\.(hatch_transformers|transformers)\[\d+\]\.dropout", path):
                        raise ValueError(f"set training.load_new_model_config: true to tune {path} from weights")
                self.parts[path] = parts
                param.check_field(_field_adapter(base, parts), path)
        self.names = {parts: path for path, parts in self.parts.items()}
        self.guards = {path: tuple(conditions(parts)) for path, parts in self.parts.items()}
        self.sampling_order, self.model_first_order, self.model_prefix_length = self._sampling_orders()
        self.has_section_choices = any(parts in BRANCH_PATHS for parts in self.parts.values())
        self.baseline = self.project({})
        self._parameter_counts: dict[str, int] = {}

    def _sampling_orders(self):
        # A controller can itself be set by a whole-section categorical choice.
        owner = {self.parts[path]: i for i, param in enumerate(self.parameters) for path in param.paths}
        dependencies = []
        for i, param in enumerate(self.parameters):
            controls = [control for path in param.paths for control, _ in self.guards[path]]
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
        return [self.parameters[i] for i in order], [self.parameters[i] for i in first], len(model_axes)

    def model_key(self, point):
        return value_key({p: v for p, v in self.project(point).items() if self.parts[p][0] == "model"})

    def parameter_count(self, config: Config) -> int:
        key = config.model.model_dump_json()
        if key not in self._parameter_counts:
            with torch.device("meta"):
                self._parameter_counts[key] = HatchFinder(config).get_model_size()
        return self._parameter_counts[key]

    def _value(self, parts, point):
        for n in range(len(parts), 0, -1):
            name = self.names.get(parts[:n])
            if name in point:
                return _read(point[name], parts[n:])
        if parts[:2] == ("training", "freeze_epochs") and len(parts) == 3:
            return _freeze_duration(self.base["training"]["freeze_epochs"], parts[2])
        return _read(self.base, parts)

    def active_paths(self, parameter, point):
        return [path for path in parameter.paths if all(
            test(self._value(control, point)) for control, test in self.guards[path]
        )]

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
                    value = point[peer] if peer else self._value(self.parts[path], context)
                    if in_domain and parameter.encode(value) is None:
                        value = parameter.at(0) if parameter.size is not None else parameter.range.min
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

    def key(self, point):
        active = self.project(point)
        signature = {path: effective_value(self.parts[path], value) for path, value in active.items()}
        if not self.has_section_choices:
            return value_key(signature)
        # Two section alternatives may differ only inside a disabled branch or in
        # a field overwritten by a separate axis. Compare their effective settings.
        data = self._config_data(active)

        def effective(parts, value):
            if isinstance(value, dict):
                return {k: effective((*parts, k), v) for k, v in value.items()
                        if all(test(_read(data, control)) for control, test in conditions((*parts, k)))}
            if isinstance(value, list):
                return [effective((*parts, i), v) for i, v in enumerate(value)]
            return effective_value(parts, value)

        for path in active:
            parts = self.parts[path]
            if parts in BRANCH_PATHS:
                signature[path] = effective(parts, _read(data, parts))
        return value_key(signature)

    def _config_data(self, active):
        data = deepcopy(self.base)
        # A child freeze rule may explicitly keep its original duration when its parent changes.
        for path in sorted(active, key=lambda p: (len(self.parts[p]), p.count("."))):
            value = active[path]
            parts = self.parts[path]
            if parts[:2] == ("training", "freeze_epochs") and len(parts) == 3:
                rules = data["training"]["freeze_epochs"]
                if value != _freeze_duration(rules, parts[2]):
                    rules[parts[2]] = value
                continue
            if value_key(value) == value_key(_read(data, parts)):
                continue
            node = data
            for part in parts[:-1]:
                if node[part] is None:
                    node[part] = {}
                node = node[part]
            node[parts[-1]] = deepcopy(value)
        attention = data["model"]["cross_attention"]
        if not attention.get("levels"):
            attention["hatch_scales"] = [1.0]
        for levels in TRANSFORMERS:
            for block in _read(data, levels):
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
        if config.model.pixel_correlation.enabled and config.training.batch_size != 1:
            raise ValueError("pixel correlation requires training.batch_size=1")
        return config
