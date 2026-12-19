"""Switches in the training config that bypass a tunable branch."""
from collections.abc import Callable
from dataclasses import dataclass
from operator import truth

from ..config import ImageAugmentationOverrides


PIXEL = ("model", "pixel_correlation")
ATTENTION = ("model", "cross_attention")
TRANSFORMERS = (("model", "transformers"), ("model", "hatch_transformers"))
LEVEL_LISTS = (*TRANSFORMERS, ATTENTION + ("levels",))
SWITCHED = (PIXEL, ("data", "search_mask_generation"), ("augmentation",),
            ("augmentation", "drawing"), ("augmentation", "hatch"))
INHERITED_SWITCHES = (("augmentation", "drawing", "enabled"), ("augmentation", "hatch", "enabled"))
# A categorical choice for one of these sections can also have tunable children.
BRANCH_PATHS = (*SWITCHED, *LEVEL_LISTS, ATTENTION)
STAGES = ("model", "levels")
DEPTH = ("model", "num_levels")
SHARED_MATCHER_CHANNELS = ("model", "matcher_channels")
HAS_SHARED_MATCHER = ("model", "_has_shared_matcher")
HAS_ATTENTION = ("model", "_has_cross_attention")
OPTIONAL_BLOCKS = {("drawing", "transformer"), ("hatch", "transformer"), ("matching", "cross_attention")}
_IMAGES = ("drawing", "hatch")
_TRANSFORMS = {
    p: tuple(k for k in ImageAugmentationOverrides.model_fields if k.startswith(p.removesuffix("probability")))
    for p in ImageAugmentationOverrides.model_fields if p.endswith("_probability")
}
_PROBABILITY = {field: p for p, fields in _TRANSFORMS.items() for field in fields}


@dataclass(frozen=True)
class Guard:
    """Read the same controllers when sorting axes and when evaluating a trial."""
    controls: tuple[tuple, ...]
    test: Callable

    def active(self, read):
        return self.test(*(read(key) for key in self.controls))


def _applied(shared, local):
    return (shared if local is None else local) > 0


def _inherited(drawing_enabled, drawing_value, hatch_enabled, hatch_value):
    return (drawing_enabled is not False and drawing_value is None
            or hatch_enabled is not False and hatch_value is None)


def _shared_transform_used(drawing_enabled, drawing_value, hatch_enabled, hatch_value,
                           shared_probability, drawing_probability, hatch_probability):
    return (drawing_enabled is not False and drawing_value is None and _applied(shared_probability, drawing_probability)
            or hatch_enabled is not False and hatch_value is None and _applied(shared_probability, hatch_probability))


def _augmentation_guards(path):
    field = path[-1]
    probability = _PROBABILITY.get(field)
    if probability is None:
        return
    shared = ("augmentation", probability)
    if len(path) == 3:
        # A local probability can turn the transform back on, even if the global one is zero.
        if field != probability:
            yield Guard((shared, (*path[:-1], probability)), _applied)
        return
    # A branch can override just one field and inherit the rest of the transform.
    inputs = tuple(("augmentation", branch, key) for branch in _IMAGES for key in ("enabled", field))
    if field == probability:
        yield Guard(inputs, _inherited)
    else:
        probabilities = (shared, ("augmentation", "drawing", probability), ("augmentation", "hatch", probability))
        yield Guard(inputs + probabilities, _shared_transform_used)


def augmentation_key(config):
    """Compare actual random draws, including their order and which images share them."""
    if not config["enabled"]:
        return None
    draws = {}
    for probability, fields in _TRANSFORMS.items():
        shared, independent = [], []
        for branch in _IMAGES:
            local = config.get(branch) or {}
            if local.get("enabled") is False or not _applied(config[probability], local.get(probability)):
                continue
            overrides = {k: local[k] for k in fields if local.get(k) is not None}
            if overrides:
                independent.append(((branch,), tuple(overrides.get(k, config[k]) for k in fields)))
            else:
                shared.append(branch)
        # TrainingAugmentation samples the shared group first. Equal values on
        # two independent branches still produce two draws.
        if shared:
            independent.insert(0, (tuple(shared), tuple(config[k] for k in fields)))
        if independent:
            draws[probability] = independent
    return (config["seed"], config["max_retries"], draws) if draws else None


def is_matching_switch(path):
    return path[:2] == STAGES and path[3:] == ("matching", "enabled")


def is_matcher_widths(path):
    return path[:2] == STAGES and path[3:5] == ("matching", "hidden_channels")


def is_branch(path):
    if path[:2] == STAGES:
        return len(path) <= 4 or (len(path) == 5 and (path[3:5] in OPTIONAL_BLOCKS or is_matcher_widths(path)))
    return path in BRANCH_PATHS


def effective_value(path, value):
    # These overrides are active only when global augmentation is on.
    return value is not False if path in INHERITED_SWITCHES else value


def conditions(path, *, legacy=False):
    for control, test in _switches(path, legacy):
        yield Guard((control,), test)
    if path[0] == "augmentation":
        yield from _augmentation_guards(path)


def _switches(path, legacy):
    """Yield the controller and its active-value test for this config path."""
    for branch in SWITCHED:
        switch = branch + ("enabled",)
        if path[:len(branch)] == branch and len(path) > len(branch) and path != switch:
            # An unset per-image augmentation switch inherits the global switch.
            if switch in INHERITED_SWITCHES:
                yield switch, lambda value: value is not False
            else:
                yield switch, truth
    if path == ("training", "pixel_correlation_lr_multiplier"):
        yield PIXEL + ("enabled",), truth
    for levels in LEVEL_LISTS:
        if path[:len(levels)] == levels and len(path) > len(levels):
            index = path[len(levels)]
            if isinstance(index, int):
                yield levels, lambda entries, i=index: entries is not None and i < len(entries)
    if path[:3] == ATTENTION + ("hatch_scales",):
        yield (ATTENTION + ("levels",) if legacy else HAS_ATTENTION), truth
    if path[:2] == SHARED_MATCHER_CHANNELS and not legacy:
        yield HAS_SHARED_MATCHER, truth
    if path[:2] == STAGES and len(path) > 2:
        yield DEPTH, lambda count: path[2] < count
        if is_matching_switch(path):
            # The deepest stage always supplies the decoder's matching input.
            yield DEPTH, lambda count: path[2] + 1 < count
        if (len(path) > 4 and path[3] == "matching") or path[3:] == ("hatch", "pool_size"):
            matching = (*path[:3], "matching")
            if not is_matching_switch(path):
                yield matching + ("enabled",), truth
                if path != matching + ("dim",):
                    yield matching + ("dim",), truth
        if len(path) > 5 and path[3:5] in OPTIONAL_BLOCKS:
            yield path[:5], lambda block: block is not None
        if is_matcher_widths(path):
            yield (*path[:4], "lightweight"), lambda lightweight: not lightweight
            if len(path) == 6:
                yield path[:5], lambda widths: widths is not None and path[5] < len(widths)
    if (len(path) == 4 and path[:2] in TRANSFORMERS
            or len(path) == 6 and path[:2] == STAGES and path[4] == "transformer"):
        if path[-1] == "global_downsample":
            yield path[:-1] + ("window_size",), lambda size: size is not None
        if path[-1] == "min_axis_tokens":
            yield path[:-1] + ("downsample",), lambda stride: stride is not None and stride > 1
