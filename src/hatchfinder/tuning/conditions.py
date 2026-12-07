"""Switches in the training config that bypass a tunable branch."""
from operator import truth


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
HAS_ATTENTION = ("model", "_has_cross_attention")
OPTIONAL_BLOCKS = {("drawing", "transformer"), ("hatch", "transformer"), ("matching", "cross_attention")}


def is_matching_switch(path):
    return path[:2] == STAGES and path[3:] == ("matching", "enabled")


def is_branch(path):
    if path[:2] == STAGES:
        return len(path) <= 4 or (len(path) == 5 and path[3:5] in OPTIONAL_BLOCKS)
    return path in BRANCH_PATHS


def effective_value(path, value):
    # These overrides are active only when global augmentation is on.
    return value is not False if path in INHERITED_SWITCHES else value


def conditions(path, *, legacy=False):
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
    if (len(path) == 4 and path[:2] in TRANSFORMERS
            or len(path) == 6 and path[:2] == STAGES and path[4] == "transformer"):
        if path[-1] == "global_downsample":
            yield path[:-1] + ("window_size",), lambda size: size is not None
        if path[-1] == "min_axis_tokens":
            yield path[:-1] + ("downsample",), lambda stride: stride is not None and stride > 1
