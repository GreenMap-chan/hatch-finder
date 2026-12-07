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


def effective_value(path, value):
    # These overrides are active only when global augmentation is on.
    return value is not False if path in INHERITED_SWITCHES else value


def conditions(path):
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
        yield ATTENTION + ("levels",), truth
    if len(path) == 4 and path[:2] in TRANSFORMERS:
        if path[-1] == "global_downsample":
            yield path[:-1] + ("window_size",), lambda size: size is not None
        if path[-1] == "min_axis_tokens":
            yield path[:-1] + ("downsample",), lambda stride: stride is not None and stride > 1
