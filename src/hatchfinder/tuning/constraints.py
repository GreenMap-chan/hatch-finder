"""Filter architecture choices against the same integer constraints as the model."""
import warnings
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass
from math import gcd, isqrt, lcm

from ..config import divisible_width, odd_kernel, supports_window_attention, transformer_width
from .conditions import ATTENTION, DEPTH, STAGES, TRANSFORMERS


@dataclass(frozen=True)
class Rule:
    fields: tuple
    test: Callable
    description: str
    guards: tuple = ()

    def active(self, read):
        return all(check(read(path)) for path, check in self.guards)

    def accepts(self, read):
        if not self.active(read):
            return True
        values = [read(path) for path in self.fields]
        # A missing heads value means that this stage has no attention block.
        return None in values or self.test(*values)


def _format_path(parts):
    return "".join(f"[{part}]" if isinstance(part, int) else "." + part for part in parts).lstrip(".")


def _window_rule(block, exists=()):
    return Rule((block + ("num_blocks",), block + ("window_size",)), supports_window_attention,
                "windowed attention requires at least two blocks", exists)


def _rules(space):
    yield Rule((("model", "kernel_size"),), odd_kernel, "must be odd")
    depth = space.max_depth
    if space.legacy:
        def max_length(path):
            lengths = [len(space._value(path, {}) or ())]
            for param in space.parameters:
                for name in param.paths:
                    parts = space.parts[name]
                    if path[:len(parts)] == parts:
                        for item in param.values or ():
                            for key in path[len(parts):]:
                                item = item.get(key) if isinstance(item, dict) else None
                            if isinstance(item, list):
                                lengths.append(len(item))
                    elif parts[:len(path)] == path and isinstance(parts[len(path)], int):
                        lengths.append(parts[len(path)] + 1)
            return max(lengths)

        depth = max(max_length(("model", column)) for column in ("drawing_channels", "hatch_channels", "match_dims"))
        counts = {path: max_length(path) for path in (*TRANSFORMERS, ATTENTION + ("levels",))}
        for path in TRANSFORMERS:
            for j in range(counts[path]):
                yield _window_rule((*path, j))
    for i in range(depth):
        stage = (*STAGES, i)
        exists = () if space.legacy else ((DEPTH, lambda count, i=i: count > i),)
        for branch, groups in (("drawing", "group_norm_groups_drawings"), ("hatch", "group_norm_groups_hatchings")):
            width = ("model", branch + "_channels", i) if space.legacy else (*stage, branch, "channels")
            yield Rule((width, ("model", groups)), divisible_width, "channels must be divisible by GroupNorm groups", exists)
            if not space.legacy:
                heads = (*stage, branch, "transformer", "num_heads")
                yield Rule((width, heads), transformer_width, "channels must be divisible by 4 and num_heads", exists)
                yield _window_rule(heads[:-1], exists)
        if not space.legacy:
            match = (*stage, "matching")
            deepest = ((DEPTH, lambda count, i=i: count == i + 1),)
            for field in ("enabled", "dim"):
                yield Rule(((*match, field),), bool, "the deepest level must have an enabled, positive-width matcher", deepest)
            yield Rule(((*match, "dim"), (*match, "cross_attention", "num_heads")), divisible_width,
                       "matching dim must be divisible by cross-attention num_heads",
                       (*exists, (match + ("enabled",), bool)))
        else:
            for group, column, test in ((TRANSFORMERS[0], "drawing_channels", transformer_width),
                                        (TRANSFORMERS[1], "hatch_channels", transformer_width),
                                        (ATTENTION + ("levels",), "match_dims", divisible_width)):
                for j in range(counts[group]):
                    entry = (*group, j)
                    guards = ((entry + ("level",), lambda level, i=i: level == i),)
                    yield Rule((("model", column, i), entry + ("num_heads",)), test,
                               "width must be compatible with the attention heads on this level", guards)


def _modular_indices(indices, param, modulus, remainder):
    """Intersect the configured grid with a congruence without expanding a wide range."""
    if not isinstance(indices, range):
        return tuple(i for i in indices if param.at(i) % modulus == remainder)
    if not indices:
        return indices
    start = int(param.at(indices.start))
    stride = int(param.range.step) * indices.step
    common = gcd(stride, modulus)
    delta = remainder - start
    if delta % common:
        return range(0)
    period = modulus // common
    first = (delta // common * pow(stride // common, -1, period)) % period
    return indices[first::period]


def _divisor_indices(indices, param, width):
    if len(indices) <= isqrt(width):
        return tuple(i for i in indices if divisible_width(width, param.at(i)))
    divisors = set()
    for k in range(1, isqrt(width) + 1):
        if width % k == 0:
            divisors.update((k, width // k))
    allowed = (param.index(d) for d in divisors)
    return tuple(sorted(i for i in allowed if i is not None and i in indices))


class ArchitectureConstraints:
    """Resolve the axes involved in a rule before handing a model to a search worker."""

    def __init__(self, space):
        self.space = space
        self.buckets = {}
        self.rules = []
        self.names = set()
        self.related = {}
        scoped_rules = []
        for rule in _rules(space):
            paths = [*rule.fields, *(path for path, _ in rule.guards)]
            if DEPTH in paths:
                paths.append(STAGES)  # Depth can also come from a complete layout choice.
            owners = {p.paths[0] for p in space.parameters for name in p.paths
                      if any(path[:len(space.parts[name])] == space.parts[name] for path in paths)}
            if owners:
                scope = owners.union(*(space.controllers[n] for n in owners))
                self.names.update(scope)
                self.rules.append(rule)
                scoped_rules.append((rule, owners, scope))

        # Narrow operands first: two group counts filter a wide channel range,
        # and a fixed width can filter a very wide range of possible head counts.
        def priority(p):
            if any(space.parts[n] in (DEPTH, STAGES) for n in p.paths):
                return (0, 0)
            if p.paths[0] in self.names:
                return (1, p.size if p.size is not None else float("inf"))
            return (2, 0)

        pending = list(space.sampling_order)
        pending.sort(key=priority)
        self.order = []
        done = set()
        while pending:
            i = next(i for i, p in enumerate(pending) if space.controllers[p.paths[0]] <= done)
            param = pending.pop(i)
            self.order.append(param)
            done.add(param.paths[0])
        position = {p.paths[0]: i for i, p in enumerate(self.order)}
        for rule, owners, scope in scoped_rules:
            last = max(scope, key=position.__getitem__)
            self.buckets.setdefault(last, []).append((rule, scope))
            for name in owners:
                self.related.setdefault(name, []).append((rule, scope))
        self.order = tuple(self.order)
        self.geometry_paths = {name for p in self.order if p.paths[0] in self.names for name in p.paths}
        self.controls_geometry = set().union(*(space.controllers[key] for key in self.names))

    def accepts(self, point):
        return all(rule.accepts(lambda path: self.space._value(path, point)) for rule in self.rules)

    def _indices(self, param, active, read, rules):
        """Fast paths for scalar integer grids once their other operands are known."""
        indices = range(param.size)
        if param.range is None or param.range.step is None or not param.range.step.is_integer():
            return indices, set()
        affected = {self.space.parts[n] for n in active}
        causes = set()
        for rule, scope in rules:
            # A linked choice that also changes a guard or a whole section is
            # evaluated normally after assignment.
            if any(path[:len(a)] == a for a in affected for path, _ in rule.guards) or not rule.active(read):
                continue
            fields = [j for j, field in enumerate(rule.fields) if any(field[:len(a)] == a for a in affected)]
            if len(fields) != 1 or rule.fields[fields[0]] not in affected:
                continue
            if rule.test is odd_kernel:
                indices = _modular_indices(indices, param, 2, 1)
            elif rule.test is supports_window_attention:
                if fields == [1]:
                    if read(rule.fields[0]) == 1:  # Every numeric window size enables windowed attention.
                        indices = ()
                elif read(rule.fields[1]) is not None and indices and param.at(indices[0]) == 1:
                    indices = indices[1:]
            elif rule.test not in (divisible_width, transformer_width):
                continue
            elif fields == [0]:
                divisor = read(rule.fields[1])
                if divisor is None or divisor <= 0:
                    continue
                modulus = lcm(4, divisor) if rule.test is transformer_width else divisor
                indices = _modular_indices(indices, param, modulus, 0)
            else:
                width = read(rule.fields[0])
                if width is None or width <= 0:
                    continue
                if rule.test is transformer_width and width % 4:
                    indices = ()
                else:
                    indices = _divisor_indices(indices, param, width)
            causes.update(scope)
            if not indices:
                self.failed_rule = rule
                break
        return indices, causes

    def _describe(self, rule):
        labels = []
        for field in rule.fields:
            label = _format_path(field)
            for param in self.space.parameters:
                if label in param.paths and param.range is not None:
                    domain = param.range
                    label += f" [{domain.min:g}, {domain.max:g}]"
                    if domain.step is not None:
                        label += f" (step {domain.step:g})"
                    break
            else:
                if not any(field[:len(self.space.parts[n])] == self.space.parts[n] for n in self.geometry_paths):
                    label += f"={self.space._value(field, {})}"
            labels.append(label)
        return f"{', '.join(labels)}: {rule.description}"

    def solve(self, *, preferred=None, required=None, locked=None, exclude=None, rng=None, accept=None,
              nearest=False):
        """Find a witness. On failure jump back only to axes that can change the failed rule."""
        space = self.space
        involved = self.names
        if required is not None:
            key = required.paths[0]
            involved = involved | {key} | space.controllers[key]
        order = [p for p in self.order if p.paths[0] in involved]
        self.failed_rule = None

        def visit(axis, point):
            if axis == len(order):
                result = point if accept is None else accept(point)
                return result, involved if result is None else set()
            p = order[axis]
            key = p.paths[0]
            active = space.active_paths(p, point)
            if p is required and not active:
                return None, space.controllers[key]
            read = lambda path: space._value(path, point)
            if active:
                wanted = next((preferred[n] for n in active if preferred is not None and n in preferred),
                              read(space.parts[active[0]]))
            if not active:
                choices, causes = [None], set()
            elif locked is not None and any(n in locked for n in active):
                # Coordinate search can start from a control outside the declared domain.
                choices, causes = [next(locked[n] for n in active if n in locked)], set()
            elif (p.range is not None and key not in self.names and p is not required
                  and any(space.parts[n][0] == "augmentation" for n in active)):
                # When probing a dependent augmentation range, every numeric override
                # shadows its parent. Try a positive probability if one is reachable.
                choices, causes = [p.range.max if p.size is None else p.at(p.size - 1)], set()
            elif p.size is None:
                # Geometry is integer-valued. A continuous linked/control field
                # only needs a representative to establish reachability.
                choices, causes = [wanted if p.encode(wanted) is not None else p.first_value()], set()
            else:
                indices, causes = self._indices(p, active, read, self.buckets.get(key, ()))
                first = p.index(wanted) if preferred is not None or rng is None else None
                if nearest and indices and first is not None and first not in indices:
                    # Preserve locality after e.g. GroupNorm filters a channel grid.
                    pos = bisect_left(indices, first)
                    first = min(indices[max(0, pos - 1):pos + 1], key=lambda i: abs(i - first))
                start = rng.randrange(len(indices)) if rng is not None and indices else 0

                def values():
                    if first is not None and first in indices and first != (exclude if p is required else None):
                        yield p.at(first)
                    for j in range(len(indices)):
                        index = indices[(start + j) % len(indices)]
                        if index != first and (p is not required or index != exclude):
                            yield p.at(index)
                choices = values()
            for value in choices:
                candidate = {**point, **dict.fromkeys(active, value)}
                for rule, scope in self.buckets.get(key, ()):
                    if not rule.accepts(lambda path: space._value(path, candidate)):
                        self.failed_rule = rule
                        conflict = scope
                        break
                else:
                    result, conflict = visit(axis + 1, candidate)
                    if result is not None:
                        return result, set()
                if key not in conflict:
                    return None, conflict
                causes.update(conflict)
            return None, (causes | space.controllers[key]) - {key}

        return visit(0, {})[0]

    def coordinate_indices(self, parameter, current):
        key = parameter.paths[0]
        if key in self.controls_geometry or key not in self.related:
            return range(parameter.size)
        active = self.space.active_paths(parameter, current)
        indices, _ = self._indices(parameter, active, lambda path: self.space._value(path, current), self.related[key])
        return indices

    def proposal(self, point, *, incumbent=None, parameter=None, rng=None, nearest=False):
        """Keep valid proposals intact. Prefer their choices when another axis needs to move."""
        if self.accepts(point):
            return point
        locked = None
        if incumbent is not None:
            # A coordinate move can choose values for newly activated children.
            # Every previously active coordinate keeps its proposed value.
            if not (self.geometry_paths.intersection(point) - incumbent.keys()):
                return None
            locked = {n: v for n, v in point.items() if n in incumbent or n in parameter.paths}
        geometry = self.solve(preferred=point, locked=locked, rng=rng, nearest=nearest)
        if geometry is None:
            return None
        rest = {n: v for n, v in point.items() if n not in self.geometry_paths}
        return self.space.project({**rest, **geometry}, in_domain=True)

    def check_ranges(self):
        witness = self.solve()
        if witness is None:
            detail = self._describe(self.failed_rule) if self.failed_rule else ""
            raise ValueError(f"No compatible architecture in the configured search domains. {detail}".rstrip())
        for p in self.space.parameters:
            if p.range is None:
                continue
            name = f"{', '.join(p.paths)} [{p.range.min:g}, {p.range.max:g}]"
            if p.paths[0] not in self.names and any(not self.space.guards[n] for n in p.paths):
                if p.size == 1:
                    warnings.warn(f"{name}: only one selectable range value: {p.at(0)}", stacklevel=3)
                continue
            active = next((n for n in p.paths if n in witness), None)
            sample = witness if active is not None else self.solve(preferred=witness, required=p)
            if sample is None:
                warnings.warn(f"{name}: range is inactive in every compatible architecture", stacklevel=3)
                continue
            value = next(sample[n] for n in p.paths if n in sample)
            if p.size == 1 or (p.size is not None and p.paths[0] in self.names and
                               self.solve(preferred=sample, required=p, exclude=p.index(value)) is None):
                warnings.warn(f"{name}: only one selectable range value: {value}", stacklevel=3)
