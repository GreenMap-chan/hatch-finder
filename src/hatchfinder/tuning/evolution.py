"""Crossover and mutation for linked, conditional search parameters."""
import math
import random
from bisect import bisect_right

from .space import EvolutionOptions, Parameter, SearchSpace


def _other_index(size, current, rng):
    index = rng.randrange(size - 1)
    return index + (index >= current)


def _pick_parents(population, rng):
    """Draw two distinct parents from the loss-sorted pool, with equal weights for ties."""
    losses = [loss for loss, _ in population]
    # One vote plus one for each strictly worse result, independent of loss scale.
    weights = [1 + len(losses) - bisect_right(losses, loss) for loss in losses]
    indices = range(len(population))
    first = rng.choices(indices, weights=weights)[0]
    weights[first] = 0
    second = rng.choices(indices, weights=weights)[0]
    return population[first][1], population[second][1]


def _snap(p, value, exclude=None):
    """Return a legal index. A requested mutation can move even on a coarse grid."""
    if p.values is not None:
        return min((i for i in range(p.size) if i != exclude), key=lambda i: abs(p.values[i] - value))
    # A range with a step uses grid indices throughout, including for a max
    # that does not land on the grid. Parameter.at reconstructs the exact value.
    index = max(0, min(p.size - 1, round(value)))
    if index == exclude:
        direction = 1 if value > index else -1
        index += direction if 0 <= index + direction < p.size else -direction
    return index


def _gene(p: Parameter, inherited: list, mutate: bool, options: EvolutionOptions, sigma: float,
          rng: random.Random):
    """Parents supply encoded indices for finite axes and real values otherwise."""
    size = p.size
    if size == 1:
        return p.at(0)
    if not inherited:
        # A newly enabled branch may have been absent from both parents.
        return sample(p, rng)
    if not mutate and inherited[0] == inherited[-1]:
        # Preserve the exact value, including on a logarithmic axis.
        return inherited[0] if size is None else p.at(inherited[0])
    if p.values is not None and not all(type(v) in (int, float) for v in p.values):
        index = rng.choice(inherited)
        return p.at(_other_index(size, index, rng) if mutate else index)

    logarithmic = p.range is not None and p.range.scale == "log"
    if p.values is not None:
        # Preserve numeric distances even for irregular or unordered lists.
        low, high = min(p.values), max(p.values)
        inherited = [p.at(i) for i in inherited]
    elif size is not None:
        low, high = 0, size - 1
    elif logarithmic:
        low, high = math.log(p.range.min), math.log(p.range.max)
        inherited = [math.log(v) for v in inherited]
    else:
        low, high = p.range.min, p.range.max

    left, right = min(inherited), max(inherited)
    extension = options.crossover_alpha * (right - left)
    value = left
    if left != right:
        value = rng.uniform(max(low, left - extension), min(high, right + extension))
    previous = None
    if mutate:
        if size is not None:
            previous = _snap(p, value)
        if rng.random() < options.random_mutation_probability:
            return sample(p, rng) if size is None else p.at(_other_index(size, previous, rng))
        value = min(high, max(low, rng.gauss(value, sigma * (high - low))))
    if size is not None:
        return p.at(_snap(p, value, exclude=previous))
    if logarithmic:
        return min(p.range.max, max(p.range.min, math.exp(value)))
    return value


def sample(p: Parameter, rng: random.Random):
    """One full-domain draw, uniform on the configured scale."""
    if p.size is not None:
        return p.at(rng.randrange(p.size))
    if p.range.scale == "log":
        value = math.exp(rng.uniform(math.log(p.range.min), math.log(p.range.max)))
        return min(p.range.max, max(p.range.min, value))
    return rng.uniform(p.range.min, p.range.max)


def offspring(space: SearchSpace, population: list[tuple[float, dict]], options: EvolutionOptions,
              sigma: float, rng: random.Random) -> dict:
    parents = _pick_parents(population, rng)
    point = {}
    mutable = []
    mutated = False

    def inherit(p):
        return [parent[p.paths[0]] for parent in parents if p.paths[0] in parent]

    for p in space.sampling_order:
        active = space.active_paths(p, point)
        if not active:
            continue
        inherited = inherit(p)
        mutate = False
        if p.size != 1 and inherited:
            mutable.append((p, active))
            mutate = rng.random() < options.mutation_probability
            mutated |= mutate
        value = _gene(p, inherited, mutate, options, sigma, rng)
        point.update(dict.fromkeys(active, value))

    if not mutated and mutable and options.mutation_probability > 0:
        # On small spaces keep at least one mutation. Re-evaluate children if
        # the chosen axis is a switch, including linked paths that just opened.
        p, active = rng.choice(mutable)
        encoded = space.encode_axis(p, active, point)
        value = _gene(p, [encoded], True, options, sigma, rng)
        point.update(dict.fromkeys(active, value))
        for child in space.sampling_order:
            if p.paths[0] not in space.controllers[child.paths[0]] or any(k in point for k in child.paths):
                continue
            paths = space.active_paths(child, point)
            if paths:
                point.update(dict.fromkeys(paths, _gene(child, inherit(child), False, options, sigma, rng)))
    return space.project(point, in_domain=True)
