import math
import random
import warnings
from dataclasses import dataclass
from typing import Literal

import optuna

from .space import Parameter, SearchSpace, TuneSettings


@dataclass
class Trial:
    number: int
    params: dict
    status: Literal["pending", "running", "completed", "failed", "skipped", "over_limit"] = "pending"
    device: int | str | None = None
    initial_valid_loss: float | None = None
    best_valid_loss: float | None = None
    best_epoch: float | None = None
    error: str | None = None
    duplicate_of: int | None = None
    model_parameters: int | None = None
    elapsed_seconds: float | None = None
    started_at: float | None = None

    @property
    def counts_towards_budget(self) -> bool:
        """A result, or a reservation which may still produce one."""
        return self.status in {"pending", "running", "completed"}

    @property
    def counts_as_attempt(self) -> bool:
        # A dispatched trial retains its device across interruptions. Older
        # studies already persisted this reservation before starting the worker.
        return self.device is not None or self.status == "completed"

    def finish_timing(self, ended_at: float) -> None:
        if self.started_at is not None:
            self.elapsed_seconds = (self.elapsed_seconds or 0.0) + max(0.0, ended_at - self.started_at)
            self.started_at = None


def _update(point: dict, parameter: Parameter, value) -> dict:
    return {**point, **dict.fromkeys(parameter.paths, value)}


def _sample(parameter, rng, parent=None):
    size = parameter.size
    if size is not None:
        old = parameter.index(parent) if parent is not None else None
        if old is not None and size > 1:
            i = rng.randrange(size - 1)
            return parameter.at(i + (i >= old))
        return parameter.at(rng.randrange(size))
    r = parameter.range
    low, high = r.min, r.max
    logarithmic = r.scale == "log"
    if logarithmic:
        low, high = math.log(low), math.log(high)
    if parent is None:
        value = rng.uniform(low, high)
    else:
        center = math.log(parent) if logarithmic else parent
        value = min(high, max(low, rng.gauss(center, (high - low) / 5)))
    return min(r.max, max(r.min, math.exp(value) if logarithmic else value))


class Search:
    # Try a finite set of values if continuous draws keep failing before launch.
    _continuous_rejection_limit = 128

    def __init__(self, settings: TuneSettings, space: SearchSpace):
        self.settings = settings
        self.space = space
        self.parameters = space.parameters

    def ask(self, trials: list[Trial]) -> dict | None:
        if not trials:
            return self.space.baseline.copy()
        seen = {}
        blocked_models = set()
        # Older studies recorded dormant fields. Keep their best observation for
        # search, and keep every original trial in the study and its reports.
        for trial in trials:
            if trial.status == "skipped":
                continue
            if trial.status == "over_limit":
                blocked_models.add(self.space.model_key(trial.params))
            key = self.space.key(trial.params)
            existing = seen.get(key)
            if existing is None or existing.status == "failed" or (trial.status == "completed" and
                    (existing.status != "completed" or trial.best_valid_loss < existing.best_valid_loss)):
                seen[key] = trial
        # A persisted reservation is a draw, independent of how often the scheduler polls.
        rng = random.Random(f"{self.settings.seed}:{len(trials)}")

        def model_allowed(point):
            return not blocked_models or self.space.model_key(point) not in blocked_models

        if self.settings.algorithm == "coordinate":
            incumbent = seen[self.space.key(trials[0].params)]
            if incumbent.status in {"over_limit", "failed"}:
                incumbent = next((t for t in trials if t.counts_towards_budget), None)
                if incumbent is None:
                    return self._random_unseen(seen, rng, blocked_models)
            return self._coordinate(seen[self.space.key(incumbent.params)], seen, model_allowed)

        limit = self._continuous_rejection_limit
        recent = trials[-limit:]
        if len(recent) == limit and all(t.status == "over_limit" or (
            t.status == "failed" and not t.counts_as_attempt
        ) for t in recent):
            # Invalid configs rejected before dispatch use neither training
            # budget. Also bound continuous non-model domains in this case.
            all_axes = any(t.status == "failed" for t in recent)
            anchors = {}
            for p in self.parameters:
                if p.size is None and (all_axes or any(self.space.parts[path][0] == "model" for path in p.paths)):
                    values = [p.range.min, p.range.max]
                    for t in seen.values():
                        if t.counts_towards_budget:
                            values.extend(t.params[path] for path in p.paths
                                          if path in t.params and p.encode(t.params[path]) is not None)
                    anchors[p.paths[0]] = list(dict.fromkeys(values))
            if anchors:
                point = self._random_unseen(seen, rng, blocked_models, anchors, all_axes=all_axes)
                if point is None:
                    reason = "that could be started" if all_axes else "within the parameter cap"
                    warnings.warn(f"No candidate found {reason} after checking continuous range endpoints "
                                  "and previously admitted values.", stacklevel=2)
                return point

        if self.settings.algorithm == "tpe":
            candidate = self._tpe(seen, rng, model_allowed)
            if candidate is not None:
                return candidate
        if self.settings.algorithm == "evolution":
            population = [t for t in seen.values() if t.status == "completed" and self._encoded(t.params) is not None]
            count = self.settings.evolution.population_size
            if len(population) >= count:
                population = sorted(population, key=lambda t: t.best_valid_loss)[:count]
                for _ in range(32):
                    parents = rng.sample(population, min(2, len(population)))
                    point = self.space.project(min(parents, key=lambda t: t.best_valid_loss).params)
                    mutable = [p for p in self.space.sampling_order if p.size != 1 and self.space.active_paths(p, point)]
                    if not mutable:
                        continue
                    changes = {p.paths[0] for p in mutable if rng.random() < self.settings.evolution.mutation_probability}
                    if not changes:
                        changes.add(rng.choice(mutable).paths[0])
                    for p in self.space.sampling_order:
                        active = self.space.active_paths(p, point)
                        inherited = next((path for path in active if path in point), None)
                        if active and (p.paths[0] in changes or inherited is None):
                            point = _update(point, p, _sample(p, rng, point.get(inherited)))
                    point = self.space.constraints.proposal(self.space.project(point), rng=rng)
                    if point is not None and model_allowed(point) and self.space.key(point) not in seen:
                        return point
        return self._random_unseen(seen, rng, blocked_models)

    def _coordinate(self, incumbent, seen, model_allowed):
        axis = 0
        while axis < len(self.parameters):
            parameter = self.parameters[axis]
            current = self.space.project(incumbent.params)
            if not self.space.active_paths(parameter, current):
                axis += 1
                continue
            best = incumbent
            waiting = incumbent.status in {"pending", "running"}
            for i in self.space.constraints.coordinate_indices(parameter, current):
                point = self.space.project(_update(current, parameter, parameter.at(i)), in_domain=True)
                point = self.space.constraints.proposal(point, incumbent=current, parameter=parameter)
                if point is None:
                    continue
                trial = seen.get(self.space.key(point))
                if trial is None:
                    if model_allowed(point):
                        return point
                    continue
                waiting |= trial.status in {"pending", "running"}
                if trial.status == "completed" and (
                    best.best_valid_loss is None or trial.best_valid_loss < best.best_valid_loss
                ):
                    best = trial
            if waiting:
                return None
            threshold = self.settings.coordinate.min_delta
            if best is not incumbent and (incumbent.best_valid_loss is None or
                                           incumbent.best_valid_loss - best.best_valid_loss > threshold):
                incumbent, axis = best, 0
            else:
                axis += 1
        return None

    def _encoded(self, point: dict) -> dict | None:
        """A baseline outside the proposed domains still participates in the final ranking."""
        encoded = {}
        point = self.space.project(point)
        for p in self.parameters:
            active = [path for path in p.paths if path in point]
            if not active:
                continue
            value = self.space.encode_axis(p, active, point)
            if value is None:
                return None
            encoded[p.paths[0]] = value
        return encoded

    def _random_unseen(self, seen, rng, blocked_models, anchors=None, *, all_axes=False):
        constraints = self.space.constraints
        if not (blocked_models or constraints.names or self.space.has_section_choices or any(self.space.guards.values())) and all(
            p.size is not None for p in self.parameters
        ):
            # Pick an unused mixed-radix index without building the Cartesian product.
            total = math.prod(p.size for p in self.parameters)
            used = set()
            for trial in seen.values():
                encoded = self._encoded(trial.params)
                if encoded is not None:
                    rank = 0
                    for p in self.parameters:
                        rank = rank * p.size + encoded[p.paths[0]]
                    used.add(rank)
            if len(used) == total:
                return None
            rank = rng.randrange(total - len(used))
            for occupied in sorted(used):
                if occupied > rank:
                    break
                rank += 1
            point = {}
            for p in reversed(self.parameters):
                rank, i = divmod(rank, p.size)
                point.update(dict.fromkeys(p.paths, p.at(i)))
            return point
        # Walk only active axes. Visiting finite alternatives lazily also finds
        # the last unseen combination without enumerating dormant dimensions.
        order = self.space.model_first_order if blocked_models else self.space.sampling_order
        model_prefix = sum(p.paths[0] not in constraints.names
                           for p in self.space.model_first_order[:self.space.model_prefix_length])
        order = [p for p in order if p.paths[0] not in constraints.names]

        def visit(axis, point):
            if blocked_models and axis == model_prefix and self.space.model_key(point) in blocked_models:
                return None
            if axis == len(order):
                return self.space.project(point) if self.space.key(point) not in seen else None
            p = order[axis]
            active = self.space.active_paths(p, point)
            if not active:
                return visit(axis + 1, point)
            if anchors and p.paths[0] in anchors and (all_axes or any(self.space.parts[path][0] == "model" for path in active)):
                choices = anchors[p.paths[0]]
            elif p.size is None:
                choices = (_sample(p, rng) for _ in range(128))
            else:
                size = p.size
                start = rng.randrange(size)
                choices = (p.at((start + i) % size) for i in range(size))
            for value in choices:
                candidate = visit(axis + 1, _update(point, p, value))
                if candidate is not None:
                    return candidate
            return None

        if constraints.names:
            return constraints.solve(rng=rng, accept=lambda geometry: visit(0, geometry))
        return visit(0, {})

    def _tpe(self, seen, rng, model_allowed):
        valid = [(trial, self._encoded(trial.params)) for trial in seen.values()
                 if trial.status in {"pending", "running", "completed"}]
        history = [(trial, params) for trial, params in valid if params is not None]
        if sum(trial.status == "completed" for trial, _ in history) < self.settings.tpe.startup_trials:
            return None  # The caller uniformly explores unseen candidates during startup.
        distributions = {}
        for p in self.parameters:
            if p.values is not None:
                distribution = optuna.distributions.CategoricalDistribution(range(p.size))
            elif p.size is not None:
                distribution = optuna.distributions.IntDistribution(0, p.size - 1)
            else:
                distribution = optuna.distributions.FloatDistribution(p.range.min, p.range.max, log=p.range.scale == "log")
            distributions[p.paths[0]] = distribution
        sampler = optuna.samplers.TPESampler(seed=rng.randrange(2**32), n_startup_trials=0, constant_liar=True)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        for trial, params in history:
            state = (optuna.trial.TrialState.COMPLETE if trial.status == "completed"
                     else optuna.trial.TrialState.RUNNING)
            study.add_trial(optuna.trial.create_trial(
                state=state, params=params, distributions={k: distributions[k] for k in params},
                value=trial.best_valid_loss,
            ))
        for _ in range(12):
            suggestion = study.ask()
            point = {}
            for p in self.space.sampling_order:
                if not self.space.active_paths(p, point):
                    continue
                name = p.paths[0]
                if p.values is not None:
                    value = p.at(suggestion.suggest_categorical(name, distributions[name].choices))
                elif p.size is not None:
                    value = p.at(suggestion.suggest_int(name, 0, p.size - 1))
                else:
                    value = suggestion.suggest_float(name, p.range.min, p.range.max, log=p.range.scale == "log")
                point = _update(point, p, value)
            point = self.space.constraints.proposal(self.space.project(point), rng=rng)
            if point is not None and model_allowed(point) and self.space.key(point) not in seen:
                return point
            study.tell(suggestion, state=optuna.trial.TrialState.FAIL)
        return None
