import math
import random
from dataclasses import dataclass
from typing import Literal

import optuna

from .space import Parameter, SearchSpace, TuneSettings, value_key


@dataclass
class Trial:
    number: int
    params: dict
    status: Literal["pending", "running", "completed", "failed"] = "pending"
    device: int | str | None = None
    initial_valid_loss: float | None = None
    best_valid_loss: float | None = None
    best_epoch: float | None = None
    error: str | None = None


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
    def __init__(self, settings: TuneSettings, space: SearchSpace):
        self.settings = settings
        self.space = space
        self.parameters = space.parameters

    def ask(self, trials: list[Trial]) -> dict | None:
        if not trials:
            return self.space.baseline.copy()
        seen = {value_key(trial.params): trial for trial in trials}
        if self.settings.algorithm == "coordinate":
            return self._coordinate(trials[0], seen)

        # A persisted reservation is a draw, independent of how often the scheduler polls.
        rng = random.Random(f"{self.settings.seed}:{len(trials)}")
        if self.settings.algorithm == "tpe":
            candidate = self._tpe(trials, seen, rng)
            if candidate is not None:
                return candidate
        if self.settings.algorithm == "evolution":
            population = [t for t in trials if t.status == "completed" and self._encoded(t.params) is not None]
            count = self.settings.evolution.population_size
            if len(population) >= count:
                population = sorted(population, key=lambda t: t.best_valid_loss)[:count]
                mutable = [p for p in self.parameters if p.size != 1]
                for _ in range(32):
                    if not mutable:
                        break
                    parents = rng.sample(population, min(2, len(population)))
                    point = min(parents, key=lambda t: t.best_valid_loss).params.copy()
                    changes = [p for p in mutable if rng.random() < self.settings.evolution.mutation_probability]
                    for p in changes or [rng.choice(mutable)]:
                        point = _update(point, p, _sample(p, rng, point[p.paths[0]]))
                    if value_key(point) not in seen:
                        return point
        return self._random_unseen(trials, seen, rng)

    def _coordinate(self, incumbent, seen):
        axis = 0
        while axis < len(self.parameters):
            parameter = self.parameters[axis]
            best = incumbent
            waiting = incumbent.status in {"pending", "running"}
            for i in range(parameter.size):
                point = _update(incumbent.params, parameter, parameter.at(i))
                trial = seen.get(value_key(point))
                if trial is None:
                    return point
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
        for p in self.parameters:
            name = p.paths[0]
            value = point[name]
            if any(value_key(point[path]) != value_key(value) for path in p.paths[1:]):
                return None
            if p.size is not None:
                value = p.index(value)
                if value is None:
                    return None
            elif type(value) not in (int, float) or not p.range.min <= value <= p.range.max:
                return None
            encoded[name] = value
        return encoded

    def _random_unseen(self, trials, seen, rng):
        if all(p.size is not None for p in self.parameters):
            # Pick an unused mixed-radix index without building the Cartesian product.
            total = math.prod(p.size for p in self.parameters)
            used = set()
            for trial in trials:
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
        for _ in range(128):
            point = {}
            for p in self.parameters:
                point.update(dict.fromkeys(p.paths, _sample(p, rng)))
            if value_key(point) not in seen:
                return point
        return None

    def _tpe(self, trials, seen, rng):
        valid = [(trial, self._encoded(trial.params)) for trial in trials if trial.status != "failed"]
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
                state=state, params=params, distributions=distributions, value=trial.best_valid_loss,
            ))
        for _ in range(12):
            suggestion = study.ask(fixed_distributions=distributions)
            point = {}
            for p in self.parameters:
                encoded = suggestion.params[p.paths[0]]
                point.update(dict.fromkeys(p.paths, p.at(encoded) if p.size is not None else encoded))
            if value_key(point) not in seen:
                return point
        return None
