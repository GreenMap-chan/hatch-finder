import math
import random
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

from hatchfinder.tune import _signature
from hatchfinder.tuning.evolution import _gene, _pick_parents, offspring
from hatchfinder.tuning.search import Search, Trial
from hatchfinder.tuning.space import EvolutionOptions, Parameter, SearchSpace, TuneSettings


ROOT = Path(__file__).resolve().parents[1]
LR = "training.learning_rate"


def search(*parameters, **options):
    settings = TuneSettings(base_config=ROOT / "examples/smoke_test.yaml", output_dir=ROOT / "runs/unused",
                            algorithm="evolution", devices=["cpu"], max_trials=None, parameters=list(parameters),
                            evolution={"population_size": 2, **options})
    return Search(settings, SearchSpace(settings))


class EvolutionTests(unittest.TestCase):
    def test_weighted_distinct_parents_with_equal_losses(self):
        population = [(loss, i) for i, loss in enumerate([0.0, 0.1, 0.1, 0.8])]
        rng = random.Random(42)
        counts = [0] * len(population)
        for _ in range(6000):
            first, second = _pick_parents(population, rng)
            self.assertNotEqual(first, second)
            counts[first] += 1
        self.assertGreater(counts[0], counts[1])
        self.assertGreater(counts[2], counts[3])
        self.assertAlmostEqual(counts[1] / counts[2], 1, delta=0.1)

    def test_blx_expands_parent_interval_and_respects_limits(self):
        p = Parameter(paths=[LR], range={"min": 0, "max": 5})
        rng = Mock()
        rng.uniform.side_effect = lambda a, b: b
        opts = EvolutionOptions(crossover_alpha=0.2)
        self.assertEqual(_gene(p, [2, 3], False, opts, 0.2, rng), 3.2)
        rng.uniform.assert_called_once_with(1.8, 3.2)
        self.assertEqual(_gene(p, [0, 5], False, opts, 0.2, rng), 5)
        rng.uniform.assert_called_with(0, 5)
        rng.gauss.assert_not_called()

    def test_log_crossover_and_mutation_use_log_coordinates(self):
        p = Parameter(paths=[LR], range={"min": 1e-6, "max": 1e-2, "scale": "log"})
        rng = Mock()
        rng.uniform.side_effect = lambda a, b: (a + b) / 2
        rng.random.return_value = 0.5
        rng.gauss.side_effect = lambda mean, std: mean + std
        opts = EvolutionOptions()
        self.assertAlmostEqual(_gene(p, [1e-5, 1e-3], False, opts, 0.25, rng), 1e-4)
        self.assertAlmostEqual(_gene(p, [1e-4], True, opts, 0.25, rng), 1e-3)
        self.assertEqual(_gene(p, [1e-4], False, opts, 0.25, rng), 1e-4)

    def test_numeric_grids_snap_to_real_values_without_expanding_the_grid(self):
        rng = Mock()
        rng.uniform.side_effect = lambda a, b: (a + b) / 2
        opts = EvolutionOptions(crossover_alpha=0)
        # Encoded 0 and 3 denote 0.20 and 0.025. Their midpoint is nearest 0.10.
        values = Parameter(paths=[LR], values=[0.2, 0, 0.1, 0.025])
        self.assertEqual(_gene(values, [0, 3], False, opts, 0.2, rng), 0.1)
        grid = Parameter(paths=[LR], range={"min": 0.01, "max": 0.20, "step": 0.025})
        self.assertEqual(_gene(grid, [0, 6], False, opts, 0.2, rng), 0.085)
        rng.gauss.return_value = 100
        rng.random.return_value = 0.9
        self.assertEqual(_gene(grid, [1], True, opts, 0.2, rng), 0.185)
        huge = Parameter(paths=[LR], range={"min": 0, "max": 10**12, "step": 1})
        self.assertEqual(_gene(huge, [2, 10**12], False, opts, 0.2, rng), 500000000001)

    def test_local_and_full_domain_mutations_can_leave_zero(self):
        p = Parameter(paths=[LR], range={"min": 0, "max": 1, "step": 0.1})
        rng = Mock()
        rng.random.return_value = 0.5
        rng.gauss.return_value = 0.01
        local = EvolutionOptions(random_mutation_probability=0)
        self.assertEqual(_gene(p, [0], True, local, 0.1, rng), 0.1)
        rng.gauss.assert_called_once_with(0, 1)
        rng.randrange.return_value = 9
        jump = EvolutionOptions(random_mutation_probability=1)
        self.assertEqual(_gene(p, [0], True, jump, 0.1, rng), 1)
        rng.gauss.assert_called_once()

    def test_categorical_choices_are_inherited_or_replaced_as_a_whole(self):
        for values in ([True, False], [None, {"num_heads": 4}], [[64, 32], [128]], ["nearest", "random"]):
            with self.subTest(values=values):
                p = Parameter(paths=["field"], values=values)
                self.assertEqual(_gene(p, [0], False, EvolutionOptions(), 0.2, random.Random(0)), values[0])
                self.assertEqual(_gene(p, [0], True, EvolutionOptions(), 0.2, random.Random(0)), values[1])

    def test_schedule_and_validation(self):
        opts = EvolutionOptions(population_size=4, mutation_decay_trials=10)
        self.assertEqual(opts.sigma(4), 0.2)
        self.assertAlmostEqual(opts.sigma(9), 0.15)
        self.assertEqual(opts.sigma(14), 0.1)
        self.assertEqual(opts.sigma(10**6), 0.1)
        for invalid in ({"mutation_decay_trials": 0}, {"crossover_alpha": -0.5}, {"mutation_sigma_end": 0.3},
                        {"mutation_sigma_start": math.inf}, {"random_mutation_probability": 1.1}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                EvolutionOptions(**invalid)

    def test_resumed_search_uses_best_distinct_completed_in_domain_trials(self):
        axis = {"paths": [LR], "range": {"min": 0.0001, "max": 0.001}}
        s = search(axis, mutation_probability=0, mutation_decay_trials=2)
        trials = [Trial(i, {LR: value}, "completed", best_valid_loss=loss) for i, (value, loss) in enumerate([
            (0.0002, 0.2), (0.0005, 0.15), (0.0006, 0.1), (0.0005, 0.25), (0.002, 0.01),
        ])]
        trials.extend([Trial(5, {LR: 0.0007}, "running"), Trial(6, {LR: 0.0008}, "failed", best_valid_loss=0.02)])
        with patch("hatchfinder.tuning.search.offspring", wraps=offspring) as generate:
            point = s.ask(trials)
        _, parents, _, sigma, _ = generate.call_args.args
        self.assertEqual(parents, [(0.1, {LR: 0.0006}), (0.15, {LR: 0.0005})])
        self.assertAlmostEqual(sigma, 0.15)
        self.assertTrue(0.00048 <= point[LR] <= 0.00062)
        restored = search(axis, mutation_probability=0, mutation_decay_trials=2)
        self.assertEqual(restored.ask([Trial(**asdict(t)) for t in trials]), point)
        self.assertNotEqual(restored.ask(trials + [Trial(7, point)]), point)

    def test_linked_parameters_and_disabled_children_follow_the_new_parents(self):
        branches = ["augmentation.drawing.", "augmentation.hatch."]
        probabilities = [b + "blur_probability" for b in branches]
        sigmas = [b + "blur_sigma_max" for b in branches]
        s = search({"paths": sigmas, "range": {"min": 0.3, "max": 0.9, "step": 0.2}},
                   {"paths": probabilities, "values": [0, 0.1, 0.2]}, mutation_probability=1)
        trials = []
        while (point := s.ask(trials)) is not None:
            self.assertLess(len(trials), 10)
            self.assertNotIn(point, [t.params for t in trials])
            if trials:
                self.assertEqual(point[probabilities[0]], point[probabilities[1]])
                if point[probabilities[0]] == 0:
                    self.assertTrue(all(k not in point for k in sigmas))
                else:
                    self.assertEqual(point[sigmas[0]], point[sigmas[1]])
            s.space.config(point)
            trials.append(Trial(len(trials), point, "completed", best_valid_loss=0.1))
        self.assertEqual(len(trials), 10)  # Original settings, off, two probabilities x four sigmas.

    def test_forced_switch_samples_children_absent_from_both_parents(self):
        switch = "augmentation.blur_probability"
        size = "augmentation.blur_kernel_size"
        s = search({"paths": [size], "values": [3, 5, 7]}, {"paths": [switch], "values": [0, 0.1]},
                   {"paths": [LR], "values": [0.001, 0.002]}, mutation_probability=1e-10)
        parents = [(i, s._encoded({switch: 0, size: 999, LR: lr})) for i, lr in enumerate([0.001, 0.002])]
        self.assertTrue(all(size not in parent for _, parent in parents))
        rng = random.Random(13)
        sizes = set()
        for _ in range(50):
            point = offspring(s.space, parents, s.settings.evolution, 0.2, rng)
            self.assertEqual(size in point, point[switch] > 0)
            if size in point:
                sizes.add(point[size])
        self.assertEqual(sizes, {3, 5, 7})

    def test_repair_uses_nearest_compatible_grid_width(self):
        width = "model.levels[0].drawing.channels"
        s = search({"paths": [width], "range": {"min": 8, "max": 64}})
        with patch("hatchfinder.tuning.search.offspring", return_value={width: 43}):
            trials = [Trial(i, {width: value}, "completed", best_valid_loss=1.0) for i, value in enumerate([8, 16])]
            self.assertEqual(s.ask(trials), {width: 44})

    def test_signature_keeps_default_studies_and_rejects_strategy_changes(self):
        axis = {"paths": [LR], "values": [0.0002, 0.0003]}
        s = search(axis)
        signature = _signature(s.settings, s.space)
        explicit = search(axis, **EvolutionOptions(population_size=2).model_dump())
        self.assertEqual(_signature(explicit.settings, explicit.space), signature)
        for change in ({"crossover_alpha": 0.1}, {"mutation_decay_trials": 80}, {"mutation_sigma_start": 0.3},
                       {"mutation_sigma_end": 0.05}, {"random_mutation_probability": 0.1}):
            other = search(axis, **change)
            self.assertNotEqual(_signature(other.settings, other.space), signature)
