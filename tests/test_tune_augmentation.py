import itertools
import tempfile
import unittest
import warnings
from pathlib import Path

from hatchfinder.augmentation import TrainingAugmentation
from hatchfinder.config import AugmentationSettings, load_config, save_config
from hatchfinder.tuning.search import Search, Trial
from hatchfinder.tuning.space import SearchSpace, TuneSettings


ROOT = Path(__file__).resolve().parents[1]


def choices(field, *values):
    return {"paths": ["augmentation." + field], "values": list(values)}


class AugmentationSearchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.base = load_config(ROOT / "examples/smoke_test.yaml")

    def search(self, augmentation, *parameters, algorithm="random"):
        self.base.augmentation = AugmentationSettings.model_validate(augmentation)
        save_config(self.base, self.root / "base.yaml")
        settings = TuneSettings(base_config=self.root / "base.yaml", output_dir=self.root / "study",
                                devices=["cpu"], algorithm=algorithm, max_trials=20, parameters=list(parameters),
                                tpe={"startup_trials": 1}, evolution={"population_size": 2})
        return Search(settings, SearchSpace(settings))

    def test_all_methods_skip_inactive_children_and_restore_them_on_enable(self):
        probability = "augmentation.blur_probability"
        size = "augmentation.blur_kernel_size"
        for algorithm in ("coordinate", "random", "evolution", "tpe"):
            with self.subTest(algorithm=algorithm):
                search = self.search({"blur_probability": 0}, choices("blur_kernel_size", 3, 5, 7),
                                     choices("blur_probability", 0, 0.5), algorithm=algorithm)
                self.assertEqual(search.ask([]), {probability: 0.0})
                # Resume from a trial written before inactive fields were filtered.
                old = {probability: 0.0, size: 5}
                self.assertEqual(search._encoded(old), search._encoded({probability: 0.0}))
                trials = [Trial(0, old, "completed", best_valid_loss=2.0)]
                while (point := search.ask(trials)) is not None:
                    self.assertLess(len(trials), 4)
                    self.assertEqual(point[probability], 0.5)
                    self.assertEqual(search.space.config(point).augmentation.blur_kernel_size, point[size])
                    trials.append(Trial(len(trials), point, "completed", best_valid_loss=1.0))
                self.assertEqual(sorted(t.params[size] for t in trials[1:]), [3, 5, 7])

    def test_all_zero_probability_transforms_ignore_inherited_and_local_fields(self):
        aug = {name + "_probability": 0 for name in TrainingAugmentation.TRANSFORMS}
        fields = [k for k in AugmentationSettings.model_fields if not k.endswith("_probability")
                  and any(k.startswith(t + "_") for t in TrainingAugmentation.TRANSFORMS)]
        parameters = [choices(prefix + field, getattr(self.base.augmentation, field))
                      for field in fields for prefix in ("", "drawing.", "hatch.")]
        search = self.search(aug, *parameters)
        self.assertEqual(search.ask([]), {})
        self.assertIsNone(search.ask([Trial(0, {}, "completed", best_valid_loss=1.0)]))

    def test_shared_fields_depend_on_each_enabled_consumer_separately(self):
        space = self.search(
            {"drawing": {"blur_probability": 0.0}, "hatch": {"blur_probability": 0.2, "blur_sigma_max": 0.6}},
            choices("blur_probability", 0, 0.5), choices("blur_sigma_max", 0.8, 1.0),
            choices("blur_sigma_min", 0.1, 0.2), choices("drawing.blur_probability", None, 0.0, 0.2),
            choices("hatch.enabled", True, False),
        ).space
        self.assertEqual(space.baseline, {"augmentation.drawing.blur_probability": 0.0,
                                          "augmentation.hatch.enabled": None, "augmentation.blur_sigma_min": 0.1})
        self.assertEqual(space.project({"augmentation.hatch.enabled": False}),
                         {"augmentation.drawing.blur_probability": 0.0, "augmentation.hatch.enabled": False})
        restored = space.project({"augmentation.drawing.blur_probability": None})
        self.assertIn("augmentation.blur_probability", restored)
        self.assertIn("augmentation.blur_sigma_max", restored)
        self.assertNotIn("augmentation.blur_sigma_max", space.project({**restored, "augmentation.blur_probability": 0}))

    def test_positive_range_is_reachable_even_if_base_probability_is_zero(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.search({"blur_probability": 0},
                        {"paths": ["augmentation.blur_sigma_max"], "range": {"min": 0.5, "max": 1.0}},
                        {"paths": ["augmentation.blur_probability"], "range": {"min": 0.0, "max": 0.5}})
        self.assertFalse(caught)

    def test_whole_branch_choices_and_linked_overrides_keep_only_effective_changes(self):
        branches = choices("hatch", None, {"blur_probability": 0, "blur_sigma_max": 0.9},
                           {"blur_probability": 1})
        linked = {"paths": ["augmentation.hatch.blur_kernel_size", "augmentation.drawing.blur_kernel_size"],
                  "values": [3, 5]}
        search = self.search({"blur_probability": 0}, linked, branches)
        trials = []
        while (point := search.ask(trials)) is not None:
            self.assertLess(len(trials), 3)
            self.assertNotIn("augmentation.drawing.blur_kernel_size", point)
            trials.append(Trial(len(trials), point, "completed", best_valid_loss=1.0))
        sizes = [t.params.get("augmentation.hatch.blur_kernel_size") for t in trials]
        self.assertCountEqual(sizes, [None, 3, 5])
        space = self.search({}, choices("blur_probability", 0, 1)).space
        self.assertEqual(space.key({"augmentation.blur_probability": 1}),
                         space.key({"augmentation.blur_probability": 1.0}))

    def test_trial_identity_matches_shared_and_independent_training_draws(self):
        parameters = [choices("blur_probability", 0, 0.3), choices("drawing.blur_probability", None, 0, 0.3),
                      choices("hatch.blur_probability", None, 0, 0.3), choices("blur_sigma_max", 0.8, 0.9),
                      choices("drawing.blur_sigma_max", None, 0.8, 0.9), choices("hatch.blur_sigma_max", None, 0.8, 0.9)]
        space = self.search({}, *parameters).space

        def draws(aug):
            return tuple((branches, cfg.blur_probability, cfg.blur_sigma_max)
                         for branches, cfg in TrainingAugmentation(aug)._transform_groups("blur")
                         if cfg.blur_probability > 0)

        keys = {}
        for values in itertools.product(*(p["values"] for p in parameters)):
            raw = {p["paths"][0]: v for p, v in zip(parameters, values)}
            expected = draws(AugmentationSettings.model_validate(space._config_data(raw)["augmentation"]))
            point = space.project(raw)
            self.assertEqual(draws(space.config(point).augmentation), expected, raw)
            key = space.key(point)
            self.assertEqual(keys.setdefault(expected, key), key, raw)
        self.assertEqual(len(set(keys.values())), len(keys))
