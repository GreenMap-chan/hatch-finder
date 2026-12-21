import tempfile
import unittest
import warnings
from pathlib import Path

from hatchfinder.config import load_config, save_config
from hatchfinder.tuning.search import Search, Trial
from hatchfinder.tuning.space import SearchSpace, TuneSettings


ROOT = Path(__file__).resolve().parents[1]
KERNEL = "model.kernel_size"
GROUPS = "model.group_norm_groups_drawings"
WIDTH = "model.levels[0].drawing.channels"
BLOCK = "model.levels[0].drawing.transformer"
HEADS = BLOCK + ".num_heads"
CROSS = "model.levels[2].matching.cross_attention"


def grid(name, low, high, **options):
    return {"paths": [name], "range": {"min": low, "max": high, **options}}


def choices(name, *values):
    return {"paths": [name], "values": list(values)}


class ConstraintTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "base.yaml"
        self.base = load_config(ROOT / "examples/smoke_test.yaml")
        self.base.model.levels[0].drawing.channels = 48
        self.base.model.group_norm_groups_drawings = 8
        save_config(self.base, self.path)

    def search(self, *parameters, algorithm="random"):
        settings = TuneSettings(base_config=self.path, output_dir=self.path.parent / "study",
                                devices=["cpu"], algorithm=algorithm, max_trials=20, parameters=list(parameters),
                                tpe={"startup_trials": 1}, evolution={"population_size": 2})
        return Search(settings, SearchSpace(settings))

    def complete(self, search, limit=30):
        trials = []
        keys = set()
        while (point := search.ask(trials)) is not None:
            search.space.config(point)
            key = search.space.key(point)
            self.assertNotIn(key, keys)
            self.assertLess(len(trials), limit)
            keys.add(key)
            trials.append(Trial(len(trials), point, "completed", best_valid_loss=1.0))
        return [t.params for t in trials]

    def test_all_methods_only_offer_odd_kernels_and_preserve_the_control(self):
        for algorithm in ("coordinate", "random", "evolution", "tpe"):
            with self.subTest(algorithm=algorithm):
                points = self.complete(self.search(grid(KERNEL, 4, 8), algorithm=algorithm))
                self.assertEqual(points[0], {KERNEL: 3})
                self.assertEqual({p[KERNEL] for p in points[1:]}, {5, 7})

    def test_singleton_empty_grid_and_fixed_values(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            points = self.complete(self.search(grid(KERNEL, 4, 6), choices(GROUPS, 8)))
        self.assertEqual(len(caught), 1)
        self.assertIn("model.kernel_size [4, 6]: only one selectable range value: 5", str(caught[0].message))
        self.assertEqual([p[KERNEL] for p in points], [3, 5])
        with self.assertRaisesRegex(ValueError, r"kernel_size.*step 2.*must be odd"):
            self.search(grid(KERNEL, 4, 10**12, step=2))
        with self.assertRaisesRegex(ValueError, r"channels.*49, 55.*GroupNorm"):
            self.search(grid(WIDTH, 49, 55))

    def test_single_point_integer_and_continuous_ranges(self):
        lr = "training.learning_rate"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            search = self.search(grid(KERNEL, 5, 5), grid(lr, 0.0003, 0.0003))
        self.assertEqual(len(caught), 2)
        self.assertEqual([p.size for p in search.parameters], [1, 1])
        self.assertEqual(self.complete(search)[1], {KERNEL: 5, lr: 0.0003})

    def test_groups_and_widths_use_their_joint_domain_in_any_yaml_order(self):
        expected = {(8, 48), (8, 56), (8, 64), (16, 48), (16, 64)}
        for algorithm in ("random", "evolution", "tpe", "coordinate"):
            axes = [grid(WIDTH, 48, 64), grid(GROUPS, 8, 16, step=8)]
            for order in (axes, axes[::-1]):
                with self.subTest(algorithm=algorithm, paths=order[0]["paths"]):
                    with warnings.catch_warnings(record=True) as caught:
                        search = self.search(*order, algorithm=algorithm)
                    self.assertFalse(caught)
                    points = self.complete(search)
                    pairs = {(p[GROUPS], p[WIDTH]) for p in points}
                    if algorithm == "coordinate":
                        # Equal losses keep the incumbent. A sweep changes only one coordinate.
                        self.assertEqual(pairs, {(8, 48), (8, 56), (8, 64), (16, 48)})
                    else:
                        self.assertEqual(pairs, expected)

    def test_singleton_is_determined_across_all_parent_choices(self):
        with self.assertWarnsRegex(UserWarning, r"group_norm_groups_drawings.*one selectable range value: 8"):
            search = self.search(grid(GROUPS, 8, 16, step=8), choices(WIDTH, 56))
        self.assertEqual(self.complete(search)[1:], [{GROUPS: 8, WIDTH: 56}])

    def test_optional_transformer_allows_widths_only_feasible_when_disabled(self):
        self.base.model.group_norm_groups_drawings = 1
        save_config(self.base, self.path)
        with self.assertWarnsRegex(UserWarning, "num_heads.*one selectable range value: 3"):
            search = self.search(grid(HEADS, 3, 3), choices(BLOCK, None, {"num_heads": 4}),
                                 grid(WIDTH, 10, 12))
        points = self.complete(search)[1:]
        self.assertEqual({(p[WIDTH], p.get(HEADS)) for p in points}, {(10, None), (11, None), (12, None), (12, 3)})
        with self.assertWarnsRegex(UserWarning, "num_heads.*inactive in every compatible architecture"):
            search = self.search(grid(HEADS, 5, 7), choices(BLOCK, None, {"num_heads": 4}), choices(WIDTH, 8))
        self.assertTrue(all(HEADS not in p for p in self.complete(search)))

    def test_coordinate_can_choose_compatible_heads_when_enabling_a_block(self):
        self.base.model.levels[0].drawing.channels = 56
        save_config(self.base, self.path)
        axes = [choices(BLOCK, None, {"num_heads": 5}), grid(HEADS, 5, 7)]
        with self.assertWarnsRegex(UserWarning, "num_heads.*one selectable range value: 7"):
            search = self.search(*axes, algorithm="coordinate")
        points = self.complete(search)
        self.assertEqual([p.get(HEADS) for p in points], [None, 7])

    def test_cross_attention_large_head_range_and_matching_width_step(self):
        dim = "model.levels[2].matching.dim"
        with self.assertWarnsRegex(UserWarning, "num_heads.*one selectable range value: 32"):
            search = self.search(grid(CROSS + ".num_heads", 31, 10**12), choices(CROSS, {"num_heads": 4}))
        self.assertEqual([p.get(CROSS + ".num_heads") for p in self.complete(search)], [None, 32])
        with self.assertWarnsRegex(UserWarning, "matching.dim.*one selectable range value: 16"):
            search = self.search(grid(dim, 16, 27, step=3), choices(CROSS, {"num_heads": 4}))
        self.assertEqual({p[dim] for p in self.complete(search)[1:]}, {16})

    def test_legacy_heads_follow_the_selected_stage_and_linked_widths(self):
        drawing, hatch = "model.drawing_channels[0]", "model.hatch_channels[0]"
        heads = "model.transformers[0].num_heads"
        search = self.search({"paths": [drawing, hatch], "range": {"min": 8, "max": 16}},
                             choices("model.transformers", [{"level": 1, "num_heads": 4}]),
                             choices("model.transformers[0].level", 0, 1), grid(heads, 4, 8))
        for p in self.complete(search)[1:]:
            self.assertEqual(p[drawing], p[hatch])
            self.assertIn(p[heads], (4, 8))

    def test_depth_and_windowed_attention_can_force_single_values(self):
        depth = "model.num_levels"
        with self.assertWarnsRegex(UserWarning, "num_levels.*one selectable range value: 3"):
            self.assertEqual(self.complete(self.search(grid(depth, 1, 3))), [{depth: 3}])
        with self.assertWarnsRegex(UserWarning, "num_blocks.*one selectable range value: 2"):
            search = self.search(choices(BLOCK, {"window_size": 4, "num_blocks": 2}),
                                 grid(BLOCK + ".num_blocks", 1, 2))
        self.assertEqual(self.complete(search)[1][BLOCK + ".num_blocks"], 2)
        with self.assertRaisesRegex(ValueError, "windowed attention requires at least two blocks"):
            self.search(choices(BLOCK, {"num_blocks": 1}), grid(BLOCK + ".window_size", 1, 10**12))
