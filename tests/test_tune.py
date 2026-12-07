import csv
import io
import itertools
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
import torch
from PIL import Image

from hatchfinder.tune import _devices, _recover_reservations, _report, _signature, tune
from hatchfinder.tuning.files import read_json, write_json
from hatchfinder.tuning.search import Search, Trial
from hatchfinder.tuning.space import Parameter, SearchSpace, load_settings
from hatchfinder.tuning.worker import _TrialTrain, run_trial


ROOT = Path(__file__).resolve().parents[1]
LR = "training.learning_rate"
FREEZE = ["training.freeze_epochs.drawing_encoder", "training.freeze_epochs.hatch_encoder"]


class TuneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        base = yaml.safe_load((ROOT / "examples/smoke_test.yaml").read_text())
        base["data"]["dataset"] = str(ROOT / "examples/sample_dataset")
        base["training"].update(learning_rate=0.0004, epochs=4)
        (self.root / "base.yaml").write_text(yaml.safe_dump(base))
        self.path = self.root / "search.yaml"
        self.spec = {
            "base_config": "./base.yaml", "output_dir": "./study", "algorithm": "coordinate",
            "devices": [0, 1], "seed": 3, "max_trials": 12,
            "parameters": [{"paths": [LR], "values": [0.0003, 0.0004]},
                           {"paths": FREEZE, "values": [0, 1]}],
        }

    def setup_search(self):
        self.path.write_bytes(("# original\r\n" + yaml.safe_dump({"tune": self.spec}, sort_keys=False)).encode())
        settings, _ = load_settings(self.path)
        space = SearchSpace(settings)
        return Search(settings, space), space

    def test_coordinate_waits_for_axis_and_revisits_first_after_improvement(self):
        search, _ = self.setup_search()
        trials = []
        for expected, loss in [((0.0004, 0), 0.4), ((0.0003, 0), 0.3),
                               ((0.0003, 1), 0.2), ((0.0004, 1), 0.1)]:
            point = search.ask(trials)
            self.assertEqual((point[LR], point[FREEZE[0]]), expected)
            self.assertEqual(point[FREEZE[0]], point[FREEZE[1]])
            trial = Trial(len(trials), point, status="running")
            trials.append(trial)
            if len(trials) > 1:
                self.assertIsNone(search.ask(trials))
            trial.status, trial.best_valid_loss = "completed", loss
        self.assertIsNone(search.ask(trials))

    def test_exact_grid_and_exhaustion_for_random_and_evolution(self):
        p = Parameter(paths=[LR], range={"min": 0.0002, "max": 0.00052, "step": 0.00005})
        self.assertEqual(p.size, 7)
        self.assertEqual(p.at(6), 0.0005)
        self.assertEqual(p.index(0.00035), 3)
        self.assertIsNone(p.index(0.00052))
        for algo in ("evolution", "random"):
            self.spec.update(algorithm=algo, evolution={"population_size": 2})
            search, _ = self.setup_search()
            trials = []
            while (point := search.ask(trials)) is not None:
                self.assertNotIn(point, [t.params for t in trials])
                trials.append(Trial(len(trials), point, status="completed", best_valid_loss=point[LR]))
            self.assertEqual(len(trials), 4)

    def test_continuous_search_and_pending_reservations(self):
        for algo in ("random", "evolution", "tpe"):
            with self.subTest(algo=algo):
                self.spec.update(algorithm=algo, tpe={"startup_trials": 1}, evolution={"population_size": 2})
                self.spec["parameters"][0] = {"paths": [LR], "range": {"min": 0.0001, "max": 0.001, "scale": "log"}}
                search, _ = self.setup_search()
                trials = []
                for i in range(10):
                    point = search.ask(trials)
                    self.assertTrue(0.0001 <= point[LR] <= 0.001)
                    self.assertNotIn(point, [t.params for t in trials])
                    trials.append(Trial(i, point, status="completed", best_valid_loss=abs(point[LR] - 0.00025)))
                trials[-1].status, trials[-1].best_valid_loss = "running", None
                self.assertNotIn(search.ask(trials), [t.params for t in trials])

    def test_pixel_switch_collapses_off_trials_for_every_algorithm(self):
        switch = "model.pixel_correlation.enabled"
        width = "model.pixel_correlation.hidden_channels"
        self.spec["parameters"] = [{"paths": [width], "values": [16, 32, 64]},
                                   {"paths": [switch], "values": [False, True]}]
        for algo in ("coordinate", "random", "evolution", "tpe"):
            with self.subTest(algo=algo):
                self.spec.update(algorithm=algo, tpe={"startup_trials": 1}, evolution={"population_size": 2})
                search, space = self.setup_search()
                self.assertEqual(search.ask([]), {switch: False})
                # Resume a study that stored widths even for the disabled branch.
                old = [Trial(0, {switch: False, width: 999}, "completed", best_valid_loss=2.0)]
                self.assertEqual(search._encoded(old[0].params), {switch: 0})
                trials = old.copy()
                while len(trials) < 6:
                    point = search.ask(trials)
                    if point is None:
                        break
                    self.assertIs(point[switch], True)
                    self.assertEqual(space.config(point).model.pixel_correlation.hidden_channels, point[width])
                    trials.append(Trial(len(trials), point, "running"))
                    self.assertNotEqual(search.ask(trials), point)
                    trials[-1].status, trials[-1].best_valid_loss = "completed", 1.0 / point[width]
                self.assertEqual(sorted(t.params[width] for t in trials[1:]), [16, 32, 64])
                self.assertIsNone(search.ask(trials))
                _report(self.root, space, trials)
                with (self.root / "results.csv").open(newline="") as stream:
                    rows = {r["trial"]: r for r in csv.DictReader(stream)}
                self.assertEqual(rows["0"][width], "")

    def test_resume_reuses_legacy_reservations_before_allocating_another_gpu(self):
        switch, width = ("model.pixel_correlation." + field for field in ("enabled", "hidden_channels"))
        self.spec.update(algorithm="random", parameters=[{"paths": [switch], "values": [False, True]},
                                                          {"paths": [width], "values": [16, 32, 64]}])
        search, space = self.setup_search()
        trials = [Trial(0, {switch: False, width: 16}), Trial(1, {switch: False, width: 32}, "running"),
                  Trial(2, {switch: True, width: 16}, "completed", best_valid_loss=0.5),
                  Trial(3, {switch: True, width: 16})]
        folder = self.root / "trials" / "0001"
        folder.mkdir(parents=True)
        (folder / "last.pt").touch()
        _recover_reservations(self.root, space, trials)
        self.assertEqual([(t.status, t.duplicate_of) for t in trials], [
            ("skipped", 1), ("pending", None), ("completed", None), ("skipped", 2)])
        self.assertTrue((folder / "last.pt").exists())
        self.assertEqual(sum(t.status != "skipped" for t in trials), 2)
        for _ in range(2):
            point = search.ask(trials)
            self.assertTrue(point[switch])
            self.assertNotEqual(point[width], 16)
            trials.append(Trial(len(trials), point, "running"))
        self.assertIsNone(search.ask(trials))

    def test_fixed_disabled_branch_exhausts_even_with_continuous_or_huge_domain(self):
        path = "model.pixel_correlation.hidden_channels"
        multiplier = "training.pixel_correlation_lr_multiplier"
        self.spec["parameters"] = [{"paths": [path], "range": {"min": 1, "max": 10**12, "step": 1}}]
        for algo in ("coordinate", "random", "evolution", "tpe"):
            if algo != "coordinate":
                self.spec["parameters"] = [{"paths": [multiplier], "range": {"min": 0.1, "max": 2}}]
            self.spec.update(algorithm=algo, tpe={"startup_trials": 1})
            search, _ = self.setup_search()
            self.assertEqual(search.ask([]), {})
            for status in ("running", "completed"):
                loss = 1.0 if status == "completed" else None
                self.assertIsNone(search.ask([Trial(0, {}, status, best_valid_loss=loss)]))

    def test_empty_attention_lists_and_indexed_parameters(self):
        self.spec["algorithm"] = "random"
        for levels, field, choices in (
            ("model.hatch_transformers", "num_heads", [4, 8]),
            ("model.transformers", "mlp_ratio", [2.0, 4.0]),
            ("model.cross_attention.levels", "token_budget", [16, 36]),
        ):
            with self.subTest(levels=levels):
                child = levels + "[0]." + field
                self.spec["parameters"] = [{"paths": [child], "values": choices},
                                           {"paths": [levels], "values": [[], [{"level": 2}]]}]
                search, space = self.setup_search()
                trials = []
                while (point := search.ask(trials)) is not None:
                    self.assertLess(len(trials), 3)
                    model = space.config(point).model
                    blocks = model.cross_attention.levels if levels.endswith(".levels") else getattr(model, levels.split(".")[1])
                    if blocks:
                        self.assertEqual(getattr(blocks[0], field), point[child])
                    else:
                        self.assertNotIn(child, point)
                    trials.append(Trial(len(trials), point, "running"))
                self.assertEqual(trials[0].params, {levels: []})
                self.assertEqual(sorted(t.params[child] for t in trials[1:]), choices)

    def test_nested_switches_neutralize_incompatible_inherited_defaults(self):
        base_file = self.root / "base.yaml"
        base = yaml.safe_load(base_file.read_text())
        base["model"]["cross_attention"] = {"levels": [{"level": 2}], "hatch_scales": [1.0, 2.0]}
        base["model"]["transformers"] = [{"level": 2, "num_blocks": 2, "window_size": 8, "global_downsample": 2}]
        base["training"]["pixel_correlation_lr_multiplier"] = 0.1
        base_file.write_text(yaml.safe_dump(base))
        window, stride = ("model.transformers[0]." + s for s in ("window_size", "global_downsample"))
        levels, scales = ("model.cross_attention." + s for s in ("levels", "hatch_scales"))
        self.spec["parameters"] = [{"paths": [stride], "values": [2, 4]}, {"paths": [window], "values": [None, 8]},
                                   {"paths": [scales], "values": [[1.0], [1.0, 2.0]]},
                                   {"paths": [levels], "values": [[], [{"level": 2}]]},
                                   {"paths": [LR], "values": [0.000004, 0.0004]}]
        _, space = self.setup_search()
        disabled = {window: None, levels: [], LR: 0.000004}
        self.assertEqual(space.project({**disabled, scales: [2.0], stride: 4}), disabled)
        config = space.config(disabled)
        self.assertEqual(config.model.cross_attention.hatch_scales, [1.0])
        self.assertIsNone(config.model.transformers[0].global_downsample)
        self.assertEqual(config.training.pixel_correlation_lr_multiplier, 1.0)
        self.assertEqual(space.config(space.baseline).model.cross_attention.hatch_scales, [1.0, 2.0])

    def test_global_and_per_image_augmentation_and_search_mask_switches(self):
        augment = "augmentation.enabled"
        hatch = "augmentation.hatch.enabled"
        blur = "augmentation.hatch.blur_probability"
        windows = "data.search_mask_generation.enabled"
        fraction = "data.search_mask_generation.negative_fraction"
        self.spec["parameters"] = [{"paths": [blur], "values": [0.2, 0.5]},
                                   {"paths": [fraction], "values": [0.1, 0.2]},
                                   *({"paths": [p], "values": [False, True]} for p in (hatch, augment, windows))]
        _, space = self.setup_search()
        self.assertEqual(space.project({augment: False, hatch: True, blur: 0.2, windows: False, fraction: 0.2}),
                         {augment: False, windows: False})
        point = space.project({augment: True, hatch: False, blur: 0.2, windows: True, fraction: 0.1})
        self.assertEqual(point, {augment: True, hatch: False, windows: True, fraction: 0.1})
        config = space.config(point)
        self.assertFalse(config.augmentation.for_branch("hatch").enabled)
        self.assertTrue(config.augmentation.for_branch("drawing").enabled)
        self.assertEqual(config.data.search_mask_generation.negative_fraction, 0.1)
        self.assertEqual(space.key({hatch: None}), space.key({hatch: True}))

    def test_linked_parameters_keep_active_paths_and_grouped_choices_deduplicate(self):
        hatch = "augmentation.hatch.blur_probability"
        drawing = "augmentation.drawing.blur_probability"
        base_file = self.root / "base.yaml"
        base = yaml.safe_load(base_file.read_text())
        base["augmentation"] = {"hatch": {"enabled": False}}
        base_file.write_text(yaml.safe_dump(base))
        pixel = "model.pixel_correlation"
        self.spec.update(algorithm="tpe", tpe={"startup_trials": 1}, parameters=[
            {"paths": [hatch, drawing], "values": [None, 0.25]},
            {"paths": [pixel], "values": [{"enabled": False, "hidden_channels": n} for n in (16, 32)]
                                        + [{"enabled": True}]},
        ])
        search, space = self.setup_search()
        trials = []
        while (point := search.ask(trials)) is not None:
            self.assertLess(len(trials), 4)
            self.assertNotIn(hatch, point)
            self.assertIn(drawing, point)
            config = space.config(point)
            if config.augmentation.drawing is not None:
                self.assertEqual(config.augmentation.drawing.blur_probability, point[drawing])
            self.assertIsNotNone(search._encoded(point))
            trials.append(Trial(len(trials), point, "completed", best_valid_loss=1.0))
        self.assertEqual(len(trials), 4)

    def test_baseline_outside_linked_domain_and_equivalent_yaml_values(self):
        base_file = self.root / "base.yaml"
        base = yaml.safe_load(base_file.read_text())
        base["training"]["freeze_epochs"] = {"drawing_encoder": 2}
        base_file.write_text(yaml.safe_dump(base))
        self.spec["algorithm"] = "random"
        search, space = self.setup_search()
        self.assertEqual([space.baseline[k] for k in FREEZE], [2, 0])
        trials = []
        while (point := search.ask(trials)) is not None:
            trials.append(Trial(len(trials), point, status="completed", best_valid_loss=0.1))
        self.assertEqual(len(trials), 5)  # Original settings plus four in-domain combinations.
        self.assertTrue(all(t.params[FREEZE[0]] == t.params[FREEZE[1]] for t in trials[1:]))
        self.spec["parameters"][0]["values"] = ["4e-4", 0.0004]
        with self.assertRaisesRegex(ValueError, "duplicate values"):
            self.setup_search()

    def test_nested_overrides_and_invalid_paths(self):
        self.spec["parameters"] = [
            {"paths": ["model.matcher_channels[0]"], "values": [16, 32]},
            {"paths": ["augmentation.hatch.blur_probability"], "values": [0.2, 0.5]},
            {"paths": FREEZE, "values": [0, 1]},
        ]
        _, space = self.setup_search()
        point = dict(space.baseline)
        point.update({"model.matcher_channels[0]": 16, "augmentation.hatch.blur_probability": 0.5})
        point.update(dict.fromkeys(FREEZE, 1))
        config = space.config(point)
        self.assertEqual(config.augmentation.hatch.blur_probability, 0.5)
        self.assertEqual(config.model.matcher_channels[0], 16)
        self.assertEqual(config.training.freeze_epochs, {"drawing_encoder": 1, "hatch_encoder": 1})
        for invalid in ("training.learnng_rate", "model.matcher_channels", "output.directory", "training.seed", "runtime.device"):
            with self.subTest(invalid=invalid):
                self.spec["parameters"].append({"paths": [invalid], "values": [1]})
                with self.assertRaises(ValueError):
                    self.setup_search()
                self.spec["parameters"].pop()
        self.spec["parameters"][0] = {"paths": [LR], "range": {"min": 0.0002, "max": 0.0004}}
        with self.assertRaisesRegex(ValueError, "coordinate"):
            self.setup_search()

    def test_cudnn_sdp_sweep_and_compatibility_with_existing_studies(self):
        path = "runtime.enable_cudnn_sdp"
        self.spec["parameters"] = [{"paths": [path], "values": [False, True]}]
        _, space = self.setup_search()
        for value in (False, True):
            self.assertIs(space.config({path: value}).runtime.enable_cudnn_sdp, value)
        settings, _ = load_settings(self.path)
        inherited = _signature(settings, space)
        self.assertEqual(space.base["runtime"], {"device": "cpu"})  # Historical snapshot.
        space.base["runtime"]["enable_cudnn_sdp"] = False
        self.assertNotEqual(_signature(settings, space), inherited)

    def test_domain_validation_and_parent_child_freeze_rules(self):
        for path, domain in [
            (LR, {"values": [-0.5]}),
            ("training.warmup_epochs", {"range": {"min": 0.5, "max": 2, "step": 0.5}}),
            ("model.matcher_channels[0]", {"values": ["wide"]}),
        ]:
            with self.subTest(path=path):
                self.spec["parameters"] = [{"paths": [path], **domain}]
                with self.assertRaisesRegex(ValueError, "invalid search value"):
                    self.setup_search()
        parent = "training.freeze_epochs.hatch_encoder"
        child = parent + ".blocks.0"
        self.spec["parameters"] = [{"paths": [path], "values": [0, 1]} for path in (parent, child)]
        _, space = self.setup_search()
        config = space.config({parent: 1, child: 0})
        self.assertEqual(config.training.freeze_epochs, {"hatch_encoder": 1, "hatch_encoder.blocks.0": 0})

    def test_mid_epoch_checkpoint_recovery_preserves_initial_loss_and_best(self):
        folder = self.root / "trial"
        folder.mkdir()
        base = yaml.safe_load((self.root / "base.yaml").read_text())
        dataset = self.root / "data"
        for split in ("train", "valid"):
            directory = dataset / split
            directory.mkdir(parents=True)
            Image.new("RGB", (24, 24), "white").save(directory / "drawing.png")
            Image.new("L", (24, 24), 255).save(directory / "mask.png")
            row = {"drawing": f"{split}/drawing.png", "hatch": f"{split}/drawing.png",
                   "search_mask": f"{split}/mask.png", "target": f"{split}/mask.png"}
            (directory / "manifest.jsonl").write_text((json.dumps(row) + "\n") * 2)
        base["data"]["dataset"] = str(dataset)
        base["training"].update(epochs=2, validation_interval=0.5, patience=8)
        base["augmentation"] = {"enabled": False}
        (folder / "input.yaml").write_text(yaml.safe_dump(base))
        normal_save = _TrialTrain._save_checkpoint

        def interrupt(trainer, scheduler, epoch, best_metric, patience, path, progress=None):
            normal_save(trainer, scheduler, epoch, best_metric, patience, path, progress)
            if epoch == 1 and path.name == "best.pt" and progress:
                raise KeyboardInterrupt

        with patch.object(_TrialTrain, "_save_checkpoint", interrupt), patch.object(
            _TrialTrain, "get_valid_loss", side_effect=[(n, 1., 1.) for n in (1., 0.9, 0.8, 0.6)]
        ), self.assertRaises(KeyboardInterrupt):
            run_trial(folder, "cpu")
        with patch.object(_TrialTrain, "get_valid_loss", side_effect=[(0.6, 1., 1.), (0.7, 1., 1.)]):
            result = run_trial(folder, "cpu")
        self.assertEqual(result, {"status": "completed", "initial_valid_loss": 1.,
                                  "best_valid_loss": 0.6, "best_epoch": 1.5})
        self.assertEqual(torch.load(folder / "last.pt", weights_only=True)["epoch"], 1)
        with patch.object(_TrialTrain, "train", side_effect=AssertionError("already finished")):
            self.assertEqual(run_trial(folder, "cpu"), result)

    def test_finite_initial_checkpoint_alone_cannot_win(self):
        folder = self.root / "trial"
        folder.mkdir()
        (folder / "input.yaml").write_bytes((self.root / "base.yaml").read_bytes())
        data = {"epoch": 3, "best_metric": 0.1, "patience_counter": 0}
        torch.save(data, folder / "last.pt")
        torch.save({**data, "epoch": -1}, folder / "best.pt")
        write_json(folder / "validation.json", {"initial_valid_loss": 0.1})
        with self.assertRaisesRegex(ValueError, "after training started"):
            run_trial(folder, "cpu")

    def test_multi_device_queue_snapshot_failures_and_resume(self):
        self.spec.update(algorithm="random", max_trials=3)
        self.setup_search()
        original = self.path.read_bytes()
        allocated, busy, peak = [], set(), []

        class FakeProcess:
            def __init__(self, directory, device):
                self.stdin, self.polls = io.BytesIO(), itertools.count()
                self.directory, self.device = directory, device

            def poll(self):
                if next(self.polls) == 0:
                    return None
                index = int(self.directory.name)
                if index == 1:
                    outcome = {"status": "failed", "error": "out of memory"}
                else:
                    outcome = {"status": "completed", "initial_valid_loss": 2.0,
                               "best_valid_loss": 1.0 / (index + 1), "best_epoch": 0.5}
                write_json(self.directory / "result.json", outcome)
                busy.remove(self.device)
                return 0

        def launch(directory, device, mask):
            self.assertNotIn(device, busy)
            self.assertEqual(mask, ["GPU-second", "GPU-first"][device])
            busy.add(device)
            allocated.append(int(directory.name))
            peak.append(len(busy))
            return FakeProcess(directory, device)

        env = {"CUDA_VISIBLE_DEVICES": "GPU-second,GPU-first"}
        with patch.dict(os.environ, env), patch("torch.cuda.device_count", return_value=2), \
                patch("hatchfinder.tune._launch", side_effect=launch), patch("hatchfinder.tune.time.sleep"):
            self.assertEqual(_devices([1]), {1: "GPU-first"})
            with self.assertRaisesRegex(ValueError, "sees 2"):
                _devices([2])
            result = tune(self.path)
            self.assertEqual((len(result), max(peak)), (3, 2))
            folder = self.root / "study"
            self.assertEqual((folder / "tune.yaml").read_bytes(), original)
            self.assertTrue((folder / "base_config.yaml").is_file())
            with (folder / "results.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["trial"] for r in rows], ["2", "0", "1"])
            self.assertEqual(rows[0]["best_epoch"], "0.5")
            self.assertEqual(rows[-1]["error"], "out of memory")
            winner = yaml.safe_load((folder / "best_config.yaml").read_text())
            self.assertEqual(winner["training"]["learning_rate"], result[2].params[LR])
            # Worker finished and committed its result just before the coordinator died.
            state = read_json(folder / "study.json")
            state["trials"][-1].update(status="running", best_valid_loss=None)
            write_json(folder / "study.json", state)
            self.spec["max_trials"] = 10
            self.setup_search()
            resumed = tune(self.path)
            self.assertEqual(allocated, [0, 1, 2, 3])
            self.assertEqual(len(resumed), 4)
            self.assertEqual((folder / "tune.yaml").read_bytes(), original)
            self.spec["parameters"][0]["values"].append(0.0005)
            self.setup_search()
            with self.assertRaisesRegex(ValueError, "changed"):
                tune(self.path)


if __name__ == "__main__":
    unittest.main()
