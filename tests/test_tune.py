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

from hatchfinder.tune import _devices, _signature, tune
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
