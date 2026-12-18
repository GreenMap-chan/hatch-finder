import csv
import io
import itertools
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml
import torch
from PIL import Image

from hatchfinder.config import load_config, RuntimeSettings
from hatchfinder.hatch_finder import HatchFinder
from hatchfinder.tune import _devices, _recover_reservations, _report, _signature, tune
from hatchfinder.tuning.files import read_json, write_json
from hatchfinder.tuning.search import Search, Trial
from hatchfinder.tuning.space import Parameter, SearchSpace, load_settings
from hatchfinder.tuning.worker import _TrialTrain, main as worker_main, run_trial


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

    def test_exact_parameter_preflight_uses_shapes_and_counts_frozen_modules(self):
        switch = "model.pixel_correlation.enabled"
        self.spec["parameters"] = [{"paths": [switch], "values": [False, True]}]
        _, space = self.setup_search()
        for enabled in (False, True):
            config = space.config({switch: enabled})
            config.training.freeze_epochs = {"hatch_encoder": 2}
            config.model = config.model.with_overrides({"transformers": [{"level": 2}]})
            actual = HatchFinder(config, device="cpu").get_model_size()
            config.runtime.device = "cuda"
            with patch.object(RuntimeSettings, "resolve_device", side_effect=AssertionError("attempted placement")):
                self.assertEqual(space.parameter_count(config), actual)
            config.training.learning_rate /= 2
            with patch("hatchfinder.tuning.space.HatchFinder", side_effect=AssertionError("recounted weights")):
                self.assertEqual(space.parameter_count(config), actual)

    def test_parameter_limit_validation_signature_and_dry_run(self):
        self.spec["devices"] = ["cpu"]
        search, space = self.setup_search()
        original = _signature(search.settings, space)
        self.spec["max_model_parameters"] = None
        search, space = self.setup_search()
        self.assertEqual(_signature(search.settings, space), original)
        for invalid in (0, -1, True, 10.5, "12"):
            self.spec["max_model_parameters"] = invalid
            with self.assertRaisesRegex(ValueError, "max_model_parameters"):
                self.setup_search()
        self.spec["max_model_parameters"] = 1
        search, space = self.setup_search()
        self.assertNotEqual(_signature(search.settings, space), original)
        with redirect_stdout(io.StringIO()) as output, patch("hatchfinder.tune._launch") as launch:
            self.assertEqual(tune(self.path, dry_run=True), [])
            launch.assert_not_called()
        self.assertIn("over limit", output.getvalue())
        self.assertFalse((self.root / "study").exists())

    def test_attempt_limit_default_validation_and_resume_signature(self):
        self.spec.update(devices=["cpu"], max_trials=32)
        search, space = self.setup_search()
        original = _signature(search.settings, space)
        self.assertEqual(search.settings.attempt_limit, 40)
        for field in ("max_trials", "max_attempts"):
            for invalid in (0, -1, True, 2.5, "5"):
                with patch.dict(self.spec, {field: invalid}), self.assertRaisesRegex(ValueError, field):
                    self.setup_search()
        for target, limit, effective in [(1, None, 2), (1, 7, 7), (None, 7, 7), (None, None, None)]:
            self.spec.update(max_trials=target, max_attempts=limit)
            search, space = self.setup_search()
            self.assertEqual(search.settings.attempt_limit, effective)
            self.assertEqual(_signature(search.settings, space), original)
            with redirect_stdout(io.StringIO()) as output:
                tune(self.path, dry_run=True)
            self.assertIn(f"max_trials={target or 'unlimited'}, max_attempts={effective or 'unlimited'}", output.getvalue())

    def test_unlimited_search_resumes_after_interrupt_and_exhausts_candidates(self):
        rates = [0.0003, 0.0004, 0.0005]
        self.spec.update(devices=["cpu"], algorithm="tpe", tpe={"startup_trials": 1},
                         max_trials=None, max_attempts=None, parameters=[{"paths": [LR], "values": rates}])
        self.setup_search()
        launched = []

        def launch(directory, device, mask):
            launched.append(int(directory.name))
            if launched == [0, 1]:
                return SimpleNamespace(stdin=io.BytesIO(), poll=lambda: None, terminate=lambda: None, wait=lambda timeout: 0)
            write_json(directory / "result.json", {"status": "completed", "best_valid_loss": 0.2, "best_epoch": 1})
            return SimpleNamespace(stdin=io.BytesIO(), poll=lambda: 0)

        with patch("hatchfinder.tune._launch", side_effect=launch):
            with patch("hatchfinder.tune.time.sleep", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                tune(self.path)
            saved = read_json(self.root / "study/study.json")["trials"]
            self.assertEqual([t["status"] for t in saved], ["completed", "pending"])

            self.spec["max_attempts"] = 2
            self.setup_search()
            with redirect_stdout(io.StringIO()) as output:
                tune(self.path)
            self.assertIn("2/unlimited completed, 2/2 started (max_attempts reached)", output.getvalue())
            self.assertEqual(launched, [0, 1, 1])

            self.spec["max_attempts"] = None
            self.setup_search()
            with redirect_stdout(io.StringIO()) as output:
                finished = tune(self.path)
            self.assertIn("3/unlimited completed, 3/unlimited started (no more candidates from the search)", output.getvalue())
            self.assertEqual({t.params[LR] for t in finished}, set(rates))
            self.assertEqual(tune(self.path), finished)
            self.assertEqual(launched, [0, 1, 1, 2])

    def test_limit_counts_architecture_inherited_from_weights(self):
        base_path = self.root / "base.yaml"
        config = load_config(base_path)
        config.model.matcher_channels = [64, 32]
        saved_model = HatchFinder(config, device="cpu")
        weights = self.root / "weights.pt"
        saved_model.save_weights(weights)
        base = yaml.safe_load(base_path.read_text())
        base["training"]["load_model_path"] = str(weights)
        base_path.write_text(yaml.safe_dump(base))
        _, space = self.setup_search()
        resolved = space.config(space.baseline)
        self.assertEqual(resolved.model.matcher_channels, [64, 32])
        self.assertEqual(space.parameter_count(resolved), saved_model.get_model_size())

    def test_size_cap_skips_baseline_allows_exact_limit_and_preserves_budget_on_resume(self):
        width = "model.matcher_channels[0]"
        self.spec.update(parameters=[{"paths": [LR], "values": [0.0003, 0.0004]},
                                     {"paths": [width], "values": [8, 32]}],
                         max_trials=2, tpe={"startup_trials": 1})
        _, space = self.setup_search()
        limit = HatchFinder(space.config({width: 8}), device="cpu").get_model_size()
        for algorithm in ("coordinate", "random", "evolution", "tpe"):
            with self.subTest(algorithm=algorithm):
                root = self.root / algorithm
                self.spec.update(algorithm=algorithm, output_dir=str(root), max_model_parameters=limit)
                self.setup_search()

                def launch(directory, device, mask):
                    config = load_config(directory / "input.yaml")
                    self.assertEqual(config.model.matcher_channels[0], 8)
                    write_json(directory / "result.json", {"status": "completed", "best_valid_loss": 1.0, "best_epoch": 1})
                    return SimpleNamespace(stdin=io.BytesIO(), poll=lambda: 0)

                with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}), patch("torch.cuda.device_count", return_value=2), \
                        patch("hatchfinder.tune._launch", side_effect=launch) as worker:
                    result = tune(self.path)
                    self.assertEqual([t.status for t in result], ["over_limit", "completed", "completed"])
                    self.assertEqual([t.model_parameters for t in result[1:]], [limit, limit])
                    self.assertGreater(result[0].model_parameters, limit)
                    self.assertIsNone(result[0].device)
                    self.assertFalse((root / "trials" / "0000").exists())
                    self.assertIn(result[1].device, (0, 1))
                    self.assertEqual(worker.call_count, 2)
                    self.assertEqual(tune(self.path), result)
                    self.assertEqual(worker.call_count, 2)
                with (root / "results.csv").open(newline="") as stream:
                    row = next(r for r in csv.DictReader(stream) if r["trial"] == "0")
                self.assertEqual(row["status"], "over_limit")
                self.assertEqual(int(row["model_parameters"]), result[0].model_parameters)
                self.assertIn(str(limit), row["error"])
                self.assertEqual(row["best_checkpoint"], "")

    def test_oversized_fixed_architecture_exhausts_with_continuous_training_settings(self):
        self.spec.update(devices=["cpu"], algorithm="random", max_model_parameters=1,
                         parameters=[{"paths": [LR], "range": {"min": 0.0001, "max": 0.001}}])
        self.setup_search()
        with patch("hatchfinder.tune._launch") as worker:
            result = tune(self.path)
            self.assertEqual([t.status for t in result], ["over_limit"])
            self.assertFalse((self.root / "study" / "trials").exists())
            self.assertEqual(tune(self.path), result)
            worker.assert_not_called()

    def test_continuous_architecture_falls_back_to_feasible_endpoint(self):
        path = self.root / "base.yaml"
        base = yaml.safe_load(path.read_text())
        base["model"]["levels"][2]["drawing"]["transformer"] = {"mlp_ratio": 4.0}
        path.write_text(yaml.safe_dump(base))
        ratio = "model.levels[2].drawing.transformer.mlp_ratio"
        self.spec.update(algorithm="random", parameters=[{"paths": [ratio], "range": {"min": 1.0, "max": 1000.0}}])
        search, space = self.setup_search()
        cap = space.parameter_count(space.config({ratio: 1.0}))
        history = []
        with patch.object(search, "_continuous_rejection_limit", 2):
            for _ in range(3):
                point = search.ask(history)
                count = space.parameter_count(space.config(point))
                if count <= cap:
                    break
                history.append(Trial(len(history), point, "over_limit", model_parameters=count))
            self.assertEqual(count, cap)
            self.assertEqual(point[ratio], 1.0)
            history.append(Trial(len(history), point, "over_limit", model_parameters=count))
            high = search.ask(history)
            self.assertEqual(high[ratio], 1000.0)
            history.append(Trial(len(history), high, "over_limit", model_parameters=space.parameter_count(space.config(high))))
            with self.assertWarnsRegex(UserWarning, "within the parameter cap"):
                self.assertIsNone(search.ask(history))

    def test_worker_oom_is_recorded_and_next_trial_runs(self):
        self.spec.update(devices=["cpu"], algorithm="random", max_trials=2, max_attempts=3,
                         parameters=[{"paths": [LR], "values": [0.0003, 0.0004, 0.0005, 0.0006]}])
        self.setup_search()
        message = "CUDA out of memory. Tried to allocate 512 MiB"

        def launch(directory, device, mask):
            with patch("sys.argv", ["worker", str(directory), "cuda"]), \
                    patch("hatchfinder.tuning.worker.threading.Thread"), \
                    (directory / "worker.log").open("w") as log, redirect_stderr(log):
                worker_main()
            return SimpleNamespace(stdin=io.BytesIO(), poll=lambda: 0)

        success = {"status": "completed", "best_valid_loss": 0.2, "best_epoch": 1}
        outcomes = [torch.cuda.OutOfMemoryError(message), success, success]
        with patch("hatchfinder.tuning.worker.run_trial", side_effect=outcomes) as train, \
                patch("hatchfinder.tune._launch", side_effect=launch):
            result = tune(self.path)
            self.assertEqual([t.status for t in result], ["failed", "completed", "completed"])
            self.assertIn(message, result[0].error)
            self.assertEqual(len({t.params[LR] for t in result}), 3)
            self.assertEqual(tune(self.path), result)
            self.assertEqual(train.call_count, 3)
        root = self.root / "study"
        with (root / "results.csv").open(newline="") as stream:
            row = next(r for r in csv.DictReader(stream) if r["status"] == "failed")
        self.assertEqual(row["error"], result[0].error)
        self.assertEqual(float(row["elapsed_seconds"]), result[0].elapsed_seconds)
        self.assertEqual(read_json(root / "study.json")["trials"][0]["elapsed_seconds"], result[0].elapsed_seconds)
        self.assertIn(message, (root / "trials/0000/worker.log").read_text())

    def test_two_devices_observe_attempt_limit_even_when_every_trial_fails(self):
        self.spec.update(algorithm="random", max_trials=2, max_attempts=3,
                         parameters=[{"paths": [LR], "range": {"min": 0.0001, "max": 0.001}}])
        self.setup_search()
        failed = {"status": "failed", "error": "CUDA out of memory"}
        success = {"status": "completed", "best_valid_loss": 0.2, "best_epoch": 1}

        def launch(directory, device, mask):
            write_json(directory / "result.json", failed if int(directory.name) < 3 else success)
            return SimpleNamespace(stdin=io.BytesIO(), poll=lambda: 0)

        with patch("hatchfinder.tune._devices", return_value={0: "0", 1: "1"}), \
                patch("hatchfinder.tune._launch", side_effect=launch) as worker:
            with redirect_stdout(io.StringIO()) as output:
                result = tune(self.path)
            self.assertIn("0/2 completed, 3/3 started (max_attempts reached)", output.getvalue())
            self.assertEqual([t.status for t in result], ["failed"] * 3)
            self.assertEqual({t.device for t in result}, {0, 1})
            self.assertEqual(tune(self.path), result)
            self.assertEqual(worker.call_count, 3)
            self.spec["max_attempts"] = 2
            self.setup_search()
            with self.assertRaisesRegex(ValueError, "max_attempts"):
                tune(self.path)
            self.spec.update(max_attempts=10, max_trials=1)
            self.setup_search()
            with redirect_stdout(io.StringIO()) as output:
                tune(self.path)
            self.assertIn("1/1 completed, 4/10 started (max_trials reached)", output.getvalue())
            self.assertEqual(worker.call_count, 4)  # Only one result slot was open on two idle GPUs.
            self.spec["max_trials"] = 2
            self.setup_search()
            with redirect_stdout(io.StringIO()) as output:
                result = tune(self.path)
            self.assertIn("2/2 completed, 5/10 started (max_trials reached)", output.getvalue())
            self.assertEqual([t.status for t in result], ["failed"] * 3 + ["completed"] * 2)
            self.assertEqual(len({t.params[LR] for t in result}), worker.call_count)
            self.assertEqual(worker.call_count, 5)

    def test_interrupted_trial_resumes_at_attempt_limit_without_charging_downtime(self):
        self.spec.update(devices=["cpu"], max_trials=1, max_attempts=1)
        search, space = self.setup_search()
        study = self.root / "study"
        folder = study / "trials" / "0000"
        folder.mkdir(parents=True)
        log = folder / "worker.log"
        log.touch()
        start = 1_700_000_000
        os.utime(log, (start + 5, start + 5))
        write_json(study / "study.json", {"signature": _signature(search.settings, space), "trials": [{
            "number": 0, "params": space.baseline, "status": "running", "device": 0,
            "started_at": start, "elapsed_seconds": 2.0,
        }]})

        def launch(directory, device, mask):
            self.assertEqual(directory, folder)
            self.assertEqual(read_json(study / "study.json")["trials"][0]["elapsed_seconds"], 7.0)
            write_json(directory / "result.json", {"status": "completed", "best_valid_loss": 0.3, "best_epoch": 1})
            return SimpleNamespace(stdin=io.BytesIO(), poll=lambda: 0)

        with patch("hatchfinder.tune._launch", side_effect=launch) as worker:
            result = tune(self.path)
            self.assertEqual([t.status for t in result], ["completed"])
            self.assertGreaterEqual(result[0].elapsed_seconds, 7)
            self.assertIsNone(result[0].started_at)
            # Loading an older finished study preserves results without inventing timings.
            state = read_json(study / "study.json")
            for key in ("elapsed_seconds", "started_at"):
                del state["trials"][0][key]
            write_json(study / "study.json", state)
            self.assertIsNone(tune(self.path)[0].elapsed_seconds)
            worker.assert_called_once()

    def test_continuous_candidates_rejected_before_launch_use_neither_budget(self):
        self.spec.update(devices=["cpu"], algorithm="random", max_trials=1, max_attempts=1,
                         parameters=[{"paths": [LR], "range": {"min": 0.0001, "max": 0.001}}])
        self.setup_search()
        with patch.object(Search, "_continuous_rejection_limit", 2), \
                patch("hatchfinder.tune._launch", side_effect=OSError("cannot start worker")), \
                self.assertWarnsRegex(UserWarning, "could be started"):
            trials = tune(self.path)
        self.assertEqual(len(trials), 4)  # Two random draws and both domain endpoints.
        self.assertFalse(any(t.counts_as_attempt or t.counts_towards_budget for t in trials))
        self.assertTrue(all(t.elapsed_seconds is None for t in trials))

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

    def test_integer_range_without_step_matches_explicit_grid_for_all_algorithms(self):
        path = "training.warmup_epochs"
        for algorithm in ("coordinate", "random", "evolution", "tpe"):
            with self.subTest(algorithm=algorithm):
                domain = {"min": 0, "max": 2}
                self.spec.update(algorithm=algorithm, parameters=[{"paths": [path], "range": domain}],
                                 evolution={"population_size": 2}, tpe={"startup_trials": 1})
                search, space = self.setup_search()
                trials = []
                for i in range(3):
                    point = search.ask(trials)
                    self.assertIs(type(point[path]), int)
                    self.assertEqual(space.config(point).training.warmup_epochs, point[path])
                    trials.append(Trial(i, point, "completed", best_valid_loss=1.0))
                self.assertEqual({t.params[path] for t in trials}, {0, 1, 2})
                self.assertIsNone(search.ask(trials))
                domain["step"] = 1
                explicit, other = self.setup_search()
                self.assertEqual(_signature(search.settings, space), _signature(explicit.settings, other))

    def test_step_inference_uses_numeric_field_schema_and_respects_linked_paths(self):
        floating = "model.levels[1].drawing.transformer.mlp_ratio"
        optional_int = "model.levels[1].drawing.transformer.window_size"
        domain = {"min": 2, "max": 4}
        self.spec.update(algorithm="tpe", parameters=[
            {"paths": [path], "range": domain} for path in (floating, optional_int, "data.imgsz")
        ] + [{"paths": ["model.matcher_channels[0]"], "range": {"min": 16, "max": 48, "step": 16}}])
        _, space = self.setup_search()
        ratio, window, size, channels = space.parameters
        self.assertIsNone(ratio.size)
        self.assertEqual(ratio.encode(2.7), 2.7)
        for parameter in (window, size):
            self.assertEqual([parameter.at(i) for i in range(parameter.size)], [2, 3, 4])
        self.assertEqual([channels.at(i) for i in range(channels.size)], [16, 32, 48])
        for paths in ([floating, optional_int], [optional_int, floating]):
            self.spec.update(algorithm="coordinate", parameters=[{"paths": paths, "range": domain}])
            _, linked = self.setup_search()
            self.assertEqual(linked.parameters[0].size, 3)

    def test_integer_range_without_step_requires_integer_bounds_and_linear_scale(self):
        path = "training.warmup_epochs"
        for domain, message in [
            ({"min": 0.5, "max": 2}, "integer min and max"),
            ({"min": 1, "max": 2.5}, "integer min and max"),
            ({"min": 1, "max": 4, "scale": "log"}, "logarithmically spaced integers"),
        ]:
            with self.subTest(domain=domain):
                self.spec.update(algorithm="tpe", parameters=[{"paths": [path], "range": domain}])
                with self.assertRaisesRegex(ValueError, f"{path}: .*{message}"):
                    self.setup_search()

    def test_pixel_maps_only_tuned_with_active_head_and_required_for_batch_limit(self):
        switch = "model.pixel_correlation.enabled"
        maps = "model.pixel_correlation.compute_maps"
        self.spec["parameters"] = [{"paths": [p], "values": [False, True]} for p in (maps, switch)]
        _, space = self.setup_search()
        self.assertEqual(space.project({switch: False, maps: True}), {switch: False})
        self.assertEqual(space.project({switch: True}), {switch: True, maps: True})

        base_path = self.root / "base.yaml"
        base = load_config(base_path)
        base.model.pixel_correlation.enabled = True
        weights = self.root / "weights.pt"
        HatchFinder(base).save_weights(weights)
        base.training.load_model_path = weights
        base.training.batch_size = 2
        base_path.write_text(yaml.safe_dump(base.model_dump(mode="json")))
        self.spec["parameters"] = [{"paths": [maps], "values": [False, True]}]
        _, space = self.setup_search()
        pixel = space.config({maps: False}).model.pixel_correlation
        self.assertTrue(pixel.enabled)
        self.assertFalse(pixel.compute_maps)
        with self.assertRaisesRegex(ValueError, "batch_size=1"):
            space.config({maps: True})

    def test_legacy_pixel_section_trials_and_study_can_resume(self):
        path = "model.pixel_correlation"
        self.spec["parameters"] = [{"paths": [path], "values": [{"enabled": False}, {"enabled": True}]}]
        search, space = self.setup_search()
        signature = _signature(search.settings, space)
        current = search.settings.parameters[0].values[1]
        old = {k: v for k, v in current.items() if k != "compute_maps"}
        self.assertEqual(search._encoded({path: old}), {path: 1})
        self.assertEqual(space.key({path: old}), space.key({path: current}))
        self.assertNotEqual(space.key({path: old}), space.key({path: {**old, "compute_maps": False}}))
        del space.legacy_base["pixel_correlation"]["compute_maps"]
        for value in search.settings.parameters[0].values:
            del value["compute_maps"]
        self.assertEqual(signature, _signature(search.settings, space))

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

        failed = Trial(0, {switch: False, width: 16}, "failed", device=0, error="CUDA out of memory")
        duplicate = Trial(1, {switch: False, width: 32}, "pending")
        _recover_reservations(self.root, space, [failed, duplicate])
        self.assertEqual((duplicate.status, duplicate.duplicate_of), ("skipped", failed.number))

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
        base["model"] = load_config(base_file).model.as_legacy_dict()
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
            ("runtime.enable_cudnn_sdp", {"range": {"min": 0, "max": 1}}),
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
        self.spec.update(algorithm="random", max_trials=3, max_attempts=3)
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
            self.spec["max_attempts"] = 4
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
