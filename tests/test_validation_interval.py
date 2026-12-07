import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from pydantic import ValidationError

from hatchfinder import Config, Train, load_config
from hatchfinder.train import _intermediate_validation_batches


class ValidationIntervalTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        Image.new("RGB", (16, 16), "white").save(self.root / "tile.png")
        for split, count in (("train", 7), ("valid", 1)):
            (self.root / split).mkdir()
            row = dict.fromkeys(("drawing", "hatch", "search_mask", "target"), "tile.png")
            (self.root / split / "manifest.jsonl").write_text(
                "".join(json.dumps(dict(row, id=str(i))) + "\n" for i in range(count)), encoding="utf-8"
            )
        self.config = load_config(Path(__file__).resolve().parents[1] / "examples" / "smoke_test.yaml")
        self.config.output.directory = self.root / "run"
        self.config.data.dataset = self.root
        self.config.training.gradient_accumulation_steps = 2
        self.config.augmentation.enabled = False

    def test_schedule(self):
        self.assertEqual(Config().training.validation_interval, 1)
        for bad in (0, -1, 1.1, float("nan"), float("inf"), True):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                Config(training={"validation_interval": bad})
        for size, accum, interval, expected in (
            (7, 2, 1, set()), (7, 2, .5, {4}), (8, 2, .25, {2, 4, 6}),
            (10, 1, .3, {3, 6, 9}), (100, 1, .07, set(range(7, 100, 7))),
            (5, 2, 1e-300, {2, 4}), (3, 16, .25, set()),
        ):
            with self.subTest(size=size, accum=accum, interval=interval):
                self.assertEqual(_intermediate_validation_batches(size, accum, interval), expected)

    def observe_training(self, trainer, scores):
        seen, checks = [], []
        scores = iter(scores)
        normal_loss = trainer.train_one_example
        normal_validation = trainer.get_valid_loss

        def train_batch(batch):
            self.assertTrue(trainer.model.training)
            seen.extend(batch["sample_ids"])
            loss, bce, dice = normal_loss(batch)
            return loss * torch.rand(()), bce, dice

        def validate(loader):
            checks.append(trainer.scheduler.last_epoch)
            self.assertTrue(all(p.grad is None for p in trainer.model.parameters()))
            _, bce, dice = normal_validation(loader)
            return next(scores), bce, dice

        with patch.object(trainer, "train_one_example", side_effect=train_batch), \
             patch.object(trainer, "get_valid_loss", side_effect=validate):
            trainer.train()
        return seen, checks

    def test_bad_initial_sample_is_identified_and_first_finite_pass_becomes_best(self):
        manifest = self.root / "valid" / "manifest.jsonl"
        row = json.loads(manifest.read_text())
        manifest.write_text("\n".join(json.dumps(dict(row, id=s)) for s in ("ok", "problem-17")))
        trainer = Train(self.config)
        normal_loss = trainer.model.get_example_loss
        # A bad auxiliary metric invalidates the entire pass, even with finite total loss.
        validation = iter(((0.1, 0.1, 0), (0.1, float("nan"), 0), (0.5, 0.2, 0.3), (0.75, 0.25, 0.5)))
        best_path = trainer.output_path / "best.pt"

        def loss(*args):
            if trainer.model.training:
                self.assertFalse(best_path.exists())
                return normal_loss(*args)
            return tuple(torch.tensor(v) for v in next(validation))

        with patch.object(trainer.model, "get_example_loss", side_effect=loss):
            trainer.train()
        best = torch.load(best_path, weights_only=True)
        self.assertEqual((best["epoch"], best["best_metric"]), (0, .625))
        log = (trainer.output_path / "log.txt").read_text(encoding="utf-8")
        diagnostic = next(line for line in log.splitlines() if "validation skipped" in line)
        self.assertIn("problem-17", diagnostic)
        self.assertIn("BCE=nan", diagnostic)
        self.assertNotIn("'ok'", diagnostic)

    def test_invalid_checks_do_not_use_patience_or_overwrite_a_mid_epoch_best(self):
        trainer = Train(self.config, epochs=2, patience=1, validation_interval=.5)
        self.observe_training(trainer, [1, float("nan"), float("inf"), .5, float("-inf")])
        best = torch.load(trainer.output_path / "best.pt", weights_only=True)
        self.assertEqual((best["best_metric"], best["epoch"]), (.5, 1))
        self.assertEqual(best["epoch_progress"]["batches_completed"], 4)
        last = torch.load(trainer.output_path / "last.pt", weights_only=True)
        self.assertEqual((last["best_metric"], last["patience_counter"]), (.5, 0))

    def test_all_invalid_passes_save_only_a_resumable_last(self):
        trainer = Train(self.config)
        with patch.object(trainer, "get_valid_loss", return_value=(float("nan"), 0., 0.)):
            trainer.train()
        self.assertFalse((trainer.output_path / "best.pt").exists())
        last_path = trainer.output_path / "last.pt"
        last = torch.load(last_path, weights_only=True)
        self.assertIsNone(last["best_metric"])
        self.assertEqual(last["patience_counter"], 0)
        resumed = Train(checkpoint_path=last_path, epochs=2)
        self.observe_training(resumed, [float("inf"), .25])
        best = torch.load(resumed.output_path / "best.pt", weights_only=True)
        self.assertEqual((best["epoch"], best["best_metric"]), (1, .25))

    def test_resume_recovers_poisoned_best_score_and_patience(self):
        trainer = Train(self.config)
        scheduler = trainer.create_scheduler(4, 0)
        last_path = trainer.output_path / "last.pt"
        best_path = trainer.output_path / "best.pt"
        for path, epoch in ((best_path, -1), (last_path, 0)):
            trainer.model.save_checkpoint(trainer.optimizer, scheduler, epoch, float("nan"), 9, path)
        resumed = Train(checkpoint_path=last_path, epochs=2)
        self.observe_training(resumed, [.25, .75])
        best = torch.load(best_path, weights_only=True)
        self.assertEqual((best["epoch"], best["best_metric"]), (0, .25))
        self.assertEqual(torch.load(last_path, weights_only=True)["patience_counter"], 1)

    def test_resume_with_invalid_validation_preserves_existing_best_in_new_output(self):
        trainer = Train(self.config)
        self.observe_training(trainer, [.25, .75])
        best_path = trainer.output_path / "best.pt"
        resumed = Train(checkpoint_path=trainer.output_path / "last.pt", output_path=self.root / "resumed", epochs=2)
        self.observe_training(resumed, [float("nan"), float("inf")])
        self.assertEqual((resumed.output_path / "best.pt").read_bytes(), best_path.read_bytes())
        last = torch.load(resumed.output_path / "last.pt", weights_only=True)
        self.assertEqual((last["best_metric"], last["patience_counter"]), (.25, 1))

    def test_mid_epoch_best_resumes_the_remainder_with_correct_updates_and_weights(self):
        trainer = Train(self.config, validation_interval=.5)
        seen, checks = self.observe_training(trainer, [5, 1, 2])
        self.assertEqual(checks, [0, 2, 4])
        best_path = trainer.output_path / "best.pt"
        best = torch.load(best_path, weights_only=True)
        self.assertEqual(best["best_metric"], 1)
        self.assertEqual(best["epoch_progress"]["batches_completed"], 4)
        last = torch.load(trainer.output_path / "last.pt", weights_only=True)
        self.assertIsNone(last["epoch_progress"])
        self.assertEqual(last["patience_counter"], 0)
        self.assertEqual(last["best_metric"], 1)
        self.assertIn("batch 4/7", (trainer.output_path / "log.txt").read_text(encoding="utf-8"))

        resumed = Train(checkpoint_path=best_path, output_path=self.root / "resumed")
        self.assertEqual(resumed.config.training.validation_interval, .5)
        tail, checks = self.observe_training(resumed, [1, 2])
        self.assertEqual(tail, seen[4:])
        self.assertEqual(checks, [2, 4])
        resumed_last = torch.load(resumed.output_path / "last.pt", weights_only=True)
        self.assertEqual(resumed_last["patience_counter"], 0)
        for name, weight in last["model_state_dict"].items():
            self.assertTrue(torch.equal(weight, resumed_last["model_state_dict"][name]), name)

        changed = Train(checkpoint_path=best_path, output_path=self.root / "changed", validation_interval=.25)
        self.assertEqual(self.observe_training(changed, [1, 2, 3])[1], [2, 3, 4])

    def test_extra_checks_keep_epoch_patience_and_training_rng(self):
        midway = Train(self.config, epochs=4, patience=2, validation_interval=.5)
        seen, checks = self.observe_training(midway, [1] * 5)
        self.assertEqual(checks, [0, 2, 4, 6, 8])
        regular = Train(self.config, epochs=4, patience=2)
        self.assertEqual(self.observe_training(regular, [1] * 3), (seen, [0, 4, 8]))
        for actual, expected in zip(midway.model.parameters(), regular.model.parameters()):
            self.assertTrue(torch.equal(actual, expected))
