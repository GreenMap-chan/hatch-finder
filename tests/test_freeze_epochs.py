import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from pydantic import ValidationError

from hatchfinder import Config, Train, load_config
from hatchfinder.config import TransformerSettings
from hatchfinder.freezing import FreezeSchedule


class FreezeEpochTests(unittest.TestCase):
    def test_settings_and_invalid_module_paths(self):
        self.assertEqual(Config().training.freeze_epochs, {})
        for value in (-1, float("nan"), float("inf"), True, "0.5"):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                Config(training={"freeze_epochs": {"hatch_encoder": value}})

        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout())
        for path, error in (("drawing_encoder", "unknown module"), ("1", "no trainable parameters")):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, error):
                FreezeSchedule(model, {path: 1})
        schedule = FreezeSchedule(model, {"0": 1})
        with self.assertRaisesRegex(ValueError, "all model parameters"):
            schedule.update(0, 0, 1, lambda message: None)
        schedule.update(1, 0, 1, lambda message: None)
        self.assertTrue(model[0].weight.requires_grad)

    def test_nested_rules_and_resume_across_fractional_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tile = Image.new("RGB", (16, 16), "white")
            for x in range(0, 16, 4):
                tile.paste("black", (x, 0, x + 1, 16))
            tile.save(root / "tile.png")
            Image.new("L", tile.size, 255).save(root / "window.png")
            for split, count in (("train", 7), ("valid", 1)):
                (root / split).mkdir()
                row = dict(drawing="tile.png", hatch="tile.png", target="tile.png", search_mask="window.png")
                (root / split / "manifest.jsonl").write_text(
                    "".join(json.dumps(dict(row, id=str(i))) + "\n" for i in range(count)), encoding="utf-8"
                )
            config = load_config(Path(__file__).resolve().parents[1] / "examples" / "smoke_test.yaml")
            config.model.hatch_transformers = [TransformerSettings(level=2, num_heads=2, dropout=.3, initial_gate=.5)]
            config.augmentation.enabled = False
            rules = {"hatch_encoder.blocks.0": 0, "hatch_encoder.transformers.2": .8, "hatch_encoder": .5}
            trainer = Train(config, dataset_path=root, output_path=root / "run", freeze_epochs=rules,
                            gradient_accumulation_steps=2, validation_interval=.25)
            modes, steps = self.observe(trainer, scores=[8, 7, 1, 2, 3])
            self.assertEqual(modes, [(True, False, False)] * 4 + [(True, True, False)] * 2 + [(True,) * 3])
            self.assertEqual(steps, [(1, 0, 0), (2, 0, 0), (3, 1, 0), (4, 2, 1)])

            best_path = trainer.output_path / "best.pt"
            best = torch.load(best_path, weights_only=True)
            self.assertEqual(best["epoch_progress"]["batches_completed"], 4)
            resumed = Train(checkpoint_path=best_path, output_path=root / "resume")
            self.assertEqual(resumed.config.training.freeze_epochs, rules)
            tail_modes, tail_steps = self.observe(resumed, scores=[1, 2, 3])
            self.assertEqual(tail_modes, modes[4:])
            self.assertEqual(tail_steps, steps[2:])
            for name, value in trainer.model.state_dict().items():
                self.assertTrue(torch.equal(value, resumed.model.state_dict()[name]), name)

            cleared = Train(checkpoint_path=best_path, output_path=root / "clear", freeze_epochs={})
            self.assertEqual(cleared.config.training.freeze_epochs, {})
            continued_modes, _ = self.observe(cleared, scores=[1, 2, 3])
            self.assertEqual(continued_modes, [(True,) * 3] * 3)

            fresh = Train(config, load_model_path=trainer.output_path / "last.pt", dataset_path=root,
                          output_path=root / "fresh", freeze_epochs=rules, gradient_accumulation_steps=2)
            self.assertEqual(self.observe(fresh, scores=[2, 1]), (modes, steps))

    def observe(self, trainer, scores):
        encoder = trainer.model.hatch_encoder
        first_block, second_block = encoder.blocks[:2]
        transformer = encoder.transformers["2"]
        dropout = transformer.transformer.layers[0].dropout
        weights = (first_block[0].weight, second_block[0].weight, transformer.gate)
        modes, steps = [], []
        prior_to_step = []
        forward = trainer.train_one_example
        validate = trainer.get_valid_loss
        scores = iter(scores)

        def batch(example):
            modes.append((first_block.training, encoder.training, dropout.training))
            self.assertEqual(modes[-1], tuple(weight.requires_grad for weight in weights))
            return forward(example)

        def validation(loader):
            _, bce, dice = validate(loader)
            return next(scores), bce, dice

        def before_step(optimizer, args, kwargs):
            prior_to_step[:] = [weight.detach().clone() for weight in weights]
            for weight in weights:
                self.assertEqual(weight.grad is not None, weight.requires_grad)
            # The first block still gets a gradient through the frozen modules above it.
            self.assertGreater(torch.count_nonzero(weights[0].grad).item(), 0)

        def after_step(optimizer, args, kwargs):
            steps.append(tuple(int(optimizer.state[w]["step"]) if w in optimizer.state else 0 for w in weights))
            for weight, before in zip(weights, prior_to_step):
                self.assertEqual(torch.equal(weight, before), not weight.requires_grad)

        with (
            trainer.optimizer.register_step_pre_hook(before_step),
            trainer.optimizer.register_step_post_hook(after_step),
            patch.object(trainer, "train_one_example", side_effect=batch),
            patch.object(trainer, "get_valid_loss", side_effect=validation),
        ):
            trainer.train()
        return modes, steps
