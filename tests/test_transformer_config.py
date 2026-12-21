import io
import unittest

import torch
from pydantic import ValidationError

from hatchfinder import HatchFinder
from hatchfinder.config import ModelSettings


class TransformerConfigTests(unittest.TestCase):
    def test_invalid_transformer_settings_are_rejected(self):
        cases = [
            {"level": -1},
            {"level": 3},
            {"num_head": 3},
            {"num_heads": 0},
            {"num_heads": 3},
            {"num_blocks": 0},
            {"downsample": 0},
            {"mlp_ratio": 0},
            {"mlp_ratio": 0.001},
            {"mlp_ratio": float("inf")},
            {"dropout": -0.1},
            {"dropout": 1.1},
            {"initial_gate": float("nan")},
        ]
        for settings in cases:
            with self.subTest(settings=settings), self.assertRaises(ValidationError):
                ModelSettings().with_overrides({"levels": [{}, {}, {"drawing": {"transformer": settings}}]})

    def test_indexed_lists_are_rejected(self):
        with self.assertRaises(ValidationError):
            ModelSettings(transformers=[{"level": 2}])

    def test_positional_encoding_channel_constraint(self):
        with self.assertRaisesRegex(ValidationError, "divisible by 4"):
            ModelSettings().with_overrides({
                "group_norm_groups_drawings": 2,
                "levels": [{}, {}, {"drawing": {"channels": 126, "transformer": {"num_heads": 2}}}],
            })

    def test_valid_transformer_settings(self):
        config = ModelSettings().with_overrides({"levels": [
            {"drawing": {"transformer": {}}}, {}, {"drawing": {"transformer": {}}},
        ]})
        self.assertEqual([i for i, stage in enumerate(config.levels) if stage.drawing.transformer], [0, 2])

    def test_hatch_transformer_settings_and_forward(self):
        with self.assertRaisesRegex(ValidationError, "hatch transformer channels"):
            ModelSettings().with_overrides({"levels": [{}, {}, {"hatch": {"transformer": {"num_heads": 3}}}]})
        config = ModelSettings().with_overrides({"levels": [{}, {}, {"hatch": {"transformer": {"downsample": 2}}}]})
        from hatchfinder.hatch_encoder import HatchEncoder
        features = HatchEncoder(config)(torch.rand(1, 3, 24, 40))
        self.assertEqual([tuple(x.shape[-2:]) for x in features], [(24, 40), (12, 20), (6, 10)])
        tiny = HatchEncoder(config)(torch.rand(1, 3, 3, 5))
        self.assertEqual(tuple(tiny[-1].shape[-2:]), (1, 2))


class CheckpointCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.model = HatchFinder(device="cpu")

    def checkpoint_buffer(self, model_config):
        config = self.model.config.model_dump(mode="json")
        config["model"] = model_config
        buffer = io.BytesIO()
        torch.save(
            {
                "config": config,
                "model_state_dict": self.model.state_dict(),
                "epoch": 4,
                "best_metric": 0.25,
                "patience_counter": 2,
            },
            buffer,
        )
        buffer.seek(0)
        return buffer

    def test_checkpoint_without_optional_transformer_fields_resumes(self):
        config = self.model.config.model.model_dump(exclude_none=True)
        with self.checkpoint_buffer(config) as buffer:
            result = self.model.load_checkpoint(None, None, buffer)
        self.assertEqual(result, (5, 0.25, 2))

    def test_current_checkpoint_resumes(self):
        config = self.model.config.model.model_dump(mode="json")
        with self.checkpoint_buffer(config) as buffer:
            result = self.model.load_checkpoint(None, None, buffer)
        self.assertEqual(result, (5, 0.25, 2))

    def test_different_architecture_is_still_rejected(self):
        config = self.model.config.model.model_dump(mode="json")
        config["levels"][2]["drawing"]["transformer"] = {}
        with self.checkpoint_buffer(config) as buffer:
            with self.assertRaisesRegex(ValueError, "does not match"):
                self.model.load_checkpoint(None, None, buffer)


if __name__ == "__main__":
    unittest.main()
