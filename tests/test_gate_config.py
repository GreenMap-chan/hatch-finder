import io
import unittest

import torch
from pydantic import ValidationError

from hatchfinder import HatchFinder
from hatchfinder.config import Config, ModelSettings


class GateConfigTests(unittest.TestCase):
    def config(self, depth):
        return {"levels": [
            {
                "drawing": {"channels": 8},
                "hatch": {"channels": 8, "pool_size": 2},
                "matching": {"dim": 8, "feature_dim": 8},
            }
            for _ in range(depth)
        ]}

    def test_explicit_levels_use_local_gate_defaults_without_mutating_input(self):
        for depth in (1, 3, 4):
            with self.subTest(depth=depth):
                data = self.config(depth)
                settings = ModelSettings.model_validate(data)
                self.assertEqual([stage.matching.initial_gate for stage in settings.levels], [0.01] * depth)
                self.assertEqual(data, self.config(depth))
        self.assertEqual([stage.matching.initial_gate for stage in ModelSettings().levels], [0.01, 0.01, 1.0])

    def test_explicit_gates_are_preserved_and_parallel_settings_rejected(self):
        data = self.config(4)
        for level in data["levels"]:
            level["matching"]["initial_gate"] = 0.3
        settings = ModelSettings(**data)
        self.assertEqual([level.matching.initial_gate for level in settings.levels], [0.3] * 4)
        for field in ("drawing_channels", "hatch_channels", "match_gate_initial_values"):
            with self.subTest(field=field), self.assertRaisesRegex(ValidationError, field):
                ModelSettings(**{field: [8, 8, 8]})

    def test_weights_and_checkpoint_preserve_trained_gates_and_output(self):
        data = self.config(4)
        original = HatchFinder(Config(model=ModelSettings(**data)), device="cpu").eval()
        with torch.no_grad():
            for gate in original.heatmap_decoder.match_gates.values():
                gate.fill_(0.42)
        drawing = torch.rand(1, 3, 32, 32)
        mask = torch.ones(1, 1, 32, 32)
        hatch = torch.rand(1, 3, 16, 16)
        with torch.inference_mode():
            expected = original(drawing, mask, hatch)
        for config_key, saved_config in (("model_config", data), ("config", {"model": data})):
            with self.subTest(format=config_key), io.BytesIO() as buffer:
                torch.save({
                    "format_version": 1,
                    config_key: saved_config,
                    "model_state_dict": original.state_dict(),
                    "epoch": 4,
                    "best_metric": 0.25,
                    "patience_counter": 2,
                }, buffer)
                buffer.seek(0)
                loaded = HatchFinder(load_model_path=buffer, device="cpu").eval()
                for key, value in original.state_dict().items():
                    torch.testing.assert_close(loaded.state_dict()[key], value, rtol=0, atol=0)
                with torch.inference_mode():
                    torch.testing.assert_close(loaded(drawing, mask, hatch), expected)
                if config_key == "config":
                    buffer.seek(0)
                    self.assertEqual(loaded.load_checkpoint(None, None, buffer), (5, 0.25, 2))


if __name__ == "__main__":
    unittest.main()
