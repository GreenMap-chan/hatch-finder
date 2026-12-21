import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

from hatchfinder import Config, HatchFinder, Train, load_config
from hatchfinder.architecture_transfer import transfer_weights
from hatchfinder.config import config_from_pt_data


class ArchitectureTransferTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = load_config(Path(__file__).resolve().parents[1] / "examples/smoke_test.yaml")
        self.source = HatchFinder(self.config)
        self.path = self.root / "source.pt"
        self.source.save_weights(self.path)

    def experiment(self, model=None, **training):
        return Config.model_validate({
            "model": model or {},
            "training": {"load_new_model_config": True, "load_model_path": self.path,
                         "bf16": False, "num_workers": 0, **training},
            "runtime": {"device": "cpu"},
            "data": {"dataset": self.config.data.dataset},
            "output": {"directory": self.root / "run", "unique_run_directory": False},
        })

    def test_partial_yaml_inherits_before_validation_and_resolves_source(self):
        path = self.root / "config.yaml"
        path.write_text(
            "training:\n  load_new_model_config: true\n  load_model_path: source.pt\n"
            "model:\n  levels: [{}, {}, {drawing: {transformer: {num_heads: 4}}}]\n", encoding="utf-8"
        )
        config = load_config(path)
        self.assertEqual([stage.drawing.channels for stage in config.model.levels], [8, 16, 32])
        self.assertEqual(config.model.levels[2].drawing.transformer.num_blocks, 1)

    def test_partial_transfer_consumes_one_read_without_copying_weights_into_the_model(self):
        with patch.object(torch, "load", wraps=torch.load) as reads:
            config = self.experiment({"levels": [{}, {}, {"drawing": {"transformer": {}}}]})
            self.assertEqual(config, config.model_copy(deep=True))
            self.assertIsNone(HatchFinder(config).config._pending_weights.snapshot)
            trainer = Train(config)
            self.assertEqual(reads.call_count, 1)
        for obj in (config, trainer.config, trainer.model.config):
            self.assertIsNone(obj._pending_weights.snapshot)
            self.assertNotIn("_pending_weights", obj.model_dump(mode="json"))

    def test_replaced_transfer_file_reloads_weights(self):
        config = self.experiment({"levels": [{}, {}, {}]})
        replacement = self.root / "new.pt"
        with torch.no_grad():
            self.source.heatmap_decoder.output.bias.fill_(3.)
        self.source.save_weights(replacement)
        config.training.load_model_path = replacement
        trainer = Train(config)
        self.assertEqual(trainer.model.heatmap_decoder.output.bias.item(), 3.)

    def test_cross_attention_overrides_inherit_scales_and_per_level_settings(self):
        scales = [0.5, 1.0, 2.0]
        source = HatchFinder(self.config, cross_attention={"hatch_scales": scales}, levels=[
            {}, {}, {"matching": {"cross_attention": {"num_heads": 4, "token_budget": 12}}},
        ])
        source.save_weights(self.path)
        model = self.experiment({"levels": [{}, {}, {"matching": {"cross_attention": {"num_heads": 2}}}]}).model
        self.assertEqual(model.cross_attention.hatch_scales, scales)
        self.assertEqual(model.levels[2].matching.cross_attention.num_heads, 2)
        self.assertEqual(model.levels[2].matching.cross_attention.token_budget, 12)
        changed = self.experiment({"cross_attention": {"hatch_scales": [1.0]}}).model
        self.assertEqual(changed.cross_attention.hatch_scales, [1.0])
        self.assertEqual(changed.levels, source.config.model.levels)

    def test_zero_gate_branch_preserves_predictions_and_old_weights(self):
        trainer = Train(self.experiment({"levels": [{}, {}, {"drawing": {"transformer": {"initial_gate": 0.0}}}]}))
        for key, value in self.source.state_dict().items():
            self.assertTrue(torch.equal(value, trainer.model.state_dict()[key]), key)
        inputs = (torch.randn(1, 3, 16, 16), torch.ones(1, 1, 16, 16), torch.randn(1, 3, 16, 16))
        self.source.eval()
        trainer.model.eval()
        with torch.no_grad():
            torch.testing.assert_close(self.source(*inputs), trainer.model(*inputs))
        trainer.model(*inputs).mean().backward()
        self.assertIsNotNone(trainer.model.drawing_encoder.transformers["2"].gate.grad)

    def test_width_change_resets_entire_layer_and_loads_unaffected_layers(self):
        config = self.experiment({"levels": [{"drawing": {"channels": 16}}, {}, {}]})
        model = HatchFinder(config)
        original_bias = model.drawing_encoder.blocks[1][0].bias.detach().clone()
        report = transfer_weights(model, self.path)
        self.assertTrue(torch.equal(original_bias, model.drawing_encoder.blocks[1][0].bias))
        self.assertTrue(torch.equal(self.source.hatch_encoder.blocks[0][0].weight, model.hatch_encoder.blocks[0][0].weight))
        self.assertTrue(any("parameter shape changed" in line for line in report))

    def test_added_level_maps_decoder_by_encoder_level(self):
        changes = {"levels": [{}, {}, {}, self.config.model.levels[-1].model_dump()]}
        model = HatchFinder(self.experiment(changes))
        transfer_weights(model, self.path)
        for key, value in self.source.heatmap_decoder.blocks[0].state_dict().items():
            self.assertTrue(torch.equal(value, model.heatmap_decoder.blocks[1].state_dict()[key]), key)
        output = model(torch.randn(1, 3, 16, 16), torch.ones(1, 1, 16, 16), torch.randn(1, 3, 16, 16))
        self.assertEqual(output.shape, (1, 1, 16, 16))
        model.save_weights(self.path)
        reduced = HatchFinder(self.config)
        transfer_weights(reduced, self.path)
        for key, value in model.heatmap_decoder.blocks[1].state_dict().items():
            self.assertTrue(torch.equal(value, reduced.heatmap_decoder.blocks[0].state_dict()[key]), key)

    def test_matcher_output_is_not_loaded_into_new_hidden_layer(self):
        model = HatchFinder(self.experiment({"matcher_channels": [32, 16, 16]}))
        initial = model.output_comparison.matchers["2"][4].weight.detach().clone()
        transfer_weights(model, self.path)
        self.assertTrue(torch.equal(initial, model.output_comparison.matchers["2"][4].weight))
        self.assertTrue(torch.equal(self.source.output_comparison.matchers["2"][4].weight,
                                    model.output_comparison.matchers["2"][6].weight))

    def test_checkpoint_starts_fresh_and_result_can_resume_without_source(self):
        source_trainer = Train(self.config, output_path=self.root / "source_run")
        scheduler = source_trainer.create_scheduler(10, 0)
        checkpoint = self.root / "checkpoint.pt"
        source_trainer.model.save_checkpoint(source_trainer.optimizer, scheduler, 7, .2, 3, checkpoint)
        config = self.experiment(load_model_path=None, checkpoint_path=checkpoint)
        trainer = Train(config)
        self.assertIsNone(trainer.checkpoint_path)
        self.assertEqual(trainer.start_epoch, 0)
        self.assertEqual(len(trainer.optimizer.state), 0)
        second = Train(config)
        self.assertNotEqual(trainer.output_path, second.output_path)
        saved = trainer.output_path / "last.pt"
        trainer.model.save_checkpoint(trainer.optimizer, trainer.create_scheduler(10, 0), 0, .4, 0, saved)
        checkpoint.unlink()
        restored = config_from_pt_data(torch.load(saved, weights_only=True))
        self.assertEqual(restored.model, trainer.config.model)
        resumed = Train(Config(training={"checkpoint_path": saved}, runtime={"device": "cpu"}),
                        load_new_model_config=False)
        self.assertFalse(resumed.config.training.load_new_model_config)
        self.assertEqual(resumed._restore_training(resumed.create_scheduler(10, 0), 10, 0), (.4, 0))
        self.assertEqual(resumed.start_epoch, 1)

    def test_nested_inheritance_and_explicit_null(self):
        self.config.model.pixel_correlation.hidden_channels = 24
        self.config.model.levels[2].drawing.transformer = {}
        HatchFinder(self.config).save_weights(self.path)
        config = self.experiment({"pixel_correlation": {"enabled": True},
                                  "levels": [{}, {}, {"drawing": {"transformer": None}}]})
        self.assertEqual(config.model.pixel_correlation.hidden_channels, 24)
        self.assertTrue(config.model.pixel_correlation.enabled)
        self.assertIsNone(config.model.levels[2].drawing.transformer)

    def test_ambiguous_sources_rejected(self):
        with self.assertRaisesRegex(ValueError, "only one"):
            self.experiment(checkpoint_path=self.path)

    def test_heads_reset_attention_atomically_but_keep_feedforward_and_gate(self):
        self.config.model.levels[2].drawing.transformer = {"num_heads": 4}
        source = HatchFinder(self.config)
        with torch.no_grad():
            source.drawing_encoder.transformers["2"].gate.fill_(.7)
            source.drawing_encoder.transformers["2"].transformer.layers[0].self_attn.out_proj.bias.fill_(5.)
        source.save_weights(self.path)
        model = HatchFinder(self.experiment({"levels": [
            {}, {}, {"drawing": {"transformer": {"num_heads": 8, "initial_gate": 0.0}}},
        ]}))
        layer = model.drawing_encoder.transformers["2"].transformer.layers[0]
        initial = layer.self_attn.in_proj_weight.detach().clone()
        transfer_weights(model, self.path)
        self.assertTrue(torch.equal(initial, layer.self_attn.in_proj_weight))
        self.assertTrue(torch.equal(layer.self_attn.out_proj.bias, torch.zeros_like(layer.self_attn.out_proj.bias)))
        self.assertTrue(torch.equal(layer.linear1.weight, source.drawing_encoder.transformers["2"].transformer.layers[0].linear1.weight))
        self.assertAlmostEqual(model.drawing_encoder.transformers["2"].gate.item(), .7, places=6)

    def test_add_remove_blocks_and_branches(self):
        changes = {
            "levels": [{"drawing": {"residual_blocks": 1}}, {}, {
                "drawing": {"transformer": {"num_blocks": 2}, "residual_blocks": 1},
                "hatch": {"transformer": {}},
                "matching": {"cross_attention": {}},
            }],
            "pixel_correlation": {"enabled": True},
        }
        expanded = HatchFinder(self.experiment(changes))
        transfer_weights(expanded, self.path)
        expanded.save_weights(self.path)
        reduced = HatchFinder(self.experiment({
            "levels": [{"drawing": {"residual_blocks": 0}}, {}, {
                "drawing": {"transformer": {"num_blocks": 1}, "residual_blocks": 0},
                "hatch": {"transformer": None},
                "matching": {"cross_attention": None},
            }],
            "pixel_correlation": {"enabled": False},
        }))
        transfer_weights(reduced, self.path)
        for key, value in reduced.state_dict().items():
            self.assertTrue(torch.equal(value, expanded.state_dict()[key]), key)

    def test_enabling_matching_retains_existing_learned_gate(self):
        with torch.no_grad():
            self.source.heatmap_decoder.match_gates["2"].fill_(.6)
        self.source.save_weights(self.path)
        model = HatchFinder(self.experiment({"levels": [{"matching": {"dim": 8, "feature_dim": 4}}, {}, {}]}))
        transfer_weights(model, self.path)
        self.assertAlmostEqual(model.heatmap_decoder.match_gates["2"].item(), .6, places=6)

    def test_equal_size_projection_with_changed_pool_layout_is_reset(self):
        model = HatchFinder(self.experiment({"levels": [{}, {}, {"hatch": {"channels": 128, "pool_size": 2}}]}))
        initial = model.hatch_projections["2"].weight.detach().clone()
        self.assertEqual(initial.shape, self.source.hatch_projections["2"].weight.shape)
        transfer_weights(model, self.path)
        self.assertTrue(torch.equal(initial, model.hatch_projections["2"].weight))

    def test_partial_level_inherits_unspecified_transformer_fields(self):
        self.config.model.levels[2].drawing.transformer = {"num_heads": 4, "num_blocks": 3}
        HatchFinder(self.config).save_weights(self.path)
        config = self.experiment({"levels": [{}, {}, {"drawing": {"transformer": {"num_heads": 8}}}]})
        self.assertEqual(config.model.levels[2].drawing.transformer.num_heads, 8)
        self.assertEqual(config.model.levels[2].drawing.transformer.num_blocks, 3)


if __name__ == "__main__":
    unittest.main()
