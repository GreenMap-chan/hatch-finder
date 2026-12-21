import re
import tempfile
import unittest
from pathlib import Path

import torch

from hatchfinder import Config, HatchFinder, ModelSettings, save_config
from hatchfinder.architecture_transfer import transfer_weights
from hatchfinder.checkpoint import convert_checkpoint_to_model
from hatchfinder.config import load_config
from hatchfinder.tune import _signature
from hatchfinder.tuning.search import Search, Trial
from hatchfinder.tuning.space import SearchSpace, TuneSettings


ROOT = Path(__file__).resolve().parents[1]


def level(channels):
    return {
        "drawing": {"channels": channels, "residual_blocks": 0},
        "hatch": {"channels": channels, "pool_size": 2, "residual_blocks": 0},
        "matching": {"dim": 8, "feature_dim": 4, "initial_gate": 1.0},
    }


class ModelLevelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = Config(
            model={"levels": [level(8), level(16)], "matcher_channels": [16]},
            data={"dataset": ROOT / "examples/sample_dataset"}, runtime={"device": "cpu"},
        )
        self.path = self.root / "base.yaml"
        save_config(self.base, self.path)

    def space(self, *parameters, **options):
        return SearchSpace(TuneSettings(
            base_config=self.path, output_dir=self.root, algorithm="random", devices=["cpu"],
            max_trials=8, parameters=list(parameters), **options,
        ))

    def test_tuner_sets_gates_at_selected_depth_and_exports_ordinary_model_config(self):
        original = self.path.read_bytes()
        depth, gate = "model.num_levels", "model.levels[1].matching.initial_gate"
        stage = level(8)
        del stage["matching"]["initial_gate"]
        axes = [{"paths": [depth], "values": [1, 2, 3]}, {"paths": ["model.levels[2]"], "values": [stage]},
                {"paths": [gate], "values": [0.0, .3, 1.0]}]
        space = self.space(*axes, matching_initial_gates={"intermediate": .3, "deepest": 1.})
        for n in (1, 2, 3):
            trial = space.config({depth: n})
            expected = [.3] * (n - 1) + [1.]
            self.assertEqual(trial.model.match_gate_initial_values, expected)
            path = self.root / "trial.yaml"
            save_config(trial, path)
            self.assertNotIn("matching_initial_gates", path.read_text())
            actual = HatchFinder(load_config(path), device="cpu").heatmap_decoder.match_gates
            for i, value in enumerate(expected):
                self.assertAlmostEqual(actual[str(i)].item(), value)
        self.assertEqual(space.config({depth: 3, gate: 0.}).model.match_gate_initial_values, [.3, 0., 1.])
        self.assertEqual(original, self.path.read_bytes())
        self.assertEqual(load_config(self.path).model.match_gate_initial_values, [1., 1.])
        self.assertEqual(self.space(*axes).config({depth: 2}).model.match_gate_initial_values, [1., 1.])

    def test_tuner_uses_explicit_gate_in_section_choices_and_skips_disabled_matching(self):
        depth, block = "model.num_levels", "model.levels[0].matching"
        match = {"dim": 8, "feature_dim": 4}
        explicit = {**match, "initial_gate": .01}
        space = self.space({"paths": [depth], "values": [1, 2]},
                           {"paths": [block], "values": [None, match, explicit]},
                           matching_initial_gates={"intermediate": .3, "deepest": .8})
        values = space.parameters[1].values
        self.assertNotIn("initial_gate", values[1])
        self.assertEqual(values[2]["initial_gate"], .01)
        self.assertEqual(space.config({depth: 1, block: values[1]}).model.match_gate_initial_values, [.8])
        self.assertEqual(space.config({depth: 2, block: values[2]}).model.match_gate_initial_values, [.01, .8])
        self.assertIsNone(space.config({depth: 2, block: None}).model.levels[0].matching)
        self.assertEqual(space.key({depth: 2, block: values[1]}),
                         space.key({depth: 2, block: {**values[1], "initial_gate": .3}}))

    def test_tuner_gate_rule_resume_signature_and_legacy_gate_axis(self):
        gate = "model.match_gate_initial_values[0]"
        settings = TuneSettings(
            base_config=self.path, output_dir=self.root, algorithm="random", devices=["cpu"], max_trials=8,
            parameters=[{"paths": [gate], "values": [0., .3]}],
        )
        original = _signature(settings, SearchSpace(settings))
        rule = {"intermediate": .3, "deepest": .8}
        tuned = TuneSettings.model_validate({**settings.model_dump(), "matching_initial_gates": rule})
        space = SearchSpace(tuned)
        self.assertNotEqual(original, _signature(tuned, space))
        self.assertEqual(space.config(space.baseline).model.match_gate_initial_values, [.3, .8])
        self.assertEqual(space.config({gate: 0.}).model.match_gate_initial_values, [0., .8])
        for invalid in ({"deepest": 1.}, {**rule, "deepest": float("nan")}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "matching_initial_gates"):
                TuneSettings.model_validate({**settings.model_dump(), "matching_initial_gates": invalid})

    def test_matcher_hidden_layers_per_level_train_and_round_trip(self):
        config = self.base.model.with_overrides({"levels": [
            {"matching": {"hidden_channels": [12, 8]}}, {"matching": {"hidden_channels": [16, 8, 5]}},
        ]})
        model = HatchFinder(Config(model=config), device="cpu")
        for index, expected in enumerate(([12, 8, 4], [16, 8, 5, 4])):
            block = model.output_comparison.matchers[str(index)]
            self.assertEqual([layer.out_channels for layer in block if isinstance(layer, torch.nn.Conv2d)], expected)
        inputs = (torch.randn(1, 3, 15, 17), torch.ones(1, 1, 15, 17), torch.randn(1, 3, 7, 9))
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        logits = model(*inputs)
        self.assertEqual(logits.shape, (1, 1, 15, 17))
        logits.square().mean().backward()
        for p in model.output_comparison.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(p.grad.isfinite().all())
        optimizer.step()
        scheduler.step()
        checkpoint, weights = self.root / "last.pt", self.root / "weights.pt"
        model.save_checkpoint(optimizer, scheduler, 3, .4, 0, checkpoint)
        convert_checkpoint_to_model(checkpoint, weights)
        restored = HatchFinder(load_model_path=weights, device="cpu")
        self.assertEqual(restored.config.model, config)
        restored_optimizer = torch.optim.AdamW(restored.parameters())
        restored_scheduler = torch.optim.lr_scheduler.StepLR(restored_optimizer, step_size=1)
        self.assertEqual(restored.load_checkpoint(restored_optimizer, restored_scheduler, checkpoint), (4, .4, 0))
        self.assertEqual(len(restored_optimizer.state), len(optimizer.state))
        with torch.no_grad():
            torch.testing.assert_close(restored.eval()(*inputs), model.eval()(*inputs), rtol=0, atol=0)

    def test_width_overrides_can_inherit_be_empty_or_be_dormant(self):
        base = self.base.model
        overrides = base.with_overrides({"levels": [{"matching": {"hidden_channels": []}}, {}]})
        comparison = HatchFinder(Config(model=overrides)).output_comparison
        self.assertEqual([len(comparison.matchers[k]) for k in ("0", "1")], [1, 3])
        self.assertEqual(overrides, ModelSettings.model_validate(overrides.as_legacy_dict()))
        changed = overrides.with_overrides({"matcher_channels": [7, 3]})
        self.assertEqual([changed.matcher_hidden_channels(i) for i in (0, 1)], [[], [7, 3]])
        restored = overrides.with_overrides({"levels": [{"matching": {"hidden_channels": None}}, {}]})
        self.assertEqual(restored.architecture_dict(), base.architecture_dict())
        explicit = base.with_overrides({"levels": [{"matching": {"hidden_channels": [16]}}, {}]})
        self.assertEqual(explicit.architecture_dict(), base.architecture_dict())
        for setting in ({"enabled": False}, {"lightweight": True}):
            stages = [{"matching": setting}, {}]
            self.assertEqual(overrides.with_overrides({"levels": stages}).architecture_dict(),
                             base.with_overrides({"levels": stages}).architecture_dict())
        for invalid in ([0], [-4], [True], [4.5]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                base.with_overrides({"levels": [{"matching": {"hidden_channels": invalid}}, {}]})

    def test_transferred_matcher_output_follows_its_own_level_depth(self):
        original = self.base.model.with_overrides({"levels": [
            {"matching": {"hidden_channels": [4]}}, {"matching": {"hidden_channels": [4, 4]}},
        ]})
        source = HatchFinder(Config(model=original), device="cpu")
        with torch.no_grad():
            source.output_comparison.matchers["1"][4].weight.fill_(.75)
        weights = self.root / "source.pt"
        source.save_weights(weights)
        grown = original.with_overrides({"levels": [{}, {"matching": {"hidden_channels": [4, 4, 4]}}]})
        target = HatchFinder(Config(model=grown), device="cpu")
        hidden_weight = target.output_comparison.matchers["1"][4].weight.detach().clone()
        transfer_weights(target, weights)
        self.assertTrue(torch.equal(target.output_comparison.matchers["1"][4].weight, hidden_weight))
        self.assertTrue(torch.equal(target.output_comparison.matchers["1"][6].weight,
                                    source.output_comparison.matchers["1"][4].weight))
        self.assertTrue(torch.equal(target.output_comparison.matchers["0"][2].weight,
                                    source.output_comparison.matchers["0"][2].weight))

    def test_tuner_skips_dormant_widths_and_samples_only_existing_layers(self):
        prefix = "model.levels[0].matching."
        widths, enabled, light = (prefix + field for field in ("hidden_channels", "enabled", "lightweight"))
        first, second = widths + "[0]", widths + "[1]"
        space = self.space(
            {"paths": [second], "range": {"min": 3, "max": 7}},
            {"paths": [first], "values": [6, 8]},
            {"paths": [widths], "values": [[], [8], [8, 4], [8, 7]]},
            {"paths": [enabled], "values": [True, False]}, {"paths": [light], "values": [True, False]},
        )
        self.assertEqual(space.config(space.baseline).model.architecture_dict(), self.base.model.architecture_dict())
        longer = {widths: [8, 4], first: 6, second: 5}
        self.assertEqual(space.config(longer).model.matcher_hidden_channels(0), [6, 5])
        self.assertEqual(space.key(longer), space.key({**longer, widths: [8, 7]}))
        for shape, active_widths in (([], set()), ([8], {first})):
            point = {**longer, widths: shape}
            self.assertEqual(space.project(point).keys() & {first, second}, active_widths)
        for switch in ({enabled: False}, {light: True}):
            point = {**longer, **switch}
            self.assertFalse(space.project(point).keys() & {widths, first, second})
            self.assertEqual(space.key(point), space.key(switch))

    def test_shared_matcher_and_local_search_resolve_to_effective_widths(self):
        self.base.model.levels[1].matching.lightweight = True
        save_config(self.base, self.path)
        local, shared = "model.levels[0].matching.hidden_channels", "model.matcher_channels[0]"
        space = self.space({"paths": [shared], "values": [12, 16]},
                           {"paths": [local], "values": [None, [12]]})
        self.assertEqual(space.baseline, {local: None, shared: 16})
        inherited, explicit = {local: None, shared: 12}, {local: [12], shared: 16}
        self.assertNotIn(shared, space.project(explicit))
        self.assertEqual(space.config(inherited).model.architecture_dict(), space.config(explicit).model.architecture_dict())
        self.assertEqual(space.key(inherited), space.key(explicit))
        self.assertNotEqual(space.key(inherited), space.key(space.baseline))

        self.base.model.levels[1].matching.lightweight = False
        save_config(self.base, self.path)
        first = local + "[0]"
        space = self.space({"paths": [first], "values": [6, 8]}, {"paths": [shared], "values": [12, 16]})
        model = space.config({shared: 12, first: 6}).model
        self.assertEqual([model.matcher_hidden_channels(i) for i in range(2)], [[6], [12]])
        self.assertEqual(space.config({shared: 12}).model.matcher_hidden_channels(0), [12])

    def test_all_search_algorithms_handle_conditional_matcher_depth(self):
        local = "model.levels[1].matching.hidden_channels"
        for algorithm in ("random", "tpe", "coordinate", "evolution"):
            with self.subTest(algorithm=algorithm):
                settings = TuneSettings(
                    base_config=self.path, output_dir=self.root, devices=["cpu"], algorithm=algorithm,
                    max_trials=5, tpe={"startup_trials": 1}, evolution={"population_size": 2},
                    parameters=[{"paths": [local], "values": [[16], [16, 4]]},
                                {"paths": [local + "[1]"], "range": {"min": 3, "max": 4}}],
                )
                space = SearchSpace(settings)
                search = Search(settings, space)
                trials, widths = [], set()
                for i in range(4):
                    point = search.ask(trials)
                    if point is None:
                        break
                    shape = tuple(space.config(point).model.matcher_hidden_channels(1))
                    self.assertNotIn(shape, widths)
                    self.assertEqual(local + "[1]" in point, len(shape) == 2)
                    widths.add(shape)
                    trials.append(Trial(i, point, "completed", best_valid_loss=1 / len(shape)))
                self.assertEqual(widths, {(16,), (16, 3), (16, 4)})

    def test_partial_transfer_overlay_changes_depth_and_can_remove_a_block(self):
        base = self.base.model.with_overrides({"levels": [{}, {"hatch": {"transformer": {"num_heads": 4}}}]})
        weights = self.root / "model.pt"
        HatchFinder(Config(model=base)).save_weights(weights)
        grown = Config.model_validate({
            "training": {"load_new_model_config": True, "load_model_path": weights},
            "model": {"levels": [{}, {"hatch": {"transformer": {"dropout": .2}}}, level(24)]},
        }).model
        self.assertEqual(grown.levels[1].hatch.transformer.num_heads, 4)
        self.assertEqual(grown.levels[1].hatch.transformer.dropout, .2)
        self.assertEqual(grown.levels[0], base.levels[0])
        reduced = grown.with_overrides({"levels": [{}, {"hatch": {"transformer": None}}]})
        self.assertEqual(reduced, self.base.model)
        with self.assertRaises(ValueError):
            base.with_overrides({"levels": [{}, {}, {"matching": {"dim": 8}}]})

    def test_nested_config_forward_backward_and_legacy_weights(self):
        config = self.base.model.with_overrides({"levels": [
            {"drawing": {"transformer": {"num_heads": 2}}, "matching": {"lightweight": True}},
            {"matching": {"cross_attention": {"num_heads": 2}}},
        ]})
        self.assertEqual(config, ModelSettings.model_validate(config.as_legacy_dict()))
        with self.assertRaisesRegex(ValueError, "either model.levels"):
            ModelSettings.model_validate({**config.model_dump(), "match_dims": [8, 8]})
        model = HatchFinder(Config(model=config), device="cpu")
        x = (torch.randn(1, 3, 15, 17), torch.ones(1, 1, 15, 17), torch.randn(1, 3, 7, 9))
        y = model(*x)
        y.mean().backward()
        self.assertEqual(y.shape, (1, 1, 15, 17))
        path = self.root / "weights.pt"
        torch.save({"model_state_dict": model.state_dict(), "model_config": config.as_legacy_dict()}, path)
        restored = HatchFinder(load_model_path=path, device="cpu")
        with torch.no_grad():
            torch.testing.assert_close(restored.eval()(*x), model.eval()(*x), rtol=0, atol=0)

    def test_partial_legacy_python_override_preserves_saved_depth_and_widths(self):
        weights = self.root / "source.pt"
        HatchFinder(self.base).save_weights(weights)
        config = Config(model=ModelSettings(transformers=[{"level": 1, "num_heads": 4}]),
                        training={"load_model_path": weights, "load_new_model_config": True})
        self.assertEqual(config.model.drawing_channels, [8, 16])
        self.assertEqual(config.model.levels[1].drawing.transformer.num_heads, 4)

    def test_optional_matching_yaml_transfer_and_deepest_requirement(self):
        first, last = level(8), level(16)
        del first["matching"]
        model = ModelSettings(levels=[first, last])
        self.assertIsNone(model.levels[0].matching)
        save_config(Config(model=model), self.path)
        self.assertIn("matching: null", self.path.read_text(encoding="utf-8"))
        self.assertEqual(load_config(self.path).model, model)
        self.assertEqual(model.match_dims, [0, 8])
        self.assertEqual(model.drawing_match_dim(0), 0)
        self.assertEqual(model.cross_attention.levels, [])

        weights = self.root / "source.pt"
        source = HatchFinder(self.base)
        source.save_weights(weights)
        options = {"load_new_model_config": True, "load_model_path": weights}
        disabled = Config(model={"levels": [{"matching": None}, {}]}, training=options)
        self.assertIsNone(disabled.model.levels[0].matching)
        transferred = HatchFinder(disabled, device="cpu")
        transfer_weights(transferred, weights)
        torch.testing.assert_close(transferred.hatch_projections["1"].weight,
                                   source.hatch_projections["1"].weight, rtol=0, atol=0)
        inherited = Config(model={"levels": [{}, {}]}, training=options)
        self.assertEqual(inherited.model, self.base.model)
        enabled = disabled.model.with_overrides({"levels": [{"matching": last["matching"]}, {}]})
        self.assertEqual(enabled, self.base.model)
        for stages in ([first], [last, {**first, "matching": None}]):
            with self.assertRaisesRegex(ValueError, "deepest matching level"):
                ModelSettings(levels=stages)
        with self.assertRaisesRegex(ValueError, "deepest matching level"):
            self.base.model.with_overrides({"levels": [{}, {"matching": None}]})

    def test_null_matching_preserves_legacy_predictions_and_encoder_gradients(self):
        cfg = self.base.model.with_overrides({"levels": [{"matching": None}, {}]})
        target = HatchFinder(Config(model=cfg), device="cpu").eval()
        # Older configs could keep nonzero dormant widths and gates for a disabled matcher.
        old = cfg.with_overrides({"levels": [{"matching": {"dim": 0, "feature_dim": 12, "initial_gate": .37}}, {}]})
        source = HatchFinder(Config(model=old), device="cpu").eval()
        self.assertEqual(set(source.state_dict()), set(target.state_dict()))
        for bank in (target.hatch_projections, target.drawing_projections, target.output_comparison.matchers,
                     target.heatmap_decoder.match_gates, target.heatmap_decoder.films, target.cross_attention):
            self.assertNotIn("0", bank)
        path = self.root / "model.pt"
        source.save_weights(path)
        target.load_model(path)
        torch.save({"config": {"model": old.as_legacy_dict()}, "model_state_dict": source.state_dict(),
                    "epoch": 0, "best_metric": .3, "patience_counter": 0}, path)
        target.load_checkpoint(None, None, path)
        inputs = (torch.randn(1, 3, 15, 17), torch.ones(1, 1, 15, 17), torch.randn(1, 3, 7, 9))
        with torch.no_grad():
            expected = source(*inputs)
        actual = target(*inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.mean().backward()
        for encoder in (target.hatch_encoder, target.drawing_encoder):
            self.assertGreater(encoder.blocks[0][0].weight.grad.abs().sum().item(), 0)

    def test_matching_switch_round_trips_and_disables_the_whole_runtime_branch(self):
        on = self.base.model.with_overrides({"levels": [
            {"matching": {"lightweight": True, "cross_attention": {"num_heads": 2}}}, {},
        ], "cross_attention": {"hatch_scales": [.5, 1.0]}})
        off = on.with_overrides({"levels": [{"matching": {"enabled": False}}, {}]})
        plain = self.base.model.with_overrides({"levels": [{"matching": None}, {}]})
        save_config(Config(model=off), self.path)
        restored = load_config(self.path).model
        self.assertEqual(restored.levels[0].matching.dim, 8)
        self.assertFalse(restored.levels[0].matching.enabled)
        self.assertEqual(restored.cross_attention.hatch_scales, [.5, 1.0])
        self.assertEqual(restored.architecture_dict(), plain.architecture_dict())
        self.assertEqual(restored.as_legacy_dict(), plain.as_legacy_dict())
        again = restored.with_overrides({"levels": [{"matching": {"enabled": True}}, {}]})
        self.assertEqual(again.architecture_dict(), on.architecture_dict())

        model = HatchFinder(Config(model=restored), device="cpu").eval()
        reference = HatchFinder(Config(model=plain), device="cpu").eval()
        reference.load_state_dict(model.state_dict(), strict=True)
        self.assertNotIn("0", model.hatch_projections)
        self.assertNotIn("0", model.cross_attention)
        sizes = []
        handle = model.hatch_encoder.register_forward_hook(lambda _, args, out: sizes.append(args[0].shape[-2:]))
        self.addCleanup(handle.remove)
        inputs = (torch.randn(1, 3, 15, 17), torch.ones(1, 1, 15, 17), torch.randn(1, 3, 7, 9))
        with torch.no_grad():
            torch.testing.assert_close(model(*inputs), reference(*inputs), rtol=0, atol=0)
        self.assertEqual(sizes, [(7, 9)])

    def test_matching_switch_shorthand_transfer_and_invalid_activation(self):
        disabled = ModelSettings(levels=[{**level(8), "matching": {"enabled": False}}, level(16)])
        block = disabled.levels[0].matching
        self.assertEqual(block.model_dump(exclude_unset=True), {"enabled": False})
        self.assertIsNone(disabled.levels[0].enabled_matching)
        with self.assertRaisesRegex(ValueError, "(?s)dim.*feature_dim"):
            block.enabled = True
        self.assertFalse(block.enabled)
        block.dim, block.feature_dim = 8, 4
        block.enabled = True
        with self.assertRaisesRegex(ValueError, "positive dim and feature_dim"):
            block.feature_dim = 0
        self.assertEqual(block.feature_dim, 4)
        with self.assertRaisesRegex(ValueError, "deepest matching level"):
            self.base.model.with_overrides({"levels": [{}, {"matching": {"enabled": False}}]})
        with self.assertRaises(ValueError):
            self.base.model.with_overrides({"levels": [{"matching": {"enabled": "false"}}, {}]})
        weights = self.root / "source.pt"
        HatchFinder(self.base).save_weights(weights)
        training = {"load_model_path": weights, "load_new_model_config": True}
        off = Config(model={"levels": [{"matching": {"enabled": False}}, {}]}, training=training).model
        self.assertEqual((off.levels[0].matching.dim, off.levels[0].matching.feature_dim), (8, 4))
        HatchFinder(Config(model=off)).save_weights(weights)
        on = Config(model={"levels": [{"matching": {"enabled": True}}, {}]}, training=training).model
        self.assertEqual(on.architecture_dict(), self.base.model.architecture_dict())

    def test_tuner_matching_switch_skips_children_and_restores_saved_settings(self):
        parent = "model.levels[0].matching"
        switch, dim, budget = (parent + suffix for suffix in (".enabled", ".dim", ".cross_attention.token_budget"))
        pool, scales = "model.levels[0].hatch.pool_size", "model.cross_attention.hatch_scales"
        self.base.model = self.base.model.with_overrides({"levels": [
            {"matching": {"enabled": False, "cross_attention": {"num_heads": 2, "token_budget": 4}}}, {},
        ], "cross_attention": {"hatch_scales": [.5, 1.0]}})
        save_config(self.base, self.path)
        space = self.space(
            {"paths": [scales], "values": [[1.0], [.5, 1.0]]},
            {"paths": [dim, budget], "values": [4, 8]},
            {"paths": [pool], "values": [2, 4]},
            {"paths": [switch], "values": [True, False]},
        )
        self.assertEqual(space.baseline, {switch: False})
        self.assertEqual(space.config(space.baseline).model, self.base.model)
        off = {switch: False, dim: 4, budget: 4, pool: 4, scales: [1.0]}
        self.assertEqual(space.project(off), space.baseline)
        self.assertEqual(space.key(off), space.key(space.baseline))
        self.assertEqual(space.model_key(off), space.model_key(space.baseline))
        on = {**off, switch: True}
        chosen = space.config(on).model
        self.assertEqual(chosen.levels[0].enabled_matching.dim, 4)
        self.assertEqual(chosen.levels[0].matching.cross_attention.token_budget, 4)
        self.assertEqual(chosen.levels[0].hatch.pool_size, 4)
        self.assertEqual(chosen.cross_attention.hatch_scales, [1.0])
        self.assertLess(space.parameter_count(space.config(off)), space.parameter_count(space.config(on)))

    def test_tuner_enables_empty_matching_from_domains_and_keeps_deepest_active(self):
        self.base.model.levels[0].matching = None
        save_config(self.base, self.path)
        prefix = "model.levels[0].matching."
        flag = {"paths": [prefix + "enabled"], "values": [False, True]}
        dim = {"paths": [prefix + "dim"], "range": {"min": 4, "max": 8, "step": 4}}
        with self.assertRaisesRegex(ValueError, re.escape(prefix + "dim")):
            self.space(flag)
        with self.assertRaisesRegex(ValueError, re.escape(prefix + "feature_dim")):
            self.space(flag, dim)
        depth = {"paths": ["model.num_levels"], "values": [1, 2]}
        space = self.space({"paths": [prefix + "feature_dim"], "values": [4]}, dim, flag, depth)
        self.assertIsNone(space.config(space.baseline).model.levels[0].matching)
        for n in (1, 2):
            point = {"model.num_levels": n, prefix + "enabled": n == 2, prefix + "dim": 8}
            match = space.config(point).model.levels[0].enabled_matching
            self.assertEqual((match.dim, match.feature_dim), (8, 4))
            self.assertEqual(prefix + "enabled" in space.project(point), n == 2)
        with self.assertRaisesRegex(ValueError, "must allow true at the deepest level"):
            self.space({**flag, "values": [False]}, depth)

    def test_tuner_skips_every_matching_child_when_parent_is_null(self):
        parent = "model.levels[0].matching"
        dim, feature, attention = (parent + "." + s for s in ("dim", "feature_dim", "cross_attention"))
        pool = "model.levels[0].hatch.pool_size"
        scales = "model.cross_attention.hatch_scales"
        self.base.model.levels[0].matching = None
        save_config(self.base, self.path)
        space = self.space(
            {"paths": [scales], "values": [[1.0], [.5, 1.0]]},
            {"paths": [attention + ".token_budget"], "values": [4, 8]},
            {"paths": [dim, feature], "values": [4, 8]},
            {"paths": [pool], "values": [2, 4]},
            {"paths": [attention], "values": [None, {"num_heads": 2}]},
            {"paths": [parent], "values": [None, {"dim": 8, "feature_dim": 8}]},
        )
        self.assertEqual(space.baseline, {parent: None})
        stale = {parent: None, dim: 8, feature: 8, attention: {"num_heads": 2},
                 attention + ".token_budget": 4, pool: 4, scales: [.5, 1.0]}
        self.assertEqual(space.project(stale), space.baseline)
        self.assertEqual(space.key(stale), space.key(space.baseline))
        self.assertIsNone(space.config(stale).model.levels[0].matching)
        active = {**stale, parent: {"dim": 8, "feature_dim": 8}}
        chosen = space.config(active).model
        self.assertEqual(chosen.levels[0].matching.cross_attention.token_budget, 4)
        self.assertEqual(chosen.levels[0].hatch.pool_size, 4)
        self.assertEqual(chosen.cross_attention.hatch_scales, [.5, 1.0])

    def test_tuner_equates_null_and_legacy_zero_width_without_losing_enabled_width_choices(self):
        matching = "model.levels[0].matching"
        dim = matching + ".dim"
        dormant = {"dim": 0, "feature_dim": 4}
        space = self.space({"paths": [matching], "values": [None, dormant]},
                           {"paths": [dim], "values": [0, 8]})
        off = {matching: None}
        zero = {matching: dormant, dim: 0}
        on = {matching: dormant, dim: 8}
        self.assertEqual(space.key(off), space.key(zero))
        self.assertEqual(space.model_key(off), space.model_key(zero))
        self.assertNotEqual(space.key(off), space.key(on))
        self.assertIsNone(space.config(zero).model.levels[0].matching)
        self.assertEqual(space.config(on).model.levels[0].matching.feature_dim, 4)

    def test_unsorted_legacy_modules_restore_optimizer_slots_by_parameter_name(self):
        source = self.base.model.with_overrides({"transformers": [{"level": 1}, {"level": 0}]})
        legacy = source.as_legacy_dict()
        self.assertEqual([x["level"] for x in legacy["transformers"]], [1, 0])
        old = HatchFinder(Config(model=source), device="cpu")
        blocks = old.drawing_encoder.transformers
        old.drawing_encoder.transformers = torch.nn.ModuleDict({"1": blocks["1"], "0": blocks["0"]})
        old_optimizer = torch.optim.AdamW(old.parameters())
        for i, p in enumerate(old.parameters(), start=1):
            p.grad = torch.full_like(p, i / 100)
        old_optimizer.step()
        path = self.root / "old.pt"
        torch.save({"config": {"model": legacy}, "model_state_dict": old.state_dict(),
                    "optimizer_state_dict": old_optimizer.state_dict(), "epoch": 1,
                    "best_metric": .3, "patience_counter": 0}, path)
        new = HatchFinder(load_model_path=path, device="cpu")
        optimizer = torch.optim.AdamW(new.parameters())
        new.load_checkpoint(optimizer, None, path)
        old_parameters = dict(old.named_parameters())
        for name, p in new.named_parameters():
            torch.testing.assert_close(optimizer.state[p]["exp_avg"],
                                       old_optimizer.state[old_parameters[name]]["exp_avg"], rtol=0, atol=0)

    def test_depth_and_optional_blocks_control_children_and_shared_scales(self):
        depth = "model.num_levels"
        branch = "model.levels[2].matching.cross_attention"
        width = "model.levels[2].drawing.channels"
        budget = branch + ".token_budget"
        scales = "model.cross_attention.hatch_scales"
        space = self.space(
            {"paths": [scales], "values": [[1.0], [.5, 1.0]]},
            {"paths": [budget], "values": [4, 8]},
            {"paths": [branch], "values": [None, {"num_heads": 2}]},
            {"paths": [width], "values": [8, 16]},
            {"paths": ["model.levels[2].hatch.channels", "model.levels[2].matching.dim"], "values": [8]},
            {"paths": ["model.levels[2].hatch.pool_size"], "values": [2]},
            {"paths": ["model.levels[2].matching.feature_dim"], "values": [4]},
            {"paths": [depth], "range": {"min": 1, "max": 3}},
        )
        self.assertEqual(space.baseline, {depth: 2})
        point = {depth: 1, branch: {"num_heads": 2}, scales: [.5, 1.0], budget: 8, width: 16}
        self.assertEqual(space.key(point), space.key({depth: 1}))
        self.assertEqual(len(space.config(point).model.levels), 1)
        point[depth] = 3
        full = space.config(point).model
        self.assertEqual(full.levels[2].matching.cross_attention.token_budget, 8)
        self.assertEqual(full.levels[2].drawing.channels, 16)
        self.assertEqual(full.levels[2].drawing.residual_blocks, 1)
        self.assertEqual(full.levels[2].matching.feature_dim, 4)
        self.assertEqual(full.cross_attention.hatch_scales, [.5, 1.0])
        self.assertNotIn("num_levels", full.model_dump())
        point[branch] = None
        self.assertNotIn(scales, space.project(point))
        self.assertNotIn(budget, space.project(point))
        self.assertEqual(space.config(point).model.cross_attention.hatch_scales, [1.0])
        self.assertEqual(load_config(self.path).model, self.base.model)
        for invalid in ([0, 1], [1, 4], [1, 2.5]):
            with self.assertRaises(ValueError):
                self.space({"paths": [depth], "values": invalid})

    def test_new_level_missing_fields_report_the_complete_parameter_path(self):
        depth = {"paths": ["model.num_levels"], "values": [2, 3]}
        required = ["drawing.channels", "hatch.channels", "hatch.pool_size", "matching.dim", "matching.feature_dim"]
        for field in required:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, re.escape(f"model.levels[2].{field}")):
                self.space(depth, *({"paths": [f"model.levels[2].{other}"], "values": [8]}
                                    for other in required if other != field))
        with self.assertRaisesRegex(ValueError, re.escape("model.levels[2].hatch.pool_size")):
            self.space(depth, {"paths": ["model.levels[2].hatch"], "values": [{"channels": 8}]})

    def test_depth_only_proposal_uses_valid_whole_level_and_independent_child_choices(self):
        stage = "model.levels[2]"
        dim = stage + ".matching.dim"
        depth = {"paths": ["model.num_levels"], "values": [2, 3]}
        options = {"paths": [stage], "values": [{**level(8), "matching": None}, level(16)]}
        width = {"paths": [dim], "values": [0, 4]}
        space = self.space(width, options, depth)
        point = space.project({"model.num_levels": 3}, in_domain=True)
        self.assertEqual(point[stage]["drawing"]["channels"], 16)
        self.assertEqual(point[stage]["matching"]["dim"], 8)
        self.assertEqual(point[dim], 4)
        self.assertEqual(space.config(point).model.levels[2].matching.dim, 4)
        with self.assertRaisesRegex(ValueError, re.escape(dim)):
            self.space(depth, options, {"paths": [dim], "values": [0]})

    def test_multiple_new_levels_accept_sections_and_only_require_matching_at_selectable_depths(self):
        depth = {"paths": ["model.num_levels"], "values": [4, 2]}
        intermediate, last = "model.levels[2]", "model.levels[3]"
        axes = [
            {"paths": [intermediate + ".drawing.channels", last + ".drawing.channels"], "values": [8, 16]},
            {"paths": [intermediate + ".hatch", last + ".hatch"], "values": [{"channels": 8, "pool_size": 2}]},
            {"paths": [last + ".matching"], "values": [None, {"dim": 8, "feature_dim": 4}]},
            {"paths": [last + ".drawing.transformer"], "values": [None, {"num_heads": 2}]},
            {"paths": [last + ".drawing.transformer.num_blocks"], "values": [2, 3]},
        ]
        space = self.space(*axes, depth)
        self.assertEqual(space.config(space.baseline).model, self.base.model)
        self.assertEqual(space.baseline, {"model.num_levels": 2})
        point = {"model.num_levels": 4, last + ".drawing.transformer": {"num_heads": 2}}
        model = space.config(point).model
        self.assertEqual(len(model.levels), 4)
        self.assertIsNone(model.levels[2].matching)
        self.assertEqual(model.levels[3].matching.dim, 8)
        self.assertEqual(model.levels[3].drawing.transformer.num_blocks, 2)
        self.assertNotIn(last + ".drawing.transformer.num_blocks", space.project({"model.num_levels": 4}))
        with self.assertRaisesRegex(ValueError, re.escape(intermediate + ".matching")):
            self.space(*axes, {"paths": ["model.num_levels"], "values": [2, 3, 4]})

    def test_whole_level_options_can_add_stages_with_independently_tuned_children(self):
        stages, width = "model.levels", "model.levels[2].hatch.pool_size"
        short, long = [level(8)], [level(8), level(16), level(24)]
        space = self.space({"paths": [width], "values": [2, 4]},
                           {"paths": [stages], "values": [short, long]})
        self.assertEqual(space.key({stages: short, width: 4}), space.key({stages: short}))
        self.assertEqual(space.config({stages: long, width: 4}).model.levels[2].hatch.pool_size, 4)
        with self.assertRaisesRegex(ValueError, "unknown parameter"):
            self.space({"paths": ["model.levels[5].drawing.channels"], "values": [8]})


if __name__ == "__main__":
    unittest.main()
