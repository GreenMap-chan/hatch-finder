import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from pydantic import ValidationError

from hatchfinder import HatchFinder, Train, load_config, PixelCorrelationSettings
from hatchfinder.pixel_correlation import (
    PixelCorrelation, _drawing_change_table, _drawing_moment_table, _flat_drawing_windows,
    _rectangular_max_pool2d, _window_mean_and_energy,
)
from hatchfinder.config import TrainingSettings


class PixelCorrelationTests(unittest.TestCase):
    def config(self, width=16):
        config = load_config(Path(__file__).resolve().parents[1] / 'examples/smoke_test.yaml')
        config.model.pixel_correlation = PixelCorrelationSettings(enabled=True, hidden_channels=width)
        return config

    def test_rectangular_pool_matches_reference_values_and_gradients(self):
        torch.manual_seed(12)
        for height, width in [(1, 1), (7, 11), (12, 8), (256, 384)]:
            for constant in [None, 0.0, -1.0]:
                with self.subTest(kernel=(height, width), constant=constant):
                    score = torch.rand(1, 1, 17, 23) * 2 - 1
                    if constant is not None:
                        score.fill_(constant)
                    score.requires_grad_()
                    padded = torch.nn.functional.pad(
                        score, (width//2, (width-1)//2, height//2, (height-1)//2), value=-1.0,
                    )
                    reference = torch.nn.functional.max_pool2d(padded, (height, width), stride=1)
                    actual = _rectangular_max_pool2d(padded, (height, width))
                    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
                    old_grad = torch.autograd.grad(reference.sum(), score, retain_graph=True)[0]
                    new_grad = torch.autograd.grad(actual.sum(), score)[0]
                    torch.testing.assert_close(new_grad, old_grad, atol=0, rtol=0)

    def test_rotated_rectangles_have_correct_centers_and_regions(self):
        torch.manual_seed(71)
        branch = PixelCorrelation(PixelCorrelationSettings(downsample=1))
        for height, width in [(4, 6), (5, 7), (4, 7)]:
            template = torch.rand(1, 1, height, width).expand(-1, 3, -1, -1)
            for rotation in range(4):
                drawing = torch.ones(1, 3, 32, 40)
                crop = torch.rot90(template, rotation, (-2, -1))
                h, w = crop.shape[-2:]
                drawing[:, :, 9:9+h, 13:13+w] = crop
                centers, regions = branch.correlation_maps(drawing, template)
                self.assertGreater(float(centers.max()), 0.999)
                expected = torch.zeros_like(regions, dtype=torch.bool)
                expected[:, :, 9:9+h, 13:13+w] = True
                self.assertTrue(torch.equal(regions > 0.999, expected))

    def test_zero_initial_correction_and_learning(self):
        torch.manual_seed(13)
        for width in [16, 32]:
            model = HatchFinder(self.config(width))
            self.assertEqual(sum(p.numel() for p in model.pixel_correlation.parameters()), 29*width+1)
            drawing, mask, hatch = torch.rand(1, 3, 32, 32), torch.ones(1, 1, 32, 32), torch.rand(1, 3, 16, 24)
            branch = model.pixel_correlation
            model.pixel_correlation = None
            baseline = model(drawing, mask, hatch).detach()
            model.pixel_correlation = branch
            result = model(drawing, mask, hatch)
            torch.testing.assert_close(result, baseline, atol=0, rtol=0)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            for _ in range(2):
                optimizer.zero_grad()
                model(drawing, mask, hatch).square().mean().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                optimizer.step()
            self.assertGreater(float(branch.head[0].weight.grad.abs().sum()), 0)

    def test_old_and_new_weights_roundtrip(self):
        inputs = (torch.rand(1, 3, 32, 32), torch.ones(1, 1, 32, 32), torch.rand(1, 3, 16, 16))
        for enabled in [False, True]:
            config = self.config(32)
            config.model.pixel_correlation.enabled = enabled
            model = HatchFinder(config).eval()
            if enabled:
                torch.nn.init.normal_(model.pixel_correlation.head[-1].weight)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'model.pt'
                model.save_weights(path)
                if not enabled:
                    saved = torch.load(path, weights_only=True)
                    del saved['model_config']['pixel_correlation']
                    torch.save(saved, path)
                restored = HatchFinder(load_model_path=path, device='cpu').eval()
                self.assertEqual(restored.pixel_correlation is not None, enabled)
                torch.testing.assert_close(model(*inputs), restored(*inputs), atol=0, rtol=0)

    def test_infer_switch_is_local_and_keeps_correction_with_zero_maps(self):
        torch.manual_seed(34)
        model = HatchFinder(self.config()).eval()
        branch = model.pixel_correlation
        torch.nn.init.normal_(branch.head[-1].weight, std=0.25)
        drawing = Image.new("RGB", (37, 29), "white")
        drawing.paste("black", (9, 8, 21, 17))
        hatch = drawing.crop((6, 4, 25, 20))
        inputs = drawing, Image.new("L", drawing.size, 255), hatch
        with patch.object(branch, "correlation_maps", return_value=(torch.zeros(1, 1, 7, 9),) * 2):
            reference = model.infer(*inputs)
        full = model.infer(*inputs)
        self.assertFalse(torch.equal(full, reference))

        with (patch.object(branch, "correlation_maps", wraps=branch.correlation_maps) as maps,
              patch.object(model.hatch_encoder, "forward", wraps=model.hatch_encoder.forward) as encode):
            for keys in ({}, {"drawing_key": 0, "hatch_key": 0}):
                maps.reset_mock()
                encode.reset_mock()
                fast = model.infer(*inputs, compute_pixel_correlation=False, **keys)
                maps.assert_not_called()
                torch.testing.assert_close(fast, reference, rtol=0, atol=0)
                torch.testing.assert_close(model.infer(*inputs, **keys), full, rtol=0, atol=0)
                maps.assert_called_once()
                self.assertEqual(encode.call_count, 1 if keys else 2)
        with self.assertRaisesRegex(ValueError, "compute_pixel_correlation"):
            model.infer(*inputs, compute_pixel_correlation="false")

    def test_correction_only_trains_in_batches_and_survives_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config()
            config.model.pixel_correlation.compute_maps = False
            config.training.batch_size = 2
            config.output.directory = Path(directory)
            trainer = Train(config)
            model = trainer.model
            branch = model.pixel_correlation
            torch.nn.init.normal_(branch.head[-1].weight)
            inputs = torch.rand(2, 3, 33, 41), torch.ones(2, 1, 33, 41), torch.rand(2, 3, 12, 8)
            with patch.object(branch, "correlation_maps", side_effect=AssertionError("unexpected NCC")):
                loss = model.get_example_loss(*inputs, torch.zeros_like(inputs[1]))[0]
                loss.backward()
            grad = branch.head[0].weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(grad[:, :2].abs().sum().item(), 0)
            self.assertGreater(grad[:, 2].abs().sum().item(), 0)
            self.assertTrue(any(p is branch.head[0].weight for g in trainer.optimizer.param_groups for p in g["params"]))
            with self.assertRaisesRegex(ValueError, "batch_size=1"):
                model(*inputs, compute_pixel_correlation=True)

            path = Path(directory) / "model.pt"
            model.save_weights(path)
            restored = HatchFinder(load_model_path=path, device="cpu")
            self.assertFalse(restored.config.model.pixel_correlation.compute_maps)
            self.assertIsNotNone(restored.pixel_correlation)
            images = Image.new("RGB", (33, 41)), Image.new("L", (33, 41), 255), Image.new("RGB", (5, 9))
            with patch.object(restored.pixel_correlation, "correlation_maps",
                              wraps=restored.pixel_correlation.correlation_maps) as maps:
                restored.infer(*images, compute_pixel_correlation=True)
                restored.infer(*images)
                self.assertEqual(maps.call_count, 1)

    def test_legacy_enabled_models_keep_maps_and_allow_fine_tuning_without_them(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config()
            model = HatchFinder(config)
            path = Path(directory) / "legacy.pt"
            weights = config.model.as_legacy_dict()
            del weights["pixel_correlation"]["compute_maps"]
            torch.save({"model_config": weights, "model_state_dict": model.state_dict()}, path)
            self.assertTrue(HatchFinder(load_model_path=path, device="cpu").config.model.pixel_correlation.uses_maps)
            config.training.load_model_path = path
            config.output.directory = Path(directory)
            config.model.pixel_correlation.compute_maps = False
            trainer = Train(config)
            self.assertFalse(trainer.model.config.model.pixel_correlation.compute_maps)
            torch.testing.assert_close(trainer.model.pixel_correlation.state_dict(), model.pixel_correlation.state_dict())

    def test_infer_override_cannot_create_a_disabled_branch(self):
        config = self.config()
        config.model.pixel_correlation.enabled = False
        model = HatchFinder(config)
        inputs = Image.new("RGB", (24, 21)), Image.new("L", (24, 21), 255), Image.new("RGB", (5, 8))
        expected = model.infer(*inputs)
        for flag in (True, False):
            torch.testing.assert_close(model.infer(*inputs, compute_pixel_correlation=flag), expected)
        self.assertIsNone(model.pixel_correlation)

    def test_optimizer_scheduler_and_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.config()
            config.output.directory = Path(directory)
            config.training.pixel_correlation_lr_multiplier = 2
            trainer = Train(config)
            branch_ids = {id(p) for p in trainer.model.pixel_correlation.parameters()}
            grouped = []
            for group in trainer.optimizer.param_groups:
                for p in group['params']:
                    grouped.append(id(p))
                    expected = config.training.learning_rate * (2 if id(p) in branch_ids else 1)
                    self.assertEqual(group['lr'], expected)
                    self.assertEqual(group['weight_decay'], config.training.weight_decay if p.ndim >= 2 else 0)
            self.assertEqual(len(grouped), len(set(grouped)))
            self.assertEqual(set(grouped), {id(p) for p in trainer.model.parameters()})
            scheduler = trainer.create_scheduler(4, 0)
            inputs = (torch.rand(1, 3, 32, 32), torch.ones(1, 1, 32, 32), torch.rand(1, 3, 16, 16))
            trainer.model(*inputs).square().mean().backward()
            trainer.optimizer.step()
            scheduler.step()
            path = Path(directory) / 'checkpoint.pt'
            trainer.model.save_checkpoint(trainer.optimizer, scheduler, 0, 0.5, 0, path)
            config.training.checkpoint_path = path
            resumed = Train(config)
            resumed_scheduler = resumed.create_scheduler(4, 0)
            self.assertEqual(resumed.model.load_checkpoint(resumed.optimizer, resumed_scheduler, path), (1, 0.5, 0))
            torch.testing.assert_close(trainer.model(*inputs), resumed.model(*inputs), atol=0, rtol=0)
            self.assertEqual(scheduler.state_dict(), resumed_scheduler.state_dict())
            for _ in range(3):
                resumed.optimizer.step()
                resumed_scheduler.step()
            for group in resumed.optimizer.param_groups:
                self.assertAlmostEqual(group['lr'], config.training.eta_min)

    def test_constant_and_small_inputs_are_finite(self):
        branch = PixelCorrelation(PixelCorrelationSettings())
        for hatch in [torch.ones(1, 3, 1, 1), torch.zeros(1, 3, 8, 12)]:
            maps = branch.correlation_maps(torch.ones(1, 3, 17, 19), hatch)
            for value in maps:
                self.assertEqual(value.shape, (1, 1, 4, 4))
                self.assertTrue(torch.isfinite(value).all())

    def test_constant_rgb_and_pooled_constant_templates_give_zero_maps(self):
        branch = PixelCorrelation(PixelCorrelationSettings(downsample=2))
        # Odd crop extents use different averaging-bin sizes in the downsampled template.
        gray = torch.full((1, 3, 93, 78), 228 / 255)
        color = (torch.tensor([158, 163, 166]) / 255).view(1, 3, 1, 1).expand(1, 3, 58, 88)
        checker = torch.eye(2).repeat(5, 11).expand(1, 3, -1, -1)
        for hatch in (gray, color, checker):
            for drawing in (torch.ones(1, 3, 53, 65), torch.rand(1, 3, 53, 65)):
                with self.subTest(hatch=hatch.shape):
                    centers, regions = branch.correlation_maps(drawing, hatch)
                    for feature in (centers, regions):
                        torch.testing.assert_close(feature, torch.zeros_like(feature), rtol=0, atol=0)

    def test_textured_legend_on_constant_drawings_gives_zero_maps_including_edges(self):
        branch = PixelCorrelation(PixelCorrelationSettings(downsample=2))
        hatch = torch.rand(1, 3, 37, 46, generator=torch.Generator().manual_seed(74))
        for rgb in ((255, 255, 255), (137, 137, 137), (31, 159, 203)):
            color = (torch.tensor(rgb) / 255).view(1, 3, 1, 1)
            for shape in ((93, 87), (2, 17)):
                with self.subTest(rgb=rgb, shape=shape):
                    drawing = color.expand(1, 3, *shape)
                    for feature in branch.correlation_maps(drawing, hatch):
                        torch.testing.assert_close(feature, torch.zeros_like(feature), rtol=0, atol=0)

    def test_flat_window_lookup_matches_direct_pixel_comparison(self):
        drawing = torch.full((1, 1, 7, 9), 0.5)
        drawing[..., 2, 5] += torch.finfo(torch.float32).eps / 2  # One representable step.
        drawing[..., 4:, :3] = 0.75
        for gray in (drawing, drawing[..., 2:3, :], drawing[..., :, :1], drawing[..., :1, :1]):
            table = _drawing_change_table(gray)
            for h, w in ((2, 2), (3, 6), (6, 3), (4, 17), (11, 12)):
                with self.subTest(drawing=gray.shape, window=(h, w)):
                    padding = ((w-1)//2, w//2, (h-1)//2, h//2)
                    padded = torch.nn.functional.pad(gray, padding, mode="replicate")
                    patches = torch.nn.functional.unfold(padded, (h, w))
                    flat = (patches == patches[:, :1]).all(dim=1).reshape_as(gray)
                    self.assertTrue(torch.equal(_flat_drawing_windows(table, (h, w), padding), flat))

    def test_window_moments_match_explicit_white_padded_patches(self):
        drawing = torch.full((1, 1, 7, 9), 244 / 255)
        drawing[..., ::2, ::3] = 245 / 255
        drawing[..., 4:, :2] = 20 / 255
        for gray in (drawing, drawing[..., :1, :], drawing[..., :, :1]):
            table = _drawing_moment_table(gray)
            for h, w in ((2, 2), (3, 6), (6, 3), (11, 12)):
                with self.subTest(drawing=gray.shape, window=(h, w)):
                    padding = ((w-1)//2, w//2, (h-1)//2, h//2)
                    padded = torch.nn.functional.pad(gray.double(), padding, value=1.0)
                    patches = torch.nn.functional.unfold(padded, (h, w))
                    mean = patches.mean(dim=1, keepdim=True)
                    energy = (patches - mean).square().sum(dim=1)
                    actual_mean, actual_energy = _window_mean_and_energy(table, (h, w), padding)
                    torch.testing.assert_close(actual_mean, (mean - 1).reshape_as(gray), rtol=0, atol=1e-12)
                    torch.testing.assert_close(actual_energy, energy.reshape_as(gray), rtol=0, atol=1e-12)

    def test_local_flat_windows_with_a_faint_pattern_visible_in_one_orientation(self):
        branch = PixelCorrelation(PixelCorrelationSettings(downsample=1))
        hatch = torch.full((1, 3, 5, 18), 244 / 255)
        hatch[..., -3:] = 245 / 255
        for rotation in (0, 1):
            with self.subTest(rotation=rotation):
                drawing = torch.full((1, 3, 53, 61), 244 / 255)
                crop = torch.rot90(hatch, rotation, (-2, -1))
                h, w = crop.shape[-2:]
                drawing[..., 16:16+h, 18:18+w] = crop
                centers, regions = branch.correlation_maps(drawing, hatch)
                self.assertGreater(centers[0, 0, 16+(h-1)//2, 18+(w-1)//2].item(), .9)
                self.assertEqual(centers[0, 0, 42, 48].item(), 0)
                self.assertEqual(regions[0, 0, 46, 58].item(), 0)

    def test_one_gray_level_of_texture_still_matches(self):
        branch = PixelCorrelation(PixelCorrelationSettings(downsample=1))
        hatch = torch.full((1, 3, 13, 17), 244 / 255)
        hatch[..., 1::5] = 245 / 255
        drawing = torch.ones(1, 3, 39, 61)
        drawing[..., 4:17, 6:23] = hatch
        centers, _ = branch.correlation_maps(drawing, hatch)
        self.assertGreater(centers[0, 0, 10, 14].item(), .9)

    def test_faint_stripes_match_at_different_brightnesses_and_reject_a_different_period(self):
        branch = PixelCorrelation(PixelCorrelationSettings(downsample=2))
        hatch = torch.full((1, 3, 48, 64), 244 / 255)
        hatch[..., (torch.arange(64) // 4) % 2 == 1] = 245 / 255
        # All four rotated windows lie inside the tile. The sampled stripes
        # have integral periods, so the two different frequencies are orthogonal.
        for background, stripe_width, expected in ((244, 4, 1.), (20, 4, 1.), (244, 2, 0.)):
            with self.subTest(background=background, stripe_width=stripe_width):
                drawing = torch.full((1, 3, 96, 96), background / 255)
                drawing[..., (torch.arange(96) // stripe_width) % 2 == 1] = (background + 1) / 255
                centers, _ = branch.correlation_maps(drawing, hatch)
                self.assertAlmostEqual(centers[0, 0, 23, 23].item(), expected, delta=2e-4)

    def test_validation(self):
        for arguments in [{'hidden_channels': 0}, {'downsample': 0}, {'compute_maps': 'false'}]:
            with self.assertRaises(ValidationError):
                PixelCorrelationSettings(**arguments)
        for multiplier in [0, float('inf'), float('nan')]:
            with self.assertRaises(ValidationError):
                TrainingSettings(pixel_correlation_lr_multiplier=multiplier)
        model = HatchFinder(self.config())
        with self.assertRaisesRegex(ValueError, 'batch_size=1'):
            model(torch.ones(2, 3, 32, 32), torch.ones(2, 1, 32, 32), torch.ones(2, 3, 16, 16))
        config = self.config()
        config.training.batch_size = 2
        with self.assertRaisesRegex(ValueError, 'batch_size=1'):
            Train(config)


if __name__ == '__main__':
    unittest.main()
