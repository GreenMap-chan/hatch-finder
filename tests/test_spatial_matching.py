import io
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from pydantic import ValidationError
from torch import nn

from hatchfinder import Config, HatchFinder, ModelSettings
from hatchfinder.architecture_transfer import transfer_weights
from hatchfinder.losses import get_loss
from hatchfinder.cross_attention import spatial_token_grid
from hatchfinder.spatial_transformer import SpatialTransformer, _window_attention


def small_model(**overrides):
    settings = ModelSettings(
        matcher_channels=[16], cross_attention=dict(hatch_scales=[0.5, 1, 2]),
        levels=[
            dict(drawing=dict(channels=8, residual_blocks=0), hatch=dict(channels=8, pool_size=2),
                 matching=dict(dim=8, feature_dim=4, lightweight=True)),
            dict(drawing=dict(channels=16, residual_blocks=0, transformer=dict(
                     num_heads=2, num_blocks=3, window_size=4, global_downsample=3)),
                 hatch=dict(channels=16, pool_size=3, residual_blocks=0,
                            transformer=dict(num_heads=2, downsample=2, min_axis_tokens=3)),
                 matching=dict(dim=16, feature_dim=8, initial_gate=1., cross_attention=dict(
                     num_heads=2, downsample=2, token_budget=16))),
        ],
    )
    return HatchFinder(Config(model=settings), device="cpu", **overrides)


class MeanTokens(nn.Module):
    def forward(self, tokens):
        return tokens.mean(dim=1, keepdim=True).expand_as(tokens)


class SpatialMatchingTests(unittest.TestCase):
    def test_grid_preserves_thin_axis_and_never_upsamples(self):
        self.assertEqual(spatial_token_grid(8, 32, 36), (3, 12))
        self.assertEqual(spatial_token_grid(40, 40, 36), (6, 6))
        self.assertEqual(spatial_token_grid(2, 400, 16), (2, 8))
        self.assertEqual(spatial_token_grid(1, 3, 36), (1, 3))
        for h in (1, 2, 5, 19, 53):
            for w in (1, 4, 19, 72):
                for budget in (1, 3, 7, 16, 36):
                    rows, cols = spatial_token_grid(h, w, budget)
                    self.assertTrue(1 <= rows <= h and 1 <= cols <= w and rows * cols <= budget)
                    self.assertEqual((cols, rows), spatial_token_grid(w, h, budget))

    def test_spatial_memory_is_independent_of_global_pool(self):
        first = small_model().eval()
        second = small_model(levels=[{"hatch": {"pool_size": 1}}] * 2).eval()
        second.hatch_encoder.load_state_dict(first.hatch_encoder.state_dict())
        second.cross_attention.load_state_dict(first.cross_attention.state_dict())
        hatch = torch.rand(1, 3, 7, 41)
        with torch.no_grad():
            global_a, local_a = first._encode_hatch(hatch)
            global_b, local_b = second._encode_hatch(hatch)
        self.assertFalse(torch.allclose(global_a[-1], global_b[-1]))
        for tokens_a, tokens_b in zip(local_a["1"], local_b["1"], strict=True):
            torch.testing.assert_close(tokens_a, tokens_b, rtol=0, atol=0)

    def test_adaptive_pooling_per_axis_restores_original_size(self):
        block = SpatialTransformer(8, 2, downsample=2, min_axis_tokens=6)
        seen = []
        block.transformer.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[1]))
        for shape in ((8, 32), (32, 8), (1, 7), (15, 17)):
            x = torch.rand(1, 8, *shape)
            self.assertEqual(block(x).shape, x.shape)
        self.assertEqual(seen, [8 * 16, 16 * 8, 7, 8 * 9])

    def test_shifted_edge_windows_match_clipped_reference(self):
        for h, w in ((7, 13), (1, 9), (3, 4), (8, 8)):
            x = torch.rand(2, h, w, 3)
            for shifted in (False, True):
                actual = _window_attention(x, MeanTokens(), 4, shifted)
                expected = torch.empty_like(x)
                dy, dx = (2 if shifted and h > 4 else 0), (2 if shifted and w > 4 else 0)
                for y in range(-dy, h, 4):
                    for col in range(-dx, w, 4):
                        region = x[:, max(0, y):y + 4, max(0, col):col + 4]
                        expected[:, max(0, y):y + 4, max(0, col):col + 4] = region.mean((1, 2), keepdim=True)
                torch.testing.assert_close(actual, expected)

    def test_coarse_global_block_adds_only_its_update(self):
        block = SpatialTransformer(8, 2, num_blocks=3, window_size=4, global_downsample=3)
        block.transformer.layers = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Identity()])
        tokens = torch.rand(2, 7 * 13, 8)
        torch.testing.assert_close(block._windowed_transformer(tokens, 7, 13), tokens, rtol=0, atol=0)
        block.transformer.layers[-1] = MeanTokens()
        impulse = torch.zeros_like(tokens)
        impulse[:, 0] = 1
        self.assertTrue((block._windowed_transformer(impulse, 7, 13)[:, -1] > 0).all())

    def test_scale_fusion_can_reject_all_or_permute_candidates(self):
        branch = small_model().cross_attention["1"].eval()
        drawing = torch.rand(1, 16, 5, 11)
        tokens = [branch.encode_hatch(torch.rand(1, 16, 3, w)) for w in (5, 13)]
        with torch.no_grad():
            enabled = branch(drawing, tokens)
            torch.testing.assert_close(enabled, branch(drawing, tokens[::-1]))
            self.assertGreater(enabled.abs().max().item(), 1e-5)
            branch.scale_score.bias.fill_(-80)
            self.assertLess(branch(drawing, tokens).abs().max().item(), 1e-25)

    def test_singleton_scales_are_deduplicated_and_skip_unused_levels(self):
        model = small_model(cross_attention=dict(hatch_scales=[0.1, 0.15]), levels=[
            {"matching": {"cross_attention": {"num_heads": 2}}},
            {"matching": {"cross_attention": None}},
        ])
        hatch = torch.randn(1, 3, 5, 7, requires_grad=True)
        with patch.object(model.hatch_encoder, "forward", wraps=model.hatch_encoder.forward) as encode, \
             patch.object(model.hatch_encoder.blocks[1], "forward", wraps=model.hatch_encoder.blocks[1].forward) as deep:
            vectors, tokens = model._encode_hatch(hatch)
        self.assertEqual(encode.call_count, 2)  # Native for FiLM plus one distinct local size.
        self.assertEqual(deep.call_count, 1)
        self.assertEqual(len(tokens["0"]), 1)
        self.assertEqual(tokens["0"][0].shape[1], 1)
        (vectors[-1].sum() + tokens["0"][0].sum()).backward()
        self.assertTrue(torch.isfinite(hatch.grad).all())

    def test_backward_negative_and_positive_then_weight_roundtrip(self):
        torch.manual_seed(51)
        model = small_model()
        drawing = torch.rand(2, 3, 31, 45)
        mask = torch.zeros(2, 1, 31, 45)
        mask[:, :, 3:21, 2:30] = 1
        target = torch.zeros_like(mask)
        target[0, :, 9:17, 7:25] = 1
        hatch = torch.rand(2, 3, 5, 27, requires_grad=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        logits = model(drawing, mask, hatch)
        self.assertEqual(logits.shape, target.shape)
        loss, _, _ = get_loss(logits, target, mask)
        loss.backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertGreater(hatch.grad.abs().sum().item(), 0)
        optimizer.step()
        with io.BytesIO() as buffer:
            model.save_weights(buffer)
            buffer.seek(0)
            loaded = HatchFinder(load_model_path=buffer, device="cpu").eval()
        with torch.inference_mode():
            torch.testing.assert_close(model.eval()(drawing, mask, hatch), loaded(drawing, mask, hatch),
                                       rtol=0, atol=0)

    def test_public_inference_reuses_all_scales_and_respects_roi(self):
        model = small_model().eval()
        drawing = Image.new("RGB", (37, 29), "white")
        mask = Image.new("L", drawing.size)
        mask.paste(255, (3, 4, 28, 17))
        hatch = Image.new("RGB", (19, 5), "gray")
        for precision in ("fp32", "bf16"):
            model.clear_inference_cache()
            kwargs = dict(imgsz=(40, 48), rect=False, precision=precision)
            uncached = model.infer(drawing, mask, hatch, **kwargs)
            branch = model.cross_attention["1"]
            with patch.object(model.hatch_encoder, "forward", wraps=model.hatch_encoder.forward) as legends, \
                 patch.object(model.drawing_encoder, "forward", wraps=model.drawing_encoder.forward) as tiles, \
                 patch.object(model.heatmap_decoder, "forward", wraps=model.heatmap_decoder.forward) as decoder, \
                 patch.object(branch.query_projection, "forward", wraps=branch.query_projection.forward) as queries:
                for drawing_key in ("a", "a", "b"):
                    result = model.infer(drawing, mask, hatch, drawing_key=drawing_key, hatch_key="h", **kwargs)
                    torch.testing.assert_close(uncached, result, rtol=0, atol=0)
                    self.assertEqual(result.shape, (1, 1, 29, 37))
                    self.assertEqual(result[..., :4, :].count_nonzero().item(), 0)
                    self.assertTrue(torch.isfinite(result).all())
                self.assertEqual((legends.call_count, tiles.call_count, decoder.call_count, queries.call_count),
                                 (3, 2, 3, 3))

    def test_transfer_keeps_coarse_block_and_reinitializes_changed_heads(self):
        source = small_model()
        expanded = small_model(
            levels=[{}, {
                "drawing": {"transformer": {"num_blocks": 4}},
                "matching": {"cross_attention": {"num_heads": 4}},
            }],
        )
        new_local = expanded.drawing_encoder.transformers["1"].transformer.layers[2].linear1.weight
        before_local = new_local.detach().clone()
        new_query = expanded.cross_attention["1"].query_projection.weight
        before_query = new_query.detach().clone()
        with io.BytesIO() as buffer:
            source.save_weights(buffer)
            buffer.seek(0)
            transfer_weights(expanded, buffer)
        old_global = source.drawing_encoder.transformers["1"].transformer.layers[-1].linear1
        new_global = expanded.drawing_encoder.transformers["1"].transformer.layers[-1].linear1
        torch.testing.assert_close(old_global.weight, new_global.weight, rtol=0, atol=0)
        torch.testing.assert_close(before_local, new_local, rtol=0, atol=0)
        torch.testing.assert_close(before_query, new_query, rtol=0, atol=0)

    def test_invalid_combinations(self):
        for options in (dict(cross_attention=dict(hatch_scales=[])), dict(cross_attention=dict(hatch_scales=[1, 1])),
                        dict(cross_attention=dict(hatch_scales=[float("nan")])),
                        dict(cross_attention=dict(hatch_scales=[0])),
                        dict(levels=[{}, {"matching": {"cross_attention": None}}]),
                        dict(levels=[{}, {"matching": {"cross_attention": {"token_budget": 0}}}]),
                        dict(levels=[{}, {"drawing": {"transformer": {"window_size": None}}}]),
                        dict(levels=[{}, {"drawing": {"transformer": {"window_size": 4, "num_blocks": 1}}}])):
            with self.subTest(options=options), self.assertRaises(ValidationError):
                small_model(**options)
