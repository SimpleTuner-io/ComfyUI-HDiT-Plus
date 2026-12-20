import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from hdit_plus.attention import flex_neighborhood, neighborhood
from hdit_plus.model import Config, HDiTPlus, _patchify, _rotary, _unpatchify
from hdit_plus.sampling import euler, prepare_reference, schedule
from hdit_plus.text import encode, siglip_prompt
from hdit_plus.weights import load_model


def tiny(**options):
    config = Config(
        width_multiplier=1,
        patch_size=2,
        base_widths=(64, 64, 32),
        local_depth=1,
        coarse_depth=5,
        window_size=3,
        **options,
    )
    return HDiTPlus(config).eval()


def dense(q, k, v, grid, window):
    height, width = grid
    positions = torch.arange(height * width, device=q.device)
    allowed = True
    for pos, size in ((positions // width, height), (positions % width, width)):
        start = (pos - window // 2).clamp(0, size - window)
        allowed = allowed & (pos >= start[:, None]) & (pos < start[:, None] + window)
    return F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=allowed)


class AttentionTests(unittest.TestCase):
    def test_flex_edges_corners_and_strip_seams(self):
        gen = torch.Generator().manual_seed(11)
        for grid, window in [((6, 8), 3), ((7, 9), 4), ((33, 36), 7)]:
            with self.subTest(grid=grid):
                qkv = torch.randn(3, 1, 2, grid[0] * grid[1], 64, generator=gen)
                result = flex_neighborhood(*qkv, grid, window)
                torch.testing.assert_close(result, dense(*qkv, grid, window), atol=2e-6, rtol=2e-5)

    @unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires NVIDIA CuTe")
    def test_cute_shifted_windows(self):
        gen = torch.Generator().manual_seed(12)
        qkv = torch.randn(3, 1, 3, 16 * 24, 64, generator=gen).to("cuda", torch.bfloat16)
        actual = neighborhood(*qkv, (16, 24), 7)
        expected = dense(*qkv, (16, 24), 7)
        self.assertEqual(actual.dtype, qkv.dtype)
        torch.testing.assert_close(actual.float(), expected, atol=0.015, rtol=0.025)

    def test_kitchen_rope(self):
        import comfy_kitchen

        x = torch.randn(2, 3, 24, 64, generator=torch.Generator().manual_seed(2))
        rotary = _rotary(4, 6, x.device)
        q, k = comfy_kitchen.apply_rope(x, x.clone(), rotary)
        phase = torch.arange(24)[:, None]
        frequency = 10000 ** (-torch.arange(16) / 16)
        angles = torch.cat([(phase // 6) * frequency, (phase % 6) * frequency], dim=1)
        rotated = torch.view_as_complex(x.reshape(2, 3, 24, 32, 2)) * torch.polar(
            torch.ones_like(angles), angles
        )
        torch.testing.assert_close(q, torch.view_as_real(rotated).flatten(-2))
        torch.testing.assert_close(k, q)


class InferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_patches_and_alignment(self):
        image = torch.randn(2, 3, 8, 12)
        torch.testing.assert_close(_unpatchify(_patchify(image, 2), 4, 6, 2), image)
        model = tiny()
        with self.assertRaisesRegex(ValueError, "divisible"):
            model(image[:, :, :-1], torch.ones(2))
        with self.assertRaisesRegex(ValueError, "no reference"):
            model(image, torch.ones(2), reference=image)

    @torch.inference_mode()
    def test_edit_mixed_experts_and_intermediate_exits(self):
        model = tiny(
            deep_cross_attention=True,
            coarse_loops=2,
            expert_sigma_boundaries=(0.5,),
            expert_routing="fixed",
            reference_conditioning=True,
        )
        x = torch.randn(3, 3, 12, 16)
        ref = torch.randn_like(x)
        sigma = torch.tensor([1.0, 0.5, 0.8])
        siglip = torch.randn(3, 2, 1152)
        mask = torch.tensor([[1, 0], [0, 0], [1, 1]])
        self.assertEqual(model.route(sigma, ()).tolist(), [1, 0, 1])
        results = model(x, sigma, siglip, mask, reference=ref, return_loop_predictions=True)
        self.assertEqual(len(results), 2)
        for row, expert in enumerate((1, 0, 1)):
            s = slice(row, row + 1)
            expected = model.experts[expert](x[s], sigma[s], siglip[s], mask[s], reference=ref[s])
            torch.testing.assert_close(results[-1][s], expected, atol=1e-3, rtol=0.01)
        self.assertFalse(torch.equal(results[0], results[1]))
        self.assertFalse(torch.equal(results[-1], model(x, sigma, siglip, mask)))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            model(x, sigma, coarse_loops=0)

    def test_learned_router_limits_and_masks(self):
        model = tiny(expert_sigma_boundaries=(0.25, 0.5, 0.75))
        values = torch.randn(2, 3, 768)
        mask = torch.tensor([[1, 0, 1], [0, 0, 0]])
        sigma = torch.tensor([0.1, 0.99])
        streams = (None, None, values, mask)
        self.assertEqual(model.route(sigma, streams).tolist(), [0, 3])
        with torch.no_grad():
            model.router.scores.weight.normal_()
        logits = model.router(sigma, *streams)
        self.assertEqual(
            torch.isfinite(logits).tolist(), [[True, True, False, False], [False, False, True, True]]
        )
        values[~mask.bool()] = torch.nan
        torch.testing.assert_close(model.router(sigma, *streams), logits)

    def test_prompt_and_missing_streams(self):
        self.assertEqual(siglip_prompt(' {"high_level_description":"sunset"}'), "sunset")
        self.assertEqual(siglip_prompt("{bad"), "{bad")
        self.assertEqual(encode((None, None), "", True), (None,) * 4)
        model = tiny(text_attention_interval=2)
        self.assertIsNone(model.encoder[0].text_attention)
        self.assertIsNotNone(model.coarse[1].text_attention)
        h = torch.zeros(2, 1, 64)
        data, mask = model._context(h, None, None, torch.ones(2, 2, 768), torch.tensor([[1, 1], [0, 0]]))
        torch.testing.assert_close(data[1, 0], model.null_text)
        self.assertEqual(mask[1].flatten().tolist(), [True, False])

    def test_reference_broadcast(self):
        x = torch.rand(1, 8, 12, 4)
        rgb = prepare_reference(x, 2, 8, 12)
        self.assertEqual(rgb.shape, (2, 3, 8, 12))
        torch.testing.assert_close(rgb[1].movedim(0, -1), 2 * x[0, :, :, :3] - 1)
        with self.assertRaisesRegex(ValueError, "one per output"):
            prepare_reference(x.repeat(2, 1, 1, 1), 3, 8, 12)

    def test_shifted_grid_and_positive_routing_for_cfg(self):
        sigmas = schedule(30, 3.0)
        self.assertEqual((len(sigmas), sigmas[0], sigmas[-1]), (31, 1, 0))
        self.assertAlmostEqual(sigmas[-2], 9 / 1008)
        model = Mock()
        model.route.return_value = torch.tensor([1])
        image = torch.ones(1, 3, 8, 8)
        model.side_effect = [image, image * 0, image * 2, image]
        pos, neg = (image,), (image * 0,)
        result = euler(model, image, [1, 0.5, 0], pos, neg, 3, None, None, Mock())
        torch.testing.assert_close(result, image * 4)
        torch.testing.assert_close(model.call_args_list[2].args[0], image * 2)
        for call in model.call_args_list:
            self.assertIs(call.kwargs["expert_ids"], model.route.return_value)
        for call in model.route.call_args_list:
            self.assertIs(call.args[1], pos)

    def test_previews_show_first_guided_clean_prediction_each_step(self):
        image = torch.ones(2, 3, 1, 2, dtype=torch.bfloat16)
        positive = torch.zeros_like(image)
        positive[0, :, 0] = torch.tensor([[-1, 0.25], [0, -0.25], [1, 0]])
        model = Mock(side_effect=[positive, image * 0, image * 0, image * 0])
        progress = Mock()
        result = euler(model, image, [1, 0.5, 0], (), (), 2, None, None, progress, previews=True)
        updates = progress.update_absolute.call_args_list
        self.assertEqual([c.args[:2] for c in updates], [(1, 2), (2, 2)])
        fmt, first, size = updates[0].args[2]
        self.assertEqual((fmt, size, first.mode, first.size), ("JPEG", 512, "RGB", (2, 1)))
        self.assertEqual(first.getpixel((0, 0)), (0, 128, 255))
        self.assertEqual(first.getpixel((1, 0)), (191, 64, 128))
        self.assertEqual(updates[1].args[2][1].getpixel((0, 0)), (128, 128, 128))
        torch.testing.assert_close(result, torch.zeros_like(image))

    def test_disabled_previews_skip_conversion_and_report_progress(self):
        image = torch.zeros(1, 3, 1, 1)
        progress = Mock()
        with patch("hdit_plus.sampling.preview_image") as convert:
            euler(Mock(return_value=image), image, [1, 0.5, 0], (), (), 1, None, None, progress)
        convert.assert_not_called()
        updates = progress.update_absolute.call_args_list
        self.assertEqual([c.args for c in updates], [(1, 2, None), (2, 2, None)])

    def test_local_strict_checkpoint(self):
        model = tiny()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "custom.safetensors"
            save_file(model.state_dict(), path)
            path.with_suffix(".json").write_text(json.dumps(vars(model.config)))
            with (
                patch("hdit_plus.weights.folder_paths.get_full_path_or_raise", return_value=str(path)),
                patch("hdit_plus.weights.hub_file", side_effect=AssertionError),
            ):
                loaded = load_model(path.name, "float32")
                torch.testing.assert_close(loaded.model.state_dict(), model.state_dict())
                save_file({"unknown": torch.ones(1)}, path)
                with self.assertRaisesRegex(RuntimeError, "Missing key"):
                    load_model(path.name, "float32")
