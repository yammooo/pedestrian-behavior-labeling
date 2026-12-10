import unittest
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from pedestrian_behavior.models.e005 import ARMS, _frame_chunks, build_model


PROFILE = {"frame_chunk": 1, "frame_tokens": 1024, "ordinary_tokens": 1}


def tokens(rows, width):
    return torch.randn(rows, width, dtype=torch.float16) if rows else torch.zeros(0, width, dtype=torch.float16)


def batch_for(arm):
    torch.manual_seed(20)
    flags = torch.tensor([
        [1, 1, 1], [1, 0, 0], [1, 1, 0],
        [1, 1, 1], [float("nan"), float("nan"), float("nan")],
        [float("nan"), float("nan"), float("nan")],
    ], dtype=torch.float32)
    flags = flags.reshape(2, 3, 3)
    selected_flags = {"g": flags[..., :1], "g-rgb": flags[..., :2],
                      "g-utonia": flags[..., [0, 2]], "g-rgb-utonia": flags}
    result = {"geometry": torch.randn(2, 3, 20),
              "flags": selected_flags[arm],
              "lengths": torch.tensor([3, 1], dtype=torch.int64)}
    result["geometry"][1, 1:] = float("nan")
    if "rgb" in arm:
        result["rgb_frames"] = [tokens(256, 772), tokens(0, 772), tokens(256, 772),
                                tokens(256, 772), tokens(0, 772), tokens(0, 772)]
    if "utonia" in arm:
        result["lidar_levels"] = ([tokens(2, 77), tokens(0, 77), tokens(0, 77), tokens(3, 77), tokens(0, 77), tokens(0, 77)],
                                  [tokens(3, 221), tokens(0, 221), tokens(0, 221), tokens(2, 221), tokens(0, 221), tokens(0, 221)])
    return result


class E005ModelTest(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, old)

    def test_forward_backward_masks_and_cached_fp16(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = build_model(arm, PROFILE).eval()
                batch = batch_for(arm)
                captured = []
                hook = model.fusion.register_forward_pre_hook(lambda _m, args: captured.append(args[0].detach()))
                with patch("pedestrian_behavior.models.e005.checkpoint", wraps=torch_checkpoint) as calls:
                    logits = model(batch)
                    self.assertEqual(calls.call_count, 0)
                hook.remove()
                self.assertEqual(tuple(logits.shape), (2, 3, 4))
                self.assertTrue(torch.isfinite(logits).all())
                self.assertTrue(torch.equal(logits[1, 1:], torch.zeros_like(logits[1, 1:])))
                single = {"geometry": batch["geometry"][1:2, :1], "flags": batch["flags"][1:2, :1],
                          "lengths": torch.tensor([1])}
                if model.rgb is not None:
                    single["rgb_frames"] = [batch["rgb_frames"][3]]
                if model.lidar is not None:
                    single["lidar_levels"] = ([batch["lidar_levels"][0][3]], [batch["lidar_levels"][1][3]])
                self.assertTrue(torch.allclose(logits[1, 0], model(single)[0, 0], atol=1e-6, rtol=1e-6))
                fused = captured[0]
                if model.rgb is not None:
                    self.assertTrue(torch.equal(fused[0, 1, 64:192], torch.zeros(128)))
                if model.lidar is not None:
                    start = 192 if model.rgb is not None else 64
                    self.assertTrue(torch.equal(fused[0, 1, start:start + 128], torch.zeros(128)))
                    self.assertTrue(torch.equal(fused[0, 2, start:start + 128], torch.zeros(128)))
                model.train()
                with patch("pedestrian_behavior.models.e005.checkpoint", wraps=torch_checkpoint) as calls:
                    model(batch, mode="ordinary")
                    self.assertEqual(calls.call_count, 0)
                    model(batch).square().mean().backward()
                    if model.rgb is not None or model.lidar is not None:
                        self.assertGreater(calls.call_count, 0)
                    else:
                        self.assertEqual(calls.call_count, 0)
                if model.rgb is not None:
                    self.assertIsNotNone(model.rgb.seed.grad)
                    self.assertGreater(model.rgb.seed.grad.abs().sum().item(), 0.)
                    self.assertGreater(model.rgb.project.weight.grad.abs().sum().item(), 0.)
                if model.lidar is not None:
                    self.assertGreater(model.lidar.seed.grad.abs().sum().item(), 0.)
                    self.assertGreater(model.lidar.stage3.weight.grad.abs().sum().item(), 0.)
                    self.assertGreater(model.lidar.stage5.weight.grad.abs().sum().item(), 0.)

    def test_valid_lidar_uses_available_level_tokens(self):
        model = build_model("g-rgb-utonia", PROFILE).eval()
        batch = batch_for("g-rgb-utonia")
        batch["lidar_levels"][0][0] = tokens(0, 77)
        self.assertTrue(torch.isfinite(model(batch)).all())

    def test_branch_supervision_is_opt_in_and_preserves_default_state(self):
        torch.manual_seed(41)
        default = build_model("g-rgb-utonia", PROFILE).eval()
        rng = torch.get_rng_state()
        torch.manual_seed(41)
        explicit_default = build_model("g-rgb-utonia", PROFILE | {"branch_supervision": False}).eval()
        torch.manual_seed(41)
        with_auxiliary = build_model("g-rgb-utonia", PROFILE | {"branch_supervision": True}).eval()
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertFalse(default.branch_supervision)
        self.assertEqual(default.state_dict().keys(), explicit_default.state_dict().keys())
        for actual, expected in zip(default.state_dict().values(), explicit_default.state_dict().values()):
            torch.testing.assert_close(actual, expected)
        batch = batch_for("g-rgb-utonia")
        torch.testing.assert_close(default(batch), explicit_default(batch))
        torch.testing.assert_close(default(batch), with_auxiliary(batch))
        with self.assertRaisesRegex(ValueError, "disabled"):
            default(batch, auxiliary=True)
        with self.assertRaisesRegex(ValueError, "full g-rgb-utonia"):
            build_model("g-rgb", PROFILE | {"branch_supervision": True})

    def test_framewise_mlp_count_seed_and_independent_frames(self):
        profile = PROFILE | {"temporal": "framewise-mlp"}
        torch.manual_seed(41)
        default = build_model("g-rgb-utonia", PROFILE).eval()
        default_rng = torch.get_rng_state()
        torch.manual_seed(41)
        framewise = build_model("g-rgb-utonia", profile).eval()
        self.assertTrue(torch.equal(torch.get_rng_state(), default_rng))
        self.assertEqual(sum(p.numel() for p in default.temporal.parameters()), 198272)
        self.assertEqual(sum(p.numel() for p in framewise.temporal.parameters()), 198275)
        self.assertEqual(sum(p.numel() for p in framewise.parameters()), 782663)
        self.assertEqual(framewise.profile["temporal"], "framewise-mlp")
        for name, value in default.state_dict().items():
            if not name.startswith("temporal."):
                torch.testing.assert_close(framewise.state_dict()[name], value)

        batch = batch_for("g-rgb-utonia")
        model = build_model("g-rgb-utonia", profile).eval()
        restored = build_model("g-rgb-utonia", profile).eval()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored(batch), model(batch))

        frame = torch.randn(1, 3, 128)
        valid = torch.tensor([[True, True, False]])
        changed_context = frame.clone()
        changed_context[:, (0, 2)] += 5.
        expected = model.temporal(frame, valid)
        actual = model.temporal(changed_context, valid)
        torch.testing.assert_close(actual[:, 1], expected[:, 1])
        self.assertTrue(torch.equal(actual[:, 2], torch.zeros_like(actual[:, 2])))

    def test_auxiliary_heads_tap_pre_dropout_and_isolate_gradients(self):
        model = build_model("g-rgb-utonia", PROFILE | {"branch_supervision": True}).train()
        batch = batch_for("g-rgb-utonia")
        rgb_inputs, lidar_inputs = [], []
        rgb_hook = model.rgb_norm.register_forward_hook(lambda _m, _i, output: rgb_inputs.append(output))
        lidar_hook = model.lidar_norm.register_forward_hook(lambda _m, _i, output: lidar_inputs.append(output))
        main, rgb_logits, lidar_logits = model(batch, mode="ordinary", auxiliary=True)
        rgb_hook.remove()
        lidar_hook.remove()
        self.assertEqual(tuple(main.shape), (2, 3, 4))
        self.assertEqual(tuple(rgb_logits.shape), (2, 3, 4))
        self.assertEqual(tuple(lidar_logits.shape), (2, 3, 4))
        valid = torch.arange(3)[None] < batch["lengths"][:, None]
        torch.testing.assert_close(rgb_logits[valid], model.rgb_aux_head(rgb_inputs[0])[valid])
        torch.testing.assert_close(lidar_logits[valid], model.lidar_aux_head(lidar_inputs[0])[valid])

        model.zero_grad(set_to_none=True)
        _, rgb_logits, _ = model(batch, mode="ordinary", auxiliary=True)
        rgb_logits.square().sum().backward()
        self.assertGreater(model.rgb_aux_head.weight.grad.abs().sum().item(), 0.)
        self.assertGreater(model.rgb.project.weight.grad.abs().sum().item(), 0.)
        self.assertIsNone(model.lidar_aux_head.weight.grad)
        self.assertIsNone(model.lidar.stage3.weight.grad)
        for module in (model.geometry, model.fusion, model.temporal):
            self.assertTrue(all(parameter.grad is None for parameter in module.parameters()))

        model.zero_grad(set_to_none=True)
        _, _, lidar_logits = model(batch, mode="ordinary", auxiliary=True)
        lidar_logits.square().sum().backward()
        self.assertGreater(model.lidar_aux_head.weight.grad.abs().sum().item(), 0.)
        self.assertGreater(model.lidar.stage3.weight.grad.abs().sum().item(), 0.)
        self.assertIsNone(model.rgb_aux_head.weight.grad)
        self.assertIsNone(model.rgb.project.weight.grad)
        for module in (model.geometry, model.fusion, model.temporal):
            self.assertTrue(all(parameter.grad is None for parameter in module.parameters()))

    def test_recompute_matches_ordinary_outputs_and_gradients(self):
        model = build_model("g-rgb", PROFILE).train()
        batch = batch_for("g-rgb")
        torch.manual_seed(31)
        ordinary = model(batch, mode="ordinary")
        ordinary.square().mean().backward()
        expected = ordinary.detach().clone()
        expected_grads = [parameter.grad.detach().clone() for parameter in model.parameters()]

        model.zero_grad(set_to_none=True)
        torch.manual_seed(31)
        recomputed = model(batch, mode="recompute")
        recomputed.square().mean().backward()
        self.assertTrue(torch.allclose(recomputed, expected, atol=1e-6, rtol=1e-6))
        for actual, expected in zip((p.grad for p in model.parameters()), expected_grads):
            self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))

    def test_folded_attention_preserves_full_model_outputs_and_gradients(self):
        arm = "g-rgb-utonia"
        batch = batch_for(arm)
        profile = PROFILE | {"frame_chunk": 4}
        standard = build_model(arm, profile).train()
        folded = build_model(arm, profile | {"fold_single_query": True}).train()
        folded.load_state_dict(standard.state_dict())
        torch.manual_seed(5)
        expected = standard(batch)
        expected.square().mean().backward()
        torch.manual_seed(5)
        actual = folded(batch)
        actual.square().mean().backward()
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        for candidate, reference in zip(folded.parameters(), standard.parameters()):
            torch.testing.assert_close(candidate.grad, reference.grad, atol=2e-6, rtol=2e-5)

    def test_packed_lidar_preserves_outputs_and_gradients(self):
        arm = "g-rgb-utonia"
        batch = batch_for(arm)
        batch["lidar_levels"][0][0] = tokens(0, 77)
        profile = PROFILE | {"frame_chunk": 4, "fold_single_query": True}
        standard = build_model(arm, profile).train()
        packed = build_model(arm, profile | {"pack_lidar_projection": True}).train()
        packed.load_state_dict(standard.state_dict())
        torch.manual_seed(5)
        expected = standard(batch)
        expected.square().mean().backward()
        torch.manual_seed(5)
        actual = packed(batch)
        actual.square().mean().backward()
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        for candidate, reference in zip(packed.parameters(), standard.parameters()):
            torch.testing.assert_close(candidate.grad, reference.grad, atol=2e-6, rtol=2e-5)

    def test_size_ordered_chunks_preserve_frame_positions_and_gradients(self):
        counts = [2, 9, 0, 9, 2, 2]
        ordered = list(_frame_chunks(counts, 3, 18, sort_by_size=True))
        self.assertEqual(ordered, [[1, 3], [0, 4, 5]])
        arm = "g-rgb-utonia"
        batch = batch_for(arm)
        batch["lidar_levels"][0][0] = tokens(0, 77)
        profile = PROFILE | {"fold_single_query": True}
        standard = build_model(arm, profile).eval()
        bucketed = build_model(arm, profile | {"frame_chunk": 4, "sort_frames_by_tokens": True}).eval()
        bucketed.load_state_dict(standard.state_dict())
        expected, actual = standard(batch), bucketed(batch)
        expected.square().mean().backward()
        actual.square().mean().backward()
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        for candidate, reference in zip(bucketed.parameters(), standard.parameters()):
            torch.testing.assert_close(candidate.grad, reference.grad, atol=2e-6, rtol=2e-5)

    def test_lidar_stage_tokens_remain_in_stage3_then_stage5_order(self):
        model = build_model("g-rgb-utonia", PROFILE).eval()
        batch = batch_for("g-rgb-utonia")
        batch["flags"] = torch.tensor([[[1., 1., 1.]]])
        batch["geometry"] = batch["geometry"][:1, :1]
        batch["lengths"] = torch.tensor([1], dtype=torch.int64)
        batch["rgb_frames"] = batch["rgb_frames"][:1]
        batch["lidar_levels"] = ([batch["lidar_levels"][0][0]], [batch["lidar_levels"][1][0]])
        expected = model.lidar.project_frames(
            [batch["lidar_levels"][0][0].float()], [batch["lidar_levels"][1][0].float()])[0]
        seen = []
        hook = model.lidar.k.register_forward_pre_hook(lambda _m, args: seen.append(args[0].detach().clone()))
        model(batch)
        hook.remove()
        self.assertEqual(tuple(seen[0].shape), (1, 5, 128))
        self.assertTrue(torch.allclose(seen[0][0], expected, atol=1e-6, rtol=1e-6))


if __name__ == "__main__":
    unittest.main()
