"""Unit and smoke tests for the ReDy framework."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from redy.allocator import (
    AllocationStats,
    CausalBaselineAllocator,
    ReDyAllocator,
    compute_dynamics_residual,
    compute_input_variation,
    extract_representation,
    predict_representation,
)
from redy.distillation import phase_a_state_loss, phase_b_state_loss
from redy.models.lightweight_block import LightweightBlock, build_lightweight_blocks
from redy.models.redy_evrt_detr import LightweightEvRTDETRPath


class TestLightweightBlock(unittest.TestCase):
    def test_rvt_parameter_count_matches_paper(self) -> None:
        # Paper Section "Lightweight Backbone Distillation": 0.362M params for RVT-B.
        blocks = build_lightweight_blocks([64, 128, 256, 512], channels_last=True)
        total_params = sum(p.numel() for p in blocks.parameters())
        self.assertEqual(total_params, 362_080)
        self.assertAlmostEqual(total_params / 1e6, 0.362, places=3)

    def test_shapes_nhwc_and_nchw(self) -> None:
        block_nhwc = LightweightBlock(dim=64, channels_last=True)
        x_nhwc = torch.randn(1, 16, 20, 64)
        y_nhwc = block_nhwc(x_nhwc)
        self.assertEqual(y_nhwc.shape, x_nhwc.shape)

        block_nchw = LightweightBlock(dim=64, channels_last=False)
        x_nchw = torch.randn(1, 64, 16, 20)
        y_nchw = block_nchw(x_nchw)
        self.assertEqual(y_nchw.shape, x_nchw.shape)


class TestLightweightEvRTDETRPath(unittest.TestCase):
    def test_parameter_breakdown_and_forward(self) -> None:
        # Appendix C.1 Table 1: ~0.57M + ~0.60M + ~1.79M = ~2.96M params.
        path = LightweightEvRTDETRPath(input_channels=20).eval()
        breakdown = path.parameter_breakdown()
        self.assertAlmostEqual(breakdown["lightweight_spatial_backbone"] / 1e6, 0.57, delta=0.01)
        self.assertAlmostEqual(breakdown["lightweight_hybrid_encoder"] / 1e6, 0.60, delta=0.01)
        self.assertAlmostEqual(breakdown["depthwise_separable_convlstm"] / 1e6, 1.79, delta=0.01)
        self.assertAlmostEqual(breakdown["complete_lightweight_path"] / 1e6, 2.96, delta=0.02)

        x = torch.randn(1, 20, 64, 64)
        memory = [
            [{"hidden": torch.zeros(1, 256, 8, 8), "cell": torch.zeros(1, 256, 8, 8)}],
            [{"hidden": torch.zeros(1, 256, 4, 4), "cell": torch.zeros(1, 256, 4, 4)}],
            [{"hidden": torch.zeros(1, 256, 2, 2), "cell": torch.zeros(1, 256, 2, 2)}],
        ]
        feats, new_mem, z_light = path(x, memory)
        self.assertEqual(len(feats), 3)
        self.assertEqual(len(new_mem), 3)
        self.assertEqual(z_light.shape, (256 * 3,))


class TestReDyAllocator(unittest.TestCase):
    def test_exact_linear_trajectory_has_zero_residual(self) -> None:
        z0 = torch.tensor([1.0, 2.0, 3.0, 4.0])
        z1 = torch.tensor([2.0, 3.0, 4.0, 5.0])
        z2 = torch.tensor([3.0, 4.0, 5.0, 6.0])
        z_hat = predict_representation(z1, z0)
        self.assertTrue(torch.allclose(z_hat, z2))
        residual = compute_dynamics_residual(z2, z1, z0)
        self.assertAlmostEqual(residual, 0.0, places=7)

    def test_algorithm2_init_max_interval_and_threshold_update(self) -> None:
        alloc = ReDyAllocator(
            target_budget=0.20,
            init_threshold=0.50,
            step_size=0.10,
            max_lightweight_steps=2,
        )
        stats = AllocationStats(num_sequences=1)

        # Windows 0 and 1: mandatory full backbone initialization.
        d0 = alloc.step(torch.tensor([1.0, 1.0]))
        stats.record(d0)
        self.assertEqual(d0.action, 1)
        self.assertTrue(d0.is_init_window)
        self.assertAlmostEqual(alloc.threshold, 0.50 + 0.10 * (1.0 - 0.20), places=6)

        d1 = alloc.step(torch.tensor([2.0, 2.0]))
        stats.record(d1)
        self.assertEqual(d1.action, 1)
        self.assertTrue(d1.is_init_window)

        # Windows 2 and 3: exact linear continuation -> residual=0 -> lightweight (a_t=0).
        d2 = alloc.step(torch.tensor([3.0, 3.0]))
        stats.record(d2)
        self.assertEqual(d2.action, 0)
        self.assertEqual(alloc.consecutive_lightweight_steps, 1)

        d3 = alloc.step(torch.tensor([4.0, 4.0]))
        stats.record(d3)
        self.assertEqual(d3.action, 0)
        self.assertEqual(alloc.consecutive_lightweight_steps, 2)

        # Window 4: residual=0, but m_t = 2 >= M = 2 -> forced full backbone invocation!
        d4 = alloc.step(torch.tensor([5.0, 5.0]))
        stats.record(d4)
        self.assertEqual(d4.action, 1)
        self.assertFalse(d4.triggered_by_residual)
        self.assertTrue(d4.triggered_by_max_interval)
        self.assertEqual(alloc.consecutive_lightweight_steps, 0)
        self.assertEqual(stats.forced_only_full, 1)

        # Window 5: large unexpected jump -> residual triggers full backbone!
        d5 = alloc.step(torch.tensor([50.0, -50.0]))
        stats.record(d5)
        self.assertEqual(d5.action, 1)
        self.assertTrue(d5.triggered_by_residual)
        self.assertFalse(d5.triggered_by_max_interval)

    def test_unconstrained_max_interval(self) -> None:
        alloc = ReDyAllocator(
            target_budget=0.20,
            init_threshold=10.0,
            step_size=0.0,
            max_lightweight_steps=None,
        )
        for i in range(10):
            d = alloc.step(torch.tensor([float(i + 1), float(i + 1)]))
            if i < 2:
                self.assertEqual(d.action, 1)
            else:
                self.assertEqual(d.action, 0)

    def test_causal_baselines(self) -> None:
        for method in CausalBaselineAllocator.METHODS:
            alloc = CausalBaselineAllocator(
                method=method,
                target_budget=0.20,
                init_threshold=0.5,
                step_size=0.01,
                max_lightweight_steps=5,
            )
            alloc.reset()
            for t in range(6):
                x = torch.ones(1, 4, 8, 8) * float(t + 1)
                z = torch.ones(16) * float(t + 1)
                decision = alloc.step(z_light=z, event_tensor=x)
                self.assertIn(decision.action, (0, 1))


class TestDistillationLosses(unittest.TestCase):
    def test_phase_a_and_phase_b_losses(self) -> None:
        h_l = [torch.zeros(1, 4, 2, 2, requires_grad=True) for _ in range(4)]
        c_l = [torch.zeros(1, 4, 2, 2, requires_grad=True) for _ in range(4)]
        h_f = [torch.ones(1, 4, 2, 2, requires_grad=True) for _ in range(4)]
        c_f = [2.0 * torch.ones(1, 4, 2, 2, requires_grad=True) for _ in range(4)]

        light_states = list(zip(h_l, c_l))
        teacher_states = list(zip(h_f, c_f))

        # Phase A: mean_l (|0 - 1| + 0.5 * |0 - 2|) = 1.0 + 1.0 = 2.0
        loss_a = phase_a_state_loss(light_states, teacher_states)
        self.assertAlmostEqual(float(loss_a.item()), 2.0, places=6)
        loss_a.backward()
        self.assertIsNotNone(h_l[0].grad)
        self.assertIsNone(h_f[0].grad)  # stop-gradient verified

        # Phase B: mean_l |0 - 1| = 1.0
        loss_b = phase_b_state_loss(light_states, teacher_states)
        self.assertAlmostEqual(float(loss_b.item()), 1.0, places=6)

    def test_representation_and_input_variation(self) -> None:
        feats = [torch.ones(1, 2, 3, 4), 2.0 * torch.ones(1, 2, 3, 8)]
        z = extract_representation(feats, channels_last=True)
        self.assertEqual(z.shape, (12,))
        self.assertAlmostEqual(float(z[:4].mean()), 1.0, places=6)
        self.assertAlmostEqual(float(z[4:].mean()), 2.0, places=6)

        v = compute_input_variation(torch.ones(1, 4, 4) * 2.0, torch.ones(1, 4, 4))
        self.assertAlmostEqual(v, 1.0, places=6)


class TestReDyRVTSmoke(unittest.TestCase):
    def test_wrapper_forward_and_checkpoint_roundtrip(self) -> None:
        from redy.models.redy_rvt import ReDyRVTDetector

        class _DummyLSTM(nn.Module):
            def forward(self, x: torch.Tensor, prev=None):
                h = x if prev is None else 0.5 * x + 0.5 * prev[0]
                c = h.clone()
                return h, c

        class _DummyStage(nn.Module):
            def __init__(self, in_c: int, out_c: int) -> None:
                super().__init__()
                self.conv = nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1)
                self.att_blocks = nn.ModuleList([nn.Identity()])
                self.lstm = _DummyLSTM()

            def downsample_cf2cl(self, x: torch.Tensor) -> torch.Tensor:
                return self.conv(x).permute(0, 2, 3, 1).contiguous()

        class _DummyBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.stage_dims = [8, 16]
                self.stages = nn.ModuleList([_DummyStage(4, 8), _DummyStage(8, 16)])

        class _DummyDetector(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = _DummyBackbone()
                self.head_proj = nn.Linear(16, 4)

            def forward_backbone(self, x: torch.Tensor, previous_states=None):
                states = []
                feats = {}
                cur = x
                for i, stage in enumerate(self.backbone.stages):
                    u = stage.downsample_cf2cl(cur)
                    q = u.permute(0, 3, 1, 2).contiguous()
                    prev = previous_states[i] if previous_states is not None else None
                    h, c = stage.lstm(q, prev)
                    states.append((h, c))
                    feats[i + 1] = h
                    cur = h
                return feats, states

            def forward_detect(self, backbone_features, targets=None):
                pooled = backbone_features[2].mean(dim=(2, 3))
                return self.head_proj(pooled), {}

        detector = _DummyDetector()
        redy = ReDyRVTDetector(detector, freeze_full_detector=True).eval()
        allocator = ReDyAllocator(target_budget=0.20, init_threshold=0.5, step_size=0.05)

        states = None
        for _ in range(5):
            x = torch.randn(1, 4, 16, 16)
            preds, states, decision = redy.forward_step(x, states, allocator)
            self.assertEqual(preds.shape, (1, 4))
            self.assertEqual(len(states), 2)
            self.assertIn(decision.action, (0, 1))

        # Verify checkpoint save/load roundtrip (without leaving files behind).
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "lightweight_test.pt"
            redy.save_lightweight_checkpoint(ckpt_path)
            redy.load_lightweight_checkpoint(ckpt_path)


if __name__ == "__main__":
    unittest.main()
