"""Unit tests for Counterfactual Null-Background Presence Calibration (CPPC)."""

import types
import unittest
from types import SimpleNamespace

import torch

from sam3.model.sam3_image import (
    Sam3Image,
    compute_presence_prior_shift,
    make_counterfactual_null_image,
)
from sam3.model.sam3_video_base import Sam3VideoBase


class _DummyBoxEmbed(torch.nn.Module):
    def forward(self, hs):
        return torch.zeros(hs.shape[0], hs.shape[1], hs.shape[2], 4, device=hs.device)


class _DummyDotProd(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self._logits = logits

    def forward(self, hs, prompt, prompt_mask):
        return self._logits


class TestPresenceCalibration(unittest.TestCase):
    def test_make_counterfactual_null_image_modes_and_affine_equivariance(self):
        # Construct high-frequency checkerboard + smooth color gradient in [0, 1]
        h, w = 128, 128
        yy = torch.linspace(0.0, 1.0, h).view(1, 1, h, 1)
        xx = torch.linspace(0.0, 1.0, w).view(1, 1, 1, w)
        checker = (((torch.arange(h).view(h, 1) // 4) + (torch.arange(w).view(1, w) // 4)) % 2).float()
        img01 = torch.cat(
            [
                0.7 * yy.expand(1, 1, h, w) + 0.3 * checker.view(1, 1, h, w),
                0.3 * xx.expand(1, 1, h, w) + 0.2 * checker.view(1, 1, h, w),
                0.2 * torch.ones(1, 1, h, w),
            ],
            dim=1,
        )
        img_norm = img01 * 2.0 - 1.0  # [-1, 1]

        # 1) Gray mode -> exact 0.0
        g = make_counterfactual_null_image(img_norm, null_type="gray")
        self.assertEqual(g.shape, img_norm.shape)
        self.assertTrue(torch.allclose(g, torch.zeros_like(img_norm)))

        # 2) Mean mode -> zero spatial variance, preserves mean
        m = make_counterfactual_null_image(img_norm, null_type="mean")
        self.assertLess(float(m.std(dim=(-2, -1)).max()), 1e-6)
        self.assertTrue(
            torch.allclose(m.mean(dim=(-2, -1)), img_norm.mean(dim=(-2, -1)), atol=1e-5)
        )

        # 3) Lowpass mode -> drastically reduces high-freq gradient energy & commutes with affine norm
        lp_norm = make_counterfactual_null_image(
            img_norm, null_type="lowpass", downscale_size=16, blur_kernel_size=21, blur_sigma=6.0
        )
        lp_01 = make_counterfactual_null_image(
            img01, null_type="lowpass", downscale_size=16, blur_kernel_size=21, blur_sigma=6.0
        )
        self.assertTrue(torch.allclose(lp_norm, lp_01 * 2.0 - 1.0, atol=1e-5))

        raw_grad = (img_norm[..., :, 1:] - img_norm[..., :, :-1]).abs().mean()
        lp_grad = (lp_norm[..., :, 1:] - lp_norm[..., :, :-1]).abs().mean()
        self.assertLess(float(lp_grad), 0.1 * float(raw_grad))

        # 4) 3D input preserves 3D shape
        lp_3d = make_counterfactual_null_image(img_norm[0], null_type="lowpass")
        self.assertEqual(lp_3d.shape, img_norm[0].shape)

    def test_compute_presence_prior_shift_one_sided_and_clamped(self):
        z_ref = torch.tensor([-1.5, -2.8, -5.8, -12.0])
        shift = compute_presence_prior_shift(z_ref, tau_ref=-2.8, max_shift=6.5)
        expected = torch.tensor([0.0, 0.0, 3.0, 6.5])
        self.assertTrue(torch.allclose(shift, expected, atol=1e-6))

    def _make_minimal_sam3_image(self, raw_dot_logits):
        m = Sam3Image.__new__(Sam3Image)
        torch.nn.Module.__init__(m)
        m.training = False
        m.use_dot_prod_scoring = True
        m.dot_prod_scoring = _DummyDotProd(raw_dot_logits)
        m.instance_dot_prod_scoring = None
        m.supervise_joint_box_scores = True
        m.detach_presence_in_joint_score = False
        m.transformer = SimpleNamespace(
            decoder=SimpleNamespace(
                dac=False,
                bbox_embed=_DummyBoxEmbed(),
                instance_bbox_embed=None,
            )
        )
        m.presence_calib_mode = "off"
        m.presence_calib_bias = None
        m.presence_calib_fixed_bias = 0.0
        m.presence_calib_clamp_max = 10.0
        m._presence_calib_bypass = False
        return m

    def test_update_scores_and_boxes_default_off_and_cppc_exactness(self):
        # (num_layers=1, bs=2, num_queries=3, 1)
        raw_dot = torch.tensor([[[[1.5], [-0.5], [2.0]], [[1.0], [0.0], [-1.0]]]])
        hs = torch.zeros(1, 2, 3, 8)
        ref_boxes = torch.full((1, 2, 3, 4), 0.5)
        dec_pres = torch.tensor([[[-5.0], [-1.0]]])  # prompt 0 shifted down, prompt 1 normal
        prompt = torch.zeros(4, 2, 8)
        prompt_mask = torch.zeros(2, 4, dtype=torch.bool)

        # 1) Default OFF matches exact official formula
        m = self._make_minimal_sam3_image(raw_dot)
        out_off = {}
        m._update_scores_and_boxes(out_off, hs, ref_boxes, prompt, prompt_mask, dec_pres)
        expected_prob_off = raw_dot[-1].sigmoid() * dec_pres[-1].sigmoid().unsqueeze(1)
        self.assertNotIn("raw_presence_logit_dec", out_off)
        self.assertTrue(
            torch.allclose(out_off["pred_logits"].sigmoid(), expected_prob_off, atol=1e-4)
        )

        # 2) CPPC with per-prompt shift [3.0, 0.0]
        m.presence_calib_mode = "cppc"
        m.presence_calib_bias = torch.tensor([3.0, 0.0])
        out_cppc = {}
        m._update_scores_and_boxes(out_cppc, hs, ref_boxes, prompt, prompt_mask, dec_pres)
        self.assertIn("raw_presence_logit_dec", out_cppc)
        self.assertTrue(torch.allclose(out_cppc["raw_presence_logit_dec"], dec_pres[-1]))
        expected_pres = torch.tensor([[-2.0], [-1.0]])
        self.assertTrue(torch.allclose(out_cppc["presence_logit_dec"], expected_pres))
        # Prompt 1 had shift 0.0 -> bitwise identical to official OFF!
        self.assertTrue(
            torch.equal(out_cppc["pred_logits"][1], out_off["pred_logits"][1])
        )
        # Prompt 0 improved monotonically
        self.assertGreater(
            float(out_cppc["pred_logits"][0, 2, 0].sigmoid()),
            float(out_off["pred_logits"][0, 2, 0].sigmoid()),
        )

        # 3) Bypass guard disables calibration during probing
        m._presence_calib_bypass = True
        out_byp = {}
        m._update_scores_and_boxes(out_byp, hs, ref_boxes, prompt, prompt_mask, dec_pres)
        self.assertTrue(torch.equal(out_byp["pred_logits"], out_off["pred_logits"]))

        # 4) no_presence mode sets presence_logit_dec to +10.0
        m._presence_calib_bypass = False
        m.presence_calib_mode = "no_presence"
        out_np = {}
        m._update_scores_and_boxes(out_np, hs, ref_boxes, prompt, prompt_mask, dec_pres)
        self.assertTrue(torch.allclose(out_np["presence_logit_dec"], torch.full((2, 1), 10.0)))

    def test_video_base_causal_caching_ema_and_prompt_switch(self):
        vb = Sam3VideoBase.__new__(Sam3VideoBase)
        torch.nn.Module.__init__(vb)
        vb.presence_calib_mode = "cppc_lowpass"
        vb.presence_calib_tau_ref = -2.8
        vb.presence_calib_max_shift = 6.5
        vb.presence_calib_fixed_bias = 0.0
        vb.presence_calib_refresh_every = 4
        vb.presence_calib_ema_alpha = 0.5
        vb.presence_calib_downscale_size = 16
        vb.presence_calib_blur_kernel_size = 31
        vb.presence_calib_blur_sigma = 8.0
        vb.record_presence_calib_stats = True

        probe_calls = []
        probe_values = [-6.8, -8.8, -2.0]

        class _DummyDet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.presence_calib_mode = "off"
                self.presence_calib_bias = None
                self.presence_calib_fixed_bias = 0.0

            def probe_presence_logit_on_null_image(self, ref_image, text_outputs, **kwargs):
                idx = len(probe_calls)
                probe_calls.append((kwargs["null_type"], float(ref_image.mean())))
                return torch.tensor([probe_values[idx]])

        vb.detector = _DummyDet()

        imgs = [torch.full((3, 32, 32), float(i) / 10.0) for i in range(10)]
        input_batch = SimpleNamespace(
            img_batch=imgs,
            find_inputs=[SimpleNamespace(text_ids=torch.tensor([0])) for _ in range(10)],
        )
        text_out = {"language_features": torch.zeros(4, 1, 8)}
        feature_cache = {}

        # Frame-0 CPPC probes ONCE across 6 frames
        for f in range(6):
            vb._prepare_detector_presence_calibration(
                f, input_batch, ("surgical instrument",), text_out, feature_cache
            )
        self.assertEqual(len(probe_calls), 1)
        self.assertAlmostEqual(float(vb.detector.presence_calib_bias[0]), 4.0, places=5)
        self.assertEqual(feature_cache["presence_calib_stats"]["num_probes"], 1)

        # Prompt change triggers new probe (z_ref = -8.8 -> shift = 6.0)
        vb._prepare_detector_presence_calibration(
            6, input_batch, ("surgical tool",), text_out, feature_cache
        )
        self.assertEqual(len(probe_calls), 2)
        self.assertAlmostEqual(float(vb.detector.presence_calib_bias[0]), 6.0, places=5)

        # EMA mode refreshes strictly causally every 4 frames
        probe_calls.clear()
        probe_values[:] = [-6.8, -8.8, -4.8]
        feature_cache = {}
        vb.presence_calib_mode = "cppc_lowpass_ema"
        for f in range(5):
            vb._prepare_detector_presence_calibration(
                f, input_batch, ("surgical instrument",), text_out, feature_cache
            )
        # Probed at f=0 (-6.8) and f=4 (-8.8) -> EMA z_ref = 0.5*(-6.8) + 0.5*(-8.8) = -7.8 -> shift = 5.0
        self.assertEqual(len(probe_calls), 2)
        self.assertAlmostEqual(float(vb.detector.presence_calib_bias[0]), 5.0, places=5)

    def test_probe_presence_handles_video_two_entry_text_batch(self):
        """Regression test: Sam3VideoInference encodes [text, 'visual'] (B=2) while find_input selects text_ids=[0] (B=1)."""
        m = self._make_minimal_sam3_image(torch.zeros(1, 1, 2, 1))
        recorded = {}

        class _FakeBackbone(torch.nn.Module):
            def forward_image(self, x):
                return {"vision_features": x}

        m.backbone = _FakeBackbone()
        m._device = torch.device("cpu")

        def _fake_encode_prompt(backbone_out, find_input, geometric_prompt):
            recorded["text_ids_len"] = int(find_input.text_ids.numel())
            recorded["geo_batch"] = int(geometric_prompt.box_embeddings.shape[1])
            return torch.zeros(2, 1, 8), torch.zeros(1, 2, dtype=torch.bool), backbone_out

        def _fake_run_encoder(backbone_out, find_input, prompt, prompt_mask):
            return (
                backbone_out,
                {
                    "encoder_hidden_states": torch.zeros(4, 1, 8),
                    "pos_embed": torch.zeros(4, 1, 8),
                    "padding_mask": torch.zeros(1, 4, dtype=torch.bool),
                },
                None,
            )

        def _fake_run_decoder(memory, pos_embed, src_mask, out, prompt, prompt_mask, encoder_out):
            # Bypass flag must be True during null probing!
            recorded["bypass_active"] = bool(m._presence_calib_bypass)
            out["presence_logit_dec"] = torch.tensor([[-6.25]])
            return out, None

        m._encode_prompt = _fake_encode_prompt
        m._run_encoder = _fake_run_encoder
        m._run_decoder = _fake_run_decoder

        from sam3.model.data_misc import FindStage

        fi = FindStage(
            img_ids=torch.tensor([0]),
            text_ids=torch.tensor([0]),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )
        text_outputs = {
            "language_features": torch.zeros(4, 2, 8),
            "language_mask": torch.zeros(2, 4, dtype=torch.bool),
        }
        z = m.probe_presence_logit_on_null_image(
            ref_image=torch.zeros(3, 32, 32),
            text_outputs=text_outputs,
            find_input=fi,
            null_type="lowpass",
        )
        self.assertEqual(recorded["text_ids_len"], 1)
        self.assertEqual(recorded["geo_batch"], 1)
        self.assertTrue(recorded["bypass_active"])
        self.assertFalse(m._presence_calib_bypass)
        self.assertEqual(tuple(z.shape), (1,))
        self.assertAlmostEqual(float(z[0]), -6.25, places=5)


if __name__ == "__main__":
    unittest.main()
