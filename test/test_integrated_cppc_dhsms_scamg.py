"""Integration & regression unit tests for unified CPPC + DH-SMS + SC-AMG in SAM3."""

import itertools
import unittest
from types import SimpleNamespace

import torch

from sam3.model.sam3_image import Sam3Image, Sam3ImageOnVideoMultiGPU
from sam3.model.sam3_tracker_base import NO_OBJ_SCORE, Sam3TrackerBase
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


class _DummyTracker(Sam3TrackerBase):
    """Minimal Sam3TrackerBase for CPU unit testing of SC-AMG switches & interactions."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.num_maskmem = 7
        self.max_obj_ptrs_in_encoder = 16
        self.use_memory_selection = True
        self.mf_threshold = 0.01
        self.hidden_dim = 8
        self.no_obj_ptr = torch.nn.Parameter(torch.full((1, 8), -0.5))

        self.memory_gating_mode = "off"
        self.memory_gating_force_recent = True
        self.memory_gating_min_score = 0.25
        self.memory_gating_ema_ratio = 0.55
        self.memory_gating_ema_momentum = 0.15
        self.memory_gating_min_iou = 0.50
        self.memory_gating_area_max_ratio = 3.5
        self.memory_gating_area_high_conf_bypass = 0.75
        self.absence_suppress_enable = False
        self.absence_logit_thresh = 1.8
        self.absence_iou_thresh = 0.55
        self.absence_eff_iou_thresh = 0.35
        self.record_memory_gating_stats = False
        self._last_memory_gating_log = {}


class _DummyDetector(Sam3ImageOnVideoMultiGPU):
    """Minimal Sam3ImageOnVideoMultiGPU bypassing heavyweight backbone creation."""

    def __init__(self, raw_dot_logits=None):
        torch.nn.Module.__init__(self)
        self.training = False
        self.rank = 0
        self.world_size = 1
        self.gather_backbone_out = False
        self.async_all_gather = False
        self.use_dot_prod_scoring = True
        self.dot_prod_scoring = _DummyDotProd(
            raw_dot_logits if raw_dot_logits is not None else torch.zeros(1, 1, 2, 1)
        )
        self.instance_dot_prod_scoring = None
        self.supervise_joint_box_scores = True
        self.detach_presence_in_joint_score = False
        self.transformer = SimpleNamespace(
            decoder=SimpleNamespace(
                dac=False,
                bbox_embed=_DummyBoxEmbed(),
                instance_bbox_embed=None,
            )
        )
        # Mirror Sam3Image.__init__ defaults
        self.presence_calib_mode = "off"
        self.presence_calib_bias = None
        self.presence_calib_fixed_bias = 0.0
        self.presence_calib_clamp_max = 10.0
        self._presence_calib_bypass = False


def _make_integrated_video_base(raw_dot_logits=None) -> Sam3VideoBase:
    det = _DummyDetector(raw_dot_logits=raw_dot_logits)
    trk = _DummyTracker()
    return Sam3VideoBase(
        detector=det,
        tracker=trk,
        score_threshold_detection=0.5,
        new_det_thresh=0.7,
    )


class TestIntegratedModules(unittest.TestCase):
    def test_all_eight_factorial_toggles_and_clean_reset(self):
        """Verify all 2^3 = 8 module combinations toggle cleanly without leaking state."""
        model = _make_integrated_video_base()

        # Default construction must match official SAM 3.0 (all OFF)
        init_cfg = model.get_integrated_module_config()
        self.assertFalse(init_cfg["cppc"]["enabled"])
        self.assertFalse(init_cfg["dhsms"]["enabled"])
        self.assertFalse(init_cfg["scamg"]["enabled"])
        self.assertEqual(model.detector.presence_calib_mode, "off")
        self.assertFalse(getattr(model.detector, "include_semantic_seg_in_buffer", True))
        self.assertEqual(model.tracker.memory_gating_mode, "off")
        self.assertFalse(model.tracker.absence_suppress_enable)

        # Cycle through all 8 combinations (including ON -> OFF transitions)
        for en_c, en_d, en_s in itertools.product([False, True], repeat=3):
            cfg = model.configure_integrated_modules(
                enable_cppc=en_c,
                enable_dhsms=en_d,
                enable_scamg=en_s,
            )
            self.assertEqual(cfg["cppc"]["enabled"], en_c)
            self.assertEqual(cfg["dhsms"]["enabled"], en_d)
            self.assertEqual(cfg["scamg"]["enabled"], en_s)

            # Detector CPPC state
            if en_c:
                self.assertEqual(model.presence_calib_mode, "cppc_lowpass_ema")
                self.assertEqual(model.detector.presence_calib_mode, "cppc")
            else:
                self.assertEqual(model.presence_calib_mode, "off")
                self.assertEqual(model.detector.presence_calib_mode, "off")
                self.assertIsNone(model.detector.presence_calib_bias)

            # Detector + VideoBase DH-SMS state
            self.assertEqual(
                getattr(model.detector, "include_semantic_seg_in_buffer", False), en_d
            )
            self.assertEqual(model.sem_birth_promo_enable, en_d)
            self.assertEqual(model.sem_residual_spawn_enable, en_d)
            self.assertEqual(model.sem_mask_refine_enable, en_d)
            self.assertEqual(model.sem_drift_atten_enable, en_d)

            # Tracker SC-AMG state
            if en_s:
                self.assertEqual(model.tracker.memory_gating_mode, "adaptive")
                self.assertTrue(model.tracker.memory_gating_force_recent)
                self.assertTrue(model.tracker.absence_suppress_enable)
            else:
                self.assertEqual(model.tracker.memory_gating_mode, "off")
                self.assertTrue(model.tracker.memory_gating_force_recent)
                self.assertFalse(model.tracker.absence_suppress_enable)
                self.assertEqual(model.tracker._last_memory_gating_log, {})

        # Final reset back to baseline (0, 0, 0) must leave zero residual state
        model.detector.presence_calib_bias = torch.tensor([4.2])
        model.tracker._last_memory_gating_log[5] = {"selected_non_cond_frames": [1]}
        cfg0 = model.configure_integrated_modules(
            enable_cppc=False, enable_dhsms=False, enable_scamg=False
        )
        self.assertFalse(cfg0["cppc"]["enabled"])
        self.assertFalse(cfg0["dhsms"]["enabled"])
        self.assertFalse(cfg0["scamg"]["enabled"])
        self.assertIsNone(model.detector.presence_calib_bias)
        self.assertEqual(model.tracker._last_memory_gating_log, {})

    def test_custom_per_module_overrides(self):
        """Verify sub-variant overrides (CPPC A2, DH-SMS A5 no-A4, SC-AMG A4 abs-only)."""
        model = _make_integrated_video_base()
        cfg = model.configure_integrated_modules(
            enable_cppc=True,
            enable_dhsms=True,
            enable_scamg=True,
            cppc_cfg={"mode": "cppc_lowpass"},
            dhsms_cfg={
                "mode": "custom",
                "sem_birth_promo_enable": True,
                "sem_residual_spawn_enable": True,
                "sem_mask_refine_enable": True,
                "sem_drift_atten_enable": False,
            },
            scamg_cfg={"mode": "off", "absence_suppress_enable": True},
        )
        self.assertEqual(cfg["cppc"]["mode"], "cppc_lowpass")
        self.assertTrue(cfg["dhsms"]["sem_mask_refine_enable"])
        self.assertFalse(cfg["dhsms"]["sem_drift_atten_enable"])
        self.assertEqual(cfg["scamg"]["memory_gating_mode"], "off")
        self.assertTrue(cfg["scamg"]["absence_suppress_enable"])
        self.assertTrue(cfg["scamg"]["enabled"])

    def test_cppc_calibrated_presence_flows_into_dhsms_buffer_and_gates(self):
        """CPPC-calibrated presence_logit_dec must flow cleanly into DH-SMS A1/A2 gates,
        unlocking clinical positives while keeping absent/negative frames blocked.
        """
        H, W = 64, 64
        # 2 DETR queries: q0 has strong dot-product (+2.5), q1 has moderate (+0.6)
        raw_dot = torch.tensor([[[[2.5], [0.6]]]])
        model = _make_integrated_video_base(raw_dot_logits=raw_dot)
        hs = torch.zeros(1, 1, 2, 8)
        ref_boxes = torch.full((1, 1, 2, 4), 0.5)
        prompt = torch.zeros(4, 1, 8)
        prompt_mask = torch.zeros(1, 4, dtype=torch.bool)

        pred_masks = torch.full((1, 2, H, W), -5.0)
        pred_masks[0, 0, 5:20, 5:20] = 5.0
        pred_masks[0, 1, 25:38, 25:38] = 5.0
        sem_seg = torch.full((1, 1, H, W), -4.0)
        sem_seg[0, 0, 5:20, 5:20] = 5.0
        sem_seg[0, 0, 25:38, 25:38] = 4.0   # supports q1 birth promotion
        sem_seg[0, 0, 45:58, 45:58] = 4.5   # uncovered second instrument for A2

        def _run_detector_chunk(dec_pres_val: float):
            def _fake_fg(**kwargs):
                out = {}
                model.detector._update_scores_and_boxes(
                    out,
                    hs,
                    ref_boxes,
                    prompt,
                    prompt_mask,
                    dec_presence_out=torch.tensor([[[dec_pres_val]]]),
                )
                out["pred_masks"] = pred_masks.clone()
                out["semantic_seg"] = sem_seg.clone()
                return out

            model.detector.forward_grounding = _fake_fg
            buf = {}
            model.detector._build_multigpu_buffer_next_chunk(
                backbone_out={},
                find_inputs=[None],
                geometric_prompt=None,
                frame_idx_begin=0,
                frame_idx_end=1,
                num_frames=1,
                multigpu_buffer=buf,
                run_nms=False,
            )
            return {k: v for k, (v, _) in buf[0].items()}

        # Case 1: CPPC OFF + DH-SMS ON on collapsed clinical prompt (raw z_pres = -3.5)
        model.configure_integrated_modules(
            enable_cppc=False,
            enable_dhsms=True,
            enable_scamg=False,
            dhsms_cfg={"mode": "dhsms_full", "sem_spawn_min_area": 32},
        )
        out_no_cppc = _run_detector_chunk(-3.5)
        self.assertIn("semantic_seg", out_no_cppc)
        self.assertIn("presence_logit_dec", out_no_cppc)
        self.assertAlmostEqual(float(out_no_cppc["presence_logit_dec"][0, 0]), -3.5, places=4)
        # Joint probs collapsed below 0.50 -> 0 detections & pres <= 0 blocks A1/A2
        probs_off = out_no_cppc["pred_logits"].squeeze(-1).sigmoid()
        self.assertEqual(int((probs_off > 0.5).sum()), 0)

        # Case 2: CPPC ON (shift = +5.0) + DH-SMS ON on positive clinical frame (raw -3.5 -> cal +1.5)
        model.configure_integrated_modules(
            enable_cppc=True,
            enable_dhsms=True,
            enable_scamg=False,
            dhsms_cfg={"mode": "dhsms_full", "sem_spawn_min_area": 32},
        )
        model.detector.presence_calib_bias = torch.tensor([5.0])
        out_cppc = _run_detector_chunk(-3.5)
        # Calibrated presence (+1.5) is forwarded through multigpu_buffer!
        self.assertAlmostEqual(float(out_cppc["presence_logit_dec"][0, 0]), 1.5, places=4)
        probs_on = out_cppc["pred_logits"].squeeze(-1).sigmoid()
        pos_idx = torch.where(probs_on > 0.5)
        det_out = {
            "bbox": out_cppc["pred_boxes_xyxy"][pos_idx[0], pos_idx[1]],
            "mask": out_cppc["pred_masks"][pos_idx[0], pos_idx[1]],
            "scores": probs_on[pos_idx[0], pos_idx[1]],
            "semantic_seg": out_cppc["semantic_seg"][0, 0],
            "presence_logit_dec": out_cppc["presence_logit_dec"][0, 0],
        }
        # Both q0 (~0.75) and q1 (~0.53) pass 0.50; q1 < 0.70 should be promoted by A1,
        # and uncovered semantic island at [45:58, 45:58] should be spawned by A2!
        self.assertEqual(det_out["scores"].numel(), 2)
        self.assertLess(float(det_out["scores"][1]), 0.70)
        model._apply_semantic_synergy_to_detections(
            det_out=det_out,
            tracker_low_res_masks_global=torch.zeros(0, H, W),
        )
        self.assertGreaterEqual(float(det_out["scores"][1]), 0.70)  # A1 promoted!
        self.assertEqual(det_out["mask"].shape[0], 3)              # A2 spawned 3rd proposal!

        # Case 3: CPPC ON (shift = +5.0) + DH-SMS ON on absent/negative frame (raw -7.8 -> cal -2.8 <= 0)
        out_absent = _run_detector_chunk(-7.8)
        self.assertAlmostEqual(float(out_absent["presence_logit_dec"][0, 0]), -2.8, places=4)
        det_absent = {
            "bbox": torch.tensor([[0.1, 0.1, 0.3, 0.3]]),
            "mask": pred_masks[0, :1].clone(),
            "scores": torch.tensor([0.55]),
            "semantic_seg": out_absent["semantic_seg"][0, 0],
            "presence_logit_dec": out_absent["presence_logit_dec"][0, 0],
        }
        model._apply_semantic_synergy_to_detections(
            det_out=det_absent,
            tracker_low_res_masks_global=torch.zeros(0, H, W),
        )
        # Calibrated presence (-2.8 <= 0) keeps BOTH A1 and A2 strictly blocked!
        self.assertAlmostEqual(float(det_absent["scores"][0]), 0.55, places=5)
        self.assertEqual(det_absent["mask"].shape[0], 1)

    def test_cppc_ema_repeat_frame_and_multigpu_buffer_invalidation(self):
        """Regression test for two integration edge cases in CPPC-EMA:
        1) Calling frame 0 twice (add_prompt + propagate_in_video) does not double-count steps_seen.
        2) When EMA refreshes and changes shift, stale prefetched multigpu_buffer is cleared.
        """
        model = _make_integrated_video_base()
        model.configure_presence_calibration(
            mode="cppc_lowpass_ema",
            tau_ref=-2.8,
            max_shift=6.5,
            refresh_every=4,
            ema_alpha=0.5,
            record_stats=True,
        )
        probe_vals = [-6.8, -8.8, -8.8]
        calls = []

        def _fake_probe(ref_image, text_outputs, **kwargs):
            val = probe_vals[len(calls)]
            calls.append(val)
            return torch.tensor([val])

        model.detector.probe_presence_logit_on_null_image = _fake_probe
        imgs = [torch.zeros(3, 32, 32) for _ in range(10)]
        input_batch = SimpleNamespace(
            img_batch=imgs,
            find_inputs=[SimpleNamespace(text_ids=torch.tensor([0])) for _ in range(10)],
        )
        text_out = {"language_features": torch.zeros(4, 1, 8)}
        feature_cache = {"multigpu_buffer": {}}

        # Frame 0 called twice (simulating add_prompt(0) then propagate_in_video(0))
        model._prepare_detector_presence_calibration(0, input_batch, ("tool",), text_out, feature_cache)
        model._prepare_detector_presence_calibration(0, input_batch, ("tool",), text_out, feature_cache)
        self.assertEqual(len(calls), 1)
        self.assertEqual(feature_cache["presence_calib"]["steps_seen"], 1)

        # Frames 1, 2, 3 -> steps_seen reaches 4 without refreshing early
        for f in (1, 2, 3):
            model._prepare_detector_presence_calibration(f, input_batch, ("tool",), text_out, feature_cache)
        self.assertEqual(len(calls), 1)
        self.assertEqual(feature_cache["presence_calib"]["steps_seen"], 4)

        # Simulate frame 4 prefetched in multigpu_buffer using old shift (4.0)
        feature_cache["multigpu_buffer"][4] = {"stale": True}
        model._prepare_detector_presence_calibration(4, input_batch, ("tool",), text_out, feature_cache)
        # Refresh fired at f=4 (z_ref EMA = -7.8 -> shift = 5.0 != 4.0) -> stale buffer cleared!
        self.assertEqual(len(calls), 2)
        self.assertAlmostEqual(float(model.detector.presence_calib_bias[0]), 5.0, places=5)
        self.assertEqual(feature_cache["multigpu_buffer"], {})

        # If shift does NOT change on next refresh (f=8, probe stays -2.0 -> wait: test zero-shift case)
        model2 = _make_integrated_video_base()
        model2.configure_presence_calibration(
            mode="cppc_lowpass_ema", tau_ref=-2.8, refresh_every=2, ema_alpha=0.5
        )
        model2.detector.probe_presence_logit_on_null_image = lambda **kw: torch.tensor([-1.0])
        fc2 = {"multigpu_buffer": {}}
        model2._prepare_detector_presence_calibration(0, input_batch, ("tool",), text_out, fc2)
        model2._prepare_detector_presence_calibration(1, input_batch, ("tool",), text_out, fc2)
        fc2["multigpu_buffer"][2] = {"prefetched_valid": True}
        model2._prepare_detector_presence_calibration(2, input_batch, ("tool",), text_out, fc2)
        # Shift remained 0.0 -> prefetched buffer preserved (no redundant forward)
        self.assertIn(2, fc2["multigpu_buffer"])

    def test_scamg_absence_suppression_coexists_with_dhsms_a2_and_a4(self):
        """Verify SC-AMG suppressed masks (NO_OBJ_SCORE) block false DH-SMS A2 anchoring
        and remain finite & negative under DH-SMS A4 drift attenuation (float32 & bfloat16).
        """
        H, W = 64, 64
        model = _make_integrated_video_base()
        model.configure_integrated_modules(
            enable_cppc=False,
            enable_dhsms=True,
            enable_scamg=True,
            dhsms_cfg={"mode": "dhsms_full", "sem_spawn_min_area": 32},
        )

        # Simulate tracker mask already suppressed by SC-AMG (all NO_OBJ_SCORE = -1024.0)
        suppressed_trk = torch.full((1, H, W), NO_OBJ_SCORE, dtype=torch.float32)
        sem = torch.full((H, W), -6.0, dtype=torch.float32)
        sem[20:35, 20:35] = 4.0  # spurious semantic blob on absent frame

        # With 0 detections and SC-AMG-suppressed track, n_nonempty_trks == 0 -> A2 must NOT fire!
        det_empty = {
            "mask": torch.zeros(0, H, W),
            "bbox": torch.zeros(0, 4),
            "scores": torch.zeros(0),
            "semantic_seg": sem,
            "presence_logit_dec": torch.tensor(1.5),
        }
        model._apply_semantic_synergy_to_detections(
            det_out=det_empty,
            tracker_low_res_masks_global=suppressed_trk,
        )
        self.assertEqual(det_empty["mask"].shape[0], 0)

        # A4 applied to SC-AMG-suppressed mask in float32 and bfloat16: finite, all < 0, 0 flipped
        for dtype in (torch.float32, torch.bfloat16):
            trk_in = torch.full((1, H, W), NO_OBJ_SCORE, dtype=dtype)
            out = model._apply_semantic_drift_attenuation(trk_in, sem.to(dtype))
            self.assertTrue(torch.isfinite(out).all())
            self.assertFalse((out > 0).any())
        self.assertEqual(model.get_semantic_synergy_stats()["drift_pixels_flipped"], 0)


if __name__ == "__main__":
    unittest.main()
