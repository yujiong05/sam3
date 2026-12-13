"""Unit tests for Self-Calibrated Anti-Contamination Memory Gating (SC-AMG)."""

import math
import unittest

import torch

from sam3.model.sam3_tracker_base import NO_OBJ_SCORE, Sam3TrackerBase


class _DummyTracker(Sam3TrackerBase):
    """Lightweight subclass bypassing heavy ViT/SAM weight construction for pure unit tests."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.num_maskmem = 7
        self.max_obj_ptrs_in_encoder = 16
        self.use_memory_selection = True
        self.mf_threshold = 0.01
        self.hidden_dim = 8
        self.no_obj_ptr = torch.nn.Parameter(torch.full((1, 8), -0.5))

        # Mirror default-off SC-AMG attributes from Sam3TrackerBase.__init__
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


def _make_mask(area_px: int, h: int = 32, w: int = 32, batch: int = 1) -> torch.Tensor:
    m = torch.full((batch, 1, h, w), -10.0)
    flat = m.view(batch, -1)
    if area_px > 0:
        flat[:, :area_px] = 10.0
    return m


class TestMemoryQualityGating(unittest.TestCase):
    def test_default_off_matches_official_frame_filter(self):
        trk = _DummyTracker()
        out_dict = {
            "cond_frame_outputs": {0: {"pred_masks": _make_mask(100)}},
            "non_cond_frame_outputs": {
                1: {"eff_iou_score": torch.tensor(0.80)},
                2: {"eff_iou_score": torch.tensor(0.005)},  # below 0.01
                3: {"eff_iou_score": torch.tensor(0.05)},   # passes 0.01
                4: {"eff_iou_score": torch.tensor(0.00)},   # absent / rejected, but t-1!
            },
        }
        # Official SAM 3.0 behavior: includes 1, 3, and forces must_include=4
        selected = trk.frame_filter(out_dict, False, frame_idx=5, num_frames=20, r=1)
        self.assertEqual(selected, [1, 3, 4])

    def test_conditional_recency_gate_breaks_forced_contamination(self):
        trk = _DummyTracker()
        trk.memory_gating_mode = "static"
        trk.mf_threshold = 0.35
        trk.memory_gating_force_recent = False
        trk.record_memory_gating_stats = True

        out_dict = {
            "cond_frame_outputs": {0: {"pred_masks": _make_mask(100)}},
            "non_cond_frame_outputs": {
                1: {"eff_iou_score": torch.tensor(0.85)},
                2: {"eff_iou_score": torch.tensor(0.75)},
                3: {"eff_iou_score": torch.tensor(0.18)},  # hallucination
                4: {"eff_iou_score": torch.tensor(0.22)},  # hallucination at t-1
            },
        }
        selected = trk.frame_filter(out_dict, False, frame_idx=5, num_frames=20, r=1)
        self.assertEqual(selected, [1, 2])
        self.assertFalse(trk._last_memory_gating_log[5]["must_include_present"])

        # When ALL non_cond frames fail, returns empty list cleanly (falls back to cond anchor)
        out_all_bad = {
            "cond_frame_outputs": {0: {"pred_masks": _make_mask(100)}},
            "non_cond_frame_outputs": {
                1: {"eff_iou_score": torch.tensor(0.10)},
                2: {"eff_iou_score": torch.tensor(0.05)},
            },
        }
        self.assertEqual(
            trk.frame_filter(out_all_bad, False, frame_idx=3, num_frames=20, r=1), []
        )

    def test_adaptive_threshold_calibrates_per_target(self):
        # Target A: high-confidence grasper (~0.90) -> rejects mediocre 0.40 frame
        trk = _DummyTracker()
        trk.memory_gating_mode = "adaptive"
        trk.memory_gating_force_recent = False
        out_a = {"cond_frame_outputs": {0: {"pred_masks": _make_mask(100)}}, "non_cond_frame_outputs": {}}

        for t in (1, 2, 3):
            cur = {"eff_iou_score": torch.tensor(0.90)}
            trk._evaluate_memory_admission(cur, out_a, t, False, _make_mask(105), torch.tensor([0.92]))
            out_a["non_cond_frame_outputs"][t] = cur
            self.assertTrue(cur["mem_admitted"])

        # Mediocre frame with eff_iou=0.40 should be rejected since tau_q = max(0.25, 0.55*0.90) = 0.495
        cur_bad = {"eff_iou_score": torch.tensor(0.40)}
        trk._evaluate_memory_admission(cur_bad, out_a, 4, False, _make_mask(105), torch.tensor([0.65]))
        out_a["non_cond_frame_outputs"][4] = cur_bad
        self.assertFalse(cur_bad["mem_admitted"])
        # Rejected frame must NOT alter EMA baseline!
        self.assertAlmostEqual(cur_bad["_gate_ema_q"], out_a["non_cond_frame_outputs"][3]["_gate_ema_q"], places=6)

        # Target B: lower-confidence small needle (~0.50) -> admits clean 0.40 frame!
        out_b = {"cond_frame_outputs": {0: {"pred_masks": _make_mask(40)}}, "non_cond_frame_outputs": {}}
        for t in (1, 2, 3):
            cur = {"eff_iou_score": torch.tensor(0.50)}
            trk._evaluate_memory_admission(cur, out_b, t, False, _make_mask(42), torch.tensor([0.70]))
            out_b["non_cond_frame_outputs"][t] = cur
            self.assertTrue(cur["mem_admitted"])

        # Same eff_iou=0.40 is admitted for Target B since tau_q = max(0.25, 0.55*0.50) = 0.275
        cur_ok = {"eff_iou_score": torch.tensor(0.40)}
        trk._evaluate_memory_admission(cur_ok, out_b, 4, False, _make_mask(45), torch.tensor([0.65]))
        self.assertTrue(cur_ok["mem_admitted"])

    def test_asymmetric_area_explosion_guard(self):
        trk = _DummyTracker()
        trk.memory_gating_mode = "adaptive"
        trk.memory_gating_area_max_ratio = 3.5
        trk.memory_gating_area_high_conf_bypass = 0.75
        out_dict = {"cond_frame_outputs": {0: {"pred_masks": _make_mask(40)}}, "non_cond_frame_outputs": {}}

        # Frame 1: normal clean frame (area=40)
        c1 = {"eff_iou_score": torch.tensor(0.65)}
        trk._evaluate_memory_admission(c1, out_dict, 1, False, _make_mask(40), torch.tensor([0.80]))
        out_dict["non_cond_frame_outputs"][1] = c1
        self.assertTrue(c1["mem_admitted"])

        # Frame 2: sudden 6x area explosion (area=240) with moderate confidence (0.45 < 0.75) -> REJECTED
        c2 = {"eff_iou_score": torch.tensor(0.45)}
        trk._evaluate_memory_admission(c2, out_dict, 2, False, _make_mask(240), torch.tensor([0.60]))
        out_dict["non_cond_frame_outputs"][2] = c2
        self.assertFalse(c2["mem_admitted"])
        self.assertGreater(c2["mem_gate_area_ratio"], 5.0)

        # Frame 3: partial re-entry shrinkage (area=12, 0.3x) -> ADMITTED (asymmetric guard!)
        c3 = {"eff_iou_score": torch.tensor(0.45)}
        trk._evaluate_memory_admission(c3, out_dict, 3, False, _make_mask(12), torch.tensor([0.75]))
        self.assertTrue(c3["mem_admitted"])

        # Frame 4: high-confidence zoom-in (area=240, eff_iou=0.88 >= 0.75) -> BYPASS & ADMITTED
        c4 = {"eff_iou_score": torch.tensor(0.88)}
        trk._evaluate_memory_admission(c4, out_dict, 4, False, _make_mask(240), torch.tensor([0.92]))
        self.assertTrue(c4["mem_admitted"])

    def test_reverse_tracking_causality(self):
        trk = _DummyTracker()
        trk.memory_gating_mode = "adaptive"
        trk.memory_gating_force_recent = False
        out_dict = {"cond_frame_outputs": {10: {"pred_masks": _make_mask(50)}}, "non_cond_frame_outputs": {}}

        c9 = {"eff_iou_score": torch.tensor(0.80)}
        trk._evaluate_memory_admission(c9, out_dict, 9, True, _make_mask(52), torch.tensor([0.85]))
        out_dict["non_cond_frame_outputs"][9] = c9
        self.assertTrue(c9["mem_admitted"])

        c8 = {"eff_iou_score": torch.tensor(0.20)}
        trk._evaluate_memory_admission(c8, out_dict, 8, True, _make_mask(52), torch.tensor([0.35]))
        out_dict["non_cond_frame_outputs"][8] = c8
        self.assertFalse(c8["mem_admitted"])

        selected = trk.frame_filter(out_dict, True, frame_idx=7, num_frames=11, r=1)
        self.assertEqual(selected, [9])

    def test_dual_criterion_absence_suppression_multi_object(self):
        # Verify per-object suppression logic in batch size B=2
        trk = _DummyTracker()
        trk.absence_suppress_enable = True
        trk.absence_logit_thresh = 1.8
        trk.absence_iou_thresh = 0.55
        trk.absence_eff_iou_thresh = 0.35

        # Object 0: absence hallucination (logit=+0.9, iou=0.38 -> eff_iou~0.16) -> SUPPRESS
        # Object 1: crisp low-logit re-entry (logit=+0.16, iou=0.78 -> eff_iou~0.06) -> KEEP!
        # Object 2: high-confidence visible (logit=+5.0, iou=0.45) -> KEEP!
        B = 3
        ious = torch.tensor([[0.38, 0.30, 0.25], [0.78, 0.40, 0.20], [0.45, 0.40, 0.35]])
        obj_logits = torch.tensor([[0.90], [0.16], [5.00]])
        low_res = _make_mask(100, h=8, w=8, batch=B)
        high_res = _make_mask(100, h=16, w=16, batch=B)
        obj_ptr = torch.ones((B, 8))

        def _fake_prepare(*args, **kwargs):
            return torch.zeros((B, 8, 4, 4))

        def _fake_heads(*args, **kwargs):
            return (low_res, high_res, ious, low_res.clone(), high_res.clone(), obj_ptr.clone(), obj_logits.clone())

        trk._prepare_memory_conditioned_features = _fake_prepare
        trk._forward_sam_heads = _fake_heads
        trk._use_multimask = lambda *a, **kw: True
        trk.training = False
        trk.offload_output_to_cpu_for_eval = False
        trk.trim_past_non_cond_mem_for_eval = False

        out = trk.track_step(
            frame_idx=5,
            is_init_cond_frame=False,
            current_vision_feats=[torch.zeros((16, B, 8))],
            current_vision_pos_embeds=[torch.zeros((16, B, 8))],
            feat_sizes=[(4, 4)],
            image=None,
            point_inputs=None,
            mask_inputs=None,
            output_dict={"cond_frame_outputs": {0: {"pred_masks": _make_mask(100, h=8, w=8, batch=B)}}, "non_cond_frame_outputs": {}},
            num_frames=10,
            run_mem_encoder=False,
        )
        # Object 0 suppressed
        self.assertTrue(torch.all(out["pred_masks"][0] == NO_OBJ_SCORE))
        self.assertLess(out["object_score_logits"][0].item(), 0.0)
        self.assertTrue(torch.allclose(out["obj_ptr"][0], trk.no_obj_ptr[0]))
        # Object 1 (crisp low-logit re-entry) & Object 2 (high-logit visible) preserved!
        self.assertGreater((out["pred_masks"][1] > 0).sum().item(), 0)
        self.assertGreater(out["object_score_logits"][1].item(), 0.0)
        self.assertGreater((out["pred_masks"][2] > 0).sum().item(), 0)
        self.assertGreater(out["object_score_logits"][2].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
