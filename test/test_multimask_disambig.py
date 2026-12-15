import unittest
import torch

from sam3.model.sam3_tracker_base import Sam3TrackerBase


class _DummyTracker(Sam3TrackerBase):
    """Minimal Sam3TrackerBase subclass without building full backbone/transformer."""

    def __init__(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.multimask_disambig_mode = kwargs.get("multimask_disambig_mode", "off")
        self.multimask_disambig_w_iou = kwargs.get("multimask_disambig_w_iou", 0.35)
        self.multimask_disambig_w_temp = kwargs.get("multimask_disambig_w_temp", 0.40)
        self.multimask_disambig_w_scale = kwargs.get("multimask_disambig_w_scale", 0.25)
        self.multimask_disambig_temp_decay = kwargs.get("multimask_disambig_temp_decay", 0.70)
        self.multimask_disambig_max_temp_gap = kwargs.get("multimask_disambig_max_temp_gap", 8)
        self.multimask_disambig_scale_sigma = kwargs.get("multimask_disambig_scale_sigma", 1.0)
        self.multimask_disambig_anchor_beta = kwargs.get("multimask_disambig_anchor_beta", 0.50)
        self.multimask_disambig_ema_alpha = kwargs.get("multimask_disambig_ema_alpha", 0.15)
        self.multimask_disambig_min_cand_iou = kwargs.get("multimask_disambig_min_cand_iou", 0.05)
        self.multimask_disambig_sync_obj_ptr = kwargs.get("multimask_disambig_sync_obj_ptr", True)
        self.multimask_disambig_fixed_idx = kwargs.get("multimask_disambig_fixed_idx", -1)
        self.record_multimask_disambig_stats = kwargs.get("record_multimask_disambig_stats", True)
        self.last_multimask_disambig_stats = None


def _make_rect_mask(H, W, y0, y1, x0, x1, pos_val=5.0, neg_val=-5.0):
    m = torch.full((H, W), neg_val, dtype=torch.float32)
    m[y0:y1, x0:x1] = pos_val
    return m


class TestMultimaskDisambig(unittest.TestCase):
    def test_default_off_matches_argmax(self):
        tracker = _DummyTracker(multimask_disambig_mode="off")
        B, M, H, W = 2, 3, 32, 32
        masks = torch.randn(B, M, H, W)
        ious = torch.tensor([[0.2, 0.8, 0.5], [0.9, 0.1, 0.4]])
        appearing = torch.tensor([[True], [True]])
        sel, stats = tracker._select_multimask_hypothesis(masks, ious, appearing, None)
        self.assertTrue(torch.equal(sel, torch.tensor([1, 0])))
        self.assertIsNone(stats)

    def test_granularity_shrinkage_collapse_corrected(self):
        """Mimics sar_v34_cls3 f=5: true full mask (k=1) has low predIoU=0.31, shrunk mask (k=2) has predIoU=0.94."""
        tracker = _DummyTracker(multimask_disambig_mode="tg_mhd")
        H, W = 64, 64
        prev_full = _make_rect_mask(H, W, 8, 56, 8, 56)  # area 48*48 = 2304
        # k=0: small subpart (24*24=576), k=1: full target shifted by 2px (48*48=2304), k=2: 1/3 shrunk (26*26=676)
        m0 = _make_rect_mask(H, W, 8, 32, 8, 32)
        m1 = _make_rect_mask(H, W, 10, 58, 10, 58)
        m2 = _make_rect_mask(H, W, 8, 34, 8, 34)
        low_res_multimasks = torch.stack([m0, m1, m2], dim=0).unsqueeze(0)  # [1, 3, H, W]
        ious = torch.tensor([[0.898, 0.311, 0.945]])
        appearing = torch.tensor([[True]])

        output_dict = {
            "cond_frame_outputs": {0: {"pred_masks": prev_full.unsqueeze(0).unsqueeze(0)}},
            "non_cond_frame_outputs": {4: {"pred_masks": prev_full.unsqueeze(0).unsqueeze(0)}},
        }
        ctx = tracker._extract_tg_mhd_context(output_dict, frame_idx=5, batch_size=1, device=torch.device("cpu"))
        sel, stats = tracker._select_multimask_hypothesis(low_res_multimasks, ious, appearing, ctx)
        self.assertEqual(int(sel.item()), 1, f"Expected k=1 (full mask), got {sel.item()}, stats={stats}")
        self.assertEqual(stats["default_inds"], [2])
        self.assertEqual(stats["selected_inds"], [1])

    def test_small_target_explosion_corrected(self):
        """Mimics sar_v34_cls4 f=53: true small needle (k=0) has predIoU=0.153, exploded mask (k=2) has predIoU=0.59."""
        tracker = _DummyTracker(multimask_disambig_mode="tg_mhd")
        H, W = 64, 64
        prev_small = _make_rect_mask(H, W, 28, 36, 28, 36)  # area 64
        m0 = _make_rect_mask(H, W, 29, 37, 29, 37)  # area 64 (true needle)
        m1 = _make_rect_mask(H, W, 4, 60, 4, 60)    # area 3136 (massive explosion, predIoU=0.0)
        m2 = _make_rect_mask(H, W, 20, 44, 20, 44)  # area 576 (9x explosion)
        low_res_multimasks = torch.stack([m0, m1, m2], dim=0).unsqueeze(0)
        ious = torch.tensor([[0.153, 0.000, 0.590]])
        appearing = torch.tensor([[True]])

        output_dict = {
            "cond_frame_outputs": {0: {"pred_masks": prev_small.unsqueeze(0).unsqueeze(0)}},
            "non_cond_frame_outputs": {52: {"pred_masks": prev_small.unsqueeze(0).unsqueeze(0)}},
        }
        ctx = tracker._extract_tg_mhd_context(output_dict, frame_idx=53, batch_size=1, device=torch.device("cpu"))
        sel, stats = tracker._select_multimask_hypothesis(low_res_multimasks, ious, appearing, ctx)
        self.assertEqual(int(sel.item()), 0, f"Expected k=0 (small needle), got {sel.item()}, stats={stats}")

    def test_long_gap_reentry_uses_scale_not_stale_position(self):
        """After > max_temp_gap absence frames, temp overlap disables cleanly and anchor scale disambiguates new position."""
        tracker = _DummyTracker(multimask_disambig_mode="tg_mhd", multimask_disambig_max_temp_gap=8)
        H, W = 64, 64
        cond_small = _make_rect_mask(H, W, 4, 12, 4, 12)  # top-left, area 64
        # Re-entry at bottom-right (completely disjoint from top-left!) after 20 absent frames
        m0 = _make_rect_mask(H, W, 50, 58, 50, 58)  # area 64 (right scale at new pos)
        m1 = _make_rect_mask(H, W, 20, 60, 20, 60)  # area 1600 (25x explosion)
        m2 = _make_rect_mask(H, W, 30, 62, 30, 62)  # area 1024 (16x explosion)
        low_res_multimasks = torch.stack([m0, m1, m2], dim=0).unsqueeze(0)
        ious = torch.tensor([[0.45, 0.20, 0.55]])
        appearing = torch.tensor([[True]])

        output_dict = {
            "cond_frame_outputs": {0: {"pred_masks": cond_small.unsqueeze(0).unsqueeze(0)}},
            "non_cond_frame_outputs": {
                t: {"pred_masks": torch.full((1, 1, H, W), -10.0)} for t in range(1, 20)
            },
        }
        ctx = tracker._extract_tg_mhd_context(output_dict, frame_idx=20, batch_size=1, device=torch.device("cpu"))
        self.assertEqual(int(ctx["temp_gap"].item()), 0)
        sel, stats = tracker._select_multimask_hypothesis(low_res_multimasks, ious, appearing, ctx)
        self.assertEqual(int(sel.item()), 0)

    def test_absent_object_never_overridden(self):
        tracker = _DummyTracker(multimask_disambig_mode="tg_mhd")
        H, W = 32, 32
        prev = _make_rect_mask(H, W, 4, 28, 4, 28)
        masks = torch.full((1, 3, H, W), -1024.0)
        ious = torch.tensor([[0.1, 0.2, 0.3]])
        appearing = torch.tensor([[False]])
        output_dict = {
            "cond_frame_outputs": {0: {"pred_masks": prev.unsqueeze(0).unsqueeze(0)}},
            "non_cond_frame_outputs": {},
        }
        ctx = tracker._extract_tg_mhd_context(output_dict, frame_idx=1, batch_size=1, device=torch.device("cpu"))
        sel, _ = tracker._select_multimask_hypothesis(masks, ious, appearing, ctx)
        self.assertEqual(int(sel.item()), 2)

    def test_multi_object_batch_and_reverse_causality(self):
        """B=2 objects with opposite scales (small vs large) tracked in reverse order."""
        tracker = _DummyTracker(multimask_disambig_mode="tg_mhd")
        H, W = 64, 64
        # Object 0: small (8x8=64); Object 1: large (44x44=1936)
        cond_b = torch.stack([
            _make_rect_mask(H, W, 10, 18, 10, 18),
            _make_rect_mask(H, W, 10, 54, 10, 54),
        ], dim=0).unsqueeze(1)  # [2, 1, H, W]

        # Future frame 10 is conditioning frame, frame 9 is causal in reverse tracking; frame 5 is non-causal!
        wrong_noncausal = torch.stack([
            _make_rect_mask(H, W, 0, 64, 0, 64),
            _make_rect_mask(H, W, 0, 4, 0, 4),
        ], dim=0).unsqueeze(1)
        output_dict = {
            "cond_frame_outputs": {10: {"pred_masks": cond_b}},
            "non_cond_frame_outputs": {
                9: {"pred_masks": cond_b},
                5: {"pred_masks": wrong_noncausal},  # must be ignored when frame_idx=8, reverse=True!
            },
        }
        ctx = tracker._extract_tg_mhd_context(
            output_dict, frame_idx=8, batch_size=2, device=torch.device("cpu"), track_in_reverse=True
        )
        self.assertTrue(torch.equal(ctx["temp_gap"], torch.tensor([1, 1])))

        # Candidates for obj 0: k=0 matches small, k=2 explodes; obj 1: k=1 matches large, k=2 shrinks
        obj0_cands = torch.stack([
            _make_rect_mask(H, W, 10, 18, 10, 18),
            _make_rect_mask(H, W, 4, 60, 4, 60),
            _make_rect_mask(H, W, 6, 30, 6, 30),
        ], dim=0)
        obj1_cands = torch.stack([
            _make_rect_mask(H, W, 10, 26, 10, 26),
            _make_rect_mask(H, W, 10, 54, 10, 54),
            _make_rect_mask(H, W, 10, 28, 10, 28),
        ], dim=0)
        low_res_multimasks = torch.stack([obj0_cands, obj1_cands], dim=0)  # [2, 3, H, W]
        ious = torch.tensor([[0.25, 0.10, 0.70], [0.80, 0.30, 0.90]])
        appearing = torch.tensor([[True], [True]])

        sel, _ = tracker._select_multimask_hypothesis(low_res_multimasks, ious, appearing, ctx)
        self.assertTrue(torch.equal(sel, torch.tensor([0, 1])))


if __name__ == "__main__":
    unittest.main()
