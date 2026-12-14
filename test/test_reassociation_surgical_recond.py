"""Unit tests for EADR (Evidence-Aware Drift Reconditioning & Lifecycle Calibration)
in Sam3VideoBase (`sam3/model/sam3_video_base.py`)."""

import unittest
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
import torch
from torch import nn

from sam3.model.sam3_video_base import Sam3VideoBase


class _DummyMaskDownsampler:
    interpol_size = (32, 32)


class _DummyMaskMemBackbone:
    mask_downsampler = _DummyMaskDownsampler()


class _DummyTracker(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_mask_size = 32
        self.low_res_mask_size = 32
        self.maskmem_backbone = _DummyMaskMemBackbone()
        self.mem_encode_calls: List[Dict[str, Any]] = []

    def add_new_mask(self, inference_state, frame_idx, obj_id, mask, add_mask_to_memory=False):
        obj_idx = inference_state["obj_ids"].index(obj_id)
        out = {
            "maskmem_features": torch.full((1, 4, 8, 8), 99.0),
            "maskmem_pos_enc": [torch.zeros((1, 4, 8, 8))],
            "pred_masks": torch.where(mask[None, None] > 0, 10.0, -10.0),
            "obj_ptr": torch.ones((1, 8)),
            "object_score_logits": torch.tensor([[10.0]]),
        }
        inference_state["temp_cond"][frame_idx] = (obj_idx, out)

    def propagate_in_video_preflight(self, inference_state, run_mem_encoder=True):
        for f_idx, (_obj_idx, out) in list(inference_state.get("temp_cond", {}).items()):
            inference_state["output_dict"]["cond_frame_outputs"][f_idx] = dict(out)
            inference_state["output_dict"]["non_cond_frame_outputs"].pop(f_idx, None)
            for o_idx, o_dict in inference_state["output_dict_per_obj"].items():
                o_dict["cond_frame_outputs"][f_idx] = dict(out)
                o_dict["non_cond_frame_outputs"].pop(f_idx, None)
        inference_state.get("temp_cond", {}).clear()

    def _suppress_object_pw_area_shrinkage(self, high_res_masks):
        return high_res_masks

    def _run_memory_encoder(
        self,
        tracker_state,
        frame_idx,
        local_batch_size,
        local_high_res_masks,
        local_object_score_logits,
        is_mask_from_pts=False,
    ):
        # Encode average foreground fraction as signature so we can verify whether
        # _tracker_update_memories encoded the drifted mask, the reconditioned mask, or NO_OBJ!
        fg_frac = (local_high_res_masks > 0).float().mean(dim=(-1, -2), keepdim=True)
        self.mem_encode_calls.append(
            {
                "frame_idx": frame_idx,
                "fg_frac": fg_frac.squeeze().detach().cpu().numpy(),
                "score_logits": local_object_score_logits.detach().cpu().numpy(),
            }
        )
        feat = fg_frac.expand(local_batch_size, 4, 8, 8).clone()
        pos = [torch.zeros((local_batch_size, 4, 8, 8))]
        return feat, pos

    def _add_output_per_object(self, inference_state, frame_idx, current_out, storage_key):
        for obj_idx, obj_dict in inference_state["output_dict_per_obj"].items():
            obj_dict[storage_key][frame_idx] = {
                "maskmem_features": current_out["maskmem_features"][obj_idx : obj_idx + 1],
                "maskmem_pos_enc": [x[obj_idx : obj_idx + 1] for x in current_out["maskmem_pos_enc"]],
            }


def _make_video_base(**kwargs) -> Sam3VideoBase:
    dummy_det = nn.Linear(2, 2)
    dummy_trk = _DummyTracker()
    defaults = dict(
        detector=dummy_det,
        tracker=dummy_trk,
        score_threshold_detection=0.5,
        assoc_iou_thresh=0.1,
        trk_assoc_iou_thresh=0.5,
        det_nms_thresh=0.1,
        new_det_thresh=0.7,
        hotstart_delay=15,
        hotstart_unmatch_thresh=8,
        hotstart_dup_thresh=8,
        suppress_unmatched_only_within_hotstart=True,
        min_trk_keep_alive=-1,
        max_trk_keep_alive=30,
        init_trk_keep_alive=30,
        suppress_overlapping_based_on_recent_occlusion_threshold=0.0,
        recondition_every_nth_frame=16,
    )
    defaults.update(kwargs)
    return Sam3VideoBase(**defaults)


def _box_mask(h: int, w: int, y0: int, y1: int, x0: int, x1: int) -> torch.Tensor:
    m = torch.full((h, w), -10.0, dtype=torch.float32)
    m[y0:y1, x0:x1] = 10.0
    return m


class TestReassociationSurgicalRecond(unittest.TestCase):
    def test_default_off_preserves_official_empty_init_and_recond_behavior(self):
        vb = _make_video_base()
        det_masks = torch.stack(
            [_box_mask(32, 32, 2, 14, 2, 14), _box_mask(32, 32, 18, 28, 18, 28)], dim=0
        )
        det_scores = np.array([0.87, 0.62], dtype=np.float32)
        empty_trks = torch.zeros((0, 32, 32), dtype=torch.float32)
        new_inds, *_ = vb._associate_det_trk(
            det_masks, det_scores, empty_trks, np.array([], dtype=np.int64)
        )
        # Official SAM 3.0 admits ALL detections >0.5 when trk_masks is empty
        self.assertEqual(new_inds.tolist(), [0, 1])

    def test_empty_init_gate_strict_and_adaptive(self):
        det_masks = torch.stack(
            [_box_mask(32, 32, 2, 14, 2, 14), _box_mask(32, 32, 18, 28, 18, 28)], dim=0
        )
        empty_trks = torch.zeros((0, 32, 32), dtype=torch.float32)

        # Strict gate: blocks 0.62 always
        vb_strict = _make_video_base(empty_init_gate_mode="strict", record_reassoc_stats=True)
        inds1, *_ = vb_strict._associate_det_trk(
            det_masks, np.array([0.87, 0.62], dtype=np.float32), empty_trks, np.array([], dtype=np.int64)
        )
        self.assertEqual(inds1.tolist(), [0])
        inds2, *_ = vb_strict._associate_det_trk(
            det_masks, np.array([0.64, 0.55], dtype=np.float32), empty_trks, np.array([], dtype=np.int64)
        )
        self.assertEqual(inds2.tolist(), [])

        # Adaptive gate: blocks secondary 0.62 when 0.87 is present, but allows single top fallback 0.64 >= 0.58
        vb_adapt = _make_video_base(
            empty_init_gate_mode="adaptive", empty_init_fallback_thresh=0.58, record_reassoc_stats=True
        )
        inds_a1, *_ = vb_adapt._associate_det_trk(
            det_masks, np.array([0.87, 0.62], dtype=np.float32), empty_trks, np.array([], dtype=np.int64)
        )
        self.assertEqual(inds_a1.tolist(), [0])
        self.assertEqual(vb_adapt._reassoc_stats["empty_init_filtered_dets"], 1)

        inds_a2, *_ = vb_adapt._associate_det_trk(
            det_masks, np.array([0.64, 0.55], dtype=np.float32), empty_trks, np.array([], dtype=np.int64)
        )
        self.assertEqual(inds_a2.tolist(), [0])

        inds_a3, *_ = vb_adapt._associate_det_trk(
            det_masks[:1], np.array([0.53], dtype=np.float32), empty_trks, np.array([], dtype=np.int64)
        )
        self.assertEqual(inds_a3.tolist(), [])

    def test_mismatch_recondition_1to1_unambiguity(self):
        vb = _make_video_base(
            mismatch_recondition_enable=True,
            mismatch_recondition_det_score=0.65,
            mismatch_recondition_min_iou=0.20,
            mismatch_recondition_max_iou=0.75,
        )
        # Unambiguous 1-to-1 drift: det is 10x20 (200 px), trk only covers half 10x10 (100 px) -> IoU = 0.50
        det_m = _box_mask(32, 32, 4, 14, 4, 24).unsqueeze(0)
        trk_m = _box_mask(32, 32, 4, 14, 4, 14).unsqueeze(0)
        vb._associate_det_trk(
            det_m, np.array([0.72], dtype=np.float32), trk_m, np.array([10], dtype=np.int64)
        )
        self.assertIn(10, vb._last_mismatch_recond_candidates)
        d_idx, iou_val, sc = vb._last_mismatch_recond_candidates[10]
        self.assertEqual(d_idx, 0)
        self.assertAlmostEqual(iou_val, 0.5, places=3)
        self.assertAlmostEqual(sc, 0.72, places=3)

        # Ambiguous 1-to-2 crossing: det overlaps two crossing tracks with IoU = 0.45 each -> must NOT trigger!
        trk_amb = torch.stack(
            [_box_mask(32, 32, 4, 14, 4, 14), _box_mask(32, 32, 4, 14, 14, 24)], dim=0
        )
        vb._associate_det_trk(
            det_m, np.array([0.85], dtype=np.float32), trk_amb, np.array([10, 11], dtype=np.int64)
        )
        self.assertEqual(len(vb._last_mismatch_recond_candidates), 0)

    def test_sync_recondition_fixes_memory_overwrite_and_purges_window(self):
        vb = _make_video_base(
            sync_recondition_memory_and_output=True,
            mismatch_recondition_enable=True,
            recondition_memory_purge_window=4,
            record_reassoc_stats=True,
        )
        inf_state = {
            "obj_ids": [0],
            "first_ann_frame_idx": 0,
            "num_frames": 20,
            "temp_cond": {},
            "consolidated_frame_inds": {
                "cond_frame_outputs": {0},
                "non_cond_frame_outputs": set(),
            },
            "output_dict": {
                "cond_frame_outputs": {0: {"maskmem_features": torch.ones((1, 4, 8, 8))}},
                "non_cond_frame_outputs": {
                    t: {"maskmem_features": torch.zeros((1, 4, 8, 8))} for t in range(1, 9)
                },
            },
            "output_dict_per_obj": {
                0: {
                    "cond_frame_outputs": {0: {}},
                    "non_cond_frame_outputs": {t: {} for t in range(1, 9)},
                }
            },
        }
        meta_prev = vb._initialize_metadata()
        meta_prev["obj_ids_per_gpu"][0] = np.array([0], dtype=np.int64)
        meta_prev["obj_ids_all_gpu"] = np.array([0], dtype=np.int64)
        meta_prev["num_obj_per_gpu"][0] = 1
        meta_prev["max_obj_id"] = 0
        meta_prev["obj_id_to_score"][0] = 0.9
        meta_prev["rank0_metadata"]["obj_first_frame_idx"][0] = 0
        meta_prev["rank0_metadata"]["trk_keep_alive"][0] = 10

        # Frame 8: tracker drifted to half mask (10x8 = 80/1024 = 0.078125), det sees full mask (16x16 = 256/1024 = 0.25)
        # IoU = 80 / 256 = 0.3125 (in [0.20, 0.75]), tracker logit = 0.2 (<= 0.8, which official SAM3 blocked!)
        det_mask = _box_mask(32, 32, 0, 16, 0, 16).unsqueeze(0)
        trk_mask = _box_mask(32, 32, 0, 10, 0, 8).unsqueeze(0)
        det_out = {
            "mask": det_mask,
            "scores": torch.tensor([0.74], dtype=torch.float32),
            "bbox": torch.tensor([[0.0, 0.0, 0.5, 0.5]], dtype=torch.float32),
        }
        trk_scores = torch.tensor([0.2], dtype=torch.float32)

        plan, _meta_new = vb.run_tracker_update_planning_phase(
            frame_idx=8,
            num_frames=20,
            reverse=False,
            det_out=det_out,
            tracker_low_res_masks_global=trk_mask.clone(),
            tracker_obj_scores_global=trk_scores,
            tracker_metadata_prev=meta_prev,
            tracker_states_local=[inf_state],
            is_image_only=False,
        )

        # 1. Mismatch reconditioning triggered even with det_score=0.74 (<0.8) and trk_logit=0.2 (<=0.8)
        self.assertIn(0, plan["reconditioned_obj_ids"])
        self.assertEqual(vb._reassoc_stats["mismatch_recond_count"], 1)

        # 2. Spatial memory encoded into cond_frame_outputs[8] reflects the CLEAN detection mask (fg_frac=0.25),
        # NOT the stale drifted tracker mask (fg_frac=0.078125)!
        cond_feat = inf_state["output_dict"]["cond_frame_outputs"][8]["maskmem_features"]
        self.assertAlmostEqual(float(cond_feat.mean().item()), 0.25, places=4)

        # 3. Stale lag window [4, 5, 6, 7] was purged from BOTH output_dict and output_dict_per_obj,
        # while earlier clean non_cond frames [1, 2, 3] and initial anchor [0] remain intact!
        self.assertEqual(sorted(inf_state["output_dict"]["non_cond_frame_outputs"].keys()), [1, 2, 3])
        self.assertEqual(
            sorted(inf_state["output_dict_per_obj"][0]["non_cond_frame_outputs"].keys()), [1, 2, 3]
        )
        self.assertIn(0, inf_state["output_dict"]["cond_frame_outputs"])
        self.assertEqual(vb._reassoc_stats["recond_mem_purged_frames"], 4)

    def test_evidence_lifecycle_starves_parasitic_zombie_and_recovers_on_reentry(self):
        vb = _make_video_base(
            evidence_lifecycle_enable=True,
            lifecycle_init_keep_alive=3,
            lifecycle_match_bonus=2,
            lifecycle_max_keep_alive=10,
            lifecycle_probation_frames=20,  # test soft suppression before probation removal
            lifecycle_lowconf_unmatch_streak=3,
            lifecycle_lowconf_trk_prob=0.75,
            record_reassoc_stats=True,
        )
        meta = vb._initialize_metadata()
        # Spawn two tracks at frame 0: obj 0 (real tool) and obj 1 (parasitic zombie)
        _, rk0 = vb._process_hotstart(
            frame_idx=0,
            num_frames=30,
            reverse=False,
            det_to_matched_trk_obj_ids={},
            new_det_obj_ids=np.array([0, 1], dtype=np.int64),
            empty_trk_obj_ids=np.array([], dtype=np.int64),
            unmatched_trk_obj_ids=np.array([], dtype=np.int64),
            rank0_metadata=meta["rank0_metadata"],
            tracker_metadata=meta,
            tracker_obj_scores_global=torch.zeros(0),
        )
        meta["obj_ids_per_gpu"][0] = np.array([0, 1], dtype=np.int64)
        meta["obj_ids_all_gpu"] = np.array([0, 1], dtype=np.int64)
        meta["num_obj_per_gpu"][0] = 2

        # Frames 1..3: single detection matches obj 0 strongly (IoU=0.9) and overlaps obj 1 parasitically (IoU=0.15)
        det_m = _box_mask(32, 32, 0, 20, 0, 10).unsqueeze(0)  # 200 px
        trk0 = _box_mask(32, 32, 0, 18, 0, 10)  # 180 px -> IoU = 0.90
        trk1 = _box_mask(32, 32, 16, 28, 0, 10)  # overlaps rows 16..20 (40 px), union=280 -> IoU=0.143 >= 0.10
        trks = torch.stack([trk0, trk1], dim=0)

        for f in range(1, 4):
            _, unm, d2t, _, emp = vb._associate_det_trk(
                det_m, np.array([0.85], dtype=np.float32), trks, np.array([0, 1], dtype=np.int64)
            )
            _, rk0 = vb._process_hotstart(
                frame_idx=f,
                num_frames=30,
                reverse=False,
                det_to_matched_trk_obj_ids=d2t,
                new_det_obj_ids=np.array([], dtype=np.int64),
                empty_trk_obj_ids=emp,
                unmatched_trk_obj_ids=unm,
                rank0_metadata=rk0,
                tracker_metadata=meta,
                tracker_obj_scores_global=torch.tensor([6.0, 0.2]),
            )

        # At frame 3: obj 0 is confirmed and unsuppressed; parasitic obj 1 hit keep_alive=0 & lowconf streak=3 -> suppressed!
        self.assertNotIn(0, rk0["suppressed_obj_ids"][3])
        self.assertIn(1, rk0["suppressed_obj_ids"][3])

        # Frame 4: suppose obj 1 moves to a disjoint location and genuinely matches its own distinct detection -> immediately unsuppressed!
        trk1_disjoint = _box_mask(32, 32, 16, 28, 18, 28)
        trks_disjoint = torch.stack([trk0, trk1_disjoint], dim=0)
        det_both = torch.stack([det_m[0], trk1_disjoint], dim=0)
        _, unm4, d2t4, _, emp4 = vb._associate_det_trk(
            det_both, np.array([0.85, 0.80], dtype=np.float32), trks_disjoint, np.array([0, 1], dtype=np.int64)
        )
        _, rk0 = vb._process_hotstart(
            frame_idx=4,
            num_frames=30,
            reverse=False,
            det_to_matched_trk_obj_ids=d2t4,
            new_det_obj_ids=np.array([], dtype=np.int64),
            empty_trk_obj_ids=emp4,
            unmatched_trk_obj_ids=unm4,
            rank0_metadata=rk0,
            tracker_metadata=meta,
            tracker_obj_scores_global=torch.tensor([6.0, 4.0]),
        )
        self.assertNotIn(1, rk0["suppressed_obj_ids"][4])
        self.assertGreater(rk0["trk_keep_alive"][1], 0)

        # Advance both confirmed disjoint tracks past hotstart_delay (frames 5..16 matched) so hotstart removal no longer applies,
        # then simulate 6 consecutive zero-detection dropout frames (frames 17..22):
        # Confirmed obj 0 maintains high tracker confidence (logit=5.0 -> prob=0.993 >= 0.85) -> MUST NOT be suppressed!
        # Meanwhile obj 1 drops to weak presence (logit=0.4 -> prob=0.599 < 0.78) -> MUST be soft-suppressed!
        for f in range(5, 17):
            _, unm_m, d2t_m, _, emp_m = vb._associate_det_trk(
                det_both, np.array([0.85, 0.80], dtype=np.float32), trks_disjoint, np.array([0, 1], dtype=np.int64)
            )
            _, rk0 = vb._process_hotstart(
                frame_idx=f,
                num_frames=30,
                reverse=False,
                det_to_matched_trk_obj_ids=d2t_m,
                new_det_obj_ids=np.array([], dtype=np.int64),
                empty_trk_obj_ids=emp_m,
                unmatched_trk_obj_ids=unm_m,
                rank0_metadata=rk0,
                tracker_metadata=meta,
                tracker_obj_scores_global=torch.tensor([6.0, 5.0]),
            )

        empty_det = torch.zeros((0, 32, 32), dtype=torch.float32)
        for f in range(17, 23):
            _, unm_d, d2t_d, _, emp_d = vb._associate_det_trk(
                empty_det, np.array([], dtype=np.float32), trks_disjoint, np.array([0, 1], dtype=np.int64)
            )
            _, rk0 = vb._process_hotstart(
                frame_idx=f,
                num_frames=30,
                reverse=False,
                det_to_matched_trk_obj_ids=d2t_d,
                new_det_obj_ids=np.array([], dtype=np.int64),
                empty_trk_obj_ids=emp_d,
                unmatched_trk_obj_ids=unm_d,
                rank0_metadata=rk0,
                tracker_metadata=meta,
                tracker_obj_scores_global=torch.tensor([5.0, 0.4]),
            )
        self.assertNotIn(0, rk0["suppressed_obj_ids"][22])
        self.assertNotIn(1, rk0["removed_obj_ids"])
        self.assertIn(1, rk0["suppressed_obj_ids"][22])


if __name__ == "__main__":
    unittest.main()
