"""Unit tests for Round 6 Dual-Head Semantic-to-Masklet Synergy (DH-SMS)."""

import unittest
from types import SimpleNamespace

import torch

from sam3.model.sam3_video_base import Sam3VideoBase


def _make_dummy_video_base(**kwargs) -> Sam3VideoBase:
    dummy_det = torch.nn.Identity()
    dummy_trk = torch.nn.Identity()
    return Sam3VideoBase(
        detector=dummy_det,
        tracker=dummy_trk,
        score_threshold_detection=0.5,
        new_det_thresh=0.7,
        **kwargs,
    )


class TestSemanticMaskletSynergy(unittest.TestCase):
    def test_default_off_exact_parity(self):
        model = _make_dummy_video_base()
        self.assertFalse(model._is_semantic_synergy_active())
        self.assertFalse(getattr(model.detector, "include_semantic_seg_in_buffer", True))

        H, W = 64, 64
        det_masks = torch.full((1, H, W), -5.0)
        det_masks[0, 10:25, 10:25] = 4.0
        det_boxes = torch.tensor([[10 / W, 10 / H, 25 / W, 25 / H]])
        det_scores = torch.tensor([0.58])
        sem = torch.full((H, W), -4.0)
        sem[10:25, 10:25] = 5.0
        sem[40:55, 40:55] = 6.0

        det_out = {
            "mask": det_masks.clone(),
            "bbox": det_boxes.clone(),
            "scores": det_scores.clone(),
            "semantic_seg": sem,
            "presence_logit_dec": torch.tensor(2.0),
        }
        model._apply_semantic_synergy_to_detections(
            det_out=det_out,
            tracker_low_res_masks_global=torch.zeros(0, H, W),
        )
        self.assertTrue(torch.equal(det_out["mask"], det_masks))
        self.assertTrue(torch.equal(det_out["scores"], det_scores))
        self.assertTrue(torch.equal(det_out["bbox"], det_boxes))

    def test_a1_birth_promotion_and_safety(self):
        model = _make_dummy_video_base()
        model.configure_semantic_synergy("custom", sem_birth_promo_enable=True)
        self.assertTrue(getattr(model.detector, "include_semantic_seg_in_buffer", False))

        H, W = 64, 64
        det_masks = torch.full((2, H, W), -5.0)
        det_masks[0, 5:20, 5:20] = 5.0   # high sem support -> promote
        det_masks[1, 35:50, 35:50] = 5.0  # low sem support -> block
        det_boxes = torch.tensor([[0.1, 0.1, 0.3, 0.3], [0.5, 0.5, 0.8, 0.8]])
        det_scores = torch.tensor([0.56, 0.62])
        sem = torch.full((H, W), -3.0)
        sem[5:20, 5:20] = 4.0
        sem[35:50, 35:50] = -1.0

        det_out = {
            "mask": det_masks,
            "bbox": det_boxes,
            "scores": det_scores.clone(),
            "semantic_seg": sem,
            "presence_logit_dec": torch.tensor(1.2),
        }
        model._apply_semantic_synergy_to_detections(
            det_out=det_out, tracker_low_res_masks_global=torch.zeros(0, H, W)
        )
        self.assertGreaterEqual(float(det_out["scores"][0].item()), 0.70)
        self.assertAlmostEqual(float(det_out["scores"][1].item()), 0.62, places=5)
        self.assertEqual(model.get_semantic_synergy_stats()["birth_promoted"], 1)

        # Negative presence must block promotion
        det_out2 = {
            "mask": det_masks,
            "bbox": det_boxes,
            "scores": det_scores.clone(),
            "semantic_seg": sem,
            "presence_logit_dec": torch.tensor(-1.5),
        }
        model._apply_semantic_synergy_to_detections(
            det_out=det_out2, tracker_low_res_masks_global=torch.zeros(0, H, W)
        )
        self.assertAlmostEqual(float(det_out2["scores"][0].item()), 0.56, places=5)

    def test_a2_residual_spawning_presence_and_absence_guards(self):
        model = _make_dummy_video_base()
        model.configure_semantic_synergy(
            "custom", sem_residual_spawn_enable=True, sem_spawn_min_area=32
        )
        H, W = 64, 64
        # Primary detection covers [5:20, 5:20]; uncovered second instrument at [40:52, 40:52] (144 px)
        det_masks = torch.full((1, H, W), -5.0)
        det_masks[0, 5:20, 5:20] = 5.0
        det_boxes = torch.tensor([[5 / W, 5 / H, 20 / W, 20 / H]])
        det_scores = torch.tensor([0.90])
        sem = torch.full((H, W), -4.0)
        sem[5:20, 5:20] = 5.0
        sem[40:52, 40:52] = 4.0

        det_out = {
            "mask": det_masks.clone(),
            "bbox": det_boxes.clone(),
            "scores": det_scores.clone(),
            "semantic_seg": sem,
            "presence_logit_dec": torch.tensor(1.5),
        }
        model._apply_semantic_synergy_to_detections(
            det_out=det_out, tracker_low_res_masks_global=torch.zeros(0, H, W)
        )
        self.assertEqual(det_out["mask"].shape[0], 2)
        self.assertGreaterEqual(float(det_out["scores"][1].item()), 0.70)
        self.assertTrue((det_out["mask"][1, 40:52, 40:52] > 0).all())
        self.assertFalse((det_out["mask"][1, 5:20, 5:20] > 0).any())

        # Empty scene with 0 dets and 0 tracks -> must NOT fire under pres_and_active
        det_empty = {
            "mask": torch.zeros(0, H, W),
            "bbox": torch.zeros(0, 4),
            "scores": torch.zeros(0),
            "semantic_seg": sem,
            "presence_logit_dec": torch.tensor(1.5),
        }
        model._apply_semantic_synergy_to_detections(
            det_out=det_empty, tracker_low_res_masks_global=torch.zeros(0, H, W)
        )
        self.assertEqual(det_empty["mask"].shape[0], 0)

        # Diffuse collapse (>35% image area) -> must NOT spawn
        sem_diffuse = torch.full((H, W), 3.0)
        det_diff = {
            "mask": det_masks.clone(),
            "bbox": det_boxes.clone(),
            "scores": det_scores.clone(),
            "semantic_seg": sem_diffuse,
            "presence_logit_dec": torch.tensor(1.5),
        }
        model._apply_semantic_synergy_to_detections(
            det_out=det_diff, tracker_low_res_masks_global=torch.zeros(0, H, W)
        )
        self.assertEqual(det_diff["mask"].shape[0], 1)

    def test_a3_localized_mask_refinement_and_merge_guard(self):
        model = _make_dummy_video_base()
        model.configure_semantic_synergy("custom", sem_mask_refine_enable=True)
        H, W = 64, 64
        # Detection 0 covers clasp [10:20, 10:20], misses connected shaft [10:20, 20:32]
        # Detection 1 covers separate instrument [40:52, 40:52]
        det_masks = torch.full((2, H, W), -4.0)
        det_masks[0, 10:20, 10:20] = 5.0
        det_masks[0, 2:5, 2:5] = 0.5  # weak FP bleed outside semantic
        det_masks[1, 40:52, 40:52] = 5.0
        det_boxes = torch.tensor([[10 / W, 10 / H, 20 / W, 20 / H], [40 / W, 40 / H, 52 / W, 52 / H]])
        det_scores = torch.tensor([0.9, 0.9])

        sem = torch.full((H, W), -4.0)
        sem[10:20, 10:32] = 4.0   # clasp + shaft connected!
        sem[40:52, 40:52] = 4.0   # separate instrument

        det_out = {
            "mask": det_masks.clone(),
            "bbox": det_boxes.clone(),
            "scores": det_scores.clone(),
            "semantic_seg": sem,
            "presence_logit_dec": torch.tensor(2.0),
        }
        model._apply_semantic_synergy_to_detections(
            det_out=det_out, tracker_low_res_masks_global=torch.zeros(0, H, W)
        )
        # Shaft completed on det 0
        self.assertTrue((det_out["mask"][0, 10:20, 20:32] > 0).all())
        # Weak FP bleed trimmed (0.5 + 0.25*(-4.0) = -0.5 < 0)
        self.assertFalse((det_out["mask"][0, 2:5, 2:5] > 0).any())
        # Det 0 did NOT merge det 1
        self.assertFalse((det_out["mask"][0, 40:52, 40:52] > 0).any())

    def test_a4_one_sided_negative_drift_attenuation(self):
        model = _make_dummy_video_base()
        model.configure_semantic_synergy(
            "custom",
            sem_drift_atten_enable=True,
            sem_drift_bg_thresh=2.0,
            sem_drift_gamma=0.5,
        )
        H, W = 32, 32
        trk = torch.full((1, H, W), -5.0)
        trk[0, 4:10, 4:10] = 3.0    # true fg (sem = +4.0) -> untouched
        trk[0, 12:18, 12:18] = 1.0  # uncertain fg (sem = -1.0 >= -2.0) -> strictly untouched!
        trk[0, 20:26, 20:26] = 1.2  # drifted tissue (sem = -6.0 < -2.0) -> penalty 0.5*(-4) = -2.0 -> -0.8 < 0!

        sem = torch.full((H, W), -6.0)
        sem[4:10, 4:10] = 4.0
        sem[12:18, 12:18] = -1.0

        out = model._apply_semantic_drift_attenuation(trk.clone(), sem)
        self.assertTrue(torch.equal(out[0, 4:10, 4:10], trk[0, 4:10, 4:10]))
        self.assertTrue(torch.equal(out[0, 12:18, 12:18], trk[0, 12:18, 12:18]))
        self.assertFalse((out[0, 20:26, 20:26] > 0).any())
        self.assertEqual(model.get_semantic_synergy_stats()["drift_pixels_flipped"], 36)


if __name__ == "__main__":
    unittest.main()
