"""Self-contained correctness tests for the CholecSeg8k pilot evaluator.

Run directly:

    .venv\\python.exe cholecseg8k_reproduction\\test_eval_cholecseg8k.py
"""

from __future__ import annotations

import sys
import csv
import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image


REPRO_DIR = Path(__file__).resolve().parent
if str(REPRO_DIR) not in sys.path:
    sys.path.insert(0, str(REPRO_DIR))

import eval_cholecseg8k as ev  # noqa: E402


PROJECT_ROOT = REPRO_DIR.parent
DATASET_ROOT = PROJECT_ROOT / "archive"


class TestDatasetDiscovery(unittest.TestCase):
    """Read-only checks against the real local dataset layout."""

    @classmethod
    def setUpClass(cls):
        cls.groups = ev.discover_frame_groups(DATASET_ROOT)
        cls.by_video = {}
        for group in cls.groups:
            cls.by_video.setdefault(group.video, []).append(group)

    def test_finds_all_17_videos_and_8080_groups(self):
        self.assertEqual(len(self.by_video), 17)
        self.assertEqual(len(self.groups), 8080)

    def test_every_group_has_all_four_components(self):
        for group in self.groups:
            self.assertTrue(group.image_path.is_file(), group.image_path)
            self.assertTrue(group.raw_mask_path.is_file(), group.raw_mask_path)
            self.assertTrue(group.color_mask_path.is_file(), group.color_mask_path)
            self.assertTrue(group.watershed_mask_path.is_file(), group.watershed_mask_path)

    def test_image_and_mask_sizes_match_on_sample(self):
        for group in self.groups[::400]:
            with Image.open(group.image_path) as im:
                image_size = im.size
            with Image.open(group.raw_mask_path) as im:
                mask_size = im.size
            self.assertEqual(image_size, (854, 480))
            self.assertEqual(image_size, mask_size)


class TestGrasperGroundTruth(unittest.TestCase):
    """The watershed mask uses (31, 31, 31) for Grasper (verified)."""

    def test_extracts_exact_rgb_id(self):
        mask = np.zeros((4, 4, 3), dtype=np.uint8)
        mask[1, 1] = (31, 31, 31)
        mask[2, 2] = (31, 31, 30)  # must NOT match a near-miss colour
        gt = ev.extract_grasper_gt(mask)
        self.assertEqual(gt.dtype, np.uint8)
        self.assertTrue(gt[1, 1])
        self.assertFalse(gt[2, 2])
        self.assertEqual(int(gt.sum()), 1)

    def test_real_positive_sample_contains_grasper(self):
        # Deterministically locate one real Grasper-positive frame.
        groups = ev.discover_frame_groups(DATASET_ROOT)
        positives = [g for g in groups if ev.frame_is_grasper_positive(g)]
        self.assertGreater(len(positives), 5000)
        watershed = np.array(Image.open(positives[0].watershed_mask_path).convert("RGB"))
        gt = ev.extract_grasper_gt(watershed)
        self.assertTrue(gt.any())
        self.assertEqual(gt.shape, watershed.shape[:2])

    def test_watershed_grasper_equals_colour_mask_green_region(self):
        # The official loader convention maps watershed (31,31,31) to Grasper;
        # locally it must coincide with the light-green colour-mask class.
        groups = ev.discover_frame_groups(DATASET_ROOT)
        positive = next(g for g in groups if ev.frame_is_grasper_positive(g))
        watershed_gt = ev.load_grasper_gt(positive.watershed_mask_path).astype(bool)
        colour = np.array(Image.open(positive.color_mask_path).convert("RGB"))
        green = np.all(colour == np.array(ev.GRASPER_COLOR_RGB, np.uint8), axis=-1)
        self.assertEqual(int(watershed_gt.sum()), int(green.sum()))
        self.assertTrue(np.array_equal(watershed_gt, green))


class TestMetrics(unittest.TestCase):
    def test_positive_gt_with_empty_prediction_is_zero(self):
        gt = np.zeros((8, 8), dtype=np.uint8)
        gt[2:5, 2:5] = 1
        pred = np.zeros((8, 8), dtype=np.uint8)
        dice, iou = ev.dice_iou(pred, gt)
        self.assertEqual((dice, iou), (0.0, 0.0))

    def test_negative_gt_with_empty_prediction_is_perfect_agreement(self):
        gt = np.zeros((8, 8), dtype=np.uint8)
        pred = np.zeros((8, 8), dtype=np.uint8)
        dice, iou = ev.dice_iou(pred, gt)
        self.assertEqual((dice, iou), (1.0, 1.0))

    def test_negative_gt_with_prediction_is_zero(self):
        gt = np.zeros((8, 8), dtype=np.uint8)
        pred = np.ones((8, 8), dtype=np.uint8)
        dice, iou = ev.dice_iou(pred, gt)
        self.assertEqual((dice, iou), (0.0, 0.0))

    def test_partial_overlap_matches_manual_formula(self):
        gt = np.zeros((4, 8), dtype=np.uint8)
        pred = np.zeros((4, 8), dtype=np.uint8)
        gt[0, 0:4] = 1       # 4 pixels
        pred[0, 2:6] = 1     # 4 pixels, overlap = 2
        dice, iou = ev.dice_iou(pred, gt)
        self.assertAlmostEqual(dice, 2 * 2 / (4 + 4))
        self.assertAlmostEqual(iou, 2 / 6)

    def test_union_masks(self):
        instances = np.zeros((2, 6, 6), dtype=np.uint8)
        instances[0, 0, 0] = 1
        instances[1, 0, 1] = 1
        instances[1, 5, 5] = 1
        union = ev.union_instance_masks(instances)
        self.assertEqual(int(union.sum()), 3)

    def test_union_masks_empty(self):
        union = ev.union_instance_masks(np.zeros((0, 6, 6), dtype=np.uint8))
        self.assertEqual(union.shape, (6, 6))
        self.assertEqual(int(union.sum()), 0)

    def test_align_uses_nearest_neighbour(self):
        pred = np.zeros((2, 2), dtype=np.uint8)
        pred[0, 0] = 1
        aligned = ev.align_mask_to_size(pred, 4, 4)
        self.assertEqual(aligned.shape, (4, 4))
        # Nearest-neighbour upsampling replicates each source pixel into a block.
        self.assertTrue(np.array_equal(aligned[:2, :2], np.ones((2, 2), dtype=np.uint8)))
        self.assertEqual(int(aligned.sum()), 4)


class TestABCGroups(unittest.TestCase):
    """A/B/C post-processing rules on synthetic forward outputs."""

    @staticmethod
    def _logit(probability: float) -> float:
        return float(np.log(probability / (1.0 - probability)))

    def _synthetic_raw(self) -> tuple[dict, np.ndarray]:
        # Four queries with base scores ~[0.9, 0.7, 0.3, 0.1]; tiny presence.
        base_probs = [0.9, 0.7, 0.3, 0.1]
        logits = torch.tensor(
            [[self._logit(p) for p in base_probs]], dtype=torch.float32
        ).reshape(1, 4, 1)
        presence_logit = torch.tensor(self._logit(0.01), dtype=torch.float32)
        masks = np.full((1, 4, 8, 8), -10.0, dtype=np.float32)
        masks[0, 0, 0:3, 0:3] = 10.0   # correct region (query 0, top base)
        masks[0, 1, 5:8, 5:8] = 10.0   # wrong region (query 1)
        masks[0, 2, 7, 7] = 10.0       # below threshold anyway
        masks[0, 3, 0, 7] = 10.0       # below threshold anyway
        raw = {
            "pred_logits": logits,
            "presence_logit_dec": presence_logit,
            "pred_masks": torch.tensor(masks),
        }
        gt = np.zeros((8, 8), dtype=np.uint8)
        gt[0:3, 0:3] = 1
        return raw, gt

    def test_official_group_suppressed_by_presence(self):
        raw, gt = self._synthetic_raw()
        result = ev.evaluate_abc_groups(raw, 0.5, 8, 8, gt)
        self.assertEqual(result["A_official"]["detection_count"], 0)
        self.assertFalse(result["A_official"]["pred_nonzero"])
        self.assertEqual(result["A_official"]["dice"], 0.0)

    def test_presence_masked_union_and_top1(self):
        raw, gt = self._synthetic_raw()
        result = ev.evaluate_abc_groups(raw, 0.5, 8, 8, gt)
        self.assertEqual(result["B_presence_masked"]["detection_count"], 2)
        self.assertTrue(result["B_presence_masked"]["pred_nonzero"])
        self.assertLess(result["B_presence_masked"]["dice"], 1.0)
        self.assertEqual(result["C_top1_base"]["detection_count"], 1)
        self.assertEqual(result["C_top1_base"]["top_query_index"], 0)
        self.assertAlmostEqual(result["C_top1_base"]["dice"], 1.0)

    def test_top1_matches_union_when_single_candidate(self):
        raw, gt = self._synthetic_raw()
        # Raise the threshold so only query 0 survives in group B.
        result = ev.evaluate_abc_groups(raw, 0.8, 8, 8, gt)
        self.assertEqual(result["B_presence_masked"]["detection_count"], 1)
        self.assertAlmostEqual(result["B_presence_masked"]["dice"], result["C_top1_base"]["dice"])

    def test_empty_when_no_base_candidate(self):
        raw, gt = self._synthetic_raw()
        result = ev.evaluate_abc_groups(raw, 0.95, 8, 8, gt)
        self.assertEqual(result["B_presence_masked"]["detection_count"], 0)
        self.assertFalse(result["C_top1_base"]["pred_nonzero"])
        self.assertEqual(result["C_top1_base"]["dice"], 0.0)


class TestAuditFixes(unittest.TestCase):
    """Regression tests for the code-audit fixes (atomic CSV, resume dedup, single grounding)."""

    def test_atomic_csv_write_leaves_no_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "metrics.csv"
            rows = [
                {
                    "video": "video01",
                    "dir_name": "video01_00080",
                    "frame_id": "frame_100",
                    "gt_positive": True,
                    "gt_area_pixels": 10,
                    "det_A": 0,
                    "pred_nonzero_A": False,
                    "dice_A": 0.0,
                    "status": "ok",
                    "error": "",
                }
            ]
            ev.write_metrics_csv(csv_path, rows)
            self.assertTrue(csv_path.is_file())
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])
            with csv_path.open(newline="", encoding="utf-8") as handle:
                restored = list(csv.DictReader(handle))
            self.assertEqual(len(restored), 1)
            self.assertEqual(restored[0]["frame_id"], "frame_100")
            # Rewriting replaces content atomically without leftover temp files.
            ev.write_metrics_csv(csv_path, rows + rows)
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])
            with csv_path.open(newline="", encoding="utf-8") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 2)

    def test_merge_resume_rows_deduplicates_and_reprocesses_failures(self):
        ok = {"video": "v", "frame_id": "f1", "status": "ok"}
        failed = {"video": "v", "frame_id": "f2", "status": "failed", "error": "boom"}
        duplicate_ok = {"video": "v", "frame_id": "f1", "status": "ok"}
        outside = {"video": "v", "frame_id": "f9", "status": "ok"}
        selected = {("v", "f1"), ("v", "f2")}
        merged = ev.merge_resume_rows([ok, failed, duplicate_ok, outside], selected)
        keys = [(r["video"], r["frame_id"]) for r in merged]
        self.assertEqual(keys, [("v", "f1")])  # ok kept once, failed dropped, outside dropped

    def test_text_prompt_encoding_matches_official_steps_without_grounding(self):
        class MockBackbone:
            def __init__(self):
                self.text_calls = []

            def forward_text(self, prompts, device=None):
                self.text_calls.append((list(prompts), device))
                return {"language_features": "lf", "language_mask": "lm"}

        class MockModel:
            def __init__(self):
                self.backbone = MockBackbone()
                self.grounding_calls = 0

            def _get_dummy_prompt(self):
                return "dummy_prompt"

            def forward_grounding(self, **kwargs):
                self.grounding_calls += 1
                return {"pred_logits": None}

        model = MockModel()
        processor = type("P", (), {"model": model, "device": "cuda"})()
        state = {"backbone_out": {"vision_features": "vf"}}
        returned = ev.apply_text_prompt_without_grounding(processor, state, "grasper")
        self.assertIs(returned, state)
        self.assertEqual(model.backbone.text_calls, [(["grasper"], "cuda")])
        self.assertEqual(state["backbone_out"]["language_features"], "lf")
        self.assertEqual(state["geometric_prompt"], "dummy_prompt")
        self.assertEqual(model.grounding_calls, 0)  # no grounding in the encoding step

    def test_text_prompt_encoding_requires_set_image_state(self):
        class MockModel:
            def __init__(self):
                self.backbone = type("B", (), {"forward_text": lambda self, p, device=None: {}})()

        processor = type("P", (), {"model": MockModel(), "device": "cuda"})()
        with self.assertRaises(ValueError):
            ev.apply_text_prompt_without_grounding(processor, {}, "grasper")


class TestPilotSelection(unittest.TestCase):
    def test_selects_8_positive_2_negative_from_diverse_videos(self):
        groups = ev.discover_frame_groups(DATASET_ROOT)
        pilot = ev.select_pilot_groups(groups, positives=8, negatives=2, seed=7)
        self.assertEqual(len(pilot), 10)
        self.assertEqual(sum(1 for g in pilot if ev.frame_is_grasper_positive(g)), 8)
        self.assertEqual(sum(1 for g in pilot if not ev.frame_is_grasper_positive(g)), 2)
        videos = [g.video for g in pilot]
        self.assertEqual(len(videos), len(set(videos)), "each pilot frame should come from a distinct video")

    def test_positive_negative_split_is_separated(self):
        groups = ev.discover_frame_groups(DATASET_ROOT)
        positives, negatives = ev.split_positive_negative(groups)
        self.assertGreater(len(positives), 5000)
        self.assertGreater(len(negatives), 1000)
        self.assertEqual(len(positives) + len(negatives), len(groups))


if __name__ == "__main__":
    unittest.main(verbosity=2)
