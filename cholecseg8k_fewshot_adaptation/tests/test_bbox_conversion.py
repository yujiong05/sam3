"""Unit tests for Grasper mask -> BBox conversion and COCO formatting."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import fewshot_common as fc  # noqa: E402
from eval_cholecseg8k import extract_grasper_gt  # noqa: E402


def test_empty_mask_has_no_boxes():
    mask = np.zeros((10, 12), dtype=np.uint8)
    assert fc.joint_bbox_xyxy(mask) is None
    assert fc.component_boxes(mask, min_area=1) == []


def test_joint_bbox_covers_all_foreground():
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[2:5, 3:8] = 1          # top-left blob
    mask[12:18, 20:28] = 1      # bottom-right blob
    box = fc.joint_bbox_xyxy(mask)
    assert box == (3, 2, 28, 18)


def test_components_split_and_min_area_filter():
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[2:5, 3:8] = 1          # area 15
    mask[12:18, 20:28] = 1      # area 48
    mask[19, 0] = 1             # area 1 - noise
    boxes = fc.component_boxes(mask, min_area=10)
    assert [(b.x1, b.y1, b.x2, b.y2) for b in boxes] == [(20, 12, 28, 18), (3, 2, 8, 5)]
    boxes_small = fc.component_boxes(mask, min_area=20)
    assert len(boxes_small) == 1 and boxes_small[0].area == 48


def test_coco_xywh_roundtrip():
    xyxy = (10, 20, 110, 220)
    xywh = fc.xyxy_to_coco_xywh(xyxy)
    assert xywh == (10, 20, 100, 200)
    assert tuple(int(v) for v in fc.coco_xywh_to_xyxy(xywh)) == xyxy


def test_coco_annotation_format():
    ann = fc.build_coco_annotation(7, 3, (10, 20, 110, 220), 1234)
    assert ann["id"] == 7 and ann["image_id"] == 3
    assert ann["category_id"] == fc.COCO_CATEGORY_ID == 1
    assert ann["bbox"] == [10, 20, 100, 200]  # absolute COCO xywh pixels
    assert ann["area"] == 1234 and ann["iscrowd"] == 0
    assert "segmentation" not in ann  # box-only training


def test_cv2_binarization_matches_official_pil_path():
    """The cv2 fast path must equal the official extract_grasper_gt."""
    rgb = np.zeros((5, 5, 3), dtype=np.uint8)
    rgb[1:3, 1:3] = (31, 31, 31)   # Grasper
    rgb[0, 0] = (170, 255, 0)      # colour-mask Grasper (must NOT match)
    rgb[4, 4] = (30, 31, 31)       # near-miss grey (must NOT match)
    official = extract_grasper_gt(rgb)
    fast = np.all(rgb == fc.GRASPER_RGB, axis=-1).astype(np.uint8)
    assert official.sum() == 4
    assert np.array_equal(official, fast)


def test_bbox_iou():
    a = (0, 0, 10, 10)
    assert fc.bbox_iou(a, (5, 5, 15, 15)) == 25 / 175
    assert fc.bbox_iou(a, (20, 20, 30, 30)) == 0.0
    assert fc.bbox_iou(a, a) == 1.0


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("test_bbox_conversion: ALL TESTS PASSED")
