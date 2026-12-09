"""Regression tests for the human-reviewed manual grouping (v1).

Independently recomputes component geometry from the ORIGINAL masks and
checks the stored manual boxes cover each group exactly, that the manual COCO
loads through the official dataset path, and that the previous A/B COCO JSONs
are bit-identical to their recorded hashes.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TESTS))

import fewshot_common as fc  # noqa: E402
import train as train_launcher  # noqa: E402
from apply_manual_review import (  # noqa: E402
    PREVIEW_DIR,
    analyze_components,
    group_bbox_from_pixels,
    official_loader_smoke,
)

MANUAL_DIR = fc.MANIFEST_DIR / "manual_review"
GROUPS = json.loads((MANUAL_DIR / "manual_groups.json").read_text(encoding="utf-8"))
COCO_PATH = MANUAL_DIR / "train_fewshot_seed300_manual.json"
MANUAL_FRAMES = {("video01", "frame_14894"), ("video24", "frame_9713"),
                 ("video37", "frame_740")}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_expected_counts_and_rules():
    samples = GROUPS["samples"]
    assert len(samples) == 10
    assert sum(len(s["groups"]) for s in samples) == 13
    manual = [s for s in samples if (s["video"], s["frame_id"]) in MANUAL_FRAMES]
    assert len(manual) == 3
    assert all(len(s["groups"]) == 2 for s in manual)
    singles = [s for s in samples if (s["video"], s["frame_id"]) not in MANUAL_FRAMES]
    assert len(singles) == 7 and all(len(s["groups"]) == 1 for s in singles)
    assert all(s["rule"] == "single_component_joint" for s in singles)


def test_video01_merges_bottom_left_pair_only():
    sample = next(s for s in GROUPS["samples"]
                  if s["video"] == "video01" and s["frame_id"] == "frame_14894")
    assert len(sample["components"]) == 3
    merged = [g for g in sample["groups"] if len(g["component_ids"]) == 2]
    single = [g for g in sample["groups"] if len(g["component_ids"]) == 1]
    assert len(merged) == 1 and len(single) == 1
    # The merged pair is the two bottom-left components; the singleton is
    # the top-right one (spatially verified by apply_manual_review as well).
    comp_by_id = {c["component_id"]: c for c in sample["components"]}
    top_right_xyxy = tuple(single[0]["bbox_xyxy"])
    assert comp_by_id[single[0]["component_ids"][0]]["centroid_relative"][1] < 0.2
    assert top_right_xyxy[0] > 400  # right side of the 854px image
    merged_ids = merged[0]["component_ids"]
    assert all(comp_by_id[i]["centroid_relative"][0] < 0.2 for i in merged_ids)
    assert all(comp_by_id[i]["centroid_relative"][1] > 0.6 for i in merged_ids)


def test_boxes_exactly_cover_groups_from_original_masks():
    for sample in GROUPS["samples"]:
        mask, (height, width) = fc.read_grasper_mask_cv2(
            fc.DATASET_ROOT / sample["watershed_rel"]
        )
        _, labels, _, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for group in sample["groups"]:
            box = tuple(group["bbox_xyxy"])
            x1, y1, x2, y2 = box
            assert x2 > x1 and y2 > y1, f"zero-area box {box}"
            assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, box
            pixel_bbox = group_bbox_from_pixels(labels, group["component_ids"])
            assert box == pixel_bbox, f"{sample['frame_id']} T{group['target_id']}"


def test_manual_coco_matches_manual_groups_and_official_loader():
    coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))
    assert len(coco["images"]) == 20 and len(coco["annotations"]) == 13
    assert coco["categories"] == [{"id": 1, "name": "grasper",
                                   "supercategory": "surgical_instrument"}]
    images_by_id = {i["id"]: i for i in coco["images"]}
    boxes_by_file: dict[str, set[tuple[int, int, int, int]]] = {}
    for ann in coco["annotations"]:
        image = images_by_id[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        boxes_by_file.setdefault(image["file_name"], set()).add((x, y, x + w, y + h))
    for sample in GROUPS["samples"]:
        expected = {tuple(g["bbox_xyxy"]) for g in sample["groups"]}
        assert boxes_by_file.get(sample["image_rel"], set()) == expected
    # Negative images carry no annotation at all.
    rows = fc.read_csv_rows(fc.MANIFEST_DIR / "fewshot_seed300.csv")
    negatives = [r["image_rel"] for r in rows if r["role"] == "negative"]
    assert all(rel not in boxes_by_file for rel in negatives)

    assert train_launcher.validate_coco_json(COCO_PATH, fc.DATASET_ROOT, "manual") == []
    assert official_loader_smoke(COCO_PATH) == {
        "datapoints": 20,
        "positive_images_with_boxes": 10,
        "negative_images_without_boxes": 10,
        "total_boxes": 13,
    }


def test_reference_cocos_are_bit_identical():
    recorded = json.loads(
        (MANUAL_DIR / "existing_coco_sha256.json").read_text(encoding="utf-8")
    )["sha256"]
    assert len(recorded) >= 6
    for rel, expected_hash in recorded.items():
        path = fc.PROJECT_ROOT / rel
        assert path.exists(), path
        assert sha256(path) == expected_hash, f"modified protected file: {rel}"


def test_previews_generated():
    for video, frame in MANUAL_FRAMES:
        assert (PREVIEW_DIR / f"{video}_{frame}_manual.png").exists()
    for sample in GROUPS["samples"]:
        assert (PREVIEW_DIR / f"final_{sample['video']}_{sample['frame_id']}.png").exists()
    assert (PREVIEW_DIR / "fewshot_final_overview.png").exists()
    manual_previews = list(PREVIEW_DIR.glob("*_manual.png"))
    assert len(manual_previews) == 3
    final_previews = list(PREVIEW_DIR.glob("final_*.png"))
    assert len(final_previews) == 10


def test_artifacts_contain_no_windows_path_separators():
    """Regression (Linux failure): every shipped manifest path must be POSIX.

    Scans every JSON/CSV under data_manifest/ plus the review index for
    backslash characters, which break Path resolution on Linux.
    """
    checked = 0
    for path in sorted(fc.MANIFEST_DIR.rglob("*")) + [fc.DATA_AUDIT_DIR
                                                      / "fewshot_positive_bbox_review"
                                                      / "index.json"]:
        if not path.is_file() or path.suffix not in {".json", ".csv"}:
            continue
        text = path.read_text(encoding="utf-8")
        assert "\\" not in text, f"Windows separator leaked into {path}"
        checked += 1
    assert checked >= 12, f"scan covered too few files: {checked}"


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("test_manual_review: ALL TESTS PASSED")
