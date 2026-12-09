"""Verify the 10 positive review previews and their exact COCO agreement."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import fewshot_common as fc  # noqa: E402

REVIEW_DIR = fc.DATA_AUDIT_DIR / "fewshot_positive_bbox_review"
COCO_SOURCES = {
    "A_joint": fc.MANIFEST_DIR / "coco" / "joint" / "train_fewshot_seed300.json",
    "B_components": fc.MANIFEST_DIR / "coco" / "components_min32" / "train_fewshot_seed300.json",
}


def coco_boxes_by_file() -> dict[str, dict[str, list[tuple[int, int, int, int]]]]:
    result = {}
    for method, path in COCO_SOURCES.items():
        coco = json.loads(path.read_text(encoding="utf-8"))
        images = {i["id"]: i["file_name"] for i in coco["images"]}
        for ann in coco["annotations"]:
            x, y, w, h = ann["bbox"]
            result.setdefault(images[ann["image_id"]], {}) \
                  .setdefault(method, []).append((x, y, x + w, y + h))
    return result


def test_manifest_has_exactly_ten_positives_and_index_matches():
    rows = [r for r in fc.read_csv_rows(fc.MANIFEST_DIR / "fewshot_seed300.csv")
            if r["role"] == "positive"]
    assert len(rows) == 10
    index = json.loads((REVIEW_DIR / "index.json").read_text(encoding="utf-8"))
    assert index["positive_count"] == 10
    assert index["all_boxes_match_training_coco"] is True
    manifest_keys = sorted((r["video"], r["frame_id"]) for r in rows)
    index_keys = sorted((s["video"], s["frame_id"]) for s in index["samples"])
    assert manifest_keys == index_keys


def test_all_ten_previews_exist_at_original_resolution():
    index = json.loads((REVIEW_DIR / "index.json").read_text(encoding="utf-8"))
    previews = list(REVIEW_DIR.glob("review_*.png"))
    assert len(previews) == 10, f"expected 10 previews, found {len(previews)}"
    for sample in index["samples"]:
        path = fc.FEWSHOT_DIR / sample["preview_file"]
        assert path.exists(), path
        with Image.open(path) as image:
            assert image.size == (854 * 3, 480 + 30), image.size


def test_index_boxes_equal_training_coco_exactly():
    """Independent re-check: index boxes == COCO boxes, sample by sample."""
    index = json.loads((REVIEW_DIR / "index.json").read_text(encoding="utf-8"))
    by_file = coco_boxes_by_file()
    for sample in index["samples"]:
        expected = by_file[sample["image_rel"]]
        rendered_a = sorted(tuple(b) for b in sample["A_joint_boxes_xyxy"])
        rendered_b = sorted(tuple(b) for b in sample["B_components_boxes_xyxy"])
        assert sorted(expected["A_joint"]) == rendered_a
        assert sorted(expected["B_components"]) == rendered_b
        assert sample["matches_coco"] == {"A_joint": True, "B_components": True}


def test_index_paths_are_posix_portable():
    """No Windows separators may leak into shipped artifacts (Linux fix)."""
    index = json.loads((REVIEW_DIR / "index.json").read_text(encoding="utf-8"))
    assert "\\" not in index["manifest"]
    assert all("\\" not in src for src in index["coco_sources"].values())
    for sample in index["samples"]:
        assert "\\" not in sample["preview_file"]
        assert "\\" not in sample["image_rel"]
        assert "\\" not in sample["watershed_rel"]


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("test_fewshot_review: ALL TESTS PASSED")
