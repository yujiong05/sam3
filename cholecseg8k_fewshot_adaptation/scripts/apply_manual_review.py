"""Apply the HUMAN-REVIEWED grouping corrections to the 10-shot positives.

Human decisions (provided after visual audit - this script never guesses
semantic relationships, it only verifies that the actual component geometry
matches the described spatial layout and then applies it):

  video01/frame_14894 (3 comps): top-right component alone; the TWO
      bottom-left components merged into one target          -> 2 boxes
  video24/frame_9713  (2 comps): left horizontal component and
      upper-middle vertical component are separate targets    -> 2 boxes
  video37/frame_740   (2 comps): left component and upper-right
      component are separate targets                          -> 2 boxes
  other 7 positives (1 comp each): unchanged single joint box -> 7 boxes

Expected totals: 10 positive + 10 negative images, 13 boxes.
Original masks, A/B COCO JSONs, and all historical results stay untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import fewshot_common as fc  # noqa: E402

MANUAL_DIR = fc.MANIFEST_DIR / "manual_review"
PREVIEW_DIR = fc.DATA_AUDIT_DIR / "manual_review_previews"
ZERO_SHOT_DIR = fc.PROJECT_ROOT / "cholecseg8k_reproduction" / "outputs" / "full_evaluation"
REFERENCE_COCOS = [
    fc.MANIFEST_DIR / "coco" / "joint" / "train_fewshot_seed300.json",
    fc.MANIFEST_DIR / "coco" / "joint" / "val.json",
    fc.MANIFEST_DIR / "coco" / "joint" / "test.json",
    fc.MANIFEST_DIR / "coco" / "components_min32" / "train_fewshot_seed300.json",
    fc.MANIFEST_DIR / "coco" / "components_min32" / "val.json",
    fc.MANIFEST_DIR / "coco" / "components_min32" / "test.json",
]


class ManualReviewError(RuntimeError):
    """Raised when the actual geometry contradicts the human description."""


@dataclass
class Component:
    label: int
    area: int
    bbox: tuple[int, int, int, int]  # xyxy, exclusive end
    centroid: tuple[float, float]
    rel: tuple[float, float]  # centroid / (width, height)


def analyze_components(mask: np.ndarray) -> list[Component]:
    count, labels, stats, cents = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    height, width = mask.shape
    components = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        cx, cy = cents[label]
        components.append(Component(
            label=int(label), area=int(area),
            bbox=(int(x), int(y), int(x + w), int(y + h)),
            centroid=(float(cx), float(cy)),
            rel=(float(cx / width), float(cy / height)),
        ))
    components.sort(key=lambda c: (-c.area, c.bbox[1], c.bbox[0]))
    return components


def component_payload(component: Component) -> dict:
    x1, y1, x2, y2 = component.bbox
    return {
        "component_id": component.label,
        "area": component.area,
        "bbox_xyxy": list(component.bbox),
        "bbox_wh": [x2 - x1, y2 - y1],
        "centroid_xy": [round(component.centroid[0], 2), round(component.centroid[1], 2)],
        "centroid_relative": [round(component.rel[0], 4), round(component.rel[1], 4)],
    }


def describe(comps: list[Component], width: int, height: int) -> str:
    lines = [f"image {width}x{height}"]
    for c in comps:
        lines.append(
            f"  component_id={c.label} area={c.area} bbox_xyxy={c.bbox} "
            f"centroid=({c.centroid[0]:.1f},{c.centroid[1]:.1f}) "
            f"rel=({c.rel[0]:.3f},{c.rel[1]:.3f})"
        )
    return "\n".join(lines)


# Human grouping rules (spatial, index-free) -------------------------------


def group_video01(comps: list[Component], width: int, height: int) -> list[list[int]]:
    """Top-right alone; the two bottom-left components merged."""
    if len(comps) != 3:
        raise ManualReviewError(
            f"video01/frame_14894 expects 3 components, found {len(comps)}\n"
            + describe(comps, width, height)
        )
    top_right = min(comps, key=lambda c: c.rel[1])  # topmost centroid
    others = [c for c in comps if c is not top_right]
    if top_right.rel[0] <= max(c.rel[0] for c in others):
        raise ManualReviewError(
            "video01/frame_14894: the topmost component is not also the "
            "rightmost one - geometry does not match 'top-right'\n"
            + describe(comps, width, height)
        )
    if not all(c.rel[1] > top_right.rel[1] and c.rel[0] < top_right.rel[0]
               for c in others):
        raise ManualReviewError(
            "video01/frame_14894: remaining components are not bottom-left\n"
            + describe(comps, width, height)
        )
    return [[top_right.label], [c.label for c in sorted(others, key=lambda c: c.rel[0])]]


def group_video24(comps: list[Component], width: int, height: int) -> list[list[int]]:
    """Left HORIZONTAL component and upper-middle VERTICAL component, separate."""
    if len(comps) != 2:
        raise ManualReviewError(
            f"video24/frame_9713 expects 2 components, found {len(comps)}\n"
            + describe(comps, width, height)
        )

    def wh(c: Component):
        return c.bbox[2] - c.bbox[0], c.bbox[3] - c.bbox[1]

    horizontal = [c for c in comps if wh(c)[0] > wh(c)[1]]
    vertical = [c for c in comps if wh(c)[1] > wh(c)[0]]
    if len(horizontal) != 1 or len(vertical) != 1:
        raise ManualReviewError(
            "video24/frame_9713: expected one horizontal (w>h) and one "
            "vertical (h>w) component\n" + describe(comps, width, height)
        )
    horizontal, vertical = horizontal[0], vertical[0]
    if horizontal.rel[0] >= vertical.rel[0]:
        raise ManualReviewError(
            "video24/frame_9713: horizontal component is not the left one\n"
            + describe(comps, width, height)
        )
    if vertical.rel[1] >= horizontal.rel[1]:
        raise ManualReviewError(
            "video24/frame_9713: vertical component is not the upper one\n"
            + describe(comps, width, height)
        )
    return [[horizontal.label], [vertical.label]]


def group_video37(comps: list[Component], width: int, height: int) -> list[list[int]]:
    """Left component and upper-right component, separate."""
    if len(comps) != 2:
        raise ManualReviewError(
            f"video37/frame_740 expects 2 components, found {len(comps)}\n"
            + describe(comps, width, height)
        )
    left, right = sorted(comps, key=lambda c: c.rel[0])
    if right.rel[1] >= left.rel[1] or right.rel[0] <= 0.5:
        raise ManualReviewError(
            "video37/frame_740: the second component is not upper-right\n"
            + describe(comps, width, height)
        )
    return [[left.label], [right.label]]


MANUAL_RULES = {
    ("video01", "frame_14894"): group_video01,
    ("video24", "frame_9713"): group_video24,
    ("video37", "frame_740"): group_video37,
}


def group_bbox_from_pixels(
    labels: np.ndarray, group_labels: list[int]
) -> tuple[int, int, int, int]:
    """Exact min-enclosing rect of the UNION of the group's pixels."""
    group_mask = np.isin(labels, group_labels)
    return fc.joint_bbox_xyxy(group_mask.astype(np.uint8))


# Rendering -----------------------------------------------------------------


def load_font(size: int = 16):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def overlay(image: Image.Image, mask: np.ndarray, alpha: float = 0.40):
    base = np.asarray(image).copy()
    color = np.zeros_like(base)
    color[mask > 0] = (0, 220, 80)
    return Image.fromarray((base * (1 - alpha) + color * alpha).astype(np.uint8))


def render_annotation(
    row: dict,
    boxes: list[tuple[int, int, int, int]],
    out_path: Path,
    font,
    title: str,
) -> None:
    image_bgr = fc.imread_unicode(fc.DATASET_ROOT / row["image_rel"], 1)
    image = Image.fromarray(image_bgr[:, :, ::-1]).convert("RGB")
    mask, _ = fc.read_grasper_mask_cv2(fc.DATASET_ROOT / row["watershed_rel"])
    panel = overlay(image, mask)
    draw = ImageDraw.Draw(panel)
    colors = [(255, 140, 0), (40, 130, 255), (200, 60, 255), (40, 200, 200)]
    for i, box in enumerate(boxes, start=1):
        color = colors[(i - 1) % len(colors)]
        draw.rectangle([box[0], box[1], box[2] - 1, box[3] - 1], outline=color, width=4)
        label = f"T{i} xyxy={box}"
        lx, ly = box[0], max(0, box[1] - 20)
        draw.rectangle([lx, ly, lx + 8 * len(label) + 10, ly + 18], fill=(0, 0, 0))
        draw.text((lx + 4, ly + 2), label, fill=color, font=font)
    draw.rectangle([0, 0, panel.width, 26], fill=(0, 0, 0))
    draw.text((8, 5), title, fill=(255, 255, 255), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(out_path)


# Verification helpers ------------------------------------------------------


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_boxes(
    boxes: list[tuple[int, int, int, int]],
    labels: np.ndarray,
    groups: list[list[int]],
    width: int,
    height: int,
) -> None:
    assert len(boxes) == len(groups)
    for box, group_labels in zip(boxes, groups):
        x1, y1, x2, y2 = box
        assert x2 > x1 and y2 > y1, f"zero-area box {box}"
        assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, f"out of bounds {box}"
        pixel_bbox = group_bbox_from_pixels(labels, group_labels)
        assert box == pixel_bbox, (
            f"box {box} does not exactly cover group {group_labels} "
            f"(pixel bbox {pixel_bbox})"
        )


def official_loader_smoke(coco_path: Path) -> dict:
    from sam3.train.data.sam3_image_dataset import Sam3ImageDataset

    dataset = Sam3ImageDataset(
        img_folder=str(fc.DATASET_ROOT),
        ann_file=str(coco_path),
        transforms=[],
        load_segmentation=False,
        max_ann_per_img=500000,
        multiplier=1,
        training=True,
        use_caching=False,
    )
    total_boxes = 0
    positive_images = negative_images = 0
    for dp_id in dataset.ids.tolist():
        queries, annotations = dataset.coco.loadQueriesAndAnnotationsFromDatapoint(dp_id)
        assert len(queries) == 1 and queries[0]["query_text"] == "grasper"
        total_boxes += len(annotations)
        if annotations:
            positive_images += 1
        else:
            negative_images += 1
    return {
        "datapoints": len(dataset),
        "positive_images_with_boxes": positive_images,
        "negative_images_without_boxes": negative_images,
        "total_boxes": total_boxes,
    }


# Main ----------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    # Hash all protected files BEFORE any write.
    protected = REFERENCE_COCOS + [
        ZERO_SHOT_DIR / "metrics.csv",
        ZERO_SHOT_DIR / "summary.json",
    ]
    # POSIX keys so the hash registry is portable to Linux/AutoDL.
    hashes_before = {
        p.relative_to(fc.PROJECT_ROOT).as_posix(): sha256(p) for p in protected
    }

    rows = fc.read_csv_rows(fc.MANIFEST_DIR / "fewshot_seed300.csv")
    positives = [r for r in rows if r["role"] == "positive"]
    negatives = [r for r in rows if r["role"] == "negative"]
    assert len(positives) == 10 and len(negatives) == 10

    stats_rows = fc.read_csv_rows(fc.DATA_AUDIT_DIR / "frame_stats.csv")
    stats_by_key = {(r["video"], r["frame_id"]): r for r in stats_rows}
    joint_coco = json.loads(
        (fc.MANIFEST_DIR / "coco" / "joint" / "train_fewshot_seed300.json")
        .read_text(encoding="utf-8")
    )
    joint_boxes_by_file = {}
    for ann in joint_coco["annotations"]:
        image = next(i for i in joint_coco["images"] if i["id"] == ann["image_id"])
        x, y, w, h = ann["bbox"]
        joint_boxes_by_file[image["file_name"]] = (x, y, x + w, y + h)

    font = load_font()
    samples = []
    coco_entries = []
    total_boxes = 0
    for row in positives:
        mask, (height, width) = fc.read_grasper_mask_cv2(
            fc.DATASET_ROOT / row["watershed_rel"]
        )
        count, labels, _, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        comps = analyze_components(mask)
        key = (row["video"], row["frame_id"])

        if key in MANUAL_RULES:
            groups = MANUAL_RULES[key](comps, width, height)
            rule = MANUAL_RULES[key].__name__
        else:
            if len(comps) != 1:
                raise ManualReviewError(
                    f"{key}: expected a single component, found {len(comps)}\n"
                    + describe(comps, width, height)
                )
            groups = [[comps[0].label]]
            rule = "single_component_joint"

        boxes = [group_bbox_from_pixels(labels, group) for group in groups]
        verify_boxes(boxes, labels, groups, width, height)

        # The 7 unchanged positives must keep exactly the joint/A annotation.
        if key not in MANUAL_RULES:
            joint_box = joint_boxes_by_file[row["image_rel"]]
            assert boxes[0] == joint_box, f"{key}: {boxes[0]} != joint {joint_box}"

        rel = row["image_rel"]
        samples.append({
            "video": row["video"],
            "frame_id": row["frame_id"],
            "image_rel": rel,
            "watershed_rel": row["watershed_rel"],
            "gt_area_pixels": int(row["gt_area"]),
            "rule": rule,
            "components": [component_payload(c) for c in comps],
            "groups": [
                {
                    "target_id": i + 1,
                    "component_ids": group,
                    "bbox_xyxy": list(box),
                    "bbox_xywh_coco": list(fc.xyxy_to_coco_xywh(box)),
                }
                for i, (group, box) in enumerate(zip(groups, boxes))
            ],
        })
        coco_entries.append({
            "image_rel": rel,
            "size": (height, width),
            "boxes": boxes,
            "mask_area": int(row["gt_area"]),
        })
        total_boxes += len(boxes)

    # COCO for ALL 20 images (positives with manual boxes, negatives empty).
    for row in negatives:
        stats = stats_by_key[(row["video"], row["frame_id"])]
        coco_entries.append({
            "image_rel": row["image_rel"],
            "size": (int(stats["height"]), int(stats["width"])),
            "boxes": [],
            "mask_area": 0,
        })

    expected_boxes = 13
    if total_boxes != expected_boxes:
        raise ManualReviewError(f"expected {expected_boxes} boxes, got {total_boxes}")

    coco = fc.build_coco_dataset(coco_entries, {
        "description": "CholecSeg8k grasper 10-shot with HUMAN-REVIEWED grouping",
        "split": "train_fewshot_seed300_manual",
        "status": "manual review v1 - pending final user confirmation",
    })
    coco_path = MANUAL_DIR / "train_fewshot_seed300_manual.json"
    fc.write_json(coco_path, coco)

    fc.write_json(MANUAL_DIR / "manual_groups.json", {
        "human_decisions": {
            "video01/frame_14894": "top-right alone; two bottom-left merged (2 boxes)",
            "video24/frame_9713": "left horizontal + upper-middle vertical, separate (2 boxes)",
            "video37/frame_740": "left + upper-right, separate (2 boxes)",
            "other_7_positives": "single component -> unchanged joint box (1 box each)",
        },
        "expected_counts": {
            "positive_images": 10, "negative_images": 10,
            "positive_boxes": expected_boxes,
        },
        "samples": samples,
        "coco_file": coco_path.relative_to(fc.FEWSHOT_DIR).as_posix(),
    })
    fc.write_csv(
        MANUAL_DIR / "manual_bboxes.csv",
        [
            {
                "video": s["video"], "frame_id": s["frame_id"], "rule": s["rule"],
                "target_id": g["target_id"],
                "component_ids": ";".join(map(str, g["component_ids"])),
                "bbox_xyxy": ",".join(map(str, g["bbox_xyxy"])),
                "bbox_xywh_coco": ",".join(map(str, g["bbox_xywh_coco"])),
            }
            for s in samples for g in s["groups"]
        ],
        ["video", "frame_id", "rule", "target_id", "component_ids",
         "bbox_xyxy", "bbox_xywh_coco"],
    )

    # ---- Visualisation ---------------------------------------------------
    for sample in samples:
        boxes = [tuple(g["bbox_xyxy"]) for g in sample["groups"]]
        row = next(r for r in positives
                   if r["video"] == sample["video"]
                   and r["frame_id"] == sample["frame_id"])
        name = f"{sample['video']}_{sample['frame_id']}"
        render_annotation(
            row, boxes, PREVIEW_DIR / f"final_{name}.png", font,
            f"FINAL {name} | boxes={len(boxes)}",
        )
        if (sample["video"], sample["frame_id"]) in MANUAL_RULES:
            render_annotation(
                row, boxes, PREVIEW_DIR / f"{name}_manual.png", font,
                f"MANUAL {name} | rule={sample['rule']} | boxes={len(boxes)}",
            )

    # Contact-sheet overview of the final 10-positive annotations.
    tiles = [
        Image.open(PREVIEW_DIR / f"final_{s['video']}_{s['frame_id']}.png")
        .resize((427, 240))
        for s in samples
    ]
    sheet = Image.new("RGB", (427 * 5, 240 * 2 + 30), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), "Final human-reviewed 10-shot positive annotations",
              fill=(240, 240, 240), font=font)
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 5) * 427, (i // 5) * 240 + 30))
    sheet.save(PREVIEW_DIR / "fewshot_final_overview.png")

    # ---- Validation ------------------------------------------------------
    loader_stats = official_loader_smoke(coco_path)
    expected_loader = {
        "datapoints": 20, "positive_images_with_boxes": 10,
        "negative_images_without_boxes": 10, "total_boxes": expected_boxes,
    }
    assert loader_stats == expected_loader, (loader_stats, expected_loader)

    # Protected files must be bit-identical after everything we did.
    hashes_after = {
        p.relative_to(fc.PROJECT_ROOT).as_posix(): sha256(p) for p in protected
    }
    changed = [k for k in hashes_before if hashes_before[k] != hashes_after[k]]
    assert not changed, f"protected files changed: {changed}"
    fc.write_json(MANUAL_DIR / "existing_coco_sha256.json", {
        "note": "A/B COCO JSONs and zero-shot result files are read-only; "
                "hashes recorded before and verified after manual-review generation.",
        "sha256": hashes_after,
    })

    print(json.dumps({
        "manual_coco": coco_path.relative_to(fc.PROJECT_ROOT).as_posix(),
        "images": len(coco["images"]),
        "annotations": len(coco["annotations"]),
        "loader_smoke": loader_stats,
        "protected_files_verified": len(hashes_after),
        "previews": str(PREVIEW_DIR.relative_to(fc.PROJECT_ROOT)),
    }, indent=2))
    print("Manual review applied and verified. Awaiting final user confirmation.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ManualReviewError as error:
        print(f"MANUAL REVIEW ABORTED - geometry does not match the human rule:\n{error}")
        raise SystemExit(2)
