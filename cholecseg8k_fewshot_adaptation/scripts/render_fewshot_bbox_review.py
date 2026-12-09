"""Render 3-panel BBox review images for the EXACT 10-shot positives.

Reads data_manifest/fewshot_seed300.csv (never re-selects samples), computes
A/B boxes with the SAME ``boxes_for_row`` used for COCO generation, renders

    [ GT mask | A joint bbox | B component bboxes ]

at the original 854x480 per panel, and CROSS-CHECKS every rendered box
against the two training COCO JSONs so the previews provably show the real
training annotations.  Read-only for all existing manifests/COCO files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import fewshot_common as fc  # noqa: E402
from prepare_bbox_dataset import boxes_for_row  # noqa: E402  - identical algorithm

REVIEW_DIR = fc.DATA_AUDIT_DIR / "fewshot_positive_bbox_review"
MIN_AREA = 32
COCO_METHODS = {
    "A_joint": fc.MANIFEST_DIR / "coco" / "joint" / "train_fewshot_seed300.json",
    "B_components": fc.MANIFEST_DIR / "coco" / "components_min32" / "train_fewshot_seed300.json",
}


def load_font(size: int = 15):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def load_coco_boxes() -> dict[str, dict[str, list[tuple[int, int, int, int]]]]:
    """file_name -> {method: [xyxy, ...]} from the two training COCO JSONs."""
    result: dict[str, dict[str, list[tuple[int, int, int, int]]]] = {}
    for method, path in COCO_METHODS.items():
        coco = json.loads(path.read_text(encoding="utf-8"))
        boxes: dict[str, list[tuple[int, int, int, int]]] = {}
        for ann in coco["annotations"]:
            image = next(i for i in coco["images"] if i["id"] == ann["image_id"])
            x, y, w, h = ann["bbox"]
            boxes.setdefault(image["file_name"], []).append((x, y, x + w, y + h))
        for file_name, file_boxes in boxes.items():
            result.setdefault(file_name, {})[method] = sorted(file_boxes)
    return result


def overlay_mask(image: Image.Image, mask: np.ndarray, color, alpha: float):
    base = np.asarray(image).copy()
    overlay = base.copy()
    overlay[mask > 0] = color
    out = (base * (1 - alpha) + overlay * alpha).astype(np.uint8)
    return Image.fromarray(out)


def render_sample(row: dict, out_path: Path, font) -> dict:
    image_bgr = fc.imread_unicode(fc.DATASET_ROOT / row["image_rel"], 1)
    image = Image.fromarray(image_bgr[:, :, ::-1]).convert("RGB")
    mask, _ = fc.read_grasper_mask_cv2(fc.DATASET_ROOT / row["watershed_rel"])
    height, width = mask.shape

    row_for_boxes = dict(row)
    row_for_boxes["gt_positive"] = 1
    joint_boxes = boxes_for_row(row_for_boxes, "joint", MIN_AREA)
    component_boxes = boxes_for_row(row_for_boxes, "components", MIN_AREA)
    raw_components = fc.component_area_histogram(mask)["total"]

    # Panel 1: GT mask (higher alpha); panels 2/3: light mask + boxes.
    panels = []
    panel_specs = [
        ("GT Mask", overlay_mask(image, mask, (0, 220, 80), 0.42), []),
        ("A - Joint BBox", overlay_mask(image, mask, (0, 220, 80), 0.25),
         [(b, (40, 130, 255)) for b in joint_boxes]),
        (f"B - Component BBox (min_area={MIN_AREA})",
         overlay_mask(image, mask, (0, 220, 80), 0.25),
         [(b, (255, 140, 0)) for b in component_boxes]),
    ]
    for title, panel, boxes in panel_specs:
        draw = ImageDraw.Draw(panel)
        for box, color in boxes:
            draw.rectangle([box[0], box[1], box[2] - 1, box[3] - 1],
                           outline=color, width=4)
        draw.rectangle([0, 0, panel.width, 24], fill=(0, 0, 0))
        draw.text((8, 4), title, fill=(255, 255, 255), font=font)
        panels.append(panel)

    canvas = Image.new("RGB", (width * 3, height + 30), (20, 20, 20))
    for i, panel in enumerate(panels):
        canvas.paste(panel, (i * width, 30))
    header = ImageDraw.Draw(canvas)
    header.text(
        (8, 7),
        f"{row['video']} / {row['frame_id']}   GT area={row['gt_area']}px   "
        f"raw components={raw_components}   A boxes={len(joint_boxes)}   "
        f"B boxes={len(component_boxes)}",
        fill=(240, 240, 240), font=font,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)

    return {
        "raw_components": raw_components,
        "A_joint_boxes_xyxy": [list(b) for b in joint_boxes],
        "B_components_boxes_xyxy": [list(b) for b in component_boxes],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path,
                        default=fc.MANIFEST_DIR / "fewshot_seed300.csv")
    parser.add_argument("--output-dir", type=Path, default=REVIEW_DIR)
    args = parser.parse_args()

    rows = fc.read_csv_rows(args.manifest)
    positives = [r for r in rows if r["role"] == "positive"]
    if len(positives) != 10:
        raise SystemExit(f"expected exactly 10 positive rows, got {len(positives)}")

    coco_boxes = load_coco_boxes()
    font = load_font()
    index_entries = []
    mismatches = []
    for row in positives:
        rel = row["image_rel"]
        preview = args.output_dir / f"review_{row['video']}_{row['frame_id']}.png"
        info = render_sample(row, preview, font)

        expected = coco_boxes.get(rel, {})
        a_expected = expected.get("A_joint")
        b_expected = expected.get("B_components")
        rendered_a = sorted(tuple(b) for b in info["A_joint_boxes_xyxy"])
        rendered_b = sorted(tuple(b) for b in info["B_components_boxes_xyxy"])
        a_match = a_expected == rendered_a
        b_match = b_expected == rendered_b
        if not a_match or not b_match:
            mismatches.append({
                "image": rel,
                "A_match": a_match, "B_match": b_match,
                "rendered_A": info["A_joint_boxes_xyxy"], "coco_A": a_expected,
                "rendered_B": info["B_components_boxes_xyxy"], "coco_B": b_expected,
            })

        index_entries.append({
            "video": row["video"],
            "dir_name": row["dir_name"],
            "frame_id": row["frame_id"],
            "role": row["role"],
            "image_rel": rel,
            "watershed_rel": row["watershed_rel"],
            "gt_area_pixels": int(row["gt_area"]),
            # POSIX separators so the index stays portable to Linux/AutoDL.
            "preview_file": preview.relative_to(fc.FEWSHOT_DIR).as_posix(),
            "raw_components": info["raw_components"],
            "A_joint_boxes_xyxy": info["A_joint_boxes_xyxy"],
            "B_components_boxes_xyxy": info["B_components_boxes_xyxy"],
            "matches_coco": {"A_joint": a_match, "B_components": b_match},
        })
        print(f"rendered {preview.name}: A boxes={len(info['A_joint_boxes_xyxy'])}, "
              f"B boxes={len(info['B_components_boxes_xyxy'])}, "
              f"coco_match A={a_match} B={b_match}")

    if mismatches:
        fc.write_json(args.output_dir / "bbox_mismatches.json", mismatches)
        raise SystemExit(f"{len(mismatches)} preview/COCO mismatches - see "
                         f"{args.output_dir / 'bbox_mismatches.json'}")

    fc.write_json(args.output_dir / "index.json", {
        "manifest": args.manifest.relative_to(fc.FEWSHOT_DIR).as_posix(),
        "min_area_method_b": MIN_AREA,
        "positive_count": len(index_entries),
        "all_boxes_match_training_coco": True,
        "coco_sources": {
            k: v.relative_to(fc.PROJECT_ROOT).as_posix()
            for k, v in COCO_METHODS.items()
        },
        "samples": index_entries,
    })
    print(f"All {len(index_entries)} previews match both training COCO JSONs exactly.")
    print(f"Index: {args.output_dir / 'index.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
