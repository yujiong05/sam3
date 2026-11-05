"""Stage 2 + 4: BBox method A/B previews and COCO JSON generation.

Method A ("joint"):     one box over the union of all Grasper pixels.
Method B ("components"): one box per connected component >= min_area px.

Both variants are generated and remain PROVISIONAL until the user manually
confirms one strategy.  Nothing here trains the model.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fewshot_common as fc  # noqa: E402
from create_split import load_frame_stats  # noqa: E402

PREVIEW_DIR = fc.DATA_AUDIT_DIR / "bbox_previews"
COCO_DIR = fc.MANIFEST_DIR / "coco"


# ---------------------------------------------------------------------------
# Preview rendering
# ---------------------------------------------------------------------------


def load_frame(row: dict) -> tuple[Image.Image, np.ndarray]:
    image_bgr = fc.imread_unicode(fc.DATASET_ROOT / row["image_rel"], 1)
    mask, _ = fc.read_grasper_mask_cv2(fc.DATASET_ROOT / row["watershed_rel"])
    image = Image.fromarray(image_bgr[:, :, ::-1]).convert("RGB")
    return image, mask


def overlay_mask(image: Image.Image, mask: np.ndarray, color=(0, 220, 80)) -> Image.Image:
    base = np.asarray(image).copy()
    overlay = base.copy()
    overlay[mask > 0] = color
    out = (base * 0.55 + overlay * 0.45).astype(np.uint8)
    return Image.fromarray(out)


def draw_box(draw: ImageDraw.ImageDraw, box, color, width=3):
    draw.rectangle([box[0], box[1], box[2] - 1, box[3] - 1], outline=color, width=width)


def render_preview(row: dict, method_boxes: dict[str, list], path: Path) -> None:
    image, mask = load_frame(row)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    panels = []
    for title, color, key in (
        ("A: joint box", (40, 130, 255), "A"),
        ("B: component boxes", (255, 140, 0), "B"),
    ):
        panel = overlay_mask(image, mask)
        draw = ImageDraw.Draw(panel)
        for box in method_boxes[key]:
            draw_box(draw, box, color)
        tiny = fc.component_boxes(mask, min_area=1)
        kept = {tuple(b[:4]) for b in method_boxes["B"]}
        for box in tiny:
            if (box.x1, box.y1, box.x2, box.y2) not in kept:
                draw_box(draw, (box.x1, box.y1, box.x2, box.y2), (230, 40, 40), 2)
        draw.rectangle([0, 0, panel.width, 22], fill=(0, 0, 0))
        draw.text((6, 4), title, fill=color, font=font)
        panels.append(panel)

    canvas = Image.new("RGB", (image.width * 2, image.height + 46), (24, 24, 24))
    canvas.paste(panels[0], (0, 46))
    canvas.paste(panels[1], (image.width, 46))
    header = ImageDraw.Draw(canvas)
    header.text(
        (8, 6),
        f"{row['video']}/{row['frame_id']}  |  {row.get('tag', '')}  |  "
        f"GT area={row['gt_area']}px  raw_components={row['n_components_raw']}  "
        f"major(>=128px)={row['n_ge128']}  "
        f"red boxes = dropped <min_area components",
        fill=(240, 240, 240),
        font=font,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def select_preview_rows(rows: list[dict]) -> list[dict]:
    """Deterministically cover the requested geometric phenomena."""
    positives = [r for r in rows if r["gt_positive"] == 1]
    negatives = [r for r in rows if r["gt_positive"] == 0]
    picked: list[dict] = []
    used: set[tuple[str, str]] = set()

    def take(tag: str, candidates: list[dict], count: int, key) -> None:
        ranked = sorted(candidates, key=key)
        per_video: dict[str, int] = defaultdict(int)
        taken_for_tag = 0
        for row in ranked:
            if taken_for_tag >= count:
                break
            ident = (row["video"], row["frame_id"])
            if ident in used or per_video[row["video"]] >= 2:
                continue
            row = dict(row)
            row["tag"] = tag
            picked.append(row)
            used.add(ident)
            per_video[row["video"]] += 1
            taken_for_tag += 1

    singles = [r for r in positives if int(r["n_ge128"]) == 1]
    median_area = float(np.median([r["gt_area"] for r in positives]))
    take("single_median", singles, 3, lambda r: abs(r["gt_area"] - median_area))
    picked_snapshot = list(picked)
    two = [r for r in positives if int(r["n_ge128"]) == 2]
    take("two_major_components", two, 4, lambda r: float(r["joint_fill_ratio"] or 1))
    many = [r for r in positives if int(r["n_ge128"]) >= 3]
    take("many_components", many, 4, lambda r: -int(r["n_ge128"]))
    sparse = [r for r in positives if r["joint_fill_ratio"] != ""]
    take("sparse_joint_box", sparse, 4, lambda r: float(r["joint_fill_ratio"]))
    take("tiny_fragments", positives, 3, lambda r: -int(r["n_lt32"]))
    def aspect(r):
        return float(r["largest_component_aspect"]) if r["largest_component_aspect"] else 0.0

    take("elongated", positives, 3, lambda r: -aspect(r))
    take("largest_area", positives, 2, lambda r: -r["gt_area"])
    take("smallest_area", positives, 2, lambda r: r["gt_area"])
    take("negative_no_grasper", negatives, 2, lambda r: r["frame_id"])
    return picked


# ---------------------------------------------------------------------------
# COCO generation
# ---------------------------------------------------------------------------


def boxes_for_row(row: dict, method: str, min_area: int) -> list[tuple[int, int, int, int]]:
    if row["gt_positive"] != 1:
        return []
    mask, _ = fc.read_grasper_mask_cv2(fc.DATASET_ROOT / row["watershed_rel"])
    if method == "joint":
        box = fc.joint_bbox_xyxy(mask)
        return [box] if box else []
    if method == "components":
        return [(b.x1, b.y1, b.x2, b.y2) for b in fc.component_boxes(mask, min_area)]
    raise ValueError(f"unknown method {method}")


def build_coco_for_rows(
    rows: list[dict], method: str, min_area: int, info: dict
) -> dict:
    entries = []
    for row in rows:
        boxes = boxes_for_row(row, method, min_area)
        size = (int(row["height"]), int(row["width"]))
        entries.append({
            "image_rel": row["image_rel"],
            "size": size,
            "boxes": boxes,
            "mask_area": row["gt_area"],
        })
    return fc.build_coco_dataset(entries, info)


def method_stats(rows: list[dict], method: str, min_area: int) -> dict:
    per_image_boxes: list[int] = []
    tightness: list[float] = []
    multi: int = 0
    for row in rows:
        if row["gt_positive"] != 1:
            continue
        boxes = boxes_for_row(row, method, min_area)
        per_image_boxes.append(len(boxes))
        if len(boxes) >= 2:
            multi += 1
        box_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
        if row["gt_area"]:
            tightness.append(box_area / row["gt_area"])
    return {
        "positive_frames": len(per_image_boxes),
        "frames_with_multiple_boxes": multi,
        "mean_boxes_per_positive": float(np.mean(per_image_boxes)) if per_image_boxes else None,
        "mean_box_area_over_mask_area": float(np.mean(tightness)) if tightness else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-stats", type=Path,
                        default=fc.DATA_AUDIT_DIR / "frame_stats.csv")
    parser.add_argument("--min-area", type=int, default=32,
                        help="method-B minimum component area in pixels")
    parser.add_argument("--val-stride", type=int, default=5,
                        help="keep every Nth validation frame")
    parser.add_argument("--skip-previews", action="store_true")
    args = parser.parse_args()

    rows = load_frame_stats(args.frame_stats)

    if not args.skip_previews:
        previews = select_preview_rows(rows)
        print(f"Rendering {len(previews)} A/B previews ...")
        for row in previews:
            boxes = {
                "A": boxes_for_row(row, "joint", args.min_area),
                "B": boxes_for_row(row, "components", args.min_area),
            }
            name = f"{row['tag']}__{row['video']}_{row['frame_id']}.png"
            render_preview(row, boxes, PREVIEW_DIR / name)
        print(f"Wrote previews to {PREVIEW_DIR}")

    fewshot_rows = fc.read_csv_rows(fc.MANIFEST_DIR / "fewshot_seed300.csv")
    for row in fewshot_rows:
        row["gt_positive"] = 1 if row["role"] == "positive" else 0
        row["gt_area"] = int(row["gt_area"])
        row["n_ge128"] = int(row["n_components_ge128"])
        # frame_stats carries width/height; recover them here
        stats = next(
            (r for r in rows
             if r["video"] == row["video"] and r["frame_id"] == row["frame_id"]),
            None,
        )
        if stats is None:
            raise RuntimeError(f"frame stats missing for {row}")
        row["width"] = stats["width"]
        row["height"] = stats["height"]

    val_rows = load_frame_stats(fc.MANIFEST_DIR / "val_manifest.csv")
    val_rows = val_rows[:: args.val_stride]
    test_rows = load_frame_stats(fc.MANIFEST_DIR / "test_manifest.csv")

    summary: dict = {"min_area_method_b": args.min_area, "val_stride": args.val_stride}
    for method in ("joint", "components"):
        out_dir = COCO_DIR / (method if method == "joint" else f"{method}_min{args.min_area}")
        splits = {
            "train_fewshot_seed300": fewshot_rows,
            "val": val_rows,
            "test": test_rows,
        }
        summary[method] = {}
        for split, split_rows in splits.items():
            info = {
                "description": "CholecSeg8k grasper box-only adaptation",
                "method": method,
                "split": split,
                "min_component_area": args.min_area if method == "components" else None,
                "status": "PROVISIONAL - pending manual bbox-strategy confirmation",
            }
            coco = build_coco_for_rows(split_rows, method, args.min_area, info)
            out_path = out_dir / f"{split}.json"
            fc.write_json(out_path, coco)
            annotated_ids = {a["image_id"] for a in coco["annotations"]}
            summary[method][split] = {
                "images": len(coco["images"]),
                "annotations": len(coco["annotations"]),
                "negative_images_without_annotations": sum(
                    1 for e in coco["images"] if e["id"] not in annotated_ids
                ),
                **method_stats(split_rows, method, args.min_area),
            }
            print(f"{method}/{split}: {len(coco['images'])} images, "
                  f"{len(coco['annotations'])} boxes -> {out_path}")

    fc.write_json(fc.DATA_AUDIT_DIR / "bbox_dataset_summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
