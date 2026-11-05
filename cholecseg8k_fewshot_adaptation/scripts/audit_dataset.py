"""Stage 1: read-only CholecSeg8k dataset audit for the 10-shot experiment.

Reuses the verified discovery / Grasper-GT functions from the zero-shot
reproduction.  No SAM 3 inference and no writes outside
``cholecseg8k_fewshot_adaptation/data_audit/``.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fewshot_common as fc  # noqa: E402


FRAME_STATS_FIELDS = [
    "video",
    "dir_name",
    "frame_id",
    "frame_number",
    "image_rel",
    "watershed_rel",
    "image_ok",
    "watershed_ok",
    "width",
    "height",
    "gt_positive",
    "gt_area",
    "joint_bbox",
    "joint_fill_ratio",
    "n_components_raw",
    "n_lt16",
    "n_lt32",
    "n_lt64",
    "n_lt128",
    "n_ge128",
    "largest_component_area",
    "largest_component_bbox",
    "largest_component_aspect",
]


def parse_frame_number(frame_id: str) -> int:
    digits = "".join(ch for ch in frame_id.split("_")[-1] if ch.isdigit())
    return int(digits) if digits else -1


def summarize_areas(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "min": None, "p25": None, "median": None,
                "mean": None, "p75": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "p25": float(np.percentile(array, 25)),
        "median": float(np.percentile(array, 50)),
        "mean": float(array.mean()),
        "p75": float(np.percentile(array, 75)),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def audit_pairing(dataset_root: Path) -> dict[str, object]:
    """Check that every endo image has its three annotation partners."""
    suffixes = {
        "images": "*_endo.png",
        "raw_masks": "*_endo_mask.png",
        "color_masks": "*_endo_color_mask.png",
        "watershed_masks": "*_endo_watershed_mask.png",
    }
    # Identity is the file path relative to the dataset root with the
    # *_endo*.png suffix removed - frame numbers repeat ACROSS videos, so a
    # bare frame-id set would collide (e.g. frame_100 exists in many videos).
    stems: dict[str, set[str]] = {}
    for name, pattern in suffixes.items():
        stems[name] = set()
        for path in dataset_root.rglob(pattern):
            relative = path.relative_to(dataset_root).as_posix()
            stems[name].add(relative[: relative.find("_endo")])
    image_stems = stems["images"]
    return {
        "counts": {name: len(s) for name, s in stems.items()},
        "images_missing_raw_mask": sorted(image_stems - stems["raw_masks"]),
        "images_missing_color_mask": sorted(image_stems - stems["color_masks"]),
        "images_missing_watershed_mask": sorted(image_stems - stems["watershed_masks"]),
        "orphan_raw_masks": sorted(stems["raw_masks"] - image_stems),
        "orphan_color_masks": sorted(stems["color_masks"] - image_stems),
        "orphan_watershed_masks": sorted(stems["watershed_masks"] - image_stems),
    }


def cross_check_color_masks(
    groups: list, rows_by_key: dict[tuple[str, str], dict[str, object]], stride: int
) -> dict[str, object]:
    """Re-verify Grasper GT encoding on a deterministic sample of positives."""
    positives = [
        g for g in groups
        if rows_by_key[(g.video, g.frame_id)]["gt_positive"] == 1
    ]
    sample = positives[::stride]
    # Always include the first positive of every video for coverage.
    seen: set[str] = set()
    guaranteed: list = []
    for g in positives:
        if g.video not in seen:
            seen.add(g.video)
            guaranteed.append(g)
    for g in guaranteed:
        if g not in sample:
            sample.append(g)
    sample.sort(key=lambda g: str(g.image_path))

    ious: list[float] = []
    failures: list[dict[str, str]] = []
    for group in sample:
        watershed = fc.read_grasper_mask_cv2(group.watershed_mask_path)[0]
        color = fc.read_color_grasper_mask_cv2(group.color_mask_path)
        if watershed is None or color is None:
            failures.append({"video": group.video, "frame_id": group.frame_id,
                             "error": "decode_failure"})
            continue
        inter = int(np.logical_and(watershed, color).sum())
        union = int(np.logical_or(watershed, color).sum())
        iou = inter / union if union else 1.0
        if iou < 0.99:
            failures.append({"video": group.video, "frame_id": group.frame_id,
                             "iou": round(iou, 6)})
        ious.append(iou)
    return {
        "checked_frames": len(sample),
        "mean_iou": float(np.mean(ious)) if ious else None,
        "min_iou": float(np.min(ious)) if ious else None,
        "frames_below_0_99": failures,
        "note": "watershed RGB(31,31,31) vs colour-mask RGB(170,255,0)",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=fc.DATASET_ROOT)
    parser.add_argument("--color-check-stride", type=int, default=100)
    parser.add_argument("--skip-color-check", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    groups = fc.discover_frame_groups(args.dataset_root)
    print(f"Discovered {len(groups)} complete frame groups", flush=True)

    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    sizes_by_video: dict[str, set[tuple[int, int]]] = {}
    for index, group in enumerate(groups):
        image_size = fc.read_image_size(group.image_path)
        mask, mask_size = fc.read_grasper_mask_cv2(group.watershed_mask_path)
        image_ok = image_size is not None
        watershed_ok = mask is not None
        if not image_ok or not watershed_ok:
            failures.append({
                "video": group.video,
                "frame_id": group.frame_id,
                "image_ok": str(image_ok),
                "watershed_ok": str(watershed_ok),
            })
        if image_ok:
            sizes_by_video.setdefault(group.video, set()).add(image_size)

        area = int(mask.sum()) if mask is not None else 0
        hist = fc.component_area_histogram(mask) if mask is not None else fc.component_area_histogram(np.zeros((1, 1), dtype=np.uint8))
        joint = fc.joint_bbox_xyxy(mask) if mask is not None else None
        boxes = fc.component_boxes(mask, min_area=1) if mask is not None else []
        largest = boxes[0] if boxes else None
        joint_fill = None
        if joint is not None and area > 0:
            joint_fill = area / float((joint[2] - joint[0]) * (joint[3] - joint[1]))

        rows.append({
            "video": group.video,
            "dir_name": group.dir_name,
            "frame_id": group.frame_id,
            "frame_number": parse_frame_number(group.frame_id),
            "image_rel": group.image_path.relative_to(args.dataset_root).as_posix(),
            "watershed_rel": group.watershed_mask_path.relative_to(args.dataset_root).as_posix(),
            "image_ok": int(image_ok),
            "watershed_ok": int(watershed_ok),
            "width": mask_size[1] if mask_size else (image_size[1] if image_size else ""),
            "height": mask_size[0] if mask_size else (image_size[0] if image_size else ""),
            "gt_positive": int(area > 0),
            "gt_area": area,
            "joint_bbox": ",".join(map(str, joint)) if joint else "",
            "joint_fill_ratio": round(joint_fill, 6) if joint_fill is not None else "",
            "n_components_raw": hist["total"],
            "n_lt16": hist["lt16"],
            "n_lt32": hist["lt32"],
            "n_lt64": hist["lt64"],
            "n_lt128": hist["lt128"],
            "n_ge128": hist["ge128"],
            "largest_component_area": largest.area if largest else 0,
            "largest_component_bbox": f"{largest.x1},{largest.y1},{largest.x2},{largest.y2}" if largest else "",
            "largest_component_aspect": (
                round(max(largest.x2 - largest.x1, 1) / max(largest.y2 - largest.y1, 1), 4)
                if largest else ""
            ),
        })
        if (index + 1) % 500 == 0:
            elapsed = time.perf_counter() - started
            print(f"  audited {index + 1}/{len(groups)} frames ({elapsed:.1f}s)", flush=True)

    # Per-video aggregation
    videos: list[dict[str, object]] = []
    for video in sorted({r["video"] for r in rows}):
        vrows = [r for r in rows if r["video"] == video]
        positives = [r for r in vrows if r["gt_positive"] == 1]
        areas = [float(r["gt_area"]) for r in positives]
        multi_component = [r for r in positives if r["n_ge128"] >= 2]
        tiny_positive = [r for r in positives if r["gt_area"] < 100]
        videos.append({
            "video": video,
            "frames": len(vrows),
            "positives": len(positives),
            "negatives": len(vrows) - len(positives),
            "positive_rate": round(len(positives) / len(vrows), 6),
            "image_sizes": [list(s) for s in sorted(sizes_by_video.get(video, set()))],
            "grasper_area": summarize_areas(areas),
            "frames_with_ge2_major_components": len(multi_component),
            "tiny_positive_frames_lt100px": len(tiny_positive),
            "mean_components_raw": round(statistics.fmean(r["n_components_raw"] for r in vrows), 4),
        })

    pairing = audit_pairing(args.dataset_root)
    color_check = None
    if not args.skip_color_check:
        rows_by_key = {(r["video"], r["frame_id"]): r for r in rows}
        color_check = cross_check_color_masks(groups, rows_by_key, args.color_check_stride)

    all_areas = [float(r["gt_area"]) for r in rows if r["gt_positive"] == 1]
    summary = {
        "dataset_root": str(args.dataset_root.relative_to(fc.PROJECT_ROOT)),
        "generated_by": "scripts/audit_dataset.py",
        "total_frames": len(rows),
        "total_videos": len(videos),
        "total_positives": sum(v["positives"] for v in videos),
        "total_negatives": sum(v["negatives"] for v in videos),
        "global_positive_rate": round(
            sum(v["positives"] for v in videos) / max(1, len(rows)), 6),
        "grasper_area_all_positives": summarize_areas(all_areas),
        "component_area_buckets_all_frames": {
            key: int(sum(int(r[key]) for r in rows))
            for key in ("n_lt16", "n_lt32", "n_lt64", "n_lt128", "n_ge128")
        },
        "frames_with_ge2_major_components": sum(v["frames_with_ge2_major_components"] for v in videos),
        "pairing_check": pairing,
        "decode_failures": failures,
        "grasper_encoding_cross_check": color_check,
        "per_video": videos,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }

    fc.write_csv(fc.DATA_AUDIT_DIR / "frame_stats.csv", rows, FRAME_STATS_FIELDS)
    fc.write_json(fc.DATA_AUDIT_DIR / "dataset_summary.json", summary)
    print(f"Wrote {fc.DATA_AUDIT_DIR / 'dataset_summary.json'}")
    print(f"Positives: {summary['total_positives']}, negatives: {summary['total_negatives']}, "
          f"failures: {len(failures)}, elapsed {summary['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
