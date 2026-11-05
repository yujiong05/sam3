"""Stage 3: video-level Train/Val/Test split + deterministic 10-shot pick.

Frames from one CholecSeg8k video are highly correlated, so the split is made
at VIDEO level (never by shuffling all 8080 frames).  The split objective is
computed from the stage-1 audit and is fully deterministic (no seed-dependent
loop order): every (test-video triple, val-video pair) combination is scored.

Outputs (data_manifest/):
    - split_videos.json      : the decision + per-video metrics + objective
    - train_manifest.csv     : every frame of the train videos
    - val_manifest.csv       : every frame of the val videos
    - test_manifest.csv      : every frame of the test videos
    - fewshot_seed300.csv    : 10 positives + 10 negatives (train videos only)
"""

from __future__ import annotations

import argparse
import itertools
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fewshot_common as fc  # noqa: E402

MANIFEST_FIELDS = [
    "video", "dir_name", "frame_id", "frame_number", "split",
    "width", "height",
    "image_rel", "watershed_rel", "gt_positive", "gt_area",
    "n_components_raw", "n_ge128", "joint_bbox", "joint_fill_ratio",
]

FEWSHOT_FIELDS = [
    "role", "video", "dir_name", "frame_id", "frame_number",
    "image_rel", "watershed_rel", "gt_area",
    "joint_bbox_xyxy", "n_components_ge128", "component_bboxes_xyxy",
]


def load_frame_stats(path: Path) -> list[dict]:
    rows = fc.read_csv_rows(path)
    for row in rows:
        row["frame_number"] = int(row["frame_number"])
        row["gt_positive"] = int(row["gt_positive"])
        row["gt_area"] = int(row["gt_area"])
        row["n_components_raw"] = int(row["n_components_raw"])
        row["n_ge128"] = int(row["n_ge128"])
    return rows


def video_metrics(rows: list[dict]) -> dict[str, dict]:
    metrics: dict[str, dict] = {}
    for row in rows:
        metrics.setdefault(row["video"], []).append(row)
    result = {}
    for video, vrows in metrics.items():
        positives = [r for r in vrows if r["gt_positive"] == 1]
        areas = np.array([r["gt_area"] for r in positives], dtype=np.float64)
        result[video] = {
            "frames": len(vrows),
            "positives": len(positives),
            "negatives": len(vrows) - len(positives),
            "pos_rate": len(positives) / len(vrows),
            "log_median_area": float(np.log(np.median(areas))) if len(areas) else None,
            "multi_component_frames": sum(1 for r in positives if r["n_ge128"] >= 2),
        }
    return result


def combo_stats(combo, m) -> dict:
    frames = sum(m[v]["frames"] for v in combo)
    positives = sum(m[v]["positives"] for v in combo)
    log_areas = [m[v]["log_median_area"] for v in combo if m[v]["log_median_area"] is not None]
    return {
        "frames": frames,
        "positives": positives,
        "negatives": frames - positives,
        "pos_rate": positives / frames,
        "log_mean_area": float(np.mean(log_areas)) if log_areas else None,
    }


def choose_split(m: dict[str, dict]) -> tuple[tuple[str, ...], tuple[str, ...], dict]:
    """Exhaustively enumerate (test 3 videos, val 2 videos) and score."""
    videos = sorted(m)
    global_frames = sum(m[v]["frames"] for v in videos)
    global_pos = sum(m[v]["positives"] for v in videos)
    global_pos_rate = global_pos / global_frames
    global_log_area = float(np.mean(
        [m[v]["log_median_area"] for v in videos if m[v]["log_median_area"] is not None]
    ))

    best = None
    for test in itertools.combinations(videos, 3):
        rest = [v for v in videos if v not in test]
        ts = combo_stats(test, m)
        # Hard requirements: the test set must contain positives AND negatives
        # so both detection and rejection are measured, and enough training
        # videos with positives must remain for a diverse 10-shot pick.
        if ts["positives"] == 0 or ts["negatives"] == 0:
            continue
        test_rates = sorted(m[v]["pos_rate"] for v in test)
        if test_rates[0] > 0.65 or test_rates[-1] < 0.35:
            continue  # need a negative-rich and a positive-rich test video
        for val in itertools.combinations(rest, 2):
            train = [v for v in rest if v not in val]
            train_pos_videos = sum(1 for v in train if m[v]["positives"] > 0)
            train_negatives = sum(m[v]["negatives"] for v in train)
            if train_pos_videos < 10 or train_negatives < 10:
                continue
            vs = combo_stats(val, m)
            if vs["positives"] == 0 or vs["negatives"] == 0:
                continue
            score = (
                8.0 * abs(ts["pos_rate"] - global_pos_rate)
                + 6.0 * abs(vs["pos_rate"] - global_pos_rate)
                + 2.0 * abs(ts["frames"] / global_frames - 3 / 17)
                + 2.0 * abs(vs["frames"] / global_frames - 2 / 17)
                + 0.5 * abs(ts["log_mean_area"] - global_log_area)
                + 0.5 * abs(vs["log_mean_area"] - global_log_area)
                + 0.01 * abs(train_pos_videos - 12)
            )
            key = (score, test, val)
            if best is None or key < best[0]:
                best = (key, test, val)
    if best is None:
        raise RuntimeError("No split satisfied the hard constraints; relax them.")
    (score, test, val) = best[0]
    return test, val, {
        "score": score,
        "global_pos_rate": global_pos_rate,
        "global_log_mean_median_area": global_log_area,
        "test": combo_stats(test, m),
        "val": combo_stats(val, m),
    }


def bbox_payload(row: dict) -> dict:
    joint = tuple(int(x) for x in row["joint_bbox"].split(","))
    group = None  # filled by caller when re-reading the mask
    return {"joint": joint, "row": row}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-stats", type=Path,
                        default=fc.DATA_AUDIT_DIR / "frame_stats.csv")
    parser.add_argument("--seed", type=int, default=300)
    parser.add_argument("--positives", type=int, default=10)
    parser.add_argument("--negatives", type=int, default=10)
    parser.add_argument("--min-frame-distance", type=int, default=25)
    parser.add_argument("--split-json", type=Path,
                        default=fc.MANIFEST_DIR / "split_videos.json")
    args = parser.parse_args()

    rows = load_frame_stats(args.frame_stats)
    m = video_metrics(rows)
    test, val, objective = choose_split(m)
    train = tuple(v for v in sorted(m) if v not in test and v not in val)
    print(f"train ({len(train)}): {train}")
    print(f"val   ({len(val)}): {val}")
    print(f"test  ({len(test)}): {test}")

    split_of = {}
    for v in train:
        split_of[v] = "train"
    for v in val:
        split_of[v] = "val"
    for v in test:
        split_of[v] = "test"

    manifest_rows = []
    for row in rows:
        out = dict(row)
        out["split"] = split_of[row["video"]]
        manifest_rows.append(out)
    for split in ("train", "val", "test"):
        sub = [r for r in manifest_rows if r["split"] == split]
        fc.write_csv(fc.MANIFEST_DIR / f"{split}_manifest.csv", sub, MANIFEST_FIELDS)
        print(f"{split}: {len(sub)} frames "
              f"({sum(r['gt_positive'] for r in sub)} positives)")

    split_doc = {
        "seed": args.seed,
        "unit": "video",
        "videos": {
            "train": list(train),
            "val": list(val),
            "test": list(test),
        },
        "per_video_metrics": m,
        "objective": objective,
        "notes": [
            "Adjacent CholecSeg8k frames are highly correlated; splitting by "
            "frame would leak temporal information, so videos never overlap.",
            "Test rows join 1:1 with cholecseg8k_reproduction/outputs/"
            "full_evaluation/by_video.csv for zero-shot comparison.",
            "The 10-shot positives and auxiliary negatives are drawn ONLY "
            "from train videos; val/test frames never enter training.",
        ],
    }
    fc.write_json(args.split_json, split_doc)

    # ------------------------------------------------------------------
    # Deterministic 10-shot selection (positives + auxiliary negatives)
    # ------------------------------------------------------------------
    train_rows = [r for r in manifest_rows if r["split"] == "train"]
    pos_candidates = [r for r in train_rows if r["gt_positive"] == 1]
    neg_candidates = [r for r in train_rows if r["gt_positive"] == 0]
    rng = random.Random(args.seed)
    chosen_pos = fc.spread_selection(
        pos_candidates, args.positives, rng, args.min_frame_distance
    )
    chosen_neg = fc.spread_selection(
        neg_candidates, args.negatives, rng, args.min_frame_distance
    )
    if len(chosen_pos) < args.positives or len(chosen_neg) < args.negatives:
        raise RuntimeError(
            f"Selection incomplete: {len(chosen_pos)} positives, "
            f"{len(chosen_neg)} negatives"
        )

    fewshot_rows = []
    for role, chosen in (("positive", chosen_pos), ("negative", chosen_neg)):
        for row in chosen:
            mask, _ = fc.read_grasper_mask_cv2(
                fc.DATASET_ROOT / row["watershed_rel"]
            )
            joint = fc.joint_bbox_xyxy(mask)
            comps = fc.component_boxes(mask, min_area=128)
            fewshot_rows.append({
                "role": role,
                "video": row["video"],
                "dir_name": row["dir_name"],
                "frame_id": row["frame_id"],
                "frame_number": row["frame_number"],
                "image_rel": row["image_rel"],
                "watershed_rel": row["watershed_rel"],
                "gt_area": row["gt_area"],
                "joint_bbox_xyxy": ",".join(map(str, joint)) if joint else "",
                "n_components_ge128": len(comps),
                "component_bboxes_xyxy": ";".join(
                    f"{b.x1},{b.y1},{b.x2},{b.y2}" for b in comps
                ),
            })
    fc.write_csv(
        fc.MANIFEST_DIR / f"fewshot_seed{args.seed}.csv",
        fewshot_rows,
        FEWSHOT_FIELDS,
    )
    pos_videos = sorted({r["video"] for r in fewshot_rows if r["role"] == "positive"})
    neg_videos = sorted({r["video"] for r in fewshot_rows if r["role"] == "negative"})
    print(f"fewshot positives from {len(pos_videos)} videos: {pos_videos}")
    print(f"fewshot negatives from {len(neg_videos)} videos: {neg_videos}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
