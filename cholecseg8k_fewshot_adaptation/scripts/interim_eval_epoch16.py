"""Interim A/B inference evaluation of the Epoch-16 few-shot checkpoint.

Group A: original SAM 3 (checkpoints/sam3.pt).
Group B: the fine-tuned Trainer checkpoint transferred into the FULL
         segmentation model (name+shape-exact overlay; the untrained Mask
         Head keeps its sam3.pt weights; strict load; NaN/Inf scan).

Both groups share input images, prompt ("grasper"), preprocessing, the
official grounding path, presence/base/joint scoring, mask decoding, and the
0.5 threshold.  Data: 3 positives + 2 negatives per VAL video (video18 /
video43), deterministic seed 300.  If a video cannot supply the requested
negatives (video18 has none by dataset design), the shortfall is REPORTED,
never silently substituted.  GT is used only for post-hoc scoring.

Run on AutoDL (this machine has neither the checkpoint nor a 24GB+ GPU):
    python cholecseg8k_fewshot_adaptation/scripts/interim_eval_epoch16.py
Local CPU validation only (--dry-run: transfer simulation + sampling).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import fewshot_common as fc  # noqa: E402
from eval_cholecseg8k import (  # noqa: E402
    decode_candidate_mask,
    dice_iou,
    forward_frame,
    load_grasper_gt,
)
from inspect_checkpoint import transfer_finetuned_weights  # noqa: E402

DEFAULT_OUTPUT = fc.OUTPUTS_DIR / "seed300" / "interim_eval_epoch16"


def default_manifest_for_split(split: str) -> Path:
    """train/val/test manifests from the frozen video-level split."""
    return fc.MANIFEST_DIR / f"{split}_manifest.csv"


def default_output_for(split: str, all_val: bool) -> Path:
    if all_val:
        return fc.OUTPUTS_DIR / "seed300" / f"full_{split}_epoch16"
    # Keep the historical directory name for the sampled val mode.
    if split == "val":
        return DEFAULT_OUTPUT
    return fc.OUTPUTS_DIR / "seed300" / f"interim_eval_{split}_epoch16"

SAMPLE_FIELDS = [
    "video", "dir_name", "frame_id", "role", "gt_positive", "gt_area_pixels",
    "image_rel", "watershed_rel", "selection_index",
]

METRIC_FIELDS = [
    "video", "dir_name", "frame_id", "role", "gt_positive", "gt_area_pixels",
    "presence_A", "max_base_A", "max_joint_A", "det_count_A", "pred_nonzero_A",
    "pred_area_A", "tp_px_A", "fp_px_A", "fn_px_A", "dice_A", "iou_A",
    "dice_top1_A", "iou_top1_A", "infer_seconds_A",
    "presence_B", "max_base_B", "max_base_diff", "max_joint_B",
    "det_count_B", "pred_nonzero_B", "pred_area_B", "tp_px_B", "fp_px_B",
    "fn_px_B", "dice_B", "iou_B", "dice_top1_B", "iou_top1_B",
    "infer_seconds_B", "dice_diff", "iou_diff", "presence_diff",
    "joint_diff", "status", "error",
]


# ---------------------------------------------------------------------------
# Deterministic sampling
# ---------------------------------------------------------------------------


def build_samples(val_manifest: Path, seed: int, per_pos: int, per_neg: int):
    rows = fc.read_csv_rows(val_manifest)
    by_video: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        by_video.setdefault(row["video"], {"positive": [], "negative": []})[
            "positive" if int(row["gt_positive"]) == 1 else "negative"
        ].append(row)

    rng = random.Random(seed)
    samples: list[dict] = []
    shortfalls = []
    for video in sorted(by_video):
        for role, requested in (("positive", per_pos), ("negative", per_neg)):
            candidates = sorted(by_video[video][role],
                                key=lambda r: (r["dir_name"], r["frame_id"]))
            taken = rng.sample(candidates, min(requested, len(candidates)))
            if len(taken) < requested:
                shortfalls.append({
                    "video": video, "role": role,
                    "requested": requested, "available": len(candidates),
                })
            for index, row in enumerate(sorted(taken,
                                               key=lambda r: (r["dir_name"], r["frame_id"]))):
                samples.append({
                    "video": row["video"], "dir_name": row["dir_name"],
                    "frame_id": row["frame_id"], "role": role,
                    "gt_positive": int(row["gt_positive"]),
                    "gt_area_pixels": int(row["gt_area"]),
                    "image_rel": row["image_rel"],
                    "watershed_rel": row["watershed_rel"],
                    "selection_index": index,
                })
    return samples, shortfalls, len(rows)


def build_all_val_samples(val_manifest: Path):
    """FULL validation mode: every frame, manifest order, no sampling."""
    rows = fc.read_csv_rows(val_manifest)
    samples = []
    for row in rows:
        role = "positive" if int(row["gt_positive"]) == 1 else "negative"
        samples.append({
            "video": row["video"], "dir_name": row["dir_name"],
            "frame_id": row["frame_id"], "role": role,
            "gt_positive": int(row["gt_positive"]),
            "gt_area_pixels": int(row["gt_area"]),
            "image_rel": row["image_rel"],
            "watershed_rel": row["watershed_rel"],
            "selection_index": len(samples),
        })
    return samples, [], len(rows)


def limit_samples(samples: list[dict], max_samples: int | None):
    """Apply --max-samples WITHOUT changing the deterministic selection."""
    if max_samples is None:
        return samples, False
    if max_samples <= 0:
        raise ValueError("--max-samples must be >= 1")
    return samples[:max_samples], True


def archive_previous_run(output: Path) -> str | None:
    """Move an existing metrics/summary aside instead of silent overwrite.

    Old error rows (e.g. from a failed environment) must never be mixed into
    the new run's aggregates.  Returns the archive directory name or None.
    """
    if not (output / "metrics.csv").exists():
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    archive = output / "previous_runs" / stamp
    archive.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.csv", "summary.json", "per_video.csv",
                 "run_config.json"):
        source = output / name
        if source.exists():
            source.rename(archive / name)
    return archive.as_posix()


# ---------------------------------------------------------------------------
# Official scoring (mirrors evaluate.py / eval_cholecseg8k exactly)
# ---------------------------------------------------------------------------


def predict_details(raw, threshold: float, height: int, width: int) -> dict:
    logits = raw["pred_logits"].detach().float()
    presence = torch.sigmoid(
        raw["presence_logit_dec"].detach().float().reshape(-1)[0]
    ).item()
    base = torch.sigmoid(logits)                     # (1, Q, 1)
    joint = base * presence
    scores = joint[0, :, 0]
    keep = (scores > threshold).nonzero(as_tuple=True)[0].tolist()
    order = sorted(keep, key=lambda i: -float(scores[i]))

    masks = {i: decode_candidate_mask(raw["pred_masks"], i, height, width)
             for i in keep}
    boxes = {}
    if "pred_boxes" in raw:
        pred_boxes = raw["pred_boxes"].detach().float()
        for i in keep:
            if pred_boxes.ndim == 3:
                cx, cy, w, h = pred_boxes[0, i].tolist()
            else:
                cx, cy, w, h = pred_boxes[i].tolist()
            x1 = max(0.0, (cx - w / 2) * width)
            y1 = max(0.0, (cy - h / 2) * height)
            x2 = min(float(width), (cx + w / 2) * width)
            y2 = min(float(height), (cy + h / 2) * height)
            boxes[i] = (x1, y1, x2, y2)

    union = (np.any(np.stack([masks[i] for i in keep]), axis=0).astype(np.uint8)
             if keep else np.zeros((height, width), dtype=np.uint8))
    top1 = masks[order[0]] if order else np.zeros((height, width), dtype=np.uint8)
    return {
        "presence": presence,
        "max_base": float(base.max()),
        "max_joint": float(joint.max()),
        "keep": keep,
        "scores": {i: float(scores[i]) for i in keep},
        "masks": masks,
        "boxes": boxes,
        "union": union,
        "top1": top1,
    }


def pixel_counts(prediction: np.ndarray, gt: np.ndarray) -> dict:
    pred_bool = prediction.astype(bool)
    gt_bool = gt.astype(bool)
    tp = int(np.logical_and(pred_bool, gt_bool).sum())
    fp = int(np.logical_and(pred_bool, ~gt_bool).sum())
    fn = int(np.logical_and(~pred_bool, gt_bool).sum())
    return {"tp_px": tp, "fp_px": fp, "fn_px": fn}


# ---------------------------------------------------------------------------
# Safe array diagnostics + strict mask normalisation (server-side fix)
# ---------------------------------------------------------------------------


def describe_array(value, label: str) -> dict:
    """Collect array METADATA only - never formats the array contents."""
    import numpy as _np

    inspect_value = value
    if isinstance(value, torch.Tensor):
        try:
            inspect_value = value.detach().cpu()
        except RuntimeError:
            inspect_value = None
    info = {
        "label": label,
        "type": type(value).__qualname__,
        "type_module": type(value).__module__,
        "is_numpy_ndarray": type(value) is _np.ndarray,
        "is_torch_tensor": isinstance(value, torch.Tensor),
    }
    if inspect_value is None:
        info["error"] = "tensor could not be moved to CPU for inspection"
        return info
    try:
        array = inspect_value.numpy() if isinstance(inspect_value, torch.Tensor) \
            else inspect_value
        array = _np.asarray(array)
        info.update({
            "shape": tuple(int(v) for v in array.shape),
            "dtype": str(array.dtype),
            "strides": tuple(int(v) for v in array.strides),
            "c_contiguous": bool(array.flags["C_CONTIGUOUS"]),
            "writeable": bool(array.flags["WRITEABLE"]),
            "min": int(array.min()),
            "max": int(array.max()),
            "nonzero": int(_np.count_nonzero(array)),
        })
        if array.dtype.kind == "f":
            info["all_finite"] = bool(_np.isfinite(array).all())
    except Exception as error:  # noqa: BLE001 - metadata must never crash
        info["metadata_error"] = f"{type(error).__name__}: {error}"
    return info


def normalize_mask(value, reference_shape, label: str):
    """Convert any prediction/GT mask into a standard contiguous bool array.

    Strict contract (no silent fixes):
      - torch.Tensor -> detach/cpu/numpy
      - np.asarray -> plain ndarray (unwraps subclasses/views)
      - must be 2-D with EXACTLY reference_shape
      - numeric/bool dtype only; float NaN/Inf rejected
      - -> bool + ascontiguousarray
    No resizing, cropping, or NaN replacement.  Returns (mask, metadata).
    """
    before = describe_array(value, f"{label}::before")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.ndim != 2:
        raise ValueError(
            f"{label}: mask must be 2-D, got ndim={array.ndim} "
            f"shape={tuple(array.shape)}"
        )
    if tuple(array.shape) != tuple(reference_shape):
        raise ValueError(
            f"{label}: prediction mask shape {tuple(array.shape)} != GT shape "
            f"{tuple(reference_shape)}"
        )
    if array.dtype.kind not in "biuf":
        raise ValueError(
            f"{label}: unsupported dtype {array.dtype!r} "
            f"(kind={array.dtype.kind!r})"
        )
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError(f"{label}: float mask contains NaN/Inf values")
    normalized = np.ascontiguousarray(array.astype(bool))
    after = describe_array(normalized, f"{label}::after")
    return normalized, {"before": before, "after": after}


def evaluate_group(prediction: dict, gt: np.ndarray) -> dict:
    counts = pixel_counts(prediction["union"], gt)
    dice, iou = dice_iou(prediction["union"], gt)
    dice_t, iou_t = dice_iou(prediction["top1"], gt)
    return {
        "presence": prediction["presence"],
        "max_base": prediction["max_base"],
        "max_joint": prediction["max_joint"],
        "det_count": len(prediction["keep"]),
        "pred_nonzero": int(prediction["union"].sum() > 0),
        "pred_area": int(prediction["union"].sum()),
        **counts,
        "dice": round(dice, 6), "iou": round(iou, 6),
        "dice_top1": round(dice_t, 6), "iou_top1": round(iou_t, 6),
    }


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------


def load_font(size: int = 15):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def overlay(image: Image.Image, mask: np.ndarray, color, alpha: float):
    base = np.asarray(image).copy()
    layer = base.copy()
    layer[mask > 0] = color
    return Image.fromarray((base * (1 - alpha) + layer * alpha).astype(np.uint8))


def render_comparison(
    sample: dict,
    gt: np.ndarray,
    result_a: dict,
    result_b: dict,
    out_path: Path,
    font,
) -> None:
    image = Image.open(fc.DATASET_ROOT / sample["image_rel"]).convert("RGB")
    width, height = image.size

    panels = [(overlay(image, gt, (0, 220, 80), 0.45), "GT", None)]
    for result, tag, color in ((result_a, "A: original", (40, 130, 255)),
                               (result_b, "B: fine-tuned", (255, 140, 0))):
        panel = overlay(image, result["union"], color, 0.40)
        draw = ImageDraw.Draw(panel)
        for i, box in result["boxes"].items():
            draw.rectangle([box[0], box[1], box[2] - 1, box[3] - 1],
                           outline=color, width=3)
            draw.text((box[0] + 3, max(0, box[1] - 14)),
                      f"q{i} J={result['scores'][i]:.2f}", fill=color, font=font)
        header = (f"{tag} | P={result['presence']:.3f} "
                  f"Jmax={result['max_joint']:.3f} Bmax={result['max_base']:.3f} "
                  f"N={len(result['keep'])}")
        panels.append((panel, header, color))

    canvas = Image.new("RGB", (width * 4, height + 30), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7),
              f"{sample['video']}/{sample['frame_id']} role={sample['role']} "
              f"GTarea={sample['gt_area_pixels']}",
              fill=(240, 240, 240), font=font)
    canvas.paste(panels[0][0], (0, 30))
    draw.rectangle([0, 30, width, 52], fill=(0, 0, 0))
    draw.text((8, 33), "Ground Truth", fill=(0, 220, 80), font=font)
    for i, (panel, header, _) in enumerate(panels[1:], start=1):
        canvas.paste(panel, (i * width, 30))
        draw.rectangle([i * width, 30, (i + 1) * width, 52], fill=(0, 0, 0))
        draw.text((i * width + 8, 33), header, fill=(255, 255, 255), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_full_model(reference: Path, device: str):
    from sam3.model_builder import build_sam3_image_model

    return build_sam3_image_model(
        checkpoint_path=str(reference),
        load_from_HF=False,
        device=device,
        eval_mode=True,
        enable_segmentation=True,
    )


def aggregate(rows: list[dict], group: str, role: str) -> dict:
    """Aggregate one (group, role) cell.

    Positive misses count as Dice/IoU = 0 in the MACRO means.  The negative
    "empty==empty -> Dice 1" agreement is reported ONLY inside the negative
    cell and never mixed into positive metrics.  Pixel-level (micro) Dice
    sums TP/FP/FN over the whole subset and is reported separately from the
    per-frame macro mean.
    """
    subset = [r for r in rows if r["status"] == "ok" and r["role"] == role]
    if not subset:
        return {"frames": 0}
    result = {"frames": len(subset)}
    for key in ("presence", "max_base", "max_joint", "det_count", "dice",
                "iou", "dice_top1", "pred_area"):
        values = [float(r[f"{key}_{group}"]) for r in subset]
        result[f"mean_{key}"] = round(statistics.fmean(values), 6)

    tp = sum(int(r[f"tp_px_{group}"]) for r in subset)
    fp = sum(int(r[f"fp_px_{group}"]) for r in subset)
    fn = sum(int(r[f"fn_px_{group}"]) for r in subset)
    result["pixel_tp"], result["pixel_fp"], result["pixel_fn"] = tp, fp, fn
    denominator = 2 * tp + fp + fn
    result["pixel_dice"] = round(2 * tp / denominator, 6) if denominator else None
    result["pixel_iou"] = (
        round(tp / (tp + fp + fn), 6) if (tp + fp + fn) else None
    )
    result["macro_dice"] = result["mean_dice"]
    result["macro_iou"] = result["mean_iou"]

    if role == "positive":
        detected = [r for r in subset if int(r[f"det_count_{group}"]) > 0]
        result["detection_recall"] = round(len(detected) / len(subset), 6)
        result["missed_frames"] = len(subset) - len(detected)
        result["detected_only_mean_dice"] = (
            round(statistics.fmean(float(r[f"dice_{group}"]) for r in detected), 6)
            if detected else None
        )
    else:
        false_positives = [r for r in subset if int(r[f"pred_nonzero_{group}"]) == 1]
        result["false_positive_rate"] = round(len(false_positives) / len(subset), 6)
        result["false_positive_frames"] = len(false_positives)
        result["total_fp_pixels"] = fp
        result["negative_macro_dice_agreement"] = result["mean_dice"]
    return result


def aggregate_by_video(rows: list[dict]) -> dict:
    videos = sorted({r["video"] for r in rows})
    return {
        video: {
            group: {
                "positives": aggregate(
                    [r for r in rows if r["video"] == video], group, "positive"
                ),
                "negatives": aggregate(
                    [r for r in rows if r["video"] == video], group, "negative"
                ),
            }
            for group in ("A", "B")
        }
        for video in videos
    }


POSITIVE_DELTA_KEYS = (
    "mean_presence", "mean_max_base", "mean_max_joint", "detection_recall",
    "macro_dice", "macro_iou", "pixel_dice", "pixel_iou",
    "detected_only_mean_dice",
)
NEGATIVE_DELTA_KEYS = (
    "mean_presence", "mean_max_base", "mean_max_joint",
    "false_positive_rate", "negative_macro_dice_agreement",
)


def delta_b_minus_a(rows: list[dict]) -> dict:
    def diff(role: str, key: str):
        a = aggregate(rows, "A", role).get(key)
        b = aggregate(rows, "B", role).get(key)
        if a is None or b is None:
            return None
        return round(b - a, 6)

    return {
        "positives": {key: diff("positive", key) for key in POSITIVE_DELTA_KEYS},
        "negatives": {key: diff("negative", key) for key in NEGATIVE_DELTA_KEYS},
        "note": "B (fine-tuned) minus A (original); positive misses count as 0",
    }


def process_sample(sample: dict, args, runners: dict, device: str):
    """Evaluate ONE frame with both groups; returns (row, details, debug)."""
    row = {**sample, "status": "pending", "error": ""}
    array_debug: dict = {}
    image = Image.open(fc.DATASET_ROOT / sample["image_rel"]).convert("RGB")
    gt = load_grasper_gt(fc.DATASET_ROOT / sample["watershed_rel"])
    if gt.dtype != np.uint8 or gt.ndim != 2:
        raise RuntimeError(f"unexpected GT mask format: {gt.dtype} {gt.shape}")
    gt_area = int(gt.sum())
    if gt_area != int(sample["gt_area_pixels"]):
        raise RuntimeError(
            f"GT area mismatch vs manifest: mask={gt_area}, "
            f"manifest={sample['gt_area_pixels']}"
        )
    gt, gt_meta = normalize_mask(
        gt, gt.shape, f"{sample['video']}/{sample['frame_id']}/gt"
    )
    height, width = gt.shape
    array_debug["gt"] = gt_meta
    details = {}
    for group in ("A", "B"):
        processor, model = runners[group]
        raw, seconds = forward_frame(
            processor, model, image, args.prompt, torch.device(device)
        )
        prediction = predict_details(raw, args.threshold, height, width)
        tag = f"{sample['video']}/{sample['frame_id']}/{group}"
        prediction["union"], union_meta = normalize_mask(
            prediction["union"], gt.shape, f"{tag}/union"
        )
        prediction["top1"], top1_meta = normalize_mask(
            prediction["top1"], gt.shape, f"{tag}/top1"
        )
        array_debug[f"{group}_union"] = union_meta
        array_debug[f"{group}_top1"] = top1_meta
        metrics = evaluate_group(prediction, gt)
        for key, value in metrics.items():
            row[f"{key}_{group}"] = value
        row[f"infer_seconds_{group}"] = round(seconds, 4)
        details[group] = prediction
    for key, diff_name in (
        ("presence", "presence_diff"),
        ("max_base", "max_base_diff"),
        ("max_joint", "joint_diff"),
        ("dice", "dice_diff"),
        ("iou", "iou_diff"),
    ):
        row[diff_name] = round(
            float(row[f"{key}_B"]) - float(row[f"{key}_A"]), 6)
    row["status"] = "ok"
    return row, details, array_debug


def select_visualization_rows(
    rows: list[dict], worst: int, best: int, cap: int
) -> dict:
    """Deterministic, disk-friendly visualization selection.

    Categories: missed positives (B or A), false-positive negatives (B or A),
    lowest/highest macro-Dice positives (group B), plus every 100th frame as
    a deterministic representative slice.  Returns key -> categories.
    """
    ok = [r for r in rows if r["status"] == "ok"]
    selection: dict[tuple, set] = {}

    def add(row, category):
        selection.setdefault((row["video"], row["dir_name"], row["frame_id"]),
                             set()).add(category)

    for row in ok:
        if row["role"] == "positive" and (
            int(row["det_count_A"]) == 0 or int(row["det_count_B"]) == 0
        ):
            add(row, "missed_positive")
        if row["role"] == "negative" and (
            int(row["pred_nonzero_A"]) == 1 or int(row["pred_nonzero_B"]) == 1
        ):
            add(row, "false_positive_negative")
        if (row["selection_index"] % 100) == 0:
            add(row, "representative")

    positives = [r for r in ok if r["role"] == "positive"]
    ranked = sorted(positives, key=lambda r: float(r["dice_B"]))
    for row in ranked[:worst]:
        add(row, "lowest_dice_positive")
    for row in (ranked[-best:] if best else []):
        add(row, "highest_dice_positive")

    ordered = sorted(selection.items(),
                     key=lambda item: str(item[0]))
    truncated = len(ordered) > cap
    return {
        "keys": [key for key, _ in ordered[:cap]],
        "categories": {f"{v[0]}/{v[2]}": sorted(cats) for v, cats in ordered[:cap]},
        "selected": min(len(ordered), cap),
        "total_candidates": len(ordered),
        "truncated": truncated,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=fc.OUTPUTS_DIR / "seed300" / "checkpoints" / "checkpoint.pt")
    parser.add_argument("--reference", type=Path,
                        default=fc.PROJECT_ROOT / "checkpoints" / "sam3.pt")
    parser.add_argument("--split", choices=("val", "train", "test"),
                        default="val",
                        help="which frozen video-level manifest to evaluate")
    parser.add_argument("--val-manifest", type=Path, default=None,
                        help="optional custom manifest override (defaults to "
                             "data_manifest/<split>_manifest.csv)")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--all-val", action="store_true",
                        help="evaluate EVERY frame of the validation manifest "
                             "(video18+video43, 880 frames); no sampling")
    parser.add_argument("--prompt", default="grasper")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=300)
    parser.add_argument("--positives-per-video", type=int, default=3)
    parser.add_argument("--negatives-per-video", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="smoke test: evaluate only the first N manifest "
                             "samples (default: all); sampling is unchanged")
    parser.add_argument("--save-every", type=int, default=50,
                        help="periodic metrics.csv flush for long runs")
    parser.add_argument("--viz-worst", type=int, default=5)
    parser.add_argument("--viz-best", type=int, default=5)
    parser.add_argument("--viz-cap", type=int, default=200,
                        help="hard cap on stored comparison images")
    parser.add_argument("--debug-arrays", action="store_true",
                        help="print mask metadata (types/shapes/strides, never "
                             "contents) before each A/B evaluation")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true",
                        help="CPU-only: sampling + checkpoint transfer report; "
                             "no model inference")
    args = parser.parse_args()
    if args.output is None:
        args.output = default_output_for(args.split, args.all_val)
    if args.val_manifest is None:
        args.val_manifest = default_manifest_for_split(args.split)
    split_totals = {"train": 5680, "val": 880, "test": 1520}
    if args.all_val and args.split == "test":
        print("NOTE: --all-val --split test evaluates the OFFICIAL test "
              "split (video12/17/28); report it as the final held-out "
              "result, not for model tuning.")

    args.output.mkdir(parents=True, exist_ok=True)
    if args.all_val:
        samples, shortfalls, val_total = build_all_val_samples(args.val_manifest)
        if val_total != split_totals[args.split]:
            raise SystemExit(
                f"{args.split} manifest has {val_total} frames, expected "
                f"{split_totals[args.split]} - refusing to evaluate an "
                "unexpected split"
            )
        mode_note = f"full {args.split} set (no sampling)"
    else:
        samples, shortfalls, val_total = build_samples(
            args.val_manifest, args.seed,
            args.positives_per_video, args.negatives_per_video,
        )
        mode_note = "deterministic 8-frame subset (seed 300)"
    samples, smoke_limit = limit_samples(samples, args.max_samples)
    fc.write_csv(args.output / "sample_manifest.csv", samples, SAMPLE_FIELDS)
    print(f"Mode: {mode_note}; samples: {len(samples)} of {val_total} "
          f"{args.split} frames")
    if shortfalls:
        print(f"SAMPLING SHORTFALL (reported, not substituted): {shortfalls}")

    if not args.checkpoint.exists():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}")

    device = "cpu" if args.dry_run else args.device
    print(f"Building full segmentation model (B) from {args.reference} ...")
    model_b = build_full_model(args.reference, device)
    print(f"Transferring fine-tuned weights from {args.checkpoint} ...")
    transfer_report = transfer_finetuned_weights(
        model_b, args.reference, args.checkpoint
    )
    fc.write_json(args.output / "checkpoint_transfer_report.json", transfer_report)
    acc = transfer_report["accounting"]
    print(f"Transfer: matched={acc['matched_keys']} "
          f"kept-pretrained={acc['missing_in_fine_tuned_keys']} "
          f"unexpected={acc['unexpected_keys']} "
          f"shape_mismatch={acc['shape_mismatched_keys']} "
          f"strict_ok={transfer_report['strict_load']['ok']} "
          f"non_finite={transfer_report['model_finiteness_after_transfer']['non_finite_tensors']}")
    if not transfer_report["strict_load"]["ok"]:
        raise SystemExit("strict load failed - see transfer report")
    if transfer_report["model_finiteness_after_transfer"]["non_finite_tensors"]:
        raise SystemExit("non-finite parameters after transfer")

    fc.write_json(args.output / "run_config.json", {
        "mode": ("full_" + args.split) if args.all_val else "interim_sampled",
        "prompt": args.prompt,
        "threshold": args.threshold,
        "seed": args.seed,
        "device": device,
        "checkpoint": args.checkpoint.as_posix(),
        "reference": args.reference.as_posix(),
        "val_manifest": args.val_manifest.as_posix(),
        "positives_per_video": args.positives_per_video,
        "negatives_per_video": args.negatives_per_video,
        "max_samples": args.max_samples,
        "save_every": args.save_every,
        "visualization_policy": {
            "worst": args.viz_worst, "best": args.viz_best, "cap": args.viz_cap,
            "categories": ["missed_positive", "false_positive_negative",
                           "lowest_dice_positive", "highest_dice_positive",
                           "representative_every_100th"],
        },
        "training_metadata": transfer_report["training_metadata"],
    })

    if args.dry_run:
        print("DRY-RUN complete: sampling + transfer validated (no inference).")
        return 0

    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3_experiment_utils import gpu_snapshot, is_cuda_oom, reset_gpu_peak

    print("Building original model (A) ...")
    model_a = build_full_model(args.reference, device)
    runners = {
        "A": (Sam3Processor(model_a, device=device,
                            confidence_threshold=args.threshold), model_a),
        "B": (Sam3Processor(model_b, device=device,
                            confidence_threshold=args.threshold), model_b),
    }
    device_obj = torch.device(device)
    reset_gpu_peak(device_obj)
    archive = archive_previous_run(args.output)
    if archive:
        print(f"Archived previous metrics/summary to: {archive}")

    font = load_font()
    rows: list[dict] = []
    started = time.perf_counter()
    for index, sample in enumerate(samples):
        try:
            row, _, array_debug = process_sample(sample, args, runners, device)
            if args.debug_arrays:
                print(f"  [debug-arrays] {sample['video']}/{sample['frame_id']}")
                print("    " + json.dumps(array_debug, indent=4)
                      .replace("\n", "\n    "), flush=True)
        except Exception as error:  # noqa: BLE001 - record and continue
            row = {**sample, "status": "error",
                   "error": f"{type(error).__name__}: {error}\n"
                            + traceback.format_exc()}
            if is_cuda_oom(error):
                row["error"] = "CUDA OOM - " + row["error"]
                rows.append(row)
                fc.write_csv(args.output / "metrics.csv", rows, METRIC_FIELDS)
                raise
        rows.append(row)
        if (index + 1) % 25 == 0 or (index + 1) == len(samples):
            ok_count = sum(1 for r in rows if r["status"] == "ok")
            print(f"  {index + 1}/{len(samples)} frames "
                  f"(ok={ok_count}, error={len(rows) - ok_count}, "
                  f"{time.perf_counter() - started:.0f}s)", flush=True)
        if args.save_every and (index + 1) % args.save_every == 0:
            fc.write_csv(args.output / "metrics.csv", rows, METRIC_FIELDS)

    fc.write_csv(args.output / "metrics.csv", rows, METRIC_FIELDS)
    ok_rows = [r for r in rows if r["status"] == "ok"]

    # ---- deferred, disk-friendly visualization --------------------------
    viz_plan = select_visualization_rows(rows, args.viz_worst, args.viz_best,
                                         args.viz_cap)
    samples_by_key = {(s["video"], s["dir_name"], s["frame_id"]): s
                      for s in samples}
    rendered = 0
    for key in viz_plan["keys"]:
        sample = samples_by_key.get(key)
        if sample is None:
            continue
        try:
            _, details, _ = process_sample(sample, args, runners, device)
            gt = load_grasper_gt(fc.DATASET_ROOT / sample["watershed_rel"])
            render_comparison(
                sample, gt, details["A"], details["B"],
                args.output / "visualizations"
                / f"{sample['video']}_{sample['frame_id']}_compare.png",
                font,
            )
            rendered += 1
        except Exception as error:  # noqa: BLE001
            print(f"  viz failed for {key}: {type(error).__name__}: {error}")
    fc.write_json(args.output / "visualizations" / "selection.json", {
        **{k: v for k, v in viz_plan.items() if k != "keys"},
        "rendered": rendered,
    })

    by_video = aggregate_by_video(rows)
    per_video_rows = []
    for video, groups in by_video.items():
        for group, cells in groups.items():
            for role, cell in cells.items():
                per_video_rows.append({"video": video, "group": group,
                                       "role": role, **cell})
    fc.write_csv(
        args.output / "per_video.csv", per_video_rows,
        ["video", "group", "role", "frames", "detection_recall",
         "false_positive_rate", "macro_dice", "macro_iou", "pixel_dice",
         "pixel_iou", "mean_presence", "mean_max_base", "mean_max_joint",
         "detected_only_mean_dice", "negative_macro_dice_agreement",
         "missed_frames", "false_positive_frames"],
    )

    summary = {
        "mode": ("full_" + args.split) if args.all_val else "interim_sampled",
        "config": {
            "prompt": args.prompt, "threshold": args.threshold,
            "seed": args.seed, "device": device,
            "checkpoint": args.checkpoint.as_posix(),
            "reference": args.reference.as_posix(),
            "split": args.split,
            "manifest": args.val_manifest.as_posix(),
        },
        "sampling": {
            "mode": mode_note,
            "val_frames_total": val_total,
            "samples": len(samples),
            "max_samples_limit": args.max_samples,
            "smoke_limit_applied": smoke_limit,
            "frames_ok": len(ok_rows),
            "frames_error": len(rows) - len(ok_rows),
            "previous_run_archived": archive,
            "shortfalls": shortfalls,
        },
        "ab_consistency": {
            "same_frames_evaluated": True,
            "frames_with_both_groups": len(ok_rows),
            "note": "A and B run inside the same per-frame loop over one "
                    "manifest; both groups see identical inputs",
        },
        "training_checkpoint_metadata": transfer_report["training_metadata"],
        "transfer": {
            "matched_keys": acc["matched_keys"],
            "matched_parameters": acc["matched_parameters"],
            "kept_pretrained_keys": acc["missing_in_fine_tuned_keys"],
            "unexpected_keys": acc["unexpected_keys"],
            "shape_mismatched_keys": acc["shape_mismatched_keys"],
            "strict_load_ok": transfer_report["strict_load"]["ok"],
            "non_finite_tensors": transfer_report[
                "model_finiteness_after_transfer"]["non_finite_tensors"],
        },
        "groups": {
            group: {
                "positives": aggregate(rows, group, "positive"),
                "negatives": aggregate(rows, group, "negative"),
            }
            for group in ("A", "B")
        },
        "by_video": by_video,
        "deltas_b_minus_a": delta_b_minus_a(rows),
        "metric_conventions": {
            "macro_dice_iou": "per-frame mean; positive misses count as 0",
            "pixel_dice_iou": "TP/FP/FN pixels summed over the subset",
            "negative_dice": "empty-vs-empty agreement reported ONLY inside "
                             "the negative cell; never mixed into positives",
        },
        "visualizations": {k: v for k, v in viz_plan.items() if k != "keys"},
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "gpu": gpu_snapshot(device_obj),
    }
    fc.write_json(args.output / "summary.json", summary)
    print(json.dumps(summary["groups"], indent=2))
    print(json.dumps(summary["deltas_b_minus_a"], indent=2))
    print(f"Done ({len(ok_rows)} ok / {len(rows) - len(ok_rows)} error): "
          f"{args.output}")
    if len(rows) - len(ok_rows):
        raise SystemExit(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


