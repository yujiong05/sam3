"""Post-training evaluation of a fine-tuned checkpoint on the test split.

Pipeline (official SAM 3 inference path, unchanged):
    sam3.pt -> full segmentation model -> overlay fine-tuned BBox-adapted
    parameters (name+shape exact, segmentation head stays pretrained) ->
    Sam3Processor -> set_image -> text encode -> ONE forward_grounding ->
    official joint score = sigmoid(pred_logits) * sigmoid(presence) > 0.5.

This script is part of the PREPARATION deliverable; it only runs after the
user has confirmed the BBox strategy and AutoDL training has produced a
checkpoint.  ``--dry-run`` validates the checkpoint transfer on CPU without
any inference.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import fewshot_common as fc  # noqa: E402
from eval_cholecseg8k import (  # noqa: E402
    decode_candidate_mask,
    dice_iou,
    forward_frame,
)
from inspect_checkpoint import (  # noqa: E402
    detector_state_from_sam3,
    load_state_dict_mmap,
    merge_transfer,
)

CSV_FIELDS = [
    "video", "dir_name", "frame_id", "gt_positive", "gt_area_pixels",
    "presence_score", "max_base_score", "max_joint_score",
    "detection_count", "pred_nonzero", "pred_area_pixels", "dice", "iou",
    "inference_seconds", "status", "error",
]


def build_finetuned_model(reference: Path, fine_tuned: Path, device: str):
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(
        checkpoint_path=str(reference),
        load_from_HF=False,
        device=device,
        eval_mode=True,
        enable_segmentation=True,
    )
    detector = detector_state_from_sam3(load_state_dict_mmap(reference))
    model_keys = set(model.state_dict())
    base = {k: v for k, v in detector.items() if k in model_keys}
    ft = load_state_dict_mmap(fine_tuned)
    merged = merge_transfer(base, ft)
    result = model.load_state_dict(merged, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    return model


def official_prediction(raw, threshold: float, height: int, width: int):
    logits = raw["pred_logits"].detach().float()
    presence = torch.sigmoid(
        raw["presence_logit_dec"].detach().float().reshape(-1)[0]
    ).item()
    base = torch.sigmoid(logits)  # (1, Q, 1)
    joint = base * presence
    keep = (joint[0, :, 0] > threshold).nonzero(as_tuple=True)[0].tolist()
    masks = [decode_candidate_mask(raw["pred_masks"], i, height, width) for i in keep]
    if masks:
        union = np.any(np.stack(masks, 0), 0).astype(np.uint8)
    else:
        union = np.zeros((height, width), dtype=np.uint8)
    return {
        "presence": presence,
        "max_base": float(base.max()),
        "max_joint": float(joint.max()),
        "count": len(keep),
        "union": union,
    }


def load_manifest(path: Path, limit: int | None) -> list[dict]:
    rows = fc.read_csv_rows(path)
    if limit is not None:
        rows = rows[:limit]
    return rows


def completed_keys(csv_path: Path) -> set[tuple[str, str]]:
    if not csv_path.exists():
        return set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return {
            (r["video"], r["frame_id"])
            for r in csv.DictReader(f)
            if r.get("status") == "ok"
        }


def append_rows_atomic(csv_path: Path, rows: list[dict]) -> None:
    existing = []
    if csv_path.exists():
        existing = fc.read_csv_rows(csv_path)
    by_key = {(r["video"], r["frame_id"]): r for r in existing}
    for row in rows:
        by_key[(row["video"], row["frame_id"])] = row
    ordered = sorted(by_key.values(), key=lambda r: (r["video"], r["frame_id"]))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(ordered)
    tmp = csv_path.with_suffix(".csv.tmp")
    tmp.write_text(buffer.getvalue(), encoding="utf-8", newline="")
    os.replace(tmp, csv_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True,
                        help="fine-tuned checkpoint (Trainer 'model' dict or raw state dict)")
    parser.add_argument("--reference", type=Path,
                        default=fc.PROJECT_ROOT / "checkpoints" / "sam3.pt")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--prompt", default="grasper")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--dry-run", action="store_true",
                        help="CPU checkpoint-transfer validation only")
    args = parser.parse_args()

    fine_tuned = Path(args.checkpoint)
    if not fine_tuned.exists():
        parser.error(f"checkpoint not found: {fine_tuned}")

    if args.dry_run:
        model = build_finetuned_model(args.reference, fine_tuned, "cpu")
        print(f"dry-run OK: strict transfer into {type(model).__name__} succeeded")
        return 0

    if not torch.cuda.is_available():
        parser.error("CUDA required for evaluation (use --dry-run for CPU checks)")
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3_experiment_utils import gpu_snapshot, is_cuda_oom, reset_gpu_peak

    output = args.output or (fc.OUTPUTS_DIR / "seed300" / f"evaluation_{args.split}")
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.csv"
    rows_manifest = load_manifest(fc.MANIFEST_DIR / f"{args.split}_manifest.csv", args.limit)
    done = completed_keys(metrics_path) if args.resume else set()

    device = "cuda"
    model = build_finetuned_model(args.reference, fine_tuned, device)
    processor = Sam3Processor(model, device=device, confidence_threshold=args.threshold)
    reset_gpu_peak()

    rows: list[dict] = []
    started_all = time.perf_counter()
    for index, item in enumerate(rows_manifest):
        key = (item["video"], item["frame_id"])
        if key in done:
            continue
        row = {
            "video": item["video"], "dir_name": item["dir_name"],
            "frame_id": item["frame_id"], "gt_positive": int(item["gt_positive"]),
            "gt_area_pixels": int(item["gt_area"]),
            "inference_seconds": "", "status": "ok", "error": "",
        }
        try:
            image = Image.open(fc.DATASET_ROOT / item["image_rel"]).convert("RGB")
            gt, _ = fc.read_grasper_mask_cv2(fc.DATASET_ROOT / item["watershed_rel"])
            if gt is None:
                raise RuntimeError("watershed GT could not be decoded")
            height, width = gt.shape
            raw, seconds = forward_frame(
                processor, model, image, args.prompt, torch.device(device)
            )
            prediction = official_prediction(raw, args.threshold, height, width)
            dice, iou = dice_iou(prediction["union"], gt)
            row.update({
                "presence_score": round(prediction["presence"], 6),
                "max_base_score": round(prediction["max_base"], 6),
                "max_joint_score": round(prediction["max_joint"], 6),
                "detection_count": prediction["count"],
                "pred_nonzero": int(prediction["union"].sum() > 0),
                "pred_area_pixels": int(prediction["union"].sum()),
                "dice": round(dice, 6), "iou": round(iou, 6),
                "inference_seconds": round(seconds, 4),
            })
        except Exception as error:  # noqa: BLE001 - keep the failure record
            row["status"] = "error"
            row["error"] = f"{type(error).__name__}: {error}"
            if is_cuda_oom(error):
                row["error"] = "CUDA OOM - " + row["error"]
        rows.append(row)
        if (index + 1) % args.save_every == 0:
            append_rows_atomic(metrics_path, rows)
            print(f"  {index + 1}/{len(rows_manifest)} frames saved", flush=True)
    append_rows_atomic(metrics_path, rows)

    final_rows = fc.read_csv_rows(metrics_path)
    ok = [r for r in final_rows if r["status"] == "ok"]
    positives = [r for r in ok if int(r["gt_positive"]) == 1]
    negatives = [r for r in ok if int(r["gt_positive"]) == 0]
    summary = {
        "split": args.split,
        "prompt": args.prompt,
        "threshold": args.threshold,
        "checkpoint": str(fine_tuned),
        "frames_manifest": len(rows_manifest),
        "frames_completed_ok": len(ok),
        "frames_failed": len(final_rows) - len(ok),
        "positive_dice_mean": statistics.fmean(float(r["dice"]) for r in positives)
        if positives else None,
        "positive_iou_mean": statistics.fmean(float(r["iou"]) for r in positives)
        if positives else None,
        "positive_empty_detection_rate":
            sum(1 for r in positives if int(r["detection_count"]) == 0) / len(positives)
        if positives else None,
        "negative_false_positive_rate":
            sum(1 for r in negatives if int(r["pred_nonzero"]) == 1) / len(negatives)
        if negatives else None,
        "elapsed_seconds": round(time.perf_counter() - started_all, 1),
        "gpu": gpu_snapshot(),
    }
    fc.write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
