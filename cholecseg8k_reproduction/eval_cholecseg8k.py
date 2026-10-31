"""Unified zero-shot SAM 3 Grasper evaluation on CholecSeg8k.

One ``forward_grounding`` per frame feeds three parallel post-processing groups:

    A (official SAM 3): keep sigmoid(pred_logits) * sigmoid(presence_logit_dec)
                        > threshold, union kept masks.
    B (ablation):       keep sigmoid(pred_logits) > threshold, union kept masks.
    C (ablation):       keep ONLY the single highest-base-score candidate above
                        the threshold; empty mask if none.

B and C are post-processing ablations and do NOT represent official SAM 3
performance. Ground truth is used only for post-hoc metrics and visualization,
never for candidate selection, thresholds, or inference.

Dataset encoding (verified; see README):
    - Masks use near-grayscale RGB IDs; Grasper is RGB (31, 31, 31).
    - ``frame_*_endo_mask.png`` is hand-drawn and leaves interior holes.
    - ``frame_*_endo_watershed_mask.png`` is the filled mask whose (31,31,31)
      region equals the colour-mask Grasper region (IoU = 1.0) and is the GT
      used by public loaders (torch_em, EndoViT). GT is read from it.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import time
import traceback
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


REPRO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = REPRO_DIR.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DEFAULT_DATASET = PROJECT_ROOT / "archive"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "sam3.pt"
DEFAULT_OUTPUT = REPRO_DIR / "outputs" / "full_evaluation"

if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sam3_experiment_utils import (  # noqa: E402
    gpu_snapshot,
    is_cuda_oom,
    load_local_sam3,
    report_cuda_oom,
    require_cuda,
    reset_gpu_peak,
    synchronize,
)
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402


# Grasper encoding in the watershed/annotation masks (verified against the
# official label map and local colour-mask cross-references; see README).
GRASPER_RGB = (31, 31, 31)
GRASPER_COLOR_RGB = (170, 255, 0)

GROUPS = ("A_official", "B_presence_masked", "C_top1_base")
GROUP_SUFFIXES = {"A_official": "A", "B_presence_masked": "B", "C_top1_base": "C"}

CSV_FIELDS = [
    "video",
    "dir_name",
    "frame_id",
    "gt_positive",
    "gt_area_pixels",
    "presence_score",
    "max_base_score",
    "max_joint_score",
    "det_A",
    "pred_nonzero_A",
    "dice_A",
    "iou_A",
    "det_B",
    "pred_nonzero_B",
    "dice_B",
    "iou_B",
    "det_C",
    "pred_nonzero_C",
    "dice_C",
    "iou_C",
    "inference_seconds",
    "gt_seconds",
    "status",
    "error",
]

BY_VIDEO_FIELDS = [
    "video",
    "frames",
    "positives",
    "negatives",
    "mean_dice_A_official",
    "mean_iou_A_official",
    "pos_empty_rate_A_official",
    "neg_fp_rate_A_official",
    "mean_dice_B_presence_masked",
    "mean_iou_B_presence_masked",
    "pos_empty_rate_B_presence_masked",
    "neg_fp_rate_B_presence_masked",
    "mean_dice_C_top1_base",
    "mean_iou_C_top1_base",
    "pos_empty_rate_C_top1_base",
    "neg_fp_rate_C_top1_base",
    "mean_det_A",
    "mean_det_B",
    "mean_presence",
    "mean_max_base",
    "mean_max_joint",
]


@dataclass(frozen=True)
class FrameGroup:
    video: str
    dir_name: str
    frame_id: str
    image_path: Path
    raw_mask_path: Path
    color_mask_path: Path
    watershed_mask_path: Path


# ---------------------------------------------------------------------------
# Dataset discovery and Grasper ground truth
# ---------------------------------------------------------------------------


def discover_frame_groups(dataset_root: Path) -> list[FrameGroup]:
    """Discover image/annotation groups in the actual CholecSeg8k layout."""
    dataset_root = Path(dataset_root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    groups: list[FrameGroup] = []
    for image_path in sorted(dataset_root.rglob("frame_*_endo.png")):
        relative = image_path.relative_to(dataset_root)
        if len(relative.parts) < 3:
            continue
        stem = image_path.name[: -len("_endo.png")]
        raw_mask_path = image_path.with_name(f"{stem}_endo_mask.png")
        color_mask_path = image_path.with_name(f"{stem}_endo_color_mask.png")
        watershed_mask_path = image_path.with_name(f"{stem}_endo_watershed_mask.png")
        if not (
            raw_mask_path.is_file()
            and color_mask_path.is_file()
            and watershed_mask_path.is_file()
        ):
            continue
        groups.append(
            FrameGroup(
                video=relative.parts[0],
                dir_name=relative.parts[-2],
                frame_id=stem,
                image_path=image_path,
                raw_mask_path=raw_mask_path,
                color_mask_path=color_mask_path,
                watershed_mask_path=watershed_mask_path,
            )
        )
    return groups


def extract_grasper_gt(raw_mask_rgb: np.ndarray) -> np.ndarray:
    """Return a binary uint8 mask selecting exactly the Grasper pixels."""
    target = np.array(GRASPER_RGB, dtype=np.uint8)
    return np.all(raw_mask_rgb == target, axis=-1).astype(np.uint8)


@lru_cache(maxsize=16384)
def _load_grasper_gt_cached(gt_mask_path: str) -> tuple[bytes, int, int]:
    """Cache Grasper masks as packed bits so repeated scans stay fast."""
    with Image.open(gt_mask_path) as image:
        rgb = np.array(image.convert("RGB"))
        shape = rgb.shape[:2]
    gt = extract_grasper_gt(rgb)
    return np.packbits(gt, axis=None).tobytes(), shape[0], shape[1]


def load_grasper_gt(gt_mask_path: Path) -> np.ndarray:
    """Load the watershed mask and return the binary Grasper ground truth."""
    payload, height, width = _load_grasper_gt_cached(str(gt_mask_path))
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8), count=height * width)
    return bits.reshape((height, width)).astype(np.uint8)


def frame_is_grasper_positive(group: FrameGroup) -> bool:
    return bool(load_grasper_gt(group.watershed_mask_path).any())


def split_positive_negative(
    groups: list[FrameGroup],
) -> tuple[list[FrameGroup], list[FrameGroup]]:
    positives = [g for g in groups if frame_is_grasper_positive(g)]
    negatives = [g for g in groups if not frame_is_grasper_positive(g)]
    return positives, negatives


def select_pilot_groups(
    groups: list[FrameGroup],
    positives: int = 8,
    negatives: int = 2,
    seed: int = 0,
) -> list[FrameGroup]:
    """Deterministically pick Grasper-positive/negative frames from distinct videos."""
    positive_groups, negative_groups = split_positive_negative(groups)
    rng = random.Random(seed)

    def pick_distinct(candidates: list[FrameGroup], count: int) -> list[FrameGroup]:
        by_video: dict[str, list[FrameGroup]] = {}
        for group in candidates:
            by_video.setdefault(group.video, []).append(group)
        videos = sorted(by_video)
        rng.shuffle(videos)
        chosen: list[FrameGroup] = []
        for video in videos:
            if len(chosen) >= count:
                break
            video_groups = sorted(by_video[video], key=lambda g: str(g.image_path))
            chosen.append(video_groups[len(video_groups) // 2])
        if len(chosen) < count:
            for video in videos:
                if len(chosen) >= count:
                    break
                extra = [g for g in by_video[video] if g not in chosen]
                if extra:
                    chosen.append(extra[len(extra) // 2])
        return chosen[:count]

    selected_positives = pick_distinct(positive_groups, positives)
    used_videos = {g.video for g in selected_positives}
    remaining_negatives = [g for g in negative_groups if g.video not in used_videos]
    if len(remaining_negatives) < negatives:
        remaining_negatives = negative_groups
    selected_negatives = pick_distinct(remaining_negatives, negatives)
    return selected_positives + selected_negatives


# ---------------------------------------------------------------------------
# Metrics and mask utilities
# ---------------------------------------------------------------------------


def dice_iou(prediction: np.ndarray, ground_truth: np.ndarray) -> tuple[float, float]:
    """Dice/IoU with explicit empty-case semantics.

    - GT positive + empty prediction -> (0.0, 0.0)  (missed detection)
    - GT negative + empty prediction -> (1.0, 1.0)  (perfect agreement;
      never averaged into the positive metrics)
    - GT negative + non-empty prediction -> (0.0, 0.0) (false positive)
    """
    pred = prediction.astype(bool)
    gt = ground_truth.astype(bool)
    intersection = int(np.logical_and(pred, gt).sum())
    pred_area = int(pred.sum())
    gt_area = int(gt.sum())
    if pred_area == 0 and gt_area == 0:
        return 1.0, 1.0
    dice = 2.0 * intersection / (pred_area + gt_area)
    iou = intersection / (pred_area + gt_area - intersection)
    return float(dice), float(iou)


def union_instance_masks(instance_masks: np.ndarray) -> np.ndarray:
    """Union an (N, H, W) instance-mask stack into one binary mask."""
    if instance_masks.size == 0:
        return np.zeros(tuple(instance_masks.shape[1:]), dtype=np.uint8)
    return np.any(instance_masks.astype(bool), axis=0).astype(np.uint8)


def align_mask_to_size(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize a mask with nearest-neighbour interpolation if shapes differ."""
    if mask.shape == (height, width):
        return mask.astype(np.uint8)
    pil_mask = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    resized = pil_mask.resize((width, height), Image.Resampling.NEAREST)
    return (np.array(resized) >= 127).astype(np.uint8)


def decode_candidate_mask(
    pred_masks: torch.Tensor, index: int, height: int, width: int
) -> np.ndarray:
    """Decode one raw query mask with the official processor's math."""
    masks = pred_masks.detach().float()
    if masks.ndim == 4:  # (batch=1, queries, h, w)
        logit = masks[0, index][None, None, :, :]
    else:  # (queries, h, w)
        logit = masks[index][None, None, :, :]
    upsampled = F.interpolate(
        logit, (height, width), mode="bilinear", align_corners=False
    ).sigmoid()
    return (upsampled[0, 0] > 0.5).to(torch.uint8).cpu().numpy()


def _group_result(
    masks: list[np.ndarray], gt_mask: np.ndarray, height: int, width: int
) -> dict[str, Any]:
    if masks:
        union = np.any(np.stack(masks, axis=0), axis=0).astype(np.uint8)
    else:
        union = np.zeros((height, width), dtype=np.uint8)
    dice, iou = dice_iou(union, gt_mask)
    return {
        "detection_count": len(masks),
        "pred_nonzero": int(union.sum()) > 0,
        "union_mask_area_pixels": int(union.sum()),
        "dice": round(dice, 6),
        "iou": round(iou, 6),
    }


def evaluate_abc_groups(
    raw_output: dict[str, torch.Tensor],
    threshold: float,
    height: int,
    width: int,
    gt_mask: np.ndarray,
) -> dict[str, Any]:
    """Evaluate the three post-processing groups from one shared forward result."""
    base_tensor = torch.sigmoid(raw_output["pred_logits"].float()).squeeze().flatten()
    presence = float(
        torch.sigmoid(raw_output["presence_logit_dec"].float()).reshape(()).item()
    )
    base = base_tensor.cpu().numpy()
    joint = base * presence
    keep_a = np.flatnonzero(joint > threshold)
    keep_b = np.flatnonzero(base > threshold)

    result_a = _group_result(
        [decode_candidate_mask(raw_output["pred_masks"], int(i), height, width) for i in keep_a],
        gt_mask,
        height,
        width,
    )
    result_b = _group_result(
        [decode_candidate_mask(raw_output["pred_masks"], int(i), height, width) for i in keep_b],
        gt_mask,
        height,
        width,
    )
    if keep_b.size:
        top_index = int(keep_b[int(np.argmax(base[keep_b]))])
        result_c = _group_result(
            [decode_candidate_mask(raw_output["pred_masks"], top_index, height, width)],
            gt_mask,
            height,
            width,
        )
        result_c["top_query_index"] = top_index
        result_c["top_base_score"] = round(float(base[top_index]), 9)
    else:
        result_c = _group_result([], gt_mask, height, width)
        result_c["top_query_index"] = None
        result_c["top_base_score"] = None

    return {
        "presence_score": round(presence, 9),
        "max_base_score": round(float(base.max()), 9) if base.size else None,
        "max_joint_score": round(float(joint.max()), 9) if joint.size else None,
        "kept_query_indices_A": [int(i) for i in keep_a],
        "kept_query_indices_B": [int(i) for i in keep_b],
        "A_official": result_a,
        "B_presence_masked": result_b,
        "C_top1_base": result_c,
    }


# ---------------------------------------------------------------------------
# Inference and visualization
# ---------------------------------------------------------------------------


def apply_text_prompt_without_grounding(
    processor: Sam3Processor, state: dict[str, Any], prompt: str
) -> dict[str, Any]:
    """Apply the official text-encoding steps without the grounding forward.

    This reproduces ``Sam3Processor.set_text_prompt`` verbatim up to (but not
    including) its trailing ``_forward_grounding`` call — see
    ``sam3/model/sam3_image_processor.py``:

        text_outputs = self.model.backbone.forward_text([prompt], device=...)
        state["backbone_out"].update(text_outputs)
        if "geometric_prompt" not in state:
            state["geometric_prompt"] = self.model._get_dummy_prompt()
        return self._forward_grounding(state)   # <- skipped here on purpose

    The official input preprocessing (``set_image``), text encoding
    (``forward_text``), and grounding arguments are unchanged; the redundant
    second grounding execution is simply removed so each frame runs
    ``forward_grounding`` exactly once.
    """
    if "backbone_out" not in state:
        raise ValueError("You must call set_image before setting a text prompt")
    text_outputs = processor.model.backbone.forward_text(
        [prompt], device=processor.device
    )
    state["backbone_out"].update(text_outputs)
    if "geometric_prompt" not in state:
        state["geometric_prompt"] = processor.model._get_dummy_prompt()
    return state


def forward_frame(
    processor: Sam3Processor,
    model: torch.nn.Module,
    image: Image.Image,
    prompt: str,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], float]:
    """One shared forward per frame: official preprocessing + text encoding + ONE grounding call."""
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        state = processor.set_image(image)
        state = apply_text_prompt_without_grounding(processor, state, prompt)
        raw = model.forward_grounding(
            backbone_out=state["backbone_out"],
            find_input=processor.find_stage,
            geometric_prompt=state["geometric_prompt"],
            find_target=None,
        )
    synchronize(device)
    return raw, time.perf_counter() - started


def rebuild_group_unions(
    raw: dict[str, torch.Tensor],
    threshold: float,
    height: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recompute A/B/C prediction masks from a raw forward (for visualization)."""
    base_tensor = torch.sigmoid(raw["pred_logits"].float()).squeeze().flatten()
    presence = float(torch.sigmoid(raw["presence_logit_dec"].float()).reshape(()).item())
    base = base_tensor.cpu().numpy()
    keep_a = np.flatnonzero(base * presence > threshold)
    keep_b = np.flatnonzero(base > threshold)

    def union(indices: list[int]) -> np.ndarray:
        if not indices:
            return np.zeros((height, width), dtype=np.uint8)
        masks = [decode_candidate_mask(raw["pred_masks"], int(i), height, width) for i in indices]
        return np.any(np.stack(masks, axis=0), axis=0).astype(np.uint8)

    union_a = union([int(i) for i in keep_a])
    union_b = union([int(i) for i in keep_b])
    if keep_b.size:
        top = int(keep_b[int(np.argmax(base[keep_b]))])
        union_c = union([top])
    else:
        union_c = np.zeros((height, width), dtype=np.uint8)
    return union_a, union_b, union_c


def save_abc_visualization(
    image_path: Path,
    gt_mask: np.ndarray,
    union_a: np.ndarray,
    union_b: np.ndarray,
    union_c: np.ndarray,
    metrics: dict[str, Any],
    output_path: Path,
) -> None:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    gt_color = np.array(GRASPER_COLOR_RGB, dtype=np.uint8)
    pred_color = np.array((255, 64, 61), dtype=np.uint8)
    panels = [image]
    for mask, color in (
        (gt_mask, gt_color),
        (union_a, pred_color),
        (union_b, pred_color),
        (union_c, pred_color),
    ):
        overlay = image.copy()
        arr = np.array(overlay)
        selected = mask.astype(bool)
        arr[selected] = (arr[selected] * 0.55 + color * 0.45).astype(np.uint8)
        overlay.paste(Image.fromarray(arr))
        panels.append(overlay)

    labels = [
        "Original",
        "Ground truth Grasper (green)",
        f"A official: det={metrics['det_A']} Dice={metrics['dice_A']:.4f}",
        f"B presence-masked (ablation): det={metrics['det_B']} Dice={metrics['dice_B']:.4f}",
        f"C top-1 base (ablation): Dice={metrics['dice_C']:.4f}",
    ]
    canvas = Image.new("RGB", (width, height * 5 + 100), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for panel_index, panel in enumerate(panels):
        y = panel_index * (height + 20)
        canvas.paste(panel, (0, y))
        draw.text((8, y + height + 2), labels[panel_index], fill=(255, 255, 255))
    canvas.save(output_path)


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------


def mean_or_none(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 6) if values else None


def summarize_group(rows: list[dict[str, Any]], group: str) -> dict[str, Any]:
    suffix = GROUP_SUFFIXES[group]
    det_key = f"det_{suffix}"
    nonzero_key = f"pred_nonzero_{suffix}"
    dice_key = f"dice_{suffix}"
    iou_key = f"iou_{suffix}"
    positives = [r for r in rows if r["gt_positive"]]
    negatives = [r for r in rows if not r["gt_positive"]]
    return {
        "positive": {
            "count": len(positives),
            "mean_dice": mean_or_none([r[dice_key] for r in positives if r[dice_key] is not None]),
            "mean_iou": mean_or_none([r[iou_key] for r in positives if r[iou_key] is not None]),
            "predicted_nonempty": sum(1 for r in positives if r[nonzero_key]),
            "empty_prediction_rate": round(
                sum(1 for r in positives if not r[nonzero_key]) / len(positives), 6
            )
            if positives
            else None,
        },
        "negative": {
            "count": len(negatives),
            "false_positives": sum(1 for r in negatives if r[nonzero_key]),
            "false_positive_rate": round(
                sum(1 for r in negatives if r[nonzero_key]) / len(negatives), 6
            )
            if negatives
            else None,
        },
        "mean_detection_count": mean_or_none(
            [float(r[det_key]) for r in rows if r.get(det_key) is not None]
        ),
    }


def summarize_by_video(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    videos = sorted({r["video"] for r in rows})
    output_rows: list[dict[str, Any]] = []
    for video in videos:
        video_rows = [r for r in rows if r["video"] == video]
        positives = [r for r in video_rows if r["gt_positive"]]
        negatives = [r for r in video_rows if not r["gt_positive"]]
        row: dict[str, Any] = {
            "video": video,
            "frames": len(video_rows),
            "positives": len(positives),
            "negatives": len(negatives),
        }
        for group in GROUPS:
            suffix = GROUP_SUFFIXES[group]
            nonzero_key = f"pred_nonzero_{suffix}"
            dice_key = f"dice_{suffix}"
            iou_key = f"iou_{suffix}"
            row[f"mean_dice_{group}"] = mean_or_none(
                [r[dice_key] for r in positives if r.get(dice_key) is not None]
            )
            row[f"mean_iou_{group}"] = mean_or_none(
                [r[iou_key] for r in positives if r.get(iou_key) is not None]
            )
            row[f"pos_empty_rate_{group}"] = (
                round(sum(1 for r in positives if not r[nonzero_key]) / len(positives), 6)
                if positives
                else None
            )
            row[f"neg_fp_rate_{group}"] = (
                round(sum(1 for r in negatives if r[nonzero_key]) / len(negatives), 6)
                if negatives
                else None
            )
        row["mean_det_A"] = mean_or_none([float(r["det_A"]) for r in video_rows if r.get("det_A") is not None])
        row["mean_det_B"] = mean_or_none([float(r["det_B"]) for r in video_rows if r.get("det_B") is not None])
        row["mean_presence"] = mean_or_none(
            [r["presence_score"] for r in video_rows if r.get("presence_score") is not None]
        )
        row["mean_max_base"] = mean_or_none(
            [r["max_base_score"] for r in video_rows if r.get("max_base_score") is not None]
        )
        row["mean_max_joint"] = mean_or_none(
            [r["max_joint_score"] for r in video_rows if r.get("max_joint_score") is not None]
        )
        output_rows.append(row)
    return output_rows


def select_representative_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    categories: dict[str, list[dict[str, Any]]] = {
        "A_missed_B_correct": [],
        "B_large_false_area": [],
        "C_accurate_union_diluted": [],
        "negative_A_correct_B_false": [],
    }
    for row in rows:
        if row.get("status") != "ok":
            continue
        if (
            row["gt_positive"]
            and not row["pred_nonzero_A"]
            and row.get("dice_B") is not None
            and row["dice_B"] >= 0.8
            and len(categories["A_missed_B_correct"]) < 2
        ):
            categories["A_missed_B_correct"].append(row)
        if (
            row["gt_positive"]
            and row.get("dice_B") is not None
            and row["dice_B"] < 0.3
            and row["pred_nonzero_B"]
            and len(categories["B_large_false_area"]) < 2
        ):
            categories["B_large_false_area"].append(row)
        if (
            row["gt_positive"]
            and row.get("dice_C") is not None
            and row["dice_C"] >= 0.85
            and row.get("dice_B") is not None
            and row["dice_C"] - row["dice_B"] >= 0.3
            and len(categories["C_accurate_union_diluted"]) < 2
        ):
            categories["C_accurate_union_diluted"].append(row)
        if (
            not row["gt_positive"]
            and not row["pred_nonzero_A"]
            and row["pred_nonzero_B"]
            and len(categories["negative_A_correct_B_false"]) < 2
        ):
            categories["negative_A_correct_B_false"].append(row)
    return categories


# ---------------------------------------------------------------------------
# CSV / resume helpers
# ---------------------------------------------------------------------------


def read_frames_from_csv(csv_path: Path) -> list[tuple[str, str]]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"video", "frame_id"}.issubset(rows[0]):
        raise ValueError(f"{csv_path} must contain video and frame_id columns")
    return [(row["video"], row["frame_id"]) for row in rows]


def read_completed_frames(csv_path: Path) -> set[tuple[str, str]]:
    if not csv_path.is_file():
        return set()
    completed: set[tuple[str, str]] = set()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") == "ok":
                completed.add((row["video"], row["frame_id"]))
    return completed


NUMERIC_INT_FIELDS = {"gt_area_pixels"} | {f"det_{s}" for s in GROUP_SUFFIXES.values()}
NUMERIC_FLOAT_FIELDS = (
    {f"dice_{s}" for s in GROUP_SUFFIXES.values()}
    | {f"iou_{s}" for s in GROUP_SUFFIXES.values()}
    | {"inference_seconds", "gt_seconds", "presence_score", "max_base_score", "max_joint_score"}
)
BOOL_FIELDS = {f"pred_nonzero_{s}" for s in GROUP_SUFFIXES.values()}


def restore_row_types(row: dict[str, str]) -> dict[str, Any]:
    restored: dict[str, Any] = dict(row)
    restored["gt_positive"] = row["gt_positive"] == "True"
    for field in NUMERIC_INT_FIELDS:
        restored[field] = int(row[field]) if row.get(field) not in (None, "") else None
    for field in NUMERIC_FLOAT_FIELDS:
        restored[field] = float(row[field]) if row.get(field) not in (None, "") else None
    for field in BOOL_FIELDS:
        restored[field] = row[field] == "True"
    return restored


def write_metrics_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    """Atomically rewrite metrics.csv (write to a temp file, then os.replace)."""
    tmp_path = csv_path.with_name(csv_path.name + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, csv_path)


def merge_resume_rows(
    existing_rows: list[dict[str, Any]], selected_keys: set[tuple[str, str]]
) -> list[dict[str, Any]]:
    """Deduplicate resume state so each selected frame appears at most once.

    Successful rows are kept (their frames will not be reprocessed); failed or
    duplicate rows for selected frames are dropped so those frames are cleanly
    re-evaluated instead of leaving stale failure records behind.
    """
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for row in existing_rows:
        key = (row["video"], row["frame_id"])
        if key not in selected_keys:
            continue
        if row.get("status") == "ok":
            merged.setdefault(key, row)
    return list(merged.values())


def _score_stats(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    values = [r[key] for r in rows if r.get(key) is not None]
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None}
    return {
        "count": len(values),
        "min": round(min(values), 9),
        "max": round(max(values), 9),
        "mean": round(statistics.fmean(values), 9),
    }


# ---------------------------------------------------------------------------
# CLI and main
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified zero-shot SAM 3 Grasper evaluation (A official / B presence-masked / C top-1 base)."
    )
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--text-prompt", default="grasper")
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument(
        "--frames-from-csv",
        default=None,
        help="Evaluate exactly the frames listed in an existing metrics CSV (pilot verification).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N frames in deterministic order.")
    parser.add_argument("--resume", action="store_true", help="Skip frames already recorded as ok in metrics.csv.")
    parser.add_argument("--checkpoint-interval", type=int, default=50)
    parser.add_argument("--scan-only", action="store_true", help="Read-only dataset/GT checks, no CUDA inference.")
    parser.add_argument("--no-visualizations", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    vis_dir = output_dir / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.csv"

    print("[1/5] Discovering CholecSeg8k frames ...")
    groups = discover_frame_groups(Path(args.dataset_root))
    if not groups:
        raise RuntimeError(f"No frame groups found under {args.dataset_root}")
    by_key = {(g.video, g.frame_id): g for g in groups}

    if args.frames_from_csv:
        keys = read_frames_from_csv(Path(args.frames_from_csv))
        selected = [by_key[key] for key in keys]
        selection_mode = f"frames-from-csv:{Path(args.frames_from_csv).name}"
    else:
        selected = sorted(groups, key=lambda g: (g.video, g.dir_name, g.frame_id))
        if args.limit is not None:
            selected = selected[: args.limit]
        selection_mode = "all-sorted" + (f"-limit{args.limit}" if args.limit else "")

    rows: list[dict[str, Any]] = []
    completed: set[tuple[str, str]] = set()
    if args.resume and metrics_path.is_file():
        with metrics_path.open(newline="", encoding="utf-8") as handle:
            rows = [restore_row_types(dict(row)) for row in csv.DictReader(handle)]
        selected_keys = {(g.video, g.frame_id) for g in selected}
        rows = merge_resume_rows(rows, selected_keys)
        completed = {(r["video"], r["frame_id"]) for r in rows}
    pending = [g for g in selected if (g.video, g.frame_id) not in completed]

    positives_count = sum(1 for g in selected if frame_is_grasper_positive(g))
    dataset_stats = {
        "videos": len({g.video for g in selected}),
        "frame_groups_selected": len(selected),
        "grasper_positive_frames": positives_count,
        "grasper_negative_frames": len(selected) - positives_count,
    }
    (output_dir / "dataset_scan.json").write_text(
        json.dumps(dataset_stats, indent=2), encoding="utf-8"
    )
    print(
        f"    videos={dataset_stats['videos']} selected={len(selected)} "
        f"grasper+={positives_count} grasper-={len(selected) - positives_count} | "
        f"already_ok={len(completed)} pending={len(pending)}"
    )
    if args.scan_only:
        print("Scan-only mode requested; stopping before CUDA inference.")
        return 0

    print("[2/5] Loading SAM 3 once ...")
    device = require_cuda()
    reset_gpu_peak(device)
    model, model_load_seconds = load_local_sam3(Path(args.checkpoint), device)
    processor = Sam3Processor(
        model, device=str(device), confidence_threshold=args.confidence_threshold
    )

    print("[3/5] Running A/B/C evaluation ...")
    wall_started = time.perf_counter()
    aborted_reason: str | None = None
    processed_this_run = 0
    for index, group in enumerate(pending, start=1):
        gt_started = time.perf_counter()
        gt_mask = load_grasper_gt(group.watershed_mask_path)
        gt_seconds = time.perf_counter() - gt_started
        gt_positive = bool(gt_mask.any())
        row: dict[str, Any] = {
            "video": group.video,
            "dir_name": group.dir_name,
            "frame_id": group.frame_id,
            "gt_positive": gt_positive,
            "gt_area_pixels": int(gt_mask.sum()),
            "presence_score": None,
            "max_base_score": None,
            "max_joint_score": None,
            "inference_seconds": None,
            "gt_seconds": round(gt_seconds, 4),
            "status": "ok",
            "error": "",
        }
        try:
            with Image.open(group.image_path) as image:
                image = image.convert("RGB")
                width, height = image.size
                raw, inference_seconds = forward_frame(
                    processor, model, image, args.text_prompt, device
                )
            abc = evaluate_abc_groups(raw, args.confidence_threshold, height, width, gt_mask)
            row["inference_seconds"] = round(inference_seconds, 4)
            row["presence_score"] = abc["presence_score"]
            row["max_base_score"] = abc["max_base_score"]
            row["max_joint_score"] = abc["max_joint_score"]
            for group_name in GROUPS:
                suffix = GROUP_SUFFIXES[group_name]
                result = abc[group_name]
                row[f"det_{suffix}"] = result["detection_count"]
                row[f"pred_nonzero_{suffix}"] = result["pred_nonzero"]
                row[f"dice_{suffix}"] = result["dice"]
                row[f"iou_{suffix}"] = result["iou"]
        except RuntimeError as error:
            row["status"] = "cuda_oom" if is_cuda_oom(error) else "failed"
            row["error"] = str(error)
            if is_cuda_oom(error):
                report_cuda_oom(error)
                rows.append(row)
                aborted_reason = "CUDA out of memory; progress saved, remaining frames skipped."
                break
            traceback.print_exc()
        except Exception as error:  # noqa: BLE001
            row["status"] = "failed"
            row["error"] = str(error)
            traceback.print_exc()
        rows.append(row)
        processed_this_run += 1
        if processed_this_run % max(1, args.checkpoint_interval) == 0:
            write_metrics_csv(metrics_path, rows)
            print(
                f"    [{index}/{len(pending)}] {group.video}/{group.frame_id} "
                f"A det={row.get('det_A')} | B det={row.get('det_B')} "
                f"dice={row.get('dice_B')} | C dice={row.get('dice_C')} (checkpoint)"
            )

    write_metrics_csv(metrics_path, rows)

    print("[4/5] Summarizing ...")
    ok_rows = [r for r in rows if r["status"] == "ok"]
    by_video_rows = summarize_by_video(ok_rows)
    with (output_dir / "by_video.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=BY_VIDEO_FIELDS)
        writer.writeheader()
        writer.writerows(by_video_rows)

    inference_times = [r["inference_seconds"] for r in ok_rows if r["inference_seconds"]]
    summary: dict[str, Any] = {
        "experiment": "cholecseg8k_grasper_zero_shot_evaluation",
        "disclaimer": "Group A is the official SAM 3 result. Groups B and C are post-processing ablations and do NOT represent official SAM 3 performance.",
        "configuration": {
            "model": "original SAM 3 (local checkpoint)",
            "checkpoint": str(Path(args.checkpoint)),
            "text_prompt": args.text_prompt,
            "threshold": args.confidence_threshold,
            "batch_size": 1,
            "dtype": "bfloat16 autocast",
            "zero_shot": True,
            "ground_truth_used_as_model_input": False,
            "selection_mode": selection_mode,
            "grasper_rgb_in_watershed_mask": list(GRASPER_RGB),
            "grasper_color_in_color_mask": list(GRASPER_COLOR_RGB),
            "keep_rule_A_official": "sigmoid(pred_logits) * sigmoid(presence_logit_dec) > threshold",
            "keep_rule_B_ablation": "sigmoid(pred_logits) > threshold, union",
            "keep_rule_C_ablation": "single highest-base candidate above threshold",
        },
        "dataset": dataset_stats,
        "completion": {
            "selected": len(selected),
            "ok": len(ok_rows),
            "failed": len(rows) - len(ok_rows),
            "aborted_reason": aborted_reason,
        },
        "A_official": summarize_group(ok_rows, "A_official"),
        "B_presence_masked": summarize_group(ok_rows, "B_presence_masked"),
        "C_top1_base": summarize_group(ok_rows, "C_top1_base"),
        "score_statistics": {
            "presence": _score_stats(ok_rows, "presence_score"),
            "max_base": _score_stats(ok_rows, "max_base_score"),
            "max_joint": _score_stats(ok_rows, "max_joint_score"),
        },
        "runtime": {
            "model_load_seconds": round(model_load_seconds, 3),
            "total_wall_seconds": round(time.perf_counter() - wall_started, 3),
            "mean_inference_seconds": mean_or_none(inference_times),
            "median_inference_seconds": round(statistics.median(inference_times), 4)
            if inference_times
            else None,
            "gpu": {key: round(value, 4) for key, value in gpu_snapshot(device).items()},
        },
    }

    print("[5/5] Saving representative visualizations ...")
    if not args.no_visualizations and ok_rows:
        categories = select_representative_rows(ok_rows)
        summary["representative_cases"] = {}
        vis_count = 0
        for category, category_rows in categories.items():
            summary["representative_cases"][category] = [
                {"video": r["video"], "frame_id": r["frame_id"]} for r in category_rows
            ]
            for row in category_rows:
                group = by_key[(row["video"], row["frame_id"])]
                try:
                    with Image.open(group.image_path) as image:
                        image = image.convert("RGB")
                        width, height = image.size
                        raw, _ = forward_frame(
                            processor, model, image, args.text_prompt, device
                        )
                    gt_mask = load_grasper_gt(group.watershed_mask_path)
                    union_a, union_b, union_c = rebuild_group_unions(
                        raw, args.confidence_threshold, height, width
                    )
                    stem = f"{category}__{group.video}_{group.frame_id}"
                    save_abc_visualization(
                        group.image_path,
                        gt_mask,
                        union_a,
                        union_b,
                        union_c,
                        row,
                        vis_dir / f"{stem}.png",
                    )
                    vis_count += 1
                except Exception as error:  # noqa: BLE001
                    print(f"    visualization failed for {group.frame_id}: {error}")
        summary["representative_visualization_count"] = vis_count

    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for group_name in GROUPS:
        block = summary[group_name]
        print(
            f"    {group_name}: pos Dice={block['positive']['mean_dice']} "
            f"IoU={block['positive']['mean_iou']} "
            f"empty_rate={block['positive']['empty_prediction_rate']} "
            f"neg_fp_rate={block['negative']['false_positive_rate']}"
        )
    print(f"    metrics: {metrics_path}")
    print(f"    by-video: {output_dir / 'by_video.csv'}")
    print(f"    summary: {output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
