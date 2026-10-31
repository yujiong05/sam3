"""Zero-shot SAM 3 evaluation on the local Kvasir-SEG dataset.

The model receives only the endoscopic image and the fixed text prompt ``polyp``.
Ground-truth masks are opened only after inference for alignment and metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPRODUCTION_DIR = PROJECT_ROOT / "kvasir_seg_reproduction"
DEFAULT_DATASET = PROJECT_ROOT / "kvasir-seg"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "sam3.pt"
DEFAULT_OUTPUT = REPRODUCTION_DIR / "outputs" / "kvasir_seg"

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
    timed_cuda_call,
)
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MASK_DIRECTORY_KEYWORDS = ("mask", "ground", "gt", "label", "annotation")
IMAGE_DIRECTORY_KEYWORDS = ("image", "original", "frame", "photo", "input")
CSV_FIELDS = [
    "stem",
    "status",
    "image_path",
    "mask_path",
    "image_width",
    "image_height",
    "detection_count",
    "dice",
    "iou",
    "prediction_area_pixels",
    "gt_area_pixels",
    "inference_seconds",
    "scores_json",
    "bboxes_xyxy_json",
    "error",
]


@dataclass(frozen=True)
class DatasetPairs:
    root: Path
    image_directory: Path
    mask_directory: Path
    pairs: tuple[tuple[str, Path, Path], ...]
    image_count: int
    mask_count: int
    paired_count: int
    unpaired_images: tuple[str, ...]
    unpaired_masks: tuple[str, ...]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-shot SAM 3 polyp segmentation evaluation on Kvasir-SEG."
    )
    parser.add_argument(
        "--dataset-root",
        default=str(DEFAULT_DATASET),
        help=f"Kvasir-SEG root directory (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help=f"Local SAM 3 checkpoint (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT),
        help="Evaluation output directory",
    )
    parser.add_argument("--text-prompt", default="polyp")
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="SAM 3 processor confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--gt-threshold",
        type=int,
        default=127,
        help="GT grayscale threshold; values >= threshold are foreground (default: 127)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only evaluate the first N image/GT pairs in deterministic stem order",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume successful samples recorded in the existing metrics.csv",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=25,
        help="Rewrite progress files every N newly completed samples (default: 25)",
    )
    parser.add_argument(
        "--visualization-count",
        type=int,
        default=8,
        help="Maximum representative visualizations saved after completion (default: 8)",
    )
    args = parser.parse_args(argv)
    if not 0.0 < args.confidence_threshold < 1.0:
        parser.error("--confidence-threshold must be strictly between 0 and 1")
    if not 0 <= args.gt_threshold <= 255:
        parser.error("--gt-threshold must be in [0, 255]")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.checkpoint_interval < 1:
        parser.error("--checkpoint-interval must be at least 1")
    if args.visualization_count < 0:
        parser.error("--visualization-count must be non-negative")
    return args


def resolve_path(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _semantic_role(directory: Path) -> str | None:
    name = directory.name.lower()
    if any(keyword in name for keyword in MASK_DIRECTORY_KEYWORDS):
        return "mask"
    if any(keyword in name for keyword in IMAGE_DIRECTORY_KEYWORDS):
        return "image"
    return None


def _group_files_by_directory(root: Path) -> dict[Path, dict[str, Path]]:
    groups: dict[Path, dict[str, Path]] = {}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        stem = path.stem.lower()
        if not stem or stem.startswith("._"):
            continue
        groups.setdefault(path.parent.resolve(), {})[stem] = path.resolve()
    return groups


def _infer_groups_by_content(groups: dict[Path, dict[str, Path]]) -> tuple[Path, Path] | None:
    """Fallback for archives whose directory names are not image/mask labels."""
    if len(groups) != 2:
        return None
    left, right = list(groups)
    if set(groups[left]) != set(groups[right]):
        return None

    def colorfulness(directory: Path) -> float:
        values: list[float] = []
        for path in list(groups[directory].values())[:5]:
            try:
                array = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
                channel_span = float(
                    (np.max(array, axis=2) - np.min(array, axis=2)).mean()
                )
                unique_ratio = len(np.unique(np.asarray(Image.open(path).convert("L")))) / 256.0
                values.append(channel_span + unique_ratio)
            except Exception:
                values.append(math.inf)
        return float(np.mean(values)) if values else math.inf

    left_score = colorfulness(left)
    right_score = colorfulness(right)
    if left_score == right_score:
        return None
    image_dir, mask_dir = (left, right) if left_score > right_score else (right, left)
    return image_dir, mask_dir


def discover_kvasir_pairs(root: Path) -> DatasetPairs:
    """Discover image/GT directories and pair files by case-insensitive stem."""
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root not found: {root}")
    groups = _group_files_by_directory(root)
    semantic_images = [path for path, files in groups.items() if _semantic_role(path) == "image" and files]
    semantic_masks = [path for path, files in groups.items() if _semantic_role(path) == "mask" and files]

    if len(semantic_images) == 1 and len(semantic_masks) == 1:
        image_directory, mask_directory = semantic_images[0], semantic_masks[0]
    else:
        inferred = _infer_groups_by_content(groups)
        if inferred is None:
            raise ValueError(
                "Could not uniquely identify image and GT mask directories. "
                f"Found candidate directories: {sorted(str(path) for path in groups)}"
            )
        image_directory, mask_directory = inferred

    images = groups[image_directory]
    masks = groups[mask_directory]
    common = sorted(set(images) & set(masks))
    pairs = tuple((stem, images[stem], masks[stem]) for stem in common)
    return DatasetPairs(
        root=root,
        image_directory=image_directory,
        mask_directory=mask_directory,
        pairs=pairs,
        image_count=len(images),
        mask_count=len(masks),
        paired_count=len(pairs),
        unpaired_images=tuple(sorted(set(images) - set(masks))),
        unpaired_masks=tuple(sorted(set(masks) - set(images))),
    )


def validate_dataset(dataset: DatasetPairs) -> dict[str, Any]:
    if not dataset.pairs:
        raise ValueError("No image/GT stem pairs were found")
    if dataset.unpaired_images or dataset.unpaired_masks:
        raise ValueError(
            "Unpaired files found: "
            f"images={dataset.unpaired_images[:10]}, masks={dataset.unpaired_masks[:10]}"
        )
    if dataset.image_count != dataset.mask_count:
        raise ValueError(
            f"Image count {dataset.image_count} != mask count {dataset.mask_count}"
        )
    return {
        "image_directory": str(dataset.image_directory),
        "mask_directory": str(dataset.mask_directory),
        "image_count": dataset.image_count,
        "mask_count": dataset.mask_count,
        "paired_count": dataset.paired_count,
        "unpaired_image_count": len(dataset.unpaired_images),
        "unpaired_mask_count": len(dataset.unpaired_masks),
    }


def preflight_pairs(
    pairs: Sequence[tuple[str, Path, Path]], gt_threshold: int
) -> dict[str, Any]:
    """Decode all selected files and verify image/GT geometry before model load."""
    size_mismatches: list[dict[str, Any]] = []
    decode_errors: list[dict[str, str]] = []
    empty_gt: list[str] = []
    foreground_ratios: list[float] = []
    intermediate_gray_pixels = 0
    image_sizes: set[tuple[int, int]] = set()

    for stem, image_path, mask_path in pairs:
        try:
            with Image.open(image_path) as image_handle, Image.open(mask_path) as mask_handle:
                image = image_handle.convert("RGB")
                gray = mask_handle.convert("L")
                image.load()
                gray.load()
        except Exception as error:
            decode_errors.append({"stem": stem, "error": repr(error)})
            continue
        if image.size != gray.size:
            size_mismatches.append(
                {
                    "stem": stem,
                    "image_size_xywh": list(image.size),
                    "mask_size_xywh": list(gray.size),
                }
            )
            continue
        image_sizes.add(image.size)
        array = np.asarray(gray)
        intermediate_gray_pixels += int(np.count_nonzero((array > 0) & (array < 255)))
        gt_mask = binarize_mask(array, gt_threshold)
        ratio = float(gt_mask.mean())
        foreground_ratios.append(ratio)
        if not gt_mask.any():
            empty_gt.append(stem)

    if decode_errors:
        raise ValueError(f"Decoding failed for {len(decode_errors)} pairs: {decode_errors[:5]}")
    if size_mismatches:
        raise ValueError(
            f"Image/GT size mismatch for {len(size_mismatches)} pairs: "
            f"{size_mismatches[:5]}"
        )
    if empty_gt:
        raise ValueError(f"GT has no foreground for {len(empty_gt)} pairs: {empty_gt[:10]}")
    if not foreground_ratios:
        raise ValueError("No pairs passed preflight")
    return {
        "checked_pair_count": len(pairs),
        "decode_error_count": 0,
        "size_mismatch_count": 0,
        "empty_gt_count": 0,
        "intermediate_gray_pixel_count": intermediate_gray_pixels,
        "gt_foreground_ratio_min": round(min(foreground_ratios), 9),
        "gt_foreground_ratio_mean": round(float(np.mean(foreground_ratios)), 9),
        "gt_foreground_ratio_max": round(max(foreground_ratios), 9),
        "unique_image_size_count": len(image_sizes),
    }


def binarize_mask(mask: np.ndarray | Image.Image, threshold: int = 127) -> np.ndarray:
    """Binarize grayscale GT with ``value >= threshold`` as foreground."""
    if isinstance(mask, Image.Image):
        mask = np.asarray(mask.convert("L"))
    return np.asarray(mask) >= threshold


def align_binary_mask(mask: np.ndarray | Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Align a binary mask to width/height using nearest-neighbor interpolation."""
    if isinstance(mask, Image.Image):
        mask = np.asarray(mask.convert("L"))
    mask = np.asarray(mask).astype(bool)
    width, height = size
    if mask.shape == (height, width):
        return mask.copy()
    if mask.size == 0:
        return np.zeros((height, width), dtype=bool)
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    image = image.resize(size, resample=Image.Resampling.NEAREST)
    return np.asarray(image) >= 127


def union_instance_masks(masks: torch.Tensor, height: int, width: int) -> np.ndarray:
    """Union all SAM 3 instance masks into one binary segmentation mask."""
    if masks.numel() == 0:
        return np.zeros((height, width), dtype=bool)
    tensor = masks.detach().cpu().bool()
    if tensor.ndim == 4:
        tensor = tensor[:, 0]
    if tensor.ndim != 3:
        raise ValueError(f"Expected masks shaped [N,1,H,W] or [N,H,W], got {tuple(tensor.shape)}")
    return torch.any(tensor, dim=0).numpy()


def compute_dice_iou(prediction: np.ndarray, ground_truth: np.ndarray) -> dict[str, float | int]:
    """Compute Dice and IoU with explicit empty-case semantics."""
    prediction = np.asarray(prediction, dtype=bool)
    ground_truth = np.asarray(ground_truth, dtype=bool)
    if prediction.shape != ground_truth.shape:
        raise ValueError(
            f"Prediction/GT shape mismatch: {prediction.shape} != {ground_truth.shape}"
        )
    intersection = int(np.logical_and(prediction, ground_truth).sum())
    prediction_area = int(prediction.sum())
    gt_area = int(ground_truth.sum())
    union = int(np.logical_or(prediction, ground_truth).sum())
    if prediction_area == 0 and gt_area == 0:
        dice = 1.0
        iou = 1.0
    elif intersection == 0:
        dice = 0.0
        iou = 0.0
    else:
        dice = 2.0 * intersection / (prediction_area + gt_area)
        iou = intersection / union
    return {
        "dice": float(dice),
        "iou": float(iou),
        "intersection_pixels": intersection,
        "union_pixels": union,
        "prediction_area_pixels": prediction_area,
        "gt_area_pixels": gt_area,
    }


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8", newline="")
    temporary.replace(path)


def load_completed_stems(metrics_path: Path) -> set[str]:
    if not metrics_path.is_file():
        return set()
    with metrics_path.open("r", newline="", encoding="utf-8") as handle:
        return {
            row["stem"]
            for row in csv.DictReader(handle)
            if row.get("stem") and row.get("status") == "success"
        }


def load_success_records(metrics_path: Path) -> list[dict[str, str]]:
    if not metrics_path.is_file():
        return []
    with metrics_path.open("r", newline="", encoding="utf-8") as handle:
        return [
            dict(row)
            for row in csv.DictReader(handle)
            if row.get("stem") and row.get("status") == "success"
        ]


def load_failure_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def load_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def row_from_success(
    stem: str,
    image_path: Path,
    mask_path: Path,
    image_size: tuple[int, int],
    detection_count: int,
    metrics: dict[str, float | int],
    inference_seconds: float,
    scores: Sequence[float],
    boxes: Sequence[Sequence[float]],
) -> dict[str, Any]:
    return {
        "stem": stem,
        "status": "success",
        "image_path": str(image_path),
        "mask_path": str(mask_path),
        "image_width": image_size[0],
        "image_height": image_size[1],
        "detection_count": detection_count,
        "dice": f"{metrics['dice']:.9f}",
        "iou": f"{metrics['iou']:.9f}",
        "prediction_area_pixels": metrics["prediction_area_pixels"],
        "gt_area_pixels": metrics["gt_area_pixels"],
        "inference_seconds": f"{inference_seconds:.6f}",
        "scores_json": json.dumps([round(float(value), 9) for value in scores]),
        "bboxes_xyxy_json": json.dumps(
            [[round(float(value), 3) for value in box] for box in boxes]
        ),
        "error": "",
    }


def row_from_failure(
    stem: str,
    image_path: Path,
    mask_path: Path,
    error: BaseException,
) -> dict[str, Any]:
    return {
        "stem": stem,
        "status": "failed",
        "image_path": str(image_path),
        "mask_path": str(mask_path),
        "image_width": "",
        "image_height": "",
        "detection_count": "",
        "dice": "",
        "iou": "",
        "prediction_area_pixels": "",
        "gt_area_pixels": "",
        "inference_seconds": "",
        "scores_json": "",
        "bboxes_xyxy_json": "",
        "error": f"{type(error).__name__}: {error}",
    }


def write_metrics(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_failures(path: Path, failures: Iterable[dict[str, Any]]) -> None:
    records = list(failures)
    text = "".join(
        json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        for record in records
    )
    atomic_write_text(path, text)


def summary_payload(
    *,
    args: argparse.Namespace,
    dataset_validation: dict[str, Any],
    preflight: dict[str, Any],
    selected_pairs: Sequence[tuple[str, Path, Path]],
    success_rows: Sequence[dict[str, Any]],
    failures: Sequence[dict[str, Any]],
    model_load_seconds: float | None,
    wall_seconds: float,
    gpu: dict[str, float] | None,
    completed: bool,
) -> dict[str, Any]:
    dice_values = np.asarray([float(row["dice"]) for row in success_rows], dtype=np.float64)
    iou_values = np.asarray([float(row["iou"]) for row in success_rows], dtype=np.float64)
    inference_values = np.asarray(
        [float(row["inference_seconds"]) for row in success_rows], dtype=np.float64
    )
    successful = len(success_rows)
    failed = len(failures)
    selected = len(selected_pairs)
    completed_stems = {row["stem"] for row in success_rows}
    empty_predictions = sum(
        1 for row in success_rows if int(row["detection_count"]) == 0
    )

    def percentile(values: np.ndarray, q: float) -> float | None:
        return round(float(np.percentile(values, q)), 9) if values.size else None

    payload: dict[str, Any] = {
        "status": "completed" if completed and failed == 0 else ("completed_with_failures" if completed else "in_progress"),
        "completed": bool(completed),
        "configuration": {
            "dataset_root": str(resolve_path(args.dataset_root)),
            "checkpoint": str(resolve_path(args.checkpoint)),
            "text_prompt": args.text_prompt,
            "confidence_threshold": args.confidence_threshold,
            "gt_binarization": f"grayscale >= {args.gt_threshold}",
            "batch_size": 1,
            "dtype": "bfloat16 autocast",
            "training_or_finetuning": False,
            "ground_truth_used_as_model_input": False,
            "mask_resize_interpolation": "nearest-neighbor",
            "prediction_fusion": "logical OR union of instance masks",
            "resume": bool(args.resume),
            "limit": args.limit,
        },
        "dataset": {**dataset_validation, "selected_pair_count": selected, "preflight": preflight},
        "counts": {
            "intended_sample_count": selected,
            "successful_sample_count": successful,
            "failed_sample_count": failed,
            "pending_sample_count": max(0, selected - successful - failed),
            "completed_unique_stems": len(completed_stems),
            "empty_prediction_count": empty_predictions,
        },
        "metrics": {
            "mean_dice": round(float(dice_values.mean()), 9) if successful else None,
            "mean_iou": round(float(iou_values.mean()), 9) if successful else None,
            "median_dice": percentile(dice_values, 50),
            "median_iou": percentile(iou_values, 50),
            "dice_p25": percentile(dice_values, 25),
            "dice_p75": percentile(dice_values, 75),
            "iou_p25": percentile(iou_values, 25),
            "iou_p75": percentile(iou_values, 75),
            "dice_min": round(float(dice_values.min()), 9) if successful else None,
            "dice_max": round(float(dice_values.max()), 9) if successful else None,
            "iou_min": round(float(iou_values.min()), 9) if successful else None,
            "iou_max": round(float(iou_values.max()), 9) if successful else None,
        },
        "runtime": {
            "model_load_seconds": round(model_load_seconds, 6) if model_load_seconds is not None else None,
            "sum_image_inference_seconds": round(float(inference_values.sum()), 6) if successful else 0.0,
            "mean_image_inference_seconds": round(float(inference_values.mean()), 9) if successful else None,
            "wall_seconds_for_this_invocation": round(wall_seconds, 6),
            "gpu": {
                key: round(value, 6) for key, value in (gpu or {}).items()
            },
        },
    }
    if failures:
        payload["failures"] = failures
    return payload


def write_summary(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def merge_runtime_state(
    previous: dict[str, Any] | None, current: dict[str, Any] | None
) -> dict[str, Any]:
    """Preserve run-wide maxima when evaluation is resumed in a new process."""
    previous = previous or {}
    current = current or {}
    result = dict(current)
    for key in ("model_load_seconds",):
        left = previous.get(key)
        right = current.get(key)
        if left is not None and right is not None:
            result[key] = float(left) + float(right)
        else:
            result[key] = left if left is not None else right
    for key in ("peak_allocated_gib", "peak_reserved_gib"):
        left = previous.get(key)
        right = current.get(key)
        if left is not None and right is not None:
            result[key] = max(float(left), float(right))
        else:
            result[key] = left if left is not None else right
    return result


def save_prediction_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path)


def _panel(image: Image.Image, width: int) -> Image.Image:
    ratio = width / image.width
    return image.resize((width, max(1, round(image.height * ratio))))


def _label_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def save_three_panel_visualization(
    image_path: Path,
    gt_mask: np.ndarray,
    prediction_mask: np.ndarray,
    output_path: Path,
    *,
    dice: float,
    iou: float,
    detection_count: int,
) -> None:
    panel_width = 360
    label_height = 34
    original = Image.open(image_path).convert("RGB")
    gt_rgb = Image.fromarray(gt_mask.astype(np.uint8) * 255, mode="L").convert("RGB")
    pred_rgb = Image.fromarray(prediction_mask.astype(np.uint8) * 255, mode="L").convert("RGB")
    panels = [
        _panel(original, panel_width),
        _panel(gt_rgb, panel_width),
        _panel(pred_rgb, panel_width),
    ]
    panel_height = max(panel.height for panel in panels)
    canvas = Image.new("RGB", (panel_width * 3, panel_height + label_height), "white")
    draw = ImageDraw.Draw(canvas)
    font = _label_font(20)
    labels = [
        "Original image",
        "GT mask",
        f"Prediction | Dice={dice:.3f} IoU={iou:.3f} n={detection_count}",
    ]
    for index, (panel, label) in enumerate(zip(panels, labels)):
        canvas.paste(panel, (index * panel_width, label_height))
        draw.text((index * panel_width + 8, 6), label, fill=(0, 0, 0), font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def select_representative_rows(rows: Sequence[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if count <= 0 or not rows:
        return []
    selected: list[dict[str, str]] = []
    selected_set: set[str] = set()

    def add(rows_to_add: Iterable[dict[str, str]], limit: int) -> None:
        for row in rows_to_add:
            if len(selected) >= count or len(selected) >= limit:
                break
            stem = row["stem"]
            if stem not in selected_set:
                selected.append(row)
                selected_set.add(stem)

    add(rows[:2], 2)
    add(sorted(rows, key=lambda row: float(row["dice"]), reverse=True)[:3], 5)
    add(sorted(rows, key=lambda row: float(row["dice"]))[:3], 8)
    add(
        sorted(
            (row for row in rows if int(row["detection_count"]) == 0),
            key=lambda row: row["stem"],
        )[:3],
        count,
    )
    return selected[:count]


def create_visualizations(
    output_dir: Path,
    rows: Sequence[dict[str, Any]],
    dataset: DatasetPairs,
    gt_threshold: int,
    count: int,
) -> list[dict[str, str]]:
    visualization_dir = output_dir / "visualizations"
    pair_by_stem = {stem: (stem, image, mask) for stem, image, mask in dataset.pairs}
    records: list[dict[str, str]] = []
    for row in select_representative_rows(rows, count):
        stem = row["stem"]
        _, image_path, gt_path = pair_by_stem[stem]
        prediction_path = output_dir / "masks" / f"{stem}.png"
        with Image.open(image_path) as image_handle, Image.open(gt_path) as gt_handle:
            image_size = image_handle.convert("RGB").size
            gt_mask = binarize_mask(gt_handle.convert("L"), gt_threshold)
        gt_mask = align_binary_mask(gt_mask, image_size)
        with Image.open(prediction_path) as prediction_handle:
            prediction_mask = align_binary_mask(prediction_handle, image_size)
        visualization_path = visualization_dir / f"{stem}.png"
        save_three_panel_visualization(
            image_path,
            gt_mask,
            prediction_mask,
            visualization_path,
            dice=float(row["dice"]),
            iou=float(row["iou"]),
            detection_count=int(row["detection_count"]),
        )
        records.append(
            {
                "stem": stem,
                "category": (
                    "empty_prediction"
                    if int(row["detection_count"]) == 0
                    else "selected_representative"
                ),
                "dice": row["dice"],
                "iou": row["iou"],
                "visualization_file": str(visualization_path.relative_to(output_dir)),
            }
        )
    return records


def prepare_output_directory(output_dir: Path, resume: bool) -> None:
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise FileExistsError(
            f"Output directory exists and is not empty; use --resume or choose a new dir: {output_dir}"
        )
    (output_dir / "masks").mkdir(parents=True, exist_ok=True)


def config_payload(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "dataset_root": str(resolve_path(args.dataset_root)),
        "text_prompt": args.text_prompt,
        "confidence_threshold": args.confidence_threshold,
        "gt_threshold": args.gt_threshold,
        "limit": args.limit,
    }


def initialize_run_state(
    output_dir: Path, args: argparse.Namespace
) -> tuple[list[dict[str, str]], list[dict[str, Any]], set[str]]:
    config_path = output_dir / "run_config.json"
    config = config_payload(args)
    if config_path.is_file():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError(
                f"Output directory configuration mismatch.\nExisting: {existing}\nNew: {config}"
            )
    else:
        atomic_write_text(config_path, json.dumps(config, indent=2) + "\n")
    success_rows = load_success_records(output_dir / "metrics.csv")
    failures = load_failure_records(output_dir / "failures.jsonl")
    completed = {row["stem"] for row in success_rows}
    return success_rows, failures, completed


def run(args: argparse.Namespace) -> Path:
    invocation_started = time.perf_counter()
    dataset_root = resolve_path(args.dataset_root)
    output_dir = resolve_path(args.output_dir)
    checkpoint = resolve_path(args.checkpoint)
    prepare_output_directory(output_dir, args.resume)

    dataset = discover_kvasir_pairs(dataset_root)
    dataset_validation = validate_dataset(dataset)
    selected_pairs = dataset.pairs if args.limit is None else dataset.pairs[: args.limit]
    preflight = preflight_pairs(selected_pairs, args.gt_threshold)
    print(f"Discovered {dataset.paired_count} pairs; selected {len(selected_pairs)}.")

    success_rows, failures, completed = initialize_run_state(output_dir, args)
    selected_stems = {stem for stem, _, _ in selected_pairs}
    success_rows = [row for row in success_rows if row["stem"] in selected_stems]
    completed = {row["stem"] for row in success_rows}
    failures = [record for record in failures if record.get("stem") in selected_stems]
    failure_by_stem = {record["stem"]: record for record in failures}
    pending = [pair for pair in selected_pairs if pair[0] not in completed]
    print(f"Resume found {len(completed)} completed and {len(pending)} pending samples.")

    device = require_cuda()
    model_load_seconds: float | None = None
    gpu: dict[str, float] | None = None
    historical_runtime = load_json_object(output_dir / "runtime_state.json")
    reset_gpu_peak(device)
    predictor = None
    consecutive_failures = 0
    completed_without_model = not pending

    try:
        if pending:
            print("Loading SAM 3 once for all pending images...")
            synchronize(device)
            model, model_load_seconds = load_local_sam3(checkpoint, device)
            predictor = Sam3Processor(
                model,
                device=str(device),
                confidence_threshold=args.confidence_threshold,
            )

        rows_to_write = list(success_rows)
        newly_completed = 0
        for index, (stem, image_path, mask_path) in enumerate(pending, start=1):
            try:
                with Image.open(image_path) as image_handle:
                    image = image_handle.convert("RGB")
                    image.load()
                image_size = image.size
                synchronize(device)
                inference_started = time.perf_counter()
                with torch.inference_mode(), torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16
                ):
                    state, image_seconds = timed_cuda_call(
                        lambda: predictor.set_image(image), device
                    )
                    state, text_seconds = timed_cuda_call(
                        lambda: predictor.set_text_prompt(
                            state=state, prompt=args.text_prompt
                        ),
                        device,
                    )
                synchronize(device)
                inference_seconds = time.perf_counter() - inference_started

                masks = state.get("masks")
                boxes = state.get("boxes")
                scores = state.get("scores")
                if masks is None or boxes is None or scores is None:
                    raise RuntimeError(f"SAM 3 omitted an output tensor for {stem}")
                instance_masks = masks.detach().cpu()
                prediction = union_instance_masks(
                    instance_masks, image_size[1], image_size[0]
                )
                save_prediction_mask(prediction, output_dir / "masks" / f"{stem}.png")

                with Image.open(mask_path) as mask_handle:
                    gt_mask = binarize_mask(mask_handle.convert("L"), args.gt_threshold)
                gt_mask = align_binary_mask(gt_mask, image_size)
                metrics = compute_dice_iou(prediction, gt_mask)
                row = row_from_success(
                    stem,
                    image_path,
                    mask_path,
                    image_size,
                    len(scores),
                    metrics,
                    inference_seconds,
                    scores.detach().cpu().tolist(),
                    boxes.detach().cpu().tolist(),
                )
                rows_to_write = [item for item in rows_to_write if item["stem"] != stem]
                rows_to_write.append(row)
                rows_to_write.sort(key=lambda item: item["stem"])
                failure_by_stem.pop(stem, None)
                consecutive_failures = 0
                newly_completed += 1
                print(
                    f"[{len(completed) + newly_completed:04d}/{len(selected_pairs):04d}] "
                    f"{stem}: Dice={metrics['dice']:.4f}, IoU={metrics['iou']:.4f}, "
                    f"n={len(scores)}"
                )
            except Exception as error:
                failed_row = row_from_failure(stem, image_path, mask_path, error)
                rows_to_write = [item for item in rows_to_write if item["stem"] != stem]
                rows_to_write.append(failed_row)
                rows_to_write.sort(key=lambda item: item["stem"])
                failure_record = {
                    "stem": stem,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                failure_by_stem[stem] = failure_record
                consecutive_failures += 1
                write_metrics(output_dir / "metrics.csv", rows_to_write)
                write_failures(output_dir / "failures.jsonl", failure_by_stem.values())
                if is_cuda_oom(error):
                    gpu = gpu_snapshot(device)
                    report_cuda_oom(error)
                    raise
                if consecutive_failures >= 3:
                    raise RuntimeError(
                        "Stopping after three consecutive per-sample failures; "
                        "see failures.jsonl for full details."
                    ) from error
                continue

            if newly_completed == 1 or newly_completed % args.checkpoint_interval == 0:
                write_metrics(output_dir / "metrics.csv", rows_to_write)
                write_failures(output_dir / "failures.jsonl", failure_by_stem.values())
                gpu = gpu_snapshot(device)
                current_runtime = dict(gpu)
                if model_load_seconds is not None:
                    current_runtime["model_load_seconds"] = model_load_seconds
                merged_runtime = merge_runtime_state(historical_runtime, current_runtime)
                atomic_write_text(
                    output_dir / "runtime_state.json",
                    json.dumps(merged_runtime, indent=2) + "\n",
                )
                write_summary(
                    output_dir / "summary.json",
                    summary_payload(
                        args=args,
                        dataset_validation=dataset_validation,
                        preflight=preflight,
                        selected_pairs=selected_pairs,
                        success_rows=[row for row in rows_to_write if row["status"] == "success"],
                        failures=list(failure_by_stem.values()),
                        model_load_seconds=merged_runtime.get("model_load_seconds"),
                        wall_seconds=time.perf_counter() - invocation_started,
                        gpu=merged_runtime,
                        completed=False,
                    ),
                )

        success_rows_final = [row for row in rows_to_write if row["status"] == "success"]
        failures_final = list(failure_by_stem.values())
        # Keep only failed rows in metrics for absent successes; successful rows are all retained.
        final_rows = success_rows_final + [row for row in rows_to_write if row["status"] == "failed"]
        write_metrics(output_dir / "metrics.csv", final_rows)
        write_failures(output_dir / "failures.jsonl", failures_final)
        gpu = gpu_snapshot(device)
        current_runtime = dict(gpu)
        if model_load_seconds is not None:
            current_runtime["model_load_seconds"] = model_load_seconds
        merged_runtime = merge_runtime_state(historical_runtime, current_runtime)
        atomic_write_text(
            output_dir / "runtime_state.json",
            json.dumps(merged_runtime, indent=2) + "\n",
        )
        completed_all = len(success_rows_final) + len(failures_final) == len(selected_pairs)
        visualizations = create_visualizations(
            output_dir,
            success_rows_final,
            dataset,
            args.gt_threshold,
            args.visualization_count,
        )
        payload = summary_payload(
            args=args,
            dataset_validation=dataset_validation,
            preflight=preflight,
            selected_pairs=selected_pairs,
            success_rows=success_rows_final,
            failures=failures_final,
            model_load_seconds=merged_runtime.get("model_load_seconds"),
            wall_seconds=time.perf_counter() - invocation_started,
            gpu=merged_runtime,
            completed=completed_all,
        )
        payload["representative_visualizations"] = visualizations
        write_summary(output_dir / "summary.json", payload)
        print(
            f"Finished: success={len(success_rows_final)}, failed={len(failures_final)}, "
            f"selected={len(selected_pairs)}, completed={completed_all}"
        )
        if success_rows_final:
            print(
                f"Mean Dice={payload['metrics']['mean_dice']:.6f}, "
                f"Mean IoU={payload['metrics']['mean_iou']:.6f}"
            )
        print(f"Output directory: {output_dir}")
        return output_dir
    finally:
        if predictor is not None or not completed_without_model:
            try:
                if predictor is not None:
                    del predictor
                torch.cuda.empty_cache()
            except Exception as cleanup_error:
                print(f"Warning: CUDA cleanup failed: {cleanup_error!r}", file=sys.stderr)


def main() -> int:
    args = parse_args()
    try:
        run(args)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
        if is_cuda_oom(error):
            traceback.print_exc()
            return 2
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
