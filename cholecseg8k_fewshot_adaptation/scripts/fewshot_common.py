"""Shared helpers for the CholecSeg8k 10-shot BBox adaptation experiment.

This module intentionally REUSES the verified dataset logic from
``cholecseg8k_reproduction/eval_cholecseg8k.py`` (discovery + Grasper GT
encoding) instead of duplicating it.  No official ``sam3/`` source file is
modified.
"""

from __future__ import annotations

import csv
import io
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

FEWSHOT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = FEWSHOT_DIR.parent
REPRO_DIR = PROJECT_ROOT / "cholecseg8k_reproduction"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATASET_ROOT = PROJECT_ROOT / "archive"
DATA_AUDIT_DIR = FEWSHOT_DIR / "data_audit"
MANIFEST_DIR = FEWSHOT_DIR / "data_manifest"
OUTPUTS_DIR = FEWSHOT_DIR / "outputs"

for _path in (str(REPRO_DIR), str(EXPERIMENTS_DIR), str(PROJECT_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from eval_cholecseg8k import (  # noqa: E402
    GRASPER_COLOR_RGB,
    GRASPER_RGB,
    discover_frame_groups,
    extract_grasper_gt,
)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def atomic_write_text(path: Path, text: str) -> None:
    """Write text atomically so interrupted runs never leave partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="")
    os.replace(tmp, path)


def write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))


def write_csv(path: Path, rows: Sequence[dict[str, Any]], fields: Sequence[str]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fields), extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    atomic_write_text(path, buffer.getvalue())


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Grasper mask decoding (cv2 fast path; official PIL path stays equivalent)
# ---------------------------------------------------------------------------


def imread_unicode(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """cv2.imread replacement that supports non-ASCII Windows paths."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def read_grasper_mask_cv2(
    watershed_path: Path,
) -> tuple[np.ndarray | None, tuple[int, int] | None]:
    """Decode the watershed mask and binarize Grasper.

    Grasper is RGB (31, 31, 31) - a neutral grey - so BGR/RGB channel order
    cannot change the exact-match result.  Returns (mask, (h, w)); the mask is
    None when the file cannot be read or decoded.
    """
    bgr = imread_unicode(watershed_path, cv2.IMREAD_COLOR)
    if bgr is None:
        return None, None
    mask = np.all(bgr == GRASPER_RGB, axis=-1).astype(np.uint8)
    return mask, (bgr.shape[0], bgr.shape[1])


def read_image_size(path: Path) -> tuple[int, int] | None:
    """Return (height, width) after a full decode, or None on failure."""
    image = imread_unicode(path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return image.shape[0], image.shape[1]


def read_color_grasper_mask_cv2(color_mask_path: Path) -> np.ndarray | None:
    bgr = imread_unicode(color_mask_path, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    target = np.array((GRASPER_COLOR_RGB[2], GRASPER_COLOR_RGB[1], GRASPER_COLOR_RGB[0]))
    return np.all(bgr == target, axis=-1).astype(np.uint8)


# ---------------------------------------------------------------------------
# Bounding-box generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentBox:
    x1: int
    y1: int
    x2: int  # exclusive
    y2: int  # exclusive
    area: int

    @property
    def xywh(self) -> tuple[int, int, int, int]:
        return self.x1, self.y1, self.x2 - self.x1, self.y2 - self.y1


def joint_bbox_xyxy(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Method A: one joint box over ALL Grasper foreground pixels."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return None
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    return int(x1), int(y1), int(x2) + 1, int(y2) + 1


def component_boxes(
    mask: np.ndarray, min_area: int = 32, connectivity: int = 8
) -> list[ComponentBox]:
    """Method B: per-connected-component boxes, largest first.

    Components smaller than ``min_area`` pixels are treated as annotation
    noise and dropped.  The threshold is a data-preparation parameter, NOT a
    model parameter, and remains subject to manual confirmation.
    """
    if not mask.any():
        return []
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=connectivity
    )
    boxes = []
    for label in range(1, count):  # label 0 is background
        x, y, w, h, area = stats[label]
        if int(area) >= min_area:
            boxes.append(ComponentBox(int(x), int(y), int(x + w), int(y + h), int(area)))
    boxes.sort(key=lambda b: (-b.area, b.y1, b.x1))
    return boxes


def component_area_histogram(mask: np.ndarray, connectivity: int = 8) -> dict[str, int]:
    """Count connected components by area bucket (raw, before any filter)."""
    if not mask.any():
        return {"total": 0, "lt16": 0, "lt32": 0, "lt64": 0, "lt128": 0, "ge128": 0}
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=connectivity
    )
    areas = stats[1:, 4]
    return {
        "total": int(count - 1),
        "lt16": int((areas < 16).sum()),
        "lt32": int((areas < 32).sum()),
        "lt64": int((areas < 64).sum()),
        "lt128": int((areas < 128).sum()),
        "ge128": int((areas >= 128).sum()),
    }


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """IoU of two xyxy boxes with exclusive ends."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


def xyxy_to_coco_xywh(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return box[0], box[1], box[2] - box[0], box[3] - box[1]


def coco_xywh_to_xyxy(box: Sequence[float]) -> tuple[float, float, float, float]:
    return box[0], box[1], box[0] + box[2], box[1] + box[3]


# ---------------------------------------------------------------------------
# COCO construction (official loader requirements are encoded here)
# ---------------------------------------------------------------------------


COCO_CATEGORY_ID = 1
COCO_CATEGORY_NAME = "grasper"


def build_coco_image(image_id: int, image_rel: str, size: tuple[int, int]) -> dict:
    return {
        "id": image_id,
        "file_name": image_rel,
        "width": size[1],
        "height": size[0],
    }


def build_coco_annotation(
    ann_id: int,
    image_id: int,
    bbox_xyxy: tuple[int, int, int, int],
    mask_area: int,
) -> dict:
    """A box-only COCO annotation accepted by COCO_FROM_JSON.

    ``bbox`` is ABSOLUTE xywh pixels; the official loader normalizes it.  The
    ``segmentation`` key is intentionally omitted because
    ``enable_segmentation=False`` (the loader ignores it; DecodeRle skips
    objects whose segment is None).
    """
    x, y, w, h = xyxy_to_coco_xywh(bbox_xyxy)
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": COCO_CATEGORY_ID,
        "bbox": [x, y, w, h],
        "area": int(mask_area),
        "iscrowd": 0,
    }


def build_coco_dataset(
    entries: Iterable[dict[str, Any]],
    info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the final COCO dict from per-frame ``entries``.

    Each entry: {image_rel: str, size: (h, w), boxes: [xyxy, ...],
    mask_area: int}.
    """
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    next_ann_id = 1
    for image_id, entry in enumerate(entries, start=1):
        images.append(build_coco_image(image_id, entry["image_rel"], entry["size"]))
        for box in entry["boxes"]:
            annotations.append(
                build_coco_annotation(next_ann_id, image_id, box, entry["mask_area"])
            )
            next_ann_id += 1
    return {
        "info": info or {},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {
                "id": COCO_CATEGORY_ID,
                "name": COCO_CATEGORY_NAME,
                "supercategory": "surgical_instrument",
            }
        ],
    }


# ---------------------------------------------------------------------------
# Deterministic few-shot selection helpers
# ---------------------------------------------------------------------------


def spread_selection(
    candidates: list[dict[str, Any]],
    count: int,
    rng: random.Random,
    min_frame_distance: int = 25,
) -> list[dict[str, Any]]:
    """Pick ``count`` frames spread across videos, areas and frame indices.

    Greedy strategy: iterate videos in a seeded shuffled order; within each
    video shuffle frames inside three area bands so different picks favour
    different instrument sizes.  Enforces ``min_frame_distance`` between picks
    inside the same video.
    """
    by_video: dict[str, list[dict[str, Any]]] = {}
    for item in candidates:
        by_video.setdefault(item["video"], []).append(item)

    videos = sorted(by_video)
    rng.shuffle(videos)

    shuffled_bands: dict[str, list[dict[str, Any]]] = {}
    for video, items in by_video.items():
        items = sorted(items, key=lambda x: (x["frame_number"], x["frame_id"]))
        bands: list[list[dict[str, Any]]] = [[], [], []]
        for i, item in enumerate(items):
            band = min(2, (i * 3) // max(1, len(items)))
            bands[band].append(item)
        for band in bands:
            rng.shuffle(band)
        shuffled_bands[video] = [item for band in bands for item in band]

    chosen: list[dict[str, Any]] = []
    chosen_numbers_by_video: dict[str, list[int]] = {}
    changed = True
    while len(chosen) < count and changed:
        changed = False
        for video in videos:
            if len(chosen) >= count:
                break
            used = chosen_numbers_by_video.setdefault(video, [])
            for item in shuffled_bands[video]:
                if any(abs(item["frame_number"] - u) < min_frame_distance for u in used):
                    continue
                if item in chosen:
                    continue
                chosen.append(item)
                used.append(item["frame_number"])
                changed = True
                break
    return chosen[:count]
