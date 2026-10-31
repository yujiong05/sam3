"""Directly runnable regression checks for Kvasir-SEG evaluation helpers."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from eval_kvasir_seg import (
    align_binary_mask,
    binarize_mask,
    compute_dice_iou,
    discover_kvasir_pairs,
    merge_runtime_state,
    load_completed_stems,
    union_instance_masks,
)


def test_discovers_image_and_mask_directories_by_name_and_stem() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        images = root / "nested" / "images"
        masks = root / "nested" / "masks"
        images.mkdir(parents=True)
        masks.mkdir(parents=True)
        for stem in ("a", "B"):
            Image.new("RGB", (5, 4)).save(images / f"{stem}.jpg")
            Image.new("L", (5, 4)).save(masks / f"{stem}.jpg")
        Image.new("RGB", (5, 4)).save(images / "unpaired.jpg")
        result = discover_kvasir_pairs(root)
        assert result.image_directory == images
        assert result.mask_directory == masks
        assert result.image_count == 3
        assert result.mask_count == 2
        assert result.paired_count == 2
        assert result.unpaired_images == ("unpaired",)


def test_binarize_and_align_use_nearest_neighbor() -> None:
    array = np.array(
        [
            [0, 30, 126],
            [127, 200, 255],
        ],
        dtype=np.uint8,
    )
    binary = binarize_mask(array, threshold=127)
    assert binary.tolist() == [
        [False, False, False],
        [True, True, True],
    ]
    aligned = align_binary_mask(binary, (6, 4))
    # Nearest-neighbor resizing repeats pixels rather than interpolating edges.
    assert aligned.shape == (4, 6)
    assert aligned[:2].tolist() == [[False] * 6, [False] * 6]
    assert aligned[2:].tolist() == [[True] * 6, [True] * 6]


def test_union_instance_masks_handles_empty_and_overlaps() -> None:
    height, width = 4, 5
    empty = union_instance_masks(torch.zeros((0, 1, height, width), dtype=torch.bool), height, width)
    assert empty.shape == (height, width)
    assert not empty.any()

    masks = torch.zeros((2, 1, height, width), dtype=torch.bool)
    masks[0, 0, 1:3, 1:3] = True
    masks[1, 0, 2:4, 2:4] = True
    union = union_instance_masks(masks, height, width)
    assert union.sum().item() == 7


def test_dice_iou_handles_overlap_empty_and_both_empty() -> None:
    gt = np.zeros((4, 4), dtype=bool)
    pred = np.zeros_like(gt)
    gt[1:3, 1:3] = True
    pred[1:3, 2:4] = True
    metrics = compute_dice_iou(pred, gt)
    assert metrics["intersection_pixels"] == 2
    assert metrics["union_pixels"] == 6
    assert abs(metrics["dice"] - 0.5) < 1e-8
    assert abs(metrics["iou"] - 2 / 6) < 1e-8

    empty_prediction = compute_dice_iou(np.zeros_like(gt), gt)
    assert empty_prediction["dice"] == 0.0
    assert empty_prediction["iou"] == 0.0

    both_empty = compute_dice_iou(np.zeros_like(gt), np.zeros_like(gt))
    assert both_empty["dice"] == 1.0
    assert both_empty["iou"] == 1.0


def test_load_completed_stems_ignores_failed_and_malformed_rows() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "metrics.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["stem", "status"])
            writer.writeheader()
            writer.writerow({"stem": "ok", "status": "success"})
            writer.writerow({"stem": "bad", "status": "failed"})
        assert load_completed_stems(path) == {"ok"}


def test_merge_runtime_state_preserves_historical_peak_and_load_time() -> None:
    previous = {
        "model_load_seconds": 12.5,
        "peak_allocated_gib": 4.9,
        "peak_reserved_gib": 5.2,
    }
    current = {
        "model_load_seconds": 10.0,
        "peak_allocated_gib": 4.2,
        "peak_reserved_gib": 5.4,
        "current_allocated_gib": 0.1,
        "current_reserved_gib": 0.2,
    }
    merged = merge_runtime_state(previous, current)
    assert merged["model_load_seconds"] == 22.5
    assert merged["peak_allocated_gib"] == 4.9
    assert merged["peak_reserved_gib"] == 5.4
    assert merged["current_allocated_gib"] == 0.1
    assert merged["current_reserved_gib"] == 0.2


if __name__ == "__main__":
    test_discovers_image_and_mask_directories_by_name_and_stem()
    test_binarize_and_align_use_nearest_neighbor()
    test_union_instance_masks_handles_empty_and_overlaps()
    test_dice_iou_handles_overlap_empty_and_both_empty()
    test_load_completed_stems_ignores_failed_and_malformed_rows()
    test_merge_runtime_state_preserves_historical_peak_and_load_time()
    print("test_eval_kvasir_seg: PASS")
