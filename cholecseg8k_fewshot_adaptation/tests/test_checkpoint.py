"""Unit tests for checkpoint key accounting and the transfer merge."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import inspect_checkpoint as ic  # noqa: E402


def make_dicts():
    reference = {
        "backbone.a": torch.zeros(2),
        "transformer.b": torch.zeros(3),
        "segmentation_head.c": torch.ones(4),
    }
    fine_tuned = {
        "backbone.a": torch.ones(2),
        "transformer.b": torch.ones(3),
    }
    return reference, fine_tuned


def test_compare_reports_expected_missing_segmentation_head():
    reference, fine_tuned = make_dicts()
    report = ic.compare_state_dicts(reference, fine_tuned)
    assert report["matched_keys"] == 2
    assert report["missing_in_fine_tuned_keys"] == 1
    assert report["missing_examples"] == ["segmentation_head.c"]
    assert report["unexpected_keys"] == 0
    assert report["shape_mismatched_keys"] == 0


def test_compare_flags_unexpected_and_shape_mismatch():
    reference, _ = make_dicts()
    bad = {
        "backbone.a": torch.zeros(2),
        "transformer.b": torch.zeros(9),   # shape mismatch
        "tracker.only": torch.zeros(1),    # unexpected key
    }
    report = ic.compare_state_dicts(reference, bad)
    assert report["unexpected_keys"] == 1
    assert report["shape_mismatched_keys"] == 1
    assert report["unexpected_examples"] == ["tracker.only"]
    assert report["shape_mismatched_examples"] == ["transformer.b"]


def test_merge_transfer_overlays_and_keeps_head_pretrained():
    reference, fine_tuned = make_dicts()
    merged = ic.merge_transfer(reference, fine_tuned)
    assert torch.equal(merged["backbone.a"], torch.ones(2))      # transferred
    assert torch.equal(merged["transformer.b"], torch.ones(3))   # transferred
    assert torch.equal(merged["segmentation_head.c"], torch.ones(4))  # pretrained


def test_merge_transfer_rejects_partial_transfer():
    reference, _ = make_dicts()
    bad = {"backbone.a": torch.zeros(2), "ghost.key": torch.zeros(1)}
    try:
        ic.merge_transfer(reference, bad)
    except ValueError as exc:
        assert "1/2" in str(exc)
    else:
        raise AssertionError("merge_transfer must reject non-transferable keys")


def test_detector_prefix_strip():
    full = {
        "detector.backbone.a": torch.zeros(1),
        "tracker.memory.b": torch.zeros(1),
    }
    detector = ic.detector_state_from_sam3(full)
    assert list(detector) == ["backbone.a"]
    assert "tracker" not in str(list(detector))


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("test_checkpoint: ALL TESTS PASSED")
