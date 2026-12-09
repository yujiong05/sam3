"""Unit tests for the Epoch-16 interim A/B evaluation (no CUDA needed)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import fewshot_common as fc  # noqa: E402
import interim_eval_epoch16 as ie  # noqa: E402
from eval_cholecseg8k import load_grasper_gt  # noqa: E402
from inspect_checkpoint import scan_finiteness  # noqa: E402


def test_sampling_deterministic_and_reports_shortfall():
    manifest = fc.MANIFEST_DIR / "val_manifest.csv"
    samples_a, shortfalls_a, total_a = ie.build_samples(manifest, 300, 3, 2)
    samples_b, shortfalls_b, _ = ie.build_samples(manifest, 300, 3, 2)
    assert samples_a == samples_b, "sampling must be deterministic"
    assert total_a == 880
    # video18 has ZERO negatives by dataset design -> reported shortfall,
    # never substituted; video43 supplies 2.
    assert shortfalls_a == [
        {"video": "video18", "role": "negative", "requested": 2, "available": 0}
    ]
    assert len(samples_a) == 8  # 3+2 (video43) + 3+0 (video18)
    roles = {}
    for s in samples_a:
        roles.setdefault(s["video"], []).append(s["role"])
    assert sorted(roles["video18"]) == ["positive"] * 3
    assert sorted(roles["video43"]) == ["negative", "negative",
                                        "positive", "positive", "positive"]
    keys = [(s["video"], s["frame_id"]) for s in samples_a]
    assert len(set(keys)) == len(keys), "samples must be unique"


def make_raw(joint_scores, presence_logit, height=8, width=8):
    q = len(joint_scores)
    return {
        "pred_logits": torch.tensor(joint_scores).view(1, q, 1),
        "presence_logit_dec": torch.tensor([presence_logit]),
        "pred_masks": torch.randn(1, q, height // 2, width // 2),
        "pred_boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4]] * q),
    }


def test_predict_details_threshold_and_scores():
    # presence = sigmoid(4) ~ 0.982; base = sigmoid(logits)
    raw = make_raw([2.0, -2.0, -4.0], 4.0)
    result = ie.predict_details(raw, 0.5, 8, 8)
    assert round(result["presence"], 3) == 0.982
    assert result["keep"] == [0]  # only query 0 exceeds 0.5 after presence
    assert set(result["scores"]) == {0}
    assert result["union"].shape == (8, 8)
    assert 0 <= result["boxes"][0][0] <= 8
    # threshold filtering identical to official joint = base * presence
    assert 0.5 < result["max_joint"] < result["max_base"] < 1.0


def test_evaluate_group_pixel_tp_fp_fn_consistent_with_dice():
    gt = np.zeros((8, 8), dtype=np.uint8)
    gt[2:5, 2:5] = 1
    union = np.zeros((8, 8), dtype=np.uint8)
    union[3:6, 3:6] = 1
    prediction = {
        "presence": 0.9, "max_base": 0.8, "max_joint": 0.7,
        "keep": [0], "union": union, "top1": union,
    }
    result = ie.evaluate_group(prediction, gt)
    assert result["tp_px"] == 4 and result["fp_px"] == 5 and result["fn_px"] == 5
    dice = 2 * 4 / (2 * 4 + 5 + 5)
    assert abs(result["dice"] - round(dice, 6)) < 1e-6
    assert result["pred_area"] == 9


def test_empty_prediction_on_positive_is_zero_dice():
    gt = np.zeros((8, 8), dtype=np.uint8)
    gt[0, 0] = 1
    empty = np.zeros((8, 8), dtype=np.uint8)
    result = ie.evaluate_group(
        {"presence": 0.001, "max_base": 0.9, "max_joint": 0.001,
         "keep": [], "union": empty, "top1": empty}, gt)
    assert result["dice"] == 0.0 and result["iou"] == 0.0
    assert result["tp_px"] == 0 and result["fn_px"] == 1


def test_scan_finiteness_detects_nan_inf():
    state = {
        "ok": torch.zeros(2),
        "bad_nan": torch.tensor([float("nan"), 1.0]),
        "bad_inf": torch.tensor([float("inf")]),
    }
    report = scan_finiteness(state)
    assert report["tensors"] == 3
    assert report["non_finite_tensors"] == 2
    assert report["non_finite_elements"] == 2
    assert set(report["bad_keys"]) == {"bad_nan", "bad_inf"}


def test_paths_are_posix_portable():
    source = Path(ie.__file__).read_text(encoding="utf-8")
    assert 'as_posix()' in source
    assert '"\\\\"' not in source  # no Windows-separator string literals


def cv2_decode_works() -> bool:
    """AutoDL's OpenCV build rejects imdecode input; probe it safely."""
    import cv2
    import numpy as np
    # 1x1 black PNG bytes
    data = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108020000009077"
        "53de0000000c4944415408d763f8cfc000000301010018dd8db00000000049"
        "454e44ae426082"
    )
    # SERVER FIX (must be preserved): some OpenCV/NumPy builds RAISE instead
    # of returning None (e.g. "buf is not a numpy array").  A decode failure
    # means cv2 is unusable, not that the test suite should crash.
    try:
        decoded = cv2.imdecode(
            np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR
        )
    except (cv2.error, TypeError, ValueError):
        return False
    return decoded is not None


def test_gt_pil_path_matches_official_definition():
    """The evaluator must read GT via the official PIL loader.

    Runs entirely on CPU/PIL (works on the AutoDL build where cv2.imdecode
    is broken).  cv2 equivalence is checked only when cv2 decoding works.
    """
    samples, _, _ = ie.build_samples(
        fc.MANIFEST_DIR / "val_manifest.csv", 300, 3, 2
    )
    assert len(samples) == 8
    for sample in samples:
        gt = load_grasper_gt(fc.DATASET_ROOT / sample["watershed_rel"])
        assert gt.dtype == np.uint8 and gt.ndim == 2
        assert gt.shape == (480, 854), gt.shape
        assert set(np.unique(gt)).issubset({0, 1})
        assert int(gt.sum()) == int(sample["gt_area_pixels"]), (
            f"{sample['video']}/{sample['frame_id']}: PIL GT area "
            f"{int(gt.sum())} != manifest {sample['gt_area_pixels']}"
        )
    if cv2_decode_works():
        for sample in samples[:2]:
            cv2_gt, _ = fc.read_grasper_mask_cv2(
                fc.DATASET_ROOT / sample["watershed_rel"]
            )
            assert np.array_equal(cv2_gt, load_grasper_gt(
                fc.DATASET_ROOT / sample["watershed_rel"]))


def test_max_samples_limits_without_changing_selection():
    full, _, _ = ie.build_samples(
        fc.MANIFEST_DIR / "val_manifest.csv", 300, 3, 2
    )
    limited, applied = ie.limit_samples(full, 1)
    assert applied is True and limited == full[:1]
    unlimited, applied = ie.limit_samples(full, None)
    assert applied is False and unlimited == full
    all_samples, applied = ie.limit_samples(full, 99)
    assert applied is True and all_samples == full
    try:
        ie.limit_samples(full, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("max-samples 0 must be rejected")


def test_archive_previous_run_isolates_old_errors():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "eval"
        (out / "previous_runs").mkdir(parents=True)
        (out / "metrics.csv").write_text("old,error\n1,boom\n", encoding="utf-8")
        (out / "summary.json").write_text("{}", encoding="utf-8")
        archive = ie.archive_previous_run(out)
        assert archive is not None and "previous_runs" in archive
        assert not (out / "metrics.csv").exists()
        assert not (out / "summary.json").exists()
        archived_metrics = Path(archive) / "metrics.csv"
        assert archived_metrics.exists()
        assert "boom" in archived_metrics.read_text(encoding="utf-8")
        # A clean directory is left alone.
        assert ie.archive_previous_run(out) is None


def test_gpu_helpers_called_with_torch_device():
    """Both GPU helpers require torch.device, not a string (server fix)."""
    from sam3_experiment_utils import gpu_snapshot, reset_gpu_peak

    source = Path(ie.__file__).read_text(encoding="utf-8")
    assert "reset_gpu_peak(torch.device(device))" in source or (
        "device_obj = torch.device(device)" in source
        and "reset_gpu_peak(device_obj)" in source
    )
    assert "gpu_snapshot(device_obj)" in source
    assert "gpu_snapshot()" not in source and "reset_gpu_peak()" not in source
    # The helpers accept a real device object without error (no-op on CPU).
    reset_gpu_peak(torch.device("cpu"))
    assert gpu_snapshot(torch.device("cpu")) == {}


def test_normalize_mask_uint8_bool_and_pixel_exact():
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:5, 2:5] = 1
    normalized, meta = ie.normalize_mask(mask, (8, 8), "uint8")
    assert normalized.dtype == np.bool_ and normalized.flags["C_CONTIGUOUS"]
    assert np.array_equal(normalized, mask.astype(bool))
    assert int(normalized.sum()) == 9
    assert meta["before"]["is_numpy_ndarray"] is True
    assert meta["after"]["dtype"] == "bool"


def test_normalize_mask_bool_passthrough():
    mask = np.eye(6, dtype=bool)
    normalized, _ = ie.normalize_mask(mask, (6, 6), "bool")
    assert normalized.dtype == np.bool_
    assert np.array_equal(normalized, mask)


def test_normalize_mask_non_contiguous_becomes_contiguous():
    base = np.zeros((8, 16), dtype=np.uint8)
    base[:, ::2] = np.arange(8 * 8, dtype=np.uint8).reshape(8, 8)
    view = base[:, ::2]  # shape (8, 8) but NOT contiguous
    assert not view.flags["C_CONTIGUOUS"]
    normalized, meta = ie.normalize_mask(view, (8, 8), "noncontig")
    assert normalized.flags["C_CONTIGUOUS"]
    assert np.array_equal(normalized, view.astype(bool))
    assert meta["before"]["c_contiguous"] is False
    assert meta["after"]["c_contiguous"] is True


def test_normalize_mask_torch_tensor_input():
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[0, 0] = 1
    tensor = torch.tensor(mask)
    normalized, meta = ie.normalize_mask(tensor, (8, 8), "torch")
    assert meta["before"]["is_torch_tensor"] is True
    assert meta["after"]["is_numpy_ndarray"] is True
    assert np.array_equal(normalized, mask.astype(bool))


def test_normalize_mask_shape_mismatch_raises_with_both_shapes():
    mask = np.zeros((8, 8), dtype=np.uint8)
    try:
        ie.normalize_mask(mask, (480, 854), "mismatch")
    except ValueError as error:
        message = str(error)
        assert "(8, 8)" in message and "(480, 854)" in message
    else:
        raise AssertionError("shape mismatch must raise ValueError")


def test_normalize_mask_nan_inf_and_bad_ndim_dtype_raise():
    for bad, label in (
        (np.array([[np.nan, 1.0]]), "nan"),
        (np.array([[np.inf, 0.0]]), "inf"),
        (np.zeros(4, dtype=np.uint8), "1d"),
        (np.zeros((2, 2, 2), dtype=np.uint8), "3d"),
        (np.array([["a", "b"]]), "string"),
    ):
        try:
            ie.normalize_mask(bad, bad.shape if bad.ndim == 2 else (2, 2), label)
        except ValueError as error:
            assert label in str(error), (label, error)
        else:
            raise AssertionError(f"{label} mask must raise ValueError")


def test_describe_array_metadata_only_no_full_format():
    mask = np.zeros((480, 854), dtype=np.uint8)
    mask[10:20, 10:20] = 1
    info = ie.describe_array(mask, "meta")
    assert info["shape"] == (480, 854) and info["dtype"] == "uint8"
    assert info["c_contiguous"] is True and info["writeable"] is True
    assert info["nonzero"] == 100 and info["min"] == 0 and info["max"] == 1
    assert "data" not in info and "value" not in info


def test_build_all_val_samples_covers_manifest_without_sampling():
    manifest = fc.MANIFEST_DIR / "val_manifest.csv"
    samples, shortfalls, total = ie.build_all_val_samples(manifest)
    rows = fc.read_csv_rows(manifest)
    assert total == len(rows) == 880
    assert len(samples) == 880 and shortfalls == []
    # Manifest order preserved, roles follow gt_positive, no randomness.
    assert [s["frame_id"] for s in samples] == [r["frame_id"] for r in rows]
    assert [s["video"] for s in samples] == [r["video"] for r in rows]
    assert all(s["role"] == ("positive" if int(r["gt_positive"]) else "negative")
               for s, r in zip(samples, rows))
    again, _, _ = ie.build_all_val_samples(manifest)
    assert again == samples
    counts = {}
    for s in samples:
        counts.setdefault(s["video"], {"positive": 0, "negative": 0})[s["role"]] += 1
    assert counts == {"video18": {"positive": 160, "negative": 0},
                      "video43": {"positive": 502, "negative": 218}}


def test_split_selection_train_val_test_manifests():
    """--split selects the frozen video-level manifests without surprises."""
    expected = {
        "train": (5680, 4215, {
            "video01", "video09", "video20", "video24", "video25", "video26",
            "video27", "video35", "video37", "video48", "video52", "video55",
        }),
        "val": (880, 662, {"video18", "video43"}),
        "test": (1520, 1143, {"video12", "video17", "video28"}),
    }
    for split, (total, positives, videos) in expected.items():
        manifest = ie.default_manifest_for_split(split)
        assert manifest.is_file(), manifest
        samples, shortfalls, val_total = ie.build_all_val_samples(manifest)
        assert val_total == len(samples) == total and shortfalls == []
        assert sum(1 for s in samples if s["role"] == "positive") == positives
        assert {s["video"] for s in samples} == videos
    assert ie.default_output_for("val", True).name == "full_val_epoch16"
    assert ie.default_output_for("test", True).name == "full_test_epoch16"
    assert ie.default_output_for("val", False).name == "interim_eval_epoch16"


def synth_row(video, frame_id, role, group_overrides=None, status="ok",
              selection_index=0):
    row = {
        "video": video, "dir_name": f"{video}_dir", "frame_id": frame_id,
        "role": role, "gt_positive": 1 if role == "positive" else 0,
        "gt_area_pixels": 100, "status": status, "error": "",
        "selection_index": selection_index,
    }
    for group in ("A", "B"):
        values = {
            "presence": 0.5, "max_base": 0.6, "max_joint": 0.3,
            "det_count": 1, "pred_nonzero": 1, "pred_area": 100,
            "tp_px": 80, "fp_px": 20, "fn_px": 20,
            "dice": 0.8, "iou": 0.667, "dice_top1": 0.8, "iou_top1": 0.667,
            "infer_seconds": 1.0,
        }
        values.update((group_overrides or {}).get(group, {}))
        for key, value in values.items():
            row[f"{key}_{group}"] = value
    return row


def test_aggregate_macro_pixel_and_negative_dice_isolation():
    rows = [
        synth_row("video18", "f1", "positive",
                  {"A": {"det_count": 1, "dice": 0.8, "iou": 0.667,
                         "tp_px": 80, "fp_px": 20, "fn_px": 20},
                   "B": {"det_count": 1, "dice": 0.9, "iou": 0.82,
                         "tp_px": 90, "fp_px": 10, "fn_px": 10}}),
        synth_row("video18", "f2", "positive",
                  {"A": {"det_count": 0, "dice": 0.0, "iou": 0.0,
                         "tp_px": 0, "fp_px": 0, "fn_px": 100,
                         "pred_nonzero": 0, "pred_area": 0},
                   "B": {"det_count": 0, "dice": 0.0, "iou": 0.0,
                         "tp_px": 0, "fp_px": 0, "fn_px": 100,
                         "pred_nonzero": 0, "pred_area": 0}}),
        synth_row("video43", "f3", "negative",
                  {"A": {"det_count": 0, "pred_nonzero": 0, "pred_area": 0,
                         "dice": 1.0, "iou": 1.0, "tp_px": 0, "fp_px": 0,
                         "fn_px": 0},
                   "B": {"det_count": 0, "pred_nonzero": 0, "pred_area": 0,
                         "dice": 1.0, "iou": 1.0, "tp_px": 0, "fp_px": 0,
                         "fn_px": 0}}),
        synth_row("video43", "f4", "negative",
                  {"A": {"det_count": 1, "pred_nonzero": 1, "pred_area": 50,
                         "dice": 0.0, "iou": 0.0, "tp_px": 0, "fp_px": 50,
                         "fn_px": 0},
                   "B": {"det_count": 0, "pred_nonzero": 0, "pred_area": 0,
                         "dice": 1.0, "iou": 1.0, "tp_px": 0, "fp_px": 0,
                         "fn_px": 0}}),
        synth_row("video43", "f5", "negative", status="error"),
    ]
    positives_b = ie.aggregate(rows, "B", "positive")
    assert positives_b["frames"] == 2
    assert positives_b["detection_recall"] == 0.5
    assert positives_b["macro_dice"] == 0.45  # miss counts as 0
    assert positives_b["detected_only_mean_dice"] == 0.9
    # pixel level: 2*90 / (2*90 + 10 + 110)
    assert positives_b["pixel_dice"] == round(180 / 300, 6)
    assert positives_b["pixel_iou"] == round(90 / 210, 6)
    assert "negative_macro_dice_agreement" not in positives_b

    negatives_b = ie.aggregate(rows, "B", "negative")
    assert negatives_b["frames"] == 2  # error row excluded but not counted
    assert negatives_b["false_positive_rate"] == 0.0
    assert negatives_b["negative_macro_dice_agreement"] == 1.0
    negatives_a = ie.aggregate(rows, "A", "negative")
    assert negatives_a["false_positive_rate"] == 0.5
    assert negatives_a["negative_macro_dice_agreement"] == 0.5
    assert "detection_recall" not in negatives_a


def test_aggregate_by_video_and_deltas():
    rows = [
        synth_row("video18", "f1", "positive",
                  {"A": {"det_count": 0, "dice": 0.0, "iou": 0.0,
                         "presence": 0.1, "tp_px": 0, "fp_px": 0, "fn_px": 50},
                   "B": {"det_count": 1, "dice": 0.8, "iou": 0.6,
                         "presence": 0.9, "tp_px": 40, "fp_px": 10,
                         "fn_px": 10}}),
        synth_row("video43", "f2", "negative",
                  {"A": {"pred_nonzero": 1, "dice": 0.0, "presence": 0.7,
                         "tp_px": 0, "fp_px": 10, "fn_px": 0},
                   "B": {"pred_nonzero": 0, "dice": 1.0, "presence": 0.2,
                         "tp_px": 0, "fp_px": 0, "fn_px": 0}}),
    ]
    by_video = ie.aggregate_by_video(rows)
    assert set(by_video) == {"video18", "video43"}
    assert set(by_video["video18"]) == {"A", "B"}
    assert by_video["video18"]["B"]["positives"]["detection_recall"] == 1.0
    assert by_video["video43"]["A"]["negatives"]["false_positive_rate"] == 1.0

    deltas = ie.delta_b_minus_a(rows)
    assert deltas["positives"]["detection_recall"] == 1.0
    assert deltas["positives"]["mean_presence"] == 0.8
    assert deltas["positives"]["macro_dice"] == 0.8
    assert deltas["negatives"]["false_positive_rate"] == -1.0
    assert deltas["negatives"]["negative_macro_dice_agreement"] == 1.0


def test_error_rows_are_recorded_not_silently_dropped():
    row = synth_row("video18", "bad", "positive", status="error")
    row["error"] = "RuntimeError: boom\ntraceback..."
    aggregate = ie.aggregate([row], "A", "positive")
    assert aggregate == {"frames": 0}
    plan = ie.select_visualization_rows([row], worst=1, best=1, cap=10)
    assert plan["selected"] == 0 and plan["keys"] == []


def test_select_visualization_rows_categories_and_cap():
    rows = [
        synth_row("v", "miss", "positive",
                  {"A": {"det_count": 0}, "B": {"det_count": 0}},
                  selection_index=1),
        synth_row("v", "fp", "negative",
                  {"A": {"pred_nonzero": 1}, "B": {"pred_nonzero": 0}},
                  selection_index=2),
        synth_row("v", "worst", "positive", {"B": {"dice": 0.1}},
                  selection_index=3),
        synth_row("v", "best", "positive", {"B": {"dice": 0.99}},
                  selection_index=4),
        synth_row("v", "rep", "positive", selection_index=0),
    ]
    plan = ie.select_visualization_rows(rows, worst=1, best=1, cap=100)
    keys = {f"{k[0]}/{k[2]}" for k in plan["keys"]}
    assert keys == {"v/miss", "v/fp", "v/worst", "v/best", "v/rep"}
    cats = plan["categories"]
    assert "missed_positive" in cats["v/miss"]
    assert "false_positive_negative" in cats["v/fp"]
    assert "lowest_dice_positive" in cats["v/worst"]
    assert "highest_dice_positive" in cats["v/best"]
    assert "representative" in cats["v/rep"]
    capped = ie.select_visualization_rows(rows, worst=1, best=1, cap=2)
    assert capped["selected"] == 2 and capped["truncated"] is True


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("test_interim_eval: ALL TESTS PASSED")
