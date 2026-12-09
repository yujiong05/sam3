"""Checkpoint compatibility tool for BBox-only -> full segmentation models.

The 10-shot recipe trains with ``enable_segmentation=False`` (no mask head),
while evaluation needs the full segmentation model.  This script proves, with
explicit key accounting rather than a silent ``strict=False``, that:

  1. every fine-tuned parameter transfers name+shape-exactly,
  2. the segmentation head keeps its original sam3.pt weights,
  3. the merged state dict loads STRICTLY into a full SAM 3 image model.

Modes:
  report    compare a (simulated or real) fine-tuned checkpoint vs sam3.pt
  simulate  build the box-only model, save an untrained simulated checkpoint
            so the whole path can be validated BEFORE any training happens
  verify    build the full segmentation model and strict-load the merged dict

No training, no gradient, no CUDA, no modification of sam3/ or sam3.pt.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fewshot_common as fc  # noqa: E402

DEFAULT_REFERENCE = fc.PROJECT_ROOT / "checkpoints" / "sam3.pt"


# ---------------------------------------------------------------------------
# Pure state-dict helpers (unit-tested in tests/test_checkpoint.py)
# ---------------------------------------------------------------------------


def load_state_dict_mmap(path: Path) -> dict[str, torch.Tensor]:
    """Load a checkpoint state dict lazily (mmap) to keep host RAM low."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        ckpt = ckpt["model"]
    return ckpt


def detector_state_from_sam3(full_ckpt: dict) -> dict[str, torch.Tensor]:
    """Mirror model_builder._load_checkpoint: strip the 'detector.' prefix.

    Keys not starting with 'detector.' (the video tracker) are dropped - the
    image model never consumes them.
    """
    return {
        k[len("detector."):]: v
        for k, v in full_ckpt.items()
        if k.startswith("detector.")
    }


def _numel(state: dict, keys) -> int:
    return int(sum(state[k].numel() for k in keys))


def compare_state_dicts(reference: dict, fine_tuned: dict) -> dict:
    """Detailed key/shape accounting between full-model and fine-tuned dicts."""
    ref_keys = set(reference)
    ft_keys = set(fine_tuned)
    matched = sorted(ref_keys & ft_keys)
    missing = sorted(ref_keys - ft_keys)             # keep pretrained weights
    unexpected = sorted(ft_keys - ref_keys)          # must stay empty
    mismatched = sorted(
        k for k in matched if tuple(reference[k].shape) != tuple(fine_tuned[k].shape)
    )
    return {
        "reference_keys": len(ref_keys),
        "fine_tuned_keys": len(ft_keys),
        "matched_keys": len(matched),
        "matched_parameters": _numel(reference, matched),
        "missing_in_fine_tuned_keys": len(missing),
        "missing_in_fine_tuned_parameters": _numel(reference, missing),
        "missing_examples": missing[:8],
        "unexpected_keys": len(unexpected),
        "unexpected_examples": unexpected[:8],
        "shape_mismatched_keys": len(mismatched),
        "shape_mismatched_examples": mismatched[:8],
        "transferable_fraction_of_matched_params": (
            _numel(fine_tuned, matched) / _numel(reference, matched)
            if matched else None
        ),
    }


def merge_transfer(base: dict, fine_tuned: dict) -> dict[str, torch.Tensor]:
    """Overlay fine-tuned tensors on the pretrained base, name+shape exact."""
    merged = dict(base)
    transferred = 0
    for key, value in fine_tuned.items():
        if key in base and tuple(base[key].shape) == tuple(value.shape):
            merged[key] = value
            transferred += 1
    if transferred != len(fine_tuned):
        raise ValueError(
            f"Only {transferred}/{len(fine_tuned)} fine-tuned tensors are "
            "transferable; run 'report' mode for the full key accounting."
        )
    return merged


def scan_finiteness(state_dict: dict) -> dict:
    """Count NaN/Inf tensors/elements in a state dict."""
    bad_keys: list[str] = []
    bad_elements = 0
    tensors = 0
    for key, tensor in state_dict.items():
        tensors += 1
        if not torch.isfinite(tensor.float()).all():
            bad_keys.append(key)
            bad_elements += int((~torch.isfinite(tensor.float())).sum())
    return {
        "tensors": tensors,
        "non_finite_tensors": len(bad_keys),
        "non_finite_elements": bad_elements,
        "bad_keys": bad_keys[:20],
    }


def transfer_finetuned_weights(
    model: torch.nn.Module,
    reference_path: Path,
    fine_tuned_path: Path,
) -> dict:
    """Full transfer + accounting for a fine-tuned checkpoint.

    The model must already be the COMPLETE segmentation model initialised
    from ``reference_path`` (sam3.pt).  Fine-tuned tensors are overlaid only
    on exact name+shape matches; everything else keeps its pretrained value.
    Returns the report dict and loads the merged weights STRICTLY.
    """
    detector = detector_state_from_sam3(load_state_dict_mmap(reference_path))
    model_keys = set(model.state_dict())
    base = {k: v for k, v in detector.items() if k in model_keys}
    fine_tuned = load_state_dict_mmap(fine_tuned_path)
    accounting = compare_state_dicts(base, fine_tuned)
    merged = merge_transfer(base, fine_tuned)
    result = model.load_state_dict(merged, strict=True)
    checkpoint = torch.load(
        str(fine_tuned_path), map_location="cpu", weights_only=True, mmap=True
    )
    train_meta = {
        "epoch": checkpoint.get("epoch") if isinstance(checkpoint, dict) else None,
        "steps": checkpoint.get("steps") if isinstance(checkpoint, dict) else None,
    }
    return {
        "reference_checkpoint": reference_path.as_posix(),
        "fine_tuned_checkpoint": fine_tuned_path.as_posix(),
        "accounting": accounting,
        "strict_load": {
            "missing_keys": result.missing_keys,
            "unexpected_keys": result.unexpected_keys,
            "ok": not result.missing_keys and not result.unexpected_keys,
        },
        "finetuned_state_finiteness": scan_finiteness(
            {k: v for k, v in fine_tuned.items()}
        ),
        "model_finiteness_after_transfer": scan_finiteness(model.state_dict()),
        "training_metadata": train_meta,
        "interpretation": {
            "matched": "transferred from the fine-tuned checkpoint",
            "missing_in_fine_tuned": (
                "parameters never trained in the BBox-only run - they keep "
                "their original sam3.pt weights (by design: segmentation head)"
            ),
            "unexpected": "must be 0",
            "shape_mismatched": "must be 0",
        },
    }


# ---------------------------------------------------------------------------
# Model-level verification
# ---------------------------------------------------------------------------


def build_box_only_model() -> torch.nn.Module:
    from sam3.model_builder import build_sam3_image_model

    return build_sam3_image_model(
        checkpoint_path=None,
        load_from_HF=False,
        device="cpu",
        eval_mode=False,
        enable_segmentation=False,
    )


def build_full_model() -> torch.nn.Module:
    from sam3.model_builder import build_sam3_image_model

    return build_sam3_image_model(
        checkpoint_path=None,
        load_from_HF=False,
        device="cpu",
        eval_mode=True,
        enable_segmentation=True,
    )


def load_pretrained_into_box_model(model, reference_path: Path) -> dict:
    """Load the sam3.pt detector weights into the box-only model (mmap)."""
    detector = detector_state_from_sam3(load_state_dict_mmap(reference_path))
    missing, unexpected = model.load_state_dict(detector, strict=False)
    # The box-only model has no segmentation head and does not build the SAM2
    # high-res neck (enable_inst_interactivity=False), so those reference
    # keys are legitimately unused here.
    allowed_unused_prefixes = ("segmentation_head.", "backbone.vision_backbone.sam2_convs.")
    real_unexpected = [
        k for k in unexpected
        if not k.startswith(allowed_unused_prefixes)
    ]
    if missing or real_unexpected:
        raise RuntimeError(
            f"Pretrained load mismatch: missing={missing[:5]}, "
            f"unexpected={real_unexpected[:5]}"
        )
    return {"missing": missing, "unexpected": unexpected}


def cmd_simulate(args) -> int:
    started = time.perf_counter()
    print("Building box-only model (enable_segmentation=False) ...", flush=True)
    model = build_box_only_model()
    load_info = load_pretrained_into_box_model(model, args.reference)
    state = model.state_dict()
    payload = {
        "model": {k: v.clone() for k, v in state.items()},
        "epoch": 0,
        "steps": 0,
        "note": (
            "SIMULATED untrained box-only checkpoint for compatibility "
            "validation only - NOT a fine-tuned model."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"Saved simulated checkpoint: {args.output}")
    print(f"keys={len(payload['model'])} load_info={load_info} "
          f"elapsed={time.perf_counter() - started:.1f}s")
    return 0


def cmd_report(args) -> int:
    reference_full = detector_state_from_sam3(load_state_dict_mmap(args.reference))
    fine_tuned = load_state_dict_mmap(args.fine_tuned)
    report = compare_state_dicts(reference_full, fine_tuned)
    report.update({
        "reference_checkpoint": args.reference.as_posix(),
        "fine_tuned_checkpoint": args.fine_tuned.as_posix(),
        "interpretation": {
            "matched": "transferred from the fine-tuned model",
            "missing_in_fine_tuned": (
                "expected ONLY for the segmentation head - those parameters "
                "keep their original sam3.pt weights"
            ),
            "unexpected": "must be 0 for a valid transfer",
            "shape_mismatched": "must be 0 for a valid transfer",
        },
    })
    fc.write_json(args.out, report)
    print(f"Wrote report: {args.out}")
    for key in (
        "reference_keys", "fine_tuned_keys", "matched_keys", "matched_parameters",
        "missing_in_fine_tuned_keys", "missing_in_fine_tuned_parameters",
        "unexpected_keys", "shape_mismatched_keys",
    ):
        print(f"  {key}: {report[key]}")
    return 0


def cmd_verify(args) -> int:
    started = time.perf_counter()
    print(f"Building full segmentation model (enable_segmentation=True) ...", flush=True)
    model = build_full_model()
    # The full image model does not build the SAM2 high-res neck unless
    # interactive prompting is enabled; restrict the base to the model's own
    # parameter set so the strict load below is exact.
    detector = detector_state_from_sam3(load_state_dict_mmap(args.reference))
    model_keys = set(model.state_dict())
    base = {k: v for k, v in detector.items() if k in model_keys}
    fine_tuned = load_state_dict_mmap(args.fine_tuned)
    merged = merge_transfer(base, fine_tuned)
    result = model.load_state_dict(merged, strict=True)
    print(f"strict load OK: missing={result.missing_keys}, "
          f"unexpected={result.unexpected_keys}")
    seg_keys = [k for k in model.state_dict() if k.startswith("segmentation_head.")]
    same = all(
        torch.equal(model.state_dict()[k], base[k]) for k in seg_keys if k in base
    )
    print(f"segmentation_head keys: {len(seg_keys)}, unchanged from sam3.pt: {same}")
    assert same, "segmentation head must remain pretrained"
    fc.write_json(args.out, {
        "status": "OK",
        "strict_load": True,
        "segmentation_head_keys": len(seg_keys),
        "segmentation_head_pretrained": True,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    })
    print(f"Wrote: {args.out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["report", "simulate", "verify"])
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--fine-tuned", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None, help="simulate target")
    parser.add_argument("--out", type=Path, default=None, help="report json path")
    args = parser.parse_args()

    if args.mode == "simulate":
        if args.output is None:
            args.output = (fc.OUTPUTS_DIR / "seed300" / "diagnostics"
                           / "simulated_box_only_checkpoint.pt")
        return cmd_simulate(args)
    if args.fine_tuned is None:
        parser.error(f"--fine-tuned is required for mode={args.mode}")
    if args.out is None:
        args.out = (fc.OUTPUTS_DIR / "seed300" / "diagnostics"
                    / f"checkpoint_{args.mode}.json")
    return {"report": cmd_report, "verify": cmd_verify}[args.mode](args)


if __name__ == "__main__":
    raise SystemExit(main())
