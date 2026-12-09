"""Stage 5 audit: ACTUAL trainable-parameter accounting for the train config.

The official ODinW config carries `scratch.freeze_text_tower` /
`scratch.freeze_image_tower` keys, but NO code in sam3/ reads them (verified
by grep).  This script therefore instantiates the real training-mode model
(``eval_mode=False``, ``enable_segmentation=False``) and measures
``requires_grad`` directly.  CPU only - no forward, no backward, no CUDA.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fewshot_common as fc  # noqa: E402
from inspect_checkpoint import build_box_only_model, load_pretrained_into_box_model  # noqa: E402


def module_summary(model: torch.nn.Module) -> list[dict]:
    totals: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "trainable": 0})
    for name, param in model.named_parameters():
        top = name.split(".")[0]
        totals[top]["total"] += param.numel()
        if param.requires_grad:
            totals[top]["trainable"] += param.numel()
    rows = []
    for top in sorted(totals):
        row = totals[top]
        rows.append({
            "module": top,
            "parameters": row["total"],
            "trainable_parameters": row["trainable"],
            "frozen_parameters": row["total"] - row["trainable"],
            "trainable_fraction": round(row["trainable"] / row["total"], 6)
            if row["total"] else 0.0,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path,
                        default=fc.PROJECT_ROOT / "checkpoints" / "sam3.pt")
    parser.add_argument("--skip-pretrained-load", action="store_true",
                        help="count parameters only; do not load weights")
    parser.add_argument("--out", type=Path,
                        default=fc.OUTPUTS_DIR / "seed300" / "diagnostics" / "trainability_audit.json")
    args = parser.parse_args()

    started = time.perf_counter()
    print("Building train-mode box-only model (eval_mode=False) ...", flush=True)
    model = build_box_only_model()
    load_info = None
    if not args.skip_pretrained_load:
        load_info = load_pretrained_into_box_model(model, args.reference)

    rows = module_summary(model)
    total = sum(r["parameters"] for r in rows)
    trainable = sum(r["trainable_parameters"] for r in rows)
    frozen = total - trainable
    tensors_total = sum(1 for _ in model.parameters())
    tensors_trainable = sum(1 for p in model.parameters() if p.requires_grad)

    summary = {
        "model": "build_sam3_image_model(eval_mode=False, enable_segmentation=False)",
        "pretrained_load": {
            "loaded_from": None if args.skip_pretrained_load
            else args.reference.as_posix(),
            "missing_keys": len(load_info["missing"]) if load_info else None,
            "unused_reference_keys": len(load_info["unexpected"]) if load_info else None,
            "unused_reference_note": (
                "segmentation head (not built in box-only mode) + SAM2 "
                "high-res neck (enable_inst_interactivity=False)"
            ),
        },
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": frozen,
        "total_parameter_tensors": tensors_total,
        "trainable_parameter_tensors": tensors_trainable,
        "trainable_fraction": round(trainable / total, 6) if total else None,
        "per_top_level_module": rows,
        "config_freeze_fields_are_dead_code": (
            "scratch.freeze_text_tower / scratch.freeze_image_tower appear in "
            "the official ODinW YAML but are not referenced by any sam3/ code"
        ),
        "consequence": (
            "This recipe is FULL fine-tuning of the detector (vision+text+"
            "transformer): all box-only parameters receive gradients. Memory "
            "planning on a 24GB GPU must account for AdamW states + BF16 "
            "activations of ~839M trainable parameters."
        ),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    fc.write_json(args.out, summary)
    print(f"total={total:,} trainable={trainable:,} frozen={frozen:,} "
          f"({summary['trainable_fraction']:.2%} trainable)")
    for row in rows:
        print(f"  {row['module']:<28} {row['parameters']:>12,} "
              f"trainable={row['trainable_parameters']:>12,}")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
