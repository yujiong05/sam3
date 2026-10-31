"""Small-scale diagnosis for all-zero Kvasir-SEG SAM 3 detections.

This script never opens ground-truth masks and does not resume or overwrite the
formal evaluation. It reports raw query scores, the global presence score, and
official processor counts at several confidence thresholds.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPRODUCTION_DIR = PROJECT_ROOT / "kvasir_seg_reproduction"
DEFAULT_DATASET = PROJECT_ROOT / "kvasir-seg"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "sam3.pt"
DEFAULT_CONTROL_IMAGE = EXPERIMENTS_DIR / "multiDog.png"
DEFAULT_OUTPUT_ROOT = REPRODUCTION_DIR / "outputs" / "kvasir_seg_diagnostics"

if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))
if str(REPRODUCTION_DIR) not in sys.path:
    sys.path.insert(0, str(REPRODUCTION_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sam3_experiment_utils import (  # noqa: E402
    gpu_snapshot,
    load_local_sam3,
    require_cuda,
    reset_gpu_peak,
    synchronize,
)
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402
from eval_kvasir_seg import discover_kvasir_pairs  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose zero detections without using GT as model input."
    )
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_ROOT / time.strftime("%Y%m%d_%H%M%S")),
    )
    parser.add_argument("--sample-count", type=int, default=4)
    parser.add_argument("--sample-seed", type=int, default=20261030)
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=["polyp", "colorectal polyp", "colon polyp", "lesion"],
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.5, 0.1, 0.01],
    )
    parser.add_argument(
        "--control-image",
        default=str(DEFAULT_CONTROL_IMAGE),
        help="Known positive-control image; use an empty string to disable",
    )
    parser.add_argument("--control-prompt", default="dog")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)
    if not 3 <= args.sample_count <= 5:
        parser.error("--sample-count must be between 3 and 5")
    if args.sample_seed < 0:
        parser.error("--sample-seed must be non-negative")
    if not args.prompts:
        parser.error("At least one --prompts value is required")
    if not args.thresholds:
        parser.error("At least one --thresholds value is required")
    if any(not 0.0 < threshold < 1.0 for threshold in args.thresholds):
        parser.error("All thresholds must be strictly between 0 and 1")
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    return args


def resolve_path(path_text: str) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def tensor_statistics(value: torch.Tensor) -> dict[str, Any]:
    value = value.detach().float().flatten()
    if value.numel() == 0:
        return {"count": 0, "min": None, "max": None, "mean": None}
    return {
        "count": int(value.numel()),
        "min": round(float(value.min()), 9),
        "max": round(float(value.max()), 9),
        "mean": round(float(value.mean()), 9),
    }


def raw_score_summary(
    raw_output: dict[str, torch.Tensor], thresholds: Sequence[float], top_k: int
) -> dict[str, Any]:
    """Summarize SAM 3 scores before Sam3Processor confidence filtering."""
    base_scores = torch.sigmoid(raw_output["pred_logits"].float()).squeeze()
    presence_dec = torch.sigmoid(raw_output["presence_logit_dec"].float()).reshape(())
    presence_raw = raw_output.get("presence_logit")
    presence_all = (
        torch.sigmoid(presence_raw.float())
        if presence_raw is not None
        else presence_dec.reshape(1)
    )
    joint_scores = base_scores * presence_dec

    base_flat = base_scores.flatten()
    joint_flat = joint_scores.flatten()
    top = torch.topk(joint_flat, min(top_k, joint_flat.numel()))
    boxes = raw_output["pred_boxes"].float().reshape(-1, 4)
    top_candidates: list[dict[str, Any]] = []
    for rank, (score, index) in enumerate(zip(top.values, top.indices), start=1):
        top_candidates.append(
            {
                "rank": rank,
                "query_index": int(index.item()),
                "joint_score": round(float(score.item()), 9),
                "base_query_score": round(float(base_flat[index].item()), 9),
                "presence_score": round(float(presence_dec.item()), 9),
                "box_cxcywh_normalized": [
                    round(float(value), 9) for value in boxes[index].tolist()
                ],
            }
        )
    return {
        "query_count": int(base_flat.numel()),
        "pred_logits_shape": list(raw_output["pred_logits"].shape),
        "presence_logit_dec_shape": list(raw_output["presence_logit_dec"].shape),
        "base_query_score": tensor_statistics(base_flat),
        "presence_logit_dec_score": tensor_statistics(
            presence_dec.reshape(1)
        ),
        "presence_logit_score": tensor_statistics(presence_all),
        "presence_logit_available": presence_raw is not None,
        "joint_score": tensor_statistics(joint_flat),
        "thresholds": {
            str(threshold): int(torch.count_nonzero(joint_flat > threshold).item())
            for threshold in thresholds
        },
        f"top_{len(top_candidates)}_joint_candidates": top_candidates,
    }


def official_processor_counts(
    processor: Sam3Processor,
    state: dict[str, Any],
    prompt: str,
    thresholds: Sequence[float],
    device: torch.device,
) -> dict[str, int]:
    """Run the official processor threshold path and return kept instance counts."""
    counts: dict[str, int] = {}
    with torch.inference_mode(), torch.autocast(
        device_type="cuda", dtype=torch.bfloat16
    ):
        processor.confidence_threshold = thresholds[0]
        state = processor.set_text_prompt(state=state, prompt=prompt)
        synchronize(device)
        counts[str(thresholds[0])] = int(len(state["scores"]))
        for threshold in thresholds[1:]:
            state = processor.set_confidence_threshold(
                threshold, state=state
            )
            synchronize(device)
            counts[str(threshold)] = int(len(state["scores"]))
    return counts


def diagnose_case(
    processor: Sam3Processor,
    model: torch.nn.Module,
    device: torch.device,
    image_path: Path,
    prompts: Sequence[str],
    thresholds: Sequence[float],
    top_k: int,
) -> dict[str, Any]:
    image = Image.open(image_path).convert("RGB")
    with torch.inference_mode(), torch.autocast(
        device_type="cuda", dtype=torch.bfloat16
    ):
        state = processor.set_image(image)
    results: dict[str, Any] = {
        "image": str(image_path),
        "image_size_xywh": list(image.size),
        "prompts": {},
    }
    for prompt in prompts:
        started = time.perf_counter()
        official_counts = official_processor_counts(
            processor, state, prompt, thresholds, device
        )
        with torch.inference_mode(), torch.autocast(
            device_type="cuda", dtype=torch.bfloat16
        ):
            raw_output = model.forward_grounding(
                backbone_out=state["backbone_out"],
                find_input=processor.find_stage,
                geometric_prompt=state["geometric_prompt"],
                find_target=None,
            )
        synchronize(device)
        results["prompts"][prompt] = {
            "official_processor_instance_counts": official_counts,
            "raw_scores": raw_score_summary(raw_output, thresholds, top_k),
            "diagnostic_seconds": round(time.perf_counter() - started, 6),
        }
    return results


def aggregate_by_prompt(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    prompts = cases[0]["prompts"].keys() if cases else []
    summary: dict[str, Any] = {}
    for prompt in prompts:
        max_joint = []
        max_base = []
        presence = []
        for case in cases:
            scores = case["prompts"][prompt]["raw_scores"]
            max_joint.append(scores["joint_score"]["max"])
            max_base.append(scores["base_query_score"]["max"])
            presence.append(scores["presence_logit_dec_score"]["max"])
        summary[prompt] = {
            "case_count": len(cases),
            "max_joint_score_over_cases": round(max(max_joint), 9),
            "max_base_query_score_over_cases": round(max(max_base), 9),
            "min_presence_score_over_cases": round(min(presence), 9),
            "max_presence_score_over_cases": round(max(presence), 9),
        }
    return summary


def run(args: argparse.Namespace) -> Path:
    dataset_root = resolve_path(args.dataset_root)
    checkpoint = resolve_path(args.checkpoint)
    output_dir = resolve_path(args.output_dir)
    if output_dir is None or dataset_root is None or checkpoint is None:
        raise ValueError("Dataset, checkpoint, and output paths are required")
    output_dir.mkdir(parents=True, exist_ok=False)

    dataset = discover_kvasir_pairs(dataset_root)
    random_generator = random.Random(args.sample_seed)
    selected = random_generator.sample(
        sorted(dataset.pairs), k=min(args.sample_count, len(dataset.pairs))
    )
    selected_images = [(stem, image_path) for stem, image_path, _ in selected]

    device = require_cuda()
    reset_gpu_peak(device)
    print("Loading SAM 3 once for diagnostics...")
    synchronize(device)
    model_load_started = time.perf_counter()
    model, model_load_seconds = load_local_sam3(checkpoint, device)
    processor = Sam3Processor(
        model,
        device=str(device),
        confidence_threshold=args.thresholds[0],
    )
    synchronize(device)

    invocation_started = time.perf_counter()
    cases: list[dict[str, Any]] = []
    for stem, image_path in selected_images:
        print(f"Diagnosing {stem} with prompts={args.prompts!r}...")
        case = diagnose_case(
            processor,
            model,
            device,
            image_path,
            args.prompts,
            args.thresholds,
            args.top_k,
        )
        case["stem"] = stem
        cases.append(case)

    control_image = resolve_path(args.control_image)
    control_case: dict[str, Any] | None = None
    if control_image is not None and control_image.is_file():
        print(f"Diagnosing positive control {control_image.name}...")
        control_case = diagnose_case(
            processor,
            model,
            device,
            control_image,
            [args.control_prompt],
            args.thresholds,
            args.top_k,
        )
    synchronize(device)
    gpu = gpu_snapshot(device)

    payload = {
        "experiment": "kvasir_seg_zero_detection_diagnosis",
        "ground_truth_used_as_model_input": False,
        "ground_truth_files_opened": 0,
        "configuration": {
            "dataset_root": str(dataset_root),
            "checkpoint": str(checkpoint),
            "sample_seed": args.sample_seed,
            "sample_count": len(selected_images),
            "selected_stems": [stem for stem, _ in selected_images],
            "prompts": args.prompts,
            "thresholds": args.thresholds,
            "control_image": str(control_image) if control_image else None,
            "control_prompt": args.control_prompt,
            "batch_size": 1,
            "dtype": "bfloat16 autocast",
        },
        "runtime": {
            "model_load_seconds": round(model_load_seconds, 6),
            "diagnostic_wall_seconds": round(
                time.perf_counter() - invocation_started, 6
            ),
            "gpu": {key: round(value, 6) for key, value in gpu.items()},
        },
        "kvasir_cases": cases,
        "prompt_aggregate": aggregate_by_prompt(cases),
        "positive_control": control_case,
    }
    output_path = output_dir / "diagnostics.json"
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("\nPrompt aggregate")
    for prompt, summary in payload["prompt_aggregate"].items():
        print(
            f"  {prompt:20s} max_joint={summary['max_joint_score_over_cases']:.9f} "
            f"max_base={summary['max_base_query_score_over_cases']:.9f} "
            f"presence_range=[{summary['min_presence_score_over_cases']:.9f}, "
            f"{summary['max_presence_score_over_cases']:.9f}]"
        )
    if control_case:
        prompt_summary = control_case["prompts"][args.control_prompt]
        print(
            "Positive control counts:",
            prompt_summary["official_processor_instance_counts"],
        )
    print(f"Diagnostic JSON: {output_path}")
    return output_dir


def main() -> int:
    args = parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
