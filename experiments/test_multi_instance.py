"""Text-guided multi-instance segmentation with a local SAM 3 checkpoint.

Example:
    .\\.venv\\Scripts\\python.exe experiments\\test_multi_instance.py ^
        --image experiments/multiDog.png --text-prompt dog
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch

from sam3_experiment_utils import (
    DEFAULT_CHECKPOINT,
    PROJECT_ROOT,
    create_run_dir,
    ensure_project_on_sys_path,
    extract_results,
    gpu_snapshot,
    is_cuda_oom,
    load_local_sam3,
    load_rgb_image,
    report_cuda_oom,
    require_cuda,
    reset_gpu_peak,
    resolve_input_path,
    result_instances,
    save_mask_files,
    synchronize,
    timed_cuda_call,
    visualize_instances,
    write_json,
)


ensure_project_on_sys_path()
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402


EXPERIMENT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect and segment every instance matching one text prompt."
    )
    parser.add_argument(
        "--image",
        default=str(EXPERIMENT_DIR / "multiDog.png"),
        help="Input RGB image (default: experiments/multiDog.png)",
    )
    parser.add_argument(
        "--text-prompt",
        default="dog",
        help="Natural-language object prompt (default: dog)",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help=f"Local SAM 3 checkpoint (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Processor confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--output-root",
        default=str(EXPERIMENT_DIR / "outputs" / "multi_instance"),
        help="Output category directory (a timestamped run is created inside)",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.45,
        help="Mask overlay opacity in [0, 1] (default: 0.45)",
    )
    args = parser.parse_args()
    if not 0.0 < args.confidence_threshold < 1.0:
        parser.error("--confidence-threshold must be strictly between 0 and 1")
    if not 0.0 <= args.overlay_alpha <= 1.0:
        parser.error("--overlay-alpha must be between 0 and 1")
    return args


def run_experiment(args: argparse.Namespace) -> Path:
    device = require_cuda()
    image_path = resolve_input_path(args.image)
    checkpoint_path = resolve_input_path(args.checkpoint)
    image = load_rgb_image(image_path)

    output_root = (
        Path(args.output_root).expanduser().resolve()
        if Path(args.output_root).is_absolute()
        else (PROJECT_ROOT / args.output_root).resolve()
    )
    run_dir = create_run_dir(output_root, image_path)

    print("Loading SAM 3 from local checkpoint...")
    model, model_load_seconds = load_local_sam3(checkpoint_path, device)
    processor = Sam3Processor(
        model,
        device=str(device),
        confidence_threshold=args.confidence_threshold,
    )

    print(f"Running batch-size-1 text inference for prompt {args.text_prompt!r}...")
    reset_gpu_peak(device)
    total_started = time.perf_counter()
    with torch.inference_mode(), torch.autocast(
        device_type="cuda", dtype=torch.bfloat16
    ):
        state, image_seconds = timed_cuda_call(
            lambda: processor.set_image(image), device
        )
        state, text_seconds = timed_cuda_call(
            lambda: processor.set_text_prompt(
                state=state, prompt=args.text_prompt
            ),
            device,
        )
    synchronize(device)
    total_inference_seconds = time.perf_counter() - total_started
    runtime = gpu_snapshot(device)

    masks, boxes, scores = extract_results(state)
    mask_paths = save_mask_files(masks, run_dir, "text")
    instances = result_instances(masks, boxes, scores, mask_paths)
    visualization_path = run_dir / "visualization.png"
    visualize_instances(
        image,
        instances,
        visualization_path,
        title=f"Text: {args.text_prompt}",
        overlay_alpha=args.overlay_alpha,
    )

    payload: dict[str, Any] = {
        "experiment": "multi_instance_text_prompt",
        "source": {
            "image": str(image_path),
            "image_size_xywh": list(image.size),
            "text_prompt": args.text_prompt,
        },
        "model": {
            "checkpoint": str(checkpoint_path),
            "loaded_from_hugging_face": False,
            "compile": False,
            "batch_size": 1,
            "resolution": processor.resolution,
            "confidence_threshold": args.confidence_threshold,
        },
        "runtime": {
            "device": str(device),
            "dtype": "bfloat16 autocast",
            "model_load_seconds": round(model_load_seconds, 6),
            "image_encoding_seconds": round(image_seconds, 6),
            "text_prompt_and_grounding_seconds": round(text_seconds, 6),
            "total_inference_seconds": round(total_inference_seconds, 6),
            **{key: round(value, 6) for key, value in runtime.items()},
        },
        "instance_count": len(instances),
        "instances": instances,
    }
    write_json(run_dir / "predictions.json", payload)
    print(f"Detected {len(instances)} instance(s).")
    for instance in instances:
        print(
            f"  #{instance['instance_id']}: score={instance['score']:.4f}, "
            f"bbox_xyxy={instance['bbox_xyxy']}, area={instance['mask_area_pixels']}px"
        )
    print(f"Run directory: {run_dir}")
    print(f"Visualization: {visualization_path}")
    print(f"JSON: {run_dir / 'predictions.json'}")
    return run_dir


def main() -> int:
    args = parse_args()
    try:
        run_experiment(args)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
        if is_cuda_oom(error):
            report_cuda_oom(error)
            return 2
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
