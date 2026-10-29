"""Compare text prompts with positive and negative SAM 3 exemplar boxes.

This uses the image-level geometric/exemplar prompt API demonstrated in
``examples/sam3_image_predictor_example.ipynb``. It is not SAM 1-style
instance-interactive segmentation and does not enable ``inst_interactivity``.

Example:
    .\\.venv\\Scripts\\python.exe experiments\\test_exemplar.py ^
        --image assets/images/test_image.jpg --expected-size 1280x720 ^
        --text-prompt shoe --positive-box 362,610,61,43 ^
        --negative-box 382,516,58,57
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch

from sam3_experiment_utils import (
    DEFAULT_CHECKPOINT,
    PROJECT_ROOT,
    box_xywh_to_normalized_cxcywh,
    create_run_dir,
    draw_prompt_boxes,
    ensure_project_on_sys_path,
    extract_results,
    greedy_match_boxes,
    gpu_snapshot,
    is_cuda_oom,
    load_local_sam3,
    load_rgb_image,
    parse_xywh_box,
    report_cuda_oom,
    require_cuda,
    reset_gpu_peak,
    resolve_input_path,
    result_instances,
    save_mask_files,
    summarize_instances,
    synchronize,
    timed_cuda_call,
    validate_boxes_in_image,
    visualize_instances,
    write_json,
)


ensure_project_on_sys_path()
from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE = PROJECT_ROOT / "assets" / "images" / "test_image.jpg"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare text-only, text+positive, and text+positive+negative prompts."
    )
    parser.add_argument(
        "--image",
        default=str(DEFAULT_IMAGE),
        help="Input RGB image (default: the official test_image.jpg)",
    )
    parser.add_argument(
        "--text-prompt",
        default="shoe",
        help="Natural-language object prompt (default: shoe)",
    )
    parser.add_argument(
        "--expected-size",
        type=parse_expected_size,
        metavar="WIDTHxHEIGHT",
        help="Fail unless the source image has exactly this size, e.g. 1280x720",
    )
    parser.add_argument(
        "--positive-box",
        action="append",
        type=parse_xywh_box,
        metavar="X,Y,W,H",
        help="Positive exemplar box in pixel XYWH format; repeat for multiple boxes",
    )
    parser.add_argument(
        "--negative-box",
        action="append",
        type=parse_xywh_box,
        metavar="X,Y,W,H",
        help="Negative exemplar box in pixel XYWH format; repeat for multiple boxes",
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
        default=str(EXPERIMENT_DIR / "outputs" / "exemplar"),
        help="Output category directory (a timestamped run is created inside)",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.45,
        help="Mask overlay opacity in [0, 1] (default: 0.45)",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.5,
        help="IoU threshold for descriptive cross-prompt matching (default: 0.5)",
    )
    args = parser.parse_args()

    # Defaults are the two official notebook exemplars. Explicit flags replace,
    # rather than append to, these defaults.
    if args.positive_box is None:
        args.positive_box = [parse_xywh_box("480,290,110,360")]
    if args.negative_box is None:
        args.negative_box = [parse_xywh_box("370,280,115,375")]
    if not args.positive_box:
        parser.error("At least one --positive-box is required")
    if not args.negative_box:
        parser.error(
            "At least one --negative-box is required for the three-way comparison"
        )
    if not 0.0 < args.confidence_threshold < 1.0:
        parser.error("--confidence-threshold must be strictly between 0 and 1")
    if not 0.0 <= args.overlay_alpha <= 1.0:
        parser.error("--overlay-alpha must be between 0 and 1")
    if not 0.0 < args.iou_threshold <= 1.0:
        parser.error("--iou-threshold must be in (0, 1]")
    return args


def resolve_output_root(output_root: str) -> Path:
    path = Path(output_root).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def parse_expected_size(value: str) -> tuple[int, int]:
    """Parse an exact ``WIDTHxHEIGHT`` image-size assertion."""
    parts = value.lower().replace("×", "x").split("x")
    if len(parts) != 2:
        raise ValueError(
            f"Expected WIDTHxHEIGHT, for example 1280x720, but got {value!r}"
        )
    try:
        width, height = (int(part) for part in parts)
    except ValueError as error:
        raise ValueError(
            f"Image width and height must be integers: {value!r}"
        ) from error
    if width <= 0 or height <= 0:
        raise ValueError(
            f"Image width and height must be positive: {value!r}"
        )
    return width, height


def validate_expected_image_size(
    image_size: tuple[int, int], expected_size: tuple[int, int]
) -> None:
    """Assert the source image size before converting any box coordinates."""
    if image_size != expected_size:
        expected_width, expected_height = expected_size
        actual_width, actual_height = image_size
        raise ValueError(
            "Image size check failed: expected "
            f"{expected_width}x{expected_height}, got "
            f"{actual_width}x{actual_height}"
        )


def save_prompt_preview(
    image,
    output_path: Path,
    *,
    positive_boxes: list[tuple[float, float, float, float]],
    negative_boxes: list[tuple[float, float, float, float]],
) -> None:
    """Save a standalone green-positive/red-negative prompt-box preview."""
    preview = draw_prompt_boxes(image, positive_boxes, negative_boxes)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview.save(output_path)


def detail_set_changes(
    previous: list[dict[str, Any]],
    current: list[dict[str, Any]],
    matching: dict[str, Any],
) -> dict[str, Any]:
    """Attach full instance records to added and removed ID lists."""
    previous_by_id = {instance["instance_id"]: instance for instance in previous}
    current_by_id = {instance["instance_id"]: instance for instance in current}
    added = [
        dict(current_by_id[instance_id])
        for instance_id in matching["added_instance_ids"]
    ]
    removed = [
        dict(previous_by_id[instance_id])
        for instance_id in matching["removed_instance_ids"]
    ]
    return {
        "added_count": len(added),
        "removed_count": len(removed),
        "added": added,
        "removed": removed,
    }


def run_group(
    processor: Sam3Processor,
    device: torch.device,
    image,
    image_size: tuple[int, int],
    args: argparse.Namespace,
    run_dir: Path,
    *,
    group_name: str,
    title: str,
    positive_boxes: list[tuple[float, float, float, float]],
    negative_boxes: list[tuple[float, float, float, float]],
) -> dict[str, Any]:
    """Run one prompt configuration using a brand-new inference state."""
    print(f"Running {group_name}...")

    positive_api_boxes = [
        box_xywh_to_normalized_cxcywh(box, image_size) for box in positive_boxes
    ]
    negative_api_boxes = [
        box_xywh_to_normalized_cxcywh(box, image_size) for box in negative_boxes
    ]

    reset_gpu_peak(device)
    total_started = time.perf_counter()
    geometric_seconds = 0.0
    with torch.inference_mode(), torch.autocast(
        device_type="cuda", dtype=torch.bfloat16
    ):
        # A fresh state is created for every group. No reset or reuse is needed,
        # and prompts from the preceding group cannot accumulate.
        state, image_seconds = timed_cuda_call(
            lambda: processor.set_image(image), device
        )
        state, text_seconds = timed_cuda_call(
            lambda: processor.set_text_prompt(state=state, prompt=args.text_prompt),
            device,
        )
        for api_box in positive_api_boxes:
            state, elapsed = timed_cuda_call(
                lambda box=api_box: processor.add_geometric_prompt(
                    state=state, box=box, label=True
                ),
                device,
            )
            geometric_seconds += elapsed
        for api_box in negative_api_boxes:
            state, elapsed = timed_cuda_call(
                lambda box=api_box: processor.add_geometric_prompt(
                    state=state, box=box, label=False
                ),
                device,
            )
            geometric_seconds += elapsed

    synchronize(device)
    total_inference_seconds = time.perf_counter() - total_started
    runtime = gpu_snapshot(device)
    masks, boxes, scores = extract_results(state)
    del state
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mask_paths = save_mask_files(masks, run_dir, group_name)
    instances = result_instances(masks, boxes, scores, mask_paths)
    visualization_path = run_dir / f"{group_name}.png"
    visualize_instances(
        image,
        instances,
        visualization_path,
        title=title,
        positive_boxes=positive_boxes,
        negative_boxes=negative_boxes,
        overlay_alpha=args.overlay_alpha,
    )

    payload: dict[str, Any] = {
        "experiment": "exemplar_box_prompt",
        "group": group_name,
        "source": {
            "image": str(resolve_input_path(args.image)),
            "image_size_xywh": list(image_size),
            "text_prompt": args.text_prompt,
        },
        "prompt": {
            "positive_boxes_pixel_xywh": [list(box) for box in positive_boxes],
            "negative_boxes_pixel_xywh": [list(box) for box in negative_boxes],
            "positive_boxes_api_normalized_cxcywh": positive_api_boxes,
            "negative_boxes_api_normalized_cxcywh": negative_api_boxes,
            "api": "Sam3Processor.add_geometric_prompt(box, label, state)",
        },
        "model": {
            "checkpoint": str(resolve_input_path(args.checkpoint)),
            "loaded_from_hugging_face": False,
            "compile": False,
            "batch_size": 1,
            "resolution": processor.resolution,
            "confidence_threshold": args.confidence_threshold,
            "instance_interactivity_enabled": False,
        },
        "runtime": {
            "device": str(device),
            "dtype": "bfloat16 autocast",
            "independent_state_per_group": True,
            "image_encoding_seconds": round(image_seconds, 6),
            "text_prompt_and_grounding_seconds": round(text_seconds, 6),
            "geometric_prompts_and_grounding_seconds": round(
                geometric_seconds, 6
            ),
            "total_inference_seconds": round(total_inference_seconds, 6),
            **{key: round(value, 6) for key, value in runtime.items()},
        },
        "instance_count": len(instances),
        "instances": instances,
    }
    write_json(run_dir / f"{group_name}.json", payload)
    print(f"  {len(instances)} instance(s); JSON and masks saved.")
    return {
        "group": group_name,
        "instances": instances,
        "runtime": payload["runtime"],
        "visualization": visualization_path.name,
        "json": f"{group_name}.json",
    }


def run_experiment(args: argparse.Namespace) -> Path:
    device = require_cuda()
    image_path = resolve_input_path(args.image)
    checkpoint_path = resolve_input_path(args.checkpoint)
    image = load_rgb_image(image_path)
    image_size = image.size
    if args.expected_size is not None:
        validate_expected_image_size(image_size, args.expected_size)
        print(
            f"Image size check: PASS ({image_size[0]}x{image_size[1]})"
        )
    validate_boxes_in_image(args.positive_box, image_size, "positive box")
    validate_boxes_in_image(args.negative_box, image_size, "negative box")

    run_dir = create_run_dir(
        resolve_output_root(args.output_root), image_path
    )
    prompt_preview_path = run_dir / "prompt_boxes.png"
    save_prompt_preview(
        image,
        prompt_preview_path,
        positive_boxes=args.positive_box,
        negative_boxes=args.negative_box,
    )
    print(f"Saved prompt-box preview: {prompt_preview_path}")

    print("Loading SAM 3 from local checkpoint...")
    model, model_load_seconds = load_local_sam3(checkpoint_path, device)
    processor = Sam3Processor(
        model,
        device=str(device),
        confidence_threshold=args.confidence_threshold,
    )

    groups: dict[str, dict[str, Any]] = {}
    groups["text_only"] = run_group(
        processor,
        device,
        image,
        image_size,
        args,
        run_dir,
        group_name="text_only",
        title=f"Text only: {args.text_prompt}",
        positive_boxes=[],
        negative_boxes=[],
    )
    groups["text_positive"] = run_group(
        processor,
        device,
        image,
        image_size,
        args,
        run_dir,
        group_name="text_positive",
        title=f"Text + positive exemplar: {args.text_prompt}",
        positive_boxes=args.positive_box,
        negative_boxes=[],
    )
    groups["text_positive_negative"] = run_group(
        processor,
        device,
        image,
        image_size,
        args,
        run_dir,
        group_name="text_positive_negative",
        title=f"Text + positive/negative exemplars: {args.text_prompt}",
        positive_boxes=args.positive_box,
        negative_boxes=args.negative_box,
    )

    comparison_inputs = {
        "text_only_to_text_positive": (
            groups["text_only"]["instances"],
            groups["text_positive"]["instances"],
        ),
        "text_positive_to_text_positive_negative": (
            groups["text_positive"]["instances"],
            groups["text_positive_negative"]["instances"],
        ),
    }
    comparisons = {
        name: greedy_match_boxes(
            previous, current, iou_threshold=args.iou_threshold
        )
        for name, (previous, current) in comparison_inputs.items()
    }
    for name, (previous, current) in comparison_inputs.items():
        details = detail_set_changes(previous, current, comparisons[name])
        comparisons[name]["added_instances"] = details["added"]
        comparisons[name]["removed_instances"] = details["removed"]
        comparisons[name]["added_count"] = details["added_count"]
        comparisons[name]["removed_count"] = details["removed_count"]
    summary = {
        "experiment": "exemplar_box_prompt_comparison",
        "source": {
            "image": str(image_path),
            "image_size_xywh": list(image_size),
            "expected_size_xywh": (
                list(args.expected_size) if args.expected_size is not None else None
            ),
            "text_prompt": args.text_prompt,
        },
        "model": {
            "checkpoint": str(checkpoint_path),
            "loaded_from_hugging_face": False,
            "batch_size": 1,
            "resolution": processor.resolution,
            "model_load_seconds": round(model_load_seconds, 6),
        },
        "group_summaries": {
            name: {
                **summarize_instances(group["instances"]),
                "visualization": group["visualization"],
                "json": group["json"],
            }
            for name, group in groups.items()
        },
        "object_set_analysis": {
            "matching_method": (
                "greedy bbox XYXY IoU matching; descriptive only, not an official ID"
            ),
            "iou_threshold": args.iou_threshold,
            **comparisons,
            "interpretation": {
                "added_by_positive": comparisons[
                    "text_only_to_text_positive"
                ]["added_instances"],
                "removed_by_positive": comparisons[
                    "text_only_to_text_positive"
                ]["removed_instances"],
                "added_by_negative": comparisons[
                    "text_positive_to_text_positive_negative"
                ]["added_instances"],
                "removed_by_negative": comparisons[
                    "text_positive_to_text_positive_negative"
                ]["removed_instances"],
            },
        },
        "artifacts": {
            "prompt_boxes_preview": prompt_preview_path.name,
        },
    }
    write_json(run_dir / "summary.json", summary)

    print("\nPrompt-set summary")
    for name, group in groups.items():
        stats = summarize_instances(group["instances"])
        print(
            f"  {name:24s} count={stats['count']} "
            f"scores=[{stats['score_min']}, {stats['score_max']}]"
        )
    print(f"Run directory: {run_dir}")
    print(f"Summary JSON: {run_dir / 'summary.json'}")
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
