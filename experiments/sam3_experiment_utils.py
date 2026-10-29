"""Shared helpers for the local SAM 3 reproduction experiments.

The utilities in this module deliberately do not change the official SAM 3 model,
processor, or resolution. They only handle local checkpoint loading, timing,
JSON serialization, and visualization.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, TypeVar

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "sam3.pt"

T = TypeVar("T")

# High-contrast palette used consistently in overlays and JSON metadata.
INSTANCE_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 64, 61),
    (42, 201, 92),
    (0, 116, 217),
    (174, 42, 208),
    (255, 133, 27),
    (255, 214, 0),
    (90, 229, 220),
    (126, 74, 44),
    (111, 111, 255),
    (0, 31, 63),
)


def ensure_project_on_sys_path() -> None:
    """Make direct ``python experiments/*.py`` execution use this checkout."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))


def require_cuda() -> torch.device:
    """Require CUDA because these experiments intentionally do not use CPU."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. These experiment scripts require CUDA and do not "
            "automatically fall back to CPU."
        )
    return torch.device("cuda")


def require_file(path: Path, description: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{description} not found: {resolved}")
    return resolved


def resolve_input_path(path_text: str) -> Path:
    """Resolve a CLI path against the cwd first, then this project root."""
    path = Path(path_text).expanduser()
    if path.is_absolute():
        return path.resolve()
    cwd_candidate = (Path.cwd() / path).resolve()
    project_candidate = (PROJECT_ROOT / path).resolve()
    return cwd_candidate if cwd_candidate.exists() else project_candidate


def load_local_sam3(checkpoint: Path, device: torch.device) -> tuple[Any, float]:
    """Build SAM 3 exclusively from a local checkpoint and return load time."""
    # Keep this import after possible sys.path setup so scripts work without an
    # installed/editable package when executed by absolute path.
    from sam3.model_builder import build_sam3_image_model

    checkpoint = require_file(checkpoint, "SAM 3 checkpoint")
    started = time.perf_counter()
    model = build_sam3_image_model(
        checkpoint_path=str(checkpoint),
        load_from_HF=False,
        device=str(device),
        compile=False,
    )
    return model, time.perf_counter() - started


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_cuda_call(
    function: Callable[[], T], device: torch.device
) -> tuple[T, float]:
    """Run a callable with CUDA synchronization on both sides of the timer."""
    synchronize(device)
    started = time.perf_counter()
    result = function()
    synchronize(device)
    return result, time.perf_counter() - started


def gpu_snapshot(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
        "current_allocated_gib": torch.cuda.memory_allocated(device) / 1024**3,
        "current_reserved_gib": torch.cuda.memory_reserved(device) / 1024**3,
    }


def reset_gpu_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def is_cuda_oom(error: BaseException) -> bool:
    return isinstance(error, torch.cuda.OutOfMemoryError) or (
        isinstance(error, RuntimeError)
        and "out of memory" in str(error).lower()
    )


def report_cuda_oom(error: BaseException) -> None:
    """Print an unambiguous OOM diagnosis; the caller must exit without fallback."""
    print("=" * 78, file=sys.stderr)
    print("CUDA OUT OF MEMORY", file=sys.stderr)
    print(
        "The image/prompt inference exceeded available GPU memory. The experiment "
        "did not modify the model, lower SAM 3 resolution, or switch to CPU.",
        file=sys.stderr,
    )
    if torch.cuda.is_available():
        try:
            snapshot = gpu_snapshot(torch.device("cuda"))
            print(
                f"Current allocated: {snapshot['current_allocated_gib']:.3f} GiB; "
                f"current reserved: {snapshot['current_reserved_gib']:.3f} GiB.",
                file=sys.stderr,
            )
        except RuntimeError:
            pass
    print(f"Original PyTorch error: {error}", file=sys.stderr)
    print("=" * 78, file=sys.stderr)


def load_rgb_image(path: Path) -> Image.Image:
    return Image.open(require_file(path, "input image")).convert("RGB")


def parse_xywh_box(text: str) -> tuple[float, float, float, float]:
    """Parse a pixel-coordinate ``x,y,width,height`` command-line box."""
    parts = [part.strip() for part in text.replace(";", ",").split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected x,y,width,height but got {text!r}")
    try:
        box = tuple(float(part) for part in parts)
    except ValueError as error:
        raise ValueError(f"All box coordinates must be numbers: {text!r}") from error
    if not all(np.isfinite(box)):
        raise ValueError(f"Box coordinates must be finite: {text!r}")
    x, y, width, height = box
    if width <= 0 or height <= 0:
        raise ValueError(f"Box width and height must be positive: {text!r}")
    return x, y, width, height


def validate_boxes_in_image(
    boxes: Sequence[tuple[float, float, float, float]],
    image_size: tuple[int, int],
    description: str,
) -> None:
    width, height = image_size
    for index, (x, y, box_w, box_h) in enumerate(boxes):
        if x < 0 or y < 0 or x + box_w > width or y + box_h > height:
            raise ValueError(
                f"{description}[{index}] lies outside the {width}x{height} image: "
                f"xywh=({x}, {y}, {box_w}, {box_h})"
            )


def box_xywh_to_normalized_cxcywh(
    box: tuple[float, float, float, float], image_size: tuple[int, int]
) -> list[float]:
    """Convert pixel XYWH to normalized CXCyWH required by ``add_geometric_prompt``.

    This is the same arithmetic as the official notebook: ``box_xywh_to_cxcywh``
    followed by ``normalize_bbox``. It is implemented here to avoid importing
    ``sam3.visualization_utils``, which requires optional OpenCV.
    """
    width, height = image_size
    x, y, box_w, box_h = box
    return [
        (x + 0.5 * box_w) / width,
        (y + 0.5 * box_h) / height,
        box_w / width,
        box_h / height,
    ]


def xywh_to_xyxy(box: Sequence[float]) -> list[float]:
    x, y, width, height = box
    return [x, y, x + width, y + height]


def extract_results(state: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Copy result tensors to CPU and tolerate an empty result set."""
    masks = state.get("masks")
    boxes = state.get("boxes")
    scores = state.get("scores")
    if masks is None:
        masks = torch.empty((0, 1, 0, 0), dtype=torch.bool)
    if boxes is None:
        boxes = torch.empty((0, 4), dtype=torch.float32)
    if scores is None:
        scores = torch.empty((0,), dtype=torch.float32)
    return masks.detach().cpu(), boxes.detach().cpu(), scores.detach().cpu()


def _mask_filename(prefix: str, index: int) -> str:
    return f"{prefix}_instance_{index:03d}.png"


def save_mask_files(
    masks: torch.Tensor,
    output_dir: Path,
    prefix: str,
) -> list[str | None]:
    """Save binary masks and return paths relative to ``output_dir``."""
    mask_dir = output_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str | None] = []
    for index, mask in enumerate(masks):
        binary = mask.reshape(mask.shape[-2], mask.shape[-1]).numpy().astype(np.uint8) * 255
        relative = f"masks/{_mask_filename(prefix, index)}"
        Image.fromarray(binary, mode="L").save(output_dir / relative)
        paths.append(relative)
    return paths


def result_instances(
    masks: torch.Tensor,
    boxes: torch.Tensor,
    scores: torch.Tensor,
    mask_paths: Sequence[str | None],
) -> list[dict[str, Any]]:
    count = len(scores)
    if not (len(masks) == len(boxes) == count == len(mask_paths)):
        raise ValueError(
            "Inconsistent SAM 3 output lengths: "
            f"masks={len(masks)}, boxes={len(boxes)}, scores={count}, "
            f"mask_paths={len(mask_paths)}"
        )

    instances: list[dict[str, Any]] = []
    for index in range(count):
        box_xyxy = boxes[index].tolist()
        box_xywh = [
            box_xyxy[0],
            box_xyxy[1],
            box_xyxy[2] - box_xyxy[0],
            box_xyxy[3] - box_xyxy[1],
        ]
        mask = masks[index].reshape(masks[index].shape[-2], masks[index].shape[-1])
        instances.append(
            {
                "instance_id": index,
                "score": float(scores[index]),
                "bbox_xyxy": [round(value, 3) for value in box_xyxy],
                "bbox_xywh": [round(value, 3) for value in box_xywh],
                "mask_area_pixels": int(mask.sum()),
                "mask_file": mask_paths[index],
                "color_rgb": list(INSTANCE_COLORS[index % len(INSTANCE_COLORS)]),
            }
        )
    return instances


def _load_label_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow versions without sized default fonts
        return ImageFont.load_default()


def draw_prompt_boxes(
    image: Image.Image,
    positive_boxes: Sequence[tuple[float, float, float, float]] = (),
    negative_boxes: Sequence[tuple[float, float, float, float]] = (),
) -> Image.Image:
    """Draw image-level exemplar prompt boxes (green positive, red negative)."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas, "RGBA")
    scale = max(canvas.size) / 1000.0
    line_width = max(3, round(4 * scale))
    font = _load_label_font(max(14, round(20 * scale)))

    specifications = [
        ("P", positive_boxes, (42, 201, 92, 255)),
        ("N", negative_boxes, (255, 64, 61, 255)),
    ]
    for prefix, boxes, color in specifications:
        for index, box in enumerate(boxes):
            x0, y0, x1, y1 = xywh_to_xyxy(box)
            draw.rectangle((x0, y0, x1, y1), outline=color, width=line_width)
            label = f"{prefix}{index + 1}"
            text_box = draw.textbbox((x0, y0), label, font=font)
            background = (
                text_box[0] - 4,
                text_box[1] - 4,
                text_box[2] + 4,
                text_box[3] + 4,
            )
            draw.rectangle(background, fill=(0, 0, 0, 190))
            draw.text((x0, y0), label, fill=color, font=font)
    return canvas


def visualize_instances(
    image: Image.Image,
    instances: Sequence[dict[str, Any]],
    output_path: Path,
    *,
    title: str,
    positive_boxes: Sequence[tuple[float, float, float, float]] = (),
    negative_boxes: Sequence[tuple[float, float, float, float]] = (),
    overlay_alpha: float = 0.45,
) -> None:
    """Create a deterministic PNG overlay with a distinct color per instance."""
    canvas = np.asarray(image).astype(np.float32)
    for instance in instances:
        mask_path = instance.get("mask_file")
        if mask_path is None:
            continue
        mask = np.asarray(Image.open(output_path.parent / mask_path)) > 127
        color = np.asarray(instance["color_rgb"], dtype=np.float32)
        canvas[mask] = canvas[mask] * (1.0 - overlay_alpha) + color * overlay_alpha

    visualization = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    if positive_boxes or negative_boxes:
        visualization = draw_prompt_boxes(visualization, positive_boxes, negative_boxes)

    draw = ImageDraw.Draw(visualization, "RGBA")
    scale = max(visualization.size) / 1000.0
    line_width = max(2, round(3 * scale))
    font = _load_label_font(max(13, round(17 * scale)))
    for instance in instances:
        x0, y0, x1, y1 = instance["bbox_xyxy"]
        color = tuple(instance["color_rgb"]) + (255,)
        draw.rectangle((x0, y0, x1, y1), outline=color, width=line_width)
        label = f"#{instance['instance_id']} {instance['score']:.3f}"
        position = (x0, max(0.0, y0 - 22 * scale))
        text_box = draw.textbbox(position, label, font=font)
        draw.rectangle(
            (text_box[0] - 3, text_box[1] - 3, text_box[2] + 3, text_box[3] + 3),
            fill=(0, 0, 0, 180),
        )
        draw.text(position, label, fill=color, font=font)

    header = f"{title} | detections={len(instances)}"
    header_box = draw.textbbox((8, 8), header, font=font)
    draw.rectangle(
        (header_box[0] - 5, header_box[1] - 5, header_box[2] + 5, header_box[3] + 5),
        fill=(0, 0, 0, 185),
    )
    draw.text((8, 8), header, fill=(255, 255, 255, 255), font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    visualization.save(output_path)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def sanitize_slug(value: str, fallback: str = "run") -> str:
    slug = re.sub(r"[^0-9A-Za-z_.-]+", "_", value.strip()).strip("._-")
    return slug[:80] or fallback


def create_run_dir(base_dir: Path, image_path: Path) -> Path:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / f"{sanitize_slug(image_path.stem)}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def box_iou_matrix(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]]
) -> np.ndarray:
    """Compute an XYXY IoU matrix without adding a torchvision dependency."""
    if not left or not right:
        return np.zeros((len(left), len(right)), dtype=np.float64)
    left_array = np.asarray(left, dtype=np.float64)
    right_array = np.asarray(right, dtype=np.float64)
    left_area = np.prod(left_array[:, 2:] - left_array[:, :2], axis=1)
    right_area = np.prod(right_array[:, 2:] - right_array[:, :2], axis=1)
    top_left = np.maximum(left_array[:, None, :2], right_array[None, :, :2])
    bottom_right = np.minimum(left_array[:, None, 2:], right_array[None, :, 2:])
    intersection = np.prod(
        np.clip(bottom_right - top_left, a_min=0.0, a_max=None), axis=2
    )
    union = left_area[:, None] + right_area[None, :] - intersection
    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0,
    )


def greedy_match_boxes(
    previous: Sequence[dict[str, Any]],
    current: Sequence[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Greedy IoU matching used only for descriptive experiment summaries."""
    matrix = box_iou_matrix(
        [item["bbox_xyxy"] for item in previous],
        [item["bbox_xyxy"] for item in current],
    )
    candidates = []
    for previous_index, current_index in np.argwhere(matrix >= iou_threshold):
        candidates.append(
            (
                float(matrix[previous_index, current_index]),
                int(previous_index),
                int(current_index),
            )
        )
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

    used_previous: set[int] = set()
    used_current: set[int] = set()
    matches: list[dict[str, Any]] = []
    for iou, previous_index, current_index in candidates:
        if previous_index in used_previous or current_index in used_current:
            continue
        used_previous.add(previous_index)
        used_current.add(current_index)
        matches.append(
            {
                "previous_instance_id": previous[previous_index]["instance_id"],
                "current_instance_id": current[current_index]["instance_id"],
                "iou": round(iou, 6),
                "previous_score": previous[previous_index]["score"],
                "current_score": current[current_index]["score"],
                "score_delta": round(
                    current[current_index]["score"]
                    - previous[previous_index]["score"],
                    6,
                ),
            }
        )
    matches.sort(key=lambda item: item["current_instance_id"])
    return {
        "iou_threshold": iou_threshold,
        "matched": matches,
        "added_instance_ids": [
            item["instance_id"] for item in current if item["instance_id"] not in used_current
        ],
        "removed_instance_ids": [
            item["instance_id"] for item in previous if item["instance_id"] not in used_previous
        ],
    }


def summarize_instances(instances: Iterable[dict[str, Any]]) -> dict[str, Any]:
    values = [float(instance["score"]) for instance in instances]
    if not values:
        return {"count": 0, "score_mean": None, "score_min": None, "score_max": None}
    return {
        "count": len(values),
        "score_mean": round(float(np.mean(values)), 6),
        "score_min": round(float(np.min(values)), 6),
        "score_max": round(float(np.max(values)), 6),
    }
