"""Text-guided SAM 3 video segmentation and cross-frame tracking.

The official SAM 3 video predictor is used (not SAM 3.1 Multiplex). A long MP4
or frame directory is first reduced to an independent 4-8 frame JPEG clip so
``start_session`` does not retain the complete source video.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from sam3_experiment_utils import (
    DEFAULT_CHECKPOINT,
    INSTANCE_COLORS,
    PROJECT_ROOT,
    ensure_project_on_sys_path,
    gpu_snapshot,
    is_cuda_oom,
    require_file,
    reset_gpu_peak,
    resolve_input_path,
    sanitize_slug,
    synchronize,
    write_json,
)


ensure_project_on_sys_path()
from sam3.model_builder import build_sam3_video_predictor  # noqa: E402


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = EXPERIMENT_DIR / "outputs" / "video_text"
VIDEO_EXTENSIONS = {".mp4"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track text-described objects across a 4-8 frame video prefix."
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Input MP4 file or directory of numbered JPEG frames",
    )
    parser.add_argument(
        "--text-prompt",
        default="person",
        help="Text prompt added on the first selected frame (default: person)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Exact output directory; default is a timestamp under outputs/video_text",
    )
    parser.add_argument(
        "--checkpoint",
        default=str(DEFAULT_CHECKPOINT),
        help=f"Local SAM 3 checkpoint (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="First source frame index (default: 0)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=6,
        help="Number of frames in the independent short clip, 4-8 (default: 6)",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Output probability threshold (default: 0.5)",
    )
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.45,
        help="Mask overlay opacity in [0, 1] (default: 0.45)",
    )
    args = parser.parse_args(argv)
    if args.start_frame < 0:
        parser.error("--start-frame must be non-negative")
    if not 4 <= args.max_frames <= 8:
        parser.error("--max-frames must be between 4 and 8 for this initial test")
    if not 0.0 < args.confidence_threshold < 1.0:
        parser.error("--confidence-threshold must be strictly between 0 and 1")
    if not 0.0 <= args.overlay_alpha <= 1.0:
        parser.error("--overlay-alpha must be between 0 and 1")
    if args.output_dir is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        prompt_slug = sanitize_slug(args.text_prompt, fallback="text")
        args.output_dir = str(
            DEFAULT_OUTPUT_ROOT / f"{prompt_slug}_{args.max_frames}frames_{timestamp}"
        )
    return args


def discover_numbered_frames(directory: Path) -> list[Path]:
    """Return integer-numbered JPEG frames in numerical frame order."""
    if not directory.is_dir():
        raise NotADirectoryError(f"Frame directory not found: {directory}")
    frames: list[tuple[int, Path]] = []
    for path in directory.iterdir():
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        try:
            frame_index = int(path.stem)
        except ValueError:
            continue
        frames.append((frame_index, path))
    if not frames:
        raise ValueError(
            f"No integer-numbered JPEG frames found in {directory}; expected names "
            "such as 0.jpg, 1.jpg, or 00000.jpg."
        )
    return [path for _, path in sorted(frames, key=lambda item: item[0])]


def prepare_short_frame_directory(
    source_directory: Path,
    destination: Path,
    *,
    start_frame: int = 0,
    max_frames: int = 6,
) -> list[Path]:
    """Copy a frame-directory prefix into a separate normalized JPEG clip."""
    frames = discover_numbered_frames(source_directory)
    selected = frames[start_frame : start_frame + max_frames]
    if len(selected) < max_frames:
        available = " at least 4" if len(selected) < 4 else f" exactly {len(selected)}"
        raise ValueError(
            f"Requested {max_frames} frames from index {start_frame}, but only "
            f"{len(selected)} are available; this initial test requires {available}."
        )
    destination.mkdir(parents=True, exist_ok=False)
    output_frames: list[Path] = []
    for frame_index, source_path in enumerate(selected):
        destination_path = destination / f"{frame_index:05d}.jpg"
        shutil.copy2(source_path, destination_path)
        output_frames.append(destination_path)
    return output_frames


def extract_mp4_prefix_to_frames(
    video_path: Path,
    destination: Path,
    *,
    start_frame: int = 0,
    max_frames: int = 6,
) -> list[Path]:
    """Decode only a short MP4 prefix into an independent JPEG directory."""
    ensure_mp4_decoder_backend()
    try:
        from torchvision.io import VideoReader
    except ImportError as error:
        raise RuntimeError(
            "torchvision.io.VideoReader is unavailable. This Windows environment "
            "needs the torchvision video/FFmpeg backend to create a short MP4 clip."
        ) from error

    destination.mkdir(parents=True, exist_ok=False)
    reader = VideoReader(str(video_path), stream="video", num_threads=1)
    metadata = reader.get_metadata()
    video_stream = metadata_video_stream(metadata) or {}
    fps = video_stream.get("fps")
    if isinstance(fps, list):
        fps = fps[0] if fps else None
    if start_frame:
        if not fps:
            raise ValueError(
                "Cannot seek a non-zero --start-frame because MP4 FPS metadata is absent."
            )
        reader.seek(float(start_frame) / float(fps))

    output_frames: list[Path] = []
    for frame_index in range(max_frames):
        try:
            frame_packet = next(reader)
        except StopIteration as error:
            raise ValueError(
                f"MP4 has only {frame_index} frames available from --start-frame "
                f"{start_frame}; this initial test requires 4-8 frames."
            ) from error
        frame_tensor = frame_packet["data"]
        if frame_tensor.ndim != 3 or frame_tensor.shape[0] != 3:
            raise ValueError(
                f"Unexpected VideoReader frame shape: {tuple(frame_tensor.shape)}"
            )
        frame_array = (
            frame_tensor.permute(1, 2, 0).detach().cpu().numpy().clip(0, 255)
            .astype(np.uint8)
        )
        destination_path = destination / f"{frame_index:05d}.jpg"
        Image.fromarray(frame_array, mode="RGB").save(destination_path, quality=95)
        output_frames.append(destination_path)
    return output_frames


def ensure_mp4_decoder_backend() -> None:
    """Fail early with an actionable error when torchvision's PyAV backend is absent."""
    try:
        import av  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "MP4 input requires torchvision.io.VideoReader and its PyAV dependency. "
            "The current environment does not have the Python 'av' module, and no "
            "system ffmpeg executable was found. Install PyAV into .venv or provide "
            "an MP4 backend before running this experiment."
        ) from error


def metadata_video_stream(metadata: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize VideoReader metadata across torchvision/PyAV versions."""
    video = metadata.get("video")
    if isinstance(video, list):
        return video[0] if video else None
    if isinstance(video, dict):
        if "fps" in video or "duration" in video:
            return video
        for value in video.values():
            if isinstance(value, dict):
                return value
    return None


def prepare_short_clip(
    source: Path,
    output_dir: Path,
    *,
    start_frame: int,
    max_frames: int,
) -> tuple[Path, list[Path], list[str]]:
    """Create a separate short frame directory without modifying source media."""
    short_clip_dir = output_dir / "input_short_clip"
    if source.is_dir():
        source_frames = discover_numbered_frames(source)
        selected_names = [
            path.name
            for path in source_frames[start_frame : start_frame + max_frames]
        ]
        frames = prepare_short_frame_directory(
            source,
            short_clip_dir,
            start_frame=start_frame,
            max_frames=max_frames,
        )
    elif source.suffix.lower() in VIDEO_EXTENSIONS:
        frames = extract_mp4_prefix_to_frames(
            source,
            short_clip_dir,
            start_frame=start_frame,
            max_frames=max_frames,
        )
        selected_names = [
            f"{source.name}#{start_frame + index}" for index in range(len(frames))
        ]
    else:
        raise ValueError(
            "Input must be an MP4 file or a directory of numbered JPEG frames; got: "
            f"{source}"
        )
    return short_clip_dir, frames, selected_names


def normalize_frame_output(
    output: dict[str, Any],
    image_size: tuple[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Convert one official frame output into JSON-friendly instance records."""
    object_ids = np.asarray(output.get("out_obj_ids", []), dtype=np.int64)
    probabilities = np.asarray(output.get("out_probs", []), dtype=np.float32)
    boxes = np.asarray(
        output.get("out_boxes_xywh", np.zeros((0, 4))), dtype=np.float32
    )
    masks = np.asarray(output.get("out_binary_masks", np.zeros((0, 0, 0))), dtype=bool)
    if not (len(object_ids) == len(probabilities) == len(boxes) == len(masks)):
        raise ValueError(
            "Inconsistent video output lengths: "
            f"ids={len(object_ids)}, probs={len(probabilities)}, "
            f"boxes={len(boxes)}, masks={len(masks)}"
        )

    width, height = image_size if image_size is not None else (None, None)
    instances: list[dict[str, Any]] = []
    for index, object_id in enumerate(object_ids):
        box_xywh = [float(value) for value in boxes[index]]
        mask = masks[index]
        if width is not None and height is not None:
            x = box_xywh[0] * width
            y = box_xywh[1] * height
            box_w = box_xywh[2] * width
            box_h = box_xywh[3] * height
            bbox_xyxy_pixel = [
                round(x, 3),
                round(y, 3),
                round(x + box_w, 3),
                round(y + box_h, 3),
            ]
        else:
            bbox_xyxy_pixel = None
        instances.append(
            {
                "object_id": int(object_id),
                "score": float(probabilities[index]),
                "bbox_xywh_normalized": [round(value, 6) for value in box_xywh],
                "bbox_xyxy_pixel": bbox_xyxy_pixel,
                "mask_area_pixels": int(mask.sum()),
            }
        )
    return instances


def resolve_cuda_device(device_index: int) -> torch.device:
    """Return CUDA device with an index accepted by ``torch.cuda.set_device``."""
    if device_index < 0:
        raise ValueError(f"CUDA device index must be non-negative, got {device_index}")
    return torch.device(f"cuda:{device_index}")


def object_color(object_id: int) -> list[int]:
    """Assign one deterministic color to an object ID across all frames."""
    return list(INSTANCE_COLORS[object_id % len(INSTANCE_COLORS)])


def _label_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def save_frame_artifacts(
    image: Image.Image,
    output: dict[str, Any],
    *,
    frame_index: int,
    output_dir: Path,
    overlay_alpha: float,
) -> list[dict[str, Any]]:
    """Save masks and one visualization while keeping object colors stable."""
    visualization_dir = output_dir / "visualizations"
    mask_dir = output_dir / "masks"
    visualization_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    instances = normalize_frame_output(output, image.size)
    masks = np.asarray(
        output.get("out_binary_masks", np.zeros((0, image.height, image.width))),
        dtype=bool,
    )
    canvas = np.asarray(image).astype(np.float32)
    for instance_index, instance in enumerate(instances):
        object_id = instance["object_id"]
        mask = masks[instance_index]
        mask_path = mask_dir / f"frame_{frame_index:05d}_obj_{object_id:03d}.png"
        Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(mask_path)
        instance["mask_file"] = f"masks/{mask_path.name}"
        instance["color_rgb"] = object_color(object_id)
        color = np.asarray(instance["color_rgb"], dtype=np.float32)
        canvas[mask] = (
            canvas[mask] * (1.0 - overlay_alpha) + color * overlay_alpha
        )

    visualization = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(visualization, "RGBA")
    font_size = max(14, round(max(image.size) / 55))
    font = _label_font(font_size)
    for instance in instances:
        if instance["bbox_xyxy_pixel"] is None:
            continue
        x0, y0, x1, y1 = instance["bbox_xyxy_pixel"]
        color = tuple(instance["color_rgb"]) + (255,)
        draw.rectangle((x0, y0, x1, y1), outline=color, width=3)
        label = f"ID {instance['object_id']} {instance['score']:.3f}"
        position = (x0, max(0.0, y0 - font_size - 4))
        text_box = draw.textbbox(position, label, font=font)
        draw.rectangle(
            (text_box[0] - 3, text_box[1] - 3, text_box[2] + 3, text_box[3] + 3),
            fill=(0, 0, 0, 180),
        )
        draw.text(position, label, fill=color, font=font)

    header = f"frame {frame_index} | objects={len(instances)}"
    header_box = draw.textbbox((8, 8), header, font=font)
    draw.rectangle(
        (header_box[0] - 5, header_box[1] - 5, header_box[2] + 5, header_box[3] + 5),
        fill=(0, 0, 0, 180),
    )
    draw.text((8, 8), header, fill=(255, 255, 255, 255), font=font)
    visualization_path = visualization_dir / f"frame_{frame_index:05d}.png"
    visualization.save(visualization_path)
    return instances


def prepare_output_directory(path_text: str) -> Path:
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if path.exists():
        if any(path.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty; refusing to overwrite: {path}"
            )
        return path
    path.mkdir(parents=True)
    return path


def summarize_objects(frames: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    summaries: dict[int, dict[str, Any]] = {}
    for frame in frames:
        for instance in frame["instances"]:
            object_id = instance["object_id"]
            summary = summaries.setdefault(
                object_id,
                {
                    "object_id": object_id,
                    "color_rgb": object_color(object_id),
                    "frame_indices": [],
                    "frame_count": 0,
                    "max_score": instance["score"],
                    "min_score": instance["score"],
                },
            )
            summary["frame_indices"].append(frame["frame_index"])
            summary["frame_count"] += 1
            summary["max_score"] = max(summary["max_score"], instance["score"])
            summary["min_score"] = min(summary["min_score"], instance["score"])
    return summaries


def close_session_quietly(predictor: Any, session_id: str | None) -> None:
    if session_id is None:
        return
    try:
        response = predictor.handle_request(
            {"type": "close_session", "session_id": session_id}
        )
        if not response.get("is_success", False):
            print(f"Warning: close_session returned {response}", file=sys.stderr)
    except Exception as error:
        print(f"Warning: close_session failed: {error!r}", file=sys.stderr)


def shutdown_predictor_quietly(predictor: Any) -> None:
    try:
        predictor.shutdown()
    except Exception as error:
        print(f"Warning: predictor shutdown failed: {error!r}", file=sys.stderr)


def run_experiment(args: argparse.Namespace) -> Path:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. This video experiment intentionally does not fall "
            "back to CPU."
        )
    device = resolve_cuda_device(torch.cuda.current_device())
    torch.cuda.set_device(device)

    source_path = resolve_input_path(args.video)
    checkpoint_path = require_file(
        Path(args.checkpoint).expanduser(), "SAM 3 checkpoint"
    )
    output_dir = prepare_output_directory(args.output_dir)
    short_clip_dir, short_frames, source_frame_names = prepare_short_clip(
        source_path,
        output_dir,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
    )
    frame_images = [Image.open(path).convert("RGB") for path in short_frames]
    image_size = frame_images[0].size
    if any(image.size != image_size for image in frame_images):
        sizes = [image.size for image in frame_images]
        raise ValueError(f"All short-clip frames must have the same size; got {sizes}")

    print("Loading official SAM 3 video predictor from local checkpoint...")
    synchronize(device)
    reset_gpu_peak(device)
    model_load_started = time.perf_counter()
    predictor = build_sam3_video_predictor(
        checkpoint_path=str(checkpoint_path),
        gpus_to_use=[device.index],
        async_loading_frames=False,
        video_loader_type="cv2",
        compile=False,
    )
    synchronize(device)
    model_load_seconds = time.perf_counter() - model_load_started
    model_load_gpu = gpu_snapshot(device)

    session_id: str | None = None
    frames_json: list[dict[str, Any]] = []
    try:
        print(f"Starting session for {len(short_frames)} frames...")
        synchronize(device)
        reset_gpu_peak(device)
        video_started = time.perf_counter()
        session_started = time.perf_counter()
        response = predictor.handle_request(
            {
                "type": "start_session",
                "resource_path": str(short_clip_dir),
                "offload_video_to_cpu": False,
                "offload_state_to_cpu": False,
            }
        )
        session_id = response["session_id"]
        synchronize(device)
        session_seconds = time.perf_counter() - session_started

        prompt_started = time.perf_counter()
        prompt_response = predictor.handle_request(
            {
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": 0,
                "text": args.text_prompt,
                "output_prob_thresh": args.confidence_threshold,
            }
        )
        synchronize(device)
        prompt_seconds = time.perf_counter() - prompt_started
        prompt_frame_index = int(prompt_response["frame_index"])

        propagate_started = time.perf_counter()
        response_index = 0
        for stream_response in predictor.handle_stream_request(
            {
                "type": "propagate_in_video",
                "session_id": session_id,
                "propagation_direction": "forward",
                "output_prob_thresh": args.confidence_threshold,
            }
        ):
            frame_index = int(stream_response["frame_index"])
            output = stream_response["outputs"]
            instances = save_frame_artifacts(
                frame_images[frame_index],
                output,
                frame_index=frame_index,
                output_dir=output_dir,
                overlay_alpha=args.overlay_alpha,
            )
            frames_json.append(
                {
                    "frame_index": frame_index,
                    "source_frame": source_frame_names[frame_index],
                    "visualization_file": (
                        f"visualizations/frame_{frame_index:05d}.png"
                    ),
                    "instance_count": len(instances),
                    "instances": instances,
                }
            )
            response_index += 1
            print(
                f"  frame {frame_index}: {len(instances)} object(s), "
                f"ids={[item['object_id'] for item in instances]}"
            )
        synchronize(device)
        propagate_seconds = time.perf_counter() - propagate_started
        total_video_seconds = time.perf_counter() - video_started
        video_gpu_peak = gpu_snapshot(device)

        if response_index != len(short_frames):
            raise RuntimeError(
                f"Expected {len(short_frames)} propagated frames, got {response_index}"
            )
        if prompt_frame_index != 0:
            raise RuntimeError(
                f"Text prompt was expected on frame 0, got frame {prompt_frame_index}"
            )

        frames_json.sort(key=lambda frame: frame["frame_index"])
        object_summaries = summarize_objects(frames_json)
        payload = {
            "experiment": "sam3_video_text_prompt_tracking",
            "source": {
                "video": str(source_path),
                "input_kind": "mp4" if source_path.suffix.lower() in VIDEO_EXTENSIONS else "jpeg_directory",
                "source_start_frame": args.start_frame,
                "frame_count": len(short_frames),
                "frame_size_xywh": list(image_size),
                "short_clip_directory": str(short_clip_dir),
                "text_prompt": args.text_prompt,
                "prompt_frame_index": 0,
            },
            "model": {
                "checkpoint": str(checkpoint_path),
                "predictor_builder": "build_sam3_video_predictor",
                "sam3_version": "SAM 3",
                "multiplex": False,
                "compile": False,
                "gpus_to_use": [device.index],
                "video_loader_type": "cv2",
                "async_loading_frames": False,
            },
            "api_sequence": [
                "start_session",
                "add_prompt(text)",
                "propagate_in_video",
                "close_session",
                "predictor.shutdown",
            ],
            "runtime": {
                "device": str(device),
                "model_load_seconds": round(model_load_seconds, 6),
                "start_session_seconds": round(session_seconds, 6),
                "add_text_prompt_seconds": round(prompt_seconds, 6),
                "propagate_seconds": round(propagate_seconds, 6),
                "total_video_inference_seconds": round(total_video_seconds, 6),
                "model_load_peak_allocated_gib": round(
                    model_load_gpu["peak_allocated_gib"], 6
                ),
                "video_peak_allocated_gib": round(
                    video_gpu_peak["peak_allocated_gib"], 6
                ),
                "video_peak_reserved_gib": round(
                    video_gpu_peak["peak_reserved_gib"], 6
                ),
            },
            "frames": frames_json,
            "object_summaries": {
                str(object_id): summary
                for object_id, summary in sorted(object_summaries.items())
            },
        }
        write_json(output_dir / "results.json", payload)
        print(f"Model load time: {model_load_seconds:.3f} s")
        print(f"Video inference time: {total_video_seconds:.3f} s")
        print(
            "Video peak GPU memory: "
            f"{video_gpu_peak['peak_allocated_gib']:.3f} GiB allocated / "
            f"{video_gpu_peak['peak_reserved_gib']:.3f} GiB reserved"
        )
        print(f"Output directory: {output_dir}")
        return output_dir
    finally:
        close_session_quietly(predictor, session_id)
        shutdown_predictor_quietly(predictor)


def main() -> int:
    args = parse_args()
    try:
        run_experiment(args)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
        if is_cuda_oom(error):
            print("=" * 78, file=sys.stderr)
            print(
                "CUDA OUT OF MEMORY: no model/resolution change or CPU fallback was "
                "attempted. Full traceback follows.",
                file=sys.stderr,
            )
            print("=" * 78, file=sys.stderr)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
