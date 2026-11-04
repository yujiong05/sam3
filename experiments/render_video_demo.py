"""Full-video SAM 3 text-guided segmentation demo with MP4 rendering.

Pipeline (official video predictor only, never a per-image fallback):

    build_sam3_video_predictor
    -> start_session(offload_video_to_cpu=True, offload_state_to_cpu=True)
    -> add_prompt(text)
    -> propagate_in_video (streaming)
    -> close_session
    -> predictor.shutdown()

Resource policy: the script first probes video metadata, available system RAM,
and free GPU memory. The FULL video is attempted unless available RAM is below
--min-full-video-ram-gib (default 18 GiB) or the estimated frame storage does
not fit safely, in which case the original video's 34-43 s segment is used.
Model architecture, weights, input resolution, FPS, and tracker memory are
never modified for memory reasons.
"""

from __future__ import annotations

import argparse
import ctypes
import threading
import time
import traceback
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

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
    synchronize,
    write_json,
)


ensure_project_on_sys_path()
from sam3.model_builder import build_sam3_video_predictor  # noqa: E402


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO = EXPERIMENT_DIR / "face-demographics-walking.mp4"
DEFAULT_OUTPUT = EXPERIMENT_DIR / "outputs" / "video_demo"
FRAME_STORAGE_BYTES = 1008 * 1008 * 3 * 2  # float16 preprocessed frames
SAFETY_MARGIN_GIB = 6.0  # model + tracker state + process + encoder headroom


# ---------------------------------------------------------------------------
# Resource probing
# ---------------------------------------------------------------------------


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def read_system_ram_gib() -> tuple[float, float]:
    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise RuntimeError("GlobalMemoryStatusEx failed")
    return status.ullTotalPhys / 1024**3, status.ullAvailPhys / 1024**3


def probe_video(video_path: Path) -> dict[str, Any]:
    """Read video metadata and the exact frame count without keeping frames."""
    from torchvision.io import VideoReader

    reader = VideoReader(str(video_path), stream="video", num_threads=1)
    metadata = reader.get_metadata()
    video_stream = metadata.get("video")
    if isinstance(video_stream, list):
        video_stream = video_stream[0] if video_stream else {}
    fps = video_stream.get("fps")
    if isinstance(fps, list):
        fps = fps[0] if fps else None
    duration = video_stream.get("duration")
    if isinstance(duration, list):
        duration = duration[0] if duration else None
    frame_count = 0
    first_frame_shape = None
    for packet in reader:
        if first_frame_shape is None:
            first_frame_shape = tuple(packet["data"].shape)
        frame_count += 1
    height, width = (
        (first_frame_shape[1], first_frame_shape[2]) if first_frame_shape else (None, None)
    )
    has_audio = bool(metadata.get("audio"))
    return {
        "fps": float(fps) if fps else None,
        "duration_seconds": float(duration) if duration else None,
        "frame_count": frame_count,
        "width": int(width) if width else None,
        "height": int(height) if height else None,
        "has_audio": has_audio,
    }


class RamPeakSampler(threading.Thread):
    """Background sampler tracking peak system-RAM usage (Windows)."""

    def __init__(self, interval_seconds: float = 0.5):
        super().__init__(daemon=True)
        self.interval_seconds = interval_seconds
        self._stop_event = threading.Event()
        self.peak_used_gib = 0.0
        self.total_gib = 0.0

    def run(self) -> None:
        while not self._stop_event.is_set():
            total, available = read_system_ram_gib()
            self.total_gib = total
            self.peak_used_gib = max(self.peak_used_gib, total - available)
            self._stop_event.wait(self.interval_seconds)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Input preparation (clip fallback)
# ---------------------------------------------------------------------------


def extract_clip_frames(
    video_path: Path,
    destination: Path,
    *,
    fps: float,
    start_seconds: float,
    end_seconds: float,
) -> list[Path]:
    """Decode [start, end) seconds of the source MP4 into numbered JPEGs."""
    from torchvision.io import VideoReader

    destination.mkdir(parents=True, exist_ok=False)
    reader = VideoReader(str(video_path), stream="video", num_threads=1)
    reader.seek(start_seconds)
    frames: list[Path] = []
    index = 0
    for packet in reader:
        frame_seconds = start_seconds + index / fps
        if frame_seconds >= end_seconds:
            break
        tensor = packet["data"]
        array = (
            tensor.permute(1, 2, 0).detach().cpu().numpy().clip(0, 255).astype(np.uint8)
        )
        path = destination / f"{index:05d}.jpg"
        Image.fromarray(array, mode="RGB").save(path, quality=95)
        frames.append(path)
        index += 1
    if len(frames) < 8:
        raise RuntimeError(f"Clip extraction produced only {len(frames)} frames")
    return frames


# ---------------------------------------------------------------------------
# Rendering and video encoding
# ---------------------------------------------------------------------------


def object_color(object_id: int) -> tuple[int, int, int]:
    return INSTANCE_COLORS[object_id % len(INSTANCE_COLORS)]


def label_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def normalize_instances(output: dict[str, Any], width: int, height: int) -> list[dict[str, Any]]:
    object_ids = np.asarray(output.get("out_obj_ids", []), dtype=np.int64)
    probabilities = np.asarray(output.get("out_probs", []), dtype=np.float32)
    boxes = np.asarray(output.get("out_boxes_xywh", np.zeros((0, 4))), dtype=np.float32)
    if not (len(object_ids) == len(probabilities) == len(boxes)):
        raise ValueError("Inconsistent video output lengths")
    instances = []
    for index, object_id in enumerate(object_ids):
        x, y, box_w, box_h = (float(v) for v in boxes[index])
        instances.append(
            {
                "object_id": int(object_id),
                "score": round(float(probabilities[index]), 6),
                "bbox_xyxy_pixel": [
                    round(x * width, 2),
                    round(y * height, 2),
                    round((x + box_w) * width, 2),
                    round((y + box_h) * height, 2),
                ],
            }
        )
    return instances


def render_frame(
    frame_array: np.ndarray,
    output: dict[str, Any],
    *,
    frame_index: int,
    overlay_alpha: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Overlay masks, boxes, IDs, and scores onto one original frame."""
    height, width = frame_array.shape[:2]
    instances = normalize_instances(output, width, height)
    masks = np.asarray(
        output.get("out_binary_masks", np.zeros((0, height, width))), dtype=bool
    )
    canvas = frame_array.astype(np.float32)
    for index, instance in enumerate(instances):
        color = np.asarray(object_color(instance["object_id"]), dtype=np.float32)
        mask = masks[index]
        canvas[mask] = canvas[mask] * (1.0 - overlay_alpha) + color * overlay_alpha
    image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image, "RGBA")
    font_size = max(14, round(max(width, height) / 50))
    font = label_font(font_size)
    for instance in instances:
        x0, y0, x1, y1 = instance["bbox_xyxy_pixel"]
        outline = object_color(instance["object_id"]) + (255,)
        draw.rectangle((x0, y0, x1, y1), outline=outline, width=3)
        label = f"ID {instance['object_id']} {instance['score']:.2f}"
        position = (x0, max(0.0, y0 - font_size - 4))
        text_box = draw.textbbox(position, label, font=font)
        draw.rectangle(
            (text_box[0] - 3, text_box[1] - 3, text_box[2] + 3, text_box[3] + 3),
            fill=(0, 0, 0, 180),
        )
        draw.text(position, label, fill=outline, font=font)
    header = f"frame {frame_index} | objects={len(instances)}"
    header_box = draw.textbbox((8, 8), header, font=font)
    draw.rectangle(
        (header_box[0] - 5, header_box[1] - 5, header_box[2] + 5, header_box[3] + 5),
        fill=(0, 0, 0, 180),
    )
    draw.text((8, 8), header, fill=(255, 255, 255, 255), font=font)
    return np.asarray(image), instances


class StreamingVideoWriter:
    """Stream MP4 writer (libx264) that never keeps frames in memory."""

    def __init__(
        self,
        path: Path,
        *,
        width: int,
        height: int,
        fps: float,
        audio_frames: list[Any] | None = None,
    ):
        import av

        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self.audio_frames = audio_frames or []
        self.audio_stream = None
        self.container = av.open(str(path), mode="w")
        # PyAV requires a rational frame rate (float is rejected).
        rate = Fraction(fps).limit_denominator(1001)
        self.stream = self.container.add_stream("libx264", rate=rate)
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": "20", "preset": "veryfast"}
        # This PyAV build has no stream-copy (template) support, so the audio
        # track is decoded once and re-encoded as AAC. Both streams must exist
        # before any packet is muxed, otherwise "Cannot rebase to zero time".
        if self.audio_frames:
            try:
                first = self.audio_frames[0]
                self.audio_stream = self.container.add_stream("aac", rate=first.sample_rate)
                self.audio_stream.layout = first.layout.name
                self.audio_stream.options = {"b_a": "128k"}
            except Exception as error:  # noqa: BLE001 - audio is best-effort
                print(f"Audio stream setup failed; video will be silent: {error}")
                self.audio_stream = None
        self._closed = False

    def write(self, frame_rgb: np.ndarray) -> None:
        import av

        assert frame_rgb.shape == (self.height, self.width, 3)
        video_frame = av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
        for packet in self.stream.encode(video_frame):
            self.container.mux(packet)

    def close(self) -> None:
        import av

        if self._closed:
            return
        for packet in self.stream.encode():
            self.container.mux(packet)
        if self.audio_stream is not None and self.audio_frames:
            try:
                for frame in self.audio_frames:
                    frame.pts = None
                    for packet in self.audio_stream.encode(frame):
                        self.container.mux(packet)
                for packet in self.audio_stream.encode():
                    self.container.mux(packet)
            except Exception as error:  # noqa: BLE001 - audio is best-effort
                print(f"Audio remux failed; keeping silent video: {error}")
        self.container.close()
        self._closed = True


def extract_audio_frames(
    video_path: Path, *, start_seconds: float | None, end_seconds: float | None
) -> list[Any] | None:
    """Best-effort decode of the audio track within [start, end) seconds."""
    try:
        import av

        with av.open(str(video_path)) as container:
            audio = container.streams.audio[0]
            frames = []
            for frame in container.decode(audio):
                if frame is None or frame.pts is None:
                    continue
                seconds = float(frame.pts * audio.time_base)
                if start_seconds is not None and seconds < start_seconds - 0.5:
                    continue
                if end_seconds is not None and seconds >= end_seconds:
                    break
                frames.append(frame)
            return frames if frames else None
    except Exception as error:  # noqa: BLE001 - audio is optional
        print(f"Audio extraction unavailable ({error}); output will be silent.")
        return None


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a full annotated SAM 3 text-prompted video demo."
    )
    parser.add_argument("--video", default=str(DEFAULT_VIDEO))
    parser.add_argument("--text-prompt", default="person")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--overlay-alpha", type=float, default=0.45)
    parser.add_argument("--clip-start-sec", type=float, default=34.0)
    parser.add_argument("--clip-end-sec", type=float, default=43.0)
    parser.add_argument(
        "--min-full-video-ram-gib",
        type=float,
        default=18.0,
        help="Attempt the full video only when available system RAM is at least this (default: 18).",
    )
    parser.add_argument("--keyframe-count", type=int, default=6)
    parser.add_argument("--no-audio", action="store_true")
    return parser.parse_args(argv)


def close_session_quietly(predictor: Any, session_id: str | None) -> None:
    if session_id is None:
        return
    try:
        predictor.handle_request({"type": "close_session", "session_id": session_id})
    except Exception as error:  # noqa: BLE001
        print(f"close_session cleanup warning: {error}")


def shutdown_predictor_quietly(predictor: Any) -> None:
    try:
        predictor.shutdown()
    except Exception as error:  # noqa: BLE001
        print(f"predictor.shutdown cleanup warning: {error}")


def run(args: argparse.Namespace) -> Path:
    video_path = require_file(resolve_input_path(args.video), "Input video")
    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    keyframe_dir = output_dir / "keyframes"
    keyframe_dir.mkdir(parents=True, exist_ok=True)

    # --- Resource preflight -------------------------------------------------
    print("[1/6] Probing video and system resources ...")
    video_info = probe_video(video_path)
    ram_total_gib, ram_available_gib = read_system_ram_gib()
    device = torch.device("cuda", torch.cuda.current_device())
    gpu_free_bytes, gpu_total_bytes = torch.cuda.mem_get_info(device)
    estimated_frame_storage_gib = (
        video_info["frame_count"] * FRAME_STORAGE_BYTES / 1024**3
    )
    use_full_video = (
        ram_available_gib >= args.min_full_video_ram_gib
        and estimated_frame_storage_gib + SAFETY_MARGIN_GIB <= ram_available_gib
    )
    mode = "full_video" if use_full_video else "clip_34_43s"
    decision = {
        "mode": mode,
        "video_info": video_info,
        "system_ram_total_gib": round(ram_total_gib, 3),
        "system_ram_available_gib": round(ram_available_gib, 3),
        "gpu_free_gib": round(gpu_free_bytes / 1024**3, 3),
        "gpu_total_gib": round(gpu_total_bytes / 1024**3, 3),
        "estimated_preprocessed_frame_storage_gib": round(estimated_frame_storage_gib, 3),
        "min_full_video_ram_gib": args.min_full_video_ram_gib,
        "safety_margin_gib": SAFETY_MARGIN_GIB,
    }
    print(
        f"    video: {video_info['frame_count']} frames @ {video_info['fps']} fps, "
        f"{video_info['width']}x{video_info['height']}, {video_info['duration_seconds']}s"
    )
    print(
        f"    RAM avail={ram_available_gib:.2f} GiB (threshold {args.min_full_video_ram_gib}), "
        f"GPU free={gpu_free_bytes / 1024**3:.2f} GiB -> mode={mode}"
    )

    # --- Input resource for the predictor ----------------------------------
    frame_reader: Iterator[np.ndarray]
    if use_full_video:
        resource_path = str(video_path)
        clip_start = clip_end = None

        def read_original_frames() -> Iterator[np.ndarray]:
            from torchvision.io import VideoReader

            reader = VideoReader(str(video_path), stream="video", num_threads=1)
            for packet in reader:
                yield (
                    packet["data"].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
                )

        frame_reader = read_original_frames()
    else:
        clip_dir = output_dir / "input_clip_34_43s"
        clip_frames = extract_clip_frames(
            video_path,
            clip_dir,
            fps=video_info["fps"],
            start_seconds=args.clip_start_sec,
            end_seconds=args.clip_end_sec,
        )
        resource_path = str(clip_dir)
        clip_start, clip_end = args.clip_start_sec, args.clip_end_sec

        def read_clip_frames() -> Iterator[np.ndarray]:
            for path in clip_frames:
                yield np.asarray(Image.open(path).convert("RGB"))

        frame_reader = read_clip_frames()
        decision["clip_frame_count"] = len(clip_frames)
        print(f"    prepared {len(clip_frames)}-frame clip in {clip_dir}")

    # --- Model --------------------------------------------------------------
    print("[2/6] Loading official SAM 3 video predictor ...")
    reset_gpu_peak(device)
    ram_sampler = RamPeakSampler()
    ram_sampler.start()
    model_load_started = time.perf_counter()
    predictor = build_sam3_video_predictor(
        checkpoint_path=str(args.checkpoint),
        gpus_to_use=[device.index],
        async_loading_frames=False,
        video_loader_type="cv2",
        compile=False,
    )
    # Check-then-set (never guess): enable tracker output offloading only when
    # the attribute actually exists on this official predictor object.
    output_offload_supported = hasattr(predictor, "offload_output_to_cpu_for_eval")
    if output_offload_supported:
        predictor.offload_output_to_cpu_for_eval = True
    model_load_seconds = time.perf_counter() - model_load_started
    synchronize(device)
    print(
        f"    model load {model_load_seconds:.2f}s | "
        f"offload_output_to_cpu_for_eval supported={output_offload_supported}"
    )

    session_id: str | None = None
    frames_json: list[dict[str, Any]] = []
    writer: StreamingVideoWriter | None = None
    propagate_seconds = 0.0
    encoding_seconds = 0.0
    encoded_frames = 0
    stage = "setup"
    try:
        # --- Session --------------------------------------------------------
        stage = "start_session"
        print("[3/6] Starting video session with CPU offloading ...")
        session_started = time.perf_counter()
        response = predictor.handle_request(
            {
                "type": "start_session",
                "resource_path": resource_path,
                "offload_video_to_cpu": True,
                "offload_state_to_cpu": True,
            }
        )
        session_id = response["session_id"]
        session_seconds = time.perf_counter() - session_started
        print(f"    session ready in {session_seconds:.2f}s (id={session_id})")

        # --- Text prompt ----------------------------------------------------
        stage = "add_prompt"
        prompt_started = time.perf_counter()
        predictor.handle_request(
            {
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": 0,
                "text": args.text_prompt,
                "output_prob_thresh": args.confidence_threshold,
            }
        )
        prompt_seconds = time.perf_counter() - prompt_started
        print(f"    text prompt '{args.text_prompt}' added in {prompt_seconds:.2f}s")

        # --- Streaming propagation + rendering ------------------------------
        stage = "propagate_in_video"
        print("[4/6] Propagating and rendering (streaming) ...")
        audio_frames = None
        if not args.no_audio and video_info["has_audio"]:
            audio_frames = extract_audio_frames(
                video_path, start_seconds=clip_start, end_seconds=clip_end
            )
        first_frame = next(frame_reader)
        writer = StreamingVideoWriter(
            output_dir / "annotated_video.mp4",
            width=first_frame.shape[1],
            height=first_frame.shape[0],
            fps=video_info["fps"],
            audio_frames=audio_frames,
        )
        frame_queue: list[np.ndarray] = [first_frame]

        propagate_started = time.perf_counter()
        expected_frames = (
            video_info["frame_count"] if use_full_video else len(clip_frames)
        )
        keyframe_indices = {
            round(index * (expected_frames - 1) / max(1, args.keyframe_count - 1))
            for index in range(args.keyframe_count)
        }
        unique_object_ids: set[int] = set()
        for stream_response in predictor.handle_stream_request(
            {
                "type": "propagate_in_video",
                "session_id": session_id,
                "propagation_direction": "forward",
                "output_prob_thresh": args.confidence_threshold,
            }
        ):
            if frame_queue:
                frame_array = frame_queue.pop(0)
            else:
                frame_array = next(frame_reader)
            frame_index = int(stream_response["frame_index"])
            rendered, instances = render_frame(
                frame_array,
                stream_response["outputs"],
                frame_index=frame_index,
                overlay_alpha=args.overlay_alpha,
            )
            unique_object_ids.update(instance["object_id"] for instance in instances)
            encode_started = time.perf_counter()
            writer.write(rendered)
            encoding_seconds += time.perf_counter() - encode_started
            encoded_frames += 1
            frames_json.append(
                {
                    "frame_index": frame_index,
                    "instances": instances,
                }
            )
            if frame_index in keyframe_indices:
                Image.fromarray(rendered).save(
                    keyframe_dir / f"frame_{frame_index:05d}.jpg", quality=92
                )
            if encoded_frames % 25 == 0:
                print(
                    f"    rendered {encoded_frames}/{expected_frames} frames "
                    f"({time.perf_counter() - propagate_started:.1f}s)"
                )
        propagate_seconds = time.perf_counter() - propagate_started

        stage = "close_session"
        print("[5/6] Closing session and finalizing MP4 ...")
        writer.close()
        close_session_quietly(predictor, session_id)
        session_id = None

        stage = "shutdown"
        shutdown_predictor_quietly(predictor)

        gpu = gpu_snapshot(device)
        ram_sampler.stop()
        results = {
            "experiment": "sam3_full_video_text_demo",
            "status": "completed",
            "input": {
                "video": str(video_path),
                "text_prompt": args.text_prompt,
                "confidence_threshold": args.confidence_threshold,
                "overlay_alpha": args.overlay_alpha,
            },
            "resource_decision": decision,
            "outputs": {
                "annotated_video": str(output_dir / "annotated_video.mp4"),
                "keyframes_dir": str(keyframe_dir),
                "frame_count": encoded_frames,
                "unique_object_ids": sorted(unique_object_ids),
                "audio_preserved": bool(audio_frames) and writer.audio_stream is not None,
            },
            "api_sequence": [
                "build_sam3_video_predictor",
                "start_session(offload_video_to_cpu=True, offload_state_to_cpu=True)",
                "add_prompt(text)",
                "propagate_in_video",
                "close_session",
                "predictor.shutdown",
            ],
            "memory_configuration": {
                "offload_video_to_cpu": True,
                "offload_state_to_cpu": True,
                "offload_output_to_cpu_for_eval": output_offload_supported,
                "forward_backbone_per_frame_for_eval": True,
                "resolution_or_fps_or_tracker_changed": False,
            },
            "runtime": {
                "model_load_seconds": round(model_load_seconds, 3),
                "start_session_seconds": round(session_seconds, 3),
                "add_text_prompt_seconds": round(prompt_seconds, 3),
                "propagate_and_render_seconds": round(propagate_seconds, 3),
                "video_encoding_seconds": round(encoding_seconds, 3),
                "total_frames": encoded_frames,
                "mean_seconds_per_frame": round(
                    propagate_seconds / max(1, encoded_frames), 4
                ),
                "gpu_peak_allocated_gib": round(gpu["peak_allocated_gib"], 3),
                "gpu_peak_reserved_gib": round(gpu["peak_reserved_gib"], 3),
                "system_ram_total_gib": round(ram_sampler.total_gib, 3),
                "system_ram_peak_used_gib": round(ram_sampler.peak_used_gib, 3),
            },
            "frames": frames_json,
        }
        write_json(output_dir / "results.json", results)
        print("[6/6] Done.")
        print(f"    video:   {output_dir / 'annotated_video.mp4'}")
        print(f"    results: {output_dir / 'results.json'}")
        print(
            f"    frames={encoded_frames} | propagate={propagate_seconds:.1f}s | "
            f"mean={propagate_seconds / max(1, encoded_frames):.3f}s/frame | "
            f"GPU peak={gpu['peak_allocated_gib']:.2f}/{gpu['peak_reserved_gib']:.2f} GiB | "
            f"RAM peak={ram_sampler.peak_used_gib:.2f} GiB"
        )
        return output_dir
    except Exception as error:  # noqa: BLE001
        print(f"FAILED during {stage}: {error}")
        traceback.print_exc()
        if writer is not None:
            try:
                writer.close()
            except Exception:  # noqa: BLE001
                pass
        close_session_quietly(predictor, session_id)
        shutdown_predictor_quietly(predictor)
        ram_sampler.stop()
        gpu = gpu_snapshot(device)
        error_record = {
            "experiment": "sam3_full_video_text_demo",
            "status": "failed",
            "failed_stage": stage,
            "cuda_oom": is_cuda_oom(error),
            "error": str(error),
            "traceback": traceback.format_exc(),
            "resource_decision": decision,
            "rendered_frames_before_failure": encoded_frames,
            "gpu_peak_allocated_gib": round(gpu["peak_allocated_gib"], 3),
            "system_ram_peak_used_gib": round(ram_sampler.peak_used_gib, 3),
        }
        write_json(output_dir / "results.json", error_record)
        raise


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"Output directory exists and is not empty: {output_dir}")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
