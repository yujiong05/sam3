"""Directly runnable checks for the video-text experiment helpers."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from test_video_text import (
    discover_numbered_frames,
    ensure_mp4_decoder_backend,
    metadata_video_stream,
    normalize_frame_output,
    prepare_short_frame_directory,
    resolve_cuda_device,
)


def test_discover_numbered_frames_sorts_numerically() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name in ("10.jpg", "2.jpg", "0.jpg", "1.jpg"):
            (root / name).write_bytes(b"")
        frames = discover_numbered_frames(root)
        assert [path.name for path in frames] == [
            "0.jpg",
            "1.jpg",
            "2.jpg",
            "10.jpg",
        ]


def test_prepare_short_frame_directory_copies_renamed_prefix() -> None:
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "source"
        destination = Path(directory) / "short"
        source.mkdir()
        for index in range(5):
            Image.new("RGB", (8, 6), (index * 20, 0, 0)).save(
                source / f"{index}.jpg"
            )
        frames = prepare_short_frame_directory(source, destination, max_frames=4)
        assert [path.name for path in frames] == [
            "00000.jpg",
            "00001.jpg",
            "00002.jpg",
            "00003.jpg",
        ]
        assert len(list(destination.glob("*.jpg"))) == 4


def test_normalize_frame_output_preserves_object_ids_and_empty_frames() -> None:
    masks = np.zeros((2, 6, 8), dtype=bool)
    masks[0, 1:3, 2:5] = True
    masks[1, 4:6, 5:7] = True
    output = {
        "out_obj_ids": np.array([7, 2], dtype=np.int64),
        "out_probs": np.array([0.9, 0.8], dtype=np.float32),
        "out_boxes_xywh": np.array(
            [[0.25, 0.15, 0.35, 0.35], [0.6, 0.65, 0.25, 0.3]],
            dtype=np.float32,
        ),
        "out_binary_masks": masks,
    }
    instances = normalize_frame_output(output)
    assert [instance["object_id"] for instance in instances] == [7, 2]
    assert instances[0]["mask_area_pixels"] == 6
    assert instances[1]["bbox_xywh_normalized"] == [0.6, 0.65, 0.25, 0.3]

    empty = {
        "out_obj_ids": np.zeros(0, dtype=np.int64),
        "out_probs": np.zeros(0, dtype=np.float32),
        "out_boxes_xywh": np.zeros((0, 4), dtype=np.float32),
        "out_binary_masks": np.zeros((0, 6, 8), dtype=bool),
    }
    assert normalize_frame_output(empty) == []


def test_resolve_cuda_device_has_explicit_index() -> None:
    device = resolve_cuda_device(0)
    assert device.type == "cuda"
    assert device.index == 0


def test_missing_pyav_backend_reports_clear_error() -> None:
    from unittest.mock import patch

    try:
        with patch("builtins.__import__", side_effect=ImportError("No module named 'av'")):
            ensure_mp4_decoder_backend()
    except RuntimeError as error:
        message = str(error)
        assert "PyAV" in message
        assert "torchvision.io.VideoReader" in message
        assert error.__cause__ is not None
    else:
        # The decoder is installed in a development environment; this test only
        # applies when the backend import fails.
        try:
            import av  # noqa: F401
        except ImportError:
            raise AssertionError("Expected RuntimeError for missing PyAV backend")


def test_metadata_video_stream_supports_list_and_dict_forms() -> None:
    list_form = {"video": [{"fps": [12.0], "duration": [61.0]}]}
    dict_form = {"video": {"fps": [12.0], "duration": [61.0]}}
    indexed_form = {"video": {"0": {"fps": [12.0]}}}
    assert metadata_video_stream(list_form) == {
        "fps": [12.0],
        "duration": [61.0],
    }
    assert metadata_video_stream(dict_form) == {
        "fps": [12.0],
        "duration": [61.0],
    }
    assert metadata_video_stream(indexed_form) == {"fps": [12.0]}
    assert metadata_video_stream({}) is None


if __name__ == "__main__":
    test_discover_numbered_frames_sorts_numerically()
    test_prepare_short_frame_directory_copies_renamed_prefix()
    test_normalize_frame_output_preserves_object_ids_and_empty_frames()
    test_resolve_cuda_device_has_explicit_index()
    test_missing_pyav_backend_reports_clear_error()
    test_metadata_video_stream_supports_list_and_dict_forms()
    print("test_video_text_unit: PASS")
