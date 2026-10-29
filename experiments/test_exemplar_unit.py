"""Directly runnable regression checks for exemplar experiment reporting."""

from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image

from test_exemplar import (
    detail_set_changes,
    parse_expected_size,
    save_prompt_preview,
    validate_expected_image_size,
)


def test_expected_size_parsing_and_validation() -> None:
    assert parse_expected_size("1280x720") == (1280, 720)
    validate_expected_image_size((1280, 720), (1280, 720))
    for invalid in ("720", "1280x", "1280x720x3", "ax720", "0x720", "1280x0"):
        try:
            parse_expected_size(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {invalid!r}")
    try:
        validate_expected_image_size((1280, 720), (1024, 768))
    except ValueError as error:
        assert "1280x720" in str(error)
        assert "1024x768" in str(error)
    else:
        raise AssertionError("Mismatched image size must fail")


def test_detail_set_changes_includes_complete_instances() -> None:
    previous = [
        {
            "instance_id": 0,
            "score": 0.8,
            "bbox_xyxy": [0.0, 0.0, 10.0, 10.0],
            "mask_file": "a.png",
        },
        {
            "instance_id": 1,
            "score": 0.7,
            "bbox_xyxy": [20.0, 0.0, 30.0, 10.0],
            "mask_file": "b.png",
        },
    ]
    current = [
        {
            "instance_id": 0,
            "score": 0.9,
            "bbox_xyxy": [1.0, 1.0, 11.0, 11.0],
            "mask_file": "c.png",
        },
        {
            "instance_id": 2,
            "score": 0.6,
            "bbox_xyxy": [40.0, 0.0, 50.0, 10.0],
            "mask_file": "d.png",
        },
    ]
    matching = {
        "added_instance_ids": [2],
        "removed_instance_ids": [1],
        "matched": [],
    }
    details = detail_set_changes(previous, current, matching)
    assert details["added"][0]["instance_id"] == 2
    assert details["added"][0]["mask_file"] == "d.png"
    assert details["removed"][0]["instance_id"] == 1
    assert details["removed"][0]["mask_file"] == "b.png"


def test_prompt_preview_is_saved() -> None:
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "nested" / "prompt_boxes.png"
        image = Image.new("RGB", (40, 30), "black")
        save_prompt_preview(
            image,
            output,
            positive_boxes=[(1, 2, 10, 8)],
            negative_boxes=[(20, 3, 10, 9)],
        )
        assert output.is_file()
        assert Image.open(output).size == (40, 30)


if __name__ == "__main__":
    test_expected_size_parsing_and_validation()
    test_detail_set_changes_includes_complete_instances()
    test_prompt_preview_is_saved()
    print("test_exemplar_unit: PASS")
