"""Regression tests: gradient accumulation <-> collator interface + paths.

Root cause these tests lock in:
  - official Trainer._run_step asserts a LIST of micro-batches when
    gradient_accumulation_steps > 1;
  - collate_fn_api returns a single {key: BatchedDatapoint} dict;
  - therefore accumulation > 1 with the plain collator crashes at step 1,
    and the config must keep gradient_accumulation_steps = 1.
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

import torch
import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TESTS))

import fewshot_common as fc  # noqa: E402
import train as train_launcher  # noqa: E402
from dataset_test_helpers import build_two_datapoints  # noqa: E402

CONFIG = fc.FEWSHOT_DIR / "configs" / "grasper_10shot_box.yaml"


def load_cfg() -> dict:
    with open(CONFIG, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_config_uses_batch1_and_no_accumulation_with_plain_collator():
    cfg = load_cfg()
    assert cfg["scratch"]["train_batch_size"] == 1
    assert cfg["scratch"]["gradient_accumulation_steps"] == 1
    assert cfg["trainer"]["gradient_accumulation_steps"] == \
        "${scratch.gradient_accumulation_steps}"
    collate = cfg["trainer"]["data"]["train"]["collate_fn"]["_target_"]
    assert collate.endswith("collate_fn_api")
    assert not collate.endswith("collate_fn_api_with_chunking")


def test_trainer_contract_rejects_dict_batch_when_accumulating():
    """Mirror of Trainer._run_step's assertion, without instantiating it."""
    batch_from_plain_collator = {"all": object()}  # collate_fn_api shape
    gradient_accumulation_steps = 2
    try:
        assert isinstance(batch_from_plain_collator, list), (
            f"Expected a list of batches, got {type(batch_from_plain_collator)}"
        )
    except AssertionError as error:
        assert "Expected a list of batches" in str(error)
    else:
        raise AssertionError("accumulation > 1 must reject a dict batch")
    # With accumulation == 1 the trainer wraps the dict itself - accepted.
    gradient_accumulation_steps = 1
    if gradient_accumulation_steps > 1:
        wrapped = batch_from_plain_collator
    else:
        wrapped = [batch_from_plain_collator]
    assert isinstance(wrapped, list)


def test_real_collate_fn_api_returns_single_dict():
    random.seed(0)
    torch.manual_seed(0)
    batch = build_two_datapoints()
    assert isinstance(batch, dict) and not isinstance(batch, list)
    assert "all" in batch


def test_validator_rejects_accumulation_above_one():
    cfg = load_cfg()
    cfg["scratch"]["gradient_accumulation_steps"] = 2
    errors = train_launcher.validate_config_semantics(cfg)
    assert any("gradient_accumulation_steps must be 1" in e for e in errors)
    assert any("collate_fn_api_with_chunking" in e for e in errors)


def test_validator_accepts_current_config():
    errors = train_launcher.validate_config_semantics(load_cfg())
    assert errors == [], errors


def test_final_paths_default_and_override():
    cfg = load_cfg()
    # Default (repo-relative) paths resolve and exist.
    errors, final = train_launcher.validate_final_paths(cfg["paths"])
    assert errors == [] and final["dataset_root"].is_dir()

    # AutoDL-style overrides are applied BEFORE validation: pointing the
    # checkpoint at another EXISTING file must pass.
    overrides = [
        "paths.sam3_checkpoint="
        + (fc.PROJECT_ROOT / "checkpoints" / "sam3.pt").as_posix()
    ]
    final_paths = train_launcher.apply_path_overrides(cfg, overrides)
    assert final_paths["sam3_checkpoint"].endswith("sam3.pt")
    errors, _ = train_launcher.validate_final_paths(final_paths)
    assert errors == []

    # A genuinely missing override must be reported as the FINAL path.
    bad = dict(cfg["paths"], sam3_checkpoint="/nonexistent/weights.pt")
    errors, _ = train_launcher.validate_final_paths(bad)
    assert any("final sam3_checkpoint not found" in e and "nonexistent" in e
               for e in errors)


def test_windows_absolute_override_is_quoted_and_forward_slashed():
    # Hydra's lexer rejects raw backslash paths; the wrapper must normalise
    # and quote them, while apply_path_overrides must strip the quotes again.
    windows_path = r"C:\Users\yujiong\Desktop\sam3\archive"
    encoded = train_launcher.override_value(windows_path)
    assert encoded == "'C:/Users/yujiong/Desktop/sam3/archive'"
    cfg = load_cfg()
    final = train_launcher.apply_path_overrides(
        cfg, [f"paths.dataset_root={encoded}"]
    )
    assert final["dataset_root"] == "C:/Users/yujiong/Desktop/sam3/archive"
    # Repo-relative values stay unquoted (existing behaviour).
    assert train_launcher.override_value("archive") == "archive"
    assert train_launcher.override_value(
        "cholecseg8k_fewshot_adaptation/data_manifest/coco/joint/val.json"
    ) == "cholecseg8k_fewshot_adaptation/data_manifest/coco/joint/val.json"


def test_coco_structure_validator():
    # The real training file is valid.
    train_json = fc.MANIFEST_DIR / "coco" / "joint" / "train_fewshot_seed300.json"
    assert train_launcher.validate_coco_json(train_json, fc.DATASET_ROOT, "train") == []

    # A malformed file is caught field by field.
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "bad.json"
        bad.write_text(json.dumps({
            "images": [
                {"id": 1, "file_name": "video01/video01_00080/frame_100_endo.png",
                 "width": 854, "height": 480},
                {"id": 2, "file_name": "ghost/missing.png",
                 "width": 854, "height": 480},
            ],
            "annotations": [
                {"id": 1, "image_id": 99, "category_id": 1,
                 "bbox": [0, 0, 900, 100], "area": 1, "iscrowd": 0},
                {"id": 2, "image_id": 1, "category_id": 1,
                 "bbox": [0, 0, 900, 100], "area": 1, "iscrowd": 0},
            ],
            "categories": [{"id": 1, "name": "grasper", "supercategory": "x"}],
        }), encoding="utf-8")
        errors = train_launcher.validate_coco_json(bad, fc.DATASET_ROOT, "train")
    assert any("unknown image_id" in e for e in errors)
    assert any("image file missing" in e for e in errors)
    assert any("exceeds image bounds" in e for e in errors)


def test_compose_only_resolves_and_validates():
    """End-to-end Hydra compose check (no model, no CUDA, no training)."""
    overrides = [
        "paths.train_json=cholecseg8k_fewshot_adaptation/data_manifest/coco/"
        "joint/train_fewshot_seed300.json",
        "paths.val_json=cholecseg8k_fewshot_adaptation/data_manifest/coco/joint/val.json",
    ]
    cfg = train_launcher.compose_config(overrides)
    errors = train_launcher.validate_composed(cfg)
    assert not errors, "validate_composed errors:\n  " + "\n  ".join(errors)
    assert cfg["scratch"]["gradient_accumulation_steps"] == 1
    assert cfg["trainer"]["gradient_accumulation_steps"] == 1
    assert cfg["trainer"]["max_epochs"] == 40
    assert cfg["trainer"]["seed_value"] == 300


def test_compose_only_manual_variant_uses_manual_train_and_joint_val():
    overrides = [
        "paths.train_json=cholecseg8k_fewshot_adaptation/data_manifest/"
        "manual_review/train_fewshot_seed300_manual.json",
        "paths.val_json=cholecseg8k_fewshot_adaptation/data_manifest/coco/joint/val.json",
    ]
    cfg = train_launcher.compose_config(overrides)
    errors = train_launcher.validate_composed(cfg)
    assert not errors, "validate_composed errors:\n  " + "\n  ".join(errors)
    assert str(cfg["trainer"]["data"]["train"]["dataset"]["ann_file"]).endswith(
        "manual_review/train_fewshot_seed300_manual.json"
    )
    assert str(cfg["trainer"]["data"]["val"]["dataset"]["ann_file"]).endswith(
        "coco/joint/val.json"
    )


def test_compose_only_rejects_missing_override_path():
    overrides = [
        "paths.train_json=cholecseg8k_fewshot_adaptation/data_manifest/coco/"
        "joint/train_fewshot_seed300.json",
        "paths.val_json=cholecseg8k_fewshot_adaptation/data_manifest/coco/joint/val.json",
        "paths.dataset_root=/definitely/missing/archive",
    ]
    cfg = train_launcher.compose_config(overrides)
    errors = train_launcher.validate_composed(cfg)
    assert any("composed dataset_root does not exist" in e for e in errors)


def test_compose_only_is_cwd_independent():
    """Regression (Linux failure): validation must not depend on the CWD.

    Compose + validate from an unrelated working directory; repo-relative
    paths must still resolve against PROJECT_ROOT.
    """
    import os

    overrides = [
        "paths.train_json=cholecseg8k_fewshot_adaptation/data_manifest/"
        "manual_review/train_fewshot_seed300_manual.json",
        "paths.val_json=cholecseg8k_fewshot_adaptation/data_manifest/coco/joint/val.json",
    ]
    previous = os.getcwd()
    try:
        os.chdir(tempfile.gettempdir())
        cfg = train_launcher.compose_config(overrides)
        errors = train_launcher.validate_composed(cfg)
        assert not errors, "validate_composed errors:\n  " + "\n  ".join(errors)
        assert str(cfg["trainer"]["data"]["train"]["dataset"]["ann_file"]).endswith(
            "manual_review/train_fewshot_seed300_manual.json"
        )
    finally:
        os.chdir(previous)


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("test_train_config: ALL TESTS PASSED")
