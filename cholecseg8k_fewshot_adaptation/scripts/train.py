"""Guarded launcher for the official SAM 3 training pipeline.

The official entry point ``sam3/train/train.py`` resolves configs through the
``sam3.train`` config module and cannot load a YAML outside ``sam3/`` (which
we must not modify).  This wrapper therefore uses Hydra's
``initialize_config_dir`` on OUR config directory and then calls the official
``single_node_runner`` unchanged - the executed training code is 100%
upstream.

Validation order (important for AutoDL overrides):
    1. build the CLI overrides -> the FINAL effective paths,
    2. validate config semantics (batch / accumulation / checkpointing),
    3. validate the final dataset root, checkpoint, and BPE paths,
    4. validate the final train/val COCO JSONs (structure + file existence).

Default behaviour is DRY-RUN.  Training only starts with --run (refused on
Windows).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import yaml

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import fewshot_common as fc  # noqa: E402

CONFIG_PATH = fc.FEWSHOT_DIR / "configs" / "grasper_10shot_box.yaml"


def check(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def build_overrides(args) -> list[str]:
    if args.bbox_method == "manual":
        train_json = (fc.MANIFEST_DIR / "manual_review"
                      / "train_fewshot_seed300_manual.json")
        # Manual grouping is defined for the 10 training positives; the val
        # split stays the method-A joint monitoring set.
        val_json = fc.MANIFEST_DIR / "coco" / "joint" / "val.json"
    else:
        method_dir = "joint" if args.bbox_method == "joint" else "components_min32"
        coco_dir = fc.MANIFEST_DIR / "coco" / method_dir
        train_json = coco_dir / "train_fewshot_seed300.json"
        val_json = coco_dir / "val.json"
    overrides = [
        # Keep overrides repo-relative: the same command works on Windows and
        # on the AutoDL Linux machine after upload.
        "paths.train_json=" + train_json.relative_to(fc.PROJECT_ROOT).as_posix(),
        "paths.val_json=" + val_json.relative_to(fc.PROJECT_ROOT).as_posix(),
    ]
    if args.dataset_root:
        overrides.append(f"paths.dataset_root={override_value(args.dataset_root)}")
    if args.sam3_checkpoint:
        overrides.append(f"paths.sam3_checkpoint={override_value(args.sam3_checkpoint)}")
    if args.bpe_path:
        overrides.append(f"paths.bpe_path={override_value(args.bpe_path)}")
    if args.experiment_log_dir:
        overrides.append(
            f"paths.experiment_log_dir={override_value(args.experiment_log_dir)}"
        )
    if args.num_train_workers is not None:
        overrides.append(f"scratch.num_train_workers={args.num_train_workers}")
    return overrides


def override_value(value: str) -> str:
    """Make a CLI value safe for Hydra's override grammar.

    Hydra's lexer rejects Windows backslash paths; normalise to forward
    slashes and quote values containing ':', quotes, or whitespace.  Repo
    relative paths stay unquoted (hydra parses them natively).
    """
    normalized = value.replace("\\", "/")
    if any(ch in normalized for ch in ": '\""):
        return "'" + normalized.replace("'", "\\'") + "'"
    return normalized


def apply_path_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Apply only paths.* overrides so validation sees the FINAL values."""
    final = dict(cfg.get("paths", {}))
    for override in overrides:
        if not override.startswith("paths."):
            continue
        key, _, value = override.partition("=")
        final[key[len("paths."):]] = value.strip("'\"")
    return final


def resolve_path(value: str, base: Path = fc.PROJECT_ROOT) -> Path:
    """Resolve a config path; repo-relative stays portable, absolute passes."""
    path = Path(value)
    return path if path.is_absolute() else base / path


def validate_config_semantics(cfg: dict) -> list[str]:
    errors: list[str] = []
    scratch = cfg["scratch"]
    trainer = cfg["trainer"]

    check(scratch["train_batch_size"] == 1,
          "scratch.train_batch_size must be 1 (official few-shot recipe, "
          "single-GPU memory)", errors)
    check(scratch["gradient_accumulation_steps"] == 1,
          "scratch.gradient_accumulation_steps must be 1: official "
          "Trainer._run_step asserts a LIST of micro-batches when it is > 1, "
          "but collate_fn_api returns a single dict, and the accumulated "
          "loss is summed (2x effective LR vs true batch 2)", errors)
    check(trainer["gradient_accumulation_steps"] == "${scratch.gradient_accumulation_steps}",
          "trainer.gradient_accumulation_steps must track the scratch value", errors)
    train_collate = trainer["data"]["train"]["collate_fn"]["_target_"]
    accum = scratch["gradient_accumulation_steps"]
    check(accum == 1 or train_collate.endswith("collate_fn_api_with_chunking"),
          "gradient accumulation > 1 requires collate_fn_api_with_chunking "
          "(list of micro-batches); keep accum=1 with plain collate_fn_api", errors)
    check(trainer["model"]["load_from_HF"] is False,
          "trainer.model.load_from_HF must be False (no HuggingFace download)", errors)
    check(trainer["model"]["checkpoint_path"] == "${paths.sam3_checkpoint}",
          "trainer.model must initialise from the local checkpoint", errors)
    check(cfg["paths"]["sam3_checkpoint"] == "checkpoints/sam3.pt",
          "paths.sam3_checkpoint must default to the local checkpoint "
          "(CLI overrides are validated after resolution)", errors)
    check(trainer["model"]["enable_segmentation"] == "${scratch.enable_segmentation}"
          and scratch["enable_segmentation"] is False,
          "BBox-only stage must set scratch.enable_segmentation=False", errors)
    check(trainer["model"]["eval_mode"] is False,
          "trainer.model.eval_mode must be False for training", errors)
    check(trainer["skip_saving_ckpts"] is False,
          "trainer.skip_saving_ckpts must be False (we need the weights!)", errors)
    check(scratch["max_data_epochs"] == 40,
          "40 epochs per the paper's few-shot adaptation protocol "
          "(20 images/epoch -> 800 forward passes -> 800 optimizer updates)", errors)
    check(cfg["launcher"]["gpus_per_node"] == 1,
          "launcher.gpus_per_node must be 1 for the 3090/4090 launch", errors)
    check(cfg["submitit"]["use_cluster"] is False,
          "submitit.use_cluster must be False (local single GPU)", errors)
    check(trainer["checkpoint"]["save_freq"] == 0,
          "rolling checkpoint.pt after every epoch keeps resume safe", errors)
    check(40 in trainer["checkpoint"]["save_list"],
          "epoch-40 snapshot must be kept", errors)
    check(trainer["seed_value"] == 300, "seed must be 300", errors)
    return errors


def validate_final_paths(paths: dict) -> tuple[list[str], dict[str, Path]]:
    errors: list[str] = []
    final = {
        "dataset_root": resolve_path(paths["dataset_root"]),
        "sam3_checkpoint": resolve_path(paths["sam3_checkpoint"]),
        "bpe_path": resolve_path(paths["bpe_path"]),
        "train_json": resolve_path(paths["train_json"]),
        "val_json": resolve_path(paths["val_json"]),
    }
    for name, path in final.items():
        check(path.exists(), f"final {name} not found: {path}", errors)
    return errors, final


def validate_coco_json(path: Path, dataset_root: Path, split: str) -> list[str]:
    errors: list[str] = []
    try:
        with path.open("r", encoding="utf-8") as f:
            coco = json.load(f)
    except (OSError, json.JSONDecodeError) as error:
        return [f"{split} COCO JSON unreadable ({path}): {error}"]

    for key in ("images", "annotations", "categories"):
        check(key in coco, f"{split} COCO JSON missing '{key}' key", errors)
    if errors:
        return errors

    categories = {c["id"]: c["name"] for c in coco["categories"]}
    check(len(categories) == 1 and "grasper" in categories.values(),
          f"{split} categories must be exactly [grasper], got {categories}", errors)

    image_ids = {image["id"] for image in coco["images"]}
    check(len(image_ids) == len(coco["images"]),
          f"{split} image ids are not unique", errors)
    for image in coco["images"]:
        for key in ("id", "file_name", "width", "height"):
            check(key in image, f"{split} image missing '{key}': {image}", errors)
        image_file = dataset_root / image["file_name"]
        check(image_file.exists(),
              f"{split} image file missing under dataset root: {image_file}", errors)

    images_by_id = {image["id"]: image for image in coco["images"]}
    for ann in coco["annotations"]:
        check(ann["image_id"] in image_ids,
              f"{split} annotation references unknown image_id {ann['image_id']}", errors)
        check(ann["category_id"] in categories,
              f"{split} annotation references unknown category {ann['category_id']}", errors)
        bbox = ann.get("bbox")
        check(isinstance(bbox, list) and len(bbox) == 4
              and all(isinstance(v, (int, float)) and v >= 0 for v in bbox),
              f"{split} annotation bbox must be absolute xywh >= 0: {ann}", errors)
        if isinstance(bbox, list) and len(bbox) == 4 and ann["image_id"] in images_by_id:
            image = images_by_id[ann["image_id"]]
            check(bbox[0] + bbox[2] <= image["width"] + 1e-6
                  and bbox[1] + bbox[3] <= image["height"] + 1e-6,
                  f"{split} bbox exceeds image bounds: {ann}", errors)
    return errors


def validate(args) -> tuple[list[str], dict, dict[str, Path]]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    overrides = build_overrides(args)
    final_paths_raw = apply_path_overrides(cfg, overrides)

    errors = validate_config_semantics(cfg)
    path_errors, final = validate_final_paths(final_paths_raw)
    errors.extend(path_errors)
    if not path_errors:
        errors.extend(validate_coco_json(final["train_json"], final["dataset_root"], "train"))
        errors.extend(validate_coco_json(final["val_json"], final["dataset_root"], "val"))
    return errors, {"overrides": overrides, "paths": final_paths_raw}, final


def launch(overrides: list[str]) -> int:
    cfg = compose_config(overrides)
    from sam3.train.train import single_node_runner
    port = random.randint(10000, 65000)
    single_node_runner(cfg=cfg, main_port=port)
    return 0


def compose_config(overrides: list[str]):
    """Compose + FULLY resolve the config with the official resolvers.

    Uses the exact same mechanism as ``sam3/train/train.py`` (register_
    omegaconf_resolvers + Hydra compose); no model is instantiated and no
    CUDA/training is touched.
    """
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from sam3.train.utils.train_utils import register_omegaconf_resolvers

    try:
        register_omegaconf_resolvers()
    except Exception as error:  # already registered in this process
        print(f"(resolver registration: {error})")
    with initialize_config_dir(config_dir=str(fc.FEWSHOT_DIR / "configs"),
                               version_base="1.2"):
        cfg = compose(config_name=CONFIG_PATH.name, overrides=overrides)
    OmegaConf.resolve(cfg)  # fail fast on any unresolvable interpolation
    return cfg


def validate_composed(cfg) -> list[str]:
    """Check the RESOLVED values (post-interpolation) against the frozen plan."""
    errors: list[str] = []
    paths = cfg["paths"]
    # Resolved config values may be repo-relative; resolve them against the
    # PROJECT ROOT (not the current working directory!) so validation works
    # identically on Windows, Linux, and regardless of where tests run from.
    def resolved_path(value) -> Path:
        path = Path(str(value))
        return path if path.is_absolute() else fc.PROJECT_ROOT / path

    for name in ("dataset_root", "sam3_checkpoint", "bpe_path",
                 "train_json", "val_json"):
        path = resolved_path(paths[name])
        check(path.exists(), f"composed {name} does not exist: {path}", errors)

    trainer = cfg["trainer"]
    scratch = cfg["scratch"]
    check(str(trainer.model.checkpoint_path) == str(paths.sam3_checkpoint),
          "composed trainer.model.checkpoint_path != paths.sam3_checkpoint", errors)
    check(str(trainer.data.train.dataset.ann_file) == str(paths.train_json),
          "composed train ann_file != paths.train_json", errors)
    check(str(trainer.data.train.dataset.img_folder) == str(paths.dataset_root),
          "composed train img_folder != paths.dataset_root", errors)
    check(str(trainer.data.val.dataset.ann_file) == str(paths.val_json),
          "composed val ann_file != paths.val_json", errors)
    check(scratch.train_batch_size == 1, "composed train_batch_size != 1", errors)
    check(scratch.gradient_accumulation_steps == 1,
          "composed scratch gradient_accumulation_steps != 1", errors)
    check(trainer.gradient_accumulation_steps == 1,
          "composed trainer gradient_accumulation_steps != 1", errors)
    check(trainer.max_epochs == 40, "composed max_epochs != 40", errors)
    check(trainer.seed_value == 300, "composed seed != 300", errors)
    check(trainer.skip_saving_ckpts is False,
          "composed skip_saving_ckpts must be False", errors)
    check(trainer.model.enable_segmentation is False,
          "composed enable_segmentation must be False", errors)
    check(trainer.model.load_from_HF is False,
          "composed load_from_HF must be False", errors)
    check(trainer.model.eval_mode is False,
          "composed eval_mode must be False", errors)
    check(cfg.launcher.gpus_per_node == 1, "composed gpus_per_node != 1", errors)
    check(cfg.submitit.use_cluster is False, "composed use_cluster != False", errors)
    check(40 in list(trainer.checkpoint.save_list),
          "composed checkpoint.save_list must contain 40", errors)
    save_dir = resolved_path(trainer.checkpoint.save_dir)
    check(save_dir.parent.exists() or save_dir.exists(),
          f"composed checkpoint save_dir parent missing: {save_dir}", errors)
    return errors


def run_compose_only(args, overrides: list[str]) -> int:
    from omegaconf import OmegaConf

    cfg = compose_config(overrides)
    errors = validate_composed(cfg)
    if errors:
        print("COMPOSE-ONLY VALIDATION FAILED:")
        for error in errors:
            print(f"  - {error}")
        return 1
    yaml_text = OmegaConf.to_yaml(cfg, resolve=True)
    out_path = (fc.OUTPUTS_DIR / "seed300" / "diagnostics"
                / f"composed_config_{args.bbox_method}.yaml")
    fc.atomic_write_text(out_path, yaml_text)
    print("Compose-only validation: OK (no model, no CUDA, no training)")
    print(f"Resolved YAML written to: {out_path}")
    print("--- resolved YAML ---")
    print(yaml_text)
    return 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bbox-method", choices=["joint", "components", "manual"],
                        default="joint",
                        help="annotation variant: joint / components (provisional) "
                             "or manual (human-reviewed grouping)")
    parser.add_argument("--dataset-root", default=None,
                        help="AutoDL override, e.g. /root/autodl-tmp/sam3/archive")
    parser.add_argument("--sam3-checkpoint", default=None,
                        help="AutoDL override for checkpoints/sam3.pt")
    parser.add_argument("--bpe-path", default=None,
                        help="AutoDL override for the tokenizer vocabulary")
    parser.add_argument("--experiment-log-dir", default=None)
    parser.add_argument("--num-train-workers", type=int, default=None)
    parser.add_argument("--compose-only", action="store_true",
                        help="compose + fully resolve the config with the real "
                             "CLI overrides, validate resolved values, dump the "
                             "resolved YAML; never instantiates a model")
    parser.add_argument("--run", action="store_true",
                        help="actually launch training (default: dry-run)")
    return parser


def main() -> int:
    args = make_parser().parse_args()
    errors, plan, final = validate(args)
    if errors:
        print("VALIDATION FAILED:")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("Config validation: OK")
    print("Final effective paths:")
    for name in ("dataset_root", "sam3_checkpoint", "bpe_path", "train_json", "val_json"):
        print(f"  {name} = {final[name]}")
    print("Hydra overrides:")
    for override in plan["overrides"]:
        print(f"  {override}")
    print("Step accounting: 20 images/epoch, 40 epochs, batch 1, "
          "no accumulation -> 800 optimizer updates.")
    if args.compose_only:
        print("(--compose-only: training will NOT be launched)")
        return run_compose_only(args, plan["overrides"])
    if not args.run:
        print("DRY-RUN ONLY - add --run on the AutoDL Linux GPU to start training.")
        return 0
    if os.name == "nt":
        print("Refusing to launch CUDA training on the local Windows machine.")
        return 1
    return launch(plan["overrides"])


if __name__ == "__main__":
    raise SystemExit(main())
