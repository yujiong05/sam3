"""Unified 2^3 factorial ablation & local smoke-test runner for integrated SAM 3.0.

Integrates three independently verified mechanisms with orthogonal switches:
  - CPPC   (Round 4): Counterfactual Null-Background Presence Calibration
  - DH-SMS (Round 6): Dual-Head Semantic-to-Masklet Synergy
  - SC-AMG (Round 2): Self-Calibrated Anti-Contamination Memory Gating

Examples:
  # Local RTX 4050 minimal smoke test (1-2 short clips, sliced frames):
  python experiments/integration/run_integrated_ablation.py --smoke --max-frames 36

  # Full 2^3 (8-group) AutoDL ablation on screening manifest:
  python experiments/integration/run_integrated_ablation.py \
      --config experiments/integration/configs/cppc_dhsms_scamg_ablation.yaml \
      --offload-mode auto --resume
"""

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.screening.eval_framework import (
    SequenceSpec,
    evaluate_predictions,
    load_cholec_union_masks,
    load_manifest,
    load_sequence_data,
)
from sam3.model_builder import build_sam3_video_model


def get_git_info() -> Dict[str, str]:
    def _run(cmd: List[str]) -> str:
        try:
            return subprocess.check_output(cmd, cwd=REPO_ROOT, text=True).strip()
        except Exception:
            return "unknown"

    return {
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "commit": _run(["git", "rev-parse", "--short", "HEAD"]),
        "full_commit": _run(["git", "rev-parse", "HEAD"]),
        "dirty": bool(_run(["git", "status", "--short"])),
    }


def get_env_info() -> Dict[str, Any]:
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "cpu"
    gpu_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 3)
        if has_cuda
        else 0.0
    )
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": has_cuda,
        "gpu_name": gpu_name,
        "gpu_total_gib": gpu_gib,
        "os": platform.platform(),
    }


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def get_unique_video_specs(manifest_path: str) -> List[SequenceSpec]:
    """Deduplicate manifest rows that point to the same physical video (e.g., SAR-RARP50)."""
    specs = load_manifest(manifest_path)
    seen = set()
    unique: List[SequenceSpec] = []
    for s in specs:
        key = (s.dataset, s.source_path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(s)
    return unique


def load_sar_union_masks(zip_path: str, class_ids: Sequence[int]) -> List[np.ndarray]:
    class_set = set(int(c) for c in class_ids)
    masks: List[np.ndarray] = []
    with zipfile.ZipFile(zip_path) as zf:
        mask_entries = sorted(
            [n for n in zf.namelist() if n.endswith(".png") and "segmentation/" in n]
        )
        for entry in mask_entries:
            arr = np.array(Image.open(zf.open(entry)))
            if arr.ndim == 3:
                arr = arr[..., 0]
            masks.append(np.isin(arr, list(class_set)))
    return masks


def load_gt_masks_for_prompt(
    spec: SequenceSpec,
    prompt_text: str,
    cfg: Dict[str, Any],
    num_frames: int,
    orig_h: int,
    orig_w: int,
) -> List[np.ndarray]:
    prompts_cfg = cfg.get("prompts", {})
    neg_prompts = set(prompts_cfg.get("negative_concepts", ["scissors", "cat"]))
    fg_prompts = set(prompts_cfg.get("fine_grained_grasper", ["surgical grasper"]))

    if prompt_text in neg_prompts:
        return [np.zeros((orig_h, orig_w), dtype=bool) for _ in range(num_frames)]

    src_path = (
        spec.source_path
        if os.path.isabs(spec.source_path)
        else os.path.join(REPO_ROOT, spec.source_path)
    )
    if spec.dataset == "CholecSeg8k":
        if prompt_text in fg_prompts:
            return load_cholec_union_masks(src_path, [31])
        cholec_classes = cfg.get("cholec_target_classes", [31, 32])
        return load_cholec_union_masks(src_path, cholec_classes)
    elif spec.dataset == "SAR-RARP50":
        if prompt_text in fg_prompts:
            # No grasper class 31 in SAR-RARP50; evaluate against instrument class 1 (tool_clasp) or union
            return load_sar_union_masks(src_path, [1])
        sar_classes = cfg.get("sar_instrument_classes", [1, 2, 3, 4, 5, 6, 7, 8])
        return load_sar_union_masks(src_path, sar_classes)
    else:
        raise ValueError(f"Unsupported dataset: {spec.dataset}")


def resolve_variant_spec(cfg: Dict[str, Any], variant_name: str) -> Dict[str, Any]:
    if variant_name in cfg.get("variants", {}):
        return cfg["variants"][variant_name]
    if variant_name in cfg.get("optional_variants", {}):
        return cfg["optional_variants"][variant_name]
    raise KeyError(f"Unknown variant '{variant_name}' in config.")


def configure_model_for_variant(
    model, cfg: Dict[str, Any], variant_name: str
) -> Dict[str, Any]:
    vspec = resolve_variant_spec(cfg, variant_name)
    defaults = cfg.get("module_defaults", {})

    # Restore shared detector/video thresholds cleanly before applying module switches
    model.score_threshold_detection = float(cfg.get("score_threshold_detection", 0.50))
    model.new_det_thresh = float(cfg.get("new_det_thresh", 0.70))
    model.det_nms_thresh = float(cfg.get("det_nms_thresh", 0.10))

    cppc_cfg = dict(defaults.get("cppc", {}))
    cppc_cfg.update(vspec.get("cppc_override", {}))

    dhsms_cfg = dict(defaults.get("dhsms", {}))
    dhsms_cfg.update(vspec.get("dhsms_override", {}))

    scamg_cfg = dict(defaults.get("scamg", {}))
    scamg_cfg.update(vspec.get("scamg_override", {}))

    return model.configure_integrated_modules(
        enable_cppc=bool(vspec.get("enable_cppc", False)),
        enable_dhsms=bool(vspec.get("enable_dhsms", False)),
        enable_scamg=bool(vspec.get("enable_scamg", False)),
        cppc_cfg=cppc_cfg if vspec.get("enable_cppc", False) else None,
        dhsms_cfg=dhsms_cfg if vspec.get("enable_dhsms", False) else None,
        scamg_cfg=scamg_cfg if vspec.get("enable_scamg", False) else None,
    )


def collect_scamg_stats(model, state: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize SC-AMG admission and absence-suppression counts across all tracker states."""
    tracked_entries = 0
    admitted = 0
    rejected = 0
    suppressed = 0
    num_tracker_states = len(state.get("tracker_inference_states", []))
    for trk_state in state.get("tracker_inference_states", []):
        non_cond = trk_state.get("output_dict", {}).get("non_cond_frame_outputs", {})
        for _, out_t in non_cond.items():
            tracked_entries += 1
            if "mem_admitted" in out_t:
                if bool(out_t["mem_admitted"]):
                    admitted += 1
                else:
                    rejected += 1
            if bool(out_t.get("absence_suppressed", False)):
                suppressed += 1
    read_log = getattr(model.tracker, "_last_memory_gating_log", {}) or {}
    return {
        "num_tracker_states": int(num_tracker_states),
        "tracked_non_cond_entries": int(tracked_entries),
        "mem_admitted_count": int(admitted),
        "mem_rejected_count": int(rejected),
        "absence_suppressed_count": int(suppressed),
        "frame_filter_logged_steps": int(len(read_log)),
    }


def run_single_combination(
    model,
    state: Dict[str, Any],
    gt_masks: List[np.ndarray],
    prompt_text: str,
    cfg: Dict[str, Any],
    variant_name: str,
    orig_h: int,
    orig_w: int,
    save_mask_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one clean end-to-end streaming inference pass for (video, prompt, variant)."""
    num_frames = len(gt_masks)
    model.reset_state(state)
    applied_cfg = configure_model_for_variant(model, cfg, variant_name)

    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    pred_masks: Dict[int, np.ndarray] = {}
    unique_obj_ids = set()
    nonempty_pred_frames = 0
    total_mask_pixels = 0

    use_cuda = torch.cuda.is_available() and model.device.type == "cuda"
    autocast_ctx = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if use_cuda
        else torch.autocast("cpu", enabled=False)
    )

    with torch.inference_mode(), autocast_ctx:
        # Set text prompt directly so frame 0 is processed once in streaming propagation
        # (also compatible with add_prompt; tested in unit tests).
        state["text_prompt"] = prompt_text
        state["input_batch"].find_text_batch[0] = prompt_text
        for t in range(state["num_frames"]):
            state["input_batch"].find_inputs[t].text_ids[...] = model.TEXT_ID_FOR_TEXT

        for fidx, out in model.propagate_in_video(state, start_frame_idx=0):
            bm = out["out_binary_masks"]
            oids = out["out_obj_ids"]
            probs = out["out_probs"]

            # Sanity assertions on mask shapes, dtypes, and finite scores
            assert isinstance(bm, np.ndarray) and bm.dtype == np.bool_, (
                f"Expected bool ndarray masks, got {type(bm)} / {getattr(bm, 'dtype', None)}"
            )
            assert bm.ndim == 3 and bm.shape[1:] == (orig_h, orig_w), (
                f"Mask shape mismatch at frame {fidx}: {bm.shape} vs (*, {orig_h}, {orig_w})"
            )
            assert np.isfinite(probs).all(), f"Non-finite out_probs at frame {fidx}: {probs}"

            for oid in oids.tolist():
                if int(oid) != -999:
                    unique_obj_ids.add(int(oid))
            if bm.shape[0] > 0:
                union_m = bm.any(axis=0)
            else:
                union_m = np.zeros((orig_h, orig_w), dtype=bool)
            px = int(union_m.sum())
            if px > 0:
                nonempty_pred_frames += 1
                total_mask_pixels += px
            pred_masks[int(fidx)] = union_m

    elapsed = time.perf_counter() - t0
    peak_alloc_gib = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 4) if use_cuda else 0.0
    )
    peak_resv_gib = (
        round(torch.cuda.max_memory_reserved() / (1024**3), 4) if use_cuda else 0.0
    )

    assert len(pred_masks) == num_frames, (
        f"Expected {num_frames} output frames, got {len(pred_masks)}"
    )
    pred_list = [pred_masks[f] for f in range(num_frames)]

    if save_mask_path is not None:
        os.makedirs(os.path.dirname(save_mask_path), exist_ok=True)
        np.savez_compressed(save_mask_path, masks=np.stack(pred_list, axis=0))

    metrics = evaluate_predictions(pred_list, gt_masks)
    cppc_stats = state["feature_cache"].get("presence_calib_stats")
    dhsms_stats = model.get_semantic_synergy_stats()
    scamg_stats = collect_scamg_stats(model, state)

    return {
        "variant": variant_name,
        "prompt": prompt_text,
        "num_frames": int(num_frames),
        "resolution": [int(orig_h), int(orig_w)],
        "J": round(float(metrics["J"]), 6),
        "F": round(float(metrics["F"]), 6),
        "J_and_F": round(float(metrics["J_and_F"]), 6),
        "Dice": round(float(metrics["Dice"]), 6),
        "visible_JF": (
            round(float(metrics["visible_JF"]), 6)
            if not np.isnan(metrics["visible_JF"])
            else None
        ),
        "absence_fp_rate": (
            round(float(metrics["absence_fp_rate"]), 6)
            if metrics["absence_fp_rate"] is not None
            else None
        ),
        "n_visible": int(metrics["n_visible"]),
        "n_absence": int(metrics["n_absence"]),
        "num_tracks": int(len(unique_obj_ids)),
        "nonempty_pred_frames": int(nonempty_pred_frames),
        "mean_mask_pixels": round(float(total_mask_pixels) / max(num_frames, 1), 1),
        "elapsed_sec": round(float(elapsed), 3),
        "fps": round(float(num_frames) / max(elapsed, 1e-6), 4),
        "peak_alloc_gib": peak_alloc_gib,
        "peak_resv_gib": peak_resv_gib,
        "module_config": applied_cfg,
        "telemetry": {
            "cppc": cppc_stats,
            "dhsms": dhsms_stats,
            "scamg": scamg_stats,
        },
    }


def build_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-(prompt, variant) sequence-level and surgery-level metrics."""
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault((r["prompt"], r["variant"]), []).append(r)

    summary: Dict[str, Dict[str, Any]] = {}
    for (prompt, variant), items in sorted(grouped.items()):
        surg_map: Dict[str, List[float]] = {}
        for it in items:
            surg_map.setdefault(it["surgery_id"], []).append(it["J_and_F"])
        cholec_jfs = [it["J_and_F"] for it in items if it["dataset"] == "CholecSeg8k"]
        sar_jfs = [it["J_and_F"] for it in items if it["dataset"] == "SAR-RARP50"]
        abs_fps = [it["absence_fp_rate"] for it in items if it["absence_fp_rate"] is not None]

        summary.setdefault(prompt, {})[variant] = {
            "num_videos": len(items),
            "num_surgeries": len(surg_map),
            "seq_mean_JF": round(float(np.mean([it["J_and_F"] for it in items])), 6),
            "surg_mean_JF": round(
                float(np.mean([float(np.mean(vs)) for vs in surg_map.values()])), 6
            ),
            "cholec_mean_JF": (
                round(float(np.mean(cholec_jfs)), 6) if cholec_jfs else None
            ),
            "sar_mean_JF": round(float(np.mean(sar_jfs)), 6) if sar_jfs else None,
            "mean_absence_fp_rate": (
                round(float(np.mean(abs_fps)), 6) if abs_fps else None
            ),
            "mean_fps": round(float(np.mean([it["fps"] for it in items])), 4),
            "max_peak_alloc_gib": round(
                float(max(it["peak_alloc_gib"] for it in items)), 4
            ),
            "max_peak_resv_gib": round(
                float(max(it["peak_resv_gib"] for it in items)), 4
            ),
        }
    return summary


def save_json_atomic(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified 2^3 factorial ablation & smoke-test runner for CPPC + DH-SMS + SC-AMG."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/integration/configs/cppc_dhsms_scamg_ablation.yaml",
        help="Path to integration ablation YAML config.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Override dataset manifest CSV path (defaults to config.manifest).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Override checkpoint path (defaults to config.checkpoint).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSON path (defaults to config.output_json or smoke output path).",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Subset of variant names to run (defaults to all 8 core variants M000..M111).",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=None,
        help="Text prompts to evaluate (defaults to config.default_ablation_prompts).",
    )
    parser.add_argument(
        "--seqs",
        nargs="+",
        default=None,
        help="Subset of seq_ids from manifest to run (defaults to all unique videos).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on number of frames per video (for fast local smoke tests).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use smoke_preset from config (2 short clips, sliced frames, all 8 switches).",
    )
    parser.add_argument(
        "--offload-mode",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help=(
            "VRAM offload policy: 'cpu' offloads video frames & tracker state to CPU (for 6-8 GiB GPUs); "
            "'gpu' keeps frames/state on GPU (for AutoDL >=16 GiB GPUs); "
            "'auto' chooses 'cpu' if GPU VRAM <= 10 GiB else 'gpu'."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-completed (seq_id, prompt, variant) entries in --out JSON.",
    )
    parser.add_argument(
        "--save-masks-dir",
        type=str,
        default=None,
        help="Optional directory to dump compressed .npz binary masks (ignored by Git if under outputs/).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = (
        args.config if os.path.isabs(args.config) else os.path.join(REPO_ROOT, args.config)
    )
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    smoke_cfg = cfg.get("smoke_preset", {}) if args.smoke else {}
    manifest_rel = args.manifest or cfg["manifest"]
    manifest_path = (
        manifest_rel
        if os.path.isabs(manifest_rel)
        else os.path.join(REPO_ROOT, manifest_rel)
    )
    ckpt_rel = args.checkpoint or cfg["checkpoint"]
    ckpt_path = (
        ckpt_rel if os.path.isabs(ckpt_rel) else os.path.join(REPO_ROOT, ckpt_rel)
    )

    variant_names = (
        args.variants
        or (smoke_cfg.get("variants") if args.smoke else None)
        or list(cfg["variants"].keys())
    )
    prompts = (
        args.prompts
        or (smoke_cfg.get("prompts") if args.smoke else None)
        or list(cfg.get("default_ablation_prompts", ["tool", "surgical instrument"]))
    )
    seq_filter = args.seqs or (smoke_cfg.get("seqs") if args.smoke else None)
    max_frames = (
        args.max_frames
        if args.max_frames is not None
        else (smoke_cfg.get("max_frames") if args.smoke else None)
    )

    if args.out is not None:
        out_path = args.out if os.path.isabs(args.out) else os.path.join(REPO_ROOT, args.out)
    elif args.smoke:
        out_path = os.path.join(
            REPO_ROOT, "experiments/integration/results/smoke_test_local.json"
        )
    else:
        out_path = os.path.join(REPO_ROOT, cfg["output_json"])

    # Validate variant names upfront
    for vname in variant_names:
        resolve_variant_spec(cfg, vname)

    all_specs = get_unique_video_specs(manifest_path)
    if seq_filter:
        spec_map = {s.seq_id: s for s in all_specs}
        missing = [sid for sid in seq_filter if sid not in spec_map]
        if missing:
            raise ValueError(f"Requested seq_ids not in manifest {manifest_path}: {missing}")
        specs = [spec_map[sid] for sid in seq_filter]
    else:
        specs = all_specs

    env_info = get_env_info()
    git_info = get_git_info()
    device = "cuda" if env_info["cuda_available"] else "cpu"

    if args.offload_mode == "cpu":
        offload_cpu = True
    elif args.offload_mode == "gpu":
        offload_cpu = False
    else:
        offload_cpu = (not env_info["cuda_available"]) or (env_info["gpu_total_gib"] <= 10.0)

    print(
        f"[INIT] branch={git_info['branch']}@{git_info['commit']} | device={device} "
        f"({env_info['gpu_name']}, {env_info['gpu_total_gib']} GiB) | offload_cpu={offload_cpu}",
        flush=True,
    )
    print(
        f"[PLAN] videos={len(specs)} ({[s.seq_id for s in specs]}) | "
        f"prompts={prompts} | variants={variant_names} | max_frames={max_frames}",
        flush=True,
    )

    # Load existing records if resuming
    records: List[Dict[str, Any]] = []
    done_keys = set()
    if args.resume and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        records = list(prev.get("records", []))
        for r in records:
            done_keys.add((r["seq_id"], r["prompt"], r["variant"]))
        print(f"[RESUME] Loaded {len(records)} existing records from {out_path}", flush=True)

    # Load SAM 3.0 video model once (FP32 weights + bfloat16 autocast)
    t_load = time.perf_counter()
    model = build_sam3_video_model(
        checkpoint_path=ckpt_path,
        load_from_HF=False,
        apply_temporal_disambiguation=bool(cfg.get("apply_temporal_disambiguation", True)),
        device=device,
        compile=False,
    )
    model.eval()

    if offload_cpu:
        orig_tracker_init_state = model.tracker.init_state

        def _cpu_offload_tracker_init(*t_args, _orig=orig_tracker_init_state, **t_kwargs):
            t_kwargs["offload_state_to_cpu"] = True
            return _orig(*t_args, **t_kwargs)

        model.tracker.init_state = _cpu_offload_tracker_init

    print(f"[MODEL] Loaded checkpoint in {time.perf_counter() - t_load:.2f}s", flush=True)
    ckpt_sha = sha256_file(ckpt_path)

    payload: Dict[str, Any] = {
        "experiment_name": cfg["experiment_name"],
        "smoke_mode": bool(args.smoke),
        "git": git_info,
        "env": env_info,
        "offload_cpu": offload_cpu,
        "checkpoint": ckpt_rel,
        "checkpoint_sha256": ckpt_sha,
        "manifest": manifest_rel,
        "max_frames": max_frames,
        "variants_requested": variant_names,
        "prompts_requested": prompts,
        "seqs_requested": [s.seq_id for s in specs],
        "records": records,
        "summary": {},
    }

    shared_rgb_cache: Dict[str, List[Image.Image]] = {}
    for spec in specs:
        # Resolve relative source_path cleanly
        spec_resolved = SequenceSpec(
            **{
                **spec.__dict__,
                "source_path": (
                    spec.source_path
                    if os.path.isabs(spec.source_path)
                    else os.path.join(REPO_ROOT, spec.source_path)
                ),
            }
        )
        # Skip loading video if all (prompt, variant) pairs are already completed
        pending_pairs = [
            (p, v)
            for p in prompts
            for v in variant_names
            if (spec.seq_id, p, v) not in done_keys
        ]
        if not pending_pairs:
            print(f"[SKIP] {spec.seq_id}: all pairs already completed.", flush=True)
            continue

        pil_images, _, _, _ = load_sequence_data(spec_resolved, shared_rgb_cache=shared_rgb_cache)
        if max_frames is not None and max_frames > 0:
            pil_images = pil_images[:max_frames]
        num_frames = len(pil_images)
        orig_w, orig_h = pil_images[0].size

        # Initialize video inference state once per video; reset_state() isolates every variant run
        state = model.init_state(
            resource_path=pil_images,
            offload_video_to_cpu=offload_cpu,
            offload_state_to_cpu=offload_cpu,
        )
        if offload_cpu and isinstance(state["input_batch"].img_batch, torch.Tensor):
            state["input_batch"].img_batch = [
                state["input_batch"].img_batch[i].cpu() for i in range(num_frames)
            ]

        gt_cache: Dict[str, List[np.ndarray]] = {}
        for prompt_text in prompts:
            if prompt_text not in gt_cache:
                gts = load_gt_masks_for_prompt(
                    spec, prompt_text, cfg, num_frames=num_frames, orig_h=orig_h, orig_w=orig_w
                )
                gt_cache[prompt_text] = gts[:num_frames]

            for vname in variant_names:
                key = (spec.seq_id, prompt_text, vname)
                if key in done_keys:
                    continue

                save_mask_path = None
                if args.save_masks_dir:
                    safe_p = prompt_text.replace(" ", "_")
                    save_mask_path = os.path.join(
                        args.save_masks_dir, f"{spec.seq_id}__{safe_p}__{vname}.npz"
                    )

                rec = run_single_combination(
                    model=model,
                    state=state,
                    gt_masks=gt_cache[prompt_text],
                    prompt_text=prompt_text,
                    cfg=cfg,
                    variant_name=vname,
                    orig_h=orig_h,
                    orig_w=orig_w,
                    save_mask_path=save_mask_path,
                )
                rec["seq_id"] = spec.seq_id
                rec["dataset"] = spec.dataset
                rec["surgery_id"] = spec.surgery_id
                records.append(rec)
                done_keys.add(key)

                cppc_p = (
                    rec["telemetry"]["cppc"]["num_probes"]
                    if rec["telemetry"]["cppc"]
                    else 0
                )
                dh_st = rec["telemetry"]["dhsms"]
                sc_st = rec["telemetry"]["scamg"]
                print(
                    f"[DONE] {spec.seq_id} | '{prompt_text}' | {vname:17s} | "
                    f"J&F={rec['J_and_F']:.4f} | nonempty={rec['nonempty_pred_frames']}/{num_frames} | "
                    f"trks={rec['num_tracks']} | CPPC_probes={cppc_p} | "
                    f"DH(b={dh_st.get('birth_promoted',0)},r={dh_st.get('masks_refined',0)},"
                    f"s={dh_st.get('residual_spawned',0)},d={dh_st.get('drift_attenuated_frames',0)}) | "
                    f"SC(adm={sc_st['mem_admitted_count']},rej={sc_st['mem_rejected_count']},"
                    f"sup={sc_st['absence_suppressed_count']}) | "
                    f"FPS={rec['fps']:.2f} | VRAM={rec['peak_alloc_gib']:.3f}/{rec['peak_resv_gib']:.3f} GiB",
                    flush=True,
                )

                payload["records"] = records
                payload["summary"] = build_summary(records)
                save_json_atomic(out_path, payload)

        # Release per-video tensors cleanly
        model.reset_state(state)
        del state, pil_images, gt_cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload["records"] = records
    payload["summary"] = build_summary(records)
    save_json_atomic(out_path, payload)

    print("\n=== AGGREGATED SUMMARY ===", flush=True)
    for prompt_text, vmap in payload["summary"].items():
        print(f"Prompt: '{prompt_text}'", flush=True)
        for vname, st in vmap.items():
            print(
                f"  {vname:18s} | Seq J&F={st['seq_mean_JF']:.4f} | "
                f"Surg J&F={st['surg_mean_JF']:.4f} | "
                f"AbsFP={st['mean_absence_fp_rate']} | "
                f"FPS={st['mean_fps']:.2f} | PeakVRAM={st['max_peak_alloc_gib']:.3f} GiB",
                flush=True,
            )
    print(f"[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
