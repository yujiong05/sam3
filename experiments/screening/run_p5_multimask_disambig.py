"""
Reproducible screening & ablation runner for Round 5:
Causal Temporal-Granularity Multimask Hypothesis Disambiguation (TG-MHD) on SAM 3.0.

Supports:
  - Protocol 0: Fixed-init full 16-sequence surgical screening (10-variant factorial ablation + closed-loop oracle)
  - Protocol 3: End-to-end text-guided segmentation (5 CholecSeg8k surgeries + SAR-RARP50, subprocess-isolated for 6 GB VRAM)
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
import torch.nn.functional as F
import yaml
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.screening.eval_framework import (
    SequenceSpec,
    compute_jaccard,
    evaluate_predictions,
    extract_tracker_backbone_cache,
    load_cholec_union_masks,
    load_manifest,
    load_sequence_data,
    move_cached_feat_to_gpu,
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
    }


def get_env_info() -> Dict[str, Any]:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    gpu_mem = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "gpu_total_gib": gpu_mem,
        "os": platform.platform(),
    }


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def apply_tg_mhd_config(tracker, defaults: Dict[str, Any], vcfg: Dict[str, Any]) -> None:
    cfg = {**defaults, **vcfg}
    raw_mode = cfg.get("multimask_disambig_mode", "off")
    mode = "off" if (raw_mode is False or raw_mode is None) else str(raw_mode)
    tracker.multimask_disambig_mode = "off" if mode == "oracle_closed" else mode
    tracker.multimask_disambig_w_iou = float(cfg.get("multimask_disambig_w_iou", 0.35))
    tracker.multimask_disambig_w_temp = float(cfg.get("multimask_disambig_w_temp", 0.40))
    tracker.multimask_disambig_w_scale = float(cfg.get("multimask_disambig_w_scale", 0.25))
    tracker.multimask_disambig_temp_decay = float(cfg.get("multimask_disambig_temp_decay", 0.70))
    tracker.multimask_disambig_max_temp_gap = int(cfg.get("multimask_disambig_max_temp_gap", 8))
    tracker.multimask_disambig_scale_sigma = float(cfg.get("multimask_disambig_scale_sigma", 1.0))
    tracker.multimask_disambig_anchor_beta = float(cfg.get("multimask_disambig_anchor_beta", 0.50))
    tracker.multimask_disambig_ema_alpha = float(cfg.get("multimask_disambig_ema_alpha", 0.15))
    tracker.multimask_disambig_min_cand_iou = float(cfg.get("multimask_disambig_min_cand_iou", 0.05))
    tracker.multimask_disambig_sync_obj_ptr = bool(cfg.get("multimask_disambig_sync_obj_ptr", True))
    tracker.multimask_disambig_fixed_idx = int(cfg.get("multimask_disambig_fixed_idx", -1))
    tracker.record_multimask_disambig_stats = True
    tracker.last_multimask_disambig_stats = None


def compute_granularity_jump_rate(
    preds: Sequence[np.ndarray],
    gts: Sequence[np.ndarray],
    eval_indices: Sequence[int],
    ratio_thresh: float = 2.0,
) -> Dict[str, Any]:
    """
    Granularity Jump Rate (GJR): fraction of consecutive GT-visible predicted frames where
    predicted mask area jumps by >= ratio_thresh (expansion or shrinkage) relative to previous frame.
    """
    consec_pairs = 0
    jumps = 0
    prev_area: Optional[int] = None
    prev_t: Optional[int] = None
    for t in eval_indices:
        if not gts[t].any():
            prev_area = None
            prev_t = None
            continue
        cur_area = int(preds[t].sum())
        if prev_area is not None and prev_t == t - 1 and prev_area > 0 and cur_area > 0:
            consec_pairs += 1
            ratio = max(cur_area / prev_area, prev_area / cur_area)
            if ratio >= ratio_thresh:
                jumps += 1
        prev_area = cur_area
        prev_t = t
    return {
        "granularity_jumps": int(jumps),
        "consec_vis_pairs": int(consec_pairs),
        "granularity_jump_rate": (float(jumps) / float(consec_pairs)) if consec_pairs > 0 else 0.0,
    }


def compute_gap_reentry_metrics(
    j_per_frame: Sequence[float],
    gt_masks: Sequence[np.ndarray],
    eval_indices: Sequence[int],
    rec_thresh: float = 0.5,
    rec_window: int = 3,
) -> Dict[str, Any]:
    idx_to_j = {t: j for t, j in zip(eval_indices, j_per_frame)}
    vis_flags = [bool(gt_masks[t].any()) for t in range(len(gt_masks))]
    first_eval = eval_indices[0]
    gaps = []
    in_gap = False
    gap_start = -1
    seen_vis = any(vis_flags[:first_eval])

    for t in eval_indices:
        v = vis_flags[t]
        if v:
            if in_gap:
                post_js = [
                    idx_to_j[k]
                    for k in range(t, min(t + rec_window, len(gt_masks)))
                    if k in idx_to_j and vis_flags[k]
                ]
                gaps.append(
                    {
                        "gap_start": gap_start,
                        "reentry_frame": t,
                        "gap_len": t - gap_start,
                        "j_at_reentry": float(idx_to_j[t]),
                        "recovered_within_3": bool(any(val >= rec_thresh for val in post_js)),
                    }
                )
                in_gap = False
            seen_vis = True
        else:
            if seen_vis and not in_gap:
                in_gap = True
                gap_start = t

    if not gaps:
        return {"num_reentry_gaps": 0, "mean_reentry_j1": None, "reentry_recovery_rate": None}
    return {
        "num_reentry_gaps": len(gaps),
        "mean_reentry_j1": float(np.mean([g["j_at_reentry"] for g in gaps])),
        "reentry_recovery_rate": float(np.mean([1.0 if g["recovered_within_3"] else 0.0 for g in gaps])),
    }


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diffs = a - b
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    wins = int(np.sum(diffs > 1e-6))
    losses = int(np.sum(diffs < -1e-6))
    ties = int(n - wins - losses)
    return {
        "mean_diff": float(diffs.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }


def run_single_variant_protocol0(
    model,
    spec: SequenceSpec,
    defaults: Dict[str, Any],
    vcfg: Dict[str, Any],
    gt_masks: List[np.ndarray],
    dist_masks: Optional[List[np.ndarray]],
    cached_feats: Dict[int, Any],
) -> Dict[str, Any]:
    tracker = model.tracker
    is_oracle = str(vcfg.get("multimask_disambig_mode", "off")) == "oracle_closed"
    apply_tg_mhd_config(tracker, defaults, vcfg)

    h, w = gt_masks[0].shape
    num_frames = len(gt_masks)
    first_vis = next(i for i, m in enumerate(gt_masks) if m.any())

    preds: List[np.ndarray] = [np.zeros((h, w), dtype=bool) for _ in range(num_frames)]
    preds[first_vis] = gt_masks[first_vis].astype(bool)

    # Read-only per-frame override audit hook (measures override precision against GT without affecting inference)
    orig_forward_sam_heads = tracker._forward_sam_heads
    orig_select = tracker._select_multimask_hypothesis
    cur_f_holder = [first_vis]
    override_total = 0
    override_improved = 0
    override_degraded = 0
    override_delta_j: List[float] = []
    tracked_appearing_frames = 0

    def audited_forward_sam_heads(*args, **kwargs):
        fidx = cur_f_holder[0]
        if is_oracle:
            # Closed-loop 3-hypothesis oracle with synced obj_ptr
            # Temporarily capture raw multimask & tokens inside MaskDecoder? Instead override _select_multimask_hypothesis!
            return orig_forward_sam_heads(*args, **kwargs)
        res = orig_forward_sam_heads(*args, **kwargs)
        low_res_multimasks, high_res_multimasks, ious, low_res_masks, high_res_masks, obj_ptr, obj_logits = res
        if low_res_multimasks.size(1) > 1 and float(obj_logits[0, 0].item()) > 0:
            tracked_appearing_frames_local[0] += 1
            st = tracker.last_multimask_disambig_stats
            if st is not None:
                dk = int(st["default_inds"][0])
                sk = int(st["selected_inds"][0])
                if sk != dk:
                    m3 = F.interpolate(
                        low_res_multimasks[0:1].float(),
                        size=(h, w),
                        mode="bilinear",
                        align_corners=False,
                    )[0] > 0
                    m3_np = m3.cpu().numpy()
                    j_def = compute_jaccard(m3_np[dk], gt_masks[fidx])
                    j_sel = compute_jaccard(m3_np[sk], gt_masks[fidx])
                    dj = j_sel - j_def
                    override_records.append(dj)
        return res

    tracked_appearing_frames_local = [0]
    override_records: List[float] = []

    def oracle_select(low_res_multimasks, ious, is_obj_appearing, tg_mhd_ctx):
        B, M, _, _ = low_res_multimasks.shape
        default_inds = torch.argmax(ious, dim=-1)
        fidx = cur_f_holder[0]
        if not bool(is_obj_appearing[0, 0].item()):
            return default_inds, None
        m3 = F.interpolate(
            low_res_multimasks[0:1].float(),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )[0] > 0
        m3_np = m3.cpu().numpy()
        gt_ious = [compute_jaccard(m3_np[k], gt_masks[fidx]) for k in range(M)]
        best_k = int(np.argmax(gt_ious))
        sel = torch.tensor([best_k], device=default_inds.device, dtype=default_inds.dtype)
        st = {
            "mode": "oracle_closed",
            "default_inds": default_inds.detach().cpu().tolist(),
            "selected_inds": sel.detach().cpu().tolist(),
        }
        return sel, st

    if is_oracle:
        tracker.multimask_disambig_mode = "tg_mhd"
        tracker._select_multimask_hypothesis = oracle_select
    tracker._forward_sam_heads = audited_forward_sam_heads

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = tracker.init_state(
                video_path=None,
                video_height=h,
                video_width=w,
                num_frames=num_frames,
                offload_video_to_cpu=True,
                offload_state_to_cpu=True,
                cached_features={},
            )
            state["cached_features"] = {first_vis: move_cached_feat_to_gpu(cached_feats, first_vis)}
            cur_f_holder[0] = first_vis
            tracker.add_new_mask(
                state,
                frame_idx=first_vis,
                obj_id=1,
                mask=torch.as_tensor(gt_masks[first_vis], dtype=torch.bool),
            )
            tracker.propagate_in_video_preflight(state, run_mem_encoder=True)

            for t in range(first_vis + 1, num_frames):
                cur_f_holder[0] = t
                state["cached_features"] = {t: move_cached_feat_to_gpu(cached_feats, t)}
                for _, _, _, video_res_masks, _ in tracker.propagate_in_video(
                    state,
                    start_frame_idx=t,
                    max_frame_num_to_track=0,
                    reverse=False,
                    tqdm_disable=True,
                    run_mem_encoder=True,
                    propagate_preflight=False,
                ):
                    preds[t] = (video_res_masks[0, 0] > 0).cpu().numpy()

            tracker.clear_all_points_in_video(state)
    finally:
        tracker._forward_sam_heads = orig_forward_sam_heads
        tracker._select_multimask_hypothesis = orig_select

    track_time = time.time() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / (1024**3)
    eval_indices = list(range(first_vis + 1, num_frames))

    metrics = evaluate_predictions(preds, gt_masks, dist_masks, frame_indices=eval_indices)
    gjr = compute_granularity_jump_rate(preds, gt_masks, eval_indices)
    reentry = compute_gap_reentry_metrics(metrics["j_per_frame"], gt_masks, eval_indices)

    tracked_appearing_frames = tracked_appearing_frames_local[0]
    override_total = len(override_records)
    override_improved = sum(1 for d in override_records if d > 1e-4)
    override_degraded = sum(1 for d in override_records if d < -1e-4)

    return {
        "seq_id": spec.seq_id,
        "dataset": spec.dataset,
        "surgery_id": spec.surgery_id,
        "target_name": spec.target_name,
        "difficulty_tags": spec.difficulty_tags,
        "first_vis_frame": int(first_vis),
        "J": round(metrics["J"], 6),
        "F": round(metrics["F"], 6),
        "J_and_F": round(metrics["J_and_F"], 6),
        "Dice": round(metrics["Dice"], 6),
        "visible_JF": round(metrics["visible_JF"], 6) if not np.isnan(metrics["visible_JF"]) else None,
        "absence_fp_rate": metrics["absence_fp_rate"],
        "wrong_inst_rate": metrics["wrong_inst_rate"],
        "granularity_jump_rate": round(gjr["granularity_jump_rate"], 6),
        "granularity_jumps": gjr["granularity_jumps"],
        "consec_vis_pairs": gjr["consec_vis_pairs"],
        "reentry_j1": reentry["mean_reentry_j1"],
        "reentry_recovery_rate": reentry["reentry_recovery_rate"],
        "num_reentry_gaps": reentry["num_reentry_gaps"],
        "appearing_frames": int(tracked_appearing_frames),
        "override_count": int(override_total),
        "override_rate": (float(override_total) / float(tracked_appearing_frames)) if tracked_appearing_frames > 0 else 0.0,
        "override_improved": int(override_improved),
        "override_degraded": int(override_degraded),
        "override_precision": (float(override_improved) / float(override_total)) if override_total > 0 else None,
        "override_mean_delta_j": float(np.mean(override_records)) if override_records else 0.0,
        "track_time_s": round(track_time, 3),
        "track_fps": round(len(eval_indices) / max(track_time, 1e-6), 2),
        "peak_vram_gib": round(peak_alloc, 4),
    }


def aggregate_protocol0(
    results_by_variant: Dict[str, List[Dict[str, Any]]],
    baseline_name: str = "B0_official",
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    base_rows = results_by_variant[baseline_name]
    base_by_seq = {r["seq_id"]: r for r in base_rows}

    # Group by surgery for surgery-level macro average
    surgeries = sorted(set(r["surgery_id"] for r in base_rows))

    def _surg_means(rows: List[Dict[str, Any]], key: str) -> List[float]:
        out = []
        for s in surgeries:
            vals = [r[key] for r in rows if r["surgery_id"] == s and r[key] is not None]
            if vals:
                out.append(float(np.mean(vals)))
        return out

    base_seq_jf = [r["J_and_F"] for r in base_rows]
    base_surg_jf = _surg_means(base_rows, "J_and_F")

    for vname, rows in results_by_variant.items():
        cholec = [r for r in rows if r["dataset"] == "CholecSeg8k"]
        sar = [r for r in rows if r["dataset"] == "SAR-RARP50"]
        abs_vals = [r["absence_fp_rate"] for r in rows if r["absence_fp_rate"] is not None]
        winst_vals = [r["wrong_inst_rate"] for r in rows if r["wrong_inst_rate"] is not None]
        re_vals = [r["reentry_j1"] for r in rows if r["reentry_j1"] is not None]

        tot_ov = sum(r["override_count"] for r in rows)
        tot_ov_imp = sum(r["override_improved"] for r in rows)
        tot_app = sum(r["appearing_frames"] for r in rows)
        tot_jumps = sum(r["granularity_jumps"] for r in rows)
        tot_pairs = sum(r["consec_vis_pairs"] for r in rows)

        seq_jf = [r["J_and_F"] for r in rows]
        surg_jf = _surg_means(rows, "J_and_F")

        entry = {
            "overall_J": round(float(np.mean([r["J"] for r in rows])), 6),
            "overall_F": round(float(np.mean([r["F"] for r in rows])), 6),
            "overall_JF": round(float(np.mean(seq_jf)), 6),
            "surgery_macro_JF": round(float(np.mean(surg_jf)), 6),
            "overall_Dice": round(float(np.mean([r["Dice"] for r in rows])), 6),
            "visible_JF": round(float(np.mean([r["visible_JF"] for r in rows if r["visible_JF"] is not None])), 6),
            "cholec_JF": round(float(np.mean([r["J_and_F"] for r in cholec])), 6),
            "sar_JF": round(float(np.mean([r["J_and_F"] for r in sar])), 6),
            "absence_fp_rate": round(float(np.mean(abs_vals)), 6) if abs_vals else None,
            "wrong_inst_rate": round(float(np.mean(winst_vals)), 6) if winst_vals else None,
            "reentry_j1": round(float(np.mean(re_vals)), 6) if re_vals else None,
            "granularity_jump_rate": round(float(tot_jumps) / float(tot_pairs), 6) if tot_pairs > 0 else 0.0,
            "granularity_jumps": int(tot_jumps),
            "override_rate": round(float(tot_ov) / float(tot_app), 6) if tot_app > 0 else 0.0,
            "override_count": int(tot_ov),
            "override_precision": round(float(tot_ov_imp) / float(tot_ov), 6) if tot_ov > 0 else None,
            "mean_track_fps": round(float(np.mean([r["track_fps"] for r in rows])), 2),
            "max_peak_vram_gib": round(float(max(r["peak_vram_gib"] for r in rows)), 4),
        }
        if vname != baseline_name:
            entry["vs_baseline_seq_JF"] = paired_bootstrap_ci(seq_jf, base_seq_jf)
            entry["vs_baseline_surg_JF"] = paired_bootstrap_ci(surg_jf, base_surg_jf)
            entry["vs_baseline_sar_JF"] = paired_bootstrap_ci(
                [r["J_and_F"] for r in sar],
                [base_by_seq[r["seq_id"]]["J_and_F"] for r in sar],
            )
        summary[vname] = entry
    return summary


def run_protocol0(cfg: Dict[str, Any]) -> Dict[str, Any]:
    specs = load_manifest(cfg["manifest_path"])
    defaults = cfg["defaults"]
    variants = cfg["protocol0_variants"]

    print(f"[P0] Loading SAM 3.0 model from {cfg['checkpoint_path']} ...", flush=True)
    model = build_sam3_video_model(
        checkpoint_path=cfg["checkpoint_path"],
        load_from_HF=False,
        apply_temporal_disambiguation=True,
        device="cuda",
    )
    model.eval()
    print(f"[P0] Loaded model; VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    results_by_variant: Dict[str, List[Dict[str, Any]]] = {v["name"]: [] for v in variants}
    shared_rgb_cache: Dict[str, List[Image.Image]] = {}
    sar_feat_cache: Optional[Dict[int, Any]] = None
    backbone_times: Dict[str, float] = {}
    backbone_peak_vram = 0.0

    for idx, spec in enumerate(specs, 1):
        t_seq0 = time.time()
        pil_images, gt_masks, dist_masks, _ = load_sequence_data(spec, shared_rgb_cache=shared_rgb_cache)

        if spec.dataset == "SAR-RARP50" and sar_feat_cache is not None:
            cached_feats = sar_feat_cache
            bb_dt = 0.0
        else:
            model.detector.cuda()
            cached_feats, bb_dt, bb_alloc, _ = extract_tracker_backbone_cache(model, pil_images)
            backbone_peak_vram = max(backbone_peak_vram, bb_alloc)
            backbone_times[spec.seq_id] = round(bb_dt, 2)
            # Offload detector to CPU while running all tracker variants -> huge VRAM safety & speed!
            model.detector.cpu()
            torch.cuda.empty_cache()
            if spec.dataset == "SAR-RARP50":
                sar_feat_cache = cached_feats

        line_parts = [f"[{idx:02d}/{len(specs)}] {spec.seq_id:18s}"]
        for vcfg in variants:
            res = run_single_variant_protocol0(
                model=model,
                spec=spec,
                defaults=defaults,
                vcfg=vcfg,
                gt_masks=gt_masks,
                dist_masks=dist_masks,
                cached_feats=cached_feats,
            )
            results_by_variant[vcfg["name"]].append(res)
            if vcfg["name"] in ("B0_official", "A1_temp_only", "A2_scale_only", "A4_tg_mhd_full", "Oracle_closed"):
                short = {
                    "B0_official": "B0",
                    "A1_temp_only": "A1",
                    "A2_scale_only": "A2",
                    "A4_tg_mhd_full": "A4",
                    "Oracle_closed": "Orac",
                }[vcfg["name"]]
                line_parts.append(f"{short}={res['J_and_F']:.4f}")
        print(f"{' | '.join(line_parts)} ({time.time()-t_seq0:.1f}s)", flush=True)

        if spec.dataset != "SAR-RARP50":
            del cached_feats
            gc.collect()
            torch.cuda.empty_cache()

    summary = aggregate_protocol0(results_by_variant, baseline_name="B0_official")
    print("\n================ PROTOCOL 0 SUMMARY (16 SEQS / 9 SURGERIES) ================", flush=True)
    for vname, s in summary.items():
        diff_str = ""
        if "vs_baseline_seq_JF" in s:
            d = s["vs_baseline_seq_JF"]
            ds = s["vs_baseline_surg_JF"]
            diff_str = (
                f" | dSeq={d['mean_diff']:+.4f} [{d['ci_low']:+.4f},{d['ci_high']:+.4f}] "
                f"W/L/T={d['wins']}/{d['losses']}/{d['ties']} | dSurg={ds['mean_diff']:+.4f}"
            )
        print(
            f"{vname:22s} | JF={s['overall_JF']:.4f} (Ch={s['cholec_JF']:.4f}, SAR={s['sar_JF']:.4f}) "
            f"| AbsFP={s['absence_fp_rate']:.3f} | GJR={s['granularity_jump_rate']:.4f} "
            f"| Ov={s['override_count']:3d}({s['override_precision'] or 0:.2f}){diff_str}",
            flush=True,
        )

    return {
        "backbone_peak_vram_gib": round(backbone_peak_vram, 4),
        "backbone_times_s": backbone_times,
        "summary": summary,
        "per_variant_per_sequence": results_by_variant,
    }


def _load_sar_tool_union_masks(zip_path: str) -> List[np.ndarray]:
    """Union of all robotic instrument parts in SAR-RARP50 (classes 1,2,3,4,8; excluding background/thread/clamps)."""
    with zipfile.ZipFile(zip_path) as zf:
        entries = sorted([n for n in zf.namelist() if n.endswith(".png") and "segmentation/" in n])
        masks = []
        for e in entries:
            arr = np.array(Image.open(zf.open(e)))
            if arr.ndim == 3:
                arr = arr[..., 0]
            masks.append(arr > 0)
    return masks


def run_protocol3_single_video_worker(cfg: Dict[str, Any], seq_id: str, out_path: str) -> None:
    """Subprocess-isolated Protocol 3 worker for a single video (safe on 6 GB VRAM)."""
    specs = {s.seq_id: s for s in load_manifest(cfg["manifest_path"])}
    spec = specs[seq_id]
    p3_cfg = cfg["protocol3"]
    defaults = cfg["defaults"]
    prompt = p3_cfg["text_prompt"]

    pil_images, _, _, _ = load_sequence_data(spec)
    if spec.dataset == "CholecSeg8k":
        gt_union = load_cholec_union_masks(spec.source_path, class_ids=[31, 32])
    else:
        gt_union = _load_sar_tool_union_masks(spec.source_path)

    h, w = gt_union[0].shape
    num_frames = len(pil_images)

    model = build_sam3_video_model(
        checkpoint_path=cfg["checkpoint_path"],
        load_from_HF=False,
        apply_temporal_disambiguation=True,
        device="cuda",
    )
    model.eval()

    # Step 1: Extract & cache per-frame detector outputs + tracker FPN features ONCE (100% shared across variants)
    det_cache: Dict[int, Dict[str, Any]] = {}
    feat_cache_cpu: Dict[int, Any] = {}
    pos_enc_shared_cpu = None

    torch.cuda.reset_peak_memory_stats()
    t_det0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        vstate = model.init_state(
            pil_images, offload_video_to_cpu=True, offload_state_to_cpu=True
        )
        # Keep img_batch as CPU list to avoid ~1.2 GiB VRAM spike (per EXPERIMENT_STATUS Section 4)
        img_batch_tensor = vstate["input_batch"].img_batch
        vstate["input_batch"].img_batch = [img_batch_tensor[i].cpu() for i in range(num_frames)]
        del img_batch_tensor
        torch.cuda.empty_cache()

        vstate["input_batch"].find_text_batch[0] = prompt
        vstate["text_prompt"] = prompt
        txt_outputs = model.detector.backbone.forward_text(
            vstate["input_batch"].find_text_batch, device=model.device
        )
        empty_geo = vstate["constants"]["empty_geometric_prompt"]
        sam_mask_decoder = model.tracker.sam_mask_decoder

        for t in range(num_frames):
            mg_buf: Dict[int, Any] = {}
            out_img, _ = model.detector.forward_video_grounding_multigpu(
                backbone_out={
                    "img_batch_all_stages": vstate["input_batch"].img_batch,
                    **txt_outputs,
                },
                find_inputs=vstate["input_batch"].find_inputs,
                geometric_prompt=empty_geo,
                frame_idx=t,
                num_frames=num_frames,
                multigpu_buffer=mg_buf,
                track_in_reverse=False,
                return_tracker_backbone_feats=True,
                run_nms=model.det_nms_thresh > 0.0,
                nms_prob_thresh=model.score_threshold_detection,
                nms_iou_thresh=model.det_nms_thresh,
                max_frame_num_to_track=0,
                propagate_in_video_start_frame_idx=t,
            )
            pred_probs = out_img["pred_logits"].squeeze(-1).sigmoid()
            pos_idx = torch.where(pred_probs > model.score_threshold_detection)
            det_cache[t] = {
                "bbox": out_img["pred_boxes_xyxy"][pos_idx[0], pos_idx[1]].detach().cpu(),
                "mask": out_img["pred_masks"][pos_idx[0], pos_idx[1]].detach().to(torch.bfloat16).cpu(),
                "scores": pred_probs[pos_idx[0], pos_idx[1]].detach().cpu(),
            }
            if pos_enc_shared_cpu is None:
                pos_enc_shared_cpu = [p.detach().to(torch.bfloat16).cpu() for p in out_img["tracker_backbone_pos_enc"]]
            fpn_cpu = [
                sam_mask_decoder.conv_s0(out_img["tracker_backbone_fpn_0"]).detach().to(torch.bfloat16).cpu(),
                sam_mask_decoder.conv_s1(out_img["tracker_backbone_fpn_1"]).detach().to(torch.bfloat16).cpu(),
                out_img["tracker_backbone_fpn_2"].detach().to(torch.bfloat16).cpu(),
            ]
            feat_cache_cpu[t] = (vstate["input_batch"].img_batch[t], fpn_cpu)
            del mg_buf, out_img

        model.reset_state(vstate)

    det_time = time.time() - t_det0
    det_peak_vram = torch.cuda.max_memory_allocated() / (1024**3)

    # Offload detector to CPU before replaying all tracker variants
    model.detector.cpu()
    torch.cuda.empty_cache()
    pos_enc_gpu = [p.cuda() for p in pos_enc_shared_cpu]

    # Step 2: Replay full Sam3VideoBase tracking pipeline for each variant using identical detections
    orig_run_bb_det = model.run_backbone_and_detection
    variant_results: Dict[str, Any] = {}

    for vcfg in p3_cfg["variants"]:
        vname = vcfg["name"]
        apply_tg_mhd_config(model.tracker, defaults, vcfg)

        def cached_run_bb_det(
            frame_idx, num_frames, input_batch, geometric_prompt, feature_cache, reverse, allow_new_detections
        ):
            dc = det_cache[frame_idx]
            det_out = {
                "bbox": dc["bbox"].cuda(non_blocking=True),
                "mask": dc["mask"].float().cuda(non_blocking=True),
                "scores": dc["scores"].cuda(non_blocking=True),
            }
            img_cpu, fpn_cpu = feat_cache_cpu[frame_idx]
            fpn_gpu = [x.cuda(non_blocking=True) for x in fpn_cpu]
            tbo = {
                "vision_features": fpn_gpu[-1],
                "vision_pos_enc": pos_enc_gpu,
                "backbone_fpn": fpn_gpu,
            }
            feature_cache[frame_idx] = (img_cpu, {"tracker_backbone_out": tbo})
            feature_cache.pop(frame_idx - 1 if not reverse else frame_idx + 1, None)
            return det_out

        model.run_backbone_and_detection = cached_run_bb_det

        torch.cuda.reset_peak_memory_stats()
        t_trk0 = time.time()
        preds_union = [np.zeros((h, w), dtype=bool) for _ in range(num_frames)]
        track_ids_seen = set()

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            # Lightweight dummy state matching Sam3VideoInference
            state = model.init_state(
                pil_images[:1], offload_video_to_cpu=True, offload_state_to_cpu=True
            )
            state["num_frames"] = num_frames
            state["orig_height"] = h
            state["orig_width"] = w
            state["text_prompt"] = prompt
            state["previous_stages_out"] = [None] * num_frames
            state["per_frame_raw_point_input"] = [None] * num_frames
            state["per_frame_raw_box_input"] = [None] * num_frames
            state["per_frame_visual_prompt"] = [None] * num_frames
            state["per_frame_geometric_prompt"] = [None] * num_frames
            state["per_frame_cur_step"] = [0] * num_frames
            state["input_batch"].img_batch = [feat_cache_cpu[i][0] for i in range(num_frames)]

            for fidx, out in model.propagate_in_video(state, start_frame_idx=0, max_frame_num_to_track=num_frames, reverse=False):
                bm = out["out_binary_masks"]  # np.ndarray [N, H, W]
                oids = out["out_obj_ids"]
                for oid in oids.tolist():
                    track_ids_seen.add(int(oid))
                if bm.shape[0] > 0:
                    preds_union[fidx] = np.any(bm, axis=0)

            del state
            torch.cuda.empty_cache()

        trk_time = time.time() - t_trk0
        trk_peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
        m = evaluate_predictions(preds_union, gt_union, frame_indices=list(range(num_frames)))
        gjr = compute_granularity_jump_rate(preds_union, gt_union, list(range(num_frames)))
        variant_results[vname] = {
            "seq_id": seq_id,
            "surgery_id": spec.surgery_id,
            "dataset": spec.dataset,
            "J": round(m["J"], 6),
            "F": round(m["F"], 6),
            "J_and_F": round(m["J_and_F"], 6),
            "Dice": round(m["Dice"], 6),
            "visible_JF": round(m["visible_JF"], 6) if not np.isnan(m["visible_JF"]) else None,
            "absence_fp_rate": m["absence_fp_rate"],
            "granularity_jump_rate": round(gjr["granularity_jump_rate"], 6),
            "num_tracks": len(track_ids_seen),
            "track_time_s": round(trk_time, 3),
            "track_fps": round(num_frames / max(trk_time, 1e-6), 2),
            "track_peak_vram_gib": round(trk_peak_vram, 4),
        }
        print(
            f"[P3 worker] {seq_id:18s} | {vname:16s} | JF={m['J_and_F']:.4f} "
            f"(J={m['J']:.4f}, F={m['F']:.4f}) | AbsFP={m['absence_fp_rate']} | trks={len(track_ids_seen)}",
            flush=True,
        )

    model.run_backbone_and_detection = orig_run_bb_det
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seq_id": seq_id,
                "det_time_s": round(det_time, 3),
                "det_peak_vram_gib": round(det_peak_vram, 4),
                "variants": variant_results,
            },
            f,
            indent=2,
        )


def run_protocol3(cfg: Dict[str, Any], config_path: str) -> Dict[str, Any]:
    p3_cfg = cfg["protocol3"]
    cache_dir = os.path.join("experiments", "screening", "results", "_p5_p3_cache")
    os.makedirs(cache_dir, exist_ok=True)

    per_seq: Dict[str, Any] = {}
    for seq_id in p3_cfg["sequences"]:
        out_path = os.path.join(cache_dir, f"{seq_id}.json")
        cmd = [
            sys.executable,
            "-u",
            os.path.abspath(__file__),
            "--config",
            config_path,
            "--protocol",
            "p3_worker",
            "--seq-id",
            seq_id,
            "--worker-out",
            out_path,
        ]
        print(f"[P3] Launching isolated worker for {seq_id} ...", flush=True)
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)
        with open(out_path, "r", encoding="utf-8") as f:
            per_seq[seq_id] = json.load(f)

    # Aggregate across 5 historical Cholec surgeries and all 6 sequences
    vnames = [v["name"] for v in p3_cfg["variants"]]
    summary: Dict[str, Any] = {}
    for vname in vnames:
        all_rows = [per_seq[s]["variants"][vname] for s in p3_cfg["sequences"]]
        cholec5 = [r for r in all_rows if r["dataset"] == "CholecSeg8k"]
        sar1 = [r for r in all_rows if r["dataset"] == "SAR-RARP50"]
        abs_ch = [r["absence_fp_rate"] for r in cholec5 if r["absence_fp_rate"] is not None]
        summary[vname] = {
            "cholec5_J": round(float(np.mean([r["J"] for r in cholec5])), 6),
            "cholec5_F": round(float(np.mean([r["F"] for r in cholec5])), 6),
            "cholec5_JF": round(float(np.mean([r["J_and_F"] for r in cholec5])), 6),
            "cholec5_Dice": round(float(np.mean([r["Dice"] for r in cholec5])), 6),
            "cholec5_abs_fp": round(float(np.mean(abs_ch)), 6) if abs_ch else None,
            "sar_JF": round(float(np.mean([r["J_and_F"] for r in sar1])), 6) if sar1 else None,
            "all6_JF": round(float(np.mean([r["J_and_F"] for r in all_rows])), 6),
            "mean_track_fps": round(float(np.mean([r["track_fps"] for r in all_rows])), 2),
        }

    print("\n================ PROTOCOL 3 SUMMARY (E2E prompt='tool') ================", flush=True)
    for vname, s in summary.items():
        print(
            f"{vname:18s} | Cholec5 JF={s['cholec5_JF']:.4f} (AbsFP={s['cholec5_abs_fp']}) "
            f"| SAR JF={s['sar_JF']:.4f} | All6 JF={s['all6_JF']:.4f}",
            flush=True,
        )

    return {"summary": summary, "per_sequence": per_seq}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/screening/configs/p5_tracker_multimask_disambig.yaml",
    )
    parser.add_argument(
        "--protocol",
        type=str,
        choices=["p0", "p3", "all", "p3_worker"],
        default="all",
    )
    parser.add_argument("--seq-id", type=str, default=None)
    parser.add_argument("--worker-out", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.protocol == "p3_worker":
        assert args.seq_id and args.worker_out
        run_protocol3_single_video_worker(cfg, args.seq_id, args.worker_out)
        return

    t_all0 = time.time()
    out_json = cfg["output_json"]
    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {}

    payload.update(
        {
            "experiment_name": cfg["experiment_name"],
            "git": get_git_info(),
            "env": get_env_info(),
            "checkpoint_path": cfg["checkpoint_path"],
            "checkpoint_sha256": sha256_file(cfg["checkpoint_path"]),
            "config_path": args.config,
            "defaults": cfg["defaults"],
        }
    )

    if args.protocol in ("p0", "all"):
        payload["protocol0"] = run_protocol0(cfg)
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[Saved P0] -> {out_json}", flush=True)

    if args.protocol in ("p3", "all"):
        payload["protocol3"] = run_protocol3(cfg, args.config)
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"[Saved P3] -> {out_json}", flush=True)

    payload["total_wall_time_s"] = round(time.time() - t_all0, 2)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Done in {payload['total_wall_time_s']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
