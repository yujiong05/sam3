"""
Reproducible screening & ablation runner for Round 2:
Self-Calibrated Anti-Contamination Memory Gating (SC-AMG) on SAM 3.0.

Supports:
  - Protocol 0: Fixed-init full 16-sequence surgical screening (6-variant factorial ablation)
  - Protocol 3: End-to-end text-guided segmentation (5 surgeries, subprocess-isolated for 6 GB VRAM)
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.screening.eval_framework import (
    SequenceSpec,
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


def apply_tracker_variant(tracker, vcfg: Dict[str, Any]) -> None:
    """Configure tracker SC-AMG & absence suppression flags cleanly for one variant."""
    tracker.mf_threshold = float(vcfg.get("mf_threshold", 0.01))
    tracker.memory_gating_mode = str(vcfg.get("memory_gating_mode", "off"))
    tracker.memory_gating_force_recent = bool(vcfg.get("memory_gating_force_recent", True))
    tracker.memory_gating_min_score = float(vcfg.get("memory_gating_min_score", 0.25))
    tracker.memory_gating_ema_ratio = float(vcfg.get("memory_gating_ema_ratio", 0.55))
    tracker.memory_gating_ema_momentum = float(vcfg.get("memory_gating_ema_momentum", 0.15))
    tracker.memory_gating_min_iou = float(vcfg.get("memory_gating_min_iou", 0.50))
    tracker.memory_gating_area_max_ratio = float(vcfg.get("memory_gating_area_max_ratio", 3.5))
    tracker.memory_gating_area_high_conf_bypass = float(
        vcfg.get("memory_gating_area_high_conf_bypass", 0.75)
    )
    tracker.absence_suppress_enable = bool(vcfg.get("absence_suppress_enable", False))
    tracker.absence_logit_thresh = float(vcfg.get("absence_logit_thresh", 1.8))
    tracker.absence_iou_thresh = float(vcfg.get("absence_iou_thresh", 0.55))
    tracker.absence_eff_iou_thresh = float(vcfg.get("absence_eff_iou_thresh", 0.35))
    tracker.record_memory_gating_stats = True
    tracker._last_memory_gating_log = {}


def compute_gap_reentry_metrics(
    j_per_frame: Sequence[float],
    gt_masks: Sequence[np.ndarray],
    eval_indices: Sequence[int],
    rec_thresh: float = 0.5,
    rec_window: int = 3,
) -> Dict[str, Any]:
    """Identify internal absence gaps (vis -> abs+ -> vis) and measure re-entry recovery."""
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
                # Re-entry at t!
                post_js = [
                    idx_to_j[k]
                    for k in range(t, min(t + rec_window, len(gt_masks)))
                    if k in idx_to_j and vis_flags[k]
                ]
                recovered = any(val >= rec_thresh for val in post_js)
                gaps.append(
                    {
                        "gap_start": gap_start,
                        "reentry_frame": t,
                        "gap_len": t - gap_start,
                        "j_at_reentry": float(idx_to_j[t]),
                        "recovered_within_3": bool(recovered),
                    }
                )
                in_gap = False
            seen_vis = True
        else:
            if seen_vis and not in_gap:
                in_gap = True
                gap_start = t

    if not gaps:
        return {
            "num_reentry_gaps": 0,
            "mean_reentry_j1": None,
            "reentry_recovery_rate": None,
        }
    return {
        "num_reentry_gaps": len(gaps),
        "mean_reentry_j1": float(np.mean([g["j_at_reentry"] for g in gaps])),
        "reentry_recovery_rate": float(
            np.mean([1.0 if g["recovered_within_3"] else 0.0 for g in gaps])
        ),
        "gaps": gaps,
    }


def compute_memory_purity_audit(
    read_log: Dict[int, Dict[str, Any]],
    j_by_frame: Dict[int, float],
    gt_masks: Sequence[np.ndarray],
    preds: Sequence[np.ndarray],
) -> Dict[str, Any]:
    """Audit how clean vs polluted the actually-selected non-cond memory frames were."""
    total_reads = 0
    clean_reads = 0
    bad_vis_reads = 0
    abs_fp_reads = 0
    abs_tn_reads = 0
    for f_idx, info in read_log.items():
        for mem_t in info.get("selected_non_cond_frames", []):
            if mem_t not in j_by_frame:
                continue
            total_reads += 1
            gt_vis = bool(gt_masks[mem_t].any())
            if gt_vis:
                if j_by_frame[mem_t] >= 0.5:
                    clean_reads += 1
                else:
                    bad_vis_reads += 1
            else:
                if bool(preds[mem_t].any()):
                    abs_fp_reads += 1
                else:
                    abs_tn_reads += 1

    if total_reads == 0:
        return {
            "total_mem_reads": 0,
            "clean_read_ratio": None,
            "bad_vis_read_ratio": None,
            "abs_fp_read_ratio": None,
            "abs_tn_read_ratio": None,
        }
    return {
        "total_mem_reads": total_reads,
        "clean_read_ratio": round(clean_reads / total_reads, 4),
        "bad_vis_read_ratio": round(bad_vis_reads / total_reads, 4),
        "abs_fp_read_ratio": round(abs_fp_reads / total_reads, 4),
        "abs_tn_read_ratio": round(abs_tn_reads / total_reads, 4),
    }


def run_single_variant_protocol0(
    model,
    spec: SequenceSpec,
    vcfg: Dict[str, Any],
    pil_images,
    gt_masks: List[np.ndarray],
    dist_masks: Optional[List[np.ndarray]],
    cached_feats: Dict[int, Any],
) -> Dict[str, Any]:
    tracker = model.tracker
    apply_tracker_variant(tracker, vcfg)

    h, w = gt_masks[0].shape
    num_frames = len(gt_masks)
    first_vis = next(i for i, m in enumerate(gt_masks) if m.any())

    preds: List[np.ndarray] = [np.zeros((h, w), dtype=bool) for _ in range(num_frames)]
    preds[first_vis] = gt_masks[first_vis].astype(bool)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    admitted_count = 0
    total_tracked = 0
    suppressed_count = 0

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
        tracker.add_new_mask(
            state,
            frame_idx=first_vis,
            obj_id=1,
            mask=torch.as_tensor(gt_masks[first_vis], dtype=torch.bool),
        )
        tracker.propagate_in_video_preflight(state, run_mem_encoder=True)

        for t in range(first_vis + 1, num_frames):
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
                total_tracked += 1
                out_t = state["output_dict"]["non_cond_frame_outputs"].get(t, {})
                if out_t.get("mem_admitted", float(out_t.get("eff_iou_score", 0.0)) > tracker.mf_threshold):
                    admitted_count += 1
                if out_t.get("absence_suppressed", False):
                    suppressed_count += 1

        read_log = dict(tracker._last_memory_gating_log)
        tracker.clear_all_points_in_video(state)

    track_time = time.time() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / (1024**3)
    eval_indices = list(range(first_vis + 1, num_frames))

    metrics = evaluate_predictions(preds, gt_masks, dist_masks, frame_indices=eval_indices)
    j_by_frame = {t: j for t, j in zip(eval_indices, metrics["j_per_frame"])}
    gap_metrics = compute_gap_reentry_metrics(metrics["j_per_frame"], gt_masks, eval_indices)
    purity_metrics = compute_memory_purity_audit(read_log, j_by_frame, gt_masks, preds)

    # Compact result dict (drop long per-frame lists from JSON bloat except summary stats)
    res = {
        "J": round(metrics["J"], 4),
        "F": round(metrics["F"], 4),
        "J_and_F": round(metrics["J_and_F"], 4),
        "Dice": round(metrics["Dice"], 4),
        "visible_J": round(metrics["visible_J"], 4) if not np.isnan(metrics["visible_J"]) else None,
        "visible_F": round(metrics["visible_F"], 4) if not np.isnan(metrics["visible_F"]) else None,
        "visible_JF": round(metrics["visible_JF"], 4) if not np.isnan(metrics["visible_JF"]) else None,
        "n_frames": metrics["n_frames"],
        "n_visible": metrics["n_visible"],
        "n_absence": metrics["n_absence"],
        "absence_fp_rate": round(metrics["absence_fp_rate"], 4)
        if metrics["absence_fp_rate"] is not None
        else None,
        "absence_mean_fp_pixels": round(metrics["absence_mean_fp_pixels"], 1)
        if metrics["absence_mean_fp_pixels"] is not None
        else None,
        "wrong_inst_rate": round(metrics["wrong_inst_rate"], 4)
        if metrics["wrong_inst_rate"] is not None
        else None,
        "first_vis_frame": first_vis,
        "track_time_sec": round(track_time, 3),
        "tracker_fps": round(len(eval_indices) / max(track_time, 1e-6), 2),
        "peak_gpu_alloc_gib": round(peak_alloc, 3),
        "mem_admitted_rate": round(admitted_count / max(total_tracked, 1), 4),
        "absence_suppressed_count": suppressed_count,
        "reentry": gap_metrics,
        "memory_purity": purity_metrics,
        "dataset": spec.dataset,
        "surgery_id": spec.surgery_id,
        "difficulty_tags": spec.difficulty_tags,
    }
    return res


def paired_bootstrap_ci(
    diffs: List[float], n_boot: int = 5000, seed: int = 42
) -> Tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(arr.mean())
    if len(arr) == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_val, float(lo), float(hi)


def summarize_protocol0(per_variant: Dict[str, Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"by_variant": {}, "paired_vs_B0": {}}
    variants = list(per_variant.keys())

    def _agg(seq_map: Dict[str, Dict[str, Any]], filt=None) -> Dict[str, Any]:
        items = [v for v in seq_map.values() if filt is None or filt(v)]
        if not items:
            return {}
        abs_rates = [v["absence_fp_rate"] for v in items if v["absence_fp_rate"] is not None]
        abs_px = [v["absence_mean_fp_pixels"] for v in items if v["absence_mean_fp_pixels"] is not None]
        wrong_rates = [v["wrong_inst_rate"] for v in items if v["wrong_inst_rate"] is not None]
        vis_jfs = [v["visible_JF"] for v in items if v["visible_JF"] is not None]
        reentry_j1 = [
            v["reentry"]["mean_reentry_j1"]
            for v in items
            if v["reentry"]["mean_reentry_j1"] is not None
        ]
        reentry_rec = [
            v["reentry"]["reentry_recovery_rate"]
            for v in items
            if v["reentry"]["reentry_recovery_rate"] is not None
        ]
        clean_ratios = [
            v["memory_purity"]["clean_read_ratio"]
            for v in items
            if v["memory_purity"]["clean_read_ratio"] is not None
        ]
        absfp_ratios = [
            v["memory_purity"]["abs_fp_read_ratio"]
            for v in items
            if v["memory_purity"]["abs_fp_read_ratio"] is not None
        ]
        return {
            "num_sequences": len(items),
            "macro_J": round(float(np.mean([v["J"] for v in items])), 4),
            "macro_F": round(float(np.mean([v["F"] for v in items])), 4),
            "macro_JF": round(float(np.mean([v["J_and_F"] for v in items])), 4),
            "macro_Dice": round(float(np.mean([v["Dice"] for v in items])), 4),
            "macro_visible_JF": round(float(np.mean(vis_jfs)), 4) if vis_jfs else None,
            "mean_absence_fp_rate": round(float(np.mean(abs_rates)), 4) if abs_rates else None,
            "mean_absence_fp_pixels": round(float(np.mean(abs_px)), 1) if abs_px else None,
            "mean_wrong_inst_rate": round(float(np.mean(wrong_rates)), 4) if wrong_rates else None,
            "mean_reentry_j1": round(float(np.mean(reentry_j1)), 4) if reentry_j1 else None,
            "mean_reentry_recovery_rate": round(float(np.mean(reentry_rec)), 4) if reentry_rec else None,
            "mean_mem_clean_read_ratio": round(float(np.mean(clean_ratios)), 4) if clean_ratios else None,
            "mean_mem_absfp_read_ratio": round(float(np.mean(absfp_ratios)), 4) if absfp_ratios else None,
            "mean_mem_admitted_rate": round(float(np.mean([v["mem_admitted_rate"] for v in items])), 4),
            "total_absence_suppressed": int(sum(v["absence_suppressed_count"] for v in items)),
            "mean_tracker_fps": round(float(np.mean([v["tracker_fps"] for v in items])), 2),
            "max_peak_gpu_alloc_gib": round(float(max(v["peak_gpu_alloc_gib"] for v in items)), 3),
        }

    for vname in variants:
        smap = per_variant[vname]
        summary["by_variant"][vname] = {
            "overall": _agg(smap),
            "CholecSeg8k": _agg(smap, lambda x: x["dataset"] == "CholecSeg8k"),
            "SAR-RARP50": _agg(smap, lambda x: x["dataset"] == "SAR-RARP50"),
        }

    if "B0_official" in per_variant:
        b0 = per_variant["B0_official"]
        sids = list(b0.keys())
        for vname in variants:
            if vname == "B0_official":
                continue
            vm = per_variant[vname]
            diffs_jf = [vm[s]["J_and_F"] - b0[s]["J_and_F"] for s in sids]
            diffs_vis = [
                vm[s]["visible_JF"] - b0[s]["visible_JF"]
                for s in sids
                if vm[s]["visible_JF"] is not None and b0[s]["visible_JF"] is not None
            ]
            diffs_absfp = [
                vm[s]["absence_fp_rate"] - b0[s]["absence_fp_rate"]
                for s in sids
                if vm[s]["absence_fp_rate"] is not None and b0[s]["absence_fp_rate"] is not None
            ]
            # Surgery-level paired diffs (independent surgical units!)
            surg_map: Dict[str, List[float]] = {}
            for s in sids:
                surg_map.setdefault(b0[s]["surgery_id"], []).append(
                    vm[s]["J_and_F"] - b0[s]["J_and_F"]
                )
            surg_diffs = [float(np.mean(vals)) for vals in surg_map.values()]

            m_seq, lo_seq, hi_seq = paired_bootstrap_ci(diffs_jf)
            m_surg, lo_surg, hi_surg = paired_bootstrap_ci(surg_diffs)
            m_abs, lo_abs, hi_abs = paired_bootstrap_ci(diffs_absfp) if diffs_absfp else (0.0, 0.0, 0.0)
            wins = sum(1 for d in diffs_jf if d > 1e-4)
            losses = sum(1 for d in diffs_jf if d < -1e-4)
            ties = len(diffs_jf) - wins - losses

            summary["paired_vs_B0"][vname] = {
                "delta_JF_seq_mean": round(m_seq, 4),
                "delta_JF_seq_ci95": [round(lo_seq, 4), round(hi_seq, 4)],
                "delta_JF_surgery_mean": round(m_surg, 4),
                "delta_JF_surgery_ci95": [round(lo_surg, 4), round(hi_surg, 4)],
                "delta_vis_JF_mean": round(float(np.mean(diffs_vis)), 4) if diffs_vis else None,
                "delta_abs_fp_mean": round(m_abs, 4) if diffs_absfp else None,
                "delta_abs_fp_ci95": [round(lo_abs, 4), round(hi_abs, 4)] if diffs_absfp else None,
                "wins_losses_ties": [wins, losses, ties],
                "num_surgeries": len(surg_diffs),
            }

    return summary


def run_protocol3_single_video_worker(
    cfg_path: str, seq_id: str, variant_names_csv: str, out_json: str
) -> None:
    """Memory-safe isolated per-video worker for Protocol 3 end-to-end text segmentation.
    Caches exact official detector+backbone outputs once per video, then replays all
    variants identically on 6 GB VRAM without WDDM swapping."""
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    specs = {s.seq_id: s for s in load_manifest(cfg["manifest_path"])}
    spec = specs[seq_id]
    variant_names = [v.strip() for v in variant_names_csv.split(",") if v.strip()]
    text_cfg = cfg["text_protocol"]
    prompt = text_cfg["prompt"]

    pil_images, _, _, _ = load_sequence_data(spec)
    union_gts = load_cholec_union_masks(spec.source_path, text_cfg["target_classes"])
    h, w = union_gts[0].shape
    num_frames = len(pil_images)

    model = build_sam3_video_model(
        checkpoint_path=cfg["checkpoint_path"],
        load_from_HF=False,
        apply_temporal_disambiguation=True,
        device="cuda",
    )

    orig_init_state = model.tracker.init_state

    def _cpu_offload_init_state(*args, **kwargs):
        kwargs["offload_state_to_cpu"] = True
        return orig_init_state(*args, **kwargs)

    model.tracker.init_state = _cpu_offload_init_state

    # Step 1: Cache exact official single-frame detector + backbone outputs onto CPU
    torch.cuda.reset_peak_memory_stats()
    t_det0 = time.time()
    det_cache: Dict[int, Any] = {}
    shared_pos = None
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        det_state = model.init_state(
            pil_images, offload_video_to_cpu=True, offload_state_to_cpu=True
        )
        det_state["text_prompt"] = prompt
        det_state["input_batch"].find_text_batch[0] = prompt
        for t in range(num_frames):
            det_state["input_batch"].find_inputs[t].text_ids[...] = model.TEXT_ID_FOR_TEXT
        text_outputs = model.detector.backbone.forward_text(
            det_state["input_batch"].find_text_batch, device=model.device
        )
        sam_mask_decoder = model.tracker.sam_mask_decoder
        for f_idx in range(num_frames):
            tmp_buf: Dict[int, Any] = {}
            model.detector._build_multigpu_buffer_next_chunk(
                backbone_out={
                    "img_batch_all_stages": det_state["input_batch"].img_batch,
                    **text_outputs,
                },
                find_inputs=det_state["input_batch"].find_inputs,
                geometric_prompt=det_state["constants"]["empty_geometric_prompt"],
                frame_idx_begin=f_idx,
                frame_idx_end=f_idx + 1,
                num_frames=num_frames,
                multigpu_buffer=tmp_buf,
                run_nms=model.det_nms_thresh > 0.0,
                nms_prob_thresh=model.score_threshold_detection,
                nms_iou_thresh=model.det_nms_thresh,
            )
            fb = tmp_buf[f_idx]
            pred_probs = fb["pred_logits"][0].squeeze(-1).sigmoid()
            pred_boxes_xyxy = fb["pred_boxes_xyxy"][0]
            pred_masks = fb["pred_masks"][0]
            pos_idx = torch.where(pred_probs > model.score_threshold_detection)
            fpn = [
                sam_mask_decoder.conv_s0(fb["tracker_backbone_fpn_0"][0]).to(torch.bfloat16).cpu(),
                sam_mask_decoder.conv_s1(fb["tracker_backbone_fpn_1"][0]).to(torch.bfloat16).cpu(),
                fb["tracker_backbone_fpn_2"][0].to(torch.bfloat16).cpu(),
            ]
            if shared_pos is None:
                shared_pos = [p.to(torch.bfloat16).cpu() for p in fb["tracker_backbone_pos_enc"][0]]
            det_cache[f_idx] = {
                "det_out": {
                    "bbox": pred_boxes_xyxy[pos_idx[0], pos_idx[1]].cpu(),
                    "mask": pred_masks[pos_idx[0], pos_idx[1]].to(torch.bfloat16).cpu(),
                    "scores": pred_probs[pos_idx[0], pos_idx[1]].cpu(),
                },
                "img": det_state["input_batch"].img_batch[f_idx].to(torch.bfloat16).cpu(),
                "fpn": fpn,
            }
            del tmp_buf, fb
        model.reset_state(det_state)
        del text_outputs
    torch.cuda.empty_cache()
    det_dt = round(time.time() - t_det0, 2)
    det_peak = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    print(f"[P3] {seq_id}: cached {num_frames} frames in {det_dt}s (peak={det_peak:.3f} GiB)", flush=True)

    # Offload detector to CPU now that all detector+backbone features are cached:
    # avoids >6.0 GiB WDDM swap thrashing on 6 GB RTX 4050 during multi-track replay!
    model.detector.cpu()
    gc.collect()
    torch.cuda.empty_cache()

    shared_pos_gpu = [x.cuda(non_blocking=True) for x in shared_pos]

    def _cached_run_bb_det(
        frame_idx,
        num_frames,
        input_batch,
        geometric_prompt,
        feature_cache,
        reverse,
        allow_new_detections,
    ):
        entry = det_cache[frame_idx]
        fpn_g = [x.cuda(non_blocking=True) for x in entry["fpn"]]
        feature_cache[frame_idx] = (
            entry["img"].float().cuda(non_blocking=True),
            {
                "tracker_backbone_out": {
                    "vision_features": fpn_g[-1],
                    "vision_pos_enc": shared_pos_gpu,
                    "backbone_fpn": fpn_g,
                }
            },
        )
        feature_cache.pop(frame_idx - 1 if not reverse else frame_idx + 1, None)
        scores = entry["det_out"]["scores"].cuda(non_blocking=True)
        if not allow_new_detections:
            empty_mask = torch.zeros(
                (0,) + entry["det_out"]["mask"].shape[1:],
                device="cuda",
                dtype=torch.float32,
            )
            return {
                "bbox": torch.zeros((0, 4), device="cuda", dtype=torch.float32),
                "mask": empty_mask,
                "scores": torch.zeros((0,), device="cuda", dtype=torch.float32),
            }
        return {
            "bbox": entry["det_out"]["bbox"].cuda(non_blocking=True),
            "mask": entry["det_out"]["mask"].float().cuda(non_blocking=True),
            "scores": scores,
        }

    model.run_backbone_and_detection = _cached_run_bb_det

    out_per_variant: Dict[str, Any] = {}
    for vname in variant_names:
        vcfg = cfg["variants"][vname]
        apply_tracker_variant(model.tracker, vcfg)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        preds = [np.zeros((h, w), dtype=bool) for _ in range(num_frames)]
        unique_obj_ids = set()

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = model.init_state(
                pil_images, offload_video_to_cpu=True, offload_state_to_cpu=True
            )
            model.add_prompt(state, frame_idx=0, text_str=prompt)
            for fidx, out in model.propagate_in_video(
                state, start_frame_idx=0, max_frame_num_to_track=num_frames - 1, reverse=False
            ):
                masks = out["out_binary_masks"]
                oids = out["out_obj_ids"].tolist()
                unique_obj_ids.update(oids)
                if len(masks) > 0:
                    if isinstance(masks, torch.Tensor):
                        preds[fidx] = masks.any(dim=0).cpu().numpy()
                    else:
                        preds[fidx] = np.any(masks, axis=0)
                state["cached_frame_outputs"].pop(fidx, None)
            model.reset_state(state)
        torch.cuda.empty_cache()

        dt = time.time() - t0
        peak_alloc = max(det_peak, torch.cuda.max_memory_allocated() / (1024**3))
        metrics = evaluate_predictions(preds, union_gts)
        res = {
            "seq_id": seq_id,
            "surgery_id": spec.surgery_id,
            "variant": vname,
            "prompt": prompt,
            "J": round(metrics["J"], 4),
            "F": round(metrics["F"], 4),
            "J_and_F": round(metrics["J_and_F"], 4),
            "Dice": round(metrics["Dice"], 4),
            "visible_JF": round(metrics["visible_JF"], 4) if not np.isnan(metrics["visible_JF"]) else None,
            "absence_fp_rate": round(metrics["absence_fp_rate"], 4)
            if metrics["absence_fp_rate"] is not None
            else None,
            "num_unique_tracks": len(unique_obj_ids),
            "det_cache_sec": det_dt,
            "track_time_sec": round(dt, 2),
            "track_fps": round(num_frames / max(dt, 1e-6), 2),
            "peak_gpu_alloc_gib": round(peak_alloc, 3),
        }
        out_per_variant[vname] = res
        print(
            f"[P3] {seq_id} {vname:24s}: J&F={res['J_and_F']:.4f} (J={res['J']:.4f}, F={res['F']:.4f}, "
            f"AbsFP={res['absence_fp_rate']}, tracks={res['num_unique_tracks']}, "
            f"trk_t={res['track_time_sec']}s, VRAM={res['peak_gpu_alloc_gib']:.3f}GiB)",
            flush=True,
        )

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_per_variant, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="experiments/screening/configs/p2_memory_quality_gating.yaml",
    )
    parser.add_argument(
        "--out",
        default="experiments/screening/results/p2_memory_quality_gating.json",
    )
    parser.add_argument("--run-protocol3", action="store_true")
    parser.add_argument("--protocol3-only", action="store_true")
    parser.add_argument("--only-variants", nargs="+", default=None)
    parser.add_argument("--protocol3-variants", nargs="+", default=["B0_official", "A5_sc_amg_keep_recent"])
    parser.add_argument("--p3-worker", nargs=3, metavar=("SEQ_ID", "VARIANT", "OUT_JSON"))
    args = parser.parse_args()

    if args.p3_worker:
        run_protocol3_single_video_worker(
            args.config, args.p3_worker[0], args.p3_worker[1], args.p3_worker[2]
        )
        return

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    specs = load_manifest(cfg["manifest_path"])
    all_variants = cfg["variants"]

    existing_blob: Dict[str, Any] = {}
    if os.path.exists(args.out) and (args.only_variants is not None or args.protocol3_only):
        with open(args.out, "r", encoding="utf-8") as f:
            existing_blob = json.load(f)

    if args.protocol3_only:
        per_variant = existing_blob["protocol_0_fixed_init"]["per_variant"]
        model_load_sec = existing_blob["meta"]["model_load_sec"]
    else:
        run_variants = (
            {k: all_variants[k] for k in args.only_variants}
            if args.only_variants is not None
            else all_variants
        )
        t_load0 = time.time()
        model = build_sam3_video_model(
            checkpoint_path=cfg["checkpoint_path"],
            load_from_HF=False,
            apply_temporal_disambiguation=True,
            device="cuda",
        )
        model_load_sec = round(time.time() - t_load0, 2)
        print(
            f"Model loaded in {model_load_sec}s. Running Protocol 0 on {len(specs)} sequences x {len(run_variants)} variants...",
            flush=True,
        )

        per_variant: Dict[str, Dict[str, Dict[str, Any]]] = (
            dict(existing_blob.get("protocol_0_fixed_init", {}).get("per_variant", {}))
            if existing_blob
            else {}
        )
        for v in run_variants:
            per_variant[v] = {}

        shared_rgb_cache: Dict[str, Any] = {}
        shared_feat_cache: Dict[str, Dict[int, Any]] = {}

        for s_idx, spec in enumerate(specs, 1):
            pil_images, gt_masks, dist_masks, _ = load_sequence_data(
                spec, shared_rgb_cache=shared_rgb_cache
            )
            cache_key = os.path.abspath(spec.source_path)
            if cache_key in shared_feat_cache:
                cached_feats = shared_feat_cache[cache_key]
                bb_sec = 0.0
            else:
                cached_feats, bb_sec, bb_alloc, _ = extract_tracker_backbone_cache(model, pil_images)
                if spec.dataset == "SAR-RARP50":
                    shared_feat_cache[cache_key] = cached_feats

            print(f"\n[{s_idx:02d}/{len(specs)}] {spec.seq_id} ({spec.dataset}, {spec.surgery_id}, bb={bb_sec:.1f}s)", flush=True)
            for vname, vcfg in run_variants.items():
                res = run_single_variant_protocol0(
                    model, spec, vcfg, pil_images, gt_masks, dist_masks, cached_feats
                )
                per_variant[vname][spec.seq_id] = res
                print(
                    f"  {vname:24s}: J&F={res['J_and_F']:.4f} (J={res['J']:.4f}, F={res['F']:.4f}, "
                    f"VisJF={res['visible_JF']}, AbsFP={res['absence_fp_rate']}, "
                    f"Adm={res['mem_admitted_rate']:.2f}, CleanRd={res['memory_purity']['clean_read_ratio']}, "
                    f"Sup={res['absence_suppressed_count']}, FPS={res['tracker_fps']})",
                    flush=True,
                )

            if spec.dataset != "SAR-RARP50":
                del cached_feats
                gc.collect()

        shared_feat_cache.clear()
        shared_rgb_cache.clear()
        del model
        torch.cuda.empty_cache()
        gc.collect()

    p0_summary = summarize_protocol0(per_variant)

    result_blob: Dict[str, Any] = {
        "meta": {
            "experiment_name": cfg["experiment_name"],
            "git": get_git_info(),
            "env": get_env_info(),
            "checkpoint_path": cfg["checkpoint_path"],
            "checkpoint_sha256": cfg["checkpoint_sha256"],
            "config_path": args.config,
            "model_load_sec": model_load_sec,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "protocol_0_fixed_init": {
            "summary": p0_summary,
            "per_variant": per_variant,
        },
    }

    if args.run_protocol3:
        p3_seqs = cfg["text_protocol"]["sequences"]
        p3_results: Dict[str, Dict[str, Any]] = {v: {} for v in args.protocol3_variants}
        tmp_dir = os.path.join(os.path.dirname(args.out), "_tmp_p3")
        os.makedirs(tmp_dir, exist_ok=True)
        variants_csv = ",".join(args.protocol3_variants)
        for sid in p3_seqs:
            tmp_json = os.path.join(tmp_dir, f"{sid}__all.json")
            if not os.path.exists(tmp_json):
                cmd = [
                    sys.executable,
                    "-u",
                    os.path.abspath(__file__),
                    "--config",
                    args.config,
                    "--p3-worker",
                    sid,
                    variants_csv,
                    tmp_json,
                ]
                subprocess.check_call(cmd, cwd=REPO_ROOT)
            with open(tmp_json, "r", encoding="utf-8") as f:
                per_v = json.load(f)
            for vname in args.protocol3_variants:
                p3_results[vname][sid] = per_v[vname]

        p3_summary = {}
        for vname, smap in p3_results.items():
            items = list(smap.values())
            p3_summary[vname] = {
                "num_sequences": len(items),
                "macro_J": round(float(np.mean([x["J"] for x in items])), 4),
                "macro_F": round(float(np.mean([x["F"] for x in items])), 4),
                "macro_JF": round(float(np.mean([x["J_and_F"] for x in items])), 4),
                "macro_Dice": round(float(np.mean([x["Dice"] for x in items])), 4),
                "mean_track_fps": round(float(np.mean([x["track_fps"] for x in items])), 2),
                "max_peak_gpu_alloc_gib": round(float(max(x["peak_gpu_alloc_gib"] for x in items)), 3),
            }
        result_blob["protocol_3_text_e2e"] = {
            "summary": p3_summary,
            "per_variant": p3_results,
        }
        print("\n================ PROTOCOL 3 (TEXT E2E) SUMMARY ================", flush=True)
        for vname, s in p3_summary.items():
            print(
                f"{vname:24s} | Macro J&F={s['macro_JF']:.4f} (J={s['macro_J']:.4f}, F={s['macro_F']:.4f}, "
                f"Dice={s['macro_Dice']:.4f}) | trkFPS={s['mean_track_fps']} | VRAM={s['max_peak_gpu_alloc_gib']:.3f}GiB",
                flush=True,
            )

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result_blob, f, indent=2, ensure_ascii=False)

    print("\n================ PROTOCOL 0 SUMMARY ================", flush=True)
    for vname, s in p0_summary["by_variant"].items():
        ov = s["overall"]
        ch = s["CholecSeg8k"]
        sr = s["SAR-RARP50"]
        print(
            f"{vname:20s} | Overall J&F={ov['macro_JF']:.4f} (Cholec={ch['macro_JF']:.4f}, SAR={sr['macro_JF']:.4f}) "
            f"| VisJF={ov['macro_visible_JF']:.4f} | AbsFP={ov['mean_absence_fp_rate']:.4f} "
            f"| ReEntryJ1={ov['mean_reentry_j1']} | CleanRd={ov['mean_mem_clean_read_ratio']} "
            f"| AbsFPRd={ov['mean_mem_absfp_read_ratio']} | FPS={ov['mean_tracker_fps']}",
            flush=True,
        )
    print("\n================ PAIRED VS B0_official ================", flush=True)
    for vname, st in p0_summary["paired_vs_B0"].items():
        print(
            f"{vname:20s} | dJF_seq={st['delta_JF_seq_mean']:+.4f} {st['delta_JF_seq_ci95']} "
            f"| dJF_surg={st['delta_JF_surgery_mean']:+.4f} {st['delta_JF_surgery_ci95']} "
            f"| dAbsFP={st['delta_abs_fp_mean']:+.4f} {st['delta_abs_fp_ci95']} "
            f"| W/L/T={st['wins_losses_ties']}",
            flush=True,
        )
    print(f"\nSaved full results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
