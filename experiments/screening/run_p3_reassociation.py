"""End-to-end text-guided surgical video segmentation benchmark & factor ablation
for Round 3: Evidence-Aware Drift Reconditioning & Lifecycle Calibration (EADR).

Strictly follows AGENTS.md & EXPERIMENT_STATUS.md:
- FP32 weights + `torch.autocast("cuda", dtype=torch.bfloat16)`
- Per-video isolated subprocess + single-frame detector/FPN caching + CPU frame list
  + `model.detector.cpu()` offload to prevent 6 GiB WDDM swap thrashing on RTX 4050
- Zero access to the 9 held-out blind-test surgeries.
"""

import argparse
import gc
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
    load_cholec_union_masks,
    load_manifest,
    load_sequence_data,
)
from sam3.model_builder import build_sam3_video_model


DEFAULT_VIDEO_ATTRS: Dict[str, Any] = {
    "masklet_confirmation_enable": False,
    "masklet_confirmation_consecutive_det_thresh": 3,
    "suppress_unmatched_only_within_hotstart": True,
    "reconstruction_bbox_iou_thresh": 0.0,
    "reconstruction_bbox_det_score": 0.0,
    "empty_init_gate_mode": "off",
    "empty_init_fallback_thresh": 0.50,
    "sync_recondition_memory_and_output": False,
    "recondition_ignore_low_tracker_score": False,
    "recondition_memory_purge_window": 0,
    "mismatch_recondition_enable": False,
    "mismatch_recondition_det_score": 0.65,
    "mismatch_recondition_min_iou": 0.20,
    "mismatch_recondition_max_iou": 0.75,
    "mismatch_recondition_min_area_ratio": 0.55,
    "mismatch_recondition_cooldown": 4,
    "evidence_lifecycle_enable": False,
    "lifecycle_confirm_iou_thresh": 0.35,
    "lifecycle_init_keep_alive": 5,
    "lifecycle_match_bonus": 2,
    "lifecycle_max_keep_alive": 16,
    "lifecycle_min_keep_alive": -4,
    "lifecycle_probation_frames": 8,
    "lifecycle_min_confirm_hits": 1,
    "lifecycle_probation_unmatch_streak": 6,
    "lifecycle_lowconf_unmatch_streak": 2,
    "lifecycle_lowconf_trk_prob": 0.78,
    "lifecycle_highconf_hold_prob": 0.85,
    "lifecycle_max_unmatch_streak": 12,
    "lifecycle_decay_on_empty": False,
    "suppress_zombie_memory_encode": False,
    "record_reassoc_stats": True,
}


def get_git_info() -> Dict[str, str]:
    def _run(cmd: List[str]) -> str:
        try:
            return subprocess.check_output(cmd, cwd=REPO_ROOT).decode("utf-8").strip()
        except Exception:
            return "unknown"

    return {
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "commit_short": _run(["git", "rev-parse", "--short", "HEAD"]),
        "status_short": _run(["git", "status", "--short"]),
    }


def get_env_info() -> Dict[str, Any]:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 3)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "gpu_total_vram_gib": vram_gib,
    }


def load_sar_union_masks(zip_path: str) -> List[np.ndarray]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        mask_entries = sorted(
            [n for n in zf.namelist() if n.endswith(".png") and "segmentation/" in n]
        )
        masks: List[np.ndarray] = []
        for entry in mask_entries:
            arr = np.array(Image.open(zf.open(entry)))
            if arr.ndim == 3:
                arr = arr[..., 0]
            masks.append(arr > 0)
    return masks


def load_target_union_gts(spec: SequenceSpec, cfg: Dict[str, Any]) -> List[np.ndarray]:
    if spec.dataset == "CholecSeg8k":
        return load_cholec_union_masks(spec.source_path, cfg["cholec_target_classes"])
    elif spec.dataset == "SAR-RARP50":
        return load_sar_union_masks(spec.source_path)
    else:
        raise ValueError(f"Unsupported dataset: {spec.dataset}")


def apply_video_variant(model, params: Dict[str, Any]) -> None:
    merged = dict(DEFAULT_VIDEO_ATTRS)
    merged.update(params or {})
    for k, v in merged.items():
        setattr(model, k, v)
    model.reset_reassoc_stats()


def paired_bootstrap_ci(
    diffs: Sequence[float], n_boot: int = 10000, seed: int = 42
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


def compute_temporal_drift(
    j_per_frame: List[float], f_per_frame: List[float], gts: List[np.ndarray]
) -> Dict[str, Optional[float]]:
    vis_jf = [
        0.5 * (j + f)
        for j, f, g in zip(j_per_frame, f_per_frame, gts)
        if bool(g.any())
    ]
    if len(vis_jf) < 4:
        return {"early_half_vis_JF": None, "late_half_vis_JF": None, "drift_delta": None}
    mid = len(vis_jf) // 2
    early = float(np.mean(vis_jf[:mid]))
    late = float(np.mean(vis_jf[mid:]))
    return {
        "early_half_vis_JF": round(early, 4),
        "late_half_vis_JF": round(late, 4),
        "drift_delta": round(late - early, 4),
    }


def run_single_video_worker(
    cfg_path: str,
    seq_id: str,
    prompt: str,
    variant_names_csv: str,
    out_json: str,
) -> None:
    """Isolated per-video subprocess worker:
    1) Extracts exact single-frame Sam3Image detections + FPN features once onto CPU RAM
       (keeping `img_batch` offloaded as CPU tensor list so peak VRAM stays ~4.6 GiB).
    2) Offloads `model.detector.cpu()` so multi-variant Sam3VideoBase replay runs at
       ~1.8-2.4 GiB VRAM without any Windows WDDM paging.
    """
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    specs = {s.seq_id: s for s in load_manifest(cfg["manifest_path"])}
    spec = specs[seq_id]
    variant_names = [v.strip() for v in variant_names_csv.split(",") if v.strip()]

    pil_images, _, _, _ = load_sequence_data(spec)
    union_gts = load_target_union_gts(spec, cfg)
    h, w = union_gts[0].shape
    num_frames = len(pil_images)

    model = build_sam3_video_model(
        checkpoint_path=cfg["checkpoint_path"],
        load_from_HF=False,
        apply_temporal_disambiguation=True,
        device="cuda",
    )

    orig_tracker_init_state = model.tracker.init_state

    def _cpu_offload_tracker_init(*args, **kwargs):
        kwargs["offload_state_to_cpu"] = True
        return orig_tracker_init_state(*args, **kwargs)

    model.tracker.init_state = _cpu_offload_tracker_init

    # Step 1: Single-frame detector & tracker-FPN caching
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_det0 = time.time()
    det_cache: Dict[int, Dict[str, Any]] = {}
    det_video_res_masks: Dict[int, np.ndarray] = {}
    shared_pos = None
    det_hit_frames = 0
    top_scores_per_frame: List[float] = []

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        det_state = model.init_state(
            pil_images, offload_video_to_cpu=True, offload_state_to_cpu=True
        )
        # Keep input frame tensors on CPU as an indexable list (supported natively by
        # Sam3Image._get_img_feats lines 145-155) to save ~1.0-1.2 GiB GPU VRAM!
        cpu_frames_list = [
            det_state["input_batch"].img_batch[i].cpu() for i in range(num_frames)
        ]
        det_state["input_batch"].img_batch = cpu_frames_list
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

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
            kept_scores = pred_probs[pos_idx[0], pos_idx[1]]
            kept_masks = pred_masks[pos_idx[0], pos_idx[1]]
            if kept_scores.numel() > 0:
                det_hit_frames += 1
                top_scores_per_frame.append(float(kept_scores.max().item()))
                dm_vid = (
                    F.interpolate(
                        kept_masks.unsqueeze(1).float(),
                        size=(h, w),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(1)
                    > 0
                ).cpu().numpy()
            else:
                dm_vid = np.zeros((0, h, w), dtype=bool)
            det_video_res_masks[f_idx] = dm_vid

            fpn = [
                sam_mask_decoder.conv_s0(fb["tracker_backbone_fpn_0"][0])
                .to(torch.bfloat16)
                .cpu(),
                sam_mask_decoder.conv_s1(fb["tracker_backbone_fpn_1"][0])
                .to(torch.bfloat16)
                .cpu(),
                fb["tracker_backbone_fpn_2"][0].to(torch.bfloat16).cpu(),
            ]
            if shared_pos is None:
                shared_pos = [
                    p.to(torch.bfloat16).cpu()
                    for p in fb["tracker_backbone_pos_enc"][0]
                ]
            det_cache[f_idx] = {
                "det_out": {
                    "bbox": pred_boxes_xyxy[pos_idx[0], pos_idx[1]].cpu(),
                    "mask": kept_masks.to(torch.bfloat16).cpu(),
                    "scores": kept_scores.cpu(),
                },
                "img": cpu_frames_list[f_idx].to(torch.bfloat16),
                "fpn": fpn,
            }
            del tmp_buf, fb

        model.reset_state(det_state)
        del det_state, text_outputs

    det_cache_sec = round(time.time() - t_det0, 3)
    det_peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    det_mean_top = (
        round(float(np.mean(top_scores_per_frame)), 4) if top_scores_per_frame else 0.0
    )
    det_max_score = (
        round(float(np.max(top_scores_per_frame)), 4) if top_scores_per_frame else 0.0
    )
    print(
        f"[Worker] {seq_id} (prompt={prompt!r}): cached {num_frames} frames in {det_cache_sec:.2f}s "
        f"(hits={det_hit_frames}/{num_frames}, mean_top={det_mean_top:.3f}, max={det_max_score:.3f}, det_VRAM={det_peak_gib:.3f} GiB)",
        flush=True,
    )

    # Offload detector to CPU so Step 2 multi-variant tracker replay stays well under 3 GiB VRAM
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
        if not allow_new_detections:
            empty_m = torch.zeros(
                (0,) + entry["det_out"]["mask"].shape[1:],
                device="cuda",
                dtype=torch.float32,
            )
            return {
                "bbox": torch.zeros((0, 4), device="cuda", dtype=torch.float32),
                "mask": empty_m,
                "scores": torch.zeros((0,), device="cuda", dtype=torch.float32),
            }
        return {
            "bbox": entry["det_out"]["bbox"].float().cuda(non_blocking=True),
            "mask": entry["det_out"]["mask"].float().cuda(non_blocking=True),
            "scores": entry["det_out"]["scores"].float().cuda(non_blocking=True),
        }

    model.run_backbone_and_detection = _cached_run_bb_det

    out_per_variant: Dict[str, Any] = {}
    for vname in variant_names:
        vcfg = cfg["variants"][vname]
        vmode = vcfg.get("mode", "video")

        if vmode == "det_only":
            t0 = time.time()
            preds: List[np.ndarray] = []
            total_det_inst = 0
            det_precs: List[float] = []
            for f_idx in range(num_frames):
                dm = det_video_res_masks[f_idx]
                total_det_inst += len(dm)
                for m_single in dm:
                    area = float(m_single.sum())
                    if area > 0:
                        det_precs.append(
                            float(np.logical_and(m_single, union_gts[f_idx]).sum())
                            / area
                        )
                preds.append(dm.any(axis=0) if len(dm) > 0 else np.zeros((h, w), dtype=bool))
            trk_sec = round(time.time() - t0, 4)
            metrics = evaluate_predictions(preds, union_gts)
            drift_info = compute_temporal_drift(
                metrics["j_per_frame"], metrics["f_per_frame"], union_gts
            )
            out_per_variant[vname] = {
                "seq_id": seq_id,
                "dataset": spec.dataset,
                "surgery_id": spec.surgery_id,
                "difficulty_tags": spec.difficulty_tags,
                "variant": vname,
                "prompt": prompt,
                "J": round(metrics["J"], 4),
                "F": round(metrics["F"], 4),
                "J_and_F": round(metrics["J_and_F"], 4),
                "Dice": round(metrics["Dice"], 4),
                "visible_J": round(metrics["visible_J"], 4)
                if not np.isnan(metrics["visible_J"])
                else None,
                "visible_F": round(metrics["visible_F"], 4)
                if not np.isnan(metrics["visible_F"])
                else None,
                "visible_JF": round(metrics["visible_JF"], 4)
                if not np.isnan(metrics["visible_JF"])
                else None,
                "n_frames": metrics["n_frames"],
                "n_visible": metrics["n_visible"],
                "n_absence": metrics["n_absence"],
                "absence_fp_rate": round(metrics["absence_fp_rate"], 4)
                if metrics["absence_fp_rate"] is not None
                else None,
                "absence_mean_fp_pixels": round(metrics["absence_mean_fp_pixels"], 1)
                if metrics["absence_mean_fp_pixels"] is not None
                else None,
                "temporal_drift": drift_info,
                "num_unique_tracks": None,
                "mean_active_tracks_per_frame": round(total_det_inst / max(num_frames, 1), 3),
                "zombie_track_frame_ratio": 0.0,
                "mean_track_gt_precision": round(float(np.mean(det_precs)), 4)
                if det_precs
                else None,
                "reassoc_stats": {},
                "det_hit_frames": det_hit_frames,
                "det_mean_top_score": det_mean_top,
                "det_max_score": det_max_score,
                "det_cache_sec": det_cache_sec,
                "det_peak_gpu_gib": det_peak_gib,
                "track_time_sec": trk_sec,
                "track_fps": None,
                "track_peak_gpu_gib": 0.0,
                "peak_gpu_alloc_gib": det_peak_gib,
            }
            print(
                f"  {vname:24s}: J&F={out_per_variant[vname]['J_and_F']:.4f} "
                f"(J={out_per_variant[vname]['J']:.4f}, F={out_per_variant[vname]['F']:.4f}, "
                f"AbsFP={out_per_variant[vname]['absence_fp_rate']})",
                flush=True,
            )
            continue

        # Video tracking mode
        apply_video_variant(model, vcfg.get("params", {}))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_trk0 = time.time()

        preds = [np.zeros((h, w), dtype=bool) for _ in range(num_frames)]
        unique_obj_ids = set()
        total_emitted_track_frames = 0
        zombie_track_frames = 0
        track_gt_precisions: List[float] = []

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = model.init_state(
                pil_images, offload_video_to_cpu=True, offload_state_to_cpu=True
            )
            st["input_batch"].img_batch = cpu_frames_list
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            st["text_prompt"] = prompt
            st["input_batch"].find_text_batch[0] = prompt
            for t in range(num_frames):
                st["input_batch"].find_inputs[t].text_ids[...] = model.TEXT_ID_FOR_TEXT

            for f_idx, pout in model.propagate_in_video(st, start_frame_idx=0):
                obm = pout["out_binary_masks"]
                oids = pout["out_obj_ids"]
                if len(obm) > 0:
                    preds[f_idx] = obm.any(axis=0).astype(bool)
                dm_f = det_video_res_masks[f_idx]
                gt_f = union_gts[f_idx]
                for oid, m_trk in zip(oids, obm):
                    unique_obj_ids.add(int(oid))
                    total_emitted_track_frames += 1
                    area = float(m_trk.sum())
                    if area > 0:
                        track_gt_precisions.append(
                            float(np.logical_and(m_trk, gt_f).sum()) / area
                        )
                    max_diou = (
                        max((compute_jaccard(m_trk, d) for d in dm_f), default=0.0)
                        if len(dm_f) > 0
                        else 0.0
                    )
                    if (len(dm_f) > 0 and max_diou < 0.10) or (not gt_f.any() and area > 0):
                        zombie_track_frames += 1

            reassoc_stats = dict(model._reassoc_stats)
            model.reset_state(st)
            del st

        trk_sec = round(time.time() - t_trk0, 3)
        trk_peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        metrics = evaluate_predictions(preds, union_gts)
        drift_info = compute_temporal_drift(
            metrics["j_per_frame"], metrics["f_per_frame"], union_gts
        )

        res = {
            "seq_id": seq_id,
            "dataset": spec.dataset,
            "surgery_id": spec.surgery_id,
            "difficulty_tags": spec.difficulty_tags,
            "variant": vname,
            "prompt": prompt,
            "J": round(metrics["J"], 4),
            "F": round(metrics["F"], 4),
            "J_and_F": round(metrics["J_and_F"], 4),
            "Dice": round(metrics["Dice"], 4),
            "visible_J": round(metrics["visible_J"], 4)
            if not np.isnan(metrics["visible_J"])
            else None,
            "visible_F": round(metrics["visible_F"], 4)
            if not np.isnan(metrics["visible_F"])
            else None,
            "visible_JF": round(metrics["visible_JF"], 4)
            if not np.isnan(metrics["visible_JF"])
            else None,
            "n_frames": metrics["n_frames"],
            "n_visible": metrics["n_visible"],
            "n_absence": metrics["n_absence"],
            "absence_fp_rate": round(metrics["absence_fp_rate"], 4)
            if metrics["absence_fp_rate"] is not None
            else None,
            "absence_mean_fp_pixels": round(metrics["absence_mean_fp_pixels"], 1)
            if metrics["absence_mean_fp_pixels"] is not None
            else None,
            "temporal_drift": drift_info,
            "num_unique_tracks": len(unique_obj_ids),
            "mean_active_tracks_per_frame": round(
                total_emitted_track_frames / max(num_frames, 1), 3
            ),
            "zombie_track_frame_ratio": round(
                zombie_track_frames / max(total_emitted_track_frames, 1), 4
            ),
            "mean_track_gt_precision": round(float(np.mean(track_gt_precisions)), 4)
            if track_gt_precisions
            else None,
            "reassoc_stats": reassoc_stats,
            "det_hit_frames": det_hit_frames,
            "det_mean_top_score": det_mean_top,
            "det_max_score": det_max_score,
            "det_cache_sec": det_cache_sec,
            "det_peak_gpu_gib": det_peak_gib,
            "track_time_sec": trk_sec,
            "track_fps": round(num_frames / max(trk_sec, 1e-6), 2),
            "track_peak_gpu_gib": trk_peak_gib,
            "peak_gpu_alloc_gib": round(max(det_peak_gib, trk_peak_gib), 3),
        }
        out_per_variant[vname] = res
        print(
            f"  {vname:24s}: J&F={res['J_and_F']:.4f} (J={res['J']:.4f}, F={res['F']:.4f}, "
            f"AbsFP={res['absence_fp_rate']}, Trks={res['num_unique_tracks']}, "
            f"ZombieR={res['zombie_track_frame_ratio']:.3f}, Prec={res['mean_track_gt_precision']}, "
            f"MisRec={reassoc_stats.get('mismatch_recond_count', 0)}, "
            f"SupF={reassoc_stats.get('zombie_soft_suppressed_frames', 0)}, "
            f"FPS={res['track_fps']}, trkVRAM={trk_peak_gib:.2f}GiB)",
            flush=True,
        )

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_per_variant, f, indent=2, ensure_ascii=False)


def run_uncached_streaming_worker(
    cfg_path: str, seq_id: str, prompt: str, variant_name: str, out_json: str
) -> None:
    """True uncached end-to-end streaming benchmark on a single clip to measure
    exact wall-clock overhead and peak GPU memory without pre-caching."""
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    specs = {s.seq_id: s for s in load_manifest(cfg["manifest_path"])}
    spec = specs[seq_id]
    pil_images, _, _, _ = load_sequence_data(spec)
    union_gts = load_target_union_gts(spec, cfg)
    h, w = union_gts[0].shape
    num_frames = len(pil_images)

    model = build_sam3_video_model(
        checkpoint_path=cfg["checkpoint_path"],
        load_from_HF=False,
        apply_temporal_disambiguation=True,
        device="cuda",
    )
    orig_tracker_init_state = model.tracker.init_state

    def _cpu_offload_tracker_init(*args, **kwargs):
        kwargs["offload_state_to_cpu"] = True
        return orig_tracker_init_state(*args, **kwargs)

    model.tracker.init_state = _cpu_offload_tracker_init
    apply_video_variant(model, cfg["variants"][variant_name].get("params", {}))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    preds = [np.zeros((h, w), dtype=bool) for _ in range(num_frames)]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st = model.init_state(
            pil_images, offload_video_to_cpu=True, offload_state_to_cpu=True
        )
        st["input_batch"].img_batch = [
            st["input_batch"].img_batch[i].cpu() for i in range(num_frames)
        ]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        st["text_prompt"] = prompt
        st["input_batch"].find_text_batch[0] = prompt
        for t in range(num_frames):
            st["input_batch"].find_inputs[t].text_ids[...] = model.TEXT_ID_FOR_TEXT
        for f_idx, pout in model.propagate_in_video(st, start_frame_idx=0):
            obm = pout["out_binary_masks"]
            if len(obm) > 0:
                preds[f_idx] = obm.any(axis=0).astype(bool)
        stats = dict(model._reassoc_stats)
        model.reset_state(st)

    wall_sec = round(time.time() - t0, 3)
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    peak_res_gib = round(torch.cuda.max_memory_reserved() / (1024**3), 3)
    metrics = evaluate_predictions(preds, union_gts)
    blob = {
        "seq_id": seq_id,
        "variant": variant_name,
        "prompt": prompt,
        "J": round(metrics["J"], 4),
        "F": round(metrics["F"], 4),
        "J_and_F": round(metrics["J_and_F"], 4),
        "Dice": round(metrics["Dice"], 4),
        "wall_time_sec": wall_sec,
        "e2e_fps": round(num_frames / max(wall_sec, 1e-6), 3),
        "peak_gpu_alloc_gib": peak_gib,
        "peak_gpu_reserved_gib": peak_res_gib,
        "reassoc_stats": stats,
    }
    print(
        f"[Uncached E2E] {seq_id} {variant_name}: J&F={blob['J_and_F']:.4f}, "
        f"wall={wall_sec:.2f}s ({blob['e2e_fps']:.3f} FPS), peak_VRAM={peak_gib:.3f} GiB",
        flush=True,
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(blob, f, indent=2, ensure_ascii=False)


def summarize_benchmark_block(
    per_variant: Dict[str, Dict[str, Dict[str, Any]]],
    seq_ids: List[str],
    ref_baselines: Sequence[str] = ("B0_official", "B1_det_only", "B2_official_heur"),
) -> Dict[str, Any]:
    block: Dict[str, Any] = {"by_variant": {}, "paired_comparisons": {}}

    def _agg(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not items:
            return {}
        # Surgery-level macro average (each independent surgery weighted equally)
        surg_groups: Dict[str, List[Dict[str, Any]]] = {}
        for it in items:
            surg_groups.setdefault(it["surgery_id"], []).append(it)
        surg_jfs = [
            float(np.mean([x["J_and_F"] for x in grp])) for grp in surg_groups.values()
        ]
        surg_js = [float(np.mean([x["J"] for x in grp])) for grp in surg_groups.values()]
        surg_fs = [float(np.mean([x["F"] for x in grp])) for grp in surg_groups.values()]
        surg_ds = [
            float(np.mean([x["Dice"] for x in grp])) for grp in surg_groups.values()
        ]

        abs_rates = [
            x["absence_fp_rate"] for x in items if x["absence_fp_rate"] is not None
        ]
        abs_px = [
            x["absence_mean_fp_pixels"]
            for x in items
            if x["absence_mean_fp_pixels"] is not None
        ]
        vis_jfs = [x["visible_JF"] for x in items if x["visible_JF"] is not None]
        trks = [
            x["num_unique_tracks"] for x in items if x["num_unique_tracks"] is not None
        ]
        zratios = [
            x["zombie_track_frame_ratio"]
            for x in items
            if x["zombie_track_frame_ratio"] is not None
        ]
        precs = [
            x["mean_track_gt_precision"]
            for x in items
            if x["mean_track_gt_precision"] is not None
        ]
        drifts = [
            x["temporal_drift"]["drift_delta"]
            for x in items
            if x["temporal_drift"]["drift_delta"] is not None
        ]
        fps_vals = [x["track_fps"] for x in items if x["track_fps"] is not None]

        # Sum internal mechanism telemetry
        mech_totals: Dict[str, int] = {}
        for x in items:
            for mk, mv in x.get("reassoc_stats", {}).items():
                mech_totals[mk] = mech_totals.get(mk, 0) + int(mv)

        return {
            "num_sequences": len(items),
            "num_surgeries": len(surg_groups),
            "seq_macro_J": round(float(np.mean([x["J"] for x in items])), 4),
            "seq_macro_F": round(float(np.mean([x["F"] for x in items])), 4),
            "seq_macro_JF": round(float(np.mean([x["J_and_F"] for x in items])), 4),
            "seq_macro_Dice": round(float(np.mean([x["Dice"] for x in items])), 4),
            "surgery_macro_J": round(float(np.mean(surg_js)), 4),
            "surgery_macro_F": round(float(np.mean(surg_fs)), 4),
            "surgery_macro_JF": round(float(np.mean(surg_jfs)), 4),
            "surgery_macro_Dice": round(float(np.mean(surg_ds)), 4),
            "macro_visible_JF": round(float(np.mean(vis_jfs)), 4) if vis_jfs else None,
            "mean_absence_fp_rate": round(float(np.mean(abs_rates)), 4)
            if abs_rates
            else None,
            "mean_absence_fp_pixels": round(float(np.mean(abs_px)), 1)
            if abs_px
            else None,
            "mean_unique_tracks": round(float(np.mean(trks)), 3) if trks else None,
            "mean_zombie_track_frame_ratio": round(float(np.mean(zratios)), 4)
            if zratios
            else None,
            "mean_track_gt_precision": round(float(np.mean(precs)), 4)
            if precs
            else None,
            "mean_temporal_drift_delta": round(float(np.mean(drifts)), 4)
            if drifts
            else None,
            "mean_track_fps": round(float(np.mean(fps_vals)), 2) if fps_vals else None,
            "max_peak_gpu_alloc_gib": round(
                float(max(x["peak_gpu_alloc_gib"] for x in items)), 3
            ),
            "max_track_peak_gpu_gib": round(
                float(max(x["track_peak_gpu_gib"] for x in items)), 3
            ),
            "mechanism_totals": mech_totals,
        }

    for vname, smap in per_variant.items():
        sub_items = [smap[sid] for sid in seq_ids if sid in smap]
        if not sub_items:
            continue
        block["by_variant"][vname] = {
            "overall": _agg(sub_items),
            "CholecSeg8k": _agg([x for x in sub_items if x["dataset"] == "CholecSeg8k"]),
            "SAR-RARP50": _agg([x for x in sub_items if x["dataset"] == "SAR-RARP50"]),
        }

    for ref in ref_baselines:
        if ref not in per_variant:
            continue
        ref_map = per_variant[ref]
        valid_sids = [s for s in seq_ids if s in ref_map]
        block["paired_comparisons"][f"vs_{ref}"] = {}
        for vname, vm in per_variant.items():
            if vname == ref:
                continue
            common = [s for s in valid_sids if s in vm]
            if not common:
                continue
            diffs_jf = [vm[s]["J_and_F"] - ref_map[s]["J_and_F"] for s in common]
            diffs_j = [vm[s]["J"] - ref_map[s]["J"] for s in common]
            diffs_f = [vm[s]["F"] - ref_map[s]["F"] for s in common]
            diffs_abs = [
                vm[s]["absence_fp_rate"] - ref_map[s]["absence_fp_rate"]
                for s in common
                if vm[s]["absence_fp_rate"] is not None
                and ref_map[s]["absence_fp_rate"] is not None
            ]

            surg_diffs_map: Dict[str, List[float]] = {}
            for s in common:
                surg_diffs_map.setdefault(ref_map[s]["surgery_id"], []).append(
                    vm[s]["J_and_F"] - ref_map[s]["surgery_id"]
                    if False
                    else vm[s]["J_and_F"] - ref_map[s]["J_and_F"]
                )
            surg_diffs = [float(np.mean(vals)) for vals in surg_diffs_map.values()]

            m_seq, lo_seq, hi_seq = paired_bootstrap_ci(diffs_jf)
            m_surg, lo_surg, hi_surg = paired_bootstrap_ci(surg_diffs)
            m_abs, lo_abs, hi_abs = (
                paired_bootstrap_ci(diffs_abs) if diffs_abs else (0.0, 0.0, 0.0)
            )
            wins_seq = sum(1 for d in diffs_jf if d > 1e-4)
            losses_seq = sum(1 for d in diffs_jf if d < -1e-4)
            ties_seq = len(diffs_jf) - wins_seq - losses_seq

            wins_surg = sum(1 for d in surg_diffs if d > 1e-4)
            losses_surg = sum(1 for d in surg_diffs if d < -1e-4)
            ties_surg = len(surg_diffs) - wins_surg - losses_surg

            block["paired_comparisons"][f"vs_{ref}"][vname] = {
                "delta_JF_seq_mean": round(m_seq, 4),
                "delta_JF_seq_ci95": [round(lo_seq, 4), round(hi_seq, 4)],
                "delta_J_seq_mean": round(float(np.mean(diffs_j)), 4),
                "delta_F_seq_mean": round(float(np.mean(diffs_f)), 4),
                "seq_wins_losses_ties": [wins_seq, losses_seq, ties_seq],
                "delta_JF_surgery_mean": round(m_surg, 4),
                "delta_JF_surgery_ci95": [round(lo_surg, 4), round(hi_surg, 4)],
                "surgery_wins_losses_ties": [wins_surg, losses_surg, ties_surg],
                "delta_abs_fp_mean": round(m_abs, 4) if diffs_abs else None,
                "delta_abs_fp_ci95": [round(lo_abs, 4), round(hi_abs, 4)]
                if diffs_abs
                else None,
            }
    return block


def dispatch_video_workers(
    cfg_path: str,
    seq_ids: List[str],
    prompt: str,
    variant_names: List[str],
    cache_dir: str,
    tag: str,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    os.makedirs(cache_dir, exist_ok=True)
    results: Dict[str, Dict[str, Dict[str, Any]]] = {v: {} for v in variant_names}
    variants_csv = ",".join(variant_names)

    for idx, sid in enumerate(seq_ids, 1):
        out_file = os.path.join(cache_dir, f"{tag}__{sid}.json")
        need_run = True
        if os.path.exists(out_file):
            try:
                with open(out_file, "r", encoding="utf-8") as f:
                    cached_blob = json.load(f)
                if all(v in cached_blob for v in variant_names):
                    need_run = False
            except Exception:
                need_run = True

        if need_run:
            print(
                f"\n>>> [{tag} {idx:02d}/{len(seq_ids)}] Subprocess worker for {sid} (prompt={prompt!r})...",
                flush=True,
            )
            cmd = [
                sys.executable,
                "-u",
                os.path.abspath(__file__),
                "--config",
                cfg_path,
                "--worker",
                sid,
                prompt,
                variants_csv,
                out_file,
            ]
            subprocess.check_call(cmd, cwd=REPO_ROOT)

        with open(out_file, "r", encoding="utf-8") as f:
            per_v = json.load(f)
        for v in variant_names:
            results[v][sid] = per_v[v]
    return results


def print_summary_table(title: str, summary_block: Dict[str, Any]) -> None:
    print(f"\n================ {title} ================", flush=True)
    for vname, grp in summary_block["by_variant"].items():
        ov = grp["overall"]
        ch = grp.get("CholecSeg8k", {})
        sr = grp.get("SAR-RARP50", {})
        ch_jf = f"{ch['seq_macro_JF']:.4f}" if ch else "N/A"
        sr_jf = f"{sr['seq_macro_JF']:.4f}" if sr else "N/A"
        print(
            f"{vname:24s} | SeqJF={ov['seq_macro_JF']:.4f} | SurgJF={ov['surgery_macro_JF']:.4f} "
            f"(Cholec={ch_jf}, SAR={sr_jf}) | AbsFP={ov['mean_absence_fp_rate']} "
            f"| Trks={ov['mean_unique_tracks']} | ZombR={ov['mean_zombie_track_frame_ratio']} "
            f"| Prec={ov['mean_track_gt_precision']} | FPS={ov['mean_track_fps']}",
            flush=True,
        )
    vs_b0 = summary_block.get("paired_comparisons", {}).get("vs_B0_official", {})
    if vs_b0:
        print(f"--- Paired vs B0_official ({title}) ---", flush=True)
        for vname, st in vs_b0.items():
            print(
                f"{vname:24s} | dSeqJF={st['delta_JF_seq_mean']:+.4f} {st['delta_JF_seq_ci95']} "
                f"W/L/T={st['seq_wins_losses_ties']} | dSurgJF={st['delta_JF_surgery_mean']:+.4f} "
                f"{st['delta_JF_surgery_ci95']} W/L/T={st['surgery_wins_losses_ties']} "
                f"| dAbsFP={st['delta_abs_fp_mean']}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="experiments/screening/configs/p3_reassociation_surgical_recond.yaml",
    )
    parser.add_argument(
        "--out",
        default="experiments/screening/results/p3_reassociation_surgical_recond.json",
    )
    parser.add_argument(
        "--tmp-dir",
        default="",
        help="Optional scratch directory for per-video worker JSONs (outside git)",
    )
    parser.add_argument(
        "--only-videos",
        default="",
        help="Optional comma-separated seq_ids for smoke test",
    )
    parser.add_argument(
        "--skip-secondary-prompt",
        action="store_true",
        help="Skip secondary prompt evaluation (for quick smoke testing)",
    )
    parser.add_argument(
        "--skip-uncached-check",
        action="store_true",
        help="Skip uncached streaming overhead check",
    )
    parser.add_argument(
        "--worker",
        nargs=4,
        metavar=("SEQ_ID", "PROMPT", "VARIANTS_CSV", "OUT_JSON"),
        help="Internal per-video worker entry point",
    )
    parser.add_argument(
        "--uncached-worker",
        nargs=4,
        metavar=("SEQ_ID", "PROMPT", "VARIANT", "OUT_JSON"),
        help="Internal uncached streaming worker entry point",
    )
    args = parser.parse_args()

    if args.worker:
        sid, pr, vcsv, ojson = args.worker
        run_single_video_worker(args.config, sid, pr, vcsv, ojson)
        return

    if args.uncached_worker:
        sid, pr, vname, ojson = args.uncached_worker
        run_uncached_streaming_worker(args.config, sid, pr, vname, ojson)
        return

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.tmp_dir.strip():
        tmp_dir = os.path.abspath(args.tmp_dir.strip())
    else:
        import tempfile

        tmp_dir = os.path.join(tempfile.gettempdir(), "sam3_p3_eadr_workers")
    os.makedirs(tmp_dir, exist_ok=True)

    all_variants = list(cfg["variants"].keys())
    if args.only_videos.strip():
        target_videos = [x.strip() for x in args.only_videos.split(",") if x.strip()]
    else:
        target_videos = list(cfg["full_screening_videos"])

    t_start = time.time()
    primary_results = dispatch_video_workers(
        cfg_path=args.config,
        seq_ids=target_videos,
        prompt=cfg["primary_prompt"],
        variant_names=all_variants,
        cache_dir=tmp_dir,
        tag="primary_tool",
    )

    hist_sids = [s for s in cfg["historical_p3_subset"] if s in target_videos]
    hist_summary = (
        summarize_benchmark_block(primary_results, hist_sids) if hist_sids else {}
    )
    full_summary = summarize_benchmark_block(primary_results, target_videos)

    if hist_summary:
        print_summary_table("HISTORICAL 5-SURGERY P3 SUBSET (prompt='tool')", hist_summary)
    print_summary_table(
        f"FULL SCREENING BENCHMARK ({len(target_videos)} VIDEOS, prompt='tool')",
        full_summary,
    )

    secondary_blob: Optional[Dict[str, Any]] = None
    if not args.skip_secondary_prompt and not args.only_videos.strip():
        sec_videos = list(cfg["secondary_prompt_videos"])
        sec_variants = [
            "B0_official",
            "B1_det_only",
            "B2_official_heur",
            "A2_sync_mismatch_recond",
            "A3_evidence_lifecycle",
            "A5_eadr_full",
        ]
        sec_results = dispatch_video_workers(
            cfg_path=args.config,
            seq_ids=sec_videos,
            prompt=cfg["secondary_prompt"],
            variant_names=sec_variants,
            cache_dir=tmp_dir,
            tag="secondary_surg_inst",
        )
        sec_summary = summarize_benchmark_block(sec_results, sec_videos)
        print_summary_table(
            f"PROMPT ROBUSTNESS ({len(sec_videos)} VIDEOS, prompt={cfg['secondary_prompt']!r})",
            sec_summary,
        )
        secondary_blob = {
            "prompt": cfg["secondary_prompt"],
            "sequences": sec_videos,
            "summary": sec_summary,
            "per_variant": sec_results,
        }

    uncached_blob: Dict[str, Any] = {}
    if not args.skip_uncached_check and not args.only_videos.strip():
        check_sid = "cholec_v55_00508"
        for check_v in ["B0_official", "A5_eadr_full"]:
            uc_file = os.path.join(tmp_dir, f"uncached__{check_sid}__{check_v}.json")
            if not os.path.exists(uc_file):
                cmd = [
                    sys.executable,
                    "-u",
                    os.path.abspath(__file__),
                    "--config",
                    args.config,
                    "--uncached-worker",
                    check_sid,
                    cfg["primary_prompt"],
                    check_v,
                    uc_file,
                ]
                subprocess.check_call(cmd, cwd=REPO_ROOT)
            with open(uc_file, "r", encoding="utf-8") as f:
                uncached_blob[check_v] = json.load(f)

    final_output = {
        "meta": {
            "experiment_name": cfg["experiment_name"],
            "description": cfg["description"].strip(),
            "git": get_git_info(),
            "env": get_env_info(),
            "checkpoint_path": cfg["checkpoint_path"],
            "checkpoint_sha256": cfg["checkpoint_sha256"],
            "config_path": args.config,
            "total_wall_sec": round(time.time() - t_start, 2),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "historical_5_surgeries_tool": {
            "prompt": cfg["primary_prompt"],
            "sequences": hist_sids,
            "summary": hist_summary,
        },
        "full_screening_13_videos_tool": {
            "prompt": cfg["primary_prompt"],
            "sequences": target_videos,
            "summary": full_summary,
            "per_variant": primary_results,
        },
        "secondary_prompt_surgical_instrument": secondary_blob,
        "uncached_e2e_overhead_check": uncached_blob,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved complete Round 3 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
