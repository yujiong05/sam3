"""Round 4 Benchmark: Counterfactual Null-Background Presence Calibration (CPPC)
for SAM 3.0 Surgical Text-Guided Detection & End-to-End Video Segmentation.

Strictly follows AGENTS.md & EXPERIMENT_STATUS.md:
- FP32 weights + torch.autocast("cuda", dtype=torch.bfloat16)
- Per-video isolated subprocess + single-pass backbone extraction shared across prompts
  + detector CPU offload before E2E tracker replay (zero 6 GiB WDDM swap on RTX 4050)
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
    evaluate_predictions,
    load_cholec_union_masks,
    load_manifest,
    load_sequence_data,
)
from sam3.model.data_misc import FindStage
from sam3.model.geometry_encoders import Prompt
from sam3.model.model_misc import inverse_sigmoid
from sam3.model.sam3_image import compute_presence_prior_shift
from sam3.model_builder import build_sam3_video_model
from sam3.perflib.nms import nms_masks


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


def get_unique_video_specs(manifest_path: str) -> List[SequenceSpec]:
    specs = load_manifest(manifest_path)
    unique: List[SequenceSpec] = []
    seen_sar = False
    for s in specs:
        if s.dataset == "SAR-RARP50":
            if seen_sar:
                continue
            seen_sar = True
        unique.append(s)
    return unique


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


def load_gts_for_video(spec: SequenceSpec, cfg: Dict[str, Any]) -> Dict[str, List[np.ndarray]]:
    if spec.dataset == "CholecSeg8k":
        union_gt = load_cholec_union_masks(spec.source_path, cfg["cholec_target_classes"])
        grasper_gt = load_cholec_union_masks(spec.source_path, [cfg["cholec_grasper_class"]])
        empty_gt = [np.zeros_like(m, dtype=bool) for m in union_gt]
        return {"union": union_gt, "grasper": grasper_gt, "empty": empty_gt}
    elif spec.dataset == "SAR-RARP50":
        union_gt = load_sar_union_masks(spec.source_path)
        empty_gt = [np.zeros_like(m, dtype=bool) for m in union_gt]
        return {"union": union_gt, "grasper": union_gt, "empty": empty_gt}
    else:
        raise ValueError(f"Unsupported dataset: {spec.dataset}")


def compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Mann-Whitney U exact AUROC
    diff = pos[:, None] - neg[None, :]
    auc = float((diff > 0).sum() + 0.5 * (diff == 0).sum()) / float(len(pos) * len(neg))
    return auc


def paired_bootstrap_ci(
    diffs: Sequence[float], n_boot: int = 10000, seed: int = 42
) -> Tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(arr.mean())
    if len(arr) == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(arr), size=(n_boot, len(arr)))
    samples = arr[idx].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return mean_val, float(lo), float(hi)


def compute_variant_shifts_per_frame(
    variant_cfg: Dict[str, Any],
    num_frames: int,
    z_gray: float,
    z_lowpass_by_frame: Dict[int, float],
) -> Tuple[List[float], str]:
    """Return per-frame presence logit shift (length num_frames) and mode."""
    mode = variant_cfg["mode"]
    if mode == "off":
        return [0.0] * num_frames, "off"
    if mode == "no_presence":
        return [0.0] * num_frames, "no_presence"
    if mode == "fixed_bias":
        b = float(variant_cfg.get("fixed_bias", 0.0))
        return [b] * num_frames, "fixed_bias"
    if mode == "cppc_gray":
        shift = float(
            compute_presence_prior_shift(
                torch.tensor(z_gray),
                tau_ref=variant_cfg["tau_ref"],
                max_shift=variant_cfg["max_shift"],
            )
        )
        return [shift] * num_frames, "cppc"
    if mode == "cppc_lowpass":
        z0 = z_lowpass_by_frame[0]
        shift = float(
            compute_presence_prior_shift(
                torch.tensor(z0),
                tau_ref=variant_cfg["tau_ref"],
                max_shift=variant_cfg["max_shift"],
            )
        )
        return [shift] * num_frames, "cppc"
    if mode == "cppc_lowpass_ema":
        refresh_every = int(variant_cfg.get("refresh_every", 32))
        alpha = float(variant_cfg.get("ema_alpha", 0.3))
        z_ema = float(z_lowpass_by_frame[0])
        shifts: List[float] = []
        for f in range(num_frames):
            if f > 0 and refresh_every > 0 and (f % refresh_every == 0) and (f in z_lowpass_by_frame):
                z_ema = (1.0 - alpha) * z_ema + alpha * float(z_lowpass_by_frame[f])
            s = float(
                compute_presence_prior_shift(
                    torch.tensor(z_ema),
                    tau_ref=variant_cfg["tau_ref"],
                    max_shift=variant_cfg["max_shift"],
                )
            )
            shifts.append(s)
        return shifts, "cppc"
    raise ValueError(f"Unknown mode: {mode}")


def reconstruct_calibrated_det_out(
    frame_cand: Dict[str, Any],
    shift: float,
    mode: str,
    score_thresh: float,
    nms_iou_thresh: float,
    device: str,
) -> Dict[str, torch.Tensor]:
    """Exact bit-consistent reconstruction of post-NMS det_out from raw cached candidates."""
    raw_dot = frame_cand["raw_dot_logits"]  # CPU float32 (K,)
    if raw_dot.numel() == 0:
        return {
            "bbox": torch.zeros((0, 4), device=device, dtype=torch.float32),
            "mask": torch.zeros((0, 288, 288), device=device, dtype=torch.float32),
            "scores": torch.zeros((0,), device=device, dtype=torch.float32),
            "cal_pres_logit": 10.0 if mode == "no_presence" else float(np.clip(frame_cand["raw_pres_logit"] + shift, -10.0, 10.0)),
            "max_joint_prob": 0.0,
        }

    raw_pres = float(frame_cand["raw_pres_logit"])
    if mode == "no_presence":
        cal_pres = 10.0
    elif mode == "off":
        cal_pres = raw_pres
    else:
        cal_pres = float(np.clip(raw_pres + shift, -10.0, 10.0))

    pres_prob = float(torch.sigmoid(torch.tensor(cal_pres, dtype=torch.float32)))
    joint_probs = raw_dot.sigmoid() * pres_prob
    # Match Sam3Image._update_scores_and_boxes inverse_sigmoid + clamp(-10, 10) + sigmoid
    joint_logits = inverse_sigmoid(joint_probs).clamp(min=-10.0, max=10.0)
    pred_probs = joint_logits.sigmoid()
    max_joint_prob = float(pred_probs.max().item()) if pred_probs.numel() > 0 else 0.0

    # Fast exit if no candidate exceeds detection threshold
    if max_joint_prob <= score_thresh:
        h_m, w_m = frame_cand["pred_masks"].shape[-2:]
        return {
            "bbox": torch.zeros((0, 4), device=device, dtype=torch.float32),
            "mask": torch.zeros((0, h_m, w_m), device=device, dtype=torch.float32),
            "scores": torch.zeros((0,), device=device, dtype=torch.float32),
            "cal_pres_logit": cal_pres,
            "max_joint_prob": max_joint_prob,
        }

    pred_probs_gpu = pred_probs.to(device=device, dtype=torch.float32)
    pred_masks_gpu = frame_cand["pred_masks"].to(device=device, dtype=torch.float32)
    pred_boxes_gpu = frame_cand["pred_boxes_xyxy"].to(device=device, dtype=torch.float32)

    if nms_iou_thresh > 0.0:
        keep_nms = nms_masks(
            pred_probs=pred_probs_gpu,
            pred_masks=pred_masks_gpu,
            prob_threshold=score_thresh,
            iou_threshold=nms_iou_thresh,
        )
        joint_logits_gpu = joint_logits.to(device=device) - 1e4 * (~keep_nms).float()
        pred_probs_gpu = joint_logits_gpu.sigmoid()

    pos_idx = torch.where(pred_probs_gpu > score_thresh)[0]
    return {
        "bbox": pred_boxes_gpu[pos_idx],
        "mask": pred_masks_gpu[pos_idx],
        "scores": pred_probs_gpu[pos_idx],
        "cal_pres_logit": cal_pres,
        "max_joint_prob": max_joint_prob,
    }


def eval_detector_only_for_prompt_variant(
    cands_per_frame: List[Dict[str, Any]],
    shifts: List[float],
    mode: str,
    gt_masks: List[np.ndarray],
    score_thresh: float,
    nms_iou_thresh: float,
    device: str,
) -> Dict[str, Any]:
    num_frames = len(cands_per_frame)
    orig_h, orig_w = gt_masks[0].shape
    pred_union_masks: List[np.ndarray] = []
    det_hit_frames = 0
    total_dets = 0
    cal_pres_list: List[float] = []
    raw_pres_list: List[float] = []
    max_joint_list: List[float] = []
    gt_pos_labels: List[int] = []

    for f in range(num_frames):
        det_out = reconstruct_calibrated_det_out(
            cands_per_frame[f], shifts[f], mode, score_thresh, nms_iou_thresh, device
        )
        cal_pres_list.append(det_out["cal_pres_logit"])
        raw_pres_list.append(float(cands_per_frame[f]["raw_pres_logit"]))
        max_joint_list.append(det_out["max_joint_prob"])
        gt_pos_labels.append(1 if gt_masks[f].any() else 0)

        n_det = int(det_out["scores"].numel())
        total_dets += n_det
        if n_det > 0:
            det_hit_frames += 1
            m_up = (
                F.interpolate(
                    det_out["mask"].unsqueeze(0),
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False,
                )[0]
                > 0.0
            )
            union_m = m_up.any(dim=0).cpu().numpy()
        else:
            union_m = np.zeros((orig_h, orig_w), dtype=bool)
        pred_union_masks.append(union_m)

    metrics = evaluate_predictions(pred_union_masks, gt_masks)
    n_pos_gt = sum(gt_pos_labels)
    n_pos_hit = sum(
        1 for f in range(num_frames) if gt_pos_labels[f] == 1 and pred_union_masks[f].any()
    )
    pos_frame_recall = (float(n_pos_hit) / float(n_pos_gt)) if n_pos_gt > 0 else float("nan")
    any_fp_frame_rate = float(det_hit_frames) / float(num_frames)

    return {
        "J": float(metrics["J"]),
        "F": float(metrics["F"]),
        "J&F": float(metrics["J_and_F"]),
        "Dice": float(metrics["Dice"]),
        "visible_J&F": float(metrics["visible_JF"]) if not np.isnan(metrics["visible_JF"]) else None,
        "absence_fp_rate": float(metrics["absence_fp_rate"]) if metrics["absence_fp_rate"] is not None else None,
        "num_absent_frames": int(metrics["n_absence"]),
        "num_visible_frames": int(metrics["n_visible"]),
        "det_hit_frames": int(det_hit_frames),
        "det_hit_rate": float(any_fp_frame_rate),
        "pos_frame_recall": None if np.isnan(pos_frame_recall) else float(pos_frame_recall),
        "mean_dets_per_frame": float(total_dets) / float(num_frames),
        "mean_shift": float(np.mean(shifts)),
        "mean_raw_pres": float(np.mean(raw_pres_list)),
        "mean_cal_pres": float(np.mean(cal_pres_list)),
        "pres_auroc": compute_auroc(cal_pres_list, gt_pos_labels),
        "joint_auroc": compute_auroc(max_joint_list, gt_pos_labels),
    }


def run_e2e_tracker_replay(
    model,
    pil_images: List[Image.Image],
    img_tensors_cpu: List[torch.Tensor],
    cands_per_frame: List[Dict[str, Any]],
    tracker_fpn_cache: List[List[torch.Tensor]],
    shared_pos_enc: List[torch.Tensor],
    shifts: List[float],
    mode: str,
    prompt_text: str,
    gt_masks: List[np.ndarray],
    device: str,
) -> Dict[str, Any]:
    """Run exact Sam3VideoModel tracking propagation using cached FPN + calibrated det_out."""
    num_frames = len(pil_images)
    orig_h, orig_w = gt_masks[0].shape

    # Build a clean inference_state matching Sam3VideoInference.init_state()
    state = model.init_state(resource_path=pil_images, offload_video_to_cpu=True)
    # Replace stacked img_batch with CPU list to prevent VRAM spike
    state["input_batch"].img_batch = img_tensors_cpu
    state["text_prompt"] = prompt_text

    score_thresh = float(model.score_threshold_detection)
    nms_iou_thresh = float(model.det_nms_thresh)
    sam_mask_decoder = model.tracker.sam_mask_decoder

    # Pre-construct calibrated det_out per frame on demand inside patched run_backbone_and_detection
    orig_run_bd = model.run_backbone_and_detection

    def patched_run_bd(
        frame_idx: int,
        num_frames: int,
        input_batch: Any,
        geometric_prompt: Any,
        feature_cache: Dict,
        reverse: bool,
        allow_new_detections: bool,
    ):
        det_out = reconstruct_calibrated_det_out(
            cands_per_frame[frame_idx],
            shifts[frame_idx],
            mode,
            score_thresh,
            nms_iou_thresh,
            device,
        )
        if not allow_new_detections:
            det_out = {
                "bbox": det_out["bbox"][:0],
                "mask": det_out["mask"][:0],
                "scores": det_out["scores"][:0],
            }
        else:
            det_out = {
                "bbox": det_out["bbox"],
                "mask": det_out["mask"],
                "scores": det_out["scores"],
            }

        fpn_cpu = tracker_fpn_cache[frame_idx]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fpn0 = sam_mask_decoder.conv_s0(fpn_cpu[0].to(device=device, non_blocking=True))
            fpn1 = sam_mask_decoder.conv_s1(fpn_cpu[1].to(device=device, non_blocking=True))
            fpn2 = fpn_cpu[2].to(device=device, non_blocking=True)
        tracker_backbone_out = {
            "vision_features": fpn2,
            "vision_pos_enc": shared_pos_enc,
            "backbone_fpn": [fpn0, fpn1, fpn2],
        }
        feature_cache[frame_idx] = (
            input_batch.img_batch[frame_idx],
            {"tracker_backbone_out": tracker_backbone_out},
        )
        feature_cache.pop(frame_idx - 1 if not reverse else frame_idx + 1, None)
        return det_out

    model.run_backbone_and_detection = patched_run_bd
    pred_masks: Dict[int, np.ndarray] = {}
    unique_obj_ids = set()
    nonempty_pred_frames = 0
    t0 = time.perf_counter()
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for fidx, out in model.propagate_in_video(state, start_frame_idx=0):
                bm = out["out_binary_masks"]  # (N, H, W) bool numpy
                oids = out["out_obj_ids"]
                for oid in oids.tolist():
                    unique_obj_ids.add(int(oid))
                if bm.shape[0] > 0:
                    union_m = bm.any(axis=0)
                    if union_m.any():
                        nonempty_pred_frames += 1
                else:
                    union_m = np.zeros((orig_h, orig_w), dtype=bool)
                pred_masks[fidx] = union_m
    finally:
        model.run_backbone_and_detection = orig_run_bd
        del state
        gc.collect()
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    pred_list = [pred_masks.get(f, np.zeros((orig_h, orig_w), dtype=bool)) for f in range(num_frames)]
    metrics = evaluate_predictions(pred_list, gt_masks)
    return {
        "J": float(metrics["J"]),
        "F": float(metrics["F"]),
        "J&F": float(metrics["J_and_F"]),
        "Dice": float(metrics["Dice"]),
        "visible_J&F": float(metrics["visible_JF"]) if not np.isnan(metrics["visible_JF"]) else None,
        "absence_fp_rate": float(metrics["absence_fp_rate"]) if metrics["absence_fp_rate"] is not None else None,
        "num_absent_frames": int(metrics["n_absence"]),
        "num_visible_frames": int(metrics["n_visible"]),
        "num_tracks": len(unique_obj_ids),
        "nonempty_pred_frames": int(nonempty_pred_frames),
        "nonempty_pred_rate": float(nonempty_pred_frames) / float(num_frames),
        "mean_shift": float(np.mean(shifts)),
        "track_fps": float(num_frames) / max(elapsed, 1e-6),
        "track_sec": float(elapsed),
    }


def run_single_video(spec: SequenceSpec, cfg: Dict[str, Any], out_path: str) -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.perf_counter()
    print(f"\n[P4] Processing {spec.seq_id} ({spec.dataset}, {spec.surgery_id})...")

    pil_images, _, _, _ = load_sequence_data(spec)
    gts = load_gts_for_video(spec, cfg)
    num_frames = len(pil_images)

    all_prompts: List[str] = (
        list(cfg["prompts"]["positive_union"])
        + list(cfg["prompts"]["fine_grained_grasper"])
        + list(cfg["prompts"]["negative_concepts"])
    )
    e2e_prompts = set(cfg["e2e_prompts"])
    loc_pre_filter = float(cfg.get("candidate_loc_pre_filter", 0.45))

    torch.cuda.reset_peak_memory_stats()
    model = build_sam3_video_model(
        checkpoint_path=cfg["checkpoint"],
        apply_temporal_disambiguation=True,
        device=device,
    )
    model.eval()
    model.tracker.offload_state_to_cpu = True

    # Build normalized CPU image tensor list matching Sam3VideoInference exactly
    img_size = model.image_size
    mean = torch.tensor(model.image_mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(model.image_std, dtype=torch.float32).view(3, 1, 1)
    img_tensors_cpu: List[torch.Tensor] = []
    for im in pil_images:
        arr = np.asarray(im.resize((img_size, img_size), Image.BILINEAR), dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1)
        t = (t - mean) / std
        img_tensors_cpu.append(t)

    # Hook dot_prod_scoring to capture pre-presence localization logits
    det = model.detector
    captured: Dict[str, torch.Tensor] = {}
    orig_dot = det.dot_prod_scoring.forward

    def hooked_dot(hs, prompt, prompt_mask):
        res = orig_dot(hs, prompt, prompt_mask)
        captured["raw_dot_logits"] = res[-1].detach().float().cpu()  # (bs, nq, 1)
        return res

    det.dot_prod_scoring.forward = hooked_dot

    find_stage = FindStage(
        img_ids=torch.tensor([0], device=device, dtype=torch.long),
        text_ids=torch.tensor([0], device=device, dtype=torch.long),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )
    empty_gp = Prompt(
        box_embeddings=torch.zeros(0, 1, 4, device=device),
        box_mask=torch.zeros(1, 0, device=device, dtype=torch.bool),
    )

    # Refresh keyframes for EMA probe (f=0, 32, 64, 96...)
    ema_refresh = 32
    probe_frames = {0}
    for f in range(ema_refresh, num_frames, ema_refresh):
        probe_frames.add(f)

    # Stage 1: Single-pass backbone + multi-prompt detector extraction + null probes
    t_det0 = time.perf_counter()
    cands_by_prompt: Dict[str, List[Dict[str, Any]]] = {p: [] for p in all_prompts}
    z_gray_by_prompt: Dict[str, float] = {}
    z_lowpass_by_prompt: Dict[str, Dict[int, float]] = {p: {} for p in all_prompts}
    tracker_fpn_cache: List[List[torch.Tensor]] = []
    shared_pos_enc: Optional[List[torch.Tensor]] = None

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        text_outs = {p: det.backbone.forward_text([p], device=device) for p in all_prompts}

        # 1a) Neutral gray null probe (once per prompt)
        for p in all_prompts:
            zg = det.probe_presence_logit_on_null_image(
                ref_image=img_tensors_cpu[0],
                text_outputs=text_outs[p],
                null_type="gray",
            )
            z_gray_by_prompt[p] = float(zg[0].item())

        # 1b) Per-frame single ViT forward -> all 7 prompts grounding + FPN cache + lowpass probes on keyframes
        for f in range(num_frames):
            img_gpu = img_tensors_cpu[f].unsqueeze(0).to(device=device, dtype=torch.float32)
            vis_out = det.backbone.forward_image(img_gpu)

            # Save SAM2 FPN features on CPU in bf16 (shared pos_enc once)
            s2 = vis_out["sam2_backbone_out"]
            tracker_fpn_cache.append([x.detach().to(dtype=torch.bfloat16).cpu() for x in s2["backbone_fpn"]])
            if shared_pos_enc is None:
                shared_pos_enc = [x.detach().to(device=device) for x in s2["vision_pos_enc"]]

            for p in all_prompts:
                captured.clear()
                bo = {**vis_out, **text_outs[p]}
                out = det.forward_grounding(
                    backbone_out=bo,
                    find_input=find_stage,
                    find_target=None,
                    geometric_prompt=empty_gp,
                )
                raw_dot = captured["raw_dot_logits"][0, :, 0]  # (nq,) float32 CPU
                raw_pres = float(out["presence_logit_dec"][0, 0].float().cpu().item())
                raw_loc_prob = raw_dot.sigmoid()
                keep_cand = torch.where(raw_loc_prob > loc_pre_filter)[0]
                if keep_cand.numel() > 0:
                    cands_by_prompt[p].append(
                        {
                            "raw_dot_logits": raw_dot[keep_cand].clone(),
                            "raw_pres_logit": raw_pres,
                            "pred_boxes_xyxy": out["pred_boxes_xyxy"][0, keep_cand].detach().float().cpu(),
                            "pred_masks": out["pred_masks"][0, keep_cand].detach().to(dtype=torch.float16).cpu(),
                        }
                    )
                else:
                    cands_by_prompt[p].append(
                        {
                            "raw_dot_logits": torch.zeros((0,), dtype=torch.float32),
                            "raw_pres_logit": raw_pres,
                            "pred_boxes_xyxy": torch.zeros((0, 4), dtype=torch.float32),
                            "pred_masks": torch.zeros((0, 288, 288), dtype=torch.float16),
                        }
                    )

            del vis_out, img_gpu

            # Causal lowpass null probe on keyframes (f=0, 32, 64, 96)
            if f in probe_frames:
                for p in all_prompts:
                    zl = det.probe_presence_logit_on_null_image(
                        ref_image=img_tensors_cpu[f],
                        text_outputs=text_outs[p],
                        null_type="lowpass",
                        downscale_size=16,
                        blur_kernel_size=31,
                        blur_sigma=8.0,
                    )
                    z_lowpass_by_prompt[p][f] = float(zl[0].item())

    det.dot_prod_scoring.forward = orig_dot
    det_extract_sec = time.perf_counter() - t_det0
    det_peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    print(f"  [Stage 1] Backbone+7prompts+probes done in {det_extract_sec:.1f}s | peak VRAM={det_peak_vram_gib:.3f} GiB")

    # Offload detector to CPU so tracker replay has plenty of VRAM headroom on 6 GiB GPU!
    model.detector.cpu()
    del text_outs
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Stage 2: Track A (Detector-Only) across ALL variants x ALL prompts
    score_thresh = float(cfg["score_threshold_detection"])
    nms_iou_thresh = float(cfg["det_nms_thresh"])
    detector_results: Dict[str, Dict[str, Any]] = {}

    for p in all_prompts:
        detector_results[p] = {}
        # Pick primary GT for prompt
        if p in cfg["prompts"]["negative_concepts"]:
            gt_key = "empty"
        elif p in cfg["prompts"]["fine_grained_grasper"]:
            gt_key = "grasper"
        else:
            gt_key = "union"
        gt_primary = gts[gt_key]

        for vname, vcfg in cfg["variants"].items():
            shifts, mode = compute_variant_shifts_per_frame(
                vcfg, num_frames, z_gray_by_prompt[p], z_lowpass_by_prompt[p]
            )
            res = eval_detector_only_for_prompt_variant(
                cands_by_prompt[p],
                shifts,
                mode,
                gt_primary,
                score_thresh,
                nms_iou_thresh,
                device,
            )
            # For forceps on CholecSeg8k, also record grasper-only GT metrics
            if p == "forceps" and spec.dataset == "CholecSeg8k":
                res_g = eval_detector_only_for_prompt_variant(
                    cands_by_prompt[p],
                    shifts,
                    mode,
                    gts["grasper"],
                    score_thresh,
                    nms_iou_thresh,
                    device,
                )
                res["grasper_J&F"] = res_g["J&F"]
                res["grasper_visible_J&F"] = res_g["visible_J&F"]
            detector_results[p][vname] = res

    # Print quick Track A summary for surgical instrument & tool & scissors
    for p_chk in ["surgical instrument", "surgical tool", "tool", "surgical grasper", "scissors"]:
        b0 = detector_results[p_chk]["B0_official"]
        a2 = detector_results[p_chk]["A2_cppc_lowpass"]
        b1 = detector_results[p_chk]["B1_no_presence"]
        print(
            f"  [TrackA] {p_chk:20s} | B0 J&F={b0['J&F']:.4f} hit={b0['det_hit_frames']:2d} | "
            f"A2 J&F={a2['J&F']:.4f} hit={a2['det_hit_frames']:2d} (shift={a2['mean_shift']:+.2f}) | "
            f"B1 hit={b1['det_hit_frames']:2d}"
        )

    # Stage 3: Track B (Full End-to-End Video Detection + Tracking) on e2e_prompts x e2e variants
    e2e_results: Dict[str, Dict[str, Any]] = {}
    for p in cfg["e2e_prompts"]:
        e2e_results[p] = {}
        if p in cfg["prompts"]["negative_concepts"]:
            gt_key = "empty"
        elif p in cfg["prompts"]["fine_grained_grasper"]:
            gt_key = "grasper"
        else:
            gt_key = "union"
        gt_primary = gts[gt_key]
        orig_h, orig_w = gt_primary[0].shape
        memo_e2e: Dict[Any, Dict[str, Any]] = {}

        for vname, vcfg in cfg["variants"].items():
            if not vcfg.get("in_e2e", False):
                continue
            shifts, mode = compute_variant_shifts_per_frame(
                vcfg, num_frames, z_gray_by_prompt[p], z_lowpass_by_prompt[p]
            )
            # Exact fast-path 1: zero detections across entire video -> mathematically 0 tracks
            if detector_results[p][vname]["det_hit_frames"] == 0:
                empty_preds = [np.zeros((orig_h, orig_w), dtype=bool) for _ in range(num_frames)]
                em = evaluate_predictions(empty_preds, gt_primary)
                e2e_results[p][vname] = {
                    "J": float(em["J"]),
                    "F": float(em["F"]),
                    "J&F": float(em["J_and_F"]),
                    "Dice": float(em["Dice"]),
                    "visible_J&F": float(em["visible_JF"]) if not np.isnan(em["visible_JF"]) else None,
                    "absence_fp_rate": float(em["absence_fp_rate"]) if em["absence_fp_rate"] is not None else None,
                    "num_absent_frames": int(em["n_absence"]),
                    "num_visible_frames": int(em["n_visible"]),
                    "num_tracks": 0,
                    "nonempty_pred_frames": 0,
                    "nonempty_pred_rate": 0.0,
                    "mean_shift": float(np.mean(shifts)),
                    "track_fps": 0.0,
                    "track_sec": 0.0,
                }
                continue

            # Exact fast-path 2: identical (effective_mode, per-frame shifts) -> reuse exact result
            eff_mode = "off" if (mode == "cppc" and all(abs(s) < 1e-7 for s in shifts)) else mode
            memo_key = (eff_mode, tuple(round(float(s), 6) for s in shifts))
            if memo_key in memo_e2e:
                e2e_results[p][vname] = dict(memo_e2e[memo_key])
                continue

            e2e_res = run_e2e_tracker_replay(
                model=model,
                pil_images=pil_images,
                img_tensors_cpu=img_tensors_cpu,
                cands_per_frame=cands_by_prompt[p],
                tracker_fpn_cache=tracker_fpn_cache,
                shared_pos_enc=shared_pos_enc,
                shifts=shifts,
                mode=mode,
                prompt_text=p,
                gt_masks=gt_primary,
                device=device,
            )
            memo_e2e[memo_key] = e2e_res
            e2e_results[p][vname] = e2e_res

        b0e = e2e_results[p]["B0_official"]
        a2e = e2e_results[p]["A2_cppc_lowpass"]
        a3e = e2e_results[p]["A3_cppc_lowpass_ema"]
        print(
            f"  [TrackB E2E] {p:20s} | B0 J&F={b0e['J&F']:.4f} (trk={b0e['num_tracks']}) | "
            f"A2 J&F={a2e['J&F']:.4f} (trk={a2e['num_tracks']}) | "
            f"A3 J&F={a3e['J&F']:.4f} (trk={a3e['num_tracks']})"
        )

    track_peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    total_sec = time.perf_counter() - t_start

    record = {
        "seq_id": spec.seq_id,
        "dataset": spec.dataset,
        "surgery_id": spec.surgery_id,
        "num_frames": num_frames,
        "difficulty_tags": spec.difficulty_tags,
        "z_gray_by_prompt": z_gray_by_prompt,
        "z_lowpass_by_prompt": {
            p: {str(k): v for k, v in d.items()} for p, d in z_lowpass_by_prompt.items()
        },
        "detector_results": detector_results,
        "e2e_results": e2e_results,
        "timing": {
            "det_extract_sec": round(det_extract_sec, 2),
            "total_sec": round(total_sec, 2),
            "det_peak_vram_gib": det_peak_vram_gib,
            "track_peak_vram_gib": track_peak_vram_gib,
        },
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(f"  [Saved] {out_path} ({total_sec:.1f}s total, track peak VRAM={track_peak_vram_gib:.3f} GiB)")
    return record


def run_live_streaming_single(
    cfg: Dict[str, Any], cache_dir: str, seq_id: str, prompt: str, vname: str, out_file: str
) -> Dict[str, Any]:
    """Run one isolated uncached streaming Sam3VideoModel evaluation (prevents WDDM swap)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    specs_map = {s.seq_id: s for s in get_unique_video_specs(cfg["manifest"])}
    spec = specs_map[seq_id]
    pil_images, _, _, _ = load_sequence_data(spec)
    gts = load_gts_for_video(spec, cfg)["union"]
    orig_h, orig_w = gts[0].shape
    num_frames = len(pil_images)

    cache_path = os.path.join(cache_dir, f"{seq_id}.json")
    cached_rec = json.load(open(cache_path, "r", encoding="utf-8")) if os.path.exists(cache_path) else None
    calib_mode = "off" if vname == "B0_official" else "cppc_lowpass"

    model = build_sam3_video_model(
        checkpoint_path=cfg["checkpoint"],
        apply_temporal_disambiguation=True,
        device=device,
    )
    model.eval()
    orig_tracker_init_state = model.tracker.init_state

    def _cpu_offload_tracker_init(*args, _orig=orig_tracker_init_state, **kwargs):
        kwargs["offload_state_to_cpu"] = True
        return _orig(*args, **kwargs)

    model.tracker.init_state = _cpu_offload_tracker_init
    model.presence_calib_mode = calib_mode
    model.presence_calib_tau_ref = -2.8
    model.presence_calib_max_shift = 6.5
    model.record_presence_calib_stats = True

    state = model.init_state(
        resource_path=pil_images,
        offload_video_to_cpu=True,
        offload_state_to_cpu=True,
    )
    if isinstance(state["input_batch"].img_batch, torch.Tensor):
        state["input_batch"].img_batch = [
            state["input_batch"].img_batch[i].cpu() for i in range(num_frames)
        ]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    preds: Dict[int, np.ndarray] = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state["text_prompt"] = prompt
        state["input_batch"].find_text_batch[0] = prompt
        for fidx, out in model.propagate_in_video(state, start_frame_idx=0):
            bm = out["out_binary_masks"]
            preds[fidx] = bm.any(axis=0) if bm.shape[0] > 0 else np.zeros((orig_h, orig_w), dtype=bool)
    elapsed = time.perf_counter() - t0
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    peak_resv = round(torch.cuda.max_memory_reserved() / (1024**3), 3)
    stats = state["feature_cache"].get("presence_calib_stats")

    pred_list = [preds.get(f, np.zeros((orig_h, orig_w), dtype=bool)) for f in range(num_frames)]
    m = evaluate_predictions(pred_list, gts)
    cached_jf = (
        cached_rec["e2e_results"][prompt][vname]["J&F"]
        if cached_rec and prompt in cached_rec["e2e_results"]
        else None
    )
    res = {
        "seq_id": seq_id,
        "prompt": prompt,
        "variant": vname,
        "num_frames": num_frames,
        "J": float(m["J"]),
        "F": float(m["F"]),
        "J&F": float(m["J_and_F"]),
        "Dice": float(m["Dice"]),
        "cached_J&F": cached_jf,
        "abs_diff_vs_cached": abs(float(m["J_and_F"]) - float(cached_jf)) if cached_jf is not None else None,
        "wall_sec": round(elapsed, 2),
        "e2e_fps": round(num_frames / max(elapsed, 1e-6), 4),
        "peak_alloc_gib": peak_alloc,
        "peak_reserved_gib": peak_resv,
        "calib_stats": stats,
    }
    print(
        f"  [LIVE STREAM] {seq_id} ({prompt}) | {vname}: J&F={m['J_and_F']:.4f} "
        f"(cached={cached_jf}) | {elapsed:.1f}s ({num_frames/elapsed:.3f} FPS) | "
        f"VRAM={peak_alloc:.3f} GiB",
        flush=True,
    )
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return res


def run_live_streaming_verification(cfg: Dict[str, Any], cache_dir: str, cfg_path: str, out_json: str) -> Dict[str, Any]:
    """Run each uncached streaming check in an isolated subprocess."""
    results = []
    for item in cfg["live_streaming_verification"]["videos"]:
        seq_id = item["seq_id"]
        prompt = item["prompt"]
        pair_res = {"seq_id": seq_id, "prompt": prompt, "runs": {}}
        for vname in ["B0_official", "A2_cppc_lowpass"]:
            tmp_out = os.path.join(cache_dir, f"_live_{seq_id}_{vname}.json")
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--config",
                cfg_path,
                "--out-json",
                out_json,
                "--live-worker",
                seq_id,
                prompt,
                vname,
                tmp_out,
            ]
            subprocess.run(cmd, check=True)
            pair_res["runs"][vname] = json.load(open(tmp_out, "r", encoding="utf-8"))
        results.append(pair_res)
    return {"videos": results}


def aggregate_results(cfg: Dict[str, Any], cache_dir: str, out_json: str, live_res: Optional[Dict] = None) -> Dict[str, Any]:
    specs = get_unique_video_specs(cfg["manifest"])
    records: List[Dict[str, Any]] = []
    for s in specs:
        p = os.path.join(cache_dir, f"{s.seq_id}.json")
        assert os.path.exists(p), f"Missing cached video result: {p}"
        records.append(json.load(open(p, "r", encoding="utf-8")))

    all_prompts: List[str] = (
        list(cfg["prompts"]["positive_union"])
        + list(cfg["prompts"]["fine_grained_grasper"])
        + list(cfg["prompts"]["negative_concepts"])
    )
    variants = list(cfg["variants"].keys())
    e2e_variants = [v for v in variants if cfg["variants"][v].get("in_e2e", False)]

    def _agg_track(track_key: str, prompt_list: List[str], var_list: List[str]) -> Dict[str, Any]:
        summary: Dict[str, Any] = {}
        for prompt in prompt_list:
            summary[prompt] = {}
            is_neg = prompt in cfg["prompts"]["negative_concepts"]
            is_grasper_only = prompt in cfg["prompts"]["fine_grained_grasper"]
            # For surgical grasper, also track CholecSeg8k-only (12 clips / 8 surgeries) where grasper GT is exact
            for v in var_list:
                seq_jfs = []
                seq_js = []
                seq_fs = []
                seq_dices = []
                cholec_jfs = []
                sar_jfs = []
                vis_jfs = []
                abs_fps = []
                hit_rates = []
                pos_recalls = []
                shifts = []
                aurocs = []
                n_tracks = []
                by_surg: Dict[str, List[float]] = {}
                b0_seq_jfs = []
                b0_by_surg: Dict[str, List[float]] = {}

                for rec in records:
                    m = rec[track_key][prompt][v]
                    m0 = rec[track_key][prompt]["B0_official"]
                    seq_jfs.append(m["J&F"])
                    seq_js.append(m["J"])
                    seq_fs.append(m["F"])
                    seq_dices.append(m["Dice"])
                    b0_seq_jfs.append(m0["J&F"])
                    by_surg.setdefault(rec["surgery_id"], []).append(m["J&F"])
                    b0_by_surg.setdefault(rec["surgery_id"], []).append(m0["J&F"])

                    if rec["dataset"] == "CholecSeg8k":
                        cholec_jfs.append(m["J&F"])
                    else:
                        sar_jfs.append(m["J&F"])
                    if m.get("visible_J&F") is not None:
                        vis_jfs.append(m["visible_J&F"])
                    if m.get("absence_fp_rate") is not None:
                        abs_fps.append(m["absence_fp_rate"])
                    if "det_hit_rate" in m:
                        hit_rates.append(m["det_hit_rate"])
                    elif "nonempty_pred_rate" in m:
                        hit_rates.append(m["nonempty_pred_rate"])
                    if m.get("pos_frame_recall") is not None:
                        pos_recalls.append(m["pos_frame_recall"])
                    if "mean_shift" in m:
                        shifts.append(m["mean_shift"])
                    if m.get("joint_auroc") is not None:
                        aurocs.append(m["joint_auroc"])
                    if "num_tracks" in m:
                        n_tracks.append(m["num_tracks"])

                surg_ids = sorted(by_surg.keys())
                surg_jfs = [float(np.mean(by_surg[sid])) for sid in surg_ids]
                b0_surg_jfs = [float(np.mean(b0_by_surg[sid])) for sid in surg_ids]

                seq_diffs = [a - b for a, b in zip(seq_jfs, b0_seq_jfs)]
                surg_diffs = [a - b for a, b in zip(surg_jfs, b0_surg_jfs)]
                d_seq_m, d_seq_lo, d_seq_hi = paired_bootstrap_ci(seq_diffs)
                d_srg_m, d_srg_lo, d_srg_hi = paired_bootstrap_ci(surg_diffs)

                eps = 1e-4
                w_seq = sum(1 for d in seq_diffs if d > eps)
                l_seq = sum(1 for d in seq_diffs if d < -eps)
                t_seq = len(seq_diffs) - w_seq - l_seq
                w_srg = sum(1 for d in surg_diffs if d > eps)
                l_srg = sum(1 for d in surg_diffs if d < -eps)
                t_srg = len(surg_diffs) - w_srg - l_srg

                # Cholec-only diffs for surgical grasper
                cholec_b0 = [
                    rec[track_key][prompt]["B0_official"]["J&F"]
                    for rec in records
                    if rec["dataset"] == "CholecSeg8k"
                ]
                ch_d_m, ch_d_lo, ch_d_hi = paired_bootstrap_ci(
                    [a - b for a, b in zip(cholec_jfs, cholec_b0)]
                )

                summary[prompt][v] = {
                    "seq_J": float(np.mean(seq_js)),
                    "seq_F": float(np.mean(seq_fs)),
                    "seq_JF": float(np.mean(seq_jfs)),
                    "seq_Dice": float(np.mean(seq_dices)),
                    "surg_JF": float(np.mean(surg_jfs)),
                    "cholec_JF": float(np.mean(cholec_jfs)),
                    "cholec_delta_JF": ch_d_m,
                    "cholec_delta_CI95": [ch_d_lo, ch_d_hi],
                    "sar_JF": float(np.mean(sar_jfs)) if sar_jfs else None,
                    "vis_JF": float(np.mean(vis_jfs)) if vis_jfs else None,
                    "abs_fp_rate": float(np.mean(abs_fps)) if abs_fps else None,
                    "hit_or_fp_frame_rate": float(np.mean(hit_rates)) if hit_rates else None,
                    "pos_frame_recall": float(np.mean(pos_recalls)) if pos_recalls else None,
                    "mean_shift": float(np.mean(shifts)) if shifts else 0.0,
                    "mean_joint_auroc": float(np.mean(aurocs)) if aurocs else None,
                    "mean_num_tracks": float(np.mean(n_tracks)) if n_tracks else None,
                    "delta_seq_JF": d_seq_m,
                    "delta_seq_CI95": [d_seq_lo, d_seq_hi],
                    "delta_surg_JF": d_srg_m,
                    "delta_surg_CI95": [d_srg_lo, d_srg_hi],
                    "wlt_seq": [w_seq, l_seq, t_seq],
                    "wlt_surg": [w_srg, l_srg, t_srg],
                    "is_negative_concept": is_neg,
                    "is_grasper_only": is_grasper_only,
                }
        return summary

    det_summary = _agg_track("detector_results", all_prompts, variants)
    e2e_summary = _agg_track("e2e_results", cfg["e2e_prompts"], e2e_variants)

    final = {
        "experiment_name": cfg["experiment_name"],
        "git": get_git_info(),
        "env": get_env_info(),
        "config": cfg,
        "num_videos": len(records),
        "num_surgeries": len({r["surgery_id"] for r in records}),
        "total_frames": sum(r["num_frames"] for r in records),
        "track_a_detector_summary": det_summary,
        "track_b_e2e_summary": e2e_summary,
        "live_streaming_verification": live_res,
        "per_video": records,
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)
    print(f"\n[AGGREGATED] Saved full results to {out_json}")
    return final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="experiments/screening/configs/p4_detector_presence_calibration.yaml",
    )
    parser.add_argument("--single-video", default=None, help="Run a single seq_id in this process")
    parser.add_argument("--videos", nargs="*", default=None, help="Subset of seq_ids to run")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--live-streaming", action="store_true")
    parser.add_argument("--live-worker", nargs=4, default=None, help="seq_id prompt vname out_file")
    parser.add_argument(
        "--out-json",
        default="experiments/screening/results/p4_detector_presence_calibration.json",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    cache_dir = os.path.join(os.path.dirname(args.out_json), "_p4_cache")
    os.makedirs(cache_dir, exist_ok=True)

    specs = get_unique_video_specs(cfg["manifest"])
    specs_map = {s.seq_id: s for s in specs}

    if args.single_video is not None:
        spec = specs_map[args.single_video]
        out_p = os.path.join(cache_dir, f"{spec.seq_id}.json")
        run_single_video(spec, cfg, out_p)
        return

    if args.live_worker is not None:
        sid, pr, vn, of = args.live_worker
        run_live_streaming_single(cfg, cache_dir, sid, pr, vn, of)
        return

    if args.live_streaming:
        live_res = run_live_streaming_verification(cfg, cache_dir, args.config, args.out_json)
        live_path = os.path.join(cache_dir, "_live_streaming.json")
        with open(live_path, "w", encoding="utf-8") as f:
            json.dump(live_res, f, indent=2)
        if os.path.exists(args.out_json):
            data = json.load(open(args.out_json, "r", encoding="utf-8"))
            data["live_streaming_verification"] = live_res
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        print(f"[LIVE] Saved live streaming verification to {live_path}")
        return

    if not args.aggregate_only:
        target_ids = args.videos if args.videos else [s.seq_id for s in specs]
        for sid in target_ids:
            out_p = os.path.join(cache_dir, f"{sid}.json")
            if args.skip_existing and os.path.exists(out_p):
                print(f"[SKIP] {sid} already exists at {out_p}")
                continue
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--config",
                args.config,
                "--single-video",
                sid,
                "--out-json",
                args.out_json,
            ]
            subprocess.run(cmd, check=True)

    # Aggregate if all 13 videos exist
    all_exist = all(os.path.exists(os.path.join(cache_dir, f"{s.seq_id}.json")) for s in specs)
    if all_exist:
        live_path = os.path.join(cache_dir, "_live_streaming.json")
        live_res = json.load(open(live_path, "r", encoding="utf-8")) if os.path.exists(live_path) else None
        aggregate_results(cfg, cache_dir, args.out_json, live_res=live_res)
    else:
        missing = [s.seq_id for s in specs if not os.path.exists(os.path.join(cache_dir, f"{s.seq_id}.json"))]
        print(f"[INFO] Partial run complete; remaining videos before aggregation: {missing}")


if __name__ == "__main__":
    main()
