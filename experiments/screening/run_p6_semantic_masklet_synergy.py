"""Round 6 Benchmark: Presence-Anchored Dual-Head Semantic-to-Masklet Synergy (DH-SMS)
for SAM 3.0 End-to-End Text-Guided Surgical Video Segmentation.

Strictly follows AGENTS.md & EXPERIMENT_STATUS.md:
- FP32 weights + torch.autocast("cuda", dtype=torch.bfloat16)
- Per-video isolated subprocess + single-pass ViT backbone extraction shared across prompts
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
        empty_gt = [np.zeros_like(m, dtype=bool) for m in union_gt]
        return {"union": union_gt, "empty": empty_gt}
    elif spec.dataset == "SAR-RARP50":
        union_gt = load_sar_union_masks(spec.source_path)
        empty_gt = [np.zeros_like(m, dtype=bool) for m in union_gt]
        return {"union": union_gt, "empty": empty_gt}
    else:
        raise ValueError(f"Unsupported dataset: {spec.dataset}")


def preprocess_pil_sam3(img: Image.Image, image_size: int = 1008) -> torch.Tensor:
    img_resized = img.resize((image_size, image_size), Image.BILINEAR)
    arr = np.array(img_resized, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1)
    t = (t - 0.5) / 0.5
    return t


def extract_video_det_and_semantic_cache(
    model,
    pil_images: List[Image.Image],
    prompts: List[str],
    nms_iou_thresh: float,
    device: str,
) -> Tuple[
    List[torch.Tensor],
    Dict[str, List[Dict[str, Any]]],
    List[List[torch.Tensor]],
    List[torch.Tensor],
    float,
]:
    """Single-pass ViT backbone extraction shared across all prompts.
    Caches NMS-filtered detections for BOTH thr=0.50 and thr=0.35, plus semantic_seg
    and presence_logit_dec (bf16/float32 on CPU), and SAM2 FPN features (bf16 on CPU).
    """
    detector = model.detector
    model.tracker.cpu()
    detector.to(device).eval()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    num_frames = len(pil_images)
    img_tensors_cpu: List[torch.Tensor] = [preprocess_pil_sam3(img) for img in pil_images]

    empty_prompt = Prompt(
        box_embeddings=torch.zeros(0, 1, 4, device=device),
        box_mask=torch.zeros(1, 0, device=device, dtype=torch.bool),
    )
    find_input = FindStage(
        img_ids=torch.tensor([0], dtype=torch.long, device=device),
        text_ids=torch.tensor([0], dtype=torch.long, device=device),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )

    text_cache: Dict[str, Any] = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for p in prompts:
            text_cache[p] = detector.backbone.forward_text([p], device=device)

    per_prompt_frames: Dict[str, List[Dict[str, Any]]] = {p: [] for p in prompts}
    tracker_fpn_cache: List[List[torch.Tensor]] = []
    shared_pos_enc: Optional[List[torch.Tensor]] = None

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for f in range(num_frames):
            inp = img_tensors_cpu[f].unsqueeze(0).to(device=device, non_blocking=True)
            img_out = detector.backbone.forward_image(inp)

            sam2_feats = img_out["sam2_backbone_out"]
            fpn_cpu = [x.to(torch.bfloat16).cpu() for x in sam2_feats["backbone_fpn"]]
            tracker_fpn_cache.append(fpn_cpu)
            if shared_pos_enc is None:
                shared_pos_enc = [x.to(torch.bfloat16).cpu() for x in sam2_feats["vision_pos_enc"]]

            for p in prompts:
                out = detector.forward_grounding(
                    backbone_out={**img_out, **text_cache[p]},
                    find_input=find_input,
                    find_target=None,
                    geometric_prompt=empty_prompt,
                )
                pred_logits = out["pred_logits"][0, :, 0].float()
                pred_probs = pred_logits.sigmoid()
                pred_masks = out["pred_masks"][0].float()
                pred_boxes = out["pred_boxes_xyxy"][0].float()
                sem_seg = out["semantic_seg"][0, 0].to(torch.bfloat16).cpu()
                pres_logit = float(out["presence_logit_dec"][0, 0].float().item())

                # Exact official NMS at thr=0.50 and control thr=0.35
                keep_50 = nms_masks(
                    pred_probs=pred_probs,
                    pred_masks=pred_masks,
                    prob_threshold=0.50,
                    iou_threshold=nms_iou_thresh,
                )
                idx_50 = torch.where((pred_probs > 0.50) & keep_50)[0]

                keep_35 = nms_masks(
                    pred_probs=pred_probs,
                    pred_masks=pred_masks,
                    prob_threshold=0.35,
                    iou_threshold=nms_iou_thresh,
                )
                idx_35 = torch.where((pred_probs > 0.35) & keep_35)[0]

                per_prompt_frames[p].append(
                    {
                        "det50_boxes": pred_boxes[idx_50].cpu(),
                        "det50_masks": pred_masks[idx_50].to(torch.bfloat16).cpu(),
                        "det50_scores": pred_probs[idx_50].cpu(),
                        "det35_boxes": pred_boxes[idx_35].cpu(),
                        "det35_masks": pred_masks[idx_35].to(torch.bfloat16).cpu(),
                        "det35_scores": pred_probs[idx_35].cpu(),
                        "semantic_seg": sem_seg,
                        "presence_logit_dec": pres_logit,
                    }
                )

    det_peak_gib = (
        float(torch.cuda.max_memory_allocated()) / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    detector.cpu()
    del text_cache
    gc.collect()
    torch.cuda.empty_cache()

    assert shared_pos_enc is not None
    return img_tensors_cpu, per_prompt_frames, tracker_fpn_cache, shared_pos_enc, det_peak_gib


def run_e2e_variant_replay(
    model,
    pil_images: List[Image.Image],
    img_tensors_cpu: List[torch.Tensor],
    frame_cache_prompt: List[Dict[str, Any]],
    tracker_fpn_cache: List[List[torch.Tensor]],
    shared_pos_enc_gpu: List[torch.Tensor],
    variant_cfg: Dict[str, Any],
    dhsms_defaults: Dict[str, Any],
    prompt_text: str,
    gt_masks: List[np.ndarray],
    device: str,
) -> Dict[str, Any]:
    """Run exact Sam3VideoInference.propagate_in_video() with cached detections & FPN."""
    num_frames = len(pil_images)
    orig_h, orig_w = gt_masks[0].shape

    score_thr = float(variant_cfg["score_threshold_detection"])
    new_det_thr = float(variant_cfg["new_det_thresh"])
    mode = str(variant_cfg["mode"])
    flags = dict(variant_cfg.get("flags", {}))

    orig_score_thr = model.score_threshold_detection
    orig_new_det_thr = model.new_det_thresh
    model.score_threshold_detection = score_thr
    model.new_det_thresh = new_det_thr
    model.configure_semantic_synergy(mode=mode, **dhsms_defaults, **flags)

    state = model.init_state(resource_path=pil_images, offload_video_to_cpu=True)
    state["input_batch"].img_batch = img_tensors_cpu
    state["text_prompt"] = prompt_text

    sam_mask_decoder = model.tracker.sam_mask_decoder
    orig_run_bd = model.run_backbone_and_detection
    use_35 = score_thr < 0.49
    synergy_active = model._is_semantic_synergy_active()

    def patched_run_bd(
        frame_idx: int,
        num_frames: int,
        input_batch: Any,
        geometric_prompt: Any,
        feature_cache: Dict,
        reverse: bool,
        allow_new_detections: bool,
    ):
        fc = frame_cache_prompt[frame_idx]
        if use_35:
            boxes = fc["det35_boxes"].to(device=device)
            masks = fc["det35_masks"].float().to(device=device)
            scores = fc["det35_scores"].to(device=device)
        else:
            boxes = fc["det50_boxes"].to(device=device)
            masks = fc["det50_masks"].float().to(device=device)
            scores = fc["det50_scores"].to(device=device)

        if not allow_new_detections:
            det_out: Dict[str, Any] = {
                "bbox": boxes[:0],
                "mask": masks[:0],
                "scores": scores[:0],
            }
        else:
            det_out = {
                "bbox": boxes,
                "mask": masks,
                "scores": scores,
            }
            if synergy_active:
                det_out["semantic_seg"] = fc["semantic_seg"].to(device=device)
                det_out["presence_logit_dec"] = torch.tensor(
                    fc["presence_logit_dec"], device=device, dtype=torch.float32
                )

        fpn_cpu = tracker_fpn_cache[frame_idx]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fpn0 = sam_mask_decoder.conv_s0(fpn_cpu[0].to(device=device, non_blocking=True))
            fpn1 = sam_mask_decoder.conv_s1(fpn_cpu[1].to(device=device, non_blocking=True))
            fpn2 = fpn_cpu[2].to(device=device, non_blocking=True)
        tracker_backbone_out = {
            "vision_features": fpn2,
            "vision_pos_enc": shared_pos_enc_gpu,
            "backbone_fpn": [fpn0, fpn1, fpn2],
        }
        feature_cache[frame_idx] = (
            input_batch.img_batch[frame_idx],
            {"tracker_backbone_out": tracker_backbone_out},
        )
        feature_cache.pop(frame_idx - 1 if not reverse else frame_idx + 1, None)
        return det_out

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model.run_backbone_and_detection = patched_run_bd
    pred_masks: Dict[int, np.ndarray] = {}
    unique_obj_ids = set()
    nonempty_pred_frames = 0
    t0 = time.perf_counter()
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for fidx, out in model.propagate_in_video(state, start_frame_idx=0):
                bm = out["out_binary_masks"]
                oids = out["out_obj_ids"]
                for oid in oids.tolist():
                    if int(oid) != -999:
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
        model.score_threshold_detection = orig_score_thr
        model.new_det_thresh = orig_new_det_thr
        stats = model.get_semantic_synergy_stats()
        model.configure_semantic_synergy(mode="off")
        del state
        gc.collect()
        torch.cuda.empty_cache()

    elapsed = time.perf_counter() - t0
    track_peak_gib = (
        float(torch.cuda.max_memory_allocated()) / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )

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
        "track_fps": float(num_frames) / max(elapsed, 1e-6),
        "track_sec": float(elapsed),
        "track_peak_gib": round(track_peak_gib, 4),
        "synergy_stats": stats,
    }


def run_single_video_worker(spec: SequenceSpec, cfg: Dict[str, Any], out_path: str) -> Dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.perf_counter()
    print(f"[P6] Worker starting {spec.seq_id} ({spec.dataset}, {spec.surgery_id})...", flush=True)

    pil_images, _, _, _ = load_sequence_data(spec)
    gts = load_gts_for_video(spec, cfg)
    all_prompts: List[str] = (
        list(cfg["prompts"]["positive_union"]) + list(cfg["prompts"]["hard_negative"])
    )

    model = build_sam3_video_model(
        checkpoint_path=os.path.join(REPO_ROOT, cfg["checkpoint"]),
        load_from_HF=False,
    )
    model.eval()

    img_tensors_cpu, per_prompt_frames, tracker_fpn_cache, shared_pos_enc, det_peak_gib = (
        extract_video_det_and_semantic_cache(
            model=model,
            pil_images=pil_images,
            prompts=all_prompts,
            nms_iou_thresh=float(model.det_nms_thresh),
            device=device,
        )
    )

    # Offload detector already done; move tracker + shared_pos_enc to GPU
    model.tracker.to(device).eval()
    shared_pos_enc_gpu = [x.to(device=device) for x in shared_pos_enc]

    dhsms_defaults = dict(cfg["dhsms_defaults"])
    variants = list(cfg["variants"])

    per_prompt_results: Dict[str, Dict[str, Any]] = {}
    for p in all_prompts:
        gt_key = "union" if p in cfg["prompts"]["positive_union"] else "empty"
        gt_masks = gts[gt_key]
        per_prompt_results[p] = {}
        for vcfg in variants:
            vname = vcfg["name"]
            res = run_e2e_variant_replay(
                model=model,
                pil_images=pil_images,
                img_tensors_cpu=img_tensors_cpu,
                frame_cache_prompt=per_prompt_frames[p],
                tracker_fpn_cache=tracker_fpn_cache,
                shared_pos_enc_gpu=shared_pos_enc_gpu,
                variant_cfg=vcfg,
                dhsms_defaults=dhsms_defaults,
                prompt_text=p,
                gt_masks=gt_masks,
                device=device,
            )
            per_prompt_results[p][vname] = res
        b0 = per_prompt_results[p]["B0_official"]
        a5 = per_prompt_results[p]["A5_dhsms_spawn_refine"]
        a6 = per_prompt_results[p]["A6_dhsms_full"]
        print(
            f"  [{spec.seq_id}] prompt='{p}': "
            f"B0={b0['J&F']:.4f}(trks={b0['num_tracks']}) | "
            f"A5={a5['J&F']:.4f}(trks={a5['num_tracks']}) | "
            f"A6={a6['J&F']:.4f}(trks={a6['num_tracks']})",
            flush=True,
        )

    total_sec = time.perf_counter() - t_start
    payload = {
        "seq_id": spec.seq_id,
        "dataset": spec.dataset,
        "surgery_id": spec.surgery_id,
        "num_frames": len(pil_images),
        "difficulty_tags": spec.difficulty_tags,
        "det_peak_gib": round(det_peak_gib, 4),
        "elapsed_sec": round(total_sec, 2),
        "prompts": per_prompt_results,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[P6] Finished {spec.seq_id} in {total_sec:.1f}s (det_peak={det_peak_gib:.3f} GiB)", flush=True)
    return payload


def run_live_streaming_single(
    spec: SequenceSpec, cfg: Dict[str, Any], prompt_text: str, variant_name: str, out_path: str
) -> Dict[str, Any]:
    """Uncached true end-to-end streaming inference via Sam3VideoInference.propagate_in_video()."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pil_images, _, _, _ = load_sequence_data(spec)
    gts = load_gts_for_video(spec, cfg)
    gt_key = "union" if prompt_text in cfg["prompts"]["positive_union"] else "empty"
    gt_masks = gts[gt_key]
    num_frames = len(pil_images)
    orig_h, orig_w = gt_masks[0].shape

    vcfg = next(v for v in cfg["variants"] if v["name"] == variant_name)
    model = build_sam3_video_model(
        checkpoint_path=os.path.join(REPO_ROOT, cfg["checkpoint"]),
        load_from_HF=False,
    )
    model.to(device).eval()
    model.score_threshold_detection = float(vcfg["score_threshold_detection"])
    model.new_det_thresh = float(vcfg["new_det_thresh"])
    model.configure_semantic_synergy(
        mode=str(vcfg["mode"]), **cfg["dhsms_defaults"], **vcfg.get("flags", {})
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    state = model.init_state(
        resource_path=pil_images,
        offload_video_to_cpu=True,
        offload_state_to_cpu=True,
    )
    # Keep per-frame CPU tensor list (avoids stacking all 80 frames on GPU)
    if isinstance(state["input_batch"].img_batch, torch.Tensor):
        state["input_batch"].img_batch = [
            state["input_batch"].img_batch[i].cpu() for i in range(num_frames)
        ]

    model.add_prompt(inference_state=state, frame_idx=0, text_str=prompt_text)

    pred_masks: Dict[int, np.ndarray] = {}
    unique_obj_ids = set()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for fidx, out in model.propagate_in_video(state, start_frame_idx=0):
            bm = out["out_binary_masks"]
            for oid in out["out_obj_ids"].tolist():
                if int(oid) != -999:
                    unique_obj_ids.add(int(oid))
            pred_masks[fidx] = bm.any(axis=0) if bm.shape[0] > 0 else np.zeros((orig_h, orig_w), dtype=bool)

    elapsed = time.perf_counter() - t0
    peak_alloc = float(torch.cuda.max_memory_allocated()) / (1024**3) if torch.cuda.is_available() else 0.0
    peak_resv = float(torch.cuda.max_memory_reserved()) / (1024**3) if torch.cuda.is_available() else 0.0
    stats = model.get_semantic_synergy_stats()

    pred_list = [pred_masks.get(f, np.zeros((orig_h, orig_w), dtype=bool)) for f in range(num_frames)]
    metrics = evaluate_predictions(pred_list, gt_masks)
    payload = {
        "seq_id": spec.seq_id,
        "prompt": prompt_text,
        "variant": variant_name,
        "J": float(metrics["J"]),
        "F": float(metrics["F"]),
        "J&F": float(metrics["J_and_F"]),
        "num_tracks": len(unique_obj_ids),
        "elapsed_sec": round(elapsed, 2),
        "fps": round(float(num_frames) / max(elapsed, 1e-6), 4),
        "peak_allocated_gib": round(peak_alloc, 4),
        "peak_reserved_gib": round(peak_resv, 4),
        "synergy_stats": stats,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(
        f"[LIVE] {spec.seq_id} | {prompt_text} | {variant_name}: "
        f"J&F={payload['J&F']:.4f} | trks={payload['num_tracks']} | "
        f"FPS={payload['fps']:.3f} ({payload['elapsed_sec']:.1f}s) | "
        f"peak={payload['peak_allocated_gib']:.3f}/{payload['peak_reserved_gib']:.3f} GiB",
        flush=True,
    )
    return payload


def paired_bootstrap_ci(
    diffs: Sequence[float], n_boot: int = 5000, seed: int = 42
) -> Tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def aggregate_results(
    per_video: Dict[str, Dict[str, Any]], cfg: Dict[str, Any]
) -> Dict[str, Any]:
    all_prompts = list(cfg["prompts"]["positive_union"]) + list(cfg["prompts"]["hard_negative"])
    variants = [v["name"] for v in cfg["variants"]]
    n_boot = int(cfg.get("bootstrap_iters", 5000))
    seed = int(cfg.get("seed", 42))

    seq_ids = sorted(per_video.keys())
    surgeries = sorted({per_video[s]["surgery_id"] for s in seq_ids})

    summary: Dict[str, Any] = {}
    for p in all_prompts:
        summary[p] = {}
        # Baseline values per seq & per surgery
        b0_seq = {s: per_video[s]["prompts"][p]["B0_official"]["J&F"] for s in seq_ids}
        b0_surg = {
            sg: float(np.mean([b0_seq[s] for s in seq_ids if per_video[s]["surgery_id"] == sg]))
            for sg in surgeries
        }

        for v in variants:
            seq_vals = [per_video[s]["prompts"][p][v]["J&F"] for s in seq_ids]
            cholec_vals = [
                per_video[s]["prompts"][p][v]["J&F"]
                for s in seq_ids
                if per_video[s]["dataset"] == "CholecSeg8k"
            ]
            sar_vals = [
                per_video[s]["prompts"][p][v]["J&F"]
                for s in seq_ids
                if per_video[s]["dataset"] == "SAR-RARP50"
            ]
            surg_vals = [
                float(
                    np.mean(
                        [
                            per_video[s]["prompts"][p][v]["J&F"]
                            for s in seq_ids
                            if per_video[s]["surgery_id"] == sg
                        ]
                    )
                )
                for sg in surgeries
            ]

            # Aggregate absence FP weighted across all absent frames
            tot_abs = sum(per_video[s]["prompts"][p][v]["num_absent_frames"] for s in seq_ids)
            tot_abs_fp = sum(
                (per_video[s]["prompts"][p][v]["absence_fp_rate"] or 0.0)
                * per_video[s]["prompts"][p][v]["num_absent_frames"]
                for s in seq_ids
            )
            abs_fp_rate = (tot_abs_fp / tot_abs) if tot_abs > 0 else 0.0

            seq_diffs = [per_video[s]["prompts"][p][v]["J&F"] - b0_seq[s] for s in seq_ids]
            surg_diffs = [
                surg_vals[i] - b0_surg[surgeries[i]] for i in range(len(surgeries))
            ]
            d_seq_mean, d_seq_lo, d_seq_hi = paired_bootstrap_ci(seq_diffs, n_boot, seed)
            d_surg_mean, d_surg_lo, d_surg_hi = paired_bootstrap_ci(surg_diffs, n_boot, seed)

            w_seq = sum(1 for d in seq_diffs if d > 1e-4)
            l_seq = sum(1 for d in seq_diffs if d < -1e-4)
            t_seq = len(seq_diffs) - w_seq - l_seq
            w_surg = sum(1 for d in surg_diffs if d > 1e-4)
            l_surg = sum(1 for d in surg_diffs if d < -1e-4)
            t_surg = len(surg_diffs) - w_surg - l_surg

            mean_trks = float(np.mean([per_video[s]["prompts"][p][v]["num_tracks"] for s in seq_ids]))
            mean_fps = float(np.mean([per_video[s]["prompts"][p][v]["track_fps"] for s in seq_ids]))
            max_vram = float(max(per_video[s]["prompts"][p][v]["track_peak_gib"] for s in seq_ids))
            mean_nonempty = float(
                np.mean([per_video[s]["prompts"][p][v]["nonempty_pred_rate"] for s in seq_ids])
            )

            # Sum telemetry stats across videos
            agg_stats: Dict[str, int] = {}
            for s in seq_ids:
                for sk, sv in per_video[s]["prompts"][p][v].get("synergy_stats", {}).items():
                    agg_stats[sk] = agg_stats.get(sk, 0) + int(sv)

            summary[p][v] = {
                "seq_jf": round(float(np.mean(seq_vals)), 5),
                "surg_jf": round(float(np.mean(surg_vals)), 5),
                "cholec_jf": round(float(np.mean(cholec_vals)), 5) if cholec_vals else None,
                "sar_jf": round(float(np.mean(sar_vals)), 5) if sar_vals else None,
                "abs_fp_rate": round(float(abs_fp_rate), 5),
                "nonempty_rate": round(mean_nonempty, 5),
                "mean_tracks": round(mean_trks, 3),
                "mean_track_fps": round(mean_fps, 3),
                "max_track_peak_gib": round(max_vram, 4),
                "delta_seq_jf": round(d_seq_mean, 5),
                "delta_seq_ci95": [round(d_seq_lo, 5), round(d_seq_hi, 5)],
                "delta_surg_jf": round(d_surg_mean, 5),
                "delta_surg_ci95": [round(d_surg_lo, 5), round(d_surg_hi, 5)],
                "wlt_seq": [w_seq, l_seq, t_seq],
                "wlt_surg": [w_surg, l_surg, t_surg],
                "synergy_stats": agg_stats,
            }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="experiments/screening/configs/p6_detector_semantic_masklet_synergy.yaml",
    )
    parser.add_argument("--worker-seq", default=None, help="Run a single video inside isolated subprocess")
    parser.add_argument("--seqs", nargs="*", default=None, help="Subset of seq_ids (for smoke test)")
    parser.add_argument("--force", action="store_true", help="Re-run even if cache JSON exists")
    parser.add_argument("--live-seq", default=None, help="Run uncached live streaming on one seq")
    parser.add_argument("--live-prompt", default="tool")
    parser.add_argument("--live-variant", default="B0_official")
    parser.add_argument("--live-out", default=None)
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    specs = get_unique_video_specs(cfg["manifest"])
    spec_map = {s.seq_id: s for s in specs}
    cache_dir = cfg["cache_dir"]
    os.makedirs(cache_dir, exist_ok=True)

    # Live streaming single-video worker mode
    if args.live_seq is not None:
        out_p = args.live_out or os.path.join(
            cache_dir, f"_live_{args.live_seq}_{args.live_prompt.replace(' ', '_')}_{args.live_variant}.json"
        )
        run_live_streaming_single(spec_map[args.live_seq], cfg, args.live_prompt, args.live_variant, out_p)
        return

    # Single-video cached worker mode
    if args.worker_seq is not None:
        out_p = os.path.join(cache_dir, f"{args.worker_seq}.json")
        run_single_video_worker(spec_map[args.worker_seq], cfg, out_p)
        return

    # Orchestrator mode: launch isolated subprocess per video
    target_seqs = args.seqs if args.seqs else [s.seq_id for s in specs]
    t_all = time.perf_counter()
    per_video: Dict[str, Dict[str, Any]] = {}
    for seq_id in target_seqs:
        out_p = os.path.join(cache_dir, f"{seq_id}.json")
        if args.force or not os.path.exists(out_p):
            cmd = [
                sys.executable,
                os.path.abspath(__file__),
                "--config",
                args.config,
                "--worker-seq",
                seq_id,
            ]
            print(f"\n>>> Launching isolated subprocess for {seq_id}...", flush=True)
            subprocess.run(cmd, cwd=REPO_ROOT, check=True)
        else:
            print(f">>> Reusing cached worker output for {seq_id}: {out_p}", flush=True)
        with open(out_p, "r", encoding="utf-8") as f:
            per_video[seq_id] = json.load(f)

    summary = aggregate_results(per_video, cfg)
    total_elapsed = round(time.perf_counter() - t_all, 2)

    final_payload = {
        "experiment_name": cfg["experiment_name"],
        "git": get_git_info(),
        "env": get_env_info(),
        "config": cfg,
        "num_videos": len(per_video),
        "total_elapsed_sec": total_elapsed,
        "summary": summary,
        "per_video": per_video,
    }

    if not args.seqs:
        os.makedirs(os.path.dirname(cfg["output_json"]), exist_ok=True)
        with open(cfg["output_json"], "w", encoding="utf-8") as f:
            json.dump(final_payload, f, indent=2)
        print(f"\nSaved full aggregated results to {cfg['output_json']}", flush=True)

    # Print clean summary table
    for p, pmap in summary.items():
        print("\n" + "=" * 120)
        print(f"PROMPT: '{p}' ({len(per_video)} videos)")
        print(
            f"{'Variant':24s} | {'Seq J&F':>8s} | {'Surg J&F':>8s} | {'Cholec':>7s} | {'SAR':>7s} | "
            f"{'AbsFP%':>7s} | {'Trks':>5s} | {'dSeq (95% CI)':>24s} | {'W/L/T(Seq)':>10s}"
        )
        print("-" * 120)
        for v, m in pmap.items():
            ci = m["delta_seq_ci95"]
            wlt = "/".join(str(x) for x in m["wlt_seq"])
            sar_str = f"{m['sar_jf']:.4f}" if m["sar_jf"] is not None else "   n/a "
            cho_str = f"{m['cholec_jf']:.4f}" if m["cholec_jf"] is not None else "   n/a "
            print(
                f"{v:24s} | {m['seq_jf']:8.4f} | {m['surg_jf']:8.4f} | {cho_str:>7s} | {sar_str:>7s} | "
                f"{m['abs_fp_rate']*100:6.2f}% | {m['mean_tracks']:5.2f} | "
                f"{m['delta_seq_jf']:+7.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] | {wlt:>10s}"
            )


if __name__ == "__main__":
    main()
