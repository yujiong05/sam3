"""Unified surgical video segmentation evaluation framework for SAM3 screening."""

import csv
import glob
import os
import time
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image


@dataclass
class SequenceSpec:
    seq_id: str
    dataset: str
    surgery_id: str
    source_path: str
    target_class: int
    target_name: str
    distractor_class: int
    distractor_name: str
    num_frames: int
    fps_eval: float
    difficulty_tags: List[str]
    split: str


def load_manifest(manifest_path: str) -> List[SequenceSpec]:
    specs: List[SequenceSpec] = []
    with open(manifest_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            specs.append(
                SequenceSpec(
                    seq_id=row["seq_id"].strip(),
                    dataset=row["dataset"].strip(),
                    surgery_id=row["surgery_id"].strip(),
                    source_path=row["source_path"].strip(),
                    target_class=int(row["target_class"]),
                    target_name=row["target_name"].strip(),
                    distractor_class=int(row["distractor_class"]),
                    distractor_name=row["distractor_name"].strip(),
                    num_frames=int(row["num_frames"]),
                    fps_eval=float(row["fps_eval"]),
                    difficulty_tags=[
                        t.strip() for t in row["difficulty_tags"].split(";") if t.strip()
                    ],
                    split=row["split"].strip(),
                )
            )
    return specs


def load_cholec_clip(
    clip_dir: str, target_class: int, distractor_class: int = -1
) -> Tuple[List[Image.Image], List[np.ndarray], Optional[List[np.ndarray]], List[str]]:
    img_paths = sorted(
        glob.glob(os.path.join(clip_dir, "*_endo.png")),
        key=lambda p: int(os.path.basename(p).split("_")[1]),
    )
    wmask_paths = sorted(
        glob.glob(os.path.join(clip_dir, "*_watershed_mask.png")),
        key=lambda p: int(os.path.basename(p).split("_")[1]),
    )
    assert len(img_paths) == len(wmask_paths) and len(img_paths) > 0, (
        f"Mismatch or empty clip in {clip_dir}: {len(img_paths)} imgs vs {len(wmask_paths)} masks"
    )
    pil_images: List[Image.Image] = []
    gt_masks: List[np.ndarray] = []
    dist_masks: Optional[List[np.ndarray]] = [] if distractor_class >= 0 else None
    frame_names: List[str] = []

    for ip, mp in zip(img_paths, wmask_paths):
        pil_images.append(Image.open(ip).convert("RGB"))
        arr = np.array(Image.open(mp))
        if arr.ndim == 3:
            arr = arr[..., 0]
        gt_masks.append(arr == target_class)
        if dist_masks is not None:
            dist_masks.append(arr == distractor_class)
        frame_names.append(os.path.basename(ip))

    return pil_images, gt_masks, dist_masks, frame_names


def load_cholec_union_masks(clip_dir: str, class_ids: Sequence[int]) -> List[np.ndarray]:
    wmask_paths = sorted(
        glob.glob(os.path.join(clip_dir, "*_watershed_mask.png")),
        key=lambda p: int(os.path.basename(p).split("_")[1]),
    )
    masks: List[np.ndarray] = []
    for mp in wmask_paths:
        arr = np.array(Image.open(mp))
        if arr.ndim == 3:
            arr = arr[..., 0]
        m = np.zeros(arr.shape, dtype=bool)
        for cid in class_ids:
            m |= arr == cid
        masks.append(m)
    return masks


def load_sar_video_1hz(
    zip_path: str,
    target_class: int,
    distractor_class: int = -1,
    avi_path: Optional[str] = None,
    shared_rgb_cache: Optional[Dict[str, List[Image.Image]]] = None,
) -> Tuple[List[Image.Image], List[np.ndarray], Optional[List[np.ndarray]], List[str]]:
    if avi_path is None:
        avi_path = os.path.join(
            "创新点",
            "research_outputs",
            "dataset_audit",
            "samples",
            "SAR-RARP50_video34",
            "video_left.avi",
        )

    with zipfile.ZipFile(zip_path) as zf:
        mask_entries = sorted(
            [n for n in zf.namelist() if n.endswith(".png") and "segmentation/" in n]
        )
        frame_indices = [
            int(os.path.splitext(os.path.basename(n))[0]) for n in mask_entries
        ]
        gt_masks: List[np.ndarray] = []
        dist_masks: Optional[List[np.ndarray]] = [] if distractor_class >= 0 else None
        for entry in mask_entries:
            arr = np.array(Image.open(zf.open(entry)))
            if arr.ndim == 3:
                arr = arr[..., 0]
            gt_masks.append(arr == target_class)
            if dist_masks is not None:
                dist_masks.append(arr == distractor_class)

    cache_key = os.path.abspath(avi_path)
    if shared_rgb_cache is not None and cache_key in shared_rgb_cache:
        pil_images = shared_rgb_cache[cache_key]
    else:
        cap = cv2.VideoCapture(avi_path)
        assert cap.isOpened(), f"Failed to open video {avi_path}"
        target_set = set(frame_indices)
        max_idx = max(frame_indices)
        decoded: Dict[int, Image.Image] = {}
        idx = 0
        while idx <= max_idx:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if idx in target_set:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                decoded[idx] = Image.fromarray(frame_rgb)
            idx += 1
        cap.release()
        assert len(decoded) == len(frame_indices), (
            f"Decoded {len(decoded)} of {len(frame_indices)} frames from {avi_path}"
        )
        pil_images = [decoded[i] for i in frame_indices]
        if shared_rgb_cache is not None:
            shared_rgb_cache[cache_key] = pil_images

    frame_names = [f"{i:09d}.png" for i in frame_indices]
    return pil_images, gt_masks, dist_masks, frame_names


def load_sequence_data(
    spec: SequenceSpec, shared_rgb_cache: Optional[Dict[str, List[Image.Image]]] = None
) -> Tuple[List[Image.Image], List[np.ndarray], Optional[List[np.ndarray]], List[str]]:
    if spec.dataset == "CholecSeg8k":
        return load_cholec_clip(
            spec.source_path, spec.target_class, spec.distractor_class
        )
    elif spec.dataset == "SAR-RARP50":
        return load_sar_video_1hz(
            spec.source_path,
            spec.target_class,
            spec.distractor_class,
            shared_rgb_cache=shared_rgb_cache,
        )
    else:
        raise ValueError(f"Unsupported dataset: {spec.dataset}")


def compute_jaccard(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    inter = int(np.logical_and(pred_b, gt_b).sum())
    union = int(np.logical_or(pred_b, gt_b).sum())
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def compute_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    denom = int(pred_b.sum()) + int(gt_b.sum())
    if denom == 0:
        return 1.0
    inter = int(np.logical_and(pred_b, gt_b).sum())
    return float(2 * inter) / float(denom)


def _mask_to_boundary(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    if m.sum() == 0:
        return np.zeros_like(m, dtype=bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    eroded = cv2.erode(m, kernel, iterations=1)
    return (m - eroded) > 0


def compute_boundary_f(
    pred: np.ndarray, gt: np.ndarray, bound_th: float = 0.008
) -> float:
    """Standard DAVIS-style boundary F-measure."""
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    pred_has = bool(pred_b.any())
    gt_has = bool(gt_b.any())
    if not pred_has and not gt_has:
        return 1.0
    if pred_has != gt_has:
        return 0.0

    h, w = gt_b.shape
    bound_pix = max(1, int(np.ceil(bound_th * np.linalg.norm([h, w]))))
    fg_boundary = _mask_to_boundary(pred_b)
    gt_boundary = _mask_to_boundary(gt_b)

    ksize = 2 * bound_pix + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    fg_dil = cv2.dilate(fg_boundary.astype(np.uint8), kernel) > 0
    gt_dil = cv2.dilate(gt_boundary.astype(np.uint8), kernel) > 0

    gt_match = gt_boundary & fg_dil
    fg_match = fg_boundary & gt_dil

    n_fg = int(fg_boundary.sum())
    n_gt = int(gt_boundary.sum())
    precision = float(fg_match.sum()) / float(n_fg) if n_fg > 0 else 0.0
    recall = float(gt_match.sum()) / float(n_gt) if n_gt > 0 else 0.0
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def evaluate_predictions(
    preds: Sequence[np.ndarray],
    gts: Sequence[np.ndarray],
    distractors: Optional[Sequence[np.ndarray]] = None,
    frame_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    idxs = list(range(len(gts))) if frame_indices is None else list(frame_indices)
    j_list: List[float] = []
    f_list: List[float] = []
    d_list: List[float] = []
    vis_j: List[float] = []
    vis_f: List[float] = []
    abs_fp_flags: List[float] = []
    abs_fp_areas: List[float] = []
    wrong_inst_flags: List[float] = []
    dist_j_list: List[float] = []

    for i in idxs:
        p = preds[i].astype(bool)
        g = gts[i].astype(bool)
        j = compute_jaccard(p, g)
        f = compute_boundary_f(p, g)
        d = compute_dice(p, g)
        j_list.append(j)
        f_list.append(f)
        d_list.append(d)

        if g.any():
            vis_j.append(j)
            vis_f.append(f)
        else:
            fp_area = int(p.sum())
            abs_fp_flags.append(1.0 if fp_area > 0 else 0.0)
            abs_fp_areas.append(float(fp_area))

        if distractors is not None and distractors[i].any():
            dj = compute_jaccard(p, distractors[i])
            dist_j_list.append(dj)
            wrong_inst_flags.append(1.0 if (dj > j and dj > 0.3) else 0.0)
        else:
            dist_j_list.append(0.0)

    mean_j = float(np.mean(j_list)) if j_list else 0.0
    mean_f = float(np.mean(f_list)) if f_list else 0.0
    mean_d = float(np.mean(d_list)) if d_list else 0.0
    vis_j_m = float(np.mean(vis_j)) if vis_j else float("nan")
    vis_f_m = float(np.mean(vis_f)) if vis_f else float("nan")

    return {
        "J": mean_j,
        "F": mean_f,
        "J_and_F": 0.5 * (mean_j + mean_f),
        "Dice": mean_d,
        "visible_J": vis_j_m,
        "visible_F": vis_f_m,
        "visible_JF": 0.5 * (vis_j_m + vis_f_m) if vis_j else float("nan"),
        "n_frames": len(idxs),
        "n_visible": len(vis_j),
        "n_absence": len(abs_fp_flags),
        "absence_fp_rate": float(np.mean(abs_fp_flags)) if abs_fp_flags else None,
        "absence_mean_fp_pixels": float(np.mean(abs_fp_areas)) if abs_fp_areas else None,
        "wrong_inst_rate": (
            float(np.mean(wrong_inst_flags)) if wrong_inst_flags else None
        ),
        "n_distractor_frames": len(wrong_inst_flags),
        "j_per_frame": j_list,
        "f_per_frame": f_list,
        "dist_j_per_frame": dist_j_list,
    }


def compute_relapse_stats(
    j_per_frame: Sequence[float],
    gt_visible: Sequence[bool],
    thresh: float = 0.5,
    min_consec: int = 2,
) -> Dict[str, Any]:
    vis_js = [j for j, v in zip(j_per_frame, gt_visible) if v]
    max_bad_run = 0
    cur_run = 0
    for j in vis_js:
        if j < thresh:
            cur_run += 1
            max_bad_run = max(max_bad_run, cur_run)
        else:
            cur_run = 0

    def _safe_at(offset: int) -> Optional[float]:
        return float(j_per_frame[offset]) if offset < len(j_per_frame) else None

    return {
        "relapsed": bool(max_bad_run >= min_consec),
        "max_bad_run": int(max_bad_run),
        "post_min_J": float(min(vis_js)) if vis_js else None,
        "j_at_plus1": _safe_at(0),
        "j_at_plus3": _safe_at(2),
        "j_at_plus5": _safe_at(4),
    }


def compute_read_contamination(
    read_log: Dict[int, Dict[str, Any]],
    contaminated_frames: Sequence[int],
    eval_frames: Sequence[int],
) -> Dict[str, float]:
    bad_set = set(int(t) for t in contaminated_frames)
    sp_total = 0
    sp_bad = 0
    ptr_total = 0
    ptr_bad = 0
    for f in eval_frames:
        rec = read_log.get(int(f))
        if rec is None:
            continue
        sp = rec.get("spatial_non_cond_frames", [])
        pt = rec.get("ptr_non_cond_frames", [])
        sp_total += len(sp)
        sp_bad += sum(1 for t in sp if t in bad_set)
        ptr_total += len(pt)
        ptr_bad += sum(1 for t in pt if t in bad_set)
    return {
        "spatial_contam_ratio": float(sp_bad) / float(sp_total) if sp_total > 0 else 0.0,
        "ptr_contam_ratio": float(ptr_bad) / float(ptr_total) if ptr_total > 0 else 0.0,
        "spatial_bad_reads": int(sp_bad),
        "spatial_total_reads": int(sp_total),
        "ptr_bad_reads": int(ptr_bad),
        "ptr_total_reads": int(ptr_total),
    }


def mask_to_normalized_box_xyxy(mask: np.ndarray) -> Optional[List[float]]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    h, w = mask.shape
    return [
        float(xs.min()) / float(w),
        float(ys.min()) / float(h),
        float(xs.max() + 1) / float(w),
        float(ys.max() + 1) / float(h),
    ]


def build_contamination_mask(
    gt_mask: np.ndarray,
    distractor_mask: Optional[np.ndarray],
    seed_offset: int = 0,
) -> Tuple[np.ndarray, str]:
    """
    Build a realistic contaminated mask for controlled P1 testing:
    - Prefers real co-occurring distractor surgical instrument mask when available (>=50 px).
    - Otherwise constructs a spatially shifted / drifted foreground region disjoint from GT.
    """
    h, w = gt_mask.shape
    if distractor_mask is not None and int(distractor_mask.sum()) >= 50:
        return distractor_mask.astype(bool), "distractor_swap"

    # Translate GT mask or synthesize a drifted tool-like region disjoint from GT
    if int(gt_mask.sum()) >= 50:
        shift_x = int(w * 0.30) * (1 if (seed_offset % 2 == 0) else -1)
        shift_y = int(h * 0.25) * (1 if ((seed_offset // 2) % 2 == 0) else -1)
        rolled = np.roll(np.roll(gt_mask, shift_y, axis=0), shift_x, axis=1)
        disjoint = rolled & (~gt_mask)
        if int(disjoint.sum()) >= 50:
            return disjoint, "spatial_drift"

    # Fallback: synthetic drifted elliptical region on background tissue
    out = np.zeros((h, w), dtype=np.uint8)
    cx = int(w * 0.72) if gt_mask[:, : w // 2].sum() >= gt_mask[:, w // 2 :].sum() else int(w * 0.28)
    cy = int(h * 0.70) if gt_mask[: h // 2, :].sum() >= gt_mask[h // 2 :, :].sum() else int(h * 0.30)
    cv2.ellipse(out, (cx, cy), (max(12, w // 12), max(10, h // 14)), 25, 0, 360, 1, -1)
    bad = (out > 0) & (~gt_mask)
    if not bad.any():
        bad = out > 0
    return bad, "background_bleed"


def extract_tracker_backbone_cache(
    model, pil_images: List[Image.Image]
) -> Tuple[Dict[int, Any], float, float, float]:
    """
    Run SAM3 visual backbone ONCE per unique clip and offload compact bf16 FPN
    features to CPU RAM, allowing fast multi-variant tracker comparisons on 6 GB VRAM.
    """
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    cached_feats: Dict[int, Any] = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        vstate = model.init_state(
            pil_images, offload_video_to_cpu=True, offload_state_to_cpu=True
        )
        img_batch = vstate["input_batch"].img_batch
        sam_mask_decoder = model.tracker.sam_mask_decoder
        for i in range(len(pil_images)):
            img_gpu = img_batch[i : i + 1].to(device="cuda", dtype=torch.float32)
            bb = model.detector.backbone.forward_image(img_gpu)
            s2 = bb["sam2_backbone_out"]
            fpn = [
                sam_mask_decoder.conv_s0(s2["backbone_fpn"][0].to(torch.bfloat16)).cpu(),
                sam_mask_decoder.conv_s1(s2["backbone_fpn"][1].to(torch.bfloat16)).cpu(),
                s2["backbone_fpn"][2].to(torch.bfloat16).cpu(),
            ]
            pos = [p.to(torch.bfloat16).cpu() for p in s2["vision_pos_enc"]]
            cached_feats[i] = (
                img_batch[i : i + 1].cpu(),
                {
                    "tracker_backbone_out": {
                        "vision_features": fpn[-1],
                        "vision_pos_enc": pos,
                        "backbone_fpn": fpn,
                    }
                },
            )
        model.reset_state(vstate)
    dt = time.time() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / (1024**3)
    peak_res = torch.cuda.max_memory_reserved() / (1024**3)
    return cached_feats, dt, peak_alloc, peak_res


def move_cached_feat_to_gpu(cached_feats: Dict[int, Any], idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
    img_cpu, bdict = cached_feats[idx]
    tbo = bdict["tracker_backbone_out"]
    fpn_g = [x.cuda(non_blocking=True) for x in tbo["backbone_fpn"]]
    pos_g = [x.cuda(non_blocking=True) for x in tbo["vision_pos_enc"]]
    return (
        img_cpu.cuda(non_blocking=True),
        {
            "tracker_backbone_out": {
                "vision_features": fpn_g[-1],
                "vision_pos_enc": pos_g,
                "backbone_fpn": fpn_g,
            }
        },
    )
