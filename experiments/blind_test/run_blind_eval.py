"""
Independent Frozen Blind-Test Runner for SC-AMG on 9 Held-Out CholecSeg8k Surgeries.

Reuses the exact evaluation primitives from `experiments/screening/eval_framework.py`
and `experiments/screening/run_p2_memory_gating.py` with ZERO modifications to the
SC-AMG algorithm or hyperparameters.
"""

import argparse
import csv
import gc
import glob
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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
    extract_tracker_backbone_cache,
    load_cholec_clip,
    load_cholec_union_masks,
    load_manifest,
    load_sequence_data,
)
from experiments.screening.run_p2_memory_gating import (
    apply_tracker_variant,
    get_env_info,
    get_git_info,
    paired_bootstrap_ci,
    run_single_variant_protocol0,
)
from sam3.model_builder import build_sam3_video_model


def build_and_verify_blind_manifest(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Build blind manifest from archive/ and strictly assert zero overlap with screening set."""
    screening_surgs = set()
    screening_paths = set()
    with open(cfg["screening_manifest_path"], "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["dataset"].strip() == "CholecSeg8k":
                screening_surgs.add(row["surgery_id"].strip())
                screening_paths.add(os.path.normpath(row["source_path"].strip()))

    blind_surgs = list(cfg["blind_surgeries"])
    overlap_surgs = set(blind_surgs) & screening_surgs
    assert not overlap_surgs, f"FATAL: Blind surgeries overlap with screening set: {overlap_surgs}"

    rows: List[Dict[str, Any]] = []
    surgery_audit: Dict[str, Any] = {}
    for s in blind_surgs:
        clips = sorted(glob.glob(os.path.join("archive", s, f"{s}_*")))
        assert len(clips) > 0, f"No clips found for blind surgery {s} under archive/{s}"
        n_total_clips = len(clips)
        n_no_inst = 0
        n_cls31 = 0
        n_cls32 = 0
        for c in clips:
            rel_c = c.replace("\\", "/")
            assert os.path.normpath(rel_c) not in screening_paths, (
                f"FATAL: Blind clip {rel_c} overlaps with screening manifest!"
            )
            wmasks = sorted(
                glob.glob(os.path.join(c, "*_watershed_mask.png")),
                key=lambda p: int(os.path.basename(p).split("_")[1]),
            )
            vis31, vis32 = [], []
            for mp in wmasks:
                arr = np.array(Image.open(mp))
                if arr.ndim == 3:
                    arr = arr[..., 0]
                vis31.append(bool((arr == 31).any()))
                vis32.append(bool((arr == 32).any()))

            clip_name = os.path.basename(c)
            has31, has32 = any(vis31), any(vis32)
            if not has31 and not has32:
                n_no_inst += 1
                continue

            if has31:
                n_cls31 += 1
                first_v = vis31.index(True)
                post_abs = sum(1 for v in vis31[first_v + 1 :] if not v)
                tags = ["blind", "dual_instrument" if has32 else "single_instrument"]
                if first_v > 0:
                    tags.append(f"late_entry_{first_v}")
                if post_abs > 0:
                    tags.append(f"absence_{post_abs}")
                rows.append(
                    {
                        "seq_id": f"blind_{clip_name}_cls31",
                        "dataset": "CholecSeg8k",
                        "surgery_id": s,
                        "source_path": rel_c,
                        "target_class": 31,
                        "target_name": "grasper",
                        "distractor_class": 32 if has32 else -1,
                        "distractor_name": "l_hook" if has32 else "none",
                        "num_frames": len(wmasks),
                        "fps_eval": 25.0,
                        "difficulty_tags": ";".join(tags),
                        "split": "blind_test",
                    }
                )
            if has32:
                n_cls32 += 1
                first_v = vis32.index(True)
                post_abs = sum(1 for v in vis32[first_v + 1 :] if not v)
                tags = ["blind", "l_hook_target"]
                if has31:
                    tags.append("dual_instrument")
                if first_v > 0:
                    tags.append(f"late_entry_{first_v}")
                if post_abs > 0:
                    tags.append(f"absence_{post_abs}")
                rows.append(
                    {
                        "seq_id": f"blind_{clip_name}_cls32",
                        "dataset": "CholecSeg8k",
                        "surgery_id": s,
                        "source_path": rel_c,
                        "target_class": 32,
                        "target_name": "l_hook",
                        "distractor_class": 31 if has31 else -1,
                        "distractor_name": "grasper" if has31 else "none",
                        "num_frames": len(wmasks),
                        "fps_eval": 25.0,
                        "difficulty_tags": ";".join(tags),
                        "split": "blind_test",
                    }
                )

        surgery_audit[s] = {
            "total_clips_in_archive": n_total_clips,
            "clips_without_instruments": n_no_inst,
            "grasper_sequences": n_cls31,
            "l_hook_sequences": n_cls32,
            "total_instrument_sequences": n_cls31 + n_cls32,
        }

    out_csv = cfg["manifest_path"]
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    fieldnames = [
        "seq_id",
        "dataset",
        "surgery_id",
        "source_path",
        "target_class",
        "target_name",
        "distractor_class",
        "distractor_name",
        "num_frames",
        "fps_eval",
        "difficulty_tags",
        "split",
    ]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    audit = {
        "screening_surgeries": sorted(screening_surgs),
        "blind_surgeries": blind_surgs,
        "disjoint_verified": True,
        "total_blind_instrument_sequences": len(rows),
        "instrument_bearing_surgeries": sum(
            1 for v in surgery_audit.values() if v["total_instrument_sequences"] > 0
        ),
        "by_surgery": surgery_audit,
    }
    return audit


def aggregate_blind_results(
    per_variant: Dict[str, Dict[str, Dict[str, Any]]],
    specs: List[SequenceSpec],
) -> Dict[str, Any]:
    """Compute sequence-level, surgery-level (equal surgery weight), subgroup, and paired bootstrap stats."""
    spec_map = {s.seq_id: s for s in specs}
    variants = list(per_variant.keys())
    sids = [s.seq_id for s in specs if s.seq_id in per_variant[variants[0]]]
    surgeries = sorted(set(spec_map[s].surgery_id for s in sids))

    def _agg_subset(vname: str, sub_sids: List[str]) -> Dict[str, Any]:
        items = [per_variant[vname][s] for s in sub_sids]
        if not items:
            return {}
        abs_rates = [x["absence_fp_rate"] for x in items if x["absence_fp_rate"] is not None]
        abs_px = [x["absence_mean_fp_pixels"] for x in items if x["absence_mean_fp_pixels"] is not None]
        wrong_rates = [x["wrong_inst_rate"] for x in items if x["wrong_inst_rate"] is not None]
        vis_jfs = [x["visible_JF"] for x in items if x["visible_JF"] is not None]
        re_j1 = [x["reentry"]["mean_reentry_j1"] for x in items if x["reentry"]["mean_reentry_j1"] is not None]
        re_rec = [
            x["reentry"]["reentry_recovery_rate"]
            for x in items
            if x["reentry"]["reentry_recovery_rate"] is not None
        ]
        clean_rd = [
            x["memory_purity"]["clean_read_ratio"]
            for x in items
            if x["memory_purity"]["clean_read_ratio"] is not None
        ]
        bad_vis_rd = [
            x["memory_purity"]["bad_vis_read_ratio"]
            for x in items
            if x["memory_purity"]["bad_vis_read_ratio"] is not None
        ]
        absfp_rd = [
            x["memory_purity"]["abs_fp_read_ratio"]
            for x in items
            if x["memory_purity"]["abs_fp_read_ratio"] is not None
        ]
        # Surgery-weighted macro average (each surgery weighted equally)
        sub_surgs = sorted(set(spec_map[s].surgery_id for s in sub_sids))
        surg_jf = []
        surg_j = []
        surg_f = []
        surg_dice = []
        for sg in sub_surgs:
            sg_items = [per_variant[vname][s] for s in sub_sids if spec_map[s].surgery_id == sg]
            surg_jf.append(float(np.mean([x["J_and_F"] for x in sg_items])))
            surg_j.append(float(np.mean([x["J"] for x in sg_items])))
            surg_f.append(float(np.mean([x["F"] for x in sg_items])))
            surg_dice.append(float(np.mean([x["Dice"] for x in sg_items])))

        return {
            "num_sequences": len(items),
            "num_surgeries": len(sub_surgs),
            "seq_macro_J": round(float(np.mean([x["J"] for x in items])), 4),
            "seq_macro_F": round(float(np.mean([x["F"] for x in items])), 4),
            "seq_macro_JF": round(float(np.mean([x["J_and_F"] for x in items])), 4),
            "seq_macro_Dice": round(float(np.mean([x["Dice"] for x in items])), 4),
            "surgery_macro_J": round(float(np.mean(surg_j)), 4),
            "surgery_macro_F": round(float(np.mean(surg_f)), 4),
            "surgery_macro_JF": round(float(np.mean(surg_jf)), 4),
            "surgery_macro_Dice": round(float(np.mean(surg_dice)), 4),
            "seq_visible_JF": round(float(np.mean(vis_jfs)), 4) if vis_jfs else None,
            "mean_absence_fp_rate": round(float(np.mean(abs_rates)), 4) if abs_rates else None,
            "num_absence_seqs": len(abs_rates),
            "mean_absence_fp_pixels": round(float(np.mean(abs_px)), 1) if abs_px else None,
            "mean_wrong_inst_rate": round(float(np.mean(wrong_rates)), 4) if wrong_rates else None,
            "mean_reentry_j1": round(float(np.mean(re_j1)), 4) if re_j1 else None,
            "mean_reentry_recovery_rate": round(float(np.mean(re_rec)), 4) if re_rec else None,
            "mean_mem_clean_read_ratio": round(float(np.mean(clean_rd)), 4) if clean_rd else None,
            "mean_mem_bad_vis_read_ratio": round(float(np.mean(bad_vis_rd)), 4) if bad_vis_rd else None,
            "mean_mem_absfp_read_ratio": round(float(np.mean(absfp_rd)), 4) if absfp_rd else None,
            "mean_mem_polluted_read_ratio": round(
                float(np.mean([b + a for b, a in zip(bad_vis_rd, absfp_rd)])), 4
            )
            if bad_vis_rd and absfp_rd
            else None,
            "mean_mem_admitted_rate": round(float(np.mean([x["mem_admitted_rate"] for x in items])), 4),
            "total_absence_suppressed": int(sum(x["absence_suppressed_count"] for x in items)),
            "mean_tracker_fps": round(float(np.mean([x["tracker_fps"] for x in items])), 2),
            "total_track_time_sec": round(float(sum(x["track_time_sec"] for x in items)), 2),
            "max_peak_gpu_alloc_gib": round(float(max(x["peak_gpu_alloc_gib"] for x in items)), 3),
        }

    grasper_sids = [s for s in sids if spec_map[s].target_class == 31]
    lhook_sids = [s for s in sids if spec_map[s].target_class == 32]
    dual_sids = [s for s in sids if spec_map[s].distractor_class >= 0]
    abs_sids = [s for s in sids if per_variant[variants[0]][s]["absence_fp_rate"] is not None]

    by_variant: Dict[str, Any] = {}
    per_surgery_table: Dict[str, Dict[str, Any]] = {sg: {} for sg in surgeries}
    for vname in variants:
        by_variant[vname] = {
            "overall": _agg_subset(vname, sids),
            "grasper_cls31": _agg_subset(vname, grasper_sids),
            "l_hook_cls32": _agg_subset(vname, lhook_sids),
            "dual_instrument": _agg_subset(vname, dual_sids),
            "absence_subset": _agg_subset(vname, abs_sids),
        }
        for sg in surgeries:
            sg_sids = [s for s in sids if spec_map[s].surgery_id == sg]
            per_surgery_table[sg][vname] = _agg_subset(vname, sg_sids)

    # Required paired comparisons (surgery-level primary + sequence-level secondary)
    comparisons = [
        ("T2_A5_sc_amg", "T0_official"),
        ("T2_A5_sc_amg", "T1_A4_abs_only"),
        ("T2_A5_sc_amg", "T3_A2b_adaptive_only"),
        ("T1_A4_abs_only", "T0_official"),
        ("T3_A2b_adaptive_only", "T0_official"),
    ]
    paired_stats: Dict[str, Any] = {}
    for va, vb in comparisons:
        if va not in per_variant or vb not in per_variant:
            continue
        key = f"{va}_vs_{vb}"
        seq_djf = [per_variant[va][s]["J_and_F"] - per_variant[vb][s]["J_and_F"] for s in sids]
        seq_dj = [per_variant[va][s]["J"] - per_variant[vb][s]["J"] for s in sids]
        seq_df = [per_variant[va][s]["F"] - per_variant[vb][s]["F"] for s in sids]
        seq_dd = [per_variant[va][s]["Dice"] - per_variant[vb][s]["Dice"] for s in sids]

        surg_djf = [
            per_surgery_table[sg][va]["seq_macro_JF"] - per_surgery_table[sg][vb]["seq_macro_JF"]
            for sg in surgeries
        ]
        surg_dj = [
            per_surgery_table[sg][va]["seq_macro_J"] - per_surgery_table[sg][vb]["seq_macro_J"]
            for sg in surgeries
        ]
        surg_df = [
            per_surgery_table[sg][va]["seq_macro_F"] - per_surgery_table[sg][vb]["seq_macro_F"]
            for sg in surgeries
        ]
        surg_dd = [
            per_surgery_table[sg][va]["seq_macro_Dice"] - per_surgery_table[sg][vb]["seq_macro_Dice"]
            for sg in surgeries
        ]
        surg_polluted = [
            (per_surgery_table[sg][va]["mean_mem_polluted_read_ratio"] or 0.0)
            - (per_surgery_table[sg][vb]["mean_mem_polluted_read_ratio"] or 0.0)
            for sg in surgeries
        ]

        m_s_jf, lo_s_jf, hi_s_jf = paired_bootstrap_ci(surg_djf, n_boot=10000, seed=42)
        m_s_j, lo_s_j, hi_s_j = paired_bootstrap_ci(surg_dj, n_boot=10000, seed=42)
        m_s_f, lo_s_f, hi_s_f = paired_bootstrap_ci(surg_df, n_boot=10000, seed=42)
        m_s_d, lo_s_d, hi_s_d = paired_bootstrap_ci(surg_dd, n_boot=10000, seed=42)
        m_q_jf, lo_q_jf, hi_q_jf = paired_bootstrap_ci(seq_djf, n_boot=10000, seed=42)
        m_pol, lo_pol, hi_pol = paired_bootstrap_ci(surg_polluted, n_boot=10000, seed=42)

        abs_diffs = [
            per_variant[va][s]["absence_fp_rate"] - per_variant[vb][s]["absence_fp_rate"]
            for s in abs_sids
        ]

        paired_stats[key] = {
            "surgery_level": {
                "num_surgeries": len(surgeries),
                "per_surgery_delta_JF": {sg: round(d, 4) for sg, d in zip(surgeries, surg_djf)},
                "delta_JF_mean": round(m_s_jf, 4),
                "delta_JF_ci95": [round(lo_s_jf, 4), round(hi_s_jf, 4)],
                "delta_J_mean": round(m_s_j, 4),
                "delta_J_ci95": [round(lo_s_j, 4), round(hi_s_j, 4)],
                "delta_F_mean": round(m_s_f, 4),
                "delta_F_ci95": [round(lo_s_f, 4), round(hi_s_f, 4)],
                "delta_Dice_mean": round(m_s_d, 4),
                "delta_Dice_ci95": [round(lo_s_d, 4), round(hi_s_d, 4)],
                "delta_polluted_read_mean": round(m_pol, 4),
                "delta_polluted_read_ci95": [round(lo_pol, 4), round(hi_pol, 4)],
                "surgery_wins_losses_ties": [
                    sum(1 for d in surg_djf if d > 1e-4),
                    sum(1 for d in surg_djf if d < -1e-4),
                    sum(1 for d in surg_djf if abs(d) <= 1e-4),
                ],
            },
            "sequence_level": {
                "num_sequences": len(sids),
                "delta_JF_mean": round(m_q_jf, 4),
                "delta_JF_ci95": [round(lo_q_jf, 4), round(hi_q_jf, 4)],
                "delta_J_mean": round(float(np.mean(seq_dj)), 4),
                "delta_F_mean": round(float(np.mean(seq_df)), 4),
                "delta_Dice_mean": round(float(np.mean(seq_dd)), 4),
                "seq_wins_losses_ties": [
                    sum(1 for d in seq_djf if d > 1e-4),
                    sum(1 for d in seq_djf if d < -1e-4),
                    sum(1 for d in seq_djf if abs(d) <= 1e-4),
                ],
            },
            "absence_subset_delta_absfp": {
                "num_sequences": len(abs_sids),
                "per_seq": {s: round(d, 4) for s, d in zip(abs_sids, abs_diffs)},
                "mean_delta": round(float(np.mean(abs_diffs)), 4) if abs_diffs else None,
            },
        }

    return {
        "by_variant": by_variant,
        "by_surgery": per_surgery_table,
        "paired_comparisons": paired_stats,
    }


def run_p3_worker(cfg_path: str, clip_idx: int, out_json: str) -> None:
    """Memory-safe isolated subprocess worker for 1 blind clip across T0-T3 (Protocol 3 text)."""
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p3_cfg = cfg["text_protocol_supplementary"]
    clip_info = p3_cfg["clips"][clip_idx]
    seq_id = clip_info["seq_id"]
    surgery_id = clip_info["surgery_id"]
    clip_dir = clip_info["source_path"]
    prompt = p3_cfg["prompt"]

    pil_images, _, _, _ = load_cholec_clip(clip_dir, target_class=31, distractor_class=-1)
    union_gts = load_cholec_union_masks(clip_dir, p3_cfg["target_classes"])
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
    print(f"[Blind P3] {seq_id} ({surgery_id}): cached {num_frames}f in {det_dt}s (peak={det_peak:.3f} GiB)", flush=True)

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

    out_per_v: Dict[str, Any] = {}
    for vname, vcfg in cfg["variants"].items():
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
            "surgery_id": surgery_id,
            "note": clip_info["note"],
            "variant": vname,
            "J": round(metrics["J"], 4),
            "F": round(metrics["F"], 4),
            "J_and_F": round(metrics["J_and_F"], 4),
            "Dice": round(metrics["Dice"], 4),
            "visible_JF": round(metrics["visible_JF"], 4) if not np.isnan(metrics["visible_JF"]) else None,
            "absence_fp_rate": round(metrics["absence_fp_rate"], 4)
            if metrics["absence_fp_rate"] is not None
            else None,
            "n_visible": metrics["n_visible"],
            "n_absence": metrics["n_absence"],
            "num_unique_tracks": len(unique_obj_ids),
            "det_cache_sec": det_dt,
            "track_time_sec": round(dt, 2),
            "track_fps": round(num_frames / max(dt, 1e-6), 2),
            "peak_gpu_alloc_gib": round(peak_alloc, 3),
        }
        out_per_v[vname] = res
        print(
            f"[Blind P3] {seq_id} {vname:20s}: J&F={res['J_and_F']:.4f} AbsFP={res['absence_fp_rate']} "
            f"tracks={res['num_unique_tracks']} trk_t={res['track_time_sec']}s VRAM={res['peak_gpu_alloc_gib']:.3f}GiB",
            flush=True,
        )

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_per_v, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="experiments/blind_test/configs/sc_amg_blind_cholecseg8k.yaml",
    )
    parser.add_argument(
        "--out",
        default="experiments/blind_test/results/sc_amg_blind_cholecseg8k.json",
    )
    parser.add_argument("--build-manifest-only", action="store_true")
    parser.add_argument("--run-protocol3", action="store_true")
    parser.add_argument("--protocol3-only", action="store_true")
    parser.add_argument("--p3-worker", nargs=2, metavar=("CLIP_IDX", "OUT_JSON"))
    args = parser.parse_args()

    if args.p3_worker:
        run_p3_worker(args.config, int(args.p3_worker[0]), args.p3_worker[1])
        return

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    audit = build_and_verify_blind_manifest(cfg)
    print(
        f"Verified blind manifest: {audit['total_blind_instrument_sequences']} instrument sequences "
        f"across {audit['instrument_bearing_surgeries']}/{len(audit['blind_surgeries'])} blind surgeries "
        f"(disjoint_verified={audit['disjoint_verified']}).",
        flush=True,
    )
    for sg, info in audit["by_surgery"].items():
        print(
            f"  {sg}: archive_clips={info['total_clips_in_archive']:2d}, "
            f"no_inst={info['clips_without_instruments']:2d}, "
            f"grasper={info['grasper_sequences']:2d}, l_hook={info['l_hook_sequences']:2d}",
            flush=True,
        )
    if args.build_manifest_only:
        return

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    specs = load_manifest(cfg["manifest_path"])
    variants = cfg["variants"]

    # Resume-safe incremental state
    per_variant: Dict[str, Dict[str, Dict[str, Any]]] = {v: {} for v in variants}
    model_load_sec = 0.0
    if os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            prev = json.load(f)
        prev_pv = prev.get("protocol_0_fixed_init", {}).get("per_variant", {})
        for v in variants:
            if v in prev_pv:
                per_variant[v] = dict(prev_pv[v])
        model_load_sec = prev.get("meta", {}).get("model_load_sec", 0.0)

    def _save_snapshot(p3_block=None):
        p0_summary = aggregate_blind_results(per_variant, specs) if per_variant[list(variants.keys())[0]] else {}
        blob: Dict[str, Any] = {
            "meta": {
                "experiment_name": cfg["experiment_name"],
                "frozen_from_commit": cfg["frozen_from_commit"],
                "git": get_git_info(),
                "env": get_env_info(),
                "checkpoint_path": cfg["checkpoint_path"],
                "checkpoint_sha256": cfg["checkpoint_sha256"],
                "config_path": args.config,
                "model_load_sec": model_load_sec,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "data_independence_audit": audit,
            "protocol_0_fixed_init": {
                "summary": p0_summary,
                "per_variant": per_variant,
            },
        }
        if p3_block is not None:
            blob["protocol_3_text_supplementary"] = p3_block
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(blob, f, indent=2, ensure_ascii=False)
        return p0_summary

    if not args.protocol3_only:
        # Group sequences by unique RGB clip path so ViT backbone runs ONCE per clip!
        clip_groups: List[Tuple[str, List[SequenceSpec]]] = []
        path_to_idx: Dict[str, int] = {}
        for sp in specs:
            key = os.path.normpath(sp.source_path)
            if key not in path_to_idx:
                path_to_idx[key] = len(clip_groups)
                clip_groups.append((sp.source_path, [sp]))
            else:
                clip_groups[path_to_idx[key]][1].append(sp)

        pending_groups = [
            (p, sps)
            for (p, sps) in clip_groups
            if any(sp.seq_id not in per_variant[v] for sp in sps for v in variants)
        ]
        if pending_groups:
            t_load0 = time.time()
            model = build_sam3_video_model(
                checkpoint_path=cfg["checkpoint_path"],
                load_from_HF=False,
                apply_temporal_disambiguation=True,
                device="cuda",
            )
            model_load_sec = round(time.time() - t_load0, 2)
            print(
                f"Model loaded in {model_load_sec}s. Processing {len(pending_groups)} unique RGB clips "
                f"({sum(len(g[1]) for g in pending_groups)} sequences x {len(variants)} frozen variants)...",
                flush=True,
            )

            for g_idx, (clip_path, sps) in enumerate(pending_groups, 1):
                pil_images, _, _, _ = load_sequence_data(sps[0])
                cached_feats, bb_sec, _, _ = extract_tracker_backbone_cache(model, pil_images)
                print(
                    f"\n[Clip {g_idx:02d}/{len(pending_groups)}] {clip_path} "
                    f"(surgery={sps[0].surgery_id}, targets={[s.target_name for s in sps]}, bb={bb_sec:.1f}s)",
                    flush=True,
                )
                for sp in sps:
                    _, gt_masks, dist_masks, _ = load_sequence_data(sp)
                    print(f"  -> {sp.seq_id} ({sp.target_name}, tags={sp.difficulty_tags})", flush=True)
                    for vname, vcfg in variants.items():
                        if sp.seq_id in per_variant[vname]:
                            continue
                        res = run_single_variant_protocol0(
                            model, sp, vcfg, pil_images, gt_masks, dist_masks, cached_feats
                        )
                        per_variant[vname][sp.seq_id] = res
                        print(
                            f"     {vname:20s}: J&F={res['J_and_F']:.4f} (J={res['J']:.4f}, F={res['F']:.4f}, "
                            f"AbsFP={res['absence_fp_rate']}, CleanRd={res['memory_purity']['clean_read_ratio']}, "
                            f"Sup={res['absence_suppressed_count']}, FPS={res['tracker_fps']})",
                            flush=True,
                        )
                del cached_feats, pil_images
                gc.collect()
                torch.cuda.empty_cache()
                _save_snapshot()

            del model
            torch.cuda.empty_cache()
            gc.collect()

    p3_block = None
    if args.run_protocol3:
        p3_clips = cfg["text_protocol_supplementary"]["clips"]
        tmp_dir = os.path.join(os.path.dirname(args.out), "_tmp_blind_p3")
        os.makedirs(tmp_dir, exist_ok=True)
        p3_per_variant: Dict[str, Dict[str, Any]] = {v: {} for v in variants}
        for idx, cinfo in enumerate(p3_clips):
            tmp_json = os.path.join(tmp_dir, f"{cinfo['seq_id']}.json")
            if not os.path.exists(tmp_json):
                cmd = [
                    sys.executable,
                    "-u",
                    os.path.abspath(__file__),
                    "--config",
                    args.config,
                    "--p3-worker",
                    str(idx),
                    tmp_json,
                ]
                subprocess.check_call(cmd, cwd=REPO_ROOT)
            with open(tmp_json, "r", encoding="utf-8") as f:
                per_v = json.load(f)
            for vname in variants:
                p3_per_variant[vname][cinfo["seq_id"]] = per_v[vname]

        p3_summary: Dict[str, Any] = {"by_variant": {}, "paired_comparisons": {}}
        c_sids = [c["seq_id"] for c in p3_clips]
        for vname in variants:
            items = [p3_per_variant[vname][s] for s in c_sids]
            abs_rates = [x["absence_fp_rate"] for x in items if x["absence_fp_rate"] is not None]
            p3_summary["by_variant"][vname] = {
                "num_surgeries": len(items),
                "macro_J": round(float(np.mean([x["J"] for x in items])), 4),
                "macro_F": round(float(np.mean([x["F"] for x in items])), 4),
                "macro_JF": round(float(np.mean([x["J_and_F"] for x in items])), 4),
                "macro_Dice": round(float(np.mean([x["Dice"] for x in items])), 4),
                "mean_absence_fp_rate": round(float(np.mean(abs_rates)), 4) if abs_rates else None,
                "num_absence_surgeries": len(abs_rates),
                "mean_track_fps": round(float(np.mean([x["track_fps"] for x in items])), 2),
                "max_peak_gpu_alloc_gib": round(float(max(x["peak_gpu_alloc_gib"] for x in items)), 3),
            }
        for va, vb in [
            ("T2_A5_sc_amg", "T0_official"),
            ("T2_A5_sc_amg", "T1_A4_abs_only"),
            ("T2_A5_sc_amg", "T3_A2b_adaptive_only"),
            ("T1_A4_abs_only", "T0_official"),
        ]:
            diffs = [p3_per_variant[va][s]["J_and_F"] - p3_per_variant[vb][s]["J_and_F"] for s in c_sids]
            m, lo, hi = paired_bootstrap_ci(diffs, n_boot=10000, seed=42)
            p3_summary["paired_comparisons"][f"{va}_vs_{vb}"] = {
                "delta_JF_mean": round(m, 4),
                "delta_JF_ci95": [round(lo, 4), round(hi, 4)],
                "per_surgery": {p3_per_variant[va][s]["surgery_id"]: round(d, 4) for s, d in zip(c_sids, diffs)},
            }
        p3_block = {"summary": p3_summary, "per_variant": p3_per_variant}

    p0_summary = _save_snapshot(p3_block=p3_block)

    print("\n================ BLIND TEST PROTOCOL 0 SUMMARY ================", flush=True)
    for vname, s in p0_summary["by_variant"].items():
        ov = s["overall"]
        print(
            f"{vname:20s} | Seq J&F={ov['seq_macro_JF']:.4f} | Surg J&F={ov['surgery_macro_JF']:.4f} "
            f"(J={ov['surgery_macro_J']:.4f}, F={ov['surgery_macro_F']:.4f}, Dice={ov['surgery_macro_Dice']:.4f}) "
            f"| AbsFP={ov['mean_absence_fp_rate']} | PolRd={ov['mean_mem_polluted_read_ratio']} "
            f"| ReEntryJ1={ov['mean_reentry_j1']} | Sup={ov['total_absence_suppressed']} | FPS={ov['mean_tracker_fps']}",
            flush=True,
        )
    print("\n================ SURGERY-PAIRED BOOTSTRAP (95% CI) ================", flush=True)
    for k, st in p0_summary["paired_comparisons"].items():
        sl = st["surgery_level"]
        ql = st["sequence_level"]
        print(
            f"{k:38s} | Surg dJF={sl['delta_JF_mean']:+.4f} {sl['delta_JF_ci95']} W/L/T={sl['surgery_wins_losses_ties']} "
            f"| Seq dJF={ql['delta_JF_mean']:+.4f} {ql['delta_JF_ci95']} W/L/T={ql['seq_wins_losses_ties']}",
            flush=True,
        )
    if p3_block:
        print("\n================ BLIND TEST PROTOCOL 3 (TEXT SUPPLEMENTARY, 9 SURGERIES) ================", flush=True)
        for vname, s in p3_block["summary"]["by_variant"].items():
            print(
                f"{vname:20s} | Macro J&F={s['macro_JF']:.4f} (J={s['macro_J']:.4f}, F={s['macro_F']:.4f}, "
                f"Dice={s['macro_Dice']:.4f}) | AbsFP={s['mean_absence_fp_rate']} | trkFPS={s['mean_track_fps']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
