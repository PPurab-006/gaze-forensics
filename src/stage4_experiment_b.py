"""Stage 4 Experiment B: Causal patch occlusion across Cartella and de Winter (PROTOCOL.md §B.1-B.4)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter

from src.detectors import load_detector
from src.detectors.base import safe_logit, safe_sigmoid, sliding_window_starts
from src.detectors.imlvit_wrapper import _linear_blend_weights_1d
from src.exp_a_metrics import (
    CB_GRID_SIZE,
    SeparableGaussianBank,
    build_cluster_cb_histograms,
    resample_grid_to_image,
    smooth_map_cv2,
)
from src.exp_b_occlusion import (
    OCCLUSION_SIGMA_FRAC,
    RANDOM_K,
    apply_feathered_occlusion,
    make_random_blob_field,
    select_top_q_mask,
)
from src.stage2b_frozen_benchmarks import _vectorized_weighted_auroc_ap

BOOTSTRAP_B = 10_000
BOOTSTRAP_SEED = 42
DETECTORS = ("npr", "safe", "imlvit", "trufor", "ufd")
ATTR_ROOT = Path("outputs/cache/attributions")
EXP_A_DIR = Path("outputs/experiment_a")
OUT_DIR = Path("outputs/experiment_b")
CKPT_DIR = OUT_DIR / "checkpoints"
FIG_DIR = OUT_DIR / "figures"

PRIMARY_QS = (0.10, 0.20)
SHARP_DIAG_DETS = ("npr", "safe")


def _configure_determinism(det_name: str) -> None:
    """Disable TF32 only for batched CNNs (NPR/SAFE); preserve Stage 2B defaults for TruFor."""
    if det_name in ("npr", "safe"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True


def _load_regime_inputs(regime: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[Any, np.ndarray]]:
    """Load metadata, filtered fixations, and exact LOCO 128x128 Centre Bias grids."""
    if regime == "cartella":
        df = pd.read_parquet(EXP_A_DIR / "cartella_exp_a.parquet")
        fix_df = pd.read_parquet("data/processed/cartella/fixations.parquet")
        fix_f = fix_df[fix_df["is_ge_50ms"]]
        cluster_col = "scene_id"
    elif regime == "dewinter":
        df = pd.read_parquet(EXP_A_DIR / "dewinter_exp_a.parquet")
        fix_df = pd.read_parquet("data/processed/dewinter/fixations.parquet")
        fix_f = fix_df[fix_df["is_ge_100ms"]]
        cluster_col = "pair_id"
    else:
        raise ValueError(f"Unknown regime: {regime}")

    cb_sigmas = df["cb_sigma"].unique()
    if len(cb_sigmas) != 1:
        raise ValueError(f"Expected uniform cb_sigma in {regime}, got {cb_sigmas}")
    cb_sig = float(cb_sigmas[0])

    hists = build_cluster_cb_histograms(df, fix_f, cluster_col, grid_size=CB_GRID_SIZE)
    h_all = np.sum(list(hists.values()), axis=0)
    sig_grid = cb_sig * float(CB_GRID_SIZE)
    g_all = gaussian_filter(h_all, sigma=sig_grid, mode="reflect")
    cb_grids = {
        c: np.maximum(g_all - gaussian_filter(ch, sigma=sig_grid, mode="reflect"), 0.0)
        for c, ch in hists.items()
    }
    return df, fix_f, cb_grids


def _build_pooled_fix_coords(fix_f: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Map image_uid -> (y_int, x_int) arrays over filtered fixations."""
    return {
        str(uid): (
            grp["y_int"].to_numpy(dtype=np.int64),
            grp["x_int"].to_numpy(dtype=np.int64),
        )
        for uid, grp in fix_f.groupby("image_uid", sort=False)
    }


def _load_mask_bool(mask_path: str) -> np.ndarray:
    """Load Cartella binary ground-truth edit mask as bool [H, W]."""
    with Image.open(mask_path) as m:
        arr = np.asarray(m.convert("L"))
    return arr > 127


def _image_masks_for_row(
    row: Any,
    gaze_map: np.ndarray,
    cb_map: np.ndarray,
    model_raw_attr: np.ndarray,
    budgets: list[tuple[str, int, np.ndarray | None]],
) -> list[tuple[str, str, int, np.ndarray]]:
    """Build exact deterministic occlusion masks (budget_tag, cond_name, area_px, mask_bool)."""
    h, w, diag = int(row.height), int(row.width), float(row.diagonal)
    uid = str(row.image_uid)
    out: list[tuple[str, str, int, np.ndarray]] = []
    # Precompute the K random fields once per image across budgets
    rand_fields = [make_random_blob_field(h, w, diag, uid, k) for k in range(RANDOM_K)]
    for b_tag, k_pix, gt_mask in budgets:
        out.append((b_tag, "gaze", k_pix, select_top_q_mask(gaze_map, k_pix)))
        out.append((b_tag, "model", k_pix, select_top_q_mask(model_raw_attr, k_pix)))
        out.append((b_tag, "cb", k_pix, select_top_q_mask(cb_map, k_pix)))
        if gt_mask is not None:
            out.append((b_tag, "gt", k_pix, gt_mask))
        for k_idx, rf in enumerate(rand_fields):
            out.append((b_tag, f"random_{k_idx}", k_pix, select_top_q_mask(rf, k_pix)))
    return out


def _score_images_npr_safe(
    det_name: str,
    det: Any,
    images_u8: list[np.ndarray],
    batch_size: int = 16,
) -> list[tuple[float, float]]:
    """Exact-parity batched scoring for NPR and SAFE on identically shaped RGB arrays."""
    h, w = images_u8[0].shape[:2]
    h_e, w_e = h - (h % 2), w - (w % 2)
    eff_batch = max(1, min(batch_size, 4_000_000 // max(1, h_e * w_e)))
    normalize_im = det_name == "npr"
    two_class = det_name == "safe"

    logits_all: list[float] = []
    for i in range(0, len(images_u8), eff_batch):
        chunk = images_u8[i : i + eff_batch]
        tens = []
        for im in chunk:
            t = det.to_tensor(Image.fromarray(im))
            if normalize_im:
                t = det.norm(t)
            tens.append(t[:, :h_e, :w_e])
        batch = torch.stack(tens).to(det.device)
        with torch.inference_mode():
            out = det.model(batch)
            b_logits = (out[:, 1] - out[:, 0]) if two_class else out.squeeze(-1)
            logits_all.extend(float(v) for v in b_logits.detach().float().cpu().tolist())
        del batch, out, b_logits

    return [(z, safe_sigmoid(z)) for z in logits_all]


def _score_images_ufd(
    det: Any,
    raw_u8: np.ndarray,
    occ_list_u8: list[np.ndarray],
) -> tuple[tuple[float, float], list[tuple[float, float]]]:
    """Exact-parity UFD scoring reusing unmodified 224x224 clean tile logits."""
    h, w = raw_u8.shape[:2]
    pad_h = max(0, det.tile_size - h)
    pad_w = max(0, det.tile_size - w)
    h_eff = h + pad_h
    w_eff = w + pad_w
    ys = sliding_window_starts(h_eff, det.tile_size, det.tile_stride)
    xs = sliding_window_starts(w_eff, det.tile_size, det.tile_stride)
    coords = [(y0, x0) for y0 in ys for x0 in xs]
    n_tiles = len(coords)

    def _prep_tiles(im_u8: np.ndarray) -> torch.Tensor:
        ten = det.normalize(det.to_tensor(Image.fromarray(im_u8)))
        if pad_h > 0 or pad_w > 0:
            ten = F.pad(ten, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
        return torch.stack([ten[:, y0 : y0 + det.tile_size, x0 : x0 + det.tile_size] for y0, x0 in coords])

    raw_tiles = _prep_tiles(raw_u8)
    clean_tile_logits: list[float] = []
    for i in range(0, n_tiles, det.tile_batch_size):
        b_logits = det._tile_batch_forward_only(raw_tiles[i : i + det.tile_batch_size].to(det.device))
        clean_tile_logits.extend(float(v) for v in b_logits)
    clean_arr = np.asarray(clean_tile_logits, dtype=np.float64)
    clean_z = float(clean_arr.mean())
    clean_pair = (clean_z, safe_sigmoid(clean_z))

    # Gather only changed tiles across all occluded images, score in large batches
    changed_tensors: list[torch.Tensor] = []
    changed_targets: list[tuple[int, int]] = []  # (occ_idx, tile_idx)
    occ_tile_logits = [clean_arr.copy() for _ in occ_list_u8]

    for occ_idx, occ_u8 in enumerate(occ_list_u8):
        diff_mask = np.any(occ_u8 != raw_u8, axis=2)
        if not np.any(diff_mask):
            continue
        # Only tensorize changed tiles
        ten_occ = det.normalize(det.to_tensor(Image.fromarray(occ_u8)))
        if pad_h > 0 or pad_w > 0:
            ten_occ = F.pad(ten_occ, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
        for t_idx, (y0, x0) in enumerate(coords):
            y1 = min(h, y0 + det.tile_size)
            x1 = min(w, x0 + det.tile_size)
            if y0 < h and x0 < w and np.any(diff_mask[y0:y1, x0:x1]):
                changed_tensors.append(ten_occ[:, y0 : y0 + det.tile_size, x0 : x0 + det.tile_size])
                changed_targets.append((occ_idx, t_idx))

    if changed_tensors:
        stacked = torch.stack(changed_tensors)
        for i in range(0, len(stacked), det.tile_batch_size):
            batch = stacked[i : i + det.tile_batch_size].to(det.device)
            b_logits = det._tile_batch_forward_only(batch)
            for (occ_idx, t_idx), val in zip(changed_targets[i : i + det.tile_batch_size], b_logits):
                occ_tile_logits[occ_idx][t_idx] = float(val)
            del batch

    occ_pairs: list[tuple[float, float]] = []
    for arr in occ_tile_logits:
        z = float(arr.mean())
        occ_pairs.append((z, safe_sigmoid(z)))
    return clean_pair, occ_pairs


def _score_images_imlvit(
    det: Any,
    raw_u8: np.ndarray,
    occ_list_u8: list[np.ndarray],
) -> tuple[tuple[float, float], list[tuple[float, float]]]:
    """Exact-parity IML-ViT scoring reusing unmodified 1024x1024 clean tiles."""
    h, w = raw_u8.shape[:2]

    def _agg_prob_map(prob_map: np.ndarray) -> tuple[float, float]:
        k_top = max(1, int(math.ceil(0.01 * prob_map.size)))
        top1p = float(np.mean(np.partition(prob_map.ravel(), -k_top)[-k_top:]))
        return safe_logit(top1p), top1p

    raw_ten = det.norm(det.to_tensor(Image.fromarray(raw_u8)))
    if h <= det.input_size and w <= det.input_size:
        clean_prob_map = det._forward_tile_prob(raw_ten)
        clean_pair = _agg_prob_map(clean_prob_map)
        occ_pairs: list[tuple[float, float]] = []
        for occ_u8 in occ_list_u8:
            if not np.any(occ_u8 != raw_u8):
                occ_pairs.append(clean_pair)
            else:
                ten_o = det.norm(det.to_tensor(Image.fromarray(occ_u8)))
                occ_pairs.append(_agg_prob_map(det._forward_tile_prob(ten_o)))
        return clean_pair, occ_pairs

    ys = sliding_window_starts(h, det.input_size, max_stride=1023)
    xs = sliding_window_starts(w, det.input_size, max_stride=1023)
    ov_y = (ys[0] + det.input_size - ys[1]) if len(ys) > 1 else 0
    ov_x = (xs[0] + det.input_size - xs[1]) if len(xs) > 1 else 0

    tile_specs: list[tuple[int, int, int, int, np.ndarray]] = []
    clean_tile_probs: list[np.ndarray] = []
    for yi, y0 in enumerate(ys):
        th = min(det.input_size, h - y0)
        wy = _linear_blend_weights_1d(th, yi > 0, yi < len(ys) - 1, ov_y)
        for xi, x0 in enumerate(xs):
            tw = min(det.input_size, w - x0)
            wx = _linear_blend_weights_1d(tw, xi > 0, xi < len(xs) - 1, ov_x)
            w2d = np.outer(wy, wx)
            tile_specs.append((y0, x0, th, tw, w2d))
            clean_tile_probs.append(det._forward_tile_prob(raw_ten[:, y0 : y0 + th, x0 : x0 + tw]))

    def _stitch(tile_probs: list[np.ndarray]) -> tuple[float, float]:
        acc = np.zeros((h, w), dtype=np.float64)
        w_acc = np.zeros((h, w), dtype=np.float64)
        for (y0, x0, th, tw, w2d), tp in zip(tile_specs, tile_probs):
            acc[y0 : y0 + th, x0 : x0 + tw] += tp * w2d
            w_acc[y0 : y0 + th, x0 : x0 + tw] += w2d
        pmap = (acc / np.maximum(w_acc, 1e-8)).astype(np.float32)
        return _agg_prob_map(pmap)

    clean_pair = _stitch(clean_tile_probs)
    occ_pairs = []
    for occ_u8 in occ_list_u8:
        diff_mask = np.any(occ_u8 != raw_u8, axis=2)
        if not np.any(diff_mask):
            occ_pairs.append(clean_pair)
            continue
        ten_o = det.norm(det.to_tensor(Image.fromarray(occ_u8)))
        t_probs: list[np.ndarray] = []
        for idx, (y0, x0, th, tw, _) in enumerate(tile_specs):
            if np.any(diff_mask[y0 : y0 + th, x0 : x0 + tw]):
                t_probs.append(det._forward_tile_prob(ten_o[:, y0 : y0 + th, x0 : x0 + tw]))
            else:
                t_probs.append(clean_tile_probs[idx])
        occ_pairs.append(_stitch(t_probs))
    return clean_pair, occ_pairs


def _score_images_trufor(
    det: Any,
    raw_u8: np.ndarray,
    occ_list_u8: list[np.ndarray],
) -> tuple[tuple[float, float], list[tuple[float, float]]]:
    """FP32 sequential scoring for TruFor."""
    c_out = det.predict_score_only(Image.fromarray(raw_u8))
    clean_pair = (float(c_out.logit), float(c_out.prob))
    occ_pairs = []
    for occ_u8 in occ_list_u8:
        o_out = det.predict_score_only(Image.fromarray(occ_u8))
        occ_pairs.append((float(o_out.logit), float(o_out.prob)))
    return clean_pair, occ_pairs


def _default_precision_for_detector(det_name: str) -> str:
    return "fp16" if det_name in ("imlvit", "ufd") else "fp32"


def run_occlusion_inference(
    phase: str,
    regime: str,
    det_name: str,
    precision_mode: str = "auto",
) -> Path:
    """Execute resumable per-image occlusion scoring and save atomic parquet checkpoint."""
    _configure_determinism(det_name)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = CKPT_DIR / f"{phase}__{regime}__{det_name}.parquet"
    jsonl_path = CKPT_DIR / f"{phase}__{regime}__{det_name}.jsonl"

    df, fix_f, cb_grids = _load_regime_inputs(regime)
    fix_by_img = _build_pooled_fix_coords(fix_f)

    if phase == "primary":
        sub_df = df.copy()
        fill_modes = ["blur"]
        budgets_cfg = "primary"  # 0.10, 0.20, plus GT_area on masked Cartella
    elif phase == "mean_sens":
        sub_df = df[df["fold"] == 0].copy().reset_index(drop=True)
        fill_modes = ["mean"]
        budgets_cfg = "q20_only"
    elif phase == "sharp_border":
        sub_df = df[df["fold"] == 0].copy().reset_index(drop=True)
        fill_modes = ["blur", "mean", "sharp_mean"]
        budgets_cfg = "q20_only"
    else:
        raise ValueError(f"Unknown phase: {phase}")

    use_fp16 = (
        _default_precision_for_detector(det_name) == "fp16"
        if precision_mode == "auto"
        else precision_mode == "fp16"
    )
    tbs = 32 if (det_name == "ufd" and use_fp16) else 8

    # Resume existing per-image records if any
    done_uids: set[str] = set()
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_uids.add(str(rec["image_uid"]))

    if parquet_path.exists() and len(done_uids) >= len(sub_df):
        print(f"  [SKIP] Already completed {parquet_path} ({len(done_uids)} images)", flush=True)
        return parquet_path

    det = load_detector(det_name, device="cuda", use_fp16=use_fp16)
    if det_name == "ufd":
        det.tile_batch_size = tbs
    bank = SeparableGaussianBank()

    print(
        f"\n=== EXP B [{phase}] regime={regime} det={det_name} fp16={use_fp16} "
        f"n_imgs={len(sub_df)} resume={len(done_uids)} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    cb_cache: dict[tuple[Any, int, int], np.ndarray] = {}
    cluster_col = "scene_id" if regime == "cartella" else "pair_id"

    with jsonl_path.open("a", encoding="utf-8") as fout:
        for idx, row in enumerate(sub_df.itertuples(index=False)):
            uid = str(row.image_uid)
            if uid in done_uids:
                continue

            with Image.open(row.image_path) as pil_im:
                raw_u8 = np.asarray(pil_im.convert("RGB"))
            h, w = raw_u8.shape[:2]
            diag = float(row.diagonal)
            if h != int(row.height) or w != int(row.width):
                raise RuntimeError(f"Dimension mismatch on {uid}: img=({h},{w}) vs row=({row.height},{row.width})")

            ys, xs = fix_by_img[uid]
            gaze_map = bank.blur_impulses(h, w, ys, xs, float(row.human_sigma_frac) * diag)

            clust = getattr(row, cluster_col)
            cb_key = (clust, h, w)
            if cb_key not in cb_cache:
                cb_cache[cb_key] = resample_grid_to_image(cb_grids[clust], h, w)
            cb_map = cb_cache[cb_key]

            raw_attr = np.load(ATTR_ROOT / regime / det_name / f"{uid}.npz")["attr"].astype(np.float32)

            budgets: list[tuple[str, int, np.ndarray | None]] = []
            if budgets_cfg == "primary":
                for q in PRIMARY_QS:
                    budgets.append((f"q{int(round(q * 100))}", int(round(q * h * w)), None))
                mpath = getattr(row, "mask_path", "")
                if isinstance(mpath, str) and mpath != "":
                    gt_mask = _load_mask_bool(mpath)
                    k_gt = int(gt_mask.sum())
                    if k_gt != int(row.mask_area_px):
                        raise RuntimeError(f"GT mask area mismatch on {uid}: {k_gt} vs {row.mask_area_px}")
                    budgets.append(("gt_area", k_gt, gt_mask))
            else:
                budgets.append(("q20", int(round(0.20 * h * w)), None))

            mask_specs = _image_masks_for_row(row, gaze_map, cb_map, raw_attr, budgets)
            blurred_f32 = smooth_map_cv2(raw_u8.astype(np.float32), OCCLUSION_SIGMA_FRAC * diag) if "blur" in fill_modes else None

            occ_imgs_u8: list[np.ndarray] = []
            occ_meta: list[tuple[str, str, str, int]] = []  # (fill_mode, budget_tag, cond_name, area_px)
            for fm in fill_modes:
                for b_tag, cond_name, k_pix, m_bin in mask_specs:
                    occ_imgs_u8.append(
                        apply_feathered_occlusion(
                            raw_u8,
                            m_bin,
                            diag,
                            fill_mode=fm,
                            blurred_img_f32=blurred_f32 if fm == "blur" else None,
                        )
                    )
                    occ_meta.append((fm, b_tag, cond_name, k_pix))

            if det_name in ("npr", "safe"):
                all_scores = _score_images_npr_safe(det_name, det, [raw_u8] + occ_imgs_u8, batch_size=16)
                clean_z, clean_p = all_scores[0]
                occ_scores = all_scores[1:]
            elif det_name == "ufd":
                (clean_z, clean_p), occ_scores = _score_images_ufd(det, raw_u8, occ_imgs_u8)
            elif det_name == "imlvit":
                (clean_z, clean_p), occ_scores = _score_images_imlvit(det, raw_u8, occ_imgs_u8)
            elif det_name == "trufor":
                (clean_z, clean_p), occ_scores = _score_images_trufor(det, raw_u8, occ_imgs_u8)
            else:
                raise ValueError(f"Unknown detector: {det_name}")

            # Parity check against clean Stage 2B logit for FP32 detectors (0.5% / 0.25 tolerance for TF32 vs strict IEEE FP32)
            stage2b_z = float(getattr(row, f"{det_name}_logit"))
            if not use_fp16 and abs(clean_z - stage2b_z) > max(0.25, 0.005 * abs(stage2b_z)):
                raise RuntimeError(
                    f"Clean FP32 drift on {regime}/{det_name}/{uid}: got {clean_z} vs cached {stage2b_z}"
                )

            rec = {
                "image_uid": uid,
                "clean_logit": clean_z,
                "clean_prob": clean_p,
                "stage2b_logit": stage2b_z,
                "use_fp16": use_fp16,
                "records": [
                    {
                        "fill_mode": fm,
                        "budget": b_tag,
                        "condition": cond_name,
                        "area_px": int(k_pix),
                        "occ_logit": float(oz),
                        "occ_prob": float(op),
                    }
                    for (fm, b_tag, cond_name, k_pix), (oz, op) in zip(occ_meta, occ_scores)
                ],
            }
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            done_uids.add(uid)

            del raw_u8, gaze_map, raw_attr, mask_specs, occ_imgs_u8, blurred_f32, occ_scores, rec
            if (idx + 1) % 20 == 0 or (idx + 1) == len(sub_df):
                gc.collect()
                torch.cuda.empty_cache()
                elapsed = time.perf_counter() - t0
                print(
                    f"  [{phase}/{regime}/{det_name}] {len(done_uids)}/{len(sub_df)} imgs | "
                    f"{elapsed:.1f}s elapsed",
                    flush=True,
                )

    del det
    gc.collect()
    torch.cuda.empty_cache()

    # Convert JSONL to flat normalized parquet atomically
    rows_flat: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            uid = str(r["image_uid"])
            cz = float(r["clean_logit"])
            cp = float(r["clean_prob"])
            for item in r["records"]:
                rows_flat.append(
                    {
                        "image_uid": uid,
                        "detector": det_name,
                        "fill_mode": item["fill_mode"],
                        "budget": item["budget"],
                        "condition": item["condition"],
                        "area_px": int(item["area_px"]),
                        "clean_logit": cz,
                        "clean_prob": cp,
                        "occ_logit": float(item["occ_logit"]),
                        "occ_prob": float(item["occ_prob"]),
                    }
                )
    out_df = pd.DataFrame(rows_flat)
    tmp_path = parquet_path.with_suffix(".parquet.tmp")
    out_df.to_parquet(tmp_path, index=False)
    tmp_path.replace(parquet_path)
    print(f"  [SAVED] {parquet_path} ({len(out_df)} rows)", flush=True)
    return parquet_path


def _load_wide_condition_table(
    meta_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    fill_mode: str,
    budget: str,
) -> pd.DataFrame:
    """Pivot raw occlusion rows to per-image table with Gaze/Model/CB/(GT)/Random(avg K=10)."""
    sub = raw_df[(raw_df["fill_mode"] == fill_mode) & (raw_df["budget"] == budget)].copy()
    if sub.empty:
        return pd.DataFrame()

    # Map random_0..9 mean per image
    rand_sub = sub[sub["condition"].str.startswith("random_")]
    rand_mean = (
        rand_sub.groupby("image_uid", sort=False)[["occ_logit", "occ_prob"]]
        .mean()
        .rename(columns={"occ_logit": "occ_logit_random", "occ_prob": "occ_prob_random"})
        .reset_index()
    )

    clean_tbl = sub.groupby("image_uid", sort=False)[["clean_logit", "clean_prob"]].first().reset_index()
    piv = clean_tbl.merge(rand_mean, on="image_uid", how="left")

    for cond in ("gaze", "model", "cb", "gt"):
        csub = sub[sub["condition"] == cond][["image_uid", "occ_logit", "occ_prob"]].rename(
            columns={"occ_logit": f"occ_logit_{cond}", "occ_prob": f"occ_prob_{cond}"}
        )
        if not csub.empty:
            piv = piv.merge(csub, on="image_uid", how="left")

    merged = meta_df.merge(piv, on="image_uid", how="inner").reset_index(drop=True)
    s_i = np.where(merged["label"].to_numpy(dtype=np.int64) == 1, 1.0, -1.0)
    avail_conds = [c for c in ("gaze", "model", "cb", "gt", "random") if f"occ_logit_{c}" in merged.columns]
    for c in avail_conds:
        dz = merged["clean_logit"].to_numpy(dtype=np.float64) - merged[f"occ_logit_{c}"].to_numpy(dtype=np.float64)
        dp = merged["clean_prob"].to_numpy(dtype=np.float64) - merged[f"occ_prob_{c}"].to_numpy(dtype=np.float64)
        merged[f"dz_{c}"] = dz
        merged[f"dy_dir_{c}"] = s_i * dz
        merged[f"dp_dir_{c}"] = s_i * dp
    return merged


def _cluster_boot_mean_and_contrasts(
    df: pd.DataFrame,
    cluster_col: str,
    conds: list[str],
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute paired cluster bootstrap for per-condition dy_dir, dp_dir, dz_real/fake, and contrasts."""
    clusters = df[cluster_col].to_numpy()
    uniq, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq)
    rng = np.random.default_rng(seed)
    boot_mat = rng.integers(0, n_c, size=(n_boot, n_c))

    cnt_per_c = np.array([np.sum(inv == c) for c in range(n_c)], dtype=np.float64)
    boot_tot = cnt_per_c[boot_mat].sum(axis=1)

    def _boot_col_mean(vals: np.ndarray) -> tuple[float, list[float], np.ndarray]:
        c_sums = np.array([vals[inv == c].sum() for c in range(n_c)], dtype=np.float64)
        boot = c_sums[boot_mat].sum(axis=1) / boot_tot
        pt = float(vals.mean())
        return pt, [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)], boot

    y_arr = df["label"].to_numpy(dtype=np.int64)
    fake_m = y_arr == 1
    real_m = y_arr == 0

    cond_res: dict[str, Any] = {}
    dy_boots: dict[str, tuple[float, np.ndarray]] = {}
    for c in conds:
        pt_dy, ci_dy, b_dy = _boot_col_mean(df[f"dy_dir_{c}"].to_numpy(dtype=np.float64))
        pt_dp, ci_dp, _ = _boot_col_mean(df[f"dp_dir_{c}"].to_numpy(dtype=np.float64))
        dy_boots[c] = (pt_dy, b_dy)
        dz_all = df[f"dz_{c}"].to_numpy(dtype=np.float64)
        cond_res[c] = {
            "dy_dir": {"point": round(pt_dy, 4), "ci95": ci_dy},
            "dp_dir": {"point": round(pt_dp, 4), "ci95": ci_dp},
            "dz_real_mean": round(float(dz_all[real_m].mean()), 4) if np.any(real_m) else None,
            "dz_fake_mean": round(float(dz_all[fake_m].mean()), 4) if np.any(fake_m) else None,
        }

    # Paired contrasts
    contrast_pairs = [("gaze", "random"), ("model", "random"), ("gaze", "cb"), ("model", "cb"), ("gaze", "model")]
    if "gt" in conds:
        contrast_pairs.extend([("gt", "random"), ("gt", "gaze"), ("gt", "model"), ("gt", "cb")])

    contrasts: dict[str, Any] = {}
    for a, b in contrast_pairs:
        if a in dy_boots and b in dy_boots:
            diff_pt = dy_boots[a][0] - dy_boots[b][0]
            diff_b = dy_boots[a][1] - dy_boots[b][1]
            contrasts[f"{a}_minus_{b}"] = {
                "point": round(float(diff_pt), 4),
                "ci95": [round(float(np.percentile(diff_b, 2.5)), 4), round(float(np.percentile(diff_b, 97.5)), 4)],
            }

    # AUROC degradation (clean - occ) when both labels exist
    auroc_res: dict[str, Any] = {}
    if np.any(fake_m) and np.any(real_m):
        clust_counts = np.zeros((n_boot, n_c), dtype=np.int32)
        np.add.at(clust_counts, (np.arange(n_boot)[:, None], boot_mat), 1)
        sample_weights = clust_counts[:, inv]

        clean_z = df["clean_logit"].to_numpy(dtype=np.float64)
        pt_clean, boot_clean = _auroc_point_and_boot(y_arr, clean_z, sample_weights)
        auroc_res["clean"] = {
            "point": round(pt_clean, 4),
            "ci95": [round(float(np.nanpercentile(boot_clean, 2.5)), 4), round(float(np.nanpercentile(boot_clean, 97.5)), 4)],
        }
        delta_boots: dict[str, tuple[float, np.ndarray]] = {}
        for c in conds:
            occ_z = df[f"occ_logit_{c}"].to_numpy(dtype=np.float64)
            pt_occ, boot_occ = _auroc_point_and_boot(y_arr, occ_z, sample_weights)
            d_pt = pt_clean - pt_occ
            d_b = boot_clean - boot_occ
            delta_boots[c] = (d_pt, d_b)
            auroc_res[c] = {
                "occ_auroc": round(pt_occ, 4),
                "delta_auroc": {
                    "point": round(float(d_pt), 4),
                    "ci95": [round(float(np.nanpercentile(d_b, 2.5)), 4), round(float(np.nanpercentile(d_b, 97.5)), 4)],
                },
            }
        for a, b in [("gaze", "random"), ("model", "random"), ("gaze", "model")]:
            if a in delta_boots and b in delta_boots:
                da_b = delta_boots[a][1] - delta_boots[b][1]
                auroc_res[f"delta_auroc_{a}_minus_{b}"] = {
                    "point": round(float(delta_boots[a][0] - delta_boots[b][0]), 4),
                    "ci95": [round(float(np.nanpercentile(da_b, 2.5)), 4), round(float(np.nanpercentile(da_b, 97.5)), 4)],
                }

    return {
        "n_images": int(len(df)),
        "n_clusters": int(n_c),
        "conditions": cond_res,
        "dy_dir_contrasts": contrasts,
        "auroc_degradation": auroc_res,
    }


def _auroc_point_and_boot(
    y_true: np.ndarray,
    scores: np.ndarray,
    sample_weights: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Compute exact tie-aware point AUROC (unit weights) and bootstrap AUROC vector."""
    pt_arr, _ = _vectorized_weighted_auroc_ap(y_true, scores, np.ones((1, len(y_true)), dtype=np.int32))
    boot_arr, _ = _vectorized_weighted_auroc_ap(y_true, scores, sample_weights)
    return float(pt_arr[0]), boot_arr


def _dewinter_2afc_degradation(
    wide_df: pd.DataFrame,
    conds: list[str],
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute pair-level 2AFC accuracy clean vs occluded + 10k pair-cluster bootstrap CIs."""
    p_rows = []
    for pid, grp in wide_df.groupby("pair_id", sort=False):
        ai = grp[grp["label"] == 1].iloc[0]
        rl = grp[grp["label"] == 0].iloc[0]
        rec: dict[str, Any] = {"pair_id": pid}
        clean_diff = float(ai["clean_logit"] - rl["clean_logit"])
        rec["clean_acc"] = 1.0 if clean_diff > 0 else (0.5 if clean_diff == 0 else 0.0)
        for c in conds:
            diff_c = float(ai[f"occ_logit_{c}"] - rl[f"occ_logit_{c}"])
            rec[f"occ_acc_{c}"] = 1.0 if diff_c > 0 else (0.5 if diff_c == 0 else 0.0)
        p_rows.append(rec)

    pdf = pd.DataFrame(p_rows)
    n_p = len(pdf)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_p, size=(n_boot, n_p))
    clean_v = pdf["clean_acc"].to_numpy(dtype=np.float64)
    clean_pt = float(clean_v.mean())
    clean_b = clean_v[idx].mean(axis=1)

    out: dict[str, Any] = {"n_pairs": int(n_p), "clean_2afc": round(clean_pt, 4)}
    d_boots: dict[str, tuple[float, np.ndarray]] = {}
    for c in conds:
        occ_v = pdf[f"occ_acc_{c}"].to_numpy(dtype=np.float64)
        occ_pt = float(occ_v.mean())
        occ_b = occ_v[idx].mean(axis=1)
        d_pt = clean_pt - occ_pt
        d_b = clean_b - occ_b
        d_boots[c] = (d_pt, d_b)
        out[c] = {
            "occ_2afc": round(occ_pt, 4),
            "delta_2afc": {
                "point": round(float(d_pt), 4),
                "ci95": [round(float(np.percentile(d_b, 2.5)), 4), round(float(np.percentile(d_b, 97.5)), 4)],
            },
        }
    for a, b in [("gaze", "random"), ("model", "random"), ("gaze", "model")]:
        if a in d_boots and b in d_boots:
            db = d_boots[a][1] - d_boots[b][1]
            out[f"delta_2afc_{a}_minus_{b}"] = {
                "point": round(float(d_boots[a][0] - d_boots[b][0]), 4),
                "ci95": [round(float(np.percentile(db, 2.5)), 4), round(float(np.percentile(db, 97.5)), 4)],
            }
    return out


def _criterion_b1_verdict(det_q20: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate pre-registered Criterion B1 at q=20% primary Gaussian-blur occlusion."""
    per_det: dict[str, Any] = {}
    any_gaze_clears = False
    any_model_clears = False
    any_auroc_clears = False
    dissoc_dets: list[str] = []

    for det, res in det_q20.items():
        c = res["dy_dir_contrasts"]
        au = res.get("auroc_degradation", {})
        g_vs_r = c["gaze_minus_random"]
        m_vs_r = c["model_minus_random"]
        g_vs_m = c["gaze_minus_model"]

        g_clears = g_vs_r["ci95"][0] > 0.0
        m_clears = m_vs_r["ci95"][0] > 0.0
        m_gt_g = (-g_vs_m["ci95"][1]) > 0.0  # CI_2.5%(Model - Gaze) = -CI_97.5%(Gaze - Model) > 0

        da_g = au.get("delta_auroc_gaze_minus_random", {"point": 0.0, "ci95": [0.0, 0.0]})
        da_m = au.get("delta_auroc_model_minus_random", {"point": 0.0, "ci95": [0.0, 0.0]})
        au_g_clears = abs(da_g["point"]) >= 0.03 and (da_g["ci95"][0] > 0.0 or da_g["ci95"][1] < 0.0)
        au_m_clears = abs(da_m["point"]) >= 0.03 and (da_m["ci95"][0] > 0.0 or da_m["ci95"][1] < 0.0)

        any_gaze_clears = any_gaze_clears or g_clears
        any_model_clears = any_model_clears or m_clears
        any_auroc_clears = any_auroc_clears or au_g_clears or au_m_clears
        if m_clears and m_gt_g:
            dissoc_dets.append(det)

        per_det[det] = {
            "gaze_minus_random_dy": g_vs_r,
            "model_minus_random_dy": m_vs_r,
            "gaze_minus_model_dy": g_vs_m,
            "delta_auroc_gaze_minus_random": da_g,
            "delta_auroc_model_minus_random": da_m,
            "gaze_clears_random": g_clears,
            "model_clears_random": m_clears,
            "model_exceeds_gaze_causal": m_gt_g,
            "auroc_clears_003": au_g_clears or au_m_clears,
        }

    is_null = (not any_gaze_clears) and (not any_model_clears) and (not any_auroc_clears)
    if is_null:
        verdict = "NEGATIVE (PASS NULL CRITERION B1)"
    elif dissoc_dets and not any_gaze_clears:
        verdict = f"CAUSAL DISSOCIATION ({','.join(dissoc_dets)} > Gaze)"
    elif any_gaze_clears:
        verdict = "GAZE CAUSAL SIGNAL DETECTED"
    else:
        verdict = "MODEL CAUSAL SIGNAL WITHOUT DISSOCIATION VS GAZE"

    return {
        "verdict": verdict,
        "any_gaze_clears_random": any_gaze_clears,
        "any_model_clears_random": any_model_clears,
        "any_auroc_clears_003": any_auroc_clears,
        "causal_dissociation_detectors": dissoc_dets,
        "per_detector": per_det,
    }


def render_visual_sanity_grids() -> list[str]:
    """Render side-by-side Experiment B occlusion visual verification PNGs."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    for regime in ("cartella", "dewinter"):
        df, fix_f, cb_grids = _load_regime_inputs(regime)
        fix_by_img = _build_pooled_fix_coords(fix_f)
        bank = SeparableGaussianBank()
        cluster_col = "scene_id" if regime == "cartella" else "pair_id"

        if regime == "cartella":
            row = df[df["edit_type"] == "semantic_aware"].iloc[0]
        else:
            row = df[df["label"] == 1].iloc[0]

        uid = str(row["image_uid"])
        with Image.open(row["image_path"]) as im:
            raw_u8 = np.asarray(im.convert("RGB"))
        h, w = raw_u8.shape[:2]
        diag = float(row["diagonal"])
        ys, xs = fix_by_img[uid]
        gaze_map = bank.blur_impulses(h, w, ys, xs, float(row["human_sigma_frac"]) * diag)
        cb_map = resample_grid_to_image(cb_grids[row[cluster_col]], h, w)
        rand0 = make_random_blob_field(h, w, diag, uid, 0)
        # Show UFD raw sigma=0 model mask alongside Gaze, CB, Random, and GT (if Cartella)
        ufd_attr = np.load(ATTR_ROOT / regime / "ufd" / f"{uid}.npz")["attr"].astype(np.float32)
        blurred = smooth_map_cv2(raw_u8.astype(np.float32), OCCLUSION_SIGMA_FRAC * diag)

        k20 = int(round(0.20 * h * w))
        panels = [
            ("Clean Input", raw_u8),
            ("Gaze Top-20% Blur", apply_feathered_occlusion(raw_u8, select_top_q_mask(gaze_map, k20), diag, "blur", blurred)),
            ("UFD Raw Model Top-20% Blur", apply_feathered_occlusion(raw_u8, select_top_q_mask(ufd_attr, k20), diag, "blur", blurred)),
            ("LOCO CB Top-20% Blur", apply_feathered_occlusion(raw_u8, select_top_q_mask(cb_map, k20), diag, "blur", blurred)),
            ("Random[0] Top-20% Blur", apply_feathered_occlusion(raw_u8, select_top_q_mask(rand0, k20), diag, "blur", blurred)),
        ]
        if regime == "cartella":
            m_gt = _load_mask_bool(str(row["mask_path"]))
            panels.append(("GT Mask Blur", apply_feathered_occlusion(raw_u8, m_gt, diag, "blur", blurred)))
        else:
            panels.append(
                ("Gaze Top-20% Mean Fill", apply_feathered_occlusion(raw_u8, select_top_q_mask(gaze_map, k20), diag, "mean"))
            )

        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        for ax, (title, img_arr) in zip(axes.ravel(), panels):
            ax.imshow(img_arr)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.axis("off")
        fig.suptitle(
            f"Experiment B Sanity Grid ({regime}: {uid}, D={diag:.1f}px, occ_sigma={0.05*diag:.1f}px, edge={0.01*diag:.1f}px)",
            fontsize=13,
            fontweight="bold",
        )
        fig.tight_layout()
        out_p = FIG_DIR / f"exp_b_occlusion_sanity_{regime}.png"
        fig.savefig(out_p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(out_p))
    return saved


def summarize_experiment_b() -> Path:
    """Aggregate all Experiment B checkpoints, compute 10k cluster bootstrap CIs, and write report."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "bootstrap_B": BOOTSTRAP_B,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "caveats": {
            "model_ranking": "Strict zero-leakage Raw (sigma=0) attribution maps only (see DEVIATIONS.md).",
            "trufor_cartella": "TruFor trained on COCO; zero-overlap ADE+LHQ (n=65 scenes) reported separately alongside full n=100.",
            "dewinter_compression": "Stage 2C confound: clean-PNG SAFE/NPR rely heavily on Photoshop-vs-Midjourney compression artifacts; UFD is compression-robust.",
        },
        "primary": {},
        "mean_fill_sensitivity": {},
        "sharp_border_diagnostic": {},
        "visual_sanity_grids": render_visual_sanity_grids(),
    }

    for regime in ("cartella", "dewinter"):
        meta_df, _, _ = _load_regime_inputs(regime)
        cluster_col = "scene_id" if regime == "cartella" else "pair_id"
        reg_out: dict[str, Any] = {"q10": {}, "q20": {}}
        if regime == "cartella":
            reg_out["gt_area_masked200"] = {}
            reg_out["trufor_stratified_q20"] = {}

        for det in DETECTORS:
            p_path = CKPT_DIR / f"primary__{regime}__{det}.parquet"
            if not p_path.exists():
                raise FileNotFoundError(f"Missing primary checkpoint: {p_path}")
            raw_df = pd.read_parquet(p_path)

            for b_tag in ("q10", "q20"):
                wide = _load_wide_condition_table(meta_df, raw_df, "blur", b_tag)
                conds = ["gaze", "model", "cb", "random"]
                res = _cluster_boot_mean_and_contrasts(wide, cluster_col, conds)
                if regime == "dewinter":
                    res["dewinter_2afc"] = _dewinter_2afc_degradation(wide, conds)
                reg_out[b_tag][det] = res

                if regime == "cartella" and b_tag == "q20" and det == "trufor":
                    w65 = wide[wide["source_dataset"].isin(["ADE", "LHQ"])].reset_index(drop=True)
                    w35 = wide[wide["source_dataset"] == "COCO"].reset_index(drop=True)
                    reg_out["trufor_stratified_q20"] = {
                        "zero_overlap_ADE_LHQ_65": _cluster_boot_mean_and_contrasts(w65, "scene_id", conds),
                        "overlap_COCO_35": _cluster_boot_mean_and_contrasts(w35, "scene_id", conds),
                    }

            if regime == "cartella":
                wide_gt = _load_wide_condition_table(meta_df, raw_df, "blur", "gt_area")
                conds_gt = ["gt", "gaze", "model", "cb", "random"]
                gt_res = _cluster_boot_mean_and_contrasts(wide_gt, "scene_id", conds_gt)
                # Also break down by semantic_agnostic vs semantic_aware (note only label==1 present)
                by_edit = {}
                for et in ("semantic_agnostic", "semantic_aware"):
                    sub_et = wide_gt[wide_gt["edit_type"] == et].reset_index(drop=True)
                    by_edit[et] = _cluster_boot_mean_and_contrasts(sub_et, "scene_id", conds_gt)
                gt_res["by_edit_type"] = by_edit
                if det == "trufor":
                    gt_res["zero_overlap_ADE_LHQ_65"] = _cluster_boot_mean_and_contrasts(
                        wide_gt[wide_gt["source_dataset"].isin(["ADE", "LHQ"])].reset_index(drop=True),
                        "scene_id",
                        conds_gt,
                    )
                reg_out["gt_area_masked200"][det] = gt_res

        reg_out["criterion_b1_q20"] = _criterion_b1_verdict(reg_out["q20"])
        if regime == "cartella":
            # Also evaluate strict zero-overlap criterion check replacing full trufor with ADE+LHQ n=65
            q20_zero = dict(reg_out["q20"])
            q20_zero["trufor"] = reg_out["trufor_stratified_q20"]["zero_overlap_ADE_LHQ_65"]
            reg_out["criterion_b1_q20_trufor_zero_overlap_65"] = _criterion_b1_verdict(q20_zero)
        report["primary"][regime] = reg_out

        # Sensitivity 1: Mean-fill on Fold 0 across all 5 detectors
        meta_f0 = meta_df[meta_df["fold"] == 0].reset_index(drop=True)
        sens_reg: dict[str, Any] = {}
        for det in DETECTORS:
            ms_path = CKPT_DIR / f"mean_sens__{regime}__{det}.parquet"
            # NPR & SAFE sharp_border checkpoint already includes feathered 'mean' + 'blur' on Fold 0
            sb_path = CKPT_DIR / f"sharp_border__{regime}__{det}.parquet"
            src_path = ms_path if ms_path.exists() else sb_path
            if src_path.exists():
                s_raw = pd.read_parquet(src_path)
                w_mean = _load_wide_condition_table(meta_f0, s_raw, "mean", "q20")
                p_raw = pd.read_parquet(CKPT_DIR / f"primary__{regime}__{det}.parquet")
                w_blur = _load_wide_condition_table(meta_f0, p_raw, "blur", "q20")
                r_mean = _cluster_boot_mean_and_contrasts(w_mean, cluster_col, ["gaze", "model", "cb", "random"])
                r_blur = _cluster_boot_mean_and_contrasts(w_blur, cluster_col, ["gaze", "model", "cb", "random"])
                sens_reg[det] = {
                    "fold0_feathered_mean": r_mean,
                    "fold0_feathered_blur": r_blur,
                }
        report["mean_fill_sensitivity"][regime] = sens_reg

        # Sensitivity 2: Sharp-border diagnostic on NPR & SAFE Fold 0
        sb_reg: dict[str, Any] = {}
        for det in SHARP_DIAG_DETS:
            sb_path = CKPT_DIR / f"sharp_border__{regime}__{det}.parquet"
            if sb_path.exists():
                sb_raw = pd.read_parquet(sb_path)
                sb_reg[det] = {
                    fm: _cluster_boot_mean_and_contrasts(
                        _load_wide_condition_table(meta_f0, sb_raw, fm, "q20"),
                        cluster_col,
                        ["gaze", "model", "cb", "random"],
                    )
                    for fm in ("blur", "mean", "sharp_mean")
                }
        report["sharp_border_diagnostic"][regime] = sb_reg

    rep_path = OUT_DIR / "experiment_b_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[REPORT SAVED] {rep_path}", flush=True)
    return rep_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 Experiment B runner")
    parser.add_argument(
        "--phase",
        choices=["primary", "mean_sens", "sharp_border", "all_infer", "summary"],
        required=True,
    )
    parser.add_argument("--regimes", nargs="+", default=["cartella", "dewinter"])
    parser.add_argument("--detectors", nargs="+", default=list(DETECTORS))
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16"], default="auto")
    args = parser.parse_args()

    if args.phase == "summary":
        summarize_experiment_b()
        return

    if args.phase == "all_infer":
        for det in args.detectors:
            for reg in args.regimes:
                run_occlusion_inference("primary", reg, det, args.precision)
                if det in SHARP_DIAG_DETS:
                    run_occlusion_inference("sharp_border", reg, det, args.precision)
                else:
                    run_occlusion_inference("mean_sens", reg, det, args.precision)
        return

    for det in args.detectors:
        for reg in args.regimes:
            if args.phase == "sharp_border" and det not in SHARP_DIAG_DETS:
                continue
            run_occlusion_inference(args.phase, reg, det, args.precision)


if __name__ == "__main__":
    main()
