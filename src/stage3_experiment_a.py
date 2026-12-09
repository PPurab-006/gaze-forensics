"""Stage 3 Experiment A: Human gaze vs. detector attribution spatial alignment across Cartella and de Winter."""

from __future__ import annotations

import argparse
import json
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
from PIL import Image
from scipy.stats import spearmanr

from src.exp_a_metrics import (
    SIGMA_GRID_FRACS,
    SIGMA_HUMAN_FRACS,
    SeparableGaussianBank,
    build_cluster_cb_histograms,
    compute_gt_mask_alignment,
    compute_normalized_entropy,
    compute_spectral_residual_map,
    exact_cc_from_maps,
    exact_nss,
    exact_uniform_auc,
    fit_and_eval_cb_loco_cv,
    normalize_map,
    smooth_map_cv2,
)
from src.stage2b_frozen_benchmarks import _oof_youden_predictions

BOOTSTRAP_B = 10_000
BOOTSTRAP_SEED = 42
ATTR_ROOT = Path("outputs/cache/attributions")
PRED_ROOT = Path("outputs/cache/predictions")
OUT_DIR = Path("outputs/experiment_a")
FIG_DIR = OUT_DIR / "figures"

DETECTORS = ("ufd", "npr", "safe", "trufor", "imlvit")


def _cluster_boot_stats(
    df: pd.DataFrame,
    cluster_col: str,
    col: str,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Single-metric cluster bootstrap point + 95% CI."""
    clusters = df[cluster_col].to_numpy()
    vals = df[col].to_numpy(dtype=np.float64)
    uniq, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq)
    c_sums = np.array([vals[inv == c].sum() for c in range(n_c)], dtype=np.float64)
    c_cnts = np.array([np.sum(inv == c) for c in range(n_c)], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)
    pt = float(vals.mean())
    return {
        "n_images": int(len(vals)),
        "n_clusters": int(n_c),
        "point": round(pt, 4),
        "ci95": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
    }


def _cluster_boot_diff_and_ratio(
    df: pd.DataFrame,
    cluster_col: str,
    col_a: str,
    col_b: str,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired cluster bootstrap for (A - B) and ratio (A / B)."""
    clusters = df[cluster_col].to_numpy()
    va = df[col_a].to_numpy(dtype=np.float64)
    vb = df[col_b].to_numpy(dtype=np.float64)
    uniq, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq)
    sa = np.array([va[inv == c].sum() for c in range(n_c)], dtype=np.float64)
    sb = np.array([vb[inv == c].sum() for c in range(n_c)], dtype=np.float64)
    cnt = np.array([np.sum(inv == c) for c in range(n_c)], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    tot = cnt[idx].sum(axis=1)
    ma = sa[idx].sum(axis=1) / tot
    mb = sb[idx].sum(axis=1) / tot
    diff = ma - mb
    ratio = ma / np.where(np.abs(mb) > 1e-12, mb, np.nan)
    ratio = ratio[np.isfinite(ratio)]

    pt_a = float(va.mean())
    pt_b = float(vb.mean())
    return {
        "diff_point": round(pt_a - pt_b, 4),
        "diff_ci95": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)],
        "ratio_point": round(pt_a / pt_b, 4) if abs(pt_b) > 1e-12 else None,
        "ratio_ci95": (
            [round(float(np.percentile(ratio, 2.5)), 4), round(float(np.percentile(ratio, 97.5)), 4)]
            if len(ratio) > 0 else None
        ),
    }


def _unpaired_cluster_group_diff(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    cluster_col: str,
    col: str,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Cluster-bootstrap group difference mean(A) - mean(B) respecting full clusters."""
    # Resample full set of clusters present across A U B so paired scenes stay aligned when intersecting
    all_c = np.unique(np.concatenate([df_a[cluster_col].to_numpy(), df_b[cluster_col].to_numpy()]))
    n_c = len(all_c)
    c_map = {c: i for i, c in enumerate(all_c)}

    def _agg(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        s = np.zeros(n_c, dtype=np.float64)
        k = np.zeros(n_c, dtype=np.float64)
        vals = d[col].to_numpy(dtype=np.float64)
        for c, v in zip(d[cluster_col].to_numpy(), vals):
            ci = c_map[c]
            s[ci] += v
            k[ci] += 1.0
        return s, k

    sa, ka = _agg(df_a)
    sb, kb = _agg(df_b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    ka_b = ka[idx].sum(axis=1)
    kb_b = kb[idx].sum(axis=1)
    valid = (ka_b > 0) & (kb_b > 0)
    diff = (sa[idx].sum(axis=1)[valid] / ka_b[valid]) - (sb[idx].sum(axis=1)[valid] / kb_b[valid])
    pt = float(df_a[col].mean() - df_b[col].mean())
    return {
        "n_a": int(len(df_a)),
        "n_b": int(len(df_b)),
        "mean_a": round(float(df_a[col].mean()), 4),
        "mean_b": round(float(df_b[col].mean()), 4),
        "diff_point": round(pt, 4),
        "diff_ci95": [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)],
    }


def _fast_loo_uniform_auc(h_map: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> float:
    """Exact tie-aware uniform AUC using vectorized threshold counts (zero sort cost)."""
    if len(xs) == 0:
        return 0.5
    yx = np.unique(np.stack([ys, xs], axis=1), axis=0)
    vals = h_map[yx[:, 0], yx[:, 1]]
    hw = float(h_map.size)
    if float(h_map.std()) <= 1e-12:
        return 0.5
    scores = []
    for v in vals:
        n_lt = float(np.count_nonzero(h_map < v))
        n_le = float(np.count_nonzero(h_map <= v))
        scores.append(0.5 * (n_lt + n_le) / hw)
    return float(np.mean(scores))


def _load_obs_fixations(
    fix_df: pd.DataFrame,
    obs_col: str,
    filter_col: str | None = None,
) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Group integer fixation coordinates per image_uid into list of (ys, xs) arrays per observer."""
    sub = fix_df if filter_col is None else fix_df[fix_df[filter_col]]
    out: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for uid, grp in sub.groupby("image_uid", sort=False):
        obs_list: list[tuple[np.ndarray, np.ndarray]] = []
        for _, ogrp in grp.groupby(obs_col, sort=False):
            obs_list.append((ogrp["y_int"].to_numpy(dtype=np.int64), ogrp["x_int"].to_numpy(dtype=np.int64)))
        out[str(uid)] = obs_list
    return out


def _fit_human_ceiling(
    images_df: pd.DataFrame,
    obs_by_img: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    bank: SeparableGaussianBank,
    compute_auc: bool = True,
) -> dict[str, Any]:
    """Strictly out-of-sample 5-fold CV Gaussian Human Ceiling H_{i,-j} (low-memory streaming)."""
    metas = images_df[["image_uid", "width", "height", "diagonal", "fold"]].to_dict(orient="records")
    nss_by_sig_img: dict[tuple[float, str], list[float]] = {}

    for sig_f in SIGMA_HUMAN_FRACS:
        for r in metas:
            uid = r["image_uid"]
            w, h, diag = int(r["width"]), int(r["height"]), float(r["diagonal"])
            obs_list = obs_by_img.get(uid, [])
            if len(obs_list) < 2:
                nss_by_sig_img[(sig_f, uid)] = [0.0]
                continue
            stats = bank.exact_obs_blur_stats_for_image(h, w, obs_list, sig_f * diag)
            nss_obs = [bank.loo_nss_for_observer(stats, ys, xs) for ys, xs in obs_list]
            nss_by_sig_img[(sig_f, uid)] = nss_obs
            del stats

    fold_sigmas: dict[int, float] = {}
    for f in range(5):
        best_s = SIGMA_HUMAN_FRACS[0]
        best_v = -1e9
        for sig_f in SIGMA_HUMAN_FRACS:
            vals = [float(np.mean(nss_by_sig_img[(sig_f, r["image_uid"])])) for r in metas if int(r["fold"]) != f]
            m = float(np.mean(vals))
            if m > best_v:
                best_v = m
                best_s = sig_f
        fold_sigmas[f] = best_s

    per_img_results: dict[str, dict[str, float]] = {}
    human_sigma_px: dict[str, float] = {}
    for r in metas:
        uid = r["image_uid"]
        f = int(r["fold"])
        sig_win = fold_sigmas[f]
        w, h, diag = int(r["width"]), int(r["height"]), float(r["diagonal"])
        sig_px = float(sig_win * diag)
        obs_list = obs_by_img.get(uid, [])
        nss_obs = np.array(nss_by_sig_img[(sig_win, uid)], dtype=np.float64)

        if len(obs_list) < 2:
            per_img_results[uid] = {"human_nss": 0.0, "human_cc": 0.0, "human_auc": 0.5, "human_sigma_frac": sig_win}
            continue

        human_sigma_px[uid] = sig_px
        all_y = np.concatenate([o[0] for o in obs_list])
        all_x = np.concatenate([o[1] for o in obs_list])
        g_all = bank.blur_impulses(h, w, all_y, all_x, sig_px)

        cc_obs = np.zeros(len(obs_list), dtype=np.float64)
        auc_obs = np.zeros(len(obs_list), dtype=np.float64)
        for j, (ys, xs) in enumerate(obs_list):
            t_j = bank.blur_impulses(h, w, ys, xs, sig_px)
            h_loo = g_all - t_j
            h_hat, h_const = normalize_map(h_loo)
            cc_obs[j] = exact_cc_from_maps(h_hat, h_const, t_j)
            if compute_auc:
                auc_obs[j] = _fast_loo_uniform_auc(h_loo, ys, xs)
        del g_all
        per_img_results[uid] = {
            "human_nss": float(nss_obs.mean()),
            "human_cc": float(cc_obs.mean()),
            "human_auc": float(auc_obs.mean()) if compute_auc else float("nan"),
            "human_sigma_frac": float(sig_win),
        }

    return {"fold_sigmas": fold_sigmas, "per_image": per_img_results, "human_sigma_px": human_sigma_px}


def _eval_candidate_maps(
    regime: str,
    images_df: pd.DataFrame,
    obs_by_img: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    human_sigma_px: dict[str, float],
    bank: SeparableGaussianBank,
    cand_names: list[str],
    masks_by_uid: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate raw (sigma=0) & 5-fold CV-smoothed NSS/CC/AUC/Entropy/MiM for detectors + SR."""
    metas = images_df[["image_uid", "image_path", "width", "height", "diagonal", "fold"]].to_dict(orient="records")
    fold_sigmas: dict[str, dict[int, float]] = {}
    per_img_rows: dict[str, dict[str, float]] = {r["image_uid"]: {} for r in metas}

    for cname in cand_names:
        t0 = time.perf_counter()
        raw_maps: dict[str, np.ndarray] = {}
        nss_grid: dict[tuple[float, str], float] = {}

        for r in metas:
            uid = r["image_uid"]
            diag = float(r["diagonal"])
            obs_list = obs_by_img.get(uid, [])
            if cname == "sr":
                raw = compute_spectral_residual_map(r["image_path"])
            elif cname == "trufor_confw":
                npz = np.load(ATTR_ROOT / regime / "trufor" / f"{uid}.npz")
                raw = npz["attr"].astype(np.float32) * npz["conf"].astype(np.float32)
            else:
                npz = np.load(ATTR_ROOT / regime / cname / f"{uid}.npz")
                raw = npz["attr"].astype(np.float32)
            raw_maps[uid] = raw

            # Raw spatial entropy + mask metrics
            per_img_rows[uid][f"{cname}_raw_entropy"] = compute_normalized_entropy(raw)
            if masks_by_uid is not None and uid in masks_by_uid:
                m_raw = compute_gt_mask_alignment(raw, masks_by_uid[uid])
                per_img_rows[uid][f"{cname}_raw_mim"] = m_raw["mim"]
                per_img_rows[uid][f"{cname}_raw_delta_mim"] = m_raw["delta_mim"]
                per_img_rows[uid][f"{cname}_raw_iou"] = m_raw["iou_gt_area"]

            for sig_f in SIGMA_GRID_FRACS:
                s_map = raw if sig_f == 0.0 else smooth_map_cv2(raw, sig_f * diag)
                s_hat, is_c = normalize_map(s_map)
                nss_obs = [exact_nss(s_hat, is_c, xs, ys) for ys, xs in obs_list] if obs_list else [0.0]
                nss_grid[(sig_f, uid)] = float(np.mean(nss_obs))

                # At sigma=0, record raw metrics cleanly
                if sig_f == 0.0:
                    sorted_f = np.sort(s_map.astype(np.float64).ravel())
                    auc_obs = [exact_uniform_auc(sorted_f, xs, ys, s_map) for ys, xs in obs_list] if obs_list else [0.5]
                    if uid in human_sigma_px and obs_list:
                        h_sig = float(human_sigma_px[uid])
                        h_im, w_im = int(r["height"]), int(r["width"])
                        cc_obs = bank.cc_vector_against_single_observers_params(
                            s_hat, is_c, h_im, w_im, h_sig, obs_list
                        )
                        all_y = np.concatenate([o[0] for o in obs_list])
                        all_x = np.concatenate([o[1] for o in obs_list])
                        g_all = bank.blur_impulses(h_im, w_im, all_y, all_x, h_sig)
                        cc_pool = exact_cc_from_maps(s_hat, is_c, g_all)
                    else:
                        cc_obs = np.array([0.0])
                        cc_pool = 0.0
                    per_img_rows[uid][f"{cname}_raw_nss"] = nss_grid[(0.0, uid)]
                    per_img_rows[uid][f"{cname}_raw_cc"] = float(np.mean(cc_obs))
                    per_img_rows[uid][f"{cname}_raw_cc_pooled"] = float(cc_pool)
                    per_img_rows[uid][f"{cname}_raw_auc"] = float(np.mean(auc_obs))

        # Select sigma_{m, f} strictly out-of-sample per fold
        f_sigs: dict[int, float] = {}
        for f in range(5):
            best_s = 0.0
            best_v = -1e9
            for sig_f in SIGMA_GRID_FRACS:
                m_val = float(np.mean([nss_grid[(sig_f, r["image_uid"])] for r in metas if int(r["fold"]) != f]))
                if m_val > best_v:
                    best_v = m_val
                    best_s = sig_f
            f_sigs[f] = best_s
        fold_sigmas[cname] = f_sigs

        # Score held-out folds at f_sigs[f]
        for r in metas:
            uid = r["image_uid"]
            f = int(r["fold"])
            sig_win = f_sigs[f]
            diag = float(r["diagonal"])
            obs_list = obs_by_img.get(uid, [])
            if sig_win == 0.0:
                per_img_rows[uid][f"{cname}_cv_nss"] = per_img_rows[uid][f"{cname}_raw_nss"]
                per_img_rows[uid][f"{cname}_cv_cc"] = per_img_rows[uid][f"{cname}_raw_cc"]
                per_img_rows[uid][f"{cname}_cv_cc_pooled"] = per_img_rows[uid][f"{cname}_raw_cc_pooled"]
                per_img_rows[uid][f"{cname}_cv_auc"] = per_img_rows[uid][f"{cname}_raw_auc"]
                per_img_rows[uid][f"{cname}_cv_entropy"] = per_img_rows[uid][f"{cname}_raw_entropy"]
                if masks_by_uid is not None and uid in masks_by_uid:
                    per_img_rows[uid][f"{cname}_cv_mim"] = per_img_rows[uid][f"{cname}_raw_mim"]
                    per_img_rows[uid][f"{cname}_cv_delta_mim"] = per_img_rows[uid][f"{cname}_raw_delta_mim"]
                    per_img_rows[uid][f"{cname}_cv_iou"] = per_img_rows[uid][f"{cname}_raw_iou"]
            else:
                s_map = smooth_map_cv2(raw_maps[uid], sig_win * diag)
                s_hat, is_c = normalize_map(s_map)
                sorted_f = np.sort(s_map.astype(np.float64).ravel())
                auc_obs = [exact_uniform_auc(sorted_f, xs, ys, s_map) for ys, xs in obs_list] if obs_list else [0.5]
                if uid in human_sigma_px and obs_list:
                    h_sig = float(human_sigma_px[uid])
                    h_im, w_im = int(r["height"]), int(r["width"])
                    cc_obs = bank.cc_vector_against_single_observers_params(
                        s_hat, is_c, h_im, w_im, h_sig, obs_list
                    )
                    all_y = np.concatenate([o[0] for o in obs_list])
                    all_x = np.concatenate([o[1] for o in obs_list])
                    g_all = bank.blur_impulses(h_im, w_im, all_y, all_x, h_sig)
                    cc_pool = exact_cc_from_maps(s_hat, is_c, g_all)
                else:
                    cc_obs = np.array([0.0])
                    cc_pool = 0.0
                per_img_rows[uid][f"{cname}_cv_nss"] = nss_grid[(sig_win, uid)]
                per_img_rows[uid][f"{cname}_cv_cc"] = float(np.mean(cc_obs))
                per_img_rows[uid][f"{cname}_cv_cc_pooled"] = float(cc_pool)
                per_img_rows[uid][f"{cname}_cv_auc"] = float(np.mean(auc_obs))
                per_img_rows[uid][f"{cname}_cv_entropy"] = compute_normalized_entropy(s_map)
                if masks_by_uid is not None and uid in masks_by_uid:
                    m_cv = compute_gt_mask_alignment(s_map, masks_by_uid[uid])
                    per_img_rows[uid][f"{cname}_cv_mim"] = m_cv["mim"]
                    per_img_rows[uid][f"{cname}_cv_delta_mim"] = m_cv["delta_mim"]
                    per_img_rows[uid][f"{cname}_cv_iou"] = m_cv["iou_gt_area"]
            per_img_rows[uid][f"{cname}_cv_sigma_frac"] = float(sig_win)

        print(f"  [{regime}/{cname}] done in {time.perf_counter()-t0:.1f}s | fold sigmas={f_sigs}", flush=True)

    return {"fold_sigmas": fold_sigmas, "per_image": per_img_rows}


def _evaluate_quadrants(
    df: pd.DataFrame,
    cluster_col: str,
    human_correct_col: str,
    detectors: tuple[str, ...] = DETECTORS,
) -> dict[str, Any]:
    """Compute 2x2 Human (Correct/Wrong) x Detector (Correct/Wrong) quadrants under p>0.5 and OOF Youden-J."""
    out: dict[str, Any] = {}
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy(dtype=np.int64)
    h_ok = df[human_correct_col].to_numpy(dtype=bool)

    for det in detectors:
        logits = df[f"{det}_logit"].to_numpy(dtype=np.float64)
        pred_def = (logits > 0.0).astype(np.int64)
        pred_oof = _oof_youden_predictions(y, logits, folds)
        det_res: dict[str, Any] = {}
        for mode_name, pred in (("default_p05", pred_def), ("oof_youden", pred_oof)):
            d_ok = pred == y
            q_masks = {
                "Both_Correct": h_ok & d_ok,
                "Human_Correct_AI_Wrong": h_ok & (~d_ok),
                "Human_Wrong_AI_Correct": (~h_ok) & d_ok,
                "Both_Wrong": (~h_ok) & (~d_ok),
            }
            q_dict: dict[str, Any] = {}
            for qname, qm in q_masks.items():
                sub = df[qm]
                if len(sub) == 0:
                    q_dict[qname] = {"n": 0}
                else:
                    q_dict[qname] = {
                        "n": int(len(sub)),
                        "cv_nss": _cluster_boot_stats(sub, cluster_col, f"{det}_cv_nss"),
                        "raw_nss": _cluster_boot_stats(sub, cluster_col, f"{det}_raw_nss"),
                    }
            # Fake-only LBFS contrast (Human Correct vs Human Wrong on Fake images)
            fake_sub = df[y == 1]
            fh_ok = fake_sub[human_correct_col].to_numpy(dtype=bool)
            fa, fb = fake_sub[fh_ok], fake_sub[~fh_ok]
            lbfs_diff = (
                _unpaired_cluster_group_diff(fa, fb, cluster_col, f"{det}_cv_nss")
                if len(fa) > 0 and len(fb) > 0
                else None
            )
            det_res[mode_name] = {"quadrants": q_dict, "fake_human_correct_minus_wrong_nss": lbfs_diff}
        out[det] = det_res
    return out


def run_cartella_experiment_a(bank: SeparableGaussianBank) -> dict[str, Any]:
    """Run full Experiment A on Regime 1 (Cartella, n=400 images / 100 scenes)."""
    print("\n=== EXPERIMENT A: REGIME 1 (CARTELLA) ===", flush=True)
    df = pd.read_parquet(PRED_ROOT / "cartella.parquet")
    trials_df = pd.read_parquet("data/processed/cartella/trials.parquet")
    fix_df = pd.read_parquet("data/processed/cartella/fixations.parquet")

    obs_50 = _load_obs_fixations(fix_df, "user_slot", "is_ge_50ms")
    masks_by_uid: dict[str, np.ndarray] = {}
    for row in df[df["mask_path"] != ""].itertuples():
        with Image.open(row.mask_path) as mim:
            masks_by_uid[row.image_uid] = np.asarray(mim) > 0

    print("  Fitting 5-fold LOO Human Ceiling (H)...", flush=True)
    h_res = _fit_human_ceiling(df, obs_50, bank, compute_auc=True)

    print("  Fitting LOCO Centre Bias (n=100 all scenes + n=65 ADE+LHQ subset)...", flush=True)
    fix_50 = fix_df[fix_df["is_ge_50ms"]]
    hists_100 = build_cluster_cb_histograms(df, fix_50, "scene_id")
    cb_100 = fit_and_eval_cb_loco_cv(df, obs_50, hists_100, "scene_id", h_res["human_sigma_px"], bank)

    df_65 = df[df["source_dataset"].isin(["ADE", "LHQ"])].copy()
    fix_65 = fix_50[fix_50["scene_id"].isin(set(df_65["scene_id"]))]
    hists_65 = build_cluster_cb_histograms(df_65, fix_65, "scene_id")
    cb_65 = fit_and_eval_cb_loco_cv(df_65, obs_50, hists_65, "scene_id", h_res["human_sigma_px"], bank)

    print("  Evaluating 5 detectors + SR + TruFor conf-weighted...", flush=True)
    cands = list(DETECTORS) + ["sr", "trufor_confw"]
    cand_res = _eval_candidate_maps("cartella", df, obs_50, h_res["human_sigma_px"], bank, cands, masks_by_uid)

    # Assemble complete Cartella per-image DataFrame
    add_rows = []
    for uid in df["image_uid"]:
        row_d = {"image_uid": uid}
        row_d.update(h_res["per_image"][uid])
        row_d.update(cb_100["per_image"][uid])
        if uid in cb_65["per_image"]:
            row_d["cb65_nss"] = cb_65["per_image"][uid]["cb_nss"]
            row_d["cb65_cc"] = cb_65["per_image"][uid]["cb_cc"]
            row_d["cb65_auc"] = cb_65["per_image"][uid]["cb_auc"]
        else:
            row_d["cb65_nss"] = np.nan
            row_d["cb65_cc"] = np.nan
            row_d["cb65_auc"] = np.nan
        row_d.update(cand_res["per_image"][uid])
        if uid in masks_by_uid:
            obs_list = obs_50[uid]
            # Empirical human MiM on GT mask (>=50ms fixations)
            m_arr = masks_by_uid[uid]
            all_y = np.concatenate([o[0] for o in obs_list])
            all_x = np.concatenate([o[1] for o in obs_list])
            h_mim = float(np.mean(m_arr[all_y, all_x]))
            row_d["human_mim"] = h_mim
            row_d["human_delta_mim"] = float(h_mim - float(m_arr.mean()))
        add_rows.append(row_d)
    cdf = df.merge(pd.DataFrame(add_rows), on="image_uid", how="left")
    cdf.to_parquet(OUT_DIR / "cartella_exp_a.parquet", index=False)
    return summarize_cartella_from_df(
        cdf,
        trials_df,
        fix_df,
        fold_sigmas={
            "human": h_res["fold_sigmas"],
            "cb": cb_100["fold_sigmas"],
            **cand_res["fold_sigmas"],
        },
    )


def summarize_cartella_from_df(
    cdf: pd.DataFrame,
    trials_df: pd.DataFrame,
    fix_df: pd.DataFrame,
    fold_sigmas: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute all Cartella §A.1-A.3 summaries, sensitivity checks, and Criteria A1/A2."""
    cands = list(DETECTORS) + ["sr", "trufor_confw"]
    fix_50 = fix_df[fix_df["is_ge_50ms"]]
    if fold_sigmas is None:
        fold_sigmas = {
            "human": {int(f): float(v) for f, v in cdf.groupby("fold")["human_sigma_frac"].first().items()},
            "cb": {int(f): float(v) for f, v in cdf.groupby("fold")["cb_sigma"].first().items()},
        }
        for c in cands:
            fold_sigmas[c] = {int(f): float(v) for f, v in cdf.groupby("fold")[f"{c}_cv_sigma_frac"].first().items()}

    # Summary tables + Criterion A1 & A2
    models_all = ["human", "cb"] + cands
    overall_summary: dict[str, Any] = {}
    for m in models_all:
        if m == "human":
            overall_summary["human"] = {
                "nss": _cluster_boot_stats(cdf, "scene_id", "human_nss"),
                "cc": _cluster_boot_stats(cdf, "scene_id", "human_cc"),
                "auc": _cluster_boot_stats(cdf, "scene_id", "human_auc"),
                "fold_sigmas": fold_sigmas["human"],
            }
        elif m == "cb":
            overall_summary["cb"] = {
                "nss": _cluster_boot_stats(cdf, "scene_id", "cb_nss"),
                "cc": _cluster_boot_stats(cdf, "scene_id", "cb_cc"),
                "cc_pooled": _cluster_boot_stats(cdf, "scene_id", "cb_cc_pooled"),
                "auc": _cluster_boot_stats(cdf, "scene_id", "cb_auc"),
                "fold_sigmas": fold_sigmas["cb"],
            }
        else:
            vs_cb = _cluster_boot_diff_and_ratio(cdf, "scene_id", f"{m}_cv_nss", "cb_nss")
            vs_h = _cluster_boot_diff_and_ratio(cdf, "scene_id", f"{m}_cv_nss", "human_nss")
            raw_vs_cb = _cluster_boot_diff_and_ratio(cdf, "scene_id", f"{m}_raw_nss", "cb_nss")
            overall_summary[m] = {
                "cv": {
                    "nss": _cluster_boot_stats(cdf, "scene_id", f"{m}_cv_nss"),
                    "cc": _cluster_boot_stats(cdf, "scene_id", f"{m}_cv_cc"),
                    "cc_pooled": _cluster_boot_stats(cdf, "scene_id", f"{m}_cv_cc_pooled"),
                    "auc": _cluster_boot_stats(cdf, "scene_id", f"{m}_cv_auc"),
                    "entropy": _cluster_boot_stats(cdf, "scene_id", f"{m}_cv_entropy"),
                    "vs_cb_nss": vs_cb["diff_point"],
                    "vs_cb_nss_ci95": vs_cb["diff_ci95"],
                    "human_capture_ratio": vs_h["ratio_point"],
                    "human_capture_ratio_ci95": vs_h["ratio_ci95"],
                },
                "raw": {
                    "nss": _cluster_boot_stats(cdf, "scene_id", f"{m}_raw_nss"),
                    "cc": _cluster_boot_stats(cdf, "scene_id", f"{m}_raw_cc"),
                    "cc_pooled": _cluster_boot_stats(cdf, "scene_id", f"{m}_raw_cc_pooled"),
                    "auc": _cluster_boot_stats(cdf, "scene_id", f"{m}_raw_auc"),
                    "entropy": _cluster_boot_stats(cdf, "scene_id", f"{m}_raw_entropy"),
                    "vs_cb_nss": raw_vs_cb["diff_point"],
                    "vs_cb_nss_ci95": raw_vs_cb["diff_ci95"],
                },
                "fold_sigmas": fold_sigmas[m],
            }

    # TruFor zero-overlap n=65 ADE+LHQ vs n=35 COCO stratification
    cdf_65 = cdf[cdf["source_dataset"].isin(["ADE", "LHQ"])]
    cdf_35 = cdf[cdf["source_dataset"] == "COCO"]
    trufor_strat = {
        "zero_overlap_ADE_LHQ_65": {
            m: {
                "cv_nss": _cluster_boot_stats(cdf_65, "scene_id", f"{m}_cv_nss" if m != "cb65" else "cb65_nss"),
                "raw_nss": _cluster_boot_stats(cdf_65, "scene_id", f"{m}_raw_nss") if m != "cb65" else None,
                "vs_cb65": _cluster_boot_diff_and_ratio(cdf_65, "scene_id", f"{m}_cv_nss", "cb65_nss") if m != "cb65" else None,
                "vs_human": _cluster_boot_diff_and_ratio(cdf_65, "scene_id", f"{m}_cv_nss", "human_nss") if m != "cb65" else None,
            }
            for m in ("trufor", "trufor_confw", "ufd", "cb65")
        },
        "overlap_COCO_35": {
            m: {
                "cv_nss": _cluster_boot_stats(cdf_35, "scene_id", f"{m}_cv_nss"),
                "vs_cb": _cluster_boot_diff_and_ratio(cdf_35, "scene_id", f"{m}_cv_nss", "cb_nss"),
            }
            for m in ("trufor", "trufor_confw", "ufd")
        },
    }

    # GT Mask alignment on 200 masked images
    masked_df = cdf[cdf["mask_path"] != ""]
    gt_mask_summary: dict[str, Any] = {
        "human": {
            "mim": _cluster_boot_stats(masked_df, "scene_id", "human_mim"),
            "delta_mim": _cluster_boot_stats(masked_df, "scene_id", "human_delta_mim"),
        }
    }
    for m in cands:
        gt_mask_summary[m] = {
            "cv_mim": _cluster_boot_stats(masked_df, "scene_id", f"{m}_cv_mim"),
            "cv_delta_mim": _cluster_boot_stats(masked_df, "scene_id", f"{m}_cv_delta_mim"),
            "cv_iou": _cluster_boot_stats(masked_df, "scene_id", f"{m}_cv_iou"),
            "raw_mim": _cluster_boot_stats(masked_df, "scene_id", f"{m}_raw_mim"),
            "raw_delta_mim": _cluster_boot_stats(masked_df, "scene_id", f"{m}_raw_delta_mim"),
            "raw_iou": _cluster_boot_stats(masked_df, "scene_id", f"{m}_raw_iou"),
        }

    # Stratifications: Real vs Fake and by edit_type
    strats: dict[str, Any] = {}
    for et in ("original", "pix2pix_magicbrush", "semantic_agnostic", "semantic_aware", "fake_all"):
        sub = cdf[cdf["label"] == 1] if et == "fake_all" else cdf[cdf["edit_type"] == et]
        strats[et] = {
            "human_nss": _cluster_boot_stats(sub, "scene_id", "human_nss"),
            "cb_nss": _cluster_boot_stats(sub, "scene_id", "cb_nss"),
            "sr_cv_nss": _cluster_boot_stats(sub, "scene_id", "sr_cv_nss"),
        }
        for det in DETECTORS:
            strats[et][f"{det}_cv_nss"] = _cluster_boot_stats(sub, "scene_id", f"{det}_cv_nss")
            strats[et][f"{det}_raw_nss"] = _cluster_boot_stats(sub, "scene_id", f"{det}_raw_nss")

    # 2x2 Outcome Quadrants (primary excludes exact mean_rating == 3.0; sensitivity includes 3.0 as Wrong)
    cdf_bin_prim = cdf[cdf["human_acc_gt3"].notna()].copy()
    cdf_bin_prim["human_ok"] = cdf_bin_prim["human_acc_gt3"].astype(bool)
    quad_primary = _evaluate_quadrants(cdf_bin_prim, "scene_id", "human_ok")

    cdf_bin_sens = cdf.copy()
    cdf_bin_sens["human_ok_strict"] = cdf_bin_sens["human_acc_strict"].astype(bool)
    quad_sens_eq3 = _evaluate_quadrants(cdf_bin_sens, "scene_id", "human_ok_strict")

    # Continuous Spearman correlation with mean_rating & human_acc_strict
    spearman_cont: dict[str, Any] = {}
    for det in DETECTORS:
        r_all, p_all = spearmanr(cdf[f"{det}_cv_nss"], cdf["mean_rating"])
        f_sub = cdf[cdf["label"] == 1]
        r_fake, p_fake = spearmanr(f_sub[f"{det}_cv_nss"], f_sub["mean_rating"])
        m_sub = masked_df
        r_mim, p_mim = spearmanr(m_sub[f"{det}_cv_mim"], m_sub["mean_rating"])
        spearman_cont[det] = {
            "nss_vs_likert_all": {"rho": round(float(r_all), 4), "p": float(f"{p_all:.3e}")},
            "nss_vs_likert_fake": {"rho": round(float(r_fake), 4), "p": float(f"{p_fake:.3e}")},
            "mim_vs_likert_masked": {"rho": round(float(r_mim), 4), "p": float(f"{p_mim:.3e}")},
        }

    # Sensitivity checks (Cartella):
    # (1) Excluding 3 uniform 1000x trials & all 9 scale-anomaly trials
    # (2) Duration >= 0 ms & >= 80 ms
    # (3) Trial-level rating in {1,2} vs {4,5} paired with single-observer NSS
    sens: dict[str, Any] = {}
    for s_name, mask_expr in (
        ("excl_3_1000x_outliers", ~fix_df["is_uniform_1000x_outlier"] & fix_df["is_ge_50ms"]),
        ("excl_9_scale_anomalies", ~fix_df["is_uniform_1000x_outlier"] & ~fix_df["is_mixed_scale_anomaly"] & fix_df["is_ge_50ms"]),
        ("dur_ge_0ms_all", pd.Series(True, index=fix_df.index)),
        ("dur_ge_80ms", fix_df["is_ge_80ms"]),
    ):
        obs_s = _load_obs_fixations(fix_df[mask_expr], "user_slot")
        sens_det = {}
        for det in DETECTORS:
            sig_map = fold_sigmas[det]
            vals = []
            for r in cdf[["image_uid", "diagonal", "fold"]].itertuples():
                raw = np.load(ATTR_ROOT / "cartella" / det / f"{r.image_uid}.npz")["attr"].astype(np.float32)
                s_map = raw if sig_map[int(r.fold)] == 0.0 else smooth_map_cv2(raw, sig_map[int(r.fold)] * float(r.diagonal))
                s_hat, is_c = normalize_map(s_map)
                ol = obs_s.get(r.image_uid, [])
                vals.append(float(np.mean([exact_nss(s_hat, is_c, xs, ys) for ys, xs in ol])) if ol else 0.0)
            tmp = cdf[["scene_id"]].copy()
            tmp["val"] = vals
            sens_det[det] = _cluster_boot_stats(tmp, "scene_id", "val")
        sens[s_name] = sens_det

    # Trial-level rating in {1,2} vs {4,5} check (on fake trials for LBFS vs Human Correct)
    trial_sens: dict[str, Any] = {}
    t_fake = trials_df.merge(cdf[["image_uid", "label", "scene_id", "diagonal", "fold"]], on=["image_uid", "scene_id", "fold"])
    t_fake = t_fake[(t_fake["label"] == 1) & (t_fake["rating"] != 3)].copy()
    t_fake["t_human_ok"] = t_fake["rating"] < 3
    fix_50_by_t = {
        str(tuid): (g["y_int"].to_numpy(dtype=np.int64), g["x_int"].to_numpy(dtype=np.int64))
        for tuid, g in fix_50.groupby("trial_uid", sort=False)
    }
    for det in DETECTORS:
        sig_map = fold_sigmas[det]
        # Compute smoothed map once per fake image
        map_cache: dict[str, tuple[np.ndarray, bool]] = {}
        for r in cdf[cdf["label"] == 1][["image_uid", "diagonal", "fold"]].itertuples():
            raw = np.load(ATTR_ROOT / "cartella" / det / f"{r.image_uid}.npz")["attr"].astype(np.float32)
            s_map = raw if sig_map[int(r.fold)] == 0.0 else smooth_map_cv2(raw, sig_map[int(r.fold)] * float(r.diagonal))
            map_cache[r.image_uid] = normalize_map(s_map)
        t_nss = []
        for tr in t_fake.itertuples():
            ys, xs = fix_50_by_t.get(tr.trial_uid, (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)))
            s_hat, is_c = map_cache[tr.image_uid]
            t_nss.append(exact_nss(s_hat, is_c, xs, ys))
        t_fake["t_nss"] = t_nss
        ta = t_fake[t_fake["t_human_ok"]]
        tb = t_fake[~t_fake["t_human_ok"]]
        trial_sens[det] = _unpaired_cluster_group_diff(ta, tb, "scene_id", "t_nss")
    sens["trial_level_fake_lbfs"] = trial_sens
    sens["eq3_grouped_as_wrong_quadrants"] = quad_sens_eq3

    # Pre-registered Criteria A1 & A2 verdicts
    # Criterion A1: ALL 5 detectors fail NSS >= 0.25 & CI_hi >= 0.35, OR <= CB (CI_lo <= 0), OR ratio < 0.30 & CI_hi < 0.40
    a1_per_det = {}
    a1_all_negative = True
    for det in DETECTORS:
        # Use zero-overlap n=65 ADE+LHQ for TruFor check alongside full overall
        s = overall_summary[det]["cv"]
        pass_nss = (s["nss"]["point"] >= 0.25) or (s["nss"]["ci95"][1] >= 0.35)
        pass_cb = s["vs_cb_nss_ci95"][0] > 0.0
        pass_ratio = (s["human_capture_ratio"] >= 0.30) or (s["human_capture_ratio_ci95"][1] >= 0.40)
        det_pass = pass_nss and pass_cb and pass_ratio
        if det_pass:
            a1_all_negative = False
        a1_per_det[det] = {
            "nss_point": s["nss"]["point"],
            "nss_ci95": s["nss"]["ci95"],
            "vs_cb_ci95": s["vs_cb_nss_ci95"],
            "ratio_point": s["human_capture_ratio"],
            "ratio_ci95": s["human_capture_ratio_ci95"],
            "clears_criterion_a1": det_pass,
        }

    # Criterion A2: negative if NO detector clears delta_MiM > 0.05 (CI_2.5% > 0.05) AND |LBFS diff| < 0.15 with 95% CI spanning 0 across all 5
    a2_per_det = {}
    any_clears_mim = False
    any_clears_lbfs = False
    for det in DETECTORS:
        dm = gt_mask_summary[det]["cv_delta_mim"]
        clears_mim = dm["ci95"][0] > 0.05
        lbfs = quad_primary[det]["oof_youden"]["fake_human_correct_minus_wrong_nss"]
        clears_lbfs = (abs(lbfs["diff_point"]) >= 0.15) and ((lbfs["diff_ci95"][0] > 0.0) or (lbfs["diff_ci95"][1] < 0.0))
        any_clears_mim = any_clears_mim or clears_mim
        any_clears_lbfs = any_clears_lbfs or clears_lbfs
        a2_per_det[det] = {
            "cv_delta_mim": dm,
            "clears_delta_mim_gt_005": clears_mim,
            "fake_lbfs_nss_diff": lbfs,
            "clears_lbfs_diff": clears_lbfs,
        }

    return {
        "overall": overall_summary,
        "trufor_stratified": trufor_strat,
        "gt_mask_200": gt_mask_summary,
        "stratifications": strats,
        "quadrants_primary": quad_primary,
        "spearman_continuous": spearman_cont,
        "sensitivity_checks": sens,
        "criteria": {
            "A1_null_spatial_alignment": "NEGATIVE (PASS NULL)" if a1_all_negative else "REJECT NULL (ALIGNMENT DETECTED)",
            "A1_details": a1_per_det,
            "A2_null_mask_and_lbfs": "NEGATIVE (PASS NULL)" if (not any_clears_mim and not any_clears_lbfs) else "SELECTIVITY DETECTED",
            "A2_any_clears_delta_mim": any_clears_mim,
            "A2_any_clears_lbfs": any_clears_lbfs,
            "A2_details": a2_per_det,
        },
    }


def run_dewinter_experiment_a(bank: SeparableGaussianBank) -> dict[str, Any]:
    """Run full Experiment A on Regime 2 (de Winter, n=160 images / 80 pairs)."""
    print("\n=== EXPERIMENT A: REGIME 2 (DE WINTER) ===", flush=True)
    df = pd.read_parquet(PRED_ROOT / "dewinter.parquet")
    fix_df = pd.read_parquet("data/processed/dewinter/fixations.parquet")

    obs_100 = _load_obs_fixations(fix_df, "participant_id", "is_ge_100ms")

    print("  Fitting 5-fold LOO Human Ceiling (H) across ~118 observers/img...", flush=True)
    h_res = _fit_human_ceiling(df, obs_100, bank, compute_auc=True)

    print("  Fitting LOCO Centre Bias (n=80 pairs)...", flush=True)
    fix_100 = fix_df[fix_df["is_ge_100ms"]]
    hists_80 = build_cluster_cb_histograms(df, fix_100, "pair_id")
    cb_80 = fit_and_eval_cb_loco_cv(df, obs_100, hists_80, "pair_id", h_res["human_sigma_px"], bank)

    print("  Evaluating 5 detectors + SR + TruFor conf-weighted...", flush=True)
    cands = list(DETECTORS) + ["sr", "trufor_confw"]
    cand_res = _eval_candidate_maps("dewinter", df, obs_100, h_res["human_sigma_px"], bank, cands, masks_by_uid=None)

    add_rows = []
    for uid in df["image_uid"]:
        row_d = {"image_uid": uid}
        row_d.update(h_res["per_image"][uid])
        row_d.update(cb_80["per_image"][uid])
        row_d.update(cand_res["per_image"][uid])
        add_rows.append(row_d)
    ddf = df.merge(pd.DataFrame(add_rows), on="image_uid", how="left")
    ddf.to_parquet(OUT_DIR / "dewinter_exp_a.parquet", index=False)
    return summarize_dewinter_from_df(
        ddf,
        fold_sigmas={
            "human": h_res["fold_sigmas"],
            "cb": cb_80["fold_sigmas"],
            **cand_res["fold_sigmas"],
        },
    )


def summarize_dewinter_from_df(
    ddf: pd.DataFrame,
    fold_sigmas: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute all de Winter §A.1-A.3 summaries and Criterion A1."""
    cands = list(DETECTORS) + ["sr", "trufor_confw"]
    if fold_sigmas is None:
        fold_sigmas = {
            "human": {int(f): float(v) for f, v in ddf.groupby("fold")["human_sigma_frac"].first().items()},
            "cb": {int(f): float(v) for f, v in ddf.groupby("fold")["cb_sigma"].first().items()},
        }
        for c in cands:
            fold_sigmas[c] = {int(f): float(v) for f, v in ddf.groupby("fold")[f"{c}_cv_sigma_frac"].first().items()}

    models_all = ["human", "cb"] + cands
    overall_summary: dict[str, Any] = {}
    for m in models_all:
        if m == "human":
            overall_summary["human"] = {
                "nss": _cluster_boot_stats(ddf, "pair_id", "human_nss"),
                "cc": _cluster_boot_stats(ddf, "pair_id", "human_cc"),
                "auc": _cluster_boot_stats(ddf, "pair_id", "human_auc"),
                "fold_sigmas": fold_sigmas["human"],
            }
        elif m == "cb":
            overall_summary["cb"] = {
                "nss": _cluster_boot_stats(ddf, "pair_id", "cb_nss"),
                "cc": _cluster_boot_stats(ddf, "pair_id", "cb_cc"),
                "cc_pooled": _cluster_boot_stats(ddf, "pair_id", "cb_cc_pooled"),
                "auc": _cluster_boot_stats(ddf, "pair_id", "cb_auc"),
                "fold_sigmas": fold_sigmas["cb"],
            }
        else:
            vs_cb = _cluster_boot_diff_and_ratio(ddf, "pair_id", f"{m}_cv_nss", "cb_nss")
            vs_h = _cluster_boot_diff_and_ratio(ddf, "pair_id", f"{m}_cv_nss", "human_nss")
            raw_vs_cb = _cluster_boot_diff_and_ratio(ddf, "pair_id", f"{m}_raw_nss", "cb_nss")
            entry = {
                "compression_caveat": m in ("npr", "safe"),
                "cv": {
                    "nss": _cluster_boot_stats(ddf, "pair_id", f"{m}_cv_nss"),
                    "cc": _cluster_boot_stats(ddf, "pair_id", f"{m}_cv_cc"),
                    "cc_pooled": _cluster_boot_stats(ddf, "pair_id", f"{m}_cv_cc_pooled"),
                    "auc": _cluster_boot_stats(ddf, "pair_id", f"{m}_cv_auc"),
                    "entropy": _cluster_boot_stats(ddf, "pair_id", f"{m}_cv_entropy"),
                    "vs_cb_nss": vs_cb["diff_point"],
                    "vs_cb_nss_ci95": vs_cb["diff_ci95"],
                    "human_capture_ratio": vs_h["ratio_point"],
                    "human_capture_ratio_ci95": vs_h["ratio_ci95"],
                },
                "raw": {
                    "nss": _cluster_boot_stats(ddf, "pair_id", f"{m}_raw_nss"),
                    "cc": _cluster_boot_stats(ddf, "pair_id", f"{m}_raw_cc"),
                    "cc_pooled": _cluster_boot_stats(ddf, "pair_id", f"{m}_raw_cc_pooled"),
                    "auc": _cluster_boot_stats(ddf, "pair_id", f"{m}_raw_auc"),
                    "entropy": _cluster_boot_stats(ddf, "pair_id", f"{m}_raw_entropy"),
                    "vs_cb_nss": raw_vs_cb["diff_point"],
                    "vs_cb_nss_ci95": raw_vs_cb["diff_ci95"],
                },
                "fold_sigmas": fold_sigmas[m],
            }
            overall_summary[m] = entry

    # Stratifications: Real vs AI, Car vs Building, C2F/C2C/F2F/F2C, Standard vs Futuristic
    strats: dict[str, Any] = {}
    slice_defs = {
        "real": ddf["label"] == 0,
        "ai": ddf["label"] == 1,
        "car": ddf["obj_cat"] == "car",
        "building": ddf["obj_cat"] == "building",
        "C2F": ddf["pair_cat"] == "C2F",
        "C2C": ddf["pair_cat"] == "C2C",
        "F2F": ddf["pair_cat"] == "F2F",
        "F2C": ddf["pair_cat"] == "F2C",
        "ai_standard": (ddf["label"] == 1) & (ddf["realism_level"] == "standard"),
        "ai_futuristic": (ddf["label"] == 1) & (ddf["realism_level"] == "futuristic"),
    }
    for sname, smask in slice_defs.items():
        sub = ddf[smask]
        strats[sname] = {
            "human_nss": _cluster_boot_stats(sub, "pair_id", "human_nss"),
            "cb_nss": _cluster_boot_stats(sub, "pair_id", "cb_nss"),
            "sr_cv_nss": _cluster_boot_stats(sub, "pair_id", "sr_cv_nss"),
        }
        for det in DETECTORS:
            strats[sname][f"{det}_cv_nss"] = _cluster_boot_stats(sub, "pair_id", f"{det}_cv_nss")
            strats[sname][f"{det}_raw_nss"] = _cluster_boot_stats(sub, "pair_id", f"{det}_raw_nss")
            strats[sname][f"{det}_raw_entropy"] = _cluster_boot_stats(sub, "pair_id", f"{det}_raw_entropy")

    # Single-image parity 2x2 quadrants
    ddf["human_ok_pair"] = ddf["human_acc_2afc"] >= 0.5
    quad_single = _evaluate_quadrants(ddf, "pair_id", "human_ok_pair")

    # Exact 2AFC pair-level 2x2 quadrants (n = 80 pairs)
    pair_rows = []
    for pid, grp in ddf.groupby("pair_id"):
        r_row = grp[grp["label"] == 0].iloc[0]
        a_row = grp[grp["label"] == 1].iloc[0]
        rec: dict[str, Any] = {
            "pair_id": int(pid),
            "pair_cat": str(r_row["pair_cat"]),
            "obj_cat": str(r_row["obj_cat"]),
            "human_acc_2afc": float(r_row["human_acc_2afc"]),
            "human_ok": bool(r_row["human_acc_2afc"] >= 0.5),
            "human_nss_pair": 0.5 * (float(r_row["human_nss"]) + float(a_row["human_nss"])),
        }
        for det in DETECTORS:
            rec[f"{det}_2afc_ok"] = bool(float(a_row[f"{det}_logit"]) > float(r_row[f"{det}_logit"]))
            rec[f"{det}_cv_nss_pair"] = 0.5 * (float(r_row[f"{det}_cv_nss"]) + float(a_row[f"{det}_cv_nss"]))
        pair_rows.append(rec)
    p2df = pd.DataFrame(pair_rows)

    quad_2afc: dict[str, Any] = {}
    for det in DETECTORS:
        h_ok = p2df["human_ok"].to_numpy()
        d_ok = p2df[f"{det}_2afc_ok"].to_numpy()
        q_masks = {
            "Both_Correct": h_ok & d_ok,
            "Human_Correct_AI_Wrong": h_ok & (~d_ok),
            "Human_Wrong_AI_Correct": (~h_ok) & d_ok,
            "Both_Wrong": (~h_ok) & (~d_ok),
        }
        qd = {}
        for qname, qm in q_masks.items():
            sub = p2df[qm]
            qd[qname] = {"n_pairs": 0} if len(sub) == 0 else {
                "n_pairs": int(len(sub)),
                "pair_cv_nss": _cluster_boot_stats(sub, "pair_id", f"{det}_cv_nss_pair"),
                "pair_human_nss": _cluster_boot_stats(sub, "pair_id", "human_nss_pair"),
            }
        quad_2afc[det] = qd

    # Continuous Spearman correlation with human_acc_2afc
    spearman_cont = {}
    for det in DETECTORS:
        r_all, p_all = spearmanr(ddf[f"{det}_cv_nss"], ddf["human_acc_2afc"])
        ai_s = ddf[ddf["label"] == 1]
        r_ai, p_ai = spearmanr(ai_s[f"{det}_cv_nss"], ai_s["human_acc_2afc"])
        spearman_cont[det] = {
            "nss_vs_human_acc_all": {"rho": round(float(r_all), 4), "p": float(f"{p_all:.3e}")},
            "nss_vs_human_acc_ai": {"rho": round(float(r_ai), 4), "p": float(f"{p_ai:.3e}")},
        }

    # Criterion A1 on Regime 2
    a1_per_det = {}
    a1_all_neg = True
    for det in DETECTORS:
        s = overall_summary[det]["cv"]
        pass_nss = (s["nss"]["point"] >= 0.25) or (s["nss"]["ci95"][1] >= 0.35)
        pass_cb = s["vs_cb_nss_ci95"][0] > 0.0
        pass_ratio = (s["human_capture_ratio"] >= 0.30) or (s["human_capture_ratio_ci95"][1] >= 0.40)
        det_pass = pass_nss and pass_cb and pass_ratio
        if det_pass:
            a1_all_neg = False
        a1_per_det[det] = {
            "nss_point": s["nss"]["point"],
            "nss_ci95": s["nss"]["ci95"],
            "vs_cb_ci95": s["vs_cb_nss_ci95"],
            "ratio_point": s["human_capture_ratio"],
            "ratio_ci95": s["human_capture_ratio_ci95"],
            "clears_criterion_a1": det_pass,
        }

    return {
        "overall": overall_summary,
        "stratifications": strats,
        "quadrants_single_image": quad_single,
        "quadrants_2afc_pairs": quad_2afc,
        "spearman_continuous": spearman_cont,
        "criteria": {
            "A1_null_spatial_alignment": "NEGATIVE (PASS NULL)" if a1_all_neg else "REJECT NULL (ALIGNMENT DETECTED)",
            "A1_details": a1_per_det,
        },
    }


def render_disagreement_gallery(bank: SeparableGaussianBank) -> list[str]:
    """Task 3: Render 6 clean multi-panel inspection figures (3 Cartella masked + 3 de Winter pairs)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    cdf = pd.read_parquet(OUT_DIR / "cartella_exp_a.parquet")
    cfix = pd.read_parquet("data/processed/cartella/fixations.parquet")
    cfix50 = cfix[cfix["is_ge_50ms"]]

    masked = cdf[cdf["mask_path"] != ""].copy()
    masked["misalign"] = masked["human_mim"] - masked["ufd_cv_mim"]

    uid_agree = str(masked.sort_values("ufd_cv_nss", ascending=False).iloc[0]["image_uid"])
    uid_misalign = str(masked[masked["image_uid"] != uid_agree].sort_values("misalign", ascending=False).iloc[0]["image_uid"])
    lbfs_pool = masked[(masked["mean_rating"] > 3.0) & (~masked["image_uid"].isin([uid_agree, uid_misalign]))]
    if len(lbfs_pool) == 0:
        lbfs_pool = masked[masked["mean_rating"] > 3.0]
    uid_lbfs = str(lbfs_pool.sort_values("human_mim", ascending=False).iloc[0]["image_uid"])

    cart_picks = [
        ("cartella_01_high_agreement", uid_agree),
        ("cartella_02_human_vs_ufd_misalign", uid_misalign),
        ("cartella_03_lbfs_fake", uid_lbfs),
    ]

    for fname_prefix, uid in cart_picks:
        row = cdf[cdf["image_uid"] == uid].iloc[0]
        img = np.asarray(Image.open(row["image_path"]).convert("RGB"))
        with Image.open(row["mask_path"]) as mim:
            mask = (np.asarray(mim) > 0).astype(float)
        h, w = int(row["height"]), int(row["width"])
        diag = float(row["diagonal"])

        f_sub = cfix50[cfix50["image_uid"] == uid]
        h_map = bank.blur_impulses(
            h, w,
            f_sub["y_int"].to_numpy(dtype=np.int64),
            f_sub["x_int"].to_numpy(dtype=np.int64),
            float(row["human_sigma_frac"]) * diag,
        )

        panels = [("Input + GT Mask", None, f"Likert={row['mean_rating']:.2f} | Area={100*row['mask_area_frac']:.1f}%")]
        panels.append(("Human Gaze (>=50ms)", h_map, f"H_NSS={row['human_nss']:.2f} | MiM={100*row['human_mim']:.1f}%"))
        for det, title in (("ufd", "UFD (CV)"), ("trufor", "TruFor (CV)"), ("imlvit", "IML-ViT (CV)")):
            raw = np.load(ATTR_ROOT / "cartella" / det / f"{uid}.npz")["attr"].astype(np.float32)
            sig_px = float(row[f"{det}_cv_sigma_frac"]) * diag
            sm = raw if sig_px == 0.0 else smooth_map_cv2(raw, sig_px)
            sub_lbl = f"p={row[f'{det}_prob']:.2f} | NSS={row[f'{det}_cv_nss']:.2f} | MiM={100*row[f'{det}_cv_mim']:.1f}%"
            panels.append((title, sm, sub_lbl))

        fig, axes = plt.subplots(1, len(panels), figsize=(20, 4.2), dpi=130)
        for ax, (ptitle, pmap, psub) in zip(axes, panels):
            ax.imshow(img)
            if pmap is not None:
                p_norm = (pmap - pmap.min()) / max(float(pmap.max() - pmap.min()), 1e-8)
                ax.imshow(p_norm, cmap="inferno", alpha=0.58)
            ax.contour(mask, levels=[0.5], colors=["#00e5ff"], linewidths=1.5)
            ax.set_title(f"{ptitle}\n{psub}", fontsize=9)
            ax.axis("off")
        fig.suptitle(f"Cartella Inspection: {uid} ({row['edit_type']})", fontsize=11)
        out_p = FIG_DIR / f"{fname_prefix}_{uid}.png"
        fig.savefig(out_p, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(out_p))

    # 3 de Winter pairs: 2 F2C human-trap pairs (hardest human errors) + 1 C2F pair
    ddf = pd.read_parquet(OUT_DIR / "dewinter_exp_a.parquet")
    dfix = pd.read_parquet("data/processed/dewinter/fixations.parquet")
    dfix100 = dfix[dfix["is_ge_100ms"]]

    pairs_meta = ddf[ddf["label"] == 0][["pair_id", "pair_cat", "obj_cat", "human_acc_2afc"]].copy()
    f2c_picks = pairs_meta[pairs_meta["pair_cat"] == "F2C"].sort_values("human_acc_2afc").head(2)["pair_id"].tolist()
    c2f_pick = pairs_meta[pairs_meta["pair_cat"] == "C2F"].sort_values("human_acc_2afc", ascending=False).head(1)["pair_id"].tolist()
    dw_picks = [
        ("dewinter_01_F2C_trap", int(f2c_picks[0])),
        ("dewinter_02_F2C_trap", int(f2c_picks[1])),
        ("dewinter_03_C2F_clear", int(c2f_pick[0])),
    ]

    for fname_prefix, pid in dw_picks:
        pair_rows = ddf[ddf["pair_id"] == pid].sort_values("label")
        fig, axes = plt.subplots(2, 5, figsize=(21, 7.6), dpi=130)
        for r_i, row in enumerate(pair_rows.itertuples()):
            img = np.asarray(Image.open(row.image_path).convert("RGB"))
            h, w = int(row.height), int(row.width)
            diag = float(row.diagonal)
            f_sub = dfix100[dfix100["image_uid"] == row.image_uid]
            h_map = bank.blur_impulses(
                h, w,
                f_sub["y_int"].to_numpy(dtype=np.int64),
                f_sub["x_int"].to_numpy(dtype=np.int64),
                float(row.human_sigma_frac) * diag,
            )
            side_tag = "Real" if row.label == 0 else "Midjourney AI"
            cols = [
                (f"{side_tag} ({row.realism_level})", None, f"{w}x{h} | n_fix={len(f_sub)}"),
                ("Human Gaze (>=100ms)", h_map, f"H_NSS={row.human_nss:.2f}"),
            ]
            for det, dtitle in (("ufd", "UFD (CV)"), ("safe", "SAFE (CV*)"), ("npr", "NPR (CV*)")):
                raw = np.load(ATTR_ROOT / "dewinter" / det / f"{row.image_uid}.npz")["attr"].astype(np.float32)
                sig_px = float(getattr(row, f"{det}_cv_sigma_frac")) * diag
                sm = raw if sig_px == 0.0 else smooth_map_cv2(raw, sig_px)
                z_v = float(getattr(row, f"{det}_logit"))
                nss_v = float(getattr(row, f"{det}_cv_nss"))
                ent_v = float(getattr(row, f"{det}_raw_entropy"))
                cols.append((dtitle, sm, f"z={z_v:+.2f} | NSS={nss_v:.2f} | H_ent={ent_v:.3f}"))

            for c_i, (ctitle, cmap_arr, csub) in enumerate(cols):
                ax = axes[r_i, c_i]
                ax.imshow(img)
                if cmap_arr is not None:
                    p_norm = (cmap_arr - cmap_arr.min()) / max(float(cmap_arr.max() - cmap_arr.min()), 1e-8)
                    ax.imshow(p_norm, cmap="inferno", alpha=0.58)
                ax.set_title(f"{ctitle}\n{csub}", fontsize=8.5)
                ax.axis("off")

        r0 = pair_rows.iloc[0]
        fig.suptitle(
            f"de Winter Pair #{pid:02d} ({r0['pair_cat']} / {r0['obj_cat']}) | "
            f"Human 2AFC Acc={100*r0['human_acc_2afc']:.1f}% (* = clean-PNG confound caveat)",
            fontsize=11,
        )
        out_p = FIG_DIR / f"{fname_prefix}_pair{pid:02d}.png"
        fig.savefig(out_p, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(out_p))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 Experiment A evaluation pipeline.")
    parser.add_argument("--from-parquets", action="store_true", help="Compute summaries & figures from cached parquets.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bank = SeparableGaussianBank()

    if args.from_parquets:
        cdf = pd.read_parquet(OUT_DIR / "cartella_exp_a.parquet")
        c_trials = pd.read_parquet("data/processed/cartella/trials.parquet")
        c_fix = pd.read_parquet("data/processed/cartella/fixations.parquet")
        ddf = pd.read_parquet(OUT_DIR / "dewinter_exp_a.parquet")
        cart_summary = summarize_cartella_from_df(cdf, c_trials, c_fix)
        dw_summary = summarize_dewinter_from_df(ddf)
    else:
        cart_summary = run_cartella_experiment_a(bank)
        dw_summary = run_dewinter_experiment_a(bank)
    figs = render_disagreement_gallery(bank)

    report = {
        "bootstrap_B": BOOTSTRAP_B,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "cartella": cart_summary,
        "dewinter": dw_summary,
        "gallery_figures": figs,
    }
    out_json = OUT_DIR / "experiment_a_report.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved {out_json} and {len(figs)} gallery figures.", flush=True)


if __name__ == "__main__":
    main()
