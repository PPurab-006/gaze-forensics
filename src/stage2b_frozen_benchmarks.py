"""Stage 2B §P1.0 frozen detector benchmarks (10k cluster bootstrap CIs) & forward-only speed profiler."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.detectors import DETECTOR_NAMES, load_detector

BOOTSTRAP_B = 10_000
BOOTSTRAP_SEED = 42
PRED_DIR = Path("outputs/cache/predictions")
OUT_DIR = Path("outputs/stage2b_benchmarks")


def _youden_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Deterministic training-fold threshold maximizing Youden's J = TPR - FPR."""
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = y_true[order].astype(np.int64)

    n_pos = int(y_sorted.sum())
    n_neg = len(y_sorted) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0

    # Candidate midpoints between distinct sorted scores + extremes
    uniq_s, first_idx = np.unique(s_sorted, return_index=True)
    # Count pos/neg strictly < score vs >= score
    cum_pos_before = np.zeros(len(uniq_s), dtype=np.float64)
    cum_neg_before = np.zeros(len(uniq_s), dtype=np.float64)
    total_pos_cum = np.concatenate(([0], np.cumsum(y_sorted)))
    total_neg_cum = np.concatenate(([0], np.cumsum(1 - y_sorted)))
    for i, idx in enumerate(first_idx):
        cum_pos_before[i] = total_pos_cum[idx]
        cum_neg_before[i] = total_neg_cum[idx]

    tpr = (n_pos - cum_pos_before) / n_pos
    fpr = (n_neg - cum_neg_before) / n_neg
    j_vals = tpr - fpr
    best_i = int(np.argmax(j_vals))
    if best_i == 0:
        return float(uniq_s[0] - 1e-6)
    return float(0.5 * (uniq_s[best_i - 1] + uniq_s[best_i]))


def _vectorized_weighted_auroc_ap(
    y_true: np.ndarray,
    scores: np.ndarray,
    weight_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact tie-aware vectorized AUROC & step-AP across B bootstrap sample-weight rows."""
    order = np.argsort(-scores, kind="mergesort")
    s_desc = scores[order]
    y_desc = y_true[order]
    w_desc = weight_mat[:, order].astype(np.float64)  # [B, N]

    # Collapse exact ties into distinct descending score groups
    distinct = np.flatnonzero(np.diff(s_desc) != 0)
    ends = np.concatenate([distinct, [len(s_desc) - 1]])
    starts = np.concatenate([[0], distinct + 1])

    n_grp = len(starts)
    # Sum weighted positives and total weights per distinct score threshold group
    grp_pos = np.empty((weight_mat.shape[0], n_grp), dtype=np.float64)
    grp_neg = np.empty((weight_mat.shape[0], n_grp), dtype=np.float64)
    y_pos_mask = y_desc == 1
    y_neg_mask = ~y_pos_mask
    for g, (st, en) in enumerate(zip(starts, ends)):
        sl = slice(st, en + 1)
        grp_pos[:, g] = w_desc[:, sl][:, y_pos_mask[sl]].sum(axis=1)
        grp_neg[:, g] = w_desc[:, sl][:, y_neg_mask[sl]].sum(axis=1)

    tps = np.cumsum(grp_pos, axis=1)
    fps = np.cumsum(grp_neg, axis=1)
    tot_pos = tps[:, -1:]
    tot_neg = fps[:, -1:]
    valid = (tot_pos[:, 0] > 0) & (tot_neg[:, 0] > 0)

    tpr = tps / np.maximum(tot_pos, 1e-12)
    fpr = fps / np.maximum(tot_neg, 1e-12)
    tpr_pad = np.concatenate([np.zeros((weight_mat.shape[0], 1)), tpr], axis=1)
    fpr_pad = np.concatenate([np.zeros((weight_mat.shape[0], 1)), fpr], axis=1)
    aurocs = np.sum(np.diff(fpr_pad, axis=1) * 0.5 * (tpr_pad[:, 1:] + tpr_pad[:, :-1]), axis=1)

    prec = tps / np.maximum(tps + fps, 1e-12)
    aps = np.sum(np.diff(tpr_pad, axis=1) * prec, axis=1)
    aurocs[~valid] = np.nan
    aps[~valid] = np.nan
    return aurocs, aps


def cluster_bootstrap_binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    clusters: np.ndarray,
    oof_preds: np.ndarray,
    default_preds: np.ndarray,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute point estimates & 10,000-cluster-bootstrap 95% CIs for AUROC, AP, and accuracies."""
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    clusters = np.asarray(clusters)
    oof_preds = np.asarray(oof_preds, dtype=np.int64)
    default_preds = np.asarray(default_preds, dtype=np.int64)

    pt_auroc = float(roc_auc_score(y_true, scores))
    pt_ap = float(average_precision_score(y_true, scores))
    pt_acc_def = float(np.mean(default_preds == y_true))
    pt_acc_oof = float(np.mean(oof_preds == y_true))

    uniq_clusters, inv = np.unique(clusters, return_inverse=True)
    n_clust = len(uniq_clusters)
    cluster_indices = [np.flatnonzero(inv == c) for c in range(n_clust)]
    cluster_lens = np.array([len(ix) for ix in cluster_indices], dtype=np.float64)
    cluster_def_hits = np.array([float((default_preds[ix] == y_true[ix]).sum()) for ix in cluster_indices])
    cluster_oof_hits = np.array([float((oof_preds[ix] == y_true[ix]).sum()) for ix in cluster_indices])

    rng = np.random.default_rng(seed)
    boot_mat = rng.integers(0, n_clust, size=(n_boot, n_clust))

    # Exact cluster multiplicities [B, n_clust] mapped to sample weights [B, N]
    clust_counts = np.zeros((n_boot, n_clust), dtype=np.int32)
    rows_idx = np.arange(n_boot)[:, None]
    np.add.at(clust_counts, (rows_idx, boot_mat), 1)
    sample_weights = clust_counts[:, inv]

    boot_lens = (clust_counts * cluster_lens).sum(axis=1)
    boot_def = (clust_counts * cluster_def_hits).sum(axis=1) / boot_lens
    boot_oof = (clust_counts * cluster_oof_hits).sum(axis=1) / boot_lens
    boot_auroc, boot_ap = _vectorized_weighted_auroc_ap(y_true, scores, sample_weights)

    def _ci(arr: np.ndarray) -> list[float]:
        valid = arr[np.isfinite(arr)]
        return [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))]

    return {
        "n_images": int(len(y_true)),
        "n_clusters": int(n_clust),
        "auroc": {"point": round(pt_auroc, 4), "ci95": [round(x, 4) for x in _ci(boot_auroc)]},
        "ap": {"point": round(pt_ap, 4), "ci95": [round(x, 4) for x in _ci(boot_ap)]},
        "acc_default_p05": {"point": round(pt_acc_def, 4), "ci95": [round(x, 4) for x in _ci(boot_def)]},
        "acc_oof_youden": {"point": round(pt_acc_oof, 4), "ci95": [round(x, 4) for x in _ci(boot_oof)]},
    }


def _oof_youden_predictions(y_true: np.ndarray, scores: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Compute strictly out-of-fold Youden-J binary predictions across folds 0..4."""
    oof_preds = np.zeros(len(y_true), dtype=np.int64)
    for f in range(5):
        tr = folds != f
        te = folds == f
        theta = _youden_threshold(y_true[tr], scores[tr])
        oof_preds[te] = (scores[te] >= theta).astype(np.int64)
    return oof_preds


def _evaluate_slice(df: pd.DataFrame, cluster_col: str, score_col: str) -> dict[str, Any]:
    y = df["label"].to_numpy(dtype=np.int64)
    s = df[score_col].to_numpy(dtype=np.float64)
    c = df[cluster_col].to_numpy()
    folds = df["fold"].to_numpy(dtype=np.int64)
    oof_preds = _oof_youden_predictions(y, s, folds)
    def_preds = (s > 0.0).astype(np.int64)
    return cluster_bootstrap_binary_metrics(y, s, c, oof_preds, def_preds)


def _cluster_boot_mean_ci(vals: np.ndarray, n_boot: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    vals = np.asarray(vals, dtype=np.float64)
    n = len(vals)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = vals[boot_idx].mean(axis=1)
    return {
        "n": int(n),
        "point": round(float(vals.mean()), 4),
        "ci95": [round(float(np.percentile(boot_means, 2.5)), 4), round(float(np.percentile(boot_means, 97.5)), 4)],
    }


def compute_all_benchmarks() -> dict[str, Any]:
    """Compute all Cartella + de Winter §P1.0 frozen benchmarks."""
    c_df = pd.read_parquet(PRED_DIR / "cartella.parquet")
    d_df = pd.read_parquet(PRED_DIR / "dewinter.parquet")

    score_cols = {
        "ufd": "ufd_logit",
        "npr": "npr_logit",
        "safe": "safe_logit",
        "trufor": "trufor_logit",
        "imlvit": "imlvit_logit",
        "ufd_max_tile": "ufd_max_tile_logit",
        "ufd_full_224": "ufd_full_resize_224_logit",
        "imlvit_gmax": "imlvit_global_max_logit",
        "imlvit_gmean": "imlvit_global_mean_logit",
    }

    cartella_slices = {
        "overall": c_df,
        "pix2pix_vs_orig": c_df[c_df["edit_type"].isin(["original", "pix2pix_magicbrush"])],
        "semantic_agnostic_vs_orig": c_df[c_df["edit_type"].isin(["original", "semantic_agnostic"])],
        "semantic_aware_vs_orig": c_df[c_df["edit_type"].isin(["original", "semantic_aware"])],
        "zero_overlap_ADE_LHQ": c_df[c_df["source_dataset"].isin(["ADE", "LHQ"])],
        "overlap_diag_COCO": c_df[c_df["source_dataset"] == "COCO"],
    }

    cartella_res: dict[str, Any] = {}
    for slice_name, sub in cartella_slices.items():
        cartella_res[slice_name] = {
            m: _evaluate_slice(sub, "scene_id", col) for m, col in score_cols.items()
        }

    dewinter_slices = {
        "overall": d_df,
        "car": d_df[d_df["obj_cat"] == "car"],
        "building": d_df[d_df["obj_cat"] == "building"],
    }
    dewinter_single: dict[str, Any] = {}
    for slice_name, sub in dewinter_slices.items():
        dewinter_single[slice_name] = {
            m: _evaluate_slice(sub, "pair_id", col) for m, col in score_cols.items()
        }

    # Exact de Winter Pair-Level 2AFC Argmax Benchmark (n = 80 pairs)
    pair_rows: list[dict[str, Any]] = []
    for pair_id, grp in d_df.groupby("pair_id"):
        real_row = grp[grp["label"] == 0].iloc[0]
        ai_row = grp[grp["label"] == 1].iloc[0]
        rec: dict[str, Any] = {
            "pair_id": int(pair_id),
            "pair_cat": str(real_row["pair_cat"]),
            "obj_cat": str(real_row["obj_cat"]),
            "fold": int(real_row["fold"]),
            "human_2afc_acc": float(real_row["human_acc_2afc"]),
            "human_2afc_acc_all": float(real_row["human_acc_2afc_all"]),
        }
        for m, col in score_cols.items():
            z_real = float(real_row[col])
            z_ai = float(ai_row[col])
            rec[f"{m}_2afc_acc"] = 1.0 if z_ai > z_real else (0.5 if z_ai == z_real else 0.0)
            rec[f"{m}_2afc_margin"] = abs(z_ai - z_real)
        pair_rows.append(rec)
    pairs_df = pd.DataFrame(pair_rows).sort_values("pair_id").reset_index(drop=True)

    dewinter_2afc: dict[str, Any] = {}
    pair_subsets = {
        "overall": pairs_df,
        "C2F": pairs_df[pairs_df["pair_cat"] == "C2F"],
        "C2C": pairs_df[pairs_df["pair_cat"] == "C2C"],
        "F2F": pairs_df[pairs_df["pair_cat"] == "F2F"],
        "F2C": pairs_df[pairs_df["pair_cat"] == "F2C"],
        "car": pairs_df[pairs_df["obj_cat"] == "car"],
        "building": pairs_df[pairs_df["obj_cat"] == "building"],
    }
    for sub_name, sub_p in pair_subsets.items():
        entry: dict[str, Any] = {
            "human_valid": _cluster_boot_mean_ci(sub_p["human_2afc_acc"].to_numpy()),
            "human_all": _cluster_boot_mean_ci(sub_p["human_2afc_acc_all"].to_numpy()),
        }
        for m in score_cols:
            entry[m] = _cluster_boot_mean_ci(sub_p[f"{m}_2afc_acc"].to_numpy())
        dewinter_2afc[sub_name] = entry

    return {
        "bootstrap_B": BOOTSTRAP_B,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "cartella_single": cartella_res,
        "dewinter_single": dewinter_single,
        "dewinter_2afc": dewinter_2afc,
    }


def benchmark_forward_only(device: str = "cuda") -> list[dict[str, Any]]:
    """Profile score-only forward inference speed (no Grad-CAM backward) on 1024x1024 and 1344x896."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    img_1024 = rng.integers(0, 256, size=(1024, 1024, 3), dtype=np.uint8)
    img_1344 = rng.integers(0, 256, size=(896, 1344, 3), dtype=np.uint8)

    configs: list[tuple[str, bool]] = [(m, False) for m in DETECTOR_NAMES] + [("ufd", True)]
    rows: list[dict[str, Any]] = []

    for det_name, use_fp16 in configs:
        det = load_detector(det_name, device=device, use_fp16=use_fp16)
        try:
            for label, img in (("1024x1024", img_1024), ("1344x896", img_1344)):
                if torch.cuda.is_available() and device.startswith("cuda"):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                # Warmup
                _ = det.predict_score_only(img)
                times_ms = []
                for _ in range(3):
                    if torch.cuda.is_available() and device.startswith("cuda"):
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    _ = det.predict_score_only(img)
                    if torch.cuda.is_available() and device.startswith("cuda"):
                        torch.cuda.synchronize()
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                vram = (
                    torch.cuda.max_memory_allocated() / (1024 ** 2)
                    if torch.cuda.is_available() and device.startswith("cuda")
                    else 0.0
                )
                rows.append(
                    {
                        "detector": det_name,
                        "fp16": use_fp16,
                        "size": label,
                        "mean_ms": round(float(np.mean(times_ms)), 2),
                        "min_ms": round(float(np.min(times_ms)), 2),
                        "peak_vram_mib": round(float(vram), 1),
                    }
                )
        finally:
            del det
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2B §P1.0 frozen benchmarks + forward-only profiler.")
    parser.add_argument("--forward-only", action="store_true", help="Only run forward-only timing benchmark.")
    parser.add_argument("--benchmarks-only", action="store_true", help="Only compute §P1.0 tables from cache.")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {}

    if not args.benchmarks_only:
        print("Running forward-only (no Grad-CAM backward) timing benchmark...", flush=True)
        fwd = benchmark_forward_only(device=args.device)
        result["forward_only_timing"] = fwd
        with open(OUT_DIR / "forward_only_timing.json", "w") as f:
            json.dump(fwd, f, indent=2)
        for r in fwd:
            print(f"  {r['detector']:7s} fp16={str(r['fp16']):5s} {r['size']:9s} -> {r['mean_ms']:7.1f} ms | {r['peak_vram_mib']:.1f} MiB")

    if not args.forward_only:
        print("Computing §P1.0 frozen detection benchmarks (B=10,000 cluster bootstrap)...", flush=True)
        bench = compute_all_benchmarks()
        result.update(bench)
        with open(OUT_DIR / "frozen_benchmarks.json", "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved {OUT_DIR / 'frozen_benchmarks.json'}")


if __name__ == "__main__":
    main()
