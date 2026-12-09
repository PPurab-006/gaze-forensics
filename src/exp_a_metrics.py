"""Experiment A metric engine strictly matching PROTOCOL.md §A.1-A.2."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, uniform_filter

SIGMA_GRID_FRACS = (0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08)
SIGMA_HUMAN_FRACS = (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08)
CB_SIGMAS = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12)
CB_GRID_SIZE = 128


def normalize_map(s_map: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return zero-mean unit-std map and whether map is degenerate/constant."""
    s = np.asarray(s_map, dtype=np.float64)
    mu = float(s.mean())
    sd = float(s.std())
    if sd <= 1e-12:
        return np.zeros_like(s, dtype=np.float64), True
    return (s - mu) / max(sd, 1e-8), False


def smooth_map_cv2(s_map: np.ndarray, sigma_px: float) -> np.ndarray:
    """Fast Gaussian blur matching scipy.ndimage.gaussian_filter(..., mode='reflect') to <1e-7."""
    if sigma_px <= 0.0:
        return np.asarray(s_map, dtype=np.float32)
    arr = np.asarray(s_map, dtype=np.float32)
    return cv2.GaussianBlur(arr, ksize=(0, 0), sigmaX=float(sigma_px), sigmaY=float(sigma_px), borderType=cv2.BORDER_REFLECT)


def exact_uniform_auc(sorted_flat: np.ndarray, xs: np.ndarray, ys: np.ndarray, raw_map: np.ndarray) -> float:
    """Exact tie-aware uniform-negative Borji/MIT AUC over all image pixels (zero MC noise)."""
    if len(xs) == 0:
        return 0.5
    # Unique fixated pixels per observer j (PROTOCOL.md §A.1 #3)
    yx = np.unique(np.stack([ys, xs], axis=1), axis=0)
    vals = raw_map[yx[:, 0], yx[:, 1]]
    n_lt = np.searchsorted(sorted_flat, vals, side="left")
    n_le = np.searchsorted(sorted_flat, vals, side="right")
    hw = float(sorted_flat.size)
    return float(np.mean(0.5 * (n_lt + n_le) / hw))


def exact_nss(s_hat: np.ndarray, is_const: bool, xs: np.ndarray, ys: np.ndarray) -> float:
    """Exact NSS at held-out observer fixations (y=row, x=col)."""
    if is_const or len(xs) == 0:
        return 0.0
    return float(np.mean(s_hat[ys, xs]))


def exact_cc_from_maps(s_hat: np.ndarray, is_const: bool, t_map: np.ndarray) -> float:
    """Exact Pearson CC between normalized S_hat and target map T."""
    if is_const:
        return 0.0
    t = np.asarray(t_map, dtype=np.float64)
    t_sd = float(t.std())
    if t_sd <= 1e-12:
        return 0.0
    # sum(S_hat * (t - t_mean)) == sum(S_hat * t) because mean(S_hat) == 0
    return float(np.mean(s_hat * t) / t_sd)


class SeparableGaussianBank:
    """Exact 1D-reflected Gaussian impulse bank matching scipy.ndimage.gaussian_filter(..., mode='reflect')."""

    def __init__(self) -> None:
        self._banks: dict[tuple[int, float], np.ndarray] = {}

    def get_bank(self, length: int, sigma_px: float) -> np.ndarray:
        key = (int(length), round(float(sigma_px), 6))
        if key not in self._banks:
            if len(self._banks) >= 32:
                self._banks.clear()
            eye = np.eye(length, dtype=np.float64)
            self._banks[key] = gaussian_filter1d(eye, sigma=float(sigma_px), axis=0, mode="reflect")
        return self._banks[key]

    def blur_impulses(self, height: int, width: int, ys: np.ndarray, xs: np.ndarray, sigma_px: float) -> np.ndarray:
        """Exact Gaussian blur of sum_k delta(y_k, x_k) without rounding error."""
        if len(ys) == 0:
            return np.zeros((height, width), dtype=np.float64)
        ky = self.get_bank(height, sigma_px)
        kx = self.get_bank(width, sigma_px)
        return ky[:, ys] @ kx[:, xs].T

    def exact_obs_blur_stats_for_image(
        self,
        height: int,
        width: int,
        obs_yx: list[tuple[np.ndarray, np.ndarray]],
        sigma_px: float,
    ) -> dict[str, Any]:
        """Precompute G_all and fast dot products for exact LOO NSS & CC without O(M*HW) copies."""
        ky = self.get_bank(height, sigma_px)
        kx = self.get_bank(width, sigma_px)
        all_ys = np.concatenate([yx[0] for yx in obs_yx])
        all_xs = np.concatenate([yx[1] for yx in obs_yx])
        g_all = ky[:, all_ys] @ kx[:, all_xs].T
        sum_g_all = float(g_all.sum())
        sum_sq_g_all = float(np.sum(g_all * g_all))

        # Precompute smoothed g_all at impulse basis for fast <G_all, T_j> lookup:
        # <G_all, k_y[:, ys] @ k_x[:, xs].T> == sum_k (ky.T @ g_all @ kx)[ys[k], xs[k]]
        #Wait: compute ky.T @ g_all once per image (~1ms) then dot kx[:, xs] per observer (~0.01ms)!
        kyT_g_all = ky.T @ g_all  # [H, W]

        return {
            "height": height,
            "width": width,
            "sigma_px": sigma_px,
            "ky": ky,
            "kx": kx,
            "g_all": g_all,
            "sum_g_all": sum_g_all,
            "sum_sq_g_all": sum_sq_g_all,
            "kyT_g_all": kyT_g_all,
        }

    def loo_nss_for_observer(
        self,
        stats: dict[str, Any],
        ys: np.ndarray,
        xs: np.ndarray,
    ) -> float:
        """Compute exact LOO Human Ceiling NSS(H_{i,-j}; F_{i,j}) in O(|F_{i,j}|^2) memory."""
        if len(ys) == 0:
            return 0.0
        ky = stats["ky"]
        kx = stats["kx"]
        hw = float(stats["height"] * stats["width"])
        ky_j = ky[:, ys]  # [H, n_j]
        kx_j = kx[:, xs]  # [W, n_j]

        # T_j = ky_j @ kx_j.T
        sum_tj = float(ky_j.sum(axis=0) @ kx_j.sum(axis=0))
        sum_h = stats["sum_g_all"] - sum_tj

        # <T_j, T_j> = sum((ky_j.T @ ky_j) * (kx_j.T @ kx_j))
        gram_y = ky_j.T @ ky_j
        gram_x = kx_j.T @ kx_j
        sum_sq_tj = float(np.sum(gram_y * gram_x))

        # <G_all, T_j> = sum( (ky_j.T @ G_all) * kx_j.T )
        dot_all_tj = float(np.sum(stats["kyT_g_all"][ys, :] * kx_j.T))

        sum_sq_h = stats["sum_sq_g_all"] - 2.0 * dot_all_tj + sum_sq_tj
        mean_h = sum_h / hw
        var_h = max(0.0, sum_sq_h / hw - mean_h * mean_h)
        std_h = math.sqrt(var_h)
        if std_h <= 1e-12:
            return 0.0

        # H_{i,-j}[ys, xs] = G_all[ys, xs] - rowsum_k(ky[ys, ys] * kx[xs, xs])
        g_all_vals = stats["g_all"][ys, xs]
        tj_vals = np.sum(ky[ys, :][:, ys] * kx[xs, :][:, xs], axis=1)
        h_vals = g_all_vals - tj_vals
        return float(np.mean((h_vals - mean_h) / max(std_h, 1e-8)))

    def cc_vector_against_single_observers(
        self,
        s_hat: np.ndarray,
        is_const: bool,
        stats: dict[str, Any],
        obs_yx: list[tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        """Exact Pearson CC of S_hat against every single-observer T_{i,j} in O(M * |F_{i,j}|)."""
        return self.cc_vector_against_single_observers_params(
            s_hat, is_const, stats["height"], stats["width"], stats["sigma_px"], obs_yx
        )

    def cc_vector_against_single_observers_params(
        self,
        s_hat: np.ndarray,
        is_const: bool,
        height: int,
        width: int,
        sigma_px: float,
        obs_yx: list[tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        """Low-memory exact Pearson CC of S_hat against every single-observer T_{i,j}."""
        m = len(obs_yx)
        if is_const:
            return np.zeros(m, dtype=np.float64)
        ky = self.get_bank(height, sigma_px)
        kx = self.get_bank(width, sigma_px)
        hw = float(height * width)
        kyT_shat = ky.T @ s_hat  # [H, W] computed once per (image, model)
        ccs = np.zeros(m, dtype=np.float64)
        for j, (ys, xs) in enumerate(obs_yx):
            if len(ys) == 0:
                continue
            ky_j = ky[:, ys]
            kx_j = kx[:, xs]
            sum_tj = float(ky_j.sum(axis=0) @ kx_j.sum(axis=0))
            sum_sq_tj = float(np.sum((ky_j.T @ ky_j) * (kx_j.T @ kx_j)))
            mean_t = sum_tj / hw
            var_t = max(0.0, sum_sq_tj / hw - mean_t * mean_t)
            if var_t <= 1e-12:
                continue
            dot_shat_tj = float(np.sum(kyT_shat[ys, :] * kx_j.T))
            ccs[j] = (dot_shat_tj / hw) / math.sqrt(var_t)
        return ccs


def compute_spectral_residual_map(image_path: str | np.ndarray | Image.Image, shorter_side: int = 64) -> np.ndarray:
    """Deterministic pure-NumPy/SciPy Hou & Zhang (2007) Spectral Residual saliency map."""
    if isinstance(image_path, np.ndarray):
        rgb = Image.fromarray(image_path).convert("RGB")
    elif isinstance(image_path, Image.Image):
        rgb = image_path.convert("RGB")
    else:
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
    w, h = rgb.size
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    if h <= w:
        hs = shorter_side
        ws = max(8, int(round(w * (shorter_side / float(h)))))
    else:
        ws = shorter_side
        hs = max(8, int(round(h * (shorter_side / float(w)))))

    ten_g = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)
    gray_small = F.interpolate(ten_g, size=(hs, ws), mode="bilinear", align_corners=False)[0, 0].numpy()

    fft = np.fft.fft2(gray_small)
    log_amp = np.log(np.maximum(np.abs(fft), 1e-12))
    phase = np.angle(fft)
    avg_log_amp = uniform_filter(log_amp, size=3, mode="nearest")
    sr = log_amp - avg_log_amp
    sal_small = np.abs(np.fft.ifft2(np.exp(sr + 1j * phase))) ** 2

    ten_s = torch.from_numpy(sal_small).unsqueeze(0).unsqueeze(0)
    sal_full = F.interpolate(ten_s, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()
    return np.maximum(sal_full.astype(np.float32), 0.0)


def compute_normalized_entropy(s_map: np.ndarray) -> float:
    """Normalized Shannon entropy in [0, 1] of non-negative attribution map."""
    s_pos = np.maximum(np.asarray(s_map, dtype=np.float64), 0.0).ravel()
    total = float(s_pos.sum())
    if total <= 1e-12:
        return 1.0
    p = s_pos / total
    p_nz = p[p > 0.0]
    h_bits = -float(np.sum(p_nz * np.log(p_nz)))
    return float(h_bits / math.log(float(len(p))))


def compute_gt_mask_alignment(s_map: np.ndarray, mask_bool: np.ndarray) -> dict[str, float]:
    """Compute Mass-in-Mask, Delta-MiM, and area-matched IoU@GT-area on binary GT mask."""
    mask = np.asarray(mask_bool, dtype=bool).ravel()
    area = int(mask.sum())
    n_pix = mask.size
    area_frac = float(area / n_pix)
    s_pos = np.maximum(np.asarray(s_map, dtype=np.float64), 0.0).ravel()
    s_sum = float(s_pos.sum())
    if s_sum <= 1e-12 or area == 0:
        return {"mim": area_frac, "delta_mim": 0.0, "iou_gt_area": 0.0}

    mim = float(s_pos[mask].sum() / s_sum)
    delta_mim = float(mim - area_frac)

    # Deterministic top-A_i pixels (tie-break stably via mergesort)
    order = np.argsort(-s_pos, kind="mergesort")
    pred_mask = np.zeros(n_pix, dtype=bool)
    pred_mask[order[:area]] = True
    inter = int(np.sum(pred_mask & mask))
    union = int(np.sum(pred_mask | mask))
    iou = float(inter / union) if union > 0 else 0.0
    return {"mim": mim, "delta_mim": delta_mim, "iou_gt_area": iou}


def resample_grid_to_image(grid_2d: np.ndarray, height: int, width: int) -> np.ndarray:
    """Bilinearly resample a 128x128 normalized CB grid onto (height, width)."""
    t = torch.from_numpy(np.asarray(grid_2d, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    out = F.interpolate(t, size=(int(height), int(width)), mode="bilinear", align_corners=False)[0, 0]
    return out.numpy()


def build_cluster_cb_histograms(
    images_df: pd.DataFrame,
    fix_df: pd.DataFrame,
    cluster_col: str,
    grid_size: int = CB_GRID_SIZE,
) -> dict[Any, np.ndarray]:
    """Bin fractional fixation coordinates (x/W, y/H) onto 128x128 histograms per cluster."""
    merged = fix_df[["image_uid", "x_px", "y_px"]].merge(
        images_df[["image_uid", cluster_col, "width", "height"]], on="image_uid", how="left"
    )
    hists: dict[Any, np.ndarray] = {c: np.zeros((grid_size, grid_size), dtype=np.float64) for c in images_df[cluster_col].unique()}
    u = np.clip((merged["x_px"].to_numpy(dtype=np.float64) / merged["width"].to_numpy(dtype=np.float64) * grid_size).astype(np.int64), 0, grid_size - 1)
    v = np.clip((merged["y_px"].to_numpy(dtype=np.float64) / merged["height"].to_numpy(dtype=np.float64) * grid_size).astype(np.int64), 0, grid_size - 1)
    clusters = merged[cluster_col].to_numpy()
    for ci in hists:
        m = clusters == ci
        if np.any(m):
            np.add.at(hists[ci], (v[m], u[m]), 1.0)
    return hists


def fit_and_eval_cb_loco_cv(
    images_df: pd.DataFrame,
    obs_fix_by_image: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    cluster_hists: dict[Any, np.ndarray],
    cluster_col: str,
    human_sigma_by_image: dict[str, float] | None = None,
    gaussian_bank: SeparableGaussianBank | None = None,
) -> dict[str, Any]:
    """Nested LOCO CB bandwidth selection per fold + full held-out scoring (NSS, CC, AUC)."""
    grid_size = CB_GRID_SIZE
    h_all = np.sum(list(cluster_hists.values()), axis=0)
    sig_list = list(CB_SIGMAS)

    # Pre-blur raw histograms per cluster? Faster: blur h_all and each cluster hist_c linearly!
    # G_sig(h_all - hist_c) == G_sig(h_all) - G_sig(hist_c) by linearity of Gaussian convolution!
    blurred_by_sig_cluster: dict[float, dict[Any, np.ndarray]] = {}
    blurred_fold_train_by_sig: dict[tuple[int, float], dict[Any, np.ndarray]] = {}

    unique_clusters_by_fold = {
        f: set(images_df.loc[images_df["fold"] == f, cluster_col].unique()) for f in range(5)
    }

    for sig in sig_list:
        sig_grid = sig * float(grid_size)
        g_all = gaussian_filter(h_all, sigma=sig_grid, mode="reflect")
        g_clust = {c: gaussian_filter(ch, sigma=sig_grid, mode="reflect") for c, ch in cluster_hists.items()}
        blurred_by_sig_cluster[sig] = {c: np.maximum(g_all - g_clust[c], 0.0) for c in cluster_hists}
        for f in range(5):
            test_cs = unique_clusters_by_fold[f]
            g_train_sum = sum((g_clust[c] for c in cluster_hists if c not in test_cs), np.zeros((grid_size, grid_size)))
            blurred_fold_train_by_sig[(f, sig)] = {
                c: np.maximum(g_train_sum - g_clust[c], 0.0) for c in cluster_hists if c not in test_cs
            }

    # Precompute per-(image, sig) training NSS for fast fold selection
    rows_meta = images_df[["image_uid", cluster_col, "width", "height", "fold"]].to_dict(orient="records")
    # Cache resampled CB maps by (cluster_id, width, height, sig) since all images of same dims share CB(c)
    fold_sigmas: dict[int, float] = {}
    for f in range(5):
        best_sig = sig_list[0]
        best_nss = -1e9
        for sig in sig_list:
            train_grids = blurred_fold_train_by_sig[(f, sig)]
            resamp_cache: dict[tuple[Any, int, int], tuple[np.ndarray, bool]] = {}
            nss_vals = []
            for r in rows_meta:
                if r["fold"] == f:
                    continue
                c = r[cluster_col]
                w, h = int(r["width"]), int(r["height"])
                key = (c, h, w)
                if key not in resamp_cache:
                    m_hw = resample_grid_to_image(train_grids[c], h, w)
                    resamp_cache[key] = normalize_map(m_hw)
                s_hat, is_c = resamp_cache[key]
                obs_list = obs_fix_by_image[r["image_uid"]]
                nss_vals.append(float(np.mean([exact_nss(s_hat, is_c, xs, ys) for ys, xs in obs_list])))
            mean_nss = float(np.mean(nss_vals))
            if mean_nss > best_nss:
                best_nss = mean_nss
                best_sig = sig
        fold_sigmas[f] = best_sig

    # Evaluate held-out images strictly using LOCO map (all other clusters) at fold_sigmas[f]
    per_image: dict[str, dict[str, float]] = {}
    resamp_eval_cache: dict[tuple[Any, int, int, float], np.ndarray] = {}
    for r in rows_meta:
        uid = r["image_uid"]
        c = r[cluster_col]
        w, h = int(r["width"]), int(r["height"])
        sig = fold_sigmas[int(r["fold"])]
        key = (c, h, w, sig)
        if key not in resamp_eval_cache:
            resamp_eval_cache[key] = resample_grid_to_image(blurred_by_sig_cluster[sig][c], h, w)
        cb_map = resamp_eval_cache[key]
        s_hat, is_c = normalize_map(cb_map)
        sorted_flat = np.sort(cb_map.astype(np.float64).ravel())
        obs_list = obs_fix_by_image[uid]

        nss_obs = np.array([exact_nss(s_hat, is_c, xs, ys) for ys, xs in obs_list], dtype=np.float64)
        auc_obs = np.array([exact_uniform_auc(sorted_flat, xs, ys, cb_map) for ys, xs in obs_list], dtype=np.float64)

        if human_sigma_by_image is not None and gaussian_bank is not None and uid in human_sigma_by_image:
            sig_h_px = float(human_sigma_by_image[uid])
            cc_obs = gaussian_bank.cc_vector_against_single_observers_params(
                s_hat, is_c, h, w, sig_h_px, obs_list
            )
            all_y = np.concatenate([o[0] for o in obs_list])
            all_x = np.concatenate([o[1] for o in obs_list])
            g_all = gaussian_bank.blur_impulses(h, w, all_y, all_x, sig_h_px)
            cc_pooled = exact_cc_from_maps(s_hat, is_c, g_all)
        else:
            cc_obs = np.zeros(len(obs_list), dtype=np.float64)
            cc_pooled = 0.0

        per_image[uid] = {
            "cb_nss": float(nss_obs.mean()),
            "cb_cc": float(cc_obs.mean()),
            "cb_cc_pooled": float(cc_pooled),
            "cb_auc": float(auc_obs.mean()),
            "cb_sigma": float(sig),
        }
    return {"fold_sigmas": fold_sigmas, "per_image": per_image}
