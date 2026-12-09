"""Unit tests for Experiment A metric engine verifying coordinates, zero-leakage, LOO parity, and edge cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

from exp_a_metrics import (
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
)


def test_coordinate_orientation_constant_guard_and_exact_auc() -> None:
    # Asymmetric shape (H=60, W=100) catches any (x, y) vs (row, col) swap immediately
    h, w = 60, 100
    s_map = np.zeros((h, w), dtype=np.float64)
    # Place hotspot ONLY at row y=12, col x=82 (outside symmetric range [0,60))
    s_map[12, 82] = 10.0
    s_map[13, 82] = 5.0
    s_map[12, 83] = 5.0

    s_hat, is_const = normalize_map(s_map)
    assert not is_const
    xs = np.array([82, 82], dtype=np.int64)
    ys = np.array([12, 13], dtype=np.int64)
    nss_val = exact_nss(s_hat, is_const, xs, ys)
    assert nss_val > 5.0

    # Exact uniform AUC vs naive sklearn all-pixel reference (including ties at 0.0 and duplicate fixation)
    xs_dup = np.array([82, 82, 10], dtype=np.int64)
    ys_dup = np.array([12, 12, 50], dtype=np.int64)
    sorted_flat = np.sort(s_map.ravel())
    auc_fast = exact_uniform_auc(sorted_flat, xs_dup, ys_dup, s_map)

    yx_uniq = np.array([[12, 82], [50, 10]])
    pos_vals = s_map[yx_uniq[:, 0], yx_uniq[:, 1]]
    y_sk = np.concatenate([np.ones(len(pos_vals)), np.zeros(h * w)])
    s_sk = np.concatenate([pos_vals, s_map.ravel()])
    auc_sk = float(roc_auc_score(y_sk, s_sk))
    assert abs(auc_fast - auc_sk) < 1e-12

    # Constant / zero-map edge case: NSS=0.0, CC=0.0, AUC=0.5
    zero_map = np.zeros((h, w), dtype=np.float64)
    z_hat, z_const = normalize_map(zero_map)
    assert z_const
    assert exact_nss(z_hat, z_const, xs, ys) == 0.0
    assert exact_cc_from_maps(z_hat, z_const, s_map) == 0.0
    assert exact_uniform_auc(np.sort(zero_map.ravel()), xs, ys, zero_map) == 0.5


def test_linear_decomposition_human_ceiling_and_cc_parity() -> None:
    # Verify SeparableGaussianBank matches dense scipy gaussian_filter(mode='reflect') LOO H & CC
    h, w = 50, 75
    sigma = 4.5
    obs_yx = [
        (np.array([5, 25, 25]), np.array([10, 60, 61])),
        (np.array([40, 12]), np.array([70, 15])),
        (np.array([25, 48]), np.array([35, 2])),
    ]
    bank = SeparableGaussianBank()
    stats = bank.exact_obs_blur_stats_for_image(h, w, obs_yx, sigma)

    # Naive reference for each observer j
    for j, (ys, xs) in enumerate(obs_yx):
        delta_others = np.zeros((h, w), dtype=np.float64)
        for r, (yr, xr) in enumerate(obs_yx):
            if r != j:
                for yv, xv in zip(yr, xr):
                    delta_others[yv, xv] += 1.0
        h_ref = gaussian_filter(delta_others, sigma=sigma, mode="reflect")
        h_hat, h_const = normalize_map(h_ref)
        nss_ref = exact_nss(h_hat, h_const, xs, ys)
        nss_fast = bank.loo_nss_for_observer(stats, ys, xs)
        assert abs(nss_fast - nss_ref) < 1e-10

    # Verify single-observer CC parity against dense blurred T_j
    rng = np.random.default_rng(42)
    cand = rng.normal(size=(h, w))
    cand_hat, c_const = normalize_map(cand)
    cc_fast = bank.cc_vector_against_single_observers(cand_hat, c_const, stats, obs_yx)
    for j, (ys, xs) in enumerate(obs_yx):
        dj = np.zeros((h, w), dtype=np.float64)
        for yv, xv in zip(ys, xs):
            dj[yv, xv] += 1.0
        tj_ref = gaussian_filter(dj, sigma=sigma, mode="reflect")
        cc_ref = exact_cc_from_maps(cand_hat, c_const, tj_ref)
        assert abs(cc_fast[j] - cc_ref) < 1e-10


def test_spectral_residual_cb_zero_leakage_gt_mask_and_entropy() -> None:
    rng = np.random.default_rng(7)
    synth_img = rng.integers(0, 256, size=(80, 120, 3), dtype=np.uint8)
    sr = compute_spectral_residual_map(synth_img)
    assert sr.shape == (80, 120)
    assert np.isfinite(sr).all() and (sr >= 0).all() and float(sr.std()) > 0.0

    # Entropy bounds
    uniform = np.ones((20, 30), dtype=np.float32)
    point = np.zeros((20, 30), dtype=np.float32)
    point[10, 15] = 1.0
    assert abs(compute_normalized_entropy(uniform) - 1.0) < 1e-9
    assert compute_normalized_entropy(point) < 1e-6

    # GT Mask alignment check
    mask = np.zeros((20, 30), dtype=bool)
    mask[5:10, 10:20] = True  # 50 pixels out of 600 (area_frac = 1/12)
    perfect = mask.astype(np.float32)
    m_res = compute_gt_mask_alignment(perfect, mask)
    assert abs(m_res["mim"] - 1.0) < 1e-9
    assert abs(m_res["iou_gt_area"] - 1.0) < 1e-9

    # Zero-leakage CB LOCO verification:
    # Build 5 clusters; place unique high fixation cluster ONLY in scene_0 at (y=5, x=5),
    # while all other scenes fixate (y=50, x=50). CB evaluated on scene_0 MUST NOT see (5,5)!
    rows = []
    fix_rows = []
    obs_map = {}
    for s in range(5):
        uid = f"im_{s}"
        rows.append({"image_uid": uid, "scene_id": f"sc_{s}", "width": 100, "height": 100, "fold": s})
        if s == 0:
            ys, xs = np.array([5, 6]), np.array([5, 6])
        else:
            ys, xs = np.array([80, 81]), np.array([80, 81])
        obs_map[uid] = [(ys, xs)]
        for yv, xv in zip(ys, xs):
            fix_rows.append({"image_uid": uid, "x_px": float(xv), "y_px": float(yv)})

    im_df = pd.DataFrame(rows)
    fx_df = pd.DataFrame(fix_rows)
    hists = build_cluster_cb_histograms(im_df, fx_df, "scene_id")
    cb_out = fit_and_eval_cb_loco_cv(im_df, obs_map, hists, "scene_id")
    # Scene 0 fixates (5,5) whereas scenes 1..4 all fixate (80,81) -> scene 0 CB NSS must be strictly negative (zero leakage)!
    assert cb_out["per_image"]["im_0"]["cb_nss"] < 0.0
    # Scenes 1..4 see matching cluster peaks at (80,81) -> strongly positive CB NSS!
    for s in range(1, 5):
        assert cb_out["per_image"][f"im_{s}"]["cb_nss"] > 1.0


def test_uniform_ones_blur_zero_border_leakage() -> None:
    """Blurring a uniform-ones 1344x896 map at max candidate sigma=0.08*D must stay constant (NSS=0, CC=0, AUC=0.5)."""
    from exp_a_metrics import smooth_map_cv2

    h, w = 896, 1344
    sig_max = 0.08 * float(np.hypot(w, h))
    ones = np.ones((h, w), dtype=np.float32)
    blurred = smooth_map_cv2(ones, sig_max)
    s_hat, is_const = normalize_map(blurred)
    assert float(blurred.std()) < 1e-6
    assert is_const

    ys = np.array([h // 2, h // 3], dtype=np.int64)
    xs = np.array([w // 2, w // 3], dtype=np.int64)
    assert exact_nss(s_hat, is_const, xs, ys) == 0.0
    assert exact_cc_from_maps(s_hat, is_const, ones) == 0.0
    assert exact_uniform_auc(np.sort(blurred.astype(np.float64).ravel()), xs, ys, blurred) == 0.5
