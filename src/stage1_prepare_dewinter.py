"""Stage 1 data extraction, EyeLink 2000 Hz fixation filtering, and 5-fold split for de Winter et al. (2025)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.io
from PIL import Image
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from sklearn.model_selection import StratifiedGroupKFold

RANDOM_SEED = 42
TRACKER_HZ = 2000.0
PIXELS_H = 1920
PIXELS_V = 1080
SCREEN_MARGIN_PX = 50.0
EYE_GAP_MARGIN_MS = 100.0
MEDIAN_FILT_MS = 100.0
SG_LENGTH = 31
SG_ORDER = 2
P2MM = 0.2765625
DIST_SCREEN_MM = 960.0
SACCADE_VEL_THRESH = 30.0
SACCADE_DUR_MIN_MS = 10.0
SACCADE_DUR_MAX_MS = 150.0
SACCADE_EXPAND_MS = 10.0
FIXATION_DUR_MIN_MS = 100.0

DISP_W = 896.0
DISP_H = 597.0
LEFT_XMIN = 32.0
RIGHT_XMIN = 992.0
BOX_YMIN = 242.0
SCALE_TO_PNG = 1.5
PNG_W = 1344
PNG_H = 896

# From read_and_process.m:55-62 (0-indexed participant indices)
PARTICIPANTS_SET1 = list(range(0, 110)) + list(range(232, 251))  # 129 participants -> Pairs 1..40
PARTICIPANTS_SET2 = list(range(110, 232)) + list(range(251, 255))  # 126 participants -> Pairs 41..80

# Pair metadata for trials 1..40 in each set (read_and_process.m:55-59)
# col1: 1=C2F (R-S vs AI-F), 2=F2F (R-F vs AI-F), 3=C2C (R-S vs AI-S), 4=F2C (R-F vs AI-S)
# col2: 1=building, 2=car
IMSTATS_SET = [
    (1, 2), (1, 2), (1, 2), (1, 2), (1, 2), (3, 2), (3, 2), (3, 2), (3, 2), (3, 2),
    (2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1),
    (3, 1), (3, 1), (3, 1), (3, 1), (3, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1),
    (4, 2), (4, 2), (4, 2), (4, 2), (4, 2), (4, 1), (4, 1), (4, 1), (4, 1), (4, 1),
]
PAIR_CAT_NAMES = {1: "C2F", 2: "F2F", 3: "C2C", 4: "F2C"}
OBJ_CAT_NAMES = {1: "building", 2: "car"}


def _compute_angle_deg(x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
    """Smallest eye rotation (deg) between screen mm coordinates (Cercenelli et al., 2019)."""
    z = DIST_SCREEN_MM
    num = x0 * x1 + y0 * y1 + z * z
    den = np.sqrt(x0 * x0 + y0 * y0 + z * z) * np.sqrt(x1 * x1 + y1 * y1 + z * z)
    return np.degrees(np.arccos(np.clip(num / np.maximum(den, 1e-12), -1.0, 1.0)))


def _add_margin_around_nan(arr: np.ndarray, gap_margin_ms: float) -> np.ndarray:
    """Replicate AddMarginAroundNaN from FixationFilterEyelink1000v112.m:317-338."""
    margin = int(round(gap_margin_ms * (TRACKER_HZ / 1000.0)))
    is_nan = np.isnan(arr).copy()
    if not np.any(is_nan):
        return is_nan
    diff = np.diff(is_nan.astype(np.int8))
    onsets = np.flatnonzero(diff == 1)
    offsets = np.flatnonzero(diff == -1) + 1
    switches = np.unique(np.concatenate([onsets, offsets]))
    n = len(arr)
    for sw in switches:
        lo = max(0, sw - margin)
        hi = min(n, sw + margin + 1)
        is_nan[lo:hi] = True
    return is_nan


def _fixgaps_linear(arr: np.ndarray) -> np.ndarray:
    """Replicate fixgaps linear + constant-endpoint interpolation."""
    out = arr.copy()
    valid = np.flatnonzero(~np.isnan(out))
    if len(valid) == 0:
        return out
    out[: valid[0]] = out[valid[0]]
    out[valid[-1] + 1 :] = out[valid[-1]]
    nans = np.isnan(out)
    if np.any(nans):
        nan_idx = np.flatnonzero(nans)
        ok_idx = np.flatnonzero(~nans)
        out[nan_idx] = np.interp(nan_idx, ok_idx, out[ok_idx])
    return out


def run_eyelink_fixation_filter(
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    is_nan_gap: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Deterministic Python translation of FixationFilterEyelink1000v112.m (2000 Hz)."""
    x = np.asarray(x_raw, dtype=np.float64).copy()
    y = np.asarray(y_raw, dtype=np.float64).copy()
    n = len(x)
    if n < SG_LENGTH:
        return []

    # Out-of-screen margin mask (lines 50-54)
    oob = (
        (x < -SCREEN_MARGIN_PX)
        | (x > PIXELS_H + SCREEN_MARGIN_PX)
        | (y < -SCREEN_MARGIN_PX)
        | (y > PIXELS_V + SCREEN_MARGIN_PX)
    )
    x[oob] = np.nan
    y[oob] = np.nan

    if np.any(np.isnan(x)) or np.any(np.isnan(y)):
        gap_mask = _add_margin_around_nan(y, EYE_GAP_MARGIN_MS) | _add_margin_around_nan(x, EYE_GAP_MARGIN_MS)
        if np.all(gap_mask):
            return []
        x[gap_mask] = np.nan
        y[gap_mask] = np.nan
        x = _fixgaps_linear(x)
        y = _fixgaps_linear(y)

    # Moving median filter (lines 93-94)
    med_win = int(round(MEDIAN_FILT_MS * (TRACKER_HZ / 1000.0))) + 1  # 201
    x_med = median_filter(x, size=med_win, mode="nearest")
    y_med = median_filter(y, size=med_win, mode="nearest")

    # Angular gaze speed + Savitzky-Golay filter (lines 99-109)
    xmm = (x_med - PIXELS_H / 2.0) * P2MM
    ymm = (y_med - PIXELS_V / 2.0) * P2MM
    ang = _compute_angle_deg(xmm[:-1], ymm[:-1], xmm[1:], ymm[1:])
    gaze_speed = np.empty(n, dtype=np.float64)
    gaze_speed[0] = ang[0] * TRACKER_HZ
    gaze_speed[1:] = TRACKER_HZ * ang
    gaze_speed_filt = savgol_filter(gaze_speed, window_length=SG_LENGTH, polyorder=SG_ORDER)

    # Saccade onset/offset detection (lines 113-128)
    is_sac = gaze_speed_filt > SACCADE_VEL_THRESH
    is_sac[: (SG_LENGTH // 2) + 1] = False  # suppress leading SG edge where MATLAB has NaNs
    sac_starts = np.flatnonzero((~is_sac[:-1]) & is_sac[1:])
    sac_ends = np.flatnonzero(is_sac[:-1] & (~is_sac[1:]))
    if len(sac_starts) == len(sac_ends) + 1:
        sac_starts = sac_starts[:-1]
    elif len(sac_ends) == len(sac_starts) + 1:
        sac_ends = sac_ends[1:]

    dur_samples = sac_ends - sac_starts
    min_sac_s = SACCADE_DUR_MIN_MS * (TRACKER_HZ / 1000.0)
    max_sac_s = SACCADE_DUR_MAX_MS * (TRACKER_HZ / 1000.0)
    keep = (dur_samples >= min_sac_s) & (dur_samples <= max_sac_s)
    sac_starts = sac_starts[keep].copy()
    sac_ends = sac_ends[keep].copy()

    # Expand saccade onset/offset to local gaze-speed minima (lines 131-154)
    expand_s = int(round(SACCADE_EXPAND_MS * (TRACKER_HZ / 1000.0)))
    for i in range(len(sac_starts)):
        ei = min(n, int(sac_ends[i]) + expand_s + 1)
        sub_end = gaze_speed_filt[int(sac_ends[i]) : ei]
        rev_pos = np.flatnonzero(np.diff(sub_end) > 0)
        if len(rev_pos) > 0:
            sac_ends[i] = max(int(sac_starts[i]) + 1, min(n - 1, int(sac_ends[i]) + int(rev_pos[0]) - 1))
        else:
            sac_ends[i] = n - 1

        si = max(0, int(sac_starts[i]) - expand_s)
        sub_start_rev = gaze_speed_filt[int(sac_starts[i]) :: -1][: int(sac_starts[i]) - si + 1]
        rev_pos_s = np.flatnonzero(np.diff(sub_start_rev) > 0)
        if len(rev_pos_s) > 0:
            sac_starts[i] = min(int(sac_ends[i]) - 1, max(0, int(sac_starts[i]) - int(rev_pos_s[0]) + 1))
        else:
            sac_starts[i] = 0

    # Ensure strictly monotonic non-overlapping saccade intervals
    if len(sac_starts) > 1:
        order = np.argsort(sac_starts)
        sac_starts = sac_starts[order]
        sac_ends = sac_ends[order]

    # Remove fixations shorter than 100 ms (lines 157-177)
    min_fix_s = FIXATION_DUR_MIN_MS * (TRACKER_HZ / 1000.0)
    s_list = sac_starts.tolist()
    e_list = sac_ends.tolist()
    if s_list and s_list[0] < min_fix_s:
        s_list.pop(0)
        e_list.pop(0)
    while len(s_list) > 1:
        short = [k for k in range(len(s_list) - 1) if (s_list[k + 1] - e_list[k]) < min_fix_s]
        if not short:
            break
        idx0 = short[0]
        s_list.pop(idx0 + 1)
        e_list.pop(idx0)

    if s_list:
        fix_starts = [0] + e_list
        fix_ends = s_list + [n - 1]
    else:
        fix_starts = [0]
        fix_ends = [n - 1]

    ms_per_sample = 1000.0 / TRACKER_HZ
    fixations: list[dict[str, Any]] = []
    for f_idx, (fs, fe) in enumerate(zip(fix_starts, fix_ends)):
        if fe <= fs:
            continue
        sl = slice(fs, fe + 1)
        gap_frac = float(is_nan_gap[sl].mean()) if is_nan_gap is not None else 0.0
        fixations.append(
            {
                "fix_idx": f_idx,
                "start_sample": int(fs),
                "end_sample": int(fe),
                "t_start_ms": float(fs * ms_per_sample),
                "t_end_ms": float(fe * ms_per_sample),
                "duration_ms": float((fe - fs) * ms_per_sample),
                "x_screen": float(x_med[sl].mean()),
                "y_screen": float(y_med[sl].mean()),
                "gap_frac": gap_frac,
                "is_last_fixation": bool(f_idx == len(fix_starts) - 1),
            }
        )
    return fixations


def _discover_stimuli(raw_root: Path) -> pd.DataFrame:
    """Discover and verify all 160 de Winter 1344x896 PNG stimuli across Set 1 & Set 2."""
    stim_root = raw_root / "Experiment_Material" / "Image stimuli"
    rows: list[dict[str, Any]] = []
    for set_id in (1, 2):
        folder = stim_root / f"Set {set_id}"
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing stimulus directory: {folder}")
        for idx_in_set in range(1, 41):
            pair_id = (set_id - 1) * 40 + idx_in_set
            cat_code, obj_code = IMSTATS_SET[idx_in_set - 1]
            pair_cat = PAIR_CAT_NAMES[cat_code]
            obj_cat = OBJ_CAT_NAMES[obj_code]

            matches = sorted(folder.glob(f"{idx_in_set}_*.png"))
            real_files = [p for p in matches if "_Real" in p.stem]
            fake_files = [p for p in matches if f"_{pair_cat}" in p.stem]
            if len(real_files) != 1 or len(fake_files) != 1:
                raise AssertionError(
                    f"Expected 1 real + 1 {pair_cat} fake for Set {set_id} #{idx_in_set}, "
                    f"got real={len(real_files)}, fake={len(fake_files)}"
                )

            real_realism = "futuristic" if pair_cat in ("F2F", "F2C") else "standard"
            ai_realism = "futuristic" if pair_cat in ("C2F", "F2F") else "standard"

            for label, realism, fpath in ((0, real_realism, real_files[0]), (1, ai_realism, fake_files[0])):
                with Image.open(fpath) as im:
                    w, h = im.size
                if not (1300 <= w <= 1500 and 850 <= h <= 920):
                    raise AssertionError(f"Unexpected dimensions {w}x{h} on {fpath}")
                rows.append(
                    {
                        "image_uid": f"pair_{pair_id:02d}__{'real' if label == 0 else 'ai'}",
                        "pair_id": pair_id,
                        "set_id": set_id,
                        "pair_idx_in_set": idx_in_set,
                        "pair_cat": pair_cat,
                        "pair_cat_code": cat_code,
                        "obj_cat": obj_cat,
                        "label": label,
                        "realism_level": realism,
                        "image_path": str(fpath),
                        "width": w,
                        "height": h,
                        "diagonal": float(np.hypot(w, h)),
                    }
                )
    return pd.DataFrame(rows)


def _build_pair_folds(pair_df: pd.DataFrame) -> dict[int, int]:
    """Deterministic 5-fold StratifiedGroupKFold grouped by pair_id and stratified by pair_cat x obj_cat."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    strata = (pair_df["pair_cat"] + "_" + pair_df["obj_cat"]).tolist()
    pair_ids = pair_df["pair_id"].tolist()
    dummy_x = np.zeros((len(pair_ids), 1), dtype=np.float32)
    pair_to_fold: dict[int, int] = {}
    for fold, (_, test_idx) in enumerate(sgkf.split(dummy_x, strata, groups=pair_ids)):
        for i in test_idx:
            pair_to_fold[int(pair_ids[i])] = int(fold)
    return pair_to_fold


def run_dewinter_pipeline(
    raw_root: Path = Path("data/dewinter/raw"),
    out_root: Path = Path("data/processed/dewinter"),
) -> dict[str, Any]:
    """Extract, clean, map onto 1344x896 PNGs, verify, and save de Winter Stage 1 outputs."""
    out_root.mkdir(parents=True, exist_ok=True)
    images_df = _discover_stimuli(raw_root)
    pair_unique = images_df[["pair_id", "pair_cat", "obj_cat"]].drop_duplicates().reset_index(drop=True)
    pair_to_fold = _build_pair_folds(pair_unique)
    images_df["fold"] = images_df["pair_id"].map(pair_to_fold)

    mat_path = raw_root / "Code_and_Data" / "Processed_data_task2c.mat"
    meta = scipy.io.loadmat(mat_path, variable_names=["Accuracy_image", "Left_real", "RT_image"])
    acc_mat = meta["Accuracy_image"].astype(np.float32)
    acc_mat[acc_mat == -1] = 0.0
    left_real = meta["Left_real"].astype(np.uint8)
    rt_mat = meta["RT_image"].astype(np.float32)
    rt_eff_mat = np.where(rt_mat == 0.0, 5000.0, rt_mat)

    # Load large 3D arrays sequentially as bool/float32 to keep peak RAM well under ~2.5 GB
    isnan2 = scipy.io.loadmat(mat_path, variable_names=["is_NaN2"])["is_NaN2"].astype(bool)
    valid_mat = isnan2[:, :, :12000].mean(axis=2) <= 0.5
    xtask2 = scipy.io.loadmat(mat_path, variable_names=["Xtask2"])["Xtask2"].astype(np.float32)
    ytask2 = scipy.io.loadmat(mat_path, variable_names=["Ytask2"])["Ytask2"].astype(np.float32)

    # Lookup (width, height) per image_uid for proportional display-box -> native PNG mapping
    img_dims = {
        row.image_uid: (int(row.width), int(row.height))
        for row in images_df.itertuples()
    }

    p_to_set: dict[int, int] = {}
    for p in PARTICIPANTS_SET1:
        p_to_set[p] = 1
    for p in PARTICIPANTS_SET2:
        p_to_set[p] = 2

    trial_rows: list[dict[str, Any]] = []
    fix_rows: list[dict[str, Any]] = []

    for p_idx in range(255):
        set_id = p_to_set[p_idx]
        part_id = f"P{p_idx + 1:03d}"
        for idx_in_set in range(40):
            pair_id = (set_id - 1) * 40 + (idx_in_set + 1)
            fold = pair_to_fold[pair_id]
            cat_code, obj_code = IMSTATS_SET[idx_in_set]
            pair_cat = PAIR_CAT_NAMES[cat_code]
            obj_cat = OBJ_CAT_NAMES[obj_code]
            is_valid = bool(valid_mat[p_idx, idx_in_set])
            l_real = int(left_real[p_idx, idx_in_set])
            rt_ms = float(rt_mat[p_idx, idx_in_set])
            rt_eff = float(rt_eff_mat[p_idx, idx_in_set])
            acc = int(acc_mat[p_idx, idx_in_set])
            n_samp = int(min(10000, round(2.0 * rt_eff)))
            trial_uid = f"{part_id}__pair_{pair_id:02d}"

            n_fix_total = 0
            n_fix_real = 0
            n_fix_ai = 0
            n_fix_gap_dropped = 0
            n_fix_oob_dropped = 0

            if is_valid:
                nan_slice = isnan2[p_idx, idx_in_set, :n_samp]
                raw_fixes = run_eyelink_fixation_filter(
                    xtask2[p_idx, idx_in_set, :n_samp],
                    ytask2[p_idx, idx_in_set, :n_samp],
                    is_nan_gap=nan_slice,
                )
                for f in raw_fixes:
                    if f["gap_frac"] > 0.5:
                        n_fix_gap_dropped += 1
                        continue
                    xs = f["x_screen"]
                    ys = f["y_screen"]
                    if not (BOX_YMIN <= ys <= BOX_YMIN + DISP_H):
                        n_fix_oob_dropped += 1
                        continue
                    if LEFT_XMIN <= xs <= LEFT_XMIN + DISP_W:
                        side = "left"
                        x_disp = xs - LEFT_XMIN
                        label = 0 if l_real == 1 else 1
                    elif RIGHT_XMIN <= xs <= RIGHT_XMIN + DISP_W:
                        side = "right"
                        x_disp = xs - RIGHT_XMIN
                        label = 1 if l_real == 1 else 0
                    else:
                        n_fix_oob_dropped += 1
                        continue
                    y_disp = ys - BOX_YMIN
                    image_uid = f"pair_{pair_id:02d}__{'real' if label == 0 else 'ai'}"
                    im_w, im_h = img_dims[image_uid]
                    x_px = min(float(x_disp * (im_w / DISP_W)), float(im_w) - 1e-4)
                    y_px = min(float(y_disp * (im_h / DISP_H)), float(im_h) - 1e-4)
                    x_int = min(int(np.floor(x_px)), im_w - 1)
                    y_int = min(int(np.floor(y_px)), im_h - 1)

                    n_fix_total += 1
                    if label == 0:
                        n_fix_real += 1
                    else:
                        n_fix_ai += 1

                    fix_rows.append(
                        {
                            "trial_uid": trial_uid,
                            "image_uid": image_uid,
                            "pair_id": pair_id,
                            "set_id": set_id,
                            "participant_id": part_id,
                            "pair_cat": pair_cat,
                            "obj_cat": obj_cat,
                            "side": side,
                            "label": label,
                            "fix_idx": f["fix_idx"],
                            "t_start_ms": f["t_start_ms"],
                            "t_end_ms": f["t_end_ms"],
                            "duration_ms": f["duration_ms"],
                            "gap_frac": f["gap_frac"],
                            "x_screen": xs,
                            "y_screen": ys,
                            "x_disp": x_disp,
                            "y_disp": y_disp,
                            "x_px": x_px,
                            "y_px": y_px,
                            "x_int": x_int,
                            "y_int": y_int,
                            "is_ge_100ms": bool(f["duration_ms"] >= FIXATION_DUR_MIN_MS),
                            "is_last_fixation": bool(f["is_last_fixation"]),
                            "fold": fold,
                        }
                    )

            trial_rows.append(
                {
                    "trial_uid": trial_uid,
                    "participant_id": part_id,
                    "participant_idx": p_idx,
                    "pair_id": pair_id,
                    "set_id": set_id,
                    "pair_cat": pair_cat,
                    "obj_cat": obj_cat,
                    "left_real": l_real,
                    "accuracy": acc,
                    "rt_raw_ms": rt_ms,
                    "rt_eff_ms": rt_eff,
                    "n_samples_viewed": n_samp,
                    "nan_frac_12s": float(isnan2[p_idx, idx_in_set, :12000].mean()),
                    "is_valid_eye_trial": is_valid,
                    "n_fix_valid_box": n_fix_total,
                    "n_fix_real": n_fix_real,
                    "n_fix_ai": n_fix_ai,
                    "n_fix_gap_dropped": n_fix_gap_dropped,
                    "n_fix_oob_dropped": n_fix_oob_dropped,
                    "fold": fold,
                }
            )

    trials_df = pd.DataFrame(trial_rows)
    fixations_df = pd.DataFrame(fix_rows)

    # Aggregate pair behavioral accuracy/RT + valid observer/fixation counts onto images_df
    pair_stats = (
        trials_df.groupby("pair_id", as_index=False)
        .agg(
            human_acc_2afc_all=("accuracy", "mean"),
            mean_rt_ms_all=("rt_eff_ms", "mean"),
            n_trials_all=("trial_uid", "count"),
            n_valid_eye_trials=("is_valid_eye_trial", "sum"),
        )
    )
    pair_valid_stats = (
        trials_df[trials_df["is_valid_eye_trial"]]
        .groupby("pair_id", as_index=False)
        .agg(
            human_acc_2afc=("accuracy", "mean"),
            mean_rt_ms=("rt_eff_ms", "mean"),
            n_observers=("participant_id", "nunique"),
        )
    )
    img_fix_stats = (
        fixations_df.groupby("image_uid", as_index=False)
        .agg(
            valid_fix_count=("fix_idx", "count"),
            valid_fix_count_100ms=("is_ge_100ms", "sum"),
        )
    )
    images_df = (
        images_df.merge(pair_stats, on="pair_id", how="left")
        .merge(pair_valid_stats, on="pair_id", how="left")
        .merge(img_fix_stats, on="image_uid", how="left")
    )
    images_df["valid_fix_count"] = images_df["valid_fix_count"].fillna(0).astype(int)
    images_df["valid_fix_count_100ms"] = images_df["valid_fix_count_100ms"].fillna(0).astype(int)

    # Verification assertions
    assert len(images_df) == 160
    assert images_df["pair_id"].nunique() == 80
    assert int((images_df["obj_cat"] == "car").sum()) == 80
    assert int((images_df["obj_cat"] == "building").sum()) == 80
    assert int(trials_df["is_valid_eye_trial"].sum()) == 9629
    assert trials_df.loc[trials_df["is_valid_eye_trial"], "participant_id"].nunique() == 241
    merged_dims = fixations_df[["image_uid", "x_px", "y_px"]].merge(
        images_df[["image_uid", "width", "height"]], on="image_uid", how="left"
    )
    assert (merged_dims["x_px"] >= 0.0).all() and (merged_dims["x_px"] < merged_dims["width"]).all()
    assert (merged_dims["y_px"] >= 0.0).all() and (merged_dims["y_px"] < merged_dims["height"]).all()

    images_df.to_parquet(out_root / "images.parquet", index=False)
    trials_df.to_parquet(out_root / "trials.parquet", index=False)
    fixations_df.to_parquet(out_root / "fixations.parquet", index=False)

    # Behavioral check: overall and C2F vs F2C
    pair_beh = pair_valid_stats.merge(pair_unique, on="pair_id")
    c2f_acc = float(pair_beh.loc[pair_beh["pair_cat"] == "C2F", "human_acc_2afc"].mean())
    f2c_acc = float(pair_beh.loc[pair_beh["pair_cat"] == "F2C", "human_acc_2afc"].mean())
    c2c_acc = float(pair_beh.loc[pair_beh["pair_cat"] == "C2C", "human_acc_2afc"].mean())
    f2f_acc = float(pair_beh.loc[pair_beh["pair_cat"] == "F2F", "human_acc_2afc"].mean())
    overall_acc_all = float(trials_df["accuracy"].mean())
    overall_acc_valid = float(trials_df.loc[trials_df["is_valid_eye_trial"], "accuracy"].mean())

    manifest = {
        "seed": RANDOM_SEED,
        "n_splits": 5,
        "group_col": "pair_id",
        "stratify_col": "pair_cat_obj_cat",
        "folds": {
            str(f): sorted(images_df.loc[images_df["fold"] == f, "pair_id"].unique().tolist())
            for f in range(5)
        },
        "counts": {
            "images": int(len(images_df)),
            "pairs": int(images_df["pair_id"].nunique()),
            "trials_total": int(len(trials_df)),
            "trials_valid_eye": int(trials_df["is_valid_eye_trial"].sum()),
            "valid_participants": int(trials_df.loc[trials_df["is_valid_eye_trial"], "participant_id"].nunique()),
            "valid_fixations_box": int(len(fixations_df)),
            "valid_fixations_ge_100ms": int(fixations_df["is_ge_100ms"].sum()),
            "fixations_real_ge_100ms": int(((fixations_df["label"] == 0) & fixations_df["is_ge_100ms"]).sum()),
            "fixations_ai_ge_100ms": int(((fixations_df["label"] == 1) & fixations_df["is_ge_100ms"]).sum()),
            "gap_dropped_fixations": int(trials_df["n_fix_gap_dropped"].sum()),
            "oob_dropped_fixations": int(trials_df["n_fix_oob_dropped"].sum()),
        },
        "behavioral_check": {
            "overall_acc_all_trials": round(overall_acc_all, 4),
            "overall_acc_valid_eye_trials": round(overall_acc_valid, 4),
            "pair_mean_acc_C2F": round(c2f_acc, 4),
            "pair_mean_acc_C2C": round(c2c_acc, 4),
            "pair_mean_acc_F2F": round(f2f_acc, 4),
            "pair_mean_acc_F2C": round(f2c_acc, 4),
        },
    }
    with open(out_root / "split_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    summary = run_dewinter_pipeline()
    print(json.dumps({"counts": summary["counts"], "behavioral_check": summary["behavioral_check"]}, indent=2))
