"""Stage 1 unit tests verifying Cartella and de Winter data cleaning and 5-fold manifests."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

CARTELLA_PROC = Path("data/processed/cartella")
CARTELLA_RAW = Path("data/cartella/raw/dataset")
DEWINTER_PROC = Path("data/processed/dewinter")


def test_cartella_counts_and_bounds() -> None:
    images = pd.read_parquet(CARTELLA_PROC / "images.parquet")
    trials = pd.read_parquet(CARTELLA_PROC / "trials.parquet")
    fix = pd.read_parquet(CARTELLA_PROC / "fixations.parquet")

    assert len(images) == 400
    assert images["scene_id"].nunique() == 100
    assert len(trials) == 2000
    assert (trials["n_fix_50ms"] > 0).all()
    assert int((images["mask_path"] != "").sum()) == 200
    assert set(images.loc[images["mask_path"] != "", "edit_type"]) == {
        "semantic_agnostic",
        "semantic_aware",
    }

    merged = fix.merge(images[["image_uid", "width", "height"]], on="image_uid", how="left")
    assert (merged["x_px"] >= 0.0).all()
    assert (merged["x_px"] < merged["width"]).all()
    assert (merged["y_px"] >= 0.0).all()
    assert (merged["y_px"] < merged["height"]).all()
    assert (merged["x_int"] >= 0).all()
    assert (merged["x_int"] < merged["width"]).all()
    assert (merged["y_int"] >= 0).all()
    assert (merged["y_int"] < merged["height"]).all()


def test_cartella_saccade_bug_and_clean_match() -> None:
    trials = pd.read_parquet(CARTELLA_PROC / "trials.parquet")
    fix = pd.read_parquet(CARTELLA_PROC / "fixations.parquet")
    with open(CARTELLA_RAW / "gaze_data.pickle", "rb") as f:
        gaze = pickle.load(f)

    clean_fix_start = trials[(~trials["is_saccade_start_bug"]) & (~trials["is_mixed_scale_anomaly"])]
    sac_start = trials[trials["is_saccade_start_bug"]]
    assert len(sac_start) == 374
    assert int(trials["is_mixed_scale_anomaly"].sum()) == 6
    assert int(trials["is_uniform_1000x_outlier"].sum()) == 3

    by_trial = fix.groupby("trial_uid")
    for row in clean_fix_start.itertuples():
        g = by_trial.get_group(row.trial_uid)
        raw_t = gaze[row.scene_id][row.edit_type][row.user_slot]
        xf = np.asarray(raw_t["x_fix"], dtype=float) / row.scale_factor_applied
        yf = np.asarray(raw_t["y_fix"], dtype=float) / row.scale_factor_applied
        assert len(g) == len(xf)
        assert np.max(np.abs(g["x_px"].to_numpy() - xf)) < 1e-4
        assert np.max(np.abs(g["y_px"].to_numpy() - yf)) < 1e-4

    diverged = 0
    for row in sac_start.itertuples():
        g = by_trial.get_group(row.trial_uid)
        raw_t = gaze[row.scene_id][row.edit_type][row.user_slot]
        xf = np.asarray(raw_t["x_fix"], dtype=float) / row.scale_factor_applied
        yf = np.asarray(raw_t["y_fix"], dtype=float) / row.scale_factor_applied
        if len(g) != len(xf) or np.max(np.abs(g["x_px"].to_numpy() - xf)) > 1.0 or np.max(np.abs(g["y_px"].to_numpy() - yf)) > 1.0:
            diverged += 1
    assert diverged == len(sac_start)


def test_cartella_zero_scene_overlap_folds() -> None:
    with open(CARTELLA_PROC / "split_manifest.json") as f:
        manifest = json.load(f)
    images = pd.read_parquet(CARTELLA_PROC / "images.parquet")

    seen: set[str] = set()
    for fold_str, scenes in manifest["folds"].items():
        s_set = set(scenes)
        assert len(s_set) == 20
        assert seen.isdisjoint(s_set)
        seen.update(s_set)
        sub = images[images["fold"] == int(fold_str)]
        assert len(sub) == 80
        assert set(sub["scene_id"]) == s_set
    assert len(seen) == 100


def test_dewinter_counts_and_bounds() -> None:
    images = pd.read_parquet(DEWINTER_PROC / "images.parquet")
    trials = pd.read_parquet(DEWINTER_PROC / "trials.parquet")
    fix = pd.read_parquet(DEWINTER_PROC / "fixations.parquet")

    assert len(images) == 160
    assert images["pair_id"].nunique() == 80
    assert (images["width"] == 1344).sum() == 159
    assert (images["height"] == 896).sum() == 157
    assert (images["width"].between(1344, 1444)).all()
    assert (images["height"].between(880, 896)).all()
    assert int((images["obj_cat"] == "car").sum()) == 80
    assert int((images["obj_cat"] == "building").sum()) == 80

    assert len(trials) == 10200
    assert int(trials["is_valid_eye_trial"].sum()) == 9629
    assert trials.loc[trials["is_valid_eye_trial"], "participant_id"].nunique() == 241

    non_last = fix[~fix["is_last_fixation"]]
    mid_fixes = non_last[non_last["fix_idx"] > 0]
    assert (mid_fixes["duration_ms"] >= 100.0).all()
    assert (fix.loc[fix["is_ge_100ms"], "duration_ms"] >= 100.0).all()
    assert (fix["gap_frac"] <= 0.5).all()
    merged = fix.merge(images[["image_uid", "width", "height"]], on="image_uid", how="left")
    assert (merged["x_px"] >= 0.0).all() and (merged["x_px"] < merged["width"]).all()
    assert (merged["y_px"] >= 0.0).all() and (merged["y_px"] < merged["height"]).all()
    assert (merged["x_int"] >= 0).all() and (merged["x_int"] < merged["width"]).all()
    assert (merged["y_int"] >= 0).all() and (merged["y_int"] < merged["height"]).all()


def test_dewinter_box_mapping_and_folds() -> None:
    with open(DEWINTER_PROC / "split_manifest.json") as f:
        manifest = json.load(f)
    images = pd.read_parquet(DEWINTER_PROC / "images.parquet")
    trials = pd.read_parquet(DEWINTER_PROC / "trials.parquet")[["trial_uid", "left_real"]]
    fix = pd.read_parquet(DEWINTER_PROC / "fixations.parquet")

    seen: set[int] = set()
    for fold_str, pairs in manifest["folds"].items():
        p_set = set(int(p) for p in pairs)
        assert len(p_set) == 16
        assert seen.isdisjoint(p_set)
        seen.update(p_set)
        sub = images[images["fold"] == int(fold_str)]
        assert len(sub) == 32
        assert set(sub["pair_id"].astype(int)) == p_set
    assert len(seen) == 80

    # Verify proportional display-box (896x597) -> native PNG scaling and Left_real -> label assignment
    sample = fix.iloc[::200].merge(trials, on="trial_uid", how="left").merge(
        images[["image_uid", "width", "height"]], on="image_uid", how="left"
    )
    assert np.allclose(sample["x_px"], np.minimum(sample["x_disp"] * (sample["width"] / 896.0), sample["width"] - 1e-4), atol=1e-5)
    assert np.allclose(sample["y_px"], np.minimum(sample["y_disp"] * (sample["height"] / 597.0), sample["height"] - 1e-4), atol=1e-5)
    left_mask = sample["side"] == "left"
    assert (sample.loc[left_mask, "label"] == (1 - sample.loc[left_mask, "left_real"])).all()
    assert (sample.loc[~left_mask, "label"] == sample.loc[~left_mask, "left_real"]).all()
    beh = manifest["behavioral_check"]
    assert beh["pair_mean_acc_C2F"] > beh["pair_mean_acc_F2C"] + 0.25
