"""Stage 1 data extraction, cleaning, and canonical 5-fold split for Cartella et al. (2024)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

EDIT_TYPES = ("original", "pix2pix_magicbrush", "semantic_agnostic", "semantic_aware")
MASKED_EDIT_TYPES = ("semantic_agnostic", "semantic_aware")
MIN_DURATION_PRIMARY_MS = 50.0
MIN_DURATION_SENS_MS = 80.0
RANDOM_SEED = 42


def _ordered_segment_runs(segments: np.ndarray, classes: np.ndarray) -> list[tuple[int, str, np.ndarray]]:
    """Return ordered (seg_id, class_label, index_array) runs from I-VT output."""
    runs: list[tuple[int, str, np.ndarray]] = []
    if len(segments) == 0:
        return runs
    change_idx = np.flatnonzero(np.diff(segments) != 0) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [len(segments)]))
    for start, end in zip(starts, ends):
        idx = np.arange(start, end)
        runs.append((int(segments[start]), str(classes[start]), idx))
    return runs


def _extract_trial_fixations(
    trial: dict[str, Any],
    scene_id: str,
    edit_type: str,
    user_slot: str,
    width: int,
    height: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Clean raw Cartella gaze/I-VT data and compute per-fixation centroids + durations."""
    xc = np.asarray(trial["x_coords"], dtype=np.float64)
    yc = np.asarray(trial["y_coords"], dtype=np.float64)
    xf = np.asarray(trial["x_fix"], dtype=np.float64)
    yf = np.asarray(trial["y_fix"], dtype=np.float64)
    ts = np.asarray(trial["timestamp"], dtype=np.float64)
    segs = np.asarray(trial["ivt_classification"]["segments"])
    cls = np.asarray(trial["ivt_classification"]["classes"])

    runs = _ordered_segment_runs(segs, cls)
    fix_runs = [r for r in runs if r[1] == "Fixation"]
    cls_start = str(cls[0])

    is_saccade_start_bug = cls_start == "Saccade"
    is_uniform_1000x_outlier = bool(np.any(xf > width) or np.any(yf > height))
    is_mixed_scale_anomaly = bool(
        (not is_uniform_1000x_outlier) and (np.any(xc > 2000.0) or np.any(yc > 2000.0))
    )

    if is_mixed_scale_anomaly:
        if len(fix_runs) != len(xf):
            raise ValueError(
                f"Mixed-scale trial {scene_id}/{edit_type}/{user_slot} fix run mismatch: "
                f"{len(fix_runs)} vs {len(xf)}"
            )
        scale_factor = 1.0
        centroid_source = "x_fix_mixed_fallback"
        cent_x = xf
        cent_y = yf
    else:
        scale_factor = 1000.0 if is_uniform_1000x_outlier else 1.0
        centroid_source = "coords_fixation_segments"
        xc_scaled = xc / scale_factor
        yc_scaled = yc / scale_factor
        cent_x = np.array([xc_scaled[idx].mean() for _, _, idx in fix_runs], dtype=np.float64)
        cent_y = np.array([yc_scaled[idx].mean() for _, _, idx in fix_runs], dtype=np.float64)

    fix_rows: list[dict[str, Any]] = []
    trial_uid = f"{edit_type}__{scene_id}__{user_slot}"
    image_uid = f"{edit_type}__{scene_id}"

    for fix_idx, ((seg_id, _, idx), x_px, y_px) in enumerate(zip(fix_runs, cent_x, cent_y)):
        if not (0.0 <= x_px < float(width) and 0.0 <= y_px < float(height)):
            raise AssertionError(
                f"Out-of-bounds fixation in {trial_uid} (seg={seg_id}): "
                f"({x_px}, {y_px}) vs ({width}, {height})"
            )
        t_start = float(ts[idx[0]])
        t_end = float(ts[idx[-1]])
        dur = t_end - t_start
        fix_rows.append(
            {
                "trial_uid": trial_uid,
                "image_uid": image_uid,
                "scene_id": scene_id,
                "edit_type": edit_type,
                "user_slot": user_slot,
                "fix_idx": fix_idx,
                "seg_id": seg_id,
                "n_samples": int(len(idx)),
                "x_px": float(x_px),
                "y_px": float(y_px),
                "x_int": int(np.floor(x_px)),
                "y_int": int(np.floor(y_px)),
                "t_start_ms": t_start,
                "t_end_ms": t_end,
                "duration_ms": float(dur),
                "is_ge_50ms": bool(dur >= MIN_DURATION_PRIMARY_MS),
                "is_ge_80ms": bool(dur >= MIN_DURATION_SENS_MS),
                "is_saccade_start_bug": is_saccade_start_bug,
                "is_mixed_scale_anomaly": is_mixed_scale_anomaly,
                "is_uniform_1000x_outlier": is_uniform_1000x_outlier,
            }
        )

    n_50 = sum(1 for r in fix_rows if r["is_ge_50ms"])
    n_80 = sum(1 for r in fix_rows if r["is_ge_80ms"])
    trial_meta = {
        "trial_uid": trial_uid,
        "image_uid": image_uid,
        "scene_id": scene_id,
        "edit_type": edit_type,
        "user_slot": user_slot,
        "rating": int(trial["rating"]),
        "ts_span_ms": float(ts[-1] - ts[0]),
        "n_raw_samples": int(len(xc)),
        "cls_start": cls_start,
        "is_saccade_start_bug": is_saccade_start_bug,
        "is_mixed_scale_anomaly": is_mixed_scale_anomaly,
        "is_uniform_1000x_outlier": is_uniform_1000x_outlier,
        "centroid_source": centroid_source,
        "scale_factor_applied": float(scale_factor),
        "n_fix_raw": len(fix_rows),
        "n_fix_50ms": n_50,
        "n_fix_80ms": n_80,
    }
    return trial_meta, fix_rows


def _build_scene_folds(scene_ids: list[str], sources: list[str]) -> dict[str, int]:
    """Assign deterministic 5-fold GroupKFold split stratified by source dataset."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    dummy_x = np.zeros((len(scene_ids), 1), dtype=np.float32)
    scene_to_fold: dict[str, int] = {}
    for fold, (_, test_idx) in enumerate(sgkf.split(dummy_x, sources, groups=scene_ids)):
        for i in test_idx:
            scene_to_fold[scene_ids[i]] = int(fold)
    return scene_to_fold


def run_cartella_pipeline(
    raw_root: Path = Path("data/cartella/raw/dataset"),
    out_root: Path = Path("data/processed/cartella"),
) -> dict[str, Any]:
    """Extract, clean, verify, and save Cartella metadata, fixations, and 5-fold manifest."""
    out_root.mkdir(parents=True, exist_ok=True)
    with open(raw_root / "gaze_data.pickle", "rb") as f:
        gaze_data = pickle.load(f)

    scene_ids = sorted(gaze_data.keys())
    sources = [sid.split("_")[0] for sid in scene_ids]
    scene_to_fold = _build_scene_folds(scene_ids, sources)

    image_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    fixation_rows: list[dict[str, Any]] = []

    for scene_id in scene_ids:
        source_dataset = scene_id.split("_")[0]
        fold = scene_to_fold[scene_id]
        for edit_type in EDIT_TYPES:
            img_path = raw_root / "images" / edit_type / f"{scene_id}.jpg"
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing image: {img_path}")
            with Image.open(img_path) as im:
                width, height = im.size

            mask_path_str = ""
            mask_area_px = 0
            mask_area_frac = 0.0
            if edit_type in MASKED_EDIT_TYPES:
                mask_path = raw_root / "masks" / edit_type / f"{scene_id}.png"
                if not mask_path.is_file():
                    raise FileNotFoundError(f"Missing mask: {mask_path}")
                with Image.open(mask_path) as mim:
                    mw, mh = mim.size
                    if (mw, mh) != (width, height):
                        raise AssertionError(f"Mask/image mismatch for {img_path}: {(mw, mh)} vs {(width, height)}")
                    mask_arr = np.asarray(mim)
                mask_path_str = str(mask_path)
                mask_area_px = int((mask_arr > 0).sum())
                mask_area_frac = float(mask_area_px / (width * height))

            img_trials: list[dict[str, Any]] = []
            img_fixes: list[dict[str, Any]] = []
            for user_slot in sorted(gaze_data[scene_id][edit_type].keys()):
                t_meta, f_rows = _extract_trial_fixations(
                    gaze_data[scene_id][edit_type][user_slot],
                    scene_id=scene_id,
                    edit_type=edit_type,
                    user_slot=user_slot,
                    width=width,
                    height=height,
                )
                t_meta["fold"] = fold
                for r in f_rows:
                    r["fold"] = fold
                img_trials.append(t_meta)
                img_fixes.extend(f_rows)

            mean_rating = float(np.mean([t["rating"] for t in img_trials]))
            label = 0 if edit_type == "original" else 1
            if mean_rating == 3.0:
                human_pred_gt3 = None
                human_acc_gt3 = None
            else:
                human_pred_gt3 = 1 if mean_rating < 3.0 else 0
                human_acc_gt3 = int(human_pred_gt3 == label)
            # Sensitivity coding treating exact 3.0 as wrong/uncertain
            human_acc_strict = 0 if mean_rating == 3.0 else int((1 if mean_rating < 3.0 else 0) == label)

            image_rows.append(
                {
                    "image_uid": f"{edit_type}__{scene_id}",
                    "scene_id": scene_id,
                    "source_dataset": source_dataset,
                    "edit_type": edit_type,
                    "label": label,
                    "image_path": str(img_path),
                    "mask_path": mask_path_str,
                    "width": width,
                    "height": height,
                    "diagonal": float(np.hypot(width, height)),
                    "mask_area_px": mask_area_px,
                    "mask_area_frac": mask_area_frac,
                    "mean_rating": mean_rating,
                    "human_pred_gt3": human_pred_gt3,
                    "human_acc_gt3": human_acc_gt3,
                    "human_acc_strict": human_acc_strict,
                    "n_observers": len(img_trials),
                    "valid_fix_count_raw": int(sum(t["n_fix_raw"] for t in img_trials)),
                    "valid_fix_count_50ms": int(sum(t["n_fix_50ms"] for t in img_trials)),
                    "valid_fix_count_80ms": int(sum(t["n_fix_80ms"] for t in img_trials)),
                    "fold": fold,
                }
            )
            trial_rows.extend(img_trials)
            fixation_rows.extend(img_fixes)

    images_df = pd.DataFrame(image_rows)
    trials_df = pd.DataFrame(trial_rows)
    fixations_df = pd.DataFrame(fixation_rows)

    assert len(images_df) == 400
    assert images_df["scene_id"].nunique() == 100
    assert len(trials_df) == 2000
    assert (trials_df["n_fix_50ms"] > 0).all(), "Found empty >=50ms trial!"
    assert int((images_df["mask_path"] != "").sum()) == 200

    images_df.to_parquet(out_root / "images.parquet", index=False)
    trials_df.to_parquet(out_root / "trials.parquet", index=False)
    fixations_df.to_parquet(out_root / "fixations.parquet", index=False)

    manifest = {
        "seed": RANDOM_SEED,
        "n_splits": 5,
        "group_col": "scene_id",
        "stratify_col": "source_dataset",
        "folds": {
            str(f): sorted(images_df.loc[images_df["fold"] == f, "scene_id"].unique().tolist())
            for f in range(5)
        },
        "counts": {
            "images": int(len(images_df)),
            "scenes": int(images_df["scene_id"].nunique()),
            "trials": int(len(trials_df)),
            "fixations_raw": int(len(fixations_df)),
            "fixations_ge_50ms": int(fixations_df["is_ge_50ms"].sum()),
            "fixations_ge_80ms": int(fixations_df["is_ge_80ms"].sum()),
            "saccade_start_bug_trials": int(trials_df["is_saccade_start_bug"].sum()),
            "mixed_scale_anomaly_trials": int(trials_df["is_mixed_scale_anomaly"].sum()),
            "uniform_1000x_outlier_trials": int(trials_df["is_uniform_1000x_outlier"].sum()),
            "zero_fix_trials_50ms": int((trials_df["n_fix_50ms"] == 0).sum()),
        },
    }
    with open(out_root / "split_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    summary = run_cartella_pipeline()
    print(json.dumps(summary["counts"], indent=2))
