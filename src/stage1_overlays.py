"""Stage 1 visual sanity overlays for Cartella et al. (2024) and de Winter et al. (2025)."""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def _plot_fixations_on_ax(
    ax: plt.Axes,
    img: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    durations_ms: np.ndarray | None = None,
    color: str = "#00e676",
    label: str | None = None,
) -> None:
    """Plot stimulus image and scatter fixations sized by duration."""
    ax.imshow(img)
    sizes = 30.0 if durations_ms is None else np.clip(18.0 + durations_ms * 0.25, 20.0, 180.0)
    ax.scatter(
        xs,
        ys,
        s=sizes,
        c=color,
        edgecolors="black",
        linewidths=0.7,
        alpha=0.88,
        label=label,
        zorder=4,
    )
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.axis("off")


def render_cartella_overlays(
    raw_root: Path = Path("data/cartella/raw/dataset"),
    proc_root: Path = Path("data/processed/cartella"),
    out_dir: Path = Path("outputs/stage1_overlays"),
) -> list[Path]:
    """Generate the 8 Cartella sanity-check PNGs (3 outliers, 2 saccade-bug comparisons, 3 masked)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    images_df = pd.read_parquet(proc_root / "images.parquet").set_index("image_uid")
    trials_df = pd.read_parquet(proc_root / "trials.parquet").set_index("trial_uid")
    fix_df = pd.read_parquet(proc_root / "fixations.parquet")
    with open(raw_root / "gaze_data.pickle", "rb") as f:
        gaze_raw = pickle.load(f)

    saved: list[Path] = []

    # 1. All 3 uniform 1000x outlier trials after /1000.0 normalization
    outlier_trials = trials_df[trials_df["is_uniform_1000x_outlier"]].index.tolist()
    for t_uid in outlier_trials:
        t_row = trials_df.loc[t_uid]
        im_row = images_df.loc[t_row["image_uid"]]
        img = np.asarray(Image.open(im_row["image_path"]).convert("RGB"))
        f_all = fix_df[fix_df["trial_uid"] == t_uid]
        f_50 = f_all[f_all["is_ge_50ms"]]

        fig, ax = plt.subplots(figsize=(7, 6), dpi=130)
        _plot_fixations_on_ax(ax, img, f_50["x_px"].to_numpy(), f_50["y_px"].to_numpy(), f_50["duration_ms"].to_numpy())
        ax.set_title(
            f"Cartella 1000x Fix (/1000.0): {t_uid}\n"
            f"Size={im_row['width']}x{im_row['height']} | >=50ms n={len(f_50)}/{len(f_all)} | Rating={t_row['rating']}",
            fontsize=10,
        )
        out_path = out_dir / f"cartella_outlier_{t_uid}.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    # 2. Two Saccade-start trials comparing old buggy x_fix (red) vs fixed Fixation centroids (green)
    sac_trials = [
        "semantic_aware__ADE_00000823__user_2",
        "semantic_aware__COCO_000000099424__user_4",
    ]
    for t_uid in sac_trials:
        t_row = trials_df.loc[t_uid]
        im_row = images_df.loc[t_row["image_uid"]]
        img = np.asarray(Image.open(im_row["image_path"]).convert("RGB"))
        raw_t = gaze_raw[t_row["scene_id"]][t_row["edit_type"]][t_row["user_slot"]]
        old_x = np.asarray(raw_t["x_fix"], dtype=float)
        old_y = np.asarray(raw_t["y_fix"], dtype=float)
        f_all = fix_df[fix_df["trial_uid"] == t_uid]
        f_50 = f_all[f_all["is_ge_50ms"]]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), dpi=130)
        _plot_fixations_on_ax(axes[0], img, old_x, old_y, color="#ff1744")
        axes[0].set_title(f"Old Buggy x_fix (Saccade means, n={len(old_x)})", fontsize=10)
        _plot_fixations_on_ax(axes[1], img, f_50["x_px"].to_numpy(), f_50["y_px"].to_numpy(), f_50["duration_ms"].to_numpy(), color="#00e676")
        if im_row["mask_path"]:
            mask = np.asarray(Image.open(im_row["mask_path"])) > 0
            for ax in axes:
                ax.contour(mask.astype(float), levels=[0.5], colors=["cyan"], linewidths=1.2)
        axes[1].set_title(f"Fixed I-VT Fixation Centroids >=50ms (n={len(f_50)}/{len(f_all)})", fontsize=10)
        fig.suptitle(f"Cartella Saccade-Start Bug Comparison: {t_uid} (Rating={t_row['rating']})", fontsize=11)
        out_path = out_dir / f"cartella_saccade_fix_{t_uid}.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    # 3. Three masked images (semantic_agnostic & semantic_aware) with >=50ms fixations + GT contour
    masked_uids = [
        "semantic_agnostic__ADE_00000823",
        "semantic_aware__ADE_00002560",
        "semantic_aware__COCO_000000050485",
    ]
    for im_uid in masked_uids:
        im_row = images_df.loc[im_uid]
        img = np.asarray(Image.open(im_row["image_path"]).convert("RGB"))
        mask = np.asarray(Image.open(im_row["mask_path"])) > 0
        f_50 = fix_df[(fix_df["image_uid"] == im_uid) & (fix_df["is_ge_50ms"])]

        fig, ax = plt.subplots(figsize=(7, 6), dpi=130)
        _plot_fixations_on_ax(ax, img, f_50["x_px"].to_numpy(), f_50["y_px"].to_numpy(), f_50["duration_ms"].to_numpy(), color="#ffea00")
        ax.contour(mask.astype(float), levels=[0.5], colors=["#00e5ff"], linewidths=1.8)
        ax.set_title(
            f"Cartella Masked + >=50ms Fixations: {im_uid}\n"
            f"MaskArea={100*im_row['mask_area_frac']:.1f}% | N_fix={len(f_50)} (5 obs) | MeanRating={im_row['mean_rating']:.2f}",
            fontsize=10,
        )
        out_path = out_dir / f"cartella_masked_{im_uid}.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


def render_dewinter_overlays(
    proc_root: Path = Path("data/processed/dewinter"),
    out_dir: Path = Path("outputs/stage1_overlays"),
) -> list[Path]:
    """Generate 4 de Winter 2AFC side-by-side sanity overlays (2 C2F + 2 F2C)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    images_df = pd.read_parquet(proc_root / "images.parquet")
    fix_df = pd.read_parquet(proc_root / "fixations.parquet")
    fix_100 = fix_df[fix_df["is_ge_100ms"]]

    saved: list[Path] = []
    # Pick 2 C2F (car + building) and 2 F2C (car + building)
    targets = []
    for cat in ("C2F", "F2C"):
        for obj in ("car", "building"):
            sub = images_df[(images_df["pair_cat"] == cat) & (images_df["obj_cat"] == obj)]
            pair_id = int(sorted(sub["pair_id"].unique())[0])
            targets.append((cat, obj, pair_id))

    for cat, obj, pair_id in targets:
        pair_imgs = images_df[images_df["pair_id"] == pair_id].sort_values("label")
        real_row = pair_imgs[pair_imgs["label"] == 0].iloc[0]
        ai_row = pair_imgs[pair_imgs["label"] == 1].iloc[0]

        img_real = np.asarray(Image.open(real_row["image_path"]).convert("RGB"))
        img_ai = np.asarray(Image.open(ai_row["image_path"]).convert("RGB"))

        f_real = fix_100[fix_100["image_uid"] == real_row["image_uid"]]
        f_ai = fix_100[fix_100["image_uid"] == ai_row["image_uid"]]

        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=130)
        _plot_fixations_on_ax(
            axes[0], img_real, f_real["x_px"].to_numpy(), f_real["y_px"].to_numpy(),
            f_real["duration_ms"].to_numpy(), color="#00e676",
        )
        axes[0].set_title(
            f"Real ({real_row['realism_level']}) | n_fix>=100ms={len(f_real)}",
            fontsize=10,
        )
        _plot_fixations_on_ax(
            axes[1], img_ai, f_ai["x_px"].to_numpy(), f_ai["y_px"].to_numpy(),
            f_ai["duration_ms"].to_numpy(), color="#ff5252",
        )
        axes[1].set_title(
            f"Midjourney v6.1 ({ai_row['realism_level']}) | n_fix>=100ms={len(f_ai)}",
            fontsize=10,
        )
        fig.suptitle(
            f"de Winter Pair #{pair_id} ({cat} / {obj}) | "
            f"Human 2AFC Acc={100*real_row['human_acc_2afc']:.1f}% | N_obs={int(real_row['n_observers'])}",
            fontsize=11,
        )
        out_path = out_dir / f"dewinter_{cat}_{obj}_pair{pair_id:02d}.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


if __name__ == "__main__":
    paths = render_cartella_overlays()
    if Path("data/processed/dewinter/images.parquet").is_file():
        paths.extend(render_dewinter_overlays())
    for p in paths:
        print("Saved:", p)
