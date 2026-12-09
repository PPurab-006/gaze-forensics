"""Stage 2A profiling, FP16/FP32 parity verification, 20-image zero-overlap pilot, and 5-image sanity grids."""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import gc
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch

from detectors import DETECTOR_NAMES, load_detector

OUT_DIR = Path("outputs/stage2a_sanity")
CARTELLA_PROC = Path("data/processed/cartella")


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def profile_vram_and_speed(
    img_1024_path: Path,
    img_1344: np.ndarray,
) -> list[dict[str, Any]]:
    """Measure peak CUDA VRAM (MiB) and runtime (ms) on 1024x1024 and 1344x896 images."""
    configs: list[tuple[str, str, bool]] = [
        ("ufd", "cuda", False),
        ("ufd", "cuda", True),
        ("npr", "cuda", False),
        ("safe", "cuda", False),
        ("trufor", "cuda", False),
        ("trufor", "cuda", True),
        ("imlvit", "cuda", False),
        ("imlvit", "cuda", True),
    ]
    rows: list[dict[str, Any]] = []
    for name, dev, fp16 in configs:
        _cleanup_cuda()
        det = load_detector(name, device=dev, use_fp16=fp16)
        try:
            for size_label, inp in [("1024x1024", img_1024_path), ("1344x896", img_1344)]:
                try:
                    _ = det.predict_and_attribute(inp)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    t0 = time.perf_counter()
                    out = det.predict_and_attribute(inp)
                    torch.cuda.synchronize()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
                    row = {
                        "detector": name,
                        "device": dev,
                        "fp16": fp16,
                        "size": size_label,
                        "status": "OK",
                        "peak_vram_mib": round(peak_mib, 1),
                        "runtime_ms": round(elapsed_ms, 1),
                        "map_shape": list(out.attr_map.shape),
                    }
                except torch.cuda.OutOfMemoryError as e:
                    row = {
                        "detector": name,
                        "device": dev,
                        "fp16": fp16,
                        "size": size_label,
                        "status": f"OOM: {str(e).splitlines()[0]}",
                        "peak_vram_mib": None,
                        "runtime_ms": None,
                        "map_shape": None,
                    }
                print(f"[VRAM] {row}", flush=True)
                rows.append(row)
        finally:
            del det
            _cleanup_cuda()
    return rows


def check_fp16_parity(images_df: pd.DataFrame) -> dict[str, Any]:
    """Check FP16 vs FP32 numerical parity across 10 multi-resolution Cartella images."""
    # Pick 10 diverse resolutions from Cartella (zero-overlap ADE+LHQ scenes preferred)
    pool = images_df[images_df["source_dataset"].isin(["ADE", "LHQ"])].copy()
    picked = pool.drop_duplicates(subset=["width", "height"]).head(8)
    if len(picked) < 10:
        extra = pool[~pool["image_uid"].isin(picked["image_uid"])].head(10 - len(picked))
        picked = pd.concat([picked, extra], ignore_index=True)
    sample_paths = [Path(p) for p in picked["image_path"].tolist()]

    # Determine whether FP32 ref runs on CUDA or needs CPU fallback for memory-heavy ViT
    specs = [
        ("ufd", "cuda", "cuda", 1e-3, "logit"),
        ("trufor", "cuda", "cuda", 0.005, "map"),
        ("imlvit", "cuda", "cuda", 0.01, "map"),
    ]
    results: dict[str, Any] = {}
    for name, ref_dev, fp16_dev, thresh, target in specs:
        _cleanup_cuda()
        outs_32 = []
        det_ref = load_detector(name, device=ref_dev, use_fp16=False)
        try:
            for idx_p, p in enumerate(sample_paths):
                try:
                    outs_32.append(det_ref.predict_and_attribute(p))
                except torch.cuda.OutOfMemoryError:
                    print(f"[PARITY] {name} FP32 CUDA OOM on img {idx_p}; switching ref to CPU FP32", flush=True)
                    del det_ref
                    _cleanup_cuda()
                    det_ref = load_detector(name, device="cpu", use_fp16=False)
                    outs_32 = []
                    for j_p, sp in enumerate(sample_paths):
                        outs_32.append(det_ref.predict_and_attribute(sp))
                        print(f"[PARITY] {name} CPU FP32 {j_p+1}/{len(sample_paths)}", flush=True)
                    break
        finally:
            del det_ref
            _cleanup_cuda()

        outs_16 = []
        fp16_oom = False
        det_fp16 = load_detector(name, device=fp16_dev, use_fp16=True)
        try:
            for p in sample_paths:
                try:
                    outs_16.append(det_fp16.predict_and_attribute(p))
                except torch.cuda.OutOfMemoryError:
                    fp16_oom = True
                    break
        finally:
            del det_fp16
            _cleanup_cuda()

        if fp16_oom or len(outs_16) != len(outs_32):
            results[name] = {
                "n_images": len(outs_16),
                "target": target,
                "threshold": thresh,
                "fp16_oom_on_3050": True,
                "passed": False,
            }
            print(f"[PARITY] {name}: {results[name]}", flush=True)
            continue

        logit_diffs = [abs(o16.logit - o32.logit) for o16, o32 in zip(outs_16, outs_32)]
        map_diffs = [float(np.max(np.abs(o16.attr_map - o32.attr_map))) for o16, o32 in zip(outs_16, outs_32)]

        max_val = float(max(logit_diffs if target == "logit" else map_diffs))
        results[name] = {
            "n_images": len(sample_paths),
            "target": target,
            "threshold": thresh,
            "max_logit_diff": round(float(max(logit_diffs)), 6),
            "mean_logit_diff": round(float(np.mean(logit_diffs)), 6),
            "max_map_diff": round(float(max(map_diffs)), 6),
            "mean_map_diff": round(float(np.mean(map_diffs)), 6),
            "passed": bool(max_val < thresh),
        }
        print(f"[PARITY] {name}: {results[name]}", flush=True)
    return results


def run_20image_pilot(
    images_df: pd.DataFrame,
    locked_mode: dict[str, tuple[str, bool]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run all 5 detectors on 10 original vs 10 semantic_agnostic zero-overlap (ADE+LHQ) images."""
    zero_scenes = sorted(images_df.loc[images_df["source_dataset"].isin(["ADE", "LHQ"]), "scene_id"].unique())
    ade_5 = [s for s in zero_scenes if s.startswith("ADE_")][:5]
    lhq_5 = [s for s in zero_scenes if s.startswith("LHQ_")][:5]
    pilot_scenes = ade_5 + lhq_5
    pilot_df = images_df[
        images_df["scene_id"].isin(pilot_scenes) & images_df["edit_type"].isin(["original", "semantic_agnostic"])
    ].sort_values(["edit_type", "scene_id"])
    assert len(pilot_df) == 20

    summary: dict[str, Any] = {}
    raw_cache: dict[str, dict[str, Any]] = {}
    for name in DETECTOR_NAMES:
        dev, fp16 = locked_mode[name]
        _cleanup_cuda()
        det = load_detector(name, device=dev, use_fp16=fp16)
        orig_logits, fake_logits = [], []
        orig_probs, fake_probs = [], []
        min_ufd_grad = float("inf")
        raw_cache[name] = {}
        try:
            for row in pilot_df.itertuples():
                out = det.predict_and_attribute(row.image_path)
                assert out.attr_map.shape == (row.height, row.width)
                assert np.isfinite(out.attr_map).all()
                assert float(np.std(out.attr_map)) > 0.0, f"Constant map on {name} / {row.image_uid}"
                if name == "ufd":
                    g_min = out.extra["min_patch_grad_norm"]
                    assert g_min > 0.0, f"Zero patch grad norm on {row.image_uid}: {g_min}"
                    min_ufd_grad = min(min_ufd_grad, g_min)
                raw_cache[name][row.image_uid] = out
                if row.edit_type == "original":
                    orig_logits.append(out.logit)
                    orig_probs.append(out.prob)
                else:
                    fake_logits.append(out.logit)
                    fake_probs.append(out.prob)
        finally:
            del det
            _cleanup_cuda()

        summary[name] = {
            "device": dev,
            "fp16": fp16,
            "orig_mean_logit": round(float(np.mean(orig_logits)), 4),
            "fake_mean_logit": round(float(np.mean(fake_logits)), 4),
            "delta_logit_fake_minus_orig": round(float(np.mean(fake_logits) - np.mean(orig_logits)), 4),
            "orig_mean_prob": round(float(np.mean(orig_probs)), 4),
            "fake_mean_prob": round(float(np.mean(fake_probs)), 4),
            "delta_prob_fake_minus_orig": round(float(np.mean(fake_probs) - np.mean(orig_probs)), 4),
        }
        if name == "ufd":
            summary[name]["min_patch_grad_norm"] = float(min_ufd_grad)
    return summary, raw_cache


def render_sanity_grids(
    images_df: pd.DataFrame,
    locked_mode: dict[str, tuple[str, bool]],
) -> list[Path]:
    """Render 5 side-by-side attribution sanity PNGs under outputs/stage2a_sanity/."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fix_df = pd.read_parquet(CARTELLA_PROC / "fixations.parquet")
    fix_df = fix_df[fix_df["is_ge_50ms"]]
    im_idx = images_df.set_index("image_uid")

    selected_uids = [
        "semantic_aware__ADE_00000823",
        "semantic_aware__ADE_00002560",
        "semantic_agnostic__ADE_00003730",
        "pix2pix_magicbrush__ADE_00003730",
        "original__ADE_00003730",
    ]

    # Run all 5 detectors across the 5 selected images (1 detector at a time for clean VRAM)
    preds: dict[str, dict[str, Any]] = {uid: {} for uid in selected_uids}
    for name in DETECTOR_NAMES:
        dev, fp16 = locked_mode[name]
        _cleanup_cuda()
        det = load_detector(name, device=dev, use_fp16=fp16)
        try:
            for uid in selected_uids:
                preds[uid][name] = det.predict_and_attribute(im_idx.loc[uid, "image_path"])
        finally:
            del det
            _cleanup_cuda()

    saved: list[Path] = []
    for uid in selected_uids:
        row = im_idx.loc[uid]
        img = np.asarray(Image.open(row["image_path"]).convert("RGB"))
        h, w = img.shape[:2]
        diag = float(np.hypot(w, h))

        mask = None
        if row["mask_path"]:
            mask = np.asarray(Image.open(row["mask_path"])) > 0

        # Human fixation density heatmap (>=50ms, sigma=2% of diagonal)
        f_sub = fix_df[fix_df["image_uid"] == uid]
        hmap = np.zeros((h, w), dtype=np.float64)
        np.add.at(hmap, (f_sub["y_int"].to_numpy(), f_sub["x_int"].to_numpy()), 1.0)
        hmap = gaussian_filter(hmap, sigma=0.02 * diag)

        fig, axes = plt.subplots(1, 7, figsize=(26, 4.2), dpi=130)
        axes[0].imshow(img)
        if mask is not None:
            axes[0].contour(mask.astype(float), levels=[0.5], colors=["cyan"], linewidths=1.5)
        axes[0].set_title(f"Input ({row['edit_type']})\nMeanRating={row['mean_rating']:.2f}", fontsize=9)
        axes[0].axis("off")

        axes[1].imshow(img, alpha=0.55)
        axes[1].imshow(hmap, cmap="hot", alpha=0.65)
        if mask is not None:
            axes[1].contour(mask.astype(float), levels=[0.5], colors=["cyan"], linewidths=1.2)
        axes[1].set_title(f"Human Gaze (>=50ms)\nN_fix={len(f_sub)} (5 obs)", fontsize=9)
        axes[1].axis("off")

        for col_idx, name in enumerate(DETECTOR_NAMES, start=2):
            out = preds[uid][name]
            amap = out.attr_map
            vmax = float(np.percentile(amap, 99.5)) if amap.max() > 0 else 1.0
            vmin = float(amap.min())
            if vmax <= vmin:
                vmax = vmin + 1e-6
            axes[col_idx].imshow(img, alpha=0.35)
            axes[col_idx].imshow(amap, cmap="viridis", alpha=0.75, vmin=vmin, vmax=vmax)
            if mask is not None:
                axes[col_idx].contour(mask.astype(float), levels=[0.5], colors=["cyan"], linewidths=1.0)
            axes[col_idx].set_title(f"{name.upper()} (raw)\nz={out.logit:+.2f} | p={out.prob:.3f}", fontsize=9)
            axes[col_idx].axis("off")

        fig.suptitle(f"Stage 2A Raw Attribution Sanity Grid: {uid} ({w}x{h})", fontsize=11)
        out_path = OUT_DIR / f"sanity_grid_{uid}.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved.append(out_path)

    return saved


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    images_df = pd.read_parquet(CARTELLA_PROC / "images.parquet")

    im_1024_row = images_df[
        (images_df["edit_type"] == "original") & (images_df["width"] == 1024) & (images_df["height"] == 1024)
    ].iloc[0]
    rng = np.random.default_rng(42)
    synth_1344 = rng.integers(0, 256, size=(896, 1344, 3), dtype=np.uint8)

    vram_rows = profile_vram_and_speed(Path(im_1024_row["image_path"]), synth_1344)
    parity = check_fp16_parity(images_df)

    # Lock RTX 3050 precision rule based on observed VRAM/OOM and parity check
    def _fits(det_name: str, fp16: bool) -> bool:
        hits = [r for r in vram_rows if r["detector"] == det_name and r["fp16"] == fp16]
        return all(r["status"] == "OK" for r in hits)

    locked_mode: dict[str, tuple[str, bool]] = {
        "ufd": ("cuda", True if parity["ufd"]["passed"] and _fits("ufd", True) else False),
        "npr": ("cuda", False),
        "safe": ("cuda", False),
        "trufor": (
            "cuda" if _fits("trufor", False) else ("cuda" if _fits("trufor", True) and parity["trufor"]["passed"] else "cpu"),
            False if _fits("trufor", False) else (_fits("trufor", True) and parity["trufor"]["passed"]),
        ),
        "imlvit": (
            "cuda" if _fits("imlvit", False) else ("cuda" if _fits("imlvit", True) and parity["imlvit"]["passed"] else "cpu"),
            False if _fits("imlvit", False) else (_fits("imlvit", True) and parity["imlvit"]["passed"]),
        ),
    }

    pilot_summary, _ = run_20image_pilot(images_df, locked_mode)
    grid_paths = [str(p) for p in render_sanity_grids(images_df, locked_mode)]

    report = {
        "vram_profile": vram_rows,
        "fp16_parity": parity,
        "locked_mode": {k: {"device": v[0], "fp16": v[1]} for k, v in locked_mode.items()},
        "pilot_20_images": pilot_summary,
        "sanity_grids": grid_paths,
    }
    with open(OUT_DIR / "stage2a_summary.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
