"""Stage 2B resumable FP32 CUDA inference & compressed float16 attribution caching (560 images x 5 detectors)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.detectors import load_detector

# Run fast detectors first, UFD last per Stage 2B specification
FAST_TO_SLOW_DETECTORS = ("npr", "safe", "trufor", "imlvit", "ufd")
REGIMES = {
    "cartella": Path("data/processed/cartella/images.parquet"),
    "dewinter": Path("data/processed/dewinter/images.parquet"),
}
CACHE_ROOT = Path("outputs/cache")
PRED_DIR = CACHE_ROOT / "predictions"
ATTR_DIR = CACHE_ROOT / "attributions"


def _atomic_save_npz(out_path: Path, **arrays: np.ndarray) -> None:
    """Atomically write compressed .npz via .tmp + flush + os.replace."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".npz.tmp")
    with open(tmp_path, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)


def _load_existing_jsonl(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    """Load existing completed image records from JSONL safely."""
    records: dict[str, dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return records
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records[rec["image_uid"]] = rec
            except json.JSONDecodeError:
                continue
    return records


def _extract_scalar_record(
    image_uid: str,
    detector_name: str,
    width: int,
    height: int,
    out: Any,
    elapsed_ms: float,
    f16_max_abs_diff: float,
) -> dict[str, Any]:
    """Build exact float64 scalar record from DetectorOutput."""
    rec: dict[str, Any] = {
        "image_uid": image_uid,
        "detector": detector_name,
        "width": int(width),
        "height": int(height),
        "logit": float(out.logit),
        "prob": float(out.prob),
        "runtime_ms": float(elapsed_ms),
        "f16_max_abs_diff": float(f16_max_abs_diff),
        "attr_min": float(out.attr_map.min()),
        "attr_max": float(out.attr_map.max()),
        "attr_mean": float(out.attr_map.mean()),
    }
    if detector_name == "ufd":
        rec["ufd_max_tile_logit"] = float(out.extra["max_tile_logit"])
        rec["ufd_max_tile_prob"] = float(out.extra["max_tile_prob"])
        rec["ufd_full_resize_224_logit"] = float(out.extra["full_resize_224_logit"])
        rec["ufd_full_resize_224_prob"] = float(out.extra["full_resize_224_prob"])
        rec["ufd_n_tiles"] = int(out.extra["n_tiles"])
        rec["ufd_min_patch_grad_norm"] = float(out.extra["min_patch_grad_norm"])
        rec["ufd_mean_patch_grad_norm"] = float(out.extra["mean_patch_grad_norm"])
    elif detector_name == "imlvit":
        rec["imlvit_n_tiles"] = int(out.extra["n_tiles"])
        rec["imlvit_global_max"] = float(out.extra["global_max"])
        rec["imlvit_global_mean"] = float(out.extra["global_mean"])
        rec["imlvit_global_max_logit"] = float(out.extra["global_max_logit"])
        rec["imlvit_global_mean_logit"] = float(out.extra["global_mean_logit"])
    elif detector_name == "trufor":
        conf = out.extra["conf_map"]
        rec["trufor_conf_mean"] = float(conf.mean())
        rec["trufor_conf_max"] = float(conf.max())
        conf_weighted = out.attr_map * conf
        rec["trufor_conf_weighted_max"] = float(conf_weighted.max())
        rec["trufor_conf_weighted_mean"] = float(conf_weighted.mean())
    return rec


def cache_regime_detector(
    regime: str,
    detector_name: str,
    images_df: pd.DataFrame,
    device: str = "cuda",
) -> dict[str, dict[str, Any]]:
    """Run and cache exact FP32 CUDA predictions & float16 maps for one (regime, detector)."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = PRED_DIR / f"{regime}__{detector_name}.jsonl"
    out_attr_dir = ATTR_DIR / regime / detector_name
    out_attr_dir.mkdir(parents=True, exist_ok=True)

    existing = _load_existing_jsonl(jsonl_path)
    todo_indices: list[int] = []
    for idx, row in enumerate(images_df.itertuples()):
        attr_path = out_attr_dir / f"{row.image_uid}.npz"
        if row.image_uid in existing and attr_path.is_file() and attr_path.stat().st_size > 0:
            continue
        todo_indices.append(idx)

    total = len(images_df)
    if not todo_indices:
        print(f"[{regime}/{detector_name}] Already complete ({total}/{total} cached). Skipping.")
        return existing

    print(
        f"[{regime}/{detector_name}] Starting FP32 {device}: "
        f"{total - len(todo_indices)}/{total} cached, {len(todo_indices)} remaining...",
        flush=True,
    )

    det = load_detector(detector_name, device=device, use_fp16=False)
    done_now = 0
    t_start = time.perf_counter()

    # Keep track of first 10 newly computed maps' float16 precision check
    f16_diffs_checked: list[float] = []

    try:
        with open(jsonl_path, "a") as jf:
            for idx in todo_indices:
                row = images_df.iloc[idx]
                uid = str(row["image_uid"])
                w = int(row["width"])
                h = int(row["height"])
                img_path = str(row["image_path"])

                if torch.cuda.is_available() and device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = det.predict_and_attribute(img_path, need_attr=True)
                if torch.cuda.is_available() and device.startswith("cuda"):
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                assert out.attr_map.shape == (h, w), f"{uid} shape {out.attr_map.shape} != {(h, w)}"
                assert np.isfinite(out.attr_map).all(), f"Non-finite attr_map on {uid}"
                assert np.isfinite(out.logit) and 0.0 <= out.prob <= 1.0, f"Invalid score on {uid}"
                if detector_name == "ufd":
                    assert out.extra["min_patch_grad_norm"] > 0.0, f"Zero UFD patch grad on {uid}"

                attr_f16 = out.attr_map.astype(np.float16)
                f16_diff = float(np.max(np.abs(out.attr_map - attr_f16.astype(np.float32))))
                if len(f16_diffs_checked) < 10:
                    assert f16_diff < 1e-3, f"float16 diff {f16_diff} >= 1e-3 on {regime}/{detector_name}/{uid}"
                    f16_diffs_checked.append(f16_diff)

                save_dict: dict[str, np.ndarray] = {"attr": attr_f16}
                if detector_name == "trufor":
                    conf = out.extra["conf_map"]
                    conf_f16 = conf.astype(np.float16)
                    conf_diff = float(np.max(np.abs(conf - conf_f16.astype(np.float32))))
                    if len(f16_diffs_checked) <= 10:
                        assert conf_diff < 1e-3, f"TruFor conf float16 diff {conf_diff} >= 1e-3 on {uid}"
                    save_dict["conf"] = conf_f16

                attr_path = out_attr_dir / f"{uid}.npz"
                _atomic_save_npz(attr_path, **save_dict)

                rec = _extract_scalar_record(uid, detector_name, w, h, out, elapsed_ms, f16_diff)
                jf.write(json.dumps(rec) + "\n")
                jf.flush()
                existing[uid] = rec
                done_now += 1

                if done_now == 1 or done_now % 20 == 0 or done_now == len(todo_indices):
                    elapsed_s = time.perf_counter() - t_start
                    rate = done_now / max(elapsed_s, 1e-6)
                    eta_s = (len(todo_indices) - done_now) / max(rate, 1e-6)
                    print(
                        f"  [{regime}/{detector_name}] {done_now}/{len(todo_indices)} new "
                        f"({len(existing)}/{total} total) | {elapsed_ms:.1f} ms/img | ETA {eta_s/60.0:.1f} min",
                        flush=True,
                    )
    finally:
        del det
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return existing


def build_regime_parquet(regime: str, images_df: pd.DataFrame) -> Path:
    """Assemble wide per-image scalar prediction parquet from verified JSONL caches."""
    merged = images_df.copy()
    for det_name in FAST_TO_SLOW_DETECTORS:
        jsonl_path = PRED_DIR / f"{regime}__{det_name}.jsonl"
        recs = _load_existing_jsonl(jsonl_path)
        if len(recs) < len(images_df):
            raise RuntimeError(f"Incomplete cache for {regime}/{det_name}: {len(recs)}/{len(images_df)}")
        det_rows = []
        for uid in merged["image_uid"]:
            r = recs[str(uid)]
            prefixed: dict[str, Any] = {"image_uid": str(uid)}
            for k, v in r.items():
                if k in ("image_uid", "detector", "width", "height"):
                    continue
                col = k if k.startswith(f"{det_name}_") else f"{det_name}_{k}"
                prefixed[col] = v
            det_rows.append(prefixed)
        merged = merged.merge(pd.DataFrame(det_rows), on="image_uid", how="left")

    out_parquet = PRED_DIR / f"{regime}.parquet"
    tmp_parquet = out_parquet.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp_parquet, index=False)
    os.replace(tmp_parquet, out_parquet)
    print(f"[{regime}] Wrote {out_parquet} ({len(merged)} rows x {merged.shape[1]} cols)", flush=True)
    return out_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2B resumable FP32 prediction & attribution caching.")
    parser.add_argument("--regimes", nargs="+", default=["cartella", "dewinter"], choices=list(REGIMES.keys()))
    parser.add_argument("--detectors", nargs="+", default=list(FAST_TO_SLOW_DETECTORS), choices=list(FAST_TO_SLOW_DETECTORS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-parquet", action="store_true")
    args = parser.parse_args()

    # Run fast detectors before UFD across requested regimes
    ordered_dets = [d for d in FAST_TO_SLOW_DETECTORS if d in args.detectors]
    for det_name in ordered_dets:
        for regime in args.regimes:
            images_df = pd.read_parquet(REGIMES[regime])
            cache_regime_detector(regime, det_name, images_df, device=args.device)

    if not args.skip_parquet:
        for regime in args.regimes:
            jsonl_ready = all((PRED_DIR / f"{regime}__{d}.jsonl").is_file() for d in FAST_TO_SLOW_DETECTORS)
            if jsonl_ready:
                images_df = pd.read_parquet(REGIMES[regime])
                build_regime_parquet(regime, images_df)


if __name__ == "__main__":
    main()
