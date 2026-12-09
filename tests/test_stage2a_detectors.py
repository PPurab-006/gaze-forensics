"""Stage 2A unit tests for all 5 detector wrappers, grad checks, and 2-tile IML-ViT output."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from detectors import DETECTOR_NAMES, load_detector


def test_ufd_nonzero_patch_gradient_and_tile_shape() -> None:
    df = pd.read_parquet("data/processed/cartella/images.parquet")
    row = df[(df["edit_type"] == "semantic_agnostic") & (df["source_dataset"] == "ADE")].iloc[0]
    det = load_detector("ufd", device="cuda" if torch.cuda.is_available() else "cpu", use_fp16=True)
    out = det.predict_and_attribute(row["image_path"])
    assert out.attr_map.shape == (row["height"], row["width"])
    assert out.attr_map.dtype == np.float32
    assert np.isfinite(out.attr_map).all()
    assert out.extra["min_patch_grad_norm"] > 0.0
    assert float(out.attr_map.std()) > 0.0


def test_all_detectors_valid_maps_and_imlvit_2tile_1344x896() -> None:
    df = pd.read_parquet("data/processed/cartella/images.parquet")
    row = df[(df["edit_type"] == "original") & (df["source_dataset"] == "LHQ")].iloc[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    for name in DETECTOR_NAMES:
        use_fp16 = name in ("ufd", "trufor", "imlvit") and dev == "cuda"
        try:
            det = load_detector(name, device=dev, use_fp16=use_fp16)
            out = det.predict_and_attribute(row["image_path"])
        except torch.cuda.OutOfMemoryError:
            det = load_detector(name, device="cpu", use_fp16=False)
            out = det.predict_and_attribute(row["image_path"])
        assert out.attr_map.shape == (row["height"], row["width"]), name
        assert np.isfinite(out.attr_map).all(), name
        assert float(out.attr_map.std()) > 0.0, name
        assert 0.0 <= out.prob <= 1.0, name
        del det
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Exact (896, 1344) 2-tile IML-ViT check (Regime 2 native dimensions)
    rng = np.random.default_rng(123)
    synth_1344 = rng.integers(0, 256, size=(896, 1344, 3), dtype=np.uint8)
    try:
        iml = load_detector("imlvit", device=dev, use_fp16=(dev == "cuda"))
        out_2tile = iml.predict_and_attribute(synth_1344)
    except torch.cuda.OutOfMemoryError:
        iml = load_detector("imlvit", device="cpu", use_fp16=False)
        out_2tile = iml.predict_and_attribute(synth_1344)
    assert out_2tile.attr_map.shape == (896, 1344)
    assert out_2tile.extra["n_tiles"] == 2
    assert out_2tile.extra["xs"] == [0, 320]
    assert np.isfinite(out_2tile.attr_map).all()
    assert float(out_2tile.attr_map.std()) > 0.0

    # Dynamic 2-tile check on 1444x896 (matching Set 2 34_Real_futuristic_car.png dimensions)
    synth_1444 = rng.integers(0, 256, size=(896, 1444, 3), dtype=np.uint8)
    out_1444 = iml.predict_and_attribute(synth_1444)
    assert out_1444.attr_map.shape == (896, 1444)
    assert out_1444.extra["n_tiles"] == 2
    assert out_1444.extra["xs"] == [0, 420]
    assert out_1444.extra["ys"] == [0]
    assert np.isfinite(out_1444.attr_map).all()
    assert float(out_1444.attr_map.std()) > 0.0

    # Verify strict monotonicity: score_logit == logit(clip(score_prob, 1e-6, 1-1e-6))
    p_clip = min(max(out_1444.prob, 1e-6), 1.0 - 1e-6)
    assert abs(out_1444.logit - float(np.log(p_clip / (1.0 - p_clip)))) < 1e-9
    # Verify global_max >= top1% >= global_mean
    assert out_1444.extra["global_max"] >= out_1444.prob >= out_1444.extra["global_mean"]


def test_ufd_diagnostics_trufor_conf_and_score_only_parity() -> None:
    df = pd.read_parquet("data/processed/cartella/images.parquet")
    row = df[(df["edit_type"] == "semantic_aware") & (df["source_dataset"] == "ADE")].iloc[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ufd = load_detector("ufd", device=dev, use_fp16=False)
    out_full = ufd.predict_and_attribute(row["image_path"])
    out_fast = ufd.predict_score_only(row["image_path"])
    assert "max_tile_logit" in out_full.extra
    assert "full_resize_224_logit" in out_full.extra
    assert np.isfinite(out_full.extra["full_resize_224_logit"])
    assert abs(out_full.logit - out_fast.logit) < 1e-5
    assert abs(out_full.extra["full_resize_224_logit"] - out_fast.extra["full_resize_224_logit"]) < 1e-5
    assert out_fast.attr_map.size == 0
    del ufd
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tru = load_detector("trufor", device=dev, use_fp16=False)
    out_t = tru.predict_and_attribute(row["image_path"])
    conf = out_t.extra["conf_map"]
    assert conf.shape == (row["height"], row["width"])
    assert np.isfinite(conf).all()
    assert 0.0 <= float(conf.min()) <= float(conf.max()) <= 1.0
