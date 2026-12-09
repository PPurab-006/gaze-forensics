"""Unit tests for Stage 4 Experiment B occlusion geometry, determinism, and 0% FP32 logit parity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image

from detectors import DETECTOR_NAMES, load_detector
from exp_b_occlusion import (
    apply_feathered_occlusion,
    make_random_blob_field,
    select_top_q_mask,
)


def test_patch_coordinates_exact_area_and_random_determinism() -> None:
    # Asymmetric non-square map (H=60, W=100) checks row=y, col=x orientation
    h, w = 60, 100
    diag = float(np.hypot(w, h))
    s_map = np.zeros((h, w), dtype=np.float32)
    s_map[10:20, 75:95] = 1.0  # 200 pixels strictly in top-right quadrant (y in [10,20), x in [75,95))

    m10 = select_top_q_mask(s_map, round(0.10 * h * w))  # 600 px
    m20 = select_top_q_mask(s_map, round(0.20 * h * w))  # 1200 px
    m200 = select_top_q_mask(s_map, 200)
    assert m10.shape == (h, w)
    assert int(m10.sum()) == 600
    assert int(m20.sum()) == 1200
    assert int(m200.sum()) == 200
    # Top 200 pixels must match the exact (10:20, 75:95) rectangle
    assert m200[10:20, 75:95].all()

    # Deterministic random blobs across independent calls
    b1 = make_random_blob_field(h, w, diag, "semantic_aware__ADE_00000823", k_idx=3)
    b2 = make_random_blob_field(h, w, diag, "semantic_aware__ADE_00000823", k_idx=3)
    b3 = make_random_blob_field(h, w, diag, "semantic_aware__ADE_00000823", k_idx=4)
    assert np.array_equal(b1, b2)
    assert not np.array_equal(b1, b3)
    mb1 = select_top_q_mask(b1, 600)
    assert int(mb1.sum()) == 600

    # Zero-mask occlusion returns exact unmodified uint8 array
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    empty = np.zeros((h, w), dtype=bool)
    assert np.array_equal(apply_feathered_occlusion(img, empty, diag, "blur"), img)
    assert np.array_equal(apply_feathered_occlusion(img, empty, diag, "mean"), img)


def test_zero_occlusion_fp32_parity_against_stage2b_cache() -> None:
    cdf = pd.read_parquet("outputs/cache/predictions/cartella.parquet")
    row = cdf[cdf["edit_type"] == "semantic_aware"].iloc[0]
    with Image.open(row["image_path"]) as im:
        img_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)
    h, w = int(row["height"]), int(row["width"])
    diag = float(row["diagonal"])
    empty = np.zeros((h, w), dtype=bool)
    img_zero_occ = apply_feathered_occlusion(img_u8, empty, diag, "blur")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for name in DETECTOR_NAMES:
        det = load_detector(name, device=dev, use_fp16=False)
        out = det.predict_score_only(img_zero_occ)
        cached_logit = float(row[f"{name}_logit"])
        assert abs(out.logit - cached_logit) < 1e-5, f"{name}: {out.logit} vs {cached_logit}"
        del det
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

