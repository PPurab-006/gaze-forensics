"""Stage 4 Experiment B causal occlusion primitives strictly matching PROTOCOL.md §B.1-B.4."""

from __future__ import annotations

import zlib
from typing import Any

import numpy as np

try:
    from .exp_a_metrics import smooth_map_cv2
except ImportError:
    from exp_a_metrics import smooth_map_cv2

OCCLUSION_SIGMA_FRAC = 0.05  # Low-pass blur sigma = 5.0% * D_i
FEATHER_EDGE_FRAC = 0.01     # Mask feathering sigma = 1.0% * D_i
RANDOM_BLOB_FRAC = 0.04      # Random blob field sigma = 4.0% * D_i
RANDOM_K = 10                # K = 10 seeded smooth random masks


def select_top_q_mask(score_map: np.ndarray, k_pixels: int) -> np.ndarray:
    """Select exact top-k_pixels mask from 2D [H, W] score map with deterministic tie-breaking."""
    h, w = score_map.shape
    n_pix = h * w
    k = max(0, min(int(k_pixels), n_pix))
    mask = np.zeros(n_pix, dtype=bool)
    if k == 0:
        return mask.reshape(h, w)
    if k == n_pix:
        mask[:] = True
        return mask.reshape(h, w)
    order = np.argsort(-np.asarray(score_map, dtype=np.float64).ravel(), kind="mergesort")
    mask[order[:k]] = True
    return mask.reshape(h, w)


def make_random_blob_field(height: int, width: int, diag: float, image_uid: str, k_idx: int) -> np.ndarray:
    """Deterministic Gaussian-filtered white noise field (seed = 42 + k_idx + image CRC32)."""
    uid_hash = zlib.crc32(image_uid.encode("utf-8")) & 0xFFFFFFFF
    ss = np.random.SeedSequence([42 + int(k_idx), int(uid_hash)])
    rng = np.random.default_rng(ss)
    white = rng.standard_normal((height, width)).astype(np.float32)
    return smooth_map_cv2(white, RANDOM_BLOB_FRAC * float(diag))


def apply_feathered_occlusion(
    img_u8: np.ndarray,
    mask_bin: np.ndarray,
    diag: float,
    fill_mode: str = "blur",
    blurred_img_f32: np.ndarray | None = None,
) -> np.ndarray:
    """Apply feathered blur (primary), feathered mean (sensitivity), or sharp_mean (border check)."""
    if not np.any(mask_bin):
        return img_u8.copy()

    img_f = img_u8.astype(np.float32)
    if fill_mode == "sharp_mean":
        m_soft = mask_bin.astype(np.float32)[..., None]
        fill_f = img_f.mean(axis=(0, 1), keepdims=True)
    else:
        m_soft = np.clip(
            smooth_map_cv2(mask_bin.astype(np.float32), FEATHER_EDGE_FRAC * float(diag)),
            0.0,
            1.0,
        )[..., None]
        if fill_mode == "blur":
            fill_f = (
                blurred_img_f32
                if blurred_img_f32 is not None
                else smooth_map_cv2(img_f, OCCLUSION_SIGMA_FRAC * float(diag))
            )
        elif fill_mode == "mean":
            fill_f = img_f.mean(axis=(0, 1), keepdims=True)
        else:
            raise ValueError(f"Unknown fill_mode: {fill_mode}")

    occ = (1.0 - m_soft) * img_f + m_soft * fill_f
    return np.clip(np.rint(occ), 0.0, 255.0).astype(np.uint8)


def build_condition_masks(
    height: int,
    width: int,
    diag: float,
    image_uid: str,
    k_pixels: int,
    gaze_map: np.ndarray,
    cb_map: np.ndarray,
    gt_mask: np.ndarray | None = None,
    n_random: int = RANDOM_K,
) -> dict[str, Any]:
    """Construct shared condition masks (Gaze, CB, optional GT, and Random_0..K-1) at exact k_pixels."""
    masks: dict[str, Any] = {
        "gaze": select_top_q_mask(gaze_map, k_pixels),
        "cb": select_top_q_mask(cb_map, k_pixels),
        "random": [
            select_top_q_mask(make_random_blob_field(height, width, diag, image_uid, k), k_pixels)
            for k in range(n_random)
        ],
    }
    if gt_mask is not None:
        assert int(gt_mask.sum()) == int(k_pixels), f"GT area mismatch: {gt_mask.sum()} vs {k_pixels}"
        masks["gt"] = gt_mask.astype(bool)
    return masks
