"""Shared utilities, output contract, Grad-CAM, and isolated repo imports for detectors."""

from __future__ import annotations

import contextlib
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY = REPO_ROOT / "third_party"
CHECKPOINTS = REPO_ROOT / "checkpoints"

COLLIDING_PREFIXES = ("models", "networks", "modules", "utils", "lib", "dataset", "data", "options")


@dataclass
class DetectorOutput:
    """Standardized output across all 5 forensic detectors."""

    logit: float
    prob: float
    attr_map: np.ndarray  # [H, W] float32, non-negative raw attribution map
    extra: dict[str, Any] = field(default_factory=dict)


@contextlib.contextmanager
def isolated_repo_imports(repo_path: Path) -> Iterator[None]:
    """Temporarily prepend `repo_path` to `sys.path` and isolate top-level namespace packages."""
    saved_modules: dict[str, Any] = {}
    for k in list(sys.modules.keys()):
        top = k.split(".", 1)[0]
        if top in COLLIDING_PREFIXES:
            saved_modules[k] = sys.modules.pop(k)
    repo_str = str(repo_path.resolve())
    sys.path.insert(0, repo_str)
    try:
        yield
    finally:
        if repo_str in sys.path:
            sys.path.remove(repo_str)
        for k in list(sys.modules.keys()):
            top = k.split(".", 1)[0]
            if top in COLLIDING_PREFIXES:
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)


def compute_gradcam_2d(activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
    """Compute ReLU-gated 2D Grad-CAM [B, H_f, W_f] from BCHW activations & gradients."""
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations).sum(dim=1)
    return F.relu(cam)


def sliding_window_starts(length: int, window: int, max_stride: int) -> list[int]:
    """Return overlapping window start indices covering [0, length) identically with zero border loss."""
    if length <= window:
        return [0]
    n_steps = max(2, math.ceil((length - window) / max_stride) + 1)
    starts = np.linspace(0, length - window, n_steps)
    out = sorted({int(round(s)) for s in starts})
    if out[0] != 0:
        out.insert(0, 0)
    if out[-1] != length - window:
        out.append(length - window)
    return out


def to_rgb_pil(image: Image.Image | np.ndarray | str | Path) -> Image.Image:
    """Normalize input image representation to RGB PIL.Image."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return im.convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(image)}")


def safe_logit(prob: float, eps: float = 1e-6) -> float:
    """Compute strictly monotonic logit(clip(prob, eps, 1-eps))."""
    p = min(max(float(prob), eps), 1.0 - eps)
    return float(math.log(p / (1.0 - p)))


def safe_sigmoid(logit: float, clip_val: float = 60.0) -> float:
    """Compute numerically stable sigmoid(logit)."""
    return float(1.0 / (1.0 + math.exp(-max(min(float(logit), clip_val), -clip_val))))


class BaseDetector:
    """Common interface for all 5 forensic detectors."""

    name: str

    def __init__(self, device: str | torch.device = "cuda", use_fp16: bool = False) -> None:
        self.device = torch.device(device)
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")

    def predict_and_attribute(self, image: Image.Image | np.ndarray | str | Path, need_attr: bool = True) -> DetectorOutput:
        raise NotImplementedError

    def predict_score_only(self, image: Image.Image | np.ndarray | str | Path) -> DetectorOutput:
        """Fast score-only forward pass without backward/Grad-CAM attribution."""
        return self.predict_and_attribute(image, need_attr=False)
