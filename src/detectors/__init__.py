"""Unified registry for the 5 Stage-2 forensic detectors."""

from __future__ import annotations

import torch

from .base import BaseDetector, DetectorOutput
from .imlvit_wrapper import IMLViTDetector
from .npr_safe_wrappers import NPRDetector, SAFEDetector
from .trufor_wrapper import TruForDetector
from .ufd_wrapper import UniversalFakeDetectDetector

DETECTOR_NAMES = ("ufd", "npr", "safe", "trufor", "imlvit")


def load_detector(
    name: str,
    device: str | torch.device = "cuda",
    use_fp16: bool | None = None,
) -> BaseDetector:
    """Instantiate one of the 5 protocol-locked pretrained forensic detectors."""
    key = name.lower()
    if key == "ufd":
        return UniversalFakeDetectDetector(device=device, use_fp16=True if use_fp16 is None else use_fp16)
    if key == "npr":
        return NPRDetector(device=device, use_fp16=False if use_fp16 is None else use_fp16)
    if key == "safe":
        return SAFEDetector(device=device, use_fp16=False if use_fp16 is None else use_fp16)
    if key == "trufor":
        return TruForDetector(device=device, use_fp16=False if use_fp16 is None else use_fp16)
    if key == "imlvit":
        return IMLViTDetector(device=device, use_fp16=True if use_fp16 is None else use_fp16)
    raise ValueError(f"Unknown detector: {name}. Valid names: {DETECTOR_NAMES}")


__all__ = [
    "BaseDetector",
    "DetectorOutput",
    "DETECTOR_NAMES",
    "UniversalFakeDetectDetector",
    "NPRDetector",
    "SAFEDetector",
    "TruForDetector",
    "IMLViTDetector",
    "load_detector",
]
