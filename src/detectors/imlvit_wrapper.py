"""IML-ViT (CASIAv2-only MIT checkpoint) wrapper with top-left 1024 padding & 2-tile 1344x896 sliding window."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from .base import (
    CHECKPOINTS,
    THIRD_PARTY,
    BaseDetector,
    DetectorOutput,
    isolated_repo_imports,
    safe_logit,
    sliding_window_starts,
    to_rgb_pil,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _linear_blend_weights_1d(length: int, has_prev: bool, has_next: bool, overlap: int) -> np.ndarray:
    """Build 1D linear blend weights for seamless sliding-window stitching."""
    w = np.ones(length, dtype=np.float64)
    if overlap <= 0:
        return w
    if has_prev:
        w[:overlap] = np.linspace(1e-3, 1.0, overlap, dtype=np.float64)
    if has_next:
        w[-overlap:] = np.linspace(1.0, 1e-3, overlap, dtype=np.float64)
    return w


class IMLViTDetector(BaseDetector):
    """IML-ViT evaluator locked strictly to `iml-vit_checkpoint_casiav2_20231014.pth`."""

    name = "imlvit"

    def __init__(self, device: str | torch.device = "cuda", use_fp16: bool = True) -> None:
        super().__init__(device=device, use_fp16=use_fp16)
        self.input_size = 1024

        imlvit_dir = THIRD_PARTY / "IML-ViT"
        with isolated_repo_imports(imlvit_dir):
            from iml_vit_model import iml_vit_model

            self.model = iml_vit_model(input_size=self.input_size)

        ckpt_path = CHECKPOINTS / "iml-vit_checkpoint_casiav2_20231014.pth"
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = state["model"] if isinstance(state, dict) and "model" in state else state
        self.model.load_state_dict(sd, strict=True)
        self.model = self.model.to(self.device).eval()

        self.to_tensor = transforms.ToTensor()
        self.norm = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def _forward_tile_prob(self, tile_3hw: torch.Tensor) -> np.ndarray:
        """Predict sigmoid manipulation probability on one [3, <=1024, <=1024] tile padded top-left."""
        _, th, tw = tile_3hw.shape
        pad_b = self.input_size - th
        pad_r = self.input_size - tw
        if pad_b > 0 or pad_r > 0:
            padded = F.pad(tile_3hw, (0, pad_r, 0, pad_b), mode="constant", value=0.0)
        else:
            padded = tile_3hw
        x = padded.unsqueeze(0).to(self.device)

        with torch.inference_mode():
            if self.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = self.model.encoder_net(x)
                    fpn_out = self.model.featurePyramid_net(feats)
                    pred_logits = self.model.predict_head(list(fpn_out.values()))
                    up = F.interpolate(
                        pred_logits.float(),
                        size=(self.input_size, self.input_size),
                        mode="bilinear",
                        align_corners=False,
                    )
            else:
                feats = self.model.encoder_net(x)
                fpn_out = self.model.featurePyramid_net(feats)
                pred_logits = self.model.predict_head(list(fpn_out.values()))
                up = F.interpolate(
                    pred_logits,
                    size=(self.input_size, self.input_size),
                    mode="bilinear",
                    align_corners=False,
                )
            prob_1024 = torch.sigmoid(up)[0, 0].cpu().numpy().astype(np.float32)

        return prob_1024[:th, :tw]

    def predict_and_attribute(self, image: Any, need_attr: bool = True) -> DetectorOutput:
        pil_img = to_rgb_pil(image)
        w, h = pil_img.size
        ten = self.norm(self.to_tensor(pil_img))  # [3, H, W]

        if h <= self.input_size and w <= self.input_size:
            prob_map = self._forward_tile_prob(ten)
            xs = [0]
            ys = [0]
            n_tiles = 1
        else:
            # max_stride=1023 ensures any 1024 < W <= 2048 uses exact 2-tile [0, 1024) + [W-1024, W) window
            ys = sliding_window_starts(h, self.input_size, max_stride=1023)
            xs = sliding_window_starts(w, self.input_size, max_stride=1023)
            acc = np.zeros((h, w), dtype=np.float64)
            w_acc = np.zeros((h, w), dtype=np.float64)

            ov_y = (ys[0] + self.input_size - ys[1]) if len(ys) > 1 else 0
            ov_x = (xs[0] + self.input_size - xs[1]) if len(xs) > 1 else 0
            for yi, y0 in enumerate(ys):
                th = min(self.input_size, h - y0)
                wy = _linear_blend_weights_1d(th, yi > 0, yi < len(ys) - 1, ov_y)
                for xi, x0 in enumerate(xs):
                    tw = min(self.input_size, w - x0)
                    wx = _linear_blend_weights_1d(tw, xi > 0, xi < len(xs) - 1, ov_x)
                    weight_2d = np.outer(wy, wx)
                    tile_prob = self._forward_tile_prob(ten[:, y0 : y0 + th, x0 : x0 + tw])
                    acc[y0 : y0 + th, x0 : x0 + tw] += tile_prob * weight_2d
                    w_acc[y0 : y0 + th, x0 : x0 + tw] += weight_2d

            prob_map = (acc / np.maximum(w_acc, 1e-8)).astype(np.float32)
            n_tiles = len(ys) * len(xs)

        k_top = max(1, int(math.ceil(0.01 * prob_map.size)))
        top1p = float(np.mean(np.partition(prob_map.ravel(), -k_top)[-k_top:]))
        top1p_logit = safe_logit(top1p)
        gmax = float(prob_map.max())
        gmean = float(prob_map.mean())

        return DetectorOutput(
            logit=top1p_logit,
            prob=top1p,
            attr_map=prob_map if need_attr else np.empty((0, 0), dtype=np.float32),
            extra={
                "n_tiles": n_tiles,
                "xs": xs,
                "ys": ys,
                "global_max": gmax,
                "global_max_logit": safe_logit(gmax),
                "global_mean": gmean,
                "global_mean_logit": safe_logit(gmean),
            },
        )
