"""UniversalFakeDetect (CLIP ViT-L/14 linear probe) wrapper with overlapping tiling & resblocks[-2] Grad-CAM."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .base import (
    CHECKPOINTS,
    THIRD_PARTY,
    BaseDetector,
    DetectorOutput,
    compute_gradcam_2d,
    isolated_repo_imports,
    safe_sigmoid,
    sliding_window_starts,
    to_rgb_pil,
)

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class UniversalFakeDetectDetector(BaseDetector):
    """Frozen CLIP ViT-L/14 + linear probe (`fc_weights.pth`), overlapping 224x224 tiling."""

    name = "ufd"

    def __init__(
        self,
        device: str | torch.device = "cuda",
        use_fp16: bool = True,
        tile_stride: int = 112,
        tile_batch_size: int = 4,
    ) -> None:
        super().__init__(device=device, use_fp16=use_fp16)
        self.tile_size = 224
        self.tile_stride = tile_stride
        self.tile_batch_size = tile_batch_size

        with isolated_repo_imports(THIRD_PARTY / "UniversalFakeDetect"):
            from models.clip import clip

            self.clip_model, _ = clip.load(
                "ViT-L/14",
                device="cpu",
                download_root=str(CHECKPOINTS / "clip"),
            )

        self.fc = nn.Linear(768, 1)
        fc_state = torch.load(CHECKPOINTS / "ufd_fc_weights.pth", map_location="cpu", weights_only=True)
        self.fc.load_state_dict(fc_state)

        self.clip_model = self.clip_model.float().to(self.device).eval()
        self.fc = self.fc.float().to(self.device).eval()
        for p in self.clip_model.parameters():
            p.requires_grad_(False)
        for p in self.fc.parameters():
            p.requires_grad_(False)

        self.normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)
        self.to_tensor = transforms.ToTensor()

    def _tile_batch_cam(self, batch: torch.Tensor) -> tuple[np.ndarray, np.ndarray, list[float]]:
        """Run forward + Grad-CAM on a batch of [B, 3, 224, 224] tiles via resblocks[-2]."""
        captured: dict[str, torch.Tensor] = {}
        # Verified in models/clip/model.py:240-243: VisionTransformer slices [CLS] after resblocks[-1],
        # discarding resblocks[-1] spatial tokens; resblocks[-2] spatial outputs feed resblocks[-1].ln_1
        # where [CLS] attends over all 16x16 patches (models/clip/model.py:189-190,204-205).
        target_block = self.clip_model.visual.transformer.resblocks[-2]

        def fwd_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            out.retain_grad()
            captured["act"] = out

        handle = target_block.register_forward_hook(fwd_hook)
        try:
            self.clip_model.zero_grad(set_to_none=True)
            self.fc.zero_grad(set_to_none=True)
            with torch.enable_grad():
                if self.use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        feats = self.clip_model.encode_image(batch)
                        logits = self.fc(feats.float()).squeeze(-1)
                else:
                    feats = self.clip_model.encode_image(batch)
                    logits = self.fc(feats).squeeze(-1)

                logits.sum().backward()
                act_lnd = captured["act"]  # [257, B, 1024]
                grad_lnd = act_lnd.grad
                if grad_lnd is None:
                    raise RuntimeError("Missing gradient on CLIP resblocks[-2] output")

                patch_act = act_lnd[1:, :, :].detach().float()  # [256, B, 1024]
                patch_grad = grad_lnd[1:, :, :].detach().float()
                grad_norms = patch_grad.norm(dim=(0, 2)).cpu().tolist()

                bsz, d_model = patch_act.shape[1], patch_act.shape[2]
                grid = int(round(math.sqrt(patch_act.shape[0])))
                act_4d = patch_act.permute(1, 2, 0).reshape(bsz, d_model, grid, grid)
                grad_4d = patch_grad.permute(1, 2, 0).reshape(bsz, d_model, grid, grid)
                cam = compute_gradcam_2d(act_4d, grad_4d)  # [B, 16, 16]
                cam_up = F.interpolate(
                    cam.unsqueeze(1),
                    size=(self.tile_size, self.tile_size),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(1)

            return (
                logits.detach().float().cpu().numpy(),
                cam_up.detach().cpu().numpy(),
                [float(g) for g in grad_norms],
            )
        finally:
            handle.remove()

    def _tile_batch_forward_only(self, batch: torch.Tensor) -> np.ndarray:
        """Run score-only forward pass on a batch of [B, 3, 224, 224] tiles without gradients."""
        with torch.inference_mode():
            if self.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    feats = self.clip_model.encode_image(batch)
                    logits = self.fc(feats.float()).squeeze(-1)
            else:
                feats = self.clip_model.encode_image(batch)
                logits = self.fc(feats).squeeze(-1)
        return logits.detach().float().cpu().numpy()

    def predict_and_attribute(self, image: Any, need_attr: bool = True) -> DetectorOutput:
        pil_img = to_rgb_pil(image)
        w, h = pil_img.size
        ten = self.normalize(self.to_tensor(pil_img))  # [3, H, W]

        # Diagnostic full-image bicubic resize to 224x224 (PROTOCOL.md §2)
        pil_224 = pil_img.resize((self.tile_size, self.tile_size), Image.Resampling.BICUBIC)
        ten_224 = self.normalize(self.to_tensor(pil_224)).unsqueeze(0).to(self.device)
        full_resize_224_logit = float(self._tile_batch_forward_only(ten_224)[0])
        full_resize_224_prob = safe_sigmoid(full_resize_224_logit)

        pad_h = max(0, self.tile_size - h)
        pad_w = max(0, self.tile_size - w)
        if pad_h > 0 or pad_w > 0:
            ten = F.pad(ten, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
        _, h_eff, w_eff = ten.shape

        ys = sliding_window_starts(h_eff, self.tile_size, self.tile_stride)
        xs = sliding_window_starts(w_eff, self.tile_size, self.tile_stride)
        coords = [(y0, x0) for y0 in ys for x0 in xs]
        tiles = torch.stack([ten[:, y0 : y0 + self.tile_size, x0 : x0 + self.tile_size] for y0, x0 in coords])

        tile_logits: list[float] = []
        grad_norms: list[float] = []

        if need_attr:
            acc_map = np.zeros((h_eff, w_eff), dtype=np.float64)
            count_map = np.zeros((h_eff, w_eff), dtype=np.float64)
            for i in range(0, len(coords), self.tile_batch_size):
                batch = tiles[i : i + self.tile_batch_size].to(self.device).requires_grad_(True)
                b_logits, b_cams, b_norms = self._tile_batch_cam(batch)
                tile_logits.extend(float(v) for v in b_logits)
                grad_norms.extend(b_norms)
                for (y0, x0), c_arr in zip(coords[i : i + self.tile_batch_size], b_cams):
                    acc_map[y0 : y0 + self.tile_size, x0 : x0 + self.tile_size] += c_arr
                    count_map[y0 : y0 + self.tile_size, x0 : x0 + self.tile_size] += 1.0
            stitched = (acc_map / np.maximum(count_map, 1.0))[:h, :w].astype(np.float32)
        else:
            for i in range(0, len(coords), self.tile_batch_size):
                batch = tiles[i : i + self.tile_batch_size].to(self.device)
                b_logits = self._tile_batch_forward_only(batch)
                tile_logits.extend(float(v) for v in b_logits)
            stitched = np.empty((0, 0), dtype=np.float32)

        mean_logit = float(np.mean(tile_logits))
        max_logit = float(np.max(tile_logits))
        prob = safe_sigmoid(mean_logit)

        return DetectorOutput(
            logit=mean_logit,
            prob=prob,
            attr_map=stitched,
            extra={
                "max_tile_logit": max_logit,
                "max_tile_prob": safe_sigmoid(max_logit),
                "full_resize_224_logit": full_resize_224_logit,
                "full_resize_224_prob": full_resize_224_prob,
                "n_tiles": len(coords),
                "min_patch_grad_norm": float(min(grad_norms)) if grad_norms else 0.0,
                "mean_patch_grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
            },
        )
