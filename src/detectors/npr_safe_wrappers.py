"""Shared truncated-ResNet Grad-CAM base and wrappers for NPR-DeepfakeDetection and SAFE."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from .base import (
    CHECKPOINTS,
    THIRD_PARTY,
    BaseDetector,
    DetectorOutput,
    compute_gradcam_2d,
    isolated_repo_imports,
    to_rgb_pil,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _TruncatedResNetCAMDetector(BaseDetector):
    """Base Grad-CAM wrapper over ResNet `layer2` (stride 8) at native resolution."""

    def __init__(
        self,
        model: nn.Module,
        normalize_imagenet: bool,
        two_class_logits: bool,
        device: str | torch.device = "cuda",
        use_fp16: bool = False,
    ) -> None:
        super().__init__(device=device, use_fp16=use_fp16)
        self.model = model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.normalize_imagenet = normalize_imagenet
        self.two_class_logits = two_class_logits
        self.to_tensor = transforms.ToTensor()
        self.norm = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def predict_and_attribute(self, image: Any, need_attr: bool = True) -> DetectorOutput:
        pil_img = to_rgb_pil(image)
        w, h = pil_img.size
        ten = self.to_tensor(pil_img)  # [3, H, W] in [0, 1]
        if self.normalize_imagenet:
            ten = self.norm(ten)

        # Native resolution without Resize/CenterCrop; trim at most 1px to even dims for stride-2 residual/DWT
        h_even = h - (h % 2)
        w_even = w - (w % 2)
        ten_in = ten[:, :h_even, :w_even].unsqueeze(0).to(self.device)

        if not need_attr:
            with torch.inference_mode():
                if self.use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        raw_out = self.model(ten_in)
                else:
                    raw_out = self.model(ten_in)
                logit_t = (raw_out[:, 1] - raw_out[:, 0]) if self.two_class_logits else raw_out.squeeze(-1)
            logit_val = float(logit_t.detach().float().item())
            prob_val = float(1.0 / (1.0 + math.exp(-max(min(logit_val, 60.0), -60.0))))
            return DetectorOutput(
                logit=logit_val,
                prob=prob_val,
                attr_map=np.empty((0, 0), dtype=np.float32),
                extra={"raw_output_dim": int(raw_out.shape[-1])},
            )

        ten_in = ten_in.requires_grad_(True)
        captured: dict[str, torch.Tensor] = {}

        def fwd_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            out.retain_grad()
            captured["act"] = out

        handle = self.model.layer2.register_forward_hook(fwd_hook)
        try:
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                if self.use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        raw_out = self.model(ten_in)
                        logit_t = (raw_out[:, 1] - raw_out[:, 0]) if self.two_class_logits else raw_out.squeeze(-1)
                else:
                    raw_out = self.model(ten_in)
                    logit_t = (raw_out[:, 1] - raw_out[:, 0]) if self.two_class_logits else raw_out.squeeze(-1)

                logit_t.sum().backward()
                act = captured["act"].detach().float()
                grad = captured["act"].grad
                if grad is None:
                    raise RuntimeError(f"Missing gradient on {self.name}.layer2")
                cam = compute_gradcam_2d(act, grad.detach().float())  # [1, h_f, w_f]
                cam_up = F.interpolate(
                    cam.unsqueeze(1),
                    size=(h_even, w_even),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]

            attr_even = cam_up.detach().cpu().numpy().astype(np.float32)
            if (h_even, w_even) != (h, w):
                attr = np.pad(attr_even, ((0, h - h_even), (0, w - w_even)), mode="edge")
            else:
                attr = attr_even

            logit_val = float(logit_t.detach().float().item())
            prob_val = float(1.0 / (1.0 + math.exp(-max(min(logit_val, 60.0), -60.0))))
            return DetectorOutput(
                logit=logit_val,
                prob=prob_val,
                attr_map=attr,
                extra={"raw_output_dim": int(raw_out.shape[-1]), "layer2_shape": tuple(act.shape[2:])},
            )
        finally:
            handle.remove()


class NPRDetector(_TruncatedResNetCAMDetector):
    """NPR-DeepfakeDetection (`--no_resize --no_crop`, stride-8 `layer2` Grad-CAM)."""

    name = "npr"

    def __init__(self, device: str | torch.device = "cuda", use_fp16: bool = False) -> None:
        with isolated_repo_imports(THIRD_PARTY / "NPR-DeepfakeDetection"):
            from networks.resnet import resnet50

            model = resnet50(num_classes=1)
        state = torch.load(CHECKPOINTS / "npr_model_epoch_last_3090.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"] if isinstance(state, dict) and "model" in state else state, strict=True)
        super().__init__(
            model=model,
            normalize_imagenet=True,
            two_class_logits=False,
            device=device,
            use_fp16=use_fp16,
        )


class SAFEDetector(_TruncatedResNetCAMDetector):
    """SAFE (`--transform_mode 'source'`, bior1.3 DWT HH branch + `layer2` Grad-CAM)."""

    name = "safe"

    def __init__(self, device: str | torch.device = "cuda", use_fp16: bool = False) -> None:
        with isolated_repo_imports(THIRD_PARTY / "safe"):
            from models.resnet import resnet50

            model = resnet50(num_classes=2)
        state = torch.load(CHECKPOINTS / "safe_checkpoint-best.pth", map_location="cpu", weights_only=False)
        sd = state["model"] if isinstance(state, dict) and "model" in state else state
        assert tuple(sd["fc1.weight"].shape) == (2, 512), f"Unexpected SAFE fc1 shape: {sd['fc1.weight'].shape}"
        model.load_state_dict(sd, strict=True)
        super().__init__(
            model=model,
            normalize_imagenet=False,  # SAFE data/datasets.py:154 uses ToTensor() only without ImageNet norm
            two_class_logits=True,     # fc1[:, 1] = 1_fake vs fc1[:, 0] = 0_real (engine_finetune.py:184)
            device=device,
            use_fp16=use_fp16,
        )
