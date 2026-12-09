"""TruFor (Noiseprint++ + CMX mit_b2 dual decoders + confpool) wrapper at native resolution."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .base import (
    CHECKPOINTS,
    THIRD_PARTY,
    BaseDetector,
    DetectorOutput,
    isolated_repo_imports,
    to_rgb_pil,
)


class TruForDetector(BaseDetector):
    """TruFor native-resolution evaluator using HF-verified `trufor.pth.tar`."""

    name = "trufor"

    def __init__(self, device: str | torch.device = "cuda", use_fp16: bool = False) -> None:
        super().__init__(device=device, use_fp16=use_fp16)
        self.trufor_dir = THIRD_PARTY / "TruFor" / "TruFor_train_test"
        with isolated_repo_imports(self.trufor_dir):
            from lib.config import config as default_cfg
            from lib.utils import get_model
            import lib.models.cmx.layer_utils  # noqa: F401 - preload lazy forward import

            cfg = default_cfg.clone()
            cfg.defrost()
            cfg.merge_from_file(str(self.trufor_dir / "lib" / "config" / "trufor_ph3.yaml"))
            cfg.freeze()
            self.model = get_model(cfg)
            self._lib_modules = {
                k: v for k, v in list(__import__("sys").modules.items()) if k == "lib" or k.startswith("lib.")
            }

        ckpt = torch.load(CHECKPOINTS / "trufor.pth.tar", map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["state_dict"], strict=True)
        self.model = self.model.to(self.device).eval()

    def predict_and_attribute(self, image: Any, need_attr: bool = True) -> DetectorOutput:
        import sys

        pil_img = to_rgb_pil(image)
        arr = np.asarray(pil_img, dtype=np.float32)  # [H, W, 3]
        # Exact match to dataset/dataset_test.py:39 (divide by 256.0)
        ten = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0) / 256.0
        ten = ten.to(self.device)

        sys.modules.update(self._lib_modules)
        try:
            with torch.inference_mode():
                if self.use_fp16:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        pred, conf, det, _ = self.model(ten, save_np=False)
                else:
                    pred, conf, det, _ = self.model(ten, save_np=False)

                det_logit = float(det.float().item())
                det_prob = float(torch.sigmoid(det.float()).item())
                if need_attr:
                    pred_f = pred.float().squeeze(0)
                    loc_prob = F.softmax(pred_f, dim=0)[1].cpu().numpy().astype(np.float32)
                    conf_prob = torch.sigmoid(conf.float().squeeze(0)[0]).cpu().numpy().astype(np.float32)
                else:
                    loc_prob = np.empty((0, 0), dtype=np.float32)
                    conf_prob = None
        finally:
            for k in list(self._lib_modules.keys()):
                sys.modules.pop(k, None)

        return DetectorOutput(
            logit=det_logit,
            prob=det_prob,
            attr_map=loc_prob,
            extra={"conf_map": conf_prob} if need_attr else {},
        )
