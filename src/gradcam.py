"""
Grad-CAM：找出模型判斷時「看」的是照片的哪個部分。

做法：對目標類別的分數做反向傳播，取最後一個卷積層的特徵圖與梯度，
梯度在空間上平均當作每個通道的權重，加權加總後取 ReLU。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.acts = None
        self.grads = None
        self._h = target_layer.register_forward_hook(self._save)

    def _save(self, module, inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g))

    def remove(self) -> None:
        self._h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        """
        x：單張圖 (1, 3, H, W)，已做過 eval transform
        回傳 (cam 2D 陣列 0–1, 使用的類別索引)
        """
        self.model.eval()
        x = x.clone().requires_grad_(True)   # 確保即使參數被凍結也算得到梯度
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(1).item())
            self.model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()

        weights = self.grads.mean(dim=(2, 3), keepdim=True)          # (1, C, 1, 1)
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))     # (1, 1, h, w)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam, class_idx
