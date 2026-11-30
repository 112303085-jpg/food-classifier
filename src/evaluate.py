"""
評估：在測試集上跑模型、計算指標、量推論速度、產生分析圖。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import metrics, viz


@torch.no_grad()
def predict(model: nn.Module, loader, device=None) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (logits (N, K), labels (N,))"""
    device = device or next(model.parameters()).device
    model.eval()
    all_logits, all_labels = [], []
    use_amp = device.type == "cuda"
    for x, y in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x.to(device, non_blocking=True))
        all_logits.append(out.float().cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


@torch.no_grad()
def inference_speed(model: nn.Module, img_size: int = 224, device: str = "cpu",
                    runs: int = 30, warmup: int = 5) -> float:
    """單張照片的平均推論時間（毫秒）。預設量 CPU，對應部署在 CPU 上的情況。"""
    model = model.to(device).eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000


def full_report(model: nn.Module, test_loader, class_names: list[str], out_dir: str,
                name: str = "model") -> dict:
    """跑完測試集，存 logits 和分析圖，回傳摘要"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logits, labels = predict(model, test_loader)
    np.savez_compressed(out / f"{name}_test_logits.npz", logits=logits, labels=labels)

    s = metrics.summary(logits, labels, class_names)
    cm = metrics.confusion(logits, labels, len(class_names))
    pairs = metrics.most_confused_pairs(cm, class_names, top=10)
    viz.plot_confusion(cm, class_names, str(out / f"{name}_confusion.png"))
    if pairs:
        viz.plot_confused_pairs(pairs, str(out / f"{name}_confused_pairs.png"))
    s["confused_pairs"] = pairs
    return s
