"""
Baseline：CLIP 影像特徵 + 線性分類器（邏輯迴歸）

1. 用預訓練 CLIP 把每張圖轉成 512 維向量（只做一次，存成 .npz）
2. 在向量上訓練邏輯迴歸 → 很快，幾分鐘內完成
3. 順便做 zero-shot：完全不訓練，只用文字「a photo of X, a type of food」比對
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

CLIP_NAME = "openai/clip-vit-base-patch32"


def _as_tensor(out) -> torch.Tensor:
    """不同版本的 transformers，get_*_features 可能回傳 tensor 或輸出物件"""
    if torch.is_tensor(out):
        return out
    for key in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(out, key, None)
        if v is not None:
            return v
    return out[0]


class _PILDataset(torch.utils.data.Dataset):
    """沿用 Food101Subset 的索引，但回傳原始 PIL 圖，交給 CLIPProcessor 處理"""

    def __init__(self, subset):
        self.s = subset

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        from PIL import Image

        path = self.s.base._image_files[self.s.indices[i]]
        return Image.open(path).convert("RGB"), self.s.targets[i]


def _collate(batch):
    imgs, ys = zip(*batch)
    return list(imgs), torch.tensor(ys)


def load_clip(device=None):
    from transformers import CLIPModel, CLIPProcessor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
    proc = CLIPProcessor.from_pretrained(CLIP_NAME)
    return model, proc, device


@torch.no_grad()
def extract_features(subset, model, proc, device, cache: str | Path, batch_size: int = 128,
                     num_workers: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (features (N, 512) 已 L2 正規化, labels)；有快取就直接讀"""
    cache = Path(cache)
    if cache.exists():
        d = np.load(cache)
        return d["x"], d["y"]
    dl = DataLoader(_PILDataset(subset), batch_size=batch_size, num_workers=num_workers,
                    collate_fn=_collate)
    xs, ys = [], []
    for i, (imgs, y) in enumerate(dl):
        inputs = proc(images=imgs, return_tensors="pt").to(device)
        with torch.autocast(device_type=device if isinstance(device, str) else device.type,
                            dtype=torch.float16, enabled=str(device).startswith("cuda")):
            f = _as_tensor(model.get_image_features(**inputs))
        f = torch.nn.functional.normalize(f.float(), dim=-1)
        xs.append(f.cpu().numpy())
        ys.append(y.numpy())
        if i % 50 == 0:
            print(f"  特徵抽取 {i}/{len(dl)}")
    x, y = np.concatenate(xs), np.concatenate(ys)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=x, y=y)
    return x, y


@torch.no_grad()
def zero_shot_logits(x_test: np.ndarray, class_names: list[str], model, proc, device) -> np.ndarray:
    prompts = [f"a photo of {c.replace('_', ' ')}, a type of food." for c in class_names]
    inputs = proc(text=prompts, return_tensors="pt", padding=True).to(device)
    t = _as_tensor(model.get_text_features(**inputs))
    t = torch.nn.functional.normalize(t.float(), dim=-1).cpu().numpy()
    return 100.0 * x_test @ t.T


def train_linear_probe(x_train, y_train, C: float = 10.0, max_iter: int = 1000):
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=C, max_iter=max_iter)
    clf.fit(x_train, y_train)
    return clf
