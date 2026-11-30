"""
資料：下載 Food-101、切出驗證集、資料增強、建立 DataLoader。

Food-101：101 類，官方切分 train 75,750 張 / test 25,250 張。
我們再從 train 切出 10% 當驗證集（挑模型、early stopping 用），
test 只在最後評估時使用。
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pretty_name(cls: str) -> str:
    """'chicken_curry' → 'Chicken Curry'"""
    return cls.replace("_", " ").title()


# ---------------------------------------------------------------- transforms
def train_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(int(img_size * 256 / 224)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------- dataset
class Food101Subset(Dataset):
    """
    包一層 torchvision 的 Food101：
    - 可以只取部分類別（先用 10–20 類跑通流程）
    - 可以只取部分索引（切 train / val）
    - 標籤重新編號成 0..K-1
    """

    def __init__(self, base: datasets.Food101, indices: list[int], class_ids: list[int], transform=None):
        self.base = base
        self.indices = indices
        self.transform = transform
        self.remap = {old: new for new, old in enumerate(class_ids)}
        self.classes = [base.classes[i] for i in class_ids]
        # 先把標籤取出來，之後分析不用再讀圖
        self.targets = [self.remap[base._labels[i]] for i in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img_path = self.base._image_files[self.indices[i]]
        from PIL import Image

        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[i]


@dataclass
class DataConfig:
    root: str = "/content/data"      # 放 Colab 本機硬碟，不要放 Drive（讀小圖很慢）
    num_classes: Optional[int] = None  # None = 全部 101 類；先跑通可設 10 或 20
    max_per_class: Optional[int] = None  # 每類最多取幾張訓練圖（快速實驗用）
    val_ratio: float = 0.1
    img_size: int = 224
    batch_size: int = 64
    num_workers: int = 2
    seed: int = 42


def _pick_classes(base: datasets.Food101, num_classes: Optional[int], seed: int) -> list[int]:
    all_ids = list(range(len(base.classes)))
    if num_classes is None or num_classes >= len(all_ids):
        return all_ids
    rng = random.Random(seed)
    return sorted(rng.sample(all_ids, num_classes))


def build_datasets(cfg: DataConfig):
    """回傳 (train_ds, val_ds, test_ds, class_names)"""
    train_base = datasets.Food101(cfg.root, split="train", download=True)
    test_base = datasets.Food101(cfg.root, split="test", download=True)
    class_ids = _pick_classes(train_base, cfg.num_classes, cfg.seed)
    keep = set(class_ids)

    # 依類別分組後切 train / val（每類比例相同）
    rng = random.Random(cfg.seed)
    by_class: dict[int, list[int]] = {c: [] for c in class_ids}
    for idx, lab in enumerate(train_base._labels):
        if lab in keep:
            by_class[lab].append(idx)
    train_idx, val_idx = [], []
    for c in class_ids:
        idxs = by_class[c]
        rng.shuffle(idxs)
        if cfg.max_per_class:
            idxs = idxs[: cfg.max_per_class]
        n_val = max(1, int(len(idxs) * cfg.val_ratio))
        val_idx += idxs[:n_val]
        train_idx += idxs[n_val:]

    test_idx = [i for i, lab in enumerate(test_base._labels) if lab in keep]

    train_ds = Food101Subset(train_base, train_idx, class_ids, train_transform(cfg.img_size))
    val_ds = Food101Subset(train_base, val_idx, class_ids, eval_transform(cfg.img_size))
    test_ds = Food101Subset(test_base, test_idx, class_ids, eval_transform(cfg.img_size))
    return train_ds, val_ds, test_ds, train_ds.classes


def build_loaders(cfg: DataConfig):
    train_ds, val_ds, test_ds, classes = build_datasets(cfg)
    common = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers,
                  pin_memory=torch.cuda.is_available(),
                  persistent_workers=cfg.num_workers > 0)
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True, **common)
    val_dl = DataLoader(val_ds, shuffle=False, **common)
    test_dl = DataLoader(test_ds, shuffle=False, **common)
    return train_dl, val_dl, test_dl, classes
