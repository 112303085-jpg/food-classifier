"""
繪圖與熱力圖疊圖（只用 numpy / matplotlib / PIL）
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


def overlay_heatmap(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """
    把 Grad-CAM 熱力圖疊到原圖上。
    cam：任意大小的 2D 陣列，數值會先正規化到 0–1，再放大成原圖尺寸。
    """
    img = img.convert("RGB")
    cam = np.asarray(cam, dtype=np.float32)
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam_img = Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR)
    colored = plt.get_cmap("jet")(np.asarray(cam_img) / 255.0)[..., :3]
    base = np.asarray(img, dtype=np.float32) / 255.0
    mixed = (1 - alpha) * base + alpha * colored
    return Image.fromarray(np.uint8(np.clip(mixed, 0, 1) * 255))


def plot_confusion(cm: np.ndarray, class_names: list[str], path: str, max_labels: int = 30) -> None:
    """畫 confusion matrix；類別太多時不標文字，只看整體分布"""
    n = len(class_names)
    size = 6 if n <= 20 else 12
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    if n <= max_labels:
        ax.set_xticks(range(n), class_names, rotation=90, fontsize=7)
        ax.set_yticks(range(n), class_names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalized)")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confused_pairs(pairs: list[tuple[str, str, float]], path: str) -> None:
    """最常搞混的類別組合，橫條圖"""
    labels = [f"{a} → {b}" for a, b, _ in pairs][::-1]
    vals = [v * 100 for _, _, v in pairs][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(pairs) + 1))
    ax.barh(labels, vals, color="#4C72B0")
    ax.set_xlabel("% of true-class images predicted as the other class")
    ax.set_title("Most confused class pairs")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(rows: list[dict], path: str, title: str = "") -> None:
    """history.csv 的學習曲線：訓練 / 驗證準確率"""
    steps = [int(r["step"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, [float(r["train_acc"]) for r in rows], marker="o", label="train")
    ax.plot(steps, [float(r["val_acc"]) for r in rows], marker="o", label="val")
    stage_change = [s for s, r0, r1 in zip(steps[1:], rows, rows[1:]) if r0["stage"] != r1["stage"]]
    for s in stage_change:
        ax.axvline(s - 0.5, color="gray", ls="--", lw=1)
        ax.text(s - 0.4, ax.get_ylim()[0] + 0.02, "fine-tune →", fontsize=8, color="gray")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_title(title or "Learning curve")
    ax.legend()
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def center_crop_for_display(img: Image.Image, img_size: int = 224) -> Image.Image:
    """和 eval transform 相同的縮放＋中央裁切（不做正規化），讓熱力圖和照片對得上"""
    img = img.convert("RGB")
    short = int(img_size * 256 / 224)
    w, h = img.size
    scale = short / min(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
    w, h = img.size
    left, top_ = (w - img_size) // 2, (h - img_size) // 2
    return img.crop((left, top_, left + img_size, top_ + img_size))
