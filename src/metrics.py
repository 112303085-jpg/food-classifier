"""
評估指標（只用 numpy / scikit-learn，不需要 GPU，可以單獨測試）

輸入都是模型對整個測試集的輸出：
  logits: (N, K) 每張圖對 K 類的分數
  labels: (N,)   正確答案
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def topk_accuracy(logits: np.ndarray, labels: np.ndarray, k: int = 1) -> float:
    """正確答案出現在前 k 名的比例"""
    topk = np.argsort(-logits, axis=1)[:, :k]
    return float(np.mean(np.any(topk == labels[:, None], axis=1)))


def per_class_f1(logits: np.ndarray, labels: np.ndarray, class_names: list[str]) -> list[tuple[str, float]]:
    """每個類別的 F1，由低到高排序（最差的在前面）"""
    preds = logits.argmax(1)
    f1 = f1_score(labels, preds, labels=list(range(len(class_names))), average=None, zero_division=0)
    return sorted(zip(class_names, f1.tolist()), key=lambda t: t[1])


def confusion(logits: np.ndarray, labels: np.ndarray, num_classes: int, normalize: bool = True) -> np.ndarray:
    """confusion matrix；normalize=True 時每一列（真實類別）加總為 1"""
    cm = confusion_matrix(labels, logits.argmax(1), labels=list(range(num_classes))).astype(float)
    if normalize:
        cm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    return cm


def most_confused_pairs(cm: np.ndarray, class_names: list[str], top: int = 10) -> list[tuple[str, str, float]]:
    """最常被搞混的 (真實類別, 被猜成, 比例)，不含對角線"""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    flat = np.argsort(-off, axis=None)[:top]
    rows, cols = np.unravel_index(flat, off.shape)
    return [(class_names[r], class_names[c], float(off[r, c])) for r, c in zip(rows, cols) if off[r, c] > 0]


def error_examples(logits: np.ndarray, labels: np.ndarray, top: int = 12) -> list[int]:
    """模型「很有信心卻猜錯」的樣本索引，適合放進報告當錯誤案例"""
    z = logits - logits.max(1, keepdims=True)
    probs = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    preds = probs.argmax(1)
    wrong = np.where(preds != labels)[0]
    conf = probs[wrong, preds[wrong]]
    return wrong[np.argsort(-conf)][:top].tolist()


def summary(logits: np.ndarray, labels: np.ndarray, class_names: list[str]) -> dict:
    f1s = per_class_f1(logits, labels, class_names)
    return {
        "top1": topk_accuracy(logits, labels, 1),
        "top5": topk_accuracy(logits, labels, min(5, logits.shape[1])),
        "macro_f1": float(np.mean([f for _, f in f1s])),
        "worst_classes": f1s[:5],
        "best_classes": f1s[-5:][::-1],
    }
