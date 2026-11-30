"""
評估指標與繪圖的測試（不需要 PyTorch / GPU）
執行：python -m pytest tests/  或  python tests/test_metrics_viz.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import metrics, viz  # noqa: E402
from src.results import load_results, save_result  # noqa: E402

CLASSES = ["apple_pie", "pizza", "ramen", "sushi"]


def make_logits():
    # 6 張圖：前 4 張猜對，第 5 張 sushi 被猜成 ramen，第 6 張 pizza 被猜成 apple_pie
    labels = np.array([0, 1, 2, 3, 3, 1])
    logits = np.array([
        [5, 1, 0, 0],
        [0, 5, 1, 0],
        [0, 0, 5, 1],
        [0, 0, 1, 5],
        [0, 0, 6, 2],   # sushi → ramen（第 2 名才是 sushi）
        [3, 1, 0, 0],   # pizza → apple_pie（第 2 名才是 pizza）
    ], dtype=float)
    return logits, labels


def test_topk():
    logits, labels = make_logits()
    assert abs(metrics.topk_accuracy(logits, labels, 1) - 4 / 6) < 1e-9
    assert metrics.topk_accuracy(logits, labels, 2) == 1.0


def test_confusion_and_pairs():
    logits, labels = make_logits()
    cm = metrics.confusion(logits, labels, 4)
    assert np.allclose(cm.sum(1), 1)                 # 每一列加總為 1
    assert cm[3, 2] == 0.5 and cm[1, 0] == 0.5
    pairs = metrics.most_confused_pairs(cm, CLASSES, top=5)
    assert {(a, b) for a, b, _ in pairs} == {("sushi", "ramen"), ("pizza", "apple_pie")}


def test_per_class_f1_sorted():
    logits, labels = make_logits()
    f1 = metrics.per_class_f1(logits, labels, CLASSES)
    vals = [v for _, v in f1]
    assert vals == sorted(vals)
    assert len(f1) == 4


def test_error_examples_most_confident_first():
    logits, labels = make_logits()
    errs = metrics.error_examples(logits, labels)
    assert errs == [4, 5]    # 第 4 張錯得比較有信心（6 vs 2）


def test_summary_keys():
    logits, labels = make_logits()
    s = metrics.summary(logits, labels, CLASSES)
    assert {"top1", "top5", "macro_f1", "worst_classes", "best_classes"} <= set(s)


def test_overlay_and_crop():
    img = Image.new("RGB", (640, 480), (200, 150, 100))
    crop = viz.center_crop_for_display(img, 224)
    assert crop.size == (224, 224)
    cam = np.zeros((7, 7))
    cam[3, 3] = 1.0
    out = viz.overlay_heatmap(crop, cam)
    assert out.size == crop.size
    arr = np.asarray(out).astype(int)
    # 熱點在中央：中央顏色要跟角落不同
    assert np.abs(arr[112, 112] - arr[5, 5]).sum() > 30


def test_plots_and_results(tmp=None):
    logits, labels = make_logits()
    with tempfile.TemporaryDirectory() as d:
        cm = metrics.confusion(logits, labels, 4)
        viz.plot_confusion(cm, CLASSES, f"{d}/cm.png")
        viz.plot_confused_pairs(metrics.most_confused_pairs(cm, CLASSES), f"{d}/pairs.png")
        rows = [{"step": i + 1, "stage": "head" if i < 2 else "finetune",
                 "train_acc": 0.5 + i * 0.05, "val_acc": 0.45 + i * 0.04} for i in range(6)]
        viz.plot_history(rows, f"{d}/hist.png")
        for p in ("cm", "pairs", "hist"):
            assert Path(f"{d}/{p}.png").stat().st_size > 1000

        save_result(f"{d}/r.csv", {"model": "a", "top1": 0.5})
        save_result(f"{d}/r.csv", {"model": "b", "top1": 0.6, "cpu_ms_per_image": 30})
        save_result(f"{d}/r.csv", {"model": "a", "top1": 0.7})   # 覆蓋 a
        r = load_results(f"{d}/r.csv")
        assert [x["model"] for x in r] == ["b", "a"] and r[1]["top1"] == "0.7"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
