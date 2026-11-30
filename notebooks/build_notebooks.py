"""
產生 notebooks/*.ipynb（改 notebook 內容時，改這個檔再執行一次）。
python notebooks/build_notebooks.py
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
GITHUB_USER = "112303085-jpg"   # 你的 GitHub 帳號
REPO_NAME = "food-classifier"


def badge(nb_name):
    return (f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
            f"(https://colab.research.google.com/github/{GITHUB_USER}/{REPO_NAME}/blob/main/notebooks/{nb_name})")


SETUP = f"""# 掛載 Google Drive（存模型與結果）、下載程式碼
from google.colab import drive
drive.mount('/content/drive')

import os, sys
DRIVE = '/content/drive/MyDrive/food-classifier'
os.makedirs(DRIVE, exist_ok=True)

REPO = 'https://github.com/{GITHUB_USER}/{REPO_NAME}.git'
if not os.path.exists('/content/{REPO_NAME}'):
    !git clone -q {{REPO}} /content/{REPO_NAME}
%cd /content/{REPO_NAME}
!git pull -q
sys.path.insert(0, '/content/{REPO_NAME}')"""

DOWNLOAD = """# 下載 Food-101 到 Colab 本機（約 5 GB，第一次要幾分鐘；每次重開執行階段都要重新下載）
from torchvision import datasets
datasets.Food101('/content/data', split='train', download=True)
datasets.Food101('/content/data', split='test', download=True)
print('下載完成')"""


def nb(name, cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n")}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    data = {"cells": out, "nbformat": 4, "nbformat_minor": 0,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                         "language_info": {"name": "python"}}}
    (HERE / name).write_text(json.dumps(data, ensure_ascii=False, indent=1))


md = lambda s: ("markdown", s)   # noqa: E731
code = lambda s: ("code", s)     # noqa: E731

# ------------------------------------------------------------------ 01
nb("01_data_exploration.ipynb", [
    md(f"""# 步驟 1：資料探索
{badge('01_data_exploration.ipynb')}

看看 Food-101 長什麼樣子：類別數量、每類幾張、照片大小、範例圖片。
開始前：執行階段 → 變更執行階段類型 → **T4 GPU**（這本其實不用 GPU，但之後的都要）。"""),
    code(SETUP),
    code(DOWNLOAD),
    code("""import collections
from torchvision import datasets
train = datasets.Food101('/content/data', split='train')
test = datasets.Food101('/content/data', split='test')
print(f'類別數：{len(train.classes)}')
print(f'訓練圖片：{len(train):,}　測試圖片：{len(test):,}')
cnt = collections.Counter(train._labels)
print(f'每類訓練圖片數：最少 {min(cnt.values())}、最多 {max(cnt.values())}')
print('前 10 個類別：', train.classes[:10])"""),
    md("## 範例圖片"),
    code("""import random, matplotlib.pyplot as plt
from PIL import Image
from src.data import pretty_name

random.seed(0)
idx = random.sample(range(len(train)), 16)
fig, axes = plt.subplots(4, 4, figsize=(12, 12))
for ax, i in zip(axes.flat, idx):
    ax.imshow(Image.open(train._image_files[i]))
    ax.set_title(pretty_name(train.classes[train._labels[i]]), fontsize=10)
    ax.axis('off')
plt.tight_layout()
os.makedirs(f'{DRIVE}/figures', exist_ok=True)
plt.savefig(f'{DRIVE}/figures/samples.png', dpi=120)
plt.show()"""),
    md("## 照片尺寸分布（抽 500 張）"),
    code("""sizes = [Image.open(train._image_files[i]).size for i in random.sample(range(len(train)), 500)]
ws, hs = zip(*sizes)
plt.figure(figsize=(5, 5))
plt.scatter(ws, hs, s=6, alpha=0.5)
plt.xlabel('width (px)'); plt.ylabel('height (px)'); plt.title('Image sizes (500 samples)')
plt.show()
print(f'最長邊最大值：{max(max(ws), max(hs))} px')"""),
    md("""## 觀察紀錄（寫進報告）
- 各類別數量是否平衡？
- 照片品質：有沒有標錯、模糊、一張裡有多種食物？
- 哪些類別看起來很像（之後對照 confusion matrix）？"""),
])

# ------------------------------------------------------------------ 02
nb("02_clip_baseline.ipynb", [
    md(f"""# 步驟 2：CLIP baseline
{badge('02_clip_baseline.ipynb')}

先用最簡單、最快的方法建立比較基準：
1. **Zero-shot**：完全不訓練，只拿「a photo of X, a type of food」這句話跟照片比對
2. **Linear probe**：CLIP 抽出特徵後，只訓練一個邏輯迴歸

特徵抽取約 10 萬張圖，要花一段時間；結果會存到 Drive，斷線後重跑會直接讀快取。"""),
    code(SETUP),
    code(DOWNLOAD),
    code("""from src.data import DataConfig, build_datasets
from src import clip_baseline as cb, metrics
from src.results import save_result

train_ds, val_ds, test_ds, classes = build_datasets(DataConfig())
model, proc, device = cb.load_clip()
FEAT = f'{DRIVE}/features'
x_tr, y_tr = cb.extract_features(train_ds, model, proc, device, f'{FEAT}/clip_train.npz')
x_va, y_va = cb.extract_features(val_ds, model, proc, device, f'{FEAT}/clip_val.npz')
x_te, y_te = cb.extract_features(test_ds, model, proc, device, f'{FEAT}/clip_test.npz')
print(x_tr.shape, x_va.shape, x_te.shape)"""),
    md("## Zero-shot"),
    code("""zs = cb.zero_shot_logits(x_te, classes, model, proc, device)
s = metrics.summary(zs, y_te, classes)
print(f"Zero-shot  Top-1 {s['top1']:.4f}  Top-5 {s['top5']:.4f}")
save_result(f'{DRIVE}/results/results.csv', {'model': 'clip_zero_shot', 'top1': round(s['top1'], 4),
            'top5': round(s['top5'], 4), 'macro_f1': round(s['macro_f1'], 4), 'train_minutes': 0})"""),
    md("## Linear probe（先用 2 萬張訓練特徵快速挑 C，再用全部資料訓練）"),
    code("""import time, numpy as np
sub = np.random.default_rng(0).choice(len(x_tr), min(20000, len(x_tr)), replace=False)
best_c, best_acc = None, 0
for C in [1, 3, 10, 30]:
    clf = cb.train_linear_probe(x_tr[sub], y_tr[sub], C=C, max_iter=300)
    acc = clf.score(x_va, y_va)
    print(f'C={C:<3} 驗證準確率 {acc:.4f}')
    if acc > best_acc:
        best_c, best_acc = C, acc
print('最佳 C =', best_c)"""),
    code("""t0 = time.time()
clf = cb.train_linear_probe(x_tr, y_tr, C=best_c)
minutes = (time.time() - t0) / 60
lp = clf.decision_function(x_te)
s = metrics.summary(lp, y_te, classes)
print(f"Linear probe  Top-1 {s['top1']:.4f}  Top-5 {s['top5']:.4f}  Macro F1 {s['macro_f1']:.4f}")
print('最差的 5 類：', [(c, round(f, 3)) for c, f in s['worst_classes']])
save_result(f'{DRIVE}/results/results.csv', {'model': 'clip_linear_probe', 'top1': round(s['top1'], 4),
            'top5': round(s['top5'], 4), 'macro_f1': round(s['macro_f1'], 4),
            'train_minutes': round(minutes, 1)})
import numpy as np
np.savez_compressed(f'{DRIVE}/results/clip_linear_probe_test_logits.npz', logits=lp, labels=y_te)"""),
])

# ------------------------------------------------------------------ 03
nb("03_train.ipynb", [
    md(f"""# 步驟 3–4：訓練 EfficientNet-B0 / ResNet50（/ ViT）
{badge('03_train.ipynb')}

兩階段遷移學習：**先只訓練分類頭 → 再解凍後面幾層微調**，使用混合精度（AMP）加速。

- 每個 epoch 都會存 checkpoint 到 Drive。**斷線了就重新執行全部儲存格**，會自動從上次的地方接著訓練。
- 換模型：把下面的 `MODEL_NAME` 改成 `resnet50`（或 `vit_b_16`）再跑一次，結果會存在不同資料夾。"""),
    code(SETUP),
    code(DOWNLOAD),
    code("""MODEL_NAME = 'efficientnet_b0'   # 'efficientnet_b0' | 'resnet50' | 'vit_b_16'
BATCH_SIZE = 64                   # 記憶體不足（CUDA out of memory）就改成 32"""),
    md("""## 先跑通流程（10 類、每類 100 張，幾分鐘）
確認沒有錯誤再跑完整訓練。跑通後這格可以略過。"""),
    code("""from src.data import DataConfig
from src.train import TrainConfig, train

smoke = TrainConfig(model_name=MODEL_NAME, out_dir=f'{DRIVE}/runs/smoke_{MODEL_NAME}',
                    head_epochs=1, finetune_epochs=1,
                    data=DataConfig(num_classes=10, max_per_class=100, batch_size=32))
train(smoke)"""),
    md("## 完整訓練（101 類）"),
    code("""cfg = TrainConfig(model_name=MODEL_NAME, out_dir=f'{DRIVE}/runs/{MODEL_NAME}',
                  head_epochs=2, finetune_epochs=6,
                  data=DataConfig(batch_size=BATCH_SIZE))
result = train(cfg)"""),
    md("## 學習曲線"),
    code("""import csv
from IPython.display import Image as Show
from src.viz import plot_history
rows = list(csv.DictReader(open(f'{cfg.out_dir}/history.csv')))
plot_history(rows, f'{cfg.out_dir}/learning_curve.png', title=MODEL_NAME)
total_min = sum(float(r['seconds']) for r in rows) / 60
print(f'總訓練時間：{total_min:.1f} 分鐘')
Show(f'{cfg.out_dir}/learning_curve.png')"""),
])

# ------------------------------------------------------------------ 04
nb("04_compare_and_analyze.ipynb", [
    md(f"""# 步驟 4–5：模型比較與結果分析
{badge('04_compare_and_analyze.ipynb')}

在**測試集**上評估每個訓練好的模型，做成比較表，並分析：
- confusion matrix 與最容易搞混的類別
- Grad-CAM 熱力圖
- 模型「很有信心卻猜錯」的案例"""),
    code(SETUP),
    code(DOWNLOAD),
    code("""import csv, os, torch
from src.data import DataConfig, build_loaders
from src.train import load_deploy_checkpoint
from src.evaluate import full_report, inference_speed
from src.results import save_result, load_results

MODELS = ['efficientnet_b0', 'resnet50', 'vit_b_16']   # 沒訓練的會自動略過
_, _, test_dl, classes = build_loaders(DataConfig(batch_size=128))
FIG = f'{DRIVE}/figures'
reports = {}
for name in MODELS:
    path = f'{DRIVE}/runs/{name}/best.pt'
    if not os.path.exists(path):
        print(f'略過 {name}（找不到 {path}）')
        continue
    model, meta = load_deploy_checkpoint(path, 'cuda' if torch.cuda.is_available() else 'cpu')
    rep = full_report(model, test_dl, classes, FIG, name=name)
    ms = inference_speed(model, device='cpu')
    rows = list(csv.DictReader(open(f'{DRIVE}/runs/{name}/history.csv')))
    minutes = sum(float(r['seconds']) for r in rows) / 60
    params = sum(p.numel() for p in model.parameters()) / 1e6
    save_result(f'{DRIVE}/results/results.csv', {
        'model': name, 'top1': round(rep['top1'], 4), 'top5': round(rep['top5'], 4),
        'macro_f1': round(rep['macro_f1'], 4), 'train_minutes': round(minutes, 1),
        'cpu_ms_per_image': round(ms, 1), 'params_M': round(params, 1)})
    reports[name] = (model, meta, rep)
    print(f"{name}: Top-1 {rep['top1']:.4f}  Top-5 {rep['top5']:.4f}  CPU {ms:.0f} ms/張")"""),
    md("## 模型比較表"),
    code("""import pandas as pd
df = pd.DataFrame(load_results(f'{DRIVE}/results/results.csv'))
df = df.sort_values('top1', ascending=False)
df.to_csv(f'{DRIVE}/results/comparison.csv', index=False)
df"""),
    md("## 最容易搞混的類別（以 Top-1 最高的模型為例）"),
    code("""from IPython.display import Image as Show, display
best_name = max(reports, key=lambda n: reports[n][2]['top1'])
print('分析模型：', best_name)
for a, b, v in reports[best_name][2]['confused_pairs']:
    print(f'{a:>25} → {b:<25} {v*100:.1f}%')
display(Show(f'{FIG}/{best_name}_confused_pairs.png'))
display(Show(f'{FIG}/{best_name}_confusion.png', width=700))"""),
    md("## Grad-CAM：猜對與猜錯的例子"),
    code("""import numpy as np, matplotlib.pyplot as plt
from PIL import Image
from src.data import pretty_name, eval_transform
from src.gradcam import GradCAM
from src.models import gradcam_layer
from src.metrics import error_examples
from src.viz import overlay_heatmap, center_crop_for_display

model, meta, _ = reports[best_name]
layer = gradcam_layer(model, best_name)
assert layer is not None, 'ViT 不支援這裡的 Grad-CAM，請選 CNN 模型'
cam = GradCAM(model, layer)
tf = eval_transform(meta['img_size'])
d = np.load(f'{FIG}/{best_name}_test_logits.npz')
logits, labels = d['logits'], d['labels']
ds = test_dl.dataset

def show_cases(indices, title, path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, i in zip(axes.flat, indices):
        img = Image.open(ds.base._image_files[ds.indices[i]]).convert('RGB')
        x = tf(img).unsqueeze(0).to(next(model.parameters()).device)
        c, pred = cam(x)
        ax.imshow(overlay_heatmap(center_crop_for_display(img, meta['img_size']), c))
        ok = pred == labels[i]
        ax.set_title(f"True: {pretty_name(classes[labels[i]])}\\nPred: {pretty_name(classes[pred])}",
                     color='green' if ok else 'red', fontsize=10)
        ax.axis('off')
    fig.suptitle(title); plt.tight_layout(); plt.savefig(path, dpi=120); plt.show()

correct = np.where(logits.argmax(1) == labels)[0]
show_cases(np.random.default_rng(0).choice(correct, 8, replace=False), 'Correct predictions', f'{FIG}/gradcam_correct.png')
show_cases(error_examples(logits, labels, top=8), 'Confident mistakes', f'{FIG}/gradcam_errors.png')"""),
    md("""## 分析紀錄（寫進報告）
- 哪個模型最好？準確率差多少？訓練時間和推論速度差多少？值得嗎？
- 最容易搞混的類別有什麼共通點（外觀、顏色、擺盤）？
- 熱力圖：模型看的是食物本身，還是盤子、背景？
- 猜錯的例子裡，有沒有其實是資料標錯，或一張照片有多種食物？"""),
])

# ------------------------------------------------------------------ 05
nb("05_gradio_demo.ipynb", [
    md(f"""# 步驟 6：Gradio 介面
{badge('05_gradio_demo.ipynb')}

用最佳模型開啟網頁介面。執行後會出現 `https://xxxx.gradio.live` 連結，可以用手機開啟並直接拍照測試。
正式部署到 Hugging Face Spaces 的方式見 README。"""),
    code(SETUP),
    code("""!pip install -q gradio
import shutil, os
MODEL_NAME = 'efficientnet_b0'   # 換成比較表中你要展示的模型
os.makedirs('weights', exist_ok=True)
shutil.copy(f'{DRIVE}/runs/{MODEL_NAME}/best.pt', 'weights/best.pt')
print('模型大小：', round(os.path.getsize('weights/best.pt') / 1e6, 1), 'MB')"""),
    code("""os.environ['MODEL_PATH'] = 'weights/best.pt'
import app
app.demo.launch(share=True, debug=True)"""),
])

print("notebooks 產生完成")
