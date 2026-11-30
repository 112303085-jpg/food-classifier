# 🍜 美食辨識（Food-101）

上傳或拍一張食物照片，模型會從 101 種料理中猜出最可能的前 5 名，並用 **Grad-CAM 熱力圖**標出它判斷時主要看的位置。

專案重點是**比較不同模型與訓練方式**：CLIP baseline、EfficientNet-B0、ResNet50（時間夠再加 ViT），以及「只訓練分類頭」與「解凍微調」的差異。

<!-- 完成後放：Demo GIF、Hugging Face Spaces 連結 -->

## 成果

<!-- 跑完 04 notebook 後，把 results/comparison.csv 填進來 -->

| 模型 | Top-1 | Top-5 | Macro F1 | 訓練時間 | CPU 推論 |
|---|---|---|---|---|---|
| CLIP zero-shot | | | | — | |
| CLIP linear probe | | | | | |
| EfficientNet-B0 | | | | | |
| ResNet50 | | | | | |

## 專案結構

```
food-classifier/
├── notebooks/                       # 在 Colab 依序執行
│   ├── 01_data_exploration.ipynb    # 步驟 1：資料探索
│   ├── 02_clip_baseline.ipynb       # 步驟 2：CLIP zero-shot / linear probe
│   ├── 03_train.ipynb               # 步驟 3–4：訓練 EfficientNet-B0、ResNet50
│   ├── 04_compare_and_analyze.ipynb # 步驟 4–5：比較表、confusion matrix、Grad-CAM
│   ├── 05_gradio_demo.ipynb         # 步驟 6：Gradio 介面
│   └── build_notebooks.py           # 產生上面的 notebook（改內容時用）
├── src/
│   ├── data.py           # 下載資料、切驗證集、資料增強、DataLoader
│   ├── models.py         # 建模型、換分類頭、分階段凍結
│   ├── train.py          # 兩階段訓練、AMP、checkpoint、斷線續跑
│   ├── evaluate.py       # 測試集評估、推論速度
│   ├── metrics.py        # Top-k、F1、confusion matrix、易混淆類別
│   ├── gradcam.py        # Grad-CAM
│   ├── clip_baseline.py  # CLIP 特徵抽取、zero-shot、linear probe
│   ├── viz.py            # 熱力圖疊圖、各種圖表
│   └── results.py        # 實驗結果存成 CSV
├── tests/
├── examples/             # 放幾張範例照片，Gradio 介面會顯示
├── weights/              # 放 best.pt（不推上 GitHub）
├── app.py                # Gradio 介面
└── requirements.txt
```

## 使用方式

### 1. 準備
1. 把這個資料夾推到你的 GitHub（repo 名稱 `food-classifier`）。
2. notebook 已設定好 GitHub 帳號 `112303085-jpg`；若 repo 改名或換帳號，修改 `notebooks/build_notebooks.py` 開頭的設定後重新執行它。
3. 在 Colab 開啟 notebook（點每本最上方的「Open in Colab」徽章），執行階段選 **T4 GPU**。

### 2. 依序執行 notebook
| Notebook | 做什麼 | 產出（存在 Google Drive 的 `food-classifier/`） |
|---|---|---|
| 01 | 看資料分布與範例圖 | `figures/samples.png` |
| 02 | CLIP baseline | `features/`、`results/results.csv` |
| 03 | 先用 10 類跑通，再訓練完整模型；把 `MODEL_NAME` 改成 `resnet50` 再跑一次 | `runs/<模型>/best.pt`、`history.csv`、學習曲線 |
| 04 | 測試集評估、比較表、confusion matrix、Grad-CAM | `results/comparison.csv`、`figures/` |
| 05 | 開啟 Gradio 介面（產生公開分享連結） | — |

**斷線怎麼辦？** 03 每個 epoch 都會把 checkpoint 存到 Drive，重新執行全部儲存格就會從上次的地方接著訓練。

### 3. 測試
```bash
python tests/test_metrics_viz.py      # 評估指標、繪圖（不需要 PyTorch）
python -m pytest -q tests/            # 在 Colab 執行，會一併測試模型與 Grad-CAM
```

### 4. 本機執行介面
```bash
pip install -r requirements.txt
python app.py                          # 需要 weights/best.pt
```

## 部署到 Hugging Face Spaces
1. 在 [huggingface.co/new-space](https://huggingface.co/new-space) 建立 Space，SDK 選 **Gradio**。
2. 上傳 `app.py`、`src/`、`requirements.txt`、`examples/`，以及 `weights/best.pt`。
3. 模型檔以 fp16 儲存：EfficientNet-B0 約 10 MB、ResNet50 約 50 MB，CPU 也能跑。

> 模型權重不放進 GitHub（見 `.gitignore`），只放在 Google Drive 和 Hugging Face Spaces。

## 方法說明

- **資料**：Food-101，官方切分 train 75,750 / test 25,250 張；再從 train 每類切 10% 當驗證集，test 只在最後評估使用。
- **資料增強**：RandomResizedCrop、水平翻轉、ColorJitter。
- **兩階段遷移學習**：先凍結主幹只訓練分類頭（lr 1e-3），再解凍後面幾層微調（lr 1e-4，cosine 排程），驗證準確率連續 3 個 epoch 沒進步就停止。
- **訓練技巧**：混合精度（AMP）、label smoothing 0.1、AdamW。
- **可解釋性**：Grad-CAM，取最後一個卷積層（EfficientNet 的 `features[-1]`、ResNet 的 `layer4[-1]`）。

## 已知限制
- 只認得 Food-101 的 101 類，其他食物（例如大部分台灣小吃）會被歸到最相似的類別。
- 一張照片裡有多種食物時，只會輸出一個主要類別。
- Food-101 的訓練集本身含有少量標錯的圖片。
