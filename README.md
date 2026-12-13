# 🍜 美食辨識工具：自己訓練的 Food-101 模型

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/112303085-jpg/food-classifier/blob/main/food_recognizer.ipynb)

用網路上的 [Food-101 資料庫](https://huggingface.co/datasets/ethz/food101)（101 種料理、101,000 張照片）**自己訓練**一個影像分類模型，再用 **Gradio** 做成網頁：上傳或拍一張食物照片，它會猜出是什麼料理，並列出前 5 名和信心分數（中英對照）。全程在 **Google Colab** 上執行。

## 使用方式

1. 點上面的 **Open in Colab**。
2. 「執行階段 → 變更執行階段類型」選 **T4 GPU**（訓練一定要 GPU）。
3. 「執行階段 → 全部執行」。一開始會跳出「連線至 Google 雲端硬碟」，按下去並允許：訓練完會自動把模型存到雲端硬碟的 `food-recognizer/`（不想存就把第 1 格的 `SAVE_TO_DRIVE` 改成 `False`）。
4. 預設用全部 75,750 張訓練照片、5 個 epoch，T4 上訓練約 80 分鐘，全部跑完約 90 分鐘。想快一點就把第 4 格的 `PER_CLASS` 調小（每類 200 張、3 個 epoch 約 11 分鐘，測試集 Top-1 84.5%）。
5. 最後一格會出現 `https://xxxx.gradio.live` 連結，用手機打開就能直接拍照（72 小時內有效）。第一名信心低於 30% 時，介面會提醒「不太確定」。

## 訓練好之後：直接開啟工具（不用重新訓練）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/112303085-jpg/food-classifier/blob/main/food_app.ipynb)

**任何人**打開 `food_app.ipynb`，按「執行階段 → 全部執行」，就會自動下載已經訓練好的模型（從公開分享的 Google Drive 資料夾），約 2 分鐘後產生自己的 `gradio.live` 連結。不用重新訓練、不用登入 Drive、**不需要 GPU**。

自己重新訓練過模型的話：
1. 訓練時第 1 格的 `SAVE_TO_DRIVE` 保持 `True`，模型會存到雲端硬碟的 `food-recognizer/`（成績會附加到同一個 `results.csv`）。
2. 在 Drive 把 `food-recognizer` 資料夾的一般存取權改成「知道連結的任何人」（檢視者），複製連結。
3. 把連結貼到 `food_app.ipynb` 第 1 格的 `MODEL_FOLDER_URL`。

## Notebook 內容

| 段落 | 做什麼 |
|---|---|
| 1–3 | 安裝套件、從 Hugging Face 載入 Food-101、101 類中文菜名對照表 |
| 4 | 切出訓練集（每類 `PER_CLASS` 張）、驗證集、測試集（訓練時完全不碰） |
| 5 | 模型架構 ViT-Base；起點可選遷移學習或從零開始（`FROM_SCRATCH`） |
| 6 | 資料前處理與資料增強（隨機裁切、翻轉、TrivialAugment） |
| 7 | 用 Hugging Face `Trainer` 訓練（混合精度、warmup、cosine 學習率、標籤平滑） |
| 8 | 學習曲線、測試集 Top-1／Top-5、推論速度、最難認的類別、最常搞混的組合、猜錯的照片 |
| 9 | Gradio 介面（上傳、相機、貼上都可以） |

## 「自己訓練」指的是什麼

- **預設（遷移學習）**：模型骨架先載入 `google/vit-base-patch16-224-in21k`，它只在一般照片（ImageNet-21k）上學過「怎麼看圖」，沒學過料理，也沒有分類層。101 類料理的分類能力全部用 Food-101 訓練出來。
- **`FROM_SCRATCH = True`**：權重完全隨機，從零開始訓練，可以拿來當對照實驗。

## 做比較實驗

改第 4、5、7 格的設定後，從第 4 格重新往下執行，每次的成績會自動累積到 `results.csv`：

- 遷移學習 vs. 從零開始（`FROM_SCRATCH`）
- 訓練資料量（`PER_CLASS` = 50 / 200 / 750）
- 訓練長度（`EPOCHS` = 1 / 3 / 5）

產出的檔案：`results.csv`、`learning_curve.png`、`mistakes.png`、`my_food_model/`、`examples/`（`SAVE_TO_DRIVE = True` 時會存到雲端硬碟的 `food-recognizer/`）。

## 已知限制

- 只認得 Food-101 的 101 類，其他食物（例如大部分台灣小吃）會被歸到最像的那一類。
- 一張照片裡有好幾種食物時，只會給一個主要答案。
- Food-101 的訓練照片本身有少量標錯的。
