"""
Gradio 介面：上傳或拍一張食物照片 → 前 5 名預測 + Grad-CAM 熱力圖

本機 / Hugging Face Spaces：python app.py
Colab：見 notebooks/05_gradio_demo.ipynb
模型路徑：環境變數 MODEL_PATH，預設 weights/best.pt
"""

import os
from pathlib import Path

import gradio as gr
import torch
import torch.nn.functional as F
from PIL import Image

from src.data import eval_transform, pretty_name
from src.gradcam import GradCAM
from src.models import gradcam_layer
from src.train import load_deploy_checkpoint
from src.viz import center_crop_for_display, overlay_heatmap

MODEL_PATH = os.environ.get("MODEL_PATH", "weights/best.pt")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model, meta = load_deploy_checkpoint(MODEL_PATH, DEVICE)
CLASSES = meta["class_names"]
IMG_SIZE = meta.get("img_size", 224)
TF = eval_transform(IMG_SIZE)
layer = gradcam_layer(model, meta["model_name"])
cam = GradCAM(model, layer) if layer is not None else None


def predict(img: Image.Image, show_cam: bool):
    if img is None:
        raise gr.Error("請先上傳或拍一張照片")
    img = img.convert("RGB")
    x = TF(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0].cpu()
    top = probs.topk(min(5, len(CLASSES)))
    result = {pretty_name(CLASSES[i]): float(p) for p, i in zip(top.values, top.indices)}

    heat = None
    if show_cam and cam is not None:
        c, idx = cam(x, int(top.indices[0]))
        heat = overlay_heatmap(center_crop_for_display(img, IMG_SIZE), c)
    return result, heat


examples = [[str(p)] for p in sorted(Path("examples").glob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]

with gr.Blocks(title="美食辨識") as demo:
    gr.Markdown(
        "# 🍜 美食辨識\n"
        f"上傳或拍一張食物照片，模型會從 {len(CLASSES)} 種料理中猜出最可能的前 5 名，"
        "並用熱力圖標出它判斷時主要看的位置。\n\n"
        f"<small>模型：{meta['model_name']}　驗證準確率：{meta.get('val_acc', 0) * 100:.1f}%</small>"
    )
    with gr.Row():
        with gr.Column():
            img_in = gr.Image(type="pil", sources=["upload", "webcam"], label="食物照片")
            show_cam = gr.Checkbox(value=cam is not None, interactive=cam is not None,
                                   label="顯示 Grad-CAM 熱力圖" + ("" if cam is not None else "（此模型不支援）"))
            btn = gr.Button("辨識", variant="primary")
        with gr.Column():
            label_out = gr.Label(num_top_classes=5, label="預測結果")
            heat_out = gr.Image(label="模型注意的位置（紅色越深越重要）")
    btn.click(predict, [img_in, show_cam], [label_out, heat_out])
    img_in.upload(predict, [img_in, show_cam], [label_out, heat_out])
    if examples:
        gr.Examples(examples, inputs=[img_in])
    gr.Markdown(f"<small>只能辨識訓練時用到的 {len(CLASSES)} 種料理，其他食物會被歸到最相似的類別。</small>")

if __name__ == "__main__":
    demo.launch(share=bool(os.environ.get("GRADIO_SHARE")))
