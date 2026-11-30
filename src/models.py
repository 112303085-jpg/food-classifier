"""
模型：建立預訓練模型、換掉分類頭、控制哪些層要訓練。

支援：efficientnet_b0、resnet50、vit_b_16（時間夠再做）
"""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

SUPPORTED = ("efficientnet_b0", "resnet50", "vit_b_16")


def build_model(name: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif name == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.resnet50(weights=w)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "vit_b_16":
        w = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.vit_b_16(weights=w)
        m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    else:
        raise ValueError(f"不支援的模型：{name}，可用：{SUPPORTED}")
    return m


def head_params(m: nn.Module, name: str):
    """分類頭的參數"""
    if name == "efficientnet_b0":
        return m.classifier.parameters()
    if name == "resnet50":
        return m.fc.parameters()
    if name == "vit_b_16":
        return m.heads.parameters()
    raise ValueError(name)


def finetune_modules(m: nn.Module, name: str) -> list[nn.Module]:
    """第二階段要解凍的「後面幾層」（加上分類頭）"""
    if name == "efficientnet_b0":
        return [m.features[-3:], m.classifier]
    if name == "resnet50":
        return [m.layer3, m.layer4, m.fc]
    if name == "vit_b_16":
        return [m.encoder.layers[-4:], m.encoder.ln, m.heads]
    raise ValueError(name)


def set_stage(m: nn.Module, name: str, stage: str) -> list:
    """
    stage = "head"：凍結主幹，只訓練分類頭
    stage = "finetune"：再解凍後面幾層
    回傳要交給 optimizer 的參數
    """
    for p in m.parameters():
        p.requires_grad = False
    if stage == "head":
        params = list(head_params(m, name))
    elif stage == "finetune":
        params = [p for mod in finetune_modules(m, name) for p in mod.parameters()]
    else:
        raise ValueError(stage)
    for p in params:
        p.requires_grad = True
    return params


def gradcam_layer(m: nn.Module, name: str):
    """Grad-CAM 要看的最後一個卷積層；ViT 沒有卷積特徵圖，回傳 None"""
    if name == "efficientnet_b0":
        return m.features[-1]
    if name == "resnet50":
        return m.layer4[-1]
    return None


def count_params(m: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return total, trainable
