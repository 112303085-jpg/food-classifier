"""
PyTorch 部分的快速測試（在 Colab 執行：!python -m pytest -q tests/）
不下載資料、不下載預訓練權重，只檢查模型、分階段凍結、Grad-CAM、存取 checkpoint 都能正常運作。
"""

import sys
import tempfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gradcam import GradCAM  # noqa: E402
from src.models import build_model, count_params, gradcam_layer, set_stage  # noqa: E402
from src.train import load_deploy_checkpoint, save_deploy_checkpoint  # noqa: E402


@pytest.mark.parametrize("name", ["efficientnet_b0", "resnet50"])
def test_model_stages_and_gradcam(name):
    m = build_model(name, 5, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    assert m(x).shape == (2, 5)

    set_stage(m, name, "head")
    _, head_trainable = count_params(m)
    set_stage(m, name, "finetune")
    _, ft_trainable = count_params(m)
    assert 0 < head_trainable < ft_trainable

    set_stage(m, name, "head")   # 主幹凍結時 Grad-CAM 也要能算
    cam, idx = GradCAM(m, gradcam_layer(m, name))(x[:1])
    assert cam.shape == (224, 224) and 0 <= idx < 5
    assert cam.min() >= 0 and cam.max() <= 1


def test_deploy_checkpoint_roundtrip():
    m = build_model("efficientnet_b0", 3, pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    with tempfile.TemporaryDirectory() as d:
        save_deploy_checkpoint(f"{d}/best.pt", m, "efficientnet_b0", ["a", "b", "c"], 224, {"val_acc": 0.9})
        m2, meta = load_deploy_checkpoint(f"{d}/best.pt")
    assert meta["class_names"] == ["a", "b", "c"] and meta["val_acc"] == 0.9
    with torch.no_grad():
        # fp16 存檔會有些微誤差
        assert torch.allclose(m(x), m2(x), atol=5e-2)
