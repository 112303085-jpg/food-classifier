"""
訓練：兩階段遷移學習 + 混合精度 + checkpoint（可從斷線處接著訓練）

階段 1 head：凍結主幹，只訓練分類頭（快，先得到不錯的起點）
階段 2 finetune：解凍後面幾層，用較小學習率微調

每個 epoch 結束會存：
  <out_dir>/last.pt      完整訓練狀態（斷線後接著跑用）
  <out_dir>/best.pt      驗證準確率最好的模型（之後評估、Gradio 用）
  <out_dir>/history.csv  每個 epoch 的 loss、準確率、花費時間
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

from .data import DataConfig, build_loaders
from .models import build_model, count_params, set_stage


@dataclass
class TrainConfig:
    model_name: str = "efficientnet_b0"
    out_dir: str = "/content/drive/MyDrive/food-classifier/runs/efficientnet_b0"
    head_epochs: int = 2
    finetune_epochs: int = 6
    lr_head: float = 1e-3
    lr_finetune: float = 1e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    patience: int = 3          # 微調階段驗證準確率連續幾次沒進步就停
    amp: bool = True
    data: DataConfig = field(default_factory=DataConfig)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader, device, amp: bool = True) -> tuple[float, float]:
    """回傳 (loss, top1 準確率)"""
    model.eval()
    crit = nn.CrossEntropyLoss()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out = model(x)
            loss = crit(out, y)
        loss_sum += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


def _make_optimizer(params, lr, wd):
    return torch.optim.AdamW(params, lr=lr, weight_decay=wd)


def save_deploy_checkpoint(path: str | Path, model: nn.Module, model_name: str,
                           class_names: list[str], img_size: int, extra: dict | None = None) -> None:
    """存成部署用的小檔：權重轉 fp16（檔案小一半），附上類別名稱等資訊。"""
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    torch.save({
        "model_name": model_name,
        "class_names": class_names,
        "img_size": img_size,
        "state_dict": sd,
        **(extra or {}),
    }, path)


def load_deploy_checkpoint(path: str | Path, device="cpu") -> tuple[nn.Module, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])  # fp16 權重會自動轉回 fp32
    model.to(device).eval()
    return model, ckpt


def train(cfg: TrainConfig) -> dict:
    device = _device()
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False))

    train_dl, val_dl, _, classes = build_loaders(cfg.data)
    print(f"類別數 {len(classes)}｜訓練 {len(train_dl.dataset)} 張｜驗證 {len(val_dl.dataset)} 張｜裝置 {device}")

    model = build_model(cfg.model_name, len(classes)).to(device)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.amp and device.type == "cuda")

    # 整個訓練排成一串步驟，方便斷線後從中間接著跑
    plan = [("head", i) for i in range(cfg.head_epochs)] + \
           [("finetune", i) for i in range(cfg.finetune_epochs)]

    start_step, best_acc, bad_epochs = 0, 0.0, 0
    saved_opt, saved_sched, saved_stage = None, None, None
    last_path = out / "last.pt"
    if last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        scaler.load_state_dict(ck["scaler"])
        start_step, best_acc, bad_epochs = ck["next_step"], ck["best_acc"], ck["bad_epochs"]
        saved_opt, saved_sched, saved_stage = ck["optimizer"], ck.get("scheduler"), ck["stage"]
        if ck.get("finished"):
            print(f"這個實驗已經訓練完成（最佳驗證準確率 {best_acc:.4f}）。要重新訓練請換 out_dir 或刪掉 last.pt。")
            return {"best_val_acc": best_acc, "best_path": str(out / "best.pt")}
        print(f"從 checkpoint 接著訓練：第 {start_step + 1} 步，目前最佳驗證準確率 {best_acc:.4f}")

    stage, opt, sched = None, None, None
    for step in range(start_step, len(plan)):
        cur_stage, ep = plan[step]

        # 進入新階段：設定可訓練層、建立 optimizer
        if cur_stage != stage:
            stage = cur_stage
            params = set_stage(model, cfg.model_name, stage)
            lr = cfg.lr_head if stage == "head" else cfg.lr_finetune
            opt = _make_optimizer(params, lr, cfg.weight_decay)
            n_ep = cfg.head_epochs if stage == "head" else cfg.finetune_epochs
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_ep, 1))
            if saved_stage == stage and saved_opt is not None:
                opt.load_state_dict(saved_opt)
                if saved_sched is not None:
                    sched.load_state_dict(saved_sched)
            saved_opt = saved_sched = saved_stage = None
            total, trainable = count_params(model)
            print(f"\n== 階段 {stage}：可訓練參數 {trainable:,} / {total:,} ==")

        # ---- 訓練一個 epoch
        model.train()
        t0 = time.time()
        run_loss, run_correct, seen = 0.0, 0, 0
        for i, (x, y) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=cfg.amp and device.type == "cuda"):
                logits = model(x)
                loss = crit(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * y.size(0)
            run_correct += (logits.argmax(1) == y).sum().item()
            seen += y.size(0)
            if i % 100 == 0:
                print(f"  [{stage} {ep + 1}] batch {i}/{len(train_dl)}  loss {loss.item():.3f}")
        sched.step()
        train_time = time.time() - t0

        val_loss, val_acc = evaluate_loader(model, val_dl, device, cfg.amp)
        improved = val_acc > best_acc
        if improved:
            best_acc, bad_epochs = val_acc, 0
            save_deploy_checkpoint(out / "best.pt", model, cfg.model_name, classes, cfg.data.img_size,
                                   {"val_acc": val_acc, "stage": stage, "epoch": ep + 1})
        elif stage == "finetune":
            bad_epochs += 1

        row = {"step": step + 1, "stage": stage, "epoch": ep + 1,
               "train_loss": round(run_loss / seen, 4), "train_acc": round(run_correct / seen, 4),
               "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4),
               "lr": opt.param_groups[0]["lr"], "seconds": round(train_time, 1)}
        hist = out / "history.csv"
        new = not hist.exists()
        with open(hist, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"  → val_acc {val_acc:.4f}（最佳 {best_acc:.4f}）{'★ 已存 best.pt' if improved else ''}"
              f"｜{train_time / 60:.1f} 分鐘")

        stop_early = stage == "finetune" and bad_epochs >= cfg.patience
        finished = stop_early or step + 1 == len(plan)
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "scaler": scaler.state_dict(),
                    "stage": stage, "next_step": step + 1, "finished": finished,
                    "best_acc": best_acc, "bad_epochs": bad_epochs}, last_path)

        if stop_early:
            print(f"驗證準確率連續 {cfg.patience} 次沒進步，提早停止。")
            break

    print(f"\n訓練完成，最佳驗證準確率 {best_acc:.4f}，模型在 {out / 'best.pt'}")
    return {"best_val_acc": best_acc, "best_path": str(out / "best.pt")}
