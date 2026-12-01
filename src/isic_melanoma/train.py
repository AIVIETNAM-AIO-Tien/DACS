"""MỘT lần chạy (một backbone, một seed), train classifier head.
Nguyên tắc:
- Chọn epoch tốt nhất bằng VALIDATION (cfg.selection_metric)
- Ngưỡng phân loại chọn trên validation (Youden) rồi áp dụng cho test
"""
from __future__ import annotations

import gc
import logging
import math
import time

import pandas as pd
import torch
from torch import nn

from .config import Config
from .data.dataset import Loaders, make_cv_dataloaders, make_dataloaders
from .evaluate import compute_metrics, predict, youden_threshold
from .models.factory import (
    build_model,
    count_parameters,
    get_param_groups,
    measure_latency_ms,
    set_head_only_train_mode,
    trainable_state_dict,
)
from .utils import get_device, get_logger, set_seed


def train_one_epoch(model, loader, optimizer, criterion, device) -> float:
    set_head_only_train_mode(model)  # BN của backbone giữ ở eval
    total_loss, n = 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x).squeeze(1), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
    return total_loss / n

def _fit(cfg: Config, model: nn.Module, data: Loaders, device: torch.device, logger: logging.Logger, tag: str) -> dict:
    """Vòng huấn luyện có early stopping theo validation; nạp lại trọng số tốt nhất vào `model`."""
    pos_weight = torch.tensor([data.pos_weight], device=device) if cfg.use_class_weight else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    groups = get_param_groups(model, cfg.lr, cfg.lr_backbone, cfg.weight_decay)
    optimizer = torch.optim.AdamW(groups, lr=cfg.lr)

    metric_key = cfg.selection_metric.removeprefix("val_")  # "val_auc" -> "auc"
    best_score, best_epoch, best_state, bad_epochs = -math.inf, 0, None, 0

    start = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        loss = train_one_epoch(model, data.train, optimizer, criterion, device)
        y_val, p_val = predict(model, data.val, device)
        score = compute_metrics(y_val, p_val)[metric_key]
        logger.info(f"[{tag}] epoch {epoch:02d} loss={loss:.4f} val_{metric_key}={score:.4f}")

        comparable = -math.inf if math.isnan(score) else score  # NaN không bao giờ thắng
        if best_state is None or comparable > best_score:
            best_score, best_epoch, bad_epochs = comparable, epoch, 0
            best_state = {k: v.clone().cpu() for k, v in trainable_state_dict(model).items()}
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                logger.info(f"[{tag}] early stopping (tốt nhất ở epoch {best_epoch})")
                break
    train_time = time.perf_counter() - start

    model.load_state_dict(best_state, strict=False)  # chỉ nạp lại các tham số huấn luyện được
    return {"best_epoch": best_epoch, "best_state": best_state, "train_time": train_time}

def _evaluate(model: nn.Module, data: Loaders, device: torch.device) -> dict:
    """Dự đoán val/test với mô hình tốt nhất; chọn ngưỡng Youden trên val rồi áp cho test."""
    y_val, p_val = predict(model, data.val, device)
    threshold = youden_threshold(y_val, p_val)
    y_test, p_test = predict(model, data.test, device)
    return {
        "y_val": y_val,
        "p_val": p_val,
        "y_test": y_test,
        "p_test": p_test,
        "threshold": threshold,
        "val_m": compute_metrics(y_val, p_val, threshold),
        "test_m": compute_metrics(y_test, p_test, threshold),
    }

def _save_predictions(cfg: Config, stem: str, parts: dict, extra: dict | None = None) -> None:
    """parts: {tên_phần: (loader, y_true, y_prob)} -> CSV có cột image_name, split, y_true, y_prob."""
    cfg.predictions_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for split, (loader, y, p) in parts.items():
        df = pd.DataFrame(
            {"image_name": loader.dataset.names, "split": split, "y_true": y.astype(int), "y_prob": p}
        )
        for key, value in (extra or {}).items():
            df[key] = value
        frames.append(df)
    pd.concat(frames).to_csv(cfg.predictions_dir / f"{stem}.csv", index=False)

def _save_checkpoint(cfg: Config, stem: str, state: dict) -> None:
    cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    torch.save(state, cfg.checkpoints_dir / f"{stem}.pt")
    
def _metrics_columns(val_m: dict, test_m: dict) -> dict:
    row = {f"val_{k}": v for k, v in val_m.items() if k != "threshold"}
    row.update({f"test_{k}": v for k, v in test_m.items() if k != "threshold"})
    return row

# ----------------------------------------------------------------------
# Ablation: một fold của CV
# ----------------------------------------------------------------------
def train_one_fold(
    cfg: Config,
    fold: int,
    device: torch.device | None = None,
    logger: logging.Logger | None = None,
) -> dict:
    """Huấn luyện fold `fold` theo cấu hình `cfg` và trả về một dòng kết quả (dict phẳng).

    Dự đoán lưu ở results/predictions/{exp_name}_{backbone}_fold{k}.csv với cột `split`:
    "oof" (fold validation, dự đoán out-of-fold) và "test" (tập test cố định).
    """
    device = device or get_device()
    logger = logger or get_logger("train")
    tag = f"{cfg.exp_name} | {cfg.backbone} | fold {fold}"
    seed = cfg.fold_seed(fold)
    set_seed(seed)

    data = model = None
    try:
        data = make_cv_dataloaders(cfg, fold)
        model = build_model(cfg.backbone, unfreeze_blocks=cfg.unfreeze_blocks).to(device)
        total_params, trainable_params = count_parameters(model)
        logger.info(f"[{tag}] params: {trainable_params:,} huấn luyện / {total_params:,} tổng | seed {seed}")

        fit = _fit(cfg, model, data, device, logger, tag)
        ev = _evaluate(model, data, device)

        stem = cfg.run_name(fold)
        _save_checkpoint(cfg, stem, fit["best_state"])
        _save_predictions(
            cfg,
            stem,
            {"oof": (data.val, ev["y_val"], ev["p_val"]), "test": (data.test, ev["y_test"], ev["p_test"])},
            extra={"exp_name": cfg.exp_name, "fold": fold},
        )

        row = {
            "exp_name": cfg.exp_name,
            "backbone": cfg.backbone,
            "fold": fold,
            "seed": seed,
            "unfreeze_blocks": cfg.unfreeze_blocks,
            "lr": cfg.lr,
            "lr_backbone": cfg.lr_backbone,
            "augment": cfg.augment,
            "hair_removal": cfg.hair_removal,
            "use_class_weight": cfg.use_class_weight,
            "max_epochs": cfg.max_epochs,
            "patience": cfg.patience,
            "best_epoch": fit["best_epoch"],
            "threshold": ev["threshold"],
            "train_time_s": round(fit["train_time"], 1),
            "latency_ms": round(measure_latency_ms(model, cfg.img_size, device), 3),
            "params_total": total_params,
            "params_trainable": trainable_params,
        }
        row.update(_metrics_columns(ev["val_m"], ev["test_m"]))
        logger.info(f"[{tag}] xong: val_auc={row['val_auc']:.4f} test_auc={row['test_auc']:.4f}")
        return row
    finally:
        # Giải phóng worker của DataLoader và bộ nhớ GPU trước fold/thí nghiệm kế tiếp
        del data, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ----------------------------------------------------------------------
# Benchmark giai đoạn 1: một backbone, một seed (giữ để tương thích benchmark.py)
# ----------------------------------------------------------------------
def train_one_run(
    cfg: Config,
    backbone: str,
    seed: int,
    augment: bool = True,
    device: torch.device | None = None,
    logger: logging.Logger | None = None,
) -> dict:
    """Huấn luyện head-only một backbone với một seed trên split benchmark; trả về một dòng kết quả."""
    device = device or get_device()
    logger = logger or get_logger("train")
    tag = f"{backbone} | seed {seed}"
    set_seed(seed)

    data = make_dataloaders(cfg, seed, augment)
    model = build_model(backbone).to(device)
    total_params, trainable_params = count_parameters(model)
    logger.info(f"[{tag}] params: {trainable_params:,} huấn luyện / {total_params:,} tổng")

    fit = _fit(cfg, model, data, device, logger, tag)
    ev = _evaluate(model, data, device)

    stem = f"{backbone}_seed{seed}"
    _save_checkpoint(cfg, stem, fit["best_state"])
    _save_predictions(
        cfg, stem, {"val": (data.val, ev["y_val"], ev["p_val"]), "test": (data.test, ev["y_test"], ev["p_test"])}
    )

    row = {
        "backbone": backbone,
        "seed": seed,
        "best_epoch": fit["best_epoch"],
        "threshold": ev["threshold"],
        "train_time_s": round(fit["train_time"], 1),
        "latency_ms": round(measure_latency_ms(model, cfg.img_size, device), 3),
        "params_total": total_params,
        "params_trainable": trainable_params,
    }
    row.update(_metrics_columns(ev["val_m"], ev["test_m"]))
    logger.info(f"[{tag}] xong: val_auc={row['val_auc']:.4f} test_auc={row['test_auc']:.4f}")
    return row
