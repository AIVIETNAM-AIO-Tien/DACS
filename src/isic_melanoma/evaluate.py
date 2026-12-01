"""Dự đoán bằng mô hình (cần torch).

Đặt file này tại: src/<package_name>/evaluate.py

Các hàm tính metric nằm ở metrics.py (không cần torch) và được re-export ở đây,
nên các import cũ `from .evaluate import compute_metrics, youden_threshold` vẫn dùng được.
"""
from __future__ import annotations

import numpy as np
import torch

from .metrics import compute_metrics, youden_threshold

__all__ = ["predict", "compute_metrics", "youden_threshold"]


@torch.no_grad()
def predict(model: torch.nn.Module, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Trả về (nhãn thật, xác suất ác tính) theo đúng thứ tự của loader."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True)).squeeze(1)
        ps.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)
