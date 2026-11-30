"""TTạo backbone pretrained + classifier head mới (đầu ra 1 logit), có thể mở khóa N khối cuối.

Mặc định (unfreeze_blocks=0): backbone freeze, chỉ head được train.

unfreeze_blocks=N (chỉ MobileNetV2): mở khóa N module CUỐI của `model.features`
  (features có 19 module, chỉ số 0..18). Các stage của MobileNetV2:
      N=2 -> features[17:]  (khối 320 kênh + conv 1x1 cuối 1280 kênh)
      N=5 -> features[14:]  (thêm stage 160 kênh)
      N=8 -> features[11:]  (thêm stage 96 kênh)
- BatchNorm LUÔN ở chế độ eval (kể cả trong khối được mở khóa): dùng thống kê ImageNet cố định.
  Tham số γ, β của BN trong khối mở khóa vẫn được huấn luyện. Vì thống kê BN không đổi nên
  checkpoint chỉ cần lưu các tham số có requires_grad (trainable_state_dict).
  Dùng `set_head_only_train_mode(model)` thay cho `model.train()` ở mọi chế độ.
"""
from __future__ import annotations

import time

import torch
from torch import nn
from torchvision.models import get_model

SUPPORTED_BACKBONES = ("resnet18", "mobilenet_v2", "efficientnet_b0")
PRETRAINED_WEIGHTS = "IMAGENET1K_V1" 


def _replace_head(model: nn.Module, name: str) -> None:
    """Thay lớp phân loại cuối bằng Linear(in_features, 1)."""
    if name == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif name in ("mobilenet_v2", "efficientnet_b0"):
        # classifier = Sequential(Dropout, Linear): giữ Dropout, thay Linear
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    else:
        raise ValueError(f"Backbone chưa hỗ trợ: {name}")

def _head_module(model: nn.Module) -> nn.Module:
    """Module chứa head: `fc` (ResNet) hoặc `classifier` (MobileNetV2, EfficientNet)."""
    return model.fc if hasattr(model, "fc") else model.classifier

def build_model(name: str, pretrained: bool = True, unfreeze_blocks: int = 0) -> nn.Module:
    """Backbone đóng băng + head mới; nếu unfreeze_blocks=N thì mở khóa N module cuối của features."""
    if name not in SUPPORTED_BACKBONES:
        raise ValueError(f"Backbone '{name}' chưa hỗ trợ. Chọn một trong {SUPPORTED_BACKBONES}")
    if unfreeze_blocks < 0:
        raise ValueError("unfreeze_blocks phải >= 0")
    if unfreeze_blocks > 0 and name != "mobilenet_v2":
        raise ValueError("unfreeze_blocks hiện chỉ hỗ trợ mobilenet_v2")

    model = get_model(name, weights=PRETRAINED_WEIGHTS if pretrained else None)
    for p in model.parameters():
        p.requires_grad = False
    _replace_head(model, name)  # tham số của head mới mặc định requires_grad=True

    if unfreeze_blocks > 0:
        n_modules = len(model.features)
        if unfreeze_blocks > n_modules:
            raise ValueError(f"unfreeze_blocks={unfreeze_blocks} vượt quá số module của features ({n_modules})")
        for block in model.features[-unfreeze_blocks:]:
            for p in block.parameters():
                p.requires_grad = True
    return model

def get_param_groups(
    model: nn.Module, lr_head: float, lr_backbone: float, weight_decay: float = 0.0
) -> list[dict]:
    """Nhóm tham số cho optimizer: head dùng lr_head, phần backbone được mở khóa dùng lr_backbone.
    Nếu không mở khóa gì (head-only) thì chỉ có một nhóm "head".
    """
    head_params = [p for p in _head_module(model).parameters() if p.requires_grad]
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]

    groups = [{"params": head_params, "lr": lr_head, "weight_decay": weight_decay, "name": "head"}]
    if backbone_params:
        groups.append(
            {"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay, "name": "backbone"}
        )
    return groups

def set_head_only_train_mode(model: nn.Module) -> None:
    """model.train() nhưng giữ MỌI lớp BatchNorm ở chế độ eval (cả head-only lẫn fine-tune)."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()

def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Các tham số có requires_grad (head, cộng các khối được mở khóa). Dùng để lưu checkpoint nhẹ.

    Đủ để khôi phục mô hình vì thống kê BN không thay đổi khi BN ở chế độ eval.
    Nạp lại bằng model.load_state_dict(state, strict=False) trên mô hình build_model cùng cấu hình.
    """
    return {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}

 
head_state_dict = trainable_state_dict  # tên cũ, giữ để train.py hiện tại còn chạy


def trainable_feature_indices(model: nn.Module) -> list[int]:
    """Chỉ số các module của `features` có tham số huấn luyện được (để kiểm tra/ghi log)."""
    return [i for i, m in enumerate(model.features) if any(p.requires_grad for p in m.parameters())]

def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Trả về (tổng số tham số, số tham số huấn luyện được)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def measure_latency_ms(
    model: nn.Module, img_size: int, device: torch.device, runs: int = 30, warmup: int = 5
) -> float:
    """Thời gian suy luận trung bình (ms) cho 1 ảnh, batch size 1, chỉ tính phần mô hình."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / runs * 1000
