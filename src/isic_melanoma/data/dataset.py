"""Dataset, transform và DataLoader

Hai cách tạo loader:
- make_dataloaders(cfg, seed, augment)  : split benchmark (train/val/test), giữ để tương thích.
- make_cv_dataloaders(cfg, fold)        : split CV của ablation. Val là fold `fold`, train là các
                                          fold còn lại của dev, test là tập test cố định.

Ảnh được đọc từ cache `cfg.image_cache_dir` (tạo bằng data/preprocess.py). Nếu cache thường
chưa có thì dùng ảnh gốc. Với hair_removal=True, cache xóa lông là BẮT BUỘC: không bao giờ
lặng lẽ rơi về ảnh gốc
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from ..config import Config
from ..utils import make_generator, seed_worker
from .preprocess import build_resized_cache

from .split import get_fold_frames, load_or_create_cv_split, load_or_create_split

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Loaders(NamedTuple):
    train: DataLoader
    val: DataLoader
    test: DataLoader
    pos_weight: float  # n_âm / n_dương trên tập train, dùng cho BCEWithLogitsLoss


# ----------------------------------------------------------------------
# Đường dẫn ảnh
# ----------------------------------------------------------------------

def get_image_dir(cfg: Config) -> Path:
    """Thư mục ảnh theo cấu hình: cache nếu có; ảnh gốc chỉ khi không xóa lông."""
    cache = cfg.image_cache_dir
    if cache.is_dir():
        return cache
    if cfg.hair_removal:
        raise FileNotFoundError(
            f"Chưa có cache xóa lông tại {cache}. Chạy: python -m <package_name>.data.preprocess "
            "--build-cache --build-hair-cache"
        )
    return cfg.jpeg_dir


def check_images_exist(img_dir: Path, names) -> None:
    """Báo lỗi sớm (trước khi train) nếu thiếu ảnh, thay vì lỗi giữa chừng ở một epoch nào đó."""
    names = list(names)
    missing = [n for n in names if not (img_dir / f"{n}.jpg").exists()]
    if missing:
        raise FileNotFoundError(
            f"Thiếu {len(missing)}/{len(names)} ảnh trong {img_dir} (ví dụ: {missing[:3]})"
        )


def build_transforms(img_size: int, augment: bool = True) -> tuple[T.Compose, T.Compose]:
    """Trả về (train_transform, eval_transform).

    Augmentation (nếu bật) áp dụng như nhau cho CẢ HAI lớp, để không tạo tương quan
    giả giữa kỹ thuật tăng cường và nhãn.
    """
    normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    eval_tf = T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), normalize])

    if not augment:
        return eval_tf, eval_tf

    train_tf = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20),
            T.ToTensor(),
            normalize,
        ]
    )
    return train_tf, eval_tf

class SkinLesionDataset(Dataset):
    """Trả về (ảnh đã transform, nhãn float32). Thứ tự theo `df`, giữ nguyên khi shuffle=False."""

    def __init__(self, df: pd.DataFrame, img_dir: Path, transform) -> None:
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.names = self.df["image_name"].tolist()
        self.labels = self.df["target"].astype("float32").tolist()

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        with Image.open(self.img_dir / f"{self.names[i]}.jpg") as img:
            image = self.transform(img.convert("RGB"))
        return image, torch.tensor(self.labels[i], dtype=torch.float32)

def _make_loaders(
    cfg: Config,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int,
    augment: bool,
) -> Loaders:
    """Dùng chung cho split benchmark và split CV."""
    img_dir = get_image_dir(cfg)
    check_images_exist(img_dir, pd.concat([train_df, val_df, test_df])["image_name"])
    train_tf, eval_tf = build_transforms(cfg.img_size, augment)

    datasets = {
        "train": SkinLesionDataset(train_df, img_dir, train_tf),
        "val": SkinLesionDataset(val_df, img_dir, eval_tf),
        "test": SkinLesionDataset(test_df, img_dir, eval_tf),
    }

    common = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        persistent_workers=cfg.num_workers > 0,
    )
    train_loader = DataLoader(datasets["train"], shuffle=True, generator=make_generator(seed), **common)
    val_loader = DataLoader(datasets["val"], shuffle=False, **common)
    test_loader = DataLoader(datasets["test"], shuffle=False, **common)

    y = datasets["train"].df["target"]
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    return Loaders(train_loader, val_loader, test_loader, pos_weight)


def make_dataloaders(cfg: Config, seed: int, augment: bool = True) -> Loaders:
    """Loader cho split benchmark (train/val/test). `seed` điều khiển thứ tự shuffle của train."""
    df = load_or_create_split(cfg)
    frames = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    return _make_loaders(cfg, frames["train"], frames["val"], frames["test"], seed, augment)

def make_cv_dataloaders(cfg: Config, fold: int) -> Loaders:
    """Loader cho một fold của split CV.

    - val  = fold `fold` của dev; train = các fold còn lại của dev; test = tập test cố định.
    - seed shuffle = cfg.fold_seed(fold); augmentation theo cfg.augment ("none" | "geometric").
    - ảnh đọc từ cfg.image_cache_dir (có xóa lông nếu cfg.hair_removal).
    """
    cv_df = load_or_create_cv_split(cfg)
    train_df, val_df, test_df = get_fold_frames(cv_df, fold)
    return _make_loaders(cfg, train_df, val_df, test_df, cfg.fold_seed(fold), cfg.augment == "geometric")

def main() -> None:
    parser = argparse.ArgumentParser(description="Tiện ích dữ liệu (xem thêm data/preprocess.py)")
    parser.add_argument("--build-cache", action="store_true", help="Resize ảnh một lần (tương đương preprocess)")
    args = parser.parse_args()
    if args.build_cache:
        build_resized_cache(Config())


if __name__ == "__main__":
    main()
