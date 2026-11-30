"""Tiền xử lý ảnh một lần, lưu thành cache.

Hai loại cache (thư mục do Config.image_cache_dir quyết định):
- jpeg_{img_size}        : ảnh gốc đã resize thẳng về img_size x img_size
- jpeg_{img_size}_hair   : cache ở trên sau khi xóa lông (dùng khi hair_removal=True)

Xóa lông là bước tiền xử lý TẤT ĐỊNH, áp dụng cho train, val VÀ test, cả hai lớp.
Cache xóa lông được tạo từ cache đã resize (không đọc lại ảnh gốc nặng).

Lệnh:
    uv run python -m isic_melanoma.data.preprocess --build-cache
    uv run python -m isic_melanoma.data.preprocess --build-hair-cache
    uv run python -m isic_melanoma.data.preprocess --preview-hair 8   # xem trước/sau bằng mắt

Lưu ý: tham số xóa lông (HAIR_*) dưới đây chưa được kiểm chứng trên ảnh thật. Hãy chạy
--preview-hair, xem kết quả, chốt tham số TRƯỚC khi chạy thí nghiệm và ghi vào báo cáo.
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
from PIL import Image
from tqdm import tqdm

from ..config import Config
from .split import load_or_create_split

# Tham số xóa lông (áp dụng trên ảnh đã resize về img_size, mặc định 224)
HAIR_KERNEL = 9    # cạnh phần tử cấu trúc của blackhat; phải lớn hơn độ rộng sợi lông (tính bằng pixel)
HAIR_THRESH = 10   # ngưỡng trên ảnh blackhat (0..255) để coi là lông
HAIR_DILATE = 3    # cạnh kernel giãn mặt nạ để phủ cả viền sợi lông


def remove_hair(img: Image.Image) -> Image.Image:
    """Xóa lông bằng blackhat + inpainting (kiểu DullRazor đơn giản)."""
    import cv2  # import muộn: chỉ cần khi thực sự xóa lông

    rgb = np.array(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (HAIR_KERNEL, HAIR_KERNEL))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(blackhat, HAIR_THRESH, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, np.ones((HAIR_DILATE, HAIR_DILATE), np.uint8))
    cleaned = cv2.inpaint(rgb, mask, 1, cv2.INPAINT_TELEA)
    return Image.fromarray(cleaned)


def _plain_cfg(cfg: Config) -> Config:
    return replace(cfg, hair_removal=False)


def _hair_cfg(cfg: Config) -> Config:
    return replace(cfg, hair_removal=True)


def _image_names(cfg: Config) -> list[str]:
    return load_or_create_split(cfg)["image_name"].tolist()


def build_resized_cache(cfg: Config) -> None:
    """Resize các ảnh nằm trong split về img_size x img_size và lưu một lần (bỏ qua ảnh đã có)."""
    dst = _plain_cfg(cfg).image_cache_dir
    dst.mkdir(parents=True, exist_ok=True)
    size = (cfg.img_size, cfg.img_size)

    for name in tqdm(_image_names(cfg), desc=f"Resize -> {dst.name}"):
        out_path = dst / f"{name}.jpg"
        if out_path.exists():
            continue
        with Image.open(cfg.jpeg_dir / f"{name}.jpg") as img:
            img.convert("RGB").resize(size, Image.Resampling.BILINEAR).save(out_path, quality=95)


def build_hair_cache(cfg: Config) -> None:
    """Tạo cache xóa lông từ cache đã resize (bỏ qua ảnh đã có)."""
    src = _plain_cfg(cfg).image_cache_dir
    dst = _hair_cfg(cfg).image_cache_dir
    if not src.is_dir():
        raise FileNotFoundError(f"Chưa có cache resize tại {src}. Chạy --build-cache trước.")
    dst.mkdir(parents=True, exist_ok=True)

    for name in tqdm(_image_names(cfg), desc=f"Xóa lông -> {dst.name}"):
        out_path = dst / f"{name}.jpg"
        if out_path.exists():
            continue
        with Image.open(src / f"{name}.jpg") as img:
            remove_hair(img).save(out_path, quality=95)


def preview_hair_removal(cfg: Config, n: int = 8, seed: int = 0):
    """Lưu ảnh ghép [trước | sau] của n ảnh ngẫu nhiên để kiểm tra xóa lông bằng mắt."""
    src = _plain_cfg(cfg).image_cache_dir
    if not src.is_dir():
        raise FileNotFoundError(f"Chưa có cache resize tại {src}. Chạy --build-cache trước.")

    names = _image_names(cfg)
    rng = np.random.default_rng(seed)
    picked = rng.choice(names, size=min(n, len(names)), replace=False)

    s = cfg.img_size
    canvas = Image.new("RGB", (2 * s, s * len(picked)))
    for row, name in enumerate(picked):
        with Image.open(src / f"{name}.jpg") as img:
            before = img.convert("RGB")
            canvas.paste(before, (0, row * s))
            canvas.paste(remove_hair(before), (s, row * s))

    cfg.ensure_dirs()
    out = cfg.results_dir / "hair_preview.png"
    canvas.save(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiền xử lý ảnh và tạo cache")
    parser.add_argument("--build-cache", action="store_true", help="Resize ảnh gốc, tạo jpeg_{size}")
    parser.add_argument("--build-hair-cache", action="store_true", help="Tạo jpeg_{size}_hair từ cache resize")
    parser.add_argument("--preview-hair", type=int, default=0, metavar="N", help="Lưu ảnh trước/sau xóa lông của N ảnh")
    args = parser.parse_args()

    cfg = Config()
    if args.build_cache:
        build_resized_cache(cfg)
    if args.build_hair_cache:
        build_hair_cache(cfg)
    if args.preview_hair > 0:
        print(f"Đã lưu: {preview_hair_removal(cfg, args.preview_hair)}")
    if not (args.build_cache or args.build_hair_cache or args.preview_hair):
        parser.print_help()


if __name__ == "__main__":
    main()
