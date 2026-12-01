"""Danh sách thí nghiệm ablation và vòng lặp (thí nghiệm x fold), có thể dừng và chạy tiếp.

Đặt file này tại: src/<package_name>/experiments.py

Tên thí nghiệm có dạng  <nền>[+<điều chỉnh>...]
    nền        : baseline | ft_2 | ft_5 | ft_8        (BASE_EXPERIMENTS)
    điều chỉnh : aug_none | hair | lr1e-4              (MODIFIERS)
Ví dụ: "ft_5", "ft_5+lr1e-4", "ft_5+aug_none", "ft_5+hair", "ft_5+hair+aug_none".
Nhờ vậy sau khi chọn được cấu hình tốt nhất của bước fine-tune (ví dụ ft_5), bạn chỉ cần
gõ tên ghép, không phải sửa code.

Trình tự khuyến nghị:
    1) baseline ft_2 ft_5 ft_8             (mặc định)
    2) <tốt nhất>+lr1e-4                   (lr backbone có quá thấp không?)
    3) <tốt nhất>+aug_none  <tốt nhất>+hair
    4) (tùy chọn) tổ hợp những thay đổi đã giúp ích

Chạy:
    uv run python -m <package_name>.experiments --list
    uv run python -m <package_name>.experiments                         # bước 1
    uv run python -m <package_name>.experiments --exp ft_5+hair ft_5+aug_none
    uv run python -m <package_name>.experiments --exp baseline --folds 0   # thử một fold
    thêm --force để chạy lại (ghi đè dòng cũ)

Kết quả: results/ablation_runs.csv (một dòng cho mỗi thí nghiệm x fold). Các cặp
(exp_name, backbone, fold) đã có sẽ được bỏ qua, nên ngắt kết nối Colab rồi chạy lại vẫn tiếp tục.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .config import Config
from .data.dataset import get_image_dir
from .data.split import load_or_create_cv_split
from .train import train_one_fold
from .utils import get_device, get_logger

BASE_EXPERIMENTS: dict[str, dict] = {
    "baseline": {},                    # head-only
    "ft_2": {"unfreeze_blocks": 2},    # features[17:]
    "ft_5": {"unfreeze_blocks": 5},    # features[14:]
    "ft_8": {"unfreeze_blocks": 8},    # features[11:]
}

MODIFIERS: dict[str, dict] = {
    "aug_none": {"augment": "none"},         # tắt augmentation
    "hair": {"hair_removal": True},          # xóa lông cho cả hai lớp (train, val và test)
    "lr1e-4": {"lr_backbone": 1e-4},         # learning rate lớn hơn cho khối được mở khóa
}

STAGE1 = ("baseline", "ft_2", "ft_5", "ft_8")


def make_config(name: str, base: Config | None = None) -> Config:
    """Dựng Config cho một thí nghiệm từ tên dạng '<nền>[+<điều chỉnh>...]'."""
    base = base or Config()
    first, *mods = name.split("+")
    if first not in BASE_EXPERIMENTS:
        raise ValueError(f"Thí nghiệm nền '{first}' không có. Chọn một trong {tuple(BASE_EXPERIMENTS)}")

    overrides = dict(BASE_EXPERIMENTS[first])
    for mod in mods:
        if mod not in MODIFIERS:
            raise ValueError(f"Điều chỉnh '{mod}' không có. Chọn một trong {tuple(MODIFIERS)}")
        overrides.update(MODIFIERS[mod])
    return replace(base, exp_name=name, **overrides)


def preflight(cfg: Config) -> None:
    """Kiểm tra điều kiện chạy ngay từ đầu để lỗi hiện sớm (trước khi tốn thời gian huấn luyện)."""
    load_or_create_cv_split(cfg)  # có split CV hợp lệ
    get_image_dir(cfg)            # có cache ảnh; với hair_removal thì bắt buộc có cache xóa lông


def _done_keys(path: Path) -> set[tuple[str, str, int]]:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set(zip(df["exp_name"], df["backbone"], df["fold"].astype(int)))


def _upsert_row(path: Path, row: dict) -> None:
    """Thêm dòng vào CSV; nếu (exp_name, backbone, fold) đã có thì thay thế."""
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        same = (old["exp_name"] == row["exp_name"]) & (old["backbone"] == row["backbone"]) & (old["fold"] == row["fold"])
        new = pd.concat([old[~same], new], ignore_index=True)
    new.to_csv(path, index=False)


def run_experiments(
    names: list[str] | tuple[str, ...] = STAGE1,
    base: Config | None = None,
    folds: list[int] | tuple[int, ...] | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Chạy lần lượt từng thí nghiệm trên từng fold; ghi CSV ngay sau mỗi fold."""
    base = base or Config()
    base.ensure_dirs()
    folds = tuple(range(base.n_folds)) if folds is None else tuple(folds)
    bad = [k for k in folds if not 0 <= k < base.n_folds]
    if bad:
        raise ValueError(f"fold phải nằm trong [0, {base.n_folds - 1}], nhận được {bad}")

    names = list(dict.fromkeys(names))               # bỏ trùng, giữ thứ tự
    cfgs = [make_config(n, base) for n in names]     # kiểm tra mọi tên trước khi chạy
    for cfg in cfgs:
        preflight(cfg)

    logger = get_logger("ablation", base.results_dir / "ablation.log")
    device = get_device()
    logger.info(f"Thiết bị: {device} | thí nghiệm: {names} | fold: {folds}")

    done = set() if force else _done_keys(base.ablation_csv)
    for cfg in cfgs:
        for fold in folds:
            if (cfg.exp_name, cfg.backbone, fold) in done:
                logger.info(f"Bỏ qua {cfg.exp_name} fold {fold} (đã có kết quả)")
                continue
            row = train_one_fold(cfg, fold, device=device, logger=logger)
            _upsert_row(base.ablation_csv, row)  # ghi ngay để không mất kết quả khi bị ngắt
        logger.info(f"Xong thí nghiệm {cfg.exp_name}")

    return pd.read_csv(base.ablation_csv) if base.ablation_csv.exists() else pd.DataFrame()


def _list_experiments() -> None:
    print("Thí nghiệm nền:")
    for name, ov in BASE_EXPERIMENTS.items():
        print(f"  {name:<10} {ov or '(mặc định: head-only)'}")
    print("Điều chỉnh (nối bằng '+', ví dụ ft_5+hair+aug_none):")
    for name, ov in MODIFIERS.items():
        print(f"  {name:<10} {ov}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy ablation 5-fold CV")
    parser.add_argument("--exp", nargs="+", default=list(STAGE1), help="Tên thí nghiệm (mặc định: bước 1)")
    parser.add_argument("--folds", nargs="+", type=int, default=None, help="Chỉ chạy các fold này")
    parser.add_argument("--force", action="store_true", help="Chạy lại dù đã có kết quả")
    parser.add_argument("--list", action="store_true", help="Liệt kê thí nghiệm có sẵn")
    args = parser.parse_args()

    if args.list:
        _list_experiments()
        return
    run_experiments(args.exp, folds=args.folds, force=args.force)
    print(f"Kết quả: {Config().ablation_csv}")


if __name__ == "__main__":
    main()
