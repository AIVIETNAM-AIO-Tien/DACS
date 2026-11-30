"""Lấy mẫu và chia train/val/test THEO BỆNH NHÂN.

1) Split benchmark (giai đoạn 1): train / val / test.
   - Giữ toàn bộ ảnh ác tính, lấy ngẫu nhiên `n_benign` ảnh lành tính.
   - StratifiedGroupKFold (group = patient_id) lấy fold đầu làm test, rồi lấy tiếp làm val.

2) Split CV (giai đoạn 2, ablation): dev (5 fold) + test.
   - Tập TEST giữ nguyên đúng như split benchmark.
   - Phần còn lại (train + val cũ) gọi là `dev`, chia thành `n_folds` fold theo bệnh nhân.
   - Cột `fold`: 0..K-1 cho dev, -1 cho test. Cột `benchmark_split` giữ nhãn train/val/test cũ.
   - File CV tự chứa đủ thông tin (kể cả test), nên chạy trên Colab chỉ cần file này.

    uv run python -m isic_melanoma.data.split            # split benchmark
    uv run python -m isic_melanoma.data.split --cv       # split CV (5 fold + test cố định)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ..config import Config

REQUIRED_COLS = {"image_name", "patient_id", "target"}
SPLITS = ("train", "val", "test")


def sample_images(df: pd.DataFrame, n_benign: int, seed: int) -> pd.DataFrame:
    """Giữ toàn bộ ảnh ác tính + lấy mẫu ngẫu nhiên ảnh lành tính (ở mức ảnh)."""
    malignant = df[df["target"] == 1]
    benign = df[df["target"] == 0]
    benign = benign.sample(n=min(n_benign, len(benign)), random_state=seed)
    return pd.concat([malignant, benign]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _hold_out_first_fold(df: pd.DataFrame, n_splits: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trả về (phần còn lại, fold đầu tiên) của StratifiedGroupKFold."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest_idx, held_idx = next(iter(sgkf.split(df, df["target"], groups=df["patient_id"])))
    return df.iloc[rest_idx].reset_index(drop=True), df.iloc[held_idx].reset_index(drop=True)


def make_split(raw: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Tạo DataFrame có thêm cột `split` in {train, val, test}."""
    missing = REQUIRED_COLS - set(raw.columns)
    if missing:
        raise ValueError(f"train.csv thiếu cột: {sorted(missing)}")
    if raw["patient_id"].isna().any():
        raise ValueError("Có patient_id bị thiếu, không thể chia theo bệnh nhân.")

    df = sample_images(raw, cfg.n_benign, cfg.split_seed)
    train_val, test = _hold_out_first_fold(df, cfg.n_splits_test, cfg.split_seed)
    train, val = _hold_out_first_fold(train_val, cfg.n_splits_val, cfg.split_seed)

    return pd.concat(
        [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")],
        ignore_index=True,
    )


def verify_split(df: pd.DataFrame) -> None:
    """Kiểm tra tính đúng đắn của split. Ném AssertionError nếu có vấn đề."""
    assert df["image_name"].is_unique, "image_name bị trùng"

    patients = {s: set(df.loc[df["split"] == s, "patient_id"]) for s in SPLITS}
    for s in SPLITS:
        assert len(patients[s]) > 0, f"Tập {s} rỗng"
        classes = set(df.loc[df["split"] == s, "target"])
        assert classes == {0, 1}, f"Tập {s} không đủ cả hai lớp: {classes}"

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = patients[a] & patients[b]
        assert not overlap, f"Rò rỉ bệnh nhân giữa {a} và {b}: {len(overlap)} bệnh nhân"


def _summary_row(name: str, part: pd.DataFrame) -> dict:
    n_mal = int((part["target"] == 1).sum())
    return {
        "split": name,
        "n_images": len(part),
        "n_patients": part["patient_id"].nunique(),
        "n_malignant": n_mal,
        "malignant_pct": round(100 * n_mal / len(part), 2),
    }


def summarize_split(df: pd.DataFrame) -> pd.DataFrame:
    """Thống kê split benchmark: số ảnh, số bệnh nhân, số ca ác tính, tỉ lệ ác tính."""
    return pd.DataFrame([_summary_row(s, df[df["split"] == s]) for s in SPLITS])


def load_or_create_split(cfg: Config, force: bool = False) -> pd.DataFrame:
    """Đọc split đã lưu; nếu chưa có (hoặc force=True) thì tạo mới, kiểm tra và lưu."""
    if cfg.split_csv.exists() and not force:
        df = pd.read_csv(cfg.split_csv)
        verify_split(df)
        return df

    cfg.ensure_dirs()
    raw = pd.read_csv(cfg.train_csv)
    df = make_split(raw, cfg)
    verify_split(df)
    df.to_csv(cfg.split_csv, index=False)
    return df

# ======================================================================
# 2) Split CV: dev (K fold) + test cố định
# ======================================================================
def assign_folds(dev: pd.DataFrame, n_folds: int, seed: int) -> pd.DataFrame:
    """Gán cột `fold` (0..K-1) cho phần dev, chia theo bệnh nhân và phân tầng theo nhãn."""
    dev = dev.reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.full(len(dev), -1, dtype=int)
    for k, (_, val_idx) in enumerate(sgkf.split(dev, dev["target"], groups=dev["patient_id"])):
        folds[val_idx] = k
    return dev.assign(fold=folds)


def make_cv_split(base: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Từ split benchmark: giữ nguyên test, chia train+val thành `n_folds` fold."""
    verify_split(base)
    base_test = base[base["split"] == "test"].copy()
    dev = base[base["split"].isin(["train", "val"])].copy()

    dev = assign_folds(dev, cfg.n_folds, cfg.split_seed)
    dev["benchmark_split"] = dev["split"]
    dev["split"] = "dev"

    test = base_test.assign(benchmark_split="test", fold=-1)
    out = pd.concat([dev, test], ignore_index=True)

    # Test phải giống hệt split benchmark
    assert set(out.loc[out["split"] == "test", "image_name"]) == set(base_test["image_name"]), (
        "Tập test của split CV khác split benchmark"
    )
    return out


def verify_cv_split(df: pd.DataFrame, n_folds: int) -> None:
    """Kiểm tra split CV (chỉ dựa vào chính file này). Ném AssertionError nếu có vấn đề."""
    assert df["image_name"].is_unique, "image_name bị trùng"
    dev = df[df["split"] == "dev"]
    test = df[df["split"] == "test"]
    assert len(dev) > 0 and len(test) > 0, "Thiếu tập dev hoặc test"

    assert set(dev["fold"].unique()) == set(range(n_folds)), (
        f"fold của dev phải là 0..{n_folds - 1}, thực tế: {sorted(dev['fold'].unique())}"
    )
    assert (test["fold"] == -1).all(), "Dòng test phải có fold = -1"

    per_patient = dev.groupby("patient_id")["fold"].nunique()
    assert (per_patient == 1).all(), f"Có {(per_patient > 1).sum()} bệnh nhân nằm ở nhiều fold"
    overlap = set(dev["patient_id"]) & set(test["patient_id"])
    assert not overlap, f"Rò rỉ bệnh nhân giữa dev và test: {len(overlap)} bệnh nhân"

    for k in range(n_folds):
        classes = set(dev.loc[dev["fold"] == k, "target"])
        assert classes == {0, 1}, f"Fold {k} không đủ cả hai lớp: {classes}"
    assert set(test["target"]) == {0, 1}, "Test không đủ cả hai lớp"


def summarize_cv_split(df: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    """Thống kê từng fold của dev và tập test."""
    rows = [_summary_row(f"fold {k}", df[(df["split"] == "dev") & (df["fold"] == k)]) for k in range(n_folds)]
    rows.append(_summary_row("test", df[df["split"] == "test"]))
    return pd.DataFrame(rows)


def load_or_create_cv_split(cfg: Config, force: bool = False) -> pd.DataFrame:
    """Đọc split CV đã lưu; nếu chưa có (hoặc force=True) thì tạo từ split benchmark."""
    if cfg.cv_split_csv.exists() and not force:
        df = pd.read_csv(cfg.cv_split_csv)
        verify_cv_split(df, cfg.n_folds)
        return df

    cfg.ensure_dirs()
    base = load_or_create_split(cfg)  # cần split benchmark để giữ nguyên tập test
    df = make_cv_split(base, cfg)
    verify_cv_split(df, cfg.n_folds)
    df.to_csv(cfg.cv_split_csv, index=False)
    return df


def get_fold_frames(cv_df: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Trả về (train, val, test) cho một fold: val là fold `fold`, train là các fold còn lại của dev."""
    dev = cv_df[cv_df["split"] == "dev"]
    train = dev[dev["fold"] != fold].reset_index(drop=True)
    val = dev[dev["fold"] == fold].reset_index(drop=True)
    test = cv_df[cv_df["split"] == "test"].reset_index(drop=True)
    assert len(val) > 0, f"Fold {fold} không tồn tại"
    return train, val, test


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo và kiểm tra split theo bệnh nhân")
    parser.add_argument("--cv", action="store_true", help="Tạo split CV (K fold + test cố định)")
    parser.add_argument("--force", action="store_true", help="Tạo lại file dù đã tồn tại")
    args = parser.parse_args()

    cfg = Config()
    if args.cv:
        df = load_or_create_cv_split(cfg, force=args.force)
        print(f"Split CV lưu tại: {cfg.cv_split_csv}")
        print(summarize_cv_split(df, cfg.n_folds).to_string(index=False))
        print("Kiểm tra: mỗi bệnh nhân chỉ ở một fold; không có bệnh nhân nào ở cả dev và test.")
    else:
        df = load_or_create_split(cfg, force=args.force)
        print(f"Split lưu tại: {cfg.split_csv}")
        print(summarize_split(df).to_string(index=False))
        print("Kiểm tra: không có bệnh nhân nào xuất hiện ở hai tập.")


if __name__ == "__main__":
    main()