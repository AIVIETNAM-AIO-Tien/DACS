"""Tổng hợp kết quả ablation 5-fold CV (không cần torch, chỉ đọc các file CSV).

Đặt file này tại: src/<package_name>/evaluate_cv.py

Đầu vào: results/ablation_runs.csv và results/predictions/{exp}_{backbone}_fold{k}.csv.

Các phần chính:
- summarize_experiments : mean ± std qua fold của từng thí nghiệm.
- paired_vs_reference   : hiệu (thí nghiệm − đối chứng) THEO CẶP FOLD, và số fold tốt hơn.
- pick_best             : chọn thí nghiệm tốt nhất theo val_auc với quy tắc "ưu tiên đơn giản" (tol).
- evaluate_experiment   : AUC gộp trên dự đoán out-of-fold, và ensemble 5 mô hình trên test cố định.
- bootstrap_compare     : khoảng tin cậy bootstrap THEO BỆNH NHÂN cho chênh lệch trên test.

Lưu ý khi diễn giải:
- std giữa các fold chỉ mô tả độ dao động; không phải khoảng tin cậy chặt chẽ vì các fold dùng chung dữ liệu train.
- val_* được tính tại epoch chọn theo chính fold đó nên hơi lạc quan (đều như nhau giữa các thí nghiệm);
  test là con số khách quan. Quyết định chọn cấu hình chỉ dựa trên val_*, không dựa trên test.
- Ngưỡng cho ensemble test chọn bằng Youden trên dự đoán out-of-fold đã gộp (không dùng test).

Chạy:
    uv run python -m <package_name>.evaluate_cv --ref baseline
    uv run python -m <package_name>.evaluate_cv --ref baseline --bootstrap
    uv run python -m <package_name>.evaluate_cv --best ft_2 ft_5 ft_8 --tol 0.005   # liệt kê từ đơn giản đến phức tạp
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import Config
from .metrics import compute_metrics, youden_threshold

SUMMARY_METRICS = ["val_auc", "val_pr_auc", "test_auc", "test_pr_auc", "test_sens_at_spec90"]
COST_COLS = ["params_trainable", "latency_ms", "train_time_s"]
DELTA_METRICS = ("val_auc", "test_auc", "test_pr_auc")


# ----------------------------------------------------------------------
# Kết quả theo fold
# ----------------------------------------------------------------------
def load_runs(cfg: Config) -> pd.DataFrame:
    """Đọc ablation_runs.csv, chỉ giữ backbone của cfg."""
    if not cfg.ablation_csv.exists():
        raise FileNotFoundError(f"Chưa có {cfg.ablation_csv}. Chạy experiments.py trước.")
    runs = pd.read_csv(cfg.ablation_csv)
    return runs[runs["backbone"] == cfg.backbone].reset_index(drop=True)


def summarize_experiments(runs: pd.DataFrame) -> pd.DataFrame:
    """mean và std (qua fold) của các metric chính, sắp xếp giảm dần theo val_auc trung bình."""
    g = runs.groupby("exp_name")
    cols = [c for c in SUMMARY_METRICS if c in runs.columns]
    out = g[cols].agg(["mean", "std"])
    out.columns = [f"{metric}_{stat}" for metric, stat in out.columns]
    out["n_folds"] = g["fold"].nunique()
    for c in COST_COLS:
        if c in runs.columns:
            out[c] = g[c].mean()
    return out.sort_values("val_auc_mean", ascending=False)


def paired_vs_reference(runs: pd.DataFrame, ref: str, metrics=DELTA_METRICS) -> pd.DataFrame:
    """Hiệu (thí nghiệm − ref) tính riêng cho từng fold, rồi lấy mean/std và số fold tốt hơn."""
    if ref not in set(runs["exp_name"]):
        raise ValueError(f"Chưa có kết quả của thí nghiệm đối chứng '{ref}'")
    rows = []
    for metric in metrics:
        pivot = runs.pivot(index="fold", columns="exp_name", values=metric)
        for exp in pivot.columns:
            if exp == ref:
                continue
            d = (pivot[exp] - pivot[ref]).dropna()  # chỉ các fold có cả hai thí nghiệm
            rows.append(
                {
                    "exp_name": exp,
                    "metric": metric,
                    "n_folds": len(d),
                    "delta_mean": d.mean(),
                    "delta_std": d.std(),
                    "n_better": int((d > 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def pick_best(runs: pd.DataFrame, candidates: list[str], metric: str = "val_auc", tol: float | None = None):
    """Chọn thí nghiệm tốt nhất trong `candidates` theo trung bình `metric` (nên là val_auc).

    `candidates` PHẢI được liệt kê từ đơn giản đến phức tạp. Nếu `tol` được đặt, chọn phương án
    đơn giản nhất (đứng trước nhất) có trung bình >= (cao nhất − tol). Hãy đặt `tol` TRƯỚC khi xem kết quả.
    Trả về (tên được chọn, Series trung bình theo từng ứng viên).
    """
    means = runs[runs["exp_name"].isin(candidates)].groupby("exp_name")[metric].mean()
    missing = [c for c in candidates if c not in means.index]
    if missing:
        raise ValueError(f"Chưa có kết quả của: {missing}")
    means = means.reindex(candidates)
    top = means.max()
    if tol is None:
        chosen = means.idxmax()
    else:
        chosen = next(c for c in candidates if means[c] >= top - tol)
    return chosen, means


# ----------------------------------------------------------------------
# Dự đoán: OOF gộp và ensemble trên test
# ----------------------------------------------------------------------
def load_fold_predictions(cfg: Config, exp: str) -> pd.DataFrame:
    """Gộp dự đoán của mọi fold (cột split: 'oof' hoặc 'test'). Báo lỗi nếu thiếu fold."""
    frames, missing = [], []
    for k in range(cfg.n_folds):
        path = cfg.predictions_dir / f"{exp}_{cfg.backbone}_fold{k}.csv"
        if path.exists():
            frames.append(pd.read_csv(path).assign(fold=k))
        else:
            missing.append(k)
    if missing:
        raise FileNotFoundError(f"Thiếu dự đoán của '{exp}' ở fold {missing} (trong {cfg.predictions_dir})")
    return pd.concat(frames, ignore_index=True)


def ensemble_test(cfg: Config, exp: str):
    """Trung bình xác suất của các mô hình fold trên test.

    Trả về (DataFrame test theo image_name đã sắp xếp, ngưỡng Youden từ OOF gộp, dict metric trên test).
    """
    preds = load_fold_predictions(cfg, exp)
    oof = preds[preds["split"] == "oof"]
    threshold = youden_threshold(oof["y_true"], oof["y_prob"])

    test = preds[preds["split"] == "test"]
    ens = (
        test.groupby("image_name")
        .agg(y_true=("y_true", "first"), y_prob=("y_prob", "mean"), n_models=("fold", "nunique"))
        .reset_index()
        .sort_values("image_name")
        .reset_index(drop=True)
    )
    if not (ens["n_models"] == cfg.n_folds).all():
        raise ValueError(f"'{exp}': có ảnh test không được dự đoán đủ bởi {cfg.n_folds} mô hình")
    return ens, threshold, compute_metrics(ens["y_true"], ens["y_prob"], threshold)


def evaluate_experiment(cfg: Config, exp: str) -> dict:
    """AUC gộp trên OOF và các metric của ensemble trên test cho một thí nghiệm."""
    preds = load_fold_predictions(cfg, exp)
    oof = preds[preds["split"] == "oof"]
    oof_m = compute_metrics(oof["y_true"], oof["y_prob"])  # không phụ thuộc ngưỡng
    _, threshold, test_m = ensemble_test(cfg, exp)

    row = {"exp_name": exp, "oof_threshold": threshold}
    row.update({f"oof_{k}": v for k, v in oof_m.items()})
    row.update({f"test_ens_{k}": v for k, v in test_m.items() if k != "threshold"})
    return row


# ----------------------------------------------------------------------
# Bootstrap theo bệnh nhân (cluster bootstrap) trên test
# ----------------------------------------------------------------------
_METRIC_FUNCS = {"auc": roc_auc_score, "pr_auc": average_precision_score}


def _test_patients(cfg: Config, image_names: np.ndarray) -> np.ndarray:
    """patient_id của các ảnh test, lấy từ file split CV (cùng thứ tự với image_names)."""
    cv = pd.read_csv(cfg.cv_split_csv)
    mapping = cv[cv["split"] == "test"].set_index("image_name")["patient_id"]
    return mapping.reindex(image_names).to_numpy()


def cluster_bootstrap(cfg: Config, exps: list[str], metric: str = "auc", n_boot: int = 2000, seed: int = 0):
    """Bootstrap chọn lại BỆNH NHÂN (có hoàn lại) trên test; mọi thí nghiệm dùng chung mẫu bootstrap.

    Chọn theo bệnh nhân (không theo ảnh) vì một bệnh nhân có nhiều ảnh tương quan với nhau.
    Trả về (mảng [n_boot, len(exps)] giá trị metric, danh sách exps).
    """
    if metric not in _METRIC_FUNCS:
        raise ValueError(f"metric phải thuộc {tuple(_METRIC_FUNCS)}")
    fn = _METRIC_FUNCS[metric]

    ens = {e: ensemble_test(cfg, e)[0] for e in exps}
    names = ens[exps[0]]["image_name"].to_numpy()
    for e in exps[1:]:
        if not np.array_equal(ens[e]["image_name"].to_numpy(), names):
            raise ValueError("Các thí nghiệm không có cùng tập ảnh test")

    y = ens[exps[0]]["y_true"].to_numpy()
    probs = [ens[e]["y_prob"].to_numpy() for e in exps]
    patients = _test_patients(cfg, names)
    if pd.isna(patients).any():
        raise ValueError("Có ảnh test không tìm thấy patient_id trong file split CV")

    order = np.argsort(patients, kind="stable")
    _, starts = np.unique(patients[order], return_index=True)
    clusters = np.split(order, starts[1:])  # mỗi phần tử: chỉ số ảnh của một bệnh nhân

    rng = np.random.default_rng(seed)
    draws = np.full((n_boot, len(exps)), np.nan)
    for b in range(n_boot):
        pick = rng.integers(0, len(clusters), len(clusters))
        idx = np.concatenate([clusters[i] for i in pick])
        yb = y[idx]
        if yb.min() == yb.max():  # mẫu chỉ có một lớp: bỏ qua
            continue
        for j, p in enumerate(probs):
            draws[b, j] = fn(yb, p[idx])
    return draws, exps


def bootstrap_compare(cfg: Config, exp: str, ref: str, metric: str = "auc", n_boot: int = 2000, seed: int = 0) -> dict:
    """Chênh lệch (exp − ref) của metric trên test, kèm khoảng 95% bootstrap theo bệnh nhân."""
    draws, _ = cluster_bootstrap(cfg, [exp, ref], metric, n_boot, seed)
    valid = ~np.isnan(draws).any(axis=1)
    delta = draws[valid, 0] - draws[valid, 1]

    fn = _METRIC_FUNCS[metric]
    ens_exp, ens_ref = ensemble_test(cfg, exp)[0], ensemble_test(cfg, ref)[0]
    obs_exp = float(fn(ens_exp["y_true"], ens_exp["y_prob"]))
    obs_ref = float(fn(ens_ref["y_true"], ens_ref["y_prob"]))
    return {
        "exp_name": exp,
        "ref": ref,
        "metric": f"test_ens_{metric}",
        "observed_exp": obs_exp,
        "observed_ref": obs_ref,
        "delta": obs_exp - obs_ref,
        "delta_ci_low": float(np.percentile(delta, 2.5)),
        "delta_ci_high": float(np.percentile(delta, 97.5)),
        "n_valid_boot": int(valid.sum()),
    }


# ----------------------------------------------------------------------
# Dòng lệnh
# ----------------------------------------------------------------------
def _show(title: str, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    print(df.round(4).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Tổng hợp kết quả ablation 5-fold CV")
    parser.add_argument("--ref", default="baseline", help="Thí nghiệm đối chứng cho Δ theo cặp fold")
    parser.add_argument("--best", nargs="+", default=None, help="Chọn tốt nhất trong các thí nghiệm này (đơn giản -> phức tạp)")
    parser.add_argument("--tol", type=float, default=None, help="Ngưỡng 'ưu tiên đơn giản' cho --best (đặt trước khi xem kết quả)")
    parser.add_argument("--bootstrap", action="store_true", help="Bootstrap theo bệnh nhân cho chênh lệch trên test")
    parser.add_argument("--metric", default="auc", choices=list(_METRIC_FUNCS), help="Metric cho bootstrap")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    cfg = Config()
    cfg.ensure_dirs()
    runs = load_runs(cfg)

    summary = summarize_experiments(runs)
    _show("Tổng hợp theo thí nghiệm (mean/std qua fold)", summary)
    summary.to_csv(cfg.results_dir / "ablation_summary.csv")

    if args.ref in set(runs["exp_name"]):
        deltas = paired_vs_reference(runs, args.ref)
        _show(f"Δ so với '{args.ref}' theo cặp fold", deltas.set_index(["exp_name", "metric"]))
        deltas.to_csv(cfg.results_dir / "ablation_vs_ref.csv", index=False)
    else:
        print(f"\n(Bỏ qua Δ: chưa có thí nghiệm đối chứng '{args.ref}')")

    complete, ens_rows = [], []
    for exp in summary.index:
        try:
            ens_rows.append(evaluate_experiment(cfg, exp))
            complete.append(exp)
        except FileNotFoundError as e:
            print(f"\n(Bỏ qua OOF/ensemble của '{exp}': {e})")
    if ens_rows:
        ens_df = pd.DataFrame(ens_rows).set_index("exp_name")
        _show("AUC gộp OOF và ensemble trên test cố định", ens_df)
        ens_df.to_csv(cfg.results_dir / "ablation_ensemble.csv")

    if args.best:
        chosen, means = pick_best(runs, args.best, tol=args.tol)
        _show("val_auc trung bình của các ứng viên", means.to_frame("val_auc_mean"))
        rule = "cao nhất" if args.tol is None else f"đơn giản nhất trong khoảng {args.tol} so với cao nhất"
        print(f"\nĐược chọn ({rule}): {chosen}")

    if args.bootstrap and args.ref in complete:
        rows = [bootstrap_compare(cfg, e, args.ref, args.metric, args.n_boot) for e in complete if e != args.ref]
        if rows:
            boot = pd.DataFrame(rows).set_index("exp_name")
            _show(f"Bootstrap theo bệnh nhân (95%) so với '{args.ref}'", boot)
            boot.to_csv(cfg.results_dir / "ablation_bootstrap.csv")


if __name__ == "__main__":
    main()
