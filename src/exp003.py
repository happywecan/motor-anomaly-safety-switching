"""exp003: Paderborn 公開軸承資料集特徵分布與可分性檢驗（僅看特徵，不套用保護策略）

讀取 Paderborn University bearing dataset 中的相電流與轉速訊號，
挑選健康與損壞軸承檔案，計算與 exp001 相同的三個滑動視窗特徵：
  - rms_resid
  - var_resid
  - err_rate（以轉速變化率作為運動回饋代理指標）
分別在「檔案層級平均」與「滑動視窗層級」計算 ROC AUC 與 Cohen's d，
並繪製特徵分布圖。

用法：
  python src/exp003.py            # 完整分析（使用 data/raw/paderborn 下所有 .mat 檔）
  python src/exp003.py --quick    # 快速模式（健康與損壞各抽樣最多 6 個檔案）
"""
from __future__ import annotations

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

try:
    import paderborn as pb
except ImportError:
    from src import paderborn as pb


FEAT_NAMES = ["rms_resid", "var_resid", "err_rate"]


def select_records(
    records: list[pb.BearingRecord],
    rng: np.random.Generator,
    quick: bool,
    max_per_class_quick: int = 6,
) -> list[pb.BearingRecord]:
    """在 --quick 模式下從健康與損壞各平衡抽樣固定數量檔案。"""
    if not quick:
        return records
    healthy = [r for r in records if r.label == 0]
    damaged = [r for r in records if r.label == 1]
    rng.shuffle(healthy)
    rng.shuffle(damaged)
    return healthy[:max_per_class_quick] + damaged[:max_per_class_quick]


def cohens_d(pos: np.ndarray, neg: np.ndarray) -> float:
    """計算兩組樣本的 Cohen's d 效應量（損壞 - 健康）。"""
    n1, n0 = len(pos), len(neg)
    if n1 < 2 or n0 < 2:
        return float("nan")
    s1 = np.var(pos, ddof=1)
    s0 = np.var(neg, ddof=1)
    pooled = np.sqrt(((n1 - 1) * s1 + (n0 - 1) * s0) / max(n1 + n0 - 2, 1))
    if pooled == 0:
        return 0.0
    return float((np.mean(pos) - np.mean(neg)) / pooled)


def separability_stats(labels: np.ndarray, values: np.ndarray) -> dict:
    """計算類別平均、標準差、原始 ROC AUC 與方向無關可分性 max(AUC, 1-AUC)。"""
    neg = values[labels == 0]
    pos = values[labels == 1]
    raw_auc = float(roc_auc_score(labels, values)) if len(np.unique(labels)) == 2 else float("nan")
    sep_auc = max(raw_auc, 1.0 - raw_auc) if not np.isnan(raw_auc) else float("nan")
    return {
        "healthy_mean": float(np.mean(neg)),
        "healthy_std": float(np.std(neg)),
        "damaged_mean": float(np.mean(pos)),
        "damaged_std": float(np.std(pos)),
        "raw_auc": raw_auc,
        "sep_auc": sep_auc,
        "cohens_d": cohens_d(pos, neg),
    }


def plot_distributions(
    win_labels: np.ndarray,
    win_feats: dict[str, np.ndarray],
    out_path: str,
) -> None:
    """繪製健康 vs 損壞之三個特徵直方圖分布。"""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=150)
    titles = {
        "rms_resid": "Current Residual RMS",
        "var_resid": "Current Residual Variance",
        "err_rate": "Speed Variation Rate (Proxy)",
    }
    for ax, feat in zip(axes, FEAT_NAMES):
        h_vals = win_feats[feat][win_labels == 0]
        d_vals = win_feats[feat][win_labels == 1]
        # 使用 1%-99% 範圍避免極端離群值壓縮圖面
        combined = np.concatenate([h_vals, d_vals])
        lo, hi = np.percentile(combined, [0.5, 99.5])
        bins = np.linspace(lo, hi, 35) if hi > lo else 20
        ax.hist(h_vals, bins=bins, density=True, alpha=0.55, label="Healthy (K0xx)")
        ax.hist(d_vals, bins=bins, density=True, alpha=0.55, label="Damaged (KA/KI/KB)")
        auc_val = max(
            roc_auc_score(win_labels, win_feats[feat]),
            1.0 - roc_auc_score(win_labels, win_feats[feat]),
        )
        ax.set_title(f"{titles[feat]}\n(Window AUC={auc_val:.3f})")
        ax.set_xlabel(feat)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="exp003: Paderborn 公開資料集特徵分布與 AUC")
    ap.add_argument("--quick", action="store_true", help="快速模式（健康與損壞各抽樣最多 6 個檔案）")
    ap.add_argument("--seed", type=int, default=0, help="亂數種子（預設 0）")
    ap.add_argument("--data-dir", default=os.path.join("data", "raw", "paderborn"), help="Paderborn .mat 根目錄")
    ap.add_argument("--out", default="results/exp003", help="輸出資料夾")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    all_records = pb.discover_mat_files(args.data_dir)
    if not all_records:
        print(
            f"[錯誤] 在 {args.data_dir} 找不到 Paderborn .mat 檔案。\n"
            "請先執行：\n"
            "  python scripts/download_paderborn.py --extract\n"
            "詳見 docs/data.md 與 docs/questions.md。"
        )
        raise SystemExit(1)

    records = select_records(all_records, rng, quick=args.quick)
    n_h_files = sum(r.label == 0 for r in records)
    n_d_files = sum(r.label == 1 for r in records)
    if n_h_files == 0 or n_d_files == 0:
        print(f"[錯誤] 同時需要健康與損壞檔案以計算 AUC（目前健康 {n_h_files}、損壞 {n_d_files}）。")
        raise SystemExit(1)

    file_rows: list[dict] = []
    win_feat_lists: dict[str, list[np.ndarray]] = {k: [] for k in FEAT_NAMES}
    win_label_list: list[np.ndarray] = []

    for rec in records:
        cur, spd = pb.load_signals(rec.path)
        f = pb.compute_window_features(cur, spd)
        n_w = len(f["rms_resid"])
        for k in FEAT_NAMES:
            win_feat_lists[k].append(f[k])
        win_label_list.append(np.full(n_w, rec.label, dtype=int))
        file_rows.append({
            "filename": rec.filename,
            "bearing_code": rec.bearing_code,
            "condition": rec.condition,
            "label": rec.label,
            "damage_group": rec.damage_group,
            "n_windows": n_w,
            "rms_resid_mean": float(np.mean(f["rms_resid"])),
            "var_resid_mean": float(np.mean(f["var_resid"])),
            "err_rate_mean": float(np.mean(f["err_rate"])),
        })

    win_labels = np.concatenate(win_label_list)
    win_feats = {k: np.concatenate(v) for k, v in win_feat_lists.items()}
    file_labels = np.array([r["label"] for r in file_rows], dtype=int)

    metric_rows: list[dict] = []
    for level, lbls, getter in [
        ("window", win_labels, lambda k: win_feats[k]),
        ("file_mean", file_labels, lambda k: np.array([r[f"{k}_mean"] for r in file_rows])),
    ]:
        for k in FEAT_NAMES:
            st = separability_stats(lbls, getter(k))
            metric_rows.append({"level": level, "feature": k, **st})

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "file_features.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(file_rows[0].keys()))
        w.writeheader()
        w.writerows(file_rows)

    with open(os.path.join(args.out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        w.writeheader()
        w.writerows(metric_rows)

    plot_path = os.path.join(args.out, "feature_distributions.png")
    plot_distributions(win_labels, win_feats, plot_path)

    bearings_used = sorted({r.bearing_code for r in records})
    lines = [
        f"# exp003 Paderborn 公開資料集特徵可分性結果（seed={args.seed}, quick={args.quick}）",
        "",
        f"分析檔案數：健康 {n_h_files} 個、損壞 {n_d_files} 個（總視窗數：健康 {int(np.sum(win_labels == 0))}、損壞 {int(np.sum(win_labels == 1))}）。",
        f"涵蓋軸承代號：{', '.join(bearings_used)}。",
        "註：因 Paderborn 資料集無位置追蹤誤差頻道，`err_rate` 係以轉速 (`speed`) 變化率作為代理特徵；此階段僅檢驗特徵分布與可分性，尚未套用保護切換策略。",
        "",
        "| 層級 | 特徵 | 健康平均 ± 標準差 | 損壞平均 ± 標準差 | 原始 AUC | 可分性 AUC (max) | Cohen's d |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in metric_rows:
        lines.append(
            f"| {r['level']} | {r['feature']} | "
            f"{r['healthy_mean']:.5f} ± {r['healthy_std']:.5f} | "
            f"{r['damaged_mean']:.5f} ± {r['damaged_std']:.5f} | "
            f"{r['raw_auc']:.3f} | {r['sep_auc']:.3f} | {r['cohens_d']:.3f} |"
        )
    lines += ["", f"分布圖：`{plot_path}`"]

    summary = "\n".join(lines)
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
