"""exp009 事後補充分析（非事先預期，不作為實驗判定依據）。

重跑 V1 相同的三個正常運轉回合（種子 1000、1010、1020，對應 SPIKE_RANGES 順序，
kind="normal"），拆分為夾取視窗 [s, e) 與放下視窗 [e, 下一次施加或回合結束) 共 20 個事件：
  1. 以 err_clean 絕對值在視窗前 35 點找峰值，從峰值起往後尋找第一個連續 5 點皆
     <= 0.01 rad 的時刻 k（k < 視窗結束 - 4，與 exp009.py 相同），計算回復時間
     (k - 視窗起點) * 10 ms，並統計 0.55 秒內（含）達到與整個視窗都沒達到的次數。
  2. 排除每次換載的 [s, e + 60 點) 後，計算無換載時梯形加減速本身的最大位置追蹤誤差
     max(|err_clean|)。

用法：
  python src/exp009_post.py
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import numpy as np

try:
    import closed_loop as cl
except ImportError:
    from src import closed_loop as cl

BASE_SEED = 1000
ABS_THR_RAD = 0.01
CONSEC_POINTS = 5
PEAK_SEARCH_POINTS = 35
WITHIN_S = 0.55
WITHIN_STEPS = int(round(WITHIN_S * cl.FS_OUT))
EXCLUDE_POST_POINTS = 60


def _analyze_event_window(err_clean: np.ndarray, t0: int, t1: int) -> dict:
    """分析單一事件視窗 [t0, t1) 回復至 <= 0.01 rad（連續 5 點）的情況。"""
    if t1 <= t0:
        return {
            "peak_idx": t0,
            "peak_abs_err_rad": float("nan"),
            "recovered_0p01": False,
            "recovered_within_0p55s": False,
            "recovery_ms": float("nan"),
        }

    win_end = min(t0 + PEAK_SEARCH_POINTS, t1)
    seg_abs = np.abs(err_clean[t0:win_end])
    pk_rel = int(np.argmax(seg_abs))
    pk_val = float(seg_abs[pk_rel])
    pk_idx = t0 + pk_rel

    rec_steps: int | None = None
    for k in range(pk_idx, max(pk_idx, t1 - (CONSEC_POINTS - 1))):
        if np.all(np.abs(err_clean[k : k + CONSEC_POINTS]) <= ABS_THR_RAD):
            rec_steps = k - t0
            break

    recovered = rec_steps is not None
    within_0p55s = recovered and (rec_steps <= WITHIN_STEPS)
    rec_ms = rec_steps * (1000.0 / cl.FS_OUT) if rec_steps is not None else float("nan")

    return {
        "peak_idx": pk_idx,
        "peak_abs_err_rad": pk_val,
        "recovered_0p01": recovered,
        "recovered_within_0p55s": within_0p55s,
        "recovery_ms": rec_ms,
    }


def _summarize_events(rows: list[dict], label: str) -> dict:
    """彙整一組事件視窗的 0.55 秒內回復與未回復統計。"""
    total = len(rows)
    within = sum(1 for r in rows if r["recovered_within_0p55s"])
    never = sum(1 for r in rows if not r["recovered_0p01"])
    after = total - within - never
    rec_vals = [float(r["recovery_ms"]) for r in rows if r["recovered_0p01"]]
    return {
        "group": label,
        "total": total,
        "within_0p55s": within,
        "within_over_total": f"{within}/{total}",
        "after_0p55s": after,
        "after_over_total": f"{after}/{total}",
        "never_recovered": never,
        "never_over_total": f"{never}/{total}",
        "rec_ms_mean_recovered_only": (
            float(np.mean(rec_vals)) if rec_vals else float("nan")
        ),
    }


def run_post_analysis(seed: int = BASE_SEED) -> tuple[list[dict], list[dict], list[dict], float]:
    """重跑 V1 三個回合並計算補充統計。"""
    event_rows: list[dict] = []
    non_load_rows: list[dict] = []
    event_id = 0

    for idx, (case_label, sp_range) in enumerate(cl.SPIKE_RANGES.items()):
        ep_seed = seed + idx * 10
        run = cl.run_episode(seed=ep_seed, kind="normal", spike_range_s=sp_range)
        err_clean = run["err_clean"]
        n_total = len(err_clean)
        intervals = sorted(run["spike_intervals"], key=lambda item: item[0])

        # 1. 夾取 [s, e) 與放下 [e, 下一次施加或回合結束) 視窗事件
        for sp_i, (s, e, _amp) in enumerate(intervals):
            next_s = intervals[sp_i + 1][0] if sp_i + 1 < len(intervals) else n_total
            for event_type, event_label, t0, t1 in [
                ("pickup", "夾取（負載施加）", s, e),
                ("release", "放下（負載移除）", e, next_s),
            ]:
                event_id += 1
                stats = _analyze_event_window(err_clean, t0, t1)
                event_rows.append({
                    "event_id": event_id,
                    "case": case_label,
                    "seed": ep_seed,
                    "spike_idx": sp_i,
                    "event_type": event_type,
                    "event_label": event_label,
                    "start_idx": t0,
                    "end_idx": t1,
                    "start_s": t0 / cl.FS_OUT,
                    "end_s": t1 / cl.FS_OUT,
                    "window_s": (t1 - t0) / cl.FS_OUT,
                    "peak_idx": stats["peak_idx"],
                    "peak_abs_err_rad": stats["peak_abs_err_rad"],
                    "recovered_0p01": stats["recovered_0p01"],
                    "recovered_within_0p55s": stats["recovered_within_0p55s"],
                    "recovery_ms": stats["recovery_ms"],
                })

        # 2. 無換載時加減速本身的最大誤差：排除每次換載的 [s, e + 60 點)
        non_load_mask = np.ones(n_total, dtype=bool)
        for s, e, _amp in intervals:
            non_load_mask[max(0, s) : min(e + EXCLUDE_POST_POINTS, n_total)] = False
        kept_points = int(np.sum(non_load_mask))
        max_non_load = (
            float(np.max(np.abs(err_clean[non_load_mask])))
            if kept_points > 0
            else float("nan")
        )
        non_load_rows.append({
            "case": case_label,
            "seed": ep_seed,
            "n_spikes": len(intervals),
            "kept_points": kept_points,
            "total_points": n_total,
            "max_abs_err_rad": max_non_load,
        })

    pickup_rows = [r for r in event_rows if r["event_type"] == "pickup"]
    release_rows = [r for r in event_rows if r["event_type"] == "release"]
    summary_groups = [
        _summarize_events(event_rows, "全部事件"),
        _summarize_events(pickup_rows, "夾取（負載施加）"),
        _summarize_events(release_rows, "放下（負載移除）"),
    ]
    overall_non_load_max = max(float(r["max_abs_err_rad"]) for r in non_load_rows)
    return event_rows, summary_groups, non_load_rows, overall_non_load_max


def _write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            out_r = dict(r)
            if isinstance(out_r.get("recovery_ms"), float) and math.isnan(out_r["recovery_ms"]):
                out_r["recovery_ms"] = ""
            writer.writerow(out_r)


def _format_summary_md(
    event_rows: list[dict],
    summary_groups: list[dict],
    non_load_rows: list[dict],
    overall_non_load_max: float,
) -> str:
    lines = [
        "# exp009 事後補充分析（非事先預期）",
        "",
        "> 註：本分析採用之 `0.01 rad` 固定門檻係檢視 V1 結果後才補充之診斷統計，**不作為實驗判定依據**。",
        "",
        "## 1. 回復至 <= 0.01 rad（連續 5 點 = 50 ms）統計",
        "",
        "- 重跑 V1 相同回合（種子 `1000`、`1010`、`1020`，`kind=\"normal\"`），共 20 個事件（夾取 10 次、放下 10 次）。",
        "- 以 `|err_clean|` 在視窗前 35 點找峰值，從峰值起往後尋找第一個連續 5 點皆 `<= 0.01 rad` 的時刻 `k`（`k < 視窗結束 - 4`），回復時間定義為 `(k - 視窗起點) * 10 ms`。",
        "",
        "| 類別 | 0.55 秒內（含）達到次數/總次數 | 超過 0.55 秒才達到次數/總次數 | 整個視窗都沒達到次數/總次數 | 有達到事件平均回復時間 (ms) |",
        "|---|---|---|---|---|",
    ]
    for g in summary_groups:
        mean_str = (
            "N/A"
            if math.isnan(g["rec_ms_mean_recovered_only"])
            else f"{g['rec_ms_mean_recovered_only']:.0f}"
        )
        lines.append(
            f"| {g['group']} | {g['within_over_total']} | {g['after_over_total']} | "
            f"{g['never_over_total']} | {mean_str} |"
        )

    lines += [
        "",
        "## 2. 無換載時加減速本身的最大誤差",
        "",
        f"- 排除每次換載的 `[s, e + {EXCLUDE_POST_POINTS} 點)` 後，計算剩餘時段之 `max(|err_clean|)`：",
        "",
        "| 換載持續區間 | 種子 | 換載次數 | 保留樣本數 / 總樣本數 | 最大 \\|err_clean\\| (rad) |",
        "|---|---|---|---|---|",
    ]
    for r in non_load_rows:
        lines.append(
            f"| {r['case']} | {r['seed']} | {r['n_spikes']} | "
            f"{r['kept_points']} / {r['total_points']} | {r['max_abs_err_rad']:.4f} |"
        )
    lines.append(
        f"| **三回合總最大** | — | — | — | **{overall_non_load_max:.4f}** |"
    )

    lines += [
        "",
        "## 3. 逐事件明細（共 20 列，同步存於 `post_recovery.csv`）",
        "",
        "| 事件序 | 區間 | 種子 | 類型 | 視窗 (s) | 峰值 \\|err_clean\\| (rad) | 0.55s 內達到 | 全視窗有達到 | 回復時間 (ms) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in event_rows:
        rec_str = (
            "未達到"
            if math.isnan(float(r["recovery_ms"]))
            else f"{float(r['recovery_ms']):.0f}"
        )
        lines.append(
            f"| {r['event_id']} | {r['case']} | {r['seed']} | {r['event_label']} | "
            f"{r['start_s']:.2f}–{r['end_s']:.2f} ({r['window_s']:.2f}) | "
            f"{r['peak_abs_err_rad']:.4f} | {r['recovered_within_0p55s']} | "
            f"{r['recovered_0p01']} | {rec_str} |"
        )

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="exp009 事後補充分析（不改動既有結果）")
    ap.add_argument("--out", default="results/exp009", help="輸出資料夾")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    event_rows, summary_groups, non_load_rows, overall_non_load_max = run_post_analysis()

    csv_path = os.path.join(args.out, "post_recovery.csv")
    md_path = os.path.join(args.out, "post_summary.md")
    _write_csv(csv_path, event_rows)

    summary_md = _format_summary_md(
        event_rows, summary_groups, non_load_rows, overall_non_load_max
    )
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(summary_md + "\n")

    print(summary_md)


if __name__ == "__main__":
    main()
