"""exp002: 合法換載突波持續時間與電流雜訊敏感度檢驗

檢驗 exp001 中 three_stage 的優勢是否僅來自「合成突波比確認視窗短」。
將合法換載突波的持續時間設為可設定參數，掃描 {0.3-1.0, 0.5-2.0, 1.0-3.0} 秒，
並比較標準電流雜訊 (1x: 0.05) 與加倍電流雜訊 (2x: 0.10)，共 6 組條件。
每組條件皆切分互不重疊的基線集、獨立調參集與測試集。

用法：
  python src/exp002.py            # 完整實驗，輸出到 results/exp002/
  python src/exp002.py --quick    # 快速驗證模式
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np

try:
    import sim
except ImportError:
    from src import sim


SPIKE_RANGES = [
    ("0.3-1.0s", (0.3, 1.0)),
    ("0.5-2.0s", (0.5, 2.0)),
    ("1.0-3.0s", (1.0, 3.0)),
]

NOISE_LEVELS = [
    ("1x", sim.NOISE_I),
    ("2x", sim.NOISE_I * 2.0),
]


def make_run_cfg(
    rng: np.random.Generator,
    kind: str,
    spike_range_s: tuple[float, float] = (0.3, 1.0),
    noise_i: float = sim.NOISE_I,
) -> dict:
    """產生單次運轉時序資料，支援可設定之突波持續時間與電流雜訊標準差。"""
    speed, accel = sim.command_profile(rng)
    load = np.full(sim.N, sim.L0)
    min_len = int(round(spike_range_s[0] * sim.FS))
    max_len = int(round(spike_range_s[1] * sim.FS))

    for _ in range(int(rng.integers(2, 6))):
        ln = int(rng.integers(min_len, max_len))
        s = int(rng.integers(0, sim.N - ln))
        load[s:s + ln] += rng.uniform(0.3, 0.7) * np.hanning(ln)

    extra_i = np.zeros(sim.N)
    extra_e = np.zeros(sim.N)
    onset = deadline = None
    if kind != "normal":
        onset = int(rng.uniform(5, 15) * sim.FS)
        if kind == "gradual":
            ramp = int(4 * sim.FS)
            sev = np.clip((np.arange(sim.N) - onset) / ramp, 0, 1)
            extra_i = 0.8 * sev
            extra_e = 0.15 * sev
            deadline = onset + int(0.75 * ramp)
        else:
            extra_i[onset:] = 3.5
            extra_e[onset:] = 0.5
            deadline = onset + int(0.1 * sim.FS)

    current = sim.J * accel + sim.B * speed + load + extra_i + rng.normal(0, noise_i, sim.N)
    expected = sim.J * accel + sim.B * speed + sim.L0
    err = 0.05 * accel + extra_e + rng.normal(0, sim.NOISE_E, sim.N)
    return dict(
        current=current,
        residual=current - expected,
        err=err,
        onset=onset,
        deadline=deadline,
        kind=kind,
    )


def collect_normal_features_cfg(
    rng: np.random.Generator,
    n: int,
    spike_range_s: tuple[float, float],
    noise_i: float,
) -> tuple[dict[str, list[np.ndarray]], float]:
    """收集正常運轉基線特徵與安靜區間 static 門檻。"""
    feats: dict[str, list[np.ndarray]] = {k: [] for k in ["rms_resid", "var_resid", "err_rate"]}
    quiet = []
    for _ in range(n):
        run = make_run_cfg(rng, "normal", spike_range_s=spike_range_s, noise_i=noise_i)
        f = sim.features(run)
        for k in feats:
            feats[k].append(f[k])
        quiet.append(run["residual"][:50])
    qa = np.concatenate(quiet)
    static_thr = float(np.mean(np.abs(qa)) + 3 * np.std(qa))
    return feats, static_thr


def make_set_cfg(
    rng: np.random.Generator,
    n: int,
    spike_range_s: tuple[float, float],
    noise_i: float,
) -> list[dict]:
    """依與 sim.py 相同比例產生資料集（normal : gradual : severe = 1 : 0.7 : 0.3）。"""
    runs = [make_run_cfg(rng, "normal", spike_range_s, noise_i) for _ in range(n)]
    runs += [make_run_cfg(rng, "gradual", spike_range_s, noise_i) for _ in range(int(n * 0.7))]
    runs += [make_run_cfg(rng, "severe", spike_range_s, noise_i) for _ in range(int(n * 0.3))]
    return runs


def run_condition(
    rng: np.random.Generator,
    spike_label: str,
    spike_range_s: tuple[float, float],
    noise_label: str,
    noise_i: float,
    quick: bool,
) -> list[dict]:
    """針對單一 (突波長度, 雜訊強度) 條件執行基線、獨立調參與測試評估。"""
    n_base = 20 if quick else 50
    n_test = 40 if quick else 300

    feats, static_thr = collect_normal_features_cfg(rng, n_base, spike_range_s, noise_i)
    tune = make_set_cfg(rng, n_test // 2, spike_range_s, noise_i)
    test = make_set_cfg(rng, n_test, spike_range_s, noise_i)

    grid_pct = [90, 95, 97, 99, 99.5]
    # 納入較長確認視窗（最高 3.1 秒），檢驗突波拉長後調參器能否在不漏報下抑制誤停機
    grid_confirm = [10, 40, 80, 110, 160, 220, 310]

    chosen: dict[str, tuple[float, int]] = {}
    for strat in ["two_stage", "three_stage"]:
        best = None
        for pct in grid_pct:
            for c in (grid_confirm if strat == "three_stage" else [1]):
                r = sim.evaluate(strat, tune, sim.thresholds_at(feats, pct), static_thr, confirm=c)
                if best is None or r["total_cost"] < best[0]:
                    best = (r["total_cost"], pct, c)
        assert best is not None
        chosen[strat] = (best[1], best[2])

    cond_rows: list[dict] = []
    static_res = sim.evaluate("static", test, sim.thresholds_at(feats, 99.5), static_thr)
    base_fs = static_res["false_stop"]

    all_res = [("static", None, None, static_res)]
    for strat in ["two_stage", "three_stage"]:
        pct, c = chosen[strat]
        r = sim.evaluate(strat, test, sim.thresholds_at(feats, pct), static_thr, confirm=c)
        all_res.append((strat, pct, c, r))

    for strat, pct, c, r in all_res:
        red = (1 - r["false_stop"] / base_fs) * 100 if base_fs else float("nan")
        cond_rows.append({
            "spike_range": spike_label,
            "noise_level": noise_label,
            "noise_i": noise_i,
            "static_thr": round(static_thr, 4),
            "strategy": strat,
            "chosen_pct": pct if pct is not None else "-",
            "chosen_confirm": c if c is not None else "-",
            "false_stop": r["false_stop"],
            "false_stop_red_pct": round(red, 1) if not np.isnan(red) else float("nan"),
            "false_warn": r["false_warn"],
            "preempted": r["preempted"],
            "detect_rate": round(r["detect_rate"], 4),
            "miss_rate": round(r["miss_rate"], 4),
            "delay_ms_mean": round(r["delay_ms_mean"], 1) if not np.isnan(r["delay_ms_mean"]) else float("nan"),
            "total_cost": round(r["total_cost"], 1),
        })
    return cond_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="exp002: 突波持續時間與電流雜訊敏感度檢驗")
    ap.add_argument("--quick", action="store_true", help="快速測試模式（減少樣本數）")
    ap.add_argument("--seed", type=int, default=0, help="亂數種子（預設 0）")
    ap.add_argument("--out", default="results/exp002", help="輸出資料夾")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    n_test = 40 if args.quick else 300

    rows: list[dict] = []
    for noise_label, noise_i in NOISE_LEVELS:
        for spike_label, spike_range in SPIKE_RANGES:
            rows.extend(run_condition(rng, spike_label, spike_range, noise_label, noise_i, args.quick))

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [
        f"# exp002 敏感度檢驗結果（seed={args.seed}, quick={args.quick}）",
        "",
        f"每組條件測試集：正常 {n_test} 次、漸進退化 {int(n_test * 0.7)} 次、突發卡死 {int(n_test * 0.3)} 次；"
        f"代價：漏報 {sim.COST_MISS:g}、誤停機 {sim.COST_FALSE_STOP:g}、誤預警 {sim.COST_FALSE_WARN:g}。",
        "所有策略參數（pct, confirm）皆於各條件獨立之調參集以總代價最小選出。",
        "",
        "| 突波長度 | 雜訊 | 策略 | 選出參數 (pct, confirm) | 誤停機 | 相對 static 減少 | 誤預警 | 故障前停機 | 偵測率 | 漏報率 | 平均延遲 ms | 總代價 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        param_str = "-" if r["chosen_pct"] == "-" else f"pct={r['chosen_pct']}, c={r['chosen_confirm']}"
        delay_str = "-" if np.isnan(r["delay_ms_mean"]) else f"{r['delay_ms_mean']:.0f}"
        red_str = "-" if np.isnan(r["false_stop_red_pct"]) else f"{r['false_stop_red_pct']:.0f}%"
        lines.append(
            f"| {r['spike_range']} | {r['noise_level']} ({r['noise_i']:.2f}) | {r['strategy']} | "
            f"{param_str} | {r['false_stop']} | {red_str} | {r['false_warn']} | {r['preempted']} | "
            f"{r['detect_rate']:.3f} | {r['miss_rate']:.3f} | {delay_str} | {r['total_cost']:.0f} |"
        )

    summary = "\n".join(lines)
    summary_path = os.path.join(args.out, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
