"""exp004: 三段式保護策略模組消融實驗 (Ablation Study)

在與 exp001 相同的合成資料設定下，比較完整 three_stage 與四種消融變體：
  1. static                 單點電流殘差門檻（基準對照）
  2. three_stage (full)     完整策略（多特徵 + 遲滯確認/冷卻 + 兩級預警停機 + 硬性限值直通）
  3. no_hysteresis          移除遲滯確認（confirm=1, release=1；保留多特徵與兩級門檻）
  4. single_rms             只用單一特徵 rms_resid（保留遲滯確認與兩級門檻）
  5. single_err_rate        只用單一特徵 err_rate（保留遲滯確認與兩級門檻）
  6. no_warn_tier           拿掉降載預警層（保留多特徵與遲滯確認，確認後直接停機）

所有變體皆於獨立調參集上選出最佳參數，再於測試集評估誤停機、漏報率、延遲與總代價貢獻。

用法：
  python src/exp004.py
  python src/exp004.py --quick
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


def simulate_variant(
    run: dict,
    variant: str,
    warn_thr: dict[str, float],
    static_thr: float,
    confirm: int = 10,
    release: int = 30,
    stop_mult: float = 2.0,
) -> tuple[int | None, int | None]:
    """執行指定消融變體，回傳 (首次 WARN 時間, 首次 STOP 時間)。"""
    if variant == "static":
        return sim.simulate(run, "static", warn_thr, static_thr)

    cur = run["current"]
    f = sim.features(run)

    if variant == "single_rms":
        feat_keys = ["rms_resid"]
    elif variant == "single_err_rate":
        feat_keys = ["err_rate"]
    else:
        feat_keys = ["rms_resid", "err_rate"]

    over_warn = np.zeros(len(f["rms_resid"]), dtype=bool)
    over_stop = np.zeros_like(over_warn)
    for k in feat_keys:
        over_warn |= f[k] > warn_thr[k]
        over_stop |= f[k] > warn_thr[k] * stop_mult

    eff_confirm = 1 if variant == "no_hysteresis" else confirm
    eff_release = 1 if variant == "no_hysteresis" else release

    state, n_warn, n_stop, n_ok = 0, 0, 0, 0
    t_warn: int | None = None
    for i in range(len(over_warn)):
        t = i + sim.W - 1
        if abs(cur[t]) > sim.I_HARD:
            return t_warn, t

        n_warn = n_warn + 1 if over_warn[i] else 0
        n_stop = n_stop + 1 if over_stop[i] else 0

        if variant == "no_warn_tier":
            # 拿掉降載預警層：只要特徵超過門檻並通過遲滯確認，即直接停機
            if n_warn >= eff_confirm:
                return None, t
            continue

        if n_stop >= eff_confirm:
            return t_warn, t
        if state == 0 and n_warn >= eff_confirm:
            state, t_warn = 1, (t if t_warn is None else t_warn)
        elif state == 1:
            n_ok = n_ok + 1 if not over_warn[i] else 0
            if n_ok >= eff_release:
                state, n_ok = 0, 0

    return t_warn, None


def evaluate_variant(
    variant: str,
    runs: list[dict],
    warn_thr: dict[str, float],
    static_thr: float,
    confirm: int = 10,
) -> dict:
    """使用與 sim.evaluate 完全一致的指標定義評估各消融變體。"""
    false_stop = false_warn = missed = detected = preempted = 0
    delays: list[float] = []
    n_normal = sum(r["kind"] == "normal" for r in runs)
    n_fault = len(runs) - n_normal

    for run in runs:
        tw, ts = simulate_variant(run, variant, warn_thr, static_thr, confirm=confirm)
        if run["kind"] == "normal":
            false_stop += int(ts is not None)
            false_warn += int(tw is not None and ts is None)
            continue
        on = run["onset"]
        if ts is not None and ts < on:
            false_stop += 1
            preempted += 1
            continue
        if tw is not None and tw < on:
            false_warn += 1
            tw = None
        first = min([x for x in (tw, ts) if x is not None], default=None)
        if first is not None and first <= run["deadline"]:
            detected += 1
            delays.append((first - on) / sim.FS * 1000)
        else:
            missed += 1

    evaluated = max(n_fault - preempted, 1)
    cost = sim.COST_MISS * missed + sim.COST_FALSE_STOP * false_stop + sim.COST_FALSE_WARN * false_warn
    return {
        "variant": variant,
        "false_stop": false_stop,
        "false_warn": false_warn,
        "preempted": preempted,
        "detect_rate": detected / evaluated,
        "miss_rate": missed / evaluated,
        "delay_ms_mean": float(np.mean(delays)) if delays else float("nan"),
        "total_cost": cost,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="exp004: 三段式策略模組消融實驗")
    ap.add_argument("--quick", action="store_true", help="快速測試模式")
    ap.add_argument("--seed", type=int, default=0, help="亂數種子（預設 0）")
    ap.add_argument("--out", default="results/exp004", help="輸出資料夾")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    feats, static_thr = sim.collect_normal_features(rng, 20 if args.quick else 50)
    n = 40 if args.quick else 300
    tune = sim.make_set(rng, n // 2)
    test = sim.make_set(rng, n)

    grid_pct = [90, 95, 97, 99, 99.5]
    grid_confirm = [10, 40, 80, 110]

    variants = [
        ("static", False, False),
        ("three_stage", True, True),
        ("no_hysteresis", True, False),
        ("single_rms", True, True),
        ("single_err_rate", True, True),
        ("no_warn_tier", True, True),
    ]

    chosen: dict[str, tuple[float | None, int | None]] = {}
    for name, tune_pct, tune_confirm in variants:
        if not tune_pct:
            chosen[name] = (None, None)
            continue
        best = None
        for pct in grid_pct:
            for c in (grid_confirm if tune_confirm else [1]):
                r = evaluate_variant(name, tune, sim.thresholds_at(feats, pct), static_thr, confirm=c)
                if best is None or r["total_cost"] < best[0]:
                    best = (r["total_cost"], pct, c)
        assert best is not None
        chosen[name] = (best[1], best[2])

    raw_rows: list[dict] = []
    for name, _, _ in variants:
        pct, c = chosen[name]
        thr = sim.thresholds_at(feats, 99.5 if pct is None else pct)
        r = evaluate_variant(name, test, thr, static_thr, confirm=1 if c is None else c)
        r["chosen_pct"] = "-" if pct is None else pct
        r["chosen_confirm"] = "-" if c is None else c
        raw_rows.append(r)

    static_fs = raw_rows[0]["false_stop"]
    full_row = next(r for r in raw_rows if r["variant"] == "three_stage")

    rows: list[dict] = []
    for r in raw_rows:
        red = (1 - r["false_stop"] / static_fs) * 100 if static_fs else float("nan")
        rows.append({
            "variant": r["variant"],
            "chosen_pct": r["chosen_pct"],
            "chosen_confirm": r["chosen_confirm"],
            "false_stop": r["false_stop"],
            "false_stop_red_vs_static_pct": round(red, 1) if not np.isnan(red) else float("nan"),
            "delta_false_stop_vs_full": r["false_stop"] - full_row["false_stop"],
            "false_warn": r["false_warn"],
            "preempted": r["preempted"],
            "detect_rate": round(r["detect_rate"], 4),
            "miss_rate": round(r["miss_rate"], 4),
            "delay_ms_mean": round(r["delay_ms_mean"], 1) if not np.isnan(r["delay_ms_mean"]) else float("nan"),
            "total_cost": round(r["total_cost"], 1),
            "delta_cost_vs_full": round(r["total_cost"] - full_row["total_cost"], 1),
        })

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [
        f"# exp004 模組消融實驗結果（seed={args.seed}, quick={args.quick}）",
        "",
        f"測試集：正常 {n} 次、漸進退化 {int(n * 0.7)} 次、突發卡死 {int(n * 0.3)} 次；"
        f"static 門檻：{static_thr:.4f}。",
        "註：delta_false_stop / delta_cost 皆以完整 `three_stage` 為基準（正值代表移除該模組後的惡化量）。",
        "",
        "| 變體 | 選出參數 (pct, confirm) | 誤停機 | Δ誤停機 (vs full) | 誤預警 | 漏報率 | 平均延遲 ms | 總代價 | Δ總代價 (vs full) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        param_str = "-" if r["chosen_pct"] == "-" else f"pct={r['chosen_pct']}, c={r['chosen_confirm']}"
        delay_str = "-" if np.isnan(r["delay_ms_mean"]) else f"{r['delay_ms_mean']:.0f}"
        lines.append(
            f"| {r['variant']} | {param_str} | {r['false_stop']} | {r['delta_false_stop_vs_full']:+d} | "
            f"{r['false_warn']} | {r['miss_rate']:.3f} | {delay_str} | {r['total_cost']:.0f} | {r['delta_cost_vs_full']:+.0f} |"
        )

    summary = "\n".join(lines)
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
