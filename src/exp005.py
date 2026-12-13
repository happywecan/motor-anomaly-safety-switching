"""exp005: 黑盒子單步異常分數切換對照實驗 (Isolation Forest vs 可解釋三段式)

在合成資料上加入 blackbox 策略：
  使用 scikit-learn IsolationForest 對滑動視窗特徵 [rms_resid, var_resid, err_rate]
  計算單步異常分數（僅在基線正常資料上標準化並擬合，於獨立調參集選出門檻），
  分數超過門檻即單步直接觸發停機（無遲滯確認與冷卻）。

除比較誤停機、漏報率、偵測延遲與總代價外，另於完整正常運轉軌跡上統計
「非鎖定狀態切換次數（震盪切換次數）」，量化單步黑盒子切換的抖動行為。

用法：
  python src/exp005.py
  python src/exp005.py --quick
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np
from sklearn.ensemble import IsolationForest

try:
    import sim
except ImportError:
    from src import sim


FEAT_KEYS = ["rms_resid", "var_resid", "err_rate"]


def run_feature_matrix(run: dict) -> np.ndarray:
    """萃取單次運轉的三維滑動視窗特徵矩陣，形狀 (T_win, 3)。"""
    f = sim.features(run)
    return np.column_stack([f[k] for k in FEAT_KEYS])


def fit_blackbox(
    rng: np.random.Generator,
    n_base: int,
    seed: int,
) -> tuple[dict[str, list[np.ndarray]], float, np.ndarray, np.ndarray, IsolationForest, np.ndarray]:
    """建立基線資料，並以正常樣本擬合標準化參數與 IsolationForest。"""
    feats: dict[str, list[np.ndarray]] = {k: [] for k in FEAT_KEYS}
    quiet: list[np.ndarray] = []
    mats: list[np.ndarray] = []

    for _ in range(n_base):
        run = sim.make_run(rng, "normal")
        f = sim.features(run)
        for k in FEAT_KEYS:
            feats[k].append(f[k])
        quiet.append(run["residual"][:50])
        mats.append(np.column_stack([f[k] for k in FEAT_KEYS]))

    qa = np.concatenate(quiet)
    static_thr = float(np.mean(np.abs(qa)) + 3 * np.std(qa))

    x_all = np.vstack(mats)
    mu = np.mean(x_all, axis=0)
    sd = np.where(np.std(x_all, axis=0) > 1e-12, np.std(x_all, axis=0), 1.0)
    x_norm = (x_all - mu) / sd

    # 抽樣最多 10,000 筆正常視窗步點擬合 IsolationForest，兼顧速度與重現性
    if len(x_norm) > 10_000:
        idx = rng.choice(len(x_norm), size=10_000, replace=False)
        x_fit = x_norm[idx]
    else:
        x_fit = x_norm

    model = IsolationForest(
        n_estimators=100,
        max_samples=min(256, len(x_fit)),
        contamination="auto",
        random_state=seed,
        n_jobs=1,
    )
    model.fit(x_fit)
    base_scores = -model.score_samples(x_norm)  # 越大代表越異常
    return feats, static_thr, mu, sd, model, base_scores


def bb_anomaly_scores(run: dict, mu: np.ndarray, sd: np.ndarray, model: IsolationForest) -> np.ndarray:
    """計算單次運轉每一步的 IsolationForest 異常分數（越大越異常）。"""
    x = (run_feature_matrix(run) - mu) / sd
    return -model.score_samples(x)


def simulate_blackbox(run: dict, bb_thr: float, mu: np.ndarray, sd: np.ndarray, model: IsolationForest) -> tuple[None, int | None]:
    """單步異常分數直接觸發停機，回傳 (None, 首次 STOP 時間)。"""
    scores = bb_anomaly_scores(run, mu, sd, model)
    hit = np.where(scores > bb_thr)[0]
    return None, (int(hit[0]) + sim.W - 1 if len(hit) else None)


def evaluate_blackbox(
    runs: list[dict],
    bb_thr: float,
    mu: np.ndarray,
    sd: np.ndarray,
    model: IsolationForest,
) -> dict:
    """依與 sim.evaluate 一致的規則評估 blackbox 策略。"""
    false_stop = missed = detected = preempted = 0
    delays: list[float] = []
    n_normal = sum(r["kind"] == "normal" for r in runs)
    n_fault = len(runs) - n_normal

    for run in runs:
        _, ts = simulate_blackbox(run, bb_thr, mu, sd, model)
        if run["kind"] == "normal":
            false_stop += int(ts is not None)
            continue
        on = run["onset"]
        if ts is not None and ts < on:
            false_stop += 1
            preempted += 1
            continue
        if ts is not None and ts <= run["deadline"]:
            detected += 1
            delays.append((ts - on) / sim.FS * 1000)
        else:
            missed += 1

    evaluated = max(n_fault - preempted, 1)
    cost = sim.COST_MISS * missed + sim.COST_FALSE_STOP * false_stop
    return {
        "strategy": "blackbox",
        "false_stop": false_stop,
        "false_warn": 0,
        "preempted": preempted,
        "detect_rate": detected / evaluated,
        "miss_rate": missed / evaluated,
        "delay_ms_mean": float(np.mean(delays)) if delays else float("nan"),
        "total_cost": cost,
    }


def count_state_switches_normal(
    normal_runs: list[dict],
    strategy: str,
    warn_thr: dict[str, float],
    static_thr: float,
    confirm: int = 10,
    release: int = 30,
    stop_mult: float = 2.0,
    bb_params: tuple[float, np.ndarray, np.ndarray, IsolationForest] | None = None,
) -> tuple[int, float, int]:
    """在正常運轉完整 20 秒軌跡上統計非鎖定狀態切換（震盪）次數。

    回傳：(總切換次數, 平均每次運轉切換次數, 單次運轉最大切換次數)。
    """
    counts: list[int] = []
    for run in normal_runs:
        if strategy == "static":
            seq = (np.abs(run["residual"]) > static_thr).astype(int)
            switches = int(np.sum(seq[1:] != seq[:-1]))
        elif strategy == "two_stage":
            f = sim.features(run)
            seq = ((f["rms_resid"] > warn_thr["rms_resid"]) | (f["err_rate"] > warn_thr["err_rate"])).astype(int)
            switches = int(np.sum(seq[1:] != seq[:-1]))
        elif strategy == "blackbox":
            assert bb_params is not None
            bb_thr, mu, sd, model = bb_params
            scores = bb_anomaly_scores(run, mu, sd, model)
            seq = (scores > bb_thr).astype(int)
            switches = int(np.sum(seq[1:] != seq[:-1]))
        else:
            # three_stage：沿整條軌跡推進狀態機（0正常 / 1預警 / 2停機），不提早 return，
            # 以統計實際可能發生的狀態切換次數（包含進入與解除）。
            f = sim.features(run)
            over_warn = (f["rms_resid"] > warn_thr["rms_resid"]) | (f["err_rate"] > warn_thr["err_rate"])
            over_stop = (
                (f["rms_resid"] > warn_thr["rms_resid"] * stop_mult)
                | (f["err_rate"] > warn_thr["err_rate"] * stop_mult)
            )
            cur = run["current"]
            state = 0
            n_warn = n_stop = n_ok = 0
            switches = 0
            for i in range(len(over_warn)):
                t = i + sim.W - 1
                prev = state
                n_warn = n_warn + 1 if over_warn[i] else 0
                n_stop = n_stop + 1 if over_stop[i] else 0
                if abs(cur[t]) > sim.I_HARD or n_stop >= confirm:
                    state = 2
                    n_ok = 0
                elif state == 0 and n_warn >= confirm:
                    state = 1
                    n_ok = 0
                elif state in (1, 2):
                    n_ok = n_ok + 1 if not over_warn[i] else 0
                    if n_ok >= release:
                        state = 0
                        n_ok = 0
                if state != prev:
                    switches += 1
        counts.append(switches)

    total = int(np.sum(counts))
    return total, float(np.mean(counts)), int(np.max(counts))


def main() -> None:
    ap = argparse.ArgumentParser(description="exp005: Isolation Forest 黑盒子對照實驗")
    ap.add_argument("--quick", action="store_true", help="快速測試模式")
    ap.add_argument("--seed", type=int, default=0, help="亂數種子（預設 0）")
    ap.add_argument("--out", default="results/exp005", help="輸出資料夾")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    n_base = 20 if args.quick else 50
    n = 40 if args.quick else 300

    feats, static_thr, mu, sd, model, base_scores = fit_blackbox(rng, n_base, args.seed)
    tune = sim.make_set(rng, n // 2)
    test = sim.make_set(rng, n)

    grid_pct = [90, 95, 97, 99, 99.5]
    grid_confirm = [10, 40, 80, 110]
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

    grid_bb_pct = [90, 95, 97, 99, 99.5, 99.9]
    best_bb = None
    for pct in grid_bb_pct:
        bb_thr = float(np.percentile(base_scores, pct))
        r = evaluate_blackbox(tune, bb_thr, mu, sd, model)
        if best_bb is None or r["total_cost"] < best_bb[0]:
            best_bb = (r["total_cost"], pct, bb_thr)
    assert best_bb is not None
    bb_pct, bb_thr = best_bb[1], best_bb[2]

    normal_test = [r for r in test if r["kind"] == "normal"]

    rows: list[dict] = []
    static_res = sim.evaluate("static", test, sim.thresholds_at(feats, 99.5), static_thr)
    sw_tot, sw_mean, sw_max = count_state_switches_normal(
        normal_test, "static", sim.thresholds_at(feats, 99.5), static_thr
    )
    rows.append({
        **static_res,
        "params": f"thr={static_thr:.4f}",
        "osc_total_normal": sw_tot,
        "osc_mean_per_run": round(sw_mean, 2),
        "osc_max_per_run": sw_max,
    })

    for strat in ["two_stage", "three_stage"]:
        pct, c = chosen[strat]
        thr = sim.thresholds_at(feats, pct)
        r = sim.evaluate(strat, test, thr, static_thr, confirm=c)
        sw_tot, sw_mean, sw_max = count_state_switches_normal(
            normal_test, strat, thr, static_thr, confirm=c
        )
        r["strategy"] = strat
        rows.append({
            **r,
            "params": f"pct={pct}, c={c}",
            "osc_total_normal": sw_tot,
            "osc_mean_per_run": round(sw_mean, 2),
            "osc_max_per_run": sw_max,
        })

    bb_res = evaluate_blackbox(test, bb_thr, mu, sd, model)
    sw_tot, sw_mean, sw_max = count_state_switches_normal(
        normal_test,
        "blackbox",
        sim.thresholds_at(feats, 99.5),
        static_thr,
        bb_params=(bb_thr, mu, sd, model),
    )
    rows.append({
        **bb_res,
        "params": f"iforest pct={bb_pct} (thr={bb_thr:.4f})",
        "osc_total_normal": sw_tot,
        "osc_mean_per_run": round(sw_mean, 2),
        "osc_max_per_run": sw_max,
    })

    base_fs = rows[0]["false_stop"]
    for r in rows:
        red = (1 - r["false_stop"] / base_fs) * 100 if base_fs else float("nan")
        r["false_stop_red_pct"] = round(red, 1) if not np.isnan(red) else float("nan")
        r["detect_rate"] = round(r["detect_rate"], 4)
        r["miss_rate"] = round(r["miss_rate"], 4)
        r["delay_ms_mean"] = round(r["delay_ms_mean"], 1) if not np.isnan(r["delay_ms_mean"]) else float("nan")
        r["total_cost"] = round(r["total_cost"], 1)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [
        f"# exp005 黑盒子 Isolation Forest 對照結果（seed={args.seed}, quick={args.quick}）",
        "",
        f"測試集：正常 {n} 次、漸進退化 {int(n * 0.7)} 次、突發卡死 {int(n * 0.3)} 次。",
        "「震盪切換次數」係於正常運轉完整 20 秒軌跡上，以非鎖定狀態機統計之狀態翻轉次數。",
        "",
        "| 策略 | 選出參數 | 誤停機 | 相對 static 減少 | 漏報率 | 平均延遲 ms | 總代價 | 正常運轉總震盪次數 (平均/最大) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        delay_str = "-" if np.isnan(r["delay_ms_mean"]) else f"{r['delay_ms_mean']:.0f}"
        red_str = "-" if np.isnan(r["false_stop_red_pct"]) else f"{r['false_stop_red_pct']:.0f}%"
        lines.append(
            f"| {r['strategy']} | {r['params']} | {r['false_stop']} | {red_str} | "
            f"{r['miss_rate']:.3f} | {delay_str} | {r['total_cost']:.0f} | "
            f"{r['osc_total_normal']} ({r['osc_mean_per_run']:.2f} / {r['osc_max_per_run']}) |"
        )

    summary = "\n".join(lines)
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
