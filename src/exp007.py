"""exp007: 讓每一次故障都被評分

舊評分（sim.evaluate / exp006）：故障前停機只記一次誤停機，該故障不列入漏報分母。
新評分：停機後暫停 R 秒重新啟動（最晚於故障發生時啟動），故障前每次停機各記一次誤停機，
之後的故障照常評分。

用法：python src/exp007.py [--quick]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os

import numpy as np

import exp002
import exp006 as e6
import sim

SEEDS = range(200, 205)
MODES = {"old": None, "new_1s": 1.0, "new_3s": 3.0}  # 值為重新啟動前的暫停秒數
OFF = sim.W - 1


def detector(run: dict, name: str, params: tuple):
    """回傳 fn(start)：從時間 start 起、狀態歸零後的首次 (WARN, STOP)。"""
    if name in ("static", "static_tuned"):
        hits = np.flatnonzero(np.abs(run["residual"]) > params[0])

        def fn(start):
            i = np.searchsorted(hits, start)
            return None, (int(hits[i]) if i < len(hits) else None)
        return fn

    thr, confirm, drop = params
    f = run["f"]
    over_w = (f["rms_resid"] > thr["rms_resid"]) | (f["err_rate"] > thr["err_rate"])
    over_s = (f["rms_resid"] > 2 * thr["rms_resid"]) | (f["err_rate"] > 2 * thr["err_rate"])
    if drop is not None:
        over_w = e6.not_falling(over_w, run["smooth"], drop)
        over_s = over_s & over_w
    hard = np.abs(run["current"][OFF:]) > sim.I_HARD

    def fn(start):
        i0 = max(start - OFF, 0)
        w = e6.first_run(over_w[i0:], confirm)
        s = e6.first_run(over_s[i0:], confirm)
        h = np.flatnonzero(hard[i0:])
        h = int(h[0]) if len(h) else None
        stop = min([x for x in (s, h) if x is not None], default=None)
        if stop is not None and w is not None and (w > stop or (w == stop and h == stop)):
            w = None
        base = i0 + OFF
        return (None if w is None else w + base), (None if stop is None else stop + base)
    return fn


def score(runs: list[dict], name: str, params: tuple, pause: float | None) -> dict:
    false_stop = false_warn = missed = evaluated = 0
    for run in runs:
        fn = detector(run, name, params)
        on = run["onset"]
        end = sim.N if on is None else on
        tw, ts = fn(0)
        events = 0
        if pause is not None:
            while ts is not None and ts < end:
                events += 1
                restart = ts + int(pause * sim.FS)
                if on is not None:
                    restart = min(restart, on)
                tw, ts = fn(restart)
        if on is None:
            if pause is None:
                events = int(ts is not None)
            false_stop += events
            false_warn += events == 0 and tw is not None
            continue
        false_stop += events
        if pause is None and ts is not None and ts < on:
            false_stop += 1          # 舊評分：不列入漏報分母
            continue
        evaluated += 1
        if tw is not None and tw < on:
            false_warn += 1
            tw = None
        first = min([x for x in (tw, ts) if x is not None], default=None)
        missed += not (first is not None and first <= run["deadline"])
    return {
        "false_stop": int(false_stop),
        "miss_rate": missed / max(evaluated, 1),
        "faults_scored": evaluated,
        "total_cost": float(sim.COST_MISS * missed + sim.COST_FALSE_STOP * false_stop
                            + sim.COST_FALSE_WARN * false_warn),
    }


def run_one(seed: int, spike: tuple, noise: float, quick: bool) -> list[dict]:
    rng = np.random.default_rng(seed)
    n = 40 if quick else 300
    feats, static_thr = exp002.collect_normal_features_cfg(rng, 20 if quick else 50, spike, noise)
    tune = [e6.prepare(r) for r in exp002.make_set_cfg(rng, n // 2, spike, noise)]
    test = [e6.prepare(r) for r in exp002.make_set_cfg(rng, n, spike, noise)]
    thr = {p: sim.thresholds_at(feats, p) for p in e6.GRID_PCT}

    # 舊評分必須和 exp006 的實作一致
    ref = e6.score(tune, lambda r: e6.detect(r, thr[95], 80, None))
    got = score(tune, "three_stage", (thr[95], 80, None), None)
    assert (ref["false_stop"], ref["total_cost"]) == (got["false_stop"], got["total_cost"])

    out = []
    for mode, pause in MODES.items():
        for name in e6.STRATEGIES:
            if name == "static":
                grid = [((static_thr,), f"thr={static_thr:.3f}")]
            elif name == "static_tuned":
                grid = [((v,), f"thr={v}") for v in e6.GRID_STATIC]
            else:
                drops = [None] if name == "three_stage" else e6.GRID_DROP
                grid = [((thr[p], c, d), f"pct={p} confirm={c} drop={d}")
                        for p, c, d in itertools.product(e6.GRID_PCT, e6.GRID_CONFIRM, drops)]
            best = grid[0] if len(grid) == 1 else min(
                grid, key=lambda g: score(tune, name, g[0], pause)["total_cost"])
            out.append({"mode": mode, "strategy": name, "params": best[1],
                        **score(test, name, best[0], pause)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/exp007")
    a = ap.parse_args()
    seeds = SEEDS[:1] if a.quick else SEEDS

    rows = []
    for (sl, spike), (nl, noise) in itertools.product(exp002.SPIKE_RANGES, exp002.NOISE_LEVELS):
        for seed in seeds:
            rows += [{"spike": sl, "noise": nl, "seed": seed, **m}
                     for m in run_one(seed, spike, noise, a.quick)]
        print(f"done {sl} {nl}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [f"每列為 {len(seeds)} 個種子平均。old = exp006 的評分；new_1s / new_3s = 停機後暫停 1 / 3 秒重啟。", "",
             "| 評分 | 突波 | 雜訊 | 策略 | 誤停機 | 漏報率 | 評分到的故障數 | 總代價 |",
             "|---|---|---|---|---|---|---|---|"]
    for mode in MODES:
        for (sl, _), (nl, _) in itertools.product(exp002.SPIKE_RANGES, exp002.NOISE_LEVELS):
            for name in e6.STRATEGIES:
                g = [r for r in rows if (r["mode"], r["spike"], r["noise"], r["strategy"]) == (mode, sl, nl, name)]
                avg = lambda k: float(np.mean([r[k] for r in g]))
                lines.append(f"| {mode} | {sl} | {nl} | {name} | {avg('false_stop'):.0f} | {avg('miss_rate'):.3f} | "
                             f"{avg('faults_scored'):.0f} | {avg('total_cost'):.0f} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
