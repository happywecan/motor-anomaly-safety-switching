"""exp006: 公平調參的基準線，以及加入趨勢判斷的三段式策略

策略：
  static        exp001 原本的單點門檻（僅供參照）
  static_tuned  單點門檻，門檻在調參集上以總代價最小選出
  three_stage   原本的三段式（門檻百分位與確認視窗數在調參集上選出）
  three_trend   三段式 + 趨勢條件：平滑殘差自本次超標期間高點回落超過 drop 比例時不累計

用法：python src/exp006.py [--quick]
"""
from __future__ import annotations

import argparse
import csv
import itertools
import os

import numpy as np

import exp002
import sim

SEEDS = range(100, 105)
SMOOTH = 50  # 0.5 秒
GRID_PCT = [90, 95, 97, 99, 99.5]
GRID_CONFIRM = [10, 40, 80, 110, 160, 220]
GRID_DROP = [0.05, 0.1, 0.2, 0.4]
GRID_STATIC = np.round(np.arange(0.25, 2.01, 0.05), 2)
STRATEGIES = ["static", "static_tuned", "three_stage", "three_trend"]


def prepare(run: dict) -> dict:
    """預先算好特徵與平滑殘差（皆只用當下與過去的資料）。"""
    f = sim.features(run)
    res = run["residual"]
    c = np.cumsum(np.concatenate([[0.0], res]))
    idx = np.arange(1, len(res) + 1)
    lo = np.maximum(idx - SMOOTH, 0)
    smooth = (c[idx] - c[lo]) / (idx - lo)
    hard = np.flatnonzero(np.abs(run["current"][sim.W - 1:]) > sim.I_HARD)
    return dict(run, f=f, smooth=smooth[sim.W - 1:], hard=int(hard[0]) if len(hard) else None)


def first_run(mask: np.ndarray, n: int):
    """第一個「連續 n 個 True」的結束位置；沒有則回傳 None。"""
    idx = np.arange(len(mask))
    last_false = np.maximum.accumulate(np.where(mask, -1, idx))
    hit = np.flatnonzero(idx - last_false >= n)
    return int(hit[0]) if len(hit) else None


def not_falling(over: np.ndarray, smooth: np.ndarray, drop: float) -> np.ndarray:
    """超標期間內，平滑殘差仍在本段高點的 (1-drop) 以上。"""
    out = np.zeros_like(over)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], over.astype(np.int8), [0]])))
    for s, e in zip(edges[::2], edges[1::2]):
        seg = smooth[s:e]
        out[s:e] = seg >= (1 - drop) * np.maximum.accumulate(seg)
    return out


def detect(run: dict, thr: dict, confirm: int, drop: float | None):
    """回傳 (首次 WARN 時間, 首次 STOP 時間)。drop=None 時等同 sim 的 three_stage。"""
    f = run["f"]
    over_w = (f["rms_resid"] > thr["rms_resid"]) | (f["err_rate"] > thr["err_rate"])
    over_s = (f["rms_resid"] > 2 * thr["rms_resid"]) | (f["err_rate"] > 2 * thr["err_rate"])
    if drop is not None:
        over_w = not_falling(over_w, run["smooth"], drop)
        over_s = over_s & over_w
    w, s, h = first_run(over_w, confirm), first_run(over_s, confirm), run["hard"]
    stop = min([x for x in (s, h) if x is not None], default=None)
    if stop is not None and w is not None and (w > stop or (w == stop and h == stop)):
        w = None
    off = sim.W - 1
    return (None if w is None else w + off), (None if stop is None else stop + off)


def static_detect(run: dict, thr: float):
    hit = np.flatnonzero(np.abs(run["residual"]) > thr)
    return None, (int(hit[0]) if len(hit) else None)


def score(runs: list[dict], fn) -> dict:
    """指標定義與 sim.evaluate 相同。"""
    false_stop = false_warn = missed = detected = preempted = 0
    delays = []
    n_fault = sum(r["kind"] != "normal" for r in runs)
    for run in runs:
        tw, ts = fn(run)
        if run["kind"] == "normal":
            false_stop += ts is not None
            false_warn += tw is not None and ts is None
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
    return {
        "false_stop": int(false_stop),
        "miss_rate": missed / max(n_fault - preempted, 1),
        "preempted": preempted,
        "delay_ms": float(np.mean(delays)) if delays else float("nan"),
        "total_cost": float(sim.COST_MISS * missed + sim.COST_FALSE_STOP * false_stop
                            + sim.COST_FALSE_WARN * false_warn),
    }


def run_one(seed: int, spike: tuple, noise: float, quick: bool) -> dict:
    rng = np.random.default_rng(seed)
    n = 40 if quick else 300
    feats, static_thr = exp002.collect_normal_features_cfg(rng, 20 if quick else 50, spike, noise)
    tune = [prepare(r) for r in exp002.make_set_cfg(rng, n // 2, spike, noise)]
    test = [prepare(r) for r in exp002.make_set_cfg(rng, n, spike, noise)]
    thr = {p: sim.thresholds_at(feats, p) for p in GRID_PCT}

    # 向量化版本必須和 sim.simulate 一致
    for r in tune[:: max(len(tune) // 12, 1)]:
        assert detect(r, thr[95], 40, None) == sim.simulate(r, "three_stage", thr[95], static_thr, confirm=40)

    out = {"static": score(test, lambda r: static_detect(r, static_thr))}
    t = min(GRID_STATIC, key=lambda v: score(tune, lambda r: static_detect(r, v))["total_cost"])
    out["static_tuned"] = score(test, lambda r: static_detect(r, t)) | {"params": f"thr={t}"}
    for name, drops in [("three_stage", [None]), ("three_trend", GRID_DROP)]:
        p, c, d = min(itertools.product(GRID_PCT, GRID_CONFIRM, drops),
                      key=lambda g: score(tune, lambda r: detect(r, thr[g[0]], g[1], g[2]))["total_cost"])
        out[name] = score(test, lambda r: detect(r, thr[p], c, d)) | {
            "params": f"pct={p} confirm={c}" + ("" if d is None else f" drop={d}")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results/exp006")
    a = ap.parse_args()
    seeds = SEEDS[:1] if a.quick else SEEDS

    rows = []
    for (sl, spike), (nl, noise) in itertools.product(exp002.SPIKE_RANGES, exp002.NOISE_LEVELS):
        for seed in seeds:
            for name, m in run_one(seed, spike, noise, a.quick).items():
                rows.append({"spike": sl, "noise": nl, "seed": seed, "strategy": name,
                             "params": m.get("params", ""), **{k: v for k, v in m.items() if k != "params"}})
        print(f"done {sl} {nl}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [f"每列為 {len(seeds)} 個種子平均；測試集每種子正常 {40 if a.quick else 300} 次、"
             f"漸進退化 {28 if a.quick else 210} 次、突發卡死 {12 if a.quick else 90} 次。", "",
             "| 突波 | 雜訊 | 策略 | 誤停機 | 漏報率 | 漏報率範圍 | 偵測延遲 ms | 總代價 |",
             "|---|---|---|---|---|---|---|---|"]
    for (sl, _), (nl, _) in itertools.product(exp002.SPIKE_RANGES, exp002.NOISE_LEVELS):
        for name in STRATEGIES:
            g = [r for r in rows if (r["spike"], r["noise"], r["strategy"]) == (sl, nl, name)]
            avg = lambda k: float(np.mean([r[k] for r in g]))
            miss = [r["miss_rate"] for r in g]
            lines.append(f"| {sl} | {nl} | {name} | {avg('false_stop'):.0f} | {avg('miss_rate'):.3f} | "
                         f"{min(miss):.3f}–{max(miss):.3f} | {avg('delay_ms'):.0f} | {avg('total_cost'):.0f} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
