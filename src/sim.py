"""exp001: 合成機電時序訊號上的保護切換策略比較 (toy model)

用簡化的馬達模型產生「運動命令、相電流、追蹤誤差」三條時序訊號，
包含正常加減速、合法換載突波（短暫，非故障），以及兩種故障：
  gradual  漸進退化（摩擦逐步增加，電流殘差與追蹤誤差緩慢上升）
  severe   突發卡死（電流瞬間超過硬性安全限值）

比較三種保護策略（研究計畫中的第四種「黑盒子模型切換」留待後續實驗）：
  static       單點電流殘差超過固定門檻 → 立即停機
  two_stage    滑動視窗特徵超過基線門檻 → 立即停機（無遲滯、無降載緩衝）
  three_stage  可解釋特徵門檻 + 連續視窗遲滯確認 + 降載預警/停機兩級 + 硬性限值直通

注意：這是合成資料，只用來先定下特徵、策略介面與評估指標。
下一步要換成 Paderborn 公開資料集的相電流與轉速訊號（見 AGENTS.md 任務 T2）。

用法：
  python src/sim.py            # 完整實驗，輸出到 results/exp001/
  python src/sim.py --quick
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

FS = 100          # 取樣 100 Hz
DUR = 20.0        # 每次運轉 20 秒
N = int(FS * DUR)
W = 20            # 滑動視窗 0.2 秒
I_HARD = 3.0      # 硬性電流限值
J, B, L0 = 0.4, 0.3, 0.5   # 慣量、阻尼、名目負載（任意單位）
NOISE_I, NOISE_E = 0.05, 0.02

COST_MISS, COST_FALSE_STOP, COST_FALSE_WARN = 100.0, 10.0, 1.0


def command_profile(rng):
    """反覆的梯形速度命令：加速、等速、減速、停留。"""
    speed = np.zeros(N)
    t = 0
    while t < N:
        acc_n = rng.integers(20, 50)
        cru_n = rng.integers(50, 150)
        dwell = rng.integers(20, 60)
        vmax = rng.uniform(0.6, 1.0)
        seg = np.concatenate([np.linspace(0, vmax, acc_n), np.full(cru_n, vmax),
                              np.linspace(vmax, 0, acc_n), np.zeros(dwell)])
        speed[t:t + len(seg)] = seg[: max(0, N - t)]
        t += len(seg)
    accel = np.gradient(speed) * FS
    return speed, accel


def make_run(rng, kind: str):
    """kind: normal / gradual / severe。回傳訊號與故障資訊。"""
    speed, accel = command_profile(rng)
    load = np.full(N, L0)
    # 合法換載突波：0.3–1.0 秒的短暫負載增加（夾取、放置工件）
    for _ in range(rng.integers(2, 6)):
        s = rng.integers(0, N - 100)
        ln = rng.integers(30, 100)
        load[s:s + ln] += rng.uniform(0.3, 0.7) * np.hanning(ln)
    extra_i = np.zeros(N)
    extra_e = np.zeros(N)
    onset = deadline = None
    if kind != "normal":
        onset = int(rng.uniform(5, 15) * FS)
        if kind == "gradual":
            ramp = int(4 * FS)
            sev = np.clip((np.arange(N) - onset) / ramp, 0, 1)
            extra_i = 0.8 * sev
            extra_e = 0.15 * sev
            deadline = onset + int(0.75 * ramp)        # 退化到 0.6 視為損壞臨界
        else:
            extra_i[onset:] = 3.5
            extra_e[onset:] = 0.5
            deadline = onset + int(0.1 * FS)           # 卡死後 0.1 秒內必須保護
    current = J * accel + B * speed + load + extra_i + rng.normal(0, NOISE_I, N)
    expected = J * accel + B * speed + L0               # 只知道命令與名目負載
    err = 0.05 * accel + extra_e + rng.normal(0, NOISE_E, N)
    return dict(current=current, residual=current - expected, err=err,
                onset=onset, deadline=deadline, kind=kind)


def features(run):
    r = sliding_window_view(run["residual"], W)
    e = sliding_window_view(np.abs(np.diff(run["err"], prepend=run["err"][0])), W)
    return {
        "rms_resid": np.sqrt(np.mean(r ** 2, axis=1)),
        "var_resid": np.var(r, axis=1),
        "err_rate": np.mean(e, axis=1),
    }  # 第 i 個值對應時間 i+W-1


def simulate(run, strategy, warn_thr, static_thr, confirm=10, release=30, stop_mult=2.0):
    """回傳 (首次 WARN 時間, 首次 STOP 時間)，沒有則為 None。"""
    cur = run["current"]
    if strategy == "static":
        hit = np.where(np.abs(run["residual"]) > static_thr)[0]
        return None, (int(hit[0]) if len(hit) else None)

    f = features(run)
    over_warn = np.zeros(len(f["rms_resid"]), dtype=bool)
    over_stop = np.zeros_like(over_warn)
    for k in ["rms_resid", "err_rate"]:     # 多特徵複合門檻（變異數只記錄不觸發）
        over_warn |= f[k] > warn_thr[k]
        over_stop |= f[k] > warn_thr[k] * stop_mult

    if strategy == "two_stage":
        hit = np.where(over_warn)[0]
        return None, (int(hit[0]) + W - 1 if len(hit) else None)

    # three_stage
    state, n_warn, n_stop, n_ok = 0, 0, 0, 0   # 0 正常 / 1 降載預警 / 2 停機
    t_warn = None
    for i in range(len(over_warn)):
        t = i + W - 1
        if abs(cur[t]) > I_HARD:                # 硬性安全直通：不經遲滯確認
            return t_warn, t
        n_warn = n_warn + 1 if over_warn[i] else 0
        n_stop = n_stop + 1 if over_stop[i] else 0
        if n_stop >= confirm:
            return t_warn, t
        if state == 0 and n_warn >= confirm:
            state, t_warn = 1, (t if t_warn is None else t_warn)
        elif state == 1:
            n_ok = n_ok + 1 if not over_warn[i] else 0
            if n_ok >= release:                 # 冷卻後才解除預警，避免抖動
                state, n_ok = 0, 0
    return t_warn, None


def evaluate(strategy, runs, warn_thr, static_thr, **kw):
    false_stop = false_warn = missed = detected = preempted = 0
    delays = []
    n_normal = sum(r["kind"] == "normal" for r in runs)
    n_fault = len(runs) - n_normal
    for run in runs:
        tw, ts = simulate(run, strategy, warn_thr, static_thr, **kw)
        if run["kind"] == "normal":
            false_stop += ts is not None
            false_warn += (tw is not None and ts is None)
            continue
        on = run["onset"]
        if ts is not None and ts < on:
            # 故障發生前就停機：算誤停機，這次故障沒有被「偵測」到，另外記錄
            false_stop += 1
            preempted += 1
            continue
        if tw is not None and tw < on:
            false_warn += 1
            tw = None   # 故障前的預警不算偵測
        first = min([x for x in (tw, ts) if x is not None], default=None)
        if first is not None and first <= run["deadline"]:
            detected += 1
            delays.append((first - on) / FS * 1000)
        else:
            missed += 1
    evaluated = max(n_fault - preempted, 1)
    cost = COST_MISS * missed + COST_FALSE_STOP * false_stop + COST_FALSE_WARN * false_warn
    return {
        "strategy": strategy,
        "false_stop": false_stop,
        "false_warn": false_warn,
        "preempted": preempted,
        "detect_rate": detected / evaluated,
        "miss_rate": missed / evaluated,
        "delay_ms_mean": float(np.mean(delays)) if delays else float("nan"),
        "total_cost": cost,
    }


def thresholds_at(feats, pct):
    return {k: float(np.percentile(np.concatenate(v), pct)) for k, v in feats.items()}


def collect_normal_features(rng, n):
    feats = {k: [] for k in ["rms_resid", "var_resid", "err_rate"]}
    quiet = []
    for _ in range(n):
        run = make_run(rng, "normal")
        f = features(run)
        for k in feats:
            feats[k].append(f[k])
        quiet.append(run["residual"][:50])
    qa = np.concatenate(quiet)
    static_thr = float(np.mean(np.abs(qa)) + 3 * np.std(qa))   # 傳統作法：安靜資料 平均+3σ
    return feats, static_thr


def make_set(rng, n):
    runs = [make_run(rng, "normal") for _ in range(n)]
    runs += [make_run(rng, "gradual") for _ in range(int(n * 0.7))]
    runs += [make_run(rng, "severe") for _ in range(int(n * 0.3))]
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/exp001")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    # 三組互不重疊的資料：基線建立 / 參數調整 / 最終測試（避免在測試集上調參）
    feats, static_thr = collect_normal_features(rng, 20 if a.quick else 50)
    n = 40 if a.quick else 300
    tune = make_set(rng, n // 2)
    test = make_set(rng, n)

    grid_pct = [90, 95, 97, 99, 99.5]
    grid_confirm = [10, 40, 80, 110]
    chosen = {}
    for strat in ["two_stage", "three_stage"]:
        best = None
        for pct in grid_pct:
            for c in (grid_confirm if strat == "three_stage" else [1]):
                r = evaluate(strat, tune, thresholds_at(feats, pct), static_thr, confirm=c)
                if best is None or r["total_cost"] < best[0]:
                    best = (r["total_cost"], pct, c)
        chosen[strat] = best[1:]

    rows = [evaluate("static", test, thresholds_at(feats, 99.5), static_thr)]
    for strat in ["two_stage", "three_stage"]:
        pct, c = chosen[strat]
        r = evaluate(strat, test, thresholds_at(feats, pct), static_thr, confirm=c)
        r["strategy"] = f"{strat} (pct={pct}, confirm={c})"
        rows.append(r)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    base = rows[0]["false_stop"]
    lines = [f"測試集：正常運轉 {n} 次、漸進退化 {int(n*0.7)} 次、突發卡死 {int(n*0.3)} 次；"
             f"代價：漏報 {COST_MISS:g}、誤停機 {COST_FALSE_STOP:g}、誤預警 {COST_FALSE_WARN:g}",
             "",
             "| 策略 | 誤停機次數 | 相對 static 減少 | 誤預警 | 故障前已停機 | 偵測率 | 漏報率 | 平均偵測延遲 ms | 總代價 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        red = (1 - r["false_stop"] / base) * 100 if base else float("nan")
        lines.append(f"| {r['strategy']} | {r['false_stop']} | {red:.0f}% | {r['false_warn']} | {r['preempted']} | "
                     f"{r['detect_rate']:.3f} | {r['miss_rate']:.3f} | {r['delay_ms_mean']:.0f} | {r['total_cost']:.0f} |")
    lines += ["", f"static 單點門檻（安靜資料 平均+3σ）：{static_thr:.4f}",
              "two_stage / three_stage 的門檻百分位與確認視窗數，是在獨立的調參集上以總代價最小選出。",
              "研究計畫的待驗證目標：誤停機相較 static 減少 40% 以上，且嚴重異常漏報率低於 5%。"]
    summary = "\n".join(lines)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
