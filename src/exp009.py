"""exp009: 閉迴路單軸伺服模擬器驗證（僅驗證模擬器行為，不比較保護策略）。

執行四項驗證並輸出結果至 results/exp009/：
  - V1 正常運轉：繪製命令、電流、轉速、追蹤誤差，並檢查三組合法換載時長下的暫態與回復
  - V2 降載效果：同一個 gradual 情境（同種子），比較一直 NORMAL 與 onset+1s 切 DERATE 的電流 RMS 殘差與追蹤誤差
  - V3 停機：severe 情境切 STOP 後，電流衰減至接近 0 的時間
  - V4 重現性：固定種子跑兩次，確認輸出完全一致

用法：
  python src/exp009.py
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import closed_loop as cl
except ImportError:
    from src import closed_loop as cl


def _eval_recovery_events(
    err_clean: np.ndarray,
    windows: list[tuple[int, int]],
    short_obs_s: float = 0.55,
) -> dict:
    """評估一組事件視窗 [t0, t1) 的暫態誤差峰值、末期誤差與回復統計（所有事件皆計入）。"""
    peaks: list[float] = []
    settled: list[float] = []
    rec_times_ms: list[float] = []
    unrecovered = 0
    unrecovered_short_obs = 0
    short_obs_steps = int(round(short_obs_s * cl.FS_OUT))

    for t0, t1 in windows:
        if t1 <= t0:
            unrecovered += 1
            unrecovered_short_obs += 1
            continue

        win_end = min(t0 + 35, t1)
        seg_abs = np.abs(err_clean[t0:win_end])
        pk_rel = int(np.argmax(seg_abs))
        pk_val = float(seg_abs[pk_rel])
        peaks.append(pk_val)

        tail_start = t0 + int(0.8 * (t1 - t0))
        if tail_start < t1:
            settled.append(float(np.mean(np.abs(err_clean[tail_start:t1]))))

        # 尋找峰值後回復到 <= max(0.01 rad, 0.20 * peak) 並穩定 50 ms（5 點）的時間
        thr = max(0.01, 0.20 * pk_val)
        rec_ms = float("nan")
        for k in range(t0 + pk_rel, max(t0 + pk_rel, t1 - 4)):
            if np.all(np.abs(err_clean[k:k + 5]) <= thr):
                rec_ms = (k - t0) / cl.FS_OUT * 1000.0
                break

        if math.isnan(rec_ms):
            unrecovered += 1
            if (t1 - t0) < short_obs_steps:
                unrecovered_short_obs += 1
        else:
            rec_times_ms.append(rec_ms)

    total = len(windows)
    return {
        "n_events": total,
        "recovered_count": len(rec_times_ms),
        "unrecovered_count": unrecovered,
        "unrecovered_over_total": f"{unrecovered}/{total}",
        "unrecovered_short_obs_lt_0p55s": unrecovered_short_obs,
        "err_peak_mean": float(np.mean(peaks)) if peaks else float("nan"),
        "err_settled_mean": float(np.mean(settled)) if settled else float("nan"),
        "recovery_ms_mean_recovered_only": (
            float(np.mean(rec_times_ms)) if rec_times_ms else float("nan")
        ),
    }


def _fmt_ms(val: float, na_text: str = "N/A（無回復事件）") -> str:
    """格式化平均回復時間（僅含回復事件）。"""
    return na_text if math.isnan(val) else f"{val:.0f}"


def verify_v1_normal(out_dir: str, seed: int = 1000) -> list[dict]:
    """V1：正常運轉驗證（含三組合法換載持續時間區間，夾取與放下分開統計）。"""
    rows: list[dict] = []
    primary_run = None

    for idx, (label, sp_range) in enumerate(cl.SPIKE_RANGES.items()):
        run = cl.run_episode(seed=seed + idx * 10, kind="normal", spike_range_s=sp_range)
        if idx == 0:
            primary_run = run

        mask_spike = run["load_torque"] > 1e-6
        resid_base = float(np.mean(np.abs(run["residual"][~mask_spike])))
        resid_spike = float(np.mean(run["residual"][mask_spike])) if np.any(mask_spike) else float("nan")

        intervals = sorted(run["spike_intervals"], key=lambda item: item[0])
        n_total_samples = len(run["err_clean"])
        pickup_windows = [(s, e) for s, e, _ in intervals]
        release_windows = [
            (e, intervals[i + 1][0] if i + 1 < len(intervals) else n_total_samples)
            for i, (_, e, _) in enumerate(intervals)
        ]

        for event_type, event_label, windows in [
            ("pickup", "夾取（負載施加）", pickup_windows),
            ("release", "放下（負載移除）", release_windows),
        ]:
            stats = _eval_recovery_events(run["err_clean"], windows)
            rows.append({
                "check": "V1_normal",
                "case": label,
                "event_type": event_type,
                "event_label": event_label,
                "n_spikes": len(intervals),
                "resid_base_abs_mean": resid_base,
                "resid_spike_mean": resid_spike,
                **stats,
            })

    # 繪製代表性正常運轉時序圖（0.3–1.0 s 基準）
    assert primary_run is not None
    t = primary_run["time"]
    fig, axes = plt.subplots(4, 1, figsize=(11, 9.5), sharex=True, dpi=150)

    for s, e, _ in primary_run["spike_intervals"]:
        for ax in axes:
            ax.axvspan(t[s], t[min(e, len(t) - 1)], color="tab:orange", alpha=0.16)

    axes[0].plot(t, primary_run["pos_cmd"], label="pos_cmd (rad)", lw=1.4)
    axes[0].plot(t, primary_run["pos"], "--", label="pos (rad)", lw=1.2)
    axes[0].set_ylabel("Position (rad)")
    axes[0].set_title("V1: Normal Closed-Loop Operation (shaded = legal load steps)")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, primary_run["vel_cmd"], label="vel_cmd (rad/s)", lw=1.4)
    axes[1].plot(t, primary_run["vel"], label="vel (rad/s)", lw=1.0, alpha=0.85)
    axes[1].set_ylabel("Speed (rad/s)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, primary_run["current"], label="current (A)", lw=1.0)
    axes[2].plot(t, primary_run["expected"], "--", label="expected (A)", lw=1.1)
    axes[2].set_ylabel("Current (A)")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(t, primary_run["err"], label="tracking_err = pos_cmd - pos (rad)", lw=1.0, color="tab:red")
    axes[3].axhline(0.0, color="black", lw=0.7, alpha=0.5)
    axes[3].set_ylabel("Tracking Err (rad)")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend(loc="upper right", fontsize=8)
    axes[3].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "v1_normal.png"))
    plt.close(fig)
    return rows


def _eval_v2_pair(seed: int) -> tuple[dict, dict, dict]:
    """對單一 gradual 種子成對比較一直 NORMAL 與 onset+1s 切 DERATE。"""
    run_norm = cl.run_episode(seed=seed, kind="gradual", policy=None)
    onset = run_norm["onset"]
    assert onset is not None
    t_derate = onset + int(1.0 * cl.FS_OUT)

    def derate_policy(k: int, _obs: dict, _env: cl.ClosedLoopEnv) -> str:
        return cl.DERATE if k >= t_derate else cl.NORMAL

    run_der = cl.run_episode(seed=seed, kind="gradual", policy=derate_policy)

    rms_res_n = float(np.sqrt(np.mean(run_norm["residual"][t_derate:] ** 2)))
    rms_res_d = float(np.sqrt(np.mean(run_der["residual"][t_derate:] ** 2)))
    rms_err_n = float(np.sqrt(np.mean(run_norm["err"][t_derate:] ** 2)))
    rms_err_d = float(np.sqrt(np.mean(run_der["err"][t_derate:] ** 2)))
    max_err_n = float(np.max(np.abs(run_norm["err"][t_derate:])))
    max_err_d = float(np.max(np.abs(run_der["err"][t_derate:])))

    metrics = {
        "seed": seed,
        "onset_s": onset / cl.FS_OUT,
        "t_derate_s": t_derate / cl.FS_OUT,
        "rms_resid_normal": rms_res_n,
        "rms_resid_derate": rms_res_d,
        "rms_resid_drop_pct": (rms_res_n - rms_res_d) / max(rms_res_n, 1e-12) * 100.0,
        "rms_err_normal": rms_err_n,
        "rms_err_derate": rms_err_d,
        "rms_err_drop_pct": (rms_err_n - rms_err_d) / max(rms_err_n, 1e-12) * 100.0,
        "max_err_normal": max_err_n,
        "max_err_derate": max_err_d,
        "max_err_drop_pct": (max_err_n - max_err_d) / max(max_err_n, 1e-12) * 100.0,
    }
    return metrics, run_norm, run_der


def verify_v2_derate(out_dir: str, seed: int = 1001) -> list[dict]:
    """V2：gradual 情境降載效果驗證（主要單一種子配對 + 5 種子一致性確認）。"""
    m0, run_norm, run_der = _eval_v2_pair(seed)
    rows = [{"case": f"single_seed_{seed}", **m0}]

    batch_seeds = [1001, 1011, 1012, 1013, 1014]
    batch = [_eval_v2_pair(s)[0] for s in batch_seeds]
    rows.append({
        "case": "mean_5_seeds",
        "seed": -1,
        "onset_s": float(np.mean([b["onset_s"] for b in batch])),
        "t_derate_s": float(np.mean([b["t_derate_s"] for b in batch])),
        "rms_resid_normal": float(np.mean([b["rms_resid_normal"] for b in batch])),
        "rms_resid_derate": float(np.mean([b["rms_resid_derate"] for b in batch])),
        "rms_resid_drop_pct": float(np.mean([b["rms_resid_drop_pct"] for b in batch])),
        "rms_err_normal": float(np.mean([b["rms_err_normal"] for b in batch])),
        "rms_err_derate": float(np.mean([b["rms_err_derate"] for b in batch])),
        "rms_err_drop_pct": float(np.mean([b["rms_err_drop_pct"] for b in batch])),
        "max_err_normal": float(np.mean([b["max_err_normal"] for b in batch])),
        "max_err_derate": float(np.mean([b["max_err_derate"] for b in batch])),
        "max_err_drop_pct": float(np.mean([b["max_err_drop_pct"] for b in batch])),
    })

    # 繪製單一種子配對比較圖
    t = run_norm["time"]
    t_on = m0["onset_s"]
    t_dr = m0["t_derate_s"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.8), sharex=True, dpi=150)

    axes[0].plot(t, run_norm["vel"], label="NORMAL vel", lw=1.1)
    axes[0].plot(t, run_der["vel"], label="DERATE (50%) vel", lw=1.1)
    axes[0].set_ylabel("Speed (rad/s)")
    axes[0].set_title(f"V2: Gradual Friction Fault — Always NORMAL vs DERATE at onset+1s (seed={seed})")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(t, run_norm["residual"], label="NORMAL residual", lw=1.0, alpha=0.85)
    axes[1].plot(t, run_der["residual"], label="DERATE residual", lw=1.0, alpha=0.85)
    axes[1].set_ylabel("Current Residual (A)")
    axes[1].legend(loc="upper left", fontsize=8)

    axes[2].plot(t, run_norm["err"], label="NORMAL tracking_err", lw=1.0, alpha=0.85)
    axes[2].plot(t, run_der["err"], label="DERATE tracking_err", lw=1.0, alpha=0.85)
    axes[2].set_ylabel("Tracking Err (rad)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper left", fontsize=8)

    for ax in axes:
        ax.axvline(t_on, color="tab:gray", ls="--", lw=1.1, label="onset")
        ax.axvline(t_dr, color="tab:purple", ls=":", lw=1.4, label="DERATE")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "v2_derate.png"))
    plt.close(fig)
    return rows


def verify_v3_stop(out_dir: str, seed: int = 1002) -> dict:
    """V3：severe 情境切 STOP 後之電流衰減時間驗證。"""
    probe = cl.ClosedLoopEnv()
    probe.reset(seed=seed, kind="severe")
    assert probe.onset is not None and probe.deadline is not None
    onset = probe.onset
    t_stop = probe.deadline

    def stop_policy(k: int, _obs: dict, _env: cl.ClosedLoopEnv) -> str:
        return cl.STOP if k >= t_stop else cl.NORMAL

    run = cl.run_episode(seed=seed, kind="severe", policy=stop_policy)
    cur_sim = run["cur_sim_trace"]
    stop_sim_idx = t_stop * cl.SUBSTEPS
    onset_sim_idx = onset * cl.SUBSTEPS

    peak_before_stop = float(np.max(np.abs(cur_sim[onset_sim_idx:stop_sim_idx])))

    def first_below_ms(arr: np.ndarray, start: int, thr: float, fs: int) -> float:
        post = np.abs(arr[start:])
        hits = np.flatnonzero(post <= thr)
        if len(hits) == 0:
            return float("nan")
        return float((int(hits[0]) + 1) / fs * 1000.0)

    t_010_sim = first_below_ms(cur_sim, stop_sim_idx, 0.10, cl.FS_SIM)
    t_005_sim = first_below_ms(cur_sim, stop_sim_idx, 0.05, cl.FS_SIM)
    t_010_out = first_below_ms(run["current_clean"], t_stop, 0.10, cl.FS_OUT)
    post_mean_abs = float(np.mean(np.abs(run["current_clean"][min(t_stop + 10, cl.N - 1):])))

    # 繪製停機瞬態放大圖
    t = run["time"]
    t_on_s = onset / cl.FS_OUT
    t_st_s = t_stop / cl.FS_OUT
    mask = (t >= max(0.0, t_on_s - 0.3)) & (t <= min(cl.DUR, t_st_s + 0.4))

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.5), sharex=True, dpi=150)
    axes[0].plot(t[mask], run["vel"][mask], label="vel (rad/s)", lw=1.2)
    axes[0].plot(t[mask], run["vel_cmd"][mask], "--", label="vel_cmd (rad/s)", lw=1.1)
    axes[0].set_ylabel("Speed (rad/s)")
    axes[0].set_title(f"V3: Severe Jam Shutdown Transient (seed={seed}, STOP at deadline={t_st_s:.2f}s)")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(t[mask], run["current_clean"][mask], label="current_clean (A)", lw=1.4)
    axes[1].plot(t[mask], run["current"][mask], ":", label="current_meas (A)", lw=1.0)
    axes[1].axhline(0.0, color="black", lw=0.7, alpha=0.5)
    axes[1].set_ylabel("Current (A)")
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(t[mask], run["err"][mask], label="tracking_err (rad)", lw=1.2, color="tab:red")
    axes[2].set_ylabel("Tracking Err (rad)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper left", fontsize=8)

    for ax in axes:
        ax.axvline(t_on_s, color="tab:orange", ls="--", lw=1.2, label="onset")
        ax.axvline(t_st_s, color="tab:red", ls="-.", lw=1.3, label="STOP")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "v3_stop.png"))
    plt.close(fig)

    return {
        "seed": seed,
        "onset_s": t_on_s,
        "stop_s": t_st_s,
        "peak_current_before_stop_A": peak_before_stop,
        "decay_to_0p10A_2kHz_ms": t_010_sim,
        "decay_to_0p05A_2kHz_ms": t_005_sim,
        "decay_to_0p10A_100Hz_ms": t_010_out,
        "post_stop_clean_abs_mean_A": post_mean_abs,
    }


def verify_v4_reproducibility(seed: int = 1003) -> dict:
    """V4：固定種子跑兩次（涵蓋 NORMAL / DERATE / STOP 切換），確認輸出完全相同。"""

    def mixed_policy(k: int, _obs: dict, env: cl.ClosedLoopEnv) -> str:
        assert env.onset is not None
        if k >= env.onset + 250:
            return cl.STOP
        if k >= env.onset + 100:
            return cl.DERATE
        return cl.NORMAL

    run_a = cl.run_episode(seed=seed, kind="gradual", policy=mixed_policy)
    run_b = cl.run_episode(seed=seed, kind="gradual", policy=mixed_policy)

    array_keys = [
        "time", "pos_cmd", "vel_cmd", "acc_cmd", "pos", "vel",
        "current", "current_clean", "expected", "residual",
        "err", "err_clean", "load_torque", "cur_sim_trace",
    ]
    max_diff = 0.0
    exact_arrays = True
    for k in array_keys:
        diff = float(np.max(np.abs(run_a[k] - run_b[k])))
        max_diff = max(max_diff, diff)
        if not np.array_equal(run_a[k], run_b[k]):
            exact_arrays = False

    exact_meta = (
        run_a["actions"] == run_b["actions"]
        and run_a["onset"] == run_b["onset"]
        and run_a["deadline"] == run_b["deadline"]
        and run_a["spike_intervals"] == run_b["spike_intervals"]
    )
    return {
        "seed": seed,
        "exact_arrays": exact_arrays,
        "exact_meta": exact_meta,
        "exact_match": bool(exact_arrays and exact_meta),
        "max_abs_diff": max_diff,
    }


def _write_csv(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="exp009: 閉迴路機電動態模擬器驗證")
    ap.add_argument("--out", default="results/exp009", help="輸出資料夾")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    v1_rows = verify_v1_normal(args.out)
    v2_rows = verify_v2_derate(args.out)
    v3_res = verify_v3_stop(args.out)
    v4_res = verify_v4_reproducibility()

    _write_csv(os.path.join(args.out, "v1_normal.csv"), v1_rows)
    _write_csv(os.path.join(args.out, "v2_derate.csv"), v2_rows)
    _write_csv(os.path.join(args.out, "v3_stop.csv"), [v3_res])
    _write_csv(os.path.join(args.out, "v4_repro.csv"), [v4_res])

    # 彙總成單一 results.csv 方便查閱
    summary_rows = [
        {
            "check": "V1_normal",
            "metric": f"{r['case']}_{r['event_type']}",
            "value": (
                f"resid_spike={r['resid_spike_mean']:.3f}A, "
                f"unrec={r['unrecovered_over_total']} "
                f"(short_obs<0.55s={r['unrecovered_short_obs_lt_0p55s']}), "
                f"err_peak={r['err_peak_mean']:.4f}rad, "
                f"rec_recovered_only={_fmt_ms(r['recovery_ms_mean_recovered_only'], 'N/A')}ms"
                if not math.isnan(r["recovery_ms_mean_recovered_only"])
                else f"resid_spike={r['resid_spike_mean']:.3f}A, "
                     f"unrec={r['unrecovered_over_total']} "
                     f"(short_obs<0.55s={r['unrecovered_short_obs_lt_0p55s']}), "
                     f"err_peak={r['err_peak_mean']:.4f}rad, "
                     f"rec_recovered_only=N/A(0_recovered)"
            ),
        }
        for r in v1_rows
    ] + [
        {"check": "V2_derate", "metric": r["case"], "value": f"resid_drop={r['rms_resid_drop_pct']:.1f}%, err_drop={r['rms_err_drop_pct']:.1f}%"}
        for r in v2_rows
    ] + [
        {"check": "V3_stop", "metric": f"seed_{v3_res['seed']}", "value": f"peak={v3_res['peak_current_before_stop_A']:.2f}A, t_0.1A={v3_res['decay_to_0p10A_2kHz_ms']:.1f}ms, t_0.05A={v3_res['decay_to_0p05A_2kHz_ms']:.1f}ms"},
        {"check": "V4_repro", "metric": f"seed_{v4_res['seed']}", "value": f"exact_match={v4_res['exact_match']}, max_abs_diff={v4_res['max_abs_diff']:.1e}"},
    ]
    _write_csv(os.path.join(args.out, "results.csv"), summary_rows)

    # 依換載持續區間整理 V1 殘差（每個區間僅列一筆）與回復統計（夾取／放下分開）
    seen_cases: set[str] = set()
    v1_resid_rows: list[dict] = []
    for r in v1_rows:
        if r["case"] not in seen_cases:
            seen_cases.add(r["case"])
            v1_resid_rows.append(r)

    lines = [
        "# exp009 閉迴路單軸伺服模擬器驗證結果",
        "",
        "## V1：正常運轉與合法換載（階梯負載）",
        "",
        "### V1a：電流殘差（依換載持續區間）",
        "",
        "| 換載持續區間 | 階梯次數 | 非換載 \\|殘差\\| 平均 (A) | 換載期間殘差平均 (A) |",
        "|---|---|---|---|",
    ]
    for r in v1_resid_rows:
        lines.append(
            f"| {r['case']} | {r['n_spikes']} | {r['resid_base_abs_mean']:.4f} | "
            f"{r['resid_spike_mean']:.4f} |"
        )

    lines += [
        "",
        "### V1b：暫態追蹤誤差與回復統計（夾取與放下分開統計，每個事件皆計入）",
        "",
        "| 換載持續區間 | 事件類型 | 沒回復次數/總次數 | 沒回復中觀察時間 < 0.55 s 次數 | 暫態誤差峰值平均 (rad) | 區段末期誤差平均 (rad) | 平均回復時間（只含有回復的事件, ms） |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in v1_rows:
        lines.append(
            f"| {r['case']} | {r['event_label']} | {r['unrecovered_over_total']} | "
            f"{r['unrecovered_short_obs_lt_0p55s']} | {r['err_peak_mean']:.4f} | "
            f"{r['err_settled_mean']:.4f} | {_fmt_ms(r['recovery_ms_mean_recovered_only'])} |"
        )
    lines.append("")
    lines.append(
        "> 註：所有事件（含未回復與觀察時間不足 0.55 s 者）皆計入「沒回復次數/總次數」；"
        "「平均回復時間」欄僅計算有成功回復的事件。"
    )

    lines += [
        "",
        "## V2：gradual 退化下之降載效果（onset 後 1 秒切 DERATE）",
        "",
        "| 測試項目 | NORMAL RMS 殘差 (A) | DERATE RMS 殘差 (A) | 殘差下降幅度 | NORMAL RMS 誤差 (rad) | DERATE RMS 誤差 (rad) | 誤差下降幅度 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in v2_rows:
        lines.append(
            f"| {r['case']} | {r['rms_resid_normal']:.4f} | {r['rms_resid_derate']:.4f} | "
            f"{r['rms_resid_drop_pct']:.1f}% | {r['rms_err_normal']:.4f} | "
            f"{r['rms_err_derate']:.4f} | {r['rms_err_drop_pct']:.1f}% |"
        )

    lines += [
        "",
        "## V3：severe 卡死後切 STOP 之電流衰減",
        "",
        "| 種子 | onset (s) | STOP (s) | STOP 前電流峰值 (A) | 降至 ≤0.10 A 時間 (2 kHz, ms) | 降至 ≤0.05 A 時間 (2 kHz, ms) | 降至 ≤0.10 A 時間 (100 Hz, ms) | STOP 後淨電流平均 (A) |",
        "|---|---|---|---|---|---|---|---|",
        (
            f"| {v3_res['seed']} | {v3_res['onset_s']:.2f} | {v3_res['stop_s']:.2f} | "
            f"{v3_res['peak_current_before_stop_A']:.2f} | {v3_res['decay_to_0p10A_2kHz_ms']:.1f} | "
            f"{v3_res['decay_to_0p05A_2kHz_ms']:.1f} | {v3_res['decay_to_0p10A_100Hz_ms']:.1f} | "
            f"{v3_res['post_stop_clean_abs_mean_A']:.5f} |"
        ),
        "",
        "## V4：固定種子重現性",
        "",
        f"- 種子：{v4_res['seed']}",
        f"- 陣列完全一致：`{v4_res['exact_arrays']}`；中繼資料完全一致：`{v4_res['exact_meta']}`",
        f"- `exact_match`：`{v4_res['exact_match']}`（`max_abs_diff = {v4_res['max_abs_diff']:.1e}`）",
        "",
        "圖表輸出：`v1_normal.png`、`v2_derate.png`、`v3_stop.png`。",
    ]

    summary = "\n".join(lines)
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
