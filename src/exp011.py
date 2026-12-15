"""exp011: 變負載與雜訊敏感度、模組消融、擴大網格權衡曲線及嚴重漏報診斷

不修改 src/closed_loop.py、src/sim.py 與 exp001–010；直接匯入 exp010 重用滑動視窗特徵、
new_1s 停機重啟、做法 A 降載產出代價、故障時已在 DERATE 計分與可解釋歸因規則。

內容包含：
  (a) 敏感度掃描：固定換載時間 0.5–2.0 s，掃描換載幅度倍率 {0.75, 1.0, 1.25} ×
      感測雜訊倍率 {1x, 2x}（noise_i / noise_vel / noise_pos 同時乘），共 6 組條件。
      透過 ClosedLoopEnv 子類別 ScaledClosedLoopEnv 在 _build_scenario 後等比例放大
      _load_100、_tau_load_sim 與 spike_intervals 振幅，不改變亂數抽取順序，並統計
      「正常或故障前由 I_hard 觸發的誤停機」件數。
  (b) 模組消融：於基準條件（幅度 1.0x、雜訊 1x）下，在三組換載時間（0.3–1.0 s、
      0.5–2.0 s、1.0–3.0 s）比較完整 three_stage 與 6 種消融變體：
      no_hysteresis（confirm=1 且 RELEASE=1）、only_rms_resid、only_var_resid、
      only_err_rate、no_var_resid、no_derate（等於 two_stage）。
  (c) 權衡曲線：輸出 (a) 各條件與策略調參集所有格點之每回合誤停機數、誤停機加誤預警率
      與 gradual／整體漏報率，繪製權衡曲線並標記選定點與測試集評估點。
  (d) 擴大網格與邊界檢核：three_stage / blackbox_hyst 百分位往 90 以下延伸、two_stage
      往 99.5 以上延伸、確認步數往 10 以下延伸，並輸出每個選定參數是否落於網格邊緣。
  (e) 診斷（--diagnose）：以 verify 區段 1000–1099 共 100 個 severe 回合（0.3–1.0 s）與
      exp010 典型參數，對照「onset 前全 NORMAL 不停機」檢驗嚴重漏報假說。

支援斷點續跑（--resume + config_hash 檢核）、--workers、--check-equiv、--quick、--diagnose。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import closed_loop as cl
    import exp010 as e10
except ImportError:
    from src import closed_loop as cl
    from src import exp010 as e10


# 保存未替換前之原始 ClosedLoopEnv，避免子類別參考或等價檢查受後續賦值影響
_ORIG_CLOSED_LOOP_ENV = cl.ClosedLoopEnv


class ScaledClosedLoopEnv(_ORIG_CLOSED_LOOP_ENV):
    """閉迴路環境子類別：在 _build_scenario 後等比例縮放合法換載幅度，不改變 rng 抽取順序。"""

    load_scale: float = 1.0

    def __init__(
        self,
        params: cl.PlantParams | None = None,
        load_scale: float | None = None,
    ) -> None:
        super().__init__(params=params)
        self._load_scale = float(type(self).load_scale if load_scale is None else load_scale)

    def _build_scenario(
        self,
        rng: np.random.Generator,
        kind: str,
        spike_range_s: tuple[float, float],
    ) -> None:
        super()._build_scenario(rng, kind, spike_range_s)
        scale = self._load_scale
        if scale != 1.0:
            self._load_100 = self._load_100 * scale
            self._tau_load_sim = self._tau_load_sim * scale
            self.spike_intervals = [
                (s, e, amp * scale) for (s, e, amp) in self.spike_intervals
            ]


# ---------------------------------------------------------------------------
# 實驗參數與擴大網格（控制總調參評估次數 <= 2000，10 workers < 3 小時）
# ---------------------------------------------------------------------------
OUTER_SEEDS = [0, 1, 2]                 # 正式外層重複 3 次（各條件共用同一組種子配對比較）
N_BASE = 30
N_TUNE = 60                             # 60 normal + 42 gradual + 18 severe = 120
N_TEST = 150                            # 150 normal + 105 gradual + 45 severe = 300

# 互不重疊種子區段（與 exp010 已用之 10000–10729, 20000–22919, 30000–35999 完全隔離）
BASE_RANGE = (10750, 10899)
TUNE_RANGE = (23000, 23599)
TEST_RANGE = (36000, 37499)
BASE_STRIDE = 50
TUNE_STRIDE = 200
TEST_STRIDE = 500

# (a) 敏感度設定
SENS_SPIKE_LABEL = "0.5-2.0s"
SENS_SPIKE_RANGE = cl.SPIKE_RANGES[SENS_SPIKE_LABEL]
LOAD_SCALES = (0.75, 1.0, 1.25)
NOISE_SCALES = (1.0, 2.0)

# (b) 消融設定
ABLATION_VARIANTS = [
    "three_stage",
    "no_hysteresis",
    "only_rms_resid",
    "only_var_resid",
    "only_err_rate",
    "no_var_resid",
    "no_derate",
]
CORE_MODULE_MAP = {
    "no_hysteresis": "遲滯確認與冷卻模組",
    "no_var_resid": "var_resid 特徵",
    "no_derate": "降載預警層 (DERATE)",
    "only_rms_resid": "var_resid + err_rate 輔助特徵",
}

# (d) 擴大網格（全體控制在 1,938 次調參評估 <= 2,000）
GRID_STATIC = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]
GRID_BB_PCT = [85, 90, 95, 99, 99.9]
GRID_BB_HYST_PCT = [80, 85, 90, 95]
GRID_BB_HYST_CONFIRM = [5, 10, 40, 80]
GRID_TWO_PCT = [95, 99, 99.5, 99.9]
GRID_THREE_PCT = [80, 85, 90, 97]
GRID_CONFIRM = [5, 10, 40, 80]

ALL_PCTS = sorted(set(GRID_THREE_PCT) | set(GRID_TWO_PCT))
ALL_BB_PCTS = sorted(set(GRID_BB_PCT) | set(GRID_BB_HYST_PCT))

_WORKER_STATE: dict = {}


def _apply_worker_env(load_scale: float, release_steps: int = 30) -> None:
    """在主行程與 spawn worker 中明確套用縮放環境與 RELEASE 常數。"""
    ScaledClosedLoopEnv.load_scale = float(load_scale)
    cl.ClosedLoopEnv = ScaledClosedLoopEnv
    e10.cl.ClosedLoopEnv = ScaledClosedLoopEnv
    e10.RELEASE = int(release_steps)


def make_scaled_params(noise_scale: float) -> cl.PlantParams:
    """依雜訊倍率同時縮放電流、轉速與位置量測雜訊標準差。"""
    base = cl.PlantParams()
    return cl.PlantParams(
        noise_i=base.noise_i * float(noise_scale),
        noise_vel=base.noise_vel * float(noise_scale),
        noise_pos=base.noise_pos * float(noise_scale),
    )


def _assert_seed_ranges(
    base_seeds: list[int],
    tune_seeds: list[int],
    test_seeds: list[int],
    quick: bool,
) -> None:
    """強制驗證種子落在指定區段內且與 exp010 已使用區段完全不重疊。"""
    assert len(set(base_seeds)) == len(base_seeds), "baseline 種子重複"
    assert len(set(tune_seeds)) == len(tune_seeds), "tune 種子重複"
    assert len(set(test_seeds)) == len(test_seeds), "test 種子重複"
    assert set(base_seeds).isdisjoint(tune_seeds), "baseline 與 tune 種子重疊"
    assert set(base_seeds).isdisjoint(test_seeds), "baseline 與 test 種子重疊"
    assert set(tune_seeds).isdisjoint(test_seeds), "tune 與 test 種子重疊"

    if quick:
        v_lo, v_hi = cl.SEED_RANGES["verify"]
        for s in base_seeds + tune_seeds + test_seeds:
            assert v_lo <= s <= v_hi, f"--quick 種子 {s} 超出 verify 區段 [{v_lo}, {v_hi}]"
    else:
        for s in base_seeds:
            assert BASE_RANGE[0] <= s <= BASE_RANGE[1], f"baseline 種子 {s} 超出 {BASE_RANGE}"
            assert not (10000 <= s <= 10729), f"baseline 種子 {s} 與 exp010 重疊"
        for s in tune_seeds:
            assert TUNE_RANGE[0] <= s <= TUNE_RANGE[1], f"tune 種子 {s} 超出 {TUNE_RANGE}"
            assert not (20000 <= s <= 22919), f"tune 種子 {s} 與 exp010 重疊"
        for s in test_seeds:
            assert TEST_RANGE[0] <= s <= TEST_RANGE[1], f"test 種子 {s} 超出 {TEST_RANGE}"
            assert not (30000 <= s <= 35999), f"test 種子 {s} 落在禁止重用之 exp010 測試區段 30000–35999"


def compute_config_hash(quick: bool) -> str:
    """計算實驗設定的不可變雜湊，用於 --resume 檢查是否可沿用既有 partial 結果。"""
    spec = {
        "exp": "exp011",
        "quick": bool(quick),
        "outer_seeds": [0] if quick else OUTER_SEEDS,
        "n_base": 10 if quick else N_BASE,
        "n_tune": 20 if quick else N_TUNE,
        "n_test": 20 if quick else N_TEST,
        "base_range": cl.SEED_RANGES["verify"] if quick else BASE_RANGE,
        "tune_range": cl.SEED_RANGES["verify"] if quick else TUNE_RANGE,
        "test_range": cl.SEED_RANGES["verify"] if quick else TEST_RANGE,
        "W": e10.W,
        "RELEASE": 30,
        "STOP_MULT": e10.STOP_MULT,
        "PAUSE_S": e10.PAUSE_S,
        "I_hard": cl.PlantParams().I_hard,
        "costs": [e10.COST_MISS, e10.COST_FALSE_STOP, e10.COST_FALSE_WARN, e10.COST_DERATE_PER_S],
        "sens_spike": SENS_SPIKE_LABEL,
        "load_scales": list(LOAD_SCALES),
        "noise_scales": list(NOISE_SCALES),
        "ablation_variants": ABLATION_VARIANTS,
        "ablation_spikes": list(cl.SPIKE_RANGES.keys()),
        "grids": {
            "static": GRID_STATIC,
            "bb": GRID_BB_PCT,
            "bb_hyst_pct": GRID_BB_HYST_PCT,
            "bb_hyst_c": GRID_BB_HYST_CONFIRM,
            "two_pct": GRID_TWO_PCT,
            "three_pct": GRID_THREE_PCT,
            "confirm": GRID_CONFIRM,
        },
    }
    raw = json.dumps(spec, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def build_baseline_exp011(
    base_seeds: list[int],
    spike_range_s: tuple[float, float],
    iforest_seed: int,
    params: cl.PlantParams,
    load_scale: float,
) -> dict:
    """重用 exp010.build_baseline 建立擴充百分位與 Isolation Forest 基線。"""
    _apply_worker_env(load_scale=load_scale, release_steps=30)
    prev_pct = e10.GRID_PCT
    prev_bb_pct = e10.GRID_BB_PCT
    try:
        e10.GRID_PCT = ALL_PCTS
        e10.GRID_BB_PCT = ALL_BB_PCTS
        return e10.build_baseline(
            base_seeds=base_seeds,
            spike_range_s=spike_range_s,
            iforest_seed=iforest_seed,
            params=params,
        )
    finally:
        e10.GRID_PCT = prev_pct
        e10.GRID_BB_PCT = prev_bb_pct


def _init_ref_worker_exp011(
    load_scale: float,
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
) -> None:
    """初始化產生名目參考軌跡的 spawn worker（明確設定 load_scale）。"""
    _apply_worker_env(load_scale=load_scale, release_steps=30)
    _WORKER_STATE.clear()
    _WORKER_STATE["spike_range_s"] = spike_range_s
    _WORKER_STATE["baseline"] = baseline
    _WORKER_STATE["params"] = params


def _make_one_ref_worker_exp011(task: tuple[int, str]) -> e10.EpisodeRef:
    seed, kind = task
    s = _WORKER_STATE
    return e10._build_episode_ref(
        seed=seed,
        kind=kind,
        spike_range_s=s["spike_range_s"],
        baseline=s["baseline"],
        params=s["params"],
    )


def make_episode_refs_exp011(
    seed_start: int,
    n_normal: int,
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
    load_scale: float,
    workers: int = 1,
) -> list[e10.EpisodeRef]:
    """產生正常、gradual (0.7x)、severe (0.3x) 名目參考軌跡（確保 worker 套用 load_scale）。"""
    _apply_worker_env(load_scale=load_scale, release_steps=30)
    n_grad = int(n_normal * 0.7)
    n_sev = int(n_normal * 0.3)
    tasks: list[tuple[int, str]] = []
    idx = 0
    for kind, count in [("normal", n_normal), ("gradual", n_grad), ("severe", n_sev)]:
        for _ in range(count):
            tasks.append((seed_start + idx, kind))
            idx += 1

    if workers > 1 and len(tasks) > 1:
        chunksize = max(1, math.ceil(len(tasks) / (workers * 2)))
        with mp.Pool(
            processes=workers,
            initializer=_init_ref_worker_exp011,
            initargs=(load_scale, spike_range_s, baseline, params),
        ) as pool:
            return pool.map(_make_one_ref_worker_exp011, tasks, chunksize=chunksize)

    return [
        e10._build_episode_ref(seed, kind, spike_range_s, baseline, params)
        for seed, kind in tasks
    ]


def _count_ihard_false_stops_from_trace(
    ref: e10.EpisodeRef,
    actions: list[str],
    spike_range_s: tuple[float, float],
    params: cl.PlantParams,
) -> int:
    """從動作軌跡統計「正常或故障前由 I_hard 觸發的誤停機」件數。"""
    env = cl.ClosedLoopEnv(params=params)
    env.reset(seed=ref.seed, kind=ref.kind, spike_range_s=spike_range_s)
    limit = cl.N if ref.onset is None else min(ref.onset, cl.N)
    cnt = 0
    for k in range(limit):
        act = actions[k]
        obs = env.step(act)
        if act != cl.STOP and abs(float(obs["current"])) > params.I_hard:
            cnt += 1
    return cnt


def _init_eval_worker_exp011(
    load_scale: float,
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
    tune_refs: list[e10.EpisodeRef],
    test_refs: list[e10.EpisodeRef],
) -> None:
    """初始化策略評估 spawn worker（明確設定 load_scale 與 ClosedLoopEnv）。"""
    _apply_worker_env(load_scale=load_scale, release_steps=30)
    _WORKER_STATE.clear()
    _WORKER_STATE["load_scale"] = float(load_scale)
    _WORKER_STATE["spike_range_s"] = spike_range_s
    _WORKER_STATE["baseline"] = baseline
    _WORKER_STATE["params"] = params
    _WORKER_STATE["datasets"] = {"tune": tune_refs, "test": test_refs}


def _eval_single_episode_exp011(
    ref: e10.EpisodeRef,
    sim_strategy: str,
    cfg: dict,
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
    collect_events: bool,
    count_ihard: bool,
    release_steps: int,
) -> tuple[dict, list[dict], int]:
    """評估單一回合，可同時計算 I_hard 誤停機件數。"""
    prev_rel = e10.RELEASE
    e10.RELEASE = int(release_steps)
    try:
        need_trace = count_ihard and (sim_strategy not in ("two_stage", "three_stage"))
        res, evs = e10.simulate_episode(
            ref=ref,
            strategy=sim_strategy,
            cfg=cfg,
            spike_range_s=spike_range_s,
            baseline=baseline,
            params=params,
            collect_events=collect_events,
            return_trace=need_trace,
        )
        ihard_fs = 0
        if count_ihard and res["false_stop"] > 0:
            if sim_strategy in ("two_stage", "three_stage"):
                ihard_fs = sum(
                    1
                    for ev in evs
                    if ev["trigger_source"] == "I_hard"
                    and ev["true_cause"] in ("normal_load_spike", "normal_motion_other")
                )
            else:
                actions = res.pop("actions")
                ihard_fs = _count_ihard_false_stops_from_trace(ref, actions, spike_range_s, params)
        else:
            res.pop("actions", None)
        return res, evs, ihard_fs
    finally:
        e10.RELEASE = prev_rel


def _eval_chunk_worker_exp011(
    task: tuple[str, str, dict, bool, bool, int, int, int],
) -> list[tuple[dict, list[dict], int]]:
    ds_name, sim_strategy, cfg, collect_events, count_ihard, release_steps, start_i, end_i = task
    s = _WORKER_STATE
    refs = s["datasets"][ds_name]
    out: list[tuple[dict, list[dict], int]] = []
    for i in range(start_i, end_i):
        out.append(
            _eval_single_episode_exp011(
                ref=refs[i],
                sim_strategy=sim_strategy,
                cfg=cfg,
                spike_range_s=s["spike_range_s"],
                baseline=s["baseline"],
                params=s["params"],
                collect_events=collect_events,
                count_ihard=count_ihard,
                release_steps=release_steps,
            )
        )
    return out


def _aggregate_episode_results(
    ep_results: list[tuple[dict, list[dict], int]],
    display_strategy: str,
    n_episodes: int,
    collect_events: bool,
) -> tuple[dict, list[dict]]:
    """彙整單策略評估結果（邏輯與指標口徑對齊 exp010.evaluate_strategy）。"""
    false_stop = 0
    false_stop_ihard = 0
    false_warn = 0
    started_in_derate_count = 0
    missed_grad = 0
    missed_sev = 0
    missed_tot = 0
    n_grad = 0
    n_sev = 0
    delays_all: list[float] = []
    delays_grad: list[float] = []
    delays_sev: list[float] = []
    unnec_derate_s_tot = 0.0
    post_derate_s_tot = 0.0
    derate_s_tot = 0.0
    derate_nom_tot = 0.0
    derate_act_tot = 0.0
    unnec_nom_tot = 0.0
    unnec_act_tot = 0.0
    post_nom_tot = 0.0
    post_act_tot = 0.0
    all_events: list[dict] = []

    for res, evs, ih_fs in ep_results:
        false_stop += res["false_stop"]
        false_stop_ihard += ih_fs
        false_warn += res["false_warn"]
        started_in_derate_count += res["started_in_derate"]
        missed_grad += res["missed_gradual"]
        missed_sev += res["missed_severe"]
        missed_tot += res["missed_total"]
        if res["kind"] == "gradual":
            n_grad += 1
            if not math.isnan(res["delay_ms"]):
                delays_grad.append(res["delay_ms"])
        elif res["kind"] == "severe":
            n_sev += 1
            if not math.isnan(res["delay_ms"]):
                delays_sev.append(res["delay_ms"])
        if not math.isnan(res["delay_ms"]):
            delays_all.append(res["delay_ms"])
        unnec_derate_s_tot += res["unnecessary_derate_s"]
        post_derate_s_tot += res["post_onset_derate_s"]
        derate_s_tot += res["derate_s"]
        derate_nom_tot += res["derate_nom_dist"]
        derate_act_tot += res["derate_act_dist"]
        unnec_nom_tot += res["unnecessary_derate_nom_dist"]
        unnec_act_tot += res["unnecessary_derate_act_dist"]
        post_nom_tot += res["post_onset_derate_nom_dist"]
        post_act_tot += res["post_onset_derate_act_dist"]
        if collect_events and evs:
            for e in evs:
                e["strategy"] = display_strategy
            all_events.extend(evs)

    n_fault = max(n_grad + n_sev, 1)
    n_ep = max(n_episodes, 1)
    dist_loss_rad = max(0.0, derate_nom_tot - derate_act_tot)
    unnec_dist_loss_rad = max(0.0, unnec_nom_tot - unnec_act_tot)
    post_dist_loss_rad = max(0.0, post_nom_tot - post_act_tot)
    dist_loss_pct = (dist_loss_rad / derate_nom_tot * 100.0) if derate_nom_tot > 1e-12 else 0.0

    base_cost = (
        e10.COST_MISS * missed_tot
        + e10.COST_FALSE_STOP * false_stop
        + e10.COST_FALSE_WARN * false_warn
    )
    unnec_derate_cost_1x = e10.COST_DERATE_PER_S * unnec_derate_s_tot
    total_cost_1x = base_cost + unnec_derate_cost_1x
    total_cost_0p5x = base_cost + (0.5 * e10.COST_DERATE_PER_S) * unnec_derate_s_tot
    total_cost_2x = base_cost + (2.0 * e10.COST_DERATE_PER_S) * unnec_derate_s_tot

    metrics = {
        "strategy": display_strategy,
        "n_episodes": n_episodes,
        "false_stop": false_stop,
        "false_stop_ihard": false_stop_ihard,
        "false_warn": false_warn,
        "false_stop_per_ep": false_stop / n_ep,
        "false_stop_plus_warn_per_ep": (false_stop + false_warn) / n_ep,
        "started_in_derate_count": started_in_derate_count,
        "miss_rate_severe": missed_sev / max(n_sev, 1),
        "miss_rate_gradual": missed_grad / max(n_grad, 1),
        "miss_rate_overall": missed_tot / n_fault,
        "delay_gradual_ms_mean": float(np.mean(delays_grad)) if delays_grad else float("nan"),
        "delay_gradual_ms_p95": float(np.percentile(delays_grad, 95)) if delays_grad else float("nan"),
        "delay_severe_ms_mean": float(np.mean(delays_sev)) if delays_sev else float("nan"),
        "delay_severe_ms_p95": float(np.percentile(delays_sev, 95)) if delays_sev else float("nan"),
        "delay_ms_mean": float(np.mean(delays_all)) if delays_all else float("nan"),
        "delay_ms_p95": float(np.percentile(delays_all, 95)) if delays_all else float("nan"),
        "unnecessary_derate_seconds": unnec_derate_s_tot,
        "unnecessary_derate_cost": unnec_derate_cost_1x,
        "post_onset_derate_seconds": post_derate_s_tot,
        "derate_seconds": derate_s_tot,
        "distance_loss_rad": dist_loss_rad,
        "unnecessary_distance_loss_rad": unnec_dist_loss_rad,
        "post_onset_distance_loss_rad": post_dist_loss_rad,
        "distance_loss_pct_during_derate": dist_loss_pct,
        "total_cost": total_cost_1x,
        "total_cost_derate_0p5x": total_cost_0p5x,
        "total_cost_derate_2x": total_cost_2x,
    }
    return metrics, all_events


def evaluate_strategy_exp011(
    refs: list[e10.EpisodeRef],
    display_strategy: str,
    sim_strategy: str,
    cfg: dict,
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
    load_scale: float,
    release_steps: int = 30,
    collect_events: bool = False,
    count_ihard: bool = False,
    pool: mp.pool.Pool | None = None,
    dataset_name: str = "tune",
    workers: int = 1,
) -> tuple[dict, list[dict]]:
    """在指定資料集上評估策略或消融變體。"""
    _apply_worker_env(load_scale=load_scale, release_steps=release_steps)
    if pool is not None and workers > 1 and len(refs) > 1:
        chunk = max(1, math.ceil(len(refs) / (workers * 2)))
        tasks = [
            (dataset_name, sim_strategy, cfg, collect_events, count_ihard, release_steps, i, min(i + chunk, len(refs)))
            for i in range(0, len(refs), chunk)
        ]
        chunk_outs = pool.map(_eval_chunk_worker_exp011, tasks)
        ep_results = [item for sub in chunk_outs for item in sub]
    else:
        ep_results = [
            _eval_single_episode_exp011(
                ref=ref,
                sim_strategy=sim_strategy,
                cfg=cfg,
                spike_range_s=spike_range_s,
                baseline=baseline,
                params=params,
                collect_events=collect_events,
                count_ihard=count_ihard,
                release_steps=release_steps,
            )
            for ref in refs
        ]
    return _aggregate_episode_results(ep_results, display_strategy, len(refs), collect_events)


def _make_masked_thresholds(
    raw_thr: dict[str, float],
    enabled_keys: tuple[str, ...],
) -> tuple[dict[str, float], dict[str, float]]:
    """依啟用特徵建立 warn_thr 與 stop_thr（停用特徵門檻設為 inf）。"""
    warn_thr = {
        k: (float(raw_thr[k]) if k in enabled_keys else math.inf)
        for k in e10.FEAT_KEYS
    }
    stop_thr = {
        k: (warn_thr[k] * e10.STOP_MULT if math.isfinite(warn_thr[k]) else math.inf)
        for k in e10.FEAT_KEYS
    }
    return warn_thr, stop_thr


def _variant_spec(variant: str) -> dict:
    """回傳策略或消融變體的模擬設定與調參格點。"""
    if variant == "static_tuned":
        return {"sim_strategy": "static_tuned", "release": 30, "enabled": e10.FEAT_KEYS}
    if variant == "blackbox":
        return {"sim_strategy": "blackbox", "release": 30, "enabled": e10.FEAT_KEYS}
    if variant == "blackbox_hyst":
        return {"sim_strategy": "blackbox_hyst", "release": 30, "enabled": e10.FEAT_KEYS}
    if variant in ("two_stage", "no_derate"):
        return {"sim_strategy": "two_stage", "release": 30, "enabled": e10.FEAT_KEYS}
    if variant == "three_stage":
        return {"sim_strategy": "three_stage", "release": 30, "enabled": e10.FEAT_KEYS}
    if variant == "no_hysteresis":
        return {"sim_strategy": "three_stage", "release": 1, "enabled": e10.FEAT_KEYS}
    if variant == "only_rms_resid":
        return {"sim_strategy": "three_stage", "release": 30, "enabled": ("rms_resid",)}
    if variant == "only_var_resid":
        return {"sim_strategy": "three_stage", "release": 30, "enabled": ("var_resid",)}
    if variant == "only_err_rate":
        return {"sim_strategy": "three_stage", "release": 30, "enabled": ("err_rate",)}
    if variant == "no_var_resid":
        return {"sim_strategy": "three_stage", "release": 30, "enabled": ("rms_resid", "err_rate")}
    raise ValueError(f"不支援的策略／變體: {variant!r}")


def _edge_flags(
    strategy: str,
    pct_val: float | None,
    confirm_val: int | None,
    thr_val: float | None,
) -> dict:
    """檢查選定參數是否仍落於擴大後搜尋格點的邊界上。"""
    pct_low = False
    pct_high = False
    c_low = False
    c_high = False
    if strategy == "static_tuned":
        assert thr_val is not None
        pct_low = thr_val == GRID_STATIC[0]
        pct_high = thr_val == GRID_STATIC[-1]
    elif strategy == "blackbox":
        assert pct_val is not None
        pct_low = pct_val == GRID_BB_PCT[0]
        pct_high = pct_val == GRID_BB_PCT[-1]
    elif strategy == "blackbox_hyst":
        assert pct_val is not None and confirm_val is not None
        pct_low = pct_val == GRID_BB_HYST_PCT[0]
        pct_high = pct_val == GRID_BB_HYST_PCT[-1]
        c_low = confirm_val == GRID_BB_HYST_CONFIRM[0]
        c_high = confirm_val == GRID_BB_HYST_CONFIRM[-1]
    elif strategy in ("two_stage", "no_derate"):
        assert pct_val is not None and confirm_val is not None
        pct_low = pct_val == GRID_TWO_PCT[0]
        pct_high = pct_val == GRID_TWO_PCT[-1]
        c_low = confirm_val == GRID_CONFIRM[0]
        c_high = confirm_val == GRID_CONFIRM[-1]
    elif strategy == "no_hysteresis":
        assert pct_val is not None
        pct_low = pct_val == GRID_THREE_PCT[0]
        pct_high = pct_val == GRID_THREE_PCT[-1]
    else:
        assert pct_val is not None and confirm_val is not None
        pct_low = pct_val == GRID_THREE_PCT[0]
        pct_high = pct_val == GRID_THREE_PCT[-1]
        c_low = confirm_val == GRID_CONFIRM[0]
        c_high = confirm_val == GRID_CONFIRM[-1]

    return {
        "pct_or_thr_at_low_edge": pct_low,
        "pct_or_thr_at_high_edge": pct_high,
        "confirm_at_low_edge": c_low,
        "confirm_at_high_edge": c_high,
        "any_at_edge": bool(pct_low or pct_high or c_low or c_high),
    }


def tune_one_strategy_exp011(
    strategy: str,
    tune_refs: list[e10.EpisodeRef],
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
    load_scale: float,
    pool: mp.pool.Pool | None,
    workers: int,
) -> tuple[dict, str, dict, list[dict]]:
    """只在獨立調參集上搜尋單一策略／變體的最佳超參數，並回傳全部格點評估紀錄。"""
    spec = _variant_spec(strategy)
    sim_strategy = spec["sim_strategy"]
    release_steps = spec["release"]
    enabled = spec["enabled"]

    candidates: list[tuple[dict, str, float | None, int | None, float | None]] = []
    if strategy == "static_tuned":
        for thr in GRID_STATIC:
            candidates.append(({"static_thr": float(thr)}, f"thr={thr:.2f}", None, None, float(thr)))
    elif strategy == "blackbox":
        for pct in GRID_BB_PCT:
            candidates.append(({"bb_thr": baseline["bb_thr_by_pct"][pct]}, f"bb_pct={pct}", float(pct), None, None))
    elif strategy == "blackbox_hyst":
        for pct in GRID_BB_HYST_PCT:
            bb_thr = baseline["bb_thr_by_pct"][pct]
            for c in GRID_BB_HYST_CONFIRM:
                candidates.append(({"bb_thr": bb_thr, "confirm": int(c)}, f"bb_pct={pct}, c={c}", float(pct), int(c), None))
    elif strategy in ("two_stage", "no_derate"):
        for pct in GRID_TWO_PCT:
            warn_thr, stop_thr = _make_masked_thresholds(baseline["thr_by_pct"][pct], enabled)
            for c in GRID_CONFIRM:
                candidates.append((
                    {"warn_thr": warn_thr, "stop_thr": stop_thr, "confirm": int(c)},
                    f"pct={pct}, c={c}",
                    float(pct),
                    int(c),
                    None,
                ))
    elif strategy == "no_hysteresis":
        for pct in GRID_THREE_PCT:
            warn_thr, stop_thr = _make_masked_thresholds(baseline["thr_by_pct"][pct], enabled)
            candidates.append((
                {"warn_thr": warn_thr, "stop_thr": stop_thr, "confirm": 1},
                f"pct={pct}, c=1, rel=1",
                float(pct),
                1,
                None,
            ))
    else:
        for pct in GRID_THREE_PCT:
            warn_thr, stop_thr = _make_masked_thresholds(baseline["thr_by_pct"][pct], enabled)
            for c in GRID_CONFIRM:
                candidates.append((
                    {"warn_thr": warn_thr, "stop_thr": stop_thr, "confirm": int(c)},
                    f"pct={pct}, c={c}",
                    float(pct),
                    int(c),
                    None,
                ))

    best_idx = -1
    best_cost = math.inf
    grid_rows: list[dict] = []

    for idx, (cfg, param_str, pct_val, confirm_val, thr_val) in enumerate(candidates):
        m, _ = evaluate_strategy_exp011(
            refs=tune_refs,
            display_strategy=strategy,
            sim_strategy=sim_strategy,
            cfg=cfg,
            spike_range_s=spike_range_s,
            baseline=baseline,
            params=params,
            load_scale=load_scale,
            release_steps=release_steps,
            collect_events=False,
            count_ihard=False,
            pool=pool,
            dataset_name="tune",
            workers=workers,
        )
        if m["total_cost"] < best_cost:
            best_cost = m["total_cost"]
            best_idx = idx
        grid_rows.append({
            "strategy": strategy,
            "param_str": param_str,
            "pct_val": pct_val,
            "confirm_val": confirm_val,
            "thr_val": thr_val,
            "n_episodes": m["n_episodes"],
            "false_stop": m["false_stop"],
            "false_warn": m["false_warn"],
            "false_stop_per_ep": round(m["false_stop_per_ep"], 5),
            "false_stop_plus_warn_per_ep": round(m["false_stop_plus_warn_per_ep"], 5),
            "miss_rate_gradual": round(m["miss_rate_gradual"], 5),
            "miss_rate_severe": round(m["miss_rate_severe"], 5),
            "miss_rate_overall": round(m["miss_rate_overall"], 5),
            "unnecessary_derate_seconds": round(m["unnecessary_derate_seconds"], 2),
            "total_cost": round(m["total_cost"], 2),
            "is_chosen": False,
        })

    assert best_idx >= 0
    grid_rows[best_idx]["is_chosen"] = True
    best_cfg, best_param_str, best_pct, best_c, best_thr = candidates[best_idx]
    best_meta = {
        "pct_val": best_pct,
        "confirm_val": best_c,
        "thr_val": best_thr,
        **_edge_flags(strategy, best_pct, best_c, best_thr),
    }
    return best_cfg, best_param_str, best_meta, grid_rows


def _build_seed_row(
    meta: dict,
    strategy: str,
    param_str: str,
    param_meta: dict,
    metrics: dict,
    static_fs: int,
) -> dict:
    """組合單一外層種子評估結果字典。"""
    red_pct = (1.0 - metrics["false_stop"] / static_fs) * 100.0 if static_fs > 0 else float("nan")
    goal_pass = (not math.isnan(red_pct) and red_pct >= 40.0) and (metrics["miss_rate_severe"] < 0.05)

    def _r(v: float, nd: int = 1) -> float:
        return round(v, nd) if not math.isnan(v) else float("nan")

    return {
        **meta,
        "strategy": strategy,
        "is_proposal_strategy": strategy != "blackbox_hyst",
        "params": param_str,
        "pct_val": param_meta["pct_val"],
        "confirm_val": param_meta["confirm_val"],
        "thr_val": param_meta["thr_val"],
        "pct_or_thr_at_low_edge": param_meta["pct_or_thr_at_low_edge"],
        "pct_or_thr_at_high_edge": param_meta["pct_or_thr_at_high_edge"],
        "confirm_at_low_edge": param_meta["confirm_at_low_edge"],
        "confirm_at_high_edge": param_meta["confirm_at_high_edge"],
        "any_at_edge": param_meta["any_at_edge"],
        "n_episodes": metrics["n_episodes"],
        "false_stop": metrics["false_stop"],
        "false_stop_ihard": metrics["false_stop_ihard"],
        "false_stop_red_vs_static_tuned_pct": _r(red_pct, 1),
        "false_warn": metrics["false_warn"],
        "false_stop_per_ep": round(metrics["false_stop_per_ep"], 5),
        "false_stop_plus_warn_per_ep": round(metrics["false_stop_plus_warn_per_ep"], 5),
        "started_in_derate_count": metrics["started_in_derate_count"],
        "miss_rate_gradual": round(metrics["miss_rate_gradual"], 4),
        "miss_rate_severe": round(metrics["miss_rate_severe"], 4),
        "miss_rate_overall": round(metrics["miss_rate_overall"], 4),
        "delay_gradual_ms_mean": _r(metrics["delay_gradual_ms_mean"], 1),
        "delay_gradual_ms_p95": _r(metrics["delay_gradual_ms_p95"], 1),
        "delay_severe_ms_mean": _r(metrics["delay_severe_ms_mean"], 1),
        "delay_severe_ms_p95": _r(metrics["delay_severe_ms_p95"], 1),
        "delay_ms_mean": _r(metrics["delay_ms_mean"], 1),
        "delay_ms_p95": _r(metrics["delay_ms_p95"], 1),
        "unnecessary_derate_seconds": round(metrics["unnecessary_derate_seconds"], 2),
        "unnecessary_derate_cost": round(metrics["unnecessary_derate_cost"], 1),
        "post_onset_derate_seconds": round(metrics["post_onset_derate_seconds"], 2),
        "derate_seconds": round(metrics["derate_seconds"], 2),
        "distance_loss_rad": round(metrics["distance_loss_rad"], 1),
        "unnecessary_distance_loss_rad": round(metrics["unnecessary_distance_loss_rad"], 1),
        "post_onset_distance_loss_rad": round(metrics["post_onset_distance_loss_rad"], 1),
        "distance_loss_pct_during_derate": round(metrics["distance_loss_pct_during_derate"], 1),
        "total_cost": round(metrics["total_cost"], 1),
        "total_cost_derate_0p5x": round(metrics["total_cost_derate_0p5x"], 1),
        "total_cost_derate_2x": round(metrics["total_cost_derate_2x"], 1),
        "goal_pass": goal_pass,
    }


def _partial_path(partial_dir: str, unit_key: str) -> str:
    return os.path.join(partial_dir, f"{unit_key}.json")


def _try_load_partial(partial_dir: str, unit_key: str, config_hash: str) -> dict | None:
    path = _partial_path(partial_dir, unit_key)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    if data.get("config_hash") != config_hash or data.get("unit_key") != unit_key:
        print(f"[RESUME SKIP] {unit_key}: 設定雜湊不一致，不可沿用舊檔。", flush=True)
        return None
    return data


def _save_partial(partial_dir: str, unit_key: str, config_hash: str, payload: dict) -> None:
    os.makedirs(partial_dir, exist_ok=True)
    data = {"config_hash": config_hash, "unit_key": unit_key, **payload}
    tmp_path = _partial_path(partial_dir, unit_key) + ".tmp"
    final_path = _partial_path(partial_dir, unit_key)
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, final_path)


def _sync_partial_manifest(partial_dir: str, config_hash: str, resume: bool) -> None:
    os.makedirs(partial_dir, exist_ok=True)
    mpath = os.path.join(partial_dir, "manifest.json")
    if resume and os.path.isfile(mpath):
        try:
            with open(mpath, "r", encoding="utf-8") as f:
                old = json.load(f)
            if old.get("config_hash") != config_hash:
                print(
                    f"[RESUME WARN] manifest config_hash 不符（舊={old.get('config_hash')} vs 新={config_hash}），"
                    "將拒絕沿用所有不相符的 partial 檔案。",
                    flush=True,
                )
        except Exception:
            pass
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump({"config_hash": config_hash}, f, ensure_ascii=False, indent=2)


def _seed_block_for_outer(outer_seed: int, quick: bool) -> tuple[list[int], list[int], list[int], int]:
    """回傳指定外層種子的 (base_seeds, tune_seeds, test_seeds, iforest_seed)。"""
    if quick:
        base_start = cl.SEED_RANGES["verify"][0]
        base_seeds = list(range(base_start, base_start + 10))
        tune_seeds = list(range(base_start + 10, base_start + 50))
        test_seeds = list(range(base_start + 50, base_start + 90))
        iforest_seed = base_start
    else:
        base_start = BASE_RANGE[0] + outer_seed * BASE_STRIDE
        tune_start = TUNE_RANGE[0] + outer_seed * TUNE_STRIDE
        test_start = TEST_RANGE[0] + outer_seed * TEST_STRIDE
        base_seeds = list(range(base_start, base_start + N_BASE))
        tune_seeds = list(range(tune_start, tune_start + N_TUNE * 2))
        test_seeds = list(range(test_start, test_start + N_TEST * 2))
        iforest_seed = base_start
    _assert_seed_ranges(base_seeds, tune_seeds, test_seeds, quick=quick)
    return base_seeds, tune_seeds, test_seeds, iforest_seed


def run_sensitivity_unit(
    load_scale: float,
    noise_scale: float,
    outer_seed: int,
    quick: bool,
    workers: int,
) -> dict:
    """執行 (a)+(c)+(d) 敏感度單一 (load_scale, noise_scale, outer_seed) 單元。"""
    cond_label = f"L{load_scale:g}_N{noise_scale:g}"
    base_seeds, tune_seeds, test_seeds, iforest_seed = _seed_block_for_outer(outer_seed, quick)
    n_tune = 20 if quick else N_TUNE
    n_test = 20 if quick else N_TEST
    params = make_scaled_params(noise_scale)

    baseline = build_baseline_exp011(
        base_seeds=base_seeds,
        spike_range_s=SENS_SPIKE_RANGE,
        iforest_seed=iforest_seed,
        params=params,
        load_scale=load_scale,
    )
    tune_refs = make_episode_refs_exp011(
        tune_seeds[0], n_tune, SENS_SPIKE_RANGE, baseline, params, load_scale, workers=workers,
    )
    test_refs = make_episode_refs_exp011(
        test_seeds[0], n_test, SENS_SPIKE_RANGE, baseline, params, load_scale, workers=workers,
    )

    chosen: dict[str, tuple[dict, str, dict]] = {}
    tune_grid_rows: list[dict] = []
    eval_by_strat: dict[str, tuple[dict, list[dict]]] = {}

    def _run_with_pool(eval_pool: mp.pool.Pool | None) -> None:
        for strat in e10.STRATEGIES:
            cfg, p_str, p_meta, g_rows = tune_one_strategy_exp011(
                strategy=strat,
                tune_refs=tune_refs,
                spike_range_s=SENS_SPIKE_RANGE,
                baseline=baseline,
                params=params,
                load_scale=load_scale,
                pool=eval_pool,
                workers=workers,
            )
            chosen[strat] = (cfg, p_str, p_meta)
            for gr in g_rows:
                tune_grid_rows.append({
                    "cond_label": cond_label,
                    "load_scale": load_scale,
                    "noise_scale": noise_scale,
                    "spike": SENS_SPIKE_LABEL,
                    "outer_seed": outer_seed,
                    **gr,
                })

        # 測試集僅在參數選定後評估一次
        for strat in e10.STRATEGIES:
            cfg, _, _ = chosen[strat]
            spec = _variant_spec(strat)
            collect = strat in ("two_stage", "three_stage")
            eval_by_strat[strat] = evaluate_strategy_exp011(
                refs=test_refs,
                display_strategy=strat,
                sim_strategy=spec["sim_strategy"],
                cfg=cfg,
                spike_range_s=SENS_SPIKE_RANGE,
                baseline=baseline,
                params=params,
                load_scale=load_scale,
                release_steps=spec["release"],
                collect_events=collect,
                count_ihard=True,
                pool=eval_pool,
                dataset_name="test",
                workers=workers,
            )

    if workers > 1:
        with mp.Pool(
            processes=workers,
            initializer=_init_eval_worker_exp011,
            initargs=(load_scale, SENS_SPIKE_RANGE, baseline, params, tune_refs, test_refs),
        ) as eval_pool:
            _run_with_pool(eval_pool)
    else:
        _run_with_pool(None)

    static_fs = eval_by_strat["static_tuned"][0]["false_stop"]
    raw_rows: list[dict] = []
    attr_events: list[dict] = []
    meta = {
        "cond_label": cond_label,
        "load_scale": load_scale,
        "noise_scale": noise_scale,
        "spike": SENS_SPIKE_LABEL,
        "outer_seed": outer_seed,
    }
    for strat in e10.STRATEGIES:
        _, p_str, p_meta = chosen[strat]
        metrics, evs = eval_by_strat[strat]
        for ev in evs:
            ev["cond_label"] = cond_label
            ev["load_scale"] = load_scale
            ev["noise_scale"] = noise_scale
            ev["spike"] = SENS_SPIKE_LABEL
            ev["outer_seed"] = outer_seed
        attr_events.extend(evs)
        raw_rows.append(_build_seed_row(meta, strat, p_str, p_meta, metrics, static_fs))

    return {
        "raw_rows": raw_rows,
        "tune_grid_rows": tune_grid_rows,
        "attr_events": attr_events,
    }


def run_ablation_unit(
    spike_label: str,
    outer_seed: int,
    quick: bool,
    workers: int,
    reuse_sens_base: dict | None,
) -> dict:
    """執行 (b) 消融單一 (spike_label, outer_seed) 單元（基準 load=1.0, noise=1.0）。"""
    spike_range_s = cl.SPIKE_RANGES[spike_label]
    base_seeds, tune_seeds, test_seeds, iforest_seed = _seed_block_for_outer(outer_seed, quick)
    n_tune = 20 if quick else N_TUNE
    n_test = 20 if quick else N_TEST
    load_scale = 1.0
    noise_scale = 1.0
    params = make_scaled_params(noise_scale)

    # 在 0.5-2.0s 下，three_stage 與 two_stage (=no_derate) 直接重用 (a) L1.0_N1.0 的結果
    reusable: dict[str, dict] = {}
    reusable_events: dict[str, list[dict]] = {}
    if spike_label == SENS_SPIKE_LABEL and reuse_sens_base is not None:
        for r in reuse_sens_base["raw_rows"]:
            if r["strategy"] == "three_stage":
                reusable["three_stage"] = dict(r)
            elif r["strategy"] == "two_stage":
                r_nd = dict(r)
                r_nd["strategy"] = "no_derate"
                reusable["no_derate"] = r_nd
        for strat_src, strat_dst in [("three_stage", "three_stage"), ("two_stage", "no_derate")]:
            evs_copy = []
            for ev in reuse_sens_base["attr_events"]:
                if ev["strategy"] == strat_src:
                    ec = dict(ev)
                    ec["strategy"] = strat_dst
                    evs_copy.append(ec)
            reusable_events[strat_dst] = evs_copy

    variants_to_run = [v for v in ABLATION_VARIANTS if v not in reusable]
    chosen: dict[str, tuple[dict, str, dict]] = {}
    eval_by_var: dict[str, tuple[dict, list[dict]]] = {}

    if variants_to_run:
        baseline = build_baseline_exp011(
            base_seeds=base_seeds,
            spike_range_s=spike_range_s,
            iforest_seed=iforest_seed,
            params=params,
            load_scale=load_scale,
        )
        tune_refs = make_episode_refs_exp011(
            tune_seeds[0], n_tune, spike_range_s, baseline, params, load_scale, workers=workers,
        )
        test_refs = make_episode_refs_exp011(
            test_seeds[0], n_test, spike_range_s, baseline, params, load_scale, workers=workers,
        )

        def _run_vars(eval_pool: mp.pool.Pool | None) -> None:
            for var in variants_to_run:
                cfg, p_str, p_meta, _ = tune_one_strategy_exp011(
                    strategy=var,
                    tune_refs=tune_refs,
                    spike_range_s=spike_range_s,
                    baseline=baseline,
                    params=params,
                    load_scale=load_scale,
                    pool=eval_pool,
                    workers=workers,
                )
                chosen[var] = (cfg, p_str, p_meta)

            for var in variants_to_run:
                cfg, _, _ = chosen[var]
                spec = _variant_spec(var)
                eval_by_var[var] = evaluate_strategy_exp011(
                    refs=test_refs,
                    display_strategy=var,
                    sim_strategy=spec["sim_strategy"],
                    cfg=cfg,
                    spike_range_s=spike_range_s,
                    baseline=baseline,
                    params=params,
                    load_scale=load_scale,
                    release_steps=spec["release"],
                    collect_events=True,
                    count_ihard=True,
                    pool=eval_pool,
                    dataset_name="test",
                    workers=workers,
                )

        if workers > 1:
            with mp.Pool(
                processes=workers,
                initializer=_init_eval_worker_exp011,
                initargs=(load_scale, spike_range_s, baseline, params, tune_refs, test_refs),
            ) as eval_pool:
                _run_vars(eval_pool)
        else:
            _run_vars(None)

    meta = {
        "cond_label": "L1_N1",
        "load_scale": load_scale,
        "noise_scale": noise_scale,
        "spike": spike_label,
        "outer_seed": outer_seed,
    }
    raw_rows: list[dict] = []
    attr_events: list[dict] = []

    for var in ABLATION_VARIANTS:
        if var in reusable:
            row = dict(reusable[var])
            row["cond_label"] = "L1_N1"
            raw_rows.append(row)
            attr_events.extend(reusable_events.get(var, []))
        else:
            _, p_str, p_meta = chosen[var]
            metrics, evs = eval_by_var[var]
            for ev in evs:
                ev["cond_label"] = "L1_N1"
                ev["load_scale"] = load_scale
                ev["noise_scale"] = noise_scale
                ev["spike"] = spike_label
                ev["outer_seed"] = outer_seed
            attr_events.extend(evs)
            raw_rows.append(_build_seed_row(meta, var, p_str, p_meta, metrics, static_fs=0))

    # 計算相對於完整 three_stage 的差值（variant - three_stage；正值代表變差）
    full_row = next(r for r in raw_rows if r["strategy"] == "three_stage")
    for r in raw_rows:
        r["delta_false_stop_vs_full"] = r["false_stop"] - full_row["false_stop"]
        r["delta_false_warn_vs_full"] = r["false_warn"] - full_row["false_warn"]
        r["delta_miss_gradual_vs_full"] = round(r["miss_rate_gradual"] - full_row["miss_rate_gradual"], 4)
        r["delta_miss_severe_vs_full"] = round(r["miss_rate_severe"] - full_row["miss_rate_severe"], 4)
        r["delta_miss_overall_vs_full"] = round(r["miss_rate_overall"] - full_row["miss_rate_overall"], 4)
        r["delta_unnecessary_derate_s_vs_full"] = round(
            r["unnecessary_derate_seconds"] - full_row["unnecessary_derate_seconds"], 2
        )
        r["delta_total_cost_vs_full"] = round(r["total_cost"] - full_row["total_cost"], 1)

    return {"raw_rows": raw_rows, "attr_events": attr_events}


def _nanmean_round(vals: list[float], nd: int = 1) -> float:
    clean = [v for v in vals if not math.isnan(v)]
    return round(float(np.mean(clean)), nd) if clean else float("nan")


def aggregate_sensitivity(raw_rows: list[dict]) -> list[dict]:
    """彙總 (a) 敏感度 6 條件 × 5 策略的 3 次重複平均。"""
    agg: list[dict] = []
    for load_s in LOAD_SCALES:
        for noise_s in NOISE_SCALES:
            cond_label = f"L{load_s:g}_N{noise_s:g}"
            st_grp = [r for r in raw_rows if r["cond_label"] == cond_label and r["strategy"] == "static_tuned"]
            st_fs_mean = float(np.mean([r["false_stop"] for r in st_grp]))
            for strat in e10.STRATEGIES:
                grp = [r for r in raw_rows if r["cond_label"] == cond_label and r["strategy"] == strat]
                fs_mean = float(np.mean([r["false_stop"] for r in grp]))
                red_mean = (1.0 - fs_mean / st_fs_mean) * 100.0 if st_fs_mean > 0 else float("nan")
                sev_mean = float(np.mean([r["miss_rate_severe"] for r in grp]))
                grad_mean = float(np.mean([r["miss_rate_gradual"] for r in grp]))
                ov_mean = float(np.mean([r["miss_rate_overall"] for r in grp]))
                goal_mean = (not math.isnan(red_mean) and red_mean >= 40.0) and (sev_mean < 0.05)

                agg.append({
                    "cond_label": cond_label,
                    "load_scale": load_s,
                    "noise_scale": noise_s,
                    "spike": SENS_SPIKE_LABEL,
                    "strategy": strat,
                    "is_proposal_strategy": strat != "blackbox_hyst",
                    "false_stop_mean": round(fs_mean, 1),
                    "false_stop_ihard_mean": round(float(np.mean([r["false_stop_ihard"] for r in grp])), 1),
                    "false_stop_ihard_sum": int(sum(r["false_stop_ihard"] for r in grp)),
                    "false_stop_red_vs_static_tuned_pct": round(red_mean, 1) if not math.isnan(red_mean) else float("nan"),
                    "false_warn_mean": round(float(np.mean([r["false_warn"] for r in grp])), 1),
                    "false_stop_per_ep_mean": round(float(np.mean([r["false_stop_per_ep"] for r in grp])), 4),
                    "false_stop_plus_warn_per_ep_mean": round(float(np.mean([r["false_stop_plus_warn_per_ep"] for r in grp])), 4),
                    "started_in_derate_sum": int(sum(r["started_in_derate_count"] for r in grp)),
                    "miss_rate_gradual_mean": round(grad_mean, 4),
                    "miss_rate_severe_mean": round(sev_mean, 4),
                    "miss_rate_overall_mean": round(ov_mean, 4),
                    "delay_gradual_ms_mean": _nanmean_round([r["delay_gradual_ms_mean"] for r in grp], 1),
                    "delay_severe_ms_mean": _nanmean_round([r["delay_severe_ms_mean"] for r in grp], 1),
                    "unnecessary_derate_seconds_mean": round(float(np.mean([r["unnecessary_derate_seconds"] for r in grp])), 2),
                    "post_onset_derate_seconds_mean": round(float(np.mean([r["post_onset_derate_seconds"] for r in grp])), 2),
                    "total_cost_mean": round(float(np.mean([r["total_cost"] for r in grp])), 1),
                    "total_cost_0p5x_mean": round(float(np.mean([r["total_cost_derate_0p5x"] for r in grp])), 1),
                    "total_cost_2x_mean": round(float(np.mean([r["total_cost_derate_2x"] for r in grp])), 1),
                    "edge_count": f"{sum(1 for r in grp if r['any_at_edge'])}/{len(grp)}",
                    "goal_pass_count": f"{sum(1 for r in grp if r['goal_pass'])}/{len(grp)}",
                    "goal_pass_mean": goal_mean,
                })
    return agg


def aggregate_ablation(raw_rows: list[dict]) -> list[dict]:
    """彙總 (b) 消融 3 換載時長 × 7 變體之差值平均、逐次方向與模組貢獻判定。"""
    agg: list[dict] = []
    for sp_label in cl.SPIKE_RANGES:
        for var in ABLATION_VARIANTS:
            grp = [r for r in raw_rows if r["spike"] == sp_label and r["strategy"] == var]
            n_rep = len(grp)
            mean_dcost = round(float(np.mean([r["delta_total_cost_vs_full"] for r in grp])), 1)
            worse_seeds = sum(1 for r in grp if r["delta_total_cost_vs_full"] > 0.0)
            req_majority = max(1, (2 * n_rep + 2) // 3) if n_rep > 1 else 1  # 3 seeds -> 2/3

            if var == "three_stage":
                verdict = "FULL_BASELINE"
            elif mean_dcost <= 0.0 or worse_seeds < req_majority:
                verdict = "NO_ROBUST_CONTRIBUTION"
            else:
                verdict = "HAS_CONTRIBUTION"

            agg.append({
                "spike": sp_label,
                "strategy": var,
                "false_stop_mean": round(float(np.mean([r["false_stop"] for r in grp])), 1),
                "false_warn_mean": round(float(np.mean([r["false_warn"] for r in grp])), 1),
                "miss_rate_gradual_mean": round(float(np.mean([r["miss_rate_gradual"] for r in grp])), 4),
                "miss_rate_severe_mean": round(float(np.mean([r["miss_rate_severe"] for r in grp])), 4),
                "miss_rate_overall_mean": round(float(np.mean([r["miss_rate_overall"] for r in grp])), 4),
                "unnecessary_derate_seconds_mean": round(float(np.mean([r["unnecessary_derate_seconds"] for r in grp])), 2),
                "total_cost_mean": round(float(np.mean([r["total_cost"] for r in grp])), 1),
                "delta_false_stop_mean": round(float(np.mean([r["delta_false_stop_vs_full"] for r in grp])), 1),
                "delta_false_warn_mean": round(float(np.mean([r["delta_false_warn_vs_full"] for r in grp])), 1),
                "delta_miss_gradual_mean": round(float(np.mean([r["delta_miss_gradual_vs_full"] for r in grp])), 4),
                "delta_miss_overall_mean": round(float(np.mean([r["delta_miss_overall_vs_full"] for r in grp])), 4),
                "delta_unnecessary_derate_s_mean": round(float(np.mean([r["delta_unnecessary_derate_s_vs_full"] for r in grp])), 2),
                "delta_total_cost_mean": mean_dcost,
                "worse_cost_seeds": f"{worse_seeds}/{n_rep}",
                "worse_cost_seeds_count": worse_seeds,
                "n_repeats": n_rep,
                "module_verdict": verdict,
            })
    return agg


def summarize_edges(raw_rows: list[dict], section: str) -> list[dict]:
    """彙整各策略／變體的參數落於網格邊緣比例（part d）。"""
    rows: list[dict] = []
    strats = e10.STRATEGIES if section == "sensitivity" else ABLATION_VARIANTS
    for st in strats:
        grp = [r for r in raw_rows if r["strategy"] == st]
        n = max(len(grp), 1)
        rows.append({
            "section": section,
            "strategy": st,
            "n_runs": len(grp),
            "pct_or_thr_low_edge": sum(1 for r in grp if r["pct_or_thr_at_low_edge"]),
            "pct_or_thr_high_edge": sum(1 for r in grp if r["pct_or_thr_at_high_edge"]),
            "confirm_low_edge": sum(1 for r in grp if r["confirm_at_low_edge"]),
            "confirm_high_edge": sum(1 for r in grp if r["confirm_at_high_edge"]),
            "any_edge_count": sum(1 for r in grp if r["any_at_edge"]),
            "any_edge_pct": round(sum(1 for r in grp if r["any_at_edge"]) / n * 100.0, 1),
        })
    return rows


def summarize_attribution_exp011(events: list[dict], group_key: str) -> list[dict]:
    """彙整歸因一致率（沿用 exp010 口徑：I_hard 單獨列計，不納入分子分母）。"""
    rows: list[dict] = []
    keys = sorted({(e[group_key], e["strategy"], e["true_cause"]) for e in events})
    for gk, strat, cause in keys:
        sub = [e for e in events if (e[group_key], e["strategy"], e["true_cause"]) == (gk, strat, cause)]
        n_ev = len(sub)
        n_ihard = sum(1 for e in sub if e["trigger_source"] == "I_hard")
        feat_sub = [e for e in sub if e["trigger_source"] != "I_hard"]
        n_feat = len(feat_sub)
        cnt_rms = sum(1 for e in feat_sub if e["primary_feature"] == "rms_resid")
        cnt_var = sum(1 for e in feat_sub if e["primary_feature"] == "var_resid")
        cnt_err = sum(1 for e in feat_sub if e["primary_feature"] == "err_rate")
        cons_vals = [e["consistent"] for e in feat_sub if e["consistent"] is not None]
        cons_pct = round(sum(cons_vals) / len(cons_vals) * 100.0, 1) if cons_vals else float("nan")
        rows.append({
            group_key: gk,
            "strategy": strat,
            "true_cause": cause,
            "n_events": n_ev,
            "n_trigger_ihard": n_ihard,
            "n_trigger_features": n_feat,
            "primary_rms_resid": cnt_rms,
            "primary_var_resid": cnt_var,
            "primary_err_rate": cnt_err,
            "consistent_count": sum(cons_vals),
            "consistency_denom": len(cons_vals),
            "consistency_pct": cons_pct,
        })
    return rows


def evaluate_failure_criteria_exp011(
    sens_agg: list[dict],
    abl_agg: list[dict],
    sens_events: list[dict],
    edge_sens: list[dict],
) -> list[dict]:
    """依 README 事前明訂之失敗判定 1–5 執行自動判定（與文字逐條一致）。"""
    conds = [f"L{ls:g}_N{ns:g}" for ls in LOAD_SCALES for ns in NOISE_SCALES]

    def s_row(clab: str, strat: str) -> dict:
        return next(r for r in sens_agg if r["cond_label"] == clab and r["strategy"] == strat)

    # 1. 跨條件達標覆蓋率失敗：< 4/6 條件達標，或基準 (L1_N1) 未達標
    pass_conds = [c for c in conds if s_row(c, "three_stage")["goal_pass_mean"]]
    base_pass = s_row("L1_N1", "three_stage")["goal_pass_mean"]
    f1_trig = (len(pass_conds) < 4) or (not base_pass)
    f1_detail = f"達標條件={len(pass_conds)}/{len(conds)} ({','.join(pass_conds) if pass_conds else 'none'}); 基準L1_N1={'PASS' if base_pass else 'FAIL'}"

    # 2. 高載／高雜訊經濟優勢反轉失敗：在 >= 3/6 條件總代價 >= two_stage 或 >= blackbox_hyst
    lose_two = [c for c in conds if s_row(c, "three_stage")["total_cost_mean"] >= s_row(c, "two_stage")["total_cost_mean"]]
    lose_bbh = [c for c in conds if s_row(c, "three_stage")["total_cost_mean"] >= s_row(c, "blackbox_hyst")["total_cost_mean"]]
    f2_trig = (len(lose_two) >= 3) or (len(lose_bbh) >= 3)
    f2_detail = f"輸給two_stage={len(lose_two)}/6 ({','.join(lose_two) if lose_two else 'none'}); 輸給blackbox_hyst={len(lose_bbh)}/6 ({','.join(lose_bbh) if lose_bbh else 'none'})"

    # 3. 模組無貢獻判定：任一核心消融變體在 >= 2/3 換載設定下無穩健貢獻
    #    （單設定無穩健貢獻定義：平均 delta_total_cost <= 0 或 變差種子數 < majority(2/3)）
    no_contrib_mods: list[str] = []
    mod_summaries: list[str] = []
    for var, mod_name in CORE_MODULE_MAP.items():
        v_rows = [r for r in abl_agg if r["strategy"] == var]
        n_non_worse = sum(1 for r in v_rows if r["delta_total_cost_mean"] <= 0.0)
        n_no_robust = sum(1 for r in v_rows if r["module_verdict"] == "NO_ROBUST_CONTRIBUTION")
        if n_no_robust >= 2:
            no_contrib_mods.append(f"{var}({mod_name})")
        d_str = "/".join(f"{r['spike']}:{r['delta_total_cost_mean']:+.1f}({r['worse_cost_seeds']})" for r in v_rows)
        mod_summaries.append(f"{var}[no_robust={n_no_robust}/3, non_worse={n_non_worse}/3: {d_str}]")
    f3_trig = len(no_contrib_mods) > 0
    f3_detail = "; ".join(mod_summaries)

    # 4. 可解釋性持續失敗（不放寬 50% 門檻）：基準條件或全條件彙總 gradual 一致率 < 50%
    def _grad_rate(evs: list[dict]) -> tuple[float, int, int]:
        sub = [
            e for e in evs
            if e["strategy"] == "three_stage"
            and e["true_cause"] == "gradual"
            and e["trigger_source"] != "I_hard"
            and e["consistent"] is not None
        ]
        if not sub:
            return float("nan"), 0, 0
        ok = sum(1 for e in sub if e["consistent"])
        return ok / len(sub) * 100.0, ok, len(sub)

    r_base, ok_b, den_b = _grad_rate([e for e in sens_events if e["cond_label"] == "L1_N1"])
    r_all, ok_a, den_a = _grad_rate(sens_events)
    f4_trig = ((not math.isnan(r_base) and r_base < 50.0) or (not math.isnan(r_all) and r_all < 50.0))
    f4_detail = (
        f"基準L1_N1={r_base:.1f}% ({ok_b}/{den_b}); 全6條件={r_all:.1f}% ({ok_a}/{den_a})"
        if den_a > 0
        else "無可計入之 gradual 特徵觸發事件"
    )

    # 5. 擴大網格無效／邊緣鎖定失敗：three_stage、two_stage 或 blackbox_hyst 任一超過 50% 落在邊緣
    edge_bad: list[str] = []
    edge_parts: list[str] = []
    for st in ("three_stage", "two_stage", "blackbox_hyst"):
        er = next(r for r in edge_sens if r["strategy"] == st)
        edge_parts.append(f"{st}={er['any_edge_pct']:.1f}%({er['any_edge_count']}/{er['n_runs']})")
        if er["any_edge_pct"] > 50.0:
            edge_bad.append(st)
    f5_trig = len(edge_bad) > 0
    f5_detail = "; ".join(edge_parts)

    return [
        {"id": 1, "name": "跨條件達標覆蓋率失敗", "triggered": f1_trig, "detail": f1_detail},
        {"id": 2, "name": "高載／高雜訊經濟優勢反轉失敗", "triggered": f2_trig, "detail": f2_detail},
        {"id": 3, "name": "模組無貢獻判定（消融）", "triggered": f3_trig, "detail": f3_detail},
        {"id": 4, "name": "可解釋性持續失敗（<50%）", "triggered": f4_trig, "detail": f4_detail},
        {"id": 5, "name": "擴大網格無效／邊緣鎖定失敗", "triggered": f5_trig, "detail": f5_detail},
    ]


def _pareto_envelope(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """依 x 由小到大排序後取不劣前沿（y 隨 x 增加非遞增），便於繪製乾淨的權衡曲線。"""
    if not pts:
        return []
    ordered = sorted(pts, key=lambda p: (p[0], p[1]))
    front: list[tuple[float, float]] = []
    best_y = math.inf
    for x_v, y_v in ordered:
        if y_v <= best_y + 1e-12:
            front.append((x_v, y_v))
            best_y = min(best_y, y_v)
    return front


def make_plots_exp011(
    out_dir: str,
    tune_grid_rows: list[dict],
    sens_raw: list[dict],
    sens_agg: list[dict],
    abl_agg: list[dict],
) -> None:
    """產出 (a)(b)(c) 結果圖表。"""
    conds = [(ls, ns, f"L{ls:g}_N{ns:g}") for ls in LOAD_SCALES for ns in NOISE_SCALES]
    colors = {
        "static_tuned": "tab:gray",
        "blackbox": "tab:purple",
        "blackbox_hyst": "tab:cyan",
        "two_stage": "tab:orange",
        "three_stage": "tab:blue",
    }

    # 圖 1 & 2：調參集權衡曲線 + 選定點與測試集選定點（gradual 與 overall 各一張）
    for miss_key, fname, ylabel in [
        ("miss_rate_gradual", "tradeoff_curves_gradual.png", "Gradual Miss Rate"),
        ("miss_rate_overall", "tradeoff_curves_overall.png", "Overall Miss Rate"),
    ]:
        fig, axes = plt.subplots(2, 3, figsize=(16, 9.2), dpi=150)
        axes_flat = axes.ravel()
        for ax, (ls, ns, clab) in zip(axes_flat, conds):
            sub_grid = [r for r in tune_grid_rows if r["cond_label"] == clab]
            for strat in e10.STRATEGIES:
                s_rows = [r for r in sub_grid if r["strategy"] == strat]
                params_unique = sorted({r["param_str"] for r in s_rows})
                pts_fs: list[tuple[float, float]] = []
                pts_fsw: list[tuple[float, float]] = []
                for ps in params_unique:
                    grp = [r for r in s_rows if r["param_str"] == ps]
                    mx_fs = float(np.mean([r["false_stop_per_ep"] for r in grp]))
                    mx_fsw = float(np.mean([r["false_stop_plus_warn_per_ep"] for r in grp]))
                    my = float(np.mean([r[miss_key] for r in grp]))
                    pts_fs.append((mx_fs, my))
                    pts_fsw.append((mx_fsw, my))

                col = colors[strat]
                lbl = f"{strat} (ctrl)" if strat == "blackbox_hyst" else strat
                ax.scatter([p[0] for p in pts_fs], [p[1] for p in pts_fs], s=14, alpha=0.35, color=col)
                pf = _pareto_envelope(pts_fs)
                if pf:
                    ax.plot([p[0] for p in pf], [p[1] for p in pf], "-", lw=1.4, color=col, label=f"{lbl} tune")

                # 調參集選定點平均與測試集選定點平均
                chosen_tune = [r for r in s_rows if r["is_chosen"]]
                if chosen_tune:
                    tx = float(np.mean([r["false_stop_per_ep"] for r in chosen_tune]))
                    ty = float(np.mean([r[miss_key] for r in chosen_tune]))
                    ax.scatter([tx], [ty], s=60, marker="o", edgecolor="black", facecolor=col, zorder=5)

                test_r = next(r for r in sens_agg if r["cond_label"] == clab and r["strategy"] == strat)
                test_y = test_r[f"{miss_key}_mean"]
                ax.scatter(
                    [test_r["false_stop_per_ep_mean"]],
                    [test_y],
                    s=110,
                    marker="*",
                    edgecolor="black",
                    facecolor=col,
                    zorder=6,
                )

                # three_stage 額外畫「誤停機 + 誤預警」曲線
                if strat == "three_stage":
                    ax.scatter([p[0] for p in pts_fsw], [p[1] for p in pts_fsw], s=14, alpha=0.25, color="navy", marker="^")
                    pfw = _pareto_envelope(pts_fsw)
                    if pfw:
                        ax.plot([p[0] for p in pfw], [p[1] for p in pfw], "--", lw=1.4, color="navy", label="three_stage (FS+FW) tune")
                    if chosen_tune:
                        txw = float(np.mean([r["false_stop_plus_warn_per_ep"] for r in chosen_tune]))
                        tyw = float(np.mean([r[miss_key] for r in chosen_tune]))
                        ax.scatter([txw], [tyw], s=55, marker="^", edgecolor="black", facecolor="navy", zorder=5)
                    ax.scatter(
                        [test_r["false_stop_plus_warn_per_ep_mean"]],
                        [test_y],
                        s=105,
                        marker="P",
                        edgecolor="black",
                        facecolor="navy",
                        zorder=6,
                    )

            ax.set_title(f"Load={ls:g}x, Noise={ns:g}x (0.5-2.0s)")
            ax.set_xlabel("False Events / Episode (circle=tune, star/plus=test)")
            ax.set_ylabel(ylabel)
            ax.set_ylim(-0.03, 1.03)
            ax.grid(True, alpha=0.3)

        handles, labels = axes_flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, 0.995))
        fig.suptitle(f"Tuning Grid Tradeoff Curves & Chosen Test Points ({ylabel})", y=1.02, fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(os.path.join(out_dir, fname), bbox_inches="tight")
        plt.close(fig)

    # 圖 3：敏感度總代價比較與 I_hard 誤停機件數
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), dpi=150)
    cx = np.arange(len(conds))
    w = 0.24
    for i, strat in enumerate(["blackbox_hyst", "two_stage", "three_stage"]):
        vals = [next(r["total_cost_mean"] for r in sens_agg if r["cond_label"] == c[2] and r["strategy"] == strat) for c in conds]
        lbl = f"{strat} (ctrl)" if strat == "blackbox_hyst" else strat
        axes[0].bar(cx + (i - 1) * w, vals, w, label=lbl, color=colors[strat])
    axes[0].set_title("Total Cost Across Load & Noise Conditions (1x derate cost)")
    axes[0].set_ylabel("Total Cost (mean of 3 seeds)")
    axes[0].set_xticks(cx)
    axes[0].set_xticklabels([c[2] for c in conds])
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    w2 = 0.15
    for i, strat in enumerate(e10.STRATEGIES):
        vals = [next(r["false_stop_ihard_mean"] for r in sens_agg if r["cond_label"] == c[2] and r["strategy"] == strat) for c in conds]
        axes[1].bar(cx + (i - 2) * w2, vals, w2, label=strat, color=colors[strat])
    axes[1].set_title("Pre-Onset / Normal False Stops Triggered by I_hard (8.5 A)")
    axes[1].set_ylabel("I_hard False Stops (mean)")
    axes[1].set_xticks(cx)
    axes[1].set_xticklabels([c[2] for c in conds])
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "sensitivity_cost_and_ihard.png"))
    plt.close(fig)

    # 圖 4：消融實驗相對完整版的總代價差與誤停機差
    spikes = list(cl.SPIKE_RANGES.keys())
    abl_only = [v for v in ABLATION_VARIANTS if v != "three_stage"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0), dpi=150)
    ax_x = np.arange(len(abl_only))
    wb = 0.25
    for idx_sp, sp in enumerate(spikes):
        dcost = [next(r["delta_total_cost_mean"] for r in abl_agg if r["spike"] == sp and r["strategy"] == v) for v in abl_only]
        dfs = [next(r["delta_false_stop_mean"] for r in abl_agg if r["spike"] == sp and r["strategy"] == v) for v in abl_only]
        axes[0].bar(ax_x + (idx_sp - 1) * wb, dcost, wb, label=sp)
        axes[1].bar(ax_x + (idx_sp - 1) * wb, dfs, wb, label=sp)
    axes[0].axhline(0.0, color="black", lw=1.0)
    axes[1].axhline(0.0, color="black", lw=1.0)
    axes[0].set_title("Ablation: Delta Total Cost vs Full three_stage (+ = worse)")
    axes[1].set_title("Ablation: Delta False Stops vs Full three_stage (+ = worse)")
    for ax in axes:
        ax.set_xticks(ax_x)
        ax.set_xticklabels(abl_only, rotation=22, ha="right", fontsize=8.5)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ablation_deltas.png"))
    plt.close(fig)


def write_summary_md(
    out_dir: str,
    quick: bool,
    workers: int,
    config_hash: str,
    sens_agg: list[dict],
    abl_agg: list[dict],
    edge_sens: list[dict],
    edge_abl: list[dict],
    attr_sens: list[dict],
    attr_abl: list[dict],
    failure_checks: list[dict],
) -> None:
    """輸出結構化 Markdown 摘要報告至 summary.md。"""
    n_test = 20 if quick else N_TEST
    n_rep = 1 if quick else len(OUTER_SEEDS)
    lines: list[str] = []
    if quick:
        lines += [
            "# 【快速檢查，不是正式結果】exp011 敏感度、消融與擴大網格分析",
            "",
            "> **快速檢查，不是正式結果**：僅使用 `verify` 種子區段（`1000–1099`），不可用於正式研究結論。",
            "",
        ]
    else:
        lines += [
            f"# exp011 變負載與雜訊敏感度、模組消融及擴大網格分析（repeats={n_rep}, workers={workers}）",
            "",
        ]

    lines += [
        f"- 設定雜湊：`{config_hash}`",
        f"- 測試集每重複：正常 {n_test} 次、gradual {int(n_test * 0.7)} 次、severe {int(n_test * 0.3)} 次（共 {int(n_test * 2)} 回合；各條件共用種子配對比較）。",
        f"- 共同規則：沿用 exp010（W={e10.W}、new_1s、I_hard={cl.PlantParams().I_hard} A、做法 A 僅計不必要降載 {e10.COST_DERATE_PER_S:g}/s、STOP_MULT={e10.STOP_MULT:g}、歸因一致率不含 I_hard）。",
        "",
        "## (a) 敏感度掃描（換載時間固定 0.5–2.0 s；3 次重複平均）",
        "",
        "| 條件 | 策略 | 誤停機 | I_hard 誤停機 (平均/合計) | 相對 static_tuned | 誤預警 | gradual 漏報 | severe 漏報 | 整體漏報 | 不必要降載 (s) | 總代價 (0.5x / 1x / 2x) | 落於邊緣 | 達標 (減≥40%且sev<5%) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sens_agg:
        red_s = "-" if r["strategy"] == "static_tuned" or math.isnan(r["false_stop_red_vs_static_tuned_pct"]) else f"{r['false_stop_red_vs_static_tuned_pct']:+.1f}%"
        cost_s = f"{r['total_cost_0p5x_mean']:.0f} / {r['total_cost_mean']:.0f} / {r['total_cost_2x_mean']:.0f}"
        ih_s = f"{r['false_stop_ihard_mean']:.1f} / {r['false_stop_ihard_sum']}"
        goal_s = f"{'YES' if r['goal_pass_mean'] else 'NO'} ({r['goal_pass_count']})"
        lines.append(
            f"| {r['cond_label']} | {r['strategy']} | {r['false_stop_mean']:.1f} | {ih_s} | {red_s} | "
            f"{r['false_warn_mean']:.1f} | {r['miss_rate_gradual_mean']:.3f} | {r['miss_rate_severe_mean']:.3f} | "
            f"{r['miss_rate_overall_mean']:.3f} | {r['unnecessary_derate_seconds_mean']:.1f} | {cost_s} | {r['edge_count']} | {goal_s} |"
        )

    lines += [
        "",
        "## (b) 模組消融（基準幅度 1.0x、雜訊 1x；3 次重複平均，Δ = 變體 − 完整版）",
        "",
        "| 換載時間 | 變體 | 誤停機 (Δ) | 誤預警 (Δ) | gradual 漏報 (Δ) | 整體漏報 (Δ) | 不必要降載 s (Δ) | 總代價 (Δ) | 變差種子數 | 模組貢獻判定 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in abl_agg:
        lines.append(
            f"| {r['spike']} | {r['strategy']} | {r['false_stop_mean']:.1f} ({r['delta_false_stop_mean']:+.1f}) | "
            f"{r['false_warn_mean']:.1f} ({r['delta_false_warn_mean']:+.1f}) | "
            f"{r['miss_rate_gradual_mean']:.3f} ({r['delta_miss_gradual_mean']:+.3f}) | "
            f"{r['miss_rate_overall_mean']:.3f} ({r['delta_miss_overall_mean']:+.3f}) | "
            f"{r['unnecessary_derate_seconds_mean']:.1f} ({r['delta_unnecessary_derate_s_mean']:+.1f}) | "
            f"{r['total_cost_mean']:.0f} ({r['delta_total_cost_mean']:+.1f}) | "
            f"{r['worse_cost_seeds']} | {r['module_verdict']} |"
        )

    lines += [
        "",
        "## (d) 擴大網格後參數是否仍落於邊緣",
        "",
        "> 註：基線正常集為 30 回合（59,430 個相依滑動視窗樣本）；99.9 百分位僅由約 59 個高度自相關視窗樣本估得，穩定度有限。",
        "",
        "| 區段 | 策略 | 總次數 | 門檻/百分位下緣 | 門檻/百分位上緣 | confirm 下緣 | confirm 上緣 | 任一項落於邊緣 (%) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in edge_sens + edge_abl:
        lines.append(
            f"| {r['section']} | {r['strategy']} | {r['n_runs']} | {r['pct_or_thr_low_edge']} | {r['pct_or_thr_high_edge']} | "
            f"{r['confirm_low_edge']} | {r['confirm_high_edge']} | {r['any_edge_count']}/{r['n_runs']} ({r['any_edge_pct']:.1f}%) |"
        )

    lines += [
        "",
        "## 歸因一致率（three_stage，不含 I_hard 觸發）",
        "",
        "| 條件 | 真正原因 | 總事件 | I_hard | 特徵觸發 (分母) | rms / var / err | 一致率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in attr_sens:
        if r["strategy"] != "three_stage":
            continue
        cp = "-" if math.isnan(r["consistency_pct"]) else f"{r['consistency_pct']:.1f}% ({r['consistent_count']}/{r['consistency_denom']})"
        dist_s = f"{r['primary_rms_resid']} / {r['primary_var_resid']} / {r['primary_err_rate']}"
        lines.append(
            f"| {r['cond_label']} | {r['true_cause']} | {r['n_events']} | {r['n_trigger_ihard']} | {r['n_trigger_features']} | {dist_s} | {cp} |"
        )

    lines += [
        "",
        "## 事前失敗判定自動檢查（1–5 條）",
        "",
        "| 編號 | 失敗判定項目 | 結果 | 檢驗數據 |",
        "|---|---|---|---|",
    ]
    for fc in failure_checks:
        status = "TRIGGERED（觸發）" if fc["triggered"] else "NOT TRIGGERED（未觸發）"
        lines.append(f"| {fc['id']} | {fc['name']} | {status} | {fc['detail']} |")

    summary = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary)
    print(summary)


# ---------------------------------------------------------------------------
# (e) 嚴重故障漏報診斷（verify 1000–1099）
# ---------------------------------------------------------------------------
def _diagnose_episode_trace(
    ref: e10.EpisodeRef,
    strategy: str,
    cfg: dict,
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
) -> dict:
    """逐步診斷單一 severe 回合，記錄 onset 前最後誤停機、重啟與 onset 後 0.1s 電流峰值。"""
    assert ref.onset is not None and ref.deadline is not None
    env = cl.ClosedLoopEnv(params=params)
    env.reset(seed=ref.seed, kind=ref.kind, spike_range_s=spike_range_s)
    tracker = e10.OnlineFeatureTracker(window=e10.W)
    mu = baseline["mu"]
    sd = baseline["sd"]
    model = baseline["model"]

    state = 0
    n_warn = 0
    n_stop = 0
    n_ok = 0
    next_action = cl.NORMAL
    pause_until = -1
    latched_stop = False
    in_derate_reconfirm = False
    n_warn_since_onset = 0

    false_stop = 0
    first_fault_detect: int | None = None
    last_fs_before_onset: int | None = None
    last_restart_step: int | None = None
    vel_before_onset = 0.0
    peak_cur_0p1s = 0.0

    for k in range(cl.N):
        if latched_stop:
            action = cl.STOP
        elif k < pause_until:
            action = cl.STOP
        elif k == pause_until:
            action = cl.NORMAL
            tracker.reset()
            state = 0
            n_warn = 0
            n_stop = 0
            n_ok = 0
        else:
            action = next_action

        if k == ref.onset:
            if action == cl.DERATE:
                in_derate_reconfirm = True
            n_warn_since_onset = 0

        obs = env.step(action)
        if k == ref.onset - 1:
            vel_before_onset = float(obs["vel"])
        if ref.onset <= k <= ref.deadline:
            peak_cur_0p1s = max(peak_cur_0p1s, abs(float(obs["current"])))

        if latched_stop or k < pause_until:
            next_action = cl.STOP
            continue

        hard_hit = abs(float(obs["current"])) > params.I_hard
        feats = tracker.update(float(obs["residual"]), float(obs["err"]))
        trig_stop = hard_hit
        trig_derate = False
        trig_derate_reconfirm = False

        if not trig_stop:
            if strategy == "static_tuned":
                if abs(float(obs["residual"])) > cfg["static_thr"]:
                    trig_stop = True
            elif strategy in ("blackbox", "blackbox_hyst"):
                if feats is not None:
                    x = np.array([[feats[fk] for fk in e10.FEAT_KEYS]], dtype=np.float64)
                    score = float(-model.score_samples((x - mu) / sd)[0])
                    n_stop = n_stop + 1 if score > cfg["bb_thr"] else 0
                    need_c = 1 if strategy == "blackbox" else cfg["confirm"]
                    if n_stop >= need_c:
                        trig_stop = True
            elif strategy == "two_stage":
                if feats is not None:
                    warn_thr = cfg["warn_thr"]
                    n_stop = n_stop + 1 if any(feats[fk] > warn_thr[fk] for fk in e10.FEAT_KEYS) else 0
                    if n_stop >= cfg["confirm"]:
                        trig_stop = True
            elif strategy == "three_stage":
                if feats is not None:
                    warn_thr = cfg["warn_thr"]
                    stop_thr = cfg["stop_thr"]
                    over_w = any(feats[fk] > warn_thr[fk] for fk in e10.FEAT_KEYS)
                    over_s = any(feats[fk] > stop_thr[fk] for fk in e10.FEAT_KEYS)
                    n_warn = n_warn + 1 if over_w else 0
                    n_stop = n_stop + 1 if over_s else 0
                    if k >= ref.onset:
                        n_warn_since_onset = n_warn_since_onset + 1 if over_w else 0
                    if n_stop >= cfg["confirm"]:
                        trig_stop = True
                    elif state == 0 and n_warn >= cfg["confirm"]:
                        state = 1
                        n_ok = 0
                        trig_derate = True
                    elif state == 1:
                        n_ok = n_ok + 1 if not over_w else 0
                        if n_ok >= e10.RELEASE:
                            state = 0
                            n_ok = 0
                            in_derate_reconfirm = False
                        elif in_derate_reconfirm and first_fault_detect is None and n_warn_since_onset >= cfg["confirm"]:
                            trig_derate_reconfirm = True
                            in_derate_reconfirm = False

        if trig_stop:
            if k >= ref.onset:
                latched_stop = True
                if first_fault_detect is None:
                    first_fault_detect = k
                next_action = cl.STOP
            else:
                false_stop += 1
                last_fs_before_onset = k
                restart_k = min(k + 1 + e10.PAUSE_STEPS, ref.onset)
                last_restart_step = restart_k
                state = n_warn = n_stop = n_ok = 0
                pause_until = restart_k
                next_action = cl.STOP if k + 1 < pause_until else cl.NORMAL
            continue

        if trig_derate and k >= ref.onset and first_fault_detect is None:
            first_fault_detect = k
        if trig_derate_reconfirm and first_fault_detect is None:
            first_fault_detect = k

        next_action = cl.DERATE if state == 1 else cl.NORMAL

    missed = 1 if (first_fault_detect is None or first_fault_detect > ref.deadline) else 0
    return {
        "false_stop": false_stop,
        "last_false_stop_before_onset": last_fs_before_onset,
        "restart_step": last_restart_step,
        "restarted_at_onset": (last_restart_step == ref.onset) if last_restart_step is not None else False,
        "just_restarted_at_onset": (
            last_restart_step is not None and (ref.onset - last_restart_step) <= 20
        ),
        "vel_before_onset": round(vel_before_onset, 2),
        "peak_abs_current_0p1s": round(peak_cur_0p1s, 3),
        "first_fault_detect": first_fault_detect,
        "missed": missed,
    }


def run_diagnose(out_dir: str) -> None:
    """執行 (e) 嚴重故障漏報診斷（僅用 verify 區段 1000–1099，0.3–1.0 s）。"""
    _apply_worker_env(load_scale=1.0, release_steps=30)
    params = cl.PlantParams()
    spike_range_s = cl.SPIKE_RANGES["0.3-1.0s"]

    base_seeds = list(range(1000, 1030))
    diag_seeds = list(range(1000, 1100))
    v_lo, v_hi = cl.SEED_RANGES["verify"]
    for s in base_seeds + diag_seeds:
        assert v_lo <= s <= v_hi, f"--diagnose 種子 {s} 超出 verify 區段"

    baseline = build_baseline_exp011(
        base_seeds=base_seeds,
        spike_range_s=spike_range_s,
        iforest_seed=1000,
        params=params,
        load_scale=1.0,
    )

    # 採用 results/exp010/results.csv (0.3-1.0s) 實際出現之典型參數
    typical_cfgs = {
        "static_tuned": {"static_thr": 3.50},
        "blackbox": {"bb_thr": baseline["bb_thr_by_pct"][95]},
        "blackbox_hyst": {"bb_thr": baseline["bb_thr_by_pct"][90], "confirm": 40},
        "two_stage": {
            "warn_thr": baseline["thr_by_pct"][99.5],
            "stop_thr": {k: baseline["thr_by_pct"][99.5][k] * e10.STOP_MULT for k in e10.FEAT_KEYS},
            "confirm": 10,
        },
        "three_stage": {
            "warn_thr": baseline["thr_by_pct"][90],
            "stop_thr": {k: baseline["thr_by_pct"][90][k] * e10.STOP_MULT for k in e10.FEAT_KEYS},
            "confirm": 40,
        },
    }

    diag_rows: list[dict] = []
    for seed in diag_seeds:
        ref = e10._build_episode_ref(seed, "severe", spike_range_s, baseline, params)
        assert ref.onset is not None and ref.deadline is not None

        # 對照：同一回合、同種子，全程 NORMAL 不停機
        ctrl_run = cl.run_episode(seed=seed, kind="severe", policy=None, spike_range_s=spike_range_s, params=params)
        ctrl_cur = ctrl_run["current"]
        ctrl_vel_pre = float(ctrl_run["vel"][ref.onset - 1]) if ref.onset > 0 else 0.0
        ctrl_peak = float(np.max(np.abs(ctrl_cur[ref.onset : ref.deadline + 1])))
        ctrl_hits = np.flatnonzero(np.abs(ctrl_cur[ref.onset:]) > params.I_hard)
        ctrl_hit_step = int(ref.onset + ctrl_hits[0]) if len(ctrl_hits) else None
        ctrl_in_dl = (ctrl_hit_step is not None) and (ctrl_hit_step <= ref.deadline)

        for strat, cfg in typical_cfgs.items():
            d = _diagnose_episode_trace(ref, strat, cfg, spike_range_s, baseline, params)
            fast_res, _ = e10.simulate_episode(ref, strat, cfg, spike_range_s, baseline, params)
            assert d["missed"] == fast_res["missed_severe"], f"診斷與 simulate_episode 漏報不一致 seed={seed} strat={strat}"
            assert d["false_stop"] == fast_res["false_stop"], f"診斷與 simulate_episode 誤停機不一致 seed={seed} strat={strat}"

            diag_rows.append({
                "strategy": strat,
                "seed": seed,
                "onset": ref.onset,
                "deadline": ref.deadline,
                "false_stop_total": d["false_stop"],
                "last_false_stop_before_onset": d["last_false_stop_before_onset"],
                "restart_step": d["restart_step"],
                "restarted_at_onset": d["restarted_at_onset"],
                "just_restarted_at_onset": d["just_restarted_at_onset"],
                "vel_before_onset": d["vel_before_onset"],
                "peak_abs_current_0p1s": d["peak_abs_current_0p1s"],
                "first_fault_detect": d["first_fault_detect"],
                "missed": d["missed"],
                "ctrl_normal_vel_before_onset": round(ctrl_vel_pre, 2),
                "ctrl_normal_peak_abs_current_0p1s": round(ctrl_peak, 3),
                "ctrl_normal_ihard_hit_step": ctrl_hit_step,
                "ctrl_normal_ihard_in_deadline": ctrl_in_dl,
            })

    summary_rows: list[dict] = []
    for strat in typical_cfgs:
        sub = [r for r in diag_rows if r["strategy"] == strat]
        missed_sub = [r for r in sub if r["missed"] == 1]
        n_miss = len(missed_sub)
        n_ctrl_ok_among_miss = sum(1 for r in missed_sub if r["ctrl_normal_ihard_in_deadline"])
        n_just_restart_among_miss = sum(1 for r in missed_sub if r["just_restarted_at_onset"])
        n_fs_before_among_miss = sum(1 for r in missed_sub if r["last_false_stop_before_onset"] is not None)
        n_cur_below_ihard_among_miss = sum(1 for r in missed_sub if r["peak_abs_current_0p1s"] <= params.I_hard)
        n_hyp_explained = sum(
            1 for r in missed_sub
            if r["ctrl_normal_ihard_in_deadline"]
            and r["just_restarted_at_onset"]
            and r["peak_abs_current_0p1s"] <= params.I_hard
        )
        summary_rows.append({
            "strategy": strat,
            "n_episodes": len(sub),
            "missed_count": n_miss,
            "miss_rate": round(n_miss / len(sub), 4),
            "ctrl_normal_ihard_in_deadline_all": sum(1 for r in sub if r["ctrl_normal_ihard_in_deadline"]),
            "missed_with_ctrl_ihard_ok": n_ctrl_ok_among_miss,
            "missed_with_pre_onset_fs": n_fs_before_among_miss,
            "missed_just_restarted_at_onset": n_just_restart_among_miss,
            "missed_peak_cur_le_ihard": n_cur_below_ihard_among_miss,
            "missed_explained_by_hypothesis": n_hyp_explained,
        })

    os.makedirs(out_dir, exist_ok=True)
    e10._write_csv(os.path.join(out_dir, "diagnose_severe.csv"), diag_rows)
    e10._write_csv(os.path.join(out_dir, "diagnose_summary.csv"), summary_rows)

    bb_row = next(r for r in summary_rows if r["strategy"] == "blackbox")
    lines = [
        "# exp011 (e) 0.3–1.0 s 嚴重故障漏報診斷（verify 1000–1099，100 回合）",
        "",
        "採用 `results/exp010/results.csv` (0.3–1.0 s) 典型參數：`static_tuned (thr=3.50)`、`blackbox (bb_pct=95)`、`blackbox_hyst (bb_pct=90, c=40)`、`two_stage (pct=99.5, c=10)`、`three_stage (pct=90, c=40)`；基線使用 `verify` 區段 `1000–1029`。",
        "",
        "| 策略 | 漏報數 / 100 | 對照全NORMAL期限內觸發I_hard數 | 漏報中對照可觸發I_hard | 漏報中onset前曾誤停機 | 漏報中onset剛重啟(<=0.2s) | 漏報中電流峰值<=8.5A | 符合假說解釋數 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['strategy']} | {r['missed_count']} ({r['miss_rate']*100:.1f}%) | "
            f"{r['ctrl_normal_ihard_in_deadline_all']}/100 | {r['missed_with_ctrl_ihard_ok']} | "
            f"{r['missed_with_pre_onset_fs']} | {r['missed_just_restarted_at_onset']} | "
            f"{r['missed_peak_cur_le_ihard']} | {r['missed_explained_by_hypothesis']} |"
        )

    if bb_row["missed_count"] == 0:
        verdict = "blackbox 在此 100 回合未出現漏報，無法據此確認假說。"
    elif bb_row["missed_explained_by_hypothesis"] >= 0.8 * bb_row["missed_count"]:
        verdict = (
            f"假說成立：blackbox 共漏報 {bb_row['missed_count']} 次，其中 {bb_row['missed_explained_by_hypothesis']} 次"
            "同時滿足「對照全 NORMAL 可在期限內觸發 8.5 A、onset 時剛重啟或仍低速、且實測 0.1 s 內峰值未超過 8.5 A」。"
        )
    else:
        verdict = (
            f"假說不完全成立或被推翻：blackbox 共漏報 {bb_row['missed_count']} 次，僅 {bb_row['missed_explained_by_hypothesis']} 次"
            "完全符合「剛重啟導致升不到 8.5 A」，須依實際 CSV 逐筆檢視其餘漏報原因。"
        )
    lines += ["", f"**自動判定**：{verdict}", ""]
    rep = "\n".join(lines)
    with open(os.path.join(out_dir, "diagnose_summary.md"), "w", encoding="utf-8") as f:
        f.write(rep)
    print(rep)


# ---------------------------------------------------------------------------
# 等價驗證（--check-equiv）
# ---------------------------------------------------------------------------
def check_equivalence_exp011(workers: int = 1) -> None:
    """驗證 (1) ScaledClosedLoopEnv 1.0x 與原類別逐點相同；(2) spawn worker 內倍率生效；(3) 消融與參考版一致且無 NaN。"""
    params = cl.PlantParams()
    spike_range_s = (0.5, 2.0)

    # 1. 驗證 load_scale=1.0 與原始 ClosedLoopEnv 逐點完全相同
    for seed in (1000, 1005, 1012):
        for kind in ("normal", "gradual", "severe"):
            env_orig = _ORIG_CLOSED_LOOP_ENV(params=params)
            env_orig.reset(seed=seed, kind=kind, spike_range_s=spike_range_s)
            for _ in range(cl.N):
                env_orig.step(cl.NORMAL)
            h_orig = env_orig.history()

            env_scaled = ScaledClosedLoopEnv(params=params, load_scale=1.0)
            env_scaled.reset(seed=seed, kind=kind, spike_range_s=spike_range_s)
            for _ in range(cl.N):
                env_scaled.step(cl.NORMAL)
            h_scaled = env_scaled.history()

            assert h_orig["spike_intervals"] == h_scaled["spike_intervals"], f"spike_intervals 不同 seed={seed}"
            for arr_k in ("current", "current_clean", "residual", "err", "err_clean", "vel", "pos", "load_torque"):
                assert np.array_equal(h_orig[arr_k], h_scaled[arr_k]), f"1.0x {arr_k} 未逐點相同 seed={seed} kind={kind}"

    # 2. 驗證 spawn worker 內的倍率確實生效（包含 0.75x 與 1.25x）
    base_seeds = list(range(1000, 1010))
    for test_scale in (0.75, 1.25):
        _apply_worker_env(load_scale=test_scale, release_steps=30)
        baseline_s = build_baseline_exp011(base_seeds, spike_range_s, iforest_seed=1000, params=params, load_scale=test_scale)
        refs_1 = make_episode_refs_exp011(1010, 2, spike_range_s, baseline_s, params, test_scale, workers=1)
        refs_w = make_episode_refs_exp011(1010, 2, spike_range_s, baseline_s, params, test_scale, workers=max(2, workers))
        for r1, rw in zip(refs_1, refs_w):
            assert r1.spike_intervals == rw.spike_intervals, f"worker load_scale={test_scale} 未生效"
            assert np.allclose(r1.current_nom, rw.current_nom, atol=1e-12), f"worker current_nom 不一致 ({test_scale})"

        # 對照 1.0x，確認 worker 內產出的負載確實有按比例縮放
        env_base = _ORIG_CLOSED_LOOP_ENV(params=params)
        env_base.reset(seed=1010, kind="normal", spike_range_s=spike_range_s)
        for (s0, e0, a0), (s1, e1, a1) in zip(env_base.spike_intervals, refs_w[0].spike_intervals):
            assert s0 == s1 and e0 == e1
            assert abs(a1 - a0 * test_scale) < 1e-12, f"worker 內幅度倍率未正確縮放: {a1} vs {a0 * test_scale}"

    # 3. 驗證消融變體（含 inf 門檻與 RELEASE=1）逐步參考版 vs 加速版 vs 多進程完全一致，且歸因無 NaN
    _apply_worker_env(load_scale=1.25, release_steps=30)
    baseline_125 = build_baseline_exp011(base_seeds, spike_range_s, iforest_seed=1000, params=params, load_scale=1.25)
    refs_125 = make_episode_refs_exp011(1010, 4, spike_range_s, baseline_125, params, 1.25, workers=max(2, workers))

    check_variants = ["static_tuned", "blackbox", "blackbox_hyst", "two_stage", "three_stage", "no_hysteresis", "only_rms_resid", "no_var_resid"]
    w_only_rms, s_only_rms = _make_masked_thresholds(baseline_125["thr_by_pct"][90], ("rms_resid",))
    w_no_var, s_no_var = _make_masked_thresholds(baseline_125["thr_by_pct"][90], ("rms_resid", "err_rate"))
    cfgs_check: dict[str, dict] = {
        "static_tuned": {"static_thr": 2.0},
        "blackbox": {"bb_thr": baseline_125["bb_thr_by_pct"][90]},
        "blackbox_hyst": {"bb_thr": baseline_125["bb_thr_by_pct"][90], "confirm": 10},
        "two_stage": {
            "warn_thr": baseline_125["thr_by_pct"][90],
            "stop_thr": {k: baseline_125["thr_by_pct"][90][k] * e10.STOP_MULT for k in e10.FEAT_KEYS},
            "confirm": 10,
        },
        "three_stage": {
            "warn_thr": baseline_125["thr_by_pct"][90],
            "stop_thr": {k: baseline_125["thr_by_pct"][90][k] * e10.STOP_MULT for k in e10.FEAT_KEYS},
            "confirm": 10,
        },
        "no_hysteresis": {
            "warn_thr": baseline_125["thr_by_pct"][90],
            "stop_thr": {k: baseline_125["thr_by_pct"][90][k] * e10.STOP_MULT for k in e10.FEAT_KEYS},
            "confirm": 1,
        },
        "only_rms_resid": {"warn_thr": w_only_rms, "stop_thr": s_only_rms, "confirm": 10},
        "no_var_resid": {"warn_thr": w_no_var, "stop_thr": s_no_var, "confirm": 10},
    }

    n_workers_test = max(2, workers)
    with mp.Pool(
        processes=n_workers_test,
        initializer=_init_eval_worker_exp011,
        initargs=(1.25, spike_range_s, baseline_125, params, refs_125, refs_125),
    ) as eval_pool:
        for v_name in check_variants:
            spec = _variant_spec(v_name)
            cfg = cfgs_check[v_name]
            collect = spec["sim_strategy"] in ("two_stage", "three_stage")

            # 單核 vs 多核 + I_hard 計數等價
            m1, e1 = evaluate_strategy_exp011(
                refs_125, v_name, spec["sim_strategy"], cfg, spike_range_s,
                baseline_125, params, load_scale=1.25, release_steps=spec["release"],
                collect_events=collect, count_ihard=True, pool=None, workers=1,
            )
            mw, ew = evaluate_strategy_exp011(
                refs_125, v_name, spec["sim_strategy"], cfg, spike_range_s,
                baseline_125, params, load_scale=1.25, release_steps=spec["release"],
                collect_events=collect, count_ihard=True, pool=eval_pool, dataset_name="test", workers=n_workers_test,
            )
            assert m1["false_stop"] == mw["false_stop"]
            assert m1["false_stop_ihard"] == mw["false_stop_ihard"]
            assert abs(m1["total_cost"] - mw["total_cost"]) < 1e-9
            assert len(e1) == len(ew)

            # 檢查逐步參考版 vs 加速版 + 歸因無 NaN
            prev_rel = e10.RELEASE
            e10.RELEASE = spec["release"]
            try:
                ihard_evs_tot = 0
                for ref in refs_125:
                    ref_res, ref_evs = e10.simulate_episode_reference(
                        ref, spec["sim_strategy"], cfg, spike_range_s, baseline_125, params,
                        collect_events=collect, return_trace=True,
                    )
                    fast_res, fast_evs = e10.simulate_episode(
                        ref, spec["sim_strategy"], cfg, spike_range_s, baseline_125, params,
                        collect_events=collect, return_trace=True,
                    )
                    assert ref_res["actions"] == fast_res["actions"], f"{v_name} actions 不一致 seed={ref.seed}"
                    assert ref_res["false_stop"] == fast_res["false_stop"]
                    assert ref_res["false_warn"] == fast_res["false_warn"]
                    assert len(ref_evs) == len(fast_evs)
                    for ev in fast_evs:
                        assert ev["primary_feature"] in ("rms_resid", "var_resid", "err_rate", "I_hard")
                        if ev["trigger_source"] != "I_hard":
                            for rk in ("rms_resid_ratio", "var_resid_ratio", "err_rate_ratio"):
                                assert not math.isnan(ev[rk]), f"歸因比值出現 NaN: {ev}"
                        if ev["trigger_source"] == "I_hard" and ev["true_cause"] in ("normal_load_spike", "normal_motion_other"):
                            ihard_evs_tot += 1
                if collect:
                    assert ihard_evs_tot == m1["false_stop_ihard"], f"{v_name} I_hard 計數不一致: {ihard_evs_tot} vs {m1['false_stop_ihard']}"
            finally:
                e10.RELEASE = prev_rel

    print(
        f"[EQUIV PASS] 已驗證 ScaledClosedLoopEnv 1.0x 與原類別逐點一致、spawn workers ({n_workers_test}) "
        "倍率生效、所有消融變體（含 inf 與 RELEASE=1）等價且歸因無 NaN。",
        flush=True,
    )


def run_experiment(quick: bool, out_dir: str, workers: int, resume: bool) -> None:
    """執行 exp011 完整 (a)(b)(c)(d) 實驗（支援 partial 與 --resume）。"""
    seeds = [0] if quick else OUTER_SEEDS
    config_hash = compute_config_hash(quick=quick)
    partial_dir = os.path.join(out_dir, "partial")
    _sync_partial_manifest(partial_dir, config_hash, resume=resume)

    sens_raw: list[dict] = []
    tune_grid_rows: list[dict] = []
    sens_events: list[dict] = []
    sens_cache_by_seed: dict[tuple[float, float, int], dict] = {}

    # (a) 敏感度掃描：6 條件 × 外層種子
    for ls in LOAD_SCALES:
        for ns in NOISE_SCALES:
            for outer_seed in seeds:
                unit_key = f"sens__L{ls:g}_N{ns:g}_S{outer_seed}"
                loaded = _try_load_partial(partial_dir, unit_key, config_hash) if resume else None
                if loaded is not None:
                    unit_res = loaded
                    print(f"[RESUME] {unit_key}", flush=True)
                else:
                    unit_res = run_sensitivity_unit(ls, ns, outer_seed, quick=quick, workers=workers)
                    _save_partial(partial_dir, unit_key, config_hash, unit_res)
                    print(f"[DONE] {unit_key}", flush=True)
                sens_cache_by_seed[(ls, ns, outer_seed)] = unit_res
                sens_raw.extend(unit_res["raw_rows"])
                tune_grid_rows.extend(unit_res["tune_grid_rows"])
                sens_events.extend(unit_res["attr_events"])

    # (b) 模組消融：基準條件 (1.0x, 1x) × 3 換載時長 × 外層種子
    abl_raw: list[dict] = []
    abl_events: list[dict] = []
    for sp_label in cl.SPIKE_RANGES:
        for outer_seed in seeds:
            unit_key = f"abl__{sp_label}_S{outer_seed}"
            loaded = _try_load_partial(partial_dir, unit_key, config_hash) if resume else None
            if loaded is not None:
                unit_res = loaded
                print(f"[RESUME] {unit_key}", flush=True)
            else:
                reuse = sens_cache_by_seed.get((1.0, 1.0, outer_seed))
                unit_res = run_ablation_unit(sp_label, outer_seed, quick=quick, workers=workers, reuse_sens_base=reuse)
                _save_partial(partial_dir, unit_key, config_hash, unit_res)
                print(f"[DONE] {unit_key}", flush=True)
            abl_raw.extend(unit_res["raw_rows"])
            abl_events.extend(unit_res["attr_events"])

    sens_agg = aggregate_sensitivity(sens_raw)
    abl_agg = aggregate_ablation(abl_raw)
    edge_sens = summarize_edges(sens_raw, "sensitivity")
    edge_abl = summarize_edges(abl_raw, "ablation")
    attr_sens = summarize_attribution_exp011(sens_events, "cond_label")
    attr_abl = summarize_attribution_exp011(abl_events, "spike")
    failure_checks = evaluate_failure_criteria_exp011(sens_agg, abl_agg, sens_events, edge_sens)

    os.makedirs(out_dir, exist_ok=True)
    e10._write_csv(os.path.join(out_dir, "results_sensitivity.csv"), sens_raw)
    e10._write_csv(os.path.join(out_dir, "summary_sensitivity.csv"), sens_agg)
    e10._write_csv(os.path.join(out_dir, "tune_grid_sensitivity.csv"), tune_grid_rows)
    e10._write_csv(os.path.join(out_dir, "results_ablation.csv"), abl_raw)
    e10._write_csv(os.path.join(out_dir, "summary_ablation.csv"), abl_agg)
    e10._write_csv(os.path.join(out_dir, "edge_summary.csv"), edge_sens + edge_abl)
    e10._write_csv(os.path.join(out_dir, "attribution_sensitivity.csv"), attr_sens)
    e10._write_csv(os.path.join(out_dir, "attribution_ablation.csv"), attr_abl)
    e10._write_csv(os.path.join(out_dir, "failure_checks.csv"), failure_checks)

    make_plots_exp011(out_dir, tune_grid_rows, sens_raw, sens_agg, abl_agg)
    write_summary_md(
        out_dir, quick, workers, config_hash, sens_agg, abl_agg,
        edge_sens, edge_abl, attr_sens, attr_abl, failure_checks,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="exp011: 變負載與雜訊敏感度、模組消融及嚴重漏報診斷")
    ap.add_argument("--quick", action="store_true", help="快速檢查（只用 verify 1000–1099，輸出至 results/exp011/quick/）")
    ap.add_argument("--diagnose", action="store_true", help="執行 (e) 0.3–1.0 s 嚴重故障漏報診斷（verify 1000–1099）")
    ap.add_argument("--check-equiv", action="store_true", help="驗證縮放子類別、worker 與消融變體等價性後結束")
    ap.add_argument("--resume", action="store_true", help="從 results/exp011/partial/ 續跑（設定雜湊不同時不沿用）")
    ap.add_argument("--workers", type=int, default=1, help="multiprocessing 工作行程數（預設 1）")
    ap.add_argument("--out", default=None, help="輸出資料夾")
    args = ap.parse_args()

    workers = max(1, int(args.workers))
    if args.check_equiv:
        check_equivalence_exp011(workers=workers)
        return

    if args.diagnose:
        diag_out = args.out if args.out is not None else os.path.join("results", "exp011", "diagnose")
        run_diagnose(out_dir=diag_out)
        return

    out_dir = (
        args.out
        if args.out is not None
        else (os.path.join("results", "exp011", "quick") if args.quick else os.path.join("results", "exp011"))
    )
    run_experiment(quick=args.quick, out_dir=out_dir, workers=workers, resume=args.resume)


if __name__ == "__main__":
    main()
