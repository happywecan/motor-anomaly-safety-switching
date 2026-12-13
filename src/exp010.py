"""exp010: 閉迴路模擬上的保護策略比較、降載產出代價與可解釋歸因分析

不修改 src/closed_loop.py 與 exp001–009；本模組外包一層完成線上因果特徵萃取、
四種研究計畫策略（static_tuned、blackbox、two_stage、three_stage）與
補充對照策略（blackbox_hyst）的閉迴路比較。

特點：
  1. 三個滑動視窗特徵（rms_resid、var_resid、err_rate）全部參與判斷（W=20, 0.2 s）。
  2. 所有策略統一套用硬性安全直通（|current| > I_hard = 8.5 A 立即停機）。
  3. 停機處置沿用 exp007 new_1s 概念：非故障期或故障前停機後暫停 1 秒重啟（最晚於 onset 重啟），
     故障發生前每次停機計一次誤停機，之後的故障照常評分。
  4. 故障發生時已在 DERATE 之規則（執行前明訂）：
     onset 前已存在的降載本身不算偵測；onset 之後須重新連續成立警戒門檻確認步數
     （計數自 onset 重新開始），或觸發 STOP，才算偵測到，時間以該步為準。
  5. 降載產出損失計價（做法 A，執行前決定）：
     總代價只計入「不必要的降載」秒數（正常情境全程降載 + 故障情境 step < onset 之降載），
     乘 COST_DERATE_PER_S = 2.0/s（另報 {0.5x, 1x, 2x} 敏感度）。故障後（step >= onset）
     降載秒數與距離損失照樣分欄輸出，但不計入總代價。
  6. 可解釋紀錄：每次升級至 DERATE 或 STOP 時記錄超標特徵與基線倍數；由硬限值 I_hard 觸發者
     單獨列出件數，不放進歸因一致率的分子與分母。
  7. 加速計算與等價驗證：Isolation Forest 採分段批次計算搭配 multiprocessing（--workers），
     並保留完整逐步算法供 --check-equiv 逐項比對等價性。

用法：
  python src/exp010.py --check-equiv   # 以 verify 種子驗證加速版與逐步參考版完全等價
  python src/exp010.py --quick         # 快速檢查（verify 區段種子），輸出至 results/exp010/quick/
  python src/exp010.py --workers 4     # 完整 5 種子正式實驗，輸出至 results/exp010/
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
import csv
from dataclasses import dataclass
import math
import multiprocessing as mp
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import IsolationForest

try:
    import closed_loop as cl
except ImportError:
    from src import closed_loop as cl


# 特徵與策略常數
W = 20                                  # 滑動視窗長度（0.20 s @ 100 Hz，沿用 sim.py）
OFF = W - 1                             # 第一個完整視窗對應的索引偏移（19）
RELEASE = 30                            # 降載解除冷卻步數（0.30 s @ 100 Hz，沿用 sim.py）
STOP_MULT = 2.0                         # three_stage 第二級門檻倍率（沿用 sim.py）
PAUSE_S = 1.0                           # new_1s 誤停機後重啟前暫停秒數
PAUSE_STEPS = int(round(PAUSE_S * cl.FS_OUT))

FEAT_KEYS = ("rms_resid", "var_resid", "err_rate")
STRATEGIES = [
    "static_tuned",
    "blackbox",
    "blackbox_hyst",   # 補充對照：非研究計畫四種之一
    "two_stage",
    "three_stage",
]

# 非對稱代價（事前定好，不在測試集上調整）
COST_MISS = 100.0
COST_FALSE_STOP = 10.0
COST_FALSE_WARN = 1.0
# 降載產出損失：假設 1 秒 100% 正常產能價值 4.0（佔誤停機 10.0 之 40%，其餘為停機衝擊與重啟處置），
# 因 DERATE 限速至 50%（derate_ratio = 0.5），少走距離比例為 1 - 0.5 = 0.5，故主設定為 2.0 / s。
COST_FULL_CAP_PER_S = 4.0
COST_DERATE_PER_S = 2.0
DERATE_SENS_MULTS = (0.5, 1.0, 2.0)

# 調參網格（只在獨立調參集上使用）
GRID_PCT = [90, 95, 97, 99, 99.5]
GRID_CONFIRM = [10, 40, 80, 110, 160]
GRID_BB_PCT = [90, 95, 97, 99, 99.5, 99.9]
GRID_STATIC = [1.0, 1.5, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 5.0, 5.5, 6.0]

# 外層重複種子數（使用 closed_loop.SEED_RANGES 互不重疊區段）
OUTER_SEEDS = [0, 1, 2, 3, 4]

# 多進程工作行程全域上下文（透過 initializer 傳入，避免重複 pickle 大物件）
_WORKER_STATE: dict = {}


@dataclass
class EpisodeRef:
    """預先產生的單一回合名目參考軌跡（全 NORMAL 動作下）。"""

    seed: int
    kind: str
    onset: int | None
    deadline: int | None
    spike_intervals: list[tuple[int, int, float]]
    vel_cmd_nom: np.ndarray
    residual_nom: np.ndarray
    current_nom: np.ndarray
    err_nom: np.ndarray
    feats_nom: dict[str, np.ndarray]
    bb_scores_nom: np.ndarray


class OnlineFeatureTracker:
    """因果滑動視窗特徵計算器（僅使用當下與過去觀測）。"""

    def __init__(self, window: int = W) -> None:
        self.window = window
        self.res_buf: deque[float] = deque(maxlen=window)
        self.derr_buf: deque[float] = deque(maxlen=window)
        self.prev_err: float | None = None

    def reset(self) -> None:
        self.res_buf.clear()
        self.derr_buf.clear()
        self.prev_err = None

    def update(self, residual: float, err: float) -> dict[str, float] | None:
        derr = 0.0 if self.prev_err is None else abs(err - self.prev_err)
        self.prev_err = err
        self.res_buf.append(residual)
        self.derr_buf.append(derr)
        if len(self.res_buf) < self.window:
            return None
        r_arr = np.fromiter(self.res_buf, dtype=np.float64, count=self.window)
        e_arr = np.fromiter(self.derr_buf, dtype=np.float64, count=self.window)
        return {
            "rms_resid": float(math.sqrt(float(np.mean(r_arr * r_arr)))),
            "var_resid": float(np.var(r_arr)),
            "err_rate": float(np.mean(e_arr)),
        }


def compute_features_from_arrays(residual: np.ndarray, err: np.ndarray) -> dict[str, np.ndarray]:
    """批次計算滑動視窗特徵（第 i 個元素對應時間索引 i + W - 1）。"""
    r = sliding_window_view(residual, W)
    de = sliding_window_view(np.abs(np.diff(err, prepend=err[0])), W)
    return {
        "rms_resid": np.sqrt(np.mean(r * r, axis=1)),
        "var_resid": np.var(r, axis=1),
        "err_rate": np.mean(de, axis=1),
    }


def first_consecutive(mask: np.ndarray, n: int) -> int | None:
    """回傳第一個連續 n 個 True 的結束位置索引；無則回傳 None。"""
    if n <= 0 or len(mask) < n:
        return None
    idx = np.arange(len(mask))
    last_false = np.maximum.accumulate(np.where(mask, -1, idx))
    hit = np.flatnonzero(idx - last_false >= n)
    return int(hit[0]) if len(hit) else None


def build_baseline(
    base_seeds: list[int],
    spike_range_s: tuple[float, float],
    iforest_seed: int,
    params: cl.PlantParams,
) -> dict:
    """在基線正常集上計算特徵門檻、基線平均，並訓練 Isolation Forest。"""
    feats_list: dict[str, list[np.ndarray]] = {k: [] for k in FEAT_KEYS}
    mats: list[np.ndarray] = []

    for s in base_seeds:
        run = cl.run_episode(seed=s, kind="normal", policy=None, spike_range_s=spike_range_s, params=params)
        f = compute_features_from_arrays(run["residual"], run["err"])
        for k in FEAT_KEYS:
            feats_list[k].append(f[k])
        mats.append(np.column_stack([f[k] for k in FEAT_KEYS]))

    feats_cat = {k: np.concatenate(feats_list[k]) for k in FEAT_KEYS}
    base_mean = {k: max(float(np.mean(feats_cat[k])), 1e-12) for k in FEAT_KEYS}
    thr_by_pct = {
        pct: {k: float(np.percentile(feats_cat[k], pct)) for k in FEAT_KEYS}
        for pct in GRID_PCT
    }

    x_all = np.vstack(mats)
    mu = np.mean(x_all, axis=0)
    raw_sd = np.std(x_all, axis=0)
    sd = np.where(raw_sd > 1e-12, raw_sd, 1.0)
    x_norm = (x_all - mu) / sd

    rng = np.random.default_rng(iforest_seed)
    if len(x_norm) > 10_000:
        idx = rng.choice(len(x_norm), size=10_000, replace=False)
        x_fit = x_norm[idx]
    else:
        x_fit = x_norm

    model = IsolationForest(
        n_estimators=100,
        max_samples=min(256, len(x_fit)),
        contamination="auto",
        random_state=iforest_seed,
        n_jobs=1,
    )
    model.fit(x_fit)
    base_scores = -model.score_samples(x_norm)
    bb_thr_by_pct = {pct: float(np.percentile(base_scores, pct)) for pct in GRID_BB_PCT}

    return {
        "base_mean": base_mean,
        "thr_by_pct": thr_by_pct,
        "mu": mu,
        "sd": sd,
        "model": model,
        "bb_thr_by_pct": bb_thr_by_pct,
    }


def _build_episode_ref(
    seed: int,
    kind: str,
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
) -> EpisodeRef:
    """建立單一回合之名目參考軌跡與批次特徵／Isolation Forest 分數。"""
    run = cl.run_episode(
        seed=seed,
        kind=kind,
        policy=None,
        spike_range_s=spike_range_s,
        params=params,
    )
    f = compute_features_from_arrays(run["residual"], run["err"])
    x = (np.column_stack([f[k] for k in FEAT_KEYS]) - baseline["mu"]) / baseline["sd"]
    bb_scores = -baseline["model"].score_samples(x)
    return EpisodeRef(
        seed=seed,
        kind=kind,
        onset=run["onset"],
        deadline=run["deadline"],
        spike_intervals=list(run["spike_intervals"]),
        vel_cmd_nom=run["vel_cmd"],
        residual_nom=run["residual"],
        current_nom=run["current"],
        err_nom=run["err"],
        feats_nom=f,
        bb_scores_nom=bb_scores,
    )


def _init_ref_worker(
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
) -> None:
    """初始化產生名目參考軌跡的 worker 上下文。"""
    _WORKER_STATE.clear()
    _WORKER_STATE["spike_range_s"] = spike_range_s
    _WORKER_STATE["baseline"] = baseline
    _WORKER_STATE["params"] = params


def _make_one_ref_worker(task: tuple[int, str]) -> EpisodeRef:
    """頂層 worker：產生單一回合 EpisodeRef。"""
    seed, kind = task
    s = _WORKER_STATE
    return _build_episode_ref(
        seed=seed,
        kind=kind,
        spike_range_s=s["spike_range_s"],
        baseline=s["baseline"],
        params=s["params"],
    )


def make_episode_refs(
    seed_start: int,
    n_normal: int,
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
    workers: int = 1,
) -> list[EpisodeRef]:
    """依序產生正常、gradual (0.7x) 與 severe (0.3x) 的名目參考軌跡。"""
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
            initializer=_init_ref_worker,
            initargs=(spike_range_s, baseline, params),
        ) as pool:
            return pool.map(_make_one_ref_worker, tasks, chunksize=chunksize)

    return [
        _build_episode_ref(seed, kind, spike_range_s, baseline, params)
        for seed, kind in tasks
    ]


def classify_true_cause(ref: EpisodeRef, t_idx: int) -> str:
    """定義觀測點 t_idx 觸發時的真正原因分類。"""
    if ref.kind == "gradual" and ref.onset is not None and t_idx >= ref.onset:
        return "gradual"
    if ref.kind == "severe" and ref.onset is not None and t_idx >= ref.onset:
        return "severe"
    for s, e, _ in ref.spike_intervals:
        if s <= t_idx < e + 30:
            return "normal_load_spike"
    return "normal_motion_other"


def check_attribution_consistency(
    true_cause: str,
    primary_feature: str,
    trigger_source: str,
) -> bool | None:
    """依事先定義之對應規則回傳特徵歸因是否一致（I_hard 觸發回傳 None，不列入分子分母）。

    對照規則（須與 experiments/exp010/README.md 事先預期完全一致）：
      - trigger_source == "I_hard"：單獨統計件數，不納入歸因一致率計算（回傳 None）
      - gradual：預期主要特徵為 rms_resid
      - severe ：預期主要特徵為 var_resid 或 err_rate
      - normal_load_spike：預期為 var_resid 或 err_rate
      - normal_motion_other：不列入特定原因一致率（回傳 None）
    """
    if trigger_source == "I_hard":
        return None
    if true_cause == "gradual":
        return primary_feature == "rms_resid"
    if true_cause == "severe":
        return primary_feature in ("var_resid", "err_rate")
    if true_cause == "normal_load_spike":
        return primary_feature in ("var_resid", "err_rate")
    return None


def build_attribution_event(
    ref: EpisodeRef,
    strategy: str,
    action: str,
    t_idx: int,
    feats: dict[str, float] | None,
    active_thr: dict[str, float] | None,
    warn_thr: dict[str, float] | None,
    base_mean: dict[str, float],
    trigger_source: str,
    event_note: str = "upgrade",
) -> dict:
    """建立升級至 DERATE / STOP（或故障後 DERATE 重新確認）時的可解釋紀錄。"""
    true_cause = classify_true_cause(ref, t_idx)
    if feats is None:
        ratios = {k: float("nan") for k in FEAT_KEYS}
    else:
        ratios = {k: feats[k] / base_mean[k] for k in FEAT_KEYS}

    if trigger_source == "I_hard":
        # 硬限值觸發單獨列計，不放進特徵歸因一致率分子與分母
        exceeded = (
            [k for k in FEAT_KEYS if feats[k] > active_thr[k]]
            if (feats is not None and active_thr is not None)
            else []
        )
        primary = "I_hard"
    else:
        assert feats is not None
        exceeded = (
            [k for k in FEAT_KEYS if feats[k] > active_thr[k]]
            if active_thr is not None
            else []
        )
        if not exceeded:
            primary = max(FEAT_KEYS, key=lambda k: ratios[k])
        else:
            norm_thr = warn_thr if warn_thr is not None else active_thr
            assert norm_thr is not None
            primary = max(exceeded, key=lambda k: feats[k] / max(norm_thr[k], 1e-12))

    consistent = check_attribution_consistency(true_cause, primary, trigger_source)
    return {
        "seed": ref.seed,
        "strategy": strategy,
        "kind": ref.kind,
        "t_idx": t_idx,
        "t_s": round(t_idx / cl.FS_OUT, 2),
        "action": action,
        "event_note": event_note,
        "true_cause": true_cause,
        "trigger_source": trigger_source,
        "exceeded_features": "+".join(exceeded) if exceeded else "none",
        "primary_feature": primary,
        "rms_resid_ratio": round(ratios["rms_resid"], 3) if not math.isnan(ratios["rms_resid"]) else float("nan"),
        "var_resid_ratio": round(ratios["var_resid"], 3) if not math.isnan(ratios["var_resid"]) else float("nan"),
        "err_rate_ratio": round(ratios["err_rate"], 3) if not math.isnan(ratios["err_rate"]) else float("nan"),
        "consistent": consistent,
    }


def _first_nominal_trigger(
    ref: EpisodeRef,
    strategy: str,
    cfg: dict,
    params: cl.PlantParams,
) -> tuple[int | None, str | None, str | None]:
    """在名目參考軌跡上尋找第一次非 NORMAL 事件時間與類型，供無狀態改變時快速判定。

    回傳：(t_idx, event_kind ['STOP' or 'DERATE'], trigger_source ['I_hard' or 'features'])
    """
    hard_hits = np.flatnonzero(np.abs(ref.current_nom) > params.I_hard)
    t_hard = int(hard_hits[0]) if len(hard_hits) else None

    if strategy == "static_tuned":
        thr = cfg["static_thr"]
        hits = np.flatnonzero(np.abs(ref.residual_nom) > thr)
        t_feat = int(hits[0]) if len(hits) else None
        if t_hard is not None and (t_feat is None or t_hard <= t_feat):
            return t_hard, cl.STOP, "I_hard"
        if t_feat is not None:
            return t_feat, cl.STOP, "features"
        return None, None, None

    if strategy in ("blackbox", "blackbox_hyst"):
        confirm = 1 if strategy == "blackbox" else cfg["confirm"]
        mask = ref.bb_scores_nom > cfg["bb_thr"]
        hit = first_consecutive(mask, confirm)
        t_feat = None if hit is None else hit + OFF
        if t_hard is not None and (t_feat is None or t_hard <= t_feat):
            return t_hard, cl.STOP, "I_hard"
        if t_feat is not None:
            return t_feat, cl.STOP, "features"
        return None, None, None

    warn_thr = cfg["warn_thr"]
    confirm = cfg["confirm"]
    over_warn = np.zeros(len(ref.feats_nom["rms_resid"]), dtype=bool)
    for k in FEAT_KEYS:
        over_warn |= ref.feats_nom[k] > warn_thr[k]

    if strategy == "two_stage":
        hit = first_consecutive(over_warn, confirm)
        t_feat = None if hit is None else hit + OFF
        if t_hard is not None and (t_feat is None or t_hard <= t_feat):
            return t_hard, cl.STOP, "I_hard"
        if t_feat is not None:
            return t_feat, cl.STOP, "features"
        return None, None, None

    # three_stage
    over_stop = np.zeros_like(over_warn)
    for k in FEAT_KEYS:
        over_stop |= ref.feats_nom[k] > warn_thr[k] * STOP_MULT
    hit_w = first_consecutive(over_warn, confirm)
    hit_s = first_consecutive(over_stop, confirm)
    t_w = None if hit_w is None else hit_w + OFF
    t_s = None if hit_s is None else hit_s + OFF

    cand: list[tuple[int, str, str]] = []
    if t_hard is not None:
        cand.append((t_hard, cl.STOP, "I_hard"))
    if t_s is not None:
        cand.append((t_s, cl.STOP, "features"))
    if t_w is not None:
        cand.append((t_w, cl.DERATE, "features"))
    if not cand:
        return None, None, None
    # 同一時刻若同時達 STOP 與 DERATE，優先視為 STOP
    cand.sort(key=lambda x: (x[0], 0 if x[1] == cl.STOP else 1))
    return cand[0]


def _first_segment_stop_trigger(
    cur_seg: np.ndarray,
    res_seg: np.ndarray,
    err_seg: np.ndarray,
    strategy: str,
    cfg: dict,
    baseline: dict,
    params: cl.PlantParams,
) -> tuple[int | None, str | None, dict[str, np.ndarray] | None]:
    """對重啟後的純 NORMAL 區段整批計算特徵與 Isolation Forest 分數，找首次 STOP 觸發。

    回傳：(rel_t, trigger_source ['I_hard' or 'features'], feats_seg)
    """
    hard_hits = np.flatnonzero(np.abs(cur_seg) > params.I_hard)
    t_hard = int(hard_hits[0]) if len(hard_hits) else None

    feats_seg: dict[str, np.ndarray] | None = None
    t_feat: int | None = None

    if strategy == "static_tuned":
        hits = np.flatnonzero(np.abs(res_seg) > cfg["static_thr"])
        t_feat = int(hits[0]) if len(hits) else None
    elif len(res_seg) >= W:
        feats_seg = compute_features_from_arrays(res_seg, err_seg)
        if strategy in ("blackbox", "blackbox_hyst"):
            x_seg = (np.column_stack([feats_seg[fk] for fk in FEAT_KEYS]) - baseline["mu"]) / baseline["sd"]
            scores = -baseline["model"].score_samples(x_seg)
            confirm = 1 if strategy == "blackbox" else cfg["confirm"]
            hit = first_consecutive(scores > cfg["bb_thr"], confirm)
            t_feat = None if hit is None else hit + OFF
        elif strategy == "two_stage":
            warn_thr = cfg["warn_thr"]
            over_warn = np.zeros(len(feats_seg["rms_resid"]), dtype=bool)
            for fk in FEAT_KEYS:
                over_warn |= feats_seg[fk] > warn_thr[fk]
            hit = first_consecutive(over_warn, cfg["confirm"])
            t_feat = None if hit is None else hit + OFF
        else:
            raise ValueError(f"_first_segment_stop_trigger 不支援策略 {strategy!r}")

    if t_hard is not None and (t_feat is None or t_hard <= t_feat):
        return t_hard, "I_hard", feats_seg
    if t_feat is not None:
        return t_feat, "features", feats_seg
    return None, None, feats_seg


def _score_episode_dict(
    ref: EpisodeRef,
    false_stop: int,
    false_warn: int,
    first_fault_detect: int | None,
    started_in_derate: int,
    unnecessary_derate_steps: int,
    post_onset_derate_steps: int,
    derate_nom_dist: float,
    derate_act_dist: float,
    unnecessary_derate_nom_dist: float,
    unnecessary_derate_act_dist: float,
    post_onset_derate_nom_dist: float,
    post_onset_derate_act_dist: float,
    actions_trace: list[str] | None = None,
) -> dict:
    """彙整單一回合之評分與降載統計字典。"""
    missed_grad = 0
    missed_sev = 0
    missed_tot = 0
    delay_ms = float("nan")
    if ref.kind != "normal":
        assert ref.onset is not None and ref.deadline is not None
        if first_fault_detect is not None and first_fault_detect <= ref.deadline:
            delay_ms = (first_fault_detect - ref.onset) / cl.FS_OUT * 1000.0
        else:
            missed_tot = 1
            if ref.kind == "gradual":
                missed_grad = 1
            else:
                missed_sev = 1

    unnec_s = unnecessary_derate_steps * cl.DT_OUT
    post_s = post_onset_derate_steps * cl.DT_OUT
    res = {
        "kind": ref.kind,
        "false_stop": false_stop,
        "false_warn": false_warn,
        "missed_gradual": missed_grad,
        "missed_severe": missed_sev,
        "missed_total": missed_tot,
        "delay_ms": delay_ms,
        "started_in_derate": started_in_derate,
        "unnecessary_derate_s": unnec_s,
        "post_onset_derate_s": post_s,
        "derate_s": unnec_s + post_s,
        "derate_nom_dist": derate_nom_dist,
        "derate_act_dist": derate_act_dist,
        "unnecessary_derate_nom_dist": unnecessary_derate_nom_dist,
        "unnecessary_derate_act_dist": unnecessary_derate_act_dist,
        "post_onset_derate_nom_dist": post_onset_derate_nom_dist,
        "post_onset_derate_act_dist": post_onset_derate_act_dist,
    }
    if actions_trace is not None:
        res["actions"] = actions_trace
        res["first_fault_detect"] = first_fault_detect
    return res


def simulate_episode_reference(
    ref: EpisodeRef,
    strategy: str,
    cfg: dict,
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
    collect_events: bool = False,
    return_trace: bool = False,
) -> tuple[dict, list[dict]]:
    """原始逐步閉迴路模擬（完整參考實作，供 --check-equiv 驗證等價性）。"""
    base_mean = baseline["base_mean"]
    env = cl.ClosedLoopEnv(params=params)
    env.reset(seed=ref.seed, kind=ref.kind, spike_range_s=spike_range_s)

    tracker = OnlineFeatureTracker(window=W)
    mu = baseline["mu"]
    sd = baseline["sd"]
    model = baseline["model"]

    state = 0  # 0=NORMAL, 1=DERATE
    n_warn = 0
    n_stop = 0
    n_ok = 0

    next_action = cl.NORMAL
    pause_until = -1
    latched_stop = False

    false_stop = 0
    false_warn = 0
    first_fault_detect: int | None = None
    started_in_derate = 0
    in_derate_reconfirm_active = False
    n_warn_since_onset = 0

    unnecessary_derate_steps = 0
    post_onset_derate_steps = 0
    derate_nom_dist = 0.0
    derate_act_dist = 0.0
    unnecessary_derate_nom_dist = 0.0
    unnecessary_derate_act_dist = 0.0
    post_onset_derate_nom_dist = 0.0
    post_onset_derate_act_dist = 0.0
    events_out: list[dict] = []
    actions_trace: list[str] | None = [] if return_trace else None

    for k in range(cl.N):
        # 決定本步實際送入受控體的動作
        if latched_stop:
            action = cl.STOP
        elif k < pause_until:
            action = cl.STOP
        elif k == pause_until:
            # 暫停結束，於此步重啟 NORMAL 並清空偵測狀態
            action = cl.NORMAL
            tracker.reset()
            state = 0
            n_warn = 0
            n_stop = 0
            n_ok = 0
        else:
            action = next_action

        # 故障發生時（k == onset）是否已處於 DERATE；若已在 DERATE，警戒計數自 onset 重算
        if ref.kind != "normal" and ref.onset is not None and k == ref.onset:
            if action == cl.DERATE:
                started_in_derate = 1
                in_derate_reconfirm_active = True
            n_warn_since_onset = 0

        obs = env.step(action)
        if actions_trace is not None:
            actions_trace.append(action)

        if action == cl.DERATE:
            nom_d = float(ref.vel_cmd_nom[k]) * cl.DT_OUT
            act_d = float(obs["vel_cmd"]) * cl.DT_OUT
            derate_nom_dist += nom_d
            derate_act_dist += act_d
            if ref.kind == "normal" or (ref.onset is not None and k < ref.onset):
                unnecessary_derate_steps += 1
                unnecessary_derate_nom_dist += nom_d
                unnecessary_derate_act_dist += act_d
            else:
                post_onset_derate_steps += 1
                post_onset_derate_nom_dist += nom_d
                post_onset_derate_act_dist += act_d

        # 已鎖定故障停機或尚在重啟前暫停中，不更新偵測器
        if latched_stop or k < pause_until:
            next_action = cl.STOP
            continue

        # 1. 硬性安全直通（所有策略一律套用）
        hard_hit = abs(float(obs["current"])) > params.I_hard

        # 2. 更新線上滑動視窗特徵
        feats = tracker.update(float(obs["residual"]), float(obs["err"]))

        # 3. 依策略決定觀測後是否觸發 STOP / DERATE
        trig_stop = hard_hit
        trig_derate = False
        trig_derate_reconfirm = False
        trig_source = "I_hard" if hard_hit else "features"

        if not trig_stop:
            if strategy == "static_tuned":
                if abs(float(obs["residual"])) > cfg["static_thr"]:
                    trig_stop = True
            elif strategy in ("blackbox", "blackbox_hyst"):
                if feats is not None:
                    x = np.array([[feats[fk] for fk in FEAT_KEYS]], dtype=np.float64)
                    score = float(-model.score_samples((x - mu) / sd)[0])
                    if score > cfg["bb_thr"]:
                        n_stop += 1
                    else:
                        n_stop = 0
                    need_c = 1 if strategy == "blackbox" else cfg["confirm"]
                    if n_stop >= need_c:
                        trig_stop = True
            elif strategy == "two_stage":
                if feats is not None:
                    warn_thr = cfg["warn_thr"]
                    if any(feats[fk] > warn_thr[fk] for fk in FEAT_KEYS):
                        n_stop += 1
                    else:
                        n_stop = 0
                    if n_stop >= cfg["confirm"]:
                        trig_stop = True
            elif strategy == "three_stage":
                if feats is not None:
                    warn_thr = cfg["warn_thr"]
                    stop_thr = cfg["stop_thr"]
                    over_w = any(feats[fk] > warn_thr[fk] for fk in FEAT_KEYS)
                    over_s = any(feats[fk] > stop_thr[fk] for fk in FEAT_KEYS)
                    n_warn = n_warn + 1 if over_w else 0
                    n_stop = n_stop + 1 if over_s else 0
                    if ref.kind != "normal" and ref.onset is not None and k >= ref.onset:
                        n_warn_since_onset = n_warn_since_onset + 1 if over_w else 0
                    if n_stop >= cfg["confirm"]:
                        trig_stop = True
                    elif state == 0 and n_warn >= cfg["confirm"]:
                        state = 1
                        n_ok = 0
                        trig_derate = True
                    elif state == 1:
                        n_ok = n_ok + 1 if not over_w else 0
                        if n_ok >= RELEASE:
                            state = 0
                            n_ok = 0
                            in_derate_reconfirm_active = False
                        elif (
                            in_derate_reconfirm_active
                            and first_fault_detect is None
                            and n_warn_since_onset >= cfg["confirm"]
                        ):
                            trig_derate_reconfirm = True
                            in_derate_reconfirm_active = False

        # 4. 處理觸發事件與紀錄
        if trig_stop:
            if collect_events and strategy in ("two_stage", "three_stage"):
                warn_thr = cfg["warn_thr"]
                active_thr = warn_thr if strategy == "two_stage" else cfg["stop_thr"]
                events_out.append(
                    build_attribution_event(
                        ref=ref,
                        strategy=strategy,
                        action=cl.STOP,
                        t_idx=k,
                        feats=feats,
                        active_thr=active_thr,
                        warn_thr=warn_thr,
                        base_mean=base_mean,
                        trigger_source=trig_source,
                    )
                )

            if ref.kind != "normal" and ref.onset is not None and k >= ref.onset:
                latched_stop = True
                if first_fault_detect is None:
                    first_fault_detect = k
                next_action = cl.STOP
            else:
                # 正常運轉或故障前誤停機：計一次誤停機並依 new_1s 暫停後重啟
                false_stop += 1
                state = 0
                n_warn = 0
                n_stop = 0
                n_ok = 0
                restart_k = k + 1 + PAUSE_STEPS
                if ref.onset is not None:
                    restart_k = min(restart_k, ref.onset)
                pause_until = restart_k
                next_action = cl.STOP if k + 1 < pause_until else cl.NORMAL
            continue

        if trig_derate:
            if collect_events:
                events_out.append(
                    build_attribution_event(
                        ref=ref,
                        strategy=strategy,
                        action=cl.DERATE,
                        t_idx=k,
                        feats=feats,
                        active_thr=cfg["warn_thr"],
                        warn_thr=cfg["warn_thr"],
                        base_mean=base_mean,
                        trigger_source="features",
                    )
                )
            if ref.kind == "normal" or (ref.onset is not None and k < ref.onset):
                false_warn += 1
            elif ref.onset is not None and first_fault_detect is None:
                first_fault_detect = k

        if trig_derate_reconfirm:
            if collect_events:
                events_out.append(
                    build_attribution_event(
                        ref=ref,
                        strategy=strategy,
                        action=cl.DERATE,
                        t_idx=k,
                        feats=feats,
                        active_thr=cfg["warn_thr"],
                        warn_thr=cfg["warn_thr"],
                        base_mean=base_mean,
                        trigger_source="features",
                        event_note="post_onset_derate_reconfirm",
                    )
                )
            if first_fault_detect is None:
                first_fault_detect = k

        next_action = cl.DERATE if state == 1 else cl.NORMAL

    return _score_episode_dict(
        ref=ref,
        false_stop=false_stop,
        false_warn=false_warn,
        first_fault_detect=first_fault_detect,
        started_in_derate=started_in_derate,
        unnecessary_derate_steps=unnecessary_derate_steps,
        post_onset_derate_steps=post_onset_derate_steps,
        derate_nom_dist=derate_nom_dist,
        derate_act_dist=derate_act_dist,
        unnecessary_derate_nom_dist=unnecessary_derate_nom_dist,
        unnecessary_derate_act_dist=unnecessary_derate_act_dist,
        post_onset_derate_nom_dist=post_onset_derate_nom_dist,
        post_onset_derate_act_dist=post_onset_derate_act_dist,
        actions_trace=actions_trace,
    ), events_out


def simulate_episode(
    ref: EpisodeRef,
    strategy: str,
    cfg: dict,
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
    collect_events: bool = False,
    return_trace: bool = False,
) -> tuple[dict, list[dict]]:
    """加速版閉迴路模擬：名目 fast-path + 單層策略分段批次重算（與參考版完全等價）。"""
    base_mean = baseline["base_mean"]

    # 1. 名目參考軌跡 fast-path：完全未觸發，或首次觸發即為故障後 STOP
    t_first, ev_kind, trig_src = _first_nominal_trigger(ref, strategy, cfg, params)
    if t_first is None:
        actions_trace = [cl.NORMAL] * cl.N if return_trace else None
        return _score_episode_dict(
            ref=ref,
            false_stop=0,
            false_warn=0,
            first_fault_detect=None,
            started_in_derate=0,
            unnecessary_derate_steps=0,
            post_onset_derate_steps=0,
            derate_nom_dist=0.0,
            derate_act_dist=0.0,
            unnecessary_derate_nom_dist=0.0,
            unnecessary_derate_act_dist=0.0,
            post_onset_derate_nom_dist=0.0,
            post_onset_derate_act_dist=0.0,
            actions_trace=actions_trace,
        ), []

    if (
        ev_kind == cl.STOP
        and ref.kind != "normal"
        and ref.onset is not None
        and ref.deadline is not None
        and t_first >= ref.onset
    ):
        events: list[dict] = []
        if collect_events and strategy in ("two_stage", "three_stage"):
            feats_at_t = (
                {k: float(ref.feats_nom[k][t_first - OFF]) for k in FEAT_KEYS}
                if t_first >= OFF
                else None
            )
            warn_thr = cfg["warn_thr"]
            active_thr = (
                warn_thr
                if strategy == "two_stage"
                else {k: warn_thr[k] * STOP_MULT for k in FEAT_KEYS}
            )
            assert trig_src is not None
            events.append(
                build_attribution_event(
                    ref=ref,
                    strategy=strategy,
                    action=cl.STOP,
                    t_idx=t_first,
                    feats=feats_at_t,
                    active_thr=active_thr,
                    warn_thr=warn_thr,
                    base_mean=base_mean,
                    trigger_source=trig_src,
                )
            )
        actions_trace = (
            [cl.NORMAL] * (t_first + 1) + [cl.STOP] * (cl.N - 1 - t_first)
            if return_trace
            else None
        )
        return _score_episode_dict(
            ref=ref,
            false_stop=0,
            false_warn=0,
            first_fault_detect=t_first,
            started_in_derate=0,
            unnecessary_derate_steps=0,
            post_onset_derate_steps=0,
            derate_nom_dist=0.0,
            derate_act_dist=0.0,
            unnecessary_derate_nom_dist=0.0,
            unnecessary_derate_act_dist=0.0,
            post_onset_derate_nom_dist=0.0,
            post_onset_derate_act_dist=0.0,
            actions_trace=actions_trace,
        ), events

    # 2. 無 DERATE 策略（static_tuned / blackbox / blackbox_hyst / two_stage）：
    #    每次停機重啟後皆為純 NORMAL 區段，因此可分段模擬並整批計算特徵與 Isolation Forest 分數。
    if strategy != "three_stage":
        assert ev_kind == cl.STOP and trig_src is not None
        env = cl.ClosedLoopEnv(params=params)
        env.reset(seed=ref.seed, kind=ref.kind, spike_range_s=spike_range_s)
        for _ in range(t_first + 1):
            env.step(cl.NORMAL)

        actions_trace = [cl.NORMAL] * (t_first + 1) if return_trace else None
        false_stop = 0
        first_fault_detect: int | None = None
        events_out: list[dict] = []

        seg_start = 0
        t_trig = t_first
        cur_src = trig_src
        feats_seg: dict[str, np.ndarray] | None = ref.feats_nom

        while True:
            if collect_events and strategy == "two_stage":
                rel_feat = t_trig - seg_start - OFF
                feats_at_t = (
                    {fk: float(feats_seg[fk][rel_feat]) for fk in FEAT_KEYS}
                    if (feats_seg is not None and rel_feat >= 0)
                    else None
                )
                warn_thr = cfg["warn_thr"]
                events_out.append(
                    build_attribution_event(
                        ref=ref,
                        strategy=strategy,
                        action=cl.STOP,
                        t_idx=t_trig,
                        feats=feats_at_t,
                        active_thr=warn_thr,
                        warn_thr=warn_thr,
                        base_mean=base_mean,
                        trigger_source=cur_src,
                    )
                )

            if ref.kind != "normal" and ref.onset is not None and t_trig >= ref.onset:
                first_fault_detect = t_trig
                if actions_trace is not None:
                    actions_trace.extend([cl.STOP] * (cl.N - 1 - t_trig))
                break

            false_stop += 1
            restart_k = t_trig + 1 + PAUSE_STEPS
            if ref.onset is not None:
                restart_k = min(restart_k, ref.onset)
            pause_until = restart_k

            for _ in range(t_trig + 1, min(pause_until, cl.N)):
                env.step(cl.STOP)
                if actions_trace is not None:
                    actions_trace.append(cl.STOP)

            if pause_until >= cl.N:
                break

            seg_start = pause_until
            seg_len = cl.N - seg_start
            env_snap = copy.deepcopy(env)

            cur_seg = np.empty(seg_len, dtype=np.float64)
            res_seg = np.empty(seg_len, dtype=np.float64)
            err_seg = np.empty(seg_len, dtype=np.float64)
            for idx_seg in range(seg_len):
                obs = env.step(cl.NORMAL)
                cur_seg[idx_seg] = float(obs["current"])
                res_seg[idx_seg] = float(obs["residual"])
                err_seg[idx_seg] = float(obs["err"])

            rel_t, next_src, feats_seg = _first_segment_stop_trigger(
                cur_seg=cur_seg,
                res_seg=res_seg,
                err_seg=err_seg,
                strategy=strategy,
                cfg=cfg,
                baseline=baseline,
                params=params,
            )
            if rel_t is None:
                if actions_trace is not None:
                    actions_trace.extend([cl.NORMAL] * seg_len)
                break

            assert next_src is not None
            t_next = seg_start + rel_t
            if actions_trace is not None:
                actions_trace.extend([cl.NORMAL] * (rel_t + 1))

            # 若下一次觸發已進入故障期，於該步即鎖定 STOP；僅當仍屬誤停機時才需自快照推進至 t_next
            is_post_onset = ref.kind != "normal" and ref.onset is not None and t_next >= ref.onset
            if not is_post_onset:
                env = env_snap
                for _ in range(rel_t + 1):
                    env.step(cl.NORMAL)

            t_trig = t_next
            cur_src = next_src

        return _score_episode_dict(
            ref=ref,
            false_stop=false_stop,
            false_warn=0,
            first_fault_detect=first_fault_detect,
            started_in_derate=0,
            unnecessary_derate_steps=0,
            post_onset_derate_steps=0,
            derate_nom_dist=0.0,
            derate_act_dist=0.0,
            unnecessary_derate_nom_dist=0.0,
            unnecessary_derate_act_dist=0.0,
            post_onset_derate_nom_dist=0.0,
            post_onset_derate_act_dist=0.0,
            actions_trace=actions_trace,
        ), events_out

    # 3. three_stage（已確定有 DERATE 或故障前停機）：走完整閉迴路回饋模擬
    return simulate_episode_reference(
        ref=ref,
        strategy=strategy,
        cfg=cfg,
        spike_range_s=spike_range_s,
        baseline=baseline,
        params=params,
        collect_events=collect_events,
        return_trace=return_trace,
    )


def _init_eval_worker(
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
    tune_refs: list[EpisodeRef],
    test_refs: list[EpisodeRef],
) -> None:
    """初始化策略評估 worker 上下文（一次載入 tune/test 參考軌跡與模型）。"""
    _WORKER_STATE.clear()
    _WORKER_STATE["spike_range_s"] = spike_range_s
    _WORKER_STATE["baseline"] = baseline
    _WORKER_STATE["params"] = params
    _WORKER_STATE["datasets"] = {"tune": tune_refs, "test": test_refs}


def _eval_chunk_worker(
    task: tuple[str, str, dict, bool, int, int],
) -> list[tuple[dict, list[dict]]]:
    """頂層 worker：評估指定 index 區間的回合。"""
    ds_name, strategy, cfg, collect_events, start_i, end_i = task
    s = _WORKER_STATE
    refs = s["datasets"][ds_name]
    out: list[tuple[dict, list[dict]]] = []
    for i in range(start_i, end_i):
        out.append(
            simulate_episode(
                ref=refs[i],
                strategy=strategy,
                cfg=cfg,
                spike_range_s=s["spike_range_s"],
                baseline=s["baseline"],
                params=s["params"],
                collect_events=collect_events,
            )
        )
    return out


def evaluate_strategy(
    refs: list[EpisodeRef],
    strategy: str,
    cfg: dict,
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
    collect_events: bool = False,
    pool: mp.pool.Pool | None = None,
    dataset_name: str = "tune",
    workers: int = 1,
) -> tuple[dict, list[dict]]:
    """在資料集上評估單一策略並彙整所有指標。"""
    if pool is not None and workers > 1 and len(refs) > 1:
        chunk = max(1, math.ceil(len(refs) / (workers * 2)))
        tasks = [
            (dataset_name, strategy, cfg, collect_events, i, min(i + chunk, len(refs)))
            for i in range(0, len(refs), chunk)
        ]
        chunk_outs = pool.map(_eval_chunk_worker, tasks)
        ep_results = [item for sub in chunk_outs for item in sub]
    else:
        ep_results = [
            simulate_episode(
                ref=ref,
                strategy=strategy,
                cfg=cfg,
                spike_range_s=spike_range_s,
                baseline=baseline,
                params=params,
                collect_events=collect_events,
            )
            for ref in refs
        ]

    false_stop = 0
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

    for res, evs in ep_results:
        false_stop += res["false_stop"]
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
            all_events.extend(evs)

    n_fault = max(n_grad + n_sev, 1)
    dist_loss_rad = max(0.0, derate_nom_tot - derate_act_tot)
    unnec_dist_loss_rad = max(0.0, unnec_nom_tot - unnec_act_tot)
    post_dist_loss_rad = max(0.0, post_nom_tot - post_act_tot)
    dist_loss_pct = (dist_loss_rad / derate_nom_tot * 100.0) if derate_nom_tot > 1e-12 else 0.0

    # 做法 A（執行前決定）：總代價只計入「不必要降載」秒數（正常全程 + 故障前）
    base_cost = COST_MISS * missed_tot + COST_FALSE_STOP * false_stop + COST_FALSE_WARN * false_warn
    unnec_derate_cost_1x = COST_DERATE_PER_S * unnec_derate_s_tot
    total_cost_1x = base_cost + unnec_derate_cost_1x
    total_cost_0p5x = base_cost + (0.5 * COST_DERATE_PER_S) * unnec_derate_s_tot
    total_cost_2x = base_cost + (2.0 * COST_DERATE_PER_S) * unnec_derate_s_tot

    metrics = {
        "strategy": strategy,
        "false_stop": false_stop,
        "false_warn": false_warn,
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


def tune_strategies(
    tune_refs: list[EpisodeRef],
    spike_range_s: tuple[float, float],
    baseline: dict,
    params: cl.PlantParams,
    pool: mp.pool.Pool | None = None,
    workers: int = 1,
) -> dict[str, tuple[dict, str]]:
    """只在獨立調參集上以主設定總代價（做法 A）最小選出各策略超參數。"""
    chosen: dict[str, tuple[dict, str]] = {}

    # 1. static_tuned
    best_st = None
    for thr in GRID_STATIC:
        cfg = {"static_thr": float(thr)}
        m, _ = evaluate_strategy(
            tune_refs, "static_tuned", cfg, spike_range_s, baseline, params,
            pool=pool, dataset_name="tune", workers=workers,
        )
        if best_st is None or m["total_cost"] < best_st[0]:
            best_st = (m["total_cost"], cfg, f"thr={thr:.2f}")
    assert best_st is not None
    chosen["static_tuned"] = (best_st[1], best_st[2])

    # 2. blackbox (單步，無遲滯)
    best_bb = None
    for pct in GRID_BB_PCT:
        cfg = {"bb_thr": baseline["bb_thr_by_pct"][pct]}
        m, _ = evaluate_strategy(
            tune_refs, "blackbox", cfg, spike_range_s, baseline, params,
            pool=pool, dataset_name="tune", workers=workers,
        )
        if best_bb is None or m["total_cost"] < best_bb[0]:
            best_bb = (m["total_cost"], cfg, f"bb_pct={pct}")
    assert best_bb is not None
    chosen["blackbox"] = (best_bb[1], best_bb[2])

    # 3. blackbox_hyst (補充對照：Isolation Forest + 遲滯確認)
    best_bbh = None
    for pct in GRID_BB_PCT:
        bb_thr = baseline["bb_thr_by_pct"][pct]
        for c in GRID_CONFIRM:
            cfg = {"bb_thr": bb_thr, "confirm": c}
            m, _ = evaluate_strategy(
                tune_refs, "blackbox_hyst", cfg, spike_range_s, baseline, params,
                pool=pool, dataset_name="tune", workers=workers,
            )
            if best_bbh is None or m["total_cost"] < best_bbh[0]:
                best_bbh = (m["total_cost"], cfg, f"bb_pct={pct}, c={c}")
    assert best_bbh is not None
    chosen["blackbox_hyst"] = (best_bbh[1], best_bbh[2])

    # 4. two_stage / 5. three_stage
    for strat in ("two_stage", "three_stage"):
        best_f = None
        for pct in GRID_PCT:
            warn_thr = baseline["thr_by_pct"][pct]
            stop_thr = {k: warn_thr[k] * STOP_MULT for k in FEAT_KEYS}
            for c in GRID_CONFIRM:
                cfg = {"warn_thr": warn_thr, "stop_thr": stop_thr, "confirm": c}
                m, _ = evaluate_strategy(
                    tune_refs, strat, cfg, spike_range_s, baseline, params,
                    pool=pool, dataset_name="tune", workers=workers,
                )
                if best_f is None or m["total_cost"] < best_f[0]:
                    best_f = (m["total_cost"], cfg, f"pct={pct}, c={c}")
        assert best_f is not None
        chosen[strat] = (best_f[1], best_f[2])

    return chosen


def summarize_attribution(events: list[dict]) -> list[dict]:
    """彙整各策略在不同真正原因下的歸因一致率統計（I_hard 觸發單獨列計，不納入分子分母）。"""
    rows: list[dict] = []
    keys = sorted({(e["spike"], e["strategy"], e["true_cause"]) for e in events})
    for sp, strat, cause in keys:
        sub = [e for e in events if (e["spike"], e["strategy"], e["true_cause"]) == (sp, strat, cause)]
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
            "spike": sp,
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


def evaluate_failure_criteria(
    agg_rows: list[dict],
    all_attr_events: list[dict],
) -> list[dict]:
    """依 README 事前明訂之失敗判定 1–4 執行自動判定（與文字逐條一致）。"""
    spikes = list(cl.SPIKE_RANGES.keys())

    def row_of(sp: str, strat: str) -> dict:
        return next(r for r in agg_rows if r["spike"] == sp and r["strategy"] == strat)

    # 失敗判定 1（降載層經濟價值失敗）：所有換載組 three_stage 總代價都不低於 two_stage
    f1_details = []
    f1_checks = []
    for sp in spikes:
        r3 = row_of(sp, "three_stage")
        r2 = row_of(sp, "two_stage")
        ge = r3["total_cost_mean"] >= r2["total_cost_mean"]
        f1_checks.append(ge)
        f1_details.append(f"{sp}: three={r3['total_cost_mean']:.1f} vs two={r2['total_cost_mean']:.1f}")
    f1_triggered = all(f1_checks)

    # 失敗判定 2（基礎達標失敗）：0.3–1.0 秒組無法達成「誤停機減少 >= 40% 且 severe 漏報率 < 5%」
    r3_base = row_of("0.3-1.0s", "three_stage")
    f2_triggered = not r3_base["goal_pass_mean"]
    f2_detail = (
        f"0.3-1.0s: red={r3_base['false_stop_red_vs_static_tuned_pct']:.1f}%, "
        f"sev_miss={r3_base['miss_rate_severe_mean'] * 100.0:.2f}%"
    )

    # 失敗判定 3（黑盒子對照推翻）：三組換載 blackbox_hyst 的平均總代價與平均誤停機全部低於 three_stage
    f3_details = []
    f3_checks = []
    for sp in spikes:
        r3 = row_of(sp, "three_stage")
        rbb = row_of(sp, "blackbox_hyst")
        better = (rbb["total_cost_mean"] < r3["total_cost_mean"]) and (rbb["false_stop_mean"] < r3["false_stop_mean"])
        f3_checks.append(better)
        f3_details.append(
            f"{sp}: bbh(cost={rbb['total_cost_mean']:.1f}, fs={rbb['false_stop_mean']:.1f}) vs "
            f"three(cost={r3['total_cost_mean']:.1f}, fs={r3['false_stop_mean']:.1f})"
        )
    f3_triggered = all(f3_checks)

    # 失敗判定 4（可解釋性失敗）：three_stage 於 gradual 觸發事件之歸因一致率（不含 I_hard）低於 50%
    grad_ev = [
        e for e in all_attr_events
        if e["strategy"] == "three_stage"
        and e["true_cause"] == "gradual"
        and e["trigger_source"] != "I_hard"
        and e["consistent"] is not None
    ]
    if grad_ev:
        grad_rate = sum(1 for e in grad_ev if e["consistent"]) / len(grad_ev) * 100.0
        f4_triggered = grad_rate < 50.0
        f4_detail = f"three_stage gradual 一致率={grad_rate:.1f}% ({sum(1 for e in grad_ev if e['consistent'])}/{len(grad_ev)})"
    else:
        f4_triggered = False
        f4_detail = "無可計入之 gradual 特徵觸發事件 (0/0)"

    return [
        {"id": 1, "name": "降載層經濟價值失敗", "triggered": f1_triggered, "detail": "; ".join(f1_details)},
        {"id": 2, "name": "基礎達標失敗", "triggered": f2_triggered, "detail": f2_detail},
        {"id": 3, "name": "黑盒子對照推翻", "triggered": f3_triggered, "detail": "; ".join(f3_details)},
        {"id": 4, "name": "可解釋性失敗", "triggered": f4_triggered, "detail": f4_detail},
    ]


def _write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def make_plots(
    out_dir: str,
    agg_rows: list[dict],
    attr_rows: list[dict],
    example_pair: tuple[EpisodeRef, dict, dict, dict] | None,
) -> None:
    """產出結果摘要圖表至目標輸出資料夾。"""
    spikes = list(cl.SPIKE_RANGES.keys())
    x = np.arange(len(spikes))
    width = 0.15

    # 圖 1：誤停機、漏報率、主設定總代價比較
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)
    colors = {
        "static_tuned": "tab:gray",
        "blackbox": "tab:purple",
        "blackbox_hyst": "tab:cyan",
        "two_stage": "tab:orange",
        "three_stage": "tab:blue",
    }

    for i, strat in enumerate(STRATEGIES):
        offset = (i - 2) * width
        fs_vals = [next(r["false_stop_mean"] for r in agg_rows if r["spike"] == sp and r["strategy"] == strat) for sp in spikes]
        sev_vals = [next(r["miss_rate_severe_mean"] for r in agg_rows if r["spike"] == sp and r["strategy"] == strat) * 100.0 for sp in spikes]
        cost_vals = [next(r["total_cost_mean"] for r in agg_rows if r["spike"] == sp and r["strategy"] == strat) for sp in spikes]
        lbl = f"{strat} (ctrl)" if strat == "blackbox_hyst" else strat

        axes[0].bar(x + offset, fs_vals, width, label=lbl, color=colors[strat])
        axes[1].bar(x + offset, sev_vals, width, label=lbl, color=colors[strat])
        axes[2].bar(x + offset, cost_vals, width, label=lbl, color=colors[strat])

    axes[0].set_title("False Stops (new_1s, mean)")
    axes[0].set_ylabel("Count")
    axes[1].set_title("Severe Miss Rate (%)")
    axes[1].set_ylabel("Miss Rate (%)")
    axes[1].axhline(5.0, color="tab:red", ls="--", lw=1.1, label="5% target")
    axes[2].set_title("Total Cost (1x unnecessary derate = 2.0/s)")
    axes[2].set_ylabel("Total Cost")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(spikes)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "cost_and_false_stop.png"))
    plt.close(fig)

    # 圖 2：降載產出代價敏感度（three_stage vs two_stage）
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150, sharey=False)
    mult_labels = ["0.5x (1.0/s)", "1.0x (2.0/s)", "2.0x (4.0/s)"]
    mx = np.arange(len(mult_labels))
    for idx_sp, sp in enumerate(spikes):
        r2 = next(r for r in agg_rows if r["spike"] == sp and r["strategy"] == "two_stage")
        r3 = next(r for r in agg_rows if r["spike"] == sp and r["strategy"] == "three_stage")
        c2 = [r2["total_cost_0p5x_mean"], r2["total_cost_mean"], r2["total_cost_2x_mean"]]
        c3 = [r3["total_cost_0p5x_mean"], r3["total_cost_mean"], r3["total_cost_2x_mean"]]
        axes[idx_sp].plot(mx, c2, "o-", label="two_stage", color="tab:orange", lw=1.8)
        axes[idx_sp].plot(mx, c3, "s-", label="three_stage", color="tab:blue", lw=1.8)
        axes[idx_sp].set_title(f"Spike {sp}")
        axes[idx_sp].set_xticks(mx)
        axes[idx_sp].set_xticklabels(mult_labels, fontsize=8.5)
        axes[idx_sp].grid(True, alpha=0.3)
        if idx_sp == 0:
            axes[idx_sp].set_ylabel("Total Cost")
        axes[idx_sp].legend(fontsize=8)

    fig.suptitle("Sensitivity to Unnecessary Derate Cost (COST_DERATE_PER_S)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "derate_sensitivity.png"))
    plt.close(fig)

    # 圖 3：可解釋歸因一致率（three_stage，不含 I_hard 觸發）
    causes = ["gradual", "severe", "normal_load_spike"]
    fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=150)
    w_bar = 0.24
    for idx_sp, sp in enumerate(spikes):
        vals: list[float] = []
        na_flags: list[bool] = []
        for c in causes:
            matches = [r for r in attr_rows if r["spike"] == sp and r["strategy"] == "three_stage" and r["true_cause"] == c]
            if not matches:
                vals.append(0.0)
                na_flags.append(True)
            else:
                v = matches[0]["consistency_pct"]
                is_na = math.isnan(v)
                vals.append(0.0 if is_na else float(v))
                na_flags.append(is_na)
        xs = np.arange(len(causes)) + (idx_sp - 1) * w_bar
        ax.bar(xs, vals, w_bar, label=f"Spike {sp}")
        for x_pos, is_na in zip(xs, na_flags):
            if is_na:
                ax.text(x_pos, 3.0, "N/A", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(np.arange(len(causes)))
    ax.set_xticklabels(["gradual\n(exp: rms_resid)", "severe\n(exp: var/err, excl. I_hard)", "normal_load_spike\n(exp: var/err)"])
    ax.set_ylabel("Attribution Consistency (%)")
    ax.set_ylim(0, 105)
    ax.set_title("three_stage Attribution Consistency (Excluding I_hard Triggers)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "attribution_consistency.png"))
    plt.close(fig)

    # 圖 4：閉迴路個案示範（two_stage vs three_stage on gradual）
    if example_pair is not None:
        ref, run_nom, run_two, run_three = example_pair
        t = run_nom["time"]
        fig, axes = plt.subplots(3, 1, figsize=(11, 7.6), sharex=True, dpi=150)
        axes[0].plot(t, run_nom["vel"], label="NORMAL baseline", color="tab:gray", alpha=0.65, lw=1.0)
        axes[0].plot(t, run_two["vel"], label="two_stage", color="tab:orange", lw=1.1)
        axes[0].plot(t, run_three["vel"], label="three_stage", color="tab:blue", lw=1.1)
        axes[0].set_ylabel("Speed (rad/s)")
        axes[0].set_title(f"Closed-Loop Response on Gradual Fault (seed={ref.seed}, onset={ref.onset / cl.FS_OUT:.2f}s)")
        axes[0].legend(loc="upper right", fontsize=8)

        axes[1].plot(t, run_nom["residual"], label="NORMAL baseline", color="tab:gray", alpha=0.6, lw=0.9)
        axes[1].plot(t, run_two["residual"], label="two_stage", color="tab:orange", lw=1.0)
        axes[1].plot(t, run_three["residual"], label="three_stage", color="tab:blue", lw=1.0)
        axes[1].set_ylabel("Current Residual (A)")

        axes[2].plot(t, run_nom["err"], label="NORMAL baseline", color="tab:gray", alpha=0.6, lw=0.9)
        axes[2].plot(t, run_two["err"], label="two_stage", color="tab:orange", lw=1.0)
        axes[2].plot(t, run_three["err"], label="three_stage", color="tab:blue", lw=1.0)
        axes[2].set_ylabel("Tracking Err (rad)")
        axes[2].set_xlabel("Time (s)")

        if ref.onset is not None and ref.deadline is not None:
            for ax in axes:
                ax.axvline(ref.onset / cl.FS_OUT, color="black", ls="--", lw=1.0)
                ax.axvline(ref.deadline / cl.FS_OUT, color="tab:red", ls=":", lw=1.1)
                ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "closed_loop_example.png"))
        plt.close(fig)


def _replay_trace(
    ref: EpisodeRef,
    strategy: str,
    cfg: dict,
    spike_range_s: tuple[float, float],
    params: cl.PlantParams,
) -> dict:
    """重播單一回合之完整閉迴路訊號，供產出對照圖表。"""
    env = cl.ClosedLoopEnv(params=params)
    env.reset(seed=ref.seed, kind=ref.kind, spike_range_s=spike_range_s)
    tracker = OnlineFeatureTracker(window=W)
    state = n_warn = n_stop = n_ok = 0
    next_action = cl.NORMAL
    pause_until = -1
    latched_stop = False

    for k in range(cl.N):
        if latched_stop or k < pause_until:
            action = cl.STOP
        elif k == pause_until:
            action = cl.NORMAL
            tracker.reset()
            state = n_warn = n_stop = n_ok = 0
        else:
            action = next_action

        obs = env.step(action)
        if latched_stop or k < pause_until:
            next_action = cl.STOP
            continue

        hard_hit = abs(float(obs["current"])) > params.I_hard
        feats = tracker.update(float(obs["residual"]), float(obs["err"]))
        trig_stop = hard_hit
        if not trig_stop and feats is not None:
            warn_thr = cfg["warn_thr"]
            if strategy == "two_stage":
                n_stop = n_stop + 1 if any(feats[fk] > warn_thr[fk] for fk in FEAT_KEYS) else 0
                trig_stop = n_stop >= cfg["confirm"]
            elif strategy == "three_stage":
                stop_thr = cfg["stop_thr"]
                over_w = any(feats[fk] > warn_thr[fk] for fk in FEAT_KEYS)
                over_s = any(feats[fk] > stop_thr[fk] for fk in FEAT_KEYS)
                n_warn = n_warn + 1 if over_w else 0
                n_stop = n_stop + 1 if over_s else 0
                if n_stop >= cfg["confirm"]:
                    trig_stop = True
                elif state == 0 and n_warn >= cfg["confirm"]:
                    state = 1
                    n_ok = 0
                elif state == 1:
                    n_ok = n_ok + 1 if not over_w else 0
                    if n_ok >= RELEASE:
                        state = 0
                        n_ok = 0

        if trig_stop:
            if ref.kind != "normal" and ref.onset is not None and k >= ref.onset:
                latched_stop = True
                next_action = cl.STOP
            else:
                state = n_warn = n_stop = n_ok = 0
                restart_k = k + 1 + PAUSE_STEPS
                if ref.onset is not None:
                    restart_k = min(restart_k, ref.onset)
                pause_until = restart_k
                next_action = cl.STOP if k + 1 < pause_until else cl.NORMAL
            continue

        next_action = cl.DERATE if state == 1 else cl.NORMAL

    return env.history()


def check_equivalence(workers: int = 1) -> None:
    """使用 verify 種子比對「加速版」與「原本逐步算法」，任一項目不同即以非零碼離開。"""
    params = cl.PlantParams()
    spike_range_s = (0.5, 2.0)

    # verify 區段 (1000-1099)：基線 1000..1009；驗證 normal/gradual/severe 各 5 個 (1010..1024)
    base_seeds = list(range(1000, 1010))
    baseline = build_baseline(base_seeds, spike_range_s, iforest_seed=1000, params=params)
    refs: list[EpisodeRef] = []
    s_idx = 1010
    for kind in ("normal", "gradual", "severe"):
        for _ in range(5):
            refs.append(_build_episode_ref(s_idx, kind, spike_range_s, baseline, params))
            s_idx += 1

    # 刻意選用會實際觸發誤停機、降載、解除與故障後重確認的中等門檻
    cfgs = {
        "static_tuned": {"static_thr": 2.0},
        "blackbox": {"bb_thr": baseline["bb_thr_by_pct"][95]},
        "blackbox_hyst": {"bb_thr": baseline["bb_thr_by_pct"][95], "confirm": 10},
        "two_stage": {
            "warn_thr": baseline["thr_by_pct"][90],
            "stop_thr": {k: baseline["thr_by_pct"][90][k] * STOP_MULT for k in FEAT_KEYS},
            "confirm": 10,
        },
        "three_stage": {
            "warn_thr": baseline["thr_by_pct"][90],
            "stop_thr": {k: baseline["thr_by_pct"][90][k] * STOP_MULT for k in FEAT_KEYS},
            "confirm": 10,
        },
    }

    def _close(a: float, b: float, tol: float = 1e-9) -> bool:
        if math.isnan(a) and math.isnan(b):
            return True
        if math.isnan(a) or math.isnan(b):
            return False
        return abs(a - b) <= tol

    checked = 0
    for strat in STRATEGIES:
        cfg = cfgs[strat]
        collect = strat in ("two_stage", "three_stage")
        for ref in refs:
            ref_res, ref_evs = simulate_episode_reference(
                ref, strat, cfg, spike_range_s, baseline, params,
                collect_events=collect, return_trace=True,
            )
            fast_res, fast_evs = simulate_episode(
                ref, strat, cfg, spike_range_s, baseline, params,
                collect_events=collect, return_trace=True,
            )

            diffs: list[str] = []
            if ref_res["actions"] != fast_res["actions"]:
                first_bad = next(
                    (i for i, (a, b) in enumerate(zip(ref_res["actions"], fast_res["actions"])) if a != b),
                    min(len(ref_res["actions"]), len(fast_res["actions"])),
                )
                diffs.append(
                    f"actions mismatch at step {first_bad} (len {len(ref_res['actions'])} vs {len(fast_res['actions'])})"
                )
            if ref_res["first_fault_detect"] != fast_res["first_fault_detect"]:
                diffs.append(
                    f"first_fault_detect: ref={ref_res['first_fault_detect']} vs fast={fast_res['first_fault_detect']}"
                )
            for int_k in ("false_stop", "false_warn", "missed_gradual", "missed_severe", "missed_total", "started_in_derate"):
                if ref_res[int_k] != fast_res[int_k]:
                    diffs.append(f"{int_k}: ref={ref_res[int_k]} vs fast={fast_res[int_k]}")
            for flt_k in ("delay_ms", "unnecessary_derate_s", "post_onset_derate_s", "derate_s", "derate_nom_dist", "derate_act_dist"):
                if not _close(ref_res[flt_k], fast_res[flt_k]):
                    diffs.append(f"{flt_k}: ref={ref_res[flt_k]} vs fast={fast_res[flt_k]}")

            ref_cost = (
                COST_MISS * ref_res["missed_total"]
                + COST_FALSE_STOP * ref_res["false_stop"]
                + COST_FALSE_WARN * ref_res["false_warn"]
                + COST_DERATE_PER_S * ref_res["unnecessary_derate_s"]
            )
            fast_cost = (
                COST_MISS * fast_res["missed_total"]
                + COST_FALSE_STOP * fast_res["false_stop"]
                + COST_FALSE_WARN * fast_res["false_warn"]
                + COST_DERATE_PER_S * fast_res["unnecessary_derate_s"]
            )
            if not _close(ref_cost, fast_cost):
                diffs.append(f"episode_cost: ref={ref_cost} vs fast={fast_cost}")

            if len(ref_evs) != len(fast_evs):
                diffs.append(f"events_len: ref={len(ref_evs)} vs fast={len(fast_evs)}")
            else:
                for ei, (ea, eb) in enumerate(zip(ref_evs, fast_evs)):
                    for ek in ("t_idx", "action", "event_note", "true_cause", "trigger_source", "primary_feature", "consistent"):
                        if ea[ek] != eb[ek]:
                            diffs.append(f"event[{ei}].{ek}: ref={ea[ek]} vs fast={eb[ek]}")

            if diffs:
                print(
                    f"[EQUIV FAIL] strategy={strat} seed={ref.seed} kind={ref.kind}: " + "; ".join(diffs),
                    file=sys.stderr,
                )
                sys.exit(1)
            checked += 1

    # 若指定 workers > 1，同時驗證單核與多核加速版評估結果完全一致
    if workers > 1:
        with mp.Pool(
            processes=workers,
            initializer=_init_eval_worker,
            initargs=(spike_range_s, baseline, params, refs, refs),
        ) as eval_pool:
            for strat in STRATEGIES:
                cfg = cfgs[strat]
                collect = strat in ("two_stage", "three_stage")
                m1, e1 = evaluate_strategy(refs, strat, cfg, spike_range_s, baseline, params, collect_events=collect)
                mw, ew = evaluate_strategy(
                    refs, strat, cfg, spike_range_s, baseline, params,
                    collect_events=collect, pool=eval_pool, dataset_name="test", workers=workers,
                )
                for k in m1:
                    if isinstance(m1[k], str):
                        if m1[k] != mw[k]:
                            print(f"[MP FAIL] strategy={strat} field={k}: {m1[k]} vs {mw[k]}", file=sys.stderr)
                            sys.exit(1)
                    elif not _close(float(m1[k]), float(mw[k])):
                        print(f"[MP FAIL] strategy={strat} field={k}: {m1[k]} vs {mw[k]}", file=sys.stderr)
                        sys.exit(1)
                if len(e1) != len(ew):
                    print(
                        f"[MP FAIL] strategy={strat} events length mismatch: {len(e1)} vs {len(ew)}",
                        file=sys.stderr,
                    )
                    sys.exit(1)
                for ei, (ev1, evw) in enumerate(zip(e1, ew)):
                    if ev1.keys() != evw.keys():
                        print(
                            f"[MP FAIL] strategy={strat} event[{ei}] keys mismatch: {sorted(ev1.keys())} vs {sorted(evw.keys())}",
                            file=sys.stderr,
                        )
                        sys.exit(1)
                    for fk in ev1:
                        v1, vw = ev1[fk], evw[fk]
                        if isinstance(v1, float) and isinstance(vw, float):
                            same = _close(v1, vw)
                        else:
                            same = v1 == vw
                        if not same:
                            print(
                                f"[MP FAIL] strategy={strat} event[{ei}] field={fk}: {v1!r} vs {vw!r}",
                                file=sys.stderr,
                            )
                            sys.exit(1)

    print(
        f"[EQUIV PASS] 已驗證 {checked} 組 (5 策略 × 15 verify 回合；normal/gradual/severe 各 5 個)，"
        f"加速版與逐步參考版完全一致"
        + (f"，且 workers={workers} 與單核結果完全一致。" if workers > 1 else "。")
    )


def run_experiment(quick: bool, out_dir: str, workers: int) -> None:
    params = cl.PlantParams()
    if quick:
        # --quick 嚴格限用 verify 區段 (1000-1099) 內互不重疊的種子，絕不碰正式 tune/test 區段
        seeds = [0]
        n_base = 10   # 1000..1009 (10)
        n_tune = 20   # 1010..1049 (20 normal + 14 gradual + 6 severe = 40)
        n_test = 20   # 1050..1089 (20 normal + 14 gradual + 6 severe = 40)
    else:
        seeds = OUTER_SEEDS
        n_base = 30
        n_tune = 60
        n_test = 150

    raw_rows: list[dict] = []
    all_attr_events: list[dict] = []
    example_pair: tuple[EpisodeRef, dict, dict, dict] | None = None

    for sp_idx, (sp_label, spike_range_s) in enumerate(cl.SPIKE_RANGES.items()):
        for s_pos, outer_seed in enumerate(seeds):
            if quick:
                base_start = cl.SEED_RANGES["verify"][0]
                tune_start = base_start + 10
                test_start = base_start + 50
                iforest_seed = base_start + sp_idx
                assert test_start + 40 - 1 <= cl.SEED_RANGES["verify"][1]
            else:
                block = outer_seed * len(cl.SPIKE_RANGES) + sp_idx
                base_start = cl.SEED_RANGES["baseline"][0] + block * 50
                tune_start = cl.SEED_RANGES["tune"][0] + block * 200
                test_start = cl.SEED_RANGES["test"][0] + block * 400
                iforest_seed = base_start

            base_seeds = list(range(base_start, base_start + n_base))
            baseline = build_baseline(base_seeds, spike_range_s, iforest_seed=iforest_seed, params=params)
            tune_refs = make_episode_refs(tune_start, n_tune, spike_range_s, baseline, params, workers=workers)
            test_refs = make_episode_refs(test_start, n_test, spike_range_s, baseline, params, workers=workers)

            if workers > 1:
                with mp.Pool(
                    processes=workers,
                    initializer=_init_eval_worker,
                    initargs=(spike_range_s, baseline, params, tune_refs, test_refs),
                ) as eval_pool:
                    chosen = tune_strategies(
                        tune_refs, spike_range_s, baseline, params, pool=eval_pool, workers=workers
                    )
                    eval_by_strat = {}
                    for strat in STRATEGIES:
                        cfg, _ = chosen[strat]
                        collect = strat in ("two_stage", "three_stage")
                        eval_by_strat[strat] = evaluate_strategy(
                            refs=test_refs,
                            strategy=strat,
                            cfg=cfg,
                            spike_range_s=spike_range_s,
                            baseline=baseline,
                            params=params,
                            collect_events=collect,
                            pool=eval_pool,
                            dataset_name="test",
                            workers=workers,
                        )
            else:
                chosen = tune_strategies(tune_refs, spike_range_s, baseline, params)
                eval_by_strat = {}
                for strat in STRATEGIES:
                    cfg, _ = chosen[strat]
                    collect = strat in ("two_stage", "three_stage")
                    eval_by_strat[strat] = evaluate_strategy(
                        refs=test_refs,
                        strategy=strat,
                        cfg=cfg,
                        spike_range_s=spike_range_s,
                        baseline=baseline,
                        params=params,
                        collect_events=collect,
                    )

            static_fs = eval_by_strat["static_tuned"][0]["false_stop"]
            seed_results: list[dict] = []
            for strat in STRATEGIES:
                _, param_str = chosen[strat]
                metrics, evs = eval_by_strat[strat]
                for e in evs:
                    e["spike"] = sp_label
                    e["outer_seed"] = outer_seed
                all_attr_events.extend(evs)

                red_pct = (1.0 - metrics["false_stop"] / static_fs) * 100.0 if static_fs else float("nan")
                goal_pass = (not math.isnan(red_pct) and red_pct >= 40.0) and (metrics["miss_rate_severe"] < 0.05)

                def _r(v: float, nd: int = 1) -> float:
                    return round(v, nd) if not math.isnan(v) else float("nan")

                seed_results.append({
                    "spike": sp_label,
                    "outer_seed": outer_seed,
                    "strategy": strat,
                    "is_proposal_strategy": strat != "blackbox_hyst",
                    "params": param_str,
                    "false_stop": metrics["false_stop"],
                    "false_stop_red_vs_static_tuned_pct": _r(red_pct, 1),
                    "false_warn": metrics["false_warn"],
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
                })

            raw_rows.extend(seed_results)

            # 取第一組 (0.3-1.0s, seed=0) 的第一個 gradual 樣本做閉迴路對照圖
            if sp_idx == 0 and s_pos == 0:
                grad_ref = next((r for r in test_refs if r.kind == "gradual"), None)
                if grad_ref is not None:
                    run_nom = cl.run_episode(seed=grad_ref.seed, kind="gradual", policy=None, spike_range_s=spike_range_s, params=params)
                    run_two = _replay_trace(grad_ref, "two_stage", chosen["two_stage"][0], spike_range_s, params)
                    run_three = _replay_trace(grad_ref, "three_stage", chosen["three_stage"][0], spike_range_s, params)
                    example_pair = (grad_ref, run_nom, run_two, run_three)

            print(f"done spike={sp_label} outer_seed={outer_seed}", flush=True)

    # 彙總各種子平均
    agg_rows: list[dict] = []
    for sp_label in cl.SPIKE_RANGES:
        static_grp = [r for r in raw_rows if r["spike"] == sp_label and r["strategy"] == "static_tuned"]
        st_fs_mean = float(np.mean([r["false_stop"] for r in static_grp]))
        for strat in STRATEGIES:
            grp = [r for r in raw_rows if r["spike"] == sp_label and r["strategy"] == strat]
            fs_mean = float(np.mean([r["false_stop"] for r in grp]))
            red_mean = (1.0 - fs_mean / st_fs_mean) * 100.0 if st_fs_mean > 0 else float("nan")
            sev_mean = float(np.mean([r["miss_rate_severe"] for r in grp]))
            grad_mean = float(np.mean([r["miss_rate_gradual"] for r in grp]))
            ov_mean = float(np.mean([r["miss_rate_overall"] for r in grp]))

            def _nanmean_round(key: str, nd: int = 1) -> float:
                vals = [r[key] for r in grp if not math.isnan(r[key])]
                return round(float(np.mean(vals)), nd) if vals else float("nan")

            goal_mean = (not math.isnan(red_mean) and red_mean >= 40.0) and (sev_mean < 0.05)

            agg_rows.append({
                "spike": sp_label,
                "strategy": strat,
                "is_proposal_strategy": strat != "blackbox_hyst",
                "false_stop_mean": round(fs_mean, 1),
                "false_stop_red_vs_static_tuned_pct": round(red_mean, 1) if not math.isnan(red_mean) else float("nan"),
                "false_warn_mean": round(float(np.mean([r["false_warn"] for r in grp])), 1),
                "started_in_derate_count_mean": round(float(np.mean([r["started_in_derate_count"] for r in grp])), 1),
                "started_in_derate_count_sum": sum(r["started_in_derate_count"] for r in grp),
                "miss_rate_gradual_mean": round(grad_mean, 4),
                "miss_rate_severe_mean": round(sev_mean, 4),
                "miss_rate_overall_mean": round(ov_mean, 4),
                "delay_gradual_ms_mean": _nanmean_round("delay_gradual_ms_mean", 1),
                "delay_gradual_ms_p95_mean": _nanmean_round("delay_gradual_ms_p95", 1),
                "delay_severe_ms_mean": _nanmean_round("delay_severe_ms_mean", 1),
                "delay_severe_ms_p95_mean": _nanmean_round("delay_severe_ms_p95", 1),
                "delay_ms_mean": _nanmean_round("delay_ms_mean", 1),
                "delay_ms_p95_mean": _nanmean_round("delay_ms_p95", 1),
                "unnecessary_derate_seconds_mean": round(float(np.mean([r["unnecessary_derate_seconds"] for r in grp])), 2),
                "unnecessary_derate_cost_mean": round(float(np.mean([r["unnecessary_derate_cost"] for r in grp])), 1),
                "post_onset_derate_seconds_mean": round(float(np.mean([r["post_onset_derate_seconds"] for r in grp])), 2),
                "derate_seconds_mean": round(float(np.mean([r["derate_seconds"] for r in grp])), 2),
                "distance_loss_rad_mean": round(float(np.mean([r["distance_loss_rad"] for r in grp])), 1),
                "distance_loss_pct_mean": round(float(np.mean([r["distance_loss_pct_during_derate"] for r in grp])), 1),
                "total_cost_mean": round(float(np.mean([r["total_cost"] for r in grp])), 1),
                "total_cost_0p5x_mean": round(float(np.mean([r["total_cost_derate_0p5x"] for r in grp])), 1),
                "total_cost_2x_mean": round(float(np.mean([r["total_cost_derate_2x"] for r in grp])), 1),
                "goal_pass_count": f"{sum(1 for r in grp if r['goal_pass'])}/{len(grp)}",
                "goal_pass_mean": goal_mean,
            })

    attr_rows = summarize_attribution(all_attr_events)
    failure_checks = evaluate_failure_criteria(agg_rows, all_attr_events)

    os.makedirs(out_dir, exist_ok=True)
    _write_csv(os.path.join(out_dir, "results.csv"), raw_rows)
    _write_csv(os.path.join(out_dir, "summary_agg.csv"), agg_rows)
    _write_csv(os.path.join(out_dir, "attribution.csv"), attr_rows)
    _write_csv(os.path.join(out_dir, "attribution_events.csv"), all_attr_events)
    make_plots(out_dir, agg_rows, attr_rows, example_pair)

    def _fmt_pair(m_val: float, p_val: float) -> str:
        ms = "-" if math.isnan(m_val) else f"{m_val:.0f}"
        ps = "-" if math.isnan(p_val) else f"{p_val:.0f}"
        return f"{ms}/{ps}"

    lines: list[str] = []
    if quick:
        lines += [
            "# 【快速檢查，不是正式結果】exp010 閉迴路保護策略比較結果",
            "",
            "> **快速檢查，不是正式結果**：本報告僅使用 `verify` 種子區段（`1000–1099`）之小樣本進行流程與程式檢查，不代表正式實驗結果，亦未使用正式 `tune`/`test` 種子。",
            "",
        ]
    else:
        lines += [
            f"# exp010 閉迴路保護策略比較結果（seeds={len(seeds)}, workers={workers}）",
            "",
        ]

    lines += [
        f"測試集每種子：正常 {n_test} 次、gradual {int(n_test * 0.7)} 次、severe {int(n_test * 0.3)} 次；"
        f"滑動視窗 W={W}（0.20 s），停機處置採 exp007 `new_1s`（暫停 {PAUSE_S:g} s 後重啟）。",
        f"代價設定（做法 A，執行前決定）：漏報 {COST_MISS:g}、誤停機 {COST_FALSE_STOP:g}、誤降載預警 {COST_FALSE_WARN:g}；"
        f"降載產出損失主設定 {COST_DERATE_PER_S:g}/s **僅計入不必要降載秒數**（正常全程 + 故障 onset 前），故障後（step >= onset）降載秒數另欄列出但不計入總代價。",
        "註：`blackbox_hyst` 為補充公平對照（非研究計畫原列四種策略之一）。",
        "",
        "## 主要策略比較（各種子平均）",
        "",
        "| 換載組 | 策略 | 誤停機 | 相對 static_tuned | 誤預警 | gradual 漏報 | severe 漏報 | 整體漏報 | gradual 延遲平均/P95 (ms) | severe 延遲平均/P95 (ms) | 不必要降載 (s / 損失) | 故障後降載 (s) | 距離損失 (rad) | onset已在DERATE (總計) | 總代價 (1x) | 達標 (減≥40%且sev<5%) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in agg_rows:
        tag = " (補充)" if not r["is_proposal_strategy"] else ""
        red_s = (
            "-"
            if r["strategy"] == "static_tuned" or math.isnan(r["false_stop_red_vs_static_tuned_pct"])
            else f"{r['false_stop_red_vs_static_tuned_pct']:+.1f}%"
        )
        dg = _fmt_pair(r["delay_gradual_ms_mean"], r["delay_gradual_ms_p95_mean"])
        ds = _fmt_pair(r["delay_severe_ms_mean"], r["delay_severe_ms_p95_mean"])
        unnec_s = f"{r['unnecessary_derate_seconds_mean']:.1f} / {r['unnecessary_derate_cost_mean']:.1f}"
        der_at_on = f"{r['started_in_derate_count_sum']}"
        goal_s = f"{'YES' if r['goal_pass_mean'] else 'NO'} ({r['goal_pass_count']})"
        lines.append(
            f"| {r['spike']} | {r['strategy']}{tag} | {r['false_stop_mean']:.1f} | {red_s} | {r['false_warn_mean']:.1f} | "
            f"{r['miss_rate_gradual_mean']:.3f} | {r['miss_rate_severe_mean']:.3f} | {r['miss_rate_overall_mean']:.3f} | "
            f"{dg} | {ds} | {unnec_s} | {r['post_onset_derate_seconds_mean']:.1f} | {r['distance_loss_rad_mean']:.0f} | "
            f"{der_at_on} | {r['total_cost_mean']:.0f} | {goal_s} |"
        )

    lines += [
        "",
        "## 降載產出代價敏感度（做法 A：僅計不必要降載；不重調參數）",
        "",
        "| 換載組 | 策略 | 不必要降載 (s) | 故障後降載 (s) | 0.5x (1.0/s) | 1.0x (2.0/s) | 2.0x (4.0/s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in agg_rows:
        if r["strategy"] in ("two_stage", "three_stage"):
            lines.append(
                f"| {r['spike']} | {r['strategy']} | {r['unnecessary_derate_seconds_mean']:.1f} | "
                f"{r['post_onset_derate_seconds_mean']:.1f} | {r['total_cost_0p5x_mean']:.0f} | "
                f"{r['total_cost_mean']:.0f} | {r['total_cost_2x_mean']:.0f} |"
            )

    lines += [
        "",
        "## 可解釋歸因一致率（`two_stage` 與 `three_stage`；`I_hard` 觸發單獨列計，不納入分子分母）",
        "",
        "| 換載組 | 策略 | 真正原因 | 總事件數 | I_hard 觸發 | 特徵觸發數 (分母) | 主特徵 (rms / var / err_rate) | 一致率 (不含 I_hard) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in attr_rows:
        cp = "-" if math.isnan(r["consistency_pct"]) else f"{r['consistency_pct']:.1f}% ({r['consistent_count']}/{r['consistency_denom']})"
        dist_s = f"{r['primary_rms_resid']} / {r['primary_var_resid']} / {r['primary_err_rate']}"
        lines.append(
            f"| {r['spike']} | {r['strategy']} | {r['true_cause']} | {r['n_events']} | "
            f"{r['n_trigger_ihard']} | {r['n_trigger_features']} | {dist_s} | {cp} |"
        )

    lines += [
        "",
        "## 計畫量化目標與事前失敗判定自動檢查",
        "",
        "### `three_stage` 計畫量化目標逐組檢查（誤停機減少 ≥ 40% 且 `severe` 漏報率 < 5%）",
        "",
        "| 換載組 | 相對 static_tuned 誤停機減少 | severe 漏報率 | 各種子達標數 | 整體平均達標 |",
        "|---|---|---|---|---|",
    ]
    for sp_label in cl.SPIKE_RANGES:
        r3 = next(r for r in agg_rows if r["spike"] == sp_label and r["strategy"] == "three_stage")
        red_s = "-" if math.isnan(r3["false_stop_red_vs_static_tuned_pct"]) else f"{r3['false_stop_red_vs_static_tuned_pct']:+.1f}%"
        lines.append(
            f"| {sp_label} | {red_s} | {r3['miss_rate_severe_mean'] * 100.0:.2f}% | "
            f"{r3['goal_pass_count']} | {'PASS' if r3['goal_pass_mean'] else 'FAIL'} |"
        )

    lines += [
        "",
        "### 事前失敗判定自動檢查（1–4 條）",
        "",
    ]
    if quick:
        lines.append("> 註：以下為 `--quick` 小樣本之流程檢查結果，正式失敗判定須以完整 5 種子輸出為準。")
        lines.append("")
    lines += [
        "| 編號 | 失敗判定項目 | 結果 | 檢驗數據 |",
        "|---|---|---|---|",
    ]
    for fc in failure_checks:
        status = "TRIGGERED（觸發）" if fc["triggered"] else "NOT TRIGGERED（未觸發）"
        lines.append(f"| {fc['id']} | {fc['name']} | {status} | {fc['detail']} |")

    lines += [
        "",
        "圖表輸出：`cost_and_false_stop.png`、`derate_sensitivity.png`、`attribution_consistency.png`、`closed_loop_example.png`。",
    ]
    summary = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary)
    print(summary)


def main() -> None:
    ap = argparse.ArgumentParser(description="exp010: 閉迴路保護策略比較與可解釋歸因分析")
    ap.add_argument("--quick", action="store_true", help="快速檢查模式（只用 verify 區段 1000–1099，輸出至 results/exp010/quick/）")
    ap.add_argument("--out", default=None, help="輸出資料夾（未指定時：正式為 results/exp010，--quick 為 results/exp010/quick）")
    ap.add_argument("--workers", type=int, default=1, help="multiprocessing 工作行程數（預設 1；結果與核心數無關）")
    ap.add_argument("--check-equiv", action="store_true", help="以 verify 種子驗證加速版與逐步參考版完全等價後結束")
    args = ap.parse_args()

    workers = max(1, int(args.workers))
    if args.check_equiv:
        check_equivalence(workers=workers)
        return

    out_dir = args.out if args.out is not None else (os.path.join("results", "exp010", "quick") if args.quick else os.path.join("results", "exp010"))
    run_experiment(quick=args.quick, out_dir=out_dir, workers=workers)


if __name__ == "__main__":
    main()
