"""exp008: 去載波雙相 WPD 頻帶能量與物理邊帶特徵之嚴格跨軸承（LOBO / LOCO）可分性檢驗

依 docs/survey/mcsa-paderborn.md「實驗設計 #1」實作：
  1. 同時讀取 Paderborn 相電流雙相（phase_current_1, phase_current_2）與轉速（speed）。
  2. 對照四組純內部訊號特徵：
     - B0：現行單相基準（rms_resid, var_resid, err_rate，重用 src/paderborn.py）
     - F1：去基頻載波＋雙相正交合成幅值＋3 層 db4 WPD 相對能量比（8 頻帶）
     - F2：依 speed 推算轉頻 fr 與 6203 BPFO/BPFI 對應 Hilbert 包絡譜及電流邊帶能量比
     - F1+F2：F1 與 F2 合併特徵
  3. 嚴格防洩漏切分協議：
     - Protocol A (LOBO)：每次留出 1 顆完整實體軸承（所有工況與視窗進測試集）
     - Protocol B (LOBO × LOCO)：同時留出 1 顆軸承與 1 種工況
     - 基線正規化對照：原始特徵（raw）vs. 訓練折同工況健康基線正規化（cond_norm）
  4. 評估模型與稽核：
     - 單特徵可解釋門檻（訓練折選定最佳特徵與方向：健康 95% 分位數門檻 / 訓練最佳 Balanced Acc 門檻）
     - 淺層可解釋模型（L2-Logistic Regression / 深度受限 Random Forest）
     - Bearing-ID 線性探針稽核（僅用健康軸承於跨工況切分下測試軸承身分可恢復性）
     - 單視窗（0.2 s）CPU 推論延遲測試

用法：
  python src/exp008.py --quick    # 快速驗證（每顆軸承每工況抽樣最多 2 個檔案）
  python src/exp008.py            # 完整實驗（輸出至 results/exp008/）
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal, stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

try:
    import paderborn as pb
except ImportError:
    from src import paderborn as pb


FS_CURRENT = pb.FS_CURRENT
WINDOW_SEC = pb.WINDOW_SEC
HOP_SEC = pb.HOP_SEC

# 標準 6203 深溝滾珠軸承幾何階次（8 滾珠、節徑 28.55 mm、球徑 6.75 mm、接觸角 0 度）
BPFO_ORDER = 3.054
BPFI_ORDER = 4.946

# 正交 Daubechies-4 (db4) 分解低通濾波器係數（長度 8，L2 範數 1，總和 sqrt(2)）
DB4_LO = np.array(
    [
        -0.010597401784997278,
        0.032883011666982945,
        0.030841381835986965,
        -0.18703481171888114,
        -0.02798376941698385,
        0.6308807679295904,
        0.7148465705525415,
        0.23037781330885523,
    ],
    dtype=np.float64,
)
DB4_HI = np.array([((-1) ** k) * DB4_LO[7 - k] for k in range(8)], dtype=np.float64)

B0_FEATS = ["rms_resid", "var_resid", "err_rate"]
WPD_BAND_NAMES = [f"wpd_e{i}" for i in range(8)]
F1_FEATS = ["dual_resid_rms", "dual_resid_ratio", "dual_resid_kurt"] + WPD_BAND_NAMES
F2_FEATS = [
    "env_bpfo_ratio",
    "env_bpfi_ratio",
    "env_fr_ratio",
    "env_fault_total_ratio",
    "spec_sb_bpfo_ratio",
    "spec_sb_bpfi_ratio",
]
ALL_FEATS = B0_FEATS + F1_FEATS + F2_FEATS

FEAT_GROUPS: dict[str, list[str]] = {
    "B0": B0_FEATS,
    "F1": F1_FEATS,
    "F2": F2_FEATS,
    "F1+F2": F1_FEATS + F2_FEATS,
}


def load_dual_signals(mat_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """讀取單一 Paderborn .mat 檔中的雙相電流與轉速訊號。"""
    from scipy.io import loadmat

    mat = loadmat(mat_path, simplify_cells=True)
    channels = pb._extract_y_channels(mat)

    if "phase_current_1" not in channels or "phase_current_2" not in channels:
        raise KeyError(
            f"{mat_path} 缺少 phase_current_1 / phase_current_2，可用頻道：{list(channels)}"
        )
    spd_key = next((k for k in ["speed", "Speed"] if k in channels), None)
    if spd_key is None:
        raise KeyError(f"{mat_path} 缺少 speed 頻道，可用頻道：{list(channels)}")

    i1 = channels["phase_current_1"]
    i2 = channels["phase_current_2"]
    n_cur = min(len(i1), len(i2))
    return i1[:n_cur], i2[:n_cur], channels[spd_key]


def select_records(
    records: list[pb.BearingRecord],
    rng: np.random.Generator,
    quick: bool,
    quick_per_bearing_cond: int = 2,
) -> list[pb.BearingRecord]:
    """在 --quick 模式下對每顆軸承每個工況抽樣固定檔案數，保留全部軸承與工況結構。"""
    if not quick:
        return records

    grouped: dict[tuple[str, str], list[pb.BearingRecord]] = {}
    for rec in records:
        grouped.setdefault((rec.bearing_code, rec.condition), []).append(rec)

    selected: list[pb.BearingRecord] = []
    for key in sorted(grouped):
        items = list(grouped[key])
        rng.shuffle(items)
        selected.extend(items[:quick_per_bearing_cond])
    selected.sort(key=lambda r: (r.label, r.bearing_code, r.condition, r.filename))
    return selected


def remove_carrier_batch(wins: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    """對視窗批次 (n_win, w_len) 去除直流與供電基頻載波，回傳殘差與估測基頻。"""
    n_win, n_samp = wins.shape
    x = wins - np.mean(wins, axis=1, keepdims=True)
    hann = np.hanning(n_samp)
    freqs = np.fft.rfftfreq(n_samp, d=1.0 / fs)
    spec = np.abs(np.fft.rfft(x * hann[None, :], axis=1))

    band_mask = (freqs >= 10.0) & (freqs <= 400.0)
    band_indices = np.flatnonzero(band_mask)
    t = np.arange(n_samp, dtype=np.float64) / fs

    residuals = np.empty_like(x)
    f_est = np.zeros(n_win, dtype=np.float64)

    for idx in range(n_win):
        sig = x[idx]
        if float(np.max(np.abs(sig))) < 1e-12:
            residuals[idx] = sig
            continue

        row_spec = spec[idx]
        k_local = int(np.argmax(row_spec[band_indices]))
        k = int(band_indices[k_local])

        # 拋物線內插修正頻譜峰值，降低柵欄效應誤差
        delta = 0.0
        if 0 < k < len(row_spec) - 1:
            denom = float(row_spec[k - 1] - 2.0 * row_spec[k] + row_spec[k + 1])
            if abs(denom) > 1e-12:
                delta = float(np.clip(0.5 * (row_spec[k - 1] - row_spec[k + 1]) / denom, -0.5, 0.5))
        fe = float((k + delta) * fs / n_samp)
        f_est[idx] = fe

        # 最小平方法投影扣除基頻正弦分量（減少後續 IIR 陷波邊界暫態）
        angle = 2.0 * np.pi * fe * t
        basis = np.column_stack([np.cos(angle), np.sin(angle)])
        coef, _, _, _ = np.linalg.lstsq(basis, sig, rcond=None)
        sig_clean = sig - (coef[0] * basis[:, 0] + coef[1] * basis[:, 1])

        # 再以窄頻零相位陷波器（Q=15）抑制轉速微幅波動造成的基頻展寬
        if 15.0 < fe < 0.45 * fs:
            b, a = signal.iirnotch(fe, Q=15.0, fs=fs)
            sig_clean = signal.filtfilt(b, a, sig_clean)

        residuals[idx] = sig_clean

    return residuals, f_est


def _dwt_step(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """對 2D 陣列 (n_win, L) 沿最後軸進行單層正交 db4 週期邊界小波分解。"""
    n_len = arr.shape[1]
    if n_len % 2 == 1:
        arr = arr[:, :-1]
    pad = len(DB4_LO) - 1
    arr_pad = np.concatenate([arr[:, -pad:], arr], axis=1)
    lo = signal.lfilter(DB4_LO, [1.0], arr_pad, axis=1)[:, pad::2]
    hi = signal.lfilter(DB4_HI, [1.0], arr_pad, axis=1)[:, pad::2]
    return lo, hi


def wpd_level3_energies(x: np.ndarray) -> np.ndarray:
    """計算 3 層 db4 小波封包分解之 8 個末端頻帶能量（依頻率由低至高排序）。"""
    l1, h1 = _dwt_step(x)
    ll, lh = _dwt_step(l1)
    hl, hh = _dwt_step(h1)

    lll, llh = _dwt_step(ll)
    lhl, lhh = _dwt_step(lh)
    hhl, hhh = _dwt_step(hh)
    hlh, hll = _dwt_step(hl)

    # Gray-code 頻率順序對應 [0-4, 4-8, 8-12, 12-16, 16-20, 20-24, 24-28, 28-32] kHz
    nodes = [lll, llh, lhh, lhl, hhl, hhh, hlh, hll]
    energies = np.column_stack([np.sum(node ** 2, axis=1) for node in nodes])
    return energies


def _band_mask(freqs: np.ndarray, targets: list[float], f_min: float = 5.0, f_max: float = 500.0) -> np.ndarray:
    """建立目標頻率群之窄頻帶遮罩（寬度 max(5 Hz, 8% * f_target)）。"""
    mask = np.zeros(len(freqs), dtype=bool)
    for ft in targets:
        if f_min <= ft <= f_max:
            bw = max(5.0, 0.08 * ft)
            mask |= np.abs(freqs - ft) <= bw
    return mask


def compute_f2_batch(
    res1: np.ndarray,
    res2: np.ndarray,
    fe1: np.ndarray,
    fe2: np.ndarray,
    speed_rpms: np.ndarray,
    fs: int,
) -> dict[str, np.ndarray]:
    """計算 F2：轉速對齊之 Hilbert 包絡譜與電流邊帶能量比。"""
    n_win, n_samp = res1.shape
    hann = np.hanning(n_samp)[None, :]
    freqs = np.fft.rfftfreq(n_samp, d=1.0 / fs)
    tot_mask = (freqs >= 5.0) & (freqs <= 500.0)

    # 兩相去載波殘差之 Hilbert 包絡去直流功率譜
    env1 = np.abs(signal.hilbert(res1, axis=1))
    env2 = np.abs(signal.hilbert(res2, axis=1))
    env1 = env1 - np.mean(env1, axis=1, keepdims=True)
    env2 = env2 - np.mean(env2, axis=1, keepdims=True)
    p_env = (
        np.abs(np.fft.rfft(env1 * hann, axis=1)) ** 2
        + np.abs(np.fft.rfft(env2 * hann, axis=1)) ** 2
    )

    # 兩相去載波電流直接頻譜（用於提取 fe ± BPFO/BPFI 邊帶能量）
    p_cur = (
        np.abs(np.fft.rfft(res1 * hann, axis=1)) ** 2
        + np.abs(np.fft.rfft(res2 * hann, axis=1)) ** 2
    )

    out = {k: np.zeros(n_win, dtype=np.float64) for k in F2_FEATS}
    for i in range(n_win):
        fr = float(speed_rpms[i]) / 60.0
        if fr < 0.5:
            continue

        f_bpfo = BPFO_ORDER * fr
        f_bpfi = BPFI_ORDER * fr
        fe = 0.5 * (float(fe1[i]) + float(fe2[i]))

        pe = p_env[i]
        pc = p_cur[i]
        e_env_tot = float(np.sum(pe[tot_mask])) + 1e-12
        e_cur_tot = float(np.sum(pc[tot_mask])) + 1e-12

        m_bpfo = _band_mask(freqs, [f_bpfo, 2.0 * f_bpfo])
        m_bpfi = _band_mask(freqs, [f_bpfi, f_bpfi - fr, f_bpfi + fr, 2.0 * f_bpfi])
        m_fr = _band_mask(freqs, [fr, 2.0 * fr])

        r_bpfo = float(np.sum(pe[m_bpfo])) / e_env_tot
        r_bpfi = float(np.sum(pe[m_bpfi])) / e_env_tot
        r_fr = float(np.sum(pe[m_fr])) / e_env_tot

        m_sb_bpfo = _band_mask(freqs, [abs(fe - f_bpfo), fe + f_bpfo])
        m_sb_bpfi = _band_mask(freqs, [abs(fe - f_bpfi), fe + f_bpfi])

        out["env_bpfo_ratio"][i] = r_bpfo
        out["env_bpfi_ratio"][i] = r_bpfi
        out["env_fr_ratio"][i] = r_fr
        out["env_fault_total_ratio"][i] = r_bpfo + r_bpfi
        out["spec_sb_bpfo_ratio"][i] = float(np.sum(pc[m_sb_bpfo])) / e_cur_tot
        out["spec_sb_bpfi_ratio"][i] = float(np.sum(pc[m_sb_bpfi])) / e_cur_tot

    return out


def compute_exp008_file_features(
    i1: np.ndarray,
    i2: np.ndarray,
    speed: np.ndarray,
    fs: int = FS_CURRENT,
    window_sec: float = WINDOW_SEC,
    hop_sec: float = HOP_SEC,
) -> dict[str, np.ndarray]:
    """對單一 .mat 檔計算 B0、F1、F2 全部分組之滑動視窗特徵。"""
    b0 = pb.compute_window_features(i1, speed, fs_current=fs, window_sec=window_sec, hop_sec=hop_sec)

    w_cur = min(int(round(window_sec * fs)), len(i1))
    hop_cur = max(1, int(round(hop_sec * fs)))
    wins1 = sliding_window_view(i1, w_cur)[::hop_cur]
    wins2 = sliding_window_view(i2, w_cur)[::hop_cur]
    n_win = len(wins1)

    # 依取樣點比例對齊每個視窗對應的轉速中位數（rpm）
    speed_rpms = np.zeros(n_win, dtype=np.float64)
    n_spd = len(speed)
    n_cur = max(len(i1), 1)
    for j in range(n_win):
        s_start = int(round((j * hop_cur) * n_spd / n_cur))
        s_end = max(s_start + 1, int(round((j * hop_cur + w_cur) * n_spd / n_cur)))
        seg = speed[min(s_start, n_spd - 1) : min(s_end, n_spd)]
        speed_rpms[j] = float(np.median(np.abs(seg))) if len(seg) > 0 else 0.0

    # F1：雙相去基頻載波＋雙相合成瞬時幅值統計＋3 層 WPD 相對能量比
    res1, fe1 = remove_carrier_batch(wins1, fs=fs)
    res2, fe2 = remove_carrier_batch(wins2, fs=fs)

    raw_mag = np.sqrt((wins1 - np.mean(wins1, axis=1, keepdims=True)) ** 2 + (wins2 - np.mean(wins2, axis=1, keepdims=True)) ** 2)
    raw_dual_rms = np.sqrt(np.mean(raw_mag ** 2, axis=1)) + 1e-12

    dual_mag = np.sqrt(res1 ** 2 + res2 ** 2)
    dual_resid_rms = np.sqrt(np.mean(dual_mag ** 2, axis=1))
    dual_resid_ratio = dual_resid_rms / raw_dual_rms
    dual_resid_kurt = stats.kurtosis(dual_mag, axis=1, fisher=False, bias=True)
    dual_resid_kurt = np.nan_to_num(dual_resid_kurt, nan=0.0, posinf=0.0, neginf=0.0)

    e_wpd = wpd_level3_energies(res1) + wpd_level3_energies(res2)
    e_wpd_tot = np.sum(e_wpd, axis=1, keepdims=True) + 1e-12
    wpd_ratios = e_wpd / e_wpd_tot

    # F2：Hilbert 包絡譜與直接電流邊帶能量比
    f2 = compute_f2_batch(res1, res2, fe1, fe2, speed_rpms, fs=fs)

    feats: dict[str, np.ndarray] = dict(b0)
    feats["dual_resid_rms"] = dual_resid_rms
    feats["dual_resid_ratio"] = dual_resid_ratio
    feats["dual_resid_kurt"] = dual_resid_kurt
    for idx, bname in enumerate(WPD_BAND_NAMES):
        feats[bname] = wpd_ratios[:, idx]
    feats.update(f2)
    return feats


def benchmark_single_window_latency(
    i1: np.ndarray,
    i2: np.ndarray,
    speed: np.ndarray,
    fs: int = FS_CURRENT,
    window_sec: float = WINDOW_SEC,
    n_repeats: int = 30,
) -> dict[str, tuple[float, float]]:
    """量測單一 0.2 秒視窗在各特徵群下的 CPU 計算耗時（平均與 P95，單位 ms）。"""
    w_cur = min(int(round(window_sec * fs)), len(i1))
    w_spd = max(2, int(round(w_cur * len(speed) / max(len(i1), 1))))
    win1 = i1[:w_cur][None, :]
    win2 = i2[:w_cur][None, :]
    spd_seg = speed[:w_spd]
    spd_rpm = np.array([float(np.median(np.abs(spd_seg)))], dtype=np.float64)

    timings: dict[str, list[float]] = {k: [] for k in ["B0", "F1", "F2", "F1+F2"]}

    for _ in range(n_repeats):
        t0 = time.perf_counter()
        _ = pb.compute_window_features(i1[:w_cur], spd_seg, fs_current=fs, window_sec=window_sec, hop_sec=window_sec)
        t1 = time.perf_counter()
        timings["B0"].append((t1 - t0) * 1000.0)

        t0 = time.perf_counter()
        res1, fe1 = remove_carrier_batch(win1, fs=fs)
        res2, fe2 = remove_carrier_batch(win2, fs=fs)
        raw_mag = np.sqrt((win1 - np.mean(win1, axis=1, keepdims=True)) ** 2 + (win2 - np.mean(win2, axis=1, keepdims=True)) ** 2)
        dual_mag = np.sqrt(res1 ** 2 + res2 ** 2)
        _ = np.sqrt(np.mean(dual_mag ** 2, axis=1)) / (np.sqrt(np.mean(raw_mag ** 2, axis=1)) + 1e-12)
        _ = stats.kurtosis(dual_mag, axis=1, fisher=False)
        ew = wpd_level3_energies(res1) + wpd_level3_energies(res2)
        _ = ew / (np.sum(ew, axis=1, keepdims=True) + 1e-12)
        t_f1 = time.perf_counter()
        timings["F1"].append((t_f1 - t0) * 1000.0)

        t2 = time.perf_counter()
        _ = compute_f2_batch(res1, res2, fe1, fe2, spd_rpm, fs=fs)
        t3 = time.perf_counter()
        timings["F2"].append((t3 - t2) * 1000.0)
        timings["F1+F2"].append((t_f1 - t0 + t3 - t2) * 1000.0)

    return {
        k: (float(np.mean(v)), float(np.percentile(v, 95)))
        for k, v in timings.items()
    }


def apply_baseline_norm(
    X: np.ndarray,
    y: np.ndarray,
    conditions: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """依 norm_mode 轉換特徵：raw 直接回傳；cond_norm 僅用訓練折健康視窗（同工況優先）做 z-score。"""
    X_tr = X[train_idx]
    X_te = X[test_idx]
    if mode == "raw":
        return X_tr, X_te

    h_mask = y[train_idx] == 0
    if not np.any(h_mask):
        return X_tr, X_te

    X_h_all = X_tr[h_mask]
    mu_global = np.mean(X_h_all, axis=0)
    sd_global = np.maximum(np.std(X_h_all, axis=0), 1e-8)

    cond_tr = conditions[train_idx]
    cond_te = conditions[test_idx]
    cond_h = cond_tr[h_mask]

    stats_by_cond: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for c in np.unique(cond_h):
        c_rows = X_h_all[cond_h == c]
        if len(c_rows) >= 2:
            stats_by_cond[str(c)] = (
                np.mean(c_rows, axis=0),
                np.maximum(np.std(c_rows, axis=0), 1e-8),
            )

    X_tr_out = np.empty_like(X_tr)
    for c in np.unique(cond_tr):
        m = cond_tr == c
        mu, sd = stats_by_cond.get(str(c), (mu_global, sd_global))
        X_tr_out[m] = (X_tr[m] - mu) / sd

    X_te_out = np.empty_like(X_te)
    for c in np.unique(cond_te):
        m = cond_te == c
        mu, sd = stats_by_cond.get(str(c), (mu_global, sd_global))
        X_te_out[m] = (X_te[m] - mu) / sd

    return X_tr_out, X_te_out


def safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """計算 Balanced Accuracy、Healthy Recall、Faulty Recall、Macro-F1 與 ROC AUC。"""
    h_mask = y_true == 0
    f_mask = y_true == 1
    h_rec = float(np.mean(y_pred[h_mask] == 0)) if np.any(h_mask) else float("nan")
    f_rec = float(np.mean(y_pred[f_mask] == 1)) if np.any(f_mask) else float("nan")
    bal_acc = (
        0.5 * (h_rec + f_rec)
        if not (np.isnan(h_rec) or np.isnan(f_rec))
        else float(balanced_accuracy_score(y_true, y_pred))
    )
    return {
        "bal_acc": float(bal_acc),
        "healthy_recall": h_rec,
        "faulty_recall": f_rec,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": safe_roc_auc(y_true, y_score),
    }


def _find_best_threshold(y_true: np.ndarray, scores: np.ndarray, n_grid: int = 150) -> float:
    """在訓練集分數上搜尋最大化 Balanced Accuracy 的門檻（已定向為高分=損壞）。"""
    lo, hi = float(np.percentile(scores, 1.0)), float(np.percentile(scores, 99.0))
    if hi <= lo:
        return float(np.median(scores))
    thresholds = np.linspace(lo, hi, n_grid)
    h = y_true == 0
    f = y_true == 1
    best_thr = float(thresholds[0])
    best_ba = -1.0
    for thr in thresholds:
        pred = scores >= thr
        ba = 0.5 * (float(np.mean(~pred[h])) + float(np.mean(pred[f])))
        if ba > best_ba:
            best_ba = ba
            best_thr = float(thr)
    return best_thr


def _predict_single_feature_models(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    feat_names: list[str],
) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    """於訓練折挑選最高 AUC 單一特徵，分別輸出 q95 門檻與 train 最佳 Balanced Acc 門檻預測。"""
    best_j = 0
    best_sep = -1.0
    best_sign = 1.0
    for j in range(X_tr.shape[1]):
        auc = safe_roc_auc(y_tr, X_tr[:, j])
        if np.isnan(auc):
            continue
        sep = max(auc, 1.0 - auc)
        if sep > best_sep:
            best_sep = sep
            best_j = j
            best_sign = 1.0 if auc >= 0.5 else -1.0

    s_tr = best_sign * X_tr[:, best_j]
    s_te = best_sign * X_te[:, best_j]

    h_scores = s_tr[y_tr == 0]
    thr_q95 = float(np.percentile(h_scores, 95.0)) if len(h_scores) > 0 else float(np.median(s_tr))
    thr_ba = _find_best_threshold(y_tr, s_tr)

    return {
        "Thresh_Q95": ((s_te >= thr_q95).astype(int), s_te, feat_names[best_j]),
        "Thresh_BalAcc": ((s_te >= thr_ba).astype(int), s_te, feat_names[best_j]),
    }


def _aggregate_file_oof(
    file_ids: np.ndarray,
    y_win: np.ndarray,
    pred_win: np.ndarray,
    score_win: np.ndarray,
    bearings_win: np.ndarray,
    conds_win: np.ndarray,
    threshold_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """將視窗層級 OOF 預測聚合至檔案層級（多數決或平均機率 >= 0.5）。"""
    uniq_fids = np.unique(file_ids)
    n_f = len(uniq_fids)
    y_f = np.zeros(n_f, dtype=int)
    pred_f = np.zeros(n_f, dtype=int)
    score_f = np.zeros(n_f, dtype=np.float64)
    bear_f = np.empty(n_f, dtype=object)
    cond_f = np.empty(n_f, dtype=object)

    for idx, fid in enumerate(uniq_fids):
        m = file_ids == fid
        y_f[idx] = int(y_win[m][0])
        bear_f[idx] = bearings_win[m][0]
        cond_f[idx] = conds_win[m][0]
        score_f[idx] = float(np.mean(score_win[m]))
        if threshold_mode == "prob":
            pred_f[idx] = int(score_f[idx] >= 0.5)
        else:
            pred_f[idx] = int(np.mean(pred_win[m]) >= 0.5)

    return y_f, pred_f, score_f, bear_f, cond_f


def run_protocol(
    X: np.ndarray,
    y: np.ndarray,
    bearings: np.ndarray,
    conditions: np.ndarray,
    file_ids: np.ndarray,
    protocol: str,
    norm_mode: str,
    feat_indices: dict[str, list[int]],
    seed: int,
) -> tuple[list[dict], dict[tuple[str, str], dict]]:
    """執行嚴格 LOBO 或 LOBO×LOCO 跨軸承驗證，收集全部 OOF 預測與指標。"""
    uniq_bearings = sorted(set(bearings.tolist()))
    uniq_conds = sorted(set(conditions.tolist()))

    if protocol == "LOBO":
        splits = [
            (np.flatnonzero(bearings != b), np.flatnonzero(bearings == b), f"{b}")
            for b in uniq_bearings
        ]
    elif protocol == "LOBO_LOCO":
        splits = []
        for b in uniq_bearings:
            for c in uniq_conds:
                te = np.flatnonzero((bearings == b) & (conditions == c))
                tr = np.flatnonzero((bearings != b) & (conditions != c))
                if len(te) > 0 and len(tr) > 0:
                    splits.append((tr, te, f"{b}@{c}"))
    else:
        raise ValueError(f"未知協議：{protocol}")

    model_names = ["Thresh_Q95", "Thresh_BalAcc", "LogReg_L2", "RandomForest"]
    oof_preds: dict[tuple[str, str], np.ndarray] = {}
    oof_scores: dict[tuple[str, str], np.ndarray] = {}
    selected_feats: dict[tuple[str, str], list[str]] = {}

    for gname in FEAT_GROUPS:
        for mname in model_names:
            oof_preds[(gname, mname)] = np.zeros(len(y), dtype=int)
            oof_scores[(gname, mname)] = np.zeros(len(y), dtype=np.float64)
            selected_feats[(gname, mname)] = []

    for tr_idx, te_idx, _ in splits:
        X_tr_norm, X_te_norm = apply_baseline_norm(X, y, conditions, tr_idx, te_idx, mode=norm_mode)
        y_tr = y[tr_idx]

        for gname, cols in feat_indices.items():
            X_tr_g = X_tr_norm[:, cols]
            X_te_g = X_te_norm[:, cols]

            # 1. 單特徵門檻模型
            sf_res = _predict_single_feature_models(X_tr_g, y_tr, X_te_g, FEAT_GROUPS[gname])
            for mname, (pred, score, chosen) in sf_res.items():
                oof_preds[(gname, mname)][te_idx] = pred
                oof_scores[(gname, mname)][te_idx] = score
                selected_feats[(gname, mname)].append(chosen)

            # 2. L2-Logistic Regression
            scaler = StandardScaler().fit(X_tr_g)
            clf_lr = LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=1000, random_state=seed
            )
            clf_lr.fit(scaler.transform(X_tr_g), y_tr)
            prob_lr = clf_lr.predict_proba(scaler.transform(X_te_g))[:, 1]
            oof_preds[(gname, "LogReg_L2")][te_idx] = (prob_lr >= 0.5).astype(int)
            oof_scores[(gname, "LogReg_L2")][te_idx] = prob_lr

            # 3. 深度受限 Random Forest
            clf_rf = RandomForestClassifier(
                n_estimators=100,
                max_depth=4,
                min_samples_leaf=10,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            )
            clf_rf.fit(X_tr_g, y_tr)
            prob_rf = clf_rf.predict_proba(X_te_g)[:, 1]
            oof_preds[(gname, "RandomForest")][te_idx] = (prob_rf >= 0.5).astype(int)
            oof_scores[(gname, "RandomForest")][te_idx] = prob_rf

    summary_rows: list[dict] = []
    oof_store: dict[tuple[str, str], dict] = {}
    for gname in FEAT_GROUPS:
        for mname in model_names:
            pred_w = oof_preds[(gname, mname)]
            score_w = oof_scores[(gname, mname)]
            m_win = compute_binary_metrics(y, pred_w, score_w)

            tmode = "prob" if mname in ("LogReg_L2", "RandomForest") else "vote"
            y_f, pred_f, score_f, bear_f, cond_f = _aggregate_file_oof(
                file_ids, y, pred_w, score_w, bearings, conditions, threshold_mode=tmode
            )
            m_file = compute_binary_metrics(y_f, pred_f, score_f)

            summary_rows.append(
                {
                    "protocol": protocol,
                    "norm": norm_mode,
                    "group": gname,
                    "model": mname,
                    "win_bal_acc": m_win["bal_acc"],
                    "win_healthy_rec": m_win["healthy_recall"],
                    "win_faulty_rec": m_win["faulty_recall"],
                    "win_macro_f1": m_win["macro_f1"],
                    "win_roc_auc": m_win["roc_auc"],
                    "file_bal_acc": m_file["bal_acc"],
                    "file_healthy_rec": m_file["healthy_recall"],
                    "file_faulty_rec": m_file["faulty_recall"],
                    "file_macro_f1": m_file["macro_f1"],
                    "file_roc_auc": m_file["roc_auc"],
                    "top_feats": ",".join(sorted(set(selected_feats[(gname, mname)]))),
                }
            )
            oof_store[(gname, mname)] = {
                "pred_w": pred_w,
                "score_w": score_w,
                "y_f": y_f,
                "pred_f": pred_f,
                "score_f": score_f,
                "bear_f": bear_f,
                "cond_f": cond_f,
            }

    return summary_rows, oof_store


def run_bearing_id_probe(
    X: np.ndarray,
    y: np.ndarray,
    bearings: np.ndarray,
    conditions: np.ndarray,
    file_ids: np.ndarray,
    norm_mode: str,
    feat_indices: dict[str, list[int]],
    seed: int,
) -> list[dict]:
    """Bearing-ID 線性探針稽核：僅使用健康軸承，於跨工況切分（LOCO）測試能否辨識軸承個體編號。"""
    h_mask = y == 0
    X_h = X[h_mask]
    b_h = bearings[h_mask]
    c_h = conditions[h_mask]
    fid_h = file_ids[h_mask]

    uniq_hb = sorted(set(b_h.tolist()))
    uniq_hc = sorted(set(c_h.tolist()))
    if len(uniq_hb) < 2 or len(uniq_hc) < 2:
        return []

    b_to_int = {b: i for i, b in enumerate(uniq_hb)}
    y_id = np.array([b_to_int[b] for b in b_h], dtype=int)

    rows: list[dict] = []
    for gname, cols in feat_indices.items():
        oof_pred_w = np.zeros(len(y_id), dtype=int)
        oof_prob_w = np.zeros((len(y_id), len(uniq_hb)), dtype=np.float64)

        for cond in uniq_hc:
            te = np.flatnonzero(c_h == cond)
            tr = np.flatnonzero(c_h != cond)
            X_tr_n, X_te_n = apply_baseline_norm(X_h, np.zeros(len(y_id), dtype=int), c_h, tr, te, mode=norm_mode)
            X_tr_g = X_tr_n[:, cols]
            X_te_g = X_te_n[:, cols]

            scaler = StandardScaler().fit(X_tr_g)
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed)
            clf.fit(scaler.transform(X_tr_g), y_id[tr])
            probs = clf.predict_proba(scaler.transform(X_te_g))
            oof_prob_w[te] = probs
            oof_pred_w[te] = np.argmax(probs, axis=1)

        win_ba = float(balanced_accuracy_score(y_id, oof_pred_w))
        # 聚合至檔案層級
        uniq_f = np.unique(fid_h)
        y_id_f = np.array([y_id[fid_h == fid][0] for fid in uniq_f], dtype=int)
        pred_f = np.array([int(np.argmax(np.mean(oof_prob_w[fid_h == fid], axis=0))) for fid in uniq_f], dtype=int)
        file_ba = float(balanced_accuracy_score(y_id_f, pred_f))

        rows.append(
            {
                "norm": norm_mode,
                "group": gname,
                "n_healthy_bearings": len(uniq_hb),
                "chance_level": 1.0 / len(uniq_hb),
                "win_id_bal_acc": win_ba,
                "file_id_bal_acc": file_ba,
            }
        )
    return rows


def mcnemar_pvalue(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    """精確雙尾 McNemar 檢定（比較兩種策略在配對樣本上的正確/錯誤不一致次數）。"""
    ca = pred_a == y_true
    cb = pred_b == y_true
    n01 = int(np.sum((~ca) & cb))
    n10 = int(np.sum(ca & (~cb)))
    total = n01 + n10
    if total == 0:
        return 1.0
    return float(stats.binomtest(min(n01, n10), n=total, p=0.5, alternative="two-sided").pvalue)


def wilcoxon_cell_pvalue(
    y_f: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    bear_f: np.ndarray,
    cond_f: np.ndarray,
) -> tuple[float, int]:
    """在每個 (軸承, 工況) 配對單元上計算準確率差異之 Wilcoxon signed-rank 檢定。"""
    cells = sorted({(str(b), str(c)) for b, c in zip(bear_f, cond_f)})
    diffs: list[float] = []
    for b, c in cells:
        m = (bear_f == b) & (cond_f == c)
        acc_a = float(np.mean(pred_a[m] == y_f[m]))
        acc_b = float(np.mean(pred_b[m] == y_f[m]))
        diffs.append(acc_b - acc_a)
    arr = np.array(diffs, dtype=np.float64)
    if np.allclose(arr, 0.0):
        return 1.0, len(cells)
    try:
        res = stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
        return float(res.pvalue), len(cells)
    except ValueError:
        return float("nan"), len(cells)


def plot_lobo_comparison(summary_rows: list[dict], out_path: str) -> None:
    """繪製 LOBO 與 LOBO×LOCO 下各特徵群的 Balanced Acc 與 Healthy Recall 對照圖（LogReg_L2）。"""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), dpi=150)
    groups = ["B0", "F1", "F2", "F1+F2"]
    x = np.arange(len(groups))
    width = 0.35

    configs = [
        ("LOBO", "win_bal_acc", "Protocol A (LOBO) — Balanced Accuracy (Window)"),
        ("LOBO", "win_healthy_rec", "Protocol A (LOBO) — Healthy Recall (Window)"),
        ("LOBO_LOCO", "win_bal_acc", "Protocol B (LOBO×LOCO) — Balanced Accuracy (Window)"),
        ("LOBO_LOCO", "win_healthy_rec", "Protocol B (LOBO×LOCO) — Healthy Recall (Window)"),
    ]

    for ax, (proto, metric, title) in zip(axes.ravel(), configs):
        raw_vals = [
            next(
                r[metric]
                for r in summary_rows
                if r["protocol"] == proto and r["norm"] == "raw" and r["group"] == g and r["model"] == "LogReg_L2"
            )
            for g in groups
        ]
        norm_vals = [
            next(
                r[metric]
                for r in summary_rows
                if r["protocol"] == proto and r["norm"] == "cond_norm" and r["group"] == g and r["model"] == "LogReg_L2"
            )
            for g in groups
        ]
        ax.bar(x - width / 2, raw_vals, width, label="raw", alpha=0.85)
        ax.bar(x + width / 2, norm_vals, width, label="cond_norm", alpha=0.85)
        target_line = 0.70 if "bal_acc" in metric else 0.75
        ax.axhline(target_line, color="red", linestyle="--", linewidth=1.0, label=f"Target >= {target_line:.2f}")
        ax.axhline(0.50, color="gray", linestyle=":", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_bearing_id_probe(probe_rows: list[dict], out_path: str) -> None:
    """繪製健康軸承 Bearing-ID 線性探針可恢復性對照圖。"""
    if not probe_rows:
        return
    groups = ["B0", "F1", "F2", "F1+F2"]
    x = np.arange(len(groups))
    width = 0.35

    raw_vals = [next(r["file_id_bal_acc"] for r in probe_rows if r["norm"] == "raw" and r["group"] == g) for g in groups]
    norm_vals = [next(r["file_id_bal_acc"] for r in probe_rows if r["norm"] == "cond_norm" and r["group"] == g) for g in groups]
    chance = probe_rows[0]["chance_level"]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    ax.bar(x - width / 2, raw_vals, width, label="raw", alpha=0.85)
    ax.bar(x + width / 2, norm_vals, width, label="cond_norm", alpha=0.85)
    ax.axhline(chance, color="green", linestyle="--", linewidth=1.2, label=f"Chance ({chance:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("File-Level Bearing-ID Balanced Accuracy")
    ax.set_title("Healthy Bearing-ID Linear Probe (Lower = Less Identity Leakage)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_top_feature_aucs(sf_rows: list[dict], out_path: str) -> None:
    """繪製單一特徵於 LOBO 下的可分性 AUC 排序圖。"""
    lobo_rows = [r for r in sf_rows if r["protocol"] == "LOBO" and r["norm"] == "raw"]
    lobo_rows.sort(key=lambda r: r["sep_auc"])
    names = [f"{r['feature']} ({r['group']})" for r in lobo_rows]
    aucs = [r["sep_auc"] for r in lobo_rows]

    fig, ax = plt.subplots(figsize=(8.5, max(4.5, 0.32 * len(names))), dpi=150)
    ax.barh(np.arange(len(names)), aucs, alpha=0.85)
    ax.axvline(0.50, color="gray", linestyle=":", linewidth=1.0)
    ax.axvline(0.70, color="red", linestyle="--", linewidth=1.0, label="0.70")
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("Direction-Agnostic Separability AUC max(AUC, 1-AUC)")
    ax.set_title("exp008 Single-Feature Separability (Raw, Window-Level)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="exp008: 去載波雙相 WPD 與物理邊帶特徵之 LOBO/LOCO 驗證")
    ap.add_argument("--quick", action="store_true", help="快速模式（每顆軸承每個工況最多抽 2 檔）")
    ap.add_argument("--seed", type=int, default=0, help="亂數種子（預設 0）")
    ap.add_argument("--data-dir", default=os.path.join("data", "raw", "paderborn"), help="Paderborn .mat 根目錄")
    ap.add_argument("--out", default="results/exp008", help="輸出資料夾")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    all_records = pb.discover_mat_files(args.data_dir)
    if not all_records:
        print(
            f"[錯誤] 在 {args.data_dir} 未找到 Paderborn .mat 檔案。\n"
            "請先執行：python scripts/download_paderborn.py --extract"
        )
        raise SystemExit(1)

    records = select_records(all_records, rng, quick=args.quick)
    healthy_bearings = sorted({r.bearing_code for r in records if r.label == 0})
    damaged_bearings = sorted({r.bearing_code for r in records if r.label == 1})
    if len(healthy_bearings) < 2 or len(damaged_bearings) < 1:
        print(
            f"[錯誤] 需要至少 2 顆健康軸承與 1 顆損壞軸承以執行 LOBO 切分（目前健康 {healthy_bearings}、損壞 {damaged_bearings}）。"
        )
        raise SystemExit(1)

    print(
        f"[exp008] 讀取 {len(records)} 個檔案（健康軸承 {healthy_bearings}、損壞軸承 {damaged_bearings}，quick={args.quick}）..."
    )

    feat_matrix_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    bear_parts: list[np.ndarray] = []
    cond_parts: list[np.ndarray] = []
    fid_parts: list[np.ndarray] = []
    latency_stats: dict[str, tuple[float, float]] | None = None

    for fid, rec in enumerate(records):
        i1, i2, spd = load_dual_signals(rec.path)
        if latency_stats is None:
            latency_stats = benchmark_single_window_latency(i1, i2, spd)
        fdict = compute_exp008_file_features(i1, i2, spd)
        n_w = len(fdict["rms_resid"])
        mat = np.column_stack([fdict[fn] for fn in ALL_FEATS])
        feat_matrix_parts.append(mat)
        y_parts.append(np.full(n_w, rec.label, dtype=int))
        bear_parts.append(np.full(n_w, rec.bearing_code, dtype=object))
        cond_parts.append(np.full(n_w, rec.condition, dtype=object))
        fid_parts.append(np.full(n_w, fid, dtype=int))

    X = np.vstack(feat_matrix_parts)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.concatenate(y_parts)
    bearings = np.concatenate(bear_parts)
    conditions = np.concatenate(cond_parts)
    file_ids = np.concatenate(fid_parts)

    feat_indices = {
        gname: [ALL_FEATS.index(fn) for fn in fnames]
        for gname, fnames in FEAT_GROUPS.items()
    }

    all_summary_rows: list[dict] = []
    oof_lookup: dict[tuple[str, str, str, str], dict] = {}
    for proto in ["LOBO", "LOBO_LOCO"]:
        for norm_mode in ["raw", "cond_norm"]:
            s_rows, o_store = run_protocol(
                X, y, bearings, conditions, file_ids,
                protocol=proto,
                norm_mode=norm_mode,
                feat_indices=feat_indices,
                seed=args.seed,
            )
            all_summary_rows.extend(s_rows)
            for (gname, mname), val in o_store.items():
                oof_lookup[(proto, norm_mode, gname, mname)] = val

    # 統計顯著性檢定（與 B0 配對比較）
    sig_rows: list[dict] = []
    for proto in ["LOBO", "LOBO_LOCO"]:
        for norm_mode in ["raw", "cond_norm"]:
            for mname in ["LogReg_L2", "RandomForest", "Thresh_BalAcc"]:
                base = oof_lookup[(proto, norm_mode, "B0", mname)]
                for gname in ["F1", "F2", "F1+F2"]:
                    cand = oof_lookup[(proto, norm_mode, gname, mname)]
                    p_mcn_w = mcnemar_pvalue(y, base["pred_w"], cand["pred_w"])
                    p_mcn_f = mcnemar_pvalue(base["y_f"], base["pred_f"], cand["pred_f"])
                    p_wil_c, n_cells = wilcoxon_cell_pvalue(
                        base["y_f"], base["pred_f"], cand["pred_f"], base["bear_f"], base["cond_f"]
                    )
                    base_ba = next(
                        r["win_bal_acc"]
                        for r in all_summary_rows
                        if r["protocol"] == proto and r["norm"] == norm_mode and r["group"] == "B0" and r["model"] == mname
                    )
                    cand_ba = next(
                        r["win_bal_acc"]
                        for r in all_summary_rows
                        if r["protocol"] == proto and r["norm"] == norm_mode and r["group"] == gname and r["model"] == mname
                    )
                    sig_rows.append(
                        {
                            "protocol": proto,
                            "norm": norm_mode,
                            "model": mname,
                            "group": gname,
                            "delta_win_bal_acc": cand_ba - base_ba,
                            "mcnemar_p_win": p_mcn_w,
                            "mcnemar_p_file": p_mcn_f,
                            "wilcoxon_p_cells": p_wil_c,
                            "n_cells": n_cells,
                        }
                    )

    # 個別軸承 OOF 召回率明細（LOBO, LogReg_L2）
    per_bearing_rows: list[dict] = []
    for norm_mode in ["raw", "cond_norm"]:
        for gname in ["B0", "F1", "F2", "F1+F2"]:
            item = oof_lookup[("LOBO", norm_mode, gname, "LogReg_L2")]
            for bcode in healthy_bearings + damaged_bearings:
                mw = bearings == bcode
                mf = item["bear_f"] == bcode
                lbl = int(y[mw][0])
                rec_w = float(np.mean(item["pred_w"][mw] == lbl))
                rec_f = float(np.mean(item["pred_f"][mf] == lbl))
                per_bearing_rows.append(
                    {
                        "norm": norm_mode,
                        "group": gname,
                        "bearing_code": bcode,
                        "true_label": lbl,
                        "win_recall": rec_w,
                        "file_recall": rec_f,
                    }
                )

    # 單特徵方向無關可分性統計（僅記錄觀察值，不作選特徵依據）
    sf_rows: list[dict] = []
    for idx, fn in enumerate(ALL_FEATS):
        g_belong = next(g for g in ["B0", "F1", "F2"] if fn in FEAT_GROUPS[g])
        raw_auc = safe_roc_auc(y, X[:, idx])
        sep_auc = max(raw_auc, 1.0 - raw_auc) if not np.isnan(raw_auc) else float("nan")
        sf_rows.append(
            {
                "protocol": "LOBO",
                "norm": "raw",
                "group": g_belong,
                "feature": fn,
                "raw_auc": raw_auc,
                "sep_auc": sep_auc,
            }
        )

    # Bearing-ID 線性探針稽核
    probe_rows: list[dict] = []
    for norm_mode in ["raw", "cond_norm"]:
        probe_rows.extend(
            run_bearing_id_probe(X, y, bearings, conditions, file_ids, norm_mode, feat_indices, args.seed)
        )

    # 輸出 CSV 與圖表
    os.makedirs(args.out, exist_ok=True)
    for fname, data in [
        ("results.csv", all_summary_rows),
        ("significance.csv", sig_rows),
        ("per_bearing.csv", per_bearing_rows),
        ("single_feature_aucs.csv", sf_rows),
        ("bearing_id_probe.csv", probe_rows),
    ]:
        if data:
            with open(os.path.join(args.out, fname), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
                w.writeheader()
                w.writerows(data)

    p1 = os.path.join(args.out, "lobo_comparison.png")
    p2 = os.path.join(args.out, "bearing_id_probe.png")
    p3 = os.path.join(args.out, "feature_auc_top.png")
    plot_lobo_comparison(all_summary_rows, p1)
    plot_bearing_id_probe(probe_rows, p2)
    plot_top_feature_aucs(sf_rows, p3)

    # 判定失敗準則（依 docs/survey/mcsa-paderborn.md）
    best_f12 = max(
        (
            r
            for r in all_summary_rows
            if r["protocol"] == "LOBO" and r["group"] in ("F1", "F1+F2") and r["model"] in ("LogReg_L2", "RandomForest", "Thresh_BalAcc")
        ),
        key=lambda r: r["win_bal_acc"],
    )
    b0_match = next(
        r
        for r in all_summary_rows
        if r["protocol"] == "LOBO" and r["norm"] == best_f12["norm"] and r["group"] == "B0" and r["model"] == best_f12["model"]
    )
    sig_match = next(
        s
        for s in sig_rows
        if s["protocol"] == "LOBO"
        and s["norm"] == best_f12["norm"]
        and s["model"] == best_f12["model"]
        and s["group"] == best_f12["group"]
    )
    max_lat_ms = max(v[0] for v in latency_stats.values()) if latency_stats else float("nan")

    fc1_fail = (best_f12["win_bal_acc"] < 0.70) or (best_f12["win_healthy_rec"] < 0.75)
    fc2_fail = (sig_match["delta_win_bal_acc"] < 0.05) and (sig_match["mcnemar_p_file"] >= 0.05)
    fc3_fail = max_lat_ms > 20.0

    # 產生 summary.md（utf-8）
    lines = [
        f"# exp008 Paderborn 雙相去載波 WPD 與物理邊帶跨軸承檢驗（seed={args.seed}, quick={args.quick}）",
        "",
        f"- 檔案數：{len(records)}（總視窗數 {len(y)}：健康 {int(np.sum(y == 0))}、損壞 {int(np.sum(y == 1))}）",
        f"- 健康軸承（共 {len(healthy_bearings)} 顆）：{', '.join(healthy_bearings)}",
        f"- 損壞軸承（共 {len(damaged_bearings)} 顆）：{', '.join(damaged_bearings)}",
        "- 注意：健康軸承僅 2 顆，LOBO 留出 1 顆健康軸承時，訓練集僅餘 1 顆健康軸承，健康個體變異估計與統計檢定力皆有限。",
        "",
        "## 1. 嚴格跨軸承（LOBO）與跨軸承×工況（LOBO×LOCO）核心結果",
        "",
        "| 協議 | 正規化 | 特徵組 | 模型 | 視窗 BalAcc | 視窗 Healthy Rec | 視窗 Faulty Rec | 視窗 ROC AUC | 檔案 BalAcc | 檔案 Healthy Rec | 檔案 Faulty Rec |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in all_summary_rows:
        if r["model"] not in ("Thresh_Q95", "Thresh_BalAcc", "LogReg_L2", "RandomForest"):
            continue
        lines.append(
            f"| {r['protocol']} | {r['norm']} | {r['group']} | {r['model']} | "
            f"{r['win_bal_acc']:.3f} | {r['win_healthy_rec']:.3f} | {r['win_faulty_rec']:.3f} | "
            f"{r['win_roc_auc']:.3f} | {r['file_bal_acc']:.3f} | {r['file_healthy_rec']:.3f} | {r['file_faulty_rec']:.3f} |"
        )

    lines += [
        "",
        "## 1.5 個別軸承 LOBO OOF 召回率明細（LogReg_L2，檢視 2 顆健康軸承差異）",
        "",
        "| 正規化 | 特徵組 | 軸承代號 | 真實標籤 | 視窗 Recall | 檔案 Recall |",
        "|---|---|---|---|---|---|",
    ]
    for pb_row in per_bearing_rows:
        lbl_str = "健康 (0)" if pb_row["true_label"] == 0 else "損壞 (1)"
        lines.append(
            f"| {pb_row['norm']} | {pb_row['group']} | {pb_row['bearing_code']} | "
            f"{lbl_str} | {pb_row['win_recall']:.3f} | {pb_row['file_recall']:.3f} |"
        )

    lines += [
        "",
        "## 2. 與現行基準 B0 之配對顯著性檢定",
        "",
        "| 協議 | 正規化 | 模型 | 比較特徵組 | ΔBalAcc (vs B0) | McNemar p (視窗) | McNemar p (檔案) | Wilcoxon p (軸承×工況單元) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in sig_rows:
        lines.append(
            f"| {s['protocol']} | {s['norm']} | {s['model']} | {s['group']} | "
            f"{s['delta_win_bal_acc']:+.3f} | {s['mcnemar_p_win']:.4g} | {s['mcnemar_p_file']:.4g} | {s['wilcoxon_p_cells']:.4g} |"
        )

    lines += [
        "",
        "## 3. 健康軸承 Bearing-ID 線性探針稽核（跨工況 LOCO，越接近隨機 0.50 越好）",
        "",
        "| 正規化 | 特徵組 | 隨機基準 | 視窗 ID BalAcc | 檔案 ID BalAcc |",
        "|---|---|---|---|---|",
    ]
    for pr in probe_rows:
        lines.append(
            f"| {pr['norm']} | {pr['group']} | {pr['chance_level']:.2f} | "
            f"{pr['win_id_bal_acc']:.3f} | {pr['file_id_bal_acc']:.3f} |"
        )

    lines += [
        "",
        "## 4. 單一 0.2 s 視窗（12,800 點）CPU 推論延遲",
        "",
        "| 特徵組 | 平均耗時 (ms) | P95 耗時 (ms) | 是否小於 20 ms |",
        "|---|---|---|---|",
    ]
    if latency_stats:
        for gname, (mean_ms, p95_ms) in latency_stats.items():
            lines.append(f"| {gname} | {mean_ms:.2f} | {p95_ms:.2f} | {'是' if mean_ms <= 20.0 else '否'} |")

    lines += [
        "",
        "## 5. 事先失敗判定檢查（Failure Criteria）",
        "",
        f"- **LOBO 最佳 F1/F1+F2 組合**：`{best_f12['group']}` + `{best_f12['model']}`（{best_f12['norm']}）-> "
        f"BalAcc={best_f12['win_bal_acc']:.3f}、Healthy Recall={best_f12['win_healthy_rec']:.3f}（同設定 B0 BalAcc={b0_match['win_bal_acc']:.3f}）",
        f"- **失敗判定 1（LOBO BalAcc < 0.70 或 Healthy Recall < 0.75）**：{'觸發失敗' if fc1_fail else '通過'}",
        f"- **失敗判定 2（相對 B0 增益 < 0.05 且配對檢定未達顯著）**：{'觸發失敗' if fc2_fail else '通過'}",
        f"- **失敗判定 3（單視窗計算耗時 > 20 ms）**：{'觸發失敗' if fc3_fail else '通過'}（最大平均 {max_lat_ms:.2f} ms）",
        "",
        f"圖表：`{p1}`、`{p2}`、`{p3}`",
    ]

    summary_text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(summary_text)


if __name__ == "__main__":
    main()
