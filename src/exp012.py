"""exp012: Paderborn 增加健康軸承後的嚴格跨軸承（LOBO / LOBO×LOCO）檢驗

核心目的：
  檢驗 exp008 未達門檻（最佳 LOBO Balanced Accuracy 0.609、Healthy Recall 0.382）
  是否主要受限於健康軸承僅有 2 顆（K001, K002）。本程式完全沿用 exp008 的
  特徵（B0 / F1 / F2 / F1+F2）、模型、超參數、正規化（raw / cond_norm）與切分規則，
  以巢狀比較分離「健康軸承變多」與「損壞軸承變多」的影響，並同時檢驗含／不含 K006。

巢狀比較階段：
  (i)    stage1_repro_exp008        : 原 6 顆（2 健康 + 4 損壞，自動比對 results/exp008/）
  (ii-a) stage2a_healthy_no_k006    : 只加健康 K003–K005（5 健康 + 4 損壞 = 9 顆）
  (ii-b) stage2b_healthy_with_k006  : 只加健康 K003–K006（6 健康 + 4 損壞 = 10 顆）
  (iii-a) stage3a_table10_no_k006   : 補齊 Lessmeier (2016) Table 10 損壞組（5 健康 + 10 損壞 = 15 顆）
  (iii-b) stage3b_table10_with_k006 : Table 10 損壞組 + K001–K006（6 健康 + 10 損壞 = 16 顆）

用法：
  python src/exp012.py --quick --workers 4       # 快速檢查（輸出至 results/exp012/quick/）
  python src/exp012.py --workers 8 --resume      # 完整正式實驗（支援斷點特徵快取續跑）
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import exp008
    import paderborn as pb
except ImportError:
    from src import exp008
    from src import paderborn as pb


# 軸承分組清單（依 Lessmeier et al., 2016 Table 10 與本 repo docs/survey/mcsa-paderborn.md）
BASE_HEALTHY = ["K001", "K002"]
EXTRA_HEALTHY_CORE = ["K003", "K004", "K005"]
EXTRA_HEALTHY_K006 = ["K006"]
BASE_DAMAGED = ["KA04", "KA15", "KI04", "KI16"]
EXTRA_DAMAGED_TABLE10 = ["KA16", "KA22", "KA30", "KI14", "KI18", "KI21"]
EXTRA_DAMAGED_OPTIONAL = ["KI17", "KB23", "KB24", "KB27"]

DEFAULT_CACHE_DIR = os.path.join("data", "raw", "paderborn_cache", "exp012")
DEFAULT_EXP008_DIR = os.path.join("results", "exp008")
DEFAULT_DATA_DIR = os.path.join("data", "raw", "paderborn")

MODEL_NAMES = ["Thresh_Q95", "Thresh_BalAcc", "LogReg_L2", "RandomForest"]


@dataclass(frozen=True)
class NestedStage:
    """定義巢狀比較中的單一軸承子集階段。"""

    key: str
    short_label: str
    description: str
    healthy: tuple[str, ...]
    damaged: tuple[str, ...]

    @property
    def all_bearings(self) -> tuple[str, ...]:
        return self.healthy + self.damaged


def build_stages(stages_mode: str, include_extra_damaged: bool) -> list[NestedStage]:
    """依執行模式建立巢狀比較階段清單。"""
    h_base = tuple(BASE_HEALTHY)
    h_no_k006 = tuple(BASE_HEALTHY + EXTRA_HEALTHY_CORE)
    h_with_k006 = tuple(BASE_HEALTHY + EXTRA_HEALTHY_CORE + EXTRA_HEALTHY_K006)

    d_base = tuple(BASE_DAMAGED)
    d_table10 = tuple(sorted(BASE_DAMAGED + EXTRA_DAMAGED_TABLE10))
    d_all_real = tuple(sorted(BASE_DAMAGED + EXTRA_DAMAGED_TABLE10 + EXTRA_DAMAGED_OPTIONAL))

    stages = [
        NestedStage(
            key="stage1_repro_exp008",
            short_label="(i) exp008 基準 (2H+4D)",
            description="原 exp008 6 顆軸承（重現並自動比對 results/exp008）",
            healthy=h_base,
            damaged=d_base,
        ),
        NestedStage(
            key="stage2a_healthy_no_k006",
            short_label="(ii-a) 只加健康不含K006 (5H+4D)",
            description="加入 K003–K005（對齊 Table 10 健康組），維持原 4 顆損壞軸承",
            healthy=h_no_k006,
            damaged=d_base,
        ),
        NestedStage(
            key="stage2b_healthy_with_k006",
            short_label="(ii-b) 只加健康含K006 (6H+4D)",
            description="加入 K003–K006（全部 6 顆健康軸承），維持原 4 顆損壞軸承",
            healthy=h_with_k006,
            damaged=d_base,
        ),
    ]

    if stages_mode == "all":
        stages.extend(
            [
                NestedStage(
                    key="stage3a_table10_no_k006",
                    short_label="(iii-a) Table10 完整不含K006 (5H+10D)",
                    description="Lessmeier (2016) Table 10 完整 15 顆真實軸承（不含 K006）",
                    healthy=h_no_k006,
                    damaged=d_table10,
                ),
                NestedStage(
                    key="stage3b_table10_with_k006",
                    short_label="(iii-b) Table10+K006 (6H+10D)",
                    description="Table 10 10 顆真實損壞軸承 + 全部 6 顆健康軸承（含 K006）",
                    healthy=h_with_k006,
                    damaged=d_table10,
                ),
            ]
        )

    if include_extra_damaged:
        stages.extend(
            [
                NestedStage(
                    key="stage3c_all_real_no_k006",
                    short_label="(iii-c) 全14真實損壞不含K006 (5H+14D)",
                    description="納入選用真實損壞 KI17/KB23/KB24/KB27（不含 K006）",
                    healthy=h_no_k006,
                    damaged=d_all_real,
                ),
                NestedStage(
                    key="stage3d_all_real_with_k006",
                    short_label="(iii-d) 全14真實損壞含K006 (6H+14D)",
                    description="納入選用真實損壞 KI17/KB23/KB24/KB27 + 全部 6 顆健康軸承",
                    healthy=h_with_k006,
                    damaged=d_all_real,
                ),
            ]
        )
    return stages


def check_required_bearings(
    by_bearing: dict[str, list[pb.BearingRecord]],
    required_bearings: list[str],
    data_dir: str,
) -> None:
    """檢查本地是否具備所有必要軸承之 .mat 檔；缺檔時列出缺少的軸承並以非零碼離開。"""
    missing = [b for b in required_bearings if not by_bearing.get(b)]
    if missing:
        missing_h = [b for b in missing if b.startswith("K0")]
        missing_d = [b for b in missing if not b.startswith("K0")]
        print(f"[錯誤] 在 {data_dir} 缺少 {len(missing)} 顆必要軸承的 .mat 檔案（不執行自動下載）：")
        if missing_h:
            print(f"  - 缺少健康軸承：{', '.join(missing_h)}")
        if missing_d:
            print(f"  - 缺少損壞軸承：{', '.join(missing_d)}")
        print("請依 docs/tasks/exp012-paderborn-healthy.md 第 7 節先手動下載並解壓至 data/raw/paderborn/：")
        print(f"  python scripts/download_paderborn.py --bearings {' '.join(missing)} --extract")
        raise SystemExit(1)

    for b in required_bearings:
        recs = by_bearing[b]
        conds = sorted({r.condition for r in recs})
        if len(conds) < 4:
            print(
                f"[警告] 軸承 {b} 目前僅偵測到 {len(conds)} 種工況（{conds}），"
                f"共 {len(recs)} 個 .mat 檔，可能尚未解壓完整。"
            )


def select_records_nested(
    by_bearing: dict[str, list[pb.BearingRecord]],
    required_bearings: list[str],
    quick: bool,
    seed: int,
) -> dict[str, list[pb.BearingRecord]]:
    """依軸承選取檔案；基礎 6 顆與 exp008 完全同步，確保巢狀嚴格包含且 (i) 可逐點重現。"""
    base_list = BASE_HEALTHY + BASE_DAMAGED
    base_set = set(base_list)

    base_records = [r for b in base_list for r in by_bearing[b]]
    base_records.sort(key=lambda r: (r.label, r.bearing_code, r.condition, r.filename))
    selected_base = exp008.select_records(
        base_records,
        np.random.default_rng(seed),
        quick=quick,
    )

    selected_by_bearing: dict[str, list[pb.BearingRecord]] = {b: [] for b in required_bearings}
    for rec in selected_base:
        if rec.bearing_code in selected_by_bearing:
            selected_by_bearing[rec.bearing_code].append(rec)

    for b in required_bearings:
        if b in base_set:
            continue
        b_recs = sorted(
            by_bearing[b],
            key=lambda r: (r.label, r.bearing_code, r.condition, r.filename),
        )
        # 使用穩定 SHA-256 偏移量而非 Python 内建 hash()，確保跨執行完全可重現
        b_offset = int.from_bytes(hashlib.sha256(b.encode("utf-8")).digest()[:4], "big")
        b_rng = np.random.default_rng(seed + b_offset)
        selected_by_bearing[b] = exp008.select_records(b_recs, b_rng, quick=quick)

    for b in selected_by_bearing:
        selected_by_bearing[b].sort(key=lambda r: (r.label, r.bearing_code, r.condition, r.filename))
    return selected_by_bearing


def compute_feature_config_payload(quick: bool, seed: int) -> dict:
    """建立決定特徵快取有效性的設定字典。"""
    return {
        "schema_version": 1,
        "fs_current": int(exp008.FS_CURRENT),
        "window_sec": float(exp008.WINDOW_SEC),
        "hop_sec": float(exp008.HOP_SEC),
        "bpfo_order": float(exp008.BPFO_ORDER),
        "bpfi_order": float(exp008.BPFI_ORDER),
        "db4_lo": [float(v) for v in exp008.DB4_LO],
        "b0_feats": list(exp008.B0_FEATS),
        "f1_feats": list(exp008.F1_FEATS),
        "f2_feats": list(exp008.F2_FEATS),
        "all_feats": list(exp008.ALL_FEATS),
        "quick": bool(quick),
        "seed": int(seed),
    }


def compute_bearing_cache_key(
    bcode: str,
    recs: list[pb.BearingRecord],
    feat_cfg: dict,
) -> str:
    """計算單顆軸承的快取雜湊鍵（包含特徵設定與該軸承檔案清單簽章）。"""
    file_sig = [
        [r.filename, r.condition, int(r.label), int(os.path.getsize(r.path))]
        for r in recs
    ]
    payload = {
        "bearing": bcode,
        "feat_cfg": feat_cfg,
        "files": file_sig,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _extract_single_file_worker(task: tuple[str, int, str, str, str]) -> dict:
    """子進程工作函式：讀取單一 .mat 檔並計算 exp008 全套視窗特徵。"""
    path, label, bcode, cond, fname = task
    i1, i2, spd = exp008.load_dual_signals(path)
    fdict = exp008.compute_exp008_file_features(i1, i2, spd)
    mat = np.column_stack([fdict[fn] for fn in exp008.ALL_FEATS]).astype(np.float64, copy=False)
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "X": mat,
        "label": int(label),
        "bearing": bcode,
        "condition": cond,
        "filename": fname,
        "n_win": int(mat.shape[0]),
    }


def _try_load_bearing_cache(
    cache_path: str,
    expected_hash: str,
    recs: list[pb.BearingRecord],
) -> dict | None:
    """讀取並驗證單顆軸承的特徵快取；設定或檔案清單不相符時回傳 None。"""
    if not os.path.exists(cache_path):
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as z:
            stored_hash = str(z["cfg_hash"][0])
            if stored_hash != expected_hash:
                return None
            stored_files = [str(fn) for fn in z["record_filenames"].tolist()]
            if stored_files != [r.filename for r in recs]:
                return None
            return {
                "X": np.asarray(z["X"], dtype=np.float64),
                "y": np.asarray(z["y"], dtype=int),
                "conditions": np.asarray(z["conditions"], dtype=object),
                "file_local_ids": np.asarray(z["file_local_ids"], dtype=int),
                "n_files": len(recs),
            }
    except Exception:
        return None


def _save_bearing_cache_atomic(
    cache_path: str,
    cfg_hash: str,
    recs: list[pb.BearingRecord],
    bdata: dict,
) -> None:
    """將單顆軸承特徵快取原子寫入 .npz（避免中斷留下損壞快取）。"""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp_path = f"{cache_path}.tmp.{os.getpid()}.npz"
    np.savez_compressed(
        tmp_path,
        cfg_hash=np.asarray([cfg_hash], dtype=str),
        record_filenames=np.asarray([r.filename for r in recs], dtype=str),
        X=np.asarray(bdata["X"], dtype=np.float64),
        y=np.asarray(bdata["y"], dtype=np.int64),
        conditions=np.asarray([str(c) for c in bdata["conditions"]], dtype=str),
        file_local_ids=np.asarray(bdata["file_local_ids"], dtype=np.int64),
    )
    os.replace(tmp_path, cache_path)


def load_or_extract_all_bearings(
    selected_by_bearing: dict[str, list[pb.BearingRecord]],
    bearing_order: list[str],
    cache_dir: str,
    feat_cfg: dict,
    resume: bool,
    workers: int,
) -> dict[str, dict]:
    """載入（若 --resume 且快取吻合）或提取所有指定軸承的特徵，並寫入每軸承快取。"""
    bearing_data: dict[str, dict] = {}
    to_extract: list[tuple[str, str, str]] = []

    for bcode in bearing_order:
        recs = selected_by_bearing[bcode]
        cfg_hash = compute_bearing_cache_key(bcode, recs, feat_cfg)
        cache_path = os.path.join(cache_dir, f"{bcode}_{cfg_hash[:12]}.npz")
        if resume:
            cached = _try_load_bearing_cache(cache_path, cfg_hash, recs)
            if cached is not None:
                bearing_data[bcode] = cached
                print(f"[快取命中] {bcode}（{len(recs)} 檔、{len(cached['y'])} 視窗）<- {cache_path}")
                continue
        to_extract.append((bcode, cfg_hash, cache_path))

    if not to_extract:
        return bearing_data

    def _collect_bearing(bcode: str, results_iter) -> dict:
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        c_parts: list[np.ndarray] = []
        fid_parts: list[np.ndarray] = []
        for local_fid, res in enumerate(results_iter):
            n_w = res["n_win"]
            x_parts.append(res["X"])
            y_parts.append(np.full(n_w, res["label"], dtype=int))
            c_parts.append(np.full(n_w, res["condition"], dtype=object))
            fid_parts.append(np.full(n_w, local_fid, dtype=int))
        return {
            "X": np.vstack(x_parts),
            "y": np.concatenate(y_parts),
            "conditions": np.concatenate(c_parts),
            "file_local_ids": np.concatenate(fid_parts),
            "n_files": len(x_parts),
        }

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for bcode, cfg_hash, cache_path in to_extract:
                t0 = time.perf_counter()
                recs = selected_by_bearing[bcode]
                tasks = [
                    (r.path, r.label, r.bearing_code, r.condition, r.filename)
                    for r in recs
                ]
                res_list = list(pool.map(_extract_single_file_worker, tasks))
                bdata = _collect_bearing(bcode, res_list)
                _save_bearing_cache_atomic(cache_path, cfg_hash, recs, bdata)
                bearing_data[bcode] = bdata
                dt = time.perf_counter() - t0
                print(
                    f"[特徵提取] {bcode}：{len(recs)} 檔、{len(bdata['y'])} 視窗"
                    f"（{dt:.1f}s，workers={workers}）-> {cache_path}"
                )
    else:
        for bcode, cfg_hash, cache_path in to_extract:
            t0 = time.perf_counter()
            recs = selected_by_bearing[bcode]
            tasks = [
                (r.path, r.label, r.bearing_code, r.condition, r.filename)
                for r in recs
            ]
            res_list = [_extract_single_file_worker(t) for t in tasks]
            bdata = _collect_bearing(bcode, res_list)
            _save_bearing_cache_atomic(cache_path, cfg_hash, recs, bdata)
            bearing_data[bcode] = bdata
            dt = time.perf_counter() - t0
            print(
                f"[特徵提取] {bcode}：{len(recs)} 檔、{len(bdata['y'])} 視窗"
                f"（{dt:.1f}s，單進程）-> {cache_path}"
            )

    return bearing_data


def assemble_stage_arrays(
    stage: NestedStage,
    selected_by_bearing: dict[str, list[pb.BearingRecord]],
    bearing_data: dict[str, dict],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, str]]:
    """依與 exp008 嚴格一致的排序組裝單一階段的視窗特徵矩陣與標籤陣列。"""
    # 依 (label, bearing_code) 排序：先健康 (0) 後損壞 (1)，確保與 exp008 檔名排序完全一致
    ordered_bearings = sorted(stage.healthy) + sorted(stage.damaged)

    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    b_parts: list[np.ndarray] = []
    c_parts: list[np.ndarray] = []
    fid_parts: list[np.ndarray] = []
    dmg_group_map: dict[str, str] = {}

    fid_offset = 0
    for bcode in ordered_bearings:
        recs = selected_by_bearing[bcode]
        dmg_group_map[bcode] = recs[0].damage_group
        bd = bearing_data[bcode]
        n_w = len(bd["y"])
        x_parts.append(bd["X"])
        y_parts.append(bd["y"])
        b_parts.append(np.full(n_w, bcode, dtype=object))
        c_parts.append(bd["conditions"])
        fid_parts.append(bd["file_local_ids"] + fid_offset)
        fid_offset += bd["n_files"]

    X = np.vstack(x_parts)
    y = np.concatenate(y_parts)
    bearings = np.concatenate(b_parts)
    conditions = np.concatenate(c_parts)
    file_ids = np.concatenate(fid_parts)
    return X, y, bearings, conditions, file_ids, dmg_group_map


def _stratified_bearing_bootstrap_ci(
    h_vals: np.ndarray,
    f_vals: np.ndarray,
    seed: int,
    n_boot: int = 2000,
) -> dict[str, tuple[float, float]]:
    """以實體軸承為獨立單位執行分層拔靴法（95% CI），避免把自相關視窗當成獨立樣本。"""
    if len(h_vals) == 0 or len(f_vals) == 0:
        nan_pair = (float("nan"), float("nan"))
        return {"h": nan_pair, "f": nan_pair, "ba": nan_pair}

    rng = np.random.default_rng(seed)
    idx_h = rng.integers(0, len(h_vals), size=(n_boot, len(h_vals)))
    idx_f = rng.integers(0, len(f_vals), size=(n_boot, len(f_vals)))
    boot_h = np.mean(h_vals[idx_h], axis=1)
    boot_f = np.mean(f_vals[idx_f], axis=1)
    boot_ba = 0.5 * (boot_h + boot_f)

    return {
        "h": (float(np.percentile(boot_h, 2.5)), float(np.percentile(boot_h, 97.5))),
        "f": (float(np.percentile(boot_f, 2.5)), float(np.percentile(boot_f, 97.5))),
        "ba": (float(np.percentile(boot_ba, 2.5)), float(np.percentile(boot_ba, 97.5))),
    }


def compute_bearing_level_analysis(
    stage: NestedStage,
    proto: str,
    norm_mode: str,
    oof_store: dict[tuple[str, str], dict],
    y: np.ndarray,
    bearings: np.ndarray,
    dmg_group_map: dict[str, str],
    seed: int,
) -> tuple[dict[tuple[str, str], dict], list[dict]]:
    """計算軸承層級巨集指標、不確定性（SD / min-max / 分層拔靴 95% CI）與每顆軸承明細。"""
    bearing_list = sorted(stage.healthy) + sorted(stage.damaged)
    bearing_stats_lookup: dict[tuple[str, str], dict] = {}
    per_bearing_rows: list[dict] = []

    for gname in exp008.FEAT_GROUPS:
        for mname in MODEL_NAMES:
            item = oof_store[(gname, mname)]
            per_b_tmp: list[dict] = []
            h_w_list: list[float] = []
            f_w_list: list[float] = []
            h_f_list: list[float] = []
            f_f_list: list[float] = []

            for bcode in bearing_list:
                mw = bearings == bcode
                mf = item["bear_f"] == bcode
                lbl = int(y[mw][0])
                rec_w = float(np.mean(item["pred_w"][mw] == lbl))
                rec_f = float(np.mean(item["pred_f"][mf] == lbl))
                per_b_tmp.append(
                    {
                        "bearing_code": bcode,
                        "true_label": lbl,
                        "damage_group": dmg_group_map[bcode],
                        "n_win": int(np.sum(mw)),
                        "n_file": int(np.sum(mf)),
                        "win_recall": rec_w,
                        "file_recall": rec_f,
                    }
                )
                if lbl == 0:
                    h_w_list.append(rec_w)
                    h_f_list.append(rec_f)
                else:
                    f_w_list.append(rec_w)
                    f_f_list.append(rec_f)

            h_w = np.asarray(h_w_list, dtype=np.float64)
            f_w = np.asarray(f_w_list, dtype=np.float64)
            h_f = np.asarray(h_f_list, dtype=np.float64)
            f_f = np.asarray(f_f_list, dtype=np.float64)

            mean_hw, mean_fw = float(np.mean(h_w)), float(np.mean(f_w))
            mean_hf, mean_ff = float(np.mean(h_f)), float(np.mean(f_f))

            for row in per_b_tmp:
                is_h = row["true_label"] == 0
                per_bearing_rows.append(
                    {
                        "stage": stage.key,
                        "protocol": proto,
                        "norm": norm_mode,
                        "group": gname,
                        "model": mname,
                        "bearing_code": row["bearing_code"],
                        "true_label": row["true_label"],
                        "damage_group": row["damage_group"],
                        "n_win": row["n_win"],
                        "n_file": row["n_file"],
                        "win_recall": row["win_recall"],
                        "file_recall": row["file_recall"],
                        "win_healthy_recall": row["win_recall"] if is_h else float("nan"),
                        "file_healthy_recall": row["file_recall"] if is_h else float("nan"),
                        "win_bal_acc_vs_opp": (
                            0.5 * (row["win_recall"] + mean_fw)
                            if is_h
                            else 0.5 * (mean_hw + row["win_recall"])
                        ),
                        "file_bal_acc_vs_opp": (
                            0.5 * (row["file_recall"] + mean_ff)
                            if is_h
                            else 0.5 * (mean_hf + row["file_recall"])
                        ),
                    }
                )

            tag = f"{stage.key}|{proto}|{norm_mode}|{gname}|{mname}"
            boot_off = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big") % 1_000_000
            ci_w = _stratified_bearing_bootstrap_ci(h_w, f_w, seed=seed + 10_000 + boot_off)
            ci_f = _stratified_bearing_bootstrap_ci(h_f, f_f, seed=seed + 2_000_000 + boot_off)

            sd_hw = float(np.std(h_w, ddof=1)) if len(h_w) > 1 else 0.0
            sd_fw = float(np.std(f_w, ddof=1)) if len(f_w) > 1 else 0.0
            sd_hf = float(np.std(h_f, ddof=1)) if len(h_f) > 1 else 0.0
            sd_ff = float(np.std(f_f, ddof=1)) if len(f_f) > 1 else 0.0

            se_ba_w = float(0.5 * np.sqrt((sd_hw ** 2) / len(h_w) + (sd_fw ** 2) / len(f_w)))
            se_ba_f = float(0.5 * np.sqrt((sd_hf ** 2) / len(h_f) + (sd_ff ** 2) / len(f_f)))

            bearing_stats_lookup[(gname, mname)] = {
                "n_healthy_bearings": len(h_w),
                "n_damaged_bearings": len(f_w),
                "bearing_win_bal_acc": 0.5 * (mean_hw + mean_fw),
                "bearing_win_bal_acc_se": se_ba_w,
                "bearing_win_bal_acc_ci_lo": ci_w["ba"][0],
                "bearing_win_bal_acc_ci_hi": ci_w["ba"][1],
                "bearing_win_h_rec_mean": mean_hw,
                "bearing_win_h_rec_sd": sd_hw,
                "bearing_win_h_rec_min": float(np.min(h_w)),
                "bearing_win_h_rec_max": float(np.max(h_w)),
                "bearing_win_h_rec_ci_lo": ci_w["h"][0],
                "bearing_win_h_rec_ci_hi": ci_w["h"][1],
                "bearing_win_f_rec_mean": mean_fw,
                "bearing_win_f_rec_sd": sd_fw,
                "bearing_win_f_rec_min": float(np.min(f_w)),
                "bearing_win_f_rec_max": float(np.max(f_w)),
                "bearing_file_bal_acc": 0.5 * (mean_hf + mean_ff),
                "bearing_file_bal_acc_se": se_ba_f,
                "bearing_file_bal_acc_ci_lo": ci_f["ba"][0],
                "bearing_file_bal_acc_ci_hi": ci_f["ba"][1],
                "bearing_file_h_rec_mean": mean_hf,
                "bearing_file_h_rec_sd": sd_hf,
                "bearing_file_h_rec_min": float(np.min(h_f)),
                "bearing_file_h_rec_max": float(np.max(h_f)),
                "bearing_file_h_rec_ci_lo": ci_f["h"][0],
                "bearing_file_h_rec_ci_hi": ci_f["h"][1],
                "bearing_file_f_rec_mean": mean_ff,
                "bearing_file_f_rec_sd": sd_ff,
                "bearing_file_f_rec_min": float(np.min(f_f)),
                "bearing_file_f_rec_max": float(np.max(f_f)),
            }

    return bearing_stats_lookup, per_bearing_rows


def compare_with_exp008(
    stage1_summary: list[dict],
    stage1_per_bearing: list[dict],
    stage1_probe: list[dict],
    exp008_dir: str,
    quick: bool,
) -> tuple[list[dict], dict]:
    """將階段 (i) 的重現結果與 results/exp008/ 既有 CSV 逐項比對並回傳誤差摘要。"""
    req_files = ["results.csv", "per_bearing.csv", "bearing_id_probe.csv"]
    missing_csv = [fn for fn in req_files if not os.path.exists(os.path.join(exp008_dir, fn))]
    if missing_csv:
        return [], {
            "status": "SKIPPED_MISSING_EXP008",
            "max_abs_diff": float("nan"),
            "n_metrics_checked": 0,
            "note": f"找不到 {exp008_dir} 內的 {', '.join(missing_csv)}",
        }

    diff_rows: list[dict] = []

    def _read_csv(path: str) -> list[dict]:
        with open(path, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    # 1. results.csv 比對
    ref_results = {
        (r["protocol"], r["norm"], r["group"], r["model"]): r
        for r in _read_csv(os.path.join(exp008_dir, "results.csv"))
    }
    res_cols = [
        "win_bal_acc",
        "win_healthy_rec",
        "win_faulty_rec",
        "win_macro_f1",
        "win_roc_auc",
        "file_bal_acc",
        "file_healthy_rec",
        "file_faulty_rec",
        "file_macro_f1",
        "file_roc_auc",
    ]
    for r in stage1_summary:
        key = (r["protocol"], r["norm"], r["group"], r["model"])
        ref = ref_results.get(key)
        if ref is None:
            continue
        for col in res_cols:
            v_new = float(r[col])
            v_ref = float(ref[col])
            diff_rows.append(
                {
                    "table": "results.csv",
                    "key": "|".join(key),
                    "metric": col,
                    "exp012_stage1": v_new,
                    "exp008_ref": v_ref,
                    "abs_diff": abs(v_new - v_ref),
                }
            )

    # 2. per_bearing.csv 比對（exp008 僅紀錄 LOBO + LogReg_L2）
    ref_pb = {
        (r["norm"], r["group"], r["bearing_code"]): r
        for r in _read_csv(os.path.join(exp008_dir, "per_bearing.csv"))
    }
    for r in stage1_per_bearing:
        if r["protocol"] != "LOBO" or r["model"] != "LogReg_L2":
            continue
        key = (r["norm"], r["group"], r["bearing_code"])
        ref = ref_pb.get(key)
        if ref is None:
            continue
        for col in ["win_recall", "file_recall"]:
            v_new = float(r[col])
            v_ref = float(ref[col])
            diff_rows.append(
                {
                    "table": "per_bearing.csv",
                    "key": "|".join(key),
                    "metric": col,
                    "exp012_stage1": v_new,
                    "exp008_ref": v_ref,
                    "abs_diff": abs(v_new - v_ref),
                }
            )

    # 3. bearing_id_probe.csv 比對
    ref_probe = {
        (r["norm"], r["group"]): r
        for r in _read_csv(os.path.join(exp008_dir, "bearing_id_probe.csv"))
    }
    for r in stage1_probe:
        key = (r["norm"], r["group"])
        ref = ref_probe.get(key)
        if ref is None:
            continue
        for col in ["n_healthy_bearings", "chance_level", "win_id_bal_acc", "file_id_bal_acc"]:
            v_new = float(r[col])
            v_ref = float(ref[col])
            diff_rows.append(
                {
                    "table": "bearing_id_probe.csv",
                    "key": "|".join(key),
                    "metric": col,
                    "exp012_stage1": v_new,
                    "exp008_ref": v_ref,
                    "abs_diff": abs(v_new - v_ref),
                }
            )

    max_diff = max((d["abs_diff"] for d in diff_rows), default=float("nan"))
    if quick:
        status = "INFO_QUICK_MODE"
        note = "quick=True 僅作參考比對（results/exp008 為 quick=False 全量結果）"
    elif max_diff <= 1e-9:
        status = "PASS"
        note = f"階段 (i) 與 results/exp008 完全一致（max_abs_diff={max_diff:.3e} <= 1e-9）"
    else:
        status = "FAIL"
        note = f"階段 (i) 與 results/exp008 存在差異（max_abs_diff={max_diff:.3e} > 1e-9）"

    return diff_rows, {
        "status": status,
        "max_abs_diff": max_diff,
        "n_metrics_checked": len(diff_rows),
        "note": note,
    }


def evaluate_failure_criteria_exp012(
    stages: list[NestedStage],
    all_summary_rows: list[dict],
    all_sig_rows: list[dict],
    max_lat_ms: float,
) -> tuple[list[dict], dict]:
    """依與任務書、README 逐條一致的事前標準檢驗失敗判定（門檻沿用 exp008，絕不放寬）。"""
    per_stage_rows: list[dict] = []

    for stage in stages:
        s_rows = [r for r in all_summary_rows if r["stage"] == stage.key]
        best_f12 = max(
            (
                r
                for r in s_rows
                if r["protocol"] == "LOBO"
                and r["group"] in ("F1", "F1+F2")
                and r["model"] in ("LogReg_L2", "RandomForest", "Thresh_BalAcc")
            ),
            key=lambda r: r["win_bal_acc"],
        )
        b0_match = next(
            r
            for r in s_rows
            if r["protocol"] == "LOBO"
            and r["norm"] == best_f12["norm"]
            and r["group"] == "B0"
            and r["model"] == best_f12["model"]
        )
        sig_match = next(
            s
            for s in all_sig_rows
            if s["stage"] == stage.key
            and s["protocol"] == "LOBO"
            and s["norm"] == best_f12["norm"]
            and s["model"] == best_f12["model"]
            and s["group"] == best_f12["group"]
        )

        fc1_fail = (best_f12["win_bal_acc"] < 0.70) or (best_f12["win_healthy_rec"] < 0.75)
        fc2_fail = (sig_match["delta_win_bal_acc"] < 0.05) and (sig_match["mcnemar_p_file"] >= 0.05)
        fc3_fail = bool(max_lat_ms > 20.0)

        per_stage_rows.append(
            {
                "stage": stage.key,
                "short_label": stage.short_label,
                "best_norm": best_f12["norm"],
                "best_group": best_f12["group"],
                "best_model": best_f12["model"],
                "win_bal_acc": best_f12["win_bal_acc"],
                "win_healthy_rec": best_f12["win_healthy_rec"],
                "bearing_bal_acc": best_f12["bearing_win_bal_acc"],
                "bearing_bal_acc_ci_lo": best_f12["bearing_win_bal_acc_ci_lo"],
                "bearing_bal_acc_ci_hi": best_f12["bearing_win_bal_acc_ci_hi"],
                "bearing_h_rec_mean": best_f12["bearing_win_h_rec_mean"],
                "bearing_h_rec_sd": best_f12["bearing_win_h_rec_sd"],
                "b0_win_bal_acc": b0_match["win_bal_acc"],
                "delta_win_bal_acc": sig_match["delta_win_bal_acc"],
                "mcnemar_p_file": sig_match["mcnemar_p_file"],
                "wilcoxon_p_cells": sig_match["wilcoxon_p_cells"],
                "max_lat_ms": max_lat_ms,
                "fc1_fail": fc1_fail,
                "fc2_fail": fc2_fail,
                "fc3_fail": fc3_fail,
            }
        )

    stage_keys = {r["stage"] for r in per_stage_rows}
    if {"stage3a_table10_no_k006", "stage3b_table10_with_k006"}.issubset(stage_keys):
        core_keys = ["stage3a_table10_no_k006", "stage3b_table10_with_k006"]
    else:
        core_keys = [k for k in ["stage2a_healthy_no_k006", "stage2b_healthy_with_k006"] if k in stage_keys]

    core_rows = [r for r in per_stage_rows if r["stage"] in core_keys]
    overall = {
        "core_stages": core_keys,
        "fc1_fail": any(r["fc1_fail"] for r in core_rows) if core_rows else False,
        "fc2_fail": any(r["fc2_fail"] for r in core_rows) if core_rows else False,
        "fc3_fail": bool(max_lat_ms > 20.0),
    }
    return per_stage_rows, overall


def plot_nested_trajectory(
    stages: list[NestedStage],
    all_summary_rows: list[dict],
    out_path: str,
) -> None:
    """繪製巢狀階段 (i) -> (ii) -> (iii) 在 LOBO 與 LOBO×LOCO 下的指標變化與軸承 95% CI。"""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), dpi=150)
    x = np.arange(len(stages))
    x_labels = [s.key.replace("stage", "S") for s in stages]

    series_specs = [
        ("raw", "F1", "RandomForest", "F1 + RF (raw)", "o-"),
        ("raw", "F1+F2", "RandomForest", "F1+F2 + RF (raw)", "s-"),
        ("cond_norm", "F1", "RandomForest", "F1 + RF (cond_norm)", "^--"),
        ("raw", "B0", "RandomForest", "B0 + RF (raw)", "x:"),
    ]
    panel_specs = [
        ("LOBO", "bearing_win_bal_acc", "bearing_win_bal_acc_ci_lo", "bearing_win_bal_acc_ci_hi", "LOBO: Bearing BalAcc (95% CI)", 0.70),
        ("LOBO", "bearing_win_h_rec_mean", "bearing_win_h_rec_ci_lo", "bearing_win_h_rec_ci_hi", "LOBO: Bearing Healthy Recall (95% CI)", 0.75),
        ("LOBO_LOCO", "bearing_win_bal_acc", "bearing_win_bal_acc_ci_lo", "bearing_win_bal_acc_ci_hi", "LOBO x LOCO: Bearing BalAcc (95% CI)", 0.70),
        ("LOBO_LOCO", "bearing_win_h_rec_mean", "bearing_win_h_rec_ci_lo", "bearing_win_h_rec_ci_hi", "LOBO x LOCO: Bearing Healthy Recall (95% CI)", 0.75),
    ]

    for ax, (proto, val_k, lo_k, hi_k, title, target) in zip(axes.ravel(), panel_specs):
        for norm_m, grp, mdl, lbl, fmt in series_specs:
            ys, err_lo, err_hi = [], [], []
            for s in stages:
                row = next(
                    r
                    for r in all_summary_rows
                    if r["stage"] == s.key
                    and r["protocol"] == proto
                    and r["norm"] == norm_m
                    and r["group"] == grp
                    and r["model"] == mdl
                )
                v = row[val_k]
                ys.append(v)
                err_lo.append(max(0.0, v - row[lo_k]))
                err_hi.append(max(0.0, row[hi_k] - v))
            ax.errorbar(x, ys, yerr=[err_lo, err_hi], fmt=fmt, capsize=3, label=lbl, alpha=0.9)

        ax.axhline(target, color="red", linestyle="--", linewidth=1.0, label=f"Target >= {target:.2f}")
        ax.axhline(0.50, color="gray", linestyle=":", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=15, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_per_bearing_recall(
    target_stage: NestedStage,
    all_per_bearing_rows: list[dict],
    out_path: str,
) -> None:
    """繪製最高擴充階段各軸承的 LOBO 視窗 Recall（區分健康與損壞，標註 K006）。"""
    rows_rf = [
        r
        for r in all_per_bearing_rows
        if r["stage"] == target_stage.key
        and r["protocol"] == "LOBO"
        and r["norm"] == "raw"
        and r["group"] == "F1"
        and r["model"] == "RandomForest"
    ]
    rows_lr = [
        r
        for r in all_per_bearing_rows
        if r["stage"] == target_stage.key
        and r["protocol"] == "LOBO"
        and r["norm"] == "raw"
        and r["group"] == "F1"
        and r["model"] == "LogReg_L2"
    ]
    if not rows_rf:
        return

    bcodes = [r["bearing_code"] for r in rows_rf]
    rf_vals = [r["win_recall"] for r in rows_rf]
    lr_vals = [r["win_recall"] for r in rows_lr]
    x = np.arange(len(bcodes))
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(9.0, 0.7 * len(bcodes)), 4.6), dpi=150)
    ax.bar(x - width / 2, rf_vals, width, label="F1 + RandomForest (raw)", alpha=0.88)
    ax.bar(x + width / 2, lr_vals, width, label="F1 + LogReg_L2 (raw)", alpha=0.88)
    ax.axhline(0.75, color="red", linestyle="--", linewidth=1.0, label="Healthy Recall Target >= 0.75")

    n_h = sum(r["true_label"] == 0 for r in rows_rf)
    if 0 < n_h < len(bcodes):
        ax.axvline(n_h - 0.5, color="black", linestyle="-.", linewidth=1.0, label="Healthy | Damaged")

    labels = [f"{b}*" if b == "K006" else b for b in bcodes]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("LOBO Window Recall")
    ax.set_title(f"Per-Bearing LOBO Recall ({target_stage.key}, * = K006 non-Table10)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_bearing_id_probe_nested(
    stages: list[NestedStage],
    all_probe_rows: list[dict],
    out_path: str,
) -> None:
    """繪製健康軸承 Bearing-ID 探針在各階段之表現與對應隨機基準。"""
    # 僅挑健康數具代表性的階段：(i) 2 顆、(ii-a) 5 顆、(ii-b) 6 顆（若存在）
    pick_keys = [s.key for s in stages if s.key in ("stage1_repro_exp008", "stage2a_healthy_no_k006", "stage2b_healthy_with_k006")]
    if not pick_keys:
        return

    fig, axes = plt.subplots(1, len(pick_keys), figsize=(4.8 * len(pick_keys), 4.2), dpi=150, sharey=True)
    if len(pick_keys) == 1:
        axes = [axes]

    groups = ["B0", "F1", "F2", "F1+F2"]
    x = np.arange(len(groups))
    width = 0.35

    for ax, skey in zip(axes, pick_keys):
        sub = [r for r in all_probe_rows if r["stage"] == skey]
        if not sub:
            continue
        raw_vals = [next(r["file_id_bal_acc"] for r in sub if r["norm"] == "raw" and r["group"] == g) for g in groups]
        norm_vals = [next(r["file_id_bal_acc"] for r in sub if r["norm"] == "cond_norm" and r["group"] == g) for g in groups]
        chance = sub[0]["chance_level"]
        n_hb = sub[0]["n_healthy_bearings"]

        ax.bar(x - width / 2, raw_vals, width, label="raw", alpha=0.85)
        ax.bar(x + width / 2, norm_vals, width, label="cond_norm", alpha=0.85)
        ax.axhline(chance, color="green", linestyle="--", linewidth=1.2, label=f"Chance (1/{n_hb}={chance:.3f})")
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(f"{skey} (N_H={n_hb})", fontsize=9.5)
        ax.legend(fontsize=7.5)

    axes[0].set_ylabel("File-Level Bearing-ID Balanced Accuracy")
    fig.suptitle("Healthy Bearing-ID Linear Probe Across Nested Healthy Sets", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def write_csv(path: str, rows: list[dict]) -> None:
    """將字典列表寫出為 UTF-8 CSV。"""
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_summary_markdown(
    args: argparse.Namespace,
    stages: list[NestedStage],
    stage_meta: dict[str, dict],
    all_summary_rows: list[dict],
    all_sig_rows: list[dict],
    all_per_bearing_rows: list[dict],
    all_probe_rows: list[dict],
    repro_summary: dict,
    latency_stats: dict[str, tuple[float, float]] | None,
    fc_rows: list[dict],
    fc_overall: dict,
    plot_paths: list[str],
) -> str:
    """組合 exp012 的繁體中文摘要報告 Markdown。"""
    quick_banner = " **[快速檢查 --quick，非正式結果]**" if args.quick else ""
    lines = [
        f"# exp012 Paderborn 增加健康軸承後嚴格跨軸承檢驗（seed={args.seed}, quick={args.quick}）{quick_banner}",
        "",
        f"- **資料目錄**：`{args.data_dir}`",
        f"- **快取目錄**：`{args.cache_dir}`（`resume={args.resume}`, `workers={args.workers}`）",
        f"- **執行階段數**：{len(stages)} 組巢狀設定",
        "",
        "## 1. 階段 (i) 重現 exp008 自動比對結果",
        "",
        f"- **比對來源**：`{args.exp008_dir}`",
        f"- **比對狀態**：**{repro_summary['status']}**（檢查指標數 {repro_summary['n_metrics_checked']}，"
        f"最大絕對差 `max_abs_diff = {repro_summary['max_abs_diff']:.3e}`）",
        f"- **說明**：{repro_summary['note']}",
        "",
        "## 2. 巢狀比較各階段最佳組合與關鍵對照（LOBO / LOBO×LOCO）",
        "",
        "> 註：同時列「視窗/檔案整體指標（與 exp008 門檻對齊）」與「軸承層級巨集平均 ± 軸承 SD [拔靴 95% CI]（以實體軸承為獨立單位）」。",
        "",
        "| 階段 | 軸承組成 | 協議 | 最佳/對照設定 (norm / group / model) | 視窗 BalAcc | 視窗 Healthy Rec | 檔案 BalAcc | 軸承 BalAcc ± SE [95% CI] | 軸承 Healthy Rec 平均 ± SD [min–max] |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for stage in stages:
        meta = stage_meta[stage.key]
        comp_str = f"{meta['n_healthy']}H+{meta['n_damaged']}D ({meta['n_files']} 檔)"
        for proto in ["LOBO", "LOBO_LOCO"]:
            s_proto = [r for r in all_summary_rows if r["stage"] == stage.key and r["protocol"] == proto]
            best_f12 = max(
                (
                    r
                    for r in s_proto
                    if r["group"] in ("F1", "F1+F2")
                    and r["model"] in ("LogReg_L2", "RandomForest", "Thresh_BalAcc")
                ),
                key=lambda r: r["win_bal_acc"],
            )
            b0_match = next(
                r
                for r in s_proto
                if r["norm"] == best_f12["norm"]
                and r["group"] == "B0"
                and r["model"] == best_f12["model"]
            )
            lr_f1 = next(
                r
                for r in s_proto
                if r["norm"] == "raw" and r["group"] == "F1" and r["model"] == "LogReg_L2"
            )
            seen_keys = set()
            for tag_lbl, r in [("最佳F1/F1+F2", best_f12), ("同設定B0", b0_match), ("線性F1(raw)", lr_f1)]:
                k = (r["norm"], r["group"], r["model"])
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                lines.append(
                    f"| {stage.short_label} | {comp_str} | {proto} | "
                    f"[{tag_lbl}] `{r['norm']} / {r['group']} / {r['model']}` | "
                    f"{r['win_bal_acc']:.3f} | {r['win_healthy_rec']:.3f} | {r['file_bal_acc']:.3f} | "
                    f"{r['bearing_win_bal_acc']:.3f} ± {r['bearing_win_bal_acc_se']:.3f} "
                    f"[{r['bearing_win_bal_acc_ci_lo']:.3f}, {r['bearing_win_bal_acc_ci_hi']:.3f}] | "
                    f"{r['bearing_win_h_rec_mean']:.3f} ± {r['bearing_win_h_rec_sd']:.3f} "
                    f"[{r['bearing_win_h_rec_min']:.3f}–{r['bearing_win_h_rec_max']:.3f}] |"
                )

    lines += [
        "",
        "## 3. 含 / 不含 `K006` 敏感度對照（LOBO，`F1` + `RandomForest` / `LogReg_L2` raw）",
        "",
        "| 階段比較 | 設定 | 不含 K006 視窗 BalAcc (Healthy Rec) | 含 K006 視窗 BalAcc (Healthy Rec) | 差異 ΔBalAcc (含−不含) | K006 自身視窗 Healthy Rec |",
        "|---|---|---|---|---|---|",
    ]
    pair_defs = [
        ("只加健康 (ii-a vs ii-b)", "stage2a_healthy_no_k006", "stage2b_healthy_with_k006"),
        ("Table 10 全組 (iii-a vs iii-b)", "stage3a_table10_no_k006", "stage3b_table10_with_k006"),
    ]
    stage_key_set = {s.key for s in stages}
    for pname, ka, kb in pair_defs:
        if ka not in stage_key_set or kb not in stage_key_set:
            continue
        for mdl in ["RandomForest", "LogReg_L2"]:
            ra = next(
                r
                for r in all_summary_rows
                if r["stage"] == ka
                and r["protocol"] == "LOBO"
                and r["norm"] == "raw"
                and r["group"] == "F1"
                and r["model"] == mdl
            )
            rb = next(
                r
                for r in all_summary_rows
                if r["stage"] == kb
                and r["protocol"] == "LOBO"
                and r["norm"] == "raw"
                and r["group"] == "F1"
                and r["model"] == mdl
            )
            k6_row = next(
                r
                for r in all_per_bearing_rows
                if r["stage"] == kb
                and r["protocol"] == "LOBO"
                and r["norm"] == "raw"
                and r["group"] == "F1"
                and r["model"] == mdl
                and r["bearing_code"] == "K006"
            )
            lines.append(
                f"| {pname} | `F1 / {mdl} (raw)` | "
                f"{ra['win_bal_acc']:.3f} ({ra['win_healthy_rec']:.3f}) | "
                f"{rb['win_bal_acc']:.3f} ({rb['win_healthy_rec']:.3f}) | "
                f"{rb['win_bal_acc'] - ra['win_bal_acc']:+.3f} | {k6_row['win_recall']:.3f} |"
            )

    target_stage = stages[-1]
    lines += [
        "",
        f"## 4. 個別軸承 LOBO 明細（最高擴充階段 `{target_stage.key}`，`F1` `raw`，全部軸承見 `per_bearing.csv`）",
        "",
        "> 註：單顆軸承僅具單一真實類別，故 `Recall` 對健康軸承即為 **Healthy Recall**、對損壞軸承即為 **Faulty Recall**；`BalAcc (vs 異類)` 係將該軸承 Recall 與異類整體 OOF 平均 Recall 配對計算。",
        "",
        "| 軸承代號 | 類別 | 模型 | 視窗 Recall / Healthy Rec | 檔案 Recall / Healthy Rec | 視窗 BalAcc (vs 異類) | 檔案 BalAcc (vs 異類) |",
        "|---|---|---|---|---|---|---|",
    ]
    for mdl in ["RandomForest", "LogReg_L2"]:
        pb_sub = [
            r
            for r in all_per_bearing_rows
            if r["stage"] == target_stage.key
            and r["protocol"] == "LOBO"
            and r["norm"] == "raw"
            and r["group"] == "F1"
            and r["model"] == mdl
        ]
        for pr in pb_sub:
            lbl_s = "健康 (0)" if pr["true_label"] == 0 else f"損壞 ({pr['damage_group']})"
            lines.append(
                f"| {pr['bearing_code']} | {lbl_s} | {mdl} | "
                f"{pr['win_recall']:.3f} | {pr['file_recall']:.3f} | "
                f"{pr['win_bal_acc_vs_opp']:.3f} | {pr['file_bal_acc_vs_opp']:.3f} |"
            )

    lines += [
        "",
        "## 5. 健康軸承 Bearing-ID 線性探針（跨工況 LOCO，含各階段隨機基準）",
        "",
        "| 階段 | 健康軸承數 $N_H$ | 隨機基準 ($1/N_H$) | 正規化 | 特徵組 | 視窗 ID BalAcc | 視窗超越隨機 | 檔案 ID BalAcc | 檔案超越隨機 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for pr in all_probe_rows:
        lines.append(
            f"| {pr['stage']} | {pr['n_healthy_bearings']} | {pr['chance_level']:.3f} | "
            f"{pr['norm']} | {pr['group']} | {pr['win_id_bal_acc']:.3f} | "
            f"{pr['win_excess_over_chance']:+.3f} | {pr['file_id_bal_acc']:.3f} | "
            f"{pr['file_excess_over_chance']:+.3f} |"
        )

    lines += [
        "",
        "## 6. 單一 0.2 s 視窗（12,800 點）CPU 推論延遲",
        "",
        "| 特徵組 | 平均耗時 (ms) | P95 耗時 (ms) | 是否 <= 20 ms |",
        "|---|---|---|---|",
    ]
    if latency_stats:
        for gname, (mean_ms, p95_ms) in latency_stats.items():
            lines.append(f"| {gname} | {mean_ms:.2f} | {p95_ms:.2f} | {'是' if mean_ms <= 20.0 else '否'} |")

    lines += [
        "",
        "## 7. 事前失敗判定自動檢查（與任務書、README 逐條一致）",
        "",
        "| 階段 | LOBO 最佳 F1/F1+F2 組合 | 視窗 BalAcc | 視窗 Healthy Rec | 軸承 BalAcc [95% CI] | 相對 B0 ΔBalAcc | McNemar p (檔) | Wilcoxon p (單元) | FC1 (<0.70 或 <0.75) | FC2 (Δ<0.05 且 p>=0.05) | FC3 (>20ms) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in fc_rows:
        lines.append(
            f"| {r['short_label']} | `{r['best_norm']} / {r['best_group']} / {r['best_model']}` | "
            f"{r['win_bal_acc']:.3f} | {r['win_healthy_rec']:.3f} | "
            f"{r['bearing_bal_acc']:.3f} [{r['bearing_bal_acc_ci_lo']:.3f}, {r['bearing_bal_acc_ci_hi']:.3f}] | "
            f"{r['delta_win_bal_acc']:+.3f} | {r['mcnemar_p_file']:.4g} | {r['wilcoxon_p_cells']:.4g} | "
            f"{'觸發失敗' if r['fc1_fail'] else '通過'} | "
            f"{'觸發失敗' if r['fc2_fail'] else '通過'} | "
            f"{'觸發失敗' if r['fc3_fail'] else '通過'} |"
        )

    lines += [
        "",
        f"- **核心擴充階段整體判定（聚焦 `{', '.join(fc_overall['core_stages'])}`）**：",
        f"  - 失敗判定 1（LOBO BalAcc < 0.70 或 Healthy Recall < 0.75）：{'**觸發失敗**' if fc_overall['fc1_fail'] else '通過'}",
        f"  - 失敗判定 2（相對 B0 增益 < 0.05 且檔案 McNemar p >= 0.05）：{'**觸發失敗**' if fc_overall['fc2_fail'] else '通過'}",
        f"  - 失敗判定 3（單視窗計算平均耗時 > 20 ms）：{'**觸發失敗**' if fc_overall['fc3_fail'] else '通過'}",
        "",
        f"圖表：{', '.join(f'`{p}`' for p in plot_paths)}",
    ]
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="exp012: Paderborn 增加健康軸承後嚴格跨軸承（LOBO / LOBO×LOCO）巢狀檢驗"
    )
    ap.add_argument("--quick", action="store_true", help="快速模式（每顆軸承每工況最多抽 2 檔，輸出至 results/exp012/quick/）")
    ap.add_argument("--seed", type=int, default=0, help="亂數種子（預設 0，與 exp008 一致）")
    ap.add_argument("--workers", type=int, default=1, help="特徵提取平行工作進程數（預設 1）")
    ap.add_argument("--resume", action="store_true", help="啟用每軸承特徵快取續跑（比對特徵設定雜湊）")
    ap.add_argument(
        "--stages",
        choices=["all", "healthy-only"],
        default="all",
        help="執行階段範圍：all（全部 5 組巢狀）或 healthy-only（僅 (i) 與 (ii)）",
    )
    ap.add_argument(
        "--include-extra-damaged",
        action="store_true",
        help="額外納入選用真實損壞軸承（KI17, KB23, KB24, KB27）",
    )
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Paderborn .mat 根目錄")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="每軸承特徵快取目錄（位於 data/raw/ 下）")
    ap.add_argument("--exp008-dir", default=DEFAULT_EXP008_DIR, help="exp008 輸出目錄（用於自動重現比對）")
    ap.add_argument("--out", default=None, help="輸出資料夾（預設 formal=results/exp012, quick=results/exp012/quick）")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out if args.out is not None else (
        os.path.join("results", "exp012", "quick") if args.quick else os.path.join("results", "exp012")
    )

    stages = build_stages(args.stages, args.include_extra_damaged)
    required_bearings: list[str] = []
    for st in stages:
        for b in st.all_bearings:
            if b not in required_bearings:
                required_bearings.append(b)

    all_records = pb.discover_mat_files(args.data_dir)
    if not all_records:
        print(
            f"[錯誤] 在 {args.data_dir} 未找到任何 Paderborn .mat 檔案（不執行自動下載）。\n"
            f"請先手動下載並解壓至 {args.data_dir}，或參考 docs/tasks/exp012-paderborn-healthy.md 第 7 節。"
        )
        raise SystemExit(1)

    by_bearing: dict[str, list[pb.BearingRecord]] = {}
    for rec in all_records:
        by_bearing.setdefault(rec.bearing_code, []).append(rec)

    check_required_bearings(by_bearing, required_bearings, args.data_dir)

    selected_by_bearing = select_records_nested(
        by_bearing,
        required_bearings,
        quick=args.quick,
        seed=args.seed,
    )

    # 先量測單一 0.2 s 視窗推論延遲（以 K001 首筆量測為基準，與 exp008 一致）
    ref_rec = selected_by_bearing[BASE_HEALTHY[0]][0]
    i1_ref, i2_ref, spd_ref = exp008.load_dual_signals(ref_rec.path)
    latency_stats = exp008.benchmark_single_window_latency(i1_ref, i2_ref, spd_ref)
    max_lat_ms = max(v[0] for v in latency_stats.values()) if latency_stats else float("nan")

    feat_cfg = compute_feature_config_payload(quick=args.quick, seed=args.seed)
    bearing_data = load_or_extract_all_bearings(
        selected_by_bearing=selected_by_bearing,
        bearing_order=required_bearings,
        cache_dir=args.cache_dir,
        feat_cfg=feat_cfg,
        resume=args.resume,
        workers=max(1, int(args.workers)),
    )

    feat_indices = {
        gname: [exp008.ALL_FEATS.index(fn) for fn in fnames]
        for gname, fnames in exp008.FEAT_GROUPS.items()
    }

    all_summary_rows: list[dict] = []
    all_sig_rows: list[dict] = []
    all_per_bearing_rows: list[dict] = []
    all_probe_rows: list[dict] = []
    stage_meta: dict[str, dict] = {}

    for stage in stages:
        print(f"\n[exp012] 執行階段 {stage.key}：{stage.description}")
        X, y, bearings, conditions, file_ids, dmg_group_map = assemble_stage_arrays(
            stage, selected_by_bearing, bearing_data
        )
        n_files = int(len(np.unique(file_ids)))
        stage_meta[stage.key] = {
            "n_healthy": len(stage.healthy),
            "n_damaged": len(stage.damaged),
            "n_files": n_files,
            "n_windows": int(len(y)),
        }
        print(
            f"  健康 {len(stage.healthy)} 顆 {list(stage.healthy)} | "
            f"損壞 {len(stage.damaged)} 顆 {list(stage.damaged)} | "
            f"{n_files} 檔 / {len(y)} 視窗"
        )

        stage_oof_lookup: dict[tuple[str, str, str, str], dict] = {}
        stage_summary_rows: list[dict] = []

        for proto in ["LOBO", "LOBO_LOCO"]:
            for norm_mode in ["raw", "cond_norm"]:
                s_rows, o_store = exp008.run_protocol(
                    X,
                    y,
                    bearings,
                    conditions,
                    file_ids,
                    protocol=proto,
                    norm_mode=norm_mode,
                    feat_indices=feat_indices,
                    seed=args.seed,
                )
                b_stats, pb_rows = compute_bearing_level_analysis(
                    stage=stage,
                    proto=proto,
                    norm_mode=norm_mode,
                    oof_store=o_store,
                    y=y,
                    bearings=bearings,
                    dmg_group_map=dmg_group_map,
                    seed=args.seed,
                )
                all_per_bearing_rows.extend(pb_rows)

                for row in s_rows:
                    enriched = {"stage": stage.key}
                    enriched.update(row)
                    enriched.update(b_stats[(row["group"], row["model"])])
                    stage_summary_rows.append(enriched)
                    all_summary_rows.append(enriched)

                for (gname, mname), val in o_store.items():
                    stage_oof_lookup[(proto, norm_mode, gname, mname)] = val

        # 與 B0 配對顯著性檢定（沿用 exp008）
        for proto in ["LOBO", "LOBO_LOCO"]:
            for norm_mode in ["raw", "cond_norm"]:
                for mname in ["LogReg_L2", "RandomForest", "Thresh_BalAcc"]:
                    base = stage_oof_lookup[(proto, norm_mode, "B0", mname)]
                    base_ba = next(
                        r["win_bal_acc"]
                        for r in stage_summary_rows
                        if r["protocol"] == proto
                        and r["norm"] == norm_mode
                        and r["group"] == "B0"
                        and r["model"] == mname
                    )
                    for gname in ["F1", "F2", "F1+F2"]:
                        cand = stage_oof_lookup[(proto, norm_mode, gname, mname)]
                        cand_ba = next(
                            r["win_bal_acc"]
                            for r in stage_summary_rows
                            if r["protocol"] == proto
                            and r["norm"] == norm_mode
                            and r["group"] == gname
                            and r["model"] == mname
                        )
                        p_mcn_w = exp008.mcnemar_pvalue(y, base["pred_w"], cand["pred_w"])
                        p_mcn_f = exp008.mcnemar_pvalue(base["y_f"], base["pred_f"], cand["pred_f"])
                        p_wil_c, n_cells = exp008.wilcoxon_cell_pvalue(
                            base["y_f"], base["pred_f"], cand["pred_f"], base["bear_f"], base["cond_f"]
                        )
                        all_sig_rows.append(
                            {
                                "stage": stage.key,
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

        # Bearing-ID 線性探針（含隨機基準與超越隨機幅度）
        for norm_mode in ["raw", "cond_norm"]:
            p_rows = exp008.run_bearing_id_probe(
                X, y, bearings, conditions, file_ids, norm_mode, feat_indices, args.seed
            )
            for pr in p_rows:
                chance = float(pr["chance_level"])
                denom = max(1.0 - chance, 1e-12)
                w_acc = float(pr["win_id_bal_acc"])
                f_acc = float(pr["file_id_bal_acc"])
                all_probe_rows.append(
                    {
                        "stage": stage.key,
                        "norm": pr["norm"],
                        "group": pr["group"],
                        "n_healthy_bearings": pr["n_healthy_bearings"],
                        "chance_level": chance,
                        "win_id_bal_acc": w_acc,
                        "win_excess_over_chance": w_acc - chance,
                        "win_norm_leakage": (w_acc - chance) / denom,
                        "file_id_bal_acc": f_acc,
                        "file_excess_over_chance": f_acc - chance,
                        "file_norm_leakage": (f_acc - chance) / denom,
                    }
                )

    # 自動比對階段 (i) 與 results/exp008/
    stage1_summary = [r for r in all_summary_rows if r["stage"] == "stage1_repro_exp008"]
    stage1_pb = [r for r in all_per_bearing_rows if r["stage"] == "stage1_repro_exp008"]
    stage1_probe = [r for r in all_probe_rows if r["stage"] == "stage1_repro_exp008"]
    repro_diffs, repro_summary = compare_with_exp008(
        stage1_summary, stage1_pb, stage1_probe, args.exp008_dir, quick=args.quick
    )
    print(f"\n[exp008 重現比對] {repro_summary['status']} | {repro_summary['note']}")

    # 失敗判定檢查
    fc_rows, fc_overall = evaluate_failure_criteria_exp012(
        stages, all_summary_rows, all_sig_rows, max_lat_ms
    )

    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "results.csv"), all_summary_rows)
    write_csv(os.path.join(out_dir, "significance.csv"), all_sig_rows)
    write_csv(os.path.join(out_dir, "per_bearing.csv"), all_per_bearing_rows)
    write_csv(os.path.join(out_dir, "bearing_id_probe.csv"), all_probe_rows)
    write_csv(os.path.join(out_dir, "exp008_repro_diff.csv"), repro_diffs)
    write_csv(os.path.join(out_dir, "failure_criteria.csv"), fc_rows)

    p1 = os.path.join(out_dir, "nested_lobo_trajectory.png")
    p2 = os.path.join(out_dir, "per_bearing_recall.png")
    p3 = os.path.join(out_dir, "bearing_id_probe_nested.png")
    plot_nested_trajectory(stages, all_summary_rows, p1)
    plot_per_bearing_recall(stages[-1], all_per_bearing_rows, p2)
    plot_bearing_id_probe_nested(stages, all_probe_rows, p3)

    summary_md = build_summary_markdown(
        args=args,
        stages=stages,
        stage_meta=stage_meta,
        all_summary_rows=all_summary_rows,
        all_sig_rows=all_sig_rows,
        all_per_bearing_rows=all_per_bearing_rows,
        all_probe_rows=all_probe_rows,
        repro_summary=repro_summary,
        latency_stats=latency_stats,
        fc_rows=fc_rows,
        fc_overall=fc_overall,
        plot_paths=[p1, p2, p3],
    )
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary_md)
    print(f"\n[exp012] 已輸出所有結果與圖表至：{out_dir}")
    print(summary_md)


if __name__ == "__main__":
    main()
