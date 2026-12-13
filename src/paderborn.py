"""Paderborn University Bearing Dataset (.mat) 讀取與滑動視窗特徵計算模組。

對應 exp001 (src/sim.py) 的三個滑動視窗特徵：
  1. rms_resid : 相電流去直流殘差之滑動視窗 RMS
  2. var_resid : 相電流去直流殘差之滑動視窗變異數
  3. err_rate  : 轉速回饋變化率之滑動視窗平均絕對差分（因 Paderborn 無位置追蹤誤差，
                 以驅動器可測得之 speed 訊號變化率作為運動回饋代理指標）

可獨立執行以檢查已下載資料夾內的 .mat 檔並印出基本摘要；
完整特徵分布與 AUC 實驗流程請見 src/exp003.py。
"""
from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import loadmat

FS_CURRENT = 64_000   # Paderborn 相電流預設取樣率 64 kHz
WINDOW_SEC = 0.2      # 與 src/sim.py 一致的 0.2 秒滑動視窗
HOP_SEC = 0.05        # 0.05 秒步進，避免 64 kHz 全視窗展開造成記憶體爆量

BEARING_RE = re.compile(r"_(K[A-Z]?\d{2,3})_", re.IGNORECASE)
COND_RE = re.compile(r"(N\d+_M\d+_F\d+)", re.IGNORECASE)


@dataclass
class BearingRecord:
    path: str
    filename: str
    bearing_code: str
    condition: str
    label: int          # 0 = 健康 (K0xx), 1 = 損壞 (KA/KI/KB)
    damage_group: str   # healthy / outer / inner / compound


def parse_metadata(path: str) -> BearingRecord:
    """由檔名（如 N15_M07_F10_K001_1.mat）解析軸承代號、工況與健康標籤。"""
    fname = os.path.basename(path)
    m_b = BEARING_RE.search(fname)
    if m_b:
        code = m_b.group(1).upper()
    else:
        # 若檔名無標準前綴，嘗試從上層資料夾名稱取得軸承代號
        parent = os.path.basename(os.path.dirname(path)).upper()
        code = parent if parent.startswith("K") else "UNKNOWN"

    m_c = COND_RE.search(fname)
    cond = m_c.group(1).upper() if m_c else "UNKNOWN"

    if code.startswith("KA"):
        label, group = 1, "outer"
    elif code.startswith("KI"):
        label, group = 1, "inner"
    elif code.startswith("KB"):
        label, group = 1, "compound"
    elif code.startswith("K0") or re.match(r"^K\d+$", code):
        label, group = 0, "healthy"
    else:
        raise ValueError(f"無法由檔名辨識健康或損壞標籤：{path}")

    return BearingRecord(
        path=path,
        filename=fname,
        bearing_code=code,
        condition=cond,
        label=label,
        damage_group=group,
    )


def discover_mat_files(data_dir: str) -> list[BearingRecord]:
    """遞迴掃描資料夾內的 .mat 檔並依檔名排序回傳。"""
    records: list[BearingRecord] = []
    if not os.path.isdir(data_dir):
        return records
    for root, _, files in os.walk(data_dir):
        for fn in sorted(files):
            if fn.lower().endswith(".mat"):
                full_path = os.path.join(root, fn)
                try:
                    records.append(parse_metadata(full_path))
                except ValueError:
                    continue
    records.sort(key=lambda r: (r.label, r.bearing_code, r.condition, r.filename))
    return records


def _extract_y_channels(mat_dict: dict) -> dict[str, np.ndarray]:
    """相容兩種 Paderborn .mat 儲存格式（Y 結構陣列或 Y 欄位字典）。"""
    root_obj = None
    if "Y" in mat_dict:
        root_obj = mat_dict["Y"]
    else:
        for k, v in mat_dict.items():
            if k.startswith("__"):
                continue
            if isinstance(v, dict) and "Y" in v:
                root_obj = v["Y"]
                break

    if root_obj is None:
        raise KeyError("在 .mat 檔中找不到 'Y' 訊號結構。")

    channels: dict[str, np.ndarray] = {}
    if isinstance(root_obj, dict):
        # 格式 A：Y 直接是 {channel_name: array_or_dict}
        for name, val in root_obj.items():
            if isinstance(val, dict) and "Data" in val:
                channels[str(name)] = np.asarray(val["Data"], dtype=np.float64).ravel()
            else:
                arr = np.asarray(val, dtype=np.float64).ravel()
                if arr.size > 0:
                    channels[str(name)] = arr
    elif isinstance(root_obj, (list, tuple, np.ndarray)):
        # 格式 B：dSPACE 匯出的頻道列表，每項含 Name 與 Data
        items = list(np.asarray(root_obj, dtype=object).ravel())
        for item in items:
            if isinstance(item, dict) and "Name" in item and "Data" in item:
                name = str(item["Name"]).strip()
                channels[name] = np.asarray(item["Data"], dtype=np.float64).ravel()

    if not channels:
        raise ValueError("已找到 'Y' 結構但無法解析任何訊號頻道。")
    return channels


def load_signals(mat_path: str) -> tuple[np.ndarray, np.ndarray]:
    """讀取單一 .mat 檔中的相電流 (phase_current_1) 與轉速 (speed)。"""
    mat = loadmat(mat_path, simplify_cells=True)
    channels = _extract_y_channels(mat)

    cur_key = next((k for k in ["phase_current_1", "phase_current_2"] if k in channels), None)
    if cur_key is None:
        raise KeyError(f"{mat_path} 缺少 phase_current_1 / phase_current_2，可用頻道：{list(channels)}")

    spd_key = next((k for k in ["speed", "Speed"] if k in channels), None)
    if spd_key is None:
        raise KeyError(f"{mat_path} 缺少 speed 頻道，可用頻道：{list(channels)}")

    current = channels[cur_key]
    speed = channels[spd_key]
    return current, speed


def compute_window_features(
    current: np.ndarray,
    speed: np.ndarray,
    fs_current: int = FS_CURRENT,
    window_sec: float = WINDOW_SEC,
    hop_sec: float = HOP_SEC,
) -> dict[str, np.ndarray]:
    """計算與 exp001 相同的三個滑動視窗特徵（採步進抽樣以節省記憶體）。"""
    w_cur = min(int(round(window_sec * fs_current)), len(current))
    hop_cur = max(1, int(round(hop_sec * fs_current)))
    if w_cur < 2:
        raise ValueError("相電流訊號過短，無法建立滑動視窗。")

    # 去直流偏移，保留交流基頻與故障調變分量作為電流殘差
    resid = current - float(np.mean(current))
    cur_wins = sliding_window_view(resid, w_cur)[::hop_cur]
    rms_resid = np.sqrt(np.mean(cur_wins ** 2, axis=1))
    var_resid = np.var(cur_wins, axis=1)

    n_win = len(rms_resid)
    # 轉速頻道取樣率可能低於相電流（例如 4 kHz vs 64 kHz），依訊號長度比例對齊 0.2 秒視窗
    spd_diff = np.abs(np.diff(speed, prepend=speed[0]))
    w_spd = max(2, min(int(round(w_cur * len(speed) / max(len(current), 1))), len(spd_diff)))
    spd_all = np.mean(sliding_window_view(spd_diff, w_spd), axis=1)
    idx = np.linspace(0, len(spd_all) - 1, num=n_win).astype(int)
    err_rate = spd_all[idx]

    return {
        "rms_resid": rms_resid,
        "var_resid": var_resid,
        "err_rate": err_rate,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="檢查 Paderborn .mat 檔案並測試特徵擷取")
    ap.add_argument("--data-dir", default=os.path.join("data", "raw", "paderborn"))
    args = ap.parse_args()

    records = discover_mat_files(args.data_dir)
    if not records:
        print(
            f"在 {args.data_dir} 未找到 .mat 檔案。\n"
            "請先執行 `python scripts/download_paderborn.py --extract` 下載並解壓縮公開資料集。"
        )
        raise SystemExit(1)

    n_healthy = sum(r.label == 0 for r in records)
    n_damaged = sum(r.label == 1 for r in records)
    print(f"找到 {len(records)} 個 .mat 檔（健康 {n_healthy}、損壞 {n_damaged}）。測試讀取前 1 筆：")
    cur, spd = load_signals(records[0].path)
    feats = compute_window_features(cur, spd)
    print(
        f"  檔案：{records[0].filename} ({records[0].damage_group}) | "
        f"current={len(cur)}, speed={len(spd)}, windows={len(feats['rms_resid'])}"
    )


if __name__ == "__main__":
    main()
