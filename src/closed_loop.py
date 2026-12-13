"""閉迴路單軸伺服機電動態模擬器（供 exp009 與後續 exp010 使用）。

受控體為簡化單軸伺服馬達（PMSM q 軸／直流伺服等效）：
  - 狀態：位置 theta (rad)、轉速 omega (rad/s)、q 軸電流 i_q (A)
  - 控制器：位置 P 迴路（含速度前饋）+ 轉速 PI 迴路 + 電流 PI 內迴路，
    具電壓上限 (V_max) 與電流飽和上限 (I_max) 及積分抗飽和（anti-windup）。
  - 模擬頻率：2 kHz（dt = 0.0005 s）RK4 積分，降採樣輸出為與 src/sim.py 相同的 100 Hz。

保護動作回饋介面 `step(action)`：
  - NORMAL：依名目梯形加減速命令運轉
  - DERATE：將運動命令之最高速度與加速度限制為 `derate_ratio`（預設 50%）
  - STOP  ：速度與加速度命令歸零（位置命令凍結以免人為階躍跳變）、
            切斷電流輸出（經繞組 R/L 衰減至 0）並啟動機械煞車保持

注意：所有馬達與控制器參數皆為合理之「假設值」（約 200–400 W 級 48 V 工業伺服軸），
未採用特定廠牌型號規格書。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

# 取樣與時間設定
FS_SIM = 2000                  # 內部物理與電流迴路模擬頻率 (Hz)
FS_OUT = 100                   # 外部輸出與 step(action) 決策頻率 (Hz)，對齊 sim.py
SUBSTEPS = FS_SIM // FS_OUT    # 每一步 100 Hz 推進 20 個 0.5 ms 子步
DT_SIM = 1.0 / FS_SIM
DT_OUT = 1.0 / FS_OUT
DUR = 20.0                     # 單次運轉秒數
N = int(FS_OUT * DUR)          # 2000 點，與 sim.py 一致

# 保護動作列舉
NORMAL = "NORMAL"
DERATE = "DERATE"
STOP = "STOP"
ACTIONS = (NORMAL, DERATE, STOP)

# 三組互不重疊的預設隨機種子範圍（另預留 1000–1099 供 exp009 單元驗證使用）
SEED_RANGES = {
    "verify": (1000, 1099),     # exp009 驗證專用
    "baseline": (10000, 10999), # 基線正常集（建立門檻基準）
    "tune": (20000, 29999),     # 獨立調參集
    "test": (30000, 39999),     # 獨立測試集
}

# exp002 對應之三組預設合法換載持續時間區間（秒）
SPIKE_RANGES = {
    "0.3-1.0s": (0.3, 1.0),
    "0.5-2.0s": (0.5, 2.0),
    "1.0-3.0s": (1.0, 3.0),
}


@dataclass(frozen=True)
class PlantParams:
    """單軸伺服受控體與串級控制器參數（皆為假設值，SI 單位）。"""

    # 機械與電氣參數（假設值）
    J: float = 5.0e-4          # 轉動慣量 (kg*m^2)
    B0: float = 2.0e-3         # 名目黏性摩擦係數 (N*m*s/rad)
    tau_c0: float = 0.08       # 名目庫倫摩擦 (N*m)
    omega_coul: float = 2.0    # 庫倫摩擦平滑轉速尺度 (rad/s)
    Kt: float = 0.25           # 轉矩常數 (N*m/A)
    Ke: float = 0.25           # 反電動勢常數 (V*s/rad)
    R: float = 1.2             # 繞組電阻 (Ohm)
    L: float = 0.005           # q 軸電感 (H)，電氣時間常數 L/R ≈ 4.17 ms
    V_max: float = 48.0        # 匯流排電壓上限 (V)
    I_max: float = 10.0        # 電流飽和上限 (A)
    I_hard: float = 8.5        # 供後續保護策略參考之硬性過流門檻 (A)

    # 串級控制器增益（假設值，依極點配置選取）
    K_pp: float = 15.0         # 位置迴路比例增益 (1/s)
    K_ff: float = 1.0          # 速度前饋比例
    K_pv: float = 0.12         # 轉速迴路比例增益 (A*s/rad)
    K_iv: float = 1.8          # 轉速迴路積分增益 (A/rad)
    K_pi: float = 1.5          # 電流迴路比例增益 (Ohm)
    K_ii: float = 360.0        # 電流迴路積分增益 (Ohm/s)

    # 保護參數
    derate_ratio: float = 0.5  # DERATE 速度與加速度限制比例（預設 50%）
    B_brake: float = 0.15      # STOP 機械煞車阻尼 (N*m*s/rad)
    tau_brake: float = 1.5     # STOP 機械煞車轉矩 (N*m)

    # 量測雜訊標準差（假設值，加在 100 Hz 輸出訊號）
    noise_i: float = 0.05      # 相電流雜訊 (A)
    noise_vel: float = 0.2     # 轉速雜訊 (rad/s)
    noise_pos: float = 0.002   # 位置編碼器雜訊 (rad)

    # 故障參數（假設值）
    gradual_dB_max: float = 0.015  # 漸進退化最大額外黏性摩擦 (N*m*s/rad)
    gradual_ramp_s: float = 4.0    # 漸進退化斜坡時間 (s)，對應 sim.py
    severe_tau_jam: float = 3.5    # 突發卡死庫倫阻力 (N*m)
    severe_dB_jam: float = 0.15    # 突發卡死額外阻尼 (N*m*s/rad)
    severe_omega_jam: float = 10.0 # 卡死摩擦平滑轉速尺度 (rad/s)


class ClosedLoopEnv:
    """閉迴路單軸伺服模擬環境，提供 reset() 與 step(action) 介面。"""

    def __init__(self, params: PlantParams | None = None) -> None:
        self.params = params or PlantParams()
        self.kind = "normal"
        self.onset: int | None = None
        self.deadline: int | None = None
        self.spike_intervals: list[tuple[int, int, float]] = []
        self._reset_flag = False

    def _build_scenario(
        self,
        rng: np.random.Generator,
        kind: str,
        spike_range_s: tuple[float, float],
    ) -> None:
        """預先由 rng 建構本回合的運動規劃、合法換載、故障剖面與量測雜訊。"""
        n_sim = N * SUBSTEPS
        v_plan = np.zeros(n_sim, dtype=np.float64)
        a_limit = np.zeros(n_sim, dtype=np.float64)

        # 1. 反覆梯形加減速命令（速度 >= 0 之單向分度運動）
        t = 0
        while t < n_sim:
            v_cru = float(rng.uniform(60.0, 90.0))
            acc_n = max(int(round(rng.uniform(0.25, 0.50) * FS_SIM)), 1)
            cru_n = max(int(round(rng.uniform(0.60, 1.40) * FS_SIM)), 1)
            dw_n = max(int(round(rng.uniform(0.20, 0.50) * FS_SIM)), 1)
            a_cyc = v_cru / (acc_n * DT_SIM)
            seg = np.concatenate([
                np.linspace(0.0, v_cru, acc_n, endpoint=False),
                np.full(cru_n, v_cru, dtype=np.float64),
                np.linspace(v_cru, 0.0, acc_n, endpoint=False),
                np.zeros(dw_n, dtype=np.float64),
            ])
            take = min(len(seg), n_sim - t)
            v_plan[t:t + take] = seg[:take]
            a_limit[t:t + take] = a_cyc
            t += take

        self._v_plan = v_plan
        self._a_limit = a_limit

        # 2. 合法換載：階梯負載（夾取 → 搬運 → 放下），持續時間可設定
        min_len = max(int(round(spike_range_s[0] * FS_OUT)), 1)
        max_len = max(int(round(spike_range_s[1] * FS_OUT)), min_len + 1)
        load_100 = np.zeros(N, dtype=np.float64)
        intervals: list[tuple[int, int, float]] = []
        n_spikes = int(rng.integers(2, 6))
        min_gap = int(0.3 * FS_OUT)

        for _ in range(n_spikes):
            ln = int(rng.integers(min_len, max_len + 1))
            ln = min(ln, N - 1)
            amp = float(rng.uniform(0.40, 0.70))
            chosen_s = None
            for _ in range(30):
                s_cand = int(rng.integers(0, N - ln))
                e_cand = s_cand + ln
                if all(e_cand + min_gap <= s0 or s_cand >= e0 + min_gap for s0, e0, _ in intervals):
                    chosen_s = s_cand
                    break
            if chosen_s is None:
                chosen_s = int(rng.integers(0, N - ln))
            e_idx = chosen_s + ln
            load_100[chosen_s:e_idx] += amp
            intervals.append((chosen_s, e_idx, amp))

        intervals.sort(key=lambda item: item[0])
        self.spike_intervals = intervals
        self._load_100 = load_100
        self._tau_load_sim = np.repeat(load_100, SUBSTEPS)

        # 3. 故障剖面與 onset / deadline（定義沿用 sim.py）
        self._dB_grad_sim = np.zeros(n_sim, dtype=np.float64)
        self._tau_jam_sim = np.zeros(n_sim, dtype=np.float64)
        self._dB_jam_sim = np.zeros(n_sim, dtype=np.float64)

        if kind == "normal":
            self.onset = None
            self.deadline = None
        elif kind == "gradual":
            onset = int(rng.uniform(5.0, 15.0) * FS_OUT)
            ramp_steps = int(round(self.params.gradual_ramp_s * FS_OUT))
            self.onset = onset
            self.deadline = onset + int(0.75 * ramp_steps)
            onset_sim = onset * SUBSTEPS
            ramp_sim = ramp_steps * SUBSTEPS
            sev = np.clip((np.arange(n_sim) - onset_sim) / max(ramp_sim, 1), 0.0, 1.0)
            self._dB_grad_sim = self.params.gradual_dB_max * sev
        elif kind == "severe":
            # 卡死屬於運動阻力，取樣 5–15 s 內確實在運轉的時段，避免恰好落在 dwell 靜止期
            v_100 = v_plan[::SUBSTEPS]
            lo_idx = int(5.0 * FS_OUT)
            hi_idx = int(15.0 * FS_OUT)
            candidates = [
                idx for idx in range(lo_idx, hi_idx)
                if bool(np.all(v_100[idx:min(idx + 15, N)] > 20.0))
            ]
            if candidates:
                onset = int(rng.choice(candidates))
            else:
                onset = int(rng.uniform(5.0, 15.0) * FS_OUT)
            self.onset = onset
            self.deadline = onset + int(round(0.1 * FS_OUT))
            onset_sim = onset * SUBSTEPS
            self._tau_jam_sim[onset_sim:] = self.params.severe_tau_jam
            self._dB_jam_sim[onset_sim:] = self.params.severe_dB_jam
        else:
            raise ValueError(f"不支援的情境類型 kind={kind!r}，應為 normal / gradual / severe")

        # 4. 預先產生 100 Hz 量測雜訊，確保同種子在任何策略比較下雜訊一致
        self._noise_i = rng.normal(0.0, self.params.noise_i, N)
        self._noise_vel = rng.normal(0.0, self.params.noise_vel, N)
        self._noise_pos = rng.normal(0.0, self.params.noise_pos, N)

    def reset(
        self,
        seed: int = 0,
        kind: str = "normal",
        spike_range_s: tuple[float, float] = (0.3, 1.0),
    ) -> dict:
        """重設受控體狀態與本回合情境，回傳初始觀測字典。"""
        rng = np.random.default_rng(seed)
        self.kind = kind
        self._build_scenario(rng, kind, spike_range_s)

        # 受控體與控制器狀態
        self.pos = 0.0
        self.vel = 0.0
        self.cur = 0.0
        self.pos_cmd = 0.0
        self.vel_cmd = 0.0
        self.acc_cmd = 0.0
        self.i_int = 0.0
        self.v_int = 0.0
        self.step_idx = 0
        self._reset_flag = True

        # 紀錄緩衝區（100 Hz 輸出）
        self._hist_time = np.arange(N, dtype=np.float64) * DT_OUT
        self._hist_pos_cmd = np.zeros(N, dtype=np.float64)
        self._hist_vel_cmd = np.zeros(N, dtype=np.float64)
        self._hist_acc_cmd = np.zeros(N, dtype=np.float64)
        self._hist_pos = np.zeros(N, dtype=np.float64)
        self._hist_vel = np.zeros(N, dtype=np.float64)
        self._hist_cur = np.zeros(N, dtype=np.float64)
        self._hist_cur_clean = np.zeros(N, dtype=np.float64)
        self._hist_expected = np.zeros(N, dtype=np.float64)
        self._hist_err = np.zeros(N, dtype=np.float64)
        self._hist_err_clean = np.zeros(N, dtype=np.float64)
        self._hist_actions: list[str] = []

        # 2 kHz 電流軌跡（供 V3 精密量測停機電流衰減毫秒數）
        self._cur_sim_trace = np.zeros(N * SUBSTEPS, dtype=np.float64)
        self._action_sim_trace: list[str] = []

        return {
            "t_idx": 0,
            "time": 0.0,
            "pos_cmd": 0.0,
            "vel_cmd": 0.0,
            "acc_cmd": 0.0,
            "pos": 0.0,
            "vel": 0.0,
            "current": 0.0,
            "expected": 0.0,
            "residual": 0.0,
            "err": 0.0,
            "done": False,
        }

    def _rk4_step(
        self,
        vq: float,
        tau_ext: float,
        dB_total: float,
        tau_c_total: float,
        omega_scale: float,
        update_current: bool,
    ) -> tuple[float, float, float]:
        """單步 0.5 ms RK4 物理積分。"""
        p = self.params
        th0, w0, iq0 = self.pos, self.vel, self.cur

        def deriv(w: float, iq: float) -> tuple[float, float, float]:
            tau_fric = dB_total * w + tau_c_total * math.tanh(w / omega_scale)
            dw = (p.Kt * iq - tau_fric - tau_ext) / p.J
            diq = (vq - p.R * iq - p.Ke * w) / p.L if update_current else 0.0
            return w, dw, diq

        k1_th, k1_w, k1_i = deriv(w0, iq0)
        k2_th, k2_w, k2_i = deriv(w0 + 0.5 * DT_SIM * k1_w, iq0 + 0.5 * DT_SIM * k1_i)
        k3_th, k3_w, k3_i = deriv(w0 + 0.5 * DT_SIM * k2_w, iq0 + 0.5 * DT_SIM * k2_i)
        k4_th, k4_w, k4_i = deriv(w0 + DT_SIM * k3_w, iq0 + DT_SIM * k3_i)

        c = DT_SIM / 6.0
        th1 = th0 + c * (k1_th + 2.0 * k2_th + 2.0 * k3_th + k4_th)
        w1 = w0 + c * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
        iq1 = iq0 + c * (k1_i + 2.0 * k2_i + 2.0 * k3_i + k4_i) if update_current else iq0
        return th1, w1, iq1

    def _substep(self, sim_idx: int, action: str) -> None:
        """推進單一 2 kHz 子步（命令更新 + 控制器 + 受控體積分）。"""
        p = self.params
        v_nom = float(self._v_plan[sim_idx])
        a_nom = float(self._a_limit[sim_idx])
        tau_ext = float(self._tau_load_sim[sim_idx])
        dB_grad = float(self._dB_grad_sim[sim_idx])
        tau_jam = float(self._tau_jam_sim[sim_idx])
        dB_jam = float(self._dB_jam_sim[sim_idx])

        # 1. 運動命令更新（回饋保護動作）
        if action == NORMAL:
            v_goal = v_nom
            max_dv = a_nom * DT_SIM * 1.0001
            dv = min(max(v_goal - self.vel_cmd, -max_dv), max_dv)
            vel_next = self.vel_cmd + dv
            self.acc_cmd = (vel_next - self.vel_cmd) / DT_SIM
            self.vel_cmd = vel_next
            self.pos_cmd += self.vel_cmd * DT_SIM
        elif action == DERATE:
            r = p.derate_ratio
            v_goal = r * v_nom
            max_dv = r * a_nom * DT_SIM * 1.0001
            dv = min(max(v_goal - self.vel_cmd, -max_dv), max_dv)
            vel_next = self.vel_cmd + dv
            self.acc_cmd = (vel_next - self.vel_cmd) / DT_SIM
            self.vel_cmd = vel_next
            self.pos_cmd += self.vel_cmd * DT_SIM
        elif action == STOP:
            # 停止：速度與加速度命令歸零、積分器清除，位置命令凍結（確保 d(pos_cmd)/dt = 0）
            self.vel_cmd = 0.0
            self.acc_cmd = 0.0
            self.i_int = 0.0
            self.v_int = 0.0
        else:
            raise ValueError(f"不支援的保護動作 action={action!r}，應為 {ACTIONS}")

        # 2. 串級控制器與受控體物理積分
        if action == STOP:
            # 切斷驅動器 PWM（經 R/L 被動洩放至 0，反向飛輪二極體阻止反電動勢逆流）
            decay = math.exp(-p.R / p.L * DT_SIM)
            cur_next = self.cur * decay
            if abs(cur_next) < 1e-9:
                cur_next = 0.0

            # 機械端：切斷電流轉矩後啟動安全煞車減速並於靜止時鎖定
            if abs(self.vel) < 0.5:
                self.vel = 0.0
                self.cur = cur_next
            else:
                dB_tot = p.B0 + dB_grad + dB_jam + p.B_brake
                tau_c_tot = p.tau_c0 + tau_jam + p.tau_brake
                omega_sc = p.severe_omega_jam if tau_jam > 0.0 else p.omega_coul
                self.cur = 0.5 * (self.cur + cur_next)
                th1, w1, _ = self._rk4_step(
                    vq=0.0,
                    tau_ext=tau_ext,
                    dB_total=dB_tot,
                    tau_c_total=tau_c_tot,
                    omega_scale=omega_sc,
                    update_current=False,
                )
                if w1 * self.vel <= 0.0 or abs(w1) < 0.5:
                    w1 = 0.0
                self.pos = th1
                self.vel = w1
                self.cur = cur_next
        else:
            # 位置迴路（P + 速度前饋）
            pos_err = self.pos_cmd - self.pos
            vel_ref = p.K_pp * pos_err + p.K_ff * self.vel_cmd

            # 轉速迴路（PI + anti-windup）
            vel_err = vel_ref - self.vel
            i_unsat = p.K_pv * vel_err + self.i_int
            i_ref = min(max(i_unsat, -p.I_max), p.I_max)
            if (
                (i_unsat == i_ref)
                or (i_unsat > p.I_max and vel_err < 0.0)
                or (i_unsat < -p.I_max and vel_err > 0.0)
            ):
                self.i_int += p.K_iv * vel_err * DT_SIM

            # 電流內迴路（PI + 反電動勢前饋 + anti-windup）
            cur_err = i_ref - self.cur
            vq_unsat = p.K_pi * cur_err + self.v_int + p.Ke * self.vel
            vq = min(max(vq_unsat, -p.V_max), p.V_max)
            if (
                (vq_unsat == vq)
                or (vq_unsat > p.V_max and cur_err < 0.0)
                or (vq_unsat < -p.V_max and cur_err > 0.0)
            ):
                self.v_int += p.K_ii * cur_err * DT_SIM

            dB_tot = p.B0 + dB_grad + dB_jam
            tau_c_tot = p.tau_c0 + tau_jam
            omega_sc = p.severe_omega_jam if tau_jam > 0.0 else p.omega_coul
            th1, w1, iq1 = self._rk4_step(
                vq=vq,
                tau_ext=tau_ext,
                dB_total=dB_tot,
                tau_c_total=tau_c_tot,
                omega_scale=omega_sc,
                update_current=True,
            )
            self.pos = th1
            self.vel = w1
            self.cur = iq1

        self._cur_sim_trace[sim_idx] = self.cur
        self._action_sim_trace.append(action)

    def _expected_current(self, vel_cmd: float, acc_cmd: float) -> float:
        """依名目運動命令與名目受控體參數計算預期電流（不含未知負載與故障）。"""
        p = self.params
        tau_nom = (
            p.J * acc_cmd
            + p.B0 * vel_cmd
            + p.tau_c0 * math.tanh(vel_cmd / p.omega_coul)
        )
        return tau_nom / p.Kt

    def step(self, action: str = NORMAL) -> dict:
        """推進一個 100 Hz 控制步（內部執行 20 個 2 kHz 子步），回傳即時觀測。"""
        if not self._reset_flag:
            raise RuntimeError("請先呼叫 reset() 再呼叫 step()")
        if self.step_idx >= N:
            raise RuntimeError(f"本回合已結束（step_idx={self.step_idx} >= N={N}）")

        k = self.step_idx
        sim_start = k * SUBSTEPS
        for j in range(SUBSTEPS):
            self._substep(sim_start + j, action)

        # 讀取 100 Hz 感測值（加上預先抽樣之量測雜訊）
        pos_meas = self.pos + float(self._noise_pos[k])
        vel_meas = self.vel + float(self._noise_vel[k])
        cur_meas = self.cur + float(self._noise_i[k])
        expected = self._expected_current(self.vel_cmd, self.acc_cmd)
        err_meas = self.pos_cmd - pos_meas
        err_clean = self.pos_cmd - self.pos
        residual = cur_meas - expected

        # 寫入歷史緩衝區
        self._hist_pos_cmd[k] = self.pos_cmd
        self._hist_vel_cmd[k] = self.vel_cmd
        self._hist_acc_cmd[k] = self.acc_cmd
        self._hist_pos[k] = pos_meas
        self._hist_vel[k] = vel_meas
        self._hist_cur[k] = cur_meas
        self._hist_cur_clean[k] = self.cur
        self._hist_expected[k] = expected
        self._hist_err[k] = err_meas
        self._hist_err_clean[k] = err_clean
        self._hist_actions.append(action)

        self.step_idx += 1
        done = self.step_idx >= N

        return {
            "t_idx": k,
            "time": float(self._hist_time[k]),
            "pos_cmd": self.pos_cmd,
            "vel_cmd": self.vel_cmd,
            "acc_cmd": self.acc_cmd,
            "pos": pos_meas,
            "vel": vel_meas,
            "current": cur_meas,
            "expected": expected,
            "residual": residual,
            "err": err_meas,
            "done": done,
        }

    def history(self) -> dict:
        """回傳完整回合時序字典（欄位對齊並擴充 src/sim.py 格式）。"""
        n_done = self.step_idx
        cur = self._hist_cur[:n_done].copy()
        exp = self._hist_expected[:n_done].copy()
        return {
            "time": self._hist_time[:n_done].copy(),
            "pos_cmd": self._hist_pos_cmd[:n_done].copy(),
            "vel_cmd": self._hist_vel_cmd[:n_done].copy(),
            "acc_cmd": self._hist_acc_cmd[:n_done].copy(),
            "pos": self._hist_pos[:n_done].copy(),
            "vel": self._hist_vel[:n_done].copy(),
            "current": cur,
            "current_clean": self._hist_cur_clean[:n_done].copy(),
            "expected": exp,
            "residual": cur - exp,
            "err": self._hist_err[:n_done].copy(),
            "err_clean": self._hist_err_clean[:n_done].copy(),
            "load_torque": self._load_100[:n_done].copy(),
            "actions": list(self._hist_actions),
            "onset": self.onset,
            "deadline": self.deadline,
            "kind": self.kind,
            "spike_intervals": list(self.spike_intervals),
            "cur_sim_trace": self._cur_sim_trace[: n_done * SUBSTEPS].copy(),
        }


PolicyFn = Callable[[int, dict, ClosedLoopEnv], str]


def run_episode(
    seed: int = 0,
    kind: str = "normal",
    policy: PolicyFn | None = None,
    spike_range_s: tuple[float, float] = (0.3, 1.0),
    params: PlantParams | None = None,
) -> dict:
    """執行完整一次 20 秒閉迴路模擬，回傳完整訊號字典。"""
    env = ClosedLoopEnv(params=params)
    obs = env.reset(seed=seed, kind=kind, spike_range_s=spike_range_s)
    for k in range(N):
        action = NORMAL if policy is None else policy(k, obs, env)
        obs = env.step(action)
    return env.history()


def make_set(
    seed_start: int,
    n_normal: int,
    spike_range_s: tuple[float, float] = (0.3, 1.0),
    params: PlantParams | None = None,
) -> list[dict]:
    """依序產生正常、gradual (0.7x) 與 severe (0.3x) 基準測試資料集（預設全採 NORMAL）。"""
    n_grad = int(n_normal * 0.7)
    n_sev = int(n_normal * 0.3)
    runs: list[dict] = []
    idx = 0
    for kind, count in [("normal", n_normal), ("gradual", n_grad), ("severe", n_sev)]:
        for _ in range(count):
            runs.append(
                run_episode(
                    seed=seed_start + idx,
                    kind=kind,
                    spike_range_s=spike_range_s,
                    params=params,
                )
            )
            idx += 1
    return runs
