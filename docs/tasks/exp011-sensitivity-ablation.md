# 任務書：exp011 變負載與雜訊敏感度、模組消融及嚴重漏報診斷

- **對應研究計畫項目**：變負載與雜訊敏感度檢驗、模組消融分析（以及 exp010 遺留之 `0.3–1.0 s` 嚴重故障漏報機制診斷）
- **對應主程式**：`src/exp011.py`
- **對應實驗紀錄**：`experiments/exp011/README.md`
- **輸出目錄（執行時建立）**：`results/exp011/`（`--quick` 為 `results/exp011/quick/`；`--diagnose` 為 `results/exp011/diagnose/`）

---

## 1. 任務目的與範圍

在維持 `src/closed_loop.py` 與 `src/exp010.py` 完全不動的前提下，擴充評估架構以回答以下五個問題：
1. **(a) 變負載與感測雜訊敏感度**：固定合法換載時間區間為 `0.5–2.0 s`，掃描換載幅度倍率 `{0.75, 1.0, 1.25}` 與三通道感測雜訊倍率 `{1x, 2x}` 共 `6` 組條件，檢驗 `static_tuned`、`blackbox`、`blackbox_hyst`、`two_stage`、`three_stage` 的表現變化，並單獨統計正常／故障前因 `I_hard = 8.5 A` 觸發的誤停機件數。
2. **(b) 模組消融**：在基準幅度 `1.0x`、雜訊 `1x` 下，於 `{0.3-1.0s, 0.5-2.0s, 1.0-3.0s}` 三組換載時長拆解 `three_stage` 各模組（遲滯確認／冷卻、三個特徵、降載預警層）對壓低誤停機與總代價的獨立貢獻。
3. **(c) 權衡曲線**：對 `(a)` 的每個條件與策略，輸出調參集所有格點的誤事件率與漏報率曲線並標記選定點與測試集單次評估點；`three_stage` 須同時呈現「僅誤停機」與「誤停機加誤預警」兩條曲線。
4. **(d) 擴大調參網格與邊界檢核**：針對 exp010 參數大量落於邊界的問題，將 `three_stage` / `blackbox_hyst` 百分位往 `90` 以下延伸、`two_stage` 往 `99.5` 以上延伸、`confirm` 往 `10` 以下延伸，輸出每個選定參數是否仍在網格邊緣，並說明高百分位在有限基線樣本下的可靠度限制。
5. **(e) `0.3–1.0 s` 嚴重故障漏報診斷**：使用 `verify` 區段 `100` 個 `severe` 回合與 exp010 `results.csv` 典型參數，搭配「`onset` 前全 `NORMAL` 不停機」對照實驗，驗證「`onset` 前誤停機導致機器停住或剛重啟，使卡死時電流在 `0.1 s` 內升不到 `8.5 A`」之假說是否成立。

---

## 2. 共同規則與重用規範

- **沿用 exp010 規則與函式**：直接 `import exp010` 重用滑動視窗特徵（`W=20`、`OFF=19`）、`STOP_MULT=2.0`、`RELEASE=30`、`new_1s`（`PAUSE_STEPS=100`）、`I_hard=8.5 A`、做法 A 降載產出損失計價（僅計不必要降載，`COST_DERATE_PER_S=2.0/s`，另報 `{0.5x, 1.0x, 2.0x}`）、故障時已在 `DERATE` 重確認計分規則與歸因一致率規則，不重寫計分函式。
- **不改動既有檔案**：`src/closed_loop.py`、`src/sim.py` 與 `exp001–exp010` 之程式、README 與 results 一律不修改。

---

## 3. 子類別與多進程工作要求

1. **換載幅度縮放子類別（`ScaledClosedLoopEnv`）**：
   - 繼承 `closed_loop.ClosedLoopEnv`。
   - 覆寫 `_build_scenario(rng, kind, spike_range_s)`：先呼叫 `super()._build_scenario(...)`，再對 `self._load_100`、`self._tau_load_sim` 與 `self.spike_intervals` 內的 `amp` 等比例乘上 `load_scale`。
   - **不可改變亂數抽取順序**；當 `load_scale=1.0` 與 `noise_scale=1.0` 時，輸出軌跡必須與原 `ClosedLoopEnv` 逐點完全一致。
2. **主行程與 Worker 替換一致性**：
   - 因 `exp010` 內部直接存取 `cl.ClosedLoopEnv` 與 `cl.run_episode`，主行程與每一個 `multiprocessing` spawn worker 的 `initializer` 皆須明確設定 `cl.ClosedLoopEnv = ScaledClosedLoopEnv` 與 `ScaledClosedLoopEnv.load_scale = load_scale`。
   - 於 `--check-equiv` 中實測驗證：(1) `1.0x` 與原類別逐點等價；(2) spawn worker 內的 `load_scale != 1.0`（如 `0.75`、`1.25`）確已生效；(3) 消融變體（含 `RELEASE=1` 與特徵門檻設為 `inf`）在加速版、逐步參考版與多進程間完全等價，且歸因與比值計算不出現 `NaN` 或例外錯誤。

---

## 4. 種子切分與資料隔離規範（程式內 `assert` 強制檢查）

嚴格禁止重複使用 exp010 已看過結果之種子區段（尤其 `30000–35999` 與已用區段 `10000–10729`、`20000–22919`）：
- **正式模式**（外層重複 `OUTER_SEEDS = [0, 1, 2]`，共 3 次；各條件之間共用同一組種子進行配對比較）：
  - **基線集**（區段 `10750–10899`）：每次 30 個正常回合（`10750 + outer_seed * 50` 起算 30 個）。
  - **調參集**（區段 `23000–23599`）：每次 60 正常 + 42 `gradual` + 18 `severe` = 120 回合（`23000 + outer_seed * 200` 起算 120 個）。
  - **測試集**（區段 `36000–37499`）：每次 150 正常 + 105 `gradual` + 45 `severe` = 300 回合（`36000 + outer_seed * 500` 起算 300 個）。
- **`--quick`、`--check-equiv`、`--diagnose`**：僅可使用 `verify` 區段 `1000–1099`。
  - `--quick`：基線 `1000–1009`（10）、調參 `1010–1049`（20+14+6）、測試 `1050–1089`（20+14+6），輸出至 `results/exp011/quick/` 並標明非正式結果。
  - `--diagnose`：基線 `1000–1029`（30 個正常回合計算門檻基準）、診斷 `1000–1099`（100 個 `severe` 回合、`0.3-1.0s`）。
- **測試集單次評估原則**：曲線使用的所有網格點僅在調參集計算；測試集只在每個 `(條件/變體, 種子)` 參數選定後評估一次。

---

## 5. 調參網格、評估次數控制與斷點續跑

- **擴大網格設計**：
  - `static_tuned`：`GRID_STATIC = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]`（10 點）
  - `blackbox`：`GRID_BB_PCT = [85, 90, 95, 99, 99.9]`（5 點，往 90 以下延伸）
  - `blackbox_hyst`：`GRID_BB_HYST_PCT = [80, 85, 90, 95]`（4 點）× `GRID_BB_HYST_CONFIRM = [5, 10, 40, 80]`（4 點）= 16 點
  - `two_stage`（含消融 `no_derate`）：`GRID_TWO_PCT = [95, 99, 99.5, 99.9]`（4 點，往 99.5 以上延伸）× `GRID_CONFIRM = [5, 10, 40, 80]`（4 點，往 10 以下延伸）= 16 點
  - `three_stage`（含消融特徵變體）：`GRID_THREE_PCT = [80, 85, 90, 97]`（4 點，往 90 以下延伸）× `GRID_CONFIRM = [5, 10, 40, 80]`（4 點，往 10 以下延伸）= 16 點
  - `no_hysteresis`：`GRID_THREE_PCT`（4 點），固定 `confirm=1` 與 `RELEASE=1`
- **總評估次數計算**（嚴格控制 `<= 2000` 次以確保 `workers=10` 低於 3 小時）：
  - `(a)` 敏感度（6 條件 × 3 種子 = 18 組）：`18 × (10 + 5 + 16 + 16 + 16) = 1,134` 次調參評估。
  - `(b)` 消融（`0.5-2.0s` 之 `three_stage` 與 `two_stage` 直接沿用 `(a)` 的 `1.0x, 1x` 結果不重複計算）：`no_hysteresis` `9 × 4 = 36` + `three_stage` 其餘 2 時長 `6 × 16 = 96` + `two_stage` 其餘 2 時長 `6 × 16 = 96` + 其餘 4 特徵變體（`only_rms_resid`、`only_var_resid`、`only_err_rate`、`no_var_resid`）`3 × 3 × 4 × 16 = 576` = `804` 次調參評估。
  - **總計**：`1,134 + 804 = 1,938` 次調參評估（`< 2,000`），加上 `138` 次測試集選定點評估。
- **斷點續跑（`--resume`）**：
  - 每完成一個最小執行單位（每個條件／外層種子組合）即將結果寫入 `results/exp011/partial/`，並附上完整設定之 `config_hash`。
  - 啟用 `--resume` 時須比對 `config_hash`，僅在完全相同時才沿用既有中間結果；設定變更時不可沿用。

---

## 6. 交付項目與驗收標準

1. 新增檔案僅限：`docs/tasks/exp011-sensitivity-ablation.md`、`src/exp011.py`、`experiments/exp011/README.md`（並得於 `docs/questions.md` 末增補一條）。
2. `experiments/exp011/README.md` 之「預期」與「失敗判定」於執行前明確訂定，且程式 `evaluate_failure_criteria` 與文字逐條一致（不因看過 exp010 結果而放寬任何門檻）。
3. 支援 CLI 參數：`--workers`、`--check-equiv`、`--quick`、`--diagnose`、`--resume`、`--out`，且 Windows `multiprocessing` 具備 `if __name__ == "__main__":` 保護。
