# 任務書：exp012 Paderborn 增加健康軸承後的嚴格跨軸承檢驗

- **對應研究問題**：驗證 `exp008` 未達門檻（LOBO 最佳 Balanced Accuracy `0.609`、Healthy Recall `0.382`）是否主要受限於健康軸承僅有 `2` 顆（`K001`、`K002`）；在**完全沿用 `exp008` 同一套特徵、模型、超參數、正規化與切分規則**的前提下，增加健康軸承（並以巢狀比較分離「健康軸承變多」與「損壞軸承變多」的效應）後，嚴格跨軸承（LOBO）與 LOBO×LOCO 表現是否改善並通過事先門檻。
- **對應主程式**：`src/exp012.py`
- **對應實驗紀錄**：`experiments/exp012/README.md`
- **輸出目錄（執行時建立）**：`results/exp012/`（`--quick` 為 `results/exp012/quick/`）

---

## 1. 任務目的、定位與方法凍結原則

`exp008` 在 `6` 顆 Paderborn 軸承（`K001, K002` + `KA04, KA15, KI04, KI16`）上觸發失敗判定第 1 條（最佳 LOBO `F1` + `RandomForest` `raw`：視窗 Balanced Accuracy `0.609 < 0.70`、Healthy Recall `0.382 < 0.75`；Bearing-ID 線性探針 `F1` 達 `0.874`）。`experiments/exp008/README.md` 明確指出最嚴重的結構限制是健康軸承僅 `2` 顆——LOBO 留出 `1` 顆健康軸承時，訓練集只剩 `1` 顆健康軸承，無法涵蓋健康設備間的製造、組裝與阻抗個體變異。

**本實驗的目的是檢驗 `exp008` 的這個限制，而不是更換方法。** 因此強制遵守以下方法凍結原則：
1. **優先匯入並重用 `src/exp008.py` 函式**：直接呼叫 `exp008` 的 `load_dual_signals`、`select_records`、`compute_exp008_file_features`、`benchmark_single_window_latency`、`apply_baseline_norm`、`compute_binary_metrics`、`run_protocol`、`run_bearing_id_probe`、`mcnemar_pvalue`、`wilcoxon_cell_pvalue`，以及 `ALL_FEATS`、`FEAT_GROUPS`、`FS_CURRENT`、`WINDOW_SEC`、`HOP_SEC`。
2. **凍結項目（不可為提高分數而改動）**：
   - 特徵組定義：`B0`（3 維）、`F1`（11 維）、`F2`（6 維）、`F1+F2`（17 維）。
   - 模型與超參數：`Thresh_Q95`、`Thresh_BalAcc`、`LogReg_L2`（`C=1.0`, `class_weight="balanced"`, `max_iter=1000`, `StandardScaler` 僅 fit 訓練折）、`RandomForest`（`n_estimators=100`, `max_depth=4`, `min_samples_leaf=10`, `class_weight="balanced_subsample"`）。
   - 正規化對照：`raw` 與 `cond_norm`（僅用訓練折健康視窗計算統計量，嚴禁讀取測試折資訊）。
   - 切分協議：`LOBO` 與 `LOBO_LOCO`。
   - 失敗判定門檻：維持 Balanced Accuracy `< 0.70`、Healthy Recall `< 0.75`、相對 `B0` 增益 `< 0.05`（且檢定未達顯著）、單視窗延遲 `> 20 ms`，**絕不放寬**。
3. **與 `exp008` 的必要差異清單（僅限擴充評估與工程控制，不涉及模型調優）**：
   - 軸承清單擴充與 5 組巢狀子集比較（`(i)`、` (ii-a)`、`(ii-b)`、`(iii-a)`、`(iii-b)`）。
   - 增列以**軸承為獨立單元**之不確定性估計（軸承層級 SD、min–max 範圍與分層軸承拔靴 95% CI），以及每顆軸承的 Recall / Healthy Recall / Balanced Accuracy（與異類平均配對）明細（涵蓋全部 4 種模型，而非僅 `LogReg_L2`）。
   - `Bearing-ID` 探針依健康軸承數 $N_H \in \{2, 5, 6\}$ 動態並列對應隨機基準（`0.500`、`0.200`、`0.167`）及超越隨機幅度。
   - 新增 `--workers`、`--resume`（每軸承特徵快取存於 `data/raw/paderborn_cache/exp012/`，已在 `.gitignore` 下）、`--stages`、缺檔非零碼離開檢查，以及與 `results/exp008/` 之自動重現比對。

---

## 2. 文獻依據、真實損壞軸承決策與 `K006` 處理

### 2.1 文獻查閱狀態與本 repo 依據來源
- **Lessmeier et al. (2016)**（*Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification*, PHME 2016）：**未取得全文**（未閱讀完整 PDF 逐欄核對）。
- **本 repo 依據文件**：
  1. [`docs/survey/mcsa-paderborn.md`](../survey/mcsa-paderborn.md)（第 21–30 行、第 149 行）：記載 Lessmeier (2016) Table 10 / Table 11 真實損壞三分類基準採用 **15 顆軸承**（每類 5 顆）：
     - 健康基準（5 顆）：`K001, K002, K003, K004, K005`
     - 加速壽命真實外環損壞（5 顆）：`KA04, KA15, KA16, KA22, KA30`
     - 加速壽命真實內環損壞（5 顆）：`KI04, KI14, KI16, KI18, KI21`
  2. [`docs/data.md`](../data.md)（第 16–20 行）：記載 Paderborn 資料集共 32 顆 6203 軸承（含 6 顆健康基準 `K001–K006`、12 顆人工加工損壞、14 顆加速壽命自然疲勞損壞），並記錄 64 kHz 兩相電流、`speed` 與 4 秒量測格式。
  3. [`experiments/exp008/README.md`](../../experiments/exp008/README.md)（第 68 行）：已指出應依 Lessmeier (2016) Table 10 擴充至完整 5 顆健康軸承（`K001–K005`）與更多真實損壞軸承。
- **公開網頁查詢補充（僅供輔助確認 `K006` 與非 Table 10 真實損壞軸承屬性，Lessmeier 2016 仍屬未取得全文）**：
  - `K006` 屬於 Paderborn 6 顆健康軸承之一，正式量測採用與其餘軸承相同的 4 種標準工況（`N15_M07_F10`、`N09_M07_F10`、`N15_M01_F10`、`N15_M07_F04`，各 20 檔共 80 檔），但其前期磨合（run-in）紀錄不同（查詢結果記載 `K006` 磨合 16 小時 @ 2,900 rpm / 3,000 N；`K001–K005` 則分別約 >50、19、1、5、10 小時），且 **`K006` 未納入 Lessmeier (2016) Table 10**（Table 10 為維持每類 5 顆與 5-fold 3 訓 2 測平衡，僅採 `K001–K005`）。
  - 其餘 4 顆加速壽命真實損壞軸承中，`KI17` 為單一內環疲勞損壞但未列入 Table 10（Table 10 內環已滿 5 顆）；`KB23`、`KB24`、`KB27` 則為內外環**複合損壞（compound damage）**，多數單一外/內環基準研究將其排除或另行分組。

### 2.2 是否增加真實損壞軸承之決定與理由
**決定：在巢狀比較的第 `(iii)` 階段納入 Lessmeier (2016) Table 10 其餘 6 顆單一故障真實損壞軸承（外環 `KA16, KA22, KA30` + 內環 `KI14, KI18, KI21`），使真實損壞組達 10 顆；至於 `KI17` 與複合損壞 `KB23, KB24, KB27` 列為「建議（選用擴充）」，不列入核心預設必跑組合。** 理由如下：
1. **類別平衡（Class Balance）**：若只加健康軸承 `K003–K006`，會變成 `6` 健康 vs `4` 損壞（健康反多於損壞）。補齊 Table 10 的 10 顆真實損壞軸承（5 外環 + 5 內環）後，對齊 `K001–K005` 為 `5` 健康 : `5` 外環 : `5` 內環（二元為 `5:10`，加 `K006` 為 `6:10`），同時有 10 顆不同損壞程度的真實軸承，避免評估結果被少數軸承（如 `exp008` 中 `KI16` 與 `KI04` 的極端差異）主導。
2. **對齊 Lessmeier (2016) Table 10 標準真實損壞組**：完整涵蓋論文 Table 10 全 15 顆軸承，並將複合故障 `KB23, KB24, KB27` 留作選用，避免混入複合故障造成「單損壞特徵表現變化」與「健康數增加效應」混淆。

### 2.3 含 / 不含 `K006` 的雙軌設計
因 `K006` 不屬於 Lessmeier (2016) Table 10 且磨合條件異於 `K001–K005`，本實驗在 `(ii)`（只加健康）與 `(iii)`（再加損壞）兩階段**皆同時計算並報告「不含 `K006`（`K001–K005`）」與「含 `K006`（`K001–K006`）」兩組結果**，並在個別軸承表中獨立標示 `K006` 的 Recall，檢驗納入 `K006` 是否造成分布偏移或影響結論。

---

## 3. 巢狀比較設計與 `exp008` 自動重現檢核

為嚴格分離「健康軸承變多」與「損壞軸承變多」的影響，依序執行以下 5 組巢狀設定（並支援 `--include-extra-damaged` 選用擴充）：

| 階段代號 | 說明 | 健康軸承（顆數） | 損壞軸承（顆數） | 總軸承 / 預期 `.mat` 檔數 |
|---|---|---|---|---|
| `(i)` `stage1_repro_exp008` | 原 `exp008` 基準重現 | `K001, K002` (2) | `KA04, KA15, KI04, KI16` (4) | 6 顆 / 480 檔 |
| `(ii-a)` `stage2a_healthy_no_k006` | 只加健康（不含 `K006`） | `K001–K005` (5) | `KA04, KA15, KI04, KI16` (4) | 9 顆 / 720 檔 |
| `(ii-b)` `stage2b_healthy_with_k006` | 只加健康（含 `K006`） | `K001–K006` (6) | `KA04, KA15, KI04, KI16` (4) | 10 顆 / 800 檔 |
| `(iii-a)` `stage3a_table10_no_k006` | 完整 Table 10（不含 `K006`） | `K001–K005` (5) | `KA04, KA15, KA16, KA22, KA30, KI04, KI14, KI16, KI18, KI21` (10) | 15 顆 / 1,200 檔 |
| `(iii-b)` `stage3b_table10_with_k006` | Table 10 損壞 + 全健康（含 `K006`） | `K001–K006` (6) | `KA04, KA15, KA16, KA22, KA30, KI04, KI14, KI16, KI18, KI21` (10) | 16 顆 / 1,280 檔 |

- **自動比對 `results/exp008/`**：`src/exp012.py` 在執行 `(i)` 後，自動讀取 `results/exp008/results.csv`、`per_bearing.csv`、`bearing_id_probe.csv`，逐列計算所有數值欄位的最大絕對誤差並印出比對表與輸出 `exp008_repro_diff.csv`；正式模式（`quick=False`）要求最大誤差 `<= 1e-9`。
- **`--quick` 巢狀一致性**：`--quick` 模式下，基礎 6 顆軸承使用與 `exp008.py --quick` 相同的 RNG 抽出完全相同的 48 個檔案；新增軸承則各自以固定 SHA-256 衍生種子每工況抽樣最多 2 檔，確保五階段嚴格滿足 `(i) ⊂ (ii-a) ⊂ (ii-b)` 且 `(ii-a) ⊂ (iii-a) ⊂ (iii-b)`。

---

## 4. 指標設計、軸承層級不確定性與 Bearing-ID 探針

1. **為何不能把視窗當作獨立樣本**：同一顆軸承在 4 秒檔內相鄰 0.2 s 視窗高度自相關，且同一顆軸承的 80 個檔案共享完全相同的機械結構傳輸路徑（16 顆軸承僅對應 $N_H \in \{2,5,6\}$、$N_F \in \{4,10\}$ 個獨立實體樣本）。視窗層級的檢定（McNemar window-level）會嚴重低估變異並過度誇大顯著性，僅能作為與 `exp008` 對照之參考，**統計推論與不確定性必須以「實體軸承」為單位**。
2. **每顆軸承明細**：
   - 在 `LOBO` 下對全部 4 種模型輸出每顆軸承的 `win_recall` 與 `file_recall`（對健康軸承即為 **Healthy Recall**；對損壞軸承即為 **Faulty Recall**）。
   - 因單顆軸承僅包含單一真實類別，另計算「該軸承召回率與對側類別 OOF 平均召回率之配對 Balanced Accuracy」`bal_acc_vs_opp = 0.5 * (r_b + mean_opp)`，使每顆軸承皆有對齊的 Healthy Recall / Recall 與 Balanced Accuracy 指標。
3. **軸承層級彙總與不確定性**：
   - 計算軸承巨集平均：`bearing_healthy_rec_mean`、`bearing_faulty_rec_mean`、`bearing_bal_acc = 0.5 * (bearing_healthy_rec_mean + bearing_faulty_rec_mean)`。
   - 不確定性指標：各類軸承 Recall 的 **樣本標準差（SD）**、**最小值–最大值範圍（min–max）**、解析標準誤 `SE = 0.5 * sqrt(s_H^2 / N_H + s_F^2 / N_F)`，以及 **分層軸承拔靴法（Stratified Bearing-level Bootstrap, B=2,000, 固定種子）95% 信賴區間**（同時於健康軸承僅 2 顆的 `(i)` 階段註明拔靴離散化限制）。
4. **Bearing-ID 探針與隨機基準**：
   - 嚴格沿用 `exp008.run_bearing_id_probe`（僅健康軸承、跨工況 LOCO），依該階段健康軸承數 $N_H$ 同時報告：
     - 隨機基準 `chance_level = 1 / N_H`：`(i)` 為 `0.500`（2 類）、`(ii-a)/(iii-a)` 為 `0.200`（5 類）、`(ii-b)/(iii-b)` 為 `0.167`（6 類）。
     - 實測 `win_id_bal_acc`、`file_id_bal_acc`，以及超越隨機幅度 `excess = id_bal_acc - chance_level` 與正規化個體洩漏率 `(id_bal_acc - chance_level) / (1 - chance_level)`，使不同類別數之間可直接對比。

---

## 5. 執行前預期與失敗判定（與程式 `evaluate_failure_criteria_exp012` 逐條一致）

> **受 `exp008` 已知結果影響之預期註記**：下列預期參考了已觀察到之 `exp008` 結果（LOBO 最佳 `F1+RF` `BalAcc=0.609`、`Healthy Recall=0.382`、`B0+RF` `BalAcc=0.344`、Bearing-ID 探針 `F1` `0.874`），所有受影響之預期均已明確標註；**所有失敗判定門檻均沿用 `exp008` 原值，絕不放寬**。

### 5.1 執行前預期
1. **預期 1（只加健康軸承 `(i) -> (ii)` 改善健康召回，但可能仍不足以單獨跨過雙門檻）**（*受 `exp008` 結果影響*）：
   - `exp008` 在健康軸承留出後，訓練集僅剩 1 顆健康軸承，導致 `F1` 與 `B0` 在健康軸承上嚴重誤報（Healthy Recall 僅 `0.000–0.382`）。擴充至 5–6 顆健康軸承後，訓練折有 4–5 顆健康軸承可學習健康變異，預期 **`Healthy Recall` 與 `Balanced Accuracy` 相對 `(i)` 會有明顯提升（特別是 `F1` 與 `F1+F2` 的線性與樹模型不再出現 `0.000` 全誤判）**；然而考慮到 `exp008` Bearing-ID 探針高達 `0.874` 顯示去載波 WPD 仍含高度軸承個體指紋，且真實軸承個體變異大（`docs/survey/mcsa-paderborn.md` 做法 4 記載標準差 ±0.16–0.22），在無目標機台啟動校準下 `(ii)` 仍有可能無法同時穩定跨過 `BalAcc >= 0.70` 且 `Healthy Recall >= 0.75`。
2. **預期 2（再加真實損壞軸承 `(ii) -> (iii)` 降低跨損壞變異，使 `LOBO` 表現更趨近真實水準）**（*受 `exp008` 結果影響*）：
   - `exp008` 中 `KI16`（`0.988`）與 `KI04`（`0.048`）召回率差異極端。加入 `KA16, KA22, KA30, KI14, KI18, KI21` 後，損壞樣本由 4 顆增至 10 顆，預期模型較不易過擬合少數極端損壞樣本；整體 `BalAcc` 預期較 `(i)` 上升、軸承層級拔靴 95% CI 寬度較 `(i)` 收窄，但由於新增損壞軸承涵蓋較輕微或分散損傷，`Faulty Recall` 可能較 `(i)` 略降或趨於平穩。
3. **預期 3（含 / 不含 `K006` 差異）**：
   - 雖然 `K006` 的前期磨合時數（16 小時）不同於 `K001–K005`，但正式 4 種量測工況相同；預期 `(ii-a)` vs `(ii-b)`、`(iii-a)` vs `(iii-b)` 的整體 `BalAcc` 差異幅度有限（預期 `|ΔBalAcc| <= 0.05`），個別軸承表可檢驗 `K006` 是否成為離群誤報來源。
4. **預期 4（Bearing-ID 探針在類別數增加後的變化）**（*受 `exp008` 結果影響*）：
   - 隨機基準由 `0.500` 降至 `0.200`（5 類）與 `0.167`（6 類）後，`F1` 與 `F1+F2` 的絕對 ID Balanced Accuracy 預期隨類別數增加而下降，但**超越隨機幅度與正規化個體洩漏率仍顯著高於 `0`（高於 `B0` 與 `F2`）**，持續印證 WPD 頻帶能量攜帶軸承個體傳輸特徵指紋。

### 5.2 事前失敗判定（與 `src/exp012.py` 之 `evaluate_failure_criteria_exp012` 逐條一致）
門檻完全沿用 `exp008`，分別對每個擴充階段（主判定聚焦擴充完整組 `(iii-a)` 與 `(iii-b)`，並同步報告 `(ii-a)`、`(ii-b)`）檢驗以下三條；任一核心擴充階段觸發即判定對應項目失敗：
1. **失敗判定 1（跨軸承可分性與健康召回門檻未達標）**：
   - 在嚴格 `LOBO` 下，`F1` / `F1+F2`（含 `LogReg_L2`、`RandomForest`、`Thresh_BalAcc`）最佳組合之視窗 **Balanced Accuracy `< 0.70`**，或 **Healthy Recall `< 0.75`**（即健康軸承誤報率仍超過 `25%`）。
   - （並同步檢查以軸承為單位的 `bearing_bal_acc` 與 `bearing_healthy_rec_mean` 及 95% CI 是否支持達標。）
2. **失敗判定 2（相較現行基準 `B0` 改善不足且配對檢定未達顯著）**：
   - `LOBO` 最佳 `F1` / `F1+F2` 組合相較同設定（同正規化、同模型）`B0` 之視窗 Balanced Accuracy 增益 **`< 0.05`**，且檔案層級配對 **`McNemar p >= 0.05`**（同時報告軸承×工況單元 `Wilcoxon p` 作為獨立單元參考）。
3. **失敗判定 3（即時運算延遲超標）**：
   - 單一 `0.2 s` 視窗（`12,800` 點）CPU 特徵計算平均耗時 **`> 20.0 ms`**。

---

## 6. 執行規範、快取、缺檔檢查與資源估算

### 6.1 CLI 參數與防洩漏設計
- `--quick`：每顆軸承每個工況抽樣最多 2 檔，輸出預設至 `results/exp012/quick/`（非正式結果）。
- `--workers N`：以多進程平行提取各軸承檔案特徵（Windows `if __name__ == "__main__":` 保護；特徵提取完成後關閉進程池再執行 `exp008.run_protocol`，避免與 `RandomForest(..., n_jobs=-1)` 產生執行緒過度競爭）。
- `--resume`：啟用每顆軸承特徵快取續跑。快取目錄預設 `data/raw/paderborn_cache/exp012/`（位於 `.gitignore` 已忽略的 `data/raw/` 內）。每顆軸承快取檔名為 `<軸承代號>_<cfg_hash[:12]>.npz`，其中 `cfg_hash` 由特徵參數（`FS_CURRENT`、`WINDOW_SEC`、`HOP_SEC`、`BPFO_ORDER`、`BPFI_ORDER`、`DB4_LO`、`ALL_FEATS`、`quick`、`seed`）與該軸承檔案清單（檔名、工況、標籤、檔案位元組大小）計算 SHA-256 產生；使用暫存檔原子寫入，僅在 `cfg_hash` 完全相符時沿用。
- `--stages {all,healthy-only}`：預設 `all`（跑全部 5 個巢狀階段，需要完整 16 顆軸承）；`healthy-only` 僅跑 `(i)`、`(ii-a)`、`(ii-b)`（需 10 顆軸承）。
- `--include-extra-damaged`：選用參數，若本地亦有 `KI17, KB23, KB24, KB27`，額外追加涵蓋全部 14 顆真實損壞軸承之補充階段。
- **缺檔檢查**：執行特徵運算前即先掃描 `data/raw/paderborn/`；若缺少所選階段需要的任何軸承，**明確印出全部缺少的軸承代號與手動下載指令提示後，以非零退出碼（`1`）離開，絕不自動下載**。
- **嚴禁測試折洩漏**：`cond_norm` 統計量、`StandardScaler` 與單特徵門檻全部僅在各交叉驗證訓練折內擬合，絕不使用測試折資料。

### 6.2 執行時間與記憶體估算（附估算依據）
- **估算依據（實測基準來自 `results/exp008/summary.md`）**：
  - `exp008`（6 顆軸承、480 檔、37,038 視窗，平均每檔 77.16 視窗）單視窗 CPU 平均計算耗時：`B0 = 0.21 ms`、`F1 = 4.38 ms`、`F2 = 1.33 ms`、`F1+F2 = 5.71 ms`，合計約 `5.92 ms/視窗`。
  - 16 顆軸承共 `1,280` 個 `.mat` 檔，約 `98,768` 個視窗（約為 `exp008` 的 `2.67` 倍）。
  - 5 組巢狀階段合計交叉驗證切分次數：`LOBO (6+9+10+15+16 = 56)` + `LOBO×LOCO (24+36+40+60+64 = 224)` = **`280` 個切分**（約為 `exp008` `30` 個切分的 `9.33` 倍），且訓練矩陣平均約大 `2` 倍（約 `5–9.9 萬` 列 × `17` 欄）。
- **執行時間估算**：
  - **首次完整執行（`--workers 4–8`，`quick=False`）**：
    - 特徵提取：單核心上限約 `98,768 × 5.92 ms ≈ 585 s`（加 `.mat` 讀取 I/O 共約 `11–13 分鐘`）；以 `4–8` workers 平行提取約 **`2–4 分鐘`**。
    - 模型訓練與檢定（`280` 切分 × `8` 組 `(norm, group)` 的 `RandomForest`/`LogReg`/單特徵門檻 + Bearing-ID 探針 + 拔靴 CI）：約 **`4–12 分鐘`**（視 CPU 核心數與 `RandomForest` 多執行緒速度而定）。
    - **合計首次完整執行**：約 **`6–18 分鐘`**。
  - **使用 `--resume`（快取命中）**：略過特徵提取，約 **`4–12 分鐘`**。
  - **`--quick` 模式（16 顆軸承共 128 檔、約 9,856 視窗）**：約 **`30–90 秒`**。
- **記憶體估算**：
  - 全 16 顆軸承合併特徵矩陣 `X`（`~98,768 × 20` `float64`）：約 **`15.8 MB`**。
  - 特徵提取期間單一 worker 暫存（單檔 `256,000` 點雙相陣列與 `77 × 12,800` `float64` 中間矩陣）：約 `50–150 MB / worker`；`8` workers 總計約 `0.5–1.5 GB`。
  - 模型訓練尖峰（`RandomForest` 多執行緒複製約 9 萬列 `float32/float64` 陣列）：約 `200–600 MB`。
  - **總尖峰記憶體需求**：預估 **`< 2.0 GB`**（一般 8–16 GB RAM 環境可輕鬆執行）。

---

## 7. Paderborn 公開資料集待下載清單與授權說明

> **授權條款提醒（務必遵守）**：依 [`docs/data.md`](../data.md) 記載，Paderborn 資料集在兩處來源標示不一致——官方網頁原記為 **CC BY-NC 4.0**（目前該說明頁 404 且未逐頁查證），而 Zenodo 紀錄 `15845309` 標示為 **CC BY 4.0**。**在授權尚未釐清前，一律以較嚴格的非商業條款（CC BY-NC 4.0）處理，僅供學術研究使用，不可用於商業用途或上傳至公開 repo。**

下列檔案皆下載並解壓縮至 `data/raw/paderborn/<軸承代號>/`（`data/raw/` 已列入 `.gitignore`）。大小均為 HTTP HEAD 與 Zenodo API 實測位元組數（`1 MB = 1,048,576 bytes` 換算，未自行估算）：

| 類別 | 軸承代號 | 檔名 | 官方網址 | Zenodo 網址 | 大小 (bytes) | 大小 (MB) | 必要性 | 說明 |
|---|---|---|---|---|---|---|---|---|
| 健康基準 | `K003` | `K003.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/K003.rar` | `https://zenodo.org/records/15845309/files/K003.rar?download=1` | 173,194,389 | 165.17 MB | **必要** | Lessmeier (2016) Table 10 健康組 |
| 健康基準 | `K004` | `K004.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/K004.rar` | `https://zenodo.org/records/15845309/files/K004.rar?download=1` | 163,337,851 | 155.77 MB | **必要** | Lessmeier (2016) Table 10 健康組 |
| 健康基準 | `K005` | `K005.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/K005.rar` | `https://zenodo.org/records/15845309/files/K005.rar?download=1` | 167,366,765 | 159.61 MB | **必要** | Lessmeier (2016) Table 10 健康組 |
| 健康基準 | `K006` | `K006.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/K006.rar` | `https://zenodo.org/records/15845309/files/K006.rar?download=1` | 175,997,605 | 167.84 MB | **必要** | 第 6 顆健康軸承（非 Table 10；執行含/不含對照） |
| 外環真實損壞 | `KA16` | `KA16.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/KA16.rar` | `https://zenodo.org/records/15845309/files/KA16.rar?download=1` | 167,165,704 | 159.42 MB | **必要** | Lessmeier (2016) Table 10 外環組（第 `(iii)` 階段） |
| 外環真實損壞 | `KA22` | `KA22.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/KA22.rar` | `https://zenodo.org/records/15845309/files/KA22.rar?download=1` | 159,054,470 | 151.69 MB | **必要** | Lessmeier (2016) Table 10 外環組（第 `(iii)` 階段） |
| 外環真實損壞 | `KA30` | `KA30.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/KA30.rar` | `https://zenodo.org/records/15845309/files/KA30.rar?download=1` | 163,625,195 | 156.05 MB | **必要** | Lessmeier (2016) Table 10 外環組（第 `(iii)` 階段） |
| 內環真實損壞 | `KI14` | `KI14.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/KI14.rar` | `https://zenodo.org/records/15845309/files/KI14.rar?download=1` | 163,581,312 | 156.00 MB | **必要** | Lessmeier (2016) Table 10 內環組（第 `(iii)` 階段） |
| 內環真實損壞 | `KI18` | `KI18.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/KI18.rar` | `https://zenodo.org/records/15845309/files/KI18.rar?download=1` | 161,226,797 | 153.76 MB | **必要** | Lessmeier (2016) Table 10 內環組（第 `(iii)` 階段） |
| 內環真實損壞 | `KI21` | `KI21.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/KI21.rar` | `https://zenodo.org/records/15845309/files/KI21.rar?download=1` | 164,882,839 | 157.24 MB | **必要** | Lessmeier (2016) Table 10 內環組（第 `(iii)` 階段） |
| 內環真實損壞 | `KI17` | `KI17.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/KI17.rar` | `https://zenodo.org/records/15845309/files/KI17.rar?download=1` | 167,363,476 | 159.61 MB | 建議（選用） | Table 10 以外的單一內環真實損壞 |
| 複合真實損壞 | `KB23` | `KB23.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/KB23.rar` | `https://zenodo.org/records/15845309/files/KB23.rar?download=1` | 170,933,916 | 163.02 MB | 建議（選用） | 內外環複合真實損壞（非 Table 10 單故障組） |
| 複合真實損壞 | `KB24` | `KB24.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/KB24.rar` | `https://zenodo.org/records/15845309/files/KB24.rar?download=1` | 186,677,308 | 178.03 MB | 建議（選用） | 內外環複合真實損壞（非 Table 10 單故障組） |
| 複合真實損壞 | `KB27` | `KB27.rar` | `https://groups.uni-paderborn.de/kat/BearingDataCenter/KB27.rar` | `https://zenodo.org/records/15845309/files/KB27.rar?download=1` | 162,452,979 | 154.93 MB | 建議（選用） | 內外環複合真實損壞（非 Table 10 單故障組） |

### 下載總大小彙總
1. **「只加健康」總大小**：
   - 不含 `K006`（`K003, K004, K005` 共 3 顆）：`503,899,005` bytes（**`480.56 MB`**）
   - 含 `K006`（`K003, K004, K005, K006` 共 4 顆）：`679,896,610` bytes（**`648.40 MB`**）
2. **「加損壞」總大小**：
   - 必要 Table 10 損壞新增組（`KA16, KA22, KA30, KI14, KI18, KI21` 共 6 顆）：`979,536,317` bytes（**`934.16 MB`**）
   - 選用補充真實損壞組（`KI17, KB23, KB24, KB27` 共 4 顆）：`687,427,679` bytes（**`655.58 MB`**）
   - 全部 10 顆新真實損壞軸承合計：`1,666,963,996` bytes（**`1,589.74 MB`**）
3. **健康＋損壞合併總大小（不含既有 `K001, K002, KA04, KA15, KI04, KI16`）**：
   - `exp012` 預設必要全組（`K003–K006` + Table 10 損壞 6 顆，共 10 顆新 `.rar`）：`1,659,432,927` bytes（**`1,582.56 MB`**，約 `1.55 GB`）
   - 若含選用 4 顆（全 14 顆新 `.rar`）：`2,346,860,606` bytes（**`2,238.14 MB`**，約 `2.19 GB`）

### 建議手動下載指令（使用既有 `scripts/download_paderborn.py`）
```bash
# 1. 只加健康（K003–K006）
python scripts/download_paderborn.py --bearings K003 K004 K005 K006 --extract

# 2. 補齊 Table 10 真實損壞（KA16, KA22, KA30, KI14, KI18, KI21）
python scripts/download_paderborn.py --bearings KA16 KA22 KA30 KI14 KI18 KI21 --extract

# 3. （選用）其餘真實損壞軸承
python scripts/download_paderborn.py --bearings KI17 KB23 KB24 KB27 --extract
```

---

## 8. 交付項目與驗收標準

1. 僅新增：`docs/tasks/exp012-paderborn-healthy.md`、`src/exp012.py`、`experiments/exp012/README.md`；不更動任何其他檔案（包含 `exp001–exp011`、`scripts/`、`docs/questions.md`、`src/closed_loop.py`）。
2. `src/exp012.py` 支援 `--quick`、`--workers`、`--resume`、`--stages`、`--include-extra-damaged`、`--data-dir`、`--cache-dir`、`--exp008-dir`、`--out`、`--seed`。
3. 執行後階段 `(i)` 與 `results/exp008/` 數值一致（`max_abs_diff <= 1e-9`），且 `evaluate_failure_criteria_exp012` 與任務書、實驗 README 逐條完全一致。
