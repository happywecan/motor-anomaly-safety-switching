# 公開資料集來源與授權紀錄

本專案只使用公開資料集與程式模擬資料，不存放或使用任何非公開或內部資料。下載後之原始檔案請放於 `data/raw/`（已列入 `.gitignore`）。

---

## 1. Paderborn University Bearing Dataset（主要公開驗證資料）

- **資料中心**：Chair of Design and Drive Technology (*Konstruktions- und Antriebstechnik*, KAt-DataCenter), Paderborn University
- **官方網頁**：<https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter/data-sets-and-download>（2026-12-13 檢查為 404，引用內容未查證）
- **下載路徑**：
  - 官方主站格式：`https://groups.uni-paderborn.de/kat/BearingDataCenter/<CODE>.rar`
  - Zenodo 鏡像：<https://zenodo.org/records/15845309>（檔名格式 `<CODE>.rar`）
- **授權條款**：兩處標示不一致，使用前需再確認。本文件原記為 CC BY-NC 4.0（官方網頁，未逐頁查證）；Zenodo 紀錄 15845309 的授權欄位為 CC BY 4.0。確認前以較嚴格的非商業條款處理。
- **引用文獻**：
  > Christian Lessmeier, James Kuria Kimotho, Detmar Zimmer, Walter Sextro: *Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification*, European Conference of the Prognostics and Health Management Society (PHME), Bilbao, Spain, 2016.
- **資料內容與規格**：
  - 軸承型號：6203 滾珠軸承共 32 顆（6 顆健康基準 `K001–K006`、12 顆人工加工損壞、14 顆加速壽命試驗自然疲勞損壞）。
  - 訊號頻道：馬達兩相電流（`phase_current_1`、`phase_current_2`，經 LEM CKSR 15-NP 電流感測器與 25 kHz 低通濾波後以 **64 kHz** 同步取樣）、振動訊號（64 kHz），以及轉速（`speed`）、轉矩、徑向力、溫度等。
  - 檔案結構：每顆軸承為一個 `.rar` 壓縮檔，解壓後為 `.mat` 檔案（如 `N15_M07_F10_K001_1.mat`），每次量測約 4 秒（電流約 256,000 點）。
- **本專案目前已下載之軸承子集（共 16 顆）**：
  - 健康基準（6 顆）：`K001`、`K002`（`scripts/download_paderborn.py` 預設子集）；`K003`、`K004`、`K005`、`K006`（`exp012` 新增下載）
  - 外環真實損壞（5 顆）：`KA04`、`KA15`（`scripts/download_paderborn.py` 預設子集）；`KA16`、`KA22`、`KA30`（`exp012` 新增下載）
  - 內環真實損壞（5 顆）：`KI04`、`KI16`（`scripts/download_paderborn.py` 預設子集）；`KI14`、`KI18`、`KI21`（`exp012` 新增下載）
  - `exp012` 用途：用於 `exp012` 嚴格跨軸承（LOBO）與跨軸承×跨工況（LOBO×LOCO）檢驗，將健康軸承擴充至 5–6 顆（含／不含 `K006` 雙軌對照）並補齊 Lessmeier (2016) Table 10 全部 10 顆真實損壞軸承，以檢驗增加健康基準與損壞樣本對 Balanced Accuracy 與 Healthy Recall 之影響。
  - 下載與解壓目標路徑：`data/raw/paderborn/`
- **`exp012` 新增下載紀錄（10 顆：`K003`、`K004`、`K005`、`K006`、`KA16`、`KA22`、`KA30`、`KI14`、`KI18`、`KI21`）**：
  - 下載日期與方式：2026-12-15 以 `scripts/download_paderborn.py` 下載，實際來源為官方 `https://groups.uni-paderborn.de/kat/BearingDataCenter/<代號>.rar`（腳本第一個來源成功）。
  - 完整性驗證：每個檔案的大小（位元組）與 MD5 都與 Zenodo 紀錄 15845309 的 API 所列一致。
  - 解壓結果：以 Windows 內建 `bsdtar 3.8.9` 解壓，每顆皆為 80 個 `.mat` 檔案。
  - 各檔案大小（位元組）：
    - 健康基準：`K003.rar` `173194389`、`K004.rar` `163337851`、`K005.rar` `167366765`、`K006.rar` `175997605`
    - 外環真實損壞：`KA16.rar` `167165704`、`KA22.rar` `159054470`、`KA30.rar` `163625195`
    - 內環真實損壞：`KI14.rar` `163581312`、`KI18.rar` `161226797`、`KI21.rar` `164882839`

---

## 2. Case Western Reserve University (CWRU) Bearing Data Center（僅作外置振動訊號對照）

- **官方網頁**：<https://engineering.case.edu/bearingdatacenter>
- **授權條款**：官方網頁未明確標示特定開源授權條款（如 MIT 或 CC），為公開免費下載且無須註冊之學術基準資料集；學術使用時應依慣例引用 Case Western Reserve University Bearing Data Center。
- **資料內容與規格**：
  - 主要為外置加速度計量測之驅動端（DE）與風扇端（FE）振動訊號，取樣率為 **12 kHz** 與 **48 kHz**。
  - **定位限制**：本資料集缺乏馬達驅動器內部相電流與轉速時序訊號，僅能作為外置振動訊號的輔助對照，**不是本研究的主要驗證資料**。

---

## 3. 含負載暫態或漸進退化之公開馬達電流資料集比較

針對「Paderborn 為穩態錄製、缺乏換載突波與漸進退化序列」之限制，下表彙整 5 個含馬達電流且具備負載／工況暫態變化或退化到失效（run-to-failure）序列之公開資料集，作為後續驗證保護切換策略與遲滯門檻假設之候選資料來源：

| 資料集與網址 | 下載大小 | 授權 | 是否免申請 | 有哪些頻道 | 能檢驗哪個假設 | 不能檢驗哪個 |
|---|---|---|---|---|---|---|
| **MCC5-THU Motor Benchmark Dataset**<br><https://data.mendeley.com/datasets/6s3dggj9mw/1><br>（DOI: `10.17632/6s3dggj9mw`） | `MCC5-THU Motor.7z` 約 **8.9 GB** | CC BY 4.0 | **是**（Mendeley Data 公開頁免申請直接下載） | 12.8 kHz 同步 8 頻道：三相相電流（`motor_current_A/B/C`）、轉矩（`torque`）、鍵相轉速（`speed`）、三軸振動（`motor_vibration_X/Y/Z`） | **能檢驗**真實三相電流在動態換載（`torque circulation`）與變速過渡（`speed circulation`）暫態下，遲滯確認視窗與多特徵門檻能否有效壓低正常暫態誤停機（對應 exp001 / exp002 假設）。 | **不能檢驗**漸進退化到失效的預警提前量與安全時限內漏報率（故障為植入／複合故障，無連續壽命退化軌跡）；亦無位置追蹤誤差頻道。 |
| **KAIST Rotating Machine Dataset（變速／變載系列）**<br>變速：<https://data.mendeley.com/datasets/vxkj334rzv><br>變載：<https://data.mendeley.com/datasets/ztmf3m7h5x> | 全系列合計超過 **60 GB**；其中變速 `part1.zip` 約 **9.64 GB**、變載 `current,temp.zip` 約 **1.44 GB** | CC BY 4.0 | **是**（Mendeley Data 公開頁免申請直接下載） | 三相相電流（`U/V/W-phase` 或 `R/S/T_phase`，100 kHz）、兩處軸承座溫度（`Temperature_housing_A/B`）；另分檔提供多軸振動（25.6 kHz）與聲學訊號 | **能檢驗**隨機連續變速（680–2460 RPM）與不同負載水準（0 / 2 / 4 Nm）下，三相電流滑動特徵門檻對正常工況波動的抗誤報能力與跨工況泛化性。 | **不能檢驗**漸進退化到失效的預警與漏報率（無 run-to-failure 軌跡）；`ztmf3m7h5x` 單檔內是否含瞬間階躍換載突波**未確認**；缺乏位置追蹤誤差頻道。 |
| **Lenze Motor Bearing Fault Dataset (Lenze-MB)**<br><https://zenodo.org/records/14762423><br>（DOI: `10.5281/zenodo.14762423`） | `Data.zip` 約 **3.2 GB**（另有報告與說明檔約 1 MB） | CC BY-NC 4.0 | **是**（Zenodo 公開頁免申請免註冊直接下載） | 16 kHz 驅動器內建多變量回授（Lenze i950 變頻器＋PMSM＋SinCos 編碼器），含電流、電壓與編碼器／轉速回授（確切 8 欄位名稱**未確認**，需依套件內 `Meta_Data.xlsx` 確認） | **能檢驗**「完全不外加感測器、僅靠工業變頻器內建相電流與編碼器訊號」在真實 PWM 諧波與不同負載轉矩（0% / 100% 負載、皮帶張力）下之特徵可分性與誤報控制。 | **不能檢驗**長期自然退化到失效（run-to-failure）之偵測延遲與漏報率（為定義之人工軸承故障）；檔案內是否含主動階躍換載突波**未確認**；授權限非商業用途。 |
| **F.A.I.R. Open Dataset of Brushed DC Motor Faults**<br><https://zenodo.org/records/4314249><br>（DOI: `10.5281/zenodo.4314249`） | `open_DC_motor.zip` **482.8 MB** ＋ 摘要表 199.6 kB（合計約 **483.0 MB**） | CC BY 4.0 | **是**（Zenodo 公開頁免申請免註冊直接下載） | 51.2 kHz 同步 HDF5：瞬時馬達電流（A，**註：為有刷直流馬達單路電樞電流，非交流三相相電流**）、電壓（V）、振動（g）；另附摘要轉速與溫度表 | **能檢驗**真實連續**退化到失效（run-to-failure，30 分鐘至 6 小時）**過程中，三段式策略降載預警能否提早觸發、不同確認視窗的偵測延遲、漏報率及黑盒子單步切換震盪次數（exp004 / exp005 / exp007 退化假設）。 | **不能檢驗**三相交流馬達之三相電流不平衡或換載突波誤報抑制（無交流三相相電流，亦無主動切換之正常換載事件與位置追蹤誤差）。 |
| **NASA Milling Dataset（主軸刀具磨耗資料集）**<br><https://data.nasa.gov/dataset/milling-wear><br>（檔案：<https://data.nasa.gov/docs/legacy/mill.zip>） | **未確認**（官方入口頁面未明確標示單一壓縮檔精確大小，外部筆記與鏡像記載約數 MB 至 30–40 MB 不等） | U.S. Government Works（Public Domain / 官網標示 `other-license-specified`） | **是**（NASA Open Data Portal 公開直接下載） | 250 Hz 同步 6 頻道（每刀次 36 秒）：AC 主軸馬達電流（`smcAC`，**單路交流主軸電流，非三相電流**）、DC 主軸馬達電流（`smcDC`）、床台／主軸振動（`vib_table`、`vib_spindle`）、聲射（`AE_table`、`AE_spindle`），並標註後隙面磨耗 `VB` | **能檢驗**跨刀次漸進磨耗**退化到失效**過程中，主軸交流／直流馬達電流滑動特徵隨負載（不同切深與進給率）與磨耗量 `VB` 的單調趨勢與門檻觸發時機。 | **不能檢驗**即時連續時間序列中「瞬間換載突波 vs 遲滯確認視窗」的動態保護切換（資料為分段單次切削錄製、取樣率僅 250 Hz，且非三相相電流，亦無位置追蹤誤差）。 |
