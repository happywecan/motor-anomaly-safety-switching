# 公開資料集來源與授權紀錄

本專案只使用公開資料集與程式模擬資料，不存放或使用任何非公開或內部資料。下載後之原始檔案請放於 `data/raw/`（已列入 `.gitignore`）。

---

## 1. Paderborn University Bearing Dataset（主要公開驗證資料）

- **資料中心**：Chair of Design and Drive Technology (*Konstruktions- und Antriebstechnik*, KAt-DataCenter), Paderborn University
- **官方網頁**：<https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter/data-sets-and-download>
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
- **本專案預計下載之最小子集（`scripts/download_paderborn.py`）**：
  - 健康基準：`K001`、`K002`
  - 外環真實損壞：`KA04`、`KA15`
  - 內環真實損壞：`KI04`、`KI16`
  - 下載與解壓目標路徑：`data/raw/paderborn/`

---

## 2. Case Western Reserve University (CWRU) Bearing Data Center（僅作外置振動訊號對照）

- **官方網頁**：<https://engineering.case.edu/bearingdatacenter>
- **授權條款**：官方網頁未明確標示特定開源授權條款（如 MIT 或 CC），為公開免費下載且無須註冊之學術基準資料集；學術使用時應依慣例引用 Case Western Reserve University Bearing Data Center。
- **資料內容與規格**：
  - 主要為外置加速度計量測之驅動端（DE）與風扇端（FE）振動訊號，取樣率為 **12 kHz** 與 **48 kHz**。
  - **定位限制**：本資料集缺乏馬達驅動器內部相電流與轉速時序訊號，僅能作為外置振動訊號的輔助對照，**不是本研究的主要驗證資料**。
