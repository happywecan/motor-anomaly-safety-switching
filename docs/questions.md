# 待 Angelo 決定或協助的問題

1. **T2（exp003）Paderborn 公開資料集下載與解壓縮環境**
   - `scripts/download_paderborn.py` 預設只下載精簡子集（健康基準 `K001, K002`；外環損壞 `KA04, KA15`；內環損壞 `KI04, KI16`），以控制下載容量。請確認這 6 顆軸承作為第一步特徵可分性檢驗是否足夠，或是否需要納入複合損壞（`KB*`）或更多工況檔案。
   - Paderborn 官方釋出格式為 `.rar`，在執行環境需具備 `7z`、`unrar` 或 Python `patool` 套件才能以 `--extract` 自動解壓縮（若無則需手動解壓至 `data/raw/paderborn/<CODE>/`）。

2. **T2（exp003）Paderborn 資料集缺少位置追蹤誤差（`err`）的代理指標確認**
   - Paderborn 資料集提供三相／兩相電流與轉速（`speed`），但沒有驅動器位置追蹤誤差頻道。目前 `src/paderborn.py` 先以 `speed` 的滑動平均絕對差分作為 `err_rate` 的代理特徵。請確認此對照設定是否符合研究計畫預期。

3. **T0–T4 實機／環境執行待辦**
   - 本輪僅完成程式碼、下載腳本與文件撰寫（依指示未執行任何指令或連線下載）；請在目標環境依序執行 `src/sim.py`、`src/exp002.py`、`scripts/download_paderborn.py` + `src/exp003.py`、`src/exp004.py` 與 `src/exp005.py`，再將實測數據補回各實驗 `README.md` 的「結果」與「解讀」段落。

4. **exp009 馬達參數假設值是否需改對齊特定公開規格書**
   - `src/closed_loop.py` 目前採用約 200–400 W 級、48 V 直流匯流排單軸伺服馬達的合理假設值（SI 單位，未編造型號或規格網址）。若研究計畫或後續 exp010 需要對齊特定公開伺服馬達規格書，請提供型號或規格書來源以便替換 `PlantParams`。

5. **exp009 `STOP` 命令處置與 `severe` 故障抽樣微調確認**
   - `STOP` 動作目前將 `vel_cmd` 與 `acc_cmd` 歸零並切斷驅動器電流，而 `pos_cmd` 採凍結於當下數值（維持 `d(pos_cmd)/dt = vel_cmd = 0`），避免位置命令瞬間跳為 `0.0` 造成數百弧度的人為追蹤誤差階躍。請確認是否採納此設計。
   - 針對 `severe` 卡死，由於真實機械卡死阻力僅於運動中產生制動轉矩，`onset` 限定抽樣於 5–15 秒內處於運動狀態的區段（而非 `dwell` 靜止期），以維持 `deadline = onset + 0.1 s` 的物理一致性。請確認此微調是否符合需求。

6. **exp009 執行與核對待辦**
   - 依指示本輪未執行任何指令、亦未 commit；請交由 Claude 執行 `python src/exp009.py`，核對 `results/exp009/` 與 `experiments/exp009/README.md` 中的預期 1–4 及失敗判定後再進入 exp010。
