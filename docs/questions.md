# 待 Angelo 決定或協助的問題

1. **T2（exp003）Paderborn 公開資料集下載與解壓縮環境**
   - `scripts/download_paderborn.py` 預設只下載精簡子集（健康基準 `K001, K002`；外環損壞 `KA04, KA15`；內環損壞 `KI04, KI16`），以控制下載容量。請確認這 6 顆軸承作為第一步特徵可分性檢驗是否足夠，或是否需要納入複合損壞（`KB*`）或更多工況檔案。
   - Paderborn 官方釋出格式為 `.rar`，在執行環境需具備 `7z`、`unrar` 或 Python `patool` 套件才能以 `--extract` 自動解壓縮（若無則需手動解壓至 `data/raw/paderborn/<CODE>/`）。

2. **T2（exp003）Paderborn 資料集缺少位置追蹤誤差（`err`）的代理指標確認**
   - Paderborn 資料集提供三相／兩相電流與轉速（`speed`），但沒有驅動器位置追蹤誤差頻道。目前 `src/paderborn.py` 先以 `speed` 的滑動平均絕對差分作為 `err_rate` 的代理特徵。請確認此對照設定是否符合研究計畫預期。

3. **T0–T4 實機／環境執行待辦**
   - 本輪僅完成程式碼、下載腳本與文件撰寫（依指示未執行任何指令或連線下載）；請在目標環境依序執行 `src/sim.py`、`src/exp002.py`、`scripts/download_paderborn.py` + `src/exp003.py`、`src/exp004.py` 與 `src/exp005.py`，再將實測數據補回各實驗 `README.md` 的「結果」與「解讀」段落。
