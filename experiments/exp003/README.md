# exp003：Paderborn 公開軸承資料集之特徵分布與可分性檢驗

- **日期**：2026-12-13
- **執行者**：AGY（程式與實驗設計）／Claude（執行、檢查與解讀）
- **對應研究問題**：從真實馬達驅動系統（Paderborn 資料集）的相電流與轉速訊號中，計算與 `exp001` 相同的三個滑動視窗特徵，是否能區分健康與損壞軸承？

## 目的與假設
`exp001` 與 `exp002` 使用簡化合成資料，尚未接觸真實馬達訊號。本實驗**先不套用保護切換策略**，僅檢驗三個滑動視窗特徵在真實資料上的分布與類別可分性（ROC AUC 與 Cohen's d）：
- **預期**：相電流殘差特徵（`rms_resid`、`var_resid`）在真實穩態運轉下可能受轉矩/轉速工況差異影響，若未分工況正規化，單一原始門檻的類別重疊度可能高於合成資料；轉速變化率代理特徵（`err_rate`）在輕微早期軸承損壞下的可分性可能有限。

## 設定
- 資料：Paderborn University Bearing Dataset（KAt-DataCenter），預設精簡子集為健康軸承 `K001, K002`、外環真實損壞 `KA04, KA15`、內環真實損壞 `KI04, KI16`（先由 `scripts/download_paderborn.py --extract` 下載至 `data/raw/paderborn/`，來源與授權詳見 `docs/data.md`）。
- 參數：
  - 滑動視窗長度：`0.2` 秒（與 `src/sim.py` 相同，64 kHz 下為 12,800 點）、步進 `0.05` 秒。
  - 特徵：`rms_resid`（相電流去直流殘差 RMS）、`var_resid`（相電流去直流殘差變異數）、`err_rate`（以 `speed` 一階差分絕對值滑動平均作為追蹤誤差變化率代理）。
- 種子：`--seed 0`
- 執行指令：
```bash
python scripts/download_paderborn.py --extract
python src/exp003.py --quick
python src/exp003.py
```

## 結果
尚未執行：需要先下載 Paderborn 資料集（預設 6 顆軸承，壓縮檔約 1.02 GB）。

## 解讀
待資料下載後填寫。

## 限制
- Paderborn 資料集為穩態運轉分段（每段約 4 秒），不含 `exp001` 的動態梯形加減速命令與位置追蹤誤差訊號，因此 `err_rate` 需以轉速變化率代理，且無法直接評估動態換載突波與漸進退化延遲。
- 若多工況（不同轉速/負載）混合計算單一門檻，工況本身造成的相電流振幅差異可能稀釋故障可分性。

## 下一步
待下載 Paderborn 子集並取得 `exp003` 實測特徵 AUC 後，評估是否需依工況分層或正規化，並完成 `exp004` 與 `exp005`。
