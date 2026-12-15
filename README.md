# 基於設備內部時序訊號與可解釋門檻之機電負載異常偵測及安全保護切換

*Interpretable Threshold-Based Load Anomaly Detection and Safety Protection Switching for Electromechanical Equipment Using Internal Time-Series Signals*

> 這是個人研究計畫的前期實作。目前所有結果都來自**模擬或公開資料**，屬於探索階段，不是研究結論。

## 研究問題

只用馬達驅動器原本就有的內部訊號（相電流、轉速、位置追蹤誤差），不加裝外置感測器，能不能用**可解釋的滑動視窗特徵門檻 + 遲滯確認 + 三段式保護切換（正常 / 降載預警 / 安全停機）**，在壓低正常換載造成的誤報停機的同時，仍然來得及保護真正的異常？

## 方法概要

| 策略 | 說明 |
|---|---|
| `static` | 單點電流殘差超過固定門檻（安靜運轉資料 平均+3σ）就停機 |
| `two_stage` | 滑動視窗特徵超過基線門檻就停機（沒有遲滯、沒有降載緩衝） |
| `three_stage` | 本研究：多特徵門檻 + 連續視窗確認 + 冷卻解除 + 降載預警/停機兩級 + 硬性電流限值直通 |
| `blackbox`（待做） | 單步異常分數直接觸發切換（例如 Isolation Forest） |

特徵：電流殘差 RMS、滑動變異數、追蹤誤差變化率。指標：誤停機次數、偵測率與漏報率（在安全時限內）、偵測延遲、非對稱綜合代價。

## 目前進度

| 實驗 | 內容 | 狀態 |
|---|---|---|
| exp001 | 合成資料上的基準策略比較，建立指標與實驗流程 | ✅ 完成 |
| exp002 | 突波持續時間（0.3–3.0s）與電流雜訊加倍敏感度檢驗 | ✅ 完成 |
| exp003 | Paderborn 公開資料集相電流與轉速特徵分布與 AUC 檢驗 | ✅ 完成（真實資料上時域特徵幾乎不可分） |
| exp004 | 三段式策略模組消融實驗（遲滯、多特徵、降載預警層） | ✅ 完成 |
| exp005 | 黑盒子對照（Isolation Forest 單步切換與震盪次數） | ✅ 完成 |
| exp006 | 公平調參的基準線與趨勢判斷 | ✅ 完成（漏報目標僅在短突波達成） |
| exp007 | 修正評分漏洞：提前停機後的故障照常評分 | ✅ 完成（漏報目標結論不變） |
| exp008 | 真實資料跨軸承檢驗（去載波＋小波封包特徵） | ✅ 完成（未達事先門檻） |
| exp009 | 閉迴路模擬器與行為驗證 | ✅ 完成（四項失敗判定都沒觸發，但位置誤差峰值 0.48–0.67 rad 高於預期 0.02–0.10 rad；只是模擬、參數為假設值） |
| exp010 | 閉迴路模擬上的四種保護策略比較 | ✅ 完成（三段式誤停機比固定門檻少 99.9–100%、severe 漏報 0–0.44%，達計畫目標；但可解釋歸因一致率 49.6%，低於事前門檻 50%，失敗判定 4 觸發；誤停機是換成大量誤降載，且只是模擬、參數為假設值） |
| exp011 | 閉迴路模擬的敏感度、消融與權衡曲線 | ✅ 完成（6 種換載／雜訊條件三段式平均都達計畫目標，但換載 0.75 倍時總代價輸給兩段式、1.25 倍時僅 1/3 次重複個別達標；消融中只用 var_resid 的總代價反而遠低於完整三段式；歸因一致率 35.2%、two_stage 參數貼邊，失敗判定 4、5 觸發；只是模擬） |
| exp012 | Paderborn 增加健康軸承的跨軸承檢驗 | ✅ 完成（只加健康軸承後 LOBO BalAcc 0.609→0.891、健康召回 0.382→0.853，支持 exp008 失敗主要因健康軸承太少；但論文標準 5 健康＋10 損壞組健康召回 0.745，差 0.005 未達門檻，失敗判定 1 觸發；K002、KA30 個別表現差，特徵仍帶軸承個體特性） |

> **更正與重要發現（exp002）**：`static` 基準線幾乎每次都停機，「誤停機減少 99%」不能當成成果；合法突波拉長到 1.0–3.0 秒時，`three_stage` 漏報率約 24–30%。原本「總代價高於 `static`」是舊評分造成的；exp007 讓每次故障都評分後，`three_stage` 代價低於 `static`，與公平調參的 `static_tuned` 接近。

**exp001：合成機電訊號上的三種策略比較**（`src/sim.py`；門檻與確認視窗數在獨立調參集上選出，以下為測試集）

| 策略 | 誤停機 | 相對 static | 漏報率 | 平均偵測延遲 | 總代價 |
|---|---|---|---|---|---|
| static | 557 | – | 0.000 | 482 ms | 5570 |
| two_stage | 558 | ≈ 0% | 0.000 | 1263 ms | 5580 |
| three_stage | 8 | −99% | 0.007 | 1912 ms | 280 |

完整結果：[`results/exp001/summary.md`](results/exp001/summary.md)

**初步觀察**：單點門檻與沒有遲滯的視窗門檻，幾乎每一次正常換載突波都會誤停機；遲滯確認把誤停機壓到接近零，代價是偵測延遲變長（約 1.9 秒）。

**限制（很重要）**：這個結果**大部分是資料生成假設決定的**。合成資料裡，合法換載突波只持續 0.3–1.0 秒，而選出的確認視窗約 1.1 秒，剛好比突波長，所以遲滯一定有效。真實設備的突波長度、雜訊和退化型態都不一樣。這組數字只能證明程式與評估流程可以運作，**不能拿來宣稱達成研究計畫的 40% 目標**。下一步 exp002 會刻意拉長突波，檢驗這個優勢是否還在；exp003 換成 Paderborn 公開資料。

## 怎麼執行

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/sim.py --quick      # 快速確認可以跑
python src/sim.py              # 完整實驗，輸出到 results/exp001/
```

## 目錄結構

```
src/            模擬與實驗程式
experiments/    每個實驗的日誌（目的、設定、結果、解讀、限制）
results/        實驗輸出（CSV 與摘要表）
docs/           文獻筆記、資料來源、待決問題
```

## 參考文獻

1. Niu, G., Dong, X., & Chen, Y.-J. (2023). Motor fault diagnostics based on current signatures: A review. *IEEE TIM, 72*, 3520919.
2. Darban, Z. Z., et al. (2025). Deep learning for time series anomaly detection: A survey. *ACM Computing Surveys, 57*(1), 15.
3. Sowmya, S., Saimurugan, M., & Edinbarough, I. (2024). Rotational machine fault diagnosis using AI strategies under variable speed condition: A review. *IEEE Access*.
4. Brusa, E., et al. (2023). Explainable AI for machine fault diagnosis. *Applied Sciences, 13*(4), 2038.
5. Juang, C.-F., & You, Z.-B. (2024). Reinforcement learning of an interpretable fuzzy system through a neural fuzzy actor-critic framework for mobile robot control. *IEEE TFS, 32*(6), 3655–3668.
6. Siao, Y.-L., & Juang, C.-F. (2026). Torque estimation for cordless oil-pulse tools using a fuzzy neural network. *International Journal of Fuzzy Systems*.
