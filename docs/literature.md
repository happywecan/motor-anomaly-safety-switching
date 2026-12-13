# 文獻筆記

> 嚴格遵守紀錄原則：本文件僅根據實際讀到的公開摘要與公開書目介紹整理；未取得原文之論文均明確標註「未取得全文」，不憑印象補寫未讀內容。

---

## 1. Niu, G., Dong, X., & Chen, Y.-J. (2023)
- **書目**：Niu, G., Dong, X., & Chen, Y.-J. (2023). Motor fault diagnostics based on current signatures: A review. *IEEE Transactions on Instrumentation and Measurement*, 72, 3520919.
- **取得狀態**：未取得全文（僅依公開摘要與書目介紹整理）。
- **研究問題**：綜述如何僅利用馬達電流訊號進行馬達故障診斷（Motor Current Signature Analysis, MCSA），解決非侵入式、不中斷生產的線上狀態監測問題。
- **方法**：整理感應馬達（IM）與永磁同步馬達（PMSM）常見故障（軸承故障、定子繞組匝間短路 ITSC、轉子斷條 BRB）的電流特徵頻率與診斷準則，並比較五類方法之優缺點：頻譜分析（如 FFT）、解調轉換、非穩態時頻分析、參數估測，以及 AI／機器學習／深度學習方法。
- **評估指標**：綜述性論文，公開摘要未列出統一量化基準數據（未取得全文）。
- **與本研究的關係**：直接支撐本研究「不加裝外置感測器、只用驅動器內部相電流」的出發點，並點出機電耦合、非穩態工況與早期微弱故障（incipient faults）正是真實電流監測的核心難點。
- **可借用之處**：將「機電負載耦合效應」與「非穩態運轉」明確列為設計電流門檻與後續切換策略時必須驗證的失效邊界（對應 `exp002` 與 `exp003`），並考慮區分故障嚴重度而不只是二元異常偵測。

---

## 2. Darban, Z. Z., Webb, G. I., Pan, S., Aggarwal, C. C., & Salehi, M. (2025)
- **書目**：Darban, Z. Z., Webb, G. I., Pan, S., Aggarwal, C. C., & Salehi, M. (2025). Deep learning for time series anomaly detection: A survey. *ACM Computing Surveys*, 57(1), 15.
- **取得狀態**：未取得全文（僅依公開摘要與預印本介紹整理）。
- **研究問題**：系統性整理深度學習在單變量與多變量時間序列異常偵測中的方法分類、異常型態定義、應用場景與實務評估瓶頸。
- **方法**：建立深度學習時間序列異常偵測分類架構（涵蓋 RNN/LSTM、CNN、Autoencoder、GAN、Transformer 等偵測策略與網路架構），並區分全域點異常（global/point）、脈絡異常（contextual）、季節／趨勢偏移（seasonal/trend）與子序列（subsequence）異常。
- **評估指標**：綜述性論文，討論各類公開基準資料集與評估挑戰，但公開摘要未列出具體指標比較表（未取得全文）。
- **與本研究的關係**：提供異常型態的分類框架，對應本研究區分「突發高電流異常（point/severe）」與「緩慢上升的退化趨勢（trend/gradual）」，同時說明黑盒子深度學習方法在實務部署與評估上面臨的挑戰。
- **可借用之處**：借用其異常型態劃分來清楚界定本研究所關注的異常類別，並在評估時同時檢驗「點異常直通保護」與「漸進趨勢早期預警」，而非僅用單一偵測分數評估。

---

## 3. Sowmya, S., Saimurugan, M., & Edinbarough, I. A. (2024)
- **書目**：Sowmya, S., Saimurugan, M., & Edinbarough, I. A. (2024). Rotational machine fault diagnosis using AI strategies under variable speed condition: A review. *IEEE Access*.
- **取得狀態**：未取得全文（僅依公開摘要整理）。
- **研究問題**：探討旋轉機械（軸承、齒輪箱等）在「變轉速、非穩態運轉條件」下進行 AI 故障診斷所面臨的訊號失真與診斷困難。
- **方法**：回顧變轉速造成非穩態訊號的特性，整理對應的訊號處理技術、特徵萃取流程、AI／深度學習架構、基準資料集以及多訊號融合策略。
- **評估指標**：公開摘要未詳列具體量化評估指標（未取得全文）。
- **與本研究的關係**：本研究所處理的機電負載包含加減速命令與合法換載突波，正屬於變速／變負載的非穩態操作場景；該文獻說明為何靜態單一門檻在變工況下容易失效。
- **可借用之處**：借用「結合多訊號（相電流＋轉速／追蹤誤差）」與「依工況考量特徵變化」的思路，避免只靠單一訊號固定門檻在加減速期間產生誤報。

---

## 4. Brusa, E., Cibrario, L., Delprete, C., & Di Maggio, L. G. (2023)
- **書目**：Brusa, E., Cibrario, L., Delprete, C., & Di Maggio, L. G. (2023). Explainable AI for machine fault diagnosis: Understanding features' contribution in machine learning models for industrial condition monitoring. *Applied Sciences*, 13(4), 2038.
- **取得狀態**：未取得全文（僅依公開摘要整理）。
- **研究問題**：機器學習分類器（如 SVM、*k*NN）在工業軸承監測雖具高準確率，但因缺乏決策解釋性而在關鍵工業場域不易獲得信任。
- **方法**：在軸承試驗台振動資料上訓練 SVM 與 *k*NN 模型，並導入可解釋 AI 方法 **SHAP（SHapley Additive exPlanations）** 量化各統計特徵對分類結果的貢獻度，進而作為特徵篩選依據。
- **評估指標**：公開摘要報告模型診斷準確率（diagnostic accuracy）超過 98.5%，並指出偏度（skewness）與波形因子（shape factor）貢獻最高；其餘詳細數據未取得全文。
- **與本研究的關係**：兩者皆重視工業異常監測的可解釋性，但路徑互補：Brusa 等人使用外置振動訊號搭配事後解釋（post-hoc SHAP），本研究則採用內部時序訊號搭配本質可解釋（inherently interpretable）的物理特徵門檻與遲滯狀態機。
- **可借用之處**：可作為文獻動機對照——說明為何本研究在工業保護切換上強調可追查的門檻與狀態轉換條件，而不只依賴事後解釋或無解釋的黑盒子模型（對應 `exp005`）。

---

## 5. Juang, C.-F., & You, Z.-B. (2024)
- **書目**：Juang, C.-F., & You, Z.-B. (2024). Reinforcement learning of an interpretable fuzzy system through a neural fuzzy actor-critic framework for mobile robot control. *IEEE Transactions on Fuzzy Systems*, 32(6), 3655–3668.
- **取得狀態**：未取得全文（僅依公開摘要整理）。
- **研究問題**：如何在強化學習控制（如行動機器人未知環境循牆控制）中，同時維持高學習效率與控制器規則的語言可解釋性（linguistic interpretability），避免傳統深度強化學習的黑盒子問題。
- **方法**：提出 RLIFS-NFAC 框架，以神經模糊行動者（Neural Fuzzy Actor）結合線上分群與參數學習自動生成模糊規則，並在目標函數中同時納入控制效能與可解釋性約束，再進行模擬到實體（sim-to-real）遷移驗證。
- **評估指標**：公開摘要提及學習效率、控制任務表現與產出之人類可讀規則（如 If-Then 規則），具體數值指標未取得全文。
- **與本研究的關係**：展現「可被人類閱讀與審查的 If-Then 決策規則」如何與自動調參／學習機制結合，和本研究期望以清晰門檻規則進行保護切換的設計理念一致。
- **可借用之處**：未來若需讓三段式保護切換的門檻或降載比例隨工況自適應調整，可借用其「在學習過程中保留人類可讀規則結構」的思路，取代完全不可解釋的黑盒子策略網路。

---

## 6. Siao, Y.-L., & Juang, C.-F. (2026)
- **書目**：Siao, Y.-L., & Juang, C.-F. (2026). Torque estimation for cordless oil-pulse tools using a fuzzy neural network. *International Journal of Fuzzy Systems*.
- **取得狀態**：未取得全文（僅依公開摘要與公開書目介紹整理）。
- **研究問題**：無線油壓脈衝扳手在工業鎖附現場缺乏即時扭力回授，且機構磨耗與電池供電波動會影響扭力穩定性。
- **方法**：在微控制器（MCU）上部署模糊類神經網路（Fuzzy Neural Network / Fuzzy-Neural Petri Network）架構，利用馬達動態與脈衝特徵等內部運作訊號即時估測鎖附扭力，並減緩零件磨耗與電源波動帶來的誤差。
- **評估指標**：公開摘要未列出具體扭力估測誤差數值（未取得全文）。
- **與本研究的關係**：工程思維高度契合——皆在不額外加裝昂貴外部感測器的前提下，利用設備內部馬達驅動訊號於控制器端推論負載／狀態異常，並面對設備磨耗與供電／負載波動。
- **可借用之處**：參考其從內部電氣與動態脈衝特徵推估負載狀態的作法，作為後續從單純電流殘差擴展到結合操作週期特徵時的設計方向。
