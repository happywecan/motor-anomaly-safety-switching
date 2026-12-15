# exp011 (e) 0.3–1.0 s 嚴重故障漏報診斷（verify 1000–1099，100 回合）

採用 `results/exp010/results.csv` (0.3–1.0 s) 典型參數：`static_tuned (thr=3.50)`、`blackbox (bb_pct=95)`、`blackbox_hyst (bb_pct=90, c=40)`、`two_stage (pct=99.5, c=10)`、`three_stage (pct=90, c=40)`；基線使用 `verify` 區段 `1000–1029`。

| 策略 | 漏報數 / 100 | 對照全NORMAL期限內觸發I_hard數 | 漏報中對照可觸發I_hard | 漏報中onset前曾誤停機 | 漏報中onset剛重啟(<=0.2s) | 漏報中電流峰值<=8.5A | 符合假說解釋數 |
|---|---|---|---|---|---|---|---|
| static_tuned | 0 (0.0%) | 100/100 | 0 | 0 | 0 | 0 | 0 |
| blackbox | 9 (9.0%) | 100/100 | 9 | 9 | 9 | 9 | 9 |
| blackbox_hyst | 3 (3.0%) | 100/100 | 3 | 3 | 3 | 3 | 3 |
| two_stage | 2 (2.0%) | 100/100 | 2 | 2 | 2 | 2 | 2 |
| three_stage | 0 (0.0%) | 100/100 | 0 | 0 | 0 | 0 | 0 |

**自動判定**：假說成立：blackbox 共漏報 9 次，其中 9 次同時滿足「對照全 NORMAL 可在期限內觸發 8.5 A、onset 時剛重啟或仍低速、且實測 0.1 s 內峰值未超過 8.5 A」。
