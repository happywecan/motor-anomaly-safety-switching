# exp008 Paderborn 雙相去載波 WPD 與物理邊帶跨軸承檢驗（seed=0, quick=False）

- 檔案數：480（總視窗數 37038：健康 12338、損壞 24700）
- 健康軸承（共 2 顆）：K001, K002
- 損壞軸承（共 4 顆）：KA04, KA15, KI04, KI16
- 注意：健康軸承僅 2 顆，LOBO 留出 1 顆健康軸承時，訓練集僅餘 1 顆健康軸承，健康個體變異估計與統計檢定力皆有限。

## 1. 嚴格跨軸承（LOBO）與跨軸承×工況（LOBO×LOCO）核心結果

| 協議 | 正規化 | 特徵組 | 模型 | 視窗 BalAcc | 視窗 Healthy Rec | 視窗 Faulty Rec | 視窗 ROC AUC | 檔案 BalAcc | 檔案 Healthy Rec | 檔案 Faulty Rec |
|---|---|---|---|---|---|---|---|---|---|---|
| LOBO | raw | B0 | Thresh_Q95 | 0.359 | 0.599 | 0.119 | 0.311 | 0.344 | 0.569 | 0.119 |
| LOBO | raw | B0 | Thresh_BalAcc | 0.374 | 0.153 | 0.594 | 0.311 | 0.370 | 0.106 | 0.634 |
| LOBO | raw | B0 | LogReg_L2 | 0.391 | 0.388 | 0.394 | 0.313 | 0.348 | 0.306 | 0.391 |
| LOBO | raw | B0 | RandomForest | 0.344 | 0.069 | 0.618 | 0.254 | 0.367 | 0.037 | 0.697 |
| LOBO | raw | F1 | Thresh_Q95 | 0.328 | 0.618 | 0.039 | 0.549 | 0.350 | 0.650 | 0.050 |
| LOBO | raw | F1 | Thresh_BalAcc | 0.278 | 0.447 | 0.109 | 0.549 | 0.256 | 0.425 | 0.087 |
| LOBO | raw | F1 | LogReg_L2 | 0.244 | 0.000 | 0.487 | 0.005 | 0.245 | 0.000 | 0.491 |
| LOBO | raw | F1 | RandomForest | 0.609 | 0.382 | 0.836 | 0.750 | 0.569 | 0.319 | 0.819 |
| LOBO | raw | F2 | Thresh_Q95 | 0.442 | 0.808 | 0.076 | 0.490 | 0.375 | 0.750 | 0.000 |
| LOBO | raw | F2 | Thresh_BalAcc | 0.547 | 0.397 | 0.697 | 0.490 | 0.470 | 0.225 | 0.716 |
| LOBO | raw | F2 | LogReg_L2 | 0.343 | 0.217 | 0.470 | 0.245 | 0.275 | 0.037 | 0.512 |
| LOBO | raw | F2 | RandomForest | 0.315 | 0.293 | 0.337 | 0.257 | 0.183 | 0.025 | 0.341 |
| LOBO | raw | F1+F2 | Thresh_Q95 | 0.328 | 0.618 | 0.039 | 0.549 | 0.350 | 0.650 | 0.050 |
| LOBO | raw | F1+F2 | Thresh_BalAcc | 0.278 | 0.447 | 0.109 | 0.549 | 0.256 | 0.425 | 0.087 |
| LOBO | raw | F1+F2 | LogReg_L2 | 0.224 | 0.001 | 0.447 | 0.008 | 0.216 | 0.000 | 0.431 |
| LOBO | raw | F1+F2 | RandomForest | 0.590 | 0.369 | 0.810 | 0.688 | 0.558 | 0.319 | 0.797 |
| LOBO | cond_norm | B0 | Thresh_Q95 | 0.350 | 0.225 | 0.475 | 0.214 | 0.331 | 0.188 | 0.475 |
| LOBO | cond_norm | B0 | Thresh_BalAcc | 0.306 | 0.149 | 0.464 | 0.214 | 0.289 | 0.106 | 0.472 |
| LOBO | cond_norm | B0 | LogReg_L2 | 0.376 | 0.135 | 0.618 | 0.209 | 0.345 | 0.069 | 0.622 |
| LOBO | cond_norm | B0 | RandomForest | 0.361 | 0.041 | 0.682 | 0.139 | 0.348 | 0.037 | 0.659 |
| LOBO | cond_norm | F1 | Thresh_Q95 | 0.194 | 0.369 | 0.018 | 0.066 | 0.159 | 0.319 | 0.000 |
| LOBO | cond_norm | F1 | Thresh_BalAcc | 0.160 | 0.238 | 0.081 | 0.066 | 0.131 | 0.194 | 0.069 |
| LOBO | cond_norm | F1 | LogReg_L2 | 0.212 | 0.000 | 0.424 | 0.003 | 0.203 | 0.000 | 0.406 |
| LOBO | cond_norm | F1 | RandomForest | 0.584 | 0.238 | 0.929 | 0.869 | 0.536 | 0.113 | 0.959 |
| LOBO | cond_norm | F2 | Thresh_Q95 | 0.419 | 0.725 | 0.113 | 0.445 | 0.431 | 0.856 | 0.006 |
| LOBO | cond_norm | F2 | Thresh_BalAcc | 0.544 | 0.657 | 0.430 | 0.445 | 0.564 | 0.800 | 0.328 |
| LOBO | cond_norm | F2 | LogReg_L2 | 0.320 | 0.261 | 0.379 | 0.229 | 0.208 | 0.100 | 0.316 |
| LOBO | cond_norm | F2 | RandomForest | 0.383 | 0.401 | 0.366 | 0.313 | 0.273 | 0.062 | 0.484 |
| LOBO | cond_norm | F1+F2 | Thresh_Q95 | 0.194 | 0.369 | 0.018 | 0.066 | 0.159 | 0.319 | 0.000 |
| LOBO | cond_norm | F1+F2 | Thresh_BalAcc | 0.160 | 0.238 | 0.081 | 0.066 | 0.131 | 0.194 | 0.069 |
| LOBO | cond_norm | F1+F2 | LogReg_L2 | 0.201 | 0.000 | 0.402 | 0.004 | 0.183 | 0.000 | 0.366 |
| LOBO | cond_norm | F1+F2 | RandomForest | 0.567 | 0.208 | 0.925 | 0.831 | 0.534 | 0.113 | 0.956 |
| LOBO_LOCO | raw | B0 | Thresh_Q95 | 0.395 | 0.599 | 0.191 | 0.324 | 0.378 | 0.569 | 0.188 |
| LOBO_LOCO | raw | B0 | Thresh_BalAcc | 0.483 | 0.409 | 0.558 | 0.324 | 0.463 | 0.344 | 0.581 |
| LOBO_LOCO | raw | B0 | LogReg_L2 | 0.410 | 0.354 | 0.465 | 0.283 | 0.388 | 0.306 | 0.469 |
| LOBO_LOCO | raw | B0 | RandomForest | 0.464 | 0.258 | 0.670 | 0.301 | 0.488 | 0.269 | 0.706 |
| LOBO_LOCO | raw | F1 | Thresh_Q95 | 0.173 | 0.155 | 0.191 | 0.320 | 0.158 | 0.125 | 0.191 |
| LOBO_LOCO | raw | F1 | Thresh_BalAcc | 0.207 | 0.175 | 0.239 | 0.320 | 0.175 | 0.125 | 0.225 |
| LOBO_LOCO | raw | F1 | LogReg_L2 | 0.367 | 0.101 | 0.634 | 0.267 | 0.381 | 0.125 | 0.637 |
| LOBO_LOCO | raw | F1 | RandomForest | 0.516 | 0.230 | 0.802 | 0.628 | 0.483 | 0.150 | 0.816 |
| LOBO_LOCO | raw | F2 | Thresh_Q95 | 0.393 | 0.611 | 0.174 | 0.575 | 0.325 | 0.575 | 0.075 |
| LOBO_LOCO | raw | F2 | Thresh_BalAcc | 0.476 | 0.214 | 0.738 | 0.575 | 0.461 | 0.169 | 0.753 |
| LOBO_LOCO | raw | F2 | LogReg_L2 | 0.410 | 0.353 | 0.467 | 0.364 | 0.433 | 0.287 | 0.578 |
| LOBO_LOCO | raw | F2 | RandomForest | 0.378 | 0.379 | 0.377 | 0.356 | 0.258 | 0.150 | 0.366 |
| LOBO_LOCO | raw | F1+F2 | Thresh_Q95 | 0.173 | 0.155 | 0.191 | 0.320 | 0.158 | 0.125 | 0.191 |
| LOBO_LOCO | raw | F1+F2 | Thresh_BalAcc | 0.207 | 0.175 | 0.239 | 0.320 | 0.175 | 0.125 | 0.225 |
| LOBO_LOCO | raw | F1+F2 | LogReg_L2 | 0.327 | 0.000 | 0.654 | 0.224 | 0.336 | 0.000 | 0.672 |
| LOBO_LOCO | raw | F1+F2 | RandomForest | 0.508 | 0.248 | 0.767 | 0.541 | 0.483 | 0.188 | 0.778 |
| LOBO_LOCO | cond_norm | B0 | Thresh_Q95 | 0.395 | 0.599 | 0.190 | 0.323 | 0.377 | 0.562 | 0.191 |
| LOBO_LOCO | cond_norm | B0 | Thresh_BalAcc | 0.375 | 0.527 | 0.223 | 0.323 | 0.348 | 0.469 | 0.228 |
| LOBO_LOCO | cond_norm | B0 | LogReg_L2 | 0.385 | 0.504 | 0.266 | 0.471 | 0.355 | 0.450 | 0.259 |
| LOBO_LOCO | cond_norm | B0 | RandomForest | 0.520 | 0.587 | 0.453 | 0.548 | 0.533 | 0.637 | 0.428 |
| LOBO_LOCO | cond_norm | F1 | Thresh_Q95 | 0.354 | 0.636 | 0.072 | 0.197 | 0.344 | 0.625 | 0.062 |
| LOBO_LOCO | cond_norm | F1 | Thresh_BalAcc | 0.365 | 0.626 | 0.105 | 0.197 | 0.356 | 0.625 | 0.087 |
| LOBO_LOCO | cond_norm | F1 | LogReg_L2 | 0.350 | 0.174 | 0.526 | 0.314 | 0.345 | 0.144 | 0.547 |
| LOBO_LOCO | cond_norm | F1 | RandomForest | 0.553 | 0.573 | 0.534 | 0.552 | 0.581 | 0.625 | 0.537 |
| LOBO_LOCO | cond_norm | F2 | Thresh_Q95 | 0.419 | 0.774 | 0.064 | 0.421 | 0.406 | 0.750 | 0.062 |
| LOBO_LOCO | cond_norm | F2 | Thresh_BalAcc | 0.604 | 0.725 | 0.482 | 0.421 | 0.656 | 0.750 | 0.562 |
| LOBO_LOCO | cond_norm | F2 | LogReg_L2 | 0.580 | 0.457 | 0.704 | 0.482 | 0.653 | 0.500 | 0.806 |
| LOBO_LOCO | cond_norm | F2 | RandomForest | 0.560 | 0.712 | 0.408 | 0.619 | 0.542 | 0.688 | 0.397 |
| LOBO_LOCO | cond_norm | F1+F2 | Thresh_Q95 | 0.354 | 0.636 | 0.072 | 0.197 | 0.344 | 0.625 | 0.062 |
| LOBO_LOCO | cond_norm | F1+F2 | Thresh_BalAcc | 0.365 | 0.626 | 0.105 | 0.197 | 0.356 | 0.625 | 0.087 |
| LOBO_LOCO | cond_norm | F1+F2 | LogReg_L2 | 0.374 | 0.161 | 0.586 | 0.342 | 0.352 | 0.138 | 0.566 |
| LOBO_LOCO | cond_norm | F1+F2 | RandomForest | 0.561 | 0.587 | 0.535 | 0.548 | 0.578 | 0.625 | 0.531 |

## 1.5 個別軸承 LOBO OOF 召回率明細（LogReg_L2，檢視 2 顆健康軸承差異）

| 正規化 | 特徵組 | 軸承代號 | 真實標籤 | 視窗 Recall | 檔案 Recall |
|---|---|---|---|---|---|
| raw | B0 | K001 | 健康 (0) | 0.500 | 0.500 |
| raw | B0 | K002 | 健康 (0) | 0.276 | 0.113 |
| raw | B0 | KA04 | 損壞 (1) | 0.542 | 0.650 |
| raw | B0 | KA15 | 損壞 (1) | 0.372 | 0.338 |
| raw | B0 | KI04 | 損壞 (1) | 0.408 | 0.325 |
| raw | B0 | KI16 | 損壞 (1) | 0.255 | 0.250 |
| raw | F1 | K001 | 健康 (0) | 0.000 | 0.000 |
| raw | F1 | K002 | 健康 (0) | 0.000 | 0.000 |
| raw | F1 | KA04 | 損壞 (1) | 0.582 | 0.688 |
| raw | F1 | KA15 | 損壞 (1) | 0.371 | 0.312 |
| raw | F1 | KI04 | 損壞 (1) | 0.111 | 0.000 |
| raw | F1 | KI16 | 損壞 (1) | 0.881 | 0.963 |
| raw | F2 | K001 | 健康 (0) | 0.248 | 0.050 |
| raw | F2 | K002 | 健康 (0) | 0.187 | 0.025 |
| raw | F2 | KA04 | 損壞 (1) | 0.488 | 0.525 |
| raw | F2 | KA15 | 損壞 (1) | 0.562 | 0.825 |
| raw | F2 | KI04 | 損壞 (1) | 0.403 | 0.300 |
| raw | F2 | KI16 | 損壞 (1) | 0.426 | 0.400 |
| raw | F1+F2 | K001 | 健康 (0) | 0.000 | 0.000 |
| raw | F1+F2 | K002 | 健康 (0) | 0.002 | 0.000 |
| raw | F1+F2 | KA04 | 損壞 (1) | 0.405 | 0.463 |
| raw | F1+F2 | KA15 | 損壞 (1) | 0.334 | 0.263 |
| raw | F1+F2 | KI04 | 損壞 (1) | 0.127 | 0.000 |
| raw | F1+F2 | KI16 | 損壞 (1) | 0.916 | 1.000 |
| cond_norm | B0 | K001 | 健康 (0) | 0.000 | 0.000 |
| cond_norm | B0 | K002 | 健康 (0) | 0.269 | 0.138 |
| cond_norm | B0 | KA04 | 損壞 (1) | 0.970 | 0.975 |
| cond_norm | B0 | KA15 | 損壞 (1) | 0.049 | 0.037 |
| cond_norm | B0 | KI04 | 損壞 (1) | 0.463 | 0.475 |
| cond_norm | B0 | KI16 | 損壞 (1) | 0.988 | 1.000 |
| cond_norm | F1 | K001 | 健康 (0) | 0.000 | 0.000 |
| cond_norm | F1 | K002 | 健康 (0) | 0.000 | 0.000 |
| cond_norm | F1 | KA04 | 損壞 (1) | 0.568 | 0.625 |
| cond_norm | F1 | KA15 | 損壞 (1) | 0.089 | 0.000 |
| cond_norm | F1 | KI04 | 損壞 (1) | 0.048 | 0.000 |
| cond_norm | F1 | KI16 | 損壞 (1) | 0.988 | 1.000 |
| cond_norm | F2 | K001 | 健康 (0) | 0.282 | 0.200 |
| cond_norm | F2 | K002 | 健康 (0) | 0.239 | 0.000 |
| cond_norm | F2 | KA04 | 損壞 (1) | 0.196 | 0.013 |
| cond_norm | F2 | KA15 | 損壞 (1) | 0.509 | 0.600 |
| cond_norm | F2 | KI04 | 損壞 (1) | 0.387 | 0.250 |
| cond_norm | F2 | KI16 | 損壞 (1) | 0.425 | 0.400 |
| cond_norm | F1+F2 | K001 | 健康 (0) | 0.000 | 0.000 |
| cond_norm | F1+F2 | K002 | 健康 (0) | 0.000 | 0.000 |
| cond_norm | F1+F2 | KA04 | 損壞 (1) | 0.475 | 0.450 |
| cond_norm | F1+F2 | KA15 | 損壞 (1) | 0.100 | 0.013 |
| cond_norm | F1+F2 | KI04 | 損壞 (1) | 0.044 | 0.000 |
| cond_norm | F1+F2 | KI16 | 損壞 (1) | 0.985 | 1.000 |

## 2. 與現行基準 B0 之配對顯著性檢定

| 協議 | 正規化 | 模型 | 比較特徵組 | ΔBalAcc (vs B0) | McNemar p (視窗) | McNemar p (檔案) | Wilcoxon p (軸承×工況單元) |
|---|---|---|---|---|---|---|---|
| LOBO | raw | LogReg_L2 | F1 | -0.147 | 2.859e-81 | 0.2684 | 0.5672 |
| LOBO | raw | LogReg_L2 | F2 | -0.048 | 0.07527 | 0.8368 | 0.8225 |
| LOBO | raw | LogReg_L2 | F1+F2 | -0.167 | 6.508e-157 | 0.01313 | 0.5063 |
| LOBO | raw | RandomForest | F1 | +0.265 | 0 | 3.73e-10 | 0.0405 |
| LOBO | raw | RandomForest | F2 | -0.029 | 1.433e-230 | 3.673e-18 | 0.02755 |
| LOBO | raw | RandomForest | F1+F2 | +0.246 | 0 | 7.968e-09 | 0.06081 |
| LOBO | raw | Thresh_BalAcc | F1 | -0.096 | 0 | 3.259e-13 | 0.09638 |
| LOBO | raw | Thresh_BalAcc | F2 | +0.173 | 0 | 0.004006 | 0.3121 |
| LOBO | raw | Thresh_BalAcc | F1+F2 | -0.096 | 0 | 3.259e-13 | 0.09638 |
| LOBO | cond_norm | LogReg_L2 | F1 | -0.164 | 0 | 3.692e-22 | 0.005034 |
| LOBO | cond_norm | LogReg_L2 | F2 | -0.056 | 4.397e-220 | 1.971e-09 | 0.107 |
| LOBO | cond_norm | LogReg_L2 | F1+F2 | -0.175 | 0 | 4.847e-27 | 0.005056 |
| LOBO | cond_norm | RandomForest | F1 | +0.222 | 0 | 1.667e-21 | 0.006116 |
| LOBO | cond_norm | RandomForest | F2 | +0.022 | 9.823e-127 | 0.0005226 | 0.3845 |
| LOBO | cond_norm | RandomForest | F1+F2 | +0.206 | 0 | 2.938e-21 | 0.006116 |
| LOBO | cond_norm | Thresh_BalAcc | F1 | -0.146 | 0 | 8.082e-17 | 0.04352 |
| LOBO | cond_norm | Thresh_BalAcc | F2 | +0.237 | 1.591e-296 | 0.0003697 | 0.2354 |
| LOBO | cond_norm | Thresh_BalAcc | F1+F2 | -0.146 | 0 | 8.082e-17 | 0.04352 |
| LOBO_LOCO | raw | LogReg_L2 | F1 | -0.042 | 1.08e-14 | 0.1266 | 0.6233 |
| LOBO_LOCO | raw | LogReg_L2 | F2 | +0.000 | 0.8621 | 0.07139 | 0.8435 |
| LOBO_LOCO | raw | LogReg_L2 | F1+F2 | -0.083 | 0.02768 | 0.3205 | 0.9492 |
| LOBO_LOCO | raw | RandomForest | F1 | +0.052 | 1.645e-125 | 0.2714 | 0.5065 |
| LOBO_LOCO | raw | RandomForest | F2 | -0.086 | 0 | 6.04e-21 | 0.03276 |
| LOBO_LOCO | raw | RandomForest | F1+F2 | +0.044 | 4.076e-77 | 0.5001 | 0.6468 |
| LOBO_LOCO | raw | Thresh_BalAcc | F1 | -0.276 | 0 | 1.37e-24 | 0.01193 |
| LOBO_LOCO | raw | Thresh_BalAcc | F2 | -0.007 | 2.988e-45 | 0.1087 | 0.5292 |
| LOBO_LOCO | raw | Thresh_BalAcc | F1+F2 | -0.276 | 0 | 1.37e-24 | 0.01193 |
| LOBO_LOCO | cond_norm | LogReg_L2 | F1 | -0.035 | 1.534e-80 | 0.001935 | 0.6592 |
| LOBO_LOCO | cond_norm | LogReg_L2 | F2 | +0.195 | 0 | 2.692e-25 | 0.04364 |
| LOBO_LOCO | cond_norm | LogReg_L2 | F1+F2 | -0.011 | 1.952e-189 | 0.000572 | 0.4813 |
| LOBO_LOCO | cond_norm | RandomForest | F1 | +0.033 | 5.557e-51 | 0.01776 | 0.5053 |
| LOBO_LOCO | cond_norm | RandomForest | F2 | +0.040 | 0.002923 | 0.9504 | 0.9192 |
| LOBO_LOCO | cond_norm | RandomForest | F1+F2 | +0.041 | 6.35e-64 | 0.02467 | 0.5052 |
| LOBO_LOCO | cond_norm | Thresh_BalAcc | F1 | -0.010 | 3.146e-47 | 0.1565 | 0.6509 |
| LOBO_LOCO | cond_norm | Thresh_BalAcc | F2 | +0.229 | 0 | 2.567e-18 | 0.04306 |
| LOBO_LOCO | cond_norm | Thresh_BalAcc | F1+F2 | -0.010 | 3.146e-47 | 0.1565 | 0.6509 |

## 3. 健康軸承 Bearing-ID 線性探針稽核（跨工況 LOCO，越接近隨機 0.50 越好）

| 正規化 | 特徵組 | 隨機基準 | 視窗 ID BalAcc | 檔案 ID BalAcc |
|---|---|---|---|---|
| raw | B0 | 0.50 | 0.690 | 0.775 |
| raw | F1 | 0.50 | 0.874 | 0.875 |
| raw | F2 | 0.50 | 0.611 | 0.669 |
| raw | F1+F2 | 0.50 | 0.803 | 0.775 |
| cond_norm | B0 | 0.50 | 0.499 | 0.500 |
| cond_norm | F1 | 0.50 | 0.844 | 0.875 |
| cond_norm | F2 | 0.50 | 0.575 | 0.506 |
| cond_norm | F1+F2 | 0.50 | 0.803 | 0.869 |

## 4. 單一 0.2 s 視窗（12,800 點）CPU 推論延遲

| 特徵組 | 平均耗時 (ms) | P95 耗時 (ms) | 是否小於 20 ms |
|---|---|---|---|
| B0 | 0.21 | 0.26 | 是 |
| F1 | 4.38 | 4.75 | 是 |
| F2 | 1.33 | 1.49 | 是 |
| F1+F2 | 5.71 | 6.14 | 是 |

## 5. 事先失敗判定檢查（Failure Criteria）

- **LOBO 最佳 F1/F1+F2 組合**：`F1` + `RandomForest`（raw）-> BalAcc=0.609、Healthy Recall=0.382（同設定 B0 BalAcc=0.344）
- **失敗判定 1（LOBO BalAcc < 0.70 或 Healthy Recall < 0.75）**：觸發失敗
- **失敗判定 2（相對 B0 增益 < 0.05 且配對檢定未達顯著）**：通過
- **失敗判定 3（單視窗計算耗時 > 20 ms）**：通過（最大平均 5.71 ms）

圖表：`results/exp008\lobo_comparison.png`、`results/exp008\bearing_id_probe.png`、`results/exp008\feature_auc_top.png`
