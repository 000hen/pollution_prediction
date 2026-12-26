# 報告草稿：GRU、模型比較與特徵消融（#16–#19）

> 供 #20 併入根目錄 `report.md` 的「方法」「實驗設計與結果」「討論與限制」，以及結尾的貢獻和 AI 使用聲明。

## 方法

### GRU 與多步殘差預測

輸入為板橋站過去 $W=24$ 小時的空氣品質與氣象資料，完整特徵組有 $F=11$ 欄。令 $x_t$ 為第 $t$ 小時的輸入，$h_t$ 為單層 GRU 的隱藏狀態。本研究採用 Cho 等人提出的閘控循環單元，更新式依 PyTorch `nn.GRU` 的實作撰寫。$\sigma$ 為 sigmoid，$\odot$ 為逐元素乘積。[Cho 等人，2014](https://aclanthology.org/D14-1179/) · [PyTorch `nn.GRU`](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html)

$$
\begin{aligned}
r_t &= \sigma(W_r x_t+b_r+U_r h_{t-1}+c_r),\\
z_t &= \sigma(W_z x_t+b_z+U_z h_{t-1}+c_z),\\
\tilde h_t &= \tanh\!\left(W_n x_t+b_n+r_t\odot(U_nh_{t-1}+c_n)\right),\\
h_t &= z_t\odot h_{t-1}+(1-z_t)\odot\tilde h_t.
\end{aligned}
$$

重置閘 $r_t$ 控制舊狀態對候選狀態的影響，更新閘 $z_t$ 控制最後保留多少舊狀態。兩層 GRU 堆疊後，取最上層最後一個時間步的 $h_W^{(2)}$，經線性層同時預測未來六小時。令 $p_W$ 為最後一小時標準化後的 PM2.5，則

$$
\hat y_k=p_W+(Vh_W^{(2)}+b)_k,\qquad k=1,\ldots,6.
$$

線性層學習六個相對當前 PM2.5 的變化量。這與 LSTM 採用的輸出方式一致。最終 GRU 每層有 $H=32$ 個隱藏單元，參數量為 $3H(F+H+2)+3H(2H+2)+6(H+1)=10{,}854$。[模型實作](../src/models/gru.py)

### 訓練與評估

資料取自環境部 AQX_P_15，使用板橋站 2023–2025 年資料，先依時間切成訓練、驗證與測試集（70／15／15），再各自建立滑動視窗，跳過含長缺口的視窗。最終 $W=24$ 時三個切分分別有 16,933、3,602、3,615 筆樣本。`StandardScaler` 只在訓練集擬合。批次按時間排序，使用 Adam 最小化標準化尺度上的 MSE：

$$
\mathcal{L}(\theta)=\frac{1}{6N}\sum_{i=1}^{N}\sum_{k=1}^{6}(\hat y_{i,k}-y_{i,k})^2.
$$

最終模型兩層之間使用 dropout $p=0.2$，損失中無額外 L2 懲罰。每組最多訓練 15 個 epochs，若驗證 MSE 連續 5 個 epochs 未改善即停止，並還原驗證 MSE 最低的權重。超參數組合依驗證集六個時距的平均 RMSE 選擇。計算 MAE、RMSE 和 $R^2$ 前，先將預測和目標反標準化回 μg/m³。[共用訓練流程](../src/training.py) · [評估程式](../src/evaluate.py)

## 實驗設計與結果

### GRU 調參（#16）

固定殘差預測和種子 42。第一階段固定學習率 0.001、批次大小 64，比較 1 或 2 層、隱藏維度 32、64、128。雙層模型比較 dropout 0 與 0.2，共九組。第二階段固定入選架構，再比較學習率 0.001、0.0003 與批次大小 64、128。扣除重疊設定，合計評估 12 組。最終採兩層、隱藏維度 32、dropout 0.2、學習率 0.001、批次大小 64。驗證集平均 RMSE 為 **5.3069 μg/m³**，正式測試採第 5 個 epoch 的最佳權重。[最佳設定與各時距結果](https://github.com/000hen/pollution_prediction/issues/16#issuecomment-7862639746)

### 四模型比較（#17、#19）

四個模型以同一測試集與 24 小時輸入視窗比較。Persistence 的預測值等於最近一小時的 PM2.5，其驗證平均 RMSE 在 baseline 候選中最低。表中列出六個預測時距的平均指標。[1–6 小時完整結果](../results/figures/compare_all.md)

| 模型 | MAE（μg/m³） | RMSE（μg/m³） | $R^2$ |
|---|---:|---:|---:|
| Persistence | 3.2890 | 4.5613 | 0.5130 |
| MLP | 2.9946 | 4.0591 | 0.6161 |
| LSTM | 2.9172 | 3.9824 | 0.6310 |
| GRU | 2.8875 | **3.9765** | 0.6320 |

GRU 的平均 RMSE 比 Persistence 低約 12.8%，與 LSTM 相差僅 0.0059 μg/m³。GRU 在五個時距的 RMSE 略低於 LSTM，唯獨第 5 小時略高。GRU 有 10,854 個參數，約為 LSTM 的 5.3%。在同一台 CPU、兩個執行緒的單次計時中，GRU 訓練與驗證耗時 41.51 秒（10 個 epochs），LSTM 耗時 121.66 秒（13 個 epochs）。[各時距表與計時條件](../results/figures/compare_lstm_gru.md)

![四模型各預測時距的測試 RMSE](../results/figures/compare_all.png)

1h 與 6h 折線圖使用板橋站同一段 168 小時的目標時間（2025-08-05 04:00 至 08-12 03:00，台灣時間）。6h 的預測較難貼近短期波峰。完整測試集的 GRU 散佈圖也顯示，高濃度時的低估在 6h 預測更明顯。[1h 折線圖](../results/figures/compare_all_forecast_1h.png) · [6h 折線圖](../results/figures/compare_all_forecast_6h.png) · [GRU 散佈圖](../results/figures/compare_all_scatter.png)

### 特徵消融（#18）

沿用 #16 的 GRU 設定，固定資料切分、有效視窗與訓練條件，只改輸入特徵。六組各用種子 42、43、44 從頭訓練，共 18 次。對特徵組 $g$，先和同一種子的全特徵組配對，再取平均。正的 $\Delta_g$ 表示移除特徵後誤差增加。

$$
\Delta_g=\frac{1}{3}\sum_{s\in\{42,43,44\}}
\left(\mathrm{RMSE}_{g,s}-\mathrm{RMSE}_{\mathrm{all},s}\right).
$$

| 特徵組 | 三種子平均測試 RMSE（μg/m³） | 相對全特徵 ΔRMSE（μg/m³） |
|---|---:|---:|
| 全特徵 | 3.9774 | 0.0000 |
| 僅 PM2.5 歷史 | 4.1973 | +0.2199 |
| 移除風速與風向 | 3.9721 | −0.0053 |
| 移除濕度 | 3.9875 | +0.0101 |
| 移除溫度 | 3.9805 | +0.0032 |
| 移除其他污染物 | 4.1153 | +0.1380 |

三個種子都顯示，只保留 PM2.5 或移除其他污染物會增加 RMSE。逐組移除時，其他污染物（PM10、O3、NO2、CO、SO2）的影響最大。移除溫度的平均變化最接近零，移除風、濕度的平均變化也小，且三組的變化方向都隨種子而異。下圖的誤差線表示三個配對差的樣本標準差。[各種子的結果表](https://github.com/000hen/pollution_prediction/blob/829c93577dd10efdb5f3024cc7c08d6accf705bb/results/figures/ablation_gru.md) · [Issue #18 結論](https://github.com/000hen/pollution_prediction/issues/18#issuecomment-7919380091)

![各特徵組相對全特徵的平均測試 RMSE 變化](https://raw.githubusercontent.com/000hen/pollution_prediction/829c93577dd10efdb5f3024cc7c08d6accf705bb/results/figures/ablation_gru.png)

## 討論與限制

- GRU 與 LSTM 的正式測試各用一個種子，觀察到的差距很小。閘控架構、隱藏維度、批次大小、驗證方式與實際執行的 epochs 都可能影響計時，結論限於這兩組設定。
- 特徵消融衡量的是各組輸入對此 GRU 預測任務的增量價值。其他污染物是一起移除的，這項實驗無法分辨單一污染物的貢獻，也無法據此推論污染物對 PM2.5 的因果效應。
- 資料只來自板橋站，測試期間為 2025 年下半年的一段資料，高濃度樣本少。其他測站、完整四季和更極端的污染事件仍需另外驗證。[高濃度樣本的檢查](https://github.com/000hen/pollution_prediction/issues/19#issuecomment-7899246173)

## 貢獻（#20 彙整用）

YSW0630（Pacfrog）負責 GRU 模型、調參與正式評估（#16），GRU 與 LSTM 比較和同機計時（#17），三種子特徵消融（#18），以及四模型指標與預測圖表整合（#19）。

## AI 使用聲明與引用（#20 彙整用）

使用 OpenAI Codex（GPT-6）協助撰寫 GRU 與產圖程式、執行訓練與驗證、整理結果並起草本段。對應提交的 `AI-*` 欄位記錄提示與用途，`Human-Judgment` 記錄由人確認的程式行為、實驗數值與圖表。GRU 的架構來源為 [Cho 等人（2014）](https://aclanthology.org/D14-1179/)，公式依本專題使用的 [PyTorch `nn.GRU`](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html)。
