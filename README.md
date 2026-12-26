# PM2.5 空氣品質預測

用環境部板橋站 2023–2025 年的逐小時資料，以過去 24 小時的空氣品質與氣象觀測預測未來 1–6 小時的 PM2.5，並比較 MLP、LSTM、GRU。

**線上展示：<https://pm25.muisnow.dev>** · [資料集](https://huggingface.co/datasets/pollutepredictiontw/pm25-dataset) · [模型權重](https://huggingface.co/pollutepredictiontw/pm25-models)

## 結果

測試集 1–6 小時平均，RMSE 與 MAE 單位為 μg/m³：

| 模型 | RMSE | MAE | R² | 參數量 |
|---|---:|---:|---:|---:|
| Persistence（未來等於現在） | 4.561 | 3.289 | 0.513 | – |
| MLP | 4.059 | 2.995 | 0.616 | 17,350 |
| LSTM | 3.982 | 2.917 | 0.631 | 205,062 |
| **GRU** | **3.977** | **2.888** | **0.632** | 10,854 |

![各預測時距的測試集 RMSE](results/figures/compare_all.png)

各時距的數值見 [compare_all.md](results/figures/compare_all.md)，所有實驗紀錄在 [results.csv](results/results.csv)。

## 組員

| 組員 | 分工 |
|---|---|
| [000hen](https://github.com/000hen) | 專案架構、資料清洗與上傳、結果審查、介面製作、部署、repo 管理、專題構想 |
| [YSW0630](https://github.com/YSW0630) | GRU 模型設計、專題構想 |
| [411342052](https://github.com/411342052) | MLP 模型設計、專題構想 |
| [Yuuri0906](https://github.com/Yuuri0906) | LSTM 模型設計、專題構想 |

## 快速開始

需要 Python 3.12 與 [`uv`](https://docs.astral.sh/uv/)。

```bash
uv sync
uv run pytest
uv run python -m src.hub pull-data
uv run python -m src.hub pull-model gru    # 或 mlp、lstm
```

## 實驗

所有模型共用同一個入口，未指定的超參數使用 [`src/config.py`](src/config.py) 的最終設定：

```bash
uv run python -m src train    --model lstm --split val    # 訓練並記錄驗證集結果
uv run python -m src train    --model lstm --split test   # 最終測試，權重存到 models/lstm/
uv run python -m src tune     --model mlp                 # 調參，只看驗證集
uv run python -m src window   --model mlp                 # 比較 W = 6 / 12 / 24
uv run python -m src ablation --model gru                 # 特徵消融，三個種子
uv run python -m src benchmark                            # LSTM 與 GRU 計時
uv run python -m src plots                                # 重產比較表與圖
```

加上 `--fake` 可用假資料測試流程，不寫入 `results.csv`。其他參數見 `uv run python -m src train --help`。

## 從原始資料重建

一般情況用 `pull-data` 即可。若要重新下載，先在[環境部環境資料開放平臺](https://data.moenv.gov.tw/)申請 API key 並設為環境變數 `MOENV_API_KEY`：

```bash
uv run python -m src.download download --start 2023-01 --end 2025-12
uv run python -m src.preprocess all --site 板橋 --start-time "2023-01-01 00:00:00" --end-time "2025-12-31 23:00:00"
# 古亭、忠明各執行一次上一行
uv run python -m src.preprocess export-splits --sites 板橋 古亭 忠明
```

## 即時預測網頁

[`ui/`](ui/) 是 Cloudflare Python Worker，每小時抓取環境部與中央氣象署的即時資料，以三個模型推論後存入 KV。首次部署後需累積 24 小時的觀測才會開始預測。

```bash
uv run python -m src export     # 產生 ui/src/models.npz
cd ui                           # 建立 .dev.vars，填入 MOENV_API_KEY 與 CWA_API_KEY
uv run pywrangler dev           # 排程不會自動觸發，需開啟 /cdn-cgi/local/scheduled
uv run pywrangler deploy --secrets-file .dev.vars
```

Windows 上若專案與使用者資料夾在不同磁碟機，先讓 uv 使用專案所在的磁碟機：

```powershell
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv\python"; $env:UV_CACHE_DIR = "$PWD\.uv\cache"
```

## 開發規範

實驗約定、目錄結構、commit 格式與 AI 使用規則見 [AGENTS.md](AGENTS.md)。
