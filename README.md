# PM2.5 空氣品質預測專題（pollution_prediction）

使用環境部「空氣品質監測小時值」（AQX_P_15）歷史資料，預測未來 1–6 小時 PM2.5 濃度，比較 Baseline、MLP、LSTM、GRU 的表現，並分析氣象與其他污染物等特徵的影響及輸入視窗長度差異。

---

## 實驗約定（Issue #1 & #22）

所有成員與模型皆須遵守以下約定，以確保結果可公平比較與重現：

### 1. 資料與特徵
- **資料來源**：環境部資料平台 [AQX_P_15 空氣品質監測小時值](https://data.moenv.gov.tw/en/dataset/detail/AQX_P_15)
- **站點與期間**：
  - 選用 **1 個**污染物與氣象測項齊全的代表性一般測站（候選：板橋 / 古亭 / 忠明，於 Issue #3 依資料實際完整度最終確認）。
  - 期間取 **完整 3 年**（例如 `2022-01-01` ~ `2024-12-31`，依 AQX_P_15 最新完整年度調整）。
- **輸入特徵**（原始 10 項，前處理後共 **11 欄**）：
  - 污染物（6）：`PM2.5`、`PM10`、`O3`、`NO2`、`CO`、`SO2`
  - 氣象（4 → 5）：`AMB_TEMP`（溫度）、`RH`（相對濕度）、`WIND_SPEED`（風速）、`WIND_DIREC`（風向，前處理轉為 `WIND_SIN`、`WIND_COS` 兩欄）
- **預測目標**：未來 **1–6 小時 `PM2.5`**（一次輸出 6 個值，形狀 `[樣本數, 6]`，單位 `μg/m³`）。
- **預設輸入視窗**：調參與消融實驗基準統一使用 **`W = 24`** 小時；視窗比較實驗（Issue #8）另外測試 `W = 6 / 12 / 24`。

### 2. 切分、正規化與隨機種子
- **時間切分**：嚴格依時間先後切分為 **Train 70% / Val 15% / Test 15%**。
  - **不可隨機打散**，避免資料洩漏。
  - 須先切分時間序列再各自建立滑動視窗，**視窗不可跨越切分點**。
- **正規化**：使用 `StandardScaler`，**只在 `train` 上 `fit`**，再套用到 `val` 與 `test`。預測結果須先**反正規化回 `μg/m³`** 後再計算評估指標。
- **隨機種子**：預設固定 **`42`**（消融實驗 Issue #18 需跑 3 個不同種子時統一使用 **`42, 43, 44`**）。

### 3. 評估指標與結果紀錄
- **評估指標**：**MAE、RMSE、R²**，對 **1–6 小時每個 horizon 分開計算**，並另附 6 個 horizon 的算術平均（`avg`）。
- **共用評估程式**：所有模型一律呼叫 [`src/evaluate.py`](src/evaluate.py) 進行評估與寫檔。
- **結果紀錄格式**：統一附加至 `results/results.csv`，欄位如下：
  ```text
  model,window,features,horizon,mae,rmse,r2,note
  ```
  - 每次評估寫入 **7 列**（`horizon` 分別為 `1`、`2`、`3`、`4`、`5`、`6`、`avg`）。
  - `model` 命名：`persistence`、`moving_avg`、`mlp`、`lstm`、`gru`。
  - `features` 命名：`all`、`pm25_only`、`no_wind`、`no_rh`、`no_temp`、`no_other_pollutants`。
  - `note` 欄位：記錄超參數、種子與切分（請使用分號 `;` 分隔，例如 `seed=42;layers=2;hidden=64;split=test`）。
- **調參原則**：超參數調整一律只看 `val` 集選最佳，選定後才在 `test` 集執行最終評估。
- **統一模型介面（[`src/models/base.py`](src/models/base.py)）**：
  - 所有模型輸入 `X` 統一為 `[N, W, F]`（`float32`）、輸出 `y_pred` 統一為 `[N, 6]`（`float32`）；MLP 於 `forward()` 內自行攤平。
  - Baseline 繼承 `BaseForecaster`；MLP、LSTM、GRU 繼承 `BaseTorchModel`，統一透過 `save()` / `load()` 讀寫 `models/<name>/weights.pt` 與 `config.json`，並以 `count_parameters()` 統計參數量。

### 4. 資料夾結構
```text
pollution_prediction/
├── data/                    # 資料集（存於 Hugging Face，不進 git）
│   ├── raw/                 # 原始月檔
│   └── processed/           # 逐小時寬表、清洗後資料與 scaler.pkl
├── models/                  # 最佳模型權重與 config.json（存於 Hugging Face，不進 git）
│   ├── mlp/
│   ├── lstm/
│   └── gru/
├── src/
│   ├── __main__.py          # 所有實驗的唯一入口：python -m src <指令> --model <名稱>（Issue #36）
│   ├── config.py            # 各模型最終設定、調參範圍與輸出路徑
│   ├── download.py          # 下載與檢查 AQX_P_15 原始月檔（Issue #3）
│   ├── preprocess.py        # 逐小時寬表與異常／缺值清洗（Issue #4、#5）
│   ├── dataset.py           # 滑動視窗、時間切分與正規化載入器（Issue #6）
│   ├── training.py          # 所有模型共用的訓練迴圈
│   ├── experiments.py       # train / tune / window / ablation / benchmark
│   ├── plots.py             # 比較表與圖表
│   ├── evaluate.py          # 共用評估、結果紀錄與讀取（Issue #2）
│   ├── hub.py               # Hugging Face 資料與模型同步（Issue #23）
│   └── models/              # 各模型程式（baseline / mlp / lstm / gru），MODELS 依名稱取模型
├── results/
│   ├── results.csv          # 所有實驗結果總表
│   ├── figures/             # <實驗>_<模型>.png 與同名 .md 表格
│   └── checkpoints/         # <模型>/<run>/ 暫存權重（不進 git）
├── ui/                      # 即時預測網頁（Cloudflare Worker）
├── tests/                   # 單元測試
├── AGENTS.md                # AI Agent 與開發規範
└── README.md
```

### 5. Hugging Face 資料集與模型同步（Issue #23）
資料集與模型權重存放在團隊的 Hugging Face organization（先設為 Private，繳交時與 GitHub repo 一起改為 Public）；git repo 只保留程式碼、`results/results.csv`、圖表與報告。所有 HF 操作一律透過 [`src/hub.py`](src/hub.py)：

1. **登入 Hugging Face**（擇一，**切勿將 token commit 進 git**）：
   ```bash
   uv run hf auth login
   # 或設定環境變數 HF_TOKEN
   ```
2. **下載資料與模型**（若本機已有檔案會直接使用本機版本）：
   ```bash
   uv run python -m src.hub pull-data
   uv run python -m src.hub pull-model mlp
   uv run python -m src.hub pull-model lstm
   uv run python -m src.hub pull-model gru
   ```
3. **上傳資料與模型**（請寫清楚 commit 訊息）：
   ```bash
   uv run python -m src.hub push-data -m "upload cleaned dataset"
   uv run python -m src.hub push-model lstm -m "upload best lstm weights and config"
   ```
> 注意：建立 HF organization 與 repo 後，請將 [`src/hub.py`](src/hub.py) 中的 `DATASET_REPO` 與 `MODEL_REPO` 裡的 `<org>` 換成實際 organization 名稱。

### 6. 課程繳交、Commit 與 AI 使用規則（Issue #22）
- 課程規範來源：[專題規則](https://ndhuccc.github.io/idl-2026-fall/projects/)、[生成式 AI 政策與 commit 格式](https://ndhuccc.github.io/idl-2026-fall/syllabus/)。
- **Commit 貢獻**：每位成員皆須有可追溯的多次小量 commit，不可在截止前一次大量提交，且須能口頭說明自己每個 commit 的內容。
- **AI 輔助 Commit 格式**：凡有 AI 協助之 commit，訊息必須附上以下四個欄位（若由 AI agent 代為提交，須先由組員確認完整訊息）：
  ```text
  <type>: <簡短描述>

  AI-Tool: <AI 工具與模型名稱>
  AI-Prompt: "<簡述提示內容>"
  AI-Reason: <使用 AI 的原因>
  Human-Judgment: <人類自行檢查、驗證或修改的判斷>
  ```
- **繳交項目**（無現場發表）：
  1. **影片**（8–12 分鐘，YouTube 設為不公開，連結交至 e 學苑）。
  2. **書面報告** `report.md`（含問題動機、相關研究、方法與數學符號、實驗設計與結果、討論與限制、成員貢獻，以及結尾「AI 使用聲明與引用」）。
  3. **Repo 公開**：繳交截止時本 repo 必須為 **Public**。

---

## 快速開始

本專案使用 Python 3.12 與 [`uv`](https://docs.astral.sh/uv/) 管理環境：

```bash
# 安裝依賴
uv sync

# 執行單元測試
uv run pytest
```

### 資料管線（Issue #3 – #6）

1. **下載原始月檔（Issue #3）**：
   先於[環境部環境資料開放平臺](https://data.moenv.gov.tw/)註冊取得 `api_key`，設定環境變數 `MOENV_API_KEY`（**切勿 commit 進 git**）：
   ```bash
   # PowerShell
   $env:MOENV_API_KEY = "<your-api-key>"

   # 下載候選測站（板橋 / 古亭 / 忠明）2022-01 ~ 2024-12 歷史月檔至 data/raw/
   uv run python -m src.download download --start 2022-01 --end 2024-12

   # 檢查測項（itemengname）與候選站點資料完整度
   uv run python -m src.download inspect
   ```
   > 亦可使用 `uv run python -m src.hub pull-data` 直接從 Hugging Face 同步已下載與處理好的資料。

2. **轉逐小時寬表、清洗與匯出 Parquet 切分（Issue #4、#5）**：
   ```bash
   # 針對 2023–2025 產出候選測站之 <站點>_hourly.csv、<站點>_clean.parquet 與 <站點>_clean.csv
   uv run python -m src.preprocess all --site 板橋 --start-time "2023-01-01 00:00:00" --end-time "2025-12-31 23:00:00"
   uv run python -m src.preprocess all --site 古亭 --start-time "2023-01-01 00:00:00" --end-time "2025-12-31 23:00:00"
   uv run python -m src.preprocess all --site 忠明 --start-time "2023-01-01 00:00:00" --end-time "2025-12-31 23:00:00"

   # 依各站時間順序切分 70/15/15 匯出 train.parquet / val.parquet / test.parquet（供 HF Dataset Viewer 與模型直接讀取）
   uv run python -m src.preprocess export-splits --sites 板橋 古亭 忠明
   ```
   **清洗與缺值規則**：
   - 非數值標記（`#`、`*`、`x`、`-`、空白等）先轉為 `NaN` 並統計出現次數。
   - 異常值合理範圍（超出即視為 `NaN`）：
     - `PM2.5` `[0, 1000]`、`PM10` `[0, 2000]`、`O3` `[0, 500]`、`NO2` `[0, 500]`、`CO` `[0, 50]`、`SO2` `[0, 500]`
     - `AMB_TEMP` `[-10, 50]`、`RH` `[0, 100]`、`WIND_SPEED` `[0, 60]`、`WIND_DIREC` `[0, 360]`
   - 風向 `WIND_DIREC`（0°–360°）先轉換為 `WIND_SIN`、`WIND_COS` 再進行插值，避免跨越 0°/360° 造成角度失真。
   - **短缺口**（連續缺失 ≤ 3 小時且兩端有值）採線性插值填補；**長缺口**（> 3 小時）保留 `NaN`，於建窗時跳過。

3. **載入訓練樣本（Issue #6）**：
   ```python
   from src.dataset import load_dataset, inverse_transform_pm25

   # 若本機無資料會自動呼叫 src.hub.pull_data()
   X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(
       window=24,       # 可選 6 / 12 / 24
       features="all",  # 或 "pm25_only", "no_wind", "no_rh", "no_temp", "no_other_pollutants"
   )
   # 模型預測後反正規化回 μg/m³ 再交給 src/evaluate.py
   y_pred_ugm3 = inverse_transform_pm25(y_pred_scaled)
   ```
   檢視不同視窗長度的樣本數並產生 `data/processed/scaler.pkl`：
   ```bash
   uv run python -m src.dataset summary
   ```

### 實驗指令（Issue #36）

所有模型共用同一個入口，用 `--model` 選模型（`persistence`、`moving_avg`、`mlp`、`lstm`、`gru`），未指定的超參數使用 `src/config.py` 的最終設定：

```bash
uv run python -m src train    --model lstm --split val       # 訓練一次並記錄 val
uv run python -m src train    --model lstm --split test      # 最終 test 評估（只跑一次），權重存到 models/lstm/
uv run python -m src train    --model moving_avg --n 3 --split test
uv run python -m src tune     --model mlp                    # 依 config.SEARCH 調參，只看 val，已記錄的組合會跳過
uv run python -m src window   --model mlp                    # #8：W = 6 / 12 / 24
uv run python -m src ablation --model gru                    # #18：特徵消融，三個種子
uv run python -m src benchmark                               # #17：LSTM 與 GRU 同機計時
uv run python -m src plots                                   # 依 results.csv 與 HF 最佳權重重產比較表與圖
```

- 共用參數：`--window --features --seed --split`；超參數：`--layers --hidden --dropout --lr --batch-size --epochs --patience --no-residual`；`--fake` 用假資料測試流程、不寫入 `results.csv`。
- `results.csv` 只追加、不改既有列。note 為 `key=value` 以 `;` 分隔，`seed=` 在最前、`split=` 在最後，消融等實驗另加 `experiment=`。讀取一律用 `src.evaluate.read_results()`。
- 只有最終設定（W=24、全部特徵、種子 42）的 test 評估會寫入 `models/<model>/`，可用 `uv run python -m src.hub push-model <model>` 上傳。

### 即時預測網頁（`ui/`）

**<https://pm25.muisnow.dev>**

Cloudflare Python Worker，以最終的 MLP、LSTM、GRU 同時預測板橋站未來 1–6 小時 PM2.5：

- **排程**：每小時 20、50 分抓取環境部 `aqx_p_432`（污染物、風）與中央氣象署 `O-A0001-001` 板橋站 `C0AJ80`（溫度、濕度），連同預測結果寫入 KV。即時 API 只提供當下一小時，因此**首次部署後需累積 24 小時才會開始預測**。
- **請求**：`/api/forecast` 只讀 KV，每個 IP 每分鐘上限約 30 次（依 Cloudflare 節點分開計算）。
- **推論**：Worker 無法執行 PyTorch，`ui/src/forecast.py` 以 NumPy 重現前處理與三個模型，`tests/test_ui.py` 檢查與訓練流程一致。

```bash
uv run python -m src export     # 由 HF 權重與 scaler 產生 ui/src/models.npz（不進 git）
cd ui                           # 並建立 ui/.dev.vars，填入 MOENV_API_KEY=... 與 CWA_API_KEY=...
uv run pywrangler dev           # 本機執行；排程不會自動觸發，需開啟 /cdn-cgi/local/scheduled
uv run pywrangler deploy --secrets-file .dev.vars
```

Windows 上若專案與使用者資料夾在不同磁碟機，執行前需讓 uv 使用專案所在的磁碟機：

```powershell
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv\python"; $env:UV_CACHE_DIR = "$PWD\.uv\cache"
```
