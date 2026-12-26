# AGENTS.md

本檔案定義此專案（`pollution_prediction`）的開發規範、實驗約定與課程 AI 使用規則。所有協助本專案的 AI Agent 與貢獻者都必須遵守。

---

## 1. 課程規則與 AI 使用政策（Issue #22）

本專案為「深度學習導論 2026 秋」期末專題（占學期總成績 20%）。原文以課程網站為準：
- 專題規則：<https://ndhuccc.github.io/idl-2026-fall/projects/>
- 生成式 AI 政策與 commit 格式：<https://ndhuccc.github.io/idl-2026-fall/syllabus/>

### Commit 與 AI 揭露規範（強制）
1. **每次有 AI 協助的 commit，commit message 必須包含以下四個欄位**：
   ```text
   <type>: <簡短描述>

   AI-Tool: <使用的 AI 工具與模型名稱>
   AI-Prompt: "<簡述給 AI 的提示內容>"
   AI-Reason: <為什麼使用 AI>
   Human-Judgment: <人類自己檢查、推導、測試或修改的判斷>
   ```
2. **推送與提交前必須經由使用者確認**：AI Agent 可以代寫程式與擬定 commit message，但在執行 `git commit` 或 `git push` 前，**必須先將完整 commit message 給使用者確認**（特別是 `Human-Judgment` 須反映真實的人類檢核）。
3. **小量、多次提交**：禁止在截止前一次塞入大量變更；每位組員皆須有可追溯的 commit，且必須能口頭說明自己提交的每個 commit。
4. **來源標註**：引用他人程式碼、預訓練模型或 AI 輔助時，須標明來源與用途。

### 繳交項目（課程網站 2026-12-26 更新）
截止時間為 **2027-01-03 23:59**，透過 LabTube 繳交，無現場發表。

- **書面報告（PDF）**：LaTeX 原始檔為 `report/report.tex`，在 `report/` 下執行 `latexmk -xelatex report.tex` 編譯。報告含姓名與學號，`report/` 已加入 `.gitignore`，**不可 commit**。必要內容：
  1. 專題名稱、組員姓名與學號、分工及實際完成的內容
  2. 研究動機與目的
  3. 系統架構（架構圖、資料處理流程、使用者介面）
  4. 資料集（來源、規模、前處理、切分方式）
  5. 深度學習模型（架構、選用理由、訓練方法）
- **程式碼**：GitHub repo 網址。是否須獨立建立 HW03 repo 及可見度未明訂，變更前先向教師確認。
- **影片**：最長 10 分鐘，須看得到全體組員姓名與學號，並使用教師可觀看的分享方式。
- **線上展示網址**：選填。

---

## 2. 實驗約定（Issue #1）

所有模型（Baseline、MLP、LSTM、GRU）與分析皆須嚴格遵守以下約定，以確保結果可公平比較：

- **資料來源**：環境部「空氣品質監測小時值」（AQX_P_15）。
- **站點與期間**：選用 1 個污染物與氣象測項皆齊全的代表性一般測站：最終採用**板橋**，期間 `2023-01-01` ~ `2025-12-31`。
- **輸入特徵（前處理後共 11 欄）**：
  - 污染物（6）：`PM2.5`, `PM10`, `O3`, `NO2`, `CO`, `SO2`
  - 氣象（5）：`AMB_TEMP`, `RH`, `WIND_SPEED`, `WIND_SIN`, `WIND_COS`（由角度 `WIND_DIREC` 轉換而來）
- **預測目標**：未來 1–6 小時 `PM2.5`（直接多步輸出，形狀 `[N, 6]`，單位 `μg/m³`）。
- **滑動視窗**：預設 `W = 24`；Issue #8 比較 `W = 6 / 12 / 24`。短缺口（≤ 3 小時）線性內插，含長缺口之視窗直接跳過；異常值範圍見 `src/preprocess.py`。
- **時間切分**：嚴格依時間順序切分為 **Train 70% / Val 15% / Test 15%**。**禁止隨機打散**，且須先切分時間序列再建滑動視窗，視窗不可跨越切分點。
- **正規化**：使用 `StandardScaler`，**只在 `train` 上 `fit`**，再 `transform` 到 `val / test`。計算指標前必須先反正規化回原始單位 `μg/m³`。
- **評估與紀錄**：
  - 一律透過 `src/evaluate.py` 計算每個 horizon（1–6h）及 6 個平均（`avg`）的 **MAE、RMSE、R²**。
  - 一律寫入 `results/results.csv`，欄位為 `model,window,features,horizon,mae,rmse,r2,note`（每次評估寫入 7 列：`1..6` + `avg`），只追加、不改既有列，讀取一律用 `src.evaluate.read_results()`。
  - `model`：`persistence`、`moving_avg`、`mlp`、`lstm`、`gru`；`features`：`all`、`pm25_only`、`no_wind`、`no_rh`、`no_temp`、`no_other_pollutants`。
  - `note` 為 `key=value` 以 `;` 分隔，`seed=` 在最前、`split=` 在最後，消融等實驗另加 `experiment=`。
  - 調參只看 `val` 集，選定最佳超參數後才在 `test` 集跑最終評估。
- **隨機種子**：預設固定 **`42`**（Issue #18 消融實驗需 3 個種子時使用 **`42, 43, 44`**）。
- **模型 I/O 與共用基底介面（`src/models/base.py`）**：
  - 所有模型輸入 `X` 形狀統一為 `[N, W, F]`（`float32`）、輸出 `y_pred` 形狀統一為 `[N, 6]`（`float32`）；MLP 須於 `forward()` 內自行 flatten。
  - Baseline 繼承 `BaseForecaster`（實作 `predict(x)`）；MLP / LSTM / GRU 繼承 `BaseTorchModel`（實作 `forward(x)` 與 `get_config()`，共用 `predict()`、`count_parameters()`、`save()`、`load()`）。
  - 權重與設定統一存為 `models/<name>/weights.pt` 與 `models/<name>/config.json`（對齊 HF 存放格式）。

---

## 3. Hugging Face 資料與模型同步規範（Issue #23）

- **存放分工**：
  - GitHub repo 只放程式碼、小型結果（`results/results.csv`、`results/figures/`）。
  - 資料集（`data/`）與模型權重（`models/`）統一存於 Hugging Face（`data/` 與 `models/` 皆已加入 `.gitignore`，**嚴禁將資料檔、模型權重或 `HF_TOKEN` commit 進 git**）。
  - Dataset repo（[`pollutepredictiontw/pm25-dataset`](https://huggingface.co/datasets/pollutepredictiontw/pm25-dataset)）：`processed/`（`train`／`val`／`test.parquet`、`<站點>_clean.parquet`、`scaler.pkl`）。
  - Model repo（[`pollutepredictiontw/pm25-models`](https://huggingface.co/pollutepredictiontw/pm25-models)）：`mlp/`、`lstm/`、`gru/`（最佳權重與 `config.json`）。
  - 兩個 HF repo 皆為 **Public**，不可上傳金鑰或個資。
- **單一存取入口**：所有 HF 上傳／下載操作**一律透過 `src/hub.py`**，其他程式不可直接呼叫 `huggingface_hub`。
- **認證方式**：下載不需登入；上傳使用 `hf auth login` 或環境變數 `HF_TOKEN`，程式碼內不可硬寫或自行處理 token。

---

## 4. 專案目錄結構與開發指令

```text
data/             # 資料集（由 HF 同步，不進 git）
  raw/            # 原始月檔
  processed/      # 逐小時寬表、乾淨資料與 scaler.pkl
models/           # 各模型最佳權重與 config.json（由 HF 同步，不進 git）
  mlp/
  lstm/
  gru/
src/
  __main__.py     # 所有實驗的唯一入口（Issue #36）
  config.py       # 最終設定、調參範圍與輸出路徑
  training.py     # 共用訓練迴圈
  experiments.py  # train / tune / window / ablation / benchmark
  plots.py        # 比較表與圖表
  evaluate.py     # 共用評估、結果紀錄與 read_results()（Issue #2）
  hub.py          # Hugging Face 資料與模型同步（Issue #23）
  models/         # base.py, baseline.py, mlp.py, lstm.py, gru.py；MODELS 依名稱取模型
results/
  results.csv     # 實驗結果總表（只追加）
  figures/        # <實驗>_<模型>.png 與同名 .md
  checkpoints/    # <模型>/<run>/ 暫存權重（不進 git）
ui/               # 即時預測網頁（Cloudflare Worker），模型由 src export 匯出
tests/            # test_<模組>.py
docs/             # report_<部分>.md 各部分草稿
report/           # 期末報告 LaTeX 與 PDF（含個資，不進 git）
```

- **新增模型或實驗不新增入口腳本**：模型加到 `src/models/` 並登記在 `MODELS`，實驗加成 `src/experiments.py` 的函式並在 `src/__main__.py` 加子指令。

- Python 版本：`3.12`（見 `.python-version`），套件管理使用 `uv`。
- 執行測試：`uv run pytest`
- 實驗：`uv run python -m src train --model lstm --split val`（其他指令見 README「實驗指令」）
- HF 同步：`uv run python -m src.hub pull-data` / `uv run python -m src.hub pull-model lstm`
