# Getting Started with ModelArena

This guide takes you from a fresh checkout to running interactive experiments, executing reproducible offline demos, configuring advanced protocols, and loading an exported JSON model locally.

---

## 1. Prerequisites & Installation

ModelArena runs locally on **CPU only** with:

- **Python 3.12** managed via [`uv`](https://docs.astral.sh/uv/)
- **Node.js 22 or 24** (`npm`) for the React dashboard

```powershell
git clone https://github.com/reshandytaftazani/modelarena.git
cd modelarena

# Install locked Python packages and register the `modelarena` console script
uv sync --locked

# Install locked frontend dependencies
npm --prefix apps/web ci

# Confirm CLI works cleanly
uv run --locked --no-sync modelarena --version
```

Expected output:

```text
modelarena 1.0.0
```

---

## 2. Launch the Local Dashboard

### Option A — 1-command launcher (recommended)

```powershell
uv run --locked --no-sync modelarena run
```

The launcher starts all three local processes on `127.0.0.1`, waits until both the API and UI are healthy, prints a startup summary with your fresh **per-session token**, and tears down the entire process tree cleanly when you press `Ctrl+C`:

```text
ModelArena is running locally:
  Web UI:        http://127.0.0.1:5173
  API:           http://127.0.0.1:8765
  Session token: <random-per-session-token>
Keep this token private. It changes on restart.
Press Ctrl+C to stop all services.
```

Open `http://127.0.0.1:5173` in your browser and paste the session token into the connection bar. The token stays in browser memory only — never written to `localStorage`, cookies, or URLs.

### Option B — Manual 3 terminals

```powershell
# Terminal 1 — Loopback API server
uv run --locked --no-sync modelarena server --ui-origin http://127.0.0.1:5173

# Terminal 2 — Separate training worker
uv run --locked --no-sync modelarena worker

# Terminal 3 — Vite web UI
npm --prefix apps/web run dev -- --host 127.0.0.1
```

---

## 3. Your First Dashboard Workflow

Follow the guided local pipeline inside the UI:

1. **Upload CSV:** Drop any UTF-8 CSV (`<= 20 MB`, `<= 50,000` rows). ModelArena computes raw and canonical SHA-256 digests and previews structure only.
2. **Configure & Profile (Training-Only):** Select task (`binary_classification`, `multiclass`, or `regression`), target column, feature types, and split protocol (`IID`, `group_kfold`, or `time_series_split`). ModelArena immediately isolates the 20% holdout and computes profiling statistics and heuristic leakage/imbalance warnings on the **training partition only**.
3. **Train CV Suite:** Pick your pre-committed primary metric and optional nested tuning (`<= 12` configs/family), then enqueue a training job. The separate worker runs all 5 model families on identical frozen folds with live stage/progress updates and cooperative cancellation.
4. **Compare & Inspect:** Review the CV-only leaderboard (ranked by primary metric with Dummy baseline deltas), inspect per-fold MLP loss curves, ROC/PR curves, confusion matrices or residual plots, validation-only permutation feature importance, and deterministic observed-metric commentary.
5. **Finalize Once & Export:** Freeze one CV-selected candidate, confirm the one-time holdout lock acknowledgement, refit on the full training partition, and evaluate the locked holdout once. Download either:
   - the standalone **offline ZIP report** (`report.html`, `metrics.json`, `curves.json` — zero scripts or external URLs), or
   - the authenticated **JSON model package** (`modelarena-model.json` + `X-ModelArena-SHA256` header).

---

## 4. Run Reproducible Offline Demos

ModelArena never downloads remote datasets automatically during training. Prepare local CSV caches and SHA-256 manifests explicitly first (stored under gitignored `data/examples/`):

```powershell
# 1. Bundled offline dataset (569 rows, 30 numeric features, binary classification)
uv run --locked --no-sync modelarena fetch-examples --dataset breast-cancer
uv run --locked --no-sync modelarena demo --dataset breast-cancer

# 2. California Housing (20,640 rows, 8 numeric features, regression; opt-in download)
uv run --locked --no-sync modelarena fetch-examples --dataset california-housing --accept-download
uv run --locked --no-sync modelarena demo --dataset california-housing

# 3. UCI Bank Marketing (45,211 rows, 15 mixed features, imbalanced AP; excludes `duration`)
uv run --locked --no-sync modelarena fetch-examples --dataset bank-marketing --accept-download
uv run --locked --no-sync modelarena demo --dataset bank-marketing
```

Each demo runs in an isolated directory under gitignored `artifacts/demos/<dataset>/<timestamp>/`, verifies MLflow and manifest checksums, refits the CV winner, evaluates the holdout once, and outputs a verified offline ZIP report and structured `demo_summary.json`.

---

## 5. How-To Cookbook

### How to configure grouped or temporal splits (and multiclass)

Pass `split_protocol` alongside `group_column` or `time_column` when creating a configuration (`POST /api/v1/datasets/{dataset_id}/configurations`):

```json
{
  "task": "multiclass",
  "target": "species",
  "features": [
    {"name": "sepal_length", "dtype": "numeric"},
    {"name": "site_type", "dtype": "categorical"}
  ],
  "split_protocol": "group_kfold",
  "group_column": "patient_id",
  "split_seed": 42
}
```

For forward-only time series, use `"split_protocol": "time_series_split"` and `"time_column": "timestamp"` (input rows must be strictly increasing in finite numeric or ISO 8601 timestamps; ModelArena fails closed with HTTP `422` rather than silently falling back to a random split).

### How to enable fold-local nested hyperparameter tuning

Include an optional `tuning` object when registering an experiment (`POST /api/v1/experiments`):

```json
{
  "configuration_id": "<configuration-uuid>",
  "primary_metric": "f1",
  "model_seed": 42,
  "tuning": {
    "enabled": true,
    "max_configs": 8,
    "inner_folds": 3
  }
}
```

Nested search stays strictly inside each outer training fold (`1 <= max_configs <= 12`, `2 <= inner_folds <= 5`) using closed typed parameter grids.

### How to load and score an exported JSON model locally (no pickle)

After finalization completes, download the model package via `GET /api/v1/experiments/{experiment_id}/model` and record the `X-ModelArena-SHA256` response header. Then verify and score locally in Python:

```python
from pathlib import Path
from ml.training.model_export import import_model

package_bytes = Path("modelarena-model.json").read_bytes()
expected_sha256 = "<sha256-from-X-ModelArena-SHA256-header>"

model = import_model(package_bytes, expected_sha256)

# Rows must match model.config.features.columns order
predictions = model.predict([
    [5.1, "urban"],
    [6.3, "rural"],
])
print(model.family, model.classes, predictions)
```

`import_model()` verifies the SHA-256 checksum first, validates schema and numeric bounds, and decodes fixed numeric arrays only — never executing `pickle` or arbitrary code.

### How to enable optional local-only Ollama commentary

By default, experiment explanations use the deterministic pure-stdlib rule engine with **zero network calls**. To opt in to a local Ollama narrative:

1. Start a local Ollama daemon bound to loopback with cloud features explicitly disabled (`OLLAMA_NO_CLOUD=1`, so `GET http://127.0.0.1:11434/api/status` reports `{"cloud": {"disabled": true}}`).
2. Pull a plain local model (cloud-tagged models like `:cloud` and remote registry paths are rejected).
3. Optionally configure `MODELARENA_LOCAL_LLM_URL` (default `http://127.0.0.1:11434/api/generate`) and `MODELARENA_LOCAL_LLM_MODEL` (default `llama3.2`).
4. Toggle **Local LLM narrative** in the dashboard explanation panel (or call `GET /api/v1/experiments/{experiment_id}/explanation?use_local_llm=true`). If Ollama is unreachable or cloud is not disabled, ModelArena falls back cleanly to deterministic rule-based commentary.

---

## 6. Next Steps

- Full CLI flags and REST schemas: [CLI & API Reference](CLI_AND_API_REFERENCE.md)
- Scientific guarantees and split math: [Experiment Protocol](EXPERIMENT_PROTOCOL.md)
- System boundaries and data isolation: [Architecture Overview](ARCHITECTURE_OVERVIEW.md)
