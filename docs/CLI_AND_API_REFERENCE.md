# CLI & REST API Reference

Technical reference for the `modelarena` console script, runtime environment variables, and local `/api/v1` HTTP endpoints.

---

## 1. Console Script (`modelarena`)

Installed automatically by `uv sync --locked` (defined in `pyproject.toml` as `modelarena = "apps.cli:main"`). All subcommands load target modules lazily so `--help` and `--version` execute without importing heavy ML runtimes.

```text
modelarena [-h] [-V] {run,server,worker,demo,fetch-examples} [args ...]
```

### Global Options

| Flag | Description | Exit Code |
|---|---|---|
| `-h`, `--help` | Show top-level usage and subcommands | `0` |
| `-V`, `--version` | Print installed distribution version (`modelarena 1.0.0`) | `0` |

### Subcommands

| Command | Delegates To | Key Options |
|---|---|---|
| `modelarena run` | `scripts.run_local:main` | `--api-port` (default `8765`), `--ui-port` (default `5173`), `--startup-timeout` (`45`), `--repo-root` |
| `modelarena server` | `apps.api.server:main` | `--port` (default `8765`), `--ui-origin` (repeatable loopback origin, e.g. `http://127.0.0.1:5173`) |
| `modelarena worker` | `apps.api.workers.runner:main` | `--once` (claim and execute at most one queued job, then exit) |
| `modelarena demo` | `scripts.demo:main` | `--dataset {breast-cancer,california-housing,bank-marketing}`, `--config`, `--cache-dir`, `--app-home`, `--report-out`, `--summary-out`, `--threads {2,4,6}` |
| `modelarena fetch-examples` | `scripts.fetch_examples:main` | `--dataset {breast-cancer,california-housing,bank-marketing}`, `--accept-download`, `--cache-dir`, `--sklearn-data-home`, `--force` |

Run `modelarena <command> --help` for full subcommand help.

---

## 2. Environment Variables

| Variable | Default | Constraints & Behavior |
|---|---|---|
| `MODELARENA_HOME` | `%LOCALAPPDATA%/ModelArena` (Windows) or `$XDG_DATA_HOME/modelarena` (POSIX) | Must be an **absolute local directory**. Network shares (`\\server\...`), mapped network drives, and cloud-synced directories (OneDrive, Dropbox, Google Drive, iCloud) are rejected. |
| `MODELARENA_COMPUTE_THREADS` | `4` | Must be `2`, `4`, or `6`. Controls bounded CPU parallelism (BLAS, PyTorch, HistGradientBoosting OpenMP, and RandomForest in-process threads). |
| `MODELARENA_LOCAL_LLM_URL` | `http://127.0.0.1:11434/api/generate` | Must be loopback HTTP (`127.0.0.1` or `localhost`) with no credentials or fragments. Used only when `use_local_llm=true` is explicitly requested and Ollama's `GET /api/status` confirms `cloud.disabled === true`. |
| `MODELARENA_LOCAL_LLM_MODEL` | `llama3.2` | Plain local `name[:tag]` ASCII identifier only; cloud tags (`:cloud`, `-cloud`) and remote registry paths are rejected. |

---

## 3. Local HTTP API (`/api/v1`)

The API server binds strictly to `127.0.0.1` (default port `8765`) with OpenAPI/Swagger UI disabled (`docs_url=None`) and `TrustedHostMiddleware` restricted to `localhost` and `127.0.0.1`.

### Authentication & Headers

- **Required request header on every endpoint (including `/health`):**
  - `X-ModelArena-Token: <per-session-token>`
- **CORS:** Exact loopback origins explicitly supplied via `--ui-origin` only; preflight permits `GET`, `POST`, `DELETE` with `X-ModelArena-Token` and `Content-Type`.
- **Response headers:** Every response includes `Cache-Control: no-store` and `X-Request-ID`. Model downloads additionally expose `X-ModelArena-SHA256`.

### Endpoints Summary

#### System Health

| Method | Path | Status | Description |
|---|---|---|---|
| `GET` | `/health` | `200` | Returns `{"api_version": "v1", "storage": "available", "worker": "available" \| "not_detected" \| "unknown"}`. |

#### Datasets & Confirmed Deletion

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/api/v1/datasets` | `201` | Stream-upload a multipart UTF-8 CSV (`<= 20 MB`, `<= 50,000` rows). Returns `dataset_id`, raw/canonical SHA-256, columns, row/byte counts. |
| `GET` | `/api/v1/datasets/{dataset_id}/deletion-disclosure` | `200` | Reports linked experiments, active jobs, pending deletion status, and tombstone disclosure before deletion. |
| `DELETE` | `/api/v1/datasets/{dataset_id}` | `200` / `202` | Body `{"acknowledge": true}`. Deletes dataset across stores (`200` if completed, `202` if `deletion_pending`) while keeping only a minimal keyed scope-lock tombstone. |

#### Configurations & Training-Only Profiling

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/api/v1/datasets/{dataset_id}/configurations` | `201` | Freezes task, target, features, optional `positive_label`, `acknowledge_duplicates`, `split_seed`, and optional `split_protocol` (`group_kfold` + `group_column` or `time_series_split` + `time_column`). Returns `configuration_id`, training-only `profile`, and `holdout_lock`. |
| `GET` | `/api/v1/configurations/{configuration_id}/profile` | `200` | Returns the persisted training-only `DatasetProfile` (row/feature stats, missingness, duplicate risk, heuristic leakage & imbalance warnings). |

#### Experiments & Durable Job Queue

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/api/v1/experiments` | `201` | Body: `configuration_id`, optional `primary_metric`, `model_seed` (default `42`), optional `tuning: {enabled, max_configs, inner_folds}`. Returns `experiment_id`. |
| `POST` | `/api/v1/experiments/{experiment_id}/jobs` | `202` | Body `{"idempotency_key": "..."}`. Enqueues a CV training job for the separate worker. |
| `GET` | `/api/v1/jobs/{job_id}` | `200` | Returns current job state (`queued`, `running`, `completed`, `failed`, `cancelled`), stage, heartbeat, `cancel_requested`, `safe_error`, and live `progress` (`family`, `fold_index`, `finished_units`, `total_units`). |
| `POST` | `/api/v1/jobs/{job_id}/cancel` | `200` | Empty body required. Requests cooperative cancellation (followed by forced termination if needed). |
| `POST` | `/api/v1/jobs/{job_id}/retry` | `202` | Body `{"idempotency_key": "..."}`. Re-enqueues a failed/cancelled CV job safely. |

#### CV Comparison, Inspection & Observed-Metric Explainer

| Method | Path | Status | Description |
|---|---|---|---|
| `GET` | `/api/v1/experiments/{experiment_id}/leaderboard` | `200` | Returns CV-only leaderboard ranked by primary metric with fold mean/std, Dummy baseline deltas, ties, fit times, and explicit null reasons. Never includes holdout scores. |
| `GET` | `/api/v1/candidates/{candidate_id}` | `200` | Returns full candidate detail: `candidate_digest`, per-fold metrics & loss curves, OOF diagnostics (ROC/PR, confusion matrix or residuals, validation-only permutation importance), `run_config`, and optional inner `tuning` records. |
| `GET` | `/api/v1/experiments/{experiment_id}/explanation` | `200` | Query `?use_local_llm=false\|true`. Returns deterministic rule-based commentary (plus optional verified local-only Ollama narrative). Strictly zero holdout disclosure prior to finalization. |

#### One-Time Holdout Finalization, Offline Reports & Portable Models

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/api/v1/experiments/{experiment_id}/finalization` | `202` | Body: `candidate_id`, `expected_digest` (64-char hex), `acknowledge: true`, optional `idempotency_key`. Reserves the one-time holdout lock and enqueues full-train refit + single holdout evaluation. |
| `GET` | `/api/v1/experiments/{experiment_id}/finalization` | `200` | Returns finalization state (`unselected`, `reserved`, `refitting`, `evaluating`, `evaluated`, `retryable_pre_evaluation`, `locked_failed`), durable audit trail, and final holdout metrics once evaluated. |
| `POST` | `/api/v1/experiments/{experiment_id}/finalization/retry` | `202` | Body `{"idempotency_key": "..."}`. Retries a pre-evaluation failure only (`retryable_pre_evaluation`); never re-evaluates an already accessed holdout. |
| `GET` | `/api/v1/experiments/{experiment_id}/report` | `200` | Streams `application/zip` (`modelarena-report-<id>.zip`) containing standalone offline `report.html`, `metrics.json`, and `curves.json`. |
| `GET` | `/api/v1/experiments/{experiment_id}/model` | `200` | Downloads `application/json` (`modelarena-model.json`) with `X-ModelArena-SHA256` digest for verified local `import_model()` reuse. |

---

## 4. Common HTTP Error Codes

All error responses return a structured JSON envelope with a safe error code (never raw stack traces or host filesystem paths):

| HTTP Status | Typical Error Codes | Meaning |
|---|---|---|
| `403` | `token_rejected`, `origin_rejected`, `preflight_rejected` | Missing/invalid `X-ModelArena-Token` or non-loopback/unconfigured `Origin`. |
| `404` | `not_found` | Invalid UUID or non-existent dataset, configuration, experiment, job, candidate, or artifact. |
| `409` | `conflict` | Holdout scope already locked/consumed, active job conflict, or dataset pending deletion. |
| `413` | `upload_too_large`, `body_too_large` | CSV exceeds `20 MB` or JSON request body exceeds `64 KiB` (`1 KiB` for cancel). |
| `422` | `invalid_request`, `invalid_configuration`, `invalid_split_configuration`, `invalid_experiment`, `acknowledgement_required`, `invalid_multipart` | Schema validation error, infeasible split/folds, invalid group/time ordering, or missing explicit acknowledgement. |
