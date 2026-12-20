# Architecture Overview

ModelArena is engineered as a **single-user, local-first, CPU-only platform** where scientific guarantees (leakage prevention, one-time holdout locks, and reproducibility) are enforced by module and process boundaries rather than user discipline alone.

---

## 1. Process Topology & Isolation

ModelArena separates the interactive UI, request validation/state coordination, and CPU-intensive ML execution into three distinct local processes:

```mermaid
flowchart TB
  subgraph Browser["Browser (127.0.0.1:5173)"]
    UI["React 18 + Vite Dashboard\n(Token in RAM only)"]
  end

  subgraph ControlPlane["Control Plane (127.0.0.1:8765)"]
    API["FastAPI Server\n(apps/api/main.py)"]
  end

  subgraph DataPlane["Execution Plane"]
    Sup["Worker Supervisor\n(apps/api/workers/runner.py)"]
    Child["Disposable Spawned Child\n(apps/api/workers/execute.py)"]
  end

  subgraph Storage["Private Local Storage (MODELARENA_HOME)"]
    AppDB[("Application SQLite v9\n(metadata.sqlite3)")]
    MLDB[("MLflow SQLite + Artifacts\n(mlflow.sqlite3)")]
    Files["Uploads, Manifests, Reports,\nExported JSON Models"]
  end

  UI -->|"HTTP + X-ModelArena-Token"| API
  API <--> AppDB
  API --> Files
  Sup <-->|"Single-job lease + heartbeats"| AppDB
  Sup -->|"Spawn + RSS/time watchdog"| Child
  Child -->|"Pure ml/ modules"| MLDB
  Child --> Files
```

### Why three processes (plus a disposable child)?

- **API responsiveness during training:** FastAPI never runs scikit-learn or PyTorch fits on request threads.
- **Reliable Windows cancellation & memory safety:** `WorkerSupervisor` spawns one fresh child per job, monitors child RSS (`4 GiB` soft cap) and deadlines via `psutil` + `multiprocessing.connection.wait`, and performs verified PID+creation-time tree teardown on cancellation or timeout.
- **Crash recovery:** A single-row SQLite worker lease (`worker_lease`) and heartbeat table allow clean restart reconciliation without Redis, Celery, or Docker.

---

## 2. Module Boundaries

| Directory | Responsibility | Dependency Rule |
|---|---|---|
| `ml/` | Pure ML protocol logic: CSV validation, training-only profiling, splits, fold-local preprocessing, classical & PyTorch CPU models, nested tuning, metrics, validation importance, refit, portable JSON export/import, deterministic explainer, MLflow/manifest writers. | **Zero imports from `apps/` or web frameworks.** |
| `apps/api/` | FastAPI transport (`main.py`, `server.py`, `security.py`), SQLite v9 repository (`database/`), domain services (`services/`), and worker supervision (`workers/`). | Calls `ml/` through typed contracts in `ml/contracts.py`. |
| `apps/cli.py` & `scripts/` | Stdlib `modelarena` CLI entrypoint, 1-command stack launcher (`run_local.py`), offline dataset fetcher (`fetch_examples.py`), demo runner (`demo.py`), and Light G3 CPU benchmark (`benchmark.py`). | Lazy imports; CLI startup loads no ML frameworks. |
| `apps/web/` | React 18 + TypeScript + Tailwind + Recharts dashboard with Vite `manualChunks` and `React.lazy` code splitting (`CandidateInspection`, `FinalEvaluation`, `ExperimentExplanationPanel`). | Talks only to loopback FastAPI using the memory-only session token. |

---

## 3. Leakage Firewalls & Partition Lifecycle

```mermaid
flowchart LR
  CSV["Uploaded CSV\n(Raw + Canonical SHA-256)"] --> Split["Freeze Split Manifest\n(IID / GroupKFold / TimeSeries)"]
  Split -->|"80% Training IDs only"| Profile["Training-Only Profile"]
  Split -->|"80% Training IDs only"| CV["Outer CV Folds (5..2)"]
  CV -->|"Outer Fit only"| Prep["FoldPreprocessor"]
  CV -->|"Outer Fit -> Inner Split"| Tune["Nested Tuning (<=12) &\nMLP Early Stopping"]
  CV -->|"Outer Val only"| Diag["CV Metrics, Curves &\nPermutation Importance"]
  Diag --> Select["Freeze 1 CV Candidate\n(candidate_digest)"]
  Select -->|"Full Training Partition"| Refit["Final Refit\n(MLP: ceil(median(best_epoch)))"]
  Split -->|"20% Locked Holdout\n(One-Time SQLite Gate)"| Eval["Single Audited Holdout Evaluation"]
  Refit --> Eval
  Eval --> Out["Offline ZIP Report +\nAuthenticated JSON Model"]
```

Key enforcement points:

1. **Scope Lock (`evaluation_scopes`):** Identified by `(canonical_sha256, target, task)`. Re-configuring features, seeds, or metrics reuses the frozen holdout rather than granting a second holdout peek.
2. **Partition Views (`TrainingView` / `TrainingContext`):** Training, profiling, CV, nested tuning, and permutation importance receive training-row views only — never holdout rows or holdout file paths.
3. **One-Time Holdout Gate:** Holdout evaluation transitions `finalizations.state` through `reserved → refitting → evaluating → evaluated` (or `locked_failed` if a failure occurs after holdout access begins) with a durable audit log (`finalization_audit`). Pre-evaluation failures (`retryable_pre_evaluation`) can be retried; post-read failures never re-read the holdout.
4. **Tombstone-Preserving Deletion:** Deleting a dataset wipes raw uploads, SQLite experiment records, MLflow runs, and report files while retaining only a minimal keyed `scope_lock_markers` tombstone so re-uploading the same dataset cannot bypass an already-consumed holdout lock.

---

## 4. Storage Layout (`MODELARENA_HOME`)

All runtime state is kept outside the Git repository:

```text
<MODELARENA_HOME>/
├── metadata.sqlite3          # Application state, queue leases, splits, scopes, audit log (SQLite v9)
├── mlflow.sqlite3            # Separate MLflow tracking database (WAL mode + batched logging)
├── mlflow-artifacts/         # Local MLflow run artifacts and checksummed JSON manifests
├── uploads/                  # Private validated CSV uploads
├── finalizations/            # Refitted artifacts and authenticated JSON model packages
└── reports/                  # Generated offline HTML/JSON/SVG ZIP reports
```

Network shares and cloud-synchronized folders (OneDrive, Dropbox, Google Drive, iCloud) are rejected at startup by `apps/api/settings.py` to prevent SQLite lock corruption and accidental cloud sync of private datasets.
