# ModelArena Documentation Hub

ModelArena's documentation follows the **[Diátaxis](https://diataxis.fr/)** structure, separating hands-on tutorials, task-focused how-to guides, technical reference, and deep architectural explanations.

---

## Choose Your Reading Path

- **New to ModelArena?** Start with [Getting Started](GETTING_STARTED.md) to install dependencies, launch the local stack in one command, and run your first leakage-safe experiment.
- **Automating or integrating via CLI/HTTP?** Go straight to the [CLI & API Reference](CLI_AND_API_REFERENCE.md).
- **Evaluating scientific validity or teaching ML?** Read the [Experiment Protocol](EXPERIMENT_PROTOCOL.md) and [Model Cards](MODEL_CARDS.md).
- **Reviewing engineering boundaries or contributing?** Read the [Architecture Overview](ARCHITECTURE_OVERVIEW.md), [Contributing Guide](../CONTRIBUTING.md), and [Security Policy](../SECURITY.md).
- **Checking raw benchmark and test evidence?** Inspect [Validation Evidence](VALIDATION.md).

---

## Documentation Map (Diátaxis)

### 1. Tutorials & How-To Guides *(Practical)*

| Document | Focus |
|---|---|
| [GETTING_STARTED.md](GETTING_STARTED.md) | End-to-end setup, launching the dashboard, running all three offline demos, configuring multiclass/grouped/temporal splits, enabling nested tuning, importing exported JSON models, and enabling local-only Ollama commentary. |

### 2. Technical Reference *(Information-Oriented)*

| Document | Focus |
|---|---|
| [CLI_AND_API_REFERENCE.md](CLI_AND_API_REFERENCE.md) | Complete reference for the `modelarena` console script, environment variables, `/api/v1` REST endpoints, request payloads, and error codes. |
| [MODEL_CARDS.md](MODEL_CARDS.md) | Specifications, defaults, nested tuning budgets, MLP refit policy, provenance, and limitations for all five model families across binary, multiclass, and regression tasks. |

### 3. Explanation *(Understanding-Oriented)*

| Document | Focus |
|---|---|
| [ARCHITECTURE_OVERVIEW.md](ARCHITECTURE_OVERVIEW.md) | Three-process local architecture, module boundaries (`ml/` vs `apps/api/` vs `apps/web/`), leakage firewalls, worker supervision lifecycle, and SQLite v9 + MLflow storage isolation. |
| [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) | Formal evaluation contract: bounded CSV validation, frozen splits (`IID`, `group_kfold`, `time_series_split`), fold-local preprocessing, exact metrics & null reasons, reproducibility tolerances, and seed isolation. |

### 4. Governance, Specifications & Verification Evidence

| Document | Focus |
|---|---|
| [VALIDATION.md](VALIDATION.md) | Raw measured verification outputs: `v1.0.0` release gate (`962` tests + 3 real demos), `L-G3b` 27-trial CPU benchmark, `D28a` live responsiveness check, and P0/P1/P2 audit trails. |
| [PROJECT_SPEC.md](PROJECT_SPEC.md) | Original product scope, P0 requirements, and Definition of Done. |
| [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) | Decision Log, delivery history (`v0.1.0` → `v1.0.0`), and engineering guardrails. |
| [../CHANGELOG.md](../CHANGELOG.md) | Semantic versioned release history. |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | Local dev setup, non-negotiable invariants, extension points, and PR checklist. |
| [../SECURITY.md](../SECURITY.md) | Threat model, loopback security, private storage rules, and vulnerability reporting. |
