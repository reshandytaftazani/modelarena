# Model Cards — ModelArena Local Tabular Families

ModelArena evaluates five standardized model families per task on shared frozen folds under bounded CPU resources (`T=4` threads provisional, `4 GiB` child RSS soft cap).

---

## Intended Use & Limitations

- **Intended use:** Local, CPU-only tabular experimentation, fair baseline comparison, and machine-learning education across **binary classification**, **multiclass classification**, and **regression**.
- **Not validated for:** High-stakes medical, financial, legal, or safety-critical production decisions without independent domain validation, calibration review, and external governance.
- **Data-assumption warnings:**
  - IID splits (`stratified_kfold` / `kfold`) assume approximately independent observations. Duplicate warnings and acknowledgement do not prove independence.
  - When observations share repeated entities or follow time order, explicitly select `group_kfold` (with `group_column`) or `time_series_split` (with `time_column`). Neither protocol silently falls back to random splitting.
  - Post-outcome features (such as `duration` in Bank Marketing pre-call prediction) must be excluded based on prediction-time domain knowledge.
- **Metric guidance:**
  - **Binary classification:** Choose `f1` or `average_precision` (preferred under strong class imbalance). Fixed `0.5` decision threshold is never tuned on holdout. Inspect precision, recall, F1, average precision, ROC-AUC, and confusion matrix alongside explicit null reasons.
  - **Multiclass classification:** Choose `macro_f1` (default) or `log_loss`. Classes are sorted deterministically (`0..K-1`); argmax predicts labels from `K` class probabilities.
  - **Regression:** Choose `rmse` (default) or `mae`. Inspect MAE, RMSE, R², units, outliers, and bounded residual samples (up to 2,000 points).

---

## Model Families Summary

| Family | Binary / Multiclass | Regression | Key Defaults & Behavior |
|---|---|---|---|
| `dummy` | `DummyClassifier(strategy="prior")` | `DummyRegressor(strategy="mean")` | Mandatory floor baseline; leaderboard reports every candidate's delta against `dummy`. |
| `logistic` / `ridge` | `LogisticRegression(max_iter=1000)` | `Ridge(alpha=1.0, solver="svd")` | Linear baseline on fold-local imputed, scaled, one-hot encoded features. |
| `random_forest` | `RandomForestClassifier` | `RandomForestRegressor` | `100` trees, `max_depth=16`, `min_samples_leaf=2`; builds trees in parallel using `n_jobs=compute_threads` while holding BLAS & OpenMP at `1`, scoring in fixed tree order for reproducibility. |
| `hist_gradient_boosting` | `HistGradientBoostingClassifier` | `HistGradientBoostingRegressor` | `max_iter=100`, `early_stopping=False`; uses OpenMP `T=compute_threads` with BLAS pinned to `1`. |
| `mlp` | PyTorch CPU MLP (`BCEWithLogitsLoss` / `CrossEntropyLoss`) | PyTorch CPU MLP (`MSELoss`) | `64 → 32 → output` ReLU network, Adam `lr=1e-3`, batch size `32`, max `100` epochs, patience `10` on strict inner-fold early stopping. |

---

## Fold-Local Preprocessing, Nested Tuning & Importance

- **Fold-local preprocessing (`FoldPreprocessor`):** Every fold learns its own numeric median imputation + `StandardScaler` and categorical missing sentinel + one-hot encoding (`<= 100` categories/column, `<= 2,048` encoded features, `512 MiB` dense guard).
- **Opt-in nested hyperparameter tuning (`P1.1`):** When enabled in `RunConfig`, classical families run bounded `RandomizedSearchCV` (`1 <= max_configs <= 12`, `2 <= inner_folds <= 5`) over closed typed parameter grids strictly inside each outer training fold (using the same split protocol: IID, grouped, or temporal). Default runs keep fixed baselines for speed and parity.
- **Validation-only permutation importance (`P1.2`):** Computed exclusively on outer-validation folds using each fold's fitted model (within-group shuffling for `group_kfold`, historical-only perturbation for `time_series_split`). Holdout rows are never read.
- **Observed-metric explanations (`P2.1`):** Pure stdlib rule-based commentary summarizes CV ranking, Dummy deltas, fold variance, warnings, and holdout status strictly from persisted aggregate summaries (optional opt-in local-only Ollama narrative requires daemon `cloud.disabled === true`).

---

## CPU MLP Training & Refit Policy

- **During CV:** Each outer training fold creates a dedicated inner early-stopping split (`ceil(20%)` with protocol-matched splitting: stratified/random, group-disjoint, or tail-temporal). Preprocessing fits on inner-fit rows only; best weights are selected on inner-validation loss and scored on the outer validation fold.
- **During Final Refit:** No validation split is carved from the full training partition. Fresh weights and a fresh preprocessor fit on all training rows for `ceil(median(best_epoch))` across **all complete successful** frozen CV folds (clamped to `1..100`).
- **Limits:** Dense one-hot width, high cardinality, and neural epochs consume CPU time and memory. Runs are seed-controlled (`split_seed` separated from `model_seed`), but cross-CPU/cross-library bitwise identity is not guaranteed.

---

## Artifacts, Portable Export & Provenance

- **Internal tracking:** Local MLflow SQLite + artifact directories store run parameters, per-fold metrics, loss curves, and SHA-256 manifests.
- **One-time holdout & offline reports:** Final refit evaluates the locked holdout once under a durable SQLite gate (`finalizations` + `finalization_audit`) and produces a standalone HTML/JSON/SVG ZIP report with zero external links, zero `<script>` tags, and no pickled objects.
- **Authenticated JSON model export/import (`P1.3`):** Finalized models can be downloaded via `GET /api/v1/experiments/{experiment_id}/model` with an `X-ModelArena-SHA256` digest and loaded locally via `ml.training.model_export.import_model(package_bytes, expected_sha256)`. Packages encode frozen `FeatureSchema`, `FoldPreprocessor` parameters/vocabularies, and fixed numeric weights/trees in canonical JSON — never `pickle` or `joblib`.
- **Security boundary:** Checksums verify integrity against an authenticated download; protecting against hostile code already running as the same local OS user is outside the threat model (see [SECURITY.md](../SECURITY.md)).
