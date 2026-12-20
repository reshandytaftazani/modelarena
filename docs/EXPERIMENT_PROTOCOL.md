# Experiment protocol

> **Release status (2026-12-19 — Gate G4 PASS):** All MVP protocol boundaries below — including durable SQLite/MLflow tracking, candidate publication, one-time holdout finalization, offline ZIP reports, named demos (`D26`), 27-trial Light G3 CPU benchmark (`L-G3`), and full regression (`D27–D28`) — are implemented and verified. Historical milestone sections below retain their original Day-level scope notes; see [VALIDATION.md](VALIDATION.md) for complete G4 evidence.

## Configure before splitting

1. Parse a private UTF-8 CSV using `validate_csv`. Preserve ordered raw records and canonical content identity; expose structural information only.
2. Supply a frozen `DatasetConfig`: task, target, ordered selected features and their declared types. Binary classification requires an explicit positive label; regression requires a finite, variable numeric target. No feature statistics or category inventories are inferred from the complete dataset.
3. Resolve feature exclusions using knowledge of prediction-time availability. In particular, exclude `duration` for Bank Marketing pre-call prediction. Neither random splitting nor a warning establishes that a feature is scientifically valid.
4. Validate all records. Repeated selected typed features require explicit risk acknowledgement, including complete repeats and differing labels. Invalid records remain invalid after acknowledgement. No rows are silently removed. Detailed duplicate statistics are training-only.

Random splitting assumes independent observations. Duplicate acknowledgement cannot establish independence. Choose the protocol before the first configuration locks the dataset, target and task scope.

## P2.2 task and split selection

Use `POST /api/v1/datasets/{dataset_id}/configurations`. The following body selects multiclass classification with grouped validation.

```json
{
  "task": "multiclass",
  "target": "outcome",
  "features": [{"name": "measurement", "dtype": "numeric"}],
  "split_protocol": "group_kfold",
  "group_column": "subject"
}
```

- `multiclass` requires at least three distinct labels, up to the configured categorical limit (100 by default). Omit `positive_label`. The sorted original strings define indices 0 through K−1. Every fitting partition must contain all K classes. IID splits also require all classes in validation and holdout. A future-only class makes the split infeasible.
- The four classical classifiers and CPU MLP return K probabilities. The MLP trains with cross-entropy on logits. Predictions use argmax. The exported model exposes the same column order in `classes`. Choose `macro_f1` (default, maximize) or `log_loss` (minimize) as `primary_metric` when creating the experiment. Macro F1 averages over the fixed class order and assigns zero to absent classes. Without probabilities, log loss is null with `probabilities_unavailable`, and macro F1 is null with `multiple_labels_required` if truth contains fewer than two labels. Invalid probability matrices are rejected.
- All three tasks accept either advanced protocol. Omit all three split fields for the original IID behavior. Split keys must be separate from features and target. Declared keys require their matching protocol. Unknown columns, blank groups, invalid time order, and infeasible partitions return structured HTTP 422 errors. A conflicting locked holdout returns 409.
- `group_kfold` uses the trimmed, nonempty `group_column` values. Seeded GroupShuffleSplit reserves 20% of whole groups (rounded up) for holdout and separately for MLP stopping. The row fraction can vary. GroupKFold partitions the remaining groups for outer CV and partitions each fitting set for nested tuning. Importance shuffles validation values only within the same group.
- For `time_series_split`, replace `group_column` with `time_column`. Input rows must already have strictly increasing finite numeric or ISO 8601 timestamps. Ties and mixed naive/aware timestamps fail. Holdout and MLP stopping each use the latest 20% of their parent partition, rounded up with a two-row minimum. TimeSeriesSplit uses expanding training prefixes. The initial history has no out-of-fold predictions and is excluded from pooled diagnostics. A nontrivial permutation would send a later value to an earlier row. Temporal importance therefore samples earlier validation values with replacement, keeping the first row fixed. Interpret it as a historical perturbation score.
- Advanced protocols try 5 through 2 outer folds with the selected splitter. Nested search uses that same protocol exclusively inside each outer fit and, for final retuning, on the full training partition. The API checks feasibility before registration. Training, validation and holdout require at least two rows each. Binary partitions require both labels. Preprocessing fits only the relevant fitting rows. Finalization uses the existing one-time holdout authorization.
- SQLite v9 projects `splits.split_protocol` from the frozen manifest algorithm. Migration preserves prior JSON, checksums, jobs and scope locks. Unset options stay out of serialized configurations and exported packages.

## Freeze the IID holdout and folds

`create_split(parsed, config, RunConfig()) -> SplitManifest` defaults to split seed 42. The model seed is separate and does not affect partition creation. Fixed row identities are zero-based positions in the original parsed record order; persisted identities are sorted within each partition. Do not reorder rows before applying these identities.

The default holdout size is `max(2, ceil(0.2 * row_count))`. Training contains the remaining rows. Binary classification uses a shuffled stratified split and requires both labels on both sides. It rejects infeasible counts or allocations; it never silently switches to unstratified splitting or searches alternative seeds. Regression uses a shuffled split with at least two holdout rows. No held-out feature statistics or scores influence these decisions. Full-data target validity and label counts are used only for integrity and stratification.

Classification stratification uses a stable ordering of original label strings, independent of the user-confirmed positive-label polarity. Changing which label maps to 1 cannot change holdout, outer-fold or inner-fold row assignments. Changing feature selection likewise does not change row assignments for the same source, target, task and split seed; configuration digests still record these choices.

Outer folds use shuffled `StratifiedKFold` for classification and shuffled `KFold` for regression, with the split seed. Evaluate feasibility in descending order 5, 4, 3, 2 and freeze the largest feasible scheme. Every training row appears in outer validation exactly once; each fold's fit and validation sets are disjoint and exhaust the training partition. No outer or inner partition contains a holdout row.

For each outer fit partition, create a separate MLP early-stopping split:

- The default inner validation size is `ceil(0.2 * outer_fit_count)`; require at least two inner fitting and two inner validation rows.
- Classification requires both labels in every outer validation, inner fitting and inner validation set. Require at least two observations per label in an outer fit before considering its inner split. If the default validation allocation fails, use the smallest larger validation size that preserves both labels on both sides. Binary search bounds this search; it does not scan thousands of allocations for imbalanced uploads.
- Regression uses the same size minimums, including at least two outer validation rows for R2. The size minimum does not guarantee target variance; undefined metrics will need explicit handling in the later metrics implementation.
- Each inner seed is `(split_seed + 101 * (fold_index + 1)) % 2**32`, with zero-based fold indices. Persist the seed, exact identities and an expansion flag. Expansion means the chosen size exceeds the unadjusted ceiling of 20%.
- Reject the complete configuration if no 5/4/3/2 scheme satisfies all outer and inner requirements. Do not drop the MLP, a label or required validation rows to make an experiment appear feasible.

Two-fold candidates are implemented and tested. With the current minimum of two rows in each inner partition, a feasible two-fold scheme may always be dominated by a feasible larger scheme. Tests demonstrate real five-, four- and three-fold selections and two-fold feasibility directly; they do not fabricate a dataset that selects two folds or relax the safety policy.

## Persist, verify and reuse

`write_manifest(manifest, private_path)` writes canonical sorted JSON with a terminal LF. It flushes and closes a same-directory temporary file, then atomically links it into place without replacing an existing record. An identical retry is idempotent. A different record at the same path raises `split_conflict` and preserves the original bytes. Publication failures clean up their temporary file. The local filesystem must support hard links; an unsupported publication fails rather than falling back to unsafe overwrite behavior. Runtime paths must be service-owned, private and outside Git or public static directories.

The manifest stores schema version, dataset/configuration SHA-256 identities, row count, split seed, splitter algorithm and scikit-learn version, exact training/holdout/outer/inner identities, partition hashes, fold adaptation reason/warning, inner seeds/expansion flags and a manifest checksum. It contains no raw rows, category examples or analytical summaries. The manifest checksum covers all fields except itself. Partition hashes cover the relevant ordered raw records, columns, row identities and partition name, so a change confined to holdout records cannot change the training partition hash. The complete dataset fingerprint still changes. Equivalent parser formatting preserves canonical identity; row reordering changes it.

`read_manifest(private_path)` bounds reads to 16 MB, accepts JSON only, rejects duplicate fields and malformed contracts, validates all partition relationships, then verifies the checksum. Corrupted row counts do not drive allocation. Hashes detect corruption; they do not authenticate an attacker-controlled record. Never deserialize pickle/joblib/model artifacts supplied by a user.

`training_from_manifest(configured, manifest) -> TrainingView` verifies the checksum, exact dataset/configuration identity and aligned row count before copying only the persisted training rows. Use this boundary for `profile_training`. It rejects mismatched/reordered source identities or changed configurations. The training view retains no parent dataset or holdout reference. Tests guard held-out feature indexing and verify statistics against the persisted training identities.

Persisted indices are authoritative on reload; do not regenerate them with a different package version. Byte-identical recreation is tested within the current locked environment. Cross-version recreation is not promised, and no numeric model-score reproducibility claim is made before model evaluation exists.

## Subsequent experiment boundaries

Split storage does not yet implement the durable dataset-content/target/task evaluation-scope lock. Later repository and finalization work must look up and reuse the original split for that scope. Feature subsets, positive-label changes, primary metric changes and model seeds must not create a new holdout opportunity. `create_split` is a trusted creation function, not a client endpoint for repeated reseeding. Never overwrite a frozen split or present changed data as the same identity.

Preprocessing must fit inside each appropriate fitting partition, with explicit all-missing-column and allocation policies. MLP preprocessing and gradient updates use inner fitting rows only; early stopping uses inner validation, and scoring uses outer validation. Classical candidates use the same outer validation folds. Training-only profile statistics must never fit preprocessing.

Before experiments, freeze the task's primary CV metric and binary positive label. Rank by training-portion CV only. Later finalization freezes the selected model, refits on the full training partition, and evaluates once on the locked holdout with a durable audit trail. No holdout evaluation, model fitting or release milestone is claimed by Day 4.

## Verification

```powershell
uv run --locked pytest tests/unit/test_splits.py -q
uv run --locked pytest tests/unit/test_profile.py tests/unit/test_validation.py -q
uv run --locked pytest -q
uv lock --check
git diff --check
```

See [validation evidence](VALIDATION.md) for executed results and known limitations. Generated manifests and dataset artifacts remain private runtime files, excluded from Git.


## Day 5 preprocessing boundary

`FoldPreprocessor.fit_transform(fit_view)` fits a fresh `ColumnTransformer` on an isolated fitting `TrainingView`; `transform(validation_view)` reuses that fit without learning statistics or categories. Construct fitting/validation views from persisted fold identities with matching configurations. The wrapper records fitting row IDs and retains no parent dataset or targets. A refit invalidates fitted state before starting. Trusted callers own partition provenance; the wrapper does not verify it. `make_preprocessor(schema)` is the unfitted factory; model code must consume the guarded wrapper output.

Numeric columns use median imputation, retaining all-missing columns with zero, followed by StandardScaler. Constant numeric columns become zero. Categorical and boolean columns use constant missing imputation and one-hot encoding with unknown categories ignored. User categories receive a namespace prefix before imputation, separating literal strings from the missing sentinel. All-missing categorical columns retain one missing category. If every training feature is missing, fitting fails safely. Output order is numeric columns followed by categorical/boolean columns, preserving declared order within each group. Targets are never included.

Training-only category counts include a missing category only when present. Enforce at most 100 categories per column and 2,048 total encoded features. The 512 MiB budget reserves `(fit_rows + transform_rows) * encoded_width * (8 + 8 + 4) * 3` bytes: float64 working/copy buffers, a float32 cast buffer, and a three-times safety factor. Fit admission uses `transform_rows = fit_rows`. Each later transform checks its row count against fitted width before encoder allocation. Realized width is checked after fit and matrix shape/budget after transform, before explicit sparse-to-dense conversion. Outputs are finite float64 by default; requesting float32 also checks its finite range before casting.

The estimate assumes serial processing with one retained fit matrix; callers must release prior validation outputs before producing another. It is not an OS memory quota and does not cover model-specific allocations or arbitrary matrices retained by a caller. Process RSS enforcement and resource-pressure recovery remain future worker work. No candidate training, MLP integration, holdout scoring or performance benchmark is claimed by these unit checks.

## Day 6 metrics and Dummy CV

Construct `TrainingContext(training_from_manifest(configured, manifest), manifest)` at the trusted data boundary, then call `evaluate_candidate(context, RunConfig())`. The context has training records and split metadata only, never holdout contents or a holdout path. The evaluator verifies the manifest checksum, configuration digest, exact ordered training IDs and split seed. It maps original global IDs to training-only positions and reuses every persisted outer fold without resplitting. Source-content provenance remains the responsibility of `training_from_manifest`; constructing a view manually is not proof of provenance.

Each fold fits a fresh guarded `FoldPreprocessor` and `DummyClassifier(strategy="prior")` or `DummyRegressor(strategy="mean")` on the complete outer fitting partition. Validation transforms reuse those fitted statistics. Classification explicitly selects the probability column corresponding to encoded label 1 and predicts 1 at probability **>=0.5**, including ties. No threshold tuning is performed. CV is serial with BLAS bounded by the run's compute-thread setting and OpenMP bounded to one. Fit timing includes preprocessing and estimator fitting; score timing includes validation transformation, prediction and metrics. Total wall time is separate. No API endpoint invokes this routine yet; future execution belongs in the separate worker.

`score_predictions` returns finite scalars or null values with reasons. Precision, recall and F1 use their own denominators; no positive predictions with actual positives gives F1=0, recall=0 and null precision. Confusion matrix rows are actual labels, columns predicted labels, both ordered `(0, 1)`. ROC-AUC and average precision require both labels and probability scores; AP is non-interpolated average precision, not trapezoidal PR area. Score vectors must align, be finite, lie in [0,1] and agree with fixed-threshold predictions. Regression reports MAE, RMSE and R2; R2 is null for constant targets or fewer than two samples. Invalid inputs or unrepresentable arithmetic fail rather than returning NaN/inf.

Freeze `RunConfig.primary_metric` before evaluation: `f1` (default) or `average_precision` for binary classification, `rmse` (default) or `mae` for regression. Larger classification scores are better; smaller RMSE/MAE are better. Every expected fold must finish and have a finite primary score to be eligible. Undefined secondary precision never invalidates a finite F1 baseline. Each summary uses the arithmetic mean and population standard deviation (`ddof=0`) over every required fold; if a metric is undefined in any fold, its summary is null, with valid-fold count and reason. Failed/missing/repeated folds never yield partial ranking means. Safe fold errors omit raw exception text; detailed durable diagnostics are future worker/tracking work.

Verification:

```powershell
uv run --locked pytest tests/unit/test_metrics.py -q
uv run --locked pytest tests/integration/test_baseline_cv.py -q
```

These small offline fixtures verify mechanics and exact rerun metrics, not benchmark performance, named-demo baseline wins, hard runtime/RSS enforcement, tracking, a durable leaderboard or final holdout evaluation.

## Day 10 classical suite

The closed registry contains Dummy, LogisticRegression or Ridge, RandomForest, and HistGradientBoosting for the appropriate task. LogisticRegression uses `max_iter=1000`; Ridge uses `alpha=1` and the dense `svd` solver; forests use 100 trees, maximum depth 16, minimum leaf size 2 and `n_jobs=1`. HGB uses 100 iterations with `early_stopping=False`. Randomized estimators receive the fixed model seed. Every model uses a fresh guarded dense preprocessor fitted on the outer training fold; binary probabilities explicitly select encoded positive label 1.

The spawned worker accepts only an internally prepared `PreparedExperiment` and `RunConfig`, checks their experiment, configuration, split and run metadata against the queued immutable record, and passes only the training view and split metadata to the child. This is a trusted internal boundary, not an upload endpoint or an independent verification of manually constructed training contents. The context must originate from `prepare_experiment` / `training_from_manifest`; persisted raw dataset loading remains future work. A supervisor instance is supplied one prepared experiment and fails closed if it claims a different one. The suite runs serially, checks cancellation between folds and candidates, records separate fold fit and score times, and returns failed folds with safe codes and ineligible candidates. The supervisor discards cancelled or stale results.

Results currently exist only in the supervisor's memory; a completed job means execution completed, not that candidates are durably published. Persistent candidate bundles, MLflow tracking, leaderboard comparisons, per-fold deadline enforcement and end-to-end dataset storage remain future work. No holdout evaluation or named-dataset performance claim follows from these synthetic fixtures.

## Day 20 reproducibility and seed interpretation

### Reproducibility and metric tolerance bounds (D20a)

Complete repeated CV under an identical locked environment, threads, seeds, and configurations is evaluated against deterministic metric tolerance bounds:

- **Metric tolerance:** Absolute deviation $\le 1\times 10^{-6}$ or relative deviation $\le 1\times 10^{-5}$ for all fold metrics, candidate summary means, summary standard deviations, and diagnostic prediction/residual points. Each value passes when `abs(a-b) <= 1e-6` or `abs(a-b)/max(abs(a),abs(b)) <= 1e-5` (relative deviation is zero when both are zero). Maxima are reported independently, not used as a combined pass criterion.
- **Timing exclusion:** Fit wall seconds, score wall seconds, and total candidate seconds are strictly excluded from tolerance checks. CPU execution time naturally fluctuates with OS thread scheduling, frequency scaling, and background processes. Total timing is checked positive and finite; fold timings are checked nonnegative and finite.
- **Identity equality:** Repeated runs require exact string equality for split manifest checksum (`split_sha256`), dataset configuration digest (`config_sha256`) bound to the split, full `RunConfig`, model family, model seed, task type, primary metric, optimization direction, and expected fold index sequence `(0, 1, 2, 3, 4)`.
- **Complete fold coverage:** Every required fold must complete with valid status. Incomplete or failed folds invalidate the candidate. Validation row IDs per fold must match the frozen split manifest exactly.
- **Actual observed deviation:** In the locked local execution environment (Windows x86_64, Python 3.12, PyTorch 2.14.1+cpu, scikit-learn 1.9.1), repeated CV across all ten supported model families (five binary classification, five regression) observed an actual maximum absolute deviation of **0.0** and maximum relative deviation of **0.0** (equal compared values; this does not establish bitwise identity of models). This actual measurement is recorded rather than promising cross-platform or cross-architecture bitwise identity, as differing CPU microarchitectures or BLAS implementations may introduce minor rounding divergence within the $1\times 10^{-6}$ / $1\times 10^{-5}$ tolerance.
- **Holdout boundary:** Synthetic fixture creation, validation and split construction precede the training boundary and may inspect the synthetic dataset. Training-view construction indexes guarded rows and targets only for training IDs; CV receives a training-only view and split metadata, with no holdout values or path. The index guard checks direct indexing, not every possible tuple access method; this is not proof that all possible accesses are intercepted.

Verification command:
```powershell
uv run pytest tests/integration/test_reproducibility.py -q
```

### Split seeds versus model seeds (D20b)

ModelArena maintains a strict conceptual and operational separation between dataset split seeds and estimator model seeds:

1. **Split seed (`split_seed`):**
   - Controls dataset partitioning: the 20% holdout split, outer cross-validation folds, and inner early-stopping splits for MLP models.
   - Frozen into the immutable `SplitManifest`.
   - Fixed at `split_seed=42` across all candidate models and benchmark workloads for a dataset. Changing feature selection, positive label polarity, primary metric, or model seed never re-partitions data.
2. **Model seed (`model_seed`):**
   - Controls pseudo-random number generation internal to the estimators: random tree feature selection and sample bootstrapping (`RandomForest`), stochastic gradient descent batch ordering and weight initialization (`MLP`), and solver initialization (`LogisticRegression`).
   - For MLP models, each fold derives a distinct deterministic seed via `derive_fold_seed(model_seed, family, fold_index)`.
   - Varies across trials in seed studies to observe model variance on fixed data geometry, but never alters fold assignments or creates a fresh holdout partition.

### Three-model-seed study (42/43/44 at provisional T=4)

A fixed-fold sensitivity study evaluated one representative randomized classical estimator (`RandomForest`) and neural estimator (`MLP`) on small both-task fixtures (100 rows, 5 folds, `split_seed=42`) using provisional thread limit $T=4$:

| Task | Family | Seed 42 Mean | Seed 43 Mean | Seed 44 Mean | Mean of Means | Std of Means | Spread (Max - Min) |
|---|---|---|---|---|---|---|---|
| Binary Classification | `random_forest` (F1) | 0.8387 | 0.8247 | 0.8398 | 0.8344 | 0.0069 | 0.0152 |
| Binary Classification | `mlp` (F1) | 0.7926 | 0.8172 | 0.7990 | 0.8030 | 0.0104 | 0.0246 |
| Regression | `random_forest` (RMSE) | 0.2960 | 0.2946 | 0.2893 | 0.2933 | 0.0029 | 0.0067 |
| Regression | `mlp` (RMSE) | 0.6130 | 0.6949 | 0.6836 | 0.6638 | 0.0362 | 0.0819 |

Observations:
- On identical fold boundaries, varying the model seed produces measurable, bounded variation in primary metric performance (spread $\sim 0.015$–$0.025$ in classification F1, $\sim 0.007$–$0.082$ in regression RMSE).
- In this fixture the random forest had a smaller spread than the MLP. Three seeds do not establish a general causal explanation or guarantee this ordering on other data.
- The seed study receives a training-only view; see the holdout boundary above. This study measures sensitivity to changed model seeds and is not a deterministic replay.

Execution command:
```powershell
uv run python -m scripts.benchmark --stage seeds
```

### Frozen Day 21 workloads and policy assertions

The following workload descriptions and policy requirements prepare Day 21. They do not constitute executed trials or an implemented thread-comparison enforcement mechanism; Day 21 must verify the actual workload identities and enforce the fixed seed:

1. **Workload BC-classical:** Bundled Breast Cancer training partition (455 training rows), 5-fold CV for `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier`.
2. **Workload Housing-classical:** California Housing training partition, 5-fold CV for `DummyRegressor`, `Ridge`, `RandomForestRegressor`, and `HistGradientBoostingRegressor`.
3. **Workload BC-small-MLP:** Outer fold 0 of Breast Cancer training partition with inner early-stopping split, default 64/32 architecture, batch size 32, Adam optimizer ($1\times 10^{-3}$ learning rate), maximum 100 epochs, patience 10.
4. **Policy Assertion — Fixed Model Seed:** **All thread scaling trials across $T \in \{2, 4, 6\}$ MUST use fixed `model_seed=42`.** Varying model seeds across thread counts would confound execution runtime and CPU utilization with stochastic model trajectory shifts.
5. **Policy Assertion — Deterministic Rerun Tolerance:** Repeated runs under identical thread counts and settings require metric tolerance $\le 1\times 10^{-6}$ absolute or $\le 1\times 10^{-5}$ relative, with execution timings excluded.
6. **Execution status (2026-12-19):** Completed under Light G3 (`L-G3a` + `L-G3b`, 27/27 trials, `work_equivalence_audit.passed = true`); see [VALIDATION.md](VALIDATION.md) for measured medians, IQR, peak RSS, API latency, and conservative `provisional T=4 / 4.0 GiB` policy record.
