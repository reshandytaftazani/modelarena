"""Integration, leakage, determinism, tracking, API, and refit tests for P1.1 nested tuning."""

from dataclasses import asdict, replace
import json
import multiprocessing
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient
import numpy as np
import pytest
from sklearn.linear_model import Ridge

from apps.api.database.repository import JobRepository, WorkerIdentity
from apps.api.main import create_app
from apps.api.services import datasets, finalization, workflow
from apps.api.services.finalization import compute_candidate_digest
from apps.api.services.reports import verify_report_zip
from apps.api.workers.supervisor import WorkerSupervisor
from ml.contracts import (
    DEFAULT_TUNING_INNER_FOLDS,
    MAX_TUNING_CONFIGS,
    DatasetConfig,
    FeatureColumn,
    FeatureSchema,
    FeatureType,
    FoldTuningResult,
    FrozenSelection,
    ResourceLimits,
    RunConfig,
    TaskType,
    TrainingContext,
    TuningConfig,
    TuningTrial,
    run_config_dict,
)
from ml.data.csv_io import validate_csv
from ml.data.splits import create_split, training_from_manifest
from ml.data.validation import configure_dataset
from ml.models.classical import classical_param_space, make_classical, validate_classical_params
from ml.preprocessing.factory import FoldPreprocessor
from ml.tracking.manifest import canonical_bytes, digest_bytes
from ml.tracking.publication import stage_attempt
from ml.training.classical_suite import SuiteCancelled, evaluate_classical_suite
from ml.training.cv import compare_candidates, evaluate_candidate
from ml.training.mlp_loop import TrainingCancelled
from ml.training.refit import candidate_from_dict, freeze_refit, refit_selected


def _make_poisoned_context(
    tmp_path: Path,
    task: TaskType,
    row_count: int = 120,
    seed: int = 123,
) -> tuple[TrainingContext, Path, DatasetConfig]:
    """Build mixed-type synthetic data with PoisonHoldout guarding every holdout row."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 2.0, size=row_count)
    x2 = rng.normal(0.0, 1.5, size=row_count)
    cats = ["alpha", "beta", "gamma"]
    cat_vals = [cats[i % 3] for i in range(row_count)]
    cat_effect = np.array([1.2 if c == "alpha" else -1.2 if c == "gamma" else 0.0 for c in cat_vals])
    latent = 1.8 * x1 - 0.9 * x2 + cat_effect + rng.normal(0.0, 0.4, size=row_count)

    csv_path = tmp_path / f"nested_tuning_{task.value}_{row_count}.csv"
    lines = ["num_a,num_b,cat_c,target"]
    for i in range(row_count):
        target_val = ("yes" if latent[i] > 0.0 else "no") if task == TaskType.BINARY_CLASSIFICATION else f"{latent[i]:.6f}"
        lines.append(f"{x1[i]:.6f},{x2[i]:.6f},{cat_vals[i]},{target_val}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    config = DatasetConfig(
        task=task,
        target="target",
        features=FeatureSchema((
            FeatureColumn("num_a", FeatureType.NUMERIC),
            FeatureColumn("num_b", FeatureType.NUMERIC),
            FeatureColumn("cat_c", FeatureType.CATEGORICAL),
        )),
        positive_label="yes" if task == TaskType.BINARY_CLASSIFICATION else None,
    )
    parsed = validate_csv(csv_path, ResourceLimits(), expected_root=tmp_path)
    split = create_split(parsed, config, RunConfig(split_seed=42))
    configured = configure_dataset(parsed, config)

    class PoisonHoldout(tuple):
        def __getitem__(self, index):
            if index in split.holdout_row_ids:
                raise AssertionError(f"Nested tuning attempted forbidden holdout access on row {index}")
            return super().__getitem__(index)

    guarded = replace(
        configured,
        rows=PoisonHoldout(configured.rows),
        targets=PoisonHoldout(configured.targets),
    )
    training = training_from_manifest(guarded, split)
    return TrainingContext(training, split), csv_path, config


def test_tuning_config_and_closed_param_grids_enforce_hard_caps():
    assert MAX_TUNING_CONFIGS == 12
    assert DEFAULT_TUNING_INNER_FOLDS == 3
    default_run = RunConfig()
    assert default_run.tuning is None

    valid = TuningConfig(max_configs=12, inner_folds=3)
    assert valid.max_configs == 12
    assert valid.inner_folds == 3

    for bad_configs in (0, -1, 13, 100, True, False, 4.0):
        with pytest.raises(ValueError):
            TuningConfig(max_configs=bad_configs)  # type: ignore[arg-type]

    for bad_folds in (1, 0, 6, True, 3.0):
        with pytest.raises(ValueError):
            TuningConfig(inner_folds=bad_folds)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        RunConfig(tuning="invalid")  # type: ignore[arg-type]

    # Closed typed parameter grids per task & family; dummy has empty grid.
    assert classical_param_space(TaskType.BINARY_CLASSIFICATION, "dummy") == {}
    assert classical_param_space(TaskType.REGRESSION, "dummy") == {}

    for task, families in (
        (TaskType.BINARY_CLASSIFICATION, ("logistic", "random_forest", "hist_gradient_boosting")),
        (TaskType.REGRESSION, ("ridge", "random_forest", "hist_gradient_boosting")),
    ):
        for family in families:
            space = classical_param_space(task, family)
            assert space
            total = 1
            for name, values in space.items():
                assert isinstance(name, str) and name
                assert isinstance(values, tuple) and len(values) >= 2
                assert "n_jobs" not in space
                assert "early_stopping" not in space
                assert "solver" not in space
                for val in values:
                    assert val is None or type(val) in (int, float, str)
                total *= len(values)
            assert total >= MAX_TUNING_CONFIGS

            # Valid closed sample constructs model keeping locked invariants.
            sample = {k: v[0] for k, v in space.items()}
            validated = validate_classical_params(task, family, sample)
            assert validated == sample
            model = make_classical(task, family, 42, validated, compute_threads=4)
            if family == "random_forest":
                assert max(space["n_estimators"]) <= 100
                assert max(space["max_depth"]) <= 16
                assert model.n_jobs == 4
            if family == "hist_gradient_boosting":
                assert max(space["max_iter"]) <= 100
                assert model.early_stopping is False
            if family == "ridge":
                assert model.solver == "svd"

    # Contract invariants on TuningTrial & FoldTuningResult.
    with pytest.raises(ValueError):
        TuningTrial(1, (("alpha", 1.0),), 0.5, None)
    with pytest.raises(ValueError):
        TuningTrial(1, (("alpha", 1.0),), None, 0.1)
    with pytest.raises(ValueError):
        FoldTuningResult(
            strategy="nested_randomized_search_cv",
            metric="rmse",
            direction="maximize",
            inner_folds=3,
            configs_evaluated=1,
            search_seed=1,
            inner_split_seed=2,
            best_params=(("alpha", 1.0),),
            best_inner_score=0.5,
            best_inner_std=0.1,
            trials=(TuningTrial(1, (("alpha", 1.0),), 0.5, 0.1),),
        )
    with pytest.raises(ValueError):
        FoldTuningResult(
            strategy="nested_randomized_search_cv",
            metric="f1",
            direction="maximize",
            inner_folds=3,
            configs_evaluated=1,
            search_seed=1,
            inner_split_seed=2,
            best_params=(("C", 1.0),),
            best_inner_score=0.9,
            best_inner_std=0.0,
            trials=(TuningTrial(1, (("C", 1.0),), 0.8, 0.0),),
        )
    with pytest.raises(ValueError):
        FoldTuningResult(
            strategy="nested_randomized_search_cv",
            metric="f1",
            direction="maximize",
            inner_folds=3,
            configs_evaluated=1,
            search_seed=1,
            inner_split_seed=2,
            best_params=(("C", 1.0),),
            best_inner_score=0.9,
            best_inner_std=0.05,
            trials=(TuningTrial(1, (("C", 1.0),), 0.9, 0.01),),
        )

    # Reject unknown params, disallowed values, booleans masquerading as ints, or code strings.
    with pytest.raises(ValueError):
        validate_classical_params(TaskType.REGRESSION, "ridge", {"alpha": 1.0, "solver": "lsqr"})
    with pytest.raises(ValueError):
        validate_classical_params(TaskType.REGRESSION, "ridge", {"alpha": 999999.0})
    with pytest.raises(ValueError):
        validate_classical_params(TaskType.REGRESSION, "random_forest", {"n_jobs": -1})
    with pytest.raises(ValueError):
        validate_classical_params(TaskType.REGRESSION, "random_forest", {"min_samples_leaf": True})
    with pytest.raises(ValueError):
        validate_classical_params(TaskType.REGRESSION, "hist_gradient_boosting", {"early_stopping": True})
    with pytest.raises(ValueError):
        validate_classical_params(TaskType.BINARY_CLASSIFICATION, "dummy", {"strategy": "most_frequent"})
    with pytest.raises(ValueError):
        make_classical(TaskType.BINARY_CLASSIFICATION, "logistic", 42, {"C": "__import__('os')"})


@pytest.mark.parametrize(
    "task,family,metric",
    [
        (TaskType.BINARY_CLASSIFICATION, "logistic", "f1"),
        (TaskType.BINARY_CLASSIFICATION, "random_forest", "average_precision"),
        (TaskType.BINARY_CLASSIFICATION, "hist_gradient_boosting", "f1"),
        (TaskType.REGRESSION, "ridge", "rmse"),
        (TaskType.REGRESSION, "random_forest", "mae"),
        (TaskType.REGRESSION, "hist_gradient_boosting", "rmse"),
    ],
)
def test_nested_tuning_is_strictly_inner_fold_leakage_free_and_deterministic(
    tmp_path, task, family, metric, monkeypatch
):
    context, _, _ = _make_poisoned_context(tmp_path, task, row_count=120)
    fit_history: list[set[int]] = []
    original_fit = FoldPreprocessor.fit

    def spy_fit(self, data):
        row_set = set(data.row_ids)
        assert row_set.isdisjoint(context.split.holdout_row_ids)
        fit_history.append(row_set)
        return original_fit(self, data)

    monkeypatch.setattr(FoldPreprocessor, "fit", spy_fit)

    tuning = TuningConfig(max_configs=4, inner_folds=3)
    run = RunConfig(
        family=family,
        split_seed=42,
        model_seed=42,
        primary_metric=metric,
        limits=ResourceLimits(compute_threads=2),
        tuning=tuning,
    )

    first = evaluate_candidate(context, run)
    first_fits = list(fit_history)
    fit_history.clear()
    second = evaluate_candidate(context, run)

    assert first.eligible and second.eligible
    assert len(first.folds) == context.split.fold_count
    assert len({t.params for f in first.folds for t in f.tuning.trials}) <= tuning.max_configs

    # Strict determinism across repeated runs (0.0 metric and param deviation).
    for f1, f2 in zip(first.folds, second.folds, strict=True):
        assert f1.tuning is not None and f2.tuning is not None
        assert f1.tuning == f2.tuning
        assert f1.tuning.strategy == "nested_randomized_search_cv"
        assert f1.tuning.metric == metric
        assert f1.tuning.direction == first.direction
        assert 2 <= f1.tuning.inner_folds <= tuning.inner_folds
        assert 1 <= f1.tuning.configs_evaluated <= tuning.max_configs
        assert len(f1.tuning.trials) == f1.tuning.configs_evaluated
        assert f1.tuning.trials[0].params == f1.tuning.best_params
        # Every best param must belong to the closed typed grid.
        validate_classical_params(task, family, dict(f1.tuning.best_params))
        assert f1.metrics == f2.metrics

    # Verify every FoldPreprocessor.fit call inside each outer fold respected fold boundaries:
    # per outer fold: (configs_evaluated * inner_folds) strictly proper subsets of outer fit + 1 exact outer fit.
    cursor = 0
    for frozen, fold_res in zip(context.split.folds, first.folds, strict=True):
        assert fold_res.tuning is not None
        outer_fit_set = set(frozen.fit_row_ids)
        outer_val_set = set(frozen.validation_row_ids)
        inner_count = fold_res.tuning.configs_evaluated * fold_res.tuning.inner_folds
        inner_calls = first_fits[cursor : cursor + inner_count]
        outer_refit_call = first_fits[cursor + inner_count]
        cursor += inner_count + 1

        assert len(inner_calls) == inner_count
        for seen_rows in inner_calls:
            assert seen_rows < outer_fit_set  # strict proper subset of outer training fold
            assert seen_rows.isdisjoint(outer_val_set)
            assert seen_rows.isdisjoint(context.split.holdout_row_ids)
        assert outer_refit_call == outer_fit_set
        assert outer_refit_call.isdisjoint(outer_val_set)
    assert cursor == len(first_fits)

    # JSON serialization without NaN/Inf.
    json.dumps(asdict(first), allow_nan=False)


def test_forest_search_and_refit_share_one_thread_budget(tmp_path, monkeypatch):
    from sklearn.model_selection import RandomizedSearchCV
    from threadpoolctl import threadpool_info
    from tests.integration.test_refit import make_selection

    context, _, _ = _make_poisoned_context(tmp_path, TaskType.BINARY_CLASSIFICATION)
    run = RunConfig(family="random_forest", limits=ResourceLimits(compute_threads=2),
                    tuning=TuningConfig(max_configs=1, inner_folds=2))
    calls = []
    original = RandomizedSearchCV.fit

    def inspect(search, *args, **kwargs):
        calls.append((search.n_jobs, search.estimator.named_steps["model"].n_jobs))
        assert all(pool["num_threads"] == 1 for pool in threadpool_info())
        return original(search, *args, **kwargs)

    monkeypatch.setattr(RandomizedSearchCV, "fit", inspect)
    candidate = evaluate_candidate(context, run)
    plan = freeze_refit(context, make_selection(context, candidate), candidate)
    live = refit_selected(context, plan, candidate)
    assert live.model.n_jobs == 2
    assert calls == [(1, 2)] * (context.split.fold_count + 1)


def test_family_budget_spans_outer_folds_and_final_refit(tmp_path, monkeypatch):
    import ml.training.cv as cv

    context, _, _ = _make_poisoned_context(tmp_path, TaskType.BINARY_CLASSIFICATION)
    run = RunConfig(family="logistic", tuning=TuningConfig(max_configs=12, inner_folds=2))
    split_seeds = []
    real_splits = cv._inner_cv_splits

    def record_splits(fit, requested_folds, seed):
        split_seeds.append(seed)
        return real_splits(fit, requested_folds, seed)

    monkeypatch.setattr(cv, "_inner_cv_splits", record_splits)
    candidate = evaluate_candidate(context, run)
    assert candidate.eligible
    _, refit = cv.tune_classical_fold(
        context.training, family=run.family, model_seed=run.model_seed,
        primary_metric=candidate.primary_metric, tuning=run.tuning, limits=run.limits,
        scope_label="final_refit",
    )
    searches = [f.tuning for f in candidate.folds] + [refit]
    assert len(set(split_seeds)) == len(searches)
    assert [s.inner_split_seed for s in searches] == split_seeds
    with pytest.raises(ValueError):
        replace(refit, inner_split_seed=True)
    assert all(len(s.trials) == 12 for s in searches)
    assert len({t.params for s in searches for t in s.trials}) == 12


def test_outer_validation_perturbation_cannot_change_inner_tuning_selection(tmp_path):
    """Adversarial leakage proof: corrupting fold 0 outer-val labels never alters fold 0 tuning."""
    context, _, _ = _make_poisoned_context(tmp_path, TaskType.REGRESSION, row_count=120)
    run = RunConfig(
        family="ridge",
        split_seed=42,
        model_seed=77,
        primary_metric="rmse",
        limits=ResourceLimits(compute_threads=2),
        tuning=TuningConfig(max_configs=6, inner_folds=3),
    )

    baseline = evaluate_candidate(context, run)
    assert baseline.eligible

    # Corrupt outer validation targets of fold 0 massively while keeping fold 0 fit rows untouched.
    fold0_val_ids = set(context.split.folds[0].validation_row_ids)
    perturbed_targets = tuple(
        (target + 10_000.0) if row_id in fold0_val_ids else target
        for row_id, target in zip(context.training.row_ids, context.training.targets, strict=True)
    )
    perturbed_training = replace(context.training, targets=perturbed_targets)
    perturbed_context = TrainingContext(perturbed_training, context.split)

    perturbed = evaluate_candidate(perturbed_context, run)
    assert perturbed.eligible

    # Fold 0 inner tuning must be bit-for-bit identical despite corrupted fold 0 outer validation.
    assert perturbed.folds[0].tuning == baseline.folds[0].tuning
    # Meanwhile outer validation RMSE of fold 0 obviously spiked (proving the perturbation was active).
    base_rmse = baseline.folds[0].metrics.get("rmse").value
    pert_rmse = perturbed.folds[0].metrics.get("rmse").value
    assert base_rmse is not None and pert_rmse is not None
    assert pert_rmse > base_rmse + 1000.0


def test_default_p0_runs_remain_untuned_and_compare_rejects_mixed_configs(tmp_path):
    context, _, _ = _make_poisoned_context(tmp_path, TaskType.REGRESSION, row_count=100)
    untuned = evaluate_candidate(context, RunConfig(family="ridge", limits=ResourceLimits(compute_threads=2)))
    tuned = evaluate_candidate(
        context,
        RunConfig(family="ridge", limits=ResourceLimits(compute_threads=2), tuning=TuningConfig(max_configs=4)),
    )
    assert untuned.eligible and all(f.tuning is None for f in untuned.folds)
    assert tuned.eligible and all(f.tuning is not None for f in tuned.folds)

    # Cannot silently mix untuned dummy with tuned ridge in one leaderboard.
    untuned_dummy = evaluate_candidate(context, RunConfig(family="dummy", limits=ResourceLimits(compute_threads=2)))
    with pytest.raises(ValueError):
        compare_candidates(context, (untuned_dummy, tuned))

    # Full tuned suite runs dummy (untuned baseline), 3 tuned classical models, and MLP cleanly.
    tuned_run = RunConfig(limits=ResourceLimits(compute_threads=2, max_epochs=3), tuning=TuningConfig(max_configs=3, inner_folds=2))
    suite = evaluate_classical_suite(context, tuned_run, include_mlp=True)
    by_family = {c.family: c for c in suite}
    assert set(by_family) == {"dummy", "ridge", "random_forest", "hist_gradient_boosting", "mlp"}
    assert all(c.eligible for c in suite)
    assert all(f.tuning is None for f in by_family["dummy"].folds)
    assert all(f.tuning is None for f in by_family["mlp"].folds)
    for fam in ("ridge", "random_forest", "hist_gradient_boosting"):
        assert all(f.tuning is not None and f.tuning.configs_evaluated == 3 for f in by_family[fam].folds)
    comparison = compare_candidates(context, suite)
    assert len(comparison.ranked) == 5 and not comparison.unranked


def test_nested_tuning_adapts_inner_folds_on_small_binary_data_and_honors_cancel(tmp_path, monkeypatch):
    # Tiny binary dataset: 20 rows (6 pos, 14 neg) -> 16 train (5 pos, 11 neg) ->
    # each outer fold fit has 4 positives (< 5), forcing inner_folds=5 to adapt down honestly.
    csv_path = tmp_path / "small_binary.csv"
    lines = ["x,target"]
    for i in range(20):
        label = "pos" if i < 6 else "neg"
        val = float(i) + (100.0 if label == "pos" else 0.0)
        lines.append(f"{val},{label}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    config = DatasetConfig(
        task=TaskType.BINARY_CLASSIFICATION,
        target="target",
        features=FeatureSchema((FeatureColumn("x", FeatureType.NUMERIC),)),
        positive_label="pos",
    )
    parsed = validate_csv(csv_path, ResourceLimits(), expected_root=tmp_path)
    split = create_split(parsed, config, RunConfig(split_seed=42))
    context = TrainingContext(training_from_manifest(configure_dataset(parsed, config), split), split)

    # Request 5 inner folds; minority class in each outer fit is < 5, so inner_folds adapts down honestly.
    run = RunConfig(
        family="logistic",
        limits=ResourceLimits(compute_threads=2),
        tuning=TuningConfig(max_configs=4, inner_folds=5),
    )
    # Also verify multiprocessing.Event.is_set works cleanly inside sklearn clone() (worker contract).
    cancel_event = multiprocessing.Event()
    result = evaluate_candidate(context, run, cancelled=cancel_event.is_set)
    assert result.eligible
    assert all(f.tuning is not None and 2 <= f.tuning.inner_folds < 5 for f in result.folds)

    # Cancellation during inner search via real multiprocessing.Event exits immediately with SuiteCancelled.
    calls = 0

    def cancel_after_two() -> bool:
        nonlocal calls
        calls += 1
        if calls > 2:
            cancel_event.set()
        return cancel_event.is_set()

    with pytest.raises(SuiteCancelled):
        evaluate_candidate(context, run, cancelled=cancel_after_two)

    # Fold deadline timeout during nested tuning yields honest timeout status (never partial ranking).
    import ml.training.cv as cv_module

    base = perf_counter()
    ticks = iter([base, base, base + 999.0, base + 999.0, base + 999.0, base + 999.0])
    monkeypatch.setattr(cv_module, "perf_counter", lambda: next(ticks, base + 999.0))
    timed_out = evaluate_candidate(
        context,
        replace(run, limits=ResourceLimits(compute_threads=2, classical_fold_seconds=1)),
    )
    assert not timed_out.eligible
    assert timed_out.folds[0].status == "timeout"
    assert timed_out.folds[0].error == "fold_timeout"

    # Expire immediately after search, before the outer model is fitted.
    monkeypatch.undo()
    real_tune = cv_module.tune_classical_fold
    post_fit_base = perf_counter()
    clock_state = {"after_tune": False}

    def tune_then_expire(*args, **kwargs):
        out = real_tune(*args, **kwargs)
        clock_state["after_tune"] = True
        return out

    monkeypatch.setattr(cv_module, "tune_classical_fold", tune_then_expire)
    monkeypatch.setattr(
        cv_module,
        "perf_counter",
        lambda: (post_fit_base + 500.0) if clock_state["after_tune"] else post_fit_base,
    )
    post_timed_out = evaluate_candidate(
        context,
        replace(run, limits=ResourceLimits(compute_threads=2, classical_fold_seconds=1)),
    )
    assert not post_timed_out.eligible
    assert post_timed_out.folds[0].status == "timeout"
    assert post_timed_out.folds[0].error == "fold_timeout"


def test_deadline_expires_after_real_outer_fit(tmp_path, monkeypatch):
    import ml.training.cv as cv

    context, _, _ = _make_poisoned_context(tmp_path, TaskType.REGRESSION, row_count=80)
    run = RunConfig(family="ridge", limits=ResourceLimits(classical_fold_seconds=1),
                    tuning=TuningConfig(max_configs=1, inner_folds=2))
    outer_rows = len(context.split.folds[0].fit_row_ids)
    real_fit = Ridge.fit
    elapsed = 0.0

    def fit_then_expire(self, X, y, **kwargs):
        nonlocal elapsed
        model = real_fit(self, X, y, **kwargs)
        if len(y) == outer_rows:
            elapsed += 2.0
        return model

    monkeypatch.setattr(Ridge, "fit", fit_then_expire)
    monkeypatch.setattr(cv, "perf_counter", lambda: elapsed)
    fold = evaluate_candidate(context, run).folds[0]
    assert (fold.status, fold.error, fold.fit_seconds) == ("timeout", "fold_timeout", 2.0)


def test_api_schema_fast_path_manifest_mlflow_and_refit_for_nested_tuning(tmp_path, monkeypatch):
    _, csv_path, config = _make_poisoned_context(tmp_path, TaskType.BINARY_CLASSIFICATION, row_count=100)
    limits = ResourceLimits(compute_threads=2, max_epochs=3)
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    token = "t" * 32
    app = create_app(repo, session_token=token, limits=limits)
    headers = {"X-ModelArena-Token": token}

    with TestClient(app, base_url="http://127.0.0.1", headers=headers) as client:
        with csv_path.open("rb") as f:
            up_resp = client.post("/api/v1/datasets", files={"file": ("data.csv", f, "text/csv")})
        assert up_resp.status_code == 201
        dataset_id = up_resp.json()["dataset_id"]

        cfg_resp = client.post(
            f"/api/v1/datasets/{dataset_id}/configurations",
            json={
                "task": "binary_classification",
                "target": "target",
                "positive_label": "yes",
                "features": [
                    {"name": "num_a", "dtype": "numeric"},
                    {"name": "num_b", "dtype": "numeric"},
                    {"name": "cat_c", "dtype": "categorical"},
                ],
            },
        )
        assert cfg_resp.status_code == 201
        cfg_id = cfg_resp.json()["configuration_id"]

        # Reject >12 configs, <1 configs, booleans, and arbitrary grid payloads safely.
        for bad_tuning in (
            {"max_configs": 13},
            {"max_configs": 0},
            {"max_configs": True},
            {"inner_folds": 1},
            {"inner_folds": 6},
            {"max_configs": 4, "custom_grid": "eval('1+1')"},
        ):
            bad_resp = client.post(
                "/api/v1/experiments",
                json={"configuration_id": cfg_id, "primary_metric": "f1", "tuning": bad_tuning},
            )
            assert bad_resp.status_code == 422
            assert bad_resp.json()["error"]["code"] == "invalid_request"
            assert "eval" not in bad_resp.text

        # Disabled tuning normalizes cleanly to untuned default experiment.
        exp_disabled = client.post(
            "/api/v1/experiments",
            json={"configuration_id": cfg_id, "primary_metric": "f1", "tuning": {"enabled": False}},
        )
        assert exp_disabled.status_code == 201

        # Enabled bounded tuning creates distinct frozen experiment.
        exp_resp = client.post(
            "/api/v1/experiments",
            json={
                "configuration_id": cfg_id,
                "primary_metric": "f1",
                "model_seed": 42,
                "tuning": {"enabled": True, "max_configs": 4, "inner_folds": 3},
            },
        )
        assert exp_resp.status_code == 201
        experiment_id = exp_resp.json()["experiment_id"]
        assert experiment_id != exp_disabled.json()["experiment_id"]

        # Verify fast-path create_experiment matches prepare_experiment fallback for tuned config too.
        prepared, loaded_run = workflow.load_experiment(repo, experiment_id)
        assert loaded_run.tuning == TuningConfig(max_configs=4, inner_folds=3)

        # Run suite, stage manifest + MLflow, publish, and inspect API + MLflow + manifest.
        repo.enqueue_cv(experiment_id, "nested-tuning-job")
        owner = WorkerIdentity("tuning-worker", 1)
        claimed = repo.claim_next(owner, kind="cv")
        assert claimed is not None

        from sklearn.model_selection import StratifiedKFold

        split_seeds = []
        real_split = StratifiedKFold.split

        def record_split(self, *args, **kwargs):
            split_seeds.append(self.random_state)
            return real_split(self, *args, **kwargs)

        monkeypatch.setattr(StratifiedKFold, "split", record_split)
        candidates = evaluate_classical_suite(prepared.context, loaded_run, include_mlp=True)
        comparison = compare_candidates(prepared.context, candidates)
        payload = {
            "pid": 1,
            "workload": "classical",
            "candidates": [{**asdict(c), "eligible": c.eligible} for c in candidates],
            "comparison": {
                "ranked": [
                    {
                        "family": e.candidate.family,
                        "mean": e.mean,
                        "std": e.std,
                        "mean_fit_seconds": e.mean_fit_seconds,
                        "baseline_delta": e.baseline_delta,
                        "tied": e.tied,
                    }
                    for e in comparison.ranked
                ],
                "unranked": [c.family for c in comparison.unranked],
            },
            "observed_threadpools": [],
            "mlp_interop_threads": 1,
        }
        with repo._connection() as db:
            ds_row = db.execute(
                "SELECT d.dataset_id, d.raw_sha256, d.canonical_sha256 "
                "FROM experiments e JOIN configurations c ON c.configuration_id=e.configuration_id "
                "JOIN datasets d ON d.dataset_id=c.dataset_id WHERE e.experiment_id=?",
                (experiment_id,),
            ).fetchone()

        staged = stage_attempt(
            repo.path.parent,
            claimed,
            prepared.context,
            loaded_run,
            dict(ds_row),
            payload,
            telemetry={"wall_seconds": 1.0},
        )
        repo.finish_job(owner, claimed.job_id, claimed.attempt_id, state="completed", stage="completed", publication=staged)

        # 1. Manifest records run_config.tuning and per-fold best inner params + inner CV scores.
        published = repo.read_published_results(claimed.job_id)
        reloaded = tuple(candidate_from_dict(c) for c in published["candidates"])
        replay = compare_candidates(prepared.context, reloaded)
        assert len(replay.ranked) == 5
        assert [(e.candidate.family, e.mean, e.std, e.baseline_delta, e.tied) for e in replay.ranked] == [
            (e.candidate.family, e.mean, e.std, e.baseline_delta, e.tied) for e in comparison.ranked
        ]
        dummy = next(c for c in reloaded if c.family == "dummy")
        logistic = next(c for c in reloaded if c.family == "logistic")
        other = replace(dummy, run_config=replace(dummy.run_config, tuning=TuningConfig(max_configs=2)))
        with pytest.raises(ValueError, match="Incompatible candidate"):
            compare_candidates(prepared.context, (other, logistic))

        manifest = published["manifest"]
        recorded = {
            (c["family"], f["fold_index"]): f["tuning"]["inner_split_seed"]
            for c in manifest["candidates"] for f in c["folds"] if "tuning" in f
        }
        assert len(recorded) == 3 * prepared.context.split.fold_count
        assert list(recorded.values()) == split_seeds
        assert recorded == {
            (c.family, f.fold_index): f.tuning.inner_split_seed
            for c in reloaded for f in c.folds if f.tuning is not None
        }
        assert manifest["run_config"]["tuning"] == {"max_configs": 4, "inner_folds": 3}
        assert "nested tuning: inner fit" in manifest["preprocessing"]["fit_scope"]
        logistic_manifest = next(c for c in manifest["candidates"] if c["family"] == "logistic")
        assert len(logistic_manifest["folds"]) == prepared.context.split.fold_count
        for fold in logistic_manifest["folds"]:
            t = fold["tuning"]
            assert t["strategy"] == "nested_randomized_search_cv"
            assert t["configs_evaluated"] == 4
            assert t["best_params"]
            assert np.isfinite(t["best_inner_score"])
            assert len(t["trials"]) == 4

        # 2. MLflow records tuning params on candidate run + best inner params & inner CV score on fold runs.
        mlflow_client = MlflowClient(tracking_uri="sqlite:///" + (tmp_path / "mlflow.sqlite3").as_posix())
        mlflow_runs = mlflow_client.search_runs(
            [mlflow_client.get_experiment_by_name("modelarena-" + experiment_id).experiment_id]
        )
        assert recorded == {
            (r.data.tags["modelarena.family"], int(r.data.tags["modelarena.fold_index"])):
                int(r.data.params["tuning_inner_split_seed"])
            for r in mlflow_runs if "tuning_search_seed" in r.data.params
        }
        logistic_cand_run = next(
            r for r in mlflow_runs
            if r.data.tags.get("modelarena.kind") == "candidate" and r.data.tags.get("modelarena.family") == "logistic"
        )
        assert logistic_cand_run.data.params["tuning_strategy"] == "nested_randomized_search_cv"
        assert logistic_cand_run.data.params["tuning_max_configs"] == "4"
        assert logistic_cand_run.data.params["tuning_inner_folds"] == "3"

        logistic_fold_runs = [
            r for r in mlflow_runs
            if r.data.tags.get("modelarena.kind") == "fold" and r.data.tags.get("modelarena.family") == "logistic"
        ]
        assert len(logistic_fold_runs) == prepared.context.split.fold_count
        for fr in logistic_fold_runs:
            assert fr.data.params["tuning_configs_evaluated"] == "4"
            logged_params = json.loads(fr.data.params["tuning_best_params"])
            validate_classical_params(TaskType.BINARY_CLASSIFICATION, "logistic", logged_params)
            assert "inner_cv_best_score" in fr.data.metrics
            assert "inner_cv_best_std" in fr.data.metrics

        # 3. GET /api/v1/candidates/{id} exposes typed run_config.tuning and per-fold tuning cleanly.
        lb = client.get(f"/api/v1/experiments/{experiment_id}/leaderboard").json()
        logistic_entry = next(e for e in lb["ranked"] if e["family"] == "logistic")
        cand_resp = client.get(f"/api/v1/candidates/{logistic_entry['candidate_id']}")
        assert cand_resp.status_code == 200
        cand_json = cand_resp.json()
        assert cand_json["config_sha256"] == digest_bytes(canonical_bytes(cand_json["run_config"]))
        assert cand_json["run_config"]["tuning"] == {"max_configs": 4, "inner_folds": 3}
        assert cand_json["folds"][0]["tuning"]["configs_evaluated"] == 4
        fixed_candidates = {}
        for family in ("dummy", "mlp"):
            entry = next(e for e in lb["ranked"] if e["family"] == family)
            fixed = client.get(f"/api/v1/candidates/{entry['candidate_id']}").json()
            fixed_candidates[family] = fixed
            assert fixed["config_sha256"] == digest_bytes(canonical_bytes(fixed["run_config"]))
            assert "experiment_tuning" not in fixed
            assert "tuning" not in fixed["run_config"]
            assert all("tuning" not in f for f in fixed["folds"])

        # A fixed candidate remains finalizable using its original public digest.
        mlp = fixed_candidates["mlp"]
        selection, _ = finalization.reserve(
            repo, experiment_id, mlp["candidate_id"], mlp["candidate_digest"],
            acknowledge=True, idempotency_key="fixed-in-tuned-experiment",
        )
        assert selection.family == "mlp"

        # 4. Finalization refit deserializes tuned candidate cleanly, validates params, and refits deterministically.
        raw_logistic = next(c for c in published["candidates"] if c["family"] == "logistic")
        reconstructed = candidate_from_dict(raw_logistic)
        assert reconstructed.eligible
        assert reconstructed.run_config is not None and reconstructed.run_config.tuning == TuningConfig(max_configs=4, inner_folds=3)
        assert all(f.tuning is not None for f in reconstructed.folds)

        score = next(s.mean for s in reconstructed.summary if s.name == reconstructed.primary_metric)
        assert score is not None
        cfg_hash = digest_bytes(canonical_bytes(asdict(reconstructed.run_config)))
        digest = compute_candidate_digest(
            logistic_entry["candidate_id"],
            "logistic",
            prepared.context.split.manifest_sha256,
            cfg_hash,
            reconstructed.primary_metric,
            score,
            reconstructed.model_seed,
        )
        selection = FrozenSelection(
            "fin-1", "scope-1", experiment_id, logistic_entry["candidate_id"], digest,
            "logistic", TaskType.BINARY_CLASSIFICATION, reconstructed.primary_metric, score,
            reconstructed.direction, prepared.context.split.manifest_sha256, cfg_hash,
            reconstructed.model_seed, limits, "2026-12-20T00:00:00Z",
        )
        plan = freeze_refit(prepared.context, selection, reconstructed)
        refit_seen: list[set[int]] = []
        orig_fit = FoldPreprocessor.fit

        def spy_refit_fit(self, data):
            row_set = set(data.row_ids)
            assert row_set.isdisjoint(prepared.context.split.holdout_row_ids)
            refit_seen.append(row_set)
            return orig_fit(self, data)

        monkeypatch.setattr(FoldPreprocessor, "fit", spy_refit_fit)
        model_a = refit_selected(prepared.context, plan, reconstructed)
        model_b = refit_selected(prepared.context, plan, reconstructed)
        assert model_a.model.get_params() == model_b.model.get_params()
        # Final refit runs inner CV on training rows only, then refits on full training rows (never holdout).
        assert refit_seen[-1] == set(prepared.context.split.train_row_ids)
        assert all(s <= set(prepared.context.split.train_row_ids) for s in refit_seen)
        monkeypatch.undo()
        # Tampered best_params outside closed grid must fail freeze_refit.
        bad_tuning = FoldTuningResult(
            strategy="nested_randomized_search_cv",
            metric="f1",
            direction="maximize",
            inner_folds=3,
            configs_evaluated=1,
            search_seed=1,
            inner_split_seed=2,
            best_params=(("C", 99999.0),),
            best_inner_score=0.9,
            best_inner_std=0.0,
            trials=(TuningTrial(1, (("C", 99999.0),), 0.9, 0.0),),
        )
        tampered = replace(reconstructed, folds=(replace(reconstructed.folds[0], tuning=bad_tuning),) + reconstructed.folds[1:])
        with pytest.raises(ValueError):
            freeze_refit(prepared.context, selection, tampered)


def test_create_experiment_fast_path_parity_with_tuning(tmp_path, monkeypatch):
    """Fast-path create_experiment must match prepare_experiment identically when tuning is enabled."""
    limits = ResourceLimits(compute_threads=2)
    csv_body = "x,y\n" + "\n".join(f"{i * 0.5},{i * 1.5 + 1.0}" for i in range(40)) + "\n"
    config = DatasetConfig(
        TaskType.REGRESSION,
        "y",
        FeatureSchema((FeatureColumn("x", FeatureType.NUMERIC),)),
        None,
        False,
    )
    tuning = TuningConfig(max_configs=6, inner_folds=3)

    def _run(subdir: str, force_fallback: bool):
        repo = JobRepository(tmp_path / subdir / "metadata.sqlite3")
        staged = datasets.upload_root(repo) / "staged.csv"
        staged.write_bytes(csv_body.encode("utf-8"))
        up = datasets.publish_upload(repo, staged, limits)
        cfg = workflow.configure(repo, up["dataset_id"], config, split_seed=42, limits=limits)
        if force_fallback:
            orig = workflow._DEFAULT_PREPARE_EXPERIMENT
            monkeypatch.setattr(workflow, "prepare_experiment", lambda *a, **kw: orig(*a, **kw))
        exp_id = workflow.create_experiment(
            repo, cfg["configuration_id"], "rmse", model_seed=99, limits=limits, tuning=tuning
        )
        with repo._connection() as db:
            row = dict(db.execute(
                "SELECT run_json, payload_sha256, primary_metric, direction, queue_limit "
                "FROM experiments WHERE experiment_id=?",
                (exp_id,),
            ).fetchone())
        return row

    fast_row = _run("fast", force_fallback=False)
    fallback_row = _run("fallback", force_fallback=True)
    assert fast_row == fallback_row
    assert json.loads(fast_row["run_json"])["tuning"] == {"max_configs": 6, "inner_folds": 3}


def test_legacy_pre_p11_untuned_experiment_loads_deduplicates_and_finalizes(tmp_path):
    """Untuned runs omit 'tuning' canonically so pre-P1.1 SQLite rows load and finalize cleanly."""
    _, csv_path, config = _make_poisoned_context(tmp_path, TaskType.REGRESSION, row_count=80)
    limits = ResourceLimits(compute_threads=2, max_epochs=2)
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    staged_up = datasets.upload_root(repo) / "legacy.csv"
    staged_up.write_bytes(csv_path.read_bytes())
    up = datasets.publish_upload(repo, staged_up, limits)
    cfg = workflow.configure(repo, up["dataset_id"], config, split_seed=42, limits=limits)
    exp_id = workflow.create_experiment(repo, cfg["configuration_id"], "rmse", model_seed=42, limits=limits)

    # Canonical untuned run_json must not carry "tuning" (100% identical to pre-P1.1 rows).
    with repo._connection() as db:
        stored_run_json = db.execute("SELECT run_json FROM experiments WHERE experiment_id=?", (exp_id,)).fetchone()[0]
    assert "tuning" not in json.loads(stored_run_json)
    assert "tuning" not in run_config_dict(RunConfig())

    # Loading and deduplicating against the pre-P1.1 row format succeeds cleanly.
    prepared, loaded_run = workflow.load_experiment(repo, exp_id)
    assert loaded_run.tuning is None
    assert workflow.create_experiment(repo, cfg["configuration_id"], "rmse", model_seed=42, limits=limits) == exp_id

    # Publish untuned CV job and verify reserve() + freeze_refit() succeed without "tuning" keys.
    repo.enqueue_cv(exp_id, "legacy-cv")
    owner = WorkerIdentity("legacy-worker", 1)
    claimed = repo.claim_next(owner, kind="cv")
    assert claimed is not None
    candidates = evaluate_classical_suite(prepared.context, loaded_run, include_mlp=True)
    comparison = compare_candidates(prepared.context, candidates)
    payload = {
        "pid": 1,
        "workload": "classical",
        "candidates": [{**asdict(c), "eligible": c.eligible} for c in candidates],
        "comparison": {
            "ranked": [
                {
                    "family": e.candidate.family,
                    "mean": e.mean,
                    "std": e.std,
                    "mean_fit_seconds": e.mean_fit_seconds,
                    "baseline_delta": e.baseline_delta,
                    "tied": e.tied,
                }
                for e in comparison.ranked
            ],
            "unranked": [c.family for c in comparison.unranked],
        },
        "observed_threadpools": [],
        "mlp_interop_threads": 1,
    }
    with repo._connection() as db:
        ds_row = db.execute(
            "SELECT d.dataset_id, d.raw_sha256, d.canonical_sha256 "
            "FROM experiments e JOIN configurations c ON c.configuration_id=e.configuration_id "
            "JOIN datasets d ON d.dataset_id=c.dataset_id WHERE e.experiment_id=?",
            (exp_id,),
        ).fetchone()
    staged = stage_attempt(repo.path.parent, claimed, prepared.context, loaded_run, dict(ds_row), payload, {"wall_seconds": 0.5})
    repo.finish_job(owner, claimed.job_id, claimed.attempt_id, state="completed", stage="completed", publication=staged)

    published = repo.read_published_results(claimed.job_id)
    for cand in published["candidates"]:
        assert "tuning" not in cand["run_config"]
        assert all("tuning" not in f for f in cand["folds"])

    ridge_id = next(c["candidate_id"] for c in staged["candidates"] if c["family"] == "ridge")
    ridge_data = next(c for c in published["candidates"] if c["family"] == "ridge")
    score = next(s["mean"] for s in ridge_data["summary"] if s["name"] == "rmse")
    cfg_hash = next(c["config_sha256"] for c in staged["candidates"] if c["family"] == "ridge")
    token = "t" * 32
    app = create_app(repo, session_token=token, limits=limits)
    with TestClient(app, base_url="http://127.0.0.1", headers={"X-ModelArena-Token": token}) as client:
        response = client.get(f"/api/v1/candidates/{ridge_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["config_sha256"] == cfg_hash == digest_bytes(canonical_bytes(body["run_config"]))
    assert body["run_config"] == ridge_data["run_config"]
    assert body["folds"] == ridge_data["folds"]
    digest = compute_candidate_digest(
        ridge_id, "ridge", prepared.context.split.manifest_sha256, cfg_hash, "rmse", score, 42
    )
    selection, fin_job = finalization.reserve(repo, exp_id, ridge_id, digest, acknowledge=True, idempotency_key="legacy-fin")
    assert selection.candidate_id == ridge_id
    assert fin_job is not None


@pytest.mark.parametrize("method", ["callable", "check_cancelled", "is_cancelled", "cancelled"])
def test_tuned_refit_cancellation_controls(tmp_path, method):
    context, _, _ = _make_poisoned_context(tmp_path, TaskType.REGRESSION, row_count=80)
    run = RunConfig(
        family="ridge",
        limits=ResourceLimits(compute_threads=2),
        tuning=TuningConfig(max_configs=4, inner_folds=3),
    )
    candidate = evaluate_candidate(context, run)
    assert candidate.eligible
    score = next(s.mean for s in candidate.summary if s.name == candidate.primary_metric)
    assert score is not None
    cfg_hash = digest_bytes(canonical_bytes(run_config_dict(run)))
    digest = compute_candidate_digest(
        "cand-ridge", "ridge", context.split.manifest_sha256, cfg_hash, candidate.primary_metric, score, run.model_seed
    )
    selection = FrozenSelection(
        "fin-cancel", "scope-cancel", "exp-cancel", "cand-ridge", digest,
        "ridge", TaskType.REGRESSION, candidate.primary_metric, score,
        candidate.direction, context.split.manifest_sha256, cfg_hash,
        run.model_seed, run.limits, "2026-12-20T00:00:00Z",
    )
    plan = freeze_refit(context, selection, candidate)

    def poll():
        nonlocal calls
        calls += 1
        if method == "check_cancelled":
            if calls >= stop_at:
                raise TrainingCancelled("Stopped via check_cancelled")
            return None
        return calls >= stop_at

    control = poll if method == "callable" else SimpleNamespace(**{method: poll})
    for stop_at in (1, 3):  # Before preprocessing, then during inner tuning.
        calls = 0
        with pytest.raises(TrainingCancelled):
            refit_selected(context, plan, candidate, control=control)
        assert calls == stop_at
    calls, stop_at = 0, float("inf")
    assert refit_selected(context, plan, candidate, control=control).plan == plan


def test_spawned_worker_nested_tuning_finalization_and_offline_report(tmp_path):
    """Real Windows spawn WorkerSupervisor E2E: tuned CV -> finalization -> holdout -> report ZIP."""
    _, csv_path, _ = _make_poisoned_context(tmp_path, TaskType.REGRESSION, row_count=80)
    limits = ResourceLimits(compute_threads=2, max_epochs=2)
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    token = "s" * 32
    app = create_app(repo, session_token=token, limits=limits)
    headers = {"X-ModelArena-Token": token}

    with TestClient(app, base_url="http://127.0.0.1", headers=headers) as client:
        with csv_path.open("rb") as f:
            dataset_id = client.post("/api/v1/datasets", files={"file": ("spawn.csv", f, "text/csv")}).json()["dataset_id"]
        cfg_id = client.post(
            f"/api/v1/datasets/{dataset_id}/configurations",
            json={
                "task": "regression",
                "target": "target",
                "features": [
                    {"name": "num_a", "dtype": "numeric"},
                    {"name": "num_b", "dtype": "numeric"},
                    {"name": "cat_c", "dtype": "categorical"},
                ],
            },
        ).json()["configuration_id"]
        exp_id = client.post(
            "/api/v1/experiments",
            json={
                "configuration_id": cfg_id,
                "primary_metric": "rmse",
                "model_seed": 42,
                "tuning": {"enabled": True, "max_configs": 3, "inner_folds": 2},
            },
        ).json()["experiment_id"]
        cv_job_id = client.post(
            f"/api/v1/experiments/{exp_id}/jobs",
            json={"idempotency_key": "spawn-tuned-cv"},
        ).json()["job_id"]

        # Spawn real worker child for CV and finalization (matching production runner.py dispatch).
        worker = WorkerSupervisor(
            JobRepository(repo.path),
            workload="classical",
            load_from_storage=True,
            claim_all=True,
            limits=limits,
            heartbeat_seconds=0.2,
            sample_seconds=0.1,
            poll_seconds=0.05,
        )
        cv_result = worker.run_once()
        assert cv_result is not None and cv_result.state == "completed"
        assert client.get(f"/api/v1/jobs/{cv_job_id}").json()["state"] == "completed"

        lb = client.get(f"/api/v1/experiments/{exp_id}/leaderboard").json()
        ridge_entry = next(e for e in lb["ranked"] if e["family"] == "ridge")
        cand = client.get(f"/api/v1/candidates/{ridge_entry['candidate_id']}").json()
        assert cand["run_config"]["tuning"] == {"max_configs": 3, "inner_folds": 2}
        assert all(f["tuning"]["configs_evaluated"] == 3 for f in cand["folds"])

        # Reserve finalization over HTTP and run spawned finalization child (tuned refit + holdout).
        fin_resp = client.post(
            f"/api/v1/experiments/{exp_id}/finalization",
            json={
                "candidate_id": cand["candidate_id"],
                "expected_digest": cand["candidate_digest"],
                "acknowledge": True,
                "idempotency_key": "spawn-tuned-fin",
            },
        )
        assert fin_resp.status_code == 202

        fin_result = worker.run_once()
        assert fin_result is not None and fin_result.state == "completed"

        status = client.get(f"/api/v1/experiments/{exp_id}/finalization").json()
        assert status["state"] == "evaluated"
        assert status["result"]["metrics"]["sample_count"] > 0

        report_resp = client.get(f"/api/v1/experiments/{exp_id}/report")
        assert report_resp.status_code == 200
        zip_path = tmp_path / "spawn_tuned_report.zip"
        zip_path.write_bytes(report_resp.content)
        verified = verify_report_zip(zip_path)
        assert verified["manifest"]["status"] == "evaluated"
