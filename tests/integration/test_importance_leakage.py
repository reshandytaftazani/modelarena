"""Leakage, determinism, API, and report integration tests for permutation importance (P1.2)."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pytest

from apps.api.database.repository import JobRepository, WorkerIdentity
from apps.api.main import create_app
from apps.api.services.jobs import prepare_experiment
from apps.api.services.reports import build_report, verify_report_zip
from ml.contracts import (
    DatasetConfig,
    FeatureColumn,
    FeatureSchema,
    FeatureType,
    ResourceLimits,
    RunConfig,
    TaskType,
    TrainingContext,
)
from ml.data.csv_io import validate_csv
from ml.data.splits import create_split, training_from_manifest
from ml.data.validation import configure_dataset
from ml.evaluation.importance import DEFAULT_IMPORTANCE_REPEATS
from ml.preprocessing.factory import FoldPreprocessor
from ml.tracking.publication import stage_attempt
from ml.training.classical_suite import evaluate_classical_suite
from ml.training.cv import compare_candidates, evaluate_candidate


def _make_poisoned_context(tmp_path: Path, task: TaskType, row_count: int = 120) -> tuple[TrainingContext, Path, DatasetConfig]:
    """Create a synthetic dataset with clear signal + noise features and PoisonHoldout isolation."""
    rng = np.random.default_rng(123)
    signal = rng.normal(0.0, 2.0, size=row_count)
    noise = rng.normal(0.0, 1.0, size=row_count)
    cats = ["cat_a", "cat_b", "cat_c"]
    cat_vals = [cats[i % 3] for i in range(row_count)]
    cat_effect = np.array([1.5 if c == "cat_a" else -1.5 if c == "cat_c" else 0.0 for c in cat_vals])
    latent = 2.5 * signal + cat_effect + rng.normal(0.0, 0.25, size=row_count)

    csv_path = tmp_path / f"importance_{task.value}.csv"
    lines = ["signal_num,signal_cat,noise_num,target"]
    for i in range(row_count):
        target_val = ("yes" if latent[i] > 0.0 else "no") if task == TaskType.BINARY_CLASSIFICATION else f"{latent[i]:.6f}"
        lines.append(f"{signal[i]:.6f},{cat_vals[i]},{noise[i]:.6f},{target_val}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    config = DatasetConfig(
        task=task,
        target="target",
        features=FeatureSchema((
            FeatureColumn("signal_num", FeatureType.NUMERIC),
            FeatureColumn("signal_cat", FeatureType.CATEGORICAL),
            FeatureColumn("noise_num", FeatureType.NUMERIC),
        )),
        positive_label="yes" if task == TaskType.BINARY_CLASSIFICATION else None,
    )
    parsed = validate_csv(csv_path, ResourceLimits(), expected_root=tmp_path)
    split = create_split(parsed, config, RunConfig(split_seed=42))
    configured = configure_dataset(parsed, config)

    class PoisonHoldout(tuple):
        def __getitem__(self, index):
            if index in split.holdout_row_ids:
                raise AssertionError(f"Permutation importance attempted forbidden holdout access on row {index}")
            return super().__getitem__(index)

    guarded = replace(
        configured,
        rows=PoisonHoldout(configured.rows),
        targets=PoisonHoldout(configured.targets),
    )
    training = training_from_manifest(guarded, split)
    return TrainingContext(training, split), csv_path, config


@pytest.mark.parametrize(
    "task,family",
    [
        (TaskType.BINARY_CLASSIFICATION, "dummy"),
        (TaskType.BINARY_CLASSIFICATION, "logistic"),
        (TaskType.BINARY_CLASSIFICATION, "random_forest"),
        (TaskType.BINARY_CLASSIFICATION, "hist_gradient_boosting"),
        (TaskType.BINARY_CLASSIFICATION, "mlp"),
        (TaskType.REGRESSION, "dummy"),
        (TaskType.REGRESSION, "ridge"),
        (TaskType.REGRESSION, "random_forest"),
        (TaskType.REGRESSION, "hist_gradient_boosting"),
        (TaskType.REGRESSION, "mlp"),
    ],
)
def test_validation_only_importance_zero_holdout_access_and_deterministic(tmp_path, task, family, monkeypatch):
    context, _, _ = _make_poisoned_context(tmp_path, task)
    fit_calls = []
    original_fit = FoldPreprocessor.fit

    def spy_fit(self, data):
        fit_calls.append(set(data.row_ids))
        assert not (set(data.row_ids) & set(context.split.holdout_row_ids))
        return original_fit(self, data)

    monkeypatch.setattr(FoldPreprocessor, "fit", spy_fit)
    run = RunConfig(family=family, split_seed=42, model_seed=42, limits=ResourceLimits(compute_threads=2, max_epochs=8))

    first = evaluate_candidate(context, run)
    second = evaluate_candidate(context, run)

    # Preprocessor was fit exactly once per fold per run (never refit during permutation importance).
    assert len(fit_calls) == 2 * context.split.fold_count
    assert first.eligible and second.eligible
    assert first.diagnostics is not None and second.diagnostics is not None

    pi1 = first.diagnostics.permutation_importance
    pi2 = second.diagnostics.permutation_importance
    assert pi1 is not None and pi2 is not None
    assert pi1 == pi2
    assert pi1.partition == "outer_validation_folds"
    assert pi1.metric == first.primary_metric
    assert pi1.direction == first.direction
    assert pi1.repeats == DEFAULT_IMPORTANCE_REPEATS
    assert pi1.seed == run.model_seed
    assert {item.feature for item in pi1.features} == {"signal_num", "signal_cat", "noise_num"}

    by_name = {item.feature: item for item in pi1.features}
    if family == "dummy":
        for item in pi1.features:
            assert item.mean == 0.0
            assert item.std == 0.0
    else:
        assert by_name["signal_num"].mean > by_name["noise_num"].mean
        assert by_name["signal_num"].mean > 0.0

    # Must remain strictly JSON serializable without NaN/Inf
    json.dumps(asdict(first), allow_nan=False)


def test_failed_fold_emits_no_partial_permutation_importance(tmp_path, monkeypatch):
    context, _, _ = _make_poisoned_context(tmp_path, TaskType.REGRESSION)
    original_fit = FoldPreprocessor.fit
    calls = 0

    def fail_fold_two(self, data):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("boom")
        return original_fit(self, data)

    monkeypatch.setattr(FoldPreprocessor, "fit", fail_fold_two)
    result = evaluate_candidate(context, RunConfig(family="ridge", limits=ResourceLimits(compute_threads=2)))
    assert not result.complete
    assert result.diagnostics is None


def test_importance_aggregation_error_preserves_oof_diagnostics(tmp_path, monkeypatch):
    import ml.training.cv as cv_module

    context, _, _ = _make_poisoned_context(tmp_path, TaskType.BINARY_CLASSIFICATION)

    def fail_aggregate(**_kwargs):
        raise ValueError("simulated aggregation failure")

    monkeypatch.setattr(cv_module, "aggregate_permutation_importance", fail_aggregate)
    result = evaluate_candidate(context, RunConfig(family="logistic", limits=ResourceLimits(compute_threads=2)))
    assert result.eligible
    assert result.diagnostics is not None
    assert result.diagnostics.metrics.confusion_matrix is not None
    assert len(result.diagnostics.roc_curve) > 0
    assert result.diagnostics.permutation_importance is None


@pytest.mark.parametrize("task", [TaskType.BINARY_CLASSIFICATION, TaskType.REGRESSION])
def test_api_candidate_and_offline_zip_report_include_permutation_importance(tmp_path, task):
    _, csv_path, config = _make_poisoned_context(tmp_path, task)
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    run = RunConfig(limits=ResourceLimits(compute_threads=2, max_epochs=5))
    parsed = validate_csv(csv_path, run.limits, expected_root=tmp_path)
    prepared = prepare_experiment(repo, parsed, config, run)
    repo.enqueue_cv(prepared.experiment_id, "importance-suite")

    owner = WorkerIdentity("importance-worker", 1)
    claimed = repo.claim_next(owner, kind="cv")
    assert claimed is not None

    candidates = evaluate_classical_suite(
        prepared.context,
        run,
        include_mlp=True,
        importance_repeats=DEFAULT_IMPORTANCE_REPEATS,
    )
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
            (prepared.experiment_id,),
        ).fetchone()

    staged = stage_attempt(
        repo.path.parent,
        claimed,
        prepared.context,
        run,
        dict(ds_row),
        payload,
        telemetry={"wall_seconds": 0.5},
    )
    repo.finish_job(owner, claimed.job_id, claimed.attempt_id, state="completed", stage="completed", publication=staged)

    # 1. Verify GET /api/v1/candidates/{id} exposes permutation_importance cleanly
    token = "a" * 32
    client = TestClient(create_app(repo, session_token=token), base_url="http://127.0.0.1")
    headers = {"X-ModelArena-Token": token}
    lb_resp = client.get(f"/api/v1/experiments/{prepared.experiment_id}/leaderboard", headers=headers)
    assert lb_resp.status_code == 200
    top_candidate_id = lb_resp.json()["ranked"][0]["candidate_id"]

    cand_resp = client.get(f"/api/v1/candidates/{top_candidate_id}", headers=headers)
    assert cand_resp.status_code == 200
    cand_json = cand_resp.json()
    pi = cand_json["diagnostics"]["permutation_importance"]
    assert pi is not None
    assert pi["partition"] == "outer_validation_folds"
    assert pi["repeats"] == DEFAULT_IMPORTANCE_REPEATS
    assert len(pi["features"]) == 3
    assert pi["features"][0]["feature"] == "signal_num"

    # 2. Verify offline ZIP report includes inline SVG + table + metrics.json with zero holdout access
    with patch("ml.evaluation.finalize.read_holdout", side_effect=AssertionError("holdout read during report")):
        report_zip = build_report(repo, prepared.experiment_id)
    verified = verify_report_zip(report_zip)

    html_text = verified["html"]
    assert "Validation-Only Permutation Feature Importance" in html_text
    assert "outer_validation_folds" in html_text
    assert "signal_num" in html_text

    metrics_candidates = verified["metrics"]["cv_results"]["candidates"]
    assert len(metrics_candidates) == 5
    for entry in metrics_candidates:
        assert entry["permutation_importance"] is not None
        assert entry["permutation_importance"]["partition"] == "outer_validation_folds"
        assert len(entry["permutation_importance"]["features"]) == 3
