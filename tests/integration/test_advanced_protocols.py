"""P2.2 boundaries through nested CV, publication, finalization and portable inference."""

from fastapi.testclient import TestClient
import numpy as np
import pytest

from apps.api.database.repository import JobRepository
from apps.api.main import create_app
from apps.api.services.finalization import reserve
from apps.api.services.workflow import load_refit_experiment
from apps.api.workers.supervisor import WorkerSupervisor
from ml.contracts import ResourceLimits
from ml.training.cv import _inner_cv_splits, _subset
from ml.training.model_export import import_model
from tests.integration.test_api import TOKEN


@pytest.mark.parametrize("protocol,family", [("group_kfold", "logistic"), ("time_series_split", "mlp")])
def test_multiclass_locked_workflow(tmp_path, protocol, family):
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    limits = ResourceLimits(max_epochs=2, compute_threads=2)
    app = create_app(repo, session_token=TOKEN, limits=limits)
    source = ("x,g,t,target\n" + "\n".join(f"{i},{i // 6},{i},label-{i % 3}" for i in range(180))).encode()
    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        upload = client.post("/api/v1/datasets", files={"file": ("data.csv", source)}).json()
        url = f"/api/v1/datasets/{upload['dataset_id']}/configurations"
        body = {"task": "multiclass", "target": "target", "features": [{"name": "x", "dtype": "numeric"}]}
        key = {"group_column": "g"} if protocol == "group_kfold" else {"time_column": "t"}
        for invalid in (key, {"split_protocol": protocol},
                        {"split_protocol": "time_series_split", "time_column": "g"}):
            error = client.post(url, json={**body, **invalid})
            assert error.status_code == 422 and "invalid_" in error.text
        cfg = client.post(url, json={**body, "split_protocol": protocol, **key})
        assert cfg.status_code == 201, cfg.text
        experiment = client.post("/api/v1/experiments", json={
            "configuration_id": cfg.json()["configuration_id"], "primary_metric": "log_loss",
            "tuning": {"max_configs": 1, "inner_folds": 2}})
        assert experiment.status_code == 201, experiment.text
        exp = experiment.json()["experiment_id"]
        prepared, _ = load_refit_experiment(repo, exp)
        view, split = prepared.context.training, prepared.context.split
        positions = {row: index for index, row in enumerate(view.row_ids)}
        assert len(view.label_mapping) == 3 and split.algorithm == protocol
        for ids in [view.row_ids, *(fold.fit_row_ids for fold in split.folds)]:
            fit = _subset(view, ids, positions)
            _, pairs = _inner_cv_splits(fit, 2, 81)
            for tr, va in pairs:
                left, right = [ids[i] for i in tr], [ids[i] for i in va]
                if protocol == "group_kfold":
                    assert {i // 6 for i in left}.isdisjoint(i // 6 for i in right)
                else:
                    assert max(left) < min(right)
        job = repo.enqueue_cv(exp, "advanced")
        worker = WorkerSupervisor(repo, workload="classical", load_from_storage=True, limits=limits)
        assert worker.run_once().state == "completed"
        explanation = client.get(f"/api/v1/experiments/{exp}/explanation")
        assert explanation.status_code == 200
        assert ("GroupKFold" if protocol == "group_kfold" else "TimeSeriesSplit") in explanation.text
        candidates = repo.read_published_results(job.job_id)["candidates"]
        assert len(candidates) == 5
        for candidate in candidates:
            assert candidate["eligible"] and candidate["direction"] == "minimize"
            diagnostics = candidate["diagnostics"]
            assert diagnostics["sample_count"] == sum(len(f.validation_row_ids) for f in split.folds)
            assert diagnostics["permutation_importance"] is not None
            assert all(m["value"] is not None for m in diagnostics["metrics"]["metrics"])
        with repo._connection() as db:
            cid = db.execute("SELECT candidate_id FROM candidates WHERE job_id=? AND family=?",
                             (job.job_id, family)).fetchone()[0]
        digest = client.get(f"/api/v1/candidates/{cid}").json()["candidate_digest"]
        selection, _ = reserve(repo, exp, cid, digest, True)
        worker = WorkerSupervisor(repo, workload="finalization", load_from_storage=True, limits=limits)
        assert worker.run_once().state == "completed"
        result = repo.read_published_final_result(selection.scope_id)
        assert result["metrics"]["sample_count"] == len(split.holdout_row_ids)
        assert {m["name"] for m in result["metrics"]["metrics"]} == {"macro_f1", "log_loss"}
        download = client.get(f"/api/v1/experiments/{exp}/model")
        model = import_model(download.content, download.headers["X-ModelArena-SHA256"])
        pred = model.predict([(float(i),) for i in split.holdout_row_ids])
        assert model.classes == ("label-0", "label-1", "label-2")
        assert pred.shape == (len(split.holdout_row_ids), 3)
        np.testing.assert_allclose(pred.sum(axis=1), 1, atol=1e-6)
        expected_loss = -np.log([row[i % 3] for row, i in zip(pred, split.holdout_row_ids, strict=True)]).mean()
        loss = next(m["value"] for m in result["metrics"]["metrics"] if m["name"] == "log_loss")
        assert loss == pytest.approx(expected_loss, abs=1e-6)
        with repo._connection() as db:
            assert db.execute("SELECT used FROM evaluation_authorizations").fetchone()[0] == 1


def test_temporal_search_rejects_insufficient_history_at_registration(tmp_path):
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    app = create_app(repo, session_token=TOKEN)
    # 30 train rows, first expanding fit has five. Early stopping can split 3/2,
    # but no two-fold forward search can give both validation blocks two rows.
    source = ("x,t,y\n" + "\n".join(f"{i},{i},{i}" for i in range(38))).encode()
    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        upload = client.post("/api/v1/datasets", files={"file": ("data.csv", source)}).json()
        cfg = client.post(f"/api/v1/datasets/{upload['dataset_id']}/configurations", json={
            "task": "regression", "target": "y", "features": [{"name": "x", "dtype": "numeric"}],
            "split_protocol": "time_series_split", "time_column": "t"})
        assert cfg.status_code == 201
        response = client.post("/api/v1/experiments", json={
            "configuration_id": cfg.json()["configuration_id"], "tuning": {"inner_folds": 2}})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "inner_split_infeasible"


@pytest.mark.parametrize("temporal", [False, True])
def test_importance_respects_validation_boundaries(temporal):
    from ml.contracts import DatasetConfig, FeatureColumn, FeatureSchema, FeatureType, TaskType, TrainingView
    from ml.evaluation.importance import compute_fold_permutation_importance
    from ml.preprocessing.factory import FoldPreprocessor

    schema = FeatureSchema((FeatureColumn("x", FeatureType.NUMERIC),))
    config = DatasetConfig(TaskType.REGRESSION, "y", schema)
    ids = tuple(range(24))
    view = TrainingView(config, ids, tuple((float(i),) for i in ids), ids, ())
    preprocessor = FoldPreprocessor(ResourceLimits())
    x = preprocessor.fit_transform(view)
    observed = []
    groups = tuple(str(i % 3) for i in ids)

    def capture(matrix):
        observed.append(np.searchsorted(x[:, 0], matrix[:, 0]))
        return matrix[:, 0], None

    compute_fold_permutation_importance(
        task=config.task, primary_metric="mae", schema=schema, preprocessor=preprocessor,
        encoded_validation=x, validation_targets=ids, predict_fn=capture,
        baseline_score=0.0, fold_index=0, model_seed=42, groups=() if temporal else groups,
        temporal=temporal)
    assert observed and any(not np.array_equal(row, ids) for row in observed)
    for sources in observed:
        if temporal:
            assert sources[0] == 0 and np.all(sources[1:] < np.arange(1, len(ids)))
        else:
            assert sorted(sources) == list(ids)
            assert tuple(groups[i] for i in sources) == groups


@pytest.mark.parametrize("protocol", ["group_kfold", "time_series_split"])
def test_preprocessor_fits_only_permitted_rows(tmp_path, monkeypatch, protocol):
    from ml.contracts import (DatasetConfig, FeatureColumn, FeatureSchema, FeatureType,
                              RunConfig, TaskType, TrainingContext, TuningConfig)
    from ml.data.csv_io import validate_csv
    from ml.data.splits import create_split, training_from_manifest
    from ml.data.validation import configure_dataset
    from ml.preprocessing.factory import FoldPreprocessor
    from ml.training.cv import evaluate_candidate

    csv = tmp_path / "source.csv"
    csv.write_text("x,g,t,y\n" + "\n".join(f"{i},{i // 6},{i},{i % 2}" for i in range(180)))
    key = {"group_column": "g"} if protocol == "group_kfold" else {"time_column": "t"}
    cfg = DatasetConfig(TaskType.BINARY_CLASSIFICATION, "y", FeatureSchema((
        FeatureColumn("x", FeatureType.NUMERIC),)), "1", split_protocol=protocol, **key)
    limits = ResourceLimits(max_epochs=1, compute_threads=2)
    data = validate_csv(csv, limits)
    split = create_split(data, cfg)
    view = training_from_manifest(configure_dataset(data, cfg), split)
    context = TrainingContext(view, split)
    seen = []
    original = FoldPreprocessor.fit

    def spy(self, subset):
        seen.append(subset.row_ids)
        return original(self, subset)

    monkeypatch.setattr(FoldPreprocessor, "fit", spy)
    assert evaluate_candidate(context, RunConfig(family="mlp", limits=limits)).eligible
    assert seen == [fold.inner.fit_row_ids for fold in split.folds]
    seen.clear()
    run = RunConfig(family="logistic", limits=limits, tuning=TuningConfig(inner_folds=2, max_configs=1))
    assert evaluate_candidate(context, run).eligible
    assert len(seen) == 3 * split.fold_count
    for fold in split.folds:
        first, second, outer = seen[3 * fold.fold_index:3 * fold.fold_index + 3]
        assert outer == fold.fit_row_ids
        for ids in (first, second):
            assert set(ids) < set(outer)
            rest = set(outer) - set(ids)
            if protocol == "group_kfold":
                assert {i // 6 for i in ids}.isdisjoint(i // 6 for i in rest)
            else:
                assert max(ids) < min(rest)
