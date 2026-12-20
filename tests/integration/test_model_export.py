"""P1.3: portable prediction parity and finalization-only download."""
import base64
from dataclasses import replace
import json
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch

from apps.api.main import create_app
from apps.api.services.finalization import reserve
from apps.api.workers.supervisor import WorkerSupervisor
from ml.contracts import (DatasetConfig, FeatureColumn, FeatureSchema, FeatureType, RunConfig,
                          TaskType, TrainingContext, TuningConfig)
from ml.data.csv_io import validate_csv
from ml.data.splits import create_split, training_from_manifest
from ml.data.validation import configure_dataset
from ml.models.classical import model_families
from ml.tracking.manifest import canonical_bytes, digest_bytes
from ml.training.cv import evaluate_candidate
from ml.training.refit import freeze_refit, refit_selected
from tests.integration.test_finalization import _run_fixture_cv
from tests.integration.test_refit import evidence, make_selection


@pytest.mark.parametrize("task,family", [
    (task, family) for task in TaskType for family in model_families(task)
])
def test_round_trip_predictions(tmp_path, task, family):
    from ml.training.model_export import export_model, import_model

    context, candidate, selection = evidence(tmp_path, task, family)
    live = refit_selected(context, freeze_refit(context, selection, candidate), candidate)
    if family == "random_forest":
        assert live.model.n_jobs == selection.resource_limits.compute_threads
    view = context.training
    probe = replace(view, rows=((None, "unknown"), (17.5, None), *view.rows[2:]))
    binary = task == TaskType.BINARY_CLASSIFICATION
    if family == "mlp":
        live.model.eval()
        with torch.inference_mode():
            x = torch.from_numpy(live.preprocessor.transform(probe, dtype=np.float32))
            output = live.model(x).squeeze(-1)
            if task == TaskType.MULTICLASS:
                output = torch.softmax(output, dim=1)
            expected = (torch.sigmoid(output) if binary else output).numpy()
    else:
        x = live.preprocessor.transform(probe)
        if task == TaskType.MULTICLASS:
            expected = live.model.predict_proba(x)
        else:
            expected = live.model.predict_proba(x)[:, 1] if binary else live.model.predict(x)

    package = export_model(live)
    restored = import_model(package, digest_bytes(package))
    if task == TaskType.MULTICLASS:
        assert restored.classes == tuple(label for label, _ in view.label_mapping)
    else:
        assert set(json.loads(package)["config"]) == {
            "task", "target", "features", "positive_label", "acknowledge_duplicates"}
    assert restored.config == view.config
    assert restored.family == family
    np.testing.assert_allclose(restored.predict(probe.rows), expected, atol=1e-6, rtol=0)
    with pytest.raises(ValueError):
        restored.predict([(0,)])
    with pytest.raises(PermissionError):
        export_model(replace(live, model=object()))


def test_tuned_refit_preserves_missing_tokens_and_interleaved_schema(tmp_path):
    from ml.training.model_export import export_model, import_model

    source = tmp_path / "mixed.csv"
    source.write_text("flag,x,group,y\n" + "\n".join(
        f"{('true', '', 'false')[i % 3]},{i if i % 4 else ''},{('', '__MISSING__', 'red', 'blue')[i % 4]},{i}"
        for i in range(100)), encoding="utf-8")
    config = DatasetConfig(TaskType.REGRESSION, "y", FeatureSchema((
        FeatureColumn("flag", FeatureType.BOOLEAN), FeatureColumn("x", FeatureType.NUMERIC),
        FeatureColumn("group", FeatureType.CATEGORICAL))), acknowledge_duplicates=True)
    run = RunConfig(family="ridge", tuning=TuningConfig(max_configs=2, inner_folds=2))
    data = validate_csv(source, run.limits)
    split = create_split(data, config, run)
    view = training_from_manifest(configure_dataset(data, config), split)
    context = TrainingContext(view, split)
    candidate = evaluate_candidate(context, run)
    plan = freeze_refit(context, make_selection(context, candidate), candidate)
    live = refit_selected(context, plan, candidate)
    package = export_model(live)
    local = import_model(package, digest_bytes(package))
    probe = replace(view, rows=((None, None, "unknown"), (False, 4.0, "__MISSING__"), *view.rows[2:]))
    expected = live.model.predict(live.preprocessor.transform(probe))
    np.testing.assert_allclose(local.predict(probe.rows), expected, atol=1e-6, rtol=0)
    with pytest.raises(ValueError):
        local.predict([("false", 4.0, "red")])


def test_tree_cycle_rejected_even_with_matching_checksum(tmp_path):
    from ml.training.model_export import export_model, import_model

    context, candidate, selection = evidence(tmp_path, TaskType.REGRESSION, "random_forest")
    live = refit_selected(context, freeze_refit(context, selection, candidate), candidate)
    data = json.loads(export_model(live))
    trees = data["weights"]["trees"]
    # Redirect the root's left child to itself in the packed little-endian layout.
    trees[0] = base64.b64encode(bytes(4) + base64.b64decode(trees[0])[4:]).decode("ascii")
    invalid = canonical_bytes(data)
    with pytest.raises(ValueError):
        import_model(invalid, digest_bytes(invalid))


def test_tamper_and_invalid_packages_rejected(tmp_path):
    from ml.training.model_export import export_model, import_model

    context, candidate, selection = evidence(tmp_path, TaskType.REGRESSION, "ridge")
    package = export_model(refit_selected(context, freeze_refit(context, selection, candidate), candidate))
    manifest = json.loads(package)
    digest = digest_bytes(package)
    modified = canonical_bytes({**manifest, "family": "dummy"})
    with pytest.raises(ValueError, match="checksum"):
        import_model(modified, digest)
    for invalid in (b"\x80\x04N.", package[:-4],
                    canonical_bytes({**manifest, "schema_version": 2}),
                    canonical_bytes({**manifest, "family": "arbitrary"}),
                    canonical_bytes({**manifest, "weights": {}}),
                    canonical_bytes({**manifest, "pickle": "model.pkl"})):
        with pytest.raises(ValueError):
            import_model(invalid, digest_bytes(invalid))


@pytest.mark.parametrize("n_features,n_categories", [
    (4, 0), (11, 0), (30, 0), (4, 1), (11, 1), (30, 1), (11, 2),
])
def test_large_target_ridge_round_trip_parity(tmp_path, n_features, n_categories):
    from ml.training.model_export import export_model, import_model

    rng = np.random.default_rng(42)
    x_data = rng.normal(size=(120, n_features))
    weights = rng.normal(size=n_features)
    y_data = (x_data @ weights + rng.normal(scale=0.1, size=120)) * 1e10
    columns = [FeatureColumn(f"x{i}", FeatureType.NUMERIC) for i in range(n_features)]
    if n_categories:
        columns.append(FeatureColumn("group", FeatureType.CATEGORICAL))
    header = ",".join(column.name for column in columns) + ",y\n"
    lines = [
        ",".join(f"{float(v)!r}" for v in row)
        + (f",group{i % n_categories}" if n_categories else "") + f",{float(target)!r}"
        for i, (row, target) in enumerate(zip(x_data, y_data, strict=True))
    ]
    source = tmp_path / f"numeric_{n_features}.csv"
    source.write_text(header + "\n".join(lines), encoding="utf-8")

    schema = FeatureSchema(tuple(columns))
    config = DatasetConfig(TaskType.REGRESSION, "y", schema)
    run = RunConfig(family="ridge", split_seed=42, model_seed=42)
    data = validate_csv(source, run.limits)
    split = create_split(data, config, run)
    view = training_from_manifest(configure_dataset(data, config), split)
    context = TrainingContext(view, split)
    candidate = evaluate_candidate(context, run)
    assert candidate.eligible
    live = refit_selected(context, freeze_refit(context, make_selection(context, candidate), candidate), candidate)

    expected = live.model.predict(live.preprocessor.transform(view))
    package = export_model(live)
    restored = import_model(package, digest_bytes(package))
    np.testing.assert_allclose(restored.predict(view.rows), expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("bad_prob", [-0.1, 1.5])
def test_binary_out_of_domain_probabilities_rejected_with_matching_checksum(tmp_path, bad_prob):
    from ml.training.model_export import _NODE, export_model, import_model

    context, candidate, selection = evidence(tmp_path, TaskType.BINARY_CLASSIFICATION, "dummy")
    dummy_live = refit_selected(context, freeze_refit(context, selection, candidate), candidate)
    dummy_data = json.loads(export_model(dummy_live))
    dummy_data["weights"]["constant"] = bad_prob
    bad_dummy = canonical_bytes(dummy_data)
    with pytest.raises(ValueError):
        import_model(bad_dummy, digest_bytes(bad_dummy))

    context, candidate, selection = evidence(tmp_path, TaskType.BINARY_CLASSIFICATION, "random_forest")
    rf_live = refit_selected(context, freeze_refit(context, selection, candidate), candidate)
    rf_data = json.loads(export_model(rf_live))
    raw_tree = base64.b64decode(rf_data["weights"]["trees"][0])
    nodes = np.frombuffer(raw_tree, dtype=_NODE).copy()
    leaf_indices = np.flatnonzero(nodes["left"] == -1)
    assert len(leaf_indices) > 0
    nodes["value"][leaf_indices[0]] = bad_prob
    rf_data["weights"]["trees"][0] = base64.b64encode(nodes).decode("ascii")
    bad_rf = canonical_bytes(rf_data)
    with pytest.raises(ValueError):
        import_model(bad_rf, digest_bytes(bad_rf))


def _evaluating_fixture(root: Path):
    from unittest.mock import patch
    from apps.api.services.finalization import compute_candidate_digest, start_evaluation
    from tests.integration.test_classical_suite import prepared_fixture
    from tests.integration.test_finalization import claim_finalization

    root.mkdir(parents=True, exist_ok=True)
    repo, prepared, run, cv_job = prepared_fixture(root, TaskType.REGRESSION)
    with repo._transaction() as db:
        config = db.execute(
            "SELECT c.scope_id, s.manifest_sha256 FROM experiments e "
            "JOIN configurations c ON c.configuration_id=e.configuration_id "
            "JOIN splits s ON s.split_id=c.split_id WHERE e.experiment_id=?",
            (prepared.experiment_id,),
        ).fetchone()
        db.execute(
            "INSERT INTO candidates(candidate_id,experiment_id,job_id,attempt_id,family,status,config_sha256) "
            "VALUES(?,?,?,?,?,'completed',?)",
            ("candidate", prepared.experiment_id, cv_job.job_id, "cv-attempt", "dummy", "config-hash"),
        )
    digest = compute_candidate_digest("candidate", "dummy", config["manifest_sha256"], "config-hash", "rmse", 1.0, 42)
    bundle = {"candidates": [{"family": "dummy", "eligible": True, "model_seed": 42,
                              "summary": [{"name": "rmse", "mean": 1.0}]}]}
    with patch.object(repo, "read_published_results", return_value=bundle):
        selection, job = reserve(repo, prepared.experiment_id, "candidate", digest, True)
        owner, claimed = claim_finalization(repo, job)
        capability = start_evaluation(repo, selection.finalization_id, selection.candidate_digest,
                                      owner=owner, job_id=job.job_id, attempt_id=claimed.attempt_id)
        repo.consume_holdout_authorization(capability)
    return repo, prepared, run, selection, owner, claimed


@pytest.mark.parametrize("corruption", ["corrupt", "missing"])
def test_corrupt_or_missing_model_blocks_publication_and_recovery(tmp_path, corruption):
    from apps.api.workers.supervisor import _Outcome
    from ml.evaluation.finalize import stage_final_bundle
    from tests.integration.test_finalization import _valid_bundle_payload

    repo, _, run, selection, owner, claimed = _evaluating_fixture(tmp_path / "pub")
    folder, checksum = stage_final_bundle(
        repo.path.parent, selection.finalization_id, selection.scope_id, claimed.attempt_id,
        selection.candidate_id, _valid_bundle_payload(selection), model_package=b'{"placeholder":1}\n',
    )
    if corruption == "corrupt":
        (folder / "model.json").write_bytes(b"corrupted")
    else:
        (folder / "model.json").unlink()

    # 1) Direct publication must reject corrupt or missing model.json
    with pytest.raises(ValueError):
        repo.publish_finalization(owner, claimed.job_id, claimed.attempt_id, selection.finalization_id,
                                  str(folder), checksum)
    assert repo.get_finalization(selection.scope_id)["state"] == "evaluating"
    assert repo.get_job(claimed.job_id).state == "running"

    # 2) Post-start recovery must reject corrupt or missing model.json and fail closed (locked_failed)
    worker = WorkerSupervisor(repo, workload="finalization", limits=run.limits)
    worker.owner = owner
    recovered = worker._publish(claimed, claimed.attempt_id, _Outcome("failed", "failed", "child_exited"))
    assert recovered.state == "failed"
    assert repo.get_finalization(selection.scope_id)["state"] == "locked_failed"
    with repo._connection() as db:
        assert db.execute("SELECT active_job_id FROM worker_lease WHERE singleton=1").fetchone()[0] is None


def test_run_once_locks_corrupt_model_and_releases_lease(tmp_path, monkeypatch):
    repo, prepared, run, candidate, digest, scope = _run_fixture_cv(tmp_path)
    selection, job = reserve(repo, prepared.experiment_id, candidate, digest, acknowledge=True)
    publish = repo.publish_finalization

    def corrupt_then_publish(owner, job_id, attempt_id, finalization_id, result_path, checksum, **kwargs):
        model = Path(result_path) / "model.json"
        assert model.stat().st_size > 0
        model.write_bytes(b"corrupted")
        return publish(owner, job_id, attempt_id, finalization_id, result_path, checksum, **kwargs)

    monkeypatch.setattr(repo, "publish_finalization", corrupt_then_publish)
    worker = WorkerSupervisor(repo, workload="finalization", load_from_storage=True, limits=run.limits)
    result = worker.run_once()
    assert result.job_id == job.job_id and result.state == "failed"
    assert result.safe_error == "supervisor_error" and worker.last_result is None
    final = repo.get_finalization(scope)
    assert final["state"] == "locked_failed" and final["result_path"] is None
    with repo._connection() as db:
        lease = db.execute("SELECT owner_token,active_job_id FROM worker_lease WHERE singleton=1").fetchone()
        assert tuple(lease) == (None, None)
        assert db.execute(
            "SELECT count(*) FROM audit_events WHERE entity_id=? AND event='holdout_read_authorized'",
            (selection.finalization_id,),
        ).fetchone()[0] == 1


def test_valid_and_legacy_final_bundle_recovery_without_reevaluation(tmp_path, monkeypatch):
    from apps.api.database.repository import NotFoundError
    from apps.api.services.reports import read_model_package
    from apps.api.workers.supervisor import _Outcome
    from ml.evaluation import finalize
    from tests.integration.test_finalization import _valid_bundle_payload

    monkeypatch.setattr(finalize, "read_holdout", lambda *args, **kwargs: pytest.fail("holdout re-read"))

    # 1) Intact staged model bundle recovers cleanly without re-evaluating holdout, and is downloadable
    repo_ok, prep_ok, run_ok, sel_ok, owner_ok, claimed_ok = _evaluating_fixture(tmp_path / "rec")
    model_bytes = b'{"ok":1}\n'
    finalize.stage_final_bundle(
        repo_ok.path.parent, sel_ok.finalization_id, sel_ok.scope_id, claimed_ok.attempt_id,
        sel_ok.candidate_id, _valid_bundle_payload(sel_ok), model_package=model_bytes,
    )
    worker_ok = WorkerSupervisor(repo_ok, workload="finalization", limits=run_ok.limits)
    worker_ok.owner = owner_ok
    done_ok = worker_ok._publish(claimed_ok, claimed_ok.attempt_id, _Outcome("failed", "failed", "child_exited"))
    assert done_ok.state == "completed"
    assert repo_ok.get_finalization(sel_ok.scope_id)["state"] == "evaluated"
    downloaded, sha = read_model_package(repo_ok, prep_ok.experiment_id)
    assert downloaded == model_bytes and sha == digest_bytes(model_bytes)

    # 2) Legacy staged bundle without model.json still recovers and returns NotFoundError on model download
    repo_leg, prep_leg, run_leg, sel_leg, owner_leg, claimed_leg = _evaluating_fixture(tmp_path / "leg")
    finalize.stage_final_bundle(
        repo_leg.path.parent, sel_leg.finalization_id, sel_leg.scope_id, claimed_leg.attempt_id,
        sel_leg.candidate_id, _valid_bundle_payload(sel_leg),
    )
    worker_leg = WorkerSupervisor(repo_leg, workload="finalization", limits=run_leg.limits)
    worker_leg.owner = owner_leg
    done_leg = worker_leg._publish(claimed_leg, claimed_leg.attempt_id, _Outcome("failed", "failed", "child_exited"))
    assert done_leg.state == "completed"
    assert repo_leg.get_finalization(sel_leg.scope_id)["state"] == "evaluated"
    with pytest.raises(NotFoundError):
        read_model_package(repo_leg, prep_leg.experiment_id)


def test_only_published_model_is_downloadable(tmp_path, monkeypatch):
    from ml.training.model_export import import_model

    repo, prepared, run, candidate, digest, scope = _run_fixture_cv(tmp_path, family="ridge")
    experiment = prepared.experiment_id
    url = f"/api/v1/experiments/{experiment}/model"
    token = "m" * 43
    origin = "http://localhost:5173"
    app = create_app(repo, session_token=token, allowed_origins=(origin,))
    with TestClient(app, base_url="http://localhost:8000") as client:
        assert client.get(url).status_code == 403
        client.headers["X-ModelArena-Token"] = token
        reserve(repo, experiment, candidate, digest, acknowledge=True)
        assert client.get(url).status_code == 404
        worker = WorkerSupervisor(repo, workload="finalization", load_from_storage=True, limits=run.limits)
        assert worker.run_once().state == "completed"
        original_open = Path.open

        def guard(path, *args, **kwargs):
            assert path.name not in {"train.json", "holdout.json", "source.csv"}
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", guard)
        response = client.get(url, headers={"Origin": origin})
        assert response.status_code == 200
        assert "X-ModelArena-SHA256" in response.headers["Access-Control-Expose-Headers"]
        model = import_model(response.content, response.headers["X-ModelArena-SHA256"])
        assert model.family == "ridge"
        assert model.config == prepared.context.training.config
        assert client.get(url).content == response.content
        folder = Path(repo.get_finalization(scope)["result_path"])
        (folder / "model.json").write_bytes(b"corrupted")
        rejected = client.get(url)
        assert rejected.status_code == 409
        assert str(tmp_path) not in rejected.text
        assert repo.read_published_final_result(scope)["candidate_id"] == candidate


def test_multiclass_forest_rejects_non_normalized_leaf_with_valid_checksum(tmp_path):
    from ml.training.model_export import export_model, import_model

    context, candidate, selection = evidence(tmp_path, TaskType.MULTICLASS, "random_forest")
    live = refit_selected(context, freeze_refit(context, selection, candidate), candidate)
    package = json.loads(export_model(live))
    trees = package["weights"]["trees"]
    # Replace the last leaf's last probability with an in-range value that breaks the sum.
    raw = bytearray(base64.b64decode(trees[0]))
    raw[-8:] = np.array([0.371], dtype="<f8").tobytes()
    trees[0] = base64.b64encode(raw).decode("ascii")
    invalid = canonical_bytes(package)
    with pytest.raises(ValueError):
        import_model(invalid, digest_bytes(invalid))
