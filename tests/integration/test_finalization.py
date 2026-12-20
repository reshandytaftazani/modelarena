"""Finalization dispatch safety regressions; fixture data only."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from unittest.mock import patch
import multiprocessing
import os

import psutil

import pytest

from apps.api.database.repository import ConflictError, JobRepository, WorkerIdentity
from apps.api.services.finalization import (
    compute_candidate_digest,
    fixture_evaluate_holdout,
    get_finalization_status,
    reserve,
    start_evaluation,
)
from apps.api.services.jobs import prepare_experiment
from apps.api.services.retention import _key, _scope_hmac
from apps.api.workers.supervisor import WorkerSupervisor, _Outcome
from ml.contracts import HoldoutCapability, TaskType
from ml.data.csv_io import validate_csv
from ml.evaluation.finalize import stage_final_bundle, validate_final_result_payload
from tests.integration.test_classical_suite import prepared_fixture


@pytest.fixture
def reservation(tmp_path):
    repo, prepared, run, cv_job = prepared_fixture(tmp_path, TaskType.REGRESSION)
    with repo._transaction() as db:
        config = db.execute("SELECT c.scope_id, s.manifest_sha256 FROM experiments e "
                            "JOIN configurations c ON c.configuration_id=e.configuration_id "
                            "JOIN splits s ON s.split_id=c.split_id WHERE e.experiment_id=?",
                            (prepared.experiment_id,)).fetchone()
        db.execute("INSERT INTO candidates(candidate_id,experiment_id,job_id,attempt_id,family,status,config_sha256) "
                   "VALUES(?,?,?,?,?,'completed',?)", ("candidate", prepared.experiment_id, cv_job.job_id,
                   "cv-attempt", "dummy", "config-hash"))
    digest = compute_candidate_digest("candidate", "dummy", config["manifest_sha256"], "config-hash", "rmse", 1.0, 42)
    bundle = {"candidates": [{"family": "dummy", "eligible": True, "model_seed": 42,
                              "summary": [{"name": "rmse", "mean": 1.0}]}]}
    with patch.object(repo, "read_published_results", return_value=bundle):
        selection, job = reserve(repo, prepared.experiment_id, "candidate", digest, True)
        yield repo, prepared, run, selection, job, bundle


def claim_finalization(repo, job):
    with repo._transaction() as db:
        db.execute("UPDATE jobs SET state='cancelled' WHERE kind='cv' AND state='queued'")
    owner = WorkerIdentity("fixture-owner", repo.lease_generation())
    pid = os.getpid()
    created = psutil.Process(pid).create_time()
    claimed = repo.claim_next(owner, kind="finalization", supervisor_process=(pid, created))
    assert claimed.job_id == job.job_id
    repo.record_child(owner, claimed.job_id, claimed.attempt_id, pid, created)
    return owner, claimed


def test_probe_worker_must_not_claim_finalization(reservation):
    repo, _, _, _, job, _ = reservation
    # The older CV job is not part of this dispatch check.
    with repo._transaction() as db:
        db.execute("UPDATE jobs SET state='cancelled' WHERE kind='cv' AND state='queued'")
    worker = WorkerSupervisor(repo, workload="probe")
    assert worker.run_once() is None
    assert repo.get_job(job.job_id).state == "queued"


@pytest.mark.parametrize("size", [5, 2101])
def test_regression_residual_sample_uses_one_prediction_and_full_metrics(tmp_path, size):
    from types import SimpleNamespace
    import numpy as np
    from ml.evaluation.finalize import HoldoutView, score_holdout

    _, prepared, _, _ = prepared_fixture(tmp_path, TaskType.REGRESSION)
    predictions = np.arange(size, dtype=float) / 2
    truth = np.arange(size, dtype=float)
    class Predictor:
        calls = 0
        def predict(self, encoded):
            self.calls += 1
            return predictions
    predictor = Predictor()
    preprocessor = SimpleNamespace(transform=lambda view, dtype: np.zeros((size, 1), dtype=dtype))
    model = SimpleNamespace(plan=SimpleNamespace(epoch_budget=None), preprocessor=preprocessor, model=predictor)
    view = HoldoutView(prepared.context.training.config, tuple(range(size)),
                       (prepared.context.training.rows[0],) * size,
                       tuple(truth), ())
    metrics, pairs = score_holdout(model, view, TaskType.REGRESSION)
    indices = list(range(size)) if size <= 2000 else [i * (size - 1) // 1999 for i in range(2000)]
    assert predictor.calls == 1
    assert pairs == [[float(predictions[i]), float(truth[i] - predictions[i])] for i in indices]
    assert metrics.sample_count == size
    assert metrics.get("mae").value == pytest.approx(float(np.mean(truth - predictions)))


def test_classification_scoring_keeps_confusion_matrix_without_residuals(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from ml.evaluation.finalize import HoldoutView, score_holdout

    _, prepared, _, _ = prepared_fixture(tmp_path, TaskType.BINARY_CLASSIFICATION)
    class Predictor:
        def predict_proba(self, encoded):
            return np.array([[0.8, 0.2], [0.1, 0.9]])
    model = SimpleNamespace(plan=SimpleNamespace(epoch_budget=None), model=Predictor(),
                            preprocessor=SimpleNamespace(transform=lambda view, dtype: np.zeros((2, 1), dtype=dtype)))
    view = HoldoutView(prepared.context.training.config, (0, 1),
                       prepared.context.training.rows[:2], (0, 1), prepared.context.training.label_mapping)
    metrics, pairs = score_holdout(model, view, TaskType.BINARY_CLASSIFICATION)
    assert metrics.confusion_matrix == ((1, 0), (0, 1))
    assert pairs is None


@pytest.mark.parametrize("task", list(TaskType))
def test_final_forest_prediction_limits_native_pools(tmp_path, monkeypatch, task):
    from threadpoolctl import threadpool_info, threadpool_limits
    from ml.evaluation.finalize import HoldoutView, score_holdout
    from ml.training.refit import freeze_refit, refit_selected
    from tests.integration.test_refit import evidence

    context, candidate, selection = evidence(tmp_path, task, "random_forest")
    live = refit_selected(context, freeze_refit(context, selection, candidate), candidate)
    train = context.training
    probe = HoldoutView(train.config, train.row_ids, train.rows, train.targets, train.label_mapping)
    method = "predict_proba" if task == TaskType.BINARY_CLASSIFICATION else "predict"
    predict = getattr(live.model, method)
    observed = []

    def inspect(encoded):
        observed.extend(threadpool_info())
        return predict(encoded)

    monkeypatch.setattr(live.model, method, inspect)
    with threadpool_limits(limits=2, user_api="blas"):
        before = threadpool_info()
        score_holdout(live, probe, task)
        assert threadpool_info() == before
    assert observed and all(pool["num_threads"] == 1 for pool in observed)


@pytest.mark.parametrize("publication", [None, {}])
def test_generic_completion_cannot_publish_a_finalization_without_a_bundle(reservation, publication):
    repo, _, _, selection, job, _ = reservation
    owner, claimed = claim_finalization(repo, job)
    with patch("apps.api.database.repository.process_liveness", return_value="dead"):
        with pytest.raises(ConflictError):
            repo.finish_job(owner, job.job_id, claimed.attempt_id,
                            state="completed", stage="completed", publication=publication)
    assert repo.get_job(job.job_id).state == "running"
    assert repo.get_finalization(selection.scope_id)["state"] == "refitting"


def test_generic_finalization_completion_respects_prior_cancellation(reservation):
    repo, _, _, selection, job, _ = reservation
    owner, claimed = claim_finalization(repo, job)
    repo.request_cancel(job.job_id)
    with patch("apps.api.database.repository.process_liveness", return_value="dead"):
        result = repo.finish_job(owner, job.job_id, claimed.attempt_id,
                                 state="completed", stage="completed")
    assert result.state == "cancelled"
    assert repo.get_finalization(selection.scope_id)["state"] == "retryable_pre_evaluation"


@pytest.mark.parametrize("state", ["reserved", "consumed"])
@pytest.mark.parametrize("entrypoint", ["service", "repository"])
def test_deleted_scope_tombstone_blocks_reservation(tmp_path, state, entrypoint):
    repo, prepared, _, cv_job = prepared_fixture(tmp_path, TaskType.REGRESSION)
    with repo._transaction() as db:
        scope = db.execute(
            "SELECT s.scope_id,s.canonical_sha256,s.target,s.task,sp.manifest_sha256 "
            "FROM experiments e JOIN configurations c ON c.configuration_id=e.configuration_id "
            "JOIN evaluation_scopes s ON s.scope_id=c.scope_id JOIN splits sp ON sp.split_id=c.split_id "
            "WHERE e.experiment_id=?", (prepared.experiment_id,),
        ).fetchone()
        db.execute("INSERT INTO candidates(candidate_id,experiment_id,job_id,attempt_id,family,status,config_sha256) "
                   "VALUES(?,?,?,?,?,'completed',?)", ("candidate", prepared.experiment_id, cv_job.job_id,
                   "cv-attempt", "dummy", "config-hash"))
    key = _key(repo, create=True)
    identifier = _scope_hmac(key, scope["canonical_sha256"], scope["target"], scope["task"])
    with repo._transaction() as db:
        db.execute("INSERT INTO scope_tombstones(scope_hmac,version,state) VALUES(?,1,?)", (identifier, state))
    digest = compute_candidate_digest("candidate", "dummy", scope["manifest_sha256"], "config-hash", "rmse", 1.0, 42)
    bundle = {"candidates": [{"family": "dummy", "eligible": True, "model_seed": 42,
                              "summary": [{"name": "rmse", "mean": 1.0}]}]}
    with patch.object(repo, "read_published_results", return_value=bundle):
        with pytest.raises(ConflictError):
            if entrypoint == "service":
                reserve(repo, prepared.experiment_id, "candidate", digest, True)
            else:
                repo.reserve_finalization(scope["scope_id"], "candidate", digest,
                                          experiment_id=prepared.experiment_id)
    assert repo.get_finalization(scope["scope_id"]) is None


@pytest.mark.parametrize("state", ["reserved", "consumed"])
def test_deleted_scope_status_preserves_tombstone_lock(tmp_path, state):
    repo, prepared, _, _ = prepared_fixture(tmp_path, TaskType.REGRESSION)
    with repo._connection() as db:
        scope = db.execute(
            "SELECT s.canonical_sha256,s.target,s.task FROM experiments e "
            "JOIN configurations c ON c.configuration_id=e.configuration_id "
            "JOIN evaluation_scopes s ON s.scope_id=c.scope_id WHERE e.experiment_id=?",
            (prepared.experiment_id,),
        ).fetchone()
    key = _key(repo, create=True)
    identifier = _scope_hmac(key, scope["canonical_sha256"], scope["target"], scope["task"])
    with repo._transaction() as db:
        db.execute("INSERT INTO scope_tombstones(scope_hmac,version,state) VALUES(?,1,?)", (identifier, state))

    status = get_finalization_status(repo, prepared.experiment_id)
    assert status["state"] == state
    assert status["finalization_id"] is None
    assert status["result"] is None


@pytest.mark.parametrize("state", ["reserved", "consumed"])
def test_orphaned_scope_marker_cannot_be_reselected(tmp_path, state):
    repo, prepared, _, cv_job = prepared_fixture(tmp_path, TaskType.REGRESSION)
    with repo._transaction() as db:
        scope = db.execute(
            "SELECT c.scope_id,s.manifest_sha256 FROM experiments e "
            "JOIN configurations c ON c.configuration_id=e.configuration_id "
            "JOIN splits s ON s.split_id=c.split_id WHERE e.experiment_id=?",
            (prepared.experiment_id,),
        ).fetchone()
        db.execute("INSERT INTO candidates(candidate_id,experiment_id,job_id,attempt_id,family,status,config_sha256) "
                   "VALUES(?,?,?,?,?,'completed',?)", ("candidate", prepared.experiment_id, cv_job.job_id,
                   "cv-attempt", "dummy", "config-hash"))
        db.execute("INSERT INTO scope_lock_markers(scope_id,state) VALUES(?,?)", (scope["scope_id"], state))
    digest = compute_candidate_digest("candidate", "dummy", scope["manifest_sha256"], "config-hash", "rmse", 1.0, 42)
    bundle = {"candidates": [{"family": "dummy", "eligible": True, "model_seed": 42,
                              "summary": [{"name": "rmse", "mean": 1.0}]}]}
    with patch.object(repo, "read_published_results", return_value=bundle):
        with pytest.raises(ConflictError):
            reserve(repo, prepared.experiment_id, "candidate", digest, True)
    assert repo.get_finalization(scope["scope_id"]) is None
    assert get_finalization_status(repo, prepared.experiment_id)["state"] == state


@pytest.mark.parametrize("task", list(TaskType))
def test_stored_refit_input_never_opens_source_or_holdout(tmp_path, task, monkeypatch):
    from apps.api.services import workflow
    from pathlib import Path

    repo, prepared, run, _ = prepared_fixture(tmp_path, task)
    monkeypatch.setattr(workflow, "load_dataset", lambda *args: pytest.fail("source reopened"))
    original = Path.open
    def open_spy(path, *args, **kwargs):
        if path.name in ("holdout.json", "source.csv", "input.csv"):
            pytest.fail("refit input opened source or holdout")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", open_spy)
    loaded, loaded_run = workflow.load_refit_experiment(repo, prepared.experiment_id)
    assert loaded.context == prepared.context
    assert loaded_run == run
    assert set(loaded.context.training.row_ids).isdisjoint(loaded.context.split.holdout_row_ids)


def test_stored_training_input_tampering_fails_closed(tmp_path):
    from apps.api.services.workflow import load_refit_experiment

    repo, prepared, _, _ = prepared_fixture(tmp_path, TaskType.REGRESSION)
    with repo._connection() as db:
        row = db.execute(
            "SELECT c.scope_id,c.split_id FROM experiments e JOIN configurations c "
            "ON c.configuration_id=e.configuration_id WHERE e.experiment_id=?",
            (prepared.experiment_id,),
        ).fetchone()
    partition = repo.path.parent / "datasets" / row["scope_id"] / row["split_id"] / "train.json"
    partition.write_bytes(partition.read_bytes().replace(b'group-0', b'group-X', 1))
    with pytest.raises((ValueError, ConflictError)):
        load_refit_experiment(repo, prepared.experiment_id)


def test_partition_preparation_cannot_recreate_files_after_deletion(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from apps.api.services import partitions, retention
    from apps.api.services.retention import request_deletion
    from ml.data.csv_io import validate_csv

    repo, prepared, run, job = prepared_fixture(tmp_path, TaskType.REGRESSION)
    repo.request_cancel(job.job_id)
    data = validate_csv(tmp_path / "input.csv", run.limits)
    with repo._connection() as db:
        row = db.execute("SELECT c.dataset_id,c.scope_id FROM experiments e JOIN configurations c "
                         "ON c.configuration_id=e.configuration_id WHERE e.experiment_id=?",
                         (prepared.experiment_id,)).fetchone()
    resolved, release = Event(), Event()
    original = partitions._folder

    def pause_after_check(*args, **kwargs):
        folder = original(*args, **kwargs)
        resolved.set()
        assert release.wait(15)
        return folder

    monkeypatch.setattr(partitions, "_folder", pause_after_check)
    monkeypatch.setattr(retention, '_delete_details', lambda *args: (_ for _ in ()).throw(OSError('fixture interruption')))
    with ThreadPoolExecutor(max_workers=2) as executor:
        writing = executor.submit(partitions.save_training_partition, repo, prepared.experiment_id,
                                  data, prepared.context.split)
        try:
            assert resolved.wait(15)
            deleting = executor.submit(request_deletion, repo, row["dataset_id"])
            # In the broken implementation deletion finishes while preparation is
            # paused, then preparation recreates the supposedly removed directory.
            from concurrent.futures import TimeoutError
            try:
                deleting.result(timeout=1)
            except TimeoutError:
                pass
        finally:
            release.set()
        writing.result(timeout=20)
        assert deleting.result(timeout=20)["state"] == "deletion_pending"
    assert not (repo.path.parent / "datasets" / row["scope_id"]).exists()


def test_partition_preparation_rejects_existing_deletion_intent(tmp_path, monkeypatch):
    from apps.api.services import retention
    from apps.api.services.partitions import save_training_partition
    from apps.api.services.retention import request_deletion
    from ml.data.csv_io import validate_csv

    repo, prepared, run, job = prepared_fixture(tmp_path, TaskType.REGRESSION)
    repo.request_cancel(job.job_id)
    data = validate_csv(tmp_path / "input.csv", run.limits)
    with repo._connection() as db:
        row = db.execute("SELECT c.dataset_id,c.scope_id FROM experiments e JOIN configurations c "
                         "ON c.configuration_id=e.configuration_id WHERE e.experiment_id=?",
                         (prepared.experiment_id,)).fetchone()
    monkeypatch.setattr(retention, '_delete_details', lambda *args: (_ for _ in ()).throw(OSError('fixture interruption')))
    request_deletion(repo, row["dataset_id"])
    with pytest.raises(ConflictError, match="deletion"):
        save_training_partition(repo, prepared.experiment_id, data, prepared.context.split)
    assert not (repo.path.parent / "datasets" / row["scope_id"]).exists()


def test_real_holdout_partition_requires_durable_start_and_is_single_use(reservation):
    from apps.api.services.finalization import start_evaluation
    from ml.evaluation.finalize import read_holdout

    repo, prepared, _, selection, job, _ = reservation
    owner, claimed = claim_finalization(repo, job)
    with pytest.raises((TypeError, PermissionError)):
        read_holdout(repo, None)
    capability = start_evaluation(repo, selection.finalization_id, selection.candidate_digest,
                                  owner=owner, job_id=job.job_id, attempt_id=claimed.attempt_id)
    view = read_holdout(repo, capability)
    assert view.row_ids == prepared.context.split.holdout_row_ids
    assert set(view.row_ids).isdisjoint(prepared.context.training.row_ids)
    assert view.targets == tuple(float(i * 1.5) for i in view.row_ids)
    assert repo.get_finalization(selection.scope_id)["state"] == "evaluating"
    with pytest.raises(ConflictError):
        read_holdout(repo, capability)


def test_real_holdout_reader_rejects_fenced_attempt_before_open(reservation, monkeypatch):
    from apps.api.services.finalization import start_evaluation
    from ml.evaluation.finalize import read_holdout

    repo, _, _, selection, job, _ = reservation
    owner, claimed = claim_finalization(repo, job)
    capability = start_evaluation(repo, selection.finalization_id, selection.candidate_digest,
                                  owner=owner, job_id=job.job_id, attempt_id=claimed.attempt_id)
    with repo._transaction() as db:
        db.execute("UPDATE worker_lease SET generation=generation+1 WHERE singleton=1")
    from pathlib import Path
    original = Path.open
    def open_spy(path, *args, **kwargs):
        if path.name == "holdout.json":
            pytest.fail("fenced attempt opened holdout")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", open_spy)
    with pytest.raises(ConflictError):
        read_holdout(repo, capability)


def test_holdout_corruption_after_start_consumes_authorization(reservation):
    from apps.api.services.finalization import start_evaluation
    from ml.evaluation.finalize import read_holdout

    repo, prepared, _, selection, job, _ = reservation
    with repo._connection() as db:
        split_id = db.execute("SELECT c.split_id FROM experiments e JOIN configurations c "
                              "ON c.configuration_id=e.configuration_id WHERE e.experiment_id=?",
                              (prepared.experiment_id,)).fetchone()[0]
    path = repo.path.parent / "datasets" / selection.scope_id / split_id / "holdout.json"
    path.write_bytes(path.read_bytes().replace(b'group-0', b'group-X', 1))
    owner, claimed = claim_finalization(repo, job)
    capability = start_evaluation(repo, selection.finalization_id, selection.candidate_digest,
                                  owner=owner, job_id=job.job_id, attempt_id=claimed.attempt_id)
    with pytest.raises(ValueError, match="checksum"):
        read_holdout(repo, capability)
    assert repo.get_finalization(selection.scope_id)["state"] == "evaluating"
    with pytest.raises(ConflictError):
        read_holdout(repo, capability)
    with pytest.raises(ConflictError):
        repo.retry_pre_evaluation(selection.finalization_id, "after-corruption")


def _spawned_holdout_reader(db_path, incoming, outgoing):
    from ml.evaluation.finalize import read_holdout
    capability = incoming.get(timeout=30)
    view = read_holdout(JobRepository(db_path), capability)
    outgoing.put((os.getpid(), view.row_ids, view.targets))


def test_spawned_child_reads_actual_holdout_after_start(reservation):
    from apps.api.services.finalization import start_evaluation

    repo, prepared, _, selection, job, _ = reservation
    with repo._transaction() as db:
        db.execute("UPDATE jobs SET state='cancelled' WHERE kind='cv' AND state='queued'")
    owner = WorkerIdentity("spawned-reader", repo.lease_generation())
    claimed = repo.claim_next(owner, kind="finalization",
                              supervisor_process=(os.getpid(), psutil.Process().create_time()))
    ctx = multiprocessing.get_context("spawn")
    incoming, outgoing = ctx.Queue(), ctx.Queue()
    child = ctx.Process(target=_spawned_holdout_reader, args=(repo.path, incoming, outgoing))
    child.start()
    try:
        repo.record_child(owner, job.job_id, claimed.attempt_id, child.pid,
                          psutil.Process(child.pid).create_time())
        capability = start_evaluation(repo, selection.finalization_id, selection.candidate_digest,
                                      owner=owner, job_id=job.job_id, attempt_id=claimed.attempt_id)
        incoming.put(capability)
        pid, ids, targets = outgoing.get(timeout=40)
        child.join(timeout=10)
        assert child.exitcode == 0 and pid == child.pid and pid != os.getpid()
        assert ids == prepared.context.split.holdout_row_ids
        assert targets == tuple(float(i * 1.5) for i in ids)
        with repo._connection() as db:
            assert db.execute("SELECT used FROM evaluation_authorizations WHERE finalization_id=?",
                              (selection.finalization_id,)).fetchone()[0] == 1
    finally:
        if child.is_alive():
            child.terminate()
            child.join(timeout=10)
        incoming.close()
        outgoing.close()


def test_equivalent_upload_deletion_removes_shared_partitions(tmp_path):
    from fastapi.testclient import TestClient
    from apps.api.main import create_app
    from tests.integration.test_retention import TOKEN, prepared

    repo = JobRepository(tmp_path / "metadata.sqlite3")
    with TestClient(create_app(repo, session_token=TOKEN), base_url="http://localhost:8000",
                    headers={"X-ModelArena-Token": TOKEN}) as client:
        original, experiment_id, csv = prepared(client)
        equivalent = client.post('/api/v1/datasets', files={'file': ('b.csv', csv.replace(b'\n', b'\r\n'))})
        assert equivalent.status_code == 201
        other = equivalent.json()['dataset_id']
        assert other != original
        with repo._connection() as db:
            scope = db.execute("SELECT c.scope_id FROM experiments e JOIN configurations c "
                               "ON c.configuration_id=e.configuration_id WHERE e.experiment_id=?",
                               (experiment_id,)).fetchone()[0]
        folder = tmp_path / 'datasets' / scope
        assert folder.exists()
        response = client.request('DELETE', f'/api/v1/datasets/{other}', json={'acknowledge': True})
        assert response.status_code == 200 and response.json()['state'] == 'deleted'
        assert not response.json()['file_cleanup_failed']
        assert not folder.exists()


def _upload_equivalent_fixture(repo, tmp_path, limits):
    from apps.api.services.datasets import publish_upload, upload_root

    # Exercise the actual upload path with distinct bytes and the same rows.
    staging = upload_root(repo) / 'equivalent.csv'
    original = (tmp_path / 'input.csv').read_bytes()
    normalized = original.replace(b'\r\n', b'\n')
    content = normalized if normalized != original else normalized.replace(b'\n', b'\r\n')
    staging.write_bytes(content)
    result = publish_upload(repo, staging, limits)
    staging.unlink(missing_ok=True)
    with repo._connection() as db:
        count = db.execute('SELECT count(*) FROM datasets WHERE canonical_sha256=?',
                           (result['canonical_sha256'],)).fetchone()[0]
    assert count == 2
    return result['dataset_id']


def test_retry_after_equivalent_dataset_deletion_is_rejected(reservation, tmp_path):
    from apps.api.services.retention import request_deletion
    from uuid import uuid4

    repo, _, run, selection, job, _ = reservation
    other = _upload_equivalent_fixture(repo, tmp_path, run.limits)
    repo.request_cancel(job.job_id)
    with repo._connection() as db:
        cv = db.execute("SELECT job_id FROM jobs WHERE kind='cv'").fetchone()[0]
        # This retention path validates attempt IDs before deriving private paths.
        db.execute("UPDATE candidates SET attempt_id=? WHERE job_id=?", (str(uuid4()), cv))
    repo.request_cancel(cv)
    assert request_deletion(repo, other)['state'] == 'deletion_pending'
    with pytest.raises(ConflictError, match='deletion'):
        repo.retry_pre_evaluation(selection.finalization_id, 'after-equivalent-deletion')
    with pytest.raises(ConflictError, match='deletion'):
        repo.enqueue_finalization(selection.finalization_id, 'after-equivalent-deletion')


def test_equivalent_upload_deletion_serializes_with_partition_preparation(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError
    from threading import Event
    from apps.api.services import partitions, retention
    from apps.api.services.retention import request_deletion
    from ml.data.csv_io import validate_csv

    repo, prepared, run, job = prepared_fixture(tmp_path, TaskType.REGRESSION)
    repo.request_cancel(job.job_id)
    data = validate_csv(tmp_path / 'input.csv', run.limits)
    other = _upload_equivalent_fixture(repo, tmp_path, run.limits)
    with repo._connection() as db:
        scope = db.execute('SELECT scope_id FROM evaluation_scopes WHERE canonical_sha256=?',
                           (data.canonical_sha256,)).fetchone()[0]
    entered, release, deletion_started = Event(), Event(), Event()
    original = partitions._folder

    def pause(*args, **kwargs):
        folder = original(*args, **kwargs)
        entered.set()
        assert release.wait(15)
        return folder

    def delete_equivalent():
        deletion_started.set()
        return request_deletion(repo, other)

    monkeypatch.setattr(partitions, '_folder', pause)
    monkeypatch.setattr(retention, '_delete_details', lambda *args: (_ for _ in ()).throw(OSError('fixture interruption')))
    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(partitions.save_training_partition, repo, prepared.experiment_id, data, prepared.context.split)
        try:
            assert entered.wait(15)
            deleting = pool.submit(delete_equivalent)
            assert deletion_started.wait(15)
            with pytest.raises(TimeoutError):
                deleting.result(timeout=1)
        finally:
            release.set()
        writer.result(timeout=20)
        assert deleting.result(timeout=20)['state'] == 'deletion_pending'
    assert not (tmp_path / 'datasets' / scope).exists()
    with pytest.raises(ConflictError, match='deletion'):
        partitions.save_training_partition(repo, prepared.experiment_id, data, prepared.context.split)
    assert not (tmp_path / 'datasets' / scope).exists()


def _run_fixture_cv(tmp_path, task=TaskType.REGRESSION, family="dummy"):
    import shutil
    from ml.contracts import ResourceLimits, RunConfig
    from apps.api.services.datasets import upload_root
    from apps.api.workers.supervisor import WorkerSupervisor

    limits = ResourceLimits(compute_threads=2, max_epochs=2, mlp_fold_seconds=15)
    run = RunConfig(limits=limits)
    repo, prepared, run, job = prepared_fixture(tmp_path, task, run=run)
    with repo._connection() as db:
        dataset_id = db.execute("SELECT c.dataset_id FROM experiments e JOIN configurations c "
                                "ON c.configuration_id=e.configuration_id WHERE e.experiment_id=?",
                                (prepared.experiment_id,)).fetchone()[0]
    dest_dir = upload_root(repo) / dataset_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(tmp_path / "input.csv", dest_dir / "source.csv")

    worker = WorkerSupervisor(repo, workload="classical", load_from_storage=True, limits=limits)
    completed_cv = worker.run_once()
    assert completed_cv is not None and completed_cv.state == "completed"
    with repo._connection() as db:
        cands = db.execute("SELECT candidate_id, family, config_sha256 FROM candidates WHERE job_id=? AND family=?",
                           (job.job_id, family)).fetchall()
        assert len(cands) == 1
        cand_id, cand_family, config_sha = cands[0]
        scope = db.execute("SELECT c.scope_id, s.manifest_sha256 FROM experiments e "
                           "JOIN configurations c ON c.configuration_id=e.configuration_id "
                           "JOIN splits s ON s.split_id=c.split_id WHERE e.experiment_id=?",
                           (prepared.experiment_id,)).fetchone()
    bundle = repo.read_published_results(job.job_id)
    cand_data = next(c for c in bundle["candidates"] if c["family"] == cand_family)
    metric_name = "f1" if task == TaskType.BINARY_CLASSIFICATION else "rmse"
    score = next(s["mean"] for s in cand_data["summary"] if s["name"] == metric_name)
    digest = compute_candidate_digest(cand_id, cand_family, scope["manifest_sha256"], config_sha,
                                      metric_name, score, cand_data.get("model_seed", 42))
    return repo, prepared, run, cand_id, digest, scope["scope_id"]


def test_production_finalization_worker_evaluates_and_publishes_once_with_repeated_retrieval(tmp_path):
    from fastapi.testclient import TestClient
    from apps.api.main import create_app
    from tests.integration.test_retention import TOKEN

    repo, prepared, run, cand_id, digest, scope_id = _run_fixture_cv(tmp_path)
    from apps.api.services.leaderboard import get_candidate
    from pathlib import Path
    original_open = Path.open
    def guarded_open(path, *args, **kwargs):
        if path.name == "holdout.json":
            pytest.fail("GET candidate opened holdout")
        return original_open(path, *args, **kwargs)
    with patch.object(Path, "open", guarded_open), \
         patch.object(repo, "reserve_finalization", side_effect=AssertionError("GET reserved")), \
         patch("ml.evaluation.finalize.read_holdout", side_effect=AssertionError("GET read holdout")), \
         patch("ml.evaluation.finalize.score_holdout", side_effect=AssertionError("GET scored")), \
         patch("ml.training.refit.refit_selected", side_effect=AssertionError("GET refit")):
        assert get_candidate(repo, cand_id)["candidate_digest"] == digest
        with TestClient(create_app(repo, session_token=TOKEN), base_url="http://localhost:8000",
                        headers={"X-ModelArena-Token": TOKEN}) as candidate_client:
            candidate_response = candidate_client.get(f"/api/v1/candidates/{cand_id}")
            assert candidate_response.status_code == 200
            assert candidate_response.json()["candidate_digest"] == digest
    with repo._connection() as db:
        assert db.execute("SELECT count(*) FROM finalizations").fetchone()[0] == 0
    selection, job = reserve(repo, prepared.experiment_id, cand_id, digest, acknowledge=True)
    assert job is not None and job.kind == "finalization"
    assert repo.get_finalization(scope_id)["state"] == "refitting"

    worker = WorkerSupervisor(repo, workload="finalization", load_from_storage=True, limits=run.limits)
    finished = worker.run_once()
    assert finished is not None and finished.state == "completed"
    assert worker.last_child_pid is not None and worker.last_child_pid != os.getpid()

    status = get_finalization_status(repo, prepared.experiment_id)
    assert status["state"] == "evaluated"
    assert status["result"] is not None
    assert "metrics" in status["result"]
    assert status["result"]["metrics"]["task"] == "regression"
    pairs = status["result"]["regression_residuals"]
    assert len(pairs) == len(prepared.context.split.holdout_row_ids)
    assert all(len(pair) == 2 for pair in pairs)
    prediction = sum(prepared.context.training.targets) / len(prepared.context.training.targets)
    for pair, row_id in zip(pairs, prepared.context.split.holdout_row_ids, strict=True):
        assert pair == pytest.approx([prediction, row_id * 1.5 - prediction])
    assert pairs == repo.read_published_final_result(scope_id)["regression_residuals"]

    with repo._connection() as db:
        used = db.execute("SELECT used FROM evaluation_authorizations WHERE finalization_id=?",
                          (selection.finalization_id,)).fetchone()[0]
    assert used == 1

    client = TestClient(create_app(repo, session_token=TOKEN), base_url="http://localhost:8000",
                        headers={"X-ModelArena-Token": TOKEN})
    with client:
        res1 = client.get(f"/api/v1/experiments/{prepared.experiment_id}/finalization")
        assert res1.status_code == 200
        assert res1.json()["state"] == "evaluated"
        assert res1.json()["result"] == status["result"]

        res2 = client.post(f"/api/v1/experiments/{prepared.experiment_id}/finalization",
                           json={"candidate_id": cand_id, "expected_digest": digest, "acknowledge": True})
        assert res2.status_code in (200, 202)
        assert res2.json()["state"] == "evaluated"
        assert res2.json()["result"] == status["result"]

    with repo._connection() as db:
        used_after = db.execute("SELECT used FROM evaluation_authorizations WHERE finalization_id=?",
                                (selection.finalization_id,)).fetchone()[0]
    assert used_after == 1


def test_production_finalization_pre_start_failure_permits_identical_retry(tmp_path):
    repo, prepared, run, cand_id, digest, scope_id = _run_fixture_cv(tmp_path)
    selection, job = reserve(repo, prepared.experiment_id, cand_id, digest, acknowledge=True)

    worker = WorkerSupervisor(repo, workload="finalization", load_from_storage=True, limits=run.limits,
                              options={"raise_before_evaluation": "simulated refit child failure"})
    failed_job = worker.run_once()
    assert failed_job.state in ("failed", "interrupted")

    fin = repo.get_finalization(scope_id)
    assert fin["evaluation_started_at"] is None
    assert fin["state"] == "retryable_pre_evaluation"

    with pytest.raises(ConflictError):
        repo.reserve_finalization(scope_id, cand_id, "0" * 64, experiment_id=prepared.experiment_id)

    retried_job = repo.retry_pre_evaluation(selection.finalization_id, "retry-1")
    assert retried_job.state == "queued"

    worker2 = WorkerSupervisor(repo, workload="finalization", load_from_storage=True, limits=run.limits)
    completed = worker2.run_once()
    assert completed is not None and completed.state == "completed"
    assert repo.get_finalization(scope_id)["state"] == "evaluated"


def test_production_finalization_post_start_crash_remains_locked(tmp_path):
    repo, prepared, run, cand_id, digest, scope_id = _run_fixture_cv(tmp_path)
    selection, job = reserve(repo, prepared.experiment_id, cand_id, digest, acknowledge=True)

    worker = WorkerSupervisor(repo, workload="finalization", load_from_storage=True, limits=run.limits,
                              options={"crash_after_evaluation_start": 42})
    outcome = worker.run_once()
    assert outcome.state in ("failed", "interrupted")

    fin = repo.get_finalization(scope_id)
    assert fin["evaluation_started_at"] is not None
    assert fin["state"] == "locked_failed"

    with pytest.raises(ConflictError):
        repo.retry_pre_evaluation(selection.finalization_id, "post-crash-retry")


def test_production_finalization_stale_attempt_fencing(reservation):
    repo, _, _, selection, job, _ = reservation
    owner, claimed = claim_finalization(repo, job)

    with repo._transaction() as db:
        db.execute("UPDATE worker_lease SET generation=generation+1 WHERE singleton=1")

    with pytest.raises(ConflictError):
        start_evaluation(repo, selection.finalization_id, selection.candidate_digest,
                         owner=owner, job_id=job.job_id, attempt_id=claimed.attempt_id)


def test_production_finalization_complete_staged_bundle_recovery_without_recomputation(tmp_path, monkeypatch):
    repo, prepared, run, cand_id, digest, scope_id = _run_fixture_cv(tmp_path)
    selection, job = reserve(repo, prepared.experiment_id, cand_id, digest, acknowledge=True)

    def crash_before_publish(*args, **kwargs):
        raise RuntimeError("simulated crash after staging")
    monkeypatch.setattr(repo, "publish_finalization", crash_before_publish)

    worker = WorkerSupervisor(repo, workload="finalization", load_from_storage=True, limits=run.limits)
    with pytest.raises(RuntimeError):
        worker.run_once()

    monkeypatch.undo()
    active_job = repo.get_job(job.job_id)
    assert active_job.attempt_id is not None
    with repo._transaction() as db:
        db.execute("UPDATE worker_processes SET supervisor_created=0.0 WHERE attempt_id=?", (active_job.attempt_id,))
    assert repo.reconcile_worker() is True

    fin = repo.get_finalization(scope_id)
    assert fin["state"] == "evaluated"
    assert fin["result_checksum"] is not None
    assert repo.get_job(job.job_id).state == "completed"


def test_reservation_durably_binds_evidence_and_budget_enforcing_identity(reservation):
    repo, _, _, selection, job, _ = reservation
    repo.request_cancel(job.job_id)
    with repo._transaction() as db:
        db.execute("UPDATE jobs SET state='cancelled' WHERE job_id=?", (job.job_id,))
        db.execute("UPDATE finalizations SET state='retryable_pre_evaluation' WHERE finalization_id=?",
                   (selection.finalization_id,))
        db.execute("UPDATE candidates SET config_sha256='tampered' WHERE candidate_id=?", (selection.candidate_id,))
    with pytest.raises(ConflictError):
        repo.retry_pre_evaluation(selection.finalization_id, "retry-tampered")


# --- Consolidated repository & supervisor finalization safety regressions ---


def _valid_bundle_payload(selection):
    return {
        "finalization_id": selection.finalization_id,
        "scope_id": selection.scope_id,
        "candidate_id": selection.candidate_id,
        "candidate_digest": selection.candidate_digest,
        "task": selection.task.value,
        "primary_metric": selection.primary_metric,
        "evaluation_seconds": 0.05,
        "evaluated_at": "2026-10-31T00:00:00+00:00",
        "metrics": {"task": selection.task.value, "metrics": []},
    }


def test_retry_rejects_queued_running_and_missing_child_identity(reservation):
    repo, _, _, selection, job, _ = reservation
    with pytest.raises(ConflictError):
        repo.retry_pre_evaluation(selection.finalization_id, "queued-retry")
    with repo._transaction() as db:
        db.execute("UPDATE jobs SET state='cancelled' WHERE kind='cv' AND state='queued'")
    assert repo.claim_next(WorkerIdentity("owner", 1), kind="finalization").job_id == job.job_id
    with pytest.raises(ConflictError):
        repo.retry_pre_evaluation(selection.finalization_id, "running-retry")
    with repo._transaction() as db:
        db.execute("UPDATE jobs SET state='failed',attempt_id='missing-child',owner_token='owner',owner_generation=1 WHERE job_id=?", (job.job_id,))
        db.execute("UPDATE finalizations SET state='retryable_pre_evaluation' WHERE finalization_id=?", (selection.finalization_id,))
    with pytest.raises(ConflictError):
        repo.retry_pre_evaluation(selection.finalization_id, "missing-child-retry")


def test_concurrent_retries_and_idempotency_after_queued_cancel(reservation):
    repo, _, _, selection, job, _ = reservation
    repo.request_cancel(job.job_id)
    barrier = Barrier(2)
    def attempt(key):
        barrier.wait()
        try:
            return repo.retry_pre_evaluation(selection.finalization_id, key).job_id
        except ConflictError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, ("retry-a", "retry-b")))
    assert len([r for r in results if r is not None]) == 1
    winning_key = "retry-a" if results[0] else "retry-b"
    assert repo.retry_pre_evaluation(selection.finalization_id, winning_key).job_id in results


def test_cross_experiment_candidate_rejected_before_scope_lock(tmp_path):
    repo, prepared, run, cv_job = prepared_fixture(tmp_path, TaskType.REGRESSION)
    other = prepare_experiment(repo, validate_csv(tmp_path / "input.csv", run.limits),
                               prepared.context.training.config, replace(run, model_seed=43))
    with repo._transaction() as db:
        db.execute("INSERT INTO candidates(candidate_id,experiment_id,job_id,attempt_id,family,status,config_sha256) "
                   "VALUES(?,?,?,?,?,'completed',?)", ("candidate", prepared.experiment_id, cv_job.job_id,
                   "cv-attempt", "dummy", "config-hash"))
    with pytest.raises(ConflictError):
        reserve(repo, other.experiment_id, "candidate", "a" * 64, True)
    with repo._connection() as db:
        assert db.execute("SELECT count(*) FROM finalizations").fetchone()[0] == 0


@pytest.mark.parametrize("liveness,allowed", [("alive", False), ("unknown", False), ("dead", True)])
def test_retry_requires_verified_child_death(reservation, liveness, allowed):
    repo, _, _, selection, job, _ = reservation
    with repo._transaction() as db:
        db.execute("UPDATE jobs SET state='failed',attempt_id='prior',owner_token='owner',owner_generation=1 WHERE job_id=?", (job.job_id,))
        db.execute("INSERT INTO worker_processes(attempt_id,supervisor_pid,supervisor_created,child_pid,child_created) VALUES('prior',1,1,2,1)")
        db.execute("UPDATE finalizations SET state='retryable_pre_evaluation' WHERE finalization_id=?", (selection.finalization_id,))
    with patch("apps.api.database.repository.process_liveness", return_value=liveness):
        if allowed:
            assert repo.retry_pre_evaluation(selection.finalization_id, "retry").job_id != job.job_id
        else:
            with pytest.raises(ConflictError):
                repo.retry_pre_evaluation(selection.finalization_id, "retry")


def test_evaluation_capability_is_bound_single_use_and_fenced(reservation):
    repo, _, _, selection, job, _ = reservation
    with pytest.raises(ConflictError):
        start_evaluation(repo, selection.finalization_id, selection.candidate_digest)
    owner, claimed = claim_finalization(repo, job)
    with pytest.raises(ConflictError):
        start_evaluation(repo, selection.finalization_id, selection.candidate_digest,
                         owner=owner, job_id=job.job_id, attempt_id="stale-attempt")
    capability = start_evaluation(repo, selection.finalization_id, selection.candidate_digest,
                                  owner=owner, job_id=job.job_id, attempt_id=claimed.attempt_id)
    values = {name: getattr(capability, name) for name in capability.__dataclass_fields__}
    for field, value in (("scope_id", "wrong"), ("attempt_id", "wrong"),
                         ("candidate_digest", "wrong"), ("_auth_token", "a" * 64)):
        with pytest.raises(ConflictError):
            fixture_evaluate_holdout(repo, HoldoutCapability._issue(**(values | {field: value})))
    assert fixture_evaluate_holdout(repo, capability).scope_id == selection.scope_id
    with pytest.raises(ConflictError):
        fixture_evaluate_holdout(repo, capability)
    with pytest.raises(ConflictError):
        repo.retry_pre_evaluation(selection.finalization_id, "after-start")


def test_concurrent_evaluation_start_has_one_winner(reservation):
    repo, _, _, selection, job, _ = reservation
    owner, claimed = claim_finalization(repo, job)
    barrier = Barrier(2)
    def attempt(_):
        barrier.wait()
        try:
            return start_evaluation(repo, selection.finalization_id, selection.candidate_digest,
                                    owner=owner, job_id=job.job_id, attempt_id=claimed.attempt_id)
        except ConflictError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, range(2)))
    assert sum(result is not None for result in results) == 1


@pytest.mark.parametrize("sample", [None, [[1.25, -0.5], [2.0, 3.0]]])
def test_final_result_legacy_and_sample_publication(reservation, sample):
    from apps.api.database.repository import NotFoundError
    repo, prepared, _, selection, job, _ = reservation
    owner, claimed = claim_finalization(repo, job)
    capability = start_evaluation(repo, selection.finalization_id, selection.candidate_digest,
                                  owner=owner, job_id=job.job_id, attempt_id=claimed.attempt_id)
    repo.consume_holdout_authorization(capability)
    payload = {**_valid_bundle_payload(selection), "evaluation_seconds": 0.1, "evaluated_at": "now"}
    if sample is not None:
        payload["regression_residuals"] = sample
    folder, checksum = stage_final_bundle(repo.path.parent, selection.finalization_id, selection.scope_id,
                                          claimed.attempt_id, selection.candidate_id, payload)
    assert get_finalization_status(repo, prepared.experiment_id)["result"] is None
    with pytest.raises(NotFoundError):
        repo.read_published_final_result(selection.scope_id)
    repo.publish_finalization(owner, job.job_id, claimed.attempt_id, selection.finalization_id,
                              str(folder), checksum)
    assert repo.read_published_final_result(selection.scope_id) == payload
    assert get_finalization_status(repo, prepared.experiment_id)["result"] == payload


@pytest.mark.parametrize("sample", [[[True, 1]], [[1, "2"]], [[1]], [[1, 2, 3]], [[1, 2]] * 2001])
def test_invalid_residual_sample_cannot_publish(reservation, sample):
    repo, _, _, selection, job, _ = reservation
    owner, claimed = claim_finalization(repo, job)
    capability = start_evaluation(repo, selection.finalization_id, selection.candidate_digest,
                                  owner=owner, job_id=job.job_id, attempt_id=claimed.attempt_id)
    repo.consume_holdout_authorization(capability)
    payload = {**_valid_bundle_payload(selection), "regression_residuals": sample}
    folder, checksum = stage_final_bundle(repo.path.parent, selection.finalization_id, selection.scope_id,
                                          claimed.attempt_id, selection.candidate_id, payload)
    with pytest.raises(ValueError, match="schema or identity"):
        repo.publish_finalization(owner, job.job_id, claimed.attempt_id, selection.finalization_id,
                                  str(folder), checksum)
    assert repo.get_finalization(selection.scope_id)["state"] == "evaluating"


@pytest.mark.parametrize("task,sample", [("regression", [[float("inf"), 2]]),
                                         ("regression", [[1, float("nan")]]),
                                         ("binary_classification", [[1, 2]])])
def test_nonfinite_or_classification_residual_payload_is_invalid(task, sample):
    payload = {"finalization_id": "f", "scope_id": "s", "candidate_id": "c", "task": task,
               "primary_metric": "rmse", "metrics": {"task": task, "metrics": []},
               "evaluation_seconds": 0.1, "evaluated_at": "now", "regression_residuals": sample}
    assert not validate_final_result_payload(payload)


@pytest.mark.parametrize("state", ["reserved", "refitting", "evaluating", "locked_failed"])
def test_unpublished_states_do_not_disclose_final_result(reservation, state):
    repo, prepared, _, selection, _, _ = reservation
    with repo._transaction() as db:
        db.execute("UPDATE finalizations SET state=? WHERE finalization_id=?", (state, selection.finalization_id))
    status = get_finalization_status(repo, prepared.experiment_id)
    assert status["state"] == state and status["result"] is None


def test_stale_finalization_supervisor_and_cancel_lock_and_recovery(reservation):
    repo, _, run, selection, job, _ = reservation
    owner, claimed = claim_finalization(repo, job)
    worker = WorkerSupervisor(repo, workload="finalization", limits=run.limits)
    worker.owner = owner
    with repo._transaction() as db:
        db.execute("UPDATE worker_lease SET generation=generation+1, owner_token='new-owner' WHERE singleton=1")
    with pytest.raises(ConflictError):
        worker._publish(claimed, claimed.attempt_id, _Outcome("failed", "failed", "child_exited"))
    with repo._connection() as db:
        lease = db.execute("SELECT owner_token,active_job_id FROM worker_lease WHERE singleton=1").fetchone()
    assert tuple(lease) == ("new-owner", job.job_id)


def test_cancel_before_publication_durably_locks(reservation):
    repo, _, _, selection, job, _ = reservation
    owner, claimed = claim_finalization(repo, job)
    with repo._transaction() as db:
        db.execute("UPDATE finalizations SET state='evaluating',evaluation_started_at='now',attempt_id=? WHERE finalization_id=?",
                   (claimed.attempt_id, selection.finalization_id))
    repo.request_cancel(job.job_id)
    result = repo.publish_finalization(owner, job.job_id, claimed.attempt_id, selection.finalization_id,
                                       "unused", "unused")
    assert result.state == "cancelled"
    assert repo.get_finalization(selection.scope_id)["state"] == "locked_failed"
    assert repo.reconcile_worker()


def test_live_supervisor_recovery_releases_lease_and_rejects_corrupt_bundles(reservation):
    repo, _, run, selection, job, _ = reservation
    owner, claimed = claim_finalization(repo, job)
    with repo._transaction() as db:
        db.execute("UPDATE finalizations SET state='evaluating',evaluation_started_at='now',attempt_id=? WHERE finalization_id=?",
                   (claimed.attempt_id, selection.finalization_id))
    stage_final_bundle(repo.path.parent, selection.finalization_id, selection.scope_id,
                       claimed.attempt_id, "wrong-candidate", {"ok": True})
    with repo._transaction() as db:
        fin = db.execute("SELECT * FROM finalizations WHERE finalization_id=?", (selection.finalization_id,)).fetchone()
        assert not repo._try_recover_staged_final_bundle(db, fin, claimed.attempt_id, "now")
    # Overwrite with valid staged bundle and verify live supervisor recovery publishes & releases lease
    import shutil
    shutil.rmtree(repo.path.parent / "final" / selection.scope_id / claimed.attempt_id)
    stage_final_bundle(repo.path.parent, selection.finalization_id, selection.scope_id,
                       claimed.attempt_id, selection.candidate_id, _valid_bundle_payload(selection))
    worker = WorkerSupervisor(repo, workload="finalization", limits=run.limits)
    worker.owner = owner
    result = worker._publish(claimed, claimed.attempt_id, _Outcome("failed", "failed", "child_exited"))
    assert result.state == "completed"
    with repo._connection() as db:
        assert db.execute("SELECT active_job_id FROM worker_lease WHERE singleton=1").fetchone()[0] is None


def test_production_worker_claims_finalization(reservation, monkeypatch):
    repo, _, run, _, job, _ = reservation
    with repo._transaction() as db:
        db.execute("UPDATE jobs SET state='cancelled' WHERE kind='cv' AND state='queued'")
    worker = WorkerSupervisor(repo, workload="classical", load_from_storage=True, claim_all=True, limits=run.limits)
    monkeypatch.setattr(worker, "_execute", lambda claimed: claimed)
    assert worker.run_once().job_id == job.job_id
