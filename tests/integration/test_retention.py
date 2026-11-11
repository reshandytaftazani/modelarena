"""Deletion intents fence active jobs and never claim unverified erasure."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
import sys

from fastapi.testclient import TestClient
import pytest

from apps.api.database.repository import ConflictError, JobRepository, NotFoundError, WorkerIdentity
from apps.api.main import create_app
from apps.api.services.retention import request_deletion


TOKEN = 'a' * 43


def prepared(client):
    csv = ('x,target\n' + '\n'.join(f'{i},{i * 2}' for i in range(100))).encode()
    dataset_id = client.post('/api/v1/datasets', files={'file': ('a.csv', csv)}).json()['dataset_id']
    config_id = client.post(f'/api/v1/datasets/{dataset_id}/configurations', json={
        'task': 'regression', 'target': 'target', 'features': [{'name': 'x', 'dtype': 'numeric'}]}).json()['configuration_id']
    experiment_id = client.post('/api/v1/experiments', json={'configuration_id': config_id}).json()['experiment_id']
    return dataset_id, experiment_id, csv


def test_active_references_prevent_deletion_then_intent_blocks_new_work(tmp_path, monkeypatch):
    from apps.api.services import retention
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, experiment_id, csv = prepared(client)
        disclosure = client.get(f'/api/v1/datasets/{dataset_id}/deletion-disclosure')
        assert disclosure.status_code == 200
        assert disclosure.json()['linked_experiments'] >= 1
        assert disclosure.json()['confirmed_deletion_supported'] is True
        assert 'scope_hmac' not in disclosure.text
        job = client.post(f'/api/v1/experiments/{experiment_id}/jobs', json={'idempotency_key': 'one'}).json()['job_id']
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 409
        assert (tmp_path / 'uploads' / dataset_id / 'source.csv').exists()
        client.post(f'/api/v1/jobs/{job}/cancel')
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': False}).status_code == 422
        monkeypatch.setattr(retention, '_delete_details', lambda *args: (_ for _ in ()).throw(OSError('fixture interruption')))
        deleted = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert deleted.status_code == 202
        assert deleted.json()['state'] == 'deletion_pending'
        assert not (tmp_path / 'uploads' / dataset_id / 'source.csv').exists()
        assert client.post(f'/api/v1/experiments/{experiment_id}/jobs', json={'idempotency_key': 'two'}).status_code == 409
        assert client.post('/api/v1/datasets', files={'file': ('a.csv', csv)}).status_code == 409
        assert client.post('/api/v1/datasets', files={'file': ('a.csv', csv.replace(b'\n', b'\r\n'))}).status_code == 409
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).json()['state'] == 'deletion_pending'


def test_locked_file_stays_pending_and_retry_is_safe(tmp_path, monkeypatch):
    from apps.api.services import retention
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, _ = prepared(client)
        original = retention._remove_file
        monkeypatch.setattr(retention, '_remove_file', lambda _: (_ for _ in ()).throw(PermissionError()))
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 202 and response.json()['state'] == 'deletion_pending'
        assert (tmp_path / 'uploads' / dataset_id / 'source.csv').exists()
        monkeypatch.setattr(retention, '_remove_file', original)
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 200
        assert not (tmp_path / 'uploads' / dataset_id / 'source.csv').exists()


def test_running_job_rejects_deletion_without_recording_intent(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, experiment_id, _ = prepared(client)
        job_id = client.post(f'/api/v1/experiments/{experiment_id}/jobs', json={'idempotency_key': 'running'}).json()['job_id']
        claimed = repo.claim_next(WorkerIdentity('test-worker', repo.lease_generation()))
        assert claimed.job_id == job_id and claimed.state == 'running'
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 409
        with repo._connection() as db:
            assert db.execute('SELECT count(*) FROM deletion_intents').fetchone()[0] == 0
        assert (tmp_path / 'uploads' / dataset_id / 'source.csv').exists()


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows exclusive file handle acceptance')
def test_real_windows_locked_upload_remains_pending_until_handle_closed(tmp_path):
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                   wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, _ = prepared(client)
        path = tmp_path / 'uploads' / dataset_id / 'source.csv'
        handle = kernel.CreateFileW(str(path), 0x80000000, 0, None, 3, 0x80, None)
        assert handle != wintypes.HANDLE(-1).value
        try:
            response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
            assert response.status_code == 202
            assert response.json()['state'] == 'deletion_pending'
            assert response.json()['file_cleanup_failed'] is True
            assert path.exists()
        finally:
            kernel.CloseHandle(handle)
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 200 and response.json()['state'] == 'deleted'
        assert response.json()['file_cleanup_failed'] is False
        assert not path.exists()


def test_schema_v2_migrates_with_existing_datasets(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with repo._connection() as db:
        db.execute('DROP TABLE deletion_intents')
        db.execute('PRAGMA user_version=2')
    migrated = JobRepository(repo.path)
    with migrated._connection() as db:
        assert db.execute('PRAGMA user_version').fetchone()[0] == 8
        assert db.execute("SELECT name FROM sqlite_master WHERE name='deletion_intents'").fetchone()


def test_schema_v3_migrates_without_losing_existing_dataset(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, experiment_id, _ = prepared(client)
        job_id = repo.enqueue_cv(experiment_id, 'migration-existing-job').job_id
    with repo._connection() as db:
        db.execute('DROP TABLE worker_presence')
        db.execute('DROP TABLE scope_lock_markers')
        db.execute('DROP TABLE scope_tombstones')
        db.execute('PRAGMA user_version=3')
    migrated = JobRepository(repo.path)
    with migrated._connection() as db:
        assert db.execute('PRAGMA user_version').fetchone()[0] == 8
        assert db.execute('SELECT 1 FROM datasets WHERE dataset_id=?', (dataset_id,)).fetchone()
        assert db.execute('SELECT 1 FROM jobs WHERE job_id=?', (job_id,)).fetchone()
        assert db.execute("SELECT count(*) FROM sqlite_master WHERE name IN ('worker_presence','scope_lock_markers','scope_tombstones')").fetchone()[0] == 3


def test_schema_v7_preserves_intent_and_tombstone(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, _ = prepared(client)
    with repo._connection() as db:
        db.execute('DROP INDEX one_cleanup_owner')
        db.execute('DROP TABLE report_references')
        for column in ('inventory_json', 'cleanup_owner', 'cleanup_pid', 'cleanup_created'):
            db.execute(f'ALTER TABLE deletion_intents DROP COLUMN {column}')
        db.execute('INSERT INTO deletion_intents(dataset_id,created_at) VALUES(?,?)', (dataset_id, 'before'))
        db.execute("INSERT INTO scope_tombstones VALUES(?,1,'consumed')", ('a' * 64,))
        db.execute('PRAGMA user_version=7')
    migrated = JobRepository(repo.path)
    with migrated._connection() as db:
        assert db.execute('PRAGMA user_version').fetchone()[0] == 8
        assert db.execute('SELECT created_at FROM deletion_intents WHERE dataset_id=?', (dataset_id,)).fetchone()[0] == 'before'
        assert db.execute('SELECT state FROM scope_tombstones WHERE scope_hmac=?', ('a' * 64,)).fetchone()[0] == 'consumed'
        assert db.execute('SELECT 1 FROM datasets WHERE dataset_id=?', (dataset_id,)).fetchone()
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='report_references'").fetchone()


@pytest.mark.parametrize('version', [1, 4, 5, 6])
def test_supported_older_schema_migrations_preserve_records(tmp_path, version):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, experiment_id, _ = prepared(client)
    job_id = repo.enqueue_cv(experiment_id, 'legacy-migration').job_id
    with repo._connection() as db:
        db.execute('DROP INDEX one_cleanup_owner')
        db.execute('DROP TABLE report_references')
        for column in ('inventory_json', 'cleanup_owner', 'cleanup_pid', 'cleanup_created'):
            db.execute(f'ALTER TABLE deletion_intents DROP COLUMN {column}')
        if version == 1:
            db.execute('DROP TABLE worker_processes')
            db.execute('DROP TABLE deletion_intents')
        else:
            db.execute('INSERT INTO deletion_intents VALUES(?,?)', (dataset_id, 'pending'))
            db.execute("INSERT INTO scope_tombstones VALUES(?,1,'reserved')", ('b' * 64,))
        db.execute(f'PRAGMA user_version={version}')
    migrated = JobRepository(repo.path)
    with migrated._connection() as db:
        assert db.execute('PRAGMA user_version').fetchone()[0] == 8
        assert db.execute('SELECT 1 FROM datasets WHERE dataset_id=?', (dataset_id,)).fetchone()
        assert db.execute('SELECT 1 FROM jobs WHERE job_id=?', (job_id,)).fetchone()
        if version != 1:
            assert db.execute('SELECT created_at FROM deletion_intents WHERE dataset_id=?', (dataset_id,)).fetchone()[0] == 'pending'
            assert db.execute('SELECT state FROM scope_tombstones WHERE scope_hmac=?', ('b' * 64,)).fetchone()[0] == 'reserved'


@pytest.mark.parametrize('route', ['configuration', 'experiment'])
def test_stale_api_preparation_cannot_recreate_deleted_data(tmp_path, monkeypatch, route):
    from apps.api.services import workflow

    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    entered, release = Event(), Event()
    original = workflow.prepare_experiment

    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(30)
        return original(*args, **kwargs)

    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, experiment_id, csv = prepared(client)
        with repo._connection() as db:
            configuration_id = db.execute('SELECT configuration_id FROM experiments WHERE experiment_id=?',
                                          (experiment_id,)).fetchone()[0]
        monkeypatch.setattr(workflow, 'prepare_experiment', paused)

        def prepare():
            if route == 'configuration':
                return client.post(f'/api/v1/datasets/{dataset_id}/configurations', json={
                    'task': 'regression', 'target': 'target',
                    'features': [{'name': 'x', 'dtype': 'numeric'}]})
            return client.post('/api/v1/experiments', json={'configuration_id': configuration_id})

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(prepare)
            try:
                assert entered.wait(30)
                deleted = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
                assert deleted.status_code == 200 and deleted.json()['state'] == 'deleted'
                reupload = client.post('/api/v1/datasets', files={'file': ('again.csv', csv)})
                assert reupload.status_code == 201
                assert reupload.json()['dataset_id'] != dataset_id
            finally:
                release.set()
            assert future.result(timeout=30).status_code == 404
        with repo._connection() as db:
            assert db.execute('SELECT count(*) FROM datasets').fetchone()[0] == 1
            for table in ('configurations', 'experiments', 'evaluation_scopes', 'splits'):
                assert db.execute(f'SELECT count(*) FROM {table}').fetchone()[0] == 0
        assert not any((tmp_path / 'datasets').rglob('*.json'))


def test_trusted_direct_preparation_still_creates_dataset(tmp_path):
    from apps.api.services.jobs import prepare_experiment
    from ml.contracts import DatasetConfig, FeatureColumn, FeatureSchema, FeatureType, RunConfig, TaskType
    from ml.data.csv_io import validate_csv

    source = tmp_path / 'input.csv'
    source.write_text('x,target\n' + '\n'.join(f'{i},{i * 2}' for i in range(100)), encoding='utf-8')
    run = RunConfig()
    config = DatasetConfig(TaskType.REGRESSION, 'target', FeatureSchema((FeatureColumn('x', FeatureType.NUMERIC),)))
    repo = JobRepository(tmp_path / 'private' / 'metadata.sqlite3')
    result = prepare_experiment(repo, validate_csv(source, run.limits), config, run)
    with repo._connection() as db:
        assert db.execute('SELECT 1 FROM experiments WHERE experiment_id=?', (result.experiment_id,)).fetchone()
        assert db.execute('SELECT count(*) FROM datasets').fetchone()[0] == 1


def test_real_pinned_tracking_purge_preserves_unrelated_deleted_run(tmp_path):
    import importlib.metadata
    import sqlite3
    from mlflow.tracking import MlflowClient

    assert importlib.metadata.version('mlflow') == '3.17.2'
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, experiment_id, _ = prepared(client)
        job = repo.enqueue_cv(experiment_id, 'tracked')
        owner = WorkerIdentity('fixture', repo.lease_generation())
        claimed = repo.claim_next(owner)
        repo.finish_job(owner, job.job_id, claimed.attempt_id, state='failed', stage='failed')
        tracking = MlflowClient(tracking_uri='sqlite:///' + (tmp_path / 'mlflow.sqlite3').as_posix())
        artifact_root = tmp_path / 'mlflow-artifacts'
        artifact_root.mkdir()
        target_exp = tracking.create_experiment('modelarena-' + experiment_id, artifact_location=artifact_root.as_uri())
        other_exp = tracking.create_experiment('unrelated', artifact_location=artifact_root.as_uri())
        target = tracking.create_run(target_exp, tags={'modelarena.experiment_id': experiment_id,
                                     'modelarena.job_id': job.job_id, 'modelarena.attempt_id': claimed.attempt_id})
        other = tracking.create_run(other_exp)
        tracking.log_text(target.info.run_id, 'target private sample', 'sample.txt')
        tracking.log_param(target.info.run_id, 'fixture_param', 'private')
        tracking.log_metric(target.info.run_id, 'fixture_metric', 0.5)
        tracking.log_text(other.info.run_id, 'unrelated', 'unrelated.txt')
        tracking.delete_run(other.info.run_id)
        with sqlite3.connect(tmp_path / 'mlflow.sqlite3') as db:
            for table in ('metrics', 'latest_metrics', 'params', 'tags'):
                assert db.execute(f'SELECT 1 FROM {table} WHERE run_uuid=?', (target.info.run_id,)).fetchone()
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 200 and response.json()['state'] == 'deleted'
        with sqlite3.connect(tmp_path / 'mlflow.sqlite3') as db:
            assert db.execute('SELECT 1 FROM runs WHERE run_uuid=?', (target.info.run_id,)).fetchone() is None
            assert db.execute('SELECT 1 FROM runs WHERE run_uuid=?', (other.info.run_id,)).fetchone()
            for table in ('metrics', 'latest_metrics', 'params', 'tags'):
                assert db.execute(f'SELECT 1 FROM {table} WHERE run_uuid=?', (target.info.run_id,)).fetchone() is None
        assert not (artifact_root / target.info.run_id / 'artifacts').exists()
        assert (artifact_root / other.info.run_id / 'artifacts' / 'unrelated.txt').exists()


@pytest.mark.parametrize('association', ['deleted_model', 'cross_experiment_assessment'])
def test_tracking_association_blocks_mutation(tmp_path, association):
    import sqlite3
    from mlflow.tracking import MlflowClient
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, experiment_id, _ = prepared(client)
        job = repo.enqueue_cv(experiment_id, 'tracked-association')
        owner = WorkerIdentity('fixture', repo.lease_generation())
        claimed = repo.claim_next(owner)
        repo.finish_job(owner, job.job_id, claimed.attempt_id, state='failed', stage='failed')
        path = tmp_path / 'mlflow.sqlite3'
        tracking = MlflowClient(tracking_uri='sqlite:///' + path.as_posix())
        artifact_root = tmp_path / 'mlflow-artifacts'
        artifact_root.mkdir()
        target_exp = tracking.create_experiment('modelarena-' + experiment_id, artifact_location=artifact_root.as_uri())
        other_exp = tracking.create_experiment('other', artifact_location=artifact_root.as_uri())
        run = tracking.create_run(target_exp, tags={'modelarena.experiment_id': experiment_id,
                                  'modelarena.job_id': job.job_id, 'modelarena.attempt_id': claimed.attempt_id})
        tracking.log_text(run.info.run_id, 'private', 'sample.txt')
        if association == 'deleted_model':
            model = tracking.create_logged_model(target_exp, source_run_id=run.info.run_id)
            tracking.delete_logged_model(model.model_id)
        else:
            with sqlite3.connect(path) as db:
                db.execute('INSERT INTO assessments(assessment_id,trace_id,name,assessment_type,value,created_timestamp,'
                           'last_updated_timestamp,experiment_id,source_type,valid,assessment_metadata) '
                           'VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                           ('fixture', 'other-trace', 'check', 'feedback', '{}', 1, 1, int(other_exp), 'CODE', 1,
                            '{"mlflow.assessment.sourceRunId":"' + run.info.run_id + '"}'))
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 202 and response.json()['state'] == 'deletion_pending'
        with sqlite3.connect(path) as db:
            assert db.execute('SELECT lifecycle_stage FROM runs WHERE run_uuid=?', (run.info.run_id,)).fetchone()[0] == 'active'
            if association == 'deleted_model':
                assert db.execute('SELECT lifecycle_stage FROM logged_models WHERE model_id=?', (model.model_id,)).fetchone()[0] == 'deleted'
            else:
                assert db.execute('SELECT experiment_id FROM assessments WHERE assessment_id=?', ('fixture',)).fetchone()[0] == int(other_exp)
        assert (artifact_root / run.info.run_id / 'artifacts' / 'sample.txt').exists()


def test_reused_tracking_experiment_identity_blocks_retry(tmp_path):
    from mlflow.tracking import MlflowClient
    from ml.tracking.mlflow_store import discover_tracking, preflight_tracking_store
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        _, experiment_id, _ = prepared(client)
    path = tmp_path / 'mlflow.sqlite3'
    tracking = MlflowClient(tracking_uri='sqlite:///' + path.as_posix())
    unrelated_id = tracking.create_experiment('unrelated')
    inventory = {'experiments': [experiment_id], 'jobs': [], 'attempts': [], 'candidate_runs': [],
                 'tracking': {'experiments': {unrelated_id: experiment_id}, 'runs': {}}}
    assert preflight_tracking_store(tmp_path, inventory) == path
    with pytest.raises(RuntimeError, match='identity was reused'):
        discover_tracking(tmp_path, path, inventory)
    assert tracking.get_experiment(unrelated_id).name == 'unrelated'


def test_completed_group_deletion_preserves_unrelated_data_and_audit(tmp_path):
    import sqlite3
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, experiment_id, csv = prepared(client)
        equivalent = client.post('/api/v1/datasets', files={'file': ('b.csv', csv.replace(b'\n', b'\r\n'))}).json()['dataset_id']
        unrelated_csv = ('x,target\n' + '\n'.join(f'{i},{i * 3}' for i in range(100))).encode()
        unrelated = client.post('/api/v1/datasets', files={'file': ('other.csv', unrelated_csv)}).json()['dataset_id']
        with repo._transaction() as db:
            db.execute("INSERT INTO audit_events(occurred_at,actor,entity_id,event) VALUES('now','test','unrelated','keep')")
        disclosure = client.get(f'/api/v1/datasets/{dataset_id}/deletion-disclosure')
        assert disclosure.status_code == 200 and disclosure.json()['confirmed_deletion_supported']
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 200 and response.json()['state'] == 'deleted'
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 404
        assert not (tmp_path / 'uploads' / dataset_id).exists()
        assert not (tmp_path / 'uploads' / equivalent).exists()
        assert (tmp_path / 'uploads' / unrelated / 'source.csv').read_bytes() == unrelated_csv
        with repo._connection() as db:
            assert db.execute('SELECT 1 FROM experiments WHERE experiment_id=?', (experiment_id,)).fetchone() is None
            assert db.execute("SELECT 1 FROM audit_events WHERE entity_id='unrelated' AND event='keep'").fetchone()
            assert db.execute('SELECT count(*) FROM deletion_intents').fetchone()[0] == 0
            with pytest.raises(sqlite3.IntegrityError):
                db.execute("DELETE FROM audit_events WHERE entity_id='unrelated'")
            with pytest.raises(sqlite3.IntegrityError):
                db.execute("UPDATE audit_events SET event='changed' WHERE entity_id='unrelated'")


@pytest.mark.parametrize('liveness', ['alive', 'unknown', 'dead'])
def test_report_reference_process_identity_blocks_unless_dead(tmp_path, monkeypatch, liveness):
    from apps.api.services import retention
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, _ = prepared(client)
        with repo._transaction() as db:
            db.execute('INSERT INTO report_references VALUES(?,?,?,?)', ('fixture-ref', dataset_id, 12345, 1.0))
        monkeypatch.setattr(retention, 'process_liveness', lambda pid, created: liveness)
        monkeypatch.setattr(retention, '_cleanup', lambda *args: (_ for _ in ()).throw(OSError('maintenance')))
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == (202 if liveness == 'dead' else 409)
        with repo._connection() as db:
            assert db.execute('SELECT count(*) FROM report_references').fetchone()[0] == (0 if liveness == 'dead' else 1)


@pytest.mark.parametrize('liveness', ['alive', 'unknown', 'dead'])
def test_cleanup_owner_takeover_requires_exact_dead_identity(tmp_path, monkeypatch, liveness):
    from apps.api.services import retention
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, _ = prepared(client)
        monkeypatch.setattr(retention, '_cleanup', lambda *args: (_ for _ in ()).throw(OSError('maintenance')))
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 202
        with repo._transaction() as db:
            db.execute("UPDATE deletion_intents SET cleanup_owner='old',cleanup_pid=12345,cleanup_created=1 WHERE dataset_id=?", (dataset_id,))
        monkeypatch.setattr(retention, 'process_liveness', lambda pid, created: liveness)
        claim = retention._claim_cleanup(repo, dataset_id)
        if liveness == 'dead':
            assert claim is not None and claim[0] != 'old'
            retention._release_cleanup(repo, dataset_id, claim[0])
        else:
            assert claim is None
            with repo._connection() as db:
                assert db.execute('SELECT cleanup_owner FROM deletion_intents WHERE dataset_id=?', (dataset_id,)).fetchone()[0] == 'old'


def test_audit_trigger_and_target_deletion_roll_back_together(tmp_path):
    import sqlite3
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, experiment_id, _ = prepared(client)
        with repo._connection() as db:
            before = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE name IN ('audit_no_delete','audit_no_update')"))
            assert db.execute('SELECT 1 FROM audit_events WHERE entity_id=?', (experiment_id,)).fetchone()
            db.execute("CREATE TRIGGER fixture_block_delete BEFORE DELETE ON experiments BEGIN SELECT RAISE(ABORT,'fixture'); END")
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 202 and response.json()['state'] == 'deletion_pending'
        with repo._connection() as db:
            assert db.execute('SELECT 1 FROM audit_events WHERE entity_id=?', (experiment_id,)).fetchone()
            assert dict(db.execute("SELECT name,sql FROM sqlite_master WHERE name IN ('audit_no_delete','audit_no_update')")) == before
            with pytest.raises(sqlite3.IntegrityError):
                db.execute('DELETE FROM audit_events WHERE entity_id=?', (experiment_id,))
            db.execute('DROP TRIGGER fixture_block_delete')
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 200 and response.json()['state'] == 'deleted'


def test_interrupted_scrub_remains_pending_and_retry_completes(tmp_path, monkeypatch):
    from apps.api.services import retention
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, _ = prepared(client)
        original = retention._scrub_store
        monkeypatch.setattr(retention, '_scrub_store', lambda *args: (_ for _ in ()).throw(OSError('busy')))
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 202 and response.json()['state'] == 'deletion_pending'
        with repo._connection() as db:
            assert db.execute('SELECT inventory_json FROM deletion_intents WHERE dataset_id=?', (dataset_id,)).fetchone()[0]
            assert db.execute('SELECT 1 FROM datasets WHERE dataset_id=?', (dataset_id,)).fetchone()
        monkeypatch.setattr(retention, '_scrub_store', original)
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 200 and response.json()['state'] == 'deleted'


@pytest.mark.parametrize('after_commit', [False, True])
def test_interruption_around_checked_commit_never_returns_false_success(tmp_path, monkeypatch, after_commit):
    from apps.api.services import retention
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    original = retention._final_commit

    def interrupt(*args):
        if after_commit:
            original(*args)
        raise OSError('fixture interruption')

    monkeypatch.setattr(retention, '_final_commit', interrupt)
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}, raise_server_exceptions=False) as client:
        dataset_id, _, _ = prepared(client)
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == (500 if after_commit else 202)
        with repo._connection() as db:
            intent = db.execute('SELECT 1 FROM deletion_intents WHERE dataset_id=?', (dataset_id,)).fetchone()
            dataset = db.execute('SELECT 1 FROM datasets WHERE dataset_id=?', (dataset_id,)).fetchone()
        assert (intent is None) == after_commit
        assert (dataset is None) == after_commit
        if after_commit:
            assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 404
        else:
            monkeypatch.setattr(retention, '_final_commit', original)
            retry = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
            assert retry.status_code == 200 and retry.json()['state'] == 'deleted'


def test_checkpoint_failure_stays_pending_and_retry_completes(tmp_path, monkeypatch):
    from apps.api.services import retention
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    original = retention._checkpoint
    monkeypatch.setattr(retention, '_checkpoint', lambda db: (_ for _ in ()).throw(OSError('busy checkpoint')))
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, _ = prepared(client)
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 202 and response.json()['state'] == 'deletion_pending'
        with repo._connection() as db:
            assert db.execute('SELECT 1 FROM deletion_intents WHERE dataset_id=?', (dataset_id,)).fetchone()
        monkeypatch.setattr(retention, '_checkpoint', original)
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 200


def test_restoration_failure_after_commit_returns_success_with_warning(tmp_path, monkeypatch):
    import sqlite3
    from apps.api.services import retention
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    original_final = retention._final_commit
    real_connect = sqlite3.connect

    class ConnectionProxy:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def execute(self, sql, *args):
            if sql == 'PRAGMA journal_mode=WAL':
                raise sqlite3.OperationalError('fixture restoration failure')
            return self.connection.execute(sql, *args)

    def fail_restoration(*args):
        with monkeypatch.context() as context:
            context.setattr(retention.sqlite3, 'connect', lambda *a, **kw: ConnectionProxy(real_connect(*a, **kw)))
            return original_final(*args)

    monkeypatch.setattr(retention, '_final_commit', fail_restoration)
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, _ = prepared(client)
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 200 and response.json()['state'] == 'deleted'
        assert 'WAL restoration failed' in response.json()['disclosure']
        with repo._connection() as db:
            assert db.execute('PRAGMA journal_mode').fetchone()[0].lower() == 'delete'
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 404


@pytest.mark.parametrize('restoration_fails', [False, True])
def test_precommit_failure_preserves_pending_intent_and_attempts_wal_restoration(tmp_path, monkeypatch, restoration_fails):
    import sqlite3
    from apps.api.services import retention
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    original_final, real_connect = retention._final_commit, sqlite3.connect

    class ConnectionProxy:
        def __init__(self, connection):
            self.connection = connection

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def execute(self, sql, *args):
            if sql == 'BEGIN IMMEDIATE':
                raise sqlite3.OperationalError('fixture precommit failure')
            if restoration_fails and sql == 'PRAGMA journal_mode=WAL':
                raise sqlite3.OperationalError('fixture restoration failure')
            return self.connection.execute(sql, *args)

    def fail_before_commit(*args):
        with monkeypatch.context() as context:
            context.setattr(retention.sqlite3, 'connect', lambda *a, **kw: ConnectionProxy(real_connect(*a, **kw)))
            return original_final(*args)

    monkeypatch.setattr(retention, '_final_commit', fail_before_commit)
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, _ = prepared(client)
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 202 and response.json()['state'] == 'deletion_pending'
        with repo._connection() as db:
            assert db.execute('SELECT 1 FROM deletion_intents WHERE dataset_id=?', (dataset_id,)).fetchone()
            assert db.execute('PRAGMA journal_mode').fetchone()[0].lower() == ('delete' if restoration_fails else 'wal')
        monkeypatch.setattr(retention, '_final_commit', original_final)
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 200


def test_sample_bearing_default_temporary_and_controlled_reports_are_removed(tmp_path, monkeypatch):
    import hashlib
    import json
    from pathlib import Path
    import zipfile
    from uuid import uuid4
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, experiment_id, _ = prepared(client)
        with repo._connection() as db:
            scope_id = db.execute('SELECT scope_id FROM configurations WHERE dataset_id=?', (dataset_id,)).fetchone()[0]
        sample = b'{"regression_residuals":[[1.25,-0.5]]}'
        html = b'<html>sample 1.25 -0.5</html>'
        curves = b'{}'
        members = {'report.html': html, 'metrics.json': sample, 'curves.json': curves}
        manifest = json.dumps({'origin': 'modelarena-report-v1', 'experiment_id': experiment_id,
                               'artifact_sha256': {name: hashlib.sha256(value).hexdigest()
                                                   for name, value in members.items()}}).encode()
        reports = tmp_path / 'reports'
        reports.mkdir(exist_ok=True)
        paths = [reports / f'modelarena-report-{experiment_id}.zip',
                 reports / f'.tmp-modelarena-report-{experiment_id}.zip',
                 tmp_path / 'cached' / 'custom-output.bin']
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('manifest.json', manifest)
                for name, value in members.items():
                    archive.writestr(name, value)
        extracted = tmp_path / 'cached' / 'extracted'
        extracted.mkdir()
        (extracted / 'manifest.json').write_bytes(manifest)
        for name, value in members.items():
            (extracted / name).write_bytes(value)
        unrelated = extracted / 'unrelated.txt'
        unrelated.write_text('keep', encoding='utf-8')
        attempt = str(uuid4())
        final = tmp_path / 'final' / scope_id / attempt / 'results.json'
        staging = tmp_path / 'final' / scope_id / ('staging-' + attempt) / 'results.json'
        for path in (final, staging):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(sample)
        metrics = extracted / 'metrics.json'
        original_open = Path.open
        blocked = []

        def deny_metrics(path, *args, **kwargs):
            if path == metrics and args and args[0] == 'rb':
                blocked.append(path)
                raise PermissionError('fixture report member read failure')
            return original_open(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, 'open', deny_metrics)
            pending = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert blocked == [metrics]
        assert pending.status_code == 202 and pending.json()['state'] == 'deletion_pending'
        assert (extracted / 'manifest.json').read_bytes() == manifest
        assert metrics.read_bytes() == sample
        assert unrelated.read_text(encoding='utf-8') == 'keep'
        with repo._connection() as db:
            assert db.execute('SELECT 1 FROM deletion_intents WHERE dataset_id=?', (dataset_id,)).fetchone()
            assert db.execute('SELECT 1 FROM datasets WHERE dataset_id=?', (dataset_id,)).fetchone()
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 200 and response.json()['state'] == 'deleted'
        assert all(not path.exists() for path in paths + [final, staging])
        assert all(not (extracted / name).exists() for name in ('manifest.json', *members))
        assert unrelated.read_text(encoding='utf-8') == 'keep'


def test_enqueue_and_deletion_are_arbitrated_in_one_database_transaction(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, experiment_id, _ = prepared(client)
    barrier = Barrier(2)

    def enqueue():
        barrier.wait()
        try:
            return repo.enqueue_cv(experiment_id, 'race').state
        except ConflictError:
            return 'conflict'
        except NotFoundError:
            return 'not_found'

    def delete():
        barrier.wait()
        try:
            return request_deletion(repo, dataset_id)['state']
        except ConflictError:
            return 'conflict'

    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.submit(enqueue), pool.submit(delete)
        assert (a.result(), b.result()) in {('queued', 'conflict'), ('conflict', 'deleted'), ('not_found', 'deleted')}


def test_consumed_scope_creates_minimal_keyed_tombstone_before_file_purge(tmp_path):
    from apps.api.services.retention import find_tombstone
    from ml.data.csv_io import validate_csv
    from ml.contracts import ResourceLimits
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, csv = prepared(client)
        with repo._connection() as db:
            scope = db.execute('SELECT scope_id,canonical_sha256,target,task FROM evaluation_scopes').fetchone()
            db.execute("INSERT INTO scope_lock_markers(scope_id,state) VALUES(?, 'consumed')", (scope['scope_id'],))
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 200 and response.json()['state'] == 'deleted'
        alternate = tmp_path / 'equivalent.csv'
        alternate.write_bytes(csv.replace(b'\n', b'\r\n'))
        identity = validate_csv(alternate, ResourceLimits()).canonical_sha256
        assert identity == scope['canonical_sha256']
        assert find_tombstone(repo, identity, scope['target'], scope['task']) == 'consumed'
        with repo._connection() as db:
            row = dict(db.execute('SELECT * FROM scope_tombstones').fetchone())
        assert set(row) == {'scope_hmac', 'version', 'state'}
        assert row['state'] == 'consumed' and scope['target'] not in row['scope_hmac']
        assert row['scope_hmac'] != identity


def test_tombstone_is_detected_after_completed_deletion_and_equivalent_reupload(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, csv = prepared(client)
        with repo._connection() as db:
            scope_id = db.execute('SELECT scope_id FROM evaluation_scopes').fetchone()[0]
            db.execute("INSERT INTO scope_lock_markers VALUES(?, 'consumed')", (scope_id,))
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 200
        uploaded = client.post('/api/v1/datasets', files={'file': ('equivalent.csv', csv.replace(b'\n', b'\r\n'))})
        assert uploaded.status_code == 201
        assert uploaded.json()['dataset_id'] != dataset_id
        config = client.post(f"/api/v1/datasets/{uploaded.json()['dataset_id']}/configurations", json={
            'task': 'regression', 'target': 'target', 'features': [{'name': 'x', 'dtype': 'numeric'}]})
        assert config.status_code == 201
        assert config.json()['holdout_lock'] == 'consumed'


def test_unreserved_deletion_creates_no_tombstone_or_key(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, _ = prepared(client)
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 200
    with repo._connection() as db:
        assert db.execute('SELECT count(*) FROM scope_tombstones').fetchone()[0] == 0
    assert not (tmp_path / 'scope-tombstone.key').exists()


def test_lost_tombstone_key_blocks_lookup_without_replacing_key(tmp_path):
    from apps.api.services.retention import find_tombstone
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, _ = prepared(client)
        with repo._connection() as db:
            scope = db.execute('SELECT scope_id,canonical_sha256,target,task FROM evaluation_scopes').fetchone()
            db.execute("INSERT INTO scope_lock_markers VALUES(?, 'reserved')", (scope['scope_id'],))
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 200
    key = tmp_path / 'scope-tombstone.key'
    key.unlink()
    with pytest.raises(RuntimeError, match='unavailable'):
        find_tombstone(repo, scope['canonical_sha256'], scope['target'], scope['task'])
    assert not key.exists()


def test_consumed_tombstone_never_downgrades_on_retry(tmp_path, monkeypatch):
    from apps.api.services import retention
    from apps.api.services.retention import find_tombstone
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, _, _ = prepared(client)
        with repo._connection() as db:
            scope = db.execute('SELECT scope_id,canonical_sha256,target,task FROM evaluation_scopes').fetchone()
            db.execute("INSERT INTO scope_lock_markers VALUES(?, 'consumed')", (scope['scope_id'],))
        monkeypatch.setattr(retention, '_cleanup', lambda *args: (_ for _ in ()).throw(OSError('fixture interruption')))
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 202
        with repo._connection() as db:
            db.execute("UPDATE scope_lock_markers SET state='reserved' WHERE scope_id=?", (scope['scope_id'],))
        assert client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True}).status_code == 202
        assert find_tombstone(repo, scope['canonical_sha256'], scope['target'], scope['task']) == 'consumed'


def test_known_private_partition_split_final_and_report_copies_are_removed(tmp_path):
    from mlflow.tracking import MlflowClient
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id, experiment_id, _ = prepared(client)
        job = repo.enqueue_cv(experiment_id, 'terminal-attempt')
        owner = WorkerIdentity('fixture-worker', repo.lease_generation())
        claimed = repo.claim_next(owner)
        assert claimed.job_id == job.job_id
        repo.finish_job(owner, job.job_id, claimed.attempt_id, state='failed', stage='failed')
        MlflowClient(tracking_uri='sqlite:///' + (tmp_path / 'mlflow.sqlite3').as_posix())
        attempt_id = claimed.attempt_id
        with repo._connection() as db:
            scope_id, split_id = db.execute('SELECT scope_id,split_id FROM configurations WHERE dataset_id=?', (dataset_id,)).fetchone()
        paths = [tmp_path / 'datasets' / scope_id / 'train.csv',
                 tmp_path / 'datasets' / scope_id / 'holdout.csv',
                 tmp_path / 'splits' / f'{split_id}.json',
                 tmp_path / 'final' / scope_id / 'model.bin',
                 tmp_path / 'final' / scope_id / attempt_id / 'results.json',
                 tmp_path / 'final' / scope_id / f'staging-{attempt_id}' / 'results.json',
                 tmp_path / 'reports' / f'{experiment_id}.zip',
                 tmp_path / 'results' / attempt_id / 'result.json',
                 tmp_path / 'results' / f'staging-{attempt_id}' / 'result.json',
                 tmp_path / 'jobs' / attempt_id / 'staging' / 'temporary.csv']
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'{"regression_residuals":[[1.0,0.5]]}' if path.name == 'results.json'
                             else b'private fixture')
        response = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert response.status_code == 200 and not response.json()['file_cleanup_failed']
        assert response.json()['state'] == 'deleted'
        assert all(not path.exists() for path in paths)
