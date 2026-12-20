"""Security and read-only CV/job transport for the partial Day 13 API."""

from fastapi.testclient import TestClient

from apps.api.main import create_app
from ml.contracts import TaskType
from ml.contracts import ResourceLimits
from apps.api.database.repository import JobRepository
from apps.api.workers.supervisor import WorkerSupervisor
from uuid import UUID
from tests.integration.test_classical_suite import prepared_fixture


TOKEN = "a" * 43


def test_workflow_routes_publish_explicit_response_models(tmp_path):
    app = create_app(JobRepository(tmp_path / 'metadata.sqlite3'), session_token=TOKEN)
    routes = {(route.path, method): route for route in app.routes if hasattr(route, 'methods')
              for method in route.methods}
    expected = [('/api/v1/datasets', 'POST'),
                ('/api/v1/datasets/{dataset_id}/configurations', 'POST'),
                ('/api/v1/configurations/{configuration_id}/profile', 'GET'),
                ('/api/v1/experiments', 'POST'),
                ('/api/v1/experiments/{experiment_id}/jobs', 'POST'),
                ('/api/v1/jobs/{job_id}', 'GET'),
                ('/api/v1/experiments/{experiment_id}/leaderboard', 'GET'),
                ('/api/v1/candidates/{candidate_id}', 'GET')]
    assert all(routes[item].response_model is not None for item in expected)


def test_job_and_empty_leaderboard_with_local_token(tmp_path):
    repo, prepared, _, job = prepared_fixture(tmp_path, TaskType.REGRESSION)
    app = create_app(repo, session_token=TOKEN, allowed_origins=("http://localhost:5173",))
    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        response = client.get(f"/api/v1/jobs/{job.job_id}")
        assert response.status_code == 200
        assert response.json()["state"] == "queued"
        assert "owner_token" not in response.json()
        leaderboard = client.get(f"/api/v1/experiments/{prepared.experiment_id}/leaderboard").json()
        assert leaderboard["partition"] == "cross_validation_training"
        assert leaderboard["ranked"] == []
        assert client.post(f"/api/v1/jobs/{job.job_id}/cancel").json()["state"] == "cancelled"
        assert client.get("/api/v1/jobs/unknown").status_code == 404


def test_token_host_and_origin_are_checked(tmp_path):
    repo, _, _, job = prepared_fixture(tmp_path, TaskType.REGRESSION)
    app = create_app(repo, session_token=TOKEN, allowed_origins=("http://localhost:5173",))
    with TestClient(app, base_url="http://localhost:8000") as client:
        url = f"/api/v1/jobs/{job.job_id}"
        assert client.get(url).status_code == 403
        assert client.get(url, headers={"X-ModelArena-Token": "wrong"}).status_code == 403
        assert client.get(url, headers={"X-ModelArena-Token": TOKEN, "Origin": "http://evil.test"}).status_code == 403
        assert client.get(url, headers={"X-ModelArena-Token": TOKEN, "Host": "evil.test"}).status_code == 400
        assert client.get(url, headers={"X-ModelArena-Token": TOKEN, "Origin": "http://localhost:5173"}).status_code == 200
        rejected = client.get(url, headers={"X-ModelArena-Token": "wrong", "Origin": "http://localhost:5173"})
        assert rejected.status_code == 403
        assert rejected.headers['Access-Control-Allow-Origin'] == 'http://localhost:5173'
        assert 'X-Request-ID' in rejected.headers['Access-Control-Expose-Headers']


def test_cancel_rejects_bodies_and_unknown_ids_safely(tmp_path):
    repo, _, _, job = prepared_fixture(tmp_path, TaskType.REGRESSION)
    app = create_app(repo, session_token=TOKEN)
    with TestClient(app, base_url="http://127.0.0.1:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        assert client.post(f"/api/v1/jobs/{job.job_id}/cancel", content=b"x" * 1025).status_code == 413
        assert client.post(f"/api/v1/jobs/{job.job_id}/cancel", content=b"x").status_code == 422
        assert client.post("/api/v1/jobs/unknown/cancel").status_code == 404
        assert repo.get_job(job.job_id).state == "queued"


def test_preflight_is_limited_to_configured_origin_and_headers(tmp_path):
    repo, _, _, _ = prepared_fixture(tmp_path, TaskType.REGRESSION)
    app = create_app(repo, session_token=TOKEN, allowed_origins=("http://localhost:5173",))
    with TestClient(app, base_url="http://localhost:8000") as client:
        headers = {"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET",
                   "Access-Control-Request-Headers": "X-ModelArena-Token"}
        response = client.options("/api/v1/jobs/id", headers=headers)
        assert response.status_code == 200
        assert response.headers["Access-Control-Allow-Origin"] == "http://localhost:5173"
        headers["Access-Control-Request-Headers"] = "Authorization"
        assert client.options("/api/v1/jobs/id", headers=headers).status_code == 403
        headers["Origin"] = "http://evil.test"
        assert client.options("/api/v1/jobs/id", headers=headers).status_code == 403


def test_upload_is_private_deduplicated_and_never_uses_client_filename(tmp_path):
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    app = create_app(repo, session_token=TOKEN)
    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        files = {"file": ('../../<script>alert(1)</script>.csv', b'x,target\n1,0\n2,1\n', 'text/csv')}
        first = client.post('/api/v1/datasets', files=files)
        assert first.status_code == 201, first.text
        body = first.json()
        assert body['columns'] == ['x', 'target'] and body['row_count'] == 2
        assert '<script>' not in first.text and '..' not in first.text
        assert (tmp_path / 'uploads' / body['dataset_id'] / 'source.csv').read_bytes() == b'x,target\n1,0\n2,1\n'
        second = client.post('/api/v1/datasets', files=files)
        assert second.status_code == 201 and second.json()['dataset_id'] == body['dataset_id']
        assert len(list((tmp_path / 'uploads').iterdir())) == 1


def test_upload_invalid_and_oversized_rejected_without_dataset(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    app = create_app(repo, session_token=TOKEN, limits=ResourceLimits(upload_bytes=64))
    with TestClient(app, base_url='http://localhost:8000', headers={'X-ModelArena-Token': TOKEN}) as client:
        assert client.post('/api/v1/datasets', files={'file': ('a.csv', b'a,a\n1,2\n')}).status_code == 422
        assert client.post('/api/v1/datasets', files={'file': ('a.csv', b'a\n' + b'x' * 65)}).status_code == 413
        assert client.post('/api/v1/datasets', files=[('file', ('a.csv', b'a\n1')), ('file', ('b.csv', b'b\n2'))]).status_code == 422
    with repo._connection() as db:
        assert db.execute('SELECT count(*) FROM datasets').fetchone()[0] == 0
    assert not list((tmp_path / 'uploads').iterdir())


def test_streamed_multipart_limit_and_truncation_leave_no_staging_files(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    app = create_app(repo, session_token=TOKEN, limits=ResourceLimits(upload_bytes=64))
    prefix = b'--boundary\r\nContent-Disposition: form-data; name="file"; filename="x.csv"\r\n\r\n'
    with TestClient(app, base_url='http://localhost:8000', headers={'X-ModelArena-Token': TOKEN}) as client:
        response = client.post('/api/v1/datasets', headers={'Content-Type': 'multipart/form-data; boundary=boundary'},
                               content=iter([prefix, b'x\n', b'a' * 65, b'\r\n--boundary--\r\n']))
        assert response.status_code == 413
        response = client.post('/api/v1/datasets', headers={'Content-Type': 'multipart/form-data; boundary=boundary'},
                               content=iter([prefix, b'x\n1\n']))
        assert response.status_code == 422
    assert not list((tmp_path / 'uploads').iterdir())


def test_upload_configure_queue_and_cancel_without_training_in_api(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    app = create_app(repo, session_token=TOKEN)
    csv = ('x,target\n' + '\n'.join(f'{i},{i * 2}' for i in range(100))).encode()
    with TestClient(app, base_url='http://localhost:8000', headers={'X-ModelArena-Token': TOKEN}) as client:
        upload = client.post('/api/v1/datasets', files={'file': ('data.csv', csv)}).json()
        dataset_id = upload['dataset_id']
        config = {'task': 'regression', 'target': 'target', 'features': [{'name': 'x', 'dtype': 'numeric'}]}
        configured = client.post(f'/api/v1/datasets/{dataset_id}/configurations', json=config)
        assert configured.status_code == 201, configured.text
        configuration_id = configured.json()['configuration_id']
        profile = client.get(f'/api/v1/configurations/{configuration_id}/profile')
        assert profile.status_code == 200 and profile.json()['partition'] == 'training'
        assert profile.json()['row_count'] == 80
        experiment = client.post('/api/v1/experiments', json={'configuration_id': configuration_id, 'primary_metric': 'rmse'})
        assert experiment.status_code == 201, experiment.text
        experiment_id = experiment.json()['experiment_id']
        queued = client.post(f'/api/v1/experiments/{experiment_id}/jobs', json={'idempotency_key': 'once'})
        assert queued.status_code == 202, queued.text
        job_id = queued.json()['job_id']
        assert queued.json()['state'] == 'queued'
        assert client.post(f'/api/v1/experiments/{experiment_id}/jobs', json={'idempotency_key': 'once'}).json()['job_id'] == job_id
        other = client.post('/api/v1/experiments', json={'configuration_id': configuration_id, 'primary_metric': 'mae'})
        assert other.status_code == 201
        assert client.post(f"/api/v1/experiments/{other.json()['experiment_id']}/jobs", json={'idempotency_key': 'once'}).status_code == 409
        assert client.post(f'/api/v1/experiments/{experiment_id}/jobs', content=b' ' * 65537).status_code == 413
        assert client.get(f'/api/v1/jobs/{job_id}').json()['state'] == 'queued'
        assert client.post(f'/api/v1/jobs/{job_id}/cancel').json()['state'] == 'cancelled'
        retried = client.post(f'/api/v1/jobs/{job_id}/retry', json={'idempotency_key': 'retry-once'})
        assert retried.status_code == 202
        assert retried.json()['job_id'] != job_id and retried.json()['state'] == 'queued'
        assert client.post(f'/api/v1/jobs/{job_id}/retry', json={'idempotency_key': 'retry-once'}).json()['job_id'] == retried.json()['job_id']


def test_configuration_rejects_bad_targets_and_unknown_datasets(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    app = create_app(repo, session_token=TOKEN)
    with TestClient(app, base_url='http://localhost:8000', headers={'X-ModelArena-Token': TOKEN}) as client:
        bad = {'task': 'regression', 'target': 'unknown', 'features': [{'name': 'x', 'dtype': 'numeric'}]}
        assert client.post('/api/v1/datasets/00000000-0000-0000-0000-000000000000/configurations', json=bad).status_code == 404
        csv = ('x,target\n' + '\n'.join(f'{i},{i * 2}' for i in range(100))).encode()
        dataset_id = client.post('/api/v1/datasets', files={'file': ('a.csv', csv)}).json()['dataset_id']
        assert client.post(f'/api/v1/datasets/{dataset_id}/configurations', json=bad).status_code == 422


def test_queued_upload_can_be_loaded_by_separate_worker_after_reopening_store(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    app = create_app(repo, session_token=TOKEN)
    csv = ('x,target\n' + '\n'.join(f'{i},{i * 2}' for i in range(100))).encode()
    with TestClient(app, base_url='http://localhost:8000', headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id = client.post('/api/v1/datasets', files={'file': ('data.csv', csv)}).json()['dataset_id']
        config_id = client.post(f'/api/v1/datasets/{dataset_id}/configurations', json={
            'task': 'regression', 'target': 'target', 'features': [{'name': 'x', 'dtype': 'numeric'}]}).json()['configuration_id']
        experiment_id = client.post('/api/v1/experiments', json={'configuration_id': config_id}).json()['experiment_id']
        job_id = client.post(f'/api/v1/experiments/{experiment_id}/jobs', json={'idempotency_key': 'worker'}).json()['job_id']
        worker = WorkerSupervisor(JobRepository(repo.path), workload='classical', load_from_storage=True,
                                  heartbeat_seconds=0.2, sample_seconds=0.1, poll_seconds=0.05)
        assert worker.run_once().state == 'completed'
        job_response = client.get(f'/api/v1/jobs/{job_id}').json()
        assert job_response['state'] == 'completed'
        assert job_response['progress']['finished_units'] == 25
        assert job_response['progress']['total_units'] == 25
        assert job_response['progress']['family'] == 'mlp'
        assert job_response['progress']['fold_index'] == 4
        ranking = client.get(f'/api/v1/experiments/{experiment_id}/leaderboard').json()
        assert ranking['job_id'] == job_id and len(ranking['ranked']) == 5
        candidate = client.get(f"/api/v1/candidates/{ranking['ranked'][0]['candidate_id']}")
        assert candidate.status_code == 200
        assert len(candidate.json()['candidate_digest']) == 64
        assert all('candidate_digest' not in entry for entry in ranking['ranked'] + ranking['unranked'])
        assert candidate.json()['diagnostics']['partition'] == 'out_of_fold_training'
        assert 'bundle_path' not in candidate.text
        with repo._connection() as db:
            attempt_id = db.execute('SELECT attempt_id FROM jobs WHERE job_id=?', (job_id,)).fetchone()[0]
        assert (tmp_path / 'results' / attempt_id).exists()
        deletion = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
        assert deletion.status_code == 202 and deletion.json()['state'] == 'deletion_pending'
        assert (tmp_path / 'results' / attempt_id).exists()
        assert (tmp_path / 'mlflow.sqlite3').exists()  # still not confirmed deleted
        assert client.get(f'/api/v1/configurations/{config_id}/profile').status_code == 409
        assert client.get(f'/api/v1/experiments/{experiment_id}/leaderboard').status_code == 409
        assert client.get(f"/api/v1/candidates/{ranking['ranked'][0]['candidate_id']}").status_code == 409


def test_worker_rejects_source_replaced_after_queue(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    app = create_app(repo, session_token=TOKEN)
    csv = ('x,target\n' + '\n'.join(f'{i},{i * 2}' for i in range(100))).encode()
    with TestClient(app, base_url='http://localhost:8000', headers={'X-ModelArena-Token': TOKEN}) as client:
        dataset_id = client.post('/api/v1/datasets', files={'file': ('data.csv', csv)}).json()['dataset_id']
        config_id = client.post(f'/api/v1/datasets/{dataset_id}/configurations', json={
            'task': 'regression', 'target': 'target', 'features': [{'name': 'x', 'dtype': 'numeric'}]}).json()['configuration_id']
        experiment_id = client.post('/api/v1/experiments', json={'configuration_id': config_id}).json()['experiment_id']
        job_id = client.post(f'/api/v1/experiments/{experiment_id}/jobs', json={'idempotency_key': 'tampered'}).json()['job_id']
        (tmp_path / 'uploads' / dataset_id / 'source.csv').write_bytes(csv.replace(b'1,2', b'1,3', 1))
        worker = WorkerSupervisor(JobRepository(repo.path), workload='classical', load_from_storage=True)
        assert worker.run_once().state == 'failed'
        assert worker.last_child_pid is None
        assert client.get(f'/api/v1/jobs/{job_id}').json()['state'] == 'failed'
        assert client.get(f'/api/v1/experiments/{experiment_id}/leaderboard').json()['ranked'] == []


def test_all_error_responses_have_safe_request_ids_and_envelopes(tmp_path, monkeypatch):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    app = create_app(repo, session_token=TOKEN)
    with TestClient(app, base_url='http://localhost:8000') as client:
        requests = [
            client.get('/health'),
            client.get('/health', headers={'Host': 'evil.test', 'X-ModelArena-Token': TOKEN}),
            client.get('/api/v1/missing', headers={'X-ModelArena-Token': TOKEN}),
            client.post('/api/v1/experiments', headers={'X-ModelArena-Token': TOKEN}, json={'configuration_id': 42, 'secret-value': 'hidden'}),
        ]
        for response in requests:
            assert response.status_code >= 400
            payload = response.json()['error']
            assert set(payload) == {'code', 'message', 'details', 'request_id'}
            assert str(UUID(payload['request_id'])) == payload['request_id']
            assert response.headers['X-Request-ID'] == payload['request_id']
            assert 'hidden' not in response.text and 'secret-value' not in response.text
        assert len({response.headers['X-Request-ID'] for response in requests}) == len(requests)
        assert requests[-1].json()['error']['details'] == [{'field': 'configuration_id', 'code': 'invalid'}]

        def fail(_):
            raise RuntimeError('secret-path-and-private-value')
        monkeypatch.setattr(repo, 'get_job', fail)
        response = client.get('/api/v1/jobs/00000000-0000-0000-0000-000000000001', headers={'X-ModelArena-Token': TOKEN})
        assert response.status_code == 500
        assert response.json()['error']['code'] == 'internal_error'
        assert 'secret-path-and-private-value' not in response.text


def test_invalid_host_header_and_encoded_traversal_are_rejected(tmp_path):
    repo = JobRepository(tmp_path / 'metadata.sqlite3')
    with TestClient(create_app(repo, session_token=TOKEN), base_url='http://localhost:8000',
                    headers={'X-ModelArena-Token': TOKEN}) as client:
        for host in ('localhost.evil.test', '127.0.0.1.evil.test', 'evil.test:80',
                     'localhost:notaport', 'localhost:70000', 'localhost:', 'localhost:1:2'):
            assert client.get('/health', headers={'Host': host}).status_code == 400
        for path in ('/api/v1/jobs/%2e%2e%2fmetadata.sqlite3', '/api/v1/datasets/%2e%2e%2fmetadata.sqlite3/deletion-disclosure'):
            response = client.get(path)
            assert response.status_code == 404
            assert 'metadata.sqlite3' not in response.text
        duplicate_host = client.get('/health', headers=[('Host', 'localhost'), ('Host', 'evil.test')])
        assert duplicate_host.status_code == 400


def test_cancelled_report_generation_waits_before_releasing_reference(tmp_path, monkeypatch):
    import asyncio
    from threading import Event
    import pytest
    from apps.api import main

    repo, prepared, _, _ = prepared_fixture(tmp_path, TaskType.REGRESSION)
    started, release = Event(), Event()

    def generate(*args):
        started.set()
        assert release.wait(30)
        return tmp_path / 'unused.zip'

    monkeypatch.setattr(main, '_build_report', generate)
    app = create_app(repo, session_token=TOKEN)
    endpoint = next(route.endpoint for route in app.routes if getattr(route, 'path', None) ==
                    '/api/v1/experiments/{experiment_id}/report')

    async def exercise():
        response = await endpoint(prepared.experiment_id)
        task = asyncio.create_task(response({'type': 'http', 'method': 'GET', 'headers': [], 'extensions': {}},
                                            lambda: None, lambda message: None))
        try:
            assert await asyncio.to_thread(started.wait, 30)
            task.cancel()
            await asyncio.sleep(0)
            with repo._connection() as db:
                assert db.execute('SELECT count(*) FROM report_references').fetchone()[0] == 1
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        with repo._connection() as db:
            assert db.execute('SELECT count(*) FROM report_references').fetchone()[0] == 0

    asyncio.run(exercise())


def test_cancelled_report_delivery_closes_file_before_releasing_reference(tmp_path, monkeypatch):
    import asyncio
    from contextlib import asynccontextmanager
    from threading import Event
    import pytest
    from apps.api import main
    from starlette.responses import FileResponse

    repo, prepared, _, _ = prepared_fixture(tmp_path, TaskType.REGRESSION)
    report = tmp_path / 'fixture.zip'
    report.write_bytes(b'fixture content')
    monkeypatch.setattr(main, '_build_report', lambda *args: report)
    closed = Event()
    original = FileResponse._open_file

    @asynccontextmanager
    async def observable_open(response):
        try:
            async with original(response) as stream:
                yield stream
        finally:
            closed.set()

    monkeypatch.setattr(FileResponse, '_open_file', observable_open)
    app = create_app(repo, session_token=TOKEN)
    endpoint = next(route.endpoint for route in app.routes if getattr(route, 'path', None) ==
                    '/api/v1/experiments/{experiment_id}/report')

    async def exercise():
        entered = asyncio.Event()
        blocked = asyncio.Event()

        async def send(message):
            if message['type'] == 'http.response.body':
                entered.set()
                await blocked.wait()

        response = await endpoint(prepared.experiment_id)
        scope = {'type': 'http', 'method': 'GET', 'headers': [], 'extensions': {}, 'asgi': {'spec_version': '2.4'}}
        task = asyncio.create_task(response(scope, lambda: None, send))
        await asyncio.wait_for(entered.wait(), timeout=30)
        with repo._connection() as db:
            assert db.execute('SELECT count(*) FROM report_references').fetchone()[0] == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert closed.is_set()
        with repo._connection() as db:
            assert db.execute('SELECT count(*) FROM report_references').fetchone()[0] == 0

    asyncio.run(exercise())


def test_report_reference_covers_actual_open_file_and_range_errors(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import asynccontextmanager
    from threading import Event
    import anyio
    from starlette.responses import FileResponse
    from tests.unit.test_reports import _create_cv_attempt

    repo, prepared, run, _ = prepared_fixture(tmp_path, TaskType.BINARY_CLASSIFICATION)
    _create_cv_attempt(repo, prepared, run, candidate_family='dummy')
    with repo._connection() as db:
        dataset_id = db.execute('SELECT dataset_id FROM configurations WHERE configuration_id='
                                '(SELECT configuration_id FROM experiments WHERE experiment_id=?)',
                                (prepared.experiment_id,)).fetchone()[0]
    opened, release = Event(), Event()
    original = FileResponse._open_file

    @asynccontextmanager
    async def blocked_open(response):
        async with original(response) as stream:
            opened.set()
            await anyio.to_thread.run_sync(release.wait)
            yield stream

    monkeypatch.setattr(FileResponse, '_open_file', blocked_open)
    app = create_app(repo, session_token=TOKEN)
    with TestClient(app, base_url='http://localhost:8000', headers={'X-ModelArena-Token': TOKEN}) as client:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(client.get, f'/api/v1/experiments/{prepared.experiment_id}/report')
            try:
                assert opened.wait(30)
                with repo._transaction() as db:
                    assert db.execute('SELECT count(*) FROM report_references WHERE dataset_id=?', (dataset_id,)).fetchone()[0] == 1
                    db.execute("INSERT INTO audit_events(occurred_at,actor,entity_id,event) VALUES('now','test','unrelated','test')")
                deletion = client.request('DELETE', f'/api/v1/datasets/{dataset_id}', json={'acknowledge': True})
                assert deletion.status_code == 409
            finally:
                release.set()
            assert future.result(timeout=30).status_code == 200
        with repo._connection() as db:
            assert db.execute('SELECT count(*) FROM report_references').fetchone()[0] == 0
        invalid = client.get(f'/api/v1/experiments/{prepared.experiment_id}/report', headers={'Range': 'bytes=999999999-'})
        assert invalid.status_code == 416
        with repo._connection() as db:
            assert db.execute('SELECT count(*) FROM report_references').fetchone()[0] == 0


def test_get_experiment_report_endpoint(tmp_path):
    from apps.api.services.reports import verify_report_zip
    from tests.unit.test_reports import _create_cv_attempt
    repo, prepared, run, _ = prepared_fixture(tmp_path, TaskType.BINARY_CLASSIFICATION)
    _create_cv_attempt(repo, prepared, run, candidate_family="dummy")
    app = create_app(repo, session_token=TOKEN)
    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        res_404 = client.get("/api/v1/experiments/00000000-0000-0000-0000-000000000000/report")
        assert res_404.status_code == 404

        res = client.get(f"/api/v1/experiments/{prepared.experiment_id}/report")
        assert res.status_code == 200
        assert res.headers["content-type"] == "application/zip"
        downloaded = tmp_path / "downloaded.zip"
        downloaded.write_bytes(res.content)
        verified = verify_report_zip(downloaded)
        assert verified["manifest"]["status"] == "cv_only"
        assert "CV only — holdout not evaluated" in verified["html"]


def test_create_experiment_fast_path_matches_prepare_experiment(tmp_path, monkeypatch):
    import pytest
    from apps.api.database.repository import ConflictError
    from apps.api.services import datasets, workflow
    from ml.contracts import DatasetConfig, FeatureColumn, FeatureSchema, FeatureType, ResourceLimits

    limits = ResourceLimits()
    csv_body = "x,y\n" + "\n".join(f"{i * 0.5},{i * 1.5 + 1.0}" for i in range(40)) + "\n"
    config = DatasetConfig(
        TaskType.REGRESSION,
        "y",
        FeatureSchema((FeatureColumn("x", FeatureType.NUMERIC),)),
        None,
        False,
    )

    def _run(subdir: str, force_fallback: bool):
        repo = JobRepository(tmp_path / subdir / "metadata.sqlite3")
        staged = datasets.upload_root(repo) / "staged.csv"
        staged.write_bytes(csv_body.encode("utf-8"))
        up = datasets.publish_upload(repo, staged, limits)
        cfg = workflow.configure(repo, up["dataset_id"], config, split_seed=42, limits=limits)
        if force_fallback:
            orig = workflow._DEFAULT_PREPARE_EXPERIMENT
            monkeypatch.setattr(workflow, "prepare_experiment", lambda *a, **kw: orig(*a, **kw))
        exp_id = workflow.create_experiment(repo, cfg["configuration_id"], "mae", model_seed=99, limits=limits)
        default_exp_id = workflow.create_experiment(repo, cfg["configuration_id"], None, model_seed=42, limits=limits)
        with repo._connection() as db:
            row = dict(db.execute(
                "SELECT run_json, payload_sha256, primary_metric, direction, queue_limit "
                "FROM experiments WHERE experiment_id=?",
                (exp_id,),
            ).fetchone())
            events = [r[0] for r in db.execute(
                "SELECT event FROM audit_events WHERE entity_id=? ORDER BY rowid",
                (exp_id,),
            ).fetchall()]
            exp_count = db.execute("SELECT count(*) FROM experiments").fetchone()[0]
        return repo, up["dataset_id"], cfg["configuration_id"], row, events, exp_count, default_exp_id

    repo_fast, dataset_id, cfg_id, fast_row, fast_events, fast_count, _ = _run("fast", force_fallback=False)
    _, _, _, fallback_row, fallback_events, fallback_count, _ = _run("fallback", force_fallback=True)
    assert fast_row == fallback_row
    assert fast_events == fallback_events == ["experiment_registered"]
    # Calling create_experiment with default RunConfig reuses configure()'s row (no duplicate).
    assert fast_count == fallback_count == 2

    # Fast-path must still reject a tampered source.csv on disk.
    monkeypatch.undo()
    source = datasets.upload_root(repo_fast) / dataset_id / "source.csv"
    source.write_bytes(b"x,y\n999,999\n")
    with pytest.raises(ConflictError, match="identity"):
        workflow.create_experiment(repo_fast, cfg_id, "rmse", model_seed=101, limits=limits)


def test_experiment_explanation_endpoint_rule_based_fallback_and_holdout_isolation(tmp_path, monkeypatch):
    import urllib.error
    import urllib.request
    import ml.evaluation.explainer as explainer_mod
    from tests.unit.test_reports import _create_cv_attempt, _create_final_bundle

    repo, prepared, run, job = prepared_fixture(tmp_path, TaskType.BINARY_CLASSIFICATION)
    app = create_app(repo, session_token=TOKEN)

    # Explicit response model check + untouched existing leaderboard route
    routes = {(route.path, method): route for route in app.routes if hasattr(route, "methods")
              for method in route.methods}
    assert routes[("/api/v1/experiments/{experiment_id}/explanation", "GET")].response_model is not None

    # Default mode must NEVER trigger any network call
    def forbid_network(*args, **kwargs):
        raise AssertionError("Default explanation must make zero network calls")

    monkeypatch.setattr(urllib.request, "urlopen", forbid_network)
    monkeypatch.setattr(explainer_mod, "_open_loopback", forbid_network)

    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        # Unknown experiment -> 404
        assert client.get("/api/v1/experiments/00000000-0000-0000-0000-000000000000/explanation").status_code == 404

        # Before CV completes -> 200 with awaiting headline, zero holdout disclosure
        pre_cv = client.get(f"/api/v1/experiments/{prepared.experiment_id}/explanation")
        assert pre_cv.status_code == 200, pre_cv.text
        pre_body = pre_cv.json()
        assert pre_body["engine"] == "rule_based"
        assert pre_body["job_id"] is None
        assert pre_body["holdout_disclosed"] is False
        assert pre_body["partition_scope"] == "cross_validation_training"

        # Publish completed CV attempt (pre-finalization)
        _create_cv_attempt(repo, prepared, run, candidate_family="dummy")

        # Existing leaderboard schema remains 100% backward-compatible
        lb = client.get(f"/api/v1/experiments/{prepared.experiment_id}/leaderboard").json()
        assert set(lb.keys()) == {"experiment_id", "job_id", "primary_metric", "direction", "ranked", "unranked", "partition"}

        # Never reads holdout result prior to finalization
        monkeypatch.setattr(
            repo,
            "read_published_final_result",
            lambda _scope_id: (_ for _ in ()).throw(AssertionError("Must not read holdout before finalization")),
        )
        post_cv_1 = client.get(f"/api/v1/experiments/{prepared.experiment_id}/explanation").json()
        post_cv_2 = client.get(f"/api/v1/experiments/{prepared.experiment_id}/explanation").json()
        assert post_cv_1 == post_cv_2
        assert post_cv_1["job_id"] == job.job_id
        assert post_cv_1["engine"] == "rule_based"
        assert post_cv_1["fallback_used"] is False
        assert post_cv_1["holdout_disclosed"] is False
        assert post_cv_1["partition_scope"] == "cross_validation_training"
        assert [s["key"] for s in post_cv_1["sections"]] == [
            "ranking",
            "baseline_delta",
            "fold_variance",
            "leakage_and_imbalance",
            "holdout",
        ]

        # Opt-in local LLM with cloud model tag rejects before calling transport
        monkeypatch.setenv("MODELARENA_LOCAL_LLM_MODEL", "gpt-oss:120b-cloud")
        cloud_opt_in = client.get(f"/api/v1/experiments/{prepared.experiment_id}/explanation?use_local_llm=true")
        assert cloud_opt_in.status_code == 200
        assert cloud_opt_in.json()["fallback_used"] is True
        assert cloud_opt_in.json()["fallback_reason"] == "invalid_local_llm_config"
        monkeypatch.delenv("MODELARENA_LOCAL_LLM_MODEL", raising=False)

        # Opt-in local LLM checks daemon GET /api/status BEFORE sending POST /api/generate:
        # when daemon reports cloud.disabled=false, NO POST is ever sent.
        import io as _io
        import json as _json
        daemon_calls: list[tuple[str, str]] = []

        class _StatusResp(_io.BytesIO):
            def __init__(self, data: bytes, url: str):
                super().__init__(data)
                self._url = url

            def geturl(self):
                return self._url

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def _cloud_enabled_daemon(req, timeout=None):
            daemon_calls.append((req.get_method(), req.full_url))
            if req.get_method() == "POST":
                raise AssertionError("POST /api/generate must not be called when daemon cloud is enabled")
            return _StatusResp(_json.dumps({"cloud": {"disabled": False}}).encode("utf-8"), req.full_url)

        monkeypatch.setattr(explainer_mod, "_open_loopback", _cloud_enabled_daemon)
        no_cloud_opt_in = client.get(f"/api/v1/experiments/{prepared.experiment_id}/explanation?use_local_llm=true")
        assert no_cloud_opt_in.status_code == 200
        nc_body = no_cloud_opt_in.json()
        assert daemon_calls == [("GET", "http://127.0.0.1:11434/api/status")]
        assert nc_body["engine"] == "rule_based"
        assert nc_body["fallback_used"] is True
        assert nc_body["fallback_reason"] == "local_llm_cloud_not_disabled"
        assert nc_body["sections"] == post_cv_1["sections"]

        # Opt-in local LLM with offline Ollama falls back cleanly to rule-based
        monkeypatch.setattr(
            explainer_mod,
            "_open_loopback",
            lambda _req, timeout=None: (_ for _ in ()).throw(urllib.error.URLError("Connection refused")),
        )
        opt_in = client.get(f"/api/v1/experiments/{prepared.experiment_id}/explanation?use_local_llm=true")
        assert opt_in.status_code == 200
        opt_body = opt_in.json()
        assert opt_body["engine"] == "rule_based"
        assert opt_body["fallback_used"] is True
        assert opt_body["fallback_reason"] == "local_llm_unavailable"
        assert opt_body["sections"] == post_cv_1["sections"]

        # After one-time finalization -> holdout disclosed with actual holdout score (0.9100),
        # and service projects only minimal aggregate metrics before calling explainer.
        monkeypatch.undo()
        monkeypatch.setattr(urllib.request, "urlopen", forbid_network)
        monkeypatch.setattr(explainer_mod, "_open_loopback", forbid_network)
        _create_final_bundle(repo, prepared, candidate_family="dummy")

        import apps.api.services.explanation as explanation_svc
        seen_final_payloads: list[dict | None] = []
        orig_explain = explanation_svc.explain_experiment

        def spy_explain(*args, **kwargs):
            seen_final_payloads.append(kwargs.get("final_result"))
            return orig_explain(*args, **kwargs)

        monkeypatch.setattr(explanation_svc, "explain_experiment", spy_explain)
        post_fin = client.get(f"/api/v1/experiments/{prepared.experiment_id}/explanation")
        assert post_fin.status_code == 200
        fin_body = post_fin.json()
        assert fin_body["holdout_disclosed"] is True
        assert fin_body["partition_scope"] == "cross_validation_and_holdout"
        holdout_sec = next(s for s in fin_body["sections"] if s["key"] == "holdout")
        assert "0.9100" in holdout_sec["summary"]
        assert "0.9100" in fin_body["headline"]
        assert len(seen_final_payloads) == 1 and seen_final_payloads[0] is not None
        assert set(seen_final_payloads[0].keys()) == {"candidate_id", "primary_metric", "epoch_budget", "metrics"}
        assert "confusion_matrix" not in seen_final_payloads[0]["metrics"]
        assert "regression_residuals" not in seen_final_payloads[0]
        assert "primary_score" not in seen_final_payloads[0]


def test_experiment_explanation_respects_pending_deletion_conflict(tmp_path, monkeypatch):
    from apps.api.services import retention
    from tests.unit.test_reports import _create_cv_attempt

    repo, prepared, run, _ = prepared_fixture(tmp_path, TaskType.REGRESSION)
    _create_cv_attempt(repo, prepared, run, candidate_family="dummy")
    app = create_app(repo, session_token=TOKEN)
    with repo._connection() as db:
        dataset_id = db.execute(
            "SELECT dataset_id FROM configurations WHERE configuration_id="
            "(SELECT configuration_id FROM experiments WHERE experiment_id=?)",
            (prepared.experiment_id,),
        ).fetchone()[0]
    monkeypatch.setattr(retention, "_remove_file", lambda _: (_ for _ in ()).throw(PermissionError()))
    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        del_res = client.request("DELETE", f"/api/v1/datasets/{dataset_id}", json={"acknowledge": True})
        assert del_res.status_code == 202 and del_res.json()["state"] == "deletion_pending"
        assert client.get(f"/api/v1/experiments/{prepared.experiment_id}/explanation").status_code == 409
