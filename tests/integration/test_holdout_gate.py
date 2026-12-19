"""HTTP-level integration tests for the immutable holdout reservation and finalization gate."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from apps.api.database.repository import JobRepository, _now
from apps.api.main import create_app
from apps.api.services.finalization import (
    compute_candidate_digest,
    fixture_evaluate_holdout,
    start_evaluation,
)
from ml.contracts import TaskType
from ml.tracking.manifest import canonical_bytes, digest_bytes
from tests.integration.test_finalization import claim_finalization


TOKEN = "a" * 43


def _seed_published_cv_for_experiment(repo: JobRepository, experiment_id: str, job_id: str,
                                      split_sha256: str, task: TaskType, model_seed: int = 42) -> None:
    """Publish a valid checksummed CV bundle + completed candidates without spawning a worker."""
    attempt_id = str(uuid4())
    folder = repo.path.parent / "results" / attempt_id
    folder.mkdir(parents=True, exist_ok=True)
    primary = "f1" if task == TaskType.BINARY_CLASSIFICATION else "rmse"
    direction = "maximize" if task == TaskType.BINARY_CLASSIFICATION else "minimize"
    candidates_payload = []
    ranked_entries = []
    for idx, (family, score) in enumerate((("ridge" if task == TaskType.REGRESSION else "logistic", 0.9 if direction == "maximize" else 0.5),
                                           ("dummy", 0.5 if direction == "maximize" else 1.5))):
        candidates_payload.append({
            "task": task.value,
            "family": family,
            "model_seed": model_seed,
            "split_sha256": split_sha256,
            "primary_metric": primary,
            "direction": direction,
            "expected_fold_indices": [0, 1, 2, 3, 4],
            "folds": [],
            "summary": [{"name": primary, "mean": score, "std": 0.01, "valid_folds": 5, "reason": None}],
            "total_seconds": 0.05,
            "run_config": None,
            "diagnostics": None,
            "eligible": True,
        })
        ranked_entries.append({
            "family": family, "mean": score, "std": 0.01,
            "mean_fit_seconds": 0.01, "baseline_delta": 0.0 if family == "dummy" else 1.0,
            "tied": False,
        })
    results_bytes = canonical_bytes({
        "candidates": candidates_payload,
        "comparison": {"ranked": ranked_entries, "unranked": []},
    })
    results_sha = digest_bytes(results_bytes)
    (folder / "results.json").write_bytes(results_bytes)
    manifest_bytes = canonical_bytes({"artifact_sha256": {"results.json": results_sha}})
    manifest_sha = digest_bytes(manifest_bytes)
    (folder / "manifest.json").write_bytes(manifest_bytes)
    now = _now()
    with repo._transaction() as db:
        db.execute(
            "UPDATE jobs SET state='completed', stage='completed', attempt_id=?, updated_at=? WHERE job_id=?",
            (attempt_id, now, job_id),
        )
        for cand in candidates_payload:
            cfg_sha = digest_bytes(canonical_bytes({"family": cand["family"], "model_seed": model_seed}))
            db.execute(
                "INSERT INTO candidates(candidate_id,experiment_id,job_id,attempt_id,family,status,config_sha256,bundle_path,bundle_sha256,mlflow_run_id) "
                "VALUES(?,?,?,?,?,'completed',?,?,?,?)",
                (str(uuid4()), experiment_id, job_id, attempt_id, cand["family"], cfg_sha, str(folder), manifest_sha, "run-" + cand["family"]),
            )


def run_cv_experiment(tmp_path, task=TaskType.REGRESSION):
    """Create a real API dataset/configuration/experiment with a verified published CV bundle."""
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    app = create_app(repo, session_token=TOKEN)
    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        csv = ("x,category,target\n" + "\n".join(
            f"{i},group-{i % 3},{i * 2}" if task == TaskType.REGRESSION
            else f"{i},group-{i % 3},{'yes' if i % 2 else 'no'}"
            for i in range(100)
        )).encode("utf-8")
        dataset_res = client.post("/api/v1/datasets", files={"file": ("input.csv", csv)})
        assert dataset_res.status_code == 201
        dataset_id = dataset_res.json()["dataset_id"]

        config_payload = {
            "task": str(task),
            "target": "target",
            "features": [
                {"name": "x", "dtype": "numeric"},
                {"name": "category", "dtype": "categorical"},
            ],
            "positive_label": "yes" if task == TaskType.BINARY_CLASSIFICATION else None,
        }
        config_res = client.post(f"/api/v1/datasets/{dataset_id}/configurations", json=config_payload)
        assert config_res.status_code == 201
        config_id = config_res.json()["configuration_id"]

        exp_res = client.post("/api/v1/experiments", json={"configuration_id": config_id})
        assert exp_res.status_code == 201
        experiment_id = exp_res.json()["experiment_id"]

        job_res = client.post(f"/api/v1/experiments/{experiment_id}/jobs", json={"idempotency_key": "cv-job"})
        assert job_res.status_code == 202
        job_id = job_res.json()["job_id"]

        with repo._connection() as db:
            row = db.execute(
                "SELECT c.scope_id, s.manifest_sha256 FROM configurations c "
                "JOIN splits s ON s.split_id=c.split_id WHERE c.configuration_id=?",
                (config_id,),
            ).fetchone()
            scope_id, split_sha = row["scope_id"], row["manifest_sha256"]

        _seed_published_cv_for_experiment(repo, experiment_id, job_id, split_sha, task)

        leaderboard_res = client.get(f"/api/v1/experiments/{experiment_id}/leaderboard")
        assert leaderboard_res.status_code == 200
        leaderboard = leaderboard_res.json()
        assert len(leaderboard["ranked"]) >= 2

        return repo, app, dataset_id, config_id, experiment_id, scope_id, leaderboard


def candidate_digest_from_client(client, candidate_id, primary_score=None):
    cand_details = client.get(f"/api/v1/candidates/{candidate_id}").json()
    return compute_candidate_digest(
        candidate_id=cand_details["candidate_id"],
        family=cand_details["family"],
        split_sha256=cand_details["split_sha256"],
        config_sha256=cand_details.get("config_sha256", "default_config"),
        primary_metric=cand_details["primary_metric"],
        primary_score=primary_score if primary_score is not None else cand_details["summary"][0]["mean"],
        model_seed=cand_details["model_seed"],
    ), cand_details


def test_concurrent_contenders_yields_one_selection(tmp_path):
    repo, app, _, _, experiment_id, _, leaderboard = run_cv_experiment(tmp_path)
    cand1, cand2 = leaderboard["ranked"][0], leaderboard["ranked"][1]

    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        digest1, _ = candidate_digest_from_client(client, cand1["candidate_id"], cand1["mean"])
        digest2, _ = candidate_digest_from_client(client, cand2["candidate_id"], cand2["mean"])
        barrier = Barrier(2)
        results = []

        def contender(candidate_id, digest):
            barrier.wait()
            res = client.post(
                f"/api/v1/experiments/{experiment_id}/finalization",
                json={"candidate_id": candidate_id, "expected_digest": digest, "acknowledge": True},
            )
            results.append(res.status_code)

        with ThreadPoolExecutor(max_workers=2) as executor:
            f1 = executor.submit(contender, cand1["candidate_id"], digest1)
            f2 = executor.submit(contender, cand2["candidate_id"], digest2)
            f1.result()
            f2.result()

        assert sorted(results) == [202, 409]


def test_duplicate_reservation_is_idempotent(tmp_path):
    _, app, _, _, experiment_id, _, leaderboard = run_cv_experiment(tmp_path)
    cand = leaderboard["ranked"][0]
    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        digest, _ = candidate_digest_from_client(client, cand["candidate_id"], cand["mean"])
        res1 = client.post(
            f"/api/v1/experiments/{experiment_id}/finalization",
            json={"candidate_id": cand["candidate_id"], "expected_digest": digest, "acknowledge": True},
        )
        res2 = client.post(
            f"/api/v1/experiments/{experiment_id}/finalization",
            json={"candidate_id": cand["candidate_id"], "expected_digest": digest, "acknowledge": True},
        )
        assert res1.status_code == 202 and res2.status_code == 202
        assert res1.json()["finalization_id"] == res2.json()["finalization_id"]


def test_changed_candidate_or_digest_or_missing_ack_denied(tmp_path):
    _, app, _, _, experiment_id, _, leaderboard = run_cv_experiment(tmp_path)
    cand1, cand2 = leaderboard["ranked"][0], leaderboard["ranked"][1]

    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        digest1, _ = candidate_digest_from_client(client, cand1["candidate_id"], cand1["mean"])
        digest2, _ = candidate_digest_from_client(client, cand2["candidate_id"], cand2["mean"])

        # Missing acknowledgement -> 422
        assert client.post(
            f"/api/v1/experiments/{experiment_id}/finalization",
            json={"candidate_id": cand1["candidate_id"], "expected_digest": digest1, "acknowledge": False},
        ).status_code == 422

        # Mismatched digest -> 409
        assert client.post(
            f"/api/v1/experiments/{experiment_id}/finalization",
            json={"candidate_id": cand1["candidate_id"], "expected_digest": "0" * 64, "acknowledge": True},
        ).status_code == 409

        # Valid reservation -> 202
        assert client.post(
            f"/api/v1/experiments/{experiment_id}/finalization",
            json={"candidate_id": cand1["candidate_id"], "expected_digest": digest1, "acknowledge": True},
        ).status_code == 202

        # Changed candidate after reservation -> 409
        assert client.post(
            f"/api/v1/experiments/{experiment_id}/finalization",
            json={"candidate_id": cand2["candidate_id"], "expected_digest": digest2, "acknowledge": True},
        ).status_code == 409


def test_unrankable_or_ineligible_candidate_rejected(tmp_path):
    repo, app, _, _, experiment_id, _, _ = run_cv_experiment(tmp_path)
    bad_cand_id = "00000000-0000-0000-0000-000000000099"
    with repo._connection() as db:
        job_id = db.execute("SELECT job_id FROM jobs WHERE experiment_id=?", (experiment_id,)).fetchone()[0]
        db.execute(
            "INSERT INTO candidates(candidate_id,experiment_id,job_id,attempt_id,family,status,config_sha256,bundle_path,bundle_sha256,mlflow_run_id) "
            "VALUES(?,?,?,?,?,'failed','hash','path','bundle_hash','run_id')",
            (bad_cand_id, experiment_id, job_id, "attempt-1", "dummy"),
        )
    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        res = client.post(
            f"/api/v1/experiments/{experiment_id}/finalization",
            json={"candidate_id": bad_cand_id, "expected_digest": "a" * 64, "acknowledge": True},
        )
        assert res.status_code in (409, 422)


def test_scope_lock_denies_competing_experiment_same_scope(tmp_path):
    repo, app, _, config_id, experiment_id1, _, leaderboard = run_cv_experiment(tmp_path)
    cand = leaderboard["ranked"][0]

    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        digest, _ = candidate_digest_from_client(client, cand["candidate_id"], cand["mean"])
        assert client.post(
            f"/api/v1/experiments/{experiment_id1}/finalization",
            json={"candidate_id": cand["candidate_id"], "expected_digest": digest, "acknowledge": True},
        ).status_code == 202

        exp2_res = client.post("/api/v1/experiments", json={"configuration_id": config_id, "model_seed": 999})
        assert exp2_res.status_code == 201
        experiment_id2 = exp2_res.json()["experiment_id"]
        job2_id = client.post(f"/api/v1/experiments/{experiment_id2}/jobs", json={"idempotency_key": "cv-job-2"}).json()["job_id"]
        with repo._connection() as db:
            split_sha = db.execute("SELECT s.manifest_sha256 FROM configurations c JOIN splits s ON s.split_id=c.split_id WHERE c.configuration_id=?", (config_id,)).fetchone()[0]
        _seed_published_cv_for_experiment(repo, experiment_id2, job2_id, split_sha, TaskType.REGRESSION, model_seed=999)

        lb2 = client.get(f"/api/v1/experiments/{experiment_id2}/leaderboard").json()
        cand2 = lb2["ranked"][0]
        digest2, _ = candidate_digest_from_client(client, cand2["candidate_id"], cand2["mean"])

        assert client.post(
            f"/api/v1/experiments/{experiment_id2}/finalization",
            json={"candidate_id": cand2["candidate_id"], "expected_digest": digest2, "acknowledge": True},
        ).status_code == 409


def test_fixture_evaluator_and_status_audit_trail(tmp_path):
    repo, app, _, _, experiment_id, scope_id, leaderboard = run_cv_experiment(tmp_path)
    cand = leaderboard["ranked"][0]

    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        digest, _ = candidate_digest_from_client(client, cand["candidate_id"], cand["mean"])
        res = client.post(
            f"/api/v1/experiments/{experiment_id}/finalization",
            json={"candidate_id": cand["candidate_id"], "expected_digest": digest, "acknowledge": True},
        )
        finalization_id = res.json()["finalization_id"]
        job = repo.get_job(res.json()["job_id"])
        owner, claimed = claim_finalization(repo, job)
        capability = start_evaluation(repo, finalization_id, expected_digest=digest,
                                      owner=owner, job_id=job.job_id, attempt_id=claimed.attempt_id)

        final_result = fixture_evaluate_holdout(repo, capability)
        assert final_result.scope_id == scope_id
        assert final_result.candidate_id == cand["candidate_id"]

        get_res = client.get(f"/api/v1/experiments/{experiment_id}/finalization")
        assert get_res.status_code == 200
        get_body = get_res.json()
        assert get_body["state"] == "evaluated"
        assert get_body["candidate_id"] == cand["candidate_id"]
        assert "evaluation_started" in [a["event"] for a in get_body["audit"]]
