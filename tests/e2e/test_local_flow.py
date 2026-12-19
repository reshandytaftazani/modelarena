"""End-to-end local backend workflow tests through real FastAPI app and worker.

Covers the complete P0 flow for both binary classification and regression:
upload -> configure/profile -> train -> monitor -> compare -> inspect
-> freeze/final evaluate -> one-time holdout gate -> offline ZIP report.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic, sleep
from uuid import UUID
import zipfile

from fastapi.testclient import TestClient
import pytest

from apps.api.database.repository import JobRepository
from apps.api.main import create_app
from apps.api.settings import Settings
from ml.contracts import ResourceLimits

TOKEN = "e2e-local-flow-token-" + ("a" * 32)
TERMINAL_JOB_STATES = frozenset({"completed", "failed", "interrupted", "cancelled"})
FORBIDDEN_REPORT_EXTS = (".pkl", ".pt", ".pth", ".bin", ".joblib", ".onnx", ".exe", ".sh", ".bat", ".py")
TOTAL_ROWS = 120
EXPECTED_TRAIN_ROWS = 96
EXPECTED_HOLDOUT_ROWS = 24
EXPECTED_FOLDS = 5


def _make_binary_classification_csv(row_count: int = TOTAL_ROWS) -> bytes:
    """Deterministic binary dataset with numeric, categorical, and missing cells."""
    categories = ("alpha", "beta", "gamma")
    cat_weights = {"alpha": -0.6, "beta": 0.1, "gamma": 0.7}
    lines = ["num_a,num_b,cat,target"]
    for i in range(row_count):
        # Coprime multipliers (37, 53 vs 120) ensure every row has unique features.
        u = ((i * 37) % row_count) / row_count - 0.5
        v = ((i * 53 + 17) % row_count) / row_count - 0.5
        num_a = round(u * 6.0, 4)
        num_b = round(v * 4.0, 4)
        cat = categories[i % len(categories)]
        noise = 0.2 * ((((i * 19) % 11) - 5) / 5.0)
        logit = 1.4 * num_a - 0.8 * num_b + cat_weights[cat] + 0.45 + noise
        target = "yes" if logit >= 0.0 else "no"

        num_b_cell = "" if i % 12 == 3 else f"{num_b:.4f}"
        cat_cell = "" if i % 12 == 9 else cat
        lines.append(f"{num_a:.4f},{num_b_cell},{cat_cell},{target}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _make_regression_csv(row_count: int = TOTAL_ROWS) -> bytes:
    """Deterministic regression dataset with numeric, categorical, and missing cells."""
    categories = ("alpha", "beta", "gamma")
    cat_weights = {"alpha": -3.0, "beta": 0.5, "gamma": 3.5}
    lines = ["num_a,num_b,cat,target"]
    for i in range(row_count):
        u = ((i * 37) % row_count) / row_count - 0.5
        v = ((i * 53 + 17) % row_count) / row_count - 0.5
        num_a = round(u * 10.0, 4)
        num_b = round(v * 8.0, 4)
        cat = categories[i % len(categories)]
        noise = 0.25 * ((((i * 19) % 11) - 5) / 5.0)
        target = round(2.5 * num_a - 1.4 * num_b + cat_weights[cat] + noise, 4)

        num_b_cell = "" if i % 12 == 3 else f"{num_b:.4f}"
        cat_cell = "" if i % 12 == 9 else cat
        lines.append(f"{num_a:.4f},{num_b_cell},{cat_cell},{target:.4f}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _run_worker_and_poll_job(
    client: TestClient,
    settings: Settings,
    job_id: str,
    log_path: Path,
    *,
    timeout_seconds: float = 120.0,
) -> dict:
    """Execute one queued job via the real local worker entrypoint and poll status."""
    env = dict(
        os.environ,
        MODELARENA_HOME=str(settings.app_home),
        MODELARENA_COMPUTE_THREADS=str(settings.limits.compute_threads),
    )
    observed_states: list[str] = []
    latest_job: dict | None = None
    timed_out = False

    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            [sys.executable, "-m", "apps.api.workers.runner", "--once"],
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            deadline = monotonic() + timeout_seconds
            while monotonic() < deadline:
                poll_resp = client.get(f"/api/v1/jobs/{job_id}")
                assert poll_resp.status_code == 200, poll_resp.text
                latest_job = poll_resp.json()
                state = latest_job["state"]
                if not observed_states or observed_states[-1] != state:
                    observed_states.append(state)
                if process.poll() is not None:
                    break
                sleep(0.15)

            if process.poll() is None:
                timed_out = True
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            else:
                process.wait(timeout=15)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)

    worker_log = log_path.read_text(encoding="utf-8", errors="replace")
    if timed_out:
        pytest.fail(
            f"Worker timed out after {timeout_seconds}s for job {job_id}; "
            f"observed_states={observed_states}, latest_job={latest_job}, log={worker_log}"
        )

    final_resp = client.get(f"/api/v1/jobs/{job_id}")
    assert final_resp.status_code == 200, final_resp.text
    final_job = final_resp.json()
    assert process.returncode == 0, (
        f"Worker exited with status {process.returncode} for job {job_id}; "
        f"job={final_job}, observed_states={observed_states}, log={worker_log}"
    )
    assert final_job["state"] == "completed", (
        f"Expected completed job, got {final_job}; observed_states={observed_states}, log={worker_log}"
    )
    assert final_job["stage"] == "completed"
    assert final_job["safe_error"] is None
    assert final_job["heartbeat_at"] is not None
    return final_job


def _assert_hex_sha256(value: object) -> None:
    assert isinstance(value, str) and len(value) == 64
    assert all(ch in "0123456789abcdef" for ch in value)


def _run_full_local_flow(
    tmp_path: Path,
    *,
    task: str,
    csv_bytes: bytes,
    primary_metric: str,
    expected_direction: str,
    expected_families: set[str],
    positive_label: str | None,
) -> None:
    app_home = tmp_path / "home"
    app_home.mkdir()
    settings = Settings(app_home=app_home, limits=ResourceLimits(compute_threads=2))
    repo = JobRepository(settings.metadata_path)
    app = create_app(repo, session_token=TOKEN, limits=settings.limits)

    with TestClient(app, base_url="http://localhost:8000", headers={"X-ModelArena-Token": TOKEN}) as client:
        # 0. Health check
        health = client.get("/health")
        assert health.status_code == 200, health.text
        assert health.json() == {"api_version": "v1", "storage": "available", "worker": "not_detected"}

        # 1. Upload dataset
        upload_resp = client.post(
            "/api/v1/datasets",
            files={"file": (f"{task}_fixture.csv", csv_bytes, "text/csv")},
        )
        assert upload_resp.status_code == 201, upload_resp.text
        upload = upload_resp.json()
        dataset_id = upload["dataset_id"]
        assert str(UUID(dataset_id)) == dataset_id
        assert upload["raw_sha256"] == hashlib.sha256(csv_bytes).hexdigest()
        _assert_hex_sha256(upload["canonical_sha256"])
        assert upload["row_count"] == TOTAL_ROWS
        assert upload["columns"] == ["num_a", "num_b", "cat", "target"]
        assert upload["byte_count"] == len(csv_bytes)

        # 2. Configure dataset & inspect training-only profile
        config_payload: dict[str, object] = {
            "task": task,
            "target": "target",
            "features": [
                {"name": "num_a", "dtype": "numeric"},
                {"name": "num_b", "dtype": "numeric"},
                {"name": "cat", "dtype": "categorical"},
            ],
            "acknowledge_duplicates": False,
            "split_seed": 42,
        }
        if positive_label is not None:
            config_payload["positive_label"] = positive_label

        config_resp = client.post(f"/api/v1/datasets/{dataset_id}/configurations", json=config_payload)
        assert config_resp.status_code == 201, config_resp.text
        configured = config_resp.json()
        configuration_id = configured["configuration_id"]
        assert str(UUID(configuration_id)) == configuration_id
        assert configured["holdout_lock"] is None

        profile_resp = client.get(f"/api/v1/configurations/{configuration_id}/profile")
        assert profile_resp.status_code == 200, profile_resp.text
        profile = profile_resp.json()
        assert profile == configured["profile"]
        assert profile["partition"] == "training"
        assert profile["row_count"] == EXPECTED_TRAIN_ROWS
        assert profile["row_count"] < TOTAL_ROWS
        assert profile["feature_count"] == 3
        assert sum(feat["missing_count"] for feat in profile["features"]) > 0
        if task == "binary_classification":
            assert profile["target"]["task"] == "binary_classification"
            assert len(profile["target"]["class_counts"]) == 2
            assert sum(count for _, count in profile["target"]["class_counts"]) == EXPECTED_TRAIN_ROWS
        else:
            assert profile["target"]["task"] == "regression"
            assert profile["target"]["numeric"]["count"] == EXPECTED_TRAIN_ROWS

        exp_resp = client.post(
            "/api/v1/experiments",
            json={"configuration_id": configuration_id, "primary_metric": primary_metric, "model_seed": 42},
        )
        assert exp_resp.status_code == 201, exp_resp.text
        experiment_id = exp_resp.json()["experiment_id"]
        assert str(UUID(experiment_id)) == experiment_id

        # 3. Enqueue CV training job (classical suite + PyTorch MLP)
        enqueue_resp = client.post(
            f"/api/v1/experiments/{experiment_id}/jobs",
            json={"idempotency_key": f"e2e-cv-{task}"},
        )
        assert enqueue_resp.status_code == 202, enqueue_resp.text
        queued_cv = enqueue_resp.json()
        cv_job_id = queued_cv["job_id"]
        assert queued_cv["experiment_id"] == experiment_id
        assert queued_cv["kind"] == "cv"
        assert queued_cv["state"] == "queued"

        # 4. Run real worker and monitor CV job until completed
        cv_job = _run_worker_and_poll_job(client, settings, cv_job_id, tmp_path / f"worker-cv-{task}.log")
        assert cv_job["progress"] is not None
        assert cv_job["progress"]["finished_units"] == len(expected_families) * EXPECTED_FOLDS
        assert cv_job["progress"]["total_units"] == len(expected_families) * EXPECTED_FOLDS
        assert cv_job["progress"]["family"] == "mlp"
        assert cv_job["progress"]["fold_index"] == EXPECTED_FOLDS - 1
        assert client.get("/health").json()["worker"] == "not_detected"

        # 5. Compare CV leaderboard (training-only, ranked by primary metric, no holdout leakage)
        leaderboard_resp = client.get(f"/api/v1/experiments/{experiment_id}/leaderboard")
        assert leaderboard_resp.status_code == 200, leaderboard_resp.text
        leaderboard = leaderboard_resp.json()
        assert leaderboard["experiment_id"] == experiment_id
        assert leaderboard["job_id"] == cv_job_id
        assert leaderboard["partition"] == "cross_validation_training"
        assert leaderboard["primary_metric"] == primary_metric
        assert leaderboard["direction"] == expected_direction
        assert leaderboard["unranked"] == []
        assert "holdout" not in leaderboard_resp.text.lower()

        ranked = leaderboard["ranked"]
        assert len(ranked) == len(expected_families)
        assert {entry["family"] for entry in ranked} == expected_families
        assert all("candidate_digest" not in entry for entry in ranked)

        means = [entry["mean"] for entry in ranked]
        assert all(isinstance(val, (int, float)) and math.isfinite(val) for val in means)
        if expected_direction == "maximize":
            assert all(means[i] >= means[i + 1] - 1e-12 for i in range(len(means) - 1))
        else:
            assert all(means[i] <= means[i + 1] + 1e-12 for i in range(len(means) - 1))

        winner = ranked[0]
        runner_up = ranked[1]
        mlp_entry = next(entry for entry in ranked if entry["family"] == "mlp")
        assert winner["family"] != "dummy"
        assert winner["baseline_delta"] is not None and winner["baseline_delta"] > 0.0

        # 6. Inspect winner and MLP candidate details
        winner_resp = client.get(f"/api/v1/candidates/{winner['candidate_id']}")
        assert winner_resp.status_code == 200, winner_resp.text
        assert "bundle_path" not in winner_resp.text
        winner_detail = winner_resp.json()
        _assert_hex_sha256(winner_detail["candidate_digest"])
        assert winner_detail["eligible"] is True
        assert winner_detail["primary_metric"] == primary_metric
        assert winner_detail["diagnostics"]["partition"] == "out_of_fold_training"
        assert winner_detail["diagnostics"]["sample_count"] == EXPECTED_TRAIN_ROWS
        assert len(winner_detail["folds"]) == EXPECTED_FOLDS
        for idx, fold in enumerate(winner_detail["folds"]):
            assert fold["fold_index"] == idx
            assert fold["status"] == "completed"
            primary_val = next(m["value"] for m in fold["metrics"]["metrics"] if m["name"] == primary_metric)
            assert primary_val is not None and math.isfinite(primary_val)

        mlp_resp = client.get(f"/api/v1/candidates/{mlp_entry['candidate_id']}")
        assert mlp_resp.status_code == 200, mlp_resp.text
        mlp_detail = mlp_resp.json()
        assert mlp_detail["family"] == "mlp"
        _assert_hex_sha256(mlp_detail["candidate_digest"])
        assert len(mlp_detail["folds"]) == EXPECTED_FOLDS
        for fold in mlp_detail["folds"]:
            assert fold["status"] == "completed"
            assert isinstance(fold["best_epoch"], int) and fold["best_epoch"] >= 1
            assert isinstance(fold["epochs_trained"], int) and fold["epochs_trained"] >= fold["best_epoch"]
            assert fold["stop_reason"] in ("early_stopping_patience", "max_epochs")
            curve = fold["loss_curve"]
            assert isinstance(curve, list) and len(curve) == fold["epochs_trained"]
            for epoch_idx, point in enumerate(curve, start=1):
                assert point["epoch"] == epoch_idx
                assert isinstance(point["train_loss"], (int, float)) and math.isfinite(point["train_loss"])
                assert isinstance(point["val_loss"], (int, float)) and math.isfinite(point["val_loss"])

        runner_up_resp = client.get(f"/api/v1/candidates/{runner_up['candidate_id']}")
        assert runner_up_resp.status_code == 200, runner_up_resp.text
        runner_up_detail = runner_up_resp.json()
        _assert_hex_sha256(runner_up_detail["candidate_digest"])

        # 7. Freeze selection & execute one-time holdout final evaluation
        pre_fin_resp = client.get(f"/api/v1/experiments/{experiment_id}/finalization")
        assert pre_fin_resp.status_code == 200, pre_fin_resp.text
        assert pre_fin_resp.json()["state"] == "unselected"
        assert pre_fin_resp.json()["result"] is None

        reserve_resp = client.post(
            f"/api/v1/experiments/{experiment_id}/finalization",
            json={
                "candidate_id": winner["candidate_id"],
                "expected_digest": winner_detail["candidate_digest"],
                "acknowledge": True,
                "idempotency_key": f"e2e-fin-{task}",
            },
        )
        assert reserve_resp.status_code == 202, reserve_resp.text
        reservation = reserve_resp.json()
        assert reservation["candidate_id"] == winner["candidate_id"]
        assert reservation["candidate_digest"] == winner_detail["candidate_digest"]
        assert reservation["job_id"] is not None
        assert reservation["result"] is None

        _run_worker_and_poll_job(
            client,
            settings,
            reservation["job_id"],
            tmp_path / f"worker-final-{task}.log",
        )
        assert client.get("/health").json()["worker"] == "not_detected"

        fin_status_resp = client.get(f"/api/v1/experiments/{experiment_id}/finalization")
        assert fin_status_resp.status_code == 200, fin_status_resp.text
        fin_status = fin_status_resp.json()
        assert fin_status["state"] == "evaluated"
        assert fin_status["finalization_id"] == reservation["finalization_id"]
        assert fin_status["candidate_id"] == winner["candidate_id"]
        assert fin_status["candidate_digest"] == winner_detail["candidate_digest"]
        assert fin_status["evaluation_started_at"] is not None

        audit_events = {entry["event"] for entry in fin_status["audit"]}
        assert {"finalization_reserved", "evaluation_started", "finalization_evaluated"} <= audit_events

        final_result = fin_status["result"]
        assert final_result is not None
        assert final_result["task"] == task
        assert final_result["primary_metric"] == primary_metric
        assert final_result["metrics"]["sample_count"] == EXPECTED_HOLDOUT_ROWS
        holdout_primary = next(
            m["value"] for m in final_result["metrics"]["metrics"] if m["name"] == primary_metric
        )
        assert holdout_primary is not None and math.isfinite(holdout_primary)

        if task == "binary_classification":
            cm = final_result["metrics"]["confusion_matrix"]
            assert isinstance(cm, list) and len(cm) == 2 and all(len(row) == 2 for row in cm)
            assert all(isinstance(cell, int) and cell >= 0 for row in cm for cell in row)
            assert sum(cell for row in cm for cell in row) == EXPECTED_HOLDOUT_ROWS
            assert "regression_residuals" not in final_result
        else:
            assert final_result["metrics"]["confusion_matrix"] is None
            residuals = final_result["regression_residuals"]
            assert isinstance(residuals, list) and len(residuals) == EXPECTED_HOLDOUT_ROWS
            for pair in residuals:
                assert isinstance(pair, list) and len(pair) == 2
                assert all(isinstance(val, (int, float)) and math.isfinite(val) for val in pair)

        # Enforce one-time holdout gate: second candidate and retry must both be rejected (409)
        second_candidate_resp = client.post(
            f"/api/v1/experiments/{experiment_id}/finalization",
            json={
                "candidate_id": runner_up["candidate_id"],
                "expected_digest": runner_up_detail["candidate_digest"],
                "acknowledge": True,
                "idempotency_key": f"e2e-fin-second-{task}",
            },
        )
        assert second_candidate_resp.status_code == 409, second_candidate_resp.text
        assert second_candidate_resp.json()["error"]["code"] == "conflict"

        retry_after_eval_resp = client.post(
            f"/api/v1/experiments/{experiment_id}/finalization/retry",
            json={"idempotency_key": f"e2e-fin-retry-{task}"},
        )
        assert retry_after_eval_resp.status_code == 409, retry_after_eval_resp.text
        assert retry_after_eval_resp.json()["error"]["code"] == "conflict"

        with repo._connection() as db:
            used_flag = db.execute(
                "SELECT used FROM evaluation_authorizations WHERE finalization_id=?",
                (reservation["finalization_id"],),
            ).fetchone()[0]
        assert used_flag == 1

        # 8. Download and verify offline ZIP report
        report_resp = client.get(f"/api/v1/experiments/{experiment_id}/report")
        assert report_resp.status_code == 200, report_resp.text
        assert report_resp.headers["content-type"] == "application/zip"

        with zipfile.ZipFile(io.BytesIO(report_resp.content), mode="r") as zf:
            names = set(zf.namelist())
            assert {"report.html", "manifest.json", "metrics.json", "curves.json"} <= names
            for name in names:
                assert not name.casefold().endswith(FORBIDDEN_REPORT_EXTS), f"Unexpected artifact: {name}"

            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            metrics_doc = json.loads(zf.read("metrics.json").decode("utf-8"))
            curves_doc = json.loads(zf.read("curves.json").decode("utf-8"))
            html_bytes = zf.read("report.html")
            html_text = html_bytes.decode("utf-8")

            assert manifest["schema_version"] == 1
            assert manifest["origin"] == "modelarena-report-v1"
            assert manifest["experiment_id"] == experiment_id
            assert manifest["status"] == "evaluated"
            assert manifest["task"] == task
            assert manifest["primary_metric"] == primary_metric
            assert manifest["dataset"]["dataset_id"] == dataset_id
            assert manifest["dataset"]["raw_sha256"] == upload["raw_sha256"]
            assert manifest["finalization"]["candidate_id"] == winner["candidate_id"]
            assert manifest["finalization"]["candidate_digest"] == winner_detail["candidate_digest"]
            for artifact_name, expected_sha in manifest["artifact_sha256"].items():
                assert hashlib.sha256(zf.read(artifact_name)).hexdigest() == expected_sha

            assert metrics_doc["status"] == "evaluated"
            assert metrics_doc["experiment_id"] == experiment_id
            assert {item["family"] for item in metrics_doc["cv_results"]["ranked"]} == expected_families
            assert metrics_doc["final_evaluation"]["candidate_id"] == winner["candidate_id"]
            assert metrics_doc["final_evaluation"]["result"]["metrics"]["sample_count"] == EXPECTED_HOLDOUT_ROWS

            assert curves_doc["experiment_id"] == experiment_id
            mlp_curves = curves_doc["curves"]["mlp"]
            assert len(mlp_curves) == 1
            mlp_curve_folds = next(iter(mlp_curves.values()))["folds"]
            assert len(mlp_curve_folds) == EXPECTED_FOLDS
            assert all(len(f["loss_curve"]) > 0 for f in mlp_curve_folds)

            # Verify fully offline HTML content and task-specific sections
            assert experiment_id in html_text
            assert "Final Evaluation (Holdout Partition — Evaluated Once)" in html_text
            assert "Cross-Validation Leaderboard" in html_text
            assert "MLP Learning Trajectory" in html_text
            assert "<polyline" in html_text
            assert "Audit Trail" in html_text
            if task == "binary_classification":
                assert "Holdout Confusion Matrix" in html_text
            else:
                assert "Regression residuals" in html_text
            assert "http://" not in html_text.lower()
            assert "https://" not in html_text.lower()
            assert re.search(r"<script\b", html_text, re.IGNORECASE) is None
            assert re.search(r"//[a-zA-Z0-9]", html_text) is None

        with repo._connection() as db:
            assert db.execute("SELECT count(*) FROM report_references").fetchone()[0] == 0


def test_binary_classification_full_local_flow(tmp_path: Path) -> None:
    _run_full_local_flow(
        tmp_path,
        task="binary_classification",
        csv_bytes=_make_binary_classification_csv(),
        primary_metric="f1",
        expected_direction="maximize",
        expected_families={"dummy", "logistic", "random_forest", "hist_gradient_boosting", "mlp"},
        positive_label="yes",
    )


def test_regression_full_local_flow(tmp_path: Path) -> None:
    _run_full_local_flow(
        tmp_path,
        task="regression",
        csv_bytes=_make_regression_csv(),
        primary_metric="rmse",
        expected_direction="minimize",
        expected_families={"dummy", "ridge", "random_forest", "hist_gradient_boosting", "mlp"},
        positive_label=None,
    )
