"""Probe policy, measured sampling, and training-only scratch isolation."""

import json
import math
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from ml.contracts import ResourceLimits
from scripts.benchmark import (
    ResourceRecorder,
    TrialConfig,
    normalized_cpu_percent,
    run_initial_probe,
    run_seed_study,
)


def test_cpu_normalization_uses_machine_capacity():
    assert normalized_cpu_percent(2.0, 1.0, 4) == 50.0
    assert normalized_cpu_percent(0.0, 1.0, 4) == 0.0


def test_prediction_evidence_digest_covers_every_point():
    from ml.contracts import DiagnosticPoint
    from scripts.benchmark import PredictionEvidence

    points = tuple(DiagnosticPoint(i, 0, 1.0, 1.0, 0.9, None) for i in range(4))
    one = PredictionEvidence()
    one.capture(0, points, {"strategy": "prior"})
    two = PredictionEvidence()
    changed = points[:-1] + (DiagnosticPoint(3, 0, 1.0, 0.0, 0.4, None),)
    two.capture(0, changed, {"strategy": "prior"})
    assert one.digest() != two.digest()
    assert one.folds[0]["prediction_count"] == 4


def test_recorder_handles_work_shorter_than_a_clock_tick():
    recorder = ResourceRecorder()
    with recorder:
        pass
    assert recorder.summary()["wall_seconds"] > 0


@pytest.mark.parametrize("cpu,wall,cores", [(-1, 1, 4), (1, 0, 4), (1, 1, 0),
                                                     (math.nan, 1, 4), (1, math.inf, 4)])
def test_invalid_observations_do_not_produce_metrics(cpu, wall, cores):
    with pytest.raises(ValueError):
        normalized_cpu_percent(cpu, wall, cores)


def test_recorder_samples_real_process_and_stops_on_failure():
    recorder = ResourceRecorder()
    with pytest.raises(RuntimeError, match="workload failed"):
        with recorder:
            time.sleep(0.6)
            raise RuntimeError("workload failed")
    result = recorder.summary()
    assert result["wall_seconds"] >= 0.6
    assert len(result["samples"]) >= 3
    assert result["peak_rss_bytes"] > 0
    assert result["minimum_available_bytes"] > 0
    assert all(a["elapsed_seconds"] <= b["elapsed_seconds"]
               for a, b in zip(result["samples"], result["samples"][1:]))
    count = len(result["samples"])
    time.sleep(0.55)
    assert len(recorder.summary()["samples"]) == count


@pytest.mark.parametrize("threads", [2, 4, 6])
def test_trial_configuration_retains_caps_for_later_comparison(threads):
    config = TrialConfig(limits=ResourceLimits(compute_threads=threads))
    assert config.to_manifest()["resource_limits"]["child_rss_bytes"] == 4 * 1024**3
    assert config.to_manifest()["resource_limits"]["cv_parallelism"] == 1
    assert config.to_manifest()["scope"] == "initial_probe_only"


def test_initial_probe_uses_only_training_rows_and_no_holdout_metrics(tmp_path):
    report = run_initial_probe(TrialConfig(), tmp_path)
    assert report["status"] == "completed"
    assert report["parser"]["row_count"] == 455
    split = report["scratch_partition"]
    assert split["training_rows"] == 455
    assert split["reserved_rows"] == 114
    assert split["holdout_scored"] is False
    assert len(report["dummy_cv"]["folds"]) == 5
    assert all(fold["fit_rows"] + fold["validation_rows"] == 455
               for fold in report["dummy_cv"]["folds"])
    assert report["resources"]["wall_seconds"] > 0
    assert report["resources"]["peak_rss_bytes"] > 0
    assert all(pool["num_threads"] == 1 for pool in report["observed_threadpools"]
               if pool["user_api"] == "openmp")
    assert not list(tmp_path.iterdir())  # Scratch CSV is never retained.
    json.dumps(report, allow_nan=False)


def test_cli_rejects_unplanned_stage_and_invalid_thread_count():
    for args in (["--stage", "invalid"], ["--threads", "8"], ["--stage", "unknown"]):
        result = subprocess.run([sys.executable, "-m", "scripts.benchmark", *args],
                                capture_output=True, text=True)
        assert result.returncode == 2


def test_seed_study_produces_valid_report_and_preserves_holdout_isolation(tmp_path):
    config = TrialConfig(limits=ResourceLimits(compute_threads=2, max_epochs=2))
    report = run_seed_study(config, tmp_path)
    assert report["stage"] == "seeds"
    assert report["status"] == "completed"
    assert report["configuration"]["split_seed"] == 42
    assert report["configuration"]["model_seeds"] == [42, 43, 44]

    # Verify both tasks and model families are present
    results = report["study_results"]
    assert "binary_classification" in results and "regression" in results
    for task_key in ("binary_classification", "regression"):
        assert "random_forest" in results[task_key] and "mlp" in results[task_key]
        for family_key in ("random_forest", "mlp"):
            fam_data = results[task_key][family_key]
            assert set(fam_data["seeds"].keys()) == {"42", "43", "44"}
            records = list(fam_data["seeds"].values())
            assert len({r["split_sha256"] for r in records}) == 1
            assert len({r["dataset_config_sha256"] for r in records}) == 1
            assert all([f["fold_index"] for f in r["folds"]] == list(range(5)) for r in records)
            assert len({tuple(f["validation_ids_sha256"] for f in r["folds"]) for r in records}) == 1
            assert [r["run_config"]["model_seed"] for r in records] == [42, 43, 44]
            assert all(r["run_config"]["split_seed"] == 42 for r in records)
            assert fam_data["variation"]["mean_of_means"] is not None
            assert fam_data["variation"]["std_of_means"] >= 0.0

    # Verify frozen Day 21 preparation and policy assertions
    prep = report["frozen_day_21_preparation"]
    assert set(prep["workloads"].keys()) == {"BC-classical", "Housing-classical", "BC-small-MLP"}
    assert prep["policy_assertions"]["thread_trials_model_seed"] == 42
    assert prep["policy_assertions"]["day_21_execution_status"] == "unexecuted; frozen preparation only"

    assert not list(tmp_path.iterdir())  # Scratch folder cleaned up
    json.dumps(report, allow_nan=False)


def test_settle_system_continuous_rule_and_spike_reset(monkeypatch):
    from scripts.benchmark import settle_system

    # Sequence where CPU stays low (15%), spikes (25%), stays low again (10%)
    cpu_readings = [15.0, 15.0, 25.0, 10.0, 10.0, 10.0, 10.0]
    reading_idx = 0

    def mock_cpu_percent(interval=None):
        nonlocal reading_idx
        val = cpu_readings[min(reading_idx, len(cpu_readings) - 1)]
        reading_idx += 1
        return val

    monkeypatch.setattr("psutil.cpu_percent", mock_cpu_percent)

    result = settle_system(
        required_continuous_seconds=0.15,
        target_cpu_percent=20.0,
        max_wait_seconds=2.0,
        sample_interval_seconds=0.05,
    )
    assert result["settled"] is True
    assert result["confounded"] is False
    assert result["continuous_quiescent_seconds"] >= 0.15

    # If CPU stays at 30% throughout, it should time out and mark confounded
    monkeypatch.setattr("psutil.cpu_percent", lambda interval=None: 30.0)
    result_confounded = settle_system(
        required_continuous_seconds=0.15,
        target_cpu_percent=20.0,
        max_wait_seconds=0.2,
        sample_interval_seconds=0.05,
    )
    assert result_confounded["settled"] is False
    assert result_confounded["confounded"] is True


def test_api_probe_measures_real_health_and_job_latency_and_idle_baseline(tmp_path):
    from scripts.benchmark import ApiProbeServer

    server = ApiProbeServer(tmp_path)
    try:
        server.start()
        baseline = server.measure_idle_baseline(num_probes=4, cadence_seconds=0.05)
        assert baseline["is_valid"] is True
        assert baseline["health_samples_count"] >= 2
        assert baseline["job_status_samples_count"] >= 2
        assert baseline["p95_health_latency_ms"] is not None and baseline["p95_health_latency_ms"] > 0
        assert baseline["p95_job_status_latency_ms"] is not None and baseline["p95_job_status_latency_ms"] > 0
        assert baseline["max_probe_latency_ms"] > 0
        assert baseline["health_latency_bound_preserved"] is True
        assert baseline["job_status_latency_bound_preserved"] is True
    finally:
        server.close()


def test_api_probe_never_treats_missing_samples_as_zero():
    from scripts.benchmark import summarize_probe_latencies

    summary = summarize_probe_latencies(health_latencies=[], job_status_latencies=[])
    assert summary["p95_health_latency_ms"] is None
    assert summary["p95_job_status_latency_ms"] is None
    assert summary["max_probe_latency_ms"] is None


def test_full_benchmark_requires_authorization_for_long_batch(tmp_path):
    from scripts.benchmark import run_full_benchmark

    with pytest.raises(RuntimeError, match="authorization"):
        run_full_benchmark([2, 4, 6], 3, tmp_path, authorized=False)


def test_worker_outputs_provenance_and_effective_pools(tmp_path, monkeypatch):
    import argparse
    from sklearn.datasets import load_breast_cancer
    from scripts.benchmark import run_worker
    import ml.training.mlp_loop as mlp_loop
    original_optimizer = mlp_loop.create_optimizer

    def altered_optimizer(model, **kwargs):
        kwargs["lr"] = 0.002
        return original_optimizer(model, **kwargs)

    monkeypatch.setattr(mlp_loop, "create_optimizer", altered_optimizer)

    bc = load_breast_cancer(as_frame=True)
    bc_path = tmp_path / "bc.csv"
    bc.frame.to_csv(bc_path, index=False)

    out_file = tmp_path / "worker_out.json"
    args = argparse.Namespace(
        workload="BC-small-MLP",
        threads=[2],
        repetition=0,
        scratch_dir=str(tmp_path),
        output_file=str(out_file),
        model_seed=42,
        split_seed=42,
    )
    run_worker(args)
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["workload"] == "BC-small-MLP"
    assert data["threads"] == 2
    assert data["dataset_hashes"]["row_count"] == 569
    assert data["split_hashes"]["model_seed"] == 42
    assert data["split_hashes"]["split_seed"] == 42
    assert data["holdout_untouched"] is True
    assert "holdout_access_audit" in data
    assert data["holdout_access_audit"]["audit_passed"] is True
    assert data["holdout_access_audit"]["holdout_accessed_count"] == 0
    assert data["epochs_trained"] > 0
    assert data["optimizer_steps"] > 0
    assert data["time_per_epoch_seconds"] > 0
    assert data["predictions_digest"] is not None
    assert data["model_parameters"]["layer_widths"][-3:] == [64, 32, 1]
    assert data["model_parameters"]["optimizer"]["initial"]["param_groups"][0]["lr"] == 0.002
    assert data["model_parameters"]["optimizer"]["final"]["param_groups"][0]["lr"] == 0.002
    assert data["prediction_count"] > 0
    from scripts.benchmark_policy import audit_work_equivalence
    trial = {**data, "status": "completed"}
    assert audit_work_equivalence([trial, dict(trial)])["passed"]
    changed = {**trial, "optimizer_steps": trial["optimizer_steps"] + 1}
    assert not audit_work_equivalence([trial, changed])["passed"]
    changed = {**trial, "predictions_digest": "changed"}
    assert not audit_work_equivalence([trial, changed])["passed"]
    import copy
    altered = copy.deepcopy(trial)
    altered["model_parameters"]["optimizer"]["final"]["param_groups"][0]["lr"] = 0.003
    assert not audit_work_equivalence([trial, altered])["passed"]
    missing = copy.deepcopy(trial)
    del missing["model_parameters"]["optimizer"]
    assert not audit_work_equivalence([missing, copy.deepcopy(missing)])["passed"]
    malformed = copy.deepcopy(trial)
    malformed["dataset_hashes"]["raw_sha256"] = "not-a-sha256"
    assert not audit_work_equivalence([malformed, copy.deepcopy(malformed)])["passed"]
    assert "torch_threads" in data["effective_threadpools"]
    assert data["effective_threadpools"]["torch_threads"] == 2
    assert data["effective_threadpools"]["torch_interop_threads"] == 1


@pytest.mark.parametrize("workload", ["BC-classical", "Housing-classical"])
def test_classical_worker_actual_evidence_rejects_single_fold_mutation(tmp_path, workload):
    import argparse
    import copy
    from scripts.benchmark import run_worker
    from scripts.benchmark_policy import audit_work_equivalence
    name, target = ("bc.csv", "target") if workload == "BC-classical" else ("housing.csv", "MedHouseVal")
    rows = [f"{i},{i % 3},{i % 2 if workload == 'BC-classical' else i / 10}" for i in range(80)]
    (tmp_path / name).write_text("x,z," + target + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    out = tmp_path / "result.json"
    run_worker(argparse.Namespace(workload=workload, threads=[2], repetition=0,
                                  scratch_dir=str(tmp_path), output_file=str(out), model_seed=42, split_seed=42))
    trial = {**json.loads(out.read_text(encoding="utf-8")), "status": "completed"}
    audit = audit_work_equivalence([trial, copy.deepcopy(trial)])
    assert audit["passed"], audit["discrepancies"]
    changed = copy.deepcopy(trial)
    changed["family_results"]["dummy"]["fold_results"][0]["metrics"]["recall" if workload == "BC-classical" else "mae"] += 0.1
    assert not audit_work_equivalence([trial, changed])["passed"]
    changed = copy.deepcopy(trial)
    changed["family_results"]["dummy"]["hyperparameters"]["strategy"] = "different"
    assert not audit_work_equivalence([trial, changed])["passed"]
    changed = copy.deepcopy(trial)
    changed["split_hashes"]["manifest_sha256"] = "0" * 64
    assert not audit_work_equivalence([trial, changed])["passed"]
    changed = copy.deepcopy(trial)
    del changed["fold_hashes"][2]
    assert not audit_work_equivalence([trial, changed])["passed"]
    changed = copy.deepcopy(trial)
    changed["family_results"]["dummy"]["prediction_folds"][0]["predictions_digest"] = "0" * 64
    assert not audit_work_equivalence([trial, changed])["passed"]
    import hashlib
    missing = copy.deepcopy(trial)
    dummy = missing["family_results"]["dummy"]
    del dummy["hyperparameters"]["strategy"]
    for fold in dummy["prediction_folds"]:
        del fold["hyperparameters"]["strategy"]
    dummy["predictions_digest"] = hashlib.sha256(json.dumps(dummy["prediction_folds"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    fams = {fam: data["predictions_digest"] for fam, data in sorted(missing["family_results"].items())}
    missing["predictions_digest"] = hashlib.sha256(json.dumps(fams, sort_keys=True).encode()).hexdigest()
    assert not audit_work_equivalence([missing, copy.deepcopy(missing)])["passed"]


def test_get_benchmark_provenance_includes_untracked_digest():
    from scripts.benchmark import get_benchmark_provenance

    prov = get_benchmark_provenance()
    assert "code" in prov
    assert "untracked_files" in prov
    assert "untracked_files_digest" in prov
    assert isinstance(prov["untracked_files_digest"], str)
    assert len(prov["untracked_files_digest"]) == 64


def test_full_benchmark_requires_collector_lock_even_when_authorized(tmp_path):
    from scripts.benchmark import FullCollectorGuardError, run_full_benchmark

    with pytest.raises(FullCollectorGuardError, match="lock ownership"):
        run_full_benchmark([2, 4, 6], 3, tmp_path, authorized=True)
    assert not list(tmp_path.iterdir())


def test_authorized_full_cli_runs_cleanly_with_sqlite_lock_and_checkpointing(tmp_path, monkeypatch):
    import sqlite3
    from types import SimpleNamespace
    import pandas as pd
    import sklearn.datasets as sk_datasets
    from scripts import benchmark, profile_hardware

    monkeypatch.setattr(
        sys, "argv",
        ["benchmark", "--stage", "full", "--threads", "2", "--repetitions", "1", "--authorized-full-batch"],
    )
    monkeypatch.setattr(benchmark, "load_settings", lambda: SimpleNamespace(app_home=tmp_path))
    monkeypatch.setattr(profile_hardware, "build_inventory", lambda _root: {"cpu": "stub"})
    monkeypatch.setattr(profile_hardware, "_probe", lambda *_args: {"status": "observed", "value": ""})
    monkeypatch.setattr(benchmark, "get_benchmark_provenance", lambda: {
        "code": {"revision": "a" * 40, "dirty": False, "tracked_diff_sha256": "b" * 64},
        "lock_sha256": "c" * 64,
        "untracked_files": [],
        "untracked_files_digest": "d" * 64,
    })

    bc_df = pd.DataFrame({"x": [0.1, 0.2, 0.3, 0.4], "target": [0, 1, 0, 1]})
    h_df = pd.DataFrame({"x": [0.1, 0.2, 0.3, 0.4], "MedHouseVal": [1.0, 2.0, 3.0, 4.0]})
    monkeypatch.setattr(sk_datasets, "load_breast_cancer", lambda **_k: SimpleNamespace(frame=bc_df))
    monkeypatch.setattr(sk_datasets, "fetch_california_housing", lambda **_k: SimpleNamespace(frame=h_df))

    settle_calls = []

    def fake_settle(required_continuous_seconds=30.0, target_cpu_percent=20.0, max_wait_seconds=120.0, **_k):
        settle_calls.append(required_continuous_seconds)
        return {
            "settled": True,
            "confounded": False,
            "settle_seconds": 0.01,
            "continuous_quiescent_seconds": required_continuous_seconds,
            "system_cpu_at_start": 5.0,
            "target_cpu_percent": target_cpu_percent,
            "required_continuous_seconds": required_continuous_seconds,
        }

    monkeypatch.setattr(benchmark, "settle_system", fake_settle)

    orig_idle = benchmark.ApiProbeServer.measure_idle_baseline
    monkeypatch.setattr(
        benchmark.ApiProbeServer,
        "measure_idle_baseline",
        lambda self, num_probes=10, cadence_seconds=0.5: orig_idle(self, num_probes=2, cadence_seconds=0.05),
    )

    lock_observed_active = []
    orig_launch = benchmark.launch_guarded_child
    stub_worker = (
        "import json, sys, time; from pathlib import Path; "
        "from scripts.benchmark import await_start_permit; "
        "await_start_permit(); "
        "time.sleep(0.9); "
        "workload, out_path = sys.argv[1], Path(sys.argv[2]); "
        "payload = {'workload': workload, 'threads': 2, 'repetition': 0, "
        "'wall_seconds': 0.9, 'import_seconds': 0.01, 'warmup_seconds': 0.01, "
        "'dataset_hashes': {'raw_sha256': 'a'*64, 'canonical_sha256': 'b'*64, 'row_count': 4, 'byte_count': 10}, "
        "'dataset_config_sha256': 'c'*64, "
        "'split_hashes': {'manifest_sha256': 'd'*64, 'split_seed': 42, 'model_seed': 42, 'train_rows': 3, 'holdout_rows': 1}, "
        "'fold_hashes': [{'fold_index': 0, 'fit_row_ids_sha256': 'e'*64, 'validation_row_ids_sha256': 'f'*64}], "
        "'holdout_untouched': True, 'predictions_digest': '1'*64, 'complete': True}; "
        "payload.update({'epochs_trained': 2, 'best_epoch': 1, 'best_loss': 0.5, 'optimizer_steps': 4}) "
        "if workload == 'BC-small-MLP' else None; "
        "out_path.write_text(json.dumps(payload), encoding='utf-8')"
    )

    def stub_launch(cmd, lock_path, checkpoint_path, active_trial, checkpoint_context, **kwargs):
        with sqlite3.connect(tmp_path / "metadata.sqlite3") as db:
            row = db.execute("SELECT count(*) FROM collector_admission").fetchone()[0]
        lock_observed_active.append((lock_path.is_file(), row))
        workload = cmd[cmd.index("--workload") + 1]
        out_file = cmd[cmd.index("--output-file") + 1]
        fast_cmd = [sys.executable, "-c", stub_worker, workload, out_file]
        return orig_launch(fast_cmd, lock_path, checkpoint_path, active_trial, checkpoint_context, **kwargs)

    monkeypatch.setattr(benchmark, "launch_guarded_child", stub_launch)

    benchmark.main()

    bench_dir = tmp_path / "benchmarks"
    assert lock_observed_active == [(True, 1), (True, 1), (True, 1)]
    assert settle_calls == [30.0, 30.0, 30.0]
    assert not (bench_dir / "full.lock").exists()
    with sqlite3.connect(tmp_path / "metadata.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM collector_admission").fetchone()[0] == 0

    checkpoints = list(bench_dir.glob("checkpoint-full-*.json"))
    assert len(checkpoints) == 1
    ckpt = json.loads(checkpoints[0].read_text(encoding="utf-8"))
    assert ckpt["status"] == "completed"
    assert ckpt["completed_trials_count"] == 3

    reports = list(bench_dir.glob("full-*.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["status"] == "completed"
    assert report["protocol"]["total_measured_trials"] == 3
    assert report["idle_baseline"]["is_valid"] is True
    assert all(tr["status"] == "completed" for tr in report["trials"])
    assert all(tr["probe_summary"]["is_valid"] is True for tr in report["trials"])


def test_full_benchmark_marks_trial_ineligible_when_api_probe_fails(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pandas as pd
    import psutil
    import sklearn.datasets as sk_datasets
    from apps.api.database.repository import JobRepository
    from scripts import benchmark

    bench_dir = tmp_path / "benchmarks"
    bench_dir.mkdir()
    lock_path = bench_dir / "full.lock"
    repo = JobRepository(tmp_path / "metadata.sqlite3")
    created = psutil.Process().create_time()
    repo.reserve_collector(lock_path, "probe-fail-tok", os.getpid(), created)

    monkeypatch.setattr(benchmark, "get_benchmark_provenance", lambda: {
        "code": {"revision": "a" * 40, "dirty": False, "tracked_diff_sha256": "b" * 64},
        "lock_sha256": "c" * 64,
        "untracked_files": [],
        "untracked_files_digest": "d" * 64,
    })
    bc_df = pd.DataFrame({"x": [0.1, 0.2, 0.3, 0.4], "target": [0, 1, 0, 1]})
    h_df = pd.DataFrame({"x": [0.1, 0.2, 0.3, 0.4], "MedHouseVal": [1.0, 2.0, 3.0, 4.0]})
    monkeypatch.setattr(sk_datasets, "load_breast_cancer", lambda **_k: SimpleNamespace(frame=bc_df))
    monkeypatch.setattr(sk_datasets, "fetch_california_housing", lambda **_k: SimpleNamespace(frame=h_df))
    monkeypatch.setattr(benchmark, "settle_system", lambda **_k: {
        "settled": True, "confounded": False, "settle_seconds": 0.01,
        "continuous_quiescent_seconds": 30.0, "system_cpu_at_start": 5.0,
        "target_cpu_percent": 20.0, "required_continuous_seconds": 30.0,
    })

    orig_idle = benchmark.ApiProbeServer.measure_idle_baseline

    def idle_then_fail_probes(self, num_probes=10, cadence_seconds=0.5):
        baseline = orig_idle(self, num_probes=2, cadence_seconds=0.05)

        class FailingClient:
            def get(self, endpoint):
                return SimpleNamespace(status_code=503)

            def close(self):
                pass

        self._client.close()
        self._client = FailingClient()
        return baseline

    monkeypatch.setattr(benchmark.ApiProbeServer, "measure_idle_baseline", idle_then_fail_probes)

    orig_launch = benchmark.launch_guarded_child
    stub_worker = (
        "import json, sys, time; from pathlib import Path; "
        "from scripts.benchmark import await_start_permit; "
        "await_start_permit(); time.sleep(0.2); "
        "workload, out_path = sys.argv[1], Path(sys.argv[2]); "
        "out_path.write_text(json.dumps({'workload': workload, 'threads': 2, 'repetition': 0, "
        "'wall_seconds': 0.2, 'import_seconds': 0.01, 'warmup_seconds': 0.01, "
        "'holdout_untouched': True, 'complete': True}), encoding='utf-8')"
    )

    def stub_launch(cmd, lp, cp, active, ctx, **kwargs):
        workload = cmd[cmd.index("--workload") + 1]
        out_file = cmd[cmd.index("--output-file") + 1]
        return orig_launch([sys.executable, "-c", stub_worker, workload, out_file], lp, cp, active, ctx, **kwargs)

    monkeypatch.setattr(benchmark, "launch_guarded_child", stub_launch)

    try:
        report = benchmark.run_full_benchmark([2], 1, bench_dir, authorized=True)
        assert len(report["trials"]) == 3
        for tr in report["trials"]:
            assert tr["probe_summary"]["failed_probes"] >= 1
            assert tr["probe_summary"]["is_valid"] is False
            assert tr["evidence_complete"] is False
            assert tr["eligibility"]["is_eligible"] is False
    finally:
        repo.release_collector(lock_path, "probe-fail-tok", os.getpid(), created)


def test_mlp_worker_counts_actual_optimizer_steps_not_batch_count(tmp_path, monkeypatch):
    import argparse
    from sklearn.datasets import load_breast_cancer
    import ml.training.mlp_loop as mlp_loop
    from scripts.benchmark import run_worker
    from scripts.benchmark_policy import audit_work_equivalence

    bc = load_breast_cancer(as_frame=True)
    bc.frame.to_csv(tmp_path / "bc.csv", index=False)

    real_step_calls = [0]
    orig_create = mlp_loop.create_optimizer

    def spy_create(*args, **kwargs):
        opt = orig_create(*args, **kwargs)
        orig_step = opt.step

        def spied_step(*s_args, **s_kwargs):
            real_step_calls[0] += 1
            return orig_step(*s_args, **s_kwargs)

        opt.step = spied_step
        return opt

    monkeypatch.setattr(mlp_loop, "create_optimizer", spy_create)
    base_out = tmp_path / "base_mlp.json"
    run_worker(argparse.Namespace(
        workload="BC-small-MLP", threads=[2], repetition=0,
        scratch_dir=str(tmp_path), output_file=str(base_out), model_seed=42, split_seed=42,
    ))
    base_data = json.loads(base_out.read_text(encoding="utf-8"))
    assert base_data["optimizer_steps"] == real_step_calls[0]
    assert base_data["optimizer_steps"] == base_data["epochs_trained"] * base_data["batches_per_epoch"]

    orig_train_mlp = mlp_loop.train_mlp

    def train_with_skipped_step(model, train_loader, val_loader=None, *, optimizer=None, **kwargs):
        skipped = [False]
        real_step = optimizer.step

        def skip_once(*s_args, **s_kwargs):
            if not skipped[0]:
                skipped[0] = True
                return None
            return real_step(*s_args, **s_kwargs)

        optimizer.step = skip_once
        return orig_train_mlp(model, train_loader, val_loader, optimizer=optimizer, **kwargs)

    monkeypatch.setattr(mlp_loop, "create_optimizer", orig_create)
    monkeypatch.setattr(mlp_loop, "train_mlp", train_with_skipped_step)
    mutated_out = tmp_path / "mutated_mlp.json"
    run_worker(argparse.Namespace(
        workload="BC-small-MLP", threads=[2], repetition=1,
        scratch_dir=str(tmp_path), output_file=str(mutated_out), model_seed=42, split_seed=42,
    ))
    mutated_data = json.loads(mutated_out.read_text(encoding="utf-8"))
    assert mutated_data["optimizer_steps"] == mutated_data["epochs_trained"] * mutated_data["batches_per_epoch"] - 1

    audit = audit_work_equivalence([
        {**base_data, "status": "completed"},
        {**mutated_data, "status": "completed"},
    ])
    assert audit["passed"] is False
    assert any("optimizer steps" in d.lower() for d in audit["discrepancies"])


def test_full_cli_keeps_lock_when_collector_raises(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import benchmark, profile_hardware

    monkeypatch.setattr(sys, "argv", ["benchmark", "--stage", "full", "--authorized-full-batch"])
    monkeypatch.setattr(benchmark, "load_settings", lambda: SimpleNamespace(app_home=tmp_path))
    monkeypatch.setattr(profile_hardware, "build_inventory", lambda _root: {})
    monkeypatch.setattr(profile_hardware, "_probe", lambda *_args: {"status": "observed", "value": ""})
    calls = []
    def failed_collector(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("child termination unverified")
    monkeypatch.setattr(benchmark, "run_full_benchmark", failed_collector)
    with pytest.raises(RuntimeError, match="child termination unverified"):
        benchmark.main()
    assert (tmp_path / "benchmarks" / "full.lock").is_file()
    with pytest.raises(SystemExit):
        benchmark.main()
    assert calls == [True]


def test_full_cli_guard_rejection_does_not_leave_lock(tmp_path, monkeypatch):
    import sqlite3
    from types import SimpleNamespace
    from scripts import benchmark, profile_hardware
    monkeypatch.setattr(sys, "argv", ["benchmark", "--stage", "full"])
    monkeypatch.setattr(benchmark, "load_settings", lambda: SimpleNamespace(app_home=tmp_path))
    monkeypatch.setattr(profile_hardware, "build_inventory", lambda _root: {})
    monkeypatch.setattr(profile_hardware, "_probe", lambda *_args: {"status": "observed", "value": ""})
    with pytest.raises(benchmark.FullCollectorGuardError, match="authorization"):
        benchmark.main()
    assert not (tmp_path / "benchmarks" / "full.lock").exists()
    with sqlite3.connect(tmp_path / "metadata.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM collector_admission").fetchone()[0] == 0


def test_full_cli_setup_failure_does_not_leave_lock(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import benchmark, profile_hardware
    monkeypatch.setattr(sys, "argv", ["benchmark", "--stage", "full"])
    monkeypatch.setattr(benchmark, "load_settings", lambda: SimpleNamespace(app_home=tmp_path))
    def fail(_root):
        raise RuntimeError("setup failed")
    monkeypatch.setattr(profile_hardware, "build_inventory", fail)
    with pytest.raises(RuntimeError, match="setup failed"):
        benchmark.main()
    assert not (tmp_path / "benchmarks" / "full.lock").exists()


@pytest.mark.parametrize("state", ["live", "identity_changed", "access_denied", "unknown_descendants"])
def test_restart_refuses_existing_lock_without_guessing_child_state(tmp_path, monkeypatch, state):
    from types import SimpleNamespace
    from scripts import benchmark
    root = tmp_path / "benchmarks"
    root.mkdir()
    lock = root / "full.lock"
    lock.write_text(json.dumps({"pid": 123, "process_created": 1.0, "fixture_state": state}))
    monkeypatch.setattr(sys, "argv", ["benchmark", "--stage", "full"])
    monkeypatch.setattr(benchmark, "load_settings", lambda: SimpleNamespace(app_home=tmp_path))
    launches = []
    monkeypatch.setattr(benchmark, "run_full_benchmark", lambda *a, **k: launches.append(True))
    monkeypatch.setattr(benchmark.psutil, "Process", lambda *a, **k: pytest.fail("restart must not guess process identity"))
    with pytest.raises(SystemExit):
        benchmark.main()
    assert lock.exists() and launches == []


def test_handshake_child_requires_permit_before_work(tmp_path):
    marker = tmp_path / "started"
    code = ("import sys; from pathlib import Path; "
            "from scripts.benchmark import await_start_permit; "
            "await_start_permit(); Path(sys.argv[1]).write_text('started')")
    proc = subprocess.Popen([sys.executable, "-c", code, str(marker)], stdin=subprocess.PIPE)
    try:
        time.sleep(0.15)
        assert not marker.exists()
        proc.stdin.close()
        assert proc.wait(timeout=10) != 0
        assert not marker.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    proc = subprocess.Popen([sys.executable, "-c", code, str(marker)], stdin=subprocess.PIPE)
    try:
        proc.stdin.write(b"MODELARENA_START_V1\n")
        proc.stdin.close()
        assert proc.wait(timeout=10) == 0
        assert marker.read_text() == "started"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_handshake_records_child_before_permit(tmp_path, monkeypatch):
    import psutil
    from scripts import benchmark
    marker, checkpoint, lock = (tmp_path / name for name in ("marker", "checkpoint.json", "full.lock"))
    lock.write_text(json.dumps({"pid": os.getpid(), "process_created": psutil.Process().create_time()}))
    code = ("import sys; from pathlib import Path; "
            "from scripts.benchmark import await_start_permit; "
            "await_start_permit(); Path(sys.argv[1]).write_text('started')")
    save = benchmark.save_benchmark_checkpoint
    def save_checked(path, state):
        assert not marker.exists()
        assert state["active_trial"]["complete"] is False
        assert state["active_trial"]["child_create_time"] > 0
        save(path, state)
    monkeypatch.setattr(benchmark, "save_benchmark_checkpoint", save_checked)
    proc = benchmark.launch_guarded_child([sys.executable, "-c", code, str(marker)],
                                          lock, checkpoint, {"trial_index": 1}, {})
    try:
        assert proc.wait(timeout=10) == 0
        assert marker.read_text() == "started"
        assert json.loads(checkpoint.read_text())["active_trial"]["child_pid"] == proc.pid
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_handshake_checkpoint_failure_reaps_waiting_child(tmp_path, monkeypatch):
    import psutil
    from scripts import benchmark
    marker, checkpoint, lock = (tmp_path / name for name in ("marker", "checkpoint.json", "full.lock"))
    lock.write_text(json.dumps({"pid": os.getpid(), "process_created": psutil.Process().create_time()}))
    code = ("import sys; from pathlib import Path; "
            "from scripts.benchmark import await_start_permit; "
            "await_start_permit(); Path(sys.argv[1]).write_text('started')")
    children = []
    original_popen = subprocess.Popen
    def spawn(*args, **kwargs):
        child = original_popen(*args, **kwargs)
        children.append(child)
        return child
    def fail(*args, **kwargs):
        raise OSError("disk failed")
    monkeypatch.setattr(benchmark.subprocess, "Popen", spawn)
    monkeypatch.setattr(benchmark, "save_benchmark_checkpoint", fail)
    with pytest.raises(OSError, match="disk failed"):
        benchmark.launch_guarded_child([sys.executable, "-c", code, str(marker)], lock, checkpoint, {}, {})
    assert len(children) == 1 and children[0].poll() is not None
    assert not marker.exists()


def test_handshake_rejects_wrong_lock_owner_before_spawning(tmp_path, monkeypatch):
    from scripts import benchmark
    lock = tmp_path / "full.lock"
    lock.write_text(json.dumps({"pid": os.getpid(), "process_created": 1.0}))
    spawned = []
    monkeypatch.setattr(benchmark.subprocess, "Popen", lambda *a, **k: spawned.append(True))
    with pytest.raises(RuntimeError, match="lock ownership"):
        benchmark.launch_guarded_child([sys.executable], lock, tmp_path / "checkpoint.json", {}, {})
    assert not spawned


@pytest.mark.parametrize("after_checkpoint", [False, True])
def test_parent_death_before_permit_never_starts_work(tmp_path, after_checkpoint):
    import psutil
    marker = tmp_path / "started"
    checkpoint = tmp_path / "checkpoint.json"
    lock = tmp_path / "full.lock"
    identity = tmp_path / "identity.json"
    script = r'''
import json, os, sys
from pathlib import Path
import psutil
from scripts import benchmark
marker, checkpoint, lock, identity = map(Path, sys.argv[1:5])
lock.write_text(json.dumps({"pid": os.getpid(), "process_created": psutil.Process().create_time()}))
real_save = benchmark.save_benchmark_checkpoint
def crash(path, state):
    identity.write_text(json.dumps(state["active_trial"]))
    if sys.argv[5] == "yes":
        real_save(path, state)
    os._exit(73)
benchmark.save_benchmark_checkpoint = crash
code = "import sys; from pathlib import Path; from scripts.benchmark import await_start_permit; await_start_permit(); Path(sys.argv[1]).write_text('started')"
benchmark.launch_guarded_child([sys.executable, "-c", code, str(marker)], lock, checkpoint, {}, {})
'''
    parent = subprocess.Popen([sys.executable, "-c", script, str(marker), str(checkpoint), str(lock),
                               str(identity), "yes" if after_checkpoint else "no"])
    child = None
    try:
        assert parent.wait(timeout=15) == 73
        record = json.loads(identity.read_text())
        if after_checkpoint:
            saved = json.loads(checkpoint.read_text())
            assert saved["active_trial"]["complete"] is False
            assert saved["active_trial"]["child_pid"] == record["child_pid"]
        try:
            child = psutil.Process(record["child_pid"])
            assert child.create_time() == record["child_create_time"]
            child.wait(timeout=15)
        except psutil.NoSuchProcess:
            pass
        assert not marker.exists()
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if child is not None:
            try:
                if child.is_running() and child.create_time() == record["child_create_time"]:
                    child.kill()
                    child.wait(timeout=5)
            except psutil.NoSuchProcess:
                pass


def test_parent_death_after_permit_blocks_concurrent_restarts(tmp_path):
    import psutil
    marker, checkpoint = tmp_path / "started", tmp_path / "benchmarks" / "active.json"
    script = r'''
import sys, time
from pathlib import Path
from types import SimpleNamespace
from scripts import benchmark, profile_hardware
root, marker = map(Path, sys.argv[1:3])
benchmark.load_settings = lambda: SimpleNamespace(app_home=root)
profile_hardware.build_inventory = lambda *_: {}
profile_hardware._probe = lambda *_: {"status": "observed", "value": ""}
def synthetic(*args, **kwargs):
    code = "import sys,time; from pathlib import Path; from scripts.benchmark import await_start_permit; await_start_permit(); Path(sys.argv[1]).write_text('started'); time.sleep(30)"
    proc = benchmark.launch_guarded_child([sys.executable, "-c", code, str(marker)], root / "benchmarks" / "full.lock", root / "benchmarks" / "active.json", {}, {})
    proc.wait()
    raise RuntimeError("synthetic done")
benchmark.run_full_benchmark = synthetic
sys.argv = ["benchmark", "--stage", "full", "--authorized-full-batch"]
benchmark.main()
'''
    cmd = [sys.executable, "-c", script, str(tmp_path), str(marker)]
    parent = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    child = None
    record = {}
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and not marker.exists() and parent.poll() is None:
            time.sleep(0.05)
        assert marker.exists()
        record = json.loads(checkpoint.read_text())["active_trial"]
        child = psutil.Process(record["child_pid"])
        assert child.create_time() == record["child_create_time"]
        parent.kill()
        parent.wait(timeout=5)
        attempts = [subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for _ in range(2)]
        assert all(attempt.wait(timeout=10) != 0 for attempt in attempts)
        assert (tmp_path / "benchmarks" / "full.lock").exists()
        assert json.loads(checkpoint.read_text())["active_trial"]["complete"] is False
        assert child.is_running()
        assert child.create_time() == record["child_create_time"]
        child.kill()
        child.wait(timeout=10)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if child is not None:
            try:
                if child.is_running() and child.create_time() == record["child_create_time"]:
                    child.kill()
                    child.wait(timeout=5)
            except psutil.NoSuchProcess:
                pass


def test_untracked_python_provenance_includes_nested_files_and_fails_closed(tmp_path, monkeypatch):
    from scripts import benchmark
    root = tmp_path / 'repo'
    root.mkdir()
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    (root / 'nested').mkdir()
    policy = root / 'nested' / 'policy.py'
    policy.write_text('VALUE = 1\n', encoding='utf-8')
    monkeypatch.setattr(benchmark, '_benchmark_repo_root', lambda: root)
    first = benchmark.get_benchmark_provenance()
    assert any(path == 'nested/policy.py' for path, _ in first['untracked_files'])
    policy.write_text('VALUE = 2\n', encoding='utf-8')
    assert benchmark.get_benchmark_provenance()['untracked_files_digest'] != first['untracked_files_digest']
    monkeypatch.setattr(benchmark.subprocess, 'run', lambda *a, **k: (_ for _ in ()).throw(OSError('git unavailable')))
    with pytest.raises(RuntimeError, match='untracked'):
        benchmark.get_benchmark_provenance()


def test_probe_summary_rejects_missing_failed_or_slow_requests():
    from scripts.benchmark import summarize_probe_latencies
    summary = summarize_probe_latencies([10.0], [20.0], failed_probes=1)
    assert summary['failed_probes'] == 1
    assert summary['is_valid'] is False
    assert summarize_probe_latencies([10.0], [20.0])['is_valid'] is True
    assert summarize_probe_latencies([2100.0], [20.0])['is_valid'] is False
    assert summarize_probe_latencies([], [20.0])['is_valid'] is False


def test_child_result_requires_complete_valid_payload():
    from scripts.benchmark import classify_child_result
    assert classify_child_result(0, {'complete': True, 'wall_seconds': 1.2}) == 'completed'
    assert classify_child_result(0, {'complete': False, 'wall_seconds': 1.2}) == 'incomplete'
    assert classify_child_result(0, None) == 'crashed'
    assert classify_child_result(1, {'complete': True, 'wall_seconds': 1.2}) == 'crashed'
    assert classify_child_result(0, {'complete': True, 'wall_seconds': float('nan')}) == 'incomplete'


def test_benchmark_checkpoint_persistence_and_serialization(tmp_path):
    from scripts.benchmark import save_benchmark_checkpoint, sanitize_for_json

    state = {
        "status": "interrupted",
        "trials": [
            {
                "trial_index": 1,
                "status": "memory_breach",
                "complete": False,
                "wall_seconds": float("nan"),
                "peak_rss_bytes": 4500000000,
                "breach_sample": {"rss_bytes": 4500000000, "system_available_bytes": 2000000000},
            }
        ]
    }
    sanitized = sanitize_for_json(state)
    assert sanitized["trials"][0]["wall_seconds"] is None

    ckpt_path = tmp_path / "checkpoint.json"
    save_benchmark_checkpoint(ckpt_path, state)
    assert ckpt_path.exists()
    loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert loaded["status"] == "interrupted"
    assert loaded["trials"][0]["status"] == "memory_breach"
    assert loaded["trials"][0]["complete"] is False
    assert loaded["trials"][0]["wall_seconds"] is None
    assert loaded["trials"][0]["breach_sample"]["rss_bytes"] == 4500000000


def test_classify_child_outcome_and_failure_retention():
    from scripts.benchmark import classify_child_outcome

    # Normal success
    status, reason = classify_child_outcome(0, {"complete": True, "wall_seconds": 2.5})
    assert status == "completed"
    assert reason is None

    # Timeout
    status, reason = classify_child_outcome(-9, None, timed_out=True)
    assert status == "timeout"
    assert "timeout" in reason.lower()

    # Memory breach
    status, reason = classify_child_outcome(-15, None, memory_breached=True)
    assert status == "memory_breach"
    assert "rss" in reason.lower() or "memory" in reason.lower()

    # Process crash
    status, reason = classify_child_outcome(1, None)
    assert status == "crashed"
    assert "crash" in reason.lower() or "code 1" in reason.lower()

    # Incomplete payload
    status, reason = classify_child_outcome(0, {"complete": False, "wall_seconds": 1.0})
    assert status == "incomplete"
    assert "incomplete" in reason.lower()


def test_get_benchmark_environment():
    from scripts.benchmark import get_benchmark_environment

    env = get_benchmark_environment()
    assert "cpu_logical_cores" in env
    assert "total_ram_bytes" in env
    assert "initial_available_ram_bytes" in env
    assert "ac_power_connected" in env
    assert env["cpu_logical_cores"] >= 1
    assert env["total_ram_bytes"] > 0


def test_benchmark_provenance_rejects_missing_tracked_identity(monkeypatch):
    from ml.tracking import manifest
    from scripts.benchmark import get_benchmark_provenance
    monkeypatch.setattr(manifest, "execution_provenance", lambda: {
        "code": {"revision": "unversioned", "dirty": None, "tracked_diff_sha256": None},
        "lock_sha256": None,
    })
    with pytest.raises(RuntimeError, match="provenance"):
        get_benchmark_provenance()


def test_summarize_probe_latencies_rejects_missed_slots():
    from scripts.benchmark import summarize_probe_latencies

    summary = summarize_probe_latencies([10.0, 12.0], [20.0, 22.0], missed_slots=1)
    assert summary["missed_slots"] == 1
    assert summary["is_valid"] is False


def test_probe_and_sampler_threads_are_independent():
    import threading
    import psutil
    from scripts.benchmark import ProbeMonitorThread, ResourceSamplerThread

    samples: list[dict[str, Any]] = []
    stop_event = threading.Event()

    # Resource sampler should collect samples every 0.05s in test
    sampler = ResourceSamplerThread(
        proc=psutil.Process(),
        samples=samples,
        stop_event=stop_event,
        interval_seconds=0.05,
    )
    sampler.start()

    # Simulated slow client that takes 0.15s per probe
    class SlowClient:
        def get(self, endpoint):
            time.sleep(0.12)
            class Resp:
                status_code = 200
            return Resp()

    health_lats: list[float] = []
    job_lats: list[float] = []
    failed_counts = [0]
    missed_counts = [0]

    prober = ProbeMonitorThread(
        client=SlowClient(),
        job_id="test-job",
        health_latencies=health_lats,
        job_status_latencies=job_lats,
        failed_probes=failed_counts,
        missed_slots=missed_counts,
        stop_event=stop_event,
        cadence_seconds=0.05,  # 0.05s slots but request takes 0.12s -> will miss slots!
    )
    prober.start()

    time.sleep(0.3)
    stop_event.set()
    sampler.join(timeout=2.0)
    prober.join(timeout=2.0)

    # Sampler collected multiple samples without being blocked by the slow probe!
    assert len(samples) >= 4
    # Prober detected missed slots because 0.12s requests exceeded 0.05s cadence!
    assert missed_counts[0] > 0


def test_probe_records_timeout_and_failed_response():
    import threading
    import httpx
    from scripts.benchmark import ProbeMonitorThread, summarize_probe_latencies

    stop = threading.Event()
    events = []
    class Client:
        def get(self, endpoint):
            if endpoint == "/health":
                raise httpx.ReadTimeout("slow")
            stop.set()
            return type("Response", (), {"status_code": 503})()
    failures, missed = [0], [0]
    thread = ProbeMonitorThread(Client(), "job", [], [], failures, missed, stop,
                                cadence_seconds=0.01, events=events)
    thread.start()
    thread.join(timeout=2)
    assert [e["outcome"] for e in events] == ["timeout", "http_error"]
    assert failures[0] == 2
    assert not summarize_probe_latencies([1.0], [1.0], failed_probes=failures[0])["is_valid"]


def test_collector_monitor_marks_probe_shutdown_timeout(tmp_path):
    import threading
    from scripts import benchmark
    release = threading.Event()
    stop = threading.Event()
    sampler = threading.Thread(target=lambda: stop.wait(2), daemon=True)
    probe = threading.Thread(target=lambda: release.wait(2), daemon=True)
    errors, failures, events = [], [0], []
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.15)"])
    try:
        next_trial_started = []
        with pytest.raises(RuntimeError, match="probe.*stop"):
            benchmark.monitor_trial_with_threads(
                proc, tmp_path / "active.json", {}, [], sampler, probe, stop,
                sampler_errors=errors, failed_probes=failures, probe_events=events,
                timeout_seconds=5, interval_seconds=0.02, join_timeout=0.05)
            next_trial_started.append(True)
        assert not next_trial_started and proc.poll() == 0
        assert failures == [1] and events[-1]["outcome"] == "shutdown_timeout"
        assert not benchmark.summarize_probe_latencies([1.0], [1.0], failed_probes=failures[0])["is_valid"]
    finally:
        release.set()
        if probe.ident is not None:
            probe.join(timeout=3)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_collector_monitor_sampler_failure_reaps_child(tmp_path):
    import threading
    from scripts import benchmark
    stop = threading.Event()
    errors, failures, events = [], [0], []
    def sampler_work():
        errors.append("sampler failed")
    sampler = threading.Thread(target=sampler_work, daemon=True)
    probe = threading.Thread(target=lambda: stop.wait(2), daemon=True)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        _, timed_out = benchmark.monitor_trial_with_threads(
            proc, tmp_path / "active.json", {}, [], sampler, probe, stop,
            sampler_errors=errors, failed_probes=failures, probe_events=events,
            timeout_seconds=5, interval_seconds=0.02, join_timeout=1)
        assert not timed_out and proc.poll() is not None
        assert errors == ["sampler failed"]
        assert json.loads((tmp_path / "active.json").read_text())["active_trial"]["complete"] is False
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_sampler_reports_access_failure(monkeypatch):
    import threading
    import psutil
    from scripts.benchmark import ResourceSamplerThread
    process = psutil.Process()
    monkeypatch.setattr(process, "is_running", lambda: (_ for _ in ()).throw(psutil.AccessDenied(process.pid)))
    failures = []
    sampler = ResourceSamplerThread(process, [], threading.Event(), errors=failures)
    sampler.start()
    sampler.join(timeout=2)
    assert failures


def test_sampler_failure_stops_active_child_and_preserves_checkpoint(tmp_path):
    from scripts.benchmark import monitor_trial_process
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    path = tmp_path / "checkpoint.json"
    try:
        monitor_trial_process(proc, path, {"status": "running", "complete": False}, [],
                              timeout_seconds=5, interval_seconds=0.02,
                              sampler_errors=["sampling failed"],
                              checkpoint_context={"sampler_errors": ["sampling failed"]})
        assert proc.poll() is not None
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["active_trial"]["complete"] is False
        assert saved["sampler_errors"] == ["sampling failed"]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_save_benchmark_checkpoint_uses_fsync(tmp_path, monkeypatch):
    import os
    from scripts.benchmark import save_benchmark_checkpoint

    fsync_called = [False]
    orig_fsync = os.fsync

    def mock_fsync(fd):
        fsync_called[0] = True
        return orig_fsync(fd)

    monkeypatch.setattr(os, "fsync", mock_fsync)
    ckpt = tmp_path / "ckpt.json"
    save_benchmark_checkpoint(ckpt, {"status": "in_progress", "trials": []})
    assert ckpt.exists()
    assert fsync_called[0] is True


def test_active_trial_checkpoint_survives_abrupt_parent_death(tmp_path):
    import json
    import psutil

    checkpoint = tmp_path / "active.json"
    script = """\
import subprocess, sys, threading
from pathlib import Path
from scripts.benchmark import monitor_trial_process, ResourceSamplerThread
p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
samples = []
ResourceSamplerThread(p, samples, threading.Event(), interval_seconds=0.05).start()
monitor_trial_process(p, Path(sys.argv[1]), {'trial_index': 1, 'status': 'running', 'complete': False}, samples, timeout_seconds=30, interval_seconds=0.05)
"""
    parent = subprocess.Popen([sys.executable, "-c", script, str(checkpoint)])
    child = None
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if checkpoint.exists():
                state = json.loads(checkpoint.read_text(encoding="utf-8"))
                if state.get("active_trial", {}).get("samples"):
                    child = psutil.Process(state["active_trial"]["child_pid"])
                    break
            time.sleep(0.05)
        assert child is not None
        parent.kill()
        parent.wait(timeout=5)
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        assert state["active_trial"]["status"] == "running"
        assert state["active_trial"]["complete"] is False
        assert state["active_trial"]["samples"]
        from scripts.benchmark import previous_child_stopped
        assert not previous_child_stopped(state["active_trial"])
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)
        if child is not None and child.is_running():
            child.kill()
            child.wait(timeout=5)


@pytest.mark.parametrize("breach", [False, True])
def test_monitor_trial_process_stops_and_reaps_timeout_or_breach(tmp_path, breach):
    from scripts.benchmark import classify_child_outcome, monitor_trial_process

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        ret, timed_out = monitor_trial_process(
            proc, tmp_path / "active.json", {"status": "running", "complete": False}, [],
            timeout_seconds=0.1, interval_seconds=0.02, memory_breached=[breach],
        )
        assert proc.poll() is not None
        status, _ = classify_child_outcome(ret, {"complete": True, "wall_seconds": 1},
                                           timed_out=timed_out, memory_breached=breach)
        assert status == ("memory_breach" if breach else "timeout")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_classify_child_outcome_cancelled_and_reasons():
    from scripts.benchmark import classify_child_outcome

    status, reason = classify_child_outcome(-15, None, cancelled=True)
    assert status == "cancelled"
    assert "cancelled" in reason.lower() or "interrupted" in reason.lower()


def test_reap_child_process_terminates_and_reaps():
    from scripts.benchmark import reap_child_process

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert proc.poll() is None
        ret = reap_child_process(proc, timeout=1.0)
        assert proc.poll() is not None
        assert ret is not None
    finally:
        if proc.poll() is None:
            proc.kill()


def test_reap_child_process_fails_closed_when_death_cannot_be_verified():
    from scripts.benchmark import reap_child_process

    class UnknownChild:
        def poll(self):
            return None

        def terminate(self):
            raise PermissionError("cannot terminate")

        def wait(self, timeout):
            raise subprocess.TimeoutExpired("child", timeout)

    with pytest.raises(RuntimeError, match="reap"):
        reap_child_process(UnknownChild())


def test_previous_child_identity_requires_proven_exit():
    import psutil
    from scripts.benchmark import previous_child_stopped

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        created = psutil.Process(proc.pid).create_time()
        assert not previous_child_stopped({"child_pid": proc.pid, "child_create_time": created})
        assert not previous_child_stopped({"child_pid": proc.pid})
        proc.terminate()
        proc.wait(timeout=5)
        assert not previous_child_stopped({"child_pid": proc.pid, "child_create_time": created})
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_absent_child_is_not_proof_that_descendant_exited(tmp_path):
    import psutil
    from scripts.benchmark import previous_child_stopped
    identity = tmp_path / "descendant.json"
    script = r'''
import json, subprocess, sys, time
from pathlib import Path
import psutil
p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
Path(sys.argv[1]).write_text(json.dumps({"pid": p.pid, "created": psutil.Process(p.pid).create_time()}))
time.sleep(0.5)
'''
    child = subprocess.Popen([sys.executable, "-c", script, str(identity)])
    descendant = None
    record = {}
    try:
        created = psutil.Process(child.pid).create_time()
        assert child.wait(timeout=10) == 0
        record = json.loads(identity.read_text())
        descendant = psutil.Process(record["pid"])
        assert descendant.create_time() == record["created"] and descendant.is_running()
        assert not previous_child_stopped({"child_pid": child.pid, "child_create_time": created})
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        if descendant is not None:
            try:
                if descendant.is_running() and descendant.create_time() == record["created"]:
                    descendant.kill()
                    descendant.wait(timeout=5)
            except psutil.NoSuchProcess:
                pass


def test_previous_child_identity_fails_closed_on_access_denied(monkeypatch):
    import psutil
    from scripts.benchmark import previous_child_stopped
    monkeypatch.setattr(psutil, "Process", lambda pid: (_ for _ in ()).throw(psutil.AccessDenied(pid)))
    assert not previous_child_stopped({"child_pid": 123, "child_create_time": 1.0})


def test_monitor_trial_process_reaps_successful_child(tmp_path):
    from scripts.benchmark import monitor_trial_process
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.15)"])
    try:
        code, timed_out = monitor_trial_process(proc, tmp_path / "active.json", {}, [],
                                               timeout_seconds=5, interval_seconds=0.02)
        assert code == 0 and not timed_out and proc.poll() == 0
        assert json.loads((tmp_path / "active.json").read_text(encoding="utf-8"))["active_trial"]["complete"] is False
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_monitor_interrupt_reaps_child_and_checkpoints_cancelled(tmp_path, monkeypatch):
    from scripts import benchmark
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    checkpoint = tmp_path / "active.json"
    original = benchmark.save_benchmark_checkpoint
    calls = 0

    def interrupt_once(path, state):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt()
        original(path, state)

    monkeypatch.setattr(benchmark, "save_benchmark_checkpoint", interrupt_once)
    try:
        with pytest.raises(KeyboardInterrupt):
            benchmark.monitor_trial_process(proc, checkpoint, {"status": "running", "complete": False}, [],
                                            timeout_seconds=5, interval_seconds=0.02)
        assert proc.poll() is not None
        record = json.loads(checkpoint.read_text(encoding="utf-8"))["active_trial"]
        assert record["status"] == "cancelled" and record["complete"] is False
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_holdout_audit_blocks_slice_and_iter_access():
    from scripts.benchmark import _HoldoutAuditTuple

    holdout_set = {5, 12, 19}
    holdout_accessed: list[int] = []

    t = _HoldoutAuditTuple(range(20), holdout_set, holdout_accessed)
    # Non-holdout accesses succeed
    assert t[0] == 0
    assert t[1:4] == (1, 2, 3)

    # Positive int holdout access blocked
    with pytest.raises(AssertionError, match="row 5"):
        _ = t[5]
    assert 5 in holdout_accessed

    # Negative int holdout access blocked
    with pytest.raises(AssertionError, match="row 19"):
        _ = t[-1]
    assert 19 in holdout_accessed

    # Slice holdout access blocked
    with pytest.raises(AssertionError, match="slice"):
        _ = t[4:8]
    assert len(holdout_accessed) >= 3

    # Iteration holdout access blocked
    with pytest.raises(AssertionError, match="iteration"):
        list(t)
