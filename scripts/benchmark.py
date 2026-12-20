"""Resource benchmark runner and evidence collection for Day 2, Day 20, and Day 21.

Stages:
- initial: Day 2 parser/Dummy probe on Breast Cancer training partition.
- seeds: Day 20 fixed-fold 3-model-seed (42/43/44) sensitivity study.
- full: Day 21 full 27-trial serial benchmark matrix across T=2/4/6.
- worker: spawned child process running an isolated workload with strict pool limits.
"""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace as dc_replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import uuid

import psutil

from apps.api.settings import load_settings
from apps.api.workers.monitor import normalized_cpu_percent
from ml.contracts import ResourceLimits
from scripts.benchmark_policy import (
    audit_work_equivalence,
    compute_workload_metrics,
    evaluate_trial_eligibility,
    select_memory_budget,
    select_thread_configuration,
    validate_desktop_observation,
)


class ResourceRecorder:
    """Monotonic wall time with start/end and 0.5-second process samples."""

    def __init__(self) -> None:
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._samples: list[dict[str, float | int]] = []
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None

    def _capture(self) -> None:
        cpu = self._process.cpu_times()
        self._samples.append({
            "elapsed_seconds": time.perf_counter() - self._started,
            "rss_bytes": self._process.memory_info().rss,
            "process_cpu_seconds": cpu.user + cpu.system,
            "available_bytes": psutil.virtual_memory().available,
        })

    def _sample_loop(self) -> None:
        try:
            while not self._stop.wait(0.5):
                self._capture()
        except Exception as error:
            self._error = error

    def __enter__(self) -> "ResourceRecorder":
        if self._thread is not None:
            raise RuntimeError("A recorder cannot be reused")
        self._started = time.perf_counter()
        self._capture()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stop.set()
        assert self._thread is not None
        self._thread.join()
        self._capture()
        if self._error is not None and exc_type is None:
            raise RuntimeError("Resource sampling failed") from self._error

    def summary(self) -> dict[str, object]:
        if not self._stop.is_set() or len(self._samples) < 2:
            raise RuntimeError("Recorder has not finished")
        first, last = self._samples[0], self._samples[-1]
        wall = last["elapsed_seconds"] - first["elapsed_seconds"]
        cpu = max(0.0, last["process_cpu_seconds"] - first["process_cpu_seconds"])
        return {
            "wall_seconds": wall,
            "cpu_seconds": cpu,
            "normalized_cpu_percent": normalized_cpu_percent(cpu, wall, psutil.cpu_count() or 1),
            "logical_cores": psutil.cpu_count() or 1,
            "peak_rss_bytes": max(item["rss_bytes"] for item in self._samples),
            "minimum_available_bytes": min(item["available_bytes"] for item in self._samples),
            "sample_interval_seconds": 0.5,
            "peak_note": "Sampled current-process RSS; transient peaks and descendants may be missed.",
            "samples": list(self._samples),
        }


@dataclass(frozen=True, slots=True)
class TrialConfig:
    limits: ResourceLimits = field(default_factory=ResourceLimits)
    split_seed: int = 42
    model_seed: int = 42

    def to_manifest(self) -> dict[str, object]:
        return {
            "schema_version": 1, "scope": "initial_probe_only",
            "split_seed": self.split_seed, "model_seed": self.model_seed,
            "resource_limits": asdict(self.limits),
            "workload": "Breast Cancer training-only CSV parse and serial five-fold DummyClassifier",
            "dummy_parameters": {"strategy": "most_frequent", "random_state": self.model_seed},
            "primary_metric": "f1", "cv_folds": 5, "holdout_fraction": 0.2,
            "resource_policy_status": "provisional; no final thread or RSS cap selection",
            "enforcement": "thread pools bounded; RSS/time termination deferred to worker integration",
        }


def _index_hash(indices) -> str:
    payload = json.dumps([int(index) for index in indices], separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def run_initial_probe(config: TrialConfig, scratch_parent: Path, *, admission_context=None, work_body=None):
    if admission_context is not None:
        from apps.api.workers.admission_context import require_context
        require_context(admission_context, role="initial")
        return admission_context.run_self(work_body or (lambda: _run_initial_probe_body(config, scratch_parent)))
    return _run_initial_probe_body(config, scratch_parent)


def run_seed_study(config: TrialConfig, scratch_parent: Path, *, admission_context=None, work_body=None):
    if admission_context is not None:
        from apps.api.workers.admission_context import require_context
        require_context(admission_context, role="seeds")
        return admission_context.run_self(work_body or (lambda: _run_seed_study_body(config, scratch_parent)))
    return _run_seed_study_body(config, scratch_parent)


def _run_initial_probe_body(config: TrialConfig, scratch_parent: Path) -> dict[str, object]:
    import numpy as np
    """Use bundled data; only reserved-training rows enter parsing or CV."""
    recorder = ResourceRecorder()
    with recorder:
        import pandas as pd
        from sklearn.datasets import load_breast_cancer
        from sklearn.dummy import DummyClassifier
        from sklearn.metrics import f1_score
        from sklearn.model_selection import StratifiedKFold, train_test_split
        from threadpoolctl import threadpool_info, threadpool_limits

        from ml.data.csv_io import validate_csv

        with (
            threadpool_limits(limits=config.limits.compute_threads, user_api="blas"),
            threadpool_limits(limits=1, user_api="openmp"),
        ):
            source = load_breast_cancer()
            train_ids, reserved_ids = train_test_split(
                np.arange(len(source.target)), test_size=0.2,
                random_state=config.split_seed, stratify=source.target,
            )
            reserved_count = len(reserved_ids)
            del reserved_ids
            x, y = source.data[train_ids].copy(), source.target[train_ids].copy()
            del source
            with tempfile.TemporaryDirectory(prefix="initial-probe-", dir=scratch_parent) as folder:
                path = Path(folder) / "training.csv"
                frame = pd.DataFrame(x)
                frame["target"] = y
                frame.to_csv(path, index=False, lineterminator="\n")
                started = time.perf_counter()
                parsed = validate_csv(path, config.limits, expected_root=Path(folder))
                parser_seconds = time.perf_counter() - started
                matrix = np.asarray(parsed.rows, dtype=np.float64)
                x, y = matrix[:, :-1], matrix[:, -1].astype(np.int64)
                folds = []
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.split_seed)
                for fit_ids, validation_ids in cv.split(x, y):
                    started = time.perf_counter()
                    model = DummyClassifier(strategy="most_frequent", random_state=config.model_seed)
                    model.fit(x[fit_ids], y[fit_ids])
                    prediction = model.predict(x[validation_ids])
                    folds.append({
                        "fit_rows": len(fit_ids), "validation_rows": len(validation_ids),
                        "fit_row_ids_sha256": _index_hash(train_ids[fit_ids]),
                        "validation_row_ids_sha256": _index_hash(train_ids[validation_ids]),
                        "f1": float(f1_score(y[validation_ids], prediction, zero_division=0)),
                        "wall_seconds": time.perf_counter() - started,
                    })
                parser = {"wall_seconds": parser_seconds, "row_count": parsed.row_count,
                          "byte_count": parsed.byte_count, "raw_sha256": parsed.raw_sha256,
                          "canonical_sha256": parsed.canonical_sha256,
                          "parse_policy_version": parsed.parse_policy_version}
            pools = threadpool_info()
    resources = recorder.summary()
    return {
        "schema_version": 1, "status": "completed",
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": config.to_manifest(), "parser": parser,
        "scratch_partition": {"training_rows": len(train_ids), "reserved_rows": reserved_count,
                              "training_row_ids_sha256": _index_hash(train_ids),
                              "holdout_scored": False,
                              "note": "Scratch probe only; production immutable split is scheduled for Day 4."},
        "dummy_cv": {"folds": folds, "f1_mean": float(np.mean([f["f1"] for f in folds]))},
        "resources": resources, "observed_threadpools": pools,
        "rss_soft_cap_exceeded": resources["peak_rss_bytes"] > config.limits.child_rss_bytes,
        "system_reserve_preserved_in_samples": resources["minimum_available_bytes"] >= config.limits.system_reserve_bytes,
        "performance_decision": "none; single initial probe, no comparative or responsiveness evidence",
    }


def _run_seed_study_body(config: TrialConfig, scratch_parent: Path) -> dict[str, object]:
    import numpy as np
    """Execute fixed-fold three-model-seed study (42/43/44) on both-task fixtures at provisional T=4."""
    recorder = ResourceRecorder()
    with recorder:
        import torch
        from threadpoolctl import threadpool_info, threadpool_limits

        from ml.contracts import (
            DatasetConfig,
            FeatureColumn,
            FeatureSchema,
            FeatureType,
            RunConfig,
            TaskType,
            TrainingContext,
        )
        from ml.data.csv_io import validate_csv
        from ml.data.splits import create_split, training_from_manifest
        from ml.data.validation import configure_dataset
        from ml.training.cv import evaluate_candidate

        orig_torch_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(config.limits.compute_threads)
            with (
                threadpool_limits(limits=config.limits.compute_threads, user_api="blas"),
                threadpool_limits(limits=1, user_api="openmp"),
            ):
                study_results: dict[str, dict[str, Any]] = {}
                seed_list = (42, 43, 44)
                split_seed = 42

                with tempfile.TemporaryDirectory(prefix="seed-study-", dir=scratch_parent) as folder:
                    scratch_dir = Path(folder)
                    tasks = (TaskType.BINARY_CLASSIFICATION, TaskType.REGRESSION)
                    for task in tasks:
                        task_key = task.value
                        study_results[task_key] = {}
                        rng = np.random.RandomState(split_seed)
                        row_count = 100
                        x_num = rng.uniform(-3.0, 3.0, size=row_count)
                        categories = [f"cat_{i % 4}" for i in range(row_count)]

                        if task == TaskType.BINARY_CLASSIFICATION:
                            logits = 0.8 * x_num - 0.3 * (x_num**2) + rng.uniform(-0.5, 0.5, size=row_count)
                            targets = ["yes" if val > 0.0 else "no" for val in logits]
                            dataset_cfg = DatasetConfig(
                                task=task,
                                target="target",
                                features=FeatureSchema((
                                    FeatureColumn("num_feat", FeatureType.NUMERIC),
                                    FeatureColumn("cat_feat", FeatureType.CATEGORICAL),
                                )),
                                positive_label="yes",
                            )
                        else:
                            targets = [float(2.5 * x - 0.5 * (x**2) + rng.normal(0, 0.2)) for x in x_num]
                            dataset_cfg = DatasetConfig(
                                task=task,
                                target="target",
                                features=FeatureSchema((
                                    FeatureColumn("num_feat", FeatureType.NUMERIC),
                                    FeatureColumn("cat_feat", FeatureType.CATEGORICAL),
                                )),
                            )

                        csv_path = scratch_dir / f"{task_key}.csv"
                        lines = ["num_feat,cat_feat,target"]
                        for x, cat, y in zip(x_num, categories, targets, strict=True):
                            lines.append(f"{x:.6f},{cat},{y}")
                        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

                        parsed = validate_csv(csv_path, config.limits, expected_root=scratch_dir)
                        split = create_split(parsed, dataset_cfg, RunConfig(split_seed=split_seed))
                        configured = configure_dataset(parsed, dataset_cfg)

                        class PoisonHoldout(tuple):
                            def __getitem__(self, index):
                                if index in split.holdout_row_ids:
                                    raise AssertionError("CV attempted forbidden holdout access")
                                return super().__getitem__(index)

                        guarded = dc_replace(
                            configured,
                            rows=PoisonHoldout(configured.rows),
                            targets=PoisonHoldout(configured.targets),
                        )
                        training = training_from_manifest(guarded, split)
                        context = TrainingContext(training, split)

                        families = ("random_forest", "mlp")
                        for family in families:
                            family_records: dict[str, Any] = {}
                            seed_means: dict[str, float] = {}

                            for model_seed in seed_list:
                                run_cfg = RunConfig(
                                    family=family,
                                    split_seed=split_seed,
                                    model_seed=model_seed,
                                    limits=config.limits,
                                )
                                candidate = evaluate_candidate(context, run_cfg)
                                if (not candidate.complete or not candidate.eligible
                                        or candidate.split_sha256 != split.manifest_sha256
                                        or candidate.run_config != run_cfg
                                        or candidate.expected_fold_indices != tuple(f.fold_index for f in split.folds)
                                        or any(actual.validation_row_ids != frozen.validation_row_ids
                                               for actual, frozen in zip(candidate.folds, split.folds, strict=True))):
                                    raise RuntimeError("Seed study candidate failed frozen split/config or fold coverage checks")

                                primary_val = next(
                                    s.mean for s in candidate.summary if s.name == candidate.primary_metric
                                )
                                primary_std = next(
                                    s.std for s in candidate.summary if s.name == candidate.primary_metric
                                )
                                seed_means[str(model_seed)] = float(primary_val)

                                fold_records = []
                                for fold in candidate.folds:
                                    metric_item = fold.metrics.get(candidate.primary_metric) if fold.metrics else None
                                    primary_fold_val = metric_item.value if metric_item else None
                                    fold_records.append({
                                        "fold_index": fold.fold_index,
                                        "validation_ids_sha256": hashlib.sha256(json.dumps(fold.validation_row_ids, separators=(",", ":")).encode("utf-8")).hexdigest(),
                                        "validation_rows": len(fold.validation_row_ids),
                                        candidate.primary_metric: float(primary_fold_val) if primary_fold_val is not None else None,
                                        "fit_seconds": fold.fit_seconds,
                                        "score_seconds": fold.score_seconds,
                                        "best_epoch": fold.best_epoch,
                                        "epochs_trained": fold.epochs_trained,
                                        "stop_reason": fold.stop_reason,
                                    })

                                family_records[str(model_seed)] = {
                                    "model_seed": model_seed,
                                    "split_sha256": candidate.split_sha256,
                                    "dataset_config_sha256": split.config_sha256,
                                    "run_config": asdict(run_cfg),
                                    "primary_metric": candidate.primary_metric,
                                    "mean": float(primary_val),
                                    "std": float(primary_std),
                                    "total_seconds": candidate.total_seconds,
                                    "folds": fold_records,
                                }

                            mean_vals = list(seed_means.values())
                            study_results[task_key][family] = {
                                "seeds": family_records,
                                "variation": {
                                    "mean_of_means": float(np.mean(mean_vals)),
                                    "std_of_means": float(np.std(mean_vals, ddof=0)),
                                    "min_mean": float(np.min(mean_vals)),
                                    "max_mean": float(np.max(mean_vals)),
                                    "spread": float(np.max(mean_vals) - np.min(mean_vals)),
                                },
                            }
                pools = threadpool_info()
        finally:
            torch.set_num_threads(orig_torch_threads)

    resources = recorder.summary()
    return {
        "schema_version": 1,
        "stage": "seeds",
        "status": "completed",
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "split_seed": split_seed,
            "model_seeds": list(seed_list),
            "threads": config.limits.compute_threads,
            "representative_classical": "random_forest",
            "representative_neural": "mlp",
            "tasks": ["binary_classification", "regression"],
        },
        "seed_interpretation": {
            "split_seed": split_seed,
            "split_seed_role": "Defines row partitioning into holdout and CV folds; held constant across all trials.",
            "model_seeds": list(seed_list),
            "model_seed_role": "Controls pseudo-random number generation within the estimator; evaluated on identical frozen folds.",
            "holdout_access": "Training view created using index-guarded rows and targets; CV receives no holdout values or path.",
            "timing_policy": "Timings excluded from deterministic metric tolerance checks; CPU execution time varies naturally.",
        },
        "study_results": study_results,
        "frozen_day_21_preparation": {
            "workloads": {
                "BC-classical": "Breast Cancer training partition, 5-fold CV for DummyClassifier, LogisticRegression, RandomForestClassifier and HistGradientBoostingClassifier.",
                "Housing-classical": "California Housing training partition, 5-fold CV for DummyRegressor, Ridge, RandomForestRegressor and HistGradientBoostingRegressor.",
                "BC-small-MLP": "One frozen outer-training fold of Breast Cancer, default 64/32 network, batch 32, Adam 1e-3, max 100 epochs, patience 10.",
            },
            "policy_assertions": {
                "thread_trials_model_seed": 42,
                "thread_trials_fixed_seed_rule": "Thread scaling trials across T=2, 4, 6 MUST use fixed model seed 42 to prevent confounding model seed variance with thread performance.",
                "deterministic_metric_tolerance": "abs=1e-6 or rel=1e-5 on identical environment, seeds, threads, and configs with timings excluded.",
                "timing_exclusion": "Wall and CPU execution timings are excluded from deterministic metric tolerance checks.",
                "provisional_thread_cap": config.limits.compute_threads,
                "provisional_rss_cap_bytes": 4 * 1024**3,
                "provisional_system_reserve_bytes": 4 * 1024**3,
                "day_21_execution_status": "unexecuted; frozen preparation only",
            },
        },
        "resources": resources,
        "observed_threadpools": pools,
        "rss_soft_cap_exceeded": resources["peak_rss_bytes"] > config.limits.child_rss_bytes,
        "system_reserve_preserved_in_samples": resources["minimum_available_bytes"] >= config.limits.system_reserve_bytes,
        "performance_decision": "none; educational seed study on fixed folds, Day 21 full matrix benchmarks remain unexecuted",
    }


class PredictionEvidence:
    """Hash every validation prediction before diagnostic display sampling."""

    def __init__(self) -> None:
        self.folds: list[dict[str, Any]] = []
        self.forest_jobs: list[int] = []

    def capture(self, index: int, points: tuple, parameters: dict[str, Any]) -> None:
        if "n_estimators" in parameters and "n_jobs" in parameters:
            # Execution width varies across T. Audit it separately from the model grid.
            parameters = parameters.copy()
            self.forest_jobs.append(parameters.pop("n_jobs"))
        payload = json.dumps([asdict(point) for point in points], sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.folds.append({"fold_index": index, "prediction_count": len(points),
                           "validation_row_ids_sha256": _index_hash([p.row_id for p in points]),
                           "predictions_digest": hashlib.sha256(payload).hexdigest(),
                           "hyperparameters": parameters})

    def digest(self) -> str:
        payload = json.dumps(self.folds, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _format_candidate_results(cand, eff_pools: list[dict[str, Any]], fam_wall: float,
                              evidence: PredictionEvidence) -> dict[str, Any]:
    summary_metrics = {s.name: {"mean": s.mean, "std": s.std, "reason": s.reason,
                                "valid_folds": s.valid_folds} for s in cand.summary}
    fold_results = [
        {
            "fold_index": f.fold_index,
            "status": f.status,
            "sample_count": f.metrics.sample_count if f.metrics else None,
            "fit_seconds": f.fit_seconds,
            "score_seconds": f.score_seconds,
            "metrics": {m.name: m.value for m in f.metrics.metrics} if f.metrics else None,
            "metric_reasons": {m.name: m.reason for m in f.metrics.metrics} if f.metrics else None,
        }
        for f in cand.folds
    ]
    return {
        "wall_seconds": fam_wall,
        "summary_metrics": summary_metrics,
        "fold_results": fold_results,
        "predictions_digest": evidence.digest() if evidence.folds else None,
        "prediction_folds": evidence.folds,
        **({"forest_n_jobs": evidence.forest_jobs} if evidence.forest_jobs else {}),
        "hyperparameters": evidence.folds[0]["hyperparameters"] if evidence.folds else None,
        "effective_threadpools": eff_pools,
        "complete": cand.complete,
    }


def summarize_probe_latencies(
    health_latencies: list[float],
    job_status_latencies: list[float],
    *,
    failed_probes: int = 0,
    missed_slots: int = 0,
) -> dict[str, Any]:
    """Summarize real probe latencies without synthesizing or treating missing as zero."""
    import numpy as np
    p95_health = float(np.percentile(health_latencies, 95)) if health_latencies else None
    max_health = float(max(health_latencies)) if health_latencies else None

    p95_job = float(np.percentile(job_status_latencies, 95)) if job_status_latencies else None
    max_job = float(max(job_status_latencies)) if job_status_latencies else None

    all_probes = list(health_latencies) + list(job_status_latencies)
    max_probe = float(max(all_probes)) if all_probes else None

    return {
        "p95_health_latency_ms": p95_health,
        "max_health_latency_ms": max_health,
        "p95_job_status_latency_ms": p95_job,
        "max_job_status_latency_ms": max_job,
        "max_probe_latency_ms": max_probe,
        "failed_probes": failed_probes,
        "missed_slots": missed_slots,
        "is_valid": (
            failed_probes == 0
            and missed_slots == 0
            and p95_health is not None
            and p95_job is not None
            and max_probe is not None
            and p95_health <= 250.0
            and p95_job <= 500.0
            and max_probe <= 2000.0
        ),
        "health_samples_count": len(health_latencies),
        "job_status_samples_count": len(job_status_latencies),
    }


class ResourceSamplerThread(threading.Thread):
    """Samples process resource usage every interval_seconds without delaying or blocking."""

    def __init__(
        self,
        proc: Any,
        samples: list[dict[str, Any]],
        stop_event: threading.Event,
        *,
        interval_seconds: float = 0.5,
        parent_proc: Any = None,
        memory_breached: list[bool] | None = None,
        breach_sample: list[dict[str, Any] | None] | None = None,
        rss_soft_cap_bytes: int = 4 * 1024 * 1024 * 1024,
        on_breach: Any = None,
        errors: list[str] | None = None,
    ) -> None:
        super().__init__(daemon=True)
        self.proc = proc
        self.samples = samples
        self.stop_event = stop_event
        self.interval_seconds = interval_seconds
        self.parent_proc = parent_proc or psutil.Process()
        self.memory_breached = memory_breached
        self.breach_sample = breach_sample
        self.rss_soft_cap_bytes = rss_soft_cap_bytes
        self.on_breach = on_breach
        self.errors = errors if errors is not None else []

    def run(self) -> None:
        if isinstance(self.proc, subprocess.Popen):
            try:
                proc_ps = psutil.Process(self.proc.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
                self.errors.append(f"Sampler could not open child: {type(exc).__name__}")
                return
        elif isinstance(self.proc, psutil.Process):
            proc_ps = self.proc
        else:
            try:
                proc_ps = psutil.Process(getattr(self.proc, "pid", None))
            except Exception as exc:
                self.errors.append(f"Sampler could not open process: {type(exc).__name__}")
                return

        while not self.stop_event.is_set():
            try:
                if not proc_ps.is_running():
                    break
                procs = [proc_ps]
                try:
                    procs.extend(proc_ps.children(recursive=True))
                except psutil.AccessDenied:
                    raise
                except psutil.NoSuchProcess:
                    break

                rss = 0
                c_user_sys = 0.0
                for p in procs:
                    try:
                        rss += p.memory_info().rss
                        ct = p.cpu_times()
                        c_user_sys += ct.user + ct.system
                    except psutil.AccessDenied:
                        raise
                    except psutil.NoSuchProcess:
                        pass

                avail = psutil.virtual_memory().available
                sys_cpu = psutil.cpu_percent(interval=None)
                try:
                    parent_rss = self.parent_proc.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
                    self.errors.append(f"Sampler cannot read parent RSS: {type(exc).__name__}")
                    break

                cur_sample = {
                    "rss_bytes": rss,
                    "cpu_seconds": c_user_sys,
                    "available_bytes": avail,
                    "system_cpu_percent": sys_cpu,
                    "parent_api_rss_bytes": parent_rss,
                }
                self.samples.append(cur_sample)

                if rss > self.rss_soft_cap_bytes:
                    if self.memory_breached is not None:
                        self.memory_breached[0] = True
                    if self.breach_sample is not None:
                        self.breach_sample[0] = cur_sample
                    if callable(self.on_breach):
                        self.on_breach()
                    else:
                        try:
                            if hasattr(self.proc, "terminate"):
                                self.proc.terminate()
                        except (OSError, psutil.NoSuchProcess):
                            pass
                    break

            except psutil.AccessDenied as exc:
                self.errors.append(f"Sampler access failure: {type(exc).__name__}")
                break
            except psutil.NoSuchProcess:
                break
            except Exception as exc:
                self.errors.append(f"Sampler failure: {type(exc).__name__}")
                break

            if self.stop_event.wait(self.interval_seconds):
                break


class ProbeMonitorThread(threading.Thread):
    """Monitors API health and job status at a fixed cadence using monotonic deadlines."""

    def __init__(
        self,
        client: Any,
        job_id: str | None,
        health_latencies: list[float],
        job_status_latencies: list[float],
        failed_probes: list[int],
        missed_slots: list[int],
        stop_event: threading.Event,
        *,
        cadence_seconds: float = 0.5,
        events: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(daemon=True)
        self.client = client
        self.job_id = job_id
        self.health_latencies = health_latencies
        self.job_status_latencies = job_status_latencies
        self.failed_probes = failed_probes
        self.missed_slots = missed_slots
        self.stop_event = stop_event
        self.cadence_seconds = cadence_seconds
        self.events = events if events is not None else []

    def run(self) -> None:
        probe_count = 0
        next_slot = time.monotonic()

        while not self.stop_event.is_set():
            now = time.monotonic()
            wait_time = next_slot - now
            if wait_time > 0:
                if self.stop_event.wait(wait_time):
                    break
            if self.stop_event.is_set():
                break

            endpoint = "/health" if (probe_count % 2 == 0 or not self.job_id) else f"/api/v1/jobs/{self.job_id}"
            probe_count += 1
            t0 = time.perf_counter()
            started_monotonic = time.monotonic()
            outcome = "ok"
            status_code = None
            try:
                resp = self.client.get(endpoint)
                status_code = getattr(resp, "status_code", None)
                lat = (time.perf_counter() - t0) * 1000.0
                if status_code == 200:
                    if endpoint == "/health":
                        self.health_latencies.append(lat)
                    else:
                        self.job_status_latencies.append(lat)
                else:
                    outcome = "http_error"
                    self.failed_probes[0] += 1
            except Exception as exc:
                import httpx
                outcome = "timeout" if isinstance(exc, (TimeoutError, httpx.TimeoutException)) else "request_error"
                self.failed_probes[0] += 1

            self.events.append({"endpoint": endpoint, "started_monotonic": started_monotonic,
                                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                                "outcome": outcome, "status_code": status_code})

            now = time.monotonic()
            next_slot += self.cadence_seconds
            if now > next_slot:
                missed = int((now - next_slot) / self.cadence_seconds) + 1
                self.missed_slots[0] += missed
                next_slot += missed * self.cadence_seconds


class ApiProbeServer:
    """Manages a loopback Uvicorn API server for real network health/job probes."""

    def __init__(self, scratch_dir: Path) -> None:
        import socket
        import httpx
        import uvicorn
        from apps.api.database.repository import JobRepository
        from apps.api.main import create_app
        from apps.api.services.jobs import prepare_experiment
        from ml.contracts import DatasetConfig, FeatureColumn, FeatureSchema, FeatureType, ResourceLimits, RunConfig, TaskType
        from ml.data.csv_io import validate_csv

        resolved_scratch = scratch_dir.resolve()
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if sys.platform == "win32" and len(str(resolved_scratch)) > 110:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="ma-probe-")
            self.scratch_dir = Path(self._temp_dir.name).resolve()
        else:
            self.scratch_dir = resolved_scratch
        self.metadata_path = self.scratch_dir / "probe_metadata.sqlite3"
        self.repo = JobRepository(self.metadata_path)

        probe_csv = self.scratch_dir / "probe_data.csv"
        rows = ["x,target"] + [f"{i},{i % 2}" for i in range(60)]
        probe_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")
        parsed = validate_csv(probe_csv, ResourceLimits(), expected_root=self.scratch_dir)
        cfg = DatasetConfig(
            TaskType.BINARY_CLASSIFICATION, "target",
            FeatureSchema((FeatureColumn("x", FeatureType.NUMERIC),)),
            positive_label="1",
        )
        prep = prepare_experiment(self.repo, parsed, cfg, RunConfig())
        self.probe_job = self.repo.enqueue_cv(prep.experiment_id, "probe-idem-" + uuid.uuid4().hex)

        self.token = "probe-token-" + uuid.uuid4().hex
        self.app = create_app(self.repo, session_token=self.token)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

        self.config = uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error", access_log=False)
        self.server = uvicorn.Server(self.config)
        self.thread: threading.Thread | None = None
        self._client: httpx.Client | None = None

    def start(self) -> None:
        import httpx
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()

        self._client = httpx.Client(
            base_url=f"http://127.0.0.1:{self.port}",
            headers={"X-ModelArena-Token": self.token},
            timeout=2.0,
        )
        started = time.perf_counter()
        while time.perf_counter() - started < 5.0:
            try:
                resp = self._client.get("/health")
                if resp.status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)
        else:
            raise RuntimeError("Failed to start API probe server within 5 seconds")

    @property
    def client(self):
        if self._client is None:
            raise RuntimeError("ApiProbeServer has not been started")
        return self._client

    @property
    def job_id(self) -> str:
        return self.probe_job.job_id

    def measure_idle_baseline(self, num_probes: int = 10, cadence_seconds: float = 0.5) -> dict[str, Any]:
        """Poll API health and job status at combined 2 req/s while idle."""
        health_latencies: list[float] = []
        job_status_latencies: list[float] = []

        failed_probes = 0
        missed_slots = 0
        next_probe = time.monotonic()
        for i in range(num_probes):
            now = time.monotonic()
            wait_time = next_probe - now
            if wait_time > 0:
                time.sleep(wait_time)
            endpoint = "/health" if (i % 2 == 0) else f"/api/v1/jobs/{self.job_id}"
            t0 = time.perf_counter()
            try:
                resp = self.client.get(endpoint)
                lat = (time.perf_counter() - t0) * 1000.0
                if getattr(resp, "status_code", None) != 200:
                    failed_probes += 1
                elif endpoint == "/health":
                    health_latencies.append(lat)
                else:
                    job_status_latencies.append(lat)
            except Exception:
                failed_probes += 1

            now = time.monotonic()
            next_probe += cadence_seconds
            if now > next_probe:
                missed = int((now - next_probe) / cadence_seconds) + 1
                missed_slots += missed
                next_probe += missed * cadence_seconds

        summary = summarize_probe_latencies(
            health_latencies,
            job_status_latencies,
            failed_probes=failed_probes,
            missed_slots=missed_slots,
        )
        p95_h = summary["p95_health_latency_ms"]
        p95_j = summary["p95_job_status_latency_ms"]
        max_p = summary["max_probe_latency_ms"]

        is_valid = (
            failed_probes == 0
            and missed_slots == 0
            and len(health_latencies) > 0
            and len(job_status_latencies) > 0
            and p95_h is not None and p95_h <= 250.0
            and p95_j is not None and p95_j <= 500.0
            and max_p is not None and max_p <= 2000.0
        )
        return {
            **summary,
            "health_latency_bound_preserved": p95_h is not None and p95_h <= 250.0,
            "job_status_latency_bound_preserved": p95_j is not None and p95_j <= 500.0,
            "max_probe_latency_bound_preserved": max_p is not None and max_p <= 2000.0,
            "is_valid": is_valid,
        }

    def close(self) -> None:
        self.server.should_exit = True
        if self._client is not None:
            self._client.close()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None


def settle_system(
    required_continuous_seconds: float = 30.0,
    target_cpu_percent: float = 20.0,
    max_wait_seconds: float = 120.0,
    sample_interval_seconds: float = 0.5,
) -> dict[str, Any]:
    """Wait until total system CPU remains continuously below target for required duration."""
    start = time.perf_counter()
    continuous_start: float | None = None
    last_cpu = 0.0

    while time.perf_counter() - start < max_wait_seconds:
        last_cpu = psutil.cpu_percent(interval=sample_interval_seconds)
        now = time.perf_counter()

        if last_cpu < target_cpu_percent:
            if continuous_start is None:
                continuous_start = now
            elif (now - continuous_start) >= required_continuous_seconds:
                return {
                    "settled": True,
                    "confounded": False,
                    "settle_seconds": now - start,
                    "continuous_quiescent_seconds": now - continuous_start,
                    "system_cpu_at_start": last_cpu,
                    "target_cpu_percent": target_cpu_percent,
                    "required_continuous_seconds": required_continuous_seconds,
                }
        else:
            continuous_start = None

    elapsed = time.perf_counter() - start
    quiescent = (time.perf_counter() - continuous_start) if continuous_start else 0.0
    return {
        "settled": False,
        "confounded": True,
        "settle_seconds": elapsed,
        "continuous_quiescent_seconds": quiescent,
        "system_cpu_at_start": last_cpu,
        "target_cpu_percent": target_cpu_percent,
        "required_continuous_seconds": required_continuous_seconds,
        "reason": f"System failed to maintain < {target_cpu_percent}% CPU for continuous {required_continuous_seconds}s within {max_wait_seconds}s",
    }


class _HoldoutAuditTuple(tuple):
    """Sequence guard that records and blocks any holdout row access (int, negative int, slice, iter)."""

    def __new__(cls, items, holdout_set: set[int], accessed_ids: list[int]):
        obj = super().__new__(cls, items)
        obj._holdout_set = holdout_set
        obj._accessed_ids = accessed_ids
        return obj

    def __getitem__(self, idx):
        if isinstance(idx, int):
            norm_idx = idx + len(self) if idx < 0 else idx
            if norm_idx in self._holdout_set:
                self._accessed_ids.append(norm_idx)
                raise AssertionError(f"CV attempted forbidden holdout access on row {norm_idx}")
        elif isinstance(idx, slice):
            indices = range(len(self))[idx]
            breached = [i for i in indices if i in self._holdout_set]
            if breached:
                self._accessed_ids.extend(breached)
                raise AssertionError(f"CV attempted forbidden holdout access via slice on rows {breached[:5]}")
        return super().__getitem__(idx)

    def __iter__(self):
        for i in range(len(self)):
            if i in self._holdout_set:
                self._accessed_ids.append(i)
                raise AssertionError(f"CV attempted forbidden holdout access via iteration on row {i}")
            yield super().__getitem__(i)


def run_worker(args: argparse.Namespace, *, admission_channel=None, work_body=None,
               worker_environment=None, worker_cwd=None) -> None:
    """Execute an isolated single-workload child run with enforced thread limits and warm-up."""
    if admission_channel is not None:
        await_start_permit(admission_channel, admission_channel.attempt)
    if worker_environment is not None:
        os.environ.clear()
        os.environ.update(worker_environment)
    if worker_cwd is not None:
        os.chdir(worker_cwd)
    if work_body is not None:
        work_body()
        return
    from apps.api.workers.execute import apply_thread_environment
    apply_thread_environment(args.threads[0] if isinstance(args.threads, list) else args.threads)
    import numpy as np
    workload = args.workload
    threads = args.threads[0] if isinstance(args.threads, list) else args.threads
    repetition = args.repetition
    scratch_dir = Path(args.scratch_dir).resolve()
    output_file = Path(args.output_file)
    model_seed = args.model_seed
    split_seed = args.split_seed

    import_start = time.perf_counter()
    import random
    import torch
    from threadpoolctl import threadpool_info, threadpool_limits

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
    from ml.training.cv import evaluate_candidate, _subset
    from ml.training.mlp_loop import train_mlp_fold

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    import_seconds = time.perf_counter() - import_start

    # Excluded, separated warm-up phase on training-only scratch data
    warmup_start = time.perf_counter()
    with threadpool_limits(limits=threads, user_api="blas"), threadpool_limits(limits=1, user_api="openmp"):
        x_warm = np.ones((50, 10), dtype=np.float64)
        y_warm = np.dot(x_warm, np.ones(10))
        from sklearn.linear_model import Ridge
        Ridge().fit(x_warm, y_warm)
        t_warm = torch.ones((16, 8))
        lin = torch.nn.Linear(8, 2)
        out = lin(t_warm)
        loss = out.sum()
        loss.backward()
    warmup_seconds = time.perf_counter() - warmup_start

    # Reset RNG state before measured work
    random.seed(model_seed)
    np.random.seed(model_seed)
    torch.manual_seed(model_seed)

    limits = ResourceLimits(compute_threads=threads)
    workload_start = time.perf_counter()

    if workload == "BC-classical":
        bc_csv = scratch_dir / "bc.csv"
        bc_parsed = validate_csv(bc_csv, limits, expected_root=scratch_dir)
        feature_names = [str(c) for c in bc_parsed.columns[:-1]]
        bc_cfg = DatasetConfig(
            task=TaskType.BINARY_CLASSIFICATION,
            target="target",
            features=FeatureSchema(tuple(FeatureColumn(str(c), FeatureType.NUMERIC) for c in feature_names)),
            positive_label="1",
        )
        bc_split = create_split(bc_parsed, bc_cfg, RunConfig(split_seed=split_seed))
        bc_conf = configure_dataset(bc_parsed, bc_cfg)
        holdout_accessed_ids: list[int] = []
        holdout_set = set(bc_split.holdout_row_ids)

        bc_conf = dc_replace(
            bc_conf,
            rows=_HoldoutAuditTuple(bc_conf.rows, holdout_set, holdout_accessed_ids),
            targets=_HoldoutAuditTuple(bc_conf.targets, holdout_set, holdout_accessed_ids),
        )
        bc_train = training_from_manifest(bc_conf, bc_split)
        bc_ctx = TrainingContext(bc_train, bc_split)

        family_results: dict[str, Any] = {}
        for fam in ("dummy", "logistic", "random_forest", "hist_gradient_boosting"):
            fam_start = time.perf_counter()
            run_cfg = RunConfig(family=fam, model_seed=model_seed, split_seed=split_seed, limits=limits)
            evidence = PredictionEvidence()
            if fam == "logistic":
                with threadpool_limits(limits=threads, user_api="blas"), threadpool_limits(limits=1, user_api="openmp"):
                    eff_pools = threadpool_info()
                    cand = evaluate_candidate(bc_ctx, run_cfg, on_prediction_evidence=evidence.capture)
            elif fam == "hist_gradient_boosting":
                with threadpool_limits(limits=threads, user_api="openmp"), threadpool_limits(limits=1, user_api="blas"):
                    eff_pools = threadpool_info()
                    cand = evaluate_candidate(bc_ctx, run_cfg, on_prediction_evidence=evidence.capture)
            else:
                with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=1, user_api="openmp"):
                    eff_pools = threadpool_info()
                    cand = evaluate_candidate(bc_ctx, run_cfg, on_prediction_evidence=evidence.capture)
            fam_wall = time.perf_counter() - fam_start
            family_results[fam] = _format_candidate_results(cand, eff_pools, fam_wall, evidence)

        workload_seconds = time.perf_counter() - workload_start
        fam_digests = {fam: family_results[fam].get("predictions_digest") for fam in sorted(family_results.keys())}
        predictions_digest = hashlib.sha256(json.dumps(fam_digests, sort_keys=True).encode("utf-8")).hexdigest()
        holdout_audit_passed = (len(holdout_accessed_ids) == 0 and len(holdout_set) > 0 and set(bc_split.train_row_ids).isdisjoint(holdout_set))

        payload = {
            "workload": workload,
            "threads": threads,
            "repetition": repetition,
            "wall_seconds": workload_seconds,
            "import_seconds": import_seconds,
            "warmup_seconds": warmup_seconds,
            "dataset_hashes": {
                "raw_sha256": bc_parsed.raw_sha256,
                "canonical_sha256": bc_parsed.canonical_sha256,
                "row_count": bc_parsed.row_count,
                "byte_count": bc_parsed.byte_count,
            },
            "dataset_config_sha256": hashlib.sha256(json.dumps(asdict(bc_cfg), sort_keys=True).encode("utf-8")).hexdigest(),
            "split_hashes": {
                "manifest_sha256": bc_split.manifest_sha256,
                "split_seed": bc_split.split_seed,
                "model_seed": model_seed,
                "train_rows": len(bc_split.train_row_ids),
                "holdout_rows": len(bc_split.holdout_row_ids),
            },
            "fold_hashes": [
                {
                    "fold_index": f.fold_index,
                    "fit_row_ids_sha256": _index_hash(f.fit_row_ids),
                    "validation_row_ids_sha256": _index_hash(f.validation_row_ids),
                }
                for f in bc_split.folds
            ],
            "holdout_access_audit": {
                "holdout_rows_count": len(holdout_set),
                "holdout_accessed_count": len(holdout_accessed_ids),
                "audit_passed": holdout_audit_passed,
            },
            "holdout_untouched": holdout_audit_passed,
            "predictions_digest": predictions_digest,
            "family_results": family_results,
            "complete": all(f["complete"] for f in family_results.values()),
        }

    elif workload == "Housing-classical":
        h_csv = scratch_dir / "housing.csv"
        h_parsed = validate_csv(h_csv, limits, expected_root=scratch_dir)
        feature_names = [str(c) for c in h_parsed.columns[:-1]]
        h_cfg = DatasetConfig(
            task=TaskType.REGRESSION,
            target="MedHouseVal",
            features=FeatureSchema(tuple(FeatureColumn(str(c), FeatureType.NUMERIC) for c in feature_names)),
        )
        h_split = create_split(h_parsed, h_cfg, RunConfig(split_seed=split_seed))
        h_conf = configure_dataset(h_parsed, h_cfg)
        h_holdout_accessed_ids: list[int] = []
        h_holdout_set = set(h_split.holdout_row_ids)

        h_conf = dc_replace(
            h_conf,
            rows=_HoldoutAuditTuple(h_conf.rows, h_holdout_set, h_holdout_accessed_ids),
            targets=_HoldoutAuditTuple(h_conf.targets, h_holdout_set, h_holdout_accessed_ids),
        )
        h_train = training_from_manifest(h_conf, h_split)
        h_ctx = TrainingContext(h_train, h_split)

        family_results = {}
        for fam in ("dummy", "ridge", "random_forest", "hist_gradient_boosting"):
            fam_start = time.perf_counter()
            run_cfg = RunConfig(family=fam, model_seed=model_seed, split_seed=split_seed, limits=limits)
            evidence = PredictionEvidence()
            if fam == "ridge":
                with threadpool_limits(limits=threads, user_api="blas"), threadpool_limits(limits=1, user_api="openmp"):
                    eff_pools = threadpool_info()
                    cand = evaluate_candidate(h_ctx, run_cfg, on_prediction_evidence=evidence.capture)
            elif fam == "hist_gradient_boosting":
                with threadpool_limits(limits=threads, user_api="openmp"), threadpool_limits(limits=1, user_api="blas"):
                    eff_pools = threadpool_info()
                    cand = evaluate_candidate(h_ctx, run_cfg, on_prediction_evidence=evidence.capture)
            else:
                with threadpool_limits(limits=1, user_api="blas"), threadpool_limits(limits=1, user_api="openmp"):
                    eff_pools = threadpool_info()
                    cand = evaluate_candidate(h_ctx, run_cfg, on_prediction_evidence=evidence.capture)
            fam_wall = time.perf_counter() - fam_start
            family_results[fam] = _format_candidate_results(cand, eff_pools, fam_wall, evidence)

        workload_seconds = time.perf_counter() - workload_start
        h_fam_digests = {fam: family_results[fam].get("predictions_digest") for fam in sorted(family_results.keys())}
        h_predictions_digest = hashlib.sha256(json.dumps(h_fam_digests, sort_keys=True).encode("utf-8")).hexdigest()
        h_holdout_audit_passed = (len(h_holdout_accessed_ids) == 0 and len(h_holdout_set) > 0 and set(h_split.train_row_ids).isdisjoint(h_holdout_set))

        payload = {
            "workload": workload,
            "threads": threads,
            "repetition": repetition,
            "wall_seconds": workload_seconds,
            "import_seconds": import_seconds,
            "warmup_seconds": warmup_seconds,
            "dataset_hashes": {
                "raw_sha256": h_parsed.raw_sha256,
                "canonical_sha256": h_parsed.canonical_sha256,
                "row_count": h_parsed.row_count,
                "byte_count": h_parsed.byte_count,
            },
            "dataset_config_sha256": hashlib.sha256(json.dumps(asdict(h_cfg), sort_keys=True).encode("utf-8")).hexdigest(),
            "split_hashes": {
                "manifest_sha256": h_split.manifest_sha256,
                "split_seed": h_split.split_seed,
                "model_seed": model_seed,
                "train_rows": len(h_split.train_row_ids),
                "holdout_rows": len(h_split.holdout_row_ids),
            },
            "fold_hashes": [
                {
                    "fold_index": f.fold_index,
                    "fit_row_ids_sha256": _index_hash(f.fit_row_ids),
                    "validation_row_ids_sha256": _index_hash(f.validation_row_ids),
                }
                for f in h_split.folds
            ],
            "holdout_access_audit": {
                "holdout_rows_count": len(h_holdout_set),
                "holdout_accessed_count": len(h_holdout_accessed_ids),
                "audit_passed": h_holdout_audit_passed,
            },
            "holdout_untouched": h_holdout_audit_passed,
            "predictions_digest": h_predictions_digest,
            "family_results": family_results,
            "complete": all(f["complete"] for f in family_results.values()),
        }

    elif workload == "BC-small-MLP":
        bc_csv = scratch_dir / "bc.csv"
        bc_parsed = validate_csv(bc_csv, limits, expected_root=scratch_dir)
        feature_names = [str(c) for c in bc_parsed.columns[:-1]]
        bc_cfg = DatasetConfig(
            task=TaskType.BINARY_CLASSIFICATION,
            target="target",
            features=FeatureSchema(tuple(FeatureColumn(str(c), FeatureType.NUMERIC) for c in feature_names)),
            positive_label="1",
        )
        bc_split = create_split(bc_parsed, bc_cfg, RunConfig(split_seed=split_seed))
        bc_conf = configure_dataset(bc_parsed, bc_cfg)
        mlp_holdout_accessed_ids: list[int] = []
        mlp_holdout_set = set(bc_split.holdout_row_ids)

        bc_conf = dc_replace(
            bc_conf,
            rows=_HoldoutAuditTuple(bc_conf.rows, mlp_holdout_set, mlp_holdout_accessed_ids),
            targets=_HoldoutAuditTuple(bc_conf.targets, mlp_holdout_set, mlp_holdout_accessed_ids),
        )
        bc_train = training_from_manifest(bc_conf, bc_split)
        bc_ctx = TrainingContext(bc_train, bc_split)

        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        import ml.training.mlp_loop as mlp_loop
        actual_optimizer_steps = 0
        orig_create_optimizer = mlp_loop.create_optimizer

        def instrumented_create_optimizer(*opt_args, **opt_kwargs):
            opt = orig_create_optimizer(*opt_args, **opt_kwargs)
            orig_step = opt.step

            def counted_step(*step_args, **step_kwargs):
                nonlocal actual_optimizer_steps
                res = orig_step(*step_args, **step_kwargs)
                actual_optimizer_steps += 1
                return res

            opt.step = counted_step
            return opt

        mlp_loop.create_optimizer = instrumented_create_optimizer
        try:
            with threadpool_limits(limits=1, user_api="blas"):
                eff_pools = threadpool_info()
                torch_threads = torch.get_num_threads()
                torch_interop = torch.get_num_interop_threads()
                mlp_res = train_mlp_fold(
                    bc_ctx, 0,
                    RunConfig(family="mlp", model_seed=model_seed, split_seed=split_seed, limits=limits),
                    compute_threads=threads,
                )
        finally:
            mlp_loop.create_optimizer = orig_create_optimizer
        workload_seconds = time.perf_counter() - workload_start
        inner_fit_count = len(mlp_res.inner_fit_row_ids)
        batches_per_epoch = math.ceil(inner_fit_count / 32)
        optimizer_steps = actual_optimizer_steps
        time_per_epoch = mlp_res.fit_seconds / mlp_res.epochs_trained if mlp_res.epochs_trained > 0 else 0.0

        positions = {rid: idx for idx, rid in enumerate(bc_train.row_ids)}
        val_subset = _subset(bc_train, bc_split.folds[0].validation_row_ids, positions)
        encoded_val = mlp_res.preprocessor.transform(val_subset, dtype=np.float32)
        mlp_res.model.eval()
        with torch.no_grad():
            raw_preds = mlp_res.model(torch.from_numpy(encoded_val)).squeeze(-1).numpy()
        if raw_preds.ndim == 0:
            raw_preds = np.expand_dims(raw_preds, 0)
        pred_scores = torch.sigmoid(torch.from_numpy(raw_preds)).numpy().astype(np.float64)
        preds_payload = json.dumps([
            {"row_id": int(row_id), "truth": int(t), "score": float(s), "pred": int(s >= 0.5)}
            for row_id, t, s in zip(val_subset.row_ids, val_subset.targets, pred_scores, strict=True)
        ], sort_keys=True, allow_nan=False)
        pred_digest = hashlib.sha256(preds_payload.encode("utf-8")).hexdigest()

        loss_curve = [
            {"epoch": h.epoch, "train_loss": float(h.train_loss), "val_loss": float(h.val_loss) if h.val_loss is not None else None}
            for h in mlp_res.history
        ]
        mlp_holdout_audit_passed = (len(mlp_holdout_accessed_ids) == 0 and len(mlp_holdout_set) > 0 and set(bc_split.train_row_ids).isdisjoint(mlp_holdout_set))

        payload = {
            "workload": workload,
            "threads": threads,
            "repetition": repetition,
            "wall_seconds": workload_seconds,
            "import_seconds": import_seconds,
            "warmup_seconds": warmup_seconds,
            "dataset_hashes": {
                "raw_sha256": bc_parsed.raw_sha256,
                "canonical_sha256": bc_parsed.canonical_sha256,
                "row_count": bc_parsed.row_count,
                "byte_count": bc_parsed.byte_count,
            },
            "dataset_config_sha256": hashlib.sha256(json.dumps(asdict(bc_cfg), sort_keys=True).encode("utf-8")).hexdigest(),
            "split_hashes": {
                "manifest_sha256": bc_split.manifest_sha256,
                "split_seed": bc_split.split_seed,
                "model_seed": model_seed,
                "train_rows": len(bc_split.train_row_ids),
                "holdout_rows": len(bc_split.holdout_row_ids),
            },
            "fold_hashes": [
                {
                    "fold_index": bc_split.folds[0].fold_index,
                    "fit_row_ids_sha256": _index_hash(bc_split.folds[0].fit_row_ids),
                    "validation_row_ids_sha256": _index_hash(bc_split.folds[0].validation_row_ids),
                    "inner_fit_row_ids_sha256": _index_hash(mlp_res.inner_fit_row_ids),
                    "inner_val_row_ids_sha256": _index_hash(mlp_res.inner_val_row_ids),
                }
            ],
            "holdout_access_audit": {
                "holdout_rows_count": len(mlp_holdout_set),
                "holdout_accessed_count": len(mlp_holdout_accessed_ids),
                "audit_passed": mlp_holdout_audit_passed,
            },
            "holdout_untouched": mlp_holdout_audit_passed,
            "epochs_trained": mlp_res.epochs_trained,
            "best_epoch": mlp_res.best_epoch,
            "best_loss": float(mlp_res.best_loss),
            "stop_reason": mlp_res.stop_reason,
            "batch_size": 32,
            "inner_fit_row_count": inner_fit_count,
            "batches_per_epoch": batches_per_epoch,
            "optimizer_steps": optimizer_steps,
            "time_per_epoch_seconds": time_per_epoch,
            "loss_curve": loss_curve,
            "predictions_digest": pred_digest,
            "prediction_count": len(val_subset.row_ids),
            "model_parameters": {
                "layer_widths": [module.out_features for module in mlp_res.model.modules() if isinstance(module, torch.nn.Linear)],
                "activation_modules": [type(module).__name__ for module in mlp_res.model.net],
                "optimizer": mlp_res.optimizer_parameters,
                "training_contract": {"batch_size": 32, "max_epochs": limits.max_epochs,
                                      "patience": 10, "min_delta": 1e-6, "loss": "BCEWithLogitsLoss"},
            },
            "complete": True,
            "effective_threadpools": {
                "blas_openmp": eff_pools,
                "torch_threads": torch_threads,
                "torch_interop_threads": torch_interop,
            },
        }
    else:
        raise ValueError(f"Unknown workload: {workload}")

    output_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def reap_child_process(proc: subprocess.Popen, timeout: float = 3.0) -> int:
    """Terminate and reap a child process, escalating to kill if needed."""
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                return proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                return proc.wait(timeout=2.0)
        return proc.returncode
    except (OSError, ProcessLookupError):
        try:
            return proc.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError("Cannot verify child termination and reap") from exc


def classify_child_outcome(
    returncode: int,
    result: dict[str, Any] | None,
    *,
    timed_out: bool = False,
    memory_breached: bool = False,
    cancelled: bool = False,
) -> tuple[str, str | None]:
    """Classify child outcome into terminal status and explicit failure reason."""
    if cancelled:
        return "cancelled", "Child process execution was cancelled or interrupted"
    if timed_out:
        return "timeout", "Child process exceeded execution timeout"
    if memory_breached:
        return "memory_breach", "Child process RSS breached 4 GiB soft cap"
    if returncode != 0 or not isinstance(result, dict):
        return "crashed", f"Child process crashed with exit code {returncode}"
    wall = result.get("wall_seconds")
    if (
        result.get("complete") is not True
        or isinstance(wall, bool)
        or not isinstance(wall, (int, float))
        or not math.isfinite(wall)
        or wall <= 0
    ):
        return "incomplete", "Child payload indicated incomplete work or invalid wall-clock time"
    return "completed", None


def classify_child_result(returncode: int, result: dict[str, Any] | None) -> str:
    """Never treat an invalid or partial child payload as completed work."""
    status, _ = classify_child_outcome(returncode, result)
    return status


def sanitize_for_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN, inf) with None for strict JSON serialization."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_for_json(v) for v in obj]
    return obj


def save_benchmark_checkpoint(checkpoint_path: Path, state: dict[str, Any], *, admission_context=None) -> None:
    """Persist intermediate benchmark state safely with atomic replacement."""
    if admission_context is not None:
        from apps.api.workers.admission_context import require_context
        if admission_context._op is None:
            require_context(admission_context)
        if checkpoint_path.parent != admission_context.repository.path.parent / "benchmarks":
            raise ValueError("Checkpoint outside the admitted home")
    sanitized = sanitize_for_json(state)
    temp_path = checkpoint_path.with_suffix(".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(sanitized, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    temp_path.replace(checkpoint_path)


def _save_checkpoint_maybe_admitted(checkpoint_path: Path, state: dict[str, Any], admission_context=None) -> None:
    if admission_context is None:
        save_benchmark_checkpoint(checkpoint_path, state)
    else:
        save_benchmark_checkpoint(checkpoint_path, state, admission_context=admission_context)


def await_start_permit(channel=None, attempt=""):
    """Wait for the parent's start permit via private channel or local stdin handshake."""
    if channel is not None:
        from apps.api.workers.admission_context import child_permit
        return child_permit(channel, attempt, purpose="benchmark")
    line = sys.stdin.readline()
    if line != "MODELARENA_START_V1\n":
        raise RuntimeError("Start permit not received")
    return True


def launch_guarded_child(
    cmd: list[str], lock_path: Path, checkpoint_path: Path,
    active_trial: dict[str, Any], checkpoint_context: dict[str, Any], *,
    env: dict[str, str] | None = None, cwd: str | None = None,
    admission_context=None, worker_args=None, work_body=None,
) -> subprocess.Popen:
    """Launch waiting child, persist identity while holding collector lock, then permit work."""
    try:
        owner = json.loads(lock_path.read_text(encoding="utf-8"))
        if owner.get("pid") != os.getpid() or owner.get("process_created") != psutil.Process().create_time():
            raise RuntimeError("Collector lock ownership cannot be verified")
    except (OSError, ValueError, psutil.Error) as exc:
        raise RuntimeError("Collector lock ownership cannot be verified") from exc
    if admission_context is None:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, env=env, cwd=cwd)
        try:
            created = psutil.Process(proc.pid).create_time()
            active_trial.update(status="awaiting_permit", complete=False, child_pid=proc.pid,
                                child_create_time=created)
            save_benchmark_checkpoint(checkpoint_path, {
                **checkpoint_context, "status": "in_progress", "active_trial": dict(active_trial),
            })
            assert proc.stdin is not None
            proc.stdin.write(b"MODELARENA_START_V1\n")
            proc.stdin.flush()
            proc.stdin.close()
            return proc
        except BaseException:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            reap_child_process(proc)
            raise
    from apps.api.workers.admission_context import require_context, ChildChannel
    from apps.api.workers.admission import Phase
    require_context(admission_context, Phase.LOCAL_READY)
    if lock_path != admission_context.lock:
        raise ValueError("Collector lock does not belong to this context")
    if worker_args is None:
        # The supported worker is an explicit spawned Python target. No CLI/env
        # parameter can supply a test authority or private channel.
        if cmd[:3] != [sys.executable, "-m", "scripts.benchmark"]:
            raise ValueError("Unsupported worker command")
        parser = argparse.ArgumentParser()
        parser.add_argument("--stage")
        parser.add_argument("--require-start-permit", action="store_true")
        parser.add_argument("--workload")
        parser.add_argument("--threads", nargs="+", type=int)
        parser.add_argument("--repetition", type=int)
        parser.add_argument("--scratch-dir")
        parser.add_argument("--output-file")
        parser.add_argument("--model-seed", type=int, default=42)
        parser.add_argument("--split-seed", type=int, default=42)
        worker_args = parser.parse_args(cmd[3:])
    admission_context.spawn_intent()
    import multiprocessing
    spawn = multiprocessing.get_context("spawn")
    parent, child = spawn.Pipe()
    attempt = admission_context.owner.reservation
    process = spawn.Process(target=run_worker, args=(worker_args,), kwargs={
        "admission_channel": ChildChannel(child, attempt, purpose="benchmark"), "work_body": work_body,
        "worker_environment": env, "worker_cwd": cwd})
    process.start()
    child.close()
    admission_context.observe_spawn(process)
    proc = _OwnedBenchmarkProcess(process)
    try:
        created = psutil.Process(proc.pid).create_time()
        active_trial.update(status="awaiting_permit", complete=False, child_pid=proc.pid,
                            child_create_time=created)
        def checkpoint(identity, ordinal):
            active_trial.update(child_exact_identity=asdict(identity), child_ordinal=ordinal,
                                host_reservation=admission_context.owner.reservation,
                                host_generation=admission_context.owner.generation)
            save_benchmark_checkpoint(checkpoint_path, {
                **checkpoint_context, "status": "in_progress", "active_trial": dict(active_trial),
            }, admission_context=admission_context)
            # Re-read the actual durable file before the permit can be armed.
            if json.loads(checkpoint_path.read_bytes())["active_trial"] != dict(active_trial):
                raise RuntimeError("Checkpoint identity mismatch")
            return str(checkpoint_path), hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        admission_context.authorize(process, parent, attempt, checkpoint)
        return proc
    except BaseException:
        reap_child_process(proc)
        raise
    finally:
        parent.close()


class _OwnedBenchmarkProcess:
    """Popen-shaped monitor adapter retaining multiprocessing's native handle."""
    def __init__(self, process):
        self.process = process
        self.pid = process.pid

    @property
    def returncode(self):
        return self.process.exitcode

    def poll(self):
        return self.process.exitcode

    def wait(self, timeout=None):
        self.process.join(timeout)
        if self.process.exitcode is None:
            raise subprocess.TimeoutExpired("owned-benchmark-child", timeout)
        return self.process.exitcode

    def terminate(self):
        self.process.terminate()

    def kill(self):
        self.process.kill()


def previous_child_stopped(record: dict[str, Any]) -> bool:
    """Fail closed: current records cannot prove every descendant has stopped."""
    pid = record.get("child_pid")
    created = record.get("child_create_time")
    if type(pid) is not int or pid <= 0 or type(created) not in (float, int) or not math.isfinite(created) or created <= 0:
        return False
    try:
        process = psutil.Process(pid)
        # A live PID, including a reused one, requires manual reconciliation.
        process.create_time()
        return False
    except psutil.NoSuchProcess:
        # Absence of the recorded child does not establish descendant exit.
        return False
    except (psutil.AccessDenied, OSError):
        return False


def _monitor_trial_process(
    proc: subprocess.Popen,
    checkpoint_path: Path,
    active_trial: dict[str, Any],
    samples: list[dict[str, Any]],
    *,
    timeout_seconds: float,
    interval_seconds: float = 0.5,
    checkpoint_context: dict[str, Any] | None = None,
    memory_breached: list[bool] | None = None,
    sampler_errors: list[str] | None = None,
    admission_context=None,
) -> tuple[int, bool]:
    """Checkpoint a running child while polling, terminating on timeout or RSS breach."""
    if admission_context is not None:
        from apps.api.workers.admission_context import require_context
        require_context(admission_context)
    if active_trial.get("child_pid") not in (None, proc.pid):
        raise RuntimeError("Active checkpoint child identity does not match process")
    if active_trial.get("child_create_time") is None:
        try:
            active_trial["child_create_time"] = psutil.Process(proc.pid).create_time()
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            active_trial["child_create_time"] = None
    deadline = time.monotonic() + timeout_seconds
    while True:
        active_trial.update(status="running", complete=False, child_pid=proc.pid, samples=list(samples))
        _save_checkpoint_maybe_admitted(checkpoint_path, {
            **(checkpoint_context or {}), "status": "in_progress", "active_trial": dict(active_trial),
        }, admission_context=admission_context)
        if memory_breached and memory_breached[0]:
            return reap_child_process(proc), False
        if sampler_errors:
            return reap_child_process(proc), False
        retcode = proc.poll()
        if retcode is not None:
            return proc.wait(), False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return reap_child_process(proc), True
        try:
            proc.wait(timeout=min(interval_seconds, remaining))
        except subprocess.TimeoutExpired:
            pass


def monitor_trial_process(
    proc: subprocess.Popen,
    checkpoint_path: Path,
    active_trial: dict[str, Any],
    samples: list[dict[str, Any]],
    *,
    timeout_seconds: float,
    interval_seconds: float = 0.5,
    checkpoint_context: dict[str, Any] | None = None,
    memory_breached: list[bool] | None = None,
    sampler_errors: list[str] | None = None,
    admission_context=None,
) -> tuple[int, bool]:
    """Monitor a child and preserve interrupted state after attempting to reap it."""
    if admission_context is not None:
        from apps.api.workers.admission_context import require_context
        require_context(admission_context)
    try:
        return _monitor_trial_process(proc, checkpoint_path, active_trial, samples,
                                      timeout_seconds=timeout_seconds, interval_seconds=interval_seconds,
                                      checkpoint_context=checkpoint_context, memory_breached=memory_breached,
                                      sampler_errors=sampler_errors, admission_context=admission_context)
    except BaseException as exc:
        try:
            reap_child_process(proc)
            reaped = True
        except (RuntimeError, OSError, subprocess.TimeoutExpired):
            reaped = False
        active_trial.update(status="cancelled" if isinstance(exc, KeyboardInterrupt) else "crashed",
                            complete=False, child_reaped=reaped, samples=list(samples))
        _save_checkpoint_maybe_admitted(checkpoint_path, {**(checkpoint_context or {}), "status": "interrupted",
                                                          "active_trial": dict(active_trial)}, admission_context=admission_context)
        raise


def monitor_trial_with_threads(
    proc: subprocess.Popen, checkpoint_path: Path, active_trial: dict[str, Any],
    samples: list[dict[str, Any]], sampler: threading.Thread, probe: threading.Thread,
    stop_event: threading.Event, *, sampler_errors: list[str], failed_probes: list[int],
    probe_events: list[dict[str, Any]], timeout_seconds: float,
    interval_seconds: float = 0.5, join_timeout: float = 3.0,
    memory_breached: list[bool] | None = None,
    checkpoint_context: dict[str, Any] | None = None,
    admission_context=None,
) -> tuple[int, bool]:
    """Run the collector's monitoring threads and account for shutdown failures."""
    if admission_context is not None:
        from apps.api.workers.admission_context import require_context
        require_context(admission_context)
    sampler_started = probe_started = False
    try:
        sampler.start()
        sampler_started = True
        probe.start()
        probe_started = True
        result = monitor_trial_process(
            proc, checkpoint_path, active_trial, samples, timeout_seconds=timeout_seconds,
            interval_seconds=interval_seconds, checkpoint_context=checkpoint_context,
            memory_breached=memory_breached, sampler_errors=sampler_errors,
         admission_context=admission_context)
    finally:
        stop_event.set()
        if sampler_started:
            sampler.join(timeout=join_timeout)
            if sampler.is_alive():
                sampler_errors.append("Sampler failed to stop")
        if probe_started:
            probe.join(timeout=join_timeout)
            if probe.is_alive():
                failed_probes[0] += 1
                probe_events.append({"outcome": "shutdown_timeout"})
    if sampler_started and sampler.is_alive():
        raise RuntimeError("sampler failed to stop; collector cannot continue")
    if probe_started and probe.is_alive():
        raise RuntimeError("probe failed to stop; collector cannot continue")
    return result


def get_benchmark_environment() -> dict[str, Any]:
    """Capture host environmental and power conditions according to protocol."""
    import platform
    battery = psutil.sensors_battery()
    return {
        "cpu_logical_cores": psutil.cpu_count(logical=True) or 1,
        "cpu_physical_cores": psutil.cpu_count(logical=False) or 1,
        "total_ram_bytes": psutil.virtual_memory().total,
        "initial_available_ram_bytes": psutil.virtual_memory().available,
        "ac_power_connected": battery.power_plugged if battery else None,
        "battery_percent": battery.percent if battery else None,
        "platform": platform.platform(),
        "python_version": sys.version,
    }


class FullCollectorGuardError(RuntimeError):
    """Collector was rejected before any child launch."""


@contextmanager
def collector_trial(admission_context):
    """The same seriality/cleanup boundary for marker and dormant full trials."""
    if admission_context is None:
        yield
        return
    from apps.api.workers.admission_context import require_context
    from apps.api.workers.admission import Phase
    context = require_context(admission_context, Phase.LOCAL_READY, Phase.QUIESCENT, role="full")
    if context.gate.inspect_authority().phase is Phase.QUIESCENT:
        context.next_trial()
    yield
    context.quiesce()


def serial_collector_driver(admission_context, bodies, *, settle=lambda: None, helpers=None):
    """Shared guarded launch/checkpoint/monitor lifecycle with delegated work.

    The public full CLI remains disabled. Explicit fixture callers use bounded
    marker bodies; this driver does not select or authorize a workload.
    """
    from apps.api.workers.admission_context import require_context
    from apps.api.workers.admission import Phase
    context = require_context(admission_context, Phase.LOCAL_READY)
    checkpoint = context.lock.parent / "checkpoint.json"
    results = []
    for body in bodies:
        with collector_trial(context):
            settle()  # No transition mutex held during settling.
            active = {}
            proc = launch_guarded_child([], context.lock, checkpoint, active, {},
                admission_context=context, worker_args=argparse.Namespace(), work_body=body)
            stop = threading.Event()
            sampler, probe = helpers(stop) if helpers else (
                threading.Thread(target=lambda: stop.wait(5)), threading.Thread(target=lambda: stop.wait(5)))
            context.helpers = [sampler, probe]
            code, timed_out = monitor_trial_with_threads(proc, checkpoint, active, [], sampler, probe, stop,
                sampler_errors=[], failed_probes=[0], probe_events=[], timeout_seconds=5,
                interval_seconds=0.02, admission_context=context)
            context._fault("child_exit")
            active.update(status="completed" if code == 0 and not timed_out else "failed", complete=code == 0 and not timed_out)
            save_benchmark_checkpoint(checkpoint, dict(active_trial=active), admission_context=context)
            results.append(active)
    return results


def _verify_collector_lock_owner(lock_path: Path) -> None:
    try:
        owner = json.loads(lock_path.read_text(encoding="utf-8"))
        if owner.get("pid") != os.getpid() or owner.get("process_created") != psutil.Process().create_time():
            raise FullCollectorGuardError("Collector lock ownership cannot be verified")
    except FullCollectorGuardError:
        raise
    except (OSError, ValueError, psutil.Error) as exc:
        raise FullCollectorGuardError("Collector lock ownership cannot be verified") from exc


def run_full_benchmark(
    threads_list: list[int],
    repetitions: int,
    output_dir: Path,
    *,
    authorized: bool = False,
    desktop_observations: dict[int, dict[str, Any]] | None = None,
    desktop_observation: dict[str, Any] | None = None,
    settle_continuous_seconds: float = 30.0,
    settle_max_wait_seconds: float = 120.0,
    admission_context=None,
) -> dict[str, Any]:
    """Execute complete 27-trial serial benchmark matrix across T=2/4/6 under Light G3 locking."""
    if admission_context is not None:
        from apps.api.workers.admission_context import require_context
        require_context(admission_context)
    if not authorized:
        raise FullCollectorGuardError(
            "Full benchmark collection disabled: a separate authorization (--authorized-full-batch) "
            "is required before running a full benchmark batch."
        )
    _verify_collector_lock_owner(output_dir / "full.lock")

    import numpy as np
    from sklearn.datasets import fetch_california_housing, load_breast_cancer

    started_at = datetime.now(timezone.utc).isoformat()
    benchmark_provenance = get_benchmark_provenance()
    repo_root = Path(__file__).resolve().parents[1]
    scratch_dir = output_dir / f"s-{uuid.uuid4().hex[:8]}"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"checkpoint-full-{started_at.replace(':', '-').replace('.', '-')}.json"
    env_conditions = get_benchmark_environment()

    # Normalize desktop observations mapping
    desktop_obs_map: dict[int, dict[str, Any]] = dict(desktop_observations or {})
    if desktop_observation is not None:
        t_obs = desktop_observation.get("threads", desktop_observation.get("thread_count"))
        if t_obs is not None:
            desktop_obs_map[int(t_obs)] = desktop_observation

    workload_names = ["BC-classical", "Housing-classical", "BC-small-MLP"]
    trials_record: list[dict[str, Any]] = []
    total_trials = len(threads_list) * len(workload_names) * repetitions
    idle_baseline: dict[str, Any] | None = None
    api_server: ApiProbeServer | None = None

    try:
        # Prepare datasets offline
        bc = load_breast_cancer(as_frame=True)
        bc_path = scratch_dir / "bc.csv"
        bc.frame.to_csv(bc_path, index=False)

        h = fetch_california_housing(download_if_missing=False, as_frame=True)
        h_path = scratch_dir / "housing.csv"
        h.frame.to_csv(h_path, index=False)

        # Start loopback real API probe server
        api_server = ApiProbeServer(scratch_dir)
        api_server.start()

        # Capture idle API latency baseline (alternating /health and /api/v1/jobs/{job_id})
        idle_baseline = api_server.measure_idle_baseline(num_probes=10, cadence_seconds=0.5)

        rotation_map = {
            0: [2, 4, 6],
            1: [4, 6, 2],
            2: [6, 2, 4],
        }

        mlp_epochs_by_t: dict[int, list[int]] = {t: [] for t in threads_list}
        mlp_steps_by_t: dict[int, list[int]] = {t: [] for t in threads_list}

        print(f"Beginning full benchmark evidence collection ({total_trials} trials)...")

        trial_idx = 0
        active_proc: subprocess.Popen | None = None
        active_trial_data: dict[str, Any] | None = None
        stop_monitor: threading.Event | None = None
        active_child_out: Path | None = None
        active_samples: list[dict[str, Any]] = []

        try:
            for rep in range(repetitions):
                base_rotation = rotation_map.get(rep % 3, [2, 4, 6])
                t_order = [t for t in base_rotation if t in threads_list]

                for t in t_order:
                    # Validate desktop observation for thread configuration T
                    t_desktop = validate_desktop_observation(desktop_obs_map.get(t), required_threads=t)

                    for w in workload_names:
                        with collector_trial(admission_context):
                            trial_idx += 1
                            settle_info = settle_system(
                                required_continuous_seconds=settle_continuous_seconds,
                                target_cpu_percent=20.0,
                                max_wait_seconds=settle_max_wait_seconds,
                            )

                            child_out = scratch_dir / f"out-{rep}-{t}-{w}.json"
                            active_child_out = child_out
                            cmd = [
                                sys.executable, "-m", "scripts.benchmark",
                                "--stage", "worker",
                                "--require-start-permit",
                                "--workload", w,
                                "--threads", str(t),
                                "--repetition", str(rep),
                                "--scratch-dir", str(scratch_dir),
                                "--output-file", str(child_out),
                                "--model-seed", "42",
                                "--split-seed", "42",
                            ]

                            child_env = os.environ.copy()
                            child_env["PYTHONPATH"] = str(repo_root)
                            child_env["OMP_NUM_THREADS"] = "1"
                            for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                                        "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
                                child_env[key] = str(t)

                            samples: list[dict[str, Any]] = []
                            active_samples = samples
                            health_latencies: list[float] = []
                            job_status_latencies: list[float] = []
                            memory_breached = [False]
                            breach_sample: list[dict[str, Any] | None] = [None]
                            failed_probes = [0]
                            missed_slots = [0]
                            probe_events: list[dict[str, Any]] = []
                            sampler_errors: list[str] = []
                            stop_monitor = threading.Event()

                            active_trial_data = {
                                "trial_index": trial_idx,
                                "repetition": rep,
                                "threads": t,
                                "workload": w,
                                "status": "running",
                                "complete": False,
                                "failure_reason": None,
                                "samples": samples,
                            }

                            spawn_start = time.perf_counter()
                            proc = launch_guarded_child(
                                cmd, output_dir / "full.lock", checkpoint_path, active_trial_data,
                                {"schema_version": 1, "stage": "full", "captured_at_utc": started_at,
                                 "total_trials": total_trials, "trials": trials_record,
                                 "environment_conditions": env_conditions, "idle_baseline": idle_baseline,
                                 "execution_provenance": benchmark_provenance},
                                env=child_env, cwd=str(repo_root),
                             admission_context=admission_context)
                            active_proc = proc
                            spawn_seconds = time.perf_counter() - spawn_start

                            sampler_thread = ResourceSamplerThread(
                                proc=proc,
                                samples=samples,
                                stop_event=stop_monitor,
                                interval_seconds=0.5,
                                memory_breached=memory_breached,
                                breach_sample=breach_sample,
                                rss_soft_cap_bytes=4 * 1024 * 1024 * 1024,
                                errors=sampler_errors,
                            )
                            probe_thread = ProbeMonitorThread(
                                client=api_server.client,
                                job_id=api_server.job_id,
                                health_latencies=health_latencies,
                                job_status_latencies=job_status_latencies,
                                failed_probes=failed_probes,
                                missed_slots=missed_slots,
                                stop_event=stop_monitor,
                                cadence_seconds=0.5,
                                events=probe_events,
                            )
                            if admission_context is not None:
                                admission_context.helpers = [sampler_thread, probe_thread]
                            retcode, timed_out = monitor_trial_with_threads(
                                proc, checkpoint_path, active_trial_data, samples, sampler_thread, probe_thread,
                                stop_monitor, timeout_seconds=600, memory_breached=memory_breached,
                                sampler_errors=sampler_errors, failed_probes=failed_probes, probe_events=probe_events,
                                checkpoint_context={
                                    "schema_version": 1, "stage": "full", "captured_at_utc": started_at,
                                    "total_trials": total_trials, "trials": trials_record,
                                    "environment_conditions": env_conditions, "idle_baseline": idle_baseline,
                                    "execution_provenance": benchmark_provenance,
                                    "probe_events": probe_events, "failed_probes": failed_probes,
                                    "missed_slots": missed_slots, "sampler_errors": sampler_errors,
                                },
                             admission_context=admission_context)

                            if memory_breached[0]:
                                reap_child_process(proc, timeout=1.0)

                            end_to_end_wall = time.perf_counter() - spawn_start
                            probe_summary = summarize_probe_latencies(
                                health_latencies,
                                job_status_latencies,
                                failed_probes=failed_probes[0],
                                missed_slots=missed_slots[0],
                            )

                            # Parse even a partial child result for diagnostics, never as success.
                            child_result = None
                            if child_out.exists():
                                try:
                                    child_result = json.loads(child_out.read_text(encoding="utf-8"))
                                except (OSError, ValueError):
                                    pass

                            status, failure_reason = classify_child_outcome(
                                retcode,
                                child_result,
                                timed_out=timed_out,
                                memory_breached=memory_breached[0],
                            )
                            if sampler_errors and not timed_out and not memory_breached[0]:
                                status, failure_reason = "monitor_failure", "; ".join(sampler_errors)

                            peak_rss = max((s["rss_bytes"] for s in samples), default=None)
                            min_avail = min((s["available_bytes"] for s in samples), default=None)
                            p95_cpu = float(np.percentile([s["system_cpu_percent"] for s in samples], 95)) if samples else None
                            peak_parent_rss = max((s["parent_api_rss_bytes"] for s in samples), default=None)

                            trial_data: dict[str, Any] = {
                                "trial_index": trial_idx,
                                "repetition": rep,
                                "threads": t,
                                "workload": w,
                                "status": status,
                                "complete": (status == "completed"),
                                "failure_reason": failure_reason,
                                "evidence_complete": (
                                    status == "completed"
                                    and idle_baseline["is_valid"]
                                    and probe_summary["is_valid"]
                                    and not settle_info.get("confounded", False)
                                ),
                                "confounded": bool(settle_info.get("confounded", False)),
                                "settle_info": settle_info,
                                "wall_seconds": None,
                                "end_to_end_wall_seconds": end_to_end_wall,
                                "spawn_seconds": spawn_seconds,
                                "import_seconds": None,
                                "warmup_seconds": None,
                                "peak_rss_bytes": peak_rss,
                                "peak_parent_api_rss_bytes": peak_parent_rss,
                                "minimum_available_bytes": min_avail,
                                "probe_summary": probe_summary,
                                "probe_events": list(probe_events),
                                "p95_health_latency_ms": probe_summary["p95_health_latency_ms"],
                                "p95_job_status_latency_ms": probe_summary["p95_job_status_latency_ms"],
                                "max_probe_latency_ms": probe_summary["max_probe_latency_ms"],
                                "p95_normalized_cpu_percent": p95_cpu,
                                "desktop_check_passed": t_desktop["passed"],
                                "desktop_observation": t_desktop.get("observation"),
                                "breach_sample": breach_sample[0],
                                "sampler_errors": list(sampler_errors),
                                "child_result": None,
                                "partial_child_result": child_result if status != "completed" else None,
                                "samples": list(samples),
                            }

                            if status == "completed":
                                trial_data.update({
                                    "wall_seconds": child_result["wall_seconds"],
                                    "import_seconds": child_result["import_seconds"],
                                    "warmup_seconds": child_result["warmup_seconds"],
                                    "child_result": child_result,
                                    "dataset_hashes": child_result.get("dataset_hashes"),
                                    "dataset_config_sha256": child_result.get("dataset_config_sha256"),
                                    "split_hashes": child_result.get("split_hashes"),
                                    "fold_hashes": child_result.get("fold_hashes"),
                                    "holdout_untouched": child_result.get("holdout_untouched"),
                                    "holdout_access_audit": child_result.get("holdout_access_audit"),
                                    "predictions_digest": child_result.get("predictions_digest"),
                                    "family_results": child_result.get("family_results"),
                                })
                                if w == "BC-small-MLP":
                                    epochs = child_result.get("epochs_trained", 0)
                                    steps = child_result.get("optimizer_steps", 0)
                                    trial_data["epochs_trained"] = epochs
                                    trial_data["best_epoch"] = child_result.get("best_epoch")
                                    trial_data["best_loss"] = child_result.get("best_loss")
                                    trial_data["optimizer_steps"] = steps
                                    trial_data["model_parameters"] = child_result.get("model_parameters")
                                    trial_data["prediction_count"] = child_result.get("prediction_count")
                                    mlp_epochs_by_t[t].append(epochs)
                                    mlp_steps_by_t[t].append(steps)

                            elig = evaluate_trial_eligibility(trial_data)
                            trial_data["eligibility"] = {
                                "is_eligible": elig.is_eligible,
                                "reasons": list(elig.reasons),
                            }
                            trials_record.append(trial_data)
                            active_trial_data = None
                            active_proc = None

                            # Incremental durable checkpointing after each trial
                            save_benchmark_checkpoint(checkpoint_path, {
                                "schema_version": 1,
                                "stage": "full",
                                "status": "in_progress",
                                "captured_at_utc": started_at,
                                "completed_trials_count": len(trials_record),
                                "total_trials": total_trials,
                                "trials": trials_record,
                                "environment_conditions": env_conditions,
                                "idle_baseline": idle_baseline,
                                "execution_provenance": benchmark_provenance,
                            }, admission_context=admission_context)

                            wall_str = f"{trial_data['wall_seconds']:.2f}s" if trial_data["wall_seconds"] is not None else "failed"
                            print(f"[{trial_idx}/{total_trials}] Rep {rep+1} T={t} {w}: status={status}, wall={wall_str}, eligible={elig.is_eligible}")
        except (KeyboardInterrupt, Exception) as exc:
            interrupted_reason = "interrupted" if isinstance(exc, KeyboardInterrupt) else f"exception: {exc}"
            if active_proc is not None and active_proc.poll() is None:
                reap_child_process(active_proc)
            if stop_monitor is not None:
                stop_monitor.set()
            if active_trial_data is not None:
                partial_res = None
                if active_child_out is not None and active_child_out.exists():
                    try:
                        partial_res = json.loads(active_child_out.read_text(encoding="utf-8"))
                    except Exception:
                        pass
                active_trial_data["status"] = "cancelled" if isinstance(exc, KeyboardInterrupt) else "crashed"
                active_trial_data["complete"] = False
                active_trial_data["failure_reason"] = f"Benchmark aborted: {interrupted_reason}"
                active_trial_data["partial_child_result"] = partial_res
                active_trial_data["samples"] = list(active_samples)
                active_trial_data["probe_events"] = list(probe_events)
                active_trial_data["failed_probes"] = failed_probes[0]
                active_trial_data["missed_slots"] = missed_slots[0]
                active_trial_data["sampler_errors"] = list(sampler_errors)
                trials_record.append(active_trial_data)
            save_benchmark_checkpoint(checkpoint_path, {
                "schema_version": 1,
                "stage": "full",
                "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                "aborted_reason": interrupted_reason,
                "captured_at_utc": started_at,
                "completed_trials_count": len([tr for tr in trials_record if tr.get("status") == "completed"]),
                "total_trials": total_trials,
                "trials": trials_record,
                "environment_conditions": env_conditions,
                "idle_baseline": idle_baseline,
                "execution_provenance": benchmark_provenance,
            }, admission_context=admission_context)
            raise

        # Post-trial work equivalence audit across all completed trials
        work_audit = audit_work_equivalence(trials_record)
        for tr in trials_record:
            if tr["status"] == "completed":
                re_elig = evaluate_trial_eligibility(tr, work_equivalence_audit=work_audit)
                tr["eligibility"] = {
                    "is_eligible": re_elig.is_eligible,
                    "reasons": list(re_elig.reasons),
                }

        # Post-trial analysis across threads
        workload_medians: dict[int, dict[str, float]] = {}
        workload_summary: dict[str, dict[int, dict[str, Any]]] = {w: {} for w in workload_names}
        noise_flags: dict[int, dict[str, bool]] = {t: {} for t in threads_list}
        eligible_threads: list[int] = []
        overall_peak_rss = 0
        overall_min_ram = psutil.virtual_memory().total

        for t in threads_list:
            t_trials = [tr for tr in trials_record if tr["threads"] == t]
            all_eligible = len(t_trials) == (len(workload_names) * repetitions) and all(tr["eligibility"]["is_eligible"] for tr in t_trials)
            workload_medians[t] = {}

            for w in workload_names:
                w_trials = [tr for tr in t_trials if tr["workload"] == w and tr["status"] == "completed" and tr["wall_seconds"] is not None]
                runtimes = [tr["wall_seconds"] for tr in w_trials]
                if len(runtimes) >= 3:
                    w_metrics = compute_workload_metrics(runtimes)
                    workload_medians[t][w] = w_metrics.median
                    noise_flags[t][w] = w_metrics.is_noisy
                    med = w_metrics.median
                    iqr = w_metrics.iqr
                    iqr_ratio = w_metrics.iqr_ratio
                    is_noisy = w_metrics.is_noisy
                else:
                    noise_flags[t][w] = True
                    med = iqr = iqr_ratio = None
                    is_noisy = True

                w_peak_rss = max((tr["peak_rss_bytes"] for tr in t_trials if tr["workload"] == w and tr["peak_rss_bytes"] is not None), default=0)
                overall_peak_rss = max(overall_peak_rss, w_peak_rss)
                w_min_ram = min((tr["minimum_available_bytes"] for tr in t_trials if tr["workload"] == w and tr["minimum_available_bytes"] is not None), default=0)
                overall_min_ram = min(overall_min_ram, w_min_ram)

                workload_summary[w][t] = {
                    "runtimes": runtimes,
                    "median": med,
                    "iqr": iqr,
                    "iqr_ratio": iqr_ratio,
                    "is_noisy": is_noisy,
                    "peak_rss_bytes": w_peak_rss,
                    "minimum_available_bytes": w_min_ram,
                }

            if all_eligible:
                eligible_threads.append(t)

        thread_decision = select_thread_configuration(workload_medians, eligible_threads, noise_flags=noise_flags)

        memory_decision = select_memory_budget(
            peak_rss_bytes=overall_peak_rss,
            min_available_ram_bytes=overall_min_ram,
            provisional_cap_bytes=4 * 1024 * 1024 * 1024,
            prerequisites_met=False,  # Retain provisional 4 GiB until all prerequisites are formally met
        )

        all_desktop_verified = all(
            validate_desktop_observation(desktop_obs_map.get(t), t)["passed"] is True
            for t in threads_list
        )

        save_benchmark_checkpoint(checkpoint_path, {
            "schema_version": 1,
            "stage": "full",
            "status": "completed",
            "captured_at_utc": started_at,
            "completed_trials_count": len([tr for tr in trials_record if tr.get("status") == "completed"]),
            "total_trials": total_trials,
            "trials": trials_record,
            "environment_conditions": env_conditions,
            "idle_baseline": idle_baseline,
            "execution_provenance": benchmark_provenance,
            "work_equivalence_audit": work_audit,
        }, admission_context=admission_context)

        return {
            "schema_version": 1,
            "stage": "full",
            "status": "completed",
            "captured_at_utc": started_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": {
                "threads_evaluated": threads_list,
                "repetitions": repetitions,
                "total_measured_trials": len(trials_record),
                "rotation_applied": True,
                "model_seed": 42,
                "split_seed": 42,
                "provisional_thread_cap": 4,
                "provisional_rss_cap_bytes": 4 * 1024 * 1024 * 1024,
                "provisional_system_reserve_bytes": 4 * 1024 * 1024 * 1024,
            },
            "environment_conditions": env_conditions,
            "execution_provenance": benchmark_provenance,
            "idle_baseline": idle_baseline,
            "work_equivalence_audit": work_audit,
            "desktop_check": {
                "status": "verified" if all_desktop_verified else "unverified",
                "observations_by_thread": {
                    t: validate_desktop_observation(desktop_obs_map.get(t), t) for t in threads_list
                },
            },
            "trials": trials_record,
            "workload_summary": workload_summary,
            "eligible_threads": eligible_threads,
            "thread_selection": {
                "selected_threads": thread_decision.selected_threads,
                "reference_threads": thread_decision.reference_threads,
                "aggregate_geometric_means": thread_decision.aggregate_geometric_means,
                "per_workload_ratios": thread_decision.per_workload_ratios,
                "decision_reason": thread_decision.decision_reason,
            },
            "memory_selection": {
                "selected_bytes": memory_decision.selected_bytes,
                "recommended_gib": memory_decision.recommended_gib,
                "observed_peak_bytes": memory_decision.observed_peak_bytes,
                "headroom_preserved": memory_decision.headroom_preserved,
                "exceeds_provisional_cap": memory_decision.exceeds_provisional_cap,
                "prerequisites_met": memory_decision.prerequisites_met,
                "status": memory_decision.status,
                "rounding_note": memory_decision.rounding_note,
            },
        }
    except (KeyboardInterrupt, Exception) as exc:
        if not checkpoint_path.exists():
            save_benchmark_checkpoint(checkpoint_path, {
            "schema_version": 1,
            "stage": "full",
            "status": "cancelled" if isinstance(exc, KeyboardInterrupt) else "interrupted",
            "failure_reason": str(exc) if not isinstance(exc, KeyboardInterrupt) else "Benchmark execution was cancelled by user",
            "captured_at_utc": started_at,
            "interrupted_at_utc": datetime.now(timezone.utc).isoformat(),
            "completed_trials_count": len(trials_record),
            "total_trials": total_trials,
            "trials": trials_record,
            "environment_conditions": env_conditions,
            "idle_baseline": idle_baseline,
            }, admission_context=admission_context)
        raise
    finally:
        if api_server is not None:
            api_server.close()
        shutil.rmtree(scratch_dir, ignore_errors=True)


def _benchmark_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def get_benchmark_provenance() -> dict[str, Any]:
    from ml.tracking.manifest import execution_provenance
    prov = execution_provenance()
    root = _benchmark_repo_root()
    try:
        proc = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "-z"],
            cwd=root, capture_output=True, check=True, timeout=5,
        )
        untracked_files = []
        for raw_path in proc.stdout.split(b"\0"):
            if not raw_path:
                continue
            rel_path = os.fsdecode(raw_path)
            path = root / rel_path
            if path.suffix == ".py":
                untracked_files.append((rel_path, hashlib.sha256(path.read_bytes()).hexdigest()))
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Cannot capture untracked Python provenance") from exc
    code = prov.get("code") or {}
    if (not code.get("revision") or code["revision"] == "unversioned"
            or not isinstance(code.get("dirty"), bool)
            or not code.get("tracked_diff_sha256") or not prov.get("lock_sha256")):
        raise RuntimeError("Cannot capture complete benchmark provenance")
    untracked_files.sort()
    untracked_payload = json.dumps(untracked_files, sort_keys=True)
    prov["untracked_files"] = untracked_files
    prov["untracked_files_digest"] = hashlib.sha256(untracked_payload.encode("utf-8")).hexdigest()
    return prov


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["initial", "seeds", "full", "worker"], default="initial")
    parser.add_argument("--authorized-full-batch", action="store_true", default=False)
    parser.add_argument("--threads", nargs="+", type=int, choices=[2, 4, 6], default=[4])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--workload", choices=["BC-classical", "Housing-classical", "BC-small-MLP"], default=None)
    parser.add_argument("--repetition", type=int, default=0)
    parser.add_argument("--scratch-dir", type=str, default=None)
    parser.add_argument("--output-file", type=str, default=None)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--require-start-permit", action="store_true")
    args = parser.parse_args(argv)

    if args.stage == "worker":
        if args.require_start_permit:
            await_start_permit()
        run_worker(args)
        return

    primary_threads = args.threads[0] if isinstance(args.threads, list) else args.threads
    os.environ["OMP_NUM_THREADS"] = "1"
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(primary_threads)

    settings = load_settings()
    config = TrialConfig(limits=ResourceLimits(compute_threads=primary_threads))
    output = settings.app_home / "benchmarks"
    output.mkdir(parents=True, exist_ok=True)
    if output.resolve() != output.absolute():
        raise ValueError("Benchmark directory cannot be redirected")

    lock_name = f"{args.stage}.lock"
    lock = output / lock_name
    collector_repository = None
    collector_token = None
    collector_created = None
    if args.stage == "full":
        # Check legacy locks before opening metadata; missing evidence never clears one.
        try:
            lock.stat()
        except FileNotFoundError:
            pass
        except OSError:
            parser.exit(1, "Collector lock state is unavailable.\n")
        else:
            parser.exit(1, "A full collector lock exists; retain it for recovery review.\n")
        from apps.api.database.repository import ConflictError, JobRepository
        collector_repository = JobRepository(settings.app_home / "metadata.sqlite3")
        collector_token = uuid.uuid4().hex
        collector_created = psutil.Process().create_time()
        try:
            collector_repository.reserve_collector(lock, collector_token, os.getpid(), collector_created)
        except (FileExistsError, ConflictError):
            parser.exit(1, "Collector admission is occupied or unverified.\n")
        descriptor = None
    else:
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            parser.exit(1, f"A {args.stage} probe lock exists. Retain it for review.\n")

    full_collector_completed = False
    full_collector_entered = False
    try:
        if descriptor is not None:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump({"pid": os.getpid(), "process_created": psutil.Process().create_time(),
                           "created_at_utc": datetime.now(timezone.utc).isoformat()}, handle)
                handle.flush()
                os.fsync(handle.fileno())
        from scripts.profile_hardware import _probe, build_inventory

        repository = Path(__file__).resolve().parents[1]
        inventory = build_inventory(repository)
        dirty = _probe(["git", "status", "--porcelain", "--untracked-files=normal"], repository)

        if args.stage == "seeds":
            report = run_seed_study(config, output)
            report_prefix = "seeds"
        elif args.stage == "full":
            t_list = args.threads if isinstance(args.threads, list) else [args.threads]
            full_collector_entered = True
            try:
                report = run_full_benchmark(t_list, args.repetitions, output, authorized=args.authorized_full_batch)
            except FullCollectorGuardError:
                full_collector_completed = True  # Guard rejects before child launch.
                raise
            full_collector_completed = True
            report_prefix = "full"
        else:
            report = run_initial_probe(config, output)
            report_prefix = "initial"

        report["execution_provenance"] = get_benchmark_provenance()
        report["inventory"] = inventory
        report["code_dirty"] = bool(dirty.get("value")) if dirty["status"] == "observed" else None

        destination = output / f"{report_prefix}-{uuid.uuid4().hex}.json"
        with destination.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")

        if args.stage == "full":
            summary = {
                "stage": "full",
                "status": report["status"],
                "report_path": str(destination),
                "total_measured_trials": report["protocol"]["total_measured_trials"],
                "eligible_threads": report["eligible_threads"],
                "thread_selection": report["thread_selection"],
                "memory_selection": report["memory_selection"],
                "workload_medians": {
                    w: {t: round(data[t]["median"], 3) if data[t]["median"] is not None else None for t in data}
                    for w, data in report["workload_summary"].items()
                },
            }
            print(json.dumps(summary, indent=2))
        elif args.stage == "seeds":
            summary = {
                "stage": report["stage"],
                "status": report["status"],
                "report_path": str(destination),
                "configuration": report["configuration"],
                "seed_interpretation": report["seed_interpretation"],
                "study_summary": {
                    task: {
                        fam: data["variation"]
                        for fam, data in fams.items()
                    }
                    for task, fams in report["study_results"].items()
                },
                "frozen_day_21_preparation": report["frozen_day_21_preparation"],
                "resources": {
                    "wall_seconds": report["resources"]["wall_seconds"],
                    "cpu_seconds": report["resources"]["cpu_seconds"],
                    "peak_rss_bytes": report["resources"]["peak_rss_bytes"],
                    "normalized_cpu_percent": report["resources"]["normalized_cpu_percent"],
                },
            }
            print(json.dumps(summary, indent=2))
        else:
            print(json.dumps({"report_path": str(destination), "resources": report["resources"],
                              "parser": report["parser"], "performance_decision": report["performance_decision"]}, indent=2))
    finally:
        # An exceptional full run may have left an unverified child. Retain the
        # lock until an identity-safe recovery protocol can reconcile it.
        if args.stage != "full" or not full_collector_entered or full_collector_completed:
            if args.stage == "full":
                assert collector_repository is not None and collector_token is not None and collector_created is not None
                collector_repository.release_collector(lock, collector_token, os.getpid(), collector_created)
            else:
                try:
                    lock.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
