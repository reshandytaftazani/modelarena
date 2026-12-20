"""End-to-end reproducible demo runner for ModelArena's named example datasets.

Reuses the production upload, training-only profiling, immutable split/fold,
spawned-worker CV, MLflow tracking, CV-only winner selection, full-train refit,
one-time holdout evaluation, and offline ZIP report pipeline.

Never triggers network downloads: California Housing must be prepared first via
``scripts/fetch_examples.py --dataset california-housing --accept-download``.
Never bypasses the one-time holdout evaluation lock.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from typing import Any
from uuid import uuid4

from ml.contracts import (
    DatasetConfig,
    FeatureColumn,
    FeatureSchema,
    FeatureType,
    ResourceLimits,
    TaskType,
)
from ml.tracking.manifest import file_digest

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "examples"
DEFAULT_DEMO_ROOT = REPO_ROOT / "artifacts" / "demos"
DEFAULT_CONFIGS: dict[str, Path] = {
    "breast-cancer": REPO_ROOT / "experiments" / "configs" / "breast_cancer.json",
    "california-housing": REPO_ROOT / "experiments" / "configs" / "california_housing.json",
    "bank-marketing": REPO_ROOT / "experiments" / "configs" / "bank_marketing.json",
}

EXPECTED_FAMILIES: dict[TaskType, tuple[str, ...]] = {
    TaskType.BINARY_CLASSIFICATION: (
        "dummy",
        "logistic",
        "random_forest",
        "hist_gradient_boosting",
        "mlp",
    ),
    TaskType.REGRESSION: (
        "dummy",
        "ridge",
        "random_forest",
        "hist_gradient_boosting",
        "mlp",
    ),
}

EXPECTED_PRIMARY_DIRECTIONS: dict[TaskType, dict[str, str]] = {
    TaskType.BINARY_CLASSIFICATION: {
        "f1": "maximize",
        "average_precision": "maximize",
    },
    TaskType.REGRESSION: {
        "rmse": "minimize",
        "mae": "minimize",
    },
}


class OfflineDatasetMissingError(FileNotFoundError):
    """Raised when an example dataset requiring explicit fetch is not cached."""


class HoldoutScopeConsumedError(RuntimeError):
    """Raised when the target app_home already has a reserved or consumed holdout scope."""


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".tmp-{path.name}.{os.getpid()}"
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def load_demo_config(config_path: Path) -> tuple[dict[str, Any], DatasetConfig]:
    """Load and validate a frozen demo configuration against repo contracts."""
    resolved = Path(config_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Demo config not found: {resolved}")
    cfg = json.loads(resolved.read_text(encoding="utf-8"))
    if cfg.get("schema_version") != 1:
        raise ValueError("Unsupported demo config schema_version")
    dataset_key = cfg.get("dataset_key")
    if dataset_key not in DEFAULT_CONFIGS:
        raise ValueError(f"Unsupported dataset_key in config: {dataset_key}")

    task = TaskType(cfg["task_type"])
    raw_features = cfg.get("features")
    if not isinstance(raw_features, list) or not raw_features:
        raise ValueError("Demo config must declare a nonempty features list")
    feature_columns = tuple(
        FeatureColumn(str(col["name"]), FeatureType(col["dtype"]))
        for col in raw_features
    )
    dataset_config = DatasetConfig(
        task=task,
        target=str(cfg["target_column"]),
        features=FeatureSchema(feature_columns),
        positive_label=cfg.get("positive_label"),
        acknowledge_duplicates=bool(cfg.get("acknowledge_duplicates", False)),
    )

    raw_excluded = cfg.get("excluded_columns", [])
    if not isinstance(raw_excluded, list) or any(
        not isinstance(col, str) or not col.strip() for col in raw_excluded
    ):
        raise ValueError("Demo config excluded_columns must be a list of nonempty strings")
    if len(set(raw_excluded)) != len(raw_excluded):
        raise ValueError("Demo config excluded_columns must be unique")
    selected_names = {col.name for col in feature_columns}
    if any(col in selected_names or col == dataset_config.target for col in raw_excluded):
        raise ValueError("Demo config excluded_columns must not overlap features or target_column")

    primary_metric = cfg.get("primary_metric")
    valid_metrics = EXPECTED_PRIMARY_DIRECTIONS[task]
    if primary_metric not in valid_metrics:
        raise ValueError(f"Unsupported primary_metric '{primary_metric}' for task '{task.value}'")
    if cfg.get("metric_direction") != valid_metrics[primary_metric]:
        raise ValueError("Config metric_direction does not match primary_metric")

    families = tuple(cfg.get("model_families", ()))
    if families != EXPECTED_FAMILIES[task]:
        raise ValueError(
            f"Config model_families {families!r} must match required families {EXPECTED_FAMILIES[task]!r}"
        )

    if cfg.get("holdout_fraction") != 0.2:
        raise ValueError("Policy v1 requires holdout_fraction == 0.2")
    if cfg.get("cv_folds") != 5:
        raise ValueError("Named demos require 5-fold cross-validation")

    for seed_key in ("split_seed", "model_seed"):
        seed_val = cfg.get(seed_key)
        if type(seed_val) is not int or not 0 <= seed_val < 2**32:
            raise ValueError(f"Invalid {seed_key} in demo config")

    mlp = cfg.get("mlp_baseline") or {}
    expected_loss = "BCEWithLogitsLoss" if task == TaskType.BINARY_CLASSIFICATION else "MSELoss"
    if (
        mlp.get("hidden_dims") != [64, 32]
        or mlp.get("activation") != "ReLU"
        or mlp.get("optimizer") != "Adam"
        or mlp.get("learning_rate") != 0.001
        or mlp.get("batch_size") != 32
        or mlp.get("early_stopping_patience") != 10
        or mlp.get("max_epochs") != 100
        or mlp.get("loss") != expected_loss
    ):
        raise ValueError("Demo config mlp_baseline does not match the frozen baseline contract")

    policy = cfg.get("resource_policy") or {}
    threads = policy.get("compute_threads")
    rss_bytes = policy.get("child_rss_bytes")
    if type(threads) is not int or threads not in (2, 4, 6):
        raise ValueError("Config resource_policy.compute_threads must be 2, 4 or 6")
    if type(rss_bytes) is not int or rss_bytes <= 0:
        raise ValueError("Config resource_policy.child_rss_bytes must be a positive integer")
    if not isinstance(policy.get("resource_policy_status"), str) or not policy["resource_policy_status"].strip():
        raise ValueError("Config resource_policy.resource_policy_status must be nonempty")

    return cfg, dataset_config


def resolve_offline_dataset(
    dataset: str,
    cfg: dict[str, Any],
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[Path, dict[str, Any] | None]:
    """Locate the offline CSV; never initiate network downloads during a demo."""
    from scripts.fetch_examples import DATASET_SPECS, prepare_example_dataset, verify_cached_example

    if dataset not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    resolved_cache = Path(cache_dir).resolve()
    csv_filename = str(cfg.get("csv_filename") or DATASET_SPECS[dataset]["csv_filename"])
    csv_path = resolved_cache / csv_filename
    manifest_path = resolved_cache / DATASET_SPECS[dataset]["manifest_filename"]

    if csv_path.is_file() and not csv_path.is_symlink():
        if manifest_path.is_file():
            verified_csv, manifest = verify_cached_example(dataset, resolved_cache)
            return verified_csv, manifest
        return csv_path, None

    if cfg.get("requires_download", False):
        raise OfflineDatasetMissingError(
            f"Offline dataset '{dataset}' was not found at '{csv_path}'. "
            "Automatic downloads during demos are disabled. Prepare the offline cache first:\n"
            f"  uv run --locked python -m scripts.fetch_examples --dataset {dataset} --accept-download"
        )

    # Bundled offline dataset (breast-cancer): materialize deterministic CSV without network access.
    prepared = prepare_example_dataset(
        dataset,
        cache_dir=resolved_cache,
        accept_download=False,
        force=False,
    )
    return Path(prepared["csv_path"]), prepared["manifest"]


def _verify_mlp_curves(mlp_candidate: dict[str, Any], expected_folds: int) -> list[dict[str, Any]]:
    folds = mlp_candidate.get("folds") or []
    if len(folds) != expected_folds:
        raise RuntimeError(f"MLP candidate has {len(folds)} folds; expected {expected_folds}")
    evidence: list[dict[str, Any]] = []
    for fold in folds:
        curve = fold.get("loss_curve")
        if not isinstance(curve, list) or not curve:
            raise RuntimeError(f"MLP fold {fold.get('fold_index')} is missing training/validation loss curves")
        for point in curve:
            train_loss = point.get("train_loss")
            val_loss = point.get("val_loss")
            if (
                train_loss is None
                or val_loss is None
                or not math.isfinite(float(train_loss))
                or not math.isfinite(float(val_loss))
            ):
                raise RuntimeError(f"MLP fold {fold.get('fold_index')} contains non-finite loss curve values")
        evidence.append({
            "fold_index": fold["fold_index"],
            "best_epoch": fold["best_epoch"],
            "epochs_trained": fold["epochs_trained"],
            "stop_reason": fold["stop_reason"],
            "loss_curve_points": len(curve),
            "final_train_loss": float(curve[-1]["train_loss"]),
            "final_val_loss": float(curve[-1]["val_loss"]),
        })
    return evidence


def run_demo(
    dataset: str,
    *,
    config_path: Path | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    app_home: Path | None = None,
    report_out: Path | None = None,
    summary_out: Path | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """Execute the full leakage-safe ModelArena workflow on a named example dataset."""
    if dataset not in DEFAULT_CONFIGS:
        raise ValueError(f"Unsupported demo dataset: {dataset}")

    started = perf_counter()
    resolved_config = Path(config_path).resolve() if config_path is not None else DEFAULT_CONFIGS[dataset]
    cfg, dataset_config = load_demo_config(resolved_config)
    if cfg["dataset_key"] != dataset:
        raise ValueError(f"Config dataset_key '{cfg['dataset_key']}' does not match --dataset '{dataset}'")

    # Fail cleanly on missing offline cache before creating any runtime directories or DBs.
    csv_path, cache_manifest = resolve_offline_dataset(dataset, cfg, cache_dir=cache_dir)

    from apps.api.database.repository import JobRepository
    from apps.api.services.datasets import publish_upload, upload_root
    from apps.api.services.finalization import get_finalization_status, reserve
    from apps.api.services.leaderboard import get_candidate, get_leaderboard
    from apps.api.services.reports import build_report, verify_report_zip
    from apps.api.services.workflow import configure, create_experiment
    from apps.api.settings import Settings
    from apps.api.workers.supervisor import WorkerSupervisor

    policy = cfg["resource_policy"]
    effective_threads = int(threads) if threads is not None else int(policy["compute_threads"])
    limits = ResourceLimits(
        compute_threads=effective_threads,
        child_rss_bytes=int(policy["child_rss_bytes"]),
        max_epochs=int(cfg["mlp_baseline"]["max_epochs"]),
    )

    if app_home is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target_home = (DEFAULT_DEMO_ROOT / dataset / f"{stamp}-{uuid4().hex[:8]}").resolve()
    else:
        target_home = Path(app_home).resolve()

    settings = Settings(app_home=target_home, limits=limits)
    settings.app_home.mkdir(parents=True, exist_ok=True)
    repository = JobRepository(settings.metadata_path)

    # 1. Ingest offline CSV via production upload service (computes raw + canonical SHA-256).
    staged_csv = upload_root(repository) / f"staging-demo-{uuid4().hex}.csv"
    try:
        shutil.copyfile(csv_path, staged_csv)
        upload_info = publish_upload(repository, staged_csv, limits)
    finally:
        staged_csv.unlink(missing_ok=True)

    declared_excluded = tuple(cfg.get("excluded_columns") or ())
    if declared_excluded:
        uploaded_columns = set(upload_info["columns"])
        missing_excluded = [col for col in declared_excluded if col not in uploaded_columns]
        if missing_excluded:
            raise ValueError(
                f"Uploaded dataset is missing declared excluded_columns: {missing_excluded}"
            )

    # 2. Configure dataset, compute training-only profile, create immutable 80/20 + 5-fold split.
    config_info = configure(
        repository,
        upload_info["dataset_id"],
        dataset_config,
        int(cfg["split_seed"]),
        limits,
    )
    if declared_excluded:
        profile_features = {f["name"] for f in config_info["profile"]["features"]}
        leaked_excluded = [col for col in declared_excluded if col in profile_features]
        if leaked_excluded:
            raise RuntimeError(
                f"Excluded columns unexpectedly appeared in training profile: {leaked_excluded}"
            )
    if config_info["holdout_lock"] is not None:
        raise HoldoutScopeConsumedError(
            f"Holdout scope for '{dataset}' is already '{config_info['holdout_lock']}' in '{settings.app_home}'. "
            "Refusing to reevaluate a locked holdout scope; use a fresh --app-home."
        )

    # 3. Create experiment bound to the frozen configuration and preselected primary metric.
    experiment_id = create_experiment(
        repository,
        config_info["configuration_id"],
        str(cfg["primary_metric"]),
        int(cfg["model_seed"]),
        limits,
    )

    with repository._connection() as db:
        split_row = db.execute(
            "SELECT s.manifest_sha256, s.manifest_json "
            "FROM experiments e "
            "JOIN configurations c ON c.configuration_id = e.configuration_id "
            "JOIN splits s ON s.split_id = c.split_id "
            "WHERE e.experiment_id = ?",
            (experiment_id,),
        ).fetchone()
    if split_row is None:
        raise RuntimeError("Persisted split manifest was not found for created experiment")
    split_manifest = json.loads(split_row["manifest_json"])
    if split_manifest.get("fold_count") != int(cfg["cv_folds"]):
        raise RuntimeError(
            f"Expected {cfg['cv_folds']} CV folds, got {split_manifest.get('fold_count')}"
        )

    # 4. Run 5-fold CV across all 5 required model families in a spawned production worker.
    cv_job = repository.enqueue_cv(experiment_id, f"demo-cv-{experiment_id}")
    worker = WorkerSupervisor(
        repository,
        limits=limits,
        workload="classical",
        load_from_storage=True,
        claim_all=True,
        owner_token=f"demo-worker-{uuid4().hex}",
    )
    cv_done = worker.run_once()
    if cv_done is None or cv_done.job_id != cv_job.job_id or cv_done.state != "completed":
        raise RuntimeError(
            f"CV job did not complete cleanly: state={getattr(cv_done, 'state', None)}, "
            f"error={getattr(cv_done, 'safe_error', None)}"
        )

    # 5. Inspect CV leaderboard, verify all 5 families, verify Dummy baseline is beaten.
    leaderboard = get_leaderboard(repository, experiment_id)
    if leaderboard.unranked:
        unranked_names = [entry.family for entry in leaderboard.unranked]
        raise RuntimeError(f"Unranked/failed candidates in CV suite: {unranked_names}")
    expected_family_set = set(cfg["model_families"])
    actual_family_set = {entry.family for entry in leaderboard.ranked}
    if actual_family_set != expected_family_set:
        raise RuntimeError(
            f"Ranked families {sorted(actual_family_set)} do not match expected {sorted(expected_family_set)}"
        )

    dummy_entry = next(entry for entry in leaderboard.ranked if entry.family == "dummy")
    winner_entry = leaderboard.ranked[0]
    if (
        winner_entry.family == "dummy"
        or winner_entry.baseline_delta is None
        or not math.isfinite(winner_entry.baseline_delta)
        or winner_entry.baseline_delta <= 0.0
    ):
        raise RuntimeError(
            f"CV winner '{winner_entry.family}' failed to beat Dummy baseline on '{leaderboard.primary_metric}'"
        )
    if leaderboard.direction == "maximize" and not (winner_entry.mean > dummy_entry.mean):
        raise RuntimeError("CV winner score is not strictly greater than Dummy baseline")
    if leaderboard.direction == "minimize" and not (winner_entry.mean < dummy_entry.mean):
        raise RuntimeError("CV winner score is not strictly lower than Dummy baseline")

    # 6. Verify MLP training/validation loss curves exist for every fold.
    mlp_entry = next(entry for entry in leaderboard.ranked if entry.family == "mlp")
    mlp_candidate = get_candidate(repository, mlp_entry.candidate_id)
    mlp_evidence = _verify_mlp_curves(mlp_candidate, int(cfg["cv_folds"]))

    # 7. Verify MLflow run IDs and CV manifest/results SHA-256 checksums.
    with repository._connection() as db:
        cand_rows = db.execute(
            "SELECT candidate_id, family, status, bundle_path, bundle_sha256, mlflow_run_id "
            "FROM candidates WHERE job_id = ? ORDER BY family",
            (cv_job.job_id,),
        ).fetchall()
    if len(cand_rows) != len(cfg["model_families"]):
        raise RuntimeError("Persisted candidate count does not match expected model families")
    candidate_run_ids: dict[str, str] = {}
    bundle_paths: set[str] = set()
    bundle_shas: set[str] = set()
    for row in cand_rows:
        if not row["mlflow_run_id"] or not row["bundle_path"] or not row["bundle_sha256"]:
            raise RuntimeError(f"Missing MLflow run ID or bundle metadata for candidate '{row['family']}'")
        candidate_run_ids[row["family"]] = row["mlflow_run_id"]
        bundle_paths.add(row["bundle_path"])
        bundle_shas.add(row["bundle_sha256"])
    if len(bundle_paths) != 1 or len(bundle_shas) != 1:
        raise RuntimeError("Inconsistent bundle path or manifest checksum across CV candidates")

    cv_bundle_dir = Path(next(iter(bundle_paths))).resolve()
    cv_manifest_sha = next(iter(bundle_shas))
    cv_manifest_path = cv_bundle_dir / "manifest.json"
    cv_results_path = cv_bundle_dir / "results.json"
    if file_digest(cv_manifest_path) != cv_manifest_sha:
        raise RuntimeError("CV manifest.json SHA-256 mismatch")
    cv_manifest = json.loads(cv_manifest_path.read_text(encoding="utf-8"))
    cv_results_sha = cv_manifest["artifact_sha256"]["results.json"]
    if file_digest(cv_results_path) != cv_results_sha:
        raise RuntimeError("CV results.json SHA-256 mismatch")
    mlflow_ids = cv_manifest.get("mlflow_run_ids") or {}
    if not mlflow_ids.get("parent") or not settings.mlflow_database_path.is_file():
        raise RuntimeError("MLflow parent run ID or local tracking database is missing")
    for fam in cfg["model_families"]:
        fam_mlflow = (mlflow_ids.get("candidates") or {}).get(fam) or {}
        if fam_mlflow.get("run_id") != candidate_run_ids[fam]:
            raise RuntimeError(f"MLflow candidate run_id mismatch for '{fam}'")
        if len(fam_mlflow.get("folds") or {}) != int(cfg["cv_folds"]):
            raise RuntimeError(f"Missing MLflow fold run IDs for '{fam}'")

    # 8. Select CV winner strictly from CV leaderboard, reserve holdout, refit & evaluate once.
    winner_candidate = get_candidate(repository, winner_entry.candidate_id)
    winner_digest = winner_candidate.get("candidate_digest")
    if not isinstance(winner_digest, str) or len(winner_digest) != 64:
        raise RuntimeError("CV winner candidate is missing a valid 64-character candidate_digest")

    selection, fin_job = reserve(
        repository,
        experiment_id,
        winner_entry.candidate_id,
        winner_digest,
        acknowledge=True,
        idempotency_key=f"demo-fin-{experiment_id}",
    )
    if fin_job is None:
        raise RuntimeError("Finalization reservation did not enqueue a finalization job")

    fin_done = worker.run_once()
    if fin_done is None or fin_done.job_id != fin_job.job_id or fin_done.state != "completed":
        raise RuntimeError(
            f"Finalization job did not complete cleanly: state={getattr(fin_done, 'state', None)}, "
            f"error={getattr(fin_done, 'safe_error', None)}"
        )

    fin_status = get_finalization_status(repository, experiment_id)
    if fin_status.get("state") != "evaluated" or not fin_status.get("result"):
        raise RuntimeError(f"Expected evaluated finalization state, got '{fin_status.get('state')}'")
    fin_record = repository.get_finalization(selection.scope_id) or {}

    # 9. Generate and verify the standalone offline ZIP report.
    target_report = (
        Path(report_out).resolve()
        if report_out is not None
        else settings.app_home / "reports" / f"modelarena-demo-{dataset}.zip"
    )
    report_zip_path = build_report(repository, experiment_id, target_report)
    verified_report = verify_report_zip(report_zip_path)
    report_zip_sha256 = file_digest(report_zip_path)

    total_wall_seconds = perf_counter() - started
    final_result = fin_status["result"]
    final_metrics_bundle = final_result.get("metrics") or {}

    summary: dict[str, Any] = {
        "schema_version": 1,
        "dataset_key": dataset,
        "dataset_name": cfg["dataset_name"],
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(resolved_config),
        "csv_path": str(csv_path),
        "cache_manifest_raw_sha256": cache_manifest.get("raw_sha256") if cache_manifest else None,
        "app_home": str(settings.app_home),
        "report_zip_path": str(report_zip_path),
        "report_zip_sha256": report_zip_sha256,
        "total_wall_seconds": round(total_wall_seconds, 3),
        "resource_policy": {
            "compute_threads": limits.compute_threads,
            "memory_limit_gib": round(limits.child_rss_bytes / (1024**3), 2),
            "child_rss_bytes": limits.child_rss_bytes,
            "resource_policy_status": policy["resource_policy_status"],
        },
        "dataset": {
            "dataset_id": upload_info["dataset_id"],
            "raw_sha256": upload_info["raw_sha256"],
            "canonical_sha256": upload_info["canonical_sha256"],
            "row_count": upload_info["row_count"],
            "column_count": len(upload_info["columns"]),
            "byte_count": upload_info["byte_count"],
            "excluded_columns": list(declared_excluded),
        },
        "profile_training_only": {
            "partition": config_info["profile"]["partition"],
            "row_count": config_info["profile"]["row_count"],
            "feature_count": config_info["profile"]["feature_count"],
            "warning_count": len(config_info["profile"]["warnings"]),
        },
        "split": {
            "split_sha256": split_row["manifest_sha256"],
            "split_seed": split_manifest["split_seed"],
            "algorithm": split_manifest["algorithm"],
            "fold_count": split_manifest["fold_count"],
            "train_rows": len(split_manifest["train_row_ids"]),
            "holdout_rows": len(split_manifest["holdout_row_ids"]),
        },
        "experiment": {
            "experiment_id": experiment_id,
            "configuration_id": config_info["configuration_id"],
            "task": cfg["task_type"],
            "target": cfg["target_column"],
            "primary_metric": leaderboard.primary_metric,
            "direction": leaderboard.direction,
            "model_seed": int(cfg["model_seed"]),
            "cv_job_id": cv_job.job_id,
            "finalization_job_id": fin_job.job_id,
        },
        "cv_leaderboard": [
            {
                "rank": rank,
                "family": entry.family,
                "candidate_id": entry.candidate_id,
                "mean": entry.mean,
                "std": entry.std,
                "baseline_delta": entry.baseline_delta,
                "mean_fit_seconds": entry.mean_fit_seconds,
                "tied": entry.tied,
                "mlflow_run_id": candidate_run_ids[entry.family],
            }
            for rank, entry in enumerate(leaderboard.ranked, start=1)
        ],
        "baseline_check": {
            "primary_metric": leaderboard.primary_metric,
            "direction": leaderboard.direction,
            "dummy_mean": dummy_entry.mean,
            "winner_family": winner_entry.family,
            "winner_mean": winner_entry.mean,
            "baseline_delta": winner_entry.baseline_delta,
            "beats_dummy": True,
        },
        "mlp_evidence": {
            "candidate_id": mlp_entry.candidate_id,
            "mlflow_run_id": candidate_run_ids["mlp"],
            "folds": mlp_evidence,
        },
        "tracking_evidence": {
            "mlflow_database_path": str(settings.mlflow_database_path),
            "mlflow_parent_run_id": mlflow_ids["parent"],
            "candidate_run_ids": candidate_run_ids,
            "cv_manifest_sha256": cv_manifest_sha,
            "cv_results_sha256": cv_results_sha,
            "final_manifest_sha256": fin_record.get("result_checksum"),
        },
        "final_evaluation": {
            "state": fin_status["state"],
            "finalization_id": selection.finalization_id,
            "scope_id": selection.scope_id,
            "selected_family": selection.family,
            "selected_candidate_id": selection.candidate_id,
            "candidate_digest": selection.candidate_digest,
            "epoch_budget": final_result.get("epoch_budget"),
            "evaluation_seconds": final_result.get("evaluation_seconds"),
            "evaluated_at": final_result.get("evaluated_at"),
            "sample_count": final_metrics_bundle.get("sample_count"),
            "metrics": {
                m["name"]: {"value": m.get("value"), "reason": m.get("reason")}
                for m in final_metrics_bundle.get("metrics", [])
            },
            "confusion_matrix": final_metrics_bundle.get("confusion_matrix"),
            "regression_residuals_count": (
                len(final_result["regression_residuals"])
                if "regression_residuals" in final_result
                else None
            ),
            "audit_events": fin_status.get("audit", []),
        },
        "report_verification": {
            "status": verified_report["manifest"]["status"],
            "artifact_sha256": verified_report["manifest"]["artifact_sha256"],
        },
    }

    target_summary = (
        Path(summary_out).resolve()
        if summary_out is not None
        else settings.app_home / "demo_summary.json"
    )
    _atomic_write_json(target_summary, summary)
    summary["summary_path"] = str(target_summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DEFAULT_CONFIGS.keys()),
        help="Named example dataset to run end-to-end.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional frozen experiment config JSON path.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local directory containing prepared offline example CSVs (default: data/examples).",
    )
    parser.add_argument(
        "--app-home",
        type=Path,
        default=None,
        help="Optional isolated runtime storage directory (default: artifacts/demos/<dataset>/<timestamp>).",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional output path for the offline ZIP report.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional output path for the structured JSON demo summary.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        choices=[2, 4, 6],
        default=None,
        help="Optional compute thread cap override (2, 4, or 6; default from frozen config).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_demo(
            args.dataset,
            config_path=args.config,
            cache_dir=args.cache_dir,
            app_home=args.app_home,
            report_out=args.report_out,
            summary_out=args.summary_out,
            threads=args.threads,
        )
    except OfflineDatasetMissingError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except HoldoutScopeConsumedError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"ERROR: Demo '{args.dataset}' failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
