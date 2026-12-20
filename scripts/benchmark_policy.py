"""Resource benchmark selection policy and eligibility gates.

Normative rules defined in ARCHITECTURE.md section 10 and IMPLEMENTATION_PLAN.md.
"""

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Sequence


GIB_BYTES = 1024 * 1024 * 1024


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _trial_audit_digest(trial: dict[str, Any]) -> str:
    """Bind an audit to the complete trial evidence, excluding the derived eligibility."""
    evidence = {k: v for k, v in trial.items() if k not in ("eligibility", "work_equivalence_audit")}
    return hashlib.sha256(json.dumps(evidence, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class WorkloadMetrics:
    median: float
    iqr: float
    iqr_ratio: float
    is_noisy: bool


def compute_workload_metrics(runtimes: Sequence[float]) -> WorkloadMetrics:
    """Compute median, spread/IQR and noise flag for 3 repetition runtimes."""
    if not 3 <= len(runtimes) <= 5 or any(
        not math.isfinite(value) or value <= 0 for value in runtimes
    ):
        raise ValueError("three to five finite positive runtimes are required")
    sorted_vals = sorted(runtimes)
    n = len(sorted_vals)
    if n % 2 == 1:
        median = sorted_vals[n // 2]
    else:
        median = (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2.0

    if n <= 3:
        iqr = sorted_vals[-1] - sorted_vals[0]
    else:
        q1 = sorted_vals[n // 4]
        q3 = sorted_vals[(3 * n) // 4]
        iqr = q3 - q1

    iqr_ratio = iqr / median if median > 0 else 0.0
    is_noisy = iqr_ratio > 0.10
    return WorkloadMetrics(
        median=float(median),
        iqr=float(iqr),
        iqr_ratio=float(iqr_ratio),
        is_noisy=is_noisy,
    )


def validate_desktop_observation(
    observation: dict[str, Any] | None,
    required_threads: int,
) -> dict[str, Any]:
    """Validate that a recorded 5-minute desktop usability check matches required thread count."""
    if not observation or not isinstance(observation, dict):
        return {
            "verified": False,
            "passed": None,
            "reason": f"No desktop observation recorded for T={required_threads}",
        }

    threads = observation.get("threads", observation.get("thread_count"))
    if threads != required_threads:
        return {
            "verified": False,
            "passed": None,
            "reason": f"Desktop observation thread count mismatch: {threads} vs {required_threads}",
        }

    duration = observation.get("duration_seconds")
    if not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration < 300.0:
        return {
            "verified": False,
            "passed": None,
            "reason": f"Desktop observation duration ({duration}s) below required 300 seconds (5 minutes)",
        }

    if observation.get("passed") is not True:
        return {
            "verified": False,
            "passed": False,
            "reason": "Desktop interaction check reported failure or visible freezes",
        }

    if observation.get("no_visible_freezes_over_1s") is not True:
        return {
            "verified": False,
            "passed": False,
            "reason": "Desktop interaction check noted visible freezes over 1 second",
        }

    return {
        "verified": True,
        "passed": True,
        "observation": observation,
    }


def audit_work_equivalence(trials: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Audit cross-trial work equivalence: dataset/split hashes, folds, metrics, epochs, and optimizer steps."""
    discrepancies: list[str] = []
    workload_audits: dict[str, Any] = {}
    if not trials:
        discrepancies.append("No trials supplied for equivalence audit")

    workloads: dict[str, list[dict[str, Any]]] = {}
    for t in trials:
        w = t.get("workload")
        if w:
            workloads.setdefault(w, []).append(t)
        else:
            discrepancies.append("Trial missing workload identity")

    for w, w_trials in workloads.items():
        completed = [t for t in w_trials if t.get("status") == "completed" and t.get("complete") is True]
        if not completed:
            discrepancies.append(f"Workload {w} has no completed trials for equivalence auditing")
            workload_audits[w] = {"completed_trials": 0, "passed": False, "discrepancies": ["No completed trials"]}
            continue

        baseline = completed[0]
        base_dataset = baseline.get("dataset_hashes")
        base_config = baseline.get("dataset_config_sha256")
        base_split = baseline.get("split_hashes")
        base_folds = baseline.get("fold_hashes")
        base_pred = baseline.get("predictions_digest")
        base_w_discrepancies: list[str] = []

        if not base_dataset:
            base_w_discrepancies.append(f"Workload {w} baseline trial missing dataset_hashes")
        if not base_config:
            base_w_discrepancies.append(f"Workload {w} baseline trial missing dataset_config_sha256")
        if not base_split:
            base_w_discrepancies.append(f"Workload {w} baseline trial missing split_hashes")
        if not base_folds:
            base_w_discrepancies.append(f"Workload {w} baseline trial missing fold_hashes")
        if not base_pred:
            base_w_discrepancies.append(f"Workload {w} baseline trial missing predictions digest")
        if baseline.get("holdout_untouched") is not True:
            base_w_discrepancies.append(f"Workload {w} baseline trial holdout was touched or unverified")

        if w not in ("BC-classical", "Housing-classical", "BC-small-MLP"):
            base_w_discrepancies.append(f"Unknown workload {w}")
        if not isinstance(base_dataset, dict) or not all(base_dataset.get(k) for k in ("raw_sha256", "canonical_sha256", "row_count", "byte_count")):
            base_w_discrepancies.append(f"Workload {w} incomplete dataset identity")
        elif (not all(_is_sha256(base_dataset[k]) for k in ("raw_sha256", "canonical_sha256"))
              or any(type(base_dataset[k]) is not int or base_dataset[k] <= 0 for k in ("row_count", "byte_count"))):
            base_w_discrepancies.append(f"Workload {w} invalid dataset identity")
        if not isinstance(base_split, dict) or not all(base_split.get(k) for k in ("manifest_sha256", "split_seed", "model_seed", "train_rows", "holdout_rows")):
            base_w_discrepancies.append(f"Workload {w} incomplete split identity")
        elif (not _is_sha256(base_split["manifest_sha256"]) or base_split["split_seed"] != 42 or base_split["model_seed"] != 42
              or any(type(base_split[k]) is not int or base_split[k] <= 0 for k in ("train_rows", "holdout_rows"))
              or not isinstance(base_dataset, dict) or base_split["train_rows"] + base_split["holdout_rows"] != base_dataset.get("row_count")):
            base_w_discrepancies.append(f"Workload {w} invalid split identity")
        if not _is_sha256(base_config) or not _is_sha256(base_pred):
            base_w_discrepancies.append(f"Workload {w} invalid configuration or prediction digest")
        expected_count = 1 if w == "BC-small-MLP" else 5
        if not isinstance(base_folds, list) or len(base_folds) != expected_count or any(
            not isinstance(f, dict) or f.get("fold_index") != i or not _is_sha256(f.get("fit_row_ids_sha256")) or not _is_sha256(f.get("validation_row_ids_sha256"))
            for i, f in enumerate(base_folds or [])
        ):
            base_w_discrepancies.append(f"Workload {w} incomplete fold identity or coverage")
        if w == "BC-small-MLP" and isinstance(base_folds, list) and len(base_folds) == 1 and isinstance(base_folds[0], dict):
            if not all(_is_sha256(base_folds[0].get(k)) for k in ("inner_fit_row_ids_sha256", "inner_val_row_ids_sha256")):
                base_w_discrepancies.append(f"Workload {w} incomplete inner fold identity")
        if w == "BC-small-MLP" and (not isinstance(baseline.get("model_parameters"), dict) or not baseline.get("model_parameters")):
            base_w_discrepancies.append(f"Workload {w} missing model parameters")
        if w == "BC-small-MLP":
            params = baseline.get("model_parameters")
            optimizer = params.get("optimizer") if isinstance(params, dict) else None
            initial = optimizer.get("initial") if isinstance(optimizer, dict) else None
            final = optimizer.get("final") if isinstance(optimizer, dict) else None
            groups = initial.get("param_groups") if isinstance(initial, dict) else None
            if (not isinstance(initial, dict) or initial != final or not initial.get("class")
                    or not isinstance(groups, list) or not groups
                    or any(not isinstance(g, dict) or type(g.get("parameter_count")) is not int
                           or g["parameter_count"] <= 0 or type(g.get("lr")) not in (int, float)
                           or not math.isfinite(g["lr"]) or g["lr"] <= 0 for g in (groups or []))):
                base_w_discrepancies.append(f"Workload {w} missing or changed effective optimizer parameters")
        required_families = {
            "BC-classical": {"dummy", "logistic", "random_forest", "hist_gradient_boosting"},
            "Housing-classical": {"dummy", "ridge", "random_forest", "hist_gradient_boosting"},
        }
        if w in required_families and set(baseline.get("family_results") or {}) != required_families[w]:
            base_w_discrepancies.append(f"Workload {w} incomplete family coverage")

        for trial in completed:
            t_idx = trial.get("trial_index", trial.get("repetition"))
            # Dataset hashes identity
            if trial.get("dataset_hashes") != base_dataset:
                base_w_discrepancies.append(
                    f"Workload {w} trial {t_idx} dataset hashes mismatch baseline: {trial.get('dataset_hashes')} vs {base_dataset}"
                )
            # Dataset config hash identity
            if trial.get("dataset_config_sha256") != base_config:
                base_w_discrepancies.append(
                    f"Workload {w} trial {t_idx} dataset config hash mismatch baseline"
                )
            # Split hashes identity
            if trial.get("split_hashes") != base_split:
                base_w_discrepancies.append(
                    f"Workload {w} trial {t_idx} split hashes mismatch baseline: {trial.get('split_hashes')} vs {base_split}"
                )
            # Fold hashes identity
            if trial.get("fold_hashes") != base_folds:
                base_w_discrepancies.append(
                    f"Workload {w} trial {t_idx} fold hashes mismatch baseline"
                )
            # Holdout untouched audit
            if trial.get("holdout_untouched") is not True:
                base_w_discrepancies.append(
                    f"Workload {w} trial {t_idx} holdout was touched or unverified"
                )

            # BC-small-MLP specific checks
            if w == "BC-small-MLP":
                base_epochs = baseline.get("epochs_trained")
                base_best_epoch = baseline.get("best_epoch")
                base_steps = baseline.get("optimizer_steps")
                t_epochs = trial.get("epochs_trained")
                t_best_epoch = trial.get("best_epoch")
                t_steps = trial.get("optimizer_steps")

                for name, value in (("epochs", t_epochs), ("best epoch", t_best_epoch), ("optimizer steps", t_steps)):
                    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                        base_w_discrepancies.append(f"Workload {w} trial {t_idx} missing or invalid {name}")

                if t_epochs != base_epochs:
                    base_w_discrepancies.append(
                        f"Workload {w} trial {t_idx} unequal epochs trained: {t_epochs} vs {base_epochs}"
                    )
                if t_best_epoch != base_best_epoch:
                    base_w_discrepancies.append(
                        f"Workload {w} trial {t_idx} unequal best epoch: {t_best_epoch} vs {base_best_epoch}"
                    )
                if t_steps != base_steps:
                    base_w_discrepancies.append(
                        f"Workload {w} trial {t_idx} unequal optimizer steps: {t_steps} vs {base_steps}"
                    )

                # Best loss tolerance: abs=1e-6 or rel=1e-5
                b_loss = baseline.get("best_loss")
                t_loss = trial.get("best_loss")
                if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (b_loss, t_loss)):
                    base_w_discrepancies.append(f"Workload {w} trial {t_idx} missing or invalid best loss")
                else:
                    diff = abs(t_loss - b_loss)
                    rel = diff / abs(b_loss) if b_loss != 0 else diff
                    if diff > 1e-6 and rel > 1e-5:
                        base_w_discrepancies.append(
                            f"Workload {w} trial {t_idx} best loss drift beyond protocol tolerance: diff={diff:.7f}, rel={rel:.7f}"
                        )

            # Predictions digest
            if base_pred and trial.get("predictions_digest") != base_pred:
                base_w_discrepancies.append(
                    f"Workload {w} trial {t_idx} predictions digest mismatch: {trial.get('predictions_digest')} vs {base_pred}"
                )

            # Classical family metrics tolerance check
            base_fams = baseline.get("family_results") or {}
            t_fams = trial.get("family_results") or {}
            if w != "BC-small-MLP" and (not base_fams or not t_fams or set(base_fams) != set(t_fams)):
                base_w_discrepancies.append(f"Workload {w} trial {t_idx} missing or mismatched family results")
            for fam_name, base_fam_data in base_fams.items():
                if fam_name not in t_fams:
                    base_w_discrepancies.append(f"Workload {w} trial {t_idx} missing family {fam_name}")
                    continue
                t_fam_data = t_fams[fam_name]
                from ml.contracts import TaskType
                from ml.models.classical import make_classical
                task = TaskType.BINARY_CLASSIFICATION if w == "BC-classical" else TaskType.REGRESSION
                try:
                    expected_params = make_classical(task, fam_name, 42).get_params(deep=True)
                    if fam_name == "random_forest":
                        expected_params.pop("n_jobs")
                        threads = trial.get("threads")
                        if (type(threads) is not int or threads not in (2, 4, 6)
                                or t_fam_data.get("forest_n_jobs") != [threads] * 5):
                            base_w_discrepancies.append(f"Workload {w} trial {t_idx} invalid forest thread budget")
                except (TypeError, ValueError):
                    expected_params = None
                if t_fam_data.get("hyperparameters") != expected_params:
                    base_w_discrepancies.append(f"Workload {w} trial {t_idx} family {fam_name} invalid effective hyperparameters")
                if not isinstance(base_fam_data.get("hyperparameters"), dict) or not base_fam_data.get("hyperparameters") or not t_fam_data.get("hyperparameters"):
                    base_w_discrepancies.append(f"Workload {w} trial {t_idx} family {fam_name} missing hyperparameters")
                if base_fam_data.get("predictions_digest") and t_fam_data.get("predictions_digest") != base_fam_data.get("predictions_digest"):
                    base_w_discrepancies.append(
                        f"Workload {w} trial {t_idx} family {fam_name} predictions digest mismatch"
                    )
                b_metrics = base_fam_data.get("summary_metrics", {})
                t_metrics = t_fam_data.get("summary_metrics", {})
                required_metrics = ({"f1", "precision", "recall", "roc_auc", "average_precision"}
                                    if w == "BC-classical" else {"mae", "rmse", "r2"})
                if set(b_metrics) != required_metrics or set(t_metrics) != required_metrics:
                    base_w_discrepancies.append(f"Workload {w} trial {t_idx} family {fam_name} incomplete metric set")
                if not base_fam_data.get("predictions_digest") or not t_fam_data.get("predictions_digest"):
                    base_w_discrepancies.append(f"Workload {w} trial {t_idx} family {fam_name} missing predictions digest")
                if not b_metrics or not t_metrics or set(b_metrics) != set(t_metrics):
                    base_w_discrepancies.append(f"Workload {w} trial {t_idx} family {fam_name} missing or mismatched metrics")
                for m_name, b_m_val in b_metrics.items():
                    if m_name in t_metrics:
                        b_val = b_m_val.get("mean")
                        t_val = t_metrics[m_name].get("mean")
                        if b_val is None and t_val is None and b_m_val.get("reason") and b_m_val.get("reason") == t_metrics[m_name].get("reason"):
                            continue
                        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (b_val, t_val)):
                            base_w_discrepancies.append(f"Workload {w} trial {t_idx} family {fam_name} invalid metric {m_name}")
                        else:
                            diff = abs(t_val - b_val)
                            rel = diff / abs(b_val) if b_val != 0 else diff
                            if diff > 1e-6 and rel > 1e-5:
                                base_w_discrepancies.append(
                                    f"Workload {w} trial {t_idx} family {fam_name} metric drift for {m_name}: diff={diff:.7f}, rel={rel:.7f} exceeds tolerance"
                                )

                # Fold-level metrics tolerance check
                base_folds_res = base_fam_data.get("fold_results")
                t_folds_res = t_fam_data.get("fold_results")
                predictions = t_fam_data.get("prediction_folds")
                if not isinstance(predictions, list) or len(predictions) != 5 or any(
                    not isinstance(p, dict) or p.get("fold_index") != i or type(p.get("prediction_count")) is not int
                    or p["prediction_count"] <= 0 or not p.get("predictions_digest")
                    or p.get("hyperparameters") != t_fam_data.get("hyperparameters")
                    for i, p in enumerate(predictions or [])
                ):
                    base_w_discrepancies.append(f"Workload {w} trial {t_idx} family {fam_name} incomplete prediction evidence")
                elif isinstance(base_split, dict) and sum(p["prediction_count"] for p in predictions) != base_split.get("train_rows"):
                    base_w_discrepancies.append(f"Workload {w} trial {t_idx} family {fam_name} prediction count mismatch")
                else:
                    pred_payload = json.dumps(predictions, sort_keys=True, separators=(",", ":"), allow_nan=False)
                    pred_digest = hashlib.sha256(pred_payload.encode("utf-8")).hexdigest()
                    if pred_digest != t_fam_data.get("predictions_digest") or predictions != base_fam_data.get("prediction_folds"):
                        base_w_discrepancies.append(f"Workload {w} trial {t_idx} family {fam_name} prediction evidence mismatch")
                    if not isinstance(base_folds, list) or len(base_folds) != 5 or any(
                        p.get("validation_row_ids_sha256") != base_folds[i].get("validation_row_ids_sha256")
                        for i, p in enumerate(predictions)
                    ):
                        base_w_discrepancies.append(f"Workload {w} trial {t_idx} family {fam_name} prediction row identities mismatch")
                if not base_folds_res or not t_folds_res:
                    base_w_discrepancies.append(
                        f"Workload {w} trial {t_idx} family {fam_name} missing fold results"
                    )
                if isinstance(base_folds_res, list) and (len(base_folds_res) != 5 or any(f.get("fold_index") != i for i, f in enumerate(base_folds_res))):
                    base_w_discrepancies.append(f"Workload {w} trial {t_idx} family {fam_name} incomplete fold coverage")
                if (base_folds_res is not None) or (t_folds_res is not None):
                    if not base_folds_res or not t_folds_res or len(base_folds_res) != len(t_folds_res):
                        base_w_discrepancies.append(
                            f"Workload {w} trial {t_idx} family {fam_name} missing or mismatched fold results count"
                        )
                    else:
                        for f_idx, (b_f, t_f) in enumerate(zip(base_folds_res, t_folds_res)):
                            if b_f.get("status") != "completed" or t_f.get("status") != "completed" or b_f.get("fold_index") != f_idx or t_f.get("fold_index") != f_idx:
                                base_w_discrepancies.append(f"Workload {w} trial {t_idx} family {fam_name} fold {f_idx} invalid status or identity")
                            if isinstance(predictions, list) and len(predictions) == 5 and t_f.get("sample_count") != predictions[f_idx].get("prediction_count"):
                                base_w_discrepancies.append(f"Workload {w} trial {t_idx} family {fam_name} fold {f_idx} prediction count mismatch")
                            b_f_metrics = b_f.get("metrics") or {}
                            t_f_metrics = t_f.get("metrics") or {}
                            if set(b_f_metrics) != required_metrics or set(t_f_metrics) != required_metrics:
                                base_w_discrepancies.append(
                                    f"Workload {w} trial {t_idx} family {fam_name} fold {f_idx} missing or mismatched fold metrics"
                                )
                            for m_name, b_val in b_f_metrics.items():
                                if m_name in t_f_metrics:
                                    t_val = t_f_metrics[m_name]
                                    if b_val is None and t_val is None and (b_f.get("metric_reasons") or {}).get(m_name) and (b_f.get("metric_reasons") or {}).get(m_name) == (t_f.get("metric_reasons") or {}).get(m_name):
                                        continue
                                    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (b_val, t_val)):
                                        base_w_discrepancies.append(
                                            f"Workload {w} trial {t_idx} family {fam_name} fold {f_idx} invalid metric {m_name}"
                                        )
                                    else:
                                        diff = abs(t_val - b_val)
                                        rel = diff / abs(b_val) if b_val != 0 else diff
                                        if diff > 1e-6 and rel > 1e-5:
                                            base_w_discrepancies.append(
                                                f"Workload {w} trial {t_idx} family {fam_name} fold {f_idx} metric drift for {m_name}: diff={diff:.7f}, rel={rel:.7f} exceeds tolerance"
                                            )

                # Family hyperparameter configuration check
                if base_fam_data.get("hyperparameters") is not None or t_fam_data.get("hyperparameters") is not None:
                    if t_fam_data.get("hyperparameters") != base_fam_data.get("hyperparameters"):
                        base_w_discrepancies.append(
                            f"Workload {w} trial {t_idx} family {fam_name} hyperparameters mismatch"
                        )

            # Model parameter configuration check
            if baseline.get("model_parameters") is not None or trial.get("model_parameters") is not None:
                if trial.get("model_parameters") != baseline.get("model_parameters"):
                    base_w_discrepancies.append(f"Workload {w} trial {t_idx} model parameters mismatch")

        try:
            trial_digests = [_trial_audit_digest(t) for t in completed]
        except (TypeError, ValueError):
            trial_digests = []
            base_w_discrepancies.append(f"Workload {w} has unserializable or nonfinite evidence")
        discrepancies.extend(base_w_discrepancies)
        workload_audits[w] = {
            "completed_trials": len(completed),
            "passed": len(base_w_discrepancies) == 0,
            "discrepancies": base_w_discrepancies,
            "trial_digests": trial_digests,
        }

    return {
        "passed": len(discrepancies) == 0,
        "workload_audits": workload_audits,
        "discrepancies": tuple(discrepancies),
    }


@dataclass(frozen=True, slots=True)
class EligibilityResult:
    is_eligible: bool
    reasons: tuple[str, ...]


def evaluate_trial_eligibility(
    trial: dict[str, Any],
    expected_epochs: int | None = None,
    expected_optimizer_steps: int | None = None,
    expected_dataset_hashes: dict[str, Any] | None = None,
    expected_split_hashes: dict[str, Any] | None = None,
    expected_predictions_digest: str | None = None,
    work_equivalence_audit: dict[str, Any] | None = None,
) -> EligibilityResult:
    """Check hard eligibility gates for a measured trial repetition."""
    reasons: list[str] = []

    if trial.get("evidence_complete") is not True:
        reasons.append("Required comparability, settling and usability evidence is incomplete")
    for key in ("peak_rss_bytes", "minimum_available_bytes", "p95_health_latency_ms",
                "p95_job_status_latency_ms", "max_probe_latency_ms", "p95_normalized_cpu_percent"):
        value = trial.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            reasons.append(f"Missing or invalid measurement: {key}")

    if trial.get("status") != "completed":
        reasons.append(f"Trial status is not completed: {trial.get('status')}")

    if trial.get("complete") is False:
        reasons.append("Trial computation was incomplete")

    if trial.get("confounded") is True:
        reasons.append("Trial is marked confounded: inter-trial quiescent settling was not achieved")

    settle_info = trial.get("settle_info")
    if isinstance(settle_info, dict) and settle_info.get("settled") is False:
        reasons.append(f"Trial settling check failed: {settle_info.get('reason', 'system not quiescent')}")

    # Provenance and identity checks for full benchmark workloads
    workload = trial.get("workload")
    if trial.get("status") == "completed" and workload in ("BC-classical", "Housing-classical", "BC-small-MLP"):
        if not trial.get("dataset_hashes"):
            reasons.append("Missing dataset identity hashes")
        if not trial.get("split_hashes"):
            reasons.append("Missing split identity hashes")
        if trial.get("holdout_untouched") is not True:
            reasons.append("Holdout untouched audit failed or missing")
        if workload == "BC-small-MLP":
            if trial.get("optimizer_steps") is None or trial.get("optimizer_steps", 0) <= 0:
                reasons.append("Missing or invalid optimizer steps count")
            if trial.get("epochs_trained") is None or trial.get("epochs_trained", 0) <= 0:
                reasons.append("Missing or invalid epochs trained count")

        eff_audit = work_equivalence_audit if work_equivalence_audit is not None else trial.get("work_equivalence_audit")
        workload_audit = eff_audit.get("workload_audits", {}).get(workload, {}) if isinstance(eff_audit, dict) and isinstance(eff_audit.get("workload_audits"), dict) else {}
        try:
            audited_trial = _trial_audit_digest(trial) in workload_audit.get("trial_digests", ())
        except (TypeError, ValueError):
            audited_trial = False
        if not isinstance(eff_audit, dict) or eff_audit.get("passed") is not True or workload_audit.get("passed") is not True or not audited_trial:
            reasons.append("Work equivalence audit is required and either missing, malformed, or failed")
            if isinstance(eff_audit, dict) and eff_audit.get("discrepancies"):
                reasons.append("Cross-trial work equivalence audit failed: " + "; ".join(eff_audit.get("discrepancies", ())))

    if trial.get("holdout_untouched") is False:
        reasons.append("Holdout untouched audit failed: holdout was accessed")

    if expected_dataset_hashes is not None and trial.get("dataset_hashes") != expected_dataset_hashes:
        reasons.append("Dataset hashes mismatch expected workload identity")

    if expected_split_hashes is not None and trial.get("split_hashes") != expected_split_hashes:
        reasons.append("Split hashes mismatch expected workload split")

    if expected_predictions_digest is not None and trial.get("predictions_digest") != expected_predictions_digest:
        reasons.append("Predictions digest mismatch expected predictions")

    if isinstance(work_equivalence_audit, dict) and not work_equivalence_audit.get("passed", True):
        msg = "Cross-trial work equivalence audit failed: " + "; ".join(work_equivalence_audit.get("discrepancies", ()))
        if msg not in reasons:
            reasons.append(msg)

    peak_rss = trial.get("peak_rss_bytes")
    if isinstance(peak_rss, (int, float)) and math.isfinite(peak_rss) and peak_rss > 4 * GIB_BYTES:
        reasons.append(f"Child peak RSS ({peak_rss / GIB_BYTES:.2f} GiB) breached 4 GiB cap")

    min_ram = trial.get("minimum_available_bytes")
    if isinstance(min_ram, (int, float)) and math.isfinite(min_ram) and min_ram < 4 * GIB_BYTES:
        reasons.append(f"System minimum available RAM ({min_ram / GIB_BYTES:.2f} GiB) fell below 4 GiB reserve")

    p95_health = trial.get("p95_health_latency_ms")
    if isinstance(p95_health, (int, float)) and math.isfinite(p95_health) and p95_health > 250.0:
        reasons.append(f"API health latency p95 ({p95_health:.1f} ms) breached 250 ms bound")

    p95_job = trial.get("p95_job_status_latency_ms")
    if isinstance(p95_job, (int, float)) and math.isfinite(p95_job) and p95_job > 500.0:
        reasons.append(f"API job-status latency ({p95_job:.1f} ms) breached 500 ms bound")

    max_probe = trial.get("max_probe_latency_ms")
    if isinstance(max_probe, (int, float)) and math.isfinite(max_probe) and max_probe > 2000.0:
        reasons.append(f"API max probe latency ({max_probe:.1f} ms) breached 2000 ms bound")

    p95_cpu = trial.get("p95_normalized_cpu_percent")
    if isinstance(p95_cpu, (int, float)) and math.isfinite(p95_cpu) and p95_cpu > 85.0:
        reasons.append(f"Total normalized CPU p95 ({p95_cpu:.1f}%) breached 85% threshold")

    if trial.get("desktop_check_passed") is not True:
        reasons.append("Desktop interaction check failed or unverified (requires 5-minute manual editor/browser observation per T)")

    if expected_epochs is not None:
        actual_epochs = trial.get("epochs_trained")
        if actual_epochs != expected_epochs:
            reasons.append(f"unequal work across thread settings: trained {actual_epochs} epochs vs expected {expected_epochs}")

    if expected_optimizer_steps is not None:
        actual_steps = trial.get("optimizer_steps")
        if actual_steps != expected_optimizer_steps:
            reasons.append(f"unequal work across thread settings: performed {actual_steps} optimizer steps vs expected {expected_optimizer_steps}")

    return EligibilityResult(
        is_eligible=len(reasons) == 0,
        reasons=tuple(reasons),
    )


@dataclass(frozen=True, slots=True)
class ThreadSelectionResult:
    selected_threads: int | None
    reference_threads: int | None
    aggregate_geometric_means: dict[int, float]
    per_workload_ratios: dict[int, dict[str, float]]
    decision_reason: str


def select_thread_configuration(
    workload_medians: dict[int, dict[str, float]],
    eligible_threads: Sequence[int],
    noise_flags: dict[int, dict[str, bool]] | None = None,
) -> ThreadSelectionResult:
    """Select compute thread count using geometric-mean normalized runtimes and gain rules."""
    if not eligible_threads:
        return ThreadSelectionResult(
            selected_threads=None,
            reference_threads=None,
            aggregate_geometric_means={},
            per_workload_ratios={},
            decision_reason="No eligible thread configurations met the hard acceptance gates.",
        )

    noisy_threads = {t for t, flags in (noise_flags or {}).items() if any(flags.values())}
    # The common reference is the smallest *eligible* T, noisy or not; a noisy reference
    # must never be silently replaced by a larger T (ARCHITECTURE section 10).
    t_ref = min(eligible_threads)
    if t_ref in noisy_threads:
        return ThreadSelectionResult(
            None, t_ref, {}, {},
            f"Reference configuration T={t_ref} exhibited noisy measurements (IQR/median > 10%); "
            "retain provisional settings.",
        )
    eligible_sorted = sorted(t for t in eligible_threads if t not in noisy_threads)
    required = {"BC-classical", "Housing-classical", "BC-small-MLP"}
    for t in eligible_sorted:
        medians = workload_medians.get(t, {})
        if set(medians) != required or any(
            not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or value <= 0 for value in medians.values()
        ):
            return ThreadSelectionResult(None, t_ref, {}, {},
                                         f"T={t} has missing or invalid workload medians.")
    ref_medians = workload_medians.get(t_ref, {})
    if not ref_medians:
        return ThreadSelectionResult(
            selected_threads=None,
            reference_threads=t_ref,
            aggregate_geometric_means={},
            per_workload_ratios={},
            decision_reason=f"Reference configuration T={t_ref} has no workload medians.",
        )

    workload_keys = sorted(ref_medians.keys())
    per_workload_ratios: dict[int, dict[str, float]] = {}
    aggregate_geom: dict[int, float] = {}

    for t in eligible_sorted:
        t_medians = workload_medians.get(t, {})
        ratios: dict[str, float] = {}
        log_sum = 0.0
        for w in workload_keys:
            r = t_medians[w] / ref_medians[w] if ref_medians[w] > 0 else 1.0
            ratios[w] = r
            log_sum += math.log(r)
        per_workload_ratios[t] = ratios
        aggregate_geom[t] = math.exp(log_sum / len(workload_keys))

    valid_candidates = eligible_sorted  # t_ref is always present and non-noisy here

    best_agg = min(aggregate_geom[t] for t in valid_candidates)
    within_5_percent = [t for t in valid_candidates if aggregate_geom[t] <= 1.05 * best_agg]
    candidate_t = min(within_5_percent)

    if candidate_t > t_ref:
        cand_agg = aggregate_geom[candidate_t]
        has_10_pct_gain = cand_agg <= 0.90 * aggregate_geom[t_ref]
        cand_ratios = per_workload_ratios[candidate_t]
        regressed_workload = next((w for w, r in cand_ratios.items() if r > 1.15), None)

        if not has_10_pct_gain:
            reason = (
                f"Retained smaller T={t_ref}: candidate T={candidate_t} aggregate improvement "
                f"({(1.0 - cand_agg) * 100:.1f}%) is below the required 10% gain over T={t_ref}."
            )
            selected = t_ref
        elif regressed_workload is not None:
            regression_pct = (cand_ratios[regressed_workload] - 1.0) * 100
            reason = (
                f"Retained smaller T={t_ref}: candidate T={candidate_t} workload {regressed_workload} "
                f"is {regression_pct:.1f}% slower than reference (>15% regression threshold)."
            )
            selected = t_ref
        else:
            reason = (
                f"Selected T={candidate_t}: within 5% of best aggregate (agg={cand_agg:.3f}), "
                f"achieves >=10% gain over T={t_ref}, and has no individual workload >15% slower."
            )
            selected = candidate_t
    else:
        if noisy_threads:
            noisy_str = ", ".join(f"T={t}" for t in sorted(noisy_threads))
            reason = f"Selected smaller T={candidate_t}: within 5% of best eligible aggregate; higher settings ({noisy_str}) were rejected due to noisy measurements."
            selected = candidate_t
        else:
            reason = f"Selected smaller T={t_ref}: within 5% of best eligible aggregate."
            selected = t_ref

    return ThreadSelectionResult(
        selected_threads=selected,
        reference_threads=t_ref,
        aggregate_geometric_means=aggregate_geom,
        per_workload_ratios=per_workload_ratios,
        decision_reason=reason,
    )


@dataclass(frozen=True, slots=True)
class MemorySelectionResult:
    selected_bytes: int
    recommended_gib: float
    observed_peak_bytes: int
    headroom_preserved: bool
    exceeds_provisional_cap: bool
    prerequisites_met: bool
    status: str
    rounding_note: str


def select_memory_budget(
    peak_rss_bytes: int,
    min_available_ram_bytes: int,
    provisional_cap_bytes: int = 4 * GIB_BYTES,
    *,
    prerequisites_met: bool = False,
    near_limit_stress_passed: bool = False,
    post_selection_checks_passed: bool = False,
    usability_checks_passed: bool = False,
    full_matrix_complete: bool = False,
) -> MemorySelectionResult:
    """Compute proposed memory budget: round-up-to-0.5-GiB(max(1 GiB, 1.25*P + 0.25 GiB))."""
    step = 0.5 * GIB_BYTES
    raw_bytes = max(1.0 * GIB_BYTES, 1.25 * peak_rss_bytes + 0.25 * GIB_BYTES)
    rounded_steps = math.ceil(raw_bytes / step)
    rounded_bytes = int(rounded_steps * step)
    recommended_gib = rounded_bytes / GIB_BYTES

    exceeds_cap = rounded_bytes > provisional_cap_bytes
    headroom_preserved = min_available_ram_bytes >= provisional_cap_bytes

    all_prereqs_satisfied = (
        near_limit_stress_passed
        and post_selection_checks_passed
        and usability_checks_passed
        and full_matrix_complete
        and headroom_preserved
    )

    if all_prereqs_satisfied:
        status = "adopted"
        selected_bytes = provisional_cap_bytes if exceeds_cap else rounded_bytes
        note = (
            f"P={peak_rss_bytes / (1024**2):.1f} MiB -> raw {raw_bytes / GIB_BYTES:.3f} GiB -> "
            f"rounded to {recommended_gib:.1f} GiB. Adopted following verified completion of all prerequisites."
        )
    else:
        status = "provisional"
        selected_bytes = provisional_cap_bytes
        note = (
            f"P={peak_rss_bytes / (1024**2):.1f} MiB -> raw {raw_bytes / GIB_BYTES:.3f} GiB -> "
            f"recommended {recommended_gib:.1f} GiB. Retaining provisional {provisional_cap_bytes / GIB_BYTES:.1f} GiB: "
            f"full matrix, near-limit stress, headroom, usability, and post-selection checks must pass before adopting a lower cap."
        )

    return MemorySelectionResult(
        selected_bytes=selected_bytes,
        recommended_gib=float(recommended_gib),
        observed_peak_bytes=peak_rss_bytes,
        headroom_preserved=headroom_preserved,
        exceeds_provisional_cap=exceeds_cap,
        prerequisites_met=all_prereqs_satisfied,
        status=status,
        rounding_note=note,
    )
