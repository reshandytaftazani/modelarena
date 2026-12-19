"""Unit tests for resource benchmark selection policy and eligibility gates.

Tests normative rules from ARCHITECTURE.md section 10 and IMPLEMENTATION_PLAN.md:
- Eligibility gate checks (RSS <= 4 GiB, RAM >= 4 GiB, latency bounds, CPU utilization, work equivalence)
- Geometric mean normalization of median runtimes across BC-classical, Housing-classical, BC-small-MLP
- Smallest T within 5% of best eligible aggregate
- Minimum 10% gain over smaller T and max 15% regression per workload
- IQR / median <= 10% noise guard
- Memory budget calculation: round-up-to-0.5-GiB(max(1 GiB, 1.25*P + 0.25 GiB))
"""

import math
import pytest

from scripts.benchmark_policy import (
    EligibilityResult,
    MemorySelectionResult,
    ThreadSelectionResult,
    WorkloadMetrics,
    compute_workload_metrics,
    evaluate_trial_eligibility,
    select_memory_budget,
    select_thread_configuration,
)


GIB = 1024 * 1024 * 1024


def test_workload_metrics_median_and_iqr():
    # 3 repetitions: 10.0, 10.4, 10.8
    runtimes = [10.0, 10.8, 10.4]
    metrics = compute_workload_metrics(runtimes)
    assert metrics.median == pytest.approx(10.4)
    # With 3 samples, sorted is [10.0, 10.4, 10.8], spread/IQR is 0.8
    assert metrics.iqr == pytest.approx(0.8)
    assert metrics.iqr_ratio == pytest.approx(0.8 / 10.4)
    assert metrics.is_noisy is False  # 0.8 / 10.4 = 7.69% <= 10%


def test_workload_metrics_detects_noisy_cell():
    # High variance: 10.0, 12.0, 14.0 -> IQR = 4.0, median = 12.0 -> 33.3% > 10%
    runtimes = [10.0, 14.0, 12.0]
    metrics = compute_workload_metrics(runtimes)
    assert metrics.median == pytest.approx(12.0)
    assert metrics.iqr == pytest.approx(4.0)
    assert metrics.iqr_ratio > 0.10
    assert metrics.is_noisy is True


def test_evaluate_trial_eligibility_passes_within_bounds():
    trial = {
        "status": "completed", "evidence_complete": True,
        "peak_rss_bytes": 1 * GIB,
        "minimum_available_bytes": 5 * GIB,
        "p95_health_latency_ms": 50.0,
        "p95_job_status_latency_ms": 100.0,
        "max_probe_latency_ms": 500.0,
        "p95_normalized_cpu_percent": 70.0,
        "desktop_check_passed": True,
        "epochs_trained": 42,
    }
    result = evaluate_trial_eligibility(trial, expected_epochs=42)
    assert result.is_eligible is True
    assert result.reasons == ()


def test_evaluate_trial_eligibility_rejects_rss_and_ram_breaches():
    trial = {
        "status": "completed", "evidence_complete": True,
        "peak_rss_bytes": 4.5 * GIB,
        "minimum_available_bytes": 3.0 * GIB,
        "p95_health_latency_ms": 50.0,
        "p95_job_status_latency_ms": 100.0,
        "max_probe_latency_ms": 500.0,
        "p95_normalized_cpu_percent": 70.0,
        "desktop_check_passed": True,
        "epochs_trained": 42,
    }
    result = evaluate_trial_eligibility(trial, expected_epochs=42)
    assert result.is_eligible is False
    assert any("RSS" in r for r in result.reasons)
    assert any("available RAM" in r for r in result.reasons)


def test_evaluate_trial_eligibility_rejects_latency_and_cpu_breaches():
    trial = {
        "status": "completed", "evidence_complete": True,
        "peak_rss_bytes": 1 * GIB,
        "minimum_available_bytes": 5 * GIB,
        "p95_health_latency_ms": 300.0,  # > 250ms
        "p95_job_status_latency_ms": 600.0,  # > 500ms
        "max_probe_latency_ms": 2500.0,  # > 2.0s
        "p95_normalized_cpu_percent": 90.0,  # > 85%
        "desktop_check_passed": False,
        "epochs_trained": 42,
    }
    result = evaluate_trial_eligibility(trial, expected_epochs=42)
    assert result.is_eligible is False
    assert any("health latency" in r.lower() for r in result.reasons)
    assert any("job-status latency" in r.lower() for r in result.reasons)
    assert any("max probe" in r.lower() for r in result.reasons)
    assert any("normalized cpu" in r.lower() for r in result.reasons)
    assert any("desktop" in r.lower() for r in result.reasons)


def test_evaluate_trial_eligibility_rejects_unequal_work():
    trial = {
        "status": "completed", "evidence_complete": True,
        "peak_rss_bytes": 1 * GIB,
        "minimum_available_bytes": 5 * GIB,
        "p95_health_latency_ms": 50.0,
        "p95_job_status_latency_ms": 100.0,
        "max_probe_latency_ms": 200.0,
        "p95_normalized_cpu_percent": 60.0,
        "desktop_check_passed": True,
        "epochs_trained": 35,  # expected 42
    }
    result = evaluate_trial_eligibility(trial, expected_epochs=42)
    assert result.is_eligible is False
    assert any("unequal work" in r for r in result.reasons)


def test_select_thread_configuration_retains_t2_if_t4_gain_below_10_percent():
    # T=2 runtimes: BC=100, Housing=200, MLP=50
    # T=4 runtimes: BC=95, Housing=190, MLP=48 (only ~5% faster aggregate)
    # T=6 runtimes: BC=92, Housing=185, MLP=47
    workload_medians = {
        2: {"BC-classical": 100.0, "Housing-classical": 200.0, "BC-small-MLP": 50.0},
        4: {"BC-classical": 95.0, "Housing-classical": 190.0, "BC-small-MLP": 48.0},
        6: {"BC-classical": 92.0, "Housing-classical": 185.0, "BC-small-MLP": 47.0},
    }
    result = select_thread_configuration(workload_medians, eligible_threads=[2, 4, 6])
    assert result.selected_threads == 2
    assert "retained smaller t=2" in result.decision_reason.lower()


def test_select_thread_configuration_selects_t4_when_gain_exceeds_10_percent_and_no_regression():
    # T=2: BC=100, Housing=200, MLP=50
    # T=4: BC=80, Housing=160, MLP=40 (20% faster across the board)
    # T=6: BC=78, Housing=158, MLP=39 (only slightly faster than T=4, within 5% of T=6)
    workload_medians = {
        2: {"BC-classical": 100.0, "Housing-classical": 200.0, "BC-small-MLP": 50.0},
        4: {"BC-classical": 80.0, "Housing-classical": 160.0, "BC-small-MLP": 40.0},
        6: {"BC-classical": 78.0, "Housing-classical": 158.0, "BC-small-MLP": 39.0},
    }
    result = select_thread_configuration(workload_medians, eligible_threads=[2, 4, 6])
    assert result.selected_threads == 4
    assert result.aggregate_geometric_means[4] < 0.90
    assert "within 5% of best aggregate" in result.decision_reason


def test_select_thread_configuration_retains_t2_if_any_workload_regresses_over_15_percent():
    # T=4 has aggregate 12% improvement, BUT BC-classical regressed by 20%
    # T=2: BC=100, Housing=200, MLP=50
    # T=4: BC=120 (+20% regression), Housing=150, MLP=35
    workload_medians = {
        2: {"BC-classical": 100.0, "Housing-classical": 200.0, "BC-small-MLP": 50.0},
        4: {"BC-classical": 120.0, "Housing-classical": 150.0, "BC-small-MLP": 35.0},
        6: {"BC-classical": 115.0, "Housing-classical": 145.0, "BC-small-MLP": 34.0},
    }
    result = select_thread_configuration(workload_medians, eligible_threads=[2, 4, 6])
    assert result.selected_threads == 2
    assert "slower than reference" in result.decision_reason


def test_select_thread_configuration_handles_t2_ineligible():
    # If T=2 was ineligible, reference becomes T=4
    workload_medians = {
        4: {"BC-classical": 100.0, "Housing-classical": 200.0, "BC-small-MLP": 50.0},
        6: {"BC-classical": 85.0, "Housing-classical": 170.0, "BC-small-MLP": 42.0},
    }
    result = select_thread_configuration(workload_medians, eligible_threads=[4, 6])
    assert result.reference_threads == 4
    assert result.selected_threads == 6


def test_select_thread_configuration_no_eligible_threads():
    result = select_thread_configuration({}, eligible_threads=[])
    assert result.selected_threads is None
    assert "No eligible thread configurations" in result.decision_reason


def test_select_memory_budget_formula_and_rounding():
    # Case 1: Small peak P = 500 MiB -> raw = max(1 GiB, 1.25 * 500M + 256M = 881M) = 1.0 GiB -> 1.0 GiB
    p1 = 500 * 1024 * 1024
    res1 = select_memory_budget(p1, min_available_ram_bytes=6 * GIB, prerequisites_met=True, near_limit_stress_passed=True, post_selection_checks_passed=True, usability_checks_passed=True, full_matrix_complete=True)
    assert res1.selected_bytes == 1 * GIB
    assert res1.recommended_gib == 1.0

    # Case 2: P = 1.5 GiB -> raw = 1.25 * 1.5 + 0.25 = 2.125 GiB -> round up to next 0.5 GiB = 2.5 GiB
    p2 = int(1.5 * GIB)
    res2 = select_memory_budget(p2, min_available_ram_bytes=6 * GIB, prerequisites_met=True, near_limit_stress_passed=True, post_selection_checks_passed=True, usability_checks_passed=True, full_matrix_complete=True)
    assert res2.selected_bytes == int(2.5 * GIB)
    assert res2.recommended_gib == 2.5

    # Case 3: P = 3.2 GiB -> raw = 1.25 * 3.2 + 0.25 = 4.25 GiB -> exceeds 4 GiB
    p3 = int(3.2 * GIB)
    res3 = select_memory_budget(p3, min_available_ram_bytes=6 * GIB, prerequisites_met=True, near_limit_stress_passed=True, post_selection_checks_passed=True, usability_checks_passed=True, full_matrix_complete=True)
    assert res3.selected_bytes == 4 * GIB  # Capped at provisional 4 GiB
    assert res3.exceeds_provisional_cap is True

    # Case 4: Available RAM headroom check failure (< 4 GiB available)
    res4 = select_memory_budget(p1, min_available_ram_bytes=3 * GIB)
    assert res4.headroom_preserved is False


def test_evaluate_trial_eligibility_rejects_confounded_trials():
    trial = {
        "status": "completed", "complete": True, "evidence_complete": True,
        "peak_rss_bytes": 1 * GIB, "minimum_available_bytes": 5 * GIB,
        "p95_health_latency_ms": 20.0, "p95_job_status_latency_ms": 30.0,
        "max_probe_latency_ms": 40.0, "p95_normalized_cpu_percent": 30.0,
        "desktop_check_passed": True, "confounded": True,
        "settle_info": {"settled": False, "reason": "Did not settle below 20% CPU for continuous 30s"},
    }
    result = evaluate_trial_eligibility(trial)
    assert not result.is_eligible
    assert any("confounded" in r.lower() or "settle" in r.lower() for r in result.reasons)


def test_evaluate_trial_eligibility_rejects_missing_latency_or_incomplete_work():
    trial = {
        "status": "completed", "complete": True, "evidence_complete": True,
        "peak_rss_bytes": 1 * GIB, "minimum_available_bytes": 5 * GIB,
        "p95_health_latency_ms": 20.0, "p95_job_status_latency_ms": None,
        "max_probe_latency_ms": 40.0, "p95_normalized_cpu_percent": 30.0,
        "desktop_check_passed": True,
    }
    result = evaluate_trial_eligibility(trial)
    assert not result.is_eligible
    assert any("job_status_latency" in r or "Missing or invalid measurement" in r for r in result.reasons)

    trial["p95_job_status_latency_ms"] = 30.0
    trial["complete"] = False
    result2 = evaluate_trial_eligibility(trial)
    assert not result2.is_eligible
    assert any("complete" in r.lower() for r in result2.reasons)


def test_evaluate_trial_eligibility_rejects_unverified_desktop_and_unequal_steps():
    trial = {
        "status": "completed", "complete": True, "evidence_complete": True,
        "peak_rss_bytes": 1 * GIB, "minimum_available_bytes": 5 * GIB,
        "p95_health_latency_ms": 20.0, "p95_job_status_latency_ms": 30.0,
        "max_probe_latency_ms": 40.0, "p95_normalized_cpu_percent": 30.0,
        "desktop_check_passed": None,
        "epochs_trained": 54,
        "optimizer_steps": 540,
    }
    # Unverified desktop check must fail
    res1 = evaluate_trial_eligibility(trial, expected_epochs=54, expected_optimizer_steps=648)
    assert not res1.is_eligible
    assert any("desktop" in r.lower() for r in res1.reasons)

    # With desktop passed, unequal optimizer steps must fail
    trial["desktop_check_passed"] = True
    res2 = evaluate_trial_eligibility(trial, expected_epochs=54, expected_optimizer_steps=648)
    assert not res2.is_eligible
    assert any("optimizer step" in r.lower() or "unequal work" in r.lower() for r in res2.reasons)


def test_evaluate_trial_eligibility_rejects_failures():
    for bad_status in ("timeout", "crashed", "cancelled", "memory_breach"):
        trial = {
            "status": bad_status, "complete": False, "evidence_complete": False,
            "peak_rss_bytes": 1 * GIB, "minimum_available_bytes": 5 * GIB,
            "p95_health_latency_ms": 20.0, "p95_job_status_latency_ms": 30.0,
            "max_probe_latency_ms": 40.0, "p95_normalized_cpu_percent": 30.0,
            "desktop_check_passed": True,
        }
        res = evaluate_trial_eligibility(trial)
        assert not res.is_eligible


def test_select_thread_configuration_rejects_noisy_workloads():
    workload_medians = {
        2: {"BC-classical": 100.0, "Housing-classical": 200.0, "BC-small-MLP": 50.0},
        4: {"BC-classical": 80.0, "Housing-classical": 160.0, "BC-small-MLP": 40.0},
    }
    # T=4 has noisy Housing cell (iqr_ratio > 0.10)
    noise_flags = {
        2: {"BC-classical": False, "Housing-classical": False, "BC-small-MLP": False},
        4: {"BC-classical": False, "Housing-classical": True, "BC-small-MLP": False},
    }
    result = select_thread_configuration(workload_medians, eligible_threads=[2, 4], noise_flags=noise_flags)
    assert result.selected_threads == 2
    assert "noisy" in result.decision_reason.lower()


def test_noisy_reference_thread_keeps_selection_provisional_instead_of_shifting_reference():
    workload_medians = {
        2: {"BC-classical": 100.0, "Housing-classical": 200.0, "BC-small-MLP": 50.0},
        4: {"BC-classical": 99.0, "Housing-classical": 199.0, "BC-small-MLP": 50.0},
        6: {"BC-classical": 101.0, "Housing-classical": 201.0, "BC-small-MLP": 51.0},
    }
    noise_flags = {2: {"BC-classical": True, "Housing-classical": False, "BC-small-MLP": False}}
    result = select_thread_configuration(workload_medians, eligible_threads=[2, 4, 6], noise_flags=noise_flags)
    assert result.selected_threads is None
    assert result.reference_threads == 2
    assert "noisy" in result.decision_reason.lower()


def test_select_memory_budget_preserves_provisional_cap_until_all_prerequisites_met():
    peak_rss = 400 * 1024 * 1024  # ~381 MiB -> formula yields 1.0 GiB
    min_ram = 6 * GIB

    # Case 1: Prerequisites not met (default) -> retains 4 GiB provisional
    res_prov = select_memory_budget(
        peak_rss_bytes=peak_rss,
        min_available_ram_bytes=min_ram,
        provisional_cap_bytes=4 * GIB,
        prerequisites_met=False,
    )
    assert res_prov.recommended_gib == 1.0
    assert res_prov.selected_bytes == 4 * GIB
    assert res_prov.status == "provisional"
    assert res_prov.prerequisites_met is False

    # Case 2: All prerequisites met -> adopts lower 1.0 GiB cap
    res_adopt = select_memory_budget(
        peak_rss_bytes=peak_rss,
        min_available_ram_bytes=min_ram,
        provisional_cap_bytes=4 * GIB,
        prerequisites_met=True, near_limit_stress_passed=True, post_selection_checks_passed=True,
        usability_checks_passed=True, full_matrix_complete=True,
    )
    assert res_adopt.recommended_gib == 1.0
    assert res_adopt.selected_bytes == 1 * GIB
    assert res_adopt.status == "adopted"
    assert res_adopt.prerequisites_met is True

    trial = {'status': 'completed', 'minimum_available_bytes': 5 * GIB}
    result = evaluate_trial_eligibility(trial, expected_epochs=42)
    assert not result.is_eligible
    trial.update(evidence_complete=True, peak_rss_bytes=float('nan'),
                 p95_health_latency_ms=10.0, p95_job_status_latency_ms=10.0,
                 max_probe_latency_ms=20.0, p95_normalized_cpu_percent=10.0,
                 desktop_check_passed=True)
    result = evaluate_trial_eligibility(trial)
    assert not result.is_eligible
    assert any('peak_rss_bytes' in reason for reason in result.reasons)


def test_thread_selection_rejects_missing_or_invalid_workload():
    missing = {2: {'BC-classical': 10.0, 'BC-small-MLP': 5.0}}
    assert select_thread_configuration(missing, [2]).selected_threads is None
    bad = {2: {'BC-classical': 10.0, 'BC-small-MLP': 5.0, 'Housing-classical': float('nan')}}
    assert select_thread_configuration(bad, [2]).selected_threads is None


def test_invalid_runtime_samples_are_rejected():
    for samples in ([0.0, 1.0, 2.0], [1.0, float('nan'), 2.0], [1.0, 2.0]):
        with pytest.raises(ValueError):
            compute_workload_metrics(samples)


def test_full_collector_refuses_to_start_without_required_authorization(tmp_path):
    from scripts.benchmark import FullCollectorGuardError, run_full_benchmark

    with pytest.raises(FullCollectorGuardError, match="authorization"):
        run_full_benchmark([2, 4, 6], 3, tmp_path, authorized=False)
    with pytest.raises(FullCollectorGuardError, match="authorization"):
        run_full_benchmark([2], 1, tmp_path, authorized=False)
    assert list(tmp_path.iterdir()) == []


def test_noisy_reference_is_never_selected_after_gain_guard():
    medians = {2: {'BC-classical': 100., 'Housing-classical': 100., 'BC-small-MLP': 100.},
               4: {'BC-classical': 95., 'Housing-classical': 95., 'BC-small-MLP': 95.}}
    flags = {2: {'BC-classical': True}, 4: {'BC-classical': False}}
    result = select_thread_configuration(medians, [2, 4], flags)
    assert result.selected_threads != 2


def test_memory_aggregate_flag_cannot_bypass_individual_prerequisites():
    result = select_memory_budget(400 * 1024**2, 6 * GIB, prerequisites_met=True)
    assert result.selected_bytes == 4 * GIB
    assert result.status == 'provisional'


def test_audit_work_equivalence_passes_on_identical_trials():
    from scripts.benchmark_policy import audit_work_equivalence

    trial_base = {
        "status": "completed", "complete": True, "workload": "BC-small-MLP", "threads": 2, "repetition": 0,
        "dataset_hashes": {"raw_sha256": "a" * 64, "canonical_sha256": "b" * 64, "row_count": 569, "byte_count": 1000},
        "dataset_config_sha256": "c" * 64,
        "split_hashes": {"manifest_sha256": "d" * 64, "split_seed": 42, "model_seed": 42, "train_rows": 455, "holdout_rows": 114},
        "fold_hashes": [{"fold_index": 0, "fit_row_ids_sha256": "e" * 64, "validation_row_ids_sha256": "f" * 64,
                         "inner_fit_row_ids_sha256": "1" * 64, "inner_val_row_ids_sha256": "2" * 64}],
        "model_parameters": {"layers": [64, 32], "batch_size": 32,
                             "optimizer": {"initial": {"class": "Adam", "param_groups": [{"lr": 0.001, "parameter_count": 10}]},
                                           "final": {"class": "Adam", "param_groups": [{"lr": 0.001, "parameter_count": 10}]}}},
        "holdout_untouched": True,
        "epochs_trained": 54, "best_epoch": 44, "optimizer_steps": 648,
        "predictions_digest": "3" * 64,
        "best_loss": 0.123456,
    }
    trial_rep1 = dict(trial_base, repetition=1, threads=4, best_loss=0.1234565)  # within 1e-6
    audit = audit_work_equivalence([trial_base, trial_rep1])
    assert audit["passed"] is True
    assert len(audit["discrepancies"]) == 0


def test_audit_work_equivalence_rejects_mismatched_dataset_and_split_hashes():
    from scripts.benchmark_policy import audit_work_equivalence

    trial1 = {
        "status": "completed", "complete": True, "workload": "BC-classical", "threads": 2, "repetition": 0,
        "dataset_hashes": {"raw_sha256": "raw1", "canonical_sha256": "can1", "row_count": 569, "byte_count": 1000},
        "dataset_config_sha256": "cfg1",
        "split_hashes": {"manifest_sha256": "s1", "split_seed": 42, "model_seed": 42, "train_rows": 455, "holdout_rows": 114},
        "fold_hashes": [{"fold_index": 0, "fit_row_ids_sha256": "fit1", "validation_row_ids_sha256": "val1"}],
        "holdout_untouched": True,
        "predictions_digest": "pred1",
        "family_results": {
            "dummy": {"summary_metrics": {"f1": {"mean": 0.5, "std": 0.0}}, "predictions_digest": "p_dummy"}
        },
    }
    trial2 = dict(trial1, repetition=1, dataset_hashes={"raw_sha256": "raw2_DIFFERENT", "canonical_sha256": "can1", "row_count": 569, "byte_count": 1000})
    audit = audit_work_equivalence([trial1, trial2])
    assert audit["passed"] is False
    assert any("dataset" in d.lower() for d in audit["discrepancies"])

    trial3 = dict(trial1, repetition=1, split_hashes={"manifest_sha256": "s2_DIFFERENT", "split_seed": 42, "model_seed": 42, "train_rows": 455, "holdout_rows": 114})
    audit2 = audit_work_equivalence([trial1, trial3])
    assert audit2["passed"] is False
    assert any("split" in d.lower() for d in audit2["discrepancies"])


def test_audit_work_equivalence_rejects_unequal_optimizer_steps_and_epochs():
    from scripts.benchmark_policy import audit_work_equivalence

    trial1 = {
        "status": "completed", "complete": True, "workload": "BC-small-MLP", "threads": 2, "repetition": 0,
        "dataset_hashes": {"raw_sha256": "raw1", "canonical_sha256": "can1", "row_count": 569, "byte_count": 1000},
        "dataset_config_sha256": "cfg1",
        "split_hashes": {"manifest_sha256": "s1", "split_seed": 42, "model_seed": 42, "train_rows": 455, "holdout_rows": 114},
        "fold_hashes": [{"fold_index": 0, "fit_row_ids_sha256": "fit1", "validation_row_ids_sha256": "val1"}],
        "holdout_untouched": True,
        "epochs_trained": 54, "best_epoch": 44, "optimizer_steps": 648,
        "predictions_digest": "pred1",
        "best_loss": 0.123456,
    }
    trial2 = dict(trial1, repetition=1, threads=4, optimizer_steps=600)  # Unequal steps!
    audit = audit_work_equivalence([trial1, trial2])
    assert audit["passed"] is False
    assert any("optimizer step" in d.lower() or "unequal" in d.lower() for d in audit["discrepancies"])

    trial3 = dict(trial1, repetition=1, threads=4, epochs_trained=50)  # Unequal epochs!
    audit2 = audit_work_equivalence([trial1, trial3])
    assert audit2["passed"] is False
    assert any("epoch" in d.lower() or "unequal" in d.lower() for d in audit2["discrepancies"])


def test_audit_work_equivalence_rejects_metric_drift_beyond_protocol_tolerance():
    from scripts.benchmark_policy import audit_work_equivalence

    trial1 = {
        "status": "completed", "complete": True, "workload": "BC-classical", "threads": 2, "repetition": 0,
        "dataset_hashes": {"raw_sha256": "raw1", "canonical_sha256": "can1", "row_count": 569, "byte_count": 1000},
        "dataset_config_sha256": "cfg1",
        "split_hashes": {"manifest_sha256": "s1", "split_seed": 42, "model_seed": 42, "train_rows": 455, "holdout_rows": 114},
        "fold_hashes": [{"fold_index": 0, "fit_row_ids_sha256": "fit1", "validation_row_ids_sha256": "val1"}],
        "holdout_untouched": True,
        "predictions_digest": "pred1",
        "family_results": {
            "dummy": {"summary_metrics": {"f1": {"mean": 0.500000, "std": 0.0}}, "predictions_digest": "p_dummy"}
        },
    }
    # Metric drift: f1 changed to 0.5001 (diff = 1e-4 > 1e-6 and rel > 1e-5)
    trial2 = {
        "status": "completed", "complete": True, "workload": "BC-classical", "threads": 4, "repetition": 0,
        "dataset_hashes": {"raw_sha256": "raw1", "canonical_sha256": "can1", "row_count": 569, "byte_count": 1000},
        "dataset_config_sha256": "cfg1",
        "split_hashes": {"manifest_sha256": "s1", "split_seed": 42, "model_seed": 42, "train_rows": 455, "holdout_rows": 114},
        "fold_hashes": [{"fold_index": 0, "fit_row_ids_sha256": "fit1", "validation_row_ids_sha256": "val1"}],
        "holdout_untouched": True,
        "predictions_digest": "pred1",
        "family_results": {
            "dummy": {"summary_metrics": {"f1": {"mean": 0.500100, "std": 0.0}}, "predictions_digest": "p_dummy"}
        },
    }
    audit = audit_work_equivalence([trial1, trial2])
    assert audit["passed"] is False
    assert any("metric drift" in d.lower() or "tolerance" in d.lower() for d in audit["discrepancies"])


def test_validate_desktop_observation_per_thread_configuration():
    from scripts.benchmark_policy import validate_desktop_observation

    # Missing observation -> unverified
    obs_none = validate_desktop_observation(None, required_threads=4)
    assert obs_none["verified"] is False
    assert obs_none["passed"] is None

    # Incomplete observation (< 300s duration) -> unverified
    short_obs = {
        "threads": 4,
        "duration_seconds": 120.0,
        "passed": True,
        "no_visible_freezes_over_1s": True,
    }
    obs_short = validate_desktop_observation(short_obs, required_threads=4)
    assert obs_short["verified"] is False
    assert "duration" in obs_short["reason"].lower() or "300" in obs_short["reason"]

    # Wrong thread count -> unverified
    wrong_t_obs = {
        "threads": 2,
        "duration_seconds": 305.0,
        "passed": True,
        "no_visible_freezes_over_1s": True,
    }
    obs_wrong = validate_desktop_observation(wrong_t_obs, required_threads=4)
    assert obs_wrong["verified"] is False

    # Valid 5-minute observation -> verified
    valid_obs = {
        "threads": 4,
        "duration_seconds": 302.5,
        "passed": True,
        "no_visible_freezes_over_1s": True,
        "workload_observed": "Housing-classical",
        "interaction_types": ["editor", "browser"],
    }
    obs_valid = validate_desktop_observation(valid_obs, required_threads=4)
    assert obs_valid["verified"] is True
    assert obs_valid["passed"] is True

def test_audit_rejects_missing_comparability_evidence():
    from scripts.benchmark_policy import audit_work_equivalence
    trial = {
        "status": "completed", "complete": True, "workload": "BC-small-MLP",
        "dataset_hashes": {"raw_sha256": "r"}, "dataset_config_sha256": "c",
        "split_hashes": {"manifest_sha256": "s"}, "fold_hashes": [{"fold_index": 0}],
        "holdout_untouched": True,
    }
    assert not audit_work_equivalence([])["passed"]
    assert not audit_work_equivalence([trial, dict(trial)])["passed"]


def test_audit_rejects_missing_classical_metric_in_one_trial():
    from scripts.benchmark_policy import audit_work_equivalence
    trial = {
        "status": "completed", "complete": True, "workload": "BC-classical",
        "dataset_hashes": {"raw_sha256": "r"}, "dataset_config_sha256": "c",
        "split_hashes": {"manifest_sha256": "s"}, "fold_hashes": [{"fold_index": 0}],
        "holdout_untouched": True, "predictions_digest": "p",
        "family_results": {"dummy": {"predictions_digest": "p", "summary_metrics": {"f1": {"mean": 0.5}}}},
    }
    other = dict(trial, family_results={"dummy": {"predictions_digest": "p", "summary_metrics": {}}})
    assert not audit_work_equivalence([trial, other])["passed"]


def test_audit_rejects_single_fold_metric_drift_beyond_tolerance():
    from scripts.benchmark_policy import audit_work_equivalence

    trial1 = {
        "status": "completed", "complete": True, "workload": "BC-classical", "threads": 2, "repetition": 0,
        "dataset_hashes": {"raw_sha256": "raw1", "canonical_sha256": "can1", "row_count": 569, "byte_count": 1000},
        "dataset_config_sha256": "cfg1",
        "split_hashes": {"manifest_sha256": "s1", "split_seed": 42, "model_seed": 42, "train_rows": 455, "holdout_rows": 114},
        "fold_hashes": [
            {"fold_index": 0, "fit_row_ids_sha256": "f0", "validation_row_ids_sha256": "v0"},
            {"fold_index": 1, "fit_row_ids_sha256": "f1", "validation_row_ids_sha256": "v1"},
        ],
        "holdout_untouched": True,
        "predictions_digest": "pred1",
        "family_results": {
            "dummy": {
                "predictions_digest": "p_dummy",
                "summary_metrics": {"f1": {"mean": 0.500000, "std": 0.0}},
                "fold_results": [
                    {"fold_index": 0, "metrics": {"f1": 0.500000}},
                    {"fold_index": 1, "metrics": {"f1": 0.500000}},
                ],
            }
        },
    }
    # Drift on single fold 1 (diff = 0.005 > 1e-6 and rel > 1e-5), even if mean was identical
    trial2 = {
        "status": "completed", "complete": True, "workload": "BC-classical", "threads": 4, "repetition": 0,
        "dataset_hashes": {"raw_sha256": "raw1", "canonical_sha256": "can1", "row_count": 569, "byte_count": 1000},
        "dataset_config_sha256": "cfg1",
        "split_hashes": {"manifest_sha256": "s1", "split_seed": 42, "model_seed": 42, "train_rows": 455, "holdout_rows": 114},
        "fold_hashes": [
            {"fold_index": 0, "fit_row_ids_sha256": "f0", "validation_row_ids_sha256": "v0"},
            {"fold_index": 1, "fit_row_ids_sha256": "f1", "validation_row_ids_sha256": "v1"},
        ],
        "holdout_untouched": True,
        "predictions_digest": "pred1",
        "family_results": {
            "dummy": {
                "predictions_digest": "p_dummy",
                "summary_metrics": {"f1": {"mean": 0.500000, "std": 0.0}},
                "fold_results": [
                    {"fold_index": 0, "metrics": {"f1": 0.500000}},
                    {"fold_index": 1, "metrics": {"f1": 0.505000}},  # Single fold drift!
                ],
            }
        },
    }
    audit = audit_work_equivalence([trial1, trial2])
    assert audit["passed"] is False
    assert any("fold 1" in d.lower() or "metric drift" in d.lower() for d in audit["discrepancies"])


def test_evaluate_trial_eligibility_strictly_requires_work_equivalence_audit():
    from scripts.benchmark_policy import evaluate_trial_eligibility

    trial = {
        "status": "completed", "complete": True, "evidence_complete": True,
        "workload": "BC-classical",
        "threads": 4,
        "peak_rss_bytes": 100 * 1024 * 1024,
        "minimum_available_bytes": 6 * 1024 * 1024 * 1024,
        "p95_health_latency_ms": 20.0,
        "p95_job_status_latency_ms": 30.0,
        "max_probe_latency_ms": 50.0,
        "p95_normalized_cpu_percent": 30.0,
        "desktop_check_passed": True,
        "dataset_hashes": {"raw_sha256": "raw1", "canonical_sha256": "can1", "row_count": 569, "byte_count": 1000},
        "dataset_config_sha256": "cfg1",
        "split_hashes": {"manifest_sha256": "s1", "split_seed": 42, "model_seed": 42, "train_rows": 455, "holdout_rows": 114},
        "fold_hashes": [{"fold_index": 0, "fit_row_ids_sha256": "f0", "validation_row_ids_sha256": "v0"}],
        "holdout_untouched": True,
        "predictions_digest": "pred1",
    }
    # When work_equivalence_audit is omitted, trial must be INELIGIBLE
    res_no_audit = evaluate_trial_eligibility(trial)
    assert res_no_audit.is_eligible is False
    assert any("work equivalence audit" in r.lower() for r in res_no_audit.reasons)

    # When work_equivalence_audit is malformed or failed, trial must be INELIGIBLE
    res_bad_audit = evaluate_trial_eligibility(trial, work_equivalence_audit={"passed": False, "discrepancies": ("mismatch",)})
    assert res_bad_audit.is_eligible is False
    assert any("work equivalence" in r.lower() for r in res_bad_audit.reasons)

    # A bare assertion of success does not prove this trial was audited.
    res_good_audit = evaluate_trial_eligibility(trial, work_equivalence_audit={"passed": True, "discrepancies": ()})
    assert res_good_audit.is_eligible is False


def test_audit_rejects_trial_without_workload():
    from scripts.benchmark_policy import audit_work_equivalence

    assert not audit_work_equivalence([{"status": "completed", "complete": True}])["passed"]


def test_audit_rejects_classical_trials_with_missing_fold_metrics():
    from scripts.benchmark_policy import audit_work_equivalence

    trial = {
        "status": "completed", "complete": True, "workload": "BC-classical",
        "dataset_hashes": {"raw_sha256": "r"}, "dataset_config_sha256": "c",
        "split_hashes": {"manifest_sha256": "s"}, "fold_hashes": [{"fold_index": 0}],
        "holdout_untouched": True, "predictions_digest": "p",
        "family_results": {"dummy": {"predictions_digest": "p", "summary_metrics": {"f1": {"mean": 0.5}}}},
    }
    audit = audit_work_equivalence([trial, dict(trial)])
    assert not audit["passed"]
    assert any("fold" in reason.lower() for reason in audit["discrepancies"])


@pytest.mark.parametrize("key", ["dataset_hashes", "dataset_config_sha256", "split_hashes", "fold_hashes", "model_parameters", "predictions_digest"])
def test_audit_rejects_missing_mlp_evidence_even_if_both_trials_match(key):
    from scripts.benchmark_policy import audit_work_equivalence

    trial = {
        "status": "completed", "complete": True, "workload": "BC-small-MLP",
        "dataset_hashes": {"raw_sha256": "r", "canonical_sha256": "c", "row_count": 569, "byte_count": 100},
        "dataset_config_sha256": "config", "split_hashes": {"manifest_sha256": "s", "split_seed": 42, "model_seed": 42, "train_rows": 455, "holdout_rows": 114},
        "fold_hashes": [{"fold_index": 0, "fit_row_ids_sha256": "f", "validation_row_ids_sha256": "v"}],
        "model_parameters": {"layers": [64, 32], "batch_size": 32}, "holdout_untouched": True,
        "epochs_trained": 5, "best_epoch": 4, "optimizer_steps": 60, "best_loss": 0.2,
        "predictions_digest": "p",
    }
    del trial[key]
    assert not audit_work_equivalence([trial, dict(trial)])["passed"]


def test_work_equivalence_and_eligibility_reject_holdout_access_and_probe_failure():
    import copy
    from scripts.benchmark_policy import audit_work_equivalence

    base = {
        "status": "completed", "complete": True, "evidence_complete": True,
        "workload": "BC-small-MLP", "threads": 2, "repetition": 0,
        "peak_rss_bytes": 512 * 1024 * 1024, "minimum_available_bytes": 6 * GIB,
        "p95_health_latency_ms": 15.0, "p95_job_status_latency_ms": 25.0,
        "max_probe_latency_ms": 80.0, "p95_normalized_cpu_percent": 40.0,
        "desktop_check_passed": True,
        "dataset_hashes": {"raw_sha256": "a" * 64, "canonical_sha256": "b" * 64, "row_count": 569, "byte_count": 1000},
        "dataset_config_sha256": "c" * 64,
        "split_hashes": {"manifest_sha256": "d" * 64, "split_seed": 42, "model_seed": 42, "train_rows": 455, "holdout_rows": 114},
        "fold_hashes": [{"fold_index": 0, "fit_row_ids_sha256": "e" * 64, "validation_row_ids_sha256": "f" * 64,
                         "inner_fit_row_ids_sha256": "1" * 64, "inner_val_row_ids_sha256": "2" * 64}],
        "model_parameters": {"layers": [64, 32], "batch_size": 32,
                             "optimizer": {"initial": {"class": "Adam", "param_groups": [{"lr": 0.001, "parameter_count": 10}]},
                                           "final": {"class": "Adam", "param_groups": [{"lr": 0.001, "parameter_count": 10}]}}},
        "holdout_untouched": True,
        "epochs_trained": 20, "best_epoch": 10, "optimizer_steps": 200,
        "predictions_digest": "3" * 64, "best_loss": 0.25,
    }
    peer = copy.deepcopy(base)
    peer["threads"] = 4
    good_audit = audit_work_equivalence([base, peer])
    assert good_audit["passed"] is True
    assert evaluate_trial_eligibility(base, work_equivalence_audit=good_audit).is_eligible is True

    touched = copy.deepcopy(peer)
    touched["holdout_untouched"] = False
    bad_holdout = audit_work_equivalence([base, touched])
    assert bad_holdout["passed"] is False
    assert any("holdout" in d.lower() for d in bad_holdout["discrepancies"])
    elig_holdout = evaluate_trial_eligibility(touched, work_equivalence_audit=bad_holdout)
    assert elig_holdout.is_eligible is False
    assert any("holdout" in r.lower() for r in elig_holdout.reasons)

    bad_fold = copy.deepcopy(peer)
    bad_fold["fold_hashes"][0]["inner_fit_row_ids_sha256"] = "9" * 64
    fold_audit = audit_work_equivalence([base, bad_fold])
    assert fold_audit["passed"] is False
    assert evaluate_trial_eligibility(bad_fold, work_equivalence_audit=fold_audit).is_eligible is False

    bad_steps = copy.deepcopy(peer)
    bad_steps["optimizer_steps"] = 199
    step_audit = audit_work_equivalence([base, bad_steps])
    assert step_audit["passed"] is False
    assert evaluate_trial_eligibility(bad_steps, work_equivalence_audit=step_audit).is_eligible is False

    bad_probe = copy.deepcopy(peer)
    bad_probe["evidence_complete"] = False
    bad_probe["p95_health_latency_ms"] = None
    probe_audit = audit_work_equivalence([base, bad_probe])
    assert evaluate_trial_eligibility(bad_probe, work_equivalence_audit=probe_audit).is_eligible is False
