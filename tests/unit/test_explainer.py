"""Behavioral unit tests for the observed-metric explainer (P2.1).

Verifies:
- Deterministic rule-based commentary over persisted CV/profile manifests
- Baseline delta interpretation for maximize and minimize metrics
- Fold variance and narrow-margin commentary
- Leakage, imbalance, duplicate, and reduced-fold warnings
- Strict zero holdout disclosure before finalization (even if payload supplied)
- Accurate holdout metric extraction from metrics.metrics (never frozen CV primary_score)
- Directional shift accuracy for both maximize and minimize metrics
- Accurate finalization state guidance (unselected, in-progress, retryable, locked_failed, consumed, missing bundle)
- Zero network calls by default (blocking urlopen, opener, _open_loopback, and socket)
- Strict local-only Ollama policy (rejecting cloud models, requiring OLLAMA_NO_CLOUD=1, rejecting remote metadata)
- Graceful offline, timeout, HTTP protocol (IncompleteRead), and oversized-response fallback
- Module purity (no FastAPI/React/ML/cloud dependencies)
"""

from __future__ import annotations

import ast
from dataclasses import asdict
import http.client
import io
import json
from pathlib import Path
import socket
import urllib.error
import urllib.request

import pytest

import ml.evaluation.explainer as explainer_mod
from ml.evaluation.explainer import (
    ExperimentExplanation,
    LocalLlmConfig,
    explain_experiment,
)


def _classification_cv() -> dict:
    return {
        "ranked": [
            {
                "family": "random_forest",
                "mean": 0.4441,
                "std": 0.0109,
                "mean_fit_seconds": 1.52,
                "baseline_delta": 0.3271,
                "tied": False,
            },
            {
                "family": "hist_gradient_boosting",
                "mean": 0.4425,
                "std": 0.0129,
                "mean_fit_seconds": 0.85,
                "baseline_delta": 0.3255,
                "tied": False,
            },
            {
                "family": "dummy",
                "mean": 0.1170,
                "std": 0.0001,
                "mean_fit_seconds": 0.01,
                "baseline_delta": 0.0,
                "tied": False,
            },
        ],
        "unranked": ["mlp"],
    }


def _classification_candidates() -> list[dict]:
    return [
        {"candidate_id": "cand-rf", "family": "random_forest"},
        {"candidate_id": "cand-hgb", "family": "hist_gradient_boosting"},
        {"candidate_id": "cand-dummy", "family": "dummy"},
        {"candidate_id": "cand-mlp", "family": "mlp"},
    ]


def _training_profile_with_warnings() -> dict:
    return {
        "partition": "training",
        "row_count": 36168,
        "feature_count": 15,
        "target": {
            "task": "binary_classification",
            "class_counts": [[0, 31937], [1, 4231]],
            "minority_ratio": 0.085,
            "numeric": None,
        },
        "duplicates": {
            "feature_groups": 12,
            "feature_extra_rows": 18,
            "full_row_groups": 10,
            "full_row_extra_rows": 14,
            "conflicting_label_groups": 2,
        },
        "warnings": [
            {
                "code": "independence_assumption",
                "message": "Random splitting assumes independent rows.",
                "feature": None,
                "heuristic": True,
            },
            {
                "code": "class_imbalance",
                "message": "Training minority fraction is below 10%.",
                "feature": None,
                "heuristic": True,
            },
            {
                "code": "repeated_observations",
                "message": "Repeated selected features remain in training.",
                "feature": None,
                "heuristic": True,
            },
            {
                "code": "post_outcome_feature",
                "message": "Name may indicate post-outcome information.",
                "feature": "duration",
                "heuristic": True,
            },
            {
                "code": "id_like_feature",
                "message": "Name suggests an identifier.",
                "feature": "customer_id",
                "heuristic": True,
            },
        ],
    }


def _regression_cv() -> dict:
    return {
        "ranked": [
            {
                "family": "hist_gradient_boosting",
                "mean": 0.4701,
                "std": 0.0105,
                "mean_fit_seconds": 1.10,
                "baseline_delta": 0.6863,
                "tied": False,
            },
            {
                "family": "random_forest",
                "mean": 0.5108,
                "std": 0.0122,
                "mean_fit_seconds": 2.40,
                "baseline_delta": 0.6456,
                "tied": False,
            },
            {
                "family": "dummy",
                "mean": 1.1564,
                "std": 0.0148,
                "mean_fit_seconds": 0.01,
                "baseline_delta": 0.0,
                "tied": False,
            },
        ],
        "unranked": [],
    }


def _section(explanation: ExperimentExplanation, key: str):
    matches = [s for s in explanation.sections if s.key == key]
    assert len(matches) == 1, f"Expected exactly one '{key}' section"
    return matches[0]


def test_rule_based_explanation_is_deterministic_and_makes_zero_network_calls(monkeypatch):
    def forbid_network(*args, **kwargs):
        raise AssertionError("Default rule-based explainer must never perform network calls")

    monkeypatch.setattr(urllib.request, "urlopen", forbid_network)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", forbid_network)
    monkeypatch.setattr(explainer_mod, "_open_loopback", forbid_network)
    monkeypatch.setattr(socket, "create_connection", forbid_network)

    kwargs = dict(
        task="binary_classification",
        primary_metric="average_precision",
        direction="maximize",
        cv_comparison=_classification_cv(),
        candidates=_classification_candidates(),
        profile=_training_profile_with_warnings(),
        split_metadata={
            "fold_count": 3,
            "fold_warning": "Reduced to 3 folds due to minority class size.",
        },
        finalization_state="unselected",
    )

    first = explain_experiment(**kwargs)
    second = explain_experiment(**kwargs)
    explicit_disabled = explain_experiment(**kwargs, llm_config=LocalLlmConfig(enabled=False))

    assert asdict(first) == asdict(second) == asdict(explicit_disabled)
    assert first.engine == "rule_based"
    assert first.fallback_used is False
    assert first.fallback_reason is None
    assert first.llm_narrative is None
    assert first.holdout_disclosed is False
    assert first.partition_scope == "cross_validation_training"

    ranking = _section(first, "ranking")
    assert "random_forest" in ranking.summary
    assert "0.4441" in ranking.summary
    assert "mlp" in " ".join(ranking.details)

    baseline = _section(first, "baseline_delta")
    assert baseline.severity == "positive"
    assert "+0.3271" in baseline.summary
    assert "dummy" in baseline.summary.lower()

    variance = _section(first, "fold_variance")
    assert variance.severity == "warning"
    assert "0.0109" in variance.summary or any("0.0109" in d for d in variance.details)
    assert any("3 folds" in d or "Reduced to 3 folds" in d for d in variance.details)

    warnings_sec = _section(first, "leakage_and_imbalance")
    assert warnings_sec.severity == "warning"
    combined_warn = warnings_sec.summary + " " + " ".join(warnings_sec.details)
    assert "duration" in combined_warn
    assert "customer_id" in combined_warn
    assert "imbalance" in combined_warn.lower() or "8.5%" in combined_warn
    assert "duplicate" in combined_warn.lower() or "repeated" in combined_warn.lower()


def test_regression_minimize_direction_and_dummy_winner_warning():
    reg = explain_experiment(
        task="regression",
        primary_metric="rmse",
        direction="minimize",
        cv_comparison=_regression_cv(),
    )
    ranking = _section(reg, "ranking")
    assert "hist_gradient_boosting" in ranking.summary
    assert "lower is better" in ranking.summary.lower()
    baseline = _section(reg, "baseline_delta")
    assert baseline.severity == "positive"
    assert "+0.6863" in baseline.summary

    dummy_wins = explain_experiment(
        task="regression",
        primary_metric="rmse",
        direction="minimize",
        cv_comparison={
            "ranked": [
                {"family": "dummy", "mean": 1.0, "std": 0.02, "mean_fit_seconds": 0.01, "baseline_delta": 0.0, "tied": False},
                {"family": "ridge", "mean": 1.25, "std": 0.05, "mean_fit_seconds": 0.05, "baseline_delta": -0.25, "tied": False},
            ],
            "unranked": [],
        },
    )
    assert _section(dummy_wins, "ranking").severity == "warning"
    assert _section(dummy_wins, "baseline_delta").severity == "warning"


@pytest.mark.parametrize(
    "state",
    ["unselected", "reserved", "refitting", "evaluating", "retryable_pre_evaluation", "locked_failed", "consumed"],
)
def test_zero_holdout_disclosure_before_finalization_even_if_payload_supplied(state):
    secret_final = {
        "finalization_id": "fin-secret",
        "candidate_id": "cand-rf",
        "primary_metric": "average_precision",
        "primary_score": 0.4441,
        "metrics": {
            "sample_count": 9043,
            "metrics": [
                {"name": "average_precision", "value": 0.912345, "reason": None},
                {"name": "roc_auc", "value": 0.987654, "reason": None},
            ],
        },
    }
    captured_prompts: list[str] = []

    def fake_transport(_cfg: LocalLlmConfig, prompt: str) -> str:
        captured_prompts.append(prompt)
        return "Local summary without holdout."

    explanation = explain_experiment(
        task="binary_classification",
        primary_metric="average_precision",
        direction="maximize",
        cv_comparison=_classification_cv(),
        candidates=_classification_candidates(),
        finalization_state=state,
        final_result=secret_final,
        llm_config=LocalLlmConfig(enabled=True),
        llm_transport=fake_transport,
    )

    serialized = json.dumps(asdict(explanation))
    assert explanation.holdout_disclosed is False
    assert explanation.partition_scope == "cross_validation_training"
    assert "0.9123" not in serialized
    assert "0.9877" not in serialized
    assert "9043" not in serialized
    assert len(captured_prompts) == 1
    assert "0.9123" not in captured_prompts[0]
    assert "0.9877" not in captured_prompts[0]


def test_holdout_uses_actual_metrics_bundle_never_frozen_cv_primary_score():
    # Production worker payload stores frozen CV mean in top-level primary_score
    # and actual holdout score inside metrics.metrics.
    cv = {
        "ranked": [
            {"family": "random_forest", "mean": 0.8500, "std": 0.0030, "mean_fit_seconds": 0.4, "baseline_delta": 0.35, "tied": False},
            {"family": "dummy", "mean": 0.5000, "std": 0.0010, "mean_fit_seconds": 0.01, "baseline_delta": 0.0, "tied": False},
        ],
        "unranked": [],
    }
    worker_final = {
        "finalization_id": "fin-worker",
        "candidate_id": "cand-rf",
        "primary_metric": "f1",
        "primary_score": 0.8500,  # frozen CV mean from worker
        "metrics": {
            "task": "binary_classification",
            "sample_count": 114,
            "metrics": [
                {"name": "f1", "value": 0.6100, "reason": None},
                {"name": "roc_auc", "value": 0.7200, "reason": None},
            ],
        },
    }
    explanation = explain_experiment(
        task="binary_classification",
        primary_metric="f1",
        direction="maximize",
        cv_comparison=cv,
        candidates=[{"candidate_id": "cand-rf", "family": "random_forest"}],
        finalization_state="evaluated",
        final_result=worker_final,
    )
    assert explanation.holdout_disclosed is True
    assert explanation.partition_scope == "cross_validation_and_holdout"
    assert "0.6100" in explanation.headline
    assert "evaluated at 0.8500" not in explanation.headline
    holdout_sec = _section(explanation, "holdout")
    assert holdout_sec.severity == "warning"
    assert "0.6100" in holdout_sec.summary
    assert any("-0.2400" in d for d in holdout_sec.details)

    # Null holdout primary metric must stay null with its reason, never fall back to CV primary_score.
    null_final = {
        **worker_final,
        "metrics": {
            "task": "binary_classification",
            "sample_count": 114,
            "metrics": [
                {"name": "f1", "value": None, "reason": "zero_denominator"},
                {"name": "roc_auc", "value": 0.7200, "reason": None},
            ],
        },
    }
    null_exp = explain_experiment(
        task="binary_classification",
        primary_metric="f1",
        direction="maximize",
        cv_comparison=cv,
        candidates=[{"candidate_id": "cand-rf", "family": "random_forest"}],
        finalization_state="evaluated",
        final_result=null_final,
    )
    null_holdout = _section(null_exp, "holdout")
    assert null_holdout.severity == "warning"
    assert "null" in null_holdout.summary
    assert "zero_denominator" in null_holdout.summary
    assert "0.8500" not in null_holdout.summary
    assert "evaluated at null" in null_exp.headline


def test_holdout_directional_shift_accuracy_for_maximize_and_minimize():
    # Maximize: small drop > 2*std (0.8500 +/- 0.0030 -> 0.8400, shift -0.0100) MUST be warning, never positive/above CV.
    max_cv = {
        "ranked": [
            {"family": "random_forest", "mean": 0.8500, "std": 0.0030, "mean_fit_seconds": 0.4, "baseline_delta": 0.35, "tied": False},
        ],
        "unranked": [],
    }
    max_drop = explain_experiment(
        task="binary_classification",
        primary_metric="f1",
        direction="maximize",
        cv_comparison=max_cv,
        candidates=[{"candidate_id": "cand-rf", "family": "random_forest"}],
        finalization_state="evaluated",
        final_result={
            "candidate_id": "cand-rf",
            "primary_metric": "f1",
            "primary_score": 0.8500,
            "metrics": {"sample_count": 100, "metrics": [{"name": "f1", "value": 0.8400, "reason": None}]},
        },
    )
    max_drop_sec = _section(max_drop, "holdout")
    assert max_drop_sec.severity == "warning"
    assert any("-0.0100" in d and "worse than cv" in d.lower() for d in max_drop_sec.details)
    assert not any("above cv" in d.lower() for d in max_drop_sec.details)

    # Minimize (RMSE): higher RMSE on holdout (0.5000 +/- 0.0030 -> 0.5100) is WORSE (warning); lower (0.4900) is BETTER (positive).
    min_cv = {
        "ranked": [
            {"family": "ridge", "mean": 0.5000, "std": 0.0030, "mean_fit_seconds": 0.1, "baseline_delta": 0.50, "tied": False},
        ],
        "unranked": [],
    }
    min_worse = explain_experiment(
        task="regression",
        primary_metric="rmse",
        direction="minimize",
        cv_comparison=min_cv,
        candidates=[{"candidate_id": "cand-ridge", "family": "ridge"}],
        finalization_state="evaluated",
        final_result={
            "candidate_id": "cand-ridge",
            "primary_metric": "rmse",
            "primary_score": 0.5000,
            "metrics": {"sample_count": 100, "metrics": [{"name": "rmse", "value": 0.5100, "reason": None}]},
        },
    )
    min_worse_sec = _section(min_worse, "holdout")
    assert min_worse_sec.severity == "warning"
    assert any("-0.0100" in d and "worse than cv" in d.lower() for d in min_worse_sec.details)

    min_better = explain_experiment(
        task="regression",
        primary_metric="rmse",
        direction="minimize",
        cv_comparison=min_cv,
        candidates=[{"candidate_id": "cand-ridge", "family": "ridge"}],
        finalization_state="evaluated",
        final_result={
            "candidate_id": "cand-ridge",
            "primary_metric": "rmse",
            "primary_score": 0.5000,
            "metrics": {"sample_count": 100, "metrics": [{"name": "rmse", "value": 0.4900, "reason": None}]},
        },
    )
    min_better_sec = _section(min_better, "holdout")
    assert min_better_sec.severity == "positive"
    assert any("+0.0100" in d and "better than cv" in d.lower() for d in min_better_sec.details)


def test_finalization_state_guidance_distinguishes_consumed_locked_retryable_and_missing_bundle():
    common = dict(task="regression", primary_metric="rmse", direction="minimize", cv_comparison=_regression_cv())

    unselected = _section(explain_experiment(**common, finalization_state="unselected"), "holdout")
    assert any("select and freeze" in d.lower() for d in unselected.details)

    in_progress = _section(explain_experiment(**common, finalization_state="refitting"), "holdout")
    assert not any("select and freeze" in d.lower() for d in in_progress.details)
    assert "in progress" in in_progress.summary.lower() or "reserved" in in_progress.summary.lower()

    retryable = _section(explain_experiment(**common, finalization_state="retryable_pre_evaluation"), "holdout")
    assert not any("select and freeze" in d.lower() for d in retryable.details)
    assert any("retry" in d.lower() for d in retryable.details)

    for terminal in ("locked_failed", "consumed"):
        sec = _section(explain_experiment(**common, finalization_state=terminal), "holdout")
        assert sec.severity == "warning"
        assert not any("select and freeze" in d.lower() for d in sec.details)
        assert any("cannot be re-evaluated" in d.lower() or "permanently" in d.lower() for d in sec.details)

    missing_bundle = _section(
        explain_experiment(**common, finalization_state="evaluated", final_result=None),
        "holdout",
    )
    assert missing_bundle.severity == "warning"
    assert not any("select and freeze" in d.lower() for d in missing_bundle.details)
    assert "unavailable" in missing_bundle.summary.lower() or "could not be loaded" in missing_bundle.summary.lower()


def test_rejects_non_training_profile_partition():
    with pytest.raises(ValueError, match="training"):
        explain_experiment(
            task="regression",
            primary_metric="rmse",
            direction="minimize",
            cv_comparison=_regression_cv(),
            profile={"partition": "holdout", "row_count": 20, "feature_count": 2},
        )


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://api.openai.com/v1/chat/completions",
        "http://example.com:11434/api/generate",
        "http://192.168.1.5:11434/api/generate",
        "https://127.0.0.1:11434/api/generate",
        "http://user:pass@127.0.0.1:11434/api/generate",
        "file:///etc/passwd",
        "not-a-url",
    ],
)
def test_local_llm_config_rejects_non_loopback_or_cloud_endpoints(bad_url):
    with pytest.raises(ValueError):
        LocalLlmConfig(enabled=True, endpoint=bad_url)


@pytest.mark.parametrize(
    "cloud_model",
    [
        "gpt-oss:120b-cloud",
        "deepseek-v3:cloud",
        "qwen3-cloud",
        "llama3:CLOUD",
        "ollama.com/library/llama3.2",
        "registry.example.com/team/model:latest",
    ],
)
def test_local_llm_config_rejects_cloud_and_remote_model_names(cloud_model):
    with pytest.raises(ValueError):
        LocalLlmConfig(enabled=True, model=cloud_model)


@pytest.mark.parametrize(
    "status_payload,expected_reason",
    [
        ({"cloud": {"disabled": False}}, "local_llm_cloud_not_disabled"),
        ({"cloud": {}}, "local_llm_cloud_not_disabled"),
        ({"cloud": {"disabled": "true"}}, "local_llm_cloud_not_disabled"),
        ({}, "local_llm_cloud_not_disabled"),
        ("not-json", "local_llm_invalid_response"),
    ],
)
def test_local_llm_blocks_generate_post_when_daemon_cloud_not_disabled(
    monkeypatch, status_payload, expected_reason
):
    calls: list[tuple[str, str]] = []

    class _FakeResponse(io.BytesIO):
        status = 200

        def __init__(self, content: bytes, url: str):
            super().__init__(content)
            self._url = url

        def geturl(self):
            return self._url

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_open(req, timeout=None):
        calls.append((req.get_method(), req.full_url))
        if req.get_method() == "POST":
            raise AssertionError("POST /api/generate must never be sent when cloud.disabled is not True")
        raw = status_payload.encode("utf-8") if isinstance(status_payload, str) else json.dumps(status_payload).encode("utf-8")
        return _FakeResponse(raw, req.full_url)

    monkeypatch.setattr(explainer_mod, "_open_loopback", fake_open)

    result = explain_experiment(
        task="binary_classification",
        primary_metric="f1",
        direction="maximize",
        cv_comparison=_classification_cv(),
        candidates=_classification_candidates(),
        finalization_state="evaluated",
        final_result={
            "candidate_id": "cand-rf",
            "primary_metric": "f1",
            "metrics": {"sample_count": 50, "metrics": [{"name": "f1", "value": 0.91, "reason": None}]},
        },
        llm_config=LocalLlmConfig(enabled=True, endpoint="http://127.0.0.1:11434/api/generate", model="llama3.2"),
    )

    assert calls == [("GET", "http://127.0.0.1:11434/api/status")]
    assert result.engine == "rule_based"
    assert result.fallback_used is True
    assert result.fallback_reason == expected_reason
    assert result.llm_narrative is None


def test_local_llm_adapter_opt_in_and_graceful_fallbacks(monkeypatch):
    requests_seen: list[tuple[str, str, dict | None]] = []

    class _FakeResponse(io.BytesIO):
        status = 200

        def __init__(self, content: bytes, url: str = "http://127.0.0.1:11434/api/generate"):
            super().__init__(content)
            self._url = url

        def geturl(self):
            return self._url

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_open(req, timeout=None):
        method = req.get_method()
        if method == "GET" and req.full_url.endswith("/api/status"):
            requests_seen.append((method, req.full_url, None))
            return _FakeResponse(json.dumps({"cloud": {"disabled": True}}).encode("utf-8"), req.full_url)
        payload = json.loads(req.data.decode("utf-8"))
        requests_seen.append((method, req.full_url, payload))
        body = json.dumps({"response": "Observed CV shows hist_gradient_boosting leads with strong gain over Dummy."}).encode("utf-8")
        return _FakeResponse(body, req.full_url)

    monkeypatch.setattr(explainer_mod, "_open_loopback", fake_open)

    baseline_rule = explain_experiment(
        task="regression",
        primary_metric="rmse",
        direction="minimize",
        cv_comparison=_regression_cv(),
    )
    local_cfg = LocalLlmConfig(
        enabled=True,
        endpoint="http://127.0.0.1:11434/api/generate",
        model="llama3.2",
    )
    llm_result = explain_experiment(
        task="regression",
        primary_metric="rmse",
        direction="minimize",
        cv_comparison=_regression_cv(),
        llm_config=local_cfg,
    )

    assert len(requests_seen) == 2
    assert requests_seen[0] == ("GET", "http://127.0.0.1:11434/api/status", None)
    assert requests_seen[1][0] == "POST"
    assert requests_seen[1][1] == "http://127.0.0.1:11434/api/generate"
    assert requests_seen[1][2] is not None
    assert requests_seen[1][2]["model"] == "llama3.2"
    assert requests_seen[1][2]["stream"] is False
    assert llm_result.engine == "local_llm"
    assert llm_result.fallback_used is False
    assert llm_result.fallback_reason is None
    assert llm_result.llm_narrative == "Observed CV shows hist_gradient_boosting leads with strong gain over Dummy."
    assert llm_result.headline == baseline_rule.headline
    assert llm_result.sections == baseline_rule.sections

    # Offline (URLError), HTTP protocol error (IncompleteRead), and TimeoutError on status or generate -> local_llm_unavailable
    for exc in (
        urllib.error.URLError("Connection refused"),
        http.client.IncompleteRead(b'{"resp'),
        TimeoutError("timed out"),
    ):
        monkeypatch.setattr(
            explainer_mod,
            "_open_loopback",
            lambda _req, timeout=None, _e=exc: (_ for _ in ()).throw(_e),
        )
        fb = explain_experiment(
            task="regression",
            primary_metric="rmse",
            direction="minimize",
            cv_comparison=_regression_cv(),
            llm_config=local_cfg,
        )
        assert fb.engine == "rule_based"
        assert fb.fallback_used is True
        assert fb.fallback_reason == "local_llm_unavailable"
        assert fb.llm_narrative is None
        assert fb.headline == baseline_rule.headline
        assert fb.sections == baseline_rule.sections

    # Invalid JSON, oversized response, and remote-proxied metadata on generate -> local_llm_invalid_response
    bad_payloads = [
        b"not-json",
        b"x" * (local_cfg.max_response_bytes + 10),
        json.dumps({"response": "proxied", "remote_host": "https://ollama.com"}).encode("utf-8"),
        json.dumps({"response": "proxied", "remote_model": "gpt-oss:120b"}).encode("utf-8"),
    ]
    for raw_body in bad_payloads:
        def _status_ok_then_bad(req, timeout=None, _b=raw_body):
            if req.get_method() == "GET" and req.full_url.endswith("/api/status"):
                return _FakeResponse(json.dumps({"cloud": {"disabled": True}}).encode("utf-8"), req.full_url)
            return _FakeResponse(_b, req.full_url)

        monkeypatch.setattr(explainer_mod, "_open_loopback", _status_ok_then_bad)
        bad_fb = explain_experiment(
            task="regression",
            primary_metric="rmse",
            direction="minimize",
            cv_comparison=_regression_cv(),
            llm_config=local_cfg,
        )
        assert bad_fb.engine == "rule_based"
        assert bad_fb.fallback_used is True
        assert bad_fb.fallback_reason == "local_llm_invalid_response"
        assert bad_fb.llm_narrative is None


def test_empty_cv_and_tied_leaders_commentary():
    empty = explain_experiment(
        task="regression",
        primary_metric="rmse",
        direction="minimize",
        cv_comparison=None,
    )
    assert empty.engine == "rule_based"
    assert empty.holdout_disclosed is False
    assert "awaiting" in empty.headline.lower()
    assert _section(empty, "ranking").severity == "info"

    tied = explain_experiment(
        task="binary_classification",
        primary_metric="f1",
        direction="maximize",
        cv_comparison={
            "ranked": [
                {"family": "logistic", "mean": 0.9100, "std": 0.0100, "mean_fit_seconds": 0.05, "baseline_delta": 0.21, "tied": True},
                {"family": "random_forest", "mean": 0.9100, "std": 0.0120, "mean_fit_seconds": 0.30, "baseline_delta": 0.21, "tied": True},
                {"family": "dummy", "mean": 0.7000, "std": 0.0000, "mean_fit_seconds": 0.01, "baseline_delta": 0.0, "tied": False},
            ],
            "unranked": [],
        },
    )
    assert "tied" in _section(tied, "ranking").summary.lower()
    assert _section(tied, "fold_variance").severity == "warning"


def test_explainer_module_has_no_web_ml_or_cloud_imports():
    path = Path("ml/evaluation/explainer.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {"fastapi", "starlette", "pydantic", "apps", "pandas", "sklearn", "torch", "openai", "anthropic", "httpx", "requests"}
    assert imported.isdisjoint(forbidden), f"Forbidden imports in ml/evaluation/explainer.py: {imported & forbidden}"
