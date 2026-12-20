"""Pure observed-metric educational explainer (rule-based + optional local Ollama).

Consumes ONLY persisted aggregate CV/profile/split summaries and (once evaluated)
verified finalization metric aggregates. Never reads files, raw dataset rows, or
holdout data prior to finalization. Has zero web, ML, or cloud dependencies.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import http.client
import json
import math
import re
from typing import Any, Literal
import urllib.error
from urllib.parse import urlsplit
import urllib.request

DEFAULT_LOCAL_LLM_ENDPOINT = "http://127.0.0.1:11434/api/generate"
DEFAULT_LOCAL_LLM_MODEL = "llama3.2"
DEFAULT_LOCAL_LLM_TIMEOUT_SECONDS = 3.0
DEFAULT_MAX_RESPONSE_BYTES = 16384
MAX_NARRATIVE_CHARS = 1200

_LOCAL_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(?::[A-Za-z0-9][A-Za-z0-9._-]*)?$")
_MODEL_TOKEN_SPLIT_RE = re.compile(r"[:._-]+")


def validate_local_llm_model(model: str) -> str:
    """Allow only strict local Ollama model names; reject remote registries and cloud tags."""
    if not isinstance(model, str) or not model or len(model) > 128 or not model.isascii():
        raise ValueError("Local LLM model name must be a nonempty ASCII string up to 128 chars")
    if not _LOCAL_MODEL_RE.match(model):
        raise ValueError("Local LLM model name must be a plain local name[:tag] without registry paths")
    tokens = {tok.casefold() for tok in _MODEL_TOKEN_SPLIT_RE.split(model) if tok}
    if "cloud" in tokens:
        raise ValueError("Cloud-tagged Ollama models are forbidden in local-only mode")
    return model


@dataclass(frozen=True, slots=True)
class LocalLlmConfig:
    """Explicit opt-in configuration for a local-only loopback LLM (e.g., Ollama)."""

    enabled: bool = False
    endpoint: str = DEFAULT_LOCAL_LLM_ENDPOINT
    model: str = DEFAULT_LOCAL_LLM_MODEL
    timeout_seconds: float = DEFAULT_LOCAL_LLM_TIMEOUT_SECONDS
    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        validate_loopback_llm_endpoint(self.endpoint)
        validate_local_llm_model(self.model)
        if (
            type(self.timeout_seconds) not in (int, float)
            or not math.isfinite(self.timeout_seconds)
            or not 0.1 <= float(self.timeout_seconds) <= 30.0
        ):
            raise ValueError("timeout_seconds must be a finite number between 0.1 and 30.0")
        if (
            type(self.max_response_bytes) is not int
            or not 256 <= self.max_response_bytes <= 65536
        ):
            raise ValueError("max_response_bytes must be an integer between 256 and 65536")


@dataclass(frozen=True, slots=True)
class ExplanationSection:
    key: str
    title: str
    severity: Literal["info", "warning", "positive"]
    summary: str
    details: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ExperimentExplanation:
    schema_version: int
    engine: Literal["rule_based", "local_llm"]
    fallback_used: bool
    fallback_reason: str | None
    partition_scope: Literal["cross_validation_training", "cross_validation_and_holdout"]
    holdout_disclosed: bool
    headline: str
    sections: tuple[ExplanationSection, ...]
    llm_narrative: str | None = None


@dataclass(frozen=True, slots=True)
class _RankedRow:
    family: str
    mean: float
    std: float
    mean_fit_seconds: float | None
    baseline_delta: float | None
    tied: bool
    candidate_id: str | None


def validate_loopback_llm_endpoint(endpoint: str) -> str:
    """Ensure local LLM endpoint strictly targets loopback HTTP with no credentials."""
    if not isinstance(endpoint, str) or not endpoint or len(endpoint) > 256:
        raise ValueError("Local LLM endpoint must be a nonempty loopback HTTP URL")
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in ("127.0.0.1", "localhost")
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
        or parsed.netloc.endswith(":")
    ):
        raise ValueError("Local LLM endpoint must be a loopback http://127.0.0.1 or http://localhost URL")
    try:
        port = parsed.port
    except ValueError:
        raise ValueError("Local LLM endpoint has an invalid port") from None
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("Local LLM endpoint port must be between 1 and 65535")
    return endpoint


def _finite_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if math.isfinite(fval):
            return fval
    return None


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _fmt_signed(value: float | None, digits: int = 4) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    prefix = "+" if value > 0 else ""
    return f"{prefix}{value:.{digits}f}"


def _parse_ranked(cv_comparison: Mapping[str, Any] | None) -> tuple[list[_RankedRow], list[str]]:
    if not cv_comparison:
        return [], []
    ranked: list[_RankedRow] = []
    for raw in cv_comparison.get("ranked") or ():
        if not isinstance(raw, Mapping):
            continue
        family = str(raw.get("family") or "").strip()
        mean = _finite_float(raw.get("mean"))
        std = _finite_float(raw.get("std"))
        if not family or mean is None or std is None or std < 0:
            continue
        raw_cid = raw.get("candidate_id")
        cand_id = str(raw_cid) if isinstance(raw_cid, str) and raw_cid else None
        ranked.append(
            _RankedRow(
                family=family,
                mean=mean,
                std=std,
                mean_fit_seconds=_finite_float(raw.get("mean_fit_seconds")),
                baseline_delta=_finite_float(raw.get("baseline_delta")),
                tied=bool(raw.get("tied", False)),
                candidate_id=cand_id,
            )
        )
    unranked: list[str] = []
    for item in cv_comparison.get("unranked") or ():
        if isinstance(item, Mapping):
            fam = str(item.get("family") or "").strip()
            if fam:
                unranked.append(fam)
        elif isinstance(item, str) and item.strip():
            unranked.append(item.strip())
    return ranked, unranked


def _build_ranking_section(
    ranked: list[_RankedRow],
    unranked: list[str],
    primary_metric: str,
    direction: str,
) -> ExplanationSection:
    dir_phrase = "higher is better" if direction == "maximize" else "lower is better"
    if not ranked:
        severity: Literal["info", "warning", "positive"] = "warning" if unranked else "info"
        summary = (
            f"No eligible cross-validation models are ranked on {primary_metric} ({dir_phrase}) yet."
        )
        details: list[str] = []
        if unranked:
            details.append(f"Unranked / failed candidates ({len(unranked)}): {', '.join(unranked)}.")
        return ExplanationSection(
            key="ranking",
            title="Cross-Validation Ranking",
            severity=severity,
            summary=summary,
            details=tuple(details),
        )

    leader = ranked[0]
    details = []
    for idx, entry in enumerate(ranked, start=1):
        tie_tag = " [tied]" if entry.tied else ""
        fit_note = (
            f", mean fit {entry.mean_fit_seconds:.2f}s"
            if entry.mean_fit_seconds is not None
            else ""
        )
        details.append(
            f"#{idx} {entry.family}: {primary_metric} {_fmt(entry.mean)} +/- {_fmt(entry.std)}"
            f"{fit_note}{tie_tag}."
        )
    if unranked:
        details.append(
            f"Unranked / ineligible candidates ({len(unranked)}): {', '.join(unranked)} "
            "(excluded from CV ranking)."
        )

    if leader.family == "dummy":
        summary = (
            f"The Dummy baseline leads CV ranking on {primary_metric} ({dir_phrase}) at "
            f"{_fmt(leader.mean)} +/- {_fmt(leader.std)}; no learned model outperformed it."
        )
        return ExplanationSection("ranking", "Cross-Validation Ranking", "warning", summary, tuple(details))

    if len(ranked) >= 2:
        second = ranked[1]
        gap = abs(leader.mean - second.mean)
        if leader.tied:
            summary = (
                f"{leader.family} and {second.family} are tied for #1 on CV {primary_metric} "
                f"({dir_phrase}) at {_fmt(leader.mean)} +/- {_fmt(leader.std)} "
                f"(tie broken by mean fit time)."
            )
        else:
            summary = (
                f"{leader.family} leads CV on {primary_metric} ({dir_phrase}) with "
                f"{_fmt(leader.mean)} +/- {_fmt(leader.std)}, ahead of {second.family} "
                f"({_fmt(second.mean)}) by {_fmt(gap)}."
            )
    else:
        summary = (
            f"{leader.family} is the only ranked CV candidate on {primary_metric} ({dir_phrase}) "
            f"at {_fmt(leader.mean)} +/- {_fmt(leader.std)}."
        )
    return ExplanationSection("ranking", "Cross-Validation Ranking", "positive", summary, tuple(details))


def _build_baseline_section(
    ranked: list[_RankedRow],
    primary_metric: str,
) -> ExplanationSection:
    if not ranked:
        return ExplanationSection(
            key="baseline_delta",
            title="Baseline Comparison vs. Dummy",
            severity="info",
            summary="Baseline comparison is unavailable until cross-validation completes.",
        )

    dummy = next((entry for entry in ranked if entry.family == "dummy"), None)
    learned = [entry for entry in ranked if entry.family != "dummy"]

    if dummy is None:
        return ExplanationSection(
            key="baseline_delta",
            title="Baseline Comparison vs. Dummy",
            severity="warning",
            summary=(
                f"Dummy baseline is not ranked on {primary_metric}, so improvement over a trivial "
                "baseline cannot be quantified."
            ),
        )
    if not learned:
        return ExplanationSection(
            key="baseline_delta",
            title="Baseline Comparison vs. Dummy",
            severity="info",
            summary=(
                f"Only the Dummy baseline is ranked ({primary_metric} {_fmt(dummy.mean)} +/- "
                f"{_fmt(dummy.std)})."
            ),
        )

    best_learned = learned[0]
    delta = best_learned.baseline_delta
    beating = [e for e in learned if e.baseline_delta is not None and e.baseline_delta > 1e-8]
    trailing = [e for e in learned if e.baseline_delta is not None and e.baseline_delta < -1e-8]
    details = [
        f"Dummy baseline CV {primary_metric}: {_fmt(dummy.mean)} +/- {_fmt(dummy.std)}.",
        f"{len(beating)} of {len(learned)} ranked learned model(s) outperformed the Dummy baseline.",
    ]
    if trailing:
        details.append(
            f"Models trailing Dummy: {', '.join(e.family for e in trailing)}."
        )

    if delta is None:
        return ExplanationSection(
            key="baseline_delta",
            title="Baseline Comparison vs. Dummy",
            severity="warning",
            summary=f"Baseline delta for {best_learned.family} could not be computed.",
            details=tuple(details),
        )
    if delta > 1e-8:
        summary = (
            f"{best_learned.family} improves over the Dummy baseline by {_fmt_signed(delta)} "
            f"on {primary_metric} ({_fmt(best_learned.mean)} vs. Dummy {_fmt(dummy.mean)})."
        )
        severity: Literal["info", "warning", "positive"] = "positive"
    elif abs(delta) <= 1e-8:
        summary = (
            f"{best_learned.family} matches the Dummy baseline on {primary_metric} "
            f"({_fmt(best_learned.mean)}) with no measurable gain."
        )
        severity = "warning"
    else:
        summary = (
            f"Best learned model ({best_learned.family}) trails the Dummy baseline by "
            f"{_fmt_signed(delta)} on {primary_metric}; review features, target framing, or model setup."
        )
        severity = "warning"
    return ExplanationSection("baseline_delta", "Baseline Comparison vs. Dummy", severity, summary, tuple(details))


def _build_variance_section(
    ranked: list[_RankedRow],
    primary_metric: str,
    split_metadata: Mapping[str, Any] | None,
) -> ExplanationSection:
    if not ranked:
        return ExplanationSection(
            key="fold_variance",
            title="Cross-Fold Variance & Stability",
            severity="info",
            summary="Fold-to-fold variance will be reported once cross-validation produces ranked candidates.",
        )

    leader = ranked[0]
    details: list[str] = []
    warn = False

    rel_std = leader.std / max(abs(leader.mean), 1e-6)
    if leader.std > 0.01 and rel_std >= 0.15:
        warn = True
        details.append(
            f"{leader.family} exhibits notable fold spread (std {_fmt(leader.std)}, "
            f"~{rel_std * 100:.1f}% of mean magnitude)."
        )
    else:
        details.append(
            f"{leader.family} cross-fold spread is {_fmt(leader.std)} around mean {_fmt(leader.mean)}."
        )

    if len(ranked) >= 2:
        second = ranked[1]
        gap = abs(leader.mean - second.mean)
        combined_ref = max(leader.std, second.std)
        if combined_ref > 0 and gap <= combined_ref:
            warn = True
            details.append(
                f"Narrow margin: gap between {leader.family} and {second.family} "
                f"({_fmt(gap)}) is smaller than fold std ({_fmt(combined_ref)}), so fold-level "
                "rankings may overlap."
            )
        else:
            details.append(
                f"Separation from runner-up ({second.family}): {_fmt(gap)} vs. leader fold std "
                f"{_fmt(leader.std)}."
            )

    learned = [e for e in ranked if e.family != "dummy"]
    if len(learned) >= 2:
        most_variable = max(learned, key=lambda e: (e.std, e.family))
        most_stable = min(learned, key=lambda e: (e.std, e.family))
        if most_variable.family != most_stable.family:
            details.append(
                f"Among learned models, {most_stable.family} is most stable across folds "
                f"(std {_fmt(most_stable.std)}) and {most_variable.family} shows the widest spread "
                f"(std {_fmt(most_variable.std)})."
            )

    fold_count = split_metadata.get("fold_count") if isinstance(split_metadata, Mapping) else None
    fold_warning = str(split_metadata.get("fold_warning") or "").strip() if isinstance(split_metadata, Mapping) else ""
    if isinstance(fold_count, int) and fold_count < 5:
        warn = True
        if fold_warning:
            details.append(f"Reduced CV fold count ({fold_count} folds): {fold_warning}")
        else:
            details.append(f"CV ran with {fold_count} folds (< 5), which increases metric variance.")

    if warn:
        summary = (
            f"Fold variance warrants caution on {primary_metric}: {leader.family} has std "
            f"{_fmt(leader.std)}; inspect fold stability before treating small rank gaps as decisive."
        )
        severity: Literal["info", "warning", "positive"] = "warning"
    else:
        summary = (
            f"Cross-fold scores are consistent on {primary_metric}: {leader.family} achieved "
            f"{_fmt(leader.mean)} +/- {_fmt(leader.std)}."
        )
        severity = "info"
    return ExplanationSection("fold_variance", "Cross-Fold Variance & Stability", severity, summary, tuple(details))


def _build_leakage_and_imbalance_section(
    task: str,
    primary_metric: str,
    profile: Mapping[str, Any] | None,
    split_metadata: Mapping[str, Any] | None,
) -> ExplanationSection:
    if profile is not None:
        partition = profile.get("partition")
        if partition is not None and partition != "training":
            raise ValueError("Explainer only accepts training-partition profile metadata")

    details: list[str] = []
    actionable_count = 0

    warnings_raw = (profile.get("warnings") or ()) if isinstance(profile, Mapping) else ()
    post_outcome_feats: list[str] = []
    id_like_feats: list[str] = []
    constant_feats: list[str] = []
    missing_feats: list[str] = []
    has_imbalance_warning = False
    has_duplicate_warning = False

    for item in warnings_raw:
        if not isinstance(item, Mapping):
            continue
        code = str(item.get("code") or "")
        feat = item.get("feature")
        feat_name = str(feat) if isinstance(feat, str) and feat else None
        if code == "post_outcome_feature" and feat_name:
            post_outcome_feats.append(feat_name)
        elif code == "id_like_feature" and feat_name:
            id_like_feats.append(feat_name)
        elif code == "constant_feature" and feat_name:
            constant_feats.append(feat_name)
        elif code == "all_missing_feature" and feat_name:
            missing_feats.append(feat_name)
        elif code == "class_imbalance":
            has_imbalance_warning = True
        elif code == "repeated_observations":
            has_duplicate_warning = True

    if post_outcome_feats:
        actionable_count += 1
        details.append(
            f"Potential leakage / post-outcome feature(s) flagged on training schema: "
            f"{', '.join(sorted(set(post_outcome_feats)))}. Verify availability at prediction time."
        )
    if id_like_feats:
        actionable_count += 1
        details.append(
            f"Identifier-like feature(s) flagged: {', '.join(sorted(set(id_like_feats)))}. "
            "IDs can cause memorization or signal non-independent rows."
        )

    minority_ratio: float | None = None
    if isinstance(profile, Mapping) and isinstance(profile.get("target"), Mapping):
        minority_ratio = _finite_float(profile["target"].get("minority_ratio"))
    if task == "binary_classification" and (has_imbalance_warning or (minority_ratio is not None and minority_ratio < 0.2)):
        actionable_count += 1
        ratio_text = f" ({minority_ratio * 100:.1f}% minority class in training)" if minority_ratio is not None else ""
        details.append(
            f"Class imbalance detected{ratio_text}. Prefer precision-recall metrics "
            f"(e.g., average_precision or f1; current primary metric: {primary_metric}) over accuracy."
        )

    duplicates = profile.get("duplicates") if isinstance(profile, Mapping) else None
    extra_rows = int(duplicates.get("feature_extra_rows", 0)) if isinstance(duplicates, Mapping) else 0
    conflicts = int(duplicates.get("conflicting_label_groups", 0)) if isinstance(duplicates, Mapping) else 0
    if has_duplicate_warning or extra_rows > 0 or conflicts > 0:
        actionable_count += 1
        conflict_note = (
            f" including {conflicts} conflicting-label group(s)" if conflicts > 0 else ""
        )
        details.append(
            f"Repeated feature rows present in training ({extra_rows} extra row(s){conflict_note}). "
            "Random CV splits can overstate generalization if duplicate/clustered entities span folds."
        )

    if missing_feats:
        actionable_count += 1
        details.append(f"All-missing training feature(s): {', '.join(sorted(set(missing_feats)))}.")
    if constant_feats:
        actionable_count += 1
        details.append(f"Constant training feature(s): {', '.join(sorted(set(constant_feats)))}.")

    fold_warning = str(split_metadata.get("fold_warning") or "").strip() if isinstance(split_metadata, Mapping) else ""
    if fold_warning:
        actionable_count += 1
        details.append(f"Split adaptation warning: {fold_warning}")

    algorithm = split_metadata.get("algorithm") if isinstance(split_metadata, Mapping) else None
    if algorithm == "group_kfold":
        details.append("GroupKFold keeps each declared group on one side of every fit and validation split.")
    elif algorithm == "time_series_split":
        details.append("TimeSeriesSplit fits on earlier rows only. Initial history has no validation predictions.")
    else:
        details.append(
            "Preprocessing, encoding, and early stopping were fit fold-locally; random splitting still "
            "assumes independent observations (no hidden group or time leakage)."
        )

    if actionable_count > 0:
        summary = (
            f"{actionable_count} training-data or protocol warning(s) detected; review potential "
            "leakage, imbalance, or duplicate-row effects before finalizing."
        )
        severity: Literal["info", "warning", "positive"] = "warning"
    else:
        summary = "No heuristic leakage, class-imbalance, or duplicate-row warnings were flagged in training metadata."
        severity = "info"

    return ExplanationSection(
        key="leakage_and_imbalance",
        title="Leakage, Imbalance & Data-Quality Warnings",
        severity=severity,
        summary=summary,
        details=tuple(details),
    )


def _find_finalized_family(
    final_result: Mapping[str, Any],
    ranked: list[_RankedRow],
    candidates: Sequence[Mapping[str, Any]],
) -> tuple[str | None, float | None, float | None]:
    cand_id = final_result.get("candidate_id")
    family: str | None = None
    if isinstance(cand_id, str) and cand_id:
        for cand in candidates:
            if isinstance(cand, Mapping) and cand.get("candidate_id") == cand_id:
                fam = cand.get("family")
                if isinstance(fam, str) and fam:
                    family = fam
                    break
        if family is None:
            for entry in ranked:
                if entry.candidate_id == cand_id:
                    family = entry.family
                    break
    if family is None and isinstance(final_result.get("family"), str):
        family = str(final_result["family"])

    cv_match = next((e for e in ranked if family is not None and e.family == family), None)
    if cv_match is not None:
        return family, cv_match.mean, cv_match.std
    return family, None, None


def _extract_holdout_primary_metric(
    final_result: Mapping[str, Any],
    primary_metric: str,
) -> tuple[float | None, str | None]:
    """Read the actual evaluated holdout primary metric from metrics.metrics only.

    Never reads top-level ``primary_score``, which stores the frozen CV mean in
    production worker finalization payloads.
    """
    metrics_bundle = final_result.get("metrics")
    if isinstance(metrics_bundle, Mapping):
        for item in metrics_bundle.get("metrics") or ():
            if isinstance(item, Mapping) and item.get("name") == primary_metric:
                val = _finite_float(item.get("value"))
                raw_reason = item.get("reason")
                reason = str(raw_reason).strip() if isinstance(raw_reason, str) and raw_reason.strip() else None
                return val, reason
    return None, "metric_unavailable"


def _build_undisclosed_holdout_section(finalization_state: str) -> ExplanationSection:
    state = finalization_state or "unselected"
    if state == "unselected":
        return ExplanationSection(
            key="holdout",
            title="Holdout Evaluation Status",
            severity="info",
            summary=(
                "Holdout partition remains locked and undisclosed (finalization state: unselected). "
                "All observations above are based solely on cross-validation and training-only metadata."
            ),
            details=(
                "Select and freeze one candidate when ready to execute the one-time holdout evaluation.",
            ),
        )
    if state in ("reserved", "refitting", "evaluating"):
        return ExplanationSection(
            key="holdout",
            title="Holdout Evaluation Status",
            severity="info",
            summary=(
                f"Holdout evaluation is reserved or in progress (finalization state: {state}); "
                "holdout metrics remain undisclosed until evaluation completes."
            ),
            details=(
                "Wait for the active finalization job to complete before reviewing holdout outcomes.",
            ),
        )
    if state == "retryable_pre_evaluation":
        return ExplanationSection(
            key="holdout",
            title="Holdout Evaluation Status",
            severity="warning",
            summary=(
                "Finalization failed before holdout evaluation started (state: retryable_pre_evaluation); "
                "holdout remains untouched and undisclosed."
            ),
            details=(
                "You may retry finalization for the already-frozen candidate without altering the selection.",
            ),
        )
    if state == "locked_failed":
        return ExplanationSection(
            key="holdout",
            title="Holdout Evaluation Status",
            severity="warning",
            summary=(
                "Finalization failed after holdout authorization was consumed (state: locked_failed)."
            ),
            details=(
                "This evaluation scope is permanently locked and cannot be re-evaluated.",
            ),
        )
    if state == "consumed":
        return ExplanationSection(
            key="holdout",
            title="Holdout Evaluation Status",
            severity="warning",
            summary=(
                "This holdout evaluation scope has already been permanently consumed (state: consumed)."
            ),
            details=(
                "One-time holdout scopes cannot be re-evaluated.",
            ),
        )
    if state == "evaluated":
        return ExplanationSection(
            key="holdout",
            title="Holdout Evaluation Status",
            severity="warning",
            summary=(
                "Finalization is marked evaluated, but the verified holdout result bundle is unavailable "
                "and could not be loaded."
            ),
            details=(
                "This holdout evaluation scope remains permanently consumed and cannot be re-evaluated.",
            ),
        )
    return ExplanationSection(
        key="holdout",
        title="Holdout Evaluation Status",
        severity="info",
        summary=(
            f"Holdout partition remains undisclosed (finalization state: {state}). "
            "All observations above are based solely on cross-validation and training-only metadata."
        ),
    )


def _build_holdout_section(
    *,
    primary_metric: str,
    direction: str,
    ranked: list[_RankedRow],
    candidates: Sequence[Mapping[str, Any]],
    finalization_state: str,
    final_result: Mapping[str, Any] | None,
) -> tuple[ExplanationSection, bool]:
    # Strict anti-leakage gate: NEVER inspect or disclose final_result unless state == "evaluated".
    if finalization_state != "evaluated" or not isinstance(final_result, Mapping):
        return _build_undisclosed_holdout_section(finalization_state), False

    evaluated_metric = str(final_result.get("primary_metric") or primary_metric)
    holdout_score, null_reason = _extract_holdout_primary_metric(final_result, evaluated_metric)
    family, cv_mean, cv_std = _find_finalized_family(final_result, ranked, candidates)
    label = family or "Selected candidate"

    details_list: list[str] = []
    severity: Literal["info", "warning", "positive"] = "info"

    if holdout_score is None:
        severity = "warning"
        reason_suffix = f" ({null_reason})" if null_reason else ""
        details_list.append(
            f"Primary holdout metric {evaluated_metric} is null{reason_suffix} and cannot be numerically "
            "compared against CV."
        )
        summary = (
            f"One-time holdout evaluation completed for {label}: "
            f"{evaluated_metric} = null{reason_suffix}."
        )
    else:
        if cv_mean is not None:
            diff_in_good_dir = (
                holdout_score - cv_mean if direction == "maximize" else cv_mean - holdout_score
            )
            abs_diff = abs(holdout_score - cv_mean)
            if cv_std is not None and cv_std > 1e-9:
                z = abs_diff / cv_std
                if z <= 1.0:
                    severity = "positive" if diff_in_good_dir >= 0 else "info"
                    alignment = "within 1 CV fold standard deviation of the CV mean"
                elif z <= 2.0:
                    severity = "info"
                    alignment = "within 2 CV fold standard deviations of the CV mean"
                elif diff_in_good_dir < 0:
                    severity = "warning"
                    alignment = "worse than CV by more than 2 fold standard deviations"
                else:
                    severity = "positive"
                    alignment = "better than CV by more than 2 fold standard deviations"
                details_list.append(
                    f"CV vs. Holdout comparison: CV {_fmt(cv_mean)} +/- {_fmt(cv_std)} -> "
                    f"Holdout {_fmt(holdout_score)} (directional shift {_fmt_signed(diff_in_good_dir)}; {alignment})."
                )
            else:
                if diff_in_good_dir < -1e-8:
                    severity = "warning"
                    alignment = "worse than CV"
                elif diff_in_good_dir > 1e-8:
                    severity = "positive"
                    alignment = "better than CV"
                else:
                    severity = "info"
                    alignment = "matching CV"
                details_list.append(
                    f"CV vs. Holdout comparison: CV {_fmt(cv_mean)} -> Holdout {_fmt(holdout_score)} "
                    f"(directional shift {_fmt_signed(diff_in_good_dir)}; {alignment})."
                )
        summary = (
            f"One-time holdout evaluation completed for {label}: {evaluated_metric} = {_fmt(holdout_score)}."
        )

    metrics_bundle = final_result.get("metrics")
    if isinstance(metrics_bundle, Mapping):
        sample_count = metrics_bundle.get("sample_count")
        if isinstance(sample_count, int) and sample_count > 0:
            details_list.append(f"Evaluated once on {sample_count} locked holdout row(s).")
        secondary_parts: list[str] = []
        for item in metrics_bundle.get("metrics") or ():
            if not isinstance(item, Mapping):
                continue
            name = str(item.get("name") or "")
            if not name or name == evaluated_metric:
                continue
            val = _finite_float(item.get("value"))
            reason = item.get("reason")
            if val is not None:
                secondary_parts.append(f"{name}={_fmt(val)}")
            elif isinstance(reason, str) and reason:
                secondary_parts.append(f"{name}=null ({reason})")
        if secondary_parts:
            details_list.append(f"Secondary holdout metrics: {', '.join(secondary_parts)}.")

    epoch_budget = final_result.get("epoch_budget")
    if isinstance(epoch_budget, int) and epoch_budget > 0:
        details_list.append(f"Final MLP refit used frozen median CV epoch budget ({epoch_budget} epochs).")

    details_list.append(
        "This holdout evaluation scope is now permanently consumed (one-time test); do not tune or "
        "re-select models using holdout outcomes."
    )

    return (
        ExplanationSection(
            key="holdout",
            title="Holdout Evaluation Status",
            severity=severity,
            summary=summary,
            details=tuple(details_list),
        ),
        True,
    )


def _build_headline(
    ranked: list[_RankedRow],
    primary_metric: str,
    holdout_disclosed: bool,
    final_result: Mapping[str, Any] | None,
) -> str:
    if not ranked:
        return f"Awaiting completed cross-validation results on {primary_metric}."
    leader = ranked[0]
    base = (
        f"CV leader: {leader.family} ({primary_metric} {_fmt(leader.mean)} +/- {_fmt(leader.std)})"
    )
    if holdout_disclosed and isinstance(final_result, Mapping):
        evaluated_metric = str(final_result.get("primary_metric") or primary_metric)
        score, _ = _extract_holdout_primary_metric(final_result, evaluated_metric)
        score_text = _fmt(score) if score is not None else "null"
        return f"{base}; one-time holdout evaluated at {score_text}."
    return f"{base}; holdout remains locked."


def _build_local_llm_prompt(
    *,
    task: str,
    primary_metric: str,
    direction: str,
    headline: str,
    sections: tuple[ExplanationSection, ...],
) -> str:
    """Build a strictly aggregate prompt from deterministic sections (never raw rows)."""
    lines = [
        "You are a concise educational ML assistant inside ModelArena.",
        "Summarize the verified observed metrics below in 2-4 plain-language sentences.",
        "Rules: use ONLY the numbers provided below; do not invent metrics, features, or holdout scores.",
        f"Task: {task} | Primary metric: {primary_metric} ({direction})",
        f"Headline: {headline}",
    ]
    for sec in sections:
        lines.append(f"- {sec.title} [{sec.severity}]: {sec.summary}")
        for detail in sec.details:
            lines.append(f"  * {detail}")
    return "\n".join(lines)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.URLError("Redirects are disabled for local LLM requests")


def _open_loopback(request: urllib.request.Request, timeout: float):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
    return opener.open(request, timeout=timeout)


class _CloudNotDisabledError(Exception):
    """Raised when the loopback Ollama daemon has not confirmed cloud.disabled === true."""


def _ollama_status_endpoint(endpoint: str) -> str:
    parsed = urlsplit(validate_loopback_llm_endpoint(endpoint))
    return f"{parsed.scheme}://{parsed.netloc}/api/status"


def _verify_ollama_cloud_disabled(config: LocalLlmConfig) -> None:
    """Verify the loopback Ollama daemon reports cloud.disabled === true before any POST."""
    status_url = _ollama_status_endpoint(config.endpoint)
    status_req = urllib.request.Request(status_url, method="GET")
    with _open_loopback(status_req, timeout=config.timeout_seconds) as response:
        if hasattr(response, "geturl"):
            actual_url = response.geturl()
            if isinstance(actual_url, str) and actual_url:
                validate_loopback_llm_endpoint(actual_url)
        raw = response.read(config.max_response_bytes + 1)
    if len(raw) > config.max_response_bytes:
        raise ValueError("Local LLM status response exceeded byte limit")
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Local LLM status response must be a JSON object")
    cloud = data.get("cloud")
    if not isinstance(cloud, dict) or cloud.get("disabled") is not True:
        raise _CloudNotDisabledError("Loopback Ollama daemon does not report cloud.disabled=true")


def _call_local_ollama(config: LocalLlmConfig, prompt: str) -> str:
    validate_loopback_llm_endpoint(config.endpoint)
    validate_local_llm_model(config.model)
    _verify_ollama_cloud_disabled(config)
    payload = json.dumps({
        "model": config.model,
        "prompt": prompt,
        "stream": False,
    }).encode("utf-8")
    request = urllib.request.Request(
        config.endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _open_loopback(request, timeout=config.timeout_seconds) as response:
        if hasattr(response, "geturl"):
            actual_url = response.geturl()
            if isinstance(actual_url, str) and actual_url:
                validate_loopback_llm_endpoint(actual_url)
        raw = response.read(config.max_response_bytes + 1)
    if len(raw) > config.max_response_bytes:
        raise ValueError("Local LLM response exceeded byte limit")
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Local LLM response must be a JSON object")
    if data.get("remote_host") or data.get("remote_model"):
        raise ValueError("Remote-proxied Ollama response rejected in local-only mode")
    text = data.get("response")
    if not isinstance(text, str):
        raise ValueError("Local LLM response missing text field")
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        raise ValueError("Local LLM returned empty text")
    return cleaned[:MAX_NARRATIVE_CHARS]


def explain_experiment(
    *,
    task: str,
    primary_metric: str,
    direction: str,
    cv_comparison: Mapping[str, Any] | None,
    candidates: Sequence[Mapping[str, Any]] = (),
    profile: Mapping[str, Any] | None = None,
    split_metadata: Mapping[str, Any] | None = None,
    finalization_state: str = "unselected",
    final_result: Mapping[str, Any] | None = None,
    llm_config: LocalLlmConfig | None = None,
    llm_transport: Callable[[LocalLlmConfig, str], str] | None = None,
) -> ExperimentExplanation:
    """Produce deterministic rule-based commentary with optional loopback-only local LLM."""
    if task not in ("binary_classification", "multiclass", "regression"):
        raise ValueError("unsupported task")
    if direction not in ("maximize", "minimize"):
        raise ValueError("direction must be 'maximize' or 'minimize'")
    if not isinstance(primary_metric, str) or not primary_metric.strip():
        raise ValueError("primary_metric must be a nonempty string")

    ranked, unranked = _parse_ranked(cv_comparison)
    ranking_section = _build_ranking_section(ranked, unranked, primary_metric, direction)
    baseline_section = _build_baseline_section(ranked, primary_metric)
    variance_section = _build_variance_section(ranked, primary_metric, split_metadata)
    leakage_section = _build_leakage_and_imbalance_section(task, primary_metric, profile, split_metadata)
    holdout_section, holdout_disclosed = _build_holdout_section(
        primary_metric=primary_metric,
        direction=direction,
        ranked=ranked,
        candidates=candidates,
        finalization_state=finalization_state,
        final_result=final_result,
    )

    sections = (
        ranking_section,
        baseline_section,
        variance_section,
        leakage_section,
        holdout_section,
    )
    partition_scope: Literal["cross_validation_training", "cross_validation_and_holdout"] = (
        "cross_validation_and_holdout" if holdout_disclosed else "cross_validation_training"
    )
    headline = _build_headline(
        ranked,
        primary_metric,
        holdout_disclosed,
        final_result if holdout_disclosed else None,
    )

    if llm_config is None or not llm_config.enabled:
        return ExperimentExplanation(
            schema_version=1,
            engine="rule_based",
            fallback_used=False,
            fallback_reason=None,
            partition_scope=partition_scope,
            holdout_disclosed=holdout_disclosed,
            headline=headline,
            sections=sections,
            llm_narrative=None,
        )

    prompt = _build_local_llm_prompt(
        task=task,
        primary_metric=primary_metric,
        direction=direction,
        headline=headline,
        sections=sections,
    )
    caller = llm_transport or _call_local_ollama
    try:
        narrative = caller(llm_config, prompt)
        if not isinstance(narrative, str) or not narrative.strip():
            raise ValueError("Empty local LLM narrative")
        cleaned = " ".join(narrative.split()).strip()[:MAX_NARRATIVE_CHARS]
    except _CloudNotDisabledError:
        return ExperimentExplanation(
            schema_version=1,
            engine="rule_based",
            fallback_used=True,
            fallback_reason="local_llm_cloud_not_disabled",
            partition_scope=partition_scope,
            holdout_disclosed=holdout_disclosed,
            headline=headline,
            sections=sections,
            llm_narrative=None,
        )
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError):
        return ExperimentExplanation(
            schema_version=1,
            engine="rule_based",
            fallback_used=True,
            fallback_reason="local_llm_unavailable",
            partition_scope=partition_scope,
            holdout_disclosed=holdout_disclosed,
            headline=headline,
            sections=sections,
            llm_narrative=None,
        )
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return ExperimentExplanation(
            schema_version=1,
            engine="rule_based",
            fallback_used=True,
            fallback_reason="local_llm_invalid_response",
            partition_scope=partition_scope,
            holdout_disclosed=holdout_disclosed,
            headline=headline,
            sections=sections,
            llm_narrative=None,
        )

    return ExperimentExplanation(
        schema_version=1,
        engine="local_llm",
        fallback_used=False,
        fallback_reason=None,
        partition_scope=partition_scope,
        holdout_disclosed=holdout_disclosed,
        headline=headline,
        sections=sections,
        llm_narrative=cleaned,
    )
