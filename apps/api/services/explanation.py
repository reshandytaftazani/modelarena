"""Read-only service for observed-metric experiment commentary.

Reads ONLY minimal aggregate SQLite metadata, the verified CV leaderboard, and
(strictly when evaluated) aggregate finalization metrics. Never loads raw CSVs,
split row IDs, regression residuals, or holdout data prior to finalization.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from typing import Any

from apps.api.database.repository import JobRepository, NotFoundError
from apps.api.services.leaderboard import _ensure_available, get_leaderboard
from apps.api.services.retention import find_tombstone
from ml.evaluation.explainer import (
    DEFAULT_LOCAL_LLM_ENDPOINT,
    DEFAULT_LOCAL_LLM_MODEL,
    LocalLlmConfig,
    explain_experiment,
)


def _resolve_local_llm_config(use_local_llm: bool) -> tuple[LocalLlmConfig | None, str | None]:
    if not use_local_llm:
        return None, None
    endpoint = os.environ.get("MODELARENA_LOCAL_LLM_URL", DEFAULT_LOCAL_LLM_ENDPOINT).strip()
    model = os.environ.get("MODELARENA_LOCAL_LLM_MODEL", DEFAULT_LOCAL_LLM_MODEL).strip()
    try:
        return LocalLlmConfig(enabled=True, endpoint=endpoint, model=model), None
    except ValueError:
        return None, "invalid_local_llm_config"


def _project_final_metrics(raw_final: dict[str, Any]) -> dict[str, Any]:
    """Project only aggregate finalization metrics; drop residuals and frozen CV primary_score."""
    raw_metrics = raw_final.get("metrics")
    projected_items: list[dict[str, Any]] = []
    sample_count: int | None = None
    if isinstance(raw_metrics, dict):
        if isinstance(raw_metrics.get("sample_count"), int):
            sample_count = raw_metrics["sample_count"]
        for item in raw_metrics.get("metrics") or ():
            if isinstance(item, dict):
                projected_items.append({
                    "name": item.get("name"),
                    "value": item.get("value"),
                    "reason": item.get("reason"),
                })
    return {
        "candidate_id": raw_final.get("candidate_id"),
        "primary_metric": raw_final.get("primary_metric"),
        "epoch_budget": raw_final.get("epoch_budget"),
        "metrics": {
            "sample_count": sample_count,
            "metrics": projected_items,
        },
    }


def get_experiment_explanation(
    repository: JobRepository,
    experiment_id: str,
    *,
    use_local_llm: bool = False,
) -> dict[str, Any]:
    """Generate deterministic (or opt-in local-only LLM) commentary from persisted summaries."""
    leaderboard = get_leaderboard(repository, experiment_id)

    with repository._connection() as db:
        row = db.execute(
            "SELECT c.profile_json, c.scope_id, s.split_protocol, "
            "json_extract(s.manifest_json, '$.fold_count') AS fold_count, "
            "json_extract(s.manifest_json, '$.fold_warning') AS fold_warning, "
            "sc.canonical_sha256, sc.target, sc.task, "
            "(SELECT state FROM scope_lock_markers WHERE scope_id=c.scope_id) AS marker_state "
            "FROM experiments e "
            "JOIN configurations c ON c.configuration_id=e.configuration_id "
            "JOIN splits s ON s.split_id=c.split_id "
            "JOIN evaluation_scopes sc ON sc.scope_id=c.scope_id "
            "WHERE e.experiment_id=?",
            (experiment_id,),
        ).fetchone()
    if row is None:
        raise NotFoundError("Experiment not found")

    profile = json.loads(row["profile_json"]) if row["profile_json"] else None
    split_metadata = {
        "algorithm": row["split_protocol"],
        "fold_count": row["fold_count"],
        "fold_warning": row["fold_warning"],
    }

    cv_comparison: dict[str, Any] | None = None
    candidates: list[dict[str, str]] = []
    if leaderboard.job_id is not None:
        cv_comparison = {
            "ranked": [asdict(entry) for entry in leaderboard.ranked],
            "unranked": [entry.family for entry in leaderboard.unranked],
        }
        candidates = [
            {"candidate_id": entry.candidate_id, "family": entry.family}
            for entry in (*leaderboard.ranked, *leaderboard.unranked)
        ]

    scope_id = str(row["scope_id"])
    tombstone = find_tombstone(repository, row["canonical_sha256"], row["target"], row["task"])
    fin = repository.get_finalization(scope_id)
    final_result: dict[str, Any] | None = None
    if fin is None:
        states = {tombstone, row["marker_state"]}
        finalization_state = "consumed" if "consumed" in states else "reserved" if "reserved" in states else "unselected"
    elif fin["experiment_id"] != experiment_id:
        finalization_state = "consumed" if fin["state"] in ("evaluated", "locked_failed") else "reserved"
    else:
        finalization_state = str(fin["state"])
        # Strict gate: read final result ONLY when evaluated for this experiment.
        if finalization_state == "evaluated":
            try:
                raw_final = repository.read_published_final_result(scope_id)
                if isinstance(raw_final, dict):
                    final_result = _project_final_metrics(raw_final)
            except (OSError, NotFoundError, ValueError):
                final_result = None

    llm_config, config_error = _resolve_local_llm_config(use_local_llm)
    explanation = explain_experiment(
        task=str(row["task"]),
        primary_metric=leaderboard.primary_metric,
        direction=leaderboard.direction,
        cv_comparison=cv_comparison,
        candidates=candidates,
        profile=profile,
        split_metadata=split_metadata,
        finalization_state=finalization_state,
        final_result=final_result,
        llm_config=llm_config,
    )

    _ensure_available(repository, experiment_id)
    body = asdict(explanation)
    if config_error is not None:
        body["fallback_used"] = True
        body["fallback_reason"] = config_error
    return {
        "schema_version": body["schema_version"],
        "experiment_id": experiment_id,
        "job_id": leaderboard.job_id,
        "task": row["task"],
        "primary_metric": leaderboard.primary_metric,
        "direction": leaderboard.direction,
        "engine": body["engine"],
        "fallback_used": body["fallback_used"],
        "fallback_reason": body["fallback_reason"],
        "partition_scope": body["partition_scope"],
        "holdout_disclosed": body["holdout_disclosed"],
        "headline": body["headline"],
        "sections": [
            {
                "key": sec["key"],
                "title": sec["title"],
                "severity": sec["severity"],
                "summary": sec["summary"],
                "details": list(sec["details"]),
            }
            for sec in body["sections"]
        ],
        "llm_narrative": body["llm_narrative"],
    }
