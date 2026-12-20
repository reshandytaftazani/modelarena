"""Serial classical CV on persisted identities; never imports a holdout reader.

This is an ordinary ML function for the execution child, not an API request
handler. The supervisor handles native-fit cancellation and the job deadline;
durable candidate publication remains a later milestone. Resource guards apply
in every fold.
"""

from dataclasses import dataclass, replace
import hashlib
import math
import os
from time import perf_counter
from typing import Callable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from ml.contracts import (
    TUNABLE_CLASSICAL_FAMILIES, CandidateResult, DiagnosticPoint, FoldResult,
    FoldTuningResult, HyperparamValue, MetricSummary, ResourceLimits, RunConfig,
    TaskType, TrainingContext, TrainingView, TuningConfig, TuningTrial,
)
from ml.data.splits import _config_digest, protocol_search_pairs, verify_manifest
from ml.evaluation.importance import (
    DEFAULT_IMPORTANCE_REPEATS,
    MAX_IMPORTANCE_REPEATS,
    aggregate_permutation_importance,
    compute_fold_permutation_importance,
)
from ml.evaluation.metrics import METRICS, metric_direction, oof_diagnostics, score_predictions
from ml.models.classical import (
    classical_param_space, make_classical, model_families, model_thread_limits, ordered_scoring,
    validate_classical_params,
)
from ml.preprocessing.factory import FoldPreprocessor


class _TuningCancelled(BaseException):
    """Escape sklearn's Exception-catching _fit_and_score immediately on cancel."""


class _TuningTimeout(BaseException):
    """Escape sklearn's Exception-catching _fit_and_score immediately on fold timeout."""


class _TuningPreprocessError(BaseException):
    """Fail fast when fold-local preprocessing rejects an inner fold."""

    def __init__(self, cause: ValueError) -> None:
        super().__init__(str(cause))
        self.cause = cause


def _derive_tuning_seed(model_seed: int, family: str, scope_label: str) -> int:
    digest = hashlib.sha256(
        f"modelarena-nested-tuning-v1:{model_seed}:{family}:{scope_label}".encode("ascii")
    ).digest()
    return int.from_bytes(digest[:4], "big")


def _normalize_hyperparam_value(value: object) -> HyperparamValue:
    if value is None:
        return None
    if type(value) is bool or isinstance(value, np.bool_):
        raise ValueError("Boolean is not a valid hyperparameter value")
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        val = float(value)
        if not math.isfinite(val):
            raise ValueError("Hyperparameter float must be finite")
        return val
    if isinstance(value, np.str_):
        return str(value)
    if type(value) in (int, float, str):
        if type(value) is float and not math.isfinite(value):
            raise ValueError("Hyperparameter float must be finite")
        return value
    raise ValueError("Unsupported hyperparameter value type")


def _subset_positions(view: TrainingView, indices: np.ndarray) -> TrainingView:
    pos = [int(i) for i in indices]
    return TrainingView(
        view.config,
        tuple(view.row_ids[i] for i in pos),
        tuple(view.rows[i] for i in pos),
        tuple(view.targets[i] for i in pos),
        view.label_mapping, tuple(view.groups[i] for i in pos) if view.groups else (),
    )


class _TrainingViewPreprocessor(BaseEstimator, TransformerMixin):
    """Sklearn transformer adapter fitting a fresh FoldPreprocessor per inner fold."""

    def __init__(
        self,
        training_view: TrainingView,
        limits: ResourceLimits,
        cancelled: Callable[[], bool] | None = None,
        deadline: float | None = None,
    ) -> None:
        self.training_view = training_view
        self.limits = limits
        self.cancelled = cancelled
        self.deadline = deadline

    def __sklearn_clone__(self) -> "_TrainingViewPreprocessor":
        # Avoid deep-copying immutable TrainingView rows or multiprocessing.Event methods.
        return _TrainingViewPreprocessor(
            self.training_view, self.limits, self.cancelled, self.deadline
        )

    def _check_control(self) -> None:
        if self.cancelled is not None and self.cancelled():
            raise _TuningCancelled()
        if self.deadline is not None and perf_counter() >= self.deadline:
            raise _TuningTimeout()

    def _fit_preprocessor(self, X: np.ndarray, *, transform: bool) -> np.ndarray | None:
        self._check_control()
        subset = _subset_positions(self.training_view, X[:, 0])
        preprocessor = FoldPreprocessor(self.limits)
        try:
            encoded = preprocessor.fit_transform(subset) if transform else None
            if not transform:
                preprocessor.fit(subset)
        except ValueError as exc:
            raise _TuningPreprocessError(exc) from None
        self.preprocessor_ = preprocessor
        return encoded

    def fit(self, X: np.ndarray, y: object = None) -> "_TrainingViewPreprocessor":
        del y
        self._fit_preprocessor(X, transform=False)
        return self

    def fit_transform(self, X: np.ndarray, y: object = None, **fit_params: object) -> np.ndarray:
        del y, fit_params
        encoded = self._fit_preprocessor(X, transform=True)
        if encoded is None:
            raise RuntimeError("Expected encoded matrix from fit_transform")
        return encoded

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_control()
        subset = _subset_positions(self.training_view, X[:, 0])
        try:
            return self.preprocessor_.transform(subset)
        except ValueError as exc:
            raise _TuningPreprocessError(exc) from None


def _inner_cv_splits(
    fit: TrainingView, requested_folds: int, seed: int
) -> tuple[int, list[tuple[np.ndarray, np.ndarray]]]:
    """Select the largest feasible inner fold count <= requested_folds on fit rows only."""
    task = fit.config.task
    if fit.config.split_protocol:
        pairs = protocol_search_pairs(fit.config, fit.groups, fit.targets, requested_folds)
        return len(pairs), pairs
    y = np.asarray(fit.targets)
    n_rows = len(y)
    dummy_x = np.zeros((n_rows, 1), dtype=np.int8)
    for count in range(requested_folds, 1, -1):
        if task != TaskType.REGRESSION:
            minority = int(np.unique(y, return_counts=True)[1].min())
            if minority < count:
                continue
            splitter = StratifiedKFold(n_splits=count, shuffle=True, random_state=seed)
        else:
            if n_rows < count * 2:
                continue
            splitter = KFold(n_splits=count, shuffle=True, random_state=seed)
        try:
            pairs = list(splitter.split(dummy_x, y))
        except ValueError:
            continue
        valid = True
        for tr, va in pairs:
            if len(tr) < 2 or len(va) < 2:
                valid = False
                break
            if task != TaskType.REGRESSION:
                if set(y[tr]) != set(y) or set(y[va]) != set(y):
                    valid = False
                    break
        if valid:
            return count, pairs
    raise ValueError("Inner tuning split is infeasible for this outer training fold")


def _make_tuning_scorer(
    task: TaskType,
    primary_metric: str,
    direction: str,
    cancelled: Callable[[], bool],
    deadline: float | None,
) -> Callable[[Pipeline, np.ndarray, np.ndarray], float]:
    def _score(estimator: Pipeline, X: np.ndarray, y_true: np.ndarray) -> float:
        if cancelled():
            raise _TuningCancelled()
        if deadline is not None and perf_counter() >= deadline:
            raise _TuningTimeout()
        if task == TaskType.MULTICLASS:
            probs = estimator.predict_proba(X)
            val = score_predictions(task, y_true, probs.argmax(axis=1), probs).get(primary_metric).value
        elif task == TaskType.BINARY_CLASSIFICATION:
            model = estimator.named_steps["model"]
            positive_column = np.flatnonzero(model.classes_ == 1)
            if len(positive_column) != 1 or set(model.classes_) != {0, 1}:
                return float("nan")
            probs = estimator.predict_proba(X)[:, int(positive_column[0])]
            preds = (probs >= 0.5).astype(int)
            val = score_predictions(task, y_true, preds, probs).get(primary_metric).value
        else:
            preds = estimator.predict(X)
            val = score_predictions(task, y_true, preds, None).get(primary_metric).value
        if val is None or not math.isfinite(val):
            return float("nan")
        signed = -float(val) if direction == "minimize" else float(val)
        return 0.0 if signed == 0.0 else signed

    return _score


def _build_fold_tuning_result(
    cv_results: dict,
    *,
    task: TaskType,
    family: str,
    primary_metric: str,
    direction: str,
    inner_folds: int,
    search_seed: int,
    inner_split_seed: int,
) -> tuple[dict[str, HyperparamValue], FoldTuningResult]:
    raw_params_list = cv_results["params"]
    raw_means = cv_results["mean_test_score"]
    raw_stds = cv_results["std_test_score"]

    evaluated: list[tuple[bool, float, int, tuple[tuple[str, HyperparamValue], ...], float | None, float | None]] = []
    for idx, (raw_p, raw_mean, raw_std) in enumerate(zip(raw_params_list, raw_means, raw_stds, strict=True)):
        cleaned = {
            key.removeprefix("model__"): _normalize_hyperparam_value(val)
            for key, val in raw_p.items()
        }
        validated = validate_classical_params(task, family, cleaned)
        pairs = tuple(sorted(validated.items()))
        mean_f = float(raw_mean)
        std_f = float(raw_std)
        if math.isfinite(mean_f) and math.isfinite(std_f) and std_f >= 0.0:
            natural_mean = -mean_f if direction == "minimize" else mean_f
            natural_mean = 0.0 if natural_mean == 0.0 else natural_mean
            natural_std = 0.0 if std_f == 0.0 else std_f
            evaluated.append((False, -mean_f, idx, pairs, natural_mean, natural_std))
        else:
            evaluated.append((True, float("inf"), idx, pairs, None, None))

    evaluated.sort(key=lambda item: (item[0], item[1], item[2]))
    if not evaluated or evaluated[0][0] or evaluated[0][4] is None or evaluated[0][5] is None:
        raise ValueError("No hyperparameter configuration achieved a finite inner CV score")

    trials = tuple(
        TuningTrial(rank=rank, params=item[3], mean_inner_score=item[4], std_inner_score=item[5])
        for rank, item in enumerate(evaluated, start=1)
    )
    best_pairs = evaluated[0][3]
    fold_tuning = FoldTuningResult(
        strategy="nested_randomized_search_cv",
        metric=primary_metric,
        direction=direction,
        inner_folds=inner_folds,
        configs_evaluated=len(trials),
        search_seed=search_seed,
        inner_split_seed=inner_split_seed,
        best_params=best_pairs,
        best_inner_score=evaluated[0][4],
        best_inner_std=evaluated[0][5],
        trials=trials,
    )
    return dict(best_pairs), fold_tuning


def tune_classical_fold(
    fit: TrainingView,
    *,
    family: str,
    model_seed: int,
    primary_metric: str,
    tuning: TuningConfig,
    limits: ResourceLimits,
    scope_label: str,
    cancelled: Callable[[], bool] = lambda: False,
    deadline: float | None = None,
) -> tuple[dict[str, HyperparamValue], FoldTuningResult]:
    """Run strictly inner-fold RandomizedSearchCV on one isolated outer training view."""
    from ml.training.classical_suite import SuiteCancelled

    if not isinstance(fit, TrainingView) or not isinstance(tuning, TuningConfig):
        raise TypeError("TrainingView and TuningConfig required")
    task = fit.config.task
    direction = metric_direction(task, primary_metric)
    space = classical_param_space(task, family)
    if not space:
        raise ValueError(f"Family {family!r} has no tunable parameter space")

    total_combos = math.prod(len(values) for values in space.values())
    n_iter = min(tuning.max_configs, total_combos)
    split_seed = _derive_tuning_seed(model_seed, family, f"{scope_label}:split")
    # Reuse the family's sampled configurations across outer folds and final refit.
    search_seed = _derive_tuning_seed(model_seed, family, "search")
    inner_folds, inner_splits = _inner_cv_splits(fit, tuning.inner_folds, split_seed)

    pipeline = Pipeline([
        ("preprocess", _TrainingViewPreprocessor(fit, limits, cancelled=cancelled, deadline=deadline)),
        ("model", make_classical(task, family, model_seed, compute_threads=limits.compute_threads)),
    ])
    prefixed_space = {f"model__{name}": list(values) for name, values in space.items()}
    scorer = _make_tuning_scorer(task, primary_metric, direction, cancelled, deadline)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=prefixed_space,
        n_iter=n_iter,
        scoring=ordered_scoring(family)(scorer),
        n_jobs=1,
        refit=False,
        cv=inner_splits,
        random_state=search_seed,
        error_score=np.nan,
    )
    x_indices = np.arange(len(fit.row_ids), dtype=np.int64).reshape(-1, 1)
    y_fit = np.asarray(fit.targets)

    try:
        with model_thread_limits(family, limits.compute_threads):
            search.fit(x_indices, y_fit)
    except _TuningCancelled:
        raise SuiteCancelled() from None
    except _TuningTimeout:
        raise TimeoutError("Classical fold deadline exceeded") from None
    except _TuningPreprocessError as exc:
        raise exc.cause from None

    return _build_fold_tuning_result(
        search.cv_results_,
        task=task,
        family=family,
        primary_metric=primary_metric,
        direction=direction,
        inner_folds=inner_folds,
        search_seed=search_seed,
        inner_split_seed=split_seed,
    )


def train_mlp_fold(*args, **kwargs):
    """Lazy wrapper keeping PyTorch unimported for classical-only paths."""
    from ml.training.mlp_loop import train_mlp_fold as _train_mlp_fold
    return _train_mlp_fold(*args, **kwargs)


def _subset(view: TrainingView, ids: tuple[int, ...], positions: dict[int, int]) -> TrainingView:
    return _subset_positions(view, np.asarray([positions[i] for i in ids]))


def summarize_candidate(result: CandidateResult) -> tuple[MetricSummary, ...]:
    """Never average just the surviving folds. Undefined secondary stays null."""
    names = METRICS[result.task]
    summary = []
    for name in names:
        values = []
        for fold in result.folds:
            if fold.status == "completed" and fold.metrics is not None:
                try:
                    value = fold.metrics.get(name).value
                except KeyError:
                    continue
                if value is not None and np.isfinite(value):
                    values.append(value)
        reason = ("incomplete_folds" if not result.complete else
                  "undefined_in_one_or_more_folds" if len(values) != len(result.expected_fold_indices) else None)
        summary.append(MetricSummary(name, None, None, len(values), reason) if reason else
                       MetricSummary(name, float(np.mean(values)), float(np.std(values, ddof=0)), len(values)))
    return tuple(summary)


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    candidate: CandidateResult
    mean: float
    std: float
    mean_fit_seconds: float
    baseline_delta: float | None
    tied: bool


@dataclass(frozen=True, slots=True)
class CandidateComparison:
    ranked: tuple[RankedCandidate, ...]
    unranked: tuple[CandidateResult, ...]


def compare_candidates(context: TrainingContext, candidates: tuple[CandidateResult, ...]) -> CandidateComparison:
    """Rank comparable complete candidates by fold mean, never by pooled OOF scores.

    Delta is positive for improvement. Near ties (within 1e-8 of the group's
    best mean) use mean fit time, then the unique family identifier.
    """
    if not candidates:
        raise ValueError("At least one candidate is required")
    split = context.split
    if (not verify_manifest(split) or context.training.row_ids != split.train_row_ids
            or _config_digest(context.training.config) != split.config_sha256):
        raise ValueError("Invalid frozen training context")
    first = candidates[0]
    if first.run_config is None:
        raise ValueError("Candidate run configuration is required")
    common_config = replace(first.run_config, family="dummy")
    expected = tuple(f.fold_index for f in split.folds)
    frozen = {f.fold_index: f.validation_row_ids for f in split.folds}
    seen = set()
    ranked = []
    unranked = []
    for candidate in candidates:
        run = candidate.run_config
        if (run is None or replace(run, family="dummy") != common_config
                or run.family != candidate.family or run.model_seed != candidate.model_seed
                or run.split_seed != split.split_seed
                or candidate.split_sha256 != split.manifest_sha256
                or candidate.task != context.training.config.task
                or candidate.primary_metric != first.primary_metric
                or candidate.primary_metric != (run.primary_metric or
                    candidate.task.default_metric)
                or candidate.direction != metric_direction(candidate.task, candidate.primary_metric)
                or candidate.expected_fold_indices != expected or candidate.family in seen):
            raise ValueError("Incompatible candidate split, configuration or metric")
        seen.add(candidate.family)
        for fold in candidate.folds:
            if fold.fold_index not in frozen or fold.validation_row_ids != frozen[fold.fold_index]:
                raise ValueError("Candidate validation rows do not match frozen folds")
            if fold.metrics is not None and (fold.metrics.task != candidate.task
                    or fold.metrics.sample_count != len(fold.validation_row_ids)):
                raise ValueError("Candidate fold metrics do not match frozen rows")
        if not candidate.eligible:
            unranked.append(candidate)
            continue
        summary = next(item for item in summarize_candidate(candidate) if item.name == candidate.primary_metric)
        if summary.mean is None or summary.std is None:
            unranked.append(candidate)
            continue
        fit_times = [fold.fit_seconds for fold in candidate.folds]
        if any(not np.isfinite(t) or t < 0 for t in fit_times):
            raise ValueError("Invalid fold fit timing")
        ranked.append(RankedCandidate(candidate, summary.mean, summary.std, float(np.mean(fit_times)), None, False))
    baseline = next((entry.mean for entry in ranked if entry.candidate.family == "dummy"), None)
    ranked = [replace(entry, baseline_delta=(None if baseline is None else
              entry.mean - baseline if first.direction == "maximize" else baseline - entry.mean)) for entry in ranked]
    ranked.sort(key=lambda entry: entry.mean, reverse=first.direction == "maximize")
    ordered = []
    while ranked:
        best = ranked[0].mean
        group = []
        while ranked and abs(ranked[0].mean - best) <= 1e-8:
            group.append(ranked.pop(0))
        group.sort(key=lambda entry: (entry.mean_fit_seconds, entry.candidate.family))
        ordered.extend(replace(entry, tied=len(group) > 1) for entry in group)
    return CandidateComparison(tuple(ordered), tuple(unranked))


def evaluate_candidate(context: TrainingContext, config: RunConfig, *,
                       cancelled: Callable[[], bool] = lambda: False,
                       on_fold: Callable[[int, bool], None] = lambda _index, _finished: None,
                       on_prediction_evidence: Callable[[int, tuple[DiagnosticPoint, ...], dict], None] | None = None,
                       importance_repeats: int = DEFAULT_IMPORTANCE_REPEATS) -> CandidateResult:
    """Fit a fresh guarded preprocessor and estimator on each outer-fit set."""
    from ml.training.classical_suite import SuiteCancelled
    started = perf_counter()
    if not isinstance(context, TrainingContext) or not isinstance(config, RunConfig):
        raise TypeError("TrainingContext and RunConfig required")
    if type(importance_repeats) is not int or not 1 <= importance_repeats <= MAX_IMPORTANCE_REPEATS:
        raise ValueError(f"Permutation repeats must be an integer between 1 and {MAX_IMPORTANCE_REPEATS}")
    view, split = context.training, context.split
    if (not verify_manifest(split) or view.row_ids != split.train_row_ids
            or _config_digest(view.config) != split.config_sha256 or config.split_seed != split.split_seed):
        raise ValueError("Training context does not match the frozen split/configuration")
    task = view.config.task
    primary = config.primary_metric or task.default_metric
    direction = metric_direction(task, primary)
    # Validate family/task/seed before beginning any fold work.
    if config.family not in model_families(task):
        raise ValueError(f"Unsupported task or model family: {config.family}")
    if type(config.model_seed) is not int or not 0 <= config.model_seed < 2**32:
        raise ValueError("Model seed must be an unsigned 32-bit integer")
    if config.family != "mlp":
        make_classical(task, config.family, config.model_seed)
    positions = {row_id: index for index, row_id in enumerate(view.row_ids)}
    folds = []
    oof_points = []
    multiclass_scores = {} if task == TaskType.MULTICLASS else None
    fold_importances: list[dict[str, tuple[float, ...]] | None] = []
    is_mlp = config.family == "mlp"
    if is_mlp:
        import torch
        from ml.training.mlp_loop import TrainingCancelled
    else:
        torch = None
        TrainingCancelled = SuiteCancelled

    def _check_cancel() -> None:
        if cancelled():
            raise SuiteCancelled()

    with model_thread_limits(config.family, config.limits.compute_threads):
        for frozen in split.folds:
            if cancelled():
                # Never translate cancellation into a failed fold or publish a partial candidate.
                raise SuiteCancelled()
            on_fold(frozen.fold_index, False)
            fit_seconds = score_seconds = 0.0
            stage_started = perf_counter()
            scoring = False
            mlp_fold_res = None
            fold_tuning = None
            try:
                if is_mlp:
                    test_block = os.environ.get("_MODELARENA_TEST_MLP_BLOCK_SECONDS")
                    if test_block:
                        import time
                        time.sleep(float(test_block))
                    mlp_fold_res = train_mlp_fold(
                        view,
                        frozen,
                        config,
                        run_control=cancelled,
                        holdout_row_ids=split.holdout_row_ids,
                    )
                    fit_seconds = mlp_fold_res.fit_seconds
                    if fit_seconds >= config.limits.mlp_fold_seconds:
                        raise TimeoutError("MLP fold deadline exceeded")
                    scoring = True
                    stage_started = perf_counter()
                    validation = _subset(view, frozen.validation_row_ids, positions)
                    active_preprocessor = mlp_fold_res.preprocessor
                    encoded_validation = active_preprocessor.transform(validation, dtype=np.float32)
                    mlp_fold_res.model.eval()

                    def _predict_fold(x_encoded):
                        with torch.inference_mode():
                            raw_preds = mlp_fold_res.model(torch.from_numpy(x_encoded)).squeeze(-1).numpy()
                        if raw_preds.ndim == 0:
                            raw_preds = np.expand_dims(raw_preds, 0)
                        if not np.isfinite(raw_preds).all():
                            raise ValueError("Model predictions must be finite")
                        if task == TaskType.BINARY_CLASSIFICATION:
                            probs = torch.sigmoid(torch.from_numpy(raw_preds)).numpy().astype(np.float64)
                            return (probs >= .5).astype(int), probs
                        if task == TaskType.MULTICLASS:
                            probs = torch.softmax(torch.from_numpy(raw_preds), dim=1).numpy()
                            return probs.argmax(axis=1), probs
                        return raw_preds.astype(np.float64), None

                    prediction, score = _predict_fold(encoded_validation)
                else:
                    fit = _subset(view, frozen.fit_row_ids, positions)
                    validation = _subset(view, frozen.validation_row_ids, positions)
                    tuned_params: dict[str, HyperparamValue] | None = None
                    fold_deadline = (
                        stage_started + config.limits.classical_fold_seconds
                        if config.tuning is not None
                        else None
                    )
                    if config.tuning is not None and config.family in TUNABLE_CLASSICAL_FAMILIES:
                        tuned_params, fold_tuning = tune_classical_fold(
                            fit,
                            family=config.family,
                            model_seed=config.model_seed,
                            primary_metric=primary,
                            tuning=config.tuning,
                            limits=config.limits,
                            scope_label=f"outer_fold:{frozen.fold_index}",
                            cancelled=cancelled,
                            deadline=fold_deadline,
                        )
                        _check_cancel()
                        if fold_deadline is not None and perf_counter() >= fold_deadline:
                            raise TimeoutError("Classical fold deadline exceeded")
                    preprocessor = FoldPreprocessor(config.limits)
                    encoded_fit = preprocessor.fit_transform(fit)
                    model = make_classical(task, config.family, config.model_seed, tuned_params,
                                           compute_threads=config.limits.compute_threads)
                    model.fit(encoded_fit, np.asarray(fit.targets))
                    fit_seconds = perf_counter() - stage_started
                    if fold_deadline is not None and fit_seconds >= config.limits.classical_fold_seconds:
                        raise TimeoutError("Classical fold deadline exceeded")
                    scoring = True
                    stage_started = perf_counter()
                    active_preprocessor = preprocessor
                    encoded_validation = active_preprocessor.transform(validation)
                    if task == TaskType.BINARY_CLASSIFICATION:
                        positive_column = np.flatnonzero(model.classes_ == 1)
                        if len(positive_column) != 1 or set(model.classes_) != {0, 1}:
                            raise ValueError("Fitting fold requires encoded labels 0 and 1")
                        pos_idx = int(positive_column[0])

                        def _predict_fold(x_encoded):
                            probs = model.predict_proba(x_encoded)[:, pos_idx]
                            return (probs >= .5).astype(int), probs
                    elif task == TaskType.MULTICLASS:
                        def _predict_fold(x_encoded):
                            probs = model.predict_proba(x_encoded)
                            return probs.argmax(axis=1), probs
                    else:
                        def _predict_fold(x_encoded):
                            return model.predict(x_encoded), None

                    # Validation and every permutation must reduce the same trees in order.
                    _predict_fold = ordered_scoring(config.family)(_predict_fold)
                    prediction, score = _predict_fold(encoded_validation)
                metrics = score_predictions(task, validation.targets, prediction, score)
                if multiclass_scores is not None:
                    multiclass_scores.update(zip(validation.row_ids, score, strict=True))
                fold_points = tuple(DiagnosticPoint(
                    row_id, frozen.fold_index, float(truth), float(predicted),
                    float(score[index]) if task == TaskType.BINARY_CLASSIFICATION and score is not None else None,
                    float(truth - predicted) if score is None else None,
                ) for index, (row_id, truth, predicted) in enumerate(
                    zip(validation.row_ids, validation.targets, prediction, strict=True)))
                if on_prediction_evidence is not None:
                    if config.family == "mlp":
                        raise ValueError("Prediction evidence callback is supported for classical candidates only")
                    on_prediction_evidence(frozen.fold_index, fold_points, model.get_params(deep=True))
                score_seconds = perf_counter() - stage_started
                try:
                    baseline_primary = metrics.get(primary).value
                    fold_imp = compute_fold_permutation_importance(
                        task=task,
                        primary_metric=primary,
                        schema=view.config.features,
                        preprocessor=active_preprocessor,
                        encoded_validation=encoded_validation,
                        validation_targets=validation.targets,
                        groups=validation.groups,
                        temporal=view.config.time_column is not None,
                        predict_fn=_predict_fold,
                        baseline_score=baseline_primary,
                        fold_index=frozen.fold_index,
                        model_seed=config.model_seed,
                        repeats=importance_repeats,
                        on_check_cancel=_check_cancel,
                    )
                except (ValueError, RuntimeError, ArithmeticError):
                    fold_imp = None
                fold_importances.append(fold_imp)
                best_epoch = mlp_fold_res.training_result.best_epoch if mlp_fold_res else None
                epochs_trained = mlp_fold_res.training_result.epochs_trained if mlp_fold_res else None
                stop_reason = mlp_fold_res.training_result.stop_reason if mlp_fold_res else None
                inner_fit_count = len(mlp_fold_res.inner_fit_row_ids) if mlp_fold_res else None
                loss_curve = mlp_fold_res.training_result.history if mlp_fold_res else None
                folds.append(FoldResult(
                    frozen.fold_index, frozen.validation_row_ids, "completed",
                    metrics, fit_seconds, score_seconds,
                    best_epoch=best_epoch,
                    epochs_trained=epochs_trained,
                    stop_reason=stop_reason,
                    inner_fit_row_count=inner_fit_count,
                    loss_curve=loss_curve,
                    tuning=fold_tuning,
                ))
                oof_points.extend(fold_points)
            except (TrainingCancelled, SuiteCancelled):
                raise SuiteCancelled() from None
            except TimeoutError:
                fold_importances.append(None)
                folds.append(FoldResult(frozen.fold_index, frozen.validation_row_ids, "timeout", None,
                                        perf_counter() - stage_started, 0.0, "fold_timeout"))
            except (ValueError, RuntimeError, ArithmeticError):
                fold_importances.append(None)
                elapsed = perf_counter() - stage_started
                if scoring:
                    score_seconds = elapsed
                else:
                    fit_seconds = elapsed
                metadata = {}
                if mlp_fold_res is not None and scoring:
                    training = mlp_fold_res.training_result
                    metadata = {"best_epoch": training.best_epoch, "epochs_trained": training.epochs_trained,
                                "stop_reason": training.stop_reason,
                                "inner_fit_row_count": len(mlp_fold_res.inner_fit_row_ids),
                                "loss_curve": training.history}
                folds.append(FoldResult(frozen.fold_index, frozen.validation_row_ids, "failed", None,
                                        fit_seconds, score_seconds, "fold_execution_failed", **metadata))
            finally:
                # Do not retain previous fold matrices while allocating the next.
                encoded_fit = encoded_validation = model = preprocessor = active_preprocessor = mlp_fold_res = None
            on_fold(frozen.fold_index, True)
    result = CandidateResult(task, config.family, config.model_seed, split.manifest_sha256,
                             primary, direction, tuple(f.fold_index for f in split.folds),
                             tuple(folds), (), perf_counter() - started, config)
    diagnostics = None
    if result.complete:
        try:
            diagnostics = oof_diagnostics(task, tuple(oof_points), config.limits.max_diagnostic_points, multiclass_scores)
        except (ValueError, ArithmeticError):
            # A pooled diagnostic can overflow even when individual folds are
            # valid; never fabricate pooled values or affect fold-based ranking.
            diagnostics = None
        if diagnostics is not None:
            try:
                perm_importance = aggregate_permutation_importance(
                    task=task,
                    primary_metric=primary,
                    schema=view.config.features,
                    fold_importances=fold_importances,
                    repeats=importance_repeats,
                    model_seed=config.model_seed,
                )
            except (ValueError, ArithmeticError):
                perm_importance = None
            if perm_importance is not None:
                diagnostics = replace(diagnostics, permutation_importance=perm_importance)
    return replace(result, summary=summarize_candidate(result), diagnostics=diagnostics)
