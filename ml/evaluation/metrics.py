"""Finite, explicitly nullable task metrics; positive label is always encoded 1."""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import f1_score, log_loss, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from ml.contracts import DiagnosticPoint, MetricBundle, MetricValue, OofDiagnostics, TaskType


METRICS = {
    TaskType.BINARY_CLASSIFICATION: ("f1", "precision", "recall", "roc_auc", "average_precision"),
    TaskType.MULTICLASS: ("macro_f1", "log_loss"),
    TaskType.REGRESSION: ("mae", "rmse", "r2"),
}


def metric_direction(task: TaskType, name: str) -> str:
    if not isinstance(task, TaskType):
        raise ValueError("Explicit task required")
    if name not in METRICS[task]:
        raise ValueError("Metric does not belong to task")
    return "minimize" if name in ("mae", "rmse", "log_loss") else "maximize"


def _vector(values: ArrayLike, name: str) -> NDArray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite numeric vector") from None
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return array


def _ratio(name: str, numerator: int, denominator: int) -> MetricValue:
    if not denominator:
        return MetricValue(name, None, "zero_denominator")
    return MetricValue(name, numerator / denominator)


def score_predictions(task: TaskType, truth: ArrayLike, prediction: ArrayLike,
                      score: ArrayLike | None = None) -> MetricBundle:
    """Binary score is P(encoded label 1), not a logit or a two-column matrix.

    Predictions, when probabilities are supplied, must use score >= 0.5.
    Undefined secondary metrics remain null without poisoning other metrics.
    Invalid/nonfinite inputs or unrepresentable arithmetic fail, not rank.
    """
    if not isinstance(task, TaskType):
        raise ValueError("Explicit task required")
    y = _vector(truth, "Truth")
    predicted = _vector(prediction, "Prediction")
    if y.shape != predicted.shape:
        raise ValueError("Truth and prediction must align")
    if task == TaskType.MULTICLASS:
        for labels in (y, predicted):
            if np.any(labels < 0) or np.any(labels != np.floor(labels)):
                raise ValueError("Expected nonnegative encoded class indices")
        classes = None
        loss = MetricValue("log_loss", None, "probabilities_unavailable")
        if score is not None:
            probs = np.asarray(score, dtype=np.float64)
            if (probs.ndim != 2 or probs.shape[0] != len(y) or probs.shape[1] < 3
                    or not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1))
                    or not np.allclose(probs.sum(axis=1), 1, rtol=0, atol=1e-6)
                    or np.any(y >= probs.shape[1]) or not np.array_equal(predicted, probs.argmax(axis=1))):
                raise ValueError("Expected aligned multiclass probabilities and argmax predictions")
            classes = np.arange(probs.shape[1])
            probs = probs / probs.sum(axis=1, keepdims=True)
            loss = MetricValue("log_loss", float(log_loss(y, probs, labels=classes)))
        macro = (MetricValue("macro_f1", None, "multiple_labels_required")
                 if classes is None and len(np.unique(y)) < 2 else
                 MetricValue("macro_f1", float(f1_score(y, predicted, labels=classes,
                                                       average="macro", zero_division=0))))
        return MetricBundle(task, len(y), (macro, loss))
    if task == TaskType.BINARY_CLASSIFICATION:
        if not np.isin(y, (0, 1)).all() or not np.isin(predicted, (0, 1)).all():
            raise ValueError("Binary labels must be encoded as 0 and 1")
        probabilities = None if score is None else _vector(score, "Probability")
        if probabilities is not None:
            if probabilities.shape != y.shape or np.any((probabilities < 0) | (probabilities > 1)):
                raise ValueError("Probabilities must align and lie in [0, 1]")
            if not np.array_equal(predicted, probabilities >= .5):
                raise ValueError("Predictions must use fixed probability threshold 0.5")
        tp = int(np.sum((y == 1) & (predicted == 1)))
        fp = int(np.sum((y == 0) & (predicted == 1)))
        fn = int(np.sum((y == 1) & (predicted == 0)))
        tn = int(np.sum((y == 0) & (predicted == 0)))
        metrics = [_ratio("f1", 2 * tp, 2 * tp + fp + fn),
                   _ratio("precision", tp, tp + fp), _ratio("recall", tp, tp + fn)]
        reason = ("probabilities_unavailable" if probabilities is None else
                  "both_labels_required" if len(np.unique(y)) != 2 else None)
        for name, function in (("roc_auc", roc_auc_score), ("average_precision", average_precision_score)):
            metrics.append(MetricValue(name, None, reason) if reason else
                           MetricValue(name, float(function(y, probabilities))))
        return MetricBundle(task, len(y), tuple(metrics), ((tn, fp), (fn, tp)))

    if score is not None:
        raise ValueError("Regression does not accept probability scores")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            residual = y - predicted
            mae = float(np.mean(np.abs(residual)))
            rmse = float(np.sqrt(np.mean(residual**2)))
            if len(y) < 2:
                r2 = MetricValue("r2", None, "at_least_two_samples_required")
            elif np.all(y == y[0]):
                r2 = MetricValue("r2", None, "constant_target")
            else:
                r2 = MetricValue("r2", float(1 - np.sum(residual**2) / np.sum((y - np.mean(y))**2)))
    except FloatingPointError:
        raise ValueError("Regression metric arithmetic exceeds finite range") from None
    reg_metrics = (MetricValue("mae", mae), MetricValue("rmse", rmse), r2)
    if any(metric.value is not None and not math.isfinite(metric.value) for metric in reg_metrics):
        raise ValueError("Metric output must be finite")
    return MetricBundle(task, len(y), reg_metrics)


def _sample_indices(length: int, cap: int) -> tuple[int, ...]:
    """Deterministic evenly spaced display sample, including endpoints when possible."""
    if length <= cap:
        return tuple(range(length))
    if cap == 1:
        return (0,)
    return tuple(i * (length - 1) // (cap - 1) for i in range(cap))


def oof_diagnostics(task: TaskType, points: tuple[DiagnosticPoint, ...], cap: int,
                    multiclass_scores: dict[int, NDArray] | None = None) -> OofDiagnostics:
    """Aggregate all held-out fold predictions before limiting display points."""
    if type(cap) is not int or cap < 1 or not points:
        raise ValueError("OOF diagnostics require observations and a positive cap")
    ordered = tuple(sorted(points, key=lambda point: point.row_id))
    if len({point.row_id for point in ordered}) != len(ordered):
        raise ValueError("OOF row identities must be unique")
    truth = [point.truth for point in ordered]
    predictions = [point.prediction for point in ordered]
    probabilities: list[float] | None = None
    if task == TaskType.BINARY_CLASSIFICATION:
        probabilities = []
        for point in ordered:
            if point.probability is None:
                raise ValueError("Probability must be a finite numeric vector")
            probabilities.append(point.probability)
    scores = ([multiclass_scores[p.row_id] for p in ordered] if multiclass_scores is not None else probabilities)
    metrics = score_predictions(task, truth, predictions, scores)
    roc_points: tuple[tuple[float, float], ...] = ()
    pr_points: tuple[tuple[float, float], ...] = ()
    if task == TaskType.BINARY_CLASSIFICATION and len(set(truth)) == 2:
        fpr, tpr, _ = roc_curve(truth, probabilities)
        precision, recall, _ = precision_recall_curve(truth, probabilities)
        roc_points = tuple((float(fpr[i]), float(tpr[i])) for i in _sample_indices(len(fpr), cap))
        pr_points = tuple((float(recall[i]), float(precision[i])) for i in _sample_indices(len(recall), cap))
    return OofDiagnostics("out_of_fold_training", len(ordered),
                          tuple(ordered[i] for i in _sample_indices(len(ordered), cap)),
                          metrics, roc_points, pr_points)
