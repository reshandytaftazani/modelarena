"""Validation-only permutation feature importance across outer CV folds.

Never imports or touches holdout partitions, and never refits preprocessors or
estimators. Each outer fold's already-fitted FoldPreprocessor and model are
evaluated on that fold's outer-validation matrix by permuting each declared
feature's encoded column slice (mathematically identical to permuting the raw
feature column before row-independent fold preprocessing).
"""

from collections.abc import Callable, Sequence
import hashlib
import math

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score

from ml.contracts import (
    MAX_IMPORTANCE_REPEATS,
    FeatureImportanceItem,
    FeatureSchema,
    FeatureType,
    PermutationImportance,
    TaskType,
)
from ml.evaluation.metrics import metric_direction, score_predictions
from ml.preprocessing.factory import FoldPreprocessor

DEFAULT_IMPORTANCE_REPEATS = 5


def derive_importance_seed(model_seed: int, fold_index: int) -> int:
    """Derive a deterministic unsigned 32-bit seed per (model_seed, fold_index)."""
    if type(model_seed) is not int or not 0 <= model_seed < 2**32:
        raise ValueError("Model seed must be an unsigned 32-bit integer")
    if type(fold_index) is not int or fold_index < 0:
        raise ValueError("Fold index must be a nonnegative integer")
    digest = hashlib.sha256(
        f"modelarena-permutation-importance-v1:{model_seed}:{fold_index}".encode("ascii")
    ).digest()
    return int.from_bytes(digest[:4], "big")


def feature_encoded_slices(
    preprocessor: FoldPreprocessor,
    schema: FeatureSchema,
) -> tuple[tuple[str, slice], ...]:
    """Map each declared feature (in schema order) to its contiguous encoded slice."""
    if not isinstance(schema, FeatureSchema):
        raise TypeError("Explicit feature schema required")
    if not preprocessor.is_fitted:
        raise ValueError("Preprocessor must be fitted before resolving feature slices")
    if schema != preprocessor.fitted_schema:
        raise ValueError("Feature schema does not match fitted preprocessor schema")

    numeric_cols = [c.name for c in schema.columns if c.dtype == FeatureType.NUMERIC]
    cat_cols = [c.name for c in schema.columns if c.dtype != FeatureType.NUMERIC]

    slices_by_name: dict[str, slice] = {}
    offset = 0
    for name in numeric_cols:
        slices_by_name[name] = slice(offset, offset + 1)
        offset += 1

    if cat_cols:
        encoder = preprocessor.transformer_.named_transformers_["categorical"].named_steps["encoder"]
        categories = encoder.categories_
        if len(categories) != len(cat_cols):
            raise ValueError("Encoded categorical structure does not match feature schema")
        for name, cats in zip(cat_cols, categories, strict=True):
            width = len(cats)
            if width < 1:
                raise ValueError(f"Encoded width for feature '{name}' must be positive")
            slices_by_name[name] = slice(offset, offset + width)
            offset += width

    if offset != preprocessor.encoded_width:
        raise ValueError("Encoded slice width does not match fitted preprocessor width")

    return tuple((col.name, slices_by_name[col.name]) for col in schema.columns)


def _primary_metric_score(
    task: TaskType,
    primary_metric: str,
    truth: NDArray[np.float64],
    prediction: NDArray,
    score: NDArray | None,
) -> float | None:
    """Compute only the primary metric using the exact formulas of score_predictions."""
    if task == TaskType.MULTICLASS:
        return score_predictions(task, truth, prediction, score).get(primary_metric).value
    if task == TaskType.BINARY_CLASSIFICATION:
        if primary_metric == "f1":
            pred = np.asarray(prediction, dtype=np.float64)
            if (
                pred.shape != truth.shape
                or not np.isfinite(pred).all()
                or not np.isin(truth, (0, 1)).all()
                or not np.isin(pred, (0, 1)).all()
            ):
                return None
            tp = int(np.sum((truth == 1) & (pred == 1)))
            fp = int(np.sum((truth == 0) & (pred == 1)))
            fn = int(np.sum((truth == 1) & (pred == 0)))
            denom = 2 * tp + fp + fn
            return None if denom == 0 else (2 * tp) / denom
        if primary_metric == "average_precision":
            if score is None:
                return None
            probs = np.asarray(score, dtype=np.float64)
            if (
                probs.shape != truth.shape
                or not np.isfinite(probs).all()
                or np.any((probs < 0) | (probs > 1))
                or len(np.unique(truth)) != 2
            ):
                return None
            val = float(average_precision_score(truth, probs))
            return val if math.isfinite(val) else None
        fallback = score_predictions(task, truth, prediction, score).get(primary_metric).value
        return fallback if fallback is not None and math.isfinite(fallback) else None

    pred = np.asarray(prediction, dtype=np.float64)
    if pred.shape != truth.shape or not np.isfinite(pred).all():
        return None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if primary_metric == "rmse":
                val = float(np.sqrt(np.mean((truth - pred) ** 2)))
                return val if math.isfinite(val) else None
            if primary_metric == "mae":
                val = float(np.mean(np.abs(truth - pred)))
                return val if math.isfinite(val) else None
    except FloatingPointError:
        return None
    fallback = score_predictions(task, truth, pred, None).get(primary_metric).value
    return fallback if fallback is not None and math.isfinite(fallback) else None


def compute_fold_permutation_importance(
    *,
    task: TaskType,
    primary_metric: str,
    schema: FeatureSchema,
    preprocessor: FoldPreprocessor,
    encoded_validation: NDArray,
    validation_targets: Sequence[int | float] | NDArray,
    groups: tuple[str, ...] = (),
    temporal: bool = False,
    predict_fn: Callable[[NDArray], tuple[NDArray, NDArray | None]],
    baseline_score: float | None,
    fold_index: int,
    model_seed: int,
    repeats: int = DEFAULT_IMPORTANCE_REPEATS,
    on_check_cancel: Callable[[], None] | None = None,
) -> dict[str, tuple[float, ...]] | None:
    """Compute outer-validation-only permutation drops for one completed fold.

    Positive values always indicate performance degradation when a feature is
    shuffled (i.e., higher importance for this model on this fold).
    Returns None if baseline or any permuted score is undefined or non-finite.
    """
    if type(repeats) is not int or not 1 <= repeats <= MAX_IMPORTANCE_REPEATS:
        raise ValueError(f"Permutation repeats must be an integer between 1 and {MAX_IMPORTANCE_REPEATS}")
    direction = metric_direction(task, primary_metric)
    slices = feature_encoded_slices(preprocessor, schema)

    if encoded_validation.ndim != 2 or encoded_validation.shape[0] < 2:
        raise ValueError("Validation matrix must be 2D with at least two rows")
    if encoded_validation.shape[1] != preprocessor.encoded_width:
        raise ValueError("Validation matrix width does not match fitted preprocessor")

    y = np.asarray(validation_targets, dtype=np.float64)
    if y.ndim != 1 or len(y) != encoded_validation.shape[0] or not np.isfinite(y).all():
        raise ValueError("Validation targets must align with validation matrix and be finite")

    if baseline_score is None or type(baseline_score) not in (int, float) or not math.isfinite(baseline_score):
        return None
    base = float(baseline_score)

    n_rows = encoded_validation.shape[0]
    blocks: dict[str, list[int]] = {}
    if groups:
        if len(groups) != n_rows or temporal:
            raise ValueError("Invalid validation groups")
        for i, group in enumerate(groups):
            blocks.setdefault(group, []).append(i)
    rng = np.random.default_rng(derive_importance_seed(model_seed, fold_index))
    work = np.array(encoded_validation, copy=True)
    drops_by_feature: dict[str, tuple[float, ...]] = {}

    for feature_name, col_slice in slices:
        if on_check_cancel is not None:
            on_check_cancel()
        original = encoded_validation[:, col_slice]
        drops: list[float] = []
        try:
            for _ in range(repeats):
                if temporal:
                    # A nonidentity permutation would send future values backwards.
                    # Sample only earlier validation rows, keeping the first fixed.
                    perm = rng.integers(0, np.maximum(1, np.arange(n_rows)))
                elif blocks:
                    perm = np.arange(n_rows)
                    for block in blocks.values():
                        perm[block] = rng.permutation(block)
                else:
                    perm = rng.permutation(n_rows)
                work[:, col_slice] = original[perm]
                pred, prob = predict_fn(work)
                perm_score = _primary_metric_score(task, primary_metric, y, pred, prob)
                if perm_score is None or not math.isfinite(perm_score):
                    return None
                drop = (base - perm_score) if direction == "maximize" else (perm_score - base)
                if not math.isfinite(drop):
                    return None
                drops.append(float(drop))
        finally:
            work[:, col_slice] = original
        drops_by_feature[feature_name] = tuple(drops)

    return drops_by_feature


def aggregate_permutation_importance(
    *,
    task: TaskType,
    primary_metric: str,
    schema: FeatureSchema,
    fold_importances: Sequence[dict[str, tuple[float, ...]] | None],
    repeats: int,
    model_seed: int,
) -> PermutationImportance | None:
    """Aggregate complete per-fold validation drops into a sorted summary.

    Never averages partial folds: if any fold has None, returns None.
    """
    if type(repeats) is not int or not 1 <= repeats <= MAX_IMPORTANCE_REPEATS:
        raise ValueError(f"Permutation repeats must be an integer between 1 and {MAX_IMPORTANCE_REPEATS}")
    direction = metric_direction(task, primary_metric)
    if not fold_importances or any(fold is None for fold in fold_importances):
        return None

    items: list[FeatureImportanceItem] = []
    for col in schema.columns:
        values: list[float] = []
        for fold in fold_importances:
            assert fold is not None
            fold_drops = fold.get(col.name)
            if fold_drops is None or len(fold_drops) != repeats:
                return None
            values.extend(fold_drops)
        arr = np.asarray(values, dtype=np.float64)
        if not np.isfinite(arr).all():
            return None
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=0))
        items.append(FeatureImportanceItem(col.name, mean, std))

    items.sort(key=lambda item: (-item.mean, item.feature))
    return PermutationImportance(
        partition="outer_validation_folds",
        metric=primary_metric,
        direction=direction,
        repeats=repeats,
        seed=model_seed,
        features=tuple(items),
    )
