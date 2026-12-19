"""Unit tests for validation-only permutation feature importance."""

from dataclasses import replace
import math

import numpy as np
import pytest

from ml.contracts import (
    DatasetConfig,
    FeatureColumn,
    FeatureImportanceItem,
    FeatureSchema,
    FeatureType,
    MetricBundle,
    MetricValue,
    OofDiagnostics,
    PermutationImportance,
    ResourceLimits,
    TaskType,
    TrainingView,
)
from ml.evaluation.importance import (
    DEFAULT_IMPORTANCE_REPEATS,
    MAX_IMPORTANCE_REPEATS,
    _primary_metric_score,
    aggregate_permutation_importance,
    compute_fold_permutation_importance,
    derive_importance_seed,
    feature_encoded_slices,
)
from ml.evaluation.metrics import score_predictions
from ml.models.classical import make_classical
from ml.preprocessing.factory import FoldPreprocessor


def _make_views(task: TaskType, n_fit: int = 120, n_val: int = 60, seed: int = 7) -> tuple[TrainingView, TrainingView]:
    rng = np.random.default_rng(seed)
    schema = FeatureSchema((
        FeatureColumn("signal_num", FeatureType.NUMERIC),
        FeatureColumn("signal_cat", FeatureType.CATEGORICAL),
        FeatureColumn("flag_bool", FeatureType.BOOLEAN),
        FeatureColumn("noise_num", FeatureType.NUMERIC),
    ))
    config = DatasetConfig(
        task=task,
        target="target",
        features=schema,
        positive_label="yes" if task == TaskType.BINARY_CLASSIFICATION else None,
    )
    total = n_fit + n_val
    signal_num = rng.normal(0.0, 2.0, size=total)
    cats = ["alpha", "beta", "gamma"]
    signal_cat = [cats[int(rng.integers(0, 3))] if i % 19 != 0 else None for i in range(total)]
    flag_bool = [bool(i % 2 == 0) if i % 17 != 0 else None for i in range(total)]
    noise_num = rng.normal(0.0, 1.0, size=total)

    cat_effect = np.array([2.5 if c == "alpha" else -2.5 if c == "gamma" else 0.0 for c in signal_cat])
    bool_effect = np.array([0.8 if b is True else -0.8 if b is False else 0.0 for b in flag_bool])
    latent = 2.0 * signal_num + cat_effect + bool_effect

    rows = tuple(
        (float(signal_num[i]), signal_cat[i], flag_bool[i], float(noise_num[i]))
        for i in range(total)
    )
    if task == TaskType.BINARY_CLASSIFICATION:
        targets: tuple[int | float, ...] = tuple(int(v > 0.0) for v in latent)
        mapping: tuple[tuple[str, int], ...] = (("no", 0), ("yes", 1))
    else:
        targets = tuple(float(v) for v in latent)
        mapping = ()

    fit_view = TrainingView(config, tuple(range(n_fit)), rows[:n_fit], targets[:n_fit], mapping)
    val_view = TrainingView(config, tuple(range(n_fit, total)), rows[n_fit:], targets[n_fit:], mapping)
    return fit_view, val_view


def _predict_classical(model, task: TaskType):
    if task == TaskType.BINARY_CLASSIFICATION:
        pos_col = int(np.flatnonzero(model.classes_ == 1)[0])

        def _pred(x):
            probs = model.predict_proba(x)[:, pos_col]
            return (probs >= 0.5).astype(int), probs

        return _pred

    def _pred(x):
        return model.predict(x), None

    return _pred


def test_importance_contracts_validation_and_defaults():
    item = FeatureImportanceItem("x", 0.25, 0.05)
    pi = PermutationImportance(
        partition="outer_validation_folds",
        metric="f1",
        direction="maximize",
        repeats=DEFAULT_IMPORTANCE_REPEATS,
        seed=42,
        features=(item,),
    )
    assert pi.partition == "outer_validation_folds"
    assert pi.features == (item,)

    bundle = MetricBundle(TaskType.REGRESSION, 2, (MetricValue("rmse", 0.5),))
    diag = OofDiagnostics("out_of_fold_training", 2, (), bundle, (), ())
    assert diag.permutation_importance is None

    with pytest.raises(ValueError):
        FeatureImportanceItem("  ", 0.1, 0.0)
    with pytest.raises(ValueError):
        FeatureImportanceItem("x", float("nan"), 0.0)
    with pytest.raises(ValueError):
        FeatureImportanceItem("x", 0.1, -0.01)
    with pytest.raises(ValueError):
        PermutationImportance("holdout", "f1", "maximize", 5, 42, (item,))
    with pytest.raises(ValueError):
        PermutationImportance("outer_validation_folds", "f1", "sideways", 5, 42, (item,))
    with pytest.raises(ValueError):
        PermutationImportance("outer_validation_folds", "f1", "maximize", 0, 42, (item,))
    with pytest.raises(ValueError):
        PermutationImportance("outer_validation_folds", "f1", "maximize", MAX_IMPORTANCE_REPEATS + 1, 42, (item,))
    with pytest.raises(ValueError):
        PermutationImportance("outer_validation_folds", "f1", "maximize", 5, 42, ())
    with pytest.raises(ValueError):
        PermutationImportance("outer_validation_folds", "f1", "maximize", 5, 42, (item, item))


def test_derive_importance_seed_deterministic_and_distinct():
    s0 = derive_importance_seed(42, 0)
    assert s0 == derive_importance_seed(42, 0)
    assert 0 <= s0 < 2**32
    assert s0 != derive_importance_seed(42, 1)
    assert s0 != derive_importance_seed(43, 0)

    with pytest.raises(ValueError):
        derive_importance_seed(-1, 0)
    with pytest.raises(ValueError):
        derive_importance_seed(42, -1)


@pytest.mark.parametrize(
    "task,primary_metric,family",
    [
        (TaskType.BINARY_CLASSIFICATION, "f1", "logistic"),
        (TaskType.BINARY_CLASSIFICATION, "average_precision", "logistic"),
        (TaskType.REGRESSION, "rmse", "ridge"),
        (TaskType.REGRESSION, "mae", "ridge"),
    ],
)
def test_signal_features_outrank_noise_and_match_raw_column_permutation(task, primary_metric, family):
    fit_view, val_view = _make_views(task)
    prep = FoldPreprocessor(ResourceLimits())
    x_fit = prep.fit_transform(fit_view)
    x_val = prep.transform(val_view)

    model = make_classical(task, family, 42)
    model.fit(x_fit, np.asarray(fit_view.targets))
    pred_fn = _predict_classical(model, task)
    base_pred, base_prob = pred_fn(x_val)
    baseline = score_predictions(task, val_view.targets, base_pred, base_prob).get(primary_metric).value
    assert baseline is not None

    fold_drops = compute_fold_permutation_importance(
        task=task,
        primary_metric=primary_metric,
        schema=val_view.config.features,
        preprocessor=prep,
        encoded_validation=x_val,
        validation_targets=val_view.targets,
        predict_fn=pred_fn,
        baseline_score=baseline,
        fold_index=0,
        model_seed=42,
        repeats=5,
    )
    assert fold_drops is not None

    # Fast encoded-slice permutation must match raw TrainingView column permutation identically.
    rng = np.random.default_rng(derive_importance_seed(42, 0))
    direction = "maximize" if task == TaskType.BINARY_CLASSIFICATION else "minimize"
    for col_idx, col in enumerate(val_view.config.features.columns):
        expected_drops = []
        for _ in range(5):
            perm = rng.permutation(len(val_view.rows))
            permuted_rows = tuple(
                row[:col_idx] + (val_view.rows[int(perm[r_idx])][col_idx],) + row[col_idx + 1 :]
                for r_idx, row in enumerate(val_view.rows)
            )
            perm_view = replace(val_view, rows=permuted_rows)
            perm_x = prep.transform(perm_view)
            p_pred, p_prob = pred_fn(perm_x)
            p_score = score_predictions(task, val_view.targets, p_pred, p_prob).get(primary_metric).value
            assert p_score is not None
            drop = (baseline - p_score) if direction == "maximize" else (p_score - baseline)
            expected_drops.append(drop)
        assert np.allclose(fold_drops[col.name], expected_drops, atol=1e-12, rtol=0.0)

    summary = aggregate_permutation_importance(
        task=task,
        primary_metric=primary_metric,
        schema=val_view.config.features,
        fold_importances=[fold_drops],
        repeats=5,
        model_seed=42,
    )
    assert summary is not None
    by_name = {item.feature: item for item in summary.features}
    assert by_name["signal_num"].mean > 0.05
    assert by_name["signal_cat"].mean > 0.02
    assert by_name["signal_num"].mean > by_name["noise_num"].mean
    assert by_name["signal_cat"].mean > by_name["noise_num"].mean
    # Sorted descending by mean importance
    means = [item.mean for item in summary.features]
    assert means == sorted(means, reverse=True)


@pytest.mark.parametrize("task,primary_metric", [
    (TaskType.BINARY_CLASSIFICATION, "f1"),
    (TaskType.REGRESSION, "rmse"),
])
def test_dummy_model_has_exact_zero_permutation_importance(task, primary_metric):
    fit_view, val_view = _make_views(task)
    prep = FoldPreprocessor(ResourceLimits())
    x_fit = prep.fit_transform(fit_view)
    x_val = prep.transform(val_view)
    model = make_classical(task, "dummy", 42)
    model.fit(x_fit, np.asarray(fit_view.targets))
    pred_fn = _predict_classical(model, task)
    base_pred, base_prob = pred_fn(x_val)
    baseline = score_predictions(task, val_view.targets, base_pred, base_prob).get(primary_metric).value

    fold_drops = compute_fold_permutation_importance(
        task=task,
        primary_metric=primary_metric,
        schema=val_view.config.features,
        preprocessor=prep,
        encoded_validation=x_val,
        validation_targets=val_view.targets,
        predict_fn=pred_fn,
        baseline_score=baseline,
        fold_index=0,
        model_seed=42,
        repeats=5,
    )
    assert fold_drops is not None
    summary = aggregate_permutation_importance(
        task=task,
        primary_metric=primary_metric,
        schema=val_view.config.features,
        fold_importances=[fold_drops],
        repeats=5,
        model_seed=42,
    )
    assert summary is not None
    for item in summary.features:
        assert item.mean == 0.0
        assert item.std == 0.0
    # Deterministic alphabetical tie-break when means are tied
    assert [item.feature for item in summary.features] == sorted(c.name for c in val_view.config.features.columns)


def test_primary_metric_score_matches_score_predictions_exactly():
    y_bin = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    prob = np.array([0.1, 0.9, 0.4, 0.6, 0.8, 0.2])
    pred_bin = (prob >= 0.5).astype(int)
    bundle_bin = score_predictions(TaskType.BINARY_CLASSIFICATION, y_bin, pred_bin, prob)
    for name in ("f1", "average_precision"):
        assert _primary_metric_score(TaskType.BINARY_CLASSIFICATION, name, y_bin, pred_bin, prob) == pytest.approx(
            bundle_bin.get(name).value, abs=0.0, rel=0.0
        )

    # All-negative truth -> undefined f1 (zero_denominator) and average_precision (both_labels_required)
    y_zero = np.array([0.0, 0.0, 0.0])
    p_zero = np.array([0.1, 0.2, 0.3])
    pred_zero = np.array([0, 0, 0])
    assert _primary_metric_score(TaskType.BINARY_CLASSIFICATION, "f1", y_zero, pred_zero, p_zero) is None
    assert _primary_metric_score(TaskType.BINARY_CLASSIFICATION, "average_precision", y_zero, pred_zero, p_zero) is None
    # Non-binary encoded labels rejected cleanly by f1 fast-path
    assert _primary_metric_score(TaskType.BINARY_CLASSIFICATION, "f1", np.array([0.0, 2.0]), np.array([0, 1]), None) is None
    assert _primary_metric_score(TaskType.BINARY_CLASSIFICATION, "f1", np.array([0.0, 1.0]), np.array([0, 2]), None) is None

    y_reg = np.array([1.5, -2.0, 3.25, 0.0])
    pred_reg = np.array([1.0, -1.5, 4.0, 0.25])
    bundle_reg = score_predictions(TaskType.REGRESSION, y_reg, pred_reg)
    for name in ("rmse", "mae"):
        assert _primary_metric_score(TaskType.REGRESSION, name, y_reg, pred_reg, None) == pytest.approx(
            bundle_reg.get(name).value, abs=0.0, rel=0.0
        )


def test_bounds_cancellation_and_partial_fold_rejection():
    fit_view, val_view = _make_views(TaskType.REGRESSION)
    prep = FoldPreprocessor(ResourceLimits())
    with pytest.raises(ValueError):
        feature_encoded_slices(prep, fit_view.config.features)
    x_fit = prep.fit_transform(fit_view)
    x_val = prep.transform(val_view)
    model = make_classical(TaskType.REGRESSION, "ridge", 42)
    model.fit(x_fit, np.asarray(fit_view.targets))
    pred_fn = _predict_classical(model, TaskType.REGRESSION)

    for bad_repeats in (0, -1, MAX_IMPORTANCE_REPEATS + 1, True):
        with pytest.raises(ValueError):
            compute_fold_permutation_importance(
                task=TaskType.REGRESSION,
                primary_metric="rmse",
                schema=val_view.config.features,
                preprocessor=prep,
                encoded_validation=x_val,
                validation_targets=val_view.targets,
                predict_fn=pred_fn,
                baseline_score=0.5,
                fold_index=0,
                model_seed=42,
                repeats=bad_repeats,
            )

    # Undefined or non-finite baseline returns None without fabricating
    for bad_base in (None, float("nan"), float("inf")):
        assert compute_fold_permutation_importance(
            task=TaskType.REGRESSION,
            primary_metric="rmse",
            schema=val_view.config.features,
            preprocessor=prep,
            encoded_validation=x_val,
            validation_targets=val_view.targets,
            predict_fn=pred_fn,
            baseline_score=bad_base,
            fold_index=0,
            model_seed=42,
            repeats=3,
        ) is None

    # Cancellation hook interrupts cleanly
    class _Cancelled(Exception):
        pass

    def _cancel():
        raise _Cancelled()

    with pytest.raises(_Cancelled):
        compute_fold_permutation_importance(
            task=TaskType.REGRESSION,
            primary_metric="rmse",
            schema=val_view.config.features,
            preprocessor=prep,
            encoded_validation=x_val,
            validation_targets=val_view.targets,
            predict_fn=pred_fn,
            baseline_score=0.5,
            fold_index=0,
            model_seed=42,
            repeats=3,
            on_check_cancel=_cancel,
        )

    # Aggregation rejects partial folds (any None -> None)
    valid = {c.name: (0.1, 0.2) for c in val_view.config.features.columns}
    assert aggregate_permutation_importance(
        task=TaskType.REGRESSION,
        primary_metric="rmse",
        schema=val_view.config.features,
        fold_importances=[valid, None],
        repeats=2,
        model_seed=42,
    ) is None
    assert aggregate_permutation_importance(
        task=TaskType.REGRESSION,
        primary_metric="rmse",
        schema=val_view.config.features,
        fold_importances=[],
        repeats=2,
        model_seed=42,
    ) is None

    # Population mean & std (ddof=0) across K * R values
    f0 = {c.name: (1.0, 3.0) for c in val_view.config.features.columns}
    f1 = {c.name: (5.0, 7.0) for c in val_view.config.features.columns}
    agg = aggregate_permutation_importance(
        task=TaskType.REGRESSION,
        primary_metric="rmse",
        schema=val_view.config.features,
        fold_importances=[f0, f1],
        repeats=2,
        model_seed=42,
    )
    assert agg is not None
    for item in agg.features:
        assert item.mean == pytest.approx(4.0)
        assert item.std == pytest.approx(math.sqrt(5.0))


def test_feature_encoded_slices_rejects_swapped_or_mismatched_schema():
    fit_view, _ = _make_views(TaskType.REGRESSION)
    prep = FoldPreprocessor(ResourceLimits())
    prep.fit(fit_view)
    cols = fit_view.config.features.columns
    # Swap the two numeric columns (same encoded width, different order!)
    swapped = FeatureSchema((cols[3], cols[1], cols[2], cols[0]))
    with pytest.raises(ValueError, match="schema"):
        feature_encoded_slices(prep, swapped)


def test_all_missing_columns_and_unknown_validation_categories_match_raw_permutation():
    schema = FeatureSchema((
        FeatureColumn("signal_num", FeatureType.NUMERIC),
        FeatureColumn("empty_num", FeatureType.NUMERIC),
        FeatureColumn("cat_feat", FeatureType.CATEGORICAL),
        FeatureColumn("empty_cat", FeatureType.CATEGORICAL),
    ))
    config = DatasetConfig(TaskType.REGRESSION, "target", schema)
    rng = np.random.default_rng(11)
    n_fit, n_val = 60, 30
    x_fit_sig = rng.normal(0.0, 2.0, size=n_fit)
    x_val_sig = rng.normal(0.0, 2.0, size=n_val)
    fit_cats = ["known_a" if i % 2 == 0 else "known_b" for i in range(n_fit)]
    val_cats = ["unseen_x" if i % 3 == 0 else ("known_a" if i % 2 == 0 else "known_b") for i in range(n_val)]

    fit_rows = tuple((float(x_fit_sig[i]), None, fit_cats[i], None) for i in range(n_fit))
    val_rows = tuple((float(x_val_sig[i]), None, val_cats[i], None) for i in range(n_val))
    fit_targets = tuple(float(3.0 * x_fit_sig[i] + (1.0 if fit_cats[i] == "known_a" else -1.0)) for i in range(n_fit))
    val_targets = tuple(float(3.0 * x_val_sig[i] + (1.0 if val_cats[i] == "known_a" else -1.0)) for i in range(n_val))

    fit_view = TrainingView(config, tuple(range(n_fit)), fit_rows, fit_targets, ())
    val_view = TrainingView(config, tuple(range(n_fit, n_fit + n_val)), val_rows, val_targets, ())

    prep = FoldPreprocessor(ResourceLimits())
    x_fit = prep.fit_transform(fit_view)
    x_val = prep.transform(val_view)
    model = make_classical(TaskType.REGRESSION, "ridge", 42)
    model.fit(x_fit, np.asarray(fit_targets))
    pred_fn = _predict_classical(model, TaskType.REGRESSION)
    base_pred, _ = pred_fn(x_val)
    baseline = score_predictions(TaskType.REGRESSION, val_targets, base_pred).get("rmse").value
    assert baseline is not None

    fold_drops = compute_fold_permutation_importance(
        task=TaskType.REGRESSION,
        primary_metric="rmse",
        schema=schema,
        preprocessor=prep,
        encoded_validation=x_val,
        validation_targets=val_targets,
        predict_fn=pred_fn,
        baseline_score=baseline,
        fold_index=0,
        model_seed=42,
        repeats=4,
    )
    assert fold_drops is not None
    # All-missing columns have zero variance -> exact 0.0 drop
    assert all(d == 0.0 for d in fold_drops["empty_num"])
    assert all(d == 0.0 for d in fold_drops["empty_cat"])

    # Exact parity against raw TrainingView column permutation with unseen categories
    rng_ref = np.random.default_rng(derive_importance_seed(42, 0))
    for col_idx, col in enumerate(schema.columns):
        expected = []
        for _ in range(4):
            perm = rng_ref.permutation(n_val)
            perm_rows = tuple(
                row[:col_idx] + (val_rows[int(perm[r])][col_idx],) + row[col_idx + 1 :]
                for r, row in enumerate(val_rows)
            )
            perm_x = prep.transform(replace(val_view, rows=perm_rows))
            p_pred, _ = pred_fn(perm_x)
            p_score = score_predictions(TaskType.REGRESSION, val_targets, p_pred).get("rmse").value
            assert p_score is not None
            expected.append(p_score - baseline)
        assert np.allclose(fold_drops[col.name], expected, atol=1e-12, rtol=0.0)
