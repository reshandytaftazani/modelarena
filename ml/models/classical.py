"""Closed, reproducible classical model registry; no user-supplied estimators."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from joblib import parallel_config
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

from ml.contracts import HyperparamValue, TaskType

_RF_PARAM_SPACE: dict[str, tuple[HyperparamValue, ...]] = {
    "n_estimators": (50, 75, 100),
    "max_depth": (4, 8, 12, 16),
    "min_samples_leaf": (1, 2, 4, 8),
    "max_features": ("sqrt", 0.5, 1.0),
}

_HGB_PARAM_SPACE: dict[str, tuple[HyperparamValue, ...]] = {
    "learning_rate": (0.03, 0.05, 0.1, 0.2),
    "max_iter": (50, 75, 100),
    "max_leaf_nodes": (15, 31, 63),
    "min_samples_leaf": (10, 20, 40),
    "l2_regularization": (0.0, 0.1, 1.0),
}

_PARAM_SPACES: dict[tuple[TaskType, str], dict[str, tuple[HyperparamValue, ...]]] = {
    (TaskType.BINARY_CLASSIFICATION, "dummy"): {},
    (TaskType.REGRESSION, "dummy"): {},
    (TaskType.BINARY_CLASSIFICATION, "logistic"): {
        "C": (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0),
        "class_weight": (None, "balanced"),
    },
    (TaskType.REGRESSION, "ridge"): {
        "alpha": (0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
    },
    (TaskType.BINARY_CLASSIFICATION, "random_forest"): _RF_PARAM_SPACE,
    (TaskType.REGRESSION, "random_forest"): _RF_PARAM_SPACE,
    (TaskType.BINARY_CLASSIFICATION, "hist_gradient_boosting"): _HGB_PARAM_SPACE,
    (TaskType.REGRESSION, "hist_gradient_boosting"): _HGB_PARAM_SPACE,
}


def classical_families(task: TaskType) -> tuple[str, ...]:
    if task != TaskType.REGRESSION and isinstance(task, TaskType):
        return ("dummy", "logistic", "random_forest", "hist_gradient_boosting")
    if task == TaskType.REGRESSION and isinstance(task, TaskType):
        return ("dummy", "ridge", "random_forest", "hist_gradient_boosting")
    raise ValueError("Unsupported task")


def model_families(task: TaskType) -> tuple[str, ...]:
    """Unified registry of all supported families per task (classical and MLP)."""
    if task != TaskType.REGRESSION and isinstance(task, TaskType):
        return ("dummy", "logistic", "random_forest", "hist_gradient_boosting", "mlp")
    if task == TaskType.REGRESSION and isinstance(task, TaskType):
        return ("dummy", "ridge", "random_forest", "hist_gradient_boosting", "mlp")
    raise ValueError("Unsupported task")


def classical_param_space(task: TaskType, family: str) -> dict[str, tuple[HyperparamValue, ...]]:
    """Return a fresh copy of the closed, typed hyperparameter grid for one family."""
    if not isinstance(family, str) or family not in classical_families(task):
        raise ValueError("Unsupported task or classical family")
    registry_task = TaskType.BINARY_CLASSIFICATION if task == TaskType.MULTICLASS else task
    return dict(_PARAM_SPACES[(registry_task, family)])


def validate_classical_params(
    task: TaskType,
    family: str,
    params: Mapping[str, Any],
) -> dict[str, HyperparamValue]:
    """Verify every hyperparameter key and value belongs to the closed typed grid."""
    space = classical_param_space(task, family)
    if not isinstance(params, Mapping):
        raise ValueError("Hyperparameters must be provided as a mapping")
    validated: dict[str, HyperparamValue] = {}
    for key, value in params.items():
        if not isinstance(key, str) or key not in space:
            raise ValueError(f"Unsupported hyperparameter for {family}: {key!r}")
        if type(value) is bool:
            raise ValueError(f"Boolean is not a valid hyperparameter value for {key}")
        allowed = space[key]
        matched = next(
            (candidate for candidate in allowed if type(value) is type(candidate) and value == candidate),
            None,
        )
        if matched is None and not (value is None and None in allowed):
            raise ValueError(f"Hyperparameter value outside closed grid for {family}.{key}")
        validated[key] = None if value is None else matched
    return validated


@contextmanager
def ordered_scoring(family: str) -> Iterator[None]:
    """Accumulate forest votes in tree order for reproducible scores and ties."""
    if family == "random_forest":
        with parallel_config(backend="sequential"):
            yield
    else:
        yield


@contextmanager
def model_thread_limits(family: str, compute_threads: int) -> Iterator[None]:
    """Give one layer the compute budget, restoring the child's limits on exit."""
    if family == "random_forest":
        # Override even an enclosing process backend. Trees share the child.
        with parallel_config(backend="threading"), threadpool_limits(limits=1):
            yield
    else:
        hgb = family == "hist_gradient_boosting"
        with threadpool_limits(limits={"blas": 1 if hgb else compute_threads,
                                       "openmp": compute_threads if hgb else 1}):
            yield


def make_classical(
    task: TaskType,
    family: str,
    seed: int,
    params: Mapping[str, Any] | None = None,
    *,
    compute_threads: int = 1,
) -> BaseEstimator:
    if not isinstance(family, str) or family not in classical_families(task):
        raise ValueError("Unsupported task or classical family")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Model seed must be an unsigned 32-bit integer")
    checked = validate_classical_params(task, family, params) if params is not None else {}
    classification = task != TaskType.REGRESSION
    if family == "dummy":
        return DummyClassifier(strategy="prior", random_state=seed) if classification else DummyRegressor(strategy="mean")
    if family == "logistic":
        return LogisticRegression(max_iter=1000, random_state=seed, **checked)
    if family == "ridge":
        kwargs: dict[str, Any] = {"alpha": 1.0, **checked}
        return Ridge(solver="svd", **kwargs)
    if family == "random_forest":
        if type(compute_threads) is not int or compute_threads not in (1, 2, 4, 6):
            raise ValueError("Invalid forest compute_threads")
        cls = RandomForestClassifier if classification else RandomForestRegressor
        kwargs = {"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 2, **checked}
        return cls(n_jobs=compute_threads, random_state=seed, **kwargs)
    cls = HistGradientBoostingClassifier if classification else HistGradientBoostingRegressor
    kwargs = {"max_iter": 100, **checked}
    return cls(early_stopping=False, random_state=seed, **kwargs)
