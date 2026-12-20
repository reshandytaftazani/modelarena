"""Version 1 local inference. Pin the SHA-256 from the authenticated download.

The canonical JSON manifest is the entire package. Only fixed numeric layouts
are decoded. No estimator objects, executable code or file paths are loaded.
Provenance metadata and checksums never make unknown pickle files safe.
"""
import base64
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge

from ml.contracts import DatasetConfig, FeatureColumn, FeatureSchema, FeatureType, FeatureValue, ResourceLimits, TaskType
from ml.models.classical import model_families
from ml.preprocessing.factory import _category_token, guard_allocation
from ml.tracking.manifest import canonical_bytes, digest_bytes
from ml.training.refit import TrustedModel, verify_live_model

_LIMITS = ResourceLimits()
# Packed, little-endian prediction fields only. Leaves have left == -1.
_NODE = np.dtype([("left", "<i4"), ("right", "<i4"), ("feature", "<i4"),
                  ("threshold", "<f8"), ("value", "<f8")])


def _pack_tree(left, right, feature, threshold, value) -> str:
    nodes = np.empty(len(left), dtype=_NODE)
    nodes["left"], nodes["right"], nodes["feature"] = left, right, feature
    nodes["threshold"], nodes["value"] = threshold, value
    return base64.b64encode(nodes).decode("ascii")


def _weights(live: TrustedModel) -> dict[str, Any]:
    model = live.model
    selection = live.plan.selection
    binary = selection.task == TaskType.BINARY_CLASSIFICATION
    if selection.family == "dummy":
        if binary:
            if not isinstance(model, DummyClassifier):
                raise TypeError("Expected DummyClassifier")
            return {"constant": float(model.class_prior_[1])}
        if not isinstance(model, DummyRegressor):
            raise TypeError("Expected DummyRegressor")
        return {"constant": float(model.constant_.item())}
    if selection.family == "logistic":
        if not isinstance(model, LogisticRegression):
            raise TypeError("Expected LogisticRegression")
        return {"coef": model.coef_.ravel().tolist(), "intercept": float(np.asarray(model.intercept_).item())}
    if selection.family == "ridge":
        if not isinstance(model, Ridge):
            raise TypeError("Expected Ridge")
        return {"coef": model.coef_.ravel().tolist(), "intercept": float(np.asarray(model.intercept_).item())}
    if selection.family == "mlp":
        from ml.models.mlp import MLP
        if not isinstance(model, MLP):
            raise TypeError("Expected MLP")
        return {key: tensor.tolist() for key, tensor in model.state_dict().items()}
    trees = []
    if selection.family == "random_forest":
        if not isinstance(model, (RandomForestClassifier, RandomForestRegressor)):
            raise TypeError("Expected RandomForest estimator")
        for estimator in model.estimators_:
            tree = estimator.tree_
            trees.append(_pack_tree(tree.children_left, tree.children_right, tree.feature,
                                    tree.threshold, tree.value[:, 0, int(binary)]))
        return {"trees": trees}
    if not isinstance(model, (HistGradientBoostingClassifier, HistGradientBoostingRegressor)):
        raise TypeError("Expected HistGradientBoosting estimator")
    # The registry's binary and regression HGB models use one numeric tree per iteration.
    for (predictor,) in model._predictors:
        nodes = predictor.nodes
        trees.append(_pack_tree(np.where(nodes["is_leaf"], -1, nodes["left"].astype(np.int32)),
                                nodes["right"], nodes["feature_idx"], nodes["num_threshold"], nodes["value"]))
    return {"trees": trees, "baseline": float(model._baseline_prediction.item())}


def export_model(live: TrustedModel) -> bytes:
    """Snapshot a process-authenticated training-only refit, without reading data."""
    verify_live_model(live)
    fitted = live.preprocessor.transformer_.named_transformers_
    numeric = {}
    if "numeric" in fitted:
        pipe = fitted["numeric"]
        numeric = {"median": pipe["imputer"].statistics_.tolist(),
                   "mean": pipe["scaler"].mean_.tolist(), "scale": pipe["scaler"].scale_.tolist()}
    categories = []
    if "categorical" in fitted:
        categories = [values.tolist() for values in fitted["categorical"]["encoder"].categories_]
    return canonical_bytes({"schema_version": 1, "origin": "modelarena-model-v1",
                            "config": asdict(live.preprocessor._config), "family": live.plan.selection.family,
                            "numeric": numeric, "categories": categories, "weights": _weights(live)})


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("Invalid model package")


def _vector(values: Any, size: int) -> np.ndarray:
    _require(isinstance(values, list) and len(values) == size and all(
        not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
        for v in values
    ))
    return np.asarray(values, dtype=np.float64)


def _tree(encoded: str, width: int, forest: bool, *, binary: bool = False) -> np.ndarray:
    nodes = np.frombuffer(base64.b64decode(encoded, validate=True), dtype=_NODE)
    # A full binary tree has at most 2 * leaves - 1 nodes. HGB allows 63 leaves.
    _require(0 < len(nodes) <= (2 * _LIMITS.max_rows - 1 if forest else 125))
    branches = np.flatnonzero(nodes["left"] != -1)
    _require(bool(np.isfinite(nodes["value"]).all() and np.isfinite(nodes["threshold"]).all()))
    if forest and binary:
        _require(bool(((nodes["value"] >= 0.0) & (nodes["value"] <= 1.0)).all()))
    features = nodes["feature"][branches]
    _require(bool(((features >= 0) & (features < width)).all()))
    # Require forward edges and exactly one parent per non-root node.
    children = np.stack((nodes["left"][branches], nodes["right"][branches]))
    _require(bool((children > branches).all() and (children < len(nodes)).all()))
    _require(bool((np.bincount(children.ravel(), minlength=len(nodes))[1:] == 1).all()))
    level = np.array([0])
    for _ in range(16 if forest else 62):
        parents = level[nodes["left"][level] != -1]
        if not len(parents):
            break
        level = np.concatenate((nodes["left"][parents], nodes["right"][parents]))
    _require(bool((nodes["left"][level] == -1).all()))
    return nodes


def _read_weights(family: str, task: TaskType, weights: dict[str, Any], width: int) -> dict[str, Any]:
    binary = task == TaskType.BINARY_CLASSIFICATION
    if family == "dummy":
        _require(set(weights) == {"constant"})
        constant = float(_vector([weights["constant"]], 1)[0])
        if binary:
            _require(0.0 <= constant <= 1.0)
        return {"constant": constant}
    if family in ("logistic", "ridge"):
        _require(set(weights) == {"coef", "intercept"})
        return {"coef": _vector(weights["coef"], width), "intercept": float(_vector([weights["intercept"]], 1)[0])}
    if family == "mlp":
        import torch
        from ml.models.mlp import make_mlp

        with torch.random.fork_rng(devices=[]):
            model = make_mlp(in_features=width)
        state = model.state_dict()
        _require(weights.keys() == state.keys())
        for key, tensor in state.items():
            array = np.asarray(weights[key], dtype=np.float32)
            _require(array.shape == tuple(tensor.shape) and bool(np.isfinite(array).all()))
            tensor.copy_(torch.from_numpy(array))
        return {"model": model.eval()}
    forest = family == "random_forest"
    _require(set(weights) == ({"trees"} if forest else {"trees", "baseline"}))
    _require(isinstance(weights["trees"], list) and 1 <= len(weights["trees"]) <= 100)
    return {"trees": [_tree(tree, width, forest, binary=binary) for tree in weights["trees"]],
            "baseline": float(_vector([weights.get("baseline", 0)], 1)[0])}


def _tree_values(tree: np.ndarray, x: np.ndarray) -> np.ndarray:
    indices = np.zeros(len(x), dtype=np.int32)
    while (active := np.flatnonzero(tree["left"][indices] != -1)).size:
        nodes = tree[indices[active]]
        go_left = x[active, nodes["feature"]] <= nodes["threshold"]
        indices[active] = np.where(go_left, nodes["left"], nodes["right"])
    return tree["value"][indices]


@dataclass(frozen=True)
class LocalModel:
    config: DatasetConfig
    family: str
    _numeric: dict[str, np.ndarray] = field(repr=False)
    _categories: list[dict[str, int]] = field(repr=False)
    _width: int
    _weights: dict[str, Any] = field(repr=False)

    def _transform(self, rows: Sequence[Sequence[FeatureValue]]) -> np.ndarray:
        columns = self.config.features.columns
        guard_allocation(0, len(rows), self._width, _LIMITS)
        if not len(rows) or any(isinstance(row, (str, bytes)) or len(row) != len(columns) for row in rows):
            raise ValueError("Rows must match the exported feature schema")
        numeric = self._numeric
        # A single one-hot column preserves the numeric block's F-order in FoldPreprocessor.
        numeric_width = len(numeric["mean"]) if numeric else 0
        fortran_order = numeric_width > 1 and self._width - numeric_width <= 1
        x = np.zeros((len(rows), self._width), order="F" if fortran_order else "C")
        number = category = 0
        for j, column in enumerate(columns):
            if column.dtype == FeatureType.NUMERIC:
                for i, row in enumerate(rows):
                    value = row[j]
                    if value is None:
                        x[i, number] = numeric["median"][number]
                    elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                        raise ValueError("Expected finite numeric feature")
                    else:
                        x[i, number] = value
                x[:, number] -= numeric["mean"][number]
                x[:, number] /= numeric["scale"][number]
                number += 1
            else:
                vocabulary = self._categories[category]
                category += 1
                expected = bool if column.dtype == FeatureType.BOOLEAN else str
                for i, row in enumerate(rows):
                    value = row[j]
                    if value is not None and type(value) is not expected:
                        raise ValueError("Invalid categorical feature")
                    token = "__MISSING__" if value is None else _category_token(value)
                    if isinstance(token, str) and token in vocabulary:
                        x[i, vocabulary[token]] = 1
        if self.family in ("mlp", "random_forest"):
            x = x.astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite transformed features")
        return x

    def predict(self, rows: Sequence[Sequence[FeatureValue]]) -> np.ndarray:
        """Predict positive-label probabilities or regression values in schema order."""
        x = self._transform(rows)
        weights = self._weights
        binary = self.config.task == TaskType.BINARY_CLASSIFICATION
        if self.family == "dummy":
            return np.full(len(x), weights["constant"])
        if self.family == "mlp":
            import torch
            with torch.inference_mode():
                values = weights["model"](torch.from_numpy(x)).squeeze(-1)
                return (torch.sigmoid(values) if binary else values).numpy()
        if self.family in ("logistic", "ridge"):
            values = x @ weights["coef"] + weights["intercept"]
        else:
            values = np.full(len(x), weights["baseline"])
            for tree in weights["trees"]:
                values += _tree_values(tree, x)
            if self.family == "random_forest":
                return values / len(weights["trees"])
        return expit(values) if binary else values


def import_model(package: bytes, expected_sha256: str) -> LocalModel:
    """Verify against the separately retained X-ModelArena-SHA256 before parsing."""
    if not isinstance(package, bytes) or len(package) > _LIMITS.preprocessing_bytes:
        raise ValueError("Invalid model package")
    if digest_bytes(package) != expected_sha256:
        raise ValueError("Model manifest checksum mismatch")
    try:
        data = json.loads(package)
        _require(set(data) == {"schema_version", "origin", "config", "family", "numeric", "categories", "weights"})
        _require(type(data["schema_version"]) is int and data["schema_version"] == 1
                 and data["origin"] == "modelarena-model-v1")
        cfg = data["config"]
        columns = cfg["features"]["columns"]
        _require(len(columns) <= _LIMITS.max_columns)
        schema = FeatureSchema(tuple(FeatureColumn(c["name"], FeatureType(c["dtype"])) for c in columns))
        config = DatasetConfig(TaskType(cfg["task"]), cfg["target"], schema,
                               cfg["positive_label"], cfg["acknowledge_duplicates"])
        family = data["family"]
        _require(canonical_bytes(asdict(config)) == canonical_bytes(cfg) and family in model_families(config.task))
        n = sum(c.dtype == FeatureType.NUMERIC for c in schema.columns)
        numeric = data["numeric"]
        _require(set(numeric) == ({"median", "mean", "scale"} if n else set()))
        stats = {key: _vector(values, n) for key, values in numeric.items()}
        _require(not n or bool((stats["scale"] > 0).all()))
        width = n
        categories = []
        _require(isinstance(data["categories"], list) and len(data["categories"]) == len(columns) - n)
        for vocab in data["categories"]:
            _require(isinstance(vocab, list) and 0 < len(vocab) <= _LIMITS.max_categories
                     and all(isinstance(v, str) for v in vocab) and len(set(vocab)) == len(vocab))
            categories.append({v: width + i for i, v in enumerate(vocab)})
            width += len(vocab)
        guard_allocation(0, 1, width, _LIMITS)
        return LocalModel(config, family, stats, categories, width,
                          _read_weights(family, config.task, data["weights"], width))
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        raise ValueError("Invalid model package") from None
