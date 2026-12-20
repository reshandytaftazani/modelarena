"""Fresh fold-local transformers and the shared guarded dense output boundary.

Fit only on an isolated outer-fit (or MLP inner-fit) TrainingView. This module
has no dataset/holdout reader. Schema declarations come from configuration;
statistics and vocabularies come exclusively from fitting rows. Downstream
models must use FoldPreprocessor, rather than calling the raw factory directly.
"""

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ml.contracts import FeatureSchema, FeatureType, ResourceLimits, TrainingView


def _category_token(value: object) -> str | float:
    # A namespace prefix separates all user strings from the imputer sentinel.
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return np.nan
    return "value:" + str(value)


def _categorical_tokens(values: object) -> NDArray:
    array = np.asarray(values, dtype=object)
    return np.array([[_category_token(cell) for cell in row] for row in array], dtype=object)


def make_preprocessor(schema: FeatureSchema) -> ColumnTransformer:
    """Return a fresh unfitted transformer; callers must guard allocations.

    Numeric empty columns become zero, constants scale to zero; categorical
    missing cells become a separate sentinel. Numeric columns precede encoded
    categorical/boolean columns, each in declared order. Unknowns are all-zero.
    Sparse output is retained where possible until the guarded dense boundary.
    """
    if not isinstance(schema, FeatureSchema):
        raise TypeError("Explicit feature schema required")
    numeric = [column.name for column in schema.columns if column.dtype == FeatureType.NUMERIC]
    categorical = [column.name for column in schema.columns if column.dtype != FeatureType.NUMERIC]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("tokens", FunctionTransformer(_categorical_tokens, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64)),
        ]), categorical))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=1.0, n_jobs=1)


@dataclass(frozen=True, slots=True)
class ResourceEstimate:
    encoded_features: int
    category_counts: tuple[tuple[str, int], ...]
    projected_bytes: int


def guard_allocation(fit_rows: int, transform_rows: int, width: int,
                     limits: ResourceLimits) -> int:
    """Bound live fit + transform buffers, including float64 copies and cast.

    Reserve (8-byte intermediate + 8-byte copy + 4-byte cast) * 3 safety factor
    per cell for both partitions. This is a conservative admission estimate,
    not a hard RSS quota, and assumes serial transforms with one retained fit
    matrix. Callers must release prior validation matrices before the next one.
    """
    if any(type(n) is not int or n < 0 for n in (fit_rows, transform_rows, width)) or not width:
        raise ValueError("Invalid matrix dimensions")
    if width > limits.max_encoded_features:
        raise ValueError("Encoded feature width exceeds resource limit")
    projected = (fit_rows + transform_rows) * width * (8 + 8 + 4) * 3
    if projected > limits.preprocessing_bytes:
        raise ValueError("Projected preprocessing memory exceeds resource limit")
    return projected


def _validate_and_frame(data: TrainingView) -> pd.DataFrame:
    """Validate cells and build a DataFrame in a single pass over columns."""
    if not isinstance(data, TrainingView):
        raise TypeError("Preprocessing requires an isolated TrainingView")
    rows = data.rows
    isfinite = math.isfinite
    columns_dict: dict[str, object] = {}
    for index, column in enumerate(data.config.features.columns):
        col_vals = [row[index] for row in rows]
        if column.dtype == FeatureType.NUMERIC:
            for value in col_vals:
                if value is None:
                    continue
                if type(value) not in (float, int) or not isfinite(value):
                    raise ValueError("Expected finite numeric feature cells")
            columns_dict[column.name] = np.array(col_vals, dtype=np.float64)
        elif column.dtype == FeatureType.BOOLEAN:
            for value in col_vals:
                if value is not None and type(value) is not bool:
                    raise ValueError("Expected boolean feature cells")
            columns_dict[column.name] = pd.Series(col_vals, dtype=object)
        else:
            for value in col_vals:
                if value is not None and not isinstance(value, str):
                    raise ValueError("Expected categorical string feature cells")
            columns_dict[column.name] = pd.Series(col_vals, dtype=object)
    return pd.DataFrame(columns_dict, copy=False)


def _validate_view(data: TrainingView) -> None:
    if not isinstance(data, TrainingView):
        raise TypeError("Preprocessing requires an isolated TrainingView")
    isfinite = math.isfinite
    rows = data.rows
    for index, column in enumerate(data.config.features.columns):
        if column.dtype == FeatureType.NUMERIC:
            for row in rows:
                value = row[index]
                if value is not None and (type(value) not in (float, int) or not isfinite(value)):
                    raise ValueError("Expected finite numeric feature cells")
        elif column.dtype == FeatureType.BOOLEAN:
            for row in rows:
                value = row[index]
                if value is not None and type(value) is not bool:
                    raise ValueError("Expected boolean feature cells")
        else:
            for row in rows:
                value = row[index]
                if value is not None and not isinstance(value, str):
                    raise ValueError("Expected categorical string feature cells")


def _estimate_and_frame(data: TrainingView, limits: ResourceLimits) -> tuple[ResourceEstimate, pd.DataFrame]:
    """Validate, estimate resource usage, and construct the DataFrame in one pass."""
    if not isinstance(data, TrainingView):
        raise TypeError("Preprocessing requires an isolated TrainingView")
    rows = data.rows
    isfinite = math.isfinite
    max_cats = limits.max_categories
    width = 0
    counts: list[tuple[str, int]] = []
    usable = False
    columns_dict: dict[str, object] = {}
    for index, column in enumerate(data.config.features.columns):
        col_vals = [row[index] for row in rows]
        if column.dtype == FeatureType.NUMERIC:
            for value in col_vals:
                if value is None:
                    continue
                if type(value) not in (float, int) or not isfinite(value):
                    raise ValueError("Expected finite numeric feature cells")
                usable = True
            width += 1
            columns_dict[column.name] = np.array(col_vals, dtype=np.float64)
        else:
            is_bool = column.dtype == FeatureType.BOOLEAN
            observed: set[str] = set()
            missing = False
            for value in col_vals:
                if value is None:
                    missing = True
                else:
                    if is_bool:
                        if type(value) is not bool:
                            raise ValueError("Expected boolean feature cells")
                    elif not isinstance(value, str):
                        raise ValueError("Expected categorical string feature cells")
                    usable = True
                    observed.add("value:" + str(value))
                    if len(observed) + int(missing) > max_cats:
                        raise ValueError(f"Training category limit exceeded: {column.name}")
            count = len(observed) + int(missing)
            if count > max_cats:
                raise ValueError(f"Training category limit exceeded: {column.name}")
            counts.append((column.name, count))
            width += count
            columns_dict[column.name] = pd.Series(col_vals, dtype=object)
    if not usable:
        raise ValueError("No usable observed training feature")
    projected = guard_allocation(len(rows), len(rows), width, limits)
    return ResourceEstimate(width, tuple(counts), projected), pd.DataFrame(columns_dict, copy=False)


def estimate_resources(data: TrainingView, limits: ResourceLimits = ResourceLimits()) -> ResourceEstimate:
    """Inspect fitting rows only; count missing as an encoded category if seen."""
    estimate, _ = _estimate_and_frame(data, limits)
    return estimate


def _frame(data: TrainingView) -> pd.DataFrame:
    return _validate_and_frame(data)


class FoldPreprocessor:
    """Guarded shared path for classical models and later CPU MLP conversion.

    Refit creates a fresh transformer and invalidates previous fitted state.
    Transform never learns categories or statistics, and never reads targets.
    Only float64 and explicitly requested float32 outputs are supported.
    """

    def __init__(self, limits: ResourceLimits = ResourceLimits()) -> None:
        self.limits = limits
        self._fitted = False
        self._capture_fit_frame = False
        self._pending_fit_frame: tuple[TrainingView, pd.DataFrame] | None = None

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def fitted_schema(self) -> FeatureSchema:
        if not self._fitted:
            raise ValueError("Preprocessor must be fitted before reading schema")
        return self._config.features

    @property
    def encoded_width(self) -> int:
        if not self._fitted:
            raise ValueError("Preprocessor must be fitted before reading width")
        return self._width

    def fit(self, data: TrainingView) -> "FoldPreprocessor":
        self._fitted = False
        self._pending_fit_frame = None
        estimate, frame = _estimate_and_frame(data, self.limits)
        transformer = make_preprocessor(data.config.features)
        transformer.fit(frame)
        width = len(transformer.get_feature_names_out())
        guard_allocation(len(data.rows), len(data.rows), width, self.limits)
        if width != estimate.encoded_features:
            raise ValueError("Realized encoded width differs from training estimate")
        self.transformer_ = transformer
        self.estimate_ = estimate
        self.fit_row_ids_ = data.row_ids
        self._config = data.config
        self.label_mapping_ = data.label_mapping
        self._fit_rows = len(data.rows)
        self._width = width
        self._fitted = True
        if self._capture_fit_frame:
            self._pending_fit_frame = (data, frame)
        return self

    def transform(self, data: TrainingView, *, dtype: object = np.float64) -> NDArray:
        if not self._fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        pending = self._pending_fit_frame
        self._pending_fit_frame = None
        if pending is not None and pending[0] is data:
            frame = pending[1]
        else:
            if not isinstance(data, TrainingView):
                raise TypeError("Preprocessing requires an isolated TrainingView")
            if data.config != self._config:
                raise ValueError("Transform configuration/schema differs from fit")
            frame = _validate_and_frame(data)
        if data.config != self._config:
            raise ValueError("Transform configuration/schema differs from fit")
        if dtype not in (np.float64, np.float32):
            raise ValueError("Only float64 or float32 output supported")
        guard_allocation(self._fit_rows, len(data.rows), self._width, self.limits)
        encoded = self.transformer_.transform(frame)
        actual_rows, actual_width = encoded.shape
        guard_allocation(self._fit_rows, actual_rows, actual_width, self.limits)
        if actual_rows != len(data.rows) or actual_width != self._width:
            raise ValueError("Realized matrix shape/width differs from fit")
        result = encoded.toarray() if sparse.issparse(encoded) else np.asarray(encoded)
        if not np.isfinite(result).all():
            raise ValueError("Preprocessing output must be finite")
        if dtype == np.float32 and np.any(np.abs(result) > np.finfo(np.float32).max):
            raise ValueError("Preprocessing output exceeds finite float32 range")
        return result.astype(dtype, copy=False)

    def fit_transform(self, data: TrainingView, *, dtype: object = np.float64) -> NDArray:
        self._capture_fit_frame = True
        try:
            return self.fit(data).transform(data, dtype=dtype)
        finally:
            self._capture_fit_frame = False
            self._pending_fit_frame = None
