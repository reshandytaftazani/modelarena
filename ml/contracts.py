"""Immutable, versioned run settings. No ML or web libraries are imported here."""

from dataclasses import asdict, dataclass, field, fields
from enum import StrEnum
import math
from typing import Any


class TaskType(StrEnum):
    BINARY_CLASSIFICATION = "binary_classification"
    REGRESSION = "regression"
    MULTICLASS = "multiclass"

    @property
    def default_metric(self) -> str:
        if self == TaskType.MULTICLASS:
            return "macro_f1"
        return "rmse" if self == TaskType.REGRESSION else "f1"

    @property
    def mlp_loss(self) -> str:
        if self == TaskType.MULTICLASS:
            return "CrossEntropyLoss"
        return "MSELoss" if self == TaskType.REGRESSION else "BCEWithLogitsLoss"


class FeatureType(StrEnum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"


@dataclass(frozen=True, slots=True)
class FeatureColumn:
    name: str
    dtype: FeatureType

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Feature name must be nonempty")
        if not isinstance(self.dtype, FeatureType):
            raise ValueError("Feature type must be explicitly declared")


@dataclass(frozen=True, slots=True)
class FeatureSchema:
    """Ordered declared types, never inferred from the complete dataset."""

    columns: tuple[FeatureColumn, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.columns, tuple) or not self.columns:
            raise ValueError("Select at least one feature")
        if any(not isinstance(c, FeatureColumn) for c in self.columns):
            raise ValueError("Invalid feature declaration")
        if len({c.name for c in self.columns}) != len(self.columns):
            raise ValueError("Feature names must be unique")


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    task: TaskType
    target: str
    features: FeatureSchema
    positive_label: str | None = None
    acknowledge_duplicates: bool = False
    split_protocol: str | None = None
    group_column: str | None = None
    time_column: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.task, TaskType) or not isinstance(self.features, FeatureSchema):
            raise ValueError("Explicit task and feature schema required")
        if not isinstance(self.target, str) or not self.target.strip():
            raise ValueError("Target name must be nonempty")
        if self.target in {c.name for c in self.features.columns}:
            raise ValueError("Target cannot also be a feature")
        if type(self.acknowledge_duplicates) is not bool:
            raise ValueError("Duplicate acknowledgement must be boolean")
        if self.task == TaskType.BINARY_CLASSIFICATION:
            if not isinstance(self.positive_label, str) or not self.positive_label.strip():
                raise ValueError("Explicit positive label required")
        elif self.positive_label is not None:
            raise ValueError("Only binary classification has a positive label")
        if self.split_protocol is None and self.group_column is None and self.time_column is None:
            return
        if self.split_protocol == "group_kfold" and self.time_column is None:
            column = self.group_column
        elif self.split_protocol == "time_series_split" and self.group_column is None:
            column = self.time_column
        else:
            raise ValueError("Declare exactly one matching split protocol and column")
        if (not isinstance(column, str) or not column.strip() or column == self.target
                or column in {c.name for c in self.features.columns}):
            raise ValueError("Split column must be separate from features and target")

    def split_options(self) -> dict[str, str]:
        return {key: value for key in ("split_protocol", "group_column", "time_column")
                if (value := getattr(self, key)) is not None}

    def to_dict(self) -> dict[str, Any]:
        """Omit unset protocol fields to preserve pre-P2.2 JSON and hashes."""
        return {"task": self.task, "target": self.target, "features": asdict(self.features),
                "positive_label": self.positive_label, "acknowledge_duplicates": self.acknowledge_duplicates,
                **self.split_options()}


FeatureValue = float | str | bool | None


@dataclass(frozen=True, slots=True)
class ConfiguredDataset:
    """Private validated records; not an analytical response or profile input."""

    config: DatasetConfig
    rows: tuple[tuple[FeatureValue, ...], ...] = field(repr=False)
    targets: tuple[int | float, ...] = field(repr=False)
    label_mapping: tuple[tuple[str, int], ...]
    excluded_columns: tuple[str, ...]
    canonical_sha256: str
    groups: tuple[str, ...] = field(default=(), repr=False)


@dataclass(frozen=True, slots=True)
class TrainingView:
    """Only selected training records; no parent dataset or holdout reference.

    Internal trusted boundary. Day 4 will supply persisted training indices;
    arbitrary client indices must never be accepted by a transport endpoint.
    """

    config: DatasetConfig
    row_ids: tuple[int, ...] = field(repr=False)
    rows: tuple[tuple[FeatureValue, ...], ...] = field(repr=False)
    targets: tuple[int | float, ...] = field(repr=False)
    label_mapping: tuple[tuple[str, int], ...]
    groups: tuple[str, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, DatasetConfig):
            raise ValueError("Training view requires a dataset configuration")
        if not all(isinstance(v, tuple) for v in (self.row_ids, self.rows, self.targets, self.label_mapping)):
            raise ValueError("Training records must be immutable tuples")
        if not self.rows or len(self.rows) != len(self.targets) or len(self.rows) != len(self.row_ids):
            raise ValueError("Training records and identities must align and be nonempty")
        if any(type(i) is not int or i < 0 for i in self.row_ids) or len(set(self.row_ids)) != len(self.row_ids):
            raise ValueError("Training identities must be unique nonnegative integers")
        if any(not isinstance(row, tuple) or len(row) != len(self.config.features.columns) for row in self.rows):
            raise ValueError("Training records must match the feature schema")


@dataclass(frozen=True, slots=True)
class InnerSplit:
    """Persisted MLP early-stopping partition inside one outer training set.

    ``fit_row_ids`` and ``validation_row_ids`` are ascending, disjoint and cover
    exactly the outer fold's training rows. ``expanded`` records that rounding
    20% could not keep both binary labels, so the smallest usable size was used.
    """

    fit_row_ids: tuple[int, ...] = field(repr=False)
    validation_row_ids: tuple[int, ...] = field(repr=False)
    expanded: bool
    seed: int

    def __post_init__(self) -> None:
        for name in ("fit_row_ids", "validation_row_ids"):
            _check_row_ids(getattr(self, name))
        if len(self.fit_row_ids) < 2 or len(self.validation_row_ids) < 2:
            raise ValueError("Inner partitions need at least two rows each")
        if set(self.fit_row_ids) & set(self.validation_row_ids):
            raise ValueError("Inner partitions must be disjoint")
        if type(self.expanded) is not bool:
            raise ValueError("Inner expansion flag must be boolean")
        _check_seed(self.seed, "inner seed")


@dataclass(frozen=True, slots=True)
class FoldManifest:
    """One frozen outer fold with its persisted inner early-stopping split."""

    fold_index: int
    fit_row_ids: tuple[int, ...] = field(repr=False)
    validation_row_ids: tuple[int, ...] = field(repr=False)
    inner: InnerSplit

    def __post_init__(self) -> None:
        if type(self.fold_index) is not int or self.fold_index < 0:
            raise ValueError("Fold index must be a nonnegative integer")
        for name in ("fit_row_ids", "validation_row_ids"):
            _check_row_ids(getattr(self, name))
        if len(self.fit_row_ids) < 2 or len(self.validation_row_ids) < 2:
            raise ValueError("Fold partitions need at least two rows each")
        if set(self.fit_row_ids) & set(self.validation_row_ids):
            raise ValueError("Fold partitions must be disjoint")
        if not isinstance(self.inner, InnerSplit):
            raise ValueError("Fold requires a persisted inner split")
        if set(self.inner.fit_row_ids) | set(self.inner.validation_row_ids) != set(self.fit_row_ids):
            raise ValueError("Inner split must cover exactly the outer training rows")


@dataclass(frozen=True, slots=True)
class SplitManifest:
    """Immutable 80/20 partition plus frozen outer and inner fold identities.

    Only row identities, digests and reasons are stored; no feature values and
    no holdout content. ``manifest_sha256`` is verified by ``verify_manifest``.
    """

    schema_version: int
    split_seed: int
    algorithm: str
    dataset_sha256: str
    config_sha256: str
    row_count: int
    train_row_ids: tuple[int, ...] = field(repr=False)
    holdout_row_ids: tuple[int, ...] = field(repr=False)
    train_sha256: str
    holdout_sha256: str
    fold_count: int
    fold_reason: str
    fold_warning: str
    folds: tuple[FoldManifest, ...] = field(repr=False)
    holdout_reason: str
    manifest_sha256: str
    splitter_version: str = "unknown"

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported split manifest schema")
        _check_seed(self.split_seed, "split seed")
        if self.algorithm not in ("stratified_kfold", "kfold", "group_kfold", "time_series_split"):
            raise ValueError("Unsupported fold algorithm")
        if not isinstance(self.splitter_version, str) or not self.splitter_version or len(self.splitter_version) > 100:
            raise ValueError("Splitter library version must be recorded")
        for name in ("dataset_sha256", "config_sha256", "train_sha256", "holdout_sha256", "manifest_sha256"):
            _check_digest(getattr(self, name), name)
        if type(self.row_count) is not int or self.row_count < 4:
            raise ValueError("Split requires at least four rows")
        _check_row_ids(self.train_row_ids)
        _check_row_ids(self.holdout_row_ids)
        if not self.train_row_ids or len(self.holdout_row_ids) < 2:
            raise ValueError("Holdout requires at least two rows")
        if set(self.train_row_ids) & set(self.holdout_row_ids):
            raise ValueError("Training and holdout rows must be disjoint")
        all_ids = set(self.train_row_ids) | set(self.holdout_row_ids)
        # Validate the supplied identities; never allocate from an untrusted
        # persisted row_count before the checksum has been checked.
        if len(all_ids) != self.row_count or max(all_ids) >= self.row_count:
            raise ValueError("Partitions must be exhaustive and within the row count")
        if type(self.fold_count) is not int or not 2 <= self.fold_count <= 5:
            raise ValueError("Between two and five folds are required")
        if not isinstance(self.folds, tuple) or len(self.folds) != self.fold_count:
            raise ValueError("Persisted folds must match the effective fold count")
        if any(not isinstance(fold, FoldManifest) for fold in self.folds):
            raise ValueError("Invalid fold record")
        if tuple(fold.fold_index for fold in self.folds) != tuple(range(self.fold_count)):
            raise ValueError("Fold indices must be ordered and complete")
        train = set(self.train_row_ids)
        if self.algorithm == "time_series_split":
            prefix = self.folds[0].fit_row_ids
            for fold in self.folds:
                if fold.fit_row_ids != prefix or fold.inner.fit_row_ids + fold.inner.validation_row_ids != prefix:
                    raise ValueError("Temporal folds require expanding, ordered prefixes")
                prefix += fold.validation_row_ids
            if prefix != self.train_row_ids or prefix[-1] >= self.holdout_row_ids[0]:
                raise ValueError("Temporal validation and holdout must be strictly later")
        else:
            for fold in self.folds:
                if set(fold.fit_row_ids) | set(fold.validation_row_ids) != train:
                    raise ValueError("Each fold must partition exactly the training rows")
            validation_ids = [i for fold in self.folds for i in fold.validation_row_ids]
            if len(validation_ids) != len(train) or set(validation_ids) != train:
                raise ValueError("Every training row must be validated exactly once")
        if self.fold_reason == "preferred_five_folds":
            if self.fold_count != 5 or self.fold_warning:
                raise ValueError("Preferred five folds cannot carry an adaptation warning")
        elif self.fold_reason == f"reduced_from_five_folds:{self.fold_count}":
            if not self.fold_warning:
                raise ValueError("Reduced fold count requires a recorded warning")
        else:
            raise ValueError("Fold reason must state preference or the reduced count")
        if self.holdout_reason != "default_20_percent":
            raise ValueError("Only the default 20 percent holdout is supported in policy v1")


def _check_row_ids(values: object) -> None:
    if not isinstance(values, tuple) or not values:
        raise ValueError("Row identities must be a nonempty tuple")
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError("Row identities must be nonnegative integers")
    if tuple(sorted(values)) != values:
        raise ValueError("Row identities must be persisted in ascending order")
    if len(set(values)) != len(values):
        raise ValueError("Row identities must be unique")


def _check_seed(value: object, name: str) -> None:
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError(f"{name} must be an unsigned 32-bit integer")


def _check_digest(value: object, name: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")


@dataclass(frozen=True, slots=True)
class NumericSummary:
    count: int
    mean: float | None
    std: float | None
    minimum: float | None
    maximum: float | None
    quantiles: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class FeatureProfile:
    name: str
    dtype: FeatureType
    missing_count: int
    missing_fraction: float
    distinct_count: int
    numeric: NumericSummary | None
    top_counts: tuple[tuple[str | bool, int], ...]


@dataclass(frozen=True, slots=True)
class TargetProfile:
    task: TaskType
    class_counts: tuple[tuple[int, int], ...]
    minority_ratio: float | None
    numeric: NumericSummary | None


@dataclass(frozen=True, slots=True)
class DuplicateCounts:
    """Extra rows exclude the first occurrence; groups count repeated keys."""

    feature_groups: int
    feature_extra_rows: int
    full_row_groups: int
    full_row_extra_rows: int
    conflicting_label_groups: int


@dataclass(frozen=True, slots=True)
class ProfileWarning:
    code: str
    message: str
    feature: str | None = None
    heuristic: bool = True


@dataclass(frozen=True, slots=True)
class DatasetProfile:
    partition: str
    row_count: int
    feature_count: int
    features: tuple[FeatureProfile, ...]
    target: TargetProfile
    duplicates: DuplicateCounts
    warnings: tuple[ProfileWarning, ...]
    warnings_truncated: bool


@dataclass(frozen=True, slots=True)
class ResourceLimits:
    """Policy v1 ceilings; lower caps are allowed, increases require policy review.

    These are configuration contracts, not yet runtime enforcement. A future
    execution child applies the thread settings before importing numeric libraries.
    """

    policy_version: int = 1
    compute_threads: int = 4
    torch_interop_threads: int = 1
    estimator_n_jobs: int = 1
    dataloader_workers: int = 0
    active_jobs: int = 1
    cv_parallelism: int = 1
    upload_bytes: int = 20_000_000
    max_rows: int = 50_000
    max_columns: int = 200
    max_cell_bytes: int = 65_536
    max_encoded_features: int = 2048
    max_categories: int = 100
    preprocessing_bytes: int = 512 * 1024**2
    child_rss_bytes: int = 4 * 1024**3
    system_reserve_bytes: int = 4 * 1024**3
    sample_interval_seconds: float = 0.5
    memory_pressure_seconds: int = 10
    classical_fold_seconds: int = 180
    mlp_fold_seconds: int = 300
    cv_job_seconds: int = 45 * 60
    finalization_seconds: int = 10 * 60
    queue_size: int = 10
    max_epochs: int = 100
    max_diagnostic_points: int = 2000
    storage_bytes: int = 5 * 1024**3
    min_free_disk_bytes: int = 1024**3
    log_files: int = 5
    log_file_bytes: int = 5 * 1024**2

    def __post_init__(self) -> None:
        fixed = {"policy_version", "torch_interop_threads", "estimator_n_jobs",
                 "dataloader_workers", "active_jobs", "cv_parallelism",
                 "system_reserve_bytes", "sample_interval_seconds", "min_free_disk_bytes"}
        for item in fields(self):
            value = getattr(self, item.name)
            default = item.default
            if item.name == "sample_interval_seconds":
                valid = type(value) in (int, float) and value == default
            elif item.name == "compute_threads":
                valid = type(value) is int and value in (2, 4, 6)
            elif item.name in fixed:
                valid = type(value) is int and value == default
            else:
                valid = type(value) is int and isinstance(default, int) and 0 < value <= default
            if not valid:
                raise ValueError(f"Invalid policy-v1 limit: {item.name}")


MAX_TUNING_CONFIGS = 12
DEFAULT_TUNING_INNER_FOLDS = 3
MIN_TUNING_INNER_FOLDS = 2
MAX_TUNING_INNER_FOLDS = 5
TUNABLE_CLASSICAL_FAMILIES = (
    "logistic",
    "ridge",
    "random_forest",
    "hist_gradient_boosting",
)

HyperparamValue = int | float | str | None


def _check_hyperparam_pairs(pairs: object) -> None:
    if not isinstance(pairs, tuple) or not pairs:
        raise ValueError("Hyperparameters must be a nonempty tuple of (name, value) pairs")
    seen: set[str] = set()
    for entry in pairs:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError("Each hyperparameter entry must be a (name, value) pair")
        key, val = entry
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("Hyperparameter names must be unique nonempty strings")
        if val is not None and type(val) not in (int, float, str):
            raise ValueError("Hyperparameter values must be int, float, str, or None")
        if type(val) is float and not math.isfinite(val):
            raise ValueError("Hyperparameter float values must be finite")
        seen.add(key)


@dataclass(frozen=True, slots=True)
class TuningConfig:
    """Opt-in bounded nested RandomizedSearchCV configuration (<= 12 configs/model)."""

    max_configs: int = MAX_TUNING_CONFIGS
    inner_folds: int = DEFAULT_TUNING_INNER_FOLDS

    def __post_init__(self) -> None:
        if type(self.max_configs) is not int or not 1 <= self.max_configs <= MAX_TUNING_CONFIGS:
            raise ValueError(f"max_configs must be an integer between 1 and {MAX_TUNING_CONFIGS}")
        if (
            type(self.inner_folds) is not int
            or not MIN_TUNING_INNER_FOLDS <= self.inner_folds <= MAX_TUNING_INNER_FOLDS
        ):
            raise ValueError(
                f"inner_folds must be an integer between {MIN_TUNING_INNER_FOLDS} and {MAX_TUNING_INNER_FOLDS}"
            )


@dataclass(frozen=True, slots=True)
class TuningTrial:
    """One sampled hyperparameter configuration evaluated on inner CV folds only."""

    rank: int
    params: tuple[tuple[str, HyperparamValue], ...]
    mean_inner_score: float | None
    std_inner_score: float | None

    def __post_init__(self) -> None:
        if type(self.rank) is not int or self.rank < 1:
            raise ValueError("Tuning trial rank must be a positive integer")
        _check_hyperparam_pairs(self.params)
        if (self.mean_inner_score is None) != (self.std_inner_score is None):
            raise ValueError("mean_inner_score and std_inner_score must both be finite or both be None")
        if self.mean_inner_score is not None and (
            type(self.mean_inner_score) not in (int, float) or not math.isfinite(self.mean_inner_score)
        ):
            raise ValueError("mean_inner_score must be finite or None")
        if self.std_inner_score is not None and (
            type(self.std_inner_score) not in (int, float)
            or not math.isfinite(self.std_inner_score)
            or self.std_inner_score < 0
        ):
            raise ValueError("std_inner_score must be a nonnegative finite float or None")


@dataclass(frozen=True, slots=True)
class FoldTuningResult:
    """Leakage-free inner RandomizedSearchCV record for one outer training fold."""

    strategy: str
    metric: str
    direction: str
    inner_folds: int
    configs_evaluated: int
    search_seed: int
    inner_split_seed: int
    best_params: tuple[tuple[str, HyperparamValue], ...]
    best_inner_score: float
    best_inner_std: float
    trials: tuple[TuningTrial, ...]

    def __post_init__(self) -> None:
        if self.strategy != "nested_randomized_search_cv":
            raise ValueError("Unsupported tuning strategy")
        if self.metric not in ("f1", "average_precision", "macro_f1", "log_loss", "rmse", "mae"):
            raise ValueError("Unsupported tuning metric")
        expected_direction = "minimize" if self.metric in ("rmse", "mae", "log_loss") else "maximize"
        if self.direction != expected_direction:
            raise ValueError("Tuning direction does not match metric")
        if (
            type(self.inner_folds) is not int
            or not MIN_TUNING_INNER_FOLDS <= self.inner_folds <= MAX_TUNING_INNER_FOLDS
        ):
            raise ValueError(
                f"inner_folds must be an integer between {MIN_TUNING_INNER_FOLDS} and {MAX_TUNING_INNER_FOLDS}"
            )
        if type(self.configs_evaluated) is not int or not 1 <= self.configs_evaluated <= MAX_TUNING_CONFIGS:
            raise ValueError(f"configs_evaluated must be an integer between 1 and {MAX_TUNING_CONFIGS}")
        _check_seed(self.search_seed, "tuning search seed")
        _check_seed(self.inner_split_seed, "tuning inner split seed")
        _check_hyperparam_pairs(self.best_params)
        if type(self.best_inner_score) not in (int, float) or not math.isfinite(self.best_inner_score):
            raise ValueError("best_inner_score must be finite")
        if (
            type(self.best_inner_std) not in (int, float)
            or not math.isfinite(self.best_inner_std)
            or self.best_inner_std < 0
        ):
            raise ValueError("best_inner_std must be a nonnegative finite float")
        if not isinstance(self.trials, tuple) or len(self.trials) != self.configs_evaluated:
            raise ValueError("trials must contain one validated entry per evaluated configuration")
        if any(not isinstance(trial, TuningTrial) for trial in self.trials):
            raise ValueError("Invalid tuning trial record")
        if tuple(trial.rank for trial in self.trials) != tuple(range(1, self.configs_evaluated + 1)):
            raise ValueError("Tuning trials must be ordered with consecutive ranks starting at 1")
        top = self.trials[0]
        if (
            top.params != self.best_params
            or top.mean_inner_score is None
            or top.std_inner_score is None
            or top.mean_inner_score != self.best_inner_score
            or top.std_inner_score != self.best_inner_std
        ):
            raise ValueError("Top-ranked tuning trial must match best_params and best inner scores")


@dataclass(frozen=True, slots=True)
class RunConfig:
    """Shared run reproducibility settings; task-specific contracts arrive later."""

    schema_version: int = 1
    split_seed: int = 42
    model_seed: int = 42
    limits: ResourceLimits = field(default_factory=ResourceLimits)
    family: str = "dummy"
    primary_metric: str | None = None
    tuning: TuningConfig | None = None

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported run configuration schema")
        for name in ("split_seed", "model_seed"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value < 2**32:
                raise ValueError(f"{name} must be an unsigned 32-bit integer")
        if not isinstance(self.limits, ResourceLimits):
            raise ValueError("limits must be ResourceLimits")
        if not isinstance(self.family, str) or not self.family:
            raise ValueError("Model family must be nonempty")
        if self.primary_metric is not None and self.primary_metric not in (
            "f1", "average_precision", "macro_f1", "log_loss", "rmse", "mae",
        ):
            raise ValueError("Unsupported primary metric")
        if self.tuning is not None and not isinstance(self.tuning, TuningConfig):
            raise ValueError("tuning must be TuningConfig or None")


def run_config_dict(run: RunConfig) -> dict[str, Any]:
    """Serialize RunConfig canonically, omitting tuning when unset for pre-P1.1 hash parity."""
    data = asdict(run)
    if run.tuning is None:
        data.pop("tuning", None)
    return data


@dataclass(frozen=True, slots=True)
class MetricValue:
    name: str
    value: float | None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class MetricBundle:
    """Confusion matrix uses actual rows/predicted columns, label order (0, 1)."""

    task: TaskType
    sample_count: int
    metrics: tuple[MetricValue, ...]
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]] | None = None

    def get(self, name: str) -> MetricValue:
        for metric in self.metrics:
            if metric.name == name:
                return metric
        raise KeyError(name)


@dataclass(frozen=True, slots=True)
class TrainingContext:
    """Training records and frozen split metadata only; no holdout contents/path.

    Construct the view with training_from_manifest at the trusted data boundary.
    The evaluator rechecks the manifest checksum, configuration and row IDs.
    """

    training: TrainingView
    split: SplitManifest

    def __post_init__(self) -> None:
        config = self.training.config
        if config.split_protocol and config.split_protocol != self.split.algorithm:
            raise ValueError("Training protocol does not match the manifest")
        if config.group_column:
            groups = dict(zip(self.training.row_ids, self.training.groups, strict=True))
            for fold in self.split.folds:
                for partition in (fold, fold.inner):
                    fit = {groups[i] for i in partition.fit_row_ids}
                    if any(groups[i] in fit for i in partition.validation_row_ids):
                        raise ValueError("Training and validation groups overlap")


@dataclass(frozen=True, slots=True)
class EpochLoss:
    """Loss record for one training epoch."""

    epoch: int
    train_loss: float
    val_loss: float | None = None

    def __post_init__(self) -> None:
        if type(self.epoch) is not int or self.epoch <= 0:
            raise ValueError("epoch must be a positive integer")
        if not math.isfinite(self.train_loss):
            raise ValueError("train_loss must be finite")
        if self.val_loss is not None and not math.isfinite(self.val_loss):
            raise ValueError("val_loss must be finite or None")


@dataclass(frozen=True, slots=True)
class FoldResult:
    fold_index: int
    validation_row_ids: tuple[int, ...] = field(repr=False)
    status: str
    metrics: MetricBundle | None
    fit_seconds: float
    score_seconds: float
    error: str | None = None
    best_epoch: int | None = None
    epochs_trained: int | None = None
    stop_reason: str | None = None
    inner_fit_row_count: int | None = None
    loss_curve: tuple[EpochLoss, ...] | None = None
    tuning: FoldTuningResult | None = None

    def __post_init__(self) -> None:
        if type(self.fold_index) is not int or self.fold_index < 0:
            raise ValueError("Fold index must be a nonnegative integer")
        if not isinstance(self.validation_row_ids, tuple) or not self.validation_row_ids:
            raise ValueError("Validation row IDs must be a nonempty tuple")
        if self.status not in ("completed", "failed", "timeout"):
            raise ValueError(f"Invalid fold status: {self.status}")
        if self.status == "completed" and self.metrics is None:
            raise ValueError("Completed fold requires a MetricBundle")
        if not math.isfinite(self.fit_seconds) or self.fit_seconds < 0:
            raise ValueError("Fit seconds must be a nonnegative finite float")
        if not math.isfinite(self.score_seconds) or self.score_seconds < 0:
            raise ValueError("Score seconds must be a nonnegative finite float")
        if self.best_epoch is not None:
            if type(self.best_epoch) is not int or self.best_epoch <= 0 or self.best_epoch > 100:
                raise ValueError("best_epoch must be between 1 and 100")
        if self.epochs_trained is not None:
            if type(self.epochs_trained) is not int or self.epochs_trained <= 0 or self.epochs_trained > 100:
                raise ValueError("epochs_trained must be between 1 and 100")
        if self.best_epoch is not None and self.epochs_trained is not None:
            if self.best_epoch > self.epochs_trained:
                raise ValueError("best_epoch cannot exceed epochs_trained")
        if self.inner_fit_row_count is not None:
            if type(self.inner_fit_row_count) is not int or self.inner_fit_row_count < 2:
                raise ValueError("inner_fit_row_count must be at least 2")
        if self.loss_curve is not None:
            if not isinstance(self.loss_curve, tuple) or len(self.loss_curve) > 100:
                raise ValueError("loss_curve must be a tuple of at most 100 points")
            if (self.epochs_trained is None or self.best_epoch is None
                    or len(self.loss_curve) != self.epochs_trained
                    or any(not isinstance(item, EpochLoss) or item.epoch != index or item.val_loss is None
                           for index, item in enumerate(self.loss_curve, 1))):
                raise ValueError("loss_curve must contain one validated point per epoch")
        if self.tuning is not None and not isinstance(self.tuning, FoldTuningResult):
            raise ValueError("tuning must be FoldTuningResult or None")


@dataclass(frozen=True, slots=True)
class MetricSummary:
    name: str
    mean: float | None
    std: float | None
    valid_folds: int
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class DiagnosticPoint:
    row_id: int
    fold_index: int
    truth: float
    prediction: float
    probability: float | None = None
    residual: float | None = None


MAX_IMPORTANCE_REPEATS = 10


@dataclass(frozen=True, slots=True)
class FeatureImportanceItem:
    feature: str
    mean: float
    std: float

    def __post_init__(self) -> None:
        if not isinstance(self.feature, str) or not self.feature.strip():
            raise ValueError("Feature name must be nonempty")
        if type(self.mean) not in (int, float) or not math.isfinite(self.mean):
            raise ValueError("Feature importance mean must be finite")
        if type(self.std) not in (int, float) or not math.isfinite(self.std) or self.std < 0:
            raise ValueError("Feature importance std must be a nonnegative finite float")


@dataclass(frozen=True, slots=True)
class PermutationImportance:
    """Validation-only permutation feature importance aggregated across outer folds."""

    partition: str
    metric: str
    direction: str
    repeats: int
    seed: int
    features: tuple[FeatureImportanceItem, ...]

    def __post_init__(self) -> None:
        if self.partition != "outer_validation_folds":
            raise ValueError("Permutation importance must come from outer validation folds")
        if not isinstance(self.metric, str) or not self.metric.strip():
            raise ValueError("Metric name must be nonempty")
        if self.direction not in ("maximize", "minimize"):
            raise ValueError("Direction must be maximize or minimize")
        if type(self.repeats) is not int or not 1 <= self.repeats <= MAX_IMPORTANCE_REPEATS:
            raise ValueError(f"Permutation repeats must be an integer between 1 and {MAX_IMPORTANCE_REPEATS}")
        _check_seed(self.seed, "permutation importance seed")
        if not isinstance(self.features, tuple) or not self.features:
            raise ValueError("Permutation importance requires at least one feature")
        if any(not isinstance(item, FeatureImportanceItem) for item in self.features):
            raise ValueError("Invalid feature importance record")
        if len({item.feature for item in self.features}) != len(self.features):
            raise ValueError("Feature importance names must be unique")


@dataclass(frozen=True, slots=True)
class OofDiagnostics:
    """Training-only display data; scalar metrics cover all OOF predictions."""

    partition: str
    sample_count: int
    points: tuple[DiagnosticPoint, ...]
    metrics: MetricBundle
    roc_curve: tuple[tuple[float, float], ...]
    pr_curve: tuple[tuple[float, float], ...]
    permutation_importance: PermutationImportance | None = None


@dataclass(frozen=True, slots=True)
class CandidateResult:
    task: TaskType
    family: str
    model_seed: int
    split_sha256: str
    primary_metric: str
    direction: str
    expected_fold_indices: tuple[int, ...]
    folds: tuple[FoldResult, ...]
    summary: tuple[MetricSummary, ...]
    total_seconds: float
    run_config: RunConfig | None = None
    diagnostics: OofDiagnostics | None = None

    @property
    def complete(self) -> bool:
        return (bool(self.expected_fold_indices)
                and len(set(self.expected_fold_indices)) == len(self.expected_fold_indices)
                and tuple(f.fold_index for f in self.folds) == self.expected_fold_indices
                and all(f.status == "completed" and f.metrics is not None for f in self.folds))

    @property
    def eligible(self) -> bool:
        """Derive eligibility from actual folds, never a cached success flag."""
        if not self.complete:
            return False
        tuning_cfg = (
            self.run_config.tuning
            if self.run_config is not None and self.family in TUNABLE_CLASSICAL_FAMILIES
            else None
        )
        for fold in self.folds:
            if self.family == "mlp" and (fold.loss_curve is None or fold.best_epoch is None
                    or fold.epochs_trained is None or fold.inner_fit_row_count is None
                    or fold.stop_reason not in ("max_epochs", "early_stopping_patience")
                    or self.run_config is None or fold.epochs_trained > self.run_config.limits.max_epochs):
                return False
            if tuning_cfg is not None:
                if (
                    fold.tuning is None
                    or fold.tuning.metric != self.primary_metric
                    or fold.tuning.direction != self.direction
                    or fold.tuning.configs_evaluated > tuning_cfg.max_configs
                    or fold.tuning.inner_folds > tuning_cfg.inner_folds
                ):
                    return False
            elif fold.tuning is not None:
                return False
            if fold.metrics is None:
                return False
            try:
                value = fold.metrics.get(self.primary_metric).value
            except KeyError:
                return False
            if value is None or not math.isfinite(value):
                return False
        return True


@dataclass(frozen=True, slots=True)
class FrozenSelection:
    finalization_id: str
    scope_id: str
    experiment_id: str
    candidate_id: str
    candidate_digest: str
    family: str
    task: TaskType
    primary_metric: str
    primary_score: float
    direction: str
    split_sha256: str
    config_sha256: str
    model_seed: int
    resource_limits: ResourceLimits
    created_at: str

    def __post_init__(self) -> None:
        if not isinstance(self.finalization_id, str) or not self.finalization_id:
            raise ValueError("Finalization ID required")
        if not isinstance(self.scope_id, str) or not self.scope_id:
            raise ValueError("Scope ID required")
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise ValueError("Candidate ID required")
        if not isinstance(self.candidate_digest, str) or len(self.candidate_digest) != 64:
            raise ValueError("Valid 64-character candidate digest required")
        if not isinstance(self.task, TaskType):
            raise ValueError("TaskType required")
        if not math.isfinite(self.primary_score):
            raise ValueError("Primary score must be finite")
        if self.direction not in ("maximize", "minimize"):
            raise ValueError("Direction must be maximize or minimize")
        if not isinstance(self.resource_limits, ResourceLimits):
            raise ValueError("ResourceLimits required")


@dataclass(frozen=True, slots=True, init=False)
class HoldoutCapability:
    finalization_id: str
    scope_id: str
    candidate_digest: str
    job_id: str
    attempt_id: str
    owner_token: str = field(repr=False)
    owner_generation: int
    _auth_token: str = field(repr=False)

    def __init__(self, *args, **kwargs) -> None:
        raise PermissionError("Capabilities are issued only by the evaluation gate")

    @classmethod
    def _issue(cls, **values):
        """Internal transport only; the repository validates every use."""
        obj = object.__new__(cls)
        for name in cls.__dataclass_fields__:
            object.__setattr__(obj, name, values[name])
        return obj


@dataclass(frozen=True, slots=True)
class FinalResult:
    finalization_id: str
    scope_id: str
    candidate_id: str
    task: TaskType
    primary_metric: str
    metrics: MetricBundle
    evaluation_seconds: float
    evaluated_at: str
