"""Prepare validated configurations and experiments without fitting models."""

from dataclasses import asdict
import json

from apps.api.database.repository import ConflictError, JobRepository, NotFoundError
from apps.api.services.datasets import load_dataset
from apps.api.services.jobs import PreparedExperiment, prepare_experiment
from apps.api.services.retention import find_tombstone

_DEFAULT_PREPARE_EXPERIMENT = prepare_experiment
from ml.contracts import (DatasetConfig, FeatureColumn, FeatureSchema, FeatureType,
                          ResourceLimits, RunConfig, TaskType, TrainingContext, TuningConfig,
                          run_config_dict)
from ml.data.splits import parse_manifest, training_from_manifest
from ml.data.validation import configure_dataset


def parse_config(raw: dict) -> DatasetConfig:
    return DatasetConfig(TaskType(raw["task"]), raw["target"],
                         FeatureSchema(tuple(FeatureColumn(c["name"], FeatureType(c["dtype"]))
                                             for c in raw["features"]["columns"])),
                         raw["positive_label"], raw["acknowledge_duplicates"],
                         raw.get("split_protocol"), raw.get("group_column"), raw.get("time_column"))


def configure(repository: JobRepository, dataset_id: str, config: DatasetConfig,
              split_seed: int, limits: ResourceLimits) -> dict:
    data = load_dataset(repository, dataset_id, limits)
    tombstone = find_tombstone(repository, data.canonical_sha256, config.target, str(config.task))
    with repository._connection() as db:
        marker = db.execute("SELECT m.state FROM evaluation_scopes s JOIN scope_lock_markers m ON m.scope_id=s.scope_id "
                            "WHERE s.canonical_sha256=? AND s.target=? AND s.task=?",
                            (data.canonical_sha256, config.target, str(config.task))).fetchone()
    states = {tombstone, marker[0] if marker else None}
    holdout_lock = 'consumed' if 'consumed' in states else 'reserved' if 'reserved' in states else None
    prepared = prepare_experiment(repository, data, config, RunConfig(split_seed=split_seed, limits=limits),
                                  expected_dataset_id=dataset_id)
    with repository._connection() as db:
        row = db.execute("SELECT configuration_id FROM experiments WHERE experiment_id=?", (prepared.experiment_id,)).fetchone()
    return {"configuration_id": row[0], "profile": asdict(prepared.profile), "holdout_lock": holdout_lock}


def configuration(repository: JobRepository, configuration_id: str) -> dict:
    with repository._connection() as db:
        row = db.execute("SELECT c.dataset_id,c.config_json,c.profile_json,s.manifest_json, "
                         "EXISTS(SELECT 1 FROM datasets d2 JOIN deletion_intents i ON i.dataset_id=d2.dataset_id "
                         "WHERE d2.canonical_sha256=d.canonical_sha256) AS pending "
                         "FROM configurations c JOIN splits s ON s.split_id=c.split_id "
                         "JOIN datasets d ON d.dataset_id=c.dataset_id WHERE c.configuration_id=?",
                         (configuration_id,)).fetchone()
    if row is None:
        raise NotFoundError("Configuration not found")
    if row["pending"]:
        raise ConflictError("Dataset deletion is pending")
    return {"dataset_id": row["dataset_id"], "config": parse_config(json.loads(row["config_json"])),
            "profile": json.loads(row["profile_json"]), "split_seed": json.loads(row["manifest_json"])["split_seed"]}


def create_experiment(repository: JobRepository, configuration_id: str, primary_metric: str | None,
                      model_seed: int, limits: ResourceLimits,
                      tuning: TuningConfig | None = None) -> str:
    saved = configuration(repository, configuration_id)
    run = RunConfig(split_seed=saved["split_seed"], model_seed=model_seed,
                    primary_metric=primary_metric, limits=limits, tuning=tuning)
    config = saved["config"]
    from ml.evaluation.metrics import metric_direction
    from ml.models.classical import make_classical
    from apps.api.database.repository import _audit, _digest, _json, _now
    from uuid import uuid4
    import hashlib, os, stat
    from apps.api.services.datasets import upload_root

    primary = run.primary_metric or config.task.default_metric
    direction = metric_direction(config.task, primary)
    make_classical(config.task, run.family, run.model_seed)
    run_json = _json(run_config_dict(run))
    if config.split_protocol and tuning:
        from ml.data.splits import validate_protocol_search
        # configure() always registers an initial experiment for this frozen split.
        with repository._connection() as db:
            initial = db.execute("SELECT experiment_id FROM experiments WHERE configuration_id=? LIMIT 1",
                                 (configuration_id,)).fetchone()
        if initial is None:
            raise NotFoundError("Experiment not found")
        prepared, _ = load_refit_experiment(repository, initial[0])
        validate_protocol_search(prepared.context.training, prepared.context.split, tuning.inner_folds)

    # Fast path: reuse frozen configuration, split, profile, and partitions already persisted
    # by configure() after verifying source.csv integrity and partition presence.
    if prepare_experiment is _DEFAULT_PREPARE_EXPERIMENT:
        with repository._connection() as db:
            row = db.execute(
                "SELECT c.dataset_id, c.scope_id, c.split_id, c.config_json, "
                "s.manifest_sha256, d.raw_sha256, d.canonical_sha256 "
                "FROM configurations c JOIN splits s ON s.split_id=c.split_id "
                "JOIN datasets d ON d.dataset_id=c.dataset_id "
                "WHERE c.configuration_id=?",
                (configuration_id,),
            ).fetchone()
        if row is None:
            raise NotFoundError("Configuration not found")
        payload_hash = _digest(_json([row["manifest_sha256"], row["config_json"], run_json, primary]))
        root = upload_root(repository)
        source_path = root / row["dataset_id"] / "source.csv"
        partition_folder = repository.path.parent / "datasets" / row["scope_id"] / row["split_id"]
        if (source_path.is_file() and not source_path.is_symlink()
                and source_path.resolve() == source_path.absolute()
                and (partition_folder / "train.json").is_file()
                and (partition_folder / "holdout.json").is_file()):
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
            with os.fdopen(os.open(source_path, flags), "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ConflictError("Stored dataset does not match its identity")
                actual_raw_sha = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual_raw_sha != row["raw_sha256"]:
                raise ConflictError("Stored dataset does not match its identity")
            with repository._transaction() as db:
                if db.execute(
                    "SELECT 1 FROM configurations WHERE configuration_id=?",
                    (configuration_id,),
                ).fetchone() is None:
                    raise NotFoundError("Configuration not found")
                if db.execute(
                    "SELECT 1 FROM deletion_intents i JOIN datasets d ON d.dataset_id=i.dataset_id "
                    "WHERE d.canonical_sha256=?",
                    (row["canonical_sha256"],),
                ).fetchone():
                    raise ConflictError("Dataset deletion is pending")
                existing = db.execute(
                    "SELECT experiment_id FROM experiments WHERE configuration_id=? AND payload_sha256=?",
                    (configuration_id, payload_hash),
                ).fetchone()
                if existing:
                    return existing[0]
                experiment_id = str(uuid4())
                db.execute(
                    "INSERT INTO experiments VALUES(?,?,?,?,?,?,?,?)",
                    (experiment_id, configuration_id, run_json, payload_hash, primary, direction, run.limits.queue_size, _now()),
                )
                _audit(db, "service", experiment_id, "experiment_registered")
            return experiment_id

    data = load_dataset(repository, saved["dataset_id"], limits)
    prepared = prepare_experiment(repository, data, config, run,
                                  expected_dataset_id=saved["dataset_id"])
    with repository._connection() as db:
        exp_row = db.execute("SELECT configuration_id FROM experiments WHERE experiment_id=?", (prepared.experiment_id,)).fetchone()
    if exp_row[0] != configuration_id:
        raise ConflictError("Experiment does not match frozen configuration")
    return prepared.experiment_id


def load_experiment(repository: JobRepository, experiment_id: str) -> tuple[PreparedExperiment, RunConfig]:
    """Rebuild the trusted training-only context using persisted source and folds."""
    return _load_experiment(repository, experiment_id, training_partition=False)


def load_refit_experiment(repository: JobRepository, experiment_id: str) -> tuple[PreparedExperiment, RunConfig]:
    """Load frozen training input without opening source or held-out records."""
    return _load_experiment(repository, experiment_id, training_partition=True)


def _load_experiment(repository: JobRepository, experiment_id: str, *, training_partition: bool) -> tuple[PreparedExperiment, RunConfig]:
    with repository._connection() as db:
        row = db.execute("SELECT e.run_json,c.dataset_id,c.config_json,s.manifest_json "
                         "FROM experiments e JOIN configurations c ON c.configuration_id=e.configuration_id "
                         "JOIN splits s ON s.split_id=c.split_id WHERE e.experiment_id=?", (experiment_id,)).fetchone()
    if row is None:
        raise NotFoundError("Experiment not found")
    raw_run = json.loads(row["run_json"])
    raw_run["limits"] = ResourceLimits(**raw_run["limits"])
    if raw_run.get("tuning") is not None:
        raw_run["tuning"] = TuningConfig(**raw_run["tuning"])
    run = RunConfig(**raw_run)
    config = parse_config(json.loads(row["config_json"]))
    split = parse_manifest(row["manifest_json"].encode("utf-8"))
    if training_partition or config.split_protocol or config.task == TaskType.MULTICLASS:
        from apps.api.services.partitions import load_training_partition
        view = load_training_partition(repository, experiment_id, config, split, run.limits)
    else:
        data = load_dataset(repository, row["dataset_id"], run.limits)
        view = training_from_manifest(configure_dataset(data, config), split)
    context = TrainingContext(view, split)
    prepared = PreparedExperiment(experiment_id, context, None)
    repository.verify_classical_input(experiment_id, context, run)
    return prepared, run
