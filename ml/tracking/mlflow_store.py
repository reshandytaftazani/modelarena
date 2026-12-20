"""Explicit local MLflow runs; no global tracking URI or autologging."""

from contextlib import closing
from pathlib import Path
import importlib.metadata
import json
import math
import os
import sqlite3
import stat
import time
from urllib.parse import urlsplit
from urllib.request import url2pathname

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from mlflow.entities import Metric, Param
from mlflow.tracking import MlflowClient

from ml.contracts import TUNABLE_CLASSICAL_FAMILIES
from ml.tracking.manifest import file_digest


def _safe_existing_file(path: Path) -> bool:
    """Distinguish an absent store from an unsafe or inaccessible store."""
    path = path.absolute()
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            if part == path:
                return False
            raise
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400):
            raise OSError('Unsafe tracking path')
    if not stat.S_ISREG(path.stat().st_mode) or path.resolve() != path:
        raise OSError('Unsafe tracking store')
    return True


def preflight_tracking_store(home: Path, inventory: dict) -> Path | None:
    """Passively validate the pinned SQLite schema before opening an MLflow store."""
    if importlib.metadata.version('mlflow') != '3.17.2':
        raise RuntimeError('Unsupported MLflow version')
    if os.environ.get('MLFLOW_WORKSPACE') not in (None, '', 'default') or os.environ.get('MLFLOW_WORKSPACE_STORE_URI'):
        raise RuntimeError('Unsupported tracking workspace configuration')
    path = (Path(home).absolute() / 'mlflow.sqlite3')
    if not _safe_existing_file(path):
        if inventory['attempts']:
            raise RuntimeError('Tracking store is missing for an attempted job')
        return None

    import mlflow
    import mlflow.store.model_registry.dbmodels.models  # noqa: F401
    import mlflow.store.tracking.dbmodels.models  # noqa: F401
    import mlflow.store.workspace.dbmodels.models  # noqa: F401
    from alembic.script import ScriptDirectory
    from mlflow.store.db.base_sql_model import Base

    head = ScriptDirectory(str(Path(mlflow.__file__).parent / 'store' / 'db_migrations')).get_current_head()
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        expected = set(Base.metadata.tables)
        if tables != expected | {'alembic_version'}:
            raise RuntimeError('Unsupported tracking schema tables')
        if db.execute('SELECT version_num FROM alembic_version').fetchall() != [(head,)]:
            raise RuntimeError('Unsupported tracking schema revision')
        for name, table in Base.metadata.tables.items():
            columns = {row[1] for row in db.execute(f'PRAGMA table_xinfo("{name}")')}
            if not {column.name for column in table.columns}.issubset(columns):
                raise RuntimeError('Unsupported tracking schema columns')
            if 'workspace' in columns and db.execute(f'SELECT 1 FROM "{name}" WHERE workspace IS NULL OR workspace<>? LIMIT 1', ('default',)).fetchone():
                raise RuntimeError('Unsupported tracking workspace')
        if db.execute("SELECT 1 FROM experiments WHERE experiment_id=0 AND name='Default' AND workspace='default'").fetchone() is None:
            raise RuntimeError('Default tracking experiment is unavailable')
        if db.execute("SELECT 1 FROM workspaces WHERE name<>'default' LIMIT 1").fetchone():
            raise RuntimeError('Unsupported tracking workspace')
    return path


def _tracking_associations(path: Path, experiment_ids: list[str], run_ids: list[str]) -> None:
    """Reject unsupported resources that the pinned deletion code could affect."""
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        for exp in experiment_ids:
            for table in ('trace_info', 'sql_trace_metric_daily_rollups', 'sql_span_cost_daily_rollups',
                          'sql_assessment_daily_rollups', 'sql_trace_rollup_rebuild_queue', 'logged_models'):
                if db.execute(f'SELECT 1 FROM "{table}" WHERE experiment_id=? LIMIT 1', (exp,)).fetchone():
                    raise RuntimeError('Unsupported tracking experiment association')
            tables = [row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
            for table in tables:
                if table in ('experiments', 'experiment_tags', 'runs'):
                    continue
                columns = {row[1] for row in db.execute(f'PRAGMA table_xinfo("{table}")')}
                if 'experiment_id' in columns and db.execute(f'SELECT 1 FROM "{table}" WHERE experiment_id=? LIMIT 1', (exp,)).fetchone():
                    raise RuntimeError('Unsupported experiment-owned tracking record')
        for run in run_ids:
            if db.execute('SELECT 1 FROM logged_models WHERE source_run_id=? LIMIT 1', (run,)).fetchone():
                raise RuntimeError('Unsupported logged model association')
            for table, column in (('issues', 'source_run_id'), ('logged_model_metrics', 'run_id')):
                if db.execute(f'SELECT 1 FROM "{table}" WHERE "{column}"=? LIMIT 1', (run,)).fetchone():
                    raise RuntimeError('Unsupported tracking run association')
            if db.execute('SELECT 1 FROM assessments WHERE run_id=? OR instr(assessment_metadata,?)>0 LIMIT 1',
                          (run, run)).fetchone():
                raise RuntimeError('Unsupported assessment association')
        for metadata, in db.execute('SELECT assessment_metadata FROM assessments WHERE assessment_metadata IS NOT NULL'):
            try:
                json.loads(metadata)
            except (TypeError, ValueError):
                raise RuntimeError('Ambiguous assessment metadata') from None
        for identity in experiment_ids + run_ids:
            for table in ('inputs', 'entity_associations'):
                if db.execute(f'SELECT 1 FROM "{table}" WHERE source_id=? OR destination_id=? LIMIT 1',
                              (identity, identity)).fetchone():
                    raise RuntimeError('Unsupported tracking entity association')


def discover_tracking(home: Path, path: Path, inventory: dict) -> dict:
    """Discover all target MLflow resources, including deleted runs, without mutation."""
    from mlflow.entities import ViewType

    uri = 'sqlite:///' + path.as_posix()
    client = MlflowClient(tracking_uri=uri, registry_uri=uri, workspace_store_uri=uri)
    selected = {}
    token = None
    while True:
        page = client.search_experiments(view_type=ViewType.ALL, page_token=token)
        for experiment in page:
            for app_id in inventory['experiments']:
                if experiment.name == 'modelarena-' + app_id:
                    selected[experiment.experiment_id] = app_id
        token = page.token
        if not token:
            break
    jobs = {job['job_id']: job for job in inventory['jobs']}
    runs = {}
    for experiment_id, app_id in selected.items():
        token = None
        while True:
            page = client.search_runs([experiment_id], run_view_type=ViewType.ALL, page_token=token)
            for run in page:
                tags = run.data.tags
                job = jobs.get(tags.get('modelarena.job_id'))
                if (job is None or tags.get('modelarena.experiment_id') != app_id
                        or job['experiment_id'] != app_id or not job['attempt_id']
                        or tags.get('modelarena.attempt_id') != job['attempt_id']):
                    raise RuntimeError('Unattributable tracking run')
                run_id = run.info.run_id
                if len(run_id) != 32 or any(c not in '0123456789abcdef' for c in run_id):
                    raise RuntimeError('Invalid tracking run identity')
                expected = (Path(home).absolute() / 'mlflow-artifacts' / run_id / 'artifacts')
                uri = urlsplit(run.info.artifact_uri)
                actual = Path(url2pathname(uri.path)).absolute()
                if uri.scheme != 'file' or uri.netloc not in ('', 'localhost') or uri.query or uri.fragment or os.path.normcase(str(actual)) != os.path.normcase(str(expected)):
                    raise RuntimeError('Unsafe tracking artifact URI')
                for part in (expected, *expected.parents):
                    try:
                        info = part.lstat()
                    except FileNotFoundError:
                        continue
                    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400):
                        raise RuntimeError('Unsafe tracking artifact path')
                runs[run_id] = {'experiment_id': experiment_id, 'artifact_path': str(expected)}
            token = page.token
            if not token:
                break
    previous = inventory.get('tracking', {})
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        for app_id in inventory['experiments']:
            rows = list(db.execute('SELECT experiment_id FROM experiments WHERE name=?', ('modelarena-' + app_id,)))
            if any(str(row[0]) not in selected for row in rows):
                raise RuntimeError('Tracking discovery was incomplete')
            tagged = db.execute("SELECT run_uuid FROM tags WHERE key='modelarena.experiment_id' AND value=?", (app_id,))
            if any(row[0] not in runs for row in tagged):
                raise RuntimeError('Tracking run attribution was incomplete')
        for experiment_id in selected:
            stored = {row[0] for row in db.execute('SELECT run_uuid FROM runs WHERE experiment_id=?', (experiment_id,))}
            discovered = {key for key, value in runs.items() if value['experiment_id'] == experiment_id}
            if stored != discovered:
                raise RuntimeError('Tracking run discovery was incomplete')
        for experiment_id, app_id in previous.get('experiments', {}).items():
            row = db.execute('SELECT name FROM experiments WHERE experiment_id=?', (experiment_id,)).fetchone()
            if row is not None and row[0] != 'modelarena-' + app_id:
                raise RuntimeError('Persisted tracking experiment identity was reused')
        for run_id in previous.get('runs', {}):
            present = db.execute('SELECT 1 FROM runs WHERE run_uuid=?', (run_id,)).fetchone()
            if present is not None and run_id not in runs:
                raise RuntimeError('Persisted tracking run identity was reused')
    previous_experiments = previous.get('experiments', {})
    previous_runs = previous.get('runs', {})
    for key, value in previous_experiments.items():
        if key in selected and selected[key] != value:
            raise RuntimeError('Tracking experiment identity changed')
        selected[key] = value
    for key, value in previous_runs.items():
        if key in runs and runs[key] != value:
            raise RuntimeError('Tracking run identity changed')
        runs[key] = value
    for run_id, record in runs.items():
        expected = Path(home).absolute() / 'mlflow-artifacts' / run_id / 'artifacts'
        if (len(run_id) != 32 or any(c not in '0123456789abcdef' for c in run_id)
                or record['experiment_id'] not in selected
                or os.path.normcase(record['artifact_path']) != os.path.normcase(str(expected))):
            raise RuntimeError('Persisted tracking inventory is invalid')
    if any(run_id not in runs for run_id in inventory.get('candidate_runs', [])):
        raise RuntimeError('Candidate tracking run is unavailable')
    _tracking_associations(path, list(selected), list(runs))
    return {'experiments': selected, 'runs': runs}


def verify_tracking_absent(path: Path, tracking: dict) -> None:
    _tracking_associations(path, list(tracking['experiments']), list(tracking['runs']))
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        for run, record in tracking['runs'].items():
            artifact = Path(record['artifact_path'])
            for part in (artifact, *artifact.parents):
                try:
                    info = part.lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400):
                    raise RuntimeError('Unsafe tracking artifact path')
                if part == artifact:
                    raise RuntimeError('Tracking artifact remains')
            if db.execute('SELECT 1 FROM runs WHERE run_uuid=?', (run,)).fetchone():
                raise RuntimeError('Tracking run remains')
            for table in ('metrics', 'latest_metrics', 'params', 'tags'):
                if db.execute(f'SELECT 1 FROM "{table}" WHERE run_uuid=? LIMIT 1', (run,)).fetchone():
                    raise RuntimeError('Tracking run child remains')
        for experiment in tracking['experiments']:
            for table in ('experiments', 'runs', 'experiment_tags'):
                if db.execute(f'SELECT 1 FROM "{table}" WHERE experiment_id=? LIMIT 1', (experiment,)).fetchone():
                    raise RuntimeError('Tracking experiment record remains')


def purge_tracking(path: Path, tracking: dict, remove_directory) -> None:
    """Purge only inventoried tracking resources using the pinned GC selectors."""
    from mlflow.cli import _gc_tracking_resources
    from mlflow.entities import ViewType
    from mlflow.tracking._tracking_service.utils import _get_store

    uri = 'sqlite:///' + path.as_posix()
    client = MlflowClient(tracking_uri=uri, registry_uri=uri, workspace_store_uri=uri)
    store = _get_store(store_uri=uri, artifact_uri=None)
    _tracking_associations(path, list(tracking['experiments']), list(tracking['runs']))
    for run_id, record in tracking['runs'].items():
        remove_directory(Path(record['artifact_path']))
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
            row = db.execute('SELECT lifecycle_stage FROM runs WHERE run_uuid=?', (run_id,)).fetchone()
        if row is not None:
            if row[0] == 'active':
                client.delete_run(run_id)
            elif row[0] != 'deleted':
                raise RuntimeError('Unsupported run lifecycle')
            _gc_tracking_resources(backend_store=store, run_ids=[run_id], experiment_ids=None,
                                   logged_model_ids=None, older_than=None, time_delta=0,
                                   skip_experiments=True, skip_logged_models=True, ignore_not_found=False)
        verify_tracking_absent(path, {'runs': {run_id: record}, 'experiments': {}})
    for experiment_id in tracking['experiments']:
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
            row = db.execute('SELECT lifecycle_stage FROM experiments WHERE experiment_id=?', (experiment_id,)).fetchone()
        if row is None:
            verify_tracking_absent(path, {'runs': {}, 'experiments': {experiment_id: tracking['experiments'][experiment_id]}})
            continue
        token = None
        while True:
            page = client.search_runs([experiment_id], run_view_type=ViewType.ALL, page_token=token)
            if page:
                raise RuntimeError('Tracking experiment still has runs')
            token = page.token
            if not token:
                break
        _tracking_associations(path, [experiment_id], [])
        if row[0] == 'active':
            client.delete_experiment(experiment_id)
        elif row[0] != 'deleted':
            raise RuntimeError('Unsupported experiment lifecycle')
        _gc_tracking_resources(backend_store=store, run_ids=[], experiment_ids=[experiment_id],
                               logged_model_ids=None, older_than=None, time_delta=0,
                               skip_experiments=False, skip_logged_models=True, ignore_not_found=False)
    verify_tracking_absent(path, tracking)


def _log_batch_chunked(client: MlflowClient, run_id: str, metrics: list[Metric], params: list[Param]) -> None:
    """Persist metrics and params in bounded batch transactions instead of per-call commits."""
    if not metrics and not params:
        return
    # MLflow limits single log_batch requests to 1000 metrics and 100 params.
    p_offset = 0
    m_offset = 0
    while m_offset < len(metrics) or p_offset < len(params):
        m_chunk = metrics[m_offset:m_offset + 1000]
        p_chunk = params[p_offset:p_offset + 100]
        client.log_batch(run_id, metrics=m_chunk, params=p_chunk)
        m_offset += 1000
        p_offset += 100


def track_attempt(home: Path, job, candidates: list[dict]) -> tuple[dict, MlflowClient]:
    home = Path(home).resolve()
    artifacts = home / "mlflow-artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    db_path = home / "mlflow.sqlite3"
    client = MlflowClient(tracking_uri="sqlite:///" + db_path.as_posix())
    name = "modelarena-" + job.experiment_id
    experiment = client.get_experiment_by_name(name)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(name, artifact_location=artifacts.as_uri())
    # Enable WAL mode once the store file exists so batch writes avoid per-commit
    # rollback journal syncs on Windows NTFS (fully compatible with retention.py).
    if db_path.is_file():
        try:
            with closing(sqlite3.connect(db_path, timeout=5.0)) as conn:
                if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                    conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.Error:
            pass
    common = {"modelarena.experiment_id": job.experiment_id, "modelarena.job_id": job.job_id,
              "modelarena.attempt_id": job.attempt_id}

    def create(kind, parent=None, extra=None):
        tags = {**common, "modelarena.kind": kind, **(extra or {})}
        if parent:
            tags["mlflow.parentRunId"] = parent
        return client.create_run(experiment_id, tags=tags).info.run_id

    ts = int(time.time() * 1000)
    parent = create("attempt")
    ids = {"parent": parent, "candidates": {}}
    for candidate in candidates:
        family = candidate["family"]
        cid = create("candidate", parent, {"modelarena.family": family})
        ids["candidates"][family] = {"run_id": cid, "folds": {}}
        c_params = [
            Param("model_seed", str(candidate["model_seed"])),
            Param("primary_metric", str(candidate["primary_metric"])),
        ]
        if family == "mlp":
            c_params.extend([
                Param("max_epochs", str(candidate["run_config"]["limits"]["max_epochs"])),
                Param("patience", "10"),
                Param("batch_size", "32"),
                Param("lr", str(1e-3)),
                Param("hidden_dims", "64,32"),
            ])
        run_cfg = candidate.get("run_config") or {}
        tuning_cfg = run_cfg.get("tuning")
        if tuning_cfg is not None and family in TUNABLE_CLASSICAL_FAMILIES:
            c_params.extend([
                Param("tuning_strategy", "nested_randomized_search_cv"),
                Param("tuning_max_configs", str(tuning_cfg["max_configs"])),
                Param("tuning_inner_folds", str(tuning_cfg["inner_folds"])),
            ])
        c_metrics: list[Metric] = []
        for summary in candidate["summary"]:
            for key in ("mean", "std"):
                value = summary[key]
                if value is not None and math.isfinite(value):
                    c_metrics.append(Metric(summary["name"] + "_" + key, float(value), ts, 0))
        _log_batch_chunked(client, cid, c_metrics, c_params)
        for fold in candidate["folds"]:
            fid = create("fold", cid, {"modelarena.family": family, "modelarena.fold_index": str(fold["fold_index"])})
            ids["candidates"][family]["folds"][str(fold["fold_index"])] = fid
            f_params = [Param("status", str(fold["status"]))]
            f_metrics = [
                Metric("fit_seconds", float(fold["fit_seconds"]), ts, 0),
                Metric("score_seconds", float(fold["score_seconds"]), ts, 0),
            ]
            if fold.get("best_epoch") is not None:
                f_metrics.append(Metric("best_epoch", float(fold["best_epoch"]), ts, 0))
            if fold.get("epochs_trained") is not None:
                f_metrics.append(Metric("epochs_trained", float(fold["epochs_trained"]), ts, 0))
            if fold.get("inner_fit_row_count") is not None:
                f_metrics.append(Metric("inner_fit_row_count", float(fold["inner_fit_row_count"]), ts, 0))
            if fold.get("stop_reason") is not None:
                f_params.append(Param("stop_reason", str(fold["stop_reason"])))
            fold_tuning = fold.get("tuning")
            if fold_tuning is not None:
                best_params = dict(fold_tuning["best_params"])
                f_params.extend([
                    Param("tuning_strategy", str(fold_tuning["strategy"])),
                    Param("tuning_configs_evaluated", str(fold_tuning["configs_evaluated"])),
                    Param("tuning_inner_folds", str(fold_tuning["inner_folds"])),
                    Param("tuning_search_seed", str(fold_tuning["search_seed"])),
                    Param("tuning_inner_split_seed", str(fold_tuning["inner_split_seed"])),
                    Param("tuning_best_params", json.dumps(best_params, sort_keys=True, separators=(",", ":"))),
                ])
                for p_key, p_val in sorted(best_params.items()):
                    f_params.append(Param(f"best_param.{p_key}", str(p_val)))
                best_inner_score = fold_tuning.get("best_inner_score")
                if best_inner_score is not None and math.isfinite(best_inner_score):
                    f_metrics.append(Metric("inner_cv_best_score", float(best_inner_score), ts, 0))
                best_inner_std = fold_tuning.get("best_inner_std")
                if best_inner_std is not None and math.isfinite(best_inner_std):
                    f_metrics.append(Metric("inner_cv_best_std", float(best_inner_std), ts, 0))
            if fold.get("loss_curve"):
                for point in fold["loss_curve"]:
                    epoch = int(point["epoch"] if isinstance(point, dict) else point.epoch)
                    train_loss = point["train_loss"] if isinstance(point, dict) else point.train_loss
                    val_loss = point["val_loss"] if isinstance(point, dict) else point.val_loss
                    if train_loss is not None and math.isfinite(train_loss):
                        f_metrics.append(Metric("train_loss", float(train_loss), ts, epoch))
                    if val_loss is not None and math.isfinite(val_loss):
                        f_metrics.append(Metric("val_loss", float(val_loss), ts, epoch))
            if fold["metrics"] is not None:
                for metric in fold["metrics"]["metrics"]:
                    value = metric["value"]
                    if value is not None and math.isfinite(value):
                        f_metrics.append(Metric(metric["name"], float(value), ts, 0))
            _log_batch_chunked(client, fid, f_metrics, f_params)
            client.set_terminated(fid, status="FINISHED")
        client.set_terminated(cid, status="FINISHED")
    return ids, client


def finish_attempt(client: MlflowClient, run_ids: dict, files: list[Path]) -> None:
    parent = run_ids["parent"]
    for path in files:
        client.log_artifact(parent, str(path))
        downloaded = Path(client.download_artifacts(parent, path.name))
        if file_digest(downloaded) != file_digest(path):
            raise ValueError("MLflow artifact checksum mismatch")
    client.set_terminated(parent, status="FINISHED")
    if client.get_run(parent).info.status != "FINISHED":
        raise ValueError("MLflow parent did not finish")
