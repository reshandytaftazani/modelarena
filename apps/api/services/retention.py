"""Fail-closed deletion intent, targeted cleanup and checked completion."""

from contextlib import contextmanager
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import stat
import zipfile
from uuid import UUID, uuid4

from apps.api.database.repository import ConflictError, JobRepository, NotFoundError, _now
from apps.api.workers.monitor import process_creation_time, process_liveness


@contextmanager
def _deletion_transaction(repository: JobRepository):
    with repository._connection() as db:
        db.execute("PRAGMA secure_delete=ON")
        if (db.execute("PRAGMA secure_delete").fetchone()[0] != 1
                or db.execute("PRAGMA foreign_keys").fetchone()[0] != 1
                or db.execute("PRAGMA synchronous").fetchone()[0] != 2):
            raise RuntimeError("Deletion connection settings unavailable")
        repository._begin(db)
        try:
            yield db
            if repository.coordinated and repository.execution_context is not None:
                repository.execution_context.stamp_transaction(db)
            db.commit()
        except BaseException:
            db.rollback()
            raise


def _inventory(repository: JobRepository, db, canonical: str) -> dict:
    def values(sql, parameters):
        return [row[0] for row in db.execute(sql, parameters)]

    group = (canonical,)
    datasets = values("SELECT dataset_id FROM datasets WHERE canonical_sha256=?", group)
    scopes = values("SELECT scope_id FROM evaluation_scopes WHERE canonical_sha256=?", group)
    configurations = values("SELECT c.configuration_id FROM configurations c JOIN datasets d "
                            "ON d.dataset_id=c.dataset_id WHERE d.canonical_sha256=?", group)
    experiments = values("SELECT e.experiment_id FROM experiments e JOIN configurations c "
                         "ON c.configuration_id=e.configuration_id JOIN datasets d "
                         "ON d.dataset_id=c.dataset_id WHERE d.canonical_sha256=?", group)
    jobs = [dict(row) for row in db.execute("SELECT j.job_id,j.experiment_id,j.attempt_id FROM jobs j "
            "JOIN experiments e ON e.experiment_id=j.experiment_id "
            "JOIN configurations c ON c.configuration_id=e.configuration_id "
            "JOIN datasets d ON d.dataset_id=c.dataset_id WHERE d.canonical_sha256=?", group)]
    splits = values("SELECT s.split_id FROM splits s JOIN evaluation_scopes e ON e.scope_id=s.scope_id "
                    "WHERE e.canonical_sha256=?", group)
    finalizations = [dict(row) for row in db.execute("SELECT f.finalization_id,f.scope_id,f.attempt_id FROM finalizations f "
                     "JOIN evaluation_scopes s ON s.scope_id=f.scope_id WHERE s.canonical_sha256=?", group)]
    locked = list(db.execute("SELECT s.target,s.task,m.state FROM evaluation_scopes s "
                             "JOIN scope_lock_markers m ON m.scope_id=s.scope_id WHERE s.canonical_sha256=?", group))
    key = _key(repository, create=False) if locked else None
    if locked and key is None:
        raise RuntimeError('Scope protection key is unavailable')
    tombstones = [{'scope_hmac': _scope_hmac(key, canonical, item['target'], item['task']), 'state': item['state']}
                  for item in locked]
    candidate_attempts = values("SELECT DISTINCT a.attempt_id FROM candidates a JOIN experiments e "
                                "ON e.experiment_id=a.experiment_id JOIN configurations c "
                                "ON c.configuration_id=e.configuration_id JOIN datasets d "
                                "ON d.dataset_id=c.dataset_id WHERE d.canonical_sha256=?", group)
    candidate_runs = values("SELECT DISTINCT a.mlflow_run_id FROM candidates a JOIN experiments e "
                            "ON e.experiment_id=a.experiment_id JOIN configurations c "
                            "ON c.configuration_id=e.configuration_id JOIN datasets d "
                            "ON d.dataset_id=c.dataset_id WHERE d.canonical_sha256=? AND a.mlflow_run_id IS NOT NULL", group)
    attempts = sorted({j['attempt_id'] for j in jobs if j['attempt_id']} |
                      {f['attempt_id'] for f in finalizations if f['attempt_id']} | set(candidate_attempts))
    for item in datasets + scopes + configurations + experiments + splits + attempts + [j['job_id'] for j in jobs] + [f['finalization_id'] for f in finalizations]:
        if str(UUID(item)) != item:
            raise ValueError("Invalid inventoried identity")
    return {'datasets': datasets, 'scopes': scopes, 'configurations': configurations,
            'experiments': experiments, 'jobs': jobs, 'attempts': attempts,
            'splits': splits, 'finalizations': finalizations, 'tombstones': tombstones,
            'candidate_runs': candidate_runs}


def _claim_cleanup(repository: JobRepository, dataset_id: str) -> tuple[str, dict] | None:
    token, pid = str(uuid4()), os.getpid()
    created = process_creation_time(pid)
    with _deletion_transaction(repository) as db:
        owners = list(db.execute("SELECT dataset_id,cleanup_owner,cleanup_pid,cleanup_created "
                                 "FROM deletion_intents WHERE cleanup_owner IS NOT NULL"))
        for owner in owners:
            if owner['cleanup_pid'] is None or owner['cleanup_created'] is None:
                return None
            if process_liveness(owner['cleanup_pid'], owner['cleanup_created']) != 'dead':
                return None
            db.execute("UPDATE deletion_intents SET cleanup_owner=NULL,cleanup_pid=NULL,cleanup_created=NULL "
                       "WHERE dataset_id=? AND cleanup_owner=? AND cleanup_pid=? AND cleanup_created=?",
                       (owner['dataset_id'], owner['cleanup_owner'], owner['cleanup_pid'], owner['cleanup_created']))
        intent = db.execute("SELECT inventory_json FROM deletion_intents WHERE dataset_id=?", (dataset_id,)).fetchone()
        if intent is None or intent['inventory_json'] is None:
            raise RuntimeError("Deletion inventory unavailable")
        db.execute("UPDATE deletion_intents SET cleanup_owner=?,cleanup_pid=?,cleanup_created=? WHERE dataset_id=?",
                   (token, pid, created, dataset_id))
        return token, json.loads(intent['inventory_json'])


def _release_cleanup(repository: JobRepository, dataset_id: str, token: str) -> None:
    with _deletion_transaction(repository) as db:
        db.execute("UPDATE deletion_intents SET cleanup_owner=NULL,cleanup_pid=NULL,cleanup_created=NULL "
                   "WHERE dataset_id=? AND cleanup_owner=?", (dataset_id, token))


def _maintenance_ready(repository: JobRepository) -> None:
    with repository._connection() as db:
        lease = db.execute('SELECT active_job_id FROM worker_lease WHERE singleton=1').fetchone()
        if lease is None or lease[0] is not None:
            raise RuntimeError('Worker lease is active or unavailable')
        for row in db.execute('SELECT pid,process_created FROM worker_presence'):
            if process_liveness(row[0], row[1]) != 'dead':
                raise RuntimeError('Worker presence is live or uncertain')
        for row in db.execute('SELECT supervisor_pid,supervisor_created,child_pid,child_created FROM worker_processes'):
            if process_liveness(row[0], row[1]) != 'dead':
                raise RuntimeError('Worker supervisor is live or uncertain')
            if row[2] is None or row[3] is None or process_liveness(row[2], row[3]) != 'dead':
                raise RuntimeError('Worker child is live or uncertain')


def _paths(home: Path, inventory: dict) -> tuple[list[Path], list[Path]]:
    directories = ([home / 'uploads' / value for value in inventory['datasets']] +
                   [home / 'datasets' / value for value in inventory['scopes']] +
                   [home / 'final' / value for value in inventory['scopes']] +
                   [home / 'reports' / value for value in inventory['experiments']] +
                   [home / 'results' / value for value in inventory['attempts']] +
                   [home / 'results' / ('staging-' + value) for value in inventory['attempts']] +
                   [home / 'jobs' / value / 'staging' for value in inventory['attempts']])
    files = ([home / 'splits' / (value + '.json') for value in inventory['splits']] +
             [home / 'reports' / (value + '.zip') for value in inventory['experiments']] +
             [home / 'reports' / ('modelarena-report-' + value + '.zip') for value in inventory['experiments']] +
             [home / 'reports' / ('.tmp-modelarena-report-' + value + '.zip') for value in inventory['experiments']] +
             [Path(value) for value in inventory.get('report_files', [])])
    return directories, files


def _discover_report_files(home: Path, inventory: dict) -> list[str]:
    """Identify controlled report ZIPs and extracted members by their manifests."""
    found = set(inventory.get('report_files', []))
    target = set(inventory['experiments'])
    if not target:
        return sorted(found)

    def manifest_for(raw: bytes):
        try:
            manifest = json.loads(raw)
            if isinstance(manifest, dict) and manifest.get('origin') == 'modelarena-report-v1' and manifest.get('experiment_id') in target:
                return manifest
        except (UnicodeError, ValueError):
            pass
        return None

    for root, directories, files in os.walk(home, followlinks=False):
        root_path = Path(root)
        # Dataset and execution stores have their own inventoried paths; do not
        # read holdout partitions while looking for unrecorded report copies.
        private_stores = {'uploads', 'datasets', 'splits', 'final', 'results', 'jobs', 'mlflow-artifacts'}
        directories[:] = [name for name in directories if not (root_path == home and name in private_stores)
                          and not (root_path / name).is_symlink() and not os.path.isjunction(root_path / name)]
        if 'manifest.json' in files:
            manifest_path = root_path / 'manifest.json'
            try:
                if _path_present(manifest_path):
                    with manifest_path.open('rb') as stream:
                        raw = stream.read(1024 * 1024 + 1)
                    manifest = manifest_for(raw) if len(raw) <= 1024 * 1024 else None
                    if manifest is not None:
                        found.add(str(manifest_path.absolute()))
                        for name, digest in manifest.get('artifact_sha256', {}).items():
                            if name not in ('report.html', 'metrics.json', 'curves.json'):
                                continue
                            member = root_path / name
                            if _path_present(member):
                                with member.open('rb') as stream:
                                    actual = hashlib.file_digest(stream, 'sha256').hexdigest()
                                if actual == digest:
                                    found.add(str(member.absolute()))
            except OSError:
                pass
        for name in files:
            path = root_path / name
            if name in ('metadata.sqlite3', 'mlflow.sqlite3') or name.endswith(('-wal', '-shm', '-journal')):
                continue
            try:
                if not _path_present(path) or not stat.S_ISREG(path.lstat().st_mode):
                    continue
                with path.open('rb') as stream:
                    magic = stream.read(4)
                if magic != b'PK\x03\x04':
                    continue
                with zipfile.ZipFile(path) as archive:
                    item = archive.getinfo('manifest.json')
                    if item.file_size <= 1024 * 1024 and manifest_for(archive.read(item)) is not None:
                        found.add(str(path.absolute()))
            except (OSError, KeyError, zipfile.BadZipFile):
                continue
    return sorted(found)


def _delete_details(repository: JobRepository, dataset_id: str, token: str, inventory: dict) -> None:
    delete_trigger = "CREATE TRIGGER audit_no_delete BEFORE DELETE ON audit_events\nBEGIN SELECT RAISE(ABORT, 'audit is append-only'); END"
    update_trigger = "CREATE TRIGGER audit_no_update BEFORE UPDATE ON audit_events\nBEGIN SELECT RAISE(ABORT, 'audit is append-only'); END"
    with _deletion_transaction(repository) as db:
        if not db.execute('SELECT 1 FROM deletion_intents WHERE dataset_id=? AND cleanup_owner=?', (dataset_id, token)).fetchone():
            raise RuntimeError('Deletion ownership lost')
        triggers = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type='trigger' AND name IN ('audit_no_delete','audit_no_update')"))
        if triggers.get('audit_no_delete', '').rstrip(';') != delete_trigger or triggers.get('audit_no_update', '').rstrip(';') != update_trigger:
            raise RuntimeError('Audit protections differ from expected schema')
        db.execute('DROP TRIGGER audit_no_delete')
        entities = inventory['experiments'] + [job['job_id'] for job in inventory['jobs']] + [fin['finalization_id'] for fin in inventory['finalizations']]
        for entity in entities:
            db.execute('DELETE FROM audit_events WHERE entity_id=?', (entity,))
        db.execute(delete_trigger)
        after = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type='trigger' AND name IN ('audit_no_delete','audit_no_update')"))
        if after != triggers:
            raise RuntimeError('Audit protections were not restored')
        for fin in inventory['finalizations']:
            db.execute('DELETE FROM evaluation_authorizations WHERE finalization_id=?', (fin['finalization_id'],))
            db.execute('DELETE FROM finalizations WHERE finalization_id=?', (fin['finalization_id'],))
        for job in inventory['jobs']:
            db.execute('DELETE FROM job_progress WHERE job_id=?', (job['job_id'],))
            if job['attempt_id']:
                db.execute('DELETE FROM worker_processes WHERE attempt_id=?', (job['attempt_id'],))
            db.execute('DELETE FROM candidates WHERE job_id=?', (job['job_id'],))
            db.execute('DELETE FROM jobs WHERE job_id=?', (job['job_id'],))
        for experiment in inventory['experiments']:
            db.execute('DELETE FROM experiments WHERE experiment_id=?', (experiment,))
        for config in inventory['configurations']:
            db.execute('DELETE FROM configurations WHERE configuration_id=?', (config,))
        for split in inventory['splits']:
            db.execute('DELETE FROM splits WHERE split_id=?', (split,))
        for scope in inventory['scopes']:
            db.execute('DELETE FROM scope_lock_markers WHERE scope_id=?', (scope,))
            db.execute('DELETE FROM evaluation_scopes WHERE scope_id=?', (scope,))


def _check_details_absent(db, inventory: dict) -> None:
    for table, column, values in (
        ('configurations', 'configuration_id', inventory['configurations']),
        ('experiments', 'experiment_id', inventory['experiments']),
        ('jobs', 'job_id', [job['job_id'] for job in inventory['jobs']]),
        ('candidates', 'job_id', [job['job_id'] for job in inventory['jobs']]),
        ('job_progress', 'job_id', [job['job_id'] for job in inventory['jobs']]),
        ('worker_processes', 'attempt_id', inventory['attempts']),
        ('splits', 'split_id', inventory['splits']),
        ('evaluation_scopes', 'scope_id', inventory['scopes']),
        ('scope_lock_markers', 'scope_id', inventory['scopes']),
        ('finalizations', 'finalization_id', [fin['finalization_id'] for fin in inventory['finalizations']]),
        ('evaluation_authorizations', 'finalization_id', [fin['finalization_id'] for fin in inventory['finalizations']]),
    ):
        for value in values:
            if db.execute(f'SELECT 1 FROM "{table}" WHERE "{column}"=? LIMIT 1', (value,)).fetchone():
                raise RuntimeError('Detailed application record remains')
    for entity in inventory['experiments'] + [j['job_id'] for j in inventory['jobs']] + [f['finalization_id'] for f in inventory['finalizations']]:
        if db.execute('SELECT 1 FROM audit_events WHERE entity_id=? LIMIT 1', (entity,)).fetchone():
            raise RuntimeError('Target audit record remains')
    for tombstone in inventory['tombstones']:
        saved = db.execute('SELECT version,state FROM scope_tombstones WHERE scope_hmac=?', (tombstone['scope_hmac'],)).fetchone()
        if saved is None or saved[0] != 1 or saved[1] not in ('reserved', 'consumed') or (tombstone['state'] == 'consumed' and saved[1] != 'consumed'):
            raise RuntimeError('Required tombstone is unavailable')


def _checkpoint(db: sqlite3.Connection) -> None:
    if tuple(db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()) != (0, 0, 0):
        raise RuntimeError('SQLite checkpoint incomplete')


def _rollback_journal_clear(path: Path) -> None:
    if _path_present(Path(str(path) + '-journal')):
        raise RuntimeError('SQLite rollback journal requires recovery')


def _scrub_store(path: Path, timeout_ms: int) -> None:
    db = sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=timeout_ms / 1000, isolation_level=None)
    try:
        mode = db.execute('PRAGMA journal_mode').fetchone()[0].lower()
        if mode == 'wal':
            _checkpoint(db)
        elif mode in ('delete', 'truncate', 'persist'):
            _rollback_journal_clear(path)
        else:
            raise RuntimeError('Unsupported SQLite journal mode')
        # SQLite's VACUUM transient database lasts only for the command; a
        # successful return followed by connection close accounts for it.
        db.execute('VACUUM')
        if db.in_transaction:
            raise RuntimeError('SQLite compaction did not finish')
        mode = db.execute('PRAGMA journal_mode').fetchone()[0].lower()
        if mode == 'wal':
            _checkpoint(db)
        elif mode in ('delete', 'truncate', 'persist'):
            _rollback_journal_clear(path)
        else:
            raise RuntimeError('Unsupported SQLite journal mode')
    finally:
        db.close()


def _final_commit(repository: JobRepository, dataset_id: str, token: str, inventory: dict) -> bool:
    """Return whether WAL restoration succeeded after a checked commit."""
    db = sqlite3.connect(repository.path.as_uri() + '?mode=rw', uri=True,
                         timeout=repository.busy_timeout_ms / 1000, isolation_level=None)
    switched = False
    committed = False
    try:
        mode = db.execute('PRAGMA journal_mode').fetchone()[0].lower()
        if mode == 'wal':
            _checkpoint(db)
        elif mode in ('delete', 'truncate', 'persist'):
            _rollback_journal_clear(repository.path)
        else:
            raise RuntimeError('Unsupported SQLite journal mode')
        switched = True
        if db.execute('PRAGMA journal_mode=DELETE').fetchone()[0].lower() != 'delete':
            raise RuntimeError('Rollback journal mode unavailable')
        db.execute('PRAGMA secure_delete=ON')
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA synchronous=FULL')
        if (db.execute('PRAGMA secure_delete').fetchone()[0] != 1 or db.execute('PRAGMA foreign_keys').fetchone()[0] != 1
                or db.execute('PRAGMA synchronous').fetchone()[0] != 2
                or db.execute('PRAGMA journal_mode').fetchone()[0].lower() != 'delete'):
            raise RuntimeError('Final transaction settings unavailable')
        repository._begin(db)
        try:
            row = db.execute('SELECT d.canonical_sha256 FROM deletion_intents i JOIN datasets d ON d.dataset_id=i.dataset_id '
                             'WHERE i.dataset_id=? AND i.cleanup_owner=?', (dataset_id, token)).fetchone()
            if row is None:
                raise RuntimeError('Deletion ownership lost')
            group = {r[0] for r in db.execute('SELECT dataset_id FROM datasets WHERE canonical_sha256=?', (row[0],))}
            if group != set(inventory['datasets']):
                raise RuntimeError('Dataset inventory changed')
            if db.execute('SELECT 1 FROM report_references r JOIN datasets d ON d.dataset_id=r.dataset_id WHERE d.canonical_sha256=?', (row[0],)).fetchone():
                raise RuntimeError('Report reference remains')
            _check_details_absent(db, inventory)
            db.execute('DELETE FROM deletion_intents WHERE dataset_id=? AND cleanup_owner=?', (dataset_id, token))
            for value in inventory['datasets']:
                db.execute('DELETE FROM datasets WHERE dataset_id=?', (value,))
            if db.execute('SELECT 1 FROM datasets WHERE canonical_sha256=?', (row[0],)).fetchone():
                raise RuntimeError('Dataset record remains')
            db.commit()
            committed = True
        except BaseException:
            if db.in_transaction:
                db.rollback()
            raise
    finally:
        restored = False
        if switched:
            try:
                restored = db.execute('PRAGMA journal_mode=WAL').fetchone()[0].lower() == 'wal'
            except Exception:
                pass
        try:
            db.close()
        except Exception:
            if not committed:
                raise
    return restored


def _restore_wal(path: Path, timeout_ms: int) -> None:
    db = sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=timeout_ms / 1000, isolation_level=None)
    try:
        mode = db.execute('PRAGMA journal_mode').fetchone()[0].lower()
        if mode != 'wal' and db.execute('PRAGMA journal_mode=WAL').fetchone()[0].lower() != 'wal':
            raise RuntimeError('WAL restoration unavailable')
    finally:
        db.close()


def _cleanup(repository: JobRepository, dataset_id: str, token: str, inventory: dict) -> tuple[bool, bool]:
    from ml.tracking.mlflow_store import (discover_tracking, preflight_tracking_store,
                                          purge_tracking, verify_tracking_absent)

    _maintenance_ready(repository)
    home = repository.path.parent
    tracking_path = preflight_tracking_store(home, inventory)
    _restore_wal(repository.path, repository.busy_timeout_ms)
    if tracking_path is not None:
        _restore_wal(tracking_path, repository.busy_timeout_ms)
        tracking = discover_tracking(home, tracking_path, inventory)
    else:
        tracking = {'experiments': {}, 'runs': {}}
    inventory['tracking'] = tracking
    inventory['report_files'] = _discover_report_files(home, inventory)
    with _deletion_transaction(repository) as db:
        changed = db.execute('UPDATE deletion_intents SET inventory_json=? WHERE dataset_id=? AND cleanup_owner=?',
                             (json.dumps(inventory, sort_keys=True, separators=(',', ':')), dataset_id, token))
        if changed.rowcount != 1:
            raise RuntimeError('Deletion ownership lost')
    if tracking_path is not None:
        purge_tracking(tracking_path, tracking, _remove_directory)
    directories, files = _paths(home, inventory)
    for path in files:
        _remove_file(path)
    for path in directories:
        _remove_directory(path)
    _delete_details(repository, dataset_id, token, inventory)
    _maintenance_ready(repository)
    if tracking_path is not None:
        _scrub_store(tracking_path, repository.busy_timeout_ms)
    _scrub_store(repository.path, repository.busy_timeout_ms)
    for path in directories + files:
        if _path_present(path):
            raise RuntimeError('Target private path remains')
    if tracking_path is not None:
        verify_tracking_absent(tracking_path, tracking)
    with repository._connection() as db:
        _check_details_absent(db, inventory)
    _maintenance_ready(repository)
    restored = _final_commit(repository, dataset_id, token, inventory)
    return True, restored


def _key(repository: JobRepository, *, create: bool) -> bytes | None:
    path = repository.path.parent / "scope-tombstone.key"
    if not path.exists() and not path.is_symlink():
        with repository._connection() as db:
            existing = db.execute("SELECT 1 FROM scope_tombstones LIMIT 1").fetchone()
        if existing:
            raise RuntimeError("Scope protection key is unavailable")
        if not create:
            return None
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "wb") as stream:
                stream.write(secrets.token_bytes(32))
                stream.flush()
                os.fsync(stream.fileno())
    if path.is_symlink() or path.resolve() != path.absolute():
        raise RuntimeError("Scope protection key is unsafe")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise RuntimeError("Scope protection key is unsafe")
        key = stream.read(33)
    if len(key) != 32:
        raise RuntimeError("Scope protection key is invalid")
    return key


def _scope_hmac(key: bytes, canonical_sha256: str, target: str, task: str) -> str:
    if (len(canonical_sha256) != 64 or any(c not in "0123456789abcdef" for c in canonical_sha256)
            or not isinstance(target, str) or not target or task not in ("regression", "binary_classification")):
        raise ValueError("Invalid scope identity")
    encoded = json.dumps(["modelarena-scope-v1", canonical_sha256, target, task],
                         ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hmac.new(key, encoded, hashlib.sha256).hexdigest()


def find_tombstone(repository: JobRepository, canonical_sha256: str, target: str, task: str, *, db=None) -> str | None:
    """Look up a deleted scope without storing its dataset or target identity."""
    key = _key(repository, create=False)
    if key is None:
        return None
    digest = _scope_hmac(key, canonical_sha256, target, task)
    if db is not None:
        row = db.execute("SELECT state FROM scope_tombstones WHERE scope_hmac=? AND version=1", (digest,)).fetchone()
        return None if row is None else row[0]
    with repository._connection() as db:
        row = db.execute("SELECT state FROM scope_tombstones WHERE scope_hmac=? AND version=1", (digest,)).fetchone()
    return None if row is None else row[0]


def _save_tombstones(repository: JobRepository, db, canonical_sha256: str) -> None:
    scopes = list(db.execute("SELECT s.canonical_sha256,s.target,s.task,m.state FROM evaluation_scopes s "
                             "JOIN scope_lock_markers m ON m.scope_id=s.scope_id WHERE s.canonical_sha256=?",
                             (canonical_sha256,)))
    if not scopes:
        return
    key = _key(repository, create=True)
    assert key is not None
    for scope in scopes:
        digest = _scope_hmac(key, scope[0], scope[1], scope[2])
        db.execute("INSERT INTO scope_tombstones(scope_hmac,version,state) VALUES(?,1,?) "
                   "ON CONFLICT(scope_hmac) DO UPDATE SET state=CASE WHEN state='consumed' OR excluded.state='consumed' "
                   "THEN 'consumed' ELSE 'reserved' END", (digest, scope[3]))


def _remove_file(path: Path) -> None:
    if _path_present(path):
        if not stat.S_ISREG(path.lstat().st_mode):
            raise OSError("Unsafe private file")
        path.unlink()
    if _path_present(path):
        raise OSError("Private file remains")


def _path_present(path: Path) -> bool:
    path = path.absolute()
    present = True
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            if part == path:
                present = False
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400):
            raise OSError("Unsafe private path")
    if present and path.resolve() != path:
        raise OSError("Unsafe private path")
    return present


def _remove_directory(path: Path) -> None:
    if not _path_present(path):
        return
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise OSError("Unsafe private directory")
    def fail(error):
        raise error
    for root, directories, files in os.walk(path, followlinks=False, onerror=fail):
        for name in directories + files:
            child = Path(root) / name
            _path_present(child)
    shutil.rmtree(path)
    if _path_present(path):
        raise OSError("Private directory remains")


def deletion_disclosure(repository: JobRepository, dataset_id: str) -> dict:
    with repository._connection() as db:
        row = db.execute("SELECT canonical_sha256 FROM datasets WHERE dataset_id=?", (dataset_id,)).fetchone()
        if row is None:
            raise NotFoundError("Dataset not found")
        experiments = db.execute("SELECT count(*) FROM experiments e JOIN configurations c "
                                 "ON e.configuration_id=c.configuration_id JOIN datasets d ON d.dataset_id=c.dataset_id "
                                 "WHERE d.canonical_sha256=?", (row[0],)).fetchone()[0]
        active = db.execute("SELECT count(*) FROM jobs j JOIN experiments e ON e.experiment_id=j.experiment_id "
                            "JOIN configurations c ON c.configuration_id=e.configuration_id JOIN datasets d ON d.dataset_id=c.dataset_id "
                            "WHERE d.canonical_sha256=? AND j.state IN ('queued','running')", (row[0],)).fetchone()[0]
        pending = db.execute("SELECT 1 FROM deletion_intents i JOIN datasets d ON d.dataset_id=i.dataset_id "
                             "WHERE d.canonical_sha256=?", (row[0],)).fetchone() is not None
    return {"dataset_id": dataset_id, "linked_experiments": experiments, "active_jobs": active,
            "deletion_pending": pending, "confirmed_deletion_supported": True,
            "disclosure": ("Deletion covers all canonically equivalent uploads and their attributable partitions, "
                           "results, reports, tracking artifacts and detailed metadata. Active jobs or reports block it. "
                           "Reserved or consumed scopes retain a keyed lock; unreserved scopes do not. "
                           "Backups and user downloads are excluded. Maintenance requires quiescent writers.")}


def request_deletion(repository: JobRepository, dataset_id: str) -> dict:
    """Persist an intent atomically with active-job checks before removing files."""
    try:
        if str(UUID(dataset_id)) != dataset_id:
            raise ValueError
    except ValueError:
        raise NotFoundError("Dataset not found") from None
    requested_id = dataset_id
    with _deletion_transaction(repository) as db:
        row = db.execute("SELECT canonical_sha256 FROM datasets WHERE dataset_id=?", (dataset_id,)).fetchone()
        if row is None:
            raise NotFoundError("Dataset not found")
        active = db.execute("SELECT 1 FROM jobs j JOIN experiments e ON e.experiment_id=j.experiment_id "
                            "JOIN configurations c ON c.configuration_id=e.configuration_id "
                            "JOIN datasets d ON d.dataset_id=c.dataset_id "
                            "WHERE d.canonical_sha256=? AND j.state IN ('queued','running') LIMIT 1", (row[0],)).fetchone()
        if active:
            raise ConflictError("Dataset has active jobs")
        references = list(db.execute(
            "SELECT r.reference_id,r.pid,r.process_created FROM report_references r "
            "JOIN datasets d ON d.dataset_id=r.dataset_id WHERE d.canonical_sha256=?", (row[0],)))
        for reference in references:
            if process_liveness(reference["pid"], reference["process_created"]) != "dead":
                raise ConflictError("Dataset has active reports")
            db.execute("DELETE FROM report_references WHERE reference_id=? AND pid=? AND process_created=?",
                       (reference["reference_id"], reference["pid"], reference["process_created"]))
        existing = db.execute("SELECT i.dataset_id,i.inventory_json FROM deletion_intents i "
                              "JOIN datasets d ON d.dataset_id=i.dataset_id WHERE d.canonical_sha256=?", (row[0],)).fetchone()
        _save_tombstones(repository, db, row[0])
        if existing is None:
            inventory = _inventory(repository, db, row[0])
            db.execute("INSERT INTO deletion_intents(dataset_id,created_at,inventory_json) VALUES(?,?,?)",
                       (dataset_id, _now(), json.dumps(inventory, sort_keys=True, separators=(',', ':'))))
        else:
            dataset_id = existing['dataset_id']
            if existing['inventory_json'] is None:
                inventory = _inventory(repository, db, row[0])
                db.execute("UPDATE deletion_intents SET inventory_json=? WHERE dataset_id=?",
                           (json.dumps(inventory, sort_keys=True, separators=(',', ':')), dataset_id))
    token = None
    failed = False
    try:
        claim = _claim_cleanup(repository, dataset_id)
        if claim is not None:
            token, inventory = claim
            _, restored = _cleanup(repository, dataset_id, token, inventory)
            disclosure = 'Deletion completed. Backups and user downloads are outside this deletion.'
            if not restored:
                disclosure += ' SQLite WAL restoration failed; operator recovery may be needed.'
            return {"dataset_id": requested_id, "state": "deleted", "file_cleanup_failed": False,
                    "disclosure": disclosure}
    except Exception as error:
        failed = isinstance(error, OSError)
        with repository._connection() as db:
            if db.execute('SELECT 1 FROM deletion_intents WHERE dataset_id=?', (dataset_id,)).fetchone() is None:
                raise
    finally:
        if token is not None:
            try:
                _release_cleanup(repository, dataset_id, token)
            except Exception:
                # An unreleased durable claim safely prevents overlapping cleanup.
                pass
    with repository._connection() as db:
        if db.execute('SELECT 1 FROM deletion_intents WHERE dataset_id=?', (dataset_id,)).fetchone() is None:
            raise RuntimeError('Deletion state is unavailable')
    return {"dataset_id": requested_id, "state": "deletion_pending", "file_cleanup_failed": failed,
            "disclosure": "Deletion is pending; retry after cleanup and quiescent maintenance are available."}
