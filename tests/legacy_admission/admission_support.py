"""Non-training P2 fixtures. All paths originate in pytest's temporary root."""
from dataclasses import dataclass
from contextlib import contextmanager
import json
import hashlib
import os
from pathlib import Path
import sqlite3
import struct
import sys
import time

from apps.api.workers.admission import Admission, TestAuthority, digest
from apps.api.workers.admission_context import ExecutionContext, fresh_fixture


def context(tmp_path, role="initial", home="home-0"):
    authority = fresh_fixture(tmp_path / "fixture")
    return ExecutionContext(Admission.for_test(authority), home).acquire(role)


def no_ml():
    assert not {"numpy", "sklearn", "torch", "mlflow"}.intersection(sys.modules)


@contextmanager
def observer_mutex(name, sid):
    """Use only the OS lock adapter, never Admission's reader or validator."""
    from apps.api.workers.admission_windows import WindowsMutex
    mutex = WindowsMutex(name, sid)
    try:
        with mutex:
            assert not mutex.abandoned
            yield
    finally:
        mutex.close()


def independent_durable_observation(root, *, phase="RUNNING", worker_pid=None):
    """Parse committed fixture bytes independently under a consistent read interval."""
    root = Path(root)
    manifest = json.loads((root / "authority.json").read_bytes())
    with observer_mutex(manifest["mutex"], manifest["sid"]):
        return _read_durable_records(root, manifest, phase, worker_pid)


def _read_durable_records(root, manifest, phase, worker_pid):
    previous = hashlib.sha256(bytes.fromhex(manifest["seed"])).hexdigest()
    records = []
    with (root / "witness" / "transitions.log").open("rb") as stream:
        while prefix := stream.read(4):
            assert len(prefix) == 4
            length = struct.unpack(">I", prefix)[0]
            raw = stream.read(length)
            assert len(raw) == length and 0 < length <= 65536
            item = json.loads(raw)
            body = json.dumps(item["body"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
            assert item["body"]["previous"] == previous
            assert hashlib.sha256(body).hexdigest() == item["hash"]
            previous = item["hash"]
            records.append(item["body"]["record"])
    with sqlite3.connect((root / "state" / "host.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
        authority_raw, state_hash, witness_head = db.execute("SELECT data,state_hash,witness_head FROM authority").fetchone()
        authority = json.loads(authority_raw)
        slot = json.loads(db.execute("SELECT data FROM slot").fetchone()[0])
        assert slot["phase"] == phase
        assert len(records) == 2 * (authority["seq"] + 1)
        assert witness_head == previous and records[-2]["state_hash"] == state_hash
        assert records[-1]["kind"] == "COMMIT" and records[-1]["seq"] == authority["seq"]
        tables = {name: [json.loads(row[0]) for row in db.execute(f"SELECT data FROM {name} ORDER BY {order}")]
                  for name, order in (("homes", "id"), ("children", "reservation,ordinal"), ("operations", "id"))}
        encoded = json.dumps(dict(authority=authority, slot=slot, **tables), sort_keys=True,
                             separators=(",", ":"), ensure_ascii=False).encode()
        assert hashlib.sha256(encoded).hexdigest() == state_hash
        child = next((row for row in tables["children"] if row["reservation"] == slot["reservation"] and row["ordinal"] == slot["ordinal"]), None)
        observation = dict(seq=authority["seq"], phase=phase, reservation=slot["reservation"],
                           generation=slot["generation"], ordinal=slot["ordinal"], witness_head=previous,
                           observed_ns=time.monotonic_ns(), child=child)
        if phase == "SPAWN_INTENT" or child["mode"] == "process":
            if child is not None:
                assert child["identity"]["pid"] == (os.getpid() if worker_pid is None else worker_pid)
                assert child["phase"] == "consumed" and child["consumed_seq"] == child["issued_seq"] + 1
                assert child["consumed_seq"] <= authority["seq"]
            homes = tables["homes"]
            home = next(record for record in homes if record["id"] == slot["home"])
            with sqlite3.connect(Path(home["database"]).as_uri() + "?mode=ro", uri=True) as local:
                row = local.execute("SELECT identity,attempt,checkpoint,checkpoint_sha256 FROM admission_children WHERE reservation=? AND ordinal=?", (slot["reservation"], slot["ordinal"])).fetchone()
                assert row
                identity = json.loads(row[0])
                assert identity["pid"] == (os.getpid() if worker_pid is None else worker_pid)
                assert row[1] == slot["local"]["attempt"]
                if child is not None:
                    assert identity == child["identity"] and row[1] == child["attempt"]
                observation.update(identity=identity, attempt=row[1], checkpoint_sha256=row[3])
                if slot["role"] == "supervisor":
                    binding = local.execute("SELECT reservation,generation,attempt,operation FROM admission_jobs WHERE job=?", (slot["local"]["job"],)).fetchone()
                    assert binding[:3] == (slot["reservation"], slot["generation"], row[1])
                    assert any(op["id"] == binding[3] and op["kind"] == "claim_next" and op["status"] == "finished" for op in tables["operations"])
                    job = local.execute("SELECT state,attempt_id,owner_token,owner_generation FROM jobs WHERE job_id=?", (slot["local"]["job"],)).fetchone()
                    lease = local.execute("SELECT owner_token,generation,active_job_id FROM worker_lease").fetchone()
                    assert job[0:2] == ("running", row[1]) and job[2:] == lease[:2]
                    assert lease[2] == slot["local"]["job"]
                if row[2] is not None:
                    data = Path(row[2]).read_bytes()
                    checksum = hashlib.sha256(data).hexdigest()
                    trial = json.loads(data)["active_trial"]
                    expected = dict(host_reservation=slot["reservation"], host_generation=slot["generation"],
                                    child_ordinal=slot["ordinal"], child_exact_identity=identity)
                    assert {key: trial[key] for key in expected} == expected
                    if phase == "SPAWN_INTENT":
                        assert checksum == row[3] and trial["status"] == "awaiting_permit"
                    else:
                        # The running monitor legitimately replaces this file.
                        # Compare immutable identity now; the temporal test also
                        # verifies the exact digest before GO.
                        assert trial["status"] in ("awaiting_permit", "running")
                    observation["current_checkpoint_sha256"] = checksum
        return observation


def seed_job(repository, kind="cv"):
    """Minimal genuine foreign-key graph; no preprocessing or dataset loading."""
    with repository._transaction() as db:
        db.execute("INSERT INTO datasets VALUES('d',?,?,1,1,2,2,'fixture')", (digest("raw"), digest("canonical")))
        db.execute("INSERT INTO evaluation_scopes VALUES('scope',?,'target','regression',?,'fixture')", (digest("canonical"), digest("partition")))
        db.execute("INSERT INTO splits VALUES('split','scope',?,'{}','fixture')", (digest("split"),))
        db.execute("INSERT INTO configurations VALUES('config','d','scope','split',?,'{}','{}','fixture')", (digest("config"),))
        db.execute("INSERT INTO experiments VALUES('exp','config','{}',?,'rmse','minimize',10,'fixture')", (digest("run"),))
    job = repository.enqueue_cv("exp", "fixture-job")
    if kind == "finalization":
        with repository._transaction() as db:
            db.execute("UPDATE jobs SET kind='finalization' WHERE job_id=?", (job.job_id,))
    return repository.get_job(job.job_id)


@dataclass
class Marker:
    path: str
    authority: str
    checkpoint: str | None = None
    pause: float = 0.02

    def __call__(self):
        # Independent process reads the committed DB and witness at work time.
        independent_durable_observation(self.authority)
        gate = Admission.for_test(TestAuthority.open(Path(self.authority)))
        assert gate.inspect_authority().phase.value == "RUNNING"
        if self.checkpoint:
            active = json.loads(Path(self.checkpoint).read_bytes())["active_trial"]
            assert active["child_exact_identity"]["pid"] == os.getpid()
        no_ml()
        with Path(self.path).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(["ENTER", os.getpid(), time.monotonic_ns()]) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            time.sleep(self.pause)
            handle.write(json.dumps(["EXIT", os.getpid(), time.monotonic_ns()]) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


@dataclass
class TemporalMarker:
    path: str
    authority: str
    channel: object

    def __call__(self):
        entered = independent_durable_observation(self.authority)
        self.channel.send(entered)
        assert self.channel.poll(5) and self.channel.recv() == "OBSERVED"
        exited = independent_durable_observation(self.authority)
        Path(self.path).write_text(json.dumps([entered, exited]), encoding="utf-8")
        no_ml()


def tracking_noop(repository):
    no_ml()


def observe_unpickle(root, path):
    assert Admission.for_test(TestAuthority.open(Path(root))).inspect_authority().phase.value == "RUNNING"
    no_ml()
    assert os.environ.get("OMP_NUM_THREADS") == "1"
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert os.environ.get(variable) == "4"
    Path(path).write_text("input decoded after GO", encoding="utf-8")
    return None


@dataclass
class InputSentinel:
    root: str
    path: str
    def __reduce__(self):
        return observe_unpickle, (self.root, self.path)


def install_numerical_import_cutoff(root, path, prepared):
    """Stop at the first numerical import; never execute the imported stack."""
    import argparse
    import builtins
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"numpy", "sklearn", "torch", "mlflow", "threadpoolctl"}:
            observed = independent_durable_observation(root)
            no_ml()
            assert os.environ["OMP_NUM_THREADS"] == "1"
            for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                        "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
                assert os.environ[key] == "4"
            Path(path).write_text(json.dumps(dict(module=name, observed=observed)), encoding="utf-8")
            raise RuntimeError("non-training numerical import cutoff")
        return original(name, *args, **kwargs)
    builtins.__import__ = guarded
    if prepared:
        observe_unpickle(root, str(path) + ".decoded")
        return None
    return argparse.Namespace(threads=[4])


@dataclass
class NumericalImportSentinel:
    root: str
    path: str
    prepared: bool
    def __reduce__(self):
        return install_numerical_import_cutoff, (self.root, self.path, self.prepared)


def seed_finalization(repository, *, post_start=False):
    with repository._connection() as db:
        exists = db.execute("SELECT 1 FROM experiments").fetchone()
    if exists:
        job = repository.enqueue_cv("exp", "finalization-job")
        with repository._transaction() as db:
            db.execute("UPDATE jobs SET kind='finalization' WHERE job_id=?", (job.job_id,))
    else:
        job = seed_job(repository, "finalization")
    with repository._transaction() as db:
        db.execute("INSERT INTO candidates(candidate_id,experiment_id,job_id,attempt_id,family,status,config_sha256) VALUES('candidate','exp',?,'cv-attempt','ridge','completed',?)", (job.job_id, digest("candidate-config")))
        db.execute("INSERT INTO finalizations(finalization_id,scope_id,experiment_id,candidate_id,candidate_digest,state,refit_job_id,evaluation_started_at,created_at,updated_at) VALUES('fin','scope','exp','candidate',?,?,?,?,'fixture','fixture')",
            (digest("candidate"), "evaluating" if post_start else "refitting", job.job_id, "fixture-start" if post_start else None))
        db.execute("INSERT INTO scope_lock_markers VALUES('scope',?)", ("consumed" if post_start else "reserved",))
    return job


def input_noop(repository, job):
    no_ml()


def cancel_after_start(repository, job):
    with repository._transaction() as db:
        db.execute("UPDATE jobs SET cancel_requested=1 WHERE job_id=?", (job.job_id,))
    no_ml()


def drive(ctx, role, marker):
    from scripts import benchmark as b
    if role in ("cv", "finalization"):
        from apps.api.workers.supervisor import WorkerSupervisor
        worker = WorkerSupervisor(ctx.repository, workload="finalization" if role == "finalization" else "probe",
            admission_context=ctx, reconcile_tracking=tracking_noop, prepare_input=input_noop,
            execution_body=marker, options={} if role == "finalization" else {"report_pools": False})
        worker.run_once()
    else:
        ctx.prepare_self()
        if role == "full":
            b.serial_collector_driver(ctx, [marker])
        else:
            call = b.run_initial_probe if role == "initial" else b.run_seed_study
            call(None, ctx.lock.parent, admission_context=ctx, work_body=marker)
        ctx.release()


def setup_role(authority, home, role):
    ctx = ExecutionContext(Admission.for_test(authority), home)
    if role in ("cv", "finalization"):
        with ctx.repository._connection() as db:
            exists = db.execute("SELECT 1 FROM jobs WHERE kind=? AND state='queued'", ("cv" if role == "cv" else "finalization",)).fetchone()
            experiment = db.execute("SELECT 1 FROM experiments").fetchone()
        if not exists:
            if role == "cv":
                if experiment:
                    ctx.repository.enqueue_cv("exp", "cv-job")
                else:
                    seed_job(ctx.repository)
            else:
                seed_finalization(ctx.repository)
    return ctx


def state(gate):
    with gate._locked(readonly=True) as (_, value, _, _):
        return value


def finish(process):
    process.join(5)
    if process.is_alive():
        # The native handle belongs to this test, never an arbitrary stored PID.
        process.terminate()
        process.join(3)
    assert not process.is_alive()
