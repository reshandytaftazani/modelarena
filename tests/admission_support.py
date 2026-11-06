"""Non-training P2 fixtures. All paths originate in pytest's temporary root."""
from dataclasses import dataclass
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


def independent_durable_observation(root):
    """Read fixture records directly while work is active, without admission parsing."""
    root = Path(root)
    manifest = json.loads((root / "authority.json").read_bytes())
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
        assert slot["phase"] == "RUNNING"
        assert len(records) == 2 * (authority["seq"] + 1)
        assert witness_head == previous and records[-2]["state_hash"] == state_hash
        assert records[-1]["kind"] == "COMMIT" and records[-1]["seq"] == authority["seq"]
        child = json.loads(db.execute("SELECT data FROM children WHERE reservation=? AND ordinal=?", (slot["reservation"], slot["ordinal"])).fetchone()[0])
        if child["mode"] == "process":
            assert child["identity"]["pid"] == os.getpid() and child["phase"] == "consumed"
            homes = [json.loads(row[0]) for row in db.execute("SELECT data FROM homes")]
            home = next(record for record in homes if record["id"] == slot["home"])
            with sqlite3.connect(Path(home["database"]).as_uri() + "?mode=ro", uri=True) as local:
                row = local.execute("SELECT identity,attempt,checkpoint,checkpoint_sha256 FROM admission_children WHERE reservation=? AND ordinal=?", (slot["reservation"], slot["ordinal"])).fetchone()
                assert row and json.loads(row[0]) == child["identity"] and row[1] == child["attempt"]
                if row[2] is not None:
                    data = Path(row[2]).read_bytes()
                    assert hashlib.sha256(data).hexdigest() == row[3]
                    trial = json.loads(data)["active_trial"]
                    assert trial["host_reservation"] == slot["reservation"] and trial["child_ordinal"] == slot["ordinal"]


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
