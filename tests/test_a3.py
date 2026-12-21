"""Lease exclusion, fail-closed publication and process-death recovery."""

import os
import subprocess
import sys
import time
from uuid import uuid4

import psutil
import pytest

from sdk.jobs import IDLE, INTERACTIVE, GpuLease, Manager, append, history, identity
from sdk.policy_package import canonical

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows GPU supervisor")


def wait_for(fn):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if value := fn():
            return value
        time.sleep(0.03)
    raise TimeoutError("worker startup")


def test_single_owner(tmp_path):
    lock = tmp_path / "lease"
    a = Manager(tmp_path, lock=lock)
    b = Manager(tmp_path, lock=lock)
    try:
        a.interactive(True)
        with pytest.raises(RuntimeError, match="reserved"):
            b.start("collect")
        with pytest.raises(RuntimeError, match="handoff"):
            a.start(
                "collect",
                unload=lambda: {"renderer_closed": False, "policy_unloaded": True},
            )
        assert a.lease.state == INTERACTIVE and not (tmp_path / "jobs").exists()
        a.interactive(False)
        b.interactive(True)
        assert b.lease.state == INTERACTIVE
    finally:
        a.close()
        b.close()


def test_pid_reuse_and_live_owner(tmp_path):
    f = tmp_path / "lease"
    ref = identity(os.getpid())
    f.write_bytes(b" " + canonical({"owner": ref}))
    lease = GpuLease(f)
    with pytest.raises(RuntimeError, match="still alive"):
        lease.acquire()
    ref[1] -= 1
    f.write_bytes(b" " + canonical({"owner": ref}))
    lease.acquire()
    lease.release()


@pytest.mark.parametrize("case", ["exit", "missing", "corrupt", "deadline", "cancel"])
def test_no_partial_registration(tmp_path, case):
    m = Manager(tmp_path, lock=tmp_path / "lock")
    command = {
        "exit": "raise SystemExit(2)",
        "missing": "pass",
        "corrupt": """from pathlib import Path
import sys
j=Path(sys.argv[1])
s=j/'staging'
(s/'complete.json').write_text('{}')
d=s/'datasets'/j.name
d.mkdir(parents=True)
(d/'manifest.json').write_text('{}')
(d/'extra').touch()""",
        "deadline": "import time;time.sleep(60)",
        "cancel": "import time;time.sleep(60)",
    }[case]
    m._command = lambda j: [sys.executable, "-c", command, str(j)]
    try:
        job = m.start("collect", grace=0.15, timeout=0.3 if case == "deadline" else 30)
        if case == "cancel":
            with pytest.raises(RuntimeError):
                m.start("collect")
            assert m.cancel()
        assert m.finish() == ("CANCELLED" if case == "cancel" else "FAILED")
        rows = history(job)
        assert not (tmp_path / "datasets").exists()
        assert (job / "quarantine").is_dir() and m.lease.state == IDLE
        if case in ("cancel", "deadline"):
            assert any(r.get("forced") and r["active"] == 0 for r in rows)
        if case == "corrupt":
            assert "dataset integrity" in rows[-1]["error"]
    finally:
        m.close()


def test_actual_supervisor_crash(tmp_path):
    code = """from pathlib import Path
import os,sys,time
from sdk.jobs import Manager,history
root=Path(sys.argv[1])
m=Manager(root,lock=root/'lock')
m._command=lambda j:[sys.executable,'-c','import time;time.sleep(60)']
j=m.start('collect')
while history(j)[-1]['event']!='RUNNING':time.sleep(.05)
(j/'staging'/'partial').touch()
while not (root/'crash').exists():time.sleep(.05)
os._exit(9)"""
    p = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)])
    try:
        path = wait_for(lambda: next(tmp_path.glob("jobs/*/staging/partial"), None))
        job = path.parents[1]
        ref = history(job)[-1]["worker"]
        worker = psutil.Process(ref[0])
        assert worker.is_running()
        contender = Manager(tmp_path, lock=tmp_path / "lock")
        try:
            with pytest.raises(RuntimeError, match="reserved"):
                contender.start("collect")
        finally:
            contender.close()
        (tmp_path / "crash").touch()
        assert p.wait(10) == 9
        wait_for(lambda: not worker.is_running())
        with (job / "events.jsonl").open("ab") as stream:
            stream.write(b'{"event":')
        m = Manager(tmp_path, lock=tmp_path / "lock")
        try:
            assert [r["event"] for r in history(job) if r["event"] != "VRAM"] == [
                "STARTING",
                "RUNNING",
                "INTERRUPTED",
            ]
            assert (job / "quarantine" / "partial").exists()
            m.interactive(True)
            print("crash", p.pid, "worker", worker.pid, "reclaimed", m.lease.state)
        finally:
            m.close()
    finally:
        (tmp_path / "crash").touch()
        p.wait(10)


def test_recovery_is_idempotent(tmp_path):
    job = tmp_path / "jobs" / uuid4().hex
    (job / "staging").mkdir(parents=True)
    append(job, "RUNNING", worker=[os.getpid(), 0.0])
    for _ in range(2):
        Manager(tmp_path, lock=tmp_path / "lock").close()
    assert [r["event"] for r in history(job)] == ["RUNNING", "INTERRUPTED"]


def test_committed_source_required(tmp_path):
    key = uuid4().hex
    job = tmp_path / "jobs" / key
    dataset = tmp_path / "datasets" / key
    dataset.mkdir(parents=True)
    (dataset / "manifest.json").write_bytes(b"{}")
    m = Manager(tmp_path, lock=tmp_path / "lock")
    try:
        with pytest.raises(ValueError, match="uncommitted"):
            m.start("train", dataset=key)
        job.mkdir(parents=True)
        append(job, "COMMITTING", kind="collect", fingerprint="0" * 64)
        append(job, "SUCCEEDED")
        with pytest.raises(ValueError, match="source dataset changed"):
            m.start("train", dataset=key)
        assert not m.future and m.lease.state == IDLE
    finally:
        m.close()


def test_post_rename_restart(tmp_path):
    from shutil import copytree

    from sdk.jobs import verify_dataset
    from sdk.policy_package import Registry

    sources = Registry().root.parent / "datasets"
    path = next((d for d in sources.glob("*") if (d / "manifest.json").exists()), None)
    if path is None:
        pytest.skip("requires A3 demonstration")
    key = uuid4().hex
    job = tmp_path / "jobs" / key
    job.mkdir(parents=True)
    source = tmp_path / "datasets" / key
    copytree(path, source)
    append(job, "COMMITTING", kind="collect", fingerprint=verify_dataset(path))
    m = Manager(tmp_path, lock=tmp_path / "lock")
    try:
        assert m.dataset == key
        assert (
            history(job)[-1]["recovered"] and history(job)[-1]["event"] == "SUCCEEDED"
        )
    finally:
        m.close()
