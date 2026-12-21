"""Local single-GPU supervisor for fixed Studio workloads."""

import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import psutil

from core.ipc import ROOT
from sdk.gpu_monitor import Monitor
from sdk.policy_package import Registry, canonical, digest, regular, require, validate
from sdk.win_job import ProcessTree

IDLE = "IDLE"
INTERACTIVE = "INTERACTIVE_POLICY"
LEASE = "GPU_JOB_LEASE"
TERMINAL = {"SUCCEEDED", "CANCELLED", "FAILED", "INTERRUPTED"}
N_UPDATES = 40
SEEDS = [1000, 1001]


def identity(pid):
    return [pid, psutil.Process(pid).create_time()]


def alive(ref):
    if not ref:
        return False
    try:
        return identity(ref[0]) == ref
    except psutil.NoSuchProcess:
        return False


class GpuLease:
    """The byte-range lock is authoritative. PID and creation time detect reuse."""

    def __init__(self, path=None):
        self.path = (
            path
            or Path(os.environ.get("LOCALAPPDATA", Path.home())) / "WorldLab/gpu0.lock"
        )
        self.file = None
        self.state = IDLE

    def acquire(self):
        import msvcrt

        if self.file:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        f = open(self.path, "a+b", buffering=0)  # noqa: SIM115 - held until release()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as e:
            f.close()
            raise RuntimeError("GPU 0 is reserved by another Studio session") from e
        try:
            f.seek(1)
            raw = f.read()
            if raw:
                try:
                    meta = json.loads(raw)
                except ValueError:
                    meta = {}  # Incomplete owner write. The OS lock has already been acquired.
                if alive(meta.get("owner")) or alive(meta.get("worker")):
                    raise RuntimeError("previous GPU process still alive")
            self.file = f
            self.set(IDLE)
        except BaseException:
            f.close()
            self.file = None
            raise

    def set(self, state, worker=None):
        if not self.file or state not in (IDLE, INTERACTIVE, LEASE):
            raise RuntimeError("GPU lock missing")
        self.file.truncate(1)
        self.file.write(
            canonical(
                {"owner": identity(os.getpid()), "state": state, "worker": worker}
            )
        )
        os.fsync(self.file.fileno())
        self.state = state

    def release(self):
        if self.file:
            self.file.truncate(1)
            self.file.close()
            self.file = None
        self.state = IDLE


def append(job, event, **fields):
    with (job / "events.jsonl").open("ab") as log:
        log.write(canonical(dict(event=event, time_ns=time.time_ns(), **fields)))
        log.flush()
        os.fsync(log.fileno())


def history(job):
    filename = job / "events.jsonl"
    events = []
    if filename.exists():
        for line in filename.read_bytes().splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue  # Incomplete trailing write after a crash.
    return events


def quarantine(job):
    stage = job / "staging"
    if stage.exists():
        stage.rename(job / "quarantine")


def artifact(spec):
    run = spec["id"]
    require(bool(re.fullmatch("[0-9a-f]{32}", run)), "job id")
    if spec["kind"] == "reinforce":
        return Path("experiments") / run
    if spec["kind"] == "collect":
        return Path("datasets") / run
    require(spec["kind"] == "train", "unknown worker")
    return Path("models") / ("smoke-" + run) / "1.0.0"


def verify_dataset(path):
    from experiments.vision_collect import episodes, verify
    from sdk.episode_io import inventory

    require(
        regular(path) and all(regular(p) for p in path.rglob("*")), "linked dataset"
    )
    raw = (path / "manifest.json").read_bytes()
    require(canonical(inventory(path)) == raw, "dataset integrity")
    profile = json.loads((path / "profile.json").read_bytes())
    seeds = [verify(profile, data) for _, data in episodes(path)]
    require(sorted(seeds) == SEEDS, "unexpected cohort")
    return digest(raw)


def verified(path, kind):
    if kind == "reinforce":
        from sdk.reinforcement import verify_loop

        return verify_loop(path)
    return verify_dataset(path) if kind == "collect" else validate(path)[1]


def recover(root):
    """Run under the GPU lock. Never promote abandoned staging."""
    for job in (root / "jobs").glob("*"):
        if (
            not job.is_dir()
            or not regular(job)
            or not re.fullmatch("[0-9a-f]{32}", job.name)
        ):
            continue
        rows = history(job)
        last = rows[-1] if rows else {}
        if last.get("event") in TERMINAL:
            continue
        if any(alive(row.get(k)) for row in rows for k in ("owner", "worker")):
            raise RuntimeError("unresolved live GPU job")
        log = job / "events.jsonl"
        if log.exists() and not log.read_bytes().endswith(b"\n"):
            with log.open("ab") as stream:
                stream.write(b"\n")
        if last.get("event") == "COMMITTING":
            dest = root / artifact({"id": job.name, "kind": last["kind"]})
            if dest.exists() and verified(dest, last["kind"]) == last["fingerprint"]:
                append(job, "SUCCEEDED", recovered=True)
                continue
        quarantine(job)
        append(job, "INTERRUPTED")


class Manager:
    def __init__(self, workspace=None, *, lock=None):
        self.root = Registry(workspace).root.parent.resolve()
        self.lease = GpuLease(lock)
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="GPU supervisor"
        )
        self.future = None
        self.guard = threading.Lock()
        self.transition = threading.RLock()
        self.job = None
        self.message = ""
        self.accepting = False
        self.dataset = None
        if os.name == "nt":
            try:
                self.lease.acquire()
            except RuntimeError:
                return  # Another live Studio owns the GPU. No recovery under it.
            try:
                recover(self.root)
                for path in sorted(
                    (self.root / "datasets").glob("*"),
                    key=lambda f: f.stat().st_mtime_ns,
                    reverse=True,
                ):
                    if re.fullmatch("[0-9a-f]{32}", path.name):
                        rows = history(self.root / "jobs" / path.name)
                        if rows and rows[-1]["event"] == "SUCCEEDED":
                            self.dataset = path.name
                            break
            finally:
                self.lease.release()

    def interactive(self, enabled):
        with self.transition:
            return self._interactive(enabled)

    def _interactive(self, enabled):
        if self.future:
            raise RuntimeError("GPU job in progress")
        if os.name != "nt":
            return
        if enabled:
            self.lease.acquire()
            self.lease.set(INTERACTIVE)
        else:
            self.lease.release()

    def start(
        self,
        kind,
        *,
        unload=None,
        dataset=None,
        grace=6,
        timeout=None,
        options=None,
        resume_id=None,
    ):
        with self.transition:
            limit = 14400 if kind == "reinforce" else 240
            return self._start(
                kind,
                unload,
                dataset,
                grace,
                limit if timeout is None else timeout,
                options,
                resume_id,
            )

    def _start(self, kind, unload, dataset, grace, timeout, options, resume_id):
        if self.future or kind not in ("collect", "train", "reinforce"):
            raise RuntimeError("invalid or overlapping GPU job")
        if os.name != "nt":
            raise RuntimeError("Windows Job Objects required")
        dataset = dataset or self.dataset
        if kind == "train" and not (dataset and re.fullmatch("[0-9a-f]{32}", dataset)):
            raise ValueError("collect two episodes first")
        if self.lease.state == INTERACTIVE and not unload:
            raise RuntimeError("active policy must be released")
        was = self.lease.state
        self.lease.acquire()
        try:
            recover(self.root)
            source = None
            if kind == "train":
                rows = history(self.root / "jobs" / dataset)
                require(
                    len(rows) >= 2
                    and rows[-1]["event"] == "SUCCEEDED"
                    and rows[-2].get("kind") == "collect"
                    and rows[-2]["event"] == "COMMITTING",
                    "uncommitted source",
                )
                source = rows[-2]["fingerprint"]
                require(
                    digest(
                        (
                            self.root / "datasets" / dataset / "manifest.json"
                        ).read_bytes()
                    )
                    == source,
                    "source dataset changed",
                )
            proof = unload() if unload else {}
            if unload and not (
                proof.get("renderer_closed") and proof.get("policy_unloaded")
            ):
                raise RuntimeError("GPU handoff failed")
            self.lease.set(LEASE)
            spec = {
                "kind": kind,
                "id": uuid4().hex,
                "dataset": dataset if kind == "train" else None,
                "source": source,
                "options": options,
            }
            if resume_id is not None:
                require(
                    kind == "reinforce" and re.fullmatch("[0-9a-f]{32}", resume_id),
                    "invalid resume",
                )
                spec["id"] = resume_id
                job = self.root / "jobs" / resume_id
                prior = job / "quarantine"
                require(
                    regular(job)
                    and regular(prior)
                    and all(regular(p) for p in prior.rglob("*")),
                    "linked resume",
                )
                require(
                    history(job)[-1]["event"] in {"INTERRUPTED", "FAILED", "CANCELLED"}
                    and (job / "request.json").read_bytes() == canonical(spec)
                    and not (self.root / artifact(spec)).exists(),
                    "resume mismatch",
                )
                archive = job / ("attempt-" + uuid4().hex)
                archive.mkdir()
                for f in (
                    job / "cancel",
                    job / "worker.log",
                    prior / "progress.jsonl",
                    prior / "complete.json",
                ):
                    if f.exists():
                        f.rename(archive / f.name)
                append(job, "RESUMING", owner=identity(os.getpid()))
                prior.rename(job / "staging")
            else:
                job = self.root / "jobs" / spec["id"]
                (job / "staging").mkdir(parents=True)
                (job / "request.json").write_bytes(canonical(spec))
            append(job, "STARTING", owner=identity(os.getpid()), handoff=proof)
            self.job = job
            self.message = kind
            self.accepting = True
            self.future = self.pool.submit(self._run, job, spec, grace, timeout)
            return job
        except BaseException:
            if was == INTERACTIVE:
                self.lease.set(INTERACTIVE)
            else:
                self.lease.release()
            raise

    def cancel(self):
        with self.guard:
            if self.future and self.accepting:
                (self.job / "cancel").touch()
                self.message = "cancelling"
                return True
            return False

    def _command(self, job):
        return [sys.executable, "-B", "-u", "-m", "tools.studio_worker", str(job)]

    def _run(self, job, spec, grace, timeout):
        try:
            return self._supervise(job, spec, grace, timeout)
        except Exception as exc:  # noqa: BLE001 - supervisor records all worker failures
            with self.guard:
                self.accepting = False
            # A completed rename is already the atomic publication point.
            rows = history(job)
            if (
                rows
                and rows[-1]["event"] == "COMMITTING"
                and (self.root / artifact(spec)).exists()
                and verified(self.root / artifact(spec), spec["kind"])
                == rows[-1]["fingerprint"]
            ):
                append(job, "SUCCEEDED", recovered=True)
                return "SUCCEEDED"
            quarantine(job)
            append(job, "FAILED", error=repr(exc))
            return "FAILED"

    def _supervise(self, job, spec, grace, timeout):
        stage = job / "staging"
        cancel = job / "cancel"
        progress = stage / "progress.jsonl"
        progress.touch()
        env = dict(
            os.environ,
            WORLDLAB_WORKSPACE=str(stage),
            WORLDLAB_INTERACTIVE="1",
            HF_HUB_OFFLINE="1",
        )
        with (
            Monitor() as monitor,
            ProcessTree() as tree,
            (job / "worker.log").open("wb") as log,
            progress.open("rb") as reader,
        ):
            proc = tree.start(
                self._command(job),
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
                env=env,
            )
            worker = identity(proc.pid)
            self.lease.set(LEASE, worker)
            append(job, "RUNNING", worker=worker)
            deadline = time.monotonic() + timeout
            stopping = None
            forced = False
            last_sample = None
            worker_pid = None
            while True:
                sample = monitor.latest
                if sample and sample["time"] != last_sample:
                    last_sample = sample["time"]
                    try:
                        rss = (
                            psutil.Process(worker_pid).memory_info().rss
                            if worker_pid
                            else None
                        )
                    except psutil.NoSuchProcess:
                        rss = None
                    append(
                        job,
                        "VRAM",
                        sample_time=last_sample,
                        ram_available=psutil.virtual_memory().available,
                        worker_rss=rss,
                        used_mib=sample["used_mib"],
                        total_mib=sample["total_mib"],
                        studio_python_bytes=sample["dedicated"].get(os.getpid(), 0),
                        worker_python_bytes=sample["dedicated"].get(worker_pid, 0)
                        if worker_pid
                        else None,
                    )
                while True:
                    pos = reader.tell()
                    line = reader.readline()
                    if not line.endswith(b"\n"):
                        reader.seek(pos)
                        break
                    data = json.loads(line)
                    append(job, "PROGRESS", **data)
                    worker_pid = data.get("pid", worker_pid)
                    if not stopping:
                        self.message = data["message"]
                now = time.monotonic()
                if not stopping and (cancel.exists() or now >= deadline):
                    stopping = "CANCELLED" if cancel.exists() else "TIMED_OUT"
                    cancel.touch()
                    deadline = now + grace
                    append(job, "STOPPING", reason=stopping)
                if proc.poll() is not None and tree.active() == 0:
                    break
                if stopping and now >= deadline:
                    forced = True
                    tree.kill()
                    break
                time.sleep(0.02)
            code = proc.wait(timeout=10)
            require(tree.active() == 0, "process tree not empty")
            append(
                job,
                "EXIT",
                code=code,
                forced=forced,
                active=0,
                monitor_error=monitor.error,
            )
        if stopping == "TIMED_OUT":
            raise TimeoutError("GPU job timed out")
        relative = artifact(spec)
        src, dest = stage / relative, self.root / relative
        if not cancel.exists():
            require(code == 0, "worker exit " + str(code))
            receipt = json.loads((stage / "complete.json").read_bytes())
            fp = verified(src, spec["kind"])
            require(
                receipt == {"id": spec["id"], "fingerprint": fp}, "completion mismatch"
            )
        with self.guard:
            self.accepting = False
            if cancel.exists():
                quarantine(job)
                append(job, "CANCELLED", forced=forced)
                return "CANCELLED"
            require(not dest.exists(), "immutable registry entry")
            append(job, "COMMITTING", kind=spec["kind"], fingerprint=fp)
            dest.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dest)
            append(job, "SUCCEEDED")
        return "SUCCEEDED"

    def finish(self, *, restore=None):
        with self.transition:
            return self._finish(restore)

    def _finish(self, restore):
        # Called by the owning Studio thread after completion. No unlocked transfer gap.
        try:
            outcome = self.future.result()
            if (
                outcome == "SUCCEEDED"
                and (self.root / "datasets" / self.job.name).exists()
            ):
                self.dataset = self.job.name
            self.future = None
            self.lease.set(IDLE)
            if restore:
                self.lease.set(INTERACTIVE)
                restore()
            else:
                self.lease.release()
            self.message = outcome
            return outcome
        except BaseException:
            self.future = None
            self.lease.release()
            raise

    def close(self):
        try:
            if self.future:
                self.cancel()
                self.finish()
        finally:
            self.pool.shutdown(wait=True)
            self.lease.release()
