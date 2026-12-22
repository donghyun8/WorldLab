"""One unattended verification command for every task and every agent. See docs/CHECKS.md.

    Check.cmd W1.2            quick, the task's own tests
    Check.cmd W1.2 area       quick, then only tests affected by uncommitted changes
    Check.cmd W1.2 final      quick, frozen results, then the whole regression, once

The command blocks until the end, prints a few lines and exits 0 or 1. Do not poll it.
outputs/checks/status.json is the only file to read. Open logs only after a failure.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "outputs" / "checks"
STATUS = HOME / "status.json"
HISTORY = HOME / "history.jsonl"
BASELINE = HOME / "baseline.json"
SEED = ROOT / "outputs/AS03A"
HEAVY = ["test_b_demo", "test_a3_smoke", "test_b_loop"]  # GPU, about a third of all time
WINDOWS = os.name == "nt"
LIMIT = {"quick": 1200, "area": 1800, "frozen": 900, "regression": 2400, "heavy": 1200}
STALL = 600


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Problem(Exception):
    def __init__(self, state, *rows):
        super().__init__(state)
        self.state, self.rows = state, list(rows)


def row(stage, what, detail=""):
    return {"stage": stage, "what": what, "detail": detail}


def git(*args):
    out = subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT, capture_output=True, check=True)
    return [p for p in out.stdout.decode("utf-8").split("\0") if p]


def fingerprint():
    """Content of every publishable file except prose and media."""
    total = sha256()
    for name in sorted(set(git("ls-files", "-z", "-c", "-o", "--exclude-standard"))):
        file = ROOT / name
        if name.startswith("media/") or name.endswith(".md") or not file.is_file():
            continue
        total.update(name.encode() + b"\0" + sha256(file.read_bytes().replace(b"\r\n", b"\n")).digest())
    return total.hexdigest()


def affected():
    areas = json.loads((ROOT / "checks/areas.json").read_bytes())
    changed = [p for p in sorted(set(git("diff", "--name-only", "-z", "HEAD") + git("ls-files", "-z", "-o", "--exclude-standard")))
               if not p.endswith(".md") and not p.startswith(("media/", "checks/"))]
    tests, frozen, unmapped = set(), False, []
    for path in changed:
        if path.startswith("tests/"):
            if Path(path).name.startswith("test_"):
                tests.add(Path(path).stem)
            continue
        hits = [a for a in areas.values() if path.startswith(tuple(a["paths"]))]
        if not hits and not path.endswith(".cmd") and path != "tools/check.py":
            unmapped.append(path)
        for a in hits:
            tests.update(a["tests"])
            frozen |= a.get("frozen", False)
    return {t for t in tests if (ROOT / "tests" / (t + ".py")).is_file()}, frozen, unmapped


class Run:
    def __init__(self, task, mode, agent):
        self.start = time.monotonic()
        self.id = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
        self.out = HOME / "runs" / f"{task}-{mode}-{self.id}"
        self.out.mkdir(parents=True)
        self.seen = {}
        self.data = {
            "task": task, "mode": mode, "agent": agent, "state": "RUNNING", "stage": None,
            "started": now(), "stages": {}, "problems": [], "notes": [],
            "logs": self.out.relative_to(ROOT).as_posix(),
        }
        self.write()

    def write(self, **values):
        self.data.update(values, updated=now())
        temp = STATUS.with_suffix(".writing")
        temp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        for _ in range(20):
            try:
                temp.replace(STATUS)
                return
            except PermissionError:
                time.sleep(0.1)


def environment():
    env = {k: v for k, v in os.environ.items() if not k.startswith("WORLDLAB_") and k != "PYTHONHOME"}
    env.update(PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1")
    if not WINDOWS:
        return Path(sys.executable), env
    tools = ROOT / ".tools"
    env.update(
        PYTHONPATH=";".join(map(str, (
            ROOT, tools / "p1-test", tools / "deploy/Lib/site-packages", tools / "lerobot/Lib/site-packages"))),
        GODOT_EXE=str(tools / "Godot_v4.8-stable_win64_console.exe"),
        WORLDLAB_DB=str(ROOT / "work/P0C/small.db"), WORLDLAB_CUDA="1",
        YOLO_CONFIG_DIR=str(ROOT / "work/yolo-settings"),
    )
    return tools / "deploy/Scripts/python.exe", env


def stop(process):
    if WINDOWS:  # only the child started here and its workers
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, check=False)
    else:
        process.kill()
    process.wait(30)


def execute(run, name, args, env, limit):
    log = run.out / (name + ".log")
    start = beat = grown = time.monotonic()
    size = 0
    with log.open("wb") as stream:
        process = subprocess.Popen(list(map(str, args)), cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                time.sleep(0.5)
                t = time.monotonic()
                length = log.stat().st_size
                if length != size:
                    size, grown = length, t
                if t - start > limit or t - grown > STALL:
                    raise Problem("STALLED", row(name, "no progress or time limit", tail(log)))
                if t - beat > 30:
                    beat = t
                    run.write()
        finally:
            if process.poll() is None:
                stop(process)
    return process.returncode, log, round(time.monotonic() - start, 1)


def tail(log, n=600):
    return log.read_text(encoding="utf-8", errors="replace")[-n:]


def pytest(run, name, python, env, args, limit):
    report = run.out / (name + ".xml")
    code, log, seconds = execute(
        run, name, [python, "-B", "-u", "-m", "pytest", "-v", "-s", "--tb=short", f"--junitxml={report}", *args], env, limit)
    if not report.is_file():
        raise Problem("FAILED", row(name, f"pytest exit {code}, no report", tail(log, 900)))
    rows = {}
    for case in ET.parse(report).iter("testcase"):
        bad = next((case.find(k) for k in ("failure", "error") if case.find(k) is not None), None)
        text = "" if bad is None else (bad.get("message") or bad.text or "")
        rows[case.get("classname") + "::" + case.get("name")] = (
            "failed" if bad is not None else "skipped" if case.find("skipped") is not None else "passed", text)
    if not rows:
        raise Problem("FAILED", row(name, f"pytest exit {code}, nothing collected", tail(log)))
    return rows, seconds


def failures(stage, rows):
    bad = [(k, v[1]) for k, v in rows.items() if v[0] == "failed"]
    out = [row(stage, k, text[:500]) for k, text in bad[:5]]
    return out + ([row(stage, f"{len(bad) - 5} more failures", "see the log")] if len(bad) > 5 else [])


def tests(run, stage, python, env, names, retry=False):
    """Run whole files once per run. Only regression stages may retry, and only once."""
    names = [n for n in sorted(names) if n not in run.seen]
    if not names:
        return None
    files = [f"tests/{n}.py" for n in names]
    folder = run.out / "artifacts" / stage
    folder.mkdir(parents=True)
    env = dict(env, WORLDLAB_TEST_OUTPUT=str(folder), WORLDLAB_W1_OUT=str(folder))
    rows, seconds = pytest(run, stage, python, env, files, LIMIT[stage])
    first = failures(stage, rows)
    if first and retry:
        run.data["notes"].append("retrying " + ", ".join(p["what"] for p in first))
        run.write()
        again, more = pytest(run, stage + "-retry", python, env, ["--lf", "--lfnf=none", *files], LIMIT[stage])
        rows.update(again)
        seconds += more
    if left := failures(stage, rows):
        raise Problem("FAILED", *left)
    count = {k: sum(v[0] == k for v in rows.values()) for k in ("passed", "skipped")}
    if first:
        count["passed_only_on_retry"] = [p["what"] for p in first]
    for n in names:
        run.seen[n] = {k: v[0] for k, v in rows.items() if k.split("::")[0].split(".")[1] == n}
    return dict(count, seconds=round(seconds, 1))


def frozen(run, python, env):
    out = run.out / "frozen"
    code, log, seconds = execute(run, "frozen", [python, "-B", "-u", "verify_grasp.py", out], env, LIMIT["frozen"])
    if code:
        raise Problem("FAILED", row("frozen", f"verify_grasp exit {code}", tail(log)))
    old = json.loads((SEED / "final25/results.json").read_bytes())
    new = json.loads((out / "results.json").read_bytes())
    changed = [k for k in old if new.get(k) != old[k]]
    if changed or old.keys() != new.keys():
        raise Problem("FAILED", row("frozen", f"{len(changed)}/{len(old)} frozen results changed", ", ".join(changed)))
    for trace in out.glob("*.jsonl.gz"):  # identical to the kept reference
        trace.unlink()
    return {"equal": f"{len(old)}/{len(old)}", "seconds": seconds}


def baseline(run):
    source = BASELINE if BASELINE.is_file() else SEED / "audit.json"
    known = set(json.loads(source.read_bytes())["unique"])
    rows = {k: v for group in run.seen.values() for k, v in group.items()}
    lost = sorted(k for k in known if rows.get(k) != "passed")
    if lost:
        raise Problem("FAILED", row("baseline", f"{len(lost)} earlier tests missing or skipped", ", ".join(lost[:5])))
    good = sorted(k for k, v in rows.items() if v == "passed")
    return {"kept": len(known), "unique": len(good)}, good


def previous(mark):
    if not HISTORY.is_file():
        return None
    for line in reversed(HISTORY.read_text(encoding="utf-8").splitlines()):
        old = json.loads(line)
        if old["mode"] == "final" and old["fingerprint"] == mark and old["state"].startswith("PASSED"):
            return old
    return None


def alive():
    try:
        old = json.loads(STATUS.read_bytes())
        return old if old["state"] == "RUNNING" and time.time() - STATUS.stat().st_mtime < 120 else None
    except (OSError, ValueError, KeyError):
        return None


def stage(run, name, work):
    print(now(), name, flush=True)
    run.write(stage=name)
    result = work()
    if result:
        run.data["stages"][name] = result
        run.write()


def plan(run, manifest, python, env):
    mode = run.data["mode"]
    stage(run, "quick", lambda: tests(run, "quick", python, env, manifest["tests"]))
    for job in manifest.get("commands", []):
        if mode not in job.get("modes", ["final"]):
            continue

        def command(job=job):
            code, log, seconds = execute(run, job["name"], [python, "-B", "-u", *job["args"]], env, job["limit_s"])
            if code:
                raise Problem("FAILED", row(job["name"], f"exit {code}", tail(log)))
            return {"seconds": seconds}

        stage(run, job["name"], command)
    if mode == "quick":
        return
    selected, touched, unmapped = affected()
    if unmapped:
        run.data["notes"].append("no area for " + ", ".join(unmapped[:5]) + ". Add it to checks/areas.json")
    if mode == "area":
        stage(run, "area", lambda: tests(run, "area", python, env, selected - set(HEAVY)))
        return
    if touched or manifest.get("frozen"):
        stage(run, "frozen", lambda: frozen(run, python, env))
    everything = {f.stem for f in (ROOT / "tests").glob("test_*.py")}
    env = dict(env, WORLDLAB_A3_SMOKE="1", WORLDLAB_B_SMOKE="1", WORLDLAB_B_DEMO="53b9ab5b14514f9b89c2708890e17ac3")
    stage(run, "regression", lambda: tests(run, "regression", python, env, everything - set(HEAVY), True))
    stage(run, "heavy", lambda: tests(run, "heavy", python, env, everything & set(HEAVY), True))
    run.data["stages"]["baseline"], run.good = baseline(run)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", help="name of a file in checks/, without .json")
    p.add_argument("mode", nargs="?", default="quick", choices=["quick", "area", "final"])
    p.add_argument("--agent", default=os.environ.get("WORLDLAB_AGENT", "user"))
    p.add_argument("--again", action="store_true", help="repeat a final run for unchanged code")
    a = p.parse_args()
    file = ROOT / "checks" / (a.task + ".json")
    if Path(a.task).name != a.task or a.task == "areas" or not file.is_file():
        p.error(f"checks/{a.task}.json does not exist")
    if old := alive():
        print(f"BUSY - {old['task']} {old['mode']} by {old['agent']}, stage {old['stage']}. Do not start another.")
        return 2
    HOME.mkdir(parents=True, exist_ok=True)
    mark = fingerprint()
    if a.mode == "final" and not a.again and (old := previous(mark)):
        print(f"ALREADY PASSED - same code, {old['finished']}, {old['logs']}")
        return 0
    run = Run(a.task, a.mode, a.agent)
    if WINDOWS:
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no idle sleep until exit
    state = "PASSED"
    try:
        python, env = environment()
        need = [python] + ([Path(env["GODOT_EXE"]), Path(env["WORLDLAB_DB"])] if WINDOWS and a.mode != "quick" else [])
        if missing := [str(x) for x in need if not Path(x).exists()]:
            raise Problem("BLOCKED", row("preflight", "missing files", ", ".join(missing)))
        plan(run, json.loads(file.read_bytes()), python, env)
        if fingerprint() != mark:
            raise Problem("CODE_CHANGED", row("finish", "files changed during the run", "result discarded, run again"))
        if any(s.get("passed_only_on_retry") for s in run.data["stages"].values()):
            state = "PASSED_WITH_RETRY"
        if a.mode == "final":
            BASELINE.write_text(json.dumps({"unique": run.good}, ensure_ascii=False), encoding="utf-8")
    except Problem as e:
        state, run.data["problems"] = e.state, e.rows
    except KeyboardInterrupt:
        state = "CANCELLED"
    except Exception as e:  # noqa: BLE001 - always leave a final state
        state, run.data["problems"] = "RUNNER_ERROR", [row(run.data["stage"], type(e).__name__, str(e)[:500])]
    seconds = round(time.monotonic() - run.start)
    run.write(state=state, finished=now(), seconds=seconds, fingerprint=mark)
    (run.out / "status.json").write_bytes(STATUS.read_bytes())
    with HISTORY.open("a", encoding="utf-8") as f:
        keys = ("task", "mode", "agent", "state", "finished", "seconds", "fingerprint", "logs")
        f.write(json.dumps({k: run.data[k] for k in keys}) + "\n")
    print(f"{state} - {a.task} {a.mode}, {seconds} s, outputs/checks/status.json", flush=True)
    for item in run.data["problems"]:
        print(" ", item["stage"], item["what"], item["detail"][:200].replace("\n", " "), flush=True)
    return 0 if state.startswith("PASSED") else 1


if __name__ == "__main__":
    sys.exit(main())
