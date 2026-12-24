"""W1.5. Any registered policy runs on the bench: same start, one policy in memory, visible mismatch."""

import json
import os
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import psutil
import pytest

pytest.importorskip("gymnasium")
from test_w12 import layout

from robot_lab import RobotLab, SceneLayout, package_options
from sdk import bench_policy, scene_task
from sdk.demonstrate import Expert
from sdk.pick import PickEnv
from sdk.workbench import EDIT, RUN, SCRIPT, Stage, Workbench

ROOT = Path(__file__).resolve().parents[1]
CUDA = pytest.mark.skipif(os.getenv("WORLDLAB_CUDA") != "1", reason="requires local CUDA and Godot")


@pytest.fixture(autouse=True)
def run_log(tmp_path, monkeypatch):
    file = tmp_path / "robot-runs.jsonl"
    monkeypatch.setattr(scene_task, "RUNS", file)
    monkeypatch.setenv("WORLDLAB_INTERACTIVE", "1")  # sensor workers open off screen
    return lambda: [json.loads(r) for r in file.read_text(encoding="utf8").splitlines()]


class Shelf:
    """Stand-in registry. Its policies replay recorded actions and count who is in memory."""

    def __init__(self, spec):
        self.rows, self.alive, self.most, self.broken = [], set(), 0, ""
        env = PickEnv(scene=spec)
        env.reset(seed=0)
        expert, self.actions = Expert(env), []
        while not env.done:
            self.actions.append(expert()[1])
            env.step(self.actions[-1])

    def add(self, name):
        self.rows.append((Fake(self, name), "패키지 ACT", name))
        return self.rows[-1][0].key


@dataclass(frozen=True, eq=False)
class Fake:
    shelf: Shelf
    name: str
    path = Path("nowhere")
    view, family, gt = "state", "State", True

    @property
    def key(self):
        return f"package/{self.name}/1.0.0"

    def load(self):
        if self.shelf.broken == "load":
            raise RuntimeError("damaged weights")
        return Adapter(self.shelf)


class Adapter:
    def __init__(self, shelf):
        self.shelf, self.step = shelf, None
        shelf.alive.add(self)
        shelf.most = max(shelf.most, len(shelf.alive))

    def reset(self):
        self.step = 0

    def predict(self, obs, pair):
        assert self in self.shelf.alive and pair is None and "privileged" in obs
        if self.shelf.broken == "predict" and self.step == 3:
            raise RuntimeError("bad action")
        self.step += 1
        return self.shelf.actions[self.step - 1]

    def unload(self):
        self.shelf.alive.discard(self)


@pytest.fixture
def spec():
    return layout("as02_a", others=[("as02_b", 0.16, 1.2)])


@pytest.fixture
def shelf(spec, monkeypatch):
    fake = Shelf(spec)
    monkeypatch.setattr(bench_policy, "package_options", lambda: iter(fake.rows))
    return fake


@pytest.fixture
def ui(tmp_path, shelf, spec):
    shelf.add("first")
    shelf.add("second")
    bench = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    bench.leases = []
    bench.claim = bench.leases.append
    bench.show(Stage(spec).check())
    yield bench
    bench.close()
    assert not shelf.alive


def ready(ui, limit=60):
    end = time.monotonic() + limit
    while ui.busy and time.monotonic() < end:
        ui.poll()
        time.sleep(0.005)
    assert not ui.busy


def finish(ui):
    ready(ui)
    assert ui.state == RUN, ui.notice
    assert ui.r.tick == 0
    while not ui.paused:
        ui.advance()
    return dict(ui.run)


FIRST, SECOND = "package/first/1.0.0", "package/second/1.0.0"


def test_every_controller_starts_from_the_same_layout(ui, shelf, run_log):
    stage, runs = ui.stage, []
    start = [p for r in ui.spec["instances"] for p in r["root_pose"]["position_m"]]
    ui.command("pause")
    runs.append(finish(ui))
    for key in (FIRST, FIRST, SECOND, SCRIPT):  # no R between runs
        ui.command(["controller", key])
        assert ui.finished()
        ui.command(["retry"])
        assert ui.state == EDIT and ui.stage is stage  # the edited layout, not the final pose
        runs.append(finish(ui))
    assert start == [p for r in ui.spec["instances"] for p in r["root_pose"]["position_m"]]
    keys = ("scene_sha256", "mjcf_sha256", "initial_sha256", "reason", "steps", "motion_sha256")
    assert all({k: r[k] for k in keys} == {k: runs[0][k] for k in keys} for r in runs)
    assert runs[0]["reason"] == "placed"
    rows = run_log()
    assert [r["controller"] for r in rows if r["event"] == "end"] == [SCRIPT, FIRST, FIRST, SECOND, SCRIPT]
    for r in rows:
        assert r["asset_mismatch"] == (
            None if r["controller"] == SCRIPT else {"trained": "block_25g", "now": "as02_a"})
    assert shelf.most == 1 and not shelf.alive and ui.leases[-1] is False
    assert list(ui.results) == ["first", "second", "스크립트"]
    ui.command("reset")
    ui.command(["select", "obj_1"])
    ui.command(["turn", 15])
    assert not ui.results  # old results never sit next to another layout


def test_nothing_stays_loaded(ui, shelf):
    def begin(key=FIRST):
        ui.command(["controller", key])
        ui.command(["retry"] if ui.finished() else "pause")

    begin()
    assert ui.busy and ui.leases == [True]
    ui.suspend()  # another room opens while the policy is still loading
    assert not (ui.busy or shelf.alive or ui.claimed) and ui.state == EDIT and ui.leases == [True, False]
    begin()
    ready(ui)
    ui.advance()
    with pytest.raises(ValueError):
        ui.command(["controller", SECOND])
    env = ui.env
    ui.suspend()  # and in the middle of a run
    assert not shelf.alive and env.done and ui.state == EDIT and ui.env is ui.drive is None
    begin()
    ui.command("reset")
    ready(ui)
    assert ui.state == EDIT and ui.drive is None and len(shelf.alive) == 1  # cancelled, kept for the next run
    ui.command(["controller", SCRIPT])
    assert not shelf.alive and not ui.claimed
    for broken in ("load", "predict"):
        shelf.broken = broken
        begin()
        ready(ui)
        while ui.state == RUN and not ui.paused:
            ui.advance()
        assert ("실행 불가" if broken == "load" else "실행 오류") in ui.notice
        assert ui.finished() == (broken == "predict")
        ui.command(["controller", SCRIPT])
        assert not shelf.alive and not ui.claimed
    shelf.broken = ""
    begin()
    finish(ui)

    def refuse(on):
        if on:
            raise RuntimeError("GPU 0 is reserved by another Studio session")

    ui.command(["controller", SECOND])
    ui.claim = refuse
    ui.handle(["retry"])
    assert "GPU를 쓸 수 없어요" in ui.notice and ui.state == EDIT and not (ui.busy or ui.claimed or shelf.alive)


def test_models_come_from_the_registry(ui, shelf):
    def listed():
        return [k for k, _ in ui.hud()["lab"]["controllers"]]

    assert listed() == [SCRIPT, FIRST, SECOND]
    third = shelf.add("trained_later")
    ui.scan()
    assert listed()[-1] == third
    ui.command(["controller", third])
    ui.command("pause")
    assert finish(ui)["reason"] == "placed"
    with pytest.raises(ValueError):
        ui.command(["controller", "package/none/1.0.0"])
    ui.command("reset")
    ui.handle("record")
    assert "스크립트로만" in ui.notice and not ui.busy and not ui.hud()["lab"]["recordable"]
    shelf.rows.pop()
    ui.scan()
    assert ui.controller == SCRIPT and not shelf.alive and "등록 폴더에 없어요" in ui.notice
    for file in ("sdk/workbench.py", "sdk/bench_policy.py", "godot/bench_desk.gd"):
        text = (ROOT / file).read_text(encoding="utf8").lower()
        assert not any(name in text for name in ("dual", "m2", "omx-wrist", "hold150")), file


def real(prefix):
    package = next((p for p, *_ in package_options() or () if p.key.startswith("package/" + prefix)), None)
    if package is None:
        pytest.skip("local ACT packages required")
    return package


def test_comparison_equals_the_robot_desk(tmp_path):
    """Same status, distances and differences as room 8, for one object or several."""
    package = real("omx-dual-17/1.1.0")
    ui = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    try:
        ui.command(["controller", package.key])
        assert ui.current is None  # empty bench
        for spec in (layout("block_25g"), layout("as01_u", 0.8), layout("as02_c", others=[("as02_b", 0.16, 1.2)])):
            ui.show(Stage(spec).check())
            lab = RobotLab(SceneLayout(spec))
            lab.domain = bench_policy.envelope(package)
            for light in ((1.0, "ffffff"), (2.0, "ff0000")):
                ui.lighting(*light)
                lab.lighting(*light)
                for k, v in lab.current.items():
                    assert ui.current[k] == (pytest.approx(v, abs=1e-9) if isinstance(v, float) else v), k
            assert ("asset" in ui.current) == (spec["instances"][0]["asset"]["id"] != "block_25g")
    finally:
        ui.close()


@pytest.mark.engine
@CUDA
def test_real_policies_through_the_window(tmp_path, monkeypatch, run_log):
    """Script, M2, Dual 17 and script again on a U bracket with a second object beside it."""
    import torch
    from bench_probe import studio

    from sdk.jobs import IDLE, INTERACTIVE
    from studio import Studio

    m2, dual = real("m2-"), real("omx-dual-17/1.1.0")
    out = Path(os.getenv("WORLDLAB_TEST_OUTPUT", "outputs")).resolve() / "W1/w15"
    out.mkdir(parents=True, exist_ok=True)

    def files():
        return {p: sha256(p.read_bytes()).hexdigest() for k in (m2, dual) for p in k.path.rglob("*") if p.is_file()}

    def used():
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated()

    before = files()
    app = Studio(tmp_path / "session")
    ui = app.bench = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    with studio(app, tmp_path, monkeypatch) as desk:
        # A model left on the robot desk must not stay behind the bench's own.
        app.switch(desk.link, "robot")
        desk.tick(3)
        desk.do("model", dual.key)
        assert app.robot.policy is not None and app.jobs.lease.state == INTERACTIVE
        one = used()
        desk.do("menu", "bench")
        desk.tick(3)
        assert desk.probe["controllers"][0] == SCRIPT and {m2.key, dual.key} <= set(desk.probe["controllers"])
        for key in ("as01_u", "as02_b"):
            desk.do("asset", key)
            desk.do("press", "add")
        desk.do("press", "run")
        desk.until(lambda: ui.state == RUN and ui.env.done)
        runs, workers = [ui.run], []

        def wait(done):
            """A failed run must end the test, not leave it waiting."""
            def reached():
                assert not (ui.run and ui.run["reason"] == "error"), ui.notice
                assert ui.busy or ui.state == RUN, ui.notice
                return ui.state == RUN and done()

            desk.until(reached)

        for package in (m2, dual, m2):
            desk.do("controller", package.key)
            desk.tick(3)
            assert desk.probe["controller"] == package.key
            assert "Asset Changed" in desk.probe["status"] and "as01_u" in desk.probe["status"]
            assert "record" in desk.probe["disabled"] and "retry" not in desk.probe["disabled"]
            desk.do("press", "retry")
            wait(lambda: ui.r.tick >= 200)
            assert app.robot.model is None and used() < 1.5 * one
            workers.append(psutil.Process(ui.drive.read.engine_pid()))
            if package is m2:
                desk.do("photo", str(out / "model_run.png"))
            wait(lambda: ui.env.done)
            assert ui.run["reason"] not in ("", "error"), ui.notice
            runs.append(ui.run)
        desk.do("photo", str(out / "compare.png"))
        desk.do("controller", SCRIPT)
        # Only the fixed 8 MiB cuBLAS workspaces of the two loading threads remain. They never grow.
        floor = used()
        assert app.jobs.lease.state == IDLE and floor < 20 * 2**20
        desk.do("press", "retry")
        wait(lambda: ui.env.done)
        runs.append(ui.run)
        assert len({(r["scene_sha256"], r["mjcf_sha256"], r["initial_sha256"]) for r in runs}) == 1
        assert runs[0]["motion_sha256"] == runs[-1]["motion_sha256"]
        # Leaving through the menu in the middle of a run frees everything as well.
        desk.do("controller", dual.key)
        desk.do("press", "retry")
        wait(lambda: ui.r.tick >= 100)
        workers.append(psutil.Process(ui.drive.read.engine_pid()))
        desk.do("menu", "gravity")
        assert app.mode == "gravity" and ui.state == EDIT and ui.policy is None
        assert app.jobs.lease.state == IDLE and used() == floor
        psutil.wait_procs(workers, timeout=10)
        assert not any(w.is_running() for w in workers)
        desk.do("menu", "bench")
        desk.tick(3)
        assert desk.probe["controller"] == dual.key and len(ui.stage.names) == 2
    rows = [r for r in run_log() if r["event"] == "end"]
    assert [r["controller"] for r in rows] == [SCRIPT, m2.key, dual.key, m2.key, SCRIPT]
    for r in rows[1:-1]:
        assert r["asset_mismatch"] == {"trained": "block_25g", "now": "as01_u"}
        assert {"asset", "other_objects"} <= set(r["differences"])
    assert files() == before


@pytest.mark.engine
@CUDA
def test_bench_policy_equals_the_robot_desk(tmp_path):
    """The bench is another door to the same episode: identical states for the first two seconds."""
    package, spec = real("m2-"), layout("block_25g")
    ui = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    lab = None
    try:
        ui.show(Stage(spec).check())
        ui.command(["controller", package.key])
        ui.command("pause")
        ready(ui)
        states = []
        for _ in range(40):
            ui.advance()
            states.append(ui.r.data.qpos.copy())
        ui.suspend()
        lab = RobotLab(SceneLayout(spec), package)
        for state in states:
            lab.advance(1)
            np.testing.assert_allclose(lab.r.data.qpos, state, atol=1e-6)
        assert lab.result == ""
    finally:
        if lab:
            lab.close()
        ui.close()
