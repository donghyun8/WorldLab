"""W1.3. Integrated bench: edits, settling, saved scenes, runs and recorded episodes."""

import json
import os
import subprocess
import sys
import time
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

pytest.importorskip("gymnasium")
from test_w12 import GRASPS, layout

from core import transforms as tf
from physics import asset_registry as registry
from physics import scene_compile as sc
from physics import scene_spec
from sdk import scene_task, workbench
from sdk.domain_diff import describe
from sdk.episode_io import inventory, read_episode
from sdk.episodes import audit, record
from sdk.manipulator import Manipulator
from sdk.pick import PickEnv
from sdk.workbench import EDIT, RUN, Workbench

ROOT = Path(__file__).resolve().parents[1]
REPLAY = """
import json, sys
from hashlib import sha256
from physics import scene_spec
from sdk.demonstrate import Expert
from sdk.pick import PickEnv
env = PickEnv(scene=scene_spec.load(sys.argv[1]))
env.reset(seed=123)
world = env.r.cfg["world"]
out = dict(scene_sha256=world["scene_sha256"], mjcf_sha256=world["mjcf_sha256"],
           initial_sha256=sha256(env.r.data.qpos.tobytes()).hexdigest())
expert, motion, steps = Expert(env), sha256(), 0
while not env.done:
    *_, info = env.step(expert()[1])
    motion.update(bytes.fromhex(env.task.trace.hexdigest()))
    steps += 1
print(json.dumps(dict(out, reason=info["reason"], report=env.task.report(), steps=steps,
                      motion_sha256=motion.hexdigest())))
"""


@pytest.fixture(autouse=True)
def run_log(tmp_path, monkeypatch):
    file = tmp_path / "robot-runs.jsonl"
    monkeypatch.setattr(scene_task, "RUNS", file)
    return lambda: [json.loads(r) for r in file.read_text(encoding="utf8").splitlines()]


@pytest.fixture(autouse=True)
def hidden_workers(monkeypatch):
    monkeypatch.setenv("WORLDLAB_INTERACTIVE", "1")  # sensor workers open off screen


@pytest.fixture
def ui(tmp_path):
    bench = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    yield bench
    bench.close()


def do(ui, *cmd):
    """One command that must be accepted."""
    revision, notice = ui.revision, ui.notice
    ui.command(list(cmd))
    assert ui.revision >= revision
    return notice


def finish(ui, limit=60):
    end = time.monotonic() + limit
    while ui.busy and time.monotonic() < end:
        ui.poll()
        time.sleep(0.005)
    assert not ui.busy


def replay(file):
    """A separate Python process that only knows the saved file."""
    out = subprocess.run([sys.executable, "-X", "utf8", "-c", REPLAY, str(file)], cwd=ROOT,
                         capture_output=True, text=True, check=True, timeout=120)
    return json.loads(out.stdout.splitlines()[-1])


def test_editing_never_steps_physics(ui, monkeypatch):
    calls = []
    real = mj.mj_step
    monkeypatch.setattr(mj, "mj_step", lambda *a, **k: (calls.append(1), real(*a, **k)))
    assert ui.state == EDIT and not ui.stage.names and ui.scene is ui.stage.cfg
    seen = {ui.uid}
    for step, cmd in enumerate([
        ("add", "as02_a"), ("add", "as01_u"), ("turn", 15), ("lift", 20), ("target",), ("grasp",),
        ("lift", -20), ("move", "goal", tf.world_to_godot([-0.87, -1.0, 0.9525]).tolist()),
        ("select", "obj_1"), ("delete",), ("save", ""), ("new",), ("open", "scene_001"),
    ]):
        before = ui.revision
        do(ui, *cmd)
        changed = cmd[0] not in ("save", "select")
        assert ui.revision == before + changed * (1 + (step == 0)), cmd  # the first add also picks a target
        assert ui.scene["scene_revision"] == ui.revision == ui.stage.revision
        assert (ui.uid not in seen) == changed and ui.r.tick == 0
        seen.add(ui.uid)
    assert not calls
    do(ui, "settle")
    assert calls


def test_refused_edits_keep_the_layout(ui):
    for _ in range(8):
        do(ui, "add", "as02_b")
    assert len(ui.stage.names) == 8 and ui.spec["task"]
    stage, revision = ui.stage, ui.revision
    ids = [o["instance_id"] for o in ui.scene["objects"]]
    assert len(set(ids)) == len(ids)
    at = ui.spec["instances"][0]["root_pose"]["position_m"]
    for cmd, text in (
        (["add", "as02_a"], "최대 8개"), (["add", "nothing"], "등록되지"),
        (["move", "obj_2", tf.world_to_godot(at).tolist()], "겹쳐요"),
        (["move", "obj_2", tf.world_to_godot([0, 0, 1]).tolist()], "작업대 밖"),
        (["move", "obj_2", [float("nan"), 0, 0]], "잘못된"), (["move", "obj_9", [0, 0, 0]], "고르세요"),
        (["turn", 500], "잘못된"), (["open", "../x"], "고르세요"), (["save", "../x"], "이름은"),
        (["lift", 900], "높이는"),
    ):
        ui.handle(cmd)
        assert text in ui.notice, (cmd, ui.notice)
        assert ui.stage is stage and ui.revision == revision
    do(ui, "delete")
    do(ui, "add", "as01_u")
    assert ui.stage.names == [f"obj_{i}" for i in range(1, 9)]  # the freed number is used again


def test_drop_and_settle(ui):
    do(ui, "add", "as02_c")
    do(ui, "add", "as02_a")
    base = deepcopy(ui.spec["instances"][0]["root_pose"])
    do(ui, "lift", 60)
    ui.handle(["target"])
    assert "떠 있어요" in ui.stage.problem and not ui.hud()["lab"]["runnable"]
    ui.handle("record")
    assert "실행 불가" in ui.notice and not ui.busy
    do(ui, "move", "obj_2", tf.world_to_godot(base["position_m"]).tolist())
    do(ui, "settle")
    lower, upper = (r["root_pose"]["position_m"] for r in ui.spec["instances"])
    assert upper[2] - lower[2] == pytest.approx(0.03, abs=0.002)  # A came to rest on top of C
    assert ui.stage.problem  # on another object is not a bench target
    # The same dropped object on the free bench becomes runnable again.
    do(ui, "move", "obj_2", tf.world_to_godot([-0.88, -1.06, 1.0]).tolist())
    do(ui, "settle")
    asset = registry.load("as02_a")
    row = ui.spec["instances"][1]["root_pose"]
    assert abs(row["position_m"][2] - 0.9525 - asset["support_m"]) < 1e-3 and not ui.stage.problem
    before = ui.stage
    do(ui, "settle")
    for a, b in zip(before.spec["instances"], ui.spec["instances"], strict=True):
        np.testing.assert_allclose(a["root_pose"]["position_m"], b["root_pose"]["position_m"], atol=1e-4)


def test_settle_refuses_a_fall_on_the_robot(ui):
    do(ui, "add", "as02_a")
    do(ui, "move", "obj_1", tf.world_to_godot([-0.65, -0.75, 1.0]).tolist())
    do(ui, "lift", 230)
    hand = ui.stage.data.body("link5").xpos
    do(ui, "move", "obj_1", tf.world_to_godot([-0.82, hand[1], 1.0]).tolist())
    stage = ui.stage
    ui.handle(["settle"])
    assert "로봇에 닿아요" in ui.notice and ui.stage is stage


def test_files_are_never_silently_replaced(ui):
    do(ui, "add", "as02_a")
    do(ui, "save", "")
    first = (ui.folder / "scene_001.json").read_bytes()
    assert not ui.dirty()
    do(ui, "turn", 15)
    assert ui.dirty()
    do(ui, "save", "")
    assert ui.file == "scene_002" and (ui.folder / "scene_001.json").read_bytes() == first
    ui.handle(["save", "scene_001"])
    assert "같은 이름" in ui.notice
    doc = json.loads(first)
    doc["instances"][0]["root_pose"]["position_m"][0] += 0.01
    (ui.folder / "scene_001.json").write_text(json.dumps(doc))
    stage = ui.stage
    ui.handle(["open", "scene_001"])
    assert "changed scene file" in ui.notice and ui.stage is stage and ui.file == "scene_002"


def test_bench_run_equals_python(ui, run_log):
    """G4. The bench, its saved file and a separate Python process agree bit for bit."""
    for key in ("as02_a", "as01_u"):
        do(ui, "add", key)
    ui.command(["select", "obj_1"])
    do(ui, "turn", 15)
    do(ui, "settle")
    do(ui, "save", "")
    layout_before, shown = ui.stage, ui.revision
    ui.command("pause")
    assert ui.busy and not ui.editable() and ui.state == EDIT
    ui.handle(["add", "as02_b"])
    assert ui.stage is layout_before
    finish(ui)
    assert ui.state == RUN and not ui.paused and ui.revision == shown + 1 and ui.r is ui.env.r
    ui.handle(["delete"])
    assert "실행 중에는" in ui.notice and ui.stage is layout_before
    ui.command("pause")
    ui.command("step")
    assert ui.paused and ui.r.tick == 50
    ui.command("pause")
    while not ui.paused:
        ui.advance()
    got = replay(ui.folder / "scene_001.json")
    assert got["reason"] == "placed" and got["steps"] == ui.run["steps"]
    assert {k: ui.run[k] for k in got} == got
    assert got["mjcf_sha256"] == sc.compile_scene(ui.spec).mjcf_sha256
    assert got["scene_sha256"] == ui.saved == json.loads(
        (ui.folder / "scene_001.json").read_bytes())["sha256"]
    start, end = run_log()
    assert (start["event"], end["event"]) == ("start", "end") and end["motion_sha256"] == got["motion_sha256"]
    ui.command("reset")
    assert ui.state == EDIT and ui.stage is layout_before and ui.r.tick == 0 and ui.revision == shown + 2
    # A cancelled check never starts a run.
    ui.command("pause")
    ui.command("reset")
    finish(ui)
    assert ui.state == EDIT and ui.env is None


def test_scene_episode_without_camera(tmp_path):
    spec = layout("as01_u", 0.8, others=[("as02_c", 0.16, 1.2)])
    path = record(tmp_path, scene=spec, camera=None, horizon=40)
    meta, obs, steps = read_episode(path)
    assert meta["profile"] is None and "yellow" not in meta["instruction"]
    assert meta["scene"]["world"]["spec"] == scene_spec.canonical(spec)
    assert set(meta["outcome"]) == {"early_contact", "foreign_contact", "neighbor_shift_m", "final_yaw_err"}
    pairs = {frozenset((c["a"], c["b"])) for s in steps for c in s["contacts"]}
    assert frozenset(("obj_1", "target_12")) in pairs and frozenset(("obj_2", "target_12")) in pairs
    assert len(obs) == 41
    meta["outcome"]["foreign_contact"] = True
    (path / "episode.json").write_text(json.dumps(meta))
    (path / "manifest.json").write_text(json.dumps(inventory(path)))
    with pytest.raises(ValueError, match="outcome"):
        audit(path)


def test_unknown_surface_is_refused_at_registration(tmp_path):
    raw = {k: v for k, v in registry.load("as02_a").items() if k != "sha256"}
    with pytest.raises(ValueError, match="contact rule"):
        registry.publish(dict(raw, asset_id="metal_box", surface="metal"), tmp_path)
    assert not list(tmp_path.rglob("*.json"))


def test_yaw_tolerance_and_final_error():
    # One degree. Float noise and a settled object never count as another orientation.
    for off, expected in ((0, "radial"), (1e-9, "radial"), (0.9, "radial"), (1.1, "rotated")):
        r = Manipulator(compiled=sc.compile_scene(layout("block_25g", -0.34 + np.radians(off))))
        assert describe(r)["orientation"] == expected
    env = PickEnv(scene=layout("as02_a", 3.0, -3.0))
    env.reset()
    info = env.step(env.r.desired)[4]
    assert info["final_yaw_err"] == pytest.approx(6.0 - 2 * np.pi, abs=1e-3) and info["reason"] == ""


@pytest.mark.engine
def test_sensors_see_every_object(tmp_path):
    """G8. Three views, matching ticks, one label per object, same objects in every pass."""
    spec = layout("as02_a", others=[("as01_u", 0.16, 1.2), ("as02_b", 0.26, 0.9), ("as02_c", 0.26, -0.9)])
    names = {"obj_1", "obj_2", "obj_3", "obj_4"}
    seen = []
    for camera, ticks in (("preview", 1), ("wrist", 40)):
        with PickEnv(scene=spec, camera=camera) as env:
            env.reset()
            from sdk.demonstrate import Expert

            expert = Expert(env)
            for i in range(ticks + 1):
                if i in (0, ticks):
                    ids, z = env.arrays["instance_id"], env.arrays["depth"]
                    tag = env.frame["tag"]
                    assert tag["simulation_tick"] == str(env.r.tick) and tag["camera_id"] == camera
                    assert env.frame["time_ns"] == env.r.tick * 1_000_000
                    visible = {n for n in names if (ids == env.r.ids[n]).any()}
                    assert not ((ids > 0) & (z <= 0)).any() and env.arrays["rgb"].std() > 5
                    seen.append(visible)
                if i < ticks:
                    env.step(expert()[1])
            assert len({env.r.ids[n] for n in names}) == 4
    assert seen[0] == names and "obj_1" in seen[2] and len(seen) == 4


@pytest.mark.engine
@pytest.mark.parametrize("key", ["as01_u", "as02_a", "as02_b", "as02_c"])
def test_every_asset_records_rgbd_and_contacts(tmp_path, key):
    spec = layout(key, 0.5, others=[("as02_b", 0.16, 1.2)])
    path = record(tmp_path, scene=spec, camera="preview", horizon=4)
    meta, obs, steps = read_episode(path)
    assert meta["reason"] == "time_limit" and len(obs) == 5
    assert {p.name for p in (path / "00004").iterdir()} == {"frame.json", "rgb.png", "depth.png", "instance_id.png"}
    assert any({"obj_1", "target_12"} == {c["a"], c["b"]} for c in steps[-1]["contacts"])
    frame = json.loads((path / "00004/frame.json").read_bytes())
    assert {"obj_1", "obj_2"} <= set(frame["bodies"]) and frame["instances"]["obj_1"] == 320
    assert audit(path)["scene_hash"] == meta["scene_hash"]


@pytest.fixture
def desk(tmp_path, monkeypatch):
    from bench_probe import studio

    from studio import Studio

    app = Studio(tmp_path / "session")
    app.bench = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    with studio(app, tmp_path, monkeypatch) as player:
        yield player


OUT = Path(os.getenv("WORLDLAB_TEST_OUTPUT", "outputs")).resolve() / "W1/w13"


@pytest.mark.engine
def test_studio_end_to_end(desk, tmp_path):
    """G4 and G6 through the real window: place, save, run, record, then open in Python."""
    OUT.mkdir(parents=True, exist_ok=True)
    app, ui = desk.app, desk.app.bench
    app.switch(desk.link, "bench")
    desk.tick(3)
    pid, world = desk.link.engine_pid, desk.probe["world"]
    assert {"save", "run", "record", "settle", "delete"} <= set(desk.probe["disabled"])
    for key in ("as02_a", "as01_u", "as02_c"):
        desk.do("asset", key)
        desk.do("press", "add")
        assert desk.probe["world"] != world  # an added object needs a new Godot world
        world = desk.probe["world"]
    assert ui.stage.names == ["obj_1", "obj_2", "obj_3"] and desk.probe["objects"] == 3
    at = tf.world_to_godot([-0.80, -0.92, ui.spec["instances"][2]["root_pose"]["position_m"][2]])
    desk.do("drag", "obj_3", at.tolist())
    np.testing.assert_allclose(
        ui.spec["instances"][2]["root_pose"]["position_m"][:2], [-0.80, -0.92], atol=1e-3)
    goal = tf.world_to_godot([-0.86, -1.10, 0.9675])
    before = ui.spec["task"]["goal_pose"]["position_m"]
    desk.do("drag", "goal", goal.tolist())
    assert ui.spec["task"]["goal_pose"]["position_m"] != before, ui.notice
    np.testing.assert_allclose(desk.probe["ring"][::2], goal[::2], atol=1e-3)
    assert desk.probe["world"] == world  # moving keeps the same world
    desk.do("drag", "obj_1", desk.app.bench.hud()["lab"]["objects"][0]["at"])  # a click selects
    assert "obj_1" in desk.probe["chosen"]
    desk.do("press", "ccw")
    desk.do("press", "settle")
    assert "안착 완료" in desk.probe["notice"]
    desk.do("press", "save_as")
    desk.do("photo", str(OUT / "edit.png"))
    file = ui.folder / "scene_001.json"
    assert file.is_file() and "save" in desk.probe["disabled"]

    desk.do("key", "Space")
    desk.until(lambda: ui.state == RUN)
    desk.until(lambda: ui.r.tick >= 2500)
    desk.do("key", "Space")
    assert ui.paused
    desk.do("photo", str(OUT / "run.png"))
    tick = ui.r.tick
    assert {"add", "delete", "open", "settle"} <= set(desk.probe["disabled"])
    desk.do("key", "N")
    assert ui.r.tick == tick + 50
    desk.do("key", "Space")
    desk.until(lambda: ui.env.done)
    desk.tick(3)
    assert "배치 성공" in desk.probe["notice"] and desk.probe["world"] == world
    got = replay(file)
    assert {k: ui.run[k] for k in got} == got and got["reason"] == "placed"

    desk.do("key", "R")
    assert ui.state == EDIT and ui.stage.sha256 == ui.saved == got["scene_sha256"]
    desk.do("press", "record")
    desk.until(lambda: ui.busy and ui.pending[0] == "record")
    ticks = []
    while ui.busy:
        desk.tick()
        ticks.append(desk.link.last_tick)
        time.sleep(0.005)
    assert len(set(ticks)) > 20 and ui.state == EDIT and "기록 완료" in ui.notice
    meta, obs, steps = read_episode(ui.run["path"])
    assert meta["scene"]["world"]["scene_sha256"] == got["scene_sha256"]
    assert meta["scene"]["world"]["mjcf_sha256"] == got["mjcf_sha256"]
    motion = sha256()
    for s in steps:
        motion.update(bytes.fromhex(s["physics_sha256"]))
    assert motion.hexdigest() == got["motion_sha256"] and len(steps) == got["steps"]
    assert meta["camera"] == "wrist" and len(obs) == len(steps) + 1

    # Opening a file replaces the draft, leaving and returning keeps it.
    desk.do("press", "new")
    assert not ui.stage.names
    desk.do("file", "scene_001")
    desk.do("press", "open")
    assert ui.saved == got["scene_sha256"] and len(ui.stage.names) == 3
    stage = ui.stage
    for room in ("gravity", "bench"):
        desk.app.switch(desk.link, room)
        desk.tick(3)
    assert ui.stage is stage and desk.link.engine_pid == pid


@pytest.mark.engine
def test_recording_can_be_cancelled(desk):
    ui = desk.app.bench
    desk.app.switch(desk.link, "bench")
    desk.do("asset", "as02_a")
    desk.do("press", "add")
    desk.do("press", "record")
    desk.until(lambda: ui.busy and ui.pending[0] == "record" and ui.r.tick >= 100)
    desk.do("press", "record")
    while ui.busy:
        desk.tick()
        time.sleep(0.005)
    assert ui.state == EDIT and "취소" in ui.notice
    assert not list(ui.episodes.glob("*/episode")) and list(ui.episodes.glob("*/episode.aborted"))


@pytest.mark.engine
@pytest.mark.skipif(os.getenv("WORLDLAB_CUDA") != "1", reason="requires local CUDA and Godot")
@pytest.mark.parametrize("prefix", ["package/omx-dual-17/1.1.0", "package/m2-"])
def test_old_policy_from_the_bench(desk, run_log, prefix):
    """G7 through the window, with the mismatch left in the run log."""
    ui = desk.app.bench
    desk.app.switch(desk.link, "bench")
    desk.do("asset", "as02_a")
    desk.do("press", "add")
    desk.do("press", "desk")
    lab = desk.app.robot
    assert desk.app.mode == "robot" and lab.r.cfg["world"]["scene_sha256"] == ui.stage.sha256
    key = next((m.key for m, *_ in lab.options if m.key.startswith(prefix)), None)
    if key is None:
        pytest.skip("local ACT packages required")
    desk.do("model", key)
    desk.do("key", "Space")
    desk.until(lambda: desk.app.robot.r.tick >= 150)
    lab = desk.app.robot
    assert lab.result == "" and lab.current["asset"] == {"trained": "block_25g", "now": "as02_a"}
    row = run_log()[0]
    assert (row["event"], row["controller"]) == ("start", key)
    assert row["asset_mismatch"] == {"trained": "block_25g", "now": "as02_a"}
    assert row["scene_sha256"] == ui.stage.sha256 and "asset" in row["differences"]
    desk.do("menu", "bench")
    assert desk.app.mode == "bench"
    desk.do("menu", "robot")
    assert "world" not in desk.app.robot.r.cfg and desk.app.robot.model is None
