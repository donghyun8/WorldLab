"""W1.7. One way to come to rest, free starts for policies and a physics preview that changes nothing."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from hashlib import sha256
from math import pi, sqrt
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

pytest.importorskip("gymnasium")
from test_w12 import layout, run
from test_w15 import CUDA, FIRST, Shelf, ready, real, run_log  # noqa: F401 - shared fixtures

from core import transforms as tf
from physics import scene_spec
from physics.scene_compile import compile_scene
from sdk import bench_policy
from sdk.domain_diff import describe
from sdk.manipulator import Manipulator
from sdk.pick import Evaluator, PickEnv
from sdk.regrasp import SEEN, plan
from sdk.settle import SETTLE, Fall, at_rest, settle
from sdk.workbench import EDIT, FALL, RUN, SCRIPT, Stage, Workbench
from sensors.camera import digest

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.getenv("WORLDLAB_TEST_OUTPUT", "outputs")).resolve() / "W1/w17"
FLIPPED = [1.0, 0.0, 0.0, 0.0]  # half a turn about X
ON_SIDE = [sqrt(0.5), 0.0, 0.0, sqrt(0.5)]
SIDES = {
    "flipped": FLIPPED, "roll+90": ON_SIDE, "roll-90": [-sqrt(0.5), 0.0, 0.0, sqrt(0.5)],
    "pitch+90": [0.0, sqrt(0.5), 0.0, sqrt(0.5)], "pitch-90": [0.0, -sqrt(0.5), 0.0, sqrt(0.5)],
}
REPLAY = """
import json, sys
from hashlib import sha256
import numpy as np
from physics import scene_spec
from sdk.pick import PickEnv
env = PickEnv(scene=scene_spec.load(sys.argv[1]), scripted=False)
env.reset(seed=7)
world, start = env.r.cfg["world"], env.r.data.qpos.copy()
motion = sha256()
for action in np.load(sys.argv[2]):
    if env.done:
        break
    *_, info = env.step(action)
    motion.update(bytes.fromhex(env.task.trace.hexdigest()))
print(json.dumps(dict(scene_sha256=world["scene_sha256"], mjcf_sha256=world["mjcf_sha256"],
    initial_sha256=sha256(start.tobytes()).hexdigest(), motion_sha256=motion.hexdigest(),
    reason=info["reason"], preroll=env.preroll)))
"""


def posed(spec, quat, lift=0.0, name="obj_1"):
    """The same layout with one object turned about its origin and raised."""
    spec = deepcopy(spec)
    row = next(r for r in spec["instances"] if r["id"] == name)["root_pose"]
    yaw = row["quat_xyzw"]
    R = tf.rotation(yaw) @ tf.rotation(quat)
    row["quat_xyzw"] = (np.array(tf.matrix_quat_xyzw(R)) / np.linalg.norm(tf.matrix_quat_xyzw(R))).tolist()
    row["position_m"][2] += lift
    return scene_spec.canonical(spec)


@pytest.fixture
def shelf(monkeypatch):
    fake = Shelf(layout("as02_a"))
    monkeypatch.setattr(bench_policy, "package_options", lambda: iter(fake.rows))
    fake.add("first")
    return fake


@pytest.fixture
def ui(tmp_path, shelf):
    bench = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    yield bench
    bench.close()
    assert not shelf.alive


# Coming to rest ---------------------------------------------------------------


@pytest.mark.parametrize("key", ["as01_u", "as02_a", "as02_b", "as02_c", "block_25g"])
def test_rest_never_depends_on_who_looks(key):
    """Every screen rate, the instant button and PickEnv end in the same bits."""
    q = np.array([0.3, 0.2, 0.1, 0.9])
    spec = posed(layout(key), (q / np.linalg.norm(q)).tolist(), 0.07)
    want, ticks = settle(spec)
    assert 200 < ticks <= SETTLE["limit"] == 2000
    for step in (1, 7, 16, 50):
        fall = Fall(spec)
        while not fall.done:
            fall.advance(step)
            fall.observe("wrist")
        assert fall.tick == ticks and digest(fall.result()) == digest(want)
    start, spent = at_rest(spec)
    assert digest(start) == digest(want) and spent == ticks
    assert at_rest(start) == (start, 0)  # a resting start is kept as it is


@pytest.mark.parametrize("key", ["as01_u", "as02_a", "as02_c", "block_25g"])
def test_an_ordinary_start_is_untouched(key):
    """Upright on the bench: a policy gets exactly the scripted environment."""
    spec, runs = layout(key, others=[("as02_b", 0.16, 1.2)]), []
    actions = Shelf(spec).actions
    for scripted in (True, False):
        env = PickEnv(scene=spec, scripted=scripted)
        env.reset(seed=0)
        assert env.preroll == 0 and "start" not in env.r.cfg["world"]
        assert env.task.floor == env.task.goal[2]
        motion = sha256()
        for a in actions:
            info = env.step(a)[4]
            motion.update(bytes.fromhex(env.task.trace.hexdigest()))
        runs.append((digest(env.r.cfg), motion.hexdigest(), env.task.peak, info))
    assert runs[0] == runs[1]
    assert runs[0][3]["reason"] == ("time_limit" if key == "as02_c" else "placed")  # C is too slippery
    assert set(info) == {"tick", "reason", "early_contact", "foreign_contact", "neighbor_shift_m", "final_yaw_err"}


def test_a_dropped_start_replays_in_python(tmp_path):
    """The same file, or the saved start itself, gives the same start and motion elsewhere."""
    spec = posed(layout("as02_a", others=[("as02_b", 0.16, 1.2)]), FLIPPED, 0.06)
    with pytest.raises(ValueError, match="rest on the bench"):
        PickEnv(scene=spec)  # the scripted contract is as strict as before
    actions = np.array(Shelf(layout("as02_a")).actions)
    np.save(tmp_path / "actions.npy", actions)
    env = PickEnv(scene=spec, scripted=False)
    env.reset(seed=0)
    assert 200 < env.preroll <= 2000 and env.r.tick == 0 and env.layout == spec != env.scene
    authored = spec["instances"][0]["root_pose"]["position_m"][2]
    rested = env.scene["instances"][0]["root_pose"]["position_m"][2]
    assert authored - rested == pytest.approx(0.06, abs=1e-3)
    assert env.task.floor == rested == env.r.data.body("obj_1").xpos[2]  # the lift counts from tick zero
    first = env.r.data.qpos.copy()
    motion = sha256()
    for a in actions:
        if env.done:
            break
        info = env.step(a)[4]
        motion.update(bytes.fromhex(env.task.trace.hexdigest()))
    scene_spec.save(spec, tmp_path / "layout.json")
    scene_spec.save(env.scene, tmp_path / "start.json")
    want = dict(
        scene_sha256=env.r.cfg["world"]["scene_sha256"], mjcf_sha256=env.r.cfg["world"]["mjcf_sha256"],
        initial_sha256=sha256(first.tobytes()).hexdigest(), motion_sha256=motion.hexdigest(), reason=info["reason"])
    procs = [subprocess.Popen([sys.executable, "-X", "utf8", "-c", REPLAY, str(tmp_path / name),
                               str(tmp_path / "actions.npy")], cwd=ROOT, stdout=subprocess.PIPE, text=True)
             for name in ("layout.json", "start.json")]
    got = [json.loads(p.communicate(timeout=120)[0].splitlines()[-1]) for p in procs]
    assert [g.pop("preroll") for g in got] == [env.preroll, 0]
    assert got == [want, want]


# Success ----------------------------------------------------------------------


def test_a_fallen_box_can_be_carried_and_placed():
    """Upside down this box looks the same, so the upright motion has to count as a success."""
    env = PickEnv(scene=posed(layout("as02_a"), FLIPPED, 0.05), scripted=False)
    env.reset()
    assert env.task.fallen and describe(env.r)["orientation"] == "fallen"
    for a in Shelf(layout("as02_a")).actions:
        info = env.step(a)[4]
        if env.done:
            break
    assert info["reason"] == "placed" and info["start"] == "fallen" and info["final_yaw_err"] is None
    assert env.task.peak > 0.05 and info["lift_base_m"] == env.task.floor


def lying(others=()):
    """A block on its side, put down on the goal after a finished carry."""
    env = PickEnv(scene=posed(layout("block_25g", others=others), ON_SIDE, 0.02), scripted=False)
    env.reset()
    task, r = env.task, env.r
    task.arrived = True
    joint = r.data.joint("obj_1")
    joint.qpos[:2] = task.goal[:2]
    joint.qvel[:] = 0
    mj.mj_forward(r.model, r.data)
    return env


def test_lying_still_on_the_bench_is_the_rule():
    env = lying()
    height = env.r.data.body("obj_1").xpos[2] - env.task.goal[2]
    assert abs(height) > 0.002  # the upright rule could never accept this
    for _ in range(12):
        info = env.step(env.r.desired)[4]
        if env.done:
            break
    assert info["reason"] == "placed" and info["tick"] >= 400

    env = lying()
    env.r.data.joint("obj_1").qpos[0] += 0.017  # outside 15 mm
    for _ in range(12):
        info = env.step(env.r.desired)[4]
    assert env.task.rest == 0 and info["reason"] == ""


def test_each_condition_of_the_rule_is_needed():
    env = lying()
    task, r = env.task, env.r
    env.step(r.desired)
    assert task.touched == {"obj_1", r.support}
    good = set(task.touched)
    assert task.resting(r, 1.0, 0.0)  # height is not part of it
    for touched in (good - {r.support}, good | {"link6"}, good | {"link5"}, good | {"obj_2"}, {"obj_1", "obj_2"}):
        task.touched = touched
        assert not task.resting(r, 0.0, 0.0)
    task.touched = good
    joint = r.data.joint("obj_1")
    for axis, fast, slow in ((0, 0.006, 0.004), (4, 0.06, 0.04)):
        for speed, ok in ((fast, False), (slow, True)):
            joint.qvel[:] = 0
            joint.qvel[axis] = speed
            assert bool(task.resting(r, 0.0, 0.0)) == ok
    joint.qvel[:] = 0
    task.fallen = False  # an upright start keeps the old rule, bit for bit
    for dz in (0.0, 0.002, 0.0020001, -0.0021):
        assert bool(task.resting(r, dz, 0.0)) == bool(Evaluator.resting(task, r, dz, 0.0)) == (abs(dz) <= 0.002)


def test_resting_on_another_object_is_not_success():
    env = lying(others=[("as02_b", 0.16, 1.2)])
    r, joint = env.r, env.r.data.joint("obj_1")
    joint.qpos[:3] = r.data.body("obj_2").xpos + [0.0, 0.0, 0.0315]
    env.task.goal = joint.qpos[:3].copy()  # exactly where it lies
    mj.mj_forward(r.model, r.data)
    for _ in range(12):
        info = env.step(r.desired)[4]
    assert env.task.touched == {"obj_1", "obj_2"} and env.task.speed(r) < 0.005
    assert info["foreign_contact"] and env.task.rest == 0 and info["reason"] == ""


# The script on another side ---------------------------------------------------


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("key", ["as01_u", "as02_a", "as02_b", "as02_c", "block_25g"])
def test_script_runs_on_every_side(key, side):
    spec = at_rest(posed(layout(key), SIDES[side], 0.02))[0]
    env = PickEnv(scene=spec, regrasp=True)
    result, _ = run(env)
    info = result[4]
    assert info["start"] == "fallen" and env.preroll == 0 and not info["early_contact"]
    if key == "as02_c":  # geometry allows the grip, the slip has to be seen and not refused
        assert info["reason"] == "time_limit" and env.task.grasped and env.task.peak < 0.02
    else:
        assert info["reason"] == "placed" and env.task.peak > 0.05


@pytest.mark.parametrize("side", ["pitch+90", "pitch-90"])
@pytest.mark.parametrize("wall", ["negative_wall", "positive_wall"])
def test_the_chosen_wall_comes_first(wall, side):
    """The pose from the user's screen: a U bracket standing on the ends of its walls' long side."""
    spec = at_rest(posed(layout("as01_u", yaw=0.84, grasp=wall), SIDES[side], 0.02))[0]
    grip = plan(spec).cfg["world"]["start"]["grip"]
    assert grip["wall"] == wall and grip["width_m"] == pytest.approx(0.01) and abs(grip["shift_m"]) <= 0.009
    (low, high), y = {"negative_wall": (-0.022, -0.012), "positive_wall": (0.012, 0.022)}[wall], grip["point_m"][1]
    assert low < y < high
    assert run(PickEnv(scene=spec, regrasp=True))[0][4]["reason"] == "placed"


def test_a_grip_is_found_without_physics(monkeypatch):
    spec = at_rest(posed(layout("as02_c"), SIDES["pitch+90"], 0.02))[0]
    SEEN.clear()

    def never(*_args, **_kwargs):
        raise AssertionError("a candidate must not be simulated")

    with monkeypatch.context() as patch:
        for name in ("mj_step", "mj_step1", "mj_step2"):
            patch.setattr(mj, name, never)
        built = plan(spec)
        assert plan(spec).cfg == built.cfg and len(SEEN) == 1
    # Script and policy leave from the same state, whatever the grip needs later.
    script, policy = PickEnv(scene=spec, regrasp=True), PickEnv(scene=spec, scripted=False)
    for env in (script, policy):
        env.reset(seed=0)
    np.testing.assert_array_equal(script.r.data.qpos, policy.r.data.qpos)
    np.testing.assert_array_equal(script.r.desired, policy.r.desired)
    assert describe(script.r) == describe(policy.r)


@pytest.mark.parametrize("key", ["as01_u", "block_25g"])
def test_regrasp_leaves_an_upright_target_alone(key):
    spec, runs = layout(key), []
    for extra in ({}, {"regrasp": True}):
        env = PickEnv(scene=spec, **extra)
        runs.append((run(env)[1], digest(env.r.cfg), env.task.report()))
    assert runs[0] == runs[1]
    for bad in ({"regrasp": True}, {"scene": spec, "regrasp": True, "scripted": False}):
        with pytest.raises(ValueError):
            PickEnv(**bad)
    with pytest.raises(ValueError, match="rest on the bench|upright"):
        PickEnv(scene=posed(spec, FLIPPED, 0.02))  # the default is as strict as before


def test_real_reasons_when_nothing_can_be_held():
    leaning = posed(layout("as02_a"), [np.sin(pi / 12), 0.0, 0.0, np.cos(pi / 12)])
    assert "안착" in Stage(leaning).problem
    crowd = layout("as02_a", yaw=0.0, others=[("as02_b", 0.16, 1.0 + 0.4 * i) for i in range(4)])
    crowd = posed(crowd, FLIPPED, 0.0)
    rows = [r["root_pose"] for r in crowd["instances"]]
    for row, (dx, dy) in zip(rows[1:], ((0.052, 0), (-0.052, 0), (0, 0.042), (0, -0.042)), strict=True):
        row["position_m"] = (np.array(rows[0]["position_m"]) + [dx, dy, 0.0]).tolist()
    stage = Stage(crowd)
    assert "손가락" in stage.problem and stage.robot  # a policy may still try
    far = at_rest(posed(layout("as02_a", at=(0.40, -0.34)), FLIPPED, 0.02))[0]
    assert any(t in Stage(far).problem for t in ("닿지", "관절"))


def test_bench_runs_the_script_on_another_side(ui, run_log):  # noqa: F811
    spec = at_rest(posed(layout("as01_u", yaw=0.84, grasp="negative_wall"), SIDES["pitch-90"], 0.02))[0]
    ui.show(Stage(spec).check())
    lab = ui.hud()["lab"]
    assert ui.stage.fallen and not ui.stage.problem and lab["runnable"]
    assert not lab["recordable"] and "기본 방향" in lab["record_note"] and not lab["transferable"]
    ends = np.array(lab["grip"]["faces"])
    assert lab["grip"]["shown"] and np.linalg.norm(ends[0] - ends[1]) == pytest.approx(0.01, abs=1e-6)
    ui.handle("record")
    assert "기본 방향" in ui.notice and not ui.busy and ui.state == EDIT
    seen = []
    for cmd in ("pause", ["retry"]):
        ui.command(cmd)
        ready(ui)
        assert ui.state == RUN and ui.r.tick == 0, ui.notice
        while not ui.paused:
            ui.advance()
        seen.append((ui.run["motion_sha256"], ui.run["initial_sha256"], ui.run["reason"]))
    assert seen[0] == seen[1] and seen[0][2] == "placed"
    ui.command("reset")
    assert ui.spec == spec
    for row in run_log():
        assert row["start"] == "fallen" and row["script_refusal"] is None and row["grip"]["wall"] == "negative_wall"
    ui.show(Stage(layout("as01_u")).check())
    lab = ui.hud()["lab"]
    assert lab["recordable"] and lab["record_note"] == "" and lab["transferable"]


# Bench ------------------------------------------------------------------------


def through(ui, step=16):
    while ui.state == FALL and not ui.paused:
        ui.follow(step)


def test_policy_run_drops_first(ui, shelf, run_log):  # noqa: F811
    spec = posed(layout("as02_a"), FLIPPED, 0.06)
    ui.show(Stage(spec).check())
    stage = ui.stage
    lab = ui.hud()["lab"]
    assert stage.problem and stage.fallen and not lab["runnable"]
    ui.handle("pause")
    assert "실행 불가" in ui.notice and ui.state == EDIT  # the script still refuses
    ui.command(["controller", FIRST])
    lab = ui.hud()["lab"]
    assert lab["runnable"] and lab["ood"] and lab["fallen"] and "orientation" in lab["domain"]["differences"]
    assert "스크립트 불가" in ui.hud()["detail"]

    ui.command("pause")
    ready(ui)
    assert ui.state == FALL and ui.drive and ui.env is None and ui.hud()["lab"]["preroll"]
    with pytest.raises(ValueError, match="물리 재생"):
        ui.command(["delete"])
    ui.command("reset")  # cancelled while it falls
    assert ui.state == EDIT and ui.stage is stage and ui.drive is ui.fall is None

    ui.command("pause")
    ready(ui)
    revision = ui.revision
    through(ui)
    assert ui.state == RUN and ui.r.tick == 0 and ui.revision == revision + 1 == ui.env.r.revision
    assert digest(ui.env.scene) == digest(settle(spec)[0])  # what was shown is what starts
    while not ui.paused:
        ui.advance()
    assert ui.run["reason"] == "placed", ui.notice
    run = dict(ui.run)
    ui.command(["retry"])
    ready(ui)
    through(ui, 7)
    while not ui.paused:
        ui.advance()
    keys = ("scene_sha256", "mjcf_sha256", "initial_sha256", "motion_sha256", "reason")
    assert {k: ui.run[k] for k in keys} == {k: run[k] for k in keys}
    ui.command("reset")
    assert ui.stage is stage and ui.spec == spec  # the raised layout, not the fallen one

    rows = run_log()
    assert [r["event"] for r in rows] == ["start", "end"] * 2
    for r in rows:
        assert r["ood"] is True and r["start"] == "fallen" and 200 < r["preroll_ticks"] <= 2000
        assert r["layout_sha256"] == stage.sha256 != r["scene_sha256"] and "떠 있" not in r["script_refusal"]
        assert "orientation" in r["differences"] and r["asset_mismatch"]["now"] == "as02_a"

    ui.command("pause")
    ready(ui)
    ui.suspend()  # another room opens in the middle of the drop
    assert ui.state == EDIT and ui.stage is stage and not shelf.alive and not ui.claimed


def test_the_episode_clock_starts_after_the_drop(ui, shelf):
    shelf.actions = [shelf.actions[0]] * 200  # never picks anything up
    ui.show(Stage(posed(layout("as02_a"), FLIPPED, 0.06)).check())
    ui.command(["controller", FIRST])
    ui.command("pause")
    ready(ui)
    through(ui)
    while not ui.paused:
        ui.advance()
    assert ui.run["reason"] == "time_limit" and ui.r.tick == 8000


def test_out_of_script_reach_still_runs_a_policy(ui, run_log):  # noqa: F811
    spec = layout("as02_a", at=(0.36, -0.34))
    with pytest.raises(ValueError, match="unreachable|limit"):
        PickEnv(scene=spec)
    ui.show(Stage(spec).check())
    assert ui.stage.problem and not ui.runnable()
    ui.command(["controller", FIRST])
    ui.command("pause")
    ready(ui)
    assert ui.state == RUN and ui.env.preroll == 0  # nothing would move, so nothing is replayed
    ui.advance()
    row = run_log()[0]
    assert row["start"] == "standing" and row["script_refusal"] and row["layout_sha256"] == row["scene_sha256"]


def test_preview_leaves_the_layout_alone(ui, monkeypatch):
    ui.command(["add", "as02_c"])
    ui.command(["add", "as02_a"])
    ui.command(["save", ""])
    ui.command(["spin", "obj_2", 0, 40, False])
    ui.command(["field", "obj_2", 2, 50])
    ui.command(["undo"])
    ui.command(["redo"])
    ui.command(["undo"])

    def baseline():
        return (ui.stage, ui.stage.sha256, digest(ui.spec), ui.selected, ui.file, ui.saved, ui.dirty(),
                list(ui.past), list(ui.future), ui.controller, ui.state)

    want = baseline()
    poses = ui.stage.data.qpos.copy()
    for ticks in (30, 10_000):  # in the middle and at the end
        for back in (["play"], "reset"):
            ui.command(["play"])
            assert ui.state == FALL and not ui.hud()["lab"]["editable"]
            ui.follow(ticks)
            assert ui.hud()["lab"]["keepable"] == (ticks > 30)
            for cmd in (["delete"], ["undo"], ["add", "as02_a"], ["new"], ["controller", FIRST]):
                ui.handle(cmd)
                assert ui.state == FALL
            ui.command(back)
            assert baseline() == want and ui.r is ui.stage
            np.testing.assert_array_equal(ui.stage.data.qpos, poses)
    ui.command(["play"])
    ui.follow(30)
    ui.command("pause")
    assert ui.paused
    with pytest.raises(ValueError, match="움직이고"):
        ui.command(["settle"])  # nothing is kept before it is quiet
    ui.command("step")
    assert ui.r.tick == 80
    ui.command("pause")
    through(ui)
    ui.command(["settle"])
    assert ui.state == EDIT and digest(ui.spec) == digest(settle(want[0].spec)[0])
    assert len(ui.past) == len(want[7]) + 1 and "안착 완료" in ui.notice
    ui.command(["undo"])
    assert ui.stage.sha256 == want[1]


def test_a_fall_off_the_bench_or_onto_the_arm_cannot_be_kept(ui, shelf):
    ui.command(["add", "as02_a"])
    stage, past = ui.stage, list(ui.past)
    ui.command(["play"])
    ui.fall.data.joint("obj_1").qvel[:3] = [-3.0, 0.0, 1.5]
    through(ui)
    assert ui.fall.done and "작업대 밖" in ui.notice and ui.fall.tick < 2000  # it stops at once
    assert not ui.hud()["lab"]["keepable"]
    ui.handle(["settle"])
    assert ui.state == FALL and ui.stage is stage
    ui.command(["play"])
    assert ui.stage is stage and ui.state == EDIT and list(ui.past) == past

    ui.command(["move", "obj_1", tf.world_to_godot([-0.65, -0.75, 1.0]).tolist()])
    ui.command(["lift", 230])
    hand = ui.stage.data.body("link5").xpos
    ui.command(["move", "obj_1", tf.world_to_godot([-0.82, hand[1], 1.0]).tolist()])
    stage = ui.stage
    ui.command(["play"])
    through(ui)
    assert "로봇에 닿아요" in ui.notice and not ui.keepable()
    ui.command("reset")
    assert ui.stage is stage
    ui.command(["controller", FIRST])
    ui.command("pause")  # a policy cannot start from it either
    ready(ui)
    assert ui.state == EDIT and "로봇에 닿아요" in ui.notice and not shelf.alive and not ui.claimed


def test_stage_and_policy_share_one_start(ui):
    """A free start changes labels and the arm start nowhere."""
    spec = posed(layout("as01_u"), ON_SIDE, 0.05)
    robot = Manipulator(compiled=compile_scene(spec, free=True), scripted=False)
    upright = Manipulator(compiled=compile_scene(layout("as01_u")))
    np.testing.assert_array_equal(robot.desired, upright.desired)
    ui.show(Stage(spec).check())
    np.testing.assert_array_equal(ui.stage.q, robot.desired)
    env = PickEnv(scene=spec, scripted=False)
    env.reset()
    np.testing.assert_array_equal(env.r.desired, robot.desired)
    assert abs(tf.rotation(env.scene["instances"][0]["root_pose"]["quat_xyzw"])[2, 2]) < np.cos(pi / 180)


# Window -----------------------------------------------------------------------


@pytest.mark.engine
def test_window_preview_and_free_start(tmp_path, monkeypatch, shelf, run_log):  # noqa: F811
    from bench_probe import studio

    from studio import Studio

    OUT.mkdir(parents=True, exist_ok=True)
    app = Studio(tmp_path / "session")
    ui = app.bench = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    tight = {}

    def fits(where):
        """Texts are read back while nothing moves, so a moving scene is held for a moment."""
        moving = ui.state != EDIT and not ui.paused
        if moving:
            desk.do("key", "Space")
            assert ui.paused
        desk.tick(2)
        tight[where] = desk.probe["tight"]
        seen = dict(desk.probe)
        if moving:
            desk.do("key", "Space")
        return seen

    with studio(app, tmp_path, monkeypatch) as desk:
        app.switch(desk.link, "bench")
        desk.tick(3)
        fits("empty")
        for label in ("status", "guide", "count"):
            desk.do("write", label, "W" * 60)
            assert desk.probe["measured"] == ["W" * 60]  # the check does see a cut text
        desk.do("asset", "as02_a")
        desk.do("press", "add")
        desk.do("asset", "as01_u")
        desk.do("press", "add")
        fits("edit")
        for name, index, value in (("obj_1", 3, 160.0), ("obj_1", 2, 70.0)):
            ui.command(["field", name, index, value])
            desk.tick(3)
        fits("script refused")
        stage, world = ui.stage, desk.probe["world"]
        assert desk.probe["labels"] == {"play": "물리 재생", "settle": "바로 안착", "run": "실행"}
        assert "run" in desk.probe["disabled"]

        desk.do("press", "play", n=2)
        assert ui.state == FALL and fits("falling")["labels"]["play"] == "원래대로"
        ticks = []
        while not ui.fall.done:
            desk.tick()
            ticks.append(desk.link.last_tick)
        assert len(set(ticks)) > 10 and max(np.diff(ticks)) <= 50  # seen as motion, not as a jump
        fits("preview end")
        assert desk.probe["labels"]["settle"] == "이 자세로 배치" and "settle" not in desk.probe["disabled"]
        desk.do("photo", str(OUT / "preview.png"))
        desk.do("press", "play")
        assert ui.stage is stage and ui.state == EDIT and desk.probe["world"] == world
        desk.do("press", "play")
        desk.until(lambda: ui.fall.done, limit=1000)
        desk.do("press", "settle")
        assert ui.state == EDIT and ui.stage.sha256 != stage.sha256 and "안착 완료" in desk.probe["notice"]
        # What it became can be run by the script, and the record button says why it cannot.
        assert ui.stage.fallen and not ui.stage.problem
        assert "run" not in desk.probe["disabled"] and "record" in desk.probe["disabled"]
        assert "기본 방향" in desk.probe["difference"]
        fits("script on another side")
        desk.do("photo", str(OUT / "another_side.png"))
        desk.do("press", "undo")
        assert ui.stage.sha256 == stage.sha256

        desk.do("controller", FIRST)
        desk.tick(3)
        assert "run" not in desk.probe["disabled"] and "넘어진 자세" in desk.probe["difference"]
        fits("policy, fallen")
        desk.do("photo", str(OUT / "fallen.png"))
        desk.do("press", "run", n=1)
        desk.until(lambda: ui.state == FALL, limit=5000)
        assert "멈추면" in fits("drop before the run")["guide"]
        desk.until(lambda: ui.state == RUN, limit=5000)
        desk.until(lambda: ui.r.tick >= 300, limit=1000)
        fits("running")
        desk.do("photo", str(OUT / "policy.png"))
        desk.until(lambda: ui.env.done or ui.run["reason"] == "error", limit=5000)
        fits("finished")
        for key in (SCRIPT, FIRST):
            desk.do("controller", key)
        long = dict(ui.current, asset={"trained": "block_25g", "now": "registered_part_with_a_long_name"})
        monkeypatch.setattr(ui, "current", long)
        fits("long asset name")
        assert "registered_part_with_a_long_name" in desk.probe["status"]
        ui.results = {"dual 17 · 1.1.0": "실패 time_limit   8.00 s", "M2 r20 seed 0": "실패 time_limit   8.00 s",
                      "스크립트": "성공   6.90 s"}
        fits("three results")
        desk.do("photo", str(OUT / "results.png"))
        desk.do("key", "R")
        assert ui.state == EDIT and ui.stage.sha256 == stage.sha256
    assert not any(tight.values()), tight
    assert run_log()[0]["ood"] is True and run_log()[0]["start"] == "fallen"


@pytest.mark.engine
@CUDA
def test_a_real_policy_starts_from_a_fallen_block(tmp_path, run_log):  # noqa: F811
    """It may fail. It has to run to the end, see the fallen block and leave the flags."""
    package = real("m2-")
    ui = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    try:
        ui.show(Stage(posed(layout("block_25g"), ON_SIDE, 0.05)).check())
        ui.command(["controller", package.key])
        ui.command("pause")
        ready(ui)
        assert ui.state == FALL, ui.notice
        through(ui)
        assert ui.state == RUN and ui.r.tick == 0
        while not ui.paused:
            ui.advance()
        assert ui.run["reason"] not in ("", "error"), ui.notice
        print("RESULT", ui.run["reason"], ui.r.tick, ui.run["report"], ui.env.task.peak)
    finally:
        ui.close()
    end = run_log()[-1]
    assert end["event"] == "end" and end["ood"] is True and end["start"] == "fallen" and end["preroll_ticks"] > 200
    assert end["differences"][0] == "orientation"
