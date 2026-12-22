"""W1.2. Saved scenes in PickEnv, any upright yaw, contact rules and old policies."""

import json
import os
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env

from core import transforms as tf
from core.transforms import world_to_godot
from physics import asset_registry as registry
from physics import scene_compile as sc
from physics import scene_spec
from physics.omx import FINGERS, scene
from robot_lab import RobotLab, SceneLayout
from sdk.demonstrate import Expert
from sdk.domain_diff import Domain, describe
from sdk.manipulator import Manipulator, trajectory
from sdk.pick import Evaluator, PickEnv, Reset
from sdk.scene_task import check_task, com_wrench
from tools.w1.equivalence import instance, make_scene

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = Path(os.environ.get("WORLDLAB_W1_PACKAGES", ROOT / "outputs"))
GRASPS = {
    "block_25g": "center", "as01_u": "positive_wall",
    "as02_a": "center", "as02_b": "center", "as02_c": "center",
}


@pytest.fixture(autouse=True)
def run_log(tmp_path, monkeypatch):
    monkeypatch.setattr("sdk.scene_task.RUNS", tmp_path / "robot-runs.jsonl")


def quat(yaw):
    return [0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]


def bench(radius, azimuth, height):
    base = scene()["omx"]["base_m"]
    return (np.array(base) + [
        -0.01125 + radius * np.cos(azimuth), radius * np.sin(azimuth), height]).tolist()


def layout(key, yaw=-0.34, goal_yaw=0.34, *, grasp=None, at=(0.205, -0.34), others=()):
    a = registry.load(key)
    rows = [instance("obj_1", a, bench(*at, a["support_m"] + 1e-4), quat(yaw))]
    for i, (name, radius, azimuth) in enumerate(others, 2):
        b = registry.load(name)
        rows.append(instance(f"obj_{i}", b, bench(radius, azimuth, b["support_m"] + 1e-4), quat(0)))
    goal = {"position_m": bench(0.205, 0.34, a["support_m"]), "quat_xyzw": quat(goal_yaw)}
    return make_scene(rows, {"target": "obj_1", "grasp": grasp or GRASPS[key], "goal_pose": goal})


def run(env, seed=0):
    env.reset(seed=seed)
    expert, motion = Expert(env), sha256()
    while not env.done:
        result = env.step(expert()[1])
        motion.update(env.r.data.qpos.tobytes() + env.r.data.qvel.tobytes())
    return result, motion.hexdigest()


def heading(r):
    R = r.data.body(r.payload).xmat.reshape(3, 3)
    return np.arctan2(R[1, 0], R[0, 0])


@pytest.mark.skipif(not (PACKAGES / "AS01/final1").is_dir(), reason="local AS-01 and AS-02 packages")
def test_frozen_mjcf():
    from tools.w1.canary import hashes

    assert hashes(PACKAGES) == json.loads((ROOT / "checks/frozen_mjcf.json").read_bytes())


def test_round_trip_is_identical(tmp_path):
    """G4, Python side. The saved file alone reproduces scene, model, state and motion."""
    spec = layout("as02_a", 0.8, -0.4, others=[("as01_u", 0.16, 1.2)])
    first = PickEnv(scene=spec)
    result, motion = run(first)
    assert result[4]["reason"] == "placed" and result[1] == 1.0
    file = tmp_path / "scene.json"
    stamp = scene_spec.save(spec, file)
    again = PickEnv(scene=scene_spec.load(file))
    again.reset(seed=99)  # a saved scene has nothing left to sample
    built = sc.compile_scene(scene_spec.load(file))
    assert again.r.cfg["world"]["scene_sha256"] == stamp == built.scene_sha256
    assert sc.compile_scene(spec).mjcf_sha256 == built.mjcf_sha256
    assert again.r.model.qpos0.tobytes() == first.r.model.qpos0.tobytes()
    revision = again.r.cfg["scene_revision"]
    assert run(again, 7)[1] == motion
    assert again.r.cfg["scene_revision"] == revision + 1
    assert again.r.data.qpos.tobytes() == first.r.data.qpos.tobytes()


@pytest.mark.parametrize("key,grasp,yaw,goal", [
    ("block_25g", "center", 0.8, 0.0), ("block_25g", "center", 3.1, 1.57),
    ("as01_u", "positive_wall", -1.57, 0.5), ("as01_u", "negative_wall", 2.6, -2.6),
    ("as02_a", "center", 1.57, 1.57), ("as02_b", "center", 0.0, 3.0),
])
def test_any_upright_yaw_is_placed(key, grasp, yaw, goal):
    env = PickEnv(scene=layout(key, yaw, goal, grasp=grasp))
    (_, reward, *_, info), _ = run(env)
    assert (reward, info["reason"]) == (1.0, "placed")
    assert not info["early_contact"] and not info["foreign_contact"]
    error = heading(env.r) - goal
    assert abs(np.arctan2(np.sin(error), np.cos(error))) < np.radians(2)


def test_low_friction_target_still_fails():
    env = PickEnv(scene=layout("as02_c", 0.8, 0.0))
    (_, reward, *_, info), _ = run(env)
    assert reward == 0.0 and info["reason"] == "time_limit" and not env.task.carried


def test_wrist_takes_the_short_way():
    for yaw in np.linspace(-3.1, 3.1, 5):
        for goal in np.linspace(-3.1, 3.1, 5):
            r = Manipulator(compiled=sc.compile_scene(layout("as02_a", float(yaw), float(goal))))
            assert r.wrist[0] == 0.0
            for got, want in zip(r.wrist[1:], (yaw, goal), strict=True):
                assert abs(np.sin(got - want)) < 1e-9  # the same jaw axis
            q = np.array([q for _, q, _ in trajectory(r)])
            assert abs(np.diff(q, axis=0)).max() < 0.06  # rad per 10 ms, no wrap inside a motion
            assert abs(q[0, 4]) < 0.1 and abs(q[130, 4]) < np.pi / 2 + 0.1


def test_unusable_targets_are_refused():
    base = layout("as02_a")

    def changed(edit):
        spec = json.loads(json.dumps(base))
        edit(spec["instances"][0]["root_pose"], spec["task"])
        return spec

    tilt = [0.0, float(np.sin(0.2)), 0.0, float(np.cos(0.2))]
    for edit, reason in (
        (lambda pose, task: pose.update(quat_xyzw=tilt), "upright"),
        (lambda pose, task: pose["position_m"].__setitem__(2, 1.0), "rest on the bench"),
        (lambda pose, task: task["goal_pose"]["position_m"].__setitem__(2, 1.0), "rest on the bench"),
        (lambda pose, task: pose["position_m"].__setitem__(0, -0.5), "unreachable|limit"),
    ):
        with pytest.raises(ValueError, match=reason):
            PickEnv(scene=changed(edit))
    # The tilted object may still stand in the scene, only not as the target.
    spec = changed(lambda pose, task: pose.update(quat_xyzw=tilt))
    assert sc.compile_scene(dict(spec, task=None)).model.nbody
    with pytest.raises(ValueError, match="task target"):
        PickEnv(scene=dict(base, task=None))
    with pytest.raises(ValueError, match="collision"):
        check_task(layout("as02_a", others=[("as02_b", 0.205, 0.30)]))
    for extra in ({"profile": Reset(0.01)}, {"partial": True}):
        with pytest.raises(ValueError, match="replaces"):
            PickEnv(scene=base, **extra)


def test_observation_contract():
    spec = layout("as02_c", 0.8, others=[("as01_u", 0.16, 1.2)])
    env = PickEnv(scene=spec, privileged=True)
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=1)
    assert set(PickEnv(scene=spec).reset()[0]) == {"state"} and info == {"tick": 0}
    assert obs["state"].shape == (20,) and obs["privileged"].shape == (10,)
    r = env.r
    body, asset = r.data.body("obj_1"), registry.load("as02_c")
    R = body.xmat.reshape(3, 3)
    np.testing.assert_allclose(obs["privileged"][:3], spec["instances"][0]["root_pose"]["position_m"], atol=1e-12)
    np.testing.assert_allclose(obs["com"], body.xpos + R @ asset["inertial"]["com_m"], atol=1e-9)
    assert np.linalg.norm(obs["com"] - obs["privileged"][:3]) > 0.005  # origin is not the CoM
    np.testing.assert_allclose(tf.rotation(obs["grasp_frame"][3:]), R, atol=1e-9)
    for row, pose in zip(spec["instances"], obs["objects"], strict=True):
        np.testing.assert_allclose(pose[:3], row["root_pose"]["position_m"], atol=1e-12)
    assert [b.name for b in r.observe().bodies][-2:] == ["obj_2", "obj_1"]
    u = PickEnv(scene=layout("as01_u", 0.8), privileged=True).reset()[0]
    offset = u["grasp_frame"][:3] - u["privileged"][:3]
    np.testing.assert_allclose(offset, [-0.017 * np.sin(0.8), 0.017 * np.cos(0.8), 0.024], atol=1e-6)
    # The original profile path keeps its keys and evaluator.
    old = PickEnv(privileged=True)
    assert set(old.reset(seed=1)[0]) == {"state", "privileged"} and type(old.task) is Evaluator
    assert set(old.step(old.r.desired)[4]) == {"tick", "reason"}


def test_early_contact_ends_at_the_first_closing_command():
    env = PickEnv(scene=layout("as02_a"))
    env.reset()
    task, r = env.task, env.r
    r.desired = r.desired.copy()
    r.tick = 5000  # a slow policy is not early because of a clock
    assert task.before_closing(r)
    r.desired[5] = 0.95 * r.p["open_rad"]
    assert task.before_closing(r)
    r.desired[5] = 0.5 * r.p["open_rad"]
    assert not task.before_closing(r)
    r.desired[5] = r.p["open_rad"]
    assert not task.before_closing(r)  # only the first closing counts
    # A real push with open fingers.
    env.reset()
    q = env.r.ik(np.array(env.r.data.body("obj_1").xpos) + [0.0, 0.0, 0.0], closing_yaw=1.2)
    for _ in range(12):
        info = env.step(np.r_[q, env.r.p["open_rad"]])[4]
    assert info["early_contact"]


def test_foreign_contact_is_recorded():
    # A neighbour 1 mm beside the target, outside the closing direction.
    spec = layout("as02_a", 0.0, 0.0, at=(0.205, 0.0))
    a = registry.load("as02_b")
    x, y, z = spec["instances"][0]["root_pose"]["position_m"]
    spec["instances"].append(instance("obj_2", a, [x + 0.051, y, z], quat(0)))
    env = PickEnv(scene=spec)
    env.reset()
    info = env.step(env.r.desired)[4]
    assert info["foreign_contact"] is False and info["neighbor_shift_m"] < 0.001
    env.r.data.joint("obj_1").qvel[0] = 1.0
    for _ in range(4):
        info = env.step(env.r.desired)[4]
    assert info["foreign_contact"] is True and info["neighbor_shift_m"] > 0.001
    assert info["reason"] == "" and not info["early_contact"]


def test_stacking_on_another_object_is_not_success():
    env = PickEnv(scene=layout("as02_a", others=[("as02_b", 0.16, 1.2)]))
    env.reset()
    task, r = env.task, env.r
    task.arrived = True
    other = r.data.body("obj_2").xpos.copy()
    task.goal = other + [0.0, 0.0, 0.03]  # exact height, position and speed
    r.data.joint("obj_1").qpos[:3] = task.goal + [0.0, 0.0, 1e-5]
    r.data.joint("obj_1").qpos[3:] = r.data.joint("obj_2").qpos[3:]
    r.data.joint("obj_1").qvel[:] = 0
    mj.mj_forward(r.model, r.data)
    for _ in range(12):
        info = env.step(r.desired)[4]
    assert abs(r.data.body("obj_1").xpos[2] - task.goal[2]) < 0.002
    assert task.rest == 0 and info["foreign_contact"] and info["reason"] == ""


def test_settle_speed_uses_origin_and_com():
    env = PickEnv(scene=layout("as02_c", 0.7))
    env.reset()
    r, dof = env.r, env.r.data.joint("obj_1")
    com = np.array(registry.load("as02_c")["inertial"]["com_m"])
    dof.qvel[:] = [0, 0, 0, 0, 0, 1.0]
    assert env.task.speed(r) == pytest.approx(np.hypot(*com[:2]), rel=1e-6)
    R = r.data.body("obj_1").xmat.reshape(3, 3)
    dof.qvel[:3] = -np.cross(R @ [0, 0, 1.0], R @ com)  # still CoM, moving origin
    assert env.task.speed(r) == pytest.approx(np.hypot(*com[:2]), rel=1e-6)


def test_wrench_balances_about_the_com():
    env = PickEnv(scene=layout("as02_c", 0.7))
    env.reset()
    for _ in range(20):
        env.step(env.r.desired)
    r = env.r
    total = com_wrench(r)
    weight = r.model.body_mass[r.payload_id] * 9.81
    np.testing.assert_allclose(total[:3], [0, 0, weight], atol=0.01 * weight)
    np.testing.assert_allclose(total[3:], 0, atol=0.01 * weight * 0.0049)


def test_orientation_is_compared():
    span = {"radius_m": [0.1, 0.3], "yaw_rad": [-1.0, 1.0]}
    now = describe(Manipulator())
    region = {
        "id": "r", "independent": True, "goal": span,
        "block": dict(span, mass_kg=now["mass_kg"], color=now["color"]),
        "contact_policy": now["contact_policy"], "pair_friction": now["pair_friction"],
        "lighting": None,
    }
    for yaw, expected in ((-0.34, []), (-0.34 + np.pi, []), (0.3, ["orientation"])):
        r = Manipulator(compiled=sc.compile_scene(layout("block_25g", float(yaw))))
        row = Domain([region]).inspect((0.2, 0), (0.2, 0), describe(r))
        assert row["differences"] == expected and "asset" not in row
    r = Manipulator(compiled=sc.compile_scene(layout("as02_c")))
    row = Domain().inspect((0.2, 0), (0.2, 0), describe(r))
    assert row["asset"] == {"trained": "block_25g", "now": "as02_c"} and row["status"] == "unknown"


def test_robot_desk_accepts_a_saved_scene():
    lab = RobotLab(SceneLayout(layout("as01_u", 0.8, others=[("as02_a", 0.16, 1.2)])))
    assert lab.current["asset"]["now"] == "as01_u" and not lab.offer_patch()
    ring = next(o for o in lab.scene["objects"] if o["id"] == "placement_ring")
    assert ring["position_m"][2] == pytest.approx(0.9525 + 0.00025, abs=1e-9)
    ids = [o["instance_id"] for o in lab.scene["objects"]]
    assert len(set(ids)) == len(ids) and lab.r.ids["obj_1"] == 320
    x, y, z = bench(0.19, -0.5, 0)
    moved = lab.rebuild(["move", "block", world_to_godot([x, y, z]).tolist()])
    pose = moved.layout.spec["instances"][0]["root_pose"]
    np.testing.assert_allclose(pose["position_m"], [x, y, 0.9526], atol=1e-6)
    assert pose["quat_xyzw"] == quat(0.8) and moved.layout.edited
    with pytest.raises(ValueError):
        lab.rebuild(["move", "block", lab.area["goal"]])
    assert moved.rebuild("reset").area == moved.area
    moved.command("pick")
    moved.advance(80)
    assert moved.r.tick == 800 and moved.hud()["lab"]["domain"]["asset"]["now"] == "as01_u"


@pytest.mark.engine
@pytest.mark.skipif(os.getenv("WORLDLAB_CUDA") != "1", reason="requires local CUDA and Godot")
@pytest.mark.parametrize("name", ["omx-dual-17/1.1.0", "m2-"])
def test_old_policies_run_on_every_asset(name):
    """G7 without the Studio window. Real packages, real sensor worker, five assets."""
    from sdk.policy_package import Registry

    package = next((p for k, p in Registry().scan().items() if k.startswith("package/" + name)), None)
    if package is None:
        pytest.skip("local ACT packages required")

    def files():
        return {p: sha256(p.read_bytes()).hexdigest() for p in package.path.rglob("*") if p.is_file()}

    before, lab = files(), None
    try:
        for key in GRASPS:
            new = RobotLab(SceneLayout(layout(key, others=[("as02_b", 0.16, 1.2)])), package, lab)
            if lab:
                lab.close()
            lab = new
            for _ in range(3):
                lab.advance(1)
            assert lab.result == "" and lab.r.tick == 150, lab.notice
            changed = lab.current.get("asset")
            assert (changed is None) == (key == "block_25g"), key
            if changed:
                assert changed["now"] == key and lab.current["status"] == "outside"
            assert "other_objects" in lab.current["differences"]
            pair = lab.read()
            assert set(pair) == {"wrist", "fixed"} or set(pair) == {"wrist", "preview"}
    finally:
        if lab:
            lab.close()
    assert files() == before
    assert set(FINGERS) == {"link6", "link7"}
