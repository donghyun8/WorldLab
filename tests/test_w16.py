"""W1.6. Handles, typed poses, undo and what a turned object does on the mat."""

import os
from math import radians
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

pytest.importorskip("gymnasium")
from test_w13 import desk, do, hidden_workers, run_log, ui  # noqa: F401 - shared fixtures

from core import transforms as tf
from physics import scene_spec
from sdk.workbench import EDIT, GAP_M, RUN, from_angles, spun, to_angles, turned

OUT = Path(os.getenv("WORLDLAB_TEST_OUTPUT", "outputs")).resolve() / "W1/w16"
ASSETS = ["as01_u", "as02_a", "as02_b", "as02_c", "block_25g"]


def root(ui, name):
    if name == "goal":
        return ui.spec["task"]["goal_pose"]
    return next(r["root_pose"] for r in ui.spec["instances"] if r["id"] == name)


def turn_between(a, b):
    """Rotation vector in world axes, in degrees."""
    v = np.empty(3)
    mj.mju_mat2Quat(q := np.empty(4), (tf.rotation(b["quat_xyzw"]) @ tf.rotation(a["quat_xyzw"]).T).ravel())
    mj.mju_quat2Vel(v, q, 1.0)
    return np.degrees(v)


def test_angles_and_quaternions_agree():
    rng = np.random.default_rng(3)
    for q in rng.normal(size=(300, 4)):
        q /= np.linalg.norm(q)
        np.testing.assert_allclose(tf.rotation(from_angles(*to_angles(q))), tf.rotation(q), atol=1e-12)
        angle = rng.uniform(-3, 3)
        np.testing.assert_allclose(spun(q, [0, 0, 1], angle), turned(q, angle), atol=1e-14)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        mj.mju_axisAngle2Quat(d := np.empty(4), axis, angle)
        np.testing.assert_allclose(
            tf.rotation(spun(q, axis, angle)), tf.rotation(tf.from_mj_quat(d)) @ tf.rotation(q), atol=1e-12)
    for pitch in (90, -90):  # roll and yaw share an axis
        q = from_angles(20, pitch, 50)
        np.testing.assert_allclose(tf.rotation(from_angles(*to_angles(q))), tf.rotation(q), atol=1e-7)
        assert to_angles(q)[0] == 0


def test_edits_change_only_what_was_asked(ui, monkeypatch):  # noqa: F811
    monkeypatch.setattr(mj, "mj_step", lambda *a, **k: pytest.fail("an edit stepped physics"))
    do(ui, "add", "as02_a")
    do(ui, "add", "as01_u")
    old = root(ui, "obj_2")
    at = np.array(old["position_m"])
    # A handle sends 32-bit screen coordinates. Untouched components stay the stored ones.
    sent = tf.world_to_godot(at + [0.005, 0, 0]).astype(np.float32).tolist()
    do(ui, "place", "obj_2", sent)
    new = root(ui, "obj_2")
    assert new["position_m"][1:] == old["position_m"][1:] and new["quat_xyzw"] == old["quat_xyzw"]
    assert new["position_m"][0] == pytest.approx(at[0] + 0.005, abs=1e-6)
    do(ui, "place", "obj_2", tf.world_to_godot([*new["position_m"][:2], ui.stage.top - 0.05]).tolist())
    assert ui.stage.poses["obj_2"][2] == pytest.approx(GAP_M * 1000, abs=1e-9)  # the mat stops it
    for index, value in ((0, 210.0), (1, 80.0), (2, 40.0), (5, 33.0), (3, 20.0), (4, -35.0)):
        before = list(ui.stage.poses["obj_2"])
        do(ui, "field", "obj_2", index, value)
        after = ui.stage.poses["obj_2"]
        assert after[index] == pytest.approx(value, abs=1e-9)
        kept = [i for i in range(6) if i != index and not (i == 2 and index in (3, 4))]
        np.testing.assert_allclose(np.array(after)[kept], np.array(before)[kept], atol=1e-9)
    z = root(ui, "goal")["position_m"][2]
    do(ui, "place", "goal", tf.world_to_godot([*(ui.stage.origin + [0.2, -0.12]), 5.0]).tolist())
    do(ui, "field", "goal", 5, 30)
    do(ui, "spin", "goal", 2, -10, True)
    assert root(ui, "goal")["position_m"][2] == z and ui.stage.poses["goal"][5] == pytest.approx(20)


def test_refused_poses_keep_the_layout(ui):  # noqa: F811
    do(ui, "add", "as02_a")
    do(ui, "add", "as02_b")
    stage, revision, past = ui.stage, ui.revision, len(ui.past)
    other = root(ui, "obj_1")["position_m"]
    for cmd, text in (
        (["place", "obj_2", tf.world_to_godot(other).tolist()], "겹쳐요"),
        (["place", "obj_2", [0, float("nan"), 0]], "잘못된"),
        (["place", "obj_2", tf.world_to_godot([*other[:2], 3.0]).tolist()], "높이는"),
        (["field", "obj_2", 0, 5000], "작업대 밖"), (["field", "obj_2", 0, float("inf")], "숫자"),
        (["field", "obj_2", 3, 400], "각도는"), (["field", "goal", 3, 10], "목표는"),
        (["field", "", 0, 10], "고르세요"), (["spin", "goal", 0, 15, False], "목표는"),
        (["spin", "obj_2", 3, 15, False], "잘못된"), (["spin", "obj_9", 0, 15, False], "고르세요"),
    ):
        ui.handle(cmd)
        assert text in ui.notice, (cmd, ui.notice)
        assert ui.stage is stage and ui.revision == revision and len(ui.past) == past


@pytest.mark.parametrize("key", ASSETS)
def test_turning_never_sinks_or_lifts_off(ui, key):  # noqa: F811
    do(ui, "add", key)
    for settle in (False, True):
        for axis, angle, local in ((0, 35, False), (1, 90, True), (0, 180, False), (1, -50, False), (0, 90, True)):
            before = root(ui, "obj_1")
            way = tf.rotation(before["quat_xyzw"])[:, axis] if local else np.eye(3)[axis]
            do(ui, "spin", "obj_1", axis, angle, local)
            after = root(ui, "obj_1")
            R = tf.rotation(spun(before["quat_xyzw"], way, radians(angle)))
            np.testing.assert_allclose(tf.rotation(after["quat_xyzw"]), R, atol=1e-12)
            assert after["position_m"][:2] == before["position_m"][:2]
            assert ui.stage.corners("obj_1")[:, 2].min() == pytest.approx(ui.stage.top + GAP_M, abs=1e-9)
            if settle:
                do(ui, "settle")
    do(ui, "field", "obj_1", 3, 180)  # upside down, wherever it was
    do(ui, "field", "obj_1", 4, 0)
    do(ui, "settle")
    assert not ui.stage.problem and ui.hud()["lab"]["runnable"]  # lying still is not floating, W1.7 holds it there
    do(ui, "field", "obj_1", 3, 0)
    assert not ui.stage.problem


def test_undo_restores_the_exact_layout(ui, tmp_path):  # noqa: F811
    seen = [ui.stage.sha256]
    for cmd in (("add", "as01_u"), ("add", "as02_c"), ("spin", "obj_2", 0, 30, False), ("field", "obj_2", 5, 12.5),
                ("grasp",), ("settle",), ("delete",)):
        do(ui, *cmd)
        seen.append(ui.stage.sha256)
    assert len(set(seen)) == len(seen) == len(ui.past) + 1  # the first add also picks a target, one step
    for digest in reversed(seen[:-1]):
        do(ui, "undo")
        assert ui.stage.sha256 == digest == scene_spec.fingerprint(ui.spec)
    ui.handle(["undo"])
    assert "없어요" in ui.notice and ui.stage.sha256 == seen[0]
    for digest in seen[1:]:
        do(ui, "redo")
        assert ui.stage.sha256 == digest
    do(ui, "undo")
    assert ui.selected == "obj_2"  # the deleted object comes back selected
    do(ui, "spin", "obj_2", 2, 5, False)
    assert not ui.future and ui.hud()["lab"]["undo"] and not ui.hud()["lab"]["redo"]
    do(ui, "save", "")
    do(ui, "new")
    assert not ui.past
    do(ui, "open", "scene_001")
    assert not ui.past and not ui.dirty()


def test_grip_shows_the_faces_the_script_closes_on(ui):  # noqa: F811
    do(ui, "add", "as02_a")
    assert ui.hud()["lab"]["grip"]["count"] == 1
    do(ui, "new")
    do(ui, "add", "as01_u")
    first = ui.hud()["lab"]["grip"]
    do(ui, "grasp")
    second = ui.hud()["lab"]["grip"]
    assert (first["index"], second["index"], first["count"]) == (1, 2, 2)
    for grip in (first, second):
        a, b = np.array(grip["faces"])
        assert np.linalg.norm(a - b) == pytest.approx(0.010)
    assert np.linalg.norm(np.subtract(first["faces"], second["faces"])) > 0.03


@pytest.mark.engine
def test_handles_through_the_window(desk):  # noqa: F811
    """Every handle with the real mouse path. Python only sees what a release sends."""
    OUT.mkdir(parents=True, exist_ok=True)
    app, ui = desk.app, desk.app.bench
    app.switch(desk.link, "bench")
    desk.tick(3)
    for key in ("as02_a", "as01_u"):
        desk.do("asset", key)
        desk.do("press", "add")
    for index, value in ((0, 230.0), (1, -20.0), (5, 25.0)):
        do(ui, "field", "obj_2", index, value)
        desk.tick(3)  # the window follows one layout at a time
    assert desk.probe["fields"] == ["230.0", "-20.0", "0.1", "0.0", "0.0", "25.0"]
    assert desk.probe["choice"] == "" and desk.probe["sees_ghost"] == 1  # only the editing camera

    def edge_on(axis):
        view = np.subtract(root(ui, "obj_2")["position_m"], ui.stage.camera_pose("preview").position_m)
        return abs(view @ axis) / np.linalg.norm(view) <= 0.15

    def moved(handle, *amount, snap=True):
        old = root(ui, "obj_2")
        desk.pull(handle, *amount, snap=snap)
        new = root(ui, "obj_2")
        assert new is not old, (handle, ui.notice)
        return old, new

    # Moves, world and local. Only the named directions change.
    for local in (False, True):
        assert desk.probe["local"] == local
        axes = tf.rotation(root(ui, "obj_2")["quat_xyzw"]) if local else np.eye(3)
        for handle, amount in (("axis2", [0.03]), ("axis0", [0.015]), ("axis1", [-0.02]), ("plane2", [-0.015, 0.02]),
                               ("plane0", [0.01, 0.005]), ("plane1", [-0.005, 0.01])):
            i, want = int(handle[-1]), np.zeros(3)
            if handle.startswith("plane") and edge_on(axes[:, i]):
                desk.do("grab", handle, amount, True)
                assert desk.probe["holding"] == ""  # too thin to aim at, so it is not offered
                continue
            old, new = moved(handle, *amount)
            if handle.startswith("axis"):
                want[i] = amount[0]
            else:
                want[[(i + 1) % 3, (i + 2) % 3]] = amount
            got = np.subtract(new["position_m"], old["position_m"]) @ axes
            np.testing.assert_allclose(got, want, atol=1e-6, err_msg=handle)
            assert new["quat_xyzw"] == old["quat_xyzw"]
        desk.do("key", "X")

    old, new = moved("axis0", 0.0123, snap=False)
    assert new["position_m"][1:] == old["position_m"][1:]
    assert new["position_m"][0] - old["position_m"][0] == pytest.approx(0.0123, abs=2e-4)

    # Turns. The preview moves, the layout waits for the release and a right click drops it.
    desk.do("key", "E")
    assert desk.probe["tool"] == "turn"
    revision = ui.revision
    desk.do("grab", "ring0", [40], True)
    assert desk.probe["holding"] == "ring0" and desk.probe["ghost"] and ui.revision == revision
    desk.do("photo", str(OUT / "turning.png"))
    desk.do("release", 2)
    assert desk.probe["holding"] == "" and desk.probe["ghost"] is None and ui.revision == revision
    for local in (False, True):
        for i, angle in ((2, 20), (0, 35), (1, -25)):
            old = root(ui, "obj_2")
            axis = (tf.rotation(old["quat_xyzw"]) if local else np.eye(3))[:, i]
            thin = edge_on(axis)
            got = desk.pull(f"ring{i}", angle)
            if not thin:
                assert got == pytest.approx(angle, abs=1e-4)
            else:  # edge-on, the distance along the circle counts instead of the angle
                assert got * angle > 0 and got / 5 == pytest.approx(round(got / 5), abs=1e-4)
            np.testing.assert_allclose(turn_between(old, root(ui, "obj_2")), axis * got, atol=1e-4)
        desk.do("key", "X")

    # Resting objects stay on the mat, and the preview already shows that height.
    desk.do("press", "settle")
    desk.do("grab", "ring0", [30], True)
    ghost = desk.probe["ghost"]
    desk.do("release", 1)
    np.testing.assert_allclose(tf.godot_to_world(ghost), root(ui, "obj_2")["position_m"], atol=2e-4)
    assert ui.stage.poses["obj_2"][2] == pytest.approx(0.1, abs=1e-6)

    # Typed numbers are never shortcuts, and undo is exact.
    before = ui.stage.sha256
    desk.do("type", 5, "123")
    assert desk.probe["fields"][5] == "123" and ui.stage.sha256 == before
    desk.do("key", "Enter")
    assert ui.stage.poses["obj_2"][5] == pytest.approx(123) and desk.probe["fields"][5] == "123.0"
    desk.do("key", "Z", "ctrl")
    assert ui.stage.sha256 == before
    desk.do("key", "Y", "ctrl")
    assert ui.stage.poses["obj_2"][5] == pytest.approx(123)
    desk.do("type", 0, "we")
    desk.do("key", "Enter")
    assert desk.probe["fields"][0] == "%.1f" % ui.stage.poses["obj_2"][0] and desk.probe["tool"] == "turn"

    # The goal only slides and turns on the mat.
    desk.do("drag", "goal", tf.world_to_godot(root(ui, "goal")["position_m"]).tolist())
    assert ui.selected == "goal" and desk.probe["handles"] == ["ring2"]
    old = root(ui, "goal")
    desk.pull("ring2", 45)
    np.testing.assert_allclose(turn_between(old, root(ui, "goal")), [0, 0, 45], atol=1e-4)
    desk.do("key", "W")
    assert desk.probe["handles"] == ["axis0", "axis1", "plane2"]
    desk.pull("axis1", 0.01)
    assert root(ui, "goal")["position_m"][1] == pytest.approx(old["position_m"][1] + 0.01, abs=1e-6)

    # An overlap is refused and the object stays where it was.
    desk.do("drag", "obj_2", tf.world_to_godot(root(ui, "obj_2")["position_m"]).tolist())
    desk.do("photo", str(OUT / "moving.png"))
    revision = ui.revision
    desk.do("drag", "obj_2", tf.world_to_godot(root(ui, "obj_1")["position_m"]).tolist())
    assert "겹쳐요" in desk.probe["notice"] and ui.revision == revision

    desk.do("key", "Delete")
    assert ui.stage.names == ["obj_1"]
    desk.do("press", "undo")
    assert ui.stage.names == ["obj_1", "obj_2"] and ui.selected == "obj_2"
    desk.do("press", "target")
    assert desk.probe["choice"] == "잡을 벽  1 / 2"
    desk.do("press", "grasp")
    assert desk.probe["choice"] == "잡을 벽  2 / 2"
    for index in (3, 4):
        do(ui, "field", "obj_2", index, 0)
        desk.tick(3)
    desk.do("photo", str(OUT / "wall.png"))

    # Nothing can be edited while it runs.
    desk.do("press", "new")
    desk.do("press", "add")
    desk.do("press", "run")
    desk.until(lambda: ui.state == RUN or not ui.busy, limit=5000)
    assert ui.state == RUN, ui.notice
    sha = ui.stage.sha256
    desk.do("key", "Delete")
    assert "편집할 수 없어요" in ui.notice and ui.stage.sha256 == sha
    desk.do("key", "R")
    assert ui.state == EDIT and ui.stage.sha256 == sha
