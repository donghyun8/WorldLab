import json
from dataclasses import FrozenInstanceError
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from core import scene, transforms as tf
from physics.world import World, mjcf


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def test_axes_and_handedness():
    for R in (tf.B, tf.C, tf.B.T, tf.C.T):
        close(R.T @ R, np.eye(3))
        close(np.linalg.det(R), 1.)
    for axis, g, optical in zip(np.eye(3), [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
                                [[1, 0, 0], [0, -1, 0], [0, 0, -1]]):
        close(tf.world_to_godot(axis), g)
        close(tf.godot_to_world(g), axis)
        close(tf.engine_to_optical(axis), optical)
        close(tf.optical_to_engine(optical), axis)
    close(tf.world_to_godot([3, -2, 5]), [2, 5, -3])


def test_xyzw():
    q = np.array([1., 2., 3., 4.]) / np.sqrt(30)
    close(tf.to_mj_quat(q), np.array([4., 1., 2., 3.]) / np.sqrt(30))
    close(tf.rotation(q), np.array([[2, -10, 11], [14, 5, 2], [-5, 10, 10]]) / 15)
    rng = np.random.default_rng(103)
    qs = rng.normal(size=(1024, 4))
    qs /= np.linalg.norm(qs, axis=1)[:, None]
    error = max(np.linalg.norm(tf.from_mj_quat(tf.to_mj_quat(v)) - v) for v in qs)
    print("max quaternion roundtrip", error)
    assert error < 1e-7


def test_rigid_column_order():
    T_a_from_b = tf.rigid(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]), [1, 2, 3])
    T_b_from_c = tf.rigid(np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]), [2, 1, -1])
    T = tf.compose(T_a_from_b, T_b_from_c)
    close(tf.point(T, [1, 2, 3]), [3, 5, 4])
    close(tf.point(tf.inverse(T), [3, 5, 4]), [1, 2, 3])


@pytest.mark.parametrize("bad", [{"id": "floor"}, {"size_m": [-1., 2., 3.]},
                                  {"quat_xyzw": [1, 2, 3, 4]}, {"role": "unknown"},
                                  {"faces": {}}, {"mass_kg": 0}, {"position_m": [0, 0, np.nan]}])
def test_reject_invalid_manifest(tmp_path, bad):
    data = scene.load()
    data["objects"][0].update(bad)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        scene.load(path)


def test_derived_state_before_and_after_forward():
    # Only this diagnostic reads stale fields. Attach off-centre probes in the test model.
    tree = ET.fromstring(mjcf(scene.load()))
    body = tree.find("worldbody/body")
    ET.SubElement(body, "site", name="probe", pos="0.3 0.3 0.3")
    ET.SubElement(body, "camera", name="probe", pos="0.3 0.3 0.3")
    model = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))
    d = mj.MjData(model)
    d.qvel[:] = [0.4, -0.7, 1., 1.1, -1.7, 2.3]
    mj.mj_forward(model, d)
    initial = d.qpos.copy()
    mj.mj_step(model, d)
    close(d.body("marker").xpos, initial[:3])
    close(d.body("marker").xquat, initial[3:])
    close(d.site("probe").xpos, [.31, .295, 2.05])
    close(d.camera("probe").xpos, [.31, .295, 2.05])
    stale_pos = np.linalg.norm(d.body("marker").xpos - d.qpos[:3])
    stale_quat = np.linalg.norm(d.body("marker").xquat - d.qpos[3:])
    assert stale_pos > 0 and stale_quat > 0
    integrated = d.qpos.copy(), d.qvel.copy(), d.time
    mj.mj_forward(model, d)
    close(d.qpos, integrated[0])
    close(d.qvel, integrated[1])
    assert d.time == integrated[2]
    close(d.body("marker").xpos, d.qpos[:3])
    close(d.body("marker").xquat, d.qpos[3:])
    close(d.geom("marker").xpos, d.qpos[:3])
    # Independent quaternion-vector formula in the native qpos order.
    w, x, y, z = d.qpos[3:]
    u = np.array([x, y, z])
    p = np.full(3, .3)
    tip = d.qpos[:3] + p + 2 * np.cross(u, w*p + np.cross(u, p))
    close(d.site("probe").xpos, tip)
    close(d.camera("probe").xpos, tip)
    print("pre-forward position_m, quat_L2", stale_pos, stale_quat,
          "post-forward", np.linalg.norm(d.body("marker").xpos - d.qpos[:3]),
          np.linalg.norm(d.body("marker").xquat - d.qpos[3:]))


def test_snapshot_is_independent_and_current():
    world = World(scene.load())
    start = world.observe()
    old = repr(start)
    with pytest.raises(FrozenInstanceError):
        start.simulation_tick = 5
    with pytest.raises(TypeError):
        start.bodies[0].qvel[0] = 5
    for n in [1, 7, 35, 100]:
        s = world.observe(n)
        b = s.bodies[0]
        tick = s.simulation_tick
        dt = .002
        assert s.time_ns == tick * 2_000_000
        close(world.data.time, tick * dt)
        # Semi-implicit Euler with no contact and constant gravity.
        close(b.pose.position_m, [.25, -.125, 1.75 - 9.81 * dt**2 * tick * (tick+1) / 2])
        close(b.qvel, [0, 0, -9.81 * dt * tick, 1.1, -1.7, 2.3])
        close(b.joint_pose.position_m, b.pose.position_m)
        close(b.joint_pose.quat_xyzw, b.pose.quat_xyzw)
        close(s.preview.position_m, [-3.2, -2.4, 2.3])
    assert repr(start) == old
    world.data.qpos[:3] = [-1, 2, 3]
    world.data.qvel[:] = 0
    b = world.observe().bodies[0]
    close(b.pose.position_m, [-1, 2, 3])
    close(b.qvel, np.zeros(6))
    assert repr(start) == old
