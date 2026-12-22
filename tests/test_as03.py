"""Same-tick contact probes and registered OMX-F fixtures, actual MuJoCo and Godot."""

import shutil
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from physics.grasp import closing_command, pad_gap
from physics.omx import scene
from sdk.grasp_balance import balance, cone_usage, sample
from sdk.manipulator import Manipulator, trajectory
from sdk.pick import Evaluator
from tools.as03.verify import configure, fk_errors, run


def probe(floor="plane", height=0.020):
    level = -0.01 if floor == "box" else 0
    model = mj.MjModel.from_xml_string(f"""
        <mujoco><option cone="elliptic" timestep=".001" gravity="0 0 -9.81"/>
        <default><geom condim="6"/></default><worldbody>
        <geom name="support" type="{floor}" pos="0 0 {level}" size=".1 .1 .01"/>
        <body name="payload" pos="0 0 {height}"><freejoint/>
        <geom name="sphere" type="sphere" size=".01" mass=".1"/></body>
        </worldbody></mujoco>""")
    return model, mj.MjData(model)


def test_first_contact_needs_forward():
    m, d = probe(height=0.0101)
    d.qvel[2] = -0.2
    mj.mj_step(m, d)
    assert not d.ncon and d.xipos[1, 2] > 0.01 > d.qpos[2]
    t = d.time
    mj.mj_step1(m, d)
    assert d.ncon == 1 and d.xipos[1, 2] == d.qpos[2] and d.qacc[2] < 0
    mj.mj_forward(m, d)
    assert d.time == t and d.qacc[2] > 0
    row = balance(m, d, 1, np.zeros(3))
    assert row["force"][2] > 0.981
    assert np.linalg.norm(row["force_residual"]) < 1e-9


@pytest.mark.parametrize("floor,side", [("plane", 2), ("box", 1)])
def test_force_sign(floor, side):
    m, d = probe(floor)
    origin = np.array([0.003, 0.002, 0.0])
    mj.mj_forward(m, d)
    free = balance(m, d, 1, origin)
    np.testing.assert_allclose(free["a_com"], [0, 0, -9.81], atol=1e-12)
    assert not free["contacts"] and not free["force"].any()
    mj.mj_step(m, d, nstep=1000)
    mj.mj_forward(m, d)
    held = balance(m, d, 1, origin)
    assert held["contacts"][0]["side"] == side
    np.testing.assert_allclose(held["force"], [0, 0, 0.981], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        held["moment_origin"], [-0.001962, 0.002943, 0], atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(held["origin_residual"], 0, atol=1e-10)
    d.xfrc_applied[1, 0] = 1.0
    with pytest.raises(ValueError, match="only gravity"):
        balance(m, d, 1, origin)


def test_eta():
    mu = np.array([0.8, 0.8, 0.0005, 0.00008, 0.00008])
    assert cone_usage(np.zeros(6), mu) is None
    # 0.6 in translation and 0.8 in torsion jointly use the whole cone.
    assert cone_usage(np.array([2, 0.96, 0, 0.0008, 0, 0]), mu) == pytest.approx(1.0)
    assert cone_usage(np.r_[2, mu * 2], mu) == pytest.approx(np.sqrt(5))
    with pytest.raises(ValueError):
        cone_usage(np.zeros(6), mu * 0)


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    import os

    from tools.as01.build import SAMPLE, build
    from tools.as02.build import build as build_boxes

    temp = tmp_path_factory.mktemp("as03")
    u = Path(os.environ.get("WORLDLAB_AS01", temp / "u"))
    boxes = Path(os.environ.get("WORLDLAB_AS02", temp / "boxes"))
    if "WORLDLAB_AS01" not in os.environ:
        build(SAMPLE, "mm", 1000.0, u)
    if "WORLDLAB_AS02" not in os.environ:
        build_boxes(boxes)
    return u, boxes


def test_integrity(assets, tmp_path):
    u, boxes = assets
    with pytest.raises(ValueError, match="unregistered"):
        scene(package=u, grasp="center")
    shutil.copytree(boxes / "B", tmp_path / "B")
    (tmp_path / "contacts.json").write_text("{}")
    with pytest.raises(ValueError, match="policy mismatch"):
        scene(package=tmp_path / "B")


@pytest.mark.parametrize("key", ["A", "B", "C", "positive_wall", "negative_wall"])
def test_registration(assets, key):
    u, boxes = assets
    wall = "wall" in key
    r = configure(u if wall else boxes / key, key if wall else "center")
    m, d = r.model, r.data
    assert m.npair == (21 if wall else 7)
    assert len(set(m.pair_geom1) | set(m.pair_geom2)) == (10 if wall else 8)
    assert r.grasp.width == pytest.approx(0.01 if wall else 0.04)
    assert r.grasp.rest_z == pytest.approx(0 if wall else 0.015)
    assert m.body_mass[r.payload_id] == pytest.approx(
        0.03328 if wall else 0.030 if key == "A" else 0.1
    )
    assert np.all(m.pair_dim == 6)
    np.testing.assert_allclose(m.pair_friction[:, 0], 0.1 if key == "C" else 0.8)
    initial = d.qpos.copy()
    command = closing_command(r, 0)
    assert closing_command(r, 0.008) == pytest.approx(command - 0.008)
    with pytest.raises(ValueError):
        closing_command(r, command + 0.01)
    assert np.array_equal(initial, d.qpos)
    fk_errors(r, list(trajectory(r)))
    d.qpos[r.qadr[-2:]] = [command, -command]
    mj.mj_forward(m, d)
    assert pad_gap(m, d) == pytest.approx(r.grasp.width, abs=1e-10)
    r.reset()
    assert np.array_equal(initial, d.qpos)


def test_eccentric_spinning(assets):
    _, boxes = assets
    r = configure(boxes / "C", "center")
    m, d = r.model, r.data
    j = d.joint(r.payload)
    j.qpos[2] += 0.30
    j.qpos[3:] = np.array([1.0, 2.0, -3.0, 4.0]) / np.sqrt(30)
    j.qvel[3:] = [2.0, -3.0, 4.0]
    mj.mj_forward(m, d)
    row = sample(r, "flight")
    np.testing.assert_allclose(row["a_com"], m.opt.gravity, atol=1e-11)
    R = d.body(r.payload).xmat.reshape(3, 3)
    np.testing.assert_allclose(
        row["alpha"], R @ d.qacc[m.body_dofadr[r.payload_id] + 3 :][:3], atol=1e-10
    )
    assert np.linalg.norm(row["alpha"]) > 0.1
    assert np.linalg.norm(row["moment_residual"]) < 1e-10
    assert np.linalg.norm(row["origin_residual"]) < 1e-10


@pytest.mark.engine
def test_wall_multihull(assets, tmp_path):
    r = configure(assets[0], "positive_wall")
    slow, fast = Evaluator(r), Evaluator(r)
    fast.keep_contacts = False

    def compare(w):
        slow.contacts.clear()
        slow.tick(w)
        fast.tick(w)
        assert (slow.grasped, slow.early_contact, slow.held) == (
            fast.grasped,
            fast.early_contact,
            fast.held,
        )

    for phase, q, g in trajectory(r):
        if phase == "lift":
            break
        r.command(q, g)
        r.advance(compare)
    assert slow.grasped and not slow.early_contact
    r.reset()
    metrics = run(r, tmp_path / "wall")
    assert metrics["phases"]["grasp"]["dual_ticks"] > 0
    assert metrics["ticks"] == 4000
    assert metrics["first_contact"]["link6"] != metrics["first_contact"]["link7"]


@pytest.mark.parametrize("speed", [0.1, 1.0])
def test_torque_split_and_sliding_surface(speed):
    m, d = probe(height=0.0099)
    d.qvel[:] = [speed, 2 * speed, 0.0, 1.0, -1.0, 0.5]
    mj.mj_forward(m, d)
    row = balance(m, d, 1, np.array([0.01, 0.02, 0.0]))
    h = row["contacts"][0]
    assert np.linalg.norm(h["torsion"]) > 0 and np.linalg.norm(h["rolling"]) > 0
    assert abs(h["rolling"] @ h["normal"]) < 1e-12
    assert np.linalg.norm(np.cross(h["normal"], h["torsion"])) < 1e-12
    # Independent check from generalized world force and torque at the center.
    f = d.qfrc_constraint[:3]
    tau = d.qfrc_constraint[3:] - np.cross(d.contact[0].pos - d.xipos[1], f)
    expected = (
        np.linalg.norm([f[0], f[1], tau[2] / 0.005, tau[0] / 0.0001, tau[1] / 0.0001])
        / f[2]
    )
    assert h["eta"] == pytest.approx(expected, abs=1e-10)
    if speed == 1.0:
        assert h["eta"] == pytest.approx(1.0)
    else:
        assert 0 < h["eta"] < 1
    # Body axes coincide with world at the initial pose.
    np.testing.assert_allclose(
        row["moment_com"], d.qfrc_constraint[3:], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(row["origin_residual"], 0.0, atol=1e-10)


def test_mixed_dimensions_rejected(assets):
    cfg = scene(package=assets[1] / "B")
    cfg["objects"][-1]["mass_kg"] = 0.105
    with pytest.raises(ValueError, match="inconsistent"):
        Manipulator(cfg)


@pytest.mark.engine
def test_contact_gap_is_not_lift(assets, tmp_path):
    from tools.as03.loads import analyze

    robot = configure(assets[1] / "C", "center")
    folder = tmp_path / "low"
    result = run(robot, folder)
    assert result["first_air_tick"] is not None
    assert result["post_lift_dual"] is None
    assert result["peak_height_mm"] < 50
    assert result["first_pad_loss"] is not None
    loads = analyze(folder)
    assert loads["grasp"]["pad_z_upper_N"] < loads["grasp"]["weight_N"]
