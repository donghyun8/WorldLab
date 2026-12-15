"""Independent reference convention. Do not import production transforms here."""
from collections import defaultdict
from dataclasses import replace
from itertools import product
import json
import math
import time

import mujoco as mj
import numpy as np
import pytest

from core import scene
from core.ipc import connect, ProtocolError
from physics.world import World

pytestmark = pytest.mark.engine
METRES = 1e-6
RADIANS = 1e-6


def reference_g(p):
    # Construct by physical directions, independently of the production basis.
    forward, left, up = p
    return np.array([-left, up, -forward])


def check_pose(node, position, R, peaks, camera=False):
    # Godot local right, up, backward, expressed in the REP-103 object frame.
    axes = np.eye(3) if camera else [[0, -1, 0], [0, 0, 1], [-1, 0, 0]]
    expected = np.column_stack([reference_g(R @ axis) for axis in axes])
    actual = np.asarray(node["columns"]).T
    pos_err = np.linalg.norm(reference_g(position) - node["origin"])
    assert pos_err < METRES
    assert np.linalg.norm(actual.T @ actual - np.eye(3)) < 1e-6
    assert abs(np.linalg.det(actual) - 1) < 1e-6
    relative = expected.T @ actual
    s = np.linalg.norm(relative - relative.T) / math.sqrt(8)
    angle = math.atan2(s, (relative.trace() - 1) / 2)
    assert angle < RADIANS
    peaks["position_m"] = max(peaks["position_m"], pos_err)
    peaks["rotation_rad"] = max(peaks["rotation_rad"], angle)


def check_marker(world, node, obj, peaks, absolute_tip=None):
    geom = world.data.geom("marker")
    R = geom.xmat.reshape(3, 3)
    size = world.model.geom("marker").size
    np.testing.assert_allclose(2*size, obj["size_m"], atol=1e-14, rtol=0)
    check_pose(node, geom.xpos, R, peaks)
    # Match actual mesh coordinates and incident face colors, never nearest world points.
    actual = defaultdict(list)
    assert len(node["corners"]) == 24
    for local, global_point, color in node["corners"]:
        actual[tuple(np.sign(local))].append((local, global_point, color))
    assert len(actual) == 8
    for sign in product([-1, 1], repeat=3):
        local = size * sign
        expected = geom.xpos + R @ local
        group = actual[tuple(np.sign(reference_g(local)))]
        expected_colors = {obj["faces"][("+" if s > 0 else "-") + axis]
                           for s, axis in zip(sign, "XYZ")}
        assert len(group) == 3 and {v[2] for v in group} == expected_colors
        for vertex, point, _ in group:
            assert np.linalg.norm(reference_g(local) - vertex) < METRES
            err = np.linalg.norm(reference_g(expected) - point)
            assert err < METRES
            peaks["vertex_m"] = max(peaks["vertex_m"], err)
            if sign == (1, 1, 1) and absolute_tip is not None:
                np.testing.assert_allclose(expected, absolute_tip, rtol=0, atol=1e-12)
                assert np.linalg.norm(reference_g(absolute_tip) - point) < METRES


def changed_manifest(tmp_path):
    data = scene.load()
    data["scene_revision"] += 1
    box, floor, post, beacon = data["objects"]
    box.update(position_m=[-.4, .3, 1.8], size_m=[.54, .27, .81],
               quat_xyzw=(np.array([2, -3, 4, 5])/np.sqrt(54)).tolist())
    post.update(position_m=[1.5, .5, .6], size_m=[.24, 1.2], quat_xyzw=[.5, .5, .5, .5])
    floor.update(size_m=[7, 5])
    beacon.update(position_m=[2.5, -.5, 2.3], size_m=[.21])
    data["objects"].append(dict(beacon, id="ball", role="Interactive", size_m=[.12],
                                position_m=[1, -1, 1.5], mass_kg=.25, omega_local_rad_s=[2, 1, -1]))
    path = tmp_path / "variant.json"
    path.write_text(json.dumps(data))
    return scene.load(path)


@pytest.mark.parametrize("changed", [False, True], ids=["cube", "manifest-edit"])
def test_draw_and_compare(tmp_path, changed):
    cfg = changed_manifest(tmp_path) if changed else scene.load()
    world = World(cfg)
    model, d = world.model, world.data
    marker, floor, post, beacon = cfg["objects"][:4]
    assert model.ngeom == (4 if changed else 3)
    assert model.nbody == (3 if changed else 2)
    assert model.geom("floor").bodyid[0] == model.geom("post").bodyid[0] == 0
    assert mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "beacon") == -1
    assert mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "beacon") == -1
    np.testing.assert_array_equal(model.geom("floor").size[:2]*2, floor["size_m"])
    radius, height = post["size_m"]
    np.testing.assert_array_equal(model.geom("post").size[:2], [radius, height/2])
    peaks = defaultdict(float)
    contacts = 0
    last_draw = -1
    # q=(1,2,3,4)/sqrt(30) and (2,-3,4,5)/sqrt(54) give rational matrices.
    tip = [-.615, .145, 2.23] if changed else [.31, .295, 2.05]
    with connect(cfg) as link:
        ticks = [0, 1, 2, *range(5, 501, 5)]
        for index, tick in enumerate(ticks):
            snap = world.observe(tick - world.tick)
            reply = link.apply(snap)
            assert reply["draw"] > last_draw
            last_draw = reply["draw"]
            assert reply["tag"] == {"request_id": str(index + 1), "simulation_tick": str(tick),
                                    "scene_revision": "2" if changed else "1"}
            assert snap.time_ns == tick * 2_000_000
            delta = abs(d.time - tick * .002)
            assert delta < 1e-12
            peaks["clock_s"] = max(peaks["clock_s"], delta)
            nodes = reply["nodes"]
            assert set(nodes) == {o["id"] for o in cfg["objects"]}
            assert [b.name for b in snap.bodies] == (["marker", "ball"] if changed else ["marker"])
            for body in snap.bodies:
                np.testing.assert_allclose(body.pose.position_m, body.joint_pose.position_m, rtol=0, atol=1e-12)
                np.testing.assert_allclose(body.pose.quat_xyzw, body.joint_pose.quat_xyzw, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(body.qvel, d.joint(body.name).qvel)
            check_marker(world, nodes["marker"], marker, peaks, tip if tick == 0 else None)
            for obj in [floor, post]:
                geom = d.geom(obj["id"])
                np.testing.assert_array_equal(geom.xpos, obj["position_m"])
                if changed and obj is post:
                    np.testing.assert_allclose(geom.xmat.reshape(3, 3),
                                               [[0, 0, 1], [1, 0, 0], [0, 1, 0]], rtol=0, atol=1e-12)
                check_pose(nodes[obj["id"]], geom.xpos, geom.xmat.reshape(3, 3), peaks)
            check_pose(nodes["beacon"], beacon["position_m"], np.eye(3), peaks)
            check_pose(reply["preview"], d.cam_xpos[0], d.cam_xmat[0].reshape(3, 3), peaks, camera=True)
            if changed:
                assert model.geom("ball").size[0] == .12
                check_pose(nodes["ball"], d.geom("ball").xpos, d.geom("ball").xmat.reshape(3, 3), peaks)
                assert np.linalg.norm(np.array(nodes["ball"]["size"]) - .24) < METRES
            length, width = floor["size_m"]
            for name, kind, size in [("floor", "PlaneMesh", [width, 0, length]),
                                     ("post", "CylinderMesh", [2*radius, height, 2*radius]),
                                     ("beacon", "SphereMesh", np.full(3, 2*beacon["size_m"][0]))]:
                assert nodes[name]["mesh"] == kind
                assert np.linalg.norm(np.array(nodes[name]["size"]) - size) < METRES
            contacts += int(d.ncon > 0)
            if tick == 100:
                assert d.ncon == 0
                assert d.body("marker").xpos[2] < marker["position_m"][2]
                assert np.linalg.norm(d.joint("marker").qpos[3:] - model.qpos0[3:7]) > .1
        assert contacts > 0
        print(json.dumps(dict(gpu=reply["gpu"], variant=changed, observations=len(ticks),
                              contact_observations=contacts, max_errors=peaks)))


def test_live_timeout():
    cfg = scene.load()
    world = World(cfg)
    with connect(cfg) as link:
        link.apply(world.observe())
        link.timeout = 1e-6  # deliberately shorter than one process/draw cycle
        start = time.perf_counter()
        with pytest.raises(TimeoutError):
            link.apply(world.observe(1))
        print("live timeout_s", time.perf_counter() - start)
        assert link.last_tick == 0 and link.sock.fileno() == -1


def test_live_int64_and_rejected_repeat():
    cfg = scene.load()
    cfg["scene_revision"] = 2**63 - 1
    world = World(cfg)
    with connect(cfg) as link:
        snap = world.observe()
        reply = link.apply(snap)
        assert reply["tag"]["scene_revision"] == "9223372036854775807"
        with pytest.raises(ProtocolError, match="stale"):
            link.apply(snap)
        # A wrong set of dynamic IDs causes Godot to close, with no acknowledgement.
        with pytest.raises(ConnectionError):
            link.apply(replace(world.observe(1), bodies=()))
        assert link.last_tick == 0
