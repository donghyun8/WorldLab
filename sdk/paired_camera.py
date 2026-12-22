"""One snapshot and one worker transaction for the wrist and fixed preview cameras."""

from contextlib import contextmanager
from math import cos, pi, sin

import numpy as np

from core.ipc import ProtocolError, connect
from sdk.rgb_pair_io import CAMERAS, SIZE
from sensors.camera import MODES, capture, request
from spike_c import CLIP

GOAL = "placement_ring"


def visual_scene(env):
    """The visible annulus has no collision geom and never changes the MuJoCo scene."""
    return ring_scene(env.r, env.task.goal)


def ring_radii(robot):
    if "world" in robot.cfg:
        # The placement point is the asset origin, which need not be the centre.
        radius = np.linalg.norm(np.array(robot.obj["vertices_m"])[:, :2], axis=1).max()
    else:
        radius = np.linalg.norm(robot.obj["size_m"][:2]) / 2
    inner = radius + 0.0015
    return inner, inner + 0.010


def ring_scene(robot, goal):
    cfg = robot.cfg
    center = goal.copy()
    # 0.25 mm above table to avoid coplanar z-fighting. Inner edge clears block diagonal.
    center[2] += 0.00025 - robot.grasp.rest_z
    inner, outer = ring_radii(robot)
    n = 48
    points = [
        [r * cos(2 * pi * i / n), r * sin(2 * pi * i / n), 0.0]
        for i in range(n)
        for r in (inner, outer)
    ]
    faces = []
    for i in range(0, 2 * n, 2):
        j = (i + 2) % (2 * n)
        faces.extend([[i, i + 1, j + 1], [i, j + 1, j]])
    obj = {
        "id": GOAL,
        "instance_id": max(o["instance_id"] for o in cfg["objects"]) + 1,
        "position_m": center.tolist(),
        "quat_xyzw": [0, 0, 0, 1],
        "shape": "mesh",
        "role": "Visual Only",
        "vertices_m": points,
        "triangles": faces,
        "material": [],
        "color": "54ff90",
    }
    if any(o["id"] == GOAL for o in cfg["objects"]):
        raise ValueError("duplicate placement ring")
    return dict(cfg, objects=[*cfg["objects"], obj])


def pair_request(scene, uid, audit=False):
    return dict(
        request(
            scene,
            "forward_plus",
            uid,
            SIZE,
            CLIP,
            lit=True,
            binary=True,
            camera_id=CAMERAS[0],
            modes=MODES if audit else MODES[:1],
        ),
        physical=True,
    )


@contextmanager
def paired_camera(env, *, audit=False, wrist_only=False):
    scene = visual_scene(env)
    uid = env.uid
    cfg = pair_request(scene, uid, audit)
    with connect(scene, renderer="forward_plus", worker=True, timeout=30) as link:

        def read():
            if uid != env.uid:
                raise ProtocolError("new episode needs new calibrated scene")
            if wrist_only:
                return {"wrist": capture(link, env.r.observe("wrist"), cfg)}
            wrist, fixed = (env.r.observe(k) for k in CAMERAS)
            return capture(link, wrist, cfg, second=fixed)

        read.engine_pid = lambda: link.engine_pid
        yield read
