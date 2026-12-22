"""Checks and diagnostics for one scripted pick. No learning runtime, no renderer."""

import json
from functools import lru_cache
from time import time_ns

import mujoco as mj
import numpy as np

from core.ipc import ROOT
from physics.omx import FINGERS, LINKS
from physics.scene_compile import compile_scene
from physics.scene_spec import canonical
from sdk.manipulator import Manipulator, trajectory


RUNS = ROOT / "captures/robot-runs.jsonl"


def log_run(**row):
    """One line per event of a saved-scene run in Studio, whoever controls the robot."""
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    with RUNS.open("a", encoding="utf8") as f:
        f.write(json.dumps(dict(at_ns=time_ns(), **row), allow_nan=False) + "\n")


def validate_path(r):
    """Run the actual scripted sequence on an isolated state. No edits to the live episode."""
    from copy import copy

    sim = copy(r)
    sim.data = mj.MjData(r.model)
    sim.reset()
    entities = [
        sim.geom_entities[sim.model.geom(i).name] for i in range(sim.model.ngeom)
    ]
    table = sim.cfg["contact_policy"]["roles"]["WorkSurface"]
    moved = {sim.payload, *LINKS}

    def collision_check(robot):
        for c in robot.data.contact:
            if c.dist > 0:
                continue
            pair = {entities[c.geom1], entities[c.geom2]}
            if pair == {sim.payload, table} or not pair & moved:
                continue  # other objects may rest on the bench or on each other
            if (
                sim.payload in pair
                and pair.intersection(FINGERS)
                and phase not in ("ready", "approach", "align")
            ):
                continue
            raise ValueError(f"collision during {phase}: {sorted(pair)}")

    for phase, q, grip in trajectory(sim):
        sim.command(q, grip)
        sim.advance(collision_check)
    return sim.tick


@lru_cache(maxsize=32)
def _checked(text):
    return validate_path(Manipulator(compiled=compile_scene(json.loads(text))))


def check_task(spec):
    """Refuse a target whose registered approach is unreachable or collides. Once per layout."""
    return _checked(json.dumps(canonical(spec), sort_keys=True))


def com_wrench(r):
    """Contact force and moment on the target about its world CoM. Diagnostic only."""
    total, wrench = np.zeros(6), np.zeros(6)
    center = r.data.xipos[r.payload_id]
    for i, c in enumerate(r.data.contact):
        a, b = r.model.geom_bodyid[c.geom]
        if r.payload_id not in (a, b):
            continue
        mj.mj_contactForce(r.model, r.data, i, wrench)
        axes = c.frame.reshape(3, 3)
        sign = 1 if b == r.payload_id else -1
        force = sign * axes.T @ wrench[:3]
        total[:3] += force
        total[3:] += sign * axes.T @ wrench[3:] + np.cross(c.pos - center, force)
    return total
