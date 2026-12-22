"""Same commands through the frozen and the registered path. MuJoCo CPU only.

    python -m tools.w1.equivalence OUT [--packages outputs]
"""

import argparse
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

from core import transforms as tf
from physics import asset_registry as registry
from physics import scene_compile as sc
from physics.omx import scene, target
from physics.scene_spec import ROBOT, SCHEMA, WORKSPACE
from sdk.grasp_task import measure, state
from sdk.manipulator import Manipulator, trajectory
from verify_grasp import CASES, case

ASSETS = {
    "positive_wall": ("as01_u", "AS01/final1"), "negative_wall": ("as01_u", "AS01/final1"),
    "A": ("as02_a", "AS02/build1/A"), "B": ("as02_b", "AS02/build1/B"),
    "C": ("as02_c", "AS02/build1/C"),
}


def instance(name, asset, position, quat, **extra):
    return {"id": name, "asset": registry.reference(asset), "overrides": extra,
            "root_pose": {"position_m": list(position), "quat_xyzw": list(quat)}}


def make_scene(rows, task=None, stamp=None):
    return {"schema": SCHEMA, "workspace": WORKSPACE, "robot": {"profile": ROBOT},
            "contact_policy": stamp or sc.policy()[1], "instances": rows, "task": task}


def pick_scene(asset, cfg, grasp, stamp=None, others=()):
    """The registered twin of one frozen pick layout."""
    p, obj = cfg["omx"], cfg["objects"][-1]
    yaw = p.get("goal_yaw_rad", p["yaw_rad"])
    goal = {"position_m": target(p, True, asset["support_m"]).tolist(),
            "quat_xyzw": [0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))]}
    row = instance("obj_1", asset, obj["position_m"], obj["quat_xyzw"])
    return make_scene([row, *others], {"target": "obj_1", "grasp": grasp, "goal_pose": goal}, stamp)


def block_variant(cfg, root):
    """verify_grasp variants are verification inputs. They never become scene fields."""
    obj = cfg["objects"][-1]
    asset = registry.load("block_25g")
    table, stamp = deepcopy(sc.policy())
    if obj["mass_kg"] != asset["inertial"]["mass_kg"] or obj["size_m"][1] != 0.032:
        from physics.materials import inertia

        asset.pop("sha256")
        half = np.array(obj["size_m"]) / 2
        v = np.sign(asset["hulls"][0]["vertices"]) * half
        for shape in (asset["visual"], *asset["hulls"]):
            shape["vertices"] = v.tolist()
        asset["inertial"].update(
            mass_kg=obj["mass_kg"], diagonal_kg_m2=[float(x) for x in inertia(obj)[:3]])
        asset["grasp_frames"]["center"]["faces_y_m"] = [-float(half[1]), float(half[1])]
        asset["version"] = "0.0.1"
        registry.publish(asset, root)
        asset = registry.load("block_25g", "0.0.1", root)
    else:
        registry.publish({k: v for k, v in asset.items() if k != "sha256"}, root)
    slide, torsion, roll = obj["friction"]
    if slide != 0.8:
        for side in ("rubber_mat", "rubber_pad"):
            table["pairs"]["p1b_payload/" + side]["approximation"]["values"] = [
                slide, slide, torsion, roll, roll]
        stamp = {"id": table["id"], "sha256": registry.digest(table)}
    return sc.build(pick_scene(asset, cfg, "center", stamp), root, sc.workspace(cfg), (table, stamp))


def replay(r, plan, initial):
    """Drive with recorded commands from one identical robot state."""
    import mujoco as mj

    qpos, desired = initial
    r.data.qpos[r.qadr] = qpos
    r.desired = desired.copy()
    r.data.ctrl[:] = desired
    mj.mj_forward(r.model, r.data)
    motion, rows, path = sha256(), [], []

    def log(w):
        motion.update(w.data.qpos.tobytes() + w.data.qvel.tobytes())
        rows.append(state(w, phase))
        path.append(w.data.body(w.payload).xpos.copy())

    for phase, q, grip in plan:
        r.command(q, grip)
        r.advance(log)
    return {"motion": motion.hexdigest(), "path": np.array(path), **measure(r, rows)}


def compare(old, new):
    plan = []
    for phase, q, grip in trajectory(old):
        q = q.copy()
        q[4] += old.p.get("test_roll_rad", 0.0)
        plan.append((phase, q, grip))
    initial = old.data.qpos[old.qadr].copy(), old.desired.copy()
    a, b = replay(old, plan, initial), replay(new, plan, initial)
    return {
        "bits_equal": a["motion"] == b["motion"], "frozen_motion_sha256": a["motion"],
        "success": [a["success"], b["success"]], "failed": [a["failed"], b["failed"]],
        "peak_mm": abs(a["peak_lift_mm"] - b["peak_lift_mm"]),
        "final_mm": abs(a["final_error_mm"] - b["final_error_mm"]),
        "path_mm": float(1000 * np.linalg.norm(a["path"] - b["path"], axis=1).max()),
        "values": {k: [a[k], b[k]] for k in ("peak_lift_mm", "final_error_mm", "slip_mm")},
    }


def block_case(name, root):
    cfg = scene() if name == "repeat0" else case(name)
    return Manipulator(cfg), Manipulator(compiled=block_variant(cfg, root))


def asset_case(name, packages):
    key, folder = ASSETS[name]
    frame = name if "wall" in name else "center"
    cfg = scene(package=Path(packages) / folder, grasp=frame)
    cfg["omx"]["squeeze_rad"] = 0.008
    new = sc.compile_scene(pick_scene(registry.load(key), cfg, frame))
    return Manipulator(cfg), Manipulator(compiled=new)


if __name__ == "__main__":
    import tempfile

    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--packages", type=Path, default=Path("outputs"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in ("repeat0", *CASES, *ASSETS):
        with tempfile.TemporaryDirectory() as root:
            pair = asset_case(name, a.packages) if name in ASSETS else block_case(name, Path(root))
        result[name] = row = compare(*pair)
        print(name, row["bits_equal"], row["success"], *(f"{row[k]:.2e}" for k in ("peak_mm", "final_mm", "path_mm")), flush=True)
        (a.out / "equivalence.json").write_text(json.dumps(result, indent=1))
