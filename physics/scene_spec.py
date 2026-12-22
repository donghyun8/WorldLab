"""Saved bench layout shared by Studio and Python. Always a resting, tick-zero scene."""

import json
import re
from copy import deepcopy
from pathlib import Path

import numpy as np

from physics.asset_registry import SLUG, array, digest, require

SCHEMA = "worldlab.scene/1"
WORKSPACE = "omx_bench/1"
ROBOT = "omx_f/1"
MAX_OBJECTS = 8
NAME = re.compile("obj_([1-9][0-9]{0,3})")
TARGET_ID = 320  # UINT16 label used by every earlier pick dataset


def pose(row):
    require(set(row) == {"position_m", "quat_xyzw"}, "pose fields")
    p = array(row["position_m"], (3,))
    q = array(row["quat_xyzw"], (4,))
    require(abs(np.linalg.norm(q) - 1) <= 1e-10, "unit quaternion required")
    return {"position_m": p.tolist(), "quat_xyzw": q.tolist()}


def order(name):
    match = NAME.fullmatch(name)
    require(match, "instance id must be obj_<number>")
    return int(match[1])


def canonical(spec):
    """Declaration order affects the solver. Sort by instance number, never edit history."""
    spec = deepcopy(spec)
    require(
        set(spec) == {"schema", "workspace", "contact_policy", "instances", "task", "robot"}
        and spec["schema"] == SCHEMA
        and spec["workspace"] == WORKSPACE
        and spec["robot"] == {"profile": ROBOT},
        "scene schema",
    )
    require(set(spec["contact_policy"]) == {"id", "sha256"}, "contact policy reference")
    rows = spec["instances"]
    require(len(rows) <= MAX_OBJECTS, f"scene limit is {MAX_OBJECTS} objects")
    for row in rows:
        require(set(row) == {"id", "asset", "root_pose", "overrides"}, "instance fields")
        require(set(row["asset"]) == {"id", "version", "sha256"}, "asset reference")
        row["root_pose"] = pose(row["root_pose"])
        extra = row["overrides"]
        require(set(extra) <= {"mass_scale", "surface", "source"}, "unknown override")
        if extra:
            require(isinstance(extra.get("source"), str) and extra["source"].strip(), "override source")
            require(len(extra) > 1, "empty override")
        if "mass_scale" in extra:
            require(
                type(extra["mass_scale"]) in (int, float) and 0.01 <= extra["mass_scale"] <= 100,
                "mass scale",
            )
        if "surface" in extra:
            require(isinstance(extra["surface"], str) and SLUG.fullmatch(extra["surface"]), "surface")
    rows.sort(key=lambda r: order(r["id"]))
    names = [r["id"] for r in rows]
    require(len(set(names)) == len(names), "duplicate instance id")
    task = spec["task"]
    if task is not None:
        require(set(task) == {"target", "grasp", "goal_pose"}, "task fields")
        require(task["target"] in names, "task target is not in the scene")
        task["goal_pose"] = pose(task["goal_pose"])
    return spec


def labels(spec):
    """Unique instance IDs. The task target keeps the historical payload label."""
    target = spec["task"]["target"] if spec["task"] else None
    others = [r["id"] for r in spec["instances"] if r["id"] != target]
    result = {n: TARGET_ID + 1 + i for i, n in enumerate(others)}
    if target:
        result[target] = TARGET_ID
    return result


def fingerprint(spec):
    return digest(canonical(spec))


def save(spec, file):
    spec = canonical(spec)
    file = Path(file)
    temp = file.with_name(file.name + ".writing")
    temp.write_text(
        json.dumps(dict(spec, sha256=digest(spec)), indent=1, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )
    temp.replace(file)
    return digest(spec)


def load(file):
    spec = json.loads(Path(file).read_bytes())
    stamp = spec.pop("sha256", None)
    require(stamp == digest(spec), "changed scene file")
    result = canonical(spec)
    require(digest(result) == stamp, "scene file is not canonical")
    return result
