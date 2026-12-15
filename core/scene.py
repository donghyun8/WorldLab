"""One JSON definition. The wire representation is derived, never hand-edited."""
import hashlib
import json
import math
import re
from pathlib import Path

from core import transforms as tf

DEFAULT = Path(__file__).resolve().parents[1] / "scenes" / "primitive.json"
SIZES = {"box": 3, "sphere": 1, "cylinder": 2, "plane": 2}
FACES = {s + a for s in "+-" for a in "XYZ"}


def vector(v, n):
    return (isinstance(v, list) and len(v) == n
            and all(type(x) in (int, float) and math.isfinite(x) for x in v))


def load(path=DEFAULT):
    scene = json.loads(Path(path).read_text(encoding="utf-8"))
    if "editable" in scene:
        # Predeclare the four free bodies before compilation. Studio remains unchanged.
        layout = scene
        scene = json.loads(Path(path).with_name(layout["studio"]).read_bytes())
        scene.update(scene_revision=layout["scene_revision"],build=layout)
        objects = {o["id"]:o for o in scene["objects"]}
        # Keep the decorative arm outside the editable volume in this preset.
        parked = layout["parked_arm"]
        if objects[parked["id"]]["role"] != "Visual Only":
            raise ValueError("Expected a decorative arm")
        objects[parked["id"]]["quat_xyzw"] = parked["quat_xyzw"]
        for name, props in layout["editable"].items():
            obj = objects[name]
            if obj["role"] == "Static Collision":
                obj.update(role="Interactive", mass_kg=props["mass_kg"], omega_local_rad_s=[0,0,0])
            elif obj["role"] != "Interactive":
                raise ValueError("invalid editable object")
    if "robot" in scene:
        robot = scene["robot"]
        scene = json.loads(Path(path).with_name(scene["studio"]).read_bytes())
        scene["robot"] = robot
        for part in robot["parts"]:
            static = part["parent"] == "base"
            role = "Static Collision" if static else "Interactive"
            xyz = [a+b for a,b in zip(robot["base_m"],part["offset"])] if static else part["offset"]
            scene["objects"].append(dict(part, role=role, position_m=xyz, quat_xyzw=[0,0,0,1],
                                         articulated=not static))
    for key in ("scene_revision", "timestep_ns"):
        if type(scene[key]) is not int or not 0 < scene[key] < 2**63:
            raise ValueError(key)
    for v in (scene["gravity_m_s2"], scene["preview"]["position_m"], scene["preview"]["target_m"]):
        if not vector(v, 3):
            raise ValueError("invalid vector")
    models = Path(__file__).resolve().parents[1] / "godot/models"
    assets = {}
    if any("asset" in obj for obj in scene["objects"]):
        assets = json.loads((models/"catalog.json").read_bytes())
    names = set()
    for obj in scene["objects"]:
        if "asset" in obj:
            key = obj["asset"]
            asset = assets[key]
            if not re.fullmatch("[a-z0-9_]+", key) or asset["glb"] != key+".glb":
                raise ValueError("invalid asset name")
            if hashlib.sha256((models/asset["glb"]).read_bytes()).hexdigest() != asset["sha256"]:
                raise ValueError("asset version mismatch")
            collision = asset["collision"]
            if (collision is None) != (obj["role"] == "Visual Only"):
                raise ValueError("collision role mismatch")
            obj.update(collision or {"shape": "visual"})
            obj.update(color="ffffff", semantic=asset["semantic"], asset_version=asset["version"])
        name, role, shape = obj["id"], obj["role"], obj["shape"]
        if not re.fullmatch("[A-Za-z][A-Za-z0-9_]*", name) or name in names or name == "world":
            raise ValueError(f"invalid or duplicate id: {name}")
        names.add(name)
        if role not in {"Interactive", "Static Collision", "Visual Only"}:
            raise ValueError(f"invalid role: {name}")
        q = obj["quat_xyzw"]
        size = obj.get("size_m")
        if shape == "mesh":
            vertices, faces = obj["vertices_m"], obj["triangles"]
            if (not vertices or not faces or not all(vector(v, 3) for v in vertices)
                    or not all(len(t) == 3 and len(set(t)) == 3 and
                               all(type(i) is int and 0 <= i < len(vertices) for i in t) for t in faces)):
                raise ValueError(f"invalid triangles: {name}")
        elif shape == "visual" and "asset" in obj:
            pass
        elif shape not in SIZES or not vector(size, SIZES[shape]) or min(size) <= 0:
            raise ValueError(f"invalid shape or size: {name}")
        if not vector(obj["position_m"], 3) or not vector(q, 4) or abs(math.hypot(*q)-1) > 1e-12:
            raise ValueError(f"invalid pose: {name}")
        if role == "Interactive" and not obj.get("articulated"):
            if (shape == "plane" or not vector([obj["mass_kg"]], 1) or obj["mass_kg"] <= 0
                    or not vector(obj["omega_local_rad_s"], 3)):
                raise ValueError(f"invalid free body: {name}")
        if "faces" in obj:
            if shape != "box" or set(obj["faces"]) != FACES or len(set(obj["faces"].values())) != 6:
                raise ValueError(f"expected six distinct box faces: {name}")
            colors = obj["faces"].values()
        else:
            colors = [obj["color"]]
        if not all(re.fullmatch("[0-9a-f]{6}", color) for color in colors):
            raise ValueError(f"invalid RGB: {name}")
    return scene


def visual(obj):
    result = {key: obj[key] for key in ("id", "shape", "role")}
    if "asset" in obj:
        result["asset"] = obj["asset"]
    elif obj["shape"] == "mesh":
        result["vertices"] = [tf.world_to_godot(v).tolist() for v in obj["vertices_m"]]
        # Input winding is outward counterclockwise. Godot uses clockwise.
        result["indices"] = [i for face in obj["triangles"] for i in reversed(face)]
    else:
        result["size"] = tf.godot_size(obj["shape"], obj["size_m"])
    if "faces" in obj:
        result["faces"] = [{"normal": tf.godot_normal(face), "color": color}
                           for face, color in obj["faces"].items()]
    else:
        result["color"] = obj["color"]
    if obj["role"] != "Interactive":
        result["pose"] = tf.godot_pose(obj["position_m"], obj["quat_xyzw"])
    return result
