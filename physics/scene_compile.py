"""Scene spec to one MuJoCo model. Deterministic XML in memory, no temporary files.

Fixed geometry and the robot come unchanged from the frozen P1-B assembler. Registered
objects are declared before the robot, in canonical order. See docs/W1_ASSET_SCENE.md.
"""

import json
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from math import atan2, cos, hypot, radians, sin
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from core import transforms as tf
from physics import asset_registry as registry
from physics.asset_registry import digest, require
from physics.contact_policy import between, resolve
from physics.omx import FINGERS, LINKS, assemble, scene, target
from physics.scene_spec import canonical, labels
from physics.world import numbers

POLICY = Path(__file__).resolve().parents[1] / "assets/world_contacts.json"
MAX_HULLS = 24
UPRIGHT = cos(radians(1))  # a settled object keeps a tiny tilt
REST_M = 0.001  # resting height tolerance of the target and its goal
MAX_PAIRS = 420  # 24 hulls x 7 targets + 252 between eight three-hull objects


@dataclass(frozen=True)
class Compiled:
    model: mj.MjModel
    cfg: dict
    pairs: list
    xml: str
    scene_sha256: str
    mjcf_sha256: str


def policy():
    table = json.loads(POLICY.read_bytes())
    return table, {"id": table["id"], "sha256": digest(table)}


def workspace(cfg):
    """Robot and fixed bench without any payload, from the unmodified legacy assembler."""
    cfg = deepcopy(cfg)
    cfg["objects"] = [o for o in cfg["objects"] if o["id"] != "block"]
    roles = cfg.pop("contact_policy")["roles"]
    del cfg["usd_block"]
    root = ET.fromstring(assemble(cfg))
    files = {}
    for node in root.find("asset"):
        if node.get("file"):
            file = Path(node.get("file"))
            files[file.name] = file.read_bytes()
            node.set("file", file.name)
    return cfg, roles, ET.tostring(root, encoding="unicode"), files


@lru_cache(maxsize=1)
def standard():
    """Mesh bytes and the parsed bench are read once per process."""
    return workspace(scene())


def effective(asset, extra):
    """Apply recorded overrides to a copy. Mass scales the whole tensor about a fixed CoM."""
    row = asset["inertial"]
    k = extra.get("mass_scale", 1)
    return dict(
        asset,
        surface=extra.get("surface", asset["surface"]),
        inertial=row if k == 1 else dict(
            row, mass_kg=row["mass_kg"] * k,
            diagonal_kg_m2=[v * k for v in row["diagonal_kg_m2"]],
        ),
    )


def add_mesh(root, name, obj):
    ET.SubElement(
        root.find("asset"), "mesh", name=name,
        vertex=numbers(np.ravel(obj["vertices"]).tolist()),
        face=numbers(np.ravel(obj["faces"]).tolist()),
    )


def add_body(root, index, row, asset, friction):
    name = row["id"]
    body = ET.Element(
        "body", name=name, pos=numbers(row["root_pose"]["position_m"]),
        quat=numbers(tf.to_mj_quat(row["root_pose"]["quat_xyzw"])),
    )
    root.find("worldbody").insert(index, body)
    ET.SubElement(body, "freejoint", name=name)
    inertial = asset["inertial"]
    ET.SubElement(
        body, "inertial", mass=str(inertial["mass_kg"]), pos=numbers(inertial["com_m"]),
        quat=numbers(tf.to_mj_quat(inertial["principal_quat_xyzw"])),
        diaginertia=numbers(inertial["diagonal_kg_m2"]),
    )
    key = asset["asset_id"] + "_" + asset["version"].replace(".", "_")
    if root.find(f"asset/mesh[@name='{key}_visual']") is None:
        add_mesh(root, key + "_visual", asset["visual"])
        for i, hull in enumerate(asset["hulls"]):
            add_mesh(root, f"{key}_{i}", hull)
    ET.SubElement(
        body, "geom", name=name + "_visual", type="mesh", mesh=key + "_visual",
        group="5", contype="0", conaffinity="0",
    )
    c = asset["contact"]
    for i in range(len(asset["hulls"])):
        ET.SubElement(
            body, "geom", name=f"{name}_{i}", type="mesh", mesh=f"{key}_{i}", group="3",
            condim=str(c["condim"]), friction=numbers(friction),
            solref=numbers(c["solref"]), solimp=numbers(c["solimp"]),
        )


def contact_rows(objects, targets, table):
    """Canonical order: object, target, hull. Then object pairs, hull by hull."""
    for name, asset in objects.items():
        for geom, role in targets.items():
            rule = resolve(table, asset["surface"], role)
            for i in range(len(asset["hulls"])):
                yield (f"{name}_{i}", geom), ("Prop", role), rule, asset["contact"]
    for (a, first), (b, second) in combinations(objects.items(), 2):
        require(first["contact"] == second["contact"], "different contact softness")
        rule = between(table, first["surface"], second["surface"])
        for i, j in product(range(len(first["hulls"])), range(len(second["hulls"]))):
            yield (f"{a}_{i}", f"{b}_{j}"), ("Prop", "Prop"), rule, first["contact"]


def check_pairs(xml, rows):
    """Explicit pairs bypass masks, so inspect resolved defaults before trusting them."""
    spec = mj.MjSpec.from_string(xml)
    geoms = {g.name: g for g in spec.geoms}
    excluded = {frozenset((e.bodyname1, e.bodyname2)) for e in spec.excludes}
    seen = set()
    for names, *_ in rows:
        a, b = (geoms.get(n) for n in names)
        key = frozenset(names)
        if (
            a is None or b is None or key in seen or a.priority or b.priority
            or a.parent.name == b.parent.name
            or frozenset((a.parent.name, b.parent.name)) in excluded
            or not (a.contype & b.conaffinity or b.contype & a.conaffinity)
        ):
            raise ValueError("forbidden contact pair " + "/".join(names))
        seen.add(key)
    if len(spec.pairs):
        raise ValueError("unexpected inherited contact pair")


def task_config(p, spec, assets, free=False):
    """Polar positions for the scripted controller, object yaw kept separately.

    A free start may be tilted or raised. Only a policy can use one, the script cannot.
    """
    row = next(r for r in spec["instances"] if r["id"] == spec["task"]["target"])
    asset = assets[row["id"]]
    key = spec["task"]["grasp"]
    require(key in asset["grasp_frames"], "asset has no such grasp frame")
    frame = asset["grasp_frames"][key]
    origin = target(dict(p, radius_m=0.0), False, 0)
    # Every scene starts from the same arm pose, wherever the target lies.
    p["home_radius_m"] = p["radius_m"]
    polar, yaws, radial, start = [], [], True, None
    for where, sign in ((row["root_pose"], -1), (spec["task"]["goal_pose"], 1)):
        x, y, z = np.subtract(where["position_m"], origin)
        rests = abs(z - asset["support_m"]) <= REST_M
        angle = atan2(y, x)
        R = tf.rotation(where["quat_xyzw"])
        if free and where is row["root_pose"]:
            if not rests or R[2, 2] < UPRIGHT:
                start = {"fallen": bool(R[2, 2] < UPRIGHT)}
        else:
            require(rests, "task object and goal must rest on the bench")
            require(R[2, 2] >= UPRIGHT, "task object must be upright")
        yaws.append(atan2(R[1, 0], R[0, 0]))
        radial &= abs(sin(yaws[-1] - angle)) < 1e-9
        polar.append((hypot(x, y), sign * angle))
    p["object_yaw_rad"] = yaws
    (p["radius_m"], p["yaw_rad"]), (p["goal_radius_m"], p["goal_yaw_rad"]) = polar
    p["open_rad"] = frame["open_rad"]
    if frame["close"]["mode"] == "squeeze":
        p["squeeze_rad"] = frame["close"]["rad"]
    # Only a radial fixed-close block keeps the wrist roll at zero, as in P1-B.
    aligned = "squeeze_rad" in p or not radial or bool(start and start["fallen"])
    left, right = frame["faces_y_m"]
    return row["id"], {
        "rest_z": asset["support_m"], "width": right - left,
        "center_y": (left + right) / 2, "tcp_z": frame["tcp_z_m"],
    }, aligned, start


def compile_scene(spec, root=None, free=False):
    """The only entry point for Studio, Python environments and sensor workers."""
    return build(spec, root, standard(), policy(), free)


def build(spec, root, base, rules, free=False):
    spec = canonical(spec)
    table, stamp = rules
    require(spec["contact_policy"] == stamp, "contact policy changed since the scene was saved")
    assets = {}
    for row in spec["instances"]:
        ref = row["asset"]
        asset = registry.load(ref["id"], ref["version"], root)
        require(asset["sha256"] == ref["sha256"], "asset changed: " + ref["id"])
        assets[row["id"]] = effective(asset, row["overrides"])
    hulls = sum(len(a["hulls"]) for a in assets.values())
    require(hulls <= MAX_HULLS, f"scene limit is {MAX_HULLS} hulls, got {hulls}")

    cfg, roles, xml, files = base
    cfg = deepcopy(cfg)
    targets = {roles["WorkSurface"]: "WorkSurface"}
    split = cfg["omx"].get("segmented", True)
    targets.update({
        name: "GripperPad" for link in FINGERS
        for name in ([f"{link}_{i}" for i in range(3)] if split else [link])
    })
    rows = list(contact_rows(assets, targets, table))
    require(len(rows) <= MAX_PAIRS, f"scene limit is {MAX_PAIRS} contact pairs")

    tree = ET.fromstring(xml)
    world = tree.find("worldbody")
    start = list(world).index(world.find(f"body[@name='{LINKS[0]}']"))
    frictions = {}
    for i, row in enumerate(spec["instances"]):
        slide, _, torsion, roll, _ = resolve(table, assets[row["id"]]["surface"], "WorkSurface")["values"]
        frictions[row["id"]] = [slide, torsion, roll]
        add_body(tree, start + i, row, assets[row["id"]], frictions[row["id"]])
    check_pairs(ET.tostring(tree, encoding="unicode"), rows)
    contacts, report = tree.find("contact"), []
    for names, role, rule, soft in rows:
        friction = rule["values"]
        require(min(friction) >= mj.mjMINMU, "contact coefficient below MuJoCo mjMINMU")
        ET.SubElement(
            contacts, "pair", geom1=names[0], geom2=names[1], condim=str(soft["condim"]),
            friction=numbers(friction), solref=numbers(soft["solref"]),
            solimp=numbers(soft["solimp"]), margin="0", gap="0",
        )
        report.append(dict(
            {k: v for k, v in rule.items() if k != "values"},
            geoms=list(names), roles=list(role), friction=friction, **soft,
        ))
    xml = ET.tostring(tree, encoding="unicode")

    ids = labels(spec)
    for row in spec["instances"]:
        a = assets[row["id"]]
        size = np.ptp(a["visual"]["vertices"], axis=0).tolist()
        cfg["objects"].append(dict(
            row["root_pose"], id=row["id"], role="Interactive", shape="mesh",
            instance_id=ids[row["id"]], vertices_m=a["visual"]["vertices"],
            triangles=a["visual"]["faces"], color=a["color"], semantic=a["semantic"],
            size_m=size, mass_kg=a["inertial"]["mass_kg"], friction=frictions[row["id"]],
        ))
    chosen, aligned, start = None, False, None
    if spec["task"]:
        chosen, grasp, aligned, start = task_config(cfg["omx"], spec, assets, free)
        next(o for o in cfg["objects"] if o["id"] == chosen)["grasp"] = grasp
    cfg["contact_policy"] = {"id": table["id"], "roles": dict(roles, Prop=chosen)}
    cfg["contact_pairs"] = report
    cfg["world"] = {
        "spec": spec, "scene_sha256": digest(spec),
        "mjcf_sha256": sha256(xml.encode()).hexdigest(),
        "aligned": aligned,
        "assets": {n: registry.reference(a) for n, a in assets.items()},
    }
    if start:  # an ordinary start keeps the configuration it always had
        cfg["world"]["start"] = start
    return Compiled(
        mj.MjModel.from_xml_string(xml, files), cfg, report, xml,
        cfg["world"]["scene_sha256"], cfg["world"]["mjcf_sha256"],
    )
