"""Registered top-down grasps. Geometry, grasp frame and inertial origin are distinct."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from core import transforms as tf
from physics.omx import FINGERS
from physics.rigid_asset import attach, load
from physics.world import numbers

FRAMES = Path(__file__).resolve().parents[1] / "assets/grasp_frames.json"


@dataclass(frozen=True)
class Grasp:
    rest_z: float
    width: float
    center_y: float = 0.0
    tcp_z: float = 0.0

    @classmethod
    def from_object(cls, obj):
        if "center_x" in obj.get("grasp", ()):
            from sdk.regrasp import Lying

            return Lying(**obj["grasp"])
        if "grasp" in obj:
            return cls(**obj["grasp"])
        _, w, h = obj["size_m"]
        return cls(h / 2, w)

    def tcp(self, origin, yaw):
        return origin + np.array(
            [-np.sin(yaw) * self.center_y, np.cos(yaw) * self.center_y, self.tcp_z]
        )


def register(cfg, folder, key, target):
    if not cfg["omx"].get("segmented", True):
        raise ValueError("registered grasps require segmented fingers")
    folder = Path(folder)
    asset = load(folder)
    prov = asset["provenance"]
    source = sha256((folder / "source.stl").read_bytes()).hexdigest()
    spec = json.loads(FRAMES.read_bytes()).get(source)
    if not spec or source != prov["source_sha256"] or key not in spec["frames"]:
        raise ValueError("unregistered grasp frame")
    if (spec["approach"], spec["closing_axis"]) != ("-Z", "Y"):
        raise ValueError("unsupported grasp axes")
    policy = None
    if "surface" in asset or "contact_policy_sha256" in prov:
        raw = (folder.parent / "contacts.json").read_bytes()
        if sha256(raw).hexdigest() != prov["contact_policy_sha256"] or not asset.get(
            "surface"
        ):
            raise ValueError("payload policy mismatch")
        policy = json.loads(raw)
    vertices = np.asarray(asset["visual"]["vertices"])
    lower = vertices.min(0)
    upper = vertices.max(0)
    row = spec["frames"][key]
    left, right = row["faces_y_m"]
    if not (
        left < right
        and lower[2] < row["tcp_z_m"] < upper[2]
        and all(
            np.isclose(vertices[:, 1], y, atol=1e-8, rtol=0).any()
            for y in (left, right)
        )
    ):
        raise ValueError("grasp outside asset")
    frame = Grasp(float(-lower[2]), right - left, (right + left) / 2, row["tcp_z_m"])
    p = cfg["omx"]
    if "open_rad" in spec:
        p["open_rad"] = spec["open_rad"]
    obj = {
        "id": "payload",
        "role": "Interactive",
        "shape": "mesh",
        "instance_id": 320,
        "vertices_m": asset["visual"]["vertices"],
        "triangles": asset["visual"]["faces"],
        "color": asset["color"],
        "semantic": "payload",
        "size_m": (upper - lower).tolist(),
        "mass_kg": asset["mass"],
        "friction": asset["friction"],
        "grasp": vars(frame),
        "position_m": target(p, False, frame.rest_z + 0.0001).tolist(),
        "quat_xyzw": [
            0,
            0,
            float(-np.sin(p["yaw_rad"] / 2)),
            float(np.cos(p["yaw_rad"] / 2)),
        ],
    }
    cfg["objects"].append(obj)
    cfg["rigid_payload"] = {
        "asset": asset,
        "policy": policy,
        "frame": key,
        "id": obj["id"],
    }


def mount(root, cfg, fingers):
    package = cfg["rigid_payload"]
    obj = next(o for o in cfg["objects"] if o["id"] == package["id"])
    asset = package["asset"]
    if (not cfg["omx"].get("segmented", True)
            or obj["mass_kg"]!=asset["mass"] or obj["friction"]!=asset["friction"]
            or obj["vertices_m"]!=asset["visual"]["vertices"]
            or obj["triangles"]!=asset["visual"]["faces"]):
        raise ValueError("inconsistent payload or finger metadata")
    world = root.find("worldbody")
    body = ET.SubElement(
        world,
        "body",
        name=obj["id"],
        pos=numbers(obj["position_m"]),
        quat=numbers(tf.to_mj_quat(obj["quat_xyzw"])),
    )
    ET.SubElement(body, "freejoint", name=obj["id"])
    targets = {cfg["contact_policy"]["roles"]["WorkSurface"]: "WorkSurface"}
    for link in fingers:
        for geom in world.findall(f".//body[@name='{link}']/geom"):
            targets[geom.get("name")] = "GripperPad"
    return attach(
        root,
        body,
        package["asset"],
        prefix=obj["id"],
        targets=targets,
        policy=package["policy"],
    )


def tips(m, d):
    tcp = d.body("end_effector_link")
    for link in FINGERS:
        g = d.geom(link + "_2")
        idx = m.geom_dataid[g.id]
        i = m.mesh_vertadr[idx]
        vertices = m.mesh_vert[i : i + m.mesh_vertnum[idx]]
        yield (
            vertices @ g.xmat.reshape(3, 3).T + g.xpos - tcp.xpos
        ) @ tcp.xmat.reshape(3, 3)


def pad_gap(m, d):
    """Minimum projected gap between the two segmented distal hulls."""
    a, b = tips(m, d)
    return float(a[:, 1].min() - b[:, 1].max())


def closing_command(robot, squeeze_rad):
    """Calibrate on scratch data. Never read the online object's pose or forces."""
    if (
        not np.isfinite(squeeze_rad)
        or squeeze_rad < 0
        or not robot.p.get("segmented", True)
    ):
        raise ValueError("expected nonnegative squeeze with segmented fingers")
    m = robot.model
    d = mj.MjData(m)
    lo, hi = 0.0, robot.p["open_rad"]

    def gap(q):
        d.qpos[robot.qadr[-2:]] = [q, -q]
        mj.mj_fwdPosition(m, d)
        return pad_gap(m, d)

    width = robot.grasp.width
    if not gap(lo) < width < gap(hi):
        raise ValueError("grasp width outside reachable range")
    for _ in range(40):
        q = (lo + hi) / 2
        if gap(q) < width:
            lo = q
        else:
            hi = q
    if lo < squeeze_rad:
        raise ValueError("squeeze exceeds available closing travel")
    return (lo + hi) / 2 - squeeze_rad
