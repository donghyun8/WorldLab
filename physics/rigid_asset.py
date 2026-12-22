"""AS-01 compile a checked USD product into one rigid body. No USD runtime."""

import json
from hashlib import sha256
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from physics.usd_block import combine
from physics.world import numbers


def load(folder):
    files = json.loads((folder / "checksums.json").read_bytes())
    for name in (
        "asset.json",
        "payload.usda" if "payload.usda" in files else "bracket.usda",
        "runnables/physics/mujoco.usda",
        "source.stl",
        "geometry.json",
    ):
        if files[name] != sha256((folder / name).read_bytes()).hexdigest():
            raise ValueError("changed rigid asset: " + name)
    return json.loads((folder / "asset.json").read_bytes())


def attach(root, body, asset, *, prefix, targets, boxes=None, hulls=None, policy=None):
    """Add one visual-only ray mesh, plus either box controls or USD hulls."""
    if body.find("inertial") is not None or root.find("asset") is None:
        raise ValueError("provide an empty body and an asset section")
    compiler = root.find("compiler")
    if compiler is not None and compiler.get("inertiafromgeom") == "true":
        raise ValueError("collider-derived inertia forbidden")
    ET.SubElement(
        body,
        "inertial",
        mass=str(asset["mass"]),
        pos=numbers(asset["com"]),
        quat=numbers(asset["axes"]),
        diaginertia=numbers(asset["diagonal"]),
    )

    def mesh(name, obj, **kwargs):
        ET.SubElement(
            root.find("asset"),
            "mesh",
            name=name,
            vertex=numbers(np.ravel(obj["vertices"])),
            face=numbers(np.ravel(obj["faces"])),
        )
        ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, **kwargs)

    mesh(prefix + "_visual", asset["visual"], group="5", contype="0", conaffinity="0")
    c = asset["contact"]
    attrs = {
        "group": "3",
        "condim": str(c["condim"]),
        "friction": numbers(asset["friction"]),
        "solref": numbers(c["solref"]),
        "solimp": numbers(c["solimp"]),
    }
    names = []
    for i, obj in enumerate(
        boxes if boxes is not None else asset["hulls"] if hulls is None else hulls
    ):
        key = f"{prefix}_{i}"
        names.append(key)
        if boxes is None:
            mesh(key, obj, **attrs)
        else:
            pos, half = obj
            ET.SubElement(
                body,
                "geom",
                type="box",
                name=key,
                pos=numbers(pos),
                size=numbers(half),
                **attrs,
            )
    if not names:
        raise ValueError("missing hulls")
    pairs = root.find("contact")
    if pairs is None:
        pairs = ET.SubElement(root, "contact")
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    existing = {frozenset((p.geomname1, p.geomname2)) for p in spec.pairs}
    excluded = {frozenset((e.bodyname1, e.bodyname2)) for e in spec.excludes}
    report = []
    for target, role in targets.items():
        if role not in ("WorkSurface", "GripperPad", "CalibrationProbe"):
            raise ValueError("unexpected role")
        if "surface" in asset:
            from physics.contact_policy import resolve

            if policy is None or c["condim"] != 6:
                raise ValueError("explicit pair policy and condim 6 required")
            record = resolve(policy, asset["surface"], role)
            coefficients = record.pop("values")
            if min(coefficients) < mj.mjMINMU:
                raise ValueError("contact coefficient below MuJoCo mjMINMU")
        else:
            if policy is not None:
                raise ValueError("missing surface material")
            rule, source, (s, t, r) = combine(
                {"approximation": "p1b_payload"}, asset["friction"], asset["friction"]
            )
            record = {"rule": rule, "source": source}
            coefficients = [s, s, t, r, r]
        for name in names:
            a, b = spec.geom(name), spec.geom(target)
            if (
                b is None
                or a.parent.name == b.parent.name
                or a.priority
                or b.priority
                or frozenset((name, target)) in existing
                or frozenset((a.parent.name, b.parent.name)) in excluded
                or not ((a.contype & b.conaffinity) or (b.contype & a.conaffinity))
            ):
                raise ValueError(f"forbidden contact pair {name}/{target}")
            params = {
                "condim": attrs["condim"],
                "solref": attrs["solref"],
                "solimp": attrs["solimp"],
                "friction": numbers(coefficients),
            }
            ET.SubElement(pairs, "pair", geom1=name, geom2=target, **params)
            report.append(dict(geoms=[name, target], role=role, **record, **params))
    return report
