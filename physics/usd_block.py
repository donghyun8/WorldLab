"""P1-B compiled prop. No pxr, Kit or SimReady imports in the runtime."""
from hashlib import sha256
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj

from physics.world import numbers

ROOT = Path(__file__).resolve().parents[1] / "assets" / "usd"
SOURCE = ROOT / "block"
PRODUCT = ROOT / "block.json"
FILES = ("block.usda", "runnables/physics/mujoco.usda", ".thumbs/256x256/block.usda.png")
PROFILE = "Robotics-Prop"
VERSION = "4.0.0"
CAPABILITIES = ("CAP000_Core.MuJoCo.0-1-0", "CAP003_RigidBody.MuJoCo.0-1-0")


def hashes(folder):
    return {name: sha256((folder/name).read_bytes()).hexdigest() for name in FILES}


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def load(product=PRODUCT, source=SOURCE):
    doc = json.loads(product.read_bytes())
    if (doc.pop("sha256") != digest(doc) or doc["format"] != 1
            or doc["sources"] != hashes(source)
            or doc["validation"] != [PROFILE, VERSION, *CAPABILITIES]):
        raise ValueError("stale or corrupt USD block, rebuild with tools/asset_pipeline.py")
    return doc


def combine(interface, friction, default):
    """Policy is scoped to the P1-B fixture. Never infer a law from two scalar values."""
    if set(interface) - {"measured", "override", "verified", "approximation"}:
        raise ValueError("unknown contact policy")
    for rule in ("measured", "override", "verified", "approximation"):
        if rule=="override" and friction!=default:
            if "override" in interface:
                raise ValueError("ambiguous experiment overrides")
            return rule, "experiment.objects.block.friction", friction
        if rule not in interface:
            continue
        row=interface[rule]
        if rule=="approximation":
            if row!="p1b_payload":
                raise ValueError("unknown contact approximation")
            return rule, "P1-B synthetic payload interface", default
        values=row["friction"]
        if (not isinstance(row["source"],str) or not row["source"].strip() or len(values)!=3
                or not all(type(x) in (float,int) and math.isfinite(x) and x>=0 for x in values)):
            raise ValueError("invalid interface data")
        return rule, row["source"], values
    raise ValueError("no P1-B contact rule")


def contact_pairs(root, cfg):
    """Only the detached P1-B prop vs. its support and two gripping surfaces."""
    policy = cfg["contact_policy"]
    obj = cfg["objects"][-1]
    if (policy["id"] != "p1b-v1" or obj["id"] != "block" or obj["semantic"] != "payload"
            or policy["roles"] != {"Prop": "block", "GripperPad": ["link6", "link7"],
                                    "WorkSurface": "target_12"}):
        raise ValueError("unsupported P1-B role assignment")
    # Resolve inherited MJCF defaults before adding pairs. Explicit pairs bypass masks.
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    a = spec.geom("block")
    if a.parent.name != "block" or a.priority != 0:
        raise ValueError("unexpected payload owner or priority")
    forbidden = {frozenset((e.bodyname1, e.bodyname2)) for e in spec.excludes}
    existing = {frozenset((p.geomname1, p.geomname2)) for p in spec.pairs}
    contacts = root.find("contact")
    roles = policy["roles"]
    targets = [(roles["WorkSurface"], "world", "WorkSurface")]
    for link in roles["GripperPad"]:
        names = [link + "_" + str(i) for i in range(3)] if cfg["omx"].get("segmented", True) else [link]
        targets.extend((name, link, "GripperPad") for name in names)
    settings = cfg["usd_block"]
    params = obj["usd_contact"]
    # P1-B defines an experimental interface coefficient. No inferred real-material law.
    friction = obj["friction"]
    if set(policy["interfaces"]) != {"WorkSurface", "GripperPad"}:
        raise ValueError("missing or unsupported interface")
    report = []
    for name, owner, role in targets:
        b = spec.geom(name)
        if (b is None or b.parent.name != owner or b.priority != 0
                or frozenset((a.name, name)) in existing
                or frozenset((a.parent.name, owner)) in forbidden
                or not (a.contype & b.conaffinity or b.contype & a.conaffinity)):
            raise ValueError(f"blocked or ambiguous explicit contact: block / {name}")
        rule, origin, (slide, spin, roll) = combine(
            policy["interfaces"][role], friction, settings["default_friction"])
        values = dict(condim=params["condim"], friction=[slide, slide, spin, roll, roll],
                      solref=params["solref"], solimp=params["solimp"], margin=0, gap=0)
        ET.SubElement(contacts, "pair", geom1=a.name, geom2=name,
                      **{k: numbers(v) if isinstance(v, list) else str(v) for k,v in values.items()})
        report.append(dict(geoms=[a.name, name], roles=["Prop", role],
                           policy=policy["id"], rule=rule, provenance=origin, source=settings["source_hash"],
                           masks=[[g.contype, g.conaffinity] for g in (a, b)], **values))
    return report
