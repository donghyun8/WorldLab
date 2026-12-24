"""Compiled rigid assets, one immutable JSON per version. No USD imports at runtime.

    python -m physics.asset_registry NEW_ASSET.json
"""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np

from physics.contact_policy import between, resolve

ROOT = Path(__file__).resolve().parents[1] / "assets" / "registry"
CONTACTS = ROOT.parent / "world_contacts.json"
SCHEMA = "worldlab.asset/1"
SLUG = re.compile("[a-z][a-z0-9_]{0,39}")
VERSION = re.compile(r"\d+\.\d+\.\d+")
MAX_HULLS = 8  # one asset. A scene has its own, tighter total.
FIELDS = {
    "schema", "asset_id", "version", "visual", "color", "semantic", "hulls",
    "inertial", "surface", "contact", "support_m", "grasp_frames", "provenance",
}


def digest(data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def array(value, shape):
    a = np.asarray(value, dtype=float)
    require(
        a.ndim == len(shape)
        and all(n is None or n == k for n, k in zip(shape, a.shape, strict=True))
        and np.isfinite(a).all(),
        "invalid numeric field",
    )
    return a


def mesh(obj):
    v = array(obj["vertices"], (None, 3))
    f = np.asarray(obj["faces"])
    require(
        len(v) >= 4 and f.ndim == 2 and f.shape[1] == 3 and len(f) >= 4
        and np.issubdtype(f.dtype, np.integer) and f.min() >= 0 and f.max() < len(v),
        "invalid mesh",
    )
    return v


def validate(doc):
    require(set(doc) == FIELDS and doc["schema"] == SCHEMA, "asset schema")
    require(
        SLUG.fullmatch(doc["asset_id"]) and VERSION.fullmatch(doc["version"]),
        "asset identity",
    )
    require(re.fullmatch("[0-9a-f]{6}", doc["color"]), "asset colour")
    lower = mesh(doc["visual"]).min(0)
    require(abs(-lower[2] - doc["support_m"]) <= 1e-8, "support height")
    require(1 <= len(doc["hulls"]) <= MAX_HULLS, f"hull budget is {MAX_HULLS} per asset")
    for hull in doc["hulls"]:
        mesh(hull)
    row = doc["inertial"]
    require(set(row) == {"mass_kg", "com_m", "diagonal_kg_m2", "principal_quat_xyzw"}, "inertial")
    a, b, c = array(row["diagonal_kg_m2"], (3,))
    array(row["com_m"], (3,))
    require(
        0 < row["mass_kg"] < np.inf
        and min(a, b, c) > 0
        and 2 * max(a, b, c) <= (a + b + c) * (1 + 1e-9),
        "nonphysical inertia",
    )
    require(
        abs(np.linalg.norm(array(row["principal_quat_xyzw"], (4,))) - 1) < 1e-6,
        "principal axes",
    )
    require(SLUG.fullmatch(doc["surface"]), "surface")
    contact = doc["contact"]
    require(contact["condim"] == 6, "condim 6 required")
    array(contact["solref"], (2,))
    array(contact["solimp"], (5,))
    for name, g in doc["grasp_frames"].items():
        left, right = array(g["faces_y_m"], (2,))
        close = g["close"]
        require(
            SLUG.fullmatch(name)
            and (g["approach"], g["closing_axis"]) == ("-Z", "Y")
            and left < right
            and 0 < g["open_rad"]
            and close["mode"] in ("fixed", "squeeze")
            and 0 <= close["rad"] < g["open_rad"],
            "unsupported grasp frame",
        )
    return doc


def known_surface(name):
    """Every row this material needs on the bench, in the gripper and against other objects."""
    table = json.loads(CONTACTS.read_bytes())
    for role in table["targets"]:
        resolve(table, name, role)
    for other in {key.split("/")[0] for key in table["pairs"]}:
        between(table, name, other)


def path(asset_id, version, root=None):
    require(SLUG.fullmatch(asset_id) and VERSION.fullmatch(version), "asset identity")
    return Path(root or ROOT) / asset_id / (version + ".json")


def load(asset_id, version="1.0.0", root=None):
    file = path(asset_id, version, root)
    if not file.is_file():
        raise ValueError(f"unknown asset {asset_id} {version}")
    doc = json.loads(file.read_bytes())
    stamp = doc.pop("sha256", None)
    require(stamp == digest(doc), "changed asset: " + asset_id)
    validate(doc)
    require((doc["asset_id"], doc["version"]) == (asset_id, version), "asset identity")
    return dict(doc, sha256=stamp)


def publish(doc, root=None):
    """Same content is a no-op. A published version never changes."""
    validate(doc)
    known_surface(doc["surface"])
    doc = dict(doc, sha256=digest(doc))
    file = path(doc["asset_id"], doc["version"], root)
    if file.is_file():
        require(json.loads(file.read_bytes()) == doc, "version already published")
        return file
    file.parent.mkdir(parents=True, exist_ok=True)
    temp = file.with_suffix(".writing")
    temp.write_text(
        json.dumps(doc, indent=1, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8", newline="\n",
    )
    temp.replace(file)
    return file


def catalog(root=None):
    """Every installed version, found by folder, oldest first. Code holds no asset names."""
    found = [f for f in Path(root or ROOT).glob("*/*.json") if VERSION.fullmatch(f.stem)]
    return sorted(
        ((f.parent.name, f.stem) for f in found),
        key=lambda row: (row[0], [int(n) for n in row[1].split(".")]),
    )


def library(root=None):
    """The newest version of each asset with its pad friction, and what could not be read."""
    assets, problems = {}, []
    table = json.loads(CONTACTS.read_bytes())
    for key, version in catalog(root):
        try:
            asset = load(key, version, root)
            slide = resolve(table, asset["surface"], "GripperPad")["values"][0]
            assets[key] = dict(asset, pad_friction=slide)
        except (ValueError, KeyError, TypeError, OSError) as error:
            problems.append(f"{key} {version}: {error}")
    return assets, problems


def reference(asset):
    return {"id": asset["asset_id"], "version": asset["version"], "sha256": asset["sha256"]}


def main():
    p = argparse.ArgumentParser(description="Register rigid assets. A published version never changes.")
    p.add_argument("files", nargs="+", type=Path, help="worldlab.asset/1 JSON without sha256")
    p.add_argument("--root", type=Path)
    a = p.parse_args()
    for file in a.files:
        doc = json.loads(file.read_text(encoding="utf-8"))
        publish(doc, a.root)
        row = load(doc["asset_id"], doc["version"], a.root)
        print(row["asset_id"], row["version"], row["sha256"][:12], len(row["hulls"]), "hulls")


if __name__ == "__main__":
    main()
