"""Import the five verified products into the runtime registry. Never edits a published version."""

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from core import transforms as tf
from physics import usd_block
from physics.asset_registry import ROOT, SCHEMA, load, publish
from physics.materials import inertia
from physics.rigid_asset import load as load_package

FRAMES = Path(__file__).resolve().parents[2] / "assets/grasp_frames.json"
BOX = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
       [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]


def block():
    doc = usd_block.load()
    prop = doc["prop"]
    half = np.array(prop["size_m"]) / 2
    # Same corner order as the frozen convex box in physics/world.py.
    shape = {"vertices": (np.array(list(product((-1, 1), repeat=3))) * half).tolist(), "faces": BOX}
    y = float(half[1])
    return {
        "schema": SCHEMA, "asset_id": "block_25g", "version": "1.0.0",
        "visual": shape, "hulls": [shape], "color": prop["color"], "semantic": prop["semantic"],
        "inertial": {
            "mass_kg": prop["mass_kg"], "com_m": [0.0, 0.0, 0.0],
            "diagonal_kg_m2": [float(v) for v in inertia(dict(prop, shape="box"))[:3]],
            "principal_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
        "surface": "p1b_payload", "contact": doc["contact"], "support_m": float(half[2]),
        "grasp_frames": {"center": {
            "approach": "-Z", "closing_axis": "Y", "faces_y_m": [-y, y], "tcp_z_m": 0.0,
            "open_rad": 0.52, "close": {"mode": "fixed", "rad": 0.0},
        }},
        "provenance": {"kind": "usd_block", "sources": doc["sources"],
                       "product_sha256": usd_block.digest(doc), "validation": doc["validation"]},
    }


def package(folder, asset_id):
    folder = Path(folder)
    asset = load_package(folder)
    source = sha256((folder / "source.stl").read_bytes()).hexdigest()
    spec = json.loads(FRAMES.read_bytes())[source]
    if source != asset["provenance"]["source_sha256"]:
        raise ValueError("package source mismatch")
    visual = asset["visual"]
    return {
        "schema": SCHEMA, "asset_id": asset_id, "version": "1.0.0",
        "visual": {k: visual[k] for k in ("vertices", "faces")},
        "hulls": [{k: h[k] for k in ("vertices", "faces")} for h in asset["hulls"]],
        "color": asset["color"], "semantic": "payload",
        "inertial": {
            "mass_kg": asset["mass"], "com_m": asset["com"],
            "diagonal_kg_m2": asset["diagonal"],
            "principal_quat_xyzw": list(tf.from_mj_quat(asset["axes"])),
        },
        "surface": asset.get("surface", "p1b_payload"), "contact": asset["contact"],
        "support_m": float(-np.min(visual["vertices"], axis=0)[2]),
        "grasp_frames": {
            name: {
                "approach": spec["approach"], "closing_axis": spec["closing_axis"], **row,
                "open_rad": spec.get("open_rad", 0.52), "close": {"mode": "squeeze", "rad": 0.008},
            } for name, row in spec["frames"].items()
        },
        "provenance": {
            "kind": "rigid_package", "source_sha256": source,
            "package_sha256": sha256((folder / "checksums.json").read_bytes()).hexdigest(),
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bracket", type=Path, help="AS-01 package folder")
    p.add_argument("boxes", type=Path, help="AS-02 folder with A, B and C")
    p.add_argument("--root", type=Path, default=ROOT)
    a = p.parse_args()
    docs = [block(), package(a.bracket, "as01_u")]
    docs += [package(a.boxes / k, "as02_" + k.lower()) for k in "ABC"]
    for doc in docs:
        publish(doc, a.root)
        row = load(doc["asset_id"], root=a.root)
        print(row["asset_id"], row["version"], row["sha256"][:12], len(row["hulls"]), "hulls")


if __name__ == "__main__":
    main()
