"""Read-only contact decomposition from the 1 kHz records. No policy inputs."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from physics.omx import FINGERS
from tools.as01.build import digest, save


def analyze(folder):
    path = folder / "ticks.jsonl.gz"
    metrics = json.loads((folder / "metrics.json").read_bytes())
    if digest(path) != metrics["hash"]:
        raise ValueError("changed trace")
    phases = {}
    with gzip.open(path, "rb") as f:
        for line in f:
            row = json.loads(line)
            if row["phase"] not in ("grasp", "lift", "hold"):
                continue
            # Positive projection is along the initial gravitational torque.
            if "axis" not in phases:
                g = np.array(row["gravity_moment"])
                phases["axis"] = (
                    (g / np.linalg.norm(g)).tolist()
                    if np.linalg.norm(g) > 0
                    else [1.0, 0.0, 0.0]
                )
            pads = [
                c
                for c in row["contacts"]
                if c["other"] in FINGERS and c["eta"] is not None
            ]
            # Relaxed upper bound only: ignore torque demand and allocate all
            # tangential capacity to the upward projection of the contact plane.
            upper = 0.0
            for c in pads:
                z = c["normal"][2]
                upper += c["local_on_geom2"][0] * (
                    z + max(c["mu"][:2]) * np.sqrt(max(0.0, 1 - z * z))
                )
            values = {
                "pad_z_upper_N": upper,
                "pad_z_N": sum(c["force"][2] for c in pads),
                "weight_N": -row["weight"][2],
                "gravity_mNm": np.dot(phases["axis"], row["gravity_moment"]) * 1000,
                "inertia_mNm": np.dot(phases["axis"], row["inertial_moment_origin"])
                * 1000,
                "peak_eta": max((c["eta"] for c in pads), default=0.0),
                "normal_N": sum(c["local_on_geom2"][0] for c in pads),
            }
            for moment in ("arm_origin", "torsion", "rolling"):
                values[moment + "_mNm"] = sum(
                    np.dot(phases["axis"], c[moment]) * 1000 for c in pads
                )
            phases.setdefault(row["phase"], []).append(values)
    results = {"axis": phases.pop("axis")}
    for name, values in phases.items():
        result = {k: float(np.mean([v[k] for v in values])) for k in values[0]}
        result["ticks"] = len(values)
        result["below_weight_ticks"] = sum(
            bool(v["pad_z_upper_N"] < v["weight_N"]) for v in values
        )
        result["max_upper_N"] = max(v["pad_z_upper_N"] for v in values)
        results[name] = result
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(
        args.output,
        {f.parent.name: analyze(f.parent) for f in args.run.glob("*/metrics.json")},
    )
