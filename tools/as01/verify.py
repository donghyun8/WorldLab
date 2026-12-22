"""Run acceptance checks on independent products of the reference STL."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from core import transforms as tf
from physics.rigid_asset import load
from tools.as01.build import HERE, ROOT, check_report, digest, run, save
from tools.as01.jaw import sweep
from tools.as01.rig import CASES, analytic, calibration, drop, model, points
from tools.as01.sensor import capture_views


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mass_checks(asset):
    raw = asset["provenance"]["mass"]
    m, c, I = analytic(1000.0)
    relative = lambda a, b: float(np.linalg.norm(np.subtract(a, b)) / np.linalg.norm(b))
    delta = {
        "volume_rel": relative(raw["volume_m3"], m / 1000),
        "mass_rel": relative(raw["mass"], m),
        "com_m": np.linalg.norm(raw["com"] - c),
        "tensor_rel": relative(raw["tensor"], I),
    }
    require(
        delta["com_m"] <= 1e-12 and max(delta.values()) <= 1e-10, "analytic mass check"
    )
    R = tf.rotation(tf.from_mj_quat(asset["axes"]))
    require(abs(np.linalg.det(R) - 1) < 1e-6, "principal axes")
    delta.update(
        usd_mass_rel=relative(asset["mass"], m),
        usd_com_m=np.linalg.norm(asset["com"] - c),
        usd_tensor_rel=relative((R * asset["diagonal"]) @ R.T, I),
    )
    require(
        delta["usd_com_m"] <= 1e-8 and max(delta.values()) <= 1e-6, "USD quantization"
    )
    return delta


def physical(asset, folder, raw=False, source_mesh=None):
    folder.mkdir()
    metrics = {}
    models = {}
    signature = None
    for case in ["coacd"] if raw else CASES:
        m, pairs, xml = model(asset, case)
        (folder / (case + ".xml")).write_text(xml)
        b = m.body("u")
        values = np.r_[b.mass, b.ipos, b.inertia, b.iquat]
        require(
            signature is None or signature == values.tobytes(),
            "variant changed mass properties",
        )
        signature = values.tobytes()
        R = tf.rotation(tf.from_mj_quat(b.iquat))
        tensor = (R * b.inertia) @ R.T
        I = asset["provenance"]["mass"]["tensor"]
        require(
            np.array_equal(b.ipos, asset["com"])
            and b.mass[0] == asset["mass"]
            and np.linalg.norm(tensor - I) <= 1e-6 * np.linalg.norm(I),
            "MuJoCo inertial",
        )
        require(
            len(pairs) == m.npair
            and all(m.pair_dim == 6)
            and m.opt.impratio == 10
            and m.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC
            and m.opt.solver == mj.mjtSolver.mjSOL_NEWTON,
            "solver",
        )
        models[case] = points(m)
        result = drop(m, folder / (case + ".jsonl"))
        result.update(
            inertial=values.tolist(),
            solver=mj.mjtSolver(m.opt.solver).name,
            cone=mj.mjtCone(m.opt.cone).name,
            impratio=m.opt.impratio,
            dt=m.opt.timestep,
            pairs=pairs,
            model_sha256=digest(folder / (case + ".xml")),
        )
        if not raw:
            jaw = sweep(asset, case)
            save(folder / (case + "-jaw.json"), jaw)
            result["jaw"] = {
                k: v for k, v in jaw.items() if k not in ("samples", "pairs")
            }
            for probe in ("box", "sphere"):
                result[probe] = calibration(asset, case, probe)
        metrics[case] = result
    save(
        folder / "shapes.json",
        {"visual": source_mesh or asset["visual"], "models": models},
    )
    run(
        [
            ROOT / ".tools/as01/Scripts/python.exe",
            "-I",
            HERE / "shape_metrics.py",
            folder / "shapes.json",
            folder / "v2.json",
        ],
        folder / "metrics.log",
    )
    v2 = json.loads((folder / "v2.json").read_bytes())
    for case, r in metrics.items():
        q = v2[case]
        r["v2"] = q
        r["shape_ok"] = bool(
            max(q["extra"], q["missing"]) <= 0.02
            and q["min_width_mm"] >= 23.5
            and max(
                q[k]["max_mm"] for k in ("source_to_collision", "collision_to_source")
            )
            <= 0.5
        )
        r["rest_ok"] = bool(
            r["min_contacts"]
            and r["force_rel"] <= 0.01
            and r["v_rms_mm_s"] < 1
            and r["w_rms_rad_s"] < 0.01
            and r["warnings"] == 0
        )
    save(folder / "physical.json", metrics)
    return metrics


def gates(metrics):
    for name, r in metrics.items():
        blocked = name == "single"
        require(r["shape_ok"] != blocked and r["rest_ok"], name + " V2/rest")
        for k in ("box", "sphere", "jaw"):
            require(r[k]["blocked"] == blocked, name + " " + k)
        if not blocked:
            require(r["jaw"]["last_depth_mm"] == 12, "short approach")
            for probe, w in (("sphere", 9), ("box", 8)):
                require(
                    abs(r[probe]["first_z_mm"] - 11) <= 0.5
                    and max(abs(x - w) for x in r[probe]["wall_mm"]) <= 0.5,
                    "contact controls",
                )


def sensor_gates(views):
    for name, v in views.items():
        require(
            v["pixels"] > 0
            and v["id_bad"] == v["rgb_bad"] == v["ray_continuous_bad"] == 0
            and max(v["ray_max_mm"], v["max_z_mm"], v["ray_continuous_z_mm"]) <= 0.05
            and v["cloud_mm"] <= 0.07
            and v["quant_mm"] <= 0.5,
            name + " sensor",
        )
    require(
        views["slot"]["floor_pixels"]
        and views["oblique"]["wall_pixels"]
        and not views["fall"]["hits"]
        and views["contact"]["hits"],
        "missing coverage",
    )


def verify(builds, folder):
    folder = folder.resolve()
    folder.mkdir()
    hashes = []
    for i, path in enumerate(builds):
        check_report(path / "simready.json")
        asset = load(path)
        mass = mass_checks(asset)
        checks = json.loads((path / "checksums.json").read_bytes())
        require(
            all(digest(path / key) == value for key, value in checks.items()),
            "manifest mismatch",
        )
        geo = json.loads((path / "geometry.json").read_bytes())
        require(
            np.array_equal(
                np.float32(geo["visual"]["vertices"]), asset["visual"]["vertices"]
            )
            and geo["visual"]["faces"] == asset["visual"]["faces"],
            "source geometry changed",
        )
        r = physical(asset, folder / str(i), source_mesh=geo["visual"])
        gates(r)
        hashes.append(
            [
                digest(path / "checksums.json"),
                *[r[k][s] for k in CASES for s in ("trace_sha256", "model_sha256")],
            ]
        )
    require(
        len(hashes) == 3
        and len(set(map(tuple, hashes))) == 1
        and len({p.resolve() for p in builds}) == 3,
        "rebuild mismatch",
    )
    # Raw output is an experimental comparison only. Use the exact pre-refinement points.
    geo = json.loads((builds[0] / "geometry.json").read_bytes())
    before = physical(
        dict(asset, hulls=geo["raw_hulls"]),
        folder / "raw",
        raw=True,
        source_mesh=geo["visual"],
    )
    views = capture_views(asset, folder / "sensor")
    sensor_gates(views)
    save(
        folder / "summary.json",
        {
            "hashes": hashes,
            "mass_errors": mass,
            "views": views,
            "results": r,
            "raw": before,
        },
    )
    print("AS-01 V1 V2 V3 verified", folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("builds", nargs=3, type=Path)
    p.add_argument("folder", type=Path)
    verify(**vars(p.parse_args()))
