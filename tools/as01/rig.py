"""AS-01 reference controls and instrumented drop rig."""

from hashlib import sha256
from itertools import product
from time import perf_counter_ns
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from core import transforms as tf
from physics.materials import physical_scene
from physics.rigid_asset import attach
from physics.world import mjcf, numbers

# Independent design drawing. Legs extend to the bench, creating two coplanar seams.
BOXES = [([0.0, y, 0.016], [0.020, 0.005, 0.016]) for y in (-0.017, 0.017)] + [
    ([0.0, 0.0, 0.004], [0.020, 0.012, 0.004])
]
CASES = ("single", "manual", "coacd")


def analytic(density):
    mass = np.array([8 * np.prod(half) * density for _, half in BOXES])
    center = mass @ np.array([p for p, _ in BOXES]) / mass.sum()
    tensor = np.zeros((3, 3))
    for (pos, half), m in zip(BOXES, mass, strict=True):
        delta = pos - center
        C = np.diag(np.square(half) / 3) + np.outer(delta, delta)
        tensor += m * (np.eye(3) * np.trace(C) - C)
    return mass.sum(), center, tensor


def add(root, body, asset, case, targets):
    if case not in CASES:
        raise ValueError(case)
    return attach(
        root,
        body,
        asset,
        prefix="u",
        targets=targets,
        boxes=BOXES if case == "manual" else None,
        hulls=[asset["visual"]] if case == "single" else None,
    )


def scene(asset):
    p = physical_scene()
    obj = {
        "id": "u",
        "instance_id": 321,
        "role": "Interactive",
        "shape": "mesh",
        "color": asset["color"],
        "vertices_m": asset["visual"]["vertices"],
        "triangles": asset["visual"]["faces"],
        "position_m": [0.0, 0.0, 0.02],
        "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
    }
    return dict(
        scene_revision=1,
        preview={"position_m": [-0.55, 0, 0.20], "target_m": [0, 0, 0.016]},
        objects=[obj],
        **{k: p[k] for k in ("physics", "timestep_ns", "gravity_m_s2")},
    )


def model(asset, case, probe=None):
    cfg = scene(asset)
    root = ET.fromstring(mjcf(dict(cfg, objects=[])))
    world = root.find("worldbody")
    targets = {}
    if probe:
        b = ET.SubElement(world, "body", name="probe")
        ET.SubElement(b, "freejoint")
        ET.SubElement(
            b,
            "geom",
            name="probe",
            type=probe,
            size=".003" if probe == "sphere" else ".003 .004 .003",
        )
        targets["probe"] = "CalibrationProbe"
    else:
        ET.SubElement(world, "geom", name="bench", type="plane", size="1 1 .1")
        targets["bench"] = "WorkSurface"
    body = ET.SubElement(
        world,
        "body",
        name="u",
        pos="0 0 0" if probe else numbers(cfg["objects"][0]["position_m"]),
    )
    if not probe:
        ET.SubElement(body, "freejoint", name="u")
    report = add(root, body, asset, case, targets)
    xml = ET.tostring(root, encoding="unicode")
    return mj.MjModel.from_xml_string(xml), report, xml


def points(m):
    # Undo the MuJoCo mesh compiler's internal translation and principal rotation.
    result = []
    for i in np.flatnonzero(m.geom_group == 3):
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
            v = np.array(list(product((-1, 1), repeat=3))) * m.geom_size[i]
        else:
            k = m.geom_dataid[i]
            start = m.mesh_vertadr[k]
            v = m.mesh_vert[start : start + m.mesh_vertnum[k]]
        R = tf.rotation(tf.from_mj_quat(m.geom_quat[i]))
        result.append((v @ R.T + m.geom_pos[i]).tolist())
    return result


def wrench(m, d, i):
    c = d.contact[i]
    local = np.zeros(6)
    if c.efc_address >= 0:
        mj.mj_contactForce(m, d, i, local)
    a, b = [m.geom(g).name for g in c.geom]
    # Contact frame axes are rows. Positive local force is on geom2.
    return {
        "geoms": [a, b],
        "pos": c.pos.tolist(),
        "normal": c.frame[:3].tolist(),
        "distance": c.dist,
        "active": bool(c.efc_address >= 0),
        "condim": int(c.dim),
        "friction": c.friction.tolist(),
        "on_second": (local.reshape(2, 3) @ c.frame.reshape(3, 3)).ravel().tolist(),
    }


def drop(m, path):
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    dt = m.opt.timestep
    h = sha256()
    records = []
    with path.open("w") as f:
        import json

        for tick in range(1, round(2 / dt) + 1):
            mj.mj_step(m, d)
            mj.mj_forward(m, d)
            h.update(d.qpos.tobytes() + d.qvel.tobytes())
            contacts = [wrench(m, d, i) for i in range(d.ncon)]
            force = sum(
                c["on_second"][2] * (1 if c["geoms"][0] == "bench" else -1)
                for c in contacts
            )
            records.append(
                [
                    force,
                    np.linalg.norm(d.qvel[:3]),
                    np.linalg.norm(d.qvel[3:]),
                    sum(c["active"] for c in contacts),
                    d.qpos[2],
                ]
            )
            f.write(
                json.dumps(
                    {
                        "tick": tick,
                        "q": d.qpos.tolist(),
                        "v": d.qvel.tolist(),
                        "contacts": contacts,
                    },
                    allow_nan=False,
                )
                + "\n"
            )
    F, v, w, n, z = np.array(records)[round(1 / dt) :].T
    mg = -m.opt.gravity[2] * m.body("u").mass[0]
    # Timed steps exclude forward and logging. Warm up before measuring.
    for _ in range(100):
        mj.mj_step(m, d)
    lat = []
    for _ in range(10000):
        t = perf_counter_ns()
        mj.mj_step(m, d)
        lat.append((perf_counter_ns() - t) * 0.001)
    np.savetxt(path.with_suffix(".us"), lat)
    return {
        "mg_N": mg,
        "fz_N": F.mean(),
        "force_rel": abs(F.mean() / mg - 1),
        "min_contacts": int(n.min()),
        "mean_contacts": n.mean(),
        "v_rms_mm_s": np.sqrt(np.mean(v * v)) * 1000,
        "w_rms_rad_s": np.sqrt(np.mean(w * w)),
        "v_max_mm_s": v.max() * 1000,
        "w_max_rad_s": w.max(),
        "z_range_mm": np.ptp(z) * 1000,
        "step_us": [np.mean(lat), *np.percentile(lat, [95, 99])],
        "steps_s": 1e6 / np.mean(lat),
        "warnings": int(sum(d.warning.number)),
        "trace_sha256": h.hexdigest(),
    }


def calibration(asset, case, shape):
    m, _, _ = model(asset, case, shape)
    d = mj.MjData(m)

    def hits(y, z):
        d.qpos[:3] = [0, y / 1000, z / 1000]
        mj.mj_forward(m, d)
        return d.ncon > 0

    approach = [z for z in np.arange(36.0, 22.9, -0.1) if hits(0, z)]
    walls = [
        next((x for x in np.arange(0, 13, 0.01) if hits(sign * x, 23)), None)
        for sign in (-1, 1)
    ]
    floor = next((z for z in np.arange(36, 6, -0.01) if hits(0, z)), None)
    return {"blocked": bool(approach), "first_z_mm": floor, "wall_mm": walls}
