"""AS-02 quantitative probes of equal-shape rigid bodies, SI throughout."""

import json
from hashlib import sha256
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from core import transforms as tf
from physics.rigid_asset import attach
from physics.world import mjcf, numbers
from tools.as01.rig import scene as base_scene
from tools.as01.rig import wrench
from tools.as02.reference import angle, exact, rotation_path

J = np.array([0.0012, -0.0003, 0.0004])
HIT = np.array([0.0, 0.0, 0.015])
ANGLE = np.deg2rad(12.0)


def require(cond, key):
    if not cond:
        raise ValueError(key)


def scene(asset):
    cfg = base_scene(asset)
    obj = cfg["objects"][0]
    obj.update(id="payload", position_m=[0.0, 0.0, 0.25])
    return cfg


def model(asset, policy, dt=0.001, *, support=None, surface=None):
    cfg = scene(asset)
    root = ET.fromstring(mjcf(dict(cfg, objects=[], timestep_ns=round(dt * 1e9))))
    world = root.find("worldbody")
    targets = {}
    pos = cfg["objects"][0]["position_m"]
    if support:
        ET.SubElement(world, "geom", name="rubber", type="plane", size="1 1 .1")
        targets["rubber"] = support
        pos = [0.0, 0.0, 0.0151]
    b = ET.SubElement(world, "body", name="payload", pos=numbers(pos))
    ET.SubElement(b, "freejoint", name="payload")
    if surface:
        asset = dict(asset, surface=surface)
    report = attach(root, b, asset, prefix="a4", targets=targets, policy=policy)
    xml = ET.tostring(root, encoding="unicode")
    m = mj.MjModel.from_xml_string(xml)
    require(
        m.opt.solver == mj.mjtSolver.mjSOL_NEWTON
        and m.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC
        and m.opt.impratio == 10
        and not m.geom_priority.any(),
        "solver",
    )
    require(
        m.opt.timestep == dt and m.opt.integrator == mj.mjtIntegrator.mjINT_EULER,
        "integration settings",
    )
    return m, report, xml


def relative(a, b):
    return float(np.linalg.norm(np.subtract(a, b)) / np.linalg.norm(b))


def mass_metrics(asset, m):
    label = asset["revision"]
    mass, c, I = exact(label)
    calc = asset["provenance"]["mass"]
    errors = {
        "mass_rel": relative(calc["mass"], mass),
        "com_m": np.linalg.norm(calc["com"] - c),
        "tensor_rel": relative(calc["tensor"], I),
    }
    require(
        max(errors.values()) <= 3e-15 and errors["com_m"] <= 1e-16,
        "density integration",
    )
    body = m.body("payload")
    axes = tf.rotation(tf.from_mj_quat(body.iquat))
    tensor = (axes * body.inertia) @ axes.T
    errors.update(
        compiled_mass_rel=relative(body.mass[0], mass),
        compiled_com_m=np.linalg.norm(body.ipos - c),
        compiled_tensor_rel=relative(tensor, I),
    )
    # Godot basis (-y,z,-x). Independently permute entries including the signs.
    y_axes = tf.B @ axes
    yt = (y_axes * body.inertia) @ y_axes.T
    expected = np.array(
        [
            [I[1, 1], -I[1, 2], I[1, 0]],
            [-I[2, 1], I[2, 2], -I[2, 0]],
            [I[0, 1], -I[0, 2], I[0, 0]],
        ]
    )
    errors.update(
        y_up_rel=relative(yt, expected), round_trip_rel=relative(tf.B.T @ yt @ tf.B, I)
    )
    require(
        max(errors.values()) <= 1e-6
        and errors["compiled_com_m"] <= 1e-8
        and np.linalg.det(axes) > 0,
        "compiled tensor",
    )
    if label == "C":
        require(
            np.all(abs(tensor[np.triu_indices(3, 1)]) > 1e-9), "missing cross inertia"
        )
    return {
        "expected_kg": mass,
        "expected_com_m": c.tolist(),
        "expected_tensor": I.tolist(),
        "errors": errors,
        "actual_kg": float(body.mass[0]),
        "actual_com_m": body.ipos.tolist(),
        "actual_tensor": tensor.tolist(),
        "axes_wxyz": body.iquat.tolist(),
        "principal": body.inertia.tolist(),
        "tensor_y_up": yt.tolist(),
    }


def advance(m, d, j=None):
    if j is not None:
        b = d.body("payload")
        mj.mj_applyFT(
            m, d, j / m.opt.timestep, np.zeros(3), b.xpos + HIT, b.id, d.qfrc_applied
        )
    mj.mj_step(m, d)
    d.qfrc_applied[:] = 0
    mj.mj_forward(m, d)


def flight(m, label, path, impulse):
    mass, c, I = exact(label)
    dt = m.opt.timestep
    d = mj.MjData(m)
    b = d.body("payload")
    mj.mj_forward(m, d)
    initial_com = b.xipos.copy()
    j = J if impulse else np.zeros(3)
    L = np.cross(HIT - c, j)
    w0 = np.linalg.solve(I, L)
    rows = []
    for i, ref in enumerate(rotation_path(I, L, round(0.15 / dt), dt), 1):
        advance(m, d, j if impulse and i == 1 else None)
        require(d.ncon == 0, "flight contact")
        t = i * dt
        expected = (
            initial_com + j * t / mass + np.array([0.0, 0.0, -9.81]) * t * (t + dt) / 2
        )
        rot = b.xmat.reshape(3, 3)
        rows.append(
            {
                "tick": i,
                "t": t,
                "com": b.xipos.tolist(),
                "reference_com": expected.tolist(),
                "q": d.qpos.tolist(),
                "v": d.qvel.tolist(),
                "reference_R": ref.tolist(),
                "angle_error": angle(rot @ ref.T),
                "com_error": np.linalg.norm(b.xipos - expected),
            }
        )
    path.write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), newline="\n"
    )
    err = max(r["angle_error"] for r in rows)
    drift = max(r["com_error"] for r in rows)
    first = rows[0]["v"][3:]
    e = relative(first, w0) if impulse else np.linalg.norm(first)
    require(
        not d.warning.number.any() and e <= 2e-6 and err <= 0.001 and drift <= 0.0001,
        "impact",
    )
    if not impulse:
        require(err < 1e-10 and drift < 1e-10, "free fall")
    return {
        "w_expected": w0.tolist(),
        "w_first": first,
        "w_rel": float(e),
        "angle_rad": angle(rot),
        "max_rad": err,
        "max_com_m": drift,
        "x_shift_m": float(b.xipos[0] - initial_com[0]),
        "trace": sha256(path.read_bytes()).hexdigest(),
        "end": d.qpos.tolist(),
    }


def slide(asset, policy, folder, surface=None, role="WorkSurface"):
    m, report, xml = model(asset, policy, support=role, surface=surface)
    low = (surface or asset["surface"]) == "low_friction_coating"
    reference = np.array([0.8, 0.8, 0.0005, 0.00008, 0.00008]) / (8 if low else 1)
    require(
        m.npair == 1
        and m.pair_dim[0] == 6
        and np.array_equal(m.pair_friction[0], reference),
        "pair compile",
    )
    d = mj.MjData(m)
    dt = m.opt.timestep
    b = d.body("payload")
    # World expressed in the support frame. Apply only the normal component while settling.
    m.opt.gravity[:] = [0, 0, -9.81 * np.cos(ANGLE)]
    mj.mj_step(m, d, nstep=round(0.5 / dt))
    mj.mj_forward(m, d)
    start = b.xipos.copy()
    m.opt.gravity[0] = 9.81 * np.sin(ANGLE)
    mj.mj_forward(m, d)
    steps = round(0.25 / dt)
    acc = max(0.0, 9.81 * (np.sin(ANGLE) - reference[0] * np.cos(ANGLE)))
    samples = []
    for i in range(1, steps + 1):
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
        for c in d.contact:
            require(
                c.dim == 6 and np.array_equal(c.friction, reference), "active friction"
            )
        samples.append(
            {
                "tick": i,
                "com": b.xipos.tolist(),
                "q": d.qpos.tolist(),
                "v": d.qvel.tolist(),
                "dx": b.xipos[0] - start[0],
                "ideal": 0.5 * acc * (i * dt) ** 2,
                "contacts": [wrench(m, d, k) for k in range(d.ncon)],
            }
        )
    folder.mkdir()
    (folder / "model.xml").write_text(xml)
    trace = folder / "slide.jsonl"
    trace.write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in samples), newline="\n"
    )
    end = samples[-1]
    result = {
        "surface": surface or asset["surface"],
        "overridden": surface is not None,
        "pairs": report,
        "friction": m.pair_friction[0].tolist(),
        "dx_mm": 1000 * end["dx"],
        "expected_mm": 1000 * end["ideal"],
        "active_ticks": sum(any(c["active"] for c in s["contacts"]) for s in samples),
        "warnings": int(sum(d.warning.number)),
        "trace": sha256(trace.read_bytes()).hexdigest(),
    }
    return result
