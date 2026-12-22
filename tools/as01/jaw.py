"""Kinematic clearance sweep with the actual segmented OMX-F in MuJoCo."""

from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from physics.grasp import tips
from physics.omx import FINGERS, assemble, target
from physics.world import numbers
from sdk.manipulator import Manipulator
from tools.as01.rig import add, wrench


def sweep(asset, case, on_sample=None):
    rig = Manipulator()
    m, d = rig.model, rig.data

    def opening(q):
        d.qpos[rig.qadr[-2:]] = [q, -q]
        mj.mj_forward(m, d)
        a, b = tips(m, d)
        return (a[:, 1].min() - b[:, 1].max()) * 1000

    max_gap = max(opening(q) for q in np.linspace(0, rig.limits[5, 1], 1001))
    gap = opening(0.25)
    pad = next(tips(m, d))
    mid = (pad[:, 1].min() + pad[:, 1].max()) / 2
    # Fix the asset on the work surface below the pad. Move the whole arm through IK.
    xyz = target(dict(rig.p, yaw_rad=0.0), False, 0)
    root = ET.fromstring(assemble(rig.cfg))
    world = root.find("worldbody")
    # Dedicated fixture replaces the P1-B payload, keeping its segmented gripper.
    world.remove(world.find("body[@name='block']"))
    for pair in list(root.find("contact").findall("pair")):
        if "block" in (pair.get("geom1"), pair.get("geom2")):
            root.find("contact").remove(pair)
    b = ET.SubElement(world, "body", name="u", pos=numbers(xyz + [0, mid, 0]))
    pairs = add(
        root,
        b,
        asset,
        case,
        {f"{link}_{i}": "GripperPad" for link in FINGERS for i in range(3)},
    )
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    samples = []
    for depth in np.linspace(-4, 12, 161):
        tcp = xyz + [0, 0, 0.032 - depth / 1000 + pad[:, 0].max()]
        q = np.r_[rig.ik(tcp), 0.25, -0.25]
        for j in range(len(rig.qadr)):
            d.qpos[m.jnt_qposadr[m.body(f"link{j + 1}").jntadr[0]]] = q[j]
        d.ctrl[:] = q[:6]
        mj.mj_forward(m, d)
        if np.linalg.norm(d.body("end_effector_link").xpos - tcp) > 1e-8:
            raise AssertionError("TCP mismatch")
        contacts = [
            wrench(m, d, i)
            for i, c in enumerate(d.contact)
            if any(m.geom(g).name.startswith("u_") for g in c.geom)
        ]
        samples.append(
            {
                "depth_mm": depth,
                "tcp": tcp.tolist(),
                "q": q.tolist(),
                "contacts": contacts,
            }
        )
        if on_sample is not None:
            on_sample(m, d, samples[-1])
        if contacts:
            break
    return {
        "max_tip_gap_mm": max_gap,
        "gap_mm": gap,
        "tip_thickness_mm": np.ptp(pad[:, 1]) * 1000,
        "blocked": bool(samples[-1]["contacts"]),
        "last_depth_mm": samples[-1]["depth_mm"],
        "samples": samples,
        "pairs": pairs,
    }
