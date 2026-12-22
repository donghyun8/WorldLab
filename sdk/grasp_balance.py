"""Optional simulator GT after Manipulator.advance's same-tick mj_forward.
World SI. The free payload must have only gravity and contact loads.
"""

import mujoco as mj
import numpy as np

from physics.omx import FINGERS


def cone_usage(local, friction):
    """MuJoCo contact-frame force/torque, elliptic condim=6 only."""
    coefficients = np.asarray(friction)
    if (
        np.shape(local) != (6,)
        or coefficients.shape != (5,)
        or not np.isfinite(local).all()
        or not np.all(np.isfinite(coefficients) & (coefficients > 0))
    ):
        raise ValueError("invalid 6D contact")
    if local[0] <= 0:
        return None
    return float(np.linalg.norm(local[1:] / coefficients) / local[0])


def payload_contacts(m, d, body):
    if m.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC:
        raise ValueError("elliptic cone required")
    for i, c in enumerate(d.contact):
        a, b = m.geom_bodyid[c.geom]
        if body not in (a, b) or c.efc_address < 0:
            continue
        if c.dim != 6:
            raise ValueError("expected condim=6")
        # Contact frame axes are rows. Positive normal pushes geom2.
        sign = 1 if b == body else -1
        other = a if sign == 1 else b
        local = np.empty(6)
        mj.mj_contactForce(m, d, i, local)
        axes = c.frame.reshape(3, 3)
        force = sign * (local[:3] @ axes)
        spin = sign * local[3] * axes[0]
        roll = sign * (local[4:] @ axes[1:])
        # Relative velocity of the two material points at this world position.
        jac = np.zeros((6, m.nv))
        relative = np.zeros(6)
        for idx, direction in ((body, 1), (other, -1)):
            if idx:
                mj.mj_jac(m, d, jac[:3], jac[3:], c.pos, idx)
                relative += direction * (jac @ d.qvel)
        yield {
            "geoms": [m.geom(g).name for g in c.geom],
            "side": 2 if sign == 1 else 1,
            "other": m.body(other).name
            if other
            else m.geom(c.geom[0 if sign == 1 else 1]).name,
            "p": c.pos.copy(),
            "normal": sign * axes[0],
            "local_on_geom2": local,
            "mu": c.friction.copy(),
            "eta": cone_usage(local, c.friction),
            "force": force,
            "torsion": spin,
            "rolling": roll,
            "relative_velocity": relative[:3],
            "relative_omega": relative[3:],
            "tangent_speed": float(np.linalg.norm(axes[1:] @ relative[:3])),
        }


def balance(m, d, body, origin):
    """Newton-Euler residual about CoM and a second instantaneous world point."""
    b = m.body(body)
    idx = b.dofadr[0]
    if (
        b.jntnum[0] != 1
        or m.jnt_type[b.jntadr[0]] != mj.mjtJoint.mjJNT_FREE
        or d.xfrc_applied[body].any()
        or d.qfrc_applied[idx : idx + 6].any()
        or d.qfrc_actuator[idx : idx + 6].any()
        or d.qfrc_passive[idx : idx + 6].any()
        or m.body_gravcomp[body]
    ):
        raise ValueError("requires a free payload with only gravity and contact")
    com = d.xipos[body].copy()
    mass = m.body_mass[body]
    axes = d.ximat[body].reshape(3, 3)
    inertia = (axes * m.body_inertia[body]) @ axes.T
    jac, jdot = np.empty((2, 6, m.nv))
    mj.mj_jacBodyCom(m, d, jac[:3], jac[3:], body)
    mj.mj_jacDot(m, d, jdot[:3], jdot[3:], com, body)
    velocity = jac @ d.qvel
    omega = velocity[3:]
    acceleration = jac @ d.qacc + jdot @ d.qvel
    inertial_force = mass * acceleration[:3]
    inertial_moment = inertia @ acceleration[3:] + np.cross(omega, inertia @ omega)
    weight = mass * m.opt.gravity
    hits = list(payload_contacts(m, d, body))
    net = np.zeros(3)
    about_com = np.zeros(3)
    about_origin = np.zeros(3)
    for hit in hits:
        net += hit["force"]
        hit["arm_com"] = np.cross(hit["p"] - com, hit["force"])
        hit["arm_origin"] = np.cross(hit["p"] - origin, hit["force"])
        torque = hit["torsion"] + hit["rolling"]
        about_com += hit["arm_com"] + torque
        about_origin += hit["arm_origin"] + torque
    gravity_moment = np.cross(com - origin, weight)
    # Translate the inertial wrench to O as well, even when the TCP moves.
    moment_origin = inertial_moment + np.cross(com - origin, inertial_force)
    return {
        "com": com,
        "origin": np.array(origin),
        "v_com": velocity[:3],
        "omega": omega,
        "a_com": acceleration[:3],
        "alpha": acceleration[3:],
        "weight": weight,
        "gravity_moment": gravity_moment,
        "force": net,
        "moment_com": about_com,
        "moment_origin": about_origin,
        "inertial_force": inertial_force,
        "inertial_moment_com": inertial_moment,
        "inertial_moment_origin": moment_origin,
        "force_residual": weight + net - inertial_force,
        "moment_residual": about_com - inertial_moment,
        "origin_residual": about_origin + gravity_moment - moment_origin,
        "contacts": hits,
    }


def sample(r, phase):
    """Call from a trace callback. Keep all telemetry out of the policy observation."""
    m, d = r.model, r.data
    tcp = d.body("end_effector_link")
    R = tcp.xmat.reshape(3, 3)
    obj = d.body(r.payload)
    result = balance(m, d, r.payload_id, tcp.xpos)
    grip = m.actuator("gripper_joint_1").id
    torque = d.actuator_force[grip]
    bounds = m.actuator_forcerange[grip]
    result.update(
        tick=r.tick,
        time_ns=r.tick * r.dt_ns,
        phase=phase,
        qpos=d.qpos.copy(),
        qvel=d.qvel.copy(),
        qacc=d.qacc.copy(),
        position=obj.xpos.copy(),
        rotation=obj.xmat.reshape(3, 3).copy(),
        relative=R.T @ (obj.xpos - tcp.xpos),
        relative_rotation=R.T @ obj.xmat.reshape(3, 3),
        grip_ctrl=d.ctrl[grip],
        torque_Nm=torque,
        limits_Nm=bounds.copy(),
        at_limit=bool(torque <= bounds[0] or torque >= bounds[1]),
        normal_N={
            n: sum(
                h["local_on_geom2"][0] for h in result["contacts"] if h["other"] == n
            )
            for n in (*FINGERS, r.support)
        },
    )
    return result
