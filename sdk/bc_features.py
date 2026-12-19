"""The same physical feature order at demonstration export and deployment."""

import numpy as np

GOALS = [f"joint_{j}" for j in range(1, 6)] + ["gripper"]
Q = [f"{kind}_{j}" for kind in ("position", "velocity") for j in range(1, 8)]
LAST = ["target_" + n for n in GOALS]
GT = ["block_" + c for c in ("x", "y", "z", "qx", "qy", "qz", "qw")] + ["goal_" + c for c in "xyz"]
NAMES = {
    "legacy": Q + LAST,
    "vision": Q,
    "state_only": Q,
    "privileged_state": Q + GT,
    "privileged_history": Q + GT + LAST,
}


def contract(profile):
    return dict(
        observation_profile=profile,
        uses_simulator_gt="block_x" in NAMES[profile],
        state_names=NAMES[profile],
        action_names=GOALS,
        orientation="unit_xyzw_positive_w_first_nonzero_tie",
        coordinates="world_m_rad",
    )


def canonical(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 1e-5:
        raise ValueError("invalid unit quaternion")
    q = q / np.linalg.norm(q)
    for c in q[[3, 0, 1, 2]]:
        if c != 0:
            return -q if c < 0 else q


def vector(profile, state, privileged=None):
    x = np.asarray(state, dtype=np.float64)
    if x.shape != (20,) or not np.isfinite(x).all():
        raise ValueError("expected complete P1-C proprioception")
    values = [x[:14]]
    if contract(profile)["uses_simulator_gt"]:
        p = np.asarray(privileged, dtype=np.float64)
        if p.shape != (10,) or not np.isfinite(p).all():
            raise ValueError("missing privileged observation")
        values.extend([p[:3], canonical(p[3:7]), p[7:]])
    if profile in ("legacy", "privileged_history"):
        values.append(x[14:])
    return np.concatenate(values).astype(np.float32)


def from_row(profile, row, meta):
    p = None
    if contract(profile)["uses_simulator_gt"]:
        gt = row["gt"]
        p = [*gt["xyz"], *gt["xyzw"], *meta["goal_m"]]
    return vector(profile, row["observation.state"], p)
