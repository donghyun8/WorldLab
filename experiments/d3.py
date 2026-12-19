"""P1-D.3 split, perturbation scales and physical-input sensitivities."""

import numpy as np

from experiments.d2 import INIT as INIT
from experiments.d2 import Model

VAL = tuple(range(5000, 5030))
TEST = tuple(range(5100, 5150))
LONG = ("Budget", "Large", "SiLU")
NOISE = ("N1", "N2", "N3")
STEPS = (4000, 10000, 20000, 43438)


def sigma(std, locked, kind):
    if kind not in ("N0", *NOISE):
        raise ValueError(kind)
    s = np.zeros_like(std, dtype=float)
    for idx, ceiling, enabled in [(0, 0.001, kind in ("N2", "N3")), (7, 0.01, kind in ("N1", "N3"))]:
        if enabled:
            v = std[idx : idx + 7]
            a = np.where(v < 1e-3, 0, np.minimum(0.02 * v, ceiling))
            a[:5][locked[:5]] = 0
            a[5:] = 0 if locked[5] else min(a[5:])
            s[idx : idx + 7] = a
    return s


def jacobian(net, x):
    """Batched derivative of the first raw command in rad, before actuator clipping."""
    p = net.params
    z = (np.atleast_2d(x) - p["xmean"]) / p["xscale"]
    w = p["w0"].astype(float) / p["xscale"]
    for i in (0, 1):
        z = z @ p[f"w{i}"].T + p[f"b{i}"]
        if net.spec["activation"] == "tanh":
            z = np.tanh(z)
            deriv = 1 - z * z
        else:
            gate = 1 / (1 + np.exp(-z))
            z = z * gate
            deriv = gate + z * (1 - gate)
        w = p[f"w{i + 1}"][: 6 if i else None] @ (deriv[:, :, None] * w)
    w[:, p["locked"]] = 0
    return w * p["yscale"][None, :, None]


def sensitivity(net, x):
    j = jacobian(net, x)

    def mean_norm(block):
        return float(np.linalg.norm(block, axis=(1, 2)).mean())

    return dict(
        q=mean_norm(j[:, :, :7]),
        dq=mean_norm(j[:, :, 7:14]),
        arm_from_fingers=mean_norm(j[:, :5, 12:14]),
        grip_from_arm=mean_norm(j[:, 5:6, 7:12]),
        arm_from_arm=mean_norm(j[:, :5, 7:12]),
        grip_signed=float(np.mean(j[:, 5, 12] - j[:, 5, 13])),
        grip_abs=float(np.mean(abs(j[:, 5, 12] - j[:, 5, 13]))),
    )


def get_model(root, name, seed):
    run = "E1" if name.startswith("F") else "C24" if name == "C24" else "M" if name == "M" else "C"
    return Model(root / "policies" / f"{name}-{seed}.npz", run, seed)
