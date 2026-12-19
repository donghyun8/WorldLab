"""Train-only transforms and dependency-light deployment of the measured tanh MLP."""

import json
from pathlib import Path

import numpy as np

from sdk.bc_features import contract, vector

# group, observation contract, command horizon at 20 Hz
RUNS = {
    "E1": ("fixed", "state_only", 1),
    "E2": ("clean", "state_only", 1),
    "E3": ("clean", "privileged_state", 1),
    "E4": ("clean", "privileged_history", 1),
    "E5": ("mixed", "privileged_state", 1),
    "E3C": ("clean", "privileged_state", 24),
}


def thresholds(names):
    # SI: micrometre for position, unitless for quaternion, rad or rad/s for robot axes.
    return np.array([1e-6 if n.startswith(("block_", "goal_")) else 1e-3 for n in names])


def fit(x, eps):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("invalid training array")
    sd = x.std(axis=0)
    return x.mean(axis=0), np.where(sd < eps, 1.0, sd), sd


def normalize(x, center, scale):
    return ((x - center) / scale).astype(np.float32)


class Network:
    def predict(self, x):
        p = self.params
        y = normalize(x, p["xmean"], p["xscale"])
        for i in range(3):
            y = y @ p[f"w{i}"].T + p[f"b{i}"]
            if i < 2:
                if self.spec.get("activation", "tanh") == "silu":
                    y = y * np.exp(-np.logaddexp(0.0, -y))
                else:
                    y = np.tanh(y)
        y = y.reshape((-1, self.h, 6)) * p["yscale"] + p["ymean"]
        y[..., p["locked"]] = p["ymean"][p["locked"]]
        if not np.isfinite(y).all():
            raise ValueError("non-finite predicted action")
        return y


class Policy(Network):
    def __init__(self, path, run):
        group, profile, self.h = RUNS[run]
        self.profile = profile
        with np.load(Path(path), allow_pickle=False) as f:
            self.spec = json.loads(str(f["spec"]))
            self.params = {k: f[k] for k in f.files if k != "spec"}
        if (
            self.spec["run"] != run
            or self.spec["profile"] != contract(profile)
            or self.spec["horizon"] != self.h
            or self.spec["group"] != group
            or self.spec["control"] != "absolute_rad_linear5_20hz"
            or not self.spec["lock_constant_axes"]
        ):
            raise ValueError("incompatible policy")
        self.pending = []

    def reset(self):
        self.pending.clear()

    def __call__(self, obs):
        if not self.pending:
            x = vector(self.profile, obs["state"], obs.get("privileged"))
            self.pending.extend(self.predict(x)[0])
        return self.pending.pop(0).copy()
