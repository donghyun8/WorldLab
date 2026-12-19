"""State BC ablations. No Torch or training data needed by the deployed controller."""

import json
from collections import deque

import numpy as np

from experiments.state_bc import Network
from sdk.bc_features import NAMES, vector

INIT = (17, 29, 43)
TEST = tuple(range(4100, 4150))
FIXED = ("E1", "E1-T", "E1-Q", "E1-QT")
MODES = {
    "C": ("24", "8", "4", "1", "TE"),
    "C24": ("24",),
    "M": ("1", "4"),
    "C8": ("1",),
    "M8": ("1",),
    "E3": ("1",),
    "E3-Q": ("1",),
    **{name: ("1",) for name in FIXED},
}
HORIZON = 160
DISTURB = 20
RECOVER = range(21, 25)


def design(run):
    if run not in MODES:
        raise ValueError(run)
    fixed = run in FIXED
    group = "fixed" if fixed else ("mixed" if run in ("M", "M8") else "clean")
    profile = "state_only" if fixed else "privileged_state"
    names = NAMES[profile].copy()
    if "-Q" in run:
        del names[7:14]
    if run.endswith("T"):
        names.append("elapsed_fraction")
    return {
        "run": run,
        "group": group,
        "profile": profile,
        "features": names,
        "horizon": 1 if run.startswith("E") else 24,
        "stride": 24 if run == "C24" else 1,
        "repeat": 8 if run in ("M8", "C8") else 1,
        "control": "absolute_rad_linear5_20hz",
        "lock_constant_axes": True,
        "max_steps": HORIZON,
    }


def features(x, step, run):
    if "-Q" in run:
        x = np.concatenate((x[..., :7], x[..., 14:]), axis=-1)
    if run.endswith("T"):
        time = np.asarray(step, dtype=np.float32) / HORIZON
        x = np.concatenate((x, time[..., None]), axis=-1)
    return x


def windows(state, action, h, stride=1, clean=None):
    """Hold supervision beyond end. Before perturbation, label against the undisturbed plan."""
    if len(state) != len(action) or not len(state):
        raise ValueError("invalid episode")
    starts = np.arange(0, len(state), stride)
    t = starts[:, None] + np.arange(h)
    pad = t >= len(action)
    idx = np.minimum(t, len(action) - 1)
    labels = action[idx].copy()
    replace = np.zeros_like(pad)
    if clean is not None:
        if clean.shape != action.shape or not np.array_equal(
            np.flatnonzero(np.any(action != clean, axis=1)), list(RECOVER)
        ):
            raise ValueError("unexpected intervention labels")
        replace = (starts[:, None] <= DISTURB) & np.isin(t, list(RECOVER))
        labels[replace] = clean[idx[replace]]
    return starts, labels, pad, replace


def ensemble(chunks):
    # Predictions ending at the current tick come from different offsets.
    preds = np.stack([chunk[age] for age, chunk in enumerate(reversed(chunks))])
    return np.average(preds, axis=0, weights=np.exp(-0.1 * np.arange(len(preds))))


class Model(Network):
    def __init__(self, path, run, seed):
        with np.load(path, allow_pickle=False) as f:
            self.spec = json.loads(str(f["spec"]))
            self.params = {k: f[k] for k in f.files if k != "spec"}
        if self.spec["seed"] != seed or any(self.spec[k] != v for k, v in design(run).items()):
            raise ValueError("invalid model contract")
        self.h = self.spec["horizon"]


class Controller:
    def __init__(self, model, mode):
        self.model = model
        self.run = model.spec["run"]
        if mode not in MODES[self.run]:
            raise ValueError(mode)
        self.mode = mode
        self.k = 1 if mode == "TE" else int(mode)
        self.history = deque(maxlen=model.h)
        self.step = 0
        self.calls = 0

    def __call__(self, obs):
        i = self.step
        self.step += 1
        if i % self.k == 0:
            x = vector(self.model.spec["profile"], obs["state"], obs.get("privileged"))
            self.history.append(self.model.predict(features(x, i, self.run))[0])
            self.calls += 1
        if self.mode == "TE":
            return ensemble(self.history)
        return self.history[-1][i % self.k].copy()
