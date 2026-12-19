"""Fixed scene, diagnostic only. Replace selected proprioception channels at inference."""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from experiments.bc_collect import FIXED
from experiments.d2 import INIT, Controller
from experiments.d2_eval import load, rollout
from sdk.pick import PickEnv, Reset


class Oracle:
    def __init__(self, model, x, positions, velocities):
        self.policy = Controller(model, "1")
        self.x = x
        self.positions = positions
        self.velocities = velocities

    @property
    def calls(self):
        return self.policy.calls

    def __call__(self, obs):
        expert = self.x[min(self.calls, len(self.x) - 1)]
        state = obs["state"].copy()
        if self.positions:
            state[:7] = expert[:7]
        if self.velocities:
            state[7:14] = expert[7:]
        return self.policy({"state": state})


def diagnose(source, root):
    t = pq.read_table(source / "v3/fixed/state_only/data")
    if t["frame_index"].to_pylist() != list(range(139)):
        raise ValueError("unexpected fixed episode")
    x = np.array(t["observation.state"].to_pylist())
    with (
        PickEnv(profile=Reset(independent=True), privileged=True) as e,
        np.load(root / f"fixed/{FIXED}-0.npz") as fixed,
    ):
        e.reset(seed=FIXED)
        ref = {k: fixed["expert_" + k] for k in ("labels", "q", "tcp")}
        for seed in INIT:
            for q, dq in [(False, False), (True, False), (False, True), (True, True)]:
                controller = Oracle(load(root, "E1", seed), x, q, dq)
                row, trace = rollout(e, controller, False, ref)
                if not (q or dq):
                    for key in ("q", "commands", "xyz"):
                        np.testing.assert_array_equal(trace[key], fixed[f"E1_{seed}_1_{key}"])
                print(json.dumps(dict(row, init=seed, oracle_q=q, oracle_dq=dq)), flush=True)


if __name__ == "__main__":
    diagnose(Path(sys.argv[1]), Path(sys.argv[2]))
