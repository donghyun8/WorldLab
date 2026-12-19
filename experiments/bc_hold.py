"""Validation-only intervention: expert until first hold interval, then frozen 1-step E3."""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.bc_collect import VALID
from experiments.state_bc import Policy
from sdk.demonstrate import Expert
from sdk.pick import PickEnv, Reset


def check(root, seed):
    policy = Policy(root / "policies/E3.npz", "E3")
    profile = Reset(**json.loads((root / "screen/selected.json").read_bytes()))
    with PickEnv(profile=profile, privileged=True) as env:
        obs, _ = env.reset(seed=seed)
        env.task.keep_contacts = False
        expert = Expert(env)
        while True:
            _, a, phase = expert()
            if phase == "hold":
                break
            obs = env.step(a)[0]
        tick = env.r.tick
        assert env.task.held > 0 and not env.task.verified
        start = obs["privileged"][:3]
        history = []
        dropped = None
        while not env.done:
            a = policy(obs)
            obs, _, _, _, _ = env.step(np.clip(a, env.action_space.low, env.action_space.high))
            history.append(obs["privileged"][:3])
            if not env.task.held and dropped is None:
                dropped = env.r.tick - tick
        xyz = np.array(history)
        drift = float(np.linalg.norm(xyz[-20:] - xyz[-1], axis=1).max())
        return dict(
            seed=seed,
            handoff_tick=tick,
            first_break_ms=dropped,
            hold=env.task.verified,
            max_shift_first_second_mm=float(np.linalg.norm(xyz[:20] - start, axis=1).max() * 1000),
            reason=env.task.reason,
            final_held_ms=env.task.held,
            last_second_motion_mm=drift * 1000,
            frozen_air=bool(
                env.task.held >= 1000
                and drift < 0.001
                and np.linalg.norm(xyz[-1, :2] - env.task.goal[:2]) > 0.015
            ),
        )


if __name__ == "__main__":
    for seed in VALID:
        print(json.dumps(check(Path(sys.argv[1]), seed)), flush=True)
