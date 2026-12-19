"""Post-test failure audit on frozen nominal runs only. Does not select models."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.bc_collect import TEST
from experiments.state_bc import Policy
from sdk.episode_io import checksum
from sdk.pick import PickEnv, Reset


def audit(job):
    root, seed, run = job
    path = root / f"policies/{run}.npz"
    frozen = json.loads((root / "test/freeze.json").read_bytes())
    if checksum(path) != frozen["policies"][run]:
        raise ValueError("checkpoint mismatch")
    profile = Reset(**json.loads((root / "screen/selected.json").read_bytes()))
    policy = Policy(path, run)
    excess = []
    with PickEnv(profile=profile, privileged=True) as env, np.load(root / f"test/{seed}-0.npz") as trace:
        obs, _ = env.reset(seed=seed)
        rest_peak = 0
        for expected in trace[f"{run}_commands"]:
            raw = policy(obs)
            cmd = np.clip(raw, env.action_space.low, env.action_space.high)
            np.testing.assert_array_equal(cmd, expected)
            excess.append(abs(raw - cmd))
            obs, reward, _, _, info = env.step(cmd)
            rest_peak = max(rest_peak, env.task.rest)
        np.testing.assert_array_equal(obs["state"][:7], trace[f"{run}_q"][-1])
        if not env.done:
            raise ValueError("incomplete trace")
        err = (obs["privileged"][:3] - env.task.goal) * 1000
        return dict(
            seed=seed,
            run=run,
            reason=info["reason"],
            placed=bool(reward),
            limits=(np.array(excess) > 0).sum(axis=0).tolist(),
            excess_rad=np.max(excess, axis=0).tolist(),
            rest_sampled_ms=rest_peak,
            final_rest_ms=env.task.rest,
            xy_mm=float(np.linalg.norm(err[:2])),
            z_mm=float(err[2]),
            gap_mm=1000 * env.r.opening(),
            speed_mm_s=1000 * np.linalg.norm(env.r.data.joint("block").qvel[:3]),
        )


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for row in pool.map(audit, [(Path(sys.argv[1]), s, r) for s in TEST for r in ("E3", "E3C")]):
            print(json.dumps(row), flush=True)
