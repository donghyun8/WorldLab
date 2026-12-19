"""Post-hoc replay of P1-D to distinguish saturation from closing at the wrong time."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.state_bc import Policy
from sdk.episode_io import checksum
from sdk.pick import PickEnv, Reset


def phase(i, targets):
    if i >= len(targets):
        return "past_expert"
    g = targets[i, 5]
    if g == 0:
        return "closed"
    if i and g > targets[i - 1, 5]:
        return "release"
    if i and g < targets[i - 1, 5]:
        return "closing"
    return "open"


def inspect(job):
    root, seed = job
    cfg = Reset(**json.loads((root / "screen/selected.json").read_bytes()))
    policy = Policy(root / "policies/E3C.npz", "E3C")
    result = []
    with PickEnv(profile=cfg, privileged=True) as e, np.load(root / f"test/{seed}-0.npz") as z:
        obs, _ = e.reset(seed=seed)
        e.task.keep_contacts = False
        target = z["expert_commands"]
        q, xyz = z["E3C_q"], z["E3C_xyz"]
        for i, expected in enumerate(z["E3C_commands"]):
            raw = policy(obs)
            cmd = raw.clip(e.action_space.low, e.action_space.high)
            np.testing.assert_array_equal(cmd, expected)
            obs, reward, *_ = e.step(cmd)
            np.testing.assert_array_equal(q[i], obs["state"][:7])
            np.testing.assert_array_equal(xyz[i], e.r.data.body("block").xpos)
            result.append(
                {
                    "seed": seed,
                    "step": i,
                    "phase": phase(i, target),
                    "raw": float(raw[-1]),
                    "excess": float(abs(raw[-1] - cmd[-1])),
                }
            )
        return [dict(r, placed=bool(reward)) for r in result]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    frozen = json.loads((root / "test/freeze.json").read_bytes())
    if checksum(root / "policies/E3C.npz") != frozen["policies"]["E3C"]:
        raise ValueError("checkpoint mismatch")
    with ProcessPoolExecutor(4) as pool:
        trials = pool.map(inspect, [(root, i) for i in frozen["seeds"]])
        rows = [row for trial in trials for row in trial]
    Path(sys.argv[2]).write_text(json.dumps(rows))
    for tag in sorted({r["phase"] for r in rows}):
        a = [r for r in rows if r["phase"] == tag]
        x = [r["excess"] for r in a if r["excess"]]
        print(tag, len(a), len(x), np.percentile(x, [50, 95, 100]) if x else [])
    assert len(rows) == 4340 and sum(r["excess"] > 0 for r in rows) == 1761
