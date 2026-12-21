"""Training-cohort feasibility only. Does not run either evaluation split."""

import json
from pathlib import Path

from experiments.patch_gate import NOMINAL, SPLIT
from robot_lab import placement, workspace
from sdk.demonstrate import Expert
from sdk.layout import Patch
from sdk.pick import PickEnv


def inspect(profile, seed):
    with PickEnv(profile=profile) as env:
        env.reset(seed=seed)
        env.task.keep_contacts = False
        placement(env.r, workspace(env.r))
        agent = Expert(env)
        steps = 0
        while not env.done:
            _, reward, _, _, info = env.step(agent()[1])
            steps += 1
        return {
            "seed": seed,
            "steps": steps,
            "placed": bool(reward),
            "reason": info["reason"],
        }


if __name__ == "__main__":
    path = Path("outputs/B0/reach.jsonl")
    with path.open("w") as log:
        for name, profile in (
            ("patch", Patch(angle_rad=-0.3400000000000004)),
            ("general", NOMINAL),
        ):
            for seed in SPLIT[name]:
                row = inspect(profile, seed)
                print(json.dumps(row), file=log, flush=True)
                if not row["placed"] or row["steps"] != 139:
                    raise ValueError(row)
