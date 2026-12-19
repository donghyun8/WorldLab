"""Run validation-selected D.2 policy on a test layout and verify the frozen trace."""

import argparse
import json
from pathlib import Path

from examples.replay_state import show
from experiments.d2 import Controller, Model
from sdk.episode_io import checksum
from sdk.pick import Reset


def replay(root, seed=None, dump=None):
    frozen = json.loads((root / "test/freeze.json").read_bytes())
    name = frozen["choice"]
    run, init, mode = name.split("_")
    checkpoint = root / "policies" / f"{run}-{init}.npz"
    profile = root / "profile.json"
    if (root / "val/choice.txt").read_text() != name or any(
        checksum(p) != frozen["hashes"][p.name] for p in (checkpoint, profile)
    ):
        raise ValueError("selection or file mismatch")
    if seed is None:
        for s in frozen["seeds"]:
            rows = json.loads((root / f"test/{s}-0.json").read_bytes())
            if next(row for row in rows if row["name"] == name)["placed"]:
                seed = s
                break
        else:
            seed = frozen["seeds"][0]
    if seed not in frozen["seeds"]:
        raise ValueError("not a test layout")
    policy = Controller(Model(checkpoint, run, int(init)), mode)
    print("selected", name, seed, flush=True)
    show(
        root,
        seed,
        dump,
        policy,
        Reset(**json.loads(profile.read_bytes())),
        name,
        f"H {policy.model.h}   /   " + ("temporal ensemble" if mode == "TE" else f"K {policy.k}"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--dump", type=Path)
    args = p.parse_args()
    replay(args.root, args.seed, args.dump)
