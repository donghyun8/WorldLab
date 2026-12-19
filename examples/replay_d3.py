"""Deploy the policy selected on the 30 validation layouts and check its saved test trace."""

import argparse
import json
from pathlib import Path

from examples.replay_state import show
from experiments.d2 import Controller
from experiments.d3 import TEST, get_model
from experiments.d3_eval import select
from sdk.episode_io import checksum
from sdk.pick import Reset


def replay(root, seed=None, dump=None):
    choice = json.loads((root / "choice.json").read_bytes())
    if list(select(root)) != choice:
        raise ValueError("selection mismatch")
    name, group = choice[-2:]
    folder = root / group
    frozen = json.loads((folder / "freeze.json").read_bytes())
    tag, init, mode = name.split("_")
    profile = root / "profile.json"
    for path in [profile, root / "policies" / f"{tag}-{init}.npz"]:
        if checksum(path) != frozen[path.name]:
            raise ValueError("checkpoint or profile changed")
    if seed is None:
        seed = TEST[0]
        for s in TEST:
            rows = json.loads((folder / f"{s}.json").read_bytes())
            if next(r for r in rows if r["name"] == name)["placed"]:
                seed = s
                break
    if seed not in TEST:
        raise ValueError("not a test layout")
    policy = Controller(get_model(root, tag, int(init)), mode)
    print("selected", name, seed, flush=True)
    show(
        root,
        seed,
        dump,
        policy,
        Reset(**json.loads(profile.read_bytes())),
        name,
        f"H {policy.model.h}   /   K {policy.k}",
        trace_path=folder / f"{seed}.npz",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dump", type=Path)
    args = parser.parse_args()
    replay(args.root, args.seed, args.dump)
