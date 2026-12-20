"""Replay the validation-selected CPU State ACT at the same precision used during evaluation."""

import argparse
import json
from pathlib import Path

import torch

from examples.replay_state import show
from experiments.act_eval import FINAL
from experiments.act_state import Control, load
from experiments.d2 import INIT
from sdk.episode_io import checksum
from sdk.paired_camera import visual_scene
from sdk.pick import Reset


def replay(root, seed, init, dump):
    torch.set_num_threads(1)
    selection = json.loads((root / "selection.json").read_bytes())
    profile = root / "profile.json"
    trace = root / "new" / f"paired-{seed}.npz"
    trial = json.loads(trace.with_suffix(".json").read_bytes())
    if (
        trial["weights"] != selection["weights"]
        or checksum(trace) != trial["trace"]
        or checksum(profile) != selection["profile"]
    ):
        raise ValueError("frozen inputs differ")
    for tag, file, mode, s, digest in selection["weights"]:
        if tag == selection["choice"]["name"] and init == s:
            path = root / "models" / file
            if checksum(path) != digest:
                raise ValueError("checkpoint mismatch")
            name = f"{tag}_{mode}_{init}"
            print("State ACT", name, seed, flush=True)
            return show(
                root,
                seed,
                dump,
                Control(*load(path, "cpu", mode)),
                Reset(**json.loads(profile.read_bytes())),
                name,
                f"ACT  /  H 24  /  {mode}",
                trace_path=trace,
                scene_for_render=visual_scene,
            )
    raise ValueError("missing policy")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", default=FINAL[0], type=int, choices=FINAL)
    p.add_argument("--init", default=INIT[0], type=int, choices=INIT)
    p.add_argument("--dump", type=Path)
    args = p.parse_args()
    replay(args.root, args.seed, args.init, args.dump)
