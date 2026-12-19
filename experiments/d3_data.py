"""Collect actual nominal validation trajectories for intermediate offline scores."""

import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.d3 import INIT, VAL
from sdk.bc_features import vector
from sdk.demonstrate import Expert
from sdk.episode_io import checksum
from sdk.pick import PickEnv, Reset


def collect(job):
    profile, seed = job
    with PickEnv(profile=profile, privileged=True) as e:
        obs, _ = e.reset(seed=seed)
        e.task.keep_contacts = False
        expert = Expert(e)
        x = []
        a = []
        tcp = []
        while not e.done:
            x.append(vector("privileged_state", obs["state"], obs["privileged"]))
            cmd = expert()[1]
            a.append(cmd)
            obs, reward, *_ = e.step(cmd)
            tcp.append(e.r.data.body("end_effector_link").xpos.copy())
        if not reward or len(x) < 139:
            raise ValueError((seed, len(x), e.task.reason))
        return np.array(x[:139]), np.array(a[:139], np.float32), np.array(tcp[:139]), len(x)


def prepare(old, root):
    (root / "policies").mkdir(parents=True, exist_ok=False)
    profile = old / "profile.json"
    shutil.copyfile(profile, root / "profile.json")
    for prev, name in [("C", "N0"), ("C24", "C24"), ("E1", "F0"), ("M", "M")]:
        freeze = json.loads((old / ("fixed" if prev == "E1" else "test") / "freeze.json").read_bytes())
        for s in INIT:
            path = old / "policies" / f"{prev}-{s}.npz"
            if (
                checksum(path) != freeze["hashes"][path.name]
                or checksum(profile) != freeze["hashes"]["profile.json"]
            ):
                raise ValueError("invalid D2 source")
            shutil.copyfile(path, root / "policies" / f"{name}-{s}.npz")
    cfg = Reset(**json.loads(profile.read_bytes()))
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(collect, [(cfg, s) for s in VAL]))
    x, a, tcp, n = map(np.array, zip(*rows))
    np.savez(root / "validation.npz", x=x, a=a, tcp=tcp, seeds=VAL, lengths=n)
    print(VAL, n, flush=True)


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
