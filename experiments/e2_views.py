"""Controlled one/two-view ACT fits using the same immutable ImageNet feature cache."""

import json
import sys
from pathlib import Path
from time import perf_counter

import torch

from experiments.vision_act import (
    KEYS,
    Inputs,
    cache_maps,
    dataset,
    fit_views,
    policy,
    statistics,
)
from sdk.episode_io import checksum

VIEWS = {"dual": KEYS, "wrist": KEYS[:1], "fixed": KEYS[1:]}


def train(base, root):
    root.mkdir(exist_ok=True, parents=True)
    seeds = list(range(1000, 1150))
    previous = json.loads((base / "vision/model.json").read_bytes())
    paths, x, a = dataset(base, seeds)
    if (
        previous["seeds"] != seeds
        or [checksum(p / "manifest.json") for p in paths] != previous["sources"]
    ):
        raise ValueError("changed P1-E sources")
    stats = statistics(x, a)
    cache = policy("cuda", True)
    before = perf_counter()
    maps = cache_maps(paths, cache, Inputs(stats, "cuda"))
    print("shared cache seconds", perf_counter() - before, flush=True)
    for view, keys in VIEWS.items():
        for seed in (17, 29, 43):
            if view == "dual" and seed == 17:
                continue
            folder = root / f"{view}-{seed}"
            folder.mkdir(exist_ok=True)
            if (folder / "model.json").exists():
                r = json.loads((folder / "model.json").read_bytes())
                if (
                    r["sha256"] != checksum(folder / "model.pt")
                    or r["init"] != seed
                    or r["cameras"] != list(keys)
                    or r["sources"] != previous["sources"]
                    or r["steps"] != 4000
                ):
                    raise ValueError("training cache mismatch")
                continue
            print(view, seed, flush=True)
            start = perf_counter()
            torch.manual_seed(seed)
            torch.cuda.reset_peak_memory_stats()
            net = policy("cuda", True, keys)
            if any(
                not torch.equal(v, cache.model.backbone.state_dict()[k])
                for k, v in net.model.backbone.state_dict().items()
            ):
                raise ValueError("non-shared backbone")
            fit_views(
                base,
                folder,
                seeds,
                paths,
                x,
                a,
                dict(stats, keys=list(keys)),
                net,
                {k: maps[k] for k in keys},
                seed,
                False,
                start,
            )
            del net


if __name__ == "__main__":
    torch.set_num_threads(2)
    train(*map(Path, sys.argv[1:]))
