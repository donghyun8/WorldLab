"""Matched LeRobot ACT rollouts. Select from validation only and freeze before the two test cohorts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import sleep

import numpy as np
import torch

from experiments.act_state import VARIANTS, Control, load
from experiments.d2 import INIT, Controller, Model
from experiments.d2_eval import rollout
from experiments.d3 import TEST, VAL
from sdk.episode_io import checksum
from sdk.pick import PickEnv, Reset

FINAL = tuple(range(5200, 5250))
MODES = ("K24", "TE")
torch.set_num_threads(1)


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False))
    temp.replace(path)


@lru_cache(maxsize=6)
def model(path, mode, init, digest):
    if checksum(path) != digest:
        raise ValueError("changed model")
    if mode == "S0":
        return Model(path, "C24", init)
    return load(path, "cpu", mode)


def trial(job):
    root, split, seed, key, weights = job
    dest = root / split / f"{key}-{seed}"
    record = dest.with_suffix(".json")
    archive = dest.with_suffix(".npz")
    if record.exists():
        rows = json.loads(record.read_bytes())
        if rows["weights"] != weights or rows["trace"] != checksum(archive):
            raise ValueError("unverified trial cache")
        return rows["rows"]
    cfg = Reset(**json.loads((root / "profile.json").read_bytes()))
    data = {}
    rows = []
    with PickEnv(profile=cfg, privileged=True) as e:
        e.reset(seed=seed)
        expert, ref = rollout(e)
        if not expert["placed"]:
            raise ValueError(("expert failed", seed))
        data["ref"] = ref["tcp"]
        for name, path, mode, init, digest in weights:
            net = model(root / "models" / path, mode, init, digest)
            policy = Controller(net, "24") if mode == "S0" else Control(*net)
            row, trace = rollout(e, policy, reference=ref)
            rows.append(dict(row, name=name, init=init, mode=mode))
            for k, v in trace.items():
                data[f"{name}_{mode}_{init}_{k}"] = v
    np.savez_compressed(archive, **data)
    save(record, dict(weights=weights, trace=checksum(archive), rows=rows))
    return rows


def summarize(rows):
    out = []
    for name, mode in sorted({(r["name"], r["mode"]) for r in rows}):
        selected = [r for r in rows if (r["name"], r["mode"]) == (name, mode)]
        pairs = {(r["seed"], r["init"]) for r in selected}
        if len(pairs) != len(selected):
            raise ValueError("duplicate trial")
        out.append(
            dict(
                name=name,
                mode=mode,
                n=len(selected),
                **{
                    field: sum(r[field] for r in selected)
                    for field in ("grasp", "hold", "arrive", "placed")
                },
                by_init=[
                    sum(r["placed"] for r in selected if r["init"] == s) for s in INIT
                ],
                xy=float(np.mean([r["xy_mm"] for r in selected])),
            )
        )
    return out


def evaluate(root, prev, workers, watch):
    for folder in ["val", "test", "new"]:
        (root / folder).mkdir(exist_ok=True)

    def weights(name, mode, s):
        p = (prev if name == "C24" else root) / (
            "policies" if name == "C24" else "models"
        )
        file = p / f"{name}-{s}.{'npz' if name == 'C24' else 'pt'}"
        meta = file.with_suffix(".json")
        while watch and not meta.is_file():
            sleep(3)
        sha = json.loads(meta.read_bytes())["sha256"]
        if name == "C24":
            if checksum(file) != sha:
                raise ValueError("S0 mismatch")
            (root / "models" / file.name).write_bytes(file.read_bytes())
        return [name, file.name, mode, s, sha]

    def jobs(split, key, seeds, w):
        return [(root, split, s, key, w) for s in seeds]

    def collect(pool, work):
        return [r for rs in pool.map(trial, work) for r in rs]

    validation = []
    with ProcessPoolExecutor(workers) as pool:
        for name in VARIANTS:
            for init in INIT:
                w = [weights(name, m, init) for m in MODES]
                rs = collect(pool, jobs("val", f"{name}_{init}", VAL, w))
                validation.extend(rs)
                print(name, init, summarize(rs), flush=True)
        totals = summarize(validation)
        if len(totals) != len(VARIANTS) * len(MODES) or any(
            r["n"] != 3 * len(VAL) for r in totals
        ):
            raise ValueError("incomplete validation")
        chosen = min(
            totals,
            key=lambda r: (-r["placed"], -r["arrive"], r["xy"], r["name"], r["mode"]),
        )
        w = [weights(chosen["name"], chosen["mode"], s) for s in INIT] + [
            weights("C24", "S0", s) for s in INIT
        ]
        selection = dict(
            choice=chosen,
            weights=w,
            validation=totals,
            profile=checksum(root / "profile.json"),
        )
        path = root / "selection.json"
        if path.exists() and json.loads(path.read_bytes()) != selection:
            raise ValueError("selection changed")
        save(path, selection)
        print("selected", chosen, flush=True)
        for split, seeds in [("test", TEST), ("new", FINAL)]:
            rows = collect(pool, jobs(split, "paired", seeds, w))
            scores = summarize(rows)
            if len(scores) != 2 or any(r["n"] != 3 * len(seeds) for r in scores):
                raise ValueError("incomplete test")
            if split == "test":
                for seed in seeds:
                    with (
                        np.load(prev / "B" / f"{seed}.npz") as old,
                        np.load(root / split / f"paired-{seed}.npz") as new,
                    ):
                        for s in INIT:
                            for k in ("commands", "q", "xyz"):
                                np.testing.assert_array_equal(
                                    old[f"C24_{s}_24_{k}"], new[f"C24_S0_{s}_{k}"]
                                )
            print(split, scores, flush=True)
            save(root / f"{split}.json", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("prev", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    evaluate(args.root, args.prev, args.workers, args.watch)
