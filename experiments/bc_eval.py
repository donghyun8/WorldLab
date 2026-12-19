"""Closed-loop MuJoCo evaluation. No camera, no task phase or tick supplied to the network."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.bc_collect import DISTURB_M, TEST, VALID
from experiments.state_bc import RUNS, Policy
from sdk.demonstrate import Expert
from sdk.episode_io import checksum
from sdk.pick import PickEnv, Reset


@lru_cache(maxsize=12)
def load_policy(root, run):
    return Policy(root / "policies" / (run + ".npz"), run)


def rollout(root, profile, run, seed, noisy, reference=None):
    privileged = run in RUNS and RUNS[run][1].startswith("privileged")
    with PickEnv(profile=profile, privileged=privileged) as e:
        obs, _ = e.reset(seed=seed)
        e.task.keep_contacts = False
        policy = load_policy(root, run) if run in RUNS else None
        if policy:
            policy.reset()
        if run == "expert":
            expert = Expert(e, DISTURB_M if noisy else 0.0)
        rng = np.random.default_rng([seed, 42])
        delta = None
        if noisy and run != "expert":
            # Use precisely the same external actuator disturbance for every policy.
            delta = reference["delta"]
        trace = []
        clipped = 0
        while not e.done:
            step = len(trace)
            if run == "expert":
                label, action, phase = expert()
                if phase == "disturbance":
                    delta = (step, action - label)
            elif run == "E0":
                action = obs["state"][14:].copy()
            elif run == "random":
                action = reference["commands"][rng.integers(len(reference["commands"]))].copy()
            else:
                action = policy(obs)
            if noisy and run != "expert" and step == delta[0]:
                action += delta[1]
            bounded = np.clip(action, e.action_space.low, e.action_space.high)
            clipped += int(np.any(bounded != action))
            obs, reward, term, trunc, info = e.step(bounded)
            trace.append((obs["state"][:7].copy(), e.r.data.body("block").xpos.copy(), bounded.copy()))
        q, xyz, commands = map(np.array, zip(*trace))
        ref = q if run == "expert" else reference["q"]
        # Compare only their shared time domain, in radians, without terminal padding.
        n = min(len(q), len(ref))
        err = float(np.linalg.norm(xyz[-1, :2] - e.task.goal[:2]))
        drift = np.linalg.norm(xyz[-20:] - xyz[-1], axis=1).max()
        stalled = bool(trunc and e.task.held >= 1000 and err > 0.015 and drift < 0.001)
        result = dict(
            run=run,
            seed=seed,
            perturbed=noisy,
            placed=bool(reward),
            grasp=e.task.grasped,
            hold=e.task.verified,
            arrive=e.task.arrived,
            stall_air=stalled,
            reason=info["reason"],
            steps=len(q),
            hold_max_ms=e.task.max_held,
            early=e.task.early_contact,
            clipped=clipped,
            xy_mm=err * 1000,
            peak_mm=e.task.peak * 1000,
            q_rmse_rad=float(np.mean((q[:n] - ref[:n]) ** 2) ** 0.5),
        )
        return result, dict(q=q, xyz=xyz, commands=commands, delta=delta)


def evaluate(args):
    root, folder, seed, noisy, runs = args
    profile = Reset(**json.loads((root / "screen/selected.json").read_bytes()))
    arrays = {}
    rows = []
    for fixed in (False, True):
        subset = [r for r in runs if (r == "E1") == fixed]
        if not subset:
            continue
        env_profile = Reset(independent=True) if fixed else profile
        ref = None
        for run in ["expert", *subset]:
            row, record = rollout(root, env_profile, run, seed, noisy, ref)
            name = "expert_fixed" if fixed and run == "expert" else run
            row["run"] = name
            if run == "expert":
                ref = record
            rows.append(row)
            for k in ("xyz", "q", "commands"):
                arrays[name + "_" + k] = record[k]
    name = f"{seed}-{int(noisy)}"
    np.savez_compressed(folder / (name + ".npz"), **arrays)
    (folder / (name + ".json")).write_text(json.dumps(rows))
    return rows


def main(root, folder, seeds, runs, workers):
    folder.mkdir(parents=True, exist_ok=False)
    freeze = {run: checksum(root / "policies" / (run + ".npz")) for run in runs if run in RUNS}
    (folder / "freeze.json").write_text(json.dumps(dict(seeds=seeds, policies=freeze, runs=runs)))
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(root, folder, seed, noisy, runs) for seed in seeds for noisy in (False, True)]
        for i, rs in enumerate(pool.map(evaluate, jobs)):
            rows.extend(rs)
            print(
                i + 1, len(jobs), [(r["run"], r["placed"], round(r["peak_mm"])) for r in rs], flush=True
            )
    if any(checksum(root / "policies" / (run + ".npz")) != v for run, v in freeze.items()):
        raise ValueError("checkpoint changed")
    summary = []
    for run in sorted({r["run"] for r in rows}):
        for noisy in (False, True):
            rr = [r for r in rows if r["run"] == run and r["perturbed"] == noisy]
            if sorted(r["seed"] for r in rr) != list(seeds):
                raise ValueError("missing trial")
            metrics = {
                k: sum(int(r[k]) for r in rr)
                for k in ("placed", "grasp", "hold", "arrive", "stall_air", "early", "clipped")
            }
            for k in ("xy_mm", "peak_mm", "q_rmse_rad", "steps", "hold_max_ms"):
                metrics[k] = float(np.mean([r[k] for r in rr]))
            summary.append(dict(run=run, perturbed=noisy, n=len(rr), **metrics))
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--runs", nargs="+", choices=["random", "E0", *RUNS], default=["random", "E0", *RUNS])
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    main(a.root, a.root / a.split, VALID if a.split == "val" else TEST, a.runs, a.workers)
