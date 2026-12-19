"""Open-loop mean control vs. independent placement. Run as python -m experiments.bc_screen."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sdk.manipulator import trajectory
from sdk.pick import PickEnv, Reset


def plan(env):
    return np.array([np.r_[q, g] for _, q, g in trajectory(env.r)])[4::5]


def screen_one(args):
    profile, seed, mean = args
    with PickEnv(profile=profile) as e:
        obs, _ = e.reset(seed=seed)
        if seed < 50:
            return plan(e)
        commands = mean if mean is not None else plan(e)
        e.task.keep_contacts = False
        for a in commands:
            _, _, term, trunc, _ = e.step(a)
            if term or trunc:
                break
        return dict(
            seed=seed,
            method="mean" if mean is not None else "expert",
            reason=e.task.reason,
            early=e.task.early_contact,
            grasp=e.task.grasped,
            hold=e.task.verified,
            error_mm=float(np.linalg.norm(e.r.data.body("block").xpos[:2] - e.task.goal[:2]) * 1000),
        )


def main(root, workers):
    root.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(workers) as pool:
        for mm, yaw in [(5, 0.03), (20, 0.15), (25, 0.2)]:
            profile = Reset(mm / 1000, yaw, independent=True)
            avg = np.mean(list(pool.map(screen_one, [(profile, i, None) for i in range(50)])), axis=0)
            np.save(root / f"mean{mm}.npy", avg)
            rows = []
            for a in (avg, None):
                trials = list(pool.map(screen_one, [(profile, i, a) for i in range(100, 150)]))
                print(
                    mm,
                    yaw,
                    trials[0]["method"],
                    sum(t["reason"] == "placed" for t in trials),
                    "grasp",
                    sum(t["grasp"] for t in trials),
                    "early",
                    sum(t["early"] for t in trials),
                    flush=True,
                )
                rows.extend(trials)
                (root / f"screen{mm}.json").write_text(json.dumps(rows))
            if sum(r["reason"] == "placed" for r in rows[:50]) <= 5 and all(
                r["reason"] == "placed" and not r["early"] for r in rows[50:]
            ):
                (root / "selected.json").write_text(json.dumps(vars(profile)))
                return
    raise RuntimeError("no discriminative safe range")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    main(a.root, a.workers)
