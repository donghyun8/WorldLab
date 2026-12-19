"""P1-C engine evidence. No model training."""

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from demo_episode import teleop
from physics.omx import target
from sdk.episode_io import read_episode
from sdk.episodes import Reset, record


def collect(root):
    variants = {
        "base": {},
        "subscene": dict(partial=True),
        "recovery": dict(
            profile=Reset(0.005, 0.03, (0.023, 0.027), (0.76, 0.84), (0.7, 0.9)), perturb_m=0.005
        ),
        "slippery": dict(profile=Reset(pad_mu=(0.08, 0.08))),
        "chunk": dict(chunk=True),
        "input": dict(operator=partial(teleop, keys=["", "J", "G", "N", "Space", "A", "P"]), horizon=12),
    }
    results = {}
    for name, args in variants.items():
        start = perf_counter()
        path = record(root / name, seed=13, **args)
        elapsed = perf_counter() - start
        meta, frames, steps = read_episode(path)
        scene = meta["scene"]
        block = scene["objects"][-1]
        final = frames[-1]["gt"]["xyz"]
        goal = target(scene["omx"], True, block["size_m"][2] / 2)
        delta = np.linalg.norm(final[:2] - goal[:2])
        times = np.diff([f["observation_available_ns"] for f in frames]) * 1e-6
        recovery = [
            np.linalg.norm(np.subtract(f["gt"]["tcp"][:2], f["gt"]["xyz"][:2])) * 1000
            for f, s in zip(frames[1:], steps)
            if s["phase"] in ("disturbance", "recovery")
        ]
        results[name] = dict(
            path=str(path.relative_to(root)),
            steps=len(steps),
            observations=len(frames),
            duration_s=elapsed,
            mean_ms=times.mean(),
            p95_ms=np.percentile(times, 95),
            p99_ms=np.percentile(times, 99),
            hz=1000 / times.mean(),
            strict_save_ms=meta["storage_mean_ms"],
            reason=meta["reason"],
            error_mm=float(delta * 1000),
            peak_mm=meta["peak_lift_m"] * 1000,
            recovery_xy_mm=recovery,
            events=[e for s in steps for e in s["events"]],
            mass_kg=block["mass_kg"],
            pair_mu={p["roles"][1]: p["friction"][0] for p in scene["contact_pairs"]},
            removed=scene.get("subscene", {}).get("removed", []),
        )
        print(name, json.dumps(results[name]), flush=True)
        (root / "results.json").write_text(json.dumps(results, indent=2))
        if name in ("base", "subscene", "recovery", "chunk") and meta["reason"] != "placed":
            raise ValueError(name)
        if name == "slippery" and meta["reason"] == "placed":
            raise ValueError(name)
        if name == "input" and (
            meta["reason"] != "operator_stop"
            or results[name]["events"] != ["joint", "grip", "step", "pause", "-x", "pick"]
        ):
            raise ValueError("game controls")
        if name == "recovery" and not recovery[-1] < recovery[0]:
            raise ValueError("no recovery")
        if name == "subscene":
            _, obs, actions = read_episode(root / results["base"]["path"])
            for a, b in zip(frames, obs, strict=True):
                for k in ("observation.state", "gt", "sensor_sha256", "observation_tick"):
                    if a[k] != b[k]:
                        raise ValueError(f"subscene {a['frame_index']} {k}")
            for a, b in zip(steps, actions, strict=True):
                for k in ("physics_sha256", "contacts", "controls", "reward", "terminated", "truncated"):
                    if a[k] != b[k]:
                        raise ValueError(f"subscene {a['frame_index']} {k}")
            print("Subscene exact match (physics, contacts, rewards, RGB8, FP32 Z, ID16)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=False)
    collect(args.root)
