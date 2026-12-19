"""Matched closed-loop D.2 experiments, with selection on validation only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.bc_collect import DISTURB_M, TRAIN, VALID
from experiments.bc_collect import FIXED as FIXED_SEED
from experiments.d2 import DISTURB, FIXED, INIT, MODES, RECOVER, TEST, Controller, Model
from experiments.d2_clip import phase
from sdk.demonstrate import Expert
from sdk.episode_io import checksum
from sdk.pick import Evaluator, PickEnv, Reset


@lru_cache(None)
def load(root, run, init):
    return Model(root / "policies" / f"{run}-{init}.npz", run, init)


def rollout(env, policy=None, noisy=False, reference=None):
    # Same compiled, immutable layout. Restore all MuJoCo and task state for each treatment.
    env.r.reset()
    env.task = Evaluator(env.r)
    env.task.keep_contacts = False
    env.done = False
    obs = env.observe()
    expert = Expert(env, DISTURB_M if noisy else 0.0) if policy is None else None
    delta = np.zeros(6)
    trace = []
    times = []
    clip = []
    labels = []
    while not env.done:
        t = len(trace)
        if expert:
            target, raw, tag = expert()
            labels.append(target)
            if tag == "disturbance":
                if t != DISTURB:
                    raise ValueError("wrong perturbation time")
                delta = raw - target
        else:
            calls = policy.calls
            start = perf_counter()
            raw = policy(obs)
            latency = perf_counter() - start
            if policy.calls != calls:
                times.append(1000 * latency)
            if noisy and t == DISTURB:
                raw += reference["delta"]
        cmd = raw.clip(env.action_space.low, env.action_space.high)
        clip.append(abs(raw - cmd))
        obs, reward, _, _, info = env.step(cmd)
        trace.append(
            (
                cmd,
                obs["state"][:7],
                obs["state"][7:14],
                obs["privileged"][:3],
                env.r.data.body("end_effector_link").xpos.copy(),
            )
        )
    commands, q, dq, xyz, tcp = map(np.asarray, zip(*trace))
    clip = np.asarray(clip)
    rec = {"commands": commands, "q": q, "dq": dq, "xyz": xyz, "tcp": tcp, "clip": clip}
    if expert:
        if noisy and not np.any(delta):
            raise ValueError("disturbance not applied")
        rec.update(delta=delta, labels=np.asarray(labels))
        reference = rec
    n = min(len(reference["q"]), len(q))
    drift = np.linalg.norm(tcp[:n] - reference["tcp"][:n], axis=1)
    off = np.flatnonzero(drift > 0.01)
    levels = clip[:, 5]
    counts = {}
    for i in np.flatnonzero(levels):
        key = phase(i, reference["labels"])
        counts[key] = counts.get(key, 0) + 1
    t = env.task
    row = {
        "seed": env.seed_used,
        "noisy": noisy,
        "steps": len(q),
        "reason": info["reason"],
        "placed": bool(reward),
        "grasp": t.grasped,
        "hold": t.verified,
        "arrive": t.arrived,
        "early": t.early_contact,
        "rest_ms": t.rest,
        "peak_mm": 1000 * t.peak,
        "xy_mm": 1000 * np.linalg.norm(xyz[-1, :2] - t.goal[:2]),
        "q_rmse": float(np.mean((q[:n] - reference["q"][:n]) ** 2) ** 0.5),
        "first_cm_ms": int((off[0] + 1) * 50) if len(off) else None,
        "speed_max": float(abs(dq).max()),
        "grip_clips": counts,
        "clips": int(np.any(clip > 0, axis=1).sum()),
        "calls": len(times),
        "infer_ms": float(np.mean(times)) if times else None,
        "correction_mse": float(
            np.mean((commands[list(RECOVER)] - reference["labels"][list(RECOVER)]) ** 2)
        )
        if len(q) > max(RECOVER)
        else None,
    }
    return row, rec


def key(run, init, mode):
    return f"{run}_{init}_{mode}"


def variants(split):
    for run, modes in MODES.items():
        if (run in FIXED) != (split == "fixed") or (split == "val" and run.startswith("E")):
            continue
        for init in INIT:
            for mode in modes:
                yield run, init, mode


def job(inputs):
    root, split, seed, noisy = inputs
    folder = root / split
    base = folder / f"{seed}-{int(noisy)}"
    if base.with_suffix(".json").exists():
        return json.loads(base.with_suffix(".json").read_bytes())
    cfg = (
        Reset(**json.loads((root / "profile.json").read_bytes()))
        if split != "fixed"
        else Reset(independent=True)
    )
    with PickEnv(profile=cfg, privileged=True) as env:
        env.reset(seed=seed)
        expert, ref = rollout(env, noisy=noisy)
        rows = [dict(expert, name="expert")]
        arrays = {"expert_" + k: v for k, v in ref.items()}
        for run, init, mode in variants(split):
            policy = Controller(load(root, run, init), mode)
            row, record = rollout(env, policy, noisy, ref)
            name = key(run, init, mode)
            rows.append(dict(row, name=name, run=run, init=init, mode=mode))
            arrays.update({name + "_" + k: v for k, v in record.items()})
    np.savez_compressed(base.with_suffix(".npz"), **arrays)
    tmp = base.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(base.with_suffix(".json"))
    return rows


def summarize(rows):
    out = []
    for name in sorted({r["name"] for r in rows}):
        for noisy in (False, True):
            a = [r for r in rows if r["name"] == name and r["noisy"] == noisy]
            if not a:
                continue
            summary = {"name": name, "noisy": noisy, "n": len(a)}
            for k in ["placed", "grasp", "hold", "arrive", "early", "steps", "calls", "clips"]:
                summary[k] = sum(int(r[k]) for r in a)
            for k in [
                "xy_mm",
                "peak_mm",
                "q_rmse",
                "infer_ms",
                "correction_mse",
                "first_cm_ms",
                "speed_max",
            ]:
                v = [r[k] for r in a if r[k] is not None]
                summary[k] = float(np.mean(v)) if v else None
            out.append(summary)
    return out


def select(rows):
    scores = []
    for run, init, mode in variants("val"):
        name = key(run, init, mode)
        a = [r for r in rows if r["name"] == name]
        scores.append(
            (
                -sum(r["placed"] for r in a),
                -sum(r["placed"] for r in a if not r["noisy"]),
                np.mean([r["xy_mm"] for r in a]),
                name,
            )
        )
    return min(scores)[-1]


def evaluate(root, split, workers):
    folder = root / split
    folder.mkdir(exist_ok=True)
    seeds = {"test": TEST, "val": VALID, "fixed": [FIXED_SEED]}[split]
    if set(TEST) & {*TRAIN, *VALID, FIXED_SEED, *range(3000, 3030)}:
        raise ValueError("test leakage")
    cases = [
        (root, split, s, n) for s in seeds for n in ((False,) if split == "fixed" else (False, True))
    ]
    names = ["expert", *(key(*v) for v in variants(split))]

    def hashes():
        files = [root / "profile.json"] + [
            root / "policies" / f"{run}-{init}.npz"
            for run, init in sorted({(r, i) for r, i, _ in variants(split)})
        ]
        return {p.name: checksum(p) for p in files}

    checks = hashes()
    choice = None
    if split == "test":
        choice = (root / "val/choice.txt").read_text()
        prior = json.loads((root / "val/freeze.json").read_bytes())
        if choice not in names or any(checks[k] != v for k, v in prior["hashes"].items()):
            raise ValueError("selection mismatch")
    freeze = folder / "freeze.json"
    data = json.dumps(
        {"seeds": seeds, "methods": names, "hashes": checks, "choice": choice}, sort_keys=True
    )
    if freeze.exists() and freeze.read_text() != data:
        raise ValueError("resume would mix weights")
    freeze.write_text(data)
    rows = []
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for j, batch in enumerate(pool.map(job, cases)):
            _, _, s, n = cases[j]
            if [v["name"] for v in batch] != names or any(
                v["seed"] != s or v["noisy"] != n for v in batch
            ):
                raise ValueError("trial mismatch")
            rows.extend(batch)
            print(split, j + 1, len(cases), len(rows), round(perf_counter() - start, 2), flush=True)
    if checks != hashes():
        raise ValueError("changed weights")
    (folder / "summary.json").write_text(json.dumps(summarize(rows), indent=2))
    if split == "val":
        choice = select(rows)
        (folder / "choice.txt").write_text(choice)
        print("selected", choice, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--split", choices=["val", "fixed", "test", "all"], default="all")
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    for split in ["fixed", "val", "test"] if args.split == "all" else [args.split]:
        evaluate(args.root, split, args.workers)
