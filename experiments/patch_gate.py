"""Phase B preflight. No access to either final evaluation cohort."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from sdk.layout import Patch, Reset
from sdk.policy_package import Registry, canonical, require

DUAL = "package/omx-dual-17/1.1.0"
NOMINAL = Reset(0.02, 0.15, independent=True)
SPLIT = {
    "v1": range(1000, 1150),
    "pilot": range(7000, 7010),
    "general": range(7100, 7150),
    "patch": range(7200, 7250),
    "retention": range(7300, 7350),
    "extension": range(7400, 7450),
}


def visibility(views, tick, uid):
    from sdk.paired_camera import CAMERAS, GOAL

    require(set(views) == set(CAMERAS), "camera mismatch")
    rows = {}
    for cam, (a, m) in views.items():
        tag = m["tag"]
        require(
            tag["simulation_tick"] == str(tick)
            and tag["episode_id"] == uid
            and tag["camera_id"] == cam,
            "stale view",
        )
        for obj in ("block", GOAL):
            mask = a["instance_id"] == m["instances"][obj]
            rows[cam + "/" + obj] = [
                int(mask.sum()),
                bool(mask[[0, -1]].any() or mask[:, [0, -1]].any()),
            ]
    return rows


def rollout(profile, seed, policy=None, report=lambda *a, **kw: None):
    from robot_lab import placement, workspace
    from sdk.demonstrate import Expert
    from sdk.paired_camera import paired_camera
    from sdk.pick import PickEnv

    with PickEnv(profile=profile) as env:
        obs, _ = env.reset(seed=seed)
        env.task.keep_contacts = False
        if policy is None:
            placement(env.r, workspace(env.r))
            expert = Expert(env)
        else:
            policy.reset()
        pixels = []
        steps = 0
        with paired_camera(env, audit=policy is None) as read:
            while True:
                views = read()
                if policy is None:
                    pixels.append(visibility(views, env.r.tick, env.uid))
                if env.done:
                    break
                if steps % 40 == 0:
                    report(f"{seed} · {steps}")
                if policy is None:
                    action = expert()[1]
                else:
                    require("privileged" not in obs, "GT leak")
                    action = policy.predict(obs, views).clip(
                        env.action_space.low, env.action_space.high
                    )
                obs, reward, _, _, info = env.step(action)
                steps += 1
                if policy is not None and env.done:
                    break
        t = env.task
        return dict(
            seed=seed,
            steps=steps,
            grasp=bool(t.grasped),
            hold=bool(t.verified),
            arrive=bool(t.arrived),
            placed=bool(reward),
            max_hold_ms=t.max_held * env.r.dt_ns / 1e6,
            rest_ms=t.rest * env.r.dt_ns / 1e6,
            settled_400ms=bool(t.rest * env.r.dt_ns >= 400_000_000),
            reason=info["reason"],
            xy_mm=float(
                1000 * np.linalg.norm(env.r.data.body("block").xpos[:2] - t.goal[:2])
            ),
        ), pixels


def check(rows):
    from sdk.paired_camera import CAMERAS, GOAL

    require([r["seed"] for r in rows] == list(SPLIT["pilot"]), "incomplete pilot")
    require(
        all(len(r["pixels"]) == 140 and r["expert"]["steps"] == 139 for r in rows),
        "incomplete visibility",
    )
    frames = [frame for row in rows for frame in row["pixels"]]
    stats = {}
    for key in frames[0]:
        counts, edge = zip(*(f[key] for f in frames))
        stats[key] = dict(
            min=min(counts),
            p5=float(np.percentile(counts, 5)),
            median=float(np.median(counts)),
            zero=counts.count(0),
            edge=sum(edge),
        )
    lost = {
        obj: sum(
            not any(
                f[c + "/" + obj][0] > 0 and not f[c + "/" + obj][1] for c in CAMERAS
            )
            for f in frames
        )
        for obj in ("block", GOAL)
    }
    expert = sum(r["expert"]["placed"] and r["expert"]["steps"] == 139 for r in rows)
    placed = sum(r["baseline"]["placed"] for r in rows)
    return dict(
        expert=expert,
        baseline=placed,
        frames=len(frames),
        visible=stats,
        lost=lost,
        passed=expert == 10
        and placed <= 5
        and len(frames) == 1400
        and not any(lost.values()),
    )


def pilot(folder, patch, report=lambda *a, **kw: None, registry=None):
    folder.mkdir(parents=True, exist_ok=False)
    package = (registry or Registry()).scan()[DUAL]
    spec = dict(
        patch=asdict(patch),
        model=package.fingerprint,
        seeds={k: list(v) for k, v in SPLIT.items()},
        criteria=dict(max_baseline=5, min_expert=10, max_dual_loss=0),
    )
    (folder / "plan.json").write_bytes(canonical(spec))
    engine = package.load()
    rows = []
    try:
        for seed in SPLIT["pilot"]:
            expert, px = rollout(patch, seed, report=report)
            baseline, _ = rollout(patch, seed, engine, report)
            row = dict(seed=seed, expert=expert, baseline=baseline, pixels=px)
            (folder / f"{seed}.json").write_bytes(canonical(row))
            rows.append(row)
            print(seed, expert, baseline, flush=True)
    finally:
        engine.unload()
    result = check(rows)
    (folder / "result.json").write_bytes(canonical(result))
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    import sys

    from sdk.jobs import LEASE, GpuLease

    lease = GpuLease()
    lease.acquire()
    try:
        lease.set(LEASE)
        pilot(Path(sys.argv[1]), Patch(*map(float, sys.argv[2:])))
    finally:
        lease.release()
