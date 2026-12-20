"""Fixed, paired Godot closed-loop trials. Each trial has its own verified action trace."""

import gc
import json
import sys
from pathlib import Path
from time import perf_counter, sleep, thread_time

import numpy as np
from PIL import Image

from experiments.act_eval import save
from experiments.d2 import INIT
from experiments.d3 import VAL
from experiments.e2_control import MODES, VIEWS, Live
from experiments.e2_render import worker
from experiments.e2_state import FINAL
from sdk.episode_io import checksum
from sdk.pick import PickEnv, Reset
from sdk.rgb_pair_io import CAMERAS

PERIOD = 0.05
COLUMNS = (
    "ipc_ms",
    "inference_ms",
    "physics_ms",
    "work_ms",
    "late_start_ms",
    "deadline_ms",
    "thread_ms",
    "engine_ms",
    "exchange_ms",
    "decode_ms",
    "gc_count",
    "gc_ms",
    "replan",
)


def schedule(group):
    if group == "time":
        return range(5200, 5250), [("dual", 17, m) for m in MODES]
    if group in ("gray", "blue", "pace", "warm"):
        return (VAL[:10] if group in ("pace", "warm") else FINAL), [
            ("dual", 17, "te01")
        ]
    if group in ("val", "test"):
        return (VAL if group == "val" else FINAL), [
            (view, i, "te01") for view in VIEWS for i in INIT
        ]
    raise ValueError(group)


def observe_gc(phase, info):
    if phase == "start":
        observe_gc.start = perf_counter()
    elif phase == "stop":
        observe_gc.n += 1
        observe_gc.elapsed += perf_counter() - observe_gc.start


def key(view, init, mode, seed):
    return f"{view}-{init}-{mode}-{seed}"


def run(env, obs, read, link, ctrl, pace, save_frames=False):
    trace = []
    frames = []
    task = env.task
    task.keep_contacts = False
    milestones = {}
    trace_gc = observe_gc
    trace_gc.start = 0
    trace_gc.elapsed = 0
    trace_gc.n = 0
    gc.callbacks.append(trace_gc)
    try:
        origin = perf_counter()
        while not env.done:
            t = len(trace)
            release = origin + PERIOD * t
            if pace:
                remaining = release - perf_counter()
                if remaining > 0:
                    sleep(remaining)
            start = perf_counter()
            cpu = thread_time()
            before = trace_gc.n
            busy = trace_gc.elapsed
            pair = read()
            seen = perf_counter()
            calls = ctrl.calls
            cmd = ctrl(obs["state"], pair)
            inferred = perf_counter()
            applied = cmd.clip(env.action_space.low, env.action_space.high)
            obs, reward, _, _, info = env.step(applied)
            for event, hit in (
                ("grasp", task.grasped),
                ("lift50", task.held > 0),
                ("hold", task.verified),
                ("arrive", task.arrived),
                (
                    "open_after_arrival",
                    task.arrived and env.r.opening() > env.r.obj["size_m"][1],
                ),
                ("first_rest", task.rest > 0),
            ):
                if hit:
                    milestones.setdefault(event, t + 1)
            xyz = env.r.data.body("block").xpos.copy()
            engine = max(pair[k][1]["sensor"]["engine_us"] for k in CAMERAS)
            elapsed = thread_time() - cpu
            end = perf_counter()
            timing = [
                (seen - start) * 1000,
                (inferred - seen) * 1000,
                (end - inferred) * 1000,
                (end - start) * 1000,
                (start - release) * 1000 if pace else 0.0,
                (end - (release if pace else start)) * 1000,
                elapsed * 1000,
                engine / 1000.0,
                link.times["exchange_ms"],
                link.times["decode_ms"],
                trace_gc.n - before,
                (trace_gc.elapsed - busy) * 1000,
                int(ctrl.calls > calls),
            ]
            trace.append((applied, obs["state"][:7], xyz, timing, task.rest))
            if save_frames:
                frames.append(
                    np.concatenate([pair[k][0]["rgb"] for k in CAMERAS], axis=1)
                )
    finally:
        gc.callbacks.remove(trace_gc)
    arrays = dict(
        zip(("commands", "q", "xyz", "timings", "rest"), map(np.asarray, zip(*trace)))
    )
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("nonfinite trace")
    return (
        {
            "steps": len(trace),
            "calls": ctrl.calls,
            "reason": info["reason"],
            "grasp": task.grasped,
            "hold": task.verified,
            "arrive": task.arrived,
            "placed": bool(reward),
            "rest_ms": task.rest,
            "events": milestones,
            "xy_mm": float(np.linalg.norm(xyz[:2] - task.goal[:2]) * 1000),
        },
        arrays,
        frames,
    )


def check(root, group, spec, seed, sha):
    name = key(*spec, seed)
    p = root / group / f"{name}.json"
    r = json.loads(p.read_bytes())
    if (
        [r["view"], r["init"], r["mode"], r["seed"], r["group"], r["sha"]]
        != [*spec, seed, group, sha]
        or r["trace"] != checksum(p.with_suffix(".npz"))
        or r["columns"] != list(COLUMNS)
        or r["calls"] != ((r["steps"] + 3) // 4 if spec[2] == "k4" else r["steps"])
        or r["placed"] != (r["reason"] == "placed")
    ):
        raise ValueError(("invalid trial", name))
    return r


def evaluate(base, root, groups):
    cfg = Reset(**json.loads((base / "profile.json").read_bytes()))
    controllers = {}
    for group in groups:
        seeds, specs = schedule(group)
        folder = root / group
        folder.mkdir(exist_ok=True)
        color = group if group in ("blue", "gray") else "yellow"
        for view, init, _ in specs:
            if (view, init) not in controllers:
                controllers[view, init] = Live(base, root, view, init)
        for seed in seeds:
            todo = []
            for spec in specs:
                if (folder / (key(*spec, seed) + ".json")).exists():
                    check(root, group, spec, seed, controllers[spec[:2]].sha)
                else:
                    todo.append(spec)
            if not todo:
                continue
            with PickEnv(profile=cfg, privileged=False) as env:
                obs, _ = env.reset(seed=seed)
                with worker(env, color) as (begin, link):
                    for j, (view, init, mode) in enumerate(todo):
                        if group == "warm":
                            # Separate episode, same static layout. No policy history, ticks or
                            # predictions are carried into the first measured control interval.
                            prime = controllers[view, init]
                            prime.reset(mode)
                            prime(obs["state"], begin()())
                        if j or group == "warm":
                            obs, _ = env.reset(seed=seed)
                        ctrl = controllers[view, init]
                        ctrl.reset(mode)
                        read = begin()
                        record = (
                            seed == FINAL[0]
                            and group in ("blue", "gray", "test")
                            and view == "dual"
                            and init == 17
                        )
                        row, arrays, frames = run(
                            env,
                            obs,
                            read,
                            link,
                            ctrl,
                            group in ("pace", "warm"),
                            record,
                        )
                        name = key(view, init, mode, seed)
                        if record:
                            image_dir = folder / "frames"
                            image_dir.mkdir(exist_ok=True)
                            for idx, frame in enumerate(frames):
                                Image.fromarray(frame).save(
                                    image_dir / f"{idx:04d}.png"
                                )
                        path = folder / (name + ".npz")
                        np.savez_compressed(path, **arrays)
                        save(
                            path.with_suffix(".json"),
                            dict(
                                row,
                                seed=seed,
                                view=view,
                                init=init,
                                mode=mode,
                                group=group,
                                sha=ctrl.sha,
                                columns=COLUMNS,
                                trace=checksum(path),
                            ),
                        )
                        print(
                            group,
                            name,
                            row["reason"],
                            row["steps"],
                            round(row["xy_mm"], 2),
                            flush=True,
                        )


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
