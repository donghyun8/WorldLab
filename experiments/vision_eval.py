"""Frozen 150-demo Vision ACT versus its matched state baseline, with live Godot inputs."""

import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from lerobot.utils.constants import OBS_STATE
from PIL import Image

from experiments.act_eval import FINAL, save
from experiments.act_state import Control, load
from experiments.d2_eval import rollout
from experiments.d3 import VAL
from experiments.vision_act import INIT, KEYS, STEPS, Inputs, policy
from sdk.bc_features import vector
from sdk.episode_io import checksum
from sdk.paired_camera import CAMERAS, paired_camera
from sdk.pick import PickEnv, Reset


def load_vision(root, folder, smoke):
    record = json.loads((folder / "model.json").read_bytes())
    path = folder / "model.pt"
    if (
        record["sha256"] != checksum(path)
        or record["profile"] != checksum(root / "profile.json")
        or record["init"] != INIT
        or record["steps"] != (3 if smoke else STEPS)
        or record["seeds"] != list(range(1000, 1002 if smoke else 1150))
    ):
        raise ValueError("invalid vision checkpoint or split")
    archive = torch.load(path, map_location="cpu", weights_only=True)
    model = policy("cuda", False)
    model.load_state_dict(archive["model"])
    return model, Inputs(archive["stats"], "cuda"), record["sha256"]


@torch.inference_mode()
def control(net, proc, state, views):
    q = vector("vision", state)
    batch = {OBS_STATE: proc.state(q[None])}
    for name, key in zip(CAMERAS, KEYS, strict=True):
        rgb = views[name][0]["rgb"]
        batch[key] = proc.rgb(rgb[None].copy())
    return proc.decode(net.select_action(batch))[0].cpu().numpy().astype(float)


def run(env, seed, model, proc, dest):
    obs, _ = env.reset(seed=seed)
    if "privileged" in obs:
        raise ValueError("unexpected GT")
    model.reset()
    commands, q, xyz, timings = [], [], [], []
    frames = []
    with paired_camera(env) as read:
        while not env.done:
            before = perf_counter()
            pair = read()
            seen = perf_counter()
            cmd = control(model, proc, obs["state"], pair)
            predicted = perf_counter()
            action = cmd.clip(env.action_space.low, env.action_space.high)
            obs, reward, _, _, info = env.step(action)
            now = perf_counter()
            timings.append(
                [
                    1000 * (seen - before),
                    1000 * (predicted - seen),
                    1000 * (now - before),
                ]
            )
            if dest is not None:
                frames.append(
                    np.concatenate([pair[k][0]["rgb"] for k in CAMERAS], axis=1)
                )
            q.append(obs["state"][:7].copy())
            xyz.append(env.r.data.body("block").xpos.copy())
            commands.append(action)
    if frames:
        dest.mkdir(exist_ok=True)
        for i, frame in enumerate(frames):
            Image.fromarray(frame).save(dest / f"{i:04d}.png")
    task = env.task
    return (
        dict(
            seed=seed,
            placed=bool(reward),
            reason=info["reason"],
            grasp=task.grasped,
            hold=task.verified,
            arrive=task.arrived,
            steps=len(commands),
            xy_mm=1000 * np.linalg.norm(xyz[-1][:2] - task.goal[:2]),
        ),
        dict(commands=commands, q=q, xyz=xyz, timings=timings),
    )


def evaluate(root, smoke=False):
    folder = root / ("pilot" if smoke else "vision")
    model, proc, weights = load_vision(root, folder, smoke)
    path = root / "models" / f"hold150-{INIT}.pt"
    digest = checksum(path)
    if digest != json.loads(path.with_suffix(".json").read_bytes())["sha256"]:
        raise ValueError("state model mismatch")
    baseline = load(path, "cpu", "TE")
    profile = Reset(**json.loads((root / "profile.json").read_bytes()))
    for split, seeds in (
        [("pilot", [1000])] if smoke else [("val", VAL), ("new", FINAL)]
    ):
        rows = []
        timings = []
        for seed in seeds:
            file = folder / f"{seed}.json"
            trace = file.with_suffix(".npz")
            if not file.exists():
                with PickEnv(profile=profile, privileged=True) as env:
                    env.reset(seed=seed)
                    _, ref = rollout(env)
                    state, base = rollout(env, Control(*baseline), reference=ref)
                if seed in VAL:
                    old = json.loads(
                        (root / "val" / f"hold150_{INIT}-{seed}.json").read_bytes()
                    )
                    reference = next(r for r in old["rows"] if r["mode"] == "TE")
                    for key in ("placed", "grasp", "hold", "arrive", "xy_mm"):
                        if reference[key] != state[key]:
                            raise ValueError(("state baseline divergence", seed, key))
                with PickEnv(profile=profile, privileged=False) as env:
                    row, arrays = run(
                        env,
                        seed,
                        model,
                        proc,
                        folder / f"images-{seed}" if seed == seeds[0] else None,
                    )
                np.savez_compressed(
                    trace,
                    **arrays,
                    state_commands=base["commands"],
                    state_xyz=base["xyz"],
                )
                save(
                    file,
                    dict(
                        state=state,
                        vision=row,
                        models=[digest, weights],
                        trace=checksum(trace),
                    ),
                )
            r = json.loads(file.read_bytes())
            if (
                r["models"] != [digest, weights]
                or r["trace"] != checksum(trace)
                or r["vision"]["seed"] != seed
                or r["state"]["seed"] != seed
            ):
                raise ValueError("unverified trial")
            with np.load(trace) as data:
                if data["timings"].shape != (r["vision"]["steps"], 3) or not all(
                    np.isfinite(v).all() for v in data.values()
                ):
                    raise ValueError("invalid rollout")
                timings.append(data["timings"][1:])
            rows.append(
                {
                    f"{method}_{key}": v
                    for method in ["state", "vision"]
                    for key, v in r[method].items()
                    if key
                    in (
                        "placed",
                        "grasp",
                        "hold",
                        "arrive",
                        "steps",
                        "xy_mm",
                        "reason",
                        "seed",
                    )
                }
            )
            print(split, seed, r["vision"]["reason"], r["vision"]["steps"], flush=True)
        with (folder / f"{split}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        latency = np.concatenate(timings)
        metrics = {
            key: sum(int(r[key]) for r in rows)
            for key in rows[0]
            if key.endswith(("_placed", "_grasp", "_hold", "_arrive"))
        }
        metrics.update(
            n=len(rows),
            mean_ms=latency.mean(axis=0).tolist(),
            p95_ms=np.percentile(latency, 95, axis=0).tolist(),
            p99_ms=np.percentile(latency, 99, axis=0).tolist(),
            over50=int((latency[:, 2] > 50).sum()),
            samples=len(latency),
        )
        save(folder / f"{split}.json", metrics)
        print(split, metrics, flush=True)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), smoke="--smoke" in sys.argv[2:])
