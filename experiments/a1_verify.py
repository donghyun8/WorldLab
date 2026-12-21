"""Exact A1 comparison. Real Godot for each vision rollout, two independent environments."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file

from core.ipc import ROOT
from experiments.act_state import Control, load
from experiments.e2_control import Live
from sdk.bc_features import vector
from sdk.paired_camera import paired_camera
from sdk.pick import PickEnv, Reset
from sdk.policy_package import STATS, WEIGHTS, Registry, canonical, digest
from tools.migrate_act import IDS, SOURCES

SRC = ROOT / "outputs"
BASE = SRC / "P1E"
E2 = SRC / "P1E2"
SEEDS = (5300, 5302, 5309)


def exact(a, b, tag):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
        raise AssertionError((tag, a.shape, b.shape, a.dtype, b.dtype))
    if a.dtype.kind == "f" and not np.isfinite(a).all():
        raise ValueError("nonfinite " + tag)


def parameters(pkg):
    old = torch.load(SRC / SOURCES[pkg.view], map_location="cpu", weights_only=True)
    new = load_file(pkg.path / WEIGHTS)
    assert set(old["model"]) == set(new)
    for k, t in old["model"].items():
        exact(t.numpy(), new[k].numpy(), k)
    assert (
        canonical(old["normalization" if pkg.gt else "stats"])
        == (pkg.path / STATS).read_bytes()
    )
    return len(new)


def original(view):
    if view == "state":
        return Control(*load(SRC / SOURCES[view], "cpu", "TE"))
    return Live(BASE, E2, view, 17, graph=True)


@torch.inference_mode()
def rollout(pkg, seed, legacy):
    state = pkg.gt
    adapter = None if legacy else pkg.load()
    ctrl = original(pkg.view) if legacy else adapter.runtime
    if not state:
        assert isinstance(ctrl.graph, torch.cuda.CUDAGraph)
    te = ctrl.policy.temporal_ensembler if state else ctrl.te
    values = {}

    def add(name, t):
        if torch.is_tensor(t):
            t = t.detach().cpu().numpy()
        values.setdefault(name, []).append(np.array(t, copy=True))

    update = te.update

    def trace(raw):
        add("chunk", raw)
        out = update(raw)
        add("te", out)
        return out

    te.update = trace
    profile = Reset(**json.loads((BASE / "profile.json").read_bytes()))
    try:
        with PickEnv(profile=profile, privileged=state) as env:
            obs, _ = env.reset(seed=seed)
            env.task.keep_contacts = False
            with (
                nullcontext()
                if state
                else paired_camera(env, wrist_only=not legacy and pkg.view == "wrist")
            ) as read:
                while not env.done:
                    pair = None if state else read()
                    if state:
                        x = vector("privileged_state", obs["state"], obs["privileged"])
                        for key, value in ctrl.proc.encode(x[None]).items():
                            add(key, value)
                    else:
                        if not legacy:
                            assert tuple(pair) == ctrl.cameras
                        rgb = np.stack([pair[k][0]["rgb"] for k in ctrl.cameras])
                        add("pixels_sha", digest(rgb.tobytes()))
                        add(
                            "normalized_rgb_sha",
                            digest(ctrl.proc.rgb(rgb).cpu().numpy().tobytes()),
                        )
                        add(
                            "normalized_q",
                            ctrl.proc.state(vector("vision", obs["state"])[None]),
                        )
                    if legacy:
                        cmd = ctrl(obs) if state else ctrl(obs["state"], pair)
                    else:
                        cmd = adapter.predict(obs, pair)
                    add("decoded", cmd)
                    applied = cmd.clip(env.action_space.low, env.action_space.high)
                    obs, _, _, _, info = env.step(applied)
                    add("commands", applied)
                    add("q", obs["state"][:7])
                    add("xyz", env.r.data.body("block").xpos)
                    add("rest", env.task.rest)
                    # Evaluator updates its digest at every single MuJoCo tick.
                    add("physics_sha", env.task.trace.hexdigest())
            return {k: np.stack(v) for k, v in values.items()}, info["reason"]
    finally:
        del te.update
        update = None
        del te, ctrl
        if adapter:
            adapter.unload()


def compare(pkg, seed, save=None):
    count = parameters(pkg)
    old, result = rollout(pkg, seed, True)
    new, outcome = rollout(pkg, seed, False)
    assert result == outcome and old.keys() == new.keys()
    for key in old:
        exact(old[key], new[key], key)
    prior = E2 / (
        f"state/{seed}.npz" if pkg.gt else f"test/{pkg.view}-17-te01-{seed}.npz"
    )
    with np.load(prior, allow_pickle=False) as data:
        for key in ("commands", "q", "xyz"):
            exact(
                data[("world_17_" if pkg.gt else "") + key], new[key], "P1-E.2 " + key
            )
    if save:
        np.savez_compressed(save, **new)
    return {
        "view": pkg.view,
        "seed": seed,
        "tensors": count,
        "graph": not pkg.gt,
        "steps": len(new["q"]),
        "outcome": outcome,
        "exact": list(new),
        "historical": ["commands", "q", "xyz"],
        "sha256": digest(new["physics_sha"].tobytes()),
    }


def benchmark(pkg):
    """Repeat the original P1-E.2 input trace. Exclude only frames 0..23 for latency."""
    from PIL import Image

    from sdk.episode_io import checksum
    from sdk.rgb_pair_io import CAMERAS

    assert not pkg.gt
    profile = Reset(**json.loads((BASE / "profile.json").read_bytes()))
    report = {}
    for seed in (5000, 5200):
        src = BASE / "vision" / f"{seed}.npz"
        if checksum(src) != json.loads(src.with_suffix(".json").read_bytes())["trace"]:
            raise ValueError("source mismatch")
        with np.load(src) as trace:
            commands = trace["commands"]
        samples = []
        with PickEnv(profile=profile) as env:
            obs, _ = env.reset(seed=seed)
            env.task.keep_contacts = False
            for i, command in enumerate(commands):
                with Image.open(
                    src.parent / f"images-{seed}" / f"{i:04d}.png"
                ) as image:
                    views = np.split(np.asarray(image), 2, axis=1)
                pair = {
                    k: ({"rgb": pixels}, None)
                    for k, pixels in zip(CAMERAS, views, strict=True)
                }
                samples.append((obs, pair))
                obs, *_ = env.step(command)
        results = {}
        for legacy in (True, False):
            adapter = None if legacy else pkg.load()
            rt = original(pkg.view) if legacy else adapter.runtime
            assert isinstance(rt.graph, torch.cuda.CUDAGraph)
            times = []
            actions = []
            try:
                for obs, pair in samples:
                    start = perf_counter()
                    cmd = (
                        rt(obs["state"], pair) if legacy else adapter.predict(obs, pair)
                    )
                    times.append(1000 * (perf_counter() - start))
                    actions.append(cmd)
                if legacy:
                    reference = np.array(actions)
                else:
                    exact(reference, actions, "unclipped graph commands")
                if pkg.view == "dual":
                    exact(
                        commands,
                        np.clip(actions, env.action_space.low, env.action_space.high),
                        "archived clipped actions",
                    )
                ms = times[24:]
                results["legacy" if legacy else "package"] = {
                    "n": len(ms),
                    "mean_ms": float(np.mean(ms)),
                    "p95_ms": float(np.percentile(ms, 95)),
                    "p99_ms": float(np.percentile(ms, 99)),
                    "graph": True,
                }
            finally:
                del rt
                if adapter:
                    adapter.unload()
        report[str(seed)] = results
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    index = Registry(args.workspace).scan()
    for view, name in IDS.items():
        pkg = index["package/" + name + "/1.0.0"]
        if args.benchmark:
            if pkg.gt:
                continue
            result = benchmark(pkg)
            (args.out / (view + "-latency.json")).write_bytes(canonical(result))
            print(view, result, flush=True)
        else:
            for seed in args.seeds:
                dest = args.out / f"{view}-{seed}"
                result = compare(pkg, seed, dest.with_suffix(".npz"))
                dest.with_suffix(".json").write_bytes(canonical(result))
                print(result, flush=True)


if __name__ == "__main__":
    main()
