"""Run the trained policy in MuJoCo and show the same snapshots in Godot."""

import argparse
import json
from pathlib import Path

import numpy as np

from core.ipc import connect
from experiments.state_bc import Policy
from robot_mode import Panel
from sdk.episode_io import checksum
from sdk.pick import PickEnv, Reset


def replay(root, seed, dump):
    checkpoint = root / "policies/E3C.npz"
    frozen = json.loads((root / "test/freeze.json").read_bytes())
    if checksum(checkpoint) != frozen["policies"]["E3C"] or seed not in frozen["seeds"]:
        raise ValueError("Missing test seed or frozen checkpoint mismatch")
    policy = Policy(checkpoint, "E3C")
    profile = Reset(**json.loads((root / "screen/selected.json").read_bytes()))
    show(root, seed, dump, policy, profile, "E3C", "24 targets per decision")


def show(
    root,
    seed,
    dump,
    policy,
    profile,
    name,
    description,
    trace_path=None,
    scene_for_render=None,
):
    if dump:
        dump.mkdir(parents=True, exist_ok=False)
    with (
        PickEnv(profile=profile, privileged=True) as env,
        np.load(trace_path or root / f"test/{seed}-0.npz") as trace,
    ):
        q, xyz, actions = [trace[f"{name}_{k}"] for k in ("q", "xyz", "commands")]
        obs, _ = env.reset(seed=seed)
        ui = Panel()
        ui.r, ui.uid, ui.paused = env.r, env.uid, False
        ui.phase = f"State BC / {name}"
        ui.notice = f"Seed {seed}   /   Simulator GT   /   {description}"
        with connect(
            scene_for_render(env) if scene_for_render else env.r.cfg,
            renderer="forward_plus",
            gameplay=True,
            timeout=30,
        ) as link:
            for step in range(len(actions) + 1):
                if step:
                    action = np.clip(
                        policy(obs), env.action_space.low, env.action_space.high
                    )
                    obs, reward, _, _, info = env.step(action)
                    np.testing.assert_array_equal(action, actions[step - 1])
                    np.testing.assert_array_equal(obs["state"][:7], q[step - 1])
                    np.testing.assert_array_equal(
                        env.r.data.body("block").xpos, xyz[step - 1]
                    )
                    if env.done:
                        ui.notice = f"{name}   /   {info['reason']}   /   {step} actions verified"
                play, _, _ = ui.present(
                    link, auto=True, dump=dump / f"{step:04d}.jpg" if dump else ""
                )
                if play["quit"]:
                    raise InterruptedError("replay interrupted")
        if not env.done:
            raise ValueError("truncated reference trace")
        print(
            json.dumps(
                {
                    "seed": seed,
                    "verified": step,
                    "placed": bool(reward),
                    "reason": info["reason"],
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--dump", type=Path)
    args = parser.parse_args()
    replay(args.root, args.seed, args.dump)
