"""Replay the LeRobot target columns in MuJoCo without loading a model or training."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from sdk.episode_io import checksum, read_episode
from sdk.episodes import layout
from sdk.pick import PickEnv


def replay(export, paths):
    manifest = json.loads((export / "worldlab.json").read_bytes())
    actions = pq.read_table(export / "data", columns=["episode_index", "frame_index", "action"])
    episodes = actions["episode_index"].to_numpy()
    for index, (source, path) in enumerate(zip(manifest["sources"], paths, strict=True)):
        meta, _, steps = read_episode(path)
        if source["sha256"] != checksum(path / "manifest.json"):
            raise ValueError("wrong source")
        subset = actions.filter(episodes == index)
        if subset["frame_index"].to_pylist() != list(range(len(steps))):
            raise ValueError("frame order")
        # Label playback intentionally omits injected disturbances. Use sdk.episodes.audit
        # with the original sent commands for exact reproduction.
        with PickEnv(
            **layout(meta), partial=meta["partial"], horizon=meta["horizon"]
        ) as env:
            env.reset(seed=meta["seed"])
            changed = 0
            worst = 0.0
            for action, s in zip(subset["action"].to_pylist(), steps, strict=True):
                changed += int(s["sent"] != s["action"])
                worst = max(worst, float(np.max(np.abs(np.subtract(action, s["action"])))))
                _, _, terminated, truncated, _ = env.step(np.asarray(action))
                if terminated or truncated:
                    break
            err = np.linalg.norm(env.r.data.body(env.r.payload).xpos[:2] - env.task.goal[:2])
            print(
                json.dumps(
                    dict(
                        episode=index,
                        label_only_changes=changed,
                        max_float32_rad=worst,
                        last_tick=env.r.tick,
                        reason=env.task.reason,
                        error_mm=float(err * 1000),
                    )
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("episodes", nargs="+", type=Path)
    args = parser.parse_args()
    replay(args.export, args.episodes)
