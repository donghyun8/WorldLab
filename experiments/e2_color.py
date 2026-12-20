"""Paired material intervention: exact ID and FP32 depth under replayed physical commands."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.e2_render import COLORS, worker
from sdk.demonstrate import Expert
from sdk.pick import PickEnv, Reset
from sdk.rgb_pair_io import CAMERAS

AUDIT_SEEDS = (5300, 5312, 5324, 5336, 5349)


def luminance(rgb):
    v = np.asarray(rgb, dtype=float) / 255
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4) @ np.array(
        [0.2126, 0.7152, 0.0722]
    )


def hex_y(code):
    return float(luminance(list(bytes.fromhex(code))))


def audit(base, root, seed):
    path = root / "colors"
    path.mkdir(exist_ok=True)
    reference = {}
    commands = []
    profile = Reset(**json.loads((base / "profile.json").read_bytes()))
    rows = []
    for color in COLORS:
        with PickEnv(profile=profile) as env:
            env.reset(seed=seed)
            scene = env.r.cfg
            expert = Expert(env)
            env.task.keep_contacts = False
            with worker(env, color, audit=True) as (begin, _link):
                read = begin()
                for i in range(expert.steps + 1):
                    if (
                        env.done
                        or i % 10 == 0
                        or i in (26, 55, 76, 94, 110, 119, expert.steps)
                    ):
                        views = read()
                        for name in CAMERAS:
                            arrays, m = views[name]
                            labels = arrays["instance_id"]
                            depth = arrays["depth"]
                            if depth.dtype != np.float32:
                                raise ValueError("unquantized depth required")
                            rgb = arrays["rgb"]
                            mask = labels == m["instances"]["block"]
                            if not mask.any():
                                raise ValueError("no block pixels")
                            key = i, name
                            state = [
                                labels,
                                depth,
                                env.r.data.qpos.copy(),
                                m["T_optical_from_world"],
                                m["K"],
                            ]
                            if color == "yellow":
                                reference[key] = state + [rgb]
                            for actual, expected in zip(
                                state, reference[key][:-1], strict=True
                            ):
                                np.testing.assert_array_equal(actual, expected)
                            diff = np.any(rgb != reference[key][-1], axis=-1)
                            if color != "yellow" and not np.any(diff & mask):
                                raise ValueError("material did not reach visible block")
                            if np.any(diff & ~mask):
                                raise ValueError(
                                    (
                                        "uncontrolled pixels",
                                        seed,
                                        color,
                                        i,
                                        name,
                                        int((diff & ~mask).sum()),
                                    )
                                )
                            if seed == 5300 and i in (0, 55, 94):
                                Image.fromarray(rgb).save(
                                    path / f"{color}-{i}-{name}.png"
                                )
                            rows.append(
                                {
                                    "seed": seed,
                                    "color": color,
                                    "step": i,
                                    "camera": name,
                                    "pixels": int(mask.sum()),
                                    "mean_y": float(luminance(rgb[mask]).mean()),
                                    "mean_rgb": rgb[mask].mean(axis=0).tolist(),
                                }
                            )
                    if env.done or i == expert.steps:
                        break
                    if color == "yellow":
                        commands.append(expert()[1])
                    env.step(commands[i])
                if env.task.reason != "placed" or env.r.cfg is not scene:
                    raise ValueError("invalid intervention")
    (path / f"{seed}.json").write_text(json.dumps(rows, allow_nan=False))
    print("color", seed, len(rows), flush=True)


if __name__ == "__main__":
    base, root = map(Path, sys.argv[1:])
    print({k: hex_y(v) for k, v in COLORS.items()}, flush=True)
    for seed in AUDIT_SEEDS:
        audit(base, root, seed)
