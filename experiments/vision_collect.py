"""P1-E nominal RGB demonstrations. One Godot worker per episode, both cameras."""

import json
import sys
from pathlib import Path
from time import perf_counter

from sdk.episode_io import read_episode
from sdk.episodes import record
from sdk.pick import Reset
from sdk.rgb_pair_io import PAIR


def episodes(root):
    for path in sorted((root / "rgb").glob("*/episode")):
        yield path, read_episode(path, contacts=False)


def verify(profile, data):
    m, obs, actions = data
    if (
        m["profile"] != profile
        or m["camera"] != PAIR
        or m["source"] != "expert"
        or m["perturb_m"]
        or len(actions) != 139
        or len(obs) != 140
        or actions[-1]["reason"] != "placed"
        or m["partial"]
    ):
        raise ValueError("incompatible demonstration")
    return m["seed"]


def collect(root):
    profile = json.loads((root / "profile.json").read_bytes())
    seen = set()
    for _, data in episodes(root):
        seed = verify(profile, data)
        if seed in seen or seed not in range(1000, 1150):
            raise ValueError("unexpected seed")
        seen.add(seed)
    for seed in range(1000, 1150):
        if seed in seen:
            continue
        start = perf_counter()
        path = record(root / "rgb", profile=Reset(**profile), seed=seed, camera=PAIR)
        data = read_episode(path)
        if verify(profile, data) != seed:
            raise ValueError("seed mismatch")
        print(
            seed,
            path.parent.name,
            perf_counter() - start,
            data[0]["rgb_flush_ms"],
            flush=True,
        )


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
