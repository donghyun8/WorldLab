"""Record one bounded 20 Hz RGB demonstration using both synchronized views."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from sdk.episodes import record
from sdk.pick import Reset
from sdk.rgb_pair_io import PAIR

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--profile", type=Path, required=True)
    args = p.parse_args()
    profile = Reset(**json.loads(args.profile.read_bytes()))
    start = perf_counter()
    result = record(
        args.dest,
        seed=args.seed,
        profile=profile,
        camera=PAIR,
        instruction="Place the yellow block inside the green ring.",
    )
    meta = json.loads((result / "episode.json").read_bytes())
    print(
        json.dumps(
            dict(
                seed=args.seed,
                path=str(result),
                seconds=perf_counter() - start,
                flush_ms=meta["rgb_flush_ms"],
                steps=meta["steps"],
                reason=meta["reason"],
            )
        )
    )
