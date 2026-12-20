"""Hold layout and 20 Hz trajectories fixed when extending the state baseline."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.d3_data import collect
from sdk.pick import Reset


def one(args):
    cfg, seed = args
    try:
        return collect((cfg, seed))
    except ValueError as err:
        if not err.args or not isinstance(err.args[0], tuple) or err.args[0][0] != seed:
            raise
        return str(err)


def extend(prev, root, workers):
    profile = (prev / "profile.json").read_bytes()
    cfg = Reset(**json.loads(profile))
    root.mkdir(exist_ok=True, parents=True)
    if (root / "profile.json").exists() and (
        root / "profile.json"
    ).read_bytes() != profile:
        raise ValueError("profile changed")
    (root / "profile.json").write_bytes(profile)
    with np.load(prev / "validation.npz") as val:
        np.testing.assert_array_equal(val["seeds"], np.arange(5000, 5030))
    (root / "validation.npz").write_bytes((prev / "validation.npz").read_bytes())
    data = []
    with ProcessPoolExecutor(workers) as pool:
        for i in range(1040, 1400, 10):
            for s, result in enumerate(
                pool.map(one, [(cfg, j) for j in range(i, i + 10)]), i
            ):
                if isinstance(result, str):
                    print("expert failure", result, flush=True)
                    continue
                x, a, tcp, n = result
                data.append((s, x, a, tcp, n))
                if len(data) in (110, 260):
                    seeds, x, a, tcp, n = map(np.array, zip(*data))
                    path = root / f"extra-{len(data) + 40}.npz"
                    with path.with_suffix(".tmp").open("wb") as f:
                        np.savez_compressed(
                            f, seeds=seeds, x=x, a=a, tcp=tcp, lengths=n
                        )
                    path.with_suffix(".tmp").replace(path)
                    if len(data) == 260:
                        print("complete", s, flush=True)
                        return
            print(s, len(data), flush=True)
    raise ValueError("Insufficient expert trajectories")


if __name__ == "__main__":
    extend(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
