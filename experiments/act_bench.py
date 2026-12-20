"""Measure batch-one 20 Hz state inference, including processor and synchronized CPU action transfer."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.act_state import Control, load
from experiments.d3 import VAL
from sdk.episode_io import checksum


def run(root):
    torch.set_num_threads(1)
    choice = json.loads((root / "selection.json").read_bytes())
    row = choice["choice"]
    samples = np.load(root / "validation.npz")
    np.testing.assert_array_equal(samples["seeds"], VAL)
    metrics = []
    for mode in ("K24", "TE"):
        for name, file, _, init, digest in choice["weights"]:
            if name != row["name"]:
                continue
            path = root / "models" / file
            if checksum(path) != digest:
                raise ValueError("checkpoint changed")
            torch.cuda.reset_peak_memory_stats()
            ctrl = Control(*load(path, "cuda", mode))
            latency = []
            forward = []
            for j, episode in enumerate(samples["x"][:6]):
                ctrl.reset()
                for i, state in enumerate(episode):
                    obs = {
                        "state": np.r_[state[:14], np.zeros(6)],
                        "privileged": state[14:],
                    }
                    start = perf_counter()
                    action = ctrl(obs)
                    dt = (perf_counter() - start) * 1000
                    if not np.isfinite(action).all():
                        raise ValueError("nonfinite action")
                    if j:
                        latency.append(dt)
                        if mode == "TE" or i % 24 == 0:
                            forward.append(dt)

            def summary(x):
                return dict(
                    n=len(x),
                    mean_ms=float(np.mean(x)),
                    p95_ms=float(np.percentile(x, 95)),
                    p99_ms=float(np.percentile(x, 99)),
                    over50=sum(v > 50 for v in x),
                )

            item = dict(
                name=name,
                init=init,
                mode=mode,
                all=summary(latency),
                replan=summary(forward),
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
            print(item, flush=True)
            metrics.append(item)
            del ctrl
    (root / "latency.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
