"""Compare held-out target errors at identical start ticks, independent of rollout success."""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from experiments.bc_collect import VALID
from experiments.d2 import INIT, Model, windows
from sdk.episode_io import checksum


def report(source, root):
    val = source / "v3/val/privileged_state"
    train = source / "v3/clean/privileged_state"
    table = pq.read_table(val / "data")
    states = []
    labels = []
    for i in range(len(VALID)):
        data = table.filter(table["episode_index"].to_numpy() == i)
        if data["frame_index"].to_pylist() != list(range(139)):
            raise ValueError("validation index")
        x, y = [np.array(data[k].to_pylist(), dtype=np.float32) for k in ("observation.state", "action")]
        states.append(x)
        labels.append(windows(x, y, 24)[1])
    X, Y = np.stack(states), np.stack(labels)
    for seed in INIT:
        for run in ("C24", "C", "M", "C8", "M8"):
            p = Model(root / "policies" / f"{run}-{seed}.npz", run, seed)
            if run in ("C24", "C", "C8") and p.spec["data_hash"] != checksum(train / "worldlab.json"):
                raise ValueError("wrong training set")
            pred = p.predict(X.reshape(-1, 24)).reshape(Y.shape)
            err = (pred - Y) ** 2
            print(
                json.dumps(
                    {
                        "run": run,
                        "seed": seed,
                        "first_at_24": float(err[:, ::24, 0].mean()),
                        "all_at_24": float(err[:, ::24].mean()),
                        "first_all": float(err[:, :, 0].mean()),
                        "all_all": float(err.mean()),
                        "hold_starts": float(err[:, 60:80].mean()),
                        "release_starts": float(err[:, 126:136].mean()),
                        "first_at_21_24": float(err[:, 21:25, 0].mean()),
                    }
                )
            )
    # Near-stationary hold: compare two actual observations 0.6 s apart.
    a, b = 66, 78
    print(
        json.dumps(
            {
                "hold_pair": [a, b],
                "q_max_rad": float(abs(X[:, a, :7] - X[:, b, :7]).max()),
                "dq_max_rad_s": float(abs(X[:, a, 7:14] - X[:, b, 7:14]).max()),
                "xyz_max_m": float(abs(X[:, a, 14:17] - X[:, b, 14:17]).max()),
                "rotation_max": float(abs(X[:, a, 17:21] - X[:, b, 17:21]).max()),
                "now_max_rad": float(abs(Y[:, a, 0] - Y[:, b, 0]).max()),
                "future_max_rad": float(abs(Y[:, a] - Y[:, b]).max()),
            }
        )
    )


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
