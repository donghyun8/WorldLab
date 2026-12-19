"""P1-D.3 matched augmentation, capacity and optimizer-budget diagnostics."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.bc_train import optimize
from experiments.d2 import windows
from experiments.d2_train import build
from experiments.d3 import INIT, LONG, NOISE, STEPS, VAL, get_model, sensitivity, sigma
from experiments.state_bc import Network
from sdk.episode_io import checksum


class Noise:
    def __init__(self, std, scale, device, seed):
        self.s = torch.as_tensor(std / scale, dtype=torch.float32, device=device)
        self.gen = torch.Generator(device=device).manual_seed(90000 + seed)

    def __call__(self, x):
        e = torch.randn(x.shape, device=x.device, generator=self.gen)
        e[:, 6] = -e[:, 5]
        e[:, 13] = -e[:, 12]
        return x + e * self.s


def score(net, v, y):
    h = net.h
    pred = net.predict(v.reshape(-1, v.shape[-1])).reshape(len(v), 139, h, 6)
    errors = (pred - y[:, :, :h]) ** 2
    return dict(
        six=float(errors[:, ::24].mean()),
        all_mse=float(errors.mean()),
        hold=float(errors[:, 60:80].mean()),
        outside=float(errors[:, np.r_[0:60, 80:139]].mean()),
        first=float(errors[:, :, 0].mean()),
        **sensitivity(net, v[:, :7].reshape(-1, v.shape[-1])),
    )


def train(src, root):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    print(torch.__version__, device, flush=True)
    with np.load(root / "validation.npz") as a:
        np.testing.assert_array_equal(a["seeds"], VAL)
        v = a["x"]
        vy = np.stack([windows(x, y, 24)[1] for x, y in zip(v, a["a"])])
    (root / "snapshots").mkdir(exist_ok=True)
    datasets = {key: build(src, key) for key in ["E1", "C"]}
    for name in ("N0", "C24", "F0", *NOISE, "F1", "F2", "F3", *LONG):
        fixed = name.startswith("F")
        base, x, y, stats, _ = datasets["E1" if fixed else "C"]
        vx, targets = (x[None], y[None]) if fixed else (v, vy)
        for seed in INIT:
            dest = root / "policies" / f"{name}-{seed}.npz"
            result = dest.with_suffix(".json")
            if result.exists():
                if checksum(dest) != json.loads(result.read_bytes())["sha256"]:
                    raise ValueError("invalid existing model")
                continue
            if name in ("N0", "C24", "F0"):
                net = get_model(root, name, seed)
                if net.spec["data_hash"] != base["data_hash"]:
                    raise ValueError("baseline data mismatch")
                row = dict(
                    name=name, seed=seed, sha256=checksum(dest), step=4000, **score(net, vx, targets)
                )
                result.write_text(json.dumps(row))
                print(json.dumps(row), flush=True)
                continue
            xm, xs, xd, ym, ys, yd, locked = stats
            kind = "N0" if name in LONG else "N" + name[-1]
            std = sigma(xd, locked, kind)
            spec = dict(
                base,
                seed=seed,
                experiment=name,
                updates=43438 if name in LONG else 4000,
                width=256 if name in ("Large", "SiLU") else 128,
                activation="silu" if name == "SiLU" else "tanh",
                noise_std=std.tolist(),
            )
            log = []

            def record(step, model, loss):
                p = dict(xmean=xm, xscale=xs, xstd=xd, ymean=ym, yscale=ys, ystd=yd, locked=locked)
                for i, l in enumerate(model[::2]):
                    p[f"w{i}"] = l.weight.detach().cpu().numpy()
                    p[f"b{i}"] = l.bias.detach().cpu().numpy()
                current = Network()
                current.spec = spec
                current.params = p
                current.h = spec["horizon"]
                row = dict(
                    name=name,
                    seed=seed,
                    step=step,
                    batch_loss=loss,
                    train_mse=float(np.mean((current.predict(x) - y) ** 2)),
                    **score(current, vx, targets),
                )
                if not np.isfinite(row["all_mse"]):
                    raise ValueError("nonfinite")
                if name in LONG:
                    if step in STEPS:
                        np.savez(
                            root / "snapshots" / f"{name}-{seed}-{step}.npz",
                            spec=json.dumps(dict(spec, step=step)),
                            **p,
                        )
                    if not log or row["six"] < min(r["six"] for r in log):
                        np.savez(
                            root / "snapshots" / f"{name}-{seed}-best.npz",
                            spec=json.dumps(dict(spec, step=step)),
                            **p,
                        )
                log.append(row)
                print(json.dumps(row), flush=True)

            aug = None if name in LONG else Noise(std, xs, device, seed)
            params, ref, losses = optimize(spec, x, y, device, *stats, augment=aug, record=record)
            np.savez(dest, spec=json.dumps(spec), **params)
            net = get_model(root, name, seed)
            pred = net.predict(x)
            np.testing.assert_allclose(pred, ref, rtol=0, atol=3e-6)
            row = dict(
                **log[-1],
                sha256=checksum(dest),
                parity=float(abs(pred - ref).max()),
                curve=log,
                best=min(log, key=lambda r: r["six"])["step"],
                loss=losses,
            )
            result.write_text(json.dumps(row))
    print("complete", flush=True)


if __name__ == "__main__":
    train(*map(Path, sys.argv[1:]))
