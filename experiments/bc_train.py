"""Train P1-D policies on verified local LeRobot v3 state tables."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

from experiments.bc_collect import split
from experiments.state_bc import RUNS, Policy, fit, normalize, thresholds
from sdk.bc_features import NAMES, contract
from sdk.episode_io import checksum


def dataset(root, group, profile):
    rows = split(json.loads((root / "index.json").read_bytes()))[group]
    path = root / "v3" / group / profile
    spec = json.loads((path / "worldlab.json").read_bytes())
    if any(spec.get(k) != v for k, v in contract(profile).items()) or spec["split"] != (
        "validation" if group == "val" else "train"
    ):
        raise ValueError("profile or split")
    table = pq.read_table(
        path / "data", columns=["episode_index", "frame_index", "observation.state", "action"]
    )
    out = []
    for i, (source, row) in enumerate(zip(spec["sources"], rows, strict=True)):
        native = root / row["path"]
        meta = json.loads((native / "episode.json").read_bytes())
        if (
            meta["seed"] != row["seed"]
            or source["sha256"] != checksum(native / "manifest.json")
            or source["episode_id"] != meta["episode_id"]
            or source["steps"] != row["steps"]
        ):
            raise ValueError("source mismatch")
        episode = table.filter(table["episode_index"].to_numpy() == i)
        if episode["frame_index"].to_pylist() != list(range(row["steps"])):
            raise ValueError("bad time axis")
        n = row.get("train_steps", row["steps"])
        out.append(
            tuple(
                np.array(episode[k].to_pylist(), np.float32)[:n] for k in ["observation.state", "action"]
            )
        )
    return out, [r["seed"] for r in rows]


def windows(data, h):
    # Same boundaries as deployment, never sample the next episode as a suffix.
    x = []
    y = []
    for state, action in data:
        for i in range(0, len(state), h):
            x.append(state[i])
            y.append(action[np.minimum(np.arange(i, i + h), len(action) - 1)])
    return np.asarray(x), np.asarray(y)


def optimize(spec, x, y, device, xm, xs, xd, ym, ys, yd, locked, pool=None, *, augment=None, record=None):
    updates, h = spec["updates"], spec["horizon"]
    pool = None if pool is None else torch.as_tensor(pool, device=device)
    torch.manual_seed(spec["seed"])
    width = spec.get("width", 128)
    activation = nn.SiLU if spec["activation"] == "silu" else nn.Tanh
    model = nn.Sequential(
        nn.Linear(x.shape[1], width),
        activation(),
        nn.Linear(width, width),
        activation(),
        nn.Linear(width, 6 * h),
    ).to(device)
    tx = torch.from_numpy(normalize(x, xm, xs)).to(device)
    ty = torch.from_numpy(normalize(y, ym, ys).reshape(len(y), -1)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates, eta_min=2e-5)
    loss_log = []
    for i in range(updates):
        ix = torch.randint(len(x) if pool is None else len(pool), (min(len(x), 512),), device=device)
        if pool is not None:
            ix = pool[ix]
        batch = tx[ix]
        loss = (model(batch if augment is None else augment(batch)) - ty[ix]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
        if record is not None and ((i + 1) % 2000 == 0 or i + 1 == updates):
            record(i + 1, model, float(loss.item()))
        if i % 250 == 0 or i == updates - 1:
            loss_log.append([i + 1, loss.item()])
    model = model.cpu().eval()
    params = {
        "xmean": xm,
        "xscale": xs,
        "xstd": xd,
        "ymean": ym,
        "yscale": ys,
        "ystd": yd,
        "locked": locked,
    }
    for i, l in enumerate(model[::2]):
        params[f"w{i}"] = l.weight.detach().numpy()
        params[f"b{i}"] = l.bias.detach().numpy()
    with torch.no_grad():
        ref = model(tx.cpu()).numpy().reshape(len(tx), h, 6) * ys + ym
        ref[..., locked] = ym[locked]
    return params, ref, loss_log


def train(root, run, device, updates):
    group, profile, h = RUNS[run]
    data, seeds = dataset(root, group, profile)
    val = [] if group == "fixed" else dataset(root, "val", profile)[0]
    x, y = windows(data, h)
    # Fit on actual training frames, not padded tails or validation trajectories.
    xx, yy = [np.concatenate(v) for v in zip(*data)]
    xm, xs, xd = fit(xx, thresholds(NAMES[profile]))
    ym, ys, yd = fit(yy, np.full(6, 1e-3))
    locked = np.ptp(yy, axis=0) == 0
    spec = {
        "run": run,
        "group": group,
        "profile": contract(profile),
        "horizon": h,
        "control": "absolute_rad_linear5_20hz",
        "lock_constant_axes": True,
        "training_seeds": seeds,
        "seed": 17,
        "updates": updates,
        "samples": len(xx),
        "thresholds": thresholds(NAMES[profile]).tolist(),
        "action_threshold_rad": 1e-3,
        "data_hash": checksum(root / "v3" / group / profile / "worldlab.json"),
        "activation": "tanh",
    }
    params, ref, loss_log = optimize(spec, x, y, device, xm, xs, xd, ym, ys, yd, locked)
    ckpt = root / "policies" / (run + ".npz")
    ckpt.parent.mkdir(exist_ok=True)
    np.savez(ckpt, spec=json.dumps(spec), **params)
    policy = Policy(ckpt, run)
    pred = policy.predict(x)
    np.testing.assert_allclose(pred, ref, rtol=0, atol=3e-6)
    result = {
        "run": run,
        "samples": len(xx),
        "windows": len(x),
        "updates": updates,
        "locked": np.where(locked)[0].tolist(),
        "parity_rad": float(abs(pred - ref).max()),
        "train_mse": float(np.mean((pred - y) ** 2)),
        "normalized_loss": loss_log,
    }
    if val:
        vx, vy = windows(val, h)
        err = policy.predict(vx) - vy
        result["val_mse"] = float(np.mean(err**2))
        result["val_first_mse"] = float(np.mean(err[:, 0] ** 2))
        if run == "E4":
            result["copy_val_mse"] = float(np.mean((vx[:, -6:] - vy[:, 0]) ** 2))
    ckpt.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--runs", nargs="+", choices=list(RUNS), default=list(RUNS))
    p.add_argument("--updates", type=int, default=4000)
    args = p.parse_args()
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(torch.__version__, device, flush=True)
    for run in args.runs:
        train(args.root, run, device, args.updates)
