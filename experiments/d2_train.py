"""P1-D.2 fit one checkpoint per data condition and initialization."""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from experiments.bc_collect import DISTURB_M, TRAIN, VALID
from experiments.bc_train import dataset, optimize
from experiments.d2 import INIT, MODES, RECOVER, Model, design, features, windows
from experiments.state_bc import fit, thresholds
from sdk.bc_features import vector
from sdk.demonstrate import Expert
from sdk.episode_io import checksum
from sdk.pick import PickEnv, Reset


@lru_cache(None)
def tables(source, group, profile):
    return dataset(source, group, profile)


def recovery_validation(source, root):
    profile = Reset(**json.loads((source / "screen/selected.json").read_bytes()))
    states = []
    commands = []
    for seed in VALID:
        with PickEnv(profile=profile, privileged=True) as env:
            obs, _ = env.reset(seed=seed)
            policy = Expert(env, DISTURB_M)
            x = []
            y = []
            while not env.done:
                target, sent, phase = policy()
                # The final align tick (25) is named recovery too, but its label is clean.
                if env.r.tick // 50 in RECOVER:
                    if phase != "recovery" or env.r.tick != RECOVER[len(x)] * 50:
                        raise ValueError("recovery phase changed")
                    x.append(vector("privileged_state", obs["state"], obs["privileged"]))
                    y.append(target)
                obs, reward, *_ = env.step(sent)
            if not reward or len(x) != len(RECOVER):
                raise ValueError("expert validation")
            states.append(x)
            commands.append(y)
    np.savez(root / "recovery-val.npz", states=states, commands=commands, seeds=VALID)
    return np.asarray(states), np.asarray(commands)


def build(source, run):
    cfg = design(run)
    group, profile = cfg["group"], cfg["profile"]
    data, seeds = tables(source, group, profile)
    paired = None
    if group == "mixed":
        paired, other = tables(source, "clean", profile)
        if seeds != other or tuple(seeds) != TRAIN:
            raise ValueError("unpaired source")
    xs = []
    ys = []
    pool = []
    raw = []
    extra = 0
    masked = 0
    count = 0
    for i, (obs, commands) in enumerate(data):
        recover = paired is not None and seeds[i] % 2
        normal = paired[i][1] if recover else None
        if len(obs) != 139 or (recover and not np.array_equal(obs[:21], paired[i][0][:21])):
            raise ValueError("bad episode match")
        xx = features(obs, np.arange(len(obs)), run)
        raw.append(xx)
        starts, labels, pad, replace = windows(xx, commands, cfg["horizon"], cfg["stride"], normal)
        xs.append(xx[starts])
        ys.append(labels)
        extra += int(pad.sum())
        masked += int(replace.sum())
        reps = np.where((seeds[i] % 2 == 1) & np.isin(starts, list(RECOVER)), cfg["repeat"], 1)
        pool.extend(np.repeat(count + np.arange(len(starts)), reps))
        count += len(starts)
    x, y = np.concatenate(xs), np.concatenate(ys)
    xx, yy = np.concatenate(raw), np.concatenate([a for _, a in data])
    eps = thresholds(cfg["features"])
    spec = dict(
        **cfg,
        training_seeds=seeds,
        updates=4000,
        samples=len(xx),
        windows=len(x),
        tail_labels=extra,
        replaced=masked,
        draw_pool=len(pool),
        thresholds=eps.tolist(),
        data_hash=checksum(source / "v3" / group / profile / "worldlab.json"),
        activation="tanh",
    )
    stats = (*fit(xx, eps), *fit(yy, np.full(6, 1e-3)), np.ptp(yy, axis=0) == 0)
    return spec, x, y, stats, np.array(pool) if cfg["repeat"] > 1 else None


def losses(policy, source, recovery):
    run = policy.spec["run"]
    if policy.spec["group"] == "fixed":
        return {}
    val, _ = tables(source, "val", "privileged_state")
    a, b = [np.concatenate(v) for v in zip(*val)]
    general = policy.predict(features(a, None, run))[:, 0] - b
    states, actions = recovery
    pred = policy.predict(features(states.reshape(-1, 24), None, run)).reshape(len(VALID), 4, -1, 6)
    # No predictions from before the disturbance participate in this metric.
    errors = np.concatenate(
        [pred[:, i, : min(policy.h, 4 - i)] - actions[:, i : i + policy.h] for i in range(4)], axis=1
    )
    return {
        "val_mse": float(np.mean(general**2)),
        "recovery_first_mse": float(np.mean((pred[:, :, 0] - actions) ** 2)),
        "recovery_observable_mse": float(np.mean(errors**2)),
    }


def train(source, root):
    root.mkdir(parents=True, exist_ok=True)
    if (root / "policies").exists():
        raise FileExistsError("use a fresh training directory")
    (root / "profile.json").write_bytes((source / "screen/selected.json").read_bytes())
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(torch.__version__, device, flush=True)
    recovery = recovery_validation(source, root)
    (root / "policies").mkdir(exist_ok=False)
    for run in MODES:
        config, x, y, stats, pool = build(source, run)
        for seed in INIT:
            spec = dict(config, seed=seed)
            params, ref, log = optimize(spec, x, y, device, *stats, pool=pool)
            path = root / "policies" / f"{run}-{seed}.npz"
            np.savez(path, spec=json.dumps(spec), **params)
            model = Model(path, run, seed)
            pred = model.predict(x)
            np.testing.assert_allclose(pred, ref, atol=3e-6, rtol=0)
            row = dict(
                run=run,
                seed=seed,
                windows=len(x),
                tail=spec["tail_labels"],
                replace=spec["replaced"],
                train_mse=float(np.mean((pred - y) ** 2)),
                parity=float(abs(pred - ref).max()),
                **losses(model, source, recovery),
            )
            path.with_suffix(".json").write_text(json.dumps(dict(**row, normalized_loss=log), indent=2))
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]))
