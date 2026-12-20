"""Fixed-budget ACT ablations using verified P1-D state data and disjoint additional experts."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy

from experiments.act_state import (
    PROFILE,
    VARIANTS,
    Processor,
    configuration,
    samples,
    statistics,
    tcp_contract,
)
from experiments.bc_train import dataset
from experiments.d2 import INIT
from experiments.d3 import VAL
from sdk.episode_io import checksum


def train(src, root, names):
    torch.set_num_threads(2)
    device = "cuda"
    data, seeds = dataset(src, "clean", PROFILE)
    if seeds != list(range(1000, 1040)):
        raise ValueError("unverified demonstration seeds")
    x0, a0 = map(np.stack, zip(*data))
    with np.load(root / "validation.npz") as v:
        np.testing.assert_array_equal(v["seeds"], VAL)
        vx, va = v["x"], v["a"]
    folder = root / "models"
    folder.mkdir(exist_ok=True)
    for name in names:
        n, hold = VARIANTS[name]
        x, a, ids = x0, a0, seeds
        if n > 40:
            with np.load(root / f"extra-{n}.npz") as extra:
                x = np.concatenate([x0, extra["x"]])
                a = np.concatenate([a0, extra["a"]])
                ids = seeds + extra["seeds"].tolist()
        if len(set(ids)) != n or not set(ids) <= set(range(1000, 1400)) or len(x) != n:
            raise ValueError("split")
        train_group(folder, name, ids, hold, x, a, vx, va, device)
    print("complete", flush=True)


def train_group(folder, name, ids, hold, x, a, vx, va, device, *, tcp=False):
    n = len(ids)
    stats = statistics(x, a)
    cfg = configuration(device)
    if tcp:
        stats["features"] = tcp_contract()
    proc = Processor(cfg, stats, tcp=tcp)
    batch, pad = samples(x, a, proc, hold)
    val, _ = samples(vx, va, proc, True)
    for seed in INIT:
        path = folder / f"{name}-{seed}.pt"
        record = path.with_suffix(".json")
        if record.exists():
            if json.loads(record.read_bytes())["sha256"] != checksum(path):
                raise ValueError("weight mismatch")
            continue
        torch.manual_seed(seed)
        model = ACTPolicy(cfg).to(device)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.optimizer_lr,
            weight_decay=cfg.optimizer_weight_decay,
        )
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000, eta_min=3e-6)
        gen = torch.Generator(device=device).manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        curve = []
        for step in range(1, 4001):
            model.train()
            ix = torch.randint(n * 139, (128,), device=device, generator=gen)
            opt.zero_grad(set_to_none=True)
            loss, detail = model({k: v[ix] for k, v in batch.items()})
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            schedule.step()
            if step == 1 or step % 500 == 0:
                with torch.inference_mode():
                    model.eval()
                    pred = torch.cat(
                        [
                            model.predict_action_chunk(
                                {
                                    k: v[i : i + 256]
                                    for k, v in val.items()
                                    if k.startswith("observation.")
                                }
                            )
                            for i in range(0, len(vx) * 139, 256)
                        ]
                    )
                    err = (
                        (proc.decode(pred) - proc.decode(val["action"]))
                        .square()
                        .view(len(vx), 139, 24, 6)
                    )
                    if not torch.isfinite(err).all():
                        raise ValueError("nonfinite prediction")
                    r = dict(
                        name=name,
                        init=seed,
                        step=step,
                        loss=loss.item(),
                        **detail,
                        val_mse=err.mean().item(),
                        six=err[:, ::24].mean().item(),
                        seconds=perf_counter() - start,
                    )
                    print(json.dumps(r), flush=True)
                    curve.append(r)
        meta = dict(
            name=name,
            init=seed,
            seeds=ids,
            hold=hold,
            normalization=stats,
            tail_positions=int(pad.sum()),
            cuda_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            model_params=sum(p.numel() for p in model.parameters()),
            torch=str(torch.__version__),
            curve=curve,
        )
        torch.save(dict(model=model.state_dict(), **meta), path)
        record.write_text(json.dumps(dict(meta, sha256=checksum(path))))
        del model, opt, schedule


if __name__ == "__main__":
    train(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or list(VARIANTS))
