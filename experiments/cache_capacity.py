"""Memory probe only. No checkpoint is eligible for registration or evaluation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import psutil
import torch

from experiments.vision_act import (
    INIT,
    Inputs,
    cache_maps,
    dataset,
    fit_views,
    gather_maps,
    policy,
    statistics,
)
from sdk.episode_io import checksum
from sdk.gpu_monitor import Monitor
from sdk.jobs import LEASE, GpuLease


def run(root, out):
    before = perf_counter()
    source = json.loads((root / "vision/model.json").read_bytes())
    paths, x, a = dataset(root, list(range(1000, 1150)))
    assert [checksum(p / "manifest.json") for p in paths] == source["sources"]
    print("verified", len(paths), "sources", perf_counter() - before, flush=True)
    # Repeat validated episodes for a capacity test ONLY. Do not consume future IDs.
    ids = list(range(150)) + list(range(50))
    paths = [paths[i] for i in ids]
    x, a = x[ids], a[ids]
    stats = statistics(x, a)
    torch.manual_seed(INIT)
    torch.cuda.reset_peak_memory_stats()
    net = policy("cuda", True)
    proc = Inputs(stats, "cuda")
    peaks = []

    def log(*_):
        peaks.append(
            (
                psutil.Process().memory_info().rss,
                psutil.virtual_memory().available,
                mon.latest["used_mib"] if mon.latest else 0,
            )
        )

    with Monitor() as mon, TemporaryDirectory(dir=out) as temp:
        maps = cache_maps(paths, net, proc, host=True, on_episode=log)
        print("shape", [tuple(v.shape) for v in maps.values()], flush=True)
        idx = torch.tensor([27799, 0, 15000, 5, 11000, 5], device="cuda")
        for k, b in gather_maps(maps, idx).items():
            assert torch.equal(b.cpu(), maps[k][idx.cpu()])
        start = perf_counter()
        fit_views(
            root,
            Path(temp),
            ids,
            paths,
            x,
            a,
            stats,
            net,
            maps,
            INIT,
            True,
            before,
            updates=40,
            progress=log,
        )
        meta = json.loads((Path(temp) / "model.json").read_bytes())
        res = {
            k: meta[k]
            for k in (
                "peak_mib",
                "map_bytes",
                "map_device",
                "steps",
                "cache_delta",
                "total_s",
                "warmup_s",
                "curve",
            )
        }
        res.update(
            verified_distinct=150,
            repeated_for_capacity=50,
            shape=list(next(iter(maps.values())).shape),
            batch_bytes=128 * sum(v[0].nbytes for v in maps.values()),
            board_sample_max=max(p[2] for p in peaks),
            max_rss=max(p[0] for p in peaks),
            min_available=min(p[1] for p in peaks),
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            fit_s=perf_counter() - start,
        )
        (out / "capacity.json").write_text(json.dumps(res, indent=2))
        print(res, flush=True)
        assert res["peak_mib"] < 1536


if __name__ == "__main__":
    lease = GpuLease()
    lease.acquire()
    try:
        lease.set(LEASE)
        run(Path("outputs/P1E"), Path("outputs/B0"))
    finally:
        lease.release()
