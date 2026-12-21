"""Paired RGB ACT. Frozen feature cache only during training. No simulator state input."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_STATE
from torchvision.models import ResNet18_Weights

from experiments.act_state import H, configuration
from experiments.d2 import windows
from experiments.state_bc import fit
from experiments.vision_collect import episodes, verify
from sdk.bc_features import contract, vector
from sdk.episode_io import checksum
from sdk.rgb_pair_io import CAMERAS, SHAPE, pixels

KEYS = tuple("observation.images." + k for k in CAMERAS)
STEPS, INIT = 4000, 17


def config(device, pretrained=False, keys=KEYS):
    inputs = {OBS_STATE: PolicyFeature(FeatureType.STATE, (14,))}
    inputs.update(
        {key: PolicyFeature(FeatureType.VISUAL, (3, *SHAPE[:2])) for key in keys}
    )
    return replace(
        configuration(device, "TE"),
        input_features=inputs,
        pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1"
        if pretrained
        else None,
    )


def statistics(x, a):
    if x.shape[1:] != (139, 14) or a.shape != (*x.shape[:2], 6):
        raise ValueError("expected paired 14D proprioception and physical commands")
    weights = ResNet18_Weights.IMAGENET1K_V1.transforms()
    result = dict(
        features=contract("vision"),
        keys=list(KEYS),
        mean=weights.mean,
        std=weights.std,
        locked=(np.ptp(a.reshape(-1, 6), axis=0) == 0).tolist(),
    )
    for k, arr in ((OBS_STATE, x), (ACTION, a)):
        m, s, raw = fit(arr.reshape(-1, arr.shape[-1]), np.full(arr.shape[-1], 1e-3))
        result[k] = dict(mean=m.tolist(), std=s.tolist(), observed_std=raw.tolist())
    return result


class Inputs:
    def __init__(self, stats, device, keys=KEYS):
        if (
            stats["features"] != contract("vision")
            or stats["keys"] != list(keys)
            or tuple(keys) not in (KEYS, KEYS[:1], KEYS[1:])
        ):
            raise ValueError("incompatible vision profile")
        self.device = device
        self.mean, self.std = (
            self.tensor(stats[k])[:, None, None] for k in ("mean", "std")
        )
        self.lock = torch.tensor(stats["locked"], device=device)
        self.q, self.a = [
            (self.tensor(stats[k]["mean"]), self.tensor(stats[k]["std"]))
            for k in (OBS_STATE, ACTION)
        ]

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.float32)

    def state(self, x):
        if x.shape[-1] != 14:
            raise ValueError("invalid proprioception")
        return (self.tensor(x) - self.q[0]) / (self.q[1] + 1e-8)

    def rgb(self, x):
        if x.dtype != np.uint8 or x.shape[1:] != SHAPE:
            raise ValueError("expected uncropped RGB8")
        return (self.tensor(x).permute(0, 3, 1, 2) / 255.0 - self.mean) / self.std

    def decode(self, command):
        return self.a[0] + torch.where(self.lock, 0.0, command * self.a[1])


def round_map(module, inputs, outputs):
    return {"feature_map": outputs["feature_map"].half().float()}


def policy(device, pretrained, keys=KEYS):
    # Keep the CUDA convolution math consistent across batch sizes before FP16 rounding.
    torch.backends.cudnn.allow_tf32 = False
    net = ACTPolicy(config(device, pretrained, keys)).to(device)
    net.model.backbone.requires_grad_(False)
    net.model.backbone.register_forward_hook(round_map)
    return net.eval()


class Cached(torch.nn.Module):
    def forward(self, x):
        return {"feature_map": x.float()}


def dataset(root, seeds):
    profile = json.loads((root / "profile.json").read_bytes())
    items = {}
    for path, data in episodes(root):
        seed = verify(profile, data)
        if seed in items:
            raise ValueError("duplicate seed")
        if seed not in seeds:
            continue
        _, obs, rows = data
        x = [vector("vision", row["observation.state"]) for row in obs[:-1]]
        a = [r["action"] for r in rows]
        items[seed] = (path, x, a)
    if set(items) != set(seeds):
        raise ValueError("incomplete training split")
    paths, x, a = zip(*(items[s] for s in seeds))
    return paths, np.array(x), np.array(a, dtype=np.float32)


class HostMaps(dict):
    """CPU FP16 maps. Release resident views periodically without changing any data."""

    def __init__(self, folder, shape):
        self.folder = folder
        self.shape = shape
        self.reads = 0
        self.remap()

    def remap(self):
        from math import prod

        self.clear()
        for key in KEYS:
            self[key] = torch.from_file(
                str(self.folder / (key + ".fp16")),
                shared=True,
                size=prod(self.shape),
                dtype=torch.float16,
            ).view(self.shape)


@torch.no_grad()
def cache_maps(paths, net, proc, *, host=False, on_episode=None, backing=None):
    # Only the deterministic, frozen RGB backbone is reused. All projections remain trainable.
    maps = None
    for i, path in enumerate(paths):
        rgb = pixels(path)
        for j, key in enumerate(KEYS):
            for start in range(0, 139, 32):
                img = proc.rgb(rgb[start : min(start + 32, 139), j].copy())
                features = net.model.backbone(img)["feature_map"].half()
                if maps is None:
                    shape = (len(paths) * 139, *features.shape[1:])
                    if backing is None:
                        maps = {
                            k: torch.empty(
                                shape,
                                device="cpu" if host else proc.device,
                                dtype=torch.float16,
                            )
                            for k in KEYS
                        }
                    else:
                        # File-backed CPU tensors let Windows reclaim cold pages without
                        # charging the entire feature cache against the system commit limit.
                        if not host:
                            raise ValueError("only CPU caches support backing files")
                        maps = HostMaps(backing, shape)
                pos = i * 139 + start
                maps[key][pos : pos + len(img)].copy_(features)
        if isinstance(maps, HostMaps) and (i + 1) % 8 == 0:
            maps.remap()
        if on_episode:
            on_episode(i + 1)
        if (i + 1) % 10 == 0:
            print("cached", i + 1, flush=True)
    return maps


def gather_maps(maps, ix):
    # Keep the historical CUDA sampler and its random number stream unchanged.
    # Allocate a fresh pinned batch. The CUDA allocator defers reuse until DMA completes.
    if next(iter(maps.values())).device == ix.device:
        return {k: v[ix] for k, v in maps.items()}
    if isinstance(maps, HostMaps):
        # Eight 128-sample paired batches touch at most 160 MiB of FP16 feature data.
        if maps.reads % 8 == 0:
            maps.remap()
        maps.reads += 1
    ids = ix.cpu()
    result = {}
    for k, v in maps.items():
        batch = torch.empty((len(ids), *v.shape[1:]), dtype=v.dtype, pin_memory=True)
        torch.index_select(v, 0, ids, out=batch)
        result[k] = batch.to(ix.device, non_blocking=True)
    return result


def train(root, smoke=False, *, output=None, updates=None, progress=None):
    folder = output or root / ("pilot" if smoke else "vision")
    folder.mkdir(exist_ok=True)
    if (folder / "model.json").exists():
        raise FileExistsError("checkpoint already committed")
    seeds = list(range(1000, 1002 if smoke else 1150))
    torch.manual_seed(INIT)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    paths, x, a = dataset(root, seeds)
    stats = statistics(x, a)
    proc = Inputs(stats, "cuda")
    net = policy("cuda", True)
    maps = cache_maps(paths, net, proc)
    fit_views(
        root,
        folder,
        seeds,
        paths,
        x,
        a,
        stats,
        net,
        maps,
        INIT,
        smoke,
        start,
        updates=updates,
        progress=progress,
    )


def fit_views(
    root,
    folder,
    seeds,
    paths,
    x,
    a,
    stats,
    net,
    maps,
    init,
    smoke,
    start,
    *,
    updates=None,
    progress=None,
):
    proc = Inputs(stats, "cuda", tuple(maps))
    chunks = [windows(xx, aa, H) for xx, aa in zip(x, a, strict=True)]
    pad = np.concatenate([pair[2] for pair in chunks])
    actions = proc.tensor(np.concatenate([pair[1] for pair in chunks]))
    q = proc.state(x.reshape(-1, 14))
    # Require the cached and live paths to produce the same first chunk before optimization.
    rgb = pixels(paths[0])
    sample = {k: proc.rgb(rgb[:2, j].copy()) for j, k in enumerate(KEYS) if k in maps}
    backbone = net.model.backbone
    with torch.no_grad():
        raw = net.predict_action_chunk({OBS_STATE: q[:2], **sample})
        net.model.backbone = Cached()
        cached = net.predict_action_chunk(
            {OBS_STATE: q[:2], **{k: v[:2].to(q.device) for k, v in maps.items()}}
        )
        delta = (raw - cached).abs().max().item()
        torch.testing.assert_close(raw, cached, rtol=1e-4, atol=1e-4)
    batch = {
        OBS_STATE: q,
        ACTION: (actions - proc.a[0]) / (proc.a[1] + 1e-8),
        "action_is_pad": torch.zeros_like(torch.as_tensor(pad, device="cuda")),
    }
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=net.config.optimizer_lr,
        weight_decay=net.config.optimizer_weight_decay,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=3e-6)
    gen = torch.Generator(device="cuda").manual_seed(init)
    net.train()
    curve = []
    prepared = perf_counter()
    for step in range(1, (updates or (3 if smoke else STEPS)) + 1):
        ix = torch.randint(len(q), (128,), generator=gen, device="cuda")
        opt.zero_grad(set_to_none=True)
        inputs = {k: v[ix] for k, v in batch.items()}
        inputs.update(gather_maps(maps, ix))
        loss, detail = net(inputs)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if progress:
            progress(step, loss.item())
        if step == 1 or step % 250 == 0 or step == updates:
            curve.append(
                dict(
                    step=step,
                    loss=loss.item(),
                    seconds=perf_counter() - prepared,
                    **detail,
                )
            )
            print(curve[-1], flush=True)
    net.model.backbone = backbone
    path = folder / "model.pt"
    torch.save(dict(model=net.state_dict(), stats=stats), path)
    meta = dict(
        seeds=seeds,
        init=init,
        cameras=list(maps),
        profile=checksum(root / "profile.json"),
        sources=[checksum(p / "manifest.json") for p in paths],
        sha256=checksum(path),
        cache_delta=delta,
        curve=curve,
        steps=step,
        warmup_s=prepared - start,
        total_s=perf_counter() - start,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        map_device=str(next(iter(maps.values())).device),
        map_bytes=sum(v.nbytes for v in maps.values()),
        padded=int(pad.sum()),
    )
    (folder / "model.json").write_text(json.dumps(meta, allow_nan=False))
    print("trained", step, meta["peak_mib"], meta["total_s"], delta, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    train(Path(sys.argv[1]), smoke="--smoke" in sys.argv[2:])
