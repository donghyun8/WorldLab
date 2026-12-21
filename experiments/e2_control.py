"""Frozen ACT with one FP32 vision batch per replan. The graph only covers stateless prediction."""

import json
import sys
from collections import deque
from functools import cache
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
from lerobot.utils.constants import OBS_STATE
from PIL import Image

from experiments.e2_views import VIEWS
from experiments.vision_act import Cached, H, Inputs, policy
from experiments.vision_eval import control
from sdk.bc_features import vector
from sdk.episode_io import checksum
from sdk.pick import PickEnv, Reset
from sdk.rgb_pair_io import CAMERAS, SHAPE

MODES = {"te01": 0.01, "te05": 0.05, "te0": 0.0, "k1": None, "k4": None}


def weights(base, root, view, init):
    folder = (
        base / "vision" if (view, init) == ("dual", 17) else root / f"{view}-{init}"
    )
    meta = json.loads((folder / "model.json").read_bytes())
    prior = json.loads((base / "vision/model.json").read_bytes())
    path = folder / "model.pt"
    if (
        meta["init"] != init
        or (folder != base / "vision" and meta.get("cameras") != list(VIEWS[view]))
        or meta["sources"] != prior["sources"]
        or meta["seeds"] != list(range(1000, 1150))
        or meta["steps"] != 4000
        or meta["profile"] != checksum(base / "profile.json")
        or meta["sha256"] != checksum(path)
    ):
        raise ValueError("checkpoint mismatch")
    return path, meta["sha256"]


@cache
def warmup_stream(device):
    # cuBLAS keeps a workspace per stream. Reuse one per device across reloads.
    return torch.cuda.Stream(device=device)


class VisionRuntime:
    """Shared inference for a validated tensor archive, independent of storage."""

    def __init__(self, archive, view, graph=True):
        self.keys = VIEWS[view]
        self.cameras = tuple(k.rsplit(".", 1)[-1] for k in self.keys)
        self.proc = Inputs(archive["stats"], "cuda", self.keys)
        self.net = policy("cuda", False, self.keys)
        self.net.load_state_dict(archive["model"])
        self.backbone = self.net.model.backbone
        self.net.model.backbone = Cached()
        self.q = torch.zeros((1, 14), device="cuda")
        self.rgb = torch.zeros(
            (len(self.keys), *SHAPE), device="cuda", dtype=torch.uint8
        )
        self.graph = None
        self.reset("te01")
        if graph:
            self.capture()

    def forward(self):
        proc = self.proc
        x = (self.rgb.float().permute(0, 3, 1, 2) / 255.0 - proc.mean) / proc.std
        feat = self.backbone(x)["feature_map"]
        batch = {k: feat[i : i + 1] for i, k in enumerate(self.keys)}
        batch[OBS_STATE] = proc.state(self.q)
        # ACT constructs the inference latent with torch.zeros before .to().
        # Allocate it directly on-device so capture has no synchronous CPU transfer.
        with torch.device(self.q.device):
            return self.net.predict_action_chunk(batch)

    @torch.inference_mode()
    def capture(self):
        stream = warmup_stream(self.q.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self.forward()

    def reset(self, mode):
        coeff = MODES[mode]
        self.te = None if coeff is None else ACTTemporalEnsembler(coeff, H)
        self.k = 4 if mode == "k4" else 1
        self.queue = deque()
        self.calls = 0

    @torch.inference_mode()
    def __call__(self, state, pair):
        if self.queue:
            return self.queue.popleft()
        self.calls += 1
        rgb = np.stack([pair[k][0]["rgb"] for k in self.cameras])
        if rgb.dtype != np.uint8 or rgb.shape[1:] != SHAPE:
            raise ValueError("expected paired RGB8")
        self.rgb.copy_(torch.from_numpy(rgb), non_blocking=True)
        self.q.copy_(torch.from_numpy(vector("vision", state)[None]), non_blocking=True)
        if self.graph is None:
            chunks = self.forward()
        else:
            self.graph.replay()
            # TE retains pending predictions. Do not let the next replay overwrite them.
            chunks = self.output.clone()
        action = self.te.update(chunks) if self.te is not None else chunks[0, : self.k]
        self.queue.extend(self.proc.decode(action).cpu().numpy().astype(float))
        return self.queue.popleft()


class Live(VisionRuntime):
    def __init__(self, base, root, view, init, graph=True):
        path, self.sha = weights(base, root, view, init)
        archive = torch.load(path, map_location="cpu", weights_only=True)
        super().__init__(archive, view, graph)


def verify(base, root):
    from experiments.vision_eval import load_vision

    net, proc, _ = load_vision(base, base / "vision", False)
    cfg = Reset(**json.loads((base / "profile.json").read_bytes()))
    cases = [
        ("seq", lambda s, p: control(net, proc, s, p)),
        ("batch", Live(base, root, "dual", 17, False)),
        ("graph", Live(base, root, "dual", 17)),
    ]
    for seed in (5000, 5200):
        samples = []
        with PickEnv(profile=cfg) as env:
            obs, _ = env.reset(seed=seed)
            env.task.keep_contacts = False
            archive = base / "vision" / f"{seed}.npz"
            if (
                checksum(archive)
                != json.loads(archive.with_suffix(".json").read_bytes())["trace"]
            ):
                raise ValueError("source mismatch")
            with np.load(archive) as data:
                commands = data["commands"]
            for i, cmd in enumerate(commands):
                arr = np.asarray(
                    Image.open(base / "vision" / f"images-{seed}" / f"{i:04d}.png")
                )
                pair = {
                    k: ({"rgb": v}, None)
                    for k, v in zip(CAMERAS, np.split(arr, 2, axis=1), strict=True)
                }
                samples.append((obs["state"], pair))
                obs, *_ = env.step(cmd)
        for name, ctrl in cases:
            net.reset()
            if isinstance(ctrl, Live):
                ctrl.reset("te01")
            pred = []
            elapsed = []
            for sample in samples:
                t = perf_counter()
                pred.append(ctrl(*sample))
                elapsed.append(1000 * (perf_counter() - t))
            pred = np.asarray(pred)
            if name == "seq":
                ref = pred
            diff = abs(pred - ref).max()
            clip = abs(
                pred.clip(env.action_space.low, env.action_space.high) - commands
            ).max()
            ms = np.array(elapsed[24:])
            print(
                seed,
                name,
                len(pred),
                "max_rad",
                diff,
                "clip_rad",
                clip,
                "mean",
                ms.mean(),
                "p95,p99",
                np.percentile(ms, [95, 99]),
                flush=True,
            )
            if not np.isfinite(pred).all() or diff > 1e-5 or clip > 1e-5:
                raise ValueError("action disagreement")


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
