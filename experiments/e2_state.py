"""Matched privileged ACT arms. TCP here is the end_effector_link body frame."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from core.transforms import matrix_quat_xyzw, rotation
from experiments.act_eval import save
from experiments.act_state import PROFILE, Control, load
from experiments.act_train import train_group
from experiments.d2 import INIT
from experiments.d2_eval import rollout
from experiments.d3 import VAL
from experiments.vision_collect import episodes, verify
from sdk.bc_features import canonical, vector
from sdk.episode_io import checksum
from sdk.pick import PickEnv, Reset

FINAL = tuple(range(5300, 5350))
TCP = "end_effector_link"


def local(env10, t, R):
    v = np.asarray(env10, dtype=float)
    q = v[3:7]
    rot = R.T @ rotation(q / np.linalg.norm(q))
    return np.r_[R.T @ (v[:3] - t), canonical(matrix_quat_xyzw(rot)), R.T @ (v[7:] - t)]


def prepare(base, profile):
    items = {}
    source = json.loads((base / "vision/model.json").read_bytes())
    if source["seeds"] != list(range(1000, 1150)):
        raise ValueError("training cohort")
    for path, data in episodes(base):
        seed = verify(profile, data)
        if (
            seed in items
            or not 1000 <= seed < 1150
            or checksum(path / "manifest.json") != source["sources"][seed - 1000]
        ):
            raise ValueError("unmatched source")
        meta, obs, steps = data
        x = []
        for row in obs[:-1]:
            gt = row["gt"]
            v = local(
                [*gt["xyz"], *gt["xyzw"], *meta["goal_m"]],
                np.asarray(gt["tcp"]),
                rotation(gt["tcp_xyzw"]),
            )
            np.testing.assert_allclose(v[:3], gt["relative"], atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                rotation(v[3:7]), gt["rotation"], atol=1e-10, rtol=0
            )
            x.append(vector(PROFILE, row["observation.state"], v))
        items[seed] = x, [r["action"] for r in steps]
    ids = source["seeds"]
    x, a = zip(*(items[s] for s in ids))
    # Validation has no RGB archive. Recover TCP from recorded joint angles by FK.
    with (
        np.load(base / "validation.npz") as val,
        PickEnv(profile=Reset(**profile)) as env,
    ):
        np.testing.assert_array_equal(val["seeds"], VAL)
        vx, va = val["x"], val["a"]
        env.reset(seed=VAL[0])
        r = env.r
        tcp = r.data.body(TCP)
        for row in vx.reshape(-1, 24):
            r.data.qpos[r.qadr] = row[:7]
            mj.mj_kinematics(r.model, r.data)
            row[14:] = local(row[14:], tcp.xpos, tcp.xmat.reshape(3, 3))
    return ids, np.asarray(x), np.asarray(a, np.float32), vx, va


class Relative(Control):
    def __init__(self, env, net, proc):
        super().__init__(net, proc)
        self.env = env

    def __call__(self, obs):
        b = self.env.r.data.body(TCP)
        v = local(obs["privileged"], b.xpos, b.xmat.reshape(3, 3))
        return super().__call__(dict(obs, privileged=v))


def evaluate(base, root, profile):
    nets = {}
    for init in INIT:
        for mode in ("world", "tcp"):
            path = (
                base / "models" / f"hold150-{init}.pt"
                if mode == "world"
                else root / f"tcp-{init}.pt"
            )
            digest = checksum(path)
            if json.loads(path.with_suffix(".json").read_bytes())["sha256"] != digest:
                raise ValueError("checkpoint hash")
            nets[mode, init] = (load(path, "cpu", "TE", tcp=mode == "tcp"), digest)
    dest = root / "state"
    dest.mkdir(exist_ok=True)
    for seed in (*VAL, *FINAL):
        file = dest / f"{seed}.json"
        archive = file.with_suffix(".npz")
        weights = [sha for _, sha in nets.values()]
        if file.exists():
            old = json.loads(file.read_bytes())
            if old["weights"] != weights or old["trace"] != checksum(archive):
                raise ValueError("stale state trial")
            continue
        rows = []
        arrays = {}
        with PickEnv(profile=Reset(**profile), privileged=True) as env:
            env.reset(seed=seed)
            expert, ref = rollout(env)
            if not expert["placed"]:
                raise ValueError(("expert failed", seed))
            for (mode, init), (net, sha) in nets.items():
                ctrl = Relative(env, *net) if mode == "tcp" else Control(*net)
                row, trace = rollout(env, ctrl, reference=ref)
                if seed in VAL and mode == "world":
                    prev = json.loads(
                        (base / "val" / f"hold150_{init}-{seed}.json").read_bytes()
                    )
                    old = next(x for x in prev["rows"] if x["mode"] == "TE")
                    for field in (
                        "steps",
                        "grasp",
                        "hold",
                        "arrive",
                        "placed",
                        "xy_mm",
                    ):
                        if row[field] != old[field]:
                            raise ValueError(("state replay", field, seed))
                rows.append(dict(row, mode=mode, init=init, sha=sha))
                arrays.update({f"{mode}_{init}_{k}": v for k, v in trace.items()})
        np.savez_compressed(archive, **arrays)
        save(file, {"rows": rows, "weights": weights, "trace": checksum(archive)})
        print(seed, [r["placed"] for r in rows], flush=True)


def main(base, root):
    root.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    profile = json.loads((base / "profile.json").read_bytes())
    if not all((root / f"tcp-{i}.json").exists() for i in INIT):
        ids, x, a, vx, va = prepare(base, profile)
        print("matched", x.shape, a.shape, flush=True)
        train_group(root, "tcp", ids, True, x, a, vx, va, "cuda", tcp=True)
    evaluate(base, root, profile)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
