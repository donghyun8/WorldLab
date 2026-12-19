"""State-noise and budget experiments. Keep terminal checkpoints separate from validation minima."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.d2 import Controller
from experiments.d2_eval import rollout
from experiments.d3 import INIT, LONG, NOISE, TEST, VAL, get_model
from sdk.episode_io import checksum
from sdk.pick import Evaluator, PickEnv, Reset

GROUPS = {
    "fixed": ("F0", "F1", "F2", "F3"),
    "A": ("N0", *NOISE),
    "B": ("C24", "N0"),
    **{name: (name,) for name in LONG},
}
cached = lru_cache(None)(get_model)


def variants(group):
    modes = {"fixed": ("1",), "A": ("1", "4")}.get(group, ("24",))
    for name in GROUPS[group]:
        for init in INIT:
            for mode in modes:
                yield name, init, mode


def name_of(variant):
    return "_".join(map(str, variant))


def perturbed(e, policy, ref):
    e.r.reset()
    e.task = Evaluator(e.r)
    e.task.keep_contacts = False
    e.done = False
    e.r.data.qpos[e.r.qadr[0]] += 0.001
    mj.mj_forward(e.r.model, e.r.data)
    obs = e.observe()
    errors = []
    for i in range(20):
        a = policy(obs).clip(e.action_space.low, e.action_space.high)
        obs = e.step(a)[0]
        errors.append(
            (
                np.linalg.norm(obs["state"][:7] - ref["q"][i]) / 0.001,
                np.linalg.norm(e.r.data.body("end_effector_link").xpos - ref["tcp"][i]) * 1000,
            )
        )
    return np.array(errors)


def job(args):
    root, group, seed = args
    dest = root / group / str(seed)
    if dest.with_suffix(".json").exists():
        return json.loads(dest.with_suffix(".json").read_bytes())
    fixed = group == "fixed"
    cfg = Reset(independent=True) if fixed else Reset(**json.loads((root / "profile.json").read_bytes()))
    with PickEnv(profile=cfg, privileged=True) as env:
        env.reset(seed=seed)
        expert, ref = rollout(env)
        rows = [dict(expert, name="expert")]
        arrays = {"expert_" + k: v for k, v in ref.items()}
        for var in variants(group):
            tag, init, mode = var
            policy = cached(root, tag, init)
            row, trace = rollout(env, Controller(policy, mode), reference=ref)
            if seed in VAL or fixed:
                p = perturbed(env, Controller(policy, mode), trace)
                trace["perturb"] = p
                row.update(q_gain_150=p[2, 0], q_gain_1s=p[-1, 0], tcp_delta_1s=p[-1, 1])
            name = name_of(var)
            arrays.update({name + "_" + k: v for k, v in trace.items()})
            row.update(
                name=name,
                tag=tag,
                init=init,
                mode=mode,
                tcp_1s=1000 * np.linalg.norm(trace["tcp"][19] - ref["tcp"][19]),
                premature=bool(np.any(trace["commands"][:26, 5] <= 0.26)),
            )
            rows.append(row)
    np.savez_compressed(dest.with_suffix(".npz"), **arrays)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(dest.with_suffix(".json"))
    return rows


def select(root):
    scores = []
    for group in GROUPS:
        if group == "fixed":
            continue
        records = [json.loads((root / group / f"{seed}.json").read_bytes()) for seed in VAL]
        for v in variants(group):
            name = name_of(v)
            a = [next(row for row in rows if row["name"] == name) for rows in records]
            scores.append(
                (
                    -sum(r["placed"] for r in a),
                    -sum(r["arrive"] for r in a),
                    float(np.mean([r["xy_mm"] for r in a])),
                    name,
                    group,
                )
            )
    return min(scores)


def freeze(root, group):
    folder = root / group
    folder.mkdir(exist_ok=True)
    path = folder / "freeze.json"
    files = [root / "profile.json"]
    for tag, init in sorted({(r, s) for r, s, m in variants(group)}):
        weights = root / "policies" / f"{tag}-{init}.npz"
        if checksum(weights) != json.loads(weights.with_suffix(".json").read_bytes())["sha256"]:
            raise ValueError("checkpoint mismatch")
        files.append(weights)
    snapshot = {p.name: checksum(p) for p in files}
    if path.exists() and json.loads(path.read_bytes()) != snapshot:
        raise ValueError("weights changed")
    if not path.exists():
        path.write_text(json.dumps(snapshot))


def evaluate(root, groups, workers):
    with ProcessPoolExecutor(workers) as pool:
        for group in groups:
            freeze(root, group)
            seeds = (4000,) if group == "fixed" else VAL + TEST
            jobs = [(root, group, s) for s in seeds]
            for i, rows in enumerate(pool.map(job, jobs)):
                if [r["name"] for r in rows] != ["expert", *(name_of(v) for v in variants(group))]:
                    raise ValueError("missing trial")
                print(group, i + 1, len(seeds), len(rows), flush=True)
            freeze(root, group)
    if all((root / g / f"{VAL[-1]}.json").exists() for g in GROUPS if g != "fixed"):
        (root / "choice.json").write_text(json.dumps(select(root)))


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), sys.argv[3:] or list(GROUPS), int(sys.argv[2]))
