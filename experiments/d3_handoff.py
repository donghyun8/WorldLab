"""Isolated intervention at observation 21, with an optional return to the nominal expert at 25."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.d2 import Controller
from experiments.d2_eval import rollout
from experiments.d3 import INIT, TEST, VAL, get_model
from sdk.demonstrate import Expert
from sdk.episode_io import checksum
from sdk.pick import PickEnv, Reset

model = lru_cache(None)(get_model)


def metrics(tcp, nominal, sign):
    # States 21..25 follow commands 20..24.
    delta = (tcp[20:25] - nominal[20:25]) * 1000
    err = np.linalg.norm(delta, axis=1)
    hits = np.flatnonzero(err[1:] <= 2)
    return dict(
        start_mm=float(err[0]),
        end_mm=float(err[-1]),
        overshoot_mm=float(np.maximum(0, -sign * delta[1:, 1]).max()),
        recovered=bool(err[-1] <= 2),
        first_ms=int((hits[0] + 1) * 50) if len(hits) else None,
        error_curve_mm=err.tolist(),
    )


class Bridge:
    def __init__(self, env, policy, commands, return_to_expert):
        self.env = env
        self.policy = policy
        self.prefix = commands
        self.back = return_to_expert
        self.expert = Expert(env)
        self.sent = []
        self.buffers = []
        self.calls = 0

    def __call__(self, obs):
        i = len(self.sent)
        if i != self.env.r.tick // 50:
            raise ValueError("handoff tick")
        if 20 <= i <= 26:
            start = self.sent[-2]
            end = self.sent[-1]
            np.testing.assert_array_equal(end, self.env.r.desired)
            np.testing.assert_array_equal(end, obs["state"][14:])
            refs = np.array([c["command"] for c in self.env.commands])
            np.testing.assert_allclose(
                refs, start + np.arange(1, 6)[:, None] / 5 * (end - start), rtol=0, atol=2e-15
            )
            self.buffers.append(refs)
        if i < 21:
            a = self.prefix[i].copy()
        elif self.back and i >= 25:
            a = self.expert()[1]
        else:
            self.calls += 1
            a = self.policy(obs)
        a = a.clip(self.env.action_space.low, self.env.action_space.high)
        self.sent.append(a.copy())
        return a


def job(args):
    root, seed = args
    path = root / "handoff" / str(seed)
    if path.with_suffix(".json").exists():
        return json.loads(path.with_suffix(".json").read_bytes())
    cfg = Reset(**json.loads((root / "profile.json").read_bytes()))
    rows = []
    arrays = {}
    with PickEnv(profile=cfg, privileged=True) as e:
        e.reset(seed=seed)
        normal, clean = rollout(e)
        disturbed, changed = rollout(e, noisy=True)
        sign = np.sign(Expert(e, 0.005).offset)
        for attr in ["q", "dq", "commands", "tcp", "xyz"]:
            np.testing.assert_array_equal(clean[attr][:20], changed[attr][:20])
        for noisy, ref, base in [(False, clean, normal), (True, changed, disturbed)]:
            rows.append(
                dict(base, model="expert", init=0, back=False, **metrics(ref["tcp"], clean["tcp"], sign))
            )
            arrays[f"expert_{int(noisy)}"] = ref["tcp"]
            for tag in ("N0", "M"):
                for init in INIT:
                    previous = None
                    for back in (False, True):
                        bridge = Bridge(e, Controller(model(root, tag, init), "1"), ref["commands"], back)
                        row, r = rollout(e, bridge, False, ref)
                        row["noisy"] = noisy
                        for attr in ["q", "dq", "commands", "tcp", "xyz"]:
                            np.testing.assert_array_equal(r[attr][:21], ref[attr][:21])
                            if back:
                                np.testing.assert_array_equal(r[attr][:25], previous[attr][:25])
                        if not back:
                            previous = r
                        k = f"{tag}_{init}_{int(noisy)}_{int(back)}"
                        arrays[k + "_tcp"] = r["tcp"]
                        arrays[k + "_ctrl"] = np.array(bridge.buffers)
                        arrays[k + "_actions"] = r["commands"]
                        rows.append(
                            dict(
                                row,
                                model=tag,
                                init=init,
                                back=back,
                                **metrics(r["tcp"], clean["tcp"], sign),
                            )
                        )
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    tmp.replace(path.with_suffix(".json"))
    return rows


def run(root, workers):
    folder = root / "handoff"
    folder.mkdir(exist_ok=True)

    def hashes():
        return {
            p.name: checksum(p)
            for p in [
                root / "profile.json",
                *[root / "policies" / f"{name}-{s}.npz" for name in ["N0", "M"] for s in INIT],
            ]
        }

    snapshot = hashes()
    f = folder / "freeze.json"
    if f.exists() and json.loads(f.read_bytes()) != snapshot:
        raise ValueError("models changed")
    f.write_text(json.dumps(snapshot))
    seeds = VAL + TEST
    # Frozen prior policies, no hyperparameter selection.
    with ProcessPoolExecutor(workers) as pool:
        for i, rows in enumerate(pool.map(job, [(root, s) for s in seeds])):
            if len(rows) != 26 or any(row["seed"] != seeds[i] for row in rows):
                raise ValueError("missing paired runs")
            print(i + 1, len(seeds), (i + 1) * 26, flush=True)
    if hashes() != snapshot:
        raise ValueError("model changed")


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
