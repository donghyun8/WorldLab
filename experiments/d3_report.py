"""Reconcile D.3 frozen weights, original MuJoCo traces, paired interventions and split reports."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.d3 import INIT, LONG, STEPS, TEST, VAL
from experiments.d3_eval import GROUPS, name_of, select, variants
from sdk.episode_io import checksum


def read(path):
    return json.loads(path.read_bytes())


def save(folder, name, rows):
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for r in rows for k in r))
        writer.writeheader()
        writer.writerows(rows)


def check(ok, what):
    if not ok:
        raise ValueError(what)


def frozen(root, group):
    folder = root / group
    hashes = read(folder / "freeze.json")
    items = (
        [(tag, s, "1") for tag in ("M", "N0") for s in INIT]
        if group == "handoff"
        else list(variants(group))
    )
    weights = {f"{tag}-{s}.npz" for tag, s, _ in items}
    check(set(hashes) == weights | {"profile.json"}, group)
    for name, sha in hashes.items():
        path = root / "policies" / name if name in weights else root / name
        check(checksum(path) == sha, path)


def valid(r, seed):
    check(r["seed"] == seed and r["placed"] == (r["reason"] == "placed"), r)
    if r["placed"]:
        check(r["rest_ms"] >= 400 and r["hold"] and r["arrive"], r)


def trace(z, k, n, dim):
    a = z[k]
    check(a.shape == (n, dim) and np.isfinite(a).all(), k)
    return a


def evaluation(root, folder):
    rows = []
    grouped = defaultdict(list)
    refs = {}
    for group in GROUPS:
        frozen(root, group)
        for seed in (4000,) if group == "fixed" else VAL + TEST:
            split = "fixed" if group == "fixed" else ("val" if seed in VAL else "test")
            p = root / group / str(seed)
            records = read(p.with_suffix(".json"))
            check(
                [r["name"] for r in records]
                == ["expert", *(name_of(v) for v in variants(group))],
                p,
            )
            with np.load(p.with_suffix(".npz")) as z:
                ref = z["expert_tcp"]
                np.testing.assert_array_equal(ref, refs.setdefault(seed, ref))
                for r in records:
                    valid(r, seed)
                    n = r["steps"]
                    key = r["name"] + "_"
                    tcp = trace(z, key + "tcp", n, 3)
                    cmd = trace(z, key + "commands", n, 6)
                    for k, dim in [("q", 7), ("dq", 7), ("xyz", 3), ("clip", 6)]:
                        trace(z, key + k, n, dim)
                    rows.append(dict(r, group=group, split=split))
                    if r["name"] == "expert":
                        continue
                    count = min(n, len(ref))
                    d = np.linalg.norm(tcp[:count] - ref[:count], axis=1)
                    idx = np.flatnonzero(d > 0.01)
                    check(
                        r["first_cm_ms"] == ((idx[0] + 1) * 50 if len(idx) else None),
                        key,
                    )
                    check(abs(d[19] * 1000 - r["tcp_1s"]) < 1e-10, key)
                    check(r["premature"] == np.any(cmd[:26, 5] <= 0.26), key)
                    if split != "test":
                        v = trace(z, key + "perturb", 20, 2)
                        np.testing.assert_array_equal(
                            [v[2, 0], *v[-1]],
                            [r["q_gain_150"], r["q_gain_1s"], r["tcp_delta_1s"]],
                        )
                    grouped[split, r["tag"], r["mode"]].append(r)
    summary = []
    for (split, tag, k), rs in grouped.items():

        def times(ms, rs=rs):
            return sum((r["first_cm_ms"] or 99999) <= ms for r in rs)

        gains = {
            name: float(np.median([r[name] for r in rs]))
            for name in ["q_gain_150", "q_gain_1s", "tcp_delta_1s"]
            if name in rs[0]
        }
        off = [r["first_cm_ms"] for r in rs if r["first_cm_ms"]]
        summary.append(
            dict(
                split=split,
                tag=tag,
                k=k,
                n=len(rs),
                off150=times(150),
                off1s=times(1000),
                first_median_ms=np.median(off) if off else None,
                tcp_mean_mm=np.mean([r["tcp_1s"] for r in rs]),
                tcp_median_mm=np.median([r["tcp_1s"] for r in rs]),
                **{
                    x: sum(r[x] for r in rs)
                    for x in ["premature", "grasp", "hold", "arrive", "placed"]
                },
                **{
                    f"placed{s}": sum(r["placed"] for r in rs if r["init"] == s)
                    for s in INIT
                },
                xy_mm=np.mean([r["xy_mm"] for r in rs]),
                **gains,
            )
        )
    save(folder, "trials", rows)
    save(folder, "closed_loop", summary)
    return len(rows)


def intervention(root, folder):
    frozen(root, "handoff")
    all_rows, paired = [], []
    grouped = defaultdict(list)
    for seed in VAL + TEST:
        split = "val" if seed in VAL else "test"
        p = root / "handoff" / str(seed)
        rows = read(p.with_suffix(".json"))
        sign = np.random.default_rng([seed, 1]).choice([-1, 1])
        by = {}
        with np.load(p.with_suffix(".npz")) as z:
            ref = z["expert_0"]
            for r in rows:
                valid(r, seed)
                noisy = int(r["noisy"])
                back = int(r["back"])
                tag, s = r["model"], r["init"]
                k = f"{tag}_{s}_{noisy}_{back}"
                check((tag, s, noisy, back) not in by, k)
                by[tag, s, noisy, back] = r
                common = z[f"expert_{noisy}"]
                if tag == "expert":
                    tcp = common
                else:
                    tcp = trace(z, k + "_tcp", r["steps"], 3)
                    a = trace(z, k + "_actions", r["steps"], 6)
                    u = z[k + "_ctrl"]
                    np.testing.assert_array_equal(common[:21], tcp[:21])
                    expected = np.linspace(a[18:25], a[19:26], 6, axis=1)[:, 1:]
                    np.testing.assert_allclose(u, expected, atol=2e-15, rtol=0)
                    if back:
                        np.testing.assert_array_equal(
                            tcp[:25], z[k[:-1] + "0_tcp"][:25]
                        )
                        np.testing.assert_array_equal(
                            a[:25], z[k[:-1] + "0_actions"][:25]
                        )
                delta = 1000 * (tcp[20:25] - ref[20:25])
                e = np.linalg.norm(delta, axis=1)
                hits = np.where(e[1:] <= 2)[0]
                np.testing.assert_array_equal(e, r["error_curve_mm"])
                check(
                    r["start_mm"] == e[0]
                    and r["end_mm"] == e[-1]
                    and r["recovered"] == (e[-1] <= 2),
                    k,
                )
                check(r["overshoot_mm"] == max(0, (-sign * delta[1:, 1]).max()), k)
                check(r["first_ms"] == ((hits[0] + 1) * 50 if len(hits) else None), k)
                grouped[split, tag, noisy, back].append(r)
                all_rows.append(dict(r, split=split))
        check(len(by) == 26, p)
        for s in INIT:
            for back in (0, 1):

                def difference(noisy, by=by, s=s, back=back):
                    return (
                        by["M", s, noisy, back]["end_mm"]
                        - by["N0", s, noisy, back]["end_mm"]
                    )

                paired.append(
                    dict(
                        split=split,
                        seed=seed,
                        init=s,
                        back=back,
                        clean=difference(0),
                        disturbed=difference(1),
                        did=difference(1) - difference(0),
                    )
                )
    summary = []
    for (split, tag, noisy, back), rs in grouped.items():
        hits = [r["first_ms"] for r in rs if r["first_ms"]]
        summary.append(
            dict(
                split=split,
                tag=tag,
                noisy=noisy,
                back=back,
                n=len(rs),
                **{
                    k: np.mean([r[k] for r in rs])
                    for k in ["start_mm", "end_mm", "overshoot_mm"]
                },
                start_in=sum(r["start_mm"] <= 2 for r in rs),
                reduced=sum(r["end_mm"] < r["start_mm"] for r in rs),
                hits=len(hits),
                first_ms=np.median(hits) if hits else None,
                median_end=np.median([r["end_mm"] for r in rs]),
                **{
                    k: sum(r[k] for r in rs)
                    for k in ["recovered", "hold", "arrive", "placed"]
                },
            )
        )
    save(folder, "handoff_trials", all_rows)
    save(folder, "handoff", summary)
    save(folder, "paired", paired)
    return len(all_rows)


def learning(root, folder):
    scores, curve = [], []
    for tag in sorted({tag for tags in GROUPS.values() for tag in tags}):
        for s in INIT:
            p = root / "policies" / f"{tag}-{s}.json"
            row = read(p)
            check(
                row["name"] == tag
                and row["seed"] == s
                and row["sha256"] == checksum(p.with_suffix(".npz")),
                p,
            )
            points = row.pop("curve", [])
            row.pop("loss", None)
            if points:
                check(row["parity"] <= 3e-6, p)
                curve.extend(points)
            if tag in LONG:
                check(
                    [r["step"] for r in points] == [*range(2000, 43438, 2000), 43438], p
                )
                best = min(points, key=lambda r: r["six"])
                check(best["step"] == row["best"], p)
                row["best_six"] = best["six"]
                for step in (*STEPS, "best"):
                    with np.load(root / "snapshots" / f"{tag}-{s}-{step}.npz") as z:
                        check(
                            json.loads(str(z["spec"]))["step"]
                            == (row["best"] if step == "best" else step),
                            p,
                        )
                        if step == 43438:
                            with np.load(p.with_suffix(".npz")) as net:
                                for k in z.files:
                                    if k != "spec":
                                        np.testing.assert_array_equal(z[k], net[k])
            scores.append(row)
    save(folder, "offline", scores)
    save(folder, "learning", curve)
    return len(scores)


def report(root):
    folder = root / "metrics"
    folder.mkdir(exist_ok=True)
    choice = list(select(root))
    check(choice == read(root / "choice.json"), "selection")
    result = dict(
        choice=choice,
        scored=learning(root, folder),
        rollouts=evaluation(root, folder),
        handoffs=intervention(root, folder),
    )
    (folder / "audit.json").write_text(json.dumps(result))
    print(result)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
