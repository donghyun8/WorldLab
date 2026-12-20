"""Audit cached P1-E.2 trials before summarizing. No retraining or test-based selection."""

import csv
import json
import sys
from itertools import groupby
from pathlib import Path

import numpy as np

from experiments.d2 import INIT
from experiments.d3 import VAL
from experiments.e2_color import AUDIT_SEEDS, COLORS
from experiments.e2_control import weights
from experiments.e2_eval import COLUMNS, check, key, schedule
from experiments.e2_state import FINAL
from sdk.episode_io import checksum

EVENTS = ("grasp", "lift50", "hold", "arrive", "open_after_arrival", "first_rest")
STAGES = ("grasp", "hold", "arrive", "placed")
FIELDS = (
    "group",
    "view",
    "init",
    "mode",
    "seed",
    *STAGES,
    "steps",
    "reason",
    "xy_mm",
    "calls",
    "rest_ms",
)
TIMES = ("ipc_ms", "inference_ms", "physics_ms", "work_ms", "deadline_ms")


def write(folder, name, rows, fields=None):
    with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def percentiles(x):
    return [float(x.mean()), *np.percentile(x, [95, 99]).tolist(), float(x.max())]


def trial_metrics(r, arrays):
    n = r["steps"]
    t = arrays["timings"]
    if (
        t.shape != (n, len(COLUMNS))
        or arrays["commands"].shape != (n, 6)
        or arrays["xyz"].shape != (n, 3)
        or arrays["q"].shape != (n, 7)
        or not all(np.isfinite(v).all() for v in arrays.values())
        or r["placed"] != (r["rest_ms"] >= 400)
        or r["rest_ms"] != arrays["rest"][-1]
        or t[:, -1].sum() != r["calls"]
        or n > 160
    ):
        raise ValueError("invalid trial arrays")
    np.testing.assert_allclose(t[:, :3].sum(axis=1), t[:, 3], rtol=0, atol=1e-6)
    np.testing.assert_allclose(t[:, 3] + t[:, 4], t[:, 5], rtol=0, atol=1e-6)
    return t


def state_rows(base, root):
    result = []
    for seed in (*VAL, *FINAL):
        path = root / "state" / str(seed)
        record = json.loads(path.with_suffix(".json").read_bytes())
        archive = path.with_suffix(".npz")
        if record["trace"] != checksum(archive) or len(record["rows"]) != 6:
            raise ValueError("missing state trial")
        seen = set()
        with np.load(archive) as arr:
            for r in record["rows"]:
                init, view = r["init"], r["mode"]
                tag = f"{view}_{init}"
                if (
                    tag in seen
                    or seed != r["seed"]
                    or view not in ("world", "tcp")
                    or init not in INIT
                ):
                    raise ValueError("state tag")
                seen.add(tag)
                pt = (
                    base / "models" / f"hold150-{init}.pt"
                    if view == "world"
                    else root / f"tcp-{init}.pt"
                )
                if (
                    r["sha"] != checksum(pt)
                    or not np.isfinite(arr[tag + "_commands"]).all()
                    or arr[tag + "_commands"].shape != (r["steps"], 6)
                ):
                    raise ValueError("state mismatch")
                result.append(
                    dict(
                        r,
                        group="val" if seed in VAL else "test",
                        view=view,
                        mode="te01",
                    )
                )
    return result


def summarize(rows):
    out = []
    for group in ("val", "test", "time", "pace", "warm", "blue", "gray"):
        for view, mode in sorted(
            {(r["view"], r["mode"]) for r in rows if r["group"] == group}
        ):
            sub = [
                r
                for r in rows
                if (r["group"], r["view"], r["mode"]) == (group, view, mode)
            ]
            ids = sorted({r["init"] for r in sub})
            rates = [
                np.mean([r["placed"] for r in sub if r["init"] == i]) * 100 for i in ids
            ]
            out.append(
                dict(
                    group=group,
                    view=view,
                    mode=mode,
                    n=len(sub),
                    **{k: sum(r[k] for r in sub) for k in STAGES},
                    pct=np.mean(rates),
                    init_sd_pp=np.std(rates) if len(ids) > 1 else None,
                    init_pct=dict(zip(ids, rates)),
                    xy_mm=np.mean([r["xy_mm"] for r in sub]),
                    calls=sum(r["calls"] for r in sub),
                    steps=sum(r["steps"] for r in sub),
                )
            )
    return out


def main(base, root):
    folder = root / "metrics"
    folder.mkdir(exist_ok=True)
    rows = state_rows(base, root)
    colors = []
    for seed in AUDIT_SEEDS:
        samples = json.loads((root / "colors" / f"{seed}.json").read_bytes())
        groups = {}
        for sample in samples:
            pair = sample["step"], sample["camera"]
            matched = groups.setdefault(pair, {})
            color = sample["color"]
            if (
                sample["seed"] != seed
                or color in matched
                or not 0 <= sample["mean_y"] <= 1
            ):
                raise ValueError("invalid material record")
            matched[color] = sample["pixels"]
        if not groups or any(
            set(g) != set(COLORS) or len(set(g.values())) != 1 or min(g.values()) <= 0
            for g in groups.values()
        ):
            raise ValueError("unpaired material record")
        colors.extend(samples)
    write(folder, "colors", colors)
    outliers = []
    latencies = []
    milestones = []
    models = {(v, i): weights(base, root, v, i)[1] for v, i, _ in schedule("test")[1]}
    for group in ("time", "pace", "warm", "val", "test", "blue", "gray"):
        seeds, specs = schedule(group)
        for spec in specs:
            times = []
            longest = 0
            for seed in seeds:
                r = check(root, group, spec, seed, models[spec[:2]])
                rows.append(r)
                with np.load(root / group / (key(*spec, seed) + ".npz")) as trace:
                    t = trial_metrics(r, trace)
                    if (group == "time" and spec[2] == "te01") or (
                        group in ("pace", "warm", "val")
                        and spec == ("dual", 17, "te01")
                    ):
                        with np.load(base / "vision" / f"{seed}.npz") as old:
                            for k in ("q", "xyz", "commands"):
                                np.testing.assert_array_equal(trace[k], old[k])
                times.append(t)
                misses = t[:, 5] > 50
                longest = max(
                    longest,
                    max((len(list(v)) for k, v in groupby(misses) if k), default=0),
                )
                identity = {
                    "group": group,
                    "view": spec[0],
                    "init": spec[1],
                    "mode": spec[2],
                    "seed": seed,
                }
                milestones.append(
                    dict(identity, **{k: r["events"].get(k) for k in EVENTS})
                )
                for j in np.flatnonzero(misses):
                    outliers.append(dict(identity, index=j, **dict(zip(COLUMNS, t[j]))))
            for phase, data in (
                ("all", np.concatenate(times)),
                ("after_first", np.concatenate([t[1:] for t in times])),
            ):
                latencies.append(
                    dict(
                        group=group,
                        view=spec[0],
                        init=spec[1],
                        mode=spec[2],
                        phase=phase,
                        n=len(data),
                        misses=int((data[:, 5] > 50).sum()),
                        work_over=int((data[:, 3] > 50).sum()),
                        longest_miss_run=longest if phase == "all" else None,
                        **{
                            f"{name}_{key}": v
                            for name in TIMES
                            for key, v in zip(
                                ("mean", "p95", "p99", "max"),
                                percentiles(data[:, COLUMNS.index(name)]),
                            )
                        },
                    )
                )
    write(folder, "trials", [{k: r[k] for k in FIELDS} for r in rows])
    write(
        folder,
        "outliers",
        outliers,
        ["group", "view", "init", "mode", "seed", "index", *COLUMNS],
    )
    write(folder, "milestones", milestones)
    write(folder, "latency", latencies)
    summary = summarize(rows)
    write(
        folder,
        "results",
        [dict(s, init_pct=json.dumps(s["init_pct"])) for s in summary],
    )
    comparisons = {}
    for row in rows:
        group, view, init, seed = (row[k] for k in ("group", "view", "init", "seed"))
        if group == "test":
            comparisons.setdefault(view, {})[init, seed] = row["placed"]
            if view == "dual" and init == 17:
                comparisons.setdefault("yellow", {})[seed] = row["placed"]
        elif group in ("blue", "gray"):
            comparisons.setdefault(group, {})[seed] = row["placed"]
    pairs = []
    for left, right in (
        ("dual", "wrist"),
        ("dual", "fixed"),
        ("world", "tcp"),
        ("yellow", "blue"),
        ("yellow", "gray"),
    ):
        a, b = comparisons[left], comparisons[right]
        if a.keys() != b.keys() or len(a) != len(FINAL) * (
            1 if left == "yellow" else len(INIT)
        ):
            raise ValueError("missing paired condition")
        pairs.append(
            {
                "left": left,
                "right": right,
                "both": sum(a[k] and b[k] for k in a),
                "left_only": sum(a[k] and not b[k] for k in a),
                "right_only": sum(b[k] and not a[k] for k in a),
                "neither": sum(not a[k] and not b[k] for k in a),
            }
        )
    write(folder, "paired", pairs)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
