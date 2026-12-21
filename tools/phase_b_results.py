"""Verify the published batch, report paired shifts and stage-specific resource peaks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sdk.jobs import history
from sdk.policy_package import Registry, canonical, digest, require
from sdk.reinforcement import ARMS, AXES, SPLIT, verify_loop


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resources(events):
    stage = "verify"
    samples = {}
    attempt=0
    for event in events:
        if event["event"] == "STARTING":
            attempt+=1
            stage="verify"
        if event["event"] == "PROGRESS":
            words = event["message"].split()
            if words[0] in ("general", "patch"):
                stage = words[0] if words[1] != "committed" else "post-"+words[0]
            elif words[0] in ARMS and words[1] in ("cache", "ACT", *AXES):
                stage = " ".join(words[:2])
            elif words[0] == "Verifying":
                stage = "integrity"
        elif event["event"] == "VRAM":
            samples.setdefault(f"{attempt} {stage}", []).append(event)
    return [
        dict(
            stage=key,
            seconds=round((v[-1]["time_ns"] - v[0]["time_ns"]) / 1e9, 2),
            samples=len(v),
            free_min_GiB=round(min(s["ram_available"] for s in v) / 2**30, 3),
            rss_max_GiB=round(max(s["worker_rss"] or 0 for s in v) / 2**30, 3),
            board_max_MiB=max(s["used_mib"] for s in v),
            worker_GPU_max_MiB=round(
                max(s["worker_python_bytes"] or 0 for s in v) / 2**20, 1
            ),
        )
        for key, v in samples.items()
    ]


def compare(rows):
    counts = []
    pairs = []
    for axis in AXES:
        for arm in ARMS:
            group = rows[arm][axis]
            xy = [r["xy_mm"] for r in group]
            counts.append(
                dict(
                    model=arm,
                    axis=axis,
                    n=len(xy),
                    **{
                        k: sum(r[k] for r in group)
                        for k in ("grasp", "hold", "arrive", "settled_400ms", "placed")
                    },
                    xy_mean_mm=round(float(np.mean(xy)), 3),
                    xy_median_mm=round(float(np.median(xy)), 3),
                    xy_p95_mm=round(float(np.percentile(xy, 95)), 3),
                )
            )
        for new, old in (("M2", "M1"), ("M2", "M0"), ("M1", "M0")):
            a, b = rows[new][axis], rows[old][axis]
            diffs = np.array(
                [int(x["placed"]) - int(y["placed"]) for x, y in zip(a, b, strict=True)]
            )
            rng = np.random.default_rng(17)
            lo, hi = np.percentile(
                rng.choice(diffs, (20000, len(diffs))).mean(axis=1) * 100, [2.5, 97.5]
            )
            pairs.append(
                dict(
                    axis=axis,
                    new=new,
                    reference=old,
                    gains=int((diffs > 0).sum()),
                    losses=int((diffs < 0).sum()),
                    unchanged=int((diffs == 0).sum()),
                    delta_pp=round(float(diffs.mean() * 100), 1),
                    bootstrap_lo_pp=round(lo, 1),
                    bootstrap_hi_pp=round(hi, 1),
                )
            )
    return counts, pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run = args.run
    require(len(run) == 32 and run.isalnum(), "invalid job")
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    registry = Registry()
    space = registry.root.parent
    root = space / "experiments" / run
    events = history(space / "jobs" / run)
    require(events[-1]["event"] == "SUCCEEDED", "job not published")
    fp = verify_loop(root)
    require(
        fp
        == next(
            r["fingerprint"] for r in reversed(events) if r["event"] == "COMMITTING"
        ),
        "run changed",
    )
    models = registry.scan()
    rows = json.loads((root / "report.json").read_bytes())["rows"]
    lines = []
    for arm in ARMS:
        model = models[f"package/{arm.lower()}-{run}/2.0.0"]
        receipt = json.loads((root / "commits" / (arm + ".json")).read_bytes())
        require(receipt["fingerprint"] == model.fingerprint, "package mismatch")
        for axis in AXES:
            for seed, row in zip(SPLIT[axis], rows[arm][axis], strict=True):
                packet = json.loads(
                    (root / "eval" / arm / axis / f"{seed}.json").read_bytes()
                )
                require(
                    packet["tag"]
                    == dict(
                        model=arm, axis=axis, seed=seed, fingerprint=model.fingerprint
                    )
                    and packet["result"] == row
                    and packet["digest"] == digest(canonical(row))
                    and row["seed"] == seed
                    and row["hold"] == (row["max_hold_ms"] >= 1000)
                    and row["settled_400ms"] == (row["rest_ms"] >= 400)
                    and np.isfinite(row["xy_mm"])
                    and row["xy_mm"] >= 0
                    and (
                        not row["placed"]
                        or all(
                            row[k] for k in ("grasp", "hold", "arrive", "settled_400ms")
                        )
                        and row["xy_mm"] <= 15
                    ),
                    "inconsistent trial",
                )
                lines.append(dict(model=arm, axis=axis, **row))
    require(
        len(lines) == 300
        and (root / "evaluation.jsonl").read_bytes() == b"".join(map(canonical, lines)),
        "trial count",
    )
    counts, pairs = compare(rows)
    table(out / "trials.csv", lines)
    table(out / "stages.csv", counts)
    table(out / "paired.csv", pairs)
    table(out / "resources.csv", resources(events))
    print(
        "Verified",
        run,
        fp,
        len(lines),
        "trials",
        (events[-1]["time_ns"] - events[0]["time_ns"]) / 1e9,
        "seconds",
    )


if __name__ == "__main__":
    main()
