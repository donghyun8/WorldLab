"""Audit paired D.2 trials and write scalar and per-initialization tables (no fitting)."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.d2 import DISTURB, INIT, MODES, TEST
from experiments.d2_eval import key, select, summarize, variants
from sdk.episode_io import checksum


def csv_out(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def audit(root, split):
    folder = root / split
    freeze = json.loads((folder / "freeze.json").read_bytes())
    if split == "test" and freeze["seeds"] != list(TEST):
        raise ValueError("wrong layouts")
    for name, h in freeze["hashes"].items():
        path = root / name if name == "profile.json" else root / "policies" / name
        if checksum(path) != h:
            raise ValueError("hash mismatch")
    methods = ["expert"] + [key(*v) for v in variants(split)]
    rows = []
    for seed in freeze["seeds"]:
        prefix = {}
        for noisy in [False] if split == "fixed" else [False, True]:
            base = folder / f"{seed}-{int(noisy)}"
            records = json.loads(base.with_suffix(".json").read_bytes())
            if [r["name"] for r in records] != methods:
                raise ValueError("incomplete treatment set")
            with np.load(base.with_suffix(".npz"), allow_pickle=False) as arrays:
                for r in records:
                    if (r["seed"], r["noisy"]) != (seed, noisy) or r["placed"] != (
                        r["reason"] == "placed"
                    ):
                        raise ValueError("trial metadata mismatch")
                    name = r["name"]
                    for var, width in (
                        ("commands", 6),
                        ("q", 7),
                        ("xyz", 3),
                        ("dq", 7),
                        ("tcp", 3),
                        ("clip", 6),
                    ):
                        tag = name + "_" + var
                        a = arrays[tag]
                        if a.shape != (r["steps"], width) or not np.isfinite(a).all():
                            raise ValueError("invalid trajectory")
                        if not noisy:
                            prefix[tag] = a[:DISTURB].copy()
                        else:
                            np.testing.assert_array_equal(a[:DISTURB], prefix[tag])
                        if var == "clip" and np.count_nonzero(a[:, 5]) != sum(r["grip_clips"].values()):
                            raise ValueError("incorrect clip count")
                    if r["placed"] and not (r["arrive"] and r["hold"] and r["rest_ms"] >= 400):
                        raise ValueError("invalid success")
                    if name != "expert":
                        period = 1 if r["mode"] == "TE" else int(r["mode"])
                        if r["calls"] != (r["steps"] + period - 1) // period:
                            raise ValueError("replan count")
            rows.extend(records)
    if summarize(rows) != json.loads((folder / "summary.json").read_bytes()):
        raise ValueError("summary mismatch")
    print(split, len(rows), "verified")
    return rows


def report(root):
    fixed = audit(root, "fixed")
    val = audit(root, "val")
    test = audit(root, "test")
    if select(val) != json.loads((root / "test/freeze.json").read_bytes())["choice"]:
        raise ValueError("selection mismatch")
    csv_out(root / "fixed.csv", summarize(fixed))
    for stage, rows in (("val", val), ("test", test)):
        csv_out(root / f"{stage}-seeds.csv", summarize(rows))
    trials = {(r["name"], r["seed"], r["noisy"]): r for r in test}
    summary = []
    for run, mode in dict.fromkeys((r, m) for r, i, m in variants("test")):
        for noisy in (False, True):
            groups = [[trials[key(run, i, mode), s, noisy] for s in TEST] for i in INIT]
            rows = [row for group in groups for row in group]
            counts = sum((Counter(r["grip_clips"]) for r in rows), Counter())
            row = {"run": run, "mode": mode, "noisy": noisy, "n": len(rows)}
            for i, g in zip(INIT, groups):
                row[f"success_{i}"] = sum(a["placed"] for a in g)
            for k in ("grasp", "hold", "arrive", "placed", "early", "calls", "steps", "clips"):
                row[k] = sum(int(r[k]) for r in rows)
            for k in ("xy_mm", "q_rmse", "peak_mm", "correction_mse", "first_cm_ms", "infer_ms"):
                v = [r[k] for r in rows if r[k] is not None]
                row[k] = float(np.mean(v)) if v else None
            row["first_cm_n"] = sum(r["first_cm_ms"] is not None for r in rows)
            row["before_disturbance"] = sum(
                r["first_cm_ms"] is not None and r["first_cm_ms"] <= DISTURB * 50 for r in rows
            )
            for phase in ("open", "closing", "closed", "release", "past_expert"):
                row["clip_" + phase] = counts[phase]
            summary.append(row)
    csv_out(root / "comparison.csv", summary)
    pairs = []
    for left, right, mode in [
        ("C", "M", "1"),
        ("C", "M", "4"),
        ("C8", "M8", "1"),
        ("M", "M8", "1"),
        ("E3", "E3-Q", "1"),
        ("C24", "C", "24"),
    ]:
        for noisy in (False, True):
            counts = Counter()
            for i in INIT:
                for s in TEST:
                    counts[
                        tuple(trials[key(run, i, mode), s, noisy]["placed"] for run in (left, right))
                    ] += 1
            pairs.append(
                {
                    "left": left,
                    "right": right,
                    "mode": mode,
                    "noisy": noisy,
                    "both": counts[True, True],
                    "lost": counts[True, False],
                    "gained": counts[False, True],
                    "neither": counts[False, False],
                }
            )
    csv_out(root / "pairs.csv", pairs)
    offline = []
    for run in MODES:
        a = [json.loads((root / "policies" / f"{run}-{i}.json").read_bytes()) for i in INIT]
        row = {"run": run}
        for k in ["train_mse", "val_mse", "recovery_first_mse", "recovery_observable_mse"]:
            row[k] = float(np.mean([r[k] for r in a])) if k in a[0] else None
        offline.append(row)
    csv_out(root / "losses.csv", offline)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
