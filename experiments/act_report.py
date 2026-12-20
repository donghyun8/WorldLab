"""Rebuild P1-E statistics from sealed checkpoints and paired MuJoCo rollout traces."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from experiments.act_eval import FINAL, MODES, summarize
from experiments.act_state import VARIANTS, H
from experiments.d2 import INIT
from experiments.d3 import TEST, VAL
from experiments.paired_visibility import report
from sdk.episode_io import checksum


def read(path):
    return json.loads(path.read_bytes())


def write(folder, stem, rows):
    with (folder / f"{stem}.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(test, key):
    if not test:
        raise ValueError(key)


def audit(root):
    folder = root / "metrics"
    folder.mkdir(exist_ok=True)
    selection = read(root / "selection.json")
    check(selection["profile"] == checksum(root / "profile.json"), "changed profile")
    hashes = {
        p.name: checksum(p)
        for p in (root / "models").glob("*")
        if p.suffix in (".npz", ".pt")
    }
    runs = []
    for name, (n, hold) in VARIANTS.items():
        for s in INIT:
            key = f"{name}-{s}"
            r = read(root / "models" / f"{key}.json")
            check(
                r["sha256"] == hashes[key + ".pt"]
                and r["init"] == s
                and r["name"] == name,
                key,
            )
            check(
                r["hold"] == hold and r["tail_positions"] == n * H * (H - 1) // 2, key
            )
            check(
                len(set(r["seeds"])) == n and set(r["seeds"]) <= set(range(1000, 1400)),
                key,
            )
            stats = r["normalization"]["stats"]
            for field, axis in (
                ("observation.state", 4),
                ("observation.state", 11),
                ("action", 4),
            ):
                check(stats[field]["std"][axis] == 1.0, (key, field, axis))
            check(r["normalization"]["locked"][4], key)
            check(r["curve"][-1]["step"] == 4000, key)
            runs.extend(r["curve"])
    write(folder, "learning", runs)
    totals = []
    combined = []
    decisions = []
    for split, seeds in (("val", VAL), ("test", TEST), ("new", FINAL)):
        records = []
        for seed in seeds:
            groups = (
                [f"{tag}_{s}" for tag in VARIANTS for s in INIT]
                if split == "val"
                else ["paired"]
            )
            ref = None
            for key in groups:
                base = root / split / f"{key}-{seed}"
                r = read(base.with_suffix(".json"))
                p = base.with_suffix(".npz")
                check(checksum(p) == r["trace"], base)
                check(len(r["weights"]) == len(r["rows"]), base)
                if split != "val":
                    check(r["weights"] == selection["weights"], base)
                with np.load(p) as z:
                    if ref is None:
                        ref = z["ref"]
                    np.testing.assert_array_equal(ref, z["ref"])
                    for row, (tag, file, mode, s, h) in zip(
                        r["rows"], r["weights"], strict=True
                    ):
                        check(
                            hashes[file] == h
                            and (row["name"], row["mode"], row["init"], row["seed"])
                            == (tag, mode, s, seed),
                            base,
                        )
                        if split == "val":
                            check(key == f"{tag}_{s}" and mode in MODES, base)
                        pref = f"{tag}_{mode}_{s}_"
                        n = row["steps"]
                        for col, dim in (
                            ("q", 7),
                            ("dq", 7),
                            ("commands", 6),
                            ("clip", 6),
                            ("xyz", 3),
                            ("tcp", 3),
                        ):
                            a = z[pref + col]
                            check(a.shape == (n, dim) and np.isfinite(a).all(), base)
                        m = min(n, len(ref))
                        ind = np.flatnonzero(
                            np.linalg.norm(z[pref + "tcp"][:m] - ref[:m], axis=1) > 0.01
                        )
                        check(
                            row["first_cm_ms"]
                            == ((ind[0] + 1) * 50 if len(ind) else None),
                            base,
                        )
                        check(row["placed"] == (row["reason"] == "placed"), base)
                        if row["placed"]:
                            check(
                                row["arrive"] and row["hold"] and row["rest_ms"] >= 400,
                                base,
                            )
                        records.append(row)
        if split == "val":
            # Match evaluation's deterministic accumulation order, including Float64 XY means.
            records.sort(
                key=lambda r: (
                    list(VARIANTS).index(r["name"]),
                    INIT.index(r["init"]),
                    r["seed"],
                    MODES.index(r["mode"]),
                )
            )
        summary = summarize(records)
        check(all(r["n"] == len(seeds) * len(INIT) for r in summary), split)
        if split == "val":
            check(
                len(summary) == len(VARIANTS) * len(MODES)
                and selection["validation"] == summary,
                split,
            )
            pick = min(
                summary,
                key=lambda r: (
                    -r["placed"],
                    -r["arrive"],
                    r["xy"],
                    r["name"],
                    r["mode"],
                ),
            )
            check(selection["choice"] == pick, "model choice")
        else:
            check(read(root / f"{split}.json") == summary and len(summary) == 2, split)
            result = {(r["seed"], r["init"], r["name"]): r for r in records}
            delta = []
            for seed in seeds:
                for s in INIT:
                    a, b = [result[seed, s, name] for name in (pick["name"], "C24")]
                    delta.append(int(a["placed"]) - int(b["placed"]))
            d = np.array(delta).reshape(len(seeds), len(INIT))
            # Resample whole matched layouts, keeping the three fixed initializations together.
            rng = np.random.default_rng(20261219)
            boot = (
                d.mean(1)[rng.integers(len(seeds), size=(10000, len(seeds)))].mean(1)
                * 100
            )
            decisions.append(
                dict(
                    split=split,
                    delta_pp=d.mean() * 100,
                    ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                    wins=int((d == 1).sum()),
                    losses=int((d == -1).sum()),
                    ties=int((d == 0).sum()),
                )
            )
        totals.extend(dict(split=split, **r) for r in summary)
        combined.extend(dict(split=split, **r) for r in records)
    write(folder, "trials", combined)
    write(folder, "scores", totals)
    write(folder, "paired", decisions)
    vis = []
    for seed in TEST:
        group = read(root / "visibility" / f"{seed}.json")
        check(len(group) % 2 == 0, seed)
        for i in range(0, len(group), 2):
            a, b = group[i : i + 2]
            check(
                a["step"] == b["step"] == i // 2
                and a["worker"] == b["worker"]
                and a["seed"] == b["seed"] == seed,
                seed,
            )
            check(
                a["camera"] == "wrist"
                and b["camera"] == "preview"
                and a["request"] == b["request"] == str(i // 2 + 1),
                seed,
            )
        vis += group
    check(read(root / "visibility.json") == report(vis), "pixel aggregate")
    write(folder, "pixels", report(vis))
    matches = [r["placed"] for r in totals if r["mode"] != "S0" and r["split"] != "val"]
    data = dict(
        selected=pick,
        attempts=len(combined),
        views=len(vis),
        exceeds_reference=min(matches) > 104,
        target_90=min(matches) >= 135,
        cohorts=decisions,
    )
    (folder / "audit.json").write_text(json.dumps(data, indent=2))
    print(data)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
