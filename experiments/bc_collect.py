"""Create audited state-only demonstrations. Test seeds are never recorded here."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

TRAIN = tuple(range(1000, 1040))
VALID = tuple(range(2000, 2008))
TEST = tuple(range(3000, 3030))
FIXED = 4000
DISTURB_M = 0.005


def jobs():
    yield "fixed", FIXED
    for seed in TRAIN:
        yield "clean", seed
        if seed % 2:
            yield "recovery", seed
    for seed in VALID:
        yield "val", seed


def collect_one(args):
    from sdk.episodes import record
    from sdk.pick import Reset

    root, kind, seed = args
    profile = (
        Reset(independent=True)
        if kind == "fixed"
        else Reset(**json.loads((root / "screen/selected.json").read_bytes()))
    )
    folder = root / "episodes" / kind / str(seed)
    stored = list(folder.glob("*/episode"))
    if stored:
        from sdk.episodes import audit

        (path,) = stored
        audit(path)
    else:
        path = record(
            folder,
            seed=seed,
            profile=profile,
            camera=None,
            perturb_m=DISTURB_M if kind == "recovery" else 0.0,
        )
    m = json.loads((path / "episode.json").read_bytes())
    if (
        m["profile"] != vars(profile)
        or m["seed"] != seed
        or m["camera"]
        or m["reason"] != "placed"
        or m["perturb_m"] != (DISTURB_M if kind == "recovery" else 0.0)
    ):
        raise ValueError((kind, seed, m["reason"]))
    return dict(kind=kind, seed=seed, steps=m["steps"], path=path.relative_to(root).as_posix())


def split(rows):
    if sorted((r["kind"], r["seed"]) for r in rows) != sorted(jobs()):
        raise ValueError("missing, duplicate or leaking seed")
    groups = {k: [r for r in rows if r["kind"] == k] for k in ("fixed", "clean", "recovery", "val")}
    groups["mixed"] = sorted(
        [r for r in groups["clean"] if r["seed"] % 2 == 0] + groups["recovery"], key=lambda r: r["seed"]
    )
    # Preserve successful terminal transitions in the archives. Match the number of
    # training windows exactly per layout even when settling takes an extra tick.
    for group in groups.values():
        group.sort(key=lambda r: r["seed"])
    for c, m in zip(groups["clean"], groups["mixed"], strict=True):
        if c["seed"] != m["seed"]:
            raise ValueError("unpaired recovery")
        c["train_steps"] = m["train_steps"] = min(c["steps"], m["steps"])
    return groups


def index(root):
    from sdk.episode_io import read_episode

    rows = []
    ids = set()
    for kind, i in jobs():
        (path,) = (root / "episodes" / kind / str(i)).glob("*/episode")
        m, _, s = read_episode(path, contacts=False)
        if (
            m["episode_id"] in ids
            or m["seed"] != i
            or m["reason"] != "placed"
            or m["camera"]
            or m["source"] != "expert"
            or m["chunk"]
            or m["perturb_m"] != (DISTURB_M if kind == "recovery" else 0.0)
        ):
            raise ValueError("invalid demonstration")
        ids.add(m["episode_id"])
        rows.append(dict(kind=kind, seed=i, steps=len(s), path=path.relative_to(root).as_posix()))
    split(rows)
    (root / "index.json").write_text(json.dumps(rows, indent=2))
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1])
    with ProcessPoolExecutor(4) as pool:
        rows = []
        for row in pool.map(collect_one, [(root, k, i) for k, i in jobs()]):
            rows.append(row)
            print(len(rows), row, flush=True)
    split(rows)
    (root / "index.json").write_text(json.dumps(rows, indent=2))
