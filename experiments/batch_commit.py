"""Same-volume, durable checkpoints inside a single private experiment registry."""

import json
import os
from uuid import uuid4

from sdk.policy_package import canonical, digest, require


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".partial")
    with temp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def commit(path, data):
    raw = canonical(data)
    if path.exists():
        require(path.read_bytes() == raw, f"commit mismatch {path.name}")
    else:
        atomic(path, raw)


def discard_partial(root, path):
    if path.exists():
        orphan = root.parent / ("incomplete-" + uuid4().hex)
        path.rename(orphan)


def evaluate(root, arm, axis, package, seeds, profile, rollout, report):
    group = []
    engine = None
    try:
        for i, seed in enumerate(seeds, 1):
            path = root / "eval" / arm / axis / f"{seed}.json"
            tag = dict(model=arm, axis=axis, seed=seed, fingerprint=package.fingerprint)
            if path.is_file():
                data = json.loads(path.read_bytes())
                require(
                    data["tag"] == tag
                    and data["digest"] == digest(canonical(data["result"])),
                    "evaluation integrity",
                )
                result = data["result"]
            else:
                if engine is None:
                    engine = package.load()
                report(f"{arm} {axis} {i}/{len(seeds)}")
                result, _ = rollout(profile, seed, engine)
                commit(
                    path, dict(tag=tag, result=result, digest=digest(canonical(result)))
                )
            require(
                result["seed"] == seed
                and result["placed"] == (result["reason"] == "placed")
                and result["settled_400ms"] == (result["rest_ms"] >= 400)
                and result["hold"] == (result["max_hold_ms"] >= 1000)
                and (
                    not result["placed"]
                    or all(
                        result[x] for x in ("grasp", "hold", "arrive", "settled_400ms")
                    )
                ),
                "phase inconsistency",
            )
            group.append(result)
    finally:
        if engine is not None:
            engine.unload()
    return group
