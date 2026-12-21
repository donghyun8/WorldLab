"""Fixed Dual-17 first loop. No user-controlled script, path, training budget or test seed."""

import json
from dataclasses import asdict
from math import cos, sin

import numpy as np

from experiments.patch_gate import DUAL, NOMINAL, SPLIT
from sdk.layout import Patch
from sdk.policy_package import Registry, canonical, digest, require, validate

ARMS = {"M0": "v1", "M1": "general", "M2": "patch"}
AXES = ("retention", "extension")
PATCH_ID = "recovery_patch_01"


def positions(p):
    return [p[k] for k in ("radius_m", "yaw_rad", "goal_radius_m", "goal_yaw_rad")]


def patch_for(layout):
    p = layout.cfg["omx"]
    return Patch(p["radius_m"], -p["yaw_rad"])


def split(arm):
    return list(SPLIT["v1"]) + ([] if arm == "M0" else list(SPLIT[ARMS[arm]]))


def protocol(patch, discovery, *, check_layouts=True, bounds=None):
    from physics.omx import scene
    from robot_lab import workspace
    from sdk.domain_diff import sector_distance
    from sdk.manipulator import Manipulator

    require(
        len(discovery["pose"]) == 4 and np.isfinite(discovery["pose"]).all(),
        "invalid discovery",
    )
    require(discovery["model"] == DUAL, "requires Dual 17 v1.1.0")
    ids = [i for group in SPLIT.values() for i in group]
    require(
        len(set(ids)) == len(ids) and discovery["seed"] not in ids, "overlapping seeds"
    )
    inner, outer = bounds or workspace(Manipulator(scene()))
    r0, r1 = patch.sector()["radius_m"]
    a, b = patch.sector()["yaw_rad"]
    require(
        r0 * min(cos(a), cos(b)) >= inner and r1 <= outer and b < 0,
        "patch outside workspace",
    )
    r, y, g, t = discovery["pose"]
    require(
        sector_distance((r * cos(y), -r * sin(y)), patch.sector()) == 0,
        "patch must contain failure",
    )
    require(
        0.185 <= g <= 0.225 and 0.19 <= t <= 0.49, "first loop requires nominal goal"
    )
    require(
        r1 < 0.185 or r0 > 0.225 or b < -0.49 or a > -0.19, "patch overlaps nominal"
    )
    seen = set()
    for name, cohort in SPLIT.items() if check_layouts else ():
        profile = patch if name in ("pilot", "patch", "extension") else NOMINAL
        for seed in cohort:
            pose = positions(profile.sample(np.random.default_rng(seed))["omx"])
            key = tuple(round(v, 10) for v in pose)
            require(
                key not in seen
                and not np.allclose(pose, discovery["pose"], rtol=0, atol=1e-9),
                "duplicate layout",
            )
            seen.add(key)
    return {
        "patch": asdict(patch),
        "discovery": discovery,
        "split": {k: list(v) for k, v in SPLIT.items()},
        "init": 17,
        "updates": 4000,
    }


def summary(rows):
    counts = {}
    for arm in ARMS:
        counts[arm] = {}
        for axis in AXES:
            group = rows[arm][axis]
            require(
                [r["seed"] for r in group] == list(SPLIT[axis]),
                "missing or reordered evaluation",
            )
            require(
                all(
                    type(r["placed"]) is bool
                    and r["placed"] == (r["reason"] == "placed")
                    for r in group
                ),
                "invalid outcome",
            )
            counts[arm][axis] = sum(r["placed"] for r in group)
    return counts


def verify_loop(path):
    from sdk.episode_io import inventory
    from sdk.policy_package import regular

    require(regular(path) and all(regular(p) for p in path.rglob("*")), "linked run")
    raw = (path / "manifest.json").read_bytes()
    require(canonical(inventory(path)) == raw, "run integrity")
    plan = json.loads((path / "plan.json").read_bytes())
    require(
        plan
        == protocol(Patch(**plan["patch"]), plan["discovery"], check_layouts=False),
        "changed split",
    )
    report = json.loads((path / "report.json").read_bytes())
    require(report["counts"] == summary(report["rows"]), "evaluation mismatch")
    from experiments.patch_gate import check

    pilot = json.loads((path / "pilot/plan.json").read_bytes())
    require(
        pilot["model"] == plan["discovery"]["fingerprint"]
        and pilot["patch"] == plan["patch"]
        and pilot["seeds"] == plan["split"],
        "changed pilot",
    )
    evidence = check(
        [
            json.loads((path / "pilot" / f"{seed}.json").read_bytes())
            for seed in SPLIT["pilot"]
        ]
    )
    require(
        evidence == json.loads((path / "pilot/result.json").read_bytes())
        and evidence["passed"],
        "rejected pilot",
    )
    common = None
    registry = Registry(path)
    models = registry.scan()
    require(not registry.errors and len(models) == 3, "missing package")
    for arm in ARMS:
        pkg = models[f"package/{arm.lower()}-{path.name}/2.0.0"]
        docs, _ = validate(pkg.path)
        source = docs["provenance.json"]
        require(
            source["seeds"] == split(arm)
            and source["init"] == plan["init"]
            and source["steps"] == plan["updates"],
            "training split",
        )
        require(
            source["dataset_sha256"]
            == digest((path / "datasets" / (arm + ".json")).read_bytes()),
            "dataset mismatch",
        )
        index = json.loads((path / "datasets" / (arm + ".json")).read_bytes())
        regions = docs["training_envelope.json"]["regions"]
        require(
            index["arm"] == arm
            and index["train"] == source["seeds"]
            and index["split"] == plan["split"]
            and index["manifests"] == source["source_manifests"]
            and index["regions"] == regions
            and len(set(index["manifests"])) == len(split(arm)),
            "inconsistent dataset",
        )
        if common is None:
            common = index["manifests"]
        require(index["manifests"][: len(common)] == common, "inconsistent base")
        from sdk.policy_package import COVERAGE, STATS

        require(
            docs[STATS]["locked"][4]
            and docs[STATS]["observation.state"]["std"][4] == 1.0
            and docs[STATS]["action"]["std"][4] == 1.0,
            "joint 5",
        )
        for row in docs[COVERAGE]["samples"]:
            require(
                row["region"]
                == (PATCH_ID if row["seed"] in SPLIT["patch"] else "nominal"),
                "incorrect coverage region",
            )
        require(
            [r["id"] for r in regions]
            == (["nominal", PATCH_ID] if arm == "M2" else ["nominal"]),
            "bad regions",
        )
    return digest(raw)


def stored_scores(package):
    """Show scores for a CLI-completed M2 on later visits to the robot desk."""
    from sdk.policy_package import CHECKS, Package, regular

    if not isinstance(package, Package) or not package.path.parent.name.startswith(
        "m2-"
    ):
        return None
    path = package.path
    run = path.parents[2]
    if run.parent.name != "experiments" or path.parent.name != "m2-" + run.name:
        return None
    manifest = run / "manifest.json"
    report = run / "report.json"
    require(
        regular(run) and regular(manifest) and regular(report), "linked score source"
    )
    sums = json.loads(manifest.read_bytes())
    raw = report.read_bytes()
    require(
        sums["report.json"] == digest(raw)
        and sums[(path / CHECKS).relative_to(run).as_posix()] == package.fingerprint,
        "score source mismatch",
    )
    payload = json.loads(raw)
    counts = summary(payload["rows"])
    require(counts == payload["counts"], "score mismatch")
    return counts
