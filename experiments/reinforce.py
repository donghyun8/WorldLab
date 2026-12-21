"""First Dual ACT comparison. Staging stays private until all three models are scored."""

import gc
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.batch_commit import atomic, commit, discard_partial, evaluate
from experiments.patch_gate import DUAL, NOMINAL, SPLIT, pilot, rollout
from experiments.vision_act import (
    Inputs,
    cache_maps,
    dataset,
    fit_views,
    policy,
    statistics,
)
from sdk.episode_io import checksum, inventory
from sdk.episodes import record
from sdk.layout import Patch
from sdk.policy_package import (
    COVERAGE,
    STATS,
    Registry,
    canonical,
    contract_spec,
    digest,
    policy_spec,
    require,
    validate,
)
from sdk.reinforcement import ARMS, AXES, PATCH_ID, positions, protocol, split, summary
from sdk.rgb_pair_io import PAIR
from tools.migrate_act import environment, publish


def cohort(root, name, profile, report):
    folder = root / "datasets" / name
    from experiments.vision_collect import episodes, verify
    from sdk.episode_io import read_episode

    folder.mkdir(parents=True, exist_ok=True)
    commit(folder / "profile.json", asdict(profile))
    for d in (folder / "rgb").glob("*"):
        if not (d / "episode").is_dir():
            discard_partial(root, d)
        else:
            discard_partial(root, d / "owner.pid")
    done = {}
    for path, data in episodes(folder):
        seed = verify(asdict(profile), data)
        require(seed in SPLIT[name] and seed not in done, "unknown or repeated episode")
        done[seed] = checksum(path / "manifest.json")
    receipt = folder / "committed.json"
    if receipt.exists():
        require(set(done) == set(SPLIT[name]), "missing committed episode")
    for i, seed in enumerate(SPLIT[name], 1):
        if seed in done:
            continue

        def progress(t, i=i):
            if t % 40 == 0:
                report(f"{name} {i}/{len(SPLIT[name])} · {t}")

        path = record(
            folder / "rgb", seed=seed, profile=profile, camera=PAIR, progress=progress
        )
        require(
            verify(asdict(profile), read_episode(path, contacts=False)) == seed,
            "capture mismatch",
        )
        done[seed] = checksum(path / "manifest.json")
    commit(receipt, [dict(seed=s, sha256=done[s]) for s in SPLIT[name]])
    report(f"{name} committed", episodes=len(done), fingerprint=checksum(receipt))
    return folder


def build_index(paths, arm, nominal, patch, expected):
    from physics.omx import target
    from sdk.domain_diff import recorded_pairs

    env = deepcopy(nominal)
    region = env["regions"][0]
    if arm == "M2":
        extra = deepcopy(region)
        extra["id"] = PATCH_ID
        extra["block"].update(patch.sector())
        env["regions"].append(extra)
    demos = []
    hashes = []
    for seed, path in zip(split(arm), paths, strict=True):
        info = json.loads((path / "episode.json").read_bytes())
        cfg = info["scene"]
        p = cfg["omx"]
        block = next(o for o in cfg["objects"] if o["id"] == "block")
        is_new = seed in SPLIT["patch"]
        spec = patch if is_new else NOMINAL
        require(
            info["seed"] == seed
            and info["profile"] == asdict(spec)
            and info["reason"] == "placed"
            and info["tag"]["render_profile_id"] == region["lighting"]["profile"]
            and block["mass_kg"] == region["block"]["mass_kg"]
            and block["color"] == region["block"]["color"]
            and cfg["contact_policy"]["id"] == region["contact_policy"]
            and recorded_pairs(cfg) == region["pair_friction"],
            "source conditions changed",
        )
        ref = spec.sample(np.random.default_rng(seed))
        require(positions(ref["omx"]) == positions(p), "layout/seed mismatch")
        origin = target(dict(p, radius_m=0), False, 0)[:2]
        demos.append(
            {
                "seed": seed,
                "region": PATCH_ID if is_new else "nominal",
                "block": (block["position_m"][:2] - origin).tolist(),
                "goal": (info["goal_m"][:2] - origin).tolist(),
            }
        )
        hashes.append(checksum(path / "manifest.json"))
    require(
        hashes[: len(expected)] == expected and len(set(hashes)) == len(paths),
        "changed or repeated demonstration",
    )
    return (
        env,
        {
            "schema_version": "1.0",
            "reference_frame": env["reference_frame"],
            "samples": demos,
        },
        hashes,
    )


def fit_arm(root, arm, base, extra, source, patch, plan, report):
    from time import perf_counter

    start = perf_counter()
    paths, x, a = base
    if arm != "M0":
        added, xx, aa = extra
        paths = (*paths, *added)
        x = np.concatenate([x, xx])
        a = np.concatenate([a, aa])
    ids = split(arm)
    require(len(paths) == len(ids), "train size")
    stats = statistics(x, a)
    env, coverage, hashes = build_index(
        paths,
        arm,
        source["training_envelope.json"],
        patch,
        source["provenance.json"]["source_manifests"],
    )
    index = canonical(
        {
            "base": source["policy.json"]["id"],
            "arm": arm,
            "train": ids,
            "manifests": hashes,
            "regions": env["regions"],
            "split": plan["split"],
        }
    )
    (root / "datasets" / (arm + ".json")).write_bytes(index)
    folder = root.parent / (root.name + "-" + arm)
    discard_partial(root, folder)
    folder.mkdir()
    (folder / "profile.json").write_bytes(index)
    init = plan["init"]
    torch.manual_seed(init)
    torch.cuda.reset_peak_memory_stats()
    net = policy("cuda", True)
    import os
    from tempfile import TemporaryDirectory

    scratch = (
        TemporaryDirectory(dir=folder)
        if os.environ.get("WORLDLAB_BATCH") == "1"
        else None
    )
    maps = cache_maps(
        paths,
        net,
        Inputs(stats, "cuda"),
        host=True,
        backing=Path(scratch.name) if scratch else None,
        on_episode=lambda n: report(f"{arm} cache {n}/{len(ids)}"),
    )

    def update(i, loss):
        if i == 1 or i % 25 == 0 or i == plan["updates"]:
            report(
                f"{arm} ACT {i}/{plan['updates']}",
                step=i,
                loss=loss,
                arm=arm,
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            )

    fit_views(
        folder,
        folder,
        ids,
        paths,
        x,
        a,
        stats,
        net,
        maps,
        init,
        False,
        start,
        updates=plan["updates"],
        progress=update,
    )
    del net, maps
    if scratch:
        gc.collect()
        scratch.cleanup()
    meta = json.loads((folder / "model.json").read_bytes())
    require(
        meta["sources"] == hashes
        and meta["steps"] == plan["updates"]
        and meta["sha256"] == checksum(folder / "model.pt"),
        "checkpoint mismatch",
    )
    archive = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    docs = {
        "policy.json": policy_spec(arm.lower() + "-" + root.name, "2.0.0", "dual"),
        "contract.json": contract_spec("dual"),
        STATS: stats,
        COVERAGE: coverage,
        "environment.lock": environment(),
        "training_envelope.json": env,
        "provenance.json": dict(
            schema_version="1.0",
            init=init,
            steps=meta["steps"],
            seeds=ids,
            source_manifests=hashes,
            lineage_confidence="manifest_hashes",
            profile_sha256=meta["profile"],
            metadata_sha256=checksum(folder / "model.json"),
            checkpoint_sha256=meta["sha256"],
            training_environment="packaging",
            dataset_sha256=digest(index),
            arm=arm,
        ),
    }
    atomic(root / (arm + ".json"), canonical(meta))
    publish(root, docs, archive["model"])


def score(root, arm, axis, patch, report):
    package = Registry(root).scan()[f"package/{arm.lower()}-{root.name}/2.0.0"]
    return evaluate(
        root,
        arm,
        axis,
        package,
        SPLIT[axis],
        patch if axis == "extension" else NOMINAL,
        rollout,
        report,
    )


def compare(root, patch, report):
    rows = {
        arm: {axis: score(root, arm, axis, patch, report) for axis in AXES}
        for arm in ARMS
    }
    atomic(
        root / "evaluation.jsonl",
        b"".join(
            canonical(dict(model=arm, axis=axis, **result))
            for arm in ARMS
            for axis in AXES
            for result in rows[arm][axis]
        ),
    )
    commit(root / "report.json", dict(rows=rows, counts=summary(rows)))


def check_pilot(root, patch, plan, registry, report):
    from shutil import copytree

    from experiments.patch_gate import check

    folder = root / "pilot"
    if not (folder / "result.json").exists():
        discard_partial(root, folder)
        old = Path("outputs/B0/pilot")
        if patch == Patch() and (old / "result.json").is_file():
            copytree(old, folder)
        else:
            pilot(folder, patch, report, registry)
    spec = json.loads((folder / "plan.json").read_bytes())
    require(
        spec["patch"] == plan["patch"]
        and spec["model"] == plan["discovery"]["fingerprint"]
        and spec["seeds"] == plan["split"],
        "inconsistent pilot",
    )
    rows = [
        json.loads((folder / f"{seed}.json").read_bytes()) for seed in SPLIT["pilot"]
    ]
    require(
        all(x["expert"]["seed"] == x["baseline"]["seed"] == x["seed"] for x in rows),
        "pilot seed",
    )
    result = check(rows)
    require(
        result["passed"]
        and result == json.loads((folder / "result.json").read_bytes()),
        "pilot rejected",
    )


def run(root, workspace, options, report):
    torch.set_num_threads(2)
    patch = Patch(**options["patch"])
    plan = protocol(patch, options["discovery"])
    root.mkdir(parents=True, exist_ok=True)
    commit(root / "plan.json", plan)
    registry = Registry(workspace)
    pkg = registry.scan()[DUAL]
    source, fp = validate(pkg.path)
    require(fp == options["discovery"]["fingerprint"], "baseline changed")
    report("Pilot · Dual 17")
    check_pilot(root, patch, plan, registry, report)
    report("Verify v1")
    base = dataset(Path("outputs/P1E"), list(SPLIT["v1"]))
    expected = source["provenance.json"]["source_manifests"]
    require([checksum(p / "manifest.json") for p in base[0]] == expected, "changed v1")
    folders = {
        name: cohort(root, name, profile, report)
        for name, profile in (("general", NOMINAL), ("patch", patch))
    }
    for arm, name in ARMS.items():
        key = arm.lower() + "-" + root.name
        model = root / "models" / key / "2.0.0"
        receipt = root / "commits" / (arm + ".json")
        require(not receipt.exists() or model.exists(), "missing committed package")
        if not model.exists():
            for tmp in (root / "models").glob(".writing-*"):
                discard_partial(root, tmp)
            extra = dataset(folders[name], list(SPLIT[name])) if arm != "M0" else None
            fit_arm(root, arm, base, extra, source, patch, plan, report)
            gc.collect()
            torch.cuda.empty_cache()
        docs, fingerprint = validate(model)
        prov = docs["provenance.json"]
        # Provenance hashes the trainer's original JSON bytes. The portable summary
        # has sorted keys and LF, so check its canonical form separately.
        raw_meta = (root.parent / (root.name + "-" + arm) / "model.json").read_bytes()
        hashes = expected.copy()
        if arm != "M0":
            hashes.extend(
                row["sha256"]
                for row in json.loads((folders[name] / "committed.json").read_bytes())
            )
        require(
            prov["init"] == plan["init"]
            and prov["steps"] == plan["updates"]
            and prov["seeds"] == split(arm)
            and prov["source_manifests"] == hashes
            and prov["dataset_sha256"] == checksum(root / "datasets" / (arm + ".json"))
            and prov["metadata_sha256"] == digest(raw_meta)
            and canonical(json.loads(raw_meta))
            == (root / (arm + ".json")).read_bytes(),
            "model resume mismatch",
        )
        original = root / "training" / (arm + ".json")
        if not original.exists():
            atomic(original, raw_meta)
        require(
            checksum(original) == prov["metadata_sha256"], "trainer metadata changed"
        )
        commit(
            receipt,
            dict(
                package=key, fingerprint=fingerprint, plan=checksum(root / "plan.json")
            ),
        )
        report(arm + " registered", fingerprint=fingerprint)
        if arm == "M0":
            group = score(root, arm, "retention", patch, report)
            count = sum(r["placed"] for r in group)
            # Flag >10 percentage points below historical Dual17 (48 of 50).
            gate = dict(
                retention=count,
                historical=48,
                minimum=43,
                passed=count >= 43,
                same_weights=checksum(model / "weights/model.safetensors")
                == checksum(pkg.path / "weights/model.safetensors"),
            )
            commit(root / "baseline.json", gate)
            report("M0 retention check", **gate)
            if not gate["passed"]:
                # Distinguish a cohort effect from a changed baseline on the same layouts.
                old = (
                    group
                    if gate["same_weights"]
                    else evaluate(
                        root,
                        "legacy",
                        "retention",
                        pkg,
                        SPLIT["retention"],
                        NOMINAL,
                        rollout,
                        report,
                    )
                )
                commit(root / "reference.json", old)
                require(sum(r["placed"] for r in old) - count <= 5, "baseline mismatch")
    compare(root, patch, report)
    atomic(root / "manifest.json", canonical(inventory(root)))
