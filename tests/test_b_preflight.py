import json
from copy import deepcopy
from pathlib import Path

import pytest

from experiments.patch_gate import DUAL, SPLIT, check
from sdk.layout import Patch
from sdk.policy_package import Registry
from sdk.reinforcement import ARMS, AXES, protocol, split, summary


def discovered():
    return dict(seed=5300, pose=[0.16, 0.34, 0.215, 0.27], model=DUAL)


def test_arms_and_controls():
    plan = protocol(Patch(), discovered())
    assert plan["init"] == 17 and plan["updates"] == 4000
    assert [len(split(m)) for m in ARMS] == [150, 200, 200]
    assert set(split("M1")) & set(split("M2")) == set(split("M0"))
    ids = [s for v in plan["split"].values() for s in v]
    assert len(ids) == len(set(ids)) == 360 and 5300 not in ids


@pytest.mark.parametrize("group", list(SPLIT))
def test_failure_seed_excluded(group):
    with pytest.raises(ValueError, match="overlapping"):
        protocol(Patch(), dict(discovered(), seed=SPLIT[group][0]), check_layouts=False)


@pytest.mark.parametrize(
    "patch", [Patch(0.181), Patch(0.228), Patch(0.15, -0.80), Patch(0.12)]
)
def test_exclude_nominal_overlap_or_moved_failure(patch):
    case = discovered()
    if patch.radius_m == 0.181:
        case["pose"][0] = 0.181
    with pytest.raises(ValueError):
        protocol(patch, case, check_layouts=False)


def test_matched_seed_report():
    rows = {
        m: {
            a: [dict(seed=s, placed=False, reason="time_limit") for s in SPLIT[a]]
            for a in AXES
        }
        for m in ARMS
    }
    assert summary(rows)["M2"]["retention"] == 0
    rows["M1"]["extension"][0]["seed"] = SPLIT["retention"][0]
    with pytest.raises(ValueError):
        summary(rows)


def test_deny_incomplete_dual_or_ceiling():
    f = {
        c + "/" + o: [100, False]
        for c in ("wrist", "preview")
        for o in ("block", "placement_ring")
    }
    rows = [
        dict(
            seed=s,
            expert={"placed": True, "steps": 139},
            baseline={"placed": False},
            pixels=[deepcopy(f) for _ in range(140)],
        )
        for s in SPLIT["pilot"]
    ]
    assert check(rows)["passed"]
    rows[0]["pixels"][34]["wrist/block"] = [40, True]
    rows[0]["pixels"][34]["preview/block"] = [0, False]
    assert not check(rows)["passed"]
    rows[0]["pixels"][34] = f
    for r in rows[:6]:
        r["baseline"]["placed"] = True
    assert not check(rows)["passed"]


def test_dual_feature_copy():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from experiments.vision_act import gather_maps

    maps = {k: torch.randn(32, 512, 8, 10, dtype=torch.float16) for k in ("a", "b")}
    for _ in range(6):
        idx = torch.randint(32, (128,), device="cuda")
        got = gather_maps(maps, idx)
        expected = gather_maps({k: v.cuda() for k, v in maps.items()}, idx)
        for k in maps:
            assert torch.equal(got[k], expected[k])
        assert sum(t.nbytes for t in got.values()) == 20 * 2**20


def test_pilot_evidence():
    path = Path("outputs/B0/pilot")
    if not path.exists():
        pytest.skip("requires real pilot")
    results = check(
        [json.loads((path / f"{i}.json").read_bytes()) for i in SPLIT["pilot"]]
    )
    assert (
        results == json.loads((path / "result.json").read_bytes()) and results["passed"]
    )
    assert (
        Registry().scan()[DUAL].fingerprint
        == json.loads((path / "plan.json").read_bytes())["model"]
    )


def test_200_metadata_projection(tmp_path):
    """Schema test only. Keep planned poses separate from observed RGB demonstrations."""
    from dataclasses import asdict

    import numpy as np

    from physics.omx import target
    from sdk.domain_diff import Domain, conditions
    from sdk.manipulator import Manipulator
    from sdk.policy_package import (
        canonical,
        validate,
        validate_coverage,
        validate_envelope,
    )

    pkg = Registry().scan().get(DUAL)
    if not pkg:
        pytest.skip("requires local 150 demo registry")
    pytest.importorskip("lerobot")
    from experiments.reinforce import build_index

    source, _ = validate(pkg.path)
    nominal = source["training_envelope.json"]
    paths = {
        json.loads(p.read_bytes())["seed"]: p.parent
        for p in Path("outputs/P1E/rgb").glob("*/episode/episode.json")
    }
    profile = Patch()
    for seed in SPLIT["patch"]:
        scene = Manipulator(profile.sample(np.random.default_rng(seed))).cfg
        folder = tmp_path / str(seed)
        folder.mkdir()
        paths[seed] = folder
        info = dict(
            seed=seed,
            scene=scene,
            profile=asdict(profile),
            reason="placed",
            goal_m=target(scene["omx"], True, 0.02).tolist(),
            tag={"render_profile_id": nominal["regions"][0]["lighting"]["profile"]},
        )
        (folder / "episode.json").write_bytes(canonical(info))
        (folder / "manifest.json").write_bytes(canonical({"fixture_only": seed}))
    ids = split("M2")
    env, coverage, _ = build_index(
        [paths[s] for s in ids],
        "M2",
        nominal,
        profile,
        source["provenance.json"]["source_manifests"],
    )
    validate_envelope(env)
    validate_coverage(
        coverage, env, dict(seeds=ids, lineage_confidence="manifest_hashes")
    )
    assert len(coverage["samples"]) == 200 and len(env["regions"]) == 2
    d = Domain(env["regions"], coverage["samples"])
    last = coverage["samples"][-1]
    actual = conditions(env["regions"][0])
    assert d.inspect(last["block"], last["goal"], actual)["nearest_demo_dist"] == 0
    gap = 0.176 * np.array([np.cos(0.34), -np.sin(0.34)])
    r = d.inspect(gap, last["goal"], actual)
    assert r["status"] == "outside" and r["distance_m"] == pytest.approx(0.006)
