"""Opt-in 2+1 integration run. Never registers fixture policies in the user's registry."""

import json
import os
from pathlib import Path

import pytest

from experiments.patch_gate import DUAL, NOMINAL, SPLIT
from sdk.jobs import LEASE, GpuLease
from sdk.layout import Patch
from sdk.policy_package import COVERAGE, Registry, canonical, validate
from sdk.reinforcement import ARMS, protocol, split, verify_loop


@pytest.mark.engine
@pytest.mark.skipif(
    os.getenv("WORLDLAB_B_SMOKE") != "1",
    reason="requires local pilot, CUDA, live Godot",
)
def test_mini_loop(tmp_path, monkeypatch):
    from shutil import copytree

    from experiments import reinforce as loop
    from robot_lab import Layout, RobotLab
    from sdk.episode_io import inventory

    lease = GpuLease()
    lease.acquire()
    try:
        lease.set(LEASE)
        for key, start in dict(
            general=7500, patch=7600, retention=7700, extension=7800
        ).items():
            monkeypatch.setitem(SPLIT, key, range(start, start + 1))
        monkeypatch.setitem(SPLIT, "v1", range(1000, 1002))
        patch = Patch()
        pkg = Registry().scan()[DUAL]
        case = dict(
            seed=5300,
            pose=[0.16, 0.34, 0.21, 0.34],
            model=DUAL,
            fingerprint=pkg.fingerprint,
        )
        plan = protocol(patch, case)
        path = tmp_path / "experiments" / ("a" * 32)
        path.mkdir(parents=True)
        copytree("outputs/B0/pilot", path / "pilot")
        source, _ = validate(pkg.path)
        source["provenance.json"]["source_manifests"] = source["provenance.json"][
            "source_manifests"
        ][:2]
        base_root = tmp_path / "base"
        base_root.mkdir()
        src = Path("outputs/P1E")
        (base_root / "profile.json").write_bytes((src / "profile.json").read_bytes())
        for episode in (src / "rgb").glob("*/episode"):
            meta = json.loads((episode / "episode.json").read_bytes())
            if meta["seed"] in SPLIT["v1"]:
                copytree(episode, base_root / "rgb" / episode.parent.name / "episode")
        base = loop.dataset(base_root, split("M0"))
        plan["updates"] = 40
        (path / "plan.json").write_bytes(canonical(plan))

        def report(text, **fields):
            print(text, fields, flush=True)

        for arm, name in ARMS.items():
            extra = None
            if arm != "M0":
                folder = loop.cohort(
                    path, name, patch if arm == "M2" else NOMINAL, report
                )
                extra = loop.dataset(folder, list(SPLIT[name]))
            else:
                (path / "datasets").mkdir()
            loop.fit_arm(path, arm, base, extra, source, patch, plan, report)
        loop.compare(path, patch, report)
        (path / "manifest.json").write_bytes(canonical(inventory(path)))
        # The production gate must refuse a reduced budget.
        with pytest.raises(ValueError, match="changed split"):
            verify_loop(path)
        models = Registry(tmp_path).scan()
        assert len(models) == 3
        pkg = models["package/m2-" + path.name + "/2.0.0"]
        docs, _ = validate(pkg.path)
        assert len(docs[COVERAGE]["samples"]) == 3
        assert len(docs["training_envelope.json"]["regions"]) == 2
        layout = Layout.draw(5300)
        from sdk.layout import place_block

        layout.cfg["omx"].update(radius_m=0.16, yaw_rad=0.34)
        place_block(layout.cfg)
        robot = RobotLab(layout, pkg)
        try:
            assert robot.current["region"] == "recovery_patch_01"
            robot.policy_step()
            assert robot.r.tick == 50
        finally:
            robot.close()
        dest = Path(os.getenv("WORLDLAB_TEST_OUTPUT", "outputs")) / "B0/diagnostic"
        dest.mkdir(parents=True, exist_ok=True)
        for file in ("plan.json", "report.json", "M0.json", "M1.json", "M2.json"):
            (dest / file).write_bytes((path / file).read_bytes())
        for k in ("training_envelope.json", COVERAGE, "config/normalization.json"):
            (dest / Path(k).name).write_bytes(canonical(docs[k]))
        print(
            "diagnostic only", json.loads((path / "report.json").read_bytes())["counts"]
        )
    finally:
        lease.release()
