import json
import os
import sys
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace

import pytest

from experiments.batch_commit import evaluate
from sdk.jobs import Manager, history


@pytest.mark.skipif(os.name != "nt", reason="Windows job objects")
def test_resume_worker(tmp_path):
    mgr = Manager(tmp_path, lock=tmp_path / "gpu")
    try:
        mgr._command = lambda job: [
            sys.executable,
            "-c",
            "import os,pathlib;p=pathlib.Path(os.environ['WORLDLAB_WORKSPACE'])/'proof';print(p.read_text() if p.exists() else 'new');p.write_text('resumed');raise SystemExit(7)",
        ]
        job = mgr.start("reinforce", options={"a": 1})
        assert mgr.finish() == "FAILED"
        assert (job / "worker.log").read_text().strip() == "new"
        with pytest.raises(ValueError, match="resume mismatch"):
            mgr.start("reinforce", options={"a": 2}, resume_id=job.name)
        assert mgr.start("reinforce", options={"a": 1}, resume_id=job.name) == job
        assert mgr.finish() == "FAILED"
        assert (job / "worker.log").read_text().strip() == "resumed"
        assert len([e for e in history(job) if e["event"] == "RUNNING"]) == 2
        assert not (tmp_path / "experiments").exists()
    finally:
        mgr.close()


def test_resume_rows(tmp_path):
    seen = []

    def trial(_, seed, model):
        seen.append(seed)
        return dict(
            seed=seed,
            placed=False,
            reason="time_limit",
            hold=False,
            settled_400ms=False,
            rest_ms=0,
            max_hold_ms=0,
        ), None

    pkg = SimpleNamespace(
        fingerprint="a", load=lambda: SimpleNamespace(unload=lambda: None)
    )

    def run(n):
        return evaluate(tmp_path, "M0", "retention", pkg, range(n), None, trial, print)

    run(2)
    assert len(run(3)) == 3 and seen == [0, 1, 2]
    pkg.fingerprint = "b"
    with pytest.raises(ValueError, match="evaluation integrity"):
        run(3)


@pytest.mark.engine
def test_resume_existing(tmp_path, monkeypatch):
    sample = next(Path("workspace/datasets").glob("*/rgb"), None)
    if not sample:
        pytest.skip("requires A3 captures")
    from experiments import reinforce as loop

    monkeypatch.setitem(loop.SPLIT, "general", range(1000, 1002))
    monkeypatch.setattr(loop, "record", lambda *a, **k: pytest.fail("repeat capture"))
    root = tmp_path / "test"
    dst = root / "datasets/general/rgb"
    copytree(sample, dst)
    (dst / "broken/episode.writing").mkdir(parents=True)
    for i in range(2):
        path = loop.cohort(root, "general", loop.NOMINAL, lambda *a, **kw: None)
        assert len(json.loads((path / "committed.json").read_bytes())) == 2
    next(dst.glob("*/episode/episode.json")).write_text("{}")
    with pytest.raises(ValueError, match="episode integrity"):
        loop.cohort(root, "general", loop.NOMINAL, print)


@pytest.mark.engine
def test_mapped_minibatches(tmp_path):
    import torch
    from experiments.vision_act import HostMaps, KEYS, gather_maps

    if not torch.cuda.is_available():
        pytest.skip("requires GPU")
    torch.manual_seed(17)
    maps = HostMaps(tmp_path, (256, 512, 8, 10))
    ref = {k: torch.randn_like(maps[k]) for k in KEYS}
    for k in KEYS:
        maps[k].copy_(ref[k])
    for _ in range(25):
        ix = torch.randint(256, (128,), device="cuda")
        source = gather_maps(ref, ix)
        bounded = gather_maps(maps, ix)
        for k in KEYS:
            assert torch.equal(source[k], bounded[k])
    maps.clear()
