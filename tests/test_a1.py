"""A1 schema, lifecycle, real engines and legacy checkpoints."""

import gc
import shutil
import weakref

import numpy as np
import pytest

from core.ipc import ROOT
from sdk.policy_package import (
    CHECKS,
    FILES,
    STATS,
    WEIGHTS,
    Registry,
    canonical,
    digest,
    read_json,
    validate,
)


def test_deterministic_json_and_no_duplicate_or_nonfinite():
    assert canonical({"z": "팔", "a": 1}) == '{"a":1,"z":"팔"}\n'.encode()
    for raw in (b'{"a":1,"a":1}\n', b'{"a":1}\r\n', b'{"x":NaN}\n'):
        with pytest.raises(ValueError):
            read_json(raw)


@pytest.mark.parametrize(
    "bad",
    [
        "D:/Dev/private",
        r"D:\Dev\private",
        "//server/name",
        r"\\server\share",
        "/home/me",
        "../escape",
        "x/../y",
        "file:///C:/bad",
        "~/file",
    ],
)
def test_nested_path_rejection(bad):
    with pytest.raises(ValueError, match="non-portable"):
        read_json(canonical({"nested": [{"source": bad}]}))


@pytest.fixture(scope="module")
def registry():
    reg = Registry(ROOT / "workspace")
    models = reg.scan()
    if not reg.root.exists():
        pytest.skip("migrate P1-E with python -m tools.migrate_act")
    assert not reg.errors, reg.errors
    from tools.migrate_act import IDS

    return {view: models[f"package/{name}/1.0.0"] for view, name in IDS.items()}


def test_tied_and_transposed_views(tmp_path):
    import torch
    from safetensors.torch import load_file

    from tools.migrate_act import export_weights

    x = torch.arange(12).reshape(3, 4)
    params = {"orig": x, "shared": x, "transposed": x.T}
    export_weights(params, tmp_path / "weights")
    new = load_file(tmp_path / "weights")
    assert all(
        new[k].is_contiguous() and torch.equal(t, new[k]) for k, t in params.items()
    )


@pytest.mark.parametrize("view", ["dual", "wrist", "state"])
def test_repack_relocate_immutable(registry, tmp_path, view):
    from tools.migrate_act import migrate

    old = registry[view]
    info, fp = validate(old.path)
    lock = info["environment.lock"]
    dest = migrate(ROOT / "outputs", tmp_path, lock, view)
    assert validate(dest)[1] == fp
    assert set(read_json((dest / CHECKS).read_bytes())) == FILES
    for rel in FILES | {CHECKS}:
        assert (old.path / rel).read_bytes() == (dest / rel).read_bytes()
    lineage = info["provenance.json"]
    if view == "state":
        assert (
            lineage["lineage_confidence"] == "partial"
            and lineage["source_manifests"] is None
        )
        assert info["training_envelope.json"]["status"] == "unknown"
    else:
        assert len(lineage["source_manifests"]) == 150
    assert list(Registry(tmp_path).scan()) == [old.key]
    with pytest.raises(ValueError, match="immutable"):
        migrate(ROOT / "outputs", tmp_path, dict(lock, python="other"), view)
    assert validate(dest)[1] == fp


@pytest.fixture
def relocated(registry, tmp_path):
    p = registry["state"].path
    dest = tmp_path / "models" / p.parent.name / p.name
    shutil.copytree(p, dest)
    return dest


def rewrite(folder, name, k, v):
    data = read_json((folder / name).read_bytes())
    data[k] = v
    (folder / name).write_bytes(canonical(data))
    hashes = read_json((folder / CHECKS).read_bytes())
    hashes[name] = digest((folder / name).read_bytes())
    (folder / CHECKS).write_bytes(canonical(hashes))


@pytest.mark.parametrize(
    "name,key,value",
    [
        ("policy.json", "adapter", "adapter.py"),
        ("contract.json", "decision_hz", 50),
        ("training_envelope.json", "bad", [{"secret": "D:/Dev/model.pt"}]),
        ("provenance.json", "lineage_confidence", "manifest_hashes"),
        ("environment.lock", "gpu_driver", ["/home/user/log"]),
        (STATS, "locked", [False] * 6),
    ],
)
def test_rehashed_invalid_documents(relocated, name, key, value):
    rewrite(relocated, name, key, value)
    with pytest.raises(ValueError):
        validate(relocated)


def test_registry_rejects_corruption_extra_code_and_stale_identity(relocated, tmp_path):
    reg = Registry(tmp_path)
    item = next(iter(reg.scan().values()))
    rewrite(relocated, "environment.lock", "python", "other")
    assert len(reg.scan()) == 1
    with pytest.raises(ValueError, match="registry entry changed"):
        item.load()
    extra = relocated / "adapter.py"
    extra.write_text('raise Exception("must never run")')
    assert not reg.scan() and reg.errors
    extra.unlink()
    (relocated / WEIGHTS).write_bytes(b"corrupt")
    assert not reg.scan() and "checksum" in reg.errors[relocated]
    (relocated / WEIGHTS).unlink()
    assert not reg.scan() and reg.errors


def test_state_unknown_and_reset(relocated, tmp_path):
    rewrite(relocated, "provenance.json", "lineage_confidence", "unknown")
    item = next(iter(Registry(tmp_path).scan().values()))
    a = item.load()
    obs = {
        "state": np.zeros(14),
        "privileged": np.r_[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    }
    with pytest.raises(ValueError, match="privileged"):
        a.predict({"state": obs["state"]})
    x = a.predict(obs)
    a.reset()
    np.testing.assert_array_equal(x, a.predict(obs))
    a.unload()
    a.unload()
    with pytest.raises(ValueError, match="not loaded"):
        a.predict(obs)


@pytest.mark.engine
@pytest.mark.parametrize("view", ["dual", "wrist", "state"])
def test_equivalence_5300(registry, view):
    import torch

    from experiments.a1_verify import compare

    torch.set_num_threads(1)
    report = compare(registry[view], 5300)
    assert report["steps"] > 0 and "physics_sha" in report["exact"]
    print(report)


def test_graph_unload_returns_to_warm_floor(registry):
    import torch

    from experiments.e2_control import warmup_stream

    def memory():
        torch.cuda.synchronize()
        return (torch.cuda.memory_allocated(), torch.cuda.memory_reserved())

    gc.collect()
    torch.cuda.empty_cache()
    with torch.cuda.stream(
        warmup_stream(torch.device("cuda", torch.cuda.current_device()))
    ):
        x = torch.ones((128, 128), device="cuda")
        y = x @ x
        del x, y
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    floor = memory()
    for view in ("dual", "wrist") * 2:
        a = registry[view].load()
        pair = {
            k: ({"rgb": np.zeros((240, 320, 3), np.uint8)}, None)
            for k in a.runtime.cameras
        }
        with pytest.raises(ValueError, match="camera"):
            a.predict({"state": np.zeros(14)}, {})
        obs = {"state": np.zeros(14)}
        first = a.predict(obs, pair)
        a.reset()
        np.testing.assert_array_equal(first, a.predict(obs, pair))
        refs = [
            weakref.ref(getattr(a.runtime, k))
            for k in ("graph", "output", "q", "rgb", "net", "backbone", "proc")
        ]
        loaded = memory()
        a.unload()
        after = memory()
        print(view, "bytes warm/loaded/unloaded", floor, loaded, after)
        assert all(r() is None for r in refs)
        assert loaded[0] > floor[0] and after == floor


@pytest.mark.parametrize("view", ["dual", "wrist", "state"])
def test_portable_workspace_without_legacy_load(registry, tmp_path, monkeypatch, view):
    import torch

    from sdk.rgb_pair_io import SHAPE

    old = registry[view]
    copy = tmp_path / "relocated" / "models" / old.path.parent.name / old.path.name
    shutil.copytree(old.path, copy)
    monkeypatch.setenv("WORLDLAB_WORKSPACE", str(tmp_path / "relocated"))
    monkeypatch.setattr(
        torch, "load", lambda *a, **kw: pytest.fail("legacy weights requested")
    )
    pkg = Registry().scan()[old.key]
    assert pkg.fingerprint == old.fingerprint
    adapter = pkg.load()
    try:
        obs = {"state": np.zeros(14)}
        pair = None
        if view == "state":
            obs["privileged"] = np.r_[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        else:
            cameras = ["wrist"] if view == "wrist" else ["wrist", "preview"]
            pair = {key: ({"rgb": np.zeros(SHAPE, np.uint8)}, None) for key in cameras}
        cmd = adapter.predict(obs, pair)
        assert cmd.shape == (6,) and np.isfinite(cmd).all()
    finally:
        adapter.unload()
