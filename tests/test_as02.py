"""Real USD/SimReady, Godot and MuJoCo regression with immutable input packages."""

import os
import shutil
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from physics.contact_policy import resolve
from tools.as01.build import ROOT, run
from tools.as02.build import HERE, build, load
from tools.as02.dynamics import mass_metrics, model
from tools.as02.sensor import different_pixels
from tools.as02.verify import validate, verify


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    if env := os.environ.get("WORLDLAB_AS02"):
        return Path(env)
    path = tmp_path_factory.mktemp("as02") / "package"
    build(path)
    return path


@pytest.fixture(scope="module")
def dataset(package):
    return validate(package)


def test_mass(tmp_path):
    run(
        [ROOT / ".tools/as01/Scripts/python.exe", "-I", HERE / "check_mass.py"],
        tmp_path / "mass.log",
    )
    assert "Ran 3 tests" in (tmp_path / "mass.log").read_text()


def test_immutable(package, tmp_path):
    with pytest.raises(FileExistsError):
        build(package)
    copy = tmp_path / "copy"
    shutil.copytree(package, copy)
    (copy / "contacts.json").write_text("{}")
    with pytest.raises(ValueError, match="policy"):
        load(copy / "A")
    (copy / "C" / "payload.usda").write_text("")
    with pytest.raises(ValueError, match="checksum"):
        load(copy / "C")


def test_tensor(dataset):
    assets, policy = dataset
    a = assets["C"]
    m, _, _ = model(a, policy)
    r = mass_metrics(a, m)
    np.testing.assert_allclose(
        np.array(r["actual_tensor"])[np.triu_indices(3, 1)],
        [-1.323e-6, -0.756e-6, -0.588e-6],
        rtol=1e-6,
        atol=0,
    )
    np.testing.assert_allclose(
        m.body("payload").ipos, [0.0063, 0.0049, 0.0028], rtol=0, atol=1e-8
    )
    with pytest.raises(ValueError, match="compiled tensor"):
        mass_metrics(a, model(dict(a, axes=[1, 0, 0, 0]), policy)[0])
    with pytest.raises(ValueError, match="compiled tensor"):
        mass_metrics(a, model(dict(a, mass=0.105), policy)[0])


@pytest.mark.parametrize("role", ["WorkSurface", "GripperPad"])
def test_policy(dataset, role):
    assets, policy = dataset
    high = resolve(policy, "polymer", role)
    low = resolve(policy, "low_friction_coating", role)
    assert high["values"] == [0.8, 0.8, 0.0005, 8e-5, 8e-5]
    assert low["relative_to"] == high["interface"] and low["rule"] == "override"
    assert low["values"] == [x / 8 for x in high["values"]]
    assert min(low["values"]) == mj.mjMINMU
    m, records, _ = model(assets["B"], policy, support=role, surface="metal")
    expected = (
        [0.6, 0.6, 0.0003, 0.00003, 0.00003]
        if role == "WorkSurface"
        else [0.7, 0.7, 0.0004, 0.00004, 0.00004]
    )
    assert records[0]["interface"].startswith("metal/")
    assert m.pair_friction[0].tolist() == expected
    d = mj.MjData(m)
    mj.mj_step(m, d, nstep=200)
    active = [c for c in d.contact if c.efc_address >= 0]
    assert active and all(c.friction.tolist() == expected for c in active)


def test_no_implicit_fallback(dataset):
    assets, table = dataset
    with pytest.raises(ValueError, match="explicit"):
        model(assets["C"], None, support="WorkSurface")
    with pytest.raises(ValueError, match="missing"):
        model(assets["C"], table, support="WorkSurface", surface="unknown")
    for value in (True, 0, float("nan"), -1, 5e-5):
        p = deepcopy(table)
        p["pairs"]["polymer/rubber_mat"]["approximation"]["values"][3] = value
        with pytest.raises(ValueError):
            model(assets["C"], p, support="WorkSurface")


def test_precedence(dataset):
    _, p = dataset
    t = deepcopy(p)
    records = t["pairs"]["polymer/rubber_mat"]
    for rule in ("verified", "override", "measured"):
        records[rule] = {"values": [0.5, 0.5, 0.001, 0.001, 0.001], "source": "test"}
        assert resolve(t, "polymer", "WorkSurface")["rule"] == rule
    t["order"].reverse()
    with pytest.raises(ValueError):
        resolve(t, "polymer", "WorkSurface")


def test_bitwise():
    z = np.zeros((3, 4), np.float32)
    altered = z.copy()
    altered[1, 1] = -0.0
    altered[2, 3] = np.nextafter(np.float32(0), np.float32(1))
    assert different_pixels(z, altered) == 2


@pytest.mark.engine
def test_engine(package, tmp_path):
    report = verify(package, tmp_path / "run")
    assert len(report["sensors"]) == 6
    assert report["slide"]["B-low"]["dx_mm"] > 30
    assert report["slide"]["C-high"]["dx_mm"] < 1
    assert report["flight"]["C"]["impact-1000"]["w_first"][2] > 0.45
