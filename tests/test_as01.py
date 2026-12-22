"""AS-01. The complete integration path builds a new product when no external copy is supplied."""

import os
from pathlib import Path

import numpy as np
import pytest

from physics.rigid_asset import load
from tools.as01.build import HERE, ROOT, SAMPLE, build, check_report, run
from tools.as01.rig import CASES, model
from tools.as01.sensor import capture_views
from tools.as01.verify import gates, mass_checks, physical, sensor_gates


def test_geometry(tmp_path):
    run(
        [ROOT / ".tools/as01/Scripts/python.exe", "-I", HERE / "check_geometry.py"],
        tmp_path / "checks.log",
    )
    assert "Ran 5 tests" in (tmp_path / "checks.log").read_text()


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    external = os.environ.get("WORLDLAB_AS01")
    if external:
        return Path(external)
    path = tmp_path_factory.mktemp("as01") / "bracket"
    build(SAMPLE, "mm", 1000.0, path)
    return path


def test_mass(package):
    check_report(package / "simready.json")
    a = load(package)
    mass_checks(a)
    assert a["provenance"]["settings"]["preprocess_mode"] == "off"
    assert a["com"][2] > 0.008
    assert len(a["hulls"]) == 3
    assert np.isclose(a["mass"], 0.03328)


def test_immutable(package, tmp_path):
    with pytest.raises(FileExistsError):
        build(SAMPLE, "mm", 1000.0, package)
    (tmp_path / "checksums.json").write_bytes((package / "checksums.json").read_bytes())
    (tmp_path / "asset.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="changed rigid asset"):
        load(tmp_path)


@pytest.mark.parametrize("case", CASES)
def test_explicit_pairs(package, case):
    m, pairs, _ = model(load(package), case)
    assert m.npair == len(pairs) == (1 if case == "single" else 3)
    assert not any(m.geom_priority)
    assert all(m.geom(i).name != "u_visual" for i in [*m.pair_geom1, *m.pair_geom2])


@pytest.mark.engine
def test_real_sensor(package, tmp_path):
    sensor_gates(capture_views(load(package), tmp_path / "frames"))


@pytest.mark.engine
def test_cavity_and_rest(package, tmp_path):
    gates(physical(load(package), tmp_path / "physics"))
