"""W1.4. The registry is scanned, and a sixth asset needs a file but no code (gate G9)."""

import json
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")
from test_w12 import layout
from test_w13 import REPLAY

from examples import episodes as example
from physics import asset_registry as registry
from sdk import scene_task
from sdk.episode_io import read_episode
from sdk.episodes import audit, record
from sdk.workbench import EDIT, RUN, Workbench
from tools.w1.register import BOX

ROOT = Path(__file__).resolve().parents[1]
LEROBOT = ROOT / ".tools/lerobot/Scripts/python.exe"
NAME = "probe_box"  # must appear nowhere in the product code


def asset_file(folder, **changes):
    """A size, mass and centre of mass that no installed asset has."""
    half, mass = np.array([0.015, 0.018, 0.022]), 0.045
    shape = {"vertices": (np.array(list(product((-1, 1), repeat=3))) * half).tolist(), "faces": BOX}
    x, y, z = half**2
    doc = {
        "schema": registry.SCHEMA, "asset_id": NAME, "version": "1.0.0", "color": "5fb4e8",
        "semantic": "payload", "visual": shape, "hulls": [shape], "surface": "polymer",
        "inertial": {"mass_kg": mass, "com_m": [0.0, 0.0, -0.004],
                     "diagonal_kg_m2": [mass / 3 * v for v in (y + z, x + z, x + y)],
                     "principal_quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
        "contact": registry.load("as02_a")["contact"], "support_m": 0.022,
        "grasp_frames": {"center": {
            "approach": "-Z", "closing_axis": "Y", "faces_y_m": [-0.018, 0.018], "tcp_z_m": 0.0,
            "open_rad": 0.52, "close": {"mode": "squeeze", "rad": 0.008}}},
        "provenance": {"kind": "test", "note": "synthetic sixth asset"},
    }
    file = Path(folder) / "new_asset.json"
    file.write_text(json.dumps(dict(doc, **changes)), encoding="utf8")
    return file


def register(file, root):
    return subprocess.run(
        [sys.executable, "-m", "physics.asset_registry", str(file), "--root", str(root)],
        cwd=ROOT, capture_output=True, text=True, timeout=60)


def installed():
    return {p: sha256(p.read_bytes()).hexdigest() for p in (ROOT / "assets/registry").rglob("*") if p.is_file()}


@pytest.fixture(autouse=True)
def private_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(scene_task, "RUNS", tmp_path / "robot-runs.jsonl")
    monkeypatch.setenv("WORLDLAB_INTERACTIVE", "1")  # sensor workers open off screen


@pytest.fixture
def shelf(tmp_path, monkeypatch):
    """A copy of the installed registry. The real one must stay as it is."""
    before = installed()
    root = shutil.copytree(registry.ROOT, tmp_path / "registry")
    monkeypatch.setattr(registry, "ROOT", root)
    yield root
    assert installed() == before


def test_scan_finds_new_and_skips_broken(shelf, tmp_path):
    ui = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    try:
        assert list(ui.catalog) == ["as01_u", "as02_a", "as02_b", "as02_c", "block_25g"]
        row = next(a for a in ui.hud()["lab"]["assets"] if a["id"] == "as02_c")
        assert (row["friction"], row["hulls"]) == (pytest.approx(0.1), 1)
        assert row["mass_g"] == pytest.approx(100) and row["com_mm"] == pytest.approx([6.3, 4.9, 2.8])
        assert register(asset_file(tmp_path), shelf).returncode == 0
        # Numeric order: 1.10.0 is newer than 1.9.0, and saved scenes still name their version.
        for version in ("1.9.0", "1.10.0"):
            assert register(asset_file(tmp_path, version=version), shelf).returncode == 0
        ui.scan()
        assert NAME in ui.catalog and NAME in ui.notice and ui.catalog[NAME]["version"] == "1.10.0"
        ui.command(["add", NAME])
        assert ui.spec["instances"][0]["asset"]["version"] == "1.10.0"
        # A damaged file, an unknown material and a repeated version with other content.
        broken = shelf / "as02_b/1.0.0.json"
        broken.write_text(broken.read_text(encoding="utf8").replace('"mass_kg": 0.1', '"mass_kg": 0.2'), encoding="utf8")
        assert register(asset_file(tmp_path, asset_id="metal_box", surface="metal"), shelf).returncode != 0
        assert register(asset_file(tmp_path, color="000000"), shelf).returncode != 0
        ui.scan()
        assert "as02_b" not in ui.catalog and "metal_box" not in ui.catalog and len(ui.catalog) == 5
        assert "as02_b" in ui.notice
        with pytest.raises(ValueError):
            ui.command(["add", "as02_b"])
    finally:
        ui.close()


def test_product_code_does_not_know_the_asset():
    files = [p for d in ("physics", "sdk", "core", "godot", "sensors", "examples", "tools")
             for p in (ROOT / d).rglob("*") if p.suffix in (".py", ".gd")]
    assert len(files) > 50
    for file in [*files, *ROOT.glob("*.py")]:
        assert NAME not in file.read_text(encoding="utf8", errors="replace"), file


@pytest.mark.engine
def test_sixth_asset_end_to_end(shelf, tmp_path, monkeypatch):
    """Register, list, place, grasp, record and replay in Python without touching code."""
    from bench_probe import studio

    from studio import Studio

    out = Path(os.getenv("WORLDLAB_TEST_OUTPUT", "outputs")).resolve() / "W1/w14"
    out.mkdir(parents=True, exist_ok=True)
    app = Studio(tmp_path / "session")
    ui = app.bench = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    with studio(app, tmp_path, monkeypatch) as desk:
        app.switch(desk.link, "bench")
        desk.tick(3)
        assert len(desk.probe["assets"]) == 5 and "Hull" in desk.probe["facts"]
        desk.do("menu", "gravity")
        done = register(asset_file(tmp_path), shelf)
        assert done.returncode == 0, done.stderr
        desk.do("menu", "bench")
        desk.tick(3)
        assert app.mode == "bench" and desk.probe["assets"] == [
            "as01_u", "as02_a", "as02_b", "as02_c", "block_25g", NAME]
        assert NAME in desk.probe["notice"]
        desk.do("asset", NAME)
        desk.tick(3)
        for text in ("45.0 g", "0.80", "Hull 1", "-4.0 mm"):
            assert text in desk.probe["facts"]
        desk.do("press", "add")
        desk.do("asset", "as02_b")
        desk.do("press", "add")
        desk.do("asset", NAME)
        desk.do("press", "save_as")
        desk.do("photo", str(out / "library.png"))
        assert ui.spec["task"]["target"] == "obj_1" and not ui.stage.problem
        file = ui.folder / "scene_001.json"

        desk.do("press", "run")
        desk.until(lambda: ui.state == RUN and ui.env.done)
        desk.tick(3)
        ran = ui.run
        assert ran["reason"] == "placed", ran
        desk.do("press", "run")
        assert ui.state == EDIT
        desk.do("press", "record")
        while ui.busy:
            desk.tick()
        assert "기록 완료" in ui.notice, ui.notice
        episode = Path(ui.run["path"])

    code = ("import sys; from pathlib import Path; from physics import asset_registry\n"
            "asset_registry.ROOT = Path(sys.argv[2])\n" + REPLAY)
    replay = subprocess.run([sys.executable, "-X", "utf8", "-c", code, str(file), str(shelf)], cwd=ROOT,
                            capture_output=True, text=True, timeout=120)
    assert replay.returncode == 0, replay.stderr
    got = json.loads(replay.stdout.splitlines()[-1])
    assert {k: ran[k] for k in got} == got

    meta, obs, steps = read_episode(episode)
    motion = sha256()
    for s in steps:
        motion.update(bytes.fromhex(s["physics_sha256"]))
    world = meta["scene"]["world"]
    assert world["assets"]["obj_1"]["id"] == NAME and meta["reason"] == "placed"
    assert (world["scene_sha256"], world["mjcf_sha256"], motion.hexdigest()) == (
        got["scene_sha256"], got["mjcf_sha256"], got["motion_sha256"])
    touching = {frozenset((c["a"], c["b"])) for s in steps for c in s["contacts"]}
    assert {frozenset(("obj_1", "link6")), frozenset(("obj_1", "link7"))} <= touching
    assert len(obs) == len(steps) + 1
    for i in (0, len(steps)):
        assert {"rgb.png", "depth.png", "instance_id.png"} <= {p.name for p in (episode / f"{i:05d}").iterdir()}
    assert audit(episode)["scene_hash"] == meta["scene_hash"]


@pytest.mark.engine
def test_finished_run_opens_on_the_robot_desk(tmp_path, monkeypatch):
    """No R needed after a run. While it is moving the button stays off."""
    from bench_probe import studio

    from studio import Studio

    app = Studio(tmp_path / "session")
    ui = app.bench = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    with studio(app, tmp_path, monkeypatch) as desk:
        app.switch(desk.link, "bench")
        desk.tick(3)
        desk.do("asset", "as02_a")
        desk.do("press", "add")
        assert "desk" not in desk.probe["disabled"]
        layout_before = ui.stage
        desk.do("press", "run")
        desk.until(lambda: ui.state == RUN and ui.r.tick >= 500)
        desk.do("key", "Space")
        assert ui.paused and "desk" in desk.probe["disabled"]
        app.bench.handle(["desk"])
        assert app.mode == "bench" and ui.state == RUN
        desk.do("key", "Space")
        desk.until(lambda: ui.env.done)
        desk.tick(3)
        assert ui.state == RUN and "desk" not in desk.probe["disabled"]
        desk.do("press", "desk")
        assert app.mode == "robot" and ui.state == EDIT and ui.env is None
        assert app.robot.r.cfg["world"]["scene_sha256"] == layout_before.sha256 and app.robot.r.tick == 0
        desk.do("menu", "bench")
        desk.tick(3)
        assert app.mode == "bench" and ui.stage is layout_before and "desk" not in desk.probe["disabled"]
        desk.do("press", "ccw")
        assert ui.stage is not layout_before  # editing works again


@pytest.mark.skipif(not LEROBOT.is_file(), reason="local LeRobot environment")
def test_example_replays_old_and_scene_episodes(tmp_path, capsys):
    """The documented path: record, export with LeRobot, then replay the exported targets."""
    paths = [record(tmp_path / "raw", camera=None),
             record(tmp_path / "raw", scene=layout("as02_a", others=[("as02_b", 0.16, 1.2)]), camera=None)]
    out = tmp_path / "lerobot"
    done = subprocess.run(
        [str(LEROBOT), "export_episodes.py", str(out), *map(str, paths), "--profile", "state_only"],
        cwd=ROOT, capture_output=True, text=True, timeout=240)
    assert done.returncode == 0, done.stderr[-2000:]
    capsys.readouterr()
    example.replay(out, paths)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["reason"] for r in rows] == ["placed", "placed"]
    assert all(r["error_mm"] < 15 and r["max_float32_rad"] < 1e-6 for r in rows)
