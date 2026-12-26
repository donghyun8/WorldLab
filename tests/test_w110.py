"""W1.10. What the contacts could carry, what the fingers really do, and episodes of any grip."""

import json
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("gymnasium")
from test_w12 import layout
from test_w14 import LEROBOT
from test_w15 import run_log  # noqa: F401 - shared fixtures
from test_w18 import PLACE, carried, finish, looked, lying, ui  # noqa: F401

from core.ipc import ROOT
from physics import scene_spec
from sdk import equilibrium
from sdk.episode_io import inventory, read_episode
from sdk.episodes import audit, record
from sdk.episodes import layout as reopened
from sdk.grasp_balance import balance
from sdk.grip_trace import GripTrace
from sdk.regrasp import Placed, survey, used
from sdk.workbench import EDIT, OWN, RUN, Stage, Workbench, weighed

OUT = PLACE.parent / "w110"
W, N, SLIDE, TWIST = 0.5, 3.0, 0.6, 0.004


def pads(points, com=(0, 0, 0), turn=np.eye(3)):
    """Two point contacts that press along X, one per finger."""
    return dict(
        com=turn @ com, weight=turn @ [0, 0, -W], point=np.array(points, dtype=float) @ turn.T,
        normal=np.array([[1.0, 0, 0], [-1.0, 0, 0]]) @ turn.T, mu=np.tile([SLIDE, SLIDE, TWIST, 1e-4, 1e-4], (2, 1)),
        load=np.full(2, N), finger=np.array([0, 1]))


def grip_of(spec, index):
    return next(r["grip"] for r in survey(spec)["rows"] if r["id"] == index)


def by_hand(spec):
    """The first listed place with the hand turned by another 5 degrees."""
    placed = Placed(spec)
    base = next(r for r in survey(spec)["rows"] if not r["why"])
    row = placed.grip(placed.around(base["tool"], base["yaw"] + np.radians(5), base["height_m"]))
    assert not row["why"] and row["grip"]["own"]
    return row


# Balance ----------------------------------------------------------------------


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("arm", [0.0, 0.004, 0.02])
def test_support_matches_the_closed_form(arm, turned):
    """Sliding and twisting friction share one cone, so both use up part of it."""
    a, b = 0.7, -0.4
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]) if turned else np.eye(3)
    truth = 2 * N / W / np.hypot(1 / SLIDE, arm / TWIST)
    found = equilibrium.support(pads([[-0.02, 0, 0], [0.02, 0, 0]], (0, arm, 0), R))
    assert found == pytest.approx(truth, rel=0.07, abs=0.03)


def test_support_when_the_pushes_turn_the_object():
    """Friction across the hand has to stop the couple first, only the rest of the cone carries."""
    left = np.sqrt((SLIDE * N) ** 2 - (N * 0.02 / 0.04) ** 2) * 2 / W
    assert equilibrium.support(pads([[-0.02, 0.01, 0], [0.02, -0.01, 0]])) == pytest.approx(left, rel=0.07)
    assert equilibrium.support(pads([[-0.02, 0.015, 0], [0.02, -0.015, 0]])) == 0.0
    one = pads([[-0.02, 0, 0], [0.02, 0, 0]])
    one["finger"][:] = 0
    assert equilibrium.support(one) == 0.0


@pytest.mark.parametrize("key,side,index", [("as01_u", "roll+90", 1), ("as01_u", "roll+90", 32), ("as02_c", "roll+90", 1),
                                            ("as02_a", "", 1)])
def test_balance_only_reads_and_agrees_with_as03a(key, side, index):
    spec = lying(key, side) if side else layout(key)
    checks = []

    def both(env, steps):
        trace = GripTrace(env.r, steps)

        def tick(r):
            trace(r)
            trace.weigh(0.0005)
            if r.tick - trace.begin == trace.marks["hold"] and trace.contacts:
                checks.append((equilibrium.fingers(r), balance(r.model, r.data, r.payload_id, np.zeros(3))))

        tick.trace = trace
        return tick

    grip = grip_of(spec, index)
    _, _, motion, seen = carried(spec, grip, both)
    assert motion == carried(spec, grip)[2]
    trace = seen.trace
    trace.weigh()
    out = trace.balance()
    json.dumps(out, allow_nan=False)
    before, hold = out["before"], out["hold"]
    # Slices of any length end at the same number.
    assert before["support"] == equilibrium.support(trace.forces["before"])
    if key == "as02_c":
        assert before["support"] < 1 and hold["contacts"] == 0 and hold["support"] == 0 and hold["up_N"] == 0
        assert "빠졌어요" in weighed("x", out) and "못 버텨요" in weighed("x", out)
        return
    assert (before["support"] < 1) == (index == 1 and key == "as01_u")
    # An object that is really held has a balanced answer inside its cones.
    assert hold["support"] >= 1 and hold["up_N"] == pytest.approx(hold["weight_N"], rel=0.02)
    assert hold["rest_moment_Nm"] < 0.0005 and "빠졌어요" not in weighed("x", out)
    mine, theirs = checks[0]
    # Newton-Euler of AS-03A with the same contacts: what is left over is the measured acceleration.
    np.testing.assert_allclose(mine["force"] + mine["weight"], theirs["inertial_force"], atol=1e-6)
    np.testing.assert_allclose(mine["moment"], theirs["inertial_moment_com"], atol=1e-6)


# Episodes ---------------------------------------------------------------------


@pytest.mark.parametrize("case", ["own lying", "usual lying", "picked upright"])
def test_any_grip_is_recorded_and_replayed(tmp_path, case):
    spec = layout("as02_a") if "upright" in case else lying("as01_u", "roll+90")
    if case == "own lying":
        grip = by_hand(spec)["grip"]
    elif case == "usual lying":
        grip = True
    else:
        grip = next(r["grip"] for r in survey(spec)["rows"] if not r["why"] and abs(r["grip"]["axis"][0]) > 0.9)
    path = record(tmp_path, scene=spec, regrasp=grip, camera=None)
    meta, _, steps = read_episode(path)
    assert meta["reason"] == ("placed" if case != "usual lying" else meta["reason"])
    assert grip is True or used(meta["scene"]) == grip
    assert reopened(meta)["regrasp"] == used(meta["scene"]) and audit(path)["scene_hash"] == meta["scene_hash"]
    # The same grip gives the same physics as a run without the recorder.
    assert [s["physics_sha256"] for s in steps][-1] == carried(spec, grip)[2][-1]
    # Another grip in the header is found, also with new checksums.
    world = meta["scene"]["world"]
    (world if world.get("grip") else world["start"])["grip"]["point_m"][2] += 0.001
    (path / "episode.json").write_text(json.dumps(meta))
    (path / "manifest.json").write_text(json.dumps(inventory(path)))
    with pytest.raises(ValueError):
        audit(path)


def test_a_registered_grasp_reopens_as_before(tmp_path):
    meta = read_episode(record(tmp_path, scene=layout("as02_a"), camera=None, horizon=4))[0]
    assert set(reopened(meta)) == {"scene"} and "grip" not in meta["scene"]["world"]


# Bench ------------------------------------------------------------------------


def test_bench_warns_and_still_runs(ui, run_log):  # noqa: F811
    ui.show(Stage(lying("as01_u", "roll+90")).check())
    ui.command(["study"])
    looked(ui)
    ui.command(["grip", 1])
    ui.command("pause")
    ui.pending[1].result(timeout=60)
    ui.poll()
    assert ui.state == RUN and "계산해요" in ui.studied()["trace"]["balance"]
    while ui.r.tick < ui.trace.begin + ui.trace.marks["close"]:
        ui.advance()
    for _ in range(400):
        ui.poll()
    assert ui.trace.factor["before"] < 1 and "주의" in ui.notice and not ui.paused
    assert "못 버텨요" in ui.studied()["trace"]["balance"]
    while not ui.paused:
        ui.advance()
    assert "주의" not in ui.notice and "지지 배수" in ui.studied()["trace"]["text"]
    end = run_log()[-1]["settling"]["balance"]
    assert end["before"]["support"] < 1 <= end["hold"]["support"] and end["fewest_contacts"] >= 1
    ui.command("reset")
    assert ui.studied()["trace"]["balance"] is None
    ui.command(["grip", 32])
    ui.command("pause")
    finish(ui)
    assert ui.trace.balance()["before"]["support"] > 5


@pytest.mark.engine
@pytest.mark.skipif(not LEROBOT.is_file(), reason="local LeRobot environment")
def test_window_records_a_placed_grip_and_lerobot_reads_it(tmp_path, monkeypatch, run_log):  # noqa: F811
    from bench_probe import studio

    from studio import Studio

    OUT.mkdir(parents=True, exist_ok=True)
    (tmp_path / "scenes").mkdir()
    spec = lying("as01_u", "roll+90")
    scene_spec.save(spec, tmp_path / "scenes/lying.json")
    app = Studio(tmp_path / "session")
    ui = app.bench = Workbench(tmp_path / "scenes", tmp_path / "episodes")  # noqa: F811
    tight = {}

    def fits(where):
        desk.tick(3)
        tight[where] = desk.probe["tight"]

    with studio(app, tmp_path, monkeypatch) as desk:
        app.switch(desk.link, "bench")
        desk.do("file", "lying")
        desk.do("press", "open")
        desk.do("key", "G")
        desk.until(lambda: ui.found, limit=3000)
        ui.command(["grip", 1])
        desk.do("press", "run", n=1)
        desk.until(lambda: ui.state == RUN and "before" in ui.trace.factor, limit=5000)
        assert "주의" in ui.notice and ui.r.tick < ui.trace.begin + ui.trace.marks["lift"]
        desk.do("key", "Space")  # the probe reads a waiting window
        fits("warning")
        assert "못 버텨요" in desk.probe["info"]
        desk.do("photo", str(OUT / "warning.png"))
        desk.do("key", "Space")
        desk.until(lambda: ui.finished(), limit=5000)
        fits("after")
        assert "유지 끝" in desk.probe["info"] and "지지 배수" in desk.probe["numbers"]
        desk.do("photo", str(OUT / "after.png"))
        desk.do("press", "run")
        assert ui.state == EDIT

        desk.do("press", "free")
        ui.own, ui.choice = by_hand(ui.spec), OWN
        desk.tick(3)
        assert "record" not in desk.probe["disabled"]
        grip = ui.own["grip"]
        desk.do("press", "record", n=1)
        desk.until(lambda: ui.busy and ui.pending[0] == "record", limit=3000)
        desk.until(lambda: ui.r.tick >= 3000, limit=60000)
        fits("recording")
        desk.do("photo", str(OUT / "recording.png"))
        desk.until(lambda: not ui.busy, limit=60000)
        fits("recorded")
        assert "기록 완료" in ui.notice and ui.run["reason"] == "placed", ui.notice
        assert ui.trace.title == "직접 1" and ui.trace.balance()["hold"]["support"] >= 1
        desk.do("photo", str(OUT / "recorded.png"))
        path = tmp_path / "episodes" / ui.run["path"].split("/")[-2] / "episode"
    assert not any(tight.values()), tight
    end = run_log()[-1]
    assert end["event"] == "recorded" and end["grip"] == grip and end["start"] == "fallen"
    meta, obs, _ = read_episode(path)
    assert meta["camera"] == "wrist" and used(meta["scene"]) == grip and len(obs) > 100
    audit(path)
    out = tmp_path / "lerobot"
    done = subprocess.run([str(LEROBOT), "export_episodes.py", str(out), str(path), "--profile", "vision"],
                          cwd=ROOT, capture_output=True, text=True, timeout=240)
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout.splitlines()[-1])["samples"] == meta["steps"]
    from examples import episodes as example

    example.replay(out, [path])
    shutil.rmtree(out)
