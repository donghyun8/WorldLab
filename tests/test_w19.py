"""W1.9. The player turns the view, and holds the target exactly where the mouse says."""

import json

import mujoco as mj
import numpy as np
import pytest

pytest.importorskip("gymnasium")
from test_w12 import layout
from test_w15 import run_log  # noqa: F401 - shared fixture
from test_w18 import PLACE, carried, finish, looked, lying, ui  # noqa: F401 - shared fixtures

from core import transforms as tf
from physics import scene_spec
from sdk.grip_trace import GripTrace
from sdk.regrasp import LOW_M, OPENINGS, Placed, plan, survey, used
from sdk.workbench import EDIT, OWN, RUN, WAIT, Stage, Workbench

OUT = PLACE.parent / "w19"
DOWN = np.array([0.0, 0.0, -1.0])


def answered(ui):  # noqa: F811
    """Finish the background answer the way the window does."""
    assert ui.asked
    ui.asked[1].exception(timeout=60)
    ui.poll()
    assert not ui.asked
    return ui.own


def strike(ui, point, way):  # noqa: F811
    start = np.asarray(point) - 0.3 * np.asarray(way)
    ui.command(["strike", tf.world_to_godot(start).tolist(), tf.world_to_godot(way).tolist()])


# Geometry ---------------------------------------------------------------------


@pytest.mark.parametrize("key,side", [("block_25g", ""), ("as02_a", ""), ("as01_u", "roll+90"), ("as02_c", "roll+90")])
def test_fingers_measure_the_same_faces_as_the_list(key, side):
    """Put a hand-placed grip where the list has one. Width, middle and verdict have to agree."""
    spec = lying(key, side) if side else layout(key)
    placed, rows = Placed(spec), [r for r in survey(spec)["rows"] if not r["why"]]
    com = placed.judge.com
    for row in (rows[0], rows[len(rows) // 2], rows[-1]):
        out = placed.grip(placed.around(row["tool"], row["yaw"], row["height_m"]))
        assert not out["why"] and out["grip"]["own"]
        # On the lying U the root of a finger meets the upper arm first, so the pads stay a little wider.
        assert -1e-4 < out["width_m"] - row["width_m"] < (1.5e-3 if side == "roll+90" and key == "as01_u" else 1e-4)
        np.testing.assert_allclose(out["tool"], row["tool"], atol=1e-4)
        assert out["lever_m"] == pytest.approx(np.linalg.norm((row["tool"] - com)[:2]), abs=1e-4)


def test_the_mouse_ray_decides_spot_and_direction():
    spec = layout("block_25g")
    placed = Placed(spec)
    j = placed.judge
    R, com = j.R, j.com
    for local, turn in (([0, -1, 0], 0), ([1, 0, 0], 90)):  # two different sides
        out = R @ local
        spot = com + 0.016 * out + 0.004 * R @ np.cross([0, 0, 1], local) + [0, 0, 0.004]
        want = placed.struck(spot + 0.2 * out, -out)
        assert want["height_m"] == pytest.approx(spot[2] - j.top, abs=1e-6)
        assert abs(want["along_m"]) == pytest.approx(0.004, abs=1e-6)
        assert abs(np.cross(out, [-np.sin(want["yaw"]), np.cos(want["yaw"]), 0])[2]) < 1e-6, turn
    # From above the hand keeps its direction, and the tool goes into the object.
    want = placed.struck(com + [0, 0, 0.2], DOWN, yaw=0.4)
    assert want["yaw"] == pytest.approx(0.4) and LOW_M <= want["height_m"] < 0.04
    assert placed.struck(com + [0.2, 0, 0.2], DOWN) is None


def test_corners_can_be_held_and_nothing_is_simulated(monkeypatch):
    """Faces that are not parallel to the pads: the first touch gives the width, physics the rest."""
    spec = layout("block_25g")
    with monkeypatch.context() as patch:
        for name in ("mj_step", "mj_step1", "mj_step2"):
            patch.setattr(mj, name, lambda *_a, **_k: pytest.fail("a grip must not be simulated"))
        placed = Placed(spec)
        base = next(placed.judge.grips())["yaw"]
        want = placed.around(placed.judge.com, base + np.radians(30), 0.02)
        out = placed.grip(want)
    corner = 0.032 * (np.cos(np.radians(30)) + np.sin(np.radians(30)))
    assert not out["why"] and out["width_m"] == pytest.approx(corner, abs=2e-4)
    env, info, motion, trace = carried(spec, out["grip"], lambda e, s: GripTrace(e.r, s))
    assert used(env.r.cfg) == out["grip"] and trace.at("hold")
    again = carried(spec, json.loads(json.dumps(out["grip"])))
    assert again[2] == motion and again[1] == info  # the logged grip repeats the run


def test_refusals_say_why_and_cannot_be_forced():
    spec = layout("block_25g")
    placed = Placed(spec)
    base = next(placed.judge.grips())["yaw"]
    high = placed.grip(placed.around(placed.judge.com, base, 0.036))
    assert "joint limit" in high["why"]  # the lift would leave the range of the arm
    with pytest.raises(ValueError, match="joint limit"):
        plan(spec, high["grip"])
    beside = placed.grip(placed.around(placed.judge.com + [0.1, 0.1, 0], base, 0.02))
    assert beside["why"] == "nothing between the fingers"
    good = placed.grip(placed.around(placed.judge.com, base, 0.02))["grip"]
    assert good["open_rad"] in OPENINGS and used(plan(spec, good).cfg) == good
    for change in (dict(width_m=good["width_m"] + 0.002), dict(axis=[0.0, 0.6, 0.8]), dict(point_m=[0.0, 0.004, 0.0])):
        with pytest.raises(ValueError):
            plan(spec, dict(good, **change))


# Bench ------------------------------------------------------------------------


def test_a_placed_grip_is_run_as_it_is(ui, run_log):  # noqa: F811
    ui.show(Stage(lying("as01_u", "roll+90")).check())
    ui.command(["select", "obj_1"])
    ui.command(["study"])
    looked(ui)
    ui.command(["free"])
    assert ui.studied()["own"] == {"row": None, "busy": False} and ui.runnable()
    with pytest.raises(ValueError, match="누르세요"):
        ui.command(["adjust", 0, 10.0])
    good = next(r for r in ui.found["rows"] if not r["why"] and r["along_m"] < 0.001)
    strike(ui, good["tool"] + [0, 0, 0.02], DOWN)
    answered(ui)
    # Type the numbers of a known good place.
    turn = np.degrees(good["yaw"])
    for i, value in enumerate((turn, good["height_m"] * 1000, 0.0)):
        ui.command(["adjust", i, float(value)])
        assert ui.own["why"] == WAIT and not ui.runnable()
    row = answered(ui)
    assert ui.choice == OWN and not row["why"], row
    shown = ui.hud()["lab"]["study"]["own"]["row"]
    json.dumps(shown, allow_nan=False)
    assert shown["fields"][1] == pytest.approx(good["height_m"] * 1000) and shown["fields"][2] == pytest.approx(0, abs=1e-6)
    lab = ui.hud()["lab"]
    assert lab["runnable"] and lab["recordable"] and ui.label() == "직접 지정"
    ui.command("pause")
    finish(ui)
    assert used(ui.env.r.cfg) == row["grip"] and ui.label() == ui.trace.title == "직접 1"
    motion, end = ui.run["motion_sha256"], run_log()[-1]
    assert end["grip"] == row["grip"] and end["settling"]["ends"]["hold"]
    ui.command("reset")
    # A second place gets its own name, so both results stay on screen.
    for _ in range(3):
        ui.command(["adjust", 2, 1.0, True])
    assert ui.own["want"]["along_m"] == pytest.approx(row["want"]["along_m"] + 0.003)
    assert not answered(ui)["why"]
    ui.command("pause")
    finish(ui)
    assert ui.label() == "직접 2" and {"직접 1", "직접 2"} <= set(ui.results) and ui.run["motion_sha256"] != motion
    ui.command("reset")
    ui.command(["adjust", 1, 90.0])  # far above the object
    assert answered(ui)["why"]
    ui.handle("pause")
    assert ui.state == EDIT and "실행 불가" in ui.notice and not ui.busy
    ui.command(["grip", 0])
    assert ui.own is ui.choice is None and ui.free
    ui.command(["turn", 10])
    assert ui.tried == [] and ui.trace is None


def test_turning_the_hand_keeps_its_place(ui):  # noqa: F811
    ui.show(Stage(layout("as02_a")).check())
    ui.command(["study"])
    ui.poll()
    com = Placed(ui.spec).judge.com
    strike(ui, com + [0.004, 0.006, 0.0], DOWN)
    answered(ui)

    def spot():
        w = ui.own["want"]
        c, s = np.cos(w["yaw"]), np.sin(w["yaw"])
        return np.array([w["along_m"] * c - w["across_m"] * s, w["along_m"] * s + w["across_m"] * c])

    before, first = spot(), ui.own["want"]["yaw"]
    for _ in range(4):
        ui.command(["adjust", 0, 5.0, True])
    np.testing.assert_allclose(spot(), before, atol=1e-12)
    assert ui.own["want"]["yaw"] == pytest.approx(first + np.radians(20))
    for bad in (["adjust", 3, 1.0], ["adjust", 1, float("nan")], ["adjust", 1, 900.0], ["strike", [0, 0], [0, 0, 1]],
                ["strike", [0, 0, 0], [0, 0, 0]]):
        with pytest.raises(ValueError):
            ui.command(bad)
    answered(ui)
    old = ui.own
    strike(ui, com + [0.2, 0.0, 0.0], DOWN)  # beside the target nothing changes
    answered(ui)
    assert ui.own == old
    ui.command(["select", "obj_1"])
    ui.command(["adjust", 0, 5.0, True])
    ui.command(["turn", 10])  # an answer for the old layout is thrown away
    ui.scout.submit(int).result(timeout=60)
    ui.poll()
    assert ui.own is None and ui.choice is None


# Window -----------------------------------------------------------------------


@pytest.mark.engine
def test_window_turns_and_places(tmp_path, monkeypatch, run_log):  # noqa: F811
    from bench_probe import studio

    from studio import Studio

    OUT.mkdir(parents=True, exist_ok=True)
    (tmp_path / "scenes").mkdir()
    scene_spec.save(lying("as01_u", "roll+90", yaw=0.5), tmp_path / "scenes/lying.json")
    app = Studio(tmp_path / "session")
    ui = app.bench = Workbench(tmp_path / "scenes", tmp_path / "episodes")  # noqa: F811
    tight, free, over = {}, [760, 780], [1700, 800]

    def fits(where):
        desk.tick(3)
        tight[where] = desk.probe["tight"] + ([] if desk.probe["tips_end"] <= 1880 else [desk.probe["tips_end"]])

    def eye():
        desk.tick(2)
        return np.array(desk.probe["eye"]["origin"]), np.array(desk.probe["eye"]["back"])

    def settled():
        desk.until(lambda: not ui.asked, limit=3000)
        desk.tick(3)

    with studio(app, tmp_path, monkeypatch) as desk:
        app.switch(desk.link, "bench")
        desk.do("file", "lying")
        desk.do("press", "open")
        fits("editing")
        start, back = eye()
        spot = desk.probe["target_px"]
        # The sensor view, which a policy and a recording see, is the fixed camera itself.
        fixed = ui.hud()["lab"]["views"]
        np.testing.assert_allclose(start, fixed["preview"]["origin"], atol=1e-5)

        desk.do("steer", 2, free, [200, 0])
        at, now = eye()
        assert np.degrees(np.arccos(np.clip(now @ back, -1, 1))) > 20 and at[1] == pytest.approx(start[1], abs=1e-4)
        desk.do("steer", 2, free, [0, 900])
        assert eye()[1][1] == pytest.approx(np.sin(np.radians(88)), abs=1e-3)  # never over the top
        desk.do("steer", 2, free, [0, -900])
        assert eye()[1][1] == pytest.approx(np.sin(np.radians(4)), abs=1e-3)
        desk.do("photo", str(OUT / "low.png"))
        assert np.hypot(*(np.array(desk.probe["target_px"]) - spot)) < 350  # it turns about the work area
        desk.do("key", "F")
        np.testing.assert_allclose(eye()[0], start, atol=1e-6)
        for _ in range(3):
            desk.do("steer", 4, free, [0, 0])
        near = eye()[0]
        assert (near - start) @ back < -0.05
        desk.do("steer", 5, over, [0, 0])  # a panel is not the scene
        np.testing.assert_allclose(eye()[0], near, atol=1e-6)
        desk.do("steer", 3, free, [60, 20])
        assert np.linalg.norm(eye()[0] - near) > 0.005
        assert ui.hud()["lab"]["views"] == fixed and ui.state == EDIT and not ui.past
        desk.do("key", "F")

        # Another side of the object, then a place on it.
        desk.do("key", "G")
        desk.until(lambda: ui.found, limit=3000)
        desk.do("steer", 2, free, [330, 60])
        turned = eye()[1]
        desk.do("photo", str(OUT / "candidates_turned.png"))
        desk.do("press", "free")
        assert desk.probe["own_shown"] and desk.probe["hands"] == 0
        fits("asking")
        good = next(r for r in ui.found["rows"] if not r["why"] and r["along_m"] < 0.001)
        desk.do("strike", tf.world_to_godot(good["tool"] + [0, 0, 0.012]).tolist())
        settled()
        assert ui.own and ui.own["grip"], ui.notice
        desk.do("own", 0, f"{np.degrees(good['yaw']):.2f}")
        settled()
        desk.do("own", 1, f"{good['height_m'] * 1000:.2f}")
        settled()
        desk.do("own", 2, "0")
        settled()
        assert not ui.own["why"], ui.own["why"]
        assert desk.probe["hands"] == 3 and "통과" in desk.probe["info"]
        fits("placed")
        desk.do("photo", str(OUT / "placed.png"))
        along, yaw = ui.own["want"]["along_m"], ui.own["want"]["yaw"]
        desk.do("key", "Right", "shift")
        settled()
        assert ui.own["want"]["along_m"] == pytest.approx(along + 0.001)
        desk.do("key", "Left", "shift")
        settled()
        desk.do("key", "Left")
        settled()
        assert ui.own["want"]["yaw"] == pytest.approx(yaw + np.radians(5))
        fits("turned hand")
        desk.do("photo", str(OUT / "turned_hand.png"))
        desk.do("key", "Right")
        settled()

        desk.do("press", "run", n=1)
        desk.until(lambda: ui.state == RUN, limit=5000)
        desk.until(lambda: ui.r.tick >= ui.trace.begin + ui.trace.marks["hold"] - 100, limit=5000)
        desk.do("key", "Space")
        np.testing.assert_allclose(eye()[1], turned, atol=1e-6)  # the view stays through a run
        desk.do("steer", 2, free, [-250, 0])
        assert eye()[1] @ turned < 0.95 and ui.paused
        fits("holding")
        desk.do("photo", str(OUT / "holding.png"))
        desk.do("key", "Space")
        desk.until(lambda: ui.env.done, limit=5000)
        fits("finished")
        assert ui.trace.title == "직접 1" and "유지" in desk.probe["numbers"]
        desk.do("key", "R")
        desk.do("press", "free")
        assert not desk.probe["own_shown"] and ui.choice is None
    assert not any(tight.values()), tight
    assert run_log()[-1]["grip"]["own"]
