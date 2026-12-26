"""W1.8. Every grip with its reason, exactly the chosen one is run, and how the object settles in the hand."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

pytest.importorskip("gymnasium")
from test_w12 import layout
from test_w15 import FIRST, Shelf, ready, run_log  # noqa: F401 - shared fixtures
from test_w17 import OUT as PLACE
from test_w17 import SIDES, posed

from core import transforms as tf
from physics import scene_spec
from sdk import bench_policy
from sdk.demonstrate import Expert
from sdk.grasp_balance import sample
from sdk.grip_trace import ORDER, ROW, GripTrace
from sdk.pick import PickEnv
from sdk.regrasp import SHIFTS, plan, survey, used
from sdk.settle import at_rest
from sdk.workbench import EDIT, FALL, RUN, SCRIPT, Stage, Workbench

OUT = PLACE.parent / "w18"


def lying(key, side, **extra):
    return at_rest(posed(layout(key, **extra), SIDES[side], 0.02))[0]


def carried(spec, grip=None, watch=None):
    """One scripted run. watch(env, plan) returns what is called after each tick."""
    env = PickEnv(scene=spec, regrasp=grip or True)
    env.reset(seed=0)
    env.task.keep_contacts = False
    expert, motion = Expert(env), []
    seen = env.watch = watch(env, expert.plan) if watch else None
    while not env.done:
        info = env.step(expert()[1])[4]
        motion.append(env.task.trace.hexdigest())
    return env, info, motion, seen


@pytest.fixture
def ui(tmp_path):
    bench = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    yield bench
    bench.close()


def looked(ui):
    """Finish the background search the way the window does, one poll at a time."""
    ui.poll()
    assert ui.search
    ui.search[1].exception(timeout=60)
    ui.poll()
    assert ui.found and not ui.search
    return ui.found["rows"]


def finish(ui):
    ready(ui)
    assert ui.state == RUN, ui.notice
    while not ui.paused:
        ui.advance()


# Grips ------------------------------------------------------------------------


@pytest.mark.parametrize("key,side", [("as01_u", "pitch-90"), ("as01_u", "roll+90"), ("as02_c", "flipped"), ("block_25g", "")])
def test_survey_lists_every_place_with_its_reason(key, side, monkeypatch):
    spec = lying(key, side) if side else layout(key)

    def never(*_args, **_kwargs):
        raise AssertionError("a grip must not be simulated")

    with monkeypatch.context() as patch:
        for name in ("mj_step", "mj_step1", "mj_step2"):
            patch.setattr(mj, name, never)
        out = survey(spec)
        rows = out["rows"]
        good = [r for r in rows if not r["why"]]
        assert good and [r["id"] for r in rows] == list(range(1, len(rows) + 1))
        assert len({(*np.round(r["tool"], 6), *np.round(r["grip"]["axis"], 6)) for r in rows}) == len(rows)
        if side:  # the usual run takes the first one that passes
            assert used(plan(spec).cfg) == good[0]["grip"]
        for r in (good[0], good[-1]):
            assert used(plan(spec, json.loads(json.dumps(r["grip"]))).cfg) == r["grip"]
        for r in [r for r in rows if r["why"]][:2]:
            with pytest.raises(ValueError) as refused:
                plan(spec, r["grip"])
            assert str(refused.value) == r["why"]
        wrong = dict(good[0]["grip"], point_m=[0.0, 0.0, 1.0])
        with pytest.raises(ValueError, match="no such grip"):
            plan(spec, wrong)
    # Lever arm against the compiled model, and its two parts.
    stage = Stage(spec)
    body = stage.data.body("obj_1")
    R = body.xmat.reshape(3, 3)
    for r in rows:
        gap = (body.xipos - (body.xpos + R @ r["grip"]["point_m"]))[:2]
        axis = (R @ r["grip"]["axis"])[:2]
        assert r["lever_m"] == pytest.approx(np.linalg.norm(gap), abs=1e-6)
        assert np.hypot(r["along_m"], gap @ axis) == pytest.approx(r["lever_m"], abs=1e-5)
        assert r["shift_m"] in SHIFTS


def test_an_upright_target_can_be_held_elsewhere():
    """Another face changes the hand only. Goal heading and the upright rule stay as they are."""
    spec = layout("as02_a")
    side = next(r for r in survey(spec)["rows"] if not r["why"] and abs(r["grip"]["axis"][0]) > 0.9)
    env, info, _, _ = carried(spec, side["grip"])
    assert info["reason"] == "placed" and abs(info["final_yaw_err"]) < np.radians(2)
    assert not env.task.fallen and "start" not in info and used(env.r.cfg) == side["grip"]
    assert env.r.grasp.width == pytest.approx(0.05)


# Settling ---------------------------------------------------------------------


@pytest.mark.parametrize("key,side", [("as01_u", "pitch-90"), ("as01_u", "roll+90"), ("as02_c", "roll+90")])
def test_trace_only_reads_and_agrees_with_as03a(key, side):
    spec = lying(key, side)
    poses, checks = {}, []

    def both(env, steps):
        trace = GripTrace(env.r, steps)

        def tick(r):
            trace(r)
            tool, obj = r.data.body("end_effector_link"), r.data.body("obj_1")
            R = tool.xmat.reshape(3, 3).T
            poses[r.tick] = R @ (obj.xipos - tool.xpos), R @ obj.xmat.reshape(3, 3)
            if trace.begin < r.tick <= trace.end and r.tick % 53 == 0:
                full = sample(r, "")
                pads = [h for h in full["contacts"] if h["other"] in ("link6", "link7") and h["eta"] is not None]
                checks.append((sorted(h["eta"] for h in pads), sorted(c[1] for c in trace.contacts),
                               full["normal_N"]["link6"] + full["normal_N"]["link7"], sum(c[2] for c in trace.contacts)))

        tick.trace = trace
        return tick

    plain = carried(spec)
    env, info, motion, seen = carried(spec, watch=both)
    assert motion == plain[2] and info == plain[1]  # watching changes nothing
    trace = seen.trace
    assert len(checks) > 40 and any(a for a, *_ in checks)
    for mine, theirs, a, b in checks:
        assert mine == theirs and a == pytest.approx(b, abs=1e-12)
    # Measured from the last pose before closing, in the hand, at the CoM.
    p0, R0 = poses[trace.begin]
    assert [r[0] for r in trace.rows] == list(range(ROW, trace.marks["hold"] + 1, ROW))
    for at, mm, degrees, eta in trace.rows:
        p, R = poses[trace.begin + at]
        assert mm == pytest.approx(np.linalg.norm(p - p0) * 1000, abs=1e-9)
        turn = np.degrees(np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1)))
        assert degrees == pytest.approx(turn, abs=1e-6) and (eta is None or 0 <= eta <= 1 + 1e-9)
    out = trace.summary()
    assert [trace.marks[k] for k in ORDER] == sorted(trace.marks.values()) and all(out["ends"].values())
    if key == "as02_c":  # slid out of the hand: the graph has to say so
        assert out["ends"]["lift"][0] > 50 and out["max_eta"] == pytest.approx(1) and out["hold_normal_N"] < 0.1
    else:
        assert out["hold_normal_N"] <= out["max_normal_N"]


def test_a_longer_arm_along_one_face_turns_more():
    """Same face, height and opening. Only the place along it differs, and success alone would hide how much."""
    spec, seen = lying("as01_u", "roll+90"), {}
    rows = [r for r in survey(spec)["rows"] if not r["why"] and abs(r["shift_m"]) == pytest.approx(0.006)]
    assert len(rows) == 2 and rows[0]["height_m"] == pytest.approx(rows[1]["height_m"])
    for row in rows:
        trace = carried(spec, row["grip"], lambda env, steps: GripTrace(env.r, steps))[3]
        seen[row["along_m"]] = trace.at("hold")[1]
    assert seen[min(seen)] < 2 < 20 < seen[max(seen)] and min(seen) < 0.002 < 0.012 < max(seen)


# Bench ------------------------------------------------------------------------


def test_the_chosen_grip_is_the_one_that_runs(ui, run_log):  # noqa: F811
    with pytest.raises(ValueError, match="대상"):
        ui.command(["study"])
    ui.show(Stage(lying("as01_u", "pitch-90")).check())
    assert ui.hud()["lab"]["study"] is None
    ui.poll()
    assert ui.search is None  # nothing is computed before somebody looks
    ui.command(["study"])
    with pytest.raises(ValueError, match="계산"):
        ui.command(["grip", 1])
    rows = looked(ui)
    lab = ui.hud()["lab"]
    study = lab["study"]
    good, bad = ([r for r in rows if bool(r["why"]) == b] for b in (False, True))
    assert study["auto"] == good[0]["id"] and study["choice"] == 0 and len(study["rows"]) == len(rows)
    assert {r["why"] for r in study["rows"]} <= {"", "손가락 충돌", "경로 충돌", "안 닿음", "폭 초과"}
    json.dumps(lab, allow_nan=False)

    ui.command(["grip", bad[0]["id"]])
    assert not ui.hud()["lab"]["runnable"] and "탈락" in ui.notice
    ui.handle("pause")
    assert "실행 불가" in ui.notice and bad[0]["why"] in ui.notice and ui.state == EDIT and not ui.busy

    chosen = good[-1]
    ui.command(["grip", chosen["id"]])
    lab = ui.hud()["lab"]
    assert lab["runnable"] and lab["recordable"]
    seen = []
    for cmd in ("pause", ["retry"]):
        ui.command(cmd)
        finish(ui)
        assert used(ui.env.r.cfg) == chosen["grip"]
        seen.append(ui.run["motion_sha256"])
    trace = ui.hud()["lab"]["study"]["trace"]
    assert seen[0] == seen[1] and trace["title"] == f"후보 {chosen['id']}" and len(trace["rows"]) == 54
    assert "법선력" in trace["text"] and "η" in trace["text"] and "여유" not in trace["text"]
    end = run_log()[-1]
    assert end["grip"] == chosen["grip"] and end["settling"]["ends"]["hold"] == list(ui.trace.at("hold"))
    ui.command("reset")
    assert ui.choice == chosen["id"] and ui.trace and ui.hud()["lab"]["study"]["trace"]["contacts"] == []
    ui.command(["grip", 0])
    assert ui.choice is None and ui.label() == "스크립트"

    ui.command(["grip", chosen["id"]])
    ui.command(["select", "obj_1"])
    ui.command(["turn", 10])  # another layout, so nothing of the old one is left
    assert ui.choice is ui.trace is ui.found is None
    looked(ui)
    ui.command(["study"])
    assert ui.hud()["lab"]["study"] is None


def test_an_old_search_never_reaches_a_new_layout(ui):
    ui.show(Stage(layout("as02_a")).check())
    ui.command(["select", "obj_1"])
    ui.command(["study"])
    ui.poll()
    old = ui.search
    ui.command(["turn", 10])
    old[1].result(timeout=60)
    ui.poll()  # drops the old one and starts the next
    assert ui.found is None and ui.search[0] == ui.stage.sha256 != old[0]
    looked(ui)
    assert ui.studied()["auto"] == 0  # an upright target keeps its registered grasp until one is chosen
    ui.command(["grip", ui.found["rows"][3]["id"]])
    assert ui.hud()["lab"]["recordable"]
    ui.command("pause")
    finish(ui)
    assert ui.run["reason"] == "placed" and ui.trace.title == f"후보 {ui.choice}"
    ui.command("reset")
    ui.command(["lift", 40])
    assert not looked(ui) and "안착" in ui.found["note"]


def test_a_model_never_uses_a_grip(ui, monkeypatch, run_log):  # noqa: F811
    spec = lying("as02_a", "flipped")
    shelf = Shelf(layout("as02_a"))
    monkeypatch.setattr(bench_policy, "package_options", lambda: iter(shelf.rows))
    shelf.add("first")
    ui.scan()
    ui.show(Stage(spec).check())
    ui.command(["study"])
    ui.command(["grip", next(r["id"] for r in looked(ui) if not r["why"])])
    ui.command(["controller", FIRST])
    ui.command("pause")
    ready(ui)
    while ui.state == FALL and not ui.paused:
        ui.follow(50)
    assert ui.state == RUN and used(ui.env.r.cfg) is None and ui.trace is None
    ui.advance()
    assert ui.studied()["trace"] is None and run_log()[0]["grip"] is None
    ui.command("reset")
    ui.command(["controller", SCRIPT])


# Window -----------------------------------------------------------------------


@pytest.mark.engine
def test_window_shows_grips_and_settling(tmp_path, monkeypatch, run_log):  # noqa: F811
    from bench_probe import studio

    from studio import Studio

    OUT.mkdir(parents=True, exist_ok=True)
    (tmp_path / "scenes").mkdir()
    scene_spec.save(lying("as01_u", "roll+90", yaw=0.5), tmp_path / "scenes/lying.json")
    app = Studio(tmp_path / "session")
    ui = app.bench = Workbench(tmp_path / "scenes", tmp_path / "episodes")
    tight = {}

    def fits(where):
        desk.tick(3)
        tight[where] = desk.probe["tight"]

    with studio(app, tmp_path, monkeypatch) as desk:
        app.switch(desk.link, "bench")
        desk.tick(3)
        assert "study" in desk.probe["disabled"] and desk.probe["cards"] == [True, False]
        desk.do("file", "lying")
        desk.do("press", "open")
        desk.tick(3)
        world = desk.probe["world"]
        desk.do("key", "G")
        assert ui.study and desk.probe["cards"] == [False, True]
        fits("searching")
        desk.until(lambda: ui.found, limit=3000)
        fits("listed")
        desk.do("photo", str(OUT / "candidates.png"))
        rows = ui.found["rows"]
        by = {r["id"]: r for r in rows}
        assert f"후보 {len(rows)}곳" in desk.probe["info"] and "기본" in desk.probe["info"]
        assert desk.probe["hands"] == 3  # one gripper, however many grips there are

        def reachable(want):
            """A marker that is not hidden behind another one on this screen."""
            for r in rows:
                if bool(r["why"]) == want:
                    desk.do("aim", r["id"], False)
                    if desk.probe["near"] == r["id"]:
                        return r
            raise AssertionError("no such marker")

        bad = reachable(True)
        assert "탈락   " + bad["why"] in desk.probe["info"] and f"{bad['lever_m'] * 1000:.1f} mm" in desk.probe["info"]
        assert desk.probe["hands"] == 3 and ui.choice is None
        fits("refused")
        desk.do("photo", str(OUT / "refused.png"))
        passing, chosen = {r["id"] for r in rows if not r["why"]}, set()
        for r in rows:  # grips drawn on top of each other are reached by pressing again
            for _ in range(0 if r["why"] else 6):
                if r["id"] in chosen:
                    break
                desk.do("aim", r["id"], True)
                chosen.add(ui.choice)
        assert passing <= chosen
        desk.do("press", "usual")
        assert ui.choice is None
        good = reachable(False)
        desk.do("aim", good["id"], True)
        assert ui.choice == good["id"] and by[ui.choice] is good and "선택" in desk.probe["info"]
        before = ui.stage.sha256
        for key in ("Delete", "W", "X"):
            desk.do("key", key)
        assert ui.stage.sha256 == before and ui.stage.names == ["obj_1"]
        fits("chosen")
        desk.do("photo", str(OUT / "chosen.png"))

        desk.do("press", "run", n=1)
        desk.until(lambda: ui.state == RUN, limit=5000)
        rigid = []
        for at in ("lift", "hold"):
            desk.until(lambda at=at: ui.r.tick >= ui.trace.begin + ui.trace.marks[at] - 100, limit=5000)
            desk.do("key", "Space")
            fits(at)
            assert ui.paused and desk.probe["hands"] == 0 and desk.probe["held"]
            link = ui.r.data.body("link5")
            T = link.xmat.reshape(3, 3).T
            rigid.append(T @ (tf.godot_to_world(desk.probe["held"][0]) - link.xpos))
            desk.do("photo", str(OUT / f"{at}.png"))
            desk.do("key", "Space")
        np.testing.assert_allclose(rigid[0], rigid[1], atol=2e-5)  # fixed in the hand, not in the room
        desk.until(lambda: ui.env.done, limit=5000)
        fits("finished")
        assert "유지" in desk.probe["numbers"] and "η" in desk.probe["numbers"] and desk.probe["held"] is None
        desk.do("key", "R")
        fits("after")
        desk.do("photo", str(OUT / "after.png"))
        desk.do("press", "usual")
        assert ui.choice is None
        desk.do("press", "study")
        assert not ui.study and desk.probe["cards"] == [True, False] and desk.probe["hands"] == 0
        assert desk.probe["world"] == world and desk.probe["sees_ghost"] == 1
    assert not any(tight.values()), tight
    assert run_log()[-1]["settling"]
