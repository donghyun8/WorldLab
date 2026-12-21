import socket

import numpy as np
import pytest

from core.ipc import Link, ProtocolError, connect
from robot_lab import RobotLab
from studio import Studio


def test_studio_requires_committed_view_and_matching_ack(monkeypatch):
    with socket.socket() as sock:
        scene = {"scene_revision": 1}
        link = Link(sock, scene, 1)
        link.studio = True
        with pytest.raises(ProtocolError):
            link.enter_studio(scene, "gravity")
        link.phase = "committed_response"
        link.last_good = {"request_id": "1"}
        link.presented = (link.last_good, None, None)
        link.serial = 1
        monkeypatch.setattr(link, "_exchange", lambda msg: dict(msg, serial="1"))
        with pytest.raises(ProtocolError, match="acknowledgement"):
            link.enter_studio({"scene_revision": 2}, "gravity")
        assert link.scene is scene and sock.fileno() == -1


@pytest.mark.engine
def test_switch_and_resume_worlds(tmp_path):
    app = Studio(tmp_path)
    try:
        with connect(
            app.work.bench.cfg,
            renderer="forward_plus",
            gameplay=True,
            studio=True,
            timeout=25,
        ) as link:

            def step():
                assert app.tick(link, 0.016)

            step()
            pid = link.engine_pid
            initial = app.work.view
            assert app.work.cmd["studio"]["mode"] == "explore"
            assert app.work.cmd["studio"]["cap"] == 144
            original = app.work.bench.world.data.qpos.copy()
            with pytest.raises(ProtocolError):
                app.switch(link, "unknown")
            app.switch(link, "gravity")
            assert link.presented is None
            step()
            app.gravity.command("play")
            step()
            step()
            saved = app.gravity.lab.snap
            assert saved.simulation_tick > 0
            app.switch(link, "robot")
            assert not app.gravity.lab.running
            step()
            app.robot.command("pick")
            step()
            step()
            step()
            tick = app.robot.r.tick
            assert tick > 0
            for room in ("gravity", "robot", "sensor", "build", "explore"):
                app.switch(link, room)
                step()
                assert link.engine_pid == pid
                if room == "sensor":
                    assert app.work.cmd["shown"]["mounted"]
                if room == "build":
                    assert app.work.cmd["editing"]
                assert app.gravity.lab.snap is saved
                assert app.robot.r.tick == tick and app.robot.paused
            assert app.work.view == initial
            np.testing.assert_array_equal(app.work.bench.world.data.qpos, original)
    finally:
        app.close()


def test_drag_targets_are_independent_and_reset_preserves_both():
    lab = RobotLab()
    # Godot X=-Y, Z=-X. Goal and pick on opposite sides of the base.
    pick = [1.30, 0.9525, 0.925]
    drop = [1.08, 0.9525, 0.925]
    custom = lab.rebuild(["move", "block", pick])
    assert custom.area["goal"] == lab.area["goal"]
    custom = custom.rebuild(["move", "goal", drop])
    assert custom.area["block"] != lab.area["block"]
    assert custom.layout.edited and not custom.area["trained"]
    np.testing.assert_allclose(
        custom.r.data.body("block").xpos, [-0.925, -1.30, 0.9726]
    )
    ring = next(o for o in custom.scene["objects"] if o["id"] == "placement_ring")
    np.testing.assert_allclose(ring["position_m"], [-0.925, -1.08, 0.95275])
    assert ring["role"] == "Visual Only"
    custom.command("step")
    with pytest.raises(ValueError):
        custom.rebuild(["move", "block", pick])
    reset = custom.rebuild("reset")
    assert reset.editable() and reset.area == custom.area
    assert reset.rebuild("shuffle").layout.seed == 5301


def test_robot_edit_rejections_leave_scene_untouched():
    lab = RobotLab()
    saved = lab.r.data.qpos.copy()
    for cmd in (
        ["move", "block", lab.area["goal"]],
        ["move", "goal", [1, 1, 1.6]],
        ["move", "block", [np.nan, 0, 0]],
        ["move", "arm", lab.area["goal"]],
        ["model", "../unknown.pt"],
    ):
        with pytest.raises(ValueError):
            lab.rebuild(cmd)
    np.testing.assert_array_equal(saved, lab.r.data.qpos)
    assert lab.editable() and lab.model is None


def test_robot_saved_bc_switch_keeps_layout_and_observation_contract():
    lab = RobotLab()
    keys = {m.key for m, _, _ in lab.options}
    if not {"D/E2/0", "D/E3C/0"} <= keys:
        pytest.skip("local P1-D checkpoints required")
    lab = lab.rebuild(["move", "goal", [1.08, 0.9525, 0.925]])
    for key, gt in (("D/E2/0", False), ("D/E3C/0", True)):
        runner = lab.rebuild(["model", key])
        assert ("privileged" in runner.obs) == gt and runner.area == lab.area
        runner.command("step")
        assert runner.r.tick == 50 and runner.paused
        manual = runner.rebuild(["model", ""])
        assert manual.area == lab.area and manual.model is None
        runner.close()
