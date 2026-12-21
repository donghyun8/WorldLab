"""A2. No changes to the original A1 or P1-E fixtures."""

import json
import math
import os
import shutil
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

import robot_lab
from core import ipc
from sdk.domain_diff import Domain, conditions, sector_distance
from sdk.policy_package import (
    CHECKS,
    COVERAGE,
    WEIGHTS,
    Registry,
    canonical,
    digest,
    validate,
)
from studio import Studio


@pytest.mark.parametrize(
    "point,expected",
    [
        ((1.2, 1.6), 0),
        ((0, 0), 1),
        ((0.3, 0.4), 0.5),
        ((3, 4), 3),
        ((1.25, -0.6), 0.6),
        ((-0.3, 1.9), 0.3),
        ((-3, 0), math.sqrt(10)),
        ((2.3, -0.4), 0.5),
        ((0.7, -0.4), 0.5),
        ((0, 1), 0),
    ],
)
def test_sector(point, expected):
    assert sector_distance(
        point, {"radius_m": [1, 2], "yaw_rad": [0, math.pi / 2]}
    ) == pytest.approx(expected, abs=1e-14)


def test_seam_and_independent_dense_boundary():
    s = {"radius_m": [0.185, 0.225], "yaw_rad": [3, 3.35]}
    assert sector_distance((-0.21, 0), s) == 0
    angle = np.linspace(3, 3.35, 20001)
    radii = np.linspace(0.185, 0.225, 20001)
    boundary = np.concatenate(
        [r * np.exp(1j * angle) for r in s["radius_m"]]
        + [radii * np.exp(1j * a) for a in s["yaw_rad"]]
    )
    for xy in np.random.default_rng(17).uniform(-0.3, 0.3, (100, 2)):
        if (
            0.185 <= np.linalg.norm(xy) <= 0.225
            and 3 <= np.angle(complex(*xy)) % (2 * np.pi) <= 3.35
        ):
            continue
        assert abs(sector_distance(xy, s) - np.min(abs(boundary - complex(*xy)))) < 2e-6


def region(name, x):
    span = {"radius_m": [x, x + 0.1], "yaw_rad": [-0.1, 0.1]}
    return {
        "id": name,
        "independent": True,
        "block": dict(span, color="ffc233", mass_kg=0.025),
        "goal": span,
        "lighting": {"sun": 2.5},
        "contact_policy": "test",
        "pair_friction": {"target_12": [0.8, 0.8, 0, 0, 0]},
    }


def test_disconnected_and_joint_regions():
    a, b = region("one", 1), region("two", 2)
    actual = conditions(a)
    demo = [{"seed": i, "block": [i, 0], "goal": [i, 0]} for i in (1, 2)]
    domain = Domain([a, b], demo)
    diff = domain.inspect((1, 0), (2, 0), actual)
    assert diff["status"] == "outside" and diff["nearest_demo_dist"] == 1
    assert diff["distance_m"] == pytest.approx(0.9)
    assert domain.inspect((1.5, 0), (1.5, 0), actual)["distance_m"] == pytest.approx(
        0.4 * math.sqrt(2)
    )
    b["lighting"]["sun"] = 1
    assert domain.inspect((2, 0), (2, 0), actual)["differences"] == ["lighting"]
    assert domain.inspect((2, 0), (2, 0), conditions(b))["status"] == "inside"
    assert Domain().inspect((1, 0), (1, 0), actual)["nearest_demo_dist"] is None


@pytest.mark.parametrize(
    "key", ["mass_kg", "color", "lighting", "pair_friction", "contact_policy"]
)
def test_no_cross_region_condition_splicing(key):
    a, b = region("a", 1), region("b", 2)
    actual = deepcopy(conditions(a))
    alternate = {
        "mass_kg": 0.08,
        "color": "777777",
        "lighting": {"sun": 1.0},
        "pair_friction": {"target_12": [0.4, 0.4, 0, 0, 0]},
        "contact_policy": "other",
    }[key]
    (b["block"] if key in ("mass_kg", "color") else b)[key] = alternate
    actual[key] = alternate
    assert Domain([a, b]).inspect((2, 0), (2, 0), actual)["status"] == "inside"
    assert Domain([a, b]).inspect((1, 0), (1, 0), actual)["differences"] == [key]


def test_compiled_friction_and_collision_rejection(monkeypatch):
    from sdk.layout import Reset

    cfg = Reset(pad_mu=(0.08, 0.08), table_mu=(0.45, 0.45)).sample(
        np.random.default_rng(3)
    )
    r = robot_lab.Manipulator(cfg)
    assert r.obj["friction"][0] == 0.8
    f = robot_lab.actual_conditions(r)["pair_friction"]
    assert f["target_12"][0] == 0.45 and f["link6_0"][0] == 0.08 and len(f) == 7
    initial = r.data.qpos.copy()
    # A contact against a non-support obstacle must invalidate the provisional edit.
    r.geom_entities["target_12"] = "obstacle"
    with pytest.raises(ValueError, match="collision"):
        robot_lab.validate_path(r)
    assert r.tick == 0 and np.array_equal(r.data.qpos, initial)


@pytest.fixture(scope="module")
def models():
    reg = Registry()
    items = reg.scan()
    assert not reg.errors
    if "package/omx-dual-17/1.1.0" not in items:
        pytest.skip("local ACT packages required")
    return items


@pytest.mark.parametrize("view", ["dual", "wrist", "hold150"])
def test_verified_samples_and_fallback(models, view):
    key = f"package/omx-{view}-17/"
    old, _ = validate(models[key + "1.0.0"].path, retain=True)
    new, _ = validate(models[key + "1.1.0"].path, retain=True)
    assert old[WEIGHTS] == new[WEIGHTS] and COVERAGE not in old
    assert old["provenance.json"] == new["provenance.json"]
    if view == "hold150":
        assert (
            COVERAGE not in new and new["training_envelope.json"]["status"] == "unknown"
        )
        return
    rows = new[COVERAGE]["samples"]
    assert len(rows) == 150
    # Independent replay of the frozen P1-E randomization, not the migration calculation.
    for row in rows:
        rng = np.random.default_rng(row["seed"])
        for role, sign in [("block", -1), ("goal", 1)]:
            radius = 0.205 + rng.uniform(-0.02, 0.02)
            angle = sign * (0.34 + rng.uniform(-0.15, 0.15))
            np.testing.assert_allclose(
                row[role],
                radius * np.array([np.cos(angle), np.sin(angle)]),
                atol=1e-15,
                rtol=0,
            )
    region = new["training_envelope.json"]["regions"][0]
    assert (
        Domain(old["training_envelope.json"]["regions"]).inspect(
            rows[0]["block"], rows[0]["goal"], conditions(region)
        )["status"]
        == "partial"
    )


def test_coverage_tamper_and_optional(models, tmp_path):
    src = models["package/omx-dual-17/1.1.0"].path
    p = shutil.copytree(src, tmp_path / src.parent.name / src.name)
    data = json.loads((p / COVERAGE).read_bytes())
    sums = json.loads((p / CHECKS).read_bytes())
    data["samples"][0]["block"] = [0, 0]
    raw = canonical(data)
    (p / COVERAGE).write_bytes(raw)
    with pytest.raises(ValueError, match="checksum"):
        validate(p)
    sums[COVERAGE] = digest(raw)
    (p / CHECKS).write_bytes(canonical(sums))
    with pytest.raises(ValueError, match="outside"):
        validate(p)
    (p / COVERAGE).unlink()
    del sums[COVERAGE]
    (p / CHECKS).write_bytes(canonical(sums))
    assert COVERAGE not in validate(p)[0]


# Only instrument the disposable Godot test copy. All drawing and event handlers are production code.
PROBE = """
    if msg is Dictionary and msg.has("probe"):
        var cmd = msg.probe
        var desk = finder.desk
        if cmd[0]=="model":
            for i in desk.family.item_count:
                desk.family.select(i)
                desk.fill(i)
                for j in desk.variant.item_count:
                    if desk.variant.get_item_metadata(j)==cmd[1]:
                        desk.variant.select(j)
                        desk.load_button.pressed.emit()
                        break
                if desk.variant.get_selected_metadata()==cmd[1]:
                    break
        elif cmd[0]=="key":
            var key = InputEventKey.new()
            key.set_meta("studio_test",true)
            key.keycode = OS.find_keycode_from_string(cmd[1])
            key.pressed = true
            get_viewport().push_input(key,true)
        elif cmd[0]=="photo":
            get_viewport().get_texture().get_image().save_png(cmd[1])
        elif cmd[0]=="sun":
            get_node("Sun").light_energy=cmd[1]
        elif cmd[0]=="manual":
            desk.manual.pressed.emit()
        else:
            var event
            if cmd[0]=="motion":
                event=InputEventMouseMotion.new()
            else:
                event=InputEventMouseButton.new()
                event.button_index=MOUSE_BUTTON_LEFT
                event.pressed=cmd[0]=="down"
            event.set_meta("studio_test",true)
            event.position=Vector2(cmd[1],cmd[2])
            get_viewport().push_input(event,true)
"""
READBACK = """
        if "desk" in finder and finder.desk:
            var d=finder.desk
            ack.controls.probe=[d.status_line.text,d.bands.size(),d.nearest.text,d.reach.text,
                d.last_diff,Engine.get_frames_drawn(),Time.get_ticks_usec(),Engine.max_fps,
                [str(get_instance_id()),str(d.get_instance_id()),str(nodes.block.get_instance_id()),
                 str(sensor.views.rgb.get_instance_id()),str(sensor.views.depth.get_instance_id())],
                _read_pose(get_viewport().get_camera_3d()),_read_pose(sensor.cameras.rgb),
                xyz(nodes.placement_ring.global_position),get_window().mode,
                get_window().mode in [Window.MODE_FULLSCREEN,Window.MODE_EXCLUSIVE_FULLSCREEN],
                finder.selected,sensor.generation]
"""


@pytest.mark.engine
def test_native_overlay_drag_and_fallback(models, tmp_path, monkeypatch):
    src = ipc.ROOT / "godot"
    copy = shutil.copytree(
        src, tmp_path / "godot", ignore=shutil.ignore_patterns(".godot")
    )
    # During slow model loads Windows may deliver desktop events to the test
    # window. Only the synthetic inputs belong to this deterministic replay.
    finder = copy / "finder.gd"
    handler = "func _input(e: InputEvent) -> void:"
    finder.write_text(
        finder.read_text(encoding="utf8").replace(
            handler, handler + '\n    if not e.has_meta("studio_test"):\n        return'
        ),
        encoding="utf8",
    )
    main = copy / "main.gd"
    text = main.read_text(encoding="utf8")
    marker = '    if msg is Dictionary and msg.has("studio_enter"):'
    ack = "        outgoing = (JSON.stringify(ack,"
    assert text.count(marker) == 1 and text.count(ack) == 1
    main.write_text(
        text.replace(marker, PROBE + marker).replace(ack, READBACK + ack),
        encoding="utf8",
    )
    monkeypatch.setattr(ipc, "ROOT", tmp_path)
    app = Studio(tmp_path / "session")
    output = Path(os.getenv("WORLDLAB_A2_SCREENSHOTS", tmp_path))
    calls = []
    real = robot_lab.validate_path

    def log_path(r):
        start = time.perf_counter()
        result = real(r)
        calls.append(time.perf_counter() - start)
        return result

    monkeypatch.setattr(robot_lab, "validate_path", log_path)
    try:
        with ipc.connect(
            app.work.bench.cfg,
            renderer="forward_plus",
            timeout=25,
            gameplay=True,
            studio=True,
        ) as link:
            assert app.tick(link, 0.016)
            app.switch(link, "robot")
            exchange = link._exchange
            probe = []
            pending = []
            identity = []

            def send(msg, *args, **kwargs):
                if pending and "physics_ui" in msg:
                    msg["probe"] = pending.pop()
                reply = exchange(msg, *args, **kwargs)
                if isinstance(reply, dict) and "probe" in reply.get("controls", {}):
                    probe[:] = reply["controls"]["probe"]
                    if identity:
                        assert probe[8] == identity
                    else:
                        identity.extend(probe[8])
                    np.testing.assert_allclose(
                        probe[11], app.robot.area["goal"], atol=2e-7, rtol=0
                    )
                return reply

            monkeypatch.setattr(link, "_exchange", send)

            def step(*cmd, n=6):
                if cmd:
                    pending.append(cmd)
                for _ in range(n):
                    assert app.tick(link, 0.016)
                assert not pending

            def photo(name):
                step("photo", str((output / (name + ".png")).resolve()))

            def choose(key):
                step("model", key)
                assert app.robot.model.key == key
                print("DESK", key, probe, flush=True)

            def unknown():
                assert (
                    probe[0] == "Unknown (학습 영역 정보 없음)"
                    and probe[1] == 0
                    and "Unknown" in probe[2]
                )

            step()
            unknown()
            print(
                "VIEWPORT",
                identity,
                "window mode",
                probe[12],
                "fullscreen",
                probe[13],
                flush=True,
            )
            if os.getenv("WORLDLAB_INTERACTIVE") == "1":
                assert probe[13]

            def cameras(main, inset):
                assert (app.robot.main_camera, app.robot.camera) == (main, inset)
                for name, view in [(main, probe[9]), (inset, probe[10])]:
                    expected = app.robot.r.observe(name).preview.godot(
                        engine_camera=True
                    )
                    for field in expected:
                        np.testing.assert_allclose(
                            view[field], expected[field], rtol=0, atol=1e-6
                        )

            cameras("preview", "wrist")
            original = link.last_good.copy()
            generation = probe[15]
            step("key", "C")
            cameras("wrist", "preview")
            assert probe[15] == generation + 1
            photo("swapped")
            step("key", "2")
            step("key", "V")
            cameras("wrist", "wrist")
            assert probe[14] == 1 and probe[15] == generation + 2
            step("key", "1")
            step("key", "M")
            cameras("preview", "wrist")
            step("motion", 1700, 180)
            step("down", 1700, 180)
            step("up", 1700, 180)
            cameras("wrist", "preview")
            step("key", "C")
            cameras("preview", "wrist")
            assert link.last_good == original and app.robot.r.tick == 0
            choose("package/omx-dual-17/1.1.0")
            assert (
                probe[1] == 2
                and probe[4]["status"] == "inside"
                and probe[4]["demo_seed"] is not None
            )
            photo("inside")
            step("sun", 1.5)
            assert probe[4]["differences"] == ["lighting"]
            step("sun", 2.5)
            assert probe[4]["status"] == "inside"

            def sample(mode):
                start = probe[5:7]
                for i in range(200):
                    if mode == "drag":
                        step("motion", 837 + i % 60, 723, n=1)
                    else:
                        step(n=1)
                fps = (probe[5] - start[0]) * 1e6 / (probe[6] - start[1])
                print("DRAW", mode, "fps", fps, "cap", probe[7], flush=True)

            sample("idle")
            step("down", 1008, 716)
            sample("drag")
            step("motion", 837, 723)
            print("DRAG", probe, flush=True)
            assert (
                len(calls) == 1
                and probe[4]["status"] == "outside"
                and probe[4]["block_m"] > 0
            )
            assert app.robot.r.tick == 0 and not app.robot.layout.edited
            photo("drag")
            step("up", 837, 723)
            deadline = time.monotonic() + 20
            while app.pending and time.monotonic() < deadline:
                step(n=1)
            step()
            print("RELEASE", probe, calls, flush=True)
            assert (
                len(calls) == 2
                and app.robot.layout.edited
                and probe[3] == "기구학적 접근 가능"
            )
            assert app.robot.r.tick == 0 and probe[4]["block_m"] > 0
            photo("outside")
            step("key", "C")
            cameras("wrist", "preview")
            step("key", "N")
            cameras("wrist", "preview")
            assert app.robot.r.tick == 50
            step("key", "R")
            cameras("wrist", "preview")
            assert app.robot.r.tick == 0
            step("key", "C")
            cameras("preview", "wrist")
            choose("package/omx-hold150-17/1.1.0")
            unknown()
            photo("unknown")
            choose("package/omx-wrist-17/1.1.0")
            assert probe[1] == 2 and probe[4]["demo_seed"] is not None
            choose("D/E2/0")
            unknown()
            choose("package/omx-dual-17/1.0.0")
            assert probe[1] == 2 and "Unknown" in probe[2]
            step("manual")
            unknown()
            assert len(calls) == 2
            # Inject an unexpected collision, not an IK error or a UI-only rejection.
            saved = app.robot

            def blocked(r):
                r.geom_entities["target_12"] = "obstacle"
                return real(r)

            monkeypatch.setattr(robot_lab, "validate_path", blocked)
            step("down", 1082, 686)
            step("motion", 1040, 645)
            step("up", 1040, 645)
            deadline = time.monotonic() + 20
            while app.pending and time.monotonic() < deadline:
                step(n=1)
            step()
            assert app.robot is saved and probe[3].startswith("접근 불가")
            print("REJECT", probe, flush=True)
            photo("rejected")
            monkeypatch.setattr(robot_lab, "validate_path", real)
            step("down", 1082, 686)
            step("motion", 1040, 645)
            step("up", 1040, 645)
            deadline = time.monotonic() + 20
            while app.pending and time.monotonic() < deadline:
                step(n=1)
            step()
            assert app.robot.area["goal"] != saved.area["goal"]
            print("PERSISTED", probe[8], "ring", probe[11], "revision", link.revision)
            photo("goal")
    finally:
        app.close()
