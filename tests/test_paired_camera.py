import json
from dataclasses import replace

import numpy as np
import pytest

from core.ipc import ProtocolError, connect
from sdk.demonstrate import Expert
from sdk.paired_camera import CAMERAS, GOAL, pair_request, paired_camera, visual_scene
from sdk.pick import PickEnv, Reset
from sdk.rgb_pair_io import SHAPE, Buffer, storage_bytes, validate
from sensors.camera import capture


@pytest.mark.engine
def test_pair_episode_atomic_and_replayed(tmp_path):
    from sdk.episode_io import inventory
    from sdk.episodes import audit, record
    from sdk.rgb_pair_io import PAIR

    with pytest.raises(OSError):
        record(tmp_path, camera=PAIR, horizon=2, budget=1000)
    path = record(tmp_path, camera=PAIR, horizon=2)
    assert audit(path)["reason"] == "time_limit"
    assert (path / "rgb.npy").is_file() and not list(path.glob("*.png"))
    headers = json.loads((path / "cameras.json").read_bytes())
    headers[1]["preview"]["T_optical_from_world"][0][3] += 0.01
    (path / "cameras.json").write_text(json.dumps(headers))
    (path / "manifest.json").write_text(json.dumps(inventory(path)))
    with pytest.raises(ValueError, match="pose mismatch"):
        audit(path)


def test_visual_only_ring():
    with PickEnv(profile=Reset(0.02, 0.15, independent=True)) as e:
        e.reset(seed=5100)
        scene = visual_scene(e)
        ring = scene["objects"][-1]
        assert ring["role"] == "Visual Only" and ring["id"] == GOAL
        assert all(o["id"] != GOAL for o in e.r.cfg["objects"])
        assert len(scene["objects"]) == len(e.r.cfg["objects"]) + 1
        np.testing.assert_array_equal(ring["position_m"][:2], e.task.goal[:2])
        r = np.linalg.norm(ring["vertices_m"], axis=1)
        assert min(r) > np.linalg.norm(e.r.obj["size_m"][:2]) / 2
        fixed = e.r.observe("preview")
        with pytest.raises(ProtocolError):
            capture(
                None,
                e.r.observe("wrist"),
                pair_request(scene, e.uid),
                second=replace(fixed, simulation_tick=1),
            )


def test_pair_buffer_integrity(tmp_path):
    buf = Buffer(3)
    assert buf.pixels.nbytes == storage_bytes(3)
    tag = dict(episode_id="ep", cameras=list(CAMERAS), modalities=["rgb"])
    views = {}
    for j, c in enumerate(CAMERAS):
        t = dict(
            tag, camera_id=c, request_id="1", scene_revision="8", simulation_tick="0"
        )
        views[c] = (
            {"rgb": np.full(SHAPE, j, np.uint8)},
            dict(tag=t, time_ns=0, K=[], T_optical_from_world=[]),
        )
    with pytest.raises(ValueError):
        buf.append({"preview": views["preview"]})
    rows = [dict(sensor_sha256=buf.append(views))]
    meta = dict(tag=tag, episode_id="ep", scene=dict(scene_revision=8))
    buf.write(tmp_path)
    headers = validate(tmp_path, meta, rows)
    headers[0]["preview"]["tag"]["simulation_tick"] = "50"
    (tmp_path / "cameras.json").write_text(json.dumps(headers))
    with pytest.raises(ValueError, match="identity"):
        validate(tmp_path, meta, rows)
    buf.write(tmp_path)
    with (tmp_path / "rgb.npy").open("r+b") as f:
        f.seek(-1, 2)
        f.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        validate(tmp_path, meta, rows)


@pytest.mark.engine
def test_paired_matches_single_and_rgb():
    with PickEnv(profile=Reset(0.02, 0.15, independent=True)) as e:
        e.reset(seed=5100)
        scene = visual_scene(e)
        initial = {k: e.r.observe(k) for k in CAMERAS}
        with paired_camera(e, audit=True) as read:
            full = read()
            with pytest.raises(ProtocolError, match="stale snapshot"):
                read()
        assert len({m["sensor"]["pid"] for _, m in full.values()}) == 1
        with paired_camera(e) as read:
            rgb = read()
            e.step(Expert(e)()[1])
            later = read()
        for cam in CAMERAS:
            cfg = pair_request(scene, e.uid, True)
            cfg["tag"]["camera_id"] = cam
            with connect(
                scene, renderer="forward_plus", worker=True, timeout=30
            ) as link:
                arrays, _ = capture(link, initial[cam], cfg)
            for key, val in arrays.items():
                np.testing.assert_array_equal(val, full[cam][0][key])
            assert set(rgb[cam][0]) == {"rgb"}
            np.testing.assert_array_equal(rgb[cam][0]["rgb"], arrays["rgb"])
            assert np.count_nonzero(arrays["instance_id"] == cfg["ids"][GOAL]) > 0
            assert later[cam][1]["tag"]["simulation_tick"] == "50"


@pytest.mark.engine
@pytest.mark.parametrize("fault", ["wrong_tag", "missing_pass", "wrong_pose"])
def test_entire_pair_rejected(fault, monkeypatch):
    with PickEnv(profile=Reset(0.02, 0.15, independent=True)) as e:
        e.reset(seed=5100)
        scene = visual_scene(e)
        with connect(scene, renderer="forward_plus", worker=True, timeout=30) as link:
            exchange = link._exchange

            def damaged(*args):
                reply = exchange(*args)
                secondary = reply["additional"]["preview"]
                if fault == "wrong_tag":
                    secondary["passes"]["rgb"]["tag"]["camera_id"] = "wrist"
                elif fault == "wrong_pose":
                    secondary["capture_pose"]["origin"][0] += 0.01
                else:
                    secondary["passes"].pop("rgb")
                return reply

            monkeypatch.setattr(link, "_exchange", damaged)
            with pytest.raises(ProtocolError):
                capture(
                    link,
                    e.r.observe("wrist"),
                    pair_request(scene, e.uid),
                    second=e.r.observe("preview"),
                )
            assert (
                link.last_good is None
                and link.last_tick == -1
                and link.failure["incomplete"]
            )
