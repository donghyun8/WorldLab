"""GPU acceptance run. One row of B_METRIC per capture, even on numerical failure."""
import base64
from io import BytesIO
import json
import math
import subprocess

import numpy as np
from PIL import Image
import pytest

from b_reference import cast, PROBES, projection_metrics
from core import scene, transforms as tf
from core.ipc import connect
from physics.world import World
from sensors.camera import request, capture, digest
from sensors.storage import prepare, commit
from spike_b import MANIFEST, SIZES, CLIPS, BUDGET

pytestmark = pytest.mark.engine
CASES = ["boxes", "tilt", .5, 1., 2., 3.5, 5.]


def wddm(pid):
    cmd = (fr"(Get-Counter '\GPU Process Memory(pid_{int(pid)}_*)\Dedicated Usage' "
           "-ErrorAction Stop).CounterSamples | Measure-Object -Property CookedValue -Sum "
           "| Select-Object -ExpandProperty Sum")
    return int(subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", cmd],
                                       timeout=12, creationflags=subprocess.CREATE_NO_WINDOW))


def fixture_config(case, tmp_path):
    cfg = scene.load(MANIFEST)
    if case == "boxes":
        return cfg
    tilted = case == "tilt"
    angle = -math.pi/2 + (math.atan(.4) if tilted else 0)
    distance = 2.3456 if tilted else case
    cfg["scene_revision"] += 1
    cfg["objects"] = [dict(id="surface", role="Static Collision", shape="plane",
                           size_m=[12, 12], instance_id=10001, color="ff00ff",
                           position_m=[.125+distance, -.25, .75],
                           quat_xyzw=[0., math.sin(angle/2), 0., math.cos(angle/2)])]
    path = tmp_path / "plane.json"
    path.write_text(json.dumps(cfg))
    return scene.load(path)


def compare(case, cfg, size, clip, images, meta):
    width, height = size
    ids, rgb, z, points, hits = cast(cfg, width, height, clip)
    valid = ids != 0
    mask, depth = images["instance_id"], images["depth"]
    K, T = np.array(meta["K"]), np.array(meta["T_optical_from_world"])
    np.testing.assert_allclose(K, [[height,0,width/2],[0,height,height/2],[0,0,1]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(T, [[0,-1,0,-.25],[0,0,-1,.75],[1,0,0,-.125],[0,0,0,1]],
                               atol=1e-12, rtol=0)
    assert depth.dtype == np.float32 and mask.dtype == np.uint16 and images["rgb"].dtype == np.uint8
    edge = np.zeros_like(valid)
    for axis in (0, 1):
        for shift in (-1, 1):
            edge |= ids != np.roll(ids, shift, axis=axis)
    errors = np.abs(z-depth)
    cloud = tf.unproject(K, T, depth)
    metrics = dict(pixels=ids.size, valid=int(valid.sum()), edge=int(edge.sum()),
                   overlap=int((hits > 1).sum()), id_bad=int((ids != mask).sum()),
                   rgb_bad=int(np.any(images["rgb"] != rgb, axis=2).sum()),
                   z_bad_background=int((depth[~valid] != 0).sum()),
                   z_max_m=float(errors[valid].max()), z_mean_m=float(errors[valid].mean()),
                   cloud_max_m=float(np.linalg.norm(cloud[valid] - points[valid], axis=1).max()))
    if case == "boxes":
        assert set(np.unique(ids)) == {0, 1, 255, 256, 2048, 2049, 10001, 65535}
        assert metrics["overlap"] > 0 and metrics["edge"] > 0
        sensor = meta["sensor"]
        with Image.open(BytesIO(base64.b64decode(sensor["corner_png"]))) as image:
            raster = np.array(image)
        metrics.update(projection_metrics(width, height, mask, sensor["projections"],
                                          tf.project(K, T, PROBES), raster))
    else:
        assert valid.all()
        rows = (height/2 - np.arange(height) - .5)/height
        analytic = 2.3456 / (1 - .4*rows) if case == "tilt" else np.full(height, case)
        np.testing.assert_allclose(z, np.broadcast_to(analytic[:, None], z.shape), rtol=0, atol=1e-12)
    return metrics


@pytest.mark.parametrize("renderer", ["mobile", "forward_plus"])
@pytest.mark.parametrize("case", CASES)
def test_b_capture(renderer, case, tmp_path):
    cfg = fixture_config(case, tmp_path)
    world = World(cfg)
    root = tmp_path / "frames"
    remaining = BUDGET
    prepare(root, sum(w*h for w, h in SIZES)*len(CLIPS), len(SIZES)*len(CLIPS), remaining)
    with connect(cfg, timeout=15, renderer=renderer) as link:
        for size in SIZES:
            for clip in CLIPS:
                snapshot = world.observe(int(link.serial != 0))
                req = request(cfg, renderer, f"{case}-{renderer}", size, clip,
                              PROBES if case == "boxes" else ())
                images, meta = capture(link, snapshot, req)
                sensor = meta["sensor"]
                assert meta["tag"]["render_profile_id"] == digest(req["profile"])
                assert int(meta["tag"]["simulation_tick"]) == snapshot.simulation_tick
                assert int(meta["tag"]["scene_revision"]) == cfg["scene_revision"]
                assert sensor["vram_bytes"] > 0
                stats = compare(case, cfg, size, clip, images, meta)
                if case == "boxes":
                    stats["dedicated_bytes"] = wddm(sensor["pid"])
                    assert stats["dedicated_bytes"] > 0
                assert stats["id_bad"] == stats["rgb_bad"] == stats["z_bad_background"] == 0
                assert stats["z_max_m"] <= 5e-5 and stats["cloud_max_m"] <= 7e-5
                if case == "boxes":
                    for key in ("continuous_godot_px", "continuous_python_px", "raster_edge_px", "corner_center_px"):
                        assert stats[key] < .5, key
                loaded, used = commit(root, str(link.serial), images, meta, remaining)
                remaining -= used
                stats["quant_mm"] = float(np.max(np.abs(loaded["depth"].astype(float)
                                                       - images["depth"].astype(float)*1000)))
                assert np.array_equal(loaded["instance_id"], images["instance_id"])
                assert np.array_equal(loaded["rgb"], images["rgb"])
                print("B_METRIC", json.dumps(dict(renderer=renderer, case=case, size=size, clip=clip,
                      gpu_formats={k: p["formats"] for k,p in sensor["passes"].items()},
                      vram_bytes=sensor["vram_bytes"], profile=meta["tag"]["render_profile_id"], **stats)))
                assert stats["quant_mm"] <= .5


@pytest.mark.parametrize("renderer", ["mobile", "forward_plus"])
@pytest.mark.parametrize("size", SIZES)
def test_b_memory(renderer, size):
    # Independent process per sample, no diagnostic point viewport.
    cfg = scene.load(MANIFEST)
    req = request(cfg, renderer, "memory", size, CLIPS[0])
    for sample in range(3):
        world = World(cfg)
        with connect(cfg, timeout=15, renderer=renderer) as link:
            for i in range(3):
                images, meta = capture(link, world.observe(int(i > 0)), req)
            sensor = meta["sensor"]
            dedicated = wddm(sensor["pid"])
            assert dedicated > 0 and sensor["vram_bytes"] > 0
            assert "corner_png" not in sensor and images["instance_id"].max() == 65535
            print("B_MEMORY", json.dumps(dict(renderer=renderer, size=size, sample=sample,
                pid=sensor["pid"], dedicated_bytes=dedicated, vram_bytes=sensor["vram_bytes"])))


@pytest.mark.parametrize("renderer", ["mobile", "forward_plus"])
def test_b_stale_pass_rejected(renderer, monkeypatch):
    """Corrupt only the returned per-pass metadata after an actual GPU draw."""
    cfg = scene.load(MANIFEST)
    req = request(cfg, renderer, "fault", SIZES[1], CLIPS[0])
    with connect(cfg, renderer=renderer, timeout=15) as link:
        exchange = link._exchange

        def delayed_tag(*args):
            reply = exchange(*args)
            reply["sensor"]["passes"]["depth"]["tag"]["simulation_tick"] = "999"
            return reply

        monkeypatch.setattr(link, "_exchange", delayed_tag)
        from core.ipc import ProtocolError
        with pytest.raises(ProtocolError, match="stale"):
            capture(link, World(cfg).observe(), req)
        assert link.last_tick == -1 and link.sock.fileno() == -1
