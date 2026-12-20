"""P1-E.2 geometric, intervention and controller contracts."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")

from experiments.e2_color import hex_y
from experiments.e2_control import VIEWS, Live
from experiments.e2_eval import schedule
from experiments.e2_render import COLORS, scene_for, worker
from experiments.e2_state import local
from experiments.vision_act import config
from sdk.pick import PickEnv
from sdk.rgb_pair_io import CAMERAS


def test_relative_rotation_in_tcp_not_world_difference():
    # TCP axes in world coordinates are y, z, x (+120 degrees about [1,1,1]).
    basis = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
    w = np.array([3.0, -2.0, 5.0, 0.0, 0.0, 0.0, 1.0, 1.0, 4.0, 2.0])
    v = local(w, np.array([1.0, -1.0, 3.0]), basis)
    np.testing.assert_allclose(
        v, [-1, 2, 2, -0.5, -0.5, -0.5, 0.5, 5, -1, 0], atol=1e-12
    )
    w[3:7] *= -1
    np.testing.assert_array_equal(v, local(w, np.array([1.0, -1.0, 3.0]), basis))


def test_only_block_albedo_changes():
    with PickEnv() as env:
        env.reset(seed=42)
        y = hex_y(COLORS["yellow"])
        original = json.dumps(env.r.cfg, sort_keys=True)
        for name in ("blue", "gray"):
            scene = scene_for(env, name)
            block = next(o for o in scene["objects"] if o["id"] == "block")
            assert (
                block["color"] == COLORS[name]
                and abs(hex_y(block["color"]) - y) < 0.004
            )
            block["color"] = COLORS["yellow"]
            assert scene == scene_for(env, "yellow")
            assert original == json.dumps(env.r.cfg, sort_keys=True)


def test_view_keys_and_disjoint_split():
    for view, keys in VIEWS.items():
        assert tuple(config("cpu", keys=keys).image_features) == keys
        assert len(keys) == (2 if view == "dual" else 1)
    val, v = schedule("val")
    final, f = schedule("test")
    assert len(val) == 30 and len(final) == 50 and v == f and len(f) == 9
    assert set(val).isdisjoint(final) and set(final).isdisjoint(range(5200, 5250))
    assert set(final) == set(schedule("blue")[0]) == set(schedule("gray")[0])
    with pytest.raises(ValueError):
        schedule("unknown")


def test_temporal_and_queue_reset():
    ctrl = Live.__new__(Live)
    ctrl.reset("k4")
    ctrl.queue.append(3)
    assert ctrl.k == 4 and ctrl.te is None and ctrl(None, None) == 3
    ctrl.queue.append(2)
    ctrl.reset("te0")
    assert not ctrl.queue and ctrl.te is not None
    np.testing.assert_array_equal(ctrl.te.ensemble_weights.cpu(), np.ones(24))
    ctrl.reset("k1")
    assert ctrl.k == 1 and ctrl.te is None
    ctrl.reset("te05")
    assert ctrl.te.ensemble_weights[-1].item() == pytest.approx(np.exp(-0.05 * 23))


@pytest.mark.engine
def test_worker_reset_without_camera_or_marker_leakage():
    with PickEnv() as env:
        env.reset(seed=5205)
        with worker(env) as (begin, _):
            first = begin()
            pair = first()
            env.reset(seed=5205)
            with pytest.raises(ValueError, match="stale"):
                first()
            other = begin()()
            for cam in CAMERAS:
                np.testing.assert_array_equal(pair[cam][0]["rgb"], other[cam][0]["rgb"])
                assert (
                    pair[cam][1]["tag"]["episode_id"]
                    != other[cam][1]["tag"]["episode_id"]
                )
