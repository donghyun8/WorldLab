import json

import numpy as np
import pytest

from core import scene, transforms as tf
from core.ipc import ProtocolError
from physics.world import Pose
from sensors.camera import request, profile, capture, digest
from sensors.storage import prepare, commit, millimetres
from spike_b import MANIFEST


def test_known_optical_frame_and_centres():
    # Identity engine camera at a nonzero position looks towards world -Z.
    T = tf.optical_from_world(Pose((1., 2., 3.), (0., 0., 0., 1.)))
    K = tf.intrinsic(4, 2, np.pi/2)
    np.testing.assert_allclose(tf.project(K, T, [[1, 2, 1], [-2, 3, 1]]),
                               [[2, 1], [.5, .5]], rtol=0, atol=1e-14)
    z = np.full((2, 4), 2., dtype=np.float32)
    z[0, 1] = 0
    cloud = tf.unproject(K, T, z)
    np.testing.assert_allclose(cloud[0, 0], [-2, 3, 1], rtol=0, atol=1e-14)
    assert np.isnan(cloud[0, 1]).all()
    with pytest.raises(ValueError):
        tf.project(K, T, [[1, 1, 4]])


@pytest.mark.parametrize("bad", [0, 255, 65536, True, 1.5])
def test_label_validation(bad):
    cfg = scene.load(MANIFEST)
    cfg["objects"][0]["instance_id"] = bad
    with pytest.raises(ValueError):
        request(cfg, "mobile", "invalid", (128, 128), (.05, 10))


def test_hash_and_calibration_guard():
    assert digest(profile("mobile")) != digest(profile("forward_plus"))
    req = request(scene.load(MANIFEST), "mobile", "x", (128, 128), (.05, 10))
    req["width"] = 640
    with pytest.raises(ProtocolError, match="calibration"):
        capture(None, None, req)
    req["profile"]["aa"] = True
    with pytest.raises(ProtocolError, match="profile"):
        capture(None, None, req)


def test_mm_half_and_invalid():
    z = np.array([0., .0625, 1.0625, 65.535, -1., 66., np.nan, np.inf])
    np.testing.assert_array_equal(millimetres(z), [0, 63, 1063, 65535, 0, 0, 0, 0])


def test_png_exact_and_quarantine(tmp_path):
    ids = np.array([[0, 1, 255, 256, 2048, 2049, 10001, 65535]], dtype=np.uint16)
    arrays = dict(instance_id=ids, rgb=np.zeros((1, 8, 3), np.uint8),
                  depth=np.full((1, 8), 1.0625, np.float32))
    (tmp_path / "interrupted.writing").mkdir()
    prepare(tmp_path, 8, 1, 100000)
    assert len(list(tmp_path.glob("*.aborted"))) == 1
    with pytest.raises(OSError):
        prepare(tmp_path, 8, 1, 10)
    with pytest.raises(OSError):
        commit(tmp_path, "short", arrays, {}, 1)
    assert not (tmp_path / "short").exists()
    assert not list(tmp_path.glob("*.writing"))
    decoded, _ = commit(tmp_path, "ok", arrays, {}, 100000)
    np.testing.assert_array_equal(decoded["instance_id"], ids)
    assert (decoded["depth"] == 1063).all()
    assert json.loads((tmp_path / "ok" / "frame.json").read_text())["status"] == "committed"
