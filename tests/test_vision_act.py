import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")
from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

from experiments.vision_act import KEYS, Inputs, config, policy, statistics
from experiments.vision_eval import control
from sdk.rgb_pair_io import CAMERAS, SHAPE


def fixture():
    rng = np.random.default_rng(107)
    x = rng.normal(size=(2, 139, 14))
    x[..., 4] *= 1e-5
    a = rng.normal(size=(2, 139, 6))
    a[..., 4] = 0.06
    return statistics(x, a)


def test_vision_excludes_environment_and_history():
    cfg = config("cpu")
    assert set(cfg.input_features) == {OBS_STATE, *KEYS}
    assert OBS_ENV_STATE not in cfg.input_features
    assert cfg.temporal_ensemble_coeff == 0.01 and cfg.n_action_steps == 1
    stats = fixture()
    assert stats["features"]["uses_simulator_gt"] is False
    proc = Inputs(stats, "cpu")
    assert proc.q[1][4].item() == 1
    assert proc.decode(torch.ones(1, 6))[0, 4].item() == pytest.approx(0.06)
    with pytest.raises(ValueError):
        proc.state(np.zeros((1, 20)))
    stats["keys"].reverse()
    with pytest.raises(ValueError):
        Inputs(stats, "cpu")


def test_vision_image_normalization_keeps_edges():
    proc = Inputs(fixture(), "cpu")
    raw = np.zeros((1, *SHAPE), np.uint8)
    raw[0, 0, 0] = [255, 0, 0]
    raw[0, -1, -1] = [0, 255, 255]
    expected = raw.transpose(0, 3, 1, 2) / 255
    expected -= np.array([0.485, 0.456, 0.406])[:, None, None]
    expected /= np.array([0.229, 0.224, 0.225])[:, None, None]
    np.testing.assert_allclose(proc.rgb(raw).numpy(), expected, atol=1e-6)
    with pytest.raises(ValueError):
        proc.rgb(raw[:, :, :224])


def test_vision_reset_and_noninterference():
    proc = Inputs(fixture(), "cpu")
    net = policy("cpu", False)
    views = {
        k: ({"rgb": np.full(SHAPE, j * 255, dtype=np.uint8)}, {"unavailable": True})
        for j, k in enumerate(CAMERAS)
    }
    obs = np.zeros(20)
    first = control(net, proc, obs, views)
    obs[:14] = 0.5
    control(net, proc, obs, views)
    net.reset()
    obs[:14] = 0
    obs[14:] = 1
    np.testing.assert_array_equal(first, control(net, proc, obs, views))
    assert first.shape == (6,) and np.isfinite(first).all()
