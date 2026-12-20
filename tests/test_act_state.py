import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")
from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler
from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

from experiments.act_state import H, Processor, configuration, samples, statistics


def inputs():
    rng = np.random.default_rng(317)
    x = rng.standard_normal((2, 139, 24)).astype("f")
    x[:, :, 4] *= 1.15e-5
    x[:, :, 11] *= 1.95e-4
    x[:, :, 14:] *= 0.01
    y = rng.standard_normal((2, 139, 6)).astype("f")
    y[:, :, 4] = 0.025
    return x, y


def test_official_scaling_and_lock():
    x, y = inputs()
    stats = statistics(x, y)
    assert (
        stats["stats"][OBS_STATE]["std"][4]
        == stats["stats"][OBS_STATE]["std"][11]
        == 1.0
    )
    assert stats["stats"]["action"]["std"][4] == 1.0
    proc = Processor(configuration("cpu"), stats)
    batch = proc.encode(x[0], y[0])
    for i in (4, 11):
        np.testing.assert_allclose(
            batch[OBS_STATE][:, i], x[0, :, i] - x[:, :, i].mean(dtype=float), atol=1e-9
        )
    np.testing.assert_allclose(
        batch[OBS_ENV_STATE][:, 0],
        (x[0, :, 14] - x[:, :, 14].mean()) / (x[:, :, 14].std() + 1e-8),
        atol=1e-6,
    )
    np.testing.assert_allclose(proc.decode(batch["action"]), y[0], atol=1e-6)
    assert (proc.decode(torch.full((2, 6), 1e4))[:, 4] == 0.025).all()


def test_tail_semantics():
    x, y = inputs()
    cfg = configuration("cpu")
    proc = Processor(cfg, statistics(x, y))
    official, raw = samples(x, y, proc, False)
    repeat, other = samples(x, y, proc, True)
    np.testing.assert_array_equal(raw, other)
    assert raw.sum() == 2 * 276 and raw[120].sum() == 5
    assert not repeat["action_is_pad"].any()
    np.testing.assert_allclose(
        proc.decode(repeat["action"][120, 19:]), np.tile(y[0, -1], (5, 1)), atol=1e-6
    )
    model = ACTPolicy(cfg).train()

    def loss(b, delta):
        mini = {k: v[120:121].clone() for k, v in b.items()}
        mini["action"][:, 19:] += delta
        torch.manual_seed(7)
        with torch.no_grad():
            return model(mini)[1]["l1_loss"]

    assert loss(official, 0) == pytest.approx(loss(official, 10), abs=1e-6)
    assert loss(repeat, 10) > loss(repeat, 0)


def test_older_prediction_first():
    cfg = configuration("cpu", "TE")
    te = ACTTemporalEnsembler(cfg.temporal_ensemble_coeff, H)
    te.update(torch.ones(1, H, 6))
    out = te.update(torch.zeros(1, H, 6))
    np.testing.assert_allclose(out, 1 / (1 + np.exp(-0.01)), rtol=1e-6)
    te.reset()
    assert (te.update(torch.zeros(1, H, 6)) == 0).all()
