"""Tests for matched noise, analytical Jacobians and continuous controller handoff."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("pyarrow")

from experiments.bc_collect import FIXED, TRAIN, VALID
from experiments.d2 import TEST as PREVIOUS
from experiments.d2_eval import rollout
from experiments.d3 import STEPS, TEST, VAL, jacobian, sigma
from experiments.d3_eval import perturbed, variants
from experiments.d3_handoff import Bridge, metrics
from experiments.state_bc import Network
from sdk.pick import PickEnv, Reset


def test_splits_and_budget():
    assert len(set(VAL)) == 30 and len(set(TEST)) == 50 and not set(TEST) & set(VAL)
    assert not set(VAL + TEST) & {*PREVIOUS, *TRAIN, *VALID, FIXED, *range(3000, 3030)}
    assert abs(STEPS[-1] * 512 / 5560 - 4000) < 0.05
    assert len(list(variants("A"))) == 24
    assert len(list(variants("B"))) == 6


@pytest.mark.parametrize("kind", ["N0", "N1", "N2", "N3"])
def test_physical_scale(kind):
    std = np.full(24, 0.2)
    std[[2, 4, 11]] = 1.15e-5
    std[[5, 6]] = [0.03, 0.02]
    std[10] = 2.0
    locked = np.array([False] * 4 + [True, False])
    s = sigma(std, locked, kind)
    assert not s[14:].any() and not s[[2, 4, 11]].any()
    if kind in ("N1", "N3"):
        assert s[7] == 0.004 and s[10] == 0.01
    else:
        assert not s[7:14].any()
    if kind in ("N2", "N3"):
        np.testing.assert_allclose(s[:7], [0.001, 0.001, 0, 0.001, 0, 0.0004, 0.0004])
    else:
        assert not s[:7].any()


def test_noise_generator():
    torch = pytest.importorskip("torch")
    from experiments.d3_train import Noise

    std = np.ones(24) * 0.02
    std[14:] = 0
    std[[4, 11]] = 0
    scale = np.linspace(0.5, 2, 24)
    a = Noise(std, scale, "cpu", 17)
    torch.manual_seed(120)
    idx = torch.get_rng_state()
    noise = a(torch.zeros(4000, 24)).numpy() * scale
    assert torch.equal(idx, torch.get_rng_state())
    np.testing.assert_allclose(noise[:, 5], -noise[:, 6], atol=1e-8)
    np.testing.assert_allclose(noise[:, 12], -noise[:, 13], atol=1e-8)
    np.testing.assert_allclose(noise.std(axis=0), std, atol=0.001)
    np.testing.assert_array_equal(
        noise, Noise(std, scale, "cpu", 17)(torch.zeros(4000, 24)).numpy() * scale
    )


@pytest.mark.parametrize("activation", ["tanh", "silu"])
def test_derivative_against_autograd(activation):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(10)
    net = Network()
    net.h = 24
    net.spec = {"activation": activation}
    p = net.params = {
        "xmean": rng.normal(size=24),
        "xscale": rng.uniform(0.4, 1, 24),
        "yscale": rng.uniform(0.1, 1, 6),
        "ymean": rng.uniform(0, 1, 6),
        "locked": np.array([0, 0, 0, 0, 1, 0], bool),
    }
    for i, (out, inputs) in enumerate([(8, 24), (8, 8), (144, 8)]):
        p[f"w{i}"] = rng.normal(0, 0.22, (out, inputs))
        p[f"b{i}"] = rng.normal(0, 0.1, out)

    def calculate(x):
        t = (x - torch.tensor(p["xmean"])) / torch.tensor(p["xscale"])
        for i in range(3):
            t = torch.tensor(p[f"w{i}"]) @ t + torch.tensor(p[f"b{i}"])
            if i < 2:
                t = torch.tanh(t) if activation == "tanh" else torch.nn.functional.silu(t)
        return t[:6] * torch.tensor(p["yscale"]) * torch.tensor(~p["locked"]) + torch.tensor(p["ymean"])

    batch = rng.normal(size=(3, 24))
    check = np.array(
        [torch.autograd.functional.jacobian(calculate, torch.tensor(x)).numpy() for x in batch]
    )
    np.testing.assert_allclose(jacobian(net, batch), check, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        net.predict(batch)[:, 0], np.array([calculate(torch.tensor(x)).numpy() for x in batch]), atol=3e-6
    )


def test_recovery_metrics():
    tcp = np.array([[0.0, 0.0, 0.0]] * 25)
    tcp[20:, 1] = np.array([4, 3, 1, -3, -2.1]) / 1000
    a = metrics(tcp, np.zeros_like(tcp), 1)
    assert a["first_ms"] == 100 and not a["recovered"]
    assert a["overshoot_mm"] == pytest.approx(3)
    assert metrics(-tcp, np.zeros_like(tcp), -1) == a


def test_teacher_bridge_no_reset():
    with PickEnv(profile=Reset(0.02, 0.15, independent=True), privileged=True) as e:
        e.reset(seed=5000)
        _, clean = rollout(e)
        _, disturbed = rollout(e, noisy=True)
        prior = None
        for back in (False, True):

            def planned(obs):
                return clean["commands"][min(len(clean["commands"]) - 1, e.r.tick // 50)]

            bridge = Bridge(e, planned, disturbed["commands"], back)
            _, rec = rollout(e, bridge, False, disturbed)
            np.testing.assert_array_equal(rec["q"][:21], disturbed["q"][:21])
            np.testing.assert_array_equal(rec["commands"][21:25], clean["commands"][21:25])
            first = bridge.buffers[2][0]
            np.testing.assert_allclose(
                first, 0.8 * disturbed["commands"][20] + 0.2 * clean["commands"][21], atol=1e-14
            )
            assert bridge.calls == (4 if back else len(rec["commands"]) - 21)
            if back:
                np.testing.assert_array_equal(rec["q"][:25], prior)
            else:
                prior = rec["q"][:25]


def test_perturbation_real_dynamics():
    with PickEnv(profile=Reset(0.02, 0.15, independent=True), privileged=True) as e:
        e.reset(seed=5000)
        _, clean = rollout(e)

        def planned(obs):
            return clean["commands"][e.r.tick // 50]

        a = perturbed(e, planned, clean)
        b = perturbed(e, planned, clean)
        assert a.shape == (20, 2) and a[0, 1] > 0
        np.testing.assert_array_equal(a, b)
