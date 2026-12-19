"""Independent checks for time indexing, causal labels, sampling and physical replay."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("pyarrow")
from experiments.bc_collect import FIXED, TRAIN, VALID
from experiments.d2 import (
    INIT,
    MODES,
    RECOVER,
    TEST,
    Controller,
    design,
    features,
    windows,
)
from experiments.d2_clip import phase
from experiments.d2_eval import rollout, variants
from sdk.pick import PickEnv, Reset


def test_terminal_supervision():
    commands = np.repeat(np.arange(139)[:, None], 6, axis=1)
    t, y, pad, replace = windows(commands, commands, 24)
    assert len(t) == 139 and pad.sum() == 276 and not replace.any()
    for step in range(139):
        for k in range(24):
            assert y[step, k, 2] == min(step + k, 138)
            assert pad[step, k] == (step + k >= 139)
    assert len(windows(commands, commands, 24, 24)[0]) == 6


def test_observable_supervision():
    normal = np.zeros((139, 6))
    action = normal.copy()
    action[21:25, 0] = [1, 2, 3, 4]
    starts, y, pad, replaced = windows(normal, action, 24, clean=normal)
    assert replaced.sum() == 83
    for start in starts:
        for k in range(24):
            tick = start + k
            expected = tick - 20 if start >= 21 and 21 <= tick <= 24 else 0
            assert y[start, k, 0] == expected
    assert np.count_nonzero(y) == 10
    assert not (pad & replaced).any()
    action[25, 0] = 1
    with pytest.raises(ValueError):
        windows(normal, action, 24, clean=normal)


@pytest.mark.parametrize(
    "run,n", [("E1", 14), ("E1-T", 15), ("E1-Q", 7), ("E1-QT", 8), ("E3", 24), ("E3-Q", 17)]
)
def test_feature_order(run, n):
    x = np.arange(14 if run.startswith("E1") else 24, dtype=np.float32)
    y = features(x, 40, run)
    assert y.shape == (n,) and len(design(run)["features"]) == n
    assert y.dtype == np.float32
    np.testing.assert_equal(y[:7], x[:7])
    if "-Q" in run:
        assert not set(range(7, 14)).intersection(y)
    if run.endswith("T"):
        assert y[-1] == 0.25
    if run.startswith("E3"):
        np.testing.assert_equal(y[-10:], x[14:])
    np.testing.assert_array_equal(features(x[None], np.array([40]), run)[0], y)


def test_shared_checkpoints():
    assert len(TEST) == len(set(TEST)) == 50
    assert not (set(TEST) & {*TRAIN, *VALID, FIXED, *range(3000, 3030)})
    assert len(INIT) == 3
    for seed in INIT:
        assert sorted(m for r, s, m in variants("test") if r == "C" and s == seed) == sorted(
            ["24", "8", "4", "1", "TE"]
        )
    assert MODES["M"] == ("1", "4")
    assert list(RECOVER) == [21, 22, 23, 24]


class Clock:
    spec = design("C")
    h = 24

    def predict(self, x):
        # Timestamp of observation encoded in hundreds, future offset in units.
        return np.broadcast_to((x[0] * 100 + np.arange(24))[None, :, None], (1, 24, 6))


@pytest.mark.parametrize("mode", ["24", "8", "4", "1", "TE"])
def test_decision_offsets_and_no_carry(mode):
    controller = Controller(Clock(), mode)
    for t in range(53):
        obs = {"state": np.full(20, t), "privileged": np.r_[0, 0, 0, 0, 0, 0, 1, 0, 0, 0]}
        result = controller(obs)
        if mode == "TE":
            weights = [np.exp(-a / 10) for a in range(min(t + 1, 24))]
            want = sum(w * ((t - i) * 100 + i) for i, w in enumerate(weights)) / sum(weights)
        else:
            want = (t - t % int(mode)) * 100 + t % int(mode)
        np.testing.assert_allclose(result, want)
    assert controller.calls == ((52 // controller.k) + 1)
    assert Controller(controller.model, mode).calls == 0


def test_clip_phase():
    a = np.zeros((7, 6))
    a[:, 5] = [0.52, 0.52, 0.3, 0, 0, 0.1, 0.52]
    assert [phase(i, a) for i in range(8)] == [
        "open",
        "open",
        "closing",
        "closed",
        "closed",
        "release",
        "release",
        "past_expert",
    ]


def test_physical_pair_and_reset():
    with PickEnv(profile=Reset(0.02, 0.15, independent=True), privileged=True) as e:
        e.reset(seed=2000)
        results = []
        for noisy in (False, True, False):
            row, ref = rollout(e, noisy=noisy)
            assert row["placed"] and row["hold"] and row["arrive"]
            results.append(ref)
        for name in ("commands", "tcp", "xyz", "q", "dq"):
            np.testing.assert_array_equal(results[0][name], results[2][name])
        clean, perturbed = results[:2]
        np.testing.assert_array_equal(clean["q"][:20], perturbed["q"][:20])
        np.testing.assert_allclose(perturbed["commands"][20] - clean["commands"][20], perturbed["delta"])
        changed = np.any(perturbed["labels"][:139] != clean["labels"][:139], axis=1)
        np.testing.assert_array_equal(np.flatnonzero(changed), [21, 22, 23, 24])
