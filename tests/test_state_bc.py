"""P1-D profile, leakage and dynamics regression."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("pyarrow")
from experiments.bc_collect import TEST, TRAIN, VALID, jobs, split
from experiments.state_bc import fit, normalize, thresholds
from sdk.bc_features import NAMES, canonical, contract, from_row, vector
from sdk.demonstrate import Expert
from sdk.episodes import audit, read_episode, record
from sdk.pick import PickEnv, Reset


@pytest.mark.parametrize("q", [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0.6, 0, 0, -0.8]])
def test_quaternion(q):
    q = np.array(q)
    np.testing.assert_array_equal(canonical(q), canonical(-q))
    c = canonical(q)
    assert c[3] > 0 or c[np.flatnonzero(c)[0]] > 0


def test_profiles():
    x = np.arange(20)
    p = [1, 2, 3, 0, 0, 0, -1, 4, 5, 6]
    for key, n in [
        ("vision", 14),
        ("state_only", 14),
        ("privileged_state", 24),
        ("privileged_history", 30),
    ]:
        a = vector(key, x, p)
        assert a.shape == (n,) and contract(key)["uses_simulator_gt"] == (n != 14)
        np.testing.assert_array_equal(a[:14], x[:14])
        if n != 14:
            np.testing.assert_array_equal(a[14:24], [1, 2, 3, 0, 0, 0, 1, 4, 5, 6])
        if n == 30:
            np.testing.assert_array_equal(a[-6:], x[-6:])
        else:
            x2 = x.copy()
            x2[14:] = 0
            np.testing.assert_array_equal(vector(key, x2, p), a)
    with pytest.raises(ValueError):
        vector("privileged_state", x)
    with pytest.raises(ValueError):
        canonical([0] * 4)


def test_center_only_units_and_roundtrip():
    x = np.zeros((2, 24))
    x[:, 4] = [-1e-5, 1e-5]
    x[:, 14] = [-1e-5, 1e-5]
    mu, scale, sd = fit(x, thresholds(NAMES["privileged_state"]))
    assert scale[4] == scale[5] == 1 and scale[14] == pytest.approx(1e-5)
    np.testing.assert_allclose(normalize(x, mu, scale) * scale + mu, x, atol=1e-10)


def test_seed_match():
    rows = [dict(kind=k, seed=s, steps=139 + int(k == "recovery")) for k, s in jobs()]
    g = split(rows)
    assert not (set(TRAIN) & set(VALID) or set(TEST) & (set(TRAIN) | set(VALID)))
    assert len(g["mixed"]) == len(g["clean"]) == 40
    assert sum(r["kind"] == "recovery" for r in g["mixed"]) == 20
    assert sum(r["train_steps"] for r in g["mixed"]) == 5560
    rows[-1]["seed"] = TRAIN[0]
    with pytest.raises(ValueError):
        split(rows)


def test_independent_layout_and_online_features(tmp_path):
    profile = Reset(0.02, 0.15, independent=True)
    e = PickEnv(profile=profile, privileged=True)
    a, _ = e.reset(seed=11)
    b, _ = e.reset(seed=12)
    np.testing.assert_array_equal(a["state"], b["state"])
    assert a["privileged"][0] != b["privileged"][0] and a["privileged"][-3] != b["privileged"][-3]
    assert not np.isclose(a["privileged"][0], a["privileged"][-3])
    path = record(tmp_path, camera=None, horizon=3, seed=12, profile=profile)
    m, obs, _ = read_episode(path)
    for p in ["state_only", "privileged_state", "privileged_history"]:
        np.testing.assert_array_equal(from_row(p, obs[0], m), vector(p, b["state"], b["privileged"]))


def test_fast_evaluator_matches_full():
    p = Reset(0.02, 0.15, independent=True)
    full, fast = [PickEnv(profile=p) for _ in range(2)]
    full.reset(seed=100)
    fast.reset(seed=100)
    fast.task.keep_contacts = False
    expert = Expert(full)
    while not full.done:
        action = expert()[1]
        a, b = full.step(action), fast.step(action)
        assert a[1:] == b[1:]
        assert full.task.trace.digest() == fast.task.trace.digest()
        for key in ("grasped", "verified", "arrived", "held", "max_held", "rest", "early_contact"):
            assert getattr(full.task, key) == getattr(fast.task, key)
    assert fast.task.reason == "placed"


def test_buffer_rejects_insufficient_ram(tmp_path):
    with pytest.raises(ValueError, match="budget"):
        record(tmp_path, operator=lambda env: None, teleop_ram_mib=1)
    with pytest.raises(ValueError, match="teleoperation"):
        record(tmp_path, teleop_ram_mib=500)


@pytest.mark.engine
def test_teleop_ram_roundtrip(tmp_path):
    from functools import partial

    from demo_episode import teleop

    stored = []
    for budget in (0, 32):
        path = record(
            tmp_path, operator=partial(teleop, keys=["", "G", "N", "P"]), teleop_ram_mib=budget, horizon=4
        )
        assert audit(path)["reason"] == "operator_stop"
        _, frames, steps = read_episode(path)
        stored.append(([f["sensor_sha256"] for f in frames], [s["physics_sha256"] for s in steps]))
    assert stored[0] == stored[1]
