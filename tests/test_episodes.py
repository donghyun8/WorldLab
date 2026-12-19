"""P1-C optional dependencies: requirements-episodes.txt."""

import json

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("gymnasium")
from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env

from sdk.demonstrate import Expert
from sdk.episode_io import inventory, read_episode
from sdk.episodes import audit, record
from sdk.manipulator import Manipulator, trajectory
from sdk.pick import PickEnv, Reset, subscene
from sensors.episode import recover


def test_gym_contract():
    check_env(PickEnv(), skip_render_check=True)
    e = PickEnv(privileged=True)
    obs, _ = e.reset(seed=10)
    assert set(obs) == {"state", "privileged"} and e.observation_space.contains(obs)
    assert set(PickEnv().reset(seed=10)[0]) == {"state"}


def test_boundaries_and_interpolation():
    e = PickEnv(horizon=2)
    s, _ = e.reset(seed=4)
    r = e.r
    initial = r.desired.copy()
    goal = initial.copy()
    goal[0] += 0.1
    for bad in (np.full(6, np.nan), np.ones(7), np.full(6, 100)):
        with pytest.raises(ValueError):
            e.step(bad)
    assert r.tick == 0
    obs, reward, terminated, truncated, info = e.step(goal)
    assert (reward, terminated, truncated, info["tick"]) == (0.0, False, False, 50)
    np.testing.assert_array_equal(s["state"][-6:], initial)
    np.testing.assert_array_equal(obs["state"][-6:], goal)
    # Independent reference from five direct 10 ms controller calls.
    other = Manipulator()
    for k, c in enumerate(e.commands):
        assert c["action_apply_tick"] == k * 10
        q = initial.copy()
        q[0] += 0.02 * (k + 1)
        np.testing.assert_allclose(c["command"], q, rtol=0, atol=1e-14)
        other.command(q[:5], q[-1])
        other.advance()
        np.testing.assert_allclose(c["applied"], other.data.ctrl, rtol=0, atol=1e-13)
    np.testing.assert_allclose(other.data.qpos, r.data.qpos, rtol=0, atol=1e-12)
    assert e.step(goal)[2:4] == (False, True)
    with pytest.raises(ResetNeeded):
        e.step(goal)


def test_dr_model_and_pairs():
    e = PickEnv(profile=Reset(0.005, 0.03, (0.02, 0.03), (0.15, 0.3), (0.65, 0.75)))

    def init(seed):
        e.reset(seed=seed)
        r = e.r
        m = r.model
        block = m.body("block")
        assert 0.02 <= block.mass[0] <= 0.03
        x, y, z = r.obj["size_m"]
        np.testing.assert_allclose(
            np.sort(block.inertia),
            np.sort(np.array([y * y + z * z, x * x + z * z, x * x + y * y]) * block.mass[0] / 12),
            atol=1e-14,
            rtol=0,
        )
        assert m.npair == 7
        for i, (a, b) in enumerate(zip(m.pair_geom1, m.pair_geom2)):
            names = {m.geom(a).name, m.geom(b).name}
            mu = m.pair_friction[i, 0]
            assert "block" in names
            assert 0.65 <= mu <= 0.75 if "target_12" in names else 0.15 <= mu <= 0.3
        return r.obj["position_m"], block.mass[0], m.pair_friction.tolist()

    assert init(5) == init(5) != init(6)
    assert Manipulator().obj["mass_kg"] == 0.025


def test_chunk_matches_original_trajectory():
    env = PickEnv(chunk=True)
    env.reset(seed=1)
    expert = Expert(env)
    ref = Manipulator()
    actions = iter(trajectory(ref))
    while not env.done:
        _, a, _ = expert()
        env.step(a)
        for _ in range(5):
            _, q, g = next(actions)
            ref.command(q, g)
            ref.advance()
        np.testing.assert_array_equal(env.r.data.qpos, ref.data.qpos)
    assert env.task.reason == "placed"


def test_protect_boundary_and_unsafe_payload():
    e = PickEnv(partial=True)
    e.reset(seed=1)
    cfg = e.r.cfg
    assert cfg["subscene"]["removed"]
    # Place a static obstacle outside arm reach but inside the carried object's envelope.
    r = Manipulator()
    wall = next(o for o in r.cfg["objects"] if o["id"] == "partition_1")
    wall["size_m"] = [0.01] * 3
    wall["position_m"] = (np.array(r.p["base_m"]) + [cfg["subscene"]["reach_m"] + 0.035, 0, 0]).tolist()
    subset = subscene(r)
    assert wall["id"] not in subset["subscene"]["removed"]
    # A real MuJoCo collision with the same wall in both worlds.
    for height in (0.0, 0.12):
        # Preserve the initially penetrating fixture, plus a free approach above the table.
        wall["position_m"] = (
            np.array(r.p["base_m"])
            + [np.sqrt((cfg["subscene"]["reach_m"] + 0.035) ** 2 - height**2), 0, height]
        ).tolist()
        trials = []
        for model in (r.cfg, subscene(r)):
            probe = Manipulator(model)
            block = probe.data.joint("block")
            block.qpos[:3] = np.array(wall["position_m"]) - [0.028 if height else 0.018, 0, 0]
            block.qvel[0] = 0.6 if height else 0.0
            trace = []
            probe.advance(
                lambda robot, t=trace, b=block: t.append(
                    (robot.tick, robot.contact_state(), b.qvel.tolist())
                )
            )
            hits = [
                t for t, contacts, _ in trace if any("partition_1" in (h["a"], h["b"]) for h in contacts)
            ]
            assert hits and (not height or hits[0] > 1 and block.qvel[0] < 0.6)
            trials.append(trace)
        assert trials[0] == trials[1]
    e.r.data.joint("block").qpos[0] += 2.0
    with pytest.raises(RuntimeError, match="subscene"):
        e.step(e.r.desired)


def test_quota_abandon_recover(tmp_path):
    with pytest.raises(OSError):
        record(tmp_path, camera=None, horizon=3, budget=1)
    assert not list(tmp_path.glob("*/episode"))
    assert list(tmp_path.glob("*/episode.aborted"))
    stale = tmp_path / "crashed" / "episode.writing"
    stale.mkdir(parents=True)
    recover(tmp_path)
    with pytest.raises(ValueError, match="unpublished"):
        read_episode(stale.with_suffix(".aborted"))


def test_replay_rejects_shift_even_with_new_checksum(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = record(tmp_path, camera=None, horizon=3)
    _, obs, rows = read_episode(path)
    assert len(obs) == 4 and len(rows) == 3
    rows[0]["controls"][0]["action_apply_tick"] += 1
    pq.write_table(pa.Table.from_pylist(rows), path / "transitions.parquet")
    with pytest.raises(ValueError, match="integrity"):
        audit(path)
    (path / "manifest.json").write_text(json.dumps(inventory(path)))
    with pytest.raises(ValueError, match="grid"):
        audit(path)


@pytest.mark.engine
def test_sensor_damage(tmp_path):
    path = record(tmp_path, horizon=2)
    assert audit(path)["reason"] == "time_limit"
    mask = path / "00001" / "instance_id.png"
    mask.write_bytes(mask.read_bytes()[:-1])
    with pytest.raises(ValueError, match="integrity"):
        audit(path)


def test_reset_and_episode_identity():
    e = PickEnv(profile=Reset(0.005, 0.03))
    initial, _ = e.reset(seed=2)
    uid, revision = e.uid, e.r.revision
    p = e.step(e.r.desired)[0]
    again, _ = e.reset(seed=2)
    assert e.uid != uid and e.r.revision == revision + 1 and e.r.tick == 0
    np.testing.assert_array_equal(initial["state"], again["state"])
    np.testing.assert_array_equal(p["state"], e.step(e.r.desired)[0]["state"])


def test_expert_disturbance_is_not_target():
    e = PickEnv()
    e.reset(seed=7)
    demo = Expert(e, 0.005)
    stages = []
    while not e.done:
        label, action, phase = demo()
        stages.append(phase)
        assert bool(np.any(label != action)) == (phase == "disturbance")
        e.step(action)
    assert stages.count("disturbance") == 1 and stages.count("recovery") == 5
    assert e.task.reason == "placed"


def test_low_pad_friction_is_a_failed_demonstration():
    e = PickEnv(profile=Reset(pad_mu=(0.08, 0.08)))
    e.reset(seed=13)
    demo = Expert(e)
    while not e.done:
        _, reward, terminated, truncated, info = e.step(demo()[1])
    assert e.task.peak > 0.05 and not reward and not terminated and truncated
    assert info["reason"] == "time_limit"


@pytest.mark.engine
def test_keyboard_and_rejected_reset(tmp_path):
    from functools import partial

    from demo_episode import Retry, teleop

    with pytest.raises(Retry):
        record(tmp_path, horizon=3, operator=partial(teleop, keys=["", "N", "R"]))
    assert not list(tmp_path.glob("*/episode"))
    path = record(tmp_path, horizon=5, operator=partial(teleop, keys=["", "G", "N", "P"]))
    meta, obs, steps = read_episode(path)
    assert meta["reason"] == "operator_stop"
    assert steps[0]["events"] == ["grip", "step"]
    assert obs[0]["observation.state"][-1] == 0.52
    assert [round(c["command"][-1], 3) for c in steps[0]["controls"]] == [0.416, 0.312, 0.208, 0.104, 0.0]
    assert steps[-1]["truncated"] and not steps[-1]["terminated"]
