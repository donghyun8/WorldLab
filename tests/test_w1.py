"""W1.1. Registered assets, canonical scenes and one compiler, against the frozen path."""

import json
import os
from copy import deepcopy
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from core import transforms as tf
from physics import asset_registry as registry
from physics import scene_compile as sc
from physics import scene_spec
from physics.omx import scene
from sdk.domain_diff import Domain, conditions, describe
from sdk.manipulator import Manipulator, trajectory
from tools.w1.equivalence import (
    ASSETS, asset_case, block_case, compare, instance, make_scene, pick_scene,
)
from verify_grasp import CASES

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = Path(os.environ.get("WORLDLAB_W1_PACKAGES", ROOT / "outputs"))
OUT = os.environ.get("WORLDLAB_W1_OUT")
TOP = 0.9525
IDENTITY = [0.0, 0.0, 0.0, 1.0]
FAILS = {"hull", "mass0.4", "mu0.08", "mu0.02", "width0.085", "offset0.055", "torque0.007", "speed12"}


def bench(*items):
    rows = []
    for i, (key, x, y, z) in enumerate(items, 1):
        asset = registry.load(key)
        rows.append(instance(f"obj_{i}", asset, [x, y, TOP + asset["support_m"] + z], IDENTITY))
    return rows


def record(name, row):
    if OUT:
        with open(Path(OUT) / "measurements.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"case": name, **row}) + "\n")


def owners(m, contact):
    return [m.body(m.geom_bodyid[g]).name for g in contact.geom]


def test_registry_and_compiled_inertia():
    found = registry.catalog()
    assert {k for k, _ in found} >= {"block_25g", "as01_u", "as02_a", "as02_b", "as02_c"}
    for key, version in found:
        a = registry.load(key, version)
        m = sc.compile_scene(make_scene([instance("obj_1", a, [-0.9, -1.2, 1.2], IDENTITY)])).model
        body, row = m.body("obj_1"), a["inertial"]
        R = tf.rotation(row["principal_quat_xyzw"])
        S = tf.rotation(tf.from_mj_quat(body.iquat))
        expected = R @ np.diag(row["diagonal_kg_m2"]) @ R.T
        got = S @ np.diag(body.inertia) @ S.T
        assert abs(body.mass[0] / row["mass_kg"] - 1) <= 1e-6
        assert np.linalg.norm(got - expected) <= 1e-6 * np.linalg.norm(expected)
        np.testing.assert_allclose(body.ipos, row["com_m"], atol=1e-8, rtol=0)


def test_registry_rejects_changes(tmp_path):
    a = registry.load("as02_c")
    raw = {k: v for k, v in a.items() if k != "sha256"}
    file = registry.publish(raw, tmp_path)
    before = file.read_bytes()
    assert registry.publish(raw, tmp_path).read_bytes() == before
    other = deepcopy(raw)
    other["inertial"]["mass_kg"] = 0.105
    with pytest.raises(ValueError, match="already published"):
        registry.publish(other, tmp_path)
    doc = json.loads(before)
    doc["inertial"]["mass_kg"] = 0.105
    file.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="changed asset"):
        registry.load("as02_c", root=tmp_path)
    for change in (
        lambda d: d["hulls"].extend(d["hulls"] * registry.MAX_HULLS),
        lambda d: d["inertial"].update(diagonal_kg_m2=[1e-6, 1e-6, 1e-3]),
        lambda d: d.update(support_m=0.02),
    ):
        bad = deepcopy(raw)
        change(bad)
        with pytest.raises(ValueError):
            registry.validate(bad)


def test_new_asset_needs_no_code(tmp_path):
    raw = {k: v for k, v in registry.load("as02_a").items() if k != "sha256"}
    registry.publish(dict(raw, asset_id="renamed_box"), tmp_path)
    assert registry.catalog(tmp_path) == [("renamed_box", "1.0.0")]
    cfg = scene(package=None)
    cfg["objects"][-1]["position_m"][2] = TOP + 0.0151
    spec = pick_scene(registry.load("renamed_box", root=tmp_path), cfg, "center")
    r = Manipulator(compiled=sc.compile_scene(spec, tmp_path))
    assert r.payload == "obj_1" and len(list(trajectory(r))) == 800


def test_policy_rows():
    table, _ = sc.policy()
    old = json.loads((ROOT / "assets/as02/contacts.json").read_bytes())
    for key, row in old["pairs"].items():
        if not key.startswith("metal"):
            assert table["pairs"][key] == row
    names = ["low_friction_coating", "p1b_payload", "polymer"]
    against = {n: sc.resolve(table, n, "WorkSurface")["values"] for n in names}
    assert set(table["between"]) == {"/".join(sorted(p)) for p in product(names, repeat=2)}
    for a, b in product(names, repeat=2):
        row = sc.between(table, a, b)
        assert row["values"] == np.minimum(against[a], against[b]).tolist()
        assert row["rule"] == "approximation" and "synthetic" in row["source"]
    with pytest.raises(ValueError, match="missing"):
        sc.between(table, "polymer", "metal")
    stronger = deepcopy(table)
    stronger["between"]["polymer/polymer"]["measured"] = {"values": [0.5] * 5, "source": "bench"}
    assert sc.between(stronger, "polymer", "polymer")["rule"] == "measured"


@pytest.mark.parametrize("pair", [("as02_c", "as02_a"), ("as02_a", "as02_b"),
                                  ("as02_c", "as01_u"), ("block_25g", "as02_b")])
def test_object_contacts_follow_the_table(pair):
    lower, upper = (registry.load(k) for k in pair)
    height = 2 * lower["support_m"]
    spec = make_scene(bench((pair[0], -0.86, -1.14, 0.0005), (pair[1], -0.86, -1.14, height + 0.001)))
    c = sc.compile_scene(spec)
    table, _ = sc.policy()
    expected = sc.between(table, lower["surface"], upper["surface"])["values"]
    d = mj.MjData(c.model)
    seen = 0
    for _ in range(300):
        mj.mj_step(c.model, d)
        for hit in d.contact:
            if set(owners(c.model, hit)) == {"obj_1", "obj_2"}:
                seen += 1
                assert hit.dim == 6 and hit.friction.tolist() == expected
    assert seen and not any(w.number for w in d.warning)


def test_limits_and_pair_counts():
    mixed = bench(("as01_u", -0.94, -1.09, 0), ("as01_u", -0.94, -1.29, 0),
                  ("as02_a", -0.86, -1.09, 0), ("as02_c", -0.86, -1.29, 0))
    assert len(sc.compile_scene(make_scene(mixed)).pairs) == 78
    eight = bench(*[("as01_u", -0.96 + 0.062 * (i % 3), -1.3 + 0.075 * (i // 3), 0) for i in range(8)])
    c = sc.compile_scene(make_scene(eight))
    assert len(c.pairs) == c.model.npair == sc.MAX_PAIRS == 420
    with pytest.raises(ValueError, match="8 objects"):
        sc.compile_scene(make_scene(eight + [dict(eight[0], id="obj_9")]))


def test_scene_hull_budget(tmp_path):
    raw = {k: v for k, v in registry.load("as02_a").items() if k != "sha256"}
    raw.update(asset_id="many", hulls=raw["hulls"] * registry.MAX_HULLS)
    registry.publish(raw, tmp_path)
    a = registry.load("many", root=tmp_path)
    rows = [instance(f"obj_{i}", a, [-0.9, -1.2, 1 + 0.1 * i], IDENTITY) for i in range(1, 5)]
    with pytest.raises(ValueError, match="24 hulls"):
        sc.compile_scene(make_scene(rows), tmp_path)


def test_canonical_order_and_reload(tmp_path):
    rows = bench(("as02_a", -0.94, -1.09, 0), ("as01_u", -0.94, -1.29, 0), ("as02_c", -0.86, -1.09, 0))
    rows[1]["id"], rows[2]["id"] = "obj_10", "obj_2"
    spec = make_scene(rows)
    a, b = sc.compile_scene(spec), sc.compile_scene(make_scene(rows[::-1]))
    assert (a.xml, a.scene_sha256) == (b.xml, b.scene_sha256)
    names = [a.model.body(i).name for i in range(a.model.nbody)]
    assert names[1:5] == ["obj_1", "obj_2", "obj_10", "link0"]
    file = tmp_path / "scene.json"
    assert scene_spec.save(spec, file) == a.scene_sha256
    c = sc.compile_scene(scene_spec.load(file))
    assert c.mjcf_sha256 == a.mjcf_sha256
    assert c.model.qpos0.tobytes() == a.model.qpos0.tobytes()
    assert str(ROOT) not in a.xml and list(tmp_path.iterdir()) == [file]
    doc = json.loads(file.read_bytes())
    doc["instances"].reverse()
    file.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        scene_spec.load(file)


def test_labels_and_overrides():
    a, b = registry.load("as02_b"), registry.load("as02_c")
    rows = bench(("as02_b", -0.94, -1.09, 0), ("as02_c", -0.94, -1.29, 0))
    spec = make_scene(rows)
    assert sorted(scene_spec.labels(spec).values()) == [321, 322]
    rows[0]["overrides"] = {"surface": "low_friction_coating", "source": "AS-03B G4"}
    rows[1]["overrides"] = {"surface": "polymer", "mass_scale": 2, "source": "AS-03B G3"}
    c = sc.compile_scene(make_scene(rows))
    slide = {p["geoms"][0]: p["friction"][0] for p in c.pairs if p["roles"][1] != "Prop"}
    assert slide == {"obj_1_0": 0.1, "obj_2_0": 0.8}
    np.testing.assert_allclose(c.model.body("obj_2").inertia, 2 * np.array(b["inertial"]["diagonal_kg_m2"]), rtol=1e-6)
    np.testing.assert_allclose(c.model.body("obj_2").ipos, b["inertial"]["com_m"], atol=1e-12)
    assert registry.load("as02_b") == a
    rows[0]["overrides"] = {"surface": "polymer"}
    with pytest.raises(ValueError, match="source"):
        sc.compile_scene(make_scene(rows))


# Principal axes sorted by MuJoCo versus stored as given, and the flags derived from that.
FRAME = {"body_inertia", "body_iquat", "body_invweight0", "body_sameframe", "body_simple",
         "dof_M0", "dof_invweight0", "dof_simplenum"}


@pytest.mark.parametrize("name", ["repeat0", "mass0.15", "mu0.08", "width0.018", "width0.085"])
def test_every_contact_and_joint_field_survives(name, tmp_path):
    """The two inexact replays differ only in principal axis order, never in a dropped field."""
    old, new = (r.model for r in block_case(name, tmp_path))
    changed = {
        key for key in dir(old)
        if key.startswith(("pair_", "jnt_", "dof_", "actuator_", "eq_", "body_"))
        and isinstance(getattr(old, key), np.ndarray)
        and getattr(old, key).shape[:1] in ((old.npair,), (old.njnt,), (old.nv,), (old.nu,), (old.neq,), (old.nbody,))
        and not np.array_equal(getattr(old, key), getattr(new, key))
    }
    # The extra visual geom renumbers geom and BVH addresses. Pairs are compared by name below.
    changed -= {"pair_geom1", "pair_geom2", "pair_signature", "body_geomadr", "body_geomnum",
                "body_bvhadr", "body_bvhnum"}
    assert changed <= (FRAME if name.startswith("width") else set()), changed

    def pairs(m, payload):
        rows = {}
        for i in range(m.npair):
            geoms = [m.geom(g[i]) for g in (m.pair_geom1, m.pair_geom2)]
            other = next(g.name for g in geoms if m.body(g.bodyid[0]).name != payload)
            rows[other] = [getattr(m, "pair_" + k)[i].tolist() for k in ("dim", "friction", "solref", "solimp", "margin", "gap")]
        return rows

    assert pairs(old, "block") == pairs(new, "obj_1")
    for k in ("timestep", "solver", "iterations", "tolerance", "impratio", "cone", "integrator"):
        assert getattr(old.opt, k) == getattr(new.opt, k)

    def tensor(m, body):
        R = tf.rotation(tf.from_mj_quat(m.body(body).iquat))
        return R @ np.diag(m.body(body).inertia) @ R.T

    np.testing.assert_allclose(tensor(old, "block"), tensor(new, "obj_1"), rtol=0, atol=1e-18)


@pytest.mark.parametrize("name", ["repeat0", *CASES])
def test_block_equivalence(name, tmp_path):
    row = compare(*block_case(name, tmp_path))
    record(name, row)
    assert row["success"][0] == row["success"][1] == (name not in FAILS)
    assert row["failed"][0] == row["failed"][1]
    if name not in FAILS:
        assert max(row["peak_mm"], row["final_mm"]) <= 0.05


@pytest.mark.skipif(not (PACKAGES / "AS01/final1").is_dir(), reason="local AS-01 and AS-02 packages")
@pytest.mark.parametrize("name", ASSETS)
def test_registered_equivalence(name):
    row = compare(*asset_case(name, PACKAGES))
    record(name, row)
    assert row["success"] == [name != "C"] * 2 and row["failed"][0] == row["failed"][1]
    if name != "C":
        assert max(row["peak_mm"], row["final_mm"]) <= 0.15


def trained_region(robot):
    now = describe(robot)
    span = {"radius_m": [0.1, 0.3], "yaw_rad": [-1.0, 1.0]}
    return {
        "id": "r", "independent": True, "goal": span,
        "block": dict(span, mass_kg=now["mass_kg"], color=now["color"]),
        "contact_policy": now["contact_policy"], "pair_friction": now["pair_friction"],
        "lighting": {"sun": 2.5},
    }


def test_domain_reports_instead_of_raising():
    old = Manipulator()
    region = trained_region(old)
    domain = Domain([region])
    here = (0.2, 0.0), (0.2, 0.0)

    def look(robot, d=domain):
        return d.inspect(*here, dict(describe(robot), lighting={"sun": 2.5}))

    assert look(old)["status"] == "inside" and conditions(region)["contact_policy"] == "p1b-v1"
    cfg = scene()
    block = registry.load("block_25g")
    same = Manipulator(compiled=sc.compile_scene(pick_scene(block, cfg, "center")))
    assert look(same)["status"] == "inside"
    beside = instance("obj_2", registry.load("as02_a"), [-0.7, -1.5, TOP + 0.0151], IDENTITY)
    crowded = Manipulator(compiled=sc.compile_scene(pick_scene(block, cfg, "center", others=[beside])))
    assert look(crowded)["differences"] == ["other_objects"]
    for key, frame in (("as01_u", "positive_wall"), ("as02_a", "center"), ("as02_c", "center")):
        asset = registry.load(key)
        cfg["objects"][-1]["position_m"][2] = TOP + asset["support_m"] + 0.0001
        r = Manipulator(compiled=sc.compile_scene(pick_scene(asset, cfg, frame)))
        row = look(r)
        assert row["status"] == "outside" and row["differences"][0] == "asset"
        unknown = look(r, Domain())
        assert unknown["status"] == "unknown" and unknown["differences"] == ["asset"]
    broken = dict(describe(old), lighting={"sun": 2.5}, unsupported=["pair_friction"])
    assert domain.inspect(*here, broken)["status"] == "unsupported"
    # Shape alone must be enough, even at identical mass, colour and friction.
    twin = dict(describe(old), lighting={"sun": 2.5}, asset={"id": "other", "version": "1.0.0"})
    assert domain.inspect(*here, twin)["differences"] == ["asset"]


def test_unsupported_task_is_refused():
    a = registry.load("as01_u")
    cfg = scene()
    cfg["objects"][-1]["position_m"][2] = TOP + 0.0001
    spec = pick_scene(a, cfg, "positive_wall")
    for change in (
        lambda s: s["task"].update(grasp="center"),
        lambda s: s["instances"][0]["root_pose"].update(quat_xyzw=[1.0, 0.0, 0.0, 0.0]),
        lambda s: s["task"].update(target="obj_7"),
        lambda s: s["contact_policy"].update(sha256="0" * 64),
        lambda s: s["instances"][0]["asset"].update(sha256="0" * 64),
        lambda s: s["instances"][0].update(id="link6"),
    ):
        bad = deepcopy(spec)
        change(bad)
        with pytest.raises(ValueError):
            sc.compile_scene(bad)
    with pytest.raises(ValueError, match="task target"):
        Manipulator(compiled=sc.compile_scene(dict(spec, task=None)))
