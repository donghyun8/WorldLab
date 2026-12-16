import json
import numpy as np
import pytest

from core.scene import load
from physics.layout import MANIFEST
from physics.materials import physical_scene, inertia
from physics.world import World
from physical_mode import Console
from sdk.physical import Lab
from sdk.physical_episode import audit, record, recover
from verify_physical_scene import verify
from verify_physics import experiment


def test_p0_isolation_and_edit_constants():
    old = World(load(MANIFEST))
    lab = Lab()
    before = lab.world
    lab.edit("spinner",mass=.24,move=[0,0,.04],rotation=[.1,.2,.3],friction=[.3,.001,.0002])
    assert np.all(old.model.opt.gravity==0) and old.dt_ns==2000000
    assert before.model.body("spinner").mass[0]==.12
    assert lab.snap.scene_revision==before.revision+1 and lab.world.tick==0
    rebuilt = World(lab.cfg)
    for key in ("body_mass","body_inertia","body_invweight0","body_subtreemass","geom_friction","qpos0"):
        np.testing.assert_allclose(getattr(lab.world.model,key),getattr(rebuilt.model,key),atol=1e-13,rtol=0)
    assert lab.world.model.geom("spinner").condim[0]==6
    np.testing.assert_allclose(lab.world.model.body("sample_13").inertia,[.12*.16**2/6]*3)
    assert lab.reset().bodies==before.observe().bodies


@pytest.mark.parametrize("bad",[{"mass_kg":0},{"mass_kg":float("inf")},{"com_m":[.2,0,0]},
    {"inertia_kg_m2":[1,1,3,0,0,0]},{"inertia_kg_m2":[1,1,1,0,0,0]},
    {"inertia_kg_m2":[1,1,1,1.1,0,0]}])
def test_invalid_inertia(bad):
    obj = next(b for b in physical_scene()["objects"] if b["id"]=="spinner")
    with pytest.raises(ValueError):
        inertia(dict(obj,**bad))


def test_off_axis_tensor():
    cfg = physical_scene()
    obj = next(b for b in cfg["objects"] if b["id"]=="sample_13")
    obj.update(com_m=[.01,0,0],inertia_kg_m2=[.0004,.00045,.0005,.00002,0,0])
    m = World(cfg).model
    np.testing.assert_allclose(m.body("sample_13").ipos,obj["com_m"])
    np.testing.assert_allclose(sorted(m.body("sample_13").inertia),
        np.linalg.eigvalsh([[.0004,.00002,0],[.00002,.00045,0],[0,0,.0005]]))


def test_edit_guard_and_step():
    ui = Console()
    lab = ui.lab
    ui.command("mass+")
    ui.command("mu-")
    assert lab.world.model.body("spinner").mass[0]==.13
    assert lab.world.model.geom("spinner").friction[0]==.55
    state = lab.snap
    for kwargs in (dict(move=[0,0,-.15]),dict(move=[1,0,0]),dict(friction=[.1,-1,0]),dict(mass=-1)):
        with pytest.raises(ValueError):
            lab.edit("spinner",**kwargs)
        assert lab.snap is state
    ui.command("step")
    assert lab.world.tick==1
    ui.command("play")
    with pytest.raises(ValueError):
        lab.edit("spinner",mass=.2)
    with pytest.raises(ValueError):
        ui.command("step")
    assert lab.world.tick==1


def test_signed_load_and_external_input():
    lab = Lab()
    lab.step(1,{"spinner":[1.2,0,0,0,0,0]})
    assert lab.snap.bodies[-1].qvel[0]==pytest.approx(.01)
    lab.step(1)
    assert lab.snap.bodies[-1].qvel[0]==pytest.approx(.01)
    lab.reset()
    lab.step(900)
    hits = lab.ground_truth()["contacts"]
    for name,weight in [("spinner",.12),("sample_13",.36)]:
        support = []
        for c in hits:
            if name in (c["a"],c["b"]):
                sign = 1 if name==c["b"] else -1
                if sign*c["normal_a_to_b"][2]>.99:
                    support.append(sign*c["force_on_b_N"][2])
        assert sum(support)==pytest.approx(weight*9.81,rel=.01)


@pytest.mark.parametrize("case",["fall","rest","flat_low","flat_high","slope_low","slope_high","stack","impact"])
def test_rig(tmp_path,case):
    assert not experiment(tmp_path,case,1,"Newton")["failed"]


@pytest.mark.engine
def test_physical_presentation():
    assert verify()["stale_rejected"]


@pytest.mark.engine
def test_episode_and_failure(tmp_path):
    orphan = tmp_path/"dead"/"episode.writing"
    orphan.mkdir(parents=True)
    recover(tmp_path)
    assert orphan.with_suffix(".aborted").exists()
    with pytest.raises(OSError):
        record(tmp_path,[(1,{})],budget=1)
    assert not list(tmp_path.glob("*/episode"))
    path = record(tmp_path,[(20,{"spinner":[0,0,0,0,0,.001]}),(160,{})])
    assert audit(path)==3
    index = path/"episode.json"
    original = index.read_bytes()
    doc = json.loads(original)
    doc["observations"][1]["simulator_gt"]["bodies"][0]["position_m"][0] += .01
    index.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        audit(path)
    index.write_bytes(original)
    (path/"00001"/"rgb.png").write_bytes(b"broken")
    with pytest.raises(ValueError):
        audit(path)
