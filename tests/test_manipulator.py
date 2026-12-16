import json

import mujoco as mj
import numpy as np
import pytest

from core.ipc import connect
from physics.omx import scene
from robot_mode import Panel
from sdk.manipulator import Manipulator,trajectory
from sdk.robot_episode import audit,record
from verify_grasp import case
from verify_omx import validate
from verify_robot_camera import check, compare


def test_urdf_and_jacobian():
    assert validate()["samples"]==81


def test_actuation_clocks_and_limits():
    cfg = scene()
    cfg["omx"]["control_ns"] = 5000000
    r = Manipulator(cfg)
    assert r.control==5 and r.sample==50
    before = r.observe()
    assert r.model.neq==1 and r.model.eq_type[0]==mj.mjtEq.mjEQ_JOINT
    assert r.model.nu==6 and len(before.joints)==7
    r.command(np.zeros(5),0)
    assert r.observe().joints==before.joints
    r.advance()
    assert r.tick==5 and r.observe().joints!=before.joints
    assert np.all(np.abs(r.data.actuator_force)<=np.array([1.5]*3+[.52,.52,.2])+1e-10)
    r.stop()
    r.advance()
    assert r.tick==5
    assert r.reset().joints==before.joints
    for j in range(5):
        for sign in (-1,1):
            with pytest.raises(ValueError):
                r.command(np.eye(5)[j]*7*sign)
    cfg["omx"]["control_ns"] = 5500000
    with pytest.raises(ValueError):
        Manipulator(cfg)


@pytest.mark.parametrize("name",["Newton_1","CG_0.5","mu0.08","torque0.007","offset0.055"])
def test_contact_motion(name):
    r = Manipulator(case(name))
    z = []
    loads = []
    for phase,q,g in trajectory(r):
        r.command(q,g)
        r.advance()
        z.append(r.data.body("block").xpos[2]-.9725)
        if phase=="hold":
            hits = r.contact_state()
            loads.append([sum(c["normal_N"] for c in hits if k in (c["a"],c["b"]))
                          for k in ("link6","link7")])
    if name.startswith(("CG","Newton")):
        assert np.min(loads)>0 and max(z)>.05 and abs(z[-1])<.002
        assert np.linalg.norm(r.data.body("block").xpos[:2]-[-.8817353,-1.1216351])<.015
    else:
        assert max(z)<.05 and np.max(loads)==0


@pytest.mark.engine
def test_robot_ui():
    ui = Panel()
    with connect(ui.r.cfg,renderer="forward_plus",gameplay=True,timeout=25) as link:
        ui.present(link,auto=True)
        for key,cmd in [("Tab","select"),("Tab","select"),("J","joint"),("G","grip"),
                        ("A","-x"),("C","camera"),("N","step"),("R","reset"),("P","pick")]:
            info,_,_ = ui.present(link,auto=True,key=key)
            assert info["commands"]==[cmd]
            ui.command(cmd)
            ui.present(link,auto=True)
        assert ui.camera=="wrist" and ui.plan and not ui.paused


@pytest.mark.engine
def test_robot_camera_alignment():
    check({cam:compare(cam) for cam in ("preview","wrist")})


@pytest.mark.engine
def test_short_failure_record(tmp_path):
    cfg = case("mu0.08")
    cfg["omx"]["sensor_ns"] = 500000000
    with pytest.raises(OSError):
        record(tmp_path,cfg,budget=1)
    assert not list(tmp_path.glob("*/episode"))
    dest = record(tmp_path,cfg)
    assert not audit(dest)["success"]
    index = dest/"episode.json"
    doc = json.loads(index.read_bytes())
    assert len(doc["observations"])==17
    doc["observations"][0]["actions"][0]["applied"][0] += .1
    index.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        audit(dest)
