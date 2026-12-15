"""Build Mode acceptance: numeric oracle, safe restore, real window and GPU."""
import json
import math
import os

import numpy as np
import pytest
from PIL import Image

from build_mode import Session
from core import scene
from core.ipc import connect, ProtocolError
from physics.layout import Bench
from sensors.camera import capture
from spike_c import config, STUDIO


def xyz(a,b,c):
    x,y,z=np.cos([a,b,c])
    u,v,w=np.sin([a,b,c])
    return (np.array([[z,-w,0],[w,z,0],[0,0,1]]) @
            np.array([[y,0,v],[0,1,0],[-v,0,y]]) @
            np.array([[1,0,0],[0,x,-u],[0,u,x]]))


def test_compiled_once_and_absolute_pose():
    b=Bench()
    original=scene.load(STUDIO)
    assert b.world.names==tuple(b.entries)
    assert [o["id"] for o in original["objects"] if o["role"]=="Interactive"]==["spinner"]
    assert {o["id"]:o["instance_id"] for o in original["objects"]}=={
        k:o["instance_id"] for k,o in b.objects.items()}
    w=b.world
    model=w.model
    assert model.nq==28 and model.nv==24
    for i,d in enumerate([-.03,-.02,.12]):
        b.edit("move",d,i)
    angles=[.31,-.43,.64]
    for i,angle in enumerate(angles):
        snap=b.edit("rotate",angle,i)
    assert w.model is model and snap.scene_revision==4
    body=w.data.body("sample_13")
    np.testing.assert_allclose(body.xpos,[-1.,-1.02,1.1525],rtol=0,atol=1e-12)
    np.testing.assert_allclose(body.xmat.reshape(3,3),xyz(*angles),rtol=0,atol=1e-12)
    b.edit("land")
    assert abs(body.xpos[2]-.9525-.08*sum(abs(xyz(*angles)[2])))<1e-12


def test_rejected_edits_preserve_live_state():
    b=Bench()
    before=b.world.observe(12)
    for cmd in [("xy",[-.825,-1.4]),("move",-.001,2),("move",1,2),("move",-1,1),
                ("spin",4),("xy",[0,float("nan")])]:
        with pytest.raises(ValueError):
            b.edit(*cmd)
        assert b.world.observe()==before
    b.selected="brick_15"
    with pytest.raises(ValueError,match="clearance"):
        b.edit("spin",.5)
    with pytest.raises(ValueError,match="Select"):
        b.pick([-.9,-1.2,2.],[0,0,-1])
    assert b.selected=="brick_15"
    b.drag([0,0,0],[1,0,0])
    assert b.world.observe()==before


def test_spin_contact_and_tilt():
    b=Bench()
    for name in ("sample_13","drum_14"):
        b.selected=name
        b.edit("spin",.5)
        with pytest.raises(ValueError,match="Stop"):
            b.edit("rotate",.1,0)
        for _ in range(100):
            b.world.observe(50)
            b.check(b.world.data)
        j=b.world.data.joint(name)
        np.testing.assert_allclose(j.qvel,[0,0,0,0,0,.5],rtol=0,atol=1e-12)
        np.testing.assert_allclose(b.world.data.body(name).xmat.reshape(3,3),xyz(0,0,5),rtol=0,atol=1e-11)
        b.edit("land")
        assert not np.any(j.qvel)


def test_restore_in_new_session(tmp_path):
    s=Session(tmp_path)
    b=s.bench
    b.selected="drum_14"
    b.edit("spin",-.3)
    b.world.observe(115)
    b.save(s.path,s.view)
    other=Session(tmp_path).bench
    snap,view=other.restore(s.path)
    assert snap.simulation_tick==0 and snap.scene_revision==5
    assert other.selected==b.selected and view==s.view
    np.testing.assert_allclose(other.world.data.qpos,b.world.data.qpos,atol=1e-14,rtol=0)
    np.testing.assert_array_equal(other.world.data.qvel,b.world.data.qvel)


def test_failed_save_and_invalid_load(tmp_path,monkeypatch):
    s=Session(tmp_path)
    b=s.bench
    b.save(s.path,s.view)
    saved=s.path.read_bytes()
    b.edit("move",.04,2)
    with monkeypatch.context() as m:
        def fail(*args):
            raise OSError("replace failed")
        m.setattr(os,"replace",fail)
        with pytest.raises(OSError):
            b.save(s.path,s.view)
    assert saved==s.path.read_bytes() and not list(tmp_path.glob("*.writing"))
    before=b.world.observe(50)
    for corrupt in (lambda d:d.update(manifest_sha256="foreign"),
                    lambda d:d["objects"].pop("drum_14"),
                    lambda d:d["objects"].update(extra={}),
                    lambda d:d["camera"].update(quat_xyzw=[0]*4),
                    lambda d:d["objects"]["brick_15"].update(qvel=[1]*6),
                    lambda d:d["objects"]["sample_13"].update(position_m=[-.825,-1.4,1.05]),
                    lambda d:d["objects"]["spinner"].update(position_m=[float("nan")]*3)):
        data=json.loads(saved)
        corrupt(data)
        s.path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            b.restore(s.path)
        assert b.world.observe()==before


@pytest.mark.engine
def test_build_runtime_and_sensor(tmp_path):
    s=Session(tmp_path)
    b=s.bench
    def tap(x,y):
        return [["down",x,y],["up",x,y]]
    with connect(b.cfg,renderer="forward_plus",gameplay=True,timeout=20) as link:
        def send(events=None):
            return s.update(link,.016,script=events or [])
        info,_,_=send()
        token=info["shown"]["tag"]["episode_id"]
        send(tap(1823,774))
        send()
        assert b.world.data.joint("sample_13").qvel[5]==pytest.approx(math.pi/12)
        send(tap(1600,835))
        send(tap(1790,696))
        send(tap(1823,526))
        send()
        assert s.fine and b.world.data.joint("sample_13").qpos[0]==pytest.approx(-.969)
        send(tap(1790,696))
        send([["down",1184,583]])
        send([["drag",1090,624]])
        send([["up",1090,624]])
        assert b.selected=="brick_15"
        j=b.world.data.joint("brick_15")
        assert j.qpos[0]<-1.05 and j.qpos[1]>-1.45
        send(tap(1750,455))
        for y in (526,580,630):
            send(tap(1823,y))
        info,_,_=send(tap(1590,949))
        assert info["reads"]==0
        node=info["shown"]["bodies"]["brick_15"]
        x,y,z=j.qpos[:3]
        B=np.array([[0,-1,0],[0,0,1],[-1,0,0]])
        R=xyz(*([math.pi/12]*3))@xyz(0,0,.35)
        pe=np.max(abs(np.array(node["origin"])-[-y,z,-x]))
        re=np.max(abs(np.array(node["columns"]).T-B@R@B.T))
        print("BUILD_ORACLE",pe,re)
        assert pe<1e-6 and re<1e-6
        saved=b.document(s.view)
        old=s.last
        send()
        assert json.loads(s.path.read_bytes())==saved
        send(tap(1630,888))
        send()
        assert j.qpos[0]==pytest.approx(-.992)
        send(tap(1740,950))
        info,_,_=send()
        assert info["shown"]["tag"]["episode_id"]!=token
        assert s.last.simulation_tick==0 and s.last.scene_revision==5
        assert b.document(s.view)==saved
        with pytest.raises(ProtocolError,match="stale"):
            link.apply(old)
        send([["key",67]])
        info,_,_=send(tap(720,600))
        snap=s.last
        after,shot,metrics=send()
        assert after["reads"]==3 and after["recording_reads"]==0
        im,meta=shot
        assert meta["tag"]==info["shown"]["tag"]
        assert set(meta["layout"]["objects"])==set(b.entries)
        for body in snap.bodies:
            assert tuple(meta["layout"]["objects"][body.name]["position_m"])==body.pose.position_m
            x,y,z=np.array(meta["T_optical_from_world"])[:3]@[*body.pose.position_m,1]
            assert im["instance_id"][int(240+480*y/z),int(320+480*x/z)]==b.objects[body.name]["instance_id"]
        path=s.root/meta["tag"]["request_id"].zfill(6)
        assert json.loads((path/"frame.json").read_bytes())["status"]=="committed"
        for key,raw in im.items():
            with Image.open(path/(key+".png")) as png:
                pixels=np.array(png)
            if key=="depth":
                assert np.max(abs(pixels-raw.astype(float)*1000))<=.5
            else:
                np.testing.assert_array_equal(pixels,raw)
        assert all(metrics[k]>0 for k in ("read_png_ms","verify_ms","write_ms","rename_ms","png_ms"))
        info,_,_=send([["key",66]])
        assert info["editing"]
    cfg=dict(b.cfg,scene_revision=snap.scene_revision)
    with connect(cfg,renderer="forward_plus",worker=True,timeout=20) as link:
        arr,_=capture(link,snap,config(cfg,"forward_plus","worker"))
        assert set(arr)==set(im)=={"rgb","depth","instance_id"}
        diff={k:int(np.count_nonzero(arr[k]!=im[k])) for k in arr}
        print("BUILD_SENSOR_DIFFERENCES",diff)
        assert not any(diff.values())
