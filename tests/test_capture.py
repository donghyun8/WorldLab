"""P0-B tests. Engine cases use Vulkan Worker, including corrupted real replies."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest
from PIL import Image

import sdk.capture as sdk
from build_mode import Session
from core.ipc import Link, connect
from sdk.capture import Collection, Plan, audit, baseline, replay
from sdk.sampling import Sampler
from sensors.collection import read_frame, visible
from sensors.storage import commit


def small(**kwargs):
    return replace(Plan(width=128,height=128,count=4),**kwargs)


def test_plan_and_bounds(tmp_path):
    for options in [dict(seed=-1),dict(distance=[.9,.3]),dict(count=0),dict(channels=[]),
                    dict(writers=4),dict(name="../out"),dict(tint=[.2,float("nan")])]:
        with pytest.raises(ValueError):
            small(**options)
    job=Collection(small(quota_mib=1),tmp_path)
    assert job.run()["state"]=="failed" and not list((job.root/"frames").iterdir())
    for changes in [dict(distance=(.11,.11)),dict(mode="scene",shift=(.7,.7))]:
        with pytest.raises(ValueError):
            Sampler(small(**changes),baseline()).sample(0,0)
    s=Sampler(small(mode="condition",variable="occlusion",other="drum_14"),baseline())
    left,_=s.sample(0,0)
    right,_=s.sample(3,0)
    assert left.preview==right.preview
    assert [b for b in left.bodies if b not in right.bodies]==[left.bodies[1]]


def test_seed_random_access_and_isolation():
    p=small(count=10,mode="scene",sampling="random",seed=235)
    doc=baseline()
    a=Sampler(p,doc)
    b=Sampler(p,doc)
    for i in [6,1,7]:
        x,_=a.sample(i,0)
        b.sample(3,0)
        y,_=b.sample(i,0)
        assert x.bodies==y.bodies and x.preview==y.preview and a.params==b.params
    assert doc==baseline()
    b=Sampler(replace(p,seed=236),doc)
    b.sample(7,0)
    assert a.params!=b.params


def test_wrong_encoder_and_postwrite_corruption(tmp_path,monkeypatch):
    a=np.zeros((32,32,3),dtype=np.uint8)
    meta=dict(index=0,stored=["rgb"],tag={"modalities":["rgb"]})
    orig=Image.Image.save
    def wrong(self,fp,*args,**kwargs):
        return orig(Image.new("RGB",self.size,"red"),fp,*args,**kwargs)
    monkeypatch.setattr(Image.Image,"save",wrong)
    with pytest.raises(ValueError,match="roundtrip"):
        commit(tmp_path,"000000",{"rgb":a},meta,100000,validation="strict")
    assert not (tmp_path/"000000").exists()
    commit(tmp_path,"000000",{"rgb":a},meta,100000,validation="collection")
    with pytest.raises(ValueError,match="pixel"):
        read_frame(tmp_path/"000000")
    path=tmp_path/"000000"/"rgb.png"
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError,match="changed"):
        read_frame(path.parent,pixels=False)


@pytest.mark.engine
def test_orbit_gt_and_mask(tmp_path,monkeypatch):
    original=sdk.capture
    observations=[]
    def observed(*args):
        images,info=original(*args)
        observations.append(images["depth"])
        return images,info
    monkeypatch.setattr(sdk,"capture",observed)
    job=Collection(small(azimuth=(180.,180.),elevation=(25.,25.),distance=(.8,.8)),tmp_path)
    assert job.run()["state"]=="complete"
    path=job.root/"frames"/"000000"
    m,im=read_frame(path)
    gt=visible(path)
    labels=im["instance_id"]
    for name,entity in gt.items():
        ys,xs=np.where(labels==m["instances"][name])
        assert entity["visible_pixels"]==len(xs)
        assert entity["xyxy"]==([xs.min(),ys.min(),xs.max()+1,ys.max()+1] if len(xs) else None)
    # Optical pixel (64.5,64.5) hits the flat front of the unrotated 160 mm cube.
    angle=np.deg2rad(25)
    eye=np.array([-.97,-1.,1.0325])+[-.8*np.cos(angle),0,.8*np.sin(angle)]
    np.testing.assert_allclose(m["camera"]["position_m"],eye,atol=1e-12,rtol=0)
    # The amber cube has two 0.4 mm raised strips (assets/build.py).
    # Intersect each ray with all three finite front faces, away from bevels.
    errors=[]
    hits=set()
    for row in range(64,75):
        for col in range(58,71):
            u,v=(col+.5-64)/128,(row+.5-64)/128
            ray=np.array([np.cos(angle)-v*np.sin(angle),-u,-np.sin(angle)-v*np.cos(angle)])
            candidates=[]
            for depth,offset_y,offset_z,w,h in [(.08,0,0,.144,.144),
                    (.0804,0,.03,.091,.012),(.0804,-.027,-.012,.013,.07)]:
                dz=(-.97-depth-eye[0])/ray[0]
                point=eye+dz*ray
                if abs(point[1]+1-offset_y)<w/2 and abs(point[2]-1.0325-offset_z)<h/2:
                    candidates.append((dz,depth))
            z,depth=min(candidates)
            hits.add(depth)
            assert labels[row,col]==65535
            errors.append(abs(float(observations[0][row,col])-z)*1000)
    assert hits=={.08,.0804}
    render_mm=max(errors)
    quant_mm=np.max(abs(im["depth"]-1000*observations[0].astype(float)))
    print("FACE_Z_RENDER_MM",render_mm,"ALL_QUANT_MM",quant_mm)
    assert labels[64,64]==65535 and render_mm<=.05 and quant_mm<=.5
    assert audit(job.root)["state"]=="complete"
    path.joinpath("frame.json").write_text("{}")
    result=audit(job.root,recover=True)
    assert result["state"]=="partial" and result["missing"]==[0] and result["corrupt"]


@pytest.mark.engine
def test_condition_independence_and_replay(tmp_path):
    job=Collection(small(mode="condition",variable="sun",sun=(.3,5.)),tmp_path)
    assert job.run()["state"]=="complete"
    pairs=[read_frame(path) for path in sorted((job.root/"frames").iterdir())]
    m,a=pairs[0]
    n,b=pairs[-1]
    assert m["poses"]==n["poses"] and m["camera"]==n["camera"]
    assert m["params"]["sun"]==.3 and n["params"]["sun"]==5.
    assert np.any(a["rgb"]!=b["rgb"])
    assert all(np.array_equal(a[k],b[k]) for k in ("instance_id","depth"))
    job=Collection(small(mode="scene",sampling="random",validation="collection",seed=13),tmp_path)
    assert job.run()["state"]=="complete"
    other=replay(job.root,tmp_path)
    assert other.run()["state"]=="complete"
    for f in (job.root/"frames").iterdir():
        a,_=read_frame(f)
        b,_=read_frame(other.root/"frames"/f.name)
        for key in ("poses","camera","params","group_id","index","attempt","time_ns"):
            assert a[key]==b[key]
        assert a["collection_id"]!=b["collection_id"]
        print("SAME_DEVICE_EQUAL",a["checksums"]==b["checksums"])


@pytest.mark.engine
def test_subset_and_bounded_rejection(tmp_path):
    p=small(mode="condition",variable="tint",channels=("depth",))
    j=Collection(p,tmp_path)
    assert j.run()["state"]=="complete"
    f=j.root/"frames"/"000000"
    assert set(read_frame(f)[1])=={"depth"} and visible(f)["sample_13"]["visible_pixels"]>0
    p=small(aim=(70.,70.),elevation=(15.,15.),sampling="random",attempts=2,count=2)
    r=Collection(p,tmp_path).run()
    assert r["state"]=="failed" and r["rejected"]==4 and not r["committed"]
    assert r["reasons"]=={"Target invisible":4}


@pytest.mark.engine
@pytest.mark.parametrize("fault",["timeout","disconnect","bad_tag","space","incomplete"])
def test_worker_fail_closed(tmp_path,monkeypatch,fault):
    exchange=Link._exchange
    def inject(link,message,limit):
        if fault=="timeout":
            link.timeout=.09
            message["sensor"]["delay_ms"]=300
        if fault=="disconnect":
            link.sock.shutdown(2)
        result=exchange(link,message,limit)
        if fault=="incomplete":
            del result["sensor"]["passes"]["depth"]
        if fault=="bad_tag":
            result["sensor"]["passes"]["instance_id"]["tag"]["simulation_tick"]="-1"
        return result
    monkeypatch.setattr(Link,"_exchange",inject)
    if fault=="space":
        disk=sdk.shutil.disk_usage
        calls=[]
        def usage(path):
            calls.append(1)
            return disk(path)._replace(free=0 if len(calls)>1 else 2**32)
        monkeypatch.setattr(sdk.shutil,"disk_usage",usage)
    job=Collection(small(),tmp_path)
    r=job.run()
    print("CONTROLLED_FAULT",fault,r["errors"])
    assert r["state"]=="failed" and r["committed"]==0 and audit(job.root)["valid"]==0
    if fault!="space":
        diag=json.loads((job.root/"faults.jsonl").read_bytes())
        assert diag["incomplete"] and diag["attempted"]["collection_id"]==job.id
        assert diag["timeout"]==(fault=="timeout")
        print("DIAGNOSTIC",diag["phase"],diag["exception"])


@pytest.mark.engine
def test_abrupt_process_exit(tmp_path):
    code="""
from sdk.capture import Collection, Plan
from PIL import Image
import os, sys
orig=Image.Image.save
def die(self,*args,**kwargs):
    if (job.root/'frames'/'000000').exists():
        os._exit(73)
    return orig(self,*args,**kwargs)
Image.Image.save=die
job=Collection(Plan(width=128,height=128,count=4,writers=0),sys.argv[1])
job.run()
"""
    r=subprocess.run([sys.executable,"-c",code,str(tmp_path)],timeout=40)
    assert r.returncode==73
    root=next(tmp_path.iterdir())
    report=audit(root,recover=True)
    assert report["valid"]==1 and len(report["unfinished"])==1 and report["missing"]==[1,2,3]
    assert not list((root/"frames").glob("*.writing"))
    print("KILL_RECOVERY",report)


@pytest.mark.engine
def test_ui_preview_saturation_pause_stop_restore(tmp_path,monkeypatch):
    orig=sdk.save
    def slow(*args):
        time.sleep(.14)
        return orig(*args)
    monkeypatch.setattr(sdk,"save",slow)
    s=Session(tmp_path)
    with connect(s.bench.cfg,renderer="forward_plus",gameplay=True,timeout=20) as link:
        def step(*actions):
            s.update(link,.01,script=list(actions))
        def until(fn):
            deadline=time.monotonic()+25
            while not fn():
                assert time.monotonic()<deadline
                step()
                time.sleep(.015)
        step()
        step(["key",71])
        step()
        original=s.bench.document(s.view)
        step(["action","preview"])
        step()
        until(lambda:not s.panel.active())
        assert s.panel.preview and Path(s.panel.preview).is_file()
        step(["field","count","150"],["field","size"],["action","run"])
        step()
        j=s.panel.job
        until(lambda:j.status["committed"]>=4)
        step(["action","pause"])
        step()
        until(lambda:j.status["state"]=="paused" and j.status["queued"]==0)
        n=j.status["committed"]
        step(["down",1820,525],["up",1820,525],["key",66])
        step()
        assert j.status["committed"]==n and s.bench.document(s.view)==original
        step(["action","pause"])
        step()
        until(lambda:j.status["committed"]>n)
        step(["action","stop"])
        step()
        until(lambda:not s.panel.active())
        r=j.summary
        print("STOP",r["state"],r["committed"],r["queue_peak"],r["saturation_waits"])
        assert r["state"]=="stopped" and r["queue_peak"]==4 and r["saturation_waits"]>0
        assert audit(j.root)["valid"]==r["committed"]<150 and r["queued"]==0
        assert s.bench.document(s.view)==original
        step(["action","back"])
        step()
        assert s.panel is None
