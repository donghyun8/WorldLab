"""D: compare byte-exact observations and inject failures before storage."""
import json
import socket
import time

import numpy as np
import pytest

from bench_d import WORKSHOP, advance, CLIP
from core import scene
from core.ipc import Link, ProtocolError, connect
from physics.world import World
from sensors.camera import request, capture, MODES
from sensors.storage import commit, prepare


@pytest.mark.engine
@pytest.mark.parametrize("renderer",["mobile","forward_plus"])
@pytest.mark.parametrize("lit",[False,True])
def test_d_same_snapshot(renderer,lit):
    cfg=scene.load(WORKSHOP)
    world=World(cfg)
    snapshots=[world.observe(),advance(world),world.reset(),advance(world)]
    reference=[]
    for worker in [False,True]:
        with connect(cfg,timeout=15,worker=worker,renderer=renderer) as link:
            for i,snap in enumerate(snapshots):
                if i==2:
                    link.reset(snap)
                size=(640,480) if i%2==0 else (128,128)
                req=request(cfg,renderer,"session"+str(snap.scene_revision),size,CLIP,binary=True,lit=lit)
                images,meta=capture(link,snap,req)
                assert meta["sensor"]["main_disabled"] is worker
                assert meta["sensor"]["worker"] is worker
                assert not worker or meta["sensor"]["vsync"]==0
                assert int(meta["tag"]["request_id"])==i+1
                if not worker:
                    reference.append((images,meta))
                else:
                    image0,meta0=reference[i]
                    for field in ("profile","K","T_optical_from_world","tag"):
                        assert meta[field]==meta0[field]
                    for mode in MODES:
                        assert np.array_equal(images[mode],image0[mode]),(renderer,mode,i)
                    if i>=2:
                        for mode in MODES:
                            assert np.array_equal(images[mode],reference[i-2][0][mode])
    print("D_MATCH",renderer,"lit",lit,"snapshots",len(snapshots),"pixel differences 0")


@pytest.mark.engine
def test_d_delay_timeout(tmp_path):
    cfg=scene.load(WORKSHOP)
    world=World(cfg)
    req=request(cfg,"forward_plus","slow",(128,128),CLIP,binary=True,lit=True)
    prepare(tmp_path,128*128*3,3,2**20)
    with connect(cfg,worker=True,renderer="forward_plus",timeout=15) as link:
        def record(snap,delay):
            images,meta=capture(link,snap,dict(req,delay_ms=delay))
            commit(tmp_path,str(snap.simulation_tick),images,meta,2**20)
        record(world.observe(),0)
        t=time.perf_counter()
        record(advance(world),100)
        delayed=time.perf_counter()-t
        assert delayed>=.09
        link.timeout=.05
        t=time.perf_counter()
        with pytest.raises(TimeoutError):
            record(advance(world),250)
        elapsed=time.perf_counter()-t
        assert elapsed<1 and link.sock.fileno()==-1 and link.last_tick==1
        assert sorted(p.name for p in tmp_path.iterdir())==["0","1"]
        print("D_DELAY accepted_s",delayed,"timeout_s",elapsed,"intentional timeout 1, commits 2")
    with connect(cfg,worker=True,renderer="forward_plus",timeout=15) as link:
        # New transport cannot consume the late payload from the closed connection.
        snap=world.reset()
        link.reset(snap)
        images,meta=capture(link,snap,dict(req,tag=dict(req["tag"],episode_id="next")))
        assert meta["tag"]["scene_revision"]=="2"
        commit(tmp_path,"new_episode",images,meta,2**20)


@pytest.mark.engine
def test_d_corrupt_replies(tmp_path,monkeypatch):
    cfg=scene.load(WORKSHOP)
    world=World(cfg)
    req=request(cfg,"forward_plus","ep",(128,128),CLIP,binary=True,lit=True)
    rejected=0
    # In each case the real Godot response is changed just before Python validation.
    for fault in ("request_id","episode_id","scene_revision","simulation_tick","camera_id",
                  "calibration_id","render_profile_id","modalities","missing","short"):
        with connect(cfg,worker=True,renderer="forward_plus",timeout=15) as link:
            orig=link._exchange
            def inject(*args):
                reply=orig(*args)
                parts=reply["sensor"]["passes"]
                if fault=="missing":
                    del parts["instance_id"]
                elif fault=="short":
                    parts["depth"]["data"]=parts["depth"]["data"][:-4]
                else:
                    parts["rgb"]["tag"][fault]="wrong"
                return reply
            monkeypatch.setattr(link,"_exchange",inject)
            with pytest.raises((ProtocolError,ValueError)):
                images,meta=capture(link,world.observe(),req)
                commit(tmp_path,fault,images,meta,2**20)
            assert link.last_tick==-1 and link.sock.fileno()==-1
            assert not list(tmp_path.iterdir())
            rejected+=1
    print("D_CORRUPT injected",rejected,"committed 0")


@pytest.mark.engine
def test_d_previous_episode_arrives_after_reset(tmp_path,monkeypatch):
    cfg=scene.load(WORKSHOP)
    world=World(cfg)
    with connect(cfg,worker=True,renderer="forward_plus",timeout=15) as link:
        first=request(cfg,"forward_plus","old",(128,128),CLIP,binary=True)
        orig=link._exchange
        old=[]
        def replay(*args):
            reply=orig(*args)
            if not old:
                old.append(reply["sensor"]["passes"]["depth"].copy())
            else:
                reply["sensor"]["passes"]["depth"]=old[0]
            return reply
        monkeypatch.setattr(link,"_exchange",replay)
        capture(link,world.observe(),first)
        snap=world.reset()
        link.reset(snap)
        second=request(cfg,"forward_plus","new",(128,128),CLIP,binary=True)
        with pytest.raises(ProtocolError,match="stale"):
            images,meta=capture(link,snap,second)
            commit(tmp_path,"stale",images,meta,2**20)
        assert link.last_tick==-1 and not list(tmp_path.iterdir())


@pytest.mark.engine
def test_d_profile_frozen_per_connection():
    cfg=scene.load(WORKSHOP)
    world=World(cfg)
    with connect(cfg,worker=True,renderer="forward_plus",timeout=15) as link:
        def setup(**options):
            return request(cfg,"forward_plus","fixed",(128,128),CLIP,binary=True,lit=True,**options)
        req=setup()
        capture(link,world.observe(),req)
        snap=advance(world)
        for changed in (setup(shadows=False),setup(modes=["rgb"]),
                        dict(req,tag=dict(req["tag"],camera_id="unknown"))):
            with pytest.raises(ProtocolError):
                capture(link,snap,changed)
        assert link.serial==1 and link.last_tick==0
        _,meta=capture(link,snap,req)
        assert meta["tag"]["request_id"]=="2"


def test_d_mid_payload_eof():
    cfg=scene.load(WORKSHOP)
    client,server=socket.socketpair()
    with client,server:
        link=Link(client,cfg,.5)
        tag={"modalities":["rgb"]}
        header={"tag":tag,"sensor":{"passes":{"rgb":{"bytes":512}}}}
        server.sendall(json.dumps(header).encode()+b"\nshort")
        server.shutdown(socket.SHUT_WR)
        with pytest.raises(ConnectionError,match="truncated"):
            link._exchange({"tag":tag,"sensor":{"binary":True}})
        assert link.last_tick==-1


def test_d_incomplete_commit(tmp_path):
    with pytest.raises(ValueError,match="incomplete frame"):
        commit(tmp_path,"invalid",{"rgb":np.zeros((2,2,3),np.uint8)},{"tag":{"modalities":MODES}},2**20)
    assert not (tmp_path/"invalid").exists()
    assert len(list(tmp_path.glob("*.aborted")))==1


@pytest.mark.engine
@pytest.mark.parametrize("renderer",["forward_plus","mobile"])
def test_shadow_affects_rgb_only(renderer):
    cfg=scene.load(WORKSHOP)
    snap=World(cfg).observe()
    frames=[]
    for enabled in (False,True):
        req=request(cfg,renderer,"shadow",(640,480),CLIP,binary=True,lit=True,shadows=enabled)
        with connect(cfg,renderer=renderer,worker=True,timeout=15) as link:
            images,meta=capture(link,snap,req)
            assert meta["sensor"]["casters"]==15
            # A cold Mobile draw once lost lighting until the second draw.
            # Compare the first delivered request with an unchanged scene.
            again,_=capture(link,World(cfg).observe(1),req)
            for key in MODES:
                assert np.array_equal(images[key],again[key]),(renderer,enabled,key)
            frames.append(images)
    for key in ("depth","instance_id"):
        assert np.array_equal(frames[0][key],frames[1][key])
    changed=np.any(frames[0]["rgb"]!=frames[1]["rgb"],axis=-1)
    print("D_SHADOW",renderer,"different RGB pixels",int(changed.sum()))
    assert changed.any()
