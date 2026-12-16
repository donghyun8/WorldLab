"""P0-D. Optional adapter/engine checks require requirements-deploy and local weights."""
from dataclasses import replace
from pathlib import Path
import importlib.util
import json
import os
import time

import numpy as np
import pytest

from build_mode import Session
from core.ipc import connect
from dataset import Inventory
from sdk.deploy import Runner, Config
from sdk.detection import Observation, Source, Transform, evaluate, iou
from sdk.evaluation import offline, offline_item, results
from sdk.sampling import look


def test_transform_absolute():
    # Original 640x480 -> 320x240 with 40 rows of padding above and below.
    t=Transform.fit(640,480,320)
    assert t.restore([20,50,200,240])==[40,20,400,400]
    assert t.restore([0,0,320,320])==[0,0,640,480]
    # Non-square stretch with nonzero ROI, no border.
    t=Transform.fit(800,600,256,crop=(100,80,500,280),letterbox=False)
    assert t.restore([64,32,192,128])==[200,105,400,180]
    t=Transform.fit(7,5,10)
    assert t.padding==(0,1,0,2)
    assert np.allclose(t.restore([2,2,8,6]),[1.4,5/7,5.6,25/7])
    with pytest.raises(ValueError):
        t.restore([0,0,np.nan,4])


def test_matching():
    assert iou([0,0,6,5],[2,0,8,5])==.5
    truth={"red":dict(xyxy=[0,0,6,5],visible_pixels=30,semantic="test_object"),
           "hidden":dict(xyxy=None,visible_pixels=0,semantic="test_object")}
    rows=[dict(xyxy=[2,0,8,5],confidence=c,semantic=k) for c,k in
          [(.6,"test_object"),(.8,"mug"),(.9,"test_object"),(.2,"test_object")]]
    opts={"mug","test_object"}
    e=evaluate(rows,truth,opts)
    assert [e[k] for k in ("tp","fp","fn","precision","recall")]==[1,2,0,1/3,1.]
    assert e["matches"][0]["prediction"]==2
    assert evaluate(rows,{},opts)["fp"]==3
    assert evaluate([],truth,opts)["fn"]==1
    assert evaluate([],{},opts)["recall"] is None


def test_input_boundary():
    obs=Observation(Source("f",42,"c",3,"e","k","p"),np.zeros((16,21,3),np.uint8),
                    np.ones((16,21),np.float32),np.eye(3),np.eye(4),{},1)
    assert set(obs.inputs(["rgb"]))=={"rgb"}
    assert len(obs.inputs(["rgb","K","T_optical_from_world","depth_m"]))==4
    for field in ("poses","target","instance_id","metadata","semantic"):
        with pytest.raises(ValueError):
            obs.inputs(["rgb",field])
    with pytest.raises(ValueError):
        replace(obs,rgb=obs.rgb.astype(np.float32)).inputs(["rgb"])
    with pytest.raises(ValueError):
        replace(obs,depth_m=obs.depth_m.astype(np.uint16)).inputs(["rgb","depth_m"])
    with pytest.raises(ValueError):
        Runner(Config(path="missing-local.pt"))
    with pytest.raises(ValueError):
        Runner(Config(size=0))


@pytest.fixture
def inv():
    if not os.getenv("WORLDLAB_DB"):
        pytest.skip("set WORLDLAB_DB to indexed inventory_samples")
    return Inventory(os.environ["WORLDLAB_DB"])


@pytest.fixture
def item(inv):
    return offline_item(inv,inv.dataset().ids[0])


if importlib.util.find_spec("cv2"):
    from experiments.detectors import Color

    class Slow(Color):
        def preprocess(self,inputs):
            assert set(inputs)=={"rgb"}
            return super().preprocess(inputs)

        def infer(self,x):
            time.sleep(.2)
            return super().infer(x)

    class Broken(Color):
        def infer(self,x):
            raise RuntimeError("injected failure")

    class Limited(Color):
        def infer(self,x):
            import torch
            torch.cuda.set_per_process_memory_fraction(.001)
            # Real allocator rejection with an 8 MiB process cap on this GPU.
            torch.empty((64*1024*1024,),device="cuda",dtype=torch.uint8)
            return super().infer(x)


def probe(name,timeout=5):
    return Runner(Config(adapter="test_deployment:"+name,timeout=timeout))


def test_saturation_and_reset(item,inv):
    frames=[offline_item(inv,f) for f in inv.dataset().ids[:8]]
    with probe("Slow") as r:
        for obs,truth,params in frames:
            r.submit(obs,truth,params)
        first,last=r.poll(True),r.poll(True)
        assert first["source"]["frame_id"]==frames[0][0].source.frame_id
        assert last["source"]["frame_id"]==frames[-1][0].source.frame_id
        assert r.dropped==6 and r.peak==2
        for f in frames[:2]:
            r.submit(*f)
        r.reset()
        assert r.invalidated==2 and r.poll() is None
        print("BOUNDED",r.peak,r.dropped,r.invalidated)


@pytest.mark.parametrize("name,timeout,kind",[("Broken",5,RuntimeError),("Slow",.04,TimeoutError),
                                                ("Limited",40,RuntimeError)])
def test_fail_closed(item,name,timeout,kind):
    if name=="Limited" and not os.getenv("WORLDLAB_CUDA"):
        pytest.skip("requires NVIDIA device")
    with probe(name,timeout) as r:
        with pytest.raises(kind) as ex:
            r.sync(*item)
        assert r.done==0
        if name=="Limited":
            assert "out of memory" in str(ex.value).lower()
        elif name=="Broken":
            assert "injected failure" in str(ex.value)
        print("CONTROLLED",name,ex.value)
    assert not r.process.is_alive()


def test_wrong_tick(item):
    with probe("Slow") as r:
        r.submit(*item)
        obs,truth,params=r.current
        r.current=(replace(obs,source=replace(obs.source,tick=obs.source.tick+1)),truth,params)
        with pytest.raises(RuntimeError,match="wrong source"):
            r.poll(True)
        assert not r.done


def test_offline(inv,tmp_path):
    path=tmp_path/"eval.jsonl"
    with Runner(Config()) as r:
        rows=list(offline(inv,r,path))
        assert len(rows)==inv.count()==r.done and r.dropped==0
        assert [x["source"]["frame_id"] for x in rows]==inv.dataset().ids
        assert len(list(results(path,condition="occlusion")))==9
        assert len(list(results(path,failures=True)))>0
        for row in rows:
            item=inv.load(row["source"]["frame_id"])
            assert int(item["meta"]["tag"]["simulation_tick"])==row["source"]["tick"]
            for obj in row["evaluation"]["gt"]:
                assert item["objects"][obj["entity"]]["xyxy"]==obj["xyxy"]
        print("OFFLINE",r.done,len(list(results(path,failures=True))))


@pytest.mark.engine
def test_game_sources_and_overlay(tmp_path):
    pytest.importorskip("cv2")
    s=Session(tmp_path)
    s.bench.selected="spinner"
    s.bench.edit("spin",0)
    with connect(s.bench.cfg,renderer="forward_plus",gameplay=True,timeout=20) as link:
        def step(*events):
            return s.update(link,.016,script=list(events))
        step()
        step(["key",80])
        step()
        step(["field","mode"],["action","start"])
        step()
        panel=s.panel
        try:
            deadline=time.monotonic()+30
            while panel.record is None:
                assert not panel.error and time.monotonic()<deadline
                step()
            for _ in range(3):
                _,(a,m),_=step()
            step(["action","gt"],["action","pred"])
            step()
            _,(b,n),_=step()
            assert not panel.gt and not panel.pred
            for key in ("rgb","depth","instance_id"):
                assert np.array_equal(a[key],b[key]),key
            print("OVERLAY EXACT",list(a),"ticks",m["tag"]["simulation_tick"],n["tag"]["simulation_tick"])
            s.bench.edit("spin",1.5)
            s.bench.save(s.path,s.view)
            before=s.last
            for i in range(18):
                s.view=look(np.array([-1.95,-1.1-.01*i,1.65]),np.array([-1,-1.2,1.03]))
                info,(_,meta),_=step()
                src=panel.record["source"]
                assert src["tick"]==before.simulation_tick==int(meta["tag"]["simulation_tick"])
                assert src["frame_id"]==meta["tag"]["episode_id"]+"-"+meta["tag"]["request_id"]
                assert info["pinned"]<=4
                before=s.last
            assert panel.runner.done==panel.runner.submitted and panel.runner.dropped==0
            print("SYNC",panel.runner.done)
            step(["field","mode"],["field","adapter"],["field","adapter"],
                 ["field","module","test_deployment:Slow"],["action","start"])
            step()
            while not panel.runner.current:
                assert not panel.error and time.monotonic()<deadline
                step()
            revision=s.last.scene_revision
            s.cmd["edits"]=[["load"]]
            info,shot,_=step()
            assert not info["model_source"] and shot is None and panel.record is None
            assert s.last.scene_revision==revision+1 and panel.runner.invalidated>=1
            while not panel.record:
                assert not panel.error and time.monotonic()<deadline
                step()
            assert panel.record["source"]["revision"]==revision+1
            print("RESET",panel.runner.invalidated,"new revision",revision+1)
            step(["action","stop"])
            step()
            step(["field","path","bad_model.pt"],["action","start"])
            step()
            assert panel.status=="error" and not panel.runner
            step(["action","back"])
            info,shot,_=step()
            assert s.panel is None and info["editing"] and not shot
        finally:
            panel.close()


def test_actual_checkpoint(item):
    if not os.getenv("WORLDLAB_CUDA"):
        pytest.skip("requires NVIDIA device and local YOLO11n")
    cfg=Config("yolo",".tools/weights/yolo11n.pt","cuda",640,.1,timeout=30)
    with Runner(cfg) as r:
        row=r.sync(*item)
        assert row["memory"]["allocated"]>0
        assert row["model"]["mapping"]=={41:"mug",56:"seat",58:"plant"}
        assert row["model"]["fields"]==["rgb"]
        assert row["source"]["frame_id"]==item[0].source.frame_id
        print("YOLO",row["model"],row["detections"],row["ms"])
        for d in row["detections"]:
            assert d["semantic"]==r.model["mapping"].get(d["index"])
            x,y,a,b=d["xyxy"]
            assert 0<=x<a<=640 and 0<=y<b<=480
