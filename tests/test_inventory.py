"""Inventory acceptance against actual GPU captures and independent mask math."""
from contextlib import closing
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from build_mode import Session
from core.ipc import connect
from dataset import Inventory, verify_export
from examples.inventory_samples import collect
from sdk.inventory_panel import filters
from sdk.capture import Collection, Plan

pytestmark=pytest.mark.engine


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    path=tmp_path_factory.mktemp("captures")
    collect(path)
    return path


@pytest.fixture
def inv(source,tmp_path):
    db=Inventory(tmp_path/"catalog.sqlite")
    assert len(db.rebuild(source))==3
    assert not db.errors()
    return db


def test_pixel_truth_and_filters(inv):
    rows=inv.search(limit=-1,**filters("mode=scene entity=sample_13 distance=0.7:1.1 yaw=-35:35 pixels=1:"))
    assert 0<len(rows)<9
    for r in rows:
        item=inv.load(r["fid"])
        path=Path(r["path"])
        for key in ("rgb","depth","instance_id"):
            with Image.open(path/(key+".png")) as im:
                raw=np.array(im)
            if key=="depth":
                assert item["depth_m"].dtype==np.float32
                np.testing.assert_array_equal(np.rint(item["depth_m"]*1000),raw)
            else:
                np.testing.assert_array_equal(raw,item[key])
        obj=item["objects"]["sample_13"]
        y,x=np.nonzero(item["instance_id"]==65535)
        assert obj["xyxy"]==[x.min(),y.min(),x.max()+1,y.max()+1]
        assert obj["visible_pixels"]==len(x)
        assert obj["semantic"]=="test_object"
        assert obj["position_m"]==item["meta"]["poses"]["sample_13"]["position_m"]
        assert .7<=np.linalg.norm(np.subtract(obj["position_m"],item["meta"]["camera"]["position_m"]))<=1.1
        np.testing.assert_array_equal(item["K"],[[480,0,320],[0,480,240],[0,0,1]])
        np.testing.assert_allclose(item["T_optical_from_world"]@[*item["meta"]["camera"]["position_m"],1],
                                   [0,0,0,1],atol=1e-12)
    assert inv.count(mode="scene",dx=(-.04,.04),turn=(-35,35),sun=(1,4),area=(1,None))==9
    assert inv.count(mode="condition",entity="sample_13",dy=(-.2,.2))==9
    with pytest.raises(ValueError):
        inv.search(**{"unsafe OR 1":1})


def test_negative_target_and_absent_class(inv,tmp_path):
    assert inv.count(negative="only")==1 and inv.count(negative="exclude")==26
    r,=inv.search(negative="only")
    assert r["idx"]==4
    item=inv.load(r["fid"])
    assert item["objects"]["brick_15"]["xyxy"] is None
    assert item["objects"]["sample_13"]["visible_pixels"]>0
    assert inv.statistics()["negative"]==1
    inv.split(seed=3)
    export=tmp_path/"mugs"
    report=inv.export(export,classes=["mug"])
    assert report["negative"]==inv.count(semantic="mug",negative="only")>0
    assert sum(not f.read_bytes() for f in export.glob("labels/*/*.txt"))==report["negative"]


def test_group_holdout_and_reconstruction(inv,source):
    a=inv.split(seed=101,by="condition",holdout={"occlusion":"test"})
    assert inv.count(condition="occlusion",split="test")==9
    assert len(inv.dataset(split="train"))==9
    assert len({inv.dataset(split=k)[0]["meta"]["group_id"] for k in a["counts"]})==3
    assert inv.split(seed=101,by="condition",holdout={"occlusion":"test"})==a
    inv.path.unlink()
    inv.rebuild(source)
    assert inv.recipe()==a
    for by in ("asset","scene"):
        with pytest.raises(ValueError,match="independent groups"):
            inv.split(by=by)
    assert inv.recipe()==a
    assert inv.split(by="collection",ratios=(1,0,0))["counts"]=={"train":27}


def test_shared_batch_and_copied_collection(tmp_path):
    for i in (0,1):
        Collection(Plan(count=2,width=128,height=128,group="repeat",seed=i),tmp_path).run()
    inv=Inventory(tmp_path/"data.db")
    inv.rebuild(tmp_path)
    assert inv.count()==4
    with pytest.raises(ValueError,match="independent groups"):
        inv.split(by="collection",ratios=(.5,.5,0))
    inv.split(ratios=(1,0,0))
    assert inv.export(tmp_path/"copy")["duplicates"]==2
    shutil.copytree(next(tmp_path.glob("workbench-*")),tmp_path/"replica")
    inv.rebuild(tmp_path)
    assert inv.count()==4 and "duplicate" in inv.errors()[0]["reason"]


def test_missing_changed_and_unpublished(inv,source,tmp_path):
    subset=tmp_path/"broken"
    shutil.copytree(next(source.glob("Workbench-*")),subset)
    frames=subset/"frames"
    inv.split()
    inv.rebuild(subset)
    assert {e["kind"] for e in inv.errors()}=={"split"}
    r=inv.search(frame=0)[0]
    (frames/"000000"/"depth.png").write_bytes(b"bad")
    with pytest.raises(ValueError):
        inv.load(r["fid"])
    (frames/"000001"/"rgb.png").unlink()
    (frames/"000002"/"frame.json").write_text('{"status":"writing"}')
    (frames/"000003").rename(frames/"000003.writing")
    (frames/"000004").rename(frames/"x.aborted")
    inv.rebuild(subset)
    assert inv.count()==4 and inv.collections()[0]["state"]=="partial"
    assert inv.statistics()["errors"]==dict(corrupt=5,excluded=2,split=1)
    assert inv.count(split="train")==0


def test_rebuild_process_crash_and_repair(inv,source):
    with closing(inv.connect()) as db,db:
        db.execute("DELETE FROM frames WHERE idx=4")
    assert inv.count()==24
    code="""import os,sys
from dataset import Inventory
Inventory(sys.argv[1]).rebuild(sys.argv[2],progress=lambda *_: os._exit(29))
"""
    assert subprocess.run([sys.executable,"-c",code,str(inv.path),str(source)]).returncode==29
    assert inv.count()==24
    inv.rebuild(source)
    assert inv.count()==27
    inv.path.write_bytes(b"invalid database")
    inv.rebuild(source)
    assert inv.count()==27


def test_export_and_injected_faults(inv,tmp_path):
    out=tmp_path/"export"
    inv.split()
    with pytest.raises(OSError):
        inv.export(out,quota_mib=1)
    assert not out.exists()
    result=inv.export(out,["mug","test_object"])
    assert result["frames"]==27 and result["boxes"]==118
    doc=json.loads((out/"manifest.json").read_bytes())
    for r in inv.search(limit=-1):
        f=r["fid"]
        part=doc["frames"][f]["split"]
        label=out/"labels"/part/(f+".txt")
        mask=inv.load(f)["instance_id"]
        rows=[line.split() for line in label.read_text().splitlines()]
        for i in np.unique(mask):
            if i!=65535:
                continue
            y,x=np.where(mask==i)
            assert any(k=="1" and np.allclose(
                [(float(cx)-float(w)/2)*640,(float(cy)-float(h)/2)*480,
                 (float(cx)+float(w)/2)*640,(float(cy)+float(h)/2)*480],
                [x.min(),y.min(),x.max()+1,y.max()+1],rtol=0,atol=1e-6)
                for k,cx,cy,w,h in rows)
    extra=label.with_name("extra.txt")
    extra.touch()
    with pytest.raises(ValueError,match="unpaired"):
        verify_export(out)
    extra.unlink()
    label.write_text("0 0 0 0 0")
    with pytest.raises(ValueError,match="corrupt"):
        verify_export(out)
    label.unlink()
    with pytest.raises(FileNotFoundError):
        verify_export(out)


def test_optional_channels(tmp_path):
    Collection(Plan(channels=("depth",),count=2,width=128,height=128),tmp_path).run()
    inv=Inventory(tmp_path/"idx.db")
    inv.rebuild(tmp_path)
    item=inv.dataset()[0]
    assert "rgb" not in item and "instance_id" not in item and item["objects"]["sample_13"]["xyxy"]
    inv.split(ratios=(1,0,0))
    with pytest.raises(ValueError,match="missing RGB"):
        inv.export(tmp_path/"out")


def test_manual_and_inventory_window(tmp_path):
    s=Session(tmp_path)
    with connect(s.bench.cfg,renderer="forward_plus",gameplay=True,timeout=20) as link:
        def send(*events):
            return s.update(link,.016,script=list(events))
        send()
        send(["key",67])
        send(["down",720,600],["up",720,600])
        _,shot,_=send()
        assert shot
        send(["key",66])
        send(["key",73])
        send()
        panel=s.panel
        panel.thread.join(10)
        assert panel.report()["count"]==1, (panel.report(),panel.inv.errors())
        frame=panel.inv.dataset()[0]
        assert frame["meta"]["tag"]==shot[1]["tag"]
        assert np.array_equal(frame["rgb"],shot[0]["rgb"])
        send(["action","depth"])
        send()
        panel.thread.join(10)
        assert panel.report()["channel"]=="depth"
        send(["action","back"])
        send()
        assert s.panel is None
