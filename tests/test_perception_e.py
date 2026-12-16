"""Experiment checks, including the real sensor and optional frozen run evidence."""
from pathlib import Path
import json
import os

import numpy as np
import pytest

from experiments.collect_e import build, LABELS, CLASSES, Plan, Collection, Inventory, baseline, layout
from experiments.conditions_e import sweep
from experiments.eval_e import choose
from sdk.sampling import Sampler
from sensors.collection import read_frame


def base(tmp_path):
    (tmp_path/"build").mkdir()
    (tmp_path/"build/layout-01.json").write_text(json.dumps(baseline()))
    return tmp_path


def test_e_taxonomy_is_only_a_view():
    b=Sampler(Plan(labels=LABELS),baseline()).b
    assert [b.objects[k]["instance_id"] for k,_ in LABELS]==[65535,2049,10001]
    assert [b.objects[k]["semantic"] for k,_ in LABELS]==CLASSES
    assert all(o["semantic"]=="test_object" for o in b.cfg["objects"] if o["id"] in b.entries)
    with pytest.raises(ValueError):
        Sampler(Plan(labels=(("unknown","cube"),)),baseline())
    with pytest.raises(ValueError):
        Plan(labels=LABELS*2)
    with pytest.raises(ValueError):
        Plan(sun_yaw_rad=np.nan)


def test_e_split_geometry(tmp_path):
    root=base(tmp_path)
    groups=[layout(root,i) for i in [*range(34),50,51,52]]
    assert len({tuple(tuple(o["position_m"]) for o in g["objects"].values()) for g in groups})==37
    for doc in groups:
        baseline(doc)


def test_e_occlusion_fixed(tmp_path):
    root=base(tmp_path)
    p,d=sweep(root,0,"occlusion")
    s=Sampler(p,baseline(d))
    shots=[s.sample(i,0)[0] for i in (0,6,12)]
    assert all(snap.preview==shots[0].preview for snap in shots)
    positions=[]
    for snap in shots:
        items={b.name:b.pose for b in snap.bodies}
        positions.append(items.pop(p.other).position_m)
        if snap==shots[0]:
            ref=items
        else:
            assert ref==items
    assert np.allclose(np.diff(positions,axis=0),[[0,.24,0],[0,.24,0]],atol=1e-12)


def test_e_no_test_selection():
    with pytest.raises(ValueError,match="validation only"):
        choose([dict(conditions=dict(split="test"))])


@pytest.mark.engine
def test_e_real_light_and_id(tmp_path):
    jobs=[]
    for yaw in (0.,1.4):
        p=Plan(labels=LABELS,count=1,width=320,height=240,sun_yaw_rad=yaw)
        job=Collection(p,tmp_path)
        assert job.run()["committed"]==1
        jobs.append(read_frame(job.root/"frames"/"000000"))
    assert jobs[1][0]["sensor"]["condition"]["sun_yaw_rad"]==pytest.approx(1.4,abs=1e-6)
    a,b=[r[1] for r in jobs]
    assert np.array_equal(a["instance_id"],b["instance_id"]) and np.array_equal(a["depth"],b["depth"])
    assert np.any(a["rgb"]!=b["rgb"])
    inv=Inventory(tmp_path/"data.db")
    inv.rebuild(tmp_path)
    assert inv.count(semantic="cube",pixels=(1,None))==2

@pytest.mark.engine
def test_e_export_transient_publish(tmp_path,monkeypatch):
    inv=Inventory(tmp_path/"data.db")
    job=Collection(Plan(labels=LABELS,count=1,width=320,height=240),tmp_path/"source")
    assert job.run()["committed"]==1
    inv.rebuild(tmp_path/"source")
    inv.split(ratios=(1,0,0))
    dest=tmp_path/"release"
    rename=Path.rename
    attempts=[]
    def fail_once(src,target):
        assert not dest.exists()
        assert (src/"manifest.json").is_file()
        attempts.append(src)
        if len(attempts)==1:
            raise PermissionError("transient sharing conflict")
        return rename(src,target)
    monkeypatch.setattr(Path,"rename",fail_once)
    if os.name=="nt":
        assert inv.export(dest,CLASSES)["frames"]==1
        assert len(attempts)==2 and attempts[0]==attempts[1]
    else:
        with pytest.raises(PermissionError):
            inv.export(dest,CLASSES)
        assert not dest.exists()



@pytest.mark.engine
def test_e_studio_preserves_labels(tmp_path):
    build(tmp_path)
    spec=json.loads(next((tmp_path/"build").glob("collections/*/collection.json")).read_bytes())
    assert dict(spec["plan"]["labels"])==dict(LABELS)
    inv=Inventory(tmp_path/"check.db")
    inv.rebuild(tmp_path/"build")
    assert not inv.errors() and inv.count(semantic="cube",pixels=(1,None))==24
