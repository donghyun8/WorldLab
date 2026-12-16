"""Reproduce the Studio experiment. All observations use strict Auto Capture."""
import json
import math
import sys
import time
from itertools import permutations
from pathlib import Path

import numpy as np
from build_mode import Session, run
from core.ipc import connect
from sdk.capture import Collection, Plan, baseline, record
from sdk.sampling import look, spherical, label_view
from sensors.collection import publish
from dataset import Inventory

LABELS=(("sample_13","cube"),("drum_14","drum"),("brick_15","marker"))
CLASSES=[v for _,v in LABELS]
SEED=261216


def event(root,stage,start,**kw):
    item=dict(stage=stage,elapsed=time.perf_counter()-start,utc=time.time(),**kw)
    with (root/"events.jsonl").open("a") as f:
        f.write(json.dumps(item)+"\n")
    print(item,flush=True)


def studio(out):
    s=Session(out)
    s.bench.objects=label_view(s.bench,LABELS)
    return s


def build(root):
    t=time.perf_counter()
    s=studio(root/"build")
    video=root/"build/video"
    video.mkdir(parents=True)
    with connect(s.bench.cfg,renderer="forward_plus",gameplay=True,timeout=25) as link:
        i=0
        def step(*actions):
            nonlocal i
            s.update(link,.025,script=list(actions),dump=video/f"{i:04}.jpg")
            i+=1
        def hold(n):
            for _ in range(n):
                step()
        def tap(x,y):
            step(["down",x,y],["up",x,y])
            step()
        hold(8)
        start=s.bench.world.data.joint("sample_13").qpos.copy()
        for _ in range(5):
            tap(1823,526)
        assert not np.array_equal(start,s.bench.world.data.joint("sample_13").qpos)
        tap(1590,949)
        hold(6)
        saved=json.loads(s.path.read_bytes())
        tap(1630,888)
        assert s.bench.document(s.view)["objects"]["sample_13"]!=saved["objects"]["sample_13"]
        tap(1740,950)
        assert s.bench.document(s.view)==saved
        hold(8)
        event(root,"build_save_restore",t,frames=i)
        t=time.perf_counter()
        step(["key",71])
        hold(5)
        step(["field","name","studio-check"],["field","size"],["field","count","24"],["field","seed",str(SEED)])
        hold(6)
        step(["action","run"])
        step()
        while s.panel.active():
            step()
        hold(10)
        assert s.panel.job.summary["committed"]==24
        event(root,"ui_capture_check",t,frames=i)


def layout(root,idx):
    doc=baseline(root/"build/layout-01.json")
    # Four distinct slots among six, unique ordered placement per batch.
    rng=np.random.default_rng(SEED)
    slots=list(permutations([(x,y) for y in (-.38,0,.38) for x in (-.155,.155)],4))
    order=rng.permutation(len(slots))
    for key,(x,y) in zip(doc["objects"],slots[order[idx]]):
        obj=doc["objects"][key]
        obj["position_m"][:2]=[-.91+x,-1.19+y]
        obj["qvel"]=[0.]*6
        obj["quat_xyzw"]=[0,0,0,1]
    return doc


def capture(root,p,doc):
    folder=root/"raw"
    done=list(folder.glob(p.name+"-*/result.json"))
    if done:
        assert len(done)==1
        spec=json.loads((done[0].parent/"collection.json").read_bytes())
        assert Plan(**spec["plan"]).name==p.name and spec["layout"]==doc
        from dataclasses import asdict
        assert json.loads(json.dumps(asdict(p)))==spec["plan"]
        result=json.loads(done[0].read_bytes())
    else:
        t=time.perf_counter()
        job=Collection(p,folder,doc)
        event(root,"setup",t,name=p.name)
        t=time.perf_counter()
        result=job.run()
        event(root,"capture",t,name=p.name,n=result["committed"],fps=result["fps"],errors=result["errors"])
    if result["state"]!="complete":
        raise ValueError(result)


def scene(root,part,i,count=200,focus=None):
    idx=dict(train=0,val=20,test=25,random=30,focus=30)[part]+i
    rng=np.random.default_rng(SEED+idx)
    more=part in ("val","test")
    config=dict(distance=(.52,2.05 if more else 1.55),azimuth=(65 if more else 100,295 if more else 260),
                elevation=(10 if more else 17,64),aim=(-39,39),sun=(0 if more else .65,5.5))
    if focus:
        config.update(focus)
    p=Plan(name=f"{part}_{i:02}",group=f"layout-{idx}",mode="scene",sampling="random",
           seed=SEED+idx+1,count=count,width=320,height=240,labels=LABELS,include_negatives=True,
           all_objects=True,target=LABELS[i%3][0],shift=(-.033,.033),yaw=(-55,55),tint=(.78,1),
           sun_yaw_rad=float(rng.uniform(-2.7,2.7)),attempts=12,**config)
    capture(root,p,layout(root,idx))


def index(root,parts,output):
    t=time.perf_counter()
    inv=Inventory(root/(output+".db"))
    sources=[p for p in (root/"raw").iterdir() if p.name.split("_")[0] in parts]
    groups=inv.rebuild(*sources)
    assert not inv.errors() and len(groups)==len(sources)
    assert all(g["frames"]==g["plan"]["count"] for g in groups)
    event(root,"catalog",t,version=output,count=inv.count(),dark=inv.count(sun=(0,1)))
    t=time.perf_counter()
    hold={g["cid"]:parts[g["name"].split("_")[0]] for g in groups}
    ratios=tuple(float(k in hold.values())/len(set(hold.values())) for k in ("train","val","test"))
    recipe=inv.split(seed=SEED,by="layout",holdout=hold,ratios=ratios)
    publish(root/(output+"-stats.json"),inv.statistics())
    event(root,"split",t,version=output,counts=recipe["counts"])
    t=time.perf_counter()
    data=inv.export(root/output,CLASSES,portable=False,quota_mib=4096)
    event(root,"export",t,version=output,report=data)
    assert data["duplicates"]==0


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    root.mkdir(exist_ok=True,parents=True)
    task=sys.argv[2]
    if task=="play":
        run(root,session=studio(root))
    if task=="build":
        build(root)
    if task=="base":
        for part,n in dict(train=20,val=5,test=5).items():
            for i in range(n):
                scene(root,part,i)
        index(root,dict(train="train",val="val",test="test"),"base")
