"""Independent pixel and grouping audit of the real export."""
from pathlib import Path
import sys
import json
from time import perf_counter

import numpy as np
from PIL import Image
import psutil

from dataset import Inventory


def run(inv,dest):
    proc=psutil.Process()
    timings=[]
    mem=[]
    for i in range(150):
        t=perf_counter()
        page=inv.search(limit=8,offset=(i*211)%5000)
        timings.append((perf_counter()-t)*1e3)
        mem.append(proc.memory_info().rss/2**20)
    print("page_ms p50/p95/max",np.percentile(timings,[50,95,100]),"RSS MiB",mem[0],max(mem),mem[-1])
    rows=inv.search(limit=-1,mode="scene",pixels=(5000,None),distance=(.7,.9),sun=(2.,3.),yaw=(-10,20))
    print("filtered",len(rows))
    assert len(rows)>0
    for row in rows:
        s=inv.load(row["fid"])
        p=s["meta"]["params"]
        assert .7<=p["distance"]<=.9 and 2<=p["sun"]<=3 and s["meta"]["target_pixels"]>=5000
    start=perf_counter()
    recipe=inv.split(seed=725,by="layout",holdout={"occlusion":"test"})
    assert inv.split(seed=725,by="layout",holdout={"occlusion":"test"})==recipe
    print("split seconds (x2)",perf_counter()-start,recipe["counts"],recipe["fingerprint"])
    print(json.dumps(inv.statistics()))
    start=perf_counter()
    if not dest.exists():
        print(inv.export(dest,classes=["test_object","mug"]))
    print("export + reload seconds",perf_counter()-start)
    doc=json.loads((dest/"manifest.json").read_bytes())
    assert doc["recipe"]==recipe
    names=doc["classes"]
    worst=0.
    boxes=0
    groups={}
    for i,row in enumerate(inv.search(limit=-1)):
        fid=row["fid"]
        part=doc["frames"][fid]["split"]
        assert part==groups.setdefault(row["cid"],part)
        s=Path(row["path"])
        assert (dest/"images"/part/(fid+".png")).read_bytes()==(s/"rgb.png").read_bytes()
        with Image.open(s/"instance_id.png") as im:
            mask=np.array(im)
        h,w=mask.shape
        expected=[]
        entities=json.loads((s.parent.parent/"collection.json").read_bytes())["entities"]
        for number in np.unique(mask):
            if number==0:
                continue
            e=next(e for e in entities.values() if e["instance_id"]==number)
            if e["semantic"] in names:
                y,x=np.where(mask==number)
                expected.append((names.index(e["semantic"]),int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1))
        actual=[]
        for line in (dest/"labels"/part/(fid+".txt")).read_bytes().splitlines():
            k,x,y,b,d=map(float,line.split())
            edges=np.array([(x-b/2)*w,(y-d/2)*h,(x+b/2)*w,(y+d/2)*h])
            worst=max(worst,float(np.max(abs(edges-np.rint(edges)))))
            actual.append((int(k),*np.rint(edges).astype(int)))
        assert sorted(expected)==sorted(actual) and worst<1e-6
        boxes+=len(actual)
        if i%500==0:
            print(i,boxes,worst,flush=True)
    print("independent mask check",i+1,boxes,worst,"px",groups)


if __name__=="__main__":
    run(Inventory(sys.argv[1]),Path(sys.argv[2]))
