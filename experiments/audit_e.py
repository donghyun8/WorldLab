"""Independent label, split and condition checks over each committed observation."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time
import math

import numpy as np
from PIL import Image

from experiments.collect_e import Inventory, LABELS, CLASSES, publish, event
from experiments.train_e import sha


def check(path,img,label,record):
    m=json.loads((path/"frame.json").read_bytes())
    assert m["status"]=="committed"
    assert sha(img)==record["image"]==m["checksums"]["rgb"]["file"]
    assert sha(label)==record["label"]
    mask=path/"instance_id.png"
    assert sha(mask)==m["checksums"]["instance_id"]["file"]
    with Image.open(mask) as f:
        ids=np.array(f)
    h,w=ids.shape
    labels={}
    for line in label.read_text().splitlines():
        c,x,y,b,d=map(float,line.split())
        assert c.is_integer() and c not in labels
        labels[c]=np.array([x-b/2,y-d/2,x+b/2,y+d/2])*[w,h,w,h]
    expected=[]
    for i,(obj,k) in enumerate(LABELS):
        y,x=np.where(ids==m["instances"][obj])
        if x.size:
            expected.append(k)
            assert np.allclose(labels[i],[min(x),min(y),max(x)+1,max(y)+1],rtol=0,atol=1e-6)
    assert len(expected)==len(labels)
    a=m["params"]
    for k in ("sun","tint","sun_yaw_rad"):
        assert math.isclose(a.get(k,0),m["sensor"]["condition"].get(k,0),abs_tol=1e-6)
    return expected


def audit(root):
    t=time.perf_counter()
    stats=defaultdict(Counter)
    groups={}
    pixels=set()
    seen=set()
    paired={}
    for key in ["base","background","randomExtra","focusExtra"]:
        inv=Inventory(root/(key+".db"))
        m=json.loads((root/key/"manifest.json").read_bytes())
        assert not inv.errors() and inv.count()==len(m["frames"])
        assert CLASSES==m["classes"] and not m["duplicates"]
        rows=inv.rows("SELECT fid,path,idx,rgb,name,layout,batch,split,params FROM frames JOIN collections USING(cid) ORDER BY name,idx")
        if key.endswith("Extra"):
            paired[key]=[json.loads(r["params"]) for r in rows]
        for r in rows:
            fid=r["fid"]
            part=r["split"]
            c=stats[key+"-"+part]
            item=m["frames"][fid]
            assert item["split"]==part and r["rgb"]==item["pixels"]
            for group in (r["layout"],r["batch"],item["group"]):
                assert groups.setdefault(group,part)==part
            assert r["rgb"] not in pixels and fid not in seen
            pixels.add(r["rgb"])
            seen.add(fid)
            labels=check(Path(r["path"]),root/key/"images"/part/(fid+".png"),
                         root/key/"labels"/part/(fid+".txt"),item)
            c.update(labels)
            c["frames"]+=1
            c["empty"]+=int(not labels)
    pairs=Counter(",".join(k for k in a if a[k]!=b[k]) for a,b in zip(*paired.values(),strict=True))
    locks=json.loads((root/"probes-lock.json").read_bytes())
    assert not pixels.intersection(r["rgb"] for r in locks)
    inv=Inventory(root/"probes.db")
    sweeps={}
    for c in inv.collections():
        name=c["name"]
        p=c["plan"]
        rows=inv.rows("SELECT path FROM frames WHERE cid=? ORDER BY idx",[c["cid"]])
        records=[json.loads((Path(r["path"])/"frame.json").read_bytes()) for r in rows]
        assert len(records)==13
        ref=records[0]
        variable=name.split("_")[-1]
        for r in records:
            assert r["status"]=="committed" and r["K"]==ref["K"]
            if variable not in ("distance","view"):
                assert r["camera"]==ref["camera"]
            if variable!="sun":
                assert r["sensor"]["condition"]==ref["sensor"]["condition"]
            for k,pose in ref["poses"].items():
                if variable=="occlusion" and k==p["other"]:
                    assert pose["quat_xyzw"]==r["poses"][k]["quat_xyzw"]
                    assert pose["position_m"][::2]==r["poses"][k]["position_m"][::2]
                elif variable=="yaw" and k==p["target"]:
                    assert pose["position_m"]==r["poses"][k]["position_m"]
                else:
                    assert pose==r["poses"][k]
        sweeps[name]=[r["target_pixels"] for r in records]
    assert len(sweeps)==30
    publish(root/"audit.json",dict(classes=stats,pairs=pairs,sweeps=sweeps))
    event(root,"independent_audit",t,frames=len(seen),unique_pixels=len(pixels),pairs=pairs)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
