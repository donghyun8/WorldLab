"""Combine disjoint validated exports without copying or changing a source label."""
import json
import sys
import time
from collections import Counter
from pathlib import Path

from experiments.collect_e import (CLASSES, LABELS, SEED, Plan, capture, layout,
                                    index, publish, event, scene)


def combine(root,name,exports):
    t=time.perf_counter()
    records={}
    hashes=set()
    groups={}
    config=dict(names=CLASSES,train=[],val=[],test=[])
    counts=Counter()
    for key in exports:
        data=root/key
        m=json.loads((data/"manifest.json").read_bytes())
        assert m["classes"]==CLASSES and not m["duplicates"]
        for part in m["recipe"]["counts"]:
            config[part].append(str(data/"images"/part))
        for fid,row in m["frames"].items():
            if fid in records or row["pixels"] in hashes or groups.setdefault(row["group"],row["split"])!=row["split"]:
                raise ValueError("overlap between exports")
            hashes.add(row["pixels"])
            records[fid]=row
            counts[row["split"]]+=1
    if (root/"probes-lock.json").exists():
        assert not hashes.intersection(r["rgb"] for r in json.loads((root/"probes-lock.json").read_bytes()))
    if name!="initial":
        initial=json.loads((root/"initial/manifest.json").read_bytes())["frames"]
        assert all(records[k]==v for k,v in initial.items())
        assert all(v["split"]=="train" for k,v in records.items() if k not in initial)
    path=root/name
    path.mkdir()
    publish(path/"dataset.yaml",config)
    publish(path/"manifest.json",dict(exports=exports,classes=CLASSES,counts=counts,frames=records))
    event(root,"freeze",t,version=name,counts=counts)


def initial(root):
    splits=dict(bgtrain="train",bgval="val",bgtest="test")
    for i,part in enumerate(splits):
        p=Plan(name=part+"_00",group=f"layout-{50+i}",count=200 if not i else 50,
               seed=SEED+51+i,mode="scene",sampling="random",include_negatives=True,
               width=320,height=240,labels=LABELS,distance=(1.22,1.6),elevation=(9,18),
               azimuth=(95,265),aim=(62,70),sun=(.4,5),shift=(-.02,.02),attempts=12)
        capture(root,p,layout(root,50+i))
    index(root,splits,"background")
    combine(root,"initial",["base","background"])


def extra(root,name,settings):
    for i in range(4):
        scene(root,name,i,focus=settings)
    index(root,{name:"train"},name+"Extra")
    combine(root,name,["base","background",name+"Extra"])


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    if sys.argv[2]=="initial":
        initial(root)
    else:
        decision=json.loads((root/"decision.json").read_bytes())
        extra(root,"random",None)
        extra(root,"focus",decision["settings"])
