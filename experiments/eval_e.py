"""Validation-only decision. Final evaluation is gated on all three frozen models."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from experiments.collect_e import CLASSES, Inventory, publish, event
from experiments.train_e import sha
from sdk.deploy import Config, Runner
from sdk.evaluation import offline, results


def summarize(rows):
    tp,fp,fn=(sum(r["evaluation"][k] for r in rows) for k in ("tp","fp","fn"))
    def dist(values):
        if not values:
            return None
        return dict(zip(("mean","p05","p50","p95","p99"),map(float,[np.mean(values),*np.percentile(values,[5,50,95,99])])))
    return dict(frames=len(rows),tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                negative=sum(r["evaluation"]["negative"] for r in rows),
                empty_fp=sum(r["evaluation"]["fp"] for r in rows if r["evaluation"]["negative"]),
                confidence=dist([d["confidence"] for r in rows for d in r["detections"]]),
                matched_iou=dist([m["iou"] for r in rows for m in r["evaluation"]["matches"] if m["gt"] is not None]),
                ms={k:dist([r["ms"][k] for r in rows]) for k in rows[0]["ms"]})


def choose(rows):
    # Predeclared candidate interventions. Compare per-visible-instance miss rates.
    if any(r["conditions"]["split"]!="val" for r in rows):
        raise ValueError("validation only")
    cases={"near":("distance",.52,.8),"far":("distance",1.55,2.05),
           "dark":("sun",0,.65),"grazing":("elevation",10,17),
           "oblique":("azimuth",65,100),"offset":("aim",25,39)}
    rates={}
    for k,(key,a,b) in cases.items():
        group=[r["evaluation"] for r in rows if a<=r["conditions"]["params"][key]<=b]
        n=sum(e["tp"]+e["fn"] for e in group)
        fn=sum(e["fn"] for e in group)
        if n>=70:
            rates[k]=dict(frames=len(group),n=n,fn=fn,error=fn/n)
    selected=max(rates,key=lambda k:rates[k]["error"])
    key,a,b=cases[selected]
    return dict(validation=rates,selected=selected,settings={key:[a,b]})


def world(root,key,split):
    t=time.perf_counter()
    model=root/(key+".pt")
    path=root/f"{key}-{split}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    if split=="probes":
        sources=["probes"]
        filters={}
        lock={r["fid"]:r["checksum"] for r in json.loads((root/"probes-lock.json").read_bytes())}
        assert lock=={r["fid"]:r["checksum"] for r in Inventory(root/"probes.db").rows("SELECT fid,checksum FROM frames")}
    else:
        sources=["base","background"]
        filters=dict(split=split)
        lock={fid:r["image"] for fid,r in json.loads((root/"initial/manifest.json").read_bytes())["frames"].items()
              if r["split"]==split}
    rows=[]
    with Runner(Config("yolo",str(model),"cuda",320,.25,.5,20)) as runner:
        event(root,"load",t,key=key,split=split)
        t=time.perf_counter()
        for db in sources:
            inv=Inventory(root/(db+".db"))
            rows.extend(offline(inv,runner,path,**filters))
        assert runner.dropped==0 and runner.done==runner.submitted==len(rows)
    ids=[r["source"]["frame_id"] for r in rows]
    assert len(set(ids))==len(rows)==len(lock) and set(ids)==lock.keys()
    if split!="probes":
        assert all(lock[fid]==r["conditions"]["rgb_sha256"] for fid,r in zip(ids,rows))
    stats=summarize(rows)
    publish(path.with_suffix(".json"),stats)
    event(root,"sync_eval",t,key=key,split=split,n=len(rows),tp=stats["tp"],fp=stats["fp"],fn=stats["fn"])
    return rows


def external(root,key):
    os.environ["YOLO_OFFLINE"]="true"
    os.environ["YOLO_CONFIG_DIR"]=str(root/"settings")
    from ultralytics import YOLO
    t=time.perf_counter()
    m=YOLO(str(root/(key+".pt")))
    args=dict(data=str(root/"initial/dataset.yaml"),split="test",imgsz=320,device=0,
              batch=32,rect=False,conf=.001,iou=.7,half=False,max_det=100,
              workers=0,plots=False,verbose=True,project=str(root/"val"),name=key)
    metrics=m.val(**args)
    box=metrics.box
    assert list(box.ap_class_index)==[0,1,2] and int(metrics.nt_per_class.sum())>0
    result=dict(zip(["precision","recall","mAP50","mAP50_95"],map(float,box.mean_results())))
    result.update(args=args,speed=metrics.speed,counts=metrics.nt_per_class.tolist(),
                  AP50=dict(zip(CLASSES,map(float,box.ap50))),AP=dict(zip(CLASSES,map(float,box.ap))))
    publish(root/(key+"-external.json"),result)
    event(root,"external",t,key=key,map=result["mAP50_95"])


def seal(root,keys):
    paths=["initial/manifest.json","probes-lock.json","random/manifest.json","focus/manifest.json","decision.json"]
    paths.extend(k+".pt" for k in keys)
    hashes={p:sha(root/p) for p in paths}
    file=root/("sealed.json" if len(keys)==3 else "sealed-repeat.json")
    if file.exists():
        assert hashes==json.loads(file.read_bytes())
    else:
        publish(file,hashes)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=["decide","final"])
    p.add_argument("--keys",nargs="+",default=["A","B","C"])
    args=p.parse_args()
    root=args.root.resolve()
    if args.stage=="decide":
        rows=world(root,"A","val")
        t=time.perf_counter()
        decision=choose(rows)
        publish(root/"decision.json",decision)
        event(root,"decision",t,**decision)
    else:
        assert {"A","B","C"}<=set(args.keys)
        seal(root,args.keys)
        for key in args.keys:
            for split in ("test","probes"):
                if not (root/f"{key}-{split}.json").exists():
                    world(root,key,split)
            if not (root/(key+"-external.json")).exists():
                external(root,key)
