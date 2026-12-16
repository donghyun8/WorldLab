"""Tabulate matched observations. All figures are derived from real frames and JSONL."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from experiments.collect_e import Inventory, LABELS, CLASSES, publish
from experiments.eval_e import summarize
from sdk.evaluation import results

COLORS=["#3155a1","#db6d2a","#038675"]
NAMES=["A   Base","B   Random","C   Targeted"]


def mean(values):
    seq=[v for v in values if v is not None]
    return float(np.mean(seq)) if seq else None


def detail(row,target):
    e=row["evaluation"]
    gt=next((i for i,o in enumerate(e["gt"]) if o["entity"]==target),None)
    if gt is None:
        return None
    x,y,r,b=e["gt"][gt]["xyxy"]
    match=next((m for m in e["matches"] if m["gt"]==gt),None)
    score=row["detections"][match["prediction"]]["confidence"] if match else None
    return dict(area=(r-x)*(b-y),hit=int(match is not None),confidence=score,
                iou=match["iou"] if match else None,error=1-(match["iou"] if match else 0.))


def probes(root,key):
    lock=json.loads((root/"probes-lock.json").read_bytes())
    index={r["fid"]:r for r in lock}
    baseline={r["name"]:r["pixels"] for r in lock if r["idx"]==0}
    out=[]
    for row in results(root/f"{key}-probes.jsonl"):
        fid=row["source"]["frame_id"]
        record=index[fid]
        c=row["conditions"]
        name=record["name"]
        v=name.split("_")[-1]
        target=c["target"]
        assert c["target_pixels"]==record["pixels"]
        x=detail(row,target)
        if v=="occlusion":
            value=1-record["pixels"]/baseline[name]
        elif v=="yaw":
            value=c["params"]["changes"][target]["yaw_deg"]
        else:
            value=c[{"view":"azimuth"}.get(v,v)]
        hidden=int(x is None)
        assert hidden==int(c["target_pixels"]==0)
        fp=sum(p["semantic"]==dict(LABELS)[target] for p in row["detections"]) if hidden else 0
        out.append(dict(model=key,fid=fid,target=target,variable=v,value=value,pixels=record["pixels"],
                        hidden=hidden,hidden_fp=fp,**(x or {})))
    return out


def bins(rows):
    out=defaultdict(list)
    for r in rows:
        if r["hidden"]:
            continue
        v=r["variable"]
        x=r["value"]
        if v=="occlusion":
            x=round(x,1)
        out[v,round(x,3)].append(r)
        out["area",int(np.log2(r["area"]))].append(r)
    return [dict(variable=v,x=x,n=len(group),tp=sum(r["hit"] for r in group),
                 recall=mean(r["hit"] for r in group),miss=mean(1-r["hit"] for r in group),
                 confidence=mean(r["confidence"] for r in group),iou=mean(r["iou"] for r in group),
                 error=mean(r["error"] for r in group)) for (v,x),group in sorted(out.items())]


def curves(root,summary):
    fig,axes=plt.subplots(2,3,figsize=(15,8.3),facecolor="#f5f7fa")
    specs=[("occlusion","Relative visible area lost","recall"),("distance","Distance (m)","recall"),
           ("area","Box area (floor log2 px²)","recall"),("sun","Directional light energy","confidence"),
           ("yaw","Object yaw (degrees)","error"),("view","Camera azimuth (degrees)","error")]
    for ax,(v,xlabel,metric) in zip(axes.flat,specs):
        ax.set_title(xlabel,fontsize=12,fontweight="bold",loc="left",pad=10)
        ax.grid(alpha=.23)
        for i,k in enumerate("ABC"):
            data=defaultdict(list)
            for key,s in summary.items():
                if key.startswith(k):
                    for row in s["bins"]:
                        if row["variable"]==v:
                            data[row["x"]].append(row[metric])
            x=sorted(data)
            ax.plot(x,[mean(data[t]) for t in x],label=NAMES[i],marker="o",lw=2,ms=4,
                    color=COLORS[i],alpha=.87,linestyle=["-","--",":"][i])
        ax.set_ylabel(dict(confidence="TP confidence",error="1 − matched IoU (miss = 1)",recall="Recall")[metric])
        if metric=="recall":
            ax.set_ylim(-.03,1.04)
        ax.spines[["right","top"]].set_visible(False)
    fig.suptitle("Studio 01    /    Controlled sweeps",x=.055,ha="left",fontsize=20,fontweight="bold")
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper right",ncol=3,frameon=False)
    fig.text(.055,.027,"390 observations per run   •   6 series per axis   •   visible targets only   •   occlusion rounded to 0.1   •   area pooled across sweeps")
    fig.tight_layout(rect=[.02,.054,.99,.935],pad=1.6)
    fig.savefig(root/"robustness.png",dpi=150)
    plt.close(fig)


def failures(root,models,axis,lo,hi):
    inv=Inventory(root/"base.db")
    # Cases selected by a deterministic, disclosed predicate, not by confidence.
    keys=list(models["A"])
    def missed(k,fid):
        return models[k][fid]["evaluation"]["fn"]
    low=[fid for fid in keys if lo<=models["A"][fid]["conditions"][axis]<=hi]
    chosen=[]
    reasons=[]
    for title,pred in [("Targeted  /  A missed",lambda f: f in low and missed("A",f)),
                       ("Persistent miss",lambda f: all(missed(k,f) for k in "ABC")),
                       ("C regression",lambda f: not missed("A",f) and missed("C",f)),
                       ("Recovered by C",lambda f: missed("A",f) and not missed("C",f))]:
        candidates=[f for f in keys if pred(f) and f not in chosen]
        if candidates:
            chosen.append(candidates[0])
            reasons.append(title)
    assert chosen
    fig,axes=plt.subplots(len(chosen),3,figsize=(13,3.56*len(chosen)),squeeze=False)
    for a,fid in enumerate(chosen):
        raw=inv.load(fid)["rgb"]
        for i,k in enumerate("ABC"):
            ax=axes[a,i]
            r=models[k][fid]
            ax.imshow(raw,extent=[0,320,240,0])
            e=r["evaluation"]
            for j,obj in enumerate(e["gt"]):
                x,y,b,d=obj["xyxy"]
                col="#fd536c" if j in e["missed"] else "#35ebef"
                ax.add_patch(Rectangle((x,y),b-x,d-y,fill=False,lw=2,color=col))
            for obj in r["detections"]:
                x,y,b,d=obj["xyxy"]
                ax.add_patch(Rectangle((x,y),b-x,d-y,fill=False,lw=1.4,ls="--",color="#ffcc45"))
            ax.set_title(f"{k}   /   {r['conditions']['elevation']:.1f}°      TP {e['tp']}    FP {e['fp']}    FN {e['fn']}",fontsize=10)
            ax.set_axis_off()
    fig.suptitle("Test cases    /    cyan = GT    •    red = missed GT    •    dashed gold = prediction",fontsize=14)
    fig.tight_layout(rect=[0,0,1,.97])
    fig.savefig(root/"failures.png",dpi=145)
    plt.close(fig)
    publish(root/"cases.json",dict(zip(reasons,chosen)))


def main(root,keys):
    summary={}
    all_rows=[]
    models={}
    decision=json.loads((root/"decision.json").read_bytes())
    axis,(lo,hi)=next(iter(decision["settings"].items()))
    for key in keys:
        rows=list(results(root/f"{key}-test.jsonl"))
        if key in "ABC":
            models[key]={r["source"]["frame_id"]:r for r in rows}
        subset=[r for r in rows if lo<=r["conditions"][axis]<=hi]
        obs=probes(root,key)
        all_rows.extend(obs)
        summary[key]=dict(test=summarize(rows),focus=summarize(subset),bins=bins(obs),
                          hidden=sum(r["hidden"] for r in obs),hidden_fp=sum(r["hidden_fp"] for r in obs),
                          standard=json.loads((root/f"{key}-external.json").read_bytes()))
    publish(root/"comparison.json",summary)
    with (root/"controlled.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in all_rows))))
        w.writeheader()
        w.writerows(all_rows)
    curves(root,summary)
    failures(root,models,axis,lo,hi)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2:] or ["A","B","C","A73","B73","C73"])
