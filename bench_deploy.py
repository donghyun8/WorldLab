"""Measured steady-state windows. Never record video during timed updates."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter as now, perf_counter_ns

import numpy as np
import psutil
import pynvml

from bench_d import Dedicated
from build_mode import Session
from core.ipc import connect
from dataset import Inventory
from sdk.deploy import Runner, Config
from sdk.evaluation import offline_item, offline


def stats(values):
    return dict(n=len(values),mean=float(np.mean(values)),p95=float(np.percentile(values,95)),
                p99=float(np.percentile(values,99)))


class Memory:
    def __init__(self,godot=None,model=None):
        self.procs={"host":psutil.Process()}
        self.counters={}
        self.device=pynvml.nvmlDeviceGetHandleByIndex(0)
        self.rows=[]
        for k,pid in (("godot",godot),("model",model)):
            if pid:
                self.procs[k]=psutil.Process(pid)
                self.counters[k]=Dedicated(pid)

    def sample(self):
        row=dict(gpu_used=pynvml.nvmlDeviceGetMemoryInfo(self.device).used,system_used=psutil.virtual_memory().used)
        row.update({k+"_dedicated":v.read() for k,v in self.counters.items()})
        row.update({k+"_rss":v.memory_info().rss for k,v in self.procs.items()})
        self.rows.append({k:round(v/2**20,3) for k,v in row.items()})

    def close(self):
        for v in self.counters.values():
            v.close()


def summarize(out,name,dt,rows,mem,**extra):
    memory={k:max(r[k] for r in mem.rows) for k in mem.rows[0]}
    lat={k:stats([r["ms"][k] for r in rows]) for k in rows[0]["ms"]} if rows else {}
    if rows and rows[-1]["memory"]:
        memory.update({"cuda_"+k:round(max(r["memory"][k] for r in rows)/2**20,3) for k in rows[-1]["memory"]})
    data=dict(seconds=dt,results=len(rows),predictions_s=len(rows)/dt,ms=lat,peak_MiB=memory,**extra)
    print(name,json.dumps(data),flush=True)
    (out/(name+".json")).write_text(json.dumps(dict(summary=data,samples=mem.rows,rows=rows)))
    mem.close()


def isolated(out,inv,device,size):
    cfg=Config("yolo",".tools/weights/yolo11n.pt",device,size,.1,timeout=15)
    name=device+str(size)
    obs,_,_=offline_item(inv,inv.dataset().ids[0])
    with Runner(cfg) as r:
        def once():
            return r.sync(replace(obs,observed_ns=perf_counter_ns()),{})
        for _ in range(8):
            once()
        mem=Memory(model=r.model["worker_pid"] if device=="cuda" else None)
        if device=="cpu":
            mem.procs["model"]=psutil.Process(r.model["worker_pid"])
        rows=[]
        t=now()
        for i in range(100):
            rows.append(once())
            if i%10==0:
                mem.sample()
        summarize(out,"model-"+name,now()-t,rows,mem)
        mem.rows.clear()
        if device=="cuda":
            mem.counters={"model":Dedicated(r.model["worker_pid"])}
        rows=[]
        t=now()
        for record in offline(inv,r,out/("offline-"+name+".jsonl")):
            rows.append(record)
            mem.sample()
        assert len(rows)==inv.count()
        summarize(out,"offline-"+name,now()-t,rows,mem)


def gameplay(out,device=None,size=320,wide=True,mode="live"):
    s=Session(out)
    with connect(s.bench.cfg,renderer="forward_plus",gameplay=True,timeout=30) as link:
        def step(*events):
            info,shot,metrics=s.update(link,.016,script=list(events))
            if 'prediction_age_ms' in metrics:
                info['age_ms']=metrics['prediction_age_ms']
            if s.panel and s.panel.error:
                raise RuntimeError(s.panel.error)
            assert info["recording_reads"]==0
            return info
        step()
        name="game"
        if device:
            name=mode+"-"+("finder" if wide else "game")+"-"+device+str(size)
            step(["key",80])
            step()
            events=[["field","adapter"],["field","size",str(size)],["field","timeout","15"]]
            if device=="cpu":
                events.append(["field","device"])
            if not wide:
                events.append(["action","wide"])
            if mode=="sync":
                events.append(["field","mode"])
            step(*events,["action","start"])
            step()
            while s.panel.runner.done<8:
                step()
            r=s.panel.runner
            pid=r.model["worker_pid"]
        mem=Memory(s.cmd["pid"],pid if device=="cuda" else None)
        if device=="cpu":
            mem.procs["model"]=psutil.Process(pid)
        for _ in range(20):
            step()
        if device:
            n0,d0,a0=r.done,r.dropped,r.submitted
        start=s.cmd["shown"]
        ages=[]
        dt=[]
        rows=[]
        t=now()
        for i in range(180):
            before=now()
            count=r.done if device else 0
            info=step()
            dt.append(1000*(now()-before))
            if device:
                assert info["pinned"]<=4
                if count!=r.done:
                    rows.append(s.panel.record)
                assert info["model_source"]
                ages.append(info["age_ms"])
            if i%12==0:
                mem.sample()
        elapsed=now()-t
        end=info["shown"]
        seconds=(end["time"]-start["time"])*1e-6
        extra=dict(draw_fps=(end["draw"]-start["draw"])/seconds,snapshots_s=len(dt)/elapsed,
                   sensor_s=(end["generation"]-start["generation"])/seconds,update_ms=stats(dt))
        if device:
            assert len(rows)==r.done-n0
            extra.update(submitted=r.submitted-a0,replaced=r.dropped-d0,max_outstanding=r.peak,
                         age_ms=stats(ages))
            s.panel.close()
        summarize(out,name,elapsed,rows,mem,**extra)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("db",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--game-only",action="store_true")
    a=p.parse_args()
    a.out.mkdir(parents=True)
    pynvml.nvmlInit()
    inv=Inventory(a.db)
    gameplay(a.out)
    for device,size in (("cpu",320),("cuda",320),("cuda",640)):
        if not a.game_only:
            isolated(a.out,inv,device,size)
        gameplay(a.out,device,size)
    gameplay(a.out,"cuda",320,False)
    gameplay(a.out,"cuda",320,True,"sync")
    pynvml.nvmlShutdown()


if __name__=="__main__":
    main()
