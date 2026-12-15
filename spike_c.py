"""WorldLab studio. Python owns motion, ticks and the durable shutter transaction."""
import argparse
from dataclasses import replace
from pathlib import Path
import json
import math
from time import perf_counter
from uuid import uuid4

import numpy as np
import psutil

from core import scene, transforms as tf
from core.ipc import connect, ProtocolError
from physics.world import Pose, World
from sensors.camera import request, capture
from sensors.storage import prepare, commit
from bench_d import Dedicated, describe

STUDIO = Path(__file__).parent/"scenes/studio.json"
SIZE = (640,480)
CLIP = (.05,32.)
LIMIT = 2**30
FPS = 24

def camera(eye, target):
    return Pose(tuple(eye),tf.matrix_quat_xyzw(tf.preview_rotation(eye,target)))

def fly(pose, controls, dt):
    # Free optical observer. This never writes a joint, geometry or contact.
    axes = np.asarray(controls["move"])
    dx,dy = controls["look"]
    fwd = -tf.rotation(pose.quat_xyzw)[:,2]
    yaw = math.atan2(fwd[1],fwd[0])-dx*.002
    pitch = np.clip(math.asin(fwd[2])-dy*.002,-1.54,1.54)
    fwd = np.array([math.cos(yaw)*math.cos(pitch),math.sin(yaw)*math.cos(pitch),math.sin(pitch)])
    d = axes[0]*np.array([math.sin(yaw),-math.cos(yaw),0])+axes[1]*np.array([0,0,1])+axes[2]*fwd
    eye = np.asarray(pose.position_m)+d/max(1,np.linalg.norm(d))*dt*2.4
    return camera(eye,eye+fwd)

def tour(frame):
    # Recorded camera track in glTF coordinates. Every pose still enters the same snapshot.
    stops = [(0,[-.16,1.647,3.77],[.266,1.22,-.78]),
             (56,[-.72,1.51,2.72],[-.69,1.14,-.35]),
             (113,[.45,1.66,2.48],[1.34,1.23,.67]),
             (229,[1.18,1.43,2.31],[1.27,1.15,.72]),
             (278,[.18,1.88,2.41],[1.67,1.36,.22]),
             (350,[-1.32,1.94,1.97],[-3.36,1.31,-.42]),
             (408,[-.78,1.65,3.1],[.71,1.27,-1.]) ]
    t=frame%409
    for (a,p,q),(b,u,v) in zip(stops,stops[1:]):
        if a<=t<=b:
            f=(1-math.cos(math.pi*(t-a)/(b-a)))*.5
            return camera(tf.godot_to_world(np.array(p)*(1-f)+np.array(u)*f),
                          tf.godot_to_world(np.array(q)*(1-f)+np.array(v)*f))

def settings(auto=False,quality="high",mounted=False,mode=0,trigger=False,dump="",notice=""):
    return dict(auto=auto,quality=quality,mounted=mounted,mode=mode,trigger=trigger,dump=str(dump),notice=notice)

def config(cfg,renderer,episode):
    return request(cfg,renderer,episode,SIZE,CLIP,lit=True,binary=True)

def frame(link,snap,req,play):
    t=perf_counter()
    info,shot=capture(link,snap,dict(req,play=play))
    elapsed=(perf_counter()-t)*1000
    if info["size"]!=[1920,1080]:
        raise ProtocolError("wrong viewport")
    if shot:
        im,meta=shot
        if meta["tag"]!=meta["presented"]["tag"]:
            raise ProtocolError("unmatched shutter")
        meta["entities"]={o["id"]:dict(asset=o.get("asset"),version=o.get("asset_version"),
            semantic=o.get("semantic"),role=o["role"]) for o in link.scene["objects"]}
    metrics=dict(update_ms=elapsed,render_ms=info["shown"]["us"]/1000,
                 decode_ms=link.times["decode_ms"])
    if shot:
        metrics["readback_ms"]=shot[1]["sensor"]["read_us"]/1000
    metrics["ipc_residual_ms"]=link.times["exchange_ms"]-metrics["render_ms"]
    return info,shot,metrics

def run(out,renderer,quality,mode,n,captures):
    cfg=scene.load(STUDIO)
    world=World(cfg)
    token=uuid4().hex
    folder=out.resolve()/(renderer+"-"+quality+"-"+mode+"-"+token[:6])
    root=folder/"frames"
    expected=captures if mode=="bench" else (3 if mode=="tour" else 1)
    prepare(root,SIZE[0]*SIZE[1]*expected,expected,LIMIT)
    req=config(cfg,renderer,token)
    auto=mode!="play"
    bench=mode=="bench"
    if mode=="tour":
        (folder/"video").mkdir()
    print("RUN",folder,flush=True)
    control=dict(move=[0,0,0],look=[0,0])
    budget=LIMIT
    count=0
    total=2*(n+60)+captures+60
    notice=""
    last=perf_counter()
    rows=[]
    memory=[]
    previous=None
    reads=0
    stage="init"
    i=0
    with connect(cfg,worker=False,renderer=renderer,timeout=20,gameplay=True) as link:
        pose=world.observe().preview
        while True:
            start=perf_counter()
            elapsed=np.clip(start-last,.002,.05)
            last=start
            if auto:
                if bench:
                    # Three phases, each with its own 60 discarded warm-up updates.
                    stage_index=min(2,i//(n+60))
                    stage=("explore","finder","capture")[stage_index]
                    j=i-stage_index*(n+60)-60
                    length=captures if stage_index==2 else n
                    active=stage!="explore"
                    trigger=stage=="capture" and j>=0
                    play=settings(True,quality,active,(j//45)%3,trigger,notice=notice)
                    pose=tour(j%409)
                else:
                    live=114<=i<239
                    trigger=i in (146,180,215)
                    key=0 if i<150 or i>=217 else (1 if i<185 else 2)
                    suffix="png" if i in [8,56,108,145,179,214,276,350,405] else "jpg"
                    play=settings(True,quality,live,key,trigger,folder/"video"/f"{i:04d}.{suffix}",notice)
                    pose=tour(i)
                steps=round((1/FPS if not bench else 1/60)/(world.dt_ns/1e9))
            else:
                play=settings(quality=quality,notice=notice)
                pose=fly(pose,control,elapsed)
                steps=max(1,round(elapsed*1e9/world.dt_ns))
            snap=replace(world.observe(steps),preview=pose)
            info,shot,metrics=frame(link,snap,req,play)
            control=info
            if info["reads"]!=reads+3*int(shot is not None):
                raise ProtocolError("unexpected readback count")
            reads=info["reads"]
            if auto and (bool(shot)!=trigger or play["mounted"]!=info["shown"]["mounted"]):
                raise ProtocolError("missing capture or mount")
            if bench and info["recording_reads"]:
                raise ProtocolError("recorder active")
            notice=""
            if shot:
                arrays,meta=shot
                if meta["presented"]!=previous:
                    raise ProtocolError("late or duplicate capture")
                name=meta["tag"]["request_id"].zfill(6)
                try:
                    _,used=commit(root,name,arrays,meta,budget,metrics=metrics)
                    budget-=used
                    count+=1
                    notice=f"SAVED   /   {count:03d}"
                    if not bench:
                        print("COMMITTED",name,meta["tag"]["simulation_tick"],flush=True)
                except (OSError,ValueError) as exc:
                    print("SAVE FAILED",exc,flush=True)
                    if auto:
                        raise
                    notice="SAVE FAILED"
            previous=info["shown"]
            if bench and j==0:
                phase_start=start
            metrics.update(wall_ms=(perf_counter()-start)*1000,stage=stage,
                           primitives=info["primitives"],draw_calls=info["draw_calls"])
            if shot:
                metrics["engine_other_ms"]=metrics["render_ms"]-metrics["readback_ms"]
                metrics["shot_tick"]=int(meta["tag"]["simulation_tick"])
                metrics["shot_request"]=int(meta["tag"]["request_id"])
            if bench:
                if i==0:
                    proc=psutil.Process(info["pid"])
                    gpu=Dedicated(proc.pid)
                if j>=0:
                    rows.append(metrics)
                    if j%30==0 or j==length-1:
                        memory.append(dict(stage=stage,frame=j,godot_rss=proc.memory_info().rss,
                            python_rss=psutil.Process().memory_info().rss,dedicated=gpu.read(),
                            engine=info["engine_bytes"]))
                if j==length-1:
                    print("PHASE",stage,length,"reads",reads,"wall_s",perf_counter()-phase_start,flush=True)
            i+=1
            if control["quit"] or (bench and i==total) or (mode=="tour" and i==409):
                break
        if bench:
            gpu.close()
    if bench:
        if count!=captures or len(list(root.iterdir()))!=captures:
            raise RuntimeError("incomplete recording")
        stats={}
        for stage in ("explore","finder","capture"):
            sub=[r for r in rows if r["stage"]==stage]
            report={k:describe([r[k] for r in sub]) for k in sub[0] if k not in ("stage","shot_tick","shot_request")}
            report["fps"]=1000/report["wall_ms"]["mean"]
            stats[stage]=report
        data=dict(renderer=renderer,quality=quality,stats=stats,rows=rows,memory=memory,
                  committed=count,reads=reads,profile=req["profile"],version=token,
                  resolution=info["size"],msaa=info["msaa"],ssao=info["ssao"])
        (folder/"bench.json").write_text(json.dumps(data,indent=1))
        print("FPS",{k:round(v["fps"],2) for k,v in stats.items()})
    print("DONE",i,"committed",count,"reads",reads,flush=True)
    return folder

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("captures/c"))
    p.add_argument("--renderer",choices=["forward_plus","mobile"],default="forward_plus")
    p.add_argument("--quality",choices=["high","base"],default="high")
    p.add_argument("--mode",choices=["play","bench","tour"],default="play")
    p.add_argument("--frames",type=int,default=180,help="measured updates per benchmark stage")
    p.add_argument("--captures",type=int,default=100,help="consecutive capture commits")
    opts=p.parse_args()
    if min(opts.frames,opts.captures)<1:
        p.error("positive counts required")
    run(opts.out,opts.renderer,opts.quality,opts.mode,opts.frames,opts.captures)
