"""Reproduce the P0-A window benchmark or record a short scripted UI demonstration."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import psutil

from bench_d import Dedicated, describe
from build_mode import Session
from core.ipc import connect
from spike_c import frame, settings


def tap(x,y):
    return [["down",x,y],["up",x,y]]


def key(letter):
    return [["key",ord(letter)]]


def demo(out):
    video=out/"video"
    video.mkdir(parents=True)
    s=Session(out)
    script={18:[["down",1184,583]],50:[["up",1090,624]],
            57:tap(1750,455),65:tap(1823,630),74:tap(1823,526),83:tap(1823,580),
            96:tap(1590,949),116:tap(1630,888),136:tap(1740,950),162:key("C"),
            179:tap(720,600),192:key("2"),222:key("3"),252:key("B")}
    for i in range(19,50):
        t=(i-18)/31
        t=t*t*(3-2*t)
        script[i]=[["drag",1184-94*t,583+41*t]]
    with connect(s.bench.cfg,renderer="forward_plus",gameplay=True,timeout=20) as link:
        for i in range(275):
            info,shot,_=s.update(link,.04,script=script.get(i,[]),dump=video/f"{i:04d}.jpg")
            if i in script or shot or i in (51,97,117,137,274):
                print(i,info["edits"],s.bench.selected,s.last.scene_revision,s.last.simulation_tick,
                      info["shown"]["mounted"],info["shown"]["mode"],info["reads"])
            if bool(shot)!=(i==180):
                raise RuntimeError("unexpected shutter")
        assert info["recording_reads"]==275 and info["reads"]==3 and info["editing"]
        assert s.bench.selected=="brick_15" and s.last.scene_revision==5


def bench(out,n):
    # Same preset, fixed observer, lighting and graphics. Baseline uses the Spike C UI.
    records={}
    for baseline in (True,False):
        s=Session(out)
        with connect(s.bench.cfg,renderer="forward_plus",gameplay=True,timeout=20) as link:
            def send(events):
                if baseline:
                    snap=replace(s.bench.world.observe(8),preview=s.view)
                    return frame(link,snap,s.request,settings(auto=True))
                return s.update(link,.016,script=events)

            first,_,_=send([])
            proc=psutil.Process(first["pid"])
            gpu=Dedicated(proc.pid)
            phases=["original_ui"] if baseline else ["edit","move","explore","finder","shutter"]
            try:
                for phase in phases:
                    if phase=="explore":
                        send(key("B"))
                    if phase=="finder":
                        send(key("C"))
                    count=32 if phase=="shutter" else n
                    for _ in range(60):
                        before,_,_=send([])
                    if phase=="shutter":
                        before,_,_=send(tap(720,600))
                    mounted=phase in ("finder","shutter")
                    assert before["shown"]["mounted"]==mounted
                    if not baseline:
                        assert before["editing"]==(phase in ("edit","move"))
                    start=before["shown"]
                    previous=start
                    rows=[]
                    memory=[]
                    t0=perf_counter()
                    for i in range(count):
                        events=[]
                        if phase=="move":
                            events=tap(1770 if i%2 else 1830,526)
                        if phase=="shutter" and i<count-1:
                            events=tap(720,600)
                        t=perf_counter()
                        info,shot,metrics=send(events)
                        metrics["wall_ms"]=(perf_counter()-t)*1000
                        shown=info["shown"]
                        assert not info["recording_reads"] and shown["mounted"]==mounted
                        assert bool(shot)==(phase=="shutter")
                        if shot:
                            assert shot[1]["tag"]==previous["tag"]
                        if phase=="move":
                            x=s.bench.world.data.joint("sample_13").qpos[0]
                            assert abs(x-(-.96 if i%2 else -.97))<1e-10
                        rows.append(dict(metrics,draw=shown["draw"],stamp=shown["time"],
                                         generation=shown["generation"],tick=shown["tag"]["simulation_tick"],
                                         calls=info["draw_calls"],reads=info["reads"]))
                        previous=shown
                        if i%30==0 or i==count-1:
                            memory.append(dict(i=i,dedicated=gpu.read(),engine=info["engine_bytes"],
                                               godot_rss=proc.memory_info().rss,python_rss=psutil.Process().memory_info().rss))
                    wall=perf_counter()-t0
                    seconds=(shown["time"]-start["time"])*1e-6
                    draws=shown["draw"]-start["draw"]
                    generations=shown["generation"]-start["generation"]
                    reads=info["reads"]-before["reads"]
                    assert generations==count*int(mounted)
                    assert reads==3*count*int(phase=="shutter")
                    if phase=="shutter":
                        assert len(list(s.root.glob("*/frame.json")))==count
                    summary=dict(samples=count,elapsed_s=wall,engine_s=seconds,draws=draws,
                        draw_fps=draws/seconds,snapshots_s=count/wall,sensor_s=generations/seconds,
                        commits_s=(count/wall if reads else 0),reads=reads,
                        dedicated_MiB=max(r["dedicated"] for r in memory)/2**20,
                        latency_ms=describe([r["wall_ms"] for r in rows]))
                    records[phase]=dict(summary=summary,rows=rows,memory=memory,
                        start=start,resolution=info["size"],msaa=info["msaa"],ssao=info["ssao"],
                        profile=s.request["profile"],times={k:describe([r[k] for r in rows]) for k in metrics})
                    print(phase,json.dumps(summary),flush=True)
                    (out/"bench.json").write_text(json.dumps(records,indent=1))
            finally:
                gpu.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["demo","bench"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--frames",type=int,default=420)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    if args.mode=="demo":
        demo(args.out.resolve())
    else:
        bench(args.out.resolve(),args.frames)
