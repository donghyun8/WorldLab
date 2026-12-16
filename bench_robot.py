"""Single-process wall throughput. GPU counters are read outside measured intervals."""
import json
from pathlib import Path
import sys
from time import perf_counter

import mujoco as mj
import numpy as np
import psutil

from bench_d import Dedicated
from core.ipc import connect
from physics.omx import assemble
from robot_mode import Panel
from sdk.manipulator import Manipulator,trajectory
from sdk.robot_episode import camera_request,observe,record


class Meter:
    def __init__(self,link=None):
        self.gpu = None
        self.procs = [psutil.Process()]
        if link:
            self.procs.append(psutil.Process(link.engine_pid))
            self.gpu = Dedicated(link.engine_pid)
            self.gpu.read()
        self.cpu0,self.ram0 = self.sample()
        self.times = [perf_counter()]

    def sample(self):
        return (sum(sum(p.cpu_times()[:2]) for p in self.procs),
                sum(p.memory_info().rss for p in self.procs))

    def lap(self):
        self.times.append(perf_counter())

    def finish(self,out,name,r,n,controls=0,frames=0,draw=None):
        delta = self.times[-1]-self.times[0]
        cpu,ram = self.sample()
        us = np.diff(self.times)*1e6
        vram = self.gpu.read() if self.gpu else None
        if self.gpu:
            self.gpu.close()
        np.savetxt(out/(name+".csv"),us,header="latency_us",comments="")
        return dict(mode=name,seconds=delta,steps=n,physics_hz=n/delta,control_hz=controls/delta,
                    rtf=n*r.dt_ns/1e9/delta,sensor_hz=frames/delta,draw_hz=draw,
                    mean_us=us.mean(),p95_us=np.percentile(us,95),p99_us=np.percentile(us,99),
                    cpu_cores=(cpu-self.cpu0)/delta,rss_MiB=max(self.ram0,ram)/2**20,
                    vram_MiB=vram/2**20 if vram else None)


def physics(out,gripped):
    r = Manipulator()
    if gripped:
        for i,(phase,q,g) in enumerate(trajectory(r)):
            r.command(q,g)
            r.advance()
            if phase=="hold":
                break
        m,d = r.model,r.data
    else:
        cfg = r.cfg
        cfg["objects"] = [o for o in cfg["objects"] if o["id"]!="block"]
        m = mj.MjModel.from_xml_string(assemble(cfg))
        d = mj.MjData(m)
        d.qpos[:] = r.data.qpos[r.qadr]
        d.ctrl[:] = r.desired
        mj.mj_step(m,d,nstep=500)
    count = 10000
    meter = Meter()
    for _ in range(count):
        mj.mj_step(m,d)
        meter.lap()
    row = meter.finish(out,"hold" if gripped else "arm",r,count)
    row["final_contact_points"] = d.ncon
    if any(d.warning.number) or (gripped and d.body("block").xpos[2]<1.01):
        raise ValueError("physics instability")
    return row


def controlled(out):
    r = Manipulator()
    meter = Meter()
    for _ in range(5):
        r.reset()
        for phase,q,g in trajectory(r):
            r.command(q,g)
            r.advance()
            meter.lap()
    return meter.finish(out,"pick",r,5*r.tick,len(meter.times)-1)


def visual(out,mode):
    game = mode=="game"
    ui = Panel()
    ui.command("pick")
    ui.camera = "preview" if game else mode
    r = ui.r
    cfg = dict(r.cfg,scene_revision=r.revision)
    with connect(cfg,renderer="forward_plus",worker=not game,gameplay=game,timeout=30) as link:
        req = camera_request(cfg,ui.uid,ui.camera)
        if game:
            ui.present(link,auto=True)
        else:
            observe(link,r,req)
        meter = Meter(link)
        ticks = 0
        draws = []
        while ui.plan:
            start_tick = r.tick
            ui.advance(r.sample//r.control)
            if r.tick==start_tick:
                break
            if game:
                info,shot,_ = ui.present(link,auto=True,trigger=True)
                if not shot or int(shot[1]["tag"]["simulation_tick"])!=start_tick:
                    raise AssertionError("shutter tick")
                draws.append(info["shown"])
            else:
                _,_,meta = observe(link,r,req)
                if int(meta["tag"]["simulation_tick"])!=r.tick:
                    raise AssertionError("worker tick")
            meter.lap()
            ticks += 1
        fps = ((draws[-1]["draw"]-draws[0]["draw"])*1e6/
               (draws[-1]["time"]-draws[0]["time"])) if game else None
        return meter.finish(out,mode,r,r.tick,r.tick//r.control,ticks,fps)


def stored(out):
    def monitor(worker,r,i):
        if i==1:
            monitor.meter = Meter(worker)
        elif i>1:
            monitor.meter.lap()
            if i==monitor.count:
                monitor.row = monitor.meter.finish(out,"episode",r,r.tick,r.tick//r.control,i-1)
    r = Manipulator()
    monitor.count = 1+sum(1 for _ in trajectory(r))*r.control//r.sample
    start = perf_counter()
    path = record(out/"episodes",monitor=monitor)
    row = monitor.row
    row["wall_s_with_launch_counter_and_audit"] = perf_counter()-start
    row["file_bytes"] = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return row


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    rows = []
    for fn,args in [(physics,[False]),(physics,[True]),(controlled,[]),(visual,["preview"]),
                    (visual,["wrist"]),(visual,["game"]),(stored,[])]:
        row = fn(out,*args)
        print(row,flush=True)
        rows.append(row)
        (out/"bench.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
