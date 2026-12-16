"""No video or frame writes in timed intervals. Report physics and synchronous I/O separately."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import mujoco as mj
import numpy as np
import psutil

from bench_d import Dedicated
from core.ipc import connect
from physical_mode import Console, RENDERER
from sensors.camera import capture
from verify_physics import rig
from physics.world import World


def stats(out,mode,elapsed,step_ns,dt,nstep,ram,mem,**extra):
    us = np.asarray(step_ns)/1e3
    np.savetxt(out/(mode+".csv"),us,header="latency_us",comments="")
    rate = nstep/elapsed
    return dict(mode=mode,seconds=elapsed,count=len(us),physics_hz=rate,rtf=rate*dt,
        mean_us=us.mean(),p95_us=np.percentile(us,95),p99_us=np.percentile(us,99),
        rss_MiB=ram/2**20,dedicated_MiB=mem/2**20,**extra)


def physics(out,active):
    # Same three dynamic boxes in all three cases. Move unused ones into free space.
    cfg,_,_ = rig("stack",1,"Newton")
    for i,obj in enumerate(cfg["objects"][1:]):
        if i>=active:
            obj["position_m"] = [3+i,0,0]
    world = World(cfg)
    m,d = world.model,world.data
    mj.mj_step(m,d,nstep=1200)
    samples = []
    start = perf_counter_ns()
    for _ in range(10000):
        t = perf_counter_ns()
        mj.mj_step(m,d)
        samples.append(perf_counter_ns()-t)
    elapsed = (perf_counter_ns()-start)*1e-9
    if len(set(m.geom_bodyid[d.contact.geom].ravel())-{0})!=active or any(d.warning.number):
        raise ValueError("contact count")
    return stats(out,"physics_"+str(active),elapsed,samples,m.opt.timestep,len(samples),
                 psutil.Process().memory_info().rss,0,contacts=d.ncon)


def studio(out,mode):
    ui = Console()
    lab = ui.lab
    lab.running = True
    game = mode!="worker"
    stride = 16
    def update():
        lab.step(stride)
        if game:
            info,shot,_ = ui.present(link,auto=True,trigger=mode=="combined" and link.last_tick>=0)
            if mode=="combined" and link.last_tick>stride and not shot:
                raise ValueError("missing readback")
            return info["shown"]
        capture(link,lab.snap,dict(ui.req,physical=True))
        return None
    with connect(lab.cfg,renderer=RENDERER,worker=not game,gameplay=game,timeout=20) as link:
        for _ in range(40):
            update()
        gpu = Dedicated(link.engine_pid)
        try:
            gpu.read()
            procs = [psutil.Process(),psutil.Process(link.engine_pid)]
            def rss():
                return sum(p.memory_info().rss for p in procs)
            ram = rss()
            samples = []
            start = perf_counter_ns()
            for i in range(300):
                t = perf_counter_ns()
                end = update()
                if game and i==0:
                    draw0,time0 = end["draw"],end["time"]
                samples.append(perf_counter_ns()-t)
            elapsed = (perf_counter_ns()-start)*1e-9
            fps = None
            # The initial PDH setup delays the first drawn interval. Exclude that one.
            if game:
                fps = (end["draw"]-draw0)*1e6/(end["time"]-time0)
            return stats(out,mode,elapsed,samples,lab.world.model.opt.timestep,len(samples)*stride,
                max(ram,rss()),gpu.read(),snapshot_hz=len(samples)/elapsed,draw_fps=fps,
                sensor_read_hz=len(samples)/elapsed if mode!="preview" else None,engine_bytes=link.vram)
        finally:
            gpu.close()


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    rows = []
    for mode in [0,1,3,"worker","preview","combined"]:
        row = physics(out,mode) if isinstance(mode,int) else studio(out,mode)
        rows.append(row)
        print(row,flush=True)
        (out/"bench.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
