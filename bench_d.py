"""Spike D reproducible, synchronous capture and validation on Windows."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter as now
from uuid import uuid4

import mujoco as mj
import numpy as np
import psutil

from core import scene
from core.ipc import connect, ProtocolError
from physics.world import World
from sensors.camera import capture, request, MODES
from sensors.storage import commit, prepare
from mesh_reference import reference

WORKSHOP = Path(__file__).parent/"scenes/workshop.json"
CONFIGS = {"full": ((640,480), MODES), "rgbd": ((128,128), MODES[:2]), "rgb": ((128,128), MODES[:1])}
CLIP = (.05,10.)
# 64 steps per half traverse, exactly one 128px image pixel per tick at the centre.
STEP_M = .0125


class Dedicated:
    """Sample the WDDM process counter outside the timed transaction."""
    def __init__(self, pid):
        self.dll = ct.WinDLL("pdh")
        path = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command",
            fr"(Get-Counter '\GPU Process Memory(pid_{int(pid)}_*)\Dedicated Usage' -ErrorAction Stop).CounterSamples.InstanceName"],
            timeout=15,creationflags=subprocess.CREATE_NO_WINDOW).decode().strip().splitlines()
        self.query = ct.c_void_p()
        self.counters = []
        if not path or self.dll.PdhOpenQueryW(None,0,ct.byref(self.query)):
            raise RuntimeError("WDDM query")
        for instance in path:
            name = fr"\GPU Process Memory({instance})\Dedicated Usage"
            handle = ct.c_void_p()
            if self.dll.PdhAddEnglishCounterW(self.query,name,0,ct.byref(handle)):
                raise RuntimeError(name)
            self.counters.append(handle)

    def read(self):
        if self.dll.PdhCollectQueryData(self.query):
            raise RuntimeError("WDDM sampling")
        total = 0
        for handle in self.counters:
            val = (ct.c_int64*2)()
            if self.dll.PdhGetFormattedCounterValue(handle,0x00000400,None,ct.byref(val)):
                raise RuntimeError("WDDM value")
            total += val[1]
        return total

    def close(self):
        self.dll.PdhCloseQuery(self.query)


def advance(world):
    world.data.joint("slider").qvel[1] = (1 if world.tick%128<64 else -1)*STEP_M/(world.dt_ns*1e-9)
    return world.observe(1)


class Oracle:
    """Static triangle coverage once. Update the closest moving silhouette analytically."""
    def __init__(self,cfg,geometry,size):
        self.w,self.h = size
        self.obj = next(o for o in cfg["objects"] if o["id"]=="slider")
        fixed = dict(cfg,objects=[o for o in cfg["objects"] if o is not self.obj])
        self.fixed,_,self.z = reference(fixed, geometry, size)
        self.x = np.arange(self.w)+.5
        self.y = np.arange(self.h)+.5

    def check(self,images,meta,snap,episode,request_id,worker):
        tag = meta["tag"]
        info = meta["sensor"]
        if (tag["simulation_tick"] != str(snap.simulation_tick) or tag["scene_revision"] != str(snap.scene_revision)
                or tag["episode_id"]!=episode or tag["request_id"]!=str(request_id)
                or info["worker"]!=worker or info["main_disabled"]!=worker or (worker and info["vsync"]!=0)):
            raise ProtocolError("worker or transaction mismatch")
        pos = next(b.pose.position_m for b in snap.bodies if b.name=="slider")
        expected_y = -.65+STEP_M*(64-abs(snap.simulation_tick%128-64))
        if abs(pos[1]-expected_y)>1e-10:
            raise ProtocolError("MuJoCo tick mismatch")
        dx,dy,dz = np.array(self.obj["size_m"])/2
        front,back = pos[0]-.125-dx,pos[0]-.125+dx
        left = -expected_y-.25
        u = (self.x-self.w/2)/self.h
        entry = np.maximum(front,np.minimum((left-dy)/u,(left+dy)/u))
        exit_z = np.minimum(back,np.maximum((left-dy)/u,(left+dy)/u))
        mask = (entry<=exit_z) & (abs(self.y[:,None]-self.h/2)*entry < self.h*dz)
        rgb = images["rgb"]
        actual = (rgb[...,0]==255)&(rgb[...,1]==0)&(rgb[...,2]==255)
        if not np.array_equal(mask, actual):
            raise ProtocolError(f"RGB tick {snap.simulation_tick} at {np.argwhere(mask!=actual)[:3]}")
        if "instance_id" in images:
            truth = self.fixed.copy()
            truth[mask] = self.obj["instance_id"]
            if not np.array_equal(truth,images["instance_id"]):
                raise ProtocolError(f"unexpected ID at {np.argwhere(truth!=images['instance_id'])[:3]}")
        if "depth" in images:
            # Depth is independently observable at the slab's front even in RGB-D only mode.
            if (not np.array_equal((images["depth"]>0)&(images["depth"]<1.7),mask)
                    or np.max(abs(images["depth"][mask]-np.broadcast_to(entry,mask.shape)[mask]))>5e-5):
                raise ProtocolError("depth tick mismatch")


def describe(values):
    return dict(zip(("mean","p95","p99"), map(float,[np.mean(values),*np.percentile(values,[95,99])])))


def memory_summary(samples):
    result = {}
    for key in ("godot_rss","python_rss","dedicated","engine"):
        a = np.array([s[key] for s in samples])/2**20
        n = max(1,len(a)//4)
        result[key] = dict(start=a[0],end=a[-1],peak=a.max(),first_quarter=np.median(a[:n]),
                           last_quarter=np.median(a[-n:]),slope_mib_per_1000=float(np.polyfit(
                                [s["frame"]/1000 for s in samples],a,1)[0]))
    return result


def run(renderer,mode,count,warmup,root,save_all=True,lit=True):
    cfg = scene.load(WORKSHOP)
    world = World(cfg)
    size,modes = CONFIGS[mode]
    run_id = uuid4().hex
    label = f"{renderer}-{mode}-{count}-{run_id[:6]}"
    path = root/label
    frames = path/"frames"
    remaining = 16*1024**3
    prepare(frames,size[0]*size[1]*(count if save_all else 1),count if save_all else 1,remaining)
    episode = run_id+"-0"
    req = request(cfg,renderer,episode,size,CLIP,modes=modes,binary=True,lit=lit)
    timings = np.empty((count,6),np.float64)
    samples = []
    stamps = hashlib.sha256()
    with connect(cfg,worker=True,renderer=renderer,timeout=15,diagnostics=path/"faults.jsonl") as link:
        im,meta = capture(link,world.observe(),dict(req,audit=True))
        oracle = Oracle(cfg,meta["sensor"].pop("geometry"),size)
        godot = psutil.Process(meta["sensor"]["pid"])
        python = psutil.Process()
        gpu = Dedicated(godot.pid)
        for _ in range(warmup):
            capture(link,advance(world),req)
        def cpu():
            return sum(sum(p.cpu_times()[:2]) for p in (python,godot))
        def sample(i):
            samples.append(dict(frame=i,python_rss=python.memory_info().rss,godot_rss=godot.memory_info().rss,
                                engine=meta["sensor"]["vram_bytes"],dedicated=gpu.read(),cpu_s=cpu()))
        sample(0)
        start=now()
        resets=0
        initial_serial = link.serial
        for i in range(count):
            if i and i%1000==0:
                snap = world.reset()
                link.reset(snap)
                resets += 1
                episode = run_id+"-"+str(resets)
                req = request(cfg,renderer,episode,size,CLIP,modes=modes,binary=True,lit=lit)
            else:
                snap = advance(world)
            t=now()
            im,meta = capture(link,snap,req)
            elapsed=(now()-t)*1000
            oracle.check(im,meta,snap,episode,initial_serial+i+1,True)
            stamps.update(json.dumps(meta["tag"],sort_keys=True).encode())
            st=now()
            if save_all or not i:
                _,used = commit(frames,f"{i:05d}",im,meta,remaining)
                remaining-=used
            saved=(now()-st)*1000
            info=meta["sensor"]
            engine=info["engine_us"]/1000
            read=info["read_us"]/1000
            timings[i] = [elapsed,engine-read,read,link.times["exchange_ms"]-engine,
                          link.times["decode_ms"],saved]
            if (i+1)%max(1,min(count//10,100))==0 or i+1==count:
                sample(i+1)
            if (i+1)%500==0:
                print(label,i+1,"elapsed",round(now()-start,2),"RAM/VRAM MiB",
                      round(samples[-1]["godot_rss"]/2**20,2),round(samples[-1]["dedicated"]/2**20,2),flush=True)
        duration=now()-start
        gpu.close()
    rows = timings
    names=["capture","engine_other","readback","ipc_residual","decode","storage"]
    saved_frames = count if save_all else 1
    if sum(p.is_dir() and p.name.isdecimal() for p in frames.iterdir()) != saved_frames:
        raise RuntimeError("commit count")
    summary=dict(label=label,renderer=renderer,mode=mode,lit=lit,requested=count,valid=link.serial-initial_serial,
                 committed=saved_frames,unexpected_drops=count-(link.serial-initial_serial),resets=resets,warmup=warmup,
                 wall_s=duration,wall_fps=count/duration,capture_fps=1000/rows[:,0].mean(),
                 cpu_core_percent=100*(samples[-1]["cpu_s"]-samples[0]["cpu_s"])/duration,
                 memory_mib=memory_summary(samples),profile=meta["tag"]["render_profile_id"],
                 stamp_sha256=stamps.hexdigest(),bytes=16*1024**3-remaining,
                 ms={k:describe(rows[:,j]) for j,k in enumerate(names) if save_all or k!="storage"})
    (path/"results.json").write_text(json.dumps(dict(summary=summary,memory=samples,columns=names),indent=2))
    np.save(path/"timings_ms.npy",rows)
    print("D_RESULT",json.dumps(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("captures/d"))
    p.add_argument("--renderer",choices=["forward_plus","mobile"],default="forward_plus")
    p.add_argument("--mode",choices=[*CONFIGS,"all"],default="all")
    p.add_argument("--frames",type=int,default=5000)
    p.add_argument("--warmup",type=int,default=200)
    p.add_argument("--sample-only",action="store_true")
    args=p.parse_args()
    model=World(scene.load(WORKSHOP))
    start=now()
    mj.mj_step(model.model,model.data,nstep=50000)
    print("PHYSICS_STEPS_S",50000/(now()-start),flush=True)
    for mode in CONFIGS if args.mode=="all" else [args.mode]:
        run(args.renderer,mode,args.frames,args.warmup,args.out,not args.sample_only)
