"""Shared Python and Build Mode capture session. One outstanding GPU request."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from threading import Event
from time import perf_counter as now, sleep
from uuid import uuid4

import mujoco
import numpy as np
import psutil
from PIL import Image

from core.ipc import connect
from sensors.camera import request, capture, digest, MODES
from sensors.collection import publish, annotations, audit, visible
from sensors.storage import commit
from sdk.sampling import ALGORITHM, Plan, Sampler, baseline
from spike_c import CLIP


def record(pose):
    return dict(position_m=list(pose.position_m),quat_xyzw=list(pose.quat_xyzw))


def stats(values):
    return dict(zip(("mean","p95","p99"),map(float,[np.mean(values),*np.percentile(values,[95,99])])))


def save(root,p,images,meta,row,started):
    i=meta["index"]
    validation="strict" if i%100==0 else p.validation
    row["writer_wait_ms"]=(now()-row.pop("queued"))*1000
    _,n=commit(root/"frames",f"{i:06d}",images,meta,p.reserve,metrics=row,validation=validation)
    row.update(bytes=n,index=i,tick=int(meta["tag"]["simulation_tick"]),
               request_id=meta["tag"]["request_id"],validation=validation,latency_ms=(now()-started)*1000)
    return row


class Collection:
    def __init__(self,plan,output="captures/collections",layout=None,*,preview=False,measure=False):
        self.plan=p=plan
        self.layout=baseline(layout)
        self.sampler=Sampler(p,self.layout)
        self.id=uuid4().hex
        self.root=Path(output).resolve()/(p.name+"-"+self.id[:12])
        self.preview=preview
        self.measure=measure
        self.paused=Event()
        self.cancelled=Event()
        self.status=dict(state="ready",requested=p.count,committed=0,rejected=0,estimate=p.estimate,
                         elapsed=0.,eta=0.,fps=0.,used=0,reason="",queued=0,output=str(self.root))
        self.summary=None

    def pause(self):
        self.paused.set()

    def resume(self):
        self.paused.clear()

    def stop(self):
        self.cancelled.set()

    def run(self):
        if self.status["state"]!="ready":
            raise RuntimeError("A collection runs once")
        p=self.plan
        t0=now()
        self.status=dict(self.status,state="starting")
        b=self.sampler.b
        episode=uuid4().hex
        req=request(b.cfg,"forward_plus",episode,(p.width,p.height),CLIP,binary=True,lit=True)
        req["tag"]["collection_id"]=self.id
        spec=dict(schema="worldlab.collection/1",created_utc=datetime.now(timezone.utc).isoformat(),id=self.id,episode_id=episode,
                  plan=asdict(p),layout=self.layout,revision=b.cfg["scene_revision"],dt_ns=b.world.dt_ns,
                  group_id=digest([b.hash,self.layout,p.group]),manifest_sha256=b.hash,
                  rng=dict(version=ALGORITHM,library=np.__version__,stream="PCG64(seed,index,attempt)"),
                  mujoco=mujoco.__version__,profile=req["profile"],render_profile_id=req["tag"]["render_profile_id"],
                  calibration_id=req["tag"]["calibration_id"],clip_m=CLIP,fov_y_rad=req["fov_y_rad"],
                  entities=b.objects,bbox="visible xyxy half-open, outside or hidden = null")
        self.root.mkdir(parents=True)
        frames=self.root/"frames"
        frames.mkdir()
        spec["spec_sha256"]=digest(spec)
        publish(self.root/"collection.json",spec)
        reasons=Counter()
        pending=deque()
        rows=[]
        memory=[]
        errors=[]
        high=blocks=attempted=exhausted=0
        blocked=0.
        counter=None
        previewed=False
        cap=2*p.writers
        self.status=dict(self.status,state="running")
        def update(state):
            dt=now()-t0
            n=len(rows)
            self.status=dict(self.status,state=state,elapsed=dt,committed=n,rejected=sum(reasons.values()),
                             fps=n/dt,eta=(p.count-n)*dt/n if n else 0.,queued=len(pending))
        def accepted(row):
            rows.append(row)
            self.status=dict(self.status,used=self.status["used"]+row["bytes"])
            log.write(json.dumps(row)+"\n")
        def drain(wait=False):
            nonlocal blocked,blocks
            while pending and (pending[0].done() or wait):
                if not pending[0].done() and len(pending)==cap:
                    blocks+=1
                t=now()
                future=pending.popleft()
                try:
                    accepted(future.result())
                except Exception as exc:
                    errors.append(repr(exc))
                blocked+=now()-t
                wait=False
        def gate():
            while True:
                drain(self.paused.is_set() or len(pending)>=cap)
                if errors or self.cancelled.is_set():
                    return False
                if not self.paused.is_set():
                    update("running")
                    return True
                update("paused")
                sleep(.04)
        def reject(i,k,reason):
            reasons[reason]+=1
            self.status=dict(self.status,reason=reason)
            bad.write(json.dumps(dict(index=i,attempt=k,reason=reason,params=self.sampler.params))+"\n")

        with (self.root/"frames.jsonl").open("x",buffering=1) as log, (self.root/"rejects.jsonl").open("x",buffering=1) as bad:
            try:
                required=(p.estimate if not self.preview else p.reserve)
                if required>p.quota_mib*2**20 or required+64*2**20>shutil.disk_usage(self.root).free:
                    raise OSError("Insufficient quota or free space")
                with ThreadPoolExecutor(max_workers=max(1,p.writers)) as pool, connect(
                        b.cfg,worker=True,renderer="forward_plus",timeout=15,
                        diagnostics=self.root/"faults.jsonl") as link:
                    for i in range(p.count):
                        if not gate() or previewed:
                            break
                        retries=p.attempts if p.sampling=="random" else 1
                        for k in range(retries):
                            if not gate():
                                break
                            started=now()
                            attempted+=1
                            try:
                                snap,row=self.sampler.sample(i,k)
                            except ValueError as exc:
                                reject(i,k,str(exc))
                                continue
                            params=self.sampler.params
                            condition=dict(target=p.target,sun=params["sun"],tint=params["tint"])
                            if p.sun_yaw_rad:
                                condition["sun_yaw_rad"]=params["sun_yaw_rad"]=p.sun_yaw_rad
                            t=now()
                            im,m=capture(link,snap,dict(req,condition=condition))
                            sensor=m["sensor"]
                            row.update(request_ms=(now()-t)*1000,readback_ms=sensor["read_us"]/1000,
                                engine_ms=sensor["engine_us"]/1000,decode_ms=link.times["decode_ms"],
                                ipc_ms=link.times["exchange_ms"]-sensor["engine_us"]/1000)
                            if not memory or i%50==0 or i==p.count-1:
                                if self.measure and counter is None:
                                    from bench_d import Dedicated
                                    counter=Dedicated(sensor["pid"])
                                memory.append(dict(index=i,engine=sensor["vram_bytes"],
                                    dedicated=counter.read() if counter else None,
                                    godot=psutil.Process(sensor["pid"]).memory_info().rss,
                                    python=psutil.Process().memory_info().rss))
                            pixels=int(np.count_nonzero(im["instance_id"]==m["instances"][p.target]))
                            if not pixels and not p.include_negatives:
                                reject(i,k,"Target invisible")
                                continue
                            if self.cancelled.is_set():
                                break
                            if self.preview:
                                Image.fromarray(im["rgb"]).save(self.root/"preview.png")
                                previewed=True
                                break
                            if shutil.disk_usage(self.root).free<(len(pending)+1)*p.reserve+64*2**20:
                                raise OSError("Free space reserve reached")
                            m.update(spec_sha256=spec["spec_sha256"],collection_id=self.id,group_id=spec["group_id"],index=i,attempt=k,
                                scene=b.hash,params=params,stored=list(p.channels),camera=record(snap.preview),
                                poses={body.name:record(body.pose) for body in snap.bodies},target_pixels=pixels,
                                mask="instance_id.png" if "instance_id" in p.channels else None)
                            if not m["mask"]:
                                m["visible"]=annotations(im["instance_id"],m["instances"])
                            images={key:im[key] for key in p.channels}
                            row["queued"]=now()
                            args=(self.root,p,images,m,row,started)
                            if p.writers:
                                pending.append(pool.submit(save,*args))
                                high=max(high,len(pending))
                            else:
                                accepted(save(*args))
                            break
                        else:
                            exhausted+=1
            except Exception as exc:
                errors.append(repr(exc))
            finally:
                while pending:
                    drain(True)
                if counter:
                    counter.close()
        update("finalizing")
        n=len(rows)
        state=("failed" if errors else "preview" if previewed else "stopped" if self.cancelled.is_set()
               else "complete" if n==p.count else "partial" if n else "failed")
        totals={k:stats([r[k] for r in rows]) for k in rows[0] if k.endswith("_ms")} if rows else {}
        duration=now()-t0
        self.summary=dict(self.status,state=state,elapsed=duration,fps=n/duration,errors=errors,
            attempt_count=attempted,exhausted=exhausted,reasons=dict(reasons),queue_peak=high,capacity=cap,
            saturation_waits=blocks,blocked_s=blocked,latencies=totals,memory=memory,
            missing=sorted(set(range(p.count))-{r["index"] for r in rows}) if not self.preview else [])
        publish(self.root/"result.json",self.summary)
        self.status=dict(self.status,state=state,eta=0.,reason=errors[0] if errors else self.status["reason"])
        return self.summary


def replay(root,output):
    spec=json.loads((Path(root)/"collection.json").read_bytes())
    if spec["rng"]["version"]!=ALGORITHM or spec["rng"]["library"]!=np.__version__:
        raise ValueError("RNG version mismatch")
    return Collection(Plan(**spec["plan"]),output,spec["layout"])
