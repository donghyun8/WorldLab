"""Studio deployment bridge. Images are pinned by source ID in the viewfinder."""
from pathlib import Path
import time
from uuid import uuid4

from sensors.collection import annotations
from sdk.detection import Observation
from sdk.deploy import Runner, Config
from sdk.evaluation import append, offline_item


def truth_for(arrays,meta,objects):
    boxes=annotations(arrays["instance_id"],meta["instances"])
    return {k:dict(v,semantic=objects[k]["semantic"]) for k,v in boxes.items()}


class ModelPanel:
    def __init__(self,session,stored=None):
        self.session=session
        self.stored=stored
        self.runner=None
        self.record=None
        self.error=""
        self.mode="offline" if stored else "live"
        self.pred=True
        self.gt=True
        self.wide=True
        self.read=False
        self.observed=None
        self.status="ready"
        self.image=""
        self.image_hash=""
        self.epoch=None
        self.config=None
        self.path=None
        if stored:
            inv,fid=stored
            self.image=str(Path(inv.rows("SELECT path FROM frames WHERE fid=?",[fid])[0]["path"])/"rgb.png")

    def active(self):
        return self.runner is not None

    def close(self):
        if self.runner:
            self.runner.close()
        self.runner=None
        self.read=False
        self.record=None
        self.status="stopped"
        self.observed=None

    def fail(self,exc):
        self.close()
        self.status="error"
        self.error=f"{type(exc).__name__} {exc}"[:150]
        print("MODEL_ERROR",self.error,flush=True)

    def handle(self,event):
        op=event[0]
        if op in ("gt","pred","wide"):
            setattr(self,op,not getattr(self,op))
        elif op=="stop":
            self.close()
            self.error=""
        elif op=="start":
            self.close()
            try:
                d=event[1]
                self.mode="offline" if self.stored else d["mode"]
                if self.mode not in ("live","sync","offline"):
                    raise ValueError("unknown mode")
                self.config=Config(d["adapter"],d["path"],d["device"],int(d["size"]),
                                   float(d["confidence"]),float(d["iou"]),float(d["timeout"]))
                self.runner=Runner(self.config)
                self.error=""
                self.status="loading"
                self.path=self.session.path.parent/"evaluations"/(uuid4().hex+".jsonl")
                self.epoch=None
                self.observed=None
            except Exception as exc:
                self.fail(exc)

    def accept(self,record):
        if record is None:
            return
        source=record["source"]
        if self.stored:
            if source["frame_id"]!=self.stored[1]:
                raise RuntimeError("foreign dataset frame")
        elif (source["episode_id"],source["revision"])!=self.epoch:
            raise RuntimeError("stale deployment epoch")
        record["mode"]=self.mode
        append(self.path,record)
        self.record=record

    def prepare(self,snap):
        self.read=False
        if not self.runner:
            return
        try:
            epoch=(self.session.request["tag"]["episode_id"],snap.scene_revision)
            if self.epoch and epoch!=self.epoch:
                self.record=None
                self.observed=None
                self.runner.reset()
            self.epoch=epoch
            if not self.runner.ready():
                return
            if self.status=="loading":
                self.start=time.perf_counter()
                self.status="running"
                if self.stored:
                    obs,truth,conditions=offline_item(*self.stored)
                    self.image_hash=conditions["rgb_sha256"]
                    self.runner.submit(obs,truth,conditions)
            self.accept(self.runner.poll())
            if self.stored:
                if self.record:
                    self.status="complete"
            else:
                self.read=self.observed is not None
        except Exception as exc:
            self.fail(exc)

    def receive(self,shot,stamp):
        if not self.runner or self.status!="running" or self.stored:
            return
        try:
            if self.read:
                if shot is None:
                    raise RuntimeError("missing model readback")
                arrays,meta=shot
                obs=Observation.make(arrays,meta,observed_ns=self.observed)
                if (obs.source.episode_id,obs.source.revision)!=self.epoch:
                    raise RuntimeError("foreign observation")
                truth=lambda:truth_for(arrays,meta,self.session.bench.objects)
                conditions=dict(camera=self.session.last.preview.position_m)
                if self.mode=="sync":
                    self.accept(self.runner.sync(obs,truth,conditions))
                else:
                    self.runner.submit(obs,truth,conditions)
            self.observed=stamp
        except Exception as exc:
            self.fail(exc)

    def report(self):
        r=self.runner
        state=dict(deploy=True,status=self.status,mode=self.mode,error=self.error,
                   pred=self.pred,gt=self.gt,wide=self.wide,image=self.image,image_hash=self.image_hash,keep=[],result=None,
                   dropped=0,done=0,rate=0,queued=0)
        if r and r.model:
            state.update(dropped=r.dropped,done=r.done,queued=int(r.pending is not None),
                         rate=r.done/max(.000001,time.perf_counter()-self.start),model=r.model["id"])
            state["keep"]=[item[0].source.frame_id for item in (r.current,r.pending) if item]
        if self.record:
            x=self.record
            state["keep"].append(x["source"]["frame_id"])
            state["result"]=dict(source=x["source"],detections=x["detections"],
                                 ms=x["ms"],evaluation=x["evaluation"],
                                 age=(time.perf_counter_ns()-x["observed_ns"])/1e6)
        return state
