"""Bounded model process. Metadata/GT stay in the caller during inference."""
from dataclasses import dataclass
from importlib import import_module
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

from sdk.detection import evaluate, prediction

ADAPTERS={"opencv":"experiments.detectors:Color","yolo":"experiments.detectors:Yolo"}


@dataclass(frozen=True)
class Config:
    adapter: str = "opencv"
    path: str = "examples/red.json"
    device: str = "cpu"
    size: int = 320
    confidence: float = .25
    iou: float = .5
    timeout: float = 5.

    def validate(self):
        if not Path(self.path).is_file():
            raise ValueError("Choose a local model/config file")
        if self.device not in ("cpu","cuda") or type(self.size)!=int or not 32<=self.size<=1536:
            raise ValueError("device or resolution")
        if not (0<=self.confidence<=1 and 0<self.iou<=1 and 0<self.timeout<=120):
            raise ValueError("threshold or timeout")
        if self.adapter not in ADAPTERS and ":" not in self.adapter:
            raise ValueError("use module:Class")


def _serve(pipe,config):
    os.environ["YOLO_OFFLINE"]="true"
    os.environ.setdefault("YOLO_CONFIG_DIR",str(Path("captures/yolo-settings").resolve()))
    adapter=None
    try:
        name,cls=ADAPTERS.get(config.adapter,config.adapter).split(":")
        adapter=getattr(import_module(name),cls)(Path(config.path),config.device,config.size)
        if not adapter.classes or any(not isinstance(v,str) or not v for v in adapter.classes.values()):
            raise ValueError("empty semantic mapping")
        meta=dict(adapter.metadata,worker_pid=os.getpid(),adapter=config.adapter,fields=list(adapter.fields),size=config.size,
                  mapping=adapter.classes,device=config.device)
        if not meta["id"] or not meta["version"]:
            raise ValueError("model identity")
        json.dumps(meta,allow_nan=False)
        pipe.send(("ready",meta))
        while True:
            msg=pipe.recv()
            if msg is None:
                break
            token,source,inputs=msg
            if inputs is None:
                adapter.reset()
                pipe.send(("reset",token))
            else:
                # No frame identifiers, paths, poses, class truth or masks in inputs.
                out=adapter.predict(inputs,config.confidence)
                json.dumps(out,allow_nan=False)
                pipe.send(("prediction",token,source,out))
    except Exception as exc:
        pipe.send(("error",type(exc).__name__+": "+str(exc)[:400]))
    finally:
        if adapter is not None:
            adapter.close()
        pipe.close()


class Runner:
    """At most one inference in flight and one replaceable pending observation."""
    def __init__(self,config):
        config.validate()
        self.config=config
        self.model=None
        self.current=self.pending=None
        self.seq=0
        self.closed=False
        self.submitted=self.done=self.dropped=self.invalidated=self.peak=0
        ctx=mp.get_context("spawn")
        self.pipe,remote=ctx.Pipe()
        self.process=ctx.Process(target=_serve,args=(remote,config),daemon=True)
        self.start=time.perf_counter()
        self.process.start()
        remote.close()

    def _receive(self,deadline,wait):
        remaining=deadline-time.perf_counter()
        if remaining<=0 or not self.pipe.poll(max(0,remaining) if wait else 0):
            if wait or remaining<=0:
                raise TimeoutError("model deadline")
            if not self.process.is_alive():
                raise RuntimeError("model exited")
            return None
        msg=self.pipe.recv()
        if msg[0]=="error":
            raise RuntimeError(msg[1])
        if time.perf_counter()>deadline:
            raise TimeoutError("late response")
        return msg

    def ready(self,wait=False):
        if self.closed:
            raise RuntimeError("closed model")
        if self.model is None:
            msg=self._receive(self.start+90,wait)
            if msg is None:
                return False
            if msg[0]!="ready":
                raise RuntimeError("initialization protocol")
            self.model=msg[1]
        return True

    def _send(self,item):
        observation,_,_=item
        self.seq+=1
        self.deadline=time.perf_counter()+self.config.timeout
        self.pipe.send((self.seq,observation.source,observation.inputs(self.model["fields"])))
        self.current=item

    def submit(self,observation,truth,conditions=None):
        self.ready(True)
        observation.inputs(self.model["fields"])
        item=(observation,truth,conditions or {})
        if self.current is None:
            self._send(item)
        else:
            self.dropped+=int(self.pending is not None)
            self.pending=item
        self.submitted+=1
        self.peak=max(self.peak,1+int(self.pending is not None))

    def poll(self,wait=False):
        if not self.current:
            return None
        msg=self._receive(self.deadline,wait)
        if msg is None:
            return None
        observation,truth,conditions=self.current
        if msg[:3]!=("prediction",self.seq,observation.source):
            raise RuntimeError("wrong source or request")
        self.current=None
        if self.pending:
            item,self.pending=self.pending,None
            self._send(item)
        result=prediction(observation.source,self.model,msg[3])
        result["ms"]["e2e"]=(time.perf_counter_ns()-observation.observed_ns)/1e6
        # Truth may be a lazy function. Resolve only after validated inference.
        gt=truth() if callable(truth) else truth
        result["evaluation"]=evaluate(result["detections"],gt,set(self.model["mapping"].values()),
                                      self.config.confidence,self.config.iou)
        result.update(conditions=conditions,profile=observation.profile,
                      observed_ns=observation.observed_ns)
        self.done+=1
        return result

    def sync(self,observation,truth,conditions=None):
        if self.current or self.pending:
            raise RuntimeError("drain live requests before synchronous evaluation")
        self.submit(observation,truth,conditions)
        return self.poll(True)

    def reset(self):
        self.ready(True)
        self.invalidated+=int(self.current is not None)+int(self.pending is not None)
        self.pending=None
        if self.current:
            self._receive(self.deadline,True)
        self.current=None
        self.seq+=1
        self.pipe.send((self.seq,None,None))
        if self._receive(time.perf_counter()+self.config.timeout,True)!=("reset",self.seq):
            raise RuntimeError("reset protocol")

    def close(self):
        if self.closed:
            return
        self.closed=True
        self.invalidated+=int(self.current is not None)+int(self.pending is not None)
        self.pending=self.current=None
        if self.process.is_alive():
            try:
                self.pipe.send(None)
            except (EOFError,OSError):
                pass
            self.process.join(.25)
            if self.process.is_alive():
                self.process.terminate()
        self.process.join(3)
        self.pipe.close()

    def __enter__(self):
        try:
            self.ready(True)
        except Exception:
            self.close()
            raise
        return self

    def __exit__(self,*_):
        self.close()
