"""Detection contract. Only explicitly requested sensor arrays cross into an adapter."""
from dataclasses import dataclass, asdict
import math
import time
from uuid import uuid4

import numpy as np


@dataclass(frozen=True)
class Source:
    frame_id: str
    tick: int
    camera_id: str
    revision: int
    episode_id: str
    calibration_id: str
    profile_id: str

    @classmethod
    def from_tag(cls, tag, fid=None):
        return cls(fid or tag["episode_id"]+"-"+tag["request_id"],int(tag["simulation_tick"]),
                   tag["camera_id"],int(tag["scene_revision"]),tag["episode_id"],
                   tag["calibration_id"],tag["render_profile_id"])


@dataclass(frozen=True)
class Observation:
    source: Source
    rgb: np.ndarray
    depth_m: np.ndarray | None
    K: np.ndarray
    T_optical_from_world: np.ndarray
    profile: dict
    observed_ns: int

    @classmethod
    def make(cls, images, meta, fid=None, observed_ns=None):
        return cls(Source.from_tag(meta["tag"],fid),images["rgb"],images.get("depth",images.get("depth_m")),
                   np.asarray(meta["K"]),np.asarray(meta["T_optical_from_world"]),meta["profile"],
                   observed_ns or time.perf_counter_ns())

    def inputs(self, fields):
        if (self.rgb.dtype!=np.uint8 or self.rgb.ndim!=3 or self.rgb.shape[2]!=3
                or min(self.rgb.shape[:2])<1):
            raise ValueError("expected RGB HWC uint8")
        if "depth_m" in fields and (self.depth_m is None or self.depth_m.shape!=self.rgb.shape[:2]
                or self.depth_m.dtype!=np.float32 or not np.isfinite(self.depth_m).all()
                or (self.depth_m<0).any()):
            raise ValueError("expected matching metric float32 depth")
        if not set(fields)<={"rgb","depth_m","K","T_optical_from_world"} or "rgb" not in fields:
            raise ValueError("unsupported input specification")
        return {k:getattr(self,k) for k in fields}


@dataclass(frozen=True)
class Transform:
    """Crop, then resize and pad. XYXY denotes continuous pixel edges."""
    roi: tuple
    resized: tuple
    padding: tuple

    @classmethod
    def fit(cls, width,height,size,*,crop=None,letterbox=True):
        x,y,r,b = crop or (0,0,width,height)
        if not (0<=x<r<=width and 0<=y<b<=height and size>0):
            raise ValueError("invalid crop or size")
        w,h=r-x,b-y
        s=size/max(w,h)
        u,v=(max(1,round(w*s)),max(1,round(h*s))) if letterbox else (size,size)
        left,top=(size-u)//2,(size-v)//2
        return cls((x,y,r,b),(u,v),(left,top,size-u-left,size-v-top))

    def restore(self,box):
        if len(box)!=4 or not all(map(math.isfinite,box)):
            raise ValueError("non-finite detection")
        x,y,r,b=self.roi
        u,v=self.resized
        left,top,_,_=self.padding
        a,c,d,e=map(float,box)
        xx=lambda t: x+min(u,max(0,t-left))*(r-x)/u
        yy=lambda t: y+min(v,max(0,t-top))*(b-y)/v
        return [xx(a),yy(c),xx(d),yy(e)]


class Adapter:
    """Implement preprocess, infer and postprocess. Postprocess emits index, confidence, XYXY."""
    fields=("rgb",)

    def reset(self):
        pass

    def close(self):
        pass

    def synchronize(self):
        pass

    def memory(self):
        return {}

    def predict(self, inputs, threshold):
        def stage(fn,*args):
            start=time.perf_counter_ns()
            value=fn(*args)
            self.synchronize()
            return value,(time.perf_counter_ns()-start)/1e6
        prepared,pre=stage(self.preprocess,inputs)
        value,forward=stage(self.infer,prepared)
        def decode():
            records=[]
            h,w=inputs["rgb"].shape[:2]
            for i,score,box in self.postprocess(value,threshold):
                if not 0<=score<=1 or not all(map(math.isfinite,box)):
                    raise ValueError("invalid confidence or box")
                x,y,r,b=box
                if not (0<=x<=r<=w and 0<=y<=b<=h):
                    raise ValueError("box outside original RGB")
                if score<threshold or x==r or y==b:
                    continue
                records.append(dict(semantic=self.classes.get(i),label=self.names[i],index=i,
                                    confidence=float(score),xyxy=list(map(float,box))))
            return records
        detections,post=stage(decode)
        return dict(detections=detections,timestamp_ns=time.time_ns(),
                    ms=dict(pre=pre,inference=forward,post=post),memory=self.memory())


def iou(a,b):
    x,y,r,t=a
    u,v,s,w=b
    overlap=max(0,min(r,s)-max(x,u))*max(0,min(t,w)-max(y,v))
    union=(r-x)*(t-y)+(s-u)*(w-v)-overlap
    return overlap/union if union>0 else 0.


def evaluate(detections, truth, classes, confidence=.25, threshold=.5):
    """Class-aware greedy assignment in descending confidence, stable on ties."""
    if not (0<=confidence<=1 and 0<threshold<=1):
        raise ValueError("thresholds")
    visible=[dict(entity=k,semantic=o["semantic"],xyxy=o["xyxy"],pixels=o["visible_pixels"])
             for k,o in truth.items() if o["semantic"] in classes and o["visible_pixels"]>0]
    unmatched=set(range(len(visible)))
    matches=[]
    for j,p in sorted(enumerate(detections),key=lambda row:-row[1]["confidence"]):
        if p["confidence"]<confidence or p["semantic"] not in classes:
            continue
        candidates=[(iou(p["xyxy"],visible[i]["xyxy"]),-i) for i in unmatched
                    if visible[i]["semantic"]==p["semantic"]]
        score,idx=max(candidates,default=(0,0))
        hit=score>=threshold
        if hit:
            unmatched.remove(-idx)
        matches.append(dict(prediction=j,iou=score,gt=-idx if hit else None))
    tp=len(visible)-len(unmatched)
    return dict(gt=visible,matches=matches,missed=sorted(unmatched),tp=tp,fp=len(matches)-tp,
                fn=len(unmatched),precision=tp/len(matches) if matches else None,
                recall=tp/len(visible) if visible else None,negative=not visible,
                confidence=confidence,iou_threshold=threshold)


def prediction(source,model,output):
    return dict(prediction_id=uuid4().hex,source=asdict(source),model=model,**output)
