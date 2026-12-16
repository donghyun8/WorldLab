"""Deterministic, independent static exposures from a validated Build layout."""
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
import json
import math
import re

import mujoco as mj
import numpy as np

from core import transforms as tf
from physics.layout import Bench, vector
from physics.world import Pose
from sensors.camera import MODES, FOV

ALGORITHM = "studio-pcg64-v1"


@dataclass(frozen=True)
class Plan:
    name: str = "workbench"
    target: str = "sample_13"
    mode: str = "orbit"
    count: int = 24
    width: int = 640
    height: int = 480
    channels: tuple = tuple(MODES)
    seed: int = 42
    sampling: str = "uniform"
    distance: tuple = (.65,1.15)
    azimuth: tuple = (135.,225.)
    elevation: tuple = (22.,52.)
    aim: tuple = (0.,0.)  # horizontal look offset, degrees
    shift: tuple = (-.04,.04)
    yaw: tuple = (-35.,35.)
    sun: tuple = (1.,4.)
    tint: tuple = (.45,1.)
    variable: str = "sun"
    other: str = "brick_15"
    all_objects: bool = False
    validation: str = "strict"
    quota_mib: int = 1024
    writers: int = 2
    attempts: int = 6
    group: str = "studio-01"
    include_negatives: bool = False
    sun_yaw_rad: float = 0.
    labels: tuple = ()  # optional experiment taxonomy, (entity, semantic) pairs

    def __post_init__(self):
        if not -math.pi <= self.sun_yaw_rad <= math.pi:
            raise ValueError("Sun yaw outside [-pi,pi]")
        if len(dict(self.labels))!=len(self.labels) or any(
                not isinstance(v,str) or not v.strip() for pair in self.labels for v in pair):
            raise ValueError("Invalid experiment labels")
        if type(self.include_negatives) is not bool:
            raise ValueError("include_negatives requires bool")
        if not re.fullmatch(r"[\w-]{1,48}",self.name) or not self.group or len(self.group)>80:
            raise ValueError("Use a short name without path separators")
        for value,lo,hi in [(self.count,1,50000),(self.seed,0,2**32-1),(self.quota_mib,1,131072),
                            (self.writers,0,2),(self.attempts,1,12)]:
            if type(value)!=int or not lo<=value<=hi:
                raise ValueError(f"Integer expected in {lo} .. {hi}")
        if (self.width,self.height) not in ((640,480),(320,240),(128,128)):
            raise ValueError("Unsupported resolution")
        if not self.channels or not set(self.channels)<=set(MODES) or len(set(self.channels))!=len(self.channels):
            raise ValueError("Select one or more channels")
        for key,options in dict(mode=("orbit","scene","condition"),sampling=("uniform","random"),
                                validation=("strict","collection"),variable=("sun","tint","distance","yaw","occlusion")).items():
            if getattr(self,key) not in options:
                raise ValueError("Invalid "+key)
        for key,lo,hi in [("distance",.1,3),("azimuth",-360,360),("elevation",1,89),("aim",-70,70),
                          ("shift",-.8,.8),("yaw",-360,360),("sun",0,8),("tint",0,1)]:
            a,b=vector(list(getattr(self,key)),2)
            if not lo<=a<=b<=hi:
                raise ValueError(f"{key} range outside {lo} .. {hi}")
        if self.mode=="condition" and self.variable=="occlusion" and self.other==self.target:
            raise ValueError("Choose a different occluder")

    @property
    def reserve(self):
        return self.width*self.height*8+65536

    @property
    def estimate(self):
        # Per-frame uncompressed bound plus JSON and collection bookkeeping.
        return self.count*(self.reserve+16384)+1048576


def baseline(layout=None):
    b=Bench()
    if layout is not None:
        doc=json.loads(Path(layout).read_bytes()) if not isinstance(layout,dict) else json.loads(json.dumps(layout))
        b.validate_document(doc)
        return doc
    c=b.center
    return json.loads(json.dumps(b.document(look(c+[-.97,-.04,.78],c+[0,-.085,.065]))))


def look(eye,target):
    return Pose(tuple(eye),tf.matrix_quat_xyzw(tf.preview_rotation(eye,target)))


def spherical(az,el):
    a,e=np.deg2rad([az,el])
    return np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)])


def volume(b):
    # Studio's floor, roof and perimeter trusses lie outside this local volume.
    # Use oriented bounds for the remaining visual props as well as collisions.
    cat=json.loads((Path(__file__).resolve().parents[1]/"godot/models/catalog.json").read_bytes())
    limits=[]
    for o in b.objects.values():
        if o["id"] in b.entries or o.get("asset") in ("gantry","courtyard"):
            continue
        corners=np.array([tf.godot_to_world(v) for v in cat[o["asset"]]["bounds_m"]])
        limits.append((o["id"],np.array(o["position_m"]),tf.rotation(o["quat_xyzw"]).T,
                       corners.min(axis=0)-.05,corners.max(axis=0)+.05))
    return limits


def label_view(bench,labels):
    """A semantic view for evaluation only. Keep the physical manifest intact."""
    names=dict(labels)
    if names.keys()-bench.entries.keys():
        raise ValueError("Unknown experiment entity")
    return {k:dict(v,semantic=names[k]) if k in names else v for k,v in bench.objects.items()}


class Sampler:
    def __init__(self,plan,doc):
        self.plan=p=plan
        self.b=b=Bench()
        if p.labels:
            b.objects=label_view(b,p.labels)
        self.base,self.view,_=b.validate_document(doc)
        if p.target not in b.entries or p.other not in b.entries:
            raise ValueError("Unknown entity")
        b.selected=p.target
        self.limits=volume(b)
        self.params={}

    def draw(self,key,axis=0):
        p=self.plan
        bounds=getattr(p,key)
        if p.sampling=="random":
            ratio=self.rng.random()
        elif p.count==1:
            ratio=.5
        elif p.mode=="condition":
            ratio=self.index/(p.count-1)
        else:
            # Equal marginal strata. A coprime stride permutes the other axes.
            stride=(1,7,13,19,23,29,31)[axis]
            while math.gcd(stride,p.count)!=1:
                stride+=1
            ratio=((self.index*stride+axis)%p.count+.5)/p.count
        return float(bounds[0]+ratio*(bounds[1]-bounds[0]))

    def sample(self,index,attempt):
        p,b=self.plan,self.b
        self.index=index
        self.rng=np.random.Generator(np.random.PCG64([p.seed,index,attempt]))
        self.params=a=dict(sun=2.5,tint=1.,changes={})
        start=perf_counter()
        d=b.trial()
        d.qpos[:]=self.base.qpos
        d.qvel[:]=0
        variable=p.variable if p.mode=="condition" else None
        if p.mode=="scene" or variable in ("sun","tint"):
            for key,axis in [("sun",3),("tint",4)]:
                if variable is None or key==variable:
                    a[key]=self.draw(key,axis)
        if p.mode=="scene" or variable=="yaw":
            names=b.entries if p.all_objects and p.mode=="scene" else [p.target]
            for name in names:
                j=d.joint(name)
                shift=[self.draw("shift",5),self.draw("shift",6)] if p.mode=="scene" else [0.,0.]
                j.qpos[:2]+=shift
                angle=self.draw("yaw",2)
                delta=np.zeros(4)
                mj.mju_axisAngle2Quat(delta,[0.,0.,1.],math.radians(angle))
                mj.mju_mulQuat(j.qpos[3:],delta,j.qpos[3:].copy())
                a["changes"][name]=dict(xy_m=shift,yaw_deg=angle)
        if variable=="occlusion":
            dy=self.draw("shift")
            d.joint(p.other).qpos[1]+=dy
            a["changes"][p.other]=dict(y_m=dy)
        center=d.joint(p.target).qpos[:3]
        view=self.view
        if p.mode!="condition":
            r,az,el,offset=(self.draw(k,i) for i,k in enumerate(("distance","azimuth","elevation","aim")))
            a.update(distance=r,azimuth=az,elevation=el,aim=offset)
            eye=center+r*spherical(az,el)
            view=look(eye,eye-spherical(az+offset,el))
        elif variable=="distance":
            r=a["distance"]=self.draw("distance")
            delta=np.subtract(view.position_m,center)
            if np.linalg.norm(delta)<1e-6:
                raise ValueError("Camera at object center")
            view=replace(view,position_m=tuple(center+delta*r/np.linalg.norm(delta)))
        eye=np.asarray(view.position_m)
        mid=perf_counter()
        mj.mj_forward(b.world.model,d)
        b.check(d)
        if not (max(abs(eye[:2]-b.center[:2]))<=2.45 and b.floor<eye[2]<3.5):
            raise ValueError("Outside studio capture volume")
        for name,pos,R,lo,hi in self.limits:
            v=R@(eye-pos)
            if (lo<=v).all() and (v<=hi).all():
                raise ValueError("Camera intersects "+name)
        for name in b.entries:
            body=d.body(name)
            obj=b.objects[name]
            size=np.array(obj["size_m"])/2
            half=size if obj["shape"]=="box" else np.array([size[0]*2,size[0]*2,size[1]])
            if (abs(body.xmat.reshape(3,3).T@(eye-body.xpos))<=half+.05).all():
                raise ValueError("Camera intersects "+name)
            if name==p.target and p.mode=="orbit" and np.linalg.norm(eye-center)*math.sin(FOV/2)<np.linalg.norm(half):
                raise ValueError("Orbit too close for target size")
        checked=perf_counter()
        # Advance actual simulation time, then impose this independent exposure.
        w=b.world
        w.observe(1)
        w.data.qpos[:]=d.qpos
        w.data.qvel[:]=0
        w.data.qacc_warmstart[:]=0
        snap=replace(w.observe(),preview=view)
        return snap,dict(change_ms=(mid-start+perf_counter()-checked)*1000,placement_ms=(checked-mid)*1000)
