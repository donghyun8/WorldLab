"""Studio bench editor. Only the existing MuJoCo free joints may change."""
from pathlib import Path
from uuid import uuid4
import json
import math
import os

import mujoco as mj
import numpy as np

from core import scene, transforms as tf
from physics.world import Pose, World
from sensors.camera import digest

MANIFEST=Path(__file__).resolve().parents[1]/"scenes/build.json"
EPS=1e-9  # float64 noise at touching surfaces, metres
MAX_SPIN=math.pi  # rad/s, UI range


def extent(obj,q):
    R=tf.rotation(q)
    if obj["shape"]=="box":
        return abs(R)@(np.array(obj["size_m"])/2)
    radius,length=obj["size_m"]
    z=abs(R[:,2])
    return z*length/2+radius*np.linalg.norm(R[:,:2],axis=1)


def vector(x,n):
    if not scene.vector(x,n):
        raise ValueError("Invalid numeric value")
    return np.array(x,dtype=float)


def pose(row):
    p=vector(row["position_m"],3)
    q=vector(row["quat_xyzw"],4)
    if abs(np.linalg.norm(q)-1)>1e-10:
        raise ValueError("Invalid quaternion")
    return Pose(tuple(p),tuple(q))


class Bench:
    def __init__(self,manifest=MANIFEST):
        self.cfg=scene.load(manifest)
        self.hash=digest(self.cfg)
        self.world=World(self.cfg)
        cfg=self.cfg["build"]
        self.entries=cfg["editable"]
        self.objects={o["id"]:o for o in self.cfg["objects"]}
        if set(self.world.names)!=self.entries.keys():
            raise ValueError("Unexpected movable objects")
        surface=self.objects[cfg["surface"]]
        self.center=np.array(surface["position_m"])
        self.half=np.array(surface["size_m"])/2
        self.floor=self.center[2]+self.half[2]
        self.ceiling=self.floor+cfg["max_height_m"]
        self.selected=next(iter(self.entries))
        self.anchor=None
        self.world.observe()
        self.check(self.world.data)

    def check(self,data):
        boxes=[]
        for name in self.entries:
            j=data.joint(name)
            p=j.qpos[:3]
            q=tf.from_mj_quat(j.qpos[3:])
            if not (np.isfinite(j.qpos).all() and np.isfinite(j.qvel).all()):
                raise ValueError("Non-finite state")
            if np.max(abs(j.qvel[:5]))>EPS or abs(j.qvel[5])>MAX_SPIN+EPS:
                raise ValueError("Unsupported velocity")
            e=extent(self.objects[name],q)
            spins=abs(j.qvel[5])>EPS
            if spins:
                if p[2]-e[2]<=self.floor+EPS:
                    raise ValueError("Spin needs vertical clearance")
                if np.linalg.norm(q[:2])>EPS:
                    raise ValueError("Level object before spinning")
                if self.objects[name]["shape"]=="box":
                    e[:2]=np.linalg.norm(np.array(self.objects[name]["size_m"][:2])/2)
            if (np.any(abs(p[:2]-self.center[:2])+e[:2]>self.half[:2]+EPS)
                    or p[2]-e[2]<self.floor-EPS or p[2]+e[2]>self.ceiling+EPS):
                raise ValueError("Outside work area")
            for pos,half,moving in boxes:
                if (spins or moving) and np.all(abs(p-pos)<e+half-EPS):
                    raise ValueError("Spin needs clearance")
            boxes.append((p,e,spins))
        for contact in data.contact:
            if contact.dist < -EPS:
                raise ValueError("Objects overlap")

    def trial(self):
        m=self.world.model
        d=mj.MjData(m)
        d.qpos[:]=self.world.data.qpos
        d.qvel[:]=self.world.data.qvel
        return d

    def apply(self,d,reset=False):
        w=self.world
        # Keep spinning bodies half a fine edit step off the mat. Even a
        # grazing contact produces friction impulses during zero-g rotation.
        if not reset:
            j=d.joint(self.selected)
            if abs(j.qvel[5])>EPS:
                h=extent(self.objects[self.selected],tf.from_mj_quat(j.qpos[3:]))[2]
                j.qpos[2]=max(j.qpos[2],self.floor+h+.0005)
        mj.mj_forward(w.model,d)
        self.check(d)
        if reset:
            w.reset()
            self.anchor=None
        w.data.qpos[:]=d.qpos
        w.data.qvel[:]=d.qvel
        w.data.qacc_warmstart[:]=0
        return w.observe()

    def pick(self,origin,direction):
        self.anchor=None
        ray=vector(direction,3)
        eye=vector(origin,3)
        if abs(np.linalg.norm(ray)-1)>1e-5:
            raise ValueError("Invalid ray")
        hit=np.array([-1],np.int32)
        w=self.world
        distance=mj.mj_ray(w.model,w.data,eye,ray,None,True,-1,hit)
        if distance<0 or w.model.geom(hit[0]).name not in self.entries:
            raise ValueError("Select a lab object")
        self.selected=w.model.geom(hit[0]).name
        p=w.data.joint(self.selected).qpos[:3]
        if abs(ray[2])>1e-5:
            self.anchor=p-(eye+distance*ray)

    def drag(self,origin,direction):
        if self.anchor is None:
            return
        eye=vector(origin,3)
        ray=vector(direction,3)
        j=self.world.data.joint(self.selected)
        if abs(ray[2])<1e-5:
            return
        t=(j.qpos[2]-self.anchor[2]-eye[2])/ray[2]
        if t>0:
            self.edit("xy",(eye+ray*t+self.anchor)[:2].tolist())

    def edit(self,op,value=0,axis=0):
        d=self.trial()
        j=d.joint(self.selected)
        obj=self.objects[self.selected]
        p=j.qpos[:3]
        if op=="xy":
            p[:2]=vector(value,2)
        elif op=="move":
            p[axis]+=value
        elif op=="rotate":
            if axis!=2 and abs(j.qvel[5])>EPS:
                raise ValueError("Stop spin before tilting")
            q=np.zeros(4)
            mj.mju_axisAngle2Quat(q,np.eye(3)[axis],value)
            mj.mju_mulQuat(j.qpos[3:],q,j.qpos[3:].copy())
            j.qpos[3:]/=np.linalg.norm(j.qpos[3:])
            p[2]=max(p[2],self.floor+extent(obj,tf.from_mj_quat(j.qpos[3:]))[2])
        elif op=="spin":
            j.qvel[:]=0
            j.qvel[5]=value
        elif op=="land":
            j.qvel[:]=0
            p[2]=self.floor+extent(obj,tf.from_mj_quat(j.qpos[3:]))[2]
        elif op=="home":
            j.qpos[:]=[*obj["position_m"],*tf.to_mj_quat(obj["quat_xyzw"])]
            j.qvel[:]=[0,0,0,*obj["omega_local_rad_s"]]
        else:
            raise ValueError("Unknown edit")
        return self.apply(d)

    def document(self,view):
        snap=self.world.observe()
        def record(p):
            return dict(position_m=list(p.position_m),quat_xyzw=list(p.quat_xyzw))
        return dict(schema="worldlab.layout/1",manifest_sha256=self.hash,
                    camera=record(view),selected=self.selected,objects={
                        b.name:dict(**record(b.joint_pose),qvel=list(b.qvel)) for b in snap.bodies})

    def decode(self,path):
        return self.validate_document(json.loads(path.read_bytes()))

    def validate_document(self,doc):
        if (doc["schema"]!="worldlab.layout/1" or doc["manifest_sha256"]!=self.hash
                or doc["objects"].keys()!=self.entries.keys() or doc["selected"] not in self.entries):
            raise ValueError("Incompatible layout")
        view=pose(doc["camera"])
        if np.max(np.abs(view.position_m))>1000:
            raise ValueError("Invalid observer position")
        trial=self.trial()
        for name,row in doc["objects"].items():
            p=pose(row)
            j=trial.joint(name)
            j.qpos[:]=[*p.position_m,*tf.to_mj_quat(p.quat_xyzw)]
            j.qvel[:]=vector(row["qvel"],6)
        mj.mj_forward(self.world.model,trial)
        self.check(trial)
        return trial,view,doc["selected"]

    def save(self,path,view):
        path.parent.mkdir(exist_ok=True,parents=True)
        temp=path.with_name(uuid4().hex+".writing")
        try:
            with temp.open("x",encoding="utf8") as f:
                json.dump(self.document(view),f,allow_nan=False,indent=2)
                f.flush()
                os.fsync(f.fileno())
            self.decode(temp)
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)

    def restore(self,path):
        trial,view,selection=self.decode(path)
        snap=self.apply(trial,reset=True)
        self.selected=selection
        return snap,view
