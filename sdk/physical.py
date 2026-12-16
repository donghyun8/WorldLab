"""Paused edits are new initial conditions. Only MuJoCo advances a running scene."""
from copy import copy, deepcopy
from dataclasses import asdict

import mujoco as mj
import numpy as np

from core import transforms as tf
from physics.layout import extent, vector
from physics.materials import physical_scene
from physics.world import World


def numeric(x,n):
    return vector(np.asarray(x).tolist(),n)


def contacts(world, ids):
    result = []
    for i,c in enumerate(world.data.contact):
        a,b = (world.model.geom(int(k)).name for k in c.geom)
        if hasattr(world,"geom_entities"):
            a,b = world.geom_entities[a],world.geom_entities[b]
        wrench = np.zeros(6)
        mj.mj_contactForce(world.model,world.data,i,wrench)
        axes = c.frame.reshape(3,3)
        result.append(dict(a=a,b=b,instance_ids=[ids[a],ids[b]],position_m=c.pos.tolist(),
            normal_a_to_b=axes[0].tolist(),distance_m=float(c.dist),
            force_on_b_N=(axes.T@wrench[:3]).tolist(),moment_on_b_Nm=(axes.T@wrench[3:]).tolist()))
    return result


class Lab:
    def __init__(self,cfg=None):
        self.original = deepcopy(cfg) if cfg else physical_scene()
        self.ids = {b["id"]:b["instance_id"] for b in self.original["objects"]}
        self.reset()

    def reset(self):
        self.cfg = deepcopy(self.original)
        if hasattr(self,"world"):
            self.cfg["scene_revision"] = self.world.revision+1
        self.world = World(self.cfg)
        self.running = False
        self.applied = {}
        self.snap = self.world.observe()
        return self.snap

    def edit(self,name,*,move=(0,0,0),rotation=(0,0,0),mass=None,friction=None):
        if self.running or name not in self.world.names:
            raise ValueError("pause and select an interactive body")
        cfg = deepcopy(self.cfg)
        cfg["scene_revision"] += 1
        items = {o["id"]:o for o in cfg["objects"]}
        for b in self.snap.bodies:
            items[b.name].update(position_m=np.asarray(b.pose.position_m).tolist(),quat_xyzw=np.asarray(b.pose.quat_xyzw).tolist())
        obj = items[name]
        m = copy(self.world.model)
        if mass is not None:
            if isinstance(mass,bool) or not .01<=mass<=5:
                raise ValueError("mass range 0.01 to 5 kg")
            ratio = mass/obj["mass_kg"]
            m.body(name).mass[:] = mass
            m.body(name).inertia[:] *= ratio
            obj["mass_kg"] = mass
            if "inertia_kg_m2" in obj:
                obj["inertia_kg_m2"] = (np.array(obj["inertia_kg_m2"])*ratio).tolist()
        if friction is not None:
            f = numeric(friction,3)
            if min(f)<0 or max(f)>2:
                raise ValueError("friction range 0 to 2")
            m.geom(name).friction[:] = f
            obj["friction"] = f.tolist()
        delta = numeric(move,3)
        rot = numeric(rotation,3)
        if np.any(delta) or np.any(rot):
            pos = obj["position_m"]+delta
            angle = np.linalg.norm(rot)
            q = np.array(tf.to_mj_quat(obj["quat_xyzw"]))
            if angle:
                dq = np.empty(4)
                mj.mju_axisAngle2Quat(dq,rot/angle,angle)
                mj.mju_mulQuat(q,dq,q.copy())
                q /= np.linalg.norm(q)
            obj.update(position_m=pos.tolist(),quat_xyzw=np.asarray(tf.from_mj_quat(q)).tolist())
            mat = items[cfg["build"]["surface"]]
            offset = pos-mat["position_m"]
            half = np.array(mat["size_m"])/2
            radius = extent(obj,obj["quat_xyzw"])
            if (np.any(abs(offset[:2])+radius[:2]>half[:2]) or offset[2]+radius[2]>half[2]+.8
                    or offset[2]-radius[2]<half[2]-0.0005):
                raise ValueError("outside physical bench")
        # Start a fresh, reproducible resting initial condition, including qpos0.
        for key in self.world.names:
            j = m.joint(key)
            start = int(j.qposadr[0])
            part = items[key]
            m.qpos0[start:start+7] = [*part["position_m"],*tf.to_mj_quat(part["quat_xyzw"])]
        mj.mj_setConst(m,mj.MjData(m))
        candidate = copy(self.world)
        candidate.model,candidate.data = m,mj.MjData(m)
        snap = candidate.reset()
        if any(m.geom(name).id in c.geom and c.dist<-.0005 for c in candidate.data.contact):
            raise ValueError("overlap, lift before rotating")
        self.cfg,self.world,self.snap,self.applied = cfg,candidate,snap,{}
        return snap

    def step(self,n=1,wrenches=None):
        if type(n)!=int or n<1:
            raise ValueError("positive step count required")
        loads = {name:numeric(v,6).tolist() for name,v in (wrenches or {}).items()}
        if loads.keys()-set(self.world.names):
            raise ValueError("unknown free body")
        d = self.world.data
        d.xfrc_applied[:] = 0
        for name,value in loads.items():
            d.xfrc_applied[self.world.model.body(name).id] = value
        self.applied = loads
        self.snap = self.world.observe(n)
        if any(d.warning.number) or abs(d.time-self.snap.time_ns/1e9)>1e-8:
            raise ArithmeticError("simulation warning or clock mismatch")
        return self.snap

    def ground_truth(self):
        return dict(bodies=[dict(entity_id=b.name,instance_id=self.ids[b.name],**asdict(b.pose),
            linear_world_m_s=b.qvel[:3],angular_local_rad_s=b.qvel[3:]) for b in self.snap.bodies],
            contacts=contacts(self.world,self.ids))
