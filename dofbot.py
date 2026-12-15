"""WorldLab Studio 01 | DOFBOT Pro imported from the supplied USD, local demo."""
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET
from time import perf_counter
import argparse
import hashlib
import json
import math
from uuid import uuid4

import numpy as np
import mujoco as mj
from core import transforms as tf, scene
from core.ipc import connect
from physics.world import Pose, Snapshot, Part, mjcf, numbers
from sensors.storage import prepare, commit
from spike_c import frame, settings, camera, fly, config, SIZE, LIMIT

ROOT=Path(__file__).resolve().parent


def rotation(q):
    return tf.rotation(tf.from_mj_quat(q))


def orientation(matrix):
    return numbers(tf.to_mj_quat(tf.matrix_quat_xyzw(matrix)))


def compile_arm(studio, links, base):
    xml=ET.fromstring(mjcf(studio))
    ET.SubElement(xml,"compiler",angle="radian")
    objects={None:xml.find("worldbody")}
    motors=ET.SubElement(xml,"actuator")
    eq=ET.SubElement(xml,"equality")
    for link in links:
        name=link["name"]
        j=link["joint"]
        local=rotation(j["rot1"])
        pos=base if j["parent"] is None else j["offset"]
        b=ET.SubElement(objects[j["parent"]],"body",name=name,pos=numbers(pos),
                        quat=orientation(rotation(j["rot0"])@local.T))
        objects[name]=b
        ET.SubElement(b,"inertial",mass=str(link["mass"]),pos=numbers(link["center"]),
                      diaginertia=numbers(link["inertia"]),quat=numbers(link["principal"]))
        # The USD collision subtree is separate from the render mesh. A convex
        # proxy per link interacts with the room, not with adjacent mechanisms.
        ET.SubElement(xml.find("asset"),"mesh",name=name,vertex=numbers(np.ravel(link["cloud"])))
        ET.SubElement(b,"geom",name=name,type="mesh",mesh=name,contype="2",conaffinity="1")
        if "camera" in link:
            c=np.array(link["camera"])
            ET.SubElement(b,"camera",name="wrist",pos=numbers(c[:3,3]),quat=orientation(c[:3,:3]))
        if "axis" not in j:
            continue
        axis=local[:, "XYZ".index(j["axis"])]
        ET.SubElement(b,"joint",name=j["name"],axis=numbers(axis),range=numbers(np.radians(j["limits"])))
        if "drive" in j:
            limit=j["drive"]["maxForce"]
            ET.SubElement(motors,"motor",name=j["name"],joint=j["name"],ctrlrange=numbers([-limit,limit]))
        else:
            ET.SubElement(eq,"joint",joint1=j["name"],joint2=j["mimic"],polycoef=numbers([0,j["ratio"],0,0,0]),
                          solref=".006 1",solimp=".99 .999 .001")
    return ET.tostring(xml,encoding="unicode")


@dataclass(frozen=True)
class RobotSnapshot(Snapshot):
    angles: tuple=()
    velocities: tuple=()
    wrist: Pose | None=None


class Arm:
    def __init__(self):
        layout=json.loads((ROOT/"scenes/dofbot.json").read_bytes())
        folder=ROOT/"godot/models"/layout["assembly"]
        self.spec=json.loads((folder/"robot.json").read_bytes())
        self.links=self.spec["links"]
        self.cfg=cfg=scene.load(ROOT/"scenes"/layout["studio"])
        cfg["scene_revision"]=layout["scene_revision"]
        cfg["objects"]=[o for o in cfg["objects"] if o["id"] not in layout["clear"]]
        if any(o["role"]=="Interactive" for o in cfg["objects"]):
            raise ValueError("demo expects a static studio around the arm")
        mat=next(o for o in cfg["objects"] if o["id"]==layout["support"])
        self.base=np.array(mat["position_m"])+[*layout["offset_xy_m"],mat["size_m"][2]/2-self.links[0]["bounds"][0][2]]
        self.xml=compile_arm(cfg,self.links,self.base)
        self.model=m=mj.MjModel.from_xml_string(self.xml)
        self.dt=cfg["timestep_ns"]*1e-9
        self.data=d=mj.MjData(m)
        self.tick=0
        self.axes=[l["joint"] for l in self.links if "drive" in l["joint"]]
        self.names=[j["name"] for j in self.axes]
        self.home=np.radians([j["initial"] for j in self.axes])
        self.limits=np.radians([j["limits"] for j in self.axes])
        self.kp,self.kd=([j["drive"][key] for j in self.axes] for key in ("stiffness","damping"))
        self.S=np.zeros((m.nv,m.nu))
        self.idx=[m.joint(n).id for n in self.names]
        for link in self.links:
            path=folder/link["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest()!=link["sha256"]:
                raise ValueError("modified GLB "+str(path))
            cfg["objects"].append(dict(id=link["name"],instance_id=link["instance_id"],shape="mesh",
                role="Interactive",asset=layout["assembly"]+"/"+path.stem,color="ffffff",
                semantic="robot_link",asset_version=self.spec["source_sha256"][:12]))
            j=link["joint"]
            if "axis" in j:
                self.S[m.joint(j["name"]).id,self.names.index(j.get("mimic",j["name"]))]=j.get("ratio",1.)
        d.qpos[:]=self.S@self.home
        mj.mj_forward(m,d)
        self.init_errors=[]
        for l in self.links:
            b=d.body(l["name"])
            pose=np.array(l["initial_pose"])
            self.init_errors.append([np.linalg.norm(b.xpos-self.base-pose[:3,3]),
                                     abs(b.xmat.reshape(3,3)-pose[:3,:3]).max()])
        if np.max(self.init_errors)>1e-6:
            raise ValueError(("USD vs MuJoCo",self.init_errors))

    def step(self,command,n):
        m,d=self.model,self.data
        target=np.clip(command,*self.limits.T)
        tau=np.empty(m.nv)
        for _ in range(n):
            # Acceleration PD in the six independent coordinates. Map the full
            # inertial load to those motors by virtual work, including mimic links.
            mj.mj_step1(m,d)
            acc=self.kp*(target-d.qpos[self.idx])-self.kd*d.qvel[self.idx]
            mj.mj_mulM(m,d,tau,self.S@acc)
            d.ctrl[:]=self.S.T@(tau+d.qfrc_bias)
            mj.mj_step2(m,d)
            self.tick+=1
        mj.mj_forward(m,d)

    def observe(self,pose,wrist=False):
        def read(node):
            return Pose(tuple(node.xpos),tf.matrix_quat_xyzw(node.xmat))
        d=self.data
        cam=read(d.camera("wrist"))
        bodies=tuple(Part(l["name"],read(d.body(l["name"]))) for l in self.links)
        return RobotSnapshot(self.cfg["scene_revision"],self.tick,self.tick*self.cfg["timestep_ns"],
                             bodies,cam if wrist else pose,angles=tuple(d.qpos),velocities=tuple(d.qvel),wrist=cam)


def demo(home,t):
    phase=t*math.tau/8
    return home+np.radians([37*math.sin(phase),8*math.sin(2*phase),14*math.sin(phase)**2,
                           19*math.sin(phase)**2,27*math.sin(2*phase),-26*(1-math.cos(2*phase))])

def viewpoint(arm,t=0):
    yaw=.74+.29*math.sin(t*math.tau/8)
    return camera(arm.base+[.42*math.cos(yaw),.42*math.sin(yaw),.275+.035*math.sin(t*math.pi/2)],
                  arm.base+[0,.017,.14])


def telemetry(a,snap,running,index,wrist):
    q=np.array(snap.angles)[a.idx]
    return dict(angles=np.degrees(q).tolist(),running=running,index=index,wrist=wrist,
                time=snap.time_ns/1e9,fractions=((q-a.limits[:,0])/np.ptp(a.limits,axis=1)).tolist())


def run(root,video=False,frames=None):
    a=Arm()
    token=uuid4().hex
    folder=root.resolve()/token[:8]
    shots=folder/"frames"
    prepare(shots,SIZE[0]*SIZE[1],1,LIMIT)
    budget=LIMIT
    req=config(a.cfg,"forward_plus",token)
    print("RUN",folder,flush=True)
    controls=dict(keys=[],adjust=0,move=[0]*3,look=[0,0])
    t=0.
    index=i=0
    running=True
    wrist=False
    pose=viewpoint(a)
    old=None
    manual=a.home.copy()
    notice=""
    with connect(a.cfg,renderer="forward_plus",gameplay=True,timeout=20,diagnostics=folder/"faults.jsonl") as link:
        last=perf_counter()
        while frames is None or i<frames:
            now=perf_counter()
            elapsed=.04 if video else min(.05,max(.002,now-last))
            last=now
            for key in controls["keys"]:
                if key=="toggle":
                    running=not running
                    manual=a.data.qpos[a.idx].copy()
                elif key=="home":
                    running=False
                    manual=a.home.copy()
                    t=0.
                elif key in ("next","prev"):
                    index=(index+(1 if key=="next" else -1))%len(manual)
                elif key=="view":
                    wrist=False
                    pose=viewpoint(a)
                elif key=="wrist":
                    wrist=not wrist
            if controls["adjust"]:
                if running:
                    manual=a.data.qpos[a.idx].copy()
                    running=False
                manual[index]=np.clip(manual[index]+math.radians(35)*elapsed*controls["adjust"],*a.limits[index])
            n=round(elapsed/a.dt) if i else 0
            if running:
                t+=n*a.dt
            a.step(demo(a.home,t) if running else manual,n)
            if not wrist:
                pose=viewpoint(a,t) if video else fly(pose,controls,elapsed*.17)
            snap=a.observe(pose,wrist)
            dump=folder/f"{i:04d}.jpg" if video else ""
            play=settings(auto=video,dump=dump,notice=notice)
            play["dofbot"]=telemetry(a,snap,running,index,wrist)
            controls,shot,_=frame(link,snap,req,play)
            notice=""
            if shot:
                images,meta=shot
                if old is None or meta["tag"]["simulation_tick"]!=str(old.simulation_tick):
                    raise RuntimeError("unmatched shutter")
                meta["dofbot"]=dict(usd_sha256=a.spec["source_sha256"],joints=[a.model.joint(j).name for j in range(a.model.njnt)],
                                      q_rad=list(old.angles),dq_rad_s=list(old.velocities),mount="wrist" if old.preview==old.wrist else "free")
                name=meta["tag"]["request_id"].zfill(6)
                _,used=commit(shots,name,images,meta,budget)
                budget-=used
                notice="SAVED   /   "+name
            old=snap
            if controls["quit"]:
                break
            i+=1
    print("DONE",i,a.tick,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("captures/dofbot"))
    parser.add_argument("--video",action="store_true")
    parser.add_argument("--frames",type=int)
    args=parser.parse_args()
    if args.video and args.frames is None:
        args.frames=200
    run(args.out,args.video,args.frames)

