"""Reference from the independent vendor URDF, never from compiled MuJoCo transforms."""
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from physics.omx import ASSETS, LINKS, target
from sdk.manipulator import Manipulator

URDF = ET.parse(ASSETS/"omx_f.urdf")
TCP = "end_effector_link"


def fk(p,q):
    joints = {"joint"+str(i+1):x for i,x in enumerate(q[:5])}
    joints.update(gripper_joint_1=q[5],gripper_joint_2=q[6])
    frames = {"world":(np.array(p["base_m"]),np.eye(3))}
    pending = URDF.findall("joint")
    while pending:
        n = len(pending)
        for j in pending.copy():
            parent = j.find("parent").get("link")
            if parent not in frames:
                continue
            pos,R = frames[parent]
            origin = j.find("origin")
            if any(map(float,origin.get("rpy").split())):
                raise ValueError("unexpected URDF rotation")
            xyz = pos+R@np.fromstring(origin.get("xyz"),sep=" ")
            if j.get("type")!="fixed":
                x,y,z = np.fromstring(j.find("axis").get("xyz"),sep=" ")
                K = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
                angle = joints[j.get("name")]
                R = R@(np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*K@K)
            frames[j.find("child").get("link")] = (xyz,R)
            pending.remove(j)
        if len(pending)==n:
            raise ValueError("URDF tree")
    return frames


def camera(cfg,s):
    if s.camera_id=="wrist":
        ref = fk(cfg["omx"],s.joints)
        hand,R = ref["link5"]
        pos = hand+R@cfg["omx"]["wrist_m"]
        f = ref[TCP][0]-pos
        up = R[:,2]
    else:
        pos = np.array(cfg["preview"]["position_m"])
        f = cfg["preview"]["target_m"]-pos
        up = np.array([0.,0.,1.])
    f /= np.linalg.norm(f)
    right = np.cross(f,up)
    right /= np.linalg.norm(right)
    return pos,np.stack([right,np.cross(f,right),f])


def validate():
    r = Manipulator()
    rng = np.random.default_rng(613)
    errors = dict(position=0.,rotation=0.,jac_xyz=0.,jac_omega=0.,ik=0.,camera=0.,opening=0.)
    def check(key,diff):
        errors[key] = max(errors[key],float(np.max(abs(diff))))
    samples = [np.zeros(7),*r.limits.T,*np.eye(7)*.2,*-np.eye(7)*.2,*rng.uniform(*r.limits.T,(64,7))]
    for q in samples:
        # Isolated kinematics fixture only, no stepping or grasp state.
        r.data.qpos[r.qadr] = q
        mj.mj_forward(r.model,r.data)
        ref = fk(r.p,q)
        for name in (*LINKS,TCP):
            body = r.data.body(name)
            check("position",body.xpos-ref[name][0])
            check("rotation",body.xmat.reshape(3,3)-ref[name][1])
        tips = [ref[k][0]+ref[k][1]@[.065,v,0] for k,v in [("link6",-.00915),("link7",.00915)]]
        check("opening",np.array(r.opening()-(tips[0]-tips[1])@ref["link5"][1][:,1]))
        pos,A = camera(r.cfg,r.observe("wrist"))
        cam = r.data.camera("wrist")
        check("camera",cam.xpos-pos)
        check("camera",cam.xmat.reshape(3,3)-A.T@[ [1,0,0],[0,-1,0],[0,0,-1] ])
        J,W = np.zeros((2,3,r.model.nv))
        mj.mj_jacBody(r.model,r.data,J,W,r.model.body(TCP).id)
        h = 1e-6
        for axis,dof in zip(np.eye(7),r.dadr):
            lo,hi = [fk(r.p,q+delta*axis)[TCP] for delta in (-h,h)]
            omega = ((hi[1]-lo[1])/(2*h))@ref[TCP][1].T
            check("jac_xyz",(hi[0]-lo[0])/(2*h)-J[:,dof])
            check("jac_omega",np.array([omega[2,1],omega[0,2],omega[1,0]])-W[:,dof])
    for h in np.linspace(.02,.103,10):
        for side in (True,False):
            goal = target(r.p,side,h)
            xyz,R = fk(r.p,np.r_[r.ik(goal),0,0])[TCP]
            check("ik",xyz-goal)
            check("rotation",R[:,0]-[0,0,-1])
    r.reset()
    old = r.desired.copy()
    for bad in [dict(xyz=[2,3,4]),dict(xyz=np.array(r.p["base_m"])+[-.01125,0,.1]),
                dict(grip=2),dict(q=[0,0,0,np.nan,0])]:
        try:
            r.command(**bad)
        except ValueError:
            if not np.array_equal(old,r.desired):
                raise AssertionError("rejected command changed target")
        else:
            raise AssertionError("invalid target accepted")
    if any(v> (1e-5 if k.startswith("jac") else 1e-6) for k,v in errors.items()):
        raise AssertionError(errors)
    return dict(samples=len(samples),ik_targets=20,rejected=4,maxima=errors)


def singularity():
    """Pure kinematics only. Some mathematical targets are below the worktop."""
    r = Manipulator()
    rows = []
    for tilt in (.3,-.1):
        for gap in (.001,.00001,1e-8,0.,-.001):
            L = np.hypot(.0415,.11315)+.162-gap
            xyz = r.p["base_m"]+np.array([-.01125+L*np.cos(tilt),-.0016,
                                          .0975+L*np.sin(tilt)-.0287-.09193])
            row = dict(radial_margin_m=gap,tilt=tilt)
            try:
                q = r.ik(xyz)
                err = np.linalg.norm(fk(r.p,np.r_[q,0,0])[TCP][0]-xyz)
                if gap<=0 or err>.0001:
                    raise AssertionError("near singularity")
                row.update(q=q.tolist(),position_error_m=err)
            except ValueError as error:
                row["rejected"] = str(error)
            rows.append(row)
    return rows


if __name__=="__main__":
    result = validate()
    print(result)
    result['singularity'] = singularity()
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2))
