"""Independent optical rays vs the payload and the actual occluding STL triangles."""
from functools import lru_cache
import json
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

from core.ipc import connect
from physics.omx import ASSETS,LINKS
from robot_mode import Panel
from sdk.robot_episode import camera_request,capture
from verify_omx import camera,fk


@lru_cache(maxsize=1)
def links():
    return [np.fromfile(f,dtype="(3,)f4,(3,3)f4,u2",offset=84)["f1"].astype(float)/1000
            for f in sorted((ASSETS/"omx_f").glob("*.stl"))]


def blocked(origin,rays,limit,ref):
    # Moller-Trumbore, with AABB culling of triangles outside the candidate frustum.
    hide = np.zeros(len(limit),bool)
    for name,tri in zip(LINKS,links(),strict=True):
        p,R = ref[name]
        eye = (origin-p)@R
        D = rays@R
        end = eye+D*limit[:,None]
        lo,hi = np.minimum(eye,end.min(0)),np.maximum(eye,end.max(0))
        valid = ((tri.max(1)>=lo)&(tri.min(1)<=hi)).all(1)
        if not valid.any():
            continue
        a,b,c = tri[valid].transpose(1,0,2)
        e,f = b-a,c-a
        n = np.cross(e,f)
        rel = eye-a
        for i,d in enumerate(D):
            det = -np.einsum("ij,j->i",n,d)
            inv = np.divide(1.,det,out=np.zeros_like(det),where=abs(det)>1e-16)
            u = np.einsum("ij,ij->i",rel,np.cross(d,f))*inv
            v = np.einsum("ij,j->i",np.cross(rel,e),d)*inv
            z = np.einsum("ij,ij->i",rel,n)*inv
            hide[i] |= np.any((u>=0)&(v>=0)&(u+v<=1)&(z>.05)&(z<limit[i]))
    return hide


def oracle(cfg,s,a,meta):
    origin,A = camera(cfg,s)
    T = np.eye(4)
    T[:3,:3],T[:3,3] = A,-A@origin
    extrinsic = np.max(abs(T-meta["T_optical_from_world"]))
    K = np.array([[480.,0,320],[0,480,240],[0,0,1]])
    if extrinsic>1e-6 or not np.allclose(meta["K"],K,atol=1e-9,rtol=0):
        raise AssertionError("calibration")
    obj = s.bodies[-1].pose
    x,y,z,w = obj.quat_xyzw
    U = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    R = np.eye(3)+2*(w*U+U@U)
    center = A@(obj.position_m-origin)
    half = np.array(cfg["objects"][-1]["size_m"])/2
    xy = (K@center)[:2]/center[2]
    grid = np.array([(u,v) for u in (-.6,0,.6) for v in (-.6,0,.6)])
    points = np.floor(xy+grid*480*half[:2]/center[2]).astype(int)
    uv = (points[:,None,:]+np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1]])).reshape(-1,2)
    rays = np.column_stack([uv+.5,np.ones(len(uv))])@np.linalg.inv(K).T@A
    o = (origin-obj.position_m)@R
    near,far = (-half-o)/(rays@R),(half-o)/(rays@R)
    dist = np.minimum(near,far).max(axis=1)
    valid = (dist>0)&(dist<=np.maximum(near,far).min(axis=1))
    valid &= ((uv>=0)&(uv<[640,480])).all(axis=1)
    hidden = blocked(origin,rays,dist,fk(cfg["omx"],s.joints))
    mask = (valid&~hidden).reshape(-1,5).all(axis=1)
    u,v = points[mask].T
    bad = int(np.count_nonzero(a["instance_id"][v,u]!=320))
    err = abs(a["depth"][v,u]-dist[::5][mask])
    return dict(visible_pixels=int((a["instance_id"]==320).sum()),wrong_id=bad,rays=len(err),
                occluded=int(hidden[::5].sum()),max_z_m=err.max(initial=0),tf_error=extrinsic)


def compare(cam):
    panel = Panel()
    panel.camera = cam
    panel.command("pick")
    r = panel.r
    cfg = dict(r.cfg,scene_revision=r.revision)
    shots,states = [],[]
    with connect(cfg,renderer="forward_plus",gameplay=True,timeout=30) as game:
        last = 0
        for i in [0,85,160,215,285,370,458,539,630,695,795,800]:
            if i:
                panel.advance(i-last)
            last = i
            states.append(r.observe(cam))
            _,shot,_ = panel.present(game,auto=True,trigger=bool(i))
            if i:
                shots.append(shot)
    req = camera_request(cfg,panel.uid,cam)
    rows = []
    with connect(cfg,renderer="forward_plus",worker=True,timeout=30) as link:
        for s,(game,prev) in zip(states[:-1],shots,strict=True):
            arrays,meta = capture(link,s,req)
            if prev["tag"]!=meta["tag"] or meta["time_ns"]!=s.time_ns:
                raise ValueError("wrong tick")
            diff = {k:int(np.count_nonzero(v!=game[k])) for k,v in arrays.items()}
            row = dict(tick=s.simulation_tick,diff=diff,**oracle(cfg,s,arrays,meta))
            print(cam,row,flush=True)
            rows.append(row)
    return rows


def check(rows):
    for cam in ("preview","wrist"):
        if len(rows[cam])!=11 or not sum(v["rays"] for v in rows[cam]):
            raise AssertionError("insufficient coverage")
        for v in rows[cam]:
            if v["wrong_id"] or v["max_z_m"]>.00005 or any(v["diff"].values()):
                raise AssertionError(v)


if __name__=="__main__":
    rows = {cam:compare(cam) for cam in ("preview","wrist")}
    Path(sys.argv[1]).write_text(json.dumps(rows,indent=2))
    check(rows)
