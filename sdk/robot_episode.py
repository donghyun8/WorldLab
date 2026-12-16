"""Sensor observations + actuator transitions for short P1-B demonstrations."""
import json
import os
from pathlib import Path
from time import time_ns
from uuid import uuid4

import mujoco as mj

from core.ipc import connect
from sdk.manipulator import Manipulator, trajectory
from sensors.camera import capture, digest, request
from sensors.episode import hashes, recover
from sensors.storage import commit, prepare
from spike_c import SIZE, CLIP


def camera_request(cfg,uid,camera):
    if camera not in ("preview","wrist"):
        raise ValueError("unknown camera")
    return dict(request(cfg,"forward_plus",uid,SIZE,CLIP,lit=True,binary=True,camera_id=camera),physical=True)


def observe(link,robot,req):
    s = robot.observe(req["tag"]["camera_id"])
    arrays,meta = capture(link,s,req)
    return dict(rgb=arrays["rgb"],depth_m=arrays["depth"],q=s.joints,dq=s.rates),arrays,meta


def boundary(r,phase):
    from sdk.grasp_task import state
    gt = state(r,phase)
    return dict(observation_tick=r.tick,time_ns=gt.pop("time_ns"),
                proprioception=dict(q=gt.pop("q"),dq=gt.pop("dq")),simulator_gt=gt)


def audit(path,staged=False):
    from sdk.grasp_task import state, measure
    path = Path(path)
    if path.name!=("episode.writing" if staged else "episode"):
        raise ValueError("unpublished")
    doc = json.loads((path/"episode.json").read_bytes())
    r = Manipulator(doc["scene"])
    cfg = r.cfg
    req = camera_request(cfg,doc["episode_id"],doc["camera"])
    rows = doc["observations"]
    if (doc["mujoco"]!=mj.__version__ or digest(cfg)!=doc["scene_hash"] or len(rows)<2
            or len(list(path.iterdir()))!=len(rows)+1 or doc["count"]!=len(rows)):
        raise ValueError("episode header")
    trace = []
    plan = iter(trajectory(r))
    phase = "initial"
    total = sum(1 for _ in trajectory(r))
    stride = r.sample//r.control
    if len(rows)!=1+(total+stride-1)//stride:
        raise ValueError("wrong sensor count")
    for i,row in enumerate(rows):
        frame = path/f"{i:05d}"
        if row["sha256"]!=hashes(frame) or set(row["sha256"])!={"frame.json","rgb.png","depth.png","instance_id.png"}:
            raise ValueError("frame integrity")
        meta = json.loads((frame/"frame.json").read_bytes())
        tag = dict(req["tag"],request_id=str(i+1),scene_revision=str(r.revision),simulation_tick=str(r.tick))
        if (meta["tag"]!=tag or meta["status"]!="committed" or meta["time_ns"]!=r.tick*r.dt_ns
                or meta["instances"]!=req["ids"] or row["observation_tick"]!=r.tick
                or any(digest(row[k])!=digest(v) for k,v in boundary(r,phase).items())):
            raise ValueError("state mismatch")
        if len(row["actions"])!=min(stride,max(0,total-i*stride)):
            raise ValueError("wrong action count")
        for cmd in row["actions"]:
            phase,q,g = next(plan)
            if cmd["action_apply_tick"]!=r.tick or cmd["phase"]!=phase:
                raise ValueError("action alignment")
            r.command(q,g)
            r.advance(lambda robot:trace.append(state(robot,phase)))
            if r.desired.tolist()!=cmd["command"] or r.data.ctrl.tolist()!=cmd["applied"]:
                raise ValueError("actuator replay")
        if i<len(rows)-2 and r.tick%r.sample:
            raise ValueError("off sampling grid")
    if next(plan,None) is not None or not trace:
        raise ValueError("truncated plan")
    result = measure(r,trace)
    if result!=doc["result"] or doc["termination"]!=reason(result):
        raise ValueError("task replay")
    return result


def reason(result):
    return "placed" if result["success"] else "failed_"+result["failed"][0]


def record(root,cfg=None,camera="wrist",budget=1024**3,monitor=None):
    from sdk.grasp_task import state, measure
    r = Manipulator(cfg)
    uid = uuid4().hex
    req = camera_request(r.cfg,uid,camera)
    root = Path(root)
    recover(root)
    run = root/uid
    run.mkdir(parents=True)
    owner = run/"owner.pid"
    owner.write_text(str(os.getpid()))
    tmp,path = run/"episode.writing",run/"episode"
    frames,trace = [],[]
    plan = list(trajectory(r))
    stride = r.sample//r.control
    count = 1+(len(plan)+stride-1)//stride
    try:
        prepare(tmp,count*SIZE[0]*SIZE[1],count,budget)
        with connect(r.cfg,renderer="forward_plus",worker=True,timeout=30) as worker:
            phase = "initial"
            for i in range(count):
                if monitor:
                    monitor(worker,r,i)
                _,arrays,meta = observe(worker,r,req)
                stamp = time_ns()
                name = f"{i:05d}"
                _,used = commit(tmp,name,arrays,meta,budget,validation="strict")
                budget -= used
                row = dict(**boundary(r,phase),observation_available_ns=stamp,inference_start_ns=None,
                           inference_end_ns=None,actions=[],sha256=hashes(tmp/name))
                frames.append(row)
                for phase,q,g in plan[i*stride:(i+1)*stride]:
                    start = r.tick
                    r.command(q,g)
                    r.advance(lambda robot:trace.append(state(robot,phase)))
                    row["actions"].append(dict(action_apply_tick=start,phase=phase,command=r.desired.tolist(),
                                               applied=r.data.ctrl.tolist()))
            if monitor:
                monitor(worker,r,count)
        result = measure(r,trace)
        doc = dict(episode_id=uid,camera=camera,count=count,scene=r.cfg,scene_hash=digest(r.cfg),
                   mujoco=mj.__version__,observations=frames,result=result,termination=reason(result))
        data = json.dumps(doc,allow_nan=False).encode()
        if len(data)>budget:
            raise OSError("episode quota")
        (tmp/"episode.json").write_bytes(data)
        audit(tmp,True)
        tmp.rename(path)
        return path
    finally:
        if tmp.exists():
            tmp.rename(run/"episode.aborted")
        owner.unlink(missing_ok=True)
