"""Short synchronous physical episodes, one frame per observation boundary."""
import json
import os
from pathlib import Path
from time import time_ns
from uuid import uuid4

import mujoco as mj

from core.ipc import connect
from sdk.physical import Lab
from sensors.camera import capture, digest
from sensors.episode import hashes, recover
from sensors.storage import commit, prepare
from spike_c import config


def request(cfg,episode):
    return dict(config(cfg,"forward_plus",episode),physical=True)


def audit(folder, *, staged=False):
    folder = Path(folder)
    if folder.name!=("episode.writing" if staged else "episode"):
        raise ValueError("unpublished episode")
    doc = json.loads((folder/"episode.json").read_bytes())
    lab = Lab(doc["scene"])
    req = request(lab.cfg,doc["episode_id"])
    rows = doc["observations"]
    if (doc["scene_hash"]!=digest(lab.cfg) or doc["mujoco"]!=mj.__version__
            or len(rows)!=doc["count"] or len(rows)<2 or len(list(folder.iterdir()))!=len(rows)+1):
        raise ValueError("episode header")
    for i,row in enumerate(rows):
        path = folder/f"{i:05d}"
        if row["sha256"]!=hashes(path) or set(row["sha256"])!={"frame.json","rgb.png","depth.png","instance_id.png"}:
            raise ValueError("frame integrity")
        meta = json.loads((path/"frame.json").read_bytes())
        if i:
            if row["action_apply_tick"]!=lab.world.tick:
                raise ValueError("wrong action interval")
            lab.step(row["observation_tick"]-lab.world.tick,row["xfrc_world"])
        elif row["action_apply_tick"] is not None or row["xfrc_world"]:
            raise ValueError("unexpected initial action")
        tag = dict(req["tag"],request_id=str(i+1),scene_revision=str(lab.world.revision),
                   simulation_tick=str(lab.world.tick))
        if (meta["tag"]!=tag or meta["status"]!="committed" or meta["instances"]!=req["ids"]
                or row["observation_tick"]!=lab.world.tick or row["time_ns"]!=lab.snap.time_ns
                or meta["time_ns"]!=row["time_ns"] or row["ctrl"]!=[]
                or digest(row["simulator_gt"])!=digest(lab.ground_truth())):
            raise ValueError("state replay failed")
    return len(rows)


def record(out,intervals,cfg=None,budget=1024**3):
    """intervals contains (step count, {body: [Fx,Fy,Fz,Tx,Ty,Tz]}) pairs."""
    intervals = list(intervals)
    if not intervals:
        raise ValueError("empty episode")
    lab = Lab(cfg)
    uid = uuid4().hex
    req = request(lab.cfg,uid)
    root = Path(out)
    recover(root)
    run = root/uid
    run.mkdir(parents=True)
    owner = run/"owner.pid"
    owner.write_text(str(os.getpid()))
    tmp,dest = run/"episode.writing",run/"episode"
    rows = []
    count = len(intervals)+1
    try:
        prepare(tmp,req["width"]*req["height"]*count,count,budget)
        with connect(lab.cfg,renderer="forward_plus",worker=True,timeout=20) as link:
            for i,(n,loads) in enumerate([(0,{})]+intervals):
                start = lab.world.tick if i else None
                if i:
                    lab.step(n,loads)
                arrays,meta = capture(link,lab.snap,req)
                available = time_ns()
                name = f"{i:05d}"
                _,used = commit(tmp,name,arrays,meta,budget,validation="strict")
                budget -= used
                rows.append(dict(observation_tick=lab.world.tick,time_ns=lab.snap.time_ns,
                    observation_available_ns=available,inference_start_ns=None,inference_end_ns=None,
                    action_apply_tick=start,xfrc_world=lab.applied,ctrl=[],simulator_gt=lab.ground_truth(),
                    sha256=hashes(tmp/name)))
        index = json.dumps(dict(episode_id=uid,scene=lab.cfg,scene_hash=digest(lab.cfg),
            mujoco=mj.__version__,count=count,observations=rows),allow_nan=False).encode()
        if len(index)>budget:
            raise OSError("episode quota")
        (tmp/"episode.json").write_bytes(index)
        audit(tmp,staged=True)
        tmp.rename(dest)
        return dest
    finally:
        if tmp.exists():
            tmp.rename(run/"episode.aborted")
        owner.unlink(missing_ok=True)
