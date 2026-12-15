"""One staged episode. Frames become public together only after a full replay."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import psutil
from PIL import Image

from physics.world import World
from physics.control import Vision, state_control
from sensors.camera import request, digest
from sensors.storage import commit, prepare
from verify_e import check, require


def json_state(s):
    return json.loads(json.dumps(asdict(s.arm),allow_nan=False))


def hashes(folder):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}


def recover(out):
    for tmp in out.glob("*/episode.writing"):
        owner = tmp.parent/"owner.pid"
        if owner.exists() and psutil.pid_exists(int(owner.read_text())):
            continue
        tmp.rename(tmp.with_suffix(".aborted"))


class Episode:
    def __init__(self, path, cfg, req, steps, stride, policy, revision):
        self.dest = Path(path)
        self.tmp = path.with_name(path.name+".writing")
        self.cfg = cfg
        self.budget = 8*1024**3
        self.rows = []
        robot = cfg["robot"]
        self.header = dict(**req["tag"], model_version=robot["version"], robot_id=robot["id"],
                           scene_hash=digest(cfg), scene_revision=revision, control="synchronous", stride=stride, steps=steps,
                           timestep_ns=cfg["timestep_ns"], policy=policy, wall_start_ns=time.time_ns(),
                           size=[req["width"],req["height"]], clip=[req["near_m"],req["far_m"]])

    def __enter__(self):
        if self.dest.exists():
            raise FileExistsError(self.dest)
        self.tmp.mkdir()
        frames = self.header["steps"]+1
        prepare(self.tmp, int(np.prod(self.header["size"]))*frames, frames, self.budget)
        return self

    def append(self, row, arrays, meta):
        name = f"{len(self.rows):05d}"
        _, used = commit(self.tmp,name,arrays,meta,self.budget)
        self.budget -= used
        row["sha256"] = hashes(self.tmp/name)
        self.rows.append(row)

    def __exit__(self, kind, exc, tb):
        try:
            if exc is None:
                doc = dict(self.header,observations=self.rows)
                index = json.dumps(doc,allow_nan=False).encode()
                if len(index)>self.budget:
                    raise OSError("episode quota exceeded")
                (self.tmp/"episode.json").write_bytes(index)
                self.audit = audit(self.tmp,self.cfg,staged=True)
                self.tmp.rename(self.dest)
                return
        finally:
            if self.tmp.exists():
                self.tmp.rename(self.tmp.with_suffix(".aborted"))


def audit(folder,cfg,staged=False):
    require(staged or folder.suffix not in (".writing",".aborted"),"unpublished episode")
    doc = json.loads((folder/"episode.json").read_bytes())
    robot = cfg["robot"]
    require(doc["scene_hash"]==digest(cfg) and doc["robot_id"]==robot["id"] and
            doc["model_version"]==robot["version"] and doc["timestep_ns"]==cfg["timestep_ns"],"model")
    n = doc["steps"]
    rows = doc["observations"]
    require(n>0 and len(rows)==n+1 and len(list(folder.iterdir()))==n+2,"episode length")
    replay = World(cfg,doc["camera_id"])
    s = replay.observe()
    vision = Vision(s.arm.q)
    require(doc["policy"] in ("vision","state"),"policy")
    req = request(cfg,"forward_plus",doc["episode_id"],doc["size"],doc["clip"],modes=doc["modalities"],
                  binary=True,lit=True,camera_id=doc["camera_id"])
    require(all(doc[k]==v for k,v in req["tag"].items()),"header")
    errors = []
    prev = -1
    for i,row in enumerate(rows):
        path = folder/f"{i:05d}"
        require(row["sha256"]==hashes(path),"corrupted frame")
        meta = json.loads((path/"frame.json").read_bytes())
        if i==0:
            first = int(meta["tag"]["request_id"])
        tick = i*doc["stride"]
        tag = dict(req["tag"],request_id=str(first+i),scene_revision=str(doc["scene_revision"]),simulation_tick=str(tick))
        require(meta["tag"]==tag and meta["status"]=="committed" and meta["instances"]==req["ids"]
                and meta["profile"]==req["profile"] and set(meta["sensor"]["passes"])==set(doc["modalities"])
                and all(p["tag"]==tag for p in meta["sensor"]["passes"].values()),"sensor transaction")
        require(tick==row["observation_tick"]==row["simulation_tick"]==s.simulation_tick and
                meta["time_ns"]==row["time_ns"]==s.time_ns and
                row["observation_available_ns"]>prev and row["state"]==json_state(s),"state/time replay")
        arrays = {}
        for k in doc["modalities"]:
            with Image.open(path/(k+".png")) as image:
                require(list(image.size)==doc["size"],"resolution")
                arrays[k] = np.array(image)
                require(arrays[k].dtype==(np.uint8 if k=="rgb" else np.uint16),"PNG type")
        errors.append(check(robot,row["state"],meta,arrays))
        if i==n:
            require("transition" not in row,"extra action")
            break
        t = row["transition"]
        require(t["next"]==i+1 and t["action_apply_tick"]==tick and
                t["end_exclusive"]==tick+doc["stride"] and t["done"]==(i==n-1) and
                t["reason"]==("horizon" if i==n-1 else None),"action interval")
        require(row["observation_available_ns"]<=t["inference_start_ns"]<=t["inference_end_ns"]<=t["applied_ns"],"wall ordering")
        prev = t["applied_ns"]
        cmd = (vision(i,arrays["rgb"])[0] if doc["policy"]=="vision"
               else state_control(i,s.arm.q,s.arm.dq))
        require(cmd.tolist()==t["command_rad"] and replay.drive(cmd)==t["applied_rad"],"action replay")
        s = replay.observe(doc["stride"])
    return dict(replayed=n,**{key:max(e[key] for e in errors) for key in ("fk","extrinsic","node","continuous","raster")})

if __name__=="__main__":
    import argparse
    from core.scene import load
    parser = argparse.ArgumentParser()
    parser.add_argument("episode",type=Path)
    print(json.dumps(audit(parser.parse_args().episode,load(Path(__file__).parents[1]/"scenes/robot.json"))))

