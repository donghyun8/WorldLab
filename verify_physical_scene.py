"""Check an actual paused UI and pair the latched gameplay frames with worker frames."""
import json
from pathlib import Path
import sys

import numpy as np

from core.ipc import ProtocolError, connect
from physical_mode import Console, RENDERER
from sensors.camera import capture

TICKS = [0,40,60,100,115,165,176,179,180,192,242,250,350,800]


def ray_test(cfg,snap,arrays,meta):
    # Independent slab intersection. The spinner visual is an exact rectangular box.
    body = next(b for b in snap.bodies if b.name=="spinner")
    box = next(o for o in cfg["objects"] if o["id"]==body.name)
    half = np.array(box["size_m"])/2
    x,y,z,w = body.pose.quat_xyzw
    A = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    R = np.eye(3)+2*(w*A+A@A)
    T = np.linalg.inv(meta["T_optical_from_world"])
    origin = (T[:3,3]-body.pose.position_m)@R
    v,u = np.indices(arrays["depth"].shape)
    rays = np.stack([u+.5,v+.5,np.ones_like(u)],axis=-1)@np.linalg.inv(meta["K"]).T@T[:3,:3].T@R
    near,far = (-half-origin)/rays,(half-origin)/rays
    entry = np.minimum(near,far).max(axis=2)
    inside = (entry>0)&(entry<=np.maximum(near,far).min(axis=2))
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(inside,1),(3,3))
    interior = windows.all(axis=(-1,-2))
    mask = arrays["instance_id"]==box["instance_id"]
    bad = np.count_nonzero((interior&~mask)|(mask&~windows.any(axis=(-1,-2))))
    error = abs(arrays["depth"][interior]-entry[interior])
    if not error.size or bad or max(error)>.00005:
        raise ValueError(("ray check",error.size,bad,error.max(initial=0)))
    return dict(pixels=int(error.size),max_z_m=max(error),wrong_ids=int(bad))


def pose_error(snap,nodes):
    return max(float(np.max(abs(np.asarray(nodes[b.name][k])-v)))
               for b in snap.bodies for k,v in b.pose.godot().items())


def verify():
    ui = Console()
    lab = ui.lab
    initial = lab.snap
    shots,states,errors,counts = [],[],[],[]
    with connect(lab.cfg,renderer=RENDERER,gameplay=True,timeout=20) as link:
        ui.present(link,auto=True)
        for key,cmd in [("N","step"),("R","reset"),("E","+z"),("Z","rz"),("F","friction"),
                        ("Space","play"),("Space","play"),("R","reset")]:
            before = lab.snap
            info,_,metrics = ui.present(link,auto=True,key=key)
            if metrics or info["commands"]!=[cmd] or lab.snap!=before:
                raise ValueError(("paused controls",key,info))
            ui.command(cmd)
            if cmd=="step" and lab.world.tick!=1:
                raise ValueError("step")
            if lab.snap!=before:
                ui.present(link,auto=True)
        if lab.snap.bodies!=initial.bodies:
            raise ValueError("reset failed")
        ui.command("play")
        for tick in TICKS+[TICKS[-1]+1]:
            if tick:
                lab.step(tick-lab.world.tick)
                info,shot,_ = ui.present(link,auto=True,trigger=True)
                shots.append(shot)
            states.append(lab.snap)
            errors.append(pose_error(lab.snap,link.presented[0]["bodies"]))
            counts.append(lab.world.data.ncon)
        old = lab.snap
        ui.command("reset")
        ui.present(link,auto=True)
        try:
            link.apply(old)
        except ProtocolError:
            pass
        else:
            raise ValueError("stale accepted")
        lab.step(1)
        _,restored,_ = ui.present(link,auto=True,trigger=True)
        if not all(np.array_equal(a,restored[0][k]) for k,a in shots[0][0].items()):
            raise ValueError("reset images")
    cfg = lab.cfg.copy()
    cfg["scene_revision"] = states[0].scene_revision
    req = dict(ui.req,tag={k:shots[0][1]["tag"][k] for k in ui.req["tag"]},physical=True)
    rows = []
    with connect(cfg,renderer=RENDERER,worker=True,timeout=20) as worker:
        for tick,s,(game,previous),err,hits in zip(TICKS,states,shots,errors,counts,strict=False):
            arrays,meta = capture(worker,s,req)
            if (tick!=s.simulation_tick or previous["time_ns"]!=meta["time_ns"] or
                    any(previous["tag"][k]!=v for k,v in meta["tag"].items() if k!="request_id")):
                raise ValueError("state pairing")
            diff = {k:int(np.count_nonzero(a!=game[k])) for k,a in arrays.items()}
            row = dict(tick=tick,contacts=hits,game_pose=err,worker_pose=pose_error(s,meta["bodies"]),
                       differences=diff,**ray_test(cfg,s,arrays,meta))
            print(row,flush=True)
            rows.append(row)
    if len(rows)!=len(TICKS) or any(any(r["differences"].values()) for r in rows):
        raise ValueError("pass mismatch")
    return dict(gpu=meta["gpu"],reset=True,stale_rejected=True,paused=True,observations=rows)


if __name__=="__main__":
    Path(sys.argv[1]).write_text(json.dumps(verify(),indent=2))
