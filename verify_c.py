"""Reopen recorded Studio shutters and compare a fresh, deterministic worker replay."""
import argparse
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
from PIL import Image
from core import scene
from core.ipc import connect
from physics.world import World
from sensors.camera import capture
from sensors.storage import millimetres
from spike_c import STUDIO, config, frame, tour, settings

def check(directory, dest):
    dest.mkdir(parents=True,exist_ok=True)
    cfg=scene.load(STUDIO)
    world=World(cfg)
    with connect(cfg,renderer="forward_plus",worker=True,timeout=20) as link:
        for index in [145,179,214]:
            name=f"{index+1:06d}"
            path=directory/"frames"/name
            m=json.loads((path/"frame.json").read_bytes())
            tag=m["tag"]
            tick=int(tag["simulation_tick"])
            assert tick==21*(index+1) and tag==m["presented"]["tag"]
            snap=replace(world.observe(tick-world.tick),preview=tour(index))
            im,replay=capture(link,snap,config(cfg,"forward_plus",tag["episode_id"]))
            for k in ("profile","K","T_optical_from_world","time_ns","instances"):
                assert replay[k]==m[k]
            for k in ("simulation_tick","episode_id","camera_id","calibration_id","render_profile_id","modalities"):
                assert tag[k]==replay["tag"][k]
            for k,arr in im.items():
                expected=millimetres(arr) if k=="depth" else arr
                with Image.open(path/(k+".png")) as png:
                    assert np.array_equal(np.array(png),expected),k
            canvas=np.array(Image.open(directory/"video"/f"{index:04d}.png"))
            assert canvas.shape==(1080,1920,3)
            if index==145:
                assert np.array_equal(canvas[60:1020,320:1600],im["rgb"].repeat(2,0).repeat(2,1))
            np.save(dest/(name+"-worker-z-m.npy"),im["depth"])
            print("TOUR_REPLAY",index,tick,"RGB/ID/mm mismatch 0",flush=True)
    for method in ("forward_plus","mobile"):
        for quality in ("base","high"):
            with connect(cfg,renderer=method,gameplay=True,timeout=20) as link:
                req=config(cfg,method,"compare")
                w=World(cfg)
                for j in [0,1,8,108,350]:
                    snap=replace(w.observe((j+1)*21-w.tick),preview=tour(j))
                    outfile=dest/f"{method}-{quality}-{j}.png" if j>=8 else ""
                    info,shot,_=frame(link,snap,req,settings(True,quality,dump=outfile))
                    assert shot is None and info["reads"]==0
                print("SCREEN",method,quality,info["size"],info["msaa"],info["ssao"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    check(a.directory.resolve(),a.dest.resolve())
