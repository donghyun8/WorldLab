"""Reproduce the native box anomaly and check the impulse on the right box."""
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from physics.world import World
from sdk.physical import contacts
from verify_physics import rig


def trace(out,case,collision):
    cfg,_,_ = rig(case,1,"Newton")
    cfg["physics"]["box_collision"] = collision
    world = World(cfg)
    d,m = world.data,world.model
    if case=="impact":
        d.qvel[0],d.qvel[6] = .7,-.3
    mj.mj_forward(m,d)
    # Isolated rigs have no visual asset IDs. Use geom indices as local keys.
    ids = {m.geom(i).name:i for i in range(m.ngeom)}
    impulse = np.zeros(3)
    peak = 0
    with (out/f"{case}_{collision}.jsonl").open("w") as file:
        for tick in range(1000):
            hits = contacts(world,ids)
            if hits:
                for c in hits:
                    peak = max(peak,-c["distance_m"])
                    if case=="impact":
                        sign = 1 if c["b"]=="box1" else -1
                        impulse += sign*np.array(c["force_on_b_N"])*m.opt.timestep
                file.write(json.dumps(dict(tick=tick,qpos=d.qpos.tolist(),contacts=hits))+"\n")
            mj.mj_step(m,d)
            mj.mj_forward(m,d)
    print(case,collision,"max penetration m",peak,"final xyz",d.qpos.reshape(-1,7)[:,:3])
    if case=="impact":
        momentum_change = .12*(d.qvel[6:9]-[-.3,0,0])
        print("right body impulse Ns",impulse,"delta momentum",momentum_change)
        np.testing.assert_allclose(impulse,momentum_change,atol=1e-9,rtol=0)


if __name__=="__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    trace(out,"stack","box")
    trace(out,"stack","convex")
    trace(out,"impact","convex")
