"""Fixed paired robustness sweeps. Keep every exposure, including zero visibility."""
from pathlib import Path
import json
import sys
import time

import numpy as np
from experiments.collect_e import (Plan, LABELS, SEED, Inventory, layout, capture,
                                    look, spherical, record, publish, event)


def sweep(root,j,variable):
    target=LABELS[j%3][0]
    other="drum_14" if target!="drum_14" else "sample_13"
    doc=layout(root,60+j)
    objects=doc["objects"]
    # Lift the target and occluder in the zero-gravity workspace. Move spare
    # objects out of the sight line. The occluder travels along world Y.
    center=np.array([-.77,-1.19,1.09])
    objects[target]["position_m"]=center.tolist()
    for k,y in zip([k for k in objects if k not in (target,other)],[-.48,.48]):
        objects[k]["position_m"]=[-.94,-1.19+y,1.075]
    occluding=variable=="occlusion"
    elev=12+3*(j//3) if occluding else 31+11*(j//3)
    angle=180 if occluding else 165+15*(j//3)
    pos=center+(.65 if occluding else 1.12)*spherical(angle,elev)
    blocker=center+(pos-center)*(.33/abs(pos[0]-center[0]))
    if not occluding:
        blocker[1]=center[1]+.285
        blocker[0]=-.79
        blocker[2]=1.075
    objects[other]["position_m"]=blocker.tolist()
    doc["camera"]=record(look(pos,center))
    kw=dict(mode="condition",variable=variable)
    if variable=="view":
        # Orbit uses the same frozen layout with only the azimuth varying.
        kw=dict(mode="orbit",distance=(1.12,1.12),azimuth=(0.,270.),elevation=(elev,elev))
    p=Plan(name=f"probe_{j}_{variable}",target=target,other=other,count=13,
           seed=SEED+100+5*j+["occlusion","sun","distance","yaw","view"].index(variable),
           group=f"probe-{j}",include_negatives=True,width=320,height=240,labels=LABELS,
           shift=(-.24,.24),sun=(0.,7.2),yaw=(60.,180.),**({"distance":(.45,2.25)} if variable=="distance" else {}),**kw)
    return p,doc


def probes(root):
    for j in range(6):
        for v in ["occlusion","sun","distance","yaw","view"]:
            capture(root,*sweep(root,j,v))
    t=time.perf_counter()
    inv=Inventory(root/"probes.db")
    inv.rebuild(*list((root/"raw").glob("probe_*")))
    assert not inv.errors() and inv.count()==390
    rows=inv.rows("SELECT fid,rgb,checksum,name,idx,pixels FROM frames JOIN collections USING(cid) "
                  "JOIN objects USING(fid) WHERE entity=target ORDER BY name,idx")
    base=Inventory(root/"base.db")
    assert not {r["rgb"] for r in rows}.intersection(r["rgb"] for r in base.rows("SELECT rgb FROM frames"))
    for j in range(6):
        v=[r["pixels"] for r in rows if r["name"]==f"probe_{j}_occlusion"]
        assert v[0]==v[-1]==max(v)>0 and min(v)<max(v)
        print("area",j,v)
    publish(root/"probes-lock.json",rows)
    event(root,"lock_probes",t,n=len(rows))


if __name__=="__main__":
    probes(Path(sys.argv[1]))
