"""Independent force balance and slip diagnostics from each archived physics tick."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np


def audit(file):
    with gzip.open(file,"rb") as f:
        cfg = json.loads(next(f))
        obj = cfg["objects"][-1]
        values = []
        for line in f:
            row = json.loads(line)
            normal = np.zeros(2)
            z = 0.
            for c in row["contacts"]:
                pair = (c["a"],c["b"])
                if "block" not in pair:
                    continue
                for j,name in enumerate(["link6","link7"]):
                    if name in pair:
                        normal[j] += np.dot(c["normal_a_to_b"],c["force_on_b_N"])
                        z += c["force_on_b_N"][2]*(1 if c["b"]=="block" else -1)
            values.append([row["tick"],row["phase"],row["xyz"][2],normal.sum(),
                           normal.min()>0,z,row["opening"],row["iterations"],*row["relative"]])
    t,phase,h,n,dual,z,g,iterations,x,y,v = map(np.asarray,zip(*values))
    grasp = phase=="grasp"
    hold = phase=="hold"
    lift = phase=="lift"
    xyz = np.stack([x,y,v],axis=1)
    rel = np.linalg.norm(xyz[lift]-xyz[grasp][-1],axis=1)
    ticks = t[lift&dual]
    maximum = h.max()
    return dict(grasp_vertical_N=z[grasp].mean(),grasp_bound_N=obj["friction"][0]*n[grasp].mean(),
                weight_N=obj["mass_kg"]*9.81,hold_vertical_N=z[hold].mean(),
                hold_opening_mm=1000*g[hold].mean(),lift_rel_mm=1000*rel.max(),
                last_lift_dual_tick=int(ticks[-1]) if len(ticks) else None,
                peak_tick=int(t[h.argmax()]),peak_to_hold_drop_mm=1000*(maximum-h[hold][-1]),
                hold_dual_fraction=dual[hold].mean(),solver_cap_ticks=int((iterations>=cfg["physics"]["iterations"]).sum()))


if __name__=="__main__":
    out = Path(sys.argv[1])
    data = {p.name.split(".jsonl")[0]:audit(p) for p in sorted(out.glob("*.jsonl.gz"))}
    (out/"balance.json").write_text(json.dumps(data,indent=2))
