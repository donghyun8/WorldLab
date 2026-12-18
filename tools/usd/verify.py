"""Independent build/replay versus the archived pre-USD release. CPU only."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import mujoco as mj

from physics import omx, usd_block
from sdk.manipulator import Manipulator
from verify_grasp import CASES, case, trial


def experiment(folder):
    def fresh():
        return omx.scene(folder/"block.json",folder/"build/block")
    results={}
    normal=Manipulator(fresh())
    for name in [f"repeat{i}" for i in range(5)]+CASES:
        if name.startswith("repeat"):
            r=normal
            if name!="repeat0":
                r.reset()
        else:
            r=Manipulator(case(name,fresh()))
        m=r.model
        (folder/(name+".pairs.json")).write_text(json.dumps(r.cfg["contact_pairs"],indent=2))
        obj=r.obj
        # Independent rectangular-solid reference in principal coordinates.
        x,y,z=obj["size_m"]
        mass=obj["mass_kg"]
        expected=mass/12*np.array([y*y+z*z,x*x+z*z,x*x+y*y])
        if m.body("block").mass[0]!=mass:
            raise ValueError("compiled mass")
        np.testing.assert_allclose(np.sort(m.body("block").inertia),np.sort(expected),rtol=1e-12,atol=0)
        np.testing.assert_array_equal(m.body("block").ipos,[0.,0.,0.])
        if m.npair!=len(r.cfg["contact_pairs"]) or any(m.geom_priority):
            raise ValueError("unexpected pairs or priorities")
        for event in r.cfg["contact_pairs"]:
            ids={m.geom(n).id for n in event["geoms"]}
            i,=[i for i in range(m.npair) if {m.pair_geom1[i],m.pair_geom2[i]}==ids]
            for k in ("dim","friction","solref","solimp"):
                np.testing.assert_array_equal(getattr(m,"pair_"+k)[i],event["condim" if k=="dim" else k])
        result=trial(r,folder,name)
        if any(r.data.warning.number):
            raise AssertionError("MuJoCo warning")
        result["mjcf_sha256"]=sha256(omx.assemble(r.cfg).encode()).hexdigest()
        if result["ticks"]!=r.tick or not r.tick:
            raise AssertionError("missing state")
        results[name]=result
        (folder/"results.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    return results


def compare(a,b,reference):
    if set(a)!=set(b) or set(a)!=set(reference) or len(a)!=23:
        raise ValueError("incomplete comparison")
    checks={}
    for name,old in reference.items():
        row=a[name]
        delta={key:abs(row[key]-old[key]) for key in ("peak_lift_mm","final_error_mm")}
        hashes=all(row[k]==b[name][k] for k in
                   ("motion_sha256","mjcf_sha256","trajectory_sha256","ticks"))
        outcome=all(row[k]==old[k]==b[name][k] for k in ("failed","success"))
        reset=(not name.startswith("repeat") or
               (row==a["repeat0"] and row["success"] and row["peak_depth_mm"]<=2.
                and row["hold_depth_mm"]<=.5))
        checks[name]=dict(delta_mm=delta,hashes=hashes,outcome=outcome,reset=bool(reset),
                          passed=bool(hashes and outcome and reset and row==b[name] and max(delta.values())<=.5))
    return checks


def verify(folder,build):
    reference=json.loads((omx.ROOT/"tests/fixtures/p1b_reference.json").read_bytes())
    runs=[folder/"a",folder/"b"]
    for run in runs:
        build(usd_block.SOURCE,run/"block.json",run/"build")
        if (run/"block.json").read_bytes()!=usd_block.PRODUCT.read_bytes():
            raise ValueError("rebuild changed the runtime product")
    with ProcessPoolExecutor(max_workers=2) as pool:
        a,b=pool.map(experiment,runs)
    checks=compare(a,b,reference["cases"])
    failures=[k for k,v in checks.items() if not v["passed"]]
    summary=dict(reference=reference["sha256"],mujoco=mj.__version__,
                 product_sha256=sha256(usd_block.PRODUCT.read_bytes()).hexdigest(),
                 success=sum(v["success"] for v in a.values()),failures=failures,checks=checks)
    (folder/"comparison.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    if failures:
        raise AssertionError(f"L4: {failures}")
    print("23 cases equivalent and deterministic",flush=True)
