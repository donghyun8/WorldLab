"""P1-B continuous physics trace. No GT is used to compute the trajectory."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from physics.omx import scene
from sdk.grasp_task import state, measure
from sdk.manipulator import Manipulator, trajectory


def trial(r,out,name):
    rows = []
    motion = sha256()
    def sample(w):
        motion.update(w.data.qpos.tobytes()+w.data.qvel.tobytes())
        rows.append(state(w,phase))
    for phase,q,g in trajectory(r):
        q[4] += r.p.get("test_roll_rad",0.)
        r.command(q,g)
        r.advance(sample)
    result = measure(r,rows)
    digest = sha256()
    with gzip.open(out/(name+".jsonl.gz"),"wb",compresslevel=1) as f:
        f.write(json.dumps(r.cfg).encode()+b"\n")
        for a in rows:
            line = json.dumps(a,allow_nan=False,separators=(",",":")).encode()+b"\n"
            digest.update(line)
            f.write(line)
    result["trajectory_sha256"] = digest.hexdigest()
    result["motion_sha256"] = motion.hexdigest()
    result["ticks"] = len(rows)
    print(name,result["failed"],*[round(result[k],3) for k in
          ("peak_lift_mm","slip_mm","final_error_mm","peak_depth_mm","hold_depth_mm")],flush=True)
    return result


def case(name, cfg=None):
    if cfg is None:
        cfg = scene()
    obj,p = cfg["objects"][-1],cfg["omx"]
    if name=="hull":
        p["segmented"] = False
    elif name.startswith("mass"):
        obj["mass_kg"] = float(name[4:])
    elif name.startswith("mu"):
        obj["friction"] = [float(name[2:]),.00001,.00001]
    elif name.startswith("width"):
        obj["size_m"][1] = float(name[5:])
    elif name.startswith("offset"):
        p["approach_bias_m"] = float(name[6:])
    elif name.startswith("torque"):
        p["grip_Nm"] = float(name[6:])
    elif name.startswith("roll"):
        p["test_roll_rad"] = float(name[4:])
    elif name.startswith("speed"):
        p["speed"] = float(name[5:])
    elif name.startswith(("CG","Newton")):
        solver,dt = name.split("_")
        cfg["physics"]["solver"] = solver
        cfg["timestep_ns"] = int(float(dt)*1e6)
    else:
        raise ValueError(name)
    return cfg


CASES = ["hull","mass0.15","mass0.4","mu0.08","mu0.02","width0.018","width0.085",
         "offset0.012","offset0.055","torque0.03","torque0.007","speed4","speed12",
         "Newton_0.5","CG_1","CG_0.5","roll0.26","roll0.78"]


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    results = {}
    normal = Manipulator()
    for i in range(5):
        if i:
            normal.reset()
        results[f"repeat{i}"] = trial(normal,out,f"repeat{i}")
    for name in CASES:
        results[name] = trial(Manipulator(case(name)),out,name)
        (out/"results.json").write_text(json.dumps(results,indent=2))
    ref = results["repeat0"]
    if (not ref["success"] or ref["peak_depth_mm"]>.002*1000 or ref["hold_depth_mm"]>.5
            or any(results[f"repeat{i}"]!=ref for i in range(1,5))):
        raise AssertionError("nominal grasp or replay")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
