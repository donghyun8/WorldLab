"""Isolated P1-B USD build. Run with the project's .venv Python."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from physics import usd_block as block
from physics.materials import inertia
from physics.omx import scene
from sdk.manipulator import Manipulator
import numpy as np
from tools.usd.check_pins import check as pin_check


def check_report(path):
    row, = json.loads(path.read_bytes()).values()
    if (row["profile_id"]!=block.PROFILE or row["profile_version"]!=block.VERSION
            or row["simready_validate_version"]!="2026.10.0"
            or row["tier_versions"]["tier_core"]!="2026.10.0"):
        raise ValueError("wrong SimReady profile or version")
    features=row["features_summary"]
    if any(f["blocking_failure"] for f in features.values()):
        raise ValueError("blocking SimReady requirement")
    for key in block.CAPABILITIES:
        if features[key]["passed"] is not True:
            raise ValueError(f"required by WorldLab: {key} {features[key]}")


def decimal32(x):
    # Shortest round-trip decimal for the authored float32, never fixed decimal places.
    value=float(np.format_float_positional(np.float32(x),unique=True,trim="-"))
    if not np.isfinite(value) or float(np.float32(value))!=x:
        raise ValueError("invalid float32 field")
    return value


def compile_block(raw, sources):
    contact=raw["contact"]
    a,b,width,mid,power=contact["solimp"]
    t,d=contact["solref"]
    friction=raw["friction"]
    if (contact["condim"]!=6 or min(t,d,width,*raw["size_m"])<=0
            or not 0<a<=b<1 or not 0<mid<1 or power<1 or min(friction)<0):
        raise ValueError("invalid contact settings")
    prop=dict(shape="box", mass_kg=decimal32(raw["mass_kg"]),
              size_m=list(map(decimal32,raw["size_m"])),
              friction=[decimal32(friction[0]),*friction[1:]],
              color=raw["color"],semantic=raw["semantic"])
    if not np.array_equal(np.float32(inertia(prop)[:3]),raw["diagonal"]):
        raise ValueError("inertia disagrees with uniform cuboid")
    del prop["shape"]
    doc=dict(format=1, sources=sources, validation=[block.PROFILE,block.VERSION,*block.CAPABILITIES],
             prop=prop,contact=contact,fp32=dict(mass=raw["mass_kg"],extent=raw["size_m"],
                                                diagonal=raw["diagonal"],sliding=friction[0]))
    return dict(doc,sha256=block.digest(doc))


def run(cmd, log, timeout=120):
    env={k:v for k,v in os.environ.items() if k not in
         ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","PXR_PLUGINPATH_NAME")}
    env["PYTHONUTF8"]="1"
    with log.open("wb") as stream:
        result=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout,
                              cwd=ROOT,env=env)
    if result.returncode:
        raise RuntimeError(f"{log.name} exit {result.returncode}\n"+log.read_text(errors="replace")[-2200:])


def build(source, product, logs):
    """Publish a single JSON only after checking the same bytes in both USD providers."""
    logs.mkdir(parents=True,exist_ok=False)
    print("Evidence",logs,flush=True)
    snapshot=logs/"block"
    for name in block.FILES:
        dst=snapshot/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/name,dst)
    inputs=block.hashes(snapshot)
    pin_check(ROOT/"tools/usd/runtime.lock")
    for name in ("author","validation"):
        scripts=ROOT/".tools"/("usd-"+name)/"Scripts"
        lock=ROOT/"tools/usd"/(name+".lock")
        python=scripts/"python.exe"
        # Do not import either USD provider into the runtime process.
        run([python,"-I",ROOT/"tools/usd/check_pins.py",lock],logs/(name+"_pins.log"))
        run([python,"-I",ROOT/"tools/usd/inspect_block.py",snapshot/"block.usda",name,
             logs/(name+".json")],logs/(name+".log"))
    if (logs/"author.json").read_bytes()!=(logs/"validation.json").read_bytes():
        raise ValueError("USD providers disagree")
    report=logs/"simready.json"
    validator=ROOT/".tools/usd-validation/Scripts/simready-validate.exe"
    run([validator,"--profile",block.PROFILE,"--version",block.VERSION,
         "--output",report,snapshot/"block.usda"],logs/"simready.log")
    check_report(report)
    doc=compile_block(json.loads((logs/"validation.json").read_bytes()),inputs)
    temp=logs/"block.json"
    temp.write_text(json.dumps(doc,allow_nan=False,sort_keys=True,indent=2)+"\n",newline="\n")
    r=Manipulator(scene(temp,snapshot))
    (logs/"contact_pairs.json").write_text(json.dumps(r.cfg["contact_pairs"],indent=2))
    if inputs!=block.hashes(source) or inputs!=block.hashes(snapshot):
        raise RuntimeError("source changed during validation")
    product.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=product.parent) as scratch:
        staged=Path(scratch)/product.name
        shutil.copyfile(temp,staged)
        os.replace(staged,product)
    print(product,doc["sha256"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["build","verify"])
    p.add_argument("--logs",type=Path,default=ROOT/"outputs"/("usd-"+uuid.uuid4().hex))
    args=p.parse_args()
    folder=args.logs.resolve()
    if args.action=="build":
        build(block.SOURCE,block.PRODUCT,folder)
    else:
        from tools.usd.verify import verify
        verify(folder,build)
