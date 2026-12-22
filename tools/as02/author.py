"""Set the nominal mat interface in official USD-002 material fields."""

import json
import sys
from pathlib import Path

import usdex.core
from pxr import Usd

if usdex.core.version() != "3.1.0":
    raise ValueError("USD Exchange version")
folder = Path(sys.argv[1])
row = json.loads((folder / "interface.json").read_bytes())
slide, _, spin, roll, _ = row["values"]
stage = Usd.Stage.Open(str(folder / "payload.usda"))
root = stage.GetDefaultPrim()
mat = root.GetChild("Material")
mat.GetAttribute("physics:dynamicFriction").Set(slide)
mat.GetAttribute("semantics:labels:material").Set([row["surface"]])
stage.GetRootLayer().Save()
runtime = Usd.Stage.Open(str(folder / "runnables/physics/mujoco.usda"))
material = runtime.GetPrimAtPath("/Payload/Material")
material.GetAttribute("mjc:torsionalfriction").Set(spin)
material.GetAttribute("mjc:rollingfriction").Set(roll)
runtime.GetRootLayer().Save()
