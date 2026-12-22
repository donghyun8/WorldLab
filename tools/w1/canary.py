"""MJCF text hashes of the frozen paths, without machine paths. See checks/frozen_mjcf.json."""

import json
import sys
from hashlib import sha256
from pathlib import Path

from physics.omx import ROOT, assemble, scene
from tools.w1.equivalence import ASSETS
from verify_grasp import CASES, case


def text_hash(cfg):
    text = assemble(cfg).replace(str(ROOT), "$ROOT").replace("\\", "/")
    return sha256(text.encode()).hexdigest()


def hashes(packages):
    rows = {"nominal": text_hash(scene()), **{n: text_hash(case(n)) for n in CASES}}
    for name, (_, folder) in ASSETS.items():
        package = Path(packages) / folder
        rows[name] = text_hash(scene(package=package, grasp=name if "wall" in name else "center"))
    return rows


if __name__ == "__main__":
    print(json.dumps(hashes(sys.argv[1]), indent=1, sort_keys=True))
