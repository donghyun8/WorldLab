"""Full RGB-D and contact episodes of U, A, B and C on one cluttered bench.

    python -m tools.w1.record_assets OUT

U, A and B must be placed. The low friction C must fail as it always did, and is still recorded.
"""

import json
import os
import sys
from pathlib import Path

from core.ipc import ROOT

sys.path.insert(0, str(ROOT / "tests"))
from test_w12 import layout

from sdk.episode_io import read_episode
from sdk.episodes import record

EXPECTED = {"as01_u": "placed", "as02_a": "placed", "as02_b": "placed", "as02_c": "time_limit"}


def main(out):
    os.environ["WORLDLAB_INTERACTIVE"] = "1"  # the sensor worker opens off screen
    rows = []
    for key, expected in EXPECTED.items():
        spec = layout(key, 0.5, others=[("as02_b", 0.16, 1.2), ("as02_c", 0.26, -0.9)])
        path = record(out, scene=spec, camera="wrist")  # publishing replays every step
        meta, obs, steps = read_episode(path)
        contacts = [c for s in steps for c in s["contacts"]]
        fingers = sum("obj_1" in (c["a"], c["b"]) and bool({"link6", "link7"} & {c["a"], c["b"]}) for c in contacts)
        rows.append(dict(asset=key, reason=meta["reason"], expected=expected, frames=len(obs),
                         contacts=len(contacts), finger_contacts=fingers, **meta["outcome"],
                         mib=round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20, 1),
                         path=path.as_posix()))
        print(json.dumps(rows[-1]), flush=True)
    good = all(r["reason"] == r["expected"] and r["finger_contacts"] for r in rows)
    (Path(out) / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf8")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
