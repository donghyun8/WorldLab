"""Separate local v3 datasets prevent validation statistics entering training."""

import sys
from pathlib import Path

from experiments.bc_collect import index, split
from export_episodes import export, verify

if __name__ == "__main__":
    root = Path(sys.argv[1])
    groups = split(index(root))
    for group, profiles in (
        ("fixed", ["state_only"]),
        ("clean", ["privileged_state", "state_only", "privileged_history"]),
        ("val", ["privileged_state", "state_only", "privileged_history"]),
        ("mixed", ["privileged_state"]),
    ):
        paths = [root / r["path"] for r in groups[group]]
        for profile in profiles:
            dest = root / "v3" / group / profile
            print(group, profile, flush=True)
            if dest.exists():
                verify(paths, dest)
            else:
                export(paths, dest, profile, "validation" if group == "val" else "train")
