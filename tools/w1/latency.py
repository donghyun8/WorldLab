"""Run latency and visible transitions of the bench in one real Godot window.

    python -m tools.w1.latency OUT.json

A flicker is a drawn frame that resembles neither the picture before nor after a change.
The same edit without the held frame is the control that proves the detector works.
"""

import base64
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from core.ipc import ROOT

sys.path.insert(0, str(ROOT / "tests"))
from bench_probe import studio as window

from sdk import scene_task
from sdk.workbench import EDIT, RUN, Workbench
from studio import Studio

LEVELS = 4.0  # mean grey levels of 255. Fixed before the first measurement.
REPEATS = 3


def frames(file):
    rows = json.loads(Path(file).read_text())
    images = [np.frombuffer(base64.b64decode(r[1]), np.uint8).astype(float) for r in rows]
    return np.array([r[0] for r in rows]) / 1000, np.array(images)


def judge(file):
    at, images = frames(file)
    to_first = np.abs(images - images[0]).mean(1)
    to_last = np.abs(images - images[-1]).mean(1)
    odd = np.minimum(to_first, to_last)
    return {"frames": len(images), "flicker_frames": int((odd > LEVELS).sum()),
            "worst_level": round(float(odd.max()), 2),
            "longest_gap_ms": round(float(np.diff(at).max()), 1)}


def film(player, name, action, folder, settle=12):
    player.do("film")
    player.tick(4)
    action()
    player.tick(settle)
    file = Path(folder) / (name + ".json")
    player.do("cut", str(file))
    return judge(file)


def main(out):
    folder = Path(tempfile.mkdtemp(prefix="wl-latency-"))
    scene_task.RUNS = folder / "runs.jsonl"
    app = Studio(folder / "session")
    ui = app.bench = Workbench(folder / "scenes", folder / "episodes")
    result = {"flicker_level": LEVELS, "runs": [], "transitions": {}}
    with pytest.MonkeyPatch.context() as patch, window(app, folder, patch, film=True) as player:
        app.switch(player.link, "bench")
        player.tick(3)

        def add(key="as02_a"):
            player.do("asset", key)
            player.do("press", "add")

        def start():
            player.do("key", "Space", n=1)
            player.until(lambda: ui.state == RUN)
            player.tick(2)
            player.do("key", "Space")

        def stop():
            player.do("key", "R")
            assert ui.state == EDIT

        def runs(count):
            scene_task._checked.cache_clear()
            for _ in range(REPEATS):
                start()
                result["runs"].append(dict(objects=count, **{
                    k: round(ui.timing[k], 1) for k in ("check_ms", "compile_ms", "start_ms")}))
                stop()

        add()
        runs(1)
        table = result["transitions"]
        table["control_add_without_held_frame"] = film(
            player, "control", lambda: (player.do("cover", 0.0), add("as01_u"), player.do("cover", 1.0)), folder)
        table["add"] = film(player, "add", lambda: add("as02_b"), folder)
        at = np.array(ui.hud()["lab"]["objects"][-1]["at"]) + [0.0, 0.0, 0.03]
        table["move"] = film(player, "move", lambda: player.do("drag", "obj_3", at.tolist()), folder)
        runs(3)
        table["run"] = film(player, "run", start, folder)
        table["stop"] = film(player, "stop", stop, folder)
        while len(ui.stage.names) < 8:
            add("as02_b")
        result["edit_ms_8_objects"] = round(ui.timing["edit_ms"], 1)
        runs(8)
    for row in result["transitions"].values():
        print(row, flush=True)
    result["passed"] = (
        table["control_add_without_held_frame"]["flicker_frames"] > 0
        and all(v["flicker_frames"] == 0 for k, v in table.items() if not k.startswith("control")))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf8")
    print(json.dumps(result), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
