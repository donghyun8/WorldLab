"""Opt in after promotion. Capture the actual Studio viewport, one frame per control tick."""

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from test_a2 import PROBE

from core import ipc
from experiments.patch_gate import DUAL
from sdk.jobs import history
from sdk.reinforcement import positions
from studio import Studio


@pytest.mark.engine
@pytest.mark.skipif(
    not os.getenv("WORLDLAB_B_DEMO"), reason="needs a published Phase B job"
)
def test_matched_replay(tmp_path, monkeypatch):
    run = os.environ["WORLDLAB_B_DEMO"]
    assert len(run) == 32 and run.isalnum()
    out = Path(os.getenv("WORLDLAB_TEST_OUTPUT", "outputs")).resolve() / "B1"
    out.mkdir(exist_ok=True, parents=True)
    project = shutil.copytree(
        ipc.ROOT / "godot", tmp_path / "godot", ignore=shutil.ignore_patterns(".godot")
    )
    main = project / "main.gd"
    marker = '    if msg is Dictionary and msg.has("studio_enter"):'
    code = main.read_text(encoding="utf8")
    assert code.count(marker) == 1
    main.write_text(code.replace(marker, PROBE + marker), encoding="utf8")
    monkeypatch.delenv("WORLDLAB_INTERACTIVE", raising=False)
    app = Studio(tmp_path / "session")
    monkeypatch.setattr(ipc, "ROOT", tmp_path)
    frames = tmp_path / "frames"
    frames.mkdir()
    n = 0
    results = []
    try:
        job = app.jobs.root / "jobs" / run
        assert history(job)[-1]["event"] == "SUCCEEDED"
        root = app.jobs.root / "experiments" / run
        case = json.loads((root / "plan.json").read_bytes())["discovery"]
        scores = json.loads((root / "report.json").read_bytes())["counts"]
        with ipc.connect(
            app.work.bench.cfg,
            renderer="forward_plus",
            timeout=30,
            gameplay=True,
            studio=True,
        ) as link:
            monkeypatch.setenv("WORLDLAB_INTERACTIVE", "1")
            assert app.tick(link, 0.016)
            app.switch(link, "robot")
            pending = []
            exchange = link._exchange

            def send(msg, *args, **kw):
                if pending and ("physics_ui" in msg or pending[-1][0] == "photo"):
                    msg["probe"] = pending.pop()
                return exchange(msg, *args, **kw)

            monkeypatch.setattr(link, "_exchange", send)

            def tick(*cmd):
                if cmd:
                    pending.append(cmd)
                assert app.tick(link, 0.05) and not pending

            def capture(label=None, repeat=1):
                nonlocal n
                path = frames / f"{n:05}.png"
                tick("photo", path.as_posix())
                assert path.stat().st_size > 0
                if label:
                    shutil.copyfile(path, out / (label + ".png"))
                n += 1
                for _ in range(repeat - 1):
                    os.link(path, frames / f"{n:05}.png")
                    n += 1

            for _ in range(6):
                tick()
            for label, key in (("original", DUAL), ("M2", f"package/m2-{run}/2.0.0")):
                tick("model", key)
                for _ in range(5):
                    tick()
                ui = app.robot
                assert ui.model.key == key
                if label == "original":
                    assert ui.model.fingerprint == case["fingerprint"]
                    cx, cy, cz = ui.area["center"]
                    radius, yaw = case["pose"][:2]
                    layout = ui.layout.move(
                        "block",
                        [cx + radius * math.sin(yaw), cy, cz - radius * math.cos(yaw)],
                    )
                    app.replace_robot(link, type(ui)(layout, ui.model, ui))
                    ui = app.robot
                    assert ui.current["status"] == "outside"
                else:
                    assert (
                        ui.scores == scores
                        and ui.current["region"] == "recovery_patch_01"
                    )
                np.testing.assert_allclose(
                    positions(ui.layout.cfg["omx"]), case["pose"], rtol=0, atol=1e-12
                )
                assert ui.layout.seed == case["seed"] and ui.r.tick == 0
                for _ in range(6):
                    tick()
                capture(label + "-start", 32)
                tick("key", "Space")
                for i in range(165):
                    capture(label + "-lift" if i == 65 else None)
                    if ui.result:
                        break
                assert ui.result and ui.result != "error"
                for _ in range(4):
                    capture()
                capture(label + "-end", 45)
                t = ui.env.task
                results.append(
                    dict(
                        model=key,
                        pose=positions(ui.layout.cfg["omx"]),
                        seed=ui.layout.seed,
                        result=ui.result,
                        grasp=bool(t.grasped),
                        hold=bool(t.verified),
                        arrive=bool(t.arrived),
                        xy_mm=float(
                            1000
                            * np.linalg.norm(
                                ui.r.data.body("block").xpos[:2] - t.goal[:2]
                            )
                        ),
                        rest_ms=t.rest * ui.r.dt_ns / 1e6,
                        tick=ui.r.tick,
                        frame_end=n,
                    )
                )
                print(results[-1], flush=True)
                if label == "original":
                    assert ui.offer_patch()
                    assert ui.result == case["reason"]
    finally:
        app.close()
    (out / "replay.json").write_text(json.dumps(results, indent=2))
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "20",
            "-i",
            str(frames / "%05d.png"),
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "16",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out / "studio.mp4"),
        ],
        check=True,
    )
