import math
import os
import shutil
import time
from pathlib import Path

import pytest
from test_a2 import PROBE

from core import ipc
from experiments.patch_gate import DUAL
from studio import Studio


@pytest.mark.engine
@pytest.mark.skipif(os.getenv("WORLDLAB_B_SMOKE") != "1", reason="opt-in game test")
def test_failure_and_patch(tmp_path, monkeypatch):
    output = Path(os.getenv("WORLDLAB_TEST_OUTPUT", "outputs")).resolve() / "B0"
    output.mkdir(parents=True, exist_ok=True)
    copy = shutil.copytree(
        ipc.ROOT / "godot", tmp_path / "godot", ignore=shutil.ignore_patterns(".godot")
    )
    main = copy / "main.gd"
    marker = '    if msg is Dictionary and msg.has("studio_enter"):'
    probe = PROBE.replace(
        'if cmd[0]=="model":',
        """if cmd[0]=="patch":
            if desk.reinforce.visible and not desk.reinforce.disabled:
                desk.reinforce.pressed.emit()
        elif cmd[0]=="width":
            desk.width_slider.value=cmd[1]
        elif cmd[0]=="stop":
            desk.stop_job.pressed.emit()
        elif cmd[0]=="model":""",
    )
    main.write_text(
        main.read_text(encoding="utf8").replace(marker, probe + marker), encoding="utf8"
    )
    monkeypatch.delenv("WORLDLAB_INTERACTIVE", raising=False)
    app = Studio(tmp_path / "session")
    monkeypatch.setattr(ipc, "ROOT", tmp_path)
    try:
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

            def send(msg, *a, **kw):
                if pending and "physics_ui" in msg:
                    msg["probe"] = pending.pop()
                return exchange(msg, *a, **kw)

            monkeypatch.setattr(link, "_exchange", send)

            def tick(*cmd, n=4):
                if cmd:
                    pending.append(cmd)
                for _ in range(n):
                    assert app.tick(link, 0.016)
                assert not pending

            tick()
            tick("model", DUAL)
            assert app.robot.model.key == DUAL
            ui = app.robot
            cx, cy, cz = ui.area["center"]
            layout = ui.layout.move(
                "block", [cx + 0.16 * math.sin(0.34), cy, cz - 0.16 * math.cos(0.34)]
            )
            app.replace_robot(link, type(ui)(layout, ui.model, ui))
            tick()
            tick("key", "Space")
            for _ in range(170):
                if app.robot.result:
                    break
                tick(n=1)
            print("FAIL", app.robot.result, app.robot.current, flush=True)
            assert app.robot.offer_patch()
            tick()
            tick("photo", str(output / "failed.png"))
            tick("patch")
            assert app.robot.patch_ok
            tick("width", 8)
            assert app.robot.patch.half_width_m == 0.008
            tick("photo", str(output / "adjust.png"))
            tick("patch")
            assert app.jobs.future
            tick("stop")
            limit = time.monotonic() + 30
            while app.jobs.future and time.monotonic() < limit:
                tick(n=1)
            assert app.jobs.message == "CANCELLED" and app.robot.model.key == DUAL
            assert (
                app.robot.layout is layout
                and not (app.jobs.root / "experiments" / app.jobs.job.name).exists()
            )
    finally:
        app.close()
