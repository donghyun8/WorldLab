"""Opt-in real hardware benchmark. Registers a new dataset and model in this workspace."""

import json
import os
import shutil
import time

import psutil
import pytest
from test_a2 import PROBE

from core import ipc
from sdk.gpu_monitor import Monitor
from sdk.jobs import IDLE, INTERACTIVE, LEASE, history
from sdk.policy_package import Registry
from studio import Studio

DUAL = "package/omx-dual-17/1.1.0"


@pytest.mark.engine
@pytest.mark.skipif(
    os.getenv("WORLDLAB_A3_SMOKE") != "1", reason="explicit local registration required"
)
def test_studio_jobs(tmp_path, monkeypatch):
    out = ipc.ROOT / os.getenv("WORLDLAB_TEST_OUTPUT", "outputs") / "A3"
    if os.getenv("WORLDLAB_TEST_OUTPUT"):
        # Run the real publication and cancellation paths without adding a smoke
        # model to the user's list when executing the release suite.
        source = Registry().scan()[DUAL].path
        scratch = tmp_path / "workspace"
        shutil.copytree(source, scratch / "models" / source.parent.name / source.name)
        monkeypatch.setenv("WORLDLAB_WORKSPACE", str(scratch))
    out.mkdir(exist_ok=True, parents=True)
    copy = shutil.copytree(
        ipc.ROOT / "godot", tmp_path / "godot", ignore=shutil.ignore_patterns(".godot")
    )
    main = copy / "main.gd"
    marker = '    if msg is Dictionary and msg.has("studio_enter"):'
    ack = "        outgoing = (JSON.stringify(ack,"
    probe = PROBE.replace(
        'if cmd[0]=="model":',
        """if cmd[0]=="job":
            var button=desk.get(cmd[1])
            if button.visible and not button.disabled:
                button.pressed.emit()
        elif cmd[0]=="cap":
            Engine.max_fps=int(cmd[1])
        elif cmd[0]=="model":""",
    )
    main.write_text(
        main.read_text(encoding="utf8")
        .replace(marker, probe + marker)
        .replace(
            ack,
            """        if "desk" in finder and finder.desk:
            ack.controls.readback=[OS.get_process_id(), Engine.max_fps, finder.desk.model_title.text, finder.desk.job_status.text]
"""
            + ack,
        ),
        encoding="utf8",
    )
    app = Studio(tmp_path / "session")
    m = app.jobs
    monkeypatch.setattr(ipc, "ROOT", tmp_path)
    samples = []
    pids = {"python": os.getpid()}
    with Monitor() as monitor:

        def sample(label):
            assert monitor.error is None, monitor.error
            row = monitor.latest
            if not row or samples and samples[-1]["time"] == row["time"]:
                return
            data = dict(row, label=label)
            data["dedicated"] = {k: row["dedicated"].get(v, 0) for k, v in pids.items()}
            samples.append(data)

        def steady(label, tick=lambda: time.sleep(0.05)):
            start = time.time()
            while time.time() - start < 1.8:
                tick()
                sample(label)
            rows = [s for s in samples if s["label"] == label]
            assert len(rows) >= 2
            print(label, rows[-1], flush=True)

        try:
            steady("V0")
            with ipc.connect(
                app.work.bench.cfg,
                renderer="forward_plus",
                timeout=35,
                gameplay=True,
                studio=True,
            ) as link:
                monkeypatch.setenv("WORLDLAB_INTERACTIVE", "1")
                assert app.tick(link, 0.016)
                app.switch(link, "robot")
                pending = []
                ui = []
                exchange = link._exchange

                def send(msg, *a, **kw):
                    if pending and "physics_ui" in msg:
                        msg["probe"] = pending.pop()
                    result = exchange(msg, *a, **kw)
                    if isinstance(result, dict) and "readback" in result.get(
                        "controls", {}
                    ):
                        ui[:] = result["controls"]["readback"]
                    return result

                monkeypatch.setattr(link, "_exchange", send)

                def tick(*args, n=1):
                    if args:
                        pending.append(args)
                    for _ in range(n):
                        assert app.tick(link, 0.016)
                    assert not pending

                def step(key):
                    assert app.robot.model.key == key
                    tick("key", "N", n=3)
                    assert app.robot.r.tick == 50 and app.robot.read
                    pids["renderer"] = app.robot.read.engine_pid()
                    assert pids["renderer"]
                    print("CONTROL", key, ui, pids, flush=True)

                def run(kind, abort=False):
                    tick("job", kind, n=2)
                    assert m.future and m.lease.state == LEASE and ui[1] == 15, (
                        m.message,
                        ui,
                    )
                    j = m.job
                    handoff = history(j)[0]["handoff"]
                    print("START", j, handoff, flush=True)
                    assert handoff["renderer_pid"] == pids["renderer"]
                    assert not psutil.pid_exists(pids["renderer"])
                    assert (handoff["allocated"], handoff["reserved"]) == floor
                    sent = False
                    processes = set()
                    deadline = time.time() + 300
                    while m.future:
                        assert time.time() < deadline
                        sample("cancel" if abort else kind)
                        for child in psutil.Process().children(recursive=True):
                            try:
                                if (
                                    child.pid != ui[0]
                                    and child.name().startswith("python")
                                    and "tools.studio_worker" in child.cmdline()
                                ):
                                    processes.add(child)
                                    pids[str(child.pid)] = child.pid
                            except psutil.NoSuchProcess:
                                pass
                        if abort and m.message.startswith("ACT   ") and not sent:
                            tick("job", "stop_job")
                            sent = True
                        else:
                            tick()
                    tick(n=3)
                    rows = history(j)
                    print("DONE", m.message, rows[-4:], ui, flush=True)
                    assert processes and not any(p.is_running() for p in processes)
                    assert any(r["event"] == "VRAM" for r in rows)
                    if kind == "train":
                        assert (
                            max(
                                (r["worker_python_bytes"] or 0)
                                for r in rows
                                if r["event"] == "VRAM"
                            )
                            > 0
                        )
                    assert m.message == ("CANCELLED" if abort else "SUCCEEDED")
                    assert m.lease.state == INTERACTIVE and ui[1] == 144
                    if abort:
                        assert (
                            sent
                            and (j / "quarantine").exists()
                            and 0 < max(r.get("update", 0) for r in rows) < 40
                        )
                        assert not (m.root / "models" / ("smoke-" + j.name)).exists()
                    if kind == "train" and not abort:
                        assert max(r.get("update", 0) for r in rows) == 40
                        assert j.name[:8] in ui[2]
                    return j

                tick(n=5)
                pids["studio"] = int(ui[0])
                steady("V1", tick)
                import torch

                from experiments.e2_control import warmup_stream

                with torch.cuda.stream(
                    warmup_stream(torch.device("cuda", torch.cuda.current_device()))
                ):
                    x = torch.ones((128, 128), device="cuda")
                    y = x @ x
                    del x, y
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                floor = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
                print("WARM", floor, flush=True)
                tick("model", DUAL, n=4)
                step(DUAL)
                steady("V2", tick)
                tick("cap", 15, n=2)
                steady("V3", tick)
                app.robot.suspend()
                steady("V4", tick)
                assert not psutil.pid_exists(pids["renderer"])
                proof = app.robot.release_for_job()
                print("UNLOAD", proof, flush=True)
                assert (proof["allocated"], proof["reserved"]) == floor
                steady("V5", tick)
                tick("cap", 144, n=2)
                tick("model", DUAL, n=4)
                step(DUAL)
                run("collect")
                step(DUAL)
                j = run("train")
                step("package/smoke-" + j.name + "/1.0.0")
                tick("photo", str(out / "registered.png"))
                tick("model", DUAL, n=4)
                step(DUAL)

                def registry():
                    reg = Registry()
                    result = {k: v.fingerprint for k, v in reg.scan().items()}
                    assert not reg.errors
                    return result

                before = registry()
                run("train", True)
                step(DUAL)
                assert registry() == before
                tick("manual", n=4)
                assert m.lease.state == IDLE
                steady("returned", tick)
                for label in ("collect", "train", "cancel"):
                    rows = [s for s in samples if s["label"] == label]
                    print("PEAK", max(rows, key=lambda x: x["used_mib"]), flush=True)
        finally:
            app.close()
            (out / "samples.json").write_text(json.dumps(samples, indent=2))
