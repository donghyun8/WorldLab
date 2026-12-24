"""One interactive Godot window. Lab worlds keep separate MuJoCo models and clocks."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, sleep

from build_mode import Session
from core.ipc import ProtocolError, connect
from physical_mode import Console
from robot_lab import RobotLab, SceneLayout, package_options, placement
from sdk.jobs import INTERACTIVE, Manager
from sdk.manipulator import Manipulator
from sdk.policy_package import Package
from sdk.reinforcement import positions
from sdk.workbench import FALL, RUN, Workbench
from spike_c import tour

TOOLS = {"explore", "build", "sensor", "capture", "dataset", "deploy"}


class Studio:
    def __init__(self, out):
        self.jobs = Manager()
        self.work = Session(out)
        self.work.view = tour(0)
        self.roaming = self.work.view
        self.mode = "explore"
        self.gravity = self.robot = self.bench = None
        self.validator = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="placement"
        )
        self.pending = None

    def close(self):
        self.validator.shutdown(wait=True, cancel_futures=True)
        try:
            if self.bench:
                self.bench.close()
            if self.robot:
                self.robot.close()
        finally:
            self.jobs.close()
        if self.work.panel:
            self.work.panel.close()

    def switch(self, link, room, notice=""):
        if self.work.panel:
            raise ProtocolError("close the current tool first")
        if room not in TOOLS and room not in ("robot", "gravity", "bench"):
            raise ProtocolError("unknown studio route")
        if self.pending:
            self.pending[1].cancel()
            self.pending = None
            self.robot.path_status = "valid"
        if self.robot:
            self.robot.suspend()
        if self.gravity:
            self.gravity.lab.running = False
        if self.bench:
            self.bench.suspend()
        if self.mode in TOOLS and self.work.cmd and not self.work.cmd["editing"]:
            self.roaming = self.work.view
        self.work.cmd = None
        self.work.bench.anchor = None
        if room in TOOLS:
            b = self.work.bench
            scene = dict(b.cfg, scene_revision=b.world.revision)
            self.work.new_sequence()
            self.work.last = None
            if room == "explore":
                self.work.view = self.roaming
            if room in ("build", "capture"):
                self.work.view = self.work.focus()
        elif room == "gravity":
            self.gravity = self.gravity or Console()
            scene = self.gravity.lab.cfg
        elif room == "robot":
            self.robot = self.robot or RobotLab()
            scene = dict(self.robot.scene, scene_revision=self.robot.r.revision)
        elif room == "bench":
            if self.bench:
                self.bench.scan()
            else:
                self.bench = Workbench()
            self.bench.claim = self.lend_gpu
            self.bench.rebuild = False
            scene = self.bench.scene
        link.enter_studio(scene, room, notice=notice)
        self.mode = room
        print("STUDIO", room, flush=True)

    def replace_robot(self, link, updated):
        # Same topology. Panel.present sends the new episode through Link.reset,
        # keeping the last frame on screen until the new tick-zero frame is drawn.
        self.robot.close()
        self.robot = updated
        link.scene = updated.scene

    def set_layout(self, layout):
        """Another object set on the robot desk. The caller switches worlds afterwards."""
        old = self.robot
        updated = RobotLab(layout, None, old)
        if old:
            old.close()
            if old.model:
                self.jobs.interactive(False)
        self.robot = updated

    def lend_gpu(self, wanted):
        """One policy in GPU memory at a time. The bench asks before loading one."""
        old = self.robot
        if wanted and old and old.model:
            self.robot = RobotLab(old.layout, None, old)
            self.robot.notice = "작업대에서 모델을 실행하면서 이 화면의 모델을 내렸어요"
            old.release_for_job()
        self.jobs.interactive(wanted)

    def tick_bench(self, link, commands, dt):
        ui = self.bench
        ui.poll()
        for cmd in commands:
            if isinstance(cmd, list) and cmd[0] == "light":
                ui.lighting(*cmd[1:])  # about the room, not about a layout
                continue
            if ui.revision != link.revision:
                break  # the player has not seen this layout yet
            if cmd == ["desk"]:
                try:
                    if not ui.transferable():
                        raise ValueError("실행이 끝나거나 정지한 뒤에 누르세요")
                    self.set_layout(SceneLayout(ui.spec))
                    if ui.finished():
                        ui.stop()  # the bench waits with the layout, not the final pose
                except (ValueError, ArithmeticError) as error:
                    ui.notice = "로봇 조작에서 열 수 없어요: " + str(error)[:80]
                    continue
                self.switch(link, "robot", "작업대 장면   ·   모델을 고르고 실행하세요")
                return
            ui.handle(cmd)
        if ui.rebuild:
            ui.rebuild = False
            link.enter_studio(ui.scene, "bench")
            return
        link.scene = ui.scene
        if link.revision == ui.revision and ui.state == RUN and not ui.paused:
            ui.advance()
        elif link.revision == ui.revision and ui.state == FALL and not ui.paused:
            ui.follow(round(dt * 1000))  # real time, drawn at the window's own rate

    def start_job(self, link, kind):
        old = self.robot
        try:
            options = old.patch_options() if kind == "reinforce" else None
            self.jobs.start(kind, unload=old.release_for_job, options=options)
        except Exception as exc:  # noqa: BLE001 - keep Studio usable on failed handoff
            if old.model and old.policy is None:
                self.replace_robot(link, RobotLab(old.layout, None, old))
                self.jobs.interactive(False)
            self.jobs.message = "FAILED"
            self.robot.notice = str(exc)[:80]
            print("GPU handoff rejected", repr(exc), flush=True)

    def finish_job(self, link):
        jobs = self.jobs
        old = self.robot
        key = "package/smoke-" + jobs.job.name + "/1.0.0"
        auto = (jobs.root / "models" / ("smoke-" + jobs.job.name) / "1.0.0").is_dir()

        experiment = jobs.root / "experiments" / jobs.job.name
        if experiment.is_dir():
            auto = True
            key = f"package/m2-{jobs.job.name}/2.0.0"

        def restore():
            model = old.model
            if auto:
                old.options = [
                    row for row in old.options if not isinstance(row[0], Package)
                ] + list(package_options())
                model = next(row[0] for row in old.options if row[0].key == key)
            updated = RobotLab(old.layout, model, old)
            if experiment.is_dir():
                updated.paused = False
            self.replace_robot(link, updated)

        try:
            if auto or old.model:
                jobs.finish(restore=restore)
            else:
                jobs.finish()
                restore()
        except Exception as exc:  # noqa: BLE001 - fall back to manual mode
            print("Policy restore failed", repr(exc), flush=True)
            self.replace_robot(link, RobotLab(old.layout, None, old))
            jobs.message = "LOAD_FAILED"

    def finish_move(self, link):
        layout, future = self.pending
        if not future.done():
            return
        self.pending = None
        old = self.robot
        try:
            area = future.result()
            updated = RobotLab(layout, old.model, old, checked=area)
        except (ValueError, ArithmeticError, RuntimeError, OSError) as exc:
            old.path_status = "rejected"
            old.notice = "Placement rejected   /   " + str(exc)[:80]
            print("Robot path rejected", repr(exc), flush=True)
            return
        self.replace_robot(link, updated)

    def tick(self, link, dt):
        if self.mode in TOOLS:
            info, _, _ = self.work.update(link, dt)
        else:
            ui = {"robot": self.robot, "gravity": self.gravity, "bench": self.bench}[self.mode]
            if self.mode == "robot":
                if self.jobs.future and self.jobs.future.done():
                    self.finish_job(link)
                    ui = self.robot
                ui.job_ui = {
                    "busy": self.jobs.future is not None,
                    "message": self.jobs.message,
                    "dataset": self.jobs.dataset or "",
                    "enabled": os.name == "nt",
                }
            info, _, _ = ui.present(link)
        choice = info["studio"]["route"]
        if info["quit"] or choice == "quit":
            return False
        if self.jobs.future:
            if ["job", "cancel"] in info["commands"]:
                self.jobs.cancel()
            return True
        if choice:
            if choice == "robot" and self.robot and isinstance(self.robot.layout, SceneLayout):
                self.set_layout(None)  # the menu always opens the original desk
            self.switch(link, choice)
        elif not info["studio"]["menu"] and self.mode not in TOOLS:
            if self.pending:
                self.finish_move(link)
                return True
            if self.mode == "bench":
                self.tick_bench(link, info["commands"], dt)
                return True
            for cmd in info["commands"]:
                if self.mode == "robot" and isinstance(cmd, list) and cmd:
                    if cmd == ["patch"] and ui.offer_patch():
                        pose = positions(ui.layout.cfg["omx"])
                        updated = RobotLab(ui.layout, ui.model, ui)
                        updated.main_camera = "preview"
                        updated.failure = {
                            "model": ui.model.key,
                            "seed": ui.layout.seed,
                            "fingerprint": ui.model.fingerprint,
                            "pose": pose,
                            "reason": ui.result,
                            "domain": ui.current,
                        }
                        updated.adjust_patch(0.01, 0.1)
                        self.replace_robot(link, updated)
                        return True
                    if cmd[0] == "width" and ui.patch:
                        if len(cmd) == 3 and 1 <= cmd[1] <= 20 and 1 <= cmd[2] <= 15:
                            ui.adjust_patch(cmd[1] / 1000, cmd[2] / 100)
                        continue
                    if ui.patch and cmd[0] in ("preview", "move"):
                        continue
                    if cmd[0] == "job":
                        if cmd[1] in ("collect", "train", "reinforce"):
                            self.start_job(link, cmd[1])
                        return True
                    if cmd[0] == "preview":
                        ui.preview_edit(cmd)
                        continue
                    if cmd[0] == "light":
                        ui.lighting(*cmd[1:])
                        continue
                    if cmd[0] == "move" and ui.editable():
                        try:
                            layout = ui.layout.move(*cmd[1:])
                        except ValueError:
                            ui.path_status = "rejected"
                            return True
                        ui.preview = None
                        ui.path_status = "checking"

                        def check(candidate, bounds):
                            return placement(Manipulator(candidate.cfg), bounds)

                        self.pending = (
                            layout,
                            self.validator.submit(check, layout, ui.bounds),
                        )
                        return True
                if (
                    self.mode == "robot"
                    and ui.patch
                    and cmd not in ("reset", "shuffle")
                    and not isinstance(cmd, list)
                ):
                    continue
                if self.mode == "robot" and (
                    isinstance(cmd, list)
                    or cmd in ("reset", "shuffle")
                    or (cmd == "pick" and ui.model)
                ):
                    try:
                        if isinstance(cmd, list) and cmd[0] == "model" and cmd[1]:
                            self.jobs.interactive(True)
                        new_robot = ui.rebuild(cmd)
                    except (
                        EOFError,
                        OSError,
                        RuntimeError,
                        ValueError,
                        ImportError,
                        KeyError,
                        AssertionError,
                        TypeError,
                    ) as error:
                        print("Robot edit rejected", repr(error), flush=True)
                        if not ui.model and self.jobs.lease.state == INTERACTIVE:
                            self.jobs.interactive(False)
                        ui.paused = True
                        ui.notice = "Load or edit failed   /   " + str(error)[:80]
                        return True
                    self.replace_robot(link, new_robot)
                    if not new_robot.model:
                        self.jobs.interactive(False)
                    return True
                try:
                    ui.command(cmd)
                except ValueError as error:
                    if self.mode == "gravity":
                        ui.message = str(error)
                    else:
                        ui.notice = str(error)
                if link.revision != (
                    ui.lab.world.revision if self.mode == "gravity" else ui.r.revision
                ):
                    break
            if self.mode == "gravity":
                if ui.lab.running and link.revision == ui.lab.world.revision:
                    ui.lab.step(max(1, round(dt * 1e9 / ui.lab.world.dt_ns)))
            elif not ui.paused and link.revision == ui.r.revision:
                ui.advance(ui.r.sample // ui.r.control)
        return True


def run():
    os.environ["WORLDLAB_INTERACTIVE"] = "1"
    app = Studio(Path("captures/build"))
    try:
        with connect(
            app.work.bench.cfg,
            renderer="forward_plus",
            timeout=30,
            gameplay=True,
            studio=True,
            diagnostics=Path("captures/studio-faults.jsonl"),
        ) as link:
            last = perf_counter()
            while True:
                start = perf_counter()
                if not app.tick(link, min(0.05, max(0.002, start - last))):
                    break
                last = start
                # Preview polls follow the viewport. Only running control uses the 20 Hz clock.
                if (app.mode == "robot" and not app.robot.paused) or (
                    app.mode == "bench" and app.bench.state == RUN and not app.bench.paused
                ):
                    sleep(max(0, 0.05 - (perf_counter() - start)))
    finally:
        app.close()


if __name__ == "__main__":
    run()
