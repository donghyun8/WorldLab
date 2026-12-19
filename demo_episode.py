"""Record real Studio demonstrations. Space run/pause, N advance, P save, R retry, Esc abort."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from time import sleep

from core.ipc import connect
from robot_mode import Panel
from sdk.episodes import record
from sdk.pick import Reset


class Retry(Exception):
    pass


class RecordingPanel(Panel):
    def hud(self, key=""):
        return dict(super().hud(key), recording=True)


class Manual:
    def __init__(self, env, link, keys):
        self.ui = RecordingPanel()
        self.ui.r, self.ui.uid = env.r, env.uid
        self.ui.notice = "REC   P save / R retry / Esc discard"
        self.link = link
        self.keys = iter(keys) if keys is not None else None
        self.source = "teleop" if keys is None else "injected_keys"
        self.finish = False

    def __call__(self):
        self.events = []
        ui = self.ui
        before = ui.r.desired.copy()
        try:
            while True:
                key = next(self.keys) if self.keys is not None else ""
                info, _, _ = ui.present(self.link, auto=self.keys is not None, key=key)
                if info["quit"]:
                    raise InterruptedError("user discarded trial")
                advance = False
                for cmd in info["commands"]:
                    self.events.append(cmd)
                    if cmd == "reset":
                        raise Retry
                    if cmd == "pick":
                        self.finish = True
                    elif cmd == "step":
                        advance = True
                    else:
                        try:
                            ui.command(cmd)
                        except ValueError as error:
                            ui.notice = str(error)
                if advance or self.finish or not ui.paused:
                    action = ui.r.desired.copy()
                    return action, action, "manual"
                sleep(0.015)
        finally:
            # Panel edits pending targets. Actual trajectory starts at the previous command.
            ui.r.desired = before


@contextmanager
def teleop(env, keys=None):
    with connect(env.r.cfg, renderer="forward_plus", gameplay=True, timeout=30) as link:
        yield Manual(env, link, keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", choices=["expert", "teleop"], default="expert")
    parser.add_argument("--camera", choices=["wrist", "preview", "off"], default="wrist")
    parser.add_argument("--subscene", action="store_true")
    parser.add_argument("--chunk", action="store_true")
    parser.add_argument("--perturb-mm", type=float, default=0)
    parser.add_argument("--mass-g", nargs=2, type=float)
    parser.add_argument("--pad-mu", nargs=2, type=float)
    parser.add_argument("--table-mu", nargs=2, type=float)
    parser.add_argument("--radius-mm", type=float, default=0)
    parser.add_argument("--yaw-rad", type=float, default=0)
    parser.add_argument("--budget-mib", type=int, default=1024)
    parser.add_argument("--teleop-ram-mib", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=160)
    args = parser.parse_args()
    profile = Reset(
        args.radius_mm / 1000,
        args.yaw_rad,
        tuple(m / 1000 for m in args.mass_g) if args.mass_g else None,
        args.pad_mu,
        args.table_mu,
    )
    while True:
        try:
            print(
                record(
                    args.root,
                    seed=args.seed,
                    teleop_ram_mib=args.teleop_ram_mib,
                    profile=profile,
                    chunk=args.chunk,
                    operator=teleop if args.mode == "teleop" else None,
                    partial=args.subscene,
                    camera=None if args.camera == "off" else args.camera,
                    horizon=args.horizon,
                    budget=args.budget_mib * 1024**2,
                    perturb_m=args.perturb_mm / 1000,
                )
            )
            break
        except Retry:
            print("Discarded. Restarting with same seed.")
        except InterruptedError:
            print("Discarded.")
            break
