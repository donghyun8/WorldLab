"""Actuator controls and synchronized dual-camera Studio playback."""
import argparse
from pathlib import Path
from time import perf_counter,sleep
from uuid import uuid4

import numpy as np

from core.ipc import connect
from physics.omx import FINGERS
from sdk.manipulator import Manipulator, trajectory
from sdk.robot_episode import camera_request
from spike_c import frame,settings


class Panel:
    def __init__(self, robot=None):
        self.r = robot if robot is not None else Manipulator()
        self.uid = uuid4().hex
        self.camera = "preview"
        self.selected = True
        self.joint = 0
        self.paused = True
        self.plan = None
        self.phase = "manual"
        self.notice = "P to start   /   C changes camera on next update"

    def hud(self,key=""):
        r = self.r
        s = r.observe(self.camera)
        hits = r.contact_state()
        loads = [sum(c["normal_N"] for c in hits if f in (c["a"],c["b"]) and r.payload in (c["a"],c["b"]))
                 for f in FINGERS]
        title = f"J{self.joint+1}  /  {self.phase.upper()}" if self.selected else "Select with TAB"
        detail = "\n".join([title,"q°     "+"   ".join(f"{x:.1f}" for x in np.degrees(s.joints[:5])),
            "TCP m   %+.3f  %+.3f  %+.3f"%s.tcp.position_m,
            f"Jaw gap    {1000*r.opening():.1f} mm",
            f"Grip motor   {s.torque[-1]:+.3f} N m",
            f"Left    {loads[0]:.3f} N     Right    {loads[1]:.3f} N",
            f"Target J{self.joint+1}    {np.degrees(r.desired[self.joint]):+.1f}°"])
        mode = "PAUSED" if self.paused else "RUN"
        return dict(detail=detail,state=f"{mode}    /    {s.time_ns/1e9:.2f} s    /    {r.tick}",
                    message=self.notice,view="WRIST" if self.camera=="wrist" else "FIXED",key=key)

    def command(self,cmd):
        r = self.r
        if cmd=="select":
            self.selected = not self.selected
        elif cmd=="camera":
            self.camera = "wrist" if self.camera=="preview" else "preview"
            self.notice = "Next frame   /   "+self.camera
        elif cmd=="pause":
            self.paused = not self.paused
        elif cmd=="step" and self.paused:
            self.advance(1)
        elif cmd in ("reset","pick"):
            r.reset()
            self.uid = uuid4().hex
            self.paused = cmd=="reset"
            self.plan = None if self.paused else iter(trajectory(r))
            self.phase = "manual" if self.paused else "ready"
            self.notice = "Initial scene" if self.paused else f"Contact only    /    {1000*r.obj['mass_kg']:g} g    /    100 Hz control"
        elif self.selected and not self.plan:
            if cmd=="joint":
                self.joint = (self.joint+1)%5
            elif cmd in ("minus","plus"):
                q = r.desired[:5].copy()
                q[self.joint] += np.deg2rad(3 if cmd=="plus" else -3)
                r.command(q)
            elif cmd=="grip":
                r.command(grip=0 if r.desired[-1]>0 else r.p["open_rad"])
            elif cmd[0] in "+-":
                xyz = np.array(r.observe().tcp.position_m)
                xyz["xyz".index(cmd[1])] += .005 if cmd[0]=="+" else -.005
                r.command(xyz=xyz)
            self.notice = "Actuator target   /   Space or N to advance"
        else:
            self.notice = "Reset for manual control   /   Tab to select"

    def advance(self,n):
        for _ in range(n):
            if self.plan is not None:
                item = next(self.plan,None)
                if item is None:
                    self.plan = None
                    self.paused = True
                    self.phase = "manual"
                    self.notice = "Sequence ended"
                    break
                self.phase,q,g = item
                self.r.command(q,g)
            self.r.advance()

    def present(self,link,auto=False,key="",dump="",trigger=False):
        snap = self.r.observe(self.camera)
        if link.revision!=snap.scene_revision:
            link.reset(snap)
        if link.last_tick==snap.simulation_tick:
            return link.poll_physics(self.hud(key)),None,{}
        req = camera_request(link.scene,self.uid,self.camera)
        play = dict(settings(auto=auto,mounted=True,trigger=trigger,dump=dump),omx=self.hud(key))
        return frame(link,snap,req,play)


def run(film=None):
    ui = Panel()
    if film:
        film.mkdir(parents=True)
    i = 0
    pending = []
    with connect(ui.r.cfg,renderer="forward_plus",gameplay=True,timeout=25) as link:
        while True:
            start = perf_counter()
            path = film/f"{i:04d}.jpg" if film else ""
            key = {0:"P",66:"C",94:"C"}.get(i,"") if film else ""
            info,_,metrics = ui.present(link,auto=bool(film),key=key,dump=path)
            i += int(bool(metrics))
            if info["quit"] or (film and i>1 and ui.plan is None):
                break
            pending.extend(info["commands"])
            if pending:
                try:
                    ui.command(pending.pop(0))
                except ValueError as error:
                    ui.notice = str(error)
            if not ui.paused and link.revision==ui.r.revision:
                ui.advance(ui.r.sample//ui.r.control)
            if not film:
                sleep(max(0,(.015 if ui.paused else ui.r.sample*ui.r.dt_ns/1e9)-(perf_counter()-start)))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo",type=Path)
    run(parser.parse_args().demo)
