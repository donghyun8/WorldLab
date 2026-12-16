"""Studio 01 gravity bench. Launch with python physical_mode.py."""
import argparse
from pathlib import Path
from time import perf_counter, sleep
from uuid import uuid4

import numpy as np

from core.ipc import connect
from sdk.physical import Lab
from spike_c import frame, config, settings

RENDERER = "forward_plus"


class Console:
    def __init__(self):
        self.lab = Lab()
        self.name = "spinner"
        self.axis = 0
        self.message = "Ready to drop   /   9.81 m/s²"
        self.req = config(self.lab.cfg,RENDERER,uuid4().hex)

    def hud(self,key=""):
        l = self.lab
        m = l.world.model
        name = self.name
        b = next(b for b in l.snap.bodies if b.name==name)
        hits = [c for c in l.ground_truth()["contacts"] if name in (c["a"],c["b"])]
        load = sum(np.dot(c["normal_a_to_b"],c["force_on_b_N"]) for c in hits)
        f = m.geom(name).friction
        detail = "\n".join([f"{name}     /     {m.body(name).mass[0]:.3f} kg",
            "XYZ m       %+.3f   %+.3f   %+.3f"%b.pose.position_m,
            "V m/s        %+.3f   %+.3f   %+.3f"%b.qvel[:3],
            "ω rad/s      %+.3f   %+.3f   %+.3f"%b.qvel[3:],
            f"Contacts    {len(hits)}    /    Σ normal   {load:.3f} N",
            f"Slide   {f[0]:.2f}     Twist   {f[1]:.4f} m",
            f"Roll     {f[2]:.5f} m     /     {['SLIDE','TWIST','ROLL'][self.axis]}"])
        return dict(detail=detail,state="RUNNING" if l.running else "PAUSED",ms=str(l.snap.time_ns/1e6),
                    message=self.message,key=key)

    def command(self,cmd):
        l = self.lab
        m = l.world.model
        if cmd=="play":
            l.running = not l.running
            self.message = "Gravity enabled" if l.running else "Time frozen"
        elif cmd=="select":
            names = l.world.names
            self.name = names[(names.index(self.name)+1)%len(names)]
        elif cmd=="friction":
            self.axis = (self.axis+1)%3
        elif cmd=="reset":
            l.reset()
            self.message = "Initial scene restored"
        elif l.running:
            raise ValueError("Pause first")
        elif cmd=="step":
            l.step()
            self.message = "One physics step"
        else:
            if cmd.startswith("mass"):
                delta = .01 if cmd[-1]=="+" else -.01
                l.edit(self.name,mass=round(m.body(self.name).mass[0]+delta,6))
            elif cmd.startswith("mu"):
                f = m.geom(self.name).friction.copy()
                f[self.axis] += [.05,.0005,.00005][self.axis]*(1 if cmd[-1]=="+" else -1)
                l.edit(self.name,friction=f.round(7))
            elif cmd.startswith("r"):
                axis = np.eye(3)["xyz".index(cmd[1])]
                l.edit(self.name,rotation=axis*np.deg2rad(-5 if cmd.endswith("-") else 5))
            else:
                l.edit(self.name,move=np.eye(3)["xyz".index(cmd[1])]*(.02 if cmd[0]=="+" else -.02))
            self.message = "New initial state   /   velocities cleared"

    def present(self,link,*,auto=False,key="",dump="",trigger=False):
        l = self.lab
        if link.revision!=l.world.revision:
            link.reset(l.snap)
            self.req = config(l.cfg,RENDERER,uuid4().hex)
        if link.last_tick==l.snap.simulation_tick:
            return link.poll_physics(self.hud(key)),None,{}
        play = settings(auto=auto,mounted=True,trigger=trigger,dump=dump)
        return frame(link,l.snap,self.req,dict(play,physical=self.hud(key)))


def run(demo=None):
    ui = Console()
    lab = ui.lab
    if demo:
        demo.mkdir(parents=True,exist_ok=False)
    # Slow motion recording, using the same key events as interactive mode.
    script = {0:"N",1:"R",2:"Z",3:"Space",98:"Space",99:"R",100:"E",101:"Space"}
    pending = []
    shown = 0
    with connect(lab.cfg,renderer=RENDERER,gameplay=True,timeout=20) as link:
        while True:
            started = perf_counter()
            path = demo/f"{shown:04d}.jpg" if demo else ""
            info,_,timing = ui.present(link,auto=bool(demo),key=script.pop(shown,"") if demo else "",dump=path)
            if timing:
                shown += 1
            if info["quit"] or (demo and shown>=205):
                break
            pending.extend(info["commands"])
            if pending:
                cmd = pending.pop(0)
                try:
                    ui.command(cmd)
                except ValueError as e:
                    ui.message = str(e)
            if lab.running and link.revision==lab.world.revision:
                lab.step(5 if demo else 16)
                if not demo:
                    sleep(max(0,16*lab.world.dt_ns/1e9-(perf_counter()-started)))
            elif not timing:
                sleep(.012)
            if demo and not timing and not lab.running and not pending and not info["commands"]:
                raise RuntimeError("demo stalled")
    return lab.snap


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo",type=Path)
    run(parser.parse_args().demo)
