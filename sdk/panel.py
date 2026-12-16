"""Build Mode bridge. The worker owns a private copy of the frozen layout."""
from dataclasses import replace
from threading import Thread
from pathlib import Path
import os

from sdk.capture import Collection, Plan

RANGES=("distance","azimuth","elevation","aim","shift","yaw","sun","tint")


def parse(fields):
    config=dict(fields)
    output=config.pop("output").strip()
    if not output:
        raise ValueError("Choose a destination")
    for key in RANGES:
        config[key]=tuple(map(float,config[key].split(",")))
    for key in ("seed","quota_mib","count"):
        config[key]=int(config[key])
    config["width"],config["height"]=map(int,config.pop("size").split("x"))
    config["channels"]=tuple(config["channels"])
    return Plan(**config),Path(output).expanduser()


class Panel:
    def __init__(self,session):
        self.session=session
        self.layout=session.bench.document(session.view)
        self.home=os.path.relpath(session.path.parent/"collections") if session.path.drive==Path.cwd().drive else str(session.path.parent/"collections")
        self.job=self.thread=None
        self.error=""
        self.preview=""
        self.draft=None

    def active(self):
        return self.thread is not None and self.thread.is_alive()

    def handle(self,event):
        action=event[0]
        if self.active():
            if action=="pause":
                self.job.resume() if self.job.paused.is_set() else self.job.pause()
            elif action=="stop":
                self.job.stop()
            return
        if action not in ("preview","run"):
            return
        self.error=""
        try:
            plan,out=parse(event[1])
            bench=self.session.bench
            labels=tuple((o["id"],bench.objects[o["id"]]["semantic"]) for o in bench.cfg["objects"]
                         if o["id"] in bench.entries and bench.objects[o["id"]]["semantic"]!=o["semantic"])
            if labels:
                plan=replace(plan,labels=labels)
            self.job=Collection(plan,out,self.layout,preview=action=="preview")
            if action=="run":
                default=self.session.path.parent
                self.session.dataset_root=default if out.resolve()==default/"collections" else out.resolve()
            if action=="preview" or plan!=self.draft:
                self.preview=""
            self.draft=plan
            def collect():
                try:
                    result=self.job.run()
                    if result["state"]=="preview":
                        self.preview=str(self.job.root/"preview.png")
                except Exception as exc:
                    self.error=str(exc)
            self.thread=Thread(target=collect,name="WorldLab capture")
            self.thread.start()
        except (ValueError,TypeError,OSError,OverflowError) as exc:
            self.error=str(exc)

    def report(self):
        state=dict(self.job.status) if self.job else dict(state="ready")
        if self.error:
            state.update(state="failed",reason=self.error[:150])
        return dict(state,home=self.home,active=self.active(),preview=self.preview)

    def close(self):
        if self.active():
            self.job.stop()
            self.thread.join()
