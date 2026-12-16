"""P0-A. A single editable layout for the Studio 01 experiment mat."""
import argparse
from dataclasses import replace
from pathlib import Path
import math
from time import perf_counter
from uuid import uuid4

import numpy as np

from core import transforms as tf
from core.ipc import connect, ProtocolError
from physics.layout import Bench
from sdk.panel import Panel
from sdk.manual import stamp
from sdk.model_panel import ModelPanel
import time
from sdk.inventory_panel import InventoryPanel
from sensors.storage import commit, prepare
from spike_c import camera, config, fly, frame, settings, SIZE, LIMIT


class Session:
    def __init__(self,out):
        self.bench=b=Bench()
        self.panel=None
        self.path=out.resolve()/"layout-01.json"
        self.photo_group=uuid4().hex
        self.dataset_root=out.resolve()
        self.new_sequence()
        self.budget=LIMIT
        prepare(self.root,SIZE[0]*SIZE[1],1,self.budget)
        self.saved=self.path.is_file()
        self.tool="move"
        self.fine=False
        self.notice=""
        self.view=self.focus()
        self.last=None
        self.cmd=None
        self.names=list(b.entries)
        self.labels=[b.entries[n]["label"] for n in self.names]

    def new_sequence(self):
        self.photo_spec=None
        self.request=config(self.bench.cfg,"forward_plus",uuid4().hex)
        cid=uuid4().hex
        self.request["tag"]["collection_id"]=cid
        self.root=self.path.parent/"photos"/cid[:12]/"frames"

    def focus(self):
        c=self.bench.center
        return camera(c+[-.97,-.04,.78],c+[0,-.085,.065])

    def dispatch(self,event,link):
        b=self.bench
        op=event[0]
        if op=="deploy" and self.panel is None:
            self.panel=ModelPanel(self)
            b.anchor=None
        elif op=="inspect_model" and isinstance(self.panel,InventoryPanel):
            if not self.panel.active() and self.panel.state.get("fid"):
                stored=(self.panel.inv,self.panel.state["fid"])
                self.panel.close()
                self.panel=ModelPanel(self,stored)
        elif op in ("panel","inventory"):
            if self.panel is None:
                self.panel=Panel(self) if op=="panel" else InventoryPanel(self)
                b.anchor=None
        elif self.panel is not None and not (isinstance(self.panel,ModelPanel)
                                             and not self.panel.stored and op=="load"):
            if op=="back" and (not self.panel.active() or isinstance(self.panel,ModelPanel)):
                self.panel.close()
                self.panel=None
            else:
                self.panel.handle(event)
        elif op=="release":
            b.anchor=None
        elif op in ("pick","drag"):
            origin,ray=(tf.godot_to_world(v).tolist() for v in event[1:])
            if op=="pick":
                b.pick(origin,ray)
            else:
                b.drag(origin,ray)
        elif op.startswith("item") or op=="cycle":
            i=(self.names.index(b.selected)+1)%len(self.names) if op=="cycle" else int(op[-1])
            b.selected=self.names[i]
            b.anchor=None
        elif op in ("rotate","move"):
            self.tool=op
        elif op=="fine":
            self.fine=not self.fine
        elif op.startswith(("plus","minus")):
            amount=(.001 if self.fine else .01) if self.tool=="move" else math.radians(1 if self.fine else 15)
            b.edit(self.tool,amount if op.startswith("plus") else -amount,int(op[-1]))
        elif op in ("stop","slower","faster"):
            rate=b.world.data.joint(b.selected).qvel[5]
            target=0 if op=="stop" else rate+math.radians(15)*(1 if op=="faster" else -1)
            b.edit("spin",float(np.clip(target,-math.pi,math.pi)))
        elif op in ("land","home"):
            b.edit(op)
        elif op=="focus":
            self.view=self.focus()
        elif op=="save":
            b.save(self.path,self.view)
            self.saved=True
            self.notice="Layout saved"
        elif op=="load":
            snap,self.view=b.restore(self.path)
            link.reset(snap)
            self.new_sequence()
            self.notice="Layout restored"
            self.saved=True
            return True
        else:
            raise ValueError("Unknown command")
        if op.startswith('item') or op in ("cycle","focus","drag","home","land","stop","slower","faster") or op.startswith(("plus","minus")):
            self.saved=False
        return False

    def inspector(self,snap):
        b=self.bench
        obj=b.objects[b.selected]
        body=next(x for x in snap.bodies if x.name==b.selected)
        if self.tool=="move":
            values=[f"{v:+.4f} m" for v in body.pose.position_m]
            step="Step    1 mm" if self.fine else "Step    10 mm"
        else:
            # Display ZYX roll, pitch and yaw. Each edit rotates around a world axis.
            r=tf.rotation(body.pose.quat_xyzw)
            angles=[math.atan2(r[2,1],r[2,2]),math.atan2(-r[2,0],math.hypot(*r[:2,0])),
                    math.atan2(r[1,0],r[0,0])]
            values=[f"{math.degrees(v):+.1f}°" for v in angles]
            step="Step    1°" if self.fine else "Step    15°"
        dimensions=" × ".join(f"{x*1000:g}" for x in obj["size_m"])
        if obj["shape"]=="cylinder":
            dimensions="r "+dimensions
        return dict(names=self.labels,entities=self.names,index=self.names.index(b.selected),id=b.selected,instance=obj["instance_id"],
                    detail=f"{dimensions} mm    /    {obj['mass_kg']*1000:g} g",tool=self.tool,values=values,
                    speed=f"Z spin    {round(math.degrees(body.qvel[5]),1)+0.:+.1f}°/s",fine=self.fine,step=step,saved=self.saved)

    def update(self,link,seconds,*,script=None,dump=""):
        b=self.bench
        reset=False
        was_open=self.panel is not None
        if self.cmd:
            movable=isinstance(self.panel,ModelPanel) and not self.panel.stored
            if (not self.panel or movable) and (any(self.cmd["move"]) or any(self.cmd["look"])):
                self.saved=False
                self.view=fly(self.view,self.cmd,seconds*.4)
            for event in self.cmd["edits"]:
                try:
                    if self.dispatch(event,link):
                        reset=True
                        break
                except ProtocolError:
                    raise
                except FileNotFoundError:
                    self.notice="No saved layout"
                except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError) as exc:
                    if event[0] not in ("load","save") and not isinstance(exc,ValueError):
                        raise
                    self.notice=("Layout rejected" if event[0] in ("load","save") else str(exc))[:32]
        steps=0 if self.last is None or reset else max(1,round(seconds*1e9/b.world.dt_ns))
        model=self.panel if isinstance(self.panel,ModelPanel) else None
        if (self.panel or was_open) and (model is None or model.stored):
            # Freeze the presented configuration while advancing real IPC ticks.
            # The private capture world never writes into this World.
            saved=b.trial()
            b.world.observe(steps)
            b.world.data.qpos[:]=saved.qpos
            b.world.data.qvel[:]=saved.qvel
            b.world.data.qacc_warmstart[:]=0
            steps=0
        snap=replace(b.world.observe(steps),preview=self.view)
        play=settings(auto=script is not None,notice=self.notice,dump=dump)
        play["bench"]=self.inspector(snap)
        if model:
            model.prepare(snap)
            play["model_read"]=model.read
        if self.panel:
            play["bench"]["panel"]=self.panel.report()
        if script is not None:
            play["bench"]["input"]=script
        self.notice=""
        stamp_ns=time.perf_counter_ns()
        self.cmd,shot,metrics=frame(link,snap,self.request,play)
        if model:
            shown=play["bench"]["panel"]["result"]
            if self.cmd.get("model_source")!=(shown["source"]["frame_id"] if shown else ""):
                raise ProtocolError("model viewfinder source mismatch")
            if shown:
                metrics["prediction_age_ms"]=(time.perf_counter_ns()-model.record["observed_ns"])/1e6
            model.receive(shot,stamp_ns)
        elif shot:
            arrays,meta=shot
            tag=meta["tag"]
            if (reset or self.last is None or int(tag["simulation_tick"])!=self.last.simulation_tick
                    or int(tag["scene_revision"])!=self.last.scene_revision):
                raise RuntimeError("stale build photo")
            meta["layout"]=dict(manifest_sha256=b.hash,objects={x.name:dict(position_m=list(x.pose.position_m),
                                     quat_xyzw=list(x.pose.quat_xyzw),qvel=list(x.qvel)) for x in self.last.bodies})
            try:
                self.root.mkdir(parents=True,exist_ok=True)
                stamp(self,arrays,meta)
                _,used=commit(self.root,tag["request_id"].zfill(6),arrays,meta,self.budget,metrics=metrics,validation="strict")
                self.budget-=used
                self.notice="SAVED"
            except (OSError,ValueError) as exc:
                self.notice="SAVE FAILED"
                print(self.notice,exc,flush=True)
                if script is not None:
                    raise
        self.last=snap
        return self.cmd,shot,metrics


def run(out,frames=None,*,session=None):
    session=session or Session(out)
    print("LAYOUT",session.path,"PHOTOS",session.root,flush=True)
    with connect(session.bench.cfg,renderer="forward_plus",timeout=20,gameplay=True,
                 diagnostics=out/"faults.jsonl") as link:
        last=perf_counter()
        try:
            while frames is None or link.serial<frames:
                now=perf_counter()
                state,_,_=session.update(link,min(.05,max(.002,now-last)))
                last=now
                if state["quit"]:
                    break
                if session.panel and not isinstance(session.panel,ModelPanel):
                    time.sleep(.02)
        finally:
            if session.panel:
                session.panel.close()
        print("DONE",link.serial,state["size"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("captures/build"))
    p.add_argument("--frames",type=int)
    run(**vars(p.parse_args()))
