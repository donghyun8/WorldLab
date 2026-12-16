"""Background indexing and bounded page previews for the Studio canvas."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from uuid import uuid4
import json
import os

import numpy as np
from PIL import Image

from dataset import Inventory

PAGE = 8


def filters(text):
    values = {}
    for token in text.split():
        key,value = token.split("=",1)
        if ":" in value:
            lo,hi = value.split(":")
            values[key] = [float(x) if x else None for x in (lo,hi)]
        elif key in ("frame","revision","seed","pixels","width","height","area"):
            values[key] = int(value)
        else:
            values[key] = float(value) if key in ('x','y','z','roll','pitch','yaw','dx','dy','turn','aim','distance','sun','tint','azimuth','elevation') else value
    return values


def preview(sample,channel):
    if channel=="rgb":
        return Image.fromarray(sample["rgb"])
    if channel=="depth":
        z=sample["depth_m"]
        v=np.clip(z/3,0,1)
        color=np.stack((1-v,1-abs(2*v-1),v),axis=-1)
        color[z==0]=0
        return Image.fromarray((color*255).astype(np.uint8))
    mask=sample["instance_id"].astype(np.uint32)
    return Image.fromarray(((mask[...,None]*np.array([131,73,43])+(mask[...,None]>>8)*np.array([19,97,139]))%256).astype(np.uint8))


class InventoryPanel:
    def __init__(self,session):
        self.session=session
        self.base=session.path.parent/"inventory"
        self.base.mkdir(exist_ok=True)
        self.inv=Inventory(self.base/"catalog.sqlite3")
        self.temp=TemporaryDirectory(dir=self.base)
        self.source=session.dataset_root
        self.thread=None
        self.collections=[]
        self.rejected=0
        self.stats=""
        home=os.path.relpath(self.source) if self.source.drive==Path.cwd().drive else str(self.source)
        self.state=dict(inventory=True,home=home,state="loading",version=0)
        self.selected=0
        self.page=self.index=0
        self.channel="rgb"
        self.filters={}
        self.notice=""
        self.overlay=True
        self.handle(["refresh",dict(source=str(self.source))])

    def active(self):
        return self.thread is not None and self.thread.is_alive()

    def report(self):
        return dict(self.state,active=self.active(),notice=self.notice)

    def close(self):
        if self.thread:
            self.thread.join()
        self.temp.cleanup()

    def progress(self,name,n,total):
        self.notice=f"Checking {name}    {n:,} / {total:,}"

    def handle(self,event):
        if self.active():
            return
        def task():
            try:
                self.apply(*event)
            except Exception as exc:
                self.notice=str(exc)[:116]
                self.state=dict(self.state,state="error")
        self.thread=Thread(target=task,name="Inventory")
        self.thread.start()

    def apply(self,key,data=None):
        self.notice=""
        if key=="refresh":
            source=Path(data["source"]).expanduser().resolve(strict=True)
            self.collections=self.inv.rebuild(source,progress=self.progress)
            self.session.dataset_root=self.source=source
            self.selected=self.page=self.index=0
            self.filters={}
            self.rejected=len(self.inv.errors())
            self.stats=""
            self.notice=""
        elif key.startswith("collection"):
            self.selected=int(key[10:])
            self.page=self.index=0
        elif key in ("more","less"):
            self.selected=max(0,min(len(self.collections)-1,self.selected+(5 if key=="more" else -5)))
            self.page=self.index=0
        elif key=="search":
            test=filters(data["query"])
            self.inv.count(**test)
            self.filters=test
            self.stats=""
            self.page=self.index=0
        elif key in ("rgb","depth","instance_id"):
            self.channel=key
        elif key=="boxes":
            self.overlay=not self.overlay
        elif key.startswith("photo"):
            self.index=int(key[5:])
        elif key in ("prev","next"):
            self.page=max(0,self.page+(1 if key=="next" else -1))
            self.index=0
        elif key=="stats":
            if self.stats:
                self.stats=""
            else:
                report=self.inv.statistics(**self.filters)
                lines=[f'{report["frames"]:,} matched   /   {report["negative"]} hidden targets', "   ".join(f"{k}  {v}" for k,v in report["split"].items()), "Visible objects"]
                lines.extend(f"{k}    {v:,}" for k,v in sorted(report["classes"].items(),key=lambda x:-x[1])[:7])
                self.stats="\n".join(lines)
        elif key=="export":
            self.stats=""
            self.notice="Checking split groups and exporting…"
            policy=data["policy"]
            recipe=self.inv.split(seed=int(data["seed"]),by="layout" if policy=="train only" else policy,
                                  ratios=(1,0,0) if policy=="train only" else (.8,.1,.1),**self.filters)
            folder=self.base/("yolo-"+uuid4().hex[:8])
            result=self.inv.export(folder,classes=[s.strip() for s in data["classes"].split(",")],
                                   quota_mib=int(data["quota"]))
            self.notice=f'{folder.name}   /   {result["frames"]} images    {recipe["counts"]}'
        else:
            return
        self.render()

    def render(self):
        version=self.state["version"]+1
        start=self.selected//5*5
        state=dict(inventory=True,home=self.state["home"],state="ready",version=version,
                   selected=self.selected,offset=start,total=len(self.collections),rejected=self.rejected,
                   page=self.page,index=self.index,channel=self.channel,overlay=self.overlay,
                   collections=[],photos=[],boxes=[],count=0,details="",summary="",title="",image="")
        for c in self.collections[start:start+5]:
            state["collections"].append([c["name"][:24],c["frames"],c["state"]])
        if self.collections:
            c=self.collections[self.selected]
            p=c["plan"]
            opts=dict(self.filters,collection=c["cid"])
            if self.filters.get("collection",c["cid"])!=c["cid"]:
                opts["collection"]=""
            total=self.inv.count(**opts)
            self.page=min(self.page,max(0,(total-1)//PAGE))
            rows=self.inv.search(limit=PAGE,offset=self.page*PAGE,**opts)
            state.update(count=total,page=self.page)
            state["summary"]=(f'{c["created"][:19].replace("T"," ")} UTC\n'
                f'{c["mode"].upper()}    /    seed {p["seed"]}    /    {p["validation"]}\n'
                f'{p["width"]} × {p["height"]}    /    {c["bytes"]/2**20:.1f} MiB    /    {c["missing"]} missing\n'
                f'{c["target"]}    /    {c["condition"]}    /    {c["batch"][:14]}')
            state["plan"]=json.dumps(p,indent=2,ensure_ascii=False)
            self.index=min(self.index,max(0,len(rows)-1))
            state["index"]=self.index
            cache=Path(self.temp.name)
            # Two alternating pages. Only one full decoded sample is retained.
            for i,r in enumerate(rows):
                if key_rgb:=r["rgb"]:
                    path=cache/(key_rgb+".jpg")
                    if not path.exists():
                        thumb=preview(self.inv.load(r["fid"]),"rgb")
                        thumb.thumbnail((192,144))
                        thumb.save(path,quality=90)
                    path.touch()
                state["photos"].append([r["idx"],str(path) if key_rgb else ""])
            for old in sorted(cache.glob("*.jpg"),key=lambda f:f.stat().st_mtime_ns,reverse=True)[2*PAGE:]:
                old.unlink()
            if rows:
                r=rows[self.index]
                state["fid"]=r["fid"]
                s=self.inv.load(r["fid"])
                m=s["meta"]
                obj=s["objects"][c["target"]]
                state["title"]=f'{c["name"][:24]}    /    #{r["idx"]:06d}    /    {r["split"] or "unsplit"}'
                state["shape"]=[p["width"],p["height"]]
                if self.channel in m["stored"]:
                    path=cache/f"detail-{version%2}.png"
                    preview(s,self.channel).save(path,compress_level=1)
                    state["image"]=str(path)
                else:
                    self.notice="Channel not saved in this collection"
                for name,o in s["objects"].items():
                    if o["visible_pixels"] and (name==c["target"] or o["semantic"] in
                            ("test_object",self.filters.get("semantic")) or name==self.filters.get("entity")):
                        state["boxes"].append([o["xyxy"],o["semantic"],name==c["target"]])
                fmt=lambda v:"  ".join(f"{x:.3f}" for x in v)
                state["details"]=(f'{c["target"]}  •  {obj["semantic"]}  /  ID {obj["instance_id"]}\n'
                    f'{obj["visible_pixels"]:,} px    •    {obj["xyxy"] or "not visible"}\n'
                    f'XYZ   {fmt(obj["position_m"])} m\nxyzw   {fmt(obj["quat_xyzw"])}\n\n'
                    f'Radius {r["distance"]:.3f} m    /    Az {r["azimuth"]:.1f}°    /    El {r["elevation"]:.1f}°\n'
                    f'Sun {str(r["sun"])[:5]}    /    Tint {str(r["tint"])[:5]}    /    Tick {r["tick"]}\n'
                    f'K   fx {s["K"][0,0]:.1f}   fy {s["K"][1,1]:.1f}   c {s["K"][0,2]:g}, {s["K"][1,2]:g}\n'
                    f'Optical from world\n'+"\n".join(fmt(v) for v in s["T_optical_from_world"][:3]))
                state["calibration"]=r["calibration"]
                state["params"]=json.dumps(m["params"],indent=2)
        state["stats"]=self.stats
        self.state=state
