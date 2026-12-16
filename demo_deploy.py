"""Record actual Studio UI, omitting long model initialization waits from the video."""
import argparse
from pathlib import Path
from time import perf_counter
import json
import numpy as np

from build_mode import Session
from core.ipc import connect
from sdk.sampling import look


def demo(out,source):
    s=Session(out)
    s.dataset_root=source.resolve()
    video=out.resolve()/"video"
    video.mkdir()
    log=[]
    try:
        with connect(s.bench.cfg,renderer="forward_plus",gameplay=True,timeout=20) as link:
            def step(*actions,record=True):
                dest=video/f"{len(log):04d}.jpg" if record else ""
                info,_,metrics=s.update(link,.025,script=list(actions),dump=dest)
                if s.panel and getattr(s.panel,"error",""):
                    raise RuntimeError(s.panel.error)
                if record:
                    log.append(dict(frame=len(log),actions=actions,source=info.get("model_source"),
                                    age=metrics.get("prediction_age_ms"),tick=info["shown"]["tag"]["simulation_tick"]))
            def hold(n):
                for _ in range(n):
                    step()
            def press(*keys):
                step(*[["action",k] for k in keys])
                step()
            def ready():
                t=perf_counter()
                while not s.panel.record:
                    if perf_counter()-t>110:
                        raise TimeoutError("deployment")
                    step(record=False)
                hold(4)
                print("READY",len(log),s.panel.record["model"]["id"],s.panel.record["source"],flush=True)
            def evidence(name):
                info,_,_=s.update(link,.025,script=[],dump=(out/(name+".png")).resolve())
                print(name,len(log),info["model_source"],flush=True)

            hold(10)
            step(["key",80])
            hold(16)
            press("start")
            ready()
            hold(14)
            evidence("color")
            press("gt")
            hold(14)
            press("pred","gt")
            hold(14)
            press("pred")
            for t in np.linspace(0,1,45):
                s.view=look(np.array([-1.94+.23*t,-1.08-.50*t,1.67-.22*t]),np.array([-1.,-1.23-.3*t,1.03]))
                step()
            press("wide")
            hold(20)
            press("wide","stop")
            step(["field","adapter"],["field","size","640"])
            hold(14)
            press("start")
            hold(6)
            ready()
            assert s.panel.record["model"]["device"]=="cuda"
            hold(16)
            for t in np.linspace(0,1,42):
                s.view=look(np.array([-1.71+.23*t,-1.58-.65*t,1.45-.20*t]),np.array([-1.,-1.53-.68*t,1.03]))
                step()
            hold(20)
            evidence("yolo")
            press("stop")
            press("back")
            hold(8)
            step(["key",73])
            step()
            while s.panel.active():
                step(record=False)
            hold(14)
            press("photo4")
            while s.panel.active():
                step(record=False)
            hold(15)
            fid=s.panel.state["fid"]
            press("inspect_model")
            hold(6)
            press("start")
            ready()
            assert s.panel.record["source"]["frame_id"]==fid
            print("OFFLINE EXACT",fid)
            hold(24)
            evidence("inventory")
            press("back")
            hold(12)
            assert not s.panel
    finally:
        if s.panel:
            s.panel.close()
        (out/"timeline.json").write_text(json.dumps(log,indent=1))
        print("RECORDED",len(log))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("source",type=Path)
    demo(**vars(p.parse_args()))
