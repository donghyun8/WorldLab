"""Record real Godot frames from scripted Studio controls, including async work."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from build_mode import Session
from core.ipc import connect
from dataset import verify_export


def demo(out,source):
    s=Session(out)
    s.dataset_root=source.resolve()
    video=(out/"video").resolve()
    video.mkdir()
    timeline=[]
    with connect(s.bench.cfg,renderer="forward_plus",gameplay=True,timeout=20) as link:
        def frame(*events):
            i=len(timeline)
            s.update(link,.05,script=list(events),dump=video/f"{i:04d}.jpg")
            state=s.panel.report() if s.panel else {}
            if state.get("state")=="error":
                raise RuntimeError(state)
            timeline.append([i,events,state.get("version"),state.get("title"),state.get("notice")])
        def hold(n):
            for _ in range(n):
                frame()
        def act(key,*fields,n=14):
            frame(*fields,["action",key])
            frame()
            start=perf_counter()
            while s.panel and s.panel.active():
                frame()
                if perf_counter()-start>30:
                    raise TimeoutError(key)
            hold(n)
            print(key,len(timeline),timeline[-1][2:],flush=True)
        hold(9)
        frame(["key",73])
        hold(10)
        while s.panel.active():
            frame()
        hold(10)
        assert s.panel.state["count"]==9
        act("photo4")
        assert "0 px " in s.panel.state["details"]
        act("depth")
        act("instance_id")
        act("photo1")
        act("rgb")
        act("search",["field","query","negative=only"])
        assert s.panel.state["count"]==1
        act("search",["field","query",""],n=5)
        act("slot1")
        act("photo5")
        act("slot2")
        for i in [1,2,3,4,5,6,7]:
            act("photo"+str(i),n=3)
        act("next")
        act("prev",n=6)
        act("export",n=21)
        act("stats",n=20)
        path=next(s.panel.base.glob("yolo-*"))
        print(verify_export(path))
        act("back",n=12)
        assert s.panel is None
    (out/"timeline.json").write_text(json.dumps(timeline,indent=1))
    print("DEMO",len(timeline))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("source",type=Path)
    demo(**vars(p.parse_args()))
