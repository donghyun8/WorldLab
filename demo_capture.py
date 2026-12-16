"""Record a deterministic Build UI walkthrough. Waits for actual Worker commits."""
from pathlib import Path
import os
import argparse
import json

from build_mode import Session
from core.ipc import connect
from sensors.collection import audit, read_frame
from PIL import Image
import numpy as np


def demo(out):
    s=Session(out)
    video=(out/"video").resolve()
    video.mkdir()
    recorded=[]
    with connect(s.bench.cfg,renderer="forward_plus",gameplay=True,timeout=20) as link:
        def show(*actions):
            index=len(recorded)
            info,_,_=s.update(link,.05,script=list(actions),dump=video/f"{index:04d}.jpg")
            state=s.panel.report() if s.panel else {"state":"build"}
            recorded.append(dict(index=index,actions=actions,state=state))
            if len(recorded)>750:
                raise RuntimeError("Demo deadline")
        def hold(n):
            for _ in range(n):
                show()
        def wait_for(state):
            while not s.panel or s.panel.report()["state"]!=state:
                if s.panel and s.panel.report()["state"] in ("failed","partial","stopped"):
                    raise RuntimeError(str(s.panel.report()))
                show()
            print(len(recorded),s.panel.report(),flush=True)

        hold(12)
        show(["down",1184,583])
        for i in range(1,19):
            show(["drag",1184-94*i/18,583+41*i/18])
        show(["up",1090,624])
        hold(10)
        show(["key",71])
        hold(12)
        assert s.bench.selected=="brick_15"
        before=s.bench.document(s.view)
        show(["field","name","red-block"],["field","output",os.path.relpath(out/"collections") if out.resolve().drive==Path.cwd().drive else str(out/"collections")])
        hold(6)
        show(["field","mode"],["field","sampling"],["field","count","96"])
        hold(5)
        show(["field","validation"],["field","seed","725"])
        hold(10)
        show(["action","preview"])
        wait_for("preview")
        hold(22)
        sample=np.array(Image.open(s.panel.preview))
        show(["action","run"])
        show()
        while s.panel.job.status["committed"]<10:
            show()
        show(["action","pause"])
        wait_for("paused")
        hold(23)
        show(["action","pause"])
        wait_for("complete")
        hold(26)
        root=s.panel.job.root
        assert audit(root)["valid"]==96
        assert np.array_equal(sample,read_frame(root/"frames"/"000000")[1]["rgb"])
        show(["action","back"])
        show()
        assert s.panel is None and before==s.bench.document(s.view)
        hold(15)
    (out/"timeline.json").write_text(json.dumps(recorded,indent=1))
    print("DEMO",len(recorded),root,"restored, first preview RGB exact")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    demo(p.parse_args().out)
