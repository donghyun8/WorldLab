"""Drive the real Build/Deploy UI. Keep model records and frame keys with the footage."""
from pathlib import Path
import sys
import shutil
import time

import numpy as np
from experiments.collect_e import studio, connect, look, event, publish
from experiments.train_e import sha


def deploy(root,key):
    t=time.perf_counter()
    out=root/("deploy-"+key)
    video=out/"video"
    video.mkdir(parents=True)
    session=studio(out)
    shutil.copyfile(root/"build/layout-01.json",session.path)
    session.saved=True
    log=[]
    try:
        with connect(session.bench.cfg,renderer="forward_plus",gameplay=True,timeout=25) as link:
            def step(*ev,record=True):
                dest=video/f"{len(log):04}.jpg" if record else ""
                info,shot,metrics=session.update(link,.025,script=list(ev),dump=dest)
                panel=session.panel
                if panel and panel.error:
                    raise RuntimeError(panel.error)
                if record:
                    log.append(dict(frame=len(log),tick=info["shown"]["tag"]["simulation_tick"],
                                    source=info.get("model_source"),actions=ev,age=metrics.get("prediction_age_ms")))
                if shot and panel and panel.record:
                    assert panel.record["source"]["tick"]==int(shot[1]["tag"]["simulation_tick"])
            def hold(n):
                for _ in range(n):
                    step()
            def tap(x,y):
                step(["down",x,y],["up",x,y])
                step()
            hold(4)
            tap(1740,950)
            hold(5)
            before=session.bench.world.data.joint("sample_13").qpos.copy()
            for _ in range(6):
                tap(1823,580)
            assert not np.array_equal(before,session.bench.world.data.joint("sample_13").qpos)
            step(["key",80])
            hold(6)
            step(["field","adapter"],["field","mode"],["field","path",str(root/(key+".pt"))])
            hold(6)
            step(["action","start"])
            step()
            panel=session.panel
            start=time.perf_counter()
            while not panel.record:
                if time.perf_counter()-start>100:
                    raise TimeoutError("no prediction")
                step(record=False)
            assert panel.mode=="sync" and panel.record["model"]["version"]==sha(root/(key+".pt"))
            event(root,"panel_load",start,key=key)
            hold(10)
            step(["action","gt"])
            hold(9)
            step(["action","gt"])
            for u in np.linspace(0,1,52):
                center=session.bench.center
                session.view=look(center+[-.97+.29*u,-.04-.32*u,.78-.12*u],center+[0,-.085,.065])
                step()
            hold(8)
            session.update(link,.025,script=[],dump=out/"view.png")
            assert panel.runner.done==panel.runner.submitted and panel.runner.dropped==0
            event(root,"deploy",t,key=key,done=panel.runner.done,drops=panel.runner.dropped,
                  path=panel.path.name,frames=len(log))
            step(["action","stop"])
            hold(3)
            step(["action","back"])
            hold(4)
    finally:
        if session.panel:
            session.panel.close()
        publish(out/"timeline.json",log)


if __name__=="__main__":
    deploy(Path(sys.argv[1]).resolve(),sys.argv[2])
