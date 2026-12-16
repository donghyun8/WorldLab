"""Windowed 5k gallery timings plus a screen-space overlay check."""
import argparse
from pathlib import Path
from time import perf_counter, sleep
import json

import numpy as np
from PIL import Image
import psutil

from build_mode import Session
from core.ipc import connect


def overlay(photo,folder):
    # Test the four edges of the partially hidden red brick against raw ID.
    raw=next(folder.glob("Occlusion-*/frames/000001/instance_id.png"))
    with Image.open(raw) as im:
        y,x=np.nonzero(np.array(im)==10001)
    with Image.open(photo) as im:
        image=np.array(im).astype(int)
    # Independent screen expectations for the 816 x 612 viewport at (536,204).
    x0,x1=np.array([min(x),max(x)+1])*816/640+536
    y0,y1=np.array([min(y),max(y)+1])*612/480+204
    cx,cy=round((x0+x1)/2),round((y0+y1)/2)
    offsets=[]
    for at,scan in [(x0,image[cy]),(x1,image[cy]),(y0,image[:,cx]),(y1,image[:,cx])]:
        # Locate gold strokes in the lossy JPEG, away from corner text.
        # Fit the actual two-pixel stroke. The orange occluder also falls
        # within the gold tolerance, so a color-threshold centroid is biased.
        diff=np.linalg.norm(scan-[255,185,108],axis=1)
        centers=np.arange(1,len(scan))
        centers=centers[abs(centers-at)<6]
        best=centers[np.argmin(diff[centers-1]+diff[centers])]
        assert max(diff[best-1],diff[best])<60
        offsets.append(abs(float(best-at)))
    print("overlay",list(map(float,(x0,y0,x1,y1))),"stroke center errors px",offsets)
    assert max(offsets)<=1


def measure(out,source):
    session=Session(out)
    session.dataset_root=source.resolve()
    rss=[]
    elapsed=[]
    with connect(session.bench.cfg,renderer="forward_plus",gameplay=True,timeout=20) as link:
        def send(*events,dump=""):
            return session.update(link,.02,script=list(events),dump=dump)[0]
        def wait():
            start=perf_counter()
            while session.panel.active():
                send()
                sleep(.02)
                if perf_counter()-start>240:
                    raise TimeoutError()
            send()
            state=session.panel.report()
            if state["state"]!="ready" or state["count"]<5000:
                raise RuntimeError(state["notice"])
            return state
        send()
        start=perf_counter()
        send(["key",73])
        send()
        data=wait()
        print("open (includes strict scan)",perf_counter()-start,data["count"],data["rejected"],flush=True)
        assert data["rejected"]==0
        send(dump=(out/"gallery.jpg").resolve())
        proc=psutil.Process()
        for i in range(35):
            t=perf_counter()
            send(["action","next"])
            send()
            data=wait()
            elapsed.append(1000*(perf_counter()-t))
            assert data["page"]==i+1 and len(data["photos"])==8
            assert len(list(Path(session.panel.temp.name).glob("*.jpg")))<=16
            rss.append([proc.memory_info().rss/2**20,sum(c.memory_info().rss for c in proc.children(recursive=True))/2**20])
            print(i+1,elapsed[-1],rss[-1],flush=True)
        m=np.array(rss[5:])
        print(json.dumps(dict(warm=5,n=30,page_ms_median_p95_max=np.percentile(elapsed[5:],[50,95,100]).tolist(),
            rss_mib_python_and_children_start=m[0].tolist(),peak=m.max(axis=0).tolist(),end=m[-1].tolist())))
        send(["action","back"])
        send()
        assert session.panel is None


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("--overlay",nargs=2,type=Path,metavar=("SCREEN","SAMPLES"))
    a=p.parse_args()
    if a.overlay:
        overlay(*a.overlay)
    measure(a.out,a.source)
