"""Live sensor example. Start the same adapters from the Studio panel with P."""
import argparse
from pathlib import Path
import time

from build_mode import Session
from core.ipc import connect


def demo(out,adapter,device,size):
    s=Session(out)
    target=out.resolve()/"view.png"
    with connect(s.bench.cfg,renderer="forward_plus",gameplay=True,timeout=20) as link:
        def send(*events,dump=""):
            return s.update(link,.016,script=list(events),dump=dump)
        send()
        send(["key",80])
        send()
        assert s.panel
        fields=[["field","adapter"]] if adapter=="yolo" else []
        if adapter=="yolo" and device=="cpu":
            fields.append(["field","device"])
        send(*fields,["field","size",str(size)],["action","start"])
        send()
        start=time.perf_counter()
        try:
            while not s.panel.record or s.panel.runner.done<5:
                if s.panel.error or time.perf_counter()-start>100:
                    raise RuntimeError(s.panel.error or "model start timeout")
                send()
            send(dump=target)
            print(s.panel.report(),flush=True)
            send(["action","stop"])
            send()
            send(["action","back"])
            send()
            assert s.panel is None
        finally:
            if s.panel:
                s.panel.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--adapter",default="opencv")
    p.add_argument("--device",default="cpu")
    p.add_argument("--size",default=320,type=int)
    demo(**vars(p.parse_args()))
