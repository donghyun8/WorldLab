"""Offline CLI for OpenCV, YOLO and external module:Class adapters."""
import argparse
from pathlib import Path

from dataset import Inventory
from sdk.deploy import Config, Runner
from sdk.evaluation import offline, results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("db",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--adapter",default="opencv")
    p.add_argument("--path",default="examples/red.json")
    p.add_argument("--device",default="cpu")
    p.add_argument("--size",type=int,default=320)
    p.add_argument("--confidence",type=float,default=.25)
    p.add_argument("--iou",type=float,default=.5)
    p.add_argument("--split",choices=["train","val","test"])
    a=p.parse_args()
    if a.output.exists():
        p.error("choose a new output file")
    inv=Inventory(a.db)
    cfg=Config(a.adapter,a.path,a.device,a.size,a.confidence,a.iou)
    opts={"split":a.split} if a.split else {}
    with Runner(cfg) as runner:
        print(runner.model)
        for r in offline(inv,runner,a.output,**opts):
            print(r["source"]["frame_id"],[v["label"] for v in r["detections"]],
                  {k:r["evaluation"][k] for k in ("tp","fp","fn")},r["ms"])
    if runner.done:
        print("processed",runner.done,"failed matches",sum(1 for _ in results(a.output,failures=True)))
        print("low light frames",sum(1 for _ in results(a.output,sun=(0,2))))


if __name__=="__main__":
    main()
