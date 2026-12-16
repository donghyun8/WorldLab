"""Small detection transfer experiment. Run as a module from the repository root."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
from threading import Event, Thread
import time

from experiments.collect_e import CLASSES, event
from sensors.collection import publish


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(root,name,seed=17):
    os.environ["YOLO_OFFLINE"]="true"
    os.environ["YOLO_CONFIG_DIR"]=str(root/"settings")
    import torch
    import ultralytics
    import pynvml as nv
    from dataset import Inventory
    if name=="pilot":
        inv=Inventory(root/"pilot.db")
        inv.rebuild(*(next((root/"raw").glob(f"train_0{i}-*")) for i in (0,1)))
        inv.split(by="layout",ratios=(.5,.5,0),frame=(0,47))
        inv.export(root/"pilot",CLASSES)
    data=root/{"A":"initial","B":"random","C":"focus","pilot":"pilot"}[name]
    init=Path(".tools/weights/yolo11n.pt").resolve()
    assert sha(init)=="0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
    key=name if seed==17 else f"{name}{seed}"
    runs=root/"runs"
    if (runs/key).exists():
        raise FileExistsError(key)
    spec=dict(data=str(data/"dataset.yaml"),project=str(runs),name=key,seed=seed,
              epochs=1 if name=="pilot" else 6,batch=32,imgsz=320,device=0,workers=0,
              optimizer="AdamW",lr0=.001,lrf=.1,warmup_epochs=.5,weight_decay=.0005,
              amp="bf16",deterministic=True,cache="ram",mosaic=0.,close_mosaic=0,
              hsv_h=.01,hsv_s=.25,hsv_v=.25,translate=.06,scale=.15,fliplr=.5,
              plots=False,verbose=False,save=True,patience=0)
    publish(root/(key+"-train.json"),dict(version=ultralytics.__version__,torch=str(torch.__version__),
            init=sha(init),manifest=sha(data/"manifest.json"),args=spec))
    nv.nvmlInit()
    gpu=nv.nvmlDeviceGetHandleByIndex(0)
    stop=Event()
    samples=[]
    def monitor():
        while not stop.wait(.2):
            samples.append([time.time(),nv.nvmlDeviceGetMemoryInfo(gpu).used])
    thread=Thread(target=monitor,daemon=True)
    thread.start()
    t=time.perf_counter()
    try:
        model=ultralytics.YOLO(str(init))
        model.train(**spec)
    finally:
        stop.set()
        thread.join()
        nv.nvmlShutdown()
        publish(root/(key+"-vram.json"),samples)
    rows=list(csv.DictReader((runs/key/"results.csv").open()))
    assert len(rows)==spec["epochs"] and all(float(r["train/box_loss"])>0 and float(r["val/box_loss"])>0 for r in rows)
    path=root/(key+".pt")
    shutil.copyfile(runs/key/"weights/best.pt",path)
    assert list(ultralytics.YOLO(str(path)).names.values())==CLASSES
    publish(path.with_suffix(".classes.json"),dict(enumerate(CLASSES)))
    event(root,"train",t,key=key,sha256=sha(path),peak_gpu=max(x[1] for x in samples),
          torch_allocated=torch.cuda.max_memory_allocated(),torch_reserved=torch.cuda.max_memory_reserved())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("name")
    p.add_argument("--seed",type=int,default=17)
    train(**vars(p.parse_args()))
