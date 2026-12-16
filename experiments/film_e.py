"""Produce an edited demo from Godot dumps, original predictions and actual training history."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image, ImageDraw, ImageFont
from experiments.collect_e import studio, connect, publish


def gallery(root):
    out=root/"gallery"
    video=out/"video"
    video.mkdir(parents=True)
    s=studio(out)
    s.dataset_root=next((root/"raw").glob("train_00-*"))
    log=[]
    with connect(s.bench.cfg,renderer="forward_plus",gameplay=True,timeout=25) as link:
        def frame(*events):
            s.update(link,.025,script=list(events),dump=video/f"{len(log):04}.jpg")
            state=s.panel.report() if s.panel else {}
            log.append([events,state.get("title"),state.get("notice")])
            if state.get("state")=="error":
                raise ValueError(state["notice"])
        def wait():
            t=time.perf_counter()
            frame()
            while s.panel.active():
                if time.perf_counter()-t>60:
                    raise TimeoutError("index")
                frame()
            for _ in range(12):
                frame()
        try:
            frame()
            frame(["key",73])
            wait()
            assert s.panel.state["count"]==200
            for key in ("photo4","depth","instance_id","rgb"):
                frame(["action",key])
                wait()
            frame(["field","query","semantic=cube pixels=100: distance=1.0:1.5"],["action","search"])
            wait()
            assert 0<s.panel.state["count"]<200
        finally:
            if s.panel:
                s.panel.close()
            publish(out/"timeline.json",log)


def movie(root,dest):
    fonts={n:ImageFont.truetype("C:/Windows/Fonts/"+("segoeuib.ttf" if n>=35 else "segoeui.ttf"),n)
           for n in [24,28,36,44,62]}
    cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
         "-s","1920x1080","-r","16","-i","-","-an","-c:v","libx264","-crf","18",
         "-pix_fmt","yuv420p","-movflags","+faststart",str(dest)]
    f=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    count=0
    chapters={}
    def send(im,n=1):
        nonlocal count
        raw=im.tobytes()
        for _ in range(n):
            f.stdin.write(raw)
        count+=n
    def scene(name):
        chapters[name]=count
        for path in sorted((root/name/"video").glob("*.jpg")):
            with Image.open(path) as im:
                assert im.size==(1920,1080) and im.mode=="RGB"
                send(im)
    def card(title,note):
        im=Image.new("RGB",(1920,1080),"#102530")
        d=ImageDraw.Draw(im)
        d.text((112,90),"WORLDLAB     /     STUDIO  01                                      PERCEPTION     +     01",
               font=fonts[28],fill="#66dccd")
        d.text((112,194),title,font=fonts[62])
        d.text((116,300),note,font=fonts[36],fill="#a7c5d2")
        return im,d
    def train(key):
        chapters["train-"+key]=count
        rows=list(csv.DictReader((root/"runs"/key/"results.csv").open()))
        for i in range(1,len(rows)+1):
            im,d=card("Training   /   Model "+key,
                      "YOLO11n    •    RTX 3070    •    actual epoch history    /    time compressed")
            for j,(col,color,label) in enumerate([("train/box_loss","#ffb969","Train box loss"),
                                                   ("val/box_loss","#64dbca","Validation box loss")]):
                vals=[float(row[col]) for row in rows[:i]]
                pts=[(122+200*q,870-(v-.2)*1180) for q,v in enumerate(vals)]
                if i>1:
                    d.line(pts,fill=color,width=6)
                for x,y in pts:
                    d.ellipse((x-9,y-9,x+9,y+9),fill=color)
                d.text((1280,460+140*j),label,font=fonts[36],fill=color)
                d.text((1280,507+140*j),f"{vals[-1]:.4f}",font=fonts[44])
            for q in range(i):
                d.text((112+200*q,893),str(q+1),font=fonts[28])
            d.text((1280,788),f"Epoch  {i} / 6     •     {float(rows[i-1]['time']):.1f} s",font=fonts[36])
            send(im,10 if i<6 else 22)
    try:
        scene("build")
        scene("gallery")
        train("A")
        scene("deploy-A")
        chapters["validation"]=count
        decision=json.loads((root/"decision.json").read_bytes())
        condition=decision["selected"]
        axis,(lo,hi)=next(iter(decision["settings"].items()))
        im,d=card("Where did the detector miss?",f"Validation    /    {axis}    {lo} to {hi}")
        v=decision["validation"][condition]
        d.text((116,433),f"{v['fn']} misses   /   {v['n']} objects",font=fonts[62],fill="#ffb969")
        d.text((116,605),"B    + 800 random frames",font=fonts[44])
        d.text((116,683),f"C    + 800 targeted frames    /    {condition}",font=fonts[44],fill="#64dbca")
        d.text((116,845),"Same initial weights, batch size, epochs and fixed test set",font=fonts[36])
        send(im,65)
        train("C")
        scene("deploy-C")
        chapters["test"]=count
        scores=json.loads((root/"comparison.json").read_bytes())
        im,d=card("Held-out test   /   1,050 frames","Training seed 17    •    confidence 0.25    •    IoU 0.50    •    AP from Ultralytics")
        for i,text in enumerate(["Model","Recall","Targeted recall","mAP50-95"]):
            d.text((116+430*i,463),text,font=fonts[36],fill="#a7c5d2")
        for j,k in enumerate("ABC"):
            row=scores[k]
            for i,value in enumerate([["A   Base","B   Random","C   Targeted"][j],row["test"]["recall"],
                                      row["focus"]["recall"],row["standard"]["mAP50_95"]]):
                d.text((116+430*i,551+j*102),value if not i else f"{value:.2%}",font=fonts[44],
                       fill=["#f4f7fc","#ffb969","#64dbca"][j])
        send(im,94)
    finally:
        f.stdin.close()
        assert f.wait()==0
    publish(root/"chapters.json",dict(fps=16,frames=count,start=chapters))


if __name__=="__main__":
    if sys.argv[2]=="gallery":
        gallery(Path(sys.argv[1]).resolve())
    else:
        movie(Path(sys.argv[1]),Path(sys.argv[2]))
