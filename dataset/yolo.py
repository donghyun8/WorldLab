"""Portable, atomic YOLO detection export. The source masks stay untouched."""
from collections import Counter
from io import BytesIO
from pathlib import Path
from uuid import uuid4
import hashlib
import json
import os
import shutil
import time

from PIL import Image
from sensors.camera import digest
from .split import PARTS


def sha(data):
    return hashlib.sha256(data).hexdigest()


def label(objects,classes,w,h):
    lines = []
    for obj in objects.values():
        if obj["semantic"] not in classes or not obj["visible_pixels"]:
            continue
        a,b,c,d = obj["xyxy"]
        if not (0<=a<c<=w and 0<=b<d<=h):
            raise ValueError("box outside image")
        lines.append("%d %.10f %.10f %.10f %.10f\n" % (
            classes.index(obj["semantic"]),(a+c)/(2*w),(b+d)/(2*h),(c-a)/w,(d-b)/h))
    return "".join(lines).encode()


def export(inv,dest,classes,*,portable=True,negative="include",quota_mib=4096):
    """portable=False opts into shared hard links. Treat the result as read-only."""
    if dest.exists():
        raise FileExistsError(dest)
    recipe = inv.recipe()
    if (not classes or len(classes)!=len(set(classes)) or isinstance(classes,str)
            or negative not in ("include","exclude","only")):
        raise ValueError("invalid classes or negative policy")
    known = {r["class"] for r in inv.rows("SELECT DISTINCT class FROM objects")}
    if not set(classes)<=known:
        raise ValueError("unknown semantic class")
    if recipe["by"]=="asset" and list(classes)!=[recipe["filters"].get("semantic","test_object")]:
        raise ValueError("asset split only covers the chosen semantic class")
    rows = inv.rows("SELECT fid,cid,path,checksum,split,rgb FROM frames WHERE split IS NOT NULL ORDER BY cid,idx")
    if (digest([(r["fid"],r["checksum"]) for r in rows])!=recipe["fingerprint"] or
        {r["fid"]:r["split"] for r in rows}!=recipe["membership"]):
        raise ValueError("split membership changed")
    tmp = dest.with_name(dest.name+"."+uuid4().hex+".writing")
    tmp.mkdir(parents=True)
    quota = min(int(quota_mib*2**20),shutil.disk_usage(tmp).free)
    used = 0
    def write(path,data,source=None):
        nonlocal used
        used += len(data)
        if used>quota:
            raise OSError("export quota exceeded")
        if source and not portable:
            os.link(source,path)
        else:
            path.write_bytes(data)
    try:
        for part in PARTS:
            for folder in ("images","labels"):
                (tmp/folder/part).mkdir(parents=True)
        config = dict(names=list(classes), **{p:"images/"+p for p in PARTS})
        write(tmp/"dataset.yaml",json.dumps(config,ensure_ascii=False,indent=2).encode())
        records = {}
        seen = {}
        duplicates = []
        for row in rows:
            fid,part = row["fid"],row["split"]
            if not row["rgb"]:
                raise ValueError("missing RGB for "+fid)
            sample = inv.load(fid)
            raw = (Path(row["path"])/"rgb.png").read_bytes()
            if sha(raw)!=sample["meta"]["checksums"]["rgb"]["file"]:
                raise ValueError("RGB changed during export")
            h,w = sample["rgb"].shape[:2]
            text = label(sample["objects"],classes,w,h)
            if (negative=="exclude" and not text) or (negative=="only" and text):
                continue
            if row["rgb"] in seen:
                if seen[row["rgb"]]!=(part,sha(text)):
                    raise ValueError("duplicate image with conflicting labels or split")
                duplicates.append(fid)
                continue
            seen[row["rgb"]]=(part,sha(text))
            write(tmp/"images"/part/(fid+".png"),raw,Path(row["path"])/"rgb.png")
            write(tmp/"labels"/part/(fid+".txt"),text)
            records[fid] = dict(split=part,group=recipe["groups"][row["cid"]],size=[w,h],
                                image=sha(raw),pixels=row["rgb"],label=sha(text))
        if {r["split"] for r in records.values()}!=set(recipe["counts"]):
            raise ValueError("export policy leaves an empty split")
        manifest = dict(schema="worldlab.yolo/1",classes=list(classes),recipe=recipe,negative=negative,
                        portable=portable,duplicates=duplicates,frames=records)
        write(tmp/"manifest.json",json.dumps(manifest,indent=1).encode())
        report = verify_export(tmp)
        # On Windows a transient open handle can deny a directory rename.
        # Keep the validated tree private, retry only this atomic operation.
        for delay in (0,.05,.1,.2,.4,.8,1.6):
            if delay:
                time.sleep(delay)
            try:
                tmp.rename(dest)
                break
            except PermissionError:
                if os.name!="nt" or dest.exists() or delay==1.6:
                    raise
        return dict(report,bytes=used,duplicates=len(duplicates))
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def verify_export(root):
    root = Path(root)
    manifest = json.loads((root/"manifest.json").read_bytes())
    recipe = manifest["recipe"]
    config = json.loads((root/"dataset.yaml").read_bytes())
    if config != dict(names=manifest["classes"],**{p:"images/"+p for p in PARTS}):
        raise ValueError("class map or paths changed")
    groups, pixels, expected = {}, set(), set()
    counts = Counter()
    empty = boxes = 0
    for fid,record in manifest["frames"].items():
        if len(fid)!=39 or fid[32]!="-" or not fid[33:].isdigit() or any(c not in "0123456789abcdef" for c in fid[:32]):
            raise ValueError("invalid frame ID")
        part = record["split"]
        cid = fid.rsplit("-",1)[0]
        group = recipe["groups"][cid]
        if (part not in PARTS or recipe["membership"][fid]!=part or group!=record["group"]
                or groups.setdefault(group,part)!=part or record["pixels"] in pixels):
            raise ValueError("split leakage or duplicate")
        pixels.add(record["pixels"])
        counts[part]+=1
        image,label_path = root/"images"/part/(fid+".png"),root/"labels"/part/(fid+".txt")
        expected.update((image,label_path))
        raw,text = image.read_bytes(),label_path.read_bytes()
        if sha(raw)!=record["image"] or sha(text)!=record["label"]:
            raise ValueError("corrupt pair "+fid)
        with Image.open(BytesIO(raw)) as im:
            if im.mode!="RGB" or list(im.size)!=record["size"] or sha(im.tobytes())!=record["pixels"]:
                raise ValueError("invalid RGB")
        empty+=int(not text)
        for line in text.splitlines():
            k,x,y,w,h = line.split()
            x,y,w,h = map(float,(x,y,w,h))
            if not (0<=int(k)<len(config["names"]) and 0<w<=1 and 0<h<=1
                    and w/2-1e-9<=x<=1-w/2+1e-9 and h/2-1e-9<=y<=1-h/2+1e-9):
                raise ValueError("invalid normalized label")
            boxes+=1
    if manifest["negative"]=="include":
        if set(manifest["frames"]) | set(manifest["duplicates"]) != set(recipe["membership"]):
            raise ValueError("missing frame")
    actual = {p for kind in ("images","labels") for p in (root/kind).rglob("*")
              if p.is_file() and p.suffix!=".cache"}
    if actual!=expected or not counts:
        raise ValueError("unpaired files")
    return dict(frames=sum(counts.values()),split=dict(counts),boxes=boxes,negative=empty)
