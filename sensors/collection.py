"""Read committed collections, including after an interrupted producer."""
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from sensors.camera import MODES
from sensors.storage import seal


def publish(path,obj):
    tmp=path.with_suffix(".writing")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1),encoding="utf8")
    os.replace(tmp,path)


def box(labels,number):
    mask=labels==number
    rows=np.flatnonzero(mask.any(axis=1))
    if not rows.size:
        return None
    cols=np.flatnonzero(mask.any(axis=0))
    return [int(cols[0]),int(rows[0]),int(cols[-1]+1),int(rows[-1]+1)]


def annotations(labels,instances):
    """Visible-only XYXY, zero origin, right/bottom excluded. Empty -> None."""
    counts=np.bincount(labels.ravel(),minlength=65536)
    return {k:dict(instance_id=i,visible_pixels=int(counts[i]),
                   xyxy=box(labels,i) if counts[i] else None) for k,i in instances.items()}


def read_frame(path,*,pixels=True):
    path=Path(path)
    if not path.name.isdecimal():
        raise ValueError("Only published numeric directories are readable")
    m=json.loads((path/"frame.json").read_bytes())
    expected=m.pop("metadata_sha256")
    if m.pop("status")!="committed" or seal(m)!=expected or int(path.name)!=m["index"]:
        raise ValueError("metadata or index mismatch")
    keys=m["stored"]
    if not keys or not set(keys)<=set(MODES) or set(keys)!=m["checksums"].keys():
        raise ValueError("bad frame membership")
    arrays={}
    for key in keys:
        raw=(path/(key+".png")).read_bytes()
        checksum=m["checksums"][key]
        if hashlib.sha256(raw).hexdigest()!=checksum["file"]:
            raise ValueError("changed "+key)
        if pixels:
            with Image.open(BytesIO(raw)) as image:
                data=np.array(image)
            if hashlib.sha256(data).hexdigest()!=checksum["pixels"]:
                raise ValueError("decoded pixel mismatch")
            arrays[key]=data
    return m,arrays


def visible(path):
    path=Path(path)
    m,images=read_frame(path)
    if "instance_id" in images:
        return annotations(images["instance_id"],m["instances"])
    return m["visible"]


def check_transaction(spec,m,arrays):
    count=spec["plan"]["count"]
    tag=m["tag"]
    if (m["collection_id"]!=spec["id"] or m["group_id"]!=spec["group_id"] or
        (m["index"] not in range(count) if count is not None else m["index"]!=int(tag["request_id"])) or
        tag["modalities"]!=MODES or m["stored"]!=spec["plan"]["channels"] or tag["episode_id"]!=spec["episode_id"] or
        tag["collection_id"]!=spec["id"] or tag["render_profile_id"]!=spec["render_profile_id"] or
        tag["calibration_id"]!=spec["calibration_id"] or int(tag["scene_revision"])!=spec["revision"] or
        m["time_ns"]!=int(tag["simulation_tick"])*spec["dt_ns"]):
        raise ValueError("foreign or invalid transaction")
    if "instance_id" in arrays:
        labels=arrays["instance_id"]
        if ("depth" in arrays and not np.array_equal(labels==0,arrays["depth"]==0)):
            raise ValueError("coverage mismatch")
        if not np.isin(labels,[0,*m["instances"].values()]).all():
            raise ValueError("unknown ID")
        if np.count_nonzero(labels==m["instances"][spec["plan"]["target"]])!=m["target_pixels"]:
            raise ValueError("bad target count")


def audit(root,*,recover=False,pixels=True):
    """Offline only: recover=True requires the producer to be stopped."""
    root=Path(root)
    spec=json.loads((root/"collection.json").read_bytes())
    count=spec["plan"]["count"]
    valid=[]
    corrupt=[]
    unfinished=[]
    seen=set()
    frames=root/"frames"
    for path in sorted(frames.iterdir()):
        if not path.is_dir() or path.suffix==".aborted":
            continue
        if path.suffix==".writing":
            unfinished.append(path.name)
            if recover:
                path.rename(frames/(uuid4().hex+".aborted"))
            continue
        try:
            m,arrays=read_frame(path,pixels=pixels)
            check_transaction(spec,m,arrays)
            if m["index"] in seen:
                raise ValueError("duplicate index")
            valid.append(m["index"])
            seen.add(m["index"])
        except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
            corrupt.append([path.name,str(exc)])
            if recover:
                path.rename(frames/(uuid4().hex+".aborted"))
    missing=sorted(set(range(count))-seen) if count is not None else []
    result=dict(valid=len(valid),missing=missing,corrupt=corrupt,unfinished=unfinished,
                state="complete" if not (missing or corrupt or unfinished) else "partial" if valid else "failed")
    if recover:
        publish(root/"recovery.json",result)
    return result
