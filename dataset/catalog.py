"""Rebuildable index. Published directories remain authoritative."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import json
import math
import os
import sqlite3
from types import SimpleNamespace

import numpy as np

from core import transforms as tf
from sensors.camera import digest, MODES
from sensors.collection import read_frame, check_transaction, annotations

SCHEMA = """
CREATE TABLE collections(
 cid TEXT PRIMARY KEY, name TEXT, root TEXT, created TEXT, state TEXT, mode TEXT,
 target TEXT, scene TEXT, layout TEXT, batch TEXT, condition TEXT,
 spec TEXT, frames INTEGER, bytes INTEGER, missing INTEGER);
CREATE TABLE frames(
 fid TEXT PRIMARY KEY, cid TEXT, idx INTEGER, path TEXT, revision INTEGER,
 profile TEXT, calibration TEXT, tick INTEGER, request INTEGER, rgb TEXT, checksum TEXT,
 params TEXT, distance REAL, azimuth REAL, elevation REAL, sun REAL, tint REAL, aim REAL,
 split TEXT, UNIQUE(cid,idx), UNIQUE(cid,request), UNIQUE(cid,tick));
CREATE TABLE objects(
 fid TEXT, entity TEXT, class TEXT, asset TEXT, instance INTEGER, pixels INTEGER,
 x0 INTEGER,y0 INTEGER,x1 INTEGER,y1 INTEGER, x REAL,y REAL,z REAL,
 roll REAL,pitch REAL,yaw REAL, dx REAL,dy REAL,turn REAL, PRIMARY KEY(fid,entity));
CREATE TABLE errors(path TEXT, reason TEXT, kind TEXT);
CREATE TABLE recipe(json TEXT);
"""
INDEXES = """
CREATE INDEX by_class ON objects(class,fid);
CREATE INDEX by_entity ON objects(entity,fid);
CREATE INDEX by_split ON frames(split);
"""
BAD = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError)


def read_spec(file):
    s = json.loads(file.read_bytes())
    expected = s.pop("spec_sha256", None)
    p = s["plan"]
    near, far = s["clip_m"]
    if (not isinstance(s["id"],str) or len(s["id"])!=32 or not all(c in "0123456789abcdef" for c in s["id"])):
        raise ValueError("invalid collection id")
    ids = [e["instance_id"] for e in s["entities"].values()]
    if (s["schema"] != "worldlab.collection/1" or len(set(ids)) != len(ids)
            or any(not 0 < i <= 65535 for i in ids)
            or any(not e["semantic"] for e in s["entities"].values())
            or (p["mode"]=="manual")!=(p["count"] is None)
            or (p["count"] is not None and not 1<=p["count"]<=50000)
            or p["target"] not in s["entities"]
            or (expected is not None and digest(s) != expected)
            or digest(s["profile"]) != s["render_profile_id"]
            or digest(dict(width=p["width"],height=p["height"],fov_y_rad=s["fov_y_rad"],
                           near_m=near,far_m=far)) != s["calibration_id"]
            or digest([s["manifest_sha256"],s["layout"],p["group"]]) != s["group_id"]):
        raise ValueError("collection specification mismatch")
    if expected:
        s["spec_sha256"] = expected
    return s


def load(path, spec):
    m, arrays = read_frame(path)
    check_transaction(spec, m, arrays)
    p = spec["plan"]
    w, h = p["width"], p["height"]
    if (m["depth_unit"]!="mm" or m["depth_invalid"]!=0 or m["pixel_center"]!=[.5,.5]
            or not np.allclose(m["T_optical_from_world"],tf.optical_from_world(SimpleNamespace(**m["camera"])),rtol=0,atol=1e-12)
            or m.get("spec_sha256") != spec.get("spec_sha256")
            or m["scene"] != spec["manifest_sha256"] or m["profile"] != spec["profile"]
            or m["instances"] != {k:v["instance_id"] for k,v in spec["entities"].items()}
            or m["tag"]["camera_id"] != "preview"
            or any(m["sensor"]["passes"][key]["tag"] != m["tag"] for key in MODES)
            or not np.array_equal(m["K"], tf.intrinsic(w,h,spec["fov_y_rad"]))):
        raise ValueError("inconsistent transaction")
    for k, a in arrays.items():
        if (a.shape, a.dtype) != (((h,w,3),np.uint8) if k == "rgb" else ((h,w),np.uint16)):
            raise ValueError("unexpected image format")
    boxes = annotations(arrays["instance_id"], m["instances"]) if "instance_id" in arrays else m["visible"]
    if boxes[p["target"]]["visible_pixels"] != m["target_pixels"]:
        raise ValueError("inconsistent target")
    return m, arrays, boxes


def object_rows(fid, spec, m, boxes):
    for name, info in spec["entities"].items():
        obj = boxes[name]
        pose = m["poses"].get(name, info)
        r = tf.rotation(pose["quat_xyzw"])
        angles = (math.atan2(r[2,1],r[2,2]), math.atan2(-r[2,0],math.hypot(*r[:2,0])),
                  math.atan2(r[1,0],r[0,0]))
        change = m["params"]["changes"].get(name,{})
        yield (fid,name,info["semantic"],info.get("asset") or name,info["instance_id"],
               obj["visible_pixels"],*(obj["xyxy"] or [None]*4),*pose["position_m"],
               *map(math.degrees,angles),*change.get("xy_m",[None,change.get("y_m")]),
               change.get("yaw_deg"))


def inspect_frame(path, spec):
    try:
        m, _, boxes = load(path, spec)
        tag, a, cid = m["tag"], m["params"], spec["id"]
        i = m["index"]
        fid = f"{cid}-{i:06d}"
        delta = np.subtract(m["camera"]["position_m"],m["poses"][spec["plan"]["target"]]["position_m"])
        az = math.degrees(math.atan2(delta[1],delta[0])) % 360
        el = math.degrees(math.atan2(delta[2],math.hypot(*delta[:2])))
        row = (fid,cid,i,str(path),int(tag["scene_revision"]),tag["render_profile_id"],
               tag["calibration_id"],int(tag["simulation_tick"]),int(tag["request_id"]),
               m["checksums"].get("rgb",{}).get("pixels"),digest(m),json.dumps(a),
               a.get("distance",float(np.linalg.norm(delta))),a.get("azimuth",az),
               a.get("elevation",el),a["sun"],a["tint"],a.get("aim"),None)
        size = sum(f.stat().st_size for f in path.iterdir())
        return row, list(object_rows(fid,spec,m,boxes)), size
    except BAD as exc:
        return str(exc)


def register(db, file, pool, progress):
    spec = read_spec(file)
    root, cid, plan = file.parent, spec["id"], spec["plan"]
    result = root/"result.json"
    status = json.loads(result.read_bytes()) if result.exists() else {}
    if status.get("state") == "preview":
        return
    if db.execute("SELECT 1 FROM collections WHERE cid=?", (cid,)).fetchone():
        raise ValueError("duplicate collection ID")
    accepted, size = set(), 0
    paths = []
    for path in sorted((root/"frames").iterdir()):
        if path.is_dir() and path.name.isdecimal() and path.name == f"{int(path.name):06d}":
            paths.append(path)
        else:
            db.execute("INSERT INTO errors VALUES (?,?,?)",(str(path),"unpublished","excluded"))
    for start in range(0,len(paths),32):
        batch = paths[start:start+32]
        for path, data in zip(batch,pool.map(lambda path: inspect_frame(path,spec),batch)):
            if isinstance(data,str):
                db.execute("INSERT INTO errors VALUES (?,?,?)",(str(path),data,"corrupt"))
                continue
            row, objects, n = data
            try:
                db.execute("INSERT INTO frames VALUES ("+",".join("?"*len(row))+")",row)
            except sqlite3.IntegrityError as exc:
                db.execute("INSERT INTO errors VALUES (?,?,?)",(str(path),str(exc),"corrupt"))
                continue
            db.executemany("INSERT INTO objects VALUES ("+",".join("?"*len(objects[0]))+")",objects)
            accepted.add(row[2])
            size += n
        if progress:
            progress(plan["name"],start+len(batch),len(paths))
    manual = plan["mode"]=="manual"
    state = status.get("state","recorded" if manual else "interrupted")
    missing = (len(paths) if manual else plan["count"]) - len(accepted)
    if state == "complete" and missing:
        state = "partial" if accepted else "failed"
    # Missing directories are different from rejected attempts and damaged directories.
    if "missing" in status:
        gone = set(range(plan["count"])) - set(status["missing"]) - {int(x.name) for x in paths}
        for i in gone:
            db.execute("INSERT INTO errors VALUES (?,?,?)",(str(root/"frames"/f"{i:06d}"),"missing","corrupt"))
    created = spec.get("created_utc") or datetime.fromtimestamp(file.stat().st_mtime,timezone.utc).isoformat()
    layout = digest([spec["manifest_sha256"],spec["layout"]["objects"]])
    condition = plan["variable"] if plan["mode"]=="condition" else plan["mode"]
    db.execute("INSERT INTO collections VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
               (cid,plan["name"],str(root),created,state,plan["mode"],plan["target"],
                spec["manifest_sha256"],layout,plan["group"],condition,json.dumps(spec),len(accepted),size,missing))


def rebuild(dest, roots, progress=None):
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp = dest.with_name(dest.name+"."+uuid4().hex+".writing")
    files = set()
    for root in roots:
        root = Path(root).resolve(strict=True)
        # A single collection, an Auto Capture parent or the Build session directory.
        for pattern in ("collection.json","*/collection.json","collections/*/collection.json","photos/*/collection.json"):
            files.update(root.glob(pattern))
    try:
        with closing(sqlite3.connect(tmp)) as db, ThreadPoolExecutor(max_workers=4) as pool:
            db.executescript(SCHEMA)
            for file in sorted(files):
                db.execute("SAVEPOINT collection")
                try:
                    register(db,file,pool,progress)
                except BAD as exc:
                    db.execute("ROLLBACK TO collection")
                    db.execute("INSERT INTO errors VALUES (?,?,?)",(str(file),str(exc),"collection"))
                db.execute("RELEASE collection")
            db.executescript(INDEXES)
            db.commit()
        os.replace(tmp,dest)
    finally:
        tmp.unlink(missing_ok=True)
