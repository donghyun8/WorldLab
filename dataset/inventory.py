"""One query vocabulary for the Studio panel and offline tools."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3

import numpy as np

from . import catalog
from .split import partition
from .yolo import export
from sensors.camera import digest
from sensors.collection import publish

FIELDS = dict(collection="f.cid",name="c.name",frame="f.idx",mode="c.mode",scene="c.scene",
              layout="c.layout",group="c.batch",condition="c.condition",target="c.target",
              split="f.split",revision="f.revision",profile="f.profile",calibration="f.calibration",
              seed="json_extract(c.spec,'$.plan.seed')")
FIELDS.update({k:"f."+k for k in ("distance","azimuth","elevation","sun","tint","aim")})
OBJECT = dict(entity="o.entity",semantic="o.class",asset="o.asset",width="o.x1-o.x0",
              height="o.y1-o.y0",area="(o.x1-o.x0)*(o.y1-o.y0)")
OBJECT.update({k:"o."+k for k in ("x","y","z","roll","pitch","yaw","dx","dy","turn","pixels")})
SOURCE = " FROM frames f JOIN collections c ON f.cid=c.cid "


def query(negative="include", **filters):
    if negative not in ("include","exclude","only"):
        raise ValueError("negative must be include, exclude or only")
    where, obj, values, args = [], [], [], []
    for k,v in filters.items():
        if k in OBJECT:
            col, terms, vals = OBJECT[k], obj, args
        elif k in FIELDS:
            col, terms, vals = FIELDS[k], where, values
        else:
            raise ValueError("unknown filter "+k)
        if isinstance(v,(tuple,list)):
            lo,hi = v
            for sign,n in ((">=",lo),("<=",hi)):
                if n is not None:
                    terms.append(f"({col}){sign}?")
                    vals.append(n)
        else:
            terms.append(col+"=?")
            vals.append(v)
    # With no explicit entity/class, object predicates refer to the capture target.
    if obj or negative!="include":
        if not {"entity","semantic","asset"}.intersection(filters):
            obj.append("o.entity=c.target")
        if negative=="only":
            # Absence is measured before applying any size/pose restrictions.
            if set(filters).intersection(OBJECT)-{"entity","semantic","asset"}:
                raise ValueError("negative samples have no visible box or pose predicate")
            obj.append("o.pixels>0")
        elif negative=="exclude" or "pixels" not in filters:
            obj.append("o.pixels>0")
        where.append(("NOT " if negative=="only" else "")+
                     "EXISTS (SELECT 1 FROM objects o WHERE o.fid=f.fid AND "+" AND ".join(obj)+")")
    return SOURCE+(" WHERE "+" AND ".join(where) if where else ""), values+args


class Inventory:
    def __init__(self, path):
        self.path = Path(path).resolve()

    def connect(self):
        db = sqlite3.connect(self.path.as_uri()+"?mode=rw",uri=True)
        db.row_factory = sqlite3.Row
        return db

    def rebuild(self,*roots,progress=None):
        if not roots:
            raise ValueError("provide a collection or parent")
        catalog.rebuild(self.path,roots,progress)
        saved=self.path.with_suffix(self.path.suffix+".split.json")
        if saved.exists():
            try:
                self.restore(json.loads(saved.read_bytes()))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                # Frame changes invalidate membership. Never assign fresh data silently.
                with closing(self.connect()) as db, db:
                    db.execute("INSERT INTO errors VALUES (?,?,?)",(str(saved),str(exc),"split"))
        return self.collections()

    def restore(self,recipe):
        """Reproduce the exact selection or leave assignments untouched."""
        return self.split(recipe["seed"],recipe["by"],recipe["ratios"],recipe["holdout"],
                          expected=recipe,**recipe["filters"])

    def rows(self,sql,args=()):
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute(sql,args)]

    def collections(self):
        rows = self.rows("SELECT * FROM collections ORDER BY created DESC,cid")
        for row in rows:
            row["plan"] = json.loads(row.pop("spec"))["plan"]
        return rows

    def errors(self):
        return self.rows("SELECT * FROM errors")

    def search(self,limit=24,offset=0,**filters):
        sql,args = query(**filters)
        return self.rows("SELECT f.*,c.target,c.mode,c.name,c.condition"+sql+
                         " ORDER BY f.cid,f.idx LIMIT ? OFFSET ?",args+[limit,offset])

    def count(self,**filters):
        sql,args = query(**filters)
        return self.rows("SELECT COUNT(*) n"+sql,args)[0]["n"]

    def load(self,fid):
        rows = self.rows("SELECT f.path,f.checksum,f.split,c.root,c.spec"+SOURCE+" WHERE fid=?",[fid])
        if not rows:
            raise KeyError(fid)
        row = rows[0]
        spec = catalog.read_spec(Path(row["root"])/"collection.json")
        if spec != json.loads(row["spec"]):
            raise ValueError("collection changed, rebuild index")
        m,images,boxes = catalog.load(Path(row["path"]),spec)
        if digest(m) != row["checksum"]:
            raise ValueError("frame changed, rebuild index")
        for k,e in spec["entities"].items():
            pose = m["poses"].get(k,e)
            boxes[k].update(semantic=e["semantic"],asset=e.get("asset") or k,
                            position_m=pose["position_m"],quat_xyzw=pose["quat_xyzw"])
        if "depth" in images:
            images["depth_m"] = images.pop("depth").astype(np.float32)/1000
        return dict(fid=fid,split=row["split"],objects=boxes,meta=m,K=np.array(m["K"]),
                    T_optical_from_world=np.array(m["T_optical_from_world"]),**images)

    def statistics(self,**filters):
        sql,args = query(**filters)
        with closing(self.connect()) as db:
            db.execute("CREATE TEMP TABLE chosen AS SELECT f.fid,f.split,f.distance,f.azimuth,"
                       "f.elevation,c.condition,c.target,f.sun,f.tint"+sql,args)
            db.execute("CREATE INDEX selected ON chosen(fid)")
            def counts(col,source="chosen"):
                return dict(db.execute(f"SELECT {col},count(*) FROM {source} GROUP BY 1 ORDER BY 1"))
            result = dict(frames=db.execute("SELECT count(*) FROM chosen").fetchone()[0],
                          split=counts("coalesce(split,'unassigned')"),condition=counts("condition"),
                          errors=counts("kind","errors"),missing_slots=db.execute(
                              "SELECT coalesce(sum(missing),0) FROM collections").fetchone()[0])
            source = "chosen JOIN objects USING(fid)"
            result["negative"] = db.execute("SELECT COUNT(*) FROM "+source+
                                             " WHERE entity=target AND pixels=0").fetchone()[0]
            visible = source+" WHERE pixels>0"
            result["classes"] = counts("class",visible)
            result["box_area_px"] = counts("""CASE WHEN (x1-x0)*(y1-y0)<1024 THEN 'small'
                        WHEN (x1-x0)*(y1-y0)<9216 THEN 'medium' ELSE 'large' END""",visible)
            for k,step in dict(distance=.1,azimuth=15,elevation=10,sun=.5,tint=.1).items():
                result[k] = counts(f"round(floor({k}/{step})*{step},3)",f"chosen WHERE {k} IS NOT NULL")
            return result

    def split(self, seed=42, by="layout", ratios=(.8,.1,.1), holdout=None, expected=None, **filters):
        with closing(self.connect()) as db, db:
            sql,args = query(**filters)
            rows = list(db.execute("SELECT f.fid,f.cid,f.rgb,f.checksum,c.layout,c.scene,c.batch,"
                                   "c.condition,c.mode"+sql+" ORDER BY f.cid,f.idx",args))
            recipe = partition(db,rows,seed,by,ratios,holdout or {},filters)
            if expected is not None and recipe!=expected:
                raise ValueError("split is stale, choose groups again")
            db.execute("UPDATE frames SET split=NULL")
            db.executemany("UPDATE frames SET split=? WHERE fid=?",
                           ((v,k) for k,v in recipe["membership"].items()))
            db.execute("DELETE FROM recipe")
            db.execute("INSERT INTO recipe VALUES (?)",(json.dumps(recipe),))
        if expected is None:
            publish(self.path.with_suffix(self.path.suffix+".split.json"),recipe)
        return recipe

    def recipe(self):
        rows = self.rows("SELECT json FROM recipe")
        if not rows:
            raise ValueError("create a split first")
        return json.loads(rows[0]["json"])

    def export(self,destination,classes=("test_object",),**options):
        return export(self,Path(destination),classes,**options)

    def dataset(self,**filters):
        return Dataset(self,**filters)


class Dataset:
    """Map-style, pickle-safe. Workers open their own short-lived connections."""
    def __init__(self,inventory,**filters):
        sql,args = query(**filters)
        self.inventory = inventory
        self.ids = [r["fid"] for r in inventory.rows("SELECT f.fid"+sql+" ORDER BY f.cid,f.idx",args)]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,index):
        return self.inventory.load(self.ids[index])
