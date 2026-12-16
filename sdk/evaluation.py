"""Use the same adapter with verified Inventory RGB. Keep results out of the catalog."""
import json
from pathlib import Path
import time

from sdk.detection import Observation


def offline_item(inv,fid):
    item=inv.load(fid)
    m=item["meta"]
    if "rgb" not in item:
        raise ValueError("frame has no RGB")
    row=inv.rows("SELECT cid,distance,azimuth,elevation,sun,tint,split FROM frames WHERE fid=?",[fid])[0]
    c=inv.rows("SELECT mode,condition,target,batch FROM collections WHERE cid=?",[row["cid"]])[0]
    conditions=dict(row,**c,rgb_sha256=m["checksums"]["rgb"]["file"],params=m["params"],target_pixels=m["target_pixels"])
    return Observation.make(item,m,fid),item["objects"],conditions


def append(path,result):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("a",encoding="utf8") as f:
        f.write(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n")


def offline(inv,runner,path,**filters):
    for fid in inv.dataset(**filters).ids:
        start=time.perf_counter()
        item=offline_item(inv,fid)
        record=runner.sync(*item)
        record["ms"]["offline"]=(time.perf_counter()-start)*1000
        append(path,record)
        yield record


def results(path,failures=False,**filters):
    """Iterate JSONL. Numeric intervals are inclusive. No dependence on current splits."""
    def match(v,wanted):
        if isinstance(wanted,tuple):
            a,b=wanted
            return v is not None and (a is None or v>=a) and (b is None or v<=b)
        return v==wanted
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            row=json.loads(line)
            e=row["evaluation"]
            if failures and not (e["fn"] or e["fp"]):
                continue
            if all(match(row["conditions"][k],v) for k,v in filters.items()):
                yield row
