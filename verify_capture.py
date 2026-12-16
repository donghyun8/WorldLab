"""P0-B measurements. Each trial writes to a new directory."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from sdk.capture import Collection, Plan, audit


def trial(out,n,validation,writers,measure=False):
    plan=Plan(name=f"{validation}-{writers}",mode="scene",sampling="random",seed=725,
              count=n,quota_mib=16384,validation=validation,writers=writers)
    job=Collection(plan,out,measure=measure)
    print("RUN",job.root,flush=True)
    r=job.run()
    print("END",json.dumps({k:v for k,v in r.items() if k not in ("memory","missing")}),flush=True)
    if r["state"]!="complete":
        raise RuntimeError("incomplete run")
    rows=[json.loads(line) for line in (job.root/"frames.jsonl").read_text().splitlines()]
    assert len(rows)==n and not r["queued"] and not r["missing"]
    assert [x["index"] for x in rows]==list(range(n))
    for key in ("tick","request_id"):
        assert all(int(x[key])<int(y[key]) for x,y in zip(rows,rows[1:]))
    return job.root


def check(path):
    t=perf_counter()
    data=audit(path)
    data.update(elapsed=perf_counter()-t)
    (path/"audit.json").write_text(json.dumps(data,indent=2))
    print("AUDIT",json.dumps(data)[:1000],flush=True)
    assert data["state"]=="complete"


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["compare","long","strict-long","audit"])
    ap.add_argument("out",type=Path)
    a=ap.parse_args()
    if a.mode=="compare":
        for validation,writers in [("strict",0),("collection",0),("collection",1),("collection",2)]:
            check(trial(a.out,100,validation,writers))
    elif a.mode=="strict-long":
        trial(a.out,5000,"strict",2,True)
    elif a.mode=="long":
        check(trial(a.out,5000,"collection",2,True))
    else:
        check(a.out)
