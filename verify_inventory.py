"""P0-C scale check. Run against a real 5k collection and independent holdouts."""
import argparse
from contextlib import closing
from pathlib import Path
import json
import sqlite3
from time import perf_counter
import psutil

from dataset.catalog import rebuild


def measure(dest, roots):
    proc = psutil.Process()
    rss = lambda: round(proc.memory_info().rss/2**20,2)
    samples = [rss()]
    def report(name,n,total):
        samples.append(rss())
        if n%512 == 0 or n == total:
            print(name,n,total,samples[-1],flush=True)
    before = None
    for i in range(2):
        start = perf_counter()
        rebuild(dest, roots, report)
        with closing(sqlite3.connect(dest)) as db:
            counts = db.execute("select name,state,frames,bytes,missing from collections").fetchall()
            signature = db.execute("select fid,checksum from frames order by fid").fetchall()
            errors = db.execute("select * from errors").fetchall()
            print(json.dumps(dict(run=i,seconds=perf_counter()-start,collections=counts,errors=errors[:3],
                   total=len(signature),db_bytes=dest.stat().st_size,rss_mib=[samples[0],max(samples),rss()],
                   identical=signature==before if i else None)),flush=True)
            assert not errors and len(signature)>=5000 and (not i or before==signature)
            before = signature


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("db",type=Path)
    p.add_argument("roots",nargs="+")
    a=p.parse_args()
    measure(a.db,a.roots)
