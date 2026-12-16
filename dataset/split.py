"""Assign connected collections as units. Never cut a trajectory to meet a ratio."""
from collections import defaultdict, Counter
import math

from sensors.camera import digest

PARTS = ("train","val","test")


def partition(db,rows,seed,by,ratios,holdout,filters):
    if (by not in ("collection","sequence","layout","scene","randomization","asset","condition")
        or len(ratios)!=3 or not all(math.isfinite(r) and r>=0 for r in ratios)
        or not math.isclose(sum(ratios),1.) or not rows):
        raise ValueError("invalid split or empty selection")
    wanted = {k:r for k,r in zip(PARTS,ratios) if r}
    parent = {row["cid"]:row["cid"] for row in rows}
    def find(c):
        while parent[c]!=c:
            parent[c]=parent[parent[c]]
            c=parent[c]
        return c
    first = {}
    def bind(c,field,value):
        other = first.setdefault((field,value),c)
        parent[find(c)] = find(other)
    # An explicit experiment batch and an exact pixel match are always inseparable.
    for row in rows:
        c = row["cid"]
        bind(c,"batch",row["batch"])
        if row["rgb"]:
            bind(c,"rgb",row["rgb"])
        if by in ("scene","condition","layout","asset"):
            bind(c,"layout",row["layout"])
        if by in ("scene","condition"):
            bind(c,by,row[by])
    if by=="asset":
        # All visible instances of selected semantic classes count, including distractors.
        classes = [filters.get("semantic","test_object")]
        db.execute("CREATE TEMP TABLE eligible(fid TEXT PRIMARY KEY,cid TEXT)")
        db.executemany("INSERT INTO eligible VALUES (?,?)",((r["fid"],r["cid"]) for r in rows))
        for c,asset in db.execute("SELECT DISTINCT cid,asset FROM eligible JOIN objects USING(fid)"
                                  " WHERE class=? AND pixels>0",classes):
            bind(c,"asset",asset)
    groups = defaultdict(list)
    for r in rows:
        groups[find(r["cid"])].append(r)
    if len(groups)<len(wanted):
        raise ValueError(f"Need {len(wanted)} independent groups, found {len(groups)}")
    # Pin entire connected components by condition or collection ID.
    assigned = {}
    counts = Counter()
    matched = set()
    for g,members in groups.items():
        keys = {r[key] for r in members for key in ("cid","condition")} & set(holdout)
        matched.update(keys)
        pins = {holdout[k] for k in keys}
        if len(pins)>1 or not pins.issubset(wanted):
            raise ValueError("conflicting holdout")
        if pins:
            assigned[g] = pins.pop()
            counts[assigned[g]] += len(members)
    if matched!=set(holdout):
        raise ValueError("unknown holdout")
    order = sorted(groups.keys()-assigned.keys(),key=lambda g:(-len(groups[g]),digest([seed,g])))
    for i,g in enumerate(order):
        empty = wanted.keys()-counts.keys()
        candidates = [k for k in wanted if k in empty or len(order)-i>len(empty)]
        k = max(candidates,key=lambda k:(len(rows)*wanted[k]-counts[k],digest([seed,g,k])))
        assigned[g]=k
        counts[k]+=len(groups[g])
    if counts.keys()!=wanted.keys():
        raise ValueError("holdout leaves an empty partition")
    return dict(seed=seed,by=by,ratios=list(ratios),filters=filters,holdout=holdout,
                counts=dict(counts),groups={c:find(c) for c in parent},
                fingerprint=digest([(r["fid"],r["checksum"]) for r in rows]),
                membership={r["fid"]:assigned[find(r["cid"])] for r in rows})
