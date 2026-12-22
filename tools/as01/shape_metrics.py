"""Offline V2. Union volumes, bidirectional surface samples and section widths."""

import json
import sys
from pathlib import Path

import numpy as np
import trimesh as tm
from scipy.spatial import ConvexHull


def error(src, target):
    pts = np.vstack(
        [
            src.vertices,
            src.triangles_center,
            src.vertices[src.edges_unique].mean(1),
            tm.sample.sample_surface(src, 4096, seed=17)[0],
        ]
    )
    d = np.concatenate(
        [
            tm.proximity.closest_point_naive(target, p)[1]
            for p in np.array_split(pts, 32)
        ]
    )
    return {"n": len(d), "max_mm": 1000 * d.max(), "mean_mm": 1000 * d.mean()}


def widths(hulls):
    # Slice convex polyhedra by lines parallel to the opening width.
    planes = [ConvexHull(m.vertices).equations for m in hulls]
    widths = []
    for x in np.linspace(-0.019, 0.019, 11):
        for z in np.linspace(0.009, 0.031, 23):
            edges = [[], []]
            for eq in planes:
                a, b, c, d = eq.T
                r = -a * x - c * z - d
                if np.any((np.abs(b) < 1e-10) & (r < 0)):
                    continue
                lo = np.max(r[b < -1e-10] / b[b < -1e-10])
                hi = np.min(r[b > 1e-10] / b[b > 1e-10])
                if hi < lo:
                    continue
                if lo <= 0 <= hi:
                    return [0.0]
                if hi < 0:
                    edges[0].append(-hi)
                else:
                    edges[1].append(lo)
            if not all(edges):
                raise ValueError("missing wall")
            widths.append(sum(map(min, edges)) * 1000)
    return widths


def metrics(m, h):
    import manifold3d as mf

    def solid(x):
        return mf.Manifold(
            mf.Mesh64(
                np.array(x.vertices, dtype=float), np.array(x.faces, dtype=np.uint64)
            )
        )

    ref = solid(m)
    union = mf.Manifold.batch_boolean([solid(x) for x in h], mf.OpType.Add)
    plus, minus = union - ref, ref - union
    for item in (ref, union, plus, minus):
        if item.status() != mf.Error.NoError:
            raise ValueError(item.status())
    out = union.to_mesh64()
    u = tm.Trimesh(out.vert_properties, out.tri_verts, process=False)
    if not u.is_volume:
        raise ValueError("invalid union")
    extra = plus.volume()
    missing = minus.volume()
    w = widths(h)
    return {
        "hulls": len(h),
        "vertices": [len(x.vertices) for x in h],
        "extra": extra / m.volume,
        "missing": missing / m.volume,
        "overlap": (sum(x.volume for x in h) - u.volume) / m.volume,
        "source_to_collision": error(m, u),
        "collision_to_source": error(u, m),
        "min_width_mm": min(w),
        "max_width_mm": max(w),
    }


def compute(data):
    def make(x):
        return tm.Trimesh(x["vertices"], x["faces"], process=False)

    m = make(data["visual"])
    return {
        k: metrics(m, [tm.convex.convex_hull(np.asarray(x)) for x in hulls])
        for k, hulls in data["models"].items()
    }


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(
        json.dumps(compute(json.loads(Path(sys.argv[1]).read_bytes())), indent=2)
    )
