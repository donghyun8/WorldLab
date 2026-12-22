"""Isolated STL -> SI geometry, mass properties and convex components."""

import argparse
import inspect
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import coacd
import numpy as np
import trimesh as tm
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def solid(path, unit):
    if unit not in ("m", "mm") or path.suffix.lower() != ".stl":
        raise ValueError("STL with explicit m or mm required")
    raw = tm.load_mesh(path, process=False)
    xyz = np.asarray(raw.triangles).reshape(-1, 3)
    if len(xyz) < 12 or not np.isfinite(xyz).all():
        raise ValueError("missing/nonfinite vertices")
    v, i = np.unique(xyz, axis=0, return_inverse=True)
    f = i.reshape(-1, 3)
    mesh = tm.Trimesh(v * {"mm": 0.001, "m": 1.0}[unit], f, process=False)
    if (
        len(np.unique(np.sort(f, axis=1), axis=0)) != len(f)
        or not np.all(mesh.area_faces > 0)
        or not mesh.is_volume
        or mesh.body_count != 1
        or len(mesh.split(only_watertight=False, repair=False)) != 1
    ):
        raise ValueError("expected a single closed oriented manifold solid")
    # Every vertex link must be one cycle, including at pinched vertices.
    links = [{} for _ in v]
    for a, b, c in f:
        for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
            links[x][y] = z
    for ring in links:
        start = x = next(iter(ring))
        while x in ring:
            x = ring.pop(x)
        if x != start or ring:
            raise ValueError("non-manifold vertex")
    return mesh


def check_com(v, c):
    planes = ConvexHull(v).equations
    if not np.isfinite(c).all() or np.max(planes[:, :3] @ c + planes[:, 3]) > 1e-12:
        raise ValueError("CoM outside source convex hull")


def principal(I):
    if not np.isfinite(I).all() or not np.array_equal(I, I.T):
        raise ValueError("non-symmetric tensor")
    w, R = np.linalg.eigh(I)
    if w[0] <= 0 or w[2] >= w[0] + w[1]:
        raise ValueError("nonphysical volume inertia")
    # Resolve signs and repeated eigenspaces by projecting fixed asset axes.
    for group in np.split(
        np.arange(3), np.flatnonzero(np.diff(w) > 64 * np.finfo(float).eps * w[-1]) + 1
    ):
        P = R[:, group] @ R[:, group].T
        for k in group:
            axis = P[:, np.argmax(P.diagonal())]
            R[:, k] = axis / np.linalg.norm(axis)
            P = P - np.outer(R[:, k], R[:, k])
    if np.linalg.det(R) < 0:
        R[:, -1] *= -1
    if not np.allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-12) or np.linalg.norm(
        (R * w) @ R.T - I
    ) > 1e-12 * np.linalg.norm(I):
        raise ValueError("principal axes")
    return w, Rotation.from_matrix(R).as_quat(canonical=True, scalar_first=True)


def properties(mesh, rho):
    if not 0 < rho < np.inf:
        raise ValueError("density")
    # Signed tetrahedra around a local reference, then shift to CoM.
    o = mesh.bounds.mean(0)
    t = mesh.triangles - o
    volume = np.linalg.det(t) / 6
    s = t.sum(1)
    V = volume.sum()
    c = volume @ s / (4 * V)
    check_com(mesh.vertices, c + o)
    Q = np.einsum(
        "n,nij->ij", volume, t.transpose(0, 2, 1) @ t + s[:, :, None] * s[:, None, :]
    ) / 20 - V * np.outer(c, c)
    I = rho * (np.trace(Q) * np.eye(3) - Q)
    w, q = principal(I)
    return {
        "volume_m3": float(V),
        "density_kg_m3": rho,
        "mass": float(V * rho),
        "com": (c + o).tolist(),
        "tensor": I.tolist(),
        "diagonal": w.tolist(),
        "axes": q.tolist(),
    }


def pack(mesh):
    v, idx = np.unique(mesh.vertices, axis=0, return_inverse=True)
    f = idx.ravel()[mesh.faces]
    f = np.take_along_axis(
        f, (np.argmin(f, axis=1)[:, None] + np.arange(3)) % 3, axis=1
    )
    return {"vertices": v.tolist(), "faces": sorted(f.tolist())}


def restore_planes(mesh, raw, budget):
    # Only axis-aligned source planes. No guessed planes and no moves beyond
    # one quarter of the decomposition budget in Euclidean distance.
    planes = []
    for j in range(3):
        values = mesh.triangles[:, :, j]
        planes.append(np.unique(values[np.ptp(values, axis=1) == 0, 0]))
    result = []
    for h in raw:
        v = np.array(h["vertices"])
        start = v.copy()
        for j, coords in enumerate(planes):
            for point in v:
                close = coords[np.abs(coords - point[j]) <= budget]
                if len(close) == 1:
                    point[j] = close[0]
        if np.max(np.linalg.norm(start - v, axis=1)) > budget:
            raise ValueError("plane refinement exceeds budget")
        result.append(pack(tm.convex.convex_hull(v)))
    return sorted(result, key=lambda x: x["vertices"])


def prepare(path, unit, rho):
    m = solid(path, unit)
    mass = properties(m, rho)
    opts = {
        k: p.default
        for k, p in inspect.signature(coacd.run_coacd).parameters.items()
        if k != "mesh"
    }
    opts.update(
        threshold=0.0002,
        real_metric=True,
        seed=17,
        preprocess_mode="off",
        max_convex_hull=3,
    )
    parts = coacd.run_coacd(coacd.Mesh(m.vertices, m.faces), **opts)
    # Reconstruct faces from extreme points, the same representation used by the physics engine.
    hulls = sorted(
        [pack(tm.convex.convex_hull(v)) for v, _ in parts], key=lambda x: x["vertices"]
    )
    return {
        "source_sha256": sha256(path.read_bytes()).hexdigest(),
        "unit": unit,
        "coacd": version("coacd"),
        "settings": opts,
        "visual": pack(m),
        "mass": mass,
        "raw_hulls": hulls,
        "plane_budget_m": opts["threshold"] / 4,
        "hulls": restore_planes(m, hulls, opts["threshold"] / 4),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--unit", choices=["mm", "m"], required=True)
    p.add_argument("--density", type=float, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(
            prepare(a.source, a.unit, a.density), sort_keys=True, allow_nan=False
        ),
        encoding="utf8",
    )
