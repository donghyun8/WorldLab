"""Float64 reference. No production transform, shader, mesh or depth data as input."""
import numpy as np


def cast(cfg, width, height, clip):
    # Known fixture: looking along +X. No calls to production K or pose conversion.
    eye = np.array([.125, -.25, .75])
    v, u = np.indices((height, width), dtype=float)
    rays = np.stack((np.ones_like(u), (width/2-u-.5)/height, (height/2-v-.5)/height), -1)
    z = np.full(u.shape, np.inf)
    ids = np.zeros(u.shape, np.uint16)
    rgb = np.zeros((*u.shape, 3), np.uint8)
    hits = np.zeros(u.shape, int)
    for obj in cfg["objects"]:
        offset = np.array(obj["position_m"]) - eye
        # Quaternion-vector cross-product formula for each local basis vector.
        x, y, zz, w = obj["quat_xyzw"]
        a = np.array([x, y, zz])
        e = np.eye(3)
        axes = e + 2*np.cross(a, w*e + np.cross(a, e))
        if obj["shape"] == "plane":
            n = axes[2]
            distance = (offset @ n) / (rays @ n)
            at = (rays * distance[..., None] - offset) @ axes[:2].T
            hit = (np.abs(at) <= np.array(obj["size_m"])/2).all(axis=-1)
        else:
            # Slab intersections give parameter t = planar Z (ray X component is 1).
            half = np.array(obj["size_m"])/2
            center = axes @ offset
            direction = rays @ axes.T
            with np.errstate(divide="ignore"):
                lo = (center-half) / direction
                hi = (center+half) / direction
            distance = np.minimum(lo, hi).max(axis=-1)
            hit = distance <= np.maximum(lo, hi).min(axis=-1)
        hit &= (distance >= clip[0]) & (distance < clip[1])
        hits += hit
        visible = hit & (distance < z)
        z[visible] = distance[visible]
        ids[visible] = obj["instance_id"]
        rgb[visible] = list(bytes.fromhex(obj["color"]))
    z[ids == 0] = 0.
    return ids, rgb, z, eye + rays*z[..., None], hits


# Geometric centre and four near-face corners of the known calibration cube.
PROBES = [[2.3636, -.25, .75]] + [
    [2.125, -.25 - sx*.2386, .75 - sy*.2386] for sy in (-1, 1) for sx in (-1, 1)]


def projection_metrics(width, height, ids, godot, python, vertex_image):
    center = np.array([width/2, height/2])
    signs = np.array([[-1,-1], [1,-1], [-1,1], [1,1]])
    expected = np.vstack([center, center + signs*(.1193*height)])
    v, u = np.nonzero(ids == 1)
    limits = np.array([[u.min(), v.min()], [u.max()+1, v.max()+1]])
    boundary = np.where(signs < 0, limits[0], limits[1])
    pixels = boundary - signs*.5
    assert (ids[pixels[:, 1].astype(int), pixels[:, 0].astype(int)] == 1).all()
    def peak(points, truth=expected):
        return float(np.linalg.norm(np.subtract(points, truth), axis=1).max())
    # Point coverage is not triangle coverage. Use the isolated raster of the eight
    # actual BoxMesh vertices to locate front corners, independently of silhouette.
    y, x = np.nonzero(vertex_image[:, :, 0])
    assert len(x) == 8
    raster = np.column_stack((x+.5, y+.5))
    outer = raster[np.argsort(np.linalg.norm(raster-center, axis=1))[-4:]]
    front = outer[np.lexsort((outer[:, 0], outer[:, 1]))]
    return {"continuous_godot_px": peak(godot), "continuous_python_px": peak(python),
            "raster_edge_px": peak(np.vstack([limits.mean(0), boundary])),
            "corner_center_px": peak(front, expected[1:]),
            "inner_foreground_px": peak(pixels, expected[1:])}
