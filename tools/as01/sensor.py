"""V1. Pixel-centre rays and edge-rule raster are deliberately separate."""

import mujoco as mj
import numpy as np
from PIL import Image

from core import transforms as tf
from core.ipc import connect
from mesh_reference import raster
from physics.world import Body, Pose, Snapshot
from sensors.camera import capture, request
from tools.as01.build import save
from tools.as01.rig import model, scene

VIEWS = [
    ("front", 0, [-0.56, 0, 0]),
    ("side", 1, [0, -0.56, 0]),
    ("slot", 2, [-0.04, 0, 0.56]),
    ("oblique", 3, [-0.36, 0.25, 0.39]),
    ("fall", 50, [-0.31, -0.19, 0.43]),
    ("contact", 67, [-0.38, 0.18, 0.41]),
    ("rest", 1000, [-0.31, -0.23, 0.4]),
]


def check(m, d, snap, asset, im, meta, R):
    h, w = im["depth"].shape
    b = d.body("u")
    eye = np.array(snap.preview.position_m)
    # Project original CAD triangles into the canonical camera of mesh_reference.
    v = np.array(asset["visual"]["vertices"]) @ b.xmat.reshape(3, 3).T + b.xpos
    cam = (v - eye) @ R
    t = (cam + [0.25, 0.75, -0.125])[np.array(asset["visual"]["faces"])[:, ::-1]]
    # Model-view and viewport round in FP32. Only use this for covered pixels.
    # Depth interpolation remains independent, in original double precision.
    f = np.float32
    view = f(R)
    mv = f(asset["visual"]["vertices"]) @ (f(b.xmat.reshape(3, 3).T) @ view) + (
        f(b.xpos) @ view - f(eye) @ view
    )
    viewport = (mv[:, :2] * f([2 * h / w, -2]) / (-mv[:, 2:])) * f([w / 2, h / 2]) + f(
        [w / 2, h / 2]
    )
    z = raster(
        t, w, h, coverage_xy=viewport[np.array(asset["visual"]["faces"])[:, ::-1]]
    )
    continuous = raster(t, w, h, snap=False)
    valid = np.isfinite(z)
    z[~valid] = 0
    depth = im["depth"]
    rgb = np.zeros_like(im["rgb"])
    rgb[valid] = list(bytes.fromhex(asset["color"]))
    yy, xx = np.indices((h, w))
    rays = (
        np.stack(
            ((xx + 0.5 - w / 2) / h, (h / 2 - yy - 0.5) / h, -np.ones_like(xx)), axis=-1
        )
        @ R.T
    )
    cloud = tf.unproject(
        np.array(meta["K"]), np.array(meta["T_optical_from_world"]), depth
    )
    delta = np.linalg.norm(cloud[valid] - (eye + z[valid, None] * rays[valid]), axis=1)
    # Only the visual mesh is in group 5. Using forward component 1 makes ray parameter planar Z.
    group = np.array([0, 0, 0, 0, 0, 1], np.uint8)
    gid = np.zeros(1, np.int32)
    rz = np.zeros_like(z)
    # Outside the projected AABB no visual triangle can be hit.
    uv = cam[:, :2] / (-cam[:, 2:]) * [h, -h] + [w / 2, h / 2]
    lo = np.floor(uv.min(0)).astype(int) - 1
    hi = np.ceil(uv.max(0)).astype(int) + 1
    if np.any(lo < 0) or hi[0] > w or hi[1] > h:
        raise ValueError("verification view cropped the bracket")
    for y in range(lo[1], hi[1]):
        for x in range(lo[0], hi[0]):
            distance = mj.mj_ray(m, d, eye, rays[y, x], group, 1, -1, gid)
            if distance >= 0:
                if gid[0] != m.geom("u_visual").id:
                    raise ValueError("ray group")
                rz[y, x] = distance
    shared = (rz > 0) & (depth > 0)
    local = (eye + rays[shared] * rz[shared, None] - b.xpos) @ b.xmat.reshape(3, 3)
    return {
        "ray_continuous_z_mm": float(
            np.max(abs(rz[rz > 0] - continuous[rz > 0])) * 1000
        ),
        "pixels": int(valid.sum()),
        "hits": int(d.ncon),
        "id_bad": int((im["instance_id"] != 321 * valid).sum()),
        "rgb_bad": int(np.any(rgb != im["rgb"], axis=2).sum()),
        "max_z_mm": float(np.max(abs(depth - z)) * 1000),
        "cloud_mm": float(delta.max() * 1000),
        "ray_continuous_bad": int(((rz > 0) != np.isfinite(continuous)).sum()),
        "ray_mask_delta_xy": np.argwhere((rz > 0) != (depth > 0))[:, ::-1].tolist(),
        "ray_id_bad": int(((rz > 0) != (depth > 0)).sum()),
        "ray_max_mm": float(abs(rz[shared] - depth[shared]).max() * 1000),
        "floor_pixels": int(
            ((np.abs(local[:, 2] - 0.008) < 1e-6) & (np.abs(local[:, 1]) < 0.012)).sum()
        ),
        "wall_pixels": int(
            ((np.abs(np.abs(local[:, 1]) - 0.012) < 1e-6) & (local[:, 2] > 0.008)).sum()
        ),
    }


def capture_views(asset, out):
    out.mkdir()
    cfg = scene(asset)
    m, _, _ = model(asset, "coacd")
    d = mj.MjData(m)
    report = {}
    last = 0
    with connect(cfg, renderer="forward_plus", timeout=15, worker=True) as link:
        req = request(cfg, "forward_plus", "AS01", (640, 480), (0.05, 10), binary=True)
        for name, tick, offset in VIEWS:
            if tick > last:
                mj.mj_step(m, d, nstep=tick - last)
            last = tick
            mj.mj_forward(m, d)
            b = d.body("u")
            pose = Pose(tuple(b.xpos), tf.from_mj_quat(b.xquat))
            body = Body("u", pose, pose, tuple(d.qvel))
            target = np.array([0.0, 0.0, 0.016])
            eye = target + offset
            R = tf.preview_rotation(eye, target)
            if name == "oblique":
                c, s = np.cos(0.37), np.sin(0.37)
                R = R @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            snap = Snapshot(
                1,
                tick,
                tick * cfg["timestep_ns"],
                (body,),
                Pose(tuple(eye), tf.matrix_quat_xyzw(R)),
            )
            im, meta = capture(link, snap, req)
            row = check(m, d, snap, asset, im, meta, R)
            np.save(out / (name + ".npy"), im["depth"])
            path = out / (name + "-mm.png")
            Image.fromarray(
                np.rint(im["depth"].astype(float) * 1000).astype("uint16")
            ).save(path)
            row["quant_mm"] = float(
                abs(np.array(Image.open(path)) - im["depth"].astype(float) * 1000).max()
            )
            Image.fromarray(im["rgb"]).save(out / (name + ".png"))
            Image.fromarray(im["instance_id"]).save(out / (name + "-id.png"))
            row.update(
                tick=tick,
                position=list(b.xpos),
                quat_wxyz=list(b.xquat),
                K=meta["K"],
                T=meta["T_optical_from_world"],
            )
            report[name] = row
            print(
                name,
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("K", "T", "position", "quat_wxyz")
                },
            )
    save(out / "report.json", report)
    return report
