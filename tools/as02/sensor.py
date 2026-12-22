"""Independent Godot workers receive only the visual mesh and the MuJoCo pose."""

from hashlib import sha256
from itertools import combinations

import mujoco as mj
import numpy as np
from PIL import Image

from core import transforms as tf
from core.ipc import connect
from physics.world import Body, Pose, Snapshot
from sensors.camera import capture, request
from tools.as02.dynamics import J, advance, model, require, scene

VIEWS = {
    "front": (-0.30, 0, 0),
    "top": (-0.025, 0, 0.32),
    "oblique": (-0.24, -0.18, 0.14),
}


def different_pixels(x, y):
    require(x.shape == y.shape and x.dtype == y.dtype, "pass shape or dtype")

    def bits(a):
        return np.ascontiguousarray(a).view(np.uint8).reshape(*a.shape[:2], -1)

    return int(np.any(bits(x) != bits(y), axis=-1).sum())


def observe(asset, policy, name, out, endpoint):
    cfg = scene(asset)
    m, _, _ = model(asset, policy)
    d = mj.MjData(m)
    b = d.body("payload")
    target = np.array([0, 0, 0.195])
    eye = target + VIEWS[name]
    camera = Pose(tuple(eye), tf.matrix_quat_xyzw(tf.preview_rotation(eye, target)))
    req = request(cfg, "forward_plus", "AS02", (640, 480), (0.05, 10), binary=True)
    frames = {}
    with connect(cfg, renderer="forward_plus", timeout=15, worker=True) as link:
        for tick in (0, 150):
            if tick:
                for i in range(tick):
                    advance(m, d, J if i == 0 else None)
                require(np.array_equal(d.qpos, endpoint), "sensor replay")
            else:
                mj.mj_forward(m, d)
            pose = Pose(tuple(b.xpos), tf.from_mj_quat(b.xquat))
            body = Body("payload", pose, pose, tuple(d.qvel))
            snap = Snapshot(1, tick, tick * cfg["timestep_ns"], (body,), camera)
            im, meta = capture(link, snap, req)
            rgb, z, ids = im["rgb"], im["depth"], im["instance_id"]
            require(
                (rgb.dtype, z.dtype, ids.dtype) == (np.uint8, np.float32, np.uint16)
                and z.shape == ids.shape == (480, 640)
                and rgb.shape == (480, 640, 3),
                "sensor buffers",
            )
            mask = ids == 321
            require(
                set(np.unique(ids)) == {0, 321}
                and np.isfinite(z).all()
                and np.array_equal(z > 0, mask)
                and np.all(rgb[mask] == list(bytes.fromhex(asset["color"])))
                and not rgb[~mask].any()
                and not (mask[[0, -1]].any() or mask[:, [0, -1]].any()),
                "invalid coverage",
            )
            stem = f"{asset['revision']}-{name}-{tick}"
            Image.fromarray(rgb).save(out / (stem + ".png"))
            Image.fromarray(ids).save(out / (stem + "-id.png"))
            np.save(out / (stem + "-depth.npy"), z)
            frames[tick] = (
                im,
                {
                    "tag": req["tag"],
                    "K": meta["K"],
                    "T": meta["T_optical_from_world"],
                    "tick": tick,
                    "q": d.qpos.tolist(),
                    "pixels": int(mask.sum()),
                    "sha256": {
                        k: sha256(v.tobytes()).hexdigest() for k, v in im.items()
                    },
                },
            )
    return frames


def sensors(assets, policy, out, endpoints):
    out.mkdir()
    report = {}
    for name in VIEWS:
        frames = {
            k: observe(a, policy, name, out, endpoints[k]) for k, a in assets.items()
        }
        for tick in (0, 150):
            rows = {k: v[tick][1] for k, v in frames.items()}
            diff = {}
            for a, b in combinations(frames, 2):
                require(
                    all(
                        rows[a][key] == rows[b][key]
                        for key in ("tag", "K", "T", "tick")
                    ),
                    "camera settings",
                )
                x, y = frames[a][tick][0], frames[b][tick][0]
                diff[a + b] = {key: different_pixels(x[key], y[key]) for key in x}
                if not tick:
                    require(
                        rows[a]["q"] == rows[b]["q"] and not any(diff[a + b].values()),
                        "initial sensor leak",
                    )
                else:
                    require(any(diff[a + b].values()), "no observation change")
            report[f"{name}-{tick}"] = {"frames": rows, "pixel_diff": diff}
    return report
