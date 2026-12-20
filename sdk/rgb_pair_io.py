"""Two synchronized RGB8 views in an atomically published native episode. No engine imports."""

import hashlib
import json
from pathlib import Path

import numpy as np

SIZE = (320, 240)
CAMERAS = ("wrist", "preview")
PAIR = "paired_rgb"
SHAPE = (*SIZE[::-1], 3)


def storage_bytes(frames):
    return frames * len(CAMERAS) * int(np.prod(SHAPE))


class Buffer:
    def __init__(self, frames):
        self.pixels = np.empty((frames, len(CAMERAS), *SHAPE), dtype=np.uint8)
        self.headers = []
        self.tag = None

    def append(self, views):
        i = len(self.headers)
        if set(views) != set(CAMERAS):
            raise ValueError("incomplete camera pair")
        header = {}
        hashes = {}
        for j, cam in enumerate(CAMERAS):
            arrays, m = views[cam]
            if (
                set(arrays) != {"rgb"}
                or arrays["rgb"].dtype != np.uint8
                or arrays["rgb"].shape != SHAPE
            ):
                raise ValueError("RGB8 pair required")
            frame = self.pixels[i, j]
            frame[:] = arrays["rgb"]
            hashes[cam] = hashlib.sha256(frame).hexdigest()
            header[cam] = {
                k: m[k] for k in ("tag", "time_ns", "K", "T_optical_from_world")
            }
            if self.tag is None:
                self.tag = {
                    k: v
                    for k, v in m["tag"].items()
                    if k
                    not in (
                        "request_id",
                        "simulation_tick",
                        "scene_revision",
                        "camera_id",
                    )
                }
        self.headers.append(header)
        return hashes

    def write(self, folder):
        np.save(
            folder / "rgb.npy", self.pixels[: len(self.headers)], allow_pickle=False
        )
        (folder / "cameras.json").write_text(json.dumps(self.headers, allow_nan=False))


def pixels(folder):
    return np.load(Path(folder) / "rgb.npy", mmap_mode="r", allow_pickle=False)


def validate(folder, meta, rows):
    headers = json.loads((folder / "cameras.json").read_bytes())
    a = pixels(folder)
    tag = meta["tag"]
    if (
        a.shape != (len(rows), len(CAMERAS), *SHAPE)
        or a.dtype != np.uint8
        or len(headers) != len(rows)
        or tag["episode_id"] != meta["episode_id"]
        or tag["cameras"] != list(CAMERAS)
        or tag["modalities"] != ["rgb"]
    ):
        raise ValueError("invalid RGB pair layout")
    for i, (header, row) in enumerate(zip(headers, rows, strict=True)):
        if set(header) != set(CAMERAS) or set(row["sensor_sha256"]) != set(CAMERAS):
            raise ValueError("incomplete paired frame")
        for j, c in enumerate(CAMERAS):
            h = header[c]
            expected = dict(
                tag,
                simulation_tick=str(i * 50),
                request_id=str(i + 1),
                camera_id=c,
                scene_revision=str(meta["scene"]["scene_revision"]),
            )
            if (
                h["tag"] != expected
                or h["time_ns"] != i * 50_000_000
                or hashlib.sha256(a[i, j]).hexdigest() != row["sensor_sha256"][c]
            ):
                raise ValueError("invalid paired RGB identity or pixel checksum")
    return headers
