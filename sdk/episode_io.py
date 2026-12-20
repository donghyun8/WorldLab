"""Read the committed P1-C format from either the simulator or the separate LeRobot venv."""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root):
    return {
        f.relative_to(root).as_posix(): checksum(f)
        for f in sorted(root.rglob("*"))
        if f.is_file() and f != root / "manifest.json"
    }


def read_episode(path, *, staged=False, contacts=True):
    root = Path(path)
    if root.name != ("episode.writing" if staged else "episode"):
        raise ValueError("unpublished episode")
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest != inventory(root):
        raise ValueError("episode integrity")
    meta = json.loads((root / "episode.json").read_bytes())
    obs = pq.read_table(root / "observations.parquet").to_pylist()
    table = pq.ParquetFile(root / "transitions.parquet")
    fields = (
        None if contacts else [k for k in table.schema_arrow.names if k != "contacts"]
    )
    steps = table.read(columns=fields).to_pylist()
    table.close()
    if (meta["physics_hz"], meta["control_hz"], meta["fps"], meta["clock"]) != (
        1000,
        100,
        20,
        "synchronous",
    ):
        raise ValueError("wrong clock")
    if meta["source"] not in ("teleop", "injected_keys", "expert"):
        raise ValueError("unknown demonstrator")
    if (
        meta["format"] != "worldlab-p1c-1"
        or not steps
        or len(steps) != meta["steps"]
        or len(obs) != len(steps) + 1
        or not meta["instruction"].strip()
        or meta["reason"] != steps[-1]["reason"]
    ):
        raise ValueError("episode layout")
    from sdk.rgb_pair_io import PAIR, validate

    if meta["camera"] == PAIR:
        validate(root, meta, obs)
    for i, row in enumerate(obs):
        if (
            row["frame_index"] != i
            or row["observation_tick"] != i * 50
            or row["timestamp"] != i / 20
        ):
            raise ValueError("observation grid")
        if meta["camera"] and meta["camera"] != PAIR:
            frame = root / f"{i:05d}"
            if {p.name for p in frame.iterdir()} != {
                "frame.json",
                "rgb.png",
                "depth.png",
                "instance_id.png",
            }:
                raise ValueError("incomplete frame")
            m = json.loads((frame / "frame.json").read_bytes())
            if (
                m["tag"]
                != dict(
                    meta["tag"],
                    simulation_tick=str(i * 50),
                    request_id=str(i + 1),
                    scene_revision=str(meta["scene"]["scene_revision"]),
                )
                or set(row["sensor_sha256"]) != {"rgb", "depth", "instance_id"}
                or any(
                    m["checksums"][k]["pixels"] != row["sensor_sha256"][k]
                    for k in ("rgb", "instance_id")
                )
                or m["time_ns"] != i * 50_000_000
                or m["status"] != "committed"
            ):
                raise ValueError("snapshot identity")
        if i == len(steps):
            break
        s = steps[i]
        if (
            s["frame_index"] != i
            or s["chunk_id"] != i
            or s["source_observation_tick"] != i * 50
            or [c["action_apply_tick"] for c in s["controls"]]
            != list(range(i * 50, i * 50 + 50, 10))
            or (s["predicted_horizon"], s["executed_steps"], s["expired_steps"])
            != (5, 5, 0)
            or not 0
            < row["observation_available_ns"]
            <= s["inference_start_ns"]
            <= s["inference_end_ns"]
            <= obs[i + 1]["observation_available_ns"]
            or bool(s["reason"]) != (i == len(steps) - 1)
            or int(s["terminated"]) + int(s["truncated"]) != int(bool(s["reason"]))
        ):
            raise ValueError("transition grid")
    return meta, obs, steps
