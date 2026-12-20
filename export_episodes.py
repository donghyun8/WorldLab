"""Offline-only LeRobot v3 export; does not require MuJoCo, Godot or a Hub token."""

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
if os.name == "nt":
    # datasets includes the full cache path twice when naming its lock file.
    os.environ.setdefault("HF_DATASETS_CACHE", str(Path.home() / ".wl-hf" / "datasets"))

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image
from torch.utils.data import DataLoader

from sdk.bc_features import GOALS, NAMES, contract, from_row
from sdk.episode_io import checksum, read_episode
from sdk.rgb_pair_io import CAMERAS, PAIR, SHAPE, pixels as pair_pixels

REPO = "worldlab/omx-f"


def rgb(path, i):
    with Image.open(path / f"{i:05d}" / "rgb.png") as image:
        return np.array(image)


def image_keys(camera):
    cameras = CAMERAS if camera == PAIR else ([camera] if camera else [])
    return ["observation.images." + c for c in cameras]


def features(keys, shape, profile="legacy"):
    state = NAMES[profile]
    return {
        "observation.state": dict(dtype="float32", shape=(len(state),), names=state),
        "action": dict(dtype="float32", shape=(6,), names=GOALS),
        **{
            key: dict(dtype="image", shape=shape, names=["height", "width", "channel"])
            for key in keys
        },
        "next.done": dict(dtype="bool", shape=(1,), names=None),
        "next.reward": dict(dtype="float32", shape=(1,), names=None),
    }


def export(paths, dest, profile="legacy", split_name="unspecified"):
    visual = profile in ("vision", "legacy")
    dest = Path(dest)
    if dest.exists() or not paths:
        raise ValueError("need sources and a new export directory")
    dest.parent.mkdir(exist_ok=True, parents=True)
    staging = dest.with_name(dest.name + "-" + uuid4().hex + ".writing")
    sources = []
    writer = None
    try:
        for path in paths:
            meta, obs, steps = read_episode(path, contacts=False)
            if (
                meta["reason"] != "placed"
                or meta["chunk"]
                or (visual and not meta["camera"])
                or meta["source"] not in {"expert", "teleop"}
            ):
                raise ValueError(
                    "only successful 20 Hz targets with matching modalities"
                )
            if any(s["episode_id"] == meta["episode_id"] for s in sources):
                raise ValueError("duplicate episode")
            if writer is None:
                camera = meta["camera"] if visual else None
                keys = image_keys(camera)
                shape = (
                    SHAPE if camera == PAIR else rgb(path, 0).shape if visual else None
                )
                writer = LeRobotDataset.create(
                    REPO,
                    20,
                    features(keys, shape, profile),
                    root=staging,
                    robot_type="omx_f",
                    use_videos=False,
                )
            if visual and meta["camera"] != camera:
                raise ValueError("mixed cameras")
            views = pair_pixels(path) if camera == PAIR else None
            for i, step in enumerate(steps):
                writer.add_frame(
                    {
                        "observation.state": from_row(profile, obs[i], meta),
                        "action": np.asarray(step["action"], np.float32),
                        **{
                            key: np.array(views[i, j])
                            if views is not None
                            else rgb(path, i)
                            for j, key in enumerate(keys)
                        },
                        "next.done": np.array(
                            [step["terminated"] or step["truncated"]]
                        ),
                        "next.reward": np.array([step["reward"]], np.float32),
                        "task": meta["instruction"],
                    }
                )
            writer.save_episode()
            sources.append(
                dict(
                    episode_id=meta["episode_id"],
                    sha256=checksum(path / "manifest.json"),
                    steps=len(steps),
                )
            )
        writer.finalize()
        (staging / "worldlab.json").write_text(
            json.dumps(
                dict(
                    sources=sources,
                    split=split_name,
                    **contract(profile),
                    camera=camera,
                    target="absolute_joint_rad",
                    execution="linear_5",
                    label="expert_or_manual",
                )
            ),
            encoding="utf8",
        )
        verify(paths, staging)
        staging.rename(dest)
    except BaseException:
        if staging.exists():
            staging.rename(staging.with_suffix(".aborted"))
        raise


def verify(paths, dest):
    """Reopen through the official reader and compare *every* training sample with native data."""
    torch.set_num_threads(2)
    manifest = json.loads((dest / "worldlab.json").read_bytes())
    if (
        json.loads((dest / "meta" / "info.json").read_bytes())["codebase_version"]
        != "v3.0"
    ):
        raise ValueError("LeRobot format mismatch")
    data = LeRobotDataset(REPO, root=dest, download_videos=False)
    profile = manifest.get("observation_profile", "legacy")
    if "observation_profile" in manifest and any(
        manifest.get(k) != v for k, v in contract(profile).items()
    ):
        raise ValueError("observation profile mismatch")
    keys = image_keys(manifest["camera"])
    if (
        bool(keys) != (profile in ("vision", "legacy"))
        or data.features["observation.state"]["names"] != NAMES[profile]
    ):
        raise ValueError("feature contract")
    if (
        data.fps != 20
        or len(paths) != data.num_episodes
        or set(data.features)
        != {
            "observation.state",
            "action",
            *keys,
            "next.done",
            "next.reward",
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
        }
    ):
        raise ValueError("unexpected keys, frequency or count")

    def expected():
        for e, (path, source) in enumerate(
            zip(paths, manifest["sources"], strict=True)
        ):
            meta, obs, steps = read_episode(path, contacts=False)
            if source != dict(
                episode_id=meta["episode_id"],
                sha256=checksum(path / "manifest.json"),
                steps=len(steps),
            ):
                raise ValueError("provenance mismatch")
            if keys and manifest["camera"] != meta["camera"]:
                raise ValueError("unexpected camera layout")
            views = pair_pixels(path) if manifest["camera"] == PAIR else None
            for i, s in enumerate(steps):
                yield e, i, path, meta, obs[i], s, views

    reference = iter(expected())
    count = 0
    for batch in DataLoader(data, batch_size=8, shuffle=False, num_workers=0):
        pixels = [
            batch[key].mul(255).round().byte().permute(0, 2, 3, 1).numpy()
            for key in keys
        ]
        for j in range(len(batch["action"])):
            e, i, path, meta, row, s, views = next(reference)
            for name, v in (
                ("index", count),
                ("episode_index", e),
                ("frame_index", i),
                ("timestamp", np.float32(i / 20)),
                ("next.done", i + 1 == meta["steps"]),
                ("next.reward", s["reward"]),
            ):
                if batch[name][j].item() != v:
                    raise ValueError((name, count, batch[name][j], v))
            np.testing.assert_array_equal(
                batch["action"][j].numpy(), np.float32(s["action"])
            )
            np.testing.assert_array_equal(
                batch["observation.state"][j].numpy(), from_row(profile, row, meta)
            )
            if batch["task"][j] != meta["instruction"] or any(
                not np.array_equal(
                    frames[j], views[i, c] if views is not None else rgb(path, i)
                )
                for c, frames in enumerate(pixels)
            ):
                raise ValueError(("image/task", count))
            count += 1
    if next(reference, None) is not None or count != len(data):
        raise ValueError("missing samples")
    # Verify actual action lookahead pads at the seam instead of taking the next demonstration.
    future = LeRobotDataset(
        REPO, root=dest, download_videos=False, delta_timestamps={"action": [0.0, 0.05]}
    )
    end = 0
    for source in manifest["sources"]:
        end += source["steps"]
        item = future[end - 1]
        if item["action_is_pad"].tolist() != [False, True] or not torch.equal(
            item["action"][0], item["action"][1]
        ):
            raise ValueError("episode seam")
    print(
        json.dumps(
            dict(
                lerobot=version("lerobot"),
                torch=torch.__version__,
                episodes=len(paths),
                samples=count,
                checked_boundaries=data.num_episodes,
                errors=0,
                features=list(data.features),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("episodes", nargs="+", type=Path)
    parser.add_argument("--profile", choices=list(NAMES), default="legacy")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify(args.episodes, args.dest)
    else:
        export(args.episodes, args.dest, args.profile)
