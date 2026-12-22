"""Synchronized Godot sensor replay. Every tile uses recorded 1ms MuJoCo states."""

import argparse
import gzip
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.ipc import connect
from physics.omx import target
from sdk.manipulator import Manipulator
from sdk.robot_episode import camera_request, observe
from tools.as01.build import digest, save

TILES = [
    ("G0", "25 g  /  기준 블록"),
    ("positive_wall", "U  /  +Y 벽면"),
    ("negative_wall", "U  /  -Y 벽면"),
    ("A", "A   30 g  /  중앙 · 고마찰"),
    ("B", "B   100 g  /  중앙 · 고마찰"),
    ("C", "C   100 g  /  편심 · 저마찰"),
]
STEPS = range(40, 4001, 40)


def render(folder, key, dest):
    path = folder / "ticks.jsonl.gz"
    if digest(path) != json.loads((folder / "metrics.json").read_bytes())["hash"]:
        raise ValueError("changed replay")
    cfg = json.loads((folder / "scene.json").read_bytes())
    center = target(cfg["omx"], False, 0.057)
    cfg["preview"] = {
        "position_m": (center + [0.214, -0.024, 0.08]).tolist(),
        "target_m": center.tolist(),
    }
    robot = Manipulator(cfg)
    req = camera_request(cfg, "AS03A", "preview")
    data = []
    with (
        connect(cfg, renderer="forward_plus", worker=True, timeout=30) as link,
        gzip.open(path, "rb") as f,
    ):
        for tick, line in enumerate(f, 1):
            if tick not in STEPS:
                continue
            rec = json.loads(line)
            d = robot.data
            robot.tick = tick
            d.time = tick * 0.001
            d.qpos[:] = rec["qpos"]
            d.qvel[:] = rec["qvel"]
            mj.mj_forward(robot.model, d)
            if rec["tick"] != tick or not np.array_equal(
                d.body(robot.payload).xpos, rec["position"]
            ):
                raise ValueError("pose/tick mismatch")
            _, im, _ = observe(link, robot, req)
            pixels = int((im["instance_id"] == robot.obj["instance_id"]).sum())
            if not pixels:
                raise ValueError("missing payload")
            Image.fromarray(im["rgb"]).save(dest / f"{key}-{tick}.png")
            data.append(
                {
                    "tick": tick,
                    "phase": rec["phase"],
                    "pixels": pixels,
                    "mm": 1000
                    * (
                        rec["position"][2]
                        - cfg["omx"]["base_m"][2]
                        - robot.grasp.rest_z
                    ),
                    "N": rec["normal_N"]["link6"] + rec["normal_N"]["link7"],
                }
            )
    if len(data) != len(STEPS):
        raise ValueError("missing frames")
    print(key, len(data), min(p["pixels"] for p in data), flush=True)
    return data


def compose(dest, values):
    fonts = [
        ImageFont.truetype("C:/Windows/Fonts/" + f + ".ttf", size)
        for f, size in (
            ("malgunbd", 25),
            ("malgun", 21),
            ("segoeuib", 34),
            ("consolab", 24),
        )
    ]
    phases = {
        "ready": "준비",
        "approach": "접근",
        "align": "정렬",
        "close": "닫힘",
        "grasp": "파지",
        "lift": "들기",
        "hold": "유지",
    }
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        "25",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest / "OMX-F-AS03A.mp4"),
    ]
    ink = "#0c1b28"
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, tick in enumerate(STEPS):
            screen = Image.new("RGB", (1920, 1080), ink)
            draw = ImageDraw.Draw(screen)
            draw.text(
                (22, 11), "WORLDLAB    /    AS-03A", font=fonts[2], fill="#86e2c5"
            )
            draw.text(
                (490, 17),
                "OMX-F     물체별 파지 실험     ·     동일 시각 재생     ·     0.5배속",
                font=fonts[0],
            )
            draw.text(
                (1888, 17),
                f"{tick:4d} ms    {phases[values['G0'][i]['phase']]}",
                font=fonts[0],
                anchor="rt",
            )
            for j, (key, title) in enumerate(TILES):
                row = values[key][i]
                x, y = (j % 3) * 640, 70 + (j // 3) * 482
                with Image.open(dest / f"{key}-{tick}.png") as im:
                    screen.paste(im.crop((4, 28, 636, 430)), (x + 4, y + 38))
                draw.text(
                    (x + 16, y),
                    title,
                    font=fonts[0],
                    fill="#f6c962" if key == "C" else "#ffffff",
                )
                draw.text(
                    (x + 16, y + 447),
                    f"Z  {row['mm']:6.2f} mm     Fn  {row['N']:5.2f} N",
                    font=fonts[3],
                    fill="#98e7d7",
                )
            draw.text(
                (22, 1042),
                "Z  기준면 대비 상승량      Fn  양손 패드 법선력 합      /      MuJoCo 3.3.7    ·    Godot 4.8 Forward+    ·    합성 물성",
                font=fonts[1],
                fill="#bad0e7",
            )
            if tick == 3200:
                screen.save(dest / "comparison.png")
            proc.stdin.write(
                screen.tobytes() * 2
            )  # 40 ms simulation per 80 ms playback
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("encoder")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    args.dest.mkdir(parents=True)
    views = {k: render(args.run / k, k, args.dest) for k, _ in TILES}
    save(args.dest / "frames.json", views)
    compose(args.dest, views)
