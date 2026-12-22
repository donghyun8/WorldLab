"""Record the real IK contact sweep with MuJoCo's convex-hull debug view."""

import argparse
import subprocess
from pathlib import Path

import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

from physics.rigid_asset import load
from tools.as01.jaw import sweep
from tools.as01.rig import CASES


def replay(asset, case):
    renderer = None
    frames = []
    opt = mj.MjvOption()
    opt.flags[mj.mjtVisFlag.mjVIS_CONVEXHULL] = 1
    opt.geomgroup[:] = 0
    opt.geomgroup[4] = 1
    cam = mj.MjvCamera()

    def collect(m, d, s):
        nonlocal renderer
        if renderer is None:
            for i in range(m.ngeom):
                g = m.geom(i)
                g.group[0] = 0
                if g.name.startswith(("link6_", "link7_")):
                    g.group[0] = 4
                    g.rgba[:] = [0.77, 0.84, 0.94, 1]
                if g.name.startswith("u_") and g.name != "u_visual":
                    g.group[0] = 4
                    g.rgba[:] = (
                        [0.97, 0.57, 0.1, 1]
                        if case != "single"
                        else [0.85, 0.29, 0.2, 1]
                    )
            m.stat.extent = 0.2
            m.vis.headlight.ambient[:] = 0.38
            m.vis.headlight.diffuse[:] = 0.65
            cam.lookat[:] = d.body("u").xpos + [0, -0.005, 0.028]
            cam.distance = 0.114
            cam.elevation = -16
            cam.azimuth = 14
            renderer = mj.Renderer(m, 480, 480)
        if len(frames) * 2 == round((s["depth_mm"] + 4) * 10) or s["contacts"]:
            renderer.update_scene(d, camera=cam, scene_option=opt)
            frames.append(
                (
                    Image.fromarray(renderer.render().copy()),
                    s["depth_mm"],
                    bool(s["contacts"]),
                )
            )

    try:
        sweep(asset, case, collect)
        return frames
    finally:
        if renderer:
            renderer.close()


def record(folder, out):
    asset = load(folder)
    traces = [replay(asset, k) for k in CASES]

    def font(size, bold=False):
        return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)

    small, mid, big, title = font(21), font(27, True), font(35, True), font(43, True)
    w, h = 1560, 880

    def frame(index):
        img = Image.new("RGB", (w, h), "#101621")
        draw = ImageDraw.Draw(img)
        draw.text(
            (40, 23), "WorldLab    /    Cavity clearance", font=title, fill="#f2f5fb"
        )
        draw.text(
            (42, 87),
            "OMX-F    /    MuJoCo collision geometry    /    24 mm slot    /    Kinematic sweep in 0.1 mm increments",
            font=small,
            fill="#aabdd6",
        )
        for j, (name, seq) in enumerate(
            zip(["Single hull", "Manual compound", "CoACD + plane refinement"], traces)
        ):
            x = 40 + 500 * j
            panel, depth, hit = seq[min(index, len(seq) - 1)]
            draw.text((x, 145), name, font=mid, fill="#f1f5fc")
            img.paste(panel, (x, 200))
            col = "#ff8367" if hit else "#59e7c5"
            draw.rectangle((x, 680, x + 479, 684), fill=col)
            status = (
                "BLOCKED"
                if hit
                else "CLEAR"
                if depth >= 12
                else "APPROACH"
                if depth < 0
                else "INSERTING"
            )
            draw.text((x, 704), status, font=mid, fill=col)
            draw.text(
                (x + 477, 698), f"{depth:.1f} mm", anchor="ra", font=big, fill="#f1f5fc"
            )
            draw.text(
                (x, 751),
                ["1 convex hull", "3 boxes", "3 convex hulls"][j],
                font=small,
                fill="#aabdd6",
            )
        draw.text(
            (40, 819),
            "Depth from the rim   /   Stop at first contact   /   12 mm test limit",
            font=small,
            fill="#aabdd6",
        )
        return img

    frame(80).save(out.with_suffix(".png"))
    with subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            "20",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    ) as p:
        for i in [0] * 15 + list(range(81)) + [80] * 44:
            p.stdin.write(frame(i).tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    record(**vars(p.parse_args()))
