"""Optional AS-02 figure from recorded RGB and physics traces (Matplotlib)."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def figure(run, output):
    r = json.loads((run / "summary.json").read_bytes())
    plt.rcParams.update(
        {"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11}
    )
    fig = plt.figure(figsize=(12, 9), facecolor="#f6f7f9")
    ink = "#112b3b"
    gray = "#51677a"
    blue = "#1767ab"
    orange = "#b74214"

    def label(x, y, s, size=11, color=ink, bold=False, align="left"):
        fig.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            color=color,
            fontsize=size,
            weight="bold" if bold else "normal",
        )

    label(
        0.05,
        0.952,
        "WORLDLAB    /    AS-02                                        MUJOCO   +   GODOT",
        11,
        blue,
        True,
    )
    label(0.05, 0.897, "같은 외형, 충격과 마찰에 따라 달라지는 움직임", 24, ink, True)
    label(
        0.05,
        0.843,
        "정면 · 상단 · 사선에서 초기 RGB, FP32 깊이, 객체 ID 모두 0픽셀 차이     /     아래는 사선 시점 RGB 확대",
        12,
        gray,
    )
    for y, t, u in ((0.667, "초기", "0 ms"), (0.493, "충격 후", "150 ms")):
        label(0.05, y + 0.018, t, 13, ink, True)
        label(0.05, y - 0.017, u, 11, gray)
    for k, x, n in zip(
        "ABC",
        (0.28, 0.543, 0.806),
        ("중앙 · 고마찰", "중앙 · 고마찰", "편심 · 저마찰"),
        strict=True,
    ):
        mass = r["mass"][k]["actual_kg"] * 1000
        label(x, 0.782, f"{k}     {mass:.0f} g     {n}", 12, ink, True, "center")
        for tick, y, center in ((0, 0.667, 165), (150, 0.493, 310)):
            rgb = plt.imread(run / "sensors" / f"{k}-oblique-{tick}.png")
            ax = fig.add_axes([x - 0.125, y - 0.082, 0.25, 0.164])
            ax.imshow(
                rgb[center - 56 : center + 56, 206:434, :], interpolation="nearest"
            )
            ax.axis("off")
        impact = r["flight"][k]["impact-1000"]
        label(
            x,
            0.383,
            f"회전 {np.rad2deg(impact['angle_rad']):.2f}°    |    x 이동 {impact['x_shift_m'] * 1000:.2f} mm",
            11,
            ink,
            True,
            "center",
        )
    label(0.05, 0.316, "12° 경사면에서 250 ms 동안 이동한 거리", 15, ink, True)
    label(0.05, 0.277, "질량 100 g 고정  /  같은 물체의 접촉 계수 5개만 교체", 11, gray)
    for i, k in enumerate(("B", "C-high", "B-low", "C")):
        y = 0.224 - 0.044 * i
        t = r["slide"][k]
        v = t["dx_mm"]
        high = t["friction"][0] > 0.5
        color = blue if high else orange
        label(0.05, y, k[0] + ("   중앙" if k[0] == "B" else "   편심"), 11, ink, True)
        label(0.15, y, "고마찰" if high else "저마찰", 11, color, True)
        fig.add_artist(
            plt.Line2D(
                [0.25, 0.25 + 0.57 * v / 35],
                [y, y],
                color=color,
                linewidth=8,
                solid_capstyle="butt",
                transform=fig.transFigure,
            )
        )
        label(0.94, y, f"{v:.4f} mm", 12, color, True, "right")
    label(
        0.05,
        0.032,
        "위 두 행은 서로 다른 높이에서 같은 크기로 잘랐습니다. 경사면은 충격과 별도 실험이며 물성은 합성 설계값입니다.",
        10,
        gray,
    )
    fig.savefig(output, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    figure(args.run, args.output)
