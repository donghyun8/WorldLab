"""Shared pick-and-place layouts, usable without the learning runtime."""

from dataclasses import dataclass

import numpy as np

from physics.omx import scene, target


def place_block(cfg):
    p = cfg["omx"]
    block = next(o for o in cfg["objects"] if o["id"] == "block")
    block["position_m"] = target(p, False, block["size_m"][2] / 2 + 0.0001).tolist()
    a = -p["yaw_rad"] / 2
    block["quat_xyzw"] = [0, 0, float(np.sin(a)), float(np.cos(a))]
    return block


@dataclass(frozen=True)
class Reset:
    # Uniform synthetic ranges about the validated USD fixture, not measured properties.
    radius_delta_m: float = 0.0
    yaw_delta_rad: float = 0.0
    mass_kg: tuple | None = None
    pad_mu: tuple | None = None
    table_mu: tuple | None = None
    independent: bool = False

    def sample(self, rng):
        cfg = scene()
        p = cfg["omx"]
        if not (
            0 <= self.radius_delta_m < p["radius_m"]
            and 0 <= self.yaw_delta_rad < p["yaw_rad"]
        ):
            raise ValueError("invalid layout range")
        radius, yaw = p["radius_m"], p["yaw_rad"]
        p["radius_m"] += rng.uniform(-self.radius_delta_m, self.radius_delta_m)
        p["yaw_rad"] += rng.uniform(-self.yaw_delta_rad, self.yaw_delta_rad)
        if self.independent:
            # Draw pick and drop independently around the same nominal fixture.
            p["goal_radius_m"] = radius + rng.uniform(
                -self.radius_delta_m, self.radius_delta_m
            )
            p["goal_yaw_rad"] = yaw + rng.uniform(
                -self.yaw_delta_rad, self.yaw_delta_rad
            )
            p["home_radius_m"] = radius
        block = place_block(cfg)
        # Recompile an independent model. materials.inertia derives the uniform box tensor.
        if "inertia_kg_m2" in block or any(block.get("com_m", [])):
            raise ValueError("only the centered uniform USD block is supported")
        for key, bounds in (
            ("mass", self.mass_kg),
            ("GripperPad", self.pad_mu),
            ("WorkSurface", self.table_mu),
        ):
            if bounds is None:
                continue
            lo, hi = bounds
            if not 0 <= lo <= hi < np.inf or (key == "mass" and lo == 0):
                raise ValueError("invalid physical range")
            value = rng.uniform(lo, hi)
            if key == "mass":
                block["mass_kg"] = value
            elif value != block["friction"][0]:
                cfg["contact_policy"]["interfaces"][key]["override"] = {
                    "source": "P1-C reset/" + key,
                    "friction": [value, *block["friction"][1:]],
                }
        return cfg


@dataclass(frozen=True)
class Patch:
    radius_m: float = 0.160
    angle_rad: float = -0.34
    half_width_m: float = 0.010
    half_angle_rad: float = 0.10
    independent: bool = True

    def __post_init__(self):
        if not (
            0.09 < self.radius_m < 0.23
            and -1.3 < self.angle_rad < 0
            and 0 < self.half_width_m <= 0.020
            and 0 < self.half_angle_rad <= 0.15
            and self.independent is True
        ):
            raise ValueError("invalid block sector")

    def sector(self):
        return {
            "radius_m": [
                self.radius_m - self.half_width_m,
                self.radius_m + self.half_width_m,
            ],
            "yaw_rad": [
                self.angle_rad - self.half_angle_rad,
                self.angle_rad + self.half_angle_rad,
            ],
        }

    def sample(self, rng):
        cfg = Reset(0.02, 0.15, independent=True).sample(rng)
        s = self.sector()
        cfg["omx"].update(
            radius_m=rng.uniform(*s["radius_m"]), yaw_rad=-rng.uniform(*s["yaw_rad"])
        )
        place_block(cfg)
        return cfg
