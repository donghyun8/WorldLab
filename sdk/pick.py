"""Synchronous P1-C pick and place. No policy, renderer or training dependency at import."""

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from typing import ClassVar
from uuid import uuid4

import gymnasium as gym
import numpy as np

from physics.omx import FINGERS, LINKS, scene, target
from sdk.manipulator import Manipulator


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
        if not (0 <= self.radius_delta_m < p["radius_m"] and 0 <= self.yaw_delta_rad < p["yaw_rad"]):
            raise ValueError("invalid layout range")
        radius, yaw = p["radius_m"], p["yaw_rad"]
        p["radius_m"] += rng.uniform(-self.radius_delta_m, self.radius_delta_m)
        p["yaw_rad"] += rng.uniform(-self.yaw_delta_rad, self.yaw_delta_rad)
        if self.independent:
            # Draw pick and drop independently around the same nominal fixture.
            p["goal_radius_m"] = radius + rng.uniform(-self.radius_delta_m, self.radius_delta_m)
            p["goal_yaw_rad"] = yaw + rng.uniform(-self.yaw_delta_rad, self.yaw_delta_rad)
            p["home_radius_m"] = radius
        block = next(o for o in cfg["objects"] if o["id"] == "block")
        block["position_m"] = target(p, False, block["size_m"][2] / 2 + 0.0001).tolist()
        a = -p["yaw_rad"] / 2
        block["quat_xyzw"] = [0, 0, float(np.sin(a)), float(np.cos(a))]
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
                cfg["contact_policy"]["interfaces"][key]["override"] = dict(
                    source="P1-C reset/" + key, friction=[value, *block["friction"][1:]]
                )
        return cfg


def subscene(world):
    """Conservative sphere around the fixed base. Keep all visual objects and moving bodies."""
    m = world.model
    root = m.body(LINKS[0]).id
    reach = 0.0
    for i in range(m.ngeom):
        b = m.geom_bodyid[i]
        if m.body(b).name not in LINKS:
            continue
        distance = np.linalg.norm(m.geom_pos[i]) + m.geom_rbound[i]
        while b != root:
            # OMX has revolute links. Include off-origin hinge anchors in both directions.
            distance += np.linalg.norm(m.body_pos[b])
            for j in np.flatnonzero(m.jnt_bodyid == b):
                distance += 2 * np.linalg.norm(m.jnt_pos[j])
            b = m.body_parentid[b]
        reach = max(reach, distance)
    radius = float(np.linalg.norm(world.obj["size_m"]) / 2)
    envelope = reach + 2 * radius
    cfg = deepcopy(world.cfg)
    cfg["scene_revision"] += 1
    removed = []
    for obj in cfg["objects"]:
        if obj["role"] != "Static Collision" or obj["shape"] != "box" or obj["id"] == "target_12":
            continue
        dist = np.linalg.norm(np.subtract(obj["position_m"], world.p["base_m"]))
        if dist > envelope + np.linalg.norm(obj["size_m"]) / 2:
            obj["role"] = "Visual Only"
            removed.append(obj["id"])
    cfg["subscene"] = dict(removed=removed, reach_m=float(reach), payload_center_limit_m=reach + radius)
    return cfg


class Evaluator:
    """Monitor every physics tick, independently of expert phases and action source."""

    def __init__(self, r):
        self.goal = target(r.p, True, r.obj["size_m"][2] / 2)
        self.held = self.rest = 0
        self.carried = self.arrived = False
        self.reason = ""
        self.peak = 0.0
        self.contacts = []
        self.keep_contacts = True
        self.grasped = self.verified = False
        self.max_held = 0
        self.early_contact = False
        self.trace = sha256()

    def tick(self, r):
        obj = r.data.body("block")
        pos = obj.xpos
        region = r.cfg.get("subscene")
        if region and np.linalg.norm(pos - r.p["base_m"]) > region["payload_center_limit_m"]:
            raise RuntimeError("payload left certified subscene, discard and rerun in full world")
        self.trace.update(r.data.qpos)
        self.trace.update(r.data.qvel)
        touched = set()
        if self.keep_contacts:
            hits = r.contact_state()
            self.contacts.extend(dict(tick=r.tick, **h) for h in hits)
            for c in hits:
                if "block" in (c["a"], c["b"]) and c["normal_N"] > 0:
                    touched.update((c["a"], c["b"]))
        else:
            # Evaluation only. Keep the same force sign test without serializing contact logs.
            import mujoco as mj

            if not hasattr(self, "entities"):
                self.entities = [r.geom_entities[r.model.geom(i).name] for i in range(r.model.ngeom)]
                self.block = r.model.geom("block").id
                self.wrench = np.zeros(6)
            for i, c in enumerate(r.data.contact):
                a, b = c.geom
                if a != self.block and b != self.block:
                    continue
                mj.mj_contactForce(r.model, r.data, i, self.wrench)
                axes = c.frame.reshape(3, 3)
                if (axes.T @ self.wrench[:3]) @ axes[0] > 0:
                    touched.update((self.entities[a], self.entities[b]))
        if r.tick <= 1300 and touched.intersection(LINKS):
            self.early_contact = True
        if touched.issuperset(FINGERS):
            self.grasped = True
        supported = "target_12" in touched
        dual = touched == {"block", *FINGERS}
        dz = pos[2] - self.goal[2]
        err = np.linalg.norm(pos[:2] - self.goal[:2])
        self.peak = max(self.peak, float(dz))
        if dual and dz >= 0.05:
            tcp = r.data.body("end_effector_link")
            R = tcp.xmat.reshape(3, 3).T
            rel, rot = R @ (pos - tcp.xpos), R @ obj.xmat.reshape(3, 3)
            if (
                not self.held
                or np.linalg.norm(rel - self.rel) > 0.005
                or (np.trace(rot @ self.rot.T) - 1) / 2 < np.cos(np.deg2rad(10))
            ):
                self.held = 0
                self.rel, self.rot = rel, rot
            self.held += 1
            self.max_held = max(self.max_held, self.held)
            if self.held * r.dt_ns >= 1_000_000_000:
                self.carried = self.verified = True
        else:
            self.held = 0
        if not dual and not self.arrived:
            self.carried = False
        if self.carried and dual and err <= 0.015:
            self.arrived = True
        if (
            self.arrived
            and supported
            and touched.isdisjoint(FINGERS)
            and r.opening() > r.obj["size_m"][1]
            and abs(dz) <= 0.002
            and err <= 0.015
            and np.linalg.norm(r.data.joint("block").qvel[:3]) <= 0.005
        ):
            self.rest += 1
        else:
            self.rest = 0
        if dz < -r.obj["size_m"][2]:
            self.reason = "fell"


class PickEnv(gym.Env):
    """20 Hz joint targets or explicit [5,6] controller chunks. Camera optional."""

    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(
        self, *, profile=Reset(), partial=False, chunk=False, horizon=160, privileged=False, camera=None
    ):
        self.profile, self.partial, self.chunk = profile, partial, chunk
        if type(horizon) is not int or horizon < 1:
            raise ValueError("invalid horizon")
        self.horizon, self.privileged, self.camera = horizon, privileged, camera
        self.worker = None
        self.resets = 0
        self.done = True
        lo, hi = np.deg2rad(scene()["omx"]["limits_deg"][:6]).T
        if chunk:
            lo, hi = np.tile(lo, (5, 1)), np.tile(hi, (5, 1))
        self.action_space = gym.spaces.Box(lo, hi, dtype=np.float64)
        spaces = {"state": gym.spaces.Box(-np.inf, np.inf, (20,), dtype=np.float64)}
        if privileged:
            spaces["privileged"] = gym.spaces.Box(-np.inf, np.inf, (10,), dtype=np.float64)
        if camera:
            from spike_c import SIZE

            spaces["rgb"] = gym.spaces.Box(0, 255, (*SIZE[::-1], 3), np.uint8)
            spaces["depth_m"] = gym.spaces.Box(0, np.inf, SIZE[::-1], np.float32)
        self.observation_space = gym.spaces.Dict(spaces)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        if options:
            raise ValueError("use Reset for physics ranges")
        self.seed_used = int(self.np_random.integers(2**63 - 1)) if seed is None else int(seed)
        cfg = self.profile.sample(np.random.default_rng(self.seed_used))
        if self.partial:
            cfg = subscene(Manipulator(cfg))
        cfg["scene_revision"] += self.resets
        self.resets += 1
        self.r = r = Manipulator(cfg)
        if (r.dt_ns, r.control, r.sample) != (1_000_000, 10, 50):
            raise ValueError("P1-C clock mismatch")
        self.uid = uuid4().hex
        self.task = Evaluator(r)
        self.done = False
        if self.camera:
            from core.ipc import connect
            from sdk.robot_episode import camera_request

            self.request = camera_request(r.cfg, self.uid, self.camera)
            worker = connect(r.cfg, renderer="forward_plus", worker=True, timeout=30)
            self.link = worker.__enter__()
            self.worker = worker
        try:
            return self.observe(), {"tick": 0}
        except BaseException:
            self.close()
            raise

    def observe(self):
        s = self.r.observe()
        obs = {"state": np.r_[s.joints, s.rates, s.commanded]}
        if self.privileged:
            p = s.bodies[-1].pose
            obs["privileged"] = np.r_[p.position_m, p.quat_xyzw, self.task.goal]
        if self.camera:
            from sdk.robot_episode import observe

            _, self.arrays, self.frame = observe(self.link, self.r, self.request)
            obs.update(rgb=self.arrays["rgb"].copy(), depth_m=self.arrays["depth"].copy())
        return obs

    def step(self, action):
        if self.done:
            raise gym.error.ResetNeeded("reset required")
        a = np.asarray(action, dtype=np.float64)
        if not self.action_space.contains(a):
            raise ValueError("invalid joint target")
        r = self.r
        refs = a if self.chunk else np.linspace(r.desired, a, 6)[1:]
        self.commands = []
        self.task.contacts.clear()
        self.task.trace = sha256()
        self.done = True  # any exception invalidates the rollout
        for ref in refs:
            t = r.tick
            r.command(ref[:5], ref[5])
            r.advance(self.task.tick)
            self.commands.append(
                dict(action_apply_tick=t, command=ref.tolist(), applied=r.data.ctrl.tolist())
            )
        if self.task.rest * r.dt_ns >= 400_000_000 and not self.task.reason:
            self.task.reason = "placed"
        terminated = bool(self.task.reason)
        truncated = not terminated and r.tick >= r.sample * self.horizon
        if truncated:
            self.task.reason = "time_limit"
        obs = self.observe()
        self.done = truncated or terminated
        return (
            obs,
            float(self.task.reason == "placed"),
            terminated,
            truncated,
            dict(tick=r.tick, reason=self.task.reason),
        )

    def close(self):
        self.done = True
        if self.worker is not None:
            worker, self.worker = self.worker, None
            worker.__exit__(None, None, None)
