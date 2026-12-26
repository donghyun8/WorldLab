"""Synchronous P1-C pick and place. No policy, renderer or training dependency at import."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from typing import ClassVar
from uuid import uuid4

import gymnasium as gym
import numpy as np

from core import transforms as tf
from physics.omx import FINGERS, LINKS, target
from physics.omx import scene as legacy_scene
from physics.scene_compile import compile_scene
from physics.scene_spec import canonical
from sdk.layout import Reset
from sdk.manipulator import Manipulator
from sdk.regrasp import plan, tilted, used
from sdk.scene_task import check_task
from sdk.settle import SETTLE, at_rest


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
    if "rigid_payload" in world.cfg:
        radius = float(np.linalg.norm(world.obj["vertices_m"],axis=1).max())
    else:
        radius = float(np.linalg.norm(world.obj["size_m"]) / 2)
    envelope = reach + 2 * radius
    cfg = deepcopy(world.cfg)
    cfg["scene_revision"] += 1
    removed = []
    for obj in cfg["objects"]:
        if obj["role"] != "Static Collision" or obj["shape"] != "box" or obj["id"] == world.support:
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
        self.goal = target(r.p, True, r.grasp.rest_z)
        self.floor = self.goal[2]  # the 5 cm lift is measured from here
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

    def before_closing(self, r):
        return r.tick <= 1300  # frozen P1-C rule, the end of the scripted align phase

    def speed(self, r):
        return np.linalg.norm(r.data.joint(r.payload).qvel[:3])

    def tick(self, r):
        obj = r.data.body(r.payload)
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
                if r.payload in (c["a"], c["b"]) and c["normal_N"] > 0:
                    touched.update((c["a"], c["b"]))
        else:
            # Evaluation only. Keep the same force sign test without serializing contact logs.
            import mujoco as mj

            if not hasattr(self, "entities"):
                self.entities = [r.geom_entities[r.model.geom(i).name] for i in range(r.model.ngeom)]
                self.payload_geoms = set(np.flatnonzero(r.model.geom_bodyid == r.payload_id))
                self.wrench = np.zeros(6)
            for i, c in enumerate(r.data.contact):
                a, b = c.geom
                if a not in self.payload_geoms and b not in self.payload_geoms:
                    continue
                mj.mj_contactForce(r.model, r.data, i, self.wrench)
                axes = c.frame.reshape(3, 3)
                if (axes.T @ self.wrench[:3]) @ axes[0] > 0:
                    touched.update((self.entities[a], self.entities[b]))
        self.touched = touched
        if self.before_closing(r) and touched.intersection(LINKS):
            self.early_contact = True
        if touched.issuperset(FINGERS):
            self.grasped = True
        dual = touched == {r.payload, *FINGERS}
        dz = pos[2] - self.goal[2]
        err = np.linalg.norm(pos[:2] - self.goal[:2])
        lift = pos[2] - self.floor
        self.peak = max(self.peak, float(lift))
        if dual and lift >= 0.05:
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
        if self.arrived and self.resting(r, dz, err):
            self.rest += 1
        else:
            self.rest = 0
        if dz < -r.obj["size_m"][2]:
            self.reason = "fell"


    def resting(self, r, dz, err):
        """Released at the registered height of an upright object."""
        return (
            r.support in self.touched
            and self.touched.isdisjoint(FINGERS)
            and r.opening() > r.grasp.width
            and abs(dz) <= 0.002
            and err <= 0.015
            and self.speed(r) <= 0.005
        )


class SceneEvaluator(Evaluator):
    """Registered scenes. Same success rule, plus contacts that a cluttered bench can cause."""

    def __init__(self, r):
        super().__init__(r)
        self.closing = self.foreign_contact = False
        self.opened = "home_open_rad" not in r.p  # a grip on another side may open further first
        self.start = {n: r.data.body(n).xpos.copy() for n in r.others}
        self.shift = 0.0
        self.goal_yaw = r.object_yaw[1]
        if r.cfg["world"].get("grip"):  # an upright object held by other faces than registered
            R = tf.rotation(r.cfg["world"]["spec"]["task"]["goal_pose"]["quat_xyzw"])
            self.goal_yaw = np.arctan2(R[1, 0], R[0, 0])
        self.yaw_error = self.heading_error(r)
        self.free = r.cfg["world"].get("start")  # None for an upright object on the bench
        self.fallen = bool(self.free and self.free["fallen"])
        if self.free:
            self.floor = float(r.data.body(r.payload).xpos[2])

    def resting(self, r, dz, err):
        """A fallen object has no registered height, so contacts and motion decide alone."""
        if not self.fallen:
            return super().resting(r, dz, err)
        return (
            r.support in self.touched  # directly on the bench
            and self.touched.isdisjoint(LINKS)  # let go by the whole robot
            and not self.touched - {r.payload, r.support}  # not on or against another object
            and r.opening() > r.grasp.width
            and err <= 0.015
            and self.speed(r) <= SETTLE["speed"]
            and np.linalg.norm(r.data.joint(r.payload).qvel[3:6]) <= SETTLE["spin"]
        )

    def heading_error(self, r):
        """Signed heading minus the goal yaw, wrapped to half a turn. Not part of success."""
        R = r.data.body(r.payload).xmat.reshape(3, 3)
        error = np.arctan2(R[1, 0], R[0, 0]) - self.goal_yaw
        return float(np.arctan2(np.sin(error), np.cos(error)))

    def before_closing(self, r):
        # The first command that leaves the open position by a tenth. No fixed schedule.
        narrow = bool(r.desired[5] < 0.9 * r.p["open_rad"])
        self.closing |= self.opened and narrow
        self.opened |= not narrow
        return not self.closing

    def speed(self, r):
        obj, v = r.data.body(r.payload), r.data.joint(r.payload).qvel
        spin = obj.xmat.reshape(3, 3) @ v[3:6]
        com = v[:3] + np.cross(spin, obj.xipos - obj.xpos)
        return max(np.linalg.norm(v[:3]), np.linalg.norm(com))

    def tick(self, r):
        super().tick(r)
        if self.touched - {r.payload, r.support, *LINKS}:
            self.foreign_contact = True
        for name, start in self.start.items():
            self.shift = max(self.shift, float(np.linalg.norm(r.data.body(name).xpos - start)))
        self.yaw_error = self.heading_error(r)

    def report(self):
        out = dict(
            early_contact=self.early_contact,
            foreign_contact=self.foreign_contact,
            neighbor_shift_m=self.shift,
            final_yaw_err=None if self.fallen else self.yaw_error,  # rad
        )
        if self.free:
            out.update(start="fallen" if self.fallen else "raised", lift_base_m=self.floor)
        return out


class PickEnv(gym.Env):
    """20 Hz joint targets or explicit [5,6] controller chunks. Camera optional.

    Pass either a sampling profile or one saved worldlab.scene/1 layout. A scene is
    compiled again at every reset and always starts from the same state.

    scripted=False is for policies. It accepts any object pose and any reach, and lets a
    layout that would still move come to rest first. That time is not part of the episode:
    `scene` is then the resting start, `layout` the original and `preroll` its ticks.

    regrasp=True is for the script. A target that lies still on another side is held by the
    vertical faces it has there. Reach and clearance are checked, success is not promised.
    One grip of sdk.regrasp.survey, or the `grip` of a run log, asks for exactly that one.
    """

    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(
        self, *, profile=Reset(), partial=False, chunk=False, horizon=160, privileged=False, camera=None,
        scene=None, scripted=True, regrasp=False,
    ):
        self.scripted, self.preroll = scripted, 0
        if scene is None and (regrasp or not scripted):
            raise ValueError("a free start needs a saved scene")
        if regrasp and not scripted:
            raise ValueError("only the script needs a grip")
        if scene is not None:
            if profile != Reset() or partial:
                raise ValueError("a saved scene replaces profile and partial")
            scene = self.layout = canonical(scene)
            if scene["task"] is None:
                raise ValueError("choose a task target first")
            self.grip = regrasp if isinstance(regrasp, dict) else None
            self.regrasp = bool(self.grip or regrasp and tilted(scene))
            if self.regrasp:
                plan(scene, self.grip)
            elif scripted:
                check_task(scene)
            else:
                scene, self.preroll = at_rest(scene)
        self.scene = scene
        self.profile, self.partial, self.chunk = profile, partial, chunk
        if type(horizon) is not int or horizon < 1:
            raise ValueError("invalid horizon")
        self.horizon, self.privileged, self.camera = horizon, privileged, camera
        self.worker = None
        self.watch = None  # called after every physics tick, must only read
        self.resets = 0
        self.done = True
        lo, hi = np.deg2rad(legacy_scene()["omx"]["limits_deg"][:6]).T
        if chunk:
            lo, hi = np.tile(lo, (5, 1)), np.tile(hi, (5, 1))
        self.action_space = gym.spaces.Box(lo, hi, dtype=np.float64)
        spaces = {"state": gym.spaces.Box(-np.inf, np.inf, (20,), dtype=np.float64)}
        if privileged:
            spaces["privileged"] = gym.spaces.Box(-np.inf, np.inf, (10,), dtype=np.float64)
            if scene:
                for key, shape in (
                    ("com", (3,)), ("grasp_frame", (7,)), ("objects", (len(scene["instances"]), 7))
                ):
                    spaces[key] = gym.spaces.Box(-np.inf, np.inf, shape, dtype=np.float64)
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
        if self.scene:
            built = plan(self.scene, self.grip) if self.regrasp else compile_scene(self.scene, free=not self.scripted)
            cfg = dict(built.cfg, scene_revision=built.cfg["scene_revision"] + self.resets)
            self.r = r = Manipulator(compiled=replace(built, cfg=cfg), scripted=self.scripted)
        else:
            cfg = self.profile.sample(np.random.default_rng(self.seed_used))
            if self.partial:
                cfg = subscene(Manipulator(cfg))
            cfg["scene_revision"] += self.resets
            self.r = r = Manipulator(cfg)
        self.resets += 1
        if (r.dt_ns, r.control, r.sample) != (1_000_000, 10, 50):
            raise ValueError("P1-C clock mismatch")
        self.uid = uuid4().hex
        self.task = (SceneEvaluator if self.scene else Evaluator)(r)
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
            if self.scene:
                obs.update(self.ground_truth(s))
        if self.camera:
            from sdk.robot_episode import observe

            _, self.arrays, self.frame = observe(self.link, self.r, self.request)
            obs.update(rgb=self.arrays["rgb"].copy(), depth_m=self.arrays["depth"].copy())
        return obs

    def ground_truth(self, s):
        """Simulator answers for scripts and state policies. Never an image-policy input."""
        r = self.r
        obj = r.data.body(r.payload)
        R = obj.xmat.reshape(3, 3)
        poses = {b.name: np.r_[b.pose.position_m, b.pose.quat_xyzw] for b in s.bodies}
        grip = used(r.cfg)
        grasp = obj.xpos + R @ (grip["point_m"] if grip else [0.0, r.grasp.center_y, r.grasp.tcp_z])
        return dict(
            com=obj.xipos.copy(),
            grasp_frame=np.r_[grasp, tf.matrix_quat_xyzw(R)],
            objects=np.array([poses[row["id"]] for row in self.scene["instances"]]),
        )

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
            r.advance(self.task.tick if self.watch is None else self.watched)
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
        info = dict(tick=r.tick, reason=self.task.reason)
        if self.scene:
            info.update(self.task.report())
        return obs, float(self.task.reason == "placed"), terminated, truncated, info

    def watched(self, r):
        self.task.tick(r)
        self.watch(r)

    def close(self):
        self.done = True
        if self.worker is not None:
            worker, self.worker = self.worker, None
            worker.__exit__(None, None, None)
