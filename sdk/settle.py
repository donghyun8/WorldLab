"""One way for a layout to come to rest, shared by Studio, the preview and PickEnv.

The arm only holds its start pose. How often somebody looks never changes the motion.
"""

from copy import deepcopy
from functools import lru_cache

import mujoco as mj
import numpy as np

from core import transforms as tf
from physics.omx import LINKS
from physics.scene_compile import compile_scene
from physics.scene_spec import canonical
from physics.world import Part, Pose
from sdk.manipulator import Manipulator, RobotSnapshot, home, pose
from sdk.regrasp import plan, tilted

OVERLAP_M = 0.0005  # deeper contact than this is an overlap, not a resting object
SETTLE = {"limit": 2000, "quiet": 200, "speed": 0.005, "spin": 0.05}  # ticks, m/s, rad/s
FALLEN_M = 0.05  # this far below the mat nothing comes back
SAME = {"m": 0.001, "rad": np.radians(1)}  # less motion than this was already at rest


@lru_cache(maxsize=1)
def parked():
    """Common start pose of every scene, used while there is no target."""
    r = Manipulator()
    q = r.ik(home(dict(r.p, home_radius_m=r.p["radius_m"]), r.grasp))
    return np.r_[q, r.p["open_rad"]]


def opened(spec):
    """Compiled scene, robot at tick zero and why the script refuses it, if it does.

    An object on another side gets a grip for that side. A policy needs no grip. Without any usable
    task the objects are still compiled and the robot is None.
    """
    if not spec["task"]:
        return compile_scene(spec), None, None
    refused = None
    lying = tilted(spec)
    for scripted in (True, False):
        try:
            built = plan(spec) if scripted and lying else compile_scene(spec, free=not scripted)
            return built, Manipulator(compiled=built, scripted=scripted), refused
        except ValueError as error:
            refused = refused or error
    return compile_scene(dict(spec, task=None)), None, refused


def mat(cfg):
    """Lower and upper corner of the work surface."""
    row = next(o for o in cfg["objects"] if o["id"] == cfg["contact_policy"]["roles"]["WorkSurface"])
    half = np.array(row["size_m"]) / 2
    return np.array(row["position_m"]) - half, np.array(row["position_m"]) + half


def inside(name, corners, low, high):
    if (corners[:, :2] < low[:2]).any() or (corners[:, :2] > high[:2]).any():
        raise ValueError(f"{name}: 작업대 밖이에요")
    if corners[:, 2].min() < high[2] - OVERLAP_M:
        raise ValueError(f"{name}: 작업대 아래로 들어가요")


class Fall:
    """Gravity on an isolated copy of one layout. The layout itself never changes."""

    def __init__(self, spec):
        self.spec = canonical(spec)
        self.names = [r["id"] for r in self.spec["instances"]]
        if not self.names:
            raise ValueError("작업대가 비어 있어요")
        built, robot, _ = opened(self.spec)
        self.model, self.cfg = built.model, built.cfg
        m = self.model
        self.q = robot.desired if robot else parked()
        self.data, self.view = mj.MjData(m), mj.MjData(m)
        joints = [m.body(n).jntadr[0] for n in LINKS[1:]]
        self.data.qpos[m.jnt_qposadr[joints]] = np.r_[self.q, -self.q[-1]]
        mj.mj_forward(m, self.data)
        self.dofs = np.array([m.joint(n).dofadr[0] + np.arange(6) for n in self.names])
        self.arm = m.jnt_dofadr[joints[:5]]
        self.free = {m.body(n).id for n in self.names}
        self.links = {m.body(n).id for n in LINKS}
        self.shapes = {o["id"]: np.array(o["vertices_m"]) for o in self.cfg["objects"] if o["id"] in self.names}
        self.low, self.high = mat(self.cfg)
        self.tick = self.quiet = 0
        self.done, self.problem = False, ""
        self.revision = 0
        self.look()

    def advance(self, ticks):
        """Physics only. Stops by itself when quiet, lost or out of time."""
        m, d = self.model, self.data
        for _ in range(ticks):
            if self.done:
                break
            self.tick += 1
            if self.tick % 10 == 1:  # same gravity compensated hold as Manipulator.advance
                u = self.q.copy()
                u[:5] += d.qfrc_bias[self.arm] / m.actuator_gainprm[:5, 0]
                d.ctrl[:] = np.clip(u, *m.actuator_ctrlrange.T)
            mj.mj_step(m, d)
            for pair in m.geom_bodyid[d.contact.geom]:
                if self.free.intersection(pair) and self.links.intersection(pair):
                    self.problem = self.problem or "떨어지는 물체가 로봇에 닿아요"
            v = d.qvel[self.dofs]
            still = (np.linalg.norm(v[:, :3], axis=1).max() <= SETTLE["speed"]
                     and np.linalg.norm(v[:, 3:], axis=1).max() <= SETTLE["spin"])
            self.quiet = self.quiet + 1 if still else 0
            lost = [n for n in self.names if d.body(n).xpos[2] < self.high[2] - FALLEN_M]
            if any(d.warning.number):
                self.end("물리 계산 경고가 있어요")
            elif lost:
                self.end(f"{lost[0]}: 작업대 밖으로 떨어졌어요")
            elif self.quiet >= SETTLE["quiet"]:
                self.end()
            elif self.tick >= SETTLE["limit"]:
                self.end(f"{SETTLE['limit'] / 1000:g}초 안에 멈추지 않았어요")
        self.look()

    def end(self, problem=""):
        self.done = True
        self.problem = self.problem or problem
        mj.mj_forward(self.model, self.data)
        if not self.problem:
            try:
                for n in self.names:
                    b = self.data.body(n)
                    inside(n, b.xpos + self.shapes[n] @ b.xmat.reshape(3, 3).T, self.low, self.high)
            except ValueError as error:
                self.problem = str(error)

    def result(self):
        """The same layout with every object where it came to rest."""
        if not self.done or self.problem:
            raise ValueError(self.problem or "아직 움직이고 있어요")
        spec = deepcopy(self.spec)
        for row in spec["instances"]:
            b = self.data.body(row["id"])
            q = np.array(tf.from_mj_quat(b.xquat))
            row["root_pose"] = {"position_m": b.xpos.tolist(), "quat_xyzw": (q / np.linalg.norm(q)).tolist()}
        return spec

    # Screen. A separate state, so drawing leaves the solver's warm start alone.

    def look(self):
        self.view.qpos[:] = self.data.qpos
        mj.mj_forward(self.model, self.view)

    def camera_pose(self, camera):
        cam = self.view.camera(camera)
        return Pose(tuple(cam.xpos), tf.matrix_quat_xyzw(cam.xmat))

    def observe(self, camera="preview"):
        bodies = tuple(Part(n, pose(self.view.body(n))) for n in [*LINKS, *self.names])
        return RobotSnapshot(self.revision, self.tick, self.tick * 1_000_000, bodies,
                             self.camera_pose(camera), camera_id=camera)


def settle(spec):
    """Resting layout and the ticks it took. Refuses anything that never came to rest."""
    fall = Fall(spec)
    while not fall.done:
        fall.advance(10)
        if fall.problem:
            raise ValueError(fall.problem)
    return fall.result(), fall.tick


def at_rest(spec):
    """What a policy starts from: the layout itself when nothing would move, or its resting form.

    Returns the start layout and the ticks spent falling, zero when nothing was changed.
    """
    spec = canonical(spec)
    rested, ticks = settle(spec)
    for a, b in zip(spec["instances"], rested["instances"], strict=True):
        a, b = a["root_pose"], b["root_pose"]
        turn = (np.trace(tf.rotation(a["quat_xyzw"]).T @ tf.rotation(b["quat_xyzw"])) - 1) / 2
        if (np.linalg.norm(np.subtract(a["position_m"], b["position_m"])) > SAME["m"]
                or turn < np.cos(SAME["rad"])):
            return canonical(rested), ticks
    return spec, 0
