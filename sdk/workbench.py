"""Integrated bench. Edits never step physics. Every run recompiles the saved form.

EDIT_PAUSED owns a draft spec and a pose-only view of it. SIM_RUNNING owns one PickEnv
opened from that spec, exactly as a Python user would open the saved file. PHYSICS
lets a copy of the draft fall. Only an explicit command turns its end into a layout.
"""

import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from math import asin, atan2, cos, degrees, radians, sin
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import mujoco as mj
import numpy as np

from core import transforms as tf
from core.ipc import ROOT
from physics import asset_registry as registry
from physics.grasp import Grasp
from physics.omx import LINKS, target
from physics.scene_compile import policy
from physics.scene_spec import MAX_OBJECTS, ROBOT, SCHEMA, WORKSPACE, canonical, fingerprint, load, order, save
from physics.world import Part, Pose
from robot_mode import Panel
from sdk import bench_policy
from sdk.manipulator import RobotSnapshot, pose, trajectory
from sdk.paired_camera import ring_radii, ring_scene
from sdk.scene_task import check_task, log_run
from sdk.grip_trace import GripTrace
from sdk.regrasp import Placed, plan, survey, tilted, used
from sdk.settle import OVERLAP_M, Fall, inside, mat, opened, parked, settle

EDIT, RUN, FALL = "EDIT_PAUSED", "SIM_RUNNING", "PHYSICS"
SCRIPT = "script"
SCENES = ROOT / "workspace/scenes"
EPISODES = ROOT / "workspace/scene_episodes"
NAME = re.compile("[A-Za-z0-9_-]{1,40}")
GAP_M = 0.0001  # a new object starts just above the mat
HIGHEST_M = 0.25
OWN = "own"  # the choice of a grip placed by hand
WAIT = "계산 중"
LINES = 8  # the status box holds this many
RESTING_M = 0.001  # an object this close to the mat stays on it while it is turned
SAME_M = 1e-6  # a screen coordinate this close to the stored one is the stored one
UNDO = 100


def blank():
    return canonical({
        "schema": SCHEMA, "workspace": WORKSPACE, "robot": {"profile": ROBOT},
        "contact_policy": policy()[1], "instances": [], "task": None,
    })


REASONS = {
    "must be upright": "대상이 똑바로 서 있지 않아요",
    "must lie still": "먼저 안착시켜 주세요",
    "no vertical faces": "위에서 잡을 면이 없어요",
    "no room for the fingers": "손가락 넣을 자리가 없어요",
    "does not span": "벌린 폭보다 넓어요",
    "nothing between": "손가락 사이에 물체가 없어요",
    "must rest on the bench": "대상이 떠 있어요. 안착하세요",
    "unreachable": "팔이 닿지 않아요",
    "singular": "팔이 닿지 않아요",
    "joint limit": "관절 범위를 벗어나요",
    "wrist cannot": "손목이 닿지 않아요",
    "collision during": "경로에서 충돌해요",
}


WHY = {"no room for the fingers": "손가락 충돌", "collision during": "경로 충돌", "does not span": "폭 초과",
       "nothing between": "사이에 물체 없음"}


def short(why):
    """One or two words for a refused grip. Whatever the arm cannot do is out of reach."""
    return next((v for k, v in WHY.items() if k in why), "안 닿음") if why else ""


def explain(error):
    text = str(error)
    return next((v for k, v in REASONS.items() if k in text), text)


def told(s):
    """Key numbers under the graph. Displacement is that of the CoM, seen from the hand."""
    ends = [f"{name} {s['ends'][k][0]:.1f} mm {s['ends'][k][1]:.1f}°"
            for k, name in (("close", "닫기"), ("lift", "들기"), ("hold", "유지")) if s["ends"][k]]
    force = [f"{name} {s[k]:.1f} N" for k, name in (("max_normal_N", "최대"), ("hold_normal_N", "유지 평균"))
             if s[k] is not None]
    eta = [] if s["max_eta"] is None else [f"최대 η (들기·유지)   {s['max_eta']:.2f}"]
    known = [times(s["balance"][k]) for k in ("before", "hold") if k in s["balance"]]
    if eta and known:
        eta[0] += "   ·   지지 배수   " + " → ".join(known)
    return "\n".join(["   ".join(ends), "두 손가락 법선력 합   " + "   ".join(force) if force else "", *eta])


def times(part):
    """Support factor of one instant in words."""
    if part["support"] is None:
        return WAIT
    return f"{part['support']:.0f}배 이상" if part["capped"] else f"{part['support']:.1f}배"


def weighed(title, b):
    """The balance card. What the contacts could carry before the lift, then what the fingers really did."""
    lines = [f"힘 · 모멘트 평형   ·   {title}"]
    if not (one := b.get("before")):
        return "\n".join([*lines, "손가락을 닫으면 계산해요"])
    lines += [f"무게 {one['weight_N']:.2f} N   ·   쥐는 힘 {one['normal_N']:.1f} N",
              f"CoM 모멘트   {one['weight_moment_Nm'] * 1000:.1f} mN·m", "",
              f"들기 직전 지지 배수   {times(one)}"]
    if one["support"] is not None:
        lines.append("이 접점 그대로는 못 버텨요" if one["support"] < 1 else "평형이 가능해요. 성공 보장은 아니에요")
    if b["fewest_contacts"] is not None:
        lines.append(f"접점   {one['contacts']}개   →   드는 동안 최소 {b['fewest_contacts']}개")
    if two := b.get("hold"):
        lines += ["", "유지 끝   손가락에서 빠졌어요"] if not two["contacts"] else [
            "", f"유지 끝   받치는 힘 {two['up_N']:.2f} N",
            f"남는 힘 {two['rest_force_N']:.2f} N   ·   모멘트 {two['rest_moment_Nm'] * 1000:.1f} mN·m"]
    return "\n".join(lines)


def yaw_quat(yaw):
    return [0.0, 0.0, sin(yaw / 2), cos(yaw / 2)]


def turned(quat, yaw):
    """World Z rotation first, then the stored orientation."""
    x, y, z, w = quat
    s, c = sin(yaw / 2), cos(yaw / 2)
    q = np.array([c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z])
    return (q / np.linalg.norm(q)).tolist()


def spun(quat, axis, angle):
    """Turn about a world direction first, then the stored orientation."""
    v, w = np.array(quat[:3]), quat[3]
    a, c = sin(angle / 2) * np.asarray(axis, dtype=float), cos(angle / 2)
    q = np.r_[c * v + w * a + np.cross(a, v), c * w - a @ v]
    return (q / np.linalg.norm(q)).tolist()


def to_angles(quat):
    """Roll, pitch, yaw in degrees for Rz(yaw) Ry(pitch) Rx(roll). Display and typing only."""
    R = tf.rotation(quat)
    pitch = asin(np.clip(-R[2, 0], -1, 1))
    if abs(R[2, 0]) > 1 - 1e-9:  # roll and yaw share one axis here, all of it is shown as yaw
        return [0.0, degrees(pitch), degrees(atan2(-R[0, 1], R[1, 1]))]
    return [degrees(atan2(R[2, 1], R[2, 2])), degrees(pitch), degrees(atan2(R[1, 0], R[0, 0]))]


def from_angles(roll, pitch, yaw):
    quat = [0.0, 0.0, 0.0, 1.0]
    for axis, angle in zip(np.eye(3), (roll, pitch, yaw)):
        quat = spun(quat, axis, radians(angle))
    return quat


class Stage:
    """One compiled layout, shown at tick zero. Kinematics and contact detection only."""

    tick = 0

    def __init__(self, spec):
        self.spec, self.problem = canonical(spec), ""
        task = self.spec["task"]
        # The problem is the script's. A policy only needs the robot at tick zero.
        built, self.robot, refused = opened(self.spec)
        self.q = self.robot.desired if self.robot else parked()
        self.fallen = tilted(self.spec)
        if refused:
            self.problem = explain(refused)
        self.built, self.model = built, built.model
        self.sha256 = fingerprint(self.spec)
        self.cfg = dict(built.cfg)
        self.p = self.cfg["omx"]
        self.names = [r["id"] for r in self.spec["instances"]]
        self.objects = {o["id"]: o for o in self.cfg["objects"] if o["id"] in self.names}
        self.radii = {
            n: float(np.linalg.norm(np.array(o["vertices_m"])[:, :2], axis=1).max())
            for n, o in self.objects.items()
        }
        self.data = mj.MjData(self.model)
        if task:
            self.obj = self.objects[task["target"]]
            self.grasp = Grasp(-min(v[2] for v in self.obj["vertices_m"]), 0.0)
            self.ring = float(ring_radii(self)[1])
        joints = [self.model.body(n).jntadr[0] for n in LINKS[1:]]
        self.data.qpos[self.model.jnt_qposadr[joints]] = np.r_[self.q, -self.q[-1]]
        mj.mj_forward(self.model, self.data)
        self.low, self.high = mat(self.cfg)
        self.top = float(self.high[2])
        self.origin = target(dict(self.p, radius_m=0.0), False, 0)[:2]  # first joint of the arm
        self.poses = {r["id"]: self.numbers(r["root_pose"], r["id"]) for r in self.spec["instances"]}
        if task:
            self.poses["goal"] = self.numbers(task["goal_pose"])

    def lowest(self, name, row):
        """Height of the lowest vertex above the mat for any pose of this object."""
        v = np.array(self.objects[name]["vertices_m"])
        return float((v @ tf.rotation(row["quat_xyzw"])[2]).min() + row["position_m"][2] - self.top)

    def numbers(self, row, name=None):
        """X and Y from the arm base, gap to the mat in mm, then roll, pitch, yaw."""
        xy = (np.array(row["position_m"][:2]) - self.origin) * 1000
        gap = self.lowest(name, row) * 1000 if name else 0.0
        return [*xy.tolist(), gap, *to_angles(row["quat_xyzw"])]

    def owner(self, geom):
        body = self.model.geom_bodyid[geom]
        return self.model.body(body).name if body else self.model.geom(geom).name

    def corners(self, name):
        body = self.data.body(name)
        return body.xpos + np.array(self.objects[name]["vertices_m"]) @ body.xmat.reshape(3, 3).T

    def check_bounds(self):
        for name in self.names:
            inside(name, self.corners(name), self.low, self.high)
        task = self.spec["task"]
        if task:
            xy = np.array(task["goal_pose"]["position_m"][:2])
            reach = self.ring
            if (xy - reach < self.low[:2]).any() or (xy + reach > self.high[:2]).any():
                raise ValueError("목표가 작업대 밖이에요")

    def check(self):
        self.check_bounds()
        for c in self.data.contact:
            pair = [self.owner(g) for g in c.geom]
            if c.dist < -OVERLAP_M and set(pair) & set(self.names):
                raise ValueError("겹쳐요: " + " / ".join(sorted(pair)))
        # MuJoCo reports nothing at all for two hulls with exactly the same centre.
        solid = [i for i in range(self.model.ngeom)
                 if self.model.geom_contype[i] and self.owner(i) in self.names]
        for i, a in enumerate(solid):
            for b in solid[:i]:
                if self.owner(a) != self.owner(b) and np.allclose(
                    self.data.geom_xpos[a], self.data.geom_xpos[b], rtol=0, atol=1e-5
                ):
                    raise ValueError("겹쳐요: " + " / ".join(sorted((self.owner(a), self.owner(b)))))
        return self

    def camera_pose(self, camera):
        cam = self.data.camera(camera)
        return Pose(tuple(cam.xpos), tf.matrix_quat_xyzw(cam.xmat))

    def observe(self, camera="preview"):
        bodies = tuple(Part(n, pose(self.data.body(n))) for n in [*LINKS, *self.names])
        return RobotSnapshot(self.revision, 0, 0, bodies, self.camera_pose(camera), camera_id=camera)

    def scene(self):
        """What Godot draws. The ring is visual only and never reaches MuJoCo."""
        task = self.spec["task"]
        if not task:
            return self.cfg
        return ring_scene(self, np.array(task["goal_pose"]["position_m"]))

    def topology(self):
        """Nodes, labels and the ring shape. A change needs a new Godot world."""
        task = self.spec["task"]
        return (
            [(r["id"], r["asset"]["sha256"], self.objects[r["id"]]["instance_id"])
             for r in self.spec["instances"]],
            task and (task["target"], self.ring),
        )


class Playback:
    """The recorder's own observation boundaries, shown under this desk's revision."""

    def __init__(self, stage):
        self.revision, self.frame = stage.revision, None
        self.stage = stage

    @property
    def tick(self):
        return self.observe().simulation_tick

    def observe(self, camera="preview"):
        frame = self.frame
        if frame is None:
            return self.stage.observe(camera)
        return replace(frame[camera], scene_revision=self.revision)

    def camera_pose(self, camera):
        return self.observe(camera).preview


class Workbench(Panel):
    def __init__(self, scenes=SCENES, episodes=EPISODES):
        self.folder, self.episodes = Path(scenes), Path(episodes)
        self.catalog = {}
        self.camera, self.main_camera = "wrist", "preview"
        self.file, self.saved = "", None
        self.selected = ""
        self.notice = "물체를 추가하거나 저장한 장면을 여세요"
        self.state, self.paused = EDIT, True
        self.env = self.expert = self.run = None
        self.fall = None  # a copy of the layout under gravity
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workbench")
        self.study = False  # grips and how they settle, instead of the editing panels
        self.scout = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grips")
        self.search = self.found = self.choice = self.trace = None  # all belong to one layout
        self.free = False  # the player places the grip instead of choosing one
        self.own = self.asked = None  # the placed grip, and the question that is still being answered
        self.tried = []  # placed grips that were run on this layout, in order
        self.placed = {}  # layout to its geometry, only touched by the background thread
        self.pending = None  # ("check" | "load" | "record", future)
        self.cancelled = False
        self.timing = {}
        self.rebuild = False
        self.stage = None
        self.past, self.future = deque(maxlen=UNDO), []  # (layout, selection)
        self.controller, self.models = SCRIPT, {}
        self.policy = self.loaded = self.drive = None  # adapter, its package, current episode
        self.claim, self.claimed = (lambda on: None), False  # Studio lends the GPU
        self.domain = self.current = self.light = None
        self.results = {}  # last result of each controller on this exact layout
        self.revision = 0
        self.show(Stage(blank()))
        self.rebuild = False
        self.scan()

    def scan(self):
        """Read the registry again. A broken file is reported and never hides the others."""
        old = self.catalog
        self.catalog, problems = registry.library()
        new = [k for k in self.catalog if k not in old]
        if problems:
            self.notice = f"읽지 못한 에셋 {len(problems)}개   /   {problems[0]}"[:110]
        elif old and new:
            self.notice = "새 에셋   " + ", ".join(new)[:90]
        self.models = bench_policy.library()
        if self.loaded and self.loaded != self.package():
            self.release()  # replaced or removed while another room was open
        if self.controller != SCRIPT and not self.package():
            self.controller = SCRIPT
            self.notice = "고른 모델이 등록 폴더에 없어요. 스크립트로 바꿨어요"
        self.compare()

    # Presentation ---------------------------------------------------------------

    def show(self, stage):
        """Swap in one complete layout. A new revision, episode and tick zero every time."""
        old, self.stage = self.stage, stage
        self.rebuild |= old is None or old.topology() != stage.topology()
        if old is None or old.sha256 != stage.sha256:
            self.results = {}
            self.found = self.choice = self.trace = self.own = self.asked = None
            self.tried = []
        self.fresh(stage)
        self.scene = stage.scene()
        self.listing = self.files()
        if self.selected not in ([*stage.names, "goal"] if stage.spec["task"] else stage.names):
            self.selected = ""
        self.compare()

    def fresh(self, robot):
        self.revision += 1
        robot.revision = self.revision
        self.stage.cfg["scene_revision"] = self.revision
        if self.stage is not robot:
            self.scene = dict(self.scene, scene_revision=self.revision)
        self.uid = uuid4().hex
        self.r = robot

    @property
    def spec(self):
        return self.stage.spec

    @property
    def busy(self):
        return self.pending is not None

    def editable(self):
        return self.state == EDIT and not self.busy

    def finished(self):
        """The run is over and only its final pose is still on screen."""
        return self.state == RUN and not self.busy and (self.env.done or self.run["reason"] == "error")

    def package(self):
        return self.models.get(self.controller, (None,))[0]

    def label(self):
        if self.controller == SCRIPT and self.picked():
            if self.choice != OWN:
                return f"후보 {self.choice}"
            grip = self.own["grip"]
            return f"직접 {self.tried.index(grip) + 1}" if grip in self.tried else "직접 지정"
        return "스크립트" if self.controller == SCRIPT else self.models[self.controller][1].split("   ")[0]

    def compare(self):
        """Current layout against the chosen model's training range."""
        package = self.package()
        self.domain = package and bench_policy.envelope(package)
        self.current = None
        # During a run, what the policy really started from. That may be a fallen form of the layout.
        robot = self.env.r if self.drive and self.env else self.stage.robot
        if package and robot:
            self.current = bench_policy.inspect(self.domain, robot, self.stage.scene(), self.light)

    def lighting(self, energy, color):
        self.light = (energy, color)
        self.compare()

    def runnable(self):
        """A policy starts anywhere. The script needs a side it can reach and hold."""
        return self.editable() and bool(self.spec["task"]) and bool(self.stage.robot) and not self.refusal()

    def refusal(self):
        """Why the chosen controller cannot start here."""
        if self.package():
            return "" if self.stage.robot else self.stage.problem
        row = self.picked()
        if row is None:
            return self.stage.problem
        return row["why"] and ("지정한 파지는 " if self.choice == OWN else "고른 후보는 ") + row["why"]

    def picked(self):
        """The grip the player chose for the script, None for the usual one."""
        if self.choice == OWN:
            return self.own
        return next((r for r in self.found["rows"] if r["id"] == self.choice), None) if self.choice else None

    def ood(self):
        """Outside the trained conditions as far as the package records them. None for the script."""
        now = self.current
        return bool(now["differences"] or now["status"] in ("outside", "unsupported")) if now else None

    def transferable(self):
        """The layout can go to the robot desk, also straight after a finished run."""
        ready = self.editable() or self.finished()
        return ready and bool(self.spec["task"]) and not self.stage.problem and not self.stage.fallen

    def hud(self, key=""):
        spec, task = self.spec, self.spec["task"]
        recording = self.busy and self.pending[0] == "record"
        checking = self.busy and self.pending[0] in ("check", "load")
        step = self.r.tick
        rows = {r["id"]: r for r in spec["instances"]}

        def axes(row):
            return (tf.B @ tf.rotation(row["quat_xyzw"])).T.tolist()

        lines = [f"장면    {self.file or '저장 전'}{'  *' if self.dirty() else ''}",
                 f"물체    {len(rows)} / {MAX_OBJECTS}"]
        if task:
            held = self.held()
            where = task["grasp"] if not held or held["wall"] == task["grasp"] else f"다른 면 {held['width_m'] * 1000:.0f} mm"
            if self.picked():
                where = self.label() if self.controller == SCRIPT else "파지 지정"
                where += f"   {held['width_m'] * 1000:.0f} mm"
            lines.append(f"대상    {task['target']}   {rows[task['target']]['asset']['id']}   ·   {where}")
        else:
            lines.append("대상    없음")
        row = self.picked()
        if self.stage.problem and not (row and not row["why"]):
            only = self.package() and self.stage.robot
            lines.append(("스크립트 불가   " if only else "실행 불가   ") + self.stage.problem[:30])
        if self.run and self.run.get("report"):
            row = self.run["report"]
            if not self.run["reason"]:
                lines.append("결과    진행 중")
            yaw = row["final_yaw_err"]
            lines.append(("넘어진 시작" if yaw is None else f"방향 오차  {np.degrees(yaw):+.1f}°")
                         + f"   옆 물체 이동 {row['neighbor_shift_m'] * 1000:.1f} mm")
        for name, result in list(self.results.items())[-min(3, LINES - len(lines)):]:
            lines.append(f"{name[:18]}    {result}")
        mode = "REC" if recording else ("CHECKING" if checking else self.state)
        if self.state != EDIT and self.paused and not recording:
            mode += "  ·  PAUSED"
        return dict(
            detail="\n".join(lines), state=f"{mode}    /    {step / 1000:.2f} s", message=self.notice,
            view="WRIST" if self.camera == "wrist" else "FIXED", key=key,
            lab=dict(
                bench=True, episode=self.uid, active="", main_camera=self.main_camera,
                inset_camera=self.camera, state=self.state, editable=self.editable(),
                recording=recording, checking=checking,
                runnable=self.runnable(), falling=self.state == FALL, preroll=bool(self.fall and self.drive),
                keepable=self.keepable(), fallen=self.stage.fallen, ood=self.ood(),
                transferable=self.transferable(), retry=self.finished(),
                recordable=self.runnable() and self.controller == SCRIPT,
                study=self.studied() if self.study else None,
                controllers=[[SCRIPT, "스크립트   정답 위치 사용"], *([k, text] for k, (_, text) in self.models.items())],
                controller=self.controller, domain=self.current,
                views={n: self.r.camera_pose(n).godot(engine_camera=True) for n in ("preview", "wrist")},
                assets=[
                    dict(id=k, mass_g=a["inertial"]["mass_kg"] * 1000, friction=a["pad_friction"],
                         com_mm=[c * 1000 for c in a["inertial"]["com_m"]], hulls=len(a["hulls"]))
                    for k, a in self.catalog.items()
                ],
                files=self.listing, file=self.file, dirty=self.dirty(), selected=self.selected,
                objects=[
                    dict(id=n, asset=rows[n]["asset"]["id"], target=bool(task) and n == task["target"],
                         at=tf.world_to_godot(rows[n]["root_pose"]["position_m"]).tolist(),
                         radius=self.stage.radii[n], axes=axes(rows[n]["root_pose"]), pose=self.stage.poses[n])
                    for n in self.stage.names
                ],
                goal=tf.world_to_godot(task["goal_pose"]["position_m"]).tolist() if task else None,
                goal_axes=axes(task["goal_pose"]) if task else None, goal_pose=self.stage.poses.get("goal"),
                grip=self.grip(), undo=bool(self.past), redo=bool(self.future),
                ring=self.stage.ring if task else 0.0, table=self.stage.top, full=len(rows) >= MAX_OBJECTS,
            ),
        )

    def held(self):
        """The grip found for a target on another side, None for the registered one."""
        if row := self.picked():
            return row["grip"]
        return self.stage.robot and used(self.stage.robot.cfg)

    # Grips ----------------------------------------------------------------------

    def look(self):
        """Judge every grip of this layout in the background, once and only while it is watched."""
        if self.search and self.search[1].done():
            (sha, future), self.search = self.search, None
            if sha == self.stage.sha256:
                try:
                    self.found = self.listed(future.result())
                except ValueError as error:
                    self.found = dict(rows=[], note=explain(error), com=None, hands={}, auto=0)
        if self.asked and self.asked[1].done():
            (sha, future), self.asked = self.asked, None
            if sha == self.stage.sha256:
                self.answered(future)
        if self.study and self.state == EDIT and self.found is None and not self.search and self.spec["task"]:
            self.search = self.stage.sha256, self.scout.submit(survey, deepcopy(self.spec))

    # A grip placed by hand -------------------------------------------------------

    def ask(self, question):
        """Judge one placed grip in the background. Only the latest question counts."""
        sha, spec = self.stage.sha256, deepcopy(self.spec)

        def work():
            if sha not in self.placed:
                self.placed.clear()
                self.placed[sha] = Placed(spec)
            placed = self.placed[sha]
            want = question if "yaw" in question else placed.struck(*question["ray"], question["heading"])
            return want and placed.grip(want)

        if self.asked:
            self.asked[1].cancel()
        self.asked = sha, self.scout.submit(work)

    def answered(self, future):
        try:
            row = future.result()
        except ValueError as error:  # the target itself cannot be held here
            self.own, self.notice = None, explain(error)
            self.choice = None if self.choice == OWN else self.choice
            return
        if row is None:  # beside the target
            return
        self.own, self.choice = dict(row, why=short(row["why"])), OWN
        self.notice = (f"직접 지정   /   탈락: {self.own['why']}" if row["why"]
                       else "직접 지정   /   Space로 이 자리를 잡아요")

    def toggle_free(self):
        """Between choosing from the list and placing a grip by hand."""
        self.free, self.choice = not self.free, None
        if self.free and self.own:
            self.choice = OWN
        self.notice = ("직접 지정   /   대상에서 잡을 자리를 누르세요" if self.free
                       else "파지 분석   /   점을 가리키면 이유, 누르면 그 후보로 실행")

    def strike(self, start, way):
        """The mouse ray through the target says where to hold it."""
        start, way = (np.asarray(v, dtype=float) for v in (start, way))
        if start.shape != (3,) or way.shape != (3,) or not np.isfinite([start, way]).all() or not way.any():
            raise ValueError("잘못된 위치예요")
        if not self.spec["task"]:
            raise ValueError("먼저 작업 대상을 고르세요")
        self.free = True
        heading = self.own["want"]["yaw"] if self.own else None
        self.ask(dict(ray=(tf.godot_to_world(start), tf.godot_to_world(way)), heading=heading))

    def adjust(self, index, value, more=False):
        """Heading in degrees, height above the mat or distance from the CoM along the face in mm."""
        if not self.own:
            raise ValueError("먼저 대상에서 잡을 자리를 누르세요")
        if type(value) not in (int, float) or not np.isfinite(value) or index not in range(3):
            raise ValueError("숫자를 넣으세요")
        want = dict(self.own["want"])
        key = ("yaw", "height_m", "along_m")[index]
        new = (radians(value) if index == 0 else value / 1000) + (want[key] if more else 0.0)
        if index and not abs(new) <= 0.2:
            raise ValueError("200 mm 안에서 정하세요")
        if index:
            want[key] = new
        else:  # turn about the hand, not about the CoM
            a, b, d = want["along_m"], want["across_m"], new - want["yaw"]
            want.update(yaw=atan2(sin(new), cos(new)), along_m=a * cos(d) + b * sin(d),
                        across_m=b * cos(d) - a * sin(d))
        # The numbers follow at once, so that several key presses add up.
        self.own, self.choice = dict(self.own, want=want, why=WAIT), OWN
        self.ask(want)

    def placing(self):
        """What the screen needs to draw and edit the placed grip."""
        row = self.own
        if not row:
            return dict(row=None, busy=bool(self.asked))
        want = row["want"]
        half_turn = (degrees(want["yaw"]) + 90) % 180 - 90
        return dict(busy=bool(self.asked), row=dict(
            why=row["why"], fields=[half_turn, want["height_m"] * 1000, want["along_m"] * 1000],
            at=tf.world_to_godot(row["tool"]).tolist(), yaw=row["yaw"], width=row["width_m"] * 1000,
            lever=row["lever_m"] * 1000, open=degrees(row["grip"]["open_rad"]), hand=row["hand"],
            com=tf.world_to_godot(row["com"]).tolist(), ends=[tf.world_to_godot(e).tolist() for e in row["ends"]]))

    def listed(self, out):
        rows = [dict(r, why=short(r["why"])) for r in out["rows"]]
        auto = next((r["id"] for r in rows if not r["why"]), 0)
        if not self.stage.fallen:
            auto = 0  # the usual run of an upright target is its registered grasp, not one of these
        shown = [dict(
            id=r["id"], at=tf.world_to_godot(r["tool"]).tolist(), yaw=r["yaw"], why=r["why"], wall=r["wall"],
            width=r["width_m"] * 1000, shift=r["shift_m"] * 1000, lever=r["lever_m"] * 1000, height=r["height_m"] * 1000,
            along=r["along_m"] * 1000, open=f"{r['grip']['open_rad']:g}") for r in rows]
        return dict(rows=rows, shown=shown, note="", auto=auto, com=tf.world_to_godot(out["com"]).tolist(),
                    hands={f"{k:g}": v for k, v in out["hands"].items()})

    def toggle_study(self):
        if not self.spec["task"] and not self.study:
            raise ValueError("먼저 작업 대상을 고르세요")
        self.study = not self.study
        self.notice = ("파지 분석   /   점을 가리키면 이유, 누르면 그 후보로 실행" if self.study
                       else "편집 화면")

    def pick_grip(self, index):
        """The next script run takes exactly this grip. Zero goes back to the usual one."""
        if index == 0:
            self.own = self.asked = None
        elif not self.found or type(index) is not int or index not in [0, *(r["id"] for r in self.found["rows"])]:
            raise ValueError("후보를 계산하고 있어요")
        self.choice = index or None
        self.free = self.free and not index
        row = self.picked()
        self.notice = ("기본 파지로 돌아왔어요" if row is None else f"후보 {index}   /   탈락: {row['why']}" if row["why"]
                       else f"후보 {index}   /   Space로 이 자리를 잡아요")

    def studied(self):
        found, trace, running = self.found, self.trace, self.state == RUN and self.env and not self.drive
        out = dict(
            busy=bool(self.search), note=found["note"] if found else "",
            choice=self.choice if self.choice and self.choice != OWN else 0,
            own=self.placing() if self.free else None,
            auto=found["auto"] if found else 0, rows=found.get("shown", []) if found else [],
            com=found and found["com"], hands=found["hands"] if found else {}, trace=None)
        if trace:
            tick = self.r.tick if running else 0
            out["trace"] = dict(
                title=trace.title, rows=trace.rows, marks=[trace.marks[k] for k in ("close", "lift", "hold")],
                text=told(trace.summary()), pinned=trace.pinned if trace.begin <= tick <= trace.open else None,
                contacts=[[tf.world_to_godot(p).tolist(), eta] for p, eta, _ in trace.contacts] if running else [],
                balance=weighed(trace.title, trace.balance()) if running else None)
        return out

    def grip(self):
        """Where the script closes on the target: which choice, out of how many, and both faces."""
        task = self.spec["task"]
        if not task:
            return None
        row = self.row(self.spec, task["target"])
        frames = self.asset(row)["grasp_frames"]
        frame, R = frames[task["grasp"]], tf.rotation(row["root_pose"]["quat_xyzw"])
        ends = [R @ [0.0, y, frame["tcp_z_m"]] for y in frame["faces_y_m"]]
        if held := self.held():
            half = held["width_m"] / 2
            ends = [R @ (np.array(held["point_m"]) + s * half * np.array(held["axis"])) for s in (-1, 1)]
        return dict(
            index=list(frames).index(task["grasp"]) + 1, count=len(frames),
            shown=bool(held) or (len(frames) > 1 and not self.stage.fallen),
            faces=[tf.world_to_godot(row["root_pose"]["position_m"] + e).tolist() for e in ends],
        )

    def files(self):
        return sorted(f.stem for f in self.folder.glob("*.json") if NAME.fullmatch(f.stem))

    def dirty(self):
        return self.saved != self.stage.sha256

    # Commands -------------------------------------------------------------------

    def handle(self, cmd):
        """Any refusal keeps the previous layout and becomes one line on screen."""
        try:
            self.command(cmd)
        except (ValueError, KeyError, OSError, ArithmeticError) as error:
            self.notice = explain(error)[:110]

    def command(self, cmd):
        name, args = (cmd, []) if isinstance(cmd, str) else (cmd[0], cmd[1:])
        if name in ("camera", "main_view", "inset_view"):
            def other(view):
                return "wrist" if view == "preview" else "preview"

            if name == "inset_view":
                self.camera = other(self.camera)
            elif name == "camera" and self.camera != self.main_camera:
                self.camera, self.main_camera = self.main_camera, self.camera
            else:
                self.main_camera = other(self.main_camera)
        elif name == "cancel" or name == "reset" and self.busy:
            self.cancelled = True
        elif name == "pause" and self.state != EDIT and not self.busy:
            if not (self.fall.done if self.fall else self.env.done):
                self.paused = not self.paused
        elif name == "step" and self.state != EDIT and not self.busy:
            if self.paused:
                self.advance()
        elif name == "reset" and self.state != EDIT and not self.busy:
            self.stop()
        elif self.state == FALL and name in ("play", "settle"):
            self.stop() if name == "play" else self.keep()
        elif name == "play":
            if not self.editable():
                raise ValueError("편집 상태에서만 재생할 수 있어요. R로 정지하세요")
            self.drop_in(Fall(self.spec))
        elif name == "retry" and self.finished():
            self.stop()
            self.request_run(False)
        elif name == "controller":
            self.choose(*args)
        elif name == "study":
            self.toggle_study()
        elif name == "free" and self.study:
            self.toggle_free()
        elif name in ("pause", "record") and self.editable():
            self.request_run(name == "record")
        elif name in EDITS:
            if not self.editable():
                raise ValueError("물리 재생 중에는 편집할 수 없어요. 원래대로를 누르세요" if self.state == FALL
                                 else "실행 중에는 편집할 수 없어요. R로 정지하세요")
            EDITS[name](self, *args)
        elif name in ("reset", "step", "pause", "record", "retry"):
            pass  # nothing to stop or advance in this state
        else:
            self.notice = "편집: 핸들 드래그   /   실행: Space"

    def edit(self, change, notice):
        """Build and check a copy. Only a valid layout replaces the current one."""
        start = perf_counter()
        spec = deepcopy(self.spec)
        change(spec)
        stage = Stage(spec).check()
        self.past.append((self.spec, self.selected))
        self.future.clear()
        self.show(stage)
        self.run = None
        self.timing["edit_ms"] = (perf_counter() - start) * 1000
        self.notice = notice

    def travel(self, back, ahead, notice):
        if not back:
            raise ValueError(f"{notice} 편집이 없어요")
        spec, selected = back[-1]
        stage = Stage(spec)
        ahead.append((self.spec, self.selected))
        back.pop()
        self.selected, self.run = selected, None
        self.show(stage)
        self.notice = f"{notice}   /   {len(back)}번 더 가능"

    def undo(self):
        self.travel(self.past, self.future, "되돌리기")

    def redo(self):
        self.travel(self.future, self.past, "다시 하기")

    def row(self, spec, name=None):
        name = name or self.selected
        rows = {r["id"]: r for r in spec["instances"]}
        if name not in rows:
            raise ValueError("먼저 물체를 고르세요")
        return rows[name]

    def asset(self, row):
        return registry.load(row["asset"]["id"], row["asset"]["version"])

    def free_spots(self, reach):
        """Polar slots in front of the arm that keep a finger width from everything else."""
        origin = self.stage.origin
        taken = [(np.array(r["root_pose"]["position_m"][:2]), self.stage.radii[r["id"]])
                 for r in self.spec["instances"]]
        task = self.spec["task"]
        if task:
            taken.append((np.array(task["goal_pose"]["position_m"][:2]), self.stage.ring))
        for radius in (0.205, 0.255, 0.16, 0.3):
            for azimuth in (-0.34, 0.34, 0.0, -0.75, 0.75, -1.15, 1.15):
                xy = origin + radius * np.array([cos(azimuth), sin(azimuth)])
                inside = (xy - reach >= self.stage.low[:2]).all() and (xy + reach <= self.stage.high[:2]).all()
                if inside and all(np.linalg.norm(xy - at) >= reach + r + 0.012 for at, r in taken):
                    yield xy, azimuth

    def add(self, key):
        asset = self.catalog.get(key)
        if asset is None:
            raise ValueError("등록되지 않은 물체예요")
        if len(self.spec["instances"]) >= MAX_OBJECTS:
            raise ValueError(f"물체는 최대 {MAX_OBJECTS}개예요")
        used = {order(n) for n in self.stage.names}
        name = f"obj_{next(i for i in range(1, MAX_OBJECTS + 1) if i not in used)}"
        reach = np.linalg.norm(np.array(asset["visual"]["vertices"])[:, :2], axis=1).max()
        spot = next(self.free_spots(reach), None)
        if spot is None:
            raise ValueError("빈 자리가 없어요. 물체를 옮긴 뒤 추가하세요")
        (x, y), azimuth = spot
        height = self.stage.top + asset["support_m"] + GAP_M

        def change(spec):
            spec["instances"].append({
                "id": name, "asset": registry.reference(asset), "overrides": {},
                "root_pose": {"position_m": [x, y, height], "quat_xyzw": yaw_quat(azimuth)},
            })

        self.edit(change, f"{name}   {key} 추가")
        self.selected = name
        if not self.spec["task"] and asset["grasp_frames"]:
            try:
                self.target()
                self.past.pop()  # one undo takes back the object and its goal together
            except ValueError:
                pass  # no room for a goal yet, the object itself stays

    def delete(self):
        name = self.row(self.spec)["id"]

        def change(spec):
            spec["instances"] = [r for r in spec["instances"] if r["id"] != name]
            if spec["task"] and spec["task"]["target"] == name:
                spec["task"] = None

        self.edit(change, f"{name} 삭제")

    def select(self, name):
        if name != "goal" or not self.spec["task"]:
            self.row(self.spec, name)
        self.selected = name

    def move(self, name, xyz):
        """Slide on a horizontal plane. Height and orientation stay."""
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("잘못된 위치예요")
        x, y, _ = tf.godot_to_world(xyz).tolist()

        def change(spec):
            self.where(spec, name)["position_m"][:2] = [x, y]

        self.edit(change, f"{name} 이동")
        self.selected = name

    def where(self, spec, name):
        if name == "goal":
            if not spec["task"]:
                raise ValueError("작업 대상이 없어요")
            return spec["task"]["goal_pose"]
        if not name:
            raise ValueError("먼저 물체를 고르세요")
        return self.row(spec, name)["root_pose"]

    def turn(self, degrees):
        if type(degrees) not in (int, float) or not abs(degrees) <= 180:
            raise ValueError("잘못된 회전이에요")
        name = self.selected

        def change(spec):
            row = self.where(spec, name)
            row["quat_xyzw"] = turned(row["quat_xyzw"], radians(degrees))

        self.edit(change, f"{name}   {degrees:+g}° 회전")

    def place(self, name, xyz):
        """Free move from a handle. A height below the mat becomes the mat."""
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("잘못된 위치예요")
        new = tf.godot_to_world(xyz)

        def change(spec):
            row = self.where(spec, name)
            at = row["position_m"]
            for i in range(2 if name == "goal" else 3):
                if abs(new[i] - at[i]) > SAME_M:
                    at[i] = float(new[i])
                    if i == 2:
                        self.above(name, row)

        self.edit(change, f"{name} 이동")
        self.selected = name

    def above(self, name, row):
        """Keep a changed height between the mat and the ceiling of the bench."""
        row["position_m"][2] += max(0.0, GAP_M - self.stage.lowest(name, row))
        if row["position_m"][2] > self.stage.top + HIGHEST_M:
            raise ValueError(f"높이는 {HIGHEST_M * 1000:.0f} mm까지예요")

    def rest(self, name, row):
        """After a tilt. What stood on the mat still does, and nothing goes through it."""
        gap = self.stage.lowest(name, row)
        if gap < GAP_M or self.stage.poses[name][2] <= RESTING_M * 1000:
            row["position_m"][2] += GAP_M - gap

    def spin(self, name, axis, degrees, local=False):
        """Turn about one world or object axis through the object's origin."""
        if type(degrees) not in (int, float) or not abs(degrees) <= 360 or axis not in (0, 1, 2):
            raise ValueError("잘못된 회전이에요")
        if name == "goal" and axis != 2:
            raise ValueError("목표는 Z축으로만 돌릴 수 있어요")

        def change(spec):
            row = self.where(spec, name)
            quat = row["quat_xyzw"]
            if axis == 2 and (not local or name == "goal"):
                row["quat_xyzw"] = turned(quat, radians(degrees))
                return
            way = tf.rotation(quat)[:, axis] if local else np.eye(3)[axis]
            row["quat_xyzw"] = spun(quat, way, radians(degrees))
            self.rest(name, row)

        self.edit(change, f"{name}   {'XYZ'[axis]} {degrees:+.1f}° 회전")
        self.selected = name

    def field(self, name, index, value):
        """One typed number: X, Y, gap to the mat in mm, or roll, pitch, yaw in degrees."""
        if type(value) not in (int, float) or not np.isfinite(value) or index not in range(6):
            raise ValueError("숫자를 넣으세요")
        if index > 2 and abs(value) > 360:
            raise ValueError("각도는 -360에서 360까지예요")
        if name == "goal" and index in (2, 3, 4):
            raise ValueError("목표는 X, Y, Yaw만 바꿀 수 있어요")
        now = self.stage.poses.get(name)

        def change(spec):
            row = self.where(spec, name)
            if index < 2:
                row["position_m"][index] = float(self.stage.origin[index] + value / 1000)
            elif index == 2:
                row["position_m"][2] += (value - now[2]) / 1000
                self.above(name, row)
            elif index == 5:
                row["quat_xyzw"] = turned(row["quat_xyzw"], radians(value - now[5]))
            else:
                angles = now[3:]
                angles[index - 3] = value
                row["quat_xyzw"] = from_angles(*angles)
                self.rest(name, row)

        self.edit(change, f"{name}   {('X', 'Y', '높이', 'Roll', 'Pitch', 'Yaw')[index]} {value:g}")
        self.selected = name

    def lift(self, mm):
        if type(mm) not in (int, float) or not np.isfinite(mm):
            raise ValueError("잘못된 높이예요")
        name = self.row(self.spec)["id"]
        floor = self.stage.top - self.stage.corners(name)[:, 2].min()  # negative gap below it

        def change(spec):
            row = self.row(spec, name)["root_pose"]["position_m"]
            row[2] += max(mm / 1000, floor + GAP_M)
            if row[2] > self.stage.top + HIGHEST_M:
                raise ValueError(f"높이는 {HIGHEST_M * 1000:.0f} mm까지예요")

        self.edit(change, f"{name} 높이 변경   /   바닥에 안착으로 떨어뜨리세요")

    def target(self):
        """Make the selection the pick target. The goal keeps its place when there is one."""
        row = self.row(self.spec)
        asset = self.asset(row)
        if not asset["grasp_frames"]:
            raise ValueError("파지 기준면이 없는 물체예요")
        old = self.spec["task"]
        height = self.stage.top + asset["support_m"]
        if old:
            goal = deepcopy(old["goal_pose"])
            goal["position_m"][2] = height
        else:
            reach = self.stage.radii[row["id"]] + 0.0115  # outer edge of the ring
            spot = next(self.free_spots(reach), None)
            if spot is None:
                raise ValueError("목표를 놓을 자리가 없어요")
            (x, y), azimuth = spot
            goal = {"position_m": [x, y, height], "quat_xyzw": yaw_quat(azimuth)}
        task = {"target": row["id"], "grasp": next(iter(asset["grasp_frames"])), "goal_pose": goal}
        self.edit(lambda spec: spec.update(task=task), f"작업 대상   {row['id']}")

    def next_grasp(self):
        task = self.spec["task"]
        if not task:
            raise ValueError("작업 대상이 없어요")
        names = list(self.asset(self.row(self.spec, task["target"]))["grasp_frames"])
        key = names[(names.index(task["grasp"]) + 1) % len(names)]
        self.edit(lambda spec: spec["task"].update(grasp=key), f"파지 기준면   {key}")

    def drop(self):
        start = perf_counter()
        spec, ticks = settle(self.spec)
        self.edit(lambda new: new.update(instances=spec["instances"]), "")
        self.timing["settle_ms"] = (perf_counter() - start) * 1000
        self.notice = f"안착 완료   /   {ticks} ms 만에 정지"

    def new(self):
        self.show(Stage(blank()))
        self.forget()
        self.file, self.saved, self.run = "", None, None
        self.notice = "새 장면"

    def forget(self):
        """Undo never crosses from one file into another."""
        self.past.clear()
        self.future.clear()

    def open(self, name):
        if not isinstance(name, str) or name not in self.files():
            raise ValueError("저장된 장면을 고르세요")
        stage = Stage(load(self.folder / (name + ".json"))).check()
        self.show(stage)
        self.forget()
        self.file, self.saved, self.run = name, stage.sha256, None
        self.notice = f"{name} 불러옴   /   {self.saved[:12]}"

    def save(self, name=""):
        """An empty name takes the next free number. Never overwrites a file not opened here."""
        if not name:
            used = set(self.files())
            name = next(n for n in (f"scene_{i:03d}" for i in range(1, 1000)) if n not in used)
        if not NAME.fullmatch(name):
            raise ValueError("이름은 영문, 숫자, _, - 만 쓸 수 있어요")
        if name != self.file and name in self.files():
            raise ValueError("같은 이름의 장면이 있어요")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.saved = save(self.spec, self.folder / (name + ".json"))
        self.file, self.listing = name, self.files()
        self.notice = f"{name} 저장   /   {self.saved[:12]}"

    # Physics preview -------------------------------------------------------------

    def drop_in(self, fall, drive=None):
        """Show gravity on a copy. The stage, history and file stay as they are."""
        self.fall, self.drive, self.run = fall, drive, None
        self.fresh(fall)
        self.state, self.paused = FALL, False
        self.notice = ("정책 시작 전에 물체를 떨어뜨려요   /   R 취소" if drive
                       else "물리 재생   /   로봇은 시작 자세로 멈춰 있어요")

    def follow(self, ticks):
        """Move the preview by simulation ticks. Its end never depends on their size."""
        if self.state != FALL or self.fall.done:
            return
        fall = self.fall
        fall.advance(ticks)
        if not fall.done:
            return
        if self.drive and not fall.problem:
            drive, self.fall, self.drive = self.drive, None, None
            self.start(drive)
            return
        self.paused = True
        if fall.problem:
            if self.drive:
                self.stop()
            self.notice = fall.problem + "   /   원래 배치는 그대로예요"
        else:
            self.notice = f"{fall.tick / 1000:.2f}초 만에 멈춤   /   이 자세로 배치하거나 원래대로 돌아가세요"

    def keepable(self):
        return self.state == FALL and not self.drive and self.fall.done and not self.fall.problem

    def keep(self):
        """The resting poses become the layout, as one edit that can be undone."""
        fall = self.fall
        if not self.keepable():
            raise ValueError(fall.problem or "아직 움직이고 있어요")
        spec = fall.result()
        self.edit(lambda new: new.update(instances=spec["instances"]), f"안착 완료   /   {fall.tick} ms 만에 정지")
        self.fall, self.state = None, EDIT

    # Runs -----------------------------------------------------------------------

    def choose(self, key):
        """Pick who moves the arm. The previous policy leaves the GPU before another loads."""
        if not (self.editable() or self.finished()):
            raise ValueError("실행 중에는 조종을 바꿀 수 없어요. R로 정지하세요")
        if key != SCRIPT and key not in self.models:
            raise ValueError("등록되지 않은 모델이에요")
        if key == self.controller:
            return
        self.release()
        self.controller = key
        self.compare()
        again = "다시 실행" if self.finished() else "실행"
        self.notice = f"조종   {self.label()}   /   {again}하면 같은 배치에서 시작해요"

    def release(self):
        """Give back the policy, its GPU memory and the lease. Safe to repeat."""
        policy, self.policy, self.loaded = self.policy, None, None
        try:
            if policy:
                policy.unload()
        finally:
            if self.claimed:
                self.claimed = False
                self.claim(False)

    def abandon(self):
        """Wait for a policy that is still loading and keep nothing of its episode."""
        if self.pending and self.pending[0] == "load":
            future, self.pending = self.pending[1], None
            try:
                drive = future.result()
            except Exception:  # noqa: BLE001 - a failed load has already cleaned up
                return
            self.policy = drive.policy
            drive.close()

    def request_run(self, record):
        if not self.spec["task"]:
            raise ValueError("먼저 작업 대상을 고르세요")
        package = self.package()
        if problem := self.refusal():
            raise ValueError("실행 불가: " + problem)
        if package and record:
            raise ValueError("기록은 스크립트로만 할 수 있어요. 조종을 스크립트로 바꾸세요")
        if package:
            try:
                self.claim(True)
            except RuntimeError as error:
                raise ValueError("GPU를 쓸 수 없어요: " + str(error)) from error
            self.claimed = True
        self.cancelled = False
        self.record_next = record
        self.started = perf_counter()
        self.timing = {k: v for k, v in self.timing.items() if k in ("edit_ms", "settle_ms")}
        if package:
            self.notice = f"시작 자세를 확인하고 모델을 준비하고 있어요   /   {self.label()}"
            self.pending = ("load", self.pool.submit(
                bench_policy.Drive, package, deepcopy(self.spec), self.revision + 1, self.policy))
            return
        self.notice = "전체 경로와 충돌을 확인하고 있어요"
        row = self.picked()
        self.pending = ("check", self.pool.submit(plan, deepcopy(self.spec), row and row["grip"])
                        if row or self.stage.fallen else self.pool.submit(check_task, deepcopy(self.spec)))

    def poll(self):
        """Collect finished background work. Called between committed frames only."""
        self.look()
        self.weigh()
        if not self.pending or not self.pending[1].done():
            return
        kind, future = self.pending
        self.pending = None
        try:
            result = future.result()
            if kind == "load":
                self.timing["load_ms"] = (perf_counter() - self.started) * 1000
                self.policy, self.loaded = result.policy, self.package()
                if self.cancelled:
                    result.close()
                    self.notice = "실행을 취소했어요"
                elif result.env.preroll:
                    self.drop_in(Fall(self.spec), result)
                else:
                    self.start(result)
            elif kind == "check":
                self.timing["check_ms"] = (perf_counter() - self.started) * 1000
                if self.cancelled:
                    self.notice = "실행을 취소했어요"
                elif self.record_next:
                    self.start_recording()
                else:
                    self.start()
            else:
                self.recorded(result)
        except InterruptedError:
            self.stop()
            self.notice = "기록을 취소했어요"
        except Exception as error:  # noqa: BLE001 - the window outlives any failed run
            print("Workbench run failed", repr(error), flush=True)
            if self.state != EDIT or self.drive:
                self.stop()
            self.release()
            self.notice = "실행 불가: " + explain(error)[:90]

    def weigh(self):
        """A slice per frame. A run shows one frame every 50 ms, so the picture never waits for it."""
        if not self.trace or not self.trace.weigh(0.01) or self.state != RUN or not self.env or self.env.done:
            return
        now = self.trace.balance()
        if "hold" not in now and now["before"]["support"] < 1:
            self.notice = (f"주의   /   지금 접점으로는 무게의 {times(now['before'])}까지만 버텨요."
                           " 들면 돌거나 놓칠 수 있어요")

    def taken(self):
        """The grip of the next script run, as PickEnv wants it. A placed one gets its number."""
        row = self.picked()
        if self.choice == OWN and row["grip"] not in self.tried:
            self.tried.append(row["grip"])
        return row["grip"] if row else self.stage.fallen

    def start(self, drive=None):
        from sdk.demonstrate import Expert
        from sdk.pick import PickEnv

        start = perf_counter()
        if drive:
            env = drive.env
            self.expert = self.drive = drive
        else:
            env = PickEnv(scene=self.spec, regrasp=self.taken())
            env.reset(seed=0)
            self.timing["compile_ms"] = (perf_counter() - start) * 1000
            env.task.keep_contacts = False
            self.expert = Expert(env)
            self.trace = env.watch = GripTrace(env.r, self.expert.plan)
            self.trace.title = self.label()
        self.timing["start_ms"] = (perf_counter() - start) * 1000
        self.env = env
        self.compare()
        world = env.r.cfg["world"]
        self.motion = sha256()
        self.run = {
            "scene_sha256": world["scene_sha256"], "mjcf_sha256": world["mjcf_sha256"],
            "initial_sha256": sha256(env.r.data.qpos.tobytes()).hexdigest(),
            "reason": "", "report": None, "motion_sha256": "", "steps": 0,
        }
        self.fresh(env.r)
        env.r.cfg["scene_revision"] = self.revision
        self.state, self.paused = RUN, False
        self.notice = f"{self.label()} 실행 중   /   Space 일시정지   ·   R 정지하고 편집"
        self.log("start")

    def log(self, event, cfg=None):
        now = self.current or {}
        cfg = self.env.r.cfg if self.env else cfg
        extra = dict(domain=now["status"], differences=now["differences"]) if now else {}
        begun = cfg["world"].get("start") if cfg else None
        extra.update(
            ood=self.ood(), start="standing" if not begun else ("fallen" if begun["fallen"] else "raised"),
            script_refusal=self.stage.problem or None, layout_sha256=self.stage.sha256,
            preroll_ticks=self.env.preroll if self.env else 0, grip=used(cfg) if cfg else None,
            settling=self.trace.summary() if event in ("end", "recorded") and self.trace and not self.drive else None,
        )
        log_run(event=event, controller=self.controller, episode=self.uid, asset_mismatch=now.get("asset"),
                **extra, file=self.file, timing_ms=self.timing, **{k: v for k, v in self.run.items() if v is not None})

    def advance(self, _n=1):
        """One 20 Hz boundary, the same calls a Python loop makes."""
        if self.state == FALL:
            self.follow(50)
            return
        if self.env is None or self.env.done:
            return
        try:
            obs, *_, info = self.env.step(self.expert()[1])
            if self.drive:
                self.drive.obs = obs
        except (ValueError, ArithmeticError, RuntimeError, OSError, EOFError) as error:
            self.paused = True
            if self.drive:
                self.drive.close()
            self.run["reason"] = "error"
            self.notice = "실행 오류: " + str(error)[:90]
            self.score("오류")
            self.log("error")
            return
        self.motion.update(bytes.fromhex(self.env.task.trace.hexdigest()))
        self.run.update(report=self.env.task.report(), reason=info["reason"],
                        steps=self.run["steps"] + 1, motion_sha256=self.motion.hexdigest())
        if self.env.done:
            self.paused = True
            if self.drive:
                self.drive.blind()
            won = info["reason"] == "placed"
            self.score("성공" if won else "실패 " + info["reason"])
            self.notice = (self.label() + "   " + ("배치 성공" if won else "배치 실패   " + info["reason"])
                           + "   /   조종을 바꿔 다시 실행   ·   R 편집")
            if self.trace:
                self.trace.weigh()  # normally long known
            self.log("end")

    def score(self, text):
        self.results.pop(self.label(), None)
        self.results[self.label()] = f"{text}   {self.r.tick / 1000:.2f} s"

    def start_recording(self):
        view = self.camera
        player = Playback(self.stage)
        spec, regrasp = deepcopy(self.spec), self.taken()
        self.trace, seen = None, []
        self.timing.pop("compile_ms", None)
        self.fresh(player)
        self.state, self.paused, self.run = RUN, True, None
        self.notice = f"기록 중   /   {'손목' if view == 'wrist' else '고정'} 카메라 RGB · 깊이 · ID"

        def watch(env):
            if self.cancelled:
                raise InterruptedError("discarded")
            if not seen:
                seen.append(GripTrace(env.r, list(trajectory(env.r))))
                env.watch = seen[0]
            player.frame = {c: env.r.observe(c) for c in ("preview", "wrist")}

        def work():
            from sdk.episodes import record

            path = record(self.episodes, scene=spec, regrasp=regrasp, camera=view, watch=watch)
            seen[0].weigh()
            return path, seen[0]

        self.pending = ("record", self.pool.submit(work))

    def recorded(self, result):
        import json

        path, trace = result
        meta = json.loads((path / "episode.json").read_bytes())
        self.run = {"reason": meta["reason"], "report": meta["outcome"], "path": path.as_posix(),
                    "scene_sha256": meta["scene"]["world"]["scene_sha256"], "steps": meta["steps"]}
        self.show(self.stage)
        self.state, self.trace = EDIT, trace
        trace.title = self.label()
        self.notice = f"기록 완료   {meta['reason']}   /   {path.parent.name[:12]}"
        if meta["reason"] != "placed":
            self.notice += "   /   실패한 시도라 학습용 내보내기에서는 빠져요"
        self.log("recorded", meta["scene"])

    def stop(self):
        """Back to the layout before the run. A finished pose never becomes a layout."""
        if self.drive:
            self.drive.close()
        elif self.env:
            self.env.close()
        self.env = self.expert = self.drive = self.fall = None
        self.state, self.paused = EDIT, True
        self.show(self.stage)
        self.notice = "편집 상태   /   실행 전 배치"

    def suspend(self):
        """Another room opens. A script run waits here, a policy run ends and frees the GPU."""
        self.paused = True
        self.abandon()
        if self.drive or self.fall:
            self.stop()
        self.release()

    def close(self):
        self.cancelled = True
        self.abandon()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.scout.shutdown(wait=True, cancel_futures=True)
        if self.drive:
            self.drive.close()
        elif self.env:
            self.env.close()
        self.release()


EDITS = {
    "add": Workbench.add, "delete": Workbench.delete, "select": Workbench.select,
    "move": Workbench.move, "turn": Workbench.turn, "lift": Workbench.lift,
    "target": Workbench.target, "grasp": Workbench.next_grasp, "settle": Workbench.drop,
    "place": Workbench.place, "spin": Workbench.spin, "field": Workbench.field,
    "grip": Workbench.pick_grip, "strike": Workbench.strike, "adjust": Workbench.adjust, "undo": Workbench.undo, "redo": Workbench.redo,
    "new": Workbench.new, "open": Workbench.open, "save": Workbench.save,
}
