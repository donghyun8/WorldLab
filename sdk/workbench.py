"""Integrated bench. Edits never step physics. Every run recompiles the saved form.

EDIT_PAUSED owns a draft spec and a pose-only view of it. SIM_RUNNING owns one PickEnv
opened from that spec, exactly as a Python user would open the saved file.
"""

import re
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from math import atan2, cos, hypot, pi, radians, sin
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
from physics.scene_compile import compile_scene, policy
from physics.scene_spec import MAX_OBJECTS, ROBOT, SCHEMA, WORKSPACE, canonical, fingerprint, load, order, save
from physics.world import Part, Pose
from robot_mode import Panel
from sdk import bench_policy
from sdk.manipulator import Manipulator, RobotSnapshot, home, pose
from sdk.paired_camera import ring_radii, ring_scene
from sdk.scene_task import check_task, log_run

EDIT, RUN = "EDIT_PAUSED", "SIM_RUNNING"
SCRIPT = "script"
SCENES = ROOT / "workspace/scenes"
EPISODES = ROOT / "workspace/scene_episodes"
NAME = re.compile("[A-Za-z0-9_-]{1,40}")
OVERLAP_M = 0.0005  # deeper contact than this is an overlap, not a resting object
GAP_M = 0.0001  # a new object starts just above the mat
HIGHEST_M = 0.25
SETTLE = {"limit": 2000, "quiet": 200, "speed": 0.005, "spin": 0.05}  # ticks, m/s, rad/s


def blank():
    return canonical({
        "schema": SCHEMA, "workspace": WORKSPACE, "robot": {"profile": ROBOT},
        "contact_policy": policy()[1], "instances": [], "task": None,
    })


@lru_cache(maxsize=1)
def parked():
    """Common start pose of every scene, used while there is no usable target."""
    r = Manipulator()
    q = r.ik(home(dict(r.p, home_radius_m=r.p["radius_m"]), r.grasp))
    return np.r_[q, r.p["open_rad"]]


REASONS = {
    "must be upright": "대상이 기울어져 있어요",
    "must rest on the bench": "대상이 떠 있어요. 안착하세요",
    "unreachable": "팔이 닿지 않아요",
    "singular": "팔이 닿지 않아요",
    "joint limit": "관절 범위를 벗어나요",
    "wrist cannot": "손목이 닿지 않아요",
    "collision during": "경로에서 충돌해요",
}


def explain(error):
    text = str(error)
    return next((v for k, v in REASONS.items() if k in text), text)


def yaw_quat(yaw):
    return [0.0, 0.0, sin(yaw / 2), cos(yaw / 2)]


def turned(quat, yaw):
    """World Z rotation first, then the stored orientation."""
    x, y, z, w = quat
    s, c = sin(yaw / 2), cos(yaw / 2)
    q = np.array([c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z])
    return (q / np.linalg.norm(q)).tolist()


class Stage:
    """One compiled layout, shown at tick zero. Kinematics and contact detection only."""

    tick = 0

    def __init__(self, spec):
        self.spec, self.problem, self.q = canonical(spec), "", parked()
        self.robot = None  # the runnable task at tick zero, for comparisons only
        task = self.spec["task"]
        try:
            built = compile_scene(self.spec)
        except ValueError as error:
            if not task:
                raise
            # A raised or tilted target is a valid draft, only not a runnable task.
            built = compile_scene(dict(self.spec, task=None))
            self.problem = explain(error)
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
        if task and not self.problem:
            try:
                self.robot = Manipulator(compiled=built)
                self.q = self.robot.desired
            except ValueError as error:
                self.problem = explain(error)
        joints = [self.model.body(n).jntadr[0] for n in LINKS[1:]]
        self.data.qpos[self.model.jnt_qposadr[joints]] = np.r_[self.q, -self.q[-1]]
        mj.mj_forward(self.model, self.data)
        mat = next(o for o in self.cfg["objects"]
                   if o["id"] == self.cfg["contact_policy"]["roles"]["WorkSurface"])
        half = np.array(mat["size_m"]) / 2
        self.low = np.array(mat["position_m"]) - half
        self.high = np.array(mat["position_m"]) + half
        self.top = float(self.high[2])

    def owner(self, geom):
        body = self.model.geom_bodyid[geom]
        return self.model.body(body).name if body else self.model.geom(geom).name

    def corners(self, name):
        body = self.data.body(name)
        return body.xpos + np.array(self.objects[name]["vertices_m"]) @ body.xmat.reshape(3, 3).T

    def check_bounds(self):
        for name in self.names:
            v = self.corners(name)
            if (v[:, :2] < self.low[:2]).any() or (v[:, :2] > self.high[:2]).any():
                raise ValueError(f"{name}: 작업대 밖이에요")
            if v[:, 2].min() < self.top - OVERLAP_M:
                raise ValueError(f"{name}: 작업대 아래로 들어가요")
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


def settle(spec):
    """Let everything fall on an isolated state. Poses come back only from a quiet scene."""
    stage = Stage(spec)
    m, d, names = stage.model, stage.data, stage.names
    if not names:
        raise ValueError("작업대가 비어 있어요")
    dofs = np.array([m.joint(n).dofadr[0] + np.arange(6) for n in names])
    arm = m.jnt_dofadr[[m.body(n).jntadr[0] for n in LINKS[1:6]]]
    free = {m.body(n).id for n in names}
    links = {m.body(n).id for n in LINKS}
    quiet = 0
    for tick in range(1, SETTLE["limit"] + 1):
        if tick % 10 == 1:  # same gravity compensated hold as Manipulator.advance
            u = stage.q.copy()
            u[:5] += d.qfrc_bias[arm] / m.actuator_gainprm[:5, 0]
            d.ctrl[:] = np.clip(u, *m.actuator_ctrlrange.T)
        mj.mj_step(m, d)
        for pair in m.geom_bodyid[d.contact.geom]:
            if free.intersection(pair) and links.intersection(pair):
                raise ValueError("떨어지는 물체가 로봇에 닿아요")
        v = d.qvel[dofs]
        still = (np.linalg.norm(v[:, :3], axis=1).max() <= SETTLE["speed"]
                 and np.linalg.norm(v[:, 3:], axis=1).max() <= SETTLE["spin"])
        quiet = quiet + 1 if still else 0
        if quiet >= SETTLE["quiet"]:
            break
    else:
        raise ValueError("2초 안에 멈추지 않았어요")
    if any(d.warning.number):
        raise ValueError("물리 계산 경고가 있어요")
    mj.mj_forward(m, d)
    stage.check_bounds()
    spec = deepcopy(stage.spec)
    for row in spec["instances"]:
        q = np.array(tf.from_mj_quat(d.body(row["id"]).xquat))
        row["root_pose"] = {
            "position_m": d.body(row["id"]).xpos.tolist(),
            "quat_xyzw": (q / np.linalg.norm(q)).tolist(),
        }
    return spec, tick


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
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workbench")
        self.pending = None  # ("check" | "load" | "record", future)
        self.cancelled = False
        self.timing = {}
        self.rebuild = False
        self.stage = None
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
        return "스크립트" if self.controller == SCRIPT else self.models[self.controller][1].split("   ")[0]

    def compare(self):
        """Current layout against the chosen model's training range."""
        package = self.package()
        self.domain = package and bench_policy.envelope(package)
        self.current = None
        if package and self.stage.robot:
            self.current = bench_policy.inspect(self.domain, self.stage.robot, self.stage.scene(), self.light)

    def lighting(self, energy, color):
        self.light = (energy, color)
        self.compare()

    def transferable(self):
        """The layout can go to the robot desk, also straight after a finished run."""
        ready = self.editable() or self.finished()
        return ready and bool(self.spec["task"]) and not self.stage.problem

    def hud(self, key=""):
        spec, task = self.spec, self.spec["task"]
        recording = self.busy and self.pending[0] == "record"
        checking = self.busy and self.pending[0] in ("check", "load")
        step = self.r.tick
        rows = {r["id"]: r for r in spec["instances"]}
        lines = [f"장면    {self.file or '저장 전'}{'  *' if self.dirty() else ''}",
                 f"물체    {len(rows)} / {MAX_OBJECTS}"]
        if task:
            lines.append(f"대상    {task['target']}   {rows[task['target']]['asset']['id']}   ·   {task['grasp']}")
        else:
            lines.append("대상    없음")
        if self.stage.problem:
            lines.append("실행 불가   " + self.stage.problem[:34])
        if self.run and self.run.get("report"):
            row = self.run["report"]
            if not self.run["reason"]:
                lines.append("결과    진행 중")
            lines.append(f"방향 오차  {np.degrees(row['final_yaw_err']):+.1f}°   옆 물체 이동 {row['neighbor_shift_m'] * 1000:.1f} mm")
        for name, result in list(self.results.items())[-3:]:
            lines.append(f"{name}    {result}")
        mode = "REC" if recording else ("CHECKING" if checking else self.state)
        if self.state == RUN and self.paused and not recording:
            mode += "  ·  PAUSED"
        return dict(
            detail="\n".join(lines), state=f"{mode}    /    {step / 1000:.2f} s", message=self.notice,
            view="WRIST" if self.camera == "wrist" else "FIXED", key=key,
            lab=dict(
                bench=True, episode=self.uid, active="", main_camera=self.main_camera,
                inset_camera=self.camera, state=self.state, editable=self.editable(),
                recording=recording, checking=checking,
                runnable=self.editable() and bool(task) and not self.stage.problem,
                transferable=self.transferable(), retry=self.finished(),
                recordable=self.editable() and bool(task) and not self.stage.problem and self.controller == SCRIPT,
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
                         radius=self.stage.radii[n])
                    for n in self.stage.names
                ],
                goal=tf.world_to_godot(task["goal_pose"]["position_m"]).tolist() if task else None,
                ring=self.stage.ring if task else 0.0, table=self.stage.top, full=len(rows) >= MAX_OBJECTS,
            ),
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
        elif name == "pause" and self.state == RUN and not self.busy:
            if not self.env.done:
                self.paused = not self.paused
        elif name == "step" and self.state == RUN and not self.busy:
            if self.paused:
                self.advance()
        elif name == "reset" and self.state == RUN and not self.busy:
            self.stop()
        elif name == "retry" and self.finished():
            self.stop()
            self.request_run(False)
        elif name == "controller":
            self.choose(*args)
        elif name in ("pause", "record") and self.editable():
            self.request_run(name == "record")
        elif name in EDITS:
            if not self.editable():
                raise ValueError("실행 중에는 편집할 수 없어요. R로 정지하세요")
            EDITS[name](self, *args)
        elif name in ("reset", "step", "pause", "record", "retry"):
            pass  # nothing to stop or advance in this state
        else:
            self.notice = "편집: 드래그   /   실행: Space"

    def edit(self, change, notice):
        """Build and check a copy. Only a valid layout replaces the current one."""
        start = perf_counter()
        spec = deepcopy(self.spec)
        change(spec)
        stage = Stage(spec).check()
        self.show(stage)
        self.run = None
        self.timing["edit_ms"] = (perf_counter() - start) * 1000
        self.notice = notice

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
        origin = target(dict(self.stage.p, radius_m=0.0), False, 0)[:2]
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
        return self.row(spec, name)["root_pose"]

    def turn(self, degrees):
        if type(degrees) not in (int, float) or not abs(degrees) <= 180:
            raise ValueError("잘못된 회전이에요")
        name = self.selected

        def change(spec):
            row = self.where(spec, name)
            row["quat_xyzw"] = turned(row["quat_xyzw"], radians(degrees))

        self.edit(change, f"{name}   {degrees:+g}° 회전")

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
        self.file, self.saved, self.run = "", None, None
        self.notice = "새 장면"

    def open(self, name):
        if not isinstance(name, str) or name not in self.files():
            raise ValueError("저장된 장면을 고르세요")
        stage = Stage(load(self.folder / (name + ".json"))).check()
        self.show(stage)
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
        if self.stage.problem:
            raise ValueError("실행 불가: " + self.stage.problem)
        package = self.package()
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
            self.notice = f"경로를 확인하고 모델을 준비하고 있어요   /   {self.label()}"
            self.pending = ("load", self.pool.submit(
                bench_policy.prepare, deepcopy(self.spec), package, self.revision + 1, self.policy))
            return
        self.notice = "전체 경로와 충돌을 확인하고 있어요"
        self.pending = ("check", self.pool.submit(check_task, deepcopy(self.spec)))

    def poll(self):
        """Collect finished background work. Called between committed frames only."""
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
            if self.state == RUN or self.drive:
                self.stop()
            self.release()
            self.notice = "실행 불가: " + explain(error)[:90]

    def start(self, drive=None):
        from sdk.demonstrate import Expert
        from sdk.pick import PickEnv

        start = perf_counter()
        if drive:
            env = drive.env
            self.expert = self.drive = drive
        else:
            env = PickEnv(scene=self.spec)
            env.reset(seed=0)
            self.timing["compile_ms"] = (perf_counter() - start) * 1000
            env.task.keep_contacts = False
            self.expert = Expert(env)
        self.timing["start_ms"] = (perf_counter() - start) * 1000
        self.env = env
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

    def log(self, event):
        now = self.current or {}
        extra = dict(domain=now["status"], differences=now["differences"]) if now else {}
        log_run(event=event, controller=self.controller, episode=self.uid, asset_mismatch=now.get("asset"),
                **extra, file=self.file, timing_ms=self.timing, **{k: v for k, v in self.run.items() if v is not None})

    def advance(self, _n=1):
        """One 20 Hz boundary, the same calls a Python loop makes."""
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
            self.log("end")

    def score(self, text):
        self.results.pop(self.label(), None)
        self.results[self.label()] = f"{text}   {self.r.tick / 1000:.2f} s"

    def start_recording(self):
        view = self.camera
        player = Playback(self.stage)
        spec = deepcopy(self.spec)
        self.timing.pop("compile_ms", None)
        self.fresh(player)
        self.state, self.paused, self.run = RUN, True, None
        self.notice = f"기록 중   /   {'손목' if view == 'wrist' else '고정'} 카메라 RGB · 깊이 · ID"

        def watch(env):
            if self.cancelled:
                raise InterruptedError("discarded")
            player.frame = {c: env.r.observe(c) for c in ("preview", "wrist")}

        def work():
            from sdk.episodes import record

            return record(self.episodes, scene=spec, camera=view, watch=watch)

        self.pending = ("record", self.pool.submit(work))

    def recorded(self, path):
        import json

        meta = json.loads((path / "episode.json").read_bytes())
        self.run = {"reason": meta["reason"], "report": meta["outcome"], "path": path.as_posix(),
                    "scene_sha256": meta["scene"]["world"]["scene_sha256"], "steps": meta["steps"]}
        self.show(self.stage)
        self.state = EDIT
        self.notice = f"기록 완료   {meta['reason']}   /   {path.parent.name[:12]}"
        self.log("recorded")

    def stop(self):
        """Back to the layout before the run. A finished pose never becomes a layout."""
        if self.drive:
            self.drive.close()
        elif self.env:
            self.env.close()
        self.env = self.expert = self.drive = None
        self.state, self.paused = EDIT, True
        self.show(self.stage)
        self.notice = "편집 상태   /   실행 전 배치"

    def suspend(self):
        """Another room opens. A script run waits here, a policy run ends and frees the GPU."""
        self.paused = True
        self.abandon()
        if self.drive:
            self.stop()
        self.release()

    def close(self):
        self.cancelled = True
        self.abandon()
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.drive:
            self.drive.close()
        elif self.env:
            self.env.close()
        self.release()


EDITS = {
    "add": Workbench.add, "delete": Workbench.delete, "select": Workbench.select,
    "move": Workbench.move, "turn": Workbench.turn, "lift": Workbench.lift,
    "target": Workbench.target, "grasp": Workbench.next_grasp, "settle": Workbench.drop,
    "new": Workbench.new, "open": Workbench.open, "save": Workbench.save,
}
