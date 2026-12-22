"""Studio robot desk. A scene edit always starts a new, paused MuJoCo episode."""

import json
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from importlib.util import find_spec
from math import atan2, hypot

import numpy as np

from core.ipc import ROOT
from core.transforms import godot_to_world, world_to_godot
from experiments.d2 import INIT, MODES
from experiments.state_bc import RUNS
from physics.omx import target
from physics.scene_compile import compile_scene
from physics.scene_spec import canonical
from robot_mode import Panel
from sdk.domain_diff import Domain, describe
from sdk.layout import Reset, place_block
from sdk.manipulator import Manipulator
from sdk.paired_camera import paired_camera, ring_radii, ring_scene
from sdk.policy_package import Package, Registry
from sdk.reinforcement import DUAL, patch_for, protocol, stored_scores
from sdk.robot_episode import camera_request
from sdk.scene_task import log_run, validate_path

OUT = ROOT / "outputs"
BASE, E2 = OUT / "P1E", OUT / "P1E2"
PROFILE = Reset(radius_delta_m=0.02, yaw_delta_rad=0.15, independent=True)


@dataclass(frozen=True)
class Model:
    family: str
    name: str
    init: int = 0

    @property
    def key(self):
        return f"{self.family}/{self.name}/{self.init}"

    @property
    def gt(self):
        if self.family == "D":
            return RUNS[self.name][1] != "state_only"
        if self.family in ("D2", "D3"):
            return not self.name.startswith(("E1", "F"))
        return self.family == "State"

    def load(self, env):
        name, seed = self.name, self.init
        if self.family in ("Vision", "State"):
            import torch

            torch.set_num_threads(1)
        if self.family == "Vision":
            from experiments.e2_control import Live

            return Live(BASE, E2, name, seed)
        if self.family == "State":
            from experiments.act_state import Control, load
            from sdk.episode_io import checksum

            tcp = name == "tcp"
            path = (E2 if tcp else BASE / "models") / f"{name}-{seed}.pt"
            if (
                checksum(path)
                != json.loads(path.with_suffix(".json").read_bytes())["sha256"]
            ):
                raise ValueError("State ACT checkpoint mismatch")
            net = load(path, "cpu", "TE", tcp=tcp)
            if tcp:
                from experiments.e2_state import Relative

                return Relative(env, *net)
            return Control(*net)
        if self.family == "D":
            from experiments.state_bc import Policy
            from sdk.episode_io import checksum

            path = OUT / "P1D/policies" / f"{name}.npz"
            if (
                checksum(path)
                != json.loads((OUT / "P1D/test/freeze.json").read_bytes())["policies"][
                    name
                ]
            ):
                raise ValueError("BC checkpoint mismatch")
            return Policy(path, name)
        from experiments.d2 import Controller
        from experiments.d2 import Model as Network

        if self.family == "D2":
            model = Network(OUT / "P1D2/policies" / f"{name}-{seed}.npz", name, seed)
            return Controller(model, MODES[name][0])
        from experiments.d3 import get_model

        model = get_model(OUT / "P1D3", name, seed)
        return Controller(model, "1" if name.startswith(("N", "F", "M")) else "24")


def catalog():
    """Only known experiment IDs, never paths supplied by clients."""
    if not find_spec("gymnasium"):
        return
    if find_spec("torch") and find_spec("lerobot"):
        for view, label in [
            ("dual", "두 카메라"),
            ("wrist", "손목"),
            ("fixed", "고정"),
        ]:
            for seed in INIT:
                folder = (
                    BASE / "vision"
                    if (view, seed) == ("dual", 17)
                    else E2 / f"{view}-{seed}"
                )
                if all(
                    p.is_file()
                    for p in (
                        folder / "model.pt",
                        folder / "model.json",
                        BASE / "vision/model.json",
                        BASE / "profile.json",
                    )
                ):
                    yield (
                        Model("Vision", view, seed),
                        "Vision ACT",
                        f"{label}   ·   {seed}",
                    )
        for run in ("hold150", "tcp", "hold300", "hold40", "mask40"):
            for seed in INIT:
                path = (E2 if run == "tcp" else BASE / "models") / f"{run}-{seed}.pt"
                if path.is_file() and path.with_suffix(".json").is_file():
                    yield Model("State", run, seed), "State ACT", f"{run}   ·   {seed}"
    for run in RUNS:
        if (OUT / "P1D/policies" / f"{run}.npz").is_file() and (
            OUT / "P1D/test/freeze.json"
        ).is_file():
            yield Model("D", run), "BC   /   P1-D", run
    for family, runs in (
        ("D2", MODES),
        (
            "D3",
            (
                "C24",
                "Budget",
                "Large",
                "SiLU",
                "M",
                "F0",
                "F1",
                "F2",
                "F3",
                "N0",
                "N1",
                "N2",
                "N3",
            ),
        ),
    ):
        for run in runs:
            for seed in INIT:
                if (OUT / f"P1{family}/policies" / f"{run}-{seed}.npz").is_file():
                    yield (
                        Model(family, run, seed),
                        "BC   /   P1-" + family,
                        f"{run}   ·   {seed}",
                    )


def origin(p):
    return target(dict(p, radius_m=0), False, 0)


def point(xyz):
    return world_to_godot(xyz).tolist()


def workspace(r):
    # Conservative forward segment. Reject chords cutting through the inner
    # singular region. A complete, sampled trajectory is checked on release.
    center = origin(r.p)
    mat = next(x for x in r.cfg["objects"] if x["id"] == "target_12")
    half = np.array(mat["size_m"][:2]) / 2 - ring_radii(r)[1]
    offset = np.array(mat["position_m"][:2]) - center[:2]
    max_r = min(offset[0] + half[0], half[1] - abs(offset[1]))
    feasible = []
    for i in range(1, int(max_r * 1000) + 1):
        try:
            for height in (0.02, 0.02 + r.p["lift_m"]):
                r.ik(center + [i / 1000, 0, height])
        except ValueError:
            continue
        feasible.append(i)
    if not feasible or len(feasible) != feasible[-1] - feasible[0] + 1:
        raise ValueError("unsupported arm workspace")
    inner = max(feasible[0] / 1000, offset[0] - half[0])
    return inner, feasible[-1] / 1000


def actual_conditions(robot):
    # Any registered payload. Incomparable conditions become a status, not an exception.
    return describe(robot)


def placement(r, bounds):
    p = r.p
    o = origin(p)
    low, high = bounds
    block = np.array(r.obj["position_m"])
    goal = target(p, True, 0.00025)
    inner, outer = ring_radii(r)
    clearance = inner - 0.0015 + outer
    if np.linalg.norm((goal - block)[:2]) < clearance:
        raise ValueError("block overlaps goal")
    for x, y in [(pos - o)[:2] for pos in (block, goal)]:
        if not (x >= low and hypot(x, y) <= high):
            raise ValueError("outside workspace")
    ticks = validate_path(r)
    return {
        "center": point(o),
        "block": point(block),
        "goal": point(goal),
        "near": low,
        "far": high,
        "clearance": float(clearance),
        "ring": float(ring_radii(r)[1]),
        "size": r.obj["size_m"],
        "trained": None,  # Legacy field. Only the selected policy can declare a range.
        "checked_ticks": ticks,
    }


@dataclass
class Layout:
    cfg: dict
    seed: int
    edited: bool = False

    @classmethod
    def draw(cls, seed):
        return cls(PROFILE.sample(np.random.default_rng(seed)), seed)

    def sample(self, _rng):
        return deepcopy(self.cfg)

    def robot(self):
        return Manipulator(self.cfg)

    def env(self, gt):
        from sdk.pick import PickEnv

        return PickEnv(profile=self, privileged=gt)

    def next(self):
        return Layout.draw(5300 + (self.seed - 5300 + 1) % 50)

    def move(self, kind, pos):
        xyz = np.asarray(pos, dtype=float)
        if (
            kind not in ("block", "goal")
            or xyz.shape != (3,)
            or not np.isfinite(xyz).all()
        ):
            raise ValueError("invalid edit")
        cfg = deepcopy(self.cfg)
        p = cfg["omx"]
        x, y, _ = godot_to_world(xyz) - origin(p)
        if kind == "block":
            p.update(radius_m=hypot(x, y), yaw_rad=-atan2(y, x))
            place_block(cfg)
        else:
            p.update(goal_radius_m=hypot(x, y), goal_yaw_rad=atan2(y, x))
        return Layout(cfg, self.seed, True)


class SceneLayout:
    """One saved worldlab.scene/1 file on the robot desk. Same compiler as PickEnv(scene=...)."""

    def __init__(self, spec, edited=False):
        self.spec, self.seed, self.edited = canonical(spec), 0, edited
        if self.spec["task"] is None:
            raise ValueError("choose a task target first")
        self.cfg = compile_scene(self.spec).cfg

    def robot(self):
        return Manipulator(compiled=compile_scene(self.spec))

    def env(self, gt):
        from sdk.pick import PickEnv

        return PickEnv(scene=self.spec, privileged=gt)

    def next(self):
        return self  # a saved layout has no random successor

    def move(self, kind, pos):
        """Slide the target or its goal on the bench. Height and orientation stay."""
        xyz = np.asarray(pos, dtype=float)
        if kind not in ("block", "goal") or xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("invalid edit")
        spec = deepcopy(self.spec)
        task = spec["task"]
        row = next(r for r in spec["instances"] if r["id"] == task["target"])
        pose = row["root_pose"] if kind == "block" else task["goal_pose"]
        pose["position_m"][:2] = godot_to_world(xyz)[:2].tolist()
        return SceneLayout(spec, True)


def package_options():
    if not all(
        find_spec(mod) for mod in ("gymnasium", "torch", "lerobot", "safetensors")
    ):
        return
    registry = Registry()
    for package in sorted(
        registry.scan().values(),
        key=lambda item: tuple(map(int, item.path.name.split("."))),
        reverse=True,
    ):
        slug = package.path.parent.name
        if (
            slug[:3] in ("m0-", "m1-", "m2-")
            and package.path.parents[3].name == "experiments"
        ):
            yield (package, "보강 실험", slug[:2].upper() + "  ·  " + slug[3:11])
            continue
        yield (
            package,
            "검증용 ACT"
            if package.path.parent.name.startswith("smoke-")
            else "패키지 ACT",
            package.path.parent.name[6:14] + "  ·  40 steps"
            if package.path.parent.name.startswith("smoke-")
            else f"{package.view}  ·  {package.init}  v{package.path.name}",
        )
    for path, reason in registry.errors.items():
        print("Package rejected", path, reason, flush=True)


class RobotLab(Panel):
    def __init__(self, layout=None, model=None, previous=None, *, checked=None):
        self.layout = layout or Layout.draw(5300)
        self.model = model
        self.job_ui = {}
        self.patch = None
        self.failure = None
        self.scores = stored_scores(model)
        self.patch_ok = False
        self.options = (
            previous.options if previous else [*catalog(), *package_options()]
        )
        self.env = self.read = self.policy = None
        self.worker = ExitStack()
        if model:
            self.env = self.layout.env(model.gt)
            self.obs, _ = self.env.reset(seed=self.layout.seed)
            self.env.task.keep_contacts = False
            robot = self.env.r
        else:
            robot = self.layout.robot()
        super().__init__(robot)
        self.camera = previous.camera if previous else "wrist"  # sensor inset
        self.main_camera = previous.main_camera if previous else "preview"
        if previous:
            robot.revision = previous.r.revision + 1
            robot.cfg["scene_revision"] = robot.revision
        same = previous and previous.r.obj["size_m"] == robot.obj["size_m"]
        self.bounds = previous.bounds if same else workspace(robot)
        if previous and self.layout is previous.layout:
            self.area = previous.area
        elif checked is not None:
            self.area = checked
        else:
            self.area = placement(robot, self.bounds)
        goal = target(robot.p, True, robot.grasp.rest_z)
        self.scene = ring_scene(robot, goal)
        self.domain = Domain()
        self.conditions = actual_conditions(robot)
        self.profile_id = camera_request(self.scene, self.uid, "preview")["tag"][
            "render_profile_id"
        ]
        if previous and "lighting" in previous.conditions:
            self.conditions["lighting"] = previous.conditions["lighting"]
        self.path_status = "valid"
        self.preview = None
        if model:
            self.uid = self.env.uid
            self.phase = model.family + " / " + model.name
            if isinstance(model, Package):
                if previous and previous.model == model and previous.policy is not None:
                    self.policy = previous.policy
                    self.policy.reset()
                    previous.policy = (
                        None  # Transfer ownership only after successful validation.
                    )
                else:
                    self.policy = model.load()
                self.domain = self.policy.domain
            elif (
                model.family == "Vision"
                and previous
                and previous.model == model
                and previous.policy is not None
            ):
                self.policy = previous.policy
            else:
                self.policy = model.load(self.env)
            if model.family == "Vision" and not isinstance(model, Package):
                self.policy.reset("te01")
        self.result = ""
        self.notice = "Space   Run    /    N   Step    /    R   Reset"
        self.current = self.inspect()
        self.meta = dict(
            regions=self.domain.regions,
            **self.area,
            seed=self.layout.seed,
            edited=self.layout.edited,
            choices=[[m.key, f, label] for m, f, label in self.options],
            active=model.key if model else "",
            gt=bool(model and model.gt),
            vision=bool(model and model.family == "Vision"),
        )

    def inspect(self, kind=None, pos=None):
        def local(role):
            x, _, z = pos if role == kind else self.area[role]
            cx, _, cz = self.area["center"]
            return (cz - z, cx - x)

        return self.domain.inspect(local("block"), local("goal"), self.conditions)

    def preview_edit(self, cmd):
        _, seq, kind, pos = cmd
        if self.editable() and kind in ("block", "goal"):
            self.preview = {"seq": seq, "diff": self.inspect(kind, pos)}

    def lighting(self, energy, color):
        self.conditions["lighting"] = {
            "profile": self.profile_id,
            "sun": energy,
            "color": color,
        }
        self.current = self.inspect()

    def offer_patch(self):
        p = self.layout.cfg["omx"]
        return bool(
            self.model
            and isinstance(self.layout, Layout)  # the first loop samples P1-E layouts only
            and self.model.key == DUAL
            and self.result not in ("", "error", "placed")
            and 0.09 < p["radius_m"] < 0.23
            and 0 < p["yaw_rad"] < 1.3
            and 0.185 <= p["goal_radius_m"] <= 0.225
            and 0.19 <= p["goal_yaw_rad"] <= 0.49
            and self.current["differences"] == ["block"]
            and not self.current["missing"]
        )

    def adjust_patch(self, width, angle):
        if self.failure is None:
            raise ValueError("no recorded failure")
        self.patch = replace(
            patch_for(self.layout), half_width_m=width, half_angle_rad=angle
        )
        try:
            protocol(self.patch, self.failure, check_layouts=False, bounds=self.bounds)
            self.patch_ok = True
        except ValueError:
            self.patch_ok = False

    def patch_options(self):
        if (
            not self.patch_ok
            or not self.patch
            or self.failure is None
            or not self.editable()
        ):
            raise ValueError("invalid failure or patch")
        return {"discovery": self.failure, "patch": asdict(self.patch)}

    def hud(self, key=""):
        return dict(
            super().hud(key),
            lab=dict(
                self.meta,
                episode=self.uid,
                main_camera=self.main_camera,
                inset_camera=self.camera,
                views={
                    name: self.r.camera_pose(name).godot(engine_camera=True)
                    for name in ("preview", "wrist")
                },
                job=self.job_ui,
                offer=self.offer_patch(),
                phases=[
                    bool(self.env.task.grasped),
                    bool(self.env.task.verified),
                    bool(self.env.task.arrived),
                ]
                if self.env
                else [],
                patch=self.patch.sector() if self.patch else None,
                patch_ok=self.patch_ok,
                scores=self.scores,
                editable=not self.job_ui.get("busy")
                and self.editable()
                and self.path_status != "checking",
                result=self.result,
                domain=self.current,
                preview=self.preview,
                path_status=self.path_status,
            ),
        )

    def editable(self):
        return (
            self.paused and self.r.tick == 0 and self.plan is None and not self.result
        )

    def suspend(self):
        self.paused = True
        self.worker.close()
        self.read = None

    def close(self):
        self.suspend()
        if self.env:
            self.env.close()
        if isinstance(self.model, Package) and self.policy is not None:
            self.policy.unload()

    def release_for_job(self):
        import gc
        import sys

        import psutil

        pid = self.read.engine_pid() if self.read else None
        renderer = psutil.Process(pid) if pid and psutil.pid_exists(pid) else None
        self.close()
        if (
            isinstance(self.model, Package)
            and self.policy
            and self.policy.runtime is not None
        ):
            raise RuntimeError("ACT unload incomplete")
        self.policy = None
        gc.collect()
        if renderer and renderer.is_running():
            renderer.wait(timeout=5)
        cuda = sys.modules.get("torch")
        memory = {}
        if cuda and cuda.cuda.is_initialized():
            cuda.cuda.synchronize()
            cuda.cuda.empty_cache()
            memory = {
                "allocated": cuda.cuda.memory_allocated(),
                "reserved": cuda.cuda.memory_reserved(),
            }
        return dict(
            renderer_pid=pid,
            renderer_closed=not renderer or not renderer.is_running(),
            policy_unloaded=self.policy is None,
            **memory,
        )

    def rebuild(self, cmd):
        model, layout = self.model, self.layout
        if cmd == "shuffle" or (model and cmd == "pick"):
            layout = layout.next()
        elif isinstance(cmd, list) and len(cmd) == 2 and cmd[0] == "model":
            choices = {m.key: m for m, _, _ in self.options}
            if cmd[1] and cmd[1] not in choices:
                raise ValueError("unknown policy")
            model = choices.get(cmd[1])
        elif (
            isinstance(cmd, list)
            and len(cmd) == 3
            and cmd[0] == "move"
            and self.editable()
        ):
            layout = layout.move(*cmd[1:])
        elif cmd != "reset":
            raise ValueError("invalid robot edit")
        return RobotLab(layout, model, self)

    def command(self, cmd):
        if cmd in ("camera", "main_view", "inset_view"):

            def other(name):
                return "wrist" if name == "preview" else "preview"

            if cmd == "inset_view":
                self.camera = other(self.camera)
            elif cmd == "camera" and self.camera != self.main_camera:
                self.camera, self.main_camera = self.main_camera, self.camera
            else:
                self.main_camera = other(self.main_camera)
            return
        if not self.model or (cmd in ("step", "pause") and not self.env.done):
            super().command(cmd)

    def advance(self, n):
        if not self.model:
            return super().advance(n)
        try:
            self.policy_step()
        except (RuntimeError, OSError, ValueError) as error:
            print("Policy aborted", repr(error), flush=True)
            self.env.close()
            self.suspend()
            self.result = "error"
            self.log("error", reason=str(error)[:200])
            self.notice = "Policy error    /    R   Reset    /    " + str(error)[:80]

    def log(self, event, **row):
        """Saved scenes only. A forced run on another asset stays visible afterwards."""
        world = self.r.cfg.get("world")
        if world:
            log_run(
                event=event,
                controller=self.model.key,
                episode=self.uid,
                scene_sha256=world["scene_sha256"],
                asset_mismatch=self.current.get("asset"),
                domain=self.current["status"],
                differences=self.current["differences"],
                tick=self.r.tick,
                **row,
            )

    def policy_step(self):
        if self.env.done:
            return
        env = self.env
        if self.r.tick == 0:
            self.log("start")
        vision = self.model.family == "Vision"
        if vision and not self.read:
            self.read = self.worker.enter_context(
                paired_camera(
                    env,
                    wrist_only=isinstance(self.model, Package)
                    and self.model.view == "wrist",
                )
            )
        if isinstance(self.model, Package):
            cmd = self.policy.predict(self.obs, self.read() if vision else None)
        elif vision:
            cmd = self.policy(self.obs["state"], self.read())
        else:
            cmd = self.policy(self.obs)
        self.obs, _, _, _, info = env.step(
            cmd.clip(env.action_space.low, env.action_space.high)
        )
        self.notice = "Policy    /    20 Hz simulation"
        if env.done:
            self.result = info["reason"]
            self.log("end", **{k: v for k, v in info.items() if k != "tick"})
            self.suspend()
            self.notice = (
                info["reason"].upper() + "     /     R   Retry      P   Next layout"
            )
