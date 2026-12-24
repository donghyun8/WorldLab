"""Registered policies on the integrated bench. Same packages, cameras and checks as the robot desk."""

import json
from contextlib import ExitStack

import numpy as np

from physics.omx import target
from robot_lab import actual_conditions, origin, package_options
from sdk.domain_diff import Domain
from sdk.paired_camera import paired_camera
from sdk.policy_package import COVERAGE
from sdk.robot_episode import camera_request
from sdk.scene_task import check_task


def library():
    """Everything the model registry accepts right now. No model is named in the bench."""
    return {p.key: (p, f"{label}   {group}" + ("   ·   GT" if p.gt else ""))
            for p, group, label in package_options() or ()}


def envelope(package):
    """Training range for display. Loading verifies the whole package again."""
    def read(name):
        file = package.path / name
        return json.loads(file.read_bytes()) if file.is_file() else {}

    return Domain(read("training_envelope.json").get("regions", ()), read(COVERAGE).get("samples", ()))


def inspect(domain, robot, scene, light=None):
    """The robot desk's comparison: any payload gets a status, never an exception."""
    now = actual_conditions(robot)
    if light:
        profile = camera_request(scene, "0" * 32, "preview")["tag"]["render_profile_id"]
        now["lighting"] = {"profile": profile, "sun": light[0], "color": light[1]}
    center = origin(robot.p)[:2]
    block = np.array(robot.obj["position_m"])[:2] - center
    goal = target(robot.p, True, 0.00025)[:2] - center
    return domain.inspect(block.tolist(), goal.tolist(), now)


class Drive:
    """One policy episode on a freshly compiled layout. Called like the scripted Expert."""

    def __init__(self, package, spec, revision, policy=None):
        from sdk.pick import PickEnv

        self.sensor, self.read, self.env, self.policy = ExitStack(), None, None, policy
        try:
            if policy is None:
                self.policy = package.load()
            self.policy.reset()
            self.env = env = PickEnv(scene=spec, privileged=package.gt)
            self.obs, _ = env.reset(seed=0)
            env.task.keep_contacts = False
            # The render worker accepts one scene revision, so it is fixed before the worker opens.
            env.r.revision = env.r.cfg["scene_revision"] = revision
            if package.family == "Vision":
                self.read = self.sensor.enter_context(
                    paired_camera(env, wrist_only=package.view == "wrist"))
        except BaseException:
            self.close()
            if self.policy is not None:
                self.policy.unload()
            raise

    def __call__(self):
        action = self.policy.predict(self.obs, self.read() if self.read else None)
        space = self.env.action_space
        return None, action.clip(space.low, space.high), "policy"

    def blind(self):
        """The render worker lives for one episode only."""
        self.read = None
        self.sensor.close()

    def close(self):
        try:
            self.blind()
        finally:
            if self.env:
                self.env.close()


def prepare(spec, package, revision, policy=None):
    check_task(spec)
    return Drive(package, spec, revision, policy)
