"""Spike A: one free joint per Interactive primitive, fixed world geoms otherwise."""
from dataclasses import dataclass
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from core import transforms as tf


def numbers(values):
    return " ".join(map(str, values))


def mj_size(shape, size):
    if shape == "box":
        return [length / 2 for length in size]
    if shape == "cylinder":
        return [size[0], size[1] / 2]
    if shape == "plane":
        # Collision is infinite. The third component is only the MJ grid spacing.
        return [size[0] / 2, size[1] / 2, 1.]
    return size


def mjcf(scene):
    root = ET.Element("mujoco", model="WorldLab")
    ET.SubElement(root, "option", timestep=str(scene["timestep_ns"] / 1e9),
                  gravity=numbers(scene["gravity_m_s2"]), integrator="Euler")
    if "physics" in scene:
        from physics.materials import configure
        configure(root.find("option"), scene)
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    view = scene["preview"]
    R = tf.preview_rotation(**view)
    ET.SubElement(world, "camera", name="preview", pos=numbers(view["position_m"]),
                  quat=numbers(tf.to_mj_quat(tf.matrix_quat_xyzw(R))))
    if "robot" in scene:
        robot = scene["robot"]
        ET.SubElement(root, "compiler", angle="radian")
        actuators = ET.SubElement(root, "actuator")
        parent = ET.SubElement(world, "body", name=robot["id"], pos=numbers(robot["base_m"]))
        frames = {"base": parent}
        for link in robot["links"]:
            parent = ET.SubElement(parent, "body", name=link["id"], pos=numbers(link["offset"]))
            frames[link["id"]] = parent
            ET.SubElement(parent, "joint", name=link["joint"], type="hinge", axis=numbers(link["axis"]),
                          range=numbers(link["limits"]), armature=str(link["armature"]))
            t = link["torque"]
            ET.SubElement(actuators, "position", name=link["actuator"], joint=link["joint"],
                          kp=str(link["kp"]), kv=str(link["kv"]), ctrlrange=numbers(link["limits"]),
                          forcerange=numbers([-t,t]))
        ET.SubElement(parent, "site", name="ee", pos=numbers(robot["tip_m"]))
        for key, cam in robot["cameras"].items():
            ET.SubElement(frames[cam["parent"]], "camera", name=key, pos=numbers(cam["offset"]),
                          xyaxes="0 -1 0 1 0 0", fovy=str(cam["fov_deg"]))
        for p in robot["parts"]:
            if p["parent"] != "base":
                opts = dict(mass=str(p["mass"])) if "mass" in p else dict(mass="0")
                ET.SubElement(frames[p["parent"]], "geom", name=p["id"], pos=numbers(p["offset"]),
                              type=p["shape"], size=numbers(mj_size(p["shape"],p["size_m"])), **opts)
    for obj in scene["objects"]:
        if obj["role"] == "Visual Only" or obj.get("articulated"):
            continue
        name, shape = obj["id"], obj["shape"]
        pose = dict(pos=numbers(obj["position_m"]), quat=numbers(tf.to_mj_quat(obj["quat_xyzw"])))
        parent = world
        if obj["role"] == "Interactive":
            parent = ET.SubElement(world, "body", name=name, **pose)
            ET.SubElement(parent, "freejoint", name=name)
            pose = dict(mass=str(obj["mass_kg"]))
        if "physics" in scene:
            from physics.materials import material
            material(parent, obj, scene["physics"], pose)
        if (scene.get("physics",{}).get("box_collision")=="convex" and shape=="box"
                and obj["role"]=="Interactive"):
            # Exactly the same eight corners, using MuJoCo's convex collision path.
            from itertools import product
            half = np.array(obj["size_m"])/2
            vertices = np.array(list(product((-1,1),repeat=3)))*half
            ET.SubElement(assets,"mesh",name=name,vertex=numbers(vertices.ravel()))
            ET.SubElement(parent,"geom",name=name,type="mesh",mesh=name,**pose)
        elif shape == "mesh":
            ET.SubElement(assets, "mesh", name=name,
                          vertex=numbers(v for p in obj["vertices_m"] for v in p),
                          face=numbers(i for tri in obj["triangles"] for i in tri))
            ET.SubElement(parent, "geom", name=name, type=shape, mesh=name, **pose)
        else:
            ET.SubElement(parent, "geom", name=name, type=shape,
                          size=numbers(mj_size(shape, obj["size_m"])), **pose)
    return ET.tostring(root, encoding="unicode")


@dataclass(frozen=True)
class Pose:
    position_m: tuple
    quat_xyzw: tuple

    def godot(self, *, engine_camera=False):
        return tf.godot_pose(self.position_m, self.quat_xyzw, engine_camera=engine_camera)


@dataclass(frozen=True)
class Body:
    name: str
    pose: Pose
    joint_pose: Pose
    qvel: tuple  # world linear m/s, local angular rad/s


@dataclass(frozen=True)
class Part:
    name: str
    pose: Pose


@dataclass(frozen=True)
class ArmState:
    q: tuple
    dq: tuple
    links: tuple[Pose, ...]
    ee: Pose
    ctrl: tuple
    torque: tuple


@dataclass(frozen=True)
class Snapshot:
    scene_revision: int
    simulation_tick: int
    time_ns: int
    bodies: tuple[Body | Part, ...]
    preview: Pose
    arm: ArmState | None = None
    camera_id: str = "preview"


class World:
    def __init__(self, scene, camera_id="preview"):
        self.robot = scene.get("robot")
        self.camera_id = camera_id
        self.model = mj.MjModel.from_xml_string(mjcf(scene))
        self.data = mj.MjData(self.model)
        self.revision = scene["scene_revision"]
        self.dt_ns = scene["timestep_ns"]
        self.tick = 0
        self.names = tuple(obj["id"] for obj in scene["objects"] if obj["role"] == "Interactive" and not obj.get("articulated"))
        self.initial_omega = {obj["id"]: tuple(obj["omega_local_rad_s"])
                              for obj in scene["objects"] if obj["id"] in self.names}
        self.initialize()

    def initialize(self):
        for name, omega in self.initial_omega.items():
            self.data.joint(name).qvel[3:] = omega
        if self.robot:
            for link in self.robot["links"]:
                self.data.joint(link["joint"]).qpos[0] = link["initial"]
                self.data.actuator(link["actuator"]).ctrl[0] = link["initial"]

    def drive(self, command):
        if not self.robot or np.shape(command) != (self.model.nu,) or not np.isfinite(command).all():
            raise ValueError("invalid joint target")
        self.data.ctrl[:] = np.clip(command, *self.model.actuator_ctrlrange.T)
        return self.data.ctrl.tolist()

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        self.revision += 1
        self.tick = 0
        self.initialize()
        return self.observe()

    def observe(self, steps=0):
        if type(steps) is not int or steps < 0 or self.tick + steps >= 2**63:
            raise ValueError("invalid step count")
        if steps:
            mj.mj_step(self.model, self.data, nstep=steps)
            self.tick += steps
        mj.mj_forward(self.model, self.data)
        bodies = []
        for name in self.names:
            body, joint = self.data.body(name), self.data.joint(name)
            pose = Pose(tuple(body.xpos), tf.from_mj_quat(body.xquat))
            joint_pose = Pose(tuple(joint.qpos[:3]), tf.from_mj_quat(joint.qpos[3:]))
            bodies.append(Body(name, pose, joint_pose, tuple(joint.qvel)))
        def pose_of(item):
            return Pose(tuple(item.xpos), tf.matrix_quat_xyzw(item.xmat))

        arm = None
        if self.robot:
            links = self.robot["links"]
            joints = [self.data.joint(x["joint"]) for x in links]
            arm = ArmState(tuple(j.qpos[0] for j in joints), tuple(j.qvel[0] for j in joints),
                           tuple(pose_of(self.data.body(x["id"])) for x in links),
                           pose_of(self.data.site("ee")), tuple(self.data.ctrl), tuple(self.data.actuator_force))
            bodies.extend(Part(p["id"], pose_of(self.data.geom(p["id"])))
                          for p in self.robot["parts"] if p["parent"] != "base")
        camera = self.data.camera(self.camera_id)
        preview = Pose(tuple(camera.xpos), tf.matrix_quat_xyzw(camera.xmat))
        return Snapshot(self.revision, self.tick, self.tick * self.dt_ns, tuple(bodies), preview, arm, self.camera_id)
