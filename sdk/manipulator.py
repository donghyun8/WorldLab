"""Actuated OMX-F. Positions in metres, angles in radians, all scheduling in ticks."""
from copy import deepcopy
from dataclasses import dataclass
from math import atan2,acos,hypot,pi

import mujoco as mj
import numpy as np

from core import transforms as tf
from physics.omx import assemble, scene, LINKS, FINGERS, target
from physics.world import Pose, Part, Body, Snapshot
from sdk.physical import contacts
from physics.grasp import Grasp, closing_command, pad_gap


@dataclass(frozen=True)
class RobotSnapshot(Snapshot):
    joints: tuple = ()
    rates: tuple = ()
    torque: tuple = ()
    tcp: Pose | None = None
    commanded: tuple = ()
    applied: tuple = ()


def home(p,frame=None):
    if frame is None:
        # Preserve standalone P1-B home(p) callers.
        frame = Grasp.from_object(scene()["objects"][-1])
    if "home_radius_m" in p:
        p = dict(p, radius_m=p["home_radius_m"], yaw_rad=0.)
    if getattr(frame,"home",None):
        frame = Grasp(**frame.home)
    return frame.tcp(target(p, False, p["lift_m"]+frame.rest_z), -p["yaw_rad"])


def pose(body):
    return Pose(tuple(body.xpos),tf.from_mj_quat(body.xquat))


class Manipulator:
    def __init__(self,cfg=None,*,compiled=None,scripted=True):
        if compiled is not None:
            if cfg is not None or not compiled.cfg["contact_policy"]["roles"]["Prop"]:
                raise ValueError("expected one compiled scene with a task target")
            cfg = compiled.cfg
        self.cfg = deepcopy(cfg) if cfg else scene()
        self.p = self.cfg["omx"]
        # Registered grasps rotate the wrist to the object. The P1-B block keeps roll zero.
        self.aligned = ("rigid_payload" in self.cfg
                        or self.cfg.get("world",{}).get("aligned",False))
        if compiled is not None:
            self.model = m = compiled.model
        else:
            pairs = []
            self.model = m = mj.MjModel.from_xml_string(assemble(self.cfg, pairs))
            if pairs:
                self.cfg["contact_pairs"] = pairs
        self.data = mj.MjData(m)
        self.dt_ns = self.cfg["timestep_ns"]
        self.control = self.p["control_ns"]//self.dt_ns
        self.sample = self.p["sensor_ns"]//self.dt_ns
        if (min(self.control,self.sample)<1 or self.p["control_ns"]%self.dt_ns
                or self.p["sensor_ns"]%self.p["control_ns"]):
            raise ValueError("incommensurate clocks")
        self.ids = {b["id"]:b["instance_id"] for b in self.cfg["objects"]}
        self.payload = self.cfg["contact_policy"]["roles"]["Prop"]
        self.support = self.cfg["contact_policy"]["roles"]["WorkSurface"]
        self.obj = next(o for o in self.cfg["objects"] if o["id"]==self.payload)
        self.grasp = Grasp.from_object(self.obj)
        self.payload_id = m.body(self.payload).id
        # Other free objects of a registered scene, in declaration order.
        self.others = [n for n in self.cfg.get("world",{}).get("assets",()) if n!=self.payload]
        self.geom_entities = {m.geom(i).name:(m.body(m.geom_bodyid[i]).name if m.geom_bodyid[i]
                              else m.geom(i).name) for i in range(m.ngeom)}
        joints = [m.body(n).jntadr[0] for n in LINKS[1:]]
        self.qadr = m.jnt_qposadr[joints]
        self.dadr = m.jnt_dofadr[joints]
        self.limits = m.jnt_range[joints]
        try:
            self.object_yaw,self.wrist = self.wrist_plan()
        except ValueError:
            if scripted:
                raise
            # Only the script turns the wrist to the object. The start pose does not depend on it.
            self.object_yaw,self.wrist = tuple(self.p["object_yaw_rad"]),(0.,0.,0.)
        self.revision = self.cfg["scene_revision"]-1
        self.reset()
        if scripted and "object_yaw_rad" in self.p:
            for _ in trajectory(self):
                pass  # the registered approach must be reachable along the whole path

    def wrist_plan(self):
        """Object yaw at pick and goal, gripper yaw at home, pick and goal."""
        p = self.p
        if "object_yaw_rad" not in p:
            a,b = -p["yaw_rad"],p.get("goal_yaw_rad",p["yaw_rad"])
            return (a,b),(a,a,b)
        a,b = p["object_yaw_rad"]
        if not self.aligned:
            return (a,b),(0.,a,b)
        # Both jaws move, so half a turn is the same grasp. Stay within a quarter turn at
        # the pick, then take the shortest carry.
        # Roll is measured from the arm azimuth. The lateral tool offset only shifts it slightly.
        azimuth = -p["yaw_rad"],p["goal_yaw_rad"]
        lo,hi = self.limits[4]
        plans = []
        for half in (0,1,-1):
            for turn in (0,1,-1):
                closing = [atan2(np.sin(a),np.cos(a))+half*pi,
                           atan2(np.sin(b),np.cos(b))+half*pi+2*turn*pi]
                roll = [z-c for z,c in zip(azimuth,closing,strict=True)]
                if lo<min(roll) and max(roll)<hi:
                    cost = round(max(abs(roll[1]),abs(roll[1]-roll[0])),6)
                    plans.append((abs(roll[0])>pi/2+.01,cost,len(plans),closing))
        if not plans:
            raise ValueError("wrist cannot reach the object yaw")
        return (a,b),(0.,*min(plans)[-1])

    def ik(self,xyz,*,closing_yaw=None):
        # Downward approach, fixed roll. Solve the elbow-up branch in the yaw plane.
        m = self.model
        a,b,c,d,e = [m.body(k).pos for k in LINKS[1:6]]
        tool = m.body("end_effector_link").pos
        if np.shape(xyz)!=(3,):
            raise ValueError("TCP target must have three components")
        x,y,z = np.asarray(xyz)-self.p["base_m"]-a-b
        # With fixed pad direction, subtract the rotated lateral TCP offset
        # before solving the planar part. Wrist roll is about local +X (down).
        lateral = tool[1]
        if closing_yaw is not None:
            x += lateral*np.sin(closing_yaw)
            y -= lateral*np.cos(closing_yaw)
            lateral = 0.
        radius = x*x+y*y-lateral**2
        if radius<=1e-10 or not np.isfinite([radius,z]).all():
            raise ValueError("singular or invalid target")
        r = np.sqrt(radius)
        yaw = atan2(y,x)-atan2(lateral,r)
        z += e[0]+tool[0]
        L,H = hypot(c[0],c[2]),d[0]
        cosine = (r*r+z*z-L*L-H*H)/(2*L*H)
        if abs(cosine)>=1-1e-7:
            raise ValueError("unreachable or singular")
        bend = acos(cosine)
        phi = atan2(z,r)+atan2(H*np.sin(bend),L+H*cosine)
        q2 = atan2(c[2],c[0])-phi
        q3 = bend-atan2(c[2],c[0])
        q = np.array([yaw,q2,q3,pi/2-q2-q3,0.])
        if closing_yaw is not None:
            q[4] = atan2(np.sin(yaw-closing_yaw),np.cos(yaw-closing_yaw))
            if "object_yaw_rad" in self.p:
                # Keep the planned turn. Wrapping would jump inside one motion.
                turns = round((yaw-closing_yaw-q[4])/(2*pi))
                if turns:
                    q[4] += 2*pi*turns
        self.validate(q,5)
        return q

    def validate(self,q,n):
        lo,hi = self.limits[:n].T
        if np.shape(q)!=(n,) or not np.isfinite(q).all() or np.any(q<lo) or np.any(q>hi):
            raise ValueError("joint limit or invalid command")

    def command(self,q=None,grip=None,*,xyz=None):
        if xyz is not None:
            if q is not None:
                raise ValueError("choose joint or Cartesian command")
            q = self.ik(xyz)
        cmd = self.desired.copy()
        if q is not None:
            self.validate(q,5)
            cmd[:5] = q
        if grip is not None:
            cmd[5] = grip
        self.validate(cmd,6)
        self.desired = cmd

    def reset(self):
        self.revision += 1
        self.tick = 0
        self.stopped = False
        m,d = self.model,self.data
        mj.mj_resetData(m,d)
        yaw = self.wrist[0] if self.aligned else None
        q = self.ik(home(self.p,self.grasp),closing_yaw=yaw)
        self.desired = np.r_[q,self.p.get("home_open_rad",self.p["open_rad"])]
        d.qpos[self.qadr] = np.r_[self.desired,-self.desired[-1]]
        d.ctrl[:] = self.desired
        mj.mj_forward(m,d)
        return self.observe()

    def stop(self):
        self.stopped = True

    def resume(self):
        self.stopped = False

    def advance(self,trace=None):
        if self.stopped:
            return
        m,d = self.model,self.data
        u = self.desired.copy()
        u[:5] += d.qfrc_bias[self.dadr[:5]]/m.actuator_gainprm[:5,0]
        d.ctrl[:] = np.clip(u,*m.actuator_ctrlrange.T)
        # The callback observes the new tick. mj_step1 alone has no current
        # constraint wrench. Recompute it at the advanced qpos and qvel.
        for _ in range(self.control if trace else 1):
            n = 1 if trace else self.control
            mj.mj_step(m,d,nstep=n)
            self.tick += n
            mj.mj_forward(m,d)
            if trace:
                trace(self)
        if any(d.warning.number) or abs(d.time-self.tick*self.dt_ns/1e9)>1e-8:
            raise ArithmeticError("MuJoCo clock or dynamics warning")

    def opening(self):
        if self.aligned:
            return pad_gap(self.model,self.data)
        # Distance along the hand Y axis at the two inner STL tip landmarks.
        d = self.data
        tips = [d.body(k).xpos+d.body(k).xmat.reshape(3,3)@np.array([.065,s*.00915,0.])
                for k,s in zip(FINGERS,(-1,1))]
        return float((tips[0]-tips[1])@d.body("link5").xmat.reshape(3,3)[:,1])

    def camera_pose(self, camera):
        cam = self.data.camera(camera)
        return Pose(tuple(cam.xpos),tf.matrix_quat_xyzw(cam.xmat))

    def observe(self,camera="preview"):
        d = self.data
        view = self.camera_pose(camera)
        bodies = [Part(n,pose(d.body(n))) for n in LINKS]
        for n in self.others:
            b = pose(d.body(n))
            bodies.append(Body(n,b,b,tuple(d.joint(n).qvel)))
        obj = pose(d.body(self.payload))  # always last
        bodies.append(Body(self.payload,obj,obj,tuple(d.joint(self.payload).qvel)))
        return RobotSnapshot(self.revision,self.tick,self.tick*self.dt_ns,tuple(bodies),view,
            camera_id=camera,joints=tuple(d.qpos[self.qadr]),rates=tuple(d.qvel[self.dadr]),
            torque=tuple(d.actuator_force),tcp=pose(d.body("end_effector_link")),
            commanded=tuple(self.desired),applied=tuple(d.ctrl))

    def contact_state(self):
        rows = contacts(self,self.ids)
        for c in rows:
            force = np.array(c["force_on_b_N"])
            normal = np.array(c["normal_a_to_b"])
            c["normal_N"] = float(force@normal)
            c["tangent_on_b_N"] = (force-c["normal_N"]*normal).tolist()
        return rows


# The first wrist turn ends halfway down, before the fingers reach the object.
TURN_S = .675


def trajectory(robot):
    """Open-loop position references at fixed control boundaries. No object state feedback."""
    p = robot.p
    dt = robot.control*robot.dt_ns/1e9
    frame = robot.grasp
    high,low = p["lift_m"]+frame.rest_z,frame.rest_z
    yaw,goal_yaw = robot.object_yaw
    opened = p["open_rad"]
    closed = closing_command(robot,p["squeeze_rad"]) if "squeeze_rad" in p else 0.
    a,b = frame.tcp(target(p,False,low),yaw),frame.tcp(target(p,True,low),goal_yaw)
    a[1] += p["approach_bias_m"]
    start = a.copy()
    start[2] += high-low
    end = b.copy()
    end[2] += high-low
    path = [("ready",.3,start,opened),("approach",.75,a,opened),("align",.25,a,opened),
            ("close",.55,a,closed),("grasp",.3,a,closed),("lift",.85,start,closed),
            ("hold",1.,start,closed),("transport",1.25,end,closed),("arrive",.25,end,closed),
            ("lower",.8,b,closed),("release",.5,b,opened),("retreat",.7,end,opened),
            ("rest",.5,end,opened)]
    prev,g = (home(p,frame) if "home_radius_m" in p else start),p.get("home_open_rad",opened)
    turn,aim = robot.wrist[:2]
    ticks = 0
    for phase,duration,to,grip in path:
        rate = p["speed"] if phase in ("lift","transport") else 1
        n = max(1,round(duration/dt/rate))
        if phase=="transport":
            aim = robot.wrist[2]
        for i in range(1,n+1):
            t = i/n
            f = t**3*(10+t*(-15+6*t))
            angle = None
            if robot.aligned:
                k = f
                if phase in ("ready","approach"):
                    u = min(1.,(ticks+i)*dt/TURN_S)
                    k = u**3*(10+u*(-15+6*u))
                angle = turn+k*(aim-turn) if aim!=turn else turn
            yield phase,robot.ik(prev+f*(to-prev),closing_yaw=angle),g+f*(grip-g)
        ticks += n
        prev,g = to,grip
        if phase!="ready":
            turn = aim
