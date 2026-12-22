"""OMX-F Studio profile. The bundled MJCF owns the link tree and dynamics."""
from pathlib import Path
import json
from xml.etree import ElementTree as ET

import numpy as np

from core import transforms as tf
from physics.materials import physical_scene
from physics import usd_block
from physics.world import mjcf, numbers

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT/"assets/omx"
LINKS = tuple("link"+str(i) for i in range(8))
FINGERS = LINKS[-2:]


def scene(product=usd_block.PRODUCT, source=usd_block.SOURCE, *, package=None, grasp="center"):
    settings = json.loads((ROOT/"scenes/grasp.json").read_bytes())
    cfg = physical_scene(ROOT/"scenes"/settings.pop("base"))
    if ROOT / settings.pop("payload") != usd_block.PRODUCT:
        raise ValueError("unsupported P1-B prop")
    if package is None:
        data = usd_block.load(product, source)
        prop = data["prop"]
        cfg["usd_block"] = dict(source_hash=usd_block.digest(data["sources"]),
                                default_friction=prop["friction"].copy())
        prop["usd_contact"] = data["contact"]
    cfg.update(settings)
    p = cfg["omx"]
    tree = ET.parse(ASSETS/"omx.xml")
    # Dedicated layout, never edit the P0 or P1-A runtime model.
    cfg["objects"] = [o for o in cfg["objects"] if o["role"]!="Interactive" and o["id"]!="arm_mockup_16"]
    for i,name in enumerate(LINKS):
        link = tree.find(f".//body[@name='{name}']")
        mesh = link.find("geom[@group='2']").get("mesh")
        cfg["objects"].append(dict(id=name,asset="omx/"+mesh,shape="mesh",role="Interactive",
            color="ffffff",instance_id=300+i,articulated=True,semantic="omx_f"))
    if package is not None:
        from physics.grasp import register
        register(cfg, package, grasp, target)
        cfg["contact_policy"] = dict(roles=dict(cfg["contact_policy"]["roles"], Prop=cfg["rigid_payload"]["id"]),
                                     id=(cfg["rigid_payload"]["policy"] or {"id":"AS01"})["id"])
        return cfg
    q = p["yaw_rad"]
    obj = dict(id="block",shape="box",role="Interactive",instance_id=320,
               omega_local_rad_s=[0]*3,**prop)
    obj.update(position_m=target(p,False,obj["size_m"][2]/2+.0001).tolist(),
               quat_xyzw=[0,0,float(-np.sin(q/2)),float(np.cos(q/2))])
    cfg["objects"].append(obj)
    return cfg


def target(p,goal,height):
    yaw = p["yaw_rad"]*(1 if goal else -1)
    r = p["radius_m"]
    if goal and "goal_radius_m" in p:
        r, yaw = p["goal_radius_m"], p["goal_yaw_rad"]
    return np.array(p["base_m"])+[-.01125+r*np.cos(yaw),r*np.sin(yaw),height]


def vector(element,key="pos"):
    return np.fromstring(element.get(key),sep=" ")


def assemble(cfg, report=None):
    world = cfg
    if "rigid_payload" in cfg:
        world = dict(cfg, objects=[o for o in cfg["objects"] if o["id"] != cfg["rigid_payload"]["id"]])
    root = ET.fromstring(mjcf(world))
    p = cfg["omx"]
    src = ET.parse(ASSETS/"omx.xml")
    ET.SubElement(root,"compiler",angle="radian")
    for node in src.find("asset"):
        node.set("file",str(ASSETS/"omx_f"/Path(node.get("file")).name))
        root.find("asset").append(node)
    base = src.find("worldbody/body")
    base.set("pos",numbers(p["base_m"]))
    root.find("worldbody").append(base)
    for name in ("default","actuator","contact","equality"):
        root.append(src.find(name))
    lim = np.deg2rad(p["limits_deg"])
    for joint,bounds in zip(base.iter("joint"),lim,strict=True):
        joint.set("range",numbers(bounds))
    force = p["grip_Nm"]
    if not 0<force<=.2:
        raise ValueError("gripper torque range")
    root.find("actuator")[-1].set("forcerange",numbers([-force,force]))
    c = cfg["physics"]["contact"]
    for name in LINKS:
        link = base if name==LINKS[0] else base.find(f".//body[@name='{name}']")
        # GLB rendering is separate. Split only the two concave jaws.
        link.remove(link.find("geom[@group='2']"))
        geom = link.find("geom[@group='3']")
        geom.attrib.update(name=name,condim="6",solref=numbers(c["solref"]),solimp=numbers(c["solimp"]))
        if name in FINGERS and p.get("segmented",True):
            # Overlapping slices preserve the concavity between gear and tip.
            mesh = geom.get("mesh")
            raw = np.fromfile(ASSETS/"omx_f"/(mesh+".stl"),dtype="(3,)f4,(3,3)f4,u2",offset=84)
            xyz = np.unique(raw["f1"].reshape(-1,3),axis=0)
            link.remove(geom)
            for i,(a,b) in enumerate([(-12,29),(24,52),(49,66)]):
                key = name+"_"+str(i)
                pts = xyz[(xyz[:,0]>=a)&(xyz[:,0]<=b)]
                ET.SubElement(root.find("asset"),"mesh",name=key,scale=".001 .001 .001",
                              vertex=numbers(pts.ravel()))
                ET.SubElement(link,"geom",**dict(geom.attrib,name=key,mesh=key))
    if "rigid_payload" in cfg:
        from physics.grasp import mount
        pairs = mount(root, cfg, FINGERS)
        if report is not None:
            report.extend(pairs)
    elif "usd_block" in cfg:
        pairs = usd_block.contact_pairs(root, cfg)
        if report is not None:
            report.extend(pairs)
    elif "contact_policy" in cfg:
        raise ValueError("missing compiled USD metadata")
    wrist = base.find(".//body[@name='link5']")
    tip = vector(wrist.find("body[@name='end_effector_link']"))
    R = tf.preview_rotation(p["wrist_m"],tip)
    ET.SubElement(wrist,"camera",name="wrist",pos=numbers(p["wrist_m"]),
                  quat=numbers(tf.to_mj_quat(tf.matrix_quat_xyzw(R))))
    return ET.tostring(root,encoding="unicode")
