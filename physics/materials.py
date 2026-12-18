"""Opt-in SI profile. Collision dimensions come from the resolved asset catalog."""
from pathlib import Path
import json
from xml.etree import ElementTree as ET

import numpy as np

from core import scene
from physics.world import numbers

PROFILE = Path(__file__).resolve().parents[1]/"scenes/physical.json"


def physical_scene(path=PROFILE):
    spec = json.loads(Path(path).read_text(encoding="utf8"))
    cfg = scene.load(Path(path).with_name(spec.pop("base")))
    bodies = spec.pop("bodies")
    cfg.update(spec)
    for obj in cfg["objects"]:
        if obj["role"] == "Interactive":
            params = bodies.pop(obj["id"])
            if params.keys() - {"position_m","quat_xyzw","mass_kg","com_m","inertia_kg_m2","friction"}:
                raise ValueError("unknown body parameter")
            obj.update(omega_local_rad_s=[0]*3, quat_xyzw=[0,0,0,1])
            obj.update(params)
            if not scene.vector(obj["position_m"],3) or not scene.vector(obj["quat_xyzw"],4) or abs(np.linalg.norm(obj["quat_xyzw"])-1)>1e-10:
                raise ValueError("invalid initial pose")
    if bodies:
        raise ValueError("unknown body")
    return cfg


def configure(option, cfg):
    p = cfg["physics"]
    dt = cfg["timestep_ns"]
    if (not p["source"] or type(dt)!=int or dt<=0 or not scene.vector(cfg["gravity_m_s2"],3)
            or p["solver"] not in ("Newton","CG") or type(p["iterations"])!=int
            or not 1<=p["iterations"]<=10000 or not 0<p["tolerance"]<1 or not 0<p["impratio"]<np.inf):
        raise ValueError("invalid physics options")
    c = p["contact"]
    a,b,width = c["solimp"]
    if (not scene.vector(c["solref"],2) or not scene.vector(c["solimp"],3)
            or not 0<a<=b<1 or width<=0 or c["solref"][0]<2*dt/1e9 or c["solref"][1]<=0):
        raise ValueError("invalid contact parameters")
    if p["box_collision"] not in ("box","convex"):
        raise ValueError("unknown collision representation")
    if p["box_collision"]=="convex":
        ET.SubElement(option,"flag",multiccd="enable")
    option.set("cone","elliptic")
    for key in ("solver","iterations","tolerance","impratio"):
        option.set(key,str(p[key]))


def inertia(obj):
    m = obj["mass_kg"]
    if isinstance(m,bool) or not 0<m<np.inf:
        raise ValueError("invalid mass")
    size = np.array(obj["size_m"])
    center = obj.get("com_m",[0]*3)
    if not scene.vector(center,3) or not np.all(np.isfinite(size) & (size>0)):
        raise ValueError("invalid dimensions")
    if obj["shape"]=="box":
        diag = m*(size@size-size**2)/12
        inside = np.all(np.abs(center)<size/2)
    elif obj["shape"]=="cylinder":
        r,h = size
        diag = np.array([(3*r*r+h*h)/12]*2+[r*r/2])*m
        inside = np.linalg.norm(center[:2])<r and abs(center[2])<h/2
    else:
        raise ValueError("unsupported dynamic collision shape")
    if not inside or (any(center) and "inertia_kg_m2" not in obj):
        raise ValueError("COM must be inside, offset requires tensor at COM")
    values = obj.get("inertia_kg_m2",diag.tolist()+[0]*3)
    if not scene.vector(values,6):
        raise ValueError("invalid tensor")
    a,b,c,d,e,f = values
    u,v,w = np.linalg.eigvalsh([[a,d,e],[d,b,f],[e,f,c]])
    if u<=0 or w>=u+v:
        raise ValueError("nonphysical principal moments")
    # I/m = tr(C) Identity - C, where C is the mass-normalized covariance.
    # A bounded solid also bounds the second moments about its geometric centre.
    second = ((a+b+c)/2-np.array([a,b,c]))/m+np.square(center)
    if obj["shape"]=="box":
        valid = np.all(second<=(size/2)**2)
    else:
        valid = second[0]+second[1]<=r*r and second[2]<=(h/2)**2
    if not valid:
        raise ValueError("tensor exceeds collision envelope")
    return values


def material(parent,obj,p,attrs):
    c = p["contact"]
    friction = obj.get("friction",c["friction"])
    if not scene.vector(friction,3) or min(friction)<0:
        raise ValueError("invalid friction")
    dynamic = obj["role"]=="Interactive"
    if dynamic:
        attrs.pop("mass")
        ET.SubElement(parent,"inertial",pos=numbers(obj.get("com_m",[0]*3)),
                      mass=str(obj["mass_kg"]), fullinertia=numbers(inertia(obj)))
    # Keep the historical P1-A and archived Episode policy. New USD props use pairs.
    params = obj.get("usd_contact",c)
    attrs.update(condim=str(params.get("condim",6)), priority=str(int(dynamic and "usd_contact" not in obj)),
                 friction=numbers(friction), solref=numbers(params["solref"]), solimp=numbers(params["solimp"]))
