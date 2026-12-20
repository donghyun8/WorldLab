"""Spike B fixed clean profile, one synchronous observation at a time."""
import base64
import hashlib
import json
import math
import numpy as np
from core import transforms as tf
from core.ipc import ProtocolError

MODES = ["rgb", "depth", "instance_id"]
FOV = 2 * math.atan(.5)


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def profile(renderer, lit=False, shadows=True, studio=False):
    if renderer not in ("mobile", "forward_plus"):
        raise ValueError(renderer)
    return dict(version="studio-v1" if studio else ("bench-lit-v2" if lit else "triangles-v2"), method=renderer,
                directional_shadows=lit and shadows,
                shutter="global instantaneous", aa=False, deband=False,
                shadows=1024 if lit else 0, linear=True, exposure=1., lod=0., occlusion=False, gi=False,
                filter="nearest", cull="back", rgb="lit sRGB" if lit else "unshaded sRGB", gt="pre-tonemap linear")


def request(cfg, renderer, episode, size, clip, probes=(), *, modes=None, binary=False, lit=False, shadows=True, camera_id="preview"):
    fov = FOV if camera_id == "preview" or (camera_id=="wrist" and "omx" in cfg) else math.radians(cfg["robot"]["cameras"][camera_id]["fov_deg"])
    if any("faces" in o for o in cfg["objects"]):
        raise ValueError("per-face marker materials are only used in Spike A")
    ids = {o["id"]: o["instance_id"] for o in cfg["objects"]}
    if (len(set(ids.values())) != len(ids)
            or not all(type(i) is int and 1 <= i <= 65535 for i in ids.values())):
        raise ValueError("distinct nonzero uint16 labels required")
    width, height = size
    near, far = clip
    if not 0 < near < far <= 65.535:
        raise ValueError("clip range outside uint16 mm")
    intrinsics = dict(width=width, height=height, fov_y_rad=fov, near_m=near, far_m=far)
    studio = any("asset" in obj for obj in cfg["objects"])
    if studio and not lit:
        raise ValueError("studio assets require lit profile")
    settings = profile(renderer, lit, shadows, studio)
    if modes is None:
        modes = MODES
    if modes not in (MODES, MODES[:1], MODES[:2]):
        raise ValueError("unsupported modality combination")
    tag = dict(episode_id=episode, camera_id=camera_id, calibration_id=digest(intrinsics),
               render_profile_id=digest(settings), modalities=modes)
    rays = tf.engine_ray_columns(tf.intrinsic(width, height, fov))
    materials = {o["id"]: o.get("material", [.8, 0]) for o in cfg["objects"]} if lit else {}
    return dict(**intrinsics, profile=settings, ids=ids, tag=tag, rays=rays, binary=binary,
                materials=materials,
                probes=[tf.world_to_godot(p).tolist() for p in probes])


def capture(link, snapshot, req, *, second=None):
    if second is not None:
        if (not req.get("physical") or not req.get("binary") or "play" in req
                or req["profile"]["method"] != "forward_plus" or req.get("probes")
                or (snapshot.camera_id, second.camera_id) != ("wrist", "preview")
                or any(getattr(second,k) != getattr(snapshot,k) for k in
                       ("scene_revision","simulation_tick","time_ns","bodies"))):
            raise ProtocolError("invalid paired physical snapshot")
        req = dict(req, tag=dict(req["tag"], cameras=["wrist","preview"]),
                   second_pose=second.preview.godot(engine_camera=True))
    elif "cameras" in req["tag"]:
        raise ProtocolError("missing paired snapshot")
    settings = req["profile"]
    contract = profile(settings["method"], bool(settings["shadows"]),
                       settings["directional_shadows"], settings["version"] == "studio-v1")
    if settings != contract or digest(settings) != req["tag"]["render_profile_id"]:
        raise ProtocolError("unsupported or modified profile")
    fields = ("width", "height", "fov_y_rad", "near_m", "far_m")
    calibration = {key: req[key] for key in fields}
    if digest(calibration) != req["tag"]["calibration_id"]:
        raise ProtocolError("modified calibration")
    # Godot builds the passes, materials and transport once per worker. Intrinsics
    # can change per request. Never tag an old pass with a new lighting profile.
    tag = req["tag"]
    if tag["camera_id"] != snapshot.camera_id or not isinstance(tag["episode_id"], str) or not tag["episode_id"]:
        raise ProtocolError("unknown camera or empty episode")
    if snapshot.arm is not None:
        cameras = link.scene["robot"]["cameras"]
        cam = cameras.get(snapshot.camera_id)
        if not req.get("robot") or not cam or req["fov_y_rad"] != math.radians(cam["fov_deg"]):
            raise ProtocolError("invalid robot camera or field of view")
    setup = (tag["render_profile_id"], tuple(tag["modalities"]), req["binary"],
             digest([req["ids"], req["materials"]]), bool(req["probes"]))
    if second is not None:
        setup += (tuple(tag["cameras"]), tag["calibration_id"])
    if "condition" in req:
        setup += (req["condition"]["target"],)
    if "play" in req:
        # Texture2DRD bindings stay valid for the lifetime of a fixed-size finder.
        setup += (tag["calibration_id"], req["play"]["quality"], req["play"]["auto"])
    if link.sensor_setup is not None and link.sensor_setup != setup:
        raise ProtocolError("sensor setup change requires a new connection")
    def receive(reply):
        if "play" not in req:
            primary = checked_view(reply, snapshot, req)
            if second is None:
                return primary
            child = reply["additional"][second.camera_id]
            if child["pid"] != reply["sensor"]["pid"]:
                raise ProtocolError("different render workers")
            child_reply = dict(reply, sensor=child, tag=dict(reply["tag"], camera_id=second.camera_id))
            secondary = checked_view(child_reply, second, req)
            return {snapshot.camera_id: primary, second.camera_id: secondary}
        shown = reply["play"]["shown"]
        expected = snapshot.preview.godot(engine_camera=True)
        for field in expected:
            if not np.allclose(expected[field], shown["pose"][field], atol=1e-6, rtol=0):
                raise ProtocolError("camera pose mismatch")
        for body in snapshot.bodies:
            for field, value in body.pose.godot().items():
                if not np.allclose(value,shown["bodies"][body.name][field],atol=1e-6,rtol=0):
                    raise ProtocolError("moving node mismatch")
        shot = None
        if "shot" in reply:
            old, previous, previous_req = link.presented
            arrays, meta = decode(reply["shot"], previous, previous_req)
            meta["presented"] = old
            meta["bodies"] = {b.name: b.pose.godot() for b in previous.bodies}
            for name, pose in old["bodies"].items():
                if any(reply["shot"]["nodes"][name][k]!=v for k,v in pose.items()):
                    raise ProtocolError("shutter body mismatch")
            shot = arrays, meta
        link.presented = shown, snapshot, req
        return reply["play"], shot
    result = link.apply(snapshot, sensor=req, decode=receive)
    link.sensor_setup = setup
    return result


def checked_view(reply, snapshot, req):
    arrays,meta = decode(reply, snapshot, req)
    if req.get("physical"):
        sensor = reply["sensor"]
        if not sensor["worker"] or not sensor["main_disabled"]:
            raise ProtocolError("expected physical worker")
        meta["bodies"] = {b.name:reply["nodes"][b.name] for b in snapshot.bodies}
        for actual,expected in [(sensor["capture_pose"],snapshot.preview.godot(engine_camera=True)),
                *((meta["bodies"][b.name],b.pose.godot()) for b in snapshot.bodies)]:
            if any(not np.allclose(actual[k],v,rtol=0,atol=1e-6) for k,v in expected.items()):
                raise ProtocolError("physics transform mismatch")
    return arrays,meta


def decode(reply, snapshot, req):
    result = reply["sensor"]
    settings = req["profile"]
    if result["method"] != settings["method"] or result["driver"] != "vulkan":
        raise ProtocolError("unexpected renderer or driver")
    modes = req["tag"]["modalities"]
    if set(result["passes"]) != set(modes):
        raise ProtocolError("missing sensor pass")
    arrays = {}
    # Godot 4.8 RenderingDevice.DataFormat enums, opaque Image.FORMAT_RGB8 = 4.
    for key, dtype, fmt in zip(modes, ["u1", "<f4", "<u2"], [36, 99, 73]):
        p = result["passes"][key]
        if p["tag"] != reply["tag"] or p["size"] != [req["width"], req["height"]]:
            raise ProtocolError("stale or wrong-size " + key)
        if not p["keep_height"] or any(p[k] != settings[k] for k in (
                "aa", "deband", "shadows", "linear", "exposure", "lod", "occlusion", "gi")):
            raise ProtocolError("profile mismatch")
        for value, expected in [(p["fov"], math.degrees(req["fov_y_rad"])),
                                (p["near"], req["near_m"]), (p["far"], req["far_m"])]:
            if not math.isclose(value, expected, rel_tol=1e-6):
                raise ProtocolError("camera mismatch")
        info = p["formats"]
        if info["target"] != fmt or (info.get("image") != 4 if key == "rgb" else info["packed"] != 96):
            raise ProtocolError(f"{key} unexpected GPU formats: {info}")
        raw = p.pop("data")
        buf = raw if req["binary"] else base64.b64decode(raw, validate=True)
        shape = (req["height"], req["width"])
        arr = np.frombuffer(buf, dtype=dtype)
        arrays[key] = arr.reshape(*shape, 3) if key == "rgb" else arr.reshape(shape)
    if "depth" in arrays:
        depth = arrays["depth"]
        if not np.isfinite(depth).all() or (depth < 0).any():
            raise ProtocolError("invalid depth")
    if "instance_id" in arrays:
        labels = arrays["instance_id"]
        if not np.array_equal(labels == 0, depth == 0) or not np.isin(labels, [0, *req["ids"].values()]).all():
            raise ProtocolError("invalid coverage or label")
    meta = dict(tag=reply["tag"], profile=settings, gpu=reply["gpu"], sensor=result,
                instances=req["ids"], camera_model="ideal_symmetric_pinhole", pixel_center=[.5, .5],
                K=tf.intrinsic(req["width"], req["height"], req["fov_y_rad"]).tolist(),
                T_optical_from_world=tf.optical_from_world(snapshot.preview).tolist(),
                time_ns=snapshot.time_ns, depth_unit="mm", depth_invalid=0)
    if "condition" in req:
        actual = result.get("condition", {})
        expected = req["condition"]
        if "sun_yaw_rad" in expected and (not math.isfinite(actual.get("sun_yaw_rad",math.inf)) or
                abs(math.remainder(actual["sun_yaw_rad"]-expected["sun_yaw_rad"],2*math.pi))>1e-6):
            raise ProtocolError("worker light yaw mismatch")
        if (not result["worker"] or not result["main_disabled"] or actual.get("target") != expected["target"]
                or any(not math.isclose(actual.get(k,-1),expected[k],abs_tol=1e-6) for k in ("sun","tint"))):
            raise ProtocolError("worker condition mismatch")
        for name, node, pose in [("camera",result["capture_pose"],snapshot.preview.godot(engine_camera=True)),
                                 *((b.name,reply["nodes"][b.name],b.pose.godot()) for b in snapshot.bodies)]:
            if any(not np.allclose(node[k],v,atol=1e-6,rtol=0) for k,v in pose.items()):
                raise ProtocolError("collection transform mismatch: "+name)
    if snapshot.arm is not None:
        poses = {}
        for name, actual, expected in [
            ("camera", result["camera"], snapshot.preview.godot(engine_camera=True)),
            *((b.name, reply["nodes"][b.name], b.pose.godot()) for b in snapshot.bodies)
        ]:
            if any(not np.allclose(actual[k], v, atol=1e-6, rtol=0) for k,v in expected.items()):
                raise ProtocolError("robot transform mismatch: "+name)
            poses[name] = actual
        meta.update(poses=poses, draw=reply["draw"])
    return arrays, meta
