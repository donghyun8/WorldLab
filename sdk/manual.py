"""Attach a Build shutter to its own sequence without changing the presented tag."""
from datetime import datetime, timezone
import numpy as np

from sensors.camera import digest, MODES
from sensors.collection import publish
from sdk.capture import record


def stamp(session, arrays, m):
    b, req, tag = session.bench, session.request, m["tag"]
    cid = tag["collection_id"]
    if session.photo_spec is None:
        layout = m["layout"]
        p = dict(mode="manual",name="Shutter "+cid[:6],group=session.photo_group,seed=None,
                 width=req["width"],height=req["height"],channels=MODES,count=None,
                 validation="strict",target=b.selected)
        spec = dict(schema="worldlab.collection/1",id=cid,created_utc=datetime.now(timezone.utc).isoformat(),
                    episode_id=tag["episode_id"],plan=p,layout=layout,revision=int(tag["scene_revision"]),
                    dt_ns=b.world.dt_ns,group_id=digest([b.hash,layout,p["group"]]),manifest_sha256=b.hash,
                    profile=req["profile"],render_profile_id=tag["render_profile_id"],
                    calibration_id=tag["calibration_id"],clip_m=[req["near_m"],req["far_m"]],
                    fov_y_rad=req["fov_y_rad"],entities=b.objects)
        spec["spec_sha256"]=digest(spec)
        publish(session.root.parent/"collection.json",spec)
        session.photo_spec=spec
    spec=session.photo_spec
    target=spec["plan"]["target"]
    m.update(collection_id=cid,index=int(tag["request_id"]),stored=MODES,group_id=spec["group_id"],
             scene=b.hash,spec_sha256=spec["spec_sha256"],camera=record(session.last.preview),
             poses=m["layout"]["objects"],params=dict(changes={},sun=None,tint=None),
             target_pixels=int(np.count_nonzero(arrays["instance_id"]==m["instances"][target])))
