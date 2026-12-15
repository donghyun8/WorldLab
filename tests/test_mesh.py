"""Independent float64 projected edge functions and reciprocal depth interpolation."""
from mesh_reference import reference
import json
from pathlib import Path

import numpy as np
import pytest

from core import scene, transforms as tf
from core.ipc import connect
from physics.world import World
from sensors.camera import capture, request
from sensors.storage import prepare, commit
from spike_b import CLIPS, SIZES, BUDGET


def ideal(cfg, ids, z, rays):
    result = {}
    for obj in cfg["objects"][:2]:
        mask = ids == obj["instance_id"]
        eye = np.array([.125,-.25,.75]) - obj["position_m"]
        ray = rays[mask]
        r = obj["size_m"][0]
        dims = 3 if obj["shape"]=="sphere" else 2
        a = np.sum(ray[:,:dims]**2,axis=1)
        b = ray[:,:dims]@eye[:dims]
        c = eye[:dims]@eye[:dims] - r*r
        t = (-b - np.sqrt(np.maximum(b*b-a*c,0)))/a
        if dims == 2:
            cap = obj["size_m"][1]/2
            t = np.maximum(t, np.minimum((-cap-eye[2])/ray[:,2],(cap-eye[2])/ray[:,2]))
        delta = np.abs(t-z[mask])*1000
        result[obj["shape"]] = [float(delta.mean()),float(delta.max())]
    return result


@pytest.mark.engine
@pytest.mark.parametrize("renderer",["mobile","forward_plus"])
def test_triangle_depth(renderer,tmp_path):
    cfg = scene.load(Path(__file__).parents[1]/"scenes/mesh.json")
    world = World(cfg)
    prepare(tmp_path,sum(w*h for w,h in SIZES)*len(CLIPS),4,BUDGET)
    remaining = BUDGET
    with connect(cfg,renderer=renderer,timeout=15) as link:
        for size in SIZES:
            w,h = size
            v,u = np.indices((h,w))
            rays = np.stack((np.ones_like(u),(w/2-u-.5)/h,(h/2-v-.5)/h),-1)
            for clip in CLIPS:
                req = request(cfg,renderer,"mesh",size,clip)
                req["audit"] = True
                im,meta = capture(link,world.observe(int(link.serial>0)),req)
                vertices = meta["sensor"].pop("geometry")
                ids,rgb,z = reference(cfg,vertices,size)
                valid = ids!=0
                assert set(np.unique(ids))=={0,1,256,2049,10001,65535}
                truth = (.125,-.25,.75)+rays[valid]*z[valid,None]
                def cloud_error(depth):
                    xyz = tf.unproject(np.asarray(meta["K"]),np.asarray(meta["T_optical_from_world"]),depth)
                    return float(np.linalg.norm(xyz[valid]-truth,axis=-1).max())
                stats = dict(renderer=renderer,size=size,clip=clip,valid=int(valid.sum()),
                             id_bad=int(np.sum(ids!=im["instance_id"])),
                             rgb_bad=int(np.any(rgb!=im["rgb"],axis=2).sum()),
                             z_m=float(np.max(abs(z-im["depth"]))),
                             cloud_fp32_m=cloud_error(im["depth"]), ideal_mm=ideal(cfg,ids,z,rays))
                print("B_TRIANGLE",json.dumps(stats))
                assert stats["id_bad"] == stats["rgb_bad"] == 0
                assert stats["z_m"] <= 5e-5 and stats["cloud_fp32_m"] <= 7e-5
                loaded,used = commit(tmp_path,str(link.serial),im,meta,remaining)
                remaining -= used
                saved = loaded["depth"]/1000.
                quant = np.max(np.abs(loaded["depth"].astype(float)-im["depth"].astype(float)*1000))
                print("B_STORED",json.dumps(dict(quant_mm=float(quant),cloud_png_m=cloud_error(saved))))
                assert quant <= .5
                assert cloud_error(saved) <= 7e-5 + .0005*np.linalg.norm(rays,axis=-1).max()
