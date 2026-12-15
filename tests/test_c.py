"""C integration. Oracle inputs are GLB bytes and known world coordinates."""
from dataclasses import replace
from pathlib import Path
import json
import struct

import numpy as np
import pytest
from PIL import Image

from core import scene
from core.ipc import connect
from physics.world import World
from spike_c import STUDIO, config, settings, frame, fly, tour
from sensors.camera import capture
from sensors.storage import commit, prepare
from mesh_reference import raster

def glb_triangles(asset):
    raw=(STUDIO.parents[1]/"godot/models"/(asset+".glb")).read_bytes()
    size=struct.unpack_from("<I",raw,12)[0]
    gltf=json.loads(raw[20:20+size])
    def buf(i,dtype):
        v=gltf["bufferViews"][i]
        return np.frombuffer(raw,dtype,offset=28+size+v["byteOffset"],count=v["byteLength"]//4).reshape(-1,3)
    return buf(0,"<f4")[buf(-1,"<u4")][:,::-1].astype(float)

def test_observer_is_not_a_body():
    cfg=scene.load(STUDIO)
    w=World(cfg)
    other=World(cfg)
    pose=w.observe().preview
    for _ in range(200):
        pose=fly(pose,dict(move=[1,-1,1],look=[3,-1]),1/60)
        a=replace(w.observe(8),preview=pose)
        b=other.observe(8)
        assert a.bodies==b.bodies and a.time_ns==b.time_ns
        np.testing.assert_array_equal(w.data.qpos,other.data.qpos)
        np.testing.assert_array_equal(w.data.qvel,other.data.qvel)
    assert a.preview!=b.preview
    assert w.model.nbody==2
    for obj in cfg["objects"]:
        if obj["role"]=="Visual Only":
            assert obj["id"] not in {w.model.geom(i).name for i in range(w.model.ngeom)}
        elif obj["shape"]=="box":
            np.testing.assert_allclose(w.model.geom(obj["id"]).size,np.array(obj["size_m"])*.5)

@pytest.mark.engine
@pytest.mark.parametrize("renderer",["mobile","forward_plus"])
def test_imported_lit_surface(tmp_path,renderer):
    # Synthetic layout, same GLBs and lighting profile as the playable room.
    raw=json.loads(STUDIO.read_bytes())
    raw["preview"]=dict(position_m=[.125,-.25,.75],target_m=[3.,-.25,.75])
    objects=[]
    for asset,x,y,z in [("brick",1.147,-.18,.714),("drum",1.392,-.353,.8),
                        ("sample",1.839,-.224,.821),("brick",2.4,-.696,.712)]:
        obj=next(o.copy() for o in raw["objects"] if o.get("asset")==asset)
        obj.update(position_m=[x,y,z],quat_xyzw=[0,0,0,1])
        if len(objects)==3:
            obj.update(id="extra",instance_id=32769)
        objects.append(obj)
    raw["objects"]=objects
    f=tmp_path/"fixture.json"
    f.write_text(json.dumps(raw))
    cfg=scene.load(f)
    w=World(cfg)
    ids=np.zeros((480,640),np.uint16)
    gt=np.full(ids.shape,np.inf)
    for obj in objects:
        x,y,z=obj["position_m"]
        t=glb_triangles(obj["asset"])+[-y,z,-x]
        depth=raster(t,640,480)
        ids[depth<gt]=obj["instance_id"]
        np.minimum(gt,depth,out=gt)
    gt[ids==0]=0
    with connect(cfg,worker=True,renderer=renderer,timeout=15) as link:
        images,meta=capture(link,w.observe(),config(cfg,renderer,"geometry"))
    bad=int(np.count_nonzero(ids!=images["instance_id"]))
    error=np.abs(images["depth"]-gt)
    rgb=images["rgb"]
    sky=rgb[0,0]
    mask_bad=np.count_nonzero(np.any(rgb!=sky,axis=-1)!=(ids!=0))
    print("C_GLB",renderer,"valid",np.count_nonzero(ids),"ID",bad,"RGB",mask_bad,"Z mm",error.max()*1e3)
    assert bad==0 and mask_bad==0 and len(np.unique(ids))==5
    assert error.max()<=5e-5

def display_check(path,im,mode):
    root=np.array(Image.open(path))
    assert root.shape[:2]==(1080,1920)
    screen=root[60:1020,320:1600,:3]
    if mode==0:
        expected=im["rgb"]
    elif mode==2:
        i=im["instance_id"].astype(int)
        expected=(.17+.83*(i[...,None]*[73,137,191]%251)/250)*255
        expected[i==0]=0
    else:
        z=im["depth"]
        def smooth(a,b):
            t=np.clip((z/10-a)/(b-a),0,1)[...,None]
            return t*t*(3-2*t)
        f=smooth(0,.4)
        g=smooth(.35,1)
        expected=255*((1-g)*((1-f)*[1,.66,.16]+f*[.03,.76,.77])+g*[.05,.08,.24])
        expected[z==0]=0
    err=np.abs(screen.astype(float)-expected.repeat(2,0).repeat(2,1))
    # Integer RGB is exact. Display-only RD colour map is rounded to RGBA8.
    print("C_CANVAS",mode,"max display channel",err.max(),"bad",np.sum(err>(1 if mode else 0)))
    assert err.max()<=(1 if mode else 0)

@pytest.mark.engine
@pytest.mark.parametrize("renderer",["mobile","forward_plus"])
def test_shutter(tmp_path,renderer):
    cfg=scene.load(STUDIO)
    w=World(cfg)
    req=config(cfg,renderer,"paired")
    prepare(tmp_path,640*480*3,3,2**26)
    shots=[]
    poses=[]
    with connect(cfg,renderer=renderer,gameplay=True,timeout=20) as link:
        for i in range(19):
            mode=i//6
            moment=i%6
            snap=replace(w.observe(15),preview=tour(122+i*4))
            cfg_play=settings(True,"high",moment in (1,2,3,4),mode%3,moment==4,
                              tmp_path/f"{mode}.png" if moment==3 else "")
            info,shot,times=frame(link,snap,req,cfg_play)
            assert info["shown"]["mounted"]==cfg_play["mounted"]
            if moment==3:
                poses.append(snap)
            if moment==4:
                im,meta=shot
                assert meta["tag"]["simulation_tick"]==str(poses[-1].simulation_tick)
                assert meta["tag"]["request_id"]==str(i)
                assert meta["presented"]["mode"]==mode
                display_check(tmp_path/f"{mode}.png",im,mode)
                stored,_=commit(tmp_path,f"frame{mode}",im,meta,2**25,metrics=times)
                np.testing.assert_array_equal(stored["instance_id"],im["instance_id"])
                shots.append(shot)
            else:
                assert shot is None
            assert info["reads"]==3*len(shots)
    assert len(shots)==3 and info["recording_reads"]==3
    with connect(cfg,worker=True,renderer=renderer,timeout=20) as link:
        for pose,(im,meta) in zip(poses,shots):
            ref,m=capture(link,pose,req)
            for k in ["K","profile","T_optical_from_world","time_ns"]:
                assert meta[k]==m[k]
            for k in ref:
                count=np.count_nonzero(ref[k]!=im[k])
                print("C_PAIR",renderer,pose.simulation_tick,k,count)
                assert count==0

@pytest.mark.engine
@pytest.mark.parametrize("renderer",["mobile","forward_plus"])
def test_room_reference(renderer):
    # Inspect the actual workstation from a fixed +X direction, including bevels.
    from spike_c import camera
    cfg=scene.load(STUDIO)
    obj=next(o for o in cfg["objects"] if o.get("asset")=="sample")
    eye=np.array([-1.618,-1.019,1.048])
    snap=replace(World(cfg).observe(13),preview=camera(eye,eye+[1,0,0]))
    x,y,z=np.array(obj["position_m"])-eye
    gt=raster(glb_triangles("sample")+[.25-y,.75+z,-.125-x],640,480)
    # The raised checker tiles on the mat can occlude the very bottom bevel.
    mat=next(o for o in cfg["objects"] if o.get("asset")=="target")
    mx,my,mz=np.array(mat["position_m"])-eye
    mat_depth=raster(glb_triangles("target")+[.25-my,.75+mz,-.125-mx],640,480)
    mask=gt<mat_depth
    with connect(cfg,worker=True,renderer=renderer,timeout=20) as link:
        im,_=capture(link,snap,config(cfg,renderer,"production"))
    bad=int(np.count_nonzero(mask!=(im["instance_id"]==65535)))
    blocked=np.isfinite(gt)&~mask
    assert np.all(im["instance_id"][blocked]==mat["instance_id"])
    assert np.all(np.abs(im["depth"][blocked]-mat_depth[blocked])<=5e-5)
    print("C_OCCLUDED",blocked.sum())
    err=np.abs(im["depth"][mask]-gt[mask])
    v,u=np.where(mask)
    cloud=err*np.sqrt(1+((u+.5-320)/480)**2+((v+.5-240)/480)**2)
    print("C_ROOM",renderer,"target pixels",err.size,"wrong ID",bad,"max mm",err.max()*1000,
          "cloud mm",cloud.max()*1000)
    assert err.size>10000 and bad==0 and err.max()<=5e-5 and cloud.max()<=7e-5

@pytest.mark.engine
def test_stale_presented_frame(tmp_path,monkeypatch):
    cfg=scene.load(STUDIO)
    w=World(cfg)
    req=config(cfg,"forward_plus","retained")
    with connect(cfg,renderer="forward_plus",gameplay=True,timeout=20) as link:
        frame(link,w.observe(),req,settings(True,mounted=True))
        original=link._exchange
        def change(msg,limit):
            received=original(msg,limit)
            received["shot"]["sensor"]["passes"]["depth"]["tag"]["simulation_tick"]="1024"
            return received
        monkeypatch.setattr(link,"_exchange",change)
        from core.ipc import ProtocolError
        with pytest.raises(ProtocolError,match="stale"):
            _,shot,_=frame(link,w.observe(2),req,settings(True,mounted=True,trigger=True))
            commit(tmp_path,"bad",*shot,2**24)
        assert not list(tmp_path.iterdir()) and link.last_tick==0

