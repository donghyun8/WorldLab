"""Offline converter for DOFBOT_Pro_V24. Run as python -m assets.dofbot_usd SOURCE.usd."""
import argparse
from pathlib import Path
import hashlib
import json
import struct
import numpy as np
import fast_simplification as fs
from pxr import Usd, UsdGeom, UsdPhysics, Gf
from core.transforms import B

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT/"godot/models/dofbot"
C = np.eye(4)
C[:3,:3] = B


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quat(q):
    a = np.array([q.GetReal(), *q.GetImaginary()])
    return (a / np.linalg.norm(a)).tolist()


def write_glb(path, parts):
    """GLB 2.0 with local metre geometry, vertex colour and link pivots."""
    binary = bytearray()
    views, accessors, meshes, nodes, roots = [], [], [], [], []
    ids = {name:i for i,(name,*_) in enumerate(parts)}
    for i,(name,parent,local,attributes) in enumerate(parts):
        node = dict(name=name,mesh=i,matrix=(C@local@C.T).T.flatten().tolist())
        children = [ids[child] for child,p,*_ in parts if p==name]
        if children:
            node["children"] = children
        if not parent:
            roots.append(i)
        nodes.append(node)
        fields = {}
        for key,x in zip(("POSITION","NORMAL","COLOR_0","TEXCOORD_0"), attributes):
            arr = np.ascontiguousarray(x, dtype="<f4")
            k = len(views)
            fields[key] = k
            info = dict(bufferView=k, componentType=5126, count=len(arr), type="VEC"+str(arr.shape[1]))
            if key=="POSITION":
                info.update(min=arr.min(0).tolist(),max=arr.max(0).tolist())
            accessors.append(info)
            views.append(dict(buffer=0,byteOffset=len(binary),byteLength=arr.nbytes,target=34962))
            binary.extend(arr.tobytes())
        meshes.append(dict(name=name,primitives=[dict(attributes=fields,material=0)]))
    doc = dict(asset=dict(version="2.0",generator="WorldLab DOFBOT"),scene=0,scenes=[dict(nodes=roots)],
               nodes=nodes,meshes=meshes,buffers=[dict(byteLength=len(binary))],bufferViews=views,
               accessors=accessors,materials=[dict(pbrMetallicRoughness=dict(metallicFactor=.15,roughnessFactor=.48))])
    data = json.dumps(doc,separators=(",",":"),allow_nan=False).encode()
    data += b" "*(-len(data)%4)
    path.write_bytes(struct.pack("<4sIII4s",b"glTF",2,len(binary)+len(data)+28,len(data),b"JSON")+
                     data+struct.pack("<I4s",len(binary),b"BIN\0")+binary)


def weld(m):
    pts=np.array(m.GetPointsAttr().Get())
    v,inv=np.unique(pts,axis=0,return_inverse=True)
    f=inv.flatten()[np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)]
    return v,f

def components(v,f):
    link=np.arange(len(v))
    while True:
        prev=link.copy()
        a=link[f]
        np.minimum.at(link,a.ravel(),np.repeat(a.min(axis=1),3))
        link=link[link]
        if np.array_equal(prev,link):
            break
    return np.unique(link,return_inverse=True)[1]


def paint(name, size, center):
    # Millimetres. Separate brackets, housings, hubs and fasteners by connected shell.
    steel, dark, orange, white, teal = "8fa3ab","233349","ff8a24","f2eee5","178b93"
    d = max(size)
    if name=="DaBai_DCW2_Link":
        if d>75:
            return ("101d2d" if size[1]<1 else (white if size[1]>20 else dark))
        return teal if d>35 else "427d9e"
    if name=="base_link":
        if d>200: return teal
        if d>90: return white
        if d>60: return orange if size[2]>5 else dark
        if d>40 and center[2]<0: return dark
        return steel if d<10 or size[2]>35 else dark
    if d<12: return steel
    if name=="Arm1_Link": return orange if d>30 else dark
    if name in ("Arm2_Link","Arm3_Link"):
        if d>70: return white
        if 19<d<23: return orange
        return dark if d>25 else steel
    if name=="Arm4_Link": return orange if d>=48 else dark
    if name.startswith(("rlink","llink")):
        return dark if name.endswith("2") else (orange if name.endswith("3") else teal)
    return dark if name=="Arm5_Link" else steel


def surface(name,m,local):
    v,f = weld(m)
    v = v @ local[:3,:3].T + local[:3,3]
    if m.GetOrientationAttr().Get()!="rightHanded" or np.linalg.det(local[:3,:3])<0:
        raise ValueError("unexpected orientation")
    labels = components(v,f)[f[:,0]]
    out = []
    for k in np.unique(labels):
        index,ids = np.unique(f[labels==k],return_inverse=True)
        pts = v[index]*1000
        faces = ids.reshape(-1,3)
        size = np.ptp(pts,axis=0)
        tint = paint(name,size,pts.min(0)+size/2)
        # Keep thin gripper plates and small component silhouettes. Reduce threaded fasteners most.
        precision = name.startswith(("rlink","llink","Gripping","Arm5")) and size.max()>10
        if len(faces)>500 and not precision:
            target = max(128,int(len(faces)*(.025 if size.max()<12 else .24)))
            pts,faces = fs.simplify(pts,faces,target_count=target,agg=5)
        rgb = np.array(list(bytes.fromhex(tint)))/255
        rgb = np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
        xyz = (pts @ B.T / 1000)[faces]
        normal = np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
        length = np.linalg.norm(normal,axis=1)
        valid = length>1e-14
        xyz = xyz[valid].reshape(-1,3)
        normal = np.repeat(normal[valid]/length[valid,None],3,axis=0)
        out.append((xyz,normal,np.tile(rgb,(len(xyz),1)),np.tile([-5 if tint=="8fa3ab" else -1,0],(len(xyz),1))))
    attrs = tuple(np.concatenate(x) for x in zip(*out))
    reduced = attrs[0]@B
    bounds = lambda x: np.stack((x.min(0),x.max(0)))
    return attrs,dict(before=len(f),triangles=len(reduced)//3,bounds=bounds(v).tolist(),
                      aabb_delta_mm=float(np.abs(bounds(v)-bounds(reduced)).max()*1000))

def convert(path,output):
    stage=Usd.Stage.Open(str(path))
    root=stage.GetDefaultPrim()
    if (root.GetName()!="DOFBOT_Pro_V24" or UsdGeom.GetStageUpAxis(stage)!="Z" or
        UsdGeom.GetStageMetersPerUnit(stage)!=1 or UsdPhysics.GetStageKilogramsPerUnit(stage)!=1):
        raise ValueError("expected DOFBOT_Pro_V24 in Z-up metres/kg")
    cache=UsdGeom.XformCache()
    def world(p):
        return np.array(cache.GetLocalToWorldTransform(p)).T
    joints={}
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.Joint):
            continue
        parents=p.GetRelationship("physics:body0").GetTargets()
        child,=p.GetRelationship("physics:body1").GetTargets()
        a=lambda k:p.GetAttribute(k).Get()
        j=dict(name=p.GetName(),parent=parents[0].name if parents else None,
               rot0=quat(a("physics:localRot0")),rot1=quat(a("physics:localRot1")),
               offset=list(a("physics:localPos0")))
        assert not any(a("physics:localPos1"))
        if p.IsA(UsdPhysics.RevoluteJoint):
            j.update(axis=a("physics:axis"),limits=[a("physics:lowerLimit"),a("physics:upperLimit")],
                     initial=a("state:angular:physics:position"))
            if a("drive:angular:physics:type")=="acceleration":
                j["drive"]={k:a("drive:angular:physics:"+k) for k in ("stiffness","damping","maxForce")}
            else:
                key="physxMimicJoint:rotZ:"
                ref,=p.GetRelationship(key+"referenceJoint").GetTargets()
                assert a(key+"offset")==0
                j.update(mimic=ref.name,ratio=-a(key+"gearing"))
        joints[child.name]=j

    DEST.mkdir(exist_ok=True,parents=True)
    parts=[]
    links=[]
    for p in stage.Traverse():
        if not p.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        name=p.GetName()
        j=joints[name]
        a=lambda k:p.GetAttribute("physics:"+k).Get()
        rel=np.linalg.inv(world(p))
        meshes=[x for x in Usd.PrimRange(p,Usd.TraverseInstanceProxies()) if x.IsA(UsdGeom.Mesh)]
        vis,=[x for x in meshes if "/visuals/" in str(x.GetPath())]
        col,=[x for x in meshes if "/collisions/" in str(x.GetPath())]
        vm=UsdGeom.Mesh(vis)
        assert vm.ComputeVisibility()!="invisible" and vm.ComputePurpose()!="guide"
        assert np.all(np.array(vm.GetFaceVertexCountsAttr().Get())==3)
        attrs,stats=surface(name,vm,rel@world(vis))
        collision=UsdGeom.Mesh(col)
        hull=np.unique(np.array(collision.GetPointsAttr().Get()),axis=0)
        mat=rel@world(col)
        hull=hull@mat[:3,:3].T+mat[:3,3]
        # Sample support points of the native collision mesh for a light convex proxy.
        t=np.arange(192)+.5
        z=1-2*t/len(t)
        r=np.sqrt(1-z*z)
        axis=np.column_stack((r*np.cos(t*2.39996323),r*np.sin(t*2.39996323),z))
        axis=np.vstack((axis,np.eye(3),-np.eye(3)))
        cloud=hull[np.unique(np.argmax(hull@axis.T,axis=0))]
        file=DEST/(name.lower()+".glb")
        write_glb(file,[(name,None,np.eye(4),attrs)])
        local=world(p)
        if j["parent"]:
            local=np.linalg.inv(world(root.GetChild(j["parent"])))@local
        parts.append((name,j["parent"],local,attrs))
        entry=dict(name=name,joint=j,mass=a("mass"),center=list(a("centerOfMass")),
                   inertia=list(a("diagonalInertia")),principal=quat(a("principalAxes")),
                   initial_pose=world(p).tolist(),cloud=cloud.tolist(),file=file.name,
                   sha256=sha(file),instance_id=1100+len(parts),**stats)
        cam=p.GetChild("RGBD_Camera")
        if cam:
            entry["camera"]=(rel@world(cam)).tolist()
        links.append(entry)
        print(name,stats["before"],stats["triangles"],round(stats["aabb_delta_mm"],5))
    assert len(parts)==14
    robot=dict(source=path.name,source_sha256=sha(path),links=links)
    (DEST/"robot.json").write_text(json.dumps(robot,indent=2,allow_nan=False),encoding="utf8")
    write_glb(output,parts)
    print("TOTAL",sum(x["before"] for x in links),sum(x["triangles"] for x in links),sha(output))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("usd",type=Path)
    ap.add_argument("--out",type=Path,default=Path("DOFBOT-Pro.glb"))
    args=ap.parse_args()
    convert(args.usd,args.out)

