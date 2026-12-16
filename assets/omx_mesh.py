"""Convert the bundled ROBOTIS OMX-F binary STL links to Studio glTF. Apache-2.0, see omx/LICENSE."""
import json
from pathlib import Path
import struct

import numpy as np

from core.transforms import B

ROOT = Path(__file__).resolve().parent


def build():
    out = ROOT.parent/"godot/models/omx"
    out.mkdir(exist_ok=True)
    colors = ["243c4b","f07934","dae5e9","dae5e9","f07934","244456","318888","318888"]
    for file,color in zip(sorted((ROOT/"omx/omx_f").glob("*.stl")),colors,strict=True):
        stl = np.fromfile(file,dtype="(3,)f4,(3,3)f4,u2",offset=84)
        triangles = stl["f1"].astype(float)@B.T/1000
        normals = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        good = np.linalg.norm(normals,axis=1)>0
        normals = normals[good]
        normals /= np.linalg.norm(normals,axis=1,keepdims=True)
        points = triangles[good].reshape(-1,3)
        n = len(points)
        rgb = (np.array(list(bytes.fromhex(color)))/255)**2.2
        arrays = [points,normals.repeat(3,axis=0),np.tile(rgb,(n,1)),np.tile([-1.,0],(n,1)),np.arange(n)]
        doc = dict(asset=dict(version="2.0",copyright="ROBOTIS, Apache-2.0. WorldLab conversion"),
                   scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0)],
                   meshes=[dict(primitives=[dict(attributes=dict(POSITION=0,NORMAL=1,COLOR_0=2,TEXCOORD_0=3),indices=4)])],
                   accessors=[],bufferViews=[])
        data = bytearray()
        for i,a in enumerate(arrays):
            b = a.astype("<u4" if i==4 else "<f4")
            acc = dict(bufferView=i,componentType=5125 if i==4 else 5126,count=n,
                       type=["VEC3","VEC3","VEC3","VEC2","SCALAR"][i])
            if not i:
                acc.update(min=b.min(0).tolist(),max=b.max(0).tolist())
            doc["accessors"].append(acc)
            doc["bufferViews"].append(dict(buffer=0,byteOffset=len(data),byteLength=b.nbytes))
            data.extend(b.tobytes())
        doc["buffers"] = [dict(byteLength=len(data))]
        header = json.dumps(doc).encode()
        header += b" "*(-len(header)%4)
        (out/(file.stem+".glb")).write_bytes(struct.pack("<4sIII4s",b"glTF",2,28+len(header)+len(data),
            len(header),b"JSON")+header+struct.pack("<I4s",len(data),b"BIN\0")+data)


if __name__=="__main__":
    build()
