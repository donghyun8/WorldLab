"""Offline USD inspection in two independent USD providers. No engine imports."""
import json
import sys
from itertools import product
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inspect(path, author):
    if author:
        import usdex.core
        require(usdex.core.version() == "3.1.0", "USD Exchange version")
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    require(Usd.GetVersion() == ((0, 26, 8) if author else (0, 26, 11)), "USD ABI")
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    require(str(root.GetPath()) == "/Block" and root.IsA(UsdGeom.Xform), "block root")
    require(all(stage.HasAuthoredMetadata(k) for k in ("upAxis","metersPerUnit","kilogramsPerUnit"))
            and UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1
            and UsdPhysics.GetStageKilogramsPerUnit(stage) == 1, "expected explicit Z-up, m, kg")
    v = root.GetVariantSet("MuJoCo")
    require(v.GetVariantSelection() == "Disabled" and set(v.GetVariantNames()) == {"Disabled","Enabled"},
            "neutral variant default")
    body = stage.GetPrimAtPath("/Block/Body")
    require(not body.GetAttribute("mjc:condim"), "runtime data leaked into neutral stage")
    stage.SetEditTarget(stage.GetSessionLayer())
    v.SetVariantSelection("Enabled")
    layer = (path.parent/"runnables/physics/mujoco.usda").resolve()
    require({Path(x.realPath).resolve() for x in stage.GetUsedLayers() if x.realPath}
            == {path.resolve(), layer}, "unexpected USD dependency or unresolved payload")
    prims = {str(p.GetPath()):p for p in stage.TraverseAll()}
    require(set(prims) == {"/Block", "/Block/Body", "/Block/Material", "/Block/Material/Surface"},
            "only the single P1-B prop is supported")
    allowed = {
        "/Block": ({"PhysicsMassAPI","PhysicsRigidBodyAPI","SemanticsLabelsAPI:class",
                    "SemanticsLabelsAPI:wikidata_qcode"},
                   {"physics:mass","physics:diagonalInertia","physics:centerOfMass",
                    "physics:principalAxes","physics:rigidBodyEnabled","semantics:labels:class",
                    "semantics:labels:wikidata_qcode"}),
        "/Block/Body": ({"MaterialBindingAPI","PhysicsCollisionAPI","PhysicsMeshCollisionAPI",
                         "MjcCollisionAPI","MjcMeshCollisionAPI"},
                        {"extent","points","normals","subdivisionScheme","faceVertexCounts",
                         "faceVertexIndices","material:binding","physics:approximation","mjc:condim",
                         "mjc:group","mjc:inertia","mjc:maxhullvert","mjc:solref","mjc:solimp"}),
        "/Block/Material": ({"SemanticsLabelsAPI:material","PhysicsMaterialAPI","MjcMaterialAPI"},
                            {"outputs:surface","physics:dynamicFriction","semantics:labels:material",
                             "mjc:rollingfriction","mjc:torsionalfriction"}),
        "/Block/Material/Surface": ({"NodeDefAPI"},{"info:id","inputs:diffuseColor","outputs:surface"})}
    for key,p in prims.items():
        op = p.GetMetadata("apiSchemas")
        schemas = set(op.GetAppliedItems()) if op else set()
        props = {str(a.GetName()) for a in p.GetAuthoredProperties()}
        api, names = allowed[key]
        require(schemas == api and props == names and p.IsActive() and not p.IsInstance()
                and not any(a.GetNumTimeSamples() for a in p.GetAuthoredAttributes()),
                f"{key}: unsupported or missing schemas/attributes {schemas ^ api}, {props ^ names}")
    def attr(p,key,kind=None):
        a=p.GetAttribute(key)
        require(a and a.HasAuthoredValueOpinion() and not a.GetConnections()
                and (kind is None or str(a.GetTypeName()) == kind), f"{p.GetPath()}.{key}")
        return a.Get()
    require(attr(root,"physics:rigidBodyEnabled") and list(attr(root,"physics:centerOfMass"))==[0]*3
            and attr(root,"physics:principalAxes").GetReal()==1
            and not any(attr(root,"physics:principalAxes").GetImaginary()), "centered uniform prop only")
    require(body.IsA(UsdGeom.Mesh) and attr(body,"physics:approximation")=="convexHull"
            and attr(body,"mjc:inertia","token")=="convex" and attr(body,"mjc:maxhullvert","int")==-1
            and attr(body,"mjc:group","int")==0 and attr(body,"subdivisionScheme")=="none",
            "expected unreduced convex hull")
    points = [tuple(p) for p in attr(body,"points")]
    extent = [tuple(p) for p in attr(body,"extent")]
    require(len(points)==8 and all(x>0 for x in extent[1]) and
            extent[0]==tuple(-x for x in extent[1]) and
            set(points)==set(product(*zip(*extent))), "expected eight centered box corners")
    require(list(attr(body,"faceVertexCounts"))==[3]*12, "expected 12 triangles")
    indices=list(attr(body,"faceVertexIndices"))
    require(len(indices)==36 and all(0<=i<8 for i in indices), "triangle indices")
    faces={}
    for i in range(0,36,3):
        t=[points[k] for k in indices[i:i+3]]
        axes=[j for j in range(3) if len({p[j] for p in t})==1]
        require(len(set(t))==3 and len(axes)==1,"non-planar box face")
        j,=axes
        a,b,c=t
        u,w=(j+1)%3,(j+2)%3
        require(((b[u]-a[u])*(c[w]-a[w])-(c[u]-a[u])*(b[w]-a[w]))*a[j]>0,"winding")
        faces.setdefault((j,a[j]),[]).append(set(t))
    require(len(faces)==6,"incomplete box")
    for (j,_),pair in faces.items():
        require(len(pair)==2 and len(pair[0]|pair[1])==4,"invalid face coverage")
        a,b=pair[0]&pair[1]
        require(sum(x!=y for x,y in zip(a,b))==2,"overlapping triangles")
    material,_=UsdShade.MaterialBindingAPI(body).ComputeBoundMaterial()
    mat=material.GetPrim()
    shader=material.ComputeSurfaceSource()[0].GetPrim()
    require(attr(shader,"info:id")=="UsdPreviewSurface","unsupported shader")
    color=attr(shader,"inputs:diffuseColor","color3f")
    require(all(0<=c<=1 for c in color),"gamut")
    def srgb(c):
        return round(255*(12.92*c if c<=.0031308 else 1.055*c**(1/2.4)-.055))
    semantic,=attr(root,"semantics:labels:class")
    require(semantic=="payload","unexpected role")
    import struct
    def float32(x):
        return struct.unpack("f",struct.pack("f",x))[0]
    info=stage.GetRootLayer().customLayerData["SimReady_Metadata"]
    require(float32(info["mass"])==attr(root,"physics:mass","float")
            and list(info["asset_extents"])==[2*x for x in extent[1]], "package and physics disagree")
    return dict(size_m=[2*x for x in extent[1]], mass_kg=attr(root,"physics:mass","float"),
                diagonal=list(attr(root,"physics:diagonalInertia","float3")),
                friction=[attr(mat,"physics:dynamicFriction","float"),attr(mat,"mjc:torsionalfriction","double"),
                          attr(mat,"mjc:rollingfriction","double")],
                contact=dict(condim=attr(body,"mjc:condim","int"),
                             solref=list(attr(body,"mjc:solref","double[]")),
                             solimp=list(attr(body,"mjc:solimp","double[]"))),
                semantic=semantic,color=bytes(map(srgb,color)).hex())


if __name__=="__main__":
    result=inspect(Path(sys.argv[1]), sys.argv[2]=="author")
    Path(sys.argv[3]).write_text(json.dumps(result, allow_nan=False,sort_keys=True))
