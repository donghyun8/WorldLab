"""Read the generated prop with both isolated OpenUSD distributions."""

import json
import sys
from pathlib import Path


def read(path, author):
    if author:
        import usdex.core

        if usdex.core.version() != "3.1.0":
            raise ValueError("USD Exchange version")
    from pxr import Usd, UsdGeom, UsdPhysics

    if Usd.GetVersion() != ((0, 26, 8) if author else (0, 26, 11)):
        raise ValueError("USD provider")
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    variant = root.GetVariantSet("MuJoCo")
    if (
        UsdGeom.GetStageUpAxis(stage) != "Z"
        or UsdGeom.GetStageMetersPerUnit(stage) != 1
        or UsdPhysics.GetStageKilogramsPerUnit(stage) != 1
        or variant.GetVariantSelection() != "Disabled"
    ):
        raise ValueError("units or variant")
    stage.SetEditTarget(stage.GetSessionLayer())
    variant.SetVariantSelection("Enabled")

    def attr(p, k):
        a = p.GetAttribute(k)
        if not a or not a.HasAuthoredValueOpinion():
            raise ValueError(k)
        return a.Get()

    def shape(p):
        if (
            any(n != 3 for n in attr(p, "faceVertexCounts"))
            or UsdGeom.Xformable(p).GetOrderedXformOps()
        ):
            raise ValueError("expected baked triangles")
        i = list(attr(p, "faceVertexIndices"))
        return {
            "vertices": list(map(list, attr(p, "points"))),
            "faces": [i[j : j + 3] for j in range(0, len(i), 3)],
        }

    visual = shape(root.GetChild("Visual"))
    hulls = []
    contact = None
    for p in root.GetChildren():
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if (
            attr(p, "physics:approximation") != "convexHull"
            or attr(p, "mjc:maxhullvert") != -1
            or attr(p, "visibility") != "invisible"
        ):
            raise ValueError("collision mesh")
        c = {
            "condim": attr(p, "mjc:condim"),
            "solref": list(attr(p, "mjc:solref")),
            "solimp": list(attr(p, "mjc:solimp")),
        }
        if contact and c != contact:
            raise ValueError("mixed contacts")
        contact = c
        hulls.append(shape(p))
    if not hulls:
        raise ValueError("missing collider")
    q = attr(root, "physics:principalAxes")
    material = root.GetChild("Material")
    color = attr(material.GetChild("Surface"), "inputs:diffuseColor")
    rgb = bytes(
        round(255 * (12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055))
        for x in color
    )
    return {
        **(
            {"surface": str(attr(material, "semantics:labels:material")[0])}
            if root.GetName() == "Payload"
            else {}
        ),
        "visual": visual,
        "hulls": hulls,
        "contact": contact,
        "color": rgb.hex(),
        "friction": [
            attr(material, k)
            for k in (
                "physics:dynamicFriction",
                "mjc:torsionalfriction",
                "mjc:rollingfriction",
            )
        ],
        "com": list(attr(root, "physics:centerOfMass")),
        "axes": [q.GetReal(), *q.GetImaginary()],
        "mass": attr(root, "physics:mass"),
        "diagonal": list(attr(root, "physics:diagonalInertia")),
    }


if __name__ == "__main__":
    Path(sys.argv[3]).write_text(
        json.dumps(
            read(Path(sys.argv[1]), sys.argv[2] == "author"),
            sort_keys=True,
            allow_nan=False,
        )
    )
