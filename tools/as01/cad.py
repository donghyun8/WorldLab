"""Independent reference stock in mm. Optional fixture authoring only."""

import sys

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt
from OCP.StlAPI import StlAPI_Writer

stock = BRepPrimAPI_MakeBox(gp_Pnt(-20, -22, 0), 40, 44, 32).Shape()
slot = BRepPrimAPI_MakeBox(gp_Pnt(-21, -12, 8), 42, 24, 25).Shape()
part = BRepAlgoAPI_Cut(stock, slot).Shape()
BRepMesh_IncrementalMesh(part, 0.01)
writer = StlAPI_Writer()
writer.ASCIIMode = True
if not writer.Write(part, sys.argv[1]):
    raise RuntimeError("STL export")
