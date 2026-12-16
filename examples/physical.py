"""python -m examples.physical runs/physical"""
import sys
from sdk.physical import Lab
from sdk.physical_episode import record, audit


def main(out):
    lab = Lab()
    lab.edit("spinner",mass=.14,friction=[.45,.002,.0001],rotation=[0,0,.1])
    # Small external torque about the body COM in world coordinates, then release.
    plan = [(20,{"spinner":[0,0,0,0,0,.001]})]+[(10,{})]*28+[(100,{})]*7
    path = record(out,plan,lab.cfg)
    print(path,audit(path),"verified observations")


if __name__=="__main__":
    main(sys.argv[1])
