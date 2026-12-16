"""Run from project root with python -m examples.robot [--record captures/omx]."""
import argparse
from pathlib import Path

from sdk.manipulator import Manipulator, trajectory
from sdk.robot_episode import audit, record


def main(out=None):
    r = Manipulator()
    r.command(q=[0,.1,.1,1.2,0],grip=.45)
    r.advance()
    r.stop()
    print("Joint state",r.observe().joints,"torque",r.observe().torque)
    r.resume()
    r.command(xyz=[-.87,-1.19,1.025])
    r.advance()
    r.reset()
    previous = None
    for phase,q,g in trajectory(r):
        r.command(q,g)
        r.advance()
        if phase!=previous:
            s = r.observe("wrist")
            print(r.tick,phase,"TCP",s.tcp.position_m,"opening",r.opening(),"contacts",r.data.ncon)
            previous = phase
    if out:
        path = record(out,camera="wrist")
        print(path,audit(path))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record",type=Path)
    main(parser.parse_args().record)
