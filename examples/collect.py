"""Run from the project root with python -m examples.collect examples/orbit.json."""
import argparse
import json
from pathlib import Path
import signal
from sdk.capture import Collection, Plan, audit, replay
from sensors.collection import visible


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path,help="plan JSON or a previous collection folder")
    parser.add_argument("--out",type=Path,default=Path("captures/collections"))
    parser.add_argument("--layout",type=Path)
    options=parser.add_mutually_exclusive_group()
    options.add_argument("--replay",action="store_true")
    options.add_argument("--recover",action="store_true",help="offline only, after producer exits")
    options.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    if args.recover:
        print(audit(args.source,recover=True))
    else:
        if args.replay:
            job=replay(args.source,args.out)
        else:
            plan=Plan(**json.loads(args.source.read_bytes()))
            job=Collection(plan,args.out,args.layout,preview=args.preview)
        signal.signal(signal.SIGINT,lambda *_:job.stop())
        print("Output",job.root,"upper bound MiB",round(job.plan.estimate/2**20,2),flush=True)
        result=job.run()
        print(result["state"],result["committed"],"frames",round(result["fps"],2),"fps",result["errors"])
        if result["committed"]:
            f=min(x for x in (job.root/"frames").iterdir() if x.name.isdecimal())
            print(job.plan.target,visible(f)[job.plan.target])
        if result["state"] not in ("complete","preview"):
            raise SystemExit(1)
