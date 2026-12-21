"""CLI for the supervised Phase B job, with an explicit same-job resume."""

import argparse
import ctypes
import json
import os
from dataclasses import asdict
from pathlib import Path
from time import monotonic, sleep

import psutil

from sdk.jobs import Manager
from sdk.layout import Patch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    parser.add_argument("--resume")
    args = parser.parse_args()
    options = json.loads(args.request.read_bytes())["options"]
    if not args.resume:
        options["patch"] = asdict(Patch())
    os.environ["WORLDLAB_BATCH"] = "1"
    mgr = Manager()
    state = ctypes.windll.kernel32.SetThreadExecutionState
    state.argtypes = [ctypes.c_uint32]
    state.restype = ctypes.c_uint32
    if not state(0x80000001):
        raise ctypes.WinError()
    try:
        print(
            "System required. Available GiB",
            psutil.virtual_memory().available / 2**30,
            flush=True,
        )
        job = mgr.start("reinforce", options=options, resume_id=args.resume)
        print(job, flush=True)
        last = 0
        while not mgr.future.done():
            if monotonic() - last > 30:
                print(
                    mgr.message,
                    round(psutil.virtual_memory().available / 2**30, 2),
                    "GiB free",
                    flush=True,
                )
                last = monotonic()
            sleep(0.5)
        result = mgr.finish()
        print(job.name, result, flush=True)
        if result != "SUCCEEDED":
            raise SystemExit(1)
    finally:
        state(0x80000000)
        mgr.close()


if __name__ == "__main__":
    main()
