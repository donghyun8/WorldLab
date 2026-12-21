"""Real Windows tree, two generations plus any venv launchers, measured by WDDM."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from sdk.gpu_monitor import Monitor
from sdk.win_job import ProcessTree, in_job

pytestmark = [
    pytest.mark.engine,
    pytest.mark.skipif(os.name != "nt", reason="Windows Job Object"),
]


def until(fn, timeout=40):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = fn()
        if result:
            return result
        time.sleep(0.05)
    raise TimeoutError("process or counter")


def test_nested():
    with ProcessTree() as parent, ProcessTree() as child:
        p = child.start(
            [sys.executable, "-c", "import time;time.sleep(60)"], outer=parent
        )
        assert in_job(int(p._handle), parent.handle) and in_job(
            int(p._handle), child.handle
        )
        print("runner nested", in_job(), "inner", child.active(), flush=True)
        child.kill()
        assert p.wait(5) != 0
        until(lambda: parent.active() == child.active() == 0)


@pytest.mark.parametrize("kind", ["graceful", "timeout", "close"])
def test_cuda_descendants(tmp_path, kind):
    if not __import__("torch").cuda.is_available():
        pytest.skip("requires CUDA")
    with Monitor() as monitor, ProcessTree() as tree:
        before = until(lambda: monitor.latest)
        p = tree.start(
            [sys.executable, "-B", str(Path(__file__).resolve()), kind, str(tmp_path)]
        )
        ready = tmp_path / "ready"
        until(lambda: ready.exists() and ready.stat().st_size)
        worker, child = json.loads(ready.read_bytes())
        members = [
            psutil.Process(p.pid),
            *psutil.Process(p.pid).children(recursive=True),
        ]
        assert {worker, child} <= {m.pid for m in members}
        peak = until(
            lambda: (
                monitor.latest
                if monitor.latest["dedicated"].get(child, 0) >= 256 * 2**20
                else None
            )
        )
        (tmp_path / "cancel").touch()
        if kind == "timeout":
            with pytest.raises(subprocess.TimeoutExpired):
                p.wait(0.5)
            tree.kill()
        elif kind == "close":
            tree.close()
        code = p.wait(12)
        print("exit", code)
        # A closed kill-on-close Job can report zero. Require explicit completion.
        assert (tmp_path / "completed").exists() == (kind == "graceful")
        if kind != "close":
            assert (code == 0) == (kind == "graceful")
        gone, alive = psutil.wait_procs(members, timeout=5)
        assert not alive and len(gone) == len(members)
        if tree.handle:
            assert tree.active() == 0
        stop = time.time()

        def restored():
            sample = monitor.latest
            if sample["time"] > stop and all(
                sample["dedicated"].get(m.pid, 0) == 0 for m in members
            ):
                return sample

        after = until(restored, 12)
        print(
            kind,
            "pids",
            [m.pid for m in members],
            "alive",
            len(alive),
            "dedicated B",
            before["dedicated"].get(child, 0),
            peak["dedicated"][child],
            after["dedicated"].get(child, 0),
            "board MiB",
            *[s["used_mib"] for s in (before, peak, after)],
            flush=True,
        )
        assert (
            after["used_mib"] <= before["used_mib"] + 64
        )  # desktop allocation noise, separate from zero per-PID
        assert not monitor.error


if __name__ == "__main__":
    mode, folder = sys.argv[1:3]
    root = Path(folder)
    if len(sys.argv) == 3:
        subprocess.run(
            [sys.executable, "-B", __file__, mode, folder, str(os.getpid())], check=True
        )
        (root / "completed").touch()
    else:
        import torch

        tensor = torch.ones(64 * 1024 * 1024, device="cuda", dtype=torch.float32)
        torch.cuda.synchronize()
        (root / "ready").write_text(json.dumps([int(sys.argv[3]), os.getpid()]))
        while mode != "graceful" or not (root / "cancel").exists():
            time.sleep(0.05)
