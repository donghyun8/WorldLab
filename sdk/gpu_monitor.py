"""Read WDDM dedicated bytes and adapter usage off the Studio main thread."""

import ctypes as ct
import subprocess
import threading
import time
from ctypes import wintypes as w


class Item(ct.Structure):
    _fields_ = [("name", w.LPCWSTR), ("status", w.DWORD), ("value", ct.c_int64)]


class Monitor:
    def __init__(self):
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="WDDM")
        self.latest = None
        self.error = None

    def _run(self):
        dll = ct.WinDLL("pdh")
        query = ct.c_void_p()
        counter = ct.c_void_p()
        try:
            if dll.PdhOpenQueryW(None, 0, ct.byref(query)) or dll.PdhAddEnglishCounterW(
                query, r"\GPU Process Memory(*)\Dedicated Usage", 0, ct.byref(counter)
            ):
                raise OSError("WDDM dedicated memory counter")
            while not self.stop.is_set():
                start = time.monotonic()
                if dll.PdhCollectQueryData(query):
                    raise OSError("WDDM sampling")
                size, count = w.DWORD(), w.DWORD()
                args = counter, 0x400, ct.byref(size), ct.byref(count)  # PDH_FMT_LARGE
                dll.PdhGetFormattedCounterArrayW(*args, None)
                buf = ct.create_string_buffer(size.value)
                code = dll.PdhGetFormattedCounterArrayW(*args, buf)
                if code:
                    if (
                        code & 0xFFFFFFFF == 0x800007D2
                    ):  # PDH_MORE_DATA on process arrival
                        self.stop.wait(0.5)
                        continue
                    raise OSError(f"PDH array {code}")
                usage = {}
                for row in ct.cast(buf, ct.POINTER(Item))[: count.value]:
                    if row.status in (0, 1) and row.name.startswith("pid_"):
                        pid = int(row.name.split("_")[1])
                        usage[pid] = usage.get(pid, 0) + row.value
                board, total = map(
                    int,
                    subprocess.check_output(
                        [
                            "nvidia-smi",
                            "-i",
                            "0",
                            "--query-gpu=memory.used,memory.total",
                            "--format=csv,noheader,nounits",
                        ],
                        creationflags=subprocess.CREATE_NO_WINDOW,
                        timeout=4,
                        text=True,
                    )
                    .strip()
                    .split(","),
                )
                self.latest = {
                    "time": time.time(),
                    "dedicated": usage,
                    "used_mib": board,
                    "total_mib": total,
                }
                self.stop.wait(max(0, 0.5 - (time.monotonic() - start)))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.error = repr(exc)
        finally:
            if query.value:
                dll.PdhCloseQuery(query)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(6)
