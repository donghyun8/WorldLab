"""Windows process containment. The primary thread runs only after assignment."""

import ctypes as ct
import os
import subprocess
import time
from ctypes import wintypes as w

import psutil


class Limits(ct.Structure):
    _fields_ = [
        ("process_time", ct.c_int64),
        ("job_time", ct.c_int64),
        ("flags", w.DWORD),
        ("min_ws", ct.c_size_t),
        ("max_ws", ct.c_size_t),
        ("processes", w.DWORD),
        ("affinity", ct.c_size_t),
        ("priority", w.DWORD),
        ("scheduling", w.DWORD),
        ("io", ct.c_uint64 * 6),
        ("memory", ct.c_size_t * 4),
    ]


class Accounting(ct.Structure):
    _fields_ = [
        ("times", ct.c_int64 * 4),
        ("faults", w.DWORD),
        ("total", w.DWORD),
        ("active", w.DWORD),
        ("terminated", w.DWORD),
    ]


def api(name, restype, *args):
    fn = getattr(ct.WinDLL("kernel32", use_last_error=True), name)
    fn.argtypes = args
    fn.restype = restype
    return fn


def checked(value):
    if not value:
        raise ct.WinError(ct.get_last_error())
    return value


if os.name == "nt":
    H, D, P = w.HANDLE, w.DWORD, ct.c_void_p
    create = api("CreateJobObjectW", H, P, w.LPCWSTR)
    configure = api("SetInformationJobObject", w.BOOL, H, ct.c_int, P, D)
    query = api("QueryInformationJobObject", w.BOOL, H, ct.c_int, P, D, P)
    assign = api("AssignProcessToJobObject", w.BOOL, H, H)
    member = api("IsProcessInJob", w.BOOL, H, H, P)
    close_handle = api("CloseHandle", w.BOOL, H)
    open_thread = api("OpenThread", H, D, w.BOOL, D)
    resume = api("ResumeThread", D, H)
    terminate = api("TerminateJobObject", w.BOOL, H, w.UINT)


def in_job(process=-1, job=None):
    value = w.BOOL()
    checked(member(process, job, ct.byref(value)))
    return bool(value.value)


class ProcessTree:
    def __init__(self):
        if os.name != "nt":
            raise OSError("Windows Job Objects required")
        self.handle = checked(create(None, None))
        limits = Limits()
        limits.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        try:
            checked(configure(self.handle, 9, ct.byref(limits), ct.sizeof(limits)))
        except BaseException:
            self.close()
            raise

    def active(self):
        data = Accounting()
        checked(query(self.handle, 1, ct.byref(data), ct.sizeof(data), None))
        return data.active

    def start(self, cmd, *, outer=None, **kw):
        proc = subprocess.Popen(
            cmd,
            creationflags=subprocess.CREATE_NO_WINDOW | 4,  # CREATE_SUSPENDED
            stdin=subprocess.DEVNULL,
            **kw,
        )
        try:
            if outer:
                checked(assign(outer.handle, int(proc._handle)))
            checked(assign(self.handle, int(proc._handle)))
            if not in_job(int(proc._handle), self.handle):
                raise RuntimeError("worker outside containment")
            (tid,) = psutil.Process(proc.pid).threads()
            handle = checked(open_thread(2, False, tid.id))  # THREAD_SUSPEND_RESUME
            try:
                if resume(handle) != 1:
                    raise RuntimeError("worker resume failed")
            finally:
                close_handle(handle)
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        return proc

    def kill(self):
        checked(terminate(self.handle, 1))
        deadline = time.monotonic() + 10
        while self.active():
            if time.monotonic() >= deadline:
                raise TimeoutError("job did not drain")
            time.sleep(0.02)

    def close(self):
        if self.handle:
            checked(close_handle(self.handle))
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
