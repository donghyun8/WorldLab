"""One outstanding request per connection. Optional Spike B sensor payload."""
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
import socket
import subprocess
import time

from core.scene import visual

ROOT = Path(__file__).resolve().parents[1]
GODOT = ROOT / ".tools" / "Godot_v4.8-stable_win64.exe"
MAX_LINE = 1024 * 1024


class ProtocolError(ValueError):
    pass


def check_vector(v):
    if (not isinstance(v, list) or len(v) != 3
            or not all(type(x) in (int, float) and math.isfinite(x) for x in v)):
        raise ProtocolError("invalid vector")


def check_reply(reply, tag, objects, last_draw):
    if not isinstance(reply, dict) or reply.get("tag") != tag:
        raise ProtocolError("discarded mismatched revision, tick or request")
    nodes = reply.get("nodes")
    if not isinstance(nodes, dict) or nodes.keys() != {o["id"] for o in objects}:
        raise ProtocolError("incomplete visual scene")
    for node in [*nodes.values(), reply["preview"]]:
        check_vector(node["origin"])
        if len(node["columns"]) != 3:
            raise ProtocolError("invalid basis")
        for column in node["columns"]:
            check_vector(column)
    for obj in objects:
        node = nodes[obj["id"]]
        check_vector(node["size"])
        if "faces" in obj:
            corners = node.get("corners")
            if not isinstance(corners, list) or len(corners) != 24:
                raise ProtocolError("incomplete marker mesh")
            for local, point, color in corners:
                check_vector(local)
                check_vector(point)
                if color not in obj["faces"].values():
                    raise ProtocolError("unknown marker color")
    draw = reply.get("draw")
    if not reply.get("gpu") or type(draw) is not int or draw <= last_draw:
        raise ProtocolError("no new GPU draw")


class Link:
    def __init__(self, sock, scene, timeout):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self.sock = sock
        self.scene = scene
        self.timeout = timeout
        self.revision = scene["scene_revision"]
        self.serial = 0
        self.times = {}
        self.last_tick = -1
        self.last_draw = 0
        self.sensor_setup = None
        self.studio = False
        self.send_scene = True
        self.presented = None
        self.last_good = self.attempt = self.engine_pid = self.vram = None
        self.phase = "idle"
        self.failure = None

    def _exchange(self, message, max_reply=MAX_LINE):
        raw = json.dumps(message, allow_nan=False, separators=(",", ":")).encode() + b"\n"
        if len(raw) > MAX_LINE:
            raise ProtocolError("oversized message")
        deadline = time.perf_counter() + self.timeout
        self.sock.settimeout(self.timeout)
        start = time.perf_counter()
        self.phase = "send"
        self.sock.sendall(raw)
        self.phase = "receive_header"
        buf = bytearray()
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError("pose response deadline")
            self.sock.settimeout(remaining)
            chunk = self.sock.recv(65536)
            if time.perf_counter() >= deadline:
                raise TimeoutError("late pose response")
            if not chunk:
                raise ConnectionError("Godot disconnected before reply")
            buf.extend(chunk)
            if len(buf) > max_reply:
                raise ProtocolError("oversized reply")
            if b"\n" in chunk:
                if message.get("sensor", {}).get("binary"):
                    line, _, payload = buf.partition(b"\n")
                    if len(line) > MAX_LINE:
                        raise ProtocolError("oversized header")
                    response = json.loads(line)
                    self.phase = "validate_header"
                    self.received = response.get("tag")
                    if response.get("tag") != message["tag"]:
                        raise ProtocolError("wrong envelope tag")
                    if "play" in message["sensor"]:
                        if "shot" not in response:
                            if payload:
                                raise ProtocolError("unexpected preview data")
                            self.times = {"exchange_ms": (time.perf_counter()-start)*1000}
                            return response
                        parts = response["shot"]["sensor"]["passes"]
                    else:
                        parts = response["sensor"]["passes"]
                    keys = message["tag"]["modalities"]
                    groups = [parts]
                    cameras = message["tag"].get("cameras")
                    if cameras:
                        extra = response.get("additional", {})
                        if set(extra) != set(cameras[1:]):
                            raise ProtocolError("missing or unexpected camera")
                        groups.extend(extra[c]["passes"] for c in cameras[1:])
                    if any(set(group) != set(keys) for group in groups):
                        raise ProtocolError("missing modality")
                    buffers = [group[key] for group in groups for key in keys]
                    lengths = [part["bytes"] for part in buffers]
                    total = sum(lengths)
                    if min(lengths) <= 0 or total > max_reply or len(payload) > total:
                        raise ProtocolError("bad payload length")
                    offset = len(payload)
                    payload.extend(bytes(total-offset))
                    block = memoryview(payload)
                    self.phase = "receive_payload"
                    self.missing_bytes = total-offset
                    while offset < total:
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0:
                            raise TimeoutError("payload deadline")
                        self.sock.settimeout(remaining)
                        count = self.sock.recv_into(block[offset:])
                        if not count:
                            raise ConnectionError("truncated sensor payload")
                        offset += count
                        self.missing_bytes = total-offset
                    end = time.perf_counter()
                    if end >= deadline:
                        raise TimeoutError("late payload")
                    offset = 0
                    for part, n in zip(buffers, lengths):
                        part["data"] = block[offset:offset+n]
                        offset += n
                    self.times = {"exchange_ms": (end-start)*1000}
                    return response
                if not buf.endswith(b"\n") or buf.count(b"\n") != 1:
                    raise ProtocolError("unexpected extra reply")
                return json.loads(buf.decode("utf-8"))

    def enter_studio(self, scene, mode, *, notice=""):
        """Exchange only between committed frames, invalidating the previous display."""
        if not self.studio or self.phase != "committed_response" or self.presented is None or self.failure:
            raise ProtocolError("studio switch outside committed frame")
        self.serial += 1
        msg = dict(studio_enter=mode, last=self.last_good, serial=str(self.serial), notice=notice)
        try:
            if self._exchange(msg) != msg:
                raise ProtocolError("studio switch acknowledgement mismatch")
        except Exception:
            self.sock.close()
            raise
        # Keep serial and draw monotonic across worlds. The incoming world may
        # resume a different tick, so it always sends a complete scene first.
        self.scene = scene
        self.revision = scene["scene_revision"]
        self.last_good = self.presented = self.sensor_setup = None
        self.last_tick = -1
        self.send_scene = True
        self.phase = "idle"

    def poll_physics(self, ui):
        """Paused input only. Never advances the committed render transaction."""
        if self.presented is None or "physics" not in self.scene:
            raise ProtocolError("no physical presentation")
        self.serial += 1
        key = str(self.serial)
        try:
            reply = self._exchange(dict(physics_ui=ui,last=self.last_good,poll=key))
            if reply["last"]!=self.last_good or reply["poll"]!=key:
                raise ProtocolError("stale physical controls")
            self.phase = "committed_response"
            return reply["controls"]
        except Exception:
            self.sock.close()
            raise

    def reset(self, snapshot):
        if snapshot.scene_revision != self.revision + 1 or snapshot.simulation_tick != 0:
            raise ProtocolError("invalid reset")
        self.revision = snapshot.scene_revision
        self.presented = None
        self.last_tick = -1

    def apply(self, snapshot, *, sensor=None, decode=None):
        if snapshot.scene_revision != self.revision or snapshot.simulation_tick <= self.last_tick:
            raise ProtocolError("stale snapshot")
        self.serial += 1
        # Godot JSON numbers use doubles. Decimal strings preserve all int64 bits.
        tag = {"request_id": str(self.serial), "scene_revision": str(snapshot.scene_revision),
               "simulation_tick": str(snapshot.simulation_tick)}
        message = {"tag": tag, "poses": {b.name: b.pose.godot() for b in snapshot.bodies},
                   "preview": snapshot.preview.godot(engine_camera=True)}
        if self.send_scene:
            message["objects"] = [visual(obj) for obj in self.scene["objects"]]
        limit = MAX_LINE
        if sensor is not None:
            if decode is None or tag.keys() & sensor["tag"].keys():
                raise ProtocolError("invalid sensor request")
            tag.update(sensor["tag"])
            message["sensor"] = sensor
            # RGBA8 + R32F + R16UI as base64 plus the usual pose envelope.
            limit += 14 * sensor["width"] * sensor["height"] * len(tag.get("cameras", [None]))
        try:
            self.attempt = tag
            self.received = self.missing_bytes = None
            reply = self._exchange(message, limit)
            self.phase = "decode"
            t = time.perf_counter()
            if sensor is not None and "play" in sensor:
                info = reply["play"]
                shown = info["shown"]
                if (reply["tag"] != tag or shown["tag"] != tag or shown["draw"] != reply["draw"]
                        or reply["draw"] <= self.last_draw):
                    raise ProtocolError("stale presentation")
                if "shot" in reply:
                    old = self.presented
                    shot = reply["shot"]
                    if old is None or shot["presented"] != old[0] or not old[0]["mounted"]:
                        raise ProtocolError("wrong shutter frame")
                    check_reply(shot, old[0]["tag"], self.scene["objects"], self.last_draw-1)
                    if shot["draw"] != old[0]["draw"] or shot["preview"] != old[0]["pose"]:
                        raise ProtocolError("shutter pose mismatch")
            else:
                check_reply(reply, tag, self.scene["objects"], self.last_draw)
            value = decode(reply) if sensor is not None else reply
            self.times["decode_ms"] = (time.perf_counter()-t)*1000
        except Exception as exc:
            self.failure = dict(at_ns=time.time_ns(), exception=repr(exc), timeout=isinstance(exc, TimeoutError),
                                incomplete=True, phase=self.phase, missing_bytes=self.missing_bytes,
                                last_good=self.last_good, attempted=self.attempt, received=self.received,
                                engine_pid=self.engine_pid, last_engine_vram=self.vram)
            self.sock.close()  # No late reply can be consumed by a new session.
            raise
        self.send_scene = False
        self.last_good = tag
        self.phase = "committed_response"
        info = reply.get("sensor", reply.get("play", {}))
        self.engine_pid = info.get("pid")
        self.vram = info.get("vram_bytes", info.get("engine_bytes"))
        self.last_draw = reply["draw"]
        self.last_tick = snapshot.simulation_tick
        return value


@contextmanager
def connect(scene, timeout=3., startup_timeout=20., *, renderer=None, worker=False, gameplay=False, diagnostics=None, studio=False):
    exe = os.environ.get("GODOT_EXE", str(GODOT))
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        server.settimeout(startup_timeout)
        args = [exe, "--path", str(ROOT / "godot"), "--", str(server.getsockname()[1])]
        if renderer:
            args[1:1] = ["--rendering-method", renderer]
        if gameplay:
            args.append("studio" if studio else "gameplay")
            window = ["--resolution", "1920x1080", "--position", "0,0", "--borderless"]
            if studio:
                # Keep integration-test input separate from the user's active desktop.
                window = (["--fullscreen"] if os.environ.get("WORLDLAB_INTERACTIVE") == "1"
                          else ["--resolution", "1920x1080", "--position", "-10000,-10000", "--borderless"])
            args[1:1] = [*window, "--disable-vsync", "--max-fps", "144"]
        if worker:
            args[1:1] = ["--disable-vsync", "--resolution", "96x64"]
            if os.environ.get("WORLDLAB_INTERACTIVE") == "1":
                fps = "144" if os.environ.get("WORLDLAB_BATCH") == "1" else "60"
                args[1:1] = ["--max-fps", fps, "--borderless", "--position", "-10000,-10000", "--audio-driver", "Dummy"]
            args.append("worker")
        process = subprocess.Popen(args)
        fault = None
        try:
            sock, _ = server.accept()
            with sock:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                link = Link(sock, scene, timeout)
                link.studio = studio and gameplay
                try:
                    yield link
                finally:
                    if diagnostics and link.failure:
                        import psutil
                        fault = link.failure
                        fault.update(launcher_poll=process.poll(), python_rss=psutil.Process().memory_info().rss)
                        try:
                            engine = psutil.Process(link.engine_pid or process.pid)
                            fault.update(engine_status=engine.status(), engine_rss=engine.memory_info().rss)
                        except psutil.Error as e:
                            fault.update(engine_status=repr(e))
        finally:
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
                if fault:
                    fault["forced_cleanup"] = True
            if fault:
                fault.update(exit_code=process.returncode, launcher_pid=process.pid)
                with Path(diagnostics).open("a", encoding="utf8") as f:
                    print(json.dumps(fault), file=f)
