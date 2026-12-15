"""Transport fault injection, distinct from the windowed engine tests."""
import json
import socket
import threading
import time
from dataclasses import replace

import pytest

from core import scene
from core.ipc import Link, ProtocolError
from physics.world import World


@pytest.fixture
def pair():
    config = scene.load()
    client, peer = socket.socketpair()
    with client, peer:
        yield Link(client, config, .12), peer, World(config).observe()


def test_no_reply_deadline(pair):
    link, peer, snapshot = pair
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        link.apply(snapshot)
    elapsed = time.monotonic() - started
    print("no-reply deadline_s", elapsed)
    assert .10 < elapsed < 1
    assert link.last_tick == -1 and link.sock.fileno() == -1


def test_drip_does_not_extend_deadline(pair):
    link, peer, snapshot = pair

    def drip():
        for _ in range(20):
            try:
                peer.sendall(b" ")
            except OSError:
                return
            time.sleep(.03)

    thread = threading.Thread(target=drip)
    thread.start()
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        link.apply(snapshot)
    elapsed = time.monotonic() - started
    thread.join(timeout=1)
    assert elapsed < .5 and link.last_tick == -1
    print("partial-reply deadline_s", elapsed)


@pytest.mark.parametrize("payload,error", [(b"not-json\n", ValueError), (b"\xff\n", UnicodeError),
                                           (b"{}\n{}\n", ProtocolError), (b"[]\n", ProtocolError),
                                           (b'{"tag":', ConnectionError)])
def test_invalid_reply(pair, payload, error):
    link, peer, snapshot = pair
    peer.sendall(payload)
    peer.shutdown(socket.SHUT_WR)
    with pytest.raises(error):
        link.apply(snapshot)
    assert link.last_tick == -1 and link.sock.fileno() == -1


@pytest.mark.parametrize("key", ["request_id", "simulation_tick", "scene_revision"])
def test_wrong_tag(pair, key):
    link, peer, snapshot = pair
    tag = {"request_id": "1", "simulation_tick": "0", "scene_revision": "1"}
    tag[key] = "99"
    peer.sendall(json.dumps({"tag": tag}).encode() + b"\n")
    with pytest.raises(ProtocolError, match="mismatched"):
        link.apply(snapshot)
    assert link.last_tick == -1 and link.sock.fileno() == -1


def test_stale_input(pair):
    link, _, snapshot = pair
    with pytest.raises(ProtocolError, match="stale"):
        link.apply(replace(snapshot, scene_revision=0))
    assert link.last_tick == -1 and link.serial == 0


def test_missing_geometry_in_tagged_reply(pair):
    link, peer, snapshot = pair
    pose = dict(origin=[0, 0, 0], columns=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    tag = {"request_id": "1", "simulation_tick": "0", "scene_revision": "1"}
    nodes = {obj["id"]: dict(pose, size=[1, 1, 1]) for obj in link.scene["objects"]}
    peer.sendall(json.dumps(dict(tag=tag, nodes=nodes, preview=pose, gpu="mock", draw=1)).encode() + b"\n")
    with pytest.raises(ProtocolError, match="incomplete marker"):
        link.apply(snapshot)
    assert link.last_tick == -1 and link.sock.fileno() == -1
