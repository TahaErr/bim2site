"""Tests of view_server.py, the viewer's engine-free web server (M3 Task 14): the fixes of the scratch viewer's review
(recon/viewer_compare.md section 2.2) row by row, each route's status codes, the page's text, and the pure parts
(number, moved, log_average, tone, to_jpeg, Exposure, Reads, host_allowed, median_exposure, row_labels and
look_choices). Servers bind 127.0.0.1 on ephemeral ports only."""
from __future__ import annotations

import ast
import copy
import glob
import json
import math
import os
import re
import socket
import struct
import sys
import threading
import time

import numpy as np
import pytest

import camera as C
import look
import view_server as V
from conftest import ISAAC_DIR, loaded_on_import, needs_node, run_node

ENGINE = ("isaacsim", "omni", "carb", "pxr")
LABELS = ["Sahne 1, bina tamamen beton", "Sahne 2"]
KINDS = [{"key": "group:browser", "label": "Şantiye nesneleri", "group": "browser", "on": True, "count": 40},
         {"key": "worker", "label": "işçi", "group": "browser", "on": True, "count": 12},
         {"key": "debris", "label": "moloz", "group": "browser", "on": True, "count": 28},
         {"key": "group:added", "label": "Eklenen nesneler", "group": "added", "on": True, "count": 9},
         {"key": "ladder", "label": "el merdiveni", "group": "added", "on": True, "count": 4},
         {"key": "cone", "label": "trafik konisi", "group": "added", "on": True, "count": 5},
         {"key": "dirt", "label": "zemin kiri", "group": "added", "on": True, "count": 8}]
LOOKS = [{"key": "realistic", "label": "Gerçekçi"}, {"key": "browser", "label": "Tarayıcıdaki gibi"}]
POSE0 = {"x": 1.0, "y": 2.0, "z": 3.0, "yaw_deg": 30.0, "pitch_deg": 20.0, "roll_deg": 0.0}
JSON_HEAD = b"POST /input HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"


# helpers

@pytest.fixture
def served():
    """start(shared, page=None) -> port: a Server of make_handler on 127.0.0.1 and an ephemeral port (PAGE when page is
    None), shut down after the test."""
    servers = []

    def start(shared, page=None):
        server = V.start_server(shared, V.PAGE.encode("utf-8") if page is None else page, ("127.0.0.1", 0))
        servers.append(server)
        return server.server_address[1]

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def exchange(port: int, data: bytes) -> tuple:
    """(status, headers {lower-case name: value}, body) of the server's reply to the raw request bytes data."""
    chunks = []
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(data)
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    head, _, body = b"".join(chunks).partition(b"\r\n\r\n")
    lines = head.decode("iso-8859-1").split("\r\n")
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        headers[name.strip().lower()] = value.strip()
    return int(lines[0].split()[1]), headers, body


def get(port: int, path: str, host: str = "127.0.0.1", extra: bytes = b"") -> tuple:
    return exchange(port, f"GET {path} HTTP/1.1\r\nHost: {host}\r\n".encode() + extra + b"\r\n")


def post(port: int, path: str, body, host: str = "127.0.0.1", ctype: str = "application/json",
         extra: bytes = b"") -> tuple:
    data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
    head = f"POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: {ctype}\r\nContent-Length: {len(data)}\r\n"
    return exchange(port, head.encode() + extra + b"\r\n" + data)


def snapshot(shared) -> dict:
    """Every field of shared but its lock, copied."""
    return copy.deepcopy({name: value for name, value in vars(shared).items() if name != "lock"})


def opened_shared(scene: int = 0) -> V.Shared:
    shared = V.Shared(LABELS, scene)
    shared.opened(scene, KINDS, LOOKS, "realistic")
    return shared


# the module

def test_constants():
    assert (V.HOST, V.PORT, V.MAX_BODY, V.MAX_DRAG, V.KEYS, V.REQUEST_TIMEOUT) == ("127.0.0.1", 8782, 4096, 4000.0,
                                                                                 "wasdqe", 30)
    assert (V.LOCAL_NAMES, V.TS_SUFFIX) == (("127.0.0.1", "localhost"), ".ts.net")
    assert (V.IDLE_SECONDS, V.PAUSE_SECONDS, V.KEY_TIMEOUT, V.SPEED, V.FAST, V.LOOK_DEG_PER_PX) == (
        1800, 4.0, 0.4, 4.0, 4.0, 0.15)
    assert (V.JPEG_QUALITY, V.AUTO_MAX, V.WARM_UP_FRAMES, V.REFERENCE_MIN) == (82, 32.0, 10, 1e-3)
    assert (V.EMPTY_WARN, V.EMPTY_STOP, V.FPS_STALE, V.IDLE_WARN) == (30, 600, 2.0, 300)


def test_no_engine_import():
    local = tuple(sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(ISAAC_DIR, "*.py"))
                         if os.path.basename(p) != "view_server.py"))
    assert "look" in local and "paths" in local
    assert loaded_on_import("view_server", ENGINE + ("cv2",) + local) == []
    assert loaded_on_import("view_server", ("json", "numpy")) == ["json", "numpy"]      # the helper sees imports
    # in the source: look only inside tone, cv2 only inside to_jpeg, no engine module anywhere
    with open(os.path.join(ISAAC_DIR, "view_server.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    places = {}

    def visit(node, where):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, child.name)
            elif isinstance(child, ast.Import):
                for alias in child.names:
                    places.setdefault(alias.name.split(".")[0], set()).add(where)
            elif isinstance(child, ast.ImportFrom) and child.module:
                places.setdefault(child.module.split(".")[0], set()).add(where)
            else:
                visit(child, where)

    visit(tree, None)
    assert {name: where for name, where in places.items() if name in local or name in ENGINE} == {"look": {"tone"}}
    assert places["cv2"] == {"to_jpeg"}


@pytest.mark.parametrize("value, expected", [(3, 3.0), (-2.5, -2.5), (5000, 4000.0), (-1e9, -4000.0), (True, 0.0),
                                             (False, 0.0), ("12", 0.0), (None, 0.0), ([1], 0.0), (10**400, 0.0),
                                             (math.nan, 0.0), (math.inf, 0.0), (-math.inf, 0.0)])
def test_number(value, expected):
    got = V.number(value, 4000.0)
    assert got == expected and type(got) is float


def test_moved_follows_the_camera():
    m = C.usd_camera_matrix(POSE0)
    right, back = m[0, :3], m[2, :3]
    start = np.array([POSE0["x"], POSE0["y"], POSE0["z"]])

    def step(keys, fast=False):
        pose = V.moved(POSE0, keys, fast, 0.0, 0.0, 0.5)
        return np.array([pose["x"], pose["y"], pose["z"]]) - start

    unit = V.SPEED * 0.5
    assert np.allclose(step("w"), -back * unit) and np.allclose(step("s"), back * unit)
    assert np.allclose(step("d"), right * unit) and np.allclose(step("a"), -right * unit)
    assert np.allclose(step("e"), [0.0, 0.0, unit]) and np.allclose(step("q"), [0.0, 0.0, -unit])
    assert np.allclose(step("w", fast=True), -back * unit * V.FAST)
    assert np.allclose(step("wd"), (right - back) * unit) and np.allclose(step(""), 0.0)
    turned = V.moved(POSE0, "", False, 100.0, -40.0, 0.1)          # a drag right turns right, a drag up looks up
    assert turned["yaw_deg"] == pytest.approx(30.0 - 100.0 * V.LOOK_DEG_PER_PX)
    assert turned["pitch_deg"] == pytest.approx(20.0 - 40.0 * V.LOOK_DEG_PER_PX) and turned["roll_deg"] == 0.0
    assert V.moved(POSE0, "", False, 0.0, 4000.0, 0.1)["pitch_deg"] == pytest.approx(85.0)
    assert V.moved(POSE0, "", False, 0.0, -4000.0, 0.1)["pitch_deg"] == pytest.approx(-85.0)
    assert V.moved(POSE0, "", False, 400.0, 0.0, 0.1)["yaw_deg"] == pytest.approx(330.0)


def test_log_average():
    hdr = np.zeros((8, 8, 4), np.float32)
    hdr[..., :3] = 0.5
    assert V.log_average(hdr) == pytest.approx(0.5, rel=1e-3)
    hdr[0, 0, :3] = np.nan                                            # a sampled pixel
    assert V.log_average(hdr) == pytest.approx(0.5, rel=1e-3)
    assert V.log_average(np.full((4, 4, 4), np.nan, np.float32)) == 1.0


def test_tone_equals_look_tone_map():
    values = np.concatenate([np.linspace(0.0, 0.05, 26), np.linspace(0.05, 2.0, 40), np.geomspace(2.0, 500.0, 20)])
    tint = np.random.default_rng(7).uniform(0.2, 1.0, (1, 30, 3))
    hdr = np.ones((len(values), 30, 4), np.float32)
    hdr[..., :3] = values[:, None, None] * tint
    for exposure in (0.05, 0.3, 0.6, 1.0, 4.0):
        got = V.tone(hdr, exposure)
        want = look.tone_map(hdr[..., :3].astype(np.float64), exposure)
        assert got.dtype == np.uint8 and got.shape == want.shape
        assert np.abs(got.astype(int) - want.astype(int)).max() <= 1, exposure


def test_tone_clamps_negative_and_nan():
    hdr = np.array([[[-1.0, -1.0, -1.0, 1.0], [-0.01, -0.01, -0.01, 1.0], [np.nan, np.nan, np.nan, 1.0],
                     [np.inf, np.inf, np.inf, 1.0], [-np.inf, 0.0, 0.0, 1.0]]], np.float32)
    out = V.tone(hdr, 0.6)
    assert out.shape == (1, 5, 3) and out.dtype == np.uint8
    assert out[0].tolist() == [[0, 0, 0], [0, 0, 0], [0, 0, 0], [255, 255, 255], [0, 0, 0]]


def test_to_jpeg():
    import cv2
    hdr = np.zeros((16, 24, 4), np.float32)
    hdr[..., 0], hdr[..., 1], hdr[..., 2] = 0.8, 0.1, 0.02
    data = V.to_jpeg(hdr, 0.6)
    assert isinstance(data, bytes) and data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert bgr.shape == (16, 24, 3)
    assert np.abs(bgr[..., ::-1].astype(int) - V.tone(hdr, 0.6).astype(int)).max() <= 6     # red stays red


def test_exposure_warm_up():
    e = V.Exposure(0.5)
    e.opened()
    for _ in range(V.WARM_UP_FRAMES + 3):                      # black frames: gain 1 and no reference
        assert e.update(1e-5, True) == pytest.approx(0.5) and e.gain == 1.0
    assert e.reference is None
    assert e.update(0.2, True) == pytest.approx(0.5)            # the first settled frame of at least REFERENCE_MIN
    assert e.reference == 0.2
    e.update(0.05, True)
    assert e.gain == pytest.approx(4.0)
    e.opened()                                                  # another scene: gain 1 for WARM_UP_FRAMES frames
    for _ in range(V.WARM_UP_FRAMES):
        assert e.update(0.05, True) == pytest.approx(0.5) and e.gain == 1.0
    e.update(0.1, True)
    assert e.reference == 0.2 and e.gain == pytest.approx(2.0)  # the reference was taken once


def test_exposure_gain_and_smoothing():
    e = V.Exposure(0.5)
    e.opened()
    for _ in range(V.WARM_UP_FRAMES + 1):
        e.update(0.2, True)
    assert e.reference == 0.2 and e.value == pytest.approx(0.5)
    value = e.update(1e-6, True)                                # very dark: the gain stops at AUTO_MAX
    assert e.gain == V.AUTO_MAX
    assert value == pytest.approx(math.exp(math.log(0.5) + V.Exposure.STEP * math.log(V.AUTO_MAX)))
    e.update(0.9, True)                                         # brighter than the reference: gain 1, never below
    assert e.gain == 1.0
    e.update(0.05, False)                                       # auto off
    assert e.gain == 1.0


def test_reads():
    r = V.Reads()
    assert [r.empty() for _ in range(V.EMPTY_WARN - 1)] == [""] * (V.EMPTY_WARN - 1)
    assert r.empty() == "Görüntü alınamıyor" == V.EMPTY_MESSAGE
    assert r.good() is True and r.good() is False               # True once: the loop clears the message
    for _ in range(V.EMPTY_STOP - 1):
        r.empty()
    with pytest.raises(RuntimeError):
        r.empty()


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.1:8782", "localhost", "LOCALHOST:8782",
                                  "machine.tail1234.ts.net", "machine.tail1234.ts.net:8782", "Machine.Tail1234.TS.NET"])
def test_host_allowed(host):
    assert V.host_allowed(host) is True


@pytest.mark.parametrize("host", [None, "", "evil.example", "evil.example:8782", "ts.net", ".ts.net",
                                  "x.ts.net.evil.example", "127.0.0.1.evil.example", "127.0.0.2", "[::1]:8782",
                                  "localhost:http", "a b.ts.net", "x.ts.net:8782:1", "x.ts.net@evil.example",
                                  "localhost.", 12])
def test_host_refused(host):
    assert V.host_allowed(host) is False


def test_median_exposure():
    assert V.median_exposure([{"draw": "x", "exposure": e} for e in (0.4, 0.9, 0.5, 0.6)]) == pytest.approx(0.55)
    for bad in ([], [{"exposure": "0.5"}], [{"exposure": 0.0}], [{"exposure": math.nan}], [{"exposure": True}], [{}],
                ["0.5"]):
        with pytest.raises(ValueError):
            V.median_exposure(bad)


def test_row_labels():
    assert V.row_labels([0, 0, 17, 62]) == ["Sahne 1, bina tamamen beton", "Sahne 2, bina tamamen beton", "Sahne 3",
                                            "Sahne 4"]
    assert V.row_labels([]) == []


def test_look_choices():
    assert V.look_choices(["browser", "realistic"]) == LOOKS
    assert V.look_choices(["browser"]) == LOOKS[1:] and V.look_choices([]) == []
    with pytest.raises(ValueError):
        V.look_choices(["sepia"])


def test_shared_checks_what_the_loop_gives():
    with pytest.raises(ValueError):
        V.Shared([], 0)
    with pytest.raises(ValueError):
        V.Shared(LABELS, 2)
    shared = V.Shared(LABELS, 0)
    for kinds in ([{**KINDS[1], "on": 1}], [{**KINDS[1], "count": -1}], [{**KINDS[1], "id": 7}], [KINDS[1], KINDS[1]],
                  [{k: v for k, v in KINDS[1].items() if k != "label"}]):
        with pytest.raises(ValueError):
            shared.opened(0, kinds, LOOKS, "realistic")
    for looks, chosen in ((LOOKS, "sepia"), ([{"key": "browser"}], "browser"), ([], "browser")):
        with pytest.raises(ValueError):
            shared.opened(0, KINDS, looks, chosen)
    with pytest.raises(ValueError):
        shared.opened(2, KINDS, LOOKS, "realistic")
    shared.opened(1, [], [], "")                                # an M2 stage: no switches and no looks
    assert shared.status(time.monotonic())["kinds"] == [] and shared.switches() == {}


def test_switches_kept_across_scenes():
    shared = opened_shared()
    assert shared.switches() == {k["key"]: k["on"] for k in KINDS}
    assert shared.request("/kinds", {"key": "ladder", "on": False}, time.monotonic()) == 204
    shared.opened(1, KINDS[:3], LOOKS, "browser")               # a scene without added kinds
    assert shared.switches() == {"group:browser": True, "worker": True, "debris": True}
    shared.opened(0, KINDS, LOOKS, "realistic")                 # back: the page's choice holds
    assert shared.switches()["ladder"] is False and shared.switches()["cone"] is True
    # the switches of a scene not yet open (the loop opens a stage with them), the page's choices included
    assert shared.switches_for([KINDS[4], {**KINDS[5], "on": False}]) == {"ladder": False, "cone": False}
    assert shared.switches_for([]) == {}


def test_take_clears_the_one_time_requests():
    shared = opened_shared()
    now = time.monotonic()
    shared.request("/input", {"keys": "wxyzWd" + "a" * 20 + "e", "fast": True, "dx": 3000, "dy": -10}, now)
    assert (shared.keys, shared.fast) == ("adw", True)            # the first 12 characters only
    shared.request("/input", {"keys": 5, "fast": "yes", "dx": 3000, "dy": True}, now)
    shared.request("/input", {"keys": "dw"}, now)
    shared.request("/scene", {"i": 1}, now)
    shared.request("/reset", {}, now)
    shared.request("/look", {"look": "browser"}, now)
    shared.request("/kinds", {"key": "cone", "on": False}, now)
    taken = shared.take(now)
    assert (taken["keys"], taken["fast"], taken["dx"], taken["dy"]) == ("dw", False, 4000.0, -10.0)
    assert (taken["scene"], taken["reset"], taken["look"], taken["stop"]) == (1, True, "browser", False)
    assert taken["switches"] == {**{k["key"]: k["on"] for k in KINDS}, "cone": False}
    again = shared.take(now)
    assert (again["scene"], again["reset"], again["look"], again["switches"], again["dx"], again["dy"]) == (
        None, False, None, None, 0.0, 0.0)
    assert again["keys"] == "dw" and shared.take(now + V.KEY_TIMEOUT + 0.1)["keys"] == ""   # unrepeated keys lapse
    assert taken["idle"] == pytest.approx(0.0, abs=1e-6) and taken["wanted"] is False


def test_status_fps_and_idle():
    shared = V.Shared(LABELS, 0)
    began = shared.fps_began
    for k in range(1, 61):
        shared.put_frame(b"x", began + k / 30.0)
    assert shared.status(began + 2.0)["fps"] == pytest.approx(30.0, abs=1.0)
    assert shared.status(began + 2.0 + V.FPS_STALE + 0.1)["fps"] == 0.0      # no good frame for FPS_STALE seconds
    shared.set(message="Sahne açılıyor", exposure=0.61234)
    assert shared.status(began)["message"] == "Sahne açılıyor" and shared.status(began)["exposure"] == 0.6123
    with pytest.raises(AttributeError):
        shared.set(scene=1)


# the server

def test_routes_and_status_codes(served):
    shared = opened_shared()
    port = served(shared)
    status, headers, body = get(port, "/")
    assert status == 200 and headers["content-type"].startswith("text/html") and body == V.PAGE.encode("utf-8")
    assert get(port, "/frame.jpg")[0] == 503                                  # no frame yet
    shared.put_frame(b"\xff\xd8jpeg\xff\xd9", time.monotonic())
    status, headers, body = get(port, "/frame.jpg?after=-1")
    assert (status, headers["content-type"], body, headers["x-frame-number"]) == (200, "image/jpeg",
                                                                                b"\xff\xd8jpeg\xff\xd9", "1")
    assert get(port, "/frame.jpg?after=1")[0] == 204                          # the page has this frame
    assert get(port, "/frame.jpg?after=null")[0] == 200
    status, headers, body = get(port, "/status")
    assert status == 200 and headers["content-type"].startswith("application/json")
    assert json.loads(body)["scenes"] == LABELS
    assert get(port, "/nothing")[0] == 404 and post(port, "/nothing", {})[0] == 404
    assert post(port, "/input", {"keys": "w"})[0] == 204
    garbage = exchange(port, b"GARBAGE / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")     # http.server's own refusal
    assert garbage[0] == 501
    for reply in (get(port, "/"), get(port, "/frame.jpg"), get(port, "/nothing"), post(port, "/input", {}),
                  post(port, "/nothing", {}), post(port, "/input", {}, ctype="text/plain"), garbage):
        assert reply[1]["x-frame-options"] == "DENY" and reply[1]["cache-control"] == "no-store"


def test_hidden_page_pauses(served):
    shared = opened_shared()
    port = served(shared)
    old = time.monotonic() - 100.0
    shared.last_request = shared.last_frame = old
    get(port, "/frame.jpg")
    assert shared.last_request == old and shared.last_frame > old and shared.wanted is True
    assert shared.take(time.monotonic())["wanted"] is True and shared.take(time.monotonic())["wanted"] is False
    get(port, "/status")
    assert shared.last_request == old
    get(port, "/")
    assert shared.last_request > old
    shared.last_request = old
    post(port, "/input", {"keys": "w"})
    assert shared.last_request > old
    page = V.PAGE
    assert re.search(r"async function frames\(\)\{for\(;;\)\{\s*if\(document\.hidden", page)
    assert re.search(r"async function status\(\)\{if\(document\.hidden", page)
    assert re.search(r"addEventListener\('visibilitychange',\(\)=>\{release\(\);", page)
    assert "if(!document.hidden&&(held.size||dx||dy))send();" in page


def test_exclusive_bind(served):
    port = served(V.Shared(LABELS, 0))
    assert V.Server.allow_reuse_address is False and V.Server.daemon_threads is True
    with pytest.raises(OSError):
        V.Server(("127.0.0.1", port), V.make_handler(V.Shared(LABELS, 0), b""))
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):                   # Windows: no other socket may share the port
        server = V.Server(("127.0.0.1", 0), V.make_handler(V.Shared(LABELS, 0), b""))
        try:
            assert server.socket.getsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE) == 1
        finally:
            server.server_close()


def test_silent_connection_closed(served, monkeypatch):
    monkeypatch.setattr(V, "REQUEST_TIMEOUT", 0.5)
    port = served(V.Shared(LABELS, 0))
    before = threading.active_count()
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        began = time.monotonic()
        try:
            data = s.recv(1024)                                   # the server closes the silent connection
        except ConnectionError:
            data = b""
        waited = time.monotonic() - began
    assert data == b"" and 0.3 < waited < 4.0
    deadline = time.monotonic() + 3.0
    while threading.active_count() > before and time.monotonic() < deadline:
        time.sleep(0.02)
    assert threading.active_count() == before


def test_handle_error_quiet_for_connection_errors(capfd):
    server = V.Server(("127.0.0.1", 0), V.make_handler(V.Shared(LABELS, 0), b""))
    try:
        for error in (ConnectionResetError("reset"), BrokenPipeError("pipe"), ConnectionAbortedError("aborted"),
                      TimeoutError("slow")):
            try:
                raise error
            except OSError:
                server.handle_error(None, ("127.0.0.1", 1))
        assert capfd.readouterr().err == ""
        try:
            raise ValueError("a bug")
        except ValueError:
            server.handle_error(None, ("127.0.0.1", 1))
        assert "ValueError: a bug" in capfd.readouterr().err
    finally:
        server.server_close()


def test_client_reset_during_a_frame_prints_nothing(served, capfd):
    shared = V.Shared(LABELS, 0)
    shared.put_frame(b"\xff" * 8_000_000, time.monotonic())
    port = served(shared)
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("HH" if sys.platform == "win32" else "ii", 1, 0))
    s.sendall(b"GET /frame.jpg HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    s.recv(1024)                                                  # the reply has begun
    s.close()                                                     # a reset, not a close
    time.sleep(0.5)
    assert capfd.readouterr().err == ""


def test_foreign_requests_refused(served):
    shared = opened_shared()
    port = served(shared)
    before = snapshot(shared)
    cross = b"Sec-Fetch-Site: cross-site\r\n"
    replies = [post(port, "/input", {"keys": "w"}, host="evil.example"),
               post(port, "/input", {"keys": "w"}, extra=cross),
               post(port, "/input", {"keys": "w"}, extra=b"Sec-Fetch-Site: same-site\r\n"),
               post(port, "/input", {"keys": "w"}, ctype="text/plain"),
               post(port, "/stop", {}, host="evil.example"),
               post(port, "/kinds", {"key": "ladder", "on": False}, extra=cross),
               post(port, "/look", {"look": "browser"}, host="evil.example:8782"),
               get(port, "/frame.jpg", extra=cross),
               get(port, "/status", host="evil.example"),
               get(port, "/", host="evil.example:8782")]
    assert [reply[0] for reply in replies] == [403, 403, 403, 415, 403, 403, 403, 403, 403, 403]
    assert snapshot(shared) == before
    assert get(port, "/", extra=cross)[0] == 200                  # the page itself may be opened from a link
    for extra in (b"Sec-Fetch-Site: same-origin\r\n", b"Sec-Fetch-Site: none\r\n"):
        assert post(port, "/input", {"keys": "w"}, extra=extra)[0] == 204
    assert post(port, "/input", {"keys": "w"}, host="machine.tail1234.ts.net:8782",
                ctype="application/json; charset=utf-8")[0] == 204


def test_body_limits(served):
    shared = opened_shared()
    port = served(shared)
    before = snapshot(shared)
    assert exchange(port, JSON_HEAD + b"Content-Length: 4096\r\n\r\n" + b"[" * 4096)[0] == 400
    assert exchange(port, JSON_HEAD + b"Transfer-Encoding: chunked\r\n\r\n")[0] == 501
    assert exchange(port, JSON_HEAD + b"\r\n")[0] == 411
    assert exchange(port, JSON_HEAD + b"Content-Length: 4097\r\n\r\n")[0] == 413
    for length in (b"-1", b"12abc", b"\xc2\xb2"):
        assert exchange(port, JSON_HEAD + b"Content-Length: " + length + b"\r\n\r\n")[0] == 400
    for body in (b"not json", b"[1, 2]", b"\xff\xfe{}", b'"text"', b"", b"{" * 3000):
        assert exchange(port, JSON_HEAD + b"Content-Length: %d\r\n\r\n" % len(body) + body)[0] == 400
    assert snapshot(shared) == before
    assert V.number(10**400, 4000.0) == 0.0


def test_status_fields(served):
    shared = opened_shared(1)
    port = served(shared)
    status, headers, body = get(port, "/status")
    s = json.loads(body)
    assert set(s) == {"scene", "scenes", "fps", "message", "exposure", "auto", "kinds", "look", "looks", "idle_left"}
    assert (s["scene"], s["scenes"], s["look"], s["looks"], s["auto"]) == (1, LABELS, "realistic", LOOKS, True)
    assert s["kinds"] == [{name: k[name] for name in ("key", "label", "group", "on", "count")} for k in KINDS]
    assert s["idle_left"] in (V.IDLE_SECONDS - 1, V.IDLE_SECONDS) and s["fps"] == 0.0
    assert not re.search(r"c\d{3}_d\d{2}", body.decode("utf-8"))


def test_kinds_and_look_routes(served):
    shared = opened_shared()
    port = served(shared)
    before = snapshot(shared)
    for body in ({"key": "nothing", "on": True}, {"key": "ladder", "on": 1}, {"key": "ladder", "on": "false"},
                 {"key": "ladder"}, {"on": True}, {"key": ["ladder"], "on": True}, {"key": "group:other", "on": False},
                 {"key": None, "on": False}):
        assert post(port, "/kinds", body)[0] == 400, body
    for body in ({"look": "sepia"}, {"look": ["realistic"]}, {}, {"look": None}):
        assert post(port, "/look", body)[0] == 400, body
    assert snapshot(shared) == before
    for body in ({"key": "ladder", "on": False}, {"key": "group:browser", "on": False}, {"key": "dirt", "on": False}):
        assert post(port, "/kinds", body)[0] == 204
    assert post(port, "/look", {"look": "browser"})[0] == 204
    taken = shared.take(time.monotonic())
    assert taken["look"] == "browser"
    assert taken["switches"] == {**{k["key"]: k["on"] for k in KINDS}, "ladder": False, "group:browser": False,
                                 "dirt": False}
    s = json.loads(get(port, "/status")[2])
    assert {k["key"]: k["on"] for k in s["kinds"]}["ladder"] is False
    assert s["look"] == "realistic"                               # until the loop has opened the scene again


def test_scene_and_exposure_routes(served):
    shared = opened_shared()
    port = served(shared)
    for body in ({"i": 5}, {"i": -1}, {"i": True}, {"i": "1"}, {"i": 1.0}, {}):
        assert post(port, "/scene", body)[0] == 400, body
    for body in ({"auto": "yes"}, {"auto": 1}, {}):
        assert post(port, "/exposure", body)[0] == 400, body
    assert post(port, "/scene", {"i": 1})[0] == 204 and post(port, "/exposure", {"auto": False})[0] == 204
    assert post(port, "/reset", {})[0] == 204
    taken = shared.take(time.monotonic())
    assert (taken["scene"], taken["auto"], taken["reset"]) == (1, False, True)


def test_stop_route(served):
    shared = opened_shared()
    port = served(shared)
    assert post(port, "/stop", {}, host="evil.example")[0] == 403
    assert post(port, "/stop", {}, extra=b"Sec-Fetch-Site: cross-site\r\n")[0] == 403
    assert post(port, "/stop", {}, ctype="text/plain")[0] == 415
    assert shared.take(time.monotonic())["stop"] is False
    assert post(port, "/stop", {})[0] == 204
    assert shared.take(time.monotonic())["stop"] is True
    assert json.loads(get(port, "/status")[2])["message"] == "Görüntüleyici kapatılıyor" == V.STOP_MESSAGE


def test_idle_line():
    shared = V.Shared(LABELS, 0)
    now = time.monotonic()
    shared.last_request = now - (V.IDLE_SECONDS - 200)
    assert shared.status(now)["idle_left"] == 200
    shared.last_request = now - V.IDLE_SECONDS - 5
    assert shared.status(now)["idle_left"] == 0
    assert f"idleEl.hidden=!(s.idle_left<={V.IDLE_WARN});" in V.PAGE
    assert "dakika içinde kendiliğinden kapanacak" in V.PAGE


def test_page_text():
    page = V.PAGE
    for text in ("Gökyüzü de kayıtlı karelerdekinden farklı görünüyor.",
                 "Sonra W ile ileri, S ile geri, A ile sola, D ile sağa gidin;", ">Başa dönün<",
                 "rate.toFixed(1).replace('.',',')+' kare/sn'", ">Malzeme görünümü ", ">Görüntüleyiciyi kapatın<",
                 "Şantiye nesneleri artık sahnede", "robot ve dron", "k.key==='dirt'&&look==='browser'",
                 "yalnızca gerçekçi görünümde"):
        assert text in page, text
    assert "—" not in page and "–" not in page and "Başa dön<" not in page
    urls = re.findall(r"(?:fetch|post)\('([^']*)'", page)
    assert len(urls) >= 9 and all(re.fullmatch(r"[a-z]+(\.jpg\?after=)?", url) for url in urls), urls
    assert "http:" not in page and "https:" not in page
    assert not re.search(r"c\d{3}_d\d{2}", page)


def test_page_after_the_prelaunch_review():
    # the findings of the review before the viewer's first run (task-15 ledger): the hidden attribute wins over the
    # flex labels, the counts follow the open scene, a list gives the keys back to the view, the site help hides for
    # an M2 stage, the idle line goes with the connection, the stop waits until the viewer is gone, a late status
    # reply cannot overwrite it, and a key pressed with a modifier is not held
    page = V.PAGE
    for text in ("[hidden]{display:none!important}",
                 "sel.addEventListener('change',()=>{post('scene',{i:Number(sel.value)});view.focus();});",
                 "lookSel.addEventListener('change',()=>{post('look',{look:lookSel.value});view.focus();});",
                 'id="siteHelp"', "siteHelp.hidden=!s.kinds.length;", "c.textContent='('+k.count+')';",
                 "}catch(e){idleEl.hidden=true;", "Görüntüleyici kapandı", "const s=await r.json();if(stopping)return;",
                 "if(e.metaKey||e.ctrlKey||e.altKey)return;"):
        assert text in page, text


@needs_node
def test_stop_confirmed_through_a_proxy(tmp_path):
    # the final review of M3: from the second computer the page reaches the viewer through the tailnet's serve entry,
    # an HTTP proxy that answers an error status once the viewer has gone, where a direct request is refused; the stop
    # counts any reply that is not ok as the viewer gone, and an ok reply for a minute as the viewer still open. The
    # page's own stopped() runs in node, with fetch, wait and the status line stood in
    match = re.search(r"async function stopped\(\)\{.*?\n(?=setInterval)", V.PAGE, re.S)
    assert match, "no stopped() in the page"
    found = {}
    for name, reply in (("proxy", "Promise.resolve({ok: false, status: 502})"),
                        ("refused", "Promise.reject(new TypeError('refused'))"),
                        ("open", "Promise.resolve({ok: true, status: 200})")):
        script = tmp_path / f"stopped_{name}.mjs"
        script.write_text("import {writeFileSync} from 'node:fs';\n"
                          "let stopping = true; const statusEl = {textContent: ''}; const wait = () => Promise.resolve();"
                          f"\nglobalThis.fetch = () => {reply};\n" + match.group(0) + "await stopped();\n"
                          "writeFileSync(process.argv[3], JSON.stringify({text: statusEl.textContent, stopping}));\n",
                          encoding="utf-8")
        found[name] = run_node(str(script), {"reply": name}, tmp_path)    # an absolute script path is joined as it is
    assert found["proxy"]["text"].startswith("Görüntüleyici kapandı"), found["proxy"]
    assert found["refused"]["text"].startswith("Görüntüleyici kapandı"), found["refused"]
    assert found["open"]["text"].startswith("Görüntüleyici hâlâ açık") and found["open"]["stopping"] is False
