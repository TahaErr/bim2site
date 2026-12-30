"""The viewer's web server (M3 Task 14), free of Isaac Sim and USD: it imports no isaacsim, omni, carb or pxr, and of
scripts/isaac only look, inside tone. viewer.py runs it in Isaac's Python beside the render loop; its tests run it in
the project's Python.

The server binds HOST, the loopback address, and PORT only; the tailnet's existing serve entry for PORT carries the
page to the user's own devices. It serves PAGE (Turkish) at GET /, the latest frame at GET /frame.jpg and the state at
GET /status, and takes the page's input as JSON POSTs to /input, /scene, /exposure, /reset, /kinds, /look and /stop.
The handlers only set requests in Shared; the loop takes them on Isaac's main thread (Shared.take) and applies them.

Rules, from the review of the scratch viewer of 8 Dec 2026 (recon/viewer_compare.md section 2.2): a hidden page asks
for nothing, and only GET / and the POST routes count as activity for the idle stop, while GET /frame.jpg asks the loop
for a frame (wanted); the bind is exclusive; a silent connection closes after REQUEST_TIMEOUT seconds; every route but
GET / answers 403 unless Sec-Fetch-Site is absent, same-origin or none, every request answers 403 unless its Host
names 127.0.0.1, localhost or a name ending with TS_SUFFIX, a POST answers 415 unless it is application/json, and
every reply carries X-Frame-Options DENY; a POST answers 501 with Transfer-Encoding, 411 without Content-Length, 413
above MAX_BODY and 400 for a body that is not a JSON object; number() gives 0.0 for a bool, a non-number or an
overflow; the exposure keeps its gain 1 for WARM_UP_FRAMES good frames after each open and takes its reference once;
empty reads warn after EMPTY_WARN and end the session at EMPTY_STOP; one exposure serves every scene (the median of
frames.json's exposures).

Interface:
- the constants below; LOOK_TR names the looks in Turkish and KIND_FIELDS the fields of a switch;
- Server(http.server.ThreadingHTTPServer) and start_server(shared, page, address) -> Server (serving in a thread);
- Shared(labels, scene) with opened, switches, switches_for, page_loaded, frame, put_frame, set, request, status
  and take;
- number(value, limit) -> float, moved(pose, keys, fast, dx, dy, dt) -> dict, log_average(hdr) -> float,
  tone(hdr, exposure) -> np.ndarray (uint8) and to_jpeg(hdr, exposure) -> bytes;
- Exposure(base) with opened() and update(light, auto) -> float; Reads() with empty() -> str and good() -> bool;
- host_allowed(host) -> bool and make_handler(shared, page: bytes) -> type;
- median_exposure(records) -> float, row_labels(combinations) -> list and look_choices(values) -> list;
- PAGE, the Turkish page (str).
"""
from __future__ import annotations

import http.server
import json
import math
import re
import socket
import socketserver
import statistics
import sys
import threading
import time
import urllib.parse

import numpy as np

HOST, PORT = "127.0.0.1", 8782
MAX_BODY = 4096                 # bytes of a request body
MAX_DRAG = 4000.0               # pixels of mouse drag held between two turns of the loop
KEYS = "wasdqe"
REQUEST_TIMEOUT = 30            # seconds a connection may stay silent
LOCAL_NAMES = ("127.0.0.1", "localhost")
TS_SUFFIX = ".ts.net"
IDLE_SECONDS = 1800             # the viewer stops this long after the last page load or input
PAUSE_SECONDS = 4.0             # the loop renders nothing while no frame was asked for within this time
KEY_TIMEOUT = 0.4               # held keys that the page has not repeated within this time count as released
SPEED = 4.0                     # metres per second
FAST = 4.0                      # the speed factor while Shift is held
LOOK_DEG_PER_PX = 0.15          # degrees of turn per pixel of mouse drag
JPEG_QUALITY = 82
AUTO_MAX = 32.0                 # the auto exposure's largest gain
WARM_UP_FRAMES = 10             # good frames after each open with the gain kept at 1
REFERENCE_MIN = 1e-3            # the least log-average luminance that the reference may take
EMPTY_WARN = 30                 # empty reads in a row before the page says so
EMPTY_STOP = 600                # empty reads in a row that end the session
FPS_STALE = 2.0                 # seconds without a good frame after which /status reads a rate of 0
IDLE_WARN = 300                 # seconds before the idle stop from which the page says when it comes
EMPTY_MESSAGE = "Görüntü alınamıyor"
STOP_MESSAGE = "Görüntüleyici kapatılıyor"
LOOK_TR = {"realistic": "Gerçekçi", "browser": "Tarayıcıdaki gibi"}
KIND_FIELDS = ("key", "label", "group", "on", "count")
_HOST = re.compile(r"(?P<name>[a-z0-9.-]+)(?::[0-9]{1,5})?")
_AFTER = re.compile(r"-?[0-9]{1,12}")


def number(value, limit: float) -> float:
    """value as a float within [-limit, limit] when it is a finite int or float; 0.0 for a bool, any other type,
    NaN, an infinity and an int too large for a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    try:
        value = float(value)
    except OverflowError:
        return 0.0
    return max(-limit, min(limit, value)) if math.isfinite(value) else 0.0


def moved(pose: dict, keys: str, fast: bool, dx: float, dy: float, dt: float) -> dict:
    """pose after dt seconds of flying with keys held (w and s forward and back along the view, a and d sideways, q
    down and e up; Shift makes it FAST times faster) and a mouse drag of dx, dy pixels (right turns right, down looks
    down). Yaw is counterclockwise from +x and +pitch looks down (camera.py's convention); pitch stays within 85
    degrees, yaw within [0, 360) and roll at 0."""
    yaw = math.radians(pose["yaw_deg"] - dx * LOOK_DEG_PER_PX)
    pitch = math.radians(max(-85.0, min(85.0, pose["pitch_deg"] + dy * LOOK_DEG_PER_PX)))
    forward = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), -math.sin(pitch)])
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    step = SPEED * (FAST if fast else 1.0) * dt
    move = (("w" in keys) - ("s" in keys)) * forward + (("d" in keys) - ("a" in keys)) * right \
        + (("e" in keys) - ("q" in keys)) * up
    return {"x": float(pose["x"] + step * move[0]), "y": float(pose["y"] + step * move[1]),
            "z": float(pose["z"] + step * move[2]), "yaw_deg": math.degrees(yaw) % 360.0,
            "pitch_deg": math.degrees(pitch), "roll_deg": 0.0}


def log_average(hdr: np.ndarray) -> float:
    """The log-average luminance of every fourth pixel of hdr's red, green and blue, finite values only (1.0 when
    there is none)."""
    c = np.asarray(hdr)[::4, ::4, :3].astype(np.float32)
    lum = 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
    lum = lum[np.isfinite(lum)]
    return float(np.exp(np.mean(np.log(np.maximum(lum, 0.0) + 1e-4)))) if lum.size else 1.0


def tone(hdr: np.ndarray, exposure: float) -> np.ndarray:
    """The 8-bit sRGB colours (uint8, hdr's rows and columns by 3) of hdr's red, green and blue at the exposure, by
    look.tone_map's formula (the browser's ACES fit and sRGB) computed in float32 for speed. NaN and negative values
    count as 0 and +inf as 1e4; for finite values of at least 0 the result equals look.tone_map within one level."""
    import look                                 # here only: view_server loads no scripts/isaac module at import
    c = np.nan_to_num(np.asarray(hdr)[..., :3].astype(np.float32), nan=0.0, posinf=1e4, neginf=0.0)
    c = np.maximum(c, np.float32(0.0)) * np.float32(exposure / 0.6)
    c = c @ look.ACES_INPUT.astype(np.float32).T
    c = (c * (c + 0.0245786) - 0.000090537) / (c * (0.983729 * c + 0.4329510) + 0.238081)
    c = np.clip(c @ look.ACES_OUTPUT.astype(np.float32).T, 0.0, 1.0)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 0.0031308), 0.41666) - 0.055)
    return np.clip(np.floor(c * 255.0 + 0.5), 0, 255).astype(np.uint8)


def to_jpeg(hdr: np.ndarray, exposure: float) -> bytes:
    """JPEG bytes (JPEG_QUALITY) of tone(hdr, exposure), b"" when the encoder fails."""
    import cv2                                  # here only, so that importing view_server stays light
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(tone(hdr, exposure)[..., ::-1]),
                           [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buf.tobytes() if ok else b""


class Exposure:
    """The exposure of the viewer's frames: base, one exposure for every scene (median_exposure), times an auto gain.

    opened() starts a scene: the exposure goes back to base and the gain stays 1 for WARM_UP_FRAMES good frames, so
    that a scene switch gives no bright flash. The reference log-average is taken once in a session, from the first
    good frame after a warm-up whose log-average is at least REFERENCE_MIN; from then on, with auto on, the gain is the
    reference over the frame's log-average within [1, AUTO_MAX] (dark views are brightened, bright ones never
    darkened). update(light, auto) takes a good frame's log-average and returns its exposure, which moves STEP of the
    way to base x gain in log terms at each frame."""
    STEP = 0.3

    def __init__(self, base: float):
        self.base = float(base)
        self.reference, self.since_open, self.gain, self.value = None, 0, 1.0, self.base

    def opened(self) -> None:
        self.since_open, self.gain, self.value = 0, 1.0, self.base

    def update(self, light: float, auto: bool) -> float:
        self.since_open += 1
        settled = self.since_open > WARM_UP_FRAMES
        if settled and self.reference is None and light >= REFERENCE_MIN:
            self.reference = light
        if settled and auto and self.reference is not None:
            self.gain = min(max(self.reference / max(light, 1e-6), 1.0), AUTO_MAX)
        else:
            self.gain = 1.0
        target = self.base * self.gain
        self.value = math.exp(math.log(self.value) + self.STEP * (math.log(target) - math.log(self.value)))
        return self.value


class Reads:
    """Empty reads of the HdrColor annotator in a row (the loop sleeps 0.01 s after each). empty() counts one and
    returns EMPTY_MESSAGE from the EMPTY_WARN-th on ("" before), and raises RuntimeError at the EMPTY_STOP-th, which
    ends the session; good() ends a run of empty reads and returns True when the message was showing, so that the loop
    clears it."""

    def __init__(self):
        self.count = 0

    def empty(self) -> str:
        self.count += 1
        if self.count >= EMPTY_STOP:
            raise RuntimeError(f"{self.count} empty reads of the HdrColor annotator in a row")
        return EMPTY_MESSAGE if self.count >= EMPTY_WARN else ""

    def good(self) -> bool:
        warned, self.count = self.count >= EMPTY_WARN, 0
        return warned


def host_allowed(host) -> bool:
    """True when host, a Host header, names 127.0.0.1, localhost or a name ending with TS_SUFFIX, with or without a
    port and in any case; False for anything else, None included."""
    if not isinstance(host, str):
        return False
    match = _HOST.fullmatch(host.strip().lower())
    if not match:
        return False
    name = match["name"]
    return name in LOCAL_NAMES or (name.endswith(TS_SUFFIX) and not name.startswith(".") and ".." not in name)


def median_exposure(records) -> float:
    """The statistics.median of the exposures of frames.json's frame records: one exposure for every scene of the
    viewer, so that a scene switch keeps the brightness. ValueError when there is no record or an exposure is not a
    finite number above 0."""
    values = []
    for rec in records:
        value = rec.get("exposure") if isinstance(rec, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"frame record {rec!r}: expected an exposure above 0")
        values.append(float(value))
    if not values:
        raise ValueError("no frame record with an exposure")
    return float(statistics.median(values))


def row_labels(combinations) -> list:
    """The page's names of the scene rows in the list's order: "Sahne <n>", n from 1, with ", bina tamamen beton"
    after the number for a draw of combination 0 (every storey cast); no draw code, id or storey name."""
    return [f"Sahne {n}" + (", bina tamamen beton" if combination == 0 else "")
            for n, combination in enumerate(combinations, 1)]


def look_choices(values) -> list:
    """[{"key", "label"}] of the looks among values (site.json's look values) in LOOK_TR's order, the realistic look
    first, with LOOK_TR's labels; ValueError for a value without a label."""
    unknown = [value for value in values if value not in LOOK_TR]
    if unknown:
        raise ValueError(f"looks {unknown!r} have no Turkish label (LOOK_TR)")
    return [{"key": key, "label": label} for key, label in LOOK_TR.items() if key in values]


def _index(value, size: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < size


def _check_switches(kinds) -> None:
    keys = []
    for entry in kinds:
        if (not isinstance(entry, dict) or set(entry) != set(KIND_FIELDS)
                or not all(isinstance(entry[name], str) for name in ("key", "label", "group"))
                or not isinstance(entry["on"], bool) or not _index(entry["count"], 2**31)):
            raise ValueError(f"switch {entry!r}: expected {KIND_FIELDS} (str, str, str, bool, int of at least 0)")
        keys.append(entry["key"])
    if len(set(keys)) != len(keys):
        raise ValueError(f"switch keys {keys!r} repeat")


def _check_looks(looks, look: str) -> None:
    if not all(isinstance(entry, dict) and set(entry) == {"key", "label"} and isinstance(entry["key"], str)
               and isinstance(entry["label"], str) for entry in looks):
        raise ValueError(f"looks {looks!r}: expected entries of key and label")
    if look not in [entry["key"] for entry in looks] and not (look == "" and not looks):
        raise ValueError(f"look {look!r} is not among {looks!r}")


class Shared:
    """What the page's requests and the viewer's loop share; every field is read and written under lock.

    labels are the rows' names (row_labels) and scene the open row's index. After each open the loop calls
    opened(scene, kinds, looks, look): kinds are the open scene's switches, entries of KIND_FIELDS (each group's master
    switch "group:<group>" first, followed by the group's kinds; the floor dirt "dirt"; on is the switch's state while
    the page has not set it), looks are the scene's looks (look_choices) and look the one selected. The loop also calls
    put_frame(jpeg, now) after each good frame and set(message=..., exposure=...). The handlers call page_loaded
    (GET /), frame (GET /frame.jpg), status (GET /status) and request (the POST routes); the loop takes the requests
    with take(now) at each turn. held keeps the switches that the page set, across scenes, so that switches() gives the
    open scene's switches with the page's choices."""

    def __init__(self, labels: list, scene: int):
        if not labels or not all(isinstance(label, str) for label in labels) or not _index(scene, len(labels)):
            raise ValueError(f"rows {labels!r} with scene {scene!r}: expected names and an index among them")
        now = time.monotonic()
        self.lock = threading.Lock()
        self.labels, self.scene, self.jpeg, self.frame_no = list(labels), scene, b"", 0
        self.keys, self.keys_at, self.fast, self.dx, self.dy = "", -math.inf, False, 0.0, 0.0
        self.scene_request, self.reset, self.auto, self.stop, self.wanted = None, False, True, False, False
        self.kinds, self.held, self.held_changed = [], {}, False
        self.looks, self.look, self.look_request = [], "", None
        self.message, self.exposure, self.fps = "Isaac Sim açılıyor", 0.0, 0.0
        self.fps_frames, self.fps_began, self.last_good = 0, now, -math.inf
        self.last_request = self.last_frame = now

    def opened(self, scene: int, kinds: list, looks: list, look: str) -> None:
        """The row scene is open, with its switches kinds, its looks and the selected look (see the class); clears
        the message. ValueError for a switch without exactly KIND_FIELDS of their types, a repeated key, a look entry
        without exactly key and label, a look not among looks ("" when there is none) or a scene out of the rows."""
        _check_switches(kinds)
        _check_looks(looks, look)
        with self.lock:
            if not _index(scene, len(self.labels)):
                raise ValueError(f"scene {scene!r} is not a row of {self.labels!r}")
            self.scene, self.kinds = scene, [dict(entry) for entry in kinds]
            self.looks, self.look, self.message = [dict(entry) for entry in looks], look, ""

    def _switches(self, kinds=None) -> dict:
        return {entry["key"]: self.held.get(entry["key"], entry["on"])
                for entry in (self.kinds if kinds is None else kinds)}

    def switches(self) -> dict:
        """{key: on} of the open scene's switches: the page's choice where it made one, else the entry's on."""
        with self.lock:
            return self._switches()

    def switches_for(self, kinds: list) -> dict:
        """{key: on} of the switches kinds (entries of KIND_FIELDS) of a scene that is not open yet, with the page's
        choices, so that the loop opens its stage with them."""
        with self.lock:
            return self._switches(kinds)

    def page_loaded(self, now: float) -> None:
        """A page load (GET /): the idle stop counts from now."""
        with self.lock:
            self.last_request = now

    def frame(self, now: float, after) -> tuple:
        """GET /frame.jpg: asks the loop for a frame (wanted) and returns (code, bytes, frame number): 503 and no
        bytes before the first frame, 204 and no bytes when after is the latest frame's number, else 200 and its
        JPEG. It leaves the idle count alone, so that a page left open does not keep the viewer running."""
        with self.lock:
            self.last_frame, self.wanted = now, True
            if not self.jpeg:
                return 503, b"", self.frame_no
            if after == self.frame_no:
                return 204, b"", self.frame_no
            return 200, self.jpeg, self.frame_no

    def put_frame(self, jpeg: bytes, now: float) -> None:
        """The loop's latest frame, numbered from 1; the rate is updated once a second."""
        with self.lock:
            self.jpeg, self.frame_no, self.last_good = jpeg, self.frame_no + 1, now
            self.fps_frames += 1
            if now - self.fps_began >= 1.0:
                self.fps = self.fps_frames / (now - self.fps_began)
                self.fps_frames, self.fps_began = 0, now

    def set(self, **fields) -> None:
        """Sets message or exposure, the loop's part of the status; AttributeError for any other field."""
        with self.lock:
            for name, value in fields.items():
                if name not in ("message", "exposure"):
                    raise AttributeError(f"Shared.set takes message and exposure, not {name!r}")
                setattr(self, name, value)

    def request(self, route: str, body: dict, now: float) -> int:
        """Applies a POST of route with the JSON object body and returns its code: 204 when done (the idle count then
        starts again), 400 when a value breaks its rule and 404 for an unknown route; nothing changes on 400 or 404.
        /input {"keys" (the held keys among KEYS, the first 12 characters; any other type holds none), "fast" (True
        only), "dx", "dy" (pixels of drag, added within MAX_DRAG)}, /scene {"i": a row's index}, /exposure {"auto":
        bool}, /reset, /kinds {"key": a switch of the open scene, "on": bool}, /look {"look": a look of the open
        scene} and /stop."""
        with self.lock:
            if route == "/input":
                keys = body.get("keys")
                self.keys = "".join(sorted({k for k in keys[:12] if k in KEYS})) if isinstance(keys, str) else ""
                self.fast = body.get("fast") is True
                self.dx = number(self.dx + number(body.get("dx"), MAX_DRAG), MAX_DRAG)
                self.dy = number(self.dy + number(body.get("dy"), MAX_DRAG), MAX_DRAG)
                self.keys_at = now
            elif route == "/scene":
                if not _index(body.get("i"), len(self.labels)):
                    return 400
                self.scene_request = body["i"]
            elif route == "/exposure":
                if not isinstance(body.get("auto"), bool):
                    return 400
                self.auto = body["auto"]
            elif route == "/reset":
                self.reset = True
            elif route == "/kinds":
                key, on = body.get("key"), body.get("on")
                if not isinstance(key, str) or not isinstance(on, bool) or key not in self._switches():
                    return 400
                self.held[key], self.held_changed = on, True
            elif route == "/look":
                look = body.get("look")
                if not isinstance(look, str) or look not in [entry["key"] for entry in self.looks]:
                    return 400
                self.look_request = look
            elif route == "/stop":
                self.stop, self.message = True, STOP_MESSAGE
            else:
                return 404
            self.last_request = now
            return 204

    def status(self, now: float) -> dict:
        """GET /status: {"scene", "scenes", "fps", "message", "exposure", "auto", "kinds" (the switches with their
        state, switches()), "look", "looks", "idle_left" (whole seconds to the idle stop)}; fps reads 0 after FPS_STALE
        seconds without a good frame. It holds no id, storey name or draw code."""
        with self.lock:
            on = self._switches()
            return {"scene": self.scene, "scenes": list(self.labels),
                    "fps": round(self.fps, 1) if now - self.last_good <= FPS_STALE else 0.0,
                    "message": self.message, "exposure": round(float(self.exposure), 4), "auto": self.auto,
                    "kinds": [{"key": e["key"], "label": e["label"], "group": e["group"], "on": on[e["key"]],
                               "count": e["count"]} for e in self.kinds],
                    "look": self.look, "looks": [dict(entry) for entry in self.looks],
                    "idle_left": max(0, round(IDLE_SECONDS - (now - self.last_request)))}

    def take(self, now: float) -> dict:
        """The loop's turn: {"idle" (seconds since the last page load or input), "watching" (a frame asked for within
        PAUSE_SECONDS), "wanted" (a frame asked for since the last take), "scene" (a requested row or None), "keys"
        (the held keys, "" once the page has not repeated them within KEY_TIMEOUT), "fast", "dx" and "dy" (the drag
        since the last take), "reset", "auto", "switches" (switches() when the page changed one since the last take,
        else None), "look" (a requested look or None), "stop"}. The one-time requests are cleared."""
        with self.lock:
            taken = {"idle": now - self.last_request, "watching": now - self.last_frame < PAUSE_SECONDS,
                     "wanted": self.wanted, "scene": self.scene_request,
                     "keys": self.keys if now - self.keys_at < KEY_TIMEOUT else "", "fast": self.fast,
                     "dx": self.dx, "dy": self.dy, "reset": self.reset, "auto": self.auto,
                     "switches": self._switches() if self.held_changed else None, "look": self.look_request,
                     "stop": self.stop}
            self.wanted, self.scene_request, self.dx, self.dy, self.reset = False, None, 0.0, 0.0, False
            self.held_changed, self.look_request = False, None
        return taken


class Server(http.server.ThreadingHTTPServer):
    """The viewer's HTTP server: an exclusive bind (no address reuse, and SO_EXCLUSIVEADDRUSE where the socket module
    has it, so that a second viewer fails instead of sharing the port), daemon threads per connection, no name lookup
    at bind, and no traceback for a connection that the client reset or that timed out."""
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[0], self.server_address[1]

    def handle_error(self, request, client_address) -> None:
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def make_handler(shared: Shared, page: bytes) -> type:
    """The request handler class of the viewer's routes over shared, with page as GET /; its timeout is
    REQUEST_TIMEOUT as it stands when the class is made. The refusals come in this order: 403 for the Host or
    Sec-Fetch-Site; for a POST first 501, 411, 400 or 413 for the body's framing (a body within MAX_BODY is read before
    any refusal, so that the client gets the reply), then 403, 415 and 400 for the body itself."""

    class Handler(http.server.BaseHTTPRequestHandler):
        server_version, sys_version, timeout = "IsaacViewer", "", REQUEST_TIMEOUT

        def log_message(self, *args) -> None:       # no request log
            return

        def end_headers(self) -> None:              # every reply, send_error's included
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def _reply(self, code: int, body: bytes = b"", ctype: str = "text/plain; charset=utf-8",
                   extra: tuple = ()) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for name, value in extra:
                self.send_header(name, value)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def _refused(self, page_route: bool) -> int:
            if not host_allowed(self.headers.get("Host")):
                return 403
            site = self.headers.get("Sec-Fetch-Site")
            if not page_route and site is not None and site.strip().lower() not in ("same-origin", "none"):
                return 403
            return 0

        def do_GET(self) -> None:
            route, _, query = self.path.partition("?")
            refusal = self._refused(route == "/")
            if refusal:
                self._reply(refusal)
            elif route == "/":
                shared.page_loaded(time.monotonic())
                self._reply(200, page, "text/html; charset=utf-8")
            elif route == "/frame.jpg":
                after = urllib.parse.parse_qs(query).get("after", [""])[-1]
                code, data, count = shared.frame(time.monotonic(), int(after) if _AFTER.fullmatch(after) else None)
                self._reply(code, data, "image/jpeg" if data else "text/plain; charset=utf-8",
                            (("X-Frame-Number", str(count)),))
            elif route == "/status":
                data = json.dumps(shared.status(time.monotonic()), ensure_ascii=False).encode("utf-8")
                self._reply(200, data, "application/json; charset=utf-8")
            else:
                self._reply(404)

        def _read_json(self) -> tuple:
            """(0, the body's JSON object), or (the refusal's code, None)."""
            if self.headers.get("Transfer-Encoding") is not None:
                return 501, None
            text = self.headers.get("Content-Length")
            if text is None:
                return 411, None
            text = text.strip()
            if not (text.isascii() and text.isdigit()):
                return 400, None
            if len(text) > 9 or int(text) > MAX_BODY:
                return 413, None
            raw = self.rfile.read(int(text))
            refusal = self._refused(False)
            if refusal:
                return refusal, None
            if self.headers.get_content_type() != "application/json":
                return 415, None
            try:
                body = json.loads(raw.decode("utf-8"))
            except (ValueError, RecursionError):
                return 400, None
            return (0, body) if isinstance(body, dict) and len(raw) == int(text) else (400, None)

        def do_POST(self) -> None:
            code, body = self._read_json()
            if not code:
                code = shared.request(self.path.partition("?")[0], body, time.monotonic())
            self._reply(code)

    return Handler


def start_server(shared: Shared, page: bytes, address: tuple = (HOST, PORT)) -> Server:
    """A Server of make_handler(shared, page) bound to address and serving in the daemon thread "viewer-http"; the
    caller ends it with shutdown() and server_close(). OSError when the address is taken."""
    server = Server(address, make_handler(shared, page))
    threading.Thread(target=server.serve_forever, name="viewer-http", daemon=True).start()
    return server


PAGE = """<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Isaac Sim gezinti görünümü</title>
<style>
:root{color-scheme:dark;--bg:#14171a;--ink:#e6e8e7;--muted:#a3acb2;--line:#353d43;--accent:#6aa5ee;--warn:#e8c170}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--ink);font:100%/1.5 "Segoe UI",system-ui,-apple-system,sans-serif}
main{max-width:1320px;margin:0 auto;padding:.75rem}
h1{font:600 1.25rem/1.2 "Bahnschrift","Segoe UI",system-ui,sans-serif;margin:0 0 .6rem}
.view{position:relative;background:#000;aspect-ratio:16/9;outline:none;cursor:grab;user-select:none;touch-action:none}
.view:focus-visible,.view:focus{box-shadow:0 0 0 2px var(--accent)}
.view img{display:block;width:100%;height:100%;object-fit:contain;pointer-events:none}
.hint{position:absolute;left:.6rem;bottom:.6rem;background:rgba(0,0,0,.65);padding:.25rem .6rem;border-radius:4px;
font-size:.9rem}
.bar{display:flex;flex-wrap:wrap;gap:.5rem 1rem;align-items:center;margin:.7rem 0}
select,button{font:inherit;background:#22282d;color:var(--ink);border:1px solid var(--line);border-radius:4px;
padding:.35rem .7rem;min-height:2.4rem}
select:focus-visible,button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
label{display:flex;gap:.4rem;align-items:center}
input[type=checkbox]{width:1.1rem;height:1.1rem;margin:0;accent-color:var(--accent)}
input:disabled+span{color:var(--muted)}
.status{color:var(--muted);font-size:.92rem}
.stop{margin-left:auto}
.idle{color:var(--warn);margin:.2rem 0 .6rem}
.panels{display:grid;gap:.75rem 1.25rem;grid-template-columns:repeat(auto-fit,minmax(17rem,1fr));margin:.2rem 0 .8rem}
fieldset{border:1px solid var(--line);border-radius:4px;margin:0;padding:.4rem .8rem .6rem}
legend{padding:0 .3rem;font-weight:600}
.kinds{display:flex;flex-wrap:wrap;gap:.15rem 1.1rem}
.count{color:var(--muted);font-size:.88rem;font-weight:400}
.help{color:var(--muted);font-size:.92rem;max-width:72ch;margin:.4rem 0}
</style></head><body><main>
<h1>Isaac Sim gezinti görünümü</h1>
<div class="view" id="view" tabindex="0" aria-label="Isaac Sim'in canlı görüntüsü; tıklayıp klavyeyle gezin">
<img id="img" alt="Isaac Sim'in canlı görüntüsü"><div class="hint" id="hint">Görüntüye bir kez tıklayın</div></div>
<div class="bar">
<label>Sahne <select id="scene"></select></label>
<label id="lookBox" hidden>Malzeme görünümü <select id="look"></select></label>
<label><input type="checkbox" id="auto" checked> Otomatik pozlama</label>
<button id="reset" type="button">Başa dönün</button>
<span class="status" id="status" aria-live="polite">Bağlanıyor</span>
<button id="stop" class="stop" type="button">Görüntüleyiciyi kapatın</button>
</div>
<p class="idle" id="idle" hidden></p>
<div class="panels" id="panels" hidden></div>
<p class="help">Görüntüye bir kez tıklayın. Sonra W ile ileri, S ile geri, A ile sola, D ile sağa gidin;
Q ile alçalın, E ile yükselin; Shift'i basılı tutarak hızlanın. Etrafa bakmak için görüntüyü fareyle sürükleyin ya
da ok tuşlarını kullanın.</p>
<p class="help">Bu görünüm, akıcı olsun diye gerçek zamanlı çizim kullanıyor; yol izlemeli kayıtlı kareler kadar
ayrıntılı değil. Gökyüzü de kayıtlı karelerdekinden farklı görünüyor. Otomatik pozlama yalnızca bu görünümde
karanlık yerleri aydınlatıyor; kayıtlı kareler değişmedi.</p>
<p class="help" id="siteHelp">Şantiye nesneleri artık sahnede; robot ve dron daha sonraki bir aşamada
gelecek. Nesne düğmeleri ve malzeme görünümü yalnızca bu görünümü değiştirir; etiketli kareler her zaman kendi
ayarlarıyla açılan sahnelerden üretilir. Malzeme görünümünü değiştirdiğinizde sahne yeniden açılır; bu birkaç
saniye sürer. Zemin kiri yalnızca gerçekçi görünümde açılıp kapanır; Eklenen nesneler kapalıyken o da kapalıdır.</p>
</main>
<script>
{
const $=id=>document.getElementById(id);
const view=$('view'),img=$('img'),hint=$('hint'),sel=$('scene'),lookSel=$('look'),lookBox=$('lookBox');
const auto=$('auto'),statusEl=$('status'),idleEl=$('idle'),panels=$('panels'),siteHelp=$('siteHelp');
const map={KeyW:'w',KeyA:'a',KeyS:'s',KeyD:'d',KeyQ:'q',KeyE:'e'};
const held=new Set();let fast=false,dx=0,dy=0,drag=null,lastNo=-1,lastUrl=null,shown=0,since=performance.now();
let rate=0,stopping=false,kindsSig='';
const wait=ms=>new Promise(r=>setTimeout(r,ms));
function post(path,body){return fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify(body)}).catch(()=>{});}
function send(){post('input',{keys:[...held].join(''),fast,dx,dy});dx=0;dy=0;}
function release(){held.clear();fast=false;dx=0;dy=0;}
const ENT={'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'};
function esc(t){return String(t).replace(/[&<>"']/g,c=>ENT[c]);}
view.addEventListener('keydown',e=>{
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  if(map[e.code]){held.add(map[e.code]);e.preventDefault();}
  else if(e.key==='Shift'){fast=true;}
  else if(e.key==='ArrowLeft'){dx-=20;e.preventDefault();}
  else if(e.key==='ArrowRight'){dx+=20;e.preventDefault();}
  else if(e.key==='ArrowUp'){dy-=20;e.preventDefault();}
  else if(e.key==='ArrowDown'){dy+=20;e.preventDefault();}});
view.addEventListener('keyup',e=>{if(map[e.code])held.delete(map[e.code]);if(e.key==='Shift')fast=false;send();});
view.addEventListener('blur',()=>{release();hint.hidden=false;send();});
view.addEventListener('focus',()=>{hint.hidden=true;});
view.addEventListener('pointerdown',e=>{view.focus();drag={x:e.clientX,y:e.clientY};
  view.setPointerCapture(e.pointerId);view.style.cursor='grabbing';});
view.addEventListener('pointermove',e=>{if(!drag)return;dx+=e.clientX-drag.x;dy+=e.clientY-drag.y;
  drag={x:e.clientX,y:e.clientY};});
const end=()=>{drag=null;view.style.cursor='grab';};
view.addEventListener('pointerup',end);view.addEventListener('pointercancel',end);
document.addEventListener('visibilitychange',()=>{release();
  if(!document.hidden){shown=0;since=performance.now();status();}});
setInterval(()=>{if(!document.hidden&&(held.size||dx||dy))send();},60);
async function frames(){for(;;){
  if(document.hidden||stopping){await wait(1000);continue;}
  try{const r=await fetch('frame.jpg?after='+lastNo,{cache:'no-store'});
    if(r.status===200){lastNo=Number(r.headers.get('X-Frame-Number'));const u=URL.createObjectURL(await r.blob());
      img.src=u;if(lastUrl)URL.revokeObjectURL(lastUrl);lastUrl=u;shown++;await wait(15);}
    else if(r.status===204){await wait(15);}
    else{await wait(500);}}
  catch(e){await wait(1000);}}}
function drawKinds(kinds,look){
  panels.hidden=!kinds.length;
  const sig=kinds.map(k=>k.key).join('|');
  if(sig!==kindsSig){kindsSig=sig;
    const box=k=>'<label><input type="checkbox" data-key="'+esc(k.key)+'"><span>'+esc(k.label)+
      ' <span class="count">('+esc(k.count)+')</span></span>'+
      (k.key==='dirt'?' <span class="count" data-note hidden>yalnızca gerçekçi görünümde</span>':'')+'</label>';
    panels.innerHTML=kinds.filter(k=>k.key.startsWith('group:')).map(g=>'<fieldset><legend>'+box(g)+
      '</legend><div class="kinds">'+kinds.filter(k=>k.group===g.group&&!k.key.startsWith('group:')).map(box).join('')+
      '</div></fieldset>').join('');}
  for(const k of kinds){const b=panels.querySelector('input[data-key="'+CSS.escape(k.key)+'"]');if(!b)continue;
    if(document.activeElement!==b)b.checked=!!k.on;
    b.disabled=k.key==='dirt'&&look==='browser';
    const c=b.parentElement.querySelector('.count');if(c)c.textContent='('+k.count+')';
    const note=b.parentElement.querySelector('[data-note]');if(note)note.hidden=!b.disabled;}}
panels.addEventListener('change',e=>{const key=e.target.dataset.key;if(key)post('kinds',{key,on:e.target.checked});});
async function status(){if(document.hidden||stopping)return;
  try{const r=await fetch('status',{cache:'no-store'});const s=await r.json();if(stopping)return;
    if(sel.options.length!==s.scenes.length){sel.innerHTML=s.scenes.map((t,i)=>'<option value="'+i+'">'+esc(t)+
      '</option>').join('');}
    if(document.activeElement!==sel)sel.value=String(s.scene);
    if(document.activeElement!==auto)auto.checked=!!s.auto;
    lookBox.hidden=s.looks.length<2;
    if(lookSel.options.length!==s.looks.length){lookSel.innerHTML=s.looks.map(l=>'<option value="'+esc(l.key)+'">'+
      esc(l.label)+'</option>').join('');}
    if(document.activeElement!==lookSel)lookSel.value=s.look;
    drawKinds(s.kinds,s.look);siteHelp.hidden=!s.kinds.length;
    const t=performance.now();rate=shown*1000/Math.max(t-since,1);shown=0;since=t;
    statusEl.textContent=s.message?s.message+'…':(rate>0?rate.toFixed(1).replace('.',',')+' kare/sn':'Hazır');
    idleEl.hidden=!(s.idle_left<=@IDLE_WARN@);
    if(!idleEl.hidden)idleEl.textContent='Görüntüleyici yaklaşık '+Math.max(1,Math.ceil(s.idle_left/60))+
      ' dakika içinde kendiliğinden kapanacak; açık kalması için görüntüye tıklayıp bir tuşa basın.';
  }catch(e){idleEl.hidden=true;statusEl.textContent='Bağlantı yok; görüntüleyici kapanmış olabilir.';}}
sel.addEventListener('change',()=>{post('scene',{i:Number(sel.value)});view.focus();});
lookSel.addEventListener('change',()=>{post('look',{look:lookSel.value});view.focus();});
auto.addEventListener('change',()=>post('exposure',{auto:auto.checked}));
$('reset').addEventListener('click',()=>post('reset',{}));
$('stop').addEventListener('click',()=>{
  if(!confirm('Görüntüleyici kapatılsın mı? GPU başka işler için boşalır; yeniden açmak için Claude\\'a yazın.'))return;
  stopping=true;idleEl.hidden=true;post('stop',{});statusEl.textContent='Görüntüleyici kapatılıyor…';stopped();});
async function stopped(){for(let k=0;k<60;k++){await wait(1000);
  try{const r=await fetch('status',{cache:'no-store'});if(!r.ok)throw 0;}
  catch(e){statusEl.textContent='Görüntüleyici kapandı; GPU boşaldı. Sayfa artık güncellenmeyecek.';return;}}
  stopping=false;statusEl.textContent='Görüntüleyici hâlâ açık görünüyor; birkaç saniye sonra yeniden deneyin.';}
setInterval(status,1000);status();frames();
}
</script></body></html>
""".replace("@IDLE_WARN@", str(IDLE_WARN))
