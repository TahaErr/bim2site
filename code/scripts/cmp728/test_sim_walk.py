"""Tests of sim_walk.py, the CMP 728 simulator walk viewer.

Run: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/test_sim_walk.py   (also runs under pytest)
CPU only. It reads only what sim_walk.py reads, starts the viewer's HTTP server on free 127.0.0.1 ports and stops it
again, and runs `node --check` on the page's script in a temporary folder (skipped without node). The reserved ports
are never bound: those tests replace the server and the world by stubs that fail if they are ever built.
"""
from __future__ import annotations

import base64
import http.client
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import sim_walk as SW  # noqa: E402
from shapely.geometry import Point, Polygon  # noqa: E402
from shapely.prepared import prep  # noqa: E402

KEY_RE = re.compile(r"\b(?:C\d{2,3}|S\d{4})(?:@\d+)?\b")          # element keys such as C82, S9022, S9021@42
DCODE_RE = re.compile(r"\bD\d{1,3}\b")
_WORLD = None


def world() -> SW.World:
    global _WORLD
    if _WORLD is None:
        _WORLD = SW.World()
    return _WORLD


def defaults(w: SW.World) -> None:
    w.settings({"arm": "plain", "stage_mode": "concrete", "slab_above": True, "mode": "free", "res": "640"})
    w.reset_pose()


def decode(data) -> np.ndarray:
    if isinstance(data, str):
        assert data.startswith("data:image/jpeg;base64,")
        data = base64.b64decode(data.split(",", 1)[1])
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert img is not None
    return img


def _ratio(e) -> float:
    return max(e["A"], e["B"]) / min(e["A"], e["B"])


# ------------------------------------------------------------------------------------------------ geometry
def test_walkable_area():
    w = world()
    defaults(w)
    assert w.ok(w.x, w.y), "the start pose must be walkable"
    assert -math.pi <= w.start[2] <= math.pi
    for e in w.site["elements"]:
        assert not w.ok(*e["center"]), "an element centre is walkable"
    for o in w.site["openings"]:
        p = Polygon(o).representative_point()
        assert not w.ok(p.x, p.y), "a slab opening is walkable"
    x0, y0, x1, y1 = w.site["free"].bounds
    assert not w.ok(x0 - 1.0, y0 - 1.0) and not w.ok(x1 + 1.0, y1 + 1.0)


def test_element_kinds():
    w = world()
    assert SW.element_kind({"A": 1.375, "B": 0.125}) == "perde" and SW.element_kind({"A": 0.25, "B": 0.25}) == "kolon"
    ratios = [_ratio(e) for e in w.site["elements"]]
    assert max(r for r in ratios if r < 4.0) < 3.8 and min(r for r in ratios if r >= 4.0) > 5.9, "no clean gap"
    assert w.kinds.count("kolon") == 25 and w.kinds.count("perde") == 26
    odd = []
    for k, e, kind in zip(w.keys, w.site["elements"], w.kinds):
        assert kind == ("perde" if _ratio(e) >= 4.0 else "kolon")
        if k.startswith("C"):
            assert kind == "perde", k                 # every drawing-tagged wall is wall-shaped
        elif kind == "perde":
            odd.append(k)
    assert len(odd) == 1, odd                         # the one 'S' element of wall shape (0.25 x 1.85 m)


def test_unicycle_is_exact():
    x, y, p = 0.0, 0.0, 0.3
    for _ in range(100):                                      # one full circle in 100 steps
        x, y, p = SW.unicycle(x, y, p, 0.5, 0.5, (2.0 * math.pi / 0.5) / 100)
    assert abs(x) < 1e-9 and abs(y) < 1e-9
    x, y, p = SW.unicycle(0.0, 0.0, 0.0, 0.5, 0.5, math.pi / 0.5)   # half circle of radius v / w = 1 m
    assert abs(x) < 1e-9 and abs(y - 2.0) < 1e-9 and abs(p - math.pi) < 1e-12
    x, y, p = SW.unicycle(1.0, 2.0, math.pi / 2, 0.4, 0.0, 2.0)
    assert abs(x - 1.0) < 1e-12 and abs(y - 2.8) < 1e-12


def test_robot_limits():
    w = world()
    defaults(w)
    w.settings({"mode": "robot"})
    dt = 0.05
    for keys in ({"back": True}, {"fwd": True}, {"fwd": True, "left": True}, {"back": True}, {"right": True}, {}):
        prev_v, prev_w = w.v, w.w
        for _ in range(40):
            info = w.step(keys, dt)
            assert 0.0 <= w.v <= SW.ROBOT_V + 1e-12, "the robot reversed or exceeded its speed"
            assert abs(w.w) <= SW.ROBOT_W + 1e-12
            if not info["bumped"]:
                assert abs(w.v - prev_v) <= SW.ROBOT_A * dt + 1e-12
            assert abs(w.w - prev_w) <= SW.ROBOT_ALPHA * dt + 1e-12
            prev_v, prev_w = w.v, w.w
    for _ in range(60):                                       # released keys: the robot comes to rest
        w.step({}, dt)
    assert w.v == 0.0 and w.w == 0.0
    w.step({"fwd": True, "left": True}, 0.3)
    for _ in range(80):                                       # brake to rest: no negative zero in the readout
        w.step({"back": True}, dt)
    s = w.state()
    assert str(s["v"]) == "0.0" and str(s["w"]) == "0.0", (s["v"], s["w"])
    w.settings({"mode": "free"})
    assert w.v == 0.0 and w.w == 0.0
    defaults(w)


def test_no_walking_into_an_element():
    w = world()
    defaults(w)
    e = min(w.site["elements"], key=lambda e: math.hypot(e["center"][0] - w.x, e["center"][1] - w.y))
    w.psi = math.atan2(e["center"][1] - w.y, e["center"][0] - w.x)
    bumped = False
    for _ in range(200):
        bumped |= w.step({"fwd": True}, 0.1)["bumped"]
        assert w.ok(w.x, w.y)
    assert bumped, "walking straight at an element never bumped"
    d = Polygon(e["corners"]).distance(Point(w.x, w.y))
    assert d >= SW.RADIUS + SW.PANEL_ROOM - 1e-6, d
    assert w.step({"fwd": True}, float("nan"))["bumped"] is False      # a NaN step does nothing
    assert all(math.isfinite(v) for v in (w.x, w.y, w.psi))
    defaults(w)


def test_teleport():
    w = world()
    defaults(w)
    e = w.site["elements"][0]
    assert w.teleport(*e["center"]) is False
    assert w.teleport(float("inf"), 0.0) is False
    x, y = w.start[0], w.start[1]
    assert w.teleport(x, y) is True and (w.x, w.y) == (x, y)


# ------------------------------------------------------------------------------------------------ clutter
def test_clutter_in_front_and_kept_in_place():
    w = world()
    defaults(w)
    w.settings({"arm": "clutter"})
    assert w.scene["arm"] == "appearance" and w.scene["band"] is None
    assert w.state()["clutter_items"] >= 1 and w.clutter_polys and w.ok(w.x, w.y)
    cam, aim = w.clutter_pose
    h = np.array([math.cos(cam["psi"]), math.sin(cam["psi"])])
    cents = [np.asarray(p, float).mean(0) for p in w.clutter_polys]
    ahead = np.mean([float(np.dot(c - np.array([cam["x"], cam["y"]]), h)) > 0.0 for c in cents])
    assert ahead >= 0.7, "most clutter must stand in front of the pose it was drawn from (%.2f)" % ahead
    pose_before = (cam["x"], cam["y"], cam["psi"])
    for _ in range(10):                                       # walk away, then change the stages
        w.step({"fwd": True, "left": True}, 0.2)
    w.settings({"stage_mode": "formwork"})
    cam2, _ = w.clutter_pose
    assert (cam2["x"], cam2["y"], cam2["psi"]) == pose_before, "a stage change moved the clutter's pose"
    w.settings({"new_clutter": True})
    cam3, _ = w.clutter_pose
    assert (cam3["x"], cam3["y"]) == (w.x, w.y), "a redraw must start from the current pose"
    defaults(w)
    assert w.clutter_polys == [] and w.clutter_block is None and w.clutter_pose is None


def test_aim_straight_ahead_without_an_element_in_view():
    w = world()
    defaults(w)
    found = False
    for k in range(64):                                       # a heading with no element in the view cone
        w.psi = SW._wrap(k * math.pi / 32.0)
        if w._in_view_element() is None:
            found = True
            break
    if not found:
        print("SKIP test_aim_straight_ahead_without_an_element_in_view: every heading sees an element")
        defaults(w)
        return
    aim = w._aim()
    if any(np.allclose(aim, e["center"]) for e in w.site["elements"]):
        defaults(w)                                   # less than 2 m free ahead: the nearest element within 90 deg
        return
    d = math.hypot(aim[0] - w.x, aim[1] - w.y)
    assert SW.AIM_MIN_RUN - 1e-9 <= d <= SW.AIM_AHEAD + 1e-9, d
    assert abs(SW._wrap(math.atan2(aim[1] - w.y, aim[0] - w.x) - w.psi)) < 1e-9
    defaults(w)


def test_reset_out_of_clutter_and_moving_away():
    w = world()
    defaults(w)
    w.settings({"arm": "clutter"})
    sx, sy = w.start[0], w.start[1]
    w.clutter_geom = Point(sx + 0.15, sy).buffer(0.05)         # a fake item covering the start
    w.clutter_block = prep(w.clutter_geom.buffer(SW.CLUTTER_ROOM))
    w.x, w.y = sx + 3.0, sy
    w.reset_pose()
    assert (w.x, w.y) == (sx, sy) and w.ok(w.x, w.y), "reset must leave the start clear of clutter"
    dx, dy = 1.0, 0.0
    for k in range(8):                                        # covered again: only moves away are allowed
        dx, dy = math.cos(k * math.pi / 4.0), math.sin(k * math.pi / 4.0)
        if w.walk.contains(Point(w.x - 0.05 * dx, w.y - 0.05 * dy)):
            break
    w.clutter_geom = Point(w.x + 0.15 * dx, w.y + 0.15 * dy).buffer(0.05)
    w.clutter_block = prep(w.clutter_geom.buffer(SW.CLUTTER_ROOM))
    assert not w.ok(w.x, w.y)
    assert w._may_move(w.x + 0.05 * dx, w.y + 0.05 * dy) is False
    assert w._may_move(w.x - 0.05 * dx, w.y - 0.05 * dy) is True
    # a thin item (a 5 cm tube) 0.09 m ahead: a 0.30 m step must not jump it, although it ends farther away
    x0, y0 = w.x, w.y
    w.clutter_geom = Polygon([(x0 + 0.09, y0 - 1.0), (x0 + 0.14, y0 - 1.0), (x0 + 0.14, y0 + 1.0),
                              (x0 + 0.09, y0 + 1.0)])
    w.clutter_block = prep(w.clutter_geom.buffer(SW.CLUTTER_ROOM))
    if w.walk.contains(Point(x0 + 0.30, y0)):
        assert w._may_move(x0 + 0.30, y0) is False, "jumped through a thin item"
    # inside a 1 m square near its west edge: out through the near edge yes, through to the far side no
    w.clutter_geom = Polygon([(x0 - 0.1, y0 - 0.5), (x0 + 0.9, y0 - 0.5), (x0 + 0.9, y0 + 0.5), (x0 - 0.1, y0 + 0.5)])
    w.clutter_block = prep(w.clutter_geom.buffer(SW.CLUTTER_ROOM))
    if w.walk.contains(Point(x0 - 0.2, y0)):
        assert w._may_move(x0 - 0.2, y0) is True
    if w.walk.contains(Point(x0 + 1.0, y0)):
        assert w._may_move(x0 + 1.0, y0) is False, "passed through an item"
    # no free point needed: the nudge moves the camera out of the clutter margin
    w.clutter_geom = Point(x0 + 0.1, y0).buffer(0.05)
    w.clutter_block = prep(w.clutter_geom.buffer(SW.CLUTTER_ROOM))
    assert not w.ok(x0, y0) and w._nudge_free() and w.ok(w.x, w.y)
    assert math.hypot(w.x - x0, w.y - y0) <= SW.NUDGE_MAX + 1e-9
    defaults(w)


def test_notice_after_a_nudge_is_shown_once():
    w = world()
    defaults(w)
    saved = SW.World._nudge_free
    SW.World._nudge_free = lambda self: True
    try:
        w.settings({"stage_mode": "mixed"})
    finally:
        SW.World._nudge_free = saved
    assert w.state()["notice"] and w.state()["notice"] is None
    defaults(w)


def test_aim_points_onto_the_floor():
    w = world()
    defaults(w)
    rng = np.random.default_rng(0)
    x0, y0, x1, y1 = w.walk_bim.bounds
    tried = 0
    while tried < 40:
        x, y = float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1))
        if not w.ok(x, y):
            continue
        w.x, w.y, w.psi = x, y, float(rng.uniform(-math.pi, math.pi))
        if w._in_view_element() is not None:
            continue
        tried += 1
        aim = w._aim()
        is_elem = any(np.allclose(aim, e["center"]) for e in w.site["elements"])
        on_floor = w.walk.contains(Point(float(aim[0]), float(aim[1])))
        far = math.hypot(aim[0] - x, aim[1] - y)
        assert is_elem or (on_floor and far >= SW.AIM_MIN_RUN - 1e-9) or abs(far - SW.AIM_AHEAD) < 1e-9, (x, y)
    defaults(w)


# ------------------------------------------------------------------------------------------------ scene
def test_stage_modes():
    w = world()
    defaults(w)
    for m in ("concrete", "formwork", "starter_bars"):
        w.settings({"stage_mode": m})
        assert set(w.stages.values()) == {m}
    assert w.state()["warnings"], "starter bars under a slab must raise the warning"
    w.settings({"stage_mode": "ordered", "slab_above": True})
    assert "starter_bars" not in set(w.stages.values()) and w.state()["warnings"] == []
    w.settings({"stage_mode": "ordered", "slab_above": False})
    assert w.state()["warnings"] == []
    w.settings({"stage_mode": "mixed", "slab_above": True})
    a = dict(w.stages)
    w.settings({"new_stages": True})
    b = dict(w.stages)
    assert a != b and len(set(b.values())) >= 2
    w.stage_seed -= 1
    assert w.stage_map() == a, "stage maps are reproducible from their seed"
    w.stage_seed += 1
    defaults(w)


def test_frames_of_every_arm():
    w = world()
    defaults(w)
    for arm in SW.ARMS:
        w.settings({"arm": arm})
        img = decode(w.render()["jpg"])
        assert img.shape == (360, 640, 3)
        assert float(img.std()) > 5.0, "a blank frame"
    w.settings({"arm": "appearance"})
    assert w.render()["jpg"] == w.render()["jpg"], "the look must not change between frames"
    a = w.render()["jpg"]
    w.settings({"new_look": True})
    assert w.render()["jpg"] != a
    w.settings({"res": "960"})
    assert decode(w.render()["jpg"]).shape == (540, 960, 3)
    s = w.state()
    assert 0.0 <= s["psi_deg"] < 360.0 and str(s["v"]) == "0.0" and str(s["w"]) == "0.0"
    defaults(w)


def test_center_element_and_crop():
    w = world()
    defaults(w)
    w.settings({"stage_mode": "formwork"})
    for e in w.site["elements"]:
        for k in range(16):
            a = k * math.pi / 8.0
            for d in (3.0, 4.5):
                x, y = e["center"][0] + d * math.cos(a), e["center"][1] + d * math.sin(a)
                if not w.ok(x, y):
                    continue
                w.x, w.y, w.psi, w.pitch = float(x), float(y), math.atan2(-math.sin(a), -math.cos(a)), 0.0
                w.render()
                c = w.last_center
                if c is None or c["id"] != e["id"]:
                    continue
                assert c["stage"] == "formwork"
                assert c["kind"] == ("perde" if _ratio(e) >= 4.0 else "kolon")
                assert 0.5 < c["dist"] < d + 0.01, c
                crop = w.crop()
                assert crop["crop"] is not None and crop["stage"] == "formwork"
                assert decode(crop["crop"]).shape == (768, 576, 3)
                assert 0.0 < crop["vis_frac"] <= 1.0
                defaults(w)
                return
    raise AssertionError("no element was found under the crosshair from any tried pose")


# ------------------------------------------------------------------------------------------------ server
def _request(port: int, method: str, path: str, body=None, host=None, origin=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    headers = {"Host": host or ("127.0.0.1:%d" % port)}
    data = None
    if body is not None:
        data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if origin is not None:
        headers["Origin"] = origin
    conn.request(method, path, body=data, headers=headers)
    r = conn.getresponse()
    out = r.status, r.read()
    conn.close()
    return out


def _no_codes(raw: bytes) -> None:
    obj = json.loads(raw)
    for k in ("frame", "crop"):
        obj.pop(k, None)
    txt = json.dumps(obj, ensure_ascii=False)
    assert not KEY_RE.search(txt) and not DCODE_RE.search(txt), txt[:200]


def test_http_server():
    w = world()
    defaults(w)
    httpd = SW.make_server(0, w)
    port = int(httpd.server_address[1])
    assert httpd.server_address[0] == "127.0.0.1"
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    idle = socket.create_connection(("127.0.0.1", port))      # an idle connection must not block the server
    try:
        t0 = time.perf_counter()
        st, html = _request(port, "GET", "/")
        assert st == 200 and "Simülatörde gezinti" in html.decode("utf-8")
        assert time.perf_counter() - t0 < 5.0, "an idle connection blocked the server"
        st, raw = _request(port, "GET", "/api/plan")
        plan = json.loads(raw)
        assert st == 200 and len(plan["elements"]) == 51 and 88.0 < plan["hfov_deg"] < 90.0
        _no_codes(raw)
        st, raw = _request(port, "POST", "/api/step", {"keys": {"fwd": True}, "dt": 0.1})
        j = json.loads(raw)
        assert st == 200 and j["ok"] and decode(j["frame"]).shape == (360, 640, 3) and "state" in j
        _no_codes(raw)
        st, raw = _request(port, "POST", "/api/settings", {"arm": "clutter"}, origin="http://127.0.0.1:%d" % port)
        assert st == 200 and json.loads(raw)["state"]["arm"] == "clutter"
        _no_codes(raw)
        st, raw = _request(port, "POST", "/api/crop", {})
        assert st == 200 and json.loads(raw)["ok"]
        _no_codes(raw)
        st, raw = _request(port, "POST", "/api/settings", {"arm": "nonsense"})
        assert st == 400 and json.loads(raw)["error"] == "Geçersiz ayar."
        assert _request(port, "POST", "/api/step", b"{not json")[0] == 400
        assert _request(port, "POST", "/api/teleport", {"x": "a", "y": 1})[0] == 400
        assert _request(port, "POST", "/api/step", b'{"dt": 1' + b"0" * 400 + b"}")[0] == 400   # OverflowError
        assert _request(port, "POST", "/api/step", b"[" * 4000)[0] == 400                        # RecursionError
        assert _request(port, "POST", "/api/step", {"keys": [1, 2]})[0] == 400
        assert _request(port, "POST", "/api/settings", {"res": [1]})[0] == 400
        assert _request(port, "GET", "/api/nothing")[0] == 404
        assert _request(port, "GET", "/../sim_walk.py")[0] == 404
        assert _request(port, "GET", "/", host="evil.example:%d" % port)[0] == 403
        assert _request(port, "POST", "/api/step", {"keys": {}}, origin="http://evil.example")[0] == 403
        assert _request(port, "POST", "/api/step", b"x" * (SW.MAX_BODY + 1))[0] == 413
        st, raw = _request(port, "POST", "/api/reset", {})
        assert st == 200 and json.loads(raw)["ok"] and "clutter" in json.loads(raw)
        try:                                                  # the port is held exclusively
            SW.make_server(port, w)
        except SystemExit as e:
            assert "in use" in str(e)
        else:
            raise AssertionError("a second server bound the same port")
    finally:
        idle.close()
        httpd.shutdown()
        httpd.server_close()
    defaults(w)


def test_port_guard():
    class Boom:
        def __init__(self, *a, **k):
            raise AssertionError("built a server or a world for a refused port")

    def no_probe(port):
        raise AssertionError("probed port %d: the reserved-port check did not come first" % port)

    saved = SW._ExclusiveServer, SW.World, SW._port_busy
    SW._ExclusiveServer, SW.World, SW._port_busy = Boom, Boom, no_probe
    try:
        for argv, words in ((["--port", "8774"], "blind-check"), (["--port", "8780"], "label page"),
                            (["--port", "80"], "1024..65535")):
            try:
                SW.main(argv)
            except SystemExit as e:
                assert "refused" in str(e) and words in str(e), e
            else:
                raise AssertionError("port %s was not refused" % argv[1])
        for p, words in ((8774, "blind-check"), (8780, "label page")):
            try:
                SW.make_server(p)
            except SystemExit as e:
                assert "refused" in str(e) and words in str(e)
            else:
                raise AssertionError("make_server accepted port %d" % p)
    finally:
        SW._ExclusiveServer, SW.World, SW._port_busy = saved


# ------------------------------------------------------------------------------------------------ text and rules
def test_page_script_parses():
    node = shutil.which("node")
    if node is None:
        print("SKIP test_page_script_parses: node not found")
        return
    html = open(SW.PAGE, encoding="utf-8").read()
    scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
    assert len(scripts) == 1
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "page.js")
        with open(p, "w", encoding="utf-8") as f:
            f.write(scripts[0])
        subprocess.run([node, "--check", p], check=True)


def test_no_codes_and_no_real_data_paths():
    html = open(SW.PAGE, encoding="utf-8").read()
    assert not KEY_RE.search(html), "an element key in the page"
    assert not DCODE_RE.search(html), "a protocol decision code in the page"
    src = open(os.path.join(HERE, "sim_walk.py"), encoding="utf-8").read()
    code = re.sub(r'""".*?"""', "", src, flags=re.S)
    for bad in ("work/frames", "crops", "CLOSED_KEYS", "closed_labels", "labels/", "preds", "twin", "sealed",
                "floor_states", "views.json", "poses.csv"):
        assert bad not in code, "sim_walk.py code mentions %r" % bad


def _main() -> None:
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("PASS", name, flush=True)
    print("%d of %d tests passed" % (len(tests), len(tests)))


if __name__ == "__main__":
    _main()
