"""sim_walk.py -- CMP 728: walk through the BIM simulator yourself (a local, interactive viewer).

NEW file, written 2026-11-29 when the user asked whether they could walk around inside the simulator themself. It
is a tool, not a study: it changes no registered result, writes no file of its own and belongs to no registered run.

Page and server
- http://127.0.0.1:8781/ by default. The server binds to 127.0.0.1 only and takes the port exclusively: a port that
  another server already holds is refused, and ports 8774 (the PhD blind-check page) and 8780 (the Kat_1 label page)
  are refused by number.
- It answers only requests whose Host header names that address. A POST that carries an Origin header must name the
  same address, so another web page can neither read nor drive it.
- Threaded, with a 10 s socket timeout, so an idle browser connection cannot block it. One lock serialises every
  call into the world.
- The page is sim_walk_page.html next to this file; it is the only file the server sends.

The world
- The simulator's storey: sim_render._site(), i.e. the 51 target elements, the 4 core walls, the slab outline and
  its 8 openings, all from the BIM-derived plan files.
- Element kinds go by the footprint, as posthoc_kat1's WALL_RATIO (E7 rule 5): long / short >= 4 is a wall
  (perde), anything else a column (kolon). The footprints separate cleanly (column ratios up to 3.7, walls from 6.0),
  giving 25 columns and 26 walls. The drawing tags ('S' column, 'C' wall, E7 rule 1) agree for 50 of the 51; the
  one 'S' element of 0.25 x 1.85 m is shown as the wall it looks like.
- Storey heights are fixed at a beam soffit of 2.60 m and a slab soffit of 3.05 m. This is the storey of
  sim_dataset.py's numba warm-up render, inside the D7 ranges. The slab above is on or off.
- Every element's stage comes from a mode:
  - all concrete, all formwork or all starter bars;
  - mixed as in training: sim_render.sample_stages, the neighbour rule of protocol D7, around a random element and
    stage;
  - mixed in construction order: the user's rule (a) of protocol D89, no starter bars under a slab. Under a slab
    each element is concrete (p 0.6) or formwork; without one it takes one of the three stages at random.
- The look of one of the three arms:
  - plain and appearance use the arms' own shading;
  - clutter uses one draw of sim_render's clutter placer and items, shaded as the appearance arm.
- How the clutter is drawn:
  - The draw is made from the pose where the arm was chosen or a redraw was asked for. Its sector is centred on the
    element nearest the view axis if one lies within 40 deg and 1-15 m. Otherwise it is centred on the farthest free
    point straight ahead (up to 6 m) if at least 2 m are free, else on the nearest element within 90 deg, else on a
    point 6 m straight ahead. A draw with no item is reported on the page.
  - It stays in the world while walking. A change of the stages or of the slab draws it again from that same pose,
    because the items must clear the new element envelopes, and props stand only under a slab. If such a draw
    covers the camera, the camera moves to the nearest free point (up to 3 m), and the page says so.
  - 'Başa dön' draws it again in front of the start if it covers the start.
  - The clutter arm's per-crop devices, the redraws for visibility and the foreground band, are left out.
- Frames: sim_render.render_crop over the whole 1920 x 1080 camera frame (the real frames' intrinsics), downscaled
  to 640 x 360 or 960 x 540.
  - The appearance look is drawn from a fixed look seed, so it does not flicker between frames; a new seed redraws
    it. The look covers the light, the palettes, the background and the photometric stage.
  - render_crop draws the background at the output size from the same stream before the photometric stage, so
    changing the resolution also changes the photometric draws and the background.

Movement
- Free walking: 1.2 m/s, 60 deg/s, sideways steps allowed.
- Robot: the unicycle model with robot.py's limits (0 <= v <= 0.5 m/s, |w| <= 1.0 rad/s, |dv/dt| <= 0.5 m/s^2,
  |dw/dt| <= 2.0 rad/s^2), integrated exactly. As in robot.py the robot never reverses; 'back' brakes. A collision
  stops the forward motion at once; turning in place stays possible.
- The camera is level at 1.43 m, the robot camera of CONTRACTS.md v2; the view tilts from 40 deg up to 40 deg down.
- Collisions:
  - the camera centre must stay 0.30 m (robot.py's radius) inside the slab and away from the openings;
  - it must keep 0.45 m from every element and core wall (0.30 m plus 0.15 m for formwork panels and soldiers);
  - it must keep 0.25 m from every clutter item.
  A pose that clutter still covers (no free point within 3 m) may only move along a path whose signed distance to
  the clutter never decreases (checked every 2 cm), so it cannot pass through an item.

What it reads
- The frozen scripts sim_render.py, croprule.py, site_geom.py and scripts/syn_render.py, imported and never changed,
  and the BIM-derived plan files that they read. Also sim_walk_page.html.
- Never a real image or crop, a twin, a label, a prediction or anything held back.
- The numba kernels load from sim_render's own cache (work/out/cmp728/dev/numba_cache), which numba may extend.

CLI:  PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim_walk.py [--port 8781]
Test: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/test_sim_walk.py
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import socket
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import croprule  # noqa: E402
import sim_render as S  # noqa: E402
from shapely.geometry import Point, Polygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from shapely.prepared import prep  # noqa: E402

PAGE = os.path.join(HERE, "sim_walk_page.html")
HOST = "127.0.0.1"
DEFAULT_PORT = 8781
RESERVED_PORTS = {8774: "the PhD blind-check page", 8780: "the Kat_1 label page"}
MAX_BODY = 4096
SOCKET_TIMEOUT = 10.0                                            # s per socket operation

FREE_V, FREE_W, FREE_SIDE = 1.2, math.radians(60.0), 0.8         # m/s, rad/s, m/s
ROBOT_V, ROBOT_W, ROBOT_A, ROBOT_ALPHA = 0.5, 1.0, 0.5, 2.0     # robot.py V_MAX, W_MAX, A_MAX, ALPHA_MAX
RADIUS, PANEL_ROOM, CLUTTER_ROOM = 0.30, 0.15, 0.25             # robot.py RADIUS; formwork panels; clutter items
CAM_H, PITCH0 = 1.43, 0.0                                        # CONTRACTS.md v2 robot camera: level, 1.43 m
PITCH_MIN, PITCH_MAX, LOOK_RATE = -40.0, 40.0, 45.0              # deg (+ = nose down); deg/s
DT_MAX = 0.25                                                    # s, the longest integration step
VIEW_CONE, VIEW_NEAR, VIEW_FAR, AIM_AHEAD, AIM_MIN_RUN = math.radians(40.0), 1.0, 15.0, 6.0, 2.0
WALL_RATIO = 4.0                                                 # posthoc_kat1.WALL_RATIO (E7 rule 5)
NUDGE_STEP, NUDGE_MAX, PATH_STEP = 0.1, 3.0, 0.02                # m
STOREY = {"beam_soffit": 2.60, "slab_soffit": 3.05}
RESOLUTIONS = {"640": (640, 360), "960": (960, 540)}
ARMS = ("plain", "appearance", "clutter")
STAGE_MODES = ("concrete", "formwork", "starter_bars", "mixed", "ordered")
MOVE_MODES = ("free", "robot")
KEY_NAMES = ("fwd", "back", "left", "right", "sleft", "sright", "up", "down")
JPEG_Q = 85
FULL_FRAME = [0, 0, S.FRAME_W, S.FRAME_H]


class BadRequest(ValueError):
    """A request the viewer refuses; its message is plain Turkish for the page."""


# ------------------------------------------------------------------------------------------------ helpers
def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(d: float, m: float) -> float:
    return max(-m, min(m, d))


def _r(x: float, nd: int) -> float:
    """Rounded, without a negative zero."""
    return round(float(x), nd) + 0.0


def unicycle(x: float, y: float, psi: float, v: float, w: float, dt: float) -> tuple[float, float, float]:
    """The exact pose after dt at constant v and w (unicycle model)."""
    if abs(w) < 1e-9:
        return x + v * dt * math.cos(psi), y + v * dt * math.sin(psi), psi
    p1 = psi + w * dt
    return x + v / w * (math.sin(p1) - math.sin(psi)), y - v / w * (math.cos(p1) - math.cos(psi)), p1


def element_kind(e: dict) -> str:
    """'perde' if the footprint's long / short side >= WALL_RATIO (posthoc_kat1, E7 rule 5), else 'kolon'."""
    return "perde" if max(e["A"], e["B"]) >= WALL_RATIO * min(e["A"], e["B"]) else "kolon"


def _poly(p) -> list:
    return [[round(float(x), 3), round(float(y), 3)] for x, y in np.asarray(p, float)]


def _data_url(jpg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")


def clutter_polygons(arrays: dict) -> list:
    """Plan footprints of the prisms in a finalized sim_render prism array."""
    n = int(arrays.get("n", 0) or 0)
    if n == 0:
        return []
    vs, verts = arrays["vstart"], arrays["verts"]
    return [np.asarray(verts[vs[i]:vs[i + 1]], float) for i in range(n)]


# ------------------------------------------------------------------------------------------------ the world
class World:
    """Settings, pose and scene of the viewer. Not thread-safe: the server serialises every call with one lock."""

    def __init__(self):
        self.site = S._site()
        self.keys = list(self.site["keys"])
        self.kinds = [element_kind(e) for e in self.site["elements"]]
        self.walk_bim = self.site["free"].buffer(-RADIUS).difference(self.site["obst"].buffer(RADIUS + PANEL_ROOM))
        self.walk = prep(self.walk_bim)
        self.clutter_geom = None
        self.clutter_block = None
        self.clutter_polys: list = []
        self.clutter_pose = None                      # (camera dict, aim point) of the current clutter draw
        self.arm, self.stage_mode, self.slab_above, self.mode, self.res_key = "plain", "concrete", True, "free", "640"
        self.look_seed, self.stage_seed, self.clutter_seed = 1, 1, 1
        self.last_center = None
        self.notice = None                            # a one-time message for the page
        self.start = self._start_pose()
        self.reset_pose()
        self.rebuild()

    # pose ---------------------------------------------------------------------------------------
    def _start_pose(self) -> tuple[float, float, float]:
        """The walkable grid point (0.25 m) nearest the slab centroid, facing its longest free run."""
        c = Polygon(self.site["outline"]).centroid
        x0, y0, x1, y1 = self.walk_bim.bounds
        best = None
        for x in np.arange(math.floor(x0), x1, 0.25):
            for y in np.arange(math.floor(y0), y1, 0.25):
                if self.walk.contains(Point(float(x), float(y))):
                    d = math.hypot(float(x) - c.x, float(y) - c.y)
                    if best is None or d < best[0]:
                        best = (d, float(x), float(y))
        if best is None:
            raise RuntimeError("no walkable point on the storey")
        _, x, y = best
        runs = []
        for k in range(16):
            a = k * math.pi / 8.0
            r = 0.0
            while r < 30.0 and self.walk.contains(Point(x + (r + 0.25) * math.cos(a), y + (r + 0.25) * math.sin(a))):
                r += 0.25
            runs.append((r, -k, a))
        return x, y, _wrap(max(runs)[2])

    def reset_pose(self) -> None:
        self.x, self.y, self.psi = self.start
        self.pitch, self.v, self.w = PITCH0, 0.0, 0.0
        if self.clutter_block is not None and not self.ok(self.x, self.y):
            self.clutter_pose = None                  # the clutter covers the start: draw it again in front of it
            self.rebuild()

    def camera(self) -> dict:
        return {"x": self.x, "y": self.y, "psi": self.psi, "cam_h": CAM_H, "pitch_deg": self.pitch, "roll_deg": 0.0}

    def ok(self, x: float, y: float) -> bool:
        """True if the camera centre may stand at (x, y): inside the walkable storey and clear of clutter."""
        p = Point(float(x), float(y))
        return bool(self.walk.contains(p)) and (self.clutter_block is None or not self.clutter_block.contains(p))

    def _clutter_sd(self, p: Point) -> float:
        """Signed distance to the clutter footprints: positive outside, negative inside."""
        g = self.clutter_geom
        assert g is not None, "no clutter"
        d = float(g.distance(p))
        return d if d > 0.0 else -float(g.boundary.distance(p))

    def _may_move(self, x: float, y: float) -> bool:
        if self.ok(self.x, self.y):
            return self.ok(x, y)
        if self.clutter_geom is None:                 # not covered by clutter: the BIM alone decides
            return bool(self.walk.contains(Point(float(x), float(y))))
        # covered by clutter: only a path whose signed clutter distance never decreases (no passing through items)
        n = max(1, int(math.ceil(math.hypot(x - self.x, y - self.y) / PATH_STEP)))
        prev = self._clutter_sd(Point(self.x, self.y))
        for i in range(1, n + 1):
            t = i / n
            p = Point(self.x + t * (x - self.x), self.y + t * (y - self.y))
            if not self.walk.contains(p):
                return False
            d = self._clutter_sd(p)
            if d < prev - 1e-9:
                return False
            prev = d
        return True

    def _nudge_free(self) -> bool:
        """Move to the nearest pose clear of clutter (rings every 0.1 m up to 3 m); True if the camera moved."""
        if self.ok(self.x, self.y):
            return False
        for i in range(1, int(round(NUDGE_MAX / NUDGE_STEP)) + 1):
            r = NUDGE_STEP * i
            for k in range(24):
                a = k * math.pi / 12.0
                x, y = self.x + r * math.cos(a), self.y + r * math.sin(a)
                if self.ok(x, y):
                    self.x, self.y, self.v, self.w = x, y, 0.0, 0.0
                    return True
        return False

    def step(self, keys: dict, dt: float) -> dict:
        """Advance the pose by dt seconds with the held keys; returns {'bumped': bool}."""
        dt = float(dt)
        dt = min(max(dt, 0.0), DT_MAX) if math.isfinite(dt) else 0.0
        k = {n: bool(keys.get(n)) for n in KEY_NAMES}
        fwd, turn = int(k["fwd"]) - int(k["back"]), int(k["left"]) - int(k["right"])
        side, look = int(k["sleft"]) - int(k["sright"]), int(k["down"]) - int(k["up"])
        self.pitch = min(max(self.pitch + look * LOOK_RATE * dt, PITCH_MIN), PITCH_MAX)
        if self.mode == "robot":                      # forward only, as robot.py; 'back' brakes
            v = self.v + _clamp((ROBOT_V if fwd > 0 else 0.0) - self.v, ROBOT_A * dt)
            w = self.w + _clamp(ROBOT_W * turn - self.w, ROBOT_ALPHA * dt)
            side = 0
        else:
            v, w = FREE_V * fwd, FREE_W * turn
        x, y, psi = unicycle(self.x, self.y, self.psi, v, w, dt)
        if side:
            x -= FREE_SIDE * side * dt * math.sin(psi)
            y += FREE_SIDE * side * dt * math.cos(psi)
        bumped = False
        if (x, y) != (self.x, self.y) and not self._may_move(x, y):
            bumped, x, y = True, self.x, self.y
            if self.mode == "robot":
                v = 0.0
        self.x, self.y, self.psi = x, y, _wrap(psi)
        self.v, self.w = (v, w) if self.mode == "robot" else (0.0, 0.0)
        return {"bumped": bumped}

    def teleport(self, x, y) -> bool:
        x, y = float(x), float(y)
        if not (math.isfinite(x) and math.isfinite(y)) or not self.ok(x, y):
            return False
        self.x, self.y, self.v, self.w = x, y, 0.0, 0.0
        return True

    # scene --------------------------------------------------------------------------------------
    def stage_map(self) -> dict:
        rng = np.random.default_rng([S.SEED, 7101, self.stage_seed])
        m = self.stage_mode
        if m in S.CLASSES:
            return {k: m for k in self.keys}
        if m == "mixed":
            target = self.keys[int(rng.integers(0, len(self.keys)))]
            return S.sample_stages(target, S.CLASSES[int(rng.integers(0, 3))], rng)
        out = {}
        for k in self.keys:
            u = float(rng.random())
            if self.slab_above:
                out[k] = "concrete" if u < 0.6 else "formwork"
            else:
                out[k] = S.CLASSES[min(int(u * 3.0), 2)]
        return out

    def _in_view_element(self):
        """Id of the element nearest the view axis among those within 40 deg and 1-15 m, or None."""
        best = None
        for e in self.site["elements"]:
            dx, dy = float(e["center"][0]) - self.x, float(e["center"][1]) - self.y
            d = math.hypot(dx, dy)
            a = abs(_wrap(math.atan2(dy, dx) - self.psi))
            if VIEW_NEAR <= d <= VIEW_FAR and a <= VIEW_CONE:
                score = a + 0.02 * d
                if best is None or score < best[0]:
                    best = (score, int(e["id"]))
        return None if best is None else best[1]

    def front_element(self) -> int:
        """Id of the element nearest the view axis in the view cone, else of the nearest element."""
        i = self._in_view_element()
        if i is not None:
            return i
        return int(min(self.site["elements"],
                       key=lambda e: math.hypot(float(e["center"][0]) - self.x, float(e["center"][1]) - self.y))["id"])

    def _aim(self) -> np.ndarray:
        """Centre of the clutter sector: the element in the view cone; else the farthest free point straight ahead
        (up to 6 m) if at least 2 m are free; else the nearest element within 90 deg; else 6 m straight ahead."""
        i = self._in_view_element()
        if i is not None:
            return np.asarray(self.site["elements"][i]["center"], float)
        c, s = math.cos(self.psi), math.sin(self.psi)
        run = 0.0
        while run < AIM_AHEAD and self.walk.contains(Point(self.x + (run + 0.25) * c, self.y + (run + 0.25) * s)):
            run += 0.25
        if run >= AIM_MIN_RUN:
            return np.array([self.x + run * c, self.y + run * s])
        best = None
        for e in self.site["elements"]:
            dx, dy = float(e["center"][0]) - self.x, float(e["center"][1]) - self.y
            if abs(_wrap(math.atan2(dy, dx) - self.psi)) <= math.pi / 2.0:
                d = math.hypot(dx, dy)
                if best is None or d < best[0]:
                    best = (d, e)
        if best is not None:
            return np.asarray(best[1]["center"], float)
        return np.array([self.x + AIM_AHEAD * c, self.y + AIM_AHEAD * s])

    def rebuild(self) -> None:
        self.static = S.make_static_scene(dict(STOREY, slab_above=self.slab_above))
        self.stages = self.stage_map()
        cam = self.camera()
        rng = np.random.default_rng([S.SEED, 7102])
        sc = S.build_prisms(self.static, self.stages, self.arm, rng, cam, self.keys[self.front_element()])
        if self.arm == "clutter":
            if self.clutter_pose is None:
                self.clutter_pose = (dict(cam), self._aim())
            sc["arm"], sc["band"] = "appearance", None      # shaded as the appearance arm; no redraws, no band
            self._draw_clutter(sc)
        else:
            self.clutter_pose = None
        self.scene = sc
        polys = clutter_polygons(sc["clutter"])
        self.clutter_polys = [_poly(p) for p in polys]
        if polys:
            self.clutter_geom = unary_union([Polygon(p) for p in polys])
            self.clutter_block = prep(self.clutter_geom.buffer(CLUTTER_ROOM))
        else:
            self.clutter_geom = self.clutter_block = None

    def _draw_clutter(self, sc: dict) -> None:
        """One draw of sim_render's clutter placer from the stored clutter pose, replacing build_prisms' draw."""
        assert self.clutter_pose is not None, "no clutter pose"
        cam, aim = self.clutter_pose
        c = np.array([float(cam["x"]), float(cam["y"])])
        tgt = np.asarray(aim, float)
        ctx = SimpleNamespace(**vars(sc["clutter_ctx"]))   # this scene's storey, free area, envelopes and beams
        ctx.cam, ctx.cam_pt, ctx.tgt = c, Point(c), tgt
        ctx.d = float(np.hypot(*(tgt - c)))
        ctx.psi0 = float(math.atan2(tgt[1] - c[1], tgt[0] - c[0]))
        cl, _, info = S._draw_clutter(ctx, np.random.default_rng([S.SEED, 7103, self.clutter_seed]))
        sc.update(clutter=cl, band=None, clutter_info=info)        # the drawn band is discarded

    def settings(self, body: dict) -> None:
        arm = body.get("arm", self.arm)
        stage_mode = body.get("stage_mode", self.stage_mode)
        slab = body.get("slab_above", self.slab_above)
        mode = body.get("mode", self.mode)
        res = body.get("res", self.res_key)
        if arm not in ARMS or stage_mode not in STAGE_MODES or mode not in MOVE_MODES or res not in RESOLUTIONS \
                or not isinstance(slab, bool):
            raise BadRequest("Geçersiz ayar.")
        rebuild = (arm, stage_mode, slab) != (self.arm, self.stage_mode, self.slab_above)
        if body.get("new_stages"):
            self.stage_seed += 1
            rebuild = True
        if arm == "clutter" and (self.arm != "clutter" or body.get("new_clutter")):
            if body.get("new_clutter"):
                self.clutter_seed += 1
            self.clutter_pose = None                   # draw anew from the current pose
            rebuild = True
        if body.get("new_look"):
            self.look_seed += 1
        if mode != self.mode:
            self.v = self.w = 0.0
        self.arm, self.stage_mode, self.slab_above, self.mode, self.res_key = arm, stage_mode, slab, mode, res
        if rebuild:
            self.rebuild()
            if self._nudge_free():
                self.notice = "Dağınıklık bulunduğun yere çizildi; en yakın boş yere geçtin."

    # output -------------------------------------------------------------------------------------
    def render(self) -> dict:
        W, H = RESOLUTIONS[self.res_key]
        rng = np.random.default_rng([S.SEED, 7104, self.look_seed])
        t0 = time.perf_counter()
        out = S.render_crop(self.scene, self.camera(), FULL_FRAME, self.scene["arm"], rng, self.scene["target_key"],
                            out_wh=(W, H))
        ms = 1000.0 * (time.perf_counter() - t0)
        self.last_center = self._center(out)
        return {"jpg": croprule.encode_jpeg(out["bgr"], JPEG_Q), "center": self.last_center, "render_ms": ms}

    def _center(self, out: dict):
        inst, depth = out["inst"], out["depth"]
        H, W = inst.shape
        i = int(inst[H // 2, W // 2])
        if not 0 <= i < len(self.keys):
            return None
        return {"id": i, "kind": self.kinds[i], "stage": self.stages[self.keys[i]],
                "dist": _r(depth[H // 2, W // 2], 2)}

    def crop(self) -> dict:
        """The crop of the element under the crosshair, cut by the P0 rule as for training and test (576 x 768)."""
        c = self.last_center
        if c is None:
            return {"crop": None, "msg": "Nişangâhta bir eleman yok."}
        i = int(c["id"])
        key = self.keys[i]
        cam = self.camera()
        win = S.crop_window(key, cam)
        if win is None:
            return {"crop": None, "msg": "Bu eleman için kırpıntı çıkmıyor: bir kısmı kameranın arkasında."}
        te = self.static["elements"][i]
        bim = S._PrismList()
        bim.add(te["corners"], 0.0, self.static["bim_top"], i, S.P_CONCRETE, S.M_CONC, org=te["center"], ax=te["u"])
        sc = dict(self.scene, target_key=key, target_id=i, bim=bim.finalize())
        rng = np.random.default_rng([S.SEED, 7104, self.look_seed])
        out = S.render_crop(sc, cam, win, sc["arm"], rng, key, out_wh=S.OUT_WH)
        return {"crop": _data_url(croprule.encode_jpeg(out["bgr"], JPEG_Q)), "kind": self.kinds[i],
                "stage": self.stages[key], "vis_frac": _r(out["vis_frac"], 3)}

    def state(self) -> dict:
        n_sb = sum(1 for k in self.keys if self.stages[k] == "starter_bars")
        warnings = []
        if self.slab_above and n_sb:
            warnings.append("Üstte döşeme varken %d elemanda filiz var. İnşaat sırasına göre bu imkânsız: filizin "
                            "üstünde döşeme olamaz. Eğitim verisinde de filiz örneklerinin yaklaşık %%60'ı böyle."
                            % n_sb)
        info = self.scene.get("clutter_info") or {}
        if self.arm == "clutter" and int(info.get("instances", 0)) == 0:
            warnings.append("Bu çizimde dağınıklık parçası yok: önünde yer kalmadı. Başka yöne dönüp "
                            "'Dağınıklığı önüme yeniden çiz'e bas.")
        notice, self.notice = self.notice, None
        return {"notice": notice, "x": _r(self.x, 3), "y": _r(self.y, 3), "psi_deg": _r(round(math.degrees(self.psi) % 360.0, 1) % 360.0, 1),
                "pitch_deg": _r(self.pitch, 1), "v": _r(self.v, 3), "w": _r(self.w, 3), "arm": self.arm,
                "stage_mode": self.stage_mode, "slab_above": self.slab_above, "mode": self.mode, "res": self.res_key,
                "stages": [self.stages[k] for k in self.keys], "clutter_items": int(info.get("instances", 0)),
                "warnings": warnings}

    def plan(self) -> dict:
        s = self.site
        return {"outline": _poly(s["outline"]), "openings": [_poly(o) for o in s["openings"]],
                "walls": [_poly(w) for w in s["walls"]],
                "elements": [{"id": int(e["id"]), "kind": self.kinds[e["id"]], "poly": _poly(e["corners"])}
                             for e in s["elements"]],
                "hfov_deg": round(2.0 * math.degrees(math.atan(S.FRAME_W / 2.0 / S.FX)), 1),
                "clutter": self.clutter_polys}


def frame_payload(world: World, extra: dict | None = None, with_clutter: bool = False) -> dict:
    f = world.render()
    out = {"ok": True, "frame": _data_url(f["jpg"]), "center": f["center"], "render_ms": _r(f["render_ms"], 1),
           "state": world.state()}
    if with_clutter:
        out["clutter"] = world.clutter_polys
    if extra:
        out.update(extra)
    return out


# ------------------------------------------------------------------------------------------------ server
class Handler(BaseHTTPRequestHandler):
    world: World
    page: bytes = b""
    hosts: frozenset = frozenset()
    lock: threading.Lock
    timeout = SOCKET_TIMEOUT
    server_version = "sim_walk"
    sys_version = ""

    def log_message(self, format, *args) -> None:  # noqa: A002 (the base class's parameter name)
        return

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
        except OSError:                               # the page went away (reload, timeout): nothing to answer
            self.close_connection = True

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _fail(self, code: int, msg: str) -> None:
        self._json(code, {"ok": False, "error": msg})

    def _host_ok(self) -> bool:
        return (self.headers.get("Host") or "") in self.hosts

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._fail(403, "İstek reddedildi.")
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._send(200, self.page, "text/html; charset=utf-8")
        if path == "/api/plan":
            with self.lock:
                try:
                    out = dict(self.world.plan(), ok=True)
                except Exception:
                    traceback.print_exc()
                    return self._fail(500, "Sunucu hatası.")
            return self._json(200, out)
        return self._fail(404, "Bulunamadı.")

    def do_POST(self) -> None:
        if not self._host_ok():
            return self._fail(403, "İstek reddedildi.")
        origin = self.headers.get("Origin")
        if origin is not None and origin.split("://", 1)[-1] not in self.hosts:
            return self._fail(403, "İstek reddedildi.")
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self._fail(400, "Geçersiz istek.")
        if n < 0 or n > MAX_BODY:
            return self._fail(413, "İstek çok büyük.")
        try:
            raw = self.rfile.read(n)
        except OSError:
            self.close_connection = True
            return None
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except Exception:                             # ValueError, UnicodeDecodeError, RecursionError (deep nesting)
            return self._fail(400, "Geçersiz istek.")
        if not isinstance(body, dict):
            return self._fail(400, "Geçersiz istek.")
        path = self.path.split("?", 1)[0]
        w = self.world
        with self.lock:
            try:
                if path == "/api/frame":
                    out = frame_payload(w, with_clutter=True)
                elif path == "/api/step":
                    keys = body.get("keys") or {}
                    if not isinstance(keys, dict):
                        raise BadRequest("Geçersiz istek.")
                    out = frame_payload(w, w.step(keys, float(body.get("dt", 0.0))))
                elif path == "/api/settings":
                    w.settings(body)
                    out = frame_payload(w, with_clutter=True)
                elif path == "/api/teleport":
                    out = frame_payload(w, {"teleported": w.teleport(body.get("x"), body.get("y"))},
                                        with_clutter=True)
                elif path == "/api/reset":
                    w.reset_pose()
                    out = frame_payload(w, with_clutter=True)
                elif path == "/api/crop":
                    out = dict(w.crop(), ok=True)
                else:
                    return self._fail(404, "Bulunamadı.")
            except BadRequest as e:
                return self._fail(400, str(e))
            except (ValueError, TypeError, KeyError, OverflowError):
                return self._fail(400, "Geçersiz istek.")
            except Exception:
                traceback.print_exc()
                return self._fail(500, "Sunucu hatası.")
        self._json(200, out)


class _ExclusiveServer(ThreadingHTTPServer):
    """One server per port, never silently shared. Plain HTTPServer sets SO_REUSEADDR, and on Windows that lets a
    second socket bind a port another server already listens on. This class asks for the port exclusively instead,
    as scripts/demo_blind50.py does."""
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_server(port: int, world: World | None = None) -> ThreadingHTTPServer:
    """An HTTP server on 127.0.0.1:port (0 = any free port) for one world; refuses reserved or busy ports."""
    if port in RESERVED_PORTS:
        raise SystemExit("refused: port %d is %s" % (port, RESERVED_PORTS[port]))
    world = world if world is not None else World()
    with open(PAGE, "rb") as f:
        page = f.read()
    handler = type("WalkHandler", (Handler,), {"world": world, "page": page, "lock": threading.Lock()})
    try:
        httpd = _ExclusiveServer((HOST, port), handler)
    except OSError as e:
        raise SystemExit("refused: port %d is already in use (%s)" % (port, e))
    p = int(httpd.server_address[1])
    handler.hosts = frozenset({"127.0.0.1:%d" % p, "localhost:%d" % p})
    return httpd


def _port_busy(port: int) -> bool:
    try:
        with socket.create_connection((HOST, port), timeout=0.3):
            return True
    except OSError:
        return False


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Walk through the CMP 728 BIM simulator (a local viewer).")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    a = ap.parse_args(argv)
    if a.port in RESERVED_PORTS:
        raise SystemExit("refused: port %d is %s" % (a.port, RESERVED_PORTS[a.port]))
    if not 1024 <= a.port <= 65535:
        raise SystemExit("refused: the port must lie in 1024..65535")
    if _port_busy(a.port):
        raise SystemExit("refused: port %d is already in use" % a.port)
    t0 = time.perf_counter()
    print("sim_walk: building the storey ...", flush=True)
    world = World()
    httpd = make_server(a.port, world)
    world.render()                                  # loads the numba kernels before the first request
    print("sim_walk: ready in %.1f s at http://%s:%d/ (Ctrl+C stops it)" % (time.perf_counter() - t0, HOST, a.port),
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
