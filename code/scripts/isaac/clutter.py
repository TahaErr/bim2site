"""The site content of the browser simulator: a literal port of clutter.js (scripts/cmp728/sim3d/web, frozen) for the
Isaac Sim tool, whose layouts equal clutter.js's in node item for item.

Interface (M3 Task 3; the builders of the other kinds and the prop fields come with Task 4):
- Constants with clutter.js's names and values (183-298), read-only: CLUTTER_KINDS, MATERIAL_SUBKINDS, KIND_TR,
  KIND_CLS, WEIGHTS, CLUTTER_PARAMS, MAT_RGB, MAT_COLORS ("#rrggbb"), MATS; CELL = 2.0 (the spatial-hash cell, m) and
  Z_EPS = 0.005 (the least height overlap of an obstacle, m).
- Scene(storeys, elements, seed): scene.json's storey records, the elements (objects with id, role, storey, z0, z1,
  obb, footprint and holes; prop and clutter read with getattr, False when absent) and scene.json's seed (or None).
- Side(x, y, yaw, spec, sizes, local): an item's accepted draw point and yaw, its spec draws, its size draws under
  clutter.js's variable names, and its parts before framing (dicts with clutter.js's local keys shape, lu, lv, lz,
  sx, sy, sz, dyaw, mat and axis).
- Layout(items, per_storey, seed, scene_seed, side): clutterLayout's {items, perStorey, seed, sceneSeed}, items as
  clutter.js's records (dicts with the keys id, kind, subkind, storey, cls, obb {cx, cy, ux, uy, a, b}, z0, z1 and
  parts [{shape, cx, cy, cz, sx, sy, sz, yaw, mat, axis}]), per_storey by storey index, and side the Side of each
  item by id.
- clutter_layout(scene, eff, opts=None) -> Layout: clutterLayout for a states.Effective, opts read as clutter.js reads
  them (seed, sceneSeed, density, kinds, excludeKinds, onlyStoreys, firstId, keepOut [{storey, x, y, r}],
  skipPropStoreys), plus "exists", the ids that exist whatever the states (clutter.js's effective.exists).
- The public helpers, each a literal port that clutter_layout uses itself: read_options(scene, eff, opts) -> dict;
  scene_solids(scene, eff, scene_seed, exists=None) -> Solids; storey_context(scene, eff, solids, options, k) ->
  StoreyContext | Skip (Skip is the str of the storey's skip reason, with the storey's floor_m2); frame_parts(local, x,
  y, yaw, zb) -> {obb, z0, z1, parts}; kind_count(T, w, rng) -> int; grid_yaw, any_yaw and reel_yaw(rng) -> float;
  Grid (the spatial hash); BUILDERS {kind: Builder(spec, make, yaw)}; build_item(kind, rng, x, y, yaw, zb) ->
  (item, Side), one item drawn, built and framed without placement.

The port follows clutter.js line by line: one mulberry32 stream per item from the seed chain seedFor(seedFor(seedFor(
seedFor(seedFor(sceneSeed, "clutter"), seed), k), kind), j) (j = "count" for a kind's count), the spec drawn once and
in full, a try without a point drawing nothing more, conditional draws only under their conditions, wrapAngle with
math.fmod, Math.round as jsnum.js_round, Math.hypot as jsnum.js_hypot, Math.sin and Math.cos as jsnum.js_sin and js_cos,
clutter.js's own inRing expression and signedArea sum, the Grid as written, every option and scene value read through
_number as Number() reads it, Math.min and Math.max with their NaN and signed-zero rules where a value reaches a
record, and every comparison and order as written. It reads and writes no file and needs jsnum, states and parts.
"""
from __future__ import annotations

import math
import numbers
import types
from typing import Any, Callable, NamedTuple

import jsnum
import parts
import states

TAU = 2 * math.pi
CELL = 2.0                                     # m: the spatial-hash cell
Z_EPS = 0.005                                  # m: an obstacle must overlap the item by more than this in height
_BIG_CELL = 1048575                            # a cell index at or past this puts a box on the big list
_MAX_CELLS = 4096                              # a box over more cells goes on the big list


def _frozen(value) -> Any:
    """value read-only at every depth: a dict as a mapping proxy, a list as a tuple (clutter.js deepFreeze)."""
    if isinstance(value, dict):
        return types.MappingProxyType({k: _frozen(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(v) for v in value)
    return value


# ------------------------------------------------------------------------------------------- public tables

CLUTTER_KINDS = ("prop_field", "panel_stack", "material_stack", "timber_stack", "worker", "wheelbarrow", "bucket",
                 "debris", "cable_reel")
MATERIAL_SUBKINDS = ("rebar_bundle", "block_pallet", "bags")
KIND_TR = _frozen({
    "prop_field": "dikme alanı", "panel_stack": "kalıp paneli yığını", "material_stack": "malzeme yığını",
    "timber_stack": "kereste yığını", "worker": "işçi", "wheelbarrow": "el arabası", "bucket": "kova",
    "debris": "moloz", "cable_reel": "kablo makarası",
    "rebar_bundle": "filiz demeti", "block_pallet": "blok paleti", "bags": "çimento torbaları"})
KIND_CLS = _frozen({
    "prop_field": "prop", "panel_stack": "material", "material_stack": "material", "timber_stack": "material",
    "worker": "worker", "wheelbarrow": "material", "bucket": "material", "debris": "material",
    "cable_reel": "material"})
WEIGHTS = _frozen({"panel_stack": 0.18, "material_stack": 0.30, "timber_stack": 0.10, "worker": 0.14,
                   "wheelbarrow": 0.07, "bucket": 0.07, "debris": 0.08, "cable_reel": 0.06})
CLUTTER_PARAMS = _frozen({
    "density": 1.5, "densityMax": 50, "tries": 40,
    "clearEdge": 0.30, "clearObstacle": 0.25, "clearItem": 0.05, "ceilingGap": 0.10, "minHeadroom": 2.0,
    "floorLevelTol": 0.30, "floorStepTol": 0.02, "seamProbe": 0.05, "seamStep": 0.05, "pointTries": 64,
    "materialSub": {"rebar_bundle": 0.4, "block_pallet": 0.4, "bags": 0.2},
    "prop": {"fields": [1, 4], "side": [1.5, 5.0], "alignedP": 0.8, "grid": [1.0, 1.4], "tube": [0.048, 0.060],
             "plate": [0.12, 0.16], "plateH": [0.006, 0.012], "split": [1.5, 2.0], "splitTopClear": 0.3,
             "galvP": 0.6, "innerScale": 0.8, "collarH": 0.06, "minHeight": 1.2, "coverMin": 0.5, "minProps": 2,
             "maxPerField": 64, "ceilWindow": 1.0},
})
MAT_RGB = _frozen({
    "timber": [0.66, 0.52, 0.34], "pallet": [0.60, 0.48, 0.32], "reel_wood": [0.58, 0.45, 0.28],
    "plywood_film": [0.40, 0.25, 0.15], "plywood_film_red": [0.48, 0.22, 0.14],
    "plywood_film_black": [0.11, 0.10, 0.10], "plywood_film_green": [0.17, 0.27, 0.19],
    "plywood_raw": [0.78, 0.63, 0.43], "steel_yellow": [0.86, 0.70, 0.12], "steel_orange": [0.90, 0.45, 0.10],
    "steel_red": [0.70, 0.14, 0.11], "steel_blue": [0.12, 0.30, 0.62], "steel_grey": [0.40, 0.47, 0.54],
    "steel_galv": [0.62, 0.64, 0.66], "steel_dark": [0.22, 0.22, 0.24], "steel_green": [0.20, 0.42, 0.24],
    "rebar": [0.45, 0.26, 0.15], "block_aerated": [0.86, 0.86, 0.83], "block_brick": [0.62, 0.30, 0.20],
    "block_grey": [0.58, 0.58, 0.56], "block_pumice": [0.70, 0.68, 0.62], "bag_cement": [0.72, 0.70, 0.66],
    "bag_kraft": [0.66, 0.53, 0.36], "bag_white": [0.88, 0.88, 0.85], "bag_red": [0.70, 0.25, 0.20],
    "worker_trousers": [0.12, 0.15, 0.25], "worker_trousers_grey": [0.22, 0.22, 0.23],
    "worker_trousers_black": [0.08, 0.08, 0.09], "worker_trousers_denim": [0.20, 0.28, 0.45],
    "worker_shirt": [0.22, 0.22, 0.23], "worker_shirt_brown": [0.33, 0.25, 0.18],
    "worker_shirt_olive": [0.30, 0.32, 0.20], "worker_shirt_navy": [0.12, 0.15, 0.25],
    "worker_shirt_denim": [0.20, 0.28, 0.45], "worker_vest": [0.98, 0.45, 0.08],
    "worker_vest_yellow": [0.85, 0.95, 0.15], "worker_vest_band": [0.80, 0.82, 0.82], "skin": [0.72, 0.52, 0.38],
    "skin_light": [0.85, 0.64, 0.50], "skin_tan": [0.55, 0.38, 0.26], "skin_dark": [0.40, 0.27, 0.18],
    "helmet_white": [0.92, 0.92, 0.90], "helmet_yellow": [0.95, 0.80, 0.10], "helmet_orange": [0.95, 0.50, 0.10],
    "helmet_blue": [0.15, 0.35, 0.75], "helmet_red": [0.80, 0.15, 0.12], "helmet_green": [0.20, 0.60, 0.25],
    "debris": [0.52, 0.50, 0.47], "debris_dark": [0.36, 0.34, 0.31], "sand": [0.74, 0.64, 0.47],
    "plastic_black": [0.07, 0.07, 0.08], "plastic_orange": [0.92, 0.42, 0.08], "rubber": [0.06, 0.06, 0.06],
})


def _hex_of(rgb) -> str:
    """clutter.js hexOf: "#rrggbb", each channel Math.round(clamp(v, 0, 1) x 255)."""
    return "#" + "".join(f"{int(jsnum.js_round(min(1, max(0, v)) * 255)):02x}" for v in rgb)


MAT_COLORS = _frozen({k: _hex_of(v) for k, v in MAT_RGB.items()})
MATS = tuple(MAT_RGB)

# the palettes of the draws in clutter.js's order (285-298); Task 4's builders read them
PANEL_MATS = ("plywood_film", "plywood_film_red", "plywood_film_black", "plywood_film_green", "plywood_raw",
              "steel_yellow", "steel_orange", "steel_red", "steel_grey")
PROP_MATS = ("steel_blue", "steel_red", "steel_galv", "steel_yellow")
BLOCKS = _frozen([{"mat": "block_aerated", "course": 0.25}, {"mat": "block_brick", "course": 0.135},
                  {"mat": "block_grey", "course": 0.19}, {"mat": "block_pumice", "course": 0.19}])
BAG_MATS = ("bag_cement", "bag_kraft", "bag_white", "bag_red")
TROUSER_MATS = ("worker_trousers", "worker_trousers_grey", "worker_trousers_black", "worker_trousers_denim")
SHIRT_MATS = ("worker_shirt", "worker_shirt_brown", "worker_shirt_olive", "worker_shirt_navy", "worker_shirt_denim")
VEST_MATS = ("worker_vest", "worker_vest_yellow")
SKIN_MATS = ("skin_light", "skin", "skin_tan", "skin_dark")
HELMET_MATS = ("helmet_white", "helmet_yellow", "helmet_orange", "helmet_blue", "helmet_red", "helmet_green")
TRAY_MATS = ("steel_red", "steel_orange", "steel_green", "steel_galv", "steel_blue")
TIMBER_SECTIONS = ((0.10, 0.05), (0.20, 0.05), (0.10, 0.10))


# ------------------------------------------------------------------------------------------- small helpers

def _number(x) -> float:
    """JavaScript's Number(x) for a JSON value: jsnum.js_number for undefined, null, a boolean, a number or a string;
    an object NaN; an array as its joined string (empty 0, two or more elements NaN, one element that element's
    Number, where null gives 0, a boolean or an object NaN, and -0 gives 0)."""
    if isinstance(x, dict):
        return math.nan
    if isinstance(x, (list, tuple)):
        if not x:
            return 0.0
        if len(x) > 1:
            return math.nan
        v = x[0]
        if v is None or v is jsnum.UNDEFINED:
            return 0.0
        if isinstance(v, (bool, dict)):
            return math.nan
        if isinstance(v, (list, tuple)):
            return _number(v)
        if isinstance(v, numbers.Real):
            return float(v) + 0.0              # String(-0) is "0"
        return jsnum.js_number(v) if isinstance(v, str) else math.nan
    try:
        return jsnum.js_number(x)
    except TypeError:
        return math.nan


def _finite(x) -> bool:
    """clutter.js finite: Number.isFinite(Number(x))."""
    return math.isfinite(_number(x))


def _is_integer(x) -> bool:
    """JavaScript's Number.isInteger: a number (not a boolean) that is finite and whole."""
    return (isinstance(x, numbers.Real) and not isinstance(x, bool) and math.isfinite(x)
            and float(x).is_integer())


def _pick(*xs):
    """clutter.js pick: the first value that is neither undefined nor null, else None."""
    for x in xs:
        if x is not None and x is not jsnum.UNDEFINED:
            return x
    return None


def _field(rec, key):
    """rec[key] as JavaScript reads a property: UNDEFINED when rec is no dict or has no such key."""
    return rec.get(key, jsnum.UNDEFINED) if isinstance(rec, dict) else jsnum.UNDEFINED


def _jmin(a, b):
    """Math.min(a, b): NaN when either is NaN, and -0 below +0."""
    if a < b:
        return a
    if b < a:
        return b
    if a != a:
        return a
    if b != b:
        return b
    return a if math.copysign(1.0, a) < 0 else b


def _jmax(a, b):
    """Math.max(a, b): NaN when either is NaN, and +0 above -0."""
    if a > b:
        return a
    if b > a:
        return b
    if a != a:
        return a
    if b != b:
        return b
    return b if math.copysign(1.0, a) < 0 else a


def _clamp(x, lo, hi):
    """clutter.js clamp: lo below lo, hi above hi, else x (NaN stays NaN)."""
    return lo if x < lo else hi if x > hi else x


def _wrap_angle(a: float) -> float:
    """clutter.js wrapAngle: a in [-pi, pi), with % as math.fmod (the sign of the dividend)."""
    t = math.fmod(a + math.pi, TAU)
    return (t + TAU if t < 0 else t) - math.pi


def _seg_dist2(x0, y0, x1, y1, px, py) -> float:
    """clutter.js segDist2: the squared distance from (px, py) to the segment (x0, y0) (x1, y1)."""
    dx = x1 - x0
    dy = y1 - y0
    l2 = dx * dx + dy * dy
    t = ((px - x0) * dx + (py - y0) * dy) / l2 if l2 > 0 else 0
    t = 0 if t < 0 else 1 if t > 1 else t
    qx = x0 + t * dx - px
    qy = y0 + t * dy - py
    return qx * qx + qy * qy


def _ring_of(raw) -> list | None:
    """clutter.js ringOf: the ring as [x, y] points, repeated points and the closing repeat dropped; None unless
    every point is a pair of finite numbers and at least 3 remain."""
    if not isinstance(raw, (list, tuple)):
        return None
    pts = []
    for p in raw:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            return None
        x = _number(p[0])
        y = _number(p[1])
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        if pts and pts[-1][0] == x and pts[-1][1] == y:
            continue
        pts.append((x, y))
    if len(pts) > 1 and pts[0][0] == pts[-1][0] and pts[0][1] == pts[-1][1]:
        pts.pop()
    return pts if len(pts) >= 3 else None


def _signed_area(r) -> float:
    """clutter.js signedArea: half the running sum of x_j y_i - x_i y_j, j the point before i."""
    a = 0.0
    j = len(r) - 1
    for i in range(len(r)):
        a += r[j][0] * r[i][1] - r[i][0] * r[j][1]
        j = i
    return 0.5 * a


def _in_ring(r, x, y) -> bool:
    """clutter.js inRing (even-odd), its own expression x < xj + ((y - yj) (xi - xj)) / (yi - yj)."""
    c = False
    j = len(r) - 1
    for i in range(len(r)):
        xi, yi = r[i]
        xj, yj = r[j]
        if (yi > y) != (yj > y) and x < xj + ((y - yj) * (xi - xj)) / (yi - yj):
            c = not c
        j = i
    return c


# ------------------------------------------------------------------------------------------- boxes (obb)

def _to_local(o, x, y) -> tuple[float, float]:
    """clutter.js toLocal: (x, y) in the frame of the box o."""
    dx = x - o["cx"]
    dy = y - o["cy"]
    return dx * o["ux"] + dy * o["uy"], -dx * o["uy"] + dy * o["ux"]


def _box_point_dist2(a, b, u, v) -> float:
    """clutter.js boxPointDist2: the squared distance from (u, v) to the box of half sizes a and b."""
    qu = max(abs(u) - a, 0)
    qv = max(abs(v) - b, 0)
    return qu * qu + qv * qv


def _point_obb_dist(o, x, y) -> float:
    """clutter.js pointObbDist: the plan distance from (x, y) to the filled box o (0 inside)."""
    u, v = _to_local(o, x, y)
    return math.sqrt(_box_point_dist2(o["a"], o["b"], u, v))


def _obb_corners(o) -> list[tuple[float, float]]:
    """clutter.js obbCorners: the four corners of o."""
    ax, ay, bx, by = o["a"] * o["ux"], o["a"] * o["uy"], -o["b"] * o["uy"], o["b"] * o["ux"]
    cx, cy = o["cx"], o["cy"]
    return [(cx - ax - bx, cy - ay - by), (cx + ax - bx, cy + ay - by), (cx + ax + bx, cy + ay + by),
            (cx - ax + bx, cy - ay + by)]


def _obb_half(o) -> tuple[float, float]:
    """clutter.js obbHalf: the half sizes of o's axis-aligned bounding box."""
    ux, uy = abs(o["ux"]), abs(o["uy"])
    return ux * o["a"] + uy * o["b"], uy * o["a"] + ux * o["b"]


def _obb_overlap(A, B) -> bool:
    """clutter.js obbOverlap: the separating-axis test of two boxes (touching counts as overlapping)."""
    dx = B["cx"] - A["cx"]
    dy = B["cy"] - A["cy"]
    aux, auy, aa, ab = A["ux"], A["uy"], A["a"], A["b"]
    bux, buy, ba, bb = B["ux"], B["uy"], B["a"], B["b"]
    for nx, ny in ((aux, auy), (-auy, aux), (bux, buy), (-buy, bux)):
        ra = aa * abs(aux * nx + auy * ny) + ab * abs(-auy * nx + aux * ny)
        rb = ba * abs(bux * nx + buy * ny) + bb * abs(-buy * nx + bux * ny)
        if abs(dx * nx + dy * ny) > ra + rb:
            return False
    return True


def _obb_obb_dist(A, B) -> float:
    """clutter.js obbObbDist: the exact plan distance between two filled boxes, 0 if they meet."""
    if _obb_overlap(A, B):
        return 0.0
    d2 = math.inf
    for x, y in _obb_corners(A):
        u, v = _to_local(B, x, y)
        d2 = min(d2, _box_point_dist2(B["a"], B["b"], u, v))
    for x, y in _obb_corners(B):
        u, v = _to_local(A, x, y)
        d2 = min(d2, _box_point_dist2(A["a"], A["b"], u, v))
    return math.sqrt(d2)


def _seg_obb_dist(o, x0, y0, x1, y1) -> float:
    """clutter.js segObbDist: the exact plan distance from a segment to the filled box o (0 if it meets it), with the
    Liang-Barsky clip as written."""
    pu, pv = _to_local(o, x0, y0)
    qu, qv = _to_local(o, x1, y1)
    a = o["a"]
    b = o["b"]
    du = qu - pu
    dv = qv - pv
    t0, t1 = 0.0, 1.0
    meets = True
    for p, q in ((-du, pu + a), (du, a - pu), (-dv, pv + b), (dv, b - pv)):   # p t <= q, in clutter.js's order
        if p == 0:
            if not q >= 0:
                meets = False
                break
            continue
        r = q / p
        if p < 0:
            if r > t1:
                meets = False
                break
            if r > t0:
                t0 = r
        else:
            if r < t0:
                meets = False
                break
            if r < t1:
                t1 = r
    if meets:
        return 0.0
    d2 = min(_box_point_dist2(a, b, pu, pv), _box_point_dist2(a, b, qu, qv))
    for cu, cv in ((-a, -b), (a, -b), (a, b), (-a, b)):
        d2 = min(d2, _seg_dist2(pu, pv, qu, qv, cu, cv))
    return math.sqrt(d2)


# ------------------------------------------------------------------------------------------- the spatial hash

class _Entry:
    """A Grid entry: the item and the stamp of the last query that visited it."""
    __slots__ = ("item", "s")

    def __init__(self, item):
        self.item = item
        self.s = 0


def _floor_cell(v: float, c: float):
    """Math.floor(v / c): an int for a finite quotient, the quotient itself (NaN or an infinity) otherwise."""
    q = v / c
    return math.floor(q) if math.isfinite(q) else q


class Grid:
    """clutter.js Grid, the spatial hash: cells of CELL metres keyed (ix + 2^20) x 2^21 + (iy + 2^20), and a big list
    for a box with a non-finite cell bound, a cell index at or past 1048575, or more than 4096 cells. insert(item, x0,
    y0, x1, y1) files item under the cells its box meets; query(x0, y0, x1, y1, fn) calls fn(item) once per item of
    the big list and of the cells the box meets (all the filled cells when it meets more than max(64, filled cells)),
    and returns True as soon as fn returns a true value; a query box with a non-finite bound visits the big list
    only."""

    def __init__(self, cell: float = CELL):
        self.cell = cell
        self.cells: dict[int, list[_Entry]] = {}
        self.big: list[_Entry] = []
        self.stamp = 0

    @staticmethod
    def key(ix: int, iy: int) -> int:
        return (ix + 1048576) * 2097152 + (iy + 1048576)

    def insert(self, item, x0, y0, x1, y1) -> None:
        w = _Entry(item)
        c = self.cell
        ix0, ix1, iy0, iy1 = _floor_cell(x0, c), _floor_cell(x1, c), _floor_cell(y0, c), _floor_cell(y1, c)
        if (not all(isinstance(v, int) for v in (ix0, ix1, iy0, iy1))
                or max(abs(ix0), abs(ix1), abs(iy0), abs(iy1)) >= _BIG_CELL
                or (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > _MAX_CELLS):
            self.big.append(w)
            return
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                self.cells.setdefault(self.key(ix, iy), []).append(w)

    def query(self, x0, y0, x1, y1, fn: Callable) -> bool:
        self.stamp += 1
        s = self.stamp
        for w in self.big:
            if w.s != s:
                w.s = s
                if fn(w.item):
                    return True
        c = self.cell
        ix0, ix1, iy0, iy1 = _floor_cell(x0, c), _floor_cell(x1, c), _floor_cell(y0, c), _floor_cell(y1, c)
        if not all(isinstance(v, int) for v in (ix0, ix1, iy0, iy1)):
            return False
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > max(64, len(self.cells)):     # a huge query: walk the filled cells
            for arr in self.cells.values():
                for w in arr:
                    if w.s != s:
                        w.s = s
                        if fn(w.item):
                            return True
            return False
        cells = self.cells
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                arr = cells.get(self.key(ix, iy))
                if not arr:
                    continue
                for w in arr:
                    if w.s != s:
                        w.s = s
                        if fn(w.item):
                            return True
        return False


# ------------------------------------------------------------------------------------------- slabs

def _slab_of(e) -> dict | None:
    """clutter.js slabOf: {id, storey, z0, z1, rings (outer first, then the holes), minx, miny, maxx, maxy, area}, or
    None without an outer ring or a finite z0 and z1; z0 and z1 swapped when z1 < z0; area = max(0, |outer| - the
    holes' areas summed in order)."""
    outer = _ring_of(e.footprint)
    z0 = _number(e.z0)
    z1 = _number(e.z1)
    if outer is None or not math.isfinite(z0) or not math.isfinite(z1):
        return None
    if z1 < z0:
        z0, z1 = z1, z0
    holes = [h for h in (_ring_of(raw) for raw in (e.holes if isinstance(e.holes, (list, tuple)) else ())) if h]
    minx, miny, maxx, maxy = math.inf, math.inf, -math.inf, -math.inf
    for x, y in outer:
        minx = _jmin(minx, x)
        maxx = _jmax(maxx, x)
        miny = _jmin(miny, y)
        maxy = _jmax(maxy, y)
    hole_area = 0
    for h in holes:
        hole_area = hole_area + abs(_signed_area(h))
    area = _jmax(0, abs(_signed_area(outer)) - hole_area)
    return {"id": e.id, "storey": e.storey, "z0": z0, "z1": z1, "rings": [outer, *holes], "minx": minx,
            "miny": miny, "maxx": maxx, "maxy": maxy, "area": area}


def _in_slab(s, x, y) -> bool:
    """clutter.js inSlab: (x, y) inside the slab's outer ring and in none of its holes."""
    if not (s["minx"] <= x <= s["maxx"] and s["miny"] <= y <= s["maxy"]):
        return False
    rings = s["rings"]
    if not _in_ring(rings[0], x, y):
        return False
    for i in range(1, len(rings)):
        if _in_ring(rings[i], x, y):
            return False
    return True


def _slab_obb_dist(s, o) -> float:
    """clutter.js slabObbDist: the plan distance from the slab's area to the filled box o, 0 if they meet."""
    if _in_slab(s, o["cx"], o["cy"]):
        return 0.0
    d = math.inf
    for r in s["rings"]:
        j = len(r) - 1
        for i in range(len(r)):
            d = min(d, _seg_obb_dist(o, r[j][0], r[j][1], r[i][0], r[i][1]))
            if d == 0:
                return 0.0
            j = i
    return d


def _bbox_gap(s, x0, y0, x1, y1) -> float:
    """clutter.js bboxGap: the plan gap between the slab's box and a box (0 if they meet)."""
    gx = max(s["minx"] - x1, x0 - s["maxx"], 0)
    gy = max(s["miny"] - y1, y0 - s["maxy"], 0)
    return jsnum.js_hypot(gx, gy)


# ------------------------------------------------------------------------------------------- the scene

class Scene(NamedTuple):
    """A scene as clutterLayout reads it: scene.json's storey records, the elements (objects with id, role, storey,
    z0, z1, obb, footprint and holes; prop and clutter read with getattr, False when absent) and scene.json's seed."""
    storeys: list
    elements: tuple
    seed: object = None


class Solids(NamedTuple):
    """clutter.js sceneSolids: the obstacle boxes ({cx, cy, ux, uy, a, b, z0, z1, id, role, storey, prop}) and the
    slabs (_slab_of) of the whole scene that exist, as the collision world sees them."""
    boxes: list
    slabs: list


def _exists_fn(eff, exists) -> Callable:
    """clutter.js existsFn: an element exists when its id (or its index when the id is no integer) is in exists, else
    by states.element_exists."""
    def fn(e, i) -> bool:
        ident = e.id if _is_integer(e.id) else i
        if exists is not None and ident in exists:
            return True
        return states.element_exists(e, eff)
    return fn


def scene_solids(scene: Scene, eff: states.Effective, scene_seed, exists=None) -> Solids:
    """clutter.js sceneSolids (586-609): every element that is an object, not an earlier layout's item (clutter True)
    and exists (exists: ids that exist whatever the states, or None) becomes a slab (_slab_of, when it has one) or
    the box of parts.obstacle_of(e, its storey record, its state or "none", states.ceiling_above(eff, its storey),
    scene_seed), in element order."""
    storeys = scene.storeys if isinstance(scene.storeys, (list, tuple)) else []
    elements = scene.elements if isinstance(scene.elements, (list, tuple)) else ()
    exists_fn = _exists_fn(eff, exists)
    boxes, slabs = [], []
    for i, e in enumerate(elements):
        if e is None or getattr(e, "clutter", False) is True or not exists_fn(e, i):
            continue
        if e.role == "slab":
            s = _slab_of(e)
            if s is not None:
                slabs.append(s)
            continue
        state = states.state_of_element(e, eff)
        ob = parts.obstacle_of(e, jsnum.at(storeys, e.storey), "none" if state is None else state,
                               states.ceiling_above(eff, e.storey), scene_seed)
        if ob is None:
            continue
        o = ob.obb
        boxes.append({"cx": o["cx"], "cy": o["cy"], "ux": o["ux"], "uy": o["uy"], "a": o["a"], "b": o["b"],
                      "z0": ob.z0, "z1": ob.z1, "id": e.id, "role": e.role, "storey": e.storey,
                      "prop": getattr(e, "prop", False) is True})
    return Solids(boxes, slabs)


# ------------------------------------------------------------------------------------------- one storey

def _floor_model(slabs, k, ft) -> dict:
    """clutter.js floorModel (765-790): all (the slabs of storey k whose top is within 0.30 m of ft), level (within
    0.02 m, with area), low (more than 0.02 m below), edges (a Grid of every ring edge longer than 1e-9 m with its unit
    normal away from the slab's material) and level_area (the level areas summed in order from 0)."""
    p = CLUTTER_PARAMS
    every = [s for s in slabs if s["storey"] == k and abs(s["z1"] - ft) <= p["floorLevelTol"]]
    level = [s for s in every if abs(s["z1"] - ft) <= p["floorStepTol"] and s["area"] > 0]
    low = [s for s in every if s["z1"] < ft - p["floorStepTol"]]
    edges = Grid()
    for s in every:
        for ri, r in enumerate(s["rings"]):
            ccw = _signed_area(r) > 0
            j = len(r) - 1
            for i in range(len(r)):
                x0, y0 = r[j]
                x1, y1 = r[i]
                j = i
                length = jsnum.js_hypot(x1 - x0, y1 - y0)
                if not length > 1e-9:
                    continue
                nx = (y1 - y0 if ccw else y0 - y1) / length
                ny = (x0 - x1 if ccw else x1 - x0) / length
                if ri > 0:
                    nx = -nx
                    ny = -ny
                edges.insert({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "nx": nx, "ny": ny}, _jmin(x0, x1),
                             _jmin(y0, y1), _jmax(x0, x1), _jmax(y0, y1))
    level_area = 0
    for s in level:
        level_area = level_area + s["area"]
    return {"all": every, "level": level, "low": low, "edges": edges, "level_area": level_area}


class StoreyContext:
    """clutter.js StoreyContext (613-763) of storey k: zb (floor_top), ceil (soffit - 0.10 under a ceiling, else
    infinity), floor_m2 (the level floor), T (the storey's item count), tries (candidate poses tested), the floor model,
    the keep-out discs of the storey, the placed items' Grid, the obstacle boxes and slabs within the storey's height
    band, and under a ceiling the slabs and beams of storey k + 1 that prop tops stop at. sample_point(rng), fits(obb,
    z0, z_top), clear_of_items, clear_of_structure, clear_of_low_floor, floor_ok, add(obb) and prop_top are its
    methods, as clutter.js writes them."""

    def __init__(self, k, zb, ceil, floor, solids: Solids, has_above, soffit, keep_out, T):
        p = CLUTTER_PARAMS
        self.k = k
        self.zb = zb
        self.ceil = ceil
        self.F = floor
        self.floor_m2 = floor["level_area"]
        self.T = T
        self.has_above = has_above
        self.soffit = soffit
        self.keep_out = keep_out
        self.items = Grid()
        self.tries = 0
        band_top = ceil if math.isfinite(ceil) else zb + 3.0
        self.obs = Grid()
        for b in solids.boxes:
            if not (b["z1"] > zb + Z_EPS and b["z0"] < band_top):
                continue
            hx, hy = _obb_half(b)
            self.obs.insert(b, b["cx"] - hx, b["cy"] - hy, b["cx"] + hx, b["cy"] + hy)
        self.obs_slabs = [s for s in solids.slabs if s["z1"] > zb + Z_EPS and s["z0"] < band_top]
        self.above = []
        self.beams = Grid()
        if has_above:
            lo = zb + p["prop"]["minHeight"]
            hi = soffit + p["prop"]["ceilWindow"] if math.isfinite(soffit) else math.inf
            self.above = [s for s in solids.slabs if s["storey"] == k + 1 and lo < s["z0"] <= hi]
            for b in solids.boxes:
                if b["role"] != "beam" or b["storey"] != k + 1 or not (lo < b["z0"] <= hi):
                    continue
                hx, hy = _obb_half(b)
                self.beams.insert(b, b["cx"] - hx, b["cy"] - hy, b["cx"] + hx, b["cy"] + hy)

    def sample_point(self, rng) -> tuple[float, float] | None:
        """A position on the level floor, a slab picked by area with one draw when there are several, then up to 64
        pairs of draws over its bounds until one lies in it; None if all miss."""
        level = self.F["level"]
        if not level:
            return None
        s = level[0]
        if len(level) > 1:
            u = rng() * self.F["level_area"]
            for q in level:
                s = q
                u -= q["area"]
                if u < 0:
                    break
        for _ in range(CLUTTER_PARAMS["pointTries"]):
            x = jsnum.uniform(rng, s["minx"], s["maxx"])
            y = jsnum.uniform(rng, s["miny"], s["maxy"])
            if _in_slab(s, x, y):
                return x, y
        return None

    def on_floor(self, x, y) -> bool:
        for s in self.F["all"]:
            if _in_slab(s, x, y):
                return True
        return False

    def floor_ok(self, o) -> bool:
        """The 0.30 m floor-edge rule for the box o, seams excepted."""
        c = CLUTTER_PARAMS["clearEdge"]
        hx, hy = _obb_half(o)
        one = len(self.F["all"]) == 1

        def near(e) -> bool:
            if _seg_obb_dist(o, e["x0"], e["y0"], e["x1"], e["y1"]) >= c:
                return False
            if one:
                return True                    # one slab: every edge is a real edge
            return not self.seam_near(e, o, c)
        return not self.F["edges"].query(o["cx"] - hx - c, o["cy"] - hy - c, o["cx"] + hx + c, o["cy"] + hy + c, near)

    def seam_near(self, e, o, c) -> bool:
        """True if every sampled point of edge e within c of the box o is a seam (floor 0.05 m beyond it)."""
        p = CLUTTER_PARAMS
        dx = e["x1"] - e["x0"]
        dy = e["y1"] - e["y0"]
        l2 = dx * dx + dy * dy
        length = math.sqrt(l2)
        if not length > 0:
            return True
        tc = ((o["cx"] - e["x0"]) * dx + (o["cy"] - e["y0"]) * dy) / l2
        half = (jsnum.js_hypot(o["a"], o["b"]) + c) / length
        t0 = _clamp(tc - half, 0, 1)
        t1 = _clamp(tc + half, 0, 1)
        n = max(1, math.ceil(((t1 - t0) * length) / p["seamStep"]))
        ts = [t0 + ((t1 - t0) * i) / n for i in range(n + 1)]
        for x, y in _obb_corners(o):
            ts.append(_clamp(((x - e["x0"]) * dx + (y - e["y0"]) * dy) / l2, 0, 1))
        for t in ts:
            x = e["x0"] + t * dx
            y = e["y0"] + t * dy
            if _point_obb_dist(o, x, y) >= c:
                continue
            if not self.on_floor(x + e["nx"] * p["seamProbe"], y + e["ny"] * p["seamProbe"]):
                return False
        return True

    def fits(self, o, z0, z_top) -> bool:
        """All placement rules for the box o standing from z0, with its height test up to z_top."""
        return self.clear_of_items(o) and self.clear_of_structure(o, z0, z_top)

    def clear_of_items(self, o) -> bool:
        """The keep-out discs (at least r from their centres) and the items placed so far (at least 0.05 m)."""
        for d in self.keep_out:
            if _point_obb_dist(o, d["x"], d["y"]) < d["r"]:
                return False
        hx, hy = _obb_half(o)
        ci = CLUTTER_PARAMS["clearItem"]
        return not self.items.query(o["cx"] - hx - ci, o["cy"] - hy - ci, o["cx"] + hx + ci, o["cy"] + hy + ci,
                                    lambda it: _obb_obb_dist(o, it) < ci)

    def clear_of_structure(self, o, z0, z_top) -> bool:
        """The floor (edges, seams, lowered slabs) and the obstacles overlapping [z0, min(z_top, ceil)] (0.25 m)."""
        top = min(z_top, self.ceil)
        hx, hy = _obb_half(o)
        x0, y0, x1, y1 = o["cx"] - hx, o["cy"] - hy, o["cx"] + hx, o["cy"] + hy
        co = CLUTTER_PARAMS["clearObstacle"]
        if self.obs.query(x0 - co, y0 - co, x1 + co, y1 + co,
                          lambda b: b["z0"] < top - Z_EPS and b["z1"] > z0 + Z_EPS and _obb_obb_dist(o, b) < co):
            return False
        for s in self.obs_slabs:
            if not (s["z0"] < top - Z_EPS and s["z1"] > z0 + Z_EPS) or _bbox_gap(s, x0, y0, x1, y1) >= co:
                continue
            if _slab_obb_dist(s, o) < co:
                return False
        return self.clear_of_low_floor(o) and self.floor_ok(o)

    def clear_of_low_floor(self, o) -> bool:
        """False if the box o overlaps a floor slab lower than floor_top by more than 0.02 m."""
        hx, hy = _obb_half(o)
        x0, y0, x1, y1 = o["cx"] - hx, o["cy"] - hy, o["cx"] + hx, o["cy"] + hy
        for s in self.F["low"]:
            if _bbox_gap(s, x0, y0, x1, y1) == 0 and _slab_obb_dist(s, o) == 0:
                return False
        return True

    def add(self, o) -> None:
        hx, hy = _obb_half(o)
        self.items.insert(o, o["cx"] - hx, o["cy"] - hy, o["cx"] + hx, o["cy"] + hy)

    def prop_top(self, x, y, yaw, plate) -> float:
        """The top of a prop at (x, y): the lowest underside of a slab above that holds the point, or of a beam whose
        box overlaps the head plate; -infinity without such a slab."""
        top = math.inf
        for s in self.above:
            if _in_slab(s, x, y):
                top = _jmin(top, s["z0"])
        if not math.isfinite(top):
            return -math.inf
        head = {"cx": x, "cy": y, "ux": jsnum.js_cos(yaw), "uy": jsnum.js_sin(yaw), "a": plate / 2, "b": plate / 2}
        found = [top]

        def lower(b) -> bool:
            if _obb_overlap(head, b):
                found[0] = _jmin(found[0], b["z0"])
            return False
        self.beams.query(x - plate, y - plate, x + plate, y + plate, lower)
        return found[0]


class Skip(str):
    """The reason a storey gets no site content (perStorey's skipped), with the storey's usable floor floor_m2 (0
    before the floor model is read)."""
    floor_m2: float

    def __new__(cls, reason: str, floor_m2: float = 0):
        out = super().__new__(cls, reason)
        out.floor_m2 = floor_m2
        return out


def storey_context(scene: Scene, eff: states.Effective, solids: Solids, options: dict, k: int):
    """clutterLayout's loop for storey k up to its context (1270-1305): Skip("not_selected") outside only_storeys,
    Skip("no_floor_top") without a finite floor_top, Skip("no_floor") when eff.floor[k] is false or no level slab
    stands, Skip("low_headroom") under a ceiling less than 2.0 m above the floor, Skip("shoring_not_in_scene") on a
    skip_props storey without an existing prop box; else the StoreyContext with T = Math.round(density x floor_m2 /
    100). options is read_options' dict. The density test (no item at density 0) is clutter_layout's."""
    p = CLUTTER_PARAMS
    storeys = scene.storeys if isinstance(scene.storeys, (list, tuple)) else []
    st = storeys[k] if k < len(storeys) and storeys[k] else {}
    if options["only_storeys"] is not None and k not in options["only_storeys"]:
        return Skip("not_selected")
    ft = _number(_field(st, "floor_top"))
    if not math.isfinite(ft):
        return Skip("no_floor_top")
    floor = _floor_model(solids.slabs, k, ft)
    floor_m2 = floor["level_area"]
    if not jsnum.truthy(jsnum.at(eff.floor, k)) or not floor["level"]:
        return Skip("no_floor", floor_m2)
    has_above = states.ceiling_above(eff, k)
    soffit = (_number(_field(st, "soffit")) if _finite(_field(st, "soffit"))
              else _number(_field(st, "next_elevation")) if _finite(_field(st, "next_elevation")) else math.inf)
    if has_above and soffit - ft < p["minHeadroom"]:
        return Skip("low_headroom", floor_m2)
    if k in options["skip_props"] and not any(b["prop"] and b["storey"] == k for b in solids.boxes):
        return Skip("shoring_not_in_scene", floor_m2)
    ceil = soffit - p["ceilingGap"] if has_above else math.inf
    keep_out = [d for d in options["keep_out"] if d["storey"] is None or d["storey"] == k]
    T = jsnum.js_round((options["density"] * floor_m2) / 100)
    return StoreyContext(k, ft, ceil, floor, solids, has_above, soffit, keep_out, T)


# ------------------------------------------------------------------------------------------- parts

def _box(P, lu, lv, z0, z1, sx, sy, mat, dyaw=0.0) -> None:
    """clutter.js box: a box part from z0 to z1, sx along the item's u turned by dyaw, sy across (none unless
    z1 > z0, sx > 0 and sy > 0)."""
    if not z1 > z0 or not sx > 0 or not sy > 0:
        return
    P.append({"shape": "box", "lu": lu, "lv": lv, "lz": 0.5 * (z0 + z1), "sx": sx, "sy": sy, "sz": z1 - z0,
              "dyaw": dyaw, "mat": mat, "axis": None})


def _cyl_z(P, lu, lv, z0, z1, dia, mat) -> None:
    """clutter.js cylZ: an upright cylinder from z0 to z1 of diameter dia."""
    if not z1 > z0 or not dia > 0:
        return
    P.append({"shape": "cyl", "lu": lu, "lv": lv, "lz": 0.5 * (z0 + z1), "sx": dia, "sy": dia, "sz": z1 - z0,
              "dyaw": 0.0, "mat": mat, "axis": "z"})


def _cyl_u(P, lu, lv, zc, length, dia, mat, dyaw=0.0) -> None:
    """clutter.js cylU: a cylinder lying along the item's u turned by dyaw, its axis at height zc."""
    if not length > 0 or not dia > 0:
        return
    P.append({"shape": "cyl", "lu": lu, "lv": lv, "lz": zc, "sx": length, "sy": dia, "sz": dia, "dyaw": dyaw,
              "mat": mat, "axis": "u"})


def frame_parts(local, x, y, yaw, zb) -> dict:
    """clutter.js frameParts (810-840): the local parts placed at (x, y, yaw) on the floor zb: {obb (the parts'
    bounding box in the item frame, half sizes at least 0.001 m, turned by 90 degrees when it is wider than long),
    z0, z1, parts (each with its world centre cx, cy, cz and yaw = wrapAngle(yaw + dyaw))}."""
    c = jsnum.js_cos(yaw)
    s = jsnum.js_sin(yaw)
    umin, umax, vmin, vmax, zmin, zmax = math.inf, -math.inf, math.inf, -math.inf, math.inf, -math.inf
    framed = []
    for p in local:
        if p["shape"] == "cyl" and p["axis"] == "z":
            eu = p["sx"] / 2
            ev = p["sx"] / 2
        else:
            cd = abs(jsnum.js_cos(p["dyaw"]))
            sd = abs(jsnum.js_sin(p["dyaw"]))
            eu = (cd * p["sx"] + sd * p["sy"]) / 2
            ev = (sd * p["sx"] + cd * p["sy"]) / 2
        lu, lv, lz, sz = p["lu"], p["lv"], p["lz"], p["sz"]
        umin = _jmin(umin, lu - eu)
        umax = _jmax(umax, lu + eu)
        vmin = _jmin(vmin, lv - ev)
        vmax = _jmax(vmax, lv + ev)
        zmin = _jmin(zmin, lz - sz / 2)
        zmax = _jmax(zmax, lz + sz / 2)
        framed.append({"shape": p["shape"], "cx": x + lu * c - lv * s, "cy": y + lu * s + lv * c, "cz": zb + lz,
                       "sx": p["sx"], "sy": p["sy"], "sz": sz, "yaw": _wrap_angle(yaw + p["dyaw"]), "mat": p["mat"],
                       "axis": p["axis"]})
    mu = 0.5 * (umin + umax)
    mv = 0.5 * (vmin + vmax)
    hu = _jmax(0.5 * (umax - umin), 0.001)
    hv = _jmax(0.5 * (vmax - vmin), 0.001)
    cx = x + mu * c - mv * s
    cy = y + mu * s + mv * c
    obb = ({"cx": cx, "cy": cy, "ux": c, "uy": s, "a": hu, "b": hv} if hu >= hv
           else {"cx": cx, "cy": cy, "ux": -s, "uy": c, "a": hv, "b": hu})
    return {"obb": obb, "z0": zb + zmin, "z1": zb + zmax, "parts": framed}


def _bucket(r, sp) -> tuple[list, dict]:
    """clutter.js bucket (1014-1031): sp["n"] buckets side by side, each a body and a lip; sizes dia, h, gap and lv
    (lists, gap and lv from the second bucket on)."""
    P = []
    sizes = {"dia": [], "h": [], "gap": [], "lv": []}
    lu = 0.0
    lv = 0.0
    prev_lip = 0.0
    for i in range(sp["n"]):
        dia = jsnum.uniform(r, 0.28, 0.34)
        h = jsnum.uniform(r, 0.27, 0.36)
        sizes["dia"].append(dia)
        sizes["h"].append(h)
        lip = dia + 0.02
        if i > 0:
            head = prev_lip / 2 + lip / 2
            gap = jsnum.uniform(r, 0.01, 0.06)
            lu += head + gap
            lv = jsnum.uniform(r, -0.08, 0.08)
            sizes["gap"].append(gap)
            sizes["lv"].append(lv)
        _cyl_z(P, lu, lv, 0.0, h - 0.025, dia, sp["mat"])
        _cyl_z(P, lu, lv, h - 0.025, h, lip, sp["mat"])
        prev_lip = lip
    return P, sizes


def _debris_pile(r, sp) -> tuple[list, dict]:
    """clutter.js debrisPile (1033-1054): a base of 2A x 2B and n chunks lying on it, highest in the middle; sizes
    A, B, H, base (the base's height), n and per chunk rr, th, sx, sy, h, u and dyaw (lists)."""
    P = []
    A = jsnum.uniform(r, 0.6, 1.5) / 2
    B = jsnum.uniform(r, 0.6, 1.5) / 2
    H = jsnum.uniform(r, 0.2, 0.5)
    base = jsnum.uniform(r, 0.04, 0.08)
    _box(P, 0.0, 0.0, 0.0, base, 2 * A, 2 * B, "debris")
    n = jsnum.integer(r, 4, 10)
    sizes = {"A": A, "B": B, "H": H, "base": base, "n": n, "rr": [], "th": [], "sx": [], "sy": [], "h": [], "u": [],
             "dyaw": []}
    for i in range(n):
        rr = 0.0 if i == 0 else math.sqrt(r()) * 0.7
        th = jsnum.uniform(r, 0, TAU)
        sx = jsnum.uniform(r, 0.10, 0.40)
        sy = jsnum.uniform(r, 0.08, 0.35)
        h = H if i == 0 else _jmax(0.05, H * (1 - (0.65 * rr) / 0.7) * jsnum.uniform(r, 0.55, 1.0))
        u = r()
        mat = "debris" if u < 0.6 else "debris_dark" if u < 0.75 else "block_brick" if u < 0.9 else "timber"
        dyaw = jsnum.uniform(r, 0, math.pi)
        cd = abs(jsnum.js_cos(dyaw))
        sd = abs(jsnum.js_sin(dyaw))
        eu = (cd * sx + sd * sy) / 2
        ev = (sd * sx + cd * sy) / 2
        _box(P, _clamp(rr * A * jsnum.js_cos(th), eu - A, A - eu), _clamp(rr * B * jsnum.js_sin(th), ev - B, B - ev),
             0.0, h, sx, sy, mat, dyaw)
        for key, value in (("rr", rr), ("th", th), ("sx", sx), ("sy", sy), ("h", h), ("u", u), ("dyaw", dyaw)):
            sizes[key].append(value)
    return P, sizes


def _cable_reel(r, sp) -> tuple[list, dict]:
    """clutter.js cableReel (1056-1071): a drum of diameter D and width Wd with flanges tf thick and the cable wound
    to Dc, standing on its flanges (axis level along u) or lying flat; sizes D, Wd, tf and Dc."""
    P = []
    D = jsnum.uniform(r, 0.6, 0.9)
    Wd = jsnum.uniform(r, 0.38, 0.62)
    tf = jsnum.uniform(r, 0.03, 0.05)
    Dc = D * jsnum.uniform(r, 0.70, 0.88)
    if sp["upright"]:
        for s in (-1, 1):
            _cyl_u(P, s * (Wd / 2 - tf / 2), 0.0, D / 2, tf, D, sp["flange"])
        _cyl_u(P, 0.0, 0.0, D / 2, Wd - 2 * tf, Dc, sp["cable"])
        _cyl_u(P, 0.0, 0.0, D / 2, Wd + 0.02, 0.08, "steel_dark")
    else:
        _cyl_z(P, 0.0, 0.0, 0.0, tf, D, sp["flange"])
        _cyl_z(P, 0.0, 0.0, Wd - tf, Wd, D, sp["flange"])
        _cyl_z(P, 0.0, 0.0, tf, Wd - tf, Dc, sp["cable"])
        _cyl_z(P, 0.0, 0.0, 0.0, Wd + 0.01, 0.08, "steel_dark")
    return P, {"D": D, "Wd": Wd, "tf": tf, "Dc": Dc}


def _clamp_int(x, lo, hi):
    """clutter.js clampInt: clamp(Math.round(x), lo, hi)."""
    return _clamp(jsnum.js_round(x), lo, hi)


def _pallet(P, L, W, hp) -> None:
    """clutter.js pallet: the deck boards from hp - 0.022 to hp and three runners under them."""
    _box(P, 0.0, 0.0, hp - 0.022, hp, L, W, "pallet")
    for lv in (-(W / 2 - 0.05), 0.0, W / 2 - 0.05):
        _box(P, 0.0, lv, 0.0, hp - 0.022, L, 0.10, "pallet")


def _panel_stack(r, sp) -> tuple[list, dict]:
    """clutter.js panelStack (847-868): two bearers with p 0.5 and the sheets in packs (each steel panel on its own);
    sizes L, W, H, tp, hb, n, m and per pack from the second on du, dv and dy (lists)."""
    P = []
    L = jsnum.uniform(r, 1.2, 2.7)
    W = jsnum.uniform(r, 0.5, 1.2)
    H = jsnum.uniform(r, 0.1, 1.5)
    steel = sp["pal"] >= 5
    tp = jsnum.uniform(r, 0.10, 0.12) if steel else jsnum.uniform(r, 0.018, 0.027)
    hb = jsnum.uniform(r, 0.06, 0.10) if sp["bearers"] else 0.0
    mat = PANEL_MATS[sp["pal"]]
    if hb > 0:
        for f in (-0.3, 0.3):
            _box(P, f * L, 0.0, 0.0, hb, 0.08, W + 0.1, "timber")
    n = _jmax(1, jsnum.js_round(H / tp))
    m = n if steel else _clamp_int((n * tp) / 0.25, 1, 6)
    sizes = {"L": L, "W": W, "H": H, "tp": tp, "hb": hb, "n": n, "m": m, "du": [], "dv": [], "dy": []}
    z = hb
    for i in range(int(m)):
        cnt = math.floor(n / m) + (1 if i < n % m else 0)
        h = cnt * tp
        du = jsnum.uniform(r, -0.025, 0.025) if i else 0.0
        dv = jsnum.uniform(r, -0.02, 0.02) if i else 0.0
        dy = jsnum.uniform(r, -0.015, 0.015) if i else 0.0
        if i:
            sizes["du"].append(du)
            sizes["dv"].append(dv)
            sizes["dy"].append(dy)
        _box(P, du, dv, z, z + h - (0.003 if steel else 0), L, W, mat, dy)
        z += h
    return P, sizes


def _rebar_bundle(r, sp) -> tuple[list, dict]:
    """clutter.js rebarBundle (870-883): three bearers with p 0.6, a bar body and nt loose bars on top; sizes L, W, H,
    dia, hb, nt and per bar cut and lu (lists)."""
    P = []
    L = jsnum.uniform(r, 3, 12)
    W = jsnum.uniform(r, 0.2, 0.5)
    H = jsnum.uniform(r, 0.1, 0.3)
    dia = jsnum.uniform(r, 0.012, 0.032)
    hb = jsnum.uniform(r, 0.06, 0.10) if sp["bearers"] else 0.0
    if hb > 0:
        for f in (-0.4, 0, 0.4):
            _box(P, f * L, 0.0, 0.0, hb, 0.08, W + 0.1, "timber")
    _box(P, 0.0, 0.0, hb, hb + H - dia, L, W, "rebar")
    nt = _clamp_int(math.floor(W / (1.25 * dia)), 2, 16)
    sizes = {"L": L, "W": W, "H": H, "dia": dia, "hb": hb, "nt": nt, "cut": [], "lu": []}
    for i in range(int(nt)):
        lv = -W / 2 + dia / 2 + (i * (W - dia)) / (nt - 1)
        cut = jsnum.uniform(r, 0, 0.15)
        lu = jsnum.uniform(r, -0.04, 0.04)
        sizes["cut"].append(cut)
        sizes["lu"].append(lu)
        _cyl_u(P, lu, lv, hb + H - dia / 2, L - cut, dia, "rebar")
    return P, sizes


def _block_pallet(r, sp) -> tuple[list, dict]:
    """clutter.js blockPallet (885-897): a pallet and nc courses of blocks; sizes L, W, H, hp, inset and nc."""
    P = []
    L = jsnum.uniform(r, 1.0, 1.2)
    W = jsnum.uniform(r, 1.0, 1.2)
    H = jsnum.uniform(r, 0.5, 1.2)
    hp = jsnum.uniform(r, 0.12, 0.15)
    block = BLOCKS[sp["block"]]
    _pallet(P, L, W, hp)
    inset = jsnum.uniform(r, 0.0, 0.05)
    nc = max(1, math.floor((H - hp) / block["course"]))
    for i in range(nc):
        z = hp + i * block["course"]
        _box(P, 0.0, 0.0, z, z + block["course"] - 0.004, L - 2 * inset, W - 2 * inset, block["mat"])
    return P, {"L": L, "W": W, "H": H, "hp": hp, "inset": inset, "nc": nc}


def _bag_pile(r, sp) -> tuple[list, dict]:
    """clutter.js bagPile (899-926): bags in nl layers of nu x nv, on a pallet with p 0.5, some bags of the top layer
    gone; sizes L, W, H, t, base, nu, nv, nl and per bag gone, du, dv and dy (lists, a gone bag's draws included)."""
    P = []
    L = jsnum.uniform(r, 0.8, 1.6)
    W = jsnum.uniform(r, 0.5, 1.2)
    H = jsnum.uniform(r, 0.12, 0.9)
    t = jsnum.uniform(r, 0.10, 0.15)
    base = 0.0
    if sp["pallet"]:
        base = jsnum.uniform(r, 0.12, 0.15)
        _pallet(P, L + 0.04, W + 0.04, base)
    nu = _jmax(1, jsnum.js_round(L / 0.62))
    nv = _jmax(1, jsnum.js_round(W / 0.45))
    bl = L / nu
    bw = W / nv
    nl = _clamp_int((H - base) / t, 1, 7)
    mat = BAG_MATS[sp["bag"]]
    sizes = {"L": L, "W": W, "H": H, "t": t, "base": base, "nu": nu, "nv": nv, "nl": nl, "gone": [], "du": [],
             "dv": [], "dy": []}
    for layer in range(int(nl)):
        z = base + layer * t
        for i in range(int(nu)):
            for j in range(int(nv)):
                gone = layer == nl - 1 and nl > 1 and r() < 0.3       # some bags of the top layer already used
                du = jsnum.uniform(r, -0.02, 0.02)
                dv = jsnum.uniform(r, -0.02, 0.02)
                dy = jsnum.uniform(r, -0.06, 0.06)
                for key, value in (("gone", gone), ("du", du), ("dv", dv), ("dy", dy)):
                    sizes[key].append(value)
                if gone:
                    continue
                _box(P, -L / 2 + (i + 0.5) * bl + du, -W / 2 + (j + 0.5) * bw + dv, z, z + t - 0.006, bl - 0.03,
                     bw - 0.03, mat, dy)
    return P, sizes


def _material_stack(r, sp) -> tuple[list, dict]:
    """clutter.js materialStack (928-932): the builder of the item's subkind."""
    if sp["sub"] == "rebar_bundle":
        return _rebar_bundle(r, sp)
    if sp["sub"] == "block_pallet":
        return _block_pallet(r, sp)
    return _bag_pile(r, sp)


def _timber_stack(r, sp) -> tuple[list, dict]:
    """clutter.js timberStack (934-953): nb boards in nl layers on two bearers with p 0.5, some boards of the top layer
    gone; sizes L, W, H, gap, hb, nb, Wr, nl and per board gone, cut, du and dy (lists)."""
    P = []
    bw, bh = TIMBER_SECTIONS[sp["section"]]
    L = jsnum.uniform(r, 2.0, 4.0)
    W = jsnum.uniform(r, 0.4, 1.0)
    H = jsnum.uniform(r, 0.15, 0.8)
    gap = jsnum.uniform(r, 0, 0.02)
    hb = jsnum.uniform(r, 0.06, 0.10) if sp["bearers"] else 0.0
    nb = _clamp_int(math.floor((W + gap) / (bw + gap)), 2, 6)
    Wr = nb * bw + (nb - 1) * gap
    nl = _clamp_int((H - hb) / bh, 1, 8)
    if hb > 0:
        for f in (-0.35, 0.35):
            _box(P, f * L, 0.0, 0.0, hb, 0.08, Wr + 0.1, "timber")
    sizes = {"L": L, "W": W, "H": H, "gap": gap, "hb": hb, "nb": nb, "Wr": Wr, "nl": nl, "gone": [], "cut": [],
             "du": [], "dy": []}
    for layer in range(int(nl)):
        z = hb + layer * bh
        for i in range(int(nb)):
            gone = layer == nl - 1 and nl > 1 and r() < 0.25
            cut = jsnum.uniform(r, 0, 0.25)
            du = jsnum.uniform(r, -0.06, 0.06)
            dy = jsnum.uniform(r, -0.012, 0.012)
            for key, value in (("gone", gone), ("cut", cut), ("du", du), ("dy", dy)):
                sizes[key].append(value)
            if gone:
                continue
            _box(P, du, -Wr / 2 + bw / 2 + i * (bw + gap), z, z + bh - 0.002, L - cut, bw, "timber", dy)
    return P, sizes


def worker_sizes(r) -> dict:
    """clutter.js worker's size draws (957-961) in its draw order: H, legW, legD, legGap, tW, tD, aW, aD, rh, hh and
    rim (m)."""
    out = {"H": jsnum.uniform(r, 1.6, 1.9)}
    for key, lo, hi in (("legW", 0.13, 0.16), ("legD", 0.14, 0.17), ("legGap", 0.02, 0.05), ("tW", 0.36, 0.42),
                        ("tD", 0.20, 0.25), ("aW", 0.075, 0.09), ("aD", 0.09, 0.11), ("rh", 0.095, 0.11),
                        ("hh", 0.10, 0.13), ("rim", 0.025, 0.04)):
        out[key] = jsnum.uniform(r, lo, hi)
    return out


def _worker(r, sp) -> tuple[list, dict]:
    """clutter.js worker (955-979): boots, legs, arms and hands on both sides, torso, vest, two bands, head, helmet
    shell and brim (15 parts), facing +u; sizes worker_sizes'."""
    P = []
    s_ = worker_sizes(r)
    H, legW, legD, legGap, tW, tD, aW, aD, rh, hh, rim = s_.values()
    z_hip = 0.47 * H
    z_sh = 0.81 * H
    for s in (-1, 1):
        lv = s * (legGap / 2 + legW / 2)
        _box(P, 0.03, lv, 0.0, 0.065, 0.26, legW + 0.01, "rubber")                 # boots
        _box(P, 0.0, lv, 0.065, z_hip + 0.02, legD, legW, sp["trousers"])           # legs
        la = s * (tW / 2 + aW / 2 + 0.012)
        _box(P, 0.0, la, 0.47 * H, z_sh, aD, aW, sp["shirt"])                        # arms (sleeves)
        _box(P, 0.0, la, 0.41 * H, 0.47 * H, aD - 0.01, aW - 0.005, sp["skin"])     # hands
    _box(P, 0.0, 0.0, z_hip, z_sh, tD, tW, sp["shirt"])                               # torso
    _box(P, 0.0, 0.0, 0.52 * H, z_sh - 0.015, tD + 0.02, tW + 0.02, sp["vest"])      # hi-vis vest
    for f in (0.60, 0.69):
        _box(P, 0.0, 0.0, f * H, f * H + 0.045, tD + 0.026, tW + 0.026, "worker_vest_band")
    _cyl_z(P, 0.0, 0.0, z_sh, H - hh + 0.015, 2 * rh, sp["skin"])                    # head
    _cyl_z(P, 0.0, 0.0, H - hh, H, 2 * (rh + rim), sp["helmet"])                     # helmet shell
    _cyl_z(P, 0.015, 0.0, H - hh, H - hh + 0.014, 2 * (rh + rim) + 0.05, sp["helmet"])   # brim
    return P, s_


def _wheelbarrow(r, sp) -> tuple[list, dict]:
    """clutter.js wheelbarrow (981-1012): the tray (bottom and four walls) with its fill, the handle tubes, grips,
    legs, feet and fork on both sides, the cross bar, axle, tyre and hub; sizes Dw, ww, Lt, Wt, Dt, zr, total, hs
    and drop (the fill's, None without a fill)."""
    P = []
    Dw = jsnum.uniform(r, 0.34, 0.40)
    ww = jsnum.uniform(r, 0.08, 0.10)
    Lt = jsnum.uniform(r, 0.72, 0.85)
    Wt = jsnum.uniform(r, 0.55, 0.64)
    Dt = jsnum.uniform(r, 0.20, 0.26)
    zr = jsnum.uniform(r, 0.55, 0.62)
    total = jsnum.uniform(r, 1.40, 1.50)
    hs = jsnum.uniform(r, 0.24, 0.28)
    tw = 0.012
    frame = sp["frame"] or sp["tray"]
    lu_w = Lt / 2 + Dw / 2 - 0.03                  # the wheel, tucked under the tray's nose
    front = lu_w + Dw / 2
    rear = front - total
    zt = zr - Dt                                   # tray bottom
    zh = zt - 0.025                                # handle tubes, just under the tray
    _box(P, 0.0, 0.0, zt, zt + tw, Lt, Wt, sp["tray"])
    _box(P, Lt / 2 - tw / 2, 0.0, zt, zr, tw, Wt, sp["tray"])
    _box(P, -Lt / 2 + tw / 2, 0.0, zt, zr, tw, Wt, sp["tray"])
    for s in (-1, 1):
        _box(P, 0.0, s * (Wt / 2 - tw / 2), zt, zr, Lt - 2 * tw, tw, sp["tray"])
    drop = None
    if sp["fill"]:
        drop = jsnum.uniform(r, 0.03, 0.08)
        _box(P, 0.0, 0.0, zt + tw, zr - drop, Lt - 2 * tw - 0.004, Wt - 2 * tw - 0.004, sp["fill"])
    hf = lu_w - 0.06                               # front ends of the handle tubes (cross bar)
    grip = 0.13
    for s in (-1, 1):
        _cyl_u(P, 0.5 * (hf + rear + grip / 2), s * hs, zh, hf - (rear + grip / 2), 0.035, frame)   # handle tube
        _cyl_u(P, rear + grip / 2, s * hs, zh, grip, 0.042, "plastic_black")                         # grip
        _box(P, -Lt / 2 + 0.10, s * (hs - 0.02), 0.0, zh, 0.03, 0.03, frame)                         # leg
        _box(P, -Lt / 2 + 0.10, s * (hs - 0.02), 0.0, 0.012, 0.08, 0.05, frame)                      # foot
        _box(P, lu_w - 0.03, s * (ww / 2 + 0.02), Dw / 2 - 0.02, zh, 0.08, 0.012, frame)             # fork
    _box(P, hf, 0.0, zh - 0.0175, zh + 0.0175, 0.03, 2 * hs, frame)                                  # cross bar
    _cyl_u(P, lu_w, 0.0, Dw / 2, ww + 0.06, 0.02, "steel_galv", math.pi / 2)                         # axle
    _cyl_u(P, lu_w, 0.0, Dw / 2, ww, Dw, "rubber", math.pi / 2)                                      # tyre
    _cyl_u(P, lu_w, 0.0, Dw / 2, ww + 0.012, 0.45 * Dw, "steel_galv", math.pi / 2)                   # hub
    return P, {"Dw": Dw, "ww": ww, "Lt": Lt, "Wt": Wt, "Dt": Dt, "zr": zr, "total": total, "hs": hs, "drop": drop}


def _pick_from(seq, r):
    """clutter.js at: seq[integer(r, 0, len(seq))], one draw."""
    return seq[jsnum.integer(r, 0, len(seq))]


def grid_yaw(r) -> float:
    """clutter.js gridYaw: 0 or 90 degrees with p 0.5 (two draws), else U(0, pi)."""
    return jsnum.integer(r, 0, 2) * (math.pi / 2) if r() < 0.5 else jsnum.uniform(r, 0, math.pi)


def any_yaw(r) -> float:
    """clutter.js anyYaw: U(0, 2 pi)."""
    return jsnum.uniform(r, 0, TAU)


def reel_yaw(r) -> float:
    """The cable reel's yaw (clutter.js 1126): 0 or 90 degrees with p 0.3 (two draws), else U(0, 2 pi)."""
    return jsnum.integer(r, 0, 2) * (math.pi / 2) if r() < 0.3 else jsnum.uniform(r, 0, TAU)


def _panel_spec(r) -> dict:
    return {"pal": jsnum.integer(r, 0, len(PANEL_MATS)), "bearers": r() < 0.5}


def _material_spec(r) -> dict:
    """material_stack's spec, always five draws: the subkind (rebar bundle 0.4, block pallet 0.4, bags 0.2),
    bearers, block, bag and pallet."""
    u = r()
    w = CLUTTER_PARAMS["materialSub"]
    sub = ("rebar_bundle" if u < w["rebar_bundle"] else "block_pallet" if u < w["rebar_bundle"] + w["block_pallet"]
           else "bags")
    bearers = r() < 0.6
    block = jsnum.integer(r, 0, len(BLOCKS))
    bag = jsnum.integer(r, 0, len(BAG_MATS))
    on_pallet = r() < 0.5
    return {"sub": sub, "bearers": bearers, "block": block, "bag": bag, "pallet": on_pallet}


def _timber_spec(r) -> dict:
    return {"section": jsnum.integer(r, 0, len(TIMBER_SECTIONS)), "bearers": r() < 0.5}


def _worker_spec(r) -> dict:
    return {"trousers": _pick_from(TROUSER_MATS, r), "shirt": _pick_from(SHIRT_MATS, r),
            "vest": _pick_from(VEST_MATS, r), "skin": _pick_from(SKIN_MATS, r), "helmet": _pick_from(HELMET_MATS, r)}


def _wheelbarrow_spec(r) -> dict:
    tray = _pick_from(TRAY_MATS, r)
    dark = r() < 0.5
    f1 = r()
    f2 = r()
    return {"tray": tray, "frame": "steel_dark" if dark else None,
            "fill": ("sand" if f2 < 0.5 else "debris") if f1 < 0.35 else None}


def _bucket_spec(r) -> dict:
    u = r()
    return {"mat": "plastic_black" if u < 0.55 else "plastic_orange" if u < 0.8 else "steel_galv",
            "n": 1 if r() < 0.65 else 2}


def _reel_spec(r) -> dict:
    upright = r() < 0.6
    flange = "reel_wood" if r() < 0.7 else "steel_galv"
    return {"upright": upright, "flange": flange, "cable": "plastic_black" if r() < 0.7 else "plastic_orange"}


class Builder(NamedTuple):
    """One kind's draws (clutter.js BUILDERS): spec(rng) -> dict, the choices drawn once per item, always in full;
    make(rng, spec) -> (local parts, sizes), the parts of one try in the item frame and its size draws under
    clutter.js's names; yaw(rng) -> float, the try's yaw."""
    spec: Callable
    make: Callable
    yaw: Callable


BUILDERS: dict[str, Builder] = {
    "panel_stack": Builder(_panel_spec, _panel_stack, grid_yaw),
    "material_stack": Builder(_material_spec, _material_stack, grid_yaw),
    "timber_stack": Builder(_timber_spec, _timber_stack, grid_yaw),
    "worker": Builder(_worker_spec, _worker, any_yaw),
    "wheelbarrow": Builder(_wheelbarrow_spec, _wheelbarrow, any_yaw),
    "bucket": Builder(_bucket_spec, _bucket, any_yaw),
    "debris": Builder(lambda r: {}, _debris_pile, any_yaw),
    "cable_reel": Builder(_reel_spec, _cable_reel, reel_yaw),
}


class Side(NamedTuple):
    """An item's own draws: the accepted try's point (x, y) and yaw, its spec draws, its size draws under clutter.js's
    names, and its parts before framing (clutter.js's local keys shape, lu, lv, lz, sx, sy, sz, dyaw, mat, axis)."""
    x: float
    y: float
    yaw: float
    spec: dict
    sizes: dict
    local: list


def _builder(kind: str) -> Builder:
    if kind not in BUILDERS:
        raise NotImplementedError(f"the builder of {kind} is not ported yet (M3 Task 4)")
    return BUILDERS[kind]


def _place_item(ctx: StoreyContext, kind: str, rng):
    """clutter.js placeItem (1130-1145): the spec once, then up to 40 tries of a point, a yaw and the parts, kept when
    the item stays under the ceiling band and fits; (framed, Side) or None."""
    b = _builder(kind)
    spec = b.spec(rng)
    for _ in range(CLUTTER_PARAMS["tries"]):
        ctx.tries += 1
        p = ctx.sample_point(rng)
        if p is None:
            continue
        yaw = b.yaw(rng)
        local, sizes = b.make(rng, spec)
        g = frame_parts(local, p[0], p[1], yaw, ctx.zb)
        if g["z1"] > ctx.ceil + 1e-9:
            continue
        if not ctx.fits(g["obb"], g["z0"], g["z1"]):
            continue
        ctx.add(g["obb"])
        return g, Side(p[0], p[1], yaw, spec, sizes, local)
    return None


def kind_count(T, w, rng) -> int:
    """clutter.js kindCount: floor(T w + 1e-9), plus one when the count stream's one draw is below the fraction."""
    x = T * (w if isinstance(w, numbers.Real) and math.isfinite(w) else 0)
    n = math.floor(x + 1e-9)
    return n + (1 if rng() < x - n else 0)


def _slab_formwork_above(eff: states.Effective, k: int) -> bool:
    """clutter.js slabFormworkAbove for a model-2 effective: storey k's state is a SHORING_STATES state."""
    return jsnum.at(eff.state, k) in states.SHORING_STATES


def _prop_parts(P, lu, lv, H, sp) -> None:
    """clutter.js propParts (1147-1157): a prop H high at (lu, lv): base plate, outer tube, collar, inner tube and head
    plate."""
    q = CLUTTER_PARAMS["prop"]
    split = _jmin(sp["split"], H - q["splitTopClear"])
    hc = q["collarH"] / 2
    _box(P, lu, lv, 0.0, sp["ph"], sp["plate"], sp["plate"], sp["mat"])                       # base plate
    _box(P, lu, lv, sp["ph"], split - hc, sp["ts"], sp["ts"], sp["mat"])                      # outer tube
    _box(P, lu, lv, split - hc, split + hc, sp["ts"] + 0.024, sp["ts"] + 0.024, "steel_dark")  # collar
    inner = q["innerScale"] * sp["ts"]
    _box(P, lu, lv, split + hc, H - sp["ph"], inner, inner, "steel_galv" if sp["galv"] else sp["mat"])  # inner tube
    _box(P, lu, lv, H - sp["ph"], H, sp["plate"], sp["plate"], sp["mat"])                     # head plate


def _place_field(ctx: StoreyContext, rng):
    """clutter.js placeField (1159-1206): the props' spec once, then up to 40 tries of a zone (a rectangle that keeps
    clear of the items and keep-out discs) holding a grid of props, each keeping the structure rules on its own and
    reaching a slab or beam above at least 1.2 m up; kept with enough props when the field's box keeps the floor rules.
    (framed with "props", the prop count; Side with spec the props' spec and sizes Lr, Wr, gx, gy, nu, nv and "props",
    one {lu, lv, H} per prop in part order, five parts each) or None."""
    q = CLUTTER_PARAMS["prop"]
    sp = {"mat": _pick_from(PROP_MATS, rng), "galv": rng() < q["galvP"], "ts": jsnum.uniform(rng, *q["tube"]),
          "plate": jsnum.uniform(rng, *q["plate"]), "ph": jsnum.uniform(rng, *q["plateH"]),
          "split": jsnum.uniform(rng, *q["split"])}
    for _ in range(CLUTTER_PARAMS["tries"]):
        ctx.tries += 1
        p = ctx.sample_point(rng)
        if p is None:
            continue
        yaw = jsnum.integer(rng, 0, 2) * (math.pi / 2) if rng() < q["alignedP"] else jsnum.uniform(rng, 0, math.pi)
        lr = jsnum.uniform(rng, *q["side"])
        wr = jsnum.uniform(rng, *q["side"])
        gx = jsnum.uniform(rng, *q["grid"])
        gy = jsnum.uniform(rng, *q["grid"])
        nu = max(1, math.floor((lr - sp["plate"]) / gx) + 1)
        nv = max(1, math.floor((wr - sp["plate"]) / gy) + 1)
        hu = ((nu - 1) * gx + sp["plate"]) / 2
        hv = ((nv - 1) * gy + sp["plate"]) / 2
        c = jsnum.js_cos(yaw)
        s = jsnum.js_sin(yaw)
        cand = ({"cx": p[0], "cy": p[1], "ux": c, "uy": s, "a": hu, "b": hv} if hu >= hv
                else {"cx": p[0], "cy": p[1], "ux": -s, "uy": c, "a": hv, "b": hu})
        if not ctx.clear_of_items(cand):             # the field is a zone: no item, no keep-out disc in it
            continue
        local, props = [], []
        for i in range(nu):
            if len(props) >= q["maxPerField"]:
                break
            for j in range(nv):
                if len(props) >= q["maxPerField"]:
                    break
                lu = -((nu - 1) * gx) / 2 + i * gx
                lv = -((nv - 1) * gy) / 2 + j * gy
                x = p[0] + lu * c - lv * s
                y = p[1] + lu * s + lv * c
                plate = {"cx": x, "cy": y, "ux": c, "uy": s, "a": sp["plate"] / 2, "b": sp["plate"] / 2}
                if not ctx.clear_of_structure(plate, ctx.zb, ctx.ceil):
                    continue
                top = ctx.prop_top(x, y, yaw, sp["plate"])
                if not top - ctx.zb >= q["minHeight"]:
                    continue
                _prop_parts(local, lu, lv, top - ctx.zb, sp)
                props.append({"lu": lu, "lv": lv, "H": top - ctx.zb})
        if len(props) < max(q["minProps"], math.ceil(q["coverMin"] * min(nu * nv, q["maxPerField"]))):
            continue
        g = frame_parts(local, p[0], p[1], yaw, ctx.zb)
        if not ctx.clear_of_low_floor(g["obb"]) or not ctx.floor_ok(g["obb"]):
            continue
        ctx.add(g["obb"])
        sizes = {"Lr": lr, "Wr": wr, "gx": gx, "gy": gy, "nu": nu, "nv": nv, "props": props}
        return {**g, "props": len(props)}, Side(p[0], p[1], yaw, sp, sizes, local)
    return None


# ------------------------------------------------------------------------------------------- the layout

class Layout(NamedTuple):
    """clutterLayout's result: items (clutter.js's records), per_storey (by storey index), seed, scene_seed, and the
    Side of every item by id."""
    items: list
    per_storey: dict
    seed: float
    scene_seed: object
    side: dict


def read_options(scene: Scene, eff: states.Effective, opts) -> dict:
    """clutter.js's reading of opts (1250-1264): seed (Number, 0 unless finite), scene_seed (the first of
    opts.sceneSeed, eff.scene_seed and scene.seed that is set, else None), density (1.5 when missing or not finite,
    clamped to [0, 50]), kinds (the CLUTTER_KINDS named, all when kinds is no list, less excludeKinds), only_storeys
    (a set of Number(k), or None), first_id (firstId when an integer, else the element count), keep_out ([{storey
    (an int, or None for every storey), x, y, r}] of the entries with finite x, y and r > 0), skip_props (a set of
    Number(k)) and exists (the set of opts.exists, or None)."""
    p = CLUTTER_PARAMS
    o = opts if isinstance(opts, dict) else {}
    elements = scene.elements if isinstance(scene.elements, (list, tuple)) else ()
    seed = _number(o.get("seed", jsnum.UNDEFINED))
    density = o.get("density", jsnum.UNDEFINED)
    density = p["density"] if density is jsnum.UNDEFINED or density is None else _number(density)
    if not math.isfinite(density):
        density = p["density"]
    kinds = o.get("kinds")
    kinds = ({k for k in kinds if isinstance(k, str) and k in CLUTTER_KINDS} if isinstance(kinds, (list, tuple))
             else set(CLUTTER_KINDS))
    exclude = o.get("excludeKinds")
    for k in exclude if isinstance(exclude, (list, tuple)) else ():
        if isinstance(k, str):
            kinds.discard(k)
    only = o.get("onlyStoreys")
    first_id = o.get("firstId", jsnum.UNDEFINED)
    keep_out = []
    for d in o.get("keepOut") if isinstance(o.get("keepOut"), (list, tuple)) else ():
        if not isinstance(d, dict):
            continue
        x, y, r = (_number(d.get(key, jsnum.UNDEFINED)) for key in ("x", "y", "r"))
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(r) and r > 0):
            continue
        storey = d.get("storey", jsnum.UNDEFINED)
        keep_out.append({"storey": int(storey) if _is_integer(storey) else None, "x": x, "y": y, "r": r})
    skip = o.get("skipPropStoreys")
    exists = o.get("exists")
    return {"seed": seed if math.isfinite(seed) else 0,
            "scene_seed": _pick(o.get("sceneSeed", jsnum.UNDEFINED), eff.scene_seed, scene.seed),
            "density": _clamp(density, 0, p["densityMax"]),
            "kinds": kinds,
            "only_storeys": {_number(v) for v in only} if isinstance(only, (list, tuple)) else None,
            "first_id": int(first_id) if _is_integer(first_id) else len(elements),
            "keep_out": keep_out,
            "skip_props": {_number(v) for v in skip} if isinstance(skip, (list, tuple)) else set(),
            "exists": set(exists) if isinstance(exists, (list, tuple, set, frozenset)) else None}


def clutter_layout(scene: Scene, eff: states.Effective, opts: dict | None = None) -> Layout:
    """clutter.js clutterLayout (1241-1340) for a model-2 effective eff: the site content of every storey in
    ascending order, the kinds in CLUTTER_KINDS order, each item from its own stream; see the module docstring."""
    if not isinstance(eff, states.Effective):
        raise TypeError("clutter_layout needs a states.Effective (a model-2 effective)")
    options = read_options(scene, eff, opts)
    storeys = scene.storeys if isinstance(scene.storeys, (list, tuple)) else []
    solids = scene_solids(scene, eff, options["scene_seed"], options["exists"])
    base = jsnum.seed_for(jsnum.seed_for(options["scene_seed"], "clutter"), options["seed"])
    out = []
    per_storey = {}
    for k in range(len(storeys)):
        rec = {"floor_m2": 0, "target": 0, "counts": {}, "placed": 0, "tries": 0, "props": 0, "skipped": None}
        per_storey[k] = rec
        ctx = storey_context(scene, eff, solids, options, k)
        if isinstance(ctx, Skip):
            rec["floor_m2"] = ctx.floor_m2
            rec["skipped"] = str(ctx)
            continue
        rec["floor_m2"] = ctx.floor_m2
        if not options["density"] > 0:
            continue
        storey_seed = jsnum.seed_for(base, k)
        for kind in CLUTTER_KINDS:
            if kind not in options["kinds"]:
                continue
            kind_seed = jsnum.seed_for(storey_seed, kind)
            count_rng = jsnum.mulberry32(jsnum.seed_for(kind_seed, "count"))
            if kind == "prop_field":
                if not ctx.has_above or not _slab_formwork_above(eff, k) or k in options["skip_props"]:
                    continue
                nf = jsnum.integer(count_rng, CLUTTER_PARAMS["prop"]["fields"][0], CLUTTER_PARAMS["prop"]["fields"][1])
                rec["counts"][kind] = nf
                rec["target"] += nf
                for j in range(nf):
                    placed = _place_field(ctx, jsnum.mulberry32(jsnum.seed_for(kind_seed, j)))
                    if placed is not None:
                        rec["props"] += placed[0]["props"]
                        out.append((kind, None, k, placed[0], placed[1]))
                continue
            n = kind_count(ctx.T, WEIGHTS[kind], count_rng)
            rec["counts"][kind] = n
            rec["target"] += n
            for j in range(n):
                placed = _place_item(ctx, kind, jsnum.mulberry32(jsnum.seed_for(kind_seed, j)))
                if placed is not None:
                    g, side = placed
                    out.append((kind, side.spec["sub"] if kind == "material_stack" else None, k, g, side))
        rec["tries"] = ctx.tries
    first_id = options["first_id"]
    items, sides = [], {}
    for i, (kind, sub, k, g, side) in enumerate(out):
        items.append({"id": first_id + i, "kind": kind, "subkind": sub, "storey": k, "cls": KIND_CLS[kind],
                      "obb": g["obb"], "z0": g["z0"], "z1": g["z1"], "parts": g["parts"]})
        sides[first_id + i] = side
        per_storey[k]["placed"] += 1
    return Layout(items, per_storey, options["seed"], options["scene_seed"], sides)


def build_item(kind: str, rng, x: float, y: float, yaw: float, zb: float) -> tuple[dict, Side]:
    """One item of kind drawn from rng (its spec, then one try's parts), framed at (x, y, yaw) on the floor zb without
    placement: (the item record with id and storey None, its Side). For the tests of models and sizes."""
    b = _builder(kind)
    spec = b.spec(rng)
    local, sizes = b.make(rng, spec)
    g = frame_parts(local, x, y, yaw, zb)
    item = {"id": None, "kind": kind, "subkind": spec["sub"] if kind == "material_stack" else None, "storey": None,
            "cls": KIND_CLS[kind], "obb": g["obb"], "z0": g["z0"], "z1": g["z1"], "parts": g["parts"]}
    return item, Side(x, y, yaw, spec, sizes, local)


# ------------------------------------------------------------------------------------------- the page's call

PROP_PARTS = 5                                 # the parts of one prop of a prop field (app.js:737)


class PageProp(NamedTuple):
    """One of the page's shoring props as an element of the scene that clutter.js gets (app.js:663-664): role
    "other", prop True, standing on its storey from z0 to z1 in the 0.16 m square obb {cx: x, cy: y, ux: 1, uy: 0,
    a: 0.08, b: 0.08}."""
    id: int
    storey: int
    z0: float
    z1: float
    obb: dict
    role: str = "other"
    footprint: object = None
    holes: tuple = ()
    prop: bool = True


class PageLayout(NamedTuple):
    """page_layout's result: layout (clutter_layout's), props [(storey, parts.Prop)], first_id (the first item id,
    E + P), keep_out (the discs given), scene (the Scene of pkg.elements followed by the PageProps), opts (the dict
    given to clutter_layout, exists included) and field_prop_ids {prop field item id: the ids of its props, after every
    item's in item order, one per PROP_PARTS parts (app.js:826-832)}."""
    layout: Layout
    props: list
    first_id: int
    keep_out: list
    scene: Scene
    opts: dict
    field_prop_ids: dict


def page_layout(pkg, eff: states.Effective, scene_draw: dict, vehicle: tuple | None = None) -> PageLayout:
    """app.js buildClutter's call (789-832) for the scene package pkg (scene_pkg.load_scene) in the draw scene_draw
    (frame_ref's record: seeds {geometry, plywood, clutter}, clutter_density, requested, mixed) under eff
    (states.effective_for_draw of that draw). The page's props of every SHORING_STATES storey in storey order from
    parts.prop_layout(pkg, k, E + the props so far) join the scene as PageProps and exist whatever the states; keepOut
    is the start disc {storey: start.storey or 0, x, y, r: 1.2} of pkg.meta["start"], plus {storey, x, y, r: 0.9} for
    vehicle (storey, x, y), which the generator's call leaves out; skipPropStoreys the SHORING_STATES storeys; firstId
    E + P; seed seeds["clutter"], sceneSeed seeds["geometry"], density clutter_density. ValueError when eff.scene_seed
    is not seeds["geometry"], since app.js takes both from it (440, 810)."""
    seeds = scene_draw["seeds"]
    if eff.scene_seed != seeds["geometry"]:
        raise ValueError(f"the effective states' scene seed {eff.scene_seed!r} is not the draw's geometry seed "
                         f"{seeds['geometry']!r}; app.js takes both from it")
    storeys = pkg.meta["storeys"]
    count = len(pkg.elements)
    shoring = [k for k in range(len(storeys)) if jsnum.at(eff.state, k) in states.SHORING_STATES]
    props = []
    for k in shoring:
        props.extend((k, p) for p in parts.prop_layout(pkg, k, count + len(props)))
    page_props = [PageProp(p.id, k, p.z0, p.z1, {"cx": p.x, "cy": p.y, "ux": 1, "uy": 0, "a": 0.08, "b": 0.08})
                  for k, p in props]
    scene = Scene(storeys, tuple(pkg.elements) + tuple(page_props), pkg.meta.get("seed"))
    start = pkg.meta["start"]
    keep_out = [{"storey": start.get("storey") or 0, "x": start["x"], "y": start["y"], "r": 1.2}]
    if vehicle is not None:
        storey, x, y = vehicle
        keep_out.append({"storey": storey, "x": x, "y": y, "r": 0.9})
    first_id = count + len(props)
    opts = {"seed": seeds["clutter"], "sceneSeed": seeds["geometry"], "density": scene_draw["clutter_density"],
            "firstId": first_id, "keepOut": keep_out, "skipPropStoreys": shoring,
            "exists": [p.id for p in page_props]}
    layout = clutter_layout(scene, eff, opts)
    next_id = first_id + len(layout.items)
    field_prop_ids = {}
    for it in layout.items:
        if it["kind"] == "prop_field":
            n = math.ceil(len(it["parts"]) / PROP_PARTS)
            field_prop_ids[it["id"]] = list(range(next_id, next_id + n))
            next_id += n
    return PageLayout(layout, props, first_id, keep_out, scene, opts, field_prop_ids)
