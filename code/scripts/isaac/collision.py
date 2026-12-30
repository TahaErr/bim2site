"""The collision world of M4's vehicles: a port of vehicles.js CollisionWorld and of the page's world of a draw
(M4 Task 3).

vehicles.js decides where the browser's vehicles may be (CONTRACT.md 'Collisions'): every existing element but a
slab is a box obstacle (stages.js obstacleOf, by the element's state), every existing slab a polygon with holes, and
the page's shoring props and site clutter boxes too. This module ports the world literally (the spatial hash of 2 m
cells, the y-binned slab edges, the even-odd area test, the signed distances and the move rules), so that its answers
equal vehicles.js's in node bit for bit (node/vehicles_ref.mjs, tests/test_collision.py). JavaScript's Math.max and
Math.min become clutter._jmax and _jmin (NaN and signed zeros), Math.hypot jsnum.js_hypot or jsmath.js_hypot_n, a
default parameter jsnum.UNDEFINED (so that None stays JavaScript's null, which Number reads as 0), and Math.round
jsnum.js_round.

Interface:
    CELL = 2.0, PATH_STEP = 0.02, PATH_SAMPLES_MAX = 4096, SD_TOL = 1e-9, FLOOR_TOL = 0.03, FLOOR_LEVEL_TOL = 0.30,
    BAND = (0.05, 1.6), ENVELOPE_GROW = 20.0, GROUND_RADIUS = 0.30, DRONE_RADIUS = 0.35: vehicles.js's values.
    ExtraElement(id, storey, z0, z1, obb, role='other', clutter=True, kind=None, subkind=None, footprint=None,
        holes=()): an element that the page adds to the world (a clutter item; a page prop is clutter.PageProp).
    CollisionWorld(scene: dict, effective: states.Effective, scene_seed: int, extra: list | None = None)
        scene {storeys, elements, bounds, seed} as scene.json and scene_pkg give them; extra the page's props and
        clutter items, which exist whatever the states (app.js 459-461). Methods (vehicles.js's, in snake case):
        ground_status(x, y, storey, radius=UNDEFINED) -> [on_floor, clear]; ground_free(...) -> bool;
        ground_may_move(x0, y0, x1, y1, storey, radius=UNDEFINED) -> bool; sphere_clear(x, y, z, r=UNDEFINED);
        sphere_in_envelope(...); sphere_free(...); sphere_may_move(x0, y0, z0, x1, y1, z1, r=UNDEFINED,
        path=UNDEFINED) -> bool; clamp_to_envelope(x, y, z, r=UNDEFINED) -> list; floor_top(storey) -> float;
        floor_exists(storey) -> bool; properties ground_z and bounds; storeys, boxes and slabs as lists; summary() ->
        dict in vehicles_ref.mjs's 'world' form; floor_slabs(storey) -> list of (outer ring, holes), the storey's floor
        slabs, and band_slabs(lo, hi) -> list of (outer ring, holes), the slabs whose height range meets (lo, hi) as
        ground_status tests them (Python-only helpers for the robot's grid, which node does not check).
    inside_area(slab, x, y) -> bool, along_path_steps(x0, y0, z0, x1, y1, z1) -> int: the module's helpers.
    build_world(package: str, draw: dict, kind: str) -> CollisionWorld
        the page's world of the scene draw draw (frame_ref's record: seeds, clutter_density, requested, mixed) of the
        scene package folder package: the states of states.effective_for_draw, the page's props and the browser's
        clutter of clutter.page_layout (the generator's call, no vehicle disc); for kind 'device' also every added
        item of site_extra.added_page_layout that site_extra.COLLIDES marks, shown or not, since M3's switches only show
        or hide them (one world per draw); ValueError for another kind.

The legacy effective object (vehicles.js 389, a world without states) is not ported; effective must be given. The
module reads the scene package through scene_pkg (paths.check_allowed) and writes nothing; it imports neither pxr nor
Isaac Sim.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import clutter
import jsmath
import jsnum
import parts
import scene_pkg
import site_extra
import states

UNDEFINED = jsnum.UNDEFINED
CELL = 2.0
PATH_STEP = 0.02                    # m: the rule of a pose that is not free is checked this often along a move
PATH_SAMPLES_MAX = 4096             # guards against absurd move lengths
SD_TOL = 1e-9                       # m: a signed distance "decreases" only by more than this (rounding)
FLOOR_TOL = 0.03                    # GROUND.floorTol
FLOOR_LEVEL_TOL = 0.30              # GROUND.floorLevelTol
BAND = (0.05, 1.6)                  # GROUND.bandLow and bandHigh above floor_top
ENVELOPE_GROW = 20.0                # DRONE.boundsMargin
GROUND_RADIUS = 0.30                # GROUND.radius
DRONE_RADIUS = 0.35                 # DRONE.radius
_HASH_SPAN = 1048576                # SpatialHash.key's offsets
_HASH_ROW = 2097152

_jmax, _jmin = clutter._jmax, clutter._jmin


class ExtraElement(NamedTuple):
    """An element that the page adds to the world: a clutter item as app.js 820-823 makes it (role 'other', clutter
    True), or a slab of a synthetic scene in the tests."""
    id: int
    storey: int
    z0: float
    z1: float
    obb: dict | None
    role: str = "other"
    clutter: bool = True
    kind: str | None = None
    subkind: object = None
    footprint: object = None
    holes: tuple = ()


# ------------------------------------------------------------------------------------------------ helpers

def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _finite_or(x, d):
    v = jsnum.js_number(x)
    return v if math.isfinite(v) else d


def _is_finite(v) -> bool:
    """Number.isFinite(v): a number (not a bool) that is finite; no coercion."""
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _pick(*xs):
    for x in xs:
        if x is not UNDEFINED and x is not None:
            return x
    return UNDEFINED


def _floor(v: float) -> float:
    """Math.floor(v) as a double (NaN and the infinities as they are)."""
    return float(math.floor(v)) if math.isfinite(v) else v


def _z_gap(z, z0, z1):
    return z0 - z if z < z0 else z - z1 if z > z1 else 0


def _box_dist2(b, x, y):
    dx = x - b.cx
    dy = y - b.cy
    lu = dx * b.ux + dy * b.uy
    lv = -dx * b.uy + dy * b.ux
    qu = lu - b.a if lu > b.a else lu + b.a if lu < -b.a else 0
    qv = lv - b.b if lv > b.b else lv + b.b if lv < -b.b else 0
    return qu * qu + qv * qv


def _seg_dist2(x0, y0, x1, y1, px, py):
    dx = x1 - x0
    dy = y1 - y0
    l2 = dx * dx + dy * dy
    t = ((px - x0) * dx + (py - y0) * dy) / l2 if l2 > 0 else 0
    t = 0 if t < 0 else 1 if t > 1 else t
    qx = x0 + t * dx - px
    qy = y0 + t * dy - py
    return qx * qx + qy * qy


def _box_signed(b, x, y):
    dx = x - b.cx
    dy = y - b.cy
    qu = abs(dx * b.ux + dy * b.uy) - b.a
    qv = abs(-dx * b.uy + dy * b.ux) - b.b
    if qu > 0 or qv > 0:
        return jsnum.js_hypot(_jmax(qu, 0), _jmax(qv, 0))
    return _jmax(qu, qv)


def _prism_signed(p, z, z0, z1):
    qz = abs(z - 0.5 * (z0 + z1)) - 0.5 * (z1 - z0)
    if p > 0 or qz > 0:
        return jsnum.js_hypot(_jmax(p, 0), _jmax(qz, 0))
    return _jmax(p, qz)


def along_path_steps(x0, y0, z0, x1, y1, z1) -> int:
    """alongPath's step count: min(PATH_SAMPLES_MAX, max(1, ceil(Math.hypot(dx, dy, dz) / PATH_STEP)))."""
    length = jsmath.js_hypot_n(x1 - x0, y1 - y0, z1 - z0)
    return int(_jmin(PATH_SAMPLES_MAX, _jmax(1, float(math.ceil(length / PATH_STEP)))))


def _along_path(x0, y0, z0, x1, y1, z1, ok) -> bool:
    """vehicles.js alongPath: ok(a, b) for consecutive points of the straight path p0 -> p1, PATH_STEP or less apart;
    True when every step passes."""
    n = along_path_steps(x0, y0, z0, x1, y1, z1)
    ax, ay, az = x0, y0, z0
    for i in range(1, n + 1):
        t = i / n
        bx = x1 if i == n else x0 + t * (x1 - x0)
        by = y1 if i == n else y0 + t * (y1 - y0)
        bz = z1 if i == n else z0 + t * (z1 - z0)
        if not ok(ax, ay, az, bx, by, bz):
            return False
        ax, ay, az = bx, by, bz
    return True


# ------------------------------------------------------------------------------------------------ spatial hash

class _Box:
    __slots__ = ("kind", "id", "role", "storey", "cx", "cy", "ux", "uy", "a", "b", "z0", "z1", "stamp")

    def __init__(self, e, o: dict, z0, z1):
        self.kind = "box"
        self.id, self.role, self.storey = e.id, e.role, e.storey
        self.cx, self.cy, self.ux, self.uy, self.a, self.b = o["cx"], o["cy"], o["ux"], o["uy"], o["a"], o["b"]
        self.z0, self.z1 = z0, z1
        self.stamp = 0


class _Edge:
    __slots__ = ("kind", "slab", "x0", "y0", "x1", "y1", "stamp")

    def __init__(self, slab, i):
        self.kind = "edge"
        self.slab = slab
        self.x0, self.y0, self.x1, self.y1 = slab.ex0[i], slab.ey0[i], slab.ex1[i], slab.ey1[i]
        self.stamp = 0


class _Slab:
    __slots__ = ("kind", "id", "storey", "z0", "z1", "minx", "miny", "maxx", "maxy", "ne", "ex0", "ey0", "ex1", "ey1",
                 "er", "n_rings", "y0", "h", "nb", "bstart", "bidx", "floor_of", "stamp", "rings")


class _SpatialHash:
    """vehicles.js SpatialHash: items listed in every cell their box meets, a 'big' list for items whose box covers
    too many cells, and a stamp per query so that each item is tested once."""

    def __init__(self, cell: float):
        self.cell = cell
        self.cells: dict[int, list] = {}
        self.big: list = []
        self.stamp = 0

    @staticmethod
    def key(ix, iy) -> int:
        return (int(ix) + _HASH_SPAN) * _HASH_ROW + (int(iy) + _HASH_SPAN)

    def insert(self, item, minx, miny, maxx, maxy) -> None:
        c = self.cell
        ix0, ix1 = _floor(minx / c), _floor(maxx / c)
        iy0, iy1 = _floor(miny / c), _floor(maxy / c)
        if not all(math.isfinite(v) for v in (ix0, ix1, iy0, iy1)):
            return
        in_range = max(abs(ix0), abs(ix1), abs(iy0), abs(iy1)) < 1048575
        if not in_range or (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 65536:
            self.big.append(item)
            return
        for ix in range(int(ix0), int(ix1) + 1):
            for iy in range(int(iy0), int(iy1) + 1):
                self.cells.setdefault(self.key(ix, iy), []).append(item)

    def query(self, minx, miny, maxx, maxy, fn) -> bool:
        """fn(item) once per item whose cells meet the box; True as soon as fn returns True."""
        self.stamp += 1
        s = self.stamp
        for it in self.big:
            if it.stamp != s:
                it.stamp = s
                if fn(it):
                    return True
        c = self.cell
        ix0, ix1 = _floor(minx / c), _floor(maxx / c)
        iy0, iy1 = _floor(miny / c), _floor(maxy / c)
        if not all(math.isfinite(v) for v in (ix0, ix1, iy0, iy1)):
            return False
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > len(self.cells):        # a huge query: walk the filled cells instead
            for k, arr in self.cells.items():
                ix = math.floor(k / _HASH_ROW) - _HASH_SPAN
                iy = (k % _HASH_ROW) - _HASH_SPAN
                if ix < ix0 or ix > ix1 or iy < iy0 or iy > iy1:
                    continue
                for it in arr:
                    if it.stamp != s:
                        it.stamp = s
                        if fn(it):
                            return True
            return False
        for ix in range(int(ix0), int(ix1) + 1):
            for iy in range(int(iy0), int(iy1) + 1):
                arr = self.cells.get(self.key(ix, iy))
                if not arr:
                    continue
                for it in arr:
                    if it.stamp != s:
                        it.stamp = s
                        if fn(it):
                            return True
        return False


# ------------------------------------------------------------------------------------------------ slabs

def _ring_of(raw):
    """vehicles.js ringOf: the ring's points as [x, y] pairs of numbers, consecutive repeats and the closing repeat
    dropped; None for anything that is not an array of points or a ring of fewer than 3 points."""
    if not isinstance(raw, (list, tuple)):
        return None
    pts = []
    for p in raw:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            return None
        x = jsnum.js_number(p[0])
        y = jsnum.js_number(p[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        if pts and pts[-1][0] == x and pts[-1][1] == y:
            continue
        pts.append((x, y))
    if len(pts) > 1 and pts[0][0] == pts[-1][0] and pts[0][1] == pts[-1][1]:
        pts.pop()
    return pts if len(pts) >= 3 else None


def _make_slab(e, rings, z0, z1) -> _Slab:
    """vehicles.js makeSlab: the rings' edges, outer first, with their ring index, and the edges binned by y."""
    s = _Slab()
    ex0, ey0, ex1, ey1, er = [], [], [], [], []
    minx, miny, maxx, maxy = math.inf, math.inf, -math.inf, -math.inf
    for ri, r in enumerate(rings):
        for i, p in enumerate(r):
            q = r[(i + 1) % len(r)]
            ex0.append(p[0])
            ey0.append(p[1])
            ex1.append(q[0])
            ey1.append(q[1])
            er.append(ri)
            minx = _jmin(minx, p[0])
            maxx = _jmax(maxx, p[0])
            miny = _jmin(miny, p[1])
            maxy = _jmax(maxy, p[1])
    ne = len(ex0)
    h = _jmax((maxy - miny) / 256, 0.25)
    nb = int(math.floor((maxy - miny) / h)) + 1

    def span(i):
        return (int(_clamp(math.floor((_jmin(ey0[i], ey1[i]) - miny) / h), 0, nb - 1)),
                int(_clamp(math.floor((_jmax(ey0[i], ey1[i]) - miny) / h), 0, nb - 1)))

    bstart = [0] * (nb + 1)
    for i in range(ne):
        b0, b1 = span(i)
        for b in range(b0, b1 + 1):
            bstart[b + 1] += 1
    for b in range(nb):
        bstart[b + 1] += bstart[b]
    fill = bstart[:nb]
    bidx = [0] * bstart[nb]
    for i in range(ne):
        b0, b1 = span(i)
        for b in range(b0, b1 + 1):
            bidx[fill[b]] = i
            fill[b] += 1
    s.kind, s.id, s.storey, s.z0, s.z1 = "slab", e.id, e.storey, z0, z1
    s.minx, s.miny, s.maxx, s.maxy = minx, miny, maxx, maxy
    s.ne, s.ex0, s.ey0, s.ex1, s.ey1, s.er = ne, ex0, ey0, ex1, ey1, er
    s.n_rings, s.y0, s.h, s.nb, s.bstart, s.bidx = len(rings), miny, h, nb, bstart, bidx
    s.floor_of, s.stamp = -1, 0
    s.rings = [list(r) for r in rings]
    return s


def inside_area(s: _Slab, x, y) -> bool:
    """vehicles.js insideArea: (x, y) lies inside the slab's outer ring and in none of its holes (even-odd per ring
    over the edges of y's bin)."""
    if not (s.minx <= x <= s.maxx and s.miny <= y <= s.maxy):
        return False
    b = _floor((y - s.y0) / s.h)
    if not (b >= 0 and b < s.nb):
        return False
    b = int(b)
    par = [0] * s.n_rings
    for j in range(s.bstart[b], s.bstart[b + 1]):
        i = s.bidx[j]
        ya = s.ey0[i]
        yb = s.ey1[i]
        if (ya > y) != (yb > y):
            xi = s.ex0[i] + ((y - ya) * (s.ex1[i] - s.ex0[i])) / (yb - ya)
            if x < xi:
                par[s.er[i]] ^= 1
    if not par[0]:
        return False
    return not any(par[r] for r in range(1, s.n_rings))


def _slab_signed(s: _Slab, x, y):
    d2 = math.inf
    for i in range(s.ne):
        q = _seg_dist2(s.ex0[i], s.ey0[i], s.ex1[i], s.ey1[i], x, y)
        if q < d2:
            d2 = q
    d = math.sqrt(d2)
    return -d if inside_area(s, x, y) else d


# ------------------------------------------------------------------------------------------------ the world

class CollisionWorld:
    """vehicles.js CollisionWorld for a model-2 effective object (module docstring)."""

    def __init__(self, scene: dict, effective, scene_seed, extra: list | None = None):
        sc = scene if isinstance(scene, dict) else {}
        storeys = sc.get("storeys", UNDEFINED)
        self.storeys = list(storeys) if isinstance(storeys, (list, tuple)) else []
        if effective is None:
            raise ValueError("a collision world needs the draw's effective states (the legacy object is not ported)")
        eff = effective
        self.effective = eff
        self.scene_seed = _pick(scene_seed, getattr(eff, "scene_seed", UNDEFINED), getattr(eff, "seed", UNDEFINED),
                                sc.get("seed", UNDEFINED))
        self.hash = _SpatialHash(CELL)
        self.boxes: list[_Box] = []
        self.slabs: list[_Slab] = []
        extra = list(extra or ())
        self._extra_ids = {e.id for e in extra}
        elements = sc.get("elements", UNDEFINED)
        elements = list(elements) if isinstance(elements, (list, tuple)) else []
        for i, e in enumerate(elements + extra):
            if e is None or not self._exists(e, i, eff):
                continue
            if e.role == "slab":
                self._add_slab(e)
                continue
            s = e.storey
            state = states.state_of_element(e, eff)
            ob = parts.obstacle_of(e, jsnum.at(self.storeys, s), "none" if state is None else state,
                                   states.ceiling_above(eff, s), self.scene_seed)
            if ob is not None:
                self._add_box(e, ob)
        b = sc.get("bounds", UNDEFINED)
        lo = [jsnum.js_number(v) for v in b["min"][:3]] if isinstance(b, dict) and isinstance(
            b.get("min"), (list, tuple)) else []
        hi = [jsnum.js_number(v) for v in b["max"][:3]] if isinstance(b, dict) and isinstance(
            b.get("max"), (list, tuple)) else []
        if len(lo) == 3 and len(hi) == 3 and all(math.isfinite(v) for v in lo + hi):
            self._bounds = {"min": [v - ENVELOPE_GROW for v in lo], "max": [v + ENVELOPE_GROW for v in hi]}
        else:
            self._bounds = None
        ft0 = jsnum.js_number(self.storeys[0].get("floor_top", UNDEFINED)) if self.storeys else math.nan
        low = ft0 if math.isfinite(ft0) else lo[2] if len(lo) == 3 and math.isfinite(lo[2]) else 0
        self._ground_z = _jmin(low, 0)
        if self._bounds:
            self._bounds["min"][2] = _jmin(self._bounds["min"][2], self._ground_z)

    @property
    def ground_z(self) -> float:
        return self._ground_z

    @property
    def bounds(self) -> dict | None:
        return self._bounds

    def _exists(self, e, i, eff) -> bool:
        """vehicles.js _exists with the page's exists object: an added element exists; any other follows
        stages.elementExists."""
        ident = e.id if isinstance(e.id, int) and not isinstance(e.id, bool) else i
        if ident in self._extra_ids:
            return True
        return states.element_exists(e, eff)

    def _add_box(self, e, ob) -> None:
        o = ob.obb
        box = _Box(e, o, ob.z0, ob.z1)
        hx = abs(o["ux"]) * o["a"] + abs(o["uy"]) * o["b"]
        hy = abs(o["uy"]) * o["a"] + abs(o["ux"]) * o["b"]
        self.hash.insert(box, o["cx"] - hx, o["cy"] - hy, o["cx"] + hx, o["cy"] + hy)
        self.boxes.append(box)

    def _add_slab(self, e) -> None:
        outer = _ring_of(e.footprint)
        z0 = jsnum.js_number(e.z0)
        z1 = jsnum.js_number(e.z1)
        if not outer or not math.isfinite(z0) or not math.isfinite(z1):
            return
        if z1 < z0:
            z0, z1 = z1, z0
        holes = [h for h in (_ring_of(r) for r in (e.holes if isinstance(e.holes, (list, tuple)) else ())) if h]
        s = _make_slab(e, [outer, *holes], z0, z1)
        k = e.storey
        whole = isinstance(k, (int, float)) and not isinstance(k, bool) and math.isfinite(k) and float(k).is_integer()
        s.floor_of = int(k) if (whole and 0 <= k < len(self.storeys)
                                and abs(z1 - self.floor_top(k)) <= FLOOR_LEVEL_TOL) else -1
        self.hash.insert(s, s.minx, s.miny, s.maxx, s.maxy)
        for i in range(s.ne):
            ed = _Edge(s, i)
            self.hash.insert(ed, _jmin(ed.x0, ed.x1), _jmin(ed.y0, ed.y1), _jmax(ed.x0, ed.x1), _jmax(ed.y0, ed.y1))
        self.slabs.append(s)

    def floor_top(self, storey_index=UNDEFINED) -> float:
        """floor_top of a storey (the index rounded and clamped to the storeys; 0 without storeys)."""
        n = len(self.storeys)
        if not n:
            return 0
        i = _clamp(jsnum.js_round(_finite_or(storey_index, 0)), 0, n - 1)
        return _finite_or(self.storeys[int(i)].get("floor_top", UNDEFINED), 0)

    def floor_exists(self, storey_index=UNDEFINED) -> bool:
        """Whether the floor slab of a storey exists (the lowest always, else the slab above the storey below)."""
        k = jsnum.js_round(_finite_or(storey_index, -1))
        if k < 0 or k >= len(self.storeys):
            return False
        if k == 0:
            return True
        sa = getattr(self.effective, "slab_above", UNDEFINED)
        return isinstance(sa, (list, tuple)) and jsnum.truthy(jsnum.at(sa, k - 1))

    def floor_slabs(self, storey) -> list:
        """The floor slabs of a storey as [(outer ring, [holes])], each ring a list of (x, y) as ringOf gives it: the
        existing slabs whose floorOf is the storey, in element order (a Python-only helper for the robot's grid)."""
        return [(s.rings[0], s.rings[1:]) for s in self.slabs if s.floor_of == storey]

    def band_slabs(self, lo, hi) -> list:
        """The slabs whose height range meets the band (lo, hi), z0 < hi and z1 > lo as ground_status's blocks takes
        them, as [(outer ring, [holes])] in element order (a Python-only helper for the robot's grid)."""
        return [(s.rings[0], s.rings[1:]) for s in self.slabs if s.z0 < hi and s.z1 > lo]

    def ground_status(self, x, y, storey_index=UNDEFINED, radius=UNDEFINED) -> list:
        """[on_floor, clear] of the ground vehicle's disc at (x, y) on a storey (vehicles.js groundStatus)."""
        r = _jmax(0, _finite_or(radius, GROUND_RADIUS))
        if not (_is_finite(x) and _is_finite(y)):
            return [False, False]
        k = jsnum.js_round(_finite_or(storey_index, 0))
        t = FLOOR_TOL

        def on_floor_of(it):
            if it.kind == "slab":
                return it.floor_of == k and inside_area(it, x, y)
            if it.kind == "edge":
                return it.slab.floor_of == k and _seg_dist2(it.x0, it.y0, it.x1, it.y1, x, y) <= t * t
            return False

        on_floor = self.hash.query(x - t, y - t, x + t, y + t, on_floor_of)
        ft = self.floor_top(k)
        lo = ft + BAND[0]
        hi = ft + BAND[1]
        r2 = r * r

        def blocks(it):
            if it.kind == "box":
                return it.z0 < hi and it.z1 > lo and _box_dist2(it, x, y) < r2
            s = it if it.kind == "slab" else it.slab
            if not (s.z0 < hi and s.z1 > lo):
                return False
            return inside_area(s, x, y) if it.kind == "slab" else _seg_dist2(it.x0, it.y0, it.x1, it.y1, x, y) < r2

        blocked = self.hash.query(x - r, y - r, x + r, y + r, blocks)
        return [on_floor, not blocked]

    def ground_free(self, x, y, storey_index=UNDEFINED, radius=UNDEFINED) -> bool:
        on_floor, clear = self.ground_status(x, y, storey_index, radius)
        return on_floor and clear

    def ground_may_move(self, x0, y0, x1, y1, storey_index=UNDEFINED, radius=UNDEFINED) -> bool:
        """vehicles.js groundMayMove: from a free pose the end must be free; from a pose that is not free the floor
        is kept when it is stood on, and every 2 cm no band obstacle that the disc overlaps comes nearer."""
        if not all(_is_finite(v) for v in (x0, y0, x1, y1)):
            return False
        r = _jmax(0, _finite_or(radius, GROUND_RADIUS))
        k = jsnum.js_round(_finite_or(storey_index, 0))
        here = self.ground_status(x0, y0, k, r)
        there = self.ground_status(x1, y1, k, r)
        if here[0] and not there[0]:
            return False
        if here[1]:
            return there[1]
        return _along_path(x0, y0, 0, x1, y1, 0, lambda ax, ay, az, bx, by, bz: self._disc_no_deeper(ax, ay, bx, by,
                                                                                                        k, r))

    def _disc_no_deeper(self, x0, y0, x1, y1, k, r) -> bool:
        ft = self.floor_top(k)
        lo = ft + BAND[0]
        hi = ft + BAND[1]

        def deeper_of(it):
            if it.kind == "edge" or not (it.z0 < hi and it.z1 > lo):
                return False
            sd = _box_signed if it.kind == "box" else _slab_signed
            d1 = sd(it, x1, y1)
            return d1 < r and d1 < sd(it, x0, y0) - SD_TOL

        return not self.hash.query(x1 - r, y1 - r, x1 + r, y1 + r, deeper_of)

    def sphere_clear(self, x, y, z, r=UNDEFINED) -> bool:
        """True when the sphere meets no obstacle prism and no existing slab (vehicles.js sphereClear)."""
        rr = _jmax(0, _finite_or(r, DRONE_RADIUS))
        if not (_is_finite(x) and _is_finite(y) and _is_finite(z)):
            return False
        r2 = rr * rr

        def hits(it):
            if it.kind == "box":
                dz = _z_gap(z, it.z0, it.z1)
                return dz < rr and _box_dist2(it, x, y) + dz * dz < r2
            s = it if it.kind == "slab" else it.slab
            dz = _z_gap(z, s.z0, s.z1)
            if not dz < rr:
                return False
            if it.kind == "slab":
                return inside_area(s, x, y)
            return _seg_dist2(it.x0, it.y0, it.x1, it.y1, x, y) < r2 - dz * dz

        return not self.hash.query(x - rr, y - rr, x + rr, y + rr, hits)

    def sphere_in_envelope(self, x, y, z, r=UNDEFINED) -> bool:
        """True when the sphere is at or above ground_z + r and inside the scene bounds grown by 20 m."""
        rr = _jmax(0, _finite_or(r, DRONE_RADIUS))
        if not (_is_finite(x) and _is_finite(y) and _is_finite(z)):
            return False
        if z - rr < self._ground_z:
            return False
        b = self._bounds
        if not b:
            return True
        return (x - rr >= b["min"][0] and x + rr <= b["max"][0] and y - rr >= b["min"][1] and y + rr <= b["max"][1]
                and z - rr >= b["min"][2] and z + rr <= b["max"][2])

    def sphere_free(self, x, y, z, r=UNDEFINED) -> bool:
        return self.sphere_in_envelope(x, y, z, r) and self.sphere_clear(x, y, z, r)

    def sphere_may_move(self, x0, y0, z0, x1, y1, z1, r=UNDEFINED, path=UNDEFINED) -> bool:
        """vehicles.js sphereMayMove: no obstacle that the sphere overlaps comes nearer to its centre, every 2 cm
        along the straight path (path true, the default) or at p1 only."""
        if not all(_is_finite(v) for v in (x0, y0, z0, x1, y1, z1)):
            return False
        rr = _jmax(0, _finite_or(r, DRONE_RADIUS))

        def ok(ax, ay, az, bx, by, bz):
            return self._sphere_no_deeper(ax, ay, az, bx, by, bz, rr)

        along = True if path is UNDEFINED else jsnum.truthy(path)
        return _along_path(x0, y0, z0, x1, y1, z1, ok) if along else ok(x0, y0, z0, x1, y1, z1)

    def _sphere_no_deeper(self, x0, y0, z0, x1, y1, z1, r) -> bool:
        def deeper_of(it):
            if it.kind == "edge" or not (_z_gap(z1, it.z0, it.z1) < r):
                return False
            sd = _box_signed if it.kind == "box" else _slab_signed
            d1 = _prism_signed(sd(it, x1, y1), z1, it.z0, it.z1)
            return d1 < r and d1 < _prism_signed(sd(it, x0, y0), z0, it.z0, it.z1) - SD_TOL

        return not self.hash.query(x1 - r, y1 - r, x1 + r, y1 + r, deeper_of)

    def clamp_to_envelope(self, x, y, z, r=UNDEFINED) -> list:
        """The nearest point at which a sphere of radius r lies in the envelope (vehicles.js clampToEnvelope)."""
        rr = _jmax(0, _finite_or(r, DRONE_RADIUS))
        px, py, pz = x, y, _jmax(jsnum.js_number(z), self._ground_z + rr)
        b = self._bounds
        if b:
            def lim(v, lo, hi):
                return _clamp(v, lo, hi) if lo <= hi else 0.5 * (lo + hi)

            px = lim(px, b["min"][0] + rr, b["max"][0] - rr)
            py = lim(py, b["min"][1] + rr, b["max"][1] - rr)
            pz = lim(pz, _jmax(b["min"][2] + rr, self._ground_z + rr), b["max"][2] - rr)
        return [px, py, pz]

    def summary(self) -> dict:
        """The world in vehicles_ref.mjs's 'world' form (the module docstring of the oracle)."""
        return {
            "boxes": [[b.id, b.role, b.storey, b.cx, b.cy, b.ux, b.uy, b.a, b.b, b.z0, b.z1] for b in self.boxes],
            "slabs": [{"id": s.id, "storey": s.storey, "z0": s.z0, "z1": s.z1, "floorOf": s.floor_of, "minx": s.minx,
                       "miny": s.miny, "maxx": s.maxx, "maxy": s.maxy, "h": s.h, "nb": s.nb, "nRings": s.n_rings,
                       "edges": [[s.ex0[i], s.ey0[i], s.ex1[i], s.ey1[i], s.er[i]] for i in range(s.ne)],
                       "bstart": list(s.bstart), "bidx": list(s.bidx)} for s in self.slabs],
            "bounds": None if self._bounds is None else {"min": list(self._bounds["min"]),
                                                          "max": list(self._bounds["max"])},
            "groundZ": self._ground_z, "sceneSeed": self.scene_seed, "cells": len(self.hash.cells),
            "big": len(self.hash.big)}


def build_world(package: str, draw: dict, kind: str) -> CollisionWorld:
    """The page's world of the scene draw draw in the scene package folder package (module docstring)."""
    if kind not in ("browser", "device"):
        raise ValueError(f"a world is built for the 'browser' or the 'device' profile, not {kind!r}")
    pkg = scene_pkg.load_scene(package)
    n = len(pkg.meta["storeys"])
    eff = states.effective_for_draw(pkg.elements, n, draw["requested"], draw["mixed"], draw["seeds"]["geometry"])
    page = clutter.page_layout(pkg, eff, draw)
    extra = list(page.scene.elements[len(pkg.elements):])                  # the page's props (clutter.PageProp)
    items = list(page.layout.items)
    if kind == "device":
        items += [it for it in site_extra.added_page_layout(page, eff).items if site_extra.COLLIDES[it["kind"]]]
    extra += [ExtraElement(it["id"], it["storey"], it["z0"], it["z1"], it["obb"], kind=it["kind"],
                           subkind=it.get("subkind")) for it in items]
    scene = {"storeys": pkg.meta["storeys"], "elements": list(pkg.elements), "bounds": pkg.meta.get("bounds"),
             "seed": pkg.meta.get("seed", UNDEFINED)}
    return CollisionWorld(scene, eff, draw["seeds"]["geometry"], extra)
