"""Drone autonomy world: procedural formwork storeys, true occupancy, range sensor, online map and the view rule.

Plan docs/superpowers/plans/2026-12-20-drone-autonomy.md (Task 1); protocol addendum C
docs/superpowers/specs/2026-12-20-lockin-protocol-addC.md (section 10). scripts/cmp728/robot.py is imported, never
edited: every grid here is a robot.OccupancyGrid (0.10 m cells, rows = y, cols = x), with the drone's radius 0.25 m
and margin 0.05 m (thr 0.30 m).

Public API (plan frame metres, angles in radians unless a name ends in _deg):
    Storey (dataclass), make_storey(seed, level), storey_fingerprint(st)
    grid_of(obstacles, outline), true_grid(st), bim_prior(st), grid_from_mask(template, occ)
    beam_angles(n), scan(true, xy, n_beams=360, max_range=6.0)
    OnlineMap(template, prior_occ=None, max_range=6.0): .update(xy, ranges), .grid(), .known_frac(), .state
    column_centre(poly), line_of_sight(true, p, column_poly), valid_view(true, p, column_poly, earlier)
    snap_free(grid, xy, max_m=1.0), draw_start(grid, outline, rng), prop_polygon(xy)

Rules fixed by the plan's Global Constraints are module constants (OUTLINE_W ... MAX_VIEWS). Choices the plan left
to the builder (each the simplest one that keeps the storeys valid; all listed in the task-1 report):
- Outline is an axis-aligned rectangle (0, 0)-(w, h). Columns, walls, boxes and corridors are axis-aligned too.
- Column grid: one x and one y spacing per storey, centred in the outline with nodes at least COL_EDGE = 2.0 m from
  it; each column jittered by up to 0.5 m per axis, its own side drawn in 0.4-0.6 m; ids C000, C001, ... row-major.
- Walls: 0.25 m thick, 2-4 m long, horizontal or vertical, at least 1.0 m inside the outline and 0.5 m from columns
  and other walls (50 tries each; a wall that does not fit is left out).
- Corridors: full-length horizontal or vertical strips 1.5 m wide; they are cleared of props and boxes (walls and
  columns stay: they are structure).
- Material boxes: sides drawn in 0.5-2.0 m, at least 0.5 m inside the outline, 1.0 m from columns, 0.5 m from walls
  and boxes, outside corridors (50 tries each; fewer than 3 placed makes the storey invalid).
- Props: one lattice per storey (x and y spacing each drawn in the level's range, random lattice offset), each node
  jittered by up to 0.15 m per axis; a prop is a regular 8-gon of circumradius 0.05 m; a prop is dropped when its
  centre is under 0.30 m inside the outline, when the 8-gon could come within 0.4 m of a column face (centre distance
  < 0.45 m), within 0.10 m of a wall or box, or when it would touch a corridor.
- Random streams: the layout (outline, columns, walls, corridors, boxes) and the drawn start depend on the seed only;
  the props on the seed and the level. So one seed gives the same storey at every density level, unless a level
  needed a redraw (meta["attempt"]).
- Start: one point drawn uniformly in the 2 m band inside the outline, snapped to the nearest plan-free cell within
  1 m (snap_free). The storey is invalid, and drawn again with the next attempt number, when nothing is free within
  1 m, when the snapped start leaves the 2 m band, or when it lies outside the largest connected plan-free region
  (a start sealed in by props would make every column unreachable).
- Range sensor: exact grid traversal (Amanatides and Woo) of every beam on the un-inflated occupancy; the range is
  the distance to the entry point of the first occupied (or off-grid) cell, max_range when there is none. A beam
  through a cell corner touches the side cell over a length under ZERO_LEN = 1e-9 m: such a touch is no crossing
  (neither a hit nor a free observation), which keeps the sensor and the online map exactly consistent.
- Online map: cells a beam crosses before its hit are free, the hit cell is occupied; occupied is never cleared.
- Line of sight: the segment from the drone to the column centre crosses no occupied cell before it reaches a cell of
  that column (cells rasterised by robot.py's rule; corner touches do not count, as for the sensor).
"""
from __future__ import annotations

import functools
import hashlib
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts", "cmp728"))
sys.path.insert(0, os.path.join(REPO, "scripts", "isaac"))

import robot  # noqa: E402

# ------------------------------------------------------------------------------------------------ Global Constraints
RES = robot.RES                    # 0.10 m grid
RADIUS = 0.25                      # drone disc
MARGIN = 0.05                      # thr = 0.30 m
PAD = 0.5                          # robot.OccupancyGrid default pad (occupied ring outside the outline)
STEP_M = 0.25                      # motion step (Task 2)
N_HEADINGS = 8
N_BEAMS = 360
MAX_RANGE = 6.0
VIEW_MIN_M, VIEW_MAX_M = 1.0, 4.0
MAX_VIEWS = 3
VIEW_SEP_M = 1.0
VIEW_SEP_DEG = 30.0
LEVELS = ("low", "mid", "high")
OUTLINE_W = (30.0, 50.0)
OUTLINE_H = (20.0, 30.0)
COL_SPACING = (5.0, 8.0)
COL_JITTER = 0.5
COL_SIDE = (0.4, 0.6)
N_WALLS = (0, 4)
WALL_T = 0.25
WALL_L = (2.0, 4.0)
PROP_DIAM = 0.10
PROP_SPACING = {"low": (1.4, 1.6), "mid": (1.1, 1.4), "high": (0.9, 1.1)}
PROP_JITTER = 0.15
PROP_COLUMN_CLEAR = 0.4
N_CORRIDORS = (0, 3)
CORRIDOR_W = 1.5
N_BOXES = (3, 8)
BOX_SIDE = (0.5, 2.0)
START_BAND_M = 2.0
SNAP_M = 1.0

# ------------------------------------------------------------------------------------------------ builder choices
COL_EDGE = 2.0                     # column grid nodes at least this far inside the outline
WALL_EDGE = 1.0
WALL_CLEAR = 0.5                   # from columns and other walls
BOX_EDGE = 0.5
BOX_COLUMN_CLEAR = 1.0
BOX_CLEAR = 0.5                    # from walls and other boxes
PROP_EDGE = 0.30                   # prop centre inside the outline by at least this
PROP_OBSTACLE_CLEAR = 0.10         # prop 8-gon from walls and boxes
PLACE_TRIES = 50
MAX_ATTEMPTS = 50
TOL = 1e-6                         # metres, ray bookkeeping
ZERO_LEN = 1e-9                    # metres: a crossing shorter than this (a ray through a cell corner) is no crossing
HIT_TOL = 1e-10                    # metres: hit cell = first crossed cell the ray leaves past range + this

UNKNOWN, FREE, OCC = 0, 1, 2       # OnlineMap.state codes (ordered: a cell only moves up)


# ------------------------------------------------------------------------------------------------ storeys
@dataclass(eq=False)
class Storey:
    """One storey in plan metres. obstacles = walls, then props (8-gons), then boxes (meta has the counts)."""

    outline: np.ndarray
    columns: list
    column_ids: list
    obstacles: list
    start: np.ndarray
    level: str
    seed: int
    meta: dict = field(default_factory=dict)
    _grid_cache: tuple | None = field(default=None, repr=False)


def _rect(x0, y0, x1, y1) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def prop_polygon(xy, r: float = PROP_DIAM / 2.0) -> np.ndarray:
    """Regular 8-gon of circumradius r (diameter 2 r across its vertices) centred at xy."""
    a = np.pi / 8.0 + np.arange(8) * np.pi / 4.0
    return np.asarray(xy, float)[None, :2] + r * np.stack([np.cos(a), np.sin(a)], 1)


def _rect_bounds(polys) -> np.ndarray:
    """(K, 4) x0, y0, x1, y1 of axis-aligned rectangles."""
    if not polys:
        return np.zeros((0, 4))
    P = np.asarray(polys, float)
    return np.concatenate([P.min(1), P.max(1)], 1)


def _point_rect_dist(xy: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(N, K) Euclidean distances from points (N, 2) to axis-aligned rectangles B (K, 4); 0 inside."""
    if len(B) == 0:
        return np.full((len(xy), 0), np.inf)
    dx = np.maximum(np.maximum(B[None, :, 0] - xy[:, None, 0], xy[:, None, 0] - B[None, :, 2]), 0.0)
    dy = np.maximum(np.maximum(B[None, :, 1] - xy[:, None, 1], xy[:, None, 1] - B[None, :, 3]), 0.0)
    return np.hypot(dx, dy)


def _rect_rect_dist(a, B: np.ndarray) -> np.ndarray:
    """Distances from rectangle a (4,) to rectangles B (K, 4)."""
    if len(B) == 0:
        return np.zeros(0) + np.inf
    dx = np.maximum(np.maximum(B[:, 0] - a[2], a[0] - B[:, 2]), 0.0)
    dy = np.maximum(np.maximum(B[:, 1] - a[3], a[1] - B[:, 3]), 0.0)
    return np.hypot(dx, dy)


def _layout(rng: np.random.Generator):
    """Outline, columns, walls, corridors and boxes; None when fewer than N_BOXES[0] boxes fit."""
    w, h = rng.uniform(*OUTLINE_W), rng.uniform(*OUTLINE_H)
    outline = _rect(0.0, 0.0, w, h)
    sx, sy = rng.uniform(*COL_SPACING, size=2)
    nx, ny = int((w - 2 * COL_EDGE) // sx) + 1, int((h - 2 * COL_EDGE) // sy) + 1
    x0, y0 = (w - (nx - 1) * sx) / 2.0, (h - (ny - 1) * sy) / 2.0
    gy, gx = np.meshgrid(y0 + np.arange(ny) * sy, x0 + np.arange(nx) * sx, indexing="ij")
    centres = np.stack([gx.ravel(), gy.ravel()], 1) + rng.uniform(-COL_JITTER, COL_JITTER, size=(nx * ny, 2))
    sides = rng.uniform(*COL_SIDE, size=nx * ny)
    columns = [_rect(cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2) for (cx, cy), s in zip(centres, sides)]
    ids = [f"C{i:03d}" for i in range(len(columns))]
    CB = _rect_bounds(columns)

    walls = []
    for _ in range(int(rng.integers(N_WALLS[0], N_WALLS[1] + 1))):
        for _t in range(PLACE_TRIES):
            L = rng.uniform(*WALL_L)
            horiz = bool(rng.integers(2))
            a, b = (L, WALL_T) if horiz else (WALL_T, L)
            cx = rng.uniform(WALL_EDGE + a / 2, w - WALL_EDGE - a / 2)
            cy = rng.uniform(WALL_EDGE + b / 2, h - WALL_EDGE - b / 2)
            r = np.array([cx - a / 2, cy - b / 2, cx + a / 2, cy + b / 2])
            far = (_rect_rect_dist(r, CB) >= WALL_CLEAR).all()
            if far and (_rect_rect_dist(r, _rect_bounds(walls)) >= WALL_CLEAR).all():
                walls.append(_rect(*r))
                break

    corridors = []
    for _ in range(int(rng.integers(N_CORRIDORS[0], N_CORRIDORS[1] + 1))):
        horiz = bool(rng.integers(2))
        half = CORRIDOR_W / 2.0
        if horiz:
            c = rng.uniform(half + 1.0, h - half - 1.0)
            corridors.append(_rect(0.0, c - half, w, c + half))
        else:
            c = rng.uniform(half + 1.0, w - half - 1.0)
            corridors.append(_rect(c - half, 0.0, c + half, h))
    KB = _rect_bounds(corridors)

    boxes = []
    WB = _rect_bounds(walls)
    for _ in range(int(rng.integers(N_BOXES[0], N_BOXES[1] + 1))):
        for _t in range(PLACE_TRIES):
            a, b = rng.uniform(*BOX_SIDE, size=2)
            cx = rng.uniform(BOX_EDGE + a / 2, w - BOX_EDGE - a / 2)
            cy = rng.uniform(BOX_EDGE + b / 2, h - BOX_EDGE - b / 2)
            r = np.array([cx - a / 2, cy - b / 2, cx + a / 2, cy + b / 2])
            if ((_rect_rect_dist(r, CB) >= BOX_COLUMN_CLEAR).all() and (_rect_rect_dist(r, WB) >= BOX_CLEAR).all()
                    and (_rect_rect_dist(r, _rect_bounds(boxes)) >= BOX_CLEAR).all()
                    and (_rect_rect_dist(r, KB) > 0.0).all()):
                boxes.append(_rect(*r))
                break
    if len(boxes) < N_BOXES[0]:
        return None
    return dict(outline=outline, w=w, h=h, columns=columns, ids=ids, column_spacing=(float(sx), float(sy)),
                walls=walls, corridors=corridors, boxes=boxes)


def _props(rng: np.random.Generator, lay: dict, level: str):
    """Jittered prop lattice of the level; returns (centres (P, 2), spacing (2,), lattice origin (2,))."""
    lo, hi = PROP_SPACING[level]
    sp = rng.uniform(lo, hi, size=2)
    org = rng.uniform(0.0, 1.0, size=2) * sp
    w, h = lay["w"], lay["h"]
    gy, gx = np.meshgrid(org[1] + np.arange(int(h // sp[1]) + 2) * sp[1],
                         org[0] + np.arange(int(w // sp[0]) + 2) * sp[0], indexing="ij")
    xy = np.stack([gx.ravel(), gy.ravel()], 1)
    xy = xy + rng.uniform(-PROP_JITTER, PROP_JITTER, size=xy.shape)
    r = PROP_DIAM / 2.0
    keep = ((xy[:, 0] >= PROP_EDGE) & (xy[:, 0] <= w - PROP_EDGE) & (xy[:, 1] >= PROP_EDGE)
            & (xy[:, 1] <= h - PROP_EDGE))
    keep &= (_point_rect_dist(xy, _rect_bounds(lay["columns"])) >= PROP_COLUMN_CLEAR + r).all(1)
    keep &= (_point_rect_dist(xy, _rect_bounds(lay["walls"] + lay["boxes"])) >= PROP_OBSTACLE_CLEAR + r).all(1)
    keep &= (_point_rect_dist(xy, _rect_bounds(lay["corridors"])) > r + TOL).all(1)
    return xy[keep], sp, org


def _components(grid):
    """(labels over node ids, sizes) of the plan-free graph (robot.py's 8-connected graph)."""
    from scipy.sparse.csgraph import connected_components
    G, _node = grid.free_graph()
    if G.shape[0] == 0:
        return np.zeros(0, int), np.zeros(0, int)
    _n, lab = connected_components(G, directed=False)
    return lab, np.bincount(lab)


def _in_largest_component(grid, xy) -> bool:
    lab, sizes = _components(grid)
    if len(sizes) == 0:
        return False
    _G, node = grid.free_graph()
    r, c = grid.world_to_cell(np.asarray(xy, float))
    if not grid.in_bounds((r, c)) or node[r, c] < 0:
        return False
    return bool(lab[node[r, c]] == int(np.argmax(sizes)))


def draw_start(grid, outline, rng: np.random.Generator, band_m: float = START_BAND_M,
               snap_m: float = SNAP_M) -> np.ndarray | None:
    """Draw one start uniformly in the band_m strip inside the outline and snap it (snap_free, snap_m). None (the
    storey is invalid) when nothing is free within snap_m, the snapped start leaves the band, or it lies outside the
    largest connected plan-free region."""
    import shapely
    P = shapely.Polygon(np.asarray(outline, float))
    ext = P.exterior
    lo, hi = np.asarray(outline, float).min(0), np.asarray(outline, float).max(0)
    pt = None
    for _ in range(64):
        cand = rng.uniform(lo, hi, size=(256, 2))
        pts = shapely.points(cand)
        ok = shapely.contains(P, pts) & (shapely.distance(ext, pts) <= band_m)
        if ok.any():
            pt = cand[int(np.argmax(ok))]
            break
    if pt is None:
        return None
    s = snap_free(grid, pt, snap_m)
    if s is None:
        return None
    sp = shapely.Point(s)
    if not (P.contains(sp) and ext.distance(sp) <= band_m + 1e-12):
        return None
    if not _in_largest_component(grid, s):
        return None
    return np.asarray(s, float)


def make_storey(seed: int, level: str) -> Storey:
    """Procedural storey of the plan's Global Constraints (see the module docstring for the builder's choices)."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be >= 0")
    li = LEVELS.index(level)
    for attempt in range(MAX_ATTEMPTS):
        lay = _layout(np.random.default_rng([seed, attempt, 0]))
        if lay is None:
            continue
        pxy, sp, org = _props(np.random.default_rng([seed, attempt, 1 + li]), lay, level)
        props = [prop_polygon(p) for p in pxy]
        obstacles = list(lay["walls"]) + props + list(lay["boxes"])
        grid = grid_of(lay["columns"] + obstacles, lay["outline"])
        start = draw_start(grid, lay["outline"], np.random.default_rng([seed, attempt, 9]))
        if start is None:
            continue
        lab, sizes = _components(grid)
        inside = (lay["w"] * lay["h"]) / (RES * RES)
        meta = dict(attempt=attempt, n_walls=len(lay["walls"]), n_props=len(props), n_boxes=len(lay["boxes"]),
                    props_xy=pxy, prop_spacing=(float(sp[0]), float(sp[1])),
                    prop_origin=(float(org[0]), float(org[1])),
                    column_spacing=lay["column_spacing"], corridors=list(lay["corridors"]),
                    free_share=float(grid.plan_free.sum() / inside),
                    largest_share=float(sizes.max() / max(sizes.sum(), 1)) if len(sizes) else 0.0)
        st = Storey(outline=lay["outline"], columns=list(lay["columns"]), column_ids=list(lay["ids"]),
                    obstacles=obstacles, start=start, level=level, seed=seed, meta=meta)
        st._grid_cache = (_geom_key(st), grid)
        return st
    raise RuntimeError(f"no valid storey for seed {seed} level {level} in {MAX_ATTEMPTS} attempts")


def _hash_arrays(h, arrays) -> None:
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a, float))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())


def _geom_key(st: Storey) -> str:
    h = hashlib.sha256()
    _hash_arrays(h, [st.outline])
    h.update(b"|columns|")
    _hash_arrays(h, st.columns)
    h.update(b"|obstacles|")
    _hash_arrays(h, st.obstacles)
    return h.hexdigest()


def storey_fingerprint(st: Storey) -> str:
    """sha256 of the storey's geometry, ids, start, level and seed (equal storeys, equal fingerprints)."""
    h = hashlib.sha256(_geom_key(st).encode())
    h.update(("|".join(st.column_ids) + f"|{st.level}|{st.seed}|").encode())
    _hash_arrays(h, [st.start])
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ grids
def grid_of(obstacles, outline):
    """robot.OccupancyGrid of the plan's world values (0.10 m, pad 0.5, radius 0.25, margin 0.05)."""
    return robot.OccupancyGrid(list(obstacles), np.asarray(outline, float), res=RES, pad=PAD, radius=RADIUS,
                               margin=MARGIN)


def true_grid(st: Storey):
    """True occupancy (columns and every obstacle). Cached on the storey while its geometry is unchanged; treat the
    returned grid as read-only."""
    key = _geom_key(st)
    if st._grid_cache is not None and st._grid_cache[0] == key:
        return st._grid_cache[1]
    g = grid_of(list(st.columns) + list(st.obstacles), st.outline)
    st._grid_cache = (key, g)
    return g


def bim_prior(st: Storey) -> np.ndarray:
    """Cells known from BIM before flight (outside the outline or in a column), on true_grid's geometry."""
    return grid_of(list(st.columns), st.outline).occ.copy()


def grid_from_mask(template, occ):
    """OccupancyGrid with template's geometry and the given occupancy (no polygons): dist and plan_free as robot.py
    L224-226, lazy graph reset. With no occupied cell, dist is a bound larger than any in-grid distance."""
    from scipy.ndimage import distance_transform_edt
    occ = np.asarray(occ, bool)
    if occ.shape != tuple(template.shape):
        raise ValueError(f"mask shape {occ.shape} != grid shape {tuple(template.shape)}")
    g = object.__new__(robot.OccupancyGrid)
    g.res, g.radius, g.margin, g.thr = template.res, template.radius, template.margin, template.thr
    g.origin = np.array(template.origin, float)
    g.shape = (int(template.shape[0]), int(template.shape[1]))
    g.occ = occ.copy()
    if g.occ.any():
        edt = distance_transform_edt(~g.occ)
        g.dist = edt * g.res - g.res / 2.0
    else:
        g.dist = np.full(g.shape, (g.shape[0] + g.shape[1]) * g.res)
    g.plan_free = g.dist > g.thr
    g._graph = None
    g._node = None
    return g


# ------------------------------------------------------------------------------------------------ sensor
def beam_angles(n_beams: int = N_BEAMS) -> np.ndarray:
    """Beam k points at k * 360 / n_beams degrees, counter-clockwise from +x."""
    return np.arange(int(n_beams)) * (2.0 * np.pi / int(n_beams))


def _walk(grid, xy, angles, limit, alive):
    """Vectorised Amanatides-Woo traversal of every beam from xy. Yields (beam ids, rows, cols, t_in, t_out) in
    metres for the beams still alive; the caller may clear alive[...] between yields. A beam stops once it enters a
    cell at t_in >= limit[beam]. Off-grid cells are yielded too (the caller decides)."""
    res = float(grid.res)
    u = (float(xy[0]) - grid.origin[0]) / res
    v = (float(xy[1]) - grid.origin[1]) / res
    dx, dy = np.cos(angles), np.sin(angles)
    n = len(angles)
    c = np.full(n, math.floor(u), np.int64)
    r = np.full(n, math.floor(v), np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        tdx = np.where(dx != 0, 1.0 / np.abs(dx), np.inf)
        tdy = np.where(dy != 0, 1.0 / np.abs(dy), np.inf)
        tx = np.where(dx > 0, (c + 1 - u) / dx, np.where(dx < 0, (c - u) / dx, np.inf))
        ty = np.where(dy > 0, (r + 1 - v) / dy, np.where(dy < 0, (r - v) / dy, np.inf))
    sc = np.where(dx > 0, 1, -1)
    sr = np.where(dy > 0, 1, -1)
    t_in = np.zeros(n)
    lim = np.asarray(limit, float) / res
    alive &= lim > 0
    while True:
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            return
        yield idx, r[idx], c[idx], t_in[idx] * res, np.minimum(tx[idx], ty[idx]) * res
        idx = idx[alive[idx]]
        if idx.size == 0:
            return
        step_x = tx[idx] < ty[idx]
        ix, iy = idx[step_x], idx[~step_x]
        c[ix] += sc[ix]
        t_in[ix] = tx[ix]
        tx[ix] += tdx[ix]
        r[iy] += sr[iy]
        t_in[iy] = ty[iy]
        ty[iy] += tdy[iy]
        alive[idx[t_in[idx] >= lim[idx]]] = False


def _in_grid(grid, r, c):
    return (r >= 0) & (c >= 0) & (r < grid.shape[0]) & (c < grid.shape[1])


def scan(true, xy, n_beams: int = N_BEAMS, max_range: float = MAX_RANGE) -> np.ndarray:
    """Ranges (n_beams,) in m on the un-inflated occupancy: distance to the first occupied or off-grid cell along
    each beam, max_range when none is entered before it (0 when xy's own cell is occupied)."""
    ang = beam_angles(n_beams)
    out = np.full(len(ang), float(max_range))
    alive = np.ones(len(ang), bool)
    for idx, r, c, t_in, t_out in _walk(true, xy, ang, np.full(len(ang), float(max_range)), alive):
        inb = _in_grid(true, r, c)
        hit = ~inb
        hit[inb] = true.occ[r[inb], c[inb]] & (t_out[inb] - t_in[inb] >= ZERO_LEN)
        if hit.any():
            out[idx[hit]] = np.minimum(t_in[hit], max_range)
            alive[idx[hit]] = False
    return out


# ------------------------------------------------------------------------------------------------ online map
class OnlineMap:
    """Occupancy map built from scans on a template grid's geometry. state: UNKNOWN, FREE or OCC per cell.

    prior_occ (optional bool mask) is known occupied before flight (for instance bim_prior). known_frac counts the
    cells outside the prior. grid() is an OccupancyGrid where unknown counts as free and occupied never does; it is
    cached until a new occupied cell appears (treat it as read-only)."""

    def __init__(self, template, prior_occ=None, max_range: float = MAX_RANGE):
        self.template = template
        self.max_range = float(max_range)
        self.state = np.zeros(tuple(template.shape), np.uint8)
        self.prior = np.zeros(self.state.shape, bool) if prior_occ is None else np.asarray(prior_occ, bool).copy()
        if self.prior.shape != self.state.shape:
            raise ValueError("prior_occ shape differs from the template grid")
        self.state[self.prior] = OCC
        self._grid = None

    def update(self, xy, ranges, max_range: float | None = None) -> int:
        """Apply one scan taken at xy (beam k at k * 360 / len(ranges) degrees). Returns the number of cells whose
        state changed."""
        mr = self.max_range if max_range is None else float(max_range)
        rng = np.clip(np.asarray(ranges, float), 0.0, mr)
        ang = beam_angles(len(rng))
        hitb = rng < mr - TOL
        limit = np.where(hitb, rng + TOL, rng)
        alive = np.ones(len(ang), bool)
        fr, fc, orr, occ_c = [], [], [], []
        for idx, r, c, t_in, t_out in _walk(self.template, xy, ang, limit, alive):
            inb = _in_grid(self.template, r, c)
            if not inb.all():
                alive[idx[~inb]] = False
                idx, r, c, t_in, t_out = idx[inb], r[inb], c[inb], t_in[inb], t_out[inb]
            crossed = t_out - t_in >= ZERO_LEN
            is_hit = hitb[idx] & crossed & (t_out > rng[idx] + HIT_TOL)
            if is_hit.any():
                orr.append(r[is_hit])
                occ_c.append(c[is_hit])
                alive[idx[is_hit]] = False
            free = crossed & ~is_hit
            fr.append(r[free])
            fc.append(c[free])
        before = self.state.copy()
        if fr:
            R, C = np.concatenate(fr), np.concatenate(fc)
            self.state[R, C] = np.maximum(self.state[R, C], FREE)
        if orr:
            R, C = np.concatenate(orr), np.concatenate(occ_c)
            self.state[R, C] = OCC
        changed = self.state != before
        if (changed & (self.state == OCC)).any():
            self._grid = None
        return int(changed.sum())

    def grid(self):
        if self._grid is None:
            self._grid = grid_from_mask(self.template, self.state == OCC)
        return self._grid

    def known_frac(self) -> float:
        den = int((~self.prior).sum())
        if den == 0:
            return 0.0
        return float(((self.state != UNKNOWN) & ~self.prior).sum() / den)


# ------------------------------------------------------------------------------------------------ views
def column_centre(poly) -> np.ndarray:
    """Area centroid of a simple polygon (vertex mean when its area is zero)."""
    P = np.asarray(poly, float)[:, :2]
    x, y = P[:, 0], P[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = cr.sum() / 2.0
    if abs(a) < 1e-12:
        return P.mean(0)
    return np.array([((x + x1) * cr).sum() / (6 * a), ((y + y1) * cr).sum() / (6 * a)])


@functools.lru_cache(maxsize=8192)
def _poly_cells_cached(ox, oy, res, rows, cols, data, n):
    import shapely
    poly = np.frombuffer(data, float).reshape(n, 2)
    o = np.array([ox, oy])
    c0, r0 = np.floor((poly.min(0) - o) / res).astype(int) - 1
    c1, r1 = np.floor((poly.max(0) - o) / res).astype(int) + 2
    r0, c0, r1, c1 = max(r0, 0), max(c0, 0), min(r1, rows), min(c1, cols)
    if r0 >= r1 or c0 >= c1:
        return frozenset()
    X0, Y0 = np.meshgrid(ox + np.arange(c0, c1) * res, oy + np.arange(r0, r1) * res)
    boxes = shapely.box(X0.ravel(), Y0.ravel(), X0.ravel() + res, Y0.ravel() + res)
    P = shapely.make_valid(shapely.Polygon(poly))
    hit = (shapely.intersects(boxes, P) & ~shapely.touches(boxes, P)).reshape(X0.shape)
    rr, cc = np.nonzero(hit)
    return frozenset(zip((rr + r0).tolist(), (cc + c0).tolist()))


def _poly_cells(grid, poly) -> frozenset:
    """Cells a polygon overlaps by robot.py's rasterisation rule (intersects and not merely touches)."""
    P = np.ascontiguousarray(np.asarray(poly, float)[:, :2])
    return _poly_cells_cached(float(grid.origin[0]), float(grid.origin[1]), float(grid.res), int(grid.shape[0]),
                              int(grid.shape[1]), P.tobytes(), len(P))


def _segment_cells(grid, p, q):
    """Cells crossed by the segment p -> q in order (scalar Amanatides-Woo), p's cell first: (row, col, crossed)
    with crossed False for a crossing shorter than ZERO_LEN (the segment only touches the cell's corner)."""
    res = float(grid.res)
    u0, v0 = (float(p[0]) - grid.origin[0]) / res, (float(p[1]) - grid.origin[1]) / res
    u1, v1 = (float(q[0]) - grid.origin[0]) / res, (float(q[1]) - grid.origin[1]) / res
    c, r = math.floor(u0), math.floor(v0)
    du, dv = u1 - u0, v1 - v0
    L = math.hypot(du, dv)
    if L == 0.0:
        yield r, c, True
        return
    dx, dy = du / L, dv / L
    sc, sr = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    tdx = abs(1.0 / dx) if dx != 0 else math.inf
    tdy = abs(1.0 / dy) if dy != 0 else math.inf
    tx = ((c + 1 - u0) / dx if dx > 0 else (c - u0) / dx) if dx != 0 else math.inf
    ty = ((r + 1 - v0) / dy if dy > 0 else (r - v0) / dy) if dy != 0 else math.inf
    t = 0.0
    while True:
        t_out = min(tx, ty)
        yield r, c, (t_out - t) * res >= ZERO_LEN
        if tx < ty:
            t, c, tx = tx, c + sc, tx + tdx
        else:
            t, r, ty = ty, r + sr, ty + tdy
        if t > L:
            return


def line_of_sight(true, p, column_poly) -> bool:
    """True when the segment from p to the column's centre crosses no occupied cell of `true` before it reaches a
    cell of that column (corner touches, crossings under ZERO_LEN, do not count, as for the range sensor)."""
    poly = np.asarray(column_poly, float)
    own = _poly_cells(true, poly)
    R, C = true.shape
    for r, c, crossed in _segment_cells(true, p, column_centre(poly)):
        if not (0 <= r < R and 0 <= c < C):
            return False
        if crossed and true.occ[r, c]:
            return (r, c) in own
    return True


def valid_view(true, p, column_poly, earlier) -> bool:
    """Plan view rule: p is VIEW_MIN_M to VIEW_MAX_M from the column centre with a clear line of sight on `true`;
    fewer than MAX_VIEWS earlier views; p at least VIEW_SEP_M and VIEW_SEP_DEG of bearing (seen from the column
    centre) from each earlier view."""
    p = np.asarray(p, float)[:2]
    earlier = [np.asarray(e, float)[:2] for e in earlier]
    if len(earlier) >= MAX_VIEWS:
        return False
    cen = column_centre(column_poly)
    d = float(np.hypot(*(p - cen)))
    if not (VIEW_MIN_M <= d <= VIEW_MAX_M):
        return False
    b = math.atan2(p[1] - cen[1], p[0] - cen[0])
    for e in earlier:
        if float(np.hypot(*(p - e))) < VIEW_SEP_M:
            return False
        be = math.atan2(e[1] - cen[1], e[0] - cen[0])
        if abs(math.degrees(robot.wrap(b - be))) < VIEW_SEP_DEG:
            return False
    return line_of_sight(true, p, column_poly)


# ------------------------------------------------------------------------------------------------ snapping
def snap_free(grid, xy, max_m: float = SNAP_M) -> np.ndarray | None:
    """xy when plannable on grid; otherwise the centre of the nearest plan-free cell within max_m; None when there
    is none (robot.OccupancyGrid.snap_to_free)."""
    out = grid.snap_to_free(np.asarray(xy, float)[:2], float(max_m))
    return None if out is None else np.asarray(out, float)
