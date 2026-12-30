"""Triangle meshes of the construction parts for the draw stages of the Isaac Sim tool, with the browser simulator's
normals and uv: the ports of app.js boxData and plateData (478-544), of the three.js unit cylinder that app.js draws
bars and prop tubes with (CylinderGeometry(0.5, 0.5, 1, 8, 1), 471, 653 and 667-668) and of the instanced parts' uv
(materials.js boxUvInstanced, 290-316), both files in scripts/cmp728/sim3d/web (frozen).

A Mesh holds non-indexed triangles in the scene's axes (z up, metres): points and normals float32 (3T, 3) and st
float32 (3T, 2), a row per corner of each triangle, as USD's faceVarying values take them (face counts 3, indices 0 to
3T - 1). Each triangle turns counter-clockwise seen from the side its normals face. three.js (x, y, z) is the scene's
(x, z, -y) (app.js:4-5), a quarter turn about x that keeps the windings; app.js computes in doubles and three.js keeps
float32, as a Mesh does.

box_mesh is boxData's box: the faces +u, -u, +v, -v, top and bottom, two triangles each, flat normals and uv in metres
projected along the dominant world axis of the face normal, by the rule of the merged meshes (boxData) or of the
instanced parts (boxUvInstanced). The instanced soldiers, clamps, ties and prop plates are three.js's BoxGeometry(1, 1,
1) scaled (sx, sz, sy) and turned by yaw (app.js:649, 669-670), the same box. bar_mesh is the unit cylinder scaled
(diameter, length, diameter) and never turned (app.js:653), with the side uv (arc length, z) and the cap uv by the box
rule, as boxUvInstanced gives them. plate_mesh is plateData's plate; its caps are triangulated here by ear clipping
after each hole is joined to the ring by a bridge (David Eberly's method), and any correct triangulation gives the same
caps. merge joins meshes.

Python's math.cos and math.sin can differ from V8's Math.cos and Math.sin by an ulp (on the project's Windows build,
math.sin(pi / 4) is an ulp above Math.sin(Math.PI / 4)). The float32 points absorb that, but at a yaw of exactly 45
degrees the merged rule's choice between the x and y planes on two faces of a box may then differ from the browser's.
The module needs numpy, the standard library and jsnum.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

import jsnum

UV_RULES = ("merged", "instanced")             # box_mesh's uv rules: app.js boxData, materials.js boxUvInstanced
_PLANES = ((1, 2), (0, 2), (0, 1))             # a face's uv along x, y or z: its points' (y, z), (x, z) or (x, y)


class Mesh(NamedTuple):
    """Non-indexed triangles in the scene's axes: points and normals float32 (3T, 3) and st float32 (3T, 2) in metres,
    one row per corner of each triangle, all faceVarying (face counts 3, indices 0 to 3T - 1)."""
    points: np.ndarray
    normals: np.ndarray
    st: np.ndarray


def _mesh(points, normals, st) -> Mesh:
    """A Mesh of rows given as doubles, stored as float32 (a Float32Array's rounding)."""
    return Mesh(np.asarray(points, np.float64).reshape(-1, 3).astype(np.float32),
                np.asarray(normals, np.float64).reshape(-1, 3).astype(np.float32),
                np.asarray(st, np.float64).reshape(-1, 2).astype(np.float32))


def merge(meshes) -> Mesh:
    """The triangles of the meshes in one Mesh, in the order given; an empty Mesh for none."""
    meshes = list(meshes)
    joined = []
    for field, width in zip(Mesh._fields, (3, 3, 2)):
        rows = [np.empty((0, width), np.float32)] + [getattr(m, field) for m in meshes]
        joined.append(np.concatenate(rows).astype(np.float32, copy=False))
    return Mesh(*joined)


# ------------------------------------------------------------------------------------------- boxes

def box_mesh(cx, cy, cz, sx, sy, sz, yaw, uv) -> Mesh:
    """app.js boxData (478-500): the box of centre (cx, cy, cz) and full sizes sx along u = (cos yaw, sin yaw), sy
    across it and sz up, as 12 triangles: the faces +u, -u, +v, -v, top and bottom, each the corners 0, 1, 2 and 0, 2,
    3 of its quad, with the face's normal at every corner. uv "merged" (boxData, 493-494) gives each face its points'
    world (y, z), (x, z) or (x, y) by the largest component of its normal, a tie going to the later axis; uv
    "instanced" (boxUvInstanced, 298-299) compares float32 values, as the shader does, and gives a tie to x, then to z
    (three.js's up), then to y. ValueError for another uv."""
    if uv not in UV_RULES:
        raise ValueError(f"uv {uv!r}: expected one of {UV_RULES}")
    c, s = math.cos(yaw), math.sin(yaw)
    hx, hy, hz = sx / 2, sy / 2, sz / 2

    def corner(lx, ly, lz):                    # boxData's P: the box frame to the scene
        return cx + lx * c - ly * s, cy + lx * s + ly * c, cz + lz

    faces = (((hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz), (c, s, 0.0)),
             ((-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-c, -s, 0.0)),
             ((hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz), (-s, c, 0.0)),
             ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz), (s, -c, 0.0)),
             ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz), (0.0, 0.0, 1.0)),
             ((-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz), (0.0, 0.0, -1.0)))
    points, normals, st = [], [], []
    for *quad, normal in faces:
        q = [corner(*p) for p in quad]
        a, b = _PLANES[_uv_axis(normal, uv)]
        for i in (0, 1, 2, 0, 2, 3):
            points.append(q[i])
            normals.append(normal)
            st.append((q[i][a], q[i][b]))
    return _mesh(points, normals, st)


def _uv_axis(normal, uv) -> int:
    """The axis (0 x, 1 y, 2 z) along which a face with this normal is projected for its uv. "merged" is boxData's
    rule on the doubles (app.js:493): the largest |component|, a tie going to the later axis. "instanced" is
    boxUvInstanced's (materials.js:298-299) on float32 values, the shader's, in three.js's axes (x, up, -y): x when
    |x| is the largest or tied, else z (up) when |z| >= |y|, else y."""
    if uv == "merged":
        ax, ay, az = (abs(float(v)) for v in normal)
        return (0 if ax > az else 2) if ax > ay else (1 if ay > az else 2)
    ax, ay, az = (abs(np.float32(v)) for v in normal)
    if ax >= ay and ax >= az:
        return 0
    return 2 if az >= ay else 1


# ------------------------------------------------------------------------------------------- bars

def _unit_bar() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """three.js CylinderGeometry(0.5, 0.5, 1, 8, 1), app.js's unitBar (471), as three.module.js 0.170.0 builds it, in
    three.js's axes (y up): position, normal and uv float32 (52 rows) and the index (96 entries). The side is two rows
    of 9 vertices, the top row first, at theta = u 2 pi for u = x / 8 (theta 0 and 2 pi both at three.js's +z), with
    two triangles per segment; then the top and the bottom cap, each 8 centre vertices and a ring of 9, one triangle
    per segment."""
    positions, normals, uvs, index = [], [], [], []
    for v in (0, 1):                           # the side: radius 0.5, height 1, slope 0
        for x in range(9):
            u = x / 8
            theta = u * (math.pi * 2)
            sin, cos = math.sin(theta), math.cos(theta)
            positions.append((0.5 * sin, -v * 1 + 0.5, 0.5 * cos))
            scale = 1 / math.sqrt(sin * sin + 0 * 0 + cos * cos)     # Vector3.normalize of (sin, slope, cos)
            normals.append((sin * scale, 0 * scale, cos * scale))
            uvs.append((u, 1 - v))
    for x in range(8):
        a, b, c, d = x, 9 + x, 10 + x, x + 1
        index += [a, b, d, b, c, d]
    for sign in (1, -1):                       # the top cap, then the bottom one
        centre = len(positions)
        for _ in range(8):
            positions.append((0.0, 0.5 * sign, 0.0))
            normals.append((0.0, sign, 0.0))
            uvs.append((0.5, 0.5))
        rim = len(positions)
        for x in range(9):
            theta = x / 8 * (math.pi * 2)
            cos, sin = math.cos(theta), math.sin(theta)
            positions.append((0.5 * sin, 0.5 * sign, 0.5 * cos))
            normals.append((0.0, sign, 0.0))
            uvs.append((cos * 0.5 + 0.5, sin * 0.5 * sign + 0.5))
        for x in range(8):
            i = rim + x
            index += [i, i + 1, centre + x] if sign > 0 else [i + 1, i, centre + x]
    return (np.array(positions, np.float32), np.array(normals, np.float32), np.array(uvs, np.float32),
            np.array(index))


_UNIT_BAR = _unit_bar()


def bar_mesh(x, y, z0, z1, diameter) -> Mesh:
    """A bar or a prop tube as app.js draws it (653, 667-668): the unit cylinder scaled (diameter, z1 - z0, diameter)
    in three.js's axes, moved to (x, y, (z0 + z1) / 2) and never turned, as 32 triangles in its index order. The
    normals stay the cylinder's, since an equal x and z scale keeps their directions. uv as boxUvInstanced with
    BOXUV_CYL gives it (materials.js:300-302): on the side (|normal y| < 0.5) the arc length u pi diameter round the
    bar and the height z; on the caps the box rule's world (x, y)."""
    position, normal, uv, index = _UNIT_BAR
    p = position[index].astype(np.float64)
    n = normal[index]
    u = uv[index, 0].astype(np.float64)
    zc, length = (z0 + z1) / 2, z1 - z0
    points = np.column_stack((x + diameter * p[:, 0], y - diameter * p[:, 2], zc + length * p[:, 1]))
    side = np.abs(n[:, 1]) < 0.5
    st = np.where(side[:, None], np.column_stack((u * math.pi * diameter, points[:, 2])), points[:, :2])
    return _mesh(points, np.column_stack((n[:, 0], -n[:, 2], n[:, 1])), st)


# ------------------------------------------------------------------------------------------- ceiling plates

def plate_mesh(ring, holes, z0, z1) -> Mesh:
    """app.js plateData (505-544): the plywood plate of the ring less its holes from z0 to z1, as parts.Plate holds
    them. A ring, a list or tuple of points (anything else reads as no points), is read as plateData's clean reads it:
    a point (Number(q && q[0]), Number(q && q[1])) with a coordinate that is not finite is dropped, and so is a point
    within 1e-9 of the one kept before it (Math.hypot) and a last point within 1e-9 of the first. Without 3 points in
    the ring, or unless z1 > z0, there are no triangles. The ring turns counter-clockwise and each hole of 3 points or
    more clockwise (ShapeUtils.isClockWise). Each cap triangle whose doubled area is 1e-12 or more turns
    counter-clockwise seen from above and is written at z1 with the normal +z, then at z0 with -z, uv (x, y). Then
    each edge a -> b of the ring and of each hole gets a vertical strip, two triangles with the normal (dy, -dx) /
    length, which points away from the plywood, and uv (the length along its ring from that ring's first point, z)."""
    outer = _clean(ring)
    if len(outer) < 3 or not z1 > z0:
        return _mesh((), (), ())
    if _area(outer) < 0:
        outer.reverse()
    inner = [hole for hole in map(_clean, holes if isinstance(holes, (list, tuple)) else ()) if len(hole) >= 3]
    for hole in inner:
        if not _area(hole) < 0:
            hole.reverse()
    every = outer + [p for hole in inner for p in hole]
    points, normals, st = [], [], []
    for i, j, k in _triangulate(outer, inner):
        a, b, c = every[i], every[j], every[k]
        area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area2) < 1e-12:
            continue
        if area2 < 0:                          # counter-clockwise seen from above
            b, c = c, b
        for q in (a, b, c):
            points.append((q[0], q[1], z1))
            normals.append((0.0, 0.0, 1.0))
            st.append(q)
        for q in (a, c, b):
            points.append((q[0], q[1], z0))
            normals.append((0.0, 0.0, -1.0))
            st.append(q)
    for loop in (outer, *inner):
        s = 0.0
        for i, a in enumerate(loop):
            b = loop[(i + 1) % len(loop)]
            length = _distance(a, b)
            normal = ((b[1] - a[1]) / length, -(b[0] - a[0]) / length, 0.0)       # away from the plywood
            quad = ((a, z0, s), (b, z0, s + length), (b, z1, s + length), (a, z1, s))
            for corner in (0, 1, 2, 0, 2, 3):
                q, z, t = quad[corner]
                points.append((q[0], q[1], z))
                normals.append(normal)
                st.append((t, z))
            s += length
    return _mesh(points, normals, st)


def _clean(ring) -> list[tuple[float, float]]:
    """plateData's clean (app.js:506-517): the points of the ring that are kept, as (x, y) doubles."""
    pts = []
    for q in ring if isinstance(ring, (list, tuple)) else ():
        x, y = _coordinate(q, 0), _coordinate(q, 1)
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if pts and jsnum.js_hypot(pts[-1][0] - x, pts[-1][1] - y) < 1e-9:
            continue
        pts.append((x, y))
    if len(pts) > 1 and _distance(pts[0], pts[-1]) < 1e-9:      # a closed ring: the repeat dropped
        pts.pop()
    return pts


def _coordinate(q, i) -> float:
    """Number(q && q[i]) (app.js:509): a falsy point reads as Number of itself (null as 0), a list or tuple as Number
    of its entry i (NaN past its end), and any other point as NaN."""
    if not jsnum.truthy(q):
        return jsnum.js_number(q)
    return jsnum.js_number(q[i]) if isinstance(q, (list, tuple)) and i < len(q) else math.nan


def _area(ring) -> float:
    """THREE.ShapeUtils.area: the signed area of the ring, positive counter-clockwise (isClockWise is area < 0)."""
    total = 0.0
    p = len(ring) - 1
    for q in range(len(ring)):
        total += ring[p][0] * ring[q][1] - ring[q][0] * ring[p][1]
        p = q
    return total * 0.5


def _distance(a, b) -> float:
    """three.js Vector2.distanceTo: Math.sqrt(dx * dx + dy * dy)."""
    dx, dy = a[0] - b[0], a[1] - b[1]
    return math.sqrt(dx * dx + dy * dy)


# ------------------------------------------------------------------------------------------- triangulation

def _triangulate(outer, holes) -> list[tuple[int, int, int]]:
    """Triangles that cover the counter-clockwise ring outer less the clockwise rings holes, lists of (x, y), as
    index triples into outer + the holes in order (THREE.ShapeUtils.triangulateShape's indices). The holes are joined
    to the ring one by one, the one reaching farthest in x first (ties in the order given), each at its vertex of
    largest x (the first such) by a bridge that the polygon walks out and back; ears are then clipped from the one
    polygon. A hole whose bridge finds no edge is left out."""
    xy = list(outer)
    poly = list(range(len(outer)))
    rings = []
    for hole in holes:
        rings.append(list(range(len(xy), len(xy) + len(hole))))
        xy.extend(hole)
    for ring in sorted(rings, key=lambda r: -max(xy[i][0] for i in r)):
        m = max(range(len(ring)), key=lambda k: xy[ring[k]][0])
        j = _bridge(xy, poly, ring[m])
        if j is None:
            continue
        hole = ring[m:] + ring[:m]
        poly[j + 1:j + 1] = hole + [hole[0], poly[j]]
    return _clip_ears(xy, poly)


def _bridge(xy, poly, m) -> int | None:
    """Eberly's bridge for the hole vertex m (largest x of its hole): the position in poly (the ring with the holes
    joined so far, counter-clockwise) of a vertex that m sees, or None when the ray from m towards +x meets no edge.
    The ray meets the nearest upward edge (the region lies to the left of every edge, so its boundary to the right of
    m runs upward); where it meets a vertex, m sees that vertex. Otherwise P, the end of that edge with the larger x,
    is taken unless a vertex in the triangle of m, the meeting point and P that faces m makes a smaller angle with the
    ray (the nearer one on a tie)."""
    mx, my = xy[m]
    n = len(poly)
    hit, best = None, math.inf
    for k in range(n):
        (ax, ay), (bx, by) = xy[poly[k]], xy[poly[(k + 1) % n]]
        if ay <= my <= by and ay < by:
            x = ax if my == ay else bx if my == by else ax + (my - ay) * (bx - ax) / (by - ay)
            if mx <= x < best:
                hit, best = k, x
    if hit is None:
        return None
    k1 = (hit + 1) % n
    (ax, ay), (bx, by) = xy[poly[hit]], xy[poly[k1]]
    if my in (ay, by):                         # the ray meets a vertex: the copy of it that faces m
        j = hit if my == ay else k1
        if not _locally_inside(xy, poly, j, (mx, my)):
            j = next((r for r in range(n) if xy[poly[r]] == xy[poly[j]] and _locally_inside(xy, poly, r, (mx, my))), j)
        return j
    j = hit if ax > bx else k1
    if best == mx:                             # the hole touches the edge
        return j
    px, py = xy[poly[j]]
    best_tan = abs(py - my) / (px - mx)
    for r in range(n):
        vx, vy = xy[poly[r]]
        if r == j or not mx < vx <= px or not _in_triangle((vx, vy), (mx, my), (best, my), (px, py)):
            continue
        tan = abs(vy - my) / (vx - mx)
        if (tan < best_tan or (tan == best_tan and vx < xy[poly[j]][0])) and _locally_inside(xy, poly, r, (mx, my)):
            j, best_tan = r, tan
    return j


def _clip_ears(xy, poly) -> list[tuple[int, int, int]]:
    """Ear clipping of the counter-clockwise polygon poly (indices into xy; a vertex comes twice where a bridge joins
    a hole): a vertex is an ear when it turns left and no vertex of the rest that turns right or goes straight lies in
    its triangle or on its sides. Copies of the triangle's own corners are passed over: their edges cannot enter the
    triangle without a vertex inside it. A whole round without an ear happens only when the ring is not simple; the
    first vertex that turns left (or the current one when none does) is then clipped all the same, so that the
    clipping ends. The triangles are index triples into xy, the last one the three vertices left."""
    n = len(poly)
    nxt = [(k + 1) % n for k in range(n)]
    prv = [(k - 1) % n for k in range(n)]

    def turn(k):
        return _cross(xy[poly[prv[k]]], xy[poly[k]], xy[poly[nxt[k]]])

    reflex = [turn(k) <= 0 for k in range(n)]

    def is_ear(k):
        a, b, c = xy[poly[prv[k]]], xy[poly[k]], xy[poly[nxt[k]]]
        r = nxt[nxt[k]]
        while r != prv[k]:
            v = xy[poly[r]]
            if reflex[r] and v != a and v != b and v != c and _in_triangle(v, a, b, c):
                return False
            r = nxt[r]
        return True

    def cut(k):                                # unlink k; returns the vertex after it
        p, q = prv[k], nxt[k]
        nxt[p], prv[q] = q, p
        reflex[p], reflex[q] = turn(p) <= 0, turn(q) <= 0
        return q

    triangles = []
    left, k, misses = n, 0, 0
    while left > 3:
        if misses == left:                     # a whole round without an ear: clip the first left turn, or k
            k = next((r for r in _ring_from(k, nxt) if not reflex[r]), k)
        elif reflex[k] or not is_ear(k):
            k, misses = nxt[k], misses + 1
            continue
        triangles.append((poly[prv[k]], poly[k], poly[nxt[k]]))
        k, left, misses = cut(k), left - 1, 0
    triangles.append((poly[prv[k]], poly[k], poly[nxt[k]]))
    return triangles


def _ring_from(k, nxt):
    """The positions of the linked ring from k on, once round."""
    r = k
    while True:
        yield r
        r = nxt[r]
        if r == k:
            return


def _cross(o, a, b) -> float:
    """The z of (a - o) x (b - o): positive when o, a, b turn counter-clockwise."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _in_triangle(p, a, b, c) -> bool:
    """Whether p lies in the triangle a, b, c or on its sides, for either winding."""
    d1, d2, d3 = _cross(a, b, p), _cross(b, c, p), _cross(c, a, p)
    return (d1 >= 0 and d2 >= 0 and d3 >= 0) or (d1 <= 0 and d2 <= 0 and d3 <= 0)


def _locally_inside(xy, poly, r, m) -> bool:
    """Whether the point m lies in the polygon's angle at position r of poly: left of both edges at a vertex that
    turns left (on them too), left of either edge at one that turns right or goes straight."""
    a, v, b = xy[poly[r - 1]], xy[poly[r]], xy[poly[(r + 1) % len(poly)]]
    if _cross(a, v, b) > 0:
        return _cross(a, v, m) >= 0 and _cross(v, b, m) >= 0
    return _cross(a, v, m) > 0 or _cross(v, b, m) > 0
