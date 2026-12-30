"""Mesh primitives of the realistic site content models: closed solids as non-indexed triangles (meshes.Mesh), built in
an item's own frame in float64 and taken into the world in float32.

Interface (M3 Task 7):
- box(sx, sy, sz) -> Mesh: the box of full sizes sx, sy, sz centred at the origin (12 triangles, flat normals).
- cylinder(radius, length, segments) -> Mesh: about the z axis from 0 to length, with its end caps.
- lathe(profile, segments) -> Mesh: the surface of revolution of the (r, z) pairs of profile about the z axis; closed
  when the profile starts and ends on the axis (r 0).
- tube(path, radius, segments) -> Mesh: a circle of radius swept along the (n, 3) path, with its end caps.
- ellipsoid(rx, ry, rz, segments) -> Mesh: the ellipsoid of half axes rx, ry, rz centred at the origin.
- rotation_x(a), rotation_y(a), rotation_z(a) -> (3, 3) array; moved(mesh, rotation, offset) -> Mesh (points and
  normals turned by rotation, points then moved by offset); join(meshes) -> Mesh (float64, in order).
- to_world(mesh, side, floor_top) -> Mesh: the item frame (u along side.yaw, v across, z up from floor_top) taken to
  the scene's axes at (side.x, side.y), points, normals and st float32.
Every mesh is float64 until to_world. Normals are unit; a smooth surface has its normal per corner, a flat face one
normal. st holds metres: a box face by the two axes other than its normal's dominant one, a cylinder or lathe band
by (arc length round its axis, height along it) or, where it faces up or down more than sideways, by (x, y), a tube by
(arc length round, length along the path) and its caps by their plane, an ellipsoid by (arc length round z at its
equator, height). No
triangle of zero area is written: a profile point on the axis closes its band with one triangle per segment. The
module reads and writes no file and imports numpy, meshes and jsnum.
"""
from __future__ import annotations

import math

import numpy as np

import jsnum
from meshes import Mesh


def _mesh(points, normals, st) -> Mesh:
    """A Mesh of rows in float64."""
    return Mesh(np.asarray(points, np.float64).reshape(-1, 3), np.asarray(normals, np.float64).reshape(-1, 3),
                np.asarray(st, np.float64).reshape(-1, 2))


def join(meshes) -> Mesh:
    """The triangles of the meshes in one float64 Mesh, in the order given (meshes.merge stores float32)."""
    meshes = list(meshes)
    return Mesh(*(np.concatenate([np.empty((0, w))] + [np.asarray(getattr(m, f), np.float64) for m in meshes])
                  for f, w in zip(Mesh._fields, (3, 3, 2))))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rotation_x(a: float) -> np.ndarray:
    c, s = jsnum.js_cos(a), jsnum.js_sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_y(a: float) -> np.ndarray:
    c, s = jsnum.js_cos(a), jsnum.js_sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotation_z(a: float) -> np.ndarray:
    c, s = jsnum.js_cos(a), jsnum.js_sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def moved(mesh: Mesh, rotation: np.ndarray, offset) -> Mesh:
    """mesh turned by rotation (points and normals) and its points moved by offset; float64."""
    r = np.asarray(rotation, np.float64)
    points = np.asarray(mesh.points, np.float64) @ r.T + np.asarray(offset, np.float64)
    return Mesh(points, _unit(np.asarray(mesh.normals, np.float64) @ r.T), np.asarray(mesh.st, np.float64))


def to_world(mesh: Mesh, side, floor_top: float) -> Mesh:
    """mesh from the item frame of side (u along side.yaw, v across it, z up) to the scene's axes: x = side.x +
    u cos yaw - v sin yaw, y = side.y + u sin yaw + v cos yaw, z = floor_top + z (js_cos and js_sin of the yaw, as
    clutter.frame_parts frames the parts); points, normals and st float32."""
    c, s = jsnum.js_cos(side.yaw), jsnum.js_sin(side.yaw)
    p = np.asarray(mesh.points, np.float64)
    n = np.asarray(mesh.normals, np.float64)
    points = np.stack([side.x + p[:, 0] * c - p[:, 1] * s, side.y + p[:, 0] * s + p[:, 1] * c, floor_top + p[:, 2]],
                      axis=1)
    normals = np.stack([n[:, 0] * c - n[:, 1] * s, n[:, 0] * s + n[:, 1] * c, n[:, 2]], axis=1)
    return Mesh(points.astype(np.float32), _unit(normals).astype(np.float32),
                np.asarray(mesh.st, np.float64).astype(np.float32))


# ------------------------------------------------------------------------------------------- solids

_BOX_FACES = (  # (normal, the two in-plane axes as (axis, sign) of the quad's corners 0..3)
    ((1, 0, 0), ((1, -1), (2, -1)), ((1, 1), (2, -1)), ((1, 1), (2, 1)), ((1, -1), (2, 1))),
    ((-1, 0, 0), ((1, 1), (2, -1)), ((1, -1), (2, -1)), ((1, -1), (2, 1)), ((1, 1), (2, 1))),
    ((0, 1, 0), ((0, 1), (2, -1)), ((0, -1), (2, -1)), ((0, -1), (2, 1)), ((0, 1), (2, 1))),
    ((0, -1, 0), ((0, -1), (2, -1)), ((0, 1), (2, -1)), ((0, 1), (2, 1)), ((0, -1), (2, 1))),
    ((0, 0, 1), ((0, -1), (1, -1)), ((0, 1), (1, -1)), ((0, 1), (1, 1)), ((0, -1), (1, 1))),
    ((0, 0, -1), ((0, -1), (1, 1)), ((0, 1), (1, 1)), ((0, 1), (1, -1)), ((0, -1), (1, -1))))


def box(sx: float, sy: float, sz: float) -> Mesh:
    """The box of full sizes (sx, sy, sz) centred at the origin: 6 faces of 2 triangles, each corner with its face's
    normal, st the face's two other axes in metres."""
    half = (sx / 2, sy / 2, sz / 2)
    points, normals, st = [], [], []
    for normal, *corners in _BOX_FACES:
        axis = int(np.argmax(np.abs(normal)))
        quad = []
        for corner in corners:
            q = [0.0, 0.0, 0.0]
            q[axis] = normal[axis] * half[axis]
            for a, sign in corner:
                q[a] = sign * half[a]
            quad.append(q)
        others = [a for a in range(3) if a != axis]
        for i in (0, 1, 2, 0, 2, 3):
            points.append(quad[i])
            normals.append(normal)
            st.append((quad[i][others[0]], quad[i][others[1]]))
    return _mesh(points, normals, st)


def _ring(segments: int) -> np.ndarray:
    a = np.arange(segments + 1) * (2 * math.pi / segments)
    return np.stack([np.cos(a), np.sin(a)], axis=1)


def lathe(profile, segments: int) -> Mesh:
    """The surface of revolution of profile, (r, z) pairs in order, about the z axis with segments steps: each pair of
    consecutive points a band of quads (one triangle per step where a point lies on the axis), its normal at right
    angles to the profile's segment, turned round; st (arc length round, height) on a band facing sideways, (x, y) on
    one facing up or down."""
    prof = [(float(r), float(z)) for r, z in profile]
    if len(prof) < 2:
        raise ValueError("a lathe needs a profile of at least two points")
    ring = _ring(segments)
    points, normals, st = [], [], []
    for (r0, z0), (r1, z1) in zip(prof, prof[1:]):
        dr, dz = r1 - r0, z1 - z0
        length = math.hypot(dr, dz)
        if length == 0:
            continue
        nr, nz = dz / length, -dr / length                 # outward for a profile running anticlockwise
        for k in range(segments):
            (c0, s0), (c1, s1) = ring[k], ring[k + 1]
            p00, p01 = (r0 * c0, r0 * s0, z0), (r0 * c1, r0 * s1, z0)
            p10, p11 = (r1 * c0, r1 * s0, z1), (r1 * c1, r1 * s1, z1)
            n0, n1 = (nr * c0, nr * s0, nz), (nr * c1, nr * s1, nz)
            if abs(nz) > abs(nr):              # a band facing up or down: its plane
                st00, st01, st10, st11 = p00[:2], p01[:2], p10[:2], p11[:2]
            else:
                st00, st01 = (r0 * 2 * math.pi * k / segments, z0), (r0 * 2 * math.pi * (k + 1) / segments, z0)
                st10 = (r1 * 2 * math.pi * k / segments, z1)
                st11 = (r1 * 2 * math.pi * (k + 1) / segments, z1)
            tris = []
            if r0 > 0:                         # a point on the axis closes the band with one triangle per step
                tris.append(((p00, n0, st00), (p01, n1, st01), (p11, n1, st11)))
            if r1 > 0:
                tris.append(((p00, n0, st00), (p11, n1, st11), (p10, n0, st10)))
            for tri in tris:
                for p, n, t in tri:
                    points.append(p)
                    normals.append(n)
                    st.append(t)
    return _mesh(points, normals, st)


def cylinder(radius: float, length: float, segments: int) -> Mesh:
    """The closed cylinder about the z axis from 0 to length: the side (radial normals) and two caps."""
    return lathe([(0.0, 0.0), (radius, 0.0), (radius, length), (0.0, length)], segments)


def ellipsoid(rx: float, ry: float, rz: float, segments: int) -> Mesh:
    """The ellipsoid of half axes (rx, ry, rz) centred at the origin, segments steps round z and segments // 2 from
    pole to pole; normals the gradient's direction."""
    rows = max(2, segments // 2)
    lat = [math.pi * i / rows - math.pi / 2 for i in range(rows + 1)]
    ring = _ring(segments)

    def corner(i, k):
        cl, sl = math.cos(lat[i]), math.sin(lat[i])
        if i in (0, rows):
            cl = 0.0
        p = (rx * cl * ring[k][0], ry * cl * ring[k][1], rz * sl)
        n = np.array([p[0] / rx ** 2, p[1] / ry ** 2, p[2] / rz ** 2])
        return p, tuple(n / np.linalg.norm(n)), (max(rx, ry) * 2 * math.pi * k / segments, p[2])
    points, normals, st = [], [], []
    for i in range(rows):
        for k in range(segments):
            a, b, c, d = corner(i, k), corner(i, k + 1), corner(i + 1, k + 1), corner(i + 1, k)
            tris = []
            if i > 0:                          # the bottom row meets the pole: (a, c, d) only
                tris.append((a, b, c))
            if i < rows - 1:                   # the top row meets the pole: (a, b, c) only
                tris.append((a, c, d))
            for tri in tris:
                for p, n, t in tri:
                    points.append(p)
                    normals.append(n)
                    st.append(t)
    return _mesh(points, normals, st)


def tube(path, radius: float, segments: int) -> Mesh:
    """A circle of radius swept along path ((n, 3), n >= 2) with frames carried along it (parallel transport), and
    flat caps at both ends; st (arc length round, length along the path)."""
    p = np.asarray(path, np.float64)
    if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] != 3:
        raise ValueError("a tube needs a path of at least two points (n, 3)")
    tangents = []
    for i in range(len(p)):
        a, b = p[max(i - 1, 0)], p[min(i + 1, len(p) - 1)]
        tangents.append((b - a) / np.linalg.norm(b - a))
    t0 = tangents[0]
    helper = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n = np.cross(t0, helper)
    n /= np.linalg.norm(n)
    frames = []
    for t in tangents:
        n = n - np.dot(n, t) * t
        n /= np.linalg.norm(n)
        frames.append((n, np.cross(t, n)))
    ring = _ring(segments)
    circles = [[p[i] + radius * (c * frames[i][0] + s * frames[i][1]) for c, s in ring] for i in range(len(p))]
    radial = [[c * frames[i][0] + s * frames[i][1] for c, s in ring] for i in range(len(p))]
    lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    points, normals, st = [], [], []
    for i in range(len(p) - 1):
        for k in range(segments):
            quad = [(i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k)]
            for j in (0, 1, 2, 0, 2, 3):
                a, b = quad[j]
                points.append(circles[a][b])
                normals.append(radial[a][b])
                st.append((radius * 2 * math.pi * b / segments, lengths[a]))
    for i, sign in ((0, -1.0), (len(p) - 1, 1.0)):
        centre, normal = p[i], sign * tangents[i]
        for k in range(segments):
            tri = (centre, circles[i][k], circles[i][k + 1]) if sign > 0 else (centre, circles[i][k + 1], circles[i][k])
            for q in tri:
                points.append(q)
                normals.append(normal)
                rel = q - centre
                st.append((float(np.dot(rel, frames[i][0])), float(np.dot(rel, frames[i][1]))))
    return _mesh(points, normals, st)
