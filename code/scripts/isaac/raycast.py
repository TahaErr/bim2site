"""Rays against the scene of a draw: the triangles of its drawn bodies and parts, and rays against prisms (M4 Task 5).

SceneMeshes holds the triangles that the page draws in a scene draw, each with the id and class of the instance it
belongs to: the body of every element whose body is drawn (states.body_drawn, from geometry.bin through scene_pkg),
the drawn meshes of the parts of columns, walls, slabs and beams with their host's id (parts.draw_parts through
meshes.box_mesh, bar_mesh and plate_mesh, classes by labels.PART_CLASS), the page's props as their four drawn parts
(parts.prop_parts, ids E + i as clutter.page_layout gives them) and the browser's clutter items as their drawn parts
(clutter.page_layout's items, boxes as boxes, an upright cylinder as meshes.bar_mesh draws it and a lying cylinder
as a 16-sided tube along its axis), and the ground plane at the world's ground height (id GROUND_ID, class 0). An
axis-aligned box per id culls the ids that a ray cannot meet before the triangles are tested.

Interface:
    GROUND_ID = -1; NO_HIT = (math.inf, -2, labels.SKY)
    SceneMeshes(package: str, draw: dict)
        fields ids (numpy int64, one per id), classes (one per id), boxes (K, 2, 3) lower and upper corners, tri
        (T, 3, 3) float64 corners, tri_id (T,), tri_cls (T,), slices {id: (start, stop)} into tri (each id's
        triangles are consecutive), ground_z, storeys (scene.json's storey records), elements (scene_pkg's).
    first_hit(meshes, origin, direction, t_max=math.inf, only=None) -> tuple[float, int, int]
        the nearest hit (distance along the unit direction, id, class) of the ray with 0 < t <= t_max, Moller and
        Trumbore's test with both faces counted; only (id, class) limits the search to that id's triangles of that
        class; NO_HIT when nothing is met.
    ray_prisms(origin, direction, prisms, t_max) -> tuple[float, int]
        the nearest entry of the ray into one of the prisms (parts.Prism or (obb, z0, z1)), as (distance, index), or
        (math.inf, -1); a ray that starts inside a prism meets it at 0.

The module reads the scene package through scene_pkg (paths.check_allowed) and writes nothing; it imports numpy and
neither pxr nor Isaac Sim.
"""
from __future__ import annotations

import math

import numpy as np

import clutter
import labels
import meshes
import parts
import scene_pkg
import states

GROUND_ID = -1
NO_HIT = (math.inf, -2, labels.SKY)
_EPS = 1e-12
_TUBE_SIDES = 16


def _tube(cx, cy, cz, length, dia, yaw) -> np.ndarray:
    """A closed 16-sided tube of the given diameter lying along (cos yaw, sin yaw), centred at (cx, cy, cz):
    (T, 3, 3)."""
    ax = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    side = np.cross(up, ax)
    c = np.array([cx, cy, cz])
    ang = np.linspace(0.0, 2 * math.pi, _TUBE_SIDES + 1)[:-1]
    ring = (np.cos(ang)[:, None] * side + np.sin(ang)[:, None] * up) * (dia / 2)
    a = c - ax * (length / 2) + ring
    b = c + ax * (length / 2) + ring
    tris = []
    for i in range(_TUBE_SIDES):
        j = (i + 1) % _TUBE_SIDES
        tris += [(a[i], a[j], b[j]), (a[i], b[j], b[i]), (c - ax * (length / 2), a[j], a[i]),
                 (c + ax * (length / 2), b[i], b[j])]
    return np.array(tris, float)


def _mesh_tris(m: meshes.Mesh) -> np.ndarray:
    return np.asarray(m.points, np.float64).reshape(-1, 3, 3)


def _box_tris(cx, cy, cz, sx, sy, sz, yaw) -> np.ndarray:
    return _mesh_tris(meshes.box_mesh(cx, cy, cz, sx, sy, sz, yaw, "merged"))


class SceneMeshes:
    """The drawn triangles of a scene draw with their ids and classes (module docstring)."""

    def __init__(self, package: str, draw: dict):
        pkg = scene_pkg.load_scene(package)
        n = len(pkg.meta["storeys"])
        eff = states.effective_for_draw(pkg.elements, n, draw["requested"], draw["mixed"], draw["seeds"]["geometry"])
        self.storeys = pkg.meta["storeys"]
        self.elements = pkg.elements
        groups: list[tuple[int, int, np.ndarray]] = []
        code = labels.CODE
        for el in pkg.elements:
            if states.body_drawn(el, eff) and el.count > 0:
                v = scene_pkg.element_vertices(pkg, el)[:, :3].astype(np.float64)
                groups.append((el.id, code[labels.class_of_role(el.role)], v.reshape(-1, 3, 3)))
        dp = parts.draw_parts(pkg, eff)
        for host, vp in dp.vertical.items():
            for b in vp.boxes:
                groups.append((host, code[labels.PART_CLASS[b.part]],
                               _box_tris(b.cx, b.cy, b.cz, b.sx, b.sy, b.sz, b.yaw)))
            for r in vp.bars:
                groups.append((host, code[labels.PART_CLASS["bar"]],
                               _mesh_tris(meshes.bar_mesh(r.x, r.y, r.z0, r.z1, r.size))))
        for host, items in dp.deck.items():
            for it in items:
                if isinstance(it, parts.Plate):
                    tris = _mesh_tris(meshes.plate_mesh(it.ring, it.holes, it.z0, it.z1))
                else:
                    tris = _box_tris(it.cx, it.cy, it.cz, it.sx, it.sy, it.sz, it.yaw)
                groups.append((host, code[labels.PART_CLASS["deck"]], tris))
        page = clutter.page_layout(pkg, eff, draw)
        for _, prop in page.props:
            for pp in parts.prop_parts(prop):
                if pp.shape == "cyl":
                    tris = _mesh_tris(meshes.bar_mesh(pp.x, pp.y, pp.z0, pp.z1, pp.size))
                else:
                    tris = _box_tris(pp.x, pp.y, 0.5 * (pp.z0 + pp.z1), pp.size, pp.size, pp.z1 - pp.z0, 0.0)
                groups.append((prop.id, code["prop"], tris))
        for it in page.layout.items:
            cls = code[it["cls"]]
            for p in it["parts"]:
                if p["shape"] == "box":
                    tris = _box_tris(p["cx"], p["cy"], p["cz"], p["sx"], p["sy"], p["sz"], p["yaw"])
                elif p["axis"] == "z":
                    tris = _mesh_tris(meshes.bar_mesh(p["cx"], p["cy"], p["cz"] - p["sz"] / 2, p["cz"] + p["sz"] / 2,
                                                      p["sx"]))
                else:
                    tris = _tube(p["cx"], p["cy"], p["cz"], p["sx"], p["sy"], p["yaw"])
                groups.append((it["id"], cls, tris))
        bmin, bmax = np.array(pkg.bounds_min, float), np.array(pkg.bounds_max, float)
        ft0 = float(self.storeys[0].get("floor_top", 0.0)) if self.storeys else 0.0
        self.ground_z = min(ft0, 0.0)
        g = 200.0
        x0, y0, x1, y1 = bmin[0] - g, bmin[1] - g, bmax[0] + g, bmax[1] + g
        z = self.ground_z
        ground = np.array([[(x0, y0, z), (x1, y0, z), (x1, y1, z)], [(x0, y0, z), (x1, y1, z), (x0, y1, z)]], float)
        groups.append((GROUND_ID, code["ground"], ground))
        self._finish(groups)

    @classmethod
    def from_groups(cls, groups, storeys, elements, ground_z=0.0) -> "SceneMeshes":
        """A SceneMeshes of given triangle groups [(id, class, (T, 3, 3))], storey records and elements (tests and
        synthetic scenes); no ground is added."""
        self = cls.__new__(cls)
        self.storeys, self.elements, self.ground_z = storeys, elements, ground_z
        self._finish(groups)
        return self

    def _finish(self, groups) -> None:
        # each id's triangles consecutive, ids in order of first appearance; a part's class may differ from its host's
        order: dict[int, list] = {}
        for ident, cls, tris in groups:
            order.setdefault(ident, []).append((cls, tris))
        tri, tri_id, tri_cls, ids, classes, boxes, slices = [], [], [], [], [], [], {}
        start = 0
        for ident, chunks in order.items():
            block = np.concatenate([t for _, t in chunks]) if chunks else np.empty((0, 3, 3))
            cls_rows = np.concatenate([np.full(len(t), c, np.int64) for c, t in chunks])
            tri.append(block)
            tri_id.append(np.full(len(block), ident, np.int64))
            tri_cls.append(cls_rows)
            ids.append(ident)
            classes.append(int(chunks[0][0]))
            pts = block.reshape(-1, 3)
            boxes.append((pts.min(0), pts.max(0)))
            slices[ident] = (start, start + len(block))
            start += len(block)
        self.tri = np.concatenate(tri)
        self.tri_id = np.concatenate(tri_id)
        self.tri_cls = np.concatenate(tri_cls)
        self.ids = np.array(ids, np.int64)
        self.classes = np.array(classes, np.int64)
        self.boxes = np.array(boxes, float)
        self.slices = slices
        self._e1 = self.tri[:, 1] - self.tri[:, 0]
        self._e2 = self.tri[:, 2] - self.tri[:, 0]


def _ray_boxes(origin, direction, boxes) -> np.ndarray:
    """Entry distances of the ray into axis-aligned boxes (K, 2, 3), inf where it misses (slab test)."""
    o = np.asarray(origin, float)
    d = np.asarray(direction, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(np.abs(d) > _EPS, 1.0 / np.where(np.abs(d) > _EPS, d, 1.0), np.inf)
        t1 = (boxes[:, 0] - o) * inv
        t2 = (boxes[:, 1] - o) * inv
    flat = np.abs(d) <= _EPS
    inside = (o >= boxes[:, 0]) & (o <= boxes[:, 1])
    lo = np.where(flat, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2))
    hi = np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2))
    t_in = lo.max(1)
    t_out = hi.min(1)
    return np.where((t_in <= t_out) & (t_out >= 0), np.maximum(t_in, 0.0), np.inf)


def _moller_trumbore(o, d, v0, e1, e2) -> np.ndarray:
    """Distances t > _EPS of the ray to each triangle (both faces), inf for a miss."""
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > _EPS
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = o - v0
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > _EPS)
    return np.where(hit, t, np.inf)


def first_hit(meshes_: SceneMeshes, origin, direction, t_max=math.inf, only=None) -> tuple[float, int, int]:
    """The nearest hit (distance, id, class) of the ray from origin along direction (normalised here) with
    0 < t <= t_max; only = (id, class) limits it to that id's triangles of that class; NO_HIT for none."""
    o = np.asarray(origin, float)
    d = np.asarray(direction, float)
    norm = float(np.linalg.norm(d))
    if not norm > 0:
        raise ValueError("a ray needs a direction of non-zero length")
    d = d / norm
    m = meshes_
    if only is not None:
        ident, cls = only
        if ident not in m.slices:
            return NO_HIT
        a, b = m.slices[ident]
        idx = np.arange(a, b)
        idx = idx[m.tri_cls[idx] == cls]
    else:
        entry = _ray_boxes(o, d, m.boxes)
        cand = np.nonzero(entry <= t_max)[0]
        if not len(cand):
            return NO_HIT
        cand = cand[np.argsort(entry[cand], kind="stable")]
        best = (math.inf, -2, labels.SKY)
        for k in cand:
            if entry[k] > best[0]:
                break
            a, b = m.slices[int(m.ids[k])]
            t = _moller_trumbore(o, d, m.tri[a:b, 0], m._e1[a:b], m._e2[a:b])
            j = int(np.argmin(t))
            if t[j] < best[0] and t[j] <= t_max:
                best = (float(t[j]), int(m.tri_id[a + j]), int(m.tri_cls[a + j]))
        return best
    if not len(idx):
        return NO_HIT
    t = _moller_trumbore(o, d, m.tri[idx, 0], m._e1[idx], m._e2[idx])
    j = int(np.argmin(t))
    if not (t[j] <= t_max and math.isfinite(t[j])):
        return NO_HIT
    return float(t[j]), int(m.tri_id[idx[j]]), int(m.tri_cls[idx[j]])


def ray_prisms(origin, direction, prisms, t_max) -> tuple[float, int]:
    """The nearest entry (distance along the normalised direction, index) of the ray into the prisms within t_max, or
    (math.inf, -1); a ray that starts inside a prism meets it at 0."""
    o = np.asarray(origin, float)
    d = np.asarray(direction, float)
    d = d / float(np.linalg.norm(d))
    best = (math.inf, -1)
    for i, pr in enumerate(prisms):
        obb, z0, z1 = (pr.obb, pr.z0, pr.z1) if hasattr(pr, "obb") else pr
        ux, uy = obb["ux"], obb["uy"]
        rel = o - np.array([obb["cx"], obb["cy"], 0.0])
        lo_o = np.array([rel[0] * ux + rel[1] * uy, -rel[0] * uy + rel[1] * ux, o[2]])
        lo_d = np.array([d[0] * ux + d[1] * uy, -d[0] * uy + d[1] * ux, d[2]])
        box = np.array([[[-obb["a"], -obb["b"], z0], [obb["a"], obb["b"], z1]]], float)
        t = float(_ray_boxes(lo_o, lo_d, box)[0])
        if t <= t_max and t < best[0]:
            best = (t, i)
    return best
