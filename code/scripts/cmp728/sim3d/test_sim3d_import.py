"""Fast tests of the CMP 728 3D simulator's IFC import: bim_scene.py (analysis and scene packages) and bim_split.py,
on small synthetic IFC4 models written into a temporary folder.

NEW file, written 2026-11-29 with the import review's fixes (bim_scene CACHE_VERSION 3, BUILD_VERSION 3), extended the
same day with the fixes of its verification (CACHE_VERSION 4, BUILD_VERSION 4), and on 2026-11-30 for BUILD_VERSION 5
(the lowest choice's columns and walls are extended down to its floor).

Run: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim3d/test_sim3d_import.py   (also runs under pytest)
CPU only. Reads nothing of the project's data. Every test writes its IFC files, its analysis cache and its scenes into
its own temporary folder (bim_scene.CACHE and bim_scene.SCENES are pointed there and restored afterwards); the folder
is removed at the end.
"""
from __future__ import annotations

import collections
import contextlib
import json
import math
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import ifcopenshell  # noqa: E402
import ifcopenshell.guid  # noqa: E402
import bim_scene as B  # noqa: E402


# ------------------------------------------------------------------------------------------------ synthetic IFCs
def _T(x=0.0, y=0.0, z=0.0, ang=0.0) -> np.ndarray:
    c, s = math.cos(ang), math.sin(ang)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]], float)


class Ifc:
    """A small IFC4 model built entity by entity. Positions are given in the building's frame, in metres; each
    element gets an IfcLocalPlacement relative to its host (a storey, the building or a given placement)."""

    def __init__(self, unit: float = 1.0, site_z: float = 0.0, rot_deg: float = 0.0):
        self.f = f = ifcopenshell.file(schema="IFC4")
        self.k = 1.0 / unit                            # file units per metre
        prefix = {1.0: None, 0.01: "CENTI", 0.001: "MILLI"}[unit]
        units = f.create_entity("IfcUnitAssignment", Units=[f.create_entity(
            "IfcSIUnit", UnitType="LENGTHUNIT", Prefix=prefix, Name="METRE")])
        ctx = f.create_entity("IfcGeometricRepresentationContext", ContextType="Model", CoordinateSpaceDimension=3,
                              Precision=1e-5, WorldCoordinateSystem=self._axis(np.eye(4)))
        self.body = f.create_entity("IfcGeometricRepresentationSubContext", ContextIdentifier="Body",
                                    ContextType="Model", ParentContext=ctx, TargetView="MODEL_VIEW")
        proj = f.create_entity("IfcProject", GlobalId=ifcopenshell.guid.new(), Name="P",
                               RepresentationContexts=[ctx], UnitsInContext=units)
        self.W = {}                                    # placement id -> world matrix (metres)
        self.site = f.create_entity("IfcSite", GlobalId=ifcopenshell.guid.new(), Name="Site",
                                    ObjectPlacement=self._lp(None, _T(z=site_z)), CompositionType="ELEMENT")
        self.bld_M = _T(z=site_z, ang=math.radians(rot_deg))
        self.bld = f.create_entity("IfcBuilding", GlobalId=ifcopenshell.guid.new(), Name="B",
                                   ObjectPlacement=self._lp(self.site.ObjectPlacement, self.bld_M),
                                   CompositionType="ELEMENT")
        self._rel("IfcRelAggregates", RelatingObject=proj, RelatedObjects=[self.site])
        self._rel("IfcRelAggregates", RelatingObject=self.site, RelatedObjects=[self.bld])
        self.storeys, self.contained = [], collections.defaultdict(list)

    # low-level helpers ------------------------------------------------------------------------------
    def _rel(self, cls, **kw):
        return self.f.create_entity(cls, GlobalId=ifcopenshell.guid.new(), **kw)

    def _pt(self, p):
        return self.f.create_entity("IfcCartesianPoint", Coordinates=[float(c) for c in p])

    def _dir(self, d):
        return self.f.create_entity("IfcDirection", DirectionRatios=[float(c) for c in d])

    def _axis(self, L):
        return self.f.create_entity("IfcAxis2Placement3D", Location=self._pt(L[:3, 3] * self.k),
                                    Axis=self._dir(L[:3, 2]), RefDirection=self._dir(L[:3, 0]))

    def _lp(self, parent, M):
        """An IfcLocalPlacement relative to parent whose world matrix is M."""
        Mp = self.W[parent.id()] if parent is not None else np.eye(4)
        pl = self.f.create_entity("IfcLocalPlacement", PlacementRelTo=parent,
                                  RelativePlacement=self._axis(np.linalg.inv(Mp) @ M))
        self.W[pl.id()] = M
        return pl

    def _solid(self, profile, z0, depth, origin=(0.0, 0.0)):
        k = self.k
        return self.f.create_entity(
            "IfcExtrudedAreaSolid", SweptArea=profile, ExtrudedDirection=self._dir((0, 0, 1)), Depth=float(depth * k),
            Position=self.f.create_entity("IfcAxis2Placement3D",
                                          Location=self._pt((origin[0] * k, origin[1] * k, z0 * k))))

    def _shape(self, items, kind="SweptSolid"):
        rep = self.f.create_entity("IfcShapeRepresentation", ContextOfItems=self.body, RepresentationIdentifier="Body",
                                   RepresentationType=kind, Items=items)
        return self.f.create_entity("IfcProductDefinitionShape", Representations=[rep])

    def _rect(self, dx, dy):
        k = self.k
        return self.f.create_entity("IfcRectangleProfileDef", ProfileType="AREA", XDim=float(dx * k),
                                    YDim=float(dy * k), Position=self.f.create_entity(
                                        "IfcAxis2Placement2D", Location=self.f.create_entity(
                                            "IfcCartesianPoint", Coordinates=[dx * k / 2.0, dy * k / 2.0])))

    def _poly(self, pts):
        k = self.k
        ring = [self.f.create_entity("IfcCartesianPoint", Coordinates=[float(x * k), float(y * k)])
                for x, y in list(pts) + [pts[0]]]
        return self.f.create_entity("IfcArbitraryClosedProfileDef", ProfileType="AREA",
                                    OuterCurve=self.f.create_entity("IfcPolyline", Points=ring))

    # model API --------------------------------------------------------------------------------------
    def storey(self, name, z, elevation="z", at_origin=False):
        """A storey at building z; elevation 'z' (the default) writes z as Elevation, None leaves it unset."""
        pl = self._lp(self.bld.ObjectPlacement, self.bld_M @ _T(z=0.0 if at_origin else z))
        s = self.f.create_entity("IfcBuildingStorey", GlobalId=ifcopenshell.guid.new(), Name=name, ObjectPlacement=pl,
                                 CompositionType="ELEMENT",
                                 Elevation=float(z * self.k) if elevation == "z" else
                                 (None if elevation is None else float(elevation * self.k)))
        self.storeys.append(s)
        return s

    def box(self, cls, host, x, y, z, dx, dy, dz, name=None, ang=0.0, parent=None, **attrs):
        """An element of class cls: a box from (x, y, z) of size dx x dy x dz (building frame, metres) along axes
        turned by ang around z, contained in host (None: not contained), placed relative to parent or the host."""
        pp = parent if parent is not None else (host.ObjectPlacement if host is not None else self.bld.ObjectPlacement)
        e = self.f.create_entity(cls, GlobalId=ifcopenshell.guid.new(), Name=name or cls,
                                 ObjectPlacement=self._lp(pp, self.bld_M @ _T(x, y, z, ang)),
                                 Representation=self._shape([self._solid(self._rect(dx, dy), 0.0, dz)]), **attrs)
        if host is not None:
            self.contained[host.id()].append(e)
        return e

    def prism(self, cls, host, pts, z, dz, name=None, **attrs):
        """An element extruded from a plan polygon pts (building frame) from z to z + dz."""
        e = self.f.create_entity(cls, GlobalId=ifcopenshell.guid.new(), Name=name or cls,
                                 ObjectPlacement=self._lp(host.ObjectPlacement, self.bld_M @ _T(z=z)),
                                 Representation=self._shape([self._solid(self._poly(pts), 0.0, dz)]), **attrs)
        self.contained[host.id()].append(e)
        return e

    def shared_slab(self, host, x, y, z, dx, dy, dz, name="Floor"):
        """A slab that shares its storey's own placement object (its solid carries the offset)."""
        M = self.W[host.ObjectPlacement.id()]
        L = np.linalg.inv(M) @ self.bld_M @ _T(x, y, z)
        e = self.f.create_entity("IfcSlab", GlobalId=ifcopenshell.guid.new(), Name=name,
                                 ObjectPlacement=host.ObjectPlacement, PredefinedType="FLOOR",
                                 Representation=self._shape([self._solid(self._rect(dx, dy), L[2, 3], dz,
                                                                         origin=(L[0, 3], L[1, 3]))]))
        self.contained[host.id()].append(e)
        return e

    def opening(self, host_el, x, y, z, dx, dy, dz, parent=None):
        """An opening (box) that voids host_el, placed relative to host_el's placement unless parent is given."""
        op = self.f.create_entity("IfcOpeningElement", GlobalId=ifcopenshell.guid.new(), Name="Opening",
                                  ObjectPlacement=self._lp(parent if parent is not None else host_el.ObjectPlacement,
                                                           self.bld_M @ _T(x, y, z)),
                                  Representation=self._shape([self._solid(self._rect(dx, dy), 0.0, dz)]))
        self._rel("IfcRelVoidsElement", RelatingBuildingElement=host_el, RelatedOpeningElement=op)
        return op

    def brep(self, cls, host, x, y, z, dx, dy, dz, inside_out=False, name=None):
        """A box as an IfcFacetedBrep, its faces wound outwards (or inwards)."""
        k = self.k
        P = [self._pt((a * dx * k, b * dy * k, c * dz * k)) for c in (0, 1) for b in (0, 1) for a in (0, 1)]
        quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        faces = []
        for q in quads:
            q = q[::-1] if inside_out else q
            loop = self.f.create_entity("IfcPolyLoop", Polygon=[P[i] for i in q])
            faces.append(self.f.create_entity("IfcFace", Bounds=[self.f.create_entity(
                "IfcFaceOuterBound", Bound=loop, Orientation=True)]))
        solid = self.f.create_entity("IfcFacetedBrep", Outer=self.f.create_entity("IfcClosedShell", CfsFaces=faces))
        e = self.f.create_entity(cls, GlobalId=ifcopenshell.guid.new(), Name=name or cls,
                                 ObjectPlacement=self._lp(host.ObjectPlacement, self.bld_M @ _T(x, y, z)),
                                 Representation=self._shape([solid], "Brep"))
        self.contained[host.id()].append(e)
        return e

    def aggregate(self, cls, host, parts, name=None, **attrs):
        """A geometry-less aggregate (an IfcStair, say) of parts, contained in host; the parts are not contained."""
        e = self.f.create_entity(cls, GlobalId=ifcopenshell.guid.new(), Name=name or cls,
                                 ObjectPlacement=self._lp(host.ObjectPlacement, self.W[host.ObjectPlacement.id()]),
                                 **attrs)
        self.contained[host.id()].append(e)
        for p in parts:
            for hid, lst in self.contained.items():
                if p in lst:
                    lst.remove(p)
        self._rel("IfcRelAggregates", RelatingObject=e, RelatedObjects=list(parts))
        return e

    def write(self, path, order=None):
        if self.storeys:
            ss = self.storeys if order is None else [self.storeys[i] for i in order]
            self._rel("IfcRelAggregates", RelatingObject=self.bld, RelatedObjects=ss)
        by_id = {s.id(): s for s in self.storeys}
        by_id[self.bld.id()] = self.bld
        for hid, els in self.contained.items():
            if els:
                self._rel("IfcRelContainedInSpatialStructure", RelatingStructure=by_id[hid], RelatedElements=els)
        self.f.write(path)
        return path


def frame(m: Ifc, host, x0=0.0, y0=0.0, nx=4, ny=3, sp=6.0, z=0.0, h=3.0, beams=True, col="IfcColumn"):
    """A column grid from the level z up to z + h, with beams under the level z: as in the site model, the beams of
    a storey carry its own floor."""
    for i in range(nx):
        for j in range(ny):
            m.box(col, host, x0 + i * sp - 0.2, y0 + j * sp - 0.2, z, 0.4, 0.4, h)
    if beams:
        for i in range(nx - 1):
            for j in range(ny):
                m.box("IfcBeam", host, x0 + i * sp + 0.2, y0 + j * sp - 0.15, z - 0.5, sp - 0.4, 0.3, 0.5)


def floor(m: Ifc, host, x0, y0, dx, dy, top, thick=0.2, name="Floor", **kw):
    return m.box("IfcSlab", host, x0, y0, top - thick, dx, dy, thick, name=name, PredefinedType="FLOOR", **kw)


@contextlib.contextmanager
def sandbox():
    """A temporary folder for IFCs, with bim_scene's cache and scenes pointed into it (restored afterwards)."""
    saved = B.CACHE, B.SCENES
    with tempfile.TemporaryDirectory(prefix="sim3d_import_", ignore_cleanup_errors=True) as d:
        B.CACHE, B.SCENES = os.path.join(d, "cache"), os.path.join(d, "scenes")
        try:
            yield d
        finally:
            B.CACHE, B.SCENES = saved


def scene(sid: str) -> tuple[dict, np.ndarray]:
    with open(os.path.join(B.SCENES, sid, "scene.json"), encoding="utf-8") as fh:
        sc = json.load(fh)
    return sc, np.fromfile(os.path.join(B.SCENES, sid, "geometry.bin"), "<f4").reshape(-1, 8)


def counts(sc: dict) -> collections.Counter:
    return collections.Counter((el["storey"], el["role"]) for el in sc["elements"])


def _vol(v: np.ndarray, fa: np.ndarray) -> float:
    P = np.asarray(v, float)[fa]
    c = P.reshape(-1, 3).mean(0)
    return float(np.einsum("ij,ij->i", P[:, 0] - c, np.cross(P[:, 1] - c, P[:, 2] - c)).sum()) / 6.0


def _closed(v: np.ndarray, fa: np.ndarray) -> bool:
    """Every directed edge once and its reverse once, vertices welded at 0.1 mm: closed and consistently wound."""
    _, w = np.unique(np.round(np.asarray(v, float) / 1e-4).astype(np.int64), axis=0, return_inverse=True)
    w = np.asarray(w).reshape(-1)
    T = w[fa]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    nv = int(w.max()) + 1
    code = T.reshape(-1) * nv + T[:, [1, 2, 0]].reshape(-1)
    u, cnt = np.unique(code, return_counts=True)
    return bool((cnt == 1).all() and np.isin(T[:, [1, 2, 0]].reshape(-1) * nv + T.reshape(-1), u).all())


def mesh(geo: np.ndarray, el: dict) -> tuple[np.ndarray, np.ndarray]:
    """An element's triangles from geometry.bin as (vertices, faces)."""
    a, nv = el["geom"]
    return geo[a:a + nv, :3].astype(float), np.arange(nv).reshape(-1, 3)


def volume(geo: np.ndarray, el: dict) -> float:
    v, fa = mesh(geo, el)
    assert _closed(v, fa), el["guid"]
    return _vol(v, fa)


def split_below(geo: np.ndarray, el: dict, base: float) -> tuple[np.ndarray, np.ndarray]:
    """An element's triangles from geometry.bin, (k, 3, 8) each: (its own, those reaching below its old base).
    Asserts that the latter come last, appended to its own mesh."""
    a, nv = el["geom"]
    T = geo[a:a + nv].astype(float).reshape(-1, 3, 8)
    low = T[:, :, 2].min(1) < base - 1e-4
    k = int(low.sum())
    assert low[len(T) - k:].all(), el["guid"]
    return T[:len(T) - k], T[len(T) - k:]


def own_volume(T: np.ndarray) -> float:
    """The volume of triangles (k, 3, 8) that close a solid (asserted)."""
    v = T[:, :, :3].reshape(-1, 3)
    fa = np.arange(len(v)).reshape(-1, 3)
    assert _closed(v, fa)
    return _vol(v, fa)


def corners(o: dict) -> set:
    """An obb's corners to 1 mm (a square's u may run along either side)."""
    return {tuple(np.round(c, 3)) for c in B._corners((o["cx"], o["cy"], o["ux"], o["uy"], o["a"], o["b"]))}


def assert_obb_prism(T: np.ndarray, o: dict, z0: float, z1: float) -> None:
    """Triangles T (k, 3, 8) are the obb prism of o from z0 up to z1 without its top: two bottom and eight side
    triangles whose stored normals are their own and point outwards, with uv box-projected in metres."""
    P, N, UV = T[:, :, :3], T[:, :, 3:6], T[:, :, 6:8]
    assert len(T) == 10 and np.all(np.minimum(np.abs(P[:, :, 2] - z0), np.abs(P[:, :, 2] - z1)) < 1e-4)
    cr = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    area = np.linalg.norm(cr, axis=1) / 2.0
    n = cr / (2.0 * area[:, None])
    assert np.allclose(N, n[:, None, :], atol=1e-5)
    bottom = np.all(np.abs(P[:, :, 2] - z0) < 1e-4, axis=1)
    assert bottom.sum() == 2 and np.allclose(n[bottom], [0.0, 0.0, -1.0], atol=1e-6)
    assert {tuple(np.round(p[:2], 3)) for p in P[bottom].reshape(-1, 3)} == corners(o)
    side = ~bottom
    assert np.all(np.abs(n[side, 2]) < 1e-6)
    assert np.all(((P[side].mean(1)[:, :2] - [o["cx"], o["cy"]]) * n[side, :2]).sum(1) > 0)      # outwards
    assert abs(area[side].sum() - 4.0 * (o["a"] + o["b"]) * (z1 - z0)) < 1e-3
    an, ok = np.abs(n), np.zeros(len(T), bool)         # uv: the plane of the dominant normal axis (a 45-degree face
    for d, ij in enumerate(((1, 2), (0, 2), (0, 1))):  # may take either of its two)
        ok |= (an[:, d] >= an.max(1) - 1e-4) & np.all(np.abs(UV - P[:, :, list(ij)]) < 1e-4, axis=(1, 2))
    assert ok.all()


def raises(fn, *a) -> str:
    try:
        fn(*a)
    except B.UserError as e:
        return str(e)
    raise AssertionError("no UserError")


# ------------------------------------------------------------------------------------------------ clustering
def test_flat_slab_frame_is_one_cluster():
    """A frame without beams (6 x 4 columns at 7.5 m, 8 storeys): no empty strip between the boxes, one cluster."""
    with sandbox() as d:
        m = Ifc()
        for k in range(8):
            s = m.storey("Kat %d" % k, 3.0 * k)
            frame(m, s, nx=6, ny=4, sp=7.5, z=3.0 * k, h=3.0, beams=False)
            floor(m, s, -0.5, -0.5, 38.5, 23.5, 3.0 * k)
        a = B.analyse(m.write(os.path.join(d, "flat.ifc")))
        cl = a["buildings"][0]["clusters"]
        assert [(c["kind"], c["n"]) for c in cl] == [("structural", 8 * 25)], cl
        sc, _ = scene(B.build(os.path.join(d, "flat.ifc"), 0, 0, ["Kat 0", "Kat 1"]))
        assert counts(sc)[(0, "column")] == 24 and counts(sc)[(0, "slab")] == 1
        assert sc["bounds"]["max"][0] - sc["bounds"]["min"][0] > 38 and sc["bounds"]["max"][1] > 23


def test_small_far_group_is_its_own_cluster():
    """Two copies 30 m apart and a lone proxy 200 m away: two clusters and copies, plus one 'other' cluster."""
    with sandbox() as d:
        m = Ifc()
        for k in range(10):
            s = m.storey("Kat %d" % k, 3.0 * k)
            for x0 in (0.0, 48.0):
                frame(m, s, x0, 0.0, z=3.0 * k, beams=False)
                floor(m, s, x0 - 0.5, -0.5, 19.0, 13.0, 3.0 * k)
        m.box("IfcBuildingElementProxy", m.storeys[0], 230.0, 0.0, 0.0, 2.0, 2.0, 2.0, name="cabin")
        a = B.public(B.analyse(m.write(os.path.join(d, "far.ifc"))))
        b = a["buildings"][0]
        assert [(c["kind"], c["n"]) for c in b["clusters"]] == [("structural", 130), ("structural", 130), ("other", 1)]
        assert len(b["copies"]) == 1 and b["copies"][0]["offset"] == [48.0, 0.0]


def test_cut_prefers_a_valid_strip():
    """_clusters takes the widest strip that leaves 20 elements on both sides, not only the widest strip."""
    boxes = [[x, 0, 0, x + 1, 1, 1] for x in range(0, 40, 2)] + [[x, 0, 0, x + 1, 1, 1] for x in range(100, 140, 2)]
    boxes.append([400, 0, 0, 401, 1, 1])
    out = B._clusters(np.array(boxes, float), np.arange(len(boxes)))
    assert [(len(q), small) for q, small in out] == [(20, False), (20, False), (1, True)]


def test_copies_vote_with_extra_columns():
    """A 7 x 3 grid and the same grid 80 m away with one, two or three extra rows (continuing the grid, or 9 m off
    it): one copy pair at +80 m each time. A small grid that fits inside a large one, or a grid that matches only
    partly, is no copy."""
    def rows(pts, start):
        return [{"id": start + i, "kc": "column", "box": [x - 0.2, y - 0.2, 0, x + 0.2, y + 0.2, 3]}
                for i, (x, y) in enumerate(pts)]
    a = [(6.0 * i, 6.0 * j) for i in range(7) for j in range(3)]
    ra = rows(a, 0)
    for r in (1, 2, 3):
        for y0 in (18.0, 21.0):                                                     # 21: moves the centroid more
            b = [(80.0 + x, y) for x, y in a] + [(80.0 + 6.0 * i, y0 + 6.0 * q) for q in range(r) for i in range(7)]
            rb = rows(b, 1000)
            cp = B._copies(ra + rb, [[x["id"] for x in ra], [x["id"] for x in rb]])
            assert len(cp) == 1 and cp[0]["offset"] == [80.0, 0.0] and cp[0]["matched"] == 21, (r, y0, cp)
    big = [(200.0 + 6.0 * i, 6.0 * j) for i in range(20) for j in range(10)]
    rc = rows(big, 5000)
    assert B._copies(ra + rc, [[r["id"] for r in ra], [r["id"] for r in rc]]) == []
    half = [(300.0 + x, y) for x, y in a[:11]] + [(300.0 + 3.0 + x, y) for x, y in a[11:]]
    rd = rows(half, 9000)
    assert B._copies(ra + rd, [[r["id"] for r in ra], [r["id"] for r in rd]]) == []


# ------------------------------------------------------------------------------------------------ storeys
def _three_storeys(m: Ifc, at_origin=False, elevation="z", contain_below=False):
    zs = (0.0, 3.0, 6.0)
    ss = [m.storey("Kat %d" % k, z, elevation=elevation, at_origin=at_origin) for k, z in enumerate(zs)]
    for k, z in enumerate(zs):
        frame(m, ss[k], z=z, h=3.0)
        host = ss[k - 1] if contain_below and k > 0 else ss[k]
        floor(m, host, -0.5, -0.5, 19.0, 13.0, z)
    return ss


def test_storey_levels_in_world_z():
    """IfcSite at z = 100 m (a file in metres and one in millimetres): elevations and floor_top are in world z
    metres; storeys ascend."""
    with sandbox() as d:
        for unit in (1.0, 0.001):
            m = Ifc(unit=unit, site_z=100.0)
            _three_storeys(m)
            p = m.write(os.path.join(d, "site100_%g.ifc" % unit))
            b = B.analyse(p)["buildings"][0]
            assert [(s["name"], s["elevation"]) for s in b["storeys"]] == [("Kat 0", 100.0), ("Kat 1", 103.0),
                                                                            ("Kat 2", 106.0)], unit
            sc, _ = scene(B.build(p, 0, 0, ["Kat 0", "Kat 1"]))
            assert [s["floor_top"] for s in sc["storeys"]] == [100.0, 103.0]
            assert sc["notes"]["floor_top_from_elevation"] == []


def test_storeys_without_elevation_sorted_by_placement():
    """Elevation unset and the storeys listed out of order: sorted by their placement."""
    with sandbox() as d:
        m = Ifc()
        _three_storeys(m, elevation=None)
        b = B.analyse(m.write(os.path.join(d, "noelev.ifc"), order=(1, 2, 0)))["buildings"][0]
        assert [(s["name"], s["elevation"]) for s in b["storeys"]] == [("Kat 0", 0.0), ("Kat 1", 3.0), ("Kat 2", 6.0)]


def test_storeys_at_origin_use_elevation():
    """Storey placements all at z 0 but Elevation set (elements placed at their level): Elevation wins, for the whole
    building. A roof storey with only beams and a slab, and a foundation storey with only footings (no columns or
    walls of their own), follow the same source, so they are ordered and built as the top and the bottom storey."""
    with sandbox() as d:
        m = Ifc()
        _three_storeys(m, at_origin=True)
        b = B.analyse(m.write(os.path.join(d, "origin.ifc")))["buildings"][0]
        assert [s["elevation"] for s in b["storeys"]] == [0.0, 3.0, 6.0]
        m = Ifc()
        found = m.storey("Temel", -1.0, at_origin=True)
        for i in range(4):
            m.box("IfcFooting", found, i * 6.0 - 0.6, -0.6, -1.0, 1.2, 1.2, 0.6)
        ss = _three_storeys(m, at_origin=True)
        roof = m.storey("Çatı", 9.0, at_origin=True)
        for i in range(3):
            for j in range(3):
                m.box("IfcBeam", roof, i * 6.0 + 0.2, j * 6.0 - 0.15, 8.5, 5.6, 0.3, 0.5)
        floor(m, roof, -0.5, -0.5, 19.0, 13.0, 9.0, name="Roof slab")
        p = m.write(os.path.join(d, "origin_roof.ifc"))
        b = B.analyse(p)["buildings"][0]
        assert [(s["name"], s["elevation"]) for s in b["storeys"]] == [("Temel", -1.0), ("Kat 0", 0.0), ("Kat 1", 3.0),
                                                                        ("Kat 2", 6.0), ("Çatı", 9.0)], b["storeys"]
        assert ss and B.build(p, 0, 0, ["Kat 0", "Kat 1"])
        sc, _ = scene(B.build(p, 0, 0, ["Kat 2"]))
        s = sc["storeys"][0]
        assert (s["next_elevation"], s["floor_top"], s["soffit"]) == (9.0, 6.0, 8.5), s
        assert counts(sc)[(1, "beam")] == 9 and counts(sc)[(1, "slab")] == 1


def test_storey_names_stay_unique():
    """Names 'Level 1', 'Level 1 (2)', 'Level 1' and none: the repeat gets the first free suffix, the unnamed storey
    'Kat 4'; a pick builds exactly its own storey."""
    with sandbox() as d:
        m = Ifc()
        for k, nm in enumerate(["Level 1", "Level 1 (2)", "Level 1", None]):
            s = m.storey(nm, 3.0 * k)
            frame(m, s, z=3.0 * k)
            floor(m, s, -0.5, -0.5, 19.0, 13.0, 3.0 * k)
        p = m.write(os.path.join(d, "names.ifc"))
        b = B.analyse(p)["buildings"][0]
        names = [s["name"] for s in b["storeys"]]
        assert names == ["Level 1", "Level 1 (2)", "Level 1 (3)", "Kat 4"], names
        assert list(b["clusters"][0]["storey_counts"]) == names
        sc, _ = scene(B.build(p, 0, 0, ["Level 1 (2)"]))
        assert [(s["name"], s["elevation"]) for s in sc["storeys"]] == [("Level 1 (2)", 3.0)]
        assert counts(sc)[(0, "column")] == 12
    class S:                                           # the 'Kat <k>' fallback is made unique too
        def __init__(self, i, name):
            self.i, self.Name = i, name

        def id(self):
            return self.i
    out = B._unique_names([S(1, None), S(2, "Kat 1"), S(3, ""), S(4, "Kat 3")])
    assert out == {1: "Kat 1 (2)", 2: "Kat 1", 3: "Kat 3 (2)", 4: "Kat 3"}, out


def test_slab_storey_from_its_top():
    """Each floor slab contained in the storey below its top: it is moved to the storey whose level it carries."""
    with sandbox() as d:
        m = Ifc()
        _three_storeys(m, contain_below=True)
        p = m.write(os.path.join(d, "below.ifc"))
        b = B.analyse(p)["buildings"][0]
        assert len(b["reassigned"]) == 2 and {x[2] for x in b["reassigned"]} == {"Kat 1", "Kat 2"}
        assert [len(v) for v in b["clusters"][0]["floor_slabs"].values()] == [1, 1, 1]
        sc, _ = scene(B.build(p, 0, 0, ["Kat 0", "Kat 1"]))
        assert sc["notes"]["storey_reassigned"]["count"] == 2
        for k, s in enumerate(sc["storeys"]):
            fl = [el for el in sc["elements"] if el["storey"] == k and el["role"] == "slab"]
            assert len(fl) == 1 and abs(fl[0]["z1"] - s["elevation"]) < 1e-6 and s["floor_top"] == s["elevation"]


def test_consecutive_storeys_only():
    with sandbox() as d:
        m = Ifc()
        _three_storeys(m)
        p = m.write(os.path.join(d, "three.ifc"))
        assert raises(B.build, p, 0, 0, ["Kat 0", "Kat 2"]) == "Seçilen katlar ardışık olmalı; aradaki katları da seç."
        assert B.build(p, 0, 0, ["Kat 1", "Kat 2"])


def test_model_without_storeys():
    with sandbox() as d:
        m = Ifc()
        frame(m, m.bld)
        p = m.write(os.path.join(d, "nostorey.ifc"))
        assert raises(B.analyse, p) == B.NO_STOREYS


def test_nothing_to_draw():
    """A storey whose only element is a slab under 0.05 m2: a Turkish refusal, not a numpy error."""
    with sandbox() as d:
        m = Ifc()
        s0, s1 = m.storey("Kat 0", 0.0), m.storey("Kat 1", 3.0)
        frame(m, s0)
        floor(m, s1, 0.0, 0.0, 0.1, 0.1, 3.0)
        p = m.write(os.path.join(d, "tiny.ifc"))
        assert raises(B.build, p, 0, 0, ["Kat 1"]) == B.NOTHING_TO_DRAW


# ------------------------------------------------------------------------------------------------ roles, duplicates
def test_roles_through_inheritance():
    """IfcColumnStandardCase columns count; a slab with PredefinedType LANDING is a stair."""
    with sandbox() as d:
        m = Ifc()
        for k in range(2):
            s = m.storey("Kat %d" % k, 3.0 * k)
            frame(m, s, z=3.0 * k, col="IfcColumnStandardCase")
            floor(m, s, -0.5, -0.5, 19.0, 13.0, 3.0 * k)
            m.box("IfcSlab", s, 2.0, 2.0, 3.0 * k + 1.3, 1.2, 2.0, 0.2, name="Floor 200", PredefinedType="LANDING")
        p = m.write(os.path.join(d, "stdcase.ifc"))
        c = B.analyse(p)["buildings"][0]["clusters"][0]
        assert c["kind"] == "structural" and c["storey_counts"]["Kat 0"]["column"] == 12
        assert c["storey_counts"]["Kat 0"]["stair"] == 1 and c["storey_counts"]["Kat 0"]["slab"] == 1
        sc, _ = scene(B.build(p, 0, 0, ["Kat 0", "Kat 1"]))
        assert counts(sc)[(0, "column")] == 12 and counts(sc)[(1, "column")] == 12


def test_duplicates_need_height_overlap_and_real_footprints():
    """Kept: a wall split into a lower and an upper part; two L-shaped walls that close a ring (same bounding
    rectangle). Dropped: the 0.4 m lower copy of a column. Cut, not dropped: a column of the thin storey below that
    runs through the next storey's floor (its twin there starts at that floor); it keeps the part below the twin. That
    storey is the lowest choice, so the stub is then extended down to its floor."""
    with sandbox() as d:
        m = Ifc()
        s0, s1, s2 = m.storey("Kat 0", 0.0), m.storey("Kat 1", 0.6), m.storey("Kat 2", 3.6)
        floor(m, s0, -1.0, -1.0, 20.0, 14.0, 0.0)
        floor(m, s1, -1.0, -1.0, 20.0, 14.0, 0.6)
        floor(m, s2, -1.0, -1.0, 20.0, 14.0, 3.6)
        frame(m, s2, z=3.6, h=3.0)
        m.box("IfcColumn", s0, 2.8, 2.8, 0.2, 0.4, 0.4, 3.0, name="through")      # 0.2-3.2, in the thin storey
        m.box("IfcColumn", s1, 2.8, 2.8, 0.6, 0.4, 0.4, 3.0, name="level")        # 0.6-3.6
        m.box("IfcColumn", s1, 8.8, 2.8, 0.6, 0.4, 0.4, 3.0)
        m.box("IfcColumn", s2, 5.8, 5.8, 3.2, 0.4, 0.4, 3.0, name="lower copy")   # twin of the grid column at (6, 6)
        m.box("IfcWall", s2, 1.0, 8.0, 3.6, 3.0, 0.25, 1.0, name="lower part")
        m.box("IfcWall", s2, 1.0, 8.0, 4.6, 3.0, 0.25, 2.0, name="upper part")
        L1 = [(10, 8), (14, 8), (14, 8.25), (10.25, 8.25), (10.25, 12), (10, 12)]
        L2 = [(14, 8.25), (14, 12), (10.25, 12), (10.25, 11.75), (13.75, 11.75), (13.75, 8.25)]
        m.prism("IfcWall", s2, L1, 3.6, 3.0, name="core L1")
        m.prism("IfcWall", s2, L2, 3.6, 3.0, name="core L2")
        sc, geo = scene(B.build(m.write(os.path.join(d, "dups.ifc")), 0, 0, ["Kat 0", "Kat 1", "Kat 2"]))
        names = collections.Counter(el["storey"] for el in sc["elements"] if el["role"] in B.VERTICAL)
        assert names == {0: 1, 1: 2, 2: 12 + 4}, names
        assert sc["notes"]["duplicate_vertical_elements_dropped"] == 1
        assert sc["notes"]["duplicate_vertical_across_storeys_dropped"] == 0
        assert sc["notes"]["duplicate_vertical_across_storeys_clipped"] == 1
        assert sc["notes"]["top_storey_vertical_clipped"] == 0
        assert sc["notes"]["lowest_storey_vertical_extended"] == 1
        z0s = sorted(el["z0"] for el in sc["elements"] if el["storey"] == 1 and el["role"] == "column")
        assert z0s == [0.6, 0.6]
        stub = next(el for el in sc["elements"] if el["storey"] == 0 and el["role"] == "column")
        assert (stub["z0"], stub["z1"]) == (0.0, 0.6) and abs(stub["obb"]["a"] - 0.2) < 1e-6
        own, ext = split_below(geo, stub, 0.2)
        assert abs(own_volume(own) - 0.4 * 0.4 * 0.4) < 1e-4                    # closed by its cap at 0.6 m
        assert_obb_prism(ext, stub["obb"], 0.0, 0.2)


def test_stair_twins_keep_the_stair_part():
    with sandbox() as d:
        m = Ifc()
        s = m.storey("Kat 0", 0.0)
        frame(m, s)
        floor(m, s, -0.5, -0.5, 19.0, 13.0, 0.0)
        fl = m.box("IfcStairFlight", s, 2.0, 2.0, 0.0, 1.2, 3.0, 1.5, name="Run 1")
        st = m.box("IfcMember", s, 1.9, 2.0, 0.0, 0.05, 3.0, 1.6, name="Stair:Stair 1 Stringer")
        m.aggregate("IfcStair", s, [fl, st], name="Stair 1")
        m.box("IfcBuildingElementProxy", s, 2.0, 2.0, 0.0, 1.2, 3.0, 1.5, name="Non-Monolithic Run:50mm Tread")
        m.box("IfcBuildingElementProxy", s, 1.9, 2.0, 0.0, 0.05, 3.0, 1.6, name="Stringer:Stringer - 50mm Width")
        sc, _ = scene(B.build(m.write(os.path.join(d, "stair.ifc")), 0, 0, ["Kat 0"]))
        kept = sorted(el["ifc"] for el in sc["elements"] if el["role"] in ("stair", "other"))
        assert kept == ["IfcMember", "IfcStairFlight"], kept
        assert sc["notes"]["duplicate_stair_elements_dropped"] == 2


def _thin_storey_site(m: Ifc):
    """The site model's ground floor: BODRUM KAT (-2.8 m) with columns from -2.8 to 0.2 m, the 0.6 m storey Level 1
    (0.0 m) whose columns run from 0.2 to 3.2 m, GİRİŞ (0.6 m) whose columns run from 0.6 to 3.6 m and whose floor
    lies at 0.45-0.6 m, and Level 2 (3.6 m)."""
    b, l1, gi, l2 = (m.storey("BODRUM KAT", -2.8), m.storey("Level 1", 0.0), m.storey("GİRİŞ", 0.6),
                     m.storey("Level 2", 3.6))
    floor(m, b, -1.0, -1.0, 20.0, 14.0, -2.8)
    floor(m, l1, -3.0, -3.0, 24.0, 18.0, 0.0, thick=0.21, name="Site slab")
    floor(m, gi, -1.0, -1.0, 20.0, 14.0, 0.6, thick=0.15)
    floor(m, l2, -1.0, -1.0, 20.0, 14.0, 3.6)
    frame(m, b, z=-2.8, h=3.0, beams=False)
    frame(m, l1, z=0.2, h=3.0, beams=False)
    frame(m, gi, z=0.6, h=3.0, beams=False)
    frame(m, l2, z=3.6, h=3.0, beams=False)


def test_thin_storey_columns_are_cut_not_dropped():
    """The Level 1 twins of the GİRİŞ columns are cut to stubs from the BODRUM tops (0.2 m) up to the GİRİŞ bases
    (0.6 m), so no column position is open between them. Without GİRİŞ, Level 1 is the top choice and its columns
    end at the next level (0.6 m) instead of running up to 3.2 m. Each cut column is closed by its cross-section.
    Without BODRUM KAT, Level 1 is the lowest choice and nothing drawn holds its stubs up: each is extended down to
    its floor (the site slab, 0.0 m) by its obb prism."""
    with sandbox() as d:
        m = Ifc()
        _thin_storey_site(m)
        p = m.write(os.path.join(d, "thin.ifc"))
        for names, cut_twins, cut_top, extended in ((["BODRUM KAT", "Level 1", "GİRİŞ"], 12, 0, 0),
                                                    (["Level 1", "GİRİŞ"], 12, 0, 12),
                                                    (["BODRUM KAT", "Level 1"], 0, 12, 0)):
            sc, geo = scene(B.build(p, 0, 0, names))
            k1 = names.index("Level 1")
            z0 = 0.0 if extended else 0.2
            cols = [el for el in sc["elements"] if el["role"] == "column"]
            ranges = collections.Counter((el["storey"], el["z0"], el["z1"]) for el in cols)
            assert ranges[(k1, z0, 0.6)] == 12 and not any(z1 > 0.6 for (k, _, z1) in ranges if k == k1), (names,
                                                                                                        ranges)
            if "BODRUM KAT" in names:
                assert ranges[(0, -2.8, 0.2)] == 12
            if "GİRİŞ" in names:
                assert ranges[(k1 + 1, 0.6, 3.6)] == 12
            n = sc["notes"]
            assert (n["duplicate_vertical_across_storeys_clipped"], n["top_storey_vertical_clipped"],
                    n["lowest_storey_vertical_extended"]) == (cut_twins, cut_top, extended), (names, n)
            assert n["duplicate_vertical_elements_dropped"] == 0
            for el in cols:
                if el["storey"] == k1:
                    own, ext = split_below(geo, el, 0.2)
                    assert abs(own_volume(own) - 0.4 * 0.4 * 0.4) < 1e-4
                    if extended:
                        assert_obb_prism(ext, el["obb"], 0.0, 0.2)
                    else:
                        assert not len(ext)
            if names[-1] == "Level 1":
                s = sc["storeys"][-1]
                assert (s["next_elevation"], s["soffit"]) == (0.6, 0.45), s


def test_lowest_storey_columns_reach_the_floor():
    """The lowest chosen storey stands on nothing that is drawn. Kat 1's columns and its wall start 0.2 m above its
    floor, on Kat 0's columns (as the site model's Level 1 stubs stand on the BODRUM KAT column tops). Built alone,
    each is extended down to Kat 1's floor_top by its obb prism (four sides and a bottom) appended to its own mesh:
    z0 is floor_top; z1, the obb and its own mesh stay; notes.lowest_storey_vertical_extended counts them. A column
    within 0.05 m of the floor and a member are left as they are. Built with Kat 0 below, nothing is extended."""
    with sandbox() as d:
        m = Ifc()
        s0, s1 = m.storey("Kat 0", 0.0), m.storey("Kat 1", 3.0)
        floor(m, s0, -0.5, -0.5, 19.0, 13.0, 0.0)
        floor(m, s1, -0.5, -0.5, 19.0, 13.0, 3.0)
        frame(m, s0, z=0.0, h=3.2, beams=False)                                    # up to the Kat 1 column bases
        frame(m, s1, z=3.2, h=2.8, beams=False)                                    # 0.2 m above the Kat 1 floor
        m.box("IfcWall", s1, 1.0, 8.0, 3.2, 3.0, 0.25, 2.8, name="core")
        m.box("IfcColumn", s1, 2.8, 2.8, 3.04, 0.4, 0.4, 2.96, name="near")       # within 0.05 m of the floor
        m.box("IfcMember", s1, 8.0, 2.0, 3.5, 0.2, 0.2, 0.5, name="brace")         # neither a column nor a wall
        p = m.write(os.path.join(d, "floating.ifc"))
        both, geo2 = scene(B.build(p, 0, 0, ["Kat 0", "Kat 1"]))
        alone, geo = scene(B.build(p, 0, 0, ["Kat 1"]))
        ft = alone["storeys"][0]["floor_top"]
        assert ft == 3.0 and both["storeys"][1]["floor_top"] == ft
        z0s = sorted(el["z0"] for el in alone["elements"] if el["role"] in B.VERTICAL)
        assert z0s == [ft] * 13 + [3.04], z0s
        assert alone["notes"]["lowest_storey_vertical_extended"] == 13
        before = {el["guid"]: el for el in both["elements"] if el["storey"] == 1}
        for el in alone["elements"]:
            if el["role"] == "slab":
                continue
            old = before[el["guid"]]
            assert (el["z1"], el["obb"]["a"], el["obb"]["b"], corners(el["obb"])) == \
                (old["z1"], old["obb"]["a"], old["obb"]["b"], corners(old["obb"])), el["guid"]
            own, ext = split_below(geo, el, old["z0"])
            assert abs(own_volume(own) - volume(geo2, old)) < 1e-5, el["guid"]   # its own mesh is kept whole
            if el["z0"] == old["z0"]:
                assert el["ifc"] in ("IfcColumn", "IfcMember") and old["z0"] in (3.04, 3.5) and not len(ext), el
            else:
                assert el["role"] in B.VERTICAL and (el["z0"], old["z0"]) == (ft, 3.2), el
                assert_obb_prism(ext, el["obb"], ft, old["z0"])
        assert both["notes"]["lowest_storey_vertical_extended"] == 0
        assert sorted(el["z0"] for el in both["elements"] if el["role"] in B.VERTICAL) == \
            [0.0] * 12 + [3.04] + [3.2] * 13


def test_extension_stays_in_the_plan_box():
    """An L-shaped wall turned by 135 degrees, left of everything else and starting 0.2 m above the floor: its obb
    (the L's 1 x 1 m square) reaches 0.53 m further left than the L itself. The prism under the L is that square,
    and the plan box still starts at (0, 0), now at the prism's corner."""
    with sandbox() as d:
        m = Ifc()
        s = m.storey("Kat 0", 0.0)
        floor(m, s, -0.5, -0.5, 19.0, 13.0, 0.0)
        frame(m, s, beams=False)
        c, sn = math.cos(math.radians(135.0)), math.sin(math.radians(135.0))
        L = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.25), (0.25, 0.25), (0.25, 1.0), (0.0, 1.0)]
        m.prism("IfcWall", s, [(-3.0 + x * c - y * sn, 6.0 + x * sn + y * c) for x, y in L], 0.2, 2.8, name="L core")
        sc, geo = scene(B.build(m.write(os.path.join(d, "turned.ifc")), 0, 0, ["Kat 0"]))
        assert sc["notes"]["lowest_storey_vertical_extended"] == 1 and sc["frame"]["rotation_rad"] == 0.0
        wall = next(el for el in sc["elements"] if el["role"] == "wall")
        assert (wall["z0"], wall["z1"]) == (0.0, 3.0) and abs(wall["obb"]["a"] - 0.5) < 1e-4 and \
            abs(wall["obb"]["b"] - 0.5) < 1e-4, wall
        own, ext = split_below(geo, wall, 0.2)
        assert abs(own_volume(own) - 0.4375 * 2.8) < 1e-4
        assert_obb_prism(ext, wall["obb"], 0.0, 0.2)
        assert sc["bounds"]["min"][:2] == [0.0, 0.0] and geo[:, :2].min() == 0.0
        assert ext[:, :, 0].min() == 0.0 and abs(own[:, :, 0].min() - 0.75 * math.sqrt(0.5)) < 1e-4


def test_clip_below_closes_the_section():
    """_clip_below on a box, an L-shaped and a hollow prism (all wound outwards): the part below the cut is closed,
    outwards and has the right volume (the hollow one keeps its hole); a cut above the top changes nothing."""
    import shapely
    from shapely.geometry import Polygon

    def prism(pg, z0, z1):
        V, F = [], []

        def add(*pts):
            F.append([len(V) + q for q in range(len(pts))])
            V.extend(pts)
        for g in shapely.get_parts(shapely.constrained_delaunay_triangles(pg)):
            c = np.asarray(g.exterior.coords)[:3]
            if (c[1, 0] - c[0, 0]) * (c[2, 1] - c[0, 1]) - (c[1, 1] - c[0, 1]) * (c[2, 0] - c[0, 0]) < 0:
                c = c[[0, 2, 1]]
            add(*[(x, y, z1) for x, y in c])
            add(*[(x, y, z0) for x, y in c[[0, 2, 1]]])
        for ri, ring in enumerate([pg.exterior] + list(pg.interiors)):
            cs = np.asarray(shapely.geometry.polygon.orient(Polygon(ring), 1.0 if ri == 0 else -1.0).exterior.coords)
            for (ax, ay), (bx, by) in zip(cs[:-1], cs[1:]):
                add((ax, ay, z0), (bx, by, z0), (bx, by, z1))
                add((ax, ay, z0), (bx, by, z1), (ax, ay, z1))
        return np.array(V, float), np.array(F, np.int64)

    shapes = [Polygon([(0, 0), (0.4, 0), (0.4, 0.6), (0, 0.6)]),
              Polygon([(10, 8), (14, 8), (14, 8.25), (10.25, 8.25), (10.25, 12), (10, 12)]),
              Polygon([(0, 0), (1, 0), (1, 1), (0, 1)], [[(0.2, 0.2), (0.2, 0.8), (0.8, 0.8), (0.8, 0.2)]])]
    for pg in shapes:
        v, fa = prism(pg, 0.2, 3.2)
        assert _closed(v, fa) and abs(_vol(v, fa) - 3.0 * pg.area) < 1e-9
        v2, f2 = B._clip_below(v, fa, 0.6)
        assert _closed(v2, f2) and abs(_vol(v2, f2) - 0.4 * pg.area) < 1e-9, pg.wkt
        assert (v2[:, 2].min(), v2[:, 2].max()) == (0.2, 0.6) and B._orient(v2, f2) is f2
        v3, f3 = B._clip_below(v, fa, 3.2 + 1e-12)                                 # above the top: unchanged
        assert abs(_vol(v3, f3) - 3.0 * pg.area) < 1e-9 and len(f3) == len(fa)


# ------------------------------------------------------------------------------------------------ floors
def _two_copies(m: Ifc, roof=True, own_site_slab=True):
    """A structural copy (columns and beams, its own site slab on Kat 0) and an architectural copy 80 m away
    (columns, walls, doors, every floor, a site slab, a roof on Kat 2)."""
    ss = [m.storey("Kat %d" % k, 3.0 * k) for k in range(3)]
    for k, s in enumerate(ss):
        frame(m, s, 0.0, 0.0, z=3.0 * k)
        frame(m, s, 80.0, 0.0, z=3.0 * k)
        for j in range(14):
            m.box("IfcWall", s, 81.0 + (j % 4) * 4.0, 1.0 + (j // 4) * 3.0, 3.0 * k, 2.0, 0.1, 2.5)
        m.box("IfcDoor", s, 82.0, 0.5, 3.0 * k, 0.9, 0.05, 2.1)
    if own_site_slab:
        floor(m, ss[0], -3.0, -3.0, 24.0, 18.0, 0.0, name="Site slab")
    site = floor(m, ss[0], 77.4, -3.0, 24.0, 18.0, 0.0, name="Site slab")      # 0.6 m off, as on the site model
    f1 = floor(m, ss[1], 79.5, -0.5, 19.0, 13.0, 3.0, name="Floor 1")
    f2 = floor(m, ss[2], 79.5, -0.5, 19.0, 13.0, 6.0, name="Floor 2")
    r = m.box("IfcRoof", ss[2], 79.0, -1.0, 8.5, 20.0, 14.0, 0.4, name="Basic Roof") if roof else None
    return ss, site, f1, f2, r


def test_floors_from_the_copy():
    """The copy's floors are taken where the cluster has none; its site slab is not taken over the cluster's own;
    the roof comes along."""
    with sandbox() as d:
        m = Ifc()
        _two_copies(m)
        p = m.write(os.path.join(d, "copies.ifc"))
        b = B.analyse(p)["buildings"][0]
        assert [c["kind"] for c in b["clusters"]] == ["structural", "architectural"]
        assert b["copies"][0]["offset"] == [80.0, 0.0]
        sc, _ = scene(B.build(p, 0, 0, ["Kat 0", "Kat 1", "Kat 2"]))
        n = counts(sc)
        assert (n[(0, "slab")], n[(1, "slab")], n[(2, "slab")]) == (1, 1, 2), n
        assert sc["notes"]["floor_slabs_not_borrowed"] == [{"storey": "Kat 0", "from_cluster": 1, "count": 1}]
        assert [x["storey"] for x in sc["notes"]["borrowed_floor_slabs"]] == ["Kat 1", "Kat 2"]
        assert {el["ifc"] for el in sc["elements"] if el["storey"] == 2 and el["role"] == "slab"} == {"IfcSlab",
                                                                                                   "IfcRoof"}


def test_twin_blocks_give_no_floors():
    """Two separate identical structural blocks 40 m apart, block A without a Kat 1 floor (a double-height lobby):
    they are listed as copies, but A's void does not get B's slab."""
    with sandbox() as d:
        m = Ifc()
        ss = [m.storey("Kat %d" % k, 3.0 * k) for k in range(3)]
        for k, s in enumerate(ss):
            for x0 in (0.0, 40.0):
                frame(m, s, x0, 0.0, z=3.0 * k)
                if not (x0 == 0.0 and k == 1):
                    floor(m, s, x0 - 0.5, -0.5, 19.0, 13.0, 3.0 * k)
        p = m.write(os.path.join(d, "twins.ifc"))
        b = B.public(B.analyse(p))["buildings"][0]
        assert [c["kind"] for c in b["clusters"]] == ["structural", "structural"]
        assert len(b["copies"]) == 1 and b["copies"][0]["offset"] == [40.0, 0.0]
        sc, _ = scene(B.build(p, 0, 0, ["Kat 0", "Kat 1", "Kat 2"]))
        assert sc["notes"]["borrowed_floor_slabs"] == [] and sc["notes"]["floor_slabs_not_borrowed"] == []
        n = counts(sc)
        assert (n[(0, "slab")], n[(1, "slab")], n[(2, "slab")]) == (1, 0, 1), n


def test_walkable_floor_window():
    """A storey whose only slabs lie far above its level: floor_top falls back to the level (noted), and a canopy
    1 m above a floor is an obstacle for the start, not a floor."""
    with sandbox() as d:
        m = Ifc()
        s0, s1 = m.storey("Kat 0", 0.0), m.storey("Kat 1", 3.0)
        frame(m, s0, z=0.0)
        frame(m, s1, z=3.0, beams=False)
        floor(m, s0, -0.5, -0.5, 19.0, 13.0, 0.0)
        m.box("IfcSlab", s0, 6.5, -0.5, 1.0, 12.0, 13.0, 0.2, name="Canopy")
        m.box("IfcRoof", s1, -1.0, -1.0, 5.6, 20.0, 14.0, 0.4, name="Roof")
        p = m.write(os.path.join(d, "window.ifc"))
        sc, _ = scene(B.build(p, 0, 0, ["Kat 0", "Kat 1"]))
        assert sc["storeys"][1]["floor_top"] == 3.0 and sc["notes"]["floor_top_from_elevation"] == ["Kat 1"]
        st, fr = sc["start"], sc["frame"]
        assert fr["rotation_rad"] == 0.0 and fr["world_origin"] == [-1.0, -1.0]
        assert st["x"] + fr["world_origin"][0] <= 6.5 - 0.8, st   # on the floor, clear of the canopy over x >= 6.5


# ------------------------------------------------------------------------------------------------ meshes, ids, cache
def test_inside_out_mesh_is_flipped():
    with sandbox() as d:
        m = Ifc()
        s = m.storey("Kat 0", 0.0)
        frame(m, s, beams=False)
        floor(m, s, -0.5, -0.5, 19.0, 13.0, 0.0)
        m.brep("IfcBeam", s, 1.0, 1.0, 2.4, 4.0, 0.25, 0.6, inside_out=True, name="inverted beam")
        m.brep("IfcBeam", s, 1.0, 7.0, 2.4, 4.0, 0.25, 0.6, name="outward beam")
        sc, geo = scene(B.build(m.write(os.path.join(d, "brep.ifc")), 0, 0, ["Kat 0"]))
        assert sc["notes"]["inside_out_meshes_flipped"] == 1
        for el in sc["elements"]:
            if el["role"] == "beam":
                a, nv = el["geom"]
                P = geo[a:a + nv, :3].astype(float).reshape(-1, 3, 3)
                c = P.reshape(-1, 3).mean(0)
                vol = np.einsum("ij,ij->i", P[:, 0] - c, np.cross(P[:, 1] - c, P[:, 2] - c)).sum() / 6.0
                assert vol > 0.5, (el["guid"], vol)  # 4 x 0.25 x 0.6 = 0.6 m3, outwards


def test_orient_unit():
    v = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float)
    fa = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                   [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
    assert B._orient(v, fa) is fa                      # outwards already
    inv = fa[:, [0, 2, 1]]
    assert np.array_equal(B._orient(v, inv), fa)
    both = np.r_[inv, fa + 8]                          # two cubes, one inside out
    out = B._orient(np.r_[v, v + 5], both)
    assert np.array_equal(out[:12], fa) and np.array_equal(out[12:], fa + 8)
    assert np.array_equal(B._orient(v, inv[:-1]), inv[:-1])                         # open: left as it is


def test_obb_degenerate():
    plate = np.array([[2.0, y] for y in np.linspace(0, 3, 7)])
    cx, cy, ux, uy, a, b = B._obb(plate)
    assert abs(ux) < 1e-9 and abs(uy - 1) < 1e-9 and abs(a - 1.5) < 1e-9 and b == 1e-3 and (cx, cy) == (2.0, 1.5)
    diag = np.array([[t, t] for t in np.linspace(0, 3, 5)])
    cx, cy, ux, uy, a, b = B._obb(diag)
    assert abs(a - 1.5 * math.sqrt(2)) < 1e-9 and b == 1e-3 and abs(ux - uy) < 1e-9 and ux > 0
    assert B._obb(np.array([[1.0, 1.0]]))[4:] == (1e-3, 1e-3)


def test_ids_are_stable_between_builds():
    with sandbox() as d:
        m = Ifc()
        _two_copies(m)
        p = m.write(os.path.join(d, "stable.ifc"))
        sid = B.build(p, 0, 0, ["Kat 0", "Kat 1"])
        first = scene(sid)
        B.SCENES = os.path.join(d, "scenes2")
        assert B.build(p, 0, 0, ["Kat 0", "Kat 1"]) == sid
        again = scene(sid)
        assert first[0] == again[0] and np.array_equal(first[1], again[1])


def test_scene_id_keys():
    base = B.scene_id("ab", 0, 0, ["Kat 0"], [1, 2, 3])
    assert base == B.scene_id("ab", 0, 0, ["Kat 0"], [3, 2, 1])
    assert base != B.scene_id("ab", 0, 0, ["Kat 0"], [1, 2, 4])
    saved = B.CACHE_VERSION
    B.CACHE_VERSION = saved + 1
    try:
        assert base != B.scene_id("ab", 0, 0, ["Kat 0"], [1, 2, 3])
    finally:
        B.CACHE_VERSION = saved


def test_cut_cache_is_recomputed():
    with sandbox() as d:
        m = Ifc()
        _three_storeys(m)
        p = m.write(os.path.join(d, "cache.ifc"))
        a = B.analyse(p)
        cpath = os.path.join(B.CACHE, "%s_analysis_v%d.json" % (a["sha256"], B.CACHE_VERSION))
        with open(cpath, encoding="utf-8") as fh:
            text = fh.read()
        for bad in (text[:len(text) // 2], "", '{"ifc": 1}', "\udcff"):
            with open(cpath, "w", encoding="utf-8", errors="surrogateescape") as fh:
                fh.write(bad)
            assert B.analyse(p)["buildings"] == a["buildings"]
            with open(cpath, encoding="utf-8") as fh:
                assert json.load(fh)["buildings"] == a["buildings"]
        assert os.listdir(B.CACHE) == [os.path.basename(cpath)]


# ------------------------------------------------------------------------------------------------ bim_split
def test_bim_split_synthetic():
    """bim_split on two copies with a site slab in both, a roof and slabs with openings (one slab sharing its
    storey's placement, its opening placed in the storey) and stairs: the structural model keeps its own site slab,
    gets the floors and the roof with their holes, loses the copy's emptied stairs, and is replaced only after the
    checks pass."""
    import bim_split
    with sandbox() as d:
        m = Ifc(rot_deg=30.0)
        ss, site, f1, f2, roof = _two_copies(m)
        m.opening(f1, 85.0, 3.0, 2.5, 2.0, 1.5, 1.0)                                    # relative to the slab
        m.opening(roof, 90.0, 5.0, 8.3, 1.0, 1.0, 1.0)                                  # a skylight in the roof
        sh = m.shared_slab(ss[1], 79.5, 13.0, 2.8, 19.0, 4.0, 0.2, name="Floor strip")
        m.opening(sh, 84.0, 14.0, 2.5, 1.5, 1.5, 1.0, parent=ss[1].ObjectPlacement)      # placed in the storey
        for x0 in (0.0, 80.0):
            fl = m.box("IfcStairFlight", ss[0], x0 + 2.0, 2.0, 0.0, 1.2, 3.0, 1.5, name="Run")
            m.aggregate("IfcStair", ss[0], [fl], name="Stair")
        src = m.write(os.path.join(d, "two.ifc"))
        out = os.path.join(d, "bim")
        bim_split.main(["--src", src, "--out", out])
        rec = json.load(open(os.path.join(out, "site_split.json"), encoding="utf-8"))
        assert rec["left_all_on_kept_side"] and rec["left_matches_expected"] and rec["moved_footprints_match"]
        assert rec["floor_slabs_by_storey_after"] == {"Kat 0": 1, "Kat 1": 2, "Kat 2": 2}, rec
        assert rec["aggregates_removed"] == 1 and len(rec["floors_not_moved"]) == 1
        assert sorted(os.listdir(out)) == ["site_split.json", "site_structural.ifc"]
        g = ifcopenshell.open(os.path.join(out, "site_structural.ifc"))
        assert len(g.by_type("IfcStair")) == 1 and len(g.by_type("IfcDoor")) == 0
        holes = {e.Name: len(e.HasOpenings) for e in g.by_type("IfcSlab") + g.by_type("IfcRoof")}
        assert holes == {"Site slab": 0, "Floor 1": 1, "Floor 2": 0, "Floor strip": 1, "Basic Roof": 1}, holes
        shapes = {e.Name: B.plan_shape(v, fa) for e, v, fa in B._shapes(g) if e.is_a() in ("IfcSlab", "IfcRoof")}
        assert abs(shapes["Floor 1"].area - (19.0 * 13.0 - 2.0 * 1.5)) < 1e-3       # the holes came along
        assert abs(shapes["Floor strip"].area - (19.0 * 4.0 - 1.5 * 1.5)) < 1e-3
        assert abs(shapes["Basic Roof"].area - (20.0 * 14.0 - 1.0)) < 1e-3
        cols = [B.plan_shape(v, fa).centroid for e, v, fa in B._shapes(g) if e.is_a("IfcColumn")]
        assert len(cols) == 36                                                        # the structural copy's only
        c = shapes["Floor 2"].centroid                                                # on the column grid's centre
        assert math.hypot(c.x - np.mean([p.x for p in cols]), c.y - np.mean([p.y for p in cols])) < 0.05
        a = B.public(B.analyse(os.path.join(out, "site_structural.ifc")))
        assert [c["kind"] for c in a["buildings"][0]["clusters"]] == ["structural"]
        # a failing check keeps the previous output and leaves no temp file
        before = open(os.path.join(out, "site_structural.ifc"), "rb").read()
        saved = bim_split._footprints_match
        bim_split._footprints_match = lambda *a, **k: False
        try:
            bim_split.main(["--src", src, "--out", out])
        except SystemExit as e:
            assert "refused" in str(e)
        else:
            raise AssertionError("a failed check did not refuse")
        finally:
            bim_split._footprints_match = saved
        assert open(os.path.join(out, "site_structural.ifc"), "rb").read() == before
        assert sorted(os.listdir(out)) == ["site_split.json", "site_structural.ifc"]


def test_bim_split_with_a_far_cabin():
    """The two copies plus a site cabin 300 m away: bim_split clusters as bim_scene does (the cabin is a small 'other'
    group), keeps the structural copy, takes the floors from the architectural one and removes the cabin too."""
    import bim_split
    with sandbox() as d:
        m = Ifc()
        ss, *_ = _two_copies(m)
        cabin = m.box("IfcBuildingElementProxy", ss[0], 300.0, 0.0, 0.0, 3.0, 6.0, 2.6, name="Site cabin")
        src = m.write(os.path.join(d, "cabin.ifc"))
        a = B.public(B.analyse(src))["buildings"][0]
        assert [c["kind"] for c in a["clusters"]] == ["structural", "architectural", "other"]
        out = os.path.join(d, "bim")
        bim_split.main(["--src", src, "--out", out])
        rec = json.load(open(os.path.join(out, "site_split.json"), encoding="utf-8"))
        assert [c["kind"] for c in rec["clusters"]] == ["structural", "architectural", "other"]
        assert rec["kept"] == 0 and rec["floors_from"] == 1 and rec["floors_moved"] == 3
        assert rec["left_all_on_kept_side"] and rec["left_matches_expected"] and rec["moved_footprints_match"]
        g = ifcopenshell.open(os.path.join(out, "site_structural.ifc"))
        assert not [e for e in g.by_type("IfcBuildingElementProxy") if e.GlobalId == cabin.GlobalId]
        assert [c["kind"] for c in B.public(B.analyse(os.path.join(out, "site_structural.ifc")))["buildings"][0][
            "clusters"]] == ["structural"]


def test_bim_split_keeps_its_checked_output_when_the_file_is_held_open():
    """When site_structural.ifc cannot be replaced (another program holds it open), bim_split retries, then keeps its
    checked temp files for a rename by hand and leaves the previous outputs as they were. A file released during the
    wait is replaced."""
    import threading
    import bim_split
    with sandbox() as d:
        m = Ifc()
        _two_copies(m)
        src = m.write(os.path.join(d, "two.ifc"))
        out = os.path.join(d, "bim")
        bim_split.main(["--src", src, "--out", out])
        out_ifc, out_json = os.path.join(out, "site_structural.ifc"), os.path.join(out, "site_split.json")
        saved = bim_split.REPLACE_WAIT_S, bim_split._replace
        held = []

        def stuck(s, dst):                             # a replace that never succeeds (any platform)
            return False if dst == out_ifc else saved[1](s, dst)
        try:
            for mode in ("simulated", "held open") if os.name == "nt" else ("simulated",):
                before = open(out_ifc, "rb").read(), open(out_json, "rb").read()
                bim_split.REPLACE_WAIT_S = 0.6
                if mode == "simulated":
                    bim_split._replace = stuck
                else:
                    bim_split._replace = saved[1]
                    held.append(open(out_ifc, "rb"))   # Windows: os.replace onto an open file is refused
                try:
                    bim_split.main(["--src", src, "--out", out])
                except SystemExit as e:
                    assert str(e).startswith("not replaced") and "rename" in str(e), e
                else:
                    raise AssertionError("a file that could not be replaced was reported as replaced (%s)" % mode)
                finally:
                    for fh in held:
                        fh.close()
                    held.clear()
                assert (open(out_ifc, "rb").read(), open(out_json, "rb").read()) == before
                parts = sorted(x for x in os.listdir(out) if x.endswith(".part"))
                assert len(parts) == 2 and parts[0].startswith("site_split.") and \
                    parts[1].startswith("site_structural."), parts
                g = ifcopenshell.open(os.path.join(out, parts[1]), format=".ifc")
                assert len(g.by_type("IfcColumn")) == 36
                del g
                for x in parts:                        # the lead's rename by hand, done here by the test
                    os.replace(os.path.join(out, x), out_json if x.startswith("site_split.") else out_ifc)
            if os.name == "nt":                        # released during the wait: replaced
                bim_split.REPLACE_WAIT_S, bim_split._replace = 20.0, saved[1]
                fh = open(out_ifc, "rb")
                threading.Timer(1.0, fh.close).start()
                bim_split.main(["--src", src, "--out", out])
                assert fh.closed and sorted(os.listdir(out)) == ["site_split.json", "site_structural.ifc"]
        finally:
            bim_split.REPLACE_WAIT_S, bim_split._replace = saved


def test_two_builders_of_one_scene():
    """Another process (the server, the command line, a test) placed the same scene while this build was writing:
    the build uses that scene and leaves no temporary folder; a build whose rename fails for another reason raises."""
    with sandbox() as d:
        m = Ifc()
        for k in range(2):
            s = m.storey("Kat %d" % k, 3.0 * k)
            frame(m, s, nx=4, ny=3, sp=6.0, z=3.0 * k, h=3.0)
            floor(m, s, -0.5, -0.5, 19.0, 13.0, 3.0 * k)
        path = m.write(os.path.join(d, "race.ifc"))
        saved = B.os.replace
        won = {}

        def other_builder_first(src, dst):
            if os.path.isdir(src) and not os.path.exists(dst):      # the rival's copy lands first
                import shutil
                shutil.copytree(src, dst)
                won["dst"] = dst
            return saved(src, dst)
        B.os.replace = other_builder_first
        try:
            got = B.build(path, 0, 0, ["Kat 0", "Kat 1"])
        finally:
            B.os.replace = saved
        assert won and os.path.basename(won["dst"]) == got
        assert os.path.exists(os.path.join(B.SCENES, got, "scene.json"))
        assert [x for x in os.listdir(B.SCENES) if x.endswith(".tmp")] == [], os.listdir(B.SCENES)

        def fails(_src, _dst):
            raise PermissionError(13, "held open")
        m2 = Ifc()
        s = m2.storey("Kat 0", 0.0)
        frame(m2, s, nx=4, ny=3, sp=6.0, z=0.0, h=3.0)
        floor(m2, s, -0.5, -0.5, 19.0, 13.0, 0.0)
        p2 = m2.write(os.path.join(d, "fail.ifc"))
        B.os.replace = fails
        try:
            B.build(p2, 0, 0, ["Kat 0"])
            raise AssertionError("a failed rename must raise")
        except PermissionError as e:
            assert "held open" in str(e)
        finally:
            B.os.replace = saved
        assert [x for x in os.listdir(B.SCENES) if x.endswith(".tmp")] == [], os.listdir(B.SCENES)


def _main() -> None:
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("PASS", name, flush=True)
    print("%d of %d tests passed" % (len(tests), len(tests)))


if __name__ == "__main__":
    _main()
