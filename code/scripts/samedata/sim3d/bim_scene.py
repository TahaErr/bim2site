"""bim_scene.py -- CMP 728 3D simulator: analyse an IFC (buildings, plan clusters, storeys) and build the scene
packages of CONTRACT.md for the browser.

NEW file, written 2026-11-29 for the 3D simulator that the user asked for (protocol Section 36). A tool, not a study.
Revised the same day after the import review (CACHE_VERSION 3, BUILD_VERSION 3) and after its verification
(CACHE_VERSION 4, BUILD_VERSION 4), and on 2026-11-30 for data generation (DATAGEN_PLAN.md Task 5, BUILD_VERSION 5:
the lowest choice's columns and walls reach its floor); old caches and scenes stay.

analyse(ifc) -> the buildings of the model with their plan clusters and storeys.
- Every product with geometry is tessellated once in world coordinates (metres). Its box and its storey are cached
  per file sha256 under work/out/cmp728/sim3d/cache/. The cache is written atomically (temp file, fsync,
  os.replace); a cache file that cannot be read is computed again and replaced.
- Roles follow the IFC class through inheritance (IfcColumnStandardCase is a column, and so on). Slabs that are
  landings (PredefinedType LANDING, or named as stair parts) count as stairs.
- Storeys are ordered by the world z of their level, which is also their `elevation`. A level has two sources, the
  storey placement's world z and the building's z + Elevation; one of them is chosen for the whole building (by
  which lies nearer the storeys' own columns and walls, see _storey_levels), so that a roof or foundation storey
  without columns follows the same source as the others.
- Storey names are the IFC names ('Kat <k>' for a storey without one); a repeated name gets ' (2)', ' (3)', ...,
  the first that no other storey uses.
- An element's storey is its containing storey. Slabs and beams whose top lies more than 0.5 m from that storey's
  level and within 0.5 m of another storey's level belong to that other storey (listed per building).
- A building's elements are split into plan clusters at empty plan strips of at least 5 m between element boxes,
  recursively along x and y. The strips are tried widest first, and the first that leaves at least 20 elements on
  both sides is taken. This is how the site model's two copies of the same building, structural and architectural,
  are told apart. A group of fewer than 20 elements that such a strip cuts off from the rest is a cluster of its own
  with kind 'other' (listed after the others); it is never merged with a building.
- A cluster with doors, or in which walls outnumber columns (counted through inheritance), is called
  'architectural', else 'structural'.
- Two clusters are copies when their column centres match after one plan offset: the offset is the mode of all
  pairwise centre differences (5 cm bins); at least 90 % of the smaller column count must match within 5 cm in both
  directions, and the matched columns' plan box must cover at least 80 % of one cluster's column box and 30 % of
  the other's (extra grid lines are allowed; a small grid inside a big one is no copy). Two identical separate
  blocks are copies too; they are listed, but give each other no floors (see build).

build(ifc, building, cluster, storeys) -> a scene id. It writes work/out/cmp728/sim3d/scenes/<id>/scene.json and
geometry.bin for the chosen storeys of one cluster. The storeys must be consecutive in the building's order.
- **What goes in.** The structural elements of those storeys: columns, walls, beams, slabs, stairs and structural
  others. The beams and slabs of the storey right above the top choice are added too, with storey index n, because
  they are that storey's ceiling. The top choice's columns and walls are cut at the level of the IFC storey above
  (when there is one), so that none stands in a storey that is not drawn.
- **Base.** The lowest choice stands on nothing that is drawn. Its columns and walls that start more than 0.05 m
  above its floor_top (the site model's Level 1 stubs start at 0.2 m, on the BODRUM KAT column tops) are extended
  down to floor_top by their obb prism: its four sides and its bottom are appended to the element's mesh, whose own
  triangles and obb stay.
- **Floors from a copy.** A slab-role element of a copy of the other kind (the architectural model of a structural
  cluster, or the other way round; floor_copies) is moved onto the chosen cluster by the copies' offset and taken
  (IfcRoof included), unless the cluster's own slab-role elements on the same storey cover more than half of its
  plan area (borrowed_floors). bim_split.py uses the same two rules.
- **Excluded.** Window trims, muntins, rails, doors, windows, openings and furniture.
- **Duplicates.** Vertical elements of the same or adjacent storeys whose real plan footprints overlap with IoU > 0.6
  and whose z ranges overlap by more than half of the shorter: the one whose base lies nearest its storey's floor_top
  is kept. Across storeys a lower-storey twin that starts below the kept one is not dropped but cut at the kept
  one's base, so the column below still reaches up to it. Stair and other elements that repeat another within 2 cm
  (plan box and z range): the IfcStair part is kept.
- **Cuts.** A cut keeps the mesh below a level and closes it there with its cross-section (_clip_below).
- **Floors.** A storey's floor_top is the highest top of its slabs within 0.30 m of its elevation (else the
  elevation, noted); only those slabs are its walkable floor.
- **Frame.** The plan is rotated so that the columns' and walls' main grid runs along +x, and moved to start at
  (0, 0). z stays the IFC world z.
- **Element data.**
  - Elements are ordered by (storey, role, GlobalId, part), so ids are stable from build to build.
  - Meshes: non-indexed triangles with flat normals and box-projected uv in metres; a closed part wound inside out
    is turned outwards.
  - Vertical and linear elements carry a minimum-area plan rectangle (obb).
  - Slabs carry their plan polygon with holes. A slab of several parts gets one entry per part; only the first
    entry carries the mesh.

Reads only the IFC given. Writes only under work/out/cmp728/sim3d/ (cache/ and scenes/).

CLI (checks): PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim3d/bim_scene.py analyse <ifc>
              PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim3d/bim_scene.py build <ifc> <building> <cluster> <storey> ...
              PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim3d/bim_scene.py twin <base_id> [--drawing PATH] [--shift DX,DY] [--storeys 1,2]

twin(base_id, drawing) -> a twin scene id (added 2026-11-30, TWIN_DESIGN.md section 5.2, TWIN_VERSION 1). It derives
a scene package from an existing one: on the twin storeys the drawing's target rectangles replace the BIM's columns
(one each, or it refuses) and the IfcWall elements are dropped. It reads the base package and the drawing, and writes
only scenes/<twin id>/.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import multiprocessing
import os
import re
import shutil
import sys
import tempfile
import time

import numpy as np
import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.element as UE
import ifcopenshell.util.placement as UP
import ifcopenshell.util.unit as UU
import shapely
from shapely.geometry import MultiPoint, Point, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "work", "out", "cmp728", "sim3d")
CACHE, SCENES = os.path.join(OUT, "cache"), os.path.join(OUT, "scenes")
FORMAT = "cmp728-sim3d-scene/1"
CACHE_VERSION = 4                                   # bump when the analysis content changes (old caches stay)
GAP_M, MIN_CLUSTER = 5.0, 20
COPY_TOL_M, COPY_MATCH = 0.05, 0.9                  # copies: columns matched within 5 cm, at least 90 % of them
COPY_EXTENT = (0.8, 0.3)                            # copies: the matched columns' plan box covers >= 80 % of one
                                                    # cluster's column box and >= 30 % of the other's
DUP_IOU, DUP_Z = 0.6, 0.5                           # duplicate vertical elements: plan IoU and z overlap above these
CLIP_MIN_M = 0.05                                   # vertical elements are cut only with this much on both sides
TWIN_M = 0.02                                       # duplicate stair/other elements: plan box and z range within 2 cm
FLOOR_TOL_M = 0.30                                  # a slab is a storey's floor within this of floor_top (vehicles.js)
REASSIGN_M = 0.5                                    # slabs and beams: storey by their top, see analyse()
BORROW_OVERLAP = 0.5                                # floors from a copy: refused above this share of their area
BAND = (0.05, 1.6)                                  # the ground vehicle's obstacle band above floor_top (m)
MIN_SLAB_M2 = 0.05                                  # slab parts below this plan area are dropped
ROLES = (("IfcColumn", "column"), ("IfcWall", "wall"), ("IfcBeam", "beam"), ("IfcSlab", "slab"), ("IfcRoof", "slab"),
         ("IfcStairFlight", "stair"), ("IfcStair", "stair"), ("IfcRampFlight", "stair"), ("IfcRamp", "stair"),
         ("IfcFooting", "other"), ("IfcPile", "other"), ("IfcMember", "other"), ("IfcPlate", "other"),
         ("IfcBuildingElementProxy", "other"))         # in order; the first class the element is_a() decides
ROLE_NAMES = ("column", "wall", "beam", "slab", "stair", "other")
STAIR_NAME = re.compile(r"\b(run|landing|stair|merdiven|sahanl)", re.I)
NOT_STRUCTURE = re.compile(r"(muntin|trim|window|pencere|rail|baluster|handrail|korkuluk|door|kap[ıi]|furniture)",
                           re.I)
VERTICAL, HORIZONTAL = ("column", "wall"), ("beam", "slab")
NO_STOREYS = "Bu modelde kat bilgisi yok; katları olan bir IFC yükle."
NOTHING_TO_DRAW = "Seçilen katlarda çizilecek yapı elemanı yok."


class UserError(ValueError):
    """A refusal whose message is plain Turkish and may be shown to the user as it is (server.py passes only these on)."""


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(path: str) -> str:
    try:
        return os.path.relpath(path, ROOT).replace("\\", "/")
    except ValueError:
        return path.replace("\\", "/")


def _predefined(e) -> str | None:
    try:
        return UE.get_predefined_type(e)
    except Exception:
        return getattr(e, "PredefinedType", None)


def role_of(e) -> str | None:
    """Structural role of an IFC product, or None if it is not part of the structure the simulator draws. The class
    is matched through inheritance (ROLES, in order). Slabs that are landings (PredefinedType LANDING, or named as
    stair parts, the landings of an assembled stair) count as stairs, not as floor slabs."""
    r = next((role for cls, role in ROLES if e.is_a(cls)), None)
    if r is None:
        return None
    name = "%s %s" % (getattr(e, "ObjectType", "") or "", getattr(e, "Name", "") or "")
    if r == "other":
        if NOT_STRUCTURE.search(name):
            return None
        if STAIR_NAME.search(name):
            return "stair"
    if r == "slab" and (STAIR_NAME.search(name) or (e.is_a("IfcSlab") and _predefined(e) == "LANDING")):
        return "stair"
    return r


def kind_class(e) -> str | None:
    """'door', 'wall' or 'column' (through inheritance), the classes the cluster kind rule counts; else None."""
    for cls, k in (("IfcDoor", "door"), ("IfcWall", "wall"), ("IfcColumn", "column")):
        if e.is_a(cls):
            return k
    return None


def cluster_kind(counts) -> str:
    """'architectural' if the counts of kind_class() hold a door or more walls than columns, else 'structural'."""
    return "architectural" if counts.get("door", 0) > 0 or counts.get("wall", 0) > counts.get("column", 0) \
        else "structural"


def storey_of(e):
    """The building storey an element belongs to by containment (through aggregates and spaces); a storey inside a
    storey counts as the outer one. None if it is not in a storey."""
    s = UE.get_container(e, ifc_class="IfcBuildingStorey")
    while s is not None:
        p = UE.get_aggregate(s)
        if p is None or not p.is_a("IfcBuildingStorey"):
            return s
        s = p
    return None


def _settings():
    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    return s


def _shapes(f, include=None):
    """Yield (element, vertices (n, 3), faces (m, 3)) in world metres for every product with geometry."""
    kw = {"include": include} if include is not None else {}
    it = ifcopenshell.geom.iterator(_settings(), f, max(1, multiprocessing.cpu_count() - 2), **kw)
    if not it.initialize():
        return
    while True:
        sh = it.get()
        v = np.asarray(sh.geometry.verts, float).reshape(-1, 3)
        fa = np.asarray(sh.geometry.faces, np.int64).reshape(-1, 3)
        if len(v) and len(fa):
            yield f.by_id(sh.id), v, fa
        if not it.next():
            break


def _write_json(path: str, obj, **kw) -> None:
    """Write JSON atomically: a temp file in the same folder, flushed and fsynced, then os.replace onto path."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, **kw)
            fh.flush()
            os.fsync(fh.fileno())
        for _ in range(20):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:                    # Windows: a reader holds the old file open for a moment
                time.sleep(0.05)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


# ------------------------------------------------------------------------------------------------ analysis
def _cut(boxes: np.ndarray, idx: np.ndarray):
    """The cut of one cluster: (part, rest, 'split') at the widest empty plan strip >= GAP_M between element boxes
    that leaves >= MIN_CLUSTER elements on both sides; else (small part, rest, 'small') at the widest such strip
    that cuts off fewer than MIN_CLUSTER elements from at least MIN_CLUSTER; else None."""
    n = len(idx)
    gaps = []
    for ax in (0, 1):
        lo, hi = boxes[idx, ax], boxes[idx, ax + 3]
        order = np.argsort(lo, kind="stable")
        g = lo[order][1:] - np.maximum.accumulate(hi[order])[:-1]   # next box start minus running max end
        for k in np.flatnonzero(g >= GAP_M):
            gaps.append((-float(g[k]), ax, int(k), order))
    gaps.sort(key=lambda t: t[:3])
    for _, ax, k, order in gaps:
        if min(k + 1, n - k - 1) >= MIN_CLUSTER:
            return idx[order[:k + 1]], idx[order[k + 1:]], "split"
    for _, ax, k, order in gaps:
        a, b = order[:k + 1], order[k + 1:]
        small, big = (a, b) if len(a) < len(b) else (b, a)
        if len(big) >= MIN_CLUSTER:
            return idx[small], idx[big], "small"
    return None


def _clusters(boxes: np.ndarray, idx: np.ndarray) -> list[tuple[np.ndarray, bool]]:
    """Plan clusters of element indices: recursive splits at empty plan strips >= GAP_M between the element boxes
    (boxes: n x 6, min xyz then max xyz), see _cut. Returns [(indices, small)]: the clusters by mean centre (x, then
    y), then the small cut-off groups the same way."""
    done, small, todo = [], [], [np.asarray(idx)]
    while todo:
        cur = todo.pop()
        cut = _cut(boxes, cur) if len(cur) > MIN_CLUSTER else None
        if cut is None:
            done.append(cur)
        elif cut[2] == "split":
            todo += [cut[0], cut[1]]
        else:
            small.append(cut[0])
            todo.append(cut[1])
    c = (boxes[:, :2] + boxes[:, 3:5]) / 2.0

    def key(q):
        return float(c[q, 0].mean()), float(c[q, 1].mean())

    return [(q, False) for q in sorted(done, key=key)] + [(q, True) for q in sorted(small, key=key)]


def _world_z(product, scale: float) -> float | None:
    pl = getattr(product, "ObjectPlacement", None)
    if pl is None:
        return None
    try:
        return float(UP.get_local_placement(pl)[2, 3]) * scale
    except Exception:                                   # not an IfcLocalPlacement chain
        return None


def _storey_levels(storeys: list, bld, scale: float, bases: dict, other_bases: dict) -> dict:
    """{storey id: world z (m) of its level, in the geometry's frame}. Each storey has two candidates: its placement's
    world z, and the building's world z + Elevation (optional, relative to the building). The source is chosen once
    for the whole building, by vote: every storey whose two candidates differ by more than 1 cm and which has columns
    or walls of its own (bases: {storey id: their base z}) votes for the candidate nearer their median base. When no
    storey votes so, the storeys vote by the bases of all their elements (other_bases). The majority wins; a tie, or
    no vote at all, means the placement. Each storey then takes the winning source, the other one where the winner is
    missing, and the median base of its elements where both are."""
    zb = _world_z(bld, scale) or 0.0
    cand = {s.id(): (_world_z(s, scale), None if s.Elevation is None else zb + float(s.Elevation) * scale)
            for s in storeys}

    def votes(by):
        n = [0, 0]
        for s in storeys:
            zp, ze = cand[s.id()]
            b = by.get(s.id())
            if zp is not None and ze is not None and abs(zp - ze) > 0.01 and b:
                m = float(np.median(b))
                n[0 if abs(zp - m) <= abs(ze - m) else 1] += 1
        return n

    n = votes(bases)
    if not any(n):
        n = votes(other_bases)
    src = 1 if n[1] > n[0] else 0
    out = {}
    for s in storeys:
        c = cand[s.id()]
        z = c[src] if c[src] is not None else c[1 - src]
        if z is None:
            b = bases.get(s.id()) or other_bases.get(s.id())
            z = float(np.median(b)) if b else 0.0
        out[s.id()] = float(z)
    return out


def _unique_names(storeys: list) -> dict:
    """Storey id -> the name shown and chosen by: the IFC name ('Kat <k>' when it has none). A name already taken gets
    ' (2)', ' (3)' and so on, the first that is free; the first storey of a name keeps it, and a suffixed name never
    takes the name of another storey of the IFC."""
    named = [s.Name if (s.Name or "").strip() else None for s in storeys]
    first = {}
    for k, nm in enumerate(named):
        if nm is not None:
            first.setdefault(nm, k)
    used, out = set(first), {}
    for k, s in enumerate(storeys):
        nm = named[k]
        if nm is not None and first[nm] == k:
            out[s.id()] = nm
            continue
        base = nm if nm is not None else "Kat %d" % (k + 1)
        name, i = base, 2
        while name in used:
            name, i = "%s (%d)" % (base, i), i + 1
        used.add(name)
        out[s.id()] = name
    return out


_CACHE_KEYS = ("ifc", "sha256", "schema", "unit_scale", "buildings", "seconds", "n_elements")
_BUILDING_KEYS = ("index", "name", "guid", "copies", "storeys", "clusters", "storey_ids", "reassigned", "in_storeys")
_CLUSTER_KEYS = ("index", "kind", "n", "types", "box_min", "box_max", "storey_counts", "ids", "floor_slabs")


def _read_cache(path: str, digest: str) -> dict | None:
    """The cached analysis, or None when it is missing or cannot be used (cut short, not JSON, keys missing)."""
    try:
        with open(path, encoding="utf-8") as fh:
            out = json.load(fh)
        ok = (isinstance(out, dict) and all(k in out for k in _CACHE_KEYS) and out["sha256"] == digest and
              all(isinstance(b, dict) and all(k in b for k in _BUILDING_KEYS) and
                  len(b["storey_ids"]) == len(b["storeys"]) and
                  all(all(k in s for k in ("index", "name", "elevation")) for s in b["storeys"]) and
                  all(isinstance(c, dict) and all(k in c for k in _CLUSTER_KEYS) for c in b["clusters"])
                  for b in out["buildings"]))
        return out if ok else None
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, AttributeError, KeyError):   # JSONDecodeError, UnicodeDecodeError, ...
        return None


def analyse(ifc_path: str) -> dict:
    """Buildings, plan clusters and storeys of an IFC (cached by sha256). Raises UserError for a model that has no
    element with geometry, or none in a storey."""
    digest = sha256(ifc_path)
    os.makedirs(CACHE, exist_ok=True)
    cpath = os.path.join(CACHE, "%s_analysis_v%d.json" % (digest, CACHE_VERSION))
    out = _read_cache(cpath, digest)
    if out is None:
        out = _analyse(ifc_path, digest)
        try:
            _write_json(cpath, out)
        except OSError:                                # no cache this time (disk full, say); the result stands
            pass
    if not out["n_elements"]:
        raise UserError("Bu modelde çizilecek eleman yok.")
    if not any(b["in_storeys"] for b in out["buildings"]):
        raise UserError(NO_STOREYS)
    return out


def _analyse(ifc_path: str, digest: str) -> dict:
    t0 = time.perf_counter()
    f = ifcopenshell.open(ifc_path)
    scale = float(UU.calculate_unit_scale(f))
    rows = []
    for e, v, _ in _shapes(f):
        st = storey_of(e)
        b = UE.get_container(e, ifc_class="IfcBuilding")
        rows.append({"id": int(e.id()), "cls": e.is_a(), "kc": kind_class(e), "role": role_of(e),
                     "sid": int(st.id()) if st is not None else None,
                     "building": int(b.id()) if b is not None else None,
                     "box": [float(x) for x in np.r_[v.min(0), v.max(0)]]})
    rows.sort(key=lambda r: r["id"])                   # the iterator's order varies from run to run
    buildings = []
    for bi, bld in enumerate(f.by_type("IfcBuilding")):
        mine = [r for r in rows if r["building"] == bld.id()]
        if not mine:
            continue
        storeys = [o for r in (bld.IsDecomposedBy or []) for o in r.RelatedObjects if o.is_a("IfcBuildingStorey")]
        sids = {s.id() for s in storeys}
        for r in mine:
            if r["sid"] not in sids:
                r["sid"] = None
        vb, ob = collections.defaultdict(list), collections.defaultdict(list)   # base z: columns and walls; all
        for r in mine:
            if r["sid"] is not None:
                ob[r["sid"]].append(r["box"][2])
                if r["role"] in VERTICAL:
                    vb[r["sid"]].append(r["box"][2])
        zs = _storey_levels(storeys, bld, scale, vb, ob)
        storeys = [s for _, _, s in sorted((zs[s.id()], k, s) for k, s in enumerate(storeys))]
        names = _unique_names(storeys)
        reassigned = []                                # slabs and beams that carry another storey's floor
        for r in mine:
            if r["role"] in HORIZONTAL and r["sid"] is not None and abs(r["box"][5] - zs[r["sid"]]) > REASSIGN_M:
                d, k = min((abs(r["box"][5] - zs[s.id()]), k) for k, s in enumerate(storeys))
                if d <= REASSIGN_M and storeys[k].id() != r["sid"]:
                    reassigned.append([r["id"], names[r["sid"]], names[storeys[k].id()]])
                    r["sid"] = storeys[k].id()
        B = np.array([r["box"] for r in mine], float)
        clusters = []
        for ci, (idx, small) in enumerate(_clusters(B, np.arange(len(mine)))):
            sel = [mine[i] for i in idx]
            types = collections.Counter(r["cls"] for r in sel)
            kind = "other" if small else cluster_kind(collections.Counter(r["kc"] for r in sel if r["kc"]))
            per = collections.Counter((r["sid"], r["role"]) for r in sel if r["role"] and r["sid"] is not None)
            clusters.append({"index": ci, "kind": kind, "n": len(sel),
                             "types": dict(sorted(types.items(), key=lambda t: (-t[1], t[0]))),
                             "box_min": [round(float(x), 2) for x in B[idx, :3].min(0)],
                             "box_max": [round(float(x), 2) for x in B[idx, 3:].max(0)],
                             "storey_counts": {names[s.id()]: {role: per.get((s.id(), role), 0) for role in ROLE_NAMES}
                                               for s in storeys},
                             "ids": [r["id"] for r in sel],
                             "floor_slabs": {names[s.id()]: [r["id"] for r in sel if r["sid"] == s.id() and
                                                             r["role"] == "slab"] for s in storeys}})
        copies = _copies(mine, [c["ids"] for c in clusters], skip={c["index"] for c in clusters if c["kind"] == "other"})
        buildings.append({"index": bi, "name": bld.Name or "", "guid": bld.GlobalId, "copies": copies,
                          "storeys": [{"index": k, "name": names[s.id()], "elevation": round(zs[s.id()], 4)}
                                      for k, s in enumerate(storeys)],
                          "clusters": clusters, "storey_ids": [int(s.id()) for s in storeys],
                          "reassigned": reassigned, "in_storeys": sum(1 for r in mine if r["sid"] is not None)})
    return {"ifc": rel(ifc_path), "sha256": digest, "schema": f.schema, "unit_scale": scale,
            "buildings": buildings, "seconds": round(time.perf_counter() - t0, 1), "n_elements": len(rows)}


def _column_centres(by_id: dict, ids: list) -> np.ndarray:
    P = [((b[0] + b[3]) / 2.0, (b[1] + b[4]) / 2.0) for i in ids if by_id[i].get("kc") == "column"
         for b in (by_id[i]["box"],)]
    return np.unique(np.round(np.array(P, float), 2), axis=0) if P else np.zeros((0, 2))


def _nearest(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each point of P: the index of the nearest point of Q and its distance (brute force, in blocks)."""
    j, d = np.zeros(len(P), np.int64), np.full(len(P), np.inf)
    if not len(P) or not len(Q):
        return j, d
    step = max(1, int(4e6 // len(Q)))
    for s in range(0, len(P), step):
        d2 = ((P[s:s + step, None, :] - Q[None, :, :]) ** 2).sum(-1)
        j[s:s + step] = d2.argmin(1)
        d[s:s + step] = np.sqrt(d2.min(1))
    return j, d


def _vote_offset(A: np.ndarray, Bc: np.ndarray) -> np.ndarray:
    """The plan offset that carries most points of A onto points of Bc: the mode of all pairwise differences in
    COPY_TOL_M bins (four grids staggered by half a bin, so that one cluster of votes is never split by a bin edge),
    as the median of the differences in the winning bin."""
    k = max(1, int(math.ceil(len(A) * len(Bc) / 2e6)))  # at most about 2 million votes
    D = (Bc[None, :, :] - A[::k, None, :]).reshape(-1, 2)
    best = None
    for sx, sy in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)):
        kx = np.floor(D[:, 0] / COPY_TOL_M + sx).astype(np.int64)
        ky = np.floor(D[:, 1] / COPY_TOL_M + sy).astype(np.int64)
        key = (kx - kx.min()) * (int(ky.max() - ky.min()) + 1) + (ky - ky.min())
        u, cnt = np.unique(key, return_counts=True)
        j = int(np.argmax(cnt))
        if best is None or cnt[j] > best[0]:
            best = (int(cnt[j]), np.median(D[key == u[j]], axis=0))
    return best[1]


def _box_area(P: np.ndarray) -> float:
    """Plan area of the bounding box of points, each side at least 1 m (a single row of columns still has an area)."""
    w, h = P.max(0) - P.min(0)
    return max(float(w), 1.0) * max(float(h), 1.0)


def _copies(rows: list, cluster_ids: list, skip=()) -> list:
    """Pairs of clusters that are plan copies of each other: their unique column centres match after one
    translation. The offset is voted over all pairwise differences (_vote_offset). A pair counts when both have at
    least 10 columns, at least COPY_MATCH of the smaller count match within COPY_TOL_M in both directions (a + offset
    onto b, and b - offset onto a), and the matched columns span most of both grids: their plan box covers at least
    COPY_EXTENT[0] of one cluster's column box and COPY_EXTENT[1] of the other's. So a copy may have extra grid lines
    (three extra rows on a 7 x 3 grid still count), while a small grid that fits inside a big one is no copy. Returns
    [{a, b, offset, matched, of}] with offset = centre(b) - centre(a) in world metres (the median displacement of the
    matched columns); clusters in skip are left out. Two separate identical blocks count as copies too; build() takes
    floors only from a copy of the other kind (floor_copies)."""
    by_id = {r["id"]: r for r in rows}
    cols = [None if ci in skip else _column_centres(by_id, ids) for ci, ids in enumerate(cluster_ids)]
    out = []
    for a in range(len(cols)):
        for b in range(a + 1, len(cols)):
            A, Bc = cols[a], cols[b]
            if A is None or Bc is None:
                continue
            na, nb = len(A), len(Bc)
            if min(na, nb) < 10:
                continue
            off = _vote_offset(A, Bc)
            ja, da = _nearest(A + off, Bc)
            ma, mb = da <= COPY_TOL_M, _nearest(Bc - off, A)[1] <= COPY_TOL_M
            need = COPY_MATCH * min(na, nb)
            if ma.sum() < need or mb.sum() < need:
                continue
            lo, hi = sorted((_box_area(A[ma]) / _box_area(A), _box_area(Bc[mb]) / _box_area(Bc)))
            if hi < COPY_EXTENT[0] or lo < COPY_EXTENT[1]:
                continue
            off = off + np.median(Bc[ja[ma]] - (A[ma] + off), axis=0)   # the matched columns' median displacement
            out.append({"a": a, "b": b, "offset": [round(float(off[0]), 4), round(float(off[1]), 4)],
                        "matched": int(ma.sum()), "of": int(na)})
    return out


def public(analysis: dict) -> dict:
    """The analysis without the internal lists (element ids, storey ids, reassignments): what the page needs."""
    drop_c, drop_b = ("ids", "floor_slabs"), ("storey_ids", "reassigned", "in_storeys")
    return {**{k: v for k, v in analysis.items() if k not in ("buildings", "n_elements")},
            "buildings": [{**{k: v for k, v in b.items() if k != "clusters" and k not in drop_b},
                           "clusters": [{k: v for k, v in c.items() if k not in drop_c} for c in b["clusters"]]}
                          for b in analysis["buildings"]]}


# ------------------------------------------------------------------------------------------------ scene
def _main_angle(obbs: list[tuple]) -> float:
    """Main grid direction from element rectangles: the circular mean of 4 x the long-side angles, / 4."""
    if not obbs:
        return 0.0
    a = np.array([math.atan2(uy, ux) for (_, _, ux, uy, _, _) in obbs])
    w = np.array([2.0 * A * 2.0 * B for (_, _, _, _, A, B) in obbs])
    return float(math.atan2(float((w * np.sin(4 * a)).sum()), float((w * np.cos(4 * a)).sum())) / 4.0)


def _obb(xy: np.ndarray) -> tuple:
    """(cx, cy, ux, uy, a, b) of the minimum-area rectangle of 2D points, u along the long side, a >= b >= 1 mm.
    Collinear points (or a single point): u is their principal direction and a their half length along it."""
    xy = np.asarray(xy, float)
    r = MultiPoint(xy).minimum_rotated_rectangle
    if r.geom_type == "Polygon" and r.area > 0:
        p = np.asarray(r.exterior.coords, float)[:4]
        e1, e2 = p[1] - p[0], p[2] - p[1]
        l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
        u, a, b = (e1 / l1, l1 / 2, l2 / 2) if l1 >= l2 else (e2 / l2, l2 / 2, l1 / 2)
        c = p.mean(0)
    else:                                              # degenerate: a line or a point
        c0 = xy.mean(0)
        Q = xy - c0
        u = np.array([1.0, 0.0])
        if len(Q) > 1 and float(np.abs(Q).max()) > 0:
            wv, V = np.linalg.eigh(Q.T @ Q)
            u = V[:, int(np.argmax(wv))]
        vv = np.array([-u[1], u[0]])
        t, s = Q @ u, Q @ vv
        a, b = (float(t.max() - t.min()) / 2, float(s.max() - s.min()) / 2)
        c = c0 + u * (t.max() + t.min()) / 2 + vv * (s.max() + s.min()) / 2
    b = max(float(b), 1e-3)
    a = max(float(a), b)
    if u[0] < -1e-9 or (abs(u[0]) <= 1e-9 and u[1] < 0):
        u = -u
    return float(c[0]), float(c[1]), float(u[0]), float(u[1]), float(a), float(b)


def _vertex_labels(F: np.ndarray, n: int) -> np.ndarray:
    """Connected components of a triangle mesh: per vertex, the smallest vertex index of its component."""
    lab = np.arange(n)
    while True:
        m = lab[F].min(1)
        new = lab.copy()
        for j in range(3):
            np.minimum.at(new, F[:, j], m)
        while True:                                    # pointer jumping
            nn = new[new]
            if np.array_equal(nn, new):
                break
            new = nn
        if np.array_equal(new, lab):
            return lab
        lab = new


def _orient(v: np.ndarray, fa: np.ndarray) -> np.ndarray:
    """Faces with every closed part turned outwards. A part (connected through vertices welded at 0.1 mm) is closed
    when each of its directed edges appears once and its reverse once; if its signed volume is negative, it is
    inside out and its triangles are flipped. Open or inconsistent parts are left as they are. Returns fa itself when
    nothing is flipped."""
    if len(fa) < 4:
        return fa
    _, w = np.unique(np.round(v / 1e-4).astype(np.int64), axis=0, return_inverse=True)
    w = np.asarray(w).reshape(-1)
    F = w[fa]
    nv = int(w.max()) + 1
    tl = _vertex_labels(F, nv)[F[:, 0]]
    flip = np.zeros(len(fa), bool)
    for c in np.unique(tl):
        sel = np.flatnonzero(tl == c)
        T = F[sel]
        nd = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
        T = T[nd]
        if len(T) < 4:
            continue
        e0, e1 = T.reshape(-1), T[:, [1, 2, 0]].reshape(-1)
        code = e0 * nv + e1
        u = np.unique(code)
        if len(u) != len(code) or not np.isin(e1 * nv + e0, u).all():
            continue
        P = v[fa[sel[nd]]]
        c0 = P.reshape(-1, 3).mean(0)
        vol = float(np.einsum("ij,ij->i", P[:, 0] - c0, np.cross(P[:, 1] - c0, P[:, 2] - c0)).sum()) / 6.0
        if vol < 0:
            flip[sel] = True
    if not flip.any():
        return fa
    out = fa.copy()
    out[flip] = out[flip][:, [0, 2, 1]]
    return out


def _polygonal(g):
    """The polygonal part of a geometry (shapely), made valid; an empty polygon if it has none."""
    parts = [p for p in shapely.get_parts(shapely.make_valid(g)) if p.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts) if parts else Polygon()


def _section(P: np.ndarray, edges: list):
    """The plan region bounded by directed cut edges [(start, end)] (indices into P), loops combined even-odd (a
    hollow section keeps its hole); None when the edges do not close into loops."""
    def key(i):
        return int(round(float(P[i, 0]) * 1e6)), int(round(float(P[i, 1]) * 1e6))

    nxt, xy = collections.defaultdict(list), {}
    for s, e in edges:
        if s is None or e is None:
            return None
        ks, ke = key(s), key(e)
        if ks != ke:
            nxt[ks].append(ke)
            xy[ks], xy[ke] = P[s, :2], P[e, :2]
    region = Polygon()
    for k0 in list(nxt):
        while nxt[k0]:
            loop, k = [k0], nxt[k0].pop()
            while k != k0:
                if not nxt[k]:
                    return None                        # an open chain: the mesh is not closed here
                loop.append(k)
                k = nxt[k].pop()
            if len(loop) >= 3:
                region = region.symmetric_difference(_polygonal(Polygon([xy[q] for q in loop])))
    return region


def _clip_below(v: np.ndarray, fa: np.ndarray, zc: float) -> tuple[np.ndarray, np.ndarray]:
    """The part of a triangle mesh at or below the plane z = zc, closed by a cap at zc. fa is wound outwards (as
    _orient leaves a closed part). Triangles that cross the plane are cut along it. The cap is the cross-section,
    from the loops of the cut edges (_section), triangulated (constrained Delaunay) and facing up; when the cut edges
    do not close (an open mesh), the plan footprint of the part kept is used instead. Returns (vertices, faces) with
    only the vertices used (no face if nothing lies below zc)."""
    v = np.asarray(v, float)
    fa = np.asarray(fa, np.int64)
    ins = v[:, 2] - zc <= 1e-9
    n_in = ins[fa].sum(1)
    pts, faces, edges = [], [fa[n_in == 3]], []

    def cut(i, j):                                     # the point at zc on the edge from i (kept) to j (cut away)
        p = v[i] + (zc - v[i, 2]) / (v[j, 2] - v[i, 2]) * (v[j] - v[i])
        p[2] = zc
        pts.append(p)
        return len(v) + len(pts) - 1

    for t in fa[(n_in == 1) | (n_in == 2)]:
        poly, leave, enter = [], None, None
        for m in range(3):
            a, b = int(t[m]), int(t[(m + 1) % 3])
            if ins[a]:
                poly.append(a)
                if not ins[b]:
                    leave = cut(a, b)
                    poly.append(leave)
            elif ins[b]:
                enter = cut(b, a)
                poly.append(enter)
        faces += [np.array([[poly[0], poly[q], poly[q + 1]]]) for q in range(1, len(poly) - 1)]
        edges.append((enter, leave))                   # the cap runs along the cut edge the other way round
    P = np.vstack([v] + ([np.array(pts)] if pts else []))
    F = np.vstack(faces)
    if not len(F):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    region = _section(P, edges)
    if region is None:
        region = plan_shape(P, F)
    caps = []
    if not region.is_empty and region.area > 1e-8:
        for g in shapely.get_parts(shapely.constrained_delaunay_triangles(region)):
            c = np.asarray(g.exterior.coords, float)[:3]
            if (c[1, 0] - c[0, 0]) * (c[2, 1] - c[0, 1]) - (c[1, 1] - c[0, 1]) * (c[2, 0] - c[0, 0]) < 0:
                c = c[[0, 2, 1]]                       # counter-clockwise from above: the cap faces up
            caps.append(c)
    if caps:
        C = np.concatenate(caps)
        F = np.vstack([F, len(P) + np.arange(len(C)).reshape(-1, 3)])
        P = np.vstack([P, np.c_[C, np.full(len(C), float(zc))]])
    used = np.unique(F)
    remap = np.full(len(P), -1, np.int64)
    remap[used] = np.arange(len(used))
    return P[used], remap[F]


def _prism_below(o: tuple, z0: float, z1: float) -> tuple[np.ndarray, np.ndarray]:
    """The prism of a plan rectangle o (cx, cy, ux, uy, a, b; _obb) from z0 up to z1, without its top face (it meets
    the element above it there): 8 vertices and 10 faces, the four sides and the bottom, wound outwards."""
    c = _corners(o)                                    # counter-clockwise seen from above
    v = np.r_[np.c_[c, np.full(4, float(z0))], np.c_[c, np.full(4, float(z1))]]   # bottom 0-3, top 4-7
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        faces += [(i, j, 4 + j), (i, 4 + j, 4 + i)]   # the side along the edge i -> j
    return v, np.array(faces + [(0, 2, 1), (0, 3, 2)], np.int64)


def _triangles(v: np.ndarray, fa: np.ndarray) -> np.ndarray:
    """Interleaved non-indexed vertices (3 per triangle): position, flat normal, box uv (metres)."""
    P = v[fa]                                          # (m, 3, 3)
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    ln = np.linalg.norm(n, axis=1)
    keep = ln > 1e-12
    P, n = P[keep], n[keep] / ln[keep, None]
    dom = np.argmax(np.abs(n), axis=1)
    uv = np.empty((len(P), 3, 2))
    for d, (i, j) in ((0, (1, 2)), (1, (0, 2)), (2, (0, 1))):
        m = dom == d
        uv[m, :, 0] = P[m][:, :, i]
        uv[m, :, 1] = P[m][:, :, j]
    out = np.empty((len(P), 3, 8), np.float32)
    out[:, :, 0:3] = P
    out[:, :, 3:6] = n[:, None, :]
    out[:, :, 6:8] = uv
    return out.reshape(-1, 8)


def _plan_union(xy_tris: np.ndarray):
    """The union of 2D triangles (m, 3, 2) that have area; an empty polygon if none has."""
    if not len(xy_tris):
        return Polygon()
    polys = shapely.polygons(np.asarray(xy_tris, float))
    polys = polys[shapely.area(polys) > 1e-8]
    return shapely.union_all(polys) if len(polys) else Polygon()


def plan_shape(v: np.ndarray, fa: np.ndarray):
    """Plan footprint of a mesh: the union of its triangles projected on the plan (shapely; empty if no area)."""
    return _plan_union(np.asarray(v, float)[fa][:, :, :2])


def _footprints(xy_tris: np.ndarray) -> list:
    """Plan polygons (outer ring, holes) of a slab from its projected triangles."""
    u = _plan_union(xy_tris)
    if u.is_empty:
        return []
    u = u.buffer(0.002).buffer(-0.002).simplify(0.005)
    parts = [u] if u.geom_type == "Polygon" else [g for g in getattr(u, "geoms", []) if g.geom_type == "Polygon"]
    out = []
    for g in parts:
        if g.area < MIN_SLAB_M2:
            continue
        g = shapely.geometry.polygon.orient(g, 1.0)
        out.append(([[round(x, 4), round(y, 4)] for x, y in list(g.exterior.coords)[:-1]],
                    [[[round(x, 4), round(y, 4)] for x, y in list(h.coords)[:-1]] for h in g.interiors]))
    return out


def borrowed_floors(candidates: list, present: dict) -> list:
    """The one rule for floors taken from a copy of the building, used by build() and by bim_split.py: a slab-role
    element of the other copy (IfcRoof included), already moved onto this one, is taken unless the slab-role
    elements of the kept cluster on the same storey (their union) cover more than BORROW_OVERLAP of its own plan
    area. candidates: [(key, storey, plan shape)]; present: {storey: [plan shapes]}. Returns the keys taken, in order;
    candidates are not compared with each other."""
    cover, out = {}, []
    for key, s, shp in candidates:
        a = float(shp.area) if shp is not None else 0.0
        if a <= 0:
            continue
        if s not in cover:
            g = [p for p in present.get(s, []) if p is not None and not p.is_empty]
            cover[s] = shapely.union_all(g) if g else None
        if cover[s] is None or float(shp.intersection(cover[s]).area) <= BORROW_OVERLAP * a:
            out.append(key)
    return out


def floor_copies(copies: list, kinds: dict, cluster: int) -> list:
    """The copies a cluster takes floors from, used by build() and by bim_split.py: [(other cluster, (dx, dy))],
    where the plan shift (dx, dy) in world metres carries the other cluster onto this one. Only a copy of the other
    kind counts: the structural and the architectural model of one building, which is what borrowing floors is for.
    Two separate blocks of the same kind (twin buildings) stay copies in the analysis, but neither gives the other
    its floors (a lobby void must not get the twin's slab). kinds: {cluster index: kind}."""
    out = []
    for cp in copies:
        if int(cluster) not in (cp["a"], cp["b"]):
            continue
        other = cp["b"] if cp["a"] == int(cluster) else cp["a"]
        if kinds.get(other) in (kinds.get(int(cluster)), "other", None):
            continue
        sgn = 1.0 if cp["a"] == int(cluster) else -1.0          # offset = centre(b) - centre(a)
        out.append((int(other), (-sgn * cp["offset"][0], -sgn * cp["offset"][1])))
    return out


BUILD_VERSION = 5                                   # bump when build() output changes (old scenes stay)


def scene_id(digest: str, building: int, cluster: int, storeys: list[str], members=None) -> str:
    """Scene key: the file, building, cluster, storeys, format, BUILD_VERSION, CACHE_VERSION and the cluster's
    members (a cluster index means other elements under another clustering)."""
    mh = hashlib.sha256(json.dumps(sorted(int(i) for i in (members or []))).encode("ascii")).hexdigest()[:16]
    key = json.dumps([digest, int(building), int(cluster), list(storeys), FORMAT, BUILD_VERSION, CACHE_VERSION, mh])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _stair_part(e) -> bool:
    if e.is_a("IfcStair") or e.is_a("IfcStairFlight") or e.is_a("IfcRamp") or e.is_a("IfcRampFlight"):
        return True
    a = UE.get_aggregate(e)
    return a is not None and (a.is_a("IfcStair") or a.is_a("IfcRamp"))


def _corners(o: tuple) -> np.ndarray:
    cx, cy, ux, uy, a, b = o
    return np.array([(cx + sa * a * ux - sb * b * uy, cy + sa * a * uy + sb * b * ux)
                     for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _dedupe(raw: list, floor_top: list, plan) -> tuple[list, dict]:
    """Drop duplicate elements of raw [(element, role, storey, v, fa)] (sorted, so the result is stable).
    - Vertical elements of the same or adjacent storeys whose real plan footprints (plan(entry), the union of the
      projected triangles) overlap with IoU > DUP_IOU and whose z ranges overlap by more than DUP_Z of the shorter
      one: the one whose base lies nearest its own storey's floor_top is kept (then the taller). The site model draws
      its columns twice, once from level to level and once 0.4 m lower, and puts some of the lower ones in the
      storey below. Across storeys, a twin of the lower storey that starts more than CLIP_MIN_M below the kept one is
      not dropped but cut at the kept one's base, so that the column still reaches up to it: on the site model the
      Level 1 columns (0.2-3.2 m) become stubs from the BODRUM KAT column tops (0.2 m) up to the base of the GİRİŞ
      KATI + 60 columns (0.6 m).
    - Stair and other elements whose plan box and z range repeat another's within TWIN_M: the part of an IfcStair
      (or the flight itself) is kept. The site model exports every stair once as IfcStair parts and once as proxies.
    Returns (kept [(element, role, storey, v, fa, cut z or None)], {"vertical": n dropped, "across": n of those
    across storeys, "clipped": n cut across storeys, "stair": n})."""
    keep = [True] * len(raw)
    cut_at = {}                                        # raw index -> z: kept below z only
    V = [j for j, x in enumerate(raw) if x[1] in VERTICAL and not plan(x).is_empty]
    zr = {j: (float(raw[j][3][:, 2].min()), float(raw[j][3][:, 2].max())) for j in V}

    def score(j):
        k = raw[j][2]
        ft = floor_top[k] if k < len(floor_top) else zr[j][0]
        return abs(zr[j][0] - ft), -(zr[j][1] - zr[j][0]), j

    dropped = {0: 0, 1: 0}                             # storey distance 0 (same storey) first, then 1 (adjacent)
    tree = shapely.STRtree([plan(raw[j]) for j in V])
    for dk in (0, 1):
        for a in V:
            if not keep[a] or a in cut_at:
                continue
            sa = plan(raw[a])
            for q in tree.query(sa):
                b = V[int(q)]
                if b == a or not keep[b] or b in cut_at or abs(raw[a][2] - raw[b][2]) != dk:
                    continue
                (a0, a1), (b0, b1) = zr[a], zr[b]
                if min(a1, b1) - max(a0, b0) <= DUP_Z * min(a1 - a0, b1 - b0):
                    continue
                sb = plan(raw[b])
                inter = float(sa.intersection(sb).area)
                uni = float(sa.area) + float(sb.area) - inter
                if uni <= 0 or inter / uni <= DUP_IOU:
                    continue
                winner, loser = (a, b) if score(a) <= score(b) else (b, a)
                if dk == 1 and raw[loser][2] < raw[winner][2] and zr[winner][0] - zr[loser][0] > CLIP_MIN_M:
                    cut_at[loser] = zr[winner][0]      # the lower twin: kept below the kept one's base
                else:
                    keep[loser] = False
                    dropped[dk] += 1
                if loser == a:
                    break
    n_same, n_across = dropped[0], dropped[1]
    S = [j for j, x in enumerate(raw) if x[1] in ("stair", "other")]
    info = {j: (_obb(raw[j][3][:, :2]), float(raw[j][3][:, 2].min()), float(raw[j][3][:, 2].max())) for j in S}
    cell = collections.defaultdict(list)
    for j in S:
        o = info[j][0]
        cell[(int(round(o[0] / 0.1)), int(round(o[1] / 0.1)))].append(j)
    n_twin = 0
    for a in S:
        if not keep[a]:
            continue
        oa, a0, a1 = info[a]
        ca = _corners(oa)
        ix, iy = int(round(oa[0] / 0.1)), int(round(oa[1] / 0.1))
        for b in [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for j in cell.get((ix + dx, iy + dy), [])]:
            if b == a or not keep[b]:
                continue
            ob, b0, b1 = info[b]
            if (abs(a0 - b0) > TWIN_M or abs(a1 - b1) > TWIN_M or abs(oa[0] - ob[0]) > TWIN_M or
                    abs(oa[1] - ob[1]) > TWIN_M or abs(oa[4] - ob[4]) > TWIN_M or abs(oa[5] - ob[5]) > TWIN_M):
                continue
            cb = _corners(ob)
            if max(float(np.hypot(*(cb - p).T).min()) for p in ca) > 2 * TWIN_M:
                continue
            pri = {j: (0 if _stair_part(raw[j][0]) else 1, j) for j in (a, b)}
            loser = b if pri[a] <= pri[b] else a
            keep[loser] = False
            n_twin += 1
            if loser == a:
                break
    return ([(*x, cut_at.get(j)) for j, x in enumerate(raw) if keep[j]],
            {"vertical": n_same + n_across, "across": n_across, "clipped": len(cut_at), "stair": n_twin})


def build(ifc_path: str, building: int, cluster: int, storey_names: list[str]) -> str:
    """Write the scene package of the chosen storeys of one cluster; returns its id (an existing one is reused)."""
    an = analyse(ifc_path)
    b = next((x for x in an["buildings"] if x["index"] == int(building)), None)
    if b is None:
        raise UserError("Bina bulunamadı.")
    if not b["storeys"] or not b["in_storeys"]:
        raise UserError(NO_STOREYS)
    c = next((x for x in b["clusters"] if x["index"] == int(cluster)), None)
    if c is None:
        raise UserError("Bina parçası bulunamadı.")
    wanted = set(storey_names)
    chosen = [s for s in b["storeys"] if s["name"] in wanted]
    if not chosen:
        raise UserError("En az bir kat seçmelisin.")
    if [s["index"] for s in chosen] != list(range(chosen[0]["index"], chosen[0]["index"] + len(chosen))):
        raise UserError("Seçilen katlar ardışık olmalı; aradaki katları da seç.")
    sid = scene_id(an["sha256"], building, cluster, [s["name"] for s in chosen], c["ids"])
    folder = os.path.join(SCENES, sid)
    if os.path.exists(os.path.join(folder, "scene.json")):
        return sid
    n = len(chosen)
    above = b["storeys"][chosen[-1]["index"] + 1] if chosen[-1]["index"] + 1 < len(b["storeys"]) else None
    levels = chosen + ([above] if above is not None else [])
    level_of = {s["name"]: k for k, s in enumerate(levels)}
    name_of = {int(i): s["name"] for i, s in zip(b["storey_ids"], b["storeys"])}
    moved = {int(i): (frm, to) for i, frm, to in b["reassigned"]}
    f = ifcopenshell.open(ifc_path)

    def level(e):
        if e.id() in moved:
            return level_of.get(moved[e.id()][1])
        s = storey_of(e)
        return level_of.get(name_of.get(s.id())) if s is not None else None

    items: dict = {}                                   # id -> (element, role, storey index, plan shift, copy or None)
    for i in c["ids"]:
        e = f.by_id(i)
        r = role_of(e)
        k = level(e) if r is not None else None
        if k is not None and (k < n or r in HORIZONTAL):
            items[e.id()] = (e, r, k, None, None)
    # Floors from a copy of the building of the other kind: structural models often leave the floors to the
    # architectural model. The copy's slab-role elements move by the column-matched offset between the copies (the
    # PhD pipeline's EAST_SHIFT approach, site_geom.py) and are taken under borrowed_floors' rule.
    pairs = floor_copies(b.get("copies", []), {x["index"]: x["kind"] for x in b["clusters"]}, int(cluster))
    for other, shift in pairs:
        oc = next(x for x in b["clusters"] if x["index"] == other)
        for k, s in enumerate(levels):
            for i in oc["floor_slabs"].get(s["name"], []):
                if i not in items:
                    items[i] = (f.by_id(i), "slab", k, shift, other)
    if not any(k < n for (_, _, k, _, _) in items.values()):
        raise UserError(NOTHING_TO_DRAW)
    raw = []
    for e, v, fa in _shapes(f, include=[x[0] for x in items.values()]):
        _, r, k, sh, src = items[e.id()]
        if sh is not None:
            v = v.copy()
            v[:, 0] += sh[0]
            v[:, 1] += sh[1]
        raw.append((e, r, k, v, fa, src))
    raw.sort(key=lambda x: (x[2], x[1], x[0].GlobalId or "", x[0].id()))
    shapes: dict = {}                                  # element id -> plan footprint in world metres

    def plan_of(x):
        if x[0].id() not in shapes:
            shapes[x[0].id()] = plan_shape(x[3], x[4])
        return shapes[x[0].id()]

    present = collections.defaultdict(list)
    for x in raw:
        if x[1] == "slab" and x[5] is None:
            present[x[2]].append(plan_of(x))
    taken, borrowed, not_borrowed = set(), [], []
    for other, shift in pairs:
        cands = [(x[0].id(), x[2], plan_of(x)) for x in raw if x[5] == other]
        took = borrowed_floors(cands, present)
        taken.update(took)
        for k in sorted({kk for _, kk, _ in cands}):
            nk = sum(1 for _, kk, _ in cands if kk == k)
            nt = sum(1 for i, kk, _ in cands if kk == k and i in taken)
            if nt:
                borrowed.append({"storey": levels[k]["name"], "from_cluster": int(other), "count": nt,
                                 "shift_m": [round(shift[0], 4), round(shift[1], 4)]})
            if nk - nt:
                not_borrowed.append({"storey": levels[k]["name"], "from_cluster": int(other), "count": nk - nt})
        for i, kk, shp in cands:
            if i in taken:
                present[kk].append(shp)
    raw = [x[:5] for x in raw if (x[5] is None or x[0].id() in taken) and
           not (x[1] == "slab" and plan_of(x).area < MIN_SLAB_M2)]
    floor_top, from_elevation = [], []
    for k, s in enumerate(chosen):
        tops = [float(v[:, 2].max()) for (_, r, kk, v, _) in raw if r == "slab" and kk == k]
        near = [z for z in tops if abs(z - s["elevation"]) <= FLOOR_TOL_M]
        floor_top.append(max(near) if near else float(s["elevation"]))
        if not near:
            from_elevation.append(s["name"])
    raw, dropped = _dedupe(raw, floor_top, plan_of)
    # The top choice's vertical elements end at the next IFC storey's level: above it they would stand in a storey
    # that is not drawn (the site model's Level 1 columns run from 0.2 m up to 3.2 m, through the +0.60 slab).
    top_clipped = 0
    if above is not None:
        zt = float(above["elevation"])
        for j, (e, r, k, v, fa, cz) in enumerate(raw):
            if r in VERTICAL and k == n - 1 and float(v[:, 2].max()) > zt + CLIP_MIN_M and \
                    float(v[:, 2].min()) < zt - CLIP_MIN_M and (cz is None or cz > zt):
                raw[j] = (e, r, k, v, fa, zt)
                top_clipped += 1
    # Meshes are turned outwards (closed parts wound inside out) and then cut where a cut was decided, in world z.
    prepared, flipped = [], 0
    for e, r, k, v, fa, cz in raw:
        fo = _orient(v, fa)
        flipped += fo is not fa
        if cz is not None:
            v, fo = _clip_below(v, fo, cz)
            if not len(fo):
                continue
        prepared.append((e, r, k, v, fo))
    raw = prepared
    if not any(k < n for (_, _, k, _, _) in raw):
        raise UserError(NOTHING_TO_DRAW)
    obb_world = [_obb(v[:, :2]) for e, r, k, v, fa in raw if r in VERTICAL]
    theta = _main_angle(obb_world)
    # The lowest choice stands on nothing that is drawn: its columns and walls that start more than CLIP_MIN_M above
    # its floor_top (the site model's Level 1 stubs start at 0.2 m, on the BODRUM KAT column tops) are extended down
    # to floor_top by their obb prism, appended to the mesh. The element's obb stays that of its own vertices (own_nv:
    # element id -> their count), and the plan origin below takes in the prism's corners.
    own_nv = {}
    for j, (e, r, k, v, fo) in enumerate(raw):
        zb = float(v[:, 2].min())
        if k == 0 and r in VERTICAL and zb > floor_top[0] + CLIP_MIN_M:
            pv, pf = _prism_below(_obb(v[:, :2]), floor_top[0], zb)
            raw[j] = (e, r, k, np.vstack([v, pv]), np.vstack([fo, pf + len(v)]))
            own_nv[e.id()] = len(v)
    c_, s_ = math.cos(-theta), math.sin(-theta)
    Rm = np.array([[c_, -s_], [s_, c_]])
    allxy = np.concatenate([v[:, :2] @ Rm.T for _, _, _, v, _ in raw])
    m = allxy.min(0)
    elements, chunks, nvert, reassigned = [], [], 0, []
    for e, r, k, v, fo in raw:
        w = v.copy()
        w[:, :2] = v[:, :2] @ Rm.T - m
        tri = _triangles(w, fo)
        base = {"guid": e.GlobalId, "ifc": e.is_a(), "role": r, "storey": int(k),
                "z0": round(float(w[:, 2].min()), 4), "z1": round(float(w[:, 2].max()), 4)}
        if r == "slab":
            fps = _footprints(w[fo][:, :, :2])
            if not fps:
                continue
            for j, (outer, holes) in enumerate(fps):
                elements.append({**base, "guid": base["guid"] + ("" if j == 0 else "#%d" % j), "obb": None,
                                 "geom": [nvert, len(tri)] if j == 0 else [nvert, 0], "footprint": outer,
                                 "holes": holes})
        else:
            cx, cy, ux, uy, a, bb = _obb(w[:own_nv.get(e.id(), len(w)), :2])
            elements.append({**base, "obb": {"cx": round(cx, 4), "cy": round(cy, 4), "ux": round(ux, 6),
                                             "uy": round(uy, 6), "a": round(a, 4), "b": round(bb, 4)},
                             "geom": [nvert, len(tri)], "footprint": None, "holes": None})
        if e.id() in moved:
            reassigned.append({"guid": e.GlobalId, "ifc": e.is_a(), "from": moved[e.id()][0],
                               "to": moved[e.id()][1]})
        chunks.append(tri)
        nvert += len(tri)
    if not chunks or not any(el["storey"] < n for el in elements):
        raise UserError(NOTHING_TO_DRAW)
    for i, el in enumerate(elements):
        el["id"] = i
    geo = np.concatenate(chunks).astype("<f4")
    names = [s["name"] for s in b["storeys"]]
    storeys = []
    for k, s in enumerate(chosen):
        nxt = b["storeys"][s["index"] + 1]["elevation"] if s["index"] + 1 < len(names) else s["elevation"] + 3.0
        ceil = [el for el in elements if el["storey"] == k + 1 and el["role"] in HORIZONTAL]
        storeys.append({"index": k, "name": s["name"], "elevation": s["elevation"], "next_elevation": nxt,
                        "floor_top": round(floor_top[k], 4),
                        "soffit": round(min([el["z0"] for el in ceil], default=nxt), 4)})
    start = _start(elements, storeys)
    lo, hi = geo[:, 0:3].min(0), geo[:, 0:3].max(0)
    scene = {"format": FORMAT, "units": "m",
             "source": {"ifc": rel(ifc_path), "sha256": an["sha256"],
                        "building": b["name"] or "Bina %d" % (b["index"] + 1), "cluster": int(cluster),
                        "cluster_kind": c["kind"]},
             "frame": {"world_origin": [round(float(x), 4) for x in (Rm.T @ m)], "rotation_rad": round(theta, 8)},
             "storeys": storeys, "elements": elements,
             "geometry": {"file": "geometry.bin", "vertex_count": int(len(geo)),
                          "layout": "interleaved float32: position x y z, normal x y z, uv u v (32 bytes per vertex)"},
             "bounds": {"min": [round(float(x), 3) for x in lo], "max": [round(float(x), 3) for x in hi]},
             "start": start,
             "notes": {"borrowed_floor_slabs": borrowed, "floor_slabs_not_borrowed": not_borrowed,
                       "duplicate_vertical_elements_dropped": dropped["vertical"],
                       "duplicate_vertical_across_storeys_dropped": dropped["across"],
                       "duplicate_vertical_across_storeys_clipped": dropped["clipped"],
                       "top_storey_vertical_clipped": top_clipped,
                       "lowest_storey_vertical_extended": len(own_nv),
                       "duplicate_stair_elements_dropped": dropped["stair"],
                       "floor_top_from_elevation": from_elevation,
                       "storey_reassigned": {"count": len(reassigned), "elements": reassigned[:10]},
                       "inside_out_meshes_flipped": int(flipped),
                       "build_version": BUILD_VERSION}}
    # a private temp folder per build: two processes building the same scene (the server, the command line, a test)
    # never write into each other's files; whoever renames second finds the scene in place and uses it
    os.makedirs(SCENES, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=SCENES, prefix=sid + ".", suffix=".tmp")
    try:
        geo.tofile(os.path.join(tmp, "geometry.bin"))
        with open(os.path.join(tmp, "scene.json"), "w", encoding="utf-8") as fh:
            json.dump(scene, fh, ensure_ascii=False, separators=(",", ":"))
        try:
            os.replace(tmp, folder)
        except OSError:
            if not os.path.exists(os.path.join(folder, "scene.json")):
                raise
        return sid
    finally:
        if os.path.isdir(tmp):                          # failed, or another builder won: drop this build's own files
            shutil.rmtree(tmp, ignore_errors=True)


def _rect(o: dict) -> Polygon:
    return Polygon([(o["cx"] + sa * o["a"] * o["ux"] - sb * o["b"] * o["uy"],
                     o["cy"] + sa * o["a"] * o["uy"] + sb * o["b"] * o["ux"])
                    for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _start(elements: list, storeys: list) -> dict:
    """A free point on the lowest storey's floor, nearest the floor's centroid, facing its longest free run. The
    floor is the storey's slabs whose top lies within FLOOR_TOL_M of its floor_top; every element that reaches into
    the band BAND above floor_top (a slab as its footprint, anything else as its obb) is an obstacle."""
    ft = float(storeys[0]["floor_top"]) if storeys else 0.0
    floor = [Polygon(el["footprint"], el["holes"]).buffer(0) for el in elements
             if el["storey"] == 0 and el["role"] == "slab" and el["footprint"] and abs(el["z1"] - ft) <= FLOOR_TOL_M]
    if not floor:
        lo = [el for el in elements if el["storey"] == 0 and el["obb"]]
        x = float(np.mean([el["obb"]["cx"] for el in lo])) if lo else 0.0
        y = float(np.mean([el["obb"]["cy"] for el in lo])) if lo else 0.0
        return {"storey": 0, "x": round(x, 3), "y": round(y, 3), "psi": 0.0}
    area = shapely.union_all(floor)
    blo, bhi = ft + BAND[0], ft + BAND[1]
    obst = []
    for el in elements:
        if not (el["z0"] < bhi and el["z1"] > blo):
            continue
        if el["role"] == "slab":
            if el["footprint"]:
                obst.append(Polygon(el["footprint"], el["holes"]).buffer(0))
        elif el["obb"]:
            obst.append(_rect(el["obb"]))
    free = area.buffer(-0.6)
    if obst:
        free = free.difference(shapely.union_all(obst).buffer(0.8))
    if free.is_empty:
        free = area
    c = area.centroid
    x0, y0, x1, y1 = free.bounds
    best = None
    shapely.prepare(free)
    for x in np.arange(x0, x1, 0.5):
        for y in np.arange(y0, y1, 0.5):
            if free.contains(Point(x, y)):
                d = math.hypot(x - c.x, y - c.y)
                if best is None or d < best[0]:
                    best = (d, float(x), float(y))
    if best is None:
        p = free.representative_point()
        best = (0.0, float(p.x), float(p.y))
    _, x, y = best
    runs = []
    for k in range(16):
        a = k * math.pi / 8.0
        r = 0.0
        while r < 40.0 and free.contains(Point(x + (r + 0.5) * math.cos(a), y + (r + 0.5) * math.sin(a))):
            r += 0.5
        runs.append((r, -k, a))
    psi = max(runs)[2]
    return {"storey": 0, "x": round(x, 3), "y": round(y, 3), "psi": round((psi + math.pi) % (2 * math.pi) - math.pi, 6)}


# ------------------------------------------------------------------------------------------------ twin scene
TWIN_VERSION = 1                                    # bump when twin() output changes (old twin scenes stay)
TWIN_SHIFT = (11.9219, 19.7858)                     # drawing sheet_k13 -> scene e5127354c1703815 (TWIN_DESIGN 5.1)
TWIN_STOREYS = (1, 2)                               # GİRİŞ KATI + 60 (Kat_1) and Level 2 (Kat_2)
TWIN_DRAWING = os.path.join(ROOT, "work", "out", "q7", "k2acc", "register", "sheet_k13.json")
TWIN_NEAR_M = 0.5                                   # a target replaces its mutual nearest element within this
TWIN_COVER = 0.20                                   # ... or the element it covers by at least this share
TWIN_DROP = ("IfcWall",)                            # classes dropped on the twin storeys (protocol D2)
TWIN_SKIP = ("K13_1",)                              # the drawing's cid that croprule.load_elements drops


def twin_targets(drawing_path: str) -> dict:
    """{key: corners (4, 2)} of the drawing's target rectangles, in the sheet frame and in the file's order. The key
    rule is croprule.load_elements': the cid, or '<cid>@<index>' for a cid that the drawing repeats; K13_1 is
    dropped (after the count and with its index kept)."""
    with open(drawing_path, encoding="utf-8") as fh:
        cols = json.load(fh)["columns"]
    n = collections.Counter(c["cid"] for c in cols)
    out = {}
    for i, c in enumerate(cols):
        key = c["cid"] if n[c["cid"]] == 1 else "%s@%d" % (c["cid"], i)
        if c["cid"] in TWIN_SKIP:
            continue
        xy = np.asarray(c["corners"], float)
        if xy.shape != (4, 2) or not np.isfinite(xy).all():
            raise ValueError("Çizimdeki '%s' elemanının dört köşesi okunamadı." % key)
        out[key] = xy
    return out


def twin_id(base_id: str, drawing_sha256: str, shift=TWIN_SHIFT, storeys=TWIN_STOREYS) -> str:
    """Twin scene key: the base scene, the drawing's bytes, the shift, the storeys, the dropped classes and
    TWIN_VERSION."""
    key = json.dumps([str(base_id), str(drawing_sha256), [float(x) for x in shift], [int(k) for k in storeys],
                      list(TWIN_DROP), TWIN_VERSION])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _twin_match(candidates: list, targets: dict, storey: int) -> tuple[dict, list]:
    """Which element each target replaces on one storey: ({key: element}, [keys matched by cover only]).
    candidates: the storey's column and wall elements (with obb); targets: {key: corners in the scene frame}.
    A target claims an element when they are each other's nearest (centre to centre) within TWIN_NEAR_M, or when
    its rectangle covers at least TWIN_COVER of the element's rectangle. Every target must claim exactly one element
    and no element may be claimed twice; anything else raises ValueError, so that no target is left without an
    element to replace and no BIM column stays standing inside a target."""
    keys = list(targets)
    claims = {k: {} for k in keys}                      # key -> {candidate index: 'near' | 'cover'}
    if candidates and keys:
        tc = np.array([targets[k].mean(0) for k in keys])
        ec = np.array([(e["obb"]["cx"], e["obb"]["cy"]) for e in candidates])
        D = np.hypot(tc[:, None, 0] - ec[None, :, 0], tc[:, None, 1] - ec[None, :, 1])
        t2e, e2t = D.argmin(1), D.argmin(0)
        rects = [_rect(e["obb"]) for e in candidates]
        for i, k in enumerate(keys):
            j = int(t2e[i])
            if int(e2t[j]) == i and D[i, j] <= TWIN_NEAR_M:
                claims[k][j] = "near"
            tp = Polygon(targets[k]).buffer(0)
            for j, r in enumerate(rects):
                if j not in claims[k] and r.area > 0 and r.intersects(tp) and \
                        r.intersection(tp).area / r.area >= TWIN_COVER:
                    claims[k][j] = "cover"
    none = [k for k in keys if not claims[k]]
    if none:
        raise ValueError("İkiz sahne kurulamadı: kat %d üzerinde şu çizim elemanlarının yerini alacağı BIM elemanı "
                         "yok (%.1f m içinde karşılıklı en yakın değil, örtüşme yüzde %d altında): %s"
                         % (storey, TWIN_NEAR_M, round(TWIN_COVER * 100), ", ".join(none)))
    many = [k for k in keys if len(claims[k]) > 1]
    if many:
        raise ValueError("İkiz sahne kurulamadı: kat %d üzerinde şu çizim elemanları birden çok BIM elemanına denk "
                         "geliyor: %s" % (storey, ", ".join(many)))
    owner = collections.defaultdict(list)
    for k in keys:
        owner[next(iter(claims[k]))].append(k)
    twice = [ks for ks in owner.values() if len(ks) > 1]
    if twice:
        raise ValueError("İkiz sahne kurulamadı: kat %d üzerinde aynı BIM elemanına birden çok çizim elemanı denk "
                         "geliyor: %s" % (storey, "; ".join(", ".join(ks) for ks in twice)))
    pairs = {k: candidates[next(iter(claims[k]))] for k in keys}
    return pairs, [k for k in keys if next(iter(claims[k].values())) == "cover"]


def twin(base_id: str, drawing_path: str, shift=TWIN_SHIFT, storeys=TWIN_STOREYS,
         scenes_dir: str | None = None) -> str:
    """Derive the twin of a scene package (TWIN_DESIGN.md 5.2) and return its id (16 hex; an existing complete folder
    is reused). The base package is read from, and the twin written to, scenes_dir (default SCENES).
    On each of `storeys` (scene storey indices):
    - every drawing target (twin_targets, moved by `shift` into the scene frame) replaces exactly one column or wall
      (_twin_match). The new element keeps the guid, role, ifc class, z0 and z1 of the one it replaces; its obb is
      the drawing rectangle, its mesh a closed box of that rectangle from z0 to z1; it carries `target_key` and
      `twin: true`;
    - every other element whose class is in TWIN_DROP (IfcWall) is dropped.
    Everything else is the base's, mesh included. Elements are sorted by (storey, role, guid) again and renumbered;
    geometry.bin holds the elements' meshes in that order. source.twin records the inputs; notes.twin the base ids
    of the removed (replaced) and dropped elements per storey, and of those matched by cover only."""
    scenes_dir = SCENES if scenes_dir is None else scenes_dir
    shift = [float(x) for x in shift]
    storeys = [int(k) for k in storeys]
    if len(shift) != 2 or not all(math.isfinite(x) for x in shift):
        raise ValueError("Kaydırma iki sayı olmalı (dx, dy).")
    if not storeys or len(set(storeys)) != len(storeys):
        raise ValueError("İkiz katları boş olamaz ve yinelenemez.")
    base_dir = os.path.join(scenes_dir, str(base_id))
    if not re.fullmatch(r"[0-9a-f]{16}", str(base_id)) or not os.path.exists(os.path.join(base_dir, "scene.json")) \
            or not os.path.exists(os.path.join(base_dir, "geometry.bin")):
        raise ValueError("Temel sahne bulunamadı: %s" % base_id)
    if not os.path.isfile(drawing_path):
        raise ValueError("Çizim dosyası bulunamadı: %s" % drawing_path)
    dsha = sha256(drawing_path)
    tid = twin_id(base_id, dsha, shift, storeys)
    folder = os.path.join(scenes_dir, tid)
    if os.path.exists(os.path.join(folder, "scene.json")) and os.path.exists(os.path.join(folder, "geometry.bin")):
        return tid
    with open(os.path.join(base_dir, "scene.json"), encoding="utf-8") as fh:
        base = json.load(fh)
    if base.get("format") != FORMAT:
        raise ValueError("Temel sahnenin biçimi tanınmıyor: %r" % (base.get("format"),))
    if "twin" in base.get("source", {}):
        raise ValueError("Temel sahne zaten bir ikiz sahne.")
    have = {int(s["index"]) for s in base["storeys"]}
    if [k for k in storeys if k not in have]:
        raise ValueError("Temel sahnede şu katlar yok: %s" % ", ".join(str(k) for k in storeys if k not in have))
    geo = np.fromfile(os.path.join(base_dir, "geometry.bin"), "<f4")
    if geo.size != int(base["geometry"]["vertex_count"]) * 8:
        raise ValueError("Temel sahnenin geometri dosyası sahne dosyasıyla uyuşmuyor.")
    geo = geo.reshape(-1, 8)
    targets = {k: xy + np.asarray(shift) for k, xy in twin_targets(drawing_path).items()}
    if not targets:
        raise ValueError("Çizimde hedef eleman yok.")
    replace, removed, dropped, by_cover = {}, {}, {}, {}     # replace: base id -> (key, corners)
    for k in storeys:
        cand = [e for e in base["elements"] if e["storey"] == k and e["role"] in VERTICAL and e.get("obb")]
        pairs, cover = _twin_match(cand, targets, k)
        for key, e in pairs.items():
            replace[e["id"]] = (key, targets[key])
        removed[str(k)] = sorted(e["id"] for e in pairs.values())
        by_cover[str(k)] = sorted(pairs[key]["id"] for key in cover)
        if len(set(removed[str(k)])) != len(targets):
            raise ValueError("İkiz sahne kurulamadı: kat %d üzerinde %d hedefe karşı %d eleman kaldırıldı."
                             % (k, len(targets), len(set(removed[str(k)]))))
        dropped[str(k)] = sorted(e["id"] for e in base["elements"]
                                 if e["storey"] == k and e["ifc"] in TWIN_DROP and e["id"] not in replace)
    gone = {i for v in dropped.values() for i in v}
    rows = []                                           # (element without id and geom, mesh or None, base geom start)
    for e in base["elements"]:
        if e["id"] in gone:
            continue
        start, count = int(e["geom"][0]), int(e["geom"][1])
        el = {f: v for f, v in e.items() if f not in ("id", "geom")}
        if e["id"] in replace:
            key, xy = replace[e["id"]]
            o = _obb(xy)
            v, fa = _prism_below(o, e["z0"], e["z1"])
            tri = _triangles(v, np.vstack([fa, np.array([(4, 5, 6), (4, 6, 7)], np.int64)]))
            cx, cy, ux, uy, a, bb = o
            el.update({"obb": {"cx": round(cx, 4), "cy": round(cy, 4), "ux": round(ux, 6), "uy": round(uy, 6),
                               "a": round(a, 4), "b": round(bb, 4)},
                       "footprint": None, "holes": None, "target_key": key, "twin": True})
            rows.append((el, tri, None))
        else:
            rows.append((el, geo[start:start + count] if count else None, start))
    rows.sort(key=lambda r: (r[0]["storey"], r[0]["role"], r[0]["guid"]))    # stable: equal keys keep the base order
    elements, chunks, nvert, moved = [], [], 0, {}
    for el, tri, start in rows:                         # an element without triangles (a further part of a slab)
        if tri is not None:                             # points at the mesh of its first part, which sorts before it
            if start is not None:
                moved[start] = nvert
            el["geom"] = [nvert, int(len(tri))]
            chunks.append(tri)
            nvert += len(tri)
        else:
            el["geom"] = [moved.get(start, 0), 0]
        elements.append(el)
    for i, el in enumerate(elements):
        el["id"] = i
    out = np.concatenate(chunks).astype("<f4")
    lo, hi = out[:, 0:3].min(0), out[:, 0:3].max(0)
    scene = dict(base)
    scene["source"] = {**base["source"], "twin": {"base": str(base_id), "drawing": rel(os.path.abspath(drawing_path)),
                                                  "drawing_sha256": dsha, "shift": shift, "storeys": storeys,
                                                  "version": TWIN_VERSION}}
    scene["elements"] = elements
    scene["geometry"] = {**base["geometry"], "vertex_count": int(len(out))}
    scene["bounds"] = {"min": [round(float(x), 3) for x in lo], "max": [round(float(x), 3) for x in hi]}
    scene["notes"] = {**base.get("notes", {}), "twin": {"removed": removed, "dropped": dropped, "by_cover": by_cover}}
    os.makedirs(scenes_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=scenes_dir, prefix=tid + ".", suffix=".tmp")     # as build(): a private temp folder,
    try:                                                                        # renamed into place when complete
        out.tofile(os.path.join(tmp, "geometry.bin"))
        with open(os.path.join(tmp, "scene.json"), "w", encoding="utf-8") as fh:
            json.dump(scene, fh, ensure_ascii=False, separators=(",", ":"))
        if os.path.isdir(folder):                       # an incomplete folder (checked above): replace it
            shutil.rmtree(folder, ignore_errors=True)
        try:
            os.replace(tmp, folder)
        except OSError:
            if not (os.path.exists(os.path.join(folder, "scene.json"))
                    and os.path.exists(os.path.join(folder, "geometry.bin"))):
                raise
        return tid
    finally:
        if os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)


def _twin_cli(argv: list[str]) -> str:
    """twin <base_id> [--drawing PATH] [--shift DX,DY] [--storeys 1,2] -> the twin id."""
    usage = "twin <base_id> [--drawing PATH] [--shift DX,DY] [--storeys 1,2]"
    base_id, opts, i = argv[0], {"--drawing": TWIN_DRAWING, "--shift": None, "--storeys": None}, 1
    while i < len(argv):
        if argv[i] not in opts or i + 1 >= len(argv):
            raise SystemExit(usage)
        opts[argv[i]] = argv[i + 1]
        i += 2
    try:
        shift = TWIN_SHIFT if opts["--shift"] is None else tuple(float(x) for x in opts["--shift"].split(","))
        storeys = TWIN_STOREYS if opts["--storeys"] is None else tuple(int(x) for x in opts["--storeys"].split(","))
    except ValueError:
        raise SystemExit(usage)
    return twin(base_id, opts["--drawing"], shift=shift, storeys=storeys)


def main(argv: list[str]) -> None:
    if len(argv) >= 2 and argv[0] == "twin":
        print(_twin_cli(argv[1:]))
        return
    if len(argv) >= 2 and argv[0] == "analyse":
        a = public(analyse(argv[1]))
        print(json.dumps({k: a[k] for k in ("ifc", "schema", "seconds")}, ensure_ascii=False))
        for b in a["buildings"]:
            print("building", b["index"], repr(b["name"]), "storeys", [s["name"] for s in b["storeys"]])
            print("  copies", b["copies"])
            for c in b["clusters"]:
                print("  cluster", c["index"], c["kind"], c["n"], c["box_min"], c["box_max"])
        return
    if len(argv) >= 5 and argv[0] == "build":
        t0 = time.perf_counter()
        sid = build(argv[1], int(argv[2]), int(argv[3]), argv[4:])
        with open(os.path.join(SCENES, sid, "scene.json"), encoding="utf-8") as fh:
            sc = json.load(fh)
        roles = collections.Counter((el["storey"], el["role"]) for el in sc["elements"])
        print("scene", sid, "in %.1f s" % (time.perf_counter() - t0), "vertices", sc["geometry"]["vertex_count"])
        print("storeys", [(s["name"], s["elevation"], s["floor_top"], s["soffit"]) for s in sc["storeys"]])
        print("roles", dict(sorted(roles.items())))
        print("start", sc["start"], "bounds", sc["bounds"], "frame", sc["frame"])
        print("notes", json.dumps(sc["notes"], ensure_ascii=False))
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
