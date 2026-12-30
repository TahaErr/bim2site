"""bim_split.py -- CMP 728 3D simulator: split a site IFC into its side-by-side buildings and write the structural
one as a single-building IFC.

NEW file, written 2026-11-29 for the 3D simulator that the user asked for (protocol Section 36). A tool, not a study.
Revised the same day after the import review and after its verification.

Why
- The site model (work/out/rvt_model_ifc4x3.ifc, IFC4X3 in centimetres, a Revit export) holds one IfcBuilding with
  17 storeys. Its elements, however, form two plan clusters about 50 m apart. The user says these are the same
  building twice, once as the structural model and once as the architectural model, and that we go by the
  structural one (2026-11-29).

How
- Every product with geometry is tessellated by ifcopenshell.geom in world coordinates (metres), as bim_scene.py
  does, and its box is taken.
- The boxes are split into plan clusters exactly as bim_scene.analyse() splits a building (bim_scene._clusters):
  recursively at empty plan strips of at least 5 m between the boxes, widest first, each leaving at least 20
  elements on both sides; a group of fewer than 20 cut off by such a strip (a site cabin, a crane) is a small
  'other' group.
- A main cluster that has doors, or in which walls outnumber columns (bim_scene.cluster_kind; classes counted
  through inheritance), is architectural; the other is structural. The script refuses to write anything unless
  exactly one main cluster is structural and it has a column-matched copy of the other kind (bim_scene._copies and
  bim_scene.floor_copies; -104.0 m in x on the site model).
- The output is a copy of the input from which every product of the other clusters (the architectural copy and the
  small groups) is removed with ifcopenshell.api.root.remove_product (relations, representations and placements go
  with it), batched with ifcopenshell.util.element.batch_remove_deep2. Aggregates without geometry of their own
  (IfcStair, IfcRamp, IfcElementAssembly, IfcCurtainWall, IfcRoof) that this leaves without parts are removed too.
- Floors. The structural copy has few floor slabs of its own (on the site model only the Level 1 site slab); the
  architectural copy has them all. Its slab-role elements (bim_scene.role_of == 'slab', so IfcRoof included) are
  moved onto the structural building by the column-matched offset, as the PhD pipeline does (site_geom.py,
  EAST_SHIFT), under the rule bim_scene.build() uses when it borrows floors (bim_scene.borrowed_floors): a slab is
  moved unless the structural copy's slab-role elements on the same storey cover more than half of its plan area.
  On the site model this keeps the structural Level 1 site slab alone and brings the roof.
  - A moved element takes its parts, a geometry-less aggregate it is part of, and the openings of all of these.
  - Each moved product moves exactly once. A placement that carries only moved products is shifted in place. A
    moved product whose placement also carries products that stay (a placement shared with its storey, say) gets a
    shifted placement of its own, and its openings and parts placed relative to that shared placement follow the
    new one.
  - Each moved floor's Description says so.
- Checks, all run on the written temp file (its name does not end in .ifc, so server.py never offers it):
  - the products with geometry are exactly the structural copy's and the moved ones (by GlobalId);
  - the centres of all their boxes lie in the structural cluster's plan box grown by half the 5 m strip (every
    other cluster lies beyond such a strip);
  - each moved slab's plan footprint, holes included, equals its source's after the shift.
  Only then does the temp file replace site_structural.ifc, and site_split.json is replaced (written to a temp file
  first, fsynced). On a failed check the temp files are deleted and the previous outputs stay as they were.
- Replacing. On Windows a file that another process holds open (the 8782 server reads site_structural.ifc on every
  analysis and build of it) cannot be replaced. The replace is retried for up to REPLACE_WAIT_S seconds; if it
  still fails, the checked temp files are kept (site_structural.<random>.ifc.part, site_split.<random>.json.part),
  the previous outputs stay, and the script stops with a message that says which file to rename by hand.

Outputs (work/out/cmp728/sim3d/bim/, or --out)
- site_structural.ifc, the single-building structural model;
- site_split.json: the clusters (kind, type counts, storeys, boxes), the copies, the cluster kept and the one the
  floors come from, the kept box of the check, the floors moved and not moved, the checks,
  and the sha256 of input and output.

CLI: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim3d/bim_split.py [--src path.ifc] [--out folder]
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import os
import sys
import tempfile
import time

import numpy as np
import ifcopenshell
import ifcopenshell.api.root
import ifcopenshell.util.element as UE
import ifcopenshell.util.placement as UP
import ifcopenshell.util.unit
import shapely
import shapely.affinity

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bim_scene  # noqa: E402  (_clusters, kind_class, cluster_kind, _copies, floor_copies, role_of, borrowed_floors,
#                                plan_shape, _shapes, storey_of)

ROOT = bim_scene.ROOT
SRC = os.path.join(ROOT, "work", "out", "rvt_model_ifc4x3.ifc")
OUT = os.path.join(ROOT, "work", "out", "cmp728", "sim3d", "bim")
AGGREGATES = ("IfcStair", "IfcRamp", "IfcElementAssembly", "IfcCurtainWall", "IfcRoof")
FOOTPRINT_TOL_M2 = 0.01                                # a moved slab's footprint may differ from its source's by this
REPLACE_WAIT_S = 30.0                                  # how long a replace of an output held open is retried


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def boxes(f) -> list[tuple]:
    """(id, class, storey name, xmin, ymin, zmin, xmax, ymax, zmax) of every product with geometry, world metres,
    ordered by id."""
    rows = []
    for e, v, _ in bim_scene._shapes(f):
        st = bim_scene.storey_of(e)
        rows.append((int(e.id()), e.is_a(), st.Name if st else None, *[float(x) for x in v.min(0)],
                     *[float(x) for x in v.max(0)]))
    rows.sort()
    return rows


def clusters_of(f, rows: list[tuple]) -> list[dict]:
    """The plan clusters of the products, as bim_scene.analyse() makes them (bim_scene._clusters on the n x 6 boxes):
    the main clusters by mean centre, then the small 'other' groups."""
    B = np.array([r[3:] for r in rows], float)
    return [describe(f, [rows[i] for i in idx], small) for idx, small in bim_scene._clusters(B, np.arange(len(rows)))]


def describe(f, sel: list[tuple], small: bool) -> dict:
    B = np.array([r[3:] for r in sel], float)
    types = collections.Counter(r[1] for r in sel)
    kind = "other" if small else bim_scene.cluster_kind(
        collections.Counter(k for r in sel if (k := bim_scene.kind_class(f.by_id(r[0])))))
    return {"kind": kind, "n": len(sel), "types": dict(sorted(types.items(), key=lambda t: (-t[1], t[0]))),
            "storeys": dict(sorted(collections.Counter(str(r[2]) for r in sel).items())),
            "box_min": [round(float(v), 3) for v in B[:, :3].min(0)],
            "box_max": [round(float(v), 3) for v in B[:, 3:].max(0)], "ids": [int(r[0]) for r in sel]}


def _replace(src: str, dst: str) -> bool:
    """os.replace(src, dst), retried for up to REPLACE_WAIT_S seconds while dst is held open (PermissionError on
    Windows); False if it never succeeded."""
    t_end = time.monotonic() + REPLACE_WAIT_S
    while True:
        try:
            os.replace(src, dst)
            return True
        except PermissionError:
            if time.monotonic() >= t_end:
                return False
            time.sleep(0.2)


# ------------------------------------------------------------------------------------------------ moving products
def _parts(e) -> list:
    """The parts of an aggregate, at every depth."""
    out = []
    for rel in getattr(e, "IsDecomposedBy", None) or []:
        for p in rel.RelatedObjects:
            out.append(p)
            out += _parts(p)
    return out


def _openings(e) -> list:
    return [rel.RelatedOpeningElement for rel in getattr(e, "HasOpenings", None) or []]


def _carried(g, P) -> set:
    """Ids of the products whose placement is P or lies relative to P, at any depth."""
    out, stack, seen = set(), [P], set()
    while stack:
        q = stack.pop()
        if q.id() in seen:
            continue
        seen.add(q.id())
        for u in g.get_inverse(q):
            if u.is_a("IfcProduct") and u.ObjectPlacement == q:
                out.add(u.id())
            elif u.is_a("IfcLocalPlacement") and u.PlacementRelTo == q:
                stack.append(u)
    return out


def _depth(P) -> int:
    n = 0
    while P is not None:
        n += 1
        P = getattr(P, "PlacementRelTo", None)
    return n


def _shifted(g, P, d_world, scale: float):
    """P's relative placement moved so that P moves by the world plan shift d_world (metres)."""
    rel_to = P.PlacementRelTo
    parent = UP.get_local_placement(rel_to) if rel_to is not None else np.eye(4)
    d = np.asarray(parent, float)[:3, :3].T @ np.array([d_world[0] / scale, d_world[1] / scale, 0.0])
    rp = P.RelativePlacement
    if not rp.is_a("IfcAxis2Placement3D"):
        raise SystemExit("refused: a moved product has a 2D relative placement")
    loc = list(rp.Location.Coordinates) + [0.0] * (3 - len(rp.Location.Coordinates))
    pt = g.createIfcCartesianPoint([float(loc[i] + d[i]) for i in range(3)])
    return g.createIfcAxis2Placement3D(pt, rp.Axis, rp.RefDirection)


def move_products(g, products: list, d_world, scale: float) -> dict:
    """Move products by the world plan shift d_world (metres), each exactly once, and nothing else (see the module
    docstring). Returns how many placements were shifted in place, given to a product of its own, or re-attached."""
    M = {p.id() for p in products}
    host_of = {}                                       # opening or direct part -> its host
    for p in products:
        for o in _openings(p):
            host_of[o.id()] = p.id()
        for rel in getattr(p, "IsDecomposedBy", None) or []:
            for q in rel.RelatedObjects:
                host_of[q.id()] = p.id()
    done, new_pl, stats = set(), {}, collections.Counter()
    for p in sorted(products, key=lambda p: (_depth(p.ObjectPlacement), p.id())):
        if p.id() in done:
            continue
        P = p.ObjectPlacement
        if P is None or not P.is_a("IfcLocalPlacement"):
            raise SystemExit("refused: a moved product has no local placement")
        rel_to = P.PlacementRelTo
        follow = new_pl.get(rel_to.id()) if rel_to is not None else None
        if follow is not None and follow[1] == host_of.get(p.id()):
            carried = _carried(g, P)                   # placed relative to its host's old, shared placement
            if carried <= M:
                P.PlacementRelTo = follow[0]
                done |= carried
            else:
                p.ObjectPlacement = g.createIfcLocalPlacement(follow[0], P.RelativePlacement)
                done.add(p.id())
            stats["re_attached"] += 1
            continue
        carried = _carried(g, P)
        if carried <= M:
            P.RelativePlacement = _shifted(g, P, d_world, scale)
            done |= carried
            stats["shifted_in_place"] += 1
        else:
            P2 = g.createIfcLocalPlacement(rel_to, _shifted(g, P, d_world, scale))
            p.ObjectPlacement = P2
            new_pl[P.id()] = (P2, p.id())
            done.add(p.id())
            stats["own_placement"] += 1
    return dict(stats)


def _footprints_match(src: dict, out: dict) -> bool:
    """Each moved slab's footprint in the output equals its source's after the shift (holes included)."""
    for gid, s in src.items():
        o = out.get(gid)
        if o is None or float(o.symmetric_difference(s).area) > FOOTPRINT_TOL_M2 + 1e-4 * float(s.area):
            return False
    return True


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    f = ifcopenshell.open(a.src)
    scale = float(ifcopenshell.util.unit.calculate_unit_scale(f))
    rows = boxes(f)
    clusters = clusters_of(f, rows)
    kinds = [c["kind"] for c in clusters]
    main_kinds = [k for k in kinds if k != "other"]
    if len(main_kinds) < 2:
        raise SystemExit("refused: no empty plan strip of at least %g m between groups of at least %d elements; the "
                         "model holds one building only (clusters %s)"
                         % (bim_scene.GAP_M, bim_scene.MIN_CLUSTER, kinds))
    if main_kinds.count("structural") != 1:
        raise SystemExit("refused: expected exactly one structural main cluster, got %s" % kinds)
    keep = kinds.index("structural")
    rowdicts = [{"id": r[0], "kc": bim_scene.kind_class(f.by_id(r[0])), "box": list(r[3:])} for r in rows]
    copies = bim_scene._copies(rowdicts, [c["ids"] for c in clusters],
                               skip={k for k, kind in enumerate(kinds) if kind == "other"})
    sources = bim_scene.floor_copies(copies, dict(enumerate(kinds)), keep)
    if not sources:
        raise SystemExit("refused: the structural cluster has no matched copy of the other kind to take the floors "
                         "from (copies %s)" % copies)
    other, shift_m = sources[0]
    pair = next(cp for cp in copies if {cp["a"], cp["b"]} == {keep, other})
    # floors: bim_scene's rule for floors from a copy, on the slab-role elements of both clusters
    mine = [i for i in clusters[keep]["ids"] if bim_scene.role_of(f.by_id(i)) == "slab"]
    theirs = [i for i in clusters[other]["ids"] if bim_scene.role_of(f.by_id(i)) == "slab"]
    shape = {e.id(): bim_scene.plan_shape(v, fa)
             for e, v, fa in bim_scene._shapes(f, include=[f.by_id(i) for i in mine + theirs])} if mine + theirs else {}
    storey = {i: bim_scene.storey_of(f.by_id(i)) for i in mine + theirs}
    sid = {i: (s.id() if s is not None else None) for i, s in storey.items()}
    present = collections.defaultdict(list)
    for i in mine:
        present[sid[i]].append(shape.get(i))
    moved_shape = {i: shapely.affinity.translate(shape[i], *shift_m) for i in theirs if i in shape}
    floors = bim_scene.borrowed_floors([(i, sid[i], moved_shape[i]) for i in theirs if i in moved_shape], present)
    move = {}                                          # id -> GlobalId of every product that moves
    for i in floors:
        e = f.by_id(i)
        group = [e] + _parts(e)
        agg = UE.get_aggregate(e)
        if agg is not None and getattr(agg, "Representation", None) is None and agg.is_a() in AGGREGATES:
            group.append(agg)
        for x in list(group):
            group += _openings(x)
        for x in group:
            move[x.id()] = x.GlobalId
    not_moved = []
    for i in theirs:
        if i in floors:
            continue
        cover = [p for p in present.get(sid[i], []) if p is not None and not p.is_empty]
        s = moved_shape.get(i)
        frac = (float(s.intersection(shapely.union_all(cover)).area) / float(s.area)
                if s is not None and cover and s.area > 0 else 0.0)
        not_moved.append({"guid": f.by_id(i).GlobalId, "ifc": f.by_id(i).is_a(),
                          "storey": storey[i].Name if storey[i] is not None else None, "covered": round(frac, 3)})
    drop_ids = [i for k, c in enumerate(clusters) if k != keep for i in c["ids"] if i not in move]
    print("clusters %s: keeping %d, floors from %d; removing %d products, moving %d floors (%d products) by "
          "(%.3f, %.3f) m" % ([(c["kind"], c["n"]) for c in clusters], keep, other, len(drop_ids), len(floors),
                              len(move), shift_m[0], shift_m[1]), flush=True)
    g = ifcopenshell.open(a.src)                       # a fresh copy to edit
    UE.batch_remove_deep2(g)
    for i in drop_ids:
        try:
            e = g.by_id(i)
        except RuntimeError:                           # already gone with its host (an opening with its wall)
            continue
        if e is not None:
            ifcopenshell.api.root.remove_product(g, product=e)
    g = UE.unbatch_remove_deep2(g)
    emptied = []                                       # aggregates of the other copy left without parts
    for cls in AGGREGATES:
        for e in g.by_type(cls):
            if getattr(e, "Representation", None) is None and not _parts(e) and e.GlobalId not in emptied:
                try:
                    had = _parts(f.by_guid(e.GlobalId))
                except RuntimeError:
                    had = []
                if had:
                    emptied.append(e.GlobalId)
    if emptied:
        UE.batch_remove_deep2(g)
        for gid in emptied:
            ifcopenshell.api.root.remove_product(g, product=g.by_guid(gid))
        g = UE.unbatch_remove_deep2(g)
    placements = move_products(g, [g.by_guid(gid) for gid in move.values()], shift_m, scale)
    for i in floors:
        e = g.by_guid(f.by_id(i).GlobalId)
        e.Description = ((e.Description or "") + " [floor moved from the architectural copy by "
                         "(%.3f, %.3f) m]" % shift_m).strip()
    os.makedirs(a.out, exist_ok=True)
    out_ifc = os.path.join(a.out, "site_structural.ifc")
    out_json = os.path.join(a.out, "site_split.json")
    fd, tmp_ifc = tempfile.mkstemp(dir=a.out, prefix="site_structural.", suffix=".ifc.part")
    os.close(fd)
    tmp_json, keep_parts = None, False
    try:
        g.write(tmp_ifc, format=".ifc")
        del g
        h = ifcopenshell.open(tmp_ifc, format=".ifc")  # every check runs on the file as written
        left = boxes(h)
        got = {h.by_id(r[0]).GlobalId for r in left}
        geo = {r[0] for r in rows}
        expect = {f.by_id(i).GlobalId for i in clusters[keep]["ids"]} | {gid for i, gid in move.items() if i in geo}
        mine_ids = set(clusters[keep]["ids"])
        kb = np.array([r[3:] for r in rows if r[0] in mine_ids], float)
        box_lo = kb[:, :2].min(0) - bim_scene.GAP_M / 2.0  # every other cluster lies beyond a strip of GAP_M
        box_hi = kb[:, 3:5].max(0) + bim_scene.GAP_M / 2.0
        lc = np.array([((r[3] + r[6]) / 2.0, (r[4] + r[7]) / 2.0) for r in left], float).reshape(-1, 2)
        on_keep_side = bool(len(lc)) and bool(np.all((lc >= box_lo) & (lc <= box_hi)))
        src_fp = {f.by_id(i).GlobalId: moved_shape[i] for i in floors}
        out_fp = {e.GlobalId: bim_scene.plan_shape(v, fa)
                  for e, v, fa in bim_scene._shapes(h, include=[h.by_guid(gid) for gid in src_fp])} if src_fp else {}
        fp_ok = _footprints_match(src_fp, out_fp)
        slabs_after = collections.Counter(str(r[2]) for r in left if r[1] == "IfcSlab")
        floors_after = collections.Counter(str(r[2]) for r in left if bim_scene.role_of(h.by_id(r[0])) == "slab")
        del h
        gc.collect()
        problems = [msg for ok, msg in ((got == expect, "the products left are not the structural copy's and the "
                                         "moved ones (%d missing, %d extra)" % (len(expect - got), len(got - expect))),
                                        (on_keep_side, "products of the other clusters are still in the output"),
                                        (fp_ok, "a moved slab lost its shape or its holes"))
                    if not ok]
        if problems:
            raise SystemExit("refused: " + "; ".join(problems))
        rec = {"src": bim_scene.rel(a.src), "src_sha256": sha256(a.src),
               "out": bim_scene.rel(out_ifc), "out_sha256": sha256(tmp_ifc),
               "kept": keep, "floors_from": other,
               "kept_box_m": [[round(float(x), 3) for x in box_lo], [round(float(x), 3) for x in box_hi]],
               "clusters": [{k: v for k, v in c.items() if k != "ids"} for c in clusters], "copies": copies,
               "copy_offset_m": pair["offset"], "floor_shift_m": [round(shift_m[0], 4), round(shift_m[1], 4)],
               "floors_moved": len(floors),
               "floors_moved_by_storey": dict(sorted(collections.Counter(
                   storey[i].Name if storey[i] is not None else "None" for i in floors).items())),
               "floors_not_moved": not_moved, "products_moved": len(move), "placements": placements,
               "aggregates_removed": len(emptied),
               "slabs_by_storey_after": dict(sorted(slabs_after.items())),
               "floor_slabs_by_storey_after": dict(sorted(floors_after.items())),
               "left_products_with_geometry": len(left), "left_all_on_kept_side": on_keep_side,
               "left_matches_expected": got == expect, "moved_footprints_match": fp_ok,
               "seconds": round(time.perf_counter() - t0, 1)}
        jfd, tmp_json = tempfile.mkstemp(dir=a.out, prefix="site_split.", suffix=".json.part")
        with os.fdopen(jfd, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        if not _replace(tmp_ifc, out_ifc):
            keep_parts = True                          # checked: kept for a rename by hand, never deleted
            raise SystemExit("not replaced: %s stayed open in another program for %g s. The checked new model is "
                             "kept as %s and its record as %s; the previous outputs are unchanged. Once the file is "
                             "free, rename the two by hand to site_structural.ifc and site_split.json."
                             % (out_ifc, REPLACE_WAIT_S, tmp_ifc, tmp_json))
        if not _replace(tmp_json, out_json):
            keep_parts = True
            raise SystemExit("not replaced: %s stayed open in another program for %g s. site_structural.ifc is the "
                             "new model; its record is kept as %s. Rename it by hand to site_split.json."
                             % (out_json, REPLACE_WAIT_S, tmp_json))
    finally:
        for p in (tmp_ifc, tmp_json):                  # our own temp files, after a failure
            if not keep_parts and p is not None and os.path.exists(p):
                os.remove(p)
    print(json.dumps({k: rec[k] for k in ("kept", "floors_from", "floors_moved", "aggregates_removed",
                                          "left_products_with_geometry", "left_all_on_kept_side",
                                          "left_matches_expected", "moved_footprints_match", "out_sha256",
                                          "seconds")}), flush=True)


if __name__ == "__main__":
    main()
