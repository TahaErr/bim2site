"""Plans and 3D element boxes of the second site's Revit model for the real test's BIM column windows, from
its IFC file (18 Dec 2026). The IFC holds two models side by side, split at x = -50 m: side A (structural
elements only: columns, shear walls 25 and 40, beams) and side B (the architectural model, with its own columns,
blockwork walls, doors and slabs). Their column layouts differ, so both are written and the registration decides.

  python -B scripts/samedata/realtest_bim.py

Writes work/out/samedata/realtest/loc/plan/<side>_<storey>.json (siteloc.plan.Plan, metres: every column and every
structural wall of the storey as its minimum-area footprint rectangle) and loc/bim/elements.json (per element: side,
storey, class, type, guid, footprint corners and z range in metres, world coordinates).
"""
import json
import os
import sys

import ifcopenshell
import ifcopenshell.geom
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "src"))
from siteloc.plan import Plan  # noqa: E402

LOC = os.path.join(REPO, "work", "out", "samedata", "realtest", "loc")
IFC = os.path.join(LOC, "bim", "3D.ifc")
SPLIT_X = -50.0                                     # metres; the 41 m gap between the two models
WALLS = ("Basic Wall:25", "Basic Wall:40")          # the structural (shear) wall types of both sides


def min_rect(xy: np.ndarray):
    """(centre, (w, h), angle in degrees, corners) of the minimum-area rectangle of points."""
    best = None
    for k in range(len(xy)):
        for j in range(k + 1, len(xy)):
            d = xy[j] - xy[k]
            if np.hypot(*d) < 1e-6:
                continue
            a = np.arctan2(d[1], d[0])
            R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            q = xy @ R.T
            lo, hi = q.min(0), q.max(0)
            area = float(np.prod(hi - lo))
            if best is None or area < best[0] - 1e-12:
                best = (area, a, lo, hi, R)
    _, a, lo, hi, R = best
    loc = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    corners = loc @ R
    return corners.mean(0), tuple(hi - lo), float(np.degrees(a)), corners


def main() -> int:
    out_el = os.path.join(LOC, "bim", "elements.json")
    if os.path.exists(out_el):
        raise SystemExit(f"{out_el} exists")
    f = ifcopenshell.open(IFC)
    st = ifcopenshell.geom.settings()
    st.set("use-world-coords", True)
    els, plans = [], {}
    for cls in ("IfcColumn", "IfcWallStandardCase", "IfcBeam", "IfcSlab"):
        for e in f.by_type(cls):
            typ = (e.Name or "").rsplit(":", 1)[0]
            if cls == "IfcWallStandardCase" and typ not in WALLS:
                continue
            try:
                shape = ifcopenshell.geom.create_shape(st, e)   # kept: its geometry dies with it
                v = np.array(shape.geometry.verts, float).reshape(-1, 3)
            except Exception as exc:                                    # noqa: BLE001 - report and skip
                print(f"no shape for {cls} {e.GlobalId}: {exc}")
                continue
            if len(v) == 0:
                print(f"empty shape for {cls} {e.GlobalId}")
                continue
            storey = next((r.RelatingStructure.Name for r in (e.ContainedInStructure or [])), None)
            side = "A" if v[:, 0].mean() < SPLIT_X else "B"
            (cx, cy), (w, h), ang, corners = min_rect(np.unique(np.round(v[:, :2], 4), axis=0))
            els.append({"side": side, "storey": storey, "class": cls, "type": typ, "guid": e.GlobalId,
                        "corners": np.round(corners, 4).tolist(), "z": [round(float(v[:, 2].min()), 4),
                                                                     round(float(v[:, 2].max()), 4)]})
            if cls in ("IfcColumn", "IfcWallStandardCase"):
                p = plans.setdefault((side, storey), Plan(name=f"{side}_{storey}", units="m"))
                p.add_rect(e.GlobalId, (cx, cy), (max(w, h), min(w, h)), np.radians(ang if w >= h else ang + 90))
    os.makedirs(os.path.join(LOC, "plan"), exist_ok=True)
    for (side, storey), p in sorted(plans.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        path = os.path.join(LOC, "plan", f"{side}_{str(storey).replace(' ', '')}.json")
        if os.path.exists(path):
            raise SystemExit(f"{path} exists")
        p.save(path)
        print(f"plan {side} {storey}: {len(p.columns)} footprints, bounds {np.round(p.bounds, 2).tolist()}")
    with open(out_el, "xb") as fh:
        fh.write((json.dumps({"ifc": IFC, "split_x_m": SPLIT_X, "walls": WALLS, "elements": els}) + "\n").encode())
    print(f"elements: {len(els)}; {out_el}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
