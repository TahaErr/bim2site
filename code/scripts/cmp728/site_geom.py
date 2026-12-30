"""CMP 728: floor geometry of the own site for the simulator and the robot (protocol D1, D2, D4).

Sources (read-only PhD files; sha256 of each is recorded by summary()):
- targets: work/out/q7/k2acc/register/sheet_k13.json, 51 elements (K13_1 dropped), keyed by croprule.load_elements();
- core walls: work/out/q7/acc3/s4r/plan_k3.json core_walls (IFC Level 3 rectangles, already in the sheet_00 frame);
- slab outer outlines: work/out/q7/acc3/protocol/declared_S4a.json k3_slab.slabs ('GİRİŞ KATI + 60' = Kat_1,
  'Level 2' = Kat_2), in the EAST_SHIFT frame;
- slab openings: plan_k3.json slab.openings (Level 3 = Level 2), in the EAST_SHIFT frame.
The EAST_SHIFT frame is moved onto the column-matched copy offset with SLAB_CORRECTION = (+0.032, -0.139) m
(EAST_SHIFT (-103.909, +0.143) vs column-matched (-103.877, +0.004)).
Heights above the walking surface (IFC): Kat_1 beam soffit 2.80, slab soffit 3.25; Kat_2 2.40 and 2.85.
Real camera positions: the R0 poses.csv rows with offlevel == 0 and rolled == 0.

CLI: python -B scripts/cmp728/site_geom.py summary   -> work/out/cmp728/site/geometry.json and plan PNGs
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import croprule  # noqa: E402

ROOT = croprule.ROOT
OUT = os.path.join(ROOT, "work", "out", "cmp728", "site")
PLAN_K3 = "work/out/q7/acc3/s4r/plan_k3.json"
DECLARED_S4A = "work/out/q7/acc3/protocol/declared_S4a.json"
SLAB_CORRECTION = np.array([0.032, -0.139])
FLOORS = {"Kat_1": {"code": "1d", "slab_name_prefix": "G", "beam_soffit": 2.80, "slab_soffit": 3.25},
          "Kat_2": {"code": "2d", "slab_name": "Level 2", "beam_soffit": 2.40, "slab_soffit": 2.85}}
WALK_RADIUS_M = 1.0


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(os.path.join(ROOT, path) if not os.path.isabs(path) else path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _jload(p):
    return json.load(open(os.path.join(ROOT, p), encoding="utf-8"))


def elements() -> dict:
    """The 51 targets: {key: {cid, ci, center (2,), corners (4, 2)}}."""
    return croprule.load_elements()


def core_walls() -> list[np.ndarray]:
    out = []
    for w in _jload(PLAN_K3)["core_walls"]["walls"]:
        out.append(np.array([[w["xmin"], w["ymin"]], [w["xmax"], w["ymin"]], [w["xmax"], w["ymax"]],
                             [w["xmin"], w["ymax"]]], float))
    return out


def slab_outline(floor: str) -> np.ndarray:
    slabs = _jload(DECLARED_S4A)["k3_slab"]["slabs"]
    if floor == "Kat_1":
        name = next(k for k in slabs if k.startswith("G"))          # 'GİRİŞ KATI + 60' (encoding-safe match)
    elif floor == "Kat_2":
        name = "Level 2"
    else:
        raise ValueError(floor)
    return np.asarray(slabs[name]["outer_outline"], float) + SLAB_CORRECTION


def openings() -> list[np.ndarray]:
    return [np.asarray(o["polygon"], float) + SLAB_CORRECTION for o in _jload(PLAN_K3)["slab"]["openings"]]


def heights(floor: str) -> dict:
    f = FLOORS[floor]
    return {"beam_soffit": f["beam_soffit"], "slab_soffit": f["slab_soffit"]}


def usable_poses(floor: str) -> list[dict]:
    """R0 poses of usable frames (on level, not rolled): frame, t, x, y, heading_deg, pitch_deg, roll_deg."""
    code = FLOORS[floor]["code"]
    rows = []
    with open(os.path.join(ROOT, croprule.POSES[code]), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["offlevel"] == "0" and r["rolled"] == "0":
                rows.append({"frame": r["frame"], "t": float(r["t_s"]), "x": float(r["x_m"]), "y": float(r["y_m"]),
                             "heading_deg": float(r["heading_deg"]), "pitch_deg": float(r["pitch_deg"]),
                             "roll_deg": float(r["roll_deg"])})
    return rows


def obstacles(floor: str) -> list[np.ndarray]:
    """Everything the robot cannot enter: the 51 element footprints, the 4 core walls and the 8 slab openings."""
    return [e["corners"] for e in elements().values()] + core_walls() + openings()


def walked_mask(grid_origin, grid_shape, res, floor: str, radius=WALK_RADIUS_M) -> np.ndarray:
    """Boolean grid: cells within `radius` of a usable real camera position (row = y index, col = x index)."""
    from scipy.ndimage import distance_transform_edt
    P = np.array([[p["x"], p["y"]] for p in usable_poses(floor)])
    hit = np.zeros(grid_shape, bool)
    ij = np.floor((P - np.asarray(grid_origin)) / res).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < grid_shape[1]) & (ij[:, 1] < grid_shape[0])
    hit[ij[ok, 1], ij[ok, 0]] = True
    return distance_transform_edt(~hit) * res <= radius


def start_points(floor: str) -> list[dict]:
    """Three fixed tour starts (protocol D4): the walk's first usable pose; the usable camera position farthest from
    it; the usable camera position nearest the slab centroid."""
    from shapely.geometry import Polygon
    P = usable_poses(floor)
    xy = np.array([[p["x"], p["y"]] for p in P])
    first = P[0]
    d = np.hypot(*(xy - xy[0]).T)
    far = P[int(np.argmax(d))]
    c = np.asarray(Polygon(slab_outline(floor)).centroid.coords[0])
    near = P[int(np.argmin(np.hypot(*(xy - c).T)))]
    out = []
    for name, p in (("walk_start", first), ("farthest", far), ("central", near)):
        out.append({"name": name, "frame": p["frame"], "x": p["x"], "y": p["y"],
                    "psi": float(np.radians(p["heading_deg"]))})
    return out


def summary():
    from shapely.geometry import Polygon
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)
    el = elements()
    res = {"inputs_sha256": {p: sha256_of(p) for p in (croprule.SHEET, PLAN_K3, DECLARED_S4A,
                                                         croprule.POSES["1d"], croprule.POSES["2d"])},
           "script_sha256": sha256_of(os.path.abspath(__file__)), "slab_correction_m": SLAB_CORRECTION.tolist(),
           "n_elements": len(el), "n_core_walls": len(core_walls()), "n_openings": len(openings()), "floors": {}}
    for floor in FLOORS:
        out = slab_outline(floor)
        poly = Polygon(out)
        holes = [Polygon(o) for o in openings()]
        P = usable_poses(floor)
        xy = np.array([[p["x"], p["y"]] for p in P])
        inside = np.array([poly.contains(__import__("shapely").geometry.Point(q)) for q in xy])
        in_el = sum(Polygon(e["corners"]).contains(__import__("shapely").geometry.Point(q))
                    for e in el.values() for q in xy[::10])
        res["floors"][floor] = {"slab_area_m2": round(poly.area, 2), "openings_m2": round(sum(h.area for h in holes), 2),
                                "heights": heights(floor), "usable_frames": len(P),
                                "share_cameras_on_slab": round(float(inside.mean()), 4),
                                "cameras_inside_elements_every10th": int(in_el), "starts": start_points(floor)}
        fig, ax = plt.subplots(figsize=(14, 7))
        ax.fill(*out.T, color="#eeeeee", ec="k", lw=1)
        for o in openings():
            ax.fill(*o.T, color="#9ecae1", ec="#3182bd")
        for k, e in el.items():
            ax.fill(*e["corners"].T, color="#636363")
            ax.text(*e["center"], k, fontsize=5, ha="center", va="bottom")
        for w in core_walls():
            ax.fill(*w.T, color="#e6550d")
        ax.plot(*xy.T, ".", ms=1, color="#31a354")
        for s in res["floors"][floor]["starts"]:
            ax.plot(s["x"], s["y"], "r*", ms=12)
            ax.text(s["x"], s["y"], s["name"], color="r", fontsize=8)
        ax.set_aspect("equal")
        ax.set_title("%s: slab (grey), openings (blue), elements, core walls (orange), usable camera positions (green)"
                     % floor, fontsize=9)
        fig.savefig(os.path.join(OUT, "plan_%s.png" % floor), dpi=130, bbox_inches="tight")
        plt.close(fig)
    p = os.path.join(OUT, "geometry.json")
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    os.replace(p + ".tmp", p)
    print(json.dumps(res["floors"], indent=1, ensure_ascii=False))
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary()
