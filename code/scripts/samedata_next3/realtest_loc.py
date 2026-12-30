"""BIM column windows for the real test (18 Dec 2026). The camera poses come from a placement step of the
doctoral work that is unpublished and not included (register_sfm.py). The column boxes come from the structural
model (realtest_bim.py), and the crops follow the frozen crop rule (cmp728/croprule: silhouette edges, window).

  register --clip S2K1w           the placement step for the plans A_Level1, A_Level2 and A_Level4; keeps all three
  check --clip S2K1w --plan P     projected column boxes against the site_final detections of the same frames, with
                                  the poses shifted by 3 m as the control
  select --storey 1 --plan P      one target per posed frame (the nearest column or shear wall that is in view, at
                                  1.5-12 m, unoccluded in plan), frames >= 3 s apart, 200 evenly spaced in time,
                                  seeded shuffle; crops by the P0 window -> work/out/samedata/realtest/bim_s<storey>/

Outputs in loc/out and bim_s<k> are never overwritten. Claude does not open any frame or crop.
"""
import argparse
import json
import math
import os
import random
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(SCRIPTS, "cmp728"))
LOC = os.path.join(REPO, "work", "out", "samedata", "realtest", "loc")
TEST = os.path.join(REPO, "work", "out", "samedata", "realtest")
FRAMES = os.path.join(REPO, "work", "frames")
PLANS = ("A_Level1", "A_Level2", "A_Level4", "A_bodrum")
CLIPS = {1: ("S2K1w",), 2: ("S2K2w",), 3: ("S2K3w",)}       # the walks (ruling of 18 Dec: short clips left out)
CLIPS_1811 = {2: ("S2K2v18a", "S2K2v18b"), 3: ("S2K3v18",)}  # 18 Nov (user, 19 Dec): storey 2 cast, 3 in formwork
DET_1811 = {c: f"det1811_{c}.json" for cs in CLIPS_1811.values() for c in cs}   # realtest_det1811.py
D_MIN, D_MAX, MIN_GAP, PER_STOREY, SEED, JPEG_QUALITY = 1.5, 12.0, 3.0, 200, 0, 95
RUNNER = ("import sys; sys.path.insert(0, r'{s}'); import register_sfm as R; R.WORK = r'{w}'; "
          "sys.argv = ['register_sfm.py', '--floor', '{c}', '--sheet', '{p}'] + {x!r}; R.main()")


def tsec(name: str) -> float:
    return float(name.rsplit("_t", 1)[1][:-5])


def reg_path(clip: str, plan: str, tag: str = "") -> str:
    return os.path.join(LOC, "out", f"reg_{clip}__{plan}{tag}.json")


def cmd_register(clip: str, plans=PLANS, tag: str = "", extra=()) -> None:
    os.makedirs(os.path.join(LOC, "out"), exist_ok=True)
    for plan in plans:
        final = reg_path(clip, plan, tag)
        if os.path.exists(final):
            print(f"{clip} {plan}: exists")
            continue
        r = subprocess.run([sys.executable, "-B", "-c", RUNNER.format(s=SCRIPTS, w=LOC, c=clip, p=plan, x=list(extra))],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        log = r.stdout + r.stderr
        with open(final.replace(".json", ".log"), "xb") as fh:
            fh.write(log.encode("utf-8"))
        if r.returncode != 0:
            raise SystemExit(f"{clip} {plan}: register_sfm failed\n{log[-1500:]}")
        reg = json.load(open(os.path.join(LOC, "out", f"sfm_registered_{clip}.json"), encoding="utf-8"))
        m = re.search(r"camera height above the floor: ([0-9.]+) m", log)
        reg["cam_h_m"] = float(m.group(1)) if m else None
        with open(final, "xb") as fh:
            fh.write((json.dumps(reg) + "\n").encode("utf-8"))
        os.remove(os.path.join(LOC, "out", f"sfm_registered_{clip}.json"))
        os.replace(os.path.join(LOC, "out", f"sfm_cloud_{clip}.npz"), final.replace(".json", "_cloud.npz"))
        print(f"{clip} {plan}: peak {reg['peak']:.4f}, theta {reg['theta_deg']:.1f}, scale {reg['scale']:.4f}, "
              f"inside {reg['inside_frac']:.2f}, in column {reg['in_column_frac']:.3f}, cam h {reg['cam_h_m']}, "
              f"anchors {reg['anchor_disagreement']:.2f}, trustworthy {reg['trustworthy']}")


def load_view(clip: str, plan: str, tag: str = ""):
    import croprule as CR
    reg = json.load(open(reg_path(clip, plan, tag), encoding="utf-8"))
    sfm = json.load(open(os.path.join(LOC, "sfm", clip, "sfm.json"), encoding="utf-8"))
    cam = CR.Camera.from_sfm(next(iter(sfm["cameras"].values())))
    side, storey = plan.split("_")
    els = [e for e in json.load(open(os.path.join(LOC, "bim", "elements.json"), encoding="utf-8"))["elements"]
           if e["side"] == side and str(e["storey"]).replace(" ", "") == storey
           and e["class"] in ("IfcColumn", "IfcWallStandardCase")]
    return reg, cam, els


def targets(t: dict, h: float, cam, els: list, dxy=(0.0, 0.0)) -> list:
    """Elements in view from one pose: (distance, element, L, R) sorted by distance; unoccluded in plan."""
    import croprule as CR
    from shapely.geometry import LineString, Polygon
    C = np.array([t["x"] + dxy[0], t["y"] + dxy[1], h])
    Rm = CR.cam_matrix(math.radians(t["yaw_deg"]), math.radians(t["pitch_deg"]), math.radians(t["roll_deg"]))
    polys = [Polygon(e["corners"]) for e in els]
    out = []
    for k, e in enumerate(els):
        K = np.asarray(e["corners"], float)
        ctr = K.mean(0)
        d = float(np.hypot(*(ctr - C[:2])))
        if not D_MIN <= d <= D_MAX:
            continue
        sp = CR.silhouette_points(K, ctr, C, Rm, cam)
        if sp is None:
            continue
        L, R = sp
        xs = np.r_[L[:, 0], R[:, 0]]
        mid = 0.5 * (L[len(L) // 2] + R[len(R) // 2])
        if xs.min() < 0 or xs.max() > cam.width or not 0 <= mid[1] <= cam.height:
            continue
        iL, iR = CR.silhouette_corners(C[:2], K, ctr)
        rays = [ctr, ctr + 0.8 * (K[iL] - ctr), ctr + 0.8 * (K[iR] - ctr)]
        clear = [not any(polys[j].intersects(LineString([C[:2], p])) for j in range(len(els)) if j != k)
                 for p in rays]
        if clear[0] and (clear[1] or clear[2]):
            out.append((d, e, L, R))
    return sorted(out, key=lambda x: x[0])


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def cmd_check(clip: str, plan: str, tag: str = "") -> None:
    reg, cam, els = load_view(clip, plan, tag)
    det = json.load(open(os.path.join(TEST, DET_1811.get(clip, "det.json")), encoding="utf-8"))["det"]
    traj = reg["trajectory"]
    if reg.get("fit_frames") == "even":          # held out: the frames the column registration did not use
        traj = sorted(traj, key=lambda t: t["name"])[1::2]
    traj = traj[:: max(1, len(traj) // 300)]
    res = {}
    for name, dxy in (("registered", (0.0, 0.0)), ("shifted_3m_x", (3.0, 0.0)), ("shifted_3m_y", (0.0, 3.0))):
        hit = n = 0
        for t in traj:
            boxes = [b for b in det.get(t["name"], []) if b[4] >= 0.25]
            for _, e, L, R in targets(t, reg["cam_h_m"], cam, els, dxy):
                P = np.r_[L, R]
                pb = [P[:, 0].min(), max(P[:, 1].min(), 0), P[:, 0].max(), min(P[:, 1].max(), cam.height)]
                n += 1
                hit += any(iou(pb, b) >= 0.3 for b in boxes)
        res[name] = {"projected": n, "with_detection_iou_0.3": hit, "share": round(hit / n, 3) if n else None}
    print(f"{clip} {plan}: {len(traj)} frames; " + "; ".join(f"{k} {v['with_detection_iou_0.3']}/{v['projected']}"
                                                          f" = {v['share']}" for k, v in res.items()))
    with open(reg_path(clip, plan, tag).replace(".json", "_check_odd.json" if reg.get("fit_frames") else
                                                 "_check.json"), "xb") as fh:
        fh.write((json.dumps(res) + "\n").encode("utf-8"))


def bars_lr(t: dict, h: float, cam, e: dict, top: float):
    """Silhouette edges of the starter bars on a column footprint, floor to top (m); the sim's filiz box."""
    import croprule as CR
    C = np.array([t["x"], t["y"], h])
    Rm = CR.cam_matrix(math.radians(t["yaw_deg"]), math.radians(t["pitch_deg"]), math.radians(t["roll_deg"]))
    K = np.asarray(e["corners"], float)
    return CR.silhouette_points(K, K.mean(0), C, Rm, cam, z_levels=np.linspace(0.0, top, 8))


def cmd_select(storey: int, plan: str, tag: str = "", bars_top: float = 0.0, visit: str = "1111") -> None:
    import cv2
    import croprule as CR
    out = os.path.join(TEST, f"bim18_s{storey}" if visit == "1811" else f"bim_s{storey}")
    if os.path.exists(os.path.join(out, "rows.json")):
        raise SystemExit(f"{out}/rows.json exists")
    demo = {v["frame"] for v in json.load(open(os.path.join(REPO, "work", "out", "saha2", "crops", "select.json"),
                                               encoding="utf-8"))["crops"].values()}
    cand, seen = [], set()
    for clip in (CLIPS_1811 if visit == "1811" else CLIPS)[storey]:
      for tg_ in tag.split(","):                 # several tags: the pieces of a split map, the first one wins a frame
        if not os.path.exists(reg_path(clip, plan, tg_)):
            print(f"{clip}: no registration on {plan}{tg_}, left out")
            continue
        reg, cam, els = load_view(clip, plan, tg_)
        for t in reg["trajectory"]:
            if t["name"] in demo or t["name"] in seen:
                continue
            seen.add(t["name"])
            tg = targets(t, reg["cam_h_m"], cam, els)
            if tg:
                d, e, L, R = tg[0]
                bars = bars_lr(t, reg["cam_h_m"], cam, e, bars_top) if bars_top else None
                if bars_top and bars is None:
                    continue
                cand.append({"clip": clip, "frame": t["name"], "element": e["guid"], "type": e["type"],
                             "class": e["class"], "distance_m": round(d, 2), "L": L.tolist(), "R": R.tolist(),
                             "wh": [cam.width, cam.height],
                             **({"bL": bars[0].tolist(), "bR": bars[1].tolist()} if bars else {})})
    cand.sort(key=lambda c: (c["clip"], tsec(c["frame"])))
    kept = []
    for c in cand:
        if not kept or kept[-1]["clip"] != c["clip"] or tsec(c["frame"]) - tsec(kept[-1]["frame"]) >= MIN_GAP:
            kept.append(c)
    k = min(PER_STOREY, len(kept))
    idx = [min(len(kept) - 1, int(round((j + 0.5) * len(kept) / k - 0.5))) for j in range(k)]
    picks = [kept[i] for i in idx]
    random.Random(SEED + storey).shuffle(picks)
    os.makedirs(os.path.join(out, "crops"), exist_ok=True)
    rows = []
    for i, c in enumerate(picks):
        code = f"T{storey}{i + 1:03d}"
        img = cv2.imread(os.path.join(FRAMES, c["clip"], c["frame"]), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        L, R = np.array(c["L"]), np.array(c["R"])
        win = CR.window_of(L, R, w, h)
        a0, b0, a1, b1 = max(0, win[0]), max(0, win[1]), min(w, win[2]), min(h, win[3])
        ok, buf = cv2.imencode(".jpg", img[b0:b1, a0:a1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        path = os.path.join(out, "crops", code + ".jpg")
        with open(path, "xb") as fh:
            fh.write(buf.tobytes())
        P = np.r_[L, R]
        box = [round(float(P[:, 0].min()), 1), round(float(P[:, 1].min()), 1), round(float(P[:, 0].max()), 1),
               round(float(P[:, 1].max()), 1)]
        extra = {}
        if "bL" in c:                            # filiz storey: the box is the bars, the window stays the column's
            B = np.r_[np.array(c["bL"]), np.array(c["bR"])]
            extra = {"box_column": box, "box_rule": f"starter bars 0-{bars_top} m"}
            box = [round(float(B[:, 0].min()), 1), round(float(B[:, 1].min()), 1),
                   round(float(B[:, 0].max()), 1), round(float(B[:, 1].max()), 1)]
        rows.append({"code": code, "storey": storey, "clip": c["clip"], "frame": c["frame"], "element": c["element"],
                     "type": c["type"], "class": c["class"], "distance_m": c["distance_m"], "box": box,
                     "window": win, "frame_wh": [w, h], "path": path.replace("\\", "/"), **extra})
    with open(os.path.join(out, "rows.json"), "xb") as fh:
        fh.write((json.dumps({"format": "realtest-rows/1", "source": "bim", "visit": visit, "plan": plan,
                              "storey": storey,
                              "registration": tag or "register_sfm", "candidates": len(cand), "spaced": len(kept),
                              "jpeg_quality": JPEG_QUALITY, "bars_top_m": bars_top or None,
                              "rows": rows}, indent=1) + "\n").encode("utf-8"))
    print(f"storey {storey}: {len(cand)} frames with a target, {len(kept)} at >= {MIN_GAP} s, {len(rows)} crops; {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("register", "check", "select"))
    ap.add_argument("--clip")
    ap.add_argument("--plan", choices=PLANS)
    ap.add_argument("--storey", type=int, choices=(1, 2, 3))
    ap.add_argument("--tag", default="", help="suffix of the registration files, for a run with --extra")
    ap.add_argument("--extra", default="", help="register_sfm options, e.g. '--cam-height 1.45,1.75'")
    ap.add_argument("--bars-top", type=float, default=0.0, help="select: box = starter bars up to this height (m)")
    ap.add_argument("--visit", choices=("1111", "1811"), default="1111", help="select: 11 Nov (bim_s<k>) or 18 Nov "
                    "(bim18_s<k>)")
    a = ap.parse_args(argv)
    if a.cmd == "register":
        cmd_register(a.clip, (a.plan,) if a.plan else PLANS, a.tag, a.extra.split())
    elif a.cmd == "check":
        cmd_check(a.clip, a.plan, a.tag)
    else:
        cmd_select(a.storey, a.plan, a.tag, a.bars_top, a.visit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
