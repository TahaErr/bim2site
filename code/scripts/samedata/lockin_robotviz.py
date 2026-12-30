"""Robot figures, demo video and summary table of the inspection tours (lock-in protocol v1, section 7).

Protocols: docs/superpowers/specs/2026-12-20-lockin-protocol.md (section 7: the tours protocol unchanged, no internal
codes in figures or video) and docs/superpowers/specs/2026-12-19-robot-tours-protocol.md (v1). The tours are those of
scripts/samedata/robot_tours.py (load_storey, Storey) on the course robot scripts/cmp728/robot.py; both are imported
read-only and never edited. No image is read or written apart from the figures and the video drawn here, which show
plan geometry and robot state only.

Commands (outputs under work/out/samedata/lockin/; nothing is overwritten, an existing output stops the command):
  figures --tours FILE [--policy R] [--seed 0] [--start 0] [--model vlm/isaac_varied] [--tau auto|none|<float>]
      per storey one plan figure (PNG 300 dpi and SVG) of one tour: free space, plan columns and shear walls (the
      inspected ones darker), the path, the viewpoints numbered in visiting order, re-inspection viewpoints and path in
      a second colour, start and end, a 10 m (or 5 m) scale bar; Turkish title and legend
      -> robot_fig/plan_<storey>_<policy><seed>[_start<k>]_tau<t>[_<family>-<arm>].png/.svg and one sidecar
         robot_fig/plan_<policy><seed>[_start<k>]_tau<t>[_<family>-<arm>].json with the numbers shown and the checks
  video --test bim_s<k> [--policy R] [--seed 0] [--tau 0] [--model vlm/isaac_varied] [--start 0] [--seconds 20]
      the course unicycle driving that tour (run_tour), plan view only, with a counter of elements inspected
      -> robot_fig/tour_<storey>.mp4 for the default tour (R, seed 0, tau 0, start 0), otherwise
         robot_fig/tour_<storey>_<policy><seed>[_start<k>]_tau<t>[_<family>-<arm>].mp4; sidecar .json beside it
  drive --tours FILE [--ops paired|all] [--workers 1] [--out NAME]
      the course unicycle (run_tour) over every reported tour: per model the operating points R@0, H@0, R@1, those
      of the file's paired differences and, in the _sim file, every policy at the model's simulator threshold
      (--ops all: every operating point in the file); 3 start points x tour seeds (R: 0-2; H, Q: 0) x 3 storeys
      -> robot_drive[_all][_sim].json: goals, captured, collisions, minimum clearance and order match per unique
         pass run, per model and operating point, per storey and in total
  summary --tours FILE [--out NAME]
      a JSON table of accuracy, macro F1, path length and views per element per model (family x arm) and operating
      point, with the file's bootstrap intervals and paired differences, plus per-family aggregates over the arms,
      and the drive confirmation of the same tours file when robot_drive[_all][_sim].json exists (run drive first)
      -> robot_summary.json (tours file without the simulator fit) or robot_summary_sim.json (with it)

CPU only (CUDA_VISIBLE_DEVICES=-1); ffmpeg (and ffprobe for the check) must be on PATH for the video.

Rulings (where the protocols are silent; each is the option a careful reviewer would want):
- Drawn tour. The file's numbers are means over 3 start points x 3 tour seeds; a figure draws one tour: policy R,
  tour seed 0, start point 0 (the walk's first registered camera position) unless asked otherwise, and prints that
  tour's own lengths and view counts. Before drawing, the script recomputes the chosen model's means at the drawn
  operating points with the same Storey machinery and refuses to draw when they differ from the file beyond its
  rounding (accuracy and macro F1 5e-5, length 0.05 m, views 5e-4), or when the operating point is not in the file.
  Its own trace of the drawn tour must equal Storey.run (length to 1e-6 m, views and predictions exactly).
- Re-inspection model. Pass 1 of policy R does not depend on the model; re-inspection does. The default model is
  the VLM of the Isaac Sim varied-light arm (vlm/isaac_varied), the model the lock-in protocol singles out in its
  sections 2 and 5. It was fixed before any figure and not chosen on real results; --model overrides it. --tau auto
  draws re-inspection at the model's simulator threshold when the file has one (the _sim file) and pass 1 only
  otherwise; a numeric --tau must be one of the file's operating points.
- Path. Each leg is the shortest path on robot.py's 8-connected plan-free grid (Dijkstra predecessors on the graph
  whose lengths the tours use; the same length as A*), drawn after robot.py's line-of-sight shortcut, which is the
  polyline the robot tracks in run_tour. Lengths printed are the planned graph lengths, as in the file.
- Viewpoint = the snapped camera position, where the robot stops; numbers give the visiting order over all passes;
  a thin line joins each viewpoint to the centroid of the element it inspects. Free space = the grid cells that are
  not occupied (the walk's 1.5 m discs minus the footprints); the 0.35 m inflation band is not drawn.
- Colours: pass 1 #257de0, re-inspection #f47230 (dataviz reference slots 1-2; validator --pairs all PASS, CVD dE
  26.6; orange contrast WARN 2.88 -> relief: legend plus secondary encoding, dashed line and square marker). Text is
  in ink only. Numbers in user text use a decimal comma, rounded half up (thresholds to 3 decimals).
- No codes. Storeys are written "1. kat" and files carry the storey number only. Every text of a figure and of the
  first and last video frames, and every text node of the SVG, is scanned for the storey's test-set name, plan
  name, clip and frame names, crop codes, element IDs and 'Kat_'; a hit refuses the output. No en or em dash.
- Video. run_tour is called once per pass with the pass's goals in node order, so its own nearest-neighbour + 2-opt
  order matches the tour's (agreement recorded); pass k starts at the robot's final pose of pass k - 1; the start
  heading is 0 rad as in robot_tours.cmd_drive. Default 20 fps x 20 s: 2.5 % of the frames still at the start, 7.5 %
  at the end, uniform drive time in between (speed-up = drive time / motion seconds). Field-of-view wedge: half angle
  atan(w / 2 fx) of the registered camera, radius 3 m, display only. Frames go to ffmpeg as raw RGBA (libx264, crf
  20, yuv420p); ffprobe checks frame count, size and duration. A drive check's min_clearance_m is null when the
  robot never came within 0.42 m of an occupied cell (robot.py computes the exact clearance only near obstacles).
- Layout is checked by numbers, never by eye: rendered label boxes must not overlap each other, and the title lines,
  counter and legend must stay on the canvas, off the map and apart (recorded per figure and for the last frame).
- Summary. The file's numbers are copied unchanged (the file has bootstrap intervals for accuracy and the paired
  differences only; none is added). Per-family aggregates over the arms: mean, SD (ddof 1), min and max; operating
  points at each model's simulator threshold are grouped as '<policy>@sim'; paired differences get the count of arms
  whose interval lies above or below zero. Output name by the file's simfit flag, so both files can be summarised.
- Groups (fix of 20 Dec). An operating point at a model's simulator threshold goes into the '<policy>@sim' group
  and, when that threshold is also one of the file's fixed thresholds (for example 1.0), into the fixed group too.
  A paired difference is grouped the same way side by side: it joins every group 'a - b' with a in the groups of
  its first side and b in those of its second ('contrast_groups', a list), so an arm whose simulator threshold is
  1.0 counts in both 'R@sim - R@0' and 'R@1 - R@0'.
- Re-inspection subtitle (fix of 20 Dec). N = elements whose first-view confidence is below the threshold, M = the
  elements re-inspected in passes 2-3, L = N - M. The L elements have a single candidate view (checked; the tours
  protocol keeps their single view and counts them) and are named in the figure; 'yok' is written only when
  N = 0. The sidecar records N, M, L, the extra views and metres and the elements still below after their last view.
- Drive confirmation (fix of 20 Dec). The tours protocol runs run_tour 'at the reported operating points'. The drive
  command takes, per model, R@0, H@0 and R@1 (the headline points), every point in the file's paired differences
  and, in the _sim file, R, H and Q at the model's simulator threshold (--ops all: every point in the file), over
  all its tours (3 start points x tour seeds 0-2 for R, seed 0 for H and Q) on every storey. Each tour is the trace
  of Storey.run (checked per tour; the model's means are recomputed against the file first, as for the figures).
  Each pass is driven as in the video: run_tour from the robot's final pose of the previous pass (pass 1: the start
  point, heading 0 rad) with the pass's views as goals. A pass's drive depends only on the storey, its start node,
  the start pose and its goal set (run_tour's seed draws only the localization noise, which is not used here), so
  identical passes across models, seeds and operating points are driven once, with seed 0, and shared. A tour is
  confirmed when no view was dropped from the plan as unreachable and every pass captured every goal with no
  timeout and no collision. Whether run_tour's own visiting order equals the planned order is recorded, not
  required (pass k >= 2 starts at the robot's pose, which may sit in a cell next to the planned end node's cell).
  Passes are driven level by level (all first passes, then all second passes, ...); --workers N > 1 shares them out
  over N processes, each loading the storeys itself; a fingerprint of every storey (grid, matrix, viewpoints) must
  equal the main process's. The summary cites the drive file of the same tours file (SHA-256 checked) and gives
  each row's driven and confirmed tour counts; without one it states that drive confirmation covers only the drawn
  tours of the figure and video sidecars.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import robot_tours as RT  # noqa: E402  (puts scripts/cmp728 and scripts/isaac on sys.path)

OUT = os.path.join(REPO, "work", "out", "samedata", "lockin")
FIG_DIR = os.path.join(OUT, "robot_fig")
SIMFIT = os.path.join(RT.OUT, "simfit.json")
DEFAULT_MODEL = "vlm/isaac_varied"
POLICIES = ("R", "H", "Q")

FAMILY_NAME = {"dino": "DINOv2 başlığı", "jepa": "V-JEPA 2 başlığı", "vlm": "Qwen2.5-VL-3B (LoRA)"}
ARM_NAME = {"sim25d": "2,5-B", "browser": "Tarayıcı", "isaac_varied": "Isaac Sim, çeşitli ışık",
            "isaac_single": "Isaac Sim, tek ışık", "isaac_even": "Isaac Sim, eşit ışık"}
ARM_NAME.update({k + "_nosite": v + ", şantiye öğeleri yok" for k, v in list(ARM_NAME.items())})
POLICY_TEXT = {"R": "her elemanın adayları arasından rastgele (tur tohumu {seed})",
               "H": "en uzun kırpma penceresi (en yakın bakış)",
               "Q": "benzetimde öğrenilen bakış kalitesi en yüksek aday"}
START_TEXT = ("yürüyüşün ilk kamera konumu", "yürüyüşün orta kamera konumu", "yürüyüşün son kamera konumu")

SURFACE, FREE, INK, INK2, MUTED, AXIS = "#ffffff", "#efeee9", "#0b0b0b", "#52514e", "#898781", "#c3c2b7"
OBST_T, OBST_O = "#3b3a37", "#bab8af"
PASS1, REINSP = "#257de0", "#f47230"
TOL = {"accuracy": 5e-5, "macro_f1": 5e-5, "length_per_storey_m": 0.05, "views_per_element": 5e-4}


# ------------------------------------------------------------------------------------------------ small helpers
def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(path: str) -> str:
    try:
        return os.path.relpath(path, REPO).replace("\\", "/")
    except ValueError:
        return path.replace("\\", "/")


def resolve(path: str) -> str:
    if os.path.exists(path):
        return os.path.abspath(path)
    p = os.path.join(REPO, path)
    if os.path.exists(p):
        return p
    raise SystemExit(f"no such file: {path}")


def write_new_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(data)


def write_new_json(path: str, obj) -> None:
    write_new_bytes(path, (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))


def refuse_existing(paths: list) -> None:
    there = [p for p in paths if os.path.exists(p)]
    if there:
        raise SystemExit("outputs exist (never overwritten): " + ", ".join(rel(p) for p in there))


def tr_num(x: float, nd: int = 1, strip: bool = False) -> str:
    """Decimal comma, half-up rounding: 149.65 -> '149,7'; strip drops trailing zeros (0.900 -> '0,9')."""
    q = Decimal(1).scaleb(-nd)
    s = str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))
    if strip and "." in s:
        s = s.rstrip("0").rstrip(".")
    return s.replace(".", ",")


def op_key(policy: str, tau: float) -> str:
    return f"{policy}@{float(tau):g}"


def parse_op(key: str) -> tuple:
    pol, tau = key.split("@")
    return pol, float(tau)


def tau_tag(tau: float) -> str:
    return f"{float(tau):g}"


def model_name(model: str) -> str:
    fam, arm = model.split("/")
    return f"{FAMILY_NAME[fam]}, {ARM_NAME[arm]}"


def fig_texts(fig) -> list:
    from matplotlib.text import Text
    return [t.get_text() for t in fig.findobj(Text)]


def assert_clean(texts, tokens) -> None:
    """Refuse any user text holding an internal code or an en/em dash."""
    bad = []
    for t in texts:
        if "\u2013" in t or "\u2014" in t:
            bad.append(("dash", t))
        for k in tokens:
            if k and k in t:
                bad.append((k, t))
    if bad:
        raise SystemExit(f"internal code or dash in user text ({len(bad)} hits; first token {bad[0][0]!r})")


def svg_texts(svg: bytes) -> list:
    """Every text node of an SVG (path data lives in attributes, so it is not scanned)."""
    return [m.group(1).decode("utf-8", "replace") for m in re.finditer(rb">([^<]+)<", svg)]


# ------------------------------------------------------------------------------------------------ storey loading
def load_plan(test: str) -> dict:
    """robot_tours.load_storey plus the plan footprints, camera field of view, storey number and the code tokens."""
    import realtest_loc as RL
    S = RT.load_storey(test)
    head = json.load(open(os.path.join(RT.TEST, test, "rows.json"), encoding="utf-8"))
    els, cam = None, None
    clips = sorted({r["clip"] for r in head["rows"]})
    for clip in clips:                                # the same loop as load_storey: the last view loaded is used
        for tg in S["tags"]:
            if os.path.exists(RL.reg_path(clip, S["plan"], tg)):
                _, cam, els = RL.load_view(clip, S["plan"], tg)
    tokens = {test, S["plan"], "Kat_", "bim_s"} | set(clips) | {r["frame"] for r in head["rows"]}
    tokens |= {os.path.splitext(r["frame"])[0] for r in head["rows"]} | {r["code"] for r in head["rows"]}
    tokens |= {e["guid"] for e in els} | {r["element"] for r in head["rows"]}
    return {"test": test, "S": S, "st": RT.Storey(S), "storey": int(head["storey"]),
            "els": [{"guid": e["guid"], "corners": e["corners"]} for e in els],
            "half_fov": math.atan(cam.width / (2.0 * cam.fx)), "tokens": tokens}


def load_fit(model: str, policy: str, simfit_path: str = SIMFIT):
    """The view-quality fit of the model (policy Q only; robot/simfit.json from robot_tours fit)."""
    if policy != "Q":
        return None
    if not os.path.exists(simfit_path):
        raise SystemExit("policy Q needs robot/simfit.json (robot_tours fit)")
    return json.load(open(simfit_path, encoding="utf-8"))["fits"][model]


# ------------------------------------------------------------------------------------------------ tours
def ordered(st, start: int, nodes: tuple) -> tuple:
    """The visiting sequence of Storey.tour: (node list starting at start, planned length, skipped nodes)."""
    sub = [start] + list(nodes)
    M = st.D[np.ix_(sub, sub)]
    order = st.R.plan_order(M, np.isfinite(M[0]))
    length = float(sum(M[order[k], order[k + 1]] for k in range(len(order) - 1)))
    return [sub[k] for k in order], length, len(sub) - len(order)


def trace(st, probs: dict, policy: str, seed: int, start: int, fit, tau: float) -> dict:
    """Storey.run for one tau, keeping every pass's visiting sequence."""
    V = st.S["views"]
    orders = {e: st.order(e, policy, seed, fit) for e in st.els}
    taken = {e: [orders[e][0]] for e in st.els}
    seq, L, skip = ordered(st, start, tuple(sorted(3 + taken[e][0] for e in st.els)))
    passes = [{"nodes": seq, "length": L, "skipped": skip, "elements": list(st.els)}]
    end = seq[-1]
    for _ in range(RT.MAX_VIEWS - 1):
        need = {}
        for e in st.els:
            fused = np.mean([probs[V[i]["code"]] for i in taken[e]], axis=0)
            if fused.max() < tau:
                j = st.next_view(orders[e], taken[e])
                if j is not None:
                    need[e] = j
        if not need:
            break
        seq, L, skip = ordered(st, end, tuple(sorted(3 + j for j in need.values())))
        passes.append({"nodes": seq, "length": L, "skipped": skip, "elements": sorted(need)})
        end = seq[-1]
        for e, j in need.items():
            taken[e].append(j)
    pred = {e: RT.CLASSES[int(np.argmax(np.mean([probs[V[i]["code"]] for i in taken[e]], axis=0)))] for e in st.els}
    return {"start": start, "passes": passes, "taken": taken, "pred": [pred[e] for e in st.els],
            "length": float(sum(p["length"] for p in passes)),
            "views": float(np.mean([len(taken[e]) for e in st.els]))}


def check_trace(st, probs, policy, seed, start, fit, tau, tr) -> dict:
    ref = st.run(probs, policy, seed, start, fit, (tau,))[tau]
    ok = abs(ref["length"] - tr["length"]) <= 1e-6 and ref["views"] == tr["views"] and ref["pred"] == tr["pred"]
    if not ok:
        raise SystemExit("trace differs from robot_tours.Storey.run")
    return {"length_m": ref["length"], "views": ref["views"], "equal_to_storey_run": True}


def recompute(plans: list, model: str, policy: str, fit, taus: tuple) -> dict:
    """The model's means over starts x tour seeds, as robot_tours.cmd_tours computes them."""
    fam, arm = model.split("/")
    acc = {t: [] for t in taus}
    f1 = {t: [] for t in taus}
    length = {t: [] for t in taus}
    views = {t: [] for t in taus}
    sts = [P["st"] for P in plans]
    for seed in (RT.SEEDS if policy == "R" else (0,)):
        for start in (0, 1, 2):
            per = [st.run(st.S["preds"][fam][arm], policy, seed, start, fit, taus) for st in sts]
            y = [st.S["el_label"][e] for st in sts for e in st.els]
            for tau in taus:
                cor = [c for p in per for c in p[tau]["correct"]]
                acc[tau].append(float(np.mean(cor)))
                f1[tau].append(RT.macro_f1(y, [x for p in per for x in p[tau]["pred"]]))
                length[tau].append([p[tau]["length"] for p in per])
                views[tau].append([p[tau]["views"] for p in per])
    return {tau: {"accuracy": float(np.mean(acc[tau])), "macro_f1": float(np.mean(f1[tau])),
                  "length_per_storey_m": np.mean(length[tau], axis=0).tolist(),
                  "views_per_element": float(np.mean(views[tau]))} for tau in taus}


def file_check(plans, model, policy, fit, taus, summ: dict) -> dict:
    got = recompute(plans, model, policy, fit, taus)
    out, bad = {}, []
    for tau in taus:
        f = summ[op_key(policy, tau)]
        g = got[tau]
        d = {k: float(np.max(np.abs(np.asarray(g[k], float) - np.asarray(f[k], float)))) for k in TOL}
        out[op_key(policy, tau)] = {"max_abs_diff": {k: round(v, 6) for k, v in d.items()},
                                    "file": {k: f[k] for k in TOL}, "ok": all(d[k] <= TOL[k] + 1e-9 for k in TOL)}
        if not out[op_key(policy, tau)]["ok"]:
            bad.append(op_key(policy, tau))
    if bad:
        raise SystemExit(f"recomputed means differ from the tours file at {bad}: {json.dumps(out)}")
    return out


def node_xy(S: dict, n: int) -> np.ndarray:
    return np.asarray(S["starts"][n] if n < 3 else S["views"][n - 3]["snap"], float)


def leg_paths(S: dict, seq: list) -> list:
    """Shortest grid path of every leg (Dijkstra predecessors), its graph length, the tour matrix length and the
    line-of-sight shortcut polyline that is drawn."""
    grid = S["grid"]
    if len(seq) < 2:
        return []
    cells = [tuple(int(v) for v in grid.world_to_cell(node_xy(S, n))) for n in seq]
    D, PRED = grid.dijkstra(cells[:-1])
    _, node = grid.free_graph()
    out = []
    for k in range(len(seq) - 1):
        path = grid.path_cells(PRED[k], cells[k], cells[k + 1])
        if path is None:
            raise SystemExit("a tour leg has no grid path")
        pts = np.vstack([node_xy(S, seq[k])[None], grid.cell_to_world(np.array(path)), node_xy(S, seq[k + 1])[None]])
        W = grid.shortcut(pts)
        out.append({"xy": W, "graph_m": float(D[k, node[cells[k + 1]]]), "plan_m": float(S["D"][seq[k], seq[k + 1]]),
                    "drawn_m": float(np.hypot(*np.diff(W, axis=0).T).sum()) if len(W) > 1 else 0.0})
    return out


# ------------------------------------------------------------------------------------------------ drive (run_tour)
def drive_pass(S: dict, pose: tuple, nodes: list, seed: int = 0) -> tuple:
    """run_tour over one pass (nodes = [start node] + views in planned order; goals given in node order) from pose.
    Returns (run_tour result, check dict without the pass number)."""
    import robot as R
    V = S["views"]
    goals = [{"id": str(n - 3), "x": float(V[n - 3]["snap"][0]), "y": float(V[n - 3]["snap"][1]),
              "psi": float(V[n - 3]["psi"])} for n in sorted(nodes[1:])]
    res = R.run_tour(S["grid"], pose, goals, seed=seed, snap_m=RT.SNAP)
    tot = res["totals"]
    mc = [g["min_clearance"] for g in res["goals"] if g["min_clearance"] is not None]
    chk = {"goals": tot["n_goals"], "captured": tot["captured"], "timeout": tot["timeout"],
           "unreachable": tot["unreachable"], "collisions": tot["collisions"],
           "order_matches_plan": res["order"] == [str(n - 3) for n in nodes[1:]],
           "driven_m": round(float(tot["distance"]), 2), "time_s": round(float(tot["time"]), 1),
           "min_clearance_m": round(float(min(mc)), 4) if mc else None}
    return res, chk


def drive(P: dict, tr: dict, seed: int = 0) -> dict:
    """The course unicycle over the traced passes; trajectory concatenated, capture events, per-pass checks."""
    S = P["S"]
    V = S["views"]
    x0, y0 = node_xy(S, tr["start"])
    pose = (float(x0), float(y0), 0.0)
    parts, events, legs, checks, t_off = [], [], [], [], 0.0
    for k, ps in enumerate(tr["passes"]):
        res, chk = drive_pass(S, pose, ps["nodes"], seed=seed)
        T = res["trajectory"]
        sl = slice(0 if k == 0 else 1, None)
        parts.append({key: np.asarray(T[key], float)[sl] + (t_off if key == "t" else 0.0)
                      for key in ("t", "x", "y", "psi")} | {"pass": k})
        for g in res["goals"]:
            if g["status"] == "captured":
                i = int(g["id"])
                events.append({"t": t_off + float(g["t_end"]), "view": i, "element": V[i]["element"], "pass": k})
            if g["path_xy"] is not None:
                legs.append({"xy": np.asarray(g["path_xy"], float), "pass": k})
        checks.append({"pass": k + 1} | chk)
        t_off += float(T["t"][-1])
        pose = (float(T["x"][-1]), float(T["y"][-1]), float(T["psi"][-1]))
    traj = {key: np.concatenate([p[key] for p in parts]) for key in ("t", "x", "y", "psi")}
    traj["pass"] = np.concatenate([np.full(len(p["t"]), p["pass"]) for p in parts])
    return {"traj": traj, "events": sorted(events, key=lambda e: e["t"]), "legs": legs, "checks": checks,
            "time_s": float(traj["t"][-1])}


# ------------------------------------------------------------------------------------------------ drawing
def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 8.0, "text.color": INK, "axes.edgecolor": AXIS, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "legend.frameon": False, "svg.fonttype": "none",
        "svg.hashsalt": "lockin-robotviz", "pdf.fonttype": 42, "axes.unicode_minus": True,
    })
    return plt


def free_bounds(grid, margin: float = 1.0) -> tuple:
    rr, cc = np.nonzero(~grid.occ)
    x0, y0 = grid.cell_to_world(np.array([rr.min(), cc.min()]))
    x1, y1 = grid.cell_to_world(np.array([rr.max(), cc.max()]))
    return x0 - margin, x1 + margin, y0 - margin, y1 + margin


def centroid(corners) -> np.ndarray:
    from shapely.geometry import Polygon
    c = Polygon(corners).centroid
    return np.array([c.x, c.y])


def draw_base(ax, P: dict, ext: tuple, raster: bool = False) -> None:
    """Free space, the footprints (inspected darker), limits, equal aspect, no axes."""
    from matplotlib.collections import PatchCollection
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Polygon as MPoly
    grid = P["S"]["grid"]
    free = (~grid.occ).astype(float)
    if raster:
        gx = [grid.origin[0], grid.origin[0] + grid.shape[1] * grid.res,
              grid.origin[1], grid.origin[1] + grid.shape[0] * grid.res]
        ax.imshow(free, origin="lower", extent=gx, cmap=ListedColormap([SURFACE, FREE]), vmin=0, vmax=1,
                  interpolation="nearest", zorder=1)
    else:
        xs = grid.origin[0] + (np.arange(grid.shape[1]) + 0.5) * grid.res
        ys = grid.origin[1] + (np.arange(grid.shape[0]) + 0.5) * grid.res
        ax.contourf(xs, ys, free, levels=[0.5, 1.5], colors=[FREE], zorder=1, antialiased=True)
    inspected = set(P["S"]["el_label"])
    x0, x1, y0, y1 = ext
    pt, po = [], []
    for e in P["els"]:
        c = np.asarray(e["corners"], float)
        if c[:, 0].max() < x0 or c[:, 0].min() > x1 or c[:, 1].max() < y0 or c[:, 1].min() > y1:
            continue
        (pt if e["guid"] in inspected else po).append(MPoly(c, closed=True))
    ax.add_collection(PatchCollection(po, facecolor=OBST_O, edgecolor="none", zorder=2))
    ax.add_collection(PatchCollection(pt, facecolor=OBST_T, edgecolor="none", zorder=2.1))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()


def scale_bar(ax, grid, ext: tuple) -> None:
    """A 10 m bar (5 m on plans narrower than 30 m) in the corner with the least free space under it."""
    x0, x1, y0, y1 = ext
    L = 10.0 if x1 - x0 > 30.0 else 5.0
    best = None
    for cx, cy in ((x0 + 0.8, y0 + 0.7), (x1 - 0.8 - L, y0 + 0.7), (x0 + 0.8, y1 - 1.6), (x1 - 0.8 - L, y1 - 1.6)):
        xy = np.column_stack([np.linspace(cx, cx + L, 50), np.full(50, cy + 0.4)])
        rc = grid.world_to_cell(xy)
        inside = grid.in_bounds(rc)
        hit = int(np.sum(~grid.occ[rc[inside, 0], rc[inside, 1]]))
        if best is None or hit < best[0]:
            best = (hit, cx, cy)
    _, cx, cy = best
    ax.plot([cx, cx + L], [cy, cy], color=INK, lw=1.2, solid_capstyle="butt", zorder=8)
    for xe in (cx, cx + L):
        ax.plot([xe, xe], [cy - 0.2, cy + 0.2], color=INK, lw=1.0, zorder=8)
    ax.text(cx + L / 2, cy + 0.3, f"{L:.0f} m", ha="center", va="bottom", fontsize=6.5, color=INK, zorder=8)


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def place_labels(ax, pts, texts, fs: float, avoid, r_pt: float = 2.8, gap: float = 3.0) -> list:
    """Greedy label offsets (points) that avoid earlier labels, markers and the axes edge. Returns (dx, dy, cost)."""
    fig = ax.figure
    ax.apply_aspect()
    s = 72.0 / fig.dpi
    Pp = ax.transData.transform(np.asarray(pts, float)) * s
    A = ax.transData.transform(np.asarray(avoid, float)) * s if len(avoid) else np.zeros((0, 2))
    bb = ax.get_window_extent()
    box_ax = (bb.x0 * s, bb.y0 * s, bb.x1 * s, bb.y1 * s)
    placed, out = [], []
    for (px, py), t in zip(Pp, texts):
        w, h = 0.6 * fs * len(t), 0.72 * fs
        cands = [(gap, gap), (gap, -gap - h), (-gap - w, gap), (-gap - w, -gap - h), (-w / 2, gap + 1.5),
                 (-w / 2, -gap - 1.5 - h), (gap + 1.5, -h / 2), (-gap - 1.5 - w, -h / 2)]
        best = None
        for dx, dy in cands:
            b = (px + dx, py + dy, px + dx + w, py + dy + h)
            cost = 3 * sum(_overlap(b, q) for q in placed)
            cost += sum(_overlap(b, (a[0] - r_pt, a[1] - r_pt, a[0] + r_pt, a[1] + r_pt)) for a in A)
            cost += 5 * (b[0] < box_ax[0] or b[1] < box_ax[1] or b[2] > box_ax[2] or b[3] > box_ax[3])
            if best is None or cost < best[0]:
                best = (cost, dx, dy, b)
        placed.append(best[3])
        out.append((best[1], best[2], best[0]))
    return out


def rendered_overlaps(fig, artists) -> int:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bbs = [a.get_window_extent(r) for a in artists]
    n = 0
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            a, b = bbs[i], bbs[j]
            if min(a.x1, b.x1) - max(a.x0, b.x0) > 0.5 and min(a.y1, b.y1) - max(a.y0, b.y0) > 0.5:
                n += 1
    return n


def layout_report(fig, ax, items: list) -> dict:
    """Numeric layout check (no image is looked at): named text or legend artists that leave the canvas, overlap
    the map axes box, or overlap each other."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    w, h = fig.canvas.get_width_height()
    boxes = [(n, a.get_window_extent(r)) for n, a in items]
    axb = ax.get_window_extent(r)

    def hit(a, b):
        return min(a.x1, b.x1) - max(a.x0, b.x0) > 0.5 and min(a.y1, b.y1) - max(a.y0, b.y0) > 0.5
    return {"outside_canvas": [n for n, b in boxes if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > w + 0.5 or b.y1 > h + 0.5],
            "over_map": [n for n, b in boxes if hit(b, axb)],
            "overlapping": [[boxes[i][0], boxes[j][0]] for i in range(len(boxes)) for j in range(i + 1, len(boxes))
                            if hit(boxes[i][1], boxes[j][1])]}


def plan_figure(P: dict, tr: dict, legs: list, lines: list, has_reinsp: bool) -> tuple:
    """One storey's plan figure. Returns (png bytes, svg bytes, stats)."""
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plt = mpl()
    S = P["S"]
    V = S["views"]
    ext = free_bounds(S["grid"])
    asp = (ext[1] - ext[0]) / (ext[3] - ext[2])
    W = 7.0
    n_leg = 10 if has_reinsp else 8                       # legend entries, three columns
    top, bottom = 0.16 + 0.15 * len(lines), 0.17 + 0.15 * math.ceil(n_leg / 3)
    mh = W / asp
    fig = plt.figure(figsize=(W, top + mh + bottom))
    H = top + mh + bottom
    ax = fig.add_axes([0.0, bottom / H, 1.0, mh / H])
    draw_base(ax, P, ext)
    cen = {e["guid"]: centroid(e["corners"]) for e in P["els"]}
    seqs = [[n for n in ps["nodes"][1:]] for ps in tr["passes"]]
    for k, seq in enumerate(seqs):
        col = PASS1 if k == 0 else REINSP
        for n in seq:
            a, b = node_xy(S, n), cen[V[n - 3]["element"]]
            ax.plot([a[0], b[0]], [a[1], b[1]], color=col, lw=0.45, alpha=0.45, zorder=3)
    for lg, k in legs:
        ax.plot(lg["xy"][:, 0], lg["xy"][:, 1], color=PASS1 if k == 0 else REINSP, lw=1.3 if k == 0 else 1.15,
                ls="-" if k == 0 else (0, (4, 2)), solid_joinstyle="round", solid_capstyle="round", zorder=4 + k * 0.1)
    pts, texts, order = [], [], 0
    for k, seq in enumerate(seqs):
        xy = np.array([node_xy(S, n) for n in seq]) if seq else np.zeros((0, 2))
        if len(xy):
            ax.plot(xy[:, 0], xy[:, 1], ls="none", marker="o" if k == 0 else "s", ms=4.6 if k == 0 else 4.4,
                    mfc=PASS1 if k == 0 else REINSP, mec=SURFACE, mew=0.6, zorder=6)
        for p in xy:
            order += 1
            pts.append(p)
            texts.append(str(order))
    s0 = node_xy(S, tr["start"])
    end = node_xy(S, tr["passes"][-1]["nodes"][-1])
    ax.plot([s0[0]], [s0[1]], ls="none", marker="*", ms=11, mfc=INK, mec=SURFACE, mew=0.8, zorder=7)
    ax.plot([end[0]], [end[1]], ls="none", marker="o", ms=8.5, mfc="none", mec=INK, mew=1.2, zorder=7)
    scale_bar(ax, S["grid"], ext)
    fs = 5.2
    offs = place_labels(ax, pts, texts, fs, pts + [s0, end])
    anns = []
    for p, t, (dx, dy, _) in zip(pts, texts, offs):
        anns.append(ax.annotate(t, xy=(p[0], p[1]), xytext=(dx, dy), textcoords="offset points", ha="left",
                                va="baseline", fontsize=fs, color=INK, zorder=9,
                                path_effects=[pe.withStroke(linewidth=1.6, foreground=SURFACE)]))
    y = 1.0 - 0.10 / H
    heads = [fig.text(0.0, y, lines[0], ha="left", va="top", fontsize=9.0, weight="semibold", color=INK)]
    for i, ln in enumerate(lines[1:]):
        heads.append(fig.text(0.0, y - (0.2 + 0.15 * i) / H, ln, ha="left", va="top", fontsize=7.0, color=INK2))
    handles = [Patch(fc=FREE, ec="none"), Patch(fc=OBST_T, ec="none"), Patch(fc=OBST_O, ec="none"),
               Line2D([], [], color=PASS1, lw=1.3),
               Line2D([], [], ls="none", marker="o", ms=4.6, mfc=PASS1, mec=SURFACE)]
    labels = ["Serbest alan", "Denetlenen kolon ve perdeler", "Diğer kolon ve perdeler", "1. geçiş yolu",
              "1. geçiş bakış noktaları (sayı: ziyaret sırası)"]
    if has_reinsp:
        handles += [Line2D([], [], color=REINSP, lw=1.15, ls=(0, (4, 2))),
                    Line2D([], [], ls="none", marker="s", ms=4.4, mfc=REINSP, mec=SURFACE)]
        labels += ["Yeniden bakış yolu", "Yeniden bakış noktaları"]
    handles += [Line2D([], [], color=MUTED, lw=0.6), Line2D([], [], ls="none", marker="*", ms=9, mfc=INK, mec=SURFACE),
                Line2D([], [], ls="none", marker="o", ms=7, mfc="none", mec=INK, mew=1.1)]
    labels += ["Bakış hattı (bakış noktasından elemana)", "Başlangıç", "Bitiş"]
    if len(labels) != n_leg:
        raise SystemExit("legend entry count differs from the layout")
    leg = fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, (bottom - 0.06) / H), ncol=3,
                     fontsize=6.6, handlelength=2.0, columnspacing=1.6, handletextpad=0.6, borderaxespad=0.0)
    texts_all = fig_texts(fig)
    assert_clean(texts_all, P["tokens"])
    stats = {"labels": len(anns), "label_cost_estimate": int(sum(o[2] for o in offs)),
             "label_overlaps_rendered": rendered_overlaps(fig, anns), "size_in": [W, round(H, 3)],
             "layout": layout_report(fig, ax, [(f"text{i}", t) for i, t in enumerate(heads)] + [("legend", leg)])}
    png, svg = io.BytesIO(), io.BytesIO()
    fig.savefig(png, format="png", dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.04,
                metadata={"Software": None})
    from PIL import Image
    stats["png_px"] = list(Image.open(io.BytesIO(png.getvalue())).size)
    fig.savefig(svg, format="svg", facecolor=SURFACE, bbox_inches="tight", pad_inches=0.04, metadata={"Date": None})
    plt.close(fig)
    sv = svg.getvalue().replace(b"\r\n", b"\n")
    assert_clean(svg_texts(sv), P["tokens"])
    return png.getvalue(), sv, stats


# ------------------------------------------------------------------------------------------------ figures command
def reinsp_counts(st, probs: dict, tr: dict, tau: float) -> dict:
    """N elements below tau on their first view, M re-inspected (passes 2-3), L = N - M kept with their single view
    (each must have one candidate only), the extra views and metres, and the elements still below at the end."""
    V = st.S["views"]

    def conf(views):
        return float(np.max(np.mean([probs[V[i]["code"]] for i in views], axis=0)))
    below = {e for e in st.els if conf(tr["taken"][e][:1]) < tau}
    reinsp = {e for ps in tr["passes"][1:] for e in ps["elements"]}
    if not reinsp <= below:
        raise SystemExit("a re-inspected element was not below the threshold on its first view")
    single = below - reinsp
    if any(len(st.cand[e]) != 1 for e in single):
        raise SystemExit("an element below the threshold with more than one view was not re-inspected")
    return {"tau": float(tau), "below_first_view": len(below), "reinspected": len(reinsp),
            "single_view_kept": len(single), "extra_views": sum(len(ps["nodes"]) - 1 for ps in tr["passes"][1:]),
            "extra_m": round(tr["length"] - tr["passes"][0]["length"], 2),
            "below_after_last_view": sum(conf(tr["taken"][e]) < tau for e in st.els)}


def reinsp_lines(c: dict, L1: float, total: float) -> list:
    """Subtitle lines of the re-inspection counts (Turkish; decimal comma)."""
    n, m, k = c["below_first_view"], c["reinspected"], c["single_view_kept"]
    if n == 0:
        return ["İlk bakışta eşiğin altında kalan eleman yok"]
    if m == 0:
        return [f"İlk bakışta eşiğin altında {n} eleman; tek bakış{'ları' if n > 1 else 'ı'} olduğundan "
                "yeniden bakılamadı"]
    out = [f"İlk bakışta eşiğin altında {n} eleman: {m} elemana yeniden bakıldı ({c['extra_views']} ek bakış, "
           f"+{tr_num(total - L1)} m; toplam {tr_num(total)} m)"]
    if k:
        out.append(f"Tek bakışı olan {k} eleman yeniden bakılamadı")
    return out


def fig_tag(policy: str, seed: int, start: int, tau: float, model: str | None) -> str:
    t = f"{policy}{seed}" + (f"_start{start}" if start else "") + f"_tau{tau_tag(tau)}"
    return t + (f"_{model.replace('/', '-')}" if model and tau > 0 else "")


def cmd_figures(tours_path: str, policy: str = "R", seed: int = 0, start: int = 0, model: str = DEFAULT_MODEL,
                tau="auto", out_dir: str = FIG_DIR, loader=load_plan, simfit_path: str = SIMFIT,
                log: bool = True) -> dict:
    tours_path = resolve(tours_path)
    tours = json.load(open(tours_path, encoding="utf-8"))
    if model not in tours["models"]:
        raise SystemExit(f"model {model} is not in the tours file")
    m = tours["models"][model]
    if tau == "auto":
        t_re = m["tau_sim"] if m.get("tau_sim") is not None else None
    elif tau in ("none", None):
        t_re = None
    else:
        t_re = float(tau)
    t_re = None if t_re is not None and t_re <= 0 else t_re
    taus = (0.0,) + ((t_re,) if t_re is not None else ())
    for t in taus:
        if op_key(policy, t) not in m["summary"]:
            raise SystemExit(f"operating point {op_key(policy, t)} is not in the tours file")
    t_draw = t_re if t_re is not None else 0.0
    tag = fig_tag(policy, seed, start, t_draw, model)
    plans = [loader(t) for t in tours["tests"]]
    outs = [os.path.join(out_dir, f"plan_{P['storey']}_{tag}.{x}") for P in plans for x in ("png", "svg")]
    side = os.path.join(out_dir, f"plan_{tag}.json")
    refuse_existing(outs + [side])
    fit = load_fit(model, policy, simfit_path)
    t0 = time.time()
    check = file_check(plans, model, policy, fit, taus, m["summary"])
    fam, arm = model.split("/")
    sim_tau = m.get("tau_sim") is not None and t_re is not None and op_key(policy, t_re) == op_key(policy, m["tau_sim"])
    per, blobs = [], []
    for P in plans:
        st, S = P["st"], P["S"]
        probs = S["preds"][fam][arm]
        tr = trace(st, probs, policy, seed, start, fit, t_draw)
        same = check_trace(st, probs, policy, seed, start, fit, t_draw, tr)
        legs, leg_info = [], []
        for k, ps in enumerate(tr["passes"]):
            L = leg_paths(S, ps["nodes"])
            legs += [(lg, k) for lg in L]
            leg_info.append({"pass": k + 1, "views": len(ps["nodes"]) - 1, "elements": len(ps["elements"]),
                             "planned_m": round(ps["length"], 2), "skipped_unreachable": ps["skipped"],
                             "drawn_m": round(sum(lg["drawn_m"] for lg in L), 2),
                             "max_leg_graph_minus_plan_m": float(max([abs(lg["graph_m"] - lg["plan_m"]) for lg in L]
                                                                     or [0.0]))})
        if any(li["max_leg_graph_minus_plan_m"] > 1e-6 for li in leg_info):
            raise SystemExit("a drawn leg's graph length differs from the tour matrix")
        drv = drive(P, tr, seed=seed)
        n_el = len(st.els)
        L1 = tr["passes"][0]["length"]
        lines = [f"{P['storey']}. kat: A* denetim turu",
                 "İlk bakış: " + POLICY_TEXT[policy].format(seed=seed) + f"; başlangıç: {START_TEXT[start]}",
                 f"1. geçiş: {n_el} eleman, {n_el} bakış, A* yolu {tr_num(L1)} m"]
        counts = None
        if t_re is not None:
            src = "benzetimden öğrenilen" if sim_tau else "sabit"
            head = f"Yeniden bakış: {src} güven eşiği {tr_num(t_re, 3, strip=True)}, model {model_name(model)}"
            lines.append(head)
            counts = reinsp_counts(st, probs, tr, t_re)
            lines += reinsp_lines(counts, L1, tr["length"])
        png, svg, stats = plan_figure(P, tr, legs, lines, t_re is not None)
        name = f"plan_{P['storey']}_{tag}"
        blobs += [(os.path.join(out_dir, name + ".png"), png), (os.path.join(out_dir, name + ".svg"), svg)]
        per.append({"storey": f"{P['storey']}. kat", "elements": n_el, "passes": leg_info, "reinspection": counts,
                    "total_planned_m": round(tr["length"], 2), "views_per_element": round(tr["views"], 4),
                    "trace_check": same, "drive": drv["checks"], "figure": stats,
                    "files": [rel(os.path.join(out_dir, name + x)) for x in (".png", ".svg")], "text": lines})
    for path, data in blobs:
        write_new_bytes(path, data)
    meta = {"format": "lockin-robotviz-figures/1", "protocol": "docs/superpowers/specs/2026-12-20-lockin-protocol.md "
            "section 7; " + RT.PROTOCOL, "tours_file": rel(tours_path), "tours_sha256": sha256(tours_path),
            "policy": policy, "seed": seed, "start": start, "model": model, "model_name": model_name(model),
            "tau": t_draw, "tau_from_sim": bool(sim_tau), "file_check": check, "storeys": per,
            "script_sha256": sha256(os.path.abspath(__file__)), "seconds": round(time.time() - t0, 1)}
    write_new_json(side, meta)
    if log:
        import paths
        paths.log_line(f"lockin_robotviz figures {tag}: {len(plans)} storeys -> {rel(out_dir)} "
                       f"(file check ok, drive collisions {sum(c['collisions'] for p in per for c in p['drive'])})")
    print(json.dumps({"figures": [rel(p) for p, _ in blobs], "sidecar": rel(side)}, ensure_ascii=False))
    return meta


# ------------------------------------------------------------------------------------------------ video command
def frame_times(T: float, n: int) -> tuple:
    a, b = int(round(n * 0.025)), int(round(n * 0.075))
    k = n - a - b
    if k < 2:
        raise SystemExit("too few frames for the video")
    return np.concatenate([np.zeros(a), np.linspace(0.0, T, k), np.full(b, T)]), k


def render_video(P: dict, tr: dict, drv: dict, dest: str, seconds: float = 20.0, fps: int = 20,
                 size=(1280, 720)) -> dict:
    """Plan-view frames piped to ffmpeg (raw RGBA -> H.264 MP4) at dest (must not exist)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Wedge
    ff = shutil.which("ffmpeg")
    if not ff:
        raise SystemExit("ffmpeg not found on PATH")
    if os.path.exists(dest):
        raise SystemExit(f"{rel(dest)} exists")
    plt = mpl()
    S = P["S"]
    import robot as R
    fig = plt.figure(figsize=(size[0] / 100.0, size[1] / 100.0), dpi=100)
    ax = fig.add_axes([0.015, 0.10, 0.97, 0.75])
    ext = free_bounds(S["grid"])
    draw_base(ax, P, ext, raster=True)
    for lg in drv["legs"]:
        ax.plot(lg["xy"][:, 0], lg["xy"][:, 1], color=AXIS, lw=0.9, ls=(0, (3, 2)), zorder=3)
    T = drv["traj"]
    npass = int(T["pass"].max()) + 1
    trails = [ax.plot([], [], color=PASS1 if k == 0 else REINSP, lw=1.6, zorder=4.5)[0] for k in range(npass)]
    seqs = [ps["nodes"][1:] for ps in tr["passes"]]
    marks = []
    for k, seq in enumerate(seqs):
        xy = np.array([node_xy(S, n) for n in seq])
        col = PASS1 if k == 0 else REINSP
        sc = ax.scatter(xy[:, 0], xy[:, 1], s=30 if k == 0 else 26, marker="o" if k == 0 else "s",
                        facecolors="none", edgecolors=col, linewidths=1.1, zorder=6)
        marks.append((sc, [n - 3 for n in seq], col))
    s0 = node_xy(S, tr["start"])
    ax.plot([s0[0]], [s0[1]], ls="none", marker="*", ms=13, mfc=INK, mec=SURFACE, mew=0.8, zorder=7)
    hf = math.degrees(P["half_fov"])
    fov = Wedge((T["x"][0], T["y"][0]), 3.0, 0, 1, fc=INK, alpha=0.12, ec="none", zorder=7.5)
    ax.add_patch(fov)
    body = Circle((T["x"][0], T["y"][0]), R.RADIUS, fc=INK, ec=SURFACE, lw=0.8, zorder=8)
    ax.add_patch(body)
    head, = ax.plot([], [], color=SURFACE, lw=1.6, zorder=9)
    n_el = len(tr["taken"])
    n_views = sum(len(s) for s in seqs)
    ttl = fig.text(0.015, 0.965, f"{P['storey']}. kat: robotun A* denetim turu", ha="left", va="top", fontsize=17,
                   weight="semibold", color=INK)
    sub0 = fig.text(0.015, 0.915, "Plan görünümü; tek tekerlekli robot modeli (en fazla 0,5 m/s ve 1,0 rad/s), "
                    "yarıçap 0,30 m", ha="left", va="top", fontsize=11, color=INK2)
    cnt = fig.text(0.985, 0.965, "", ha="right", va="top", fontsize=19, weight="semibold", color=INK)
    sub = fig.text(0.985, 0.905, "", ha="right", va="top", fontsize=11, color=INK2)
    handles = [Line2D([], [], color=PASS1, lw=1.6), Line2D([], [], color=AXIS, lw=0.9, ls=(0, (3, 2))),
               Line2D([], [], ls="none", marker="o", ms=6, mfc=PASS1, mec=PASS1),
               Line2D([], [], ls="none", marker="o", ms=10, mfc=INK, mec=SURFACE),
               Line2D([], [], ls="none", marker="*", ms=11, mfc=INK, mec=SURFACE)]
    labels = ["Robotun izi (1. geçiş)", "Planlanan yol", "Bakış noktası (dolu: bakıldı)",
              "Robot ve kamera görüş alanı", "Başlangıç"]
    if npass > 1:
        handles.insert(1, Line2D([], [], color=REINSP, lw=1.6))
        labels.insert(1, "Robotun izi (yeniden bakış)")
    leg = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=len(labels),
                     fontsize=9.5 if npass == 1 else 8.5, handlelength=1.8, columnspacing=1.4)
    layout = None
    n = int(round(seconds * fps))
    tf, k_motion = frame_times(drv["time_s"], n)
    speed = drv["time_s"] / (k_motion / fps)
    idx = np.clip(np.searchsorted(T["t"], tf, side="right") - 1, 0, len(T["t"]) - 1)
    ev_t = np.array([e["t"] for e in drv["events"]])
    w, h = fig.canvas.get_width_height()
    part = dest + ".part"
    if os.path.exists(part):
        raise SystemExit(f"{rel(part)} exists")
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
           "-threads", "2", "-movflags", "+faststart", "-f", "mp4", part]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    texts_seen = []
    try:
        for f, (t, i) in enumerate(zip(tf, idx)):
            done = int(np.sum(ev_t <= t + 1e-9))
            seen = {e["view"] for e in drv["events"][:done]}
            els_seen = len({e["element"] for e in drv["events"][:done]})
            re_views = sum(1 for e in drv["events"][:done] if e["pass"] > 0)
            for sc, vids, col in marks:
                sc.set_facecolors([col if v in seen else "none" for v in vids])
            for k, tl in enumerate(trails):
                sel = np.nonzero(T["pass"][: i + 1] == k)[0]
                tl.set_data(T["x"][sel], T["y"][sel])
            x, y, p = T["x"][i], T["y"][i], T["psi"][i]
            body.center = (x, y)
            fov.set_center((x, y))
            fov.set_theta1(math.degrees(p) - hf)
            fov.set_theta2(math.degrees(p) + hf)
            head.set_data([x, x + 0.45 * math.cos(p)], [y, y + 0.45 * math.sin(p)])
            cnt.set_text(f"İncelenen eleman: {els_seen} / {n_el}")
            mm, ss = divmod(int(round(t)), 60)
            sub.set_text(f"Bakış: {len(seen)} / {n_views}" + (f" ({re_views} yeniden bakış)" if npass > 1 else "")
                         + f"   Süre: {mm} dk {ss:02d} s   (×{tr_num(speed, 0)} hızlandırılmış)")
            fig.canvas.draw()
            if f in (0, len(tf) - 1):
                texts_seen += fig_texts(fig)
                assert_clean(texts_seen, P["tokens"])
            if f == len(tf) - 1:
                layout = layout_report(fig, ax, [("title", ttl), ("subtitle", sub0), ("counter", cnt),
                                                 ("status", sub), ("legend", leg)])
            proc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        if proc.wait() != 0:
            raise SystemExit(f"ffmpeg failed: {err[-800:]}")
    except BaseException:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if os.path.exists(part):
            os.remove(part)
        raise
    finally:
        plt.close(fig)
    if os.path.exists(dest):
        os.remove(part)
        raise SystemExit(f"{rel(dest)} appeared meanwhile")
    os.rename(part, dest)
    final = {"frames": len(tf), "fps": fps, "seconds": round(len(tf) / fps, 2), "size": [w, h],
             "speedup": round(speed, 2), "elements": n_el, "views": n_views,
             "elements_counted_at_end": len({e["element"] for e in drv["events"]}), "layout_last_frame": layout,
             "ffmpeg": subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.splitlines()[0]}
    final["ffprobe"] = probe(dest)
    return final


def probe(path: str) -> dict | None:
    fp = shutil.which("ffprobe")
    if not fp:
        return None
    r = subprocess.run([fp, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=codec_name,width,height,nb_read_frames,pix_fmt:format=duration", "-of", "json", path],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return {"error": r.stderr[-300:]}
    d = json.loads(r.stdout)
    s = d["streams"][0]
    return {"codec": s.get("codec_name"), "width": s.get("width"), "height": s.get("height"),
            "pix_fmt": s.get("pix_fmt"), "frames": int(s.get("nb_read_frames", 0)),
            "duration_s": round(float(d["format"]["duration"]), 3)}


def cmd_video(test: str, policy: str = "R", seed: int = 0, tau="0", model: str = DEFAULT_MODEL, start: int = 0,
              seconds: float = 20.0, fps: int = 20, out_dir: str = FIG_DIR, loader=load_plan,
              simfit_path: str = SIMFIT, log: bool = True) -> dict:
    if tau == "sim":
        if not os.path.exists(simfit_path):
            raise SystemExit("--tau sim needs robot/simfit.json")
        t = float(json.load(open(simfit_path, encoding="utf-8"))["fits"][model]["tau"])
    else:
        t = float(tau)
    P = loader(test)
    default = policy == "R" and seed == 0 and t == 0 and start == 0
    base = f"tour_{P['storey']}" + ("" if default else "_" + fig_tag(policy, seed, start, t, model))
    dest, side = os.path.join(out_dir, base + ".mp4"), os.path.join(out_dir, base + ".json")
    refuse_existing([dest, side])
    os.makedirs(out_dir, exist_ok=True)
    fit = load_fit(model, policy, simfit_path)
    fam, arm = model.split("/")
    st = P["st"]
    t0 = time.time()
    tr = trace(st, P["S"]["preds"][fam][arm], policy, seed, start, fit, t)
    same = check_trace(st, P["S"]["preds"][fam][arm], policy, seed, start, fit, t, tr)
    drv = drive(P, tr, seed=seed)
    vid = render_video(P, tr, drv, dest, seconds=seconds, fps=fps)
    meta = {"format": "lockin-robotviz-video/1", "storey": f"{P['storey']}. kat", "policy": policy, "seed": seed,
            "start": start, "tau": t, "model": model if t > 0 else None, "trace_check": same,
            "planned_m": [round(ps["length"], 2) for ps in tr["passes"]], "drive": drv["checks"],
            "drive_time_s": round(drv["time_s"], 1), "video": vid, "file": rel(dest),
            "script_sha256": sha256(os.path.abspath(__file__)), "seconds": round(time.time() - t0, 1)}
    write_new_json(side, meta)
    if log:
        import paths
        paths.log_line(f"lockin_robotviz video {base}: {vid['frames']} frames, drive {meta['drive_time_s']} s, "
                       f"collisions {sum(c['collisions'] for c in drv['checks'])} -> {rel(dest)}")
    print(json.dumps({"video": rel(dest), "sidecar": rel(side), "frames": vid["frames"],
                      "ffprobe": vid["ffprobe"]}, ensure_ascii=False))
    return meta


# ------------------------------------------------------------------------------------------------ drive command
def drive_ops(m: dict, mode: str) -> dict:
    """Operating points to drive for one model -> their exact tau (the simulator threshold unrounded)."""
    have = set(m["summary"])
    if mode == "all":
        want = set(have)
    else:
        want = {"R@0", "H@0", "R@1"}
        for c in m.get("paired", {}):
            want |= {s.strip() for s in c.split(" - ")}
        if m.get("tau_sim") is not None:
            want |= {op_key(p, m["tau_sim"]) for p in {parse_op(o)[0] for o in have}}
    miss = sorted(want - have)
    if miss:
        raise SystemExit(f"operating points {miss} are not in the tours file")
    ts = m.get("tau_sim")
    out = {}
    for op in sorted(want, key=_op_sort):
        pol, tau = parse_op(op)
        out[op] = float(ts) if ts is not None and op == op_key(pol, ts) else tau
    return out


def storey_fingerprint(S: dict) -> str:
    """SHA-256 over the grid, the tour matrix, the start points and the viewpoints of a loaded storey."""
    h = hashlib.sha256()
    g = S["grid"]
    h.update(np.ascontiguousarray(g.occ).tobytes())
    h.update(np.asarray(g.origin, float).tobytes())
    h.update(np.ascontiguousarray(np.asarray(S["D"], float)).tobytes())
    pts = [[float(c) for c in s] for s in S["starts"]]
    pts += [[v["code"], float(v["snap"][0]), float(v["snap"][1]), float(v["psi"])] for v in S["views"]]
    h.update(json.dumps(pts).encode("utf-8"))
    return h.hexdigest()


def _pass_result(S: dict, pose: tuple, nodes: list) -> tuple:
    res, chk = drive_pass(S, pose, nodes, seed=0)
    T = res["trajectory"]
    return chk, (float(T["x"][-1]), float(T["y"][-1]), float(T["psi"][-1]))


_WORKER: dict = {}


def _worker_init(tests: list) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for t in tests:
        S = RT.load_storey(t)
        _WORKER[t] = (S, storey_fingerprint(S))


def _worker_job(job: tuple) -> tuple:
    test, pose, nodes = job
    S, fp = _WORKER[test]
    return _pass_result(S, pose, nodes) + (fp,)


def _confirmed(rec: dict, runs: list) -> bool:
    return rec["skipped"] == 0 and all(runs[j]["captured"] == runs[j]["goals"] and runs[j]["timeout"] == 0
                                       and runs[j]["unreachable"] == 0 and runs[j]["collisions"] == 0
                                       for j in rec["runs"])


def _drive_agg(recs: list, runs: list) -> dict:
    """Counts over tours (recs) and their passes (with multiplicity: a shared run counts once per tour using it)."""
    ids = [j for r in recs for j in r["runs"]]
    mc = [runs[j]["min_clearance_m"] for j in ids if runs[j]["min_clearance_m"] is not None]
    return {"tours": len(recs), "confirmed": sum(_confirmed(r, runs) for r in recs), "passes": len(ids),
            "goals": sum(runs[j]["goals"] for j in ids), "captured": sum(runs[j]["captured"] for j in ids),
            "collisions": sum(runs[j]["collisions"] for j in ids),
            "order_mismatches": sum(not runs[j]["order_matches_plan"] for j in ids),
            "skipped_in_plan": sum(r["skipped"] for r in recs), "min_clearance_m": min(mc) if mc else None}


def cmd_drive(tours_path: str, ops: str = "paired", out: str | None = None, out_dir: str = OUT, loader=load_plan,
              simfit_path: str = SIMFIT, workers: int = 1, log: bool = True) -> dict:
    tours_path = resolve(tours_path)
    tours = json.load(open(tours_path, encoding="utf-8"))
    if ops not in ("paired", "all"):
        raise SystemExit("--ops is paired or all")
    sim = bool(tours.get("simfit"))
    dest = os.path.join(out_dir, out or f"robot_drive{'_all' if ops == 'all' else ''}{'_sim' if sim else ''}.json")
    refuse_existing([dest])
    if workers > 1 and loader is not load_plan:
        raise SystemExit("--workers > 1 loads the real storeys in every process (default loader only)")
    t0 = time.time()
    file_taus = {float(t) for t in tours["taus"]}
    plans = {t: loader(t) for t in tours["tests"]}
    fps = {t: storey_fingerprint(P["S"]) for t, P in plans.items()}
    recs, fcheck, op_list = [], {}, {}
    for model, m in tours["models"].items():
        fam, arm = model.split("/")
        op_list[model] = drive_ops(m, ops)
        by_pol = {}
        for op, tau in op_list[model].items():
            by_pol.setdefault(parse_op(op)[0], []).append(tau)
        for pol, taus in by_pol.items():
            taus = tuple(taus)
            fit = load_fit(model, pol, simfit_path)
            fc = file_check(list(plans.values()), model, pol, fit, taus, m["summary"])
            fcheck.setdefault(model, {}).update({k: v["ok"] for k, v in fc.items()})
            for seed in (RT.SEEDS if pol == "R" else (0,)):
                for start in (0, 1, 2):
                    for test, P in plans.items():
                        probs = P["S"]["preds"][fam][arm]
                        for tau in taus:
                            tr = trace(P["st"], probs, pol, seed, start, fit, tau)
                            check_trace(P["st"], probs, pol, seed, start, fit, tau, tr)
                            recs.append({"model": model, "op": op_key(pol, tau), "seed": seed, "start": start,
                                         "test": test, "passes": [ps["nodes"] for ps in tr["passes"]],
                                         "skipped": sum(ps["skipped"] for ps in tr["passes"]), "runs": []})
    print(f"drive: {len(recs)} tours traced and checked ({time.time() - t0:.0f} s)", flush=True)
    pose = []
    for r in recs:
        x0, y0 = node_xy(plans[r["test"]]["S"], r["passes"][0][0])
        pose.append((float(x0), float(y0), 0.0))
    cache, runs, pool = {}, [], None
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(list(tours["tests"]),))
    try:
        for level in range(max(len(r["passes"]) for r in recs)):
            want = {}
            for i, r in enumerate(recs):
                if level >= len(r["passes"]):
                    continue
                nodes = r["passes"][level]
                key = (r["test"], nodes[0], pose[i], tuple(sorted(nodes[1:])))
                plan = cache[key]["plan"] if key in cache else want.get(key, (nodes,))[0]
                if plan != nodes:
                    raise SystemExit("one pass key with two planned orders")
                want.setdefault(key, (nodes, []))[1].append(i)
            new = [k for k in want if k not in cache]
            jobs = [(k[0], k[2], want[k][0]) for k in new]
            if pool is None:
                res = [_pass_result(plans[j[0]]["S"], j[1], j[2]) + (fps[j[0]],) for j in jobs]
            else:
                res = list(pool.map(_worker_job, jobs, chunksize=2))
            for k, (chk, fin, fp) in zip(new, res):
                if fp != fps[k[0]]:
                    raise SystemExit("a worker's storey differs from the main process's")
                runs.append({"id": len(runs), "storey": f"{plans[k[0]]['storey']}. kat", "pass": level + 1,
                             "start_node": int(k[1]), "used_by_tours": 0} | chk)
                cache[k] = {"id": len(runs) - 1, "final": fin, "plan": want[k][0]}
            for k, (_, idx) in want.items():
                for i in idx:
                    recs[i]["runs"].append(cache[k]["id"])
                    runs[cache[k]["id"]]["used_by_tours"] += 1
                    pose[i] = cache[k]["final"]
            print(f"drive: pass {level + 1}: {len(want)} distinct, {len(new)} new runs ({time.time() - t0:.0f} s)",
                  flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    by_mo, by_grp, by_st = {}, {}, {}
    for r in recs:
        by_mo.setdefault((r["model"], r["op"]), []).append(r)
        m = tours["models"][r["model"]]
        sim_ops = {op_key(p, m["tau_sim"]) for p in POLICIES} if m.get("tau_sim") is not None else set()
        for g in op_groups(r["op"], sim_ops, file_taus):
            by_grp.setdefault(g, []).append(r)
        by_st.setdefault(f"{plans[r['test']]['storey']}. kat", []).append(r)
    bmo = []
    for (model, op), rs in by_mo.items():
        m = tours["models"][model]
        draws = {}
        for r in rs:
            d = draws.setdefault((r["seed"], r["start"]), [0.0, 0.0])
            d[0] += sum(runs[j]["driven_m"] for j in r["runs"])
            d[1] += sum(runs[j]["time_s"] for j in r["runs"])
        ts = m.get("tau_sim")
        bmo.append({"model": model, "op": op, "tau": op_list[model][op],
                    "tau_from_sim": ts is not None and op == op_key(parse_op(op)[0], ts)} | _drive_agg(rs, runs)
                   | {"planned_m_file": m["summary"][op]["length_m"],
                      "driven_m": round(float(np.mean([d[0] for d in draws.values()])), 1),
                      "drive_time_s": round(float(np.mean([d[1] for d in draws.values()])), 1)})
    mc = [x["min_clearance_m"] for x in runs if x["min_clearance_m"] is not None]
    totals = {"tours": len(recs), "confirmed": sum(_confirmed(r, runs) for r in recs),
              "passes_driven": sum(len(r["runs"]) for r in recs), "unique_runs": len(runs),
              "goals_unique": sum(x["goals"] for x in runs), "captured_unique": sum(x["captured"] for x in runs),
              "timeout_unique": sum(x["timeout"] for x in runs),
              "unreachable_unique": sum(x["unreachable"] for x in runs),
              "collisions_unique": sum(x["collisions"] for x in runs),
              "order_mismatches_unique": sum(not x["order_matches_plan"] for x in runs),
              "skipped_in_plan": sum(r["skipped"] for r in recs), "min_clearance_m": min(mc) if mc else None}
    totals["all_confirmed"] = totals["confirmed"] == totals["tours"]
    gsort = sorted(by_grp, key=lambda g: _op_sort(g.replace("@sim", "@2")))
    meta = {"format": "lockin-robot-drive/1",
            "protocol": RT.PROTOCOL + " (path length: 'The unicycle drive (run_tour) is run at the reported operating "
                                      "points to confirm that every goal is reached without collision')",
            "tours_file": rel(tours_path), "tours_sha256": sha256(tours_path), "simfit": sim, "ops_mode": ops,
            "ops_covered": gsort, "ops": {k: list(v) for k, v in op_list.items()},
            "rule": "a tour is confirmed when no view was dropped from its plan and every pass captured every goal "
                    "with no timeout and no collision; passes shared by tours are driven once (run_tour seed 0)",
            "storey_fingerprints": {f"{P['storey']}. kat": fps[t] for t, P in plans.items()},
            "file_check_ok": all(v for d in fcheck.values() for v in d.values()), "totals": totals,
            "by_op": [{"op_group": g} | _drive_agg(by_grp[g], runs) | {"models": len({r["model"] for r in by_grp[g]})}
                      for g in gsort],
            "by_storey": [{"storey": s} | _drive_agg(rs, runs) | {"unique_runs": sum(x["storey"] == s for x in runs)}
                          for s, rs in sorted(by_st.items())],
            "by_model_op": bmo,
            "tours": [{"model": r["model"], "op": r["op"], "seed": r["seed"], "start": r["start"],
                       "storey": f"{plans[r['test']]['storey']}. kat", "runs": r["runs"], "skipped": r["skipped"],
                       "confirmed": _confirmed(r, runs)} for r in recs],
            "runs": runs, "workers": workers,
            "script_sha256": sha256(os.path.abspath(__file__)), "seconds": round(time.time() - t0, 1)}
    write_new_json(dest, meta)
    if log:
        import paths
        paths.log_line(f"lockin_robotviz drive ({ops}): {totals['tours']} tours, {totals['unique_runs']} runs, "
                       f"confirmed {totals['confirmed']}, collisions {totals['collisions_unique']} -> {rel(dest)}")
    print(json.dumps({"drive": rel(dest), "totals": totals}))
    return meta


# ------------------------------------------------------------------------------------------------ summary command
def storey_of_test(test: str) -> str:
    p = os.path.join(RT.TEST, test, "rows.json")
    return f"{json.load(open(p, encoding='utf-8'))['storey']}. kat"


def _op_sort(key: str) -> tuple:
    pol, tau = parse_op(key)
    return POLICIES.index(pol) if pol in POLICIES else 9, tau


def _agg(vals: list) -> dict:
    a = np.asarray(vals, float)
    return {"mean": round(float(a.mean()), 4), "sd": round(float(a.std(ddof=1)), 4) if len(a) > 1 else None,
            "min": round(float(a.min()), 4), "max": round(float(a.max()), 4)}


def op_groups(op: str, sim_ops: set, file_taus: set) -> list:
    """Groups of one operating point: itself, or '<policy>@sim' (plus itself when its tau is a fixed file tau)."""
    op = op.strip()
    if op not in sim_ops:
        return [op]
    pol, tau = parse_op(op)
    return [f"{pol}@sim"] + ([op] if tau in file_taus else [])


def summarize(tours: dict, storey_of=storey_of_test, drive_tours: dict | None = None) -> dict:
    """drive_tours: (model, op) -> {'tours', 'confirmed'} from a drive file of the same tours file, or None."""
    file_taus = {float(t) for t in tours["taus"]}
    rows, paired = [], []
    groups, pgroups = {}, {}
    for key, m in tours["models"].items():
        fam, arm = key.split("/")
        ts = m.get("tau_sim")
        sim_ops = {op_key(p, ts) for p in POLICIES} if ts is not None else set()
        for op in sorted(m["summary"], key=_op_sort):
            v = m["summary"][op]
            pol, tau = parse_op(op)
            row = {"family": fam, "arm": arm, "family_name": FAMILY_NAME.get(fam, fam),
                   "arm_name": ARM_NAME.get(arm, arm),
                   "op": op, "policy": pol, "tau": tau, "tau_from_sim": op in sim_ops,
                   "accuracy": v["accuracy"], "accuracy_ci95": v.get("accuracy_ci95"), "macro_f1": v["macro_f1"],
                   "length_m": v["length_m"], "length_per_storey_m": v["length_per_storey_m"],
                   "views_per_element": v["views_per_element"]}
            row["drive"] = drive_tours.get((key, op)) if drive_tours is not None else None
            rows.append(row)
            for g in op_groups(op, sim_ops, file_taus):
                groups.setdefault((fam, g), []).append(row)
        for contrast, d in m.get("paired", {}).items():
            a, b = contrast.split(" - ")
            cg = [f"{x} - {y}" for x in op_groups(a, sim_ops, file_taus) for y in op_groups(b, sim_ops, file_taus)]
            lo, hi = d["ci95"]
            prow = {"family": fam, "arm": arm, "contrast": contrast, "contrast_groups": cg,
                    "diff": d["diff"], "ci95": d["ci95"], "ci_above_0": lo > 0, "ci_below_0": hi < 0}
            paired.append(prow)
            for g in cg:
                pgroups.setdefault((fam, g), []).append(prow)
    fam_rows = []
    for (fam, g), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], _op_sort(kv[0][1].replace("sim", "2")))):
        r = {"family": fam, "family_name": FAMILY_NAME.get(fam, fam), "op_group": g, "n_arms": len(rs)}
        for k in ("accuracy", "macro_f1", "length_m", "views_per_element"):
            r[k] = _agg([x[k] for x in rs])
        if g.endswith("@sim"):
            r["tau"] = _agg([x["tau"] for x in rs])
        fam_rows.append(r)
    pf = [{"family": fam, "contrast_group": g, "n_arms": len(rs), "diff": _agg([x["diff"] for x in rs]),
           "arms_ci_above_0": sum(x["ci_above_0"] for x in rs), "arms_ci_below_0": sum(x["ci_below_0"] for x in rs)}
          for (fam, g), rs in sorted(pgroups.items())]
    storeys = []
    for s in tours.get("storeys", []):
        storeys.append({"storey": storey_of(s["test"]), "elements": s["elements"], "views": s["views"],
                        "views_per_element": s["views_per_element"], "dropped": s["dropped"]})
    return {"storeys": storeys, "rows": rows, "paired": paired, "family_over_arms": fam_rows,
            "paired_family_over_arms": pf}


def drive_confirmation(out_dir: str, tours_path: str, simfit: bool, n_rows: int) -> tuple:
    """The drive files of this tours file (same SHA-256) and the statement of what they cover."""
    sfx = "_sim" if simfit else ""
    sha = sha256(tours_path)
    files, per = [], {}
    for name in (f"robot_drive_all{sfx}.json", f"robot_drive{sfx}.json"):
        p = os.path.join(out_dir, name)
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        same = d.get("tours_sha256") == sha
        files.append({"file": rel(p), "sha256": sha256(p), "same_tours_file": same, "ops_mode": d["ops_mode"],
                      "ops_covered": d["ops_covered"], "file_check_ok": d["file_check_ok"]} | d["totals"])
        if same:
            for x in d["by_model_op"]:
                per.setdefault((x["model"], x["op"]), {"tours": x["tours"], "confirmed": x["confirmed"],
                                                       "driven_m": x["driven_m"]})
    valid = [f for f in files if f["same_tours_file"]]
    if not valid:
        return {"files": files, "statement": "no drive file of this tours file: drive confirmation covers only the "
                "drawn tours (figure and video sidecars); every path length here is a planned A* length"}, None
    ok = all(f["all_confirmed"] for f in valid)
    cov = sorted({g for f in valid for g in f["ops_covered"]}, key=lambda g: _op_sort(g.replace("@sim", "@2")))
    tours_n = max(f["tours"] for f in valid)
    stmt = (f"run_tour drove every pass of the reported tours at {', '.join(cov)} ({tours_n} tours over models, "
            f"start points, tour seeds and storeys; {len(per)} of {n_rows} rows): "
            + ("every goal captured, no timeout, no collision" if ok else "NOT every tour confirmed, see the file")
            + ("" if len(per) == n_rows else "; the other rows' path lengths are planned A* lengths, not driven"))
    return {"files": files, "statement": stmt, "all_confirmed": ok, "rows_driven": len(per)}, per


def cmd_summary(tours_path: str, out: str | None = None, out_dir: str = OUT, storey_of=storey_of_test,
                log: bool = True) -> dict:
    tours_path = resolve(tours_path)
    tours = json.load(open(tours_path, encoding="utf-8"))
    name = out or ("robot_summary_sim.json" if tours.get("simfit") else "robot_summary.json")
    dest = os.path.join(out_dir, name)
    refuse_existing([dest])
    n_rows = sum(len(m["summary"]) for m in tours["models"].values())
    conf, per = drive_confirmation(out_dir, tours_path, bool(tours.get("simfit")), n_rows)
    body = summarize(tours, storey_of, per)
    meta = {"format": "lockin-robot-summary/1",
            "source": {"file": rel(tours_path), "sha256": sha256(tours_path), "format": tours.get("format"),
                       "protocol": tours.get("protocol"), "simfit": bool(tours.get("simfit")),
                       "boot": tours.get("boot"),
                       "seeds": tours.get("seeds"), "taus": tours.get("taus")},
            "metrics": {"accuracy": "element accuracy, storeys pooled, mean over 3 start points x tour seeds "
                                    "(R: seeds 0-2; H, Q: seed 0)",
                        "accuracy_ci95": "the file's bootstrap over elements (2,000 resamples, seed 0)",
                        "macro_f1": "element macro F1 over the states present, same mean (no interval in the file)",
                        "length_m": "planned A* length summed over the storeys, same mean",
                        "views_per_element": "mean number of views per element, same mean",
                        "drive": "tours driven by run_tour and tours confirmed (every goal captured, no timeout, "
                                 "no collision) from the drive file, and the driven length (same mean); null when "
                                 "the row was not driven",
                        "family_over_arms": "mean, SD (ddof 1), min, max over the arms; '<policy>@sim' groups the "
                                            "operating points at each model's simulator threshold (and the fixed "
                                            "group too when that threshold is a fixed file threshold); a paired "
                                            "difference joins every group of its two sides ('contrast_groups')"},
            "drive_confirmation": conf, **body, "script_sha256": sha256(os.path.abspath(__file__))}
    write_new_json(dest, meta)
    if log:
        import paths
        paths.log_line(f"lockin_robotviz summary: {len(body['rows'])} rows from {rel(tours_path)} -> {rel(dest)}")
    print(json.dumps({"summary": rel(dest), "rows": len(body["rows"]), "paired": len(body["paired"])}))
    return meta


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("figures", "video", "drive", "summary"))
    ap.add_argument("--tours")
    ap.add_argument("--test")
    ap.add_argument("--policy", default="R", choices=POLICIES)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, choices=(0, 1, 2))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tau", default=None)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--out")
    ap.add_argument("--ops", default="paired", choices=("paired", "all"))
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "figures":
        if not a.tours:
            ap.error("figures needs --tours")
        cmd_figures(a.tours, a.policy, a.seed, a.start, a.model, a.tau or "auto")
    elif a.cmd == "video":
        if not a.test:
            ap.error("video needs --test")
        cmd_video(a.test, a.policy, a.seed, a.tau or "0", a.model, a.start, a.seconds, a.fps)
    elif a.cmd == "drive":
        if not a.tours:
            ap.error("drive needs --tours")
        cmd_drive(a.tours, a.ops, a.out, workers=a.workers)
    else:
        if not a.tours:
            ap.error("summary needs --tours")
        cmd_summary(a.tours, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
