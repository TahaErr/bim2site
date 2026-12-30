"""test_tours.py -- tests of scripts/cmp728/tours.py (protocol D3, D4, D5; CONTRACTS v2 'Real crops'). Plain asserts;
no pytest needed. Numbers only: no image is read or shown (views.json rows are metadata: poses, distances, BIM
visibility).

Run:  python -B scripts/cmp728/test_tours.py
Exits 0 when every test passes, 1 otherwise.

Tests
- unit: jitter is deterministic, inside the 0.3 m disk and the +-10 deg band, and differs between columns/tours;
  bim_score reproduces the formula on a hand example and ranking ties break by item; resolve_goal falls back from the
  jittered goal to its snap, then to the un-jittered candidate (only if plannable; never snapped), then to
  'unresolved' on a synthetic grid; accept applies the 1 m / 30 deg rule, the pos + head / 50 cost and the item
  tie-break on synthetic candidates; acceptance_bound gives 0.9 m / 12 deg, so not_accepted is impossible by design.
- synthetic run_one (site_geom.start_points monkeypatched, a synthetic room): one column captured and accepted (with
  view_pose, driven vs planned leg length, traj_slice), one in a closed pocket (robot: no path), one inside a block
  (goal unresolved, never sent), one without a candidate; then ACCEPT_POS_M = 0 gives 'not_accepted', and
  robot.T_BASE / T_PER_NOMINAL made tiny give 'timeout'; a start inside the block raises ValueError. The plot is drawn
  for each synthetic record into work/out/cmp728/dev/tours_test_synth/ (no views.json lookup).
- determinism: two full runs (both floors, all three tours, no plots) into work/out/cmp728/dev/tours_test/ give
  byte-identical tours.json apart from the 'made' timestamp line, and byte-identical selection.csv; the trajectory
  arrays hash equally (the npz zip timestamps differ, so arrays are compared, not files).
- rule: on the run's tours.json (and on work/out/cmp728/real/tours.json when it exists) every 'captured' column's
  chosen view is re-read directly from views.json (raw 'pose', not through tours.py or real_frames) and satisfies
  floor and key match, 2 <= dist_m <= 6, position difference to the reached pose <= 1.0 m and heading difference
  <= 30 deg, the recorded differences agree within 1e-9, and no other 2-6 m view of that column has a lower
  pos + head / 50 cost; every 'not_accepted' column has no view within the rule.
- sealed: no selection row's (floor code, frame, key) is one of the 103 sealed crops
  (p0_common.test_crop_keys(p0_common.load_w6_items()), loaded by file path); nothing from that set is printed.
- selection: selection.csv has the contract columns, 2 x (accepted captures) rows, one 'noise' and one 'zero' row per
  accepted capture with equal view, the noise row equal to the robot's noise in tours.json and the zero row 0, 0, 0.
- rule (continued): each tour's per-column driven lengths add up to its totals path_length_m; view_pose equals the
  views.json pose; tours.json 'acceptance_bound' equals acceptance_bound().
- sealed refusal: one chosen key put into a fake sealed set -> run() raises SystemExit and creates no output folder.
- subset refusal: a subset of floors or tours into work/out/cmp728/real/ (run() and the CLI) raises SystemExit and
  leaves real/tours.json byte-identical.
- real outputs current: real/tours.json has the current tours.py sha256 and the full run scope; every real npz's
  arrays hash to the recorded arrays_sha256; every tour png exists.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robot  # noqa: E402
import tours as T  # noqa: E402

DEV = os.path.join(T.ROOT, "work", "out", "cmp728", "dev", "tours_test")
REAL_DIR = T.OUT_REAL
_STATE = {}


def _views_raw():
    if "views" not in _STATE:
        with open(os.path.join(T.ROOT, T.croprule.VIEWS), encoding="utf-8") as f:
            _STATE["views"] = json.load(f)["views"]
    return _STATE["views"]


def _sealed():
    if "sealed" not in _STATE:
        spec = importlib.util.spec_from_file_location("p0_common_t", os.path.join(T.ROOT, "scripts", "p0_common.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _STATE["sealed"] = frozenset(m.test_crop_keys(m.load_w6_items()))
    return _STATE["sealed"]


def _wrapd(a):
    return (a + 180.0) % 360.0 - 180.0


# ----------------------------------------------------------------------------------------------- unit tests

def test_jitter():
    seen = set()
    for fi in (0, 1):
        for k in (0, 1, 2):
            for ci in range(51):
                a = T.jitter(fi, k, ci)
                assert a == T.jitter(fi, k, ci)
                assert math.hypot(a[0], a[1]) <= 0.3 + 1e-12 and abs(a[2]) <= 10.0, a
                seen.add(a)
    assert len(seen) == 2 * 3 * 51
    rng = np.random.default_rng([20261128, 1, 2, 7])
    r = 0.3 * math.sqrt(rng.random())
    th = rng.uniform(0, 2 * math.pi)
    ps = rng.uniform(-10, 10)
    assert T.jitter(1, 2, 7) == (r * math.cos(th), r * math.sin(th), ps)


def test_bim_score_and_ranking():
    v = {"x": 0.0, "y": 0.0, "heading_deg": 350.0, "dist_m": 4.0, "vis_frac": 0.95, "item": "b"}
    c = (1.0, 1.0)                               # bearing 45 deg; heading 350 -> wrap(45 - 350) = 55
    s = T.bim_score(v, c)
    assert abs(s - (0.5 + 55.0 / 44.5 + 2 * 0.05)) < 1e-12, s
    w = dict(v, item="a")
    order = sorted([v, w], key=lambda q: (T.bim_score(q, c), q["item"]))
    assert [q["item"] for q in order] == ["a", "b"]
    cands = T.candidate_views("2d")
    for key, L in cands.items():
        for a, b in zip(L, L[1:]):
            assert (a["score"], a["item"]) <= (b["score"], b["item"])
        for q in L:
            assert 2.0 <= q["dist_m"] <= 6.0 and q["key"] == key


def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def test_resolve_goal():
    room = _rect(0, 0, 10, 10)
    box = _rect(4, 4, 6, 6)
    g = robot.OccupancyGrid([box], room)
    best = {"x": 2.0, "y": 2.0, "heading_deg": 30.0}
    goal, src = T.resolve_goal(g, best, (0.1, 0.0, 5.0))
    assert src == "jittered" and abs(goal[0] - 2.1) < 1e-12 and abs(math.degrees(goal[2]) - 35.0) < 1e-9
    goal, src = T.resolve_goal(g, best, (2.0, 1.9, 0.0))       # (4.0, 3.9): inside the inflation band of the box
    assert src == "jittered_snapped" and g.is_plannable(goal[:2]), (goal, src)
    assert math.hypot(goal[0] - 4.0, goal[1] - 3.9) <= 0.5 + 1e-9
    goal, src = T.resolve_goal(g, best, (3.0, 3.0, 0.0))       # (5, 5): box centre, nothing free within 0.5 m
    assert src == "unjittered" and abs(goal[0] - 2.0) < 1e-12 and abs(math.degrees(goal[2]) - 30.0) < 1e-9
    goal, src = T.resolve_goal(g, {"x": 5.0, "y": 5.0, "heading_deg": 0.0}, (0.0, 0.0, 0.0))
    assert goal is None and src == "unresolved"
    # the un-jittered candidate is never snapped: best (5.0, 3.75) lies in the inflation band (0.25 m from the box),
    # jitter (0, 1.25) puts the goal at the box centre -> unresolved (a snap would have found (5.0, 3.6) or so)
    best_band = {"x": 5.0, "y": 3.75, "heading_deg": 0.0}
    assert not g.is_plannable(np.array([5.0, 3.75])) and g.snap_to_free(np.array([5.0, 3.75]), 0.5) is not None
    goal, src = T.resolve_goal(g, best_band, (0.0, 1.25, 0.0))
    assert goal is None and src == "unresolved", (goal, src)


def test_accept():
    c = [{"item": "a", "x": 0.9, "y": 0.0, "heading_deg": 0.0},       # pos 0.9, head 0 -> 0.9
         {"item": "b", "x": 0.0, "y": 0.0, "heading_deg": 31.0},      # head 31 > 30 -> rejected
         {"item": "c", "x": 0.5, "y": 0.0, "heading_deg": 15.0},      # 0.5 + 0.3 = 0.8 (best)
         {"item": "d", "x": 1.01, "y": 0.0, "heading_deg": 0.0}]      # pos > 1 -> rejected
    v, pd, hd = T.accept(c, (0.0, 0.0, 0.0))
    assert v["item"] == "c" and abs(pd - 0.5) < 1e-12 and abs(hd - 15.0) < 1e-12
    assert T.accept(c[1:2] + c[3:], (0.0, 0.0, 0.0)) is None
    tie = [{"item": "z", "x": 0.5, "y": 0.0, "heading_deg": 0.0}, {"item": "y", "x": -0.5, "y": 0.0, "heading_deg": 0.0}]
    assert T.accept(tie, (0.0, 0.0, 0.0))[0]["item"] == "y"
    # heading wrap: reached 179 deg, view -179 deg -> difference 2 deg
    v, _, hd = T.accept([{"item": "w", "x": 0.0, "y": 0.0, "heading_deg": -179.0}], (0.0, 0.0, math.radians(179.0)))
    assert abs(hd - 2.0) < 1e-9


def test_acceptance_bound():
    b = T.acceptance_bound()
    assert abs(b["max_pos_to_best_m"] - (T.JITTER_R + T.GOAL_SNAP_M + robot.CAPTURE_POS)) < 1e-12
    assert abs(b["max_head_to_best_deg"] - (T.JITTER_PSI_DEG + robot.CAPTURE_HEAD_DEG)) < 1e-12
    assert b["not_accepted_possible"] is False          # 0.9 m < 1.0 m and 12 deg < 30 deg with the task's constants


# ----------------------------------------------------------------------------------------------- synthetic run_one

SYN_DIR = os.path.join(T.ROOT, "work", "out", "cmp728", "dev", "tours_test_synth")


def _syn_world():
    """A 20 x 10 m room with a 4 x 6 m block (8-12, 2-8) and a closed walled pocket (15-19, 6-9.5). Columns:
    A reachable (best view (3, 2), heading 0), B inside the pocket (no path), C inside the block (goal unresolved),
    D with no candidate view."""
    room = _rect(0, 0, 20, 10)
    obst = [_rect(8, 2, 12, 8), _rect(15, 6, 19, 6.3), _rect(15, 9.2, 19, 9.5), _rect(15, 6, 15.3, 9.5),
            _rect(18.7, 6, 19, 9.5)]
    grid = robot.OccupancyGrid(obst, room)
    centres = {"A": (5.0, 2.0), "B": (17.0, 8.5), "C": (10.0, 5.0), "D": (1.0, 9.0)}
    elements = {k: {"center": np.array(c), "corners": _rect(c[0] - 0.2, c[1] - 0.2, c[0] + 0.2, c[1] + 0.2)}
                for k, c in centres.items()}

    def view(item, key, x, y, h):
        return {"item": item, "frame": "f_" + item, "key": key, "floor_code": "1d", "x": x, "y": y, "heading_deg": h,
                "dist_m": 3.5, "vis_frac": 1.0, "score": 0.0}
    cands = {"A": [view("a1", "A", 3.0, 2.0, 0.0), view("a2", "A", 3.0, 2.6, 0.0)],
             "B": [view("b1", "B", 17.0, 7.7, 90.0)],
             "C": [view("c1", "C", 10.0, 5.0, 0.0)],
             "D": []}
    return grid, elements, cands


def _with_start(x, y, fn):
    old = T.site_geom.start_points
    T.site_geom.start_points = lambda floor: [{"name": "syn", "frame": "syn_frame", "x": x, "y": y, "psi": 0.0}] * 3
    try:
        return fn()
    finally:
        T.site_geom.start_points = old


def test_run_one_synthetic():
    grid, el, cands = _syn_world()
    rec, traj, sel, res = _with_start(2.0, 5.0, lambda: T.run_one(grid, "Kat_1", 0, cands, el))
    C = rec["columns"]
    a, b, c, d = C["1d_A"], C["1d_B"], C["1d_C"], C["1d_D"]
    # A: captured and accepted, with the chosen view's pose, driven/planned lengths and the trajectory slice
    assert a["status"] == "captured" and a["view_item"] in ("a1", "a2"), a
    v = {q["item"]: q for q in cands["A"]}[a["view_item"]]
    assert a["view_pose"] == [v["x"], v["y"], v["heading_deg"]]
    i0, i1 = a["traj_slice"]
    drv = float(np.hypot(np.diff(traj["x"][i0:i1 + 1]), np.diff(traj["y"][i0:i1 + 1])).sum())
    assert abs(a["path_length_m"] - drv) < 1e-12 and a["planned_length_m"] > 0 and a["t_start_s"] == 0.0
    assert a["noise"] is not None and len(sel) == 1 and sel[0]["view_item"] == a["view_item"]
    # B: robot cannot reach the pocket; C: goal unresolved, never sent; D: no candidate
    assert b["status"] == "unreachable" and "no path" in b["reason"] and b["goal"] is not None, b
    assert b["traj_slice"] is None and b["path_length_m"] is None
    assert c["status"] == "unreachable" and c["goal_source"] == "unresolved" and c["goal"] is None, c
    assert c["reason"].startswith("goal not plannable")
    assert d["status"] == "unreachable" and d["reason"].startswith("no candidate") and d["jitter"] is None
    assert rec["totals"]["n_goals_sent"] == 2 and set(rec["goal_order"]) <= {"1d_A", "1d_B"}
    assert rec["totals"]["status_counts"] == {"captured": 1, "timeout": 0, "unreachable": 3, "not_accepted": 0}
    tot = sum(q["path_length_m"] or 0.0 for q in C.values())
    assert abs(tot - rec["totals"]["path_length_m"]) < 1e-9, (tot, rec["totals"]["path_length_m"])
    # the plot works from tours.json fields alone (no views.json lookup)
    rec["trajectory"] = None
    os.makedirs(SYN_DIR, exist_ok=True)
    T.plot_tour_png(grid, "Kat_1", rec, traj, el, os.path.join(SYN_DIR, "syn_captured.png"))

    # not_accepted: an impossible position tolerance
    old = T.ACCEPT_POS_M
    T.ACCEPT_POS_M = 0.0
    try:
        rec2, traj2, sel2, _ = _with_start(2.0, 5.0, lambda: T.run_one(grid, "Kat_1", 0, cands, el))
    finally:
        T.ACCEPT_POS_M = old
    a2 = rec2["columns"]["1d_A"]
    assert a2["status"] == "not_accepted" and a2["view_item"] is None and a2["view_pose"] is None and not sel2
    assert a2["reached"] is not None and a2["noise"] is not None and a2["reason"].startswith("no candidate view within")
    assert rec2["totals"]["status_counts"]["not_accepted"] == 1 and rec2["coverage"]["accepted_over_targets"] == 0.0
    T.plot_tour_png(grid, "Kat_1", rec2, traj2, el, os.path.join(SYN_DIR, "syn_not_accepted.png"))

    # timeout: a tiny leg time limit
    oldb, oldp = robot.T_BASE, robot.T_PER_NOMINAL
    robot.T_BASE, robot.T_PER_NOMINAL = 0.0, 0.01
    try:
        rec3, traj3, sel3, _ = _with_start(2.0, 5.0, lambda: T.run_one(grid, "Kat_1", 0, cands, el))
    finally:
        robot.T_BASE, robot.T_PER_NOMINAL = oldb, oldp
    a3 = rec3["columns"]["1d_A"]
    assert a3["status"] == "timeout" and a3["view_item"] is None and a3["noise"] is None and not sel3, a3
    assert "time limit" in a3["reason"] and a3["path_length_m"] is not None
    T.plot_tour_png(grid, "Kat_1", rec3, traj3, el, os.path.join(SYN_DIR, "syn_timeout.png"))

    # start more than 1 m from any plan-free cell (centre of the 4 x 6 m block) -> ValueError before the robot runs
    try:
        _with_start(10.0, 5.0, lambda: T.run_one(grid, "Kat_1", 0, cands, el))
    except ValueError as e:
        assert "nearest plan-free cell" in str(e)
    else:
        raise AssertionError("expected ValueError for a start far from free space")


# ----------------------------------------------------------------------------------------------- full runs

def _strip_made(b: bytes) -> bytes:
    lines = b.split(b"\n")
    out = [ln for ln in lines if not ln.lstrip().startswith(b'"made":')]
    assert len(lines) - len(out) == 1, "expected exactly one 'made' line"
    return b"\n".join(out)


def _arrays_sha(npz_path):
    with np.load(npz_path) as z:
        h = hashlib.sha256()
        for k in ("t", "x", "y", "psi", "v", "omega"):
            h.update(np.ascontiguousarray(z[k], np.float64).tobytes())
    return h.hexdigest()


def test_determinism():
    if os.path.isdir(DEV):
        shutil.rmtree(DEV)
    T.run(DEV, plots=False)
    a_json = open(os.path.join(DEV, "tours.json"), "rb").read()
    a_sel = open(os.path.join(DEV, "selection.csv"), "rb").read()
    a_tr = {f: _arrays_sha(os.path.join(DEV, f)) for f in sorted(os.listdir(DEV)) if f.endswith(".npz")}
    time.sleep(1.1)                                         # a different 'made' second
    T.run(DEV, plots=False)
    b_json = open(os.path.join(DEV, "tours.json"), "rb").read()
    b_sel = open(os.path.join(DEV, "selection.csv"), "rb").read()
    b_tr = {f: _arrays_sha(os.path.join(DEV, f)) for f in sorted(os.listdir(DEV)) if f.endswith(".npz")}
    assert _strip_made(a_json) == _strip_made(b_json), "tours.json differs between runs"
    assert a_sel == b_sel, "selection.csv differs between runs"
    assert a_tr == b_tr and len(a_tr) == 6, "trajectories differ"
    doc = json.loads(b_json)
    for f in doc["floors"].values():
        for t in f["tours"].values():
            npz = os.path.join(T.ROOT, t["trajectory"]["path"])
            assert _arrays_sha(npz) == t["trajectory"]["arrays_sha256"]
    _STATE["run_dir"] = DEV


def _dirs():
    out = [_STATE["run_dir"]] if "run_dir" in _STATE else []
    if os.path.isfile(os.path.join(REAL_DIR, "tours.json")):
        out.append(REAL_DIR)
    assert out, "no tours.json to check (run test_determinism first or tours.py run)"
    return out


def test_acceptance_rule():
    V = _views_raw()
    by_item = {r["item"]: r for r in V}
    for d in _dirs():
        doc = json.load(open(os.path.join(d, "tours.json"), encoding="utf-8"))
        n_cap = 0
        for floor, fd in doc["floors"].items():
            code = fd["floor_code"]
            band = {}
            for r in V:
                if r["floor"] == code and 2.0 <= r["dist_m"] <= 6.0:
                    band.setdefault(r["key"], []).append(r)
            for t in fd["tours"].values():
                for cid, c in t["columns"].items():
                    assert c["status"] in T.STATUSES, c["status"]
                    assert cid == "%s_%s" % (code, c["key"])
                    rx, ry, rdeg = c["reached"] if c["reached"] else (None, None, None)
                    if c["status"] == "captured":
                        n_cap += 1
                        v = by_item[c["view_item"]]
                        assert v["floor"] == code and v["key"] == c["key"] and v["frame"] == c["frame"]
                        assert 2.0 <= v["dist_m"] <= 6.0
                        pd = math.hypot(v["pose"]["x_m"] - rx, v["pose"]["y_m"] - ry)
                        hd = abs(_wrapd(v["pose"]["heading_deg"] - rdeg))
                        assert pd <= 1.0 and hd <= 30.0, (cid, pd, hd)
                        assert abs(pd - c["pos_diff_m"]) < 1e-9 and abs(hd - c["head_diff_deg"]) < 1e-9
                        vp = c["view_pose"]
                        assert abs(vp[0] - v["pose"]["x_m"]) < 1e-9 and abs(vp[1] - v["pose"]["y_m"]) < 1e-9
                        assert abs(_wrapd(vp[2] - v["pose"]["heading_deg"])) < 1e-9
                        cost = pd + hd / 50.0
                        for o in band.get(c["key"], []):
                            po = math.hypot(o["pose"]["x_m"] - rx, o["pose"]["y_m"] - ry)
                            ho = abs(_wrapd(o["pose"]["heading_deg"] - rdeg))
                            if po <= 1.0 and ho <= 30.0:
                                assert (po + ho / 50.0, o["item"]) >= (cost - 1e-12, c["view_item"]), (cid, o["item"])
                        assert c["noise"] is not None
                    elif c["status"] == "not_accepted":
                        for o in band.get(c["key"], []):
                            po = math.hypot(o["pose"]["x_m"] - rx, o["pose"]["y_m"] - ry)
                            ho = abs(_wrapd(o["pose"]["heading_deg"] - rdeg))
                            assert not (po <= 1.0 and ho <= 30.0), (cid, o["item"])
                        assert c["view_item"] is None
                    else:
                        assert c["view_item"] is None
                    if c["n_candidates"] == 0:
                        assert c["status"] == "unreachable" and c["key"] not in band
                    else:
                        assert c["n_candidates"] == len(band[c["key"]])
                # per-column driven lengths tile the tour's driven length; planned lengths are a separate field
                drv = sum(c["path_length_m"] or 0.0 for c in t["columns"].values())
                assert abs(drv - t["totals"]["path_length_m"]) < 1e-6, (drv, t["totals"]["path_length_m"])
                for c in t["columns"].values():
                    if c["traj_slice"] is not None:
                        assert c["planned_length_m"] is not None and c["t_start_s"] is not None
        assert doc["acceptance_bound"] == robot.to_jsonable(T.acceptance_bound())
        assert n_cap > 0
        _STATE.setdefault("n_cap", {})[d] = n_cap


def test_no_sealed_overlap():
    sealed = _sealed()
    for d in _dirs():
        rows = list(csv.DictReader(open(os.path.join(d, "selection.csv"), encoding="utf-8")))
        hits = sum((r["floor_code"], r["frame"], r["key"]) in sealed for r in rows)
        assert hits == 0, "%d selection rows are sealed crops" % hits
        doc = json.load(open(os.path.join(d, "tours.json"), encoding="utf-8"))
        hits = sum((fd["floor_code"], c["frame"], c["key"]) in sealed
                   for fd in doc["floors"].values() for t in fd["tours"].values() for c in t["columns"].values()
                   if c["frame"])
        assert hits == 0


def test_selection_rows():
    for d in _dirs():
        doc = json.load(open(os.path.join(d, "tours.json"), encoding="utf-8"))
        with open(os.path.join(d, "selection.csv"), encoding="utf-8", newline="") as f:
            rd = csv.DictReader(f)
            assert rd.fieldnames == T.SELECTION_COLUMNS, rd.fieldnames
            rows = list(rd)
        acc = {}
        for fd in doc["floors"].values():
            for t in fd["tours"].values():
                for cid, c in t["columns"].items():
                    if c["status"] == "captured":
                        acc[(fd["floor_code"], t["tour"], cid)] = c
        assert len(rows) == 2 * len(acc), (len(rows), len(acc))
        assert doc["summary"]["accepted_captures"] == len(acc) and doc["summary"]["selection_rows"] == len(rows)
        for variant in ("noise", "zero"):
            sub = [r for r in rows if r["variant"] == variant]
            assert len(sub) == len(acc)
            got = {(r["floor_code"], int(r["tour"]), r["column_id"]): r for r in sub}
            assert set(got) == set(acc)
            for k, r in got.items():
                c = acc[k]
                assert r["view_item"] == c["view_item"] and r["frame"] == c["frame"] and r["key"] == c["key"]
                assert r["column_id"] == "%s_%s" % (r["floor_code"], r["key"])
                n = (float(r["noise_dx"]), float(r["noise_dy"]), float(r["noise_dpsi_deg"]))
                if variant == "zero":
                    assert n == (0.0, 0.0, 0.0)
                else:
                    assert n == (c["noise"]["dx"], c["noise"]["dy"], c["noise"]["dpsi_deg"])
        assert hashlib.sha256(open(os.path.join(d, "selection.csv"), "rb").read()).hexdigest() == \
            doc["selection_sha256"]


def test_sealed_refusal():
    """A chosen key placed into a fake sealed set: run() raises SystemExit and creates nothing."""
    rows = list(csv.DictReader(open(os.path.join(_STATE["run_dir"], "selection.csv"), encoding="utf-8")))
    r = next(q for q in rows if q["floor_code"] == "1d" and q["tour"] == "0")
    fake = frozenset({(r["floor_code"], r["frame"], r["key"])})
    out = os.path.join(T.ROOT, "work", "out", "cmp728", "dev", "tours_test_sealed")
    if os.path.isdir(out):
        shutil.rmtree(out)
    old = T.sealed_crop_keys
    T.sealed_crop_keys = lambda: fake
    try:
        T.run(out, floors=("Kat_1",), tours=(0,), plots=False)
    except SystemExit as e:
        assert "sealed" in str(e)
    else:
        raise AssertionError("expected SystemExit")
    finally:
        T.sealed_crop_keys = old
    assert not os.path.exists(out), "the refused run wrote something"


def test_subset_into_real_refused():
    """A subset run into the default folder is refused before anything runs; the real outputs are untouched."""
    tj = os.path.join(REAL_DIR, "tours.json")
    before = hashlib.sha256(open(tj, "rb").read()).hexdigest() if os.path.isfile(tj) else None
    for floors, tours in ((("Kat_2",), (0, 1, 2)), (("Kat_1", "Kat_2"), (0,))):
        try:
            T.run(REAL_DIR, floors=floors, tours=tours, plots=False)
        except SystemExit as e:
            assert "subset" in str(e)
        else:
            raise AssertionError("expected SystemExit")
        try:
            T.main(["run", "--floors", ",".join(floors), "--tours", ",".join(map(str, tours)), "--no-plots"])
        except SystemExit as e:
            assert "subset" in str(e)
        else:
            raise AssertionError("expected SystemExit from the CLI")
    after = hashlib.sha256(open(tj, "rb").read()).hexdigest() if os.path.isfile(tj) else None
    assert before == after


def test_real_outputs_current():
    """work/out/cmp728/real/ was written by the current tours.py, in full, and its files match tours.json."""
    tj = os.path.join(REAL_DIR, "tours.json")
    assert os.path.isfile(tj), "run 'python -B scripts/cmp728/tours.py run' first"
    doc = json.load(open(tj, encoding="utf-8"))
    assert doc["script_sha256"] == T.sha256_file(os.path.abspath(T.__file__)), "real/tours.json is stale"
    assert doc["run_scope"] == {"floors": list(T.FLOORS), "tours": list(T.TOURS)}
    assert doc["summary"]["n_tours"] == len(T.FLOORS) * len(T.TOURS)
    for f in doc["floors"].values():
        for name, t in f["tours"].items():
            npz = os.path.join(T.ROOT, t["trajectory"]["path"])
            assert os.path.dirname(os.path.abspath(npz)) == os.path.abspath(REAL_DIR)
            assert _arrays_sha(npz) == t["trajectory"]["arrays_sha256"], npz
            assert os.path.isfile(os.path.join(REAL_DIR, "tour_%s_%s.png" % (f["floor_code"], name)))


def main():
    tests = [test_jitter, test_bim_score_and_ranking, test_resolve_goal, test_accept, test_acceptance_bound,
             test_run_one_synthetic, test_determinism, test_acceptance_rule, test_no_sealed_overlap,
             test_selection_rows, test_sealed_refusal, test_subset_into_real_refused, test_real_outputs_current]
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            t()
            print("PASS %s (%.1f s)" % (t.__name__, time.time() - t0))
        except Exception:
            failed += 1
            print("FAIL %s" % t.__name__)
            traceback.print_exc()
    print("%d of %d tests passed" % (len(tests) - failed, len(tests)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
