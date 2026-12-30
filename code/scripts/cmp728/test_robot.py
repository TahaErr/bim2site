"""test_robot.py -- tests of scripts/cmp728/robot.py. Plain asserts; no pytest needed.

Run:  python -B scripts/cmp728/test_robot.py
Exits 0 when every test passes, 1 otherwise.

Synthetic maps only, except the last test, which runs one tour on the real Kat_2 plan geometry (site_geom: slab
outline, element footprints, core walls, openings; 10 goals from the usable R0 camera poses, which are metadata, never
pixels) and writes a plan plot work/out/cmp728/dev/robot_kat2_demo.png plus a JSON summary next to it. No image or
video of the site is read.

Decisions: the 'limits within 1e-6' check runs on every trajectory produced here; a capture is checked against the
goal pose actually used (goal_used, equal to the goal unless it was snapped); the big-floor goals face their element
from 1.5 m along the first free axis direction in a seeded random order.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robot as R  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DEV = os.path.join(ROOT, "work", "out", "cmp728", "dev")
TOL = 1e-6


def rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


ROOM = rect(0, 0, 10, 8)


def check_tour(grid, r, expect_collisions=0):
    """Limits, exact integration, collisions and capture tolerances of one run_tour result."""
    T = r["trajectory"]
    v, w = T["v"], T["omega"]
    assert np.all(v <= R.V_MAX + TOL) and np.all(v >= -TOL), "speed limit"
    assert np.all(np.abs(w) <= R.W_MAX + TOL), "turn-rate limit"
    assert np.all(np.abs(np.diff(v)) / R.DT <= R.A_MAX + TOL), "acceleration limit"
    assert np.all(np.abs(np.diff(w)) / R.DT <= R.ALPHA_MAX + TOL), "angular acceleration limit"
    assert v[0] == 0 and w[0] == 0
    assert T["x"][0] == r["start"][0] and T["y"][0] == r["start"][1], "row 0 is the start pose used"
    assert grid.is_plannable((T["x"][0], T["y"][0])), "the robot starts at a plannable position"
    assert np.allclose(np.diff(T["t"]), R.DT, atol=1e-9), "fixed step"
    # every logged pose is the exact unicycle solution of the logged commands
    for k in range(1, len(T["t"])):
        x, y, p = R.step_unicycle(T["x"][k - 1], T["y"][k - 1], T["psi"][k - 1], v[k], w[k])
        assert abs(x - T["x"][k]) < 1e-9 and abs(y - T["y"][k]) < 1e-9 and abs(R.wrap(p - T["psi"][k])) < 1e-9
    # independent collision count over the whole trajectory (exact distance to occupied squares)
    n = sum(grid.obstacle_distance((x, y)) < grid.radius for x, y in zip(T["x"], T["y"]))
    assert n == expect_collisions == r["totals"]["collisions"], (n, r["totals"]["collisions"])
    for g in r["goals"]:
        if g["status"] == "captured":
            gx, gy, gp = g["goal_used"]
            x, y, p = g["reached_pose"]
            assert math.hypot(x - gx, y - gy) <= R.CAPTURE_POS + 1e-12, "capture position"
            assert math.degrees(abs(R.wrap(p - gp))) <= R.CAPTURE_HEAD_DEG + 1e-12, "capture heading"
            n0 = g["noise"]
            assert set(n0) == {"dx", "dy", "dpsi_deg"}
            lp = g["localized_pose"]
            assert abs(lp[0] - x - n0["dx"]) < 1e-12 and abs(lp[1] - y - n0["dy"]) < 1e-12
            i0, i1 = g["traj_slice"]
            assert abs(T["x"][i1] - x) < 1e-12 and abs(T["t"][i1] - g["t_end"]) < 1e-9
        else:
            assert g["noise"] is None
    return True


# ------------------------------------------------------------------------------------------------ tests
def test_grid_transforms_and_rasterization():
    thin = np.array([[3.0, 2.0], [3.02, 2.0], [3.02, 6.0], [3.0, 6.0]])       # 2 cm thick wall
    diag = np.array([[6.0, 2.0], [6.03, 2.0], [8.03, 5.0], [8.0, 5.0]])       # thin slanted wall
    g = R.OccupancyGrid([thin, diag], ROOM)
    # 10 x 8 m room + 0.5 m pad on each side at 0.10 m: 90 rows (y) x 110 cols (x), origin at (-0.5, -0.5)
    assert g.res == 0.10 and g.shape == (90, 110) and g.occ.shape == g.shape, g.shape
    assert np.allclose(g.origin, (-0.5, -0.5)), g.origin
    rc = g.world_to_cell(np.array([[0.05, 0.05], [9.95, 7.95]]))
    assert np.allclose(g.cell_to_world(rc), [[0.05, 0.05], [9.95, 7.95]])
    assert tuple(g.world_to_cell((3.01, 4.0))) == (int((4.0 + 0.5) / 0.1), int((3.01 + 0.5) / 0.1))
    # the 2 cm wall occupies a full column of cells over its length
    r_lo, c = g.world_to_cell((3.01, 2.05))
    r_hi, _ = g.world_to_cell((3.01, 5.95))
    assert g.occ[r_lo:r_hi + 1, c].all()
    # the slanted thin wall: every sample point along its centre line is in an occupied cell
    s = np.linspace(0.001, 0.999, 400)[:, None]       # end points lie on cell lines
    P = np.array([6.015, 2.0]) + s * np.array([2.0, 3.0])
    rc = g.world_to_cell(P)
    assert g.occ[rc[:, 0], rc[:, 1]].all()
    # outside the boundary is occupied, the room interior away from walls is plan-free
    assert g.occ[g.world_to_cell((-0.2, 4.0))[0], g.world_to_cell((-0.2, 4.0))[1]]
    assert g.is_plannable((1.5, 1.5)) and not g.is_plannable((3.2, 4.0)) and not g.is_plannable((0.2, 4.0))
    # the obstacle distance at a cell centre is never smaller than the exact distance to the occupied squares
    rr, cc = np.nonzero(~g.occ)
    pick = np.random.default_rng(0).choice(len(rr), 300, replace=False)
    for k in pick:
        xy = g.cell_to_world((rr[k], cc[k]))
        ex = g.obstacle_distance(xy)
        if ex < 0.45:
            assert g.dist[rr[k], cc[k]] >= ex - 1e-9 and g.dist[rr[k], cc[k]] <= ex + 0.0215
    # snap_to_free
    q = g.snap_to_free((3.2, 4.0), 1.0)
    assert q is not None and g.is_plannable(q) and math.hypot(q[0] - 3.2, q[1] - 4.0) <= 1.0
    assert g.snap_to_free((3.2, 4.0), 0.05) is None
    assert np.allclose(g.snap_to_free((1.5, 1.5), 0.3), (1.5, 1.5))


def test_empty_room():
    g = R.OccupancyGrid([], ROOM)
    goals = [{"id": "a", "x": 8.0, "y": 6.0, "psi": 1.0}, {"id": "b", "x": 2.0, "y": 7.0, "psi": -2.0},
             {"id": "c", "x": 5.0, "y": 1.2, "psi": 3.1}, {"id": "d", "x": 9.0, "y": 1.0, "psi": 0.0},
             {"id": "e", "x": 5.0, "y": 4.0, "psi": -1.57}]
    r = R.run_tour(g, (1.0, 1.0, 0.0), goals, seed=0)
    assert r["totals"]["captured"] == 5, r["totals"]
    check_tour(g, r)
    # in an empty room every planned path is a straight line
    for q in r["goals"]:
        assert len(q["path_xy"]) == 2
    print("   empty room: order %s, time %.1f s, distance %.2f m" % (r["order"], r["totals"]["time"],
                                                                     r["totals"]["distance"]))


def doorway_map():
    wall_lo = rect(4.95, 0.0, 5.05, 3.4)
    wall_hi = rect(4.95, 4.6, 5.05, 8.0)
    return R.OccupancyGrid([wall_lo, wall_hi], ROOM)


def test_doorway():
    g = doorway_map()
    goals = [(9.0, 7.0, 0.5), (8.0, 1.0, -1.0), (2.0, 6.5, 2.0)]
    r = R.run_tour(g, (1.0, 1.0, 0.0), goals, seed=1)
    assert r["totals"]["captured"] == 3, r["totals"]
    check_tour(g, r)
    T = r["trajectory"]
    cross = np.nonzero(np.diff(np.sign(T["x"] - 5.0)) != 0)[0]
    assert len(cross) >= 1
    for k in cross:
        assert 3.4 + 0.3 < T["y"][k] < 4.6 - 0.3, T["y"][k]          # through the doorway with clearance
    # the path is shortcut: few vertices, and shorter than the 8-connected cell path
    g0 = r["goals"][0]
    assert len(g0["path_xy"]) <= 6
    print("   doorway: min clearance %.3f m, time %.1f s" % (min(q["min_clearance"] or 9 for q in r["goals"]),
                                                             r["totals"]["time"]))
    plot = R.plot_tour(g, r, os.path.join(DEV, "robot_test_doorway.png"), "doorway test")
    assert os.path.getsize(plot) > 1000
    # a non-default footprint radius is honoured by planning AND by the per-step collision count
    g2 = R.OccupancyGrid([rect(4.95, 0.0, 5.05, 3.4), rect(4.95, 4.6, 5.05, 8.0)], ROOM, radius=0.2)
    r2 = R.run_tour(g2, (1.0, 1.0, 0.0), goals, seed=1)
    assert r2["params"]["radius"] == 0.2 and r2["totals"]["captured"] == 3, r2["totals"]
    check_tour(g2, r2)


def box_map():
    t = 0.05
    box = [rect(6, 3, 8, 3 + t), rect(6, 5 - t, 8, 5), rect(6, 3, 6 + t, 5), rect(8 - t, 3, 8, 5)]
    return R.OccupancyGrid(box, ROOM)


def test_unreachable_box():
    g = box_map()
    goals = [{"id": "in", "x": 7.0, "y": 4.0, "psi": 0.0}, {"id": "out1", "x": 9.0, "y": 7.0, "psi": 0.3},
             {"id": "out2", "x": 2.0, "y": 6.0, "psi": -0.3}, {"id": "wall", "x": 6.02, "y": 4.0, "psi": 0.0}]
    r = R.run_tour(g, (1.0, 1.0, 0.0), goals, seed=2)
    st = {q["id"]: q["status"] for q in r["goals"]}
    assert st == {"in": "unreachable", "out1": "captured", "out2": "captured", "wall": "unreachable"}, st
    rs = {q["id"]: q["reason"] for q in r["goals"]}
    assert "no path" in rs["in"] and "not plannable" in rs["wall"]
    assert r["order"] == [q for q in r["order"] if q in ("out1", "out2")] and len(r["order"]) == 2
    check_tour(g, r)
    # snapping moves the wall goal off the wall; the goal inside the box stays unreachable
    r2 = R.run_tour(g, (1.0, 1.0, 0.0), goals, seed=2, snap_m=0.6)
    st2 = {q["id"]: q["status"] for q in r2["goals"]}
    assert st2["in"] == "unreachable" and st2["out1"] == "captured"
    check_tour(g, r2)


def test_timeout_and_recovery():
    """(a) A tiny time limit on every leg forces timeouts; the limits hold. (b) Recovery: only the FIRST leg gets a
    short limit (R._drive_leg wrapped), so the robot is stopped mid-path while moving; every later leg replans from
    where it stopped (A* fallback) and is captured, with the limits held and zero collisions."""
    g = doorway_map()
    goals = [(9.0, 7.0, 0.5), (8.0, 1.0, -1.0)]
    old = (R.T_BASE, R.T_PER_NOMINAL)
    try:
        R.T_BASE, R.T_PER_NOMINAL = 3.0, 0.0
        r = R.run_tour(g, (1.0, 1.0, 0.0), goals, seed=0)
    finally:
        R.T_BASE, R.T_PER_NOMINAL = old
    st = [q["status"] for q in r["goals"]]
    assert st == ["timeout", "timeout"], st
    for q in r["goals"]:
        assert q["noise"] is None and "time limit" in q["reason"] and q["time"] <= 3.0 + R.DT + 1e-9
    check_tour(g, r)

    orig = R._drive_leg
    goals = [(9.0, 7.0, 0.5), (2.0, 6.5, 2.0), (8.0, 1.0, -1.0)]
    moving = 0
    for first_limit in (3.0, 6.0, 9.0, 12.0):
        calls = []

        def wrapped(grid, st_, W, q, psi, t_limit, log):
            calls.append((st_["v"], st_["w"]))
            return orig(grid, st_, W, q, psi, first_limit if len(calls) == 1 else t_limit, log)

        R._drive_leg = wrapped
        try:
            r = R.run_tour(g, (1.0, 1.0, 0.0), goals, seed=0)
        finally:
            R._drive_leg = orig
        by_order = [next(q for q in r["goals"] if q["id"] == i) for i in r["order"]]
        assert by_order[0]["status"] == "timeout", (first_limit, by_order[0]["status"])
        assert all(q["status"] == "captured" for q in by_order[1:]), [q["status"] for q in by_order]
        assert len(calls) == 3
        check_tour(g, r)
        moving += calls[1][0] > 0 or calls[1][1] != 0      # leg 2 starts from a moving robot
    assert moving >= 2, moving


def test_start_inside_obstacle():
    """A start inside a solid 1.2 m box (like a real walk start inside a BIM opening): the robot is placed at the
    nearest plan-free cell centre (start_snap_m about 0.95 m), every goal is captured, and nothing collides."""
    box = rect(4.4, 3.4, 5.6, 4.6)
    g = R.OccupancyGrid([box], ROOM)
    goals = [(1.5, 1.5, 0.0), (8.5, 6.5, 1.0), (8.5, 1.5, -1.0)]
    r = R.run_tour(g, (5.0, 4.0, 0.3), goals, seed=0, snap_m=1.5)
    assert r["start_raw"][:2] == [5.0, 4.0] and abs(r["start_snap_m"] - 0.951) < 0.01, r["start_snap_m"]
    assert r["start"][2] == r["start_raw"][2] and not r["start_collision"]
    assert r["totals"]["captured"] == 3, r["totals"]
    check_tour(g, r)
    # a start with no plan-free cell within max(snap_m, 0.5) m is an error, not a silent 'unreachable'
    try:
        R.run_tour(g, (5.0, 4.0, 0.3), goals, seed=0, snap_m=0.0)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_dijkstra_vs_astar():
    rng = np.random.default_rng(5)
    for g in (doorway_map(), box_map()):
        free = np.argwhere(g.plan_free)
        pairs = free[rng.choice(len(free), (25, 2))]
        D, P = g.dijkstra([tuple(p) for p in pairs[:, 0]])
        _, node = g.free_graph()
        for i, (a, b) in enumerate(pairs):
            cells, L = g.astar(tuple(a), tuple(b))
            Ld = D[i, node[b[0], b[1]]]
            if np.isfinite(Ld):
                assert cells is not None and abs(L - Ld) < 1e-9, (L, Ld)
                pc = g.path_cells(P[i], tuple(a), tuple(b))
                Lp = sum(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in zip(pc[:-1], pc[1:])) * g.res
                assert abs(Lp - Ld) < 1e-9
                # A* path is valid: consecutive cells 8-adjacent and plan-free
                c = np.array(cells)
                assert g.plan_free[c[:, 0], c[:, 1]].all() and np.abs(np.diff(c, axis=0)).max() == 1
            else:
                assert cells is None and math.isinf(L)
    # shortcut segments keep the clearance threshold
    g = doorway_map()
    W, L = g.plan_path((1.0, 1.0), (9.0, 7.0))
    for p, q in zip(W[:-1], W[1:]):
        assert g.visible(p, q)


def test_determinism_and_noise():
    g = doorway_map()
    goals = [(9.0, 7.0, 0.5), (8.0, 1.0, -1.0), (2.0, 6.5, 2.0)]
    a = R.run_tour(g, (1.0, 1.0, 0.0), goals, seed=3)
    b = R.run_tour(g, (1.0, 1.0, 0.0), goals, seed=3)
    c = R.run_tour(g, (1.0, 1.0, 0.0), goals, seed=4)
    for k in a["trajectory"]:
        assert np.array_equal(a["trajectory"][k], b["trajectory"][k])
        assert np.array_equal(a["trajectory"][k], c["trajectory"][k])        # the seed only moves the noise
    assert json.dumps(R.to_jsonable(a)) == json.dumps(R.to_jsonable(b))
    assert [q["noise"] for q in a["goals"]] != [q["noise"] for q in c["goals"]]
    # noise = default_rng(seed) draws in the input order of the goals
    rng = np.random.default_rng(3)
    ex = np.column_stack([rng.normal(0, 0.05, 3), rng.normal(0, 0.05, 3), rng.normal(0, 0.2, 3)])
    for q, e in zip(a["goals"], ex):
        assert np.allclose([q["noise"]["dx"], q["noise"]["dy"], q["noise"]["dpsi_deg"]], e, atol=0, rtol=0)


def test_tour_order():
    D = np.array([[0, 1, 5, 9], [1, 0, 4, 8], [5, 4, 0, 4], [9, 8, 4, 0]], float)
    assert R.plan_order(D, np.array([True] * 4)) == [0, 1, 2, 3]
    # random instances: 2-opt never ends above the independent nearest-neighbour tour, and is optimal on most
    import itertools
    rng = np.random.default_rng(11)
    n_opt = 0
    for _ in range(30):
        pts = rng.uniform(0, 10, (7, 2))
        D = np.hypot(*(pts[:, None] - pts[None]).transpose(2, 0, 1))
        o = R.plan_order(D, np.array([True] * 7))
        cost = sum(D[i, j] for i, j in zip(o[:-1], o[1:]))
        nn, left = [0], list(range(1, 7))
        while left:
            j = min(left, key=lambda q: D[nn[-1], q])
            nn.append(j)
            left.remove(j)
        nn_cost = sum(D[i, j] for i, j in zip(nn[:-1], nn[1:]))
        best = min(sum(D[i, j] for i, j in zip((0,) + pm[:-1], pm)) for pm in itertools.permutations(range(1, 7)))
        assert o[0] == 0 and sorted(o) == list(range(7)) and cost <= nn_cost + 1e-12
        n_opt += cost <= best + 1e-9
    assert n_opt >= 20, n_opt
    print("   2-opt optimal on %d of 30 random 6-goal instances" % n_opt)


def big_floor(seed=7):
    rng = np.random.default_rng(seed)
    sites = [(2.5 + 4.0 * i, 1.75 + 3.5 * j) for i in range(11) for j in range(6)]
    pick = rng.choice(len(sites), 51, replace=False)
    els = []
    for k in sorted(pick):
        cx, cy = sites[k]
        w, h = rng.uniform(0.3, 1.3, 2)
        els.append(rect(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    grid = R.OccupancyGrid(els, rect(0, 0, 45, 21))
    goals = []
    for i, e in enumerate(els):
        c = e.mean(0)
        dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        for d in rng.permutation(4):
            dx, dy = dirs[d]
            q = c + 1.5 * np.array([dx, dy])
            if grid.is_plannable(q):
                break
        goals.append({"id": "E%02d" % i, "x": float(q[0]), "y": float(q[1]), "psi": math.atan2(-dy, -dx)})
    return grid, els, goals


def test_big_floor():
    t0 = time.time()
    grid, els, goals = big_floor()
    t1 = time.time()
    r = R.run_tour(grid, (0.8, 0.8, 0.0), goals, seed=0, snap_m=0.5)
    t2 = time.time()
    assert t2 - t0 < 120.0, t2 - t0
    assert r["totals"]["captured"] == 51, r["totals"]
    check_tour(grid, r)
    R.plot_tour(grid, r, os.path.join(DEV, "robot_test_bigfloor.png"), "synthetic 45 x 21 m floor, 51 elements",
                obstacles=els)
    tot = r["totals"]
    print("   big floor: grid %s built in %.2f s, tour in %.2f s wall; sim time %.0f s, distance %.1f m, "
          "min clearance %.3f m" % (grid.shape, t1 - t0, t2 - t1, tot["time"], tot["distance"],
                                    min(q["min_clearance"] for q in r["goals"] if q["min_clearance"] is not None)))


def rot_rect(cx, cy, w, h, a):
    c, s = math.cos(a), math.sin(a)
    P = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return P @ np.array([[c, s], [-s, c]]) + [cx, cy]


def adversarial_map(m):
    """The reviewer's random map generator (work/out/cmp728/dev/review/robot/adv_collision.py, random_maps): 15-34
    rectangles on a 20 x 14 m room, 30 % of them thin walls (0.01-0.06 m), half rotated by a random angle; a random
    plannable start and 12 goals. Map index m uses default_rng(1000 + m)."""
    rng = np.random.default_rng(1000 + m)
    obs = []
    for _ in range(rng.integers(15, 35)):
        cx, cy = rng.uniform(1, 19), rng.uniform(1, 13)
        if rng.random() < 0.3:
            w, h = rng.uniform(0.01, 0.06), rng.uniform(0.5, 3.0)
        else:
            w, h = rng.uniform(0.05, 2.0, 2)
        a = rng.uniform(0, math.pi) if rng.random() < 0.5 else 0.0
        obs.append(rot_rect(cx, cy, w, h, a))
    g = R.OccupancyGrid(obs, rect(0, 0, 20, 14))
    free = np.argwhere(g.plan_free)
    pts = g.cell_to_world(free[rng.choice(len(free), 13, replace=False)]) + rng.uniform(-0.04, 0.04, (13, 2))
    pts = [p for p in pts if g.is_plannable(p)]
    start = (pts[0][0], pts[0][1], rng.uniform(-math.pi, math.pi))
    goals = [(p[0], p[1], rng.uniform(-math.pi, math.pi)) for p in pts[1:]]
    return g, start, goals


def test_rotated_thin_obstacles():
    """Regression for the rolling-corner collisions found in review: maps 10, 12 and 34 (seeds 1010, 1012, 1034)
    collided with rolling corners up to 30 deg; with a stop at every corner they must not."""
    for m in (10, 12, 34):
        g, start, goals = adversarial_map(m)
        r = R.run_tour(g, start, goals, seed=m)
        check_tour(g, r)
        assert r["totals"]["timeout"] == 0, (m, r["totals"])
        T = r["trajectory"]
        mc = min(g.obstacle_distance((x, y)) for x, y in zip(T["x"], T["y"]))
        print("   adversarial map %d: captured %d, unreachable %d, min exact clearance %.3f m"
              % (m, r["totals"]["captured"], r["totals"]["unreachable"], mc))


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def test_real_kat2_demo():
    import croprule
    import site_geom as S
    t0 = time.time()
    obs = S.obstacles("Kat_2")
    grid = R.OccupancyGrid(obs, S.slab_outline("Kat_2"))
    P = S.usable_poses("Kat_2")
    idx = np.linspace(0, len(P) - 1, 10).round().astype(int)
    goals, snap_d = [], []
    for i in idx:
        p = P[i]
        q = grid.snap_to_free((p["x"], p["y"]), 1.0)
        assert q is not None, p["frame"]
        snap_d.append(math.hypot(q[0] - p["x"], q[1] - p["y"]))
        goals.append({"id": "P%04d" % i, "x": float(q[0]), "y": float(q[1]), "psi": math.radians(p["heading_deg"])})
    st = dict(S.start_points("Kat_2")[0])
    # the walk's first usable camera position lies inside an occupied cell (a slab opening polygon) on this plan;
    # run_tour receives the RAW start and places the robot at the nearest plan-free cell centre within snap_m = 1.0
    # (the goals are already plannable, so snap_m does not move them)
    r = R.run_tour(grid, (st["x"], st["y"], st["psi"]), goals, seed=0, snap_m=1.0)
    st["start_snap_m"] = r["start_snap_m"]
    st["x_used"], st["y_used"] = r["start"][0], r["start"][1]
    assert r["start_snap_m"] > 0.0 and r["start_raw"][:2] == [st["x"], st["y"]]
    assert all(q["goal_used"][:2] == q["goal_pose"][:2] for q in r["goals"] if q["goal_used"] is not None)
    check_tour(grid, r, expect_collisions=r["totals"]["collisions"])
    png = os.path.join(DEV, "robot_kat2_demo.png")
    R.plot_tour(grid, r, png, "Kat_2 plan geometry (sheet_k13 elements, core walls, openings), 10 goals from usable "
                "R0 poses, seed 0", obstacles=obs)
    t1 = time.time()
    summ = {"script_sha256": {"robot.py": R.SCRIPT_SHA256, "test_robot.py": _sha(os.path.abspath(__file__)),
                              "site_geom.py": _sha(os.path.join(HERE, "site_geom.py")),
                              "croprule.py": _sha(os.path.join(HERE, "croprule.py"))},
            "inputs_sha256": {p: S.sha256_of(p) for p in (croprule.SHEET, S.PLAN_K3, S.DECLARED_S4A,
                                                         croprule.POSES["2d"])},
            "grid_shape": list(grid.shape), "grid_origin": grid.origin.tolist(), "occupied_cells": int(grid.occ.sum()),
            "plan_free_cells": int(grid.plan_free.sum()), "goal_snap_m": snap_d, "start": st,
            "order": r["order"], "totals": r["totals"], "wall_s": t1 - t0,
            "goals": [{k: q[k] for k in ("id", "goal_pose", "status", "reason", "reached_pose", "noise",
                                         "path_length", "time", "collisions", "min_clearance")} for q in r["goals"]]}
    p = os.path.join(DEV, "robot_kat2_demo.json")
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(R.to_jsonable(summ), f, indent=1)
    os.replace(p + ".tmp", p)
    tot = r["totals"]
    assert tot["collisions"] == 0, tot
    print("   Kat_2 demo: grid %s, captured %d / timeout %d / unreachable %d, collisions %d, sim %.0f s, %.1f m, "
          "wall %.1f s" % (grid.shape, tot["captured"], tot["timeout"], tot["unreachable"], tot["collisions"],
                           tot["time"], tot["distance"], t1 - t0))


def main():
    os.makedirs(DEV, exist_ok=True)
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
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
