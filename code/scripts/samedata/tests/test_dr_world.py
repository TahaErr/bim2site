"""Tests of dr_world.py (plan docs/superpowers/plans/2026-12-20-drone-autonomy.md, Task 1)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_world as W  # noqa: E402

SQUARE10 = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
SQUARE20 = 2.0 * SQUARE10


def _sq(cx, cy, side):
    h = side / 2.0
    return np.array([[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]])


def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _same(a: W.Storey, b: W.Storey) -> bool:
    return W.storey_fingerprint(a) == W.storey_fingerprint(b)


# ------------------------------------------------------------------------------------------------ procedural storeys
def test_make_storey_deterministic_and_seed_dependent():
    a, b, c = W.make_storey(0, "mid"), W.make_storey(0, "mid"), W.make_storey(1, "mid")
    assert _same(a, b)
    assert np.array_equal(a.start, b.start) and len(a.obstacles) == len(b.obstacles)
    assert all(np.array_equal(p, q) for p, q in zip(a.obstacles, b.obstacles))
    assert not _same(a, c)
    assert not np.array_equal(a.outline, c.outline) or not np.array_equal(a.start, c.start)
    assert a.seed == 0 and a.level == "mid" and c.seed == 1


def test_make_storey_rejects_unknown_level():
    with pytest.raises(ValueError):
        W.make_storey(0, "dense")


@pytest.mark.parametrize("level", ["low", "mid", "high"])
def test_prop_spacing_per_level_within_bounds(level):
    lo, hi = W.PROP_SPACING[level]
    for seed in (0, 1):
        st = W.make_storey(seed, level)
        sx, sy = st.meta["prop_spacing"]
        assert lo <= sx <= hi and lo <= sy <= hi
        xy = np.asarray(st.meta["props_xy"])
        assert len(xy) == st.meta["n_props"] > 20
        # every prop lies within the jitter of a node of its lattice
        org = np.asarray(st.meta["prop_origin"])
        sp = np.array([sx, sy])
        off = (xy - org) / sp
        res = np.abs(off - np.round(off)) * sp
        assert res.max() <= W.PROP_JITTER + 1e-9
        # nearest-neighbour distances follow the spacing
        from scipy.spatial import cKDTree
        nn = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
        assert lo - 2 * W.PROP_JITTER <= nn <= hi + 2 * W.PROP_JITTER


@pytest.mark.parametrize("level", ["low", "mid", "high"])
def test_no_prop_within_04_of_a_column_face(level):
    import shapely
    st = W.make_storey(3, level)
    n_w, n_p = st.meta["n_walls"], st.meta["n_props"]
    props = st.obstacles[n_w:n_w + n_p]
    assert len(props) == n_p and all(p.shape == (8, 2) for p in props)
    cols = shapely.union_all([shapely.Polygon(c) for c in st.columns])
    dmin = min(shapely.distance(shapely.Polygon(p), cols) for p in props)
    assert dmin >= W.PROP_COLUMN_CLEAR - 1e-9


@pytest.mark.parametrize("level", ["low", "mid", "high"])
def test_storey_values_follow_the_global_constraints(level):
    import shapely
    for seed in (5, 6):
        st = W.make_storey(seed, level)
        w, h = np.ptp(st.outline, axis=0)
        assert 30.0 <= w <= 50.0 and 20.0 <= h <= 30.0
        assert len(st.columns) == len(st.column_ids) == len(set(st.column_ids)) >= 4
        for c in st.columns:
            side = np.ptp(c, axis=0)
            assert c.shape == (4, 2) and 0.4 - 1e-9 <= side[0] <= 0.6 + 1e-9 and abs(side[0] - side[1]) < 1e-9
        sx, sy = st.meta["column_spacing"]
        assert 5.0 <= sx <= 8.0 and 5.0 <= sy <= 8.0
        n_w, n_p, n_b = st.meta["n_walls"], st.meta["n_props"], st.meta["n_boxes"]
        assert 0 <= n_w <= 4 and 3 <= n_b <= 8 and len(st.obstacles) == n_w + n_p + n_b
        for wall in st.obstacles[:n_w]:
            a, b = sorted(np.ptp(wall, axis=0))
            assert abs(a - 0.25) < 1e-9 and 2.0 - 1e-9 <= b <= 4.0 + 1e-9
        for box in st.obstacles[n_w + n_p:]:
            a, b = np.ptp(box, axis=0)
            assert 0.5 - 1e-9 <= a <= 2.0 + 1e-9 and 0.5 - 1e-9 <= b <= 2.0 + 1e-9
        assert 0 <= len(st.meta["corridors"]) <= 3
        props = [shapely.Polygon(p) for p in st.obstacles[n_w:n_w + n_p]]
        for cor in st.meta["corridors"]:
            strip = shapely.Polygon(np.asarray(cor))
            assert abs(min(np.ptp(np.asarray(cor), axis=0)) - 1.5) < 1e-9
            assert not any(strip.intersects(p) for p in props)
        g = W.true_grid(st)
        assert g.radius == 0.25 and g.margin == 0.05 and abs(g.thr - 0.30) < 1e-12 and g.res == 0.10
        r, c = g.world_to_cell(st.start)
        assert g.plan_free[r, c]
        assert shapely.Polygon(st.outline).exterior.distance(shapely.Point(st.start)) <= 2.0 + 1e-9
        assert shapely.Polygon(st.outline).contains(shapely.Point(st.start))
        # every column sits inside the outline, away from it
        assert all(shapely.Polygon(st.outline).contains(shapely.Polygon(c)) for c in st.columns)


def test_true_grid_marks_every_obstacle_and_follows_edits():
    st = W.make_storey(2, "low")
    g = W.true_grid(st)
    for poly in st.columns + st.obstacles[:3] + st.obstacles[-2:]:
        r, c = g.world_to_cell(np.mean(poly, axis=0))
        assert g.occ[r, c]
    assert W.true_grid(st) is g                      # cached while the storey is unchanged
    st.obstacles = list(st.obstacles) + [_sq(*st.start, 0.3)]
    g2 = W.true_grid(st)
    r, c = g2.world_to_cell(st.start)
    assert g2 is not g and g2.occ[r, c] and not g.occ[r, c]


def test_one_seed_gives_one_layout_at_every_level():
    sts = [W.make_storey(8, lev) for lev in W.LEVELS]
    if all(s.meta["attempt"] == 0 for s in sts):
        for s in sts[1:]:
            assert np.array_equal(s.outline, sts[0].outline)
            assert all(np.array_equal(a, b) for a, b in zip(s.columns, sts[0].columns))
            assert s.meta["n_boxes"] == sts[0].meta["n_boxes"]
    assert sts[0].meta["n_props"] < sts[1].meta["n_props"] < sts[2].meta["n_props"]


def test_make_storey_draws_again_when_the_start_is_invalid(monkeypatch):
    real = W.draw_start
    calls = []

    def first_fails(grid, outline, rng, **kw):
        calls.append(1)
        return None if len(calls) == 1 else real(grid, outline, rng, **kw)

    monkeypatch.setattr(W, "draw_start", first_fails)
    st = W.make_storey(0, "low")
    assert st.meta["attempt"] == 1 and len(calls) == 2
    g = W.true_grid(st)
    assert g.plan_free[tuple(g.world_to_cell(st.start))]


def test_bim_prior_holds_outline_and_columns_only():
    st = W.make_storey(9, "mid")
    g = W.true_grid(st)
    prior = W.bim_prior(st)
    assert prior.shape == g.shape and not (prior & ~g.occ).any()
    for c in st.columns:
        assert prior[tuple(g.world_to_cell(W.column_centre(c)))]
    n_w = st.meta["n_walls"]
    prop = st.obstacles[n_w]
    rc = tuple(g.world_to_cell(np.mean(prop, axis=0)))
    assert g.occ[rc] and not prior[rc]
    assert prior[0, 0] and prior[-1, -1]


def test_draw_start_reports_an_invalid_storey():
    rng = np.random.default_rng(0)
    full = W.grid_of([_rect(0.2, 0.2, 9.8, 9.8)], SQUARE10)
    assert W.draw_start(full, SQUARE10, rng) is None
    empty = W.grid_of([], SQUARE10)
    p = W.draw_start(empty, SQUARE10, rng)
    assert p is not None and empty.plan_free[tuple(empty.world_to_cell(p))]


# ------------------------------------------------------------------------------------------------ grids
def test_grid_from_mask_reproduces_the_polygon_grid():
    st = W.make_storey(4, "mid")
    g = W.true_grid(st)
    g.free_graph()
    m = W.grid_from_mask(g, g.occ)
    assert m is not g and m.occ is not g.occ
    assert np.array_equal(m.dist, g.dist) and np.array_equal(m.plan_free, g.plan_free)
    assert m._graph is None and m._node is None and not hasattr(m, "_rc_of")
    assert np.array_equal(m.origin, g.origin) and m.shape == g.shape and m.thr == g.thr
    a = tuple(g.world_to_cell(st.start))
    free = np.argwhere(g.plan_free)
    b = tuple(free[len(free) // 2])
    pa, la = g.astar(a, b)
    pb, lb = m.astar(a, b)
    assert (pa is None) == (pb is None) and (la == lb or abs(la - lb) < 1e-12)
    with pytest.raises(ValueError):
        W.grid_from_mask(g, g.occ[:-1])


def test_grid_from_mask_without_obstacles_is_all_free():
    g = W.grid_of([], SQUARE10)
    m = W.grid_from_mask(g, np.zeros(g.shape, bool))
    assert m.plan_free.all() and np.isfinite(m.dist).all()
    assert m.astar((0, 0), (m.shape[0] - 1, m.shape[1] - 1))[0] is not None


# ------------------------------------------------------------------------------------------------ sensor and map
def test_scan_square_side_10_from_centre():
    g = W.grid_of([], SQUARE10)
    r = W.scan(g, (5.0, 5.0))
    assert r.shape == (360,)
    for k in (0, 90, 180, 270):
        assert r[k] == pytest.approx(5.0, abs=0.1)
    assert r[45] == 6.0                                             # the corner is beyond the 6 m range
    assert W.scan(g, (5.0, 5.0), max_range=8.0)[45] == pytest.approx(5.0 * math.sqrt(2.0), abs=0.15)
    assert (r <= 6.0).all() and (r > 0).all()
    r8 = W.scan(g, (5.0, 5.0), n_beams=8, max_range=3.0)
    assert r8.shape == (8,) and np.allclose(r8, 3.0)


def test_scan_hits_an_obstacle_and_misses_nothing():
    wall = _rect(7.05, 2.0, 7.55, 8.0)
    g = W.grid_of([wall], SQUARE10)
    p = np.array([5.03, 5.04])
    r = W.scan(g, p)
    assert r[0] == pytest.approx(2.02, abs=0.1)
    assert r[180] == pytest.approx(5.03, abs=0.1)
    # each ray end lies in an occupied cell (or past it by less than a cell), never beyond an occupied one
    ang = np.arange(360) * 2 * np.pi / 360
    d = np.stack([np.cos(ang), np.sin(ang)], 1)
    for k in range(360):
        if r[k] < 6.0:
            hit = g.world_to_cell(p + (r[k] + 1e-6) * d[k])
            assert g.occ[hit[0], hit[1]]
        ts = np.arange(0.0, r[k] - 1e-6, 0.01)
        cells = g.world_to_cell(p + ts[:, None] * d[k])
        assert not g.occ[cells[:, 0], cells[:, 1]].any()


def test_online_map_marks_hit_occupied_and_cells_before_free():
    wall = _rect(7.05, 2.0, 7.55, 8.0)
    g = W.grid_of([wall], SQUARE10)
    p = np.array([5.03, 5.04])
    om = W.OnlineMap(g)
    assert om.known_frac() == 0.0
    assert om.grid().plan_free.sum() == g.shape[0] * g.shape[1]     # unknown counts as free
    om.update(p, W.scan(g, p))
    hit = g.world_to_cell((7.06, 5.04))
    assert om.state[hit[0], hit[1]] == W.OCC
    for x in np.arange(5.05, 7.0, 0.1):
        rc = g.world_to_cell((x, 5.04))
        assert om.state[rc[0], rc[1]] == W.FREE
    behind = g.world_to_cell((7.3, 5.04))
    assert om.state[behind[0], behind[1]] == W.UNKNOWN
    assert 0.0 < om.known_frac() < 1.0
    grid = om.grid()
    assert grid.occ[hit[0], hit[1]] and not grid.plan_free[hit[0], hit[1]]
    assert np.array_equal(grid.occ, om.state == W.OCC)              # unknown is free, occupied never
    assert not grid.plan_free[om.state == W.OCC].any()
    assert om.grid() is grid                                        # cached until a new occupied cell
    # soundness: nothing marked free is occupied in truth, every occupied mark is occupied in truth
    assert not (g.occ & (om.state == W.FREE)).any()
    assert (g.occ[om.state == W.OCC]).all()


def test_online_map_occupied_is_sticky_and_prior_counts():
    g = W.grid_of([], SQUARE10)
    prior = np.zeros(g.shape, bool)
    prior[60, 60] = True
    om = W.OnlineMap(g, prior_occ=prior)
    assert om.state[60, 60] == W.OCC
    p = g.cell_to_world((60, 40))
    om.update(p, np.full(360, 6.0))                 # no hit: the beam crosses the prior cell's row
    assert om.state[60, 60] == W.OCC
    assert om.grid().occ[60, 60]
    assert om.known_frac() > 0.0


def test_online_map_on_a_procedural_storey_is_sound():
    st = W.make_storey(7, "high")
    g = W.true_grid(st)
    om = W.OnlineMap(g)
    p = st.start
    for k in range(3):
        om.update(p, W.scan(g, p))
    assert not (g.occ & (om.state == W.FREE)).any()
    assert g.occ[om.state == W.OCC].all()
    assert (om.state == W.OCC).sum() > 0


def test_online_map_stays_sound_on_the_step_lattice():
    # the start is a cell centre and 0.25 m steps put the drone on cell edges and corners, where the 45-degree
    # beams run exactly through cell corners
    st = W.make_storey(11, "high")
    g = W.true_grid(st)
    om = W.OnlineMap(g)
    n = 0
    for i in range(-8, 9):
        for j in range(-8, 9):
            p = st.start + W.STEP_M * np.array([i, j])
            rc = g.world_to_cell(p)
            if not (g.in_bounds(rc) and g.plan_free[rc[0], rc[1]]):
                continue
            om.update(p, W.scan(g, p))
            n += 1
    assert n > 20
    assert not (g.occ & (om.state == W.FREE)).any()
    assert g.occ[om.state == W.OCC].all()


def test_scan_through_a_cell_corner_between_two_occupied_cells():
    g = W.grid_of([], SQUARE10)
    occ = g.occ.copy()
    c0 = g.world_to_cell((5.05, 5.05))
    occ[c0[0] + 2, c0[1] + 3] = True                 # side cells of the corner the 45-degree beam crosses
    occ[c0[0] + 3, c0[1] + 2] = True
    m = W.grid_from_mask(g, occ)
    p = m.cell_to_world(c0)
    r = W.scan(m, p, n_beams=8, max_range=3.0)
    assert r[1] == 3.0                               # a corner touch is no crossing: the beam goes on
    om = W.OnlineMap(m)
    om.update(p, r, max_range=3.0)
    assert not (m.occ & (om.state == W.FREE)).any()
    assert m.occ[om.state == W.OCC].all()
    assert om.state[c0[0] + 2, c0[1] + 3] == W.UNKNOWN and om.state[c0[0] + 4, c0[1] + 4] == W.FREE


# ------------------------------------------------------------------------------------------------ views
def _view_world(with_prop=False):
    col = _sq(10.0, 10.0, 0.5)
    obs = [W.prop_polygon((11.0, 10.0))] if with_prop else []
    return col, W.grid_of([col] + obs, SQUARE20)


def test_valid_view_distance_bounds():
    col, g = _view_world()
    assert W.valid_view(g, (12.0, 10.02), col, [])
    assert not W.valid_view(g, (10.9, 10.02), col, [])
    assert not W.valid_view(g, (14.1, 10.02), col, [])
    assert W.valid_view(g, (11.0, 10.02), col, []) and W.valid_view(g, (13.99, 10.02), col, [])


def test_valid_view_rejects_an_occluded_line():
    col, g = _view_world(with_prop=True)
    assert not W.line_of_sight(g, (12.5, 10.02), col)
    assert not W.valid_view(g, (12.5, 10.02), col, [])
    assert W.line_of_sight(g, (10.02, 12.5), col)
    assert W.valid_view(g, (10.02, 12.5), col, [])


def test_valid_view_spacing_from_earlier_views():
    col, g = _view_world()
    earlier = [np.array([12.0, 10.0])]
    assert not W.valid_view(g, (12.0, 10.5), col, earlier)         # 0.5 m from an earlier view
    assert not W.valid_view(g, (13.0, 10.4), col, earlier)         # 1.08 m away but 7.6 deg of bearing
    assert W.valid_view(g, (10.0, 12.0), col, earlier)             # 2.8 m and 90 deg
    three = earlier + [np.array([10.0, 12.0]), np.array([8.0, 10.0])]
    assert not W.valid_view(g, (10.0, 8.0), col, three)            # at most 3 views


def test_line_of_sight_blocked_by_a_wall_and_from_inside_an_obstacle():
    col = _sq(10.0, 10.0, 0.5)
    wall = _rect(11.5, 8.0, 11.75, 12.0)
    g = W.grid_of([col, wall], SQUARE20)
    assert not W.line_of_sight(g, (13.0, 10.3), col)
    assert W.line_of_sight(g, (8.0, 10.3), col)
    assert not W.line_of_sight(g, (11.6, 10.0), col)


# ------------------------------------------------------------------------------------------------ snapping
def test_snap_free_moves_a_start_out_of_a_prop_inflation():
    g = W.grid_of([W.prop_polygon((5.0, 5.0))], SQUARE10)
    xy = np.array([5.15, 5.02])
    rc = g.world_to_cell(xy)
    assert not g.plan_free[rc[0], rc[1]]
    p = W.snap_free(g, xy)
    assert p is not None and 0.0 < np.hypot(*(p - xy)) <= 1.0
    r2 = g.world_to_cell(p)
    assert g.plan_free[r2[0], r2[1]]
    free_xy = np.array([2.03, 2.04])
    assert np.array_equal(W.snap_free(g, free_xy), free_xy)


def test_snap_free_returns_none_when_nothing_is_free_within_1m():
    g = W.grid_of([_rect(3.0, 3.0, 7.0, 7.0)], SQUARE10)
    assert W.snap_free(g, (5.0, 5.0)) is None
    assert W.snap_free(g, (5.0, 5.0), max_m=3.0) is not None
