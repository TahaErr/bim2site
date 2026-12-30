"""Tests of dr_env.py (plan docs/superpowers/plans/2026-12-20-drone-autonomy.md, Task 2)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_env as E  # noqa: E402
import dr_world as W  # noqa: E402

S = math.sqrt(0.5)


def _sq(cx, cy, side):
    h = side / 2.0
    return np.array([[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]])


def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _storey(outline, columns, obstacles=(), start=(1.0, 1.0)):
    return W.Storey(outline=np.asarray(outline, float), columns=[np.asarray(c, float) for c in columns],
                    column_ids=[f"H{i:02d}" for i in range(len(columns))], obstacles=[np.asarray(o, float)
                                                                                      for o in obstacles],
                    start=np.asarray(start, float), level="hand", seed=-1)


def one_column(start=(0.85, 3.0)):
    """Outline 10 x 6 m, one 0.5 m column centred at (5, 3), no obstacles."""
    return _storey(_rect(0, 0, 10, 6), [_sq(5.0, 3.0, 0.5)], start=start)


def boxed_storey():
    """Outline 14 x 8 m; column H00 open at (3.5, 4); column H01 at (10.5, 4) boxed in by a closed square ring of
    props (8-gons every 0.1 m on a square of half-side 0.8 m)."""
    ring = []
    cx, cy, h = 10.5, 4.0, 0.8
    t = np.arange(-h, h, 0.1)
    for v in t:
        ring += [(cx + v, cy - h), (cx + h, cy + v), (cx - v, cy + h), (cx - h, cy - v)]
    props = [W.prop_polygon(p) for p in ring]
    return _storey(_rect(0, 0, 14, 8), [_sq(3.5, 4.0, 0.5), _sq(10.5, 4.0, 0.5)], props, start=(7.0, 1.0))


# ------------------------------------------------------------------------------------------------ helpers
def test_heading_vectors_are_exact_unit_steps():
    H = E.HEADINGS
    assert H.shape == (8, 2)
    assert np.allclose(np.hypot(H[:, 0], H[:, 1]), 1.0)
    assert tuple(H[0]) == (1.0, 0.0) and tuple(H[2]) == (0.0, 1.0)
    assert tuple(H[4]) == (-1.0, 0.0) and tuple(H[6]) == (0.0, -1.0)
    for k in range(8):
        assert math.isclose(math.degrees(math.atan2(H[k, 1], H[k, 0])) % 360.0, k * 45.0, abs_tol=1e-9)


def test_view_candidates_follow_the_view_rule_exactly():
    st = W.make_storey(4, "mid")
    true = W.true_grid(st)
    cands = E.view_candidates(true, st)
    assert set(cands) == set(st.column_ids)
    rng = np.random.default_rng(0)
    n_checked = 0
    for cid, poly in zip(st.column_ids, st.columns):
        c = cands[cid]
        if len(c["xy"]) == 0:
            continue
        for j in rng.choice(len(c["xy"]), size=min(15, len(c["xy"])), replace=False):
            assert W.valid_view(true, c["xy"][j], poly, [])
            r, cc = c["rc"][j]
            assert true.plan_free[r, cc]
            n_checked += 1
    assert n_checked > 50
    # cells of the annulus left out are not valid views (or not reachable)
    reach = E._component_mask(true, E._start_xy(true, st))
    cid, poly = st.column_ids[0], st.columns[0]
    cen = W.column_centre(poly)
    kept = {tuple(v) for v in cands[cid]["rc"].tolist()}
    r0, c0 = true.world_to_cell(cen - 4.0)
    r1, c1 = true.world_to_cell(cen + 4.0)
    for r in range(max(r0, 0), min(r1 + 1, true.shape[0]), 3):
        for c in range(max(c0, 0), min(c1 + 1, true.shape[1]), 3):
            p = true.cell_to_world(np.array([r, c]))
            ok = bool(reach[r, c]) and W.valid_view(true, p, poly, [])
            assert ok == ((r, c) in kept)


def test_reachable_views_on_an_open_storey():
    st = one_column()
    rv = E.reachable_views(W.true_grid(st), st)
    assert rv == {"H00": True}


# ------------------------------------------------------------------------------------------------ Episode
def test_refused_step_never_changes_pos_hand_built():
    st = one_column(start=(4.2, 3.0))            # 0.55 m from the column face; a step east enters its inflation
    ep = E.Episode(st, budget_steps=10)
    p0 = ep.pos.copy()
    parts = ep.step_move(0)
    assert parts["refused_step"] and not parts["moved"]
    assert np.array_equal(ep.pos, p0)
    assert parts["total"] == pytest.approx(E.R_REFUSED)
    assert ep.refused == 1 and ep.steps == 1 and ep.moves == 0
    m = ep.metrics()
    assert m["refused"] == 1 and m["path_m"] == 0.0 and m["steps"] == 1


def test_refused_steps_on_a_procedural_storey_random_walk():
    st = W.make_storey(5, "high")
    ep = E.Episode(st, budget_steps=400)
    true = ep.true
    rng = np.random.default_rng(1)
    n_ref = n_mov = 0
    while not ep.done:
        p0 = ep.pos.copy()
        k = int(rng.integers(8))
        parts = ep.step_move(k)
        if parts["refused_step"]:
            assert np.array_equal(ep.pos, p0)
            n_ref += 1
        else:
            assert parts["moved"]
            assert np.allclose(ep.pos - p0, E.STEP_M * E.HEADINGS[k], atol=1e-12)
            assert E.segment_free(true, p0, ep.pos)
            n_mov += 1
        r, c = true.world_to_cell(ep.pos)
        assert true.plan_free[r, c]
        assert true.obstacle_distance(ep.pos) >= W.RADIUS - 0.05
    assert n_ref == ep.refused > 0 and n_mov == ep.moves > 0
    assert ep.steps == 400 and ep.end_reason in ("budget", "complete")


def test_blind_sensor_still_cannot_pass_an_obstacle(monkeypatch):
    """Review Focus: the online map can miss an obstacle; the step check uses the true map."""
    prop = W.prop_polygon((3.0, 3.0))
    st = _storey(_rect(0, 0, 10, 6), [_sq(8.5, 4.5, 0.5)], [prop], start=(2.0, 3.0))
    monkeypatch.setattr(E.W, "scan", lambda true, xy, n_beams=360, max_range=6.0: np.full(n_beams, max_range))
    ep = E.Episode(st, budget_steps=50)
    prior = E._prior(st, ep.true)
    assert not ((ep.online.state == W.OCC) & ~prior).any()      # the map never saw the prop
    n_ref = 0
    for _ in range(12):
        p0 = ep.pos.copy()
        parts = ep.step_move(0)                  # straight east through the prop
        n_ref += parts["refused_step"]
        assert ep.pos[0] < 3.0 - W.RADIUS
        if parts["refused_step"]:
            assert np.array_equal(ep.pos, p0)
    assert n_ref >= 8
    assert ep.true.obstacle_distance(ep.pos) >= W.RADIUS


def test_boxed_column_is_unreachable_and_the_episode_ends_at_the_budget():
    st = boxed_storey()
    true = W.true_grid(st)
    assert E.reachable_views(true, st) == {"H00": True, "H01": False}
    ep = E.Episode(st, budget_steps=60)
    assert ep.open["H01"] is False and ep.open["H00"] is True
    res = E.go_to(ep, np.array([10.5, 4.0]))         # inside the ring: never reached
    assert res["status"] in ("blocked", "done")
    assert not ep.views["H01"]
    n = 0
    while not ep.done:
        ep.step_move(6)                          # south into the outline: refused until the budget
        n += 1
        assert n <= 60
    assert ep.end_reason == "budget" and ep.steps == 60
    m = ep.metrics()
    assert m["unreachable"] == 1 and m["columns_total"] == 2 and m["success"] is False
    assert m["steps"] == 60


def test_boxed_column_episode_completes_without_it():
    """When every reachable view is taken the episode ends (no hang) with the boxed column unreachable."""
    st = boxed_storey()
    ep = E.Episode(st, budget_steps=4000)
    guard = 0
    while not ep.done and guard < 40:
        guard += 1
        cands = E.select_candidates(ep)
        assert all(c["cid"] == "H00" or c["finished"] for c in cands)
        live = [c for c in cands if c["cid"] == "H00"]
        if not live:
            break
        E.go_to(ep, live[0]["xy"])
    assert ep.done and ep.end_reason == "complete" and ep.completed
    m = ep.metrics()
    assert m["unreachable"] == 1 and m["success"] is True
    assert len(ep.views["H00"]) >= 1 and not ep.views["H01"]


def test_metrics_with_no_views_are_zeros():
    st = boxed_storey()
    ep = E.Episode(st, budget_steps=0)
    assert ep.done and ep.end_reason == "budget"
    m = ep.metrics()
    for k in ("columns_viewed", "steps", "refused", "moves", "views_total"):
        assert m[k] == 0
    assert m["views_per_column"] == 0.0 and m["path_m"] == 0.0 and m["success"] is False
    assert set(E.METRIC_KEYS) <= set(m)
    # a storey without columns: no division by zero
    st0 = _storey(_rect(0, 0, 10, 6), [], start=(2.0, 2.0))
    ep0 = E.Episode(st0, budget_steps=5)
    m0 = ep0.metrics()
    assert m0["columns_total"] == 0 and m0["views_per_column"] == 0.0 and m0["columns_viewed"] == 0
    assert ep0.done
    # a step on a finished episode is a no-op, not an error
    parts = ep.step_move(0)
    assert parts["total"] == 0.0 and parts["done"] and ep.steps == 0


def test_rewards_follow_the_global_constraints():
    st = one_column(start=(0.85, 3.0))           # 4.15 m from the column centre: no view at the start
    ep = E.Episode(st, budget_steps=200)
    assert ep.start_parts["total"] == 0.0 and not ep.views["H00"]
    p = ep.step_move(0)                          # (1.10, 3.0): 3.90 m, first valid view
    assert p["new_views"] == ["H00"]
    assert p["view_first"] == E.R_VIEW_FIRST and p["step"] == E.R_STEP
    assert p["total"] == pytest.approx(1.0 - 0.01)
    p = ep.step_move(0)                          # (1.35, 3.0): too close to the first view
    assert p["total"] == pytest.approx(-0.01) and not p["new_views"]
    # walk north-east until the second view (bearing >= 30 deg and >= 1 m from the first)
    totals = []
    while len(ep.views["H00"]) < 2:
        p = ep.step_move(1)
        totals.append(p["total"])
    assert totals[-1] == pytest.approx(0.3 - 0.01)
    assert all(t == pytest.approx(-0.01) for t in totals[:-1])
    # refused step: north into the outline (y <= 5.7 is plan-free)
    n_before = ep.refused
    while ep.refused == n_before:
        p = ep.step_move(2)
    assert p["total"] == pytest.approx(-0.5) and p["refused_step"]
    # third view from the south side: the episode completes with the terminal bonus
    E.go_to(ep, np.array([5.0, 0.9]))
    if not ep.done:
        E.go_to(ep, np.array([5.0, 1.0]), grid_fn=lambda: ep.true)
    assert ep.done and ep.end_reason == "complete" and len(ep.views["H00"]) == 3
    last = ep.last_parts
    assert last["terminal"] == E.R_TERMINAL
    assert last["total"] == pytest.approx(0.3 - 0.01 + 2.0)
    m = ep.metrics()
    assert m["success"] is True and m["columns_viewed"] == 1 and m["views_per_column"] == 3.0
    exp = 1.0 + 0.3 + 0.3 + 2.0 - 0.01 * ep.moves - 0.5 * ep.refused
    assert m["reward_total"] == pytest.approx(exp)


def test_two_first_views_in_one_step_and_start_views():
    st = _storey(_rect(0, 0, 12, 6), [_sq(3.0, 3.0, 0.5), _sq(9.0, 3.0, 0.5)], start=(6.0, 2.0))
    ep = E.Episode(st, budget_steps=50)
    # at the start both columns are 3.16 m away: two first views taken at the start pose, paid with the first step
    assert sorted(ep.start_parts["new_views"]) == ["H00", "H01"]
    assert ep.start_parts["total"] == pytest.approx(2.0)
    env = E.NavEnv(storey=st)
    env.reset(seed=0)
    _o, r, term, trunc, _i = env.step(2)
    assert r == pytest.approx(2.0 - 0.01) and not term and not trunc


def test_oracle_steps_matches_a_hand_count():
    st = one_column(start=(0.85, 3.0))
    true = W.true_grid(st)
    n = E.oracle_steps(st)
    # nearest valid viewpoint by graph distance from the start, one column: tour = that path
    c = E.view_candidates(true, st)["H00"]
    s = tuple(true.world_to_cell(E._start_xy(true, st)))
    D, _ = true.dijkstra([s])
    _G, node = true.free_graph()
    L = float(D[0, node[c["rc"][:, 0], c["rc"][:, 1]]].min())
    assert n == max(1, math.ceil(L / E.STEP_M - 1e-9))
    st2 = W.make_storey(7, "low")
    a, b = E.oracle_steps(st2), E.oracle_steps(st2)
    assert a == b and a > 20


def test_go_to_reaches_a_far_goal_on_an_open_storey():
    st = _storey(_rect(0, 0, 20, 12), [_sq(18.5, 1.0, 0.5)], start=(1.0, 1.0))   # column 8.5 m off the path
    ep = E.Episode(st, budget_steps=500)
    res = E.go_to(ep, np.array([18.0, 10.5]))
    assert res["status"] == "reached" and ep.refused == 0
    assert np.hypot(*(ep.pos - [18.0, 10.5])) <= E.REACH_M
    assert ep.moves <= math.ceil(1.15 * np.hypot(17.0, 9.5) / E.STEP_M) + 4


def test_go_to_passes_a_narrow_corridor_with_a_manoeuvre(monkeypatch):
    """Two 3 m walls leave a corridor whose plan-free band is one cell (0.1 m) wide; from this start single greedy
    steps cannot enter it, the breadth-first manoeuvre can."""
    walls = [_rect(5.0, 0.0, 8.0, 3.62), _rect(5.0, 4.43, 8.0, 8.0)]
    st = _storey(_rect(0, 0, 12, 8), [_sq(11.0, 0.8, 0.5)], walls, start=(2.0, 2.17))
    true = W.true_grid(st)
    _r, c = true.world_to_cell(np.array([6.5, 4.0]))
    assert int(true.plan_free[:, c].sum()) == 1
    ep = E.Episode(st, budget_steps=400)
    res = E.go_to(ep, np.array([10.0, 6.0]), grid_fn=lambda: true)
    assert res["status"] == "reached" and ep.refused == 0 and res["manoeuvres"] >= 1
    assert max(p[0] for p in ep.trail) > 9.0
    for a, b in zip(ep.trail[:-1], ep.trail[1:]):
        assert E.segment_free(true, a, b)
    monkeypatch.setattr(E._Field, "manoeuvre", lambda self, *a, **k: None)
    ep2 = E.Episode(st, budget_steps=400)
    assert E.go_to(ep2, np.array([10.0, 6.0]), grid_fn=lambda: true)["status"] == "blocked"


def test_candidates_keep_the_view_rule_within_the_reach_tolerance():
    st = one_column(start=(1.5, 1.5))
    ep = E.Episode(st, budget_steps=100)
    E.go_to(ep, np.array([1.3, 3.0]))
    assert len(ep.views["H00"]) == 1
    cen = ep.centres[0]
    e = ep.views["H00"][0]
    be = math.atan2(e[1] - cen[1], e[0] - cen[0])
    cands = E.select_candidates(ep, k=16)
    assert cands
    rng = np.random.default_rng(0)
    for c in cands:
        for _ in range(20):
            a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, E.REACH_M)
            p = c["xy"] + r * np.array([math.cos(a), math.sin(a)])
            d = float(np.hypot(*(p - cen)))
            assert W.VIEW_MIN_M <= d <= W.VIEW_MAX_M
            assert np.hypot(*(p - e)) >= W.VIEW_SEP_M
            g = abs(math.degrees(W.robot.wrap(math.atan2(p[1] - cen[1], p[0] - cen[0]) - be)))
            assert g >= W.VIEW_SEP_DEG


def test_selectenv_row0_completes_a_low_storey_within_budget():
    env = E.SelectEnv(storey=W.make_storey(1001, "low"))
    _o, info = env.reset(seed=0)
    term = trunc = False
    n = 0
    while not (term or trunc):
        _o, _r, term, trunc, inf = env.step(0)
        n += 1
        assert n < 400
    m = inf["metrics"]
    assert term and m["end_reason"] == "complete" and m["success"] is True
    assert m["steps"] <= info["budget"] and m["views_per_column"] == 3.0 and m["refused"] == 0


def test_episode_is_deterministic():
    st = W.make_storey(2, "mid")
    ms = []
    for _ in range(2):
        ep = E.Episode(st, budget_steps=150)
        rng = np.random.default_rng(3)
        while not ep.done:
            ep.step_move(int(rng.integers(8)))
        ms.append(ep.metrics())
    assert ms[0] == ms[1]


# ------------------------------------------------------------------------------------------------ environments
def test_navenv_passes_check_env():
    from gymnasium.utils.env_checker import check_env
    env = E.NavEnv(storey=one_column(start=(1.5, 1.5)))
    check_env(env, skip_render_check=True)


def test_selectenv_passes_check_env():
    from gymnasium.utils.env_checker import check_env
    env = E.SelectEnv(storey=boxed_storey())
    check_env(env, skip_render_check=True)


def test_navenv_observation_content():
    st = one_column(start=(1.5, 1.5))
    env = E.NavEnv(storey=st)
    obs, info = env.reset(seed=0)
    assert obs["map"].shape == (3, 64, 64) and obs["map"].dtype == np.uint8
    assert obs["vec"].shape == (21,) and obs["vec"].dtype == np.float32
    planes = obs["map"].astype(int)
    assert set(np.unique(planes)) <= {0, 255}
    assert (planes.sum(0) == 255).all()                     # one class per cell
    # far corners of the window lie outside the outline: occupied
    assert planes[0, 0, 0] == 255
    # the drone's own window cell is free
    assert planes[1, 32, 32] == 255
    v = obs["vec"]
    ep = env.ep
    dx, dy = (np.array([5.0, 3.0]) - ep.pos) / 20.0
    assert v[0] == pytest.approx(dx, abs=1e-6) and v[1] == pytest.approx(dy, abs=1e-6)
    assert v[2] == pytest.approx(len(ep.views["H00"]) / 3.0) and v[3] == 1.0
    assert list(v[4:8]) == [0.0, 0.0, 1.0, 0.0]               # padding slot
    assert v[20] == pytest.approx(0.0)
    assert info["budget"] == 4 * E.oracle_steps(st)


def test_navenv_stop_and_budget_truncation():
    st = one_column(start=(1.5, 1.5))
    env = E.NavEnv(storey=st)
    env.reset(seed=0)
    _o, r, term, trunc, info = env.step(8)
    assert term is True and trunc is False and info["metrics"]["steps"] == 0
    env = E.NavEnv(storey=boxed_storey())
    env.reset(seed=0, options={"budget": 7})
    n, term, trunc = 0, False, False
    while not (term or trunc):
        _o, r, term, trunc, info = env.step(6)
        n += 1
    assert n == 7 and trunc is True and term is False
    assert info["metrics"]["unreachable"] == 1


def test_navenv_procedural_reset_and_steps():
    env = E.NavEnv(levels=("low",), seed_range=(0, 3))
    obs, info = env.reset(seed=11)
    assert env.observation_space.contains(obs)
    assert info["level"] == "low" and 0 <= info["storey_seed"] < 3
    for k in (0, 2, 4, 6, 1):
        obs, r, term, trunc, _ = env.step(k)
        assert env.observation_space.contains(obs)
        assert isinstance(r, float)


def test_selectenv_features_and_padding():
    st = boxed_storey()
    env = E.SelectEnv(storey=st)
    obs, info = env.reset(seed=0)
    assert obs.shape == (16, 8) and obs.dtype == np.float32
    cands = env.cands
    n = len(cands)
    assert 0 < n <= 16
    assert (obs[n:, 7] == 1.0).all() and (obs[n:, :7] == 0.0).all() and (obs[:n, 7] == 0.0).all()
    ep = env.ep
    G = ep.online.grid()
    s = tuple(G.world_to_cell(ep.pos))
    for i in range(min(n, 3)):
        c = cands[i]
        _p, L = G.astar(s, tuple(G.world_to_cell(c["xy"])))
        assert obs[i, 0] == pytest.approx(L / 50.0, abs=1e-5)
        assert obs[i, 1] == pytest.approx(np.hypot(*(c["xy"] - ep.pos)) / 50.0, abs=1e-5)
        assert 0.0 <= obs[i, 2] <= 1.0
        assert obs[i, 3] == pytest.approx(len(ep.views[c["cid"]]) / 3.0)
        assert obs[i, 5] == (0.0 if ep.open[c["cid"]] else 1.0)
        assert obs[i, 6] == pytest.approx(1.0 - ep.steps / ep.budget)
    assert list(obs[:n, 0]) == sorted(obs[:n, 0])
    assert any(c["cid"] == "H01" and c["finished"] for c in cands) or all(c["cid"] == "H00" for c in cands)


def test_selectenv_episode_ends_on_the_boxed_storey():
    env = E.SelectEnv(storey=boxed_storey())
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    n, term, trunc = 0, False, False
    total = 0.0
    while not (term or trunc):
        _o, r, term, trunc, info = env.step(int(rng.integers(16)))
        total += r
        n += 1
        assert n < 500
    m = info["metrics"]
    assert m["unreachable"] == 1
    assert total == pytest.approx(m["reward_total"])

def test_navenv_stop_costs_one_per_reachable_column_without_a_view():
    """Addendum C change 2 (user, 20 Dec 2026 22:00): stopping before every reachable column has a valid view costs
    -1 per reachable column still without a view; unreachable columns cost nothing."""
    env = E.NavEnv(storey=boxed_storey())
    env.reset(seed=0)
    ep = env.ep
    assert ep.reachable["H00"] and not ep.reachable["H01"]
    _o, r, term, trunc, info = env.step(8)
    assert term is True
    assert r == pytest.approx(-1.0)
    env = E.NavEnv(storey=one_column())                 # start 4.15 m from the column: no start view, no pending reward
    env.reset(seed=0)
    assert not env.ep.views["H00"]
    env.ep.views["H00"].append(np.array([3.5, 3.0]))
    _o, r, term, trunc, info = env.step(8)
    assert r == pytest.approx(0.0)

def test_select_candidates_skips_columns_without_candidates(monkeypatch):
    """Fix of 20 Dec 2026 23:20 (twin test: the hybrid ended with 'no_candidates' after 112 steps while 23 reachable
    columns were left): the CAND_COLUMNS slots go to the nearest open columns that still yield a candidate, not to
    the nearest open columns whatever they yield."""
    monkeypatch.setattr(E, "CAND_COLUMNS", 1)
    st = one_column()
    st = _storey(_rect(0, 0, 14, 8), [_sq(3.5, 4.0, 0.5), _sq(10.5, 4.0, 0.5)], start=(9.0, 1.0))
    ep = E.Episode(st, 400)
    los = E._los_many

    def no_sight_of_h01(G, P, cen, own):          # H01 yields no candidate (as after pruned or occluded poses)
        out = los(G, P, cen, own)
        return out & False if np.allclose(cen, [10.5, 4.0]) else out
    monkeypatch.setattr(E, "_los_many", no_sight_of_h01)
    cands = E.select_candidates(ep)                  # start (9, 1) is nearer to H01 than to H00
    assert cands and all(c["cid"] == "H00" for c in cands)

def test_select_candidates_snaps_a_pose_the_online_map_calls_unplannable():
    """Fix of 20 Dec 2026 23:40 (twin test: the hybrid still ended 'no_candidates' after 8 decisions): when the
    drone's own cell is not plan-free on the online map (a scan put an obstacle within 0.30 m of it), the search
    starts from the nearest plan-free cell within 1 m instead of returning no candidates."""
    st = _storey(_rect(0, 0, 14, 8), [_sq(3.5, 4.0, 0.5)], start=(9.0, 4.0))
    ep = E.Episode(st, 400)
    r, c = (int(v) for v in ep.online.grid().world_to_cell(np.array([9.2, 4.0])))
    ep.online.state[r, c] = W.OCC                  # an obstacle 0.2 m from the drone, known to the online map
    ep.online._grid = None                         # the map caches its grid; a scan update resets it the same way
    assert not ep.online.grid().plan_free[tuple(int(v) for v in ep.online.grid().world_to_cell(ep.pos))]
    assert E.select_candidates(ep)

def test_go_to_escapes_a_cell_the_online_map_calls_unplannable():
    """Fix of 20 Dec 2026 23:50 (twin test: hybrid_s0_v3 made 564 decisions but only 135 steps; every go_to from an
    unplannable drone cell returned 'blocked' at once): go_to first steps towards the nearest plan-free cell (each
    step still checked on the true map), then plans as before."""
    st = _storey(_rect(0, 0, 14, 8), [_sq(3.5, 4.0, 0.5)], start=(9.0, 4.0))
    ep = E.Episode(st, 400)
    r, c = (int(v) for v in ep.online.grid().world_to_cell(np.array([9.2, 4.0])))
    ep.online.state[r, c] = W.OCC                  # a floater-like hit 0.2 m from the drone on the online map only
    ep.online._grid = None
    out = E.go_to(ep, np.array([9.0, 1.5]))
    assert out["status"] == "reached"
    assert out["refused"] == 0

def test_go_to_never_repeats_a_heading_refused_at_that_pose(monkeypatch):
    """Fix of 21 Dec 2026 00:20 (twin test: greedy had 550 of 566 refused steps on a heading already refused at that
    pose, from manoeuvre sequences whose later steps ignored refusals known at their poses): an obstacle that the
    collision map holds and the scan does not see (as twin floaters between the scan and the reference map) must not
    make go_to repeat a refused step."""
    st = _storey(_rect(0, 0, 10, 6), [_sq(8.5, 5.0, 0.5)], start=(2.0, 2.0))
    ep = E.Episode(st, 600)
    seen = ep.true
    x0, y0 = (int(v) for v in seen.world_to_cell(np.array([5.0, 0.0])))
    x1, y1 = (int(v) for v in seen.world_to_cell(np.array([5.0, 4.5])))
    occ = seen.occ.copy()
    lo_r, hi_r = sorted((x0, x1))
    lo_c, hi_c = sorted((y0, y1))
    occ[lo_r:hi_r + 1, lo_c:hi_c + 1] = True      # a wall at x = 5 m from y = 0 to 4.5 m, invisible to the scan
    ep.true = W.grid_from_mask(seen, occ)
    real_scan = W.scan
    monkeypatch.setattr(W, "scan", lambda grid, pos, *a, **k: real_scan(seen, pos, *a, **k))
    repeats = []
    inner = ep.step_move

    def step_move(k):
        before = int(k) in ep.refused_here()
        parts = inner(k)
        if parts["refused_step"] and before:
            repeats.append(int(k))
        return parts
    ep.step_move = step_move
    for _ in range(6):
        E.go_to(ep, np.array([8.0, 2.0]), max_moves=150)
        if ep.done:
            break
    assert repeats == []

# ---------------------------------------------------------------- addendum C change 3 (21 Dec 2026): shaped e2e
def far_column():
    """Outline 14 x 6 m, one 0.5 m column at (10, 3); start (3, 3) is 7 m from it, so no step there makes a view."""
    return _storey(_rect(0, 0, 14, 6), [_sq(10.0, 3.0, 0.5)], start=(3.0, 3.0))


def test_navenv_shaping_rewards_progress_towards_the_nearest_viewpoint():
    """Potential-based shaping, potential -shaping x geodesic metres to the nearest viewpoint still worth a view:
    a step towards the column earns about shaping x 0.25 more than the step cost, a step away about as much less."""
    rewards = {}
    for lam in (0.0, 0.1):
        for k in (0, 4):                                 # east (towards the column at x = 5) and west
            env = E.NavEnv(storey=far_column(), shaping=lam)
            env.reset()
            _o, r, _t, _tr, info = env.step(k)
            assert info["moved"]
            rewards[(lam, k)] = r
    assert rewards[(0.0, 0)] == pytest.approx(E.R_STEP) and rewards[(0.0, 4)] == pytest.approx(E.R_STEP)
    assert rewards[(0.1, 0)] == pytest.approx(E.R_STEP + 0.1 * 0.25, abs=0.006)
    assert rewards[(0.1, 4)] == pytest.approx(E.R_STEP - 0.1 * 0.25, abs=0.006)


def test_navenv_shaping_keeps_the_episode_reward_total_unshaped():
    env = E.NavEnv(storey=far_column(), shaping=0.1)
    env.reset()
    env.step(0)
    assert env.ep.reward_total == pytest.approx(E.R_STEP)


def test_navenv_shaping_targets_further_views_once_every_column_has_one():
    """With every reachable column viewed once, the potential points to viewpoints that satisfy the separation rule
    against the earlier views, so standing on the first view's pose does not hold the shaped optimum."""
    env = E.NavEnv(storey=one_column(start=(1.5, 3.0)), shaping=0.1)
    env.reset()
    ep = env.ep
    ep.views["H00"].append(np.array([3.0, 3.0]))
    ep.pos = np.array([3.0, 3.0])
    assert env.potential() < -0.05                        # the nearest further viewpoint is at least 0.5 m away


def test_navenv_heading_flags_mark_headings_blocked_on_the_online_map():
    env = E.NavEnv(storey=one_column(start=(0.45, 3.0)), heading_flags=True)
    obs, _info = env.reset()
    assert env.observation_space["vec"].shape == (E.VEC_DIM + E.N_HEADINGS,)
    flags = obs["vec"][E.VEC_DIM:]
    assert flags[4] == 0.0                                # west: the outline wall is 0.45 m away
    assert flags[0] == 1.0                                # east: open floor


def test_navenv_default_observation_is_unchanged():
    env = E.NavEnv(storey=one_column())
    obs, _info = env.reset()
    assert obs["vec"].shape == (E.VEC_DIM,)


# ---------------------------------------------------------------- addendum C change 3, second arm (e2e_mask)
MASK_KW = dict(shaping=0.1, heading_flags=True, stop_action=False, refused_penalty=-0.05, shaping_count_m=8.0,
               shaping_gamma=0.995, shaping_on_end=True, extra_channels=True, time_feature=True)


def test_navenv_without_stop_has_eight_actions_and_truncates_at_the_budget():
    env = E.NavEnv(storey=far_column(), stop_action=False)
    env.reset(options={"budget": 3})
    assert env.action_space.n == E.N_HEADINGS
    out = [env.step(0) for _ in range(3)]
    assert out[-1][3] is True and out[-1][2] is False          # truncated, not terminated


def test_navenv_refused_penalty_override_changes_only_the_learner_reward():
    env = E.NavEnv(storey=one_column(start=(0.45, 3.0)), refused_penalty=-0.05)
    env.reset()
    _o, r, _t, _tr, info = env.step(4)                         # west into the outline wall
    assert info["refused"]
    assert r == pytest.approx(E.R_STEP - 0.05) or r == pytest.approx(-0.05)
    assert env.ep.reward_total == pytest.approx(E.R_REFUSED) or env.ep.reward_total == pytest.approx(
        E.R_REFUSED + E.R_STEP)


def test_navenv_potential_counts_columns_without_a_view():
    env = E.NavEnv(storey=far_column(), shaping=0.1, shaping_count_m=8.0)
    env.reset()
    m = env._pot.metres()
    assert env.potential() == pytest.approx(-0.1 * (m + 8.0 * 1))


def test_navenv_shaping_gamma_discounts_the_next_potential():
    env = E.NavEnv(storey=far_column(), shaping=0.1, shaping_gamma=0.9)
    env.reset()
    phi0 = env.potential()
    _o, r, _t, _tr, _i = env.step(0)
    phi1 = env.potential()
    assert r == pytest.approx(E.R_STEP + 0.9 * phi1 - phi0)


def test_navenv_extra_channels_show_unviewed_column_rings_and_the_trail():
    env = E.NavEnv(storey=far_column(), extra_channels=True)
    obs, _ = env.reset()
    assert obs["map"].shape == (5, E.MAP_CELLS, E.MAP_CELLS)
    ring, trail = obs["map"][3], obs["map"][4]
    # column (10, 3) is 7 m east of the drone at (3, 3): window x from -5 to 11 m; ring cells 1-4 m from it
    row = E.MAP_CELLS // 2
    col_at = lambda x: int((x - (3.0 - 8.0)) / E.MAP_RES)
    assert ring[row, col_at(7.5)] == 255 and ring[row, col_at(4.5)] == 0 and ring[row, col_at(9.9)] == 0
    obs, *_ = env.step(0)
    assert obs["map"][4].sum() > 0


def test_navenv_time_feature_is_the_share_of_budget_left():
    env = E.NavEnv(storey=far_column(), heading_flags=True, time_feature=True)
    obs, _ = env.reset(options={"budget": 10})
    assert obs["vec"].shape == (E.VEC_DIM + E.N_HEADINGS + 1,)
    assert obs["vec"][-1] == pytest.approx(1.0)
    obs, *_ = env.step(0)
    assert obs["vec"][-1] == pytest.approx(0.9)


def test_go_to_escape_never_revisits_a_pose(monkeypatch):
    """Review of 21 Dec 2026 01:30: with an online plan-free band narrower than a step (scan-only obstacles, as twin
    floaters), the escape stepped over the band and back, 8 moves over 2 poses per call, and greedy spent its whole
    budget so. Escape steps now land in a plan-free cell when one is a step away, else strictly approach one fixed
    plan-free cell, so a call never revisits a pose."""
    st = _storey(_rect(0, 0, 10, 6), [_sq(8.5, 3.0, 0.5)], start=(2.0, 3.03))
    true = W.true_grid(st)
    occ = true.occ.copy()
    r0, c0 = (int(v) for v in true.world_to_cell(np.array([2.0, 3.03])))
    for dc in (-3, 5):
        occ[r0 - 15:r0 + 16, c0 + dc] = True
    seen_grid = W.grid_from_mask(true, occ)
    real_scan = W.scan
    monkeypatch.setattr(W, "scan", lambda grid, pos, *a, **k: real_scan(seen_grid, pos, *a, **k))
    ep = E.Episode(st, 400)
    for _ in range(4):
        n0 = len(ep.trail)
        E.go_to(ep, np.array([8.0, 3.0]), max_moves=40)
        poses = [tuple(np.round(p, 3)) for p in ep.trail[n0 - 1:]]
        assert len(set(poses)) == len(poses), poses
        if ep.done:
            break


def _brute_manoeuvre(field, G, pos, goal, excluded, depth):
    """Reference for _Field.manoeuvre: every heading sequence up to depth, each step free with a finite value; the
    lowest level with an end below pos's value, best (value, distance to goal)."""
    d_now = field.value_at(G, pos)
    home = (round(float(pos[0]) / E.MANOEUVRE_KEY_M), round(float(pos[1]) / E.MANOEUVRE_KEY_M))
    level = [(np.asarray(pos, float), [])]
    for lvl in range(depth):
        nxt, best = [], None
        for p, seq in level:
            for k in range(E.N_HEADINGS):
                if lvl == 0 and k in excluded:
                    continue
                q = p + E.STEP_M * E.HEADINGS[k]
                if (round(float(q[0]) / E.MANOEUVRE_KEY_M), round(float(q[1]) / E.MANOEUVRE_KEY_M)) == home:
                    continue                      # back at the start, where the excluded headings stay refused
                v = field.value_at(G, q)
                if not np.isfinite(v) or not E.segment_free(G, p, q):
                    continue
                if v < d_now - 1e-9:
                    cand = (round(v, 9), round(float(np.hypot(*(q - goal))), 9))
                    best = cand if best is None or cand < best else best
                nxt.append((q, seq + [k]))
        if best is not None:
            return best
        level = nxt
    return None


def test_manoeuvre_finds_what_a_full_search_finds_in_narrow_passages(monkeypatch):
    """Review of 21 Dec 2026 01:30 (pre-existing): a pose was marked seen before its move was checked, so a pose
    first generated from a blocked parent was lost for its free parents. Compared with a full search to depth 3 on
    narrow-passage masks."""
    monkeypatch.setattr(E, "MANOEUVRE_DEPTH", 3)
    st = _storey(_rect(0, 0, 6, 6), [_sq(5.0, 5.0, 0.3)], start=(1.0, 1.0))
    tmpl = W.true_grid(st)
    rng = np.random.default_rng(0)
    R, C = tmpl.shape
    misses = 0
    for _trial in range(300):
        occ = np.zeros((R, C), bool)
        occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
        for _ in range(int(rng.integers(20, 45))):
            r, c = int(rng.integers(1, R - 1)), int(rng.integers(1, C - 1))
            occ[r, c] = True
        G = W.grid_from_mask(tmpl, occ)
        free = np.argwhere(G.plan_free)
        if len(free) < 2:
            continue
        a, b = free[int(rng.integers(len(free)))], free[int(rng.integers(len(free)))]
        pos = np.array([tmpl.origin[0] + (a[1] + 0.5) * tmpl.res, tmpl.origin[1] + (a[0] + 0.5) * tmpl.res])
        goal = np.array([tmpl.origin[0] + (b[1] + 0.5) * tmpl.res, tmpl.origin[1] + (b[0] + 0.5) * tmpl.res])
        field = E._Field.build(G, pos, goal)
        if field is None:
            continue
        excl = {k for k in range(E.N_HEADINGS)
                if field.value_at(G, pos + E.STEP_M * E.HEADINGS[k]) < field.value_at(G, pos) - 1e-9}
        ref = _brute_manoeuvre(field, G, pos, goal, excl, 3)
        got = field.manoeuvre(G, pos, goal, excl)
        if ref is not None and got is None:
            misses += 1
    assert misses == 0


def test_navenv_fine_channels_add_a_0_1_m_window_of_the_online_map():
    """Change 3f (21 Dec 2026): three extra planes, occupied / free / unknown of a 64 x 64 window at 0.1 m (6.4 m)
    centred on the drone, after the coarse planes and the ring and trail planes."""
    env = E.NavEnv(storey=one_column(start=(0.45, 3.0)), extra_channels=True, fine_channels=True)
    obs, _ = env.reset()
    assert obs["map"].shape == (8, E.MAP_CELLS, E.MAP_CELLS)
    occ = obs["map"][5]
    row = E.MAP_CELLS // 2
    # the outline wall at x = 0 is 0.45 m west of the drone: fine column 32 - 4.5 = 27.5; cells west of it occupied
    assert occ[row, :26].min() == 255 and occ[row, 30:40].max() == 0
    coarse = E.NavEnv(storey=one_column(start=(0.45, 3.0)), extra_channels=True)
    assert coarse.reset()[0]["map"].shape == (5, E.MAP_CELLS, E.MAP_CELLS)


def test_episode_scan_fn_default_is_unchanged(monkeypatch):
    """Isaac plan (2026-12-21) Task 2: Episode(..., scan_fn=None) is the old Episode; a scan_fn(xy) -> ranges replaces
    W.scan for that episode only (start pose and every move), and _start passes options["episode_kwargs"] on."""
    st = W.make_storey(2, "mid")
    walk = np.random.default_rng(5).integers(8, size=60)

    def fly(**kw):
        ep = E.Episode(st, budget_steps=60, **kw)
        for k in walk:
            ep.step_move(int(k))
        return ep

    a, b = fly(), fly(scan_fn=None)
    assert a.metrics() == b.metrics() and np.array_equal(a.online.state, b.online.state)
    assert np.array_equal(np.asarray(a.trail), np.asarray(b.trail)) and a.view_log == b.view_log
    calls = []

    def blind(xy):
        calls.append(np.asarray(xy, float).copy())
        return np.full(W.N_BEAMS, W.MAX_RANGE)

    c = fly(scan_fn=blind)
    assert c.moves > 10 and len(calls) == 1 + c.moves                 # the start pose, then every move
    assert np.array_equal(np.asarray(calls), np.asarray(c.trail))
    assert not ((c.online.state == W.OCC) & ~E._prior(st, c.true)).any()   # the blind sensor's map saw nothing
    assert (a.online.state == W.OCC).sum() > (c.online.state == W.OCC).sum()
    assert np.array_equal(np.asarray(c.trail), np.asarray(a.trail))   # motion is checked on the true grid only
    seen = []

    def counting(true, xy, n_beams=W.N_BEAMS, max_range=W.MAX_RANGE):
        seen.append(1)
        return np.full(n_beams, max_range)

    monkeypatch.setattr(E.W, "scan", counting)
    d = fly()
    assert len(seen) == 1 + d.moves                 # without scan_fn, W.scan is looked up at call time (twin tests)
    fly(scan_fn=blind)
    assert len(seen) == 1 + d.moves                 # with a scan_fn, W.scan is not called
    calls.clear()
    env = E.NavEnv(storey=st)
    env.reset(options={"storey": st, "budget": 5, "episode_kwargs": {"scan_fn": blind}})
    assert len(calls) == 1 and len(seen) == 1 + d.moves and env.ep.scan_fn is blind
    env.reset(options={"storey": st, "budget": 5})
    assert env.ep.scan_fn is None and len(seen) == 2 + d.moves
