"""Tests of dr_isaac.py (plan docs/superpowers/plans/2026-12-21-drone-isaac-test.md, Task 1: Isaac storey export;
Task 2: mesh-ray sensor and Isaac episodes; Task 3: navigation batch, scoring and the pass rule).

The storey tests read the base scene package and the base dataset gercekci-v2 (through frame_ref only); the stage
test points paths.ISX_OUT at pytest's tmp_path and builds empty stage folders there. The Task 2 toy storey is a
hand-built IsaacStorey (raycast.SceneMeshes.from_groups) that flies in under a second. The Task 3 tests fly toy
storeys in place of the selection (select_storeys and load_storey patched) and write only under tmp_path.
"""
import collections
import dataclasses
import functools
import json
import os
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dr_isaac as I  # noqa: E402
import dr_world as W  # noqa: E402

CARRYOVER = [("c029_d03", 4), ("c052_d02", 4), ("c052_d09", 4)]     # Task 0: formwork_deck draws with M3 stages


@functools.lru_cache(maxsize=1)
def _first():
    key, st = I.select_storeys(1, 0)[0]
    return I.load_storey(key, st)


# ------------------------------------------------------------------------------------------------ storey-draws
def test_formwork_deck_storeys_counts():
    fd = I.formwork_deck_storeys()
    assert len(fd) == 160 and fd == sorted(fd) and len({d for d, _ in fd}) == 160
    assert dict(collections.Counter(st for _, st in fd)) == {2: 10, 3: 30, 4: 50, 5: 70}
    assert set(CARRYOVER) <= set(fd)


def test_select_storeys_is_stratified_and_fixed():
    a, b = I.select_storeys(40, 0), I.select_storeys(40, 0)
    assert a == b and len(set(a)) == 40
    assert set(a) <= set(I.formwork_deck_storeys())
    assert dict(collections.Counter(st for _, st in a)) == {2: 10, 3: 10, 4: 10, 5: 10}
    assert a[:3] == CARRYOVER                                   # ruling: storey 4 always holds the carryover draws
    assert [st for _, st in a[3:6]] == [2, 3, 5]                 # ruling: render subset = first 6 in select order
    assert I.select_storeys(6, 0) == a[:6] and I.select_storeys(1, 0) == a[:1]
    c = I.select_storeys(40, 1)
    assert c != a and c[:3] == CARRYOVER
    assert dict(collections.Counter(st for _, st in c)) == {2: 10, 3: 10, 4: 10, 5: 10}


def _fake_stages(root, dataset, m5_keys, carry_keys, partial=()):
    for key in m5_keys:
        d = os.path.join(root, "m5", "stages", dataset, key)
        os.makedirs(d)
        open(os.path.join(d, "build.json"), "xb").close()
    for key in carry_keys:
        for flavour in ("flat", "inset"):
            if key in partial and flavour == "inset":
                continue
            d = os.path.join(root, "m3", "carryover", "stages", dataset, key, flavour)
            os.makedirs(d)
            open(os.path.join(d, "manifest.json"), "xb").close()


def test_select_storeys_requires_stages(monkeypatch, tmp_path):
    a = I.select_storeys(40, 0)
    draws = [d for d, _ in I.formwork_deck_storeys()]
    carry = [d for d, _ in CARRYOVER]
    victim = a[5][0]                                             # a drawn pick (storey 5), not a carryover draw
    for name, m5, partial, named in (("m5_missing", [d for d in draws if d != victim], (), victim),
                                     ("carry_m5_missing", [d for d in draws if d != carry[1]], (), carry[1]),
                                     ("carry_partial", draws, (carry[2],), carry[2])):
        root = str(tmp_path / name).replace("\\", "/")
        _fake_stages(root, "gercekci-v2", m5, carry, partial)
        monkeypatch.setattr(I.paths, "ISX_OUT", root)
        with pytest.raises(ValueError, match=named):
            I.select_storeys(40, 0)
    root = str(tmp_path / "complete").replace("\\", "/")
    _fake_stages(root, "gercekci-v2", draws, carry)
    monkeypatch.setattr(I.paths, "ISX_OUT", root)
    assert I.select_storeys(40, 0) == a
    with pytest.raises(ValueError, match="c029_d03"):
        I.require_stages("c029_d03", carryover=True, dataset="nosuch-dataset")


def test_select_storeys_pins_the_task0_carryover_draws(monkeypatch, tmp_path):
    """Review of Task 1: the forced draws are the pinned Task 0 list; an extra formwork_deck draw with carryover
    stages on disk, or a pinned draw without them, is refused naming the draw, so the 40 never shift silently."""
    a = I.select_storeys(40, 0)
    draws = [d for d, _ in I.formwork_deck_storeys()]
    carry = [d for d, _ in CARRYOVER]
    assert list(I.CARRYOVER_PICKS) == CARRYOVER
    extra = a[3][0]                                              # the storey-2 drawn pick, given carryover stages
    root = str(tmp_path / "extra").replace("\\", "/")
    _fake_stages(root, "gercekci-v2", draws, carry + [extra])
    monkeypatch.setattr(I.paths, "ISX_OUT", root)
    with pytest.raises(ValueError, match=extra):
        I.select_storeys(40, 0)
    root = str(tmp_path / "missing").replace("\\", "/")
    _fake_stages(root, "gercekci-v2", draws, carry[:2])
    monkeypatch.setattr(I.paths, "ISX_OUT", root)
    with pytest.raises(ValueError, match=carry[2]):
        I.select_storeys(40, 0)
    with pytest.raises(ValueError, match=carry[2]):
        I.require_stages(carry[2], carryover=True)               # M5 stages present, carryover stages absent
    assert I.require_stages(carry[0], carryover=True)["carryover"]


# ------------------------------------------------------------------------------------------------ storey export
def test_slice_keeps_prisms_that_cross_the_flight_plane():
    def box(i, role, z0, z1, storey=4):
        return SimpleNamespace(id=i, role=role, storey=storey, cx=1.0 + i, cy=2.0, ux=1.0, uy=0.0, a=0.3, b=0.1,
                               z0=z0, z1=z1)
    boxes = [box(0, "stair", 9.6, 11.2), box(1, "stair", 11.2, 11.25), box(2, "beam", 12.0, 12.6),
             box(3, "other", 9.6, 10.4), box(4, "column", 9.6, 12.0), box(5, "other", 9.6, 11.1),
             box(6, "other", 11.1, 12.0), box(7, "wall", 6.6, 9.6, storey=3)]
    kept = I.slice_prisms(boxes, 11.1)
    assert [b.id for b in kept] == [0, 4]
    P = I.prism_corners(boxes[0])
    assert P.shape == (4, 2)
    assert np.allclose(P.min(0), [0.7, 1.9]) and np.allclose(P.max(0), [1.3, 2.1])


def test_load_storey_formwork_deck_has_columns_props_and_a_free_start():
    key, st = I.select_storeys(1, 0)[0]
    s = I.load_storey(key, st)
    assert len(s.storey.columns) == 55 and set(s.truth.values()) == {"formwork"}
    assert 0.30 <= float(s.true.plan_free.mean()) <= 0.45          # survey: 0.37 with props
    r, c = s.true.world_to_cell(s.storey.start)
    assert s.true.plan_free[r, c]
    # brief: == 31 (survey). The rule "longest obb side > 1.0 m" gives 29, the survey's range 1.25-4.95 m; two
    # columns are exactly 1.0 x 0.3 m, so 31 columns are at least 1.0 m long (task-1 report, concern 1).
    long_side = {c: float(np.max(np.hypot(*(np.roll(b, -1, axis=0) - b).T)))
                 for c, b in zip(s.storey.column_ids, s.storey.meta["bim_columns"])}
    assert sum(s.pier.values()) == 29 and all(s.pier[c] == (long_side[c] > 1.0 + 1e-9) for c in s.pier)
    assert min(long_side[c] for c in s.pier if s.pier[c]) == pytest.approx(1.25)
    assert max(long_side.values()) == pytest.approx(4.95)
    assert sum(v >= 1.0 - 1e-9 for v in long_side.values()) == 31
    assert (s.draw, s.storey_index, s.key) == (key, st, f"{key}_s{st}")
    assert s.floor_top == pytest.approx(9.6) and s.storey.level == "isaac"
    assert list(s.truth) == list(s.storey.column_ids) == list(s.pier)
    assert s.storey.meta["n_props"] > 300                          # the 1.2 m shoring grid
    assert s.true.res == pytest.approx(0.10) and s.true.radius == pytest.approx(0.25)
    assert s.true.thr == pytest.approx(0.30)
    assert W.true_grid(s.storey) is s.true                          # the planar code sees the same true grid
    assert W._in_largest_component(s.true, s.storey.start)


def test_load_storey_columns_are_their_collision_prisms_and_viewable():
    import shapely
    import dr_env as E
    s = _first()
    bim = s.storey.meta["bim_columns"]
    assert len(bim) == 55
    for col, b in zip(s.storey.columns, bim):
        assert shapely.Polygon(col).buffer(1e-9).contains(shapely.Polygon(b))   # formwork prism holds the column
        assert np.allclose(W.column_centre(col), W.column_centre(b), atol=1e-9)
    reach = E.reachable_views(s.true, s.storey)
    assert sum(reach.values()) >= 0.5 * len(reach)


def test_load_storey_holes_are_not_obstacles():
    import shapely
    import collision
    s = _first()
    world = collision.build_world(I.PACKAGE, s.scene_draw, "browser")
    slabs = world.floor_slabs(s.storey_index)
    outer, holes = max(slabs, key=lambda sl: shapely.Polygon(sl[0]).area)
    assert np.allclose(np.asarray(outer, float), s.storey.outline)
    assert len(holes) == 8
    solids = shapely.union_all([shapely.Polygon(p) for p in list(s.storey.columns) + list(s.storey.obstacles)])
    edge = shapely.Polygon(outer).exterior
    g = s.true
    checked = 0
    for h in sorted(holes, key=lambda h: -shapely.Polygon(h).area):
        H = shapely.Polygon(h)
        x0, y0, x1, y1 = H.bounds
        rc = g.world_to_cell(np.array([[x0, y0], [x1, y1]]))
        R, C = np.meshgrid(np.arange(rc[0, 0], rc[1, 0] + 1), np.arange(rc[0, 1], rc[1, 1] + 1), indexing="ij")
        X0 = g.origin[0] + C.ravel() * g.res
        Y0 = g.origin[1] + R.ravel() * g.res
        cells = shapely.box(X0, Y0, X0 + g.res, Y0 + g.res)
        far = (shapely.within(cells, H) & (shapely.distance(cells, solids) >= 0.5)
               & (shapely.distance(cells, edge) >= 0.5))
        if far.any():
            rr, cc = R.ravel()[far], C.ravel()[far]
            assert not g.occ[rr, cc].any() and g.plan_free[rr, cc].all()
            checked += int(far.sum())
    assert checked > 0


# ------------------------------------------------------------------------------------------------ Task 2: sensor
def _box(x0, y0, z0, x1, y1, z1) -> np.ndarray:
    """(12, 3, 3) triangles of an axis-aligned box."""
    v = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
    tris = []
    for a, b, c, d in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)):
        tris += [[v[a], v[b], v[c]], [v[a], v[c], v[d]]]
    return np.array(tris)


def _toy_storey() -> "I.IsaacStorey":
    """U-shaped 10 x 10 m outline with a notch from the top (x 4-6, y 6-10, the outline gap), floor top 3.0 m (flight
    plane 4.5 m), a 0.4 m column box K0 at (8, 2) from the floor to 6 m, and a floor plate drawn at 3.0 m with a
    2 x 2 m hole (x 1-3, y 2-4) whose rim faces end at the floor. Start (2, 8) in the left arm."""
    import labels
    import raycast
    ft = 3.0
    outline = np.array([[0, 0], [10, 0], [10, 10], [6, 10], [6, 6], [4, 6], [4, 10], [0, 10]], float)
    plate = np.array([[[0, 0, ft], [10, 0, ft], [10, 10, ft]], [[0, 0, ft], [10, 10, ft], [0, 10, ft]]], float)
    groups = [(7, labels.CODE["column"], _box(7.8, 1.8, ft, 8.2, 2.2, ft + 3.0)),
              (8, labels.CODE["slab"], np.concatenate([plate, _box(1.0, 2.0, ft - 0.3, 3.0, 4.0, ft)]))]
    meshes = raycast.SceneMeshes.from_groups(groups, [], [], 0.0)
    col = np.array([[7.8, 1.8], [8.2, 1.8], [8.2, 2.2], [7.8, 2.2]], float)
    st = W.Storey(outline=outline, columns=[col], column_ids=["K0"], obstacles=[], start=np.array([2.0, 8.0]),
                  level=I.LEVEL, seed=0, meta={"floor_top": ft})
    return I.IsaacStorey(key="toy_s1", draw="toy", storey_index=1, floor_top=ft, storey=st, true=W.true_grid(st),
                         meshes=meshes, truth={"K0": "formwork"}, pier={"K0": False})


def _cells_near(g, geom, lo: float, hi: float, k: int) -> np.ndarray:
    """k plan-free cell centres of grid g, evenly spaced in row-major order, lo to hi metres from a shapely geometry."""
    import shapely
    P = g.cell_to_world(np.argwhere(g.plan_free))
    d = shapely.distance(geom, shapely.points(P))
    idx = np.flatnonzero((d >= lo) & (d <= hi))
    return P[idx[np.linspace(0, len(idx) - 1, k).astype(int)]] if len(idx) else np.zeros((0, 2))


def test_mesh_scan_never_nearer_than_the_grid_at_the_start():
    """User decision 21 Dec 2026 ("Onerin ok"): the sensor stays rays on Isaac Sim's own triangles; the old
    criterion (>= 0.8 of beams within 0.2 m of the grid, measured 0.597) is replaced by: no beam at the start sees
    an obstacle more than 0.2 m nearer than the grid. The agreement share is a reported finding, not a check."""
    s = _first()                                                # = I.load_storey(*I.select_storeys(1, 0)[0])
    m, g = I.mesh_scan(s, s.storey.start), W.scan(s.true, s.storey.start)
    assert m.shape == g.shape == (360,)
    assert int(np.sum(m < g - I.SCAN_TOL_M)) == 0


def test_mesh_scan_hole_is_not_a_hit_outline_is():
    """Review Focus: a ray through a floor hole or an outline gap. The range is the nearest of the drawn triangles at
    the flight plane, the beam's first contact with the outline and 6 m; a hole is no hit."""
    import shapely
    import collision
    import raycast
    toy = _toy_storey()
    # (2, 8): east leaves the outline at the notch (x = 4) although it re-enters at x = 6; north and west meet the
    # outline at 2 m; south crosses the hole (y 2-4) and meets nothing within 6 m. (6.5, 2): east meets K0 at x = 7.8.
    for xy, want in (((2.0, 8.0), [2.0, 2.0, 2.0, 6.0]), ((6.5, 2.0), [1.3, 6.0, 6.0, 2.0])):
        m = I.mesh_scan(toy, xy, n_beams=4)
        assert np.allclose(m, want, atol=1e-9)
        assert np.allclose(W.scan(toy.true, xy, n_beams=4), want, atol=I.SCAN_TOL_M)   # 0.1 m cells agree
        full = I.mesh_scan(toy, xy)
        assert full.shape == (360,) and np.allclose(full[::90], want, atol=1e-9)  # dr_world's beam order
    assert np.array_equal(I.mesh_scan(toy, (5.0, 8.0), n_beams=4), np.zeros(4))   # a pose in the gap is outside
    assert np.allclose(I.mesh_scan(toy, (2.0, 8.0), n_beams=4, max_range=1.5), 1.5)

    s = _first()
    z = s.floor_top + I.FLIGHT_H_M
    ang = W.beam_angles(360)
    D = np.stack([np.cos(ang), np.sin(ang)], 1)
    area = shapely.Polygon(s.storey.outline)
    edge = area.exterior
    world = collision.build_world(I.PACKAGE, s.scene_draw, "browser")
    _outer, holes = max(world.floor_slabs(s.storey_index), key=lambda sl: shapely.Polygon(sl[0]).area)
    poses = [_cells_near(s.true, edge, 0.4, 1.5, 8)]
    poses += [_cells_near(s.true, shapely.Polygon(h), 0.5, 2.0, 2) for h in holes]
    over_hole = outline_hits = gaps = 0
    for xy in np.concatenate(poses):
        m = I.mesh_scan(s, xy)
        raw = np.array([raycast.first_hit(s.meshes, (xy[0], xy[1], z), (d[0], d[1], 0.0), t_max=6.0)[0] for d in D])
        out = np.array([shapely.Point(xy).distance(shapely.LineString([xy, xy + 50.0 * d]).intersection(edge))
                        for d in D])
        assert np.allclose(m, np.minimum(np.minimum(raw, out), 6.0), atol=1e-6)      # the whole rule, every beam
        for k, d in enumerate(D):
            if out[k] < min(raw[k], 6.0) - 1e-6:
                outline_hits += 1
                beyond = shapely.LineString([xy + (out[k] + 1e-3) * d, xy + 6.0 * d])
                gaps += bool(beyond.intersection(area).length > 0.05)    # the beam would re-enter the outline
            seg = shapely.LineString([xy, xy + 6.0 * d])
            for h in holes:
                cross = seg.intersection(shapely.Polygon(h))
                if cross.length > 0.05:
                    t_far = float(np.max(np.hypot(*(shapely.get_coordinates(cross) - xy).T)))
                    if t_far < 6.0 - 1e-6 and min(raw[k], out[k]) > t_far + 1e-6:   # far rim within range
                        assert m[k] > t_far                              # the beam flies over the whole hole
                        over_hole += 1
    assert over_hole >= 100 and outline_hits >= 100 and gaps >= 10     # measured: 1,593, 2,359 and 540 beams (24 poses)


# ------------------------------------------------------------------------------------------------ Task 2: episodes
class _Model:
    """stable-baselines3 stand-in: predict(obs, deterministic) -> (action, None); records the deterministic flags."""

    def __init__(self, act):
        self.act, self.flags = act, []

    def predict(self, obs, deterministic=True):
        self.flags.append(bool(deterministic))
        return np.array([self.act(obs, deterministic)]), None


def test_greedy_flies_an_isaac_storey_without_refused_steps():
    import json
    import dr_env as E
    s = _first()
    r = I.run_episode(s, "greedy")
    assert r["refused"] == 0 and r["columns_viewed"] > 0 and r["views"]
    assert (r["policy"], r["key"], r["draw"], r["storey"], r["level"]) == ("greedy", s.key, s.draw,
                                                                            s.storey_index, "isaac")
    assert r["budget"] == E.BUDGET_FACTOR * E.oracle_steps(s.storey) and r["sample_seed"] is None
    assert r["views"] == [{"column": c, "x": x, "y": y, "step": k} for c, x, y, k in r["view_log"]]
    assert len({v["column"] for v in r["views"]}) == r["columns_viewed"]
    assert {(v["x"], v["y"]) for v in r["views"]} <= {tuple(p) for p in r["path"]}
    assert r["path"][0] == [float(v) for v in s.storey.start] and len(r["path"]) == r["moves"] + 1
    assert r["scans"] == r["moves"] + 1 and r["scan_beams"] == 360 * r["scans"]
    assert 0.0 <= r["scan_grid_disagreement"] <= 1.0
    assert r["scan_grid_disagreement"] == pytest.approx(r["scan_seen_not_collidable"]
                                                        + r["scan_collidable_not_seen"])
    assert json.loads(json.dumps(r)) == r                       # plain Python types only


def test_every_runner_flies_the_mesh_sensor(monkeypatch):
    """run_episode gives every policy the mesh sensor (Episode scan_fn through dr_policies' episode_kwargs hook) and
    seeds sampled actions with sample_seed."""
    import torch
    toy = _toy_storey()
    seen = []
    real = I.mesh_scan

    def counting(s, xy, n_beams=W.N_BEAMS, max_range=W.MAX_RANGE):
        seen.append(s)
        return real(s, xy, n_beams, max_range)

    monkeypatch.setattr(I, "mesh_scan", counting)
    runs = {"oracle": I.run_episode(toy, "oracle"), "greedy": I.run_episode(toy, "greedy"),
            "hybrid": I.run_episode(toy, "hybrid", _Model(lambda o, d: 0)),
            "e2e_mask_long": I.run_episode(toy, "e2e_mask_long", _Model(lambda o, d: 0), budget=30)}
    total = 0
    for name, r in runs.items():
        assert r["policy"] == name and r["scans"] == r["moves"] + 1 >= 1, name
        total += r["scans"]
    assert len(seen) == total and all(s is toy for s in seen)
    assert runs["oracle"]["columns_viewed"] == runs["greedy"]["columns_viewed"] == 1
    assert runs["e2e_mask_long"]["budget"] == 30 and runs["e2e_mask_long"]["sample_seed"] is None

    def sample(obs, deterministic):
        return 0 if deterministic else int(torch.randint(0, 8, (1,)))

    a = I.run_episode(toy, "e2e_mask_long", _Model(sample), deterministic=False, sample_seed=11, budget=30)
    b = I.run_episode(toy, "e2e_mask_long", _Model(sample), deterministic=False, sample_seed=11, budget=30)
    c = I.run_episode(toy, "e2e_mask_long", _Model(sample), deterministic=False, sample_seed=12, budget=30)
    assert a["path"] == b["path"] and a["path"] != c["path"]
    assert (a["sample_seed"], a["deterministic"], c["sample_seed"]) == (11, False, 12)
    with pytest.raises(ValueError, match="sample_seed"):
        I.run_episode(toy, "e2e_mask_long", _Model(sample), deterministic=False)
    with pytest.raises(ValueError, match="needs a model"):
        I.run_episode(toy, "hybrid")


# ------------------------------------------------------------------------------------------------ Task 3: refusals
def _hidden_prism_toy() -> "I.IsaacStorey":
    """The toy storey with a 0.4 m obstacle prism east of the start (x 3.0-3.4, y 7.8-8.2) in the true grid and no
    triangle drawn for it: the mesh sensor misses it while the grid scan sees it (a sensor and collision mismatch)."""
    toy = _toy_storey()
    prism = np.array([[3.0, 7.8], [3.4, 7.8], [3.4, 8.2], [3.0, 8.2]], float)
    st = W.Storey(outline=toy.storey.outline, columns=toy.storey.columns, column_ids=toy.storey.column_ids,
                  obstacles=[prism], start=toy.storey.start, level=I.LEVEL, seed=0, meta=dict(toy.storey.meta))
    return dataclasses.replace(toy, storey=st, true=W.true_grid(st))


def test_isaac_episode_records_each_refused_step():
    """Ledger ruling (21 Dec 2026): every refused step of an Isaac episode records whether the online map flagged the
    heading free and whether a grid-fed online map would have, so that refusals from the sensor and collision
    mismatch are named in the report and not read as policy failures."""
    east = _Model(lambda o, d: 0)                                # always heading 0 (east)
    r = I.run_episode(_hidden_prism_toy(), "e2e_mask_long", east, budget=30)
    rec = r["refusals"]
    assert r["refused"] > 0 and len(rec) == r["refused"]
    assert all(x["heading"] == 0 and x["online_free"] and not x["grid_online_free"] for x in rec)
    assert [x["repeat"] for x in rec] == [False] + [True] * (len(rec) - 1)
    assert [x["step"] for x in rec] == list(range(r["moves"] + 1, r["steps"] + 1))
    assert all([x["x"], x["y"]] == r["path"][-1] for x in rec) and r["path"][-1][0] < 3.0 - 0.25
    assert r["refused_online_free"] == r["refused_sensor_mismatch"] == r["refused"]
    assert r["refused_grid_online_free"] == 0
    assert json.loads(json.dumps(r)) == r
    # without the hidden prism the drone flies east to the outline notch, which its own map (BIM prior) already blocks
    r2 = I.run_episode(_toy_storey(), "e2e_mask_long", east, budget=30)
    assert r2["refused"] > 0 and len(r2["refusals"]) == r2["refused"]
    assert r2["refused_online_free"] == r2["refused_grid_online_free"] == r2["refused_sensor_mismatch"] == 0
    g = I.run_episode(_toy_storey(), "greedy")
    assert g["refused"] == 0 and g["refusals"] == [] and g["refused_sensor_mismatch"] == 0


# ------------------------------------------------------------------------------------------------ Task 3: batch
def _patch_toy_selection(monkeypatch, picks):
    """select_storeys gives picks, load_storey a toy storey named after the pick, _load_model a stand-in model."""
    monkeypatch.setattr(I, "select_storeys", lambda n=I.N_STOREYS, seed=I.SEED, dataset=I.DATASET: list(picks))
    monkeypatch.setattr(I, "load_storey", lambda draw, storey, dataset=I.DATASET: dataclasses.replace(
        _toy_storey(), key=f"{draw}_s{storey}", draw=draw, storey_index=int(storey)))
    monkeypatch.setattr(I, "_load_model", lambda path: _Model(lambda o, d: 0))


class _Flights:
    """Wraps I.run_episode: flown lists (policy, key) of the episodes flown; crash_after n raises KeyboardInterrupt
    (a crash or a killed process: nothing catches it) instead of the (n + 1)-th flight; fail_on (policy, key) raises
    RuntimeError for that episode only."""

    real = I.run_episode                                         # the module's own, taken before any patch

    def __init__(self, monkeypatch, crash_after=None, fail_on=None):
        self.flown = []
        real = _Flights.real

        def run(s, policy, *a, **k):
            if crash_after is not None and len(self.flown) == crash_after:
                raise KeyboardInterrupt
            if (policy, s.key) == fail_on:
                raise RuntimeError("episode failed on purpose")
            self.flown.append((policy, s.key))
            return real(s, policy, *a, **k)

        monkeypatch.setattr(I, "run_episode", run)


def _toy_models(tmp_path, data=b"stand-in model") -> str:
    d = tmp_path / ("models_" + data.hex()[:8])
    d.mkdir()
    (d / "hybrid_seed0.zip").write_bytes(data)
    return str(d)


def _strip(rows):
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rows]


def test_nav_run_resumes_without_overwriting(monkeypatch, tmp_path):
    """Review Focus: a long run interrupted (GPU check refusal, Kaspersky window, crash) resumes per storey-draw
    without overwriting finished outputs; NAME.json is written once, after every episode, rows sorted in eval_row
    form (level "isaac", storey_seed = index in the select_storeys order)."""
    import dr_train as T
    root = str(tmp_path / "isaac")
    models = _toy_models(tmp_path)
    _patch_toy_selection(monkeypatch, [("toyA", 1), ("toyB", 3)])
    pols = ["oracle", "greedy", "hybrid"]
    run = functools.partial(I.nav_run, policies=pols, workers=1, models_dir=models, root=root)
    _Flights(monkeypatch, crash_after=4)
    with pytest.raises(KeyboardInterrupt):
        run("t3")
    folder = os.path.join(root, "t3")
    first = ["oracle_toyA_s1.json", "greedy_toyA_s1.json", "hybrid_toyA_s1.json", "oracle_toyB_s3.json"]
    assert sorted(os.listdir(folder)) == sorted(first) and not os.path.exists(os.path.join(root, "t3.json"))
    kept = {}
    for n in first:
        with open(os.path.join(folder, n), "rb") as fh:
            kept[n] = (fh.read(), os.stat(os.path.join(folder, n)).st_mtime_ns)
    f = _Flights(monkeypatch)
    doc = run("t3")
    assert f.flown == [("greedy", "toyB_s3"), ("hybrid", "toyB_s3")]          # only the missing episodes fly
    for n, (raw, mtime) in kept.items():
        with open(os.path.join(folder, n), "rb") as fh:
            assert fh.read() == raw and os.stat(os.path.join(folder, n)).st_mtime_ns == mtime
    with open(os.path.join(root, "t3.json"), "rb") as fh:
        assert json.loads(fh.read().decode("utf-8")) == doc
    rows = doc["rows"]
    assert [(r["storey_seed"], r["policy"]) for r in rows] == [(i, p) for i in (0, 1) for p in pols]
    assert [r["key"] for r in rows] == ["toyA_s1"] * 3 + ["toyB_s3"] * 3
    assert all(r["level"] == "isaac" and set(T.ROW_KEYS) <= set(r) and r["sample_seed"] is None for r in rows)
    assert [r["seed"] for r in rows[:3]] == [None, None, 0]
    assert all(r["square_reachable"] == 1 and r["pier_reachable"] == 0 for r in rows)   # toy: K0, not a pier
    assert all(r["square_viewed"] == r["columns_viewed"] and r["refused_sensor_mismatch"] == 0 for r in rows)
    assert doc["deterministic"] is True and doc["level"] == "isaac" and doc["policies"] == pols
    assert (doc["episodes_reused"], doc["episodes_flown"]) == (4, 2)
    assert doc["models"]["hybrid_seed0"]["sha16"] == T.sha16(os.path.join(models, "hybrid_seed0.zip"))
    assert doc["storeys"] == [{"storey_seed": 0, "draw": "toyA", "storey": 1, "key": "toyA_s1"},
                              {"storey_seed": 1, "draw": "toyB", "storey": 3, "key": "toyB_s3"}]
    # an episode that fails does not stop the others; the run names it and writes no NAME.json; a rerun completes it
    f = _Flights(monkeypatch, fail_on=("greedy", "toyA_s1"))
    with pytest.raises(RuntimeError, match="greedy_toyA_s1"):
        run("t3b")
    assert len(f.flown) == 5 and not os.path.exists(os.path.join(root, "t3b.json"))
    f = _Flights(monkeypatch)
    doc_b = run("t3b")
    assert f.flown == [("greedy", "toyA_s1")]
    assert _strip(doc_b["rows"]) == _strip(rows)                               # resumed runs, the same numbers
    # a finished run is never rewritten and flies nothing
    f = _Flights(monkeypatch)
    with pytest.raises(FileExistsError, match="t3.json"):
        run("t3")
    assert f.flown == []


def test_nav_run_refuses_mixed_episodes_and_never_overwrites(monkeypatch, tmp_path):
    """An existing episode file from another evaluation mode or model is refused before any flight (never mixed, never
    overwritten); sampled runs carry dr_train's sample_seed; a selection refusal stops the run before any flight."""
    import dr_train as T
    root = str(tmp_path / "isaac")
    models = _toy_models(tmp_path)
    _patch_toy_selection(monkeypatch, [("toyA", 1), ("toyB", 3)])
    _Flights(monkeypatch)
    I.nav_run("t3d", ["hybrid"], workers=1, models_dir=models, root=root)
    done = os.path.join(root, "t3d", "hybrid_toyA_s1.json")
    for name, kw in (("t3s", {"stochastic": True, "models_dir": models}),
                     ("t3m", {"models_dir": _toy_models(tmp_path, b"another model")})):
        os.makedirs(os.path.join(root, name))
        shutil.copy(done, os.path.join(root, name))
        f = _Flights(monkeypatch)
        with pytest.raises(ValueError, match="hybrid_toyA_s1"):
            I.nav_run(name, ["hybrid"], workers=1, root=root, **kw)
        assert f.flown == [] and os.listdir(os.path.join(root, name)) == ["hybrid_toyA_s1.json"]
    doc = I.nav_run("t3s2", ["greedy", "hybrid"], stochastic=True, workers=1, models_dir=models, root=root)
    assert doc["deterministic"] is False
    for r in doc["rows"]:
        want = T.sample_seed("hybrid", 0, "isaac", r["storey_seed"]) if r["policy"] == "hybrid" else None
        assert r["sample_seed"] == want
    with open(done, "rb") as fh:
        raw = fh.read()
    with pytest.raises(FileExistsError):
        I.write_new_json(done, {"x": 1})
    with open(done, "rb") as fh:
        assert fh.read() == raw
    assert not [n for n in os.listdir(os.path.join(root, "t3d")) if n.endswith(".part")]
    for bad in (["hybrid", "hybrid"], ["nosuch"]):
        with pytest.raises(ValueError):
            I.nav_run("t3x", bad, workers=1, models_dir=models, root=root)

    def refuse(n=I.N_STOREYS, seed=I.SEED, dataset=I.DATASET):
        raise ValueError("selected storey-draw c000_d00 storey 4 refused: no finished M5 stages")

    monkeypatch.setattr(I, "select_storeys", refuse)
    f = _Flights(monkeypatch)
    with pytest.raises(ValueError, match="c000_d00"):
        I.nav_run("t3r", ["greedy"], workers=1, models_dir=models, root=root)
    assert f.flown == [] and not os.path.exists(os.path.join(root, "t3r"))


# ------------------------------------------------------------------------------------------------ Task 3: score
def _rows(policy, viewed, reach, seeds, level="isaac", seed=None, refused_first=0):
    """dr_train.eval_row rows with fixed metrics: viewed of reach columns per storey; refused_first refused steps on
    the first storey."""
    import dr_train as T
    out = []
    for j, i in enumerate(seeds):
        ref = refused_first if j == 0 else 0
        res = {"columns_total": 55, "columns_viewed": viewed, "views_per_column": viewed / 55, "path_m": 100.0 + i,
               "steps": 400 + ref, "refused": ref, "unreachable": 55 - reach, "success": viewed == reach,
               "moves": 400, "views_total": viewed, "columns_reachable": reach, "budget": 2400, "completed": False,
               "end_reason": "budget", "done": True, "reward_total": 0.0, "known_frac": 0.5, "decisions": 40,
               "trailing_refused": 0, "repeat_refused": 0, "stuck": False}
        out.append(T.eval_row(res, policy, seed, level, i, "fp", 1.0))
    return out


def test_score_pass_rule_uses_the_planar_coverage_minus_0_10(monkeypatch, tmp_path):
    """Change 4 pass rule on synthetic rows: mean e2e coverage over the 40 storey-draws >= planar validation coverage
    - 0.10 in the same evaluation mode, and zero refused steps (e2e 0.75 against planar 0.82 passes, 0.70 fails, 0.72
    passes, any refused step fails)."""
    e2e = "e2e_mask_ms"
    model = {f"{e2e}_seed0": {"path": "m.zip", "sha16": "f069449178bde0f8"}}
    planar = {"format": "drone-eval/1", "deterministic": False, "models": model,
              "rows": [r for lv in ("low", "mid", "high") for r in _rows(e2e, 41, 50, range(2000, 2020), lv, 0)]}

    def nav(viewed, reach=40, refused_first=0, n=40, deterministic=False):
        rows = _rows("greedy", 28, reach, range(n)) + _rows("hybrid", 31, reach, range(n), seed=0)
        rows += _rows(e2e, viewed, reach, range(n), seed=0, refused_first=refused_first)
        return {"format": "drone-isaac-eval/1", "level": "isaac", "deterministic": deterministic,
                "models": dict(model, hybrid_seed0={"path": "h.zip", "sha16": "17e36d354ed13a95"}), "rows": rows}

    out = I.score_docs(nav(30), planar)                                         # 0.75 against 0.82
    pr = out["pass_rule"]
    assert (pr["e2e"], pr["passed"], pr["margin"], pr["refused_total"]) == (e2e, True, 0.10, 0)
    assert pr["e2e_cov"] == pytest.approx(0.75) and pr["planar_cov"] == pytest.approx(0.82)
    assert pr["deterministic"] is False and (pr["n_storey_draws"], pr["n_planar"]) == (40, 60)
    assert I.score_docs(nav(28), planar)["pass_rule"]["passed"] is False         # 0.70
    assert I.score_docs(nav(36, reach=50), planar)["pass_rule"]["passed"] is True   # 0.72: at most 0.10 below
    bad = I.score_docs(nav(30, refused_first=1), planar)["pass_rule"]
    assert bad["passed"] is False and bad["refused_total"] == 1
    comps = {(c["a"], c["b"], c["metric"]): c for c in out["comparisons"]}
    assert {(a, b) for a, b, _m in comps} == {(e2e, "greedy"), (e2e, "hybrid"), ("hybrid", "greedy")}
    assert {m for _a, _b, m in comps} >= {"coverage", "columns_viewed", "path_m", "refused", "success"}
    c = comps[(e2e, "greedy", "coverage")]
    assert c["n"] == 40 and c["level"] == "isaac" and c["mean"] == pytest.approx(0.05)
    assert comps[(e2e, "hybrid", "coverage")]["mean"] == pytest.approx(-0.025)
    groups = {(g["policy"], g["level"]): g for g in out["groups"]}
    assert set(groups) == {("greedy", "isaac"), ("hybrid", "isaac"), (e2e, "isaac")}
    assert groups[(e2e, "isaac")]["coverage"] == pytest.approx(0.75) and groups[(e2e, "isaac")]["n"] == 40
    with pytest.raises(ValueError, match="evaluation mode"):
        I.score_docs(nav(30, deterministic=True), planar)
    with pytest.raises(ValueError, match="sha16"):
        I.score_docs(nav(30), dict(planar, models={f"{e2e}_seed0": {"path": "x", "sha16": "0000"}}))
    with pytest.raises(ValueError, match="40 storey-draws"):
        I.score_docs(nav(30, n=39), planar)
    with pytest.raises(ValueError, match="2000-2019"):
        I.score_docs(nav(30), dict(planar, rows=planar["rows"][:-1]))
    # CLI: NAME_score.json beside NAME.json, written once
    root = tmp_path / "isaac"
    root.mkdir()
    monkeypatch.setattr(I, "ISAAC_OUT", str(root))
    (root / "t3.json").write_bytes(json.dumps(nav(30)).encode("utf-8"))
    val = tmp_path / "val.json"
    val.write_bytes(json.dumps(planar).encode("utf-8"))
    I.main(["score", "--name", "t3", "--planar", str(val)])
    raw = (root / "t3_score.json").read_bytes()
    got = json.loads(raw.decode("utf-8"))
    assert got["pass_rule"]["passed"] is True and got["planar_source"].endswith("/val.json")
    assert b"\r" not in raw
    with pytest.raises(SystemExit, match="exists"):
        I.main(["score", "--name", "t3", "--planar", str(val)])
    assert (root / "t3_score.json").read_bytes() == raw
    # ledger: both masked-arm finals fly; a run holding two end-to-end arms is scored once per arm, named by --e2e
    both = nav(30)
    both["rows"] += _rows("e2e_mask_long", 20, 40, range(40), seed=0)
    (root / "t3two.json").write_bytes(json.dumps(both).encode("utf-8"))
    with pytest.raises(SystemExit, match="--e2e"):
        I.main(["score", "--name", "t3two", "--planar", str(val)])
    I.main(["score", "--name", "t3two", "--planar", str(val), "--e2e", e2e])
    got = json.loads((root / f"t3two_{e2e}_score.json").read_bytes().decode("utf-8"))
    assert got["pass_rule"]["e2e"] == e2e and got["pass_rule"]["passed"] is True
    assert not (root / "t3two_score.json").exists()
