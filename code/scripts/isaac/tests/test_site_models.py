"""M3 Task 7: the realistic models of the browser's kinds (site_models), built from each item's own parts and draws
and checked against its box, its facing, its budget and its keys."""
import copy
import math

import numpy as np

import clutter
import jsnum
import shapes
import site_models as M
import states
from conftest import CLUTTER_SCENE_SEED, clutter_scene
from test_shapes import areas

KINDS = ("panel_stack", "material_stack", "timber_stack", "wheelbarrow", "bucket", "debris", "cable_reel")
SEED, CLUTTER = 20261129, 1


def built(kind, n, seed0=0, world=False) -> list:
    """n (item, side, floor_top) of kind from clutter.build_item, each from its own stream with the id 5000 + i: at
    the origin, yaw 0, on the floor 0, or (world) at a drawn pose."""
    out = []
    for i in range(n):
        r = jsnum.mulberry32(seed0 + i)
        x, y, yaw, zb = ((jsnum.uniform(r, -50, 50), jsnum.uniform(r, -50, 50), jsnum.uniform(r, 0, 2 * math.pi),
                          jsnum.uniform(r, -3, 20)) if world else (0.0, 0.0, 0.0, 0.0))
        item, side = clutter.build_item(kind, r, x, y, yaw, zb)
        out.append(({**item, "id": 5000 + i}, side, zb))
    return out


def field_items() -> list:
    """(item, side, floor_top) of the prop fields of Task 4's prop-field draw over 20 seeds."""
    scene = clutter_scene(0)
    eff = states.effective_for_draw(scene.elements, 2, ["formwork_deck", "concrete"], [], CLUTTER_SCENE_SEED)
    out = []
    for seed in range(20):
        lay = clutter.clutter_layout(scene, eff, {"seed": seed, "density": 1.5, "exists": [9, 10]})
        out += [(it, lay.side[it["id"]], scene.storeys[it["storey"]]["floor_top"]) for it in lay.items
                if it["kind"] == "prop_field"]
    assert len(out) >= 20
    return out


def points_of(models) -> np.ndarray:
    return np.concatenate([m.mesh.points for m in models])


def replay(draws, rest=0.5):
    """A stream that gives draws in order, then rest."""
    it = iter(draws)
    return lambda: next(it, rest)


def world_excess(points, item, zb) -> float:
    """The largest distance of world points outside the item's world box (obb, z0 and z1)."""
    o = item["obb"]
    d = np.asarray(points, np.float64)
    du = (d[:, 0] - o["cx"]) * o["ux"] + (d[:, 1] - o["cy"]) * o["uy"]
    dv = -(d[:, 0] - o["cx"]) * o["uy"] + (d[:, 1] - o["cy"]) * o["ux"]
    eu = np.maximum(np.abs(du) - o["a"], 0.0)
    ev = np.maximum(np.abs(dv) - o["b"], 0.0)
    ez = np.maximum(np.maximum(item["z0"] - d[:, 2], d[:, 2] - item["z1"]), 0.0)
    return float(np.sqrt(eu ** 2 + ev ** 2 + ez ** 2).max())


def test_models_inside_their_boxes():
    # 2000 items per browser kind built with clutter.build_item: box_excess <= 1e-9 in the item frame and world
    # float32 points within 1e-4 m of the box
    for kind in KINDS:
        for item, side, zb in built(kind, 2000):
            assert M.box_excess(points_of(M.item_model(item, side, SEED, CLUTTER)), side) <= 1e-9, kind
        for item, side, zb in built(kind, 100, 70000, world=True):
            models = M.item_model(item, side, SEED, CLUTTER)
            world = np.concatenate([shapes.to_world(m.mesh, side, zb).points for m in models])
            assert world.dtype == np.float32 and world_excess(world, item, zb) <= 1e-4, kind
    for item, side, zb in field_items():
        models = M.item_model(item, side, SEED, CLUTTER)
        assert M.box_excess(points_of(models), side) <= 1e-9
        assert world_excess(np.concatenate([shapes.to_world(m.mesh, side, zb).points for m in models]), item,
                            zb) <= 1e-4


def test_models_span_their_boxes():
    # highest point z1 and lowest z0 within 1 mm (debris: its top within the inward moves), and every model spans at
    # least 90 % of umax - umin and vmax - vmin
    for kind in KINDS:
        for item, side, zb in built(kind, 500, 30000):
            p = points_of(M.item_model(item, side, SEED, CLUTTER))
            umin, umax, vmin, vmax, zmin, zmax = M.item_bounds(side)
            assert abs(p[:, 2].min() - zmin) <= 1e-3, kind
            if kind == "debris":
                assert zmax - 0.25 * side.sizes["H"] - 1e-9 <= p[:, 2].max() <= zmax + 1e-9
            else:
                assert abs(p[:, 2].max() - zmax) <= 1e-3, kind
            assert np.ptp(p[:, 0]) >= 0.9 * (umax - umin) and np.ptp(p[:, 1]) >= 0.9 * (vmax - vmin), kind
    for item, side, zb in field_items():
        p = points_of(M.item_model(item, side, SEED, CLUTTER))
        umin, umax, vmin, vmax, zmin, zmax = M.item_bounds(side)
        assert abs(p[:, 2].min() - zmin) <= 1e-3 and abs(p[:, 2].max() - zmax) <= 1e-3
        assert np.ptp(p[:, 0]) >= 0.9 * (umax - umin) and np.ptp(p[:, 1]) >= 0.9 * (vmax - vmin)


def test_item_bounds_are_frame_parts():
    # item_bounds equals the box frame_parts computes from side.local, before framing
    for kind in KINDS:
        for item, side, zb in built(kind, 50, 40000):
            umin, umax, vmin, vmax, zmin, zmax = M.item_bounds(side)
            g = clutter.frame_parts(side.local, 0.0, 0.0, 0.0, 0.0)
            o = g["obb"]
            a, b = (o["a"], o["b"]) if o["ux"] == 1.0 else (o["b"], o["a"])
            assert math.isclose(umax - umin, 2 * max(a, 0.001), abs_tol=1e-12) or umax - umin < 0.002
            assert math.isclose(vmax - vmin, 2 * max(b, 0.001), abs_tol=1e-12) or vmax - vmin < 0.002
            assert (zmin, zmax) == (g["z0"], g["z1"])
    side = clutter.Side(0.0, 0.0, 0.0, {}, {}, [{"shape": "box", "lu": 0.0, "lv": 0.0, "lz": 0.5, "sx": 2.0,
                                                 "sy": 1.0, "sz": 1.0, "dyaw": 0.0, "mat": "timber", "axis": None}])
    assert M.box_excess(np.array([[0.0, 0.0, 0.5], [1.0, 0.5, 1.0]]), side) == 0.0
    assert math.isclose(M.box_excess(np.array([[1.3, 0.0, 0.5], [0.0, 0.9, 1.2]]), side), math.hypot(0.4, 0.2))


def test_model_facing():
    # the tyre's centre has the largest u of the wheelbarrow's meshes; the upright reel's flanges lie at -u and +u
    for item, side, zb in built("wheelbarrow", 200):
        models = {m.key: m.mesh.points for m in M.item_model(item, side, SEED, CLUTTER)}
        tyre = models["rubber"][:, 0].mean()              # the rim, hub and axle (steel_galv) share its centre
        assert all(tyre >= pts[:, 0].mean() - 1e-9 for key, pts in models.items() if key != "rubber")
        assert all(tyre > pts[:, 0].mean() + 0.3 for key, pts in models.items() if key not in ("rubber", "steel_galv"))
    upright = 0
    for item, side, zb in built("cable_reel", 300):
        models = {m.key: m.mesh.points for m in M.item_model(item, side, SEED, CLUTTER)}
        flange = models[side.spec["flange"]]
        umin, umax, vmin, vmax, zmin, zmax = M.item_bounds(side)
        # the hub runs 0.01 m past each flange (the browser's Wd + 0.02 upright, Wd + 0.01 lying)
        if side.spec["upright"]:
            assert umin <= flange[:, 0].min() <= umin + 0.0100001 and umax - 0.0100001 <= flange[:, 0].max() <= umax
            assert flange[:, 0].min() < -0.15 and flange[:, 0].max() > 0.15
            upright += 1
        else:
            assert math.isclose(flange[:, 2].min(), zmin, abs_tol=1e-9) and zmax - 0.0100001 <= flange[:, 2].max()
    assert 100 < upright < 300


def budget_of(item, side) -> int:
    kind = item["subkind"] if item["kind"] == "material_stack" else item["kind"]
    per = len(side.sizes["props"]) if item["kind"] == "prop_field" else 1
    return M.TRIANGLE_BUDGET[kind] * per


def check_budget_and_mats(item, side):
    models = M.item_model(item, side, SEED, CLUTTER)
    triangles = sum(len(m.mesh.points) // 3 for m in models)
    allowed = {p["mat"] for p in side.local} | set(M.DETAIL_MATS.get(item["kind"], ())) | set(
        M.DETAIL_MATS.get(item["subkind"], ()))
    assert triangles <= budget_of(item, side), (item["kind"], item["subkind"], triangles)
    assert len({m.key for m in models}) == len(models) and {m.key for m in models} <= allowed
    for m in models:
        assert areas(m.mesh).min() >= 1e-10 and np.allclose(np.linalg.norm(m.mesh.normals, axis=1), 1.0, atol=1e-9)
    return triangles


def test_model_budget_and_mats():
    # triangles at most TRIANGLE_BUDGET (per prop where it says so), the extremes included (12 mm bars in a
    # 0.5 x 0.3 m section, seven layers of bags); every key is one of the item's part mats or of DETAIL_MATS of its
    # kind and subkind; no triangle below 1e-10 m^2
    for kind in KINDS:
        for item, side, zb in built(kind, 300, 50000):
            check_budget_and_mats(item, side)
    for item, side, zb in field_items():
        check_budget_and_mats(item, side)
    top = 1 - 2 ** -32
    # rebar bundle: spec (rebar, bearers, block, bag, pallet), then L, W 0.5, H 0.3, dia 0.012 and the bearers' hb
    item, side = clutter.build_item("material_stack", replay([0.1, 0.1, 0.0, 0.0, 0.9, 0.5, top, top, 0.0, 0.5]),
                                    0.0, 0.0, 0.0, 0.0)
    assert side.spec["sub"] == "rebar_bundle" and side.sizes["dia"] == 0.012 and side.sizes["W"] > 0.4999
    assert 2500 < check_budget_and_mats({**item, "id": 1}, side) <= 3600
    # bags: spec (bags, bearers, block, bag, on a pallet), then L 1.6, W 1.2, H 0.9, t 0.10 and the pallet's 0.12
    item, side = clutter.build_item("material_stack", replay([0.9, 0.1, 0.0, 0.0, 0.1, top, top, top, 0.0, 0.0]),
                                    0.0, 0.0, 0.0, 0.0)
    assert side.spec["sub"] == "bags" and side.sizes["nl"] == 7 and side.sizes["nu"] * side.sizes["nv"] == 9
    check_budget_and_mats({**item, "id": 2}, side)


def test_model_draws_do_not_touch_the_layout():
    # item_model leaves item and side unchanged and is deterministic; the layout computed after 500 models equals
    # the one computed before
    scene = clutter_scene(1)
    eff = states.effective_for_draw(scene.elements, 2, ["stripping", "concrete"], [{"share": 0.5}, None],
                                    CLUTTER_SCENE_SEED)
    opts = {"seed": 4, "density": 3}
    before = clutter.clutter_layout(scene, eff, opts)
    n = 0
    for kind in KINDS:
        for item, side, zb in built(kind, 72, 60000):
            item0, side0 = copy.deepcopy(item), copy.deepcopy(side)
            first = M.item_model(item, side, SEED, CLUTTER)
            again = M.item_model(item, side, SEED, CLUTTER)
            assert item == item0 and side == side0
            assert [(m.key, m.mesh.points.tobytes()) for m in first] == [(m.key, m.mesh.points.tobytes())
                                                                       for m in again]
            n += 1
    assert n >= 500 and clutter.clutter_layout(scene, eff, opts) == before
    r1 = M.model_rng(SEED, CLUTTER, 7, "corners")
    r2 = jsnum.mulberry32(jsnum.seed_for(jsnum.seed_for(jsnum.seed_for(jsnum.seed_for(SEED, "site_model"), CLUTTER),
                                                        7), "corners"))
    assert [r1() for _ in range(5)] == [r2() for _ in range(5)]


# M3 Task 7a: the added kinds' models (ladder, barrier, cone, litter)

ADDED = ("ladder", "barrier", "cone", "litter")


def built_added(kind, n, seed0=0, world=False) -> list:
    """n (item, side, floor_top) of an added kind from site_extra.build_added, as built() gives the browser's."""
    import site_extra
    out = []
    for i in range(n):
        r = jsnum.mulberry32(seed0 + i)
        x, y, yaw, zb = ((jsnum.uniform(r, -50, 50), jsnum.uniform(r, -50, 50), jsnum.uniform(r, 0, 2 * math.pi),
                          jsnum.uniform(r, -3, 20)) if world else (0.0, 0.0, 0.0, 0.0))
        item, side = site_extra.build_added(kind, r, x, y, yaw, zb)
        out.append(({**item, "id": 7000 + i}, side, zb))
    return out


def added_budget(item, side) -> int:
    """TRIANGLE_BUDGET of an added item: per unit for a barrier, per cone for cones."""
    per = side.sizes["n"] if item["kind"] in ("barrier", "cone") and "n" in side.sizes else 1
    return M.TRIANGLE_BUDGET[item["kind"]] * per


def test_added_models_inside_their_boxes():
    for kind in ADDED:
        for item, side, zb in built_added(kind, 2000):
            assert M.box_excess(points_of(M.item_model(item, side, SEED, CLUTTER)), side) <= 1e-9, kind
        for item, side, zb in built_added(kind, 100, 70000, world=True):
            models = M.item_model(item, side, SEED, CLUTTER)
            world = np.concatenate([shapes.to_world(m.mesh, side, zb).points for m in models])
            assert world_excess(world, item, zb) <= 1e-4, kind


def test_added_models_span_their_boxes():
    for kind in ADDED:
        for item, side, zb in built_added(kind, 500, 30000):
            p = points_of(M.item_model(item, side, SEED, CLUTTER))
            umin, umax, vmin, vmax, zmin, zmax = M.item_bounds(side)
            assert abs(p[:, 2].min() - zmin) <= 1e-3 and abs(p[:, 2].max() - zmax) <= 1e-3, kind
            assert np.ptp(p[:, 0]) >= 0.9 * (umax - umin) and np.ptp(p[:, 1]) >= 0.9 * (vmax - vmin), kind


def test_added_model_budget_and_mats():
    for kind in ADDED:
        for item, side, zb in built_added(kind, 300, 50000):
            models = M.item_model(item, side, SEED, CLUTTER)
            triangles = sum(len(m.mesh.points) // 3 for m in models)
            allowed = {p["mat"] for p in side.local} | set(M.DETAIL_MATS.get(kind, ())) | set(
                M.DETAIL_MATS.get(item["subkind"], ()))
            assert triangles <= added_budget(item, side), (kind, item["subkind"], triangles)
            assert {m.key for m in models} <= allowed and len({m.key for m in models}) == len(models)
            for m in models:
                assert areas(m.mesh).min() >= 1e-10 and np.allclose(np.linalg.norm(m.mesh.normals, axis=1), 1.0,
                                                                    atol=1e-9)


def test_cone_bands():
    # cones of 0.70 m and more carry two retro_white bands (0.15 m wide, 0.08 m under the top, and 0.10 m wide,
    # 0.05 m under the first, MUTCD 2009 section 6F.64); smaller cones one 0.10 m band, 0.08 m under the top
    tall = 0
    for item, side, zb in built_added("cone", 400):
        h = side.sizes["h"]
        bands = [(h - 0.23, h - 0.08), (h - 0.38, h - 0.28)] if h >= 0.70 else [(h - 0.18, h - 0.08)]
        white = {m.key: m.mesh.points for m in M.item_model(item, side, SEED, CLUTTER)}["retro_white"][:, 2]
        assert all(any(lo - 1e-9 <= z <= hi + 1e-9 for lo, hi in bands) for z in white)
        for lo, hi in bands:
            inside = white[(white >= lo - 1e-9) & (white <= hi + 1e-9)]
            assert math.isclose(inside.min(), lo, abs_tol=1e-9) and math.isclose(inside.max(), hi, abs_tol=1e-9)
        tall += h >= 0.70
    assert 0 < tall < 400
