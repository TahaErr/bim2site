"""M4 Task 3: the collision world (collision.py), a port of vehicles.js CollisionWorld, checked against vehicles.js in
node through node/vehicles_ref.mjs.

The oracle builds the page's world of a draw from verbatim copies of app.js's glue (applyStates' effective, the
page's props, buildClutter's call with the generator's keep-out and its extra elements, and the world of 459-461), and
answers world summaries and query results. The Python side builds the same world with build_world(package, draw,
'browser'); the device world also holds every added item of M3 that site_extra.COLLIDES marks.
"""
import math
import os
import struct

import numpy as np
import pytest

import collision as C
import jsmath
import jsnum
import paths as P
import site_extra
import states
from conftest import (M4_FROZEN_PREFIXES, NEEDS_SCENE, NODE_MAX_BYTES, NODE_VERSION, loaded_on_import, needs_node,
                      node_bytes, run_node)

PACKAGE = os.path.join(P.SCENES_DIR, P.SCENE_ID)
DEFAULT_DRAW = {"seeds": {"geometry": 20261129, "plywood": 20261129, "clutter": 1}, "clutter_density": 1.5,
                "requested": ["concrete"] * 6, "mixed": [None] * 6}
CAMEL = {"ground_status": "groundStatus", "ground_free": "groundFree", "ground_may_move": "groundMayMove",
         "sphere_clear": "sphereClear", "sphere_in_envelope": "sphereInEnvelope", "sphere_free": "sphereFree",
         "sphere_may_move": "sphereMayMove", "clamp_to_envelope": "clampToEnvelope", "floor_top": "floorTop",
         "floor_exists": "floorExists"}


def scene_json() -> str:
    return P.check_allowed(os.path.join(PACKAGE, "scene.json"))


def node_draw(d: dict) -> dict:
    """A scene draw (frame_ref's record) as the draw of vehicles_ref.mjs (clutter_ref.mjs's page form)."""
    return {"requested": d["requested"], "mixed": d["mixed"], "seeds": d["seeds"],
            "clutter": {"density": d["clutter_density"]}}


def enc(v):
    """A call argument as the request carries it: -0, NaN and the infinities as strings, lists element by element."""
    if isinstance(v, list):
        return [enc(x) for x in v]
    if isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "Infinity" if v > 0 else "-Infinity"
        if v == 0 and math.copysign(1.0, v) < 0:
            return "-0"
    return v


def same(a, b) -> bool:
    """a and b are the same JavaScript values: booleans equal, numbers equal with -0 told from 0 and NaN equal to NaN,
    lists element by element."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b if isinstance(a, bool) and isinstance(b, bool) else False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        return struct.pack("<d", fa) == struct.pack("<d", fb) or (math.isnan(fa) and math.isnan(fb))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def camel(calls) -> list:
    return [[CAMEL[m], enc(list(a))] for m, a in calls]


def draw_for_cases(n: int, tmp_path) -> list:
    """n scene draws of the generator: node's datagen_run.js drawFor (config seed 4242, chosen [0, 5], the realistic
    combinations), spread over the 163 combinations, draw 0 of each; a mix of states with formwork_deck storeys
    (page props) and stripping and erection storeys (element states)."""
    combos = [list(c) for c in states.enumerate_combinations(6, "realistic")]
    config = {"seed": 4242, "chosen": [0, 5], "combinations": combos}
    picks = [int(round(i * (len(combos) - 1) / max(n - 1, 1))) for i in range(n)]
    draws = run_node("clutter_ref.mjs", {"cases": [{"fn": "drawFor", "args": [config, 6, c, 0]} for c in picks]},
                     tmp_path)["results"]
    return [{"seeds": d["seeds"], "clutter_density": d["clutter"]["density"], "requested": d["requested"],
             "mixed": d["mixed"]} for d in draws]


def query_calls(world, seed: int, n: int) -> list:
    """n calls of every public method, near the world's boxes, slab edges, holes and seams, at random points, and with
    the radii left out, given, 0 or None (null), storey indices off the storeys, and the drone's path on and off."""
    rng = np.random.default_rng(seed)
    s = world.summary()
    boxes, slabs = s["boxes"], s["slabs"]
    n_storeys = len(world.storeys)
    lo, hi = (world.bounds["min"], world.bounds["max"]) if world.bounds else ([-10.0] * 3, [60.0] * 3)

    def f(v):
        return float(v)

    def near_point():
        pick = rng.random()
        if pick < 0.4 and boxes:
            b = boxes[int(rng.integers(len(boxes)))]
            _, _, _, cx, cy, ux, uy, a, bb, z0, z1 = b
            lu, lv = rng.uniform(-1.4, 1.4) * a, rng.uniform(-1.4, 1.4) * bb
            return f(cx + lu * ux - lv * uy), f(cy + lu * uy + lv * ux), f(rng.uniform(z0 - 0.6, z1 + 0.6))
        if pick < 0.8 and slabs:
            sl = slabs[int(rng.integers(len(slabs)))]
            x0, y0, x1, y1, _ = sl["edges"][int(rng.integers(len(sl["edges"])))]
            t, off = rng.random(), rng.uniform(-0.45, 0.45)
            dx, dy = x1 - x0, y1 - y0
            length = math.hypot(dx, dy) or 1.0
            z = sl["z1"] + rng.uniform(-0.2, 0.8) if rng.random() < 0.7 else rng.uniform(sl["z0"] - 0.5, sl["z1"] + 0.5)
            return f(x0 + t * dx - off * dy / length), f(y0 + t * dy + off * dx / length), f(z)
        return f(rng.uniform(lo[0] - 3, hi[0] + 3)), f(rng.uniform(lo[1] - 3, hi[1] + 3)), f(rng.uniform(lo[2] - 3,
                                                                                                         hi[2] + 3))

    def storey():
        r = rng.random()
        if r < 0.85:
            return int(rng.integers(n_storeys))
        return [-1, n_storeys, 2.4, -0.4, 1.5][int(rng.integers(5))]

    def radius(default):
        r = rng.random()
        if r < 0.5:
            return []
        if r < 0.8:
            return [default]
        return [[0.0, None, 0.6, 0.31, -1.0][int(rng.integers(5))]]

    calls = []
    methods = list(CAMEL)
    for i in range(n):
        m = methods[i % len(methods)]
        x, y, z = near_point()
        if m in ("ground_status", "ground_free"):
            calls.append((m, [x, y, storey(), *radius(0.30)]))
        elif m == "ground_may_move":
            step = rng.uniform(0.01, 0.6)
            ang = rng.uniform(-math.pi, math.pi)
            calls.append((m, [x, y, f(x + step * math.cos(ang)), f(y + step * math.sin(ang)), storey(),
                              *radius(0.30)]))
        elif m in ("sphere_clear", "sphere_in_envelope", "sphere_free"):
            calls.append((m, [x, y, z, *radius(0.35)]))
        elif m == "sphere_may_move":
            d = rng.normal(size=3) * rng.uniform(0.01, 0.4)
            args = [x, y, z, f(x + d[0]), f(y + d[1]), f(z + d[2])]
            r = rng.random()
            if r < 0.3:
                pass
            elif r < 0.6:
                args.append(0.35)
            else:
                args += [[0.35, 0.0, None][int(rng.integers(3))], bool(rng.random() < 0.5)]
            calls.append((m, args))
        elif m == "clamp_to_envelope":
            calls.append((m, [f(rng.uniform(lo[0] - 30, hi[0] + 30)), f(rng.uniform(lo[1] - 30, hi[1] + 30)),
                              f(rng.uniform(lo[2] - 10, hi[2] + 30)), *radius(0.35)]))
        elif m == "floor_top":
            calls.append((m, [storey()]))
        else:
            calls.append((m, [storey()]))
    return calls


def call(world, m, args):
    return getattr(world, m)(*args)


# --------------------------------------------------------------------------------------------------- the oracle

@needs_node
@NEEDS_SCENE
def test_world_summary_matches_node(tmp_path):
    draws = [DEFAULT_DRAW] + draw_for_cases(20, tmp_path)
    ref = run_node("vehicles_ref.mjs", {"fn": "world", "package": scene_json(), "draws": [node_draw(d) for d in draws]},
                   tmp_path)
    assert ref["node"] == NODE_VERSION and ref["vehicles_sha256"][:16] == M4_FROZEN_PREFIXES["vehicles_sha256"]
    got = [C.build_world(PACKAGE, d, "browser").summary() for d in draws]
    differ = [i for i, (g, w) in enumerate(zip(got, ref["results"], strict=True)) if not same_summary(g, w)]
    assert differ == [], f"{len(differ)} of {len(draws)} draws differ, the first index {differ[:1]}"
    assert sum(len(g["boxes"]) for g in got) > 1000 and any(len(g["slabs"]) for g in got)
    assert node_bytes(tmp_path) < NODE_MAX_BYTES


def same_summary(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(same_tree(a[k], b[k]) for k in a)


def same_tree(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same_tree(x, y) for x, y in zip(a, b))
    if isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return a == b
    return same(a, b)


@needs_node
@NEEDS_SCENE
def test_world_calls_match_node(tmp_path):
    counts = {}
    for i, draw in enumerate([DEFAULT_DRAW] + draw_for_cases(5, tmp_path)):
        world = C.build_world(PACKAGE, draw, "browser")
        calls = query_calls(world, seed=20261210 + i, n=5000)
        ref = run_node("vehicles_ref.mjs", {"fn": "calls", "package": scene_json(), "draw": node_draw(draw),
                                            "calls": camel(calls)}, tmp_path)
        got = [call(world, m, a) for m, a in calls]
        bad = [j for j, (g, w) in enumerate(zip(got, ref["results"], strict=True)) if not same(g, w)]
        assert bad == [], f"draw {i}: {len(bad)} of {len(calls)} calls differ, first {calls[bad[0]]}: " \
                          f"{got[bad[0]]} against {ref['results'][bad[0]]}"
        for m, _ in calls:
            counts[m] = counts.get(m, 0) + 1
        outcomes = [g for g, (m, _) in zip(got, calls) if m == "ground_free"]
        assert any(outcomes) and not all(outcomes)
    assert set(counts) == set(CAMEL) and min(counts.values()) >= 2500
    assert node_bytes(tmp_path) < NODE_MAX_BYTES


@needs_node
@NEEDS_SCENE
def test_defaults_and_signed_zeros(tmp_path):
    world = C.build_world(PACKAGE, DEFAULT_DRAW, "browser")
    b = world.summary()["boxes"][0]
    x, y = b[3], b[4]
    calls = []
    for m in ("ground_status", "ground_free"):
        calls += [(m, [x, y, 0]), (m, [x, y, 0, 0.30]), (m, [x, y, 0, None]), (m, [x, y, 0, 0.0]),
                  (m, [x, y, 0, math.nan]), (m, [-0.0, -0.0, -0.0]), (m, [x, math.nan, 0]), (m, [x, y, math.nan])]
    for m in ("sphere_clear", "sphere_in_envelope", "sphere_free"):
        calls += [(m, [x, y, 1.0]), (m, [x, y, 1.0, None]), (m, [x, y, 1.0, 0.0]), (m, [x, y, 1.0, math.inf]),
                  (m, [-0.0, 0.0, -0.0]), (m, [math.nan, y, 1.0])]
    calls += [("sphere_may_move", [x, y, 1.0, x + 0.1, y, 1.0]),
              ("sphere_may_move", [x, y, 1.0, x + 0.1, y, 1.0, None]),
              ("sphere_may_move", [x, y, 1.0, x + 0.1, y, 1.0, 0.35, None]),
              ("sphere_may_move", [x, y, 1.0, x + 0.1, y, 1.0, 0.35, False]),
              ("ground_may_move", [x, y, x + 0.2, y, 0]), ("ground_may_move", [x, y, x + 0.2, y, 0, None]),
              ("ground_may_move", [x, y, x, y, 0, 0.0]), ("ground_may_move", [-0.0, 0.0, 0.0, -0.0, -0.0]),
              ("clamp_to_envelope", [-0.0, -0.0, -0.0]), ("clamp_to_envelope", [math.nan, 1.0, 1.0]),
              ("clamp_to_envelope", [1.0, 1.0, -1e9, None]), ("floor_top", [-0.0]), ("floor_top", [-0.4]),
              ("floor_top", [math.nan]), ("floor_top", [None]), ("floor_top", []), ("floor_exists", [-0.0]),
              ("floor_exists", [None]), ("floor_exists", []), ("floor_exists", [0.5])]
    ref = run_node("vehicles_ref.mjs", {"fn": "calls", "package": scene_json(), "draw": node_draw(DEFAULT_DRAW),
                                        "calls": camel(calls)}, tmp_path)
    got = [call(world, m, a) for m, a in calls]
    bad = [(calls[j], got[j], ref["results"][j]) for j in range(len(calls)) if not same(got[j], ref["results"][j])]
    assert bad == []


@needs_node
def test_constants_match_node(tmp_path):
    ref = run_node("vehicles_ref.mjs", {"fn": "constants"}, tmp_path)["results"]
    ground, drone = ref["GROUND"], ref["DRONE"]
    assert (C.FLOOR_TOL, C.FLOOR_LEVEL_TOL, C.BAND) == (ground["floorTol"], ground["floorLevelTol"],
                                                        (ground["bandLow"], ground["bandHigh"]))
    assert (C.GROUND_RADIUS, C.DRONE_RADIUS, C.ENVELOPE_GROW) == (ground["radius"], drone["radius"],
                                                                  drone["boundsMargin"])
    assert (C.CELL, C.PATH_STEP, C.PATH_SAMPLES_MAX, C.SD_TOL) == (2.0, 0.02, 4096, 1e-9)


# ------------------------------------------------------------------------------------------------ the port alone

def test_hypot3_in_along_path():
    # a move whose length lies within a rounding of a multiple of PATH_STEP: three-argument Math.hypot gives one
    # sample count and two nested two-argument ones would give another; along_path_steps takes the three-argument one
    rng = np.random.default_rng(7)
    found = None
    for _ in range(200000):
        k = int(rng.integers(1, 200))
        d = rng.normal(size=3)
        d *= (k * C.PATH_STEP) / float(np.linalg.norm(d))
        dx, dy, dz = (float(v) for v in d)
        three = math.ceil(jsmath.js_hypot_n(dx, dy, dz) / C.PATH_STEP)
        two = math.ceil(jsnum.js_hypot(jsnum.js_hypot(dx, dy), dz) / C.PATH_STEP)
        if three != two:
            found = (dx, dy, dz, three, two)
            break
    assert found is not None
    dx, dy, dz, three, two = found
    assert C.along_path_steps(0.0, 0.0, 0.0, dx, dy, dz) == min(C.PATH_SAMPLES_MAX, max(1, three)) != two


def test_inside_area_brute_force():
    # a square slab with a square hole and a triangle: inside_area against an even-odd count over all edges
    rng = np.random.default_rng(11)
    outer = ((0.0, 0.0), (8.0, 0.0), (8.0, 6.0), (0.0, 6.0))
    hole = ((2.0, 2.0), (2.0, 3.0), (3.0, 3.0), (3.0, 2.0))
    tri = ((10.0, 0.0), (14.0, 0.0), (12.0, 5.0))
    scene = {"storeys": [{"floor_top": 0.0}], "elements": [
        slab_el(0, outer, (hole,)), slab_el(1, tri, ())], "bounds": {"min": [0, 0, -0.2], "max": [14, 6, 3]}}
    world = C.CollisionWorld(scene, flat_effective(1), 7)
    for _ in range(4000):
        x, y = float(rng.uniform(-1, 15)), float(rng.uniform(-1, 7))
        want = (inside(x, y, outer) and not inside(x, y, hole)) or inside(x, y, tri)
        assert any(C.inside_area(s, x, y) for s in world.slabs) == want


def slab_el(i, ring, holes):
    return C.ExtraElement(id=i, storey=0, z0=-0.2, z1=0.0, obb=None, role="slab", footprint=ring, holes=holes)


def inside(x, y, ring) -> bool:
    c = False
    for i in range(len(ring)):
        (x0, y0), (x1, y1) = ring[i], ring[(i + 1) % len(ring)]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            c = not c
    return c


def flat_effective(n: int):
    return states.effective_for_draw((), n, ["concrete"] * n, [None] * n, 7)


@NEEDS_SCENE
def test_device_world_holds_added_kinds():
    draw = DEFAULT_DRAW
    browser = C.build_world(PACKAGE, draw, "browser").summary()
    device = C.build_world(PACKAGE, draw, "device").summary()
    import clutter
    import scene_pkg
    pkg = scene_pkg.load_scene(PACKAGE)
    eff = states.effective_for_draw(pkg.elements, len(pkg.meta["storeys"]), draw["requested"], draw["mixed"],
                                    draw["seeds"]["geometry"])
    page = clutter.page_layout(pkg, eff, draw)
    added = site_extra.added_page_layout(page, eff)
    colliding = {it["id"] for it in added.items if site_extra.COLLIDES[it["kind"]]}
    assert colliding and any(not site_extra.COLLIDES[it["kind"]] for it in added.items)
    browser_ids = {b[0] for b in browser["boxes"]}
    device_ids = {b[0] for b in device["boxes"]}
    assert device_ids - browser_ids == colliding and not (browser_ids & colliding)
    assert device["slabs"] == browser["slabs"]
    assert C.build_world(PACKAGE, draw, "device").summary() == device             # one world per draw
    with pytest.raises(ValueError):
        C.build_world(PACKAGE, draw, "full")


def test_collision_imports_no_engine():
    assert loaded_on_import("collision", ["pxr", "isaacsim", "omni", "carb"]) == []


@NEEDS_SCENE
def test_floor_slabs_agree_with_on_floor():
    world = C.build_world(PACKAGE, DEFAULT_DRAW, "browser")
    rng = np.random.default_rng(12)
    lo, hi = world.bounds["min"], world.bounds["max"]
    for k in range(len(world.storeys)):
        rings = world.floor_slabs(k)
        assert rings and all(len(outer) >= 3 for outer, _ in rings)
        for _ in range(500):
            x, y = float(rng.uniform(lo[0] + 20, hi[0] - 20)), float(rng.uniform(lo[1] + 20, hi[1] - 20))
            inside = any(even_odd(x, y, outer) and not any(even_odd(x, y, h) for h in holes) for outer, holes in rings)
            if inside:
                assert world.ground_status(x, y, k)[0]


def even_odd(x, y, ring) -> bool:
    c = False
    for i in range(len(ring)):
        (x0, y0), (x1, y1) = ring[i], ring[(i + 1) % len(ring)]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            c = not c
    return c

