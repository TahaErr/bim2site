"""M3 Task 6: the added kinds of site content and the floor dirt draw (site_extra), on Task 3's synthetic scenes and on
the base scene. The geometry checks reuse test_clutter's independent plan helpers."""
import collections
import copy
import math
import os

import clutter
import jsnum
import parts
import paths as P
import scene_pkg
import site_extra as X
import states
from conftest import CLUTTER_MIXED, CLUTTER_SCENE_SEED, NEEDS_SCENE, clutter_scene
from test_clutter import corners, point_poly, poly_poly, poly_segment, real_edges

CONCRETE = ["concrete", "concrete"]
SCENES = ((0, CONCRETE, ()), (1, ["stripping", "concrete"], [CLUTTER_MIXED, None]), (2, CONCRETE, ()))
FIELD_DRAW = (["formwork_deck", "concrete"], (), [9, 10])    # Task 4's prop-field draw
SUBKINDS = {"ladder": {"step", "straight"}, "barrier": {"plastic", "barricade"}, "cone": {None}, "litter": {None},
            "worker_low": {"bending", "kneeling"}}
# Winter (2009, table 4.1): segment masses (fractions of the body's) and the centre's place from the proximal joint
MASSES = {"foot": 0.0145, "shank": 0.0465, "thigh": 0.100, "upper_arm": 0.028, "forearm": 0.016, "hand": 0.006,
          "head": 0.081, "trunk": 0.497}


def draw(variant, requested, mixed, **opts):
    """(scene, eff, browser layout, added layout) of a draw of clutter_scene(variant) with opts."""
    scene = clutter_scene(variant)
    eff = states.effective_for_draw(scene.elements, 2, list(requested), list(mixed), CLUTTER_SCENE_SEED)
    browser = clutter.clutter_layout(scene, eff, opts)
    return scene, eff, browser, X.added_layout(scene, eff, browser, opts)


def field_props(layout) -> int:
    """The props of a layout's prop fields (five parts each)."""
    return sum(math.ceil(len(it["parts"]) / 5) for it in layout.items if it["kind"] == "prop_field")


def test_added_leave_browser_layout():
    # Task 3's scenes, 50 seeds: clutter_layout's result is equal before and after added_layout ran on it, and the
    # added ids run on from first_id + len(browser items) + the props of its prop fields without a gap
    cases = [(variant, requested, mixed, {"seed": seed, "density": 3}) for variant, requested, mixed in SCENES
             for seed in range(50)]
    cases += [(0, FIELD_DRAW[0], FIELD_DRAW[1], {"seed": seed, "density": 1.5, "exists": FIELD_DRAW[2]})
              for seed in range(10)]
    fields = 0
    for variant, requested, mixed, opts in cases:
        scene = clutter_scene(variant)
        eff = states.effective_for_draw(scene.elements, 2, list(requested), list(mixed), CLUTTER_SCENE_SEED)
        browser = clutter.clutter_layout(scene, eff, opts)
        before = copy.deepcopy(browser)
        added = X.added_layout(scene, eff, browser, opts)
        assert browser == before
        first = len(scene.elements) + len(browser.items) + field_props(browser)
        assert [it["id"] for it in added.items] == list(range(first, first + len(added.items)))
        assert sorted(added.side) == [it["id"] for it in added.items]
        fields += field_props(browser)
    assert fields > 0


def test_added_records():
    # kinds in ADDED_KINDS order per storey; cls by ADDED_CLS (worker_low "worker"); subkinds as the table gives them
    seen = collections.defaultdict(set)
    for seed in range(40):
        _, _, _, added = draw(0, CONCRETE, (), seed=seed, density=3)
        assert [it["storey"] for it in added.items] == sorted(it["storey"] for it in added.items)
        for k in (0, 1):
            kinds = [it["kind"] for it in added.items if it["storey"] == k]
            assert kinds == sorted(kinds, key=X.ADDED_KINDS.index)
        for it in added.items:
            assert list(it) == ["id", "kind", "subkind", "storey", "cls", "obb", "z0", "z1", "parts"]
            assert it["cls"] == X.ADDED_CLS[it["kind"]] and it["subkind"] in SUBKINDS[it["kind"]]
            seen[it["kind"]].add(it["subkind"])
    assert dict(seen) == SUBKINDS
    assert X.ADDED_CLS["worker_low"] == "worker" and X.COLLIDES == {k: k != "litter" for k in X.ADDED_KINDS}
    assert X.SWITCHES == X.ADDED_KINDS + ("dirt",) and set(X.ADDED_MATS.values()) <= set(clutter.MATS)


def obstacle_boxes(scene, eff) -> list:
    """(corners, z0, z1) of every existing non-slab element's collision prism, as test_clutter's rule test finds
    them."""
    out = []
    for e in scene.elements:
        if e.role == "slab" or not states.element_exists(e, eff):
            continue
        state = states.state_of_element(e, eff)
        ob = parts.obstacle_of(e, jsnum.at(scene.storeys, e.storey), "none" if state is None else state,
                               states.ceiling_above(eff, e.storey), CLUTTER_SCENE_SEED)
        if ob is not None:
            out.append((corners(ob.obb), ob.z0, ob.z1))
    return out


def test_added_keep_rules():
    # 200 seeds at density 3: each added item keeps 0.05 m from every browser and added item, 0.25 m from obstacles,
    # out of keep-out discs, on the floor, under the ceiling, as Task 3's rule test checks the browser's
    disc = {"storey": 0, "x": 15.0, "y": 10.0, "r": 3.0}
    count = collections.Counter()
    for variant, requested, mixed in SCENES[:2]:
        scene = clutter_scene(variant)
        eff = states.effective_for_draw(scene.elements, 2, list(requested), list(mixed), CLUTTER_SCENE_SEED)
        real = {k: real_edges(scene, k, st["floor_top"]) for k, st in enumerate(scene.storeys)}
        boxes, canopy = obstacle_boxes(scene, eff), scene.elements[3]
        for seed in range(100):
            opts = {"seed": seed, "density": 3, "keepOut": [disc]}
            browser = clutter.clutter_layout(scene, eff, opts)
            added = X.added_layout(scene, eff, browser, opts)
            for it in added.items:
                k, poly, st = it["storey"], corners(it["obb"]), scene.storeys[it["storey"]]
                ceil = st["soffit"] - 0.10
                assert it["z1"] <= ceil + 1e-9 and abs(it["z0"] - st["floor_top"]) <= 1e-9
                top = min(max(it["z1"], st["floor_top"] + X.BAND_MIN), ceil)    # a flat patch's band: BAND_MIN
                for other in browser.items + added.items:
                    if other is not it and other["storey"] == k:
                        assert poly_poly(poly, corners(other["obb"])) >= 0.05 - 1e-9
                for box, z0, z1 in boxes:
                    if z0 < top - 0.005 and z1 > it["z0"] + 0.005:
                        assert poly_poly(poly, box) >= 0.25 - 1e-9
                if k == 0 and canopy.z0 < top - 0.005 and canopy.z1 > it["z0"] + 0.005:
                    assert poly_poly(poly, list(canopy.footprint)) >= 0.25 - 1e-9
                if k == 0:
                    assert point_poly((disc["x"], disc["y"]), poly) >= disc["r"] - 1e-9
                for a, b in real[k]:
                    assert poly_segment(poly, a, b) >= 0.30 - 1e-9
                count[it["kind"]] += 1
    assert set(count) == set(X.ADDED_KINDS) and sum(count.values()) > 1000


def base_package():
    return scene_pkg.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))


@NEEDS_SCENE
def test_added_on_a_deck_draw():
    # on a formwork_deck draw of the real scene, added_page_layout(page_layout(...)) keeps every added item 0.25 m
    # from every prop box of its storey and outside the start disc
    pkg = base_package()
    scene_draw = {"seeds": {"geometry": 20261129, "plywood": 20261129, "clutter": 1}, "clutter_density": 3,
                  "requested": ["concrete"] * 3 + ["formwork_deck"] + ["empty"] * 2, "mixed": [None] * 6}
    eff = states.effective_for_draw(pkg.elements, 6, scene_draw["requested"], scene_draw["mixed"], 20261129)
    page = clutter.page_layout(pkg, eff, scene_draw)
    added = X.added_page_layout(page, eff)
    assert page.layout == clutter.page_layout(pkg, eff, scene_draw).layout
    props = [[(p.x - 0.08, p.y - 0.08), (p.x + 0.08, p.y - 0.08), (p.x + 0.08, p.y + 0.08), (p.x - 0.08, p.y + 0.08)]
             for k, p in page.props]
    on_deck = [it for it in added.items if it["storey"] == 3]
    assert len(props) > 100 and on_deck
    for it in on_deck:
        assert all(poly_poly(corners(it["obb"]), box) >= 0.25 - 1e-9 for box in props)
    start = pkg.meta["start"]
    for it in added.items:
        if it["storey"] == (start.get("storey") or 0):
            assert point_poly((start["x"], start["y"]), corners(it["obb"])) >= 1.2 - 1e-9
    assert added.items[0]["id"] == page.first_id + len(page.layout.items)


def built(kind, n, seed0=0) -> list:
    """n items of kind from build_added at the origin, yaw 0, on the floor 0, each from its own stream."""
    return [X.build_added(kind, jsnum.mulberry32(seed0 + i), 0.0, 0.0, 0.0, 0.0) for i in range(n)]


def extent(side) -> tuple[float, float, float]:
    """The u, v and z extents of an item's local parts (u along the facing)."""
    def span(lo, hi):
        return max(hi) - min(lo)
    us = [(p["lu"] - p["sx"] / 2, p["lu"] + p["sx"] / 2) if p["dyaw"] == 0 else (p["lu"] - 0.5 * (
        abs(math.cos(p["dyaw"])) * p["sx"] + abs(math.sin(p["dyaw"])) * p["sy"]), p["lu"] + 0.5 * (
        abs(math.cos(p["dyaw"])) * p["sx"] + abs(math.sin(p["dyaw"])) * p["sy"])) for p in side.local]
    vs = [(p["lv"] - p["sy"] / 2, p["lv"] + p["sy"] / 2) for p in side.local]
    zs = [(p["lz"] - p["sz"] / 2, p["lz"] + p["sz"] / 2) for p in side.local]
    return (span([a for a, _ in us], [b for _, b in us]), span([a for a, _ in vs], [b for _, b in vs]),
            span([a for a, _ in zs], [b for _, b in zs]))


def test_added_sizes():
    # 2000 items per kind built with build_added: box sizes within the table's ranges (a step ladder 1.2 to 2.2 m
    # high, a plastic barrier line 1.0 to 6.0 m long, a cone 0.45 to 0.75 m high, a litter piece's box at least
    # 0.003 m high)
    for item, side in built("ladder", 2000):
        h = item["z1"] - item["z0"]
        if item["subkind"] == "step":
            assert 1.2 <= h <= 2.2 and len(item["parts"]) == 1
        else:
            assert 0.07 <= h <= 0.09 and 2.5 <= 2 * item["obb"]["a"] <= 5.0
        assert item["parts"][0]["mat"] in ("aluminium", "fibreglass_yellow")
    for item, side in built("barrier", 2000):
        length, h = 2 * item["obb"]["a"], item["z1"] - item["z0"]
        if item["subkind"] == "plastic":
            assert 1.0 - 1e-9 <= length <= 6.0 + 1e-9 and 0.80 <= h <= 1.00 and 1 <= len(item["parts"]) <= 4
            mats = [p["mat"] for p in item["parts"]]
            assert all(a != b for a, b in zip(mats, mats[1:])) and set(mats) <= {"barrier_red", "barrier_white"}
        else:
            assert 1.2 <= length <= 2.0 and 0.90 <= h <= 1.10 and item["parts"][0]["mat"] == "barricade_orange"
    for item, side in built("cone", 2000):
        assert 0.45 <= item["z1"] - item["z0"] <= 0.75 and 1 <= len(item["parts"]) <= 5
        assert {p["mat"] for p in item["parts"]} == {"cone_orange"}
    mats = collections.Counter()
    for item, side in built("litter", 2000):
        assert 3 <= len(item["parts"]) <= 12 and item["z0"] == 0.0
        for p in item["parts"]:
            assert p["sz"] >= 0.003 - 1e-12 and p["cz"] + p["sz"] / 2 >= 0.002 and p["cz"] - p["sz"] / 2 >= -1e-12
            mats[p["mat"]] += 1
    assert set(mats) == {"paper_white", "bag_kraft", "plastic_black", "plastic_orange", "pet_bottle", "aluminium",
                         "timber", "rebar"}
    for kind in X.ADDED_KINDS:
        for item, side in built(kind, 50, 9000):
            assert all(p["cz"] + p["sz"] / 2 >= 0.002 for p in item["parts"])     # every top 2 mm above the slab


def test_low_pose_boxes():
    # 1000 worker_low items: every box 0.85 to 1.5 m high and 0.6 to 1.4 m deep along the facing; every segment box
    # at or above the floor (z0 equals floor_top within 1e-9 m); the lowest point of the kneeling knee's box within
    # 2 mm of the floor; bending wrists lie lower than the knees; the kneeling crown between 0.70 S and 0.80 S
    subs = collections.Counter()
    for item, side in built("worker_low", 1000):
        depth, _, height = extent(side)
        assert 0.85 <= item["z1"] - item["z0"] <= 1.5 and 0.6 <= depth <= 1.4 and abs(height - item["z1"]) <= 1e-9
        assert abs(item["z0"]) <= 1e-9 and all(p["lz"] - p["sz"] / 2 >= -1e-9 for p in side.local)
        sub, sizes = side.spec["sub"], side.sizes
        joints = X.low_pose_joints(sub, sizes)
        S = sizes["H"] - 0.035
        if sub == "bending":
            assert all(joints[f"wrist_{s}"][2] < joints[f"knee_{s}"][2] for s in "lr")
        else:
            legs = [p for p in side.local if p["mat"] == side.spec["trousers"]]
            assert 0.0 <= min(p["lz"] - p["sz"] / 2 for p in legs) <= 0.002 + 1e-9
            assert abs(joints["knee_r"][2] - (sizes["legD"] / 2 + 0.002)) <= 1e-12
            assert 0.70 <= joints["crown"][2] / S <= 0.80
        assert list(side.sizes) == ["H", "legW", "legD", "legGap", "tW", "tD", "aW", "aD", "rh", "hh", "rim"]
        subs[sub] += 1
    assert min(subs.values()) > 400


def centre_of_mass(j, sizes) -> float:
    """The u of the whole-body centre of mass from Winter's segment masses and centres (table 4.1), both sides."""
    def at(a, b, f):
        return a[0] + f * (b[0] - a[0])
    u = 0.0
    for s in "lr":
        u += MASSES["foot"] * at(j[f"ankle_{s}"], j[f"toe_{s}"], 0.5)
        u += MASSES["shank"] * at(j[f"knee_{s}"], j[f"ankle_{s}"], 0.433)
        u += MASSES["thigh"] * at(j[f"hip_{s}"], j[f"knee_{s}"], 0.433)
        u += MASSES["upper_arm"] * at(j[f"shoulder_{s}"], j[f"elbow_{s}"], 0.436)
        u += MASSES["forearm"] * at(j[f"elbow_{s}"], j[f"wrist_{s}"], 0.430)
        u += MASSES["hand"] * j[f"wrist_{s}"][0]
    u += MASSES["head"] * at(j["chin"], j["crown"], 0.5) + MASSES["trunk"] * at(j["pelvis"], j["neck"], 0.5)
    return u


def test_low_pose_balance():
    # the whole-body centre of mass from the segment masses and centres of Winter (2009, table 4.1) projects inside
    # the span of the floor contacts along u (heel to toes when bending; rear toes to front toes when kneeling)
    assert abs(2 * sum(MASSES[k] for k in ("foot", "shank", "thigh", "upper_arm", "forearm", "hand"))
               + MASSES["head"] + MASSES["trunk"] - 1.0) <= 1e-12
    for item, side in built("worker_low", 300):
        j = X.low_pose_joints(side.spec["sub"], side.sizes)
        u = centre_of_mass(j, side.sizes)
        if side.spec["sub"] == "bending":
            lo, hi = min(j["heel_l"][0], j["heel_r"][0]), max(j["toe_l"][0], j["toe_r"][0])
        else:
            lo, hi = j["toe_r"][0], j["toe_l"][0]                  # the rear (kneeling) leg is r, the front l
        assert lo < u < hi, (side.spec["sub"], lo, u, hi)


def test_dirt_slabs():
    # every slab of the scene gets a level 0, 1 or 2; the same seeds give the same map, another clutter seed another
    scene = clutter_scene(0)
    slabs = sorted(e.id for e in scene.elements if e.role == "slab")
    maps = [X.dirt_slabs(scene, seed, CLUTTER_SCENE_SEED) for seed in range(20)]
    assert all(sorted(m) == slabs and set(m.values()) <= {0, 1, 2} for m in maps)
    assert X.dirt_slabs(scene, 3, CLUTTER_SCENE_SEED) == maps[3] and len({tuple(m.values()) for m in maps}) > 5
    assert {v for m in maps for v in m.values()} == {0, 1, 2}
    root = jsnum.seed_for(jsnum.seed_for(jsnum.seed_for(CLUTTER_SCENE_SEED, "clutter_extra"), 3), "dirt")
    assert maps[3][9] == jsnum.integer(jsnum.mulberry32(jsnum.seed_for(root, 9)), 0, 3)


def test_added_follow_the_browser_storeys():
    # a storey the browser skips (low_headroom, no_floor) and density 0 get no added item
    for seed in range(20):
        _, _, browser, added = draw(2, CONCRETE, (), seed=seed, density=3)
        assert browser.per_storey[0]["skipped"] == "low_headroom"
        assert added.items and all(it["storey"] == 1 for it in added.items)
        assert added.per_storey[0]["skipped"] == "low_headroom" and added.per_storey[0]["counts"] == {}
        _, _, browser, added = draw(0, ["starter_bars", "concrete"], (), seed=seed, density=3)
        assert browser.per_storey[1]["skipped"] == "no_floor" and all(it["storey"] == 0 for it in added.items)
        _, _, browser, added = draw(0, CONCRETE, (), seed=seed, density=0)
        assert browser.items == [] and added.items == []
