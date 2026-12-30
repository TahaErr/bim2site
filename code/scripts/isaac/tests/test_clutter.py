"""M3 Tasks 3 and 4: clutter.py, the port of the browser simulator's site content placement (clutter.js), checked
against clutter.js in node through node/clutter_ref.mjs and by the placement rules on synthetic scenes. Task 3's
tests select bucket, debris and cable_reel; Task 4's take every kind, the prop fields and the page's call
(page_layout) on the base scene, the generator's draws and the reference draws of the base dataset."""
import collections
import math
import os
import subprocess
import types

import pytest

import clutter
import frame_ref
import jsnum
import parts
import paths as P
import scene_pkg
import states
from conftest import (CLUTTER_KEEP_OUT, CLUTTER_MIXED, CLUTTER_SCENE_SEED, FROZEN_PREFIXES, NEEDS_SCENE,
                      NODE_MAX_BYTES, NODE_VERSION, ClutterCase, clutter_cases, clutter_scene, needs_dataset,
                      needs_node, node_bytes, run_node, scene_json)

KINDS = ["bucket", "debris", "cable_reel"]
CONCRETE = ["concrete", "concrete"]


def layout_of(scene, requested=CONCRETE, mixed=(), scene_seed=CLUTTER_SCENE_SEED, **opts):
    """clutter.clutter_layout of scene in the draw (requested, mixed, scene_seed) with opts and kinds KINDS."""
    eff = states.effective_for_draw(scene.elements, len(scene.storeys), list(requested), list(mixed), scene_seed)
    return clutter.clutter_layout(scene, eff, {"kinds": KINDS, **opts})


@needs_node
def test_raw_layout_matches_node(tmp_path):
    # clutter_cases(kinds): three synthetic two-storey scenes, a 30 x 20 m level slab with a 2 x 3 m hole beside a
    # second level slab sharing a seam, a slab lowered 0.1 m, a canopy slab 1.5 m above the floor, four columns, a wall,
    # a ceiling slab with a beam under it, and on the third scene a soffit 1.9 m above the floor; seeds 0 to 59 at
    # densities 0, 0.6, 1.5, "3" and None; densities 50 and 60 on seeds 0 to 4; keep-out discs with and without a
    # storey and firstId 1000 and 1.5 on seeds 0 to 9 at density 1.5; and cases with kinds and excludeKinds (an
    # unknown name among them), onlyStoreys, and skipPropStoreys holding a storey without a prop element (skipped
    # shoring_not_in_scene) and one whose prop element exists names; the request and response files stay below 20 MB
    # together (asserted)
    cases = list(clutter_cases(kinds=KINDS))
    ref = run_node("clutter_ref.mjs", {"cases": [c.node_case() for c in cases]}, tmp_path)
    assert ref["node"] == NODE_VERSION and all(ref[k].startswith(v) for k, v in FROZEN_PREFIXES.items())
    differ = []
    skipped, placed = collections.Counter(), collections.Counter()
    for i, (case, want) in enumerate(zip(cases, ref["results"], strict=True)):
        got = clutter.clutter_layout(case.scene, case.eff, case.opts)
        same = (got.items == want["items"] and {str(k): v for k, v in got.per_storey.items()} == want["perStorey"]
                and (got.seed, got.scene_seed) == (want["seed"], want["sceneSeed"]))
        if not same:
            differ.append(i)
        skipped.update(r["skipped"] for r in want["perStorey"].values())
        placed.update(it["kind"] for it in want["items"])
    assert differ == [], f"{len(differ)} of {len(cases)} cases differ, the first {cases[differ[0]].node_opts}"
    assert node_bytes(tmp_path) < NODE_MAX_BYTES
    # the cases reach the skip reasons of their scenes and place every kind
    assert {"not_selected", "low_headroom", "shoring_not_in_scene"} <= set(skipped) and set(placed) == set(KINDS)


def test_option_reading():
    # density None and NaN read as 1.5, "3" as 3, 60 as 50; density 0 places nothing and leaves counts {};
    # unknown kinds are dropped; firstId 1.5 falls back to len(elements); a disc with r 0 or a NaN x is dropped
    scene = clutter_scene(0)
    eff = states.effective_for_draw(scene.elements, 2, CONCRETE, [], CLUTTER_SCENE_SEED)

    def read(**opts):
        return clutter.read_options(scene, eff, opts)
    assert [read(density=d)["density"] for d in (None, math.nan, "3", 60, 0, -1, "x")] == [1.5, 1.5, 3, 50, 0, 0, 1.5]
    assert read(kinds=["bucket", "nope", 3])["kinds"] == {"bucket"} and read()["kinds"] == set(clutter.CLUTTER_KINDS)
    assert read(kinds=KINDS, excludeKinds=["debris", 7])["kinds"] == {"bucket", "cable_reel"}
    assert read(firstId=1.5)["first_id"] == len(scene.elements) == 13 and read(firstId=1000.0)["first_id"] == 1000
    assert read(firstId=True)["first_id"] == 13 and read(onlyStoreys=["1", 0])["only_storeys"] == {0, 1}
    discs = read(keepOut=CLUTTER_KEEP_OUT)["keep_out"]
    assert discs == [{"storey": 0, "x": 15.0, "y": 10.0, "r": 3.0}, {"storey": None, "x": 35.0, "y": 5.0, "r": 2.0},
                     {"storey": None, "x": 30.0, "y": 10.0, "r": 1.0}]
    assert read(keepOut=[{"x": math.nan, "y": 0.0, "r": 1.0}])["keep_out"] == []
    assert [read(**({} if s is None else {"seed": s}))["seed"] for s in (None, "7", math.inf)] == [0, 7, 0]
    assert read(seed=None)["seed"] == 0                                 # Number(null) is 0
    assert read()["scene_seed"] == CLUTTER_SCENE_SEED and read(sceneSeed="abc")["scene_seed"] == "abc"
    empty = layout_of(scene, density=0)
    assert empty.items == [] and all(r["counts"] == {} and r["skipped"] is None for r in empty.per_storey.values())
    assert [r["floor_m2"] for r in empty.per_storey.values()] == [794.0, 800.0]
    assert layout_of(scene, density=60, seed=1).per_storey == layout_of(scene, density=50, seed=1).per_storey


def test_skip_reasons():
    # perStorey[k].skipped is "not_selected" (onlyStoreys), "no_floor_top", "no_floor", "low_headroom" (soffit
    # 1.9 m above floor_top) and "shoring_not_in_scene" (a skipPropStoreys storey without a prop element, which a prop
    # element of that storey named in exists turns into a placed storey) on the storeys built for each
    scene = clutter_scene(0)
    assert [r["skipped"] for r in layout_of(scene, onlyStoreys=[1]).per_storey.values()] == ["not_selected", None]
    no_top = scene._replace(storeys=[scene.storeys[0], {k: v for k, v in scene.storeys[1].items() if k != "floor_top"}])
    assert layout_of(no_top).per_storey[1]["skipped"] == "no_floor_top"
    # storey 0 starter_bars: its slab above is not cast, so storey 1 has no floor (floor[1] False)
    assert layout_of(scene, ["starter_bars", "concrete"]).per_storey[1]["skipped"] == "no_floor"
    no_slab = scene._replace(elements=tuple(e for e in scene.elements if e.id != 9))
    assert layout_of(no_slab).per_storey[1] == {"floor_m2": 0, "target": 0, "counts": {}, "placed": 0, "tries": 0,
                                                "props": 0, "skipped": "no_floor"}
    low = layout_of(clutter_scene(2)).per_storey[0]
    assert low["skipped"] == "low_headroom" and low["floor_m2"] == 794.0 and low["counts"] == {}
    upper = ["concrete", "starter_bars"]               # storey 1's page prop (role other) exists only when named
    assert [r["skipped"] for r in layout_of(scene, upper, skipPropStoreys=[0, 1]).per_storey.values()] == [
        "shoring_not_in_scene", "shoring_not_in_scene"]
    named = layout_of(scene, upper, skipPropStoreys=[0, 1], exists=[12], density=3)
    assert [r["skipped"] for r in named.per_storey.values()] == ["shoring_not_in_scene", None]
    assert named.per_storey[1]["placed"] > 0


# independent plan geometry for the rule checks (not clutter.py's)

def corners(o) -> list:
    """The four corners of the obb o, counter-clockwise."""
    ax, ay, bx, by = o["a"] * o["ux"], o["a"] * o["uy"], -o["b"] * o["uy"], o["b"] * o["ux"]
    return [(o["cx"] - ax - bx, o["cy"] - ay - by), (o["cx"] + ax - bx, o["cy"] + ay - by),
            (o["cx"] + ax + bx, o["cy"] + ay + by), (o["cx"] - ax + bx, o["cy"] - ay + by)]


def point_segment(p, a, b) -> float:
    """The distance from the point p to the segment a b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
    return math.hypot(a[0] + t * dx - p[0], a[1] + t * dy - p[1])


def edges(poly) -> list:
    return [(poly[i - 1], poly[i]) for i in range(len(poly))]


def inside(p, poly) -> bool:
    """Whether p lies in the convex counter-clockwise polygon poly (its border included)."""
    return all((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0 for a, b in edges(poly))


def segments_cross(a, b, c, d) -> bool:
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return side(a, b, c) * side(a, b, d) <= 0 and side(c, d, a) * side(c, d, b) <= 0


def poly_segment(poly, a, b) -> float:
    """The distance from the convex polygon poly (filled) to the segment a b."""
    if inside(a, poly) or inside(b, poly) or any(segments_cross(a, b, p, q) for p, q in edges(poly)):
        return 0.0
    return min([point_segment(p, a, b) for p in poly]
               + [point_segment(x, p, q) for x in (a, b) for p, q in edges(poly)])


def poly_poly(P, Q) -> float:
    """The distance between two filled convex polygons (0 when one holds a corner of the other)."""
    if any(inside(p, Q) for p in P) or any(inside(q, P) for q in Q):
        return 0.0
    return min(poly_segment(P, a, b) for a, b in edges(Q))


def point_poly(p, poly) -> float:
    return 0.0 if inside(p, poly) else min(point_segment(p, a, b) for a, b in edges(poly))


def on_floor(scene, k, ft, x, y) -> bool:
    """Whether (x, y) lies on a slab of storey k whose top is within 0.30 m of ft (outer ring minus holes)."""
    def in_ring(r):
        c = False
        for (xj, yj), (xi, yi) in edges(r):
            if (yi > y) != (yj > y) and x < xj + (y - yj) * (xi - xj) / (yi - yj):
                c = not c
        return c
    return any(e.role == "slab" and e.storey == k and abs(e.z1 - ft) <= 0.30 and in_ring(e.footprint)
               and not any(in_ring(h) for h in e.holes) for e in scene.elements)


def real_edges(scene, k, ft) -> list:
    """The edges of storey k's floor slabs that are real along their whole length: no inner point, sampled every
    0.01 m, has floor 0.05 m beyond it (away from its slab). An edge with a seam on part of it is left out."""
    out = []
    for e in scene.elements:
        if e.role != "slab" or e.storey != k or abs(e.z1 - ft) > 0.30:
            continue
        for ri, ring in enumerate((e.footprint, *e.holes)):
            ccw = sum(xa * yb - xb * ya for (xa, ya), (xb, yb) in edges(ring)) > 0
            for a, b in edges(ring):
                length = math.hypot(b[0] - a[0], b[1] - a[1])
                nx, ny = (b[1] - a[1]) / length, (a[0] - b[0]) / length
                if not ccw:
                    nx, ny = -nx, -ny
                if ri > 0:
                    nx, ny = -nx, -ny
                n = int(length / 0.01)
                points = [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(1, n)]
                if not any(on_floor(scene, k, ft, x + 0.05 * nx, y + 0.05 * ny) for x, y in points):
                    out.append((a, b))
    return out


def test_items_keep_their_rules():
    # 200 seeds at density 3: every item obb at least 0.05 m from every other, 0.25 m from every obstacle box and
    # canopy slab overlapping its height band, outside every keep-out disc of its storey, z1 <= soffit - 0.10 + 1e-9,
    # each floor edge within 0.30 m of it a seam; ids are firstId + i in order
    for variant, requested, mixed in ((0, CONCRETE, ()), (1, ["stripping", "concrete"], [{"share": 0.5}, None])):
        scene = clutter_scene(variant)
        eff = states.effective_for_draw(scene.elements, 2, requested, mixed, CLUTTER_SCENE_SEED)
        real = {k: real_edges(scene, k, st["floor_top"]) for k, st in enumerate(scene.storeys)}
        assert len(real[0]) == 12 and len(real[1]) == 4      # slab 0: 2 + 4 hole edges, slab 1: 3, slab 2: 3
        canopy = scene.elements[3]
        boxes = []
        for e in scene.elements:
            if e.role == "slab" or not states.element_exists(e, eff):
                continue
            state = states.state_of_element(e, eff)
            ob = parts.obstacle_of(e, jsnum.at(scene.storeys, e.storey), "none" if state is None else state,
                                   states.ceiling_above(eff, e.storey), CLUTTER_SCENE_SEED)
            if ob is not None:
                boxes.append((corners(ob.obb), ob.z0, ob.z1))
        count = 0
        for seed in range(200):
            lay = clutter.clutter_layout(scene, eff, {"kinds": KINDS, "seed": seed, "density": 3,
                                                      "keepOut": [{"storey": 0, "x": 15.0, "y": 10.0, "r": 3.0}]})
            assert [it["id"] for it in lay.items] == list(range(13, 13 + len(lay.items)))
            for it in lay.items:
                k, poly = it["storey"], corners(it["obb"])
                st = scene.storeys[k]
                ceil = st["soffit"] - 0.10                   # every storey here has a ceiling
                assert it["z1"] <= ceil + 1e-9 and it["z0"] >= st["floor_top"] - 1e-9
                top = min(it["z1"], ceil)
                for other in lay.items:
                    if other is not it and other["storey"] == k:
                        assert poly_poly(poly, corners(other["obb"])) >= 0.05 - 1e-9
                for box, z0, z1 in boxes:
                    if z0 < top - 0.005 and z1 > it["z0"] + 0.005:
                        assert poly_poly(poly, box) >= 0.25 - 1e-9
                if k == 0 and canopy.z0 < top - 0.005 and canopy.z1 > it["z0"] + 0.005:
                    assert poly_poly(poly, list(canopy.footprint)) >= 0.25 - 1e-9
                if k == 0:
                    assert point_poly((15.0, 10.0), poly) >= 3.0 - 1e-9
                for a, b in real[k]:
                    assert poly_segment(poly, a, b) >= 0.30 - 1e-9
                count += 1
        assert count > 1000


def test_grid_big_and_infinite():
    # a box over more than 4096 cells, at 2^20 cells or more from the origin, or with a non-finite bound goes to
    # the big list, and every query that touches it finds it; a query box with an infinite or NaN bound raises
    # neither OverflowError nor ValueError, visits the big list only and returns False without visiting the filled
    # cells (clutter.js:486-496); a finite query over more than max(64, filled cells) cells walks the filled cells
    g = clutter.Grid()
    g.insert("small", 0.5, 0.5, 1.5, 3.5)                           # cells (0, 0) to (0, 1)
    g.insert("wide", 0.0, 0.0, 130.0, 130.0)                        # 66 x 66 cells > 4096
    g.insert("far", 2.0 * 2 ** 20, 0.0, 2.0 * 2 ** 20 + 1.0, 1.0)  # cell 2^20 >= 1048575
    g.insert("nan", math.nan, 0.0, 1.0, 1.0)
    g.insert("inf", 0.0, 0.0, math.inf, 1.0)
    assert [w.item for w in g.big] == ["wide", "far", "nan", "inf"] and len(g.cells) == 2

    def visits(*box):
        seen = []
        assert g.query(*box, lambda it: seen.append(it)) is False
        return seen
    assert visits(500.0, 500.0, 501.0, 501.0) == ["wide", "far", "nan", "inf"]      # far from every filled cell
    assert visits(0.0, 0.0, 1.0, 1.0) == ["wide", "far", "nan", "inf", "small"]    # small once, in two cells
    for box in ((-math.inf, 0.0, 1.0, 1.0), (0.0, 0.0, math.nan, 1.0), (0.0, 0.0, 1.0, math.inf)):
        assert visits(*box) == ["wide", "far", "nan", "inf"]
    assert visits(-1000.0, -1000.0, 1000.0, 1000.0) == ["wide", "far", "nan", "inf", "small"]   # walks the cells
    assert g.query(0.0, 0.0, 1.0, 1.0, lambda it: it == "far") is True


class Recorder:
    """A random stream that records its draws (test_side_data's replays)."""
    def __init__(self, rng):
        self.rng, self.draws, self.spec_end = rng, [], 0

    def __call__(self):
        value = self.rng()
        self.draws.append(value)
        return value


def install_recorders(monkeypatch) -> dict:
    """Make every jsnum.mulberry32 stream a Recorder and wrap every builder of clutter.BUILDERS, so that each placed
    item's spec draws and the make draws of its accepted try can be replayed; returns {id of a make's local list:
    (recorder, start, end, local)} for the makes on a layout's streams."""
    real_stream = jsnum.mulberry32
    monkeypatch.setattr(jsnum, "mulberry32", lambda seed: Recorder(real_stream(seed)))
    made = {}
    for kind, b in list(clutter.BUILDERS.items()):
        def spec(rng, b=b):                     # records on the layout's streams, not on build_item's replay
            value = b.spec(rng)
            if isinstance(rng, Recorder):
                rng.spec_end = len(rng.draws)
            return value

        def make(rng, sp, b=b):
            start = len(rng.draws) if isinstance(rng, Recorder) else None
            local, sizes = b.make(rng, sp)
            if start is not None:
                made[id(local)] = (rng, start, len(rng.draws), local)
            return local, sizes
        monkeypatch.setitem(clutter.BUILDERS, kind, b._replace(spec=spec, make=make))
    return made


def check_sides(lay, scene, made) -> collections.Counter:
    """For every item of lay: frame_parts of side.local at (side.x, side.y, side.yaw) on its storey's floor_top gives
    its parts, obb, z0 and z1, compared with ==; build_item at the same point and yaw, from a stream that replays the
    item's spec draws and the make draws of its accepted try, gives the same item and side (a prop field, which only
    the placement builds, is left out of the replay). Returns the items checked by kind."""
    assert sorted(lay.side) == [it["id"] for it in lay.items]
    checked = collections.Counter()
    for it in lay.items:
        side, zb = lay.side[it["id"]], scene.storeys[it["storey"]]["floor_top"]
        assert clutter.frame_parts(side.local, side.x, side.y, side.yaw, zb) == {
            k: it[k] for k in ("obb", "z0", "z1", "parts")}
        assert set(side.sizes) and isinstance(side.spec, dict)
        if it["kind"] != "prop_field":
            rec, start, end, _ = made[id(side.local)]
            replay = iter(rec.draws[:rec.spec_end] + rec.draws[start:end])
            item, again = clutter.build_item(it["kind"], lambda: next(replay), side.x, side.y, side.yaw, zb)
            assert item == {**it, "id": None, "storey": None} and again == side
        checked[it["kind"]] += 1
    return checked


def test_side_data(monkeypatch):
    # for every item: frame_parts of side.local at (side.x, side.y, side.yaw) on its storey's floor_top gives its
    # parts, obb, z0 and z1, compared with ==; build_item at the same point and yaw gives the same item and side
    # (from a stream that replays the item's spec draws and the make draws of its accepted try, recorded here)
    made = install_recorders(monkeypatch)
    scene = clutter_scene(1)
    n = 0
    for seed in range(20):
        lay = layout_of(scene, ["stripping", "concrete"], [{"share": 0.5}, None], seed=seed, density=3)
        n += sum(check_sides(lay, scene, made).values())
    assert n > 100


# Beyond the brief: clutter.py's public tables against clutter.js's, and the oracle's refusals

def plain(value):
    """value with every read-only mapping as a dict and every tuple as a list, at every depth (JSON's shapes)."""
    if isinstance(value, (dict, types.MappingProxyType)):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


@needs_node
def test_constants_match_node(tmp_path):
    ref = run_node("clutter_ref.mjs", {"cases": [{"fn": "constants"}]}, tmp_path)["results"][0]
    assert sorted(ref) == sorted(["CLUTTER_KINDS", "MATERIAL_SUBKINDS", "KIND_TR", "KIND_CLS", "WEIGHTS",
                                  "CLUTTER_PARAMS", "MAT_RGB", "MAT_COLORS", "MATS"])
    assert {name: plain(getattr(clutter, name)) for name in ref} == ref
    assert len(clutter.MATS) == 53 and clutter.MAT_COLORS["plastic_orange"] == "#eb6b14"
    assert node_bytes(tmp_path) < NODE_MAX_BYTES


@needs_node
def test_clutter_ref_refuses_and_writes_nothing(tmp_path):
    # an unknown case, a twin scene and a raw case with five arguments each stop node before it writes a response
    twin = {**scene_json(clutter_scene(0)), "source": {"twin": {"of": "x"}}}
    for case in ({"fn": "noSuchCase", "args": []}, {"fn": "raw", "args": [twin, CONCRETE, [], 1, [], {}]},
                 {"fn": "raw", "args": [twin, CONCRETE, [], 1, []]}):
        with pytest.raises(subprocess.CalledProcessError):
            run_node("clutter_ref.mjs", {"cases": [case]}, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["request-0.json", "request-1.json", "request-2.json"]


# M3 Task 4: every kind, the prop fields and the page's call

ALL_SCENES = ((0, CONCRETE, ()), (1, ["stripping", "concrete"], [CLUTTER_MIXED, None]), (2, CONCRETE, ()))
FIELD_DRAW = (["formwork_deck", "concrete"], (), (9, 10))   # storey 0 under its slab formwork, slab 9 and beam 10 named
WORKER_SIZES = ["H", "legW", "legD", "legGap", "tW", "tD", "aW", "aD", "rh", "hh", "rim"]


def compare_raw(cases, tmp_path) -> collections.Counter:
    """Every case's clutter_layout against node's raw case (items, perStorey, seed and scene seed, compared with ==);
    returns the items by kind."""
    ref = run_node("clutter_ref.mjs", {"cases": [c.node_case() for c in cases]}, tmp_path)
    assert ref["node"] == NODE_VERSION and all(ref[k].startswith(v) for k, v in FROZEN_PREFIXES.items())
    differ, kinds = [], collections.Counter()
    for i, (case, want) in enumerate(zip(cases, ref["results"], strict=True)):
        got = clutter.clutter_layout(case.scene, case.eff, case.opts)
        if not (got.items == want["items"] and {str(k): v for k, v in got.per_storey.items()} == want["perStorey"]
                and (got.seed, got.scene_seed) == (want["seed"], want["sceneSeed"])):
            differ.append(i)
        kinds.update(it["kind"] for it in want["items"])
    assert differ == [], f"{len(differ)} of {len(cases)} cases differ, the first {cases[differ[0]].node_opts}"
    assert node_bytes(tmp_path) < NODE_MAX_BYTES
    return kinds


@needs_node
def test_all_kinds_match_node(tmp_path):
    # Task 3's scenes with every kind, seeds 0 to 19, densities 0.6, 1.5 and 3: equal to node's raw case; the request
    # and response files below 20 MB together (asserted)
    cases = [ClutterCase(clutter_scene(variant), tuple(requested), tuple(mixed), CLUTTER_SCENE_SEED, (),
                         {"seed": seed, "density": density})
             for variant, requested, mixed in ALL_SCENES for seed in range(20) for density in (0.6, 1.5, 3)]
    kinds = compare_raw(cases, tmp_path)
    assert set(kinds) == set(clutter.CLUTTER_KINDS) - {"prop_field"}


def test_side_data_all_kinds(monkeypatch):
    # test_side_data on Task 3's scenes with every kind and on the prop-field case; a worker's side.sizes holds H,
    # legW, legD, legGap, tW, tD, aW, aD, rh, hh and rim, and the highest part top of its side.local equals H within
    # 1e-12
    made = install_recorders(monkeypatch)
    checked = collections.Counter()
    for variant, requested, mixed in ALL_SCENES:
        scene = clutter_scene(variant)
        for seed in range(6):
            lay = clutter.clutter_layout(scene, states.effective_for_draw(scene.elements, 2, requested, list(mixed),
                                                                          CLUTTER_SCENE_SEED),
                                         {"seed": seed, "density": 3})
            checked += check_sides(lay, scene, made)
            for it in lay.items:
                if it["kind"] == "worker":
                    side = lay.side[it["id"]]
                    assert list(side.sizes) == WORKER_SIZES
                    top = max(p["lz"] + p["sz"] / 2 for p in side.local)
                    assert abs(top - side.sizes["H"]) <= 1e-12
    scene = clutter_scene(0)
    requested, mixed, exists = FIELD_DRAW
    eff = states.effective_for_draw(scene.elements, 2, requested, list(mixed), CLUTTER_SCENE_SEED)
    for seed in range(10):
        checked += check_sides(clutter.clutter_layout(scene, eff, {"seed": seed, "density": 1.5,
                                                                   "exists": list(exists)}), scene, made)
    assert set(checked) == set(clutter.CLUTTER_KINDS) and min(checked.values()) >= 5


@needs_node
def test_prop_field_matches_node(tmp_path):
    # a formwork_deck storey under upper slabs and beams that exists names, skipPropStoreys empty, 40 seeds: one to
    # three fields per storey, their props and the items placed round them equal to node's
    requested, mixed, exists = FIELD_DRAW
    scene = clutter_scene(0)
    cases = [ClutterCase(scene, tuple(requested), mixed, CLUTTER_SCENE_SEED, exists, {"seed": seed, "density": 1.5})
             for seed in range(40)]
    kinds = compare_raw(cases, tmp_path)
    assert kinds["prop_field"] >= 20 and len(kinds) >= 6
    for case in cases:
        lay = clutter.clutter_layout(case.scene, case.eff, case.opts)
        assert 1 <= lay.per_storey[0]["counts"]["prop_field"] <= 3 and lay.per_storey[1]["skipped"] == "no_floor"
        fields = [it for it in lay.items if it["kind"] == "prop_field"]
        assert lay.per_storey[0]["props"] == sum(len(lay.side[it["id"]].sizes["props"]) for it in fields)
        assert all(len(it["parts"]) == 5 * len(lay.side[it["id"]].sizes["props"]) and it["cls"] == "prop"
                   for it in fields)


def base_package():
    return scene_pkg.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))


def node_draw(scene_draw) -> dict:
    """A scene_draw (frame_ref's record) as the draw of clutter_ref.mjs's page case."""
    return {"requested": scene_draw["requested"], "mixed": scene_draw["mixed"], "seeds": scene_draw["seeds"],
            "clutter": {"density": scene_draw["clutter_density"]}}


def draw_eff(pkg, scene_draw):
    return states.effective_for_draw(pkg.elements, len(pkg.meta["storeys"]), scene_draw["requested"],
                                     scene_draw["mixed"], scene_draw["seeds"]["geometry"])


def compare_pages(pkg, scene_draws, tmp_path) -> list:
    """page_layout of each scene_draw against node's page case: the whole layout and the props; returns the
    PageLayouts."""
    path = P.check_allowed(os.path.join(pkg.folder, "scene.json"))
    ref = run_node("clutter_ref.mjs", {"cases": [{"fn": "page", "args": [path, node_draw(d)]} for d in scene_draws]},
                   tmp_path)
    pages, differ = [], []
    for i, (d, want) in enumerate(zip(scene_draws, ref["results"], strict=True)):
        page = clutter.page_layout(pkg, draw_eff(pkg, d), d)
        lay = page.layout
        props = [[k, p.id, p.x, p.y, p.z0, p.z1] for k, p in page.props]
        if not (lay.items == want["items"] and {str(k): v for k, v in lay.per_storey.items()} == want["perStorey"]
                and (lay.seed, lay.scene_seed) == (want["seed"], want["sceneSeed"]) and props == want["props"]):
            differ.append(i)
        pages.append(page)
    assert differ == [], f"{len(differ)} of {len(scene_draws)} draws differ, the first index {differ[0]}"
    assert node_bytes(tmp_path) < NODE_MAX_BYTES
    return pages


DEFAULT_DRAW = {"seeds": {"geometry": 20261129, "plywood": 20261129, "clutter": 1}, "clutter_density": 1.5,
                "requested": ["concrete"] * 6, "mixed": [None] * 6}


@needs_node
@NEEDS_SCENE
def test_page_default_draw(tmp_path):
    # every storey concrete, seeds {"geometry": 20261129, "plywood": 20261129, "clutter": 1}, density 1.5
    pkg = base_package()
    lay = clutter.page_layout(pkg, draw_eff(pkg, DEFAULT_DRAW), DEFAULT_DRAW).layout
    assert collections.Counter(i["kind"] for i in lay.items) == {
        "panel_stack": 9, "material_stack": 15, "timber_stack": 5, "worker": 7, "wheelbarrow": 4, "bucket": 2,
        "debris": 5, "cable_reel": 1}
    assert sum(r["target"] for r in lay.per_storey.values()) == 48
    assert sum(r["tries"] for r in lay.per_storey.values()) == 113
    assert sum(len(i["parts"]) for i in lay.items) == 596
    # and the whole layout, props included, equals node's page case
    compare_pages(pkg, [DEFAULT_DRAW], tmp_path)


@needs_node
@NEEDS_SCENE
def test_generator_draws_match_node(tmp_path):
    # node's drawFor with config {seed 4242, chosen [0, 5], combinations states.enumerate_combinations(6, "realistic")}
    # over every second of the 163 combinations, draw 0 (82 draws): page_layout equals node's page case of the draw
    combos = [list(c) for c in states.enumerate_combinations(6, "realistic")]
    assert len(combos) == 163
    config = {"seed": 4242, "chosen": [0, 5], "combinations": combos}
    draws = run_node("clutter_ref.mjs", {"cases": [{"fn": "drawFor", "args": [config, 6, c, 0]}
                                                   for c in range(0, 163, 2)]}, tmp_path)["results"]
    scene_draws = [{"seeds": d["seeds"], "clutter_density": d["clutter"]["density"], "requested": d["requested"],
                    "mixed": d["mixed"]} for d in draws]
    assert len(scene_draws) == 82
    pages = compare_pages(base_package(), scene_draws, tmp_path)
    assert sum(len(p.layout.items) for p in pages) > 1000 and any(p.props for p in pages)


@needs_node
@NEEDS_SCENE
@needs_dataset("gercekci-v2")
def test_reference_draws_match_node(tmp_path):
    # frame_ref.M2_DRAWS plus c022_d02 and c040_d02, scene_draw from frame_ref.select_draws: equal to node; the
    # items of the 24 M2 draws number 51, 81, 56, 87, 77, 64, 72, 31, 78, 29, 45, 59, 18, 36, 27, 36, 33, 23, 24,
    # 61, 12, 33, 11 and 11 in M2_DRAWS order (data.md section 4); the first item id is 934 without page props and
    # 1320 with the 386 props of a formwork_deck storey
    keys = [*frame_ref.M2_DRAWS, "c022_d02", "c040_d02"]
    records = frame_ref.select_draws(os.path.join(P.DATASETS_DIR, "gercekci-v2"), keys)
    first = {}
    for r in records:
        first.setdefault(r["draw"], r["scene_draw"])
    pages = compare_pages(base_package(), [first[k] for k in keys], tmp_path)
    assert [len(p.layout.items) for p in pages[:24]] == [51, 81, 56, 87, 77, 64, 72, 31, 78, 29, 45, 59, 18, 36, 27,
                                                        36, 33, 23, 24, 61, 12, 33, 11, 11]
    for page in pages:
        assert page.layout.items[0]["id"] == page.first_id == (1320 if page.props else 934)
        assert len(page.props) in (0, 386)


@NEEDS_SCENE
def test_page_props_are_draw_parts_props():
    # for a formwork_deck draw, page_layout's props equal parts.draw_parts(pkg, eff).props in ids, x, y, z0 and z1
    pkg = base_package()
    draw = {**DEFAULT_DRAW, "requested": ["concrete"] * 3 + ["formwork_deck"] + ["empty"] * 2}
    eff = draw_eff(pkg, draw)
    page = clutter.page_layout(pkg, eff, draw)
    want = [(p.id, p.x, p.y, p.z0, p.z1) for p in parts.draw_parts(pkg, eff).props]
    assert [(p.id, p.x, p.y, p.z0, p.z1) for _, p in page.props] == want and len(want) > 100
    assert {k for k, _ in page.props} == {3} and page.layout.per_storey[3]["skipped"] is None


@NEEDS_SCENE
def test_vehicle_disc():
    # a vehicle on storey 3 adds {storey 3, x, y, r 0.9} to keep_out and no item of storey 3 lies within it
    pkg = base_package()
    eff = draw_eff(pkg, DEFAULT_DRAW)
    without = clutter.page_layout(pkg, eff, DEFAULT_DRAW).layout
    near = [it for it in without.items if it["storey"] == 3]
    assert near
    x, y = near[0]["obb"]["cx"], near[0]["obb"]["cy"]           # where an item stood without the vehicle
    page = clutter.page_layout(pkg, eff, DEFAULT_DRAW, vehicle=(3, x, y))
    assert page.keep_out[-1] == {"storey": 3, "x": x, "y": y, "r": 0.9} and len(page.keep_out) == 2
    assert all(point_poly((x, y), corners(it["obb"])) >= 0.9 - 1e-9 for it in page.layout.items if it["storey"] == 3)
    assert page.layout.items != without.items


@NEEDS_SCENE
def test_page_layout_scene_and_seed():
    # page.scene holds pkg.elements and then the PageProps, page.opts is the dict given to clutter_layout (exists
    # included), and an eff whose scene_seed is not the draw's geometry seed is refused with ValueError
    pkg = base_package()
    draw = {**DEFAULT_DRAW, "requested": ["concrete"] * 3 + ["formwork_deck"] + ["empty"] * 2}
    eff = draw_eff(pkg, draw)
    page = clutter.page_layout(pkg, eff, draw)
    n = len(pkg.elements)
    assert page.scene.elements[:n] == pkg.elements
    assert all(isinstance(e, clutter.PageProp) for e in page.scene.elements[n:])
    assert [e.id for e in page.scene.elements[n:]] == list(range(n, n + len(page.props))) == page.opts["exists"]
    assert page.opts == {"seed": 1, "sceneSeed": 20261129, "density": 1.5, "firstId": n + len(page.props),
                         "keepOut": page.keep_out, "skipPropStoreys": [3], "exists": page.opts["exists"]}
    assert clutter.clutter_layout(page.scene, eff, page.opts) == page.layout
    prop = page.scene.elements[n]
    assert (prop.role, prop.prop, prop.footprint, prop.holes) == ("other", True, None, ())
    assert prop.obb == {"cx": page.props[0][1].x, "cy": page.props[0][1].y, "ux": 1, "uy": 0, "a": 0.08, "b": 0.08}
    other = states.effective_for_draw(pkg.elements, 6, draw["requested"], draw["mixed"], 7)
    with pytest.raises(ValueError, match="geometry seed"):
        clutter.page_layout(pkg, other, draw)
