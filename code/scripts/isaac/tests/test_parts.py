"""M2 Task 3: the part layout (parts), the port of stages.js's parts and app.js's buildParts, checked against node."""
import collections
import math
import os
import types

import numpy as np

import jsnum
import parts
import paths as P
import scene_pkg
import states
from conftest import NEEDS_SCENE, NODE_MAX_BYTES, element, needs_node, node_bytes, run_node

SEEDS = (20261129, 4000000000)             # the real-scene tests' scene seeds (M2 minor 105)
HALF_STATES = ("stripping_partial", "erection_partial")
HALF_FACES = (("+u",), ("-v", "+v"))


def storey(index=0, floor_top=0.0):
    """A scene.json storey record without its name, 3.6 m high: index, elevation, next_elevation, floor_top and
    soffit."""
    return {"index": index, "elevation": floor_top, "next_elevation": floor_top + 3.6, "floor_top": floor_top,
            "soffit": floor_top + 3.35}


def kinds(vp) -> collections.Counter:
    """The boxes of vp counted by their part field."""
    return collections.Counter(b.part for b in vp.boxes)


def rect(x0, y0, x1, y1) -> tuple:
    """The counter-clockwise ring of the rectangle [x0, x1] x [y0, y1], as (x, y) points."""
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def package(elements, storeys, bounds_min, bounds_max):
    """A scene package as parts reads it: elements, meta["storeys"], bounds_min and bounds_max."""
    return types.SimpleNamespace(elements=tuple(elements), meta={"storeys": list(storeys)},
                                 bounds_min=tuple(bounds_min), bounds_max=tuple(bounds_max))


def grid(lo, hi) -> list:
    """The page's prop grid along one axis: the running sums v += 1.2 from lo + 0.6 while v < hi."""
    out, v = [], lo + 0.6
    while v < hi:
        out.append(v)
        v += 1.2
    return out


def as_lists(x):
    """x with every tuple turned into a list, at every depth (a plan ring as JSON holds it)."""
    return [as_lists(v) for v in x] if isinstance(x, (list, tuple)) else x


def scene_json(el) -> dict:
    """el as the scene.json element record that stages.js reads: id, role, storey, z0, z1, obb, footprint and holes,
    with the plan rings as lists of [x, y] lists."""
    return {"id": el.id, "role": el.role, "storey": el.storey, "z0": el.z0, "z1": el.z1, "obb": el.obb,
            "footprint": as_lists(el.footprint), "holes": as_lists(el.holes)}


def nameless(rec) -> dict:
    """A storey record without its name field, as the node requests carry it."""
    return {k: v for k, v in rec.items() if k != "name"}


def js_parts(vp) -> dict:
    """vp as stages.js verticalParts returns it: boxes (face only on panels and soldiers), bars, top, and info when
    the element has parts."""
    boxes = [{k: v for k, v in b._asdict().items() if k != "face" or v is not None} for b in vp.boxes]
    out = {"boxes": boxes, "bars": [b._asdict() for b in vp.bars], "top": vp.top}
    if vp.info is not None:
        out["info"] = vp.info
    return out


def js_deck(plates, boxes) -> dict:
    """ceiling_formwork's output as stages.js ceilingFormwork returns it."""
    return {"plates": [{"id": p.id, "role": "slab", "ring": as_lists(p.ring), "holes": as_lists(p.holes), "z0": p.z0,
                        "z1": p.z1} for p in plates],
            "boxes": [{"role": "beam", **b._asdict()} for b in boxes]}


def test_synthetic_column():
    col = element(id=17, role="column", storey=0, z0=3.0, z1=6.0, obb=dict(cx=10, cy=5, ux=0.6, uy=0.8, a=0.3, b=0.2))
    st = storey(floor_top=3.0)
    f = parts.vertical_parts(col, st, "formwork", True, 20261129)
    assert kinds(f) == {"panel": 4, "soldier": 6, "clamp": 20} and f.top == 6
    assert f.boxes[0] == parts.Box(9.827993726811838, 5.126615090458653, 4.5, 0.6638904427643866,
                                   0.02508133021183312, 3, 0.9272952180016123, "panel", "+v")
    assert kinds(parts.vertical_parts(col, st, "formwork", False, 20261129)) == {"panel": 4, "soldier": 8, "clamp": 16}
    s = parts.vertical_parts(col, st, "starter_bars", False, 20261129)
    assert len(s.bars) == 11 and kinds(s) == {"tie": 12, "kicker": 1} and round(s.top, 4) == 3.6755
    assert len(parts.vertical_parts(col, st, "concrete", False, 20261129).bars) == 13
    half = parts.vertical_parts(col, st, "stripping_partial", True, 20261129, ("+u", "-v"))
    assert kinds(half) == {"panel": 2, "soldier": 3}
    cage = parts.vertical_parts(col, st, "erection_partial", True, 20261129, ("+u", "-v"))
    assert kinds(cage) == {"panel": 2, "soldier": 3, "tie": 24} and len(cage.bars) == 15

def test_wall_frame_turns():
    wall = element(id=42, role="wall", storey=0, z0=3.0, z1=6.0, obb=dict(cx=0, cy=0, ux=1, uy=0, a=0.1, b=2.0))
    f = parts.vertical_parts(wall, storey(floor_top=3.0), "formwork", False, 20261129)
    assert round(f.top, 4) == 5.7058 and kinds(f)["soldier"] == 28
    assert len(parts.vertical_parts(wall, storey(floor_top=3.0), "starter_bars", False, 20261129).bars) == 52

def test_layouts():
    assert [(round(u, 4), round(v, 4)) for u, v in parts.bar_layout(0.3, 0.2, 10, 0.04, 0.02)] == [
        (-0.25, -0.15), (0.25, -0.15), (0.25, 0.15), (-0.25, 0.15), (-0.0833, -0.15), (0.0833, -0.15),
        (-0.0833, 0.15), (0.0833, 0.15), (0.25, 0.0), (-0.25, 0.0)]
    assert len(parts.wall_bar_layout(2, 0.1, 0.18, 0.04, 0.02)) == 46

def test_ceiling_formwork_beam():
    # storeys 0 and 1, storey 0 "formwork_deck"; a storey-1 beam with obb ux 0, uy 1, a 0.15, b 3, z0 5.3, z1 6.0
    beam = element(5, "beam", 1, dict(cx=4.0, cy=2.0, ux=0.0, uy=1.0, a=0.15, b=3.0), z0=5.3, z1=6.0)
    els = [beam]
    eff = states.resolve_storeys(2, ["formwork_deck", "empty"])
    plates, boxes = parts.ceiling_formwork(els, 0, eff)
    assert [b.part for b in boxes] == ["deck_beam_bottom", "deck_beam_side", "deck_beam_side"]
    assert math.isclose(boxes[0].yaw, math.pi) and round(boxes[1].sz, 3) == 0.713
    assert plates == [] and {b.id for b in boxes} == {5}
    # with a storey-1 slab of z0 5.8 whose footprint holds the beam centre: side boxes 0.5 high, plate 5.784 to 5.805
    slab = element(6, "slab", 1, z0=5.8, z1=6.0, footprint=rect(0.0, -5.0, 8.0, 9.0))
    plates, boxes = parts.ceiling_formwork([beam, slab], 0, eff)
    assert [round(b.sz, 3) for b in boxes] == [0.021, 0.5, 0.5]
    assert [(p.id, round(p.z0, 3), round(p.z1, 3)) for p in plates] == [(6, 5.784, 5.805)]
    assert plates[0].ring is slab.footprint and plates[0].holes == ()      # the slab's own ring, not a copy
    # beyond the brief: the side forms sit 0.003 m outside the beam's long faces, at v = +(b + 0.0135) first
    assert [(round(b.cx, 4), round(b.cy, 4)) for b in boxes] == [(4.0, 2.0), (4.0, 1.8365), (4.0, 2.1635)]
    assert parts.ceiling_formwork([beam, slab], 0, states.resolve_storeys(2, ["formwork_cast", "concrete"])) == ([], [])

def test_prop_grid_running_sum():
    # synthetic floor and ceiling slabs of 30 x 3 m: the props' x values equal the running sums of x += 1.2 from
    # bounds_min[0] + 0.6, compared with ==
    floor = element(0, "slab", 0, z0=-0.2, z1=0.0, footprint=rect(0.0, 0.0, 30.0, 3.0))
    ceiling = element(1, "slab", 1, z0=3.0, z1=3.2, footprint=rect(0.0, 0.0, 30.0, 3.0))
    pkg = package([floor, ceiling], [storey(0, 0.0), storey(1, 3.2)], (0.0, 0.0, -0.2), (30.0, 3.0, 3.2))
    xs, ys = grid(0.0, 30.0), grid(0.0, 3.0)
    assert len(xs) == 25 and any(x != 0.6 + 1.2 * j for j, x in enumerate(xs))   # the sums drift from 0.6 + 1.2 j
    props = parts.prop_layout(pkg, 0, 2)
    assert [(p.x, p.y) for p in props] == [(x, y) for x in xs for y in ys]
    assert {(p.z0, p.z1) for p in props} == {(0.0, 3.0)}

def test_prop_layout_rules():
    # a 12 x 12 m floor slab with a 2 x 2 m hole and a column obb, a ceiling slab of z0 3.6 over half of it, and two
    # upper-storey beams that both lie within 0.05 m of one grid point, the first in element order with z0 3.2 and the
    # second with z0 3.0: every prop lies >= 0.3 m from the ring and the hole and >= 0.35 m from the column obb, under
    # the ceiling slab; the shared point gets z1 3.2 (the first beam), points near only the first beam 3.2, points
    # near only the second beam 3.0, and the rest 3.6; a ceiling lower than floor_top + 1.2 gives none; ids run from
    # first_id in grid order
    floor = element(0, "slab", 0, z0=-0.2, z1=0.0, footprint=rect(0.4, 0.4, 12.4, 12.4),
                    holes=(rect(4.4, 4.4, 6.4, 6.4),))
    column = element(1, "column", 0, dict(cx=3.0, cy=9.52, ux=1.0, uy=0.0, a=0.2, b=0.2), z0=0.0, z1=3.6)
    ceiling = element(2, "slab", 1, z0=3.6, z1=3.8, footprint=rect(0.4, 0.4, 6.2, 12.4))
    first = element(3, "beam", 1, dict(cx=1.8, cy=6.0, ux=0.0, uy=1.0, a=3.0, b=0.1), z0=3.2, z1=3.6)
    second = element(4, "beam", 1, dict(cx=1.8, cy=5.4, ux=1.0, uy=0.0, a=1.5, b=0.1), z0=3.0, z1=3.6)
    storeys = [storey(0, 0.0), storey(1, 3.6)]
    pkg = package([floor, column, ceiling, first, second], storeys, (0.0, 0.0, -0.2), (12.4, 12.4, 4.0))
    props = parts.prop_layout(pkg, 0, 50)
    for p in props:
        assert min(p.x - 0.4, 12.4 - p.x, p.y - 0.4, 12.4 - p.y) >= 0.3                         # the ring
        assert math.hypot(max(4.4 - p.x, 0, p.x - 6.4), max(4.4 - p.y, 0, p.y - 6.4)) >= 0.3    # the hole
        assert math.hypot(max(abs(p.x - 3.0) - 0.2, 0), max(abs(p.y - 9.52) - 0.2, 0)) >= 0.35   # the column
        assert p.x < 6.2 and p.z0 == 0.0                                                        # under the ceiling
    z1 = {(round(p.x, 6), round(p.y, 6)): p.z1 for p in props}
    assert z1.pop((1.8, 5.4)) == 3.2                                         # near both beams: the first one's z0
    assert [z1.pop((1.8, y)) for y in (3.0, 4.2, 6.6, 7.8, 9.0)] == [3.2] * 5   # near only the first beam
    assert z1.pop((3.0, 5.4)) == 3.0                                         # near only the second beam
    assert set(z1.values()) == {3.6} and len(props) == 29
    # the grid points that each rule removes (0.2 m from the ring, 0.2 m from the hole or inside it, 0.32 m from the
    # column, outside the ceiling) are missing, and the next ones (0.48 m from the column) are kept
    assert {(0.6, 3.0), (4.2, 5.4), (5.4, 6.6), (5.4, 5.4), (3.0, 9.0), (6.6, 3.0)}.isdisjoint(z1)
    assert {(3.0, 10.2), (4.2, 3.0), (5.4, 7.8)} <= set(z1)
    assert [p.id for p in props] == list(range(50, 79)) and [p.i for p in props] == list(range(45, 74))
    assert [(p.x, p.y) for p in props] == sorted((p.x, p.y) for p in props)                     # grid order
    low = element(2, "slab", 1, z0=1.1, z1=1.3, footprint=rect(0.4, 0.4, 6.2, 12.4))
    pkg_low = package([floor, column, low, first, second], storeys, (0.0, 0.0, -0.2), (12.4, 12.4, 4.0))
    assert parts.prop_layout(pkg_low, 0, 50) == []

def test_colour_index():
    assert parts.colour_index(17, 0, 5) == 1      # ((imul(18, 2654435761) ^ imul(1, 40503)) >>> 0) % 5

@needs_node
@NEEDS_SCENE
def test_vertical_parts_match_node(tmp_path):
    # every column and wall of the real scene, each of the five element states, the ceiling flag True and False,
    # scene seeds 20261129 and 4000000000, open faces ("+u",) and ("-v", "+v") for the half states: the same
    # part kinds, counts, faces and info as node, and every number equal to node's
    pkg = scene_pkg.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    hosts = [e for e in pkg.elements if e.role in ("column", "wall")]
    calls = [(el, state, flag, faces) for el in hosts for state in states.ELEMENT_STATES for flag in (True, False)
             for faces in (HALF_FACES if state in HALF_STATES else ((),))]
    assert len(hosts) == 369 and len(calls) == 369 * 14
    kinds_seen, states_seen, faces_seen = set(), set(), set()
    for seed in SEEDS:                         # one request per seed keeps each response file smaller
        request = {"cases": [{"fn": "verticalParts", "args": [scene_json(el), nameless(pkg.meta["storeys"][el.storey]),
                                                              state, flag, seed, {"openFaces": list(faces)}]}
                             for el, state, flag, faces in calls]}
        ref = run_node("stages_ref.mjs", request, tmp_path)["results"]
        got = [js_parts(parts.vertical_parts(el, pkg.meta["storeys"][el.storey], state, flag, seed, faces))
               for el, state, flag, faces in calls]
        assert [i for i, (g, r) in enumerate(zip(got, ref, strict=True)) if g != r] == []
        kinds_seen.update(b["part"] for r in ref for b in r["boxes"])
        states_seen.update(r["info"]["state"] for r in ref)
        faces_seen.update(tuple(r["info"]["openFaces"]) for r in ref if "openFaces" in r["info"])
    assert kinds_seen == {"panel", "soldier", "clamp", "tie", "kicker"} and states_seen == set(states.ELEMENT_STATES)
    assert faces_seen == {("+u",), ("+v", "-v")}                       # in FACES order, whatever order they came in

@needs_node
@NEEDS_SCENE
def test_ceiling_formwork_match_node(tmp_path):
    # "formwork_deck" on each storey index 0 to 5 in turn: plates and boxes equal to node's
    pkg = scene_pkg.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    n = len(pkg.meta["storeys"])
    effs = [states.resolve_storeys(n, ["concrete"] * k + ["formwork_deck"] + ["empty"] * (n - k - 1)) for k in range(n)]
    assert n == 6 and [eff.state[k] for k, eff in enumerate(effs)] == ["formwork_deck"] * 6
    els = [scene_json(e) for e in pkg.elements]
    storeys = [nameless(s) for s in pkg.meta["storeys"]]
    request = {"cases": [{"fn": "ceilingFormwork", "args": [els, storeys, k, {"model": 2, "state": eff.state}]}
                         for k, eff in enumerate(effs)]}
    ref = run_node("stages_ref.mjs", request, tmp_path)["results"]
    assert [js_deck(*parts.ceiling_formwork(pkg.elements, k, eff)) for k, eff in enumerate(effs)] == ref
    # one plate per case and three boxes per beam of the storey above
    assert [len(r["plates"]) for r in ref] == [1] * 6 and [len(r["boxes"]) for r in ref] == [0, 222, 216, 216, 216, 216]


# Beyond the brief's list: the port's constants and layouts against stages.js; frameOf, baseOf and formworkTop on
# the values JSON can carry; draw_parts, the prop rules the brief does not name (blockers of other roles and storeys,
# an obb read without normalising its axis, the keep-out discs, a beam below the 1.2 m minimum), prop_parts, and
# JavaScript's undefined (jsnum.UNDEFINED) read alike by states and parts.

@needs_node
def test_params_match_node(tmp_path):
    # every PARAMS group equals stages.js's PARAMS, obstacle (for obstacleOf) included
    ref = run_node("stages_ref.mjs", {"cases": [{"fn": "PARAMS"}]}, tmp_path)["results"][0]
    assert {group: {k: as_lists(v) for k, v in values.items()} for group, values in parts.PARAMS.items()} == ref

@needs_node
def test_layouts_match_node(tmp_path):
    # 600 barLayout and 600 wallBarLayout cases from numpy seed 21 (half-lengths 0.005 to 3 m, so that the cover
    # often meets the 0.5 x size floor, the drawn counts, spacings, covers and sizes), plus n = 0 to 4: equal lists
    rng = np.random.default_rng(21)
    columns = [(float(rng.uniform(0.005, 3)), float(rng.uniform(0.005, 3)), int(rng.integers(4, 17)),
                float(rng.uniform(0.03, 0.05)), float(rng.uniform(0.014, 0.025))) for _ in range(600)]
    columns += [(0.3, 0.2, n, 0.04, 0.02) for n in range(5)]
    walls = [(float(rng.uniform(0.005, 6)), float(rng.uniform(0.005, 0.5)), float(rng.uniform(0.15, 0.20)),
              float(rng.uniform(0.03, 0.05)), float(rng.uniform(0.014, 0.025))) for _ in range(600)]
    cases = [{"fn": "barLayout", "args": list(c)} for c in columns] + [{"fn": "wallBarLayout", "args": list(w)}
                                                                       for w in walls]
    ref = run_node("stages_ref.mjs", {"cases": cases}, tmp_path)["results"]
    got = [parts.bar_layout(*c) for c in columns] + [parts.wall_bar_layout(*w) for w in walls]
    assert as_lists(got) == ref

@needs_node
def test_frames_bases_and_tops_match_node(tmp_path):
    # columns and walls whose obb axis is a unit, longer or shorter than a unit (zero and 1e-13 give (1, 0)), turned
    # (b > a), negative in a and b, or with a null value (read as 0); an obb without b and a beam (no parts); storeys
    # with floor_top 3.0, without it (the base is z0) and with a null one (0); z0 and z1 null; the states with "none"
    # and an open-face value that is no list: verticalParts with seed 20261129 (and the formwork of one column with
    # seeds "abc" and null) and formworkTop with all three seeds equal node's. The real scene has five axes only, on
    # which math.hypot and math.atan2 agree with V8, so 40 columns with random axes (numpy seed 22, lengths 0.5 to 2,
    # half of them turned) add the formwork and starter_bars on which they differ
    obbs = [dict(cx=10, cy=5, ux=0.6, uy=0.8, a=0.3, b=0.2), dict(cx=-4, cy=2.5, ux=3, uy=-4, a=0.5, b=0.25),
            dict(cx=1, cy=1, ux=0.0, uy=0.0, a=0.3, b=0.2), dict(cx=1, cy=1, ux=1e-13, uy=0.0, a=0.3, b=0.2),
            dict(cx=0, cy=0, ux=1, uy=0, a=0.1, b=0.4), dict(cx=2, cy=-3, ux=-0.8, uy=0.6, a=-0.4, b=-0.15),
            dict(cx=2, cy=3, ux=None, uy=0.8, a=0.3, b=0.2), dict(cx=2, cy=3, ux=1, uy=0, a=0.3),
            dict(cx=6, cy=7, ux=0.70710678, uy=0.70710678, a=2.5, b=0.1)]
    hosts = [element(i, role, 0, obb, z0=0.6, z1=3.45) for i, (role, obb) in
             enumerate((role, obb) for role in ("column", "wall") for obb in obbs)]
    hosts += [element(40, "beam", 0, obbs[0], z0=0.6, z1=3.45), element(41, "column", 0, obbs[0], z0=None, z1=3.45),
              element(42, "column", 0, obbs[0], z0=0.6, z1=None)]
    floors = [storey(0, 3.0), {"index": 0}, {"index": 0, "floor_top": None}]
    calls = [(el, st, state, flag, 20261129, faces) for el in hosts for st in floors
             for state in (*states.ELEMENT_STATES, "none") for flag in (True, False)
             for faces in ((("-u", "+v"), "+u") if state in HALF_STATES else ((),))]
    calls += [(hosts[0], floors[0], "formwork", flag, seed, ()) for flag in (True, False) for seed in ("abc", None)]
    rng = np.random.default_rng(22)
    axes = [(float(length * np.cos(t)), float(length * np.sin(t)))
            for t, length in zip(rng.uniform(0, 2 * np.pi, 40), rng.uniform(0.5, 2, 40))]
    spun = [element(100 + i, "column", 0, dict(cx=1.5 * i, cy=-2.0, ux=ux, uy=uy, a=(0.3, 0.7)[i % 2], b=0.5),
                    z0=0.6, z1=3.45) for i, (ux, uy) in enumerate(axes)]
    frames = [parts.frame_of(el) for el in spun]
    assert [f.a for f in frames] == [0.5, 0.7] * 20                       # the even ones turned (b > a)
    assert any(math.hypot(ux, uy) != jsnum.js_hypot(ux, uy) for ux, uy in axes), (
        "math.hypot equals V8's Math.hypot on all 40 axes on this platform: the inputs need new axes (another numpy "
        "seed) to keep a case where the port differs")
    assert any(math.atan2(f.uy, f.ux) != jsnum.js_atan2(f.uy, f.ux) for f in frames), (
        "math.atan2 equals V8's Math.atan2 on all 40 axes on this platform: the inputs need new axes (another numpy "
        "seed) to keep a case where the port differs")
    calls += [(el, floors[0], state, flag, 20261129, ()) for el in spun for state in ("formwork", "starter_bars")
              for flag in (True, False)]
    tops = [(el, st, flag, seed) for el in hosts for st in floors for flag in (True, False)
            for seed in (20261129, "abc", None)]
    cases = [{"fn": "verticalParts", "args": [scene_json(el), st, state, flag, seed,
                                              {"openFaces": list(faces) if isinstance(faces, tuple) else faces}]}
             for el, st, state, flag, seed, faces in calls]
    cases += [{"fn": "formworkTop", "args": [scene_json(el), st, flag, seed]} for el, st, flag, seed in tops]
    ref = run_node("stages_ref.mjs", {"cases": cases}, tmp_path)["results"]
    got = [js_parts(parts.vertical_parts(el, st, state, flag, seed, faces))
           for el, st, state, flag, seed, faces in calls]
    got += [parts.formwork_top(el, st, flag, seed) for el, st, flag, seed in tops]
    assert [i for i, (g, r) in enumerate(zip(got, ref, strict=True)) if g != r] == []
    # no parts for the 126 "none" calls, the 84 others of the obb without b and the 42 others of the beam
    assert len(calls) == 1172 and sum(r["top"] is None for r in ref[:len(calls)]) == 252
    # the top of every formwork draw is formwork_top's, the first draw of the same stream
    assert all(parts.vertical_parts(el, st, "formwork", flag, seed).top == parts.formwork_top(el, st, flag, seed)
               for el, st, flag, seed in tops if parts.frame_of(el) is not None and el.role != "beam")

def test_frame_of_and_base_of():
    turned = parts.frame_of(element(1, "wall", 0, dict(cx=1, cy=2, ux=0, uy=2, a=0.1, b=0.5)))
    assert turned == parts.Frame(1, 2, -1.0, 0.0, 0.5, 0.1, math.pi)       # u normalised, then turned by +90 degrees
    assert parts.frame_of(element(2, "column", 0)) is None and parts.frame_of(element(3, "column", 0, {"a": 1})) is None
    # the base: floor_top, else z0 (a storey without floor_top, or no storey), and a null floor_top reads as 0
    col = element(4, "column", 1, dict(cx=0, cy=0, ux=1, uy=0, a=0.2, b=0.2), z0=0.6)
    floors = (storey(1, 3.6), {"index": 1}, None, {"floor_top": None})
    assert [parts.base_of(st, col) for st in floors] == [3.6, 0.6, 0.6, 0.0]
    assert parts.base_of(None, element(5, "column", 1, z0=None)) == 0.0             # a null z0 reads as 0 too

def test_draw_parts_follows_build_parts():
    # storey 0 stripping (one column advanced and skipped under the cast slab, one in stripping_partial, three in
    # formwork), storey 1 formwork_deck (two columns in formwork to z1, the deck of the storey-2 slab and beam, the
    # props), storey 2 empty: draw_parts holds what buildParts draws, in its order, with the clamp colours counted
    # over the scene's clamp members and the prop colours over the props
    verticals = [element(i + 1, "column", 0, dict(cx=1.5 + 3 * i, cy=3.0 + 6 * (i % 2), ux=1, uy=0, a=0.25, b=0.2),
                         z0=0.0, z1=3.45) for i in range(4)]
    verticals.append(element(5, "wall", 0, dict(cx=6.0, cy=6.0, ux=1, uy=0, a=1.5, b=0.1), z0=0.0, z1=3.45))
    upper = [element(8, "column", 1, dict(cx=3.0, cy=3.0, ux=1, uy=0, a=0.25, b=0.2), z0=3.6, z1=7.05),
             element(9, "column", 1, dict(cx=9.0, cy=9.0, ux=0, uy=1, a=0.25, b=0.2), z0=3.6, z1=7.05)]
    els = [element(0, "slab", 0, z0=-0.2, z1=0.0, footprint=rect(0.0, 0.0, 12.0, 12.0)), *verticals,
           element(6, "slab", 1, z0=3.45, z1=3.6, footprint=rect(0.0, 0.0, 12.0, 12.0)),
           element(7, "beam", 1, dict(cx=6.0, cy=1.0, ux=1, uy=0, a=6.0, b=0.15), z0=3.0, z1=3.6), *upper,
           element(10, "stair", 1, dict(cx=9.0, cy=3.0, ux=1, uy=0, a=1.0, b=0.6), z0=3.6, z1=7.2),
           element(11, "slab", 2, z0=7.05, z1=7.2, footprint=rect(0.0, 0.0, 12.0, 12.0)),
           element(12, "beam", 2, dict(cx=6.0, cy=11.0, ux=1, uy=0, a=6.0, b=0.15), z0=6.6, z1=7.2)]
    storeys = [storey(0, 0.0), storey(1, 3.6), storey(2, 7.2)]
    pkg = package(els, storeys, (0.0, 0.0, -0.2), (12.0, 12.0, 10.8))
    front = {"share": 0.4, "frontDir": 0, "frontSeed": 1, "halfShare": 0.2}
    eff = states.effective_for_draw(pkg.elements, 3, ["stripping", "formwork_deck", "empty"], [front], 7)
    state = {e.id: states.state_of_element(e, eff) for e in verticals + upper}
    assert collections.Counter(state.values()) == {"formwork": 5, "concrete": 1, "stripping_partial": 1}
    d = parts.draw_parts(pkg, eff)
    drawn = [e for e in verticals + upper if state[e.id] != "concrete"]
    assert list(d.vertical) == [e.id for e in drawn]
    for e in drawn:
        ceiling = states.ceiling_above(eff, e.storey)
        assert ceiling and d.vertical[e.id] == parts.vertical_parts(e, storeys[e.storey], state[e.id], ceiling, 7,
                                                                    states.open_faces_of(e, eff))
    half = next(e for e in verticals if state[e.id] == "stripping_partial")
    assert d.vertical[half.id].info["openFaces"] == list(states.open_faces_of(half, eff)) != []
    plates, boxes = parts.ceiling_formwork(pkg.elements, 1, eff)
    assert list(d.deck) == [12, 11] and d.deck == {12: boxes, 11: plates} and len(boxes) == 3
    assert d.props == parts.prop_layout(pkg, 1, len(els)) and d.props[0].id == 13 and d.props[0].i == 0
    clamps = [(e.id, b) for e in drawn for b in d.vertical[e.id].boxes if b.part == "clamp"]
    expected = collections.defaultdict(list)
    for i, (host, _) in enumerate(clamps):
        expected[host].append(parts.colour_index(host, i, 5))
    assert d.clamp_colour == {e.id: expected[e.id] for e in drawn} and len(clamps) > 20
    assert d.clamp_colour[half.id] == [] and len(set(i for v in d.clamp_colour.values() for i in v)) == 5
    assert d.prop_colour == [parts.colour_index(13 + i, i, 4) for i in range(len(d.props))]
    # with 4 colours the index keeps the hash's two low bits, ((id + 1) mod 4) xor (3 (i + 1) mod 4): 1 for every
    # id = 13 + i here (and 0, 2, 0, 2, ... for the real scene's 934 + i), so the page gives these props one colour
    assert set(d.prop_colour) == {1} and len(d.props) > 50
    # a draw without a formwork_deck storey has no deck and no props; concrete without a cast slab above has bars
    bare = parts.draw_parts(pkg, states.effective_for_draw(pkg.elements, 3, ["concrete_open", "empty", "empty"], [], 7))
    assert (bare.deck, bare.props, bare.prop_colour) == ({}, [], []) and list(bare.vertical) == [1, 2, 3, 4, 5]
    assert all(vp.boxes == [] and len(vp.bars) >= 8 for vp in bare.vertical.values())

def test_prop_blockers_and_keep_out():
    # a 12 x 12 m floor and ceiling: a storey-0 stair whose obb axis is (0.5, 0) blocks the points 0.6 m from its
    # centre, since obbDist reads the axis as stored (0.2 m on its scale; 0.5 m once normalised); a storey-0 beam and
    # a storey-1 column block nothing; a keep-out disc of storey 0 removes the point within its radius, while one of
    # storey 1 and one of radius 0 remove nothing; a storey-1 beam whose z0 lies 1.0 m above the floor drops its point
    g = grid(0.0, 12.0)
    els = [element(0, "slab", 0, z0=-0.2, z1=0.0, footprint=rect(0.0, 0.0, 12.0, 12.0)),
           element(1, "stair", 0, dict(cx=(g[5] + g[6]) / 2, cy=g[5], ux=0.5, uy=0.0, a=0.1, b=0.1), z0=0.0, z1=3.6),
           element(2, "beam", 0, dict(cx=g[2], cy=g[2], ux=1.0, uy=0.0, a=0.2, b=0.2), z0=-0.5, z1=0.0),
           element(3, "slab", 1, z0=3.45, z1=3.6, footprint=rect(0.0, 0.0, 12.0, 12.0)),
           element(4, "column", 1, dict(cx=g[2], cy=g[6], ux=1.0, uy=0.0, a=0.2, b=0.2), z0=3.6, z1=7.2),
           element(5, "beam", 1, dict(cx=g[8], cy=g[8], ux=1.0, uy=0.0, a=0.1, b=0.1), z0=1.0, z1=3.6)]
    pkg = package(els, [storey(0, 0.0), storey(1, 3.6)], (0.0, 0.0, -0.2), (12.0, 12.0, 7.2))
    discs = [{"storey": 0, "x": g[7], "y": g[7], "r": 0.5}, {"storey": 1, "x": g[1], "y": g[1], "r": 0.5},
             {"storey": 0, "x": g[3], "y": g[3], "r": 0}]
    props = parts.prop_layout(pkg, 0, 6, discs)
    removed = {(g[5], g[5]), (g[6], g[5]), (g[7], g[7]), (g[8], g[8])}
    assert {(p.x, p.y) for p in props} == {(x, y) for x in g for y in g} - removed and len(props) == 96
    assert len(parts.prop_layout(pkg, 0, 6)) == 97                    # without the discs
    assert parts.prop_layout(pkg, 1, 6) == []                         # no slab of storey 2 above

def test_prop_parts():
    tall, short = parts.Prop(0, 934, 2.0, 3.0, 0.6, 3.6), parts.Prop(1, 935, 2.0, 4.2, 0.6, 2.1)
    assert parts.prop_parts(tall) == [parts.PropPart("outer", "cyl", 2.0, 3.0, 0.6, 0.6 + 1.75, 0.06),
                                      parts.PropPart("inner", "cyl", 2.0, 3.0, 0.6 + 1.75, 3.6 - 0.02, 0.048),
                                      parts.PropPart("base", "box", 2.0, 3.0, 0.6, 0.6 + 0.012, 0.15),
                                      parts.PropPart("head", "box", 2.0, 3.0, 3.6 - 0.024, 3.6, 0.16)]
    outer, inner = parts.prop_parts(short)[:2]
    assert outer.z1 == inner.z0 == 0.6 + (2.1 - 0.6 - 0.35) and inner.z1 == 2.1 - 0.02     # h = z1 - z0 - 0.35

def test_one_undefined_for_states_and_parts():
    # jsnum.UNDEFINED, JavaScript's undefined, is one sentinel for both modules: js_number reads it as NaN (null as 0)
    # and truthy as false. An obb whose b holds it gives no frame in parts and no rank in states, as an obb without b
    # does, while the whole obb gives both. A storey index that holds it reads as no storey, and a floor_top that
    # holds it as none, so the base is z0. A mixed setting that holds it takes the page's defaults, and a ceiling flag
    # that holds it is no ceiling
    whole = dict(cx=2.0, cy=3.0, ux=1.0, uy=0.0, a=0.3, b=0.2)
    cols = [element(1, "column", 0, whole, z0=0.6, z1=6.0),
            element(2, "column", 0, {**whole, "b": jsnum.UNDEFINED}, z0=0.6, z1=6.0),
            element(3, "column", 0, {k: v for k, v in whole.items() if k != "b"}, z0=0.6, z1=6.0)]
    assert [parts.frame_of(c) is None for c in cols] == [False, True, True]
    assert states.assign_mixed(cols, 0, "stripping", share=1.0, front_dir=0, front_seed=1) == {1: ("concrete", ())}
    eff = states.resolve_storeys(1, ["formwork_deck"])
    assert [states.state_of_element(element(4, "column", s, whole), eff) for s in (jsnum.UNDEFINED, None)] == [
        None, "formwork"]
    assert [parts.base_of({"floor_top": v}, cols[0]) for v in (jsnum.UNDEFINED, None)] == [0.6, 0.0]
    assert states.effective_for_draw([], 1, ["stripping"], [jsnum.UNDEFINED], 7).mixed == [
        {"share": 0.5, "frontDir": 0, "frontSeed": 1, "halfShare": 0.15}]
    assert 2.6 <= parts.formwork_top(cols[0], storey(0, 0.0), jsnum.UNDEFINED, 7) < 3.3      # not z1 = 6.0


# M3 Task 2: obstacleOf, the collision prisms of the elements (stages.js 1126-1156)

OBSTACLE_STATES = ("concrete", "formwork", "starter_bars", *HALF_STATES, "none")


def prism_json(p) -> dict | None:
    """p as stages.js obstacleOf returns it: {obb, z0, z1}, or None for null."""
    return None if p is None else {"obb": p.obb, "z0": p.z0, "z1": p.z1}


def test_obstacle_synthetic():
    col = element(id=17, role="column", storey=0, z0=3.0, z1=6.0, obb=dict(cx=10, cy=5, ux=0.6, uy=0.8, a=0.3, b=0.2))
    st, f = storey(floor_top=3.0), parts.frame_of(col)
    p = parts.obstacle_of(col, st, "formwork", True, 20261129)
    assert (p.obb["a"], p.obb["b"]) == (f.a + 0.12, f.b + 0.12)
    assert (p.z0, p.z1) == (parts.base_of(st, col), parts.formwork_top(col, st, True, 20261129))
    s = parts.obstacle_of(col, st, "starter_bars", True, 1)
    assert s.obb["a"] == f.a + 0.05 and s.z1 == parts.base_of(st, col) + 1.4
    assert parts.obstacle_of(col, st, None, True, 1) is None
    assert parts.obstacle_of(element(id=1, role="slab", storey=0, obb=None), st, "concrete", True, 1) is None
    # beyond the brief: the plain prism of a concrete column and of a beam in any state, the half states as formwork,
    # the formwork top without a slab above, and None without a frame, for z1 <= z0, for a slab with an obb and for
    # no element
    plain = {"cx": 10.0, "cy": 5.0, "ux": f.ux, "uy": f.uy, "a": f.a, "b": f.b}
    assert parts.obstacle_of(col, st, "concrete", False, 1) == parts.Prism(plain, 3.0, 6.0)
    beam = element(id=18, role="beam", storey=0, z0=5.5, z1=6.0, obb=col.obb)
    assert all(parts.obstacle_of(beam, st, state, True, 1) == parts.Prism(plain, 5.5, 6.0) for state in (None, "x"))
    assert all(parts.obstacle_of(col, st, half, True, 1) == p for half in HALF_STATES)
    tall = element(id=22, role="column", storey=0, z0=3.0, z1=9.0, obb=col.obb)      # base + U(2.6, 3.3) < z1
    low = parts.obstacle_of(tall, st, "formwork", False, 20261129)
    assert low.z1 == parts.formwork_top(tall, st, False, 20261129) < 9.0 and low.z0 == 3.0
    assert parts.obstacle_of(element(id=19, role="column", storey=0, z0=3.0, z1=6.0), st, "concrete", True, 1) is None
    assert parts.obstacle_of(element(id=20, role="wall", storey=0, z0=6.0, z1=6.0, obb=col.obb), st, "concrete", True,
                             1) is None
    assert parts.obstacle_of(element(id=21, role="slab", storey=0, obb=col.obb), st, "concrete", True, 1) is None
    assert parts.obstacle_of(None, st, "concrete", True, 1) is None
    assert parts.PARAMS["obstacle"] == {"formworkGrow": 0.12, "starterGrow": 0.05, "starterHeight": 1.4}


@needs_node
@NEEDS_SCENE
def test_obstacle_of_matches_node(tmp_path):
    # every element of the real scene x the states concrete, formwork, starter_bars, stripping_partial,
    # erection_partial and none x has_slab_above True and False x scene seeds 20261129 and 4000000000: equal to
    # node's obstacleOf (null for None), compared with ==; the request carries the fields obstacleOf reads. The
    # elements of storey index 6, past the scene's six storey records, have no storey record: clutter.js passes
    # storeys[6], undefined, and the port None; JSON has no undefined, so node gets {}, which baseOf (obstacleOf's
    # only reader of the storey) reads alike, without a floor_top
    pkg = scene_pkg.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    records = [jsnum.at(pkg.meta["storeys"], el.storey) for el in pkg.elements]
    assert sum(r is None for r in records) == 73
    calls = [(el, rec, state, flag) for el, rec in zip(pkg.elements, records) for state in OBSTACLE_STATES
             for flag in (True, False)]
    answers = collections.Counter()
    for seed in SEEDS:                         # one request per seed
        request = {"cases": [{"fn": "obstacleOf", "args": [{k: getattr(el, k) for k in ("id", "role", "storey", "z0",
                                                                                       "z1", "obb")},
                                                           {} if rec is None else nameless(rec), state, flag, seed]}
                             for el, rec, state, flag in calls]}
        ref = run_node("stages_ref.mjs", request, tmp_path)["results"]
        got = [prism_json(parts.obstacle_of(el, rec, state, flag, seed)) for el, rec, state, flag in calls]
        assert [i for i, (g, r) in enumerate(zip(got, ref, strict=True)) if g != r] == []
        answers.update((el.role, state, r is None) for (el, _, state, _), r in zip(calls, ref))
    assert len(calls) == len(pkg.elements) * 12
    # slabs never collide as prisms; columns collide in every state but none; beams whatever the state
    assert not answers[("slab", "concrete", False)] and answers[("column", "none", True)]
    assert all(answers[("column", state, False)] for state in OBSTACLE_STATES[:-1])
    assert not answers[("beam", "none", True)] and answers[("beam", "none", False)]
    assert node_bytes(tmp_path) < NODE_MAX_BYTES
