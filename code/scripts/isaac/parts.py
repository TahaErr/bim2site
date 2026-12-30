"""The parts of the construction states: the formwork, rebar, ceiling formwork and shoring props of the browser
simulator, ported line by line from stages.js and app.js (scripts/cmp728/sim3d/web, frozen) for the Isaac Sim tool.

vertical_parts is stages.js verticalParts (1085-1110) with the helpers it calls (frameOf, baseOf, toWorld, pushRect,
pushBar, barLayout, wallBarLayout, concreteParts, formworkParts, tieRing, starterParts and cageParts; 789-1073): the
panels, soldiers, clamp members, ties and kicker of a column or wall as Box records and its bars as Bar records.
formwork_top is formworkTop (1117-1124). ceiling_formwork is ceilingFormwork (744-785), the plywood under the slabs
(Plate) and round the beams (DeckBox) of storey k + 1 while storey k is a formwork_deck storey, with the even-odd
footprint test of inRingEvenOdd (726-734). prop_layout is app.js propLayout with distToRing and obbDist (681-728),
prop_parts gives the four parts of a prop as buildParts draws them (666-670), and colour_index is addInst's colour
hash (636-637). draw_parts follows buildParts (562-671): the parts of one scene draw. obstacle_of is obstacleOf with
prism (1126-1156): the collision prism of an element by its state, which clutter's placement keeps clear of.

Every number equals node's: the same IEEE operations in the same order, jsnum's random numbers, Math.round, Math.hypot
and Math.atan2, and JavaScript's running sums (the clamp rings' zc += sc, the prop grid's v += 1.2). Values are read as
JavaScript reads the scene's JSON, as states.py reads them: Number() where stages.js applies it (None, JSON's null,
reads as 0 and a missing key as NaN), JavaScript's truthiness, and indices outside an array read as undefined. Left
out: the meshes (meshes.py), and the replay draws' element override and keep-out discs in draw_parts (prop_layout
takes discs). The module needs the standard library, jsnum and states only.
"""
from __future__ import annotations

import math
import numbers
import types
from typing import NamedTuple

import jsnum
import states


def _frozen(groups: dict) -> types.MappingProxyType:
    """groups as a read-only mapping of read-only mappings (stages.js deep-freezes PARAMS)."""
    return types.MappingProxyType({name: types.MappingProxyType(values) for name, values in groups.items()})


# stages.js PARAMS (157-173): a pair is U(lo, hi) for a size and integer(lo, hiExclusive) for a count; obstacle holds
# obstacleOf's growths and starter height in metres
PARAMS = _frozen({
    "formwork": {"topNoSlab": (2.6, 3.3), "panelT": (0.018, 0.030), "faceGap": (0.0, 0.010), "wrapP": 0.5,
                 "soldierW": (0.05, 0.10), "soldierD": (0.05, 0.10), "soldierEvery": (0.3, 0.6),
                 "soldierEndInset": (0.0, 0.03), "soldierBottom": (0.0, 0.12), "soldierTopDrop": (0.0, 0.10),
                 "clampH": (0.04, 0.08), "clampT": (0.015, 0.04), "clampEvery": (0.4, 0.7),
                 "clampStart": (0.15, 0.35), "clampOverhang": (0.03, 0.12), "clampTopClear": 0.10},
    "starter": {"count": (4, 17), "wallSpacing": (0.15, 0.20), "size": (0.014, 0.025), "cover": (0.03, 0.05),
                "height": (0.5, 1.3), "heightJitter": 0.1, "heightMin": 0.3, "ties": (0, 4), "tieBar": 0.008,
                "tieLow": 0.10, "tieTopClear": 0.05, "kickerP": 0.3, "kickerH": (0.05, 0.15)},
    "continuity": {"count": (8, 17), "size": (0.014, 0.025), "cover": (0.03, 0.05), "length": (0.6, 1.2),
                   "lengthJitter": 0.05},
    "cage": {"tieEvery": (0.4, 0.6)},
    "obstacle": {"formworkGrow": 0.12, "starterGrow": 0.05, "starterHeight": 1.4},
})
DECK = types.MappingProxyType({"ply": 0.021, "gap": 0.003, "lift": 0.005})   # stages.js DECK (711), in metres
MAX_RINGS = 4000                               # stages.js MAX_RINGS (175)
MAX_WALL_INTERVALS = 4000                      # stages.js MAX_WALL_INTERVALS (176)
CLAMP_COLOUR_COUNT = 5                         # the colours of app.js CLAMP_COLORS (559)
PROP_COLOUR_COUNT = 4                          # the colours of app.js PROP_COLORS (560)


class Frame(NamedTuple):
    """An element's own frame (stages.js frameOf): centre (cx, cy), the unit axis u = (ux, uy) along its long side,
    the half-lengths a >= b along u and across it, and yaw = atan2(uy, ux)."""
    cx: float
    cy: float
    ux: float
    uy: float
    a: float
    b: float
    yaw: float


class Box(NamedTuple):
    """A box part of a column or wall: centre (cx, cy, cz), full sizes (sx along the element's u, sy across it, sz
    up), yaw counter-clockwise about +z, part ("panel", "soldier", "clamp", "tie" or "kicker") and face, the side that
    a panel or soldier stands on ("+u", "-u", "+v" or "-v"; None on the other parts)."""
    cx: float
    cy: float
    cz: float
    sx: float
    sy: float
    sz: float
    yaw: float
    part: str
    face: str | None


class Bar(NamedTuple):
    """A vertical bar: plan centre (x, y), from z0 to z1, its size (the page draws a cylinder of that diameter) and
    its element's yaw."""
    x: float
    y: float
    z0: float
    z1: float
    size: float
    yaw: float


class Plate(NamedTuple):
    """The ceiling plywood under a slab: the slab's id, its own footprint ring and holes (the same objects, not
    copies), from z0 to z1."""
    id: int
    ring: tuple
    holes: tuple
    z0: float
    z1: float


class DeckBox(NamedTuple):
    """A ceiling plywood box round a beam: the beam's id, part ("deck_beam_bottom" or "deck_beam_side"), and the box
    as a Box gives it."""
    id: int
    part: str
    cx: float
    cy: float
    cz: float
    sx: float
    sy: float
    sz: float
    yaw: float


class Prop(NamedTuple):
    """A shoring prop: i is its index in the scene draw's props and id = len(pkg.elements) + i its instance id; it
    stands at (x, y) from its storey's floor_top z0 up to z1."""
    i: int
    id: int
    x: float
    y: float
    z0: float
    z1: float


class PropPart(NamedTuple):
    """One of a prop's four parts: kind ("outer", "inner", "base" or "head"), shape ("cyl", a cylinder of diameter
    size, or "box", size by size in plan), plan centre (x, y), from z0 to z1."""
    kind: str
    shape: str
    x: float
    y: float
    z0: float
    z1: float
    size: float


class VerticalParts(NamedTuple):
    """stages.js verticalParts' result: boxes, bars, top (the panel top, the highest bar top or the element's z1) and
    info, the drawn parameters under stages.js's names; top and info are None for an element without parts."""
    boxes: list[Box]
    bars: list[Bar]
    top: float | None
    info: dict | None


class DrawParts(NamedTuple):
    """The parts of one scene draw (app.js buildParts). vertical maps the id of each column or wall that gets parts to
    its VerticalParts, in element order; deck maps a slab's or beam's id to its plates or deck boxes; props lists the
    props; clamp_colour maps each id of vertical to the colour index of each of its clamp members, in box order; and
    prop_colour holds one colour index per prop."""
    vertical: dict[int, VerticalParts]
    deck: dict[int, list]
    props: list[Prop]
    clamp_colour: dict[int, list[int]]
    prop_colour: list[int]


# ------------------------------------------------------------------------------------------- the element frame

def frame_of(el) -> Frame | None:
    """stages.js frameOf: the element's frame from its obb, or None when the obb is not a dict or one of its ux, uy,
    a, b, cx and cy is not finite. u is (ux, uy) divided by Math.hypot(ux, uy), or (1, 0) when that is 1e-12 or less;
    a and b are |a| and |b|, and the frame turns by +90 degrees, a and b swapped, when b > a."""
    o = el.obb if el is not None else None
    if not isinstance(o, dict):
        return None
    ux, uy, a, b, cx, cy = (jsnum.js_number(o.get(key, jsnum.UNDEFINED)) for key in ("ux", "uy", "a", "b", "cx", "cy"))
    a, b = abs(a), abs(b)
    if not all(math.isfinite(v) for v in (ux, uy, a, b, cx, cy)):
        return None
    length = jsnum.js_hypot(ux, uy)
    if length > 1e-12:
        ux /= length
        uy /= length
    else:
        ux, uy = 1.0, 0.0
    if b > a:                                  # keep u along the long side
        ux, uy = -uy, ux
        a, b = b, a
    return Frame(cx, cy, ux, uy, a, b, jsnum.js_atan2(uy, ux))


def base_of(storey, el) -> float:
    """stages.js baseOf: the height the parts stand on, the storey's floor_top when it is finite, else the element's
    z0 when finite, else 0. storey is a scene.json storey record; None (no storey) has no floor_top."""
    ft = jsnum.js_number(storey.get("floor_top", jsnum.UNDEFINED)) if isinstance(storey, dict) else math.nan
    if math.isfinite(ft):
        return ft
    z0 = jsnum.js_number(el.z0) if el is not None else math.nan
    return z0 if math.isfinite(z0) else 0.0


def _to_world(f: Frame, lu, lv) -> tuple[float, float]:
    """stages.js toWorld: the point (lu, lv) of the element frame in the scene's plan."""
    return f.cx + lu * f.ux - lv * f.uy, f.cy + lu * f.uy + lv * f.ux


def _push_rect(boxes: list, f: Frame, r, z0, z1, part: str, face: str | None = None) -> bool:
    """stages.js pushRect: append the rectangle r = (u0, u1, v0, v1) of the frame from z0 to z1 as a Box, unless it
    has no extent; whether it was appended."""
    u0, u1, v0, v1 = r
    if not (z1 > z0) or not (u1 > u0) or not (v1 > v0):
        return False
    cx, cy = _to_world(f, 0.5 * (u0 + u1), 0.5 * (v0 + v1))
    boxes.append(Box(cx, cy, 0.5 * (z0 + z1), u1 - u0, v1 - v0, z1 - z0, f.yaw, part, face))
    return True


def _push_bar(bars: list, f: Frame, lu, lv, z0, z1, size) -> None:
    """stages.js pushBar: append the bar at (lu, lv) of the frame from z0 to z1, unless it has no height."""
    if not (z1 > z0):
        return
    x, y = _to_world(f, lu, lv)
    bars.append(Bar(x, y, z0, z1, size, f.yaw))


# ------------------------------------------------------------------------------------------- bar layouts

def bar_layout(a, b, n, cover, size) -> list[tuple[float, float]]:
    """stages.js barLayout: n bar centres (u, v) in the frame of half-lengths a and b, the 4 corners at the cover,
    then the rest per side in proportion to the side lengths (opposite sides differ by one at most), evenly spaced
    between the corners. n is a whole number and size > 0, as the parts draw them."""
    a = max(a - cover - size / 2, 0.5 * size)
    b = max(b - cover - size / 2, 0.5 * size)
    pts = [(-a, -b), (a, -b), (a, b), (-a, b)]
    r = n - 4
    ku = jsnum.round_half_even((r * a) / (a + b))
    kv = r - ku
    for side, k in ((-b, ku - math.floor(ku / 2)), (b, math.floor(ku / 2))):
        for m in range(1, math.floor(k) + 1):
            pts.append((-a + (2 * a * m) / (k + 1), side))
    for side, k in ((a, kv - math.floor(kv / 2)), (-a, math.floor(kv / 2))):
        for m in range(1, math.floor(k) + 1):
            pts.append((side, -b + (2 * b * m) / (k + 1)))
    return pts[:max(0, int(n))]


def _intervals(length, spacing) -> int:
    """stages.js intervals: the count of intervals at most spacing long over length, 1 to MAX_WALL_INTERVALS."""
    return min(MAX_WALL_INTERVALS, max(1, math.ceil(length / spacing - 1e-9)))


def wall_bar_layout(a, b, spacing, cover, size) -> list[tuple[float, float]]:
    """stages.js wallBarLayout: the bar centres (u, v) of a wall at the cover on all four faces, at most spacing apart
    along a face, the corners included: pairs (u, -b), (u, +b) along u, then pairs (+a, v), (-a, v) between the
    corners. spacing and size are > 0, as the parts draw them."""
    a = max(a - cover - size / 2, 0.5 * size)
    b = max(b - cover - size / 2, 0.5 * size)
    nu = _intervals(2 * a, spacing)
    nv = _intervals(2 * b, spacing)
    pts = []
    for i in range(nu + 1):
        u = -a + (2 * a * i) / nu
        pts += [(u, -b), (u, b)]
    for j in range(1, nv):
        v = -b + (2 * b * j) / nv
        pts += [(a, v), (-a, v)]
    return pts


# ------------------------------------------------------------------------------------------- the parts of a state

def _concrete_parts(f: Frame, z1: float, has_slab_above: bool, rng) -> VerticalParts:
    """stages.js concreteParts: nothing under a slab; otherwise 8 to 16 continuity bars rising from z1."""
    top = z1
    if has_slab_above:
        return VerticalParts([], [], top, {"state": "concrete", "top": top, "bars": 0})
    c = PARAMS["continuity"]
    n = jsnum.integer(rng, *c["count"])
    size = jsnum.uniform(rng, *c["size"])
    cover = jsnum.uniform(rng, *c["cover"])
    length0 = jsnum.uniform(rng, *c["length"])
    lengths = [length0 + jsnum.uniform(rng, -c["lengthJitter"], c["lengthJitter"]) for _ in range(n)]
    bars = []
    for (u, v), length in zip(bar_layout(f.a, f.b, n, cover, size), lengths):
        _push_bar(bars, f, u, v, top, top + length, size)
    return VerticalParts([], bars, top, {"state": "concrete", "top": top, "bars": len(bars), "barSize": size,
                                         "cover": cover, "barLen": length0})


def _formwork_parts(f: Frame, base: float, z1: float, has_slab_above: bool, rng, open_faces=None) -> VerticalParts:
    """stages.js formworkParts: the panels and soldiers of the closed faces, then the clamp rings; open_faces None is
    the full formwork, and a list (even an empty one) is a half state, which has no clamp rings."""
    p = PARAMS["formwork"]

    def shut(face: str) -> bool:
        return open_faces is None or face not in open_faces

    top = z1 if has_slab_above else min(z1, base + jsnum.uniform(rng, *p["topNoSlab"]))
    th = jsnum.uniform(rng, *p["panelT"])
    gup = jsnum.uniform(rng, *p["faceGap"])
    gum = jsnum.uniform(rng, *p["faceGap"])
    gvp = jsnum.uniform(rng, *p["faceGap"])
    gvm = jsnum.uniform(rng, *p["faceGap"])
    wrap_v = rng() < p["wrapP"]
    uip, uim, vip, vim = f.a + gup, f.a + gum, f.b + gvp, f.b + gvm         # inner panel faces
    uop, uom, vop, vom = uip + th, uim + th, vip + th, vim + th             # outer panel faces
    vt = (-uom, uop) if wrap_v else (-uim, uip)                             # u range of the +-v panels
    ut = (-vim, vip) if wrap_v else (-vom, vop)                             # v range of the +-u panels
    boxes = []
    for r, face in (((vt[0], vt[1], vip, vop), "+v"), ((vt[0], vt[1], -vom, -vim), "-v"),
                    ((uip, uop, ut[0], ut[1]), "+u"), ((-uom, -uim, ut[0], ut[1]), "-u")):
        if shut(face):
            _push_rect(boxes, f, r, base, top, "panel", face)
    ws = jsnum.uniform(rng, *p["soldierW"])
    ds = jsnum.uniform(rng, *p["soldierD"])
    sp = jsnum.uniform(rng, *p["soldierEvery"])
    m = jsnum.uniform(rng, *p["soldierEndInset"])
    zs0 = base + jsnum.uniform(rng, *p["soldierBottom"])
    zs1 = top - jsnum.uniform(rng, *p["soldierTopDrop"])
    soldiers = 0
    for t, o, sign, along_u, face in ((vt, vop, 1, True, "+v"), (vt, vom, -1, True, "-v"),
                                      (ut, uop, 1, False, "+u"), (ut, uom, -1, False, "-u")):
        if not shut(face):
            continue
        usable = (t[1] - t[0]) - 2 * m - ws
        k = 1 if usable <= 0 else 1 + jsnum.round_half_even(usable / sp)
        n0 = o if sign > 0 else -o - ds
        n1 = o + ds if sign > 0 else -o
        for i in range(int(k)):
            c = 0.5 * (t[0] + t[1]) if k == 1 else t[0] + m + ws / 2 + (i * usable) / (k - 1)
            r = (c - ws / 2, c + ws / 2, n0, n1) if along_u else (n0, n1, c - ws / 2, c + ws / 2)
            if _push_rect(boxes, f, r, zs0, zs1, "soldier", face):
                soldiers += 1
    info = {"state": "formwork", "top": top, "panelT": th, "wrapPanels": wrap_v, "soldierW": ws, "soldierD": ds,
            "soldierEvery": sp, "soldiers": soldiers}
    if open_faces is not None:                 # a half state: the clamps come off first and go on last
        return VerticalParts(boxes, [], top, info)
    hc = jsnum.uniform(rng, *p["clampH"])
    tc = jsnum.uniform(rng, *p["clampT"])
    sc = jsnum.uniform(rng, *p["clampEvery"])
    zc = base + jsnum.uniform(rng, *p["clampStart"])
    ov = jsnum.uniform(rng, *p["clampOverhang"])
    wrap_c = rng() < p["wrapP"]
    sup, sum_, svp, svm = uop + ds, uom + ds, vop + ds, vom + ds          # outer soldier faces
    if wrap_c:
        ring = ((-(sum_ + tc + ov), sup + tc + ov, svp, svp + tc), (-(sum_ + tc + ov), sup + tc + ov, -svm - tc, -svm),
                (sup, sup + tc, -svm, svp), (-sum_ - tc, -sum_, -svm, svp))
    else:
        ring = ((sup, sup + tc, -(svm + tc + ov), svp + tc + ov), (-sum_ - tc, -sum_, -(svm + tc + ov), svp + tc + ov),
                (-sum_, sup, svp, svp + tc), (-sum_, sup, -svm - tc, -svm))
    rings = 0
    while zc + hc <= top - p["clampTopClear"] and rings < MAX_RINGS:
        for r in ring:
            _push_rect(boxes, f, r, zc, zc + hc, "clamp")
        zc += sc
        rings += 1
    info.update(clampH=hc, clampT=tc, clampEvery=sc, clampOverhang=ov, wrapClamps=wrap_c, rings=rings)
    return VerticalParts(boxes, [], top, info)


def _tie_ring(pts, size) -> tuple:
    """stages.js tieRing: the 4 members (u0, u1, v0, v1) of a tie ring of 8 mm bars round the outermost bars."""
    a = b = 0.0
    for u, v in pts:
        a = max(a, abs(u))
        b = max(b, abs(v))
    a += size / 2
    b += size / 2
    tb = PARAMS["starter"]["tieBar"]
    return ((-(a + tb), a + tb, b, b + tb), (-(a + tb), a + tb, -b - tb, -b), (a, a + tb, -b, b), (-a - tb, -a, -b, b))


def _starter_parts(f: Frame, base: float, wall: bool, rng) -> VerticalParts:
    """stages.js starterParts: the starter bars from the base, 0 to 3 tie rings and, with p 0.3, a kicker."""
    s = PARAMS["starter"]
    first = jsnum.uniform(rng, *s["wallSpacing"]) if wall else jsnum.integer(rng, *s["count"])
    size = jsnum.uniform(rng, *s["size"])
    cover = jsnum.uniform(rng, *s["cover"])
    h0 = jsnum.uniform(rng, *s["height"])
    pts = wall_bar_layout(f.a, f.b, first, cover, size) if wall else bar_layout(f.a, f.b, first, cover, size)
    heights = [max(h0 + jsnum.uniform(rng, -s["heightJitter"], s["heightJitter"]), s["heightMin"]) for _ in pts]
    h_min, h_max = math.inf, -math.inf
    for h in heights:
        h_min = min(h_min, h)
        h_max = max(h_max, h)
    bars = []
    for (u, v), h in zip(pts, heights):
        _push_bar(bars, f, u, v, base, base + h, size)
    nt = jsnum.integer(rng, *s["ties"])
    hi = max(h_min - s["tieTopClear"], s["tieLow"] + 0.01)
    zt = sorted(jsnum.uniform(rng, s["tieLow"], hi) for _ in range(nt))
    tb = s["tieBar"]
    ring = _tie_ring(pts, size)
    boxes = []
    for z in zt:
        for r in ring:
            _push_rect(boxes, f, r, base + z - tb / 2, base + z + tb / 2, "tie")
    kick = 0
    if rng() < s["kickerP"]:
        kick = jsnum.uniform(rng, *s["kickerH"])
        _push_rect(boxes, f, (-f.a, f.a, -f.b, f.b), base, base + kick, "kicker")
    top = base + h_max if pts else base
    return VerticalParts(boxes, bars, top, {"state": "starter_bars", "top": top, "bars": len(bars), "barSize": size,
                                            "cover": cover, "barH": h0, "ties": nt, "tieZ": zt, "kicker": kick,
                                            "wall": wall, "spacing": first if wall else None})


def _cage_parts(f: Frame, base: float, top: float, wall: bool, rng) -> tuple[list[Box], list[Bar], dict]:
    """stages.js cageParts: the bar cage of erection_partial, every bar from the base to top, with tie rings every
    U(0.4, 0.6) m from 0.10 m above the base to 0.05 m below top; (tie boxes, bars, info)."""
    s = PARAMS["starter"]
    first = jsnum.uniform(rng, *s["wallSpacing"]) if wall else jsnum.integer(rng, *s["count"])
    size = jsnum.uniform(rng, *s["size"])
    cover = jsnum.uniform(rng, *s["cover"])
    every = jsnum.uniform(rng, *PARAMS["cage"]["tieEvery"])
    pts = wall_bar_layout(f.a, f.b, first, cover, size) if wall else bar_layout(f.a, f.b, first, cover, size)
    bars = []
    for u, v in pts:
        _push_bar(bars, f, u, v, base, top, size)
    zt = []
    for i in range(MAX_RINGS):
        z = s["tieLow"] + i * every
        if base + z > top - s["tieTopClear"]:
            break
        zt.append(z)
    tb = s["tieBar"]
    ring = _tie_ring(pts, size)
    boxes = []
    for z in zt:
        for r in ring:
            _push_rect(boxes, f, r, base + z - tb / 2, base + z + tb / 2, "tie")
    return boxes, bars, {"bars": len(bars), "barSize": size, "cover": cover, "wall": wall,
                         "spacing": first if wall else None, "tieEvery": every, "ties": len(zt), "tieZ": zt}


def vertical_parts(el, storey, state, has_slab_above, scene_seed, open_faces=()) -> VerticalParts:
    """stages.js verticalParts: the parts of a column or wall in an element state, drawn from the stream
    mulberry32(seed_for(scene_seed, el.id)) (the cage of erection_partial from seed_for(that seed, "bars")).

    concrete: nothing under a slab (has_slab_above), else continuity bars above z1; formwork: panels, soldiers and
    clamp rings; starter_bars: bars, ties and maybe a kicker; stripping_partial: the formwork draw's panels and
    soldiers on the faces that open_faces leaves closed (open_faces filtered into FACES order, () when it is no list
    or tuple); erection_partial: those and the bar cage up to the panel top. Parts stand on base_of(storey, el). Any
    other role or state, an element without a frame and a z1 that is not finite give VerticalParts([], [], None,
    None)."""
    nothing = VerticalParts([], [], None, None)
    if not states.is_vertical(el) or state not in states.ELEMENT_STATES:
        return nothing
    f = frame_of(el)
    z1 = jsnum.js_number(el.z1)
    if f is None or not math.isfinite(z1):
        return nothing
    rng = jsnum.mulberry32(jsnum.seed_for(scene_seed, el.id))
    ceiling = jsnum.truthy(has_slab_above)
    if state == "concrete":
        return _concrete_parts(f, z1, ceiling, rng)
    base = base_of(storey, el)
    if state == "formwork":
        return _formwork_parts(f, base, z1, ceiling, rng)
    if state == "starter_bars":
        return _starter_parts(f, base, el.role == "wall", rng)
    given = open_faces if isinstance(open_faces, (list, tuple)) else ()
    opened = [face for face in states.FACES if face in given]
    p = _formwork_parts(f, base, z1, ceiling, rng, opened)
    p.info["state"] = state
    p.info["openFaces"] = opened
    if state == "erection_partial":
        cage_rng = jsnum.mulberry32(jsnum.seed_for(jsnum.seed_for(scene_seed, el.id), "bars"))
        boxes, bars, info = _cage_parts(f, base, p.top, el.role == "wall", cage_rng)
        p.boxes.extend(boxes)
        p.info.update(info)
        p = p._replace(bars=bars)
    return p


def formwork_top(el, storey, has_slab_above, scene_seed) -> float:
    """stages.js formworkTop: the formwork top of a column or wall, z1 under a slab, else min(z1, base + U(2.6, 3.3))
    from the first draw of the element's stream, as vertical_parts draws it; NaN when z1 is not finite."""
    z1 = jsnum.js_number(el.z1)
    if not math.isfinite(z1):
        return math.nan
    if jsnum.truthy(has_slab_above):
        return z1
    base = base_of(storey, el)
    return min(z1, base + jsnum.uniform(jsnum.mulberry32(jsnum.seed_for(scene_seed, el.id)),
                                        *PARAMS["formwork"]["topNoSlab"]))


# ------------------------------------------------------------------------------------------- the collision prisms

class Prism(NamedTuple):
    """stages.js prism: a collision solid, the plan box obb {cx, cy, ux, uy, a, b} (unit u, a >= b, the element's
    frame grown by a margin) from z0 up to z1."""
    obb: dict
    z0: float
    z1: float


def _prism(f: Frame, grow: float, z0: float, z1: float) -> Prism | None:
    """stages.js prism: f's box grown by grow on a and b from z0 to z1, or None unless both are finite and z1 > z0."""
    if not (math.isfinite(z0) and math.isfinite(z1) and z1 > z0):
        return None
    return Prism({"cx": f.cx, "cy": f.cy, "ux": f.ux, "uy": f.uy, "a": f.a + grow, "b": f.b + grow}, z0, z1)


def obstacle_of(el, storey, state, has_slab_above, scene_seed) -> Prism | None:
    """stages.js obstacleOf (1126-1156), the collision prism of an element: None for no element, a slab (slabs collide
    as polygons), an element without a frame or a prism with z1 <= z0. A beam, stair or other element: its box from z0
    to z1 whatever the state. A column or wall by state: concrete its box from z0 to z1; formwork, stripping_partial
    and erection_partial its box grown by 0.12 m from base_of to formwork_top; starter_bars its box grown by 0.05 m
    from base_of to base_of + 1.4; any other state None. storey is the element's storey record (None where
    JavaScript's would be undefined); scene_seed is formwork_top's."""
    if el is None or el.role == "slab":
        return None
    f = frame_of(el)
    if f is None:
        return None
    z0, z1 = jsnum.js_number(el.z0), jsnum.js_number(el.z1)
    if not states.is_vertical(el):
        return _prism(f, 0, z0, z1)
    grow = PARAMS["obstacle"]
    base = base_of(storey, el)
    if state == "concrete":
        return _prism(f, 0, z0, z1)
    if state in ("formwork", "stripping_partial", "erection_partial"):      # stages.js formwork and HALF_STATES
        return _prism(f, grow["formworkGrow"], base, formwork_top(el, storey, has_slab_above, scene_seed))
    if state == "starter_bars":
        return _prism(f, grow["starterGrow"], base, base + grow["starterHeight"])
    return None


# ------------------------------------------------------------------------------------------- the ceiling formwork

def ceiling_formwork(elements, k, eff) -> tuple[list[Plate], list[DeckBox]]:
    """stages.js ceilingFormwork: while eff.state[k] is in SHORING_STATES, the plywood where the slabs and beams of
    storey k + 1 will be, in element order; ([], []) otherwise and when elements is no list or tuple.

    A slab with a footprint ring of 3 points or more and a finite z0 gives a Plate from z0 + 0.005 - 0.021 to
    z0 + 0.005 holding its own footprint and holes. A beam with a frame and finite z0 and z1 gives three DeckBoxes on
    its axis, as long as its obb grown by 0.024 m: the bottom (0.048 m wider than the beam) from z0 - 0.016 to
    z0 + 0.005, then the side forms at v = +(b + 0.0135) and -(b + 0.0135), 0.021 m thick, from z0 - 0.016 to the
    lowest z0 of the storey-(k + 1) slabs that hold the beam centre (footprint minus holes) + 0.005 - 0.021, or to
    the beam's z1 - 0.003 without such a slab. A box with no height is left out."""
    plates, boxes = [], []
    if jsnum.at(getattr(eff, "state", None), k) not in states.SHORING_STATES or not isinstance(elements, (list, tuple)):
        return plates, boxes
    above = [e for e in elements if e is not None and jsnum.js_number(e.storey) == k + 1]

    def plate_slab(e) -> bool:                 # stages.js's slabs filter
        return e.role == "slab" and _is_ring(e.footprint) and math.isfinite(jsnum.js_number(e.z0))

    slabs = [e for e in above if plate_slab(e)]
    ply, gap, lift = DECK["ply"], DECK["gap"], DECK["lift"]
    for e in above:
        if e.role == "slab":
            if not plate_slab(e):
                continue
            z1 = jsnum.js_number(e.z0) + lift
            plates.append(Plate(e.id, e.footprint, e.holes if isinstance(e.holes, (list, tuple)) else (), z1 - ply, z1))
            continue
        if e.role != "beam":
            continue
        f = frame_of(e)
        bz0, bz1 = jsnum.js_number(e.z0), jsnum.js_number(e.z1)
        if f is None or not math.isfinite(bz0) or not math.isfinite(bz1):
            continue
        over = [jsnum.js_number(s.z0) for s in slabs if _covers(s, f.cx, f.cy)]
        side_top = min(over) + lift - ply if over else bz1 - gap
        grow = gap + ply                       # the plywood's outer face in plan
        zb = bz0 + lift - ply                  # the bottom's underside: its top face lies lift above z0
        for part, lv, sy, z0, z1 in (("deck_beam_bottom", 0, 2 * (f.b + grow), zb, bz0 + lift),
                                     ("deck_beam_side", f.b + gap + 0.5 * ply, ply, zb, side_top),
                                     ("deck_beam_side", -(f.b + gap + 0.5 * ply), ply, zb, side_top)):
            if not (z1 > z0):
                continue
            cx, cy = _to_world(f, 0, lv)
            boxes.append(DeckBox(e.id, part, cx, cy, 0.5 * (z0 + z1), 2 * (f.a + grow), sy, z1 - z0, f.yaw))
    return plates, boxes


def _in_ring(x, y, ring) -> bool:
    """stages.js inRingEvenOdd (app.js pointInRing is the same): whether (x, y) lies inside the ring, even-odd rule."""
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > y) != (yj > y) and x < ((xj - xi) * (y - yi)) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _is_ring(r) -> bool:
    """stages.js isRing: a list or tuple of 3 points or more."""
    return isinstance(r, (list, tuple)) and len(r) >= 3


def _covers(slab, x, y) -> bool:
    """stages.js covers: (x, y) lies in the slab's footprint and in none of its holes that are rings."""
    holes = slab.holes if isinstance(slab.holes, (list, tuple)) else ()
    return _in_ring(x, y, slab.footprint) and not any(_is_ring(h) and _in_ring(x, y, h) for h in holes)


# ------------------------------------------------------------------------------------------- the shoring props

def prop_layout(pkg, k, first_id, keep_out=()) -> list[Prop]:
    """app.js propLayout for storey k, with the ids first_id, first_id + 1, ... in grid order (i = id -
    len(pkg.elements)).

    The grid runs x = bounds_min[0] + 0.6, x += 1.2 while x < bounds_max[0], and y the same inside it. A point gets a
    prop when it lies in a floor slab of storey k (a slab with a footprint; the first one that holds the point outside
    its holes), at least 0.3 m from that slab's ring and from each of its holes; at least 0.35 m (obbDist, the obb as
    stored) from every storey-k element with an obb that is not a beam; outside the keep-out discs of storey k
    (keep_out: dicts with storey, x, y and r; a point within r of a centre is left out); and under a slab of storey
    k + 1. Its top is the lowest z0 of those slabs, or the z0 of the first storey-(k + 1) beam within 0.05 m of the
    point when that is lower; a prop lower than 1.2 m is left out. The prop stands from the storey's floor_top."""
    els = pkg.elements
    storey = jsnum.at(pkg.meta["storeys"], k)
    floors = [e for e in els if e.role == "slab" and _same_number(e.storey, k) and jsnum.truthy(e.footprint)]
    ceil = [e for e in els if e.role == "slab" and _same_number(e.storey, k + 1) and jsnum.truthy(e.footprint)]
    if not floors or not ceil:
        return []
    beams = [(e, _obb_values(e.obb)) for e in els if e.role == "beam" and _same_number(e.storey, k + 1)
             and jsnum.truthy(e.obb)]
    blockers = [_obb_values(e.obb) for e in els if jsnum.truthy(e.obb) and _same_number(e.storey, k)
                and e.role != "beam"]
    path = [(p["x"], p["y"], jsnum.js_number(p["r"])) for p in keep_out
            if jsnum.truthy(p) and _same_number(p.get("storey"), k) and _finite_number(p.get("x"))
            and _finite_number(p.get("y")) and jsnum.js_number(p.get("r", jsnum.UNDEFINED)) > 0]
    ys = _grid(pkg.bounds_min[1], pkg.bounds_max[1])
    out = []
    for x in _grid(pkg.bounds_min[0], pkg.bounds_max[0]):
        for y in ys:
            fl = next((f for f in floors if _in_slab(x, y, f)), None)
            if fl is None:
                continue
            if _dist_to_ring(x, y, fl.footprint) < 0.3 or any(_dist_to_ring(x, y, hl) < 0.3 for hl in fl.holes or ()):
                continue
            if any(_obb_dist(x, y, o) < 0.35 for o in blockers):
                continue
            if path and any(jsnum.js_hypot(x - px, y - py) <= r for px, py, r in path):
                continue
            over = [f for f in ceil if _in_slab(x, y, f)]
            if not over:                       # open sky or a hole above: no prop
                continue
            slab_under = min(jsnum.js_number(f.z0) for f in over)
            beam = next((e for e, o in beams if _obb_dist(x, y, o) < 0.05), None)
            top = min(jsnum.js_number(beam.z0), slab_under) if beam is not None else slab_under
            floor_top = jsnum.js_number(storey.get("floor_top", jsnum.UNDEFINED))
            if top - floor_top < 1.2:
                continue
            out.append(Prop(first_id + len(out) - len(els), first_id + len(out), x, y, floor_top, top))
    return out


def _grid(lo, hi) -> list[float]:
    """One axis of propLayout's grid: v = lo + 0.6, then v += 1.2 (a running sum, as JavaScript adds) while v < hi."""
    out = []
    v = lo + 0.6
    while v < hi:
        out.append(v)
        v += 1.2
    return out


def _in_slab(x, y, slab) -> bool:
    """app.js inSlab: (x, y) lies in the slab's footprint and in none of its holes."""
    return _in_ring(x, y, slab.footprint) and not any(_in_ring(x, y, hole) for hole in slab.holes or ())


def _dist_to_ring(x, y, ring) -> float:
    """app.js distToRing: the distance from (x, y) to the nearest edge of the closed ring (Math.hypot)."""
    d = math.inf
    j = len(ring) - 1
    for i in range(len(ring)):
        ax, ay = ring[j][0], ring[j][1]
        bx, by = ring[i][0], ring[i][1]
        ex, ey = bx - ax, by - ay
        lq = ex * ex + ey * ey
        t = max(0.0, min(1.0, ((x - ax) * ex + (y - ay) * ey) / lq)) if lq > 0 else 0.0
        d = min(d, jsnum.js_hypot(x - (ax + t * ex), y - (ay + t * ey)))
        j = i
    return d


def _obb_values(o) -> tuple[float, ...]:
    """(cx, cy, ux, uy, a, b) of an obb as obbDist reads them, through Number and without normalising the axis."""
    return tuple(jsnum.js_number(o.get(key, jsnum.UNDEFINED)) for key in ("cx", "cy", "ux", "uy", "a", "b"))


def _obb_dist(x, y, o) -> float:
    """app.js obbDist: the plan distance from (x, y) to the obb o = (cx, cy, ux, uy, a, b), 0 inside it."""
    cx, cy, ux, uy, a, b = o
    dx, dy = x - cx, y - cy
    u = dx * ux + dy * uy
    v = -dx * uy + dy * ux
    return jsnum.js_hypot(max(abs(u) - a, 0.0), max(abs(v) - b, 0.0))


def prop_parts(prop: Prop) -> list[PropPart]:
    """The four parts of a prop as app.js buildParts draws them (666-670), with h = min(1.75, z1 - z0 - 0.35): the
    outer tube (diameter 0.06) from z0 to z0 + h, the inner tube (0.048) from z0 + h to z1 - 0.02, the base plate
    (0.15 square, 0.012 thick) on z0 and the head plate (0.16 square, 0.024 thick) ending at z1."""
    h = min(1.75, prop.z1 - prop.z0 - 0.35)
    return [PropPart("outer", "cyl", prop.x, prop.y, prop.z0, prop.z0 + h, 0.06),
            PropPart("inner", "cyl", prop.x, prop.y, prop.z0 + h, prop.z1 - 0.02, 0.048),
            PropPart("base", "box", prop.x, prop.y, prop.z0, prop.z0 + 0.012, 0.15),
            PropPart("head", "box", prop.x, prop.y, prop.z1 - 0.024, prop.z1, 0.16)]


def colour_index(instance_id, i, n) -> int:
    """app.js addInst's colour (636-637): ((Math.imul(id + 1, 2654435761) ^ Math.imul(i + 1, 40503)) >>> 0) % n for
    the part of instance id instance_id at index i of the scene-wide list that takes a palette of n colours."""
    return (jsnum.u32(jsnum.imul(instance_id + 1, 2654435761)) ^ jsnum.u32(jsnum.imul(i + 1, 40503))) % n


# ------------------------------------------------------------------------------------------- one scene draw

def draw_parts(pkg, eff: states.Effective) -> DrawParts:
    """The parts that app.js buildParts draws for the states eff (states.effective_for_draw), seeded with
    eff.scene_seed.

    vertical: the columns and walls of the storeys in element order that have a state, except concrete under a
    ceiling, each with has_slab_above = states.ceiling_above(eff, storey) and its open faces. deck: the ceiling
    formwork of every formwork_deck storey, per storey its beams' boxes, then its slabs' plates. props: the props of
    every formwork_deck storey in storey order, with the ids len(pkg.elements) + i. The clamp colours count i over the
    scene's clamp members in element order, then box order (CLAMP_COLOUR_COUNT colours); the prop colours over the
    props (PROP_COLOUR_COUNT colours)."""
    storeys = pkg.meta["storeys"]
    n = len(storeys)
    vertical = {}
    for el in pkg.elements:
        if not states.is_vertical(el):
            continue
        k = el.storey
        if k >= n:
            continue
        st = states.state_of_element(el, eff)  # its own state on a mixed storey, else its storey's
        if st is None:
            continue
        has_above = states.ceiling_above(eff, k)
        if st == "concrete" and has_above:
            continue
        vertical[el.id] = vertical_parts(el, jsnum.at(storeys, k), st, has_above, eff.scene_seed,
                                         states.open_faces_of(el, eff))
    deck = {}
    props = []
    shoring = [k for k in range(n) if jsnum.at(eff.state, k) in states.SHORING_STATES]
    for k in shoring:
        plates, boxes = ceiling_formwork(pkg.elements, k, eff)
        for item in [*boxes, *plates]:
            deck.setdefault(item.id, []).append(item)
    for k in shoring:
        props.extend(prop_layout(pkg, k, len(pkg.elements) + len(props)))
    clamp_colour = {}
    count = 0
    for host, vp in vertical.items():
        clamp_colour[host] = []
        for b in vp.boxes:
            if b.part == "clamp":
                clamp_colour[host].append(colour_index(host, count, CLAMP_COLOUR_COUNT))
                count += 1
    prop_colour = [colour_index(p.id, p.i, PROP_COLOUR_COUNT) for p in props]
    return DrawParts(vertical, deck, props, clamp_colour, prop_colour)


# ------------------------------------------------------------------------------------------- JavaScript readings

def _finite_number(x) -> bool:
    """JavaScript's Number.isFinite(x): x is a number, not a bool, and finite."""
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and math.isfinite(x)


def _same_number(x, k) -> bool:
    """JavaScript's x === k for the number k: x is a number, not a bool, equal to k."""
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and x == k
