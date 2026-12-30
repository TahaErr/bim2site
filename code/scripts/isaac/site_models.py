"""Realistic models of the site content kinds, built in code from each item's own parts and draws so that every model
keeps its item's box, heights, facing and materials.

Interface (M3 Tasks 7 and 7a; the workers come with figures.py in Task 8):
- ModelMesh(key, mesh): the triangles of one material key (meshes.Mesh: float64 in the item frame, float32 in the
  world after shapes.to_world).
- model_rng(scene_seed, clutter_seed, item_id, what) -> stream: mulberry32(seed_for(seed_for(seed_for(seed_for(
  scene_seed, "site_model"), clutter_seed), item_id), what)), the draws of a model's own choices (debris corners and
  rubble), never an item's own stream.
- item_model(item, side, scene_seed, clutter_seed) -> [ModelMesh]: the model of an item of clutter.clutter_layout
  (or build_item) with its clutter.Side, in the item frame (u along the item's yaw, v across, z up from its floor),
  one ModelMesh per key in the order the keys first occur. ValueError for a kind without a model here.
- item_bounds(side) -> (umin, umax, vmin, vmax, zmin, zmax): the item's box in its frame as clutter.frame_parts
  computes it from side.local before framing; box_excess(points, side) -> float: the largest distance of item-frame
  points outside item_bounds, 0.0 inside.
- DETAIL_MATS (the keys a model may add to its parts' mats, by kind or subkind) and TRIANGLE_BUDGET (the triangles
  allowed per item, by kind or by material_stack's subkind; per prop for a prop field, per unit for a barrier and per
  cone for cones).
Rules (the plan's Task 7): every point lies inside item_bounds (within 1e-9 m in the item frame), the model reaches
the box's top and bottom within 1 mm (debris: its top within its first chunk's inward corner moves) and spans at least
90 % of its length and width, keeps the browser's facing (a wheelbarrow's wheel at +u, an upright reel's axis along u),
and uses as keys only its parts' mats and DETAIL_MATS of its kind and subkind. Normals are unit and no triangle is
smaller than 1e-10 m^2. The module reads and writes no file and imports numpy, meshes, shapes, clutter and jsnum.

The added kinds (Task 7a). A step ladder's front and rear rails lean from the floor at -+D / 2 to meet under its top
cap, with treads every 0.25 m between the front rails and a spreader bar on each side; a straight ladder lies flat, two
rails and rungs every 0.28 m. Treads, rungs and spreaders are aluminium, rails and cap the ladder's own mat. A plastic
barrier unit has a trapezoid section (its top 0.4 of its base width), two lugs at each end and a fill cap; a barricade
has two steel_galv leg frames and a rail 0.20 m high whose stripes, 0.1524 m wide at 45 deg, alternate
barricade_orange and retro_white (MUTCD 2009 section 6F.68). A cone stands on a square base plate 0.03 m thick and
carries retro_white bands: one 0.15 m wide 0.08 m under its top and one 0.10 m wide 0.05 m under that on cones of
0.70 m and more (MUTCD 2009 section 6F.64), one 0.10 m band 0.08 m under the top on the smaller ones. Litter: a paper
sheet 0.5 mm thick curled about its long axis, scraps as thin plates, wrappers crumpled (model_rng "crumple"),
bottles and cans lathed, offcuts as boxes and 10-sided bars. Every other size of these models is an estimate (the
constants of the section "the added kinds").
"""
from __future__ import annotations

import math
from typing import Callable, NamedTuple

import numpy as np

import clutter
import jsnum
import shapes
from meshes import Mesh

DETAIL_MATS = {"rebar_bundle": ("steel_dark",), "bucket": ("steel_galv",), "cone": ("plastic_black", "retro_white"),
               "barricade": ("retro_white", "steel_galv"), "step": ("aluminium",), "straight": ("aluminium",)}
TRIANGLE_BUDGET = {"panel_stack": 2000, "rebar_bundle": 5000, "block_pallet": 4000, "bags": 6000,
                   "timber_stack": 3000, "wheelbarrow": 3000, "bucket": 800, "debris": 2500, "cable_reel": 2000,
                   "prop_field": 400, "ladder": 2000, "barrier": 1500, "cone": 500, "litter": 1500, "worker": 6000,
                   "worker_low": 6000}
WIRE = 0.004                                   # m: a rebar bundle's tie wire, square in section
BAR_SIDES = 10                                 # sides of a model's rebar
DECK = 0.022                                   # m: a pallet's deck boards (the browser's deck)
BLOCK_LENGTH = {"block_aerated": 0.60, "block_grey": 0.40, "block_pumice": 0.40, "block_brick": 0.29}
BLOCK_ROW = 0.20                               # m: the width of a row of blocks (an estimate)
JOINT = 0.004                                  # m: a mortar-free joint between blocks
BAG_EDGE = 0.02                                # m: a bag's edge radius
BAG_BULGE = 0.15                               # a bag's top bulge, of its height


class ModelMesh(NamedTuple):
    """The triangles of one material key of a model: key (a mat name) and mesh (meshes.Mesh)."""
    key: str
    mesh: Mesh


def model_rng(scene_seed, clutter_seed, item_id, what: str) -> Callable[[], float]:
    """The stream of a model's own choice what for the item item_id (module docstring)."""
    root = jsnum.seed_for(jsnum.seed_for(scene_seed, "site_model"), clutter_seed)
    return jsnum.mulberry32(jsnum.seed_for(jsnum.seed_for(root, item_id), what))


def item_bounds(side) -> tuple[float, float, float, float, float, float]:
    """(umin, umax, vmin, vmax, zmin, zmax) of side.local as clutter.frame_parts computes them before framing: an
    upright cylinder sx / 2 each way, any other part (|cos dyaw| sx + |sin dyaw| sy) / 2 along u and (|sin dyaw| sx +
    |cos dyaw| sy) / 2 across, with js_cos and js_sin, and lz -+ sz / 2."""
    umin = vmin = zmin = math.inf
    umax = vmax = zmax = -math.inf
    for p in side.local:
        if p["shape"] == "cyl" and p["axis"] == "z":
            eu = ev = p["sx"] / 2
        else:
            cd, sd = abs(jsnum.js_cos(p["dyaw"])), abs(jsnum.js_sin(p["dyaw"]))
            eu = (cd * p["sx"] + sd * p["sy"]) / 2
            ev = (sd * p["sx"] + cd * p["sy"]) / 2
        umin, umax = min(umin, p["lu"] - eu), max(umax, p["lu"] + eu)
        vmin, vmax = min(vmin, p["lv"] - ev), max(vmax, p["lv"] + ev)
        zmin, zmax = min(zmin, p["lz"] - p["sz"] / 2), max(zmax, p["lz"] + p["sz"] / 2)
    return umin, umax, vmin, vmax, zmin, zmax


def box_excess(points, side) -> float:
    """The largest distance of item-frame points (n, 3) outside item_bounds(side); 0.0 when all lie inside."""
    umin, umax, vmin, vmax, zmin, zmax = item_bounds(side)
    p = np.asarray(points, np.float64)
    du = np.maximum(np.maximum(umin - p[:, 0], p[:, 0] - umax), 0.0)
    dv = np.maximum(np.maximum(vmin - p[:, 1], p[:, 1] - vmax), 0.0)
    dz = np.maximum(np.maximum(zmin - p[:, 2], p[:, 2] - zmax), 0.0)
    return float(np.sqrt(du ** 2 + dv ** 2 + dz ** 2).max()) if len(p) else 0.0


# ------------------------------------------------------------------------------------------- building blocks

class _Model:
    """The meshes of a model by key, in the order the keys first occur."""

    def __init__(self):
        self.parts: dict[str, list[Mesh]] = {}

    def add(self, key: str, mesh: Mesh) -> None:
        self.parts.setdefault(key, []).append(mesh)

    def done(self) -> list[ModelMesh]:
        return [ModelMesh(key, shapes.join(meshes)) for key, meshes in self.parts.items()]


def _block(sx, sy, z0, z1, lu=0.0, lv=0.0, dyaw=0.0) -> Mesh:
    """A box of plan sizes sx (along u turned by dyaw) and sy from z0 to z1 centred at (lu, lv)."""
    return shapes.moved(shapes.box(sx, sy, z1 - z0), shapes.rotation_z(dyaw), (lu, lv, 0.5 * (z0 + z1)))


def _part_box(p) -> Mesh:
    """The box of a box part as the browser draws it."""
    return _block(p["sx"], p["sy"], p["lz"] - p["sz"] / 2, p["lz"] + p["sz"] / 2, p["lu"], p["lv"], p["dyaw"])


def _bar(radius, length, sides=BAR_SIDES) -> Mesh:
    """A closed prism of sides faces round the z axis from 0 to length, its caps fans of sides - 2 triangles."""
    a = [2 * math.pi * k / sides for k in range(sides)]
    ring = [(radius * math.cos(t), radius * math.sin(t)) for t in a]
    points, normals, st = [], [], []
    for k in range(sides):
        (x0, y0), (x1, y1) = ring[k], ring[(k + 1) % sides]
        n0 = (math.cos(a[k]), math.sin(a[k]), 0.0)
        n1 = (math.cos(a[(k + 1) % sides]), math.sin(a[(k + 1) % sides]), 0.0)
        s0, s1 = radius * a[k], radius * (a[k] + 2 * math.pi / sides)
        for p, n, t in (((x0, y0, 0.0), n0, (s0, 0.0)), ((x1, y1, 0.0), n1, (s1, 0.0)),
                        ((x1, y1, length), n1, (s1, length)), ((x0, y0, 0.0), n0, (s0, 0.0)),
                        ((x1, y1, length), n1, (s1, length)), ((x0, y0, length), n0, (s0, length))):
            points.append(p)
            normals.append(n)
            st.append(t)
    for k in range(1, sides - 1):
        for (x, y), z, n in ((ring[0], 0.0, (0, 0, -1)), (ring[k + 1], 0.0, (0, 0, -1)), (ring[k], 0.0, (0, 0, -1)),
                             (ring[0], length, (0, 0, 1)), (ring[k], length, (0, 0, 1)),
                             (ring[k + 1], length, (0, 0, 1))):
            points.append((x, y, z))
            normals.append(n)
            st.append((x, y))
    return Mesh(np.asarray(points, np.float64), np.asarray(normals, np.float64), np.asarray(st, np.float64))


def _along_u(mesh: Mesh, lu, lv, zc, length, dyaw=0.0) -> Mesh:
    """A mesh built along z from 0 to length laid along u (turned by dyaw), its middle at (lu, lv, zc)."""
    r = shapes.rotation_z(dyaw) @ shapes.rotation_y(math.pi / 2)
    shifted = shapes.moved(mesh, np.eye(3), (0.0, 0.0, -length / 2))
    return shapes.moved(shifted, r, (lu, lv, zc))


def _upright(mesh: Mesh, lu, lv, z0) -> Mesh:
    return shapes.moved(mesh, np.eye(3), (lu, lv, z0))


def _torus(major, minor, segments, around) -> Mesh:
    """A closed ring about the z axis: a circle of radius minor (around points) at radius major, centred at z 0."""
    prof = [(major + minor * math.cos(2 * math.pi * k / around - math.pi / 2),
             minor * math.sin(2 * math.pi * k / around - math.pi / 2)) for k in range(around + 1)]
    prof[-1] = prof[0]
    return shapes.lathe(prof, segments)


def _flat(points) -> Mesh:
    """Triangles of the given corner points ((3T, 3)), each with its own flat normal (right-hand winding)."""
    p = np.asarray(points, np.float64).reshape(-1, 3, 3)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    normals = np.repeat(n, 3, axis=0)
    flat = p.reshape(-1, 3)
    axis = np.argmax(np.abs(normals), axis=1)
    st = np.where(axis[:, None] == 2, flat[:, [0, 1]], np.where(axis[:, None] == 1, flat[:, [0, 2]], flat[:, [1, 2]]))
    return Mesh(flat, normals, st)


def _quad(a, b, c, d) -> list:
    """The two triangles of the quad a b c d (right-hand winding)."""
    return [a, b, c, a, c, d]


def _rect(a, b, z) -> list:
    return [(-a, -b, z), (a, -b, z), (a, b, z), (-a, b, z)]


# ------------------------------------------------------------------------------------------- the kinds

def _bearers(model, side) -> None:
    for p in side.local:
        if p["mat"] == "timber" and p["shape"] == "box":
            model.add("timber", _part_box(p))


def _panel_stack(item, side, rng_of) -> list[ModelMesh]:
    """Each pack's sheets as boards tp - 0.001 thick with 1 mm gaps under them, the lowest board tp thick, so that
    each pack keeps the browser's height; a steel-framed panel as a perimeter of flat bars, two ribs and a 4 mm face
    plate; the bearers."""
    model = _Model()
    _bearers(model, side)
    s = side.sizes
    tp, n, m = s["tp"], int(s["n"]), int(s["m"])
    steel = side.spec["pal"] >= 5
    packs = [p for p in side.local if p["mat"] != "timber"]
    for i, p in enumerate(packs):
        z0, z1 = p["lz"] - p["sz"] / 2, p["lz"] + p["sz"] / 2
        L, W = p["sx"], p["sy"]
        parts = []
        if steel:
            e = 0.008                                      # a flat bar's thickness
            plate = 0.004
            parts.append(_block(L, W, z1 - plate, z1))
            for sgn in (-1, 1):
                parts.append(_block(L, e, z0, z1 - plate, 0.0, sgn * (W / 2 - e / 2)))
                parts.append(_block(e, W - 2 * e, z0, z1 - plate, sgn * (L / 2 - e / 2), 0.0))
                parts.append(_block(e, W - 2 * e, z0, z1 - plate, sgn * L / 6, 0.0))
        else:
            cnt = n // m + (1 if i < n % m else 0)
            for b in range(cnt):
                lo = z0 + b * tp + (0.001 if b else 0.0)
                parts.append(_block(L, W, lo, z0 + (b + 1) * tp if b < cnt - 1 else z1))
        r = shapes.rotation_z(p["dyaw"])
        for mesh in parts:
            model.add(p["mat"], shapes.moved(mesh, r, (p["lu"], p["lv"], 0.0)))
    return model.done()


def _rebar_bundle(item, side, rng_of) -> list[ModelMesh]:
    """Round bars (BAR_SIDES sides): the top layer side by side, their tops WIRE under the item's top, each of the
    length and u offset of the browser's top bar nearest to it; the two outer columns of bars of length L from the
    tie wire's bottom up to the top layer, WIRE inside the bundle's sides; two tie wires at +-0.3 L round the bars,
    reaching the top; the inner bars as one core box whose ends lie 5 mm inside the bars' ends; the bearers."""
    model = _Model()
    _bearers(model, side)
    s = side.sizes
    L, W, H, dia, hb = s["L"], s["W"], s["H"], s["dia"], s["hb"]
    top = hb + H
    tops = [p for p in side.local if p["shape"] == "cyl"]
    nt = len(tops)
    browser_v = [-W / 2 + dia / 2 + (j * (W - dia)) / (nt - 1) for j in range(nt)]
    m = math.floor((W - 2 * WIRE) / dia)
    layer_z = top - WIRE - dia / 2
    for i in range(m):
        v = -(m - 1) * dia / 2 + i * dia
        j = min(range(nt), key=lambda k: abs(browser_v[k] - v))
        model.add("rebar", _along_u(_bar(dia / 2, tops[j]["sx"]), tops[j]["lu"], v, layer_z, tops[j]["sx"]))
    column_v = W / 2 - WIRE - dia / 2
    z = hb + WIRE + dia / 2
    while z + dia / 2 <= layer_z - dia / 2 + 1e-12:
        for sgn in (-1, 1):
            model.add("rebar", _along_u(_bar(dia / 2, L), 0.0, sgn * column_v, z, L))
        z += dia
    core = W / 2 - WIRE - dia
    if core > 0 and layer_z - dia / 2 > hb + WIRE:
        model.add("rebar", _block(L - 0.010, 2 * core, hb + WIRE, layer_z - dia / 2))
    for sgn in (-1, 1):
        u = sgn * 0.3 * L
        model.add("steel_dark", _block(WIRE, W, top - WIRE, top, u, 0.0))
        model.add("steel_dark", _block(WIRE, W, hb, hb + WIRE, u, 0.0))
        for side_v in (-1, 1):
            model.add("steel_dark", _block(WIRE, WIRE, hb + WIRE, top - WIRE, u, side_v * (W / 2 - WIRE / 2)))
    return model.done()


def _pallet(model, deck, runners) -> None:
    """A pallet: deck boards across the deck part's width with gaps (7 boards, 0.10 m wide), the runners."""
    z0, z1 = deck["lz"] - deck["sz"] / 2, deck["lz"] + deck["sz"] / 2
    W = deck["sy"]
    boards = 7
    width = min(0.10, W / boards)
    gap = (W - boards * width) / (boards - 1)
    for k in range(boards):
        v = -W / 2 + width / 2 + k * (width + gap)
        model.add("pallet", _block(deck["sx"], width, z0, z1, deck["lu"], deck["lv"] + v))
    for p in runners:
        model.add("pallet", _part_box(p))


def _split(total: float, piece: float, joint: float) -> list[tuple[float, float]]:
    """(centre, size) of the pieces that fill total with joints between them, about piece long each."""
    n = max(1, round((total + joint) / (piece + joint)))
    size = (total - (n - 1) * joint) / n
    return [(-total / 2 + size / 2 + k * (size + joint), size) for k in range(n)]


def _block_pallet(item, side, rng_of) -> list[ModelMesh]:
    """The pallet and every course as single blocks with JOINT joints (block lengths BLOCK_LENGTH along u, rows
    BLOCK_ROW wide)."""
    model = _Model()
    pallet = [p for p in side.local if p["mat"] == "pallet"]
    _pallet(model, pallet[0], pallet[1:])
    block = clutter.BLOCKS[side.spec["block"]]
    for p in side.local:
        if p["mat"] != block["mat"]:
            continue
        z0, z1 = p["lz"] - p["sz"] / 2, p["lz"] + p["sz"] / 2
        for u, su in _split(p["sx"], BLOCK_LENGTH[block["mat"]], JOINT):
            for v, sv in _split(p["sy"], BLOCK_ROW, JOINT):
                model.add(block["mat"], _block(su, sv, z0, z1, p["lu"] + u, p["lv"] + v))
    return model.done()


def _pillow(sx, sy, sz) -> Mesh:
    """A bag inside its box (sx, sy, sz from z 0): a rounded pillow with one chamfer step of BAG_EDGE on its edges and
    its top bulging BAG_BULGE of its height, the top a 3 x 3 grid whose inner corners reach sz (44 triangles)."""
    a, b = sx / 2, sy / 2
    r = min(BAG_EDGE, a / 3, b / 3, sz / 4)
    bulge = BAG_BULGE * sz
    rings = [_rect(a - r, b - r, 0.0), _rect(a, b, r), _rect(a, b, sz - bulge - r), _rect(a - r, b - r, sz - bulge)]
    tris = []
    lo = rings[0]
    tris += _quad(lo[0], lo[3], lo[2], lo[1])
    for r0, r1 in zip(rings, rings[1:]):
        for k in range(4):
            tris += _quad(r0[k], r0[(k + 1) % 4], r1[(k + 1) % 4], r1[k])
    xs = [-(a - r), -(a - r) / 3, (a - r) / 3, a - r]
    ys = [-(b - r), -(b - r) / 3, (b - r) / 3, b - r]

    def top(i, j):
        inner = 0 < i < 3 and 0 < j < 3
        return (xs[i], ys[j], sz if inner else sz - bulge)
    for i in range(3):
        for j in range(3):
            tris += _quad(top(i, j), top(i + 1, j), top(i + 1, j + 1), top(i, j + 1))
    return _flat(tris)


def _bags(item, side, rng_of) -> list[ModelMesh]:
    """Each bag a pillow at the browser's bag position and turn, on the pallet when the spec draws one."""
    model = _Model()
    pallet = [p for p in side.local if p["mat"] == "pallet"]
    if pallet:
        _pallet(model, pallet[0], pallet[1:])
    for p in side.local:
        if p["mat"] == "pallet":
            continue
        z0 = p["lz"] - p["sz"] / 2
        model.add(p["mat"], shapes.moved(_pillow(p["sx"], p["sy"], p["sz"]), shapes.rotation_z(p["dyaw"]),
                                         (p["lu"], p["lv"], z0)))
    return model.done()


def _timber_stack(item, side, rng_of) -> list[ModelMesh]:
    """The boards at the browser's positions and turns, sawn square, and the bearers."""
    model = _Model()
    for p in side.local:
        model.add(p["mat"], _part_box(p))
    return model.done()


def _pan(Lt, Wt, zt, zr, taper, wall) -> Mesh:
    """A tapered pan: the rim Lt x Wt at zr, the bottom taper smaller on each side at zt, its walls wall thick (an
    inner surface wall inside and above the outer one, joined along the rim)."""
    outer = [_rect(Lt / 2 - taper, Wt / 2 - taper, zt), _rect(Lt / 2, Wt / 2, zr)]
    inner = [_rect(Lt / 2 - taper - wall, Wt / 2 - taper - wall, zt + wall), _rect(Lt / 2 - wall, Wt / 2 - wall, zr)]
    tris = []
    b = outer[0]
    tris += _quad(b[0], b[3], b[2], b[1])
    for k in range(4):
        tris += _quad(outer[0][k], outer[0][(k + 1) % 4], outer[1][(k + 1) % 4], outer[1][k])
        tris += _quad(outer[1][k], outer[1][(k + 1) % 4], inner[1][(k + 1) % 4], inner[1][k])
        tris += _quad(inner[1][k], inner[1][(k + 1) % 4], inner[0][(k + 1) % 4], inner[0][k])
    i = inner[0]
    tris += _quad(i[0], i[1], i[2], i[3])
    return _flat(tris)


def _wheelbarrow(item, side, rng_of) -> list[ModelMesh]:
    """A tapered pan (its bottom 0.08 m smaller than the rim on each side) with a rolled rim tube, the fill as a mound
    when the browser has one, the handles, legs, feet, forks and cross bar as the browser places them (handles and legs
    round), the grips, the tyre as a swept circle of the drawn Dw and ww, the rim and hub discs and the axle; the
    wheel at +u."""
    model = _Model()
    s, sp = side.sizes, side.spec
    Dw, ww, Lt, Wt, Dt, zr = s["Dw"], s["ww"], s["Lt"], s["Wt"], s["Dt"], s["zr"]
    tray, frame = sp["tray"], sp["frame"] or sp["tray"]
    zt = zr - Dt
    model.add(tray, _pan(Lt, Wt, zt, zr, 0.08, 0.012))
    rim = 0.01
    loop = np.array([(x, y, zr - rim) for x, y, _ in _rect(Lt / 2 - rim, Wt / 2 - rim, 0.0)] +
                    [(-(Lt / 2 - rim), -(Wt / 2 - rim), zr - rim)])
    model.add(tray, shapes.tube(loop, rim, 6))
    if sp["fill"]:
        fill = next(p for p in side.local if p["mat"] == sp["fill"])
        top = fill["lz"] + fill["sz"] / 2
        h = min(0.06, 0.5 * fill["sz"])
        frac = (top - h - zt) / Dt
        rx = Lt / 2 - 0.08 * (1 - frac) - 0.014
        ry = Wt / 2 - 0.08 * (1 - frac) - 0.014
        model.add(sp["fill"], shapes.moved(shapes.ellipsoid(rx, ry, h, 16), np.eye(3), (0.0, 0.0, top - h)))
    for p in side.local:
        if p["lz"] - p["sz"] / 2 >= zt - 1e-12:            # the tray's bottom, walls and fill: the pan instead
            continue
        if p["shape"] == "cyl" and p["dyaw"] == 0:          # handle tubes and grips, lying along u
            mesh = _bar(p["sy"] / 2, p["sx"], 8)
            model.add(p["mat"], _along_u(mesh, p["lu"], p["lv"], p["lz"], p["sx"]))
        elif p["shape"] == "box" and p["mat"] == frame and p["sx"] == 0.03 and p["sy"] == 0.03:   # legs, round
            z0 = p["lz"] - p["sz"] / 2
            model.add(frame, _upright(_bar(0.015, p["sz"], 8), p["lu"], p["lv"], z0))
        elif p["shape"] == "box" and p["mat"] == frame:     # feet, forks and the cross bar
            model.add(frame, _part_box(p))
    lu_w = Lt / 2 + Dw / 2 - 0.03
    across = shapes.rotation_x(-math.pi / 2)              # z to +v: the wheel's axis across
    tyre = _torus(Dw / 2 - ww / 2, ww / 2, 24, 8)
    model.add("rubber", shapes.moved(tyre, across, (lu_w, 0.0, Dw / 2)))
    disc = (Dw - ww) * 0.98
    model.add("steel_galv", shapes.moved(shapes.cylinder(disc / 2, 0.6 * ww, 16), across,
                                         (lu_w, -0.3 * ww, Dw / 2)))
    hub = ww + 0.012
    model.add("steel_galv", shapes.moved(shapes.cylinder(0.45 * Dw / 2, hub, 12), across, (lu_w, -hub / 2, Dw / 2)))
    axle = ww + 0.06
    model.add("steel_galv", shapes.moved(shapes.cylinder(0.01, axle, 8), across, (lu_w, -axle / 2, Dw / 2)))
    return model.done()


def _bucket(item, side, rng_of) -> list[ModelMesh]:
    """Each bucket a frustum body (its bottom 0.85 of its top diameter, walls 3 mm), a rolled lip and a wire handle
    (steel_galv) folded down along the body under the lip on its +u side; the second bucket where the browser puts
    it."""
    model = _Model()
    mat = side.spec["mat"]
    bodies = [p for p in side.local if p["lz"] - p["sz"] / 2 == 0.0]
    lips = [p for p in side.local if p["lz"] - p["sz"] / 2 != 0.0]
    for body, lip in zip(bodies, lips):
        dia, h = body["sx"], lip["lz"] + lip["sz"] / 2
        rt, rb, top = dia / 2, 0.425 * dia, h - 0.025
        profile = [(0.0, 0.0), (rb, 0.0), (rt, top), (rt - 0.003, top), (rb - 0.003, 0.004), (0.0, 0.004)]
        model.add(mat, _upright(shapes.lathe(profile, 16), body["lu"], body["lv"], 0.0))
        tube = 0.0125
        model.add(mat, _upright(_torus(lip["sx"] / 2 - tube, tube, 16, 4), lip["lu"], lip["lv"], h - tube))
        rh = rt + 0.004
        drop = 0.3 * top
        path = np.array([(body["lu"] + rh * math.cos(a), body["lv"] + rh * math.sin(a),
                          top - 0.006 - drop * math.cos(a)) for a in np.linspace(-math.pi / 2, math.pi / 2, 7)])
        model.add("steel_galv", shapes.tube(path, 0.002, 4))
    return model.done()


def _debris(item, side, rng_of) -> list[ModelMesh]:
    """The base as a low rubble height field over the browser's base (8 x 8 cells, heights 40 to 100 % of the base's
    from model_rng "rubble"), and each chunk a box at the browser's chunk position and turn whose eight corners
    model_rng "debris" moves towards the chunk's centre by up to 25 % of the way."""
    model = _Model()
    base, chunks = side.local[0], side.local[1:]
    rubble, corners = rng_of("rubble"), rng_of("debris")
    a, b, hb = base["sx"] / 2, base["sy"] / 2, base["sz"]
    cells = 8
    xs = [-a + 2 * a * i / cells for i in range(cells + 1)]
    ys = [-b + 2 * b * j / cells for j in range(cells + 1)]
    hz = [[hb * (0.4 + 0.6 * rubble()) for _ in range(cells + 1)] for _ in range(cells + 1)]
    tris = []
    for i in range(cells):
        for j in range(cells):
            tris += _quad((xs[i], ys[j], hz[i][j]), (xs[i + 1], ys[j], hz[i + 1][j]),
                          (xs[i + 1], ys[j + 1], hz[i + 1][j + 1]), (xs[i], ys[j + 1], hz[i][j + 1]))
    for i in range(cells):                       # the four sides down to the floor, and the bottom
        tris += _quad((xs[i], -b, 0.0), (xs[i + 1], -b, 0.0), (xs[i + 1], -b, hz[i + 1][0]), (xs[i], -b, hz[i][0]))
        tris += _quad((xs[i + 1], b, 0.0), (xs[i], b, 0.0), (xs[i], b, hz[i][cells]), (xs[i + 1], b, hz[i + 1][cells]))
        tris += _quad((a, ys[i], 0.0), (a, ys[i + 1], 0.0), (a, ys[i + 1], hz[cells][i + 1]), (a, ys[i], hz[cells][i]))
        tris += _quad((-a, ys[i + 1], 0.0), (-a, ys[i], 0.0), (-a, ys[i], hz[0][i]), (-a, ys[i + 1], hz[0][i + 1]))
    tris += _quad((-a, -b, 0.0), (-a, b, 0.0), (a, b, 0.0), (a, -b, 0.0))
    model.add(base["mat"], shapes.moved(_flat(tris), np.eye(3), (base["lu"], base["lv"], 0.0)))
    for p in chunks:
        hx, hy, hz2 = p["sx"] / 2, p["sy"] / 2, p["sz"] / 2
        c = [(sx * hx, sy * hy, sz2 * hz2) for sz2 in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
        c = [(x * (1 - 0.25 * f), y * (1 - 0.25 * f), z * (1 - 0.25 * f)) for (x, y, z), f in
             ((q, corners()) for q in c)]
        # corners: 0 (-,-,-), 1 (+,-,-), 2 (-,+,-), 3 (+,+,-), then the same at +z: 4 to 7
        faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        tris = []
        for q in faces:
            tris += _quad(*(c[k] for k in q))
        model.add(p["mat"], shapes.moved(_flat(tris), shapes.rotation_z(p["dyaw"]), (p["lu"], p["lv"], p["lz"])))
    return model.done()


def _cable_reel(item, side, rng_of) -> list[ModelMesh]:
    """Two chamfered flange discs, the drum with the cable as stacked rings and the hub, about the reel's axis: along
    u at the height D / 2 when the browser stands the reel on its flanges, else upright from the floor."""
    model = _Model()
    s, sp = side.sizes, side.spec
    D, Wd, tf, Dc = s["D"], s["Wd"], s["tf"], s["Dc"]
    R, c = D / 2, min(0.01, tf / 3)
    flange = [(0.0, 0.0), (R - c, 0.0), (R, c), (R, tf - c), (R - c, tf), (0.0, tf)]
    rings = max(2, round((Wd - 2 * tf) / 0.04))       # coils about 0.04 m apart
    pitch = (Wd - 2 * tf) / rings
    drum = [(0.0, tf), (Dc / 2 - 0.006, tf)]
    for k in range(rings):
        drum += [(Dc / 2, tf + (k + 0.5) * pitch), (Dc / 2 - 0.006, tf + (k + 1) * pitch)]
    drum += [(0.0, Wd - tf)]
    hub_len = Wd + 0.02 if sp["upright"] else Wd + 0.01
    hub_from = -0.01 if sp["upright"] else 0.0
    meshes = [(sp["flange"], shapes.lathe(flange, 20)),
              (sp["flange"], shapes.moved(shapes.lathe(flange, 20), np.eye(3), (0.0, 0.0, Wd - tf))),
              (sp["cable"], shapes.lathe(drum, 20)),
              ("steel_dark", shapes.moved(shapes.cylinder(0.04, hub_len, 12), np.eye(3), (0.0, 0.0, hub_from)))]
    for key, mesh in meshes:
        if sp["upright"]:
            mesh = shapes.moved(shapes.moved(mesh, np.eye(3), (0.0, 0.0, -Wd / 2)), shapes.rotation_y(math.pi / 2),
                                (0.0, 0.0, R))
        model.add(key, mesh)
    return model.done()


def _prop_field(item, side, rng_of) -> list[ModelMesh]:
    """Each prop of the field (its five parts): base and head plates as the browser's boxes, round outer and inner
    tubes and the collar ring, each within its part's square."""
    model = _Model()
    for p in side.local:
        z0 = p["lz"] - p["sz"] / 2
        square = abs(p["sx"] - side.spec["plate"]) < 1e-12
        if square:
            model.add(p["mat"], _part_box(p))
        else:
            model.add(p["mat"], _upright(shapes.cylinder(min(p["sx"], p["sy"]) / 2, p["sz"], 12), p["lu"], p["lv"],
                                         z0))
    return model.done()


# ------------------------------------------------------------------------------------------- the added kinds

LADDER_RAIL = 0.065                            # m: a step ladder rail's depth, level (an estimate)
LADDER_RAIL_W = 0.025                          # m: a ladder rail's breadth across the ladder (an estimate)
TREAD_PITCH = 0.25                             # m: a step ladder's treads, from the floor up (the plan)
TREAD_DEPTH, TREAD_THICK = 0.08, 0.03          # m (estimates)
TREAD_CLEAR = 0.10                             # m: the least gap between the top tread and the top cap (an estimate)
TOP_CAP = 0.06                                 # m: a step ladder's top cap, high (an estimate)
SPREADER_AT, SPREADER_DEPTH, SPREADER_W = 0.45, 0.02, 0.006   # of the rails' height; m; m (estimates)
RUNG_PITCH = 0.28                              # m: a straight ladder's rungs (the plan)
RUNG_DIA, RUNG_END = 0.03, 0.15                # m: a rung, and the least gap of the end rungs to the rails' ends
BARRIER_TOP = 0.4                              # a plastic unit's top width, of its base width (the plan)
FILL_CAP_R, FILL_CAP_H = 0.06, 0.03            # m: a plastic unit's fill cap (an estimate)
LUG_L, LUG_W = 0.06, 0.12                      # m: an end lug, long and broad (an estimate)
LUGS = {1: ((0.15, 0.30), (0.55, 0.70)), -1: ((0.33, 0.48), (0.73, 0.88))}   # lug heights at +u and -u, of H
RAIL_H = 0.20                                  # m: a barricade's rail (MUTCD 2009 section 6F.68: 8 to 12 in)
STRIPE = 0.1524                                # m: its stripes, 6 in wide at 45 deg (MUTCD 2009 section 6F.68)
BOARD = 0.025                                  # m: the rail's thickness (an estimate)
LEG, LEG_IN, LEG_SPREADER = 0.035, 0.15, 0.35  # m: a leg's section; m: a frame in from the rail's end; of its height
CONE_PLATE = 0.03                              # m: a cone's base plate (the plan)
CONE_BASE = 0.36                               # the body's bottom radius, of the plate's side (an estimate)
CONE_TOP = 0.025                               # m: the body's top radius (an estimate)
CONE_TALL = 0.70                               # m: cones of this height and more carry two bands (MUTCD: 28 in)
BAND_PROUD, BAND_SINK = 0.0015, 0.002          # m: a band's faces outside and inside the body's surface
PAPER = 0.0005                                 # m: a paper sheet's thickness (the plan)
LITTER_SIDES = 10                              # sides of a bottle, a can, a rebar offcut and a paper sheet's arc
CRUMPLE = 0.25                                 # a wrapper's top corners move in and down by up to this share

_HEX_FACES = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))


def _hexa(c) -> Mesh:
    """The hexahedron of the eight corners c (index u + 2 v + 4 z of its low (0) and high (1) sides), faces flat."""
    tris = []
    for q in _HEX_FACES:
        tris += _quad(*(c[k] for k in q))
    return _flat(tris)


def _leaning_u(lo, hi, z0, z1, v0, v1) -> Mesh:
    """A rail leaning in the (u, z) plane: its section the quad of the edge lo = (u0, u1) at z0 and the edge hi at z1,
    from v0 to v1 across."""
    c = []
    for z, (a, b) in ((z0, lo), (z1, hi)):
        for v in (v0, v1):
            c += [(a, v, z), (b, v, z)]
    return _hexa(c)


def _leaning_v(u0, u1, lo, hi, z0, z1) -> Mesh:
    """A leg leaning in the (v, z) plane: its section the quad of the edge lo = (v0, v1) at z0 and the edge hi at z1,
    from u0 to u1 along."""
    c = []
    for z, (a, b) in ((z0, lo), (z1, hi)):
        for v in (a, b):
            c += [(u0, v, z), (u1, v, z)]
    return _hexa(c)


def _step_ladder(model, side) -> None:
    """Front rails from the floor at +u and rear rails from the floor at -u, leaning in to meet under the top cap,
    treads every TREAD_PITCH between the front rails, the top cap across the ladder's width, a spreader bar on each
    side between the front and rear rails."""
    s, mat = side.sizes, side.spec["mat"]
    H, W, D = s["H"], s["W"], s["D"]
    a, zt = LADDER_RAIL, H - TOP_CAP
    for v0, v1 in ((-W / 2, -W / 2 + LADDER_RAIL_W), (W / 2 - LADDER_RAIL_W, W / 2)):
        model.add(mat, _leaning_u((D / 2 - a, D / 2), (0.0, a), 0.0, zt, v0, v1))
        model.add(mat, _leaning_u((-D / 2, -D / 2 + a), (-a, 0.0), 0.0, zt, v0, v1))
    k = 1
    while k * TREAD_PITCH + TREAD_THICK / 2 <= zt - TREAD_CLEAR:
        z = k * TREAD_PITCH
        uc = (D / 2 - a / 2) - (D / 2 - a) * z / zt          # the front rails' middle line at z
        model.add("aluminium", _block(TREAD_DEPTH, W - 2 * LADDER_RAIL_W, z - TREAD_THICK / 2, z + TREAD_THICK / 2,
                                      uc, 0.0))
        k += 1
    model.add(mat, _block(2 * a + 0.04, W, zt, H))
    zs = SPREADER_AT * zt
    reach = (D / 2 - a) * (1 - zs / zt)                     # the rails' inner edges at zs
    for sgn in (-1, 1):
        model.add("aluminium", _block(2 * reach, SPREADER_W, zs - SPREADER_DEPTH / 2, zs + SPREADER_DEPTH / 2, 0.0,
                                      sgn * (W / 2 - LADDER_RAIL_W / 2)))


def _straight_ladder(model, side) -> None:
    """Two rails lying flat along u, the ladder's full height h, and round rungs across between them at mid height,
    every RUNG_PITCH and centred."""
    s, mat = side.sizes, side.spec["mat"]
    L, W, h = s["L"], s["W"], s["h"]
    for sgn in (-1, 1):
        model.add(mat, _block(L, LADDER_RAIL_W, 0.0, h, 0.0, sgn * (W / 2 - LADDER_RAIL_W / 2)))
    m = math.floor((L - 2 * RUNG_END) / RUNG_PITCH) + 1
    inner = W - 2 * LADDER_RAIL_W
    for k in range(m):
        u = -(m - 1) * RUNG_PITCH / 2 + k * RUNG_PITCH
        model.add("aluminium", _along_u(_bar(RUNG_DIA / 2, inner), u, 0.0, h / 2, inner, math.pi / 2))


def _ladder(item, side, rng_of) -> list[ModelMesh]:
    """A step ladder or a straight one lying on the floor; the treads, rungs and spreaders aluminium, the rails and the
    top cap the ladder's own mat."""
    model = _Model()
    (_step_ladder if side.spec["sub"] == "step" else _straight_ladder)(model, side)
    return model.done()


def _plastic_units(model, side) -> None:
    """Each unit: a body of a trapezoid section (base W, top BARRIER_TOP W) between its end lugs, two lugs at each end
    at heights LUGS, and a fill cap on the body's top, in the unit's colour."""
    s = side.sizes
    L, W, H = s["L"], s["W"], s["H"]
    zt = H - FILL_CAP_H
    body = L - 2 * LUG_L
    for p in side.local:
        lu = p["lu"]
        c = []
        for z, half in ((0.0, W / 2), (zt, BARRIER_TOP * W / 2)):
            for v in (-half, half):
                c += [(lu - body / 2, v, z), (lu + body / 2, v, z)]
        model.add(p["mat"], _hexa(c))
        for end, heights in LUGS.items():
            for f0, f1 in heights:
                model.add(p["mat"], _block(LUG_L, LUG_W, f0 * H, f1 * H, lu + end * (L / 2 - LUG_L / 2), 0.0))
        model.add(p["mat"], _upright(shapes.cylinder(FILL_CAP_R, FILL_CAP_H, 12), lu, 0.0, zt))


def _clean(poly) -> list:
    """poly without points within 1e-6 m of the one before and without points in line with their neighbours (a
    triangle below 1e-9 m^2); [] when less than 1e-6 m^2 is left."""
    pts = list(poly)
    changed = True
    while changed and len(pts) >= 3:
        changed = False
        for i in range(len(pts)):
            p, q, r = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            near = math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-6
            if near or abs((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])) < 2e-9:
                del pts[i]
                changed = True
                break
    if len(pts) < 3:
        return []
    area = 0.5 * sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1]))
    return pts if area >= 1e-6 else []


def _stripe(poly, lo, hi, z0) -> list:
    """The part of the convex polygon poly ((u, z), anticlockwise) where lo <= u - (z - z0) <= hi, cleaned."""
    def cut(points, f):
        out = []
        for i, p in enumerate(points):
            q = points[(i + 1) % len(points)]
            fp, fq = f(p), f(q)
            if fp >= 0:
                out.append(p)
            if (fp >= 0) != (fq >= 0):
                t = fp / (fp - fq)
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        return out
    pts = cut(poly, lambda p: (p[0] - (p[1] - z0)) - lo)
    pts = cut(pts, lambda p: hi - (p[0] - (p[1] - z0))) if pts else pts
    return _clean(pts)


def _prism_uz(poly, v0, v1) -> Mesh:
    """The prism of the convex polygon poly ((u, z) pairs, anticlockwise with u to the right and z up) from v0 to v1
    across, faces flat."""
    a = [(u, v0, z) for u, z in poly]
    b = [(u, v1, z) for u, z in poly]
    tris = []
    for i in range(1, len(poly) - 1):
        tris += [a[0], a[i], a[i + 1], b[0], b[i + 1], b[i]]
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        tris += _quad(a[i], b[i], b[j], a[j])
    return _flat(tris)


def _barricade(model, side) -> None:
    """The rail (RAIL_H high, BOARD thick, the item's full length, at its top) cut into stripes STRIPE wide at 45 deg,
    barricade_orange and retro_white in turn from its -u end; two leg frames (steel_galv) LEG_IN in from the rail's
    ends, each two legs from the floor at -+D / 2 leaning in to meet under the rail and a spreader bar between them."""
    s = side.sizes
    L, D, H = s["L"], s["D"], s["H"]
    z0 = H - RAIL_H
    rail = [(-L / 2, z0), (L / 2, z0), (L / 2, H), (-L / 2, H)]
    pitch = STRIPE * math.sqrt(2)                      # along u, of a stripe STRIPE wide at 45 deg
    k = 0
    while -L / 2 - RAIL_H + k * pitch < L / 2:
        lo = -L / 2 - RAIL_H + k * pitch
        poly = _stripe(rail, lo, lo + pitch, z0)
        if poly:
            model.add("barricade_orange" if k % 2 == 0 else "retro_white", _prism_uz(poly, -BOARD / 2, BOARD / 2))
        k += 1
    zs = LEG_SPREADER * z0
    reach = (D / 2 - LEG) * (1 - zs / z0)              # the legs' inner edges at zs
    for end in (-1, 1):
        uc = end * (L / 2 - LEG_IN)
        u0, u1 = uc - LEG / 2, uc + LEG / 2
        model.add("steel_galv", _leaning_v(u0, u1, (D / 2 - LEG, D / 2), (0.0, LEG), 0.0, z0))
        model.add("steel_galv", _leaning_v(u0, u1, (-D / 2, -D / 2 + LEG), (-LEG, 0.0), 0.0, z0))
        model.add("steel_galv", _block(LEG, 2 * reach, zs - 0.0125, zs + 0.0125, uc, 0.0))


def _barrier(item, side, rng_of) -> list[ModelMesh]:
    """Plastic units end to end, or a barricade."""
    model = _Model()
    (_plastic_units if side.spec["sub"] == "plastic" else _barricade)(model, side)
    return model.done()


def _cone_bands(h: float) -> list[tuple[float, float]]:
    """(bottom, top) of the retro_white bands of a cone h high: a 0.15 m band 0.08 m under the top and a 0.10 m band
    0.05 m under it on cones of CONE_TALL and more (MUTCD 2009 section 6F.64), one 0.10 m band 0.08 m under the top on
    the smaller ones (the ledger's ruling)."""
    top = h - 0.08
    if h >= CONE_TALL:
        return [(top - 0.15, top), (top - 0.15 - 0.05 - 0.10, top - 0.15 - 0.05)]
    return [(top - 0.10, top)]


def _cones(item, side, rng_of) -> list[ModelMesh]:
    """Each cone: a square base plate CONE_PLATE thick (plastic_black), a lathed body (cone_orange) from the plate to
    the top, its radius CONE_BASE of the plate's side at the bottom and CONE_TOP at the top, and its bands as rings
    BAND_PROUD outside the body's surface and BAND_SINK inside it (16 sides)."""
    model = _Model()
    h = side.sizes["h"]
    for p in side.local:
        lu, lv, rb = p["lu"], p["lv"], CONE_BASE * p["sx"]

        def radius(z):
            return rb + (CONE_TOP - rb) * (z - CONE_PLATE) / (h - CONE_PLATE)
        model.add("plastic_black", _block(p["sx"], p["sy"], 0.0, CONE_PLATE, lu, lv))
        body = [(0.0, CONE_PLATE), (rb, CONE_PLATE), (CONE_TOP, h), (0.0, h)]
        model.add("cone_orange", _upright(shapes.lathe(body, 16), lu, lv, 0.0))
        for lo, hi in _cone_bands(h):
            ring = [(radius(lo) - BAND_SINK, lo), (radius(lo) + BAND_PROUD, lo), (radius(hi) + BAND_PROUD, hi),
                    (radius(hi) - BAND_SINK, hi), (radius(lo) - BAND_SINK, lo)]
            model.add("retro_white", _upright(shapes.lathe(ring, 16), lu, lv, 0.0))
    return model.done()


def _curl(width, length, rise, thick, segments) -> Mesh:
    """A sheet length long (along v) curled about its long axis: its outer face the circular arc of chord width (along
    u, centred) and rise `rise` above the floor, its inner face thick nearer the arc's centre and cut by the floor, so
    that both long edges rest on the floor; the faces smooth (st: arc length, v), the ends and the edges flat."""
    c = width / 2
    radius = (c * c + rise * rise) / (2 * rise)
    zc = rise - radius                                 # the arc's centre, under the floor
    arcs = []
    for r, foot in ((radius, c), (radius - thick, math.sqrt((radius - thick) ** 2 - zc * zc))):
        half = math.atan2(foot, -zc)
        ts = [-half + 2 * half * k / segments for k in range(segments + 1)]
        pts = [(r * math.sin(t), zc + r * math.cos(t)) for t in ts]
        pts[0], pts[-1] = (-foot, 0.0), (foot, 0.0)
        arcs.append((r, ts, pts))
    y0, y1 = -length / 2, length / 2
    points, normals, st = [], [], []

    def tri(*corners):
        for p, n, t in corners:
            points.append(p)
            normals.append(n)
            st.append(t)
    for (r, ts, pts), sign in zip(arcs, (1.0, -1.0)):
        for k in range(segments):
            n0 = (sign * math.sin(ts[k]), 0.0, sign * math.cos(ts[k]))
            n1 = (sign * math.sin(ts[k + 1]), 0.0, sign * math.cos(ts[k + 1]))
            s0, s1 = r * (ts[k] - ts[0]), r * (ts[k + 1] - ts[0])
            (u0, z0), (u1, z1) = pts[k], pts[k + 1]
            a, b = ((u0, y0, z0), n0, (s0, y0)), ((u1, y0, z1), n1, (s1, y0))
            cc, d = ((u1, y1, z1), n1, (s1, y1)), ((u0, y1, z0), n0, (s0, y1))
            if sign > 0:
                tri(a, b, cc)
                tri(a, cc, d)
            else:
                tri(a, d, cc)
                tri(a, cc, b)
    outer, inner = arcs[0][2], arcs[1][2]
    down = (0.0, 0.0, -1.0)
    for lo, hi in ((outer[0], inner[0]), (inner[-1], outer[-1])):     # the long edges on the floor
        a, b = ((lo[0], y0, 0.0), down, (lo[0], y0)), ((hi[0], y0, 0.0), down, (hi[0], y0))
        cc, d = ((hi[0], y1, 0.0), down, (hi[0], y1)), ((lo[0], y1, 0.0), down, (lo[0], y1))
        tri(a, d, cc)
        tri(a, cc, b)
    for y, n in ((y1, (0.0, 1.0, 0.0)), (y0, (0.0, -1.0, 0.0))):       # the ends
        for k in range(segments):
            o0, o1, i1, i0 = (((q[0], y, q[1]), n, q) for q in (outer[k], outer[k + 1], inner[k + 1], inner[k]))
            if y == y1:
                tri(o0, o1, i1)
                tri(o0, i1, i0)
            else:
                tri(o0, i1, o1)
                tri(o0, i0, i1)
    return Mesh(np.asarray(points, np.float64), np.asarray(normals, np.float64), np.asarray(st, np.float64))


def _wrapper(sx, sy, sz, rng) -> Mesh:
    """A crumpled wrapper inside its box (sx, sy, sz from z 0): the box's bottom, its top corners moved in and down by
    up to CRUMPLE of the way (three draws of rng each) and a peak at the top's middle (14 triangles)."""
    a, b = sx / 2, sy / 2
    bottom = [(-a, -b, 0.0), (a, -b, 0.0), (a, b, 0.0), (-a, b, 0.0)]
    top = [(x * (1 - CRUMPLE * rng()), y * (1 - CRUMPLE * rng()), sz * (1 - CRUMPLE * rng())) for x, y, _ in bottom]
    peak = (0.0, 0.0, sz)
    tris = _quad(bottom[0], bottom[3], bottom[2], bottom[1])
    for k in range(4):
        tris += _quad(bottom[k], bottom[(k + 1) % 4], top[(k + 1) % 4], top[k])
        tris += [top[k], top[(k + 1) % 4], peak]
    return _flat(tris)


def _litter(item, side, rng_of) -> list[ModelMesh]:
    """Each piece by its type (site_extra's sizes["pieces"], in the order of side.local): a paper sheet curled
    (_curl, PAPER thick), a kraft scrap as a thin plate and a timber offcut as a box (the part's own), a wrapper
    crumpled (model_rng "crumple"), a bottle and a can lathed and a rebar offcut a LITTER_SIDES-sided bar, each lying
    along its part's u."""
    model = _Model()
    crumple = rng_of("crumple")
    pieces = side.sizes["pieces"]
    if len(pieces) != len(side.local):
        raise ValueError("a litter patch needs one part per piece")
    for p, piece in zip(side.local, pieces):
        kind, r = piece["type"], p["sy"] / 2
        turn, at = shapes.rotation_z(p["dyaw"]), (p["lu"], p["lv"], 0.0)
        if kind == "paper":
            mesh = shapes.moved(_curl(p["sx"], p["sy"], p["sz"], PAPER, LITTER_SIDES), turn, at)
        elif kind == "wrapper":
            mesh = shapes.moved(_wrapper(p["sx"], p["sy"], p["sz"], crumple), turn, at)
        elif kind in ("kraft", "timber"):
            mesh = _part_box(p)
        else:
            L = p["sx"]
            if kind == "bottle":
                profile = [(0.0, 0.0), (0.88 * r, 0.0), (r, 0.05 * L), (r, 0.60 * L), (0.40 * r, 0.85 * L),
                           (0.40 * r, L), (0.0, L)]
                along = shapes.lathe(profile, LITTER_SIDES)
            elif kind == "can":
                profile = [(0.0, 0.0), (0.80 * r, 0.0), (r, 0.06 * L), (r, 0.90 * L), (0.82 * r, L), (0.0, L)]
                along = shapes.lathe(profile, LITTER_SIDES)
            elif kind == "rebar":
                along = _bar(r, L, LITTER_SIDES)
            else:
                raise ValueError(f"no litter piece of the type {kind!r}")
            mesh = _along_u(along, p["lu"], p["lv"], p["lz"], L, p["dyaw"])
        model.add(p["mat"], mesh)
    return model.done()


_MODELS = {"panel_stack": _panel_stack, "timber_stack": _timber_stack, "wheelbarrow": _wheelbarrow,
           "bucket": _bucket, "debris": _debris, "cable_reel": _cable_reel, "prop_field": _prop_field,
           "ladder": _ladder, "barrier": _barrier, "cone": _cones, "litter": _litter}
_STACKS = {"rebar_bundle": _rebar_bundle, "block_pallet": _block_pallet, "bags": _bags}


def item_model(item: dict, side, scene_seed, clutter_seed) -> list[ModelMesh]:
    """The model of item (module docstring) from side, its own choices from model_rng(scene_seed, clutter_seed,
    item["id"], what); item and side are only read."""
    kind = item["kind"]

    def rng_of(what: str):
        return model_rng(scene_seed, clutter_seed, item["id"], what)
    if kind == "material_stack":
        return _STACKS[side.spec["sub"]](item, side, rng_of)
    if kind in _MODELS:
        return _MODELS[kind](item, side, rng_of)
    raise ValueError(f"no model of the kind {kind!r} here (workers: figures.py)")
