"""The added kinds of site content (ladders, safety barriers, traffic cones, litter, bending and kneeling workers) and
the floor dirt draw, placed after the browser simulator's site content without changing any of its draws.

Interface (M3 Task 6):
- ADDED_KINDS ("ladder", "barrier", "cone", "litter", "worker_low"), SWITCHES (ADDED_KINDS and "dirt"), ADDED_CLS
  (the label class name of each kind: "worker" for worker_low, "material" for the others), ADDED_WEIGHTS (the share
  of a storey's item count T per kind), COLLIDES (whether a kind gets a collision box: every kind but litter),
  ADDED_TR (Turkish names of the kinds, subkinds and the dirt), ADDED_MATS (each new material key with the MATS key
  that stands in for it in the browser look).
- low_pose_joints(sub, sizes) -> {joint: (u, v, z)}: the joints of a bending or kneeling figure in the item frame
  (u along the facing, v across, z above the floor), from the browser worker's size draws.
- added_layout(scene, eff, browser, opts) -> clutter.Layout: the added items of a draw, opts as clutter_layout's for
  the same draw and browser that draw's clutter_layout; added_page_layout(page, eff) is added_layout of a
  clutter.PageLayout. build_added(kind, rng, x, y, yaw, zb) -> (item, clutter.Side): one added item drawn, built and
  framed without placement. dirt_slabs(scene, seed, scene_seed) -> {slab id: soiling level 0 to 2}.
It reads and writes no file and imports clutter and jsnum.

Draws. The added root is seed_for(seed_for(sceneSeed, "clutter_extra"), seed), seed being the clutter seed; storey,
kind, count and item streams follow it as clutter.js's follow its base (seed_for(root, k), seed_for(that, kind),
seed_for(that, "count") and seed_for(that, j)), and the dirt draws from seed_for(root, "dirt") and each slab's id. On
every storey that the browser lays out (its record's skipped None, at a density above 0), each kind in ADDED_KINDS
order gets clutter.kind_count(T, ADDED_WEIGHTS[kind], its count stream) items, T and the storey context as the
browser's (clutter.storey_context, with the browser's items of the storey added first), each placed as clutter.js's
placeItem places one: its spec once, then up to 40 tries of a point, a yaw and the parts, kept when it fits (its
obstacle test reaching at least BAND_MIN above the floor); every added item placed counts for the later ones.
Every kind is placed in every draw, so a switch only shows or hides.
Ids run on from the browser's first id + its items + the props of its prop fields.

Sizes, parts and their basis. Every part lies on the floor and its top at least 2 mm above it. The cone, its size
and its bands follow MUTCD 2009 section 6F.64 and the barricade's stripes section 6F.68 (the December 2023 edition
replaced the 2009 one); the paper sheet is ISO 216's A4; every other size and every rate of ADDED_WEIGHTS is an
estimate without a published source, listed in PARITY.md for the user. Ladder: a step ladder H U(1.2, 2.2), W U(0.42,
0.55), D = H U(0.50, 0.60), or a straight ladder lying on the floor L U(2.5, 5.0), W U(0.38, 0.48), h U(0.07, 0.09),
one box of aluminium or fibreglass_yellow. Barrier: n = integer(1, 5) plastic units L U(1.0, 1.5), W U(0.40, 0.50),
H U(0.80, 1.00) end to end, red and white alternating, or a barricade L U(1.2, 2.0), D U(0.45, 0.60), H U(0.90,
1.10). Cone: n = integer(1, 6) cones h U(0.45, 0.75), base U(0.30, 0.40), spacing U(0.8, 1.5) in a row. Litter:
integer(3, 13) pieces within R U(0.4, 1.2): paper sheets, kraft scraps, wrappers, bottles, cans, timber and rebar
offcuts. worker_low: the browser worker's spec and size draws, one box per segment round low_pose_joints.

The figures of low_pose_joints take the stature S = H - CROWN_GAP, the crown 0.035 m under the top of the helmet
shell (shell and suspension clearance, an estimate), and Drillis and Contini's height ratios of S (Winter, Biomechanics
and Motor Control of Human Movement, 4th ed., 2009, figure 4.1): ankle 0.039, knee 0.285, hip 0.530, wrist 0.485,
elbow 0.630, shoulder 0.818, chin 0.870, foot length 0.152 and hand length 0.108; a segment's length is the difference
of its joints' heights, and the ankle lies a quarter of the foot length ahead of the heel (an estimate).
"""
from __future__ import annotations

import math

import clutter
import jsnum

ADDED_KINDS = ("ladder", "barrier", "cone", "litter", "worker_low")
SWITCHES = ADDED_KINDS + ("dirt",)
ADDED_CLS = {"ladder": "material", "barrier": "material", "cone": "material", "litter": "material",
             "worker_low": "worker"}
ADDED_WEIGHTS = {"ladder": 0.04, "barrier": 0.05, "cone": 0.06, "litter": 0.30, "worker_low": 0.05}
COLLIDES = {kind: kind != "litter" for kind in ADDED_KINDS}
ADDED_TR = {"ladder": "el merdiveni", "barrier": "güvenlik bariyeri", "cone": "trafik konisi", "litter": "çöp",
            "worker_low": "eğilen veya diz çöken işçi", "dirt": "zemin kiri", "step": "açılır el merdiveni",
            "straight": "yerde duran el merdiveni", "plastic": "plastik bariyer", "barricade": "çizgili barikat",
            "bending": "eğilen işçi", "kneeling": "diz çöken işçi"}
ADDED_MATS = {"aluminium": "steel_galv", "fibreglass_yellow": "steel_yellow", "barrier_red": "bag_red",
              "barrier_white": "bag_white", "barricade_orange": "steel_orange", "cone_orange": "plastic_orange",
              "retro_white": "worker_vest_band", "paper_white": "bag_white", "pet_bottle": "bag_white"}

CROWN_GAP = 0.035                              # m: the crown under the top of the helmet shell (an estimate)
# Drillis and Contini's ratios of the stature (Winter 2009, figure 4.1)
RATIOS = {"ankle": 0.039, "knee": 0.285, "hip": 0.530, "wrist": 0.485, "elbow": 0.630, "shoulder": 0.818,
          "chin": 0.870, "foot": 0.152, "hand": 0.108}
HEEL_SHARE = 0.25                              # the ankle a quarter of the foot length ahead of the heel (an estimate)
BENDING_KNEE_DEG = 20.0                        # the thighs lean back by the knees' flexion
BENDING_TRUNK_DEG = 80.0                       # the trunk forward from the vertical at the hips
BOOT = 0.065                                   # m: a boot's height, the browser worker's
TOP_CLEAR = 0.002                              # m: the least height of a piece's top above the floor
# m: the least top of an added item's height band in the obstacle test, so that a patch lower than clutter.js's
# Z_EPS still keeps clear of the obstacles standing on its floor
BAND_MIN = 2 * clutter.Z_EPS


def _rad(deg: float) -> float:
    return deg * (math.pi / 180)


def _add(a, b, f=1.0) -> tuple[float, float, float]:
    return a[0] + f * b[0], a[1] + f * b[1], a[2] + f * b[2]


def low_pose_joints(sub: str, sizes: dict) -> dict[str, tuple[float, float, float]]:
    """The joints of a bending (sub "bending") or kneeling ("kneeling") figure of the browser worker's sizes (H, legW,
    legD, legGap, tW, tD, aW, aD, ...) in the item frame, facing +u, z above the floor: toe, heel, ankle, knee, hip,
    shoulder, elbow and wrist of each side (_l at +v, _r at -v), pelvis (between the hips), neck (between the
    shoulders), chin and crown. Bending: shanks vertical over the ankles (u 0), the knees flexed 20 degrees with the
    thighs leaning back, so that the hips lie 0.084 S behind the ankles, the trunk 80 degrees forward from the vertical
    at the hips, neck and head in line with it, the arms hanging vertically. Kneeling: the rear (r) knee on the floor
    under the hip (u 0), its joint legD / 2 + 0.002 m above the floor, its shank lying back level with the toes of
    that foot tucked under and the heel up, the toes the shank plus 0.05 S behind the knee; the front (l) foot flat
    with its shank vertical and the thigh from the hip to the knee (the knee near 90 degrees); trunk and head upright;
    both hands on the front thigh (the l hand near its knee, the r hand on its inner side). ValueError for another
    sub."""
    s_ = sizes["H"] - CROWN_GAP
    r = RATIOS
    shank = (r["knee"] - r["ankle"]) * s_
    thigh = (r["hip"] - r["knee"]) * s_
    trunk = (r["shoulder"] - r["hip"]) * s_
    upper = (r["shoulder"] - r["elbow"]) * s_
    fore = (r["elbow"] - r["wrist"]) * s_
    neck_chin = (r["chin"] - r["shoulder"]) * s_
    chin_crown = (1 - r["chin"]) * s_
    foot = r["foot"] * s_
    leg_v = sizes["legGap"] / 2 + sizes["legW"] / 2
    arm_v = sizes["tW"] / 2 + sizes["aW"] / 2 + 0.012
    j: dict[str, tuple[float, float, float]] = {}
    if sub == "bending":
        knee_a, trunk_a = _rad(BENDING_KNEE_DEG), _rad(BENDING_TRUNK_DEG)
        hip_u = -thigh * jsnum.js_sin(knee_a)
        hip_z = r["knee"] * s_ + thigh * jsnum.js_cos(knee_a)
        up = (jsnum.js_sin(trunk_a), 0.0, jsnum.js_cos(trunk_a))
        for side, v in (("l", leg_v), ("r", -leg_v)):
            j[f"toe_{side}"] = (foot * (1 - HEEL_SHARE), v, 0.0)
            j[f"heel_{side}"] = (-foot * HEEL_SHARE, v, 0.0)
            j[f"ankle_{side}"] = (0.0, v, r["ankle"] * s_)
            j[f"knee_{side}"] = (0.0, v, r["knee"] * s_)
            j[f"hip_{side}"] = (hip_u, v, hip_z)
        j["pelvis"] = (hip_u, 0.0, hip_z)
        j["neck"] = _add(j["pelvis"], up, trunk)
        for side, v in (("l", arm_v), ("r", -arm_v)):
            j[f"shoulder_{side}"] = (j["neck"][0], v, j["neck"][2])
            j[f"elbow_{side}"] = _add(j[f"shoulder_{side}"], (0.0, 0.0, -upper))
            j[f"wrist_{side}"] = _add(j[f"elbow_{side}"], (0.0, 0.0, -fore))
    elif sub == "kneeling":
        z_knee = sizes["legD"] / 2 + 0.002
        hip_z = z_knee + thigh
        j["knee_r"] = (0.0, -leg_v, z_knee)
        j["hip_r"] = (0.0, -leg_v, hip_z)
        j["ankle_r"] = (-shank, -leg_v, z_knee)
        j["toe_r"] = (-(shank + 0.05 * s_), -leg_v, 0.0)
        j["heel_r"] = (-shank, -leg_v, z_knee + r["ankle"] * s_)
        drop = hip_z - r["knee"] * s_
        knee_u = math.sqrt(max(thigh * thigh - drop * drop, 0.0))
        j["hip_l"] = (0.0, leg_v, hip_z)
        j["knee_l"] = (knee_u, leg_v, r["knee"] * s_)
        j["ankle_l"] = (knee_u, leg_v, r["ankle"] * s_)
        j["toe_l"] = (knee_u + foot * (1 - HEEL_SHARE), leg_v, 0.0)
        j["heel_l"] = (knee_u - foot * HEEL_SHARE, leg_v, 0.0)
        j["pelvis"] = (0.0, 0.0, hip_z)
        j["neck"] = (0.0, 0.0, hip_z + trunk)
        rest = sizes["legD"] / 2 + sizes["aD"] / 2         # a wrist resting on the thigh's top
        for side, v, share, wv in (("l", arm_v, 0.75, leg_v), ("r", -arm_v, 0.45, leg_v - sizes["legW"] / 2)):
            shoulder = (0.0, v, hip_z + trunk)
            target = (share * knee_u, wv, hip_z + share * (r["knee"] * s_ - hip_z) + rest)
            elbow, wrist = _reach(shoulder, target, upper, fore)
            j[f"shoulder_{side}"], j[f"elbow_{side}"], j[f"wrist_{side}"] = shoulder, elbow, wrist
    else:
        raise ValueError(f"no low pose {sub!r}; the low poses are bending and kneeling")
    j["chin"] = _add(j["neck"], _unit(j["pelvis"], j["neck"]), neck_chin)
    j["crown"] = _add(j["chin"], _unit(j["pelvis"], j["neck"]), chin_crown)
    return j


def _unit(a, b) -> tuple[float, float, float]:
    d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    n = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
    return d[0] / n, d[1] / n, d[2] / n


def _reach(shoulder, target, upper, fore):
    """(elbow, wrist) of an arm reaching from shoulder towards target, the elbow bent outward and back; a target
    beyond the arm's reach moves in to it."""
    d = (target[0] - shoulder[0], target[1] - shoulder[1], target[2] - shoulder[2])
    dist = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
    e = (d[0] / dist, d[1] / dist, d[2] / dist)
    reach = upper + fore - 1e-9
    if dist >= reach:
        wrist = _add(shoulder, e, reach)
        return _add(shoulder, e, upper), wrist
    hint = (-1.0, math.copysign(1.0, shoulder[1]), 0.0)    # outward and back
    dot = hint[0] * e[0] + hint[1] * e[1] + hint[2] * e[2]
    n = (hint[0] - dot * e[0], hint[1] - dot * e[1], hint[2] - dot * e[2])
    nn = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
    n = (n[0] / nn, n[1] / nn, n[2] / nn)
    a = (upper * upper - fore * fore + dist * dist) / (2 * dist)
    h = math.sqrt(max(upper * upper - a * a, 0.0))
    return _add(_add(shoulder, e, a), n, h), target


# ------------------------------------------------------------------------------------------- parts

def _box(P, lu, lv, z0, z1, sx, sy, mat, dyaw=0.0) -> None:
    """A box part (clutter.js's local keys) from z0 to z1, sx along the item's u turned by dyaw, sy across."""
    if not z1 > z0 or not sx > 0 or not sy > 0:
        return
    P.append({"shape": "box", "lu": lu, "lv": lv, "lz": 0.5 * (z0 + z1), "sx": sx, "sy": sy, "sz": z1 - z0,
              "dyaw": dyaw, "mat": mat, "axis": None})


def _cyl_lying(P, lu, lv, length, dia, mat, dyaw) -> None:
    """A cylinder lying on the floor along the item's u turned by dyaw."""
    P.append({"shape": "cyl", "lu": lu, "lv": lv, "lz": dia / 2, "sx": length, "sy": dia, "sz": dia, "dyaw": dyaw,
              "mat": mat, "axis": "u"})


def _segment(P, a, b, thick, width, mat) -> None:
    """A box round the segment from joint a to joint b: the bounding box of the segment's cross-section, thick in
    the (u, z) plane at right angles to it and width across (v), its bottom kept at the floor."""
    du, dz = b[0] - a[0], b[2] - a[2]
    length = math.hypot(du, dz)
    nu, nz = (-dz / length, du / length) if length > 0 else (0.0, 1.0)
    us = [p[0] + s * nu * thick / 2 for p in (a, b) for s in (-1, 1)]
    zs = [p[2] + s * nz * thick / 2 for p in (a, b) for s in (-1, 1)]
    u0, u1, z0, z1 = min(us), max(us), max(0.0, min(zs)), max(zs)
    v0, v1 = min(a[1], b[1]) - width / 2, max(a[1], b[1]) + width / 2
    if z1 > z0:
        P.append({"shape": "box", "lu": 0.5 * (u0 + u1), "lv": 0.5 * (v0 + v1), "lz": 0.5 * (z0 + z1),
                  "sx": u1 - u0, "sy": v1 - v0, "sz": z1 - z0, "dyaw": 0.0, "mat": mat, "axis": None})


def _ladder(r, sp) -> tuple[list, dict]:
    P = []
    if sp["sub"] == "step":
        H = jsnum.uniform(r, 1.2, 2.2)
        W = jsnum.uniform(r, 0.42, 0.55)
        D = H * jsnum.uniform(r, 0.50, 0.60)
        _box(P, 0.0, 0.0, 0.0, H, D, W, sp["mat"])
        return P, {"H": H, "W": W, "D": D}
    L = jsnum.uniform(r, 2.5, 5.0)
    W = jsnum.uniform(r, 0.38, 0.48)
    h = jsnum.uniform(r, 0.07, 0.09)
    _box(P, 0.0, 0.0, 0.0, h, L, W, sp["mat"])
    return P, {"L": L, "W": W, "h": h}


def _barrier(r, sp) -> tuple[list, dict]:
    P = []
    if sp["sub"] == "plastic":
        n = jsnum.integer(r, 1, 5)
        L = jsnum.uniform(r, 1.0, 1.5)
        W = jsnum.uniform(r, 0.40, 0.50)
        H = jsnum.uniform(r, 0.80, 1.00)
        for i in range(n):
            red = sp["red_first"] == (i % 2 == 0)
            _box(P, -n * L / 2 + L / 2 + i * L, 0.0, 0.0, H, L, W, "barrier_red" if red else "barrier_white")
        return P, {"n": n, "L": L, "W": W, "H": H}
    L = jsnum.uniform(r, 1.2, 2.0)
    D = jsnum.uniform(r, 0.45, 0.60)
    H = jsnum.uniform(r, 0.90, 1.10)
    _box(P, 0.0, 0.0, 0.0, H, L, D, "barricade_orange")
    return P, {"L": L, "D": D, "H": H}


def _cone(r, sp) -> tuple[list, dict]:
    P = []
    n = jsnum.integer(r, 1, 6)
    h = jsnum.uniform(r, 0.45, 0.75)
    s = jsnum.uniform(r, 0.30, 0.40)
    spacing = jsnum.uniform(r, 0.8, 1.5)
    for i in range(n):
        _box(P, -(n - 1) * spacing / 2 + i * spacing, 0.0, 0.0, h, s, s, "cone_orange")
    return P, {"n": n, "h": h, "s": s, "spacing": spacing}


def _litter(r, sp) -> tuple[list, dict]:
    """The pieces of a litter patch, each with its draws (dist, th, dyaw, u, then its type's sizes) in sizes'
    "pieces" list."""
    P = []
    n = jsnum.integer(r, 3, 13)
    R = jsnum.uniform(r, 0.4, 1.2)
    pieces = []
    for _ in range(n):
        dist = math.sqrt(r()) * R
        th = jsnum.uniform(r, 0, 2 * math.pi)
        dyaw = jsnum.uniform(r, 0, math.pi)
        u = r()
        lu, lv = dist * jsnum.js_cos(th), dist * jsnum.js_sin(th)
        piece = {"dist": dist, "th": th, "dyaw": dyaw, "u": u}
        if u < 0.30:                           # an A4 sheet curled about its long axis
            h = jsnum.uniform(r, 0.01, 0.04)
            _box(P, lu, lv, 0.0, h, 0.21, 0.297, "paper_white", dyaw)
            piece.update(type="paper", h=h)
        elif u < 0.45:
            sx, sy = jsnum.uniform(r, 0.3, 0.5), jsnum.uniform(r, 0.2, 0.4)
            _box(P, lu, lv, 0.0, 0.003, sx, sy, "bag_kraft", dyaw)
            piece.update(type="kraft", sx=sx, sy=sy)
        elif u < 0.60:
            sx, sy = jsnum.uniform(r, 0.10, 0.20), jsnum.uniform(r, 0.05, 0.15)
            mat = "plastic_black" if r() < 0.5 else "plastic_orange"
            _box(P, lu, lv, 0.0, 0.004, sx, sy, mat, dyaw)
            piece.update(type="wrapper", sx=sx, sy=sy, mat=mat)
        elif u < 0.72:
            length, d = jsnum.uniform(r, 0.20, 0.30), jsnum.uniform(r, 0.065, 0.09)
            _cyl_lying(P, lu, lv, length, d, "pet_bottle", dyaw)
            piece.update(type="bottle", L=length, d=d)
        elif u < 0.82:
            length = jsnum.uniform(r, 0.115, 0.168)
            _cyl_lying(P, lu, lv, length, 0.066, "aluminium", dyaw)
            piece.update(type="can", L=length, d=0.066)
        elif u < 0.92:
            sx, sy, sz = jsnum.uniform(r, 0.2, 0.6), jsnum.uniform(r, 0.05, 0.10), jsnum.uniform(r, 0.025, 0.05)
            _box(P, lu, lv, 0.0, sz, sx, sy, "timber", dyaw)
            piece.update(type="timber", sx=sx, sy=sy, sz=sz)
        else:
            length, d = jsnum.uniform(r, 0.3, 1.0), jsnum.uniform(r, 0.012, 0.020)
            _cyl_lying(P, lu, lv, length, d, "rebar", dyaw)
            piece.update(type="rebar", L=length, d=d)
        pieces.append(piece)
    return P, {"n": n, "R": R, "pieces": pieces}


def _worker_low(r, sp) -> tuple[list, dict]:
    """A bending or kneeling worker: one box per segment round low_pose_joints, breadths from the browser worker's
    size draws, mats as the browser worker's (boots rubber, legs trousers, torso and arms shirt, vest, bands
    worker_vest_band, head and hands skin, helmet); sizes worker_sizes'."""
    sizes = clutter.worker_sizes(r)
    j = low_pose_joints(sp["sub"], sizes)
    H, legW, legD, tW, tD, aW, aD = (sizes[k] for k in ("H", "legW", "legD", "tW", "tD", "aW", "aD"))
    rh, hh, rim = sizes["rh"], sizes["hh"], sizes["rim"]
    s_ = H - CROWN_GAP
    P = []
    for side in "lr":
        if sp["sub"] == "kneeling" and side == "r":
            _segment(P, j["ankle_r"], j["toe_r"], BOOT, legW + 0.01, "rubber")      # toes tucked under
        else:
            heel, toe = j[f"heel_{side}"], j[f"toe_{side}"]
            _segment(P, (heel[0], heel[1], BOOT / 2), (toe[0], toe[1], BOOT / 2), BOOT, legW + 0.01, "rubber")
        _segment(P, j[f"ankle_{side}"], j[f"knee_{side}"], legD, legW, sp["trousers"])
        _segment(P, j[f"knee_{side}"], j[f"hip_{side}"], legD, legW, sp["trousers"])
    pelvis, neck = j["pelvis"], j["neck"]
    up = _unit(pelvis, neck)
    trunk = math.dist(pelvis, neck)
    hip_standing = RATIOS["hip"] * s_
    _segment(P, pelvis, neck, tD, tW, sp["shirt"])
    vest0 = max(0.0, 0.52 * H - hip_standing)
    _segment(P, _add(pelvis, up, vest0), neck, tD + 0.02, tW + 0.02, sp["vest"])
    for f in (0.60, 0.69):                     # the bands at the standing figure's distances from the hip
        d0 = f * H - hip_standing
        _segment(P, _add(pelvis, up, d0), _add(pelvis, up, min(d0 + 0.045, trunk)), tD + 0.026, tW + 0.026,
                 "worker_vest_band")
    hand = RATIOS["hand"] * s_
    for side in "lr":
        _segment(P, j[f"shoulder_{side}"], j[f"elbow_{side}"], aD, aW, sp["shirt"])
        _segment(P, j[f"elbow_{side}"], j[f"wrist_{side}"], aD, aW, sp["shirt"])
        _segment(P, j[f"wrist_{side}"], _add(j[f"wrist_{side}"], _unit(j[f"elbow_{side}"], j[f"wrist_{side}"]),
                                             hand), aD - 0.01, aW - 0.005, sp["skin"])
    crown = j["crown"]
    _segment(P, neck, crown, 2 * rh, 2 * rh, sp["skin"])
    _segment(P, _add(crown, up, CROWN_GAP - hh), _add(crown, up, CROWN_GAP), 2 * (rh + rim), 2 * (rh + rim),
             sp["helmet"])
    return P, sizes


def _ladder_spec(r) -> dict:
    sub = "step" if r() < 0.5 else "straight"
    return {"sub": sub, "mat": "aluminium" if r() < 0.6 else "fibreglass_yellow"}


def _barrier_spec(r) -> dict:
    sub = "plastic" if r() < 0.6 else "barricade"
    return {"sub": sub, "red_first": r() < 0.5}


def _worker_low_spec(r) -> dict:
    sub = "bending" if r() < 0.5 else "kneeling"
    return {"sub": sub, **clutter.BUILDERS["worker"].spec(r)}


BUILDERS: dict[str, clutter.Builder] = {
    "ladder": clutter.Builder(_ladder_spec, _ladder, clutter.grid_yaw),
    "barrier": clutter.Builder(_barrier_spec, _barrier, clutter.grid_yaw),
    "cone": clutter.Builder(lambda r: {}, _cone, clutter.grid_yaw),
    "litter": clutter.Builder(lambda r: {}, _litter, clutter.any_yaw),
    "worker_low": clutter.Builder(_worker_low_spec, _worker_low, clutter.any_yaw),
}


def _subkind(kind: str, spec: dict):
    return spec["sub"] if kind in ("ladder", "barrier", "worker_low") else None


def build_added(kind: str, rng, x: float, y: float, yaw: float, zb: float) -> tuple[dict, clutter.Side]:
    """One added item of kind drawn from rng (its spec, then one try's parts), framed at (x, y, yaw) on the floor zb
    without placement: (the item record with id and storey None, its Side). For the tests of models and sizes."""
    b = BUILDERS[kind]
    spec = b.spec(rng)
    local, sizes = b.make(rng, spec)
    g = clutter.frame_parts(local, x, y, yaw, zb)
    item = {"id": None, "kind": kind, "subkind": _subkind(kind, spec), "storey": None, "cls": ADDED_CLS[kind],
            "obb": g["obb"], "z0": g["z0"], "z1": g["z1"], "parts": g["parts"]}
    return item, clutter.Side(x, y, yaw, spec, sizes, local)


# ------------------------------------------------------------------------------------------- the layout

def _added_root(scene_seed, seed) -> int:
    return jsnum.seed_for(jsnum.seed_for(scene_seed, "clutter_extra"), seed)


def _place(ctx: clutter.StoreyContext, kind: str, rng):
    """clutter.js placeItem for an added kind: (framed, Side) or None. Its obstacle test reaches at least BAND_MIN
    above the floor: clutter.js counts an obstacle only where it overlaps the item by more than Z_EPS in height, so a
    litter patch lower than that would pass every obstacle standing on its floor."""
    b = BUILDERS[kind]
    spec = b.spec(rng)
    for _ in range(clutter.CLUTTER_PARAMS["tries"]):
        ctx.tries += 1
        p = ctx.sample_point(rng)
        if p is None:
            continue
        yaw = b.yaw(rng)
        local, sizes = b.make(rng, spec)
        g = clutter.frame_parts(local, p[0], p[1], yaw, ctx.zb)
        if g["z1"] > ctx.ceil + 1e-9:
            continue
        if not ctx.fits(g["obb"], g["z0"], max(g["z1"], ctx.zb + BAND_MIN)):
            continue
        ctx.add(g["obb"])
        return g, clutter.Side(p[0], p[1], yaw, spec, sizes, local)
    return None


def added_layout(scene: clutter.Scene, eff, browser: clutter.Layout, opts: dict) -> clutter.Layout:
    """The added items of a draw (module docstring): opts as clutter_layout's for the same draw and browser that
    draw's clutter_layout(scene, eff, opts), which is read and never changed. Items in clutter.js's record shape (kind
    from ADDED_KINDS, cls from ADDED_CLS), per_storey records like clutterLayout's (a storey the browser skips keeps
    its reason, floor_m2 the browser's), the seed and scene seed as the browser's, and side by item id."""
    options = clutter.read_options(scene, eff, opts)
    solids = clutter.scene_solids(scene, eff, options["scene_seed"], options["exists"])
    root = _added_root(options["scene_seed"], options["seed"])
    next_id = options["first_id"] + len(browser.items) + sum(
        math.ceil(len(it["parts"]) / clutter.PROP_PARTS) for it in browser.items if it["kind"] == "prop_field")
    items, sides, per_storey = [], {}, {}
    for k, rec in browser.per_storey.items():
        out = {"floor_m2": rec["floor_m2"], "target": 0, "counts": {}, "placed": 0, "tries": 0, "props": 0,
               "skipped": rec["skipped"]}
        per_storey[k] = out
        if rec["skipped"] is not None or not options["density"] > 0:
            continue
        ctx = clutter.storey_context(scene, eff, solids, options, k)
        if isinstance(ctx, clutter.Skip):
            raise ValueError(f"storey {k}: the browser laid it out, but its context is skipped ({ctx})")
        for it in browser.items:
            if it["storey"] == k:
                ctx.add(it["obb"])
        storey_seed = jsnum.seed_for(root, k)
        for kind in ADDED_KINDS:
            kind_seed = jsnum.seed_for(storey_seed, kind)
            n = clutter.kind_count(ctx.T, ADDED_WEIGHTS[kind], jsnum.mulberry32(jsnum.seed_for(kind_seed, "count")))
            out["counts"][kind] = n
            out["target"] += n
            for j in range(n):
                placed = _place(ctx, kind, jsnum.mulberry32(jsnum.seed_for(kind_seed, j)))
                if placed is None:
                    continue
                g, side = placed
                items.append({"id": next_id, "kind": kind, "subkind": _subkind(kind, side.spec), "storey": k,
                              "cls": ADDED_CLS[kind], "obb": g["obb"], "z0": g["z0"], "z1": g["z1"],
                              "parts": g["parts"]})
                sides[next_id] = side
                next_id += 1
                out["placed"] += 1
        out["tries"] = ctx.tries
    return clutter.Layout(items, per_storey, browser.seed, browser.scene_seed, sides)


def added_page_layout(page: clutter.PageLayout, eff) -> clutter.Layout:
    """added_layout of a page's draw: added_layout(page.scene, eff, page.layout, page.opts)."""
    return added_layout(page.scene, eff, page.layout, page.opts)


def dirt_slabs(scene: clutter.Scene, seed, scene_seed) -> dict[int, int]:
    """The soiling level 0, 1 or 2 of every slab element of scene: integer(rng, 0, 3) of mulberry32(seed_for(dirt
    root, the slab's id)), the dirt root being seed_for(the added root of (scene_seed, seed), "dirt")."""
    root = jsnum.seed_for(_added_root(scene_seed, seed), "dirt")
    return {e.id: jsnum.integer(jsnum.mulberry32(jsnum.seed_for(root, e.id)), 0, 3) for e in scene.elements
            if e.role == "slab"}
