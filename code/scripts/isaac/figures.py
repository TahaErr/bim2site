"""Human figures of the site content's workers, built in code inside each item's own box: the browser simulator's
workers standing in four poses, and the added bending and kneeling workers (site_extra's worker_low) along
site_extra.low_pose_joints.

Interface (M3 Task 8):
- STANDING_POSES ("idle", "carrying", "tool", "talking") and LOW_POSES ("bending", "kneeling").
- pose_of(item, scene_seed, clutter_seed) -> str: a browser worker's pose, STANDING_POSES[integer(model_rng(scene_seed,
  clutter_seed, item id, "pose"), 0, 4)]; a worker_low's subkind.
- standing_joints(pose, sizes, arms=None) -> {joint: (u, v, z)}: a standing figure's joints in its item frame, named as
  low_pose_joints names them; arms[side] = (mode, angle) places an arm (side "l" at +v or "r" at -v; mode "hang",
  "raise" or "talk"; angle the forearm's lean forward from the vertical in degrees), by default the pose's targets.
- figure(item, side, scene_seed, clutter_seed, pose=None) -> [site_models.ModelMesh]: the figure of a worker or
  worker_low item in its item frame (float64, u the facing, z up from the floor), one ModelMesh per key in the order
  the keys first occur; pose forces a standing pose (the tests). item and side are only read.
It reads and writes no file and imports numpy, meshes, shapes, site_models, site_extra and jsnum.

Heights. A figure of stature S = H - site_extra.CROWN_GAP has its joints at Drillis and Contini's ratios of S
(site_extra.RATIOS, Winter 2009): standing, the ankles, knees, hips and shoulders lie in one vertical line at u 0,
the chin at 0.870 S and the crown at S, 0.035 m under the top of the helmet shell. Breadths and depths come from the
item's own size draws (legW, legD, legGap, tW, tD, aW, aD, rh, hh, rim), so that the figure keeps inside the box of
the browser's parts: the legs at v = -+(legGap / 2 + legW / 2), the arms at -+(tW / 2 + aW / 2 + 0.012), the boots as
the browser's boot boxes, the helmet shell of radius rh + rim and height hh and its brim as the browser's brim disc.

Surfaces. Boots (rubber): a sole and a rounded upper. Trousers: the thighs, shanks and pelvis as tapered elliptic
tubes. Shirt: a lofted elliptic torso, the sleeves as tapered elliptic tubes and rounded shoulders, elbows as rounded
joints. The vest (the drawn worker_vest or worker_vest_yellow) is a shell VEST_OUT outside the torso from 0.52 H to
the shoulders, and its two bands (worker_vest_band) are BAND high, BAND_OUT outside the torso, their lower edges at
0.60 H and 0.69 H: 50 mm is ISO 20471's least band width, the browser draws 45 mm (a known difference). Skin: the
neck, a head of two ellipsoids (the cranium 2 rh long from front to back and 1.6 rh wide, and the jaw) with a simple
nose and ears, mitten hands. The helmet: a shell SHELL thick and a front brim, its top the box's top. Faces and cloth
folds stay simple.

Standing poses move only the arms, the hands and a held object; every other part is the same in all four. idle:
the forearms lean 10 deg forward of hanging straight down. carrying: the upper arms hang, the forearms are raised
20 deg forward of the vertical, and the hands hold a flat load against the chest at its sides (plywood_raw offcuts or
a folded bag_kraft sack, drawn), as thick as the box's front clearance allows. tool: one hand (drawn) holds a shovel
(steel_dark blade, timber handle) or a spirit level (steel_yellow), drawn, upright beside the leg. talking: one arm
(drawn) has its upper arm 10 deg behind the vertical and its forearm raised 70 deg above the horizontal (20 deg from
the vertical), the open hand near the chin. The forearm angles are targets: each is reduced in steps of ANGLE_STEP
until no point of its hand or of the object it holds lies closer than HAND_MARGIN to the box's faces. The draws of a
figure come from model_rng(scene_seed, clutter_seed, item id, what): "pose" (the pose) and "held" (first the object,
then the arm, "l" below 0.5).

Low poses take the joints of low_pose_joints with the same breadths: the trunk, vest, bands, neck, head and helmet lie
along the line from the pelvis to the neck as they lie above the hip joint in a standing figure, so that each band
keeps its distance from the hip joint.

Every size not named above from a source is an estimate: the sections of the torso (TRUNK), the tapers of the limbs,
the head's parts, the boot's sole and upper, the shell's thickness, the held objects and the load's height.
"""
from __future__ import annotations

import functools
import math

import numpy as np

import jsnum
import shapes
import site_extra
from meshes import Mesh
from site_models import ModelMesh, item_bounds, model_rng

STANDING_POSES = ("idle", "carrying", "tool", "talking")
LOW_POSES = ("bending", "kneeling")
R = site_extra.RATIOS
CROWN_GAP = site_extra.CROWN_GAP
BAND = 0.050                                   # m: a vest band, high (ISO 20471's least width)
BAND_AT = (0.60, 0.69)                         # the bands' lower edges, of H (the browser's)
VEST_FROM = 0.52                               # the vest's hem, of H (the browser's)
VEST_OUT, BAND_OUT = 0.010, 0.013              # m: the vest's and the bands' surfaces outside the torso's
HAND_MARGIN = 0.005                            # m: hands and held objects keep this inside the box when standing
ANGLE_STEP = 0.5                               # deg
TALK_UPPER = 10.0                              # deg: the talking arm's upper arm behind the vertical
TARGETS = {"idle": ("hang", 10.0), "carrying": ("raise", 20.0), "tool": ("hang", 10.0), "talking": ("talk", 20.0)}
HAND_T = 0.03                                  # m: a mitten hand's thickness (its breadth aD - 0.01, the browser's)
NOSE = 0.925                                   # the nose tip's height, of S (an estimate)
SHELL = 0.004                                  # m: the helmet shell's thickness (an estimate)
SHELL_SIDES, SHELL_ROWS = 20, 6                # the shell's steps round its axis and along its profile
BRIM_T = 0.012                                 # m: the brim's thickness (the browser's disc is 0.014 high)
SOLE = 0.02                                    # m: a boot's sole (an estimate)
LIMB_SIDES, TRUNK_SIDES = 12, 16
# a limb's half sections, of its breadth and depth: at the hip or shoulder, the knee or elbow, the ankle or wrist
TAPER = (1.0, 0.8, 0.62)
LOAD_TOP, LOAD_H = 0.85, 0.40                  # the load's top, of S, and its height in m
PLY, PLY_GAP = 0.018, 0.001                    # m: a plywood offcut and the gap between offcuts
BLADE = (0.20, 0.28, 0.003)                    # m: a shovel blade's width, height and thickness
HANDLE_R, LEVEL = 0.0175, (0.60, 0.06, 0.025)  # m: the shovel's handle; the level's length, depth and thickness
LIFT = 0.01                                    # m: a held tool's lowest point above the floor
_V = np.array([0.0, 1.0, 0.0])


# ------------------------------------------------------------------------------------------- draws and joints

def pose_of(item: dict, scene_seed, clutter_seed) -> str:
    """The pose of a worker (from model_rng "pose") or of a worker_low (its subkind)."""
    if item["kind"] == "worker_low":
        return item["subkind"]
    if item["kind"] != "worker":
        raise ValueError(f"no figure of the kind {item['kind']!r}")
    return STANDING_POSES[jsnum.integer(model_rng(scene_seed, clutter_seed, item["id"], "pose"), 0, 4)]


def _default_arms(pose: str, acting: str = "r") -> dict:
    """The target (mode, angle) of each arm in pose; acting holds the tool or talks."""
    other = "l" if acting == "r" else "r"
    if pose in ("idle", "carrying"):
        return {"l": TARGETS[pose], "r": TARGETS[pose]}
    return {acting: TARGETS[pose], other: TARGETS["idle"]}


def _arm(shoulder, mode: str, angle: float, upper: float, fore: float):
    """(elbow, wrist, d) of an arm from shoulder in the (u, z) plane; d the forearm's unit direction."""
    a = math.radians(angle)
    if mode == "talk":
        b = math.radians(TALK_UPPER)
        elbow = (shoulder[0] - upper * math.sin(b), shoulder[1], shoulder[2] - upper * math.cos(b))
    else:
        elbow = (shoulder[0], shoulder[1], shoulder[2] - upper)
    d = (math.sin(a), 0.0, -math.cos(a)) if mode == "hang" else (math.sin(a), 0.0, math.cos(a))
    wrist = (elbow[0] + fore * d[0], elbow[1], elbow[2] + fore * d[2])
    return elbow, wrist, d


def standing_joints(pose: str, sizes: dict, arms: dict | None = None) -> dict[str, tuple[float, float, float]]:
    """The joints of a standing figure (module docstring) of the browser worker's sizes, facing +u."""
    if pose not in STANDING_POSES:
        raise ValueError(f"no standing pose {pose!r}; the standing poses are {STANDING_POSES}")
    s_ = sizes["H"] - CROWN_GAP
    leg_v = sizes["legGap"] / 2 + sizes["legW"] / 2
    arm_v = sizes["tW"] / 2 + sizes["aW"] / 2 + 0.012
    foot = R["foot"] * s_
    j: dict[str, tuple[float, float, float]] = {}
    for lr, v in (("l", leg_v), ("r", -leg_v)):
        j[f"toe_{lr}"] = (foot * (1 - site_extra.HEEL_SHARE), v, 0.0)
        j[f"heel_{lr}"] = (-foot * site_extra.HEEL_SHARE, v, 0.0)
        j[f"ankle_{lr}"] = (0.0, v, R["ankle"] * s_)
        j[f"knee_{lr}"] = (0.0, v, R["knee"] * s_)
        j[f"hip_{lr}"] = (0.0, v, R["hip"] * s_)
    j["pelvis"] = (0.0, 0.0, R["hip"] * s_)
    j["neck"] = (0.0, 0.0, R["shoulder"] * s_)
    j["chin"] = (0.0, 0.0, R["chin"] * s_)
    j["crown"] = (0.0, 0.0, s_)
    upper = (R["shoulder"] - R["elbow"]) * s_
    fore = (R["elbow"] - R["wrist"]) * s_
    arms = arms or _default_arms(pose)
    for lr, v in (("l", arm_v), ("r", -arm_v)):
        mode, angle = arms[lr]
        shoulder = (0.0, v, R["shoulder"] * s_)
        elbow, wrist, _ = _arm(shoulder, mode, angle, upper, fore)
        j[f"shoulder_{lr}"], j[f"elbow_{lr}"], j[f"wrist_{lr}"] = shoulder, elbow, wrist
    return j


# ------------------------------------------------------------------------------------------- mesh helpers

def _unit3(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def _frame(d) -> tuple[np.ndarray, np.ndarray]:
    """(t, w) at right angles to the unit direction d: w the across axis v without its part along d, t = w x d (in the
    (u, z) plane), so that (t, w, d) is right-handed."""
    d = np.asarray(d, np.float64)
    w = _unit3(_V - np.dot(_V, d) * d)
    return np.cross(w, d), w


def _flat_mesh(tris) -> Mesh:
    """Triangles of corner points ((3T, 3)) with flat normals from their winding; st by the face's two other axes."""
    p = np.asarray(tris, np.float64).reshape(-1, 3, 3)
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    normals = np.repeat(n, 3, axis=0)
    flat = p.reshape(-1, 3)
    axis = np.argmax(np.abs(normals), axis=1)
    st = np.where(axis[:, None] == 2, flat[:, [0, 1]], np.where(axis[:, None] == 1, flat[:, [0, 2]], flat[:, [1, 2]]))
    return Mesh(flat, normals, st)


def _scaled(mesh: Mesh, s) -> Mesh:
    """mesh scaled along its axes by s (normals by the inverse, made unit again)."""
    s = np.asarray(s, np.float64)
    n = np.asarray(mesh.normals, np.float64) / s
    return Mesh(np.asarray(mesh.points, np.float64) * s, n / np.linalg.norm(n, axis=1, keepdims=True),
                np.asarray(mesh.st, np.float64) * np.array([max(s[0], s[1]), s[2]]))


@functools.lru_cache(maxsize=None)
def _unit_sphere(segments: int) -> Mesh:
    return shapes.ellipsoid(1.0, 1.0, 1.0, segments)


@functools.lru_cache(maxsize=None)
def _unit_dome(segments: int, rows: int) -> Mesh:
    """The closed unit half ball over z 0: its base disc and the dome."""
    prof = [(0.0, 0.0), (1.0, 0.0)] + [(math.cos(k * math.pi / 2 / rows), math.sin(k * math.pi / 2 / rows))
                                       for k in range(1, rows)] + [(0.0, 1.0)]
    return shapes.lathe(prof, segments)


def _placed(mesh: Mesh, rotation, centre) -> Mesh:
    return shapes.moved(mesh, rotation, centre)


def _ellipsoid(centre, rotation, semis, segments) -> Mesh:
    """An ellipsoid of half axes semis along the columns of rotation, centred at centre."""
    return _placed(_scaled(_unit_sphere(segments), semis), rotation, centre)


def _loft(rings, sides: int, caps=(True, True)) -> Mesh:
    """A tube through rings [(centre, a, b, sa, sb)] (ellipses centre + sa cos th a + sb sin th b, a x b pointing
    from each ring to the next): smooth sides (corner normals the sum of the neighbouring faces'), flat end caps where
    caps says; st (arc length round, length along the centres)."""
    th = np.arange(sides) * (2 * math.pi / sides)
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    P = np.stack([np.asarray(cen, np.float64) + sa * c * np.asarray(a) + sb * s * np.asarray(b)
                  for cen, a, b, sa, sb in rings])                           # (rings, sides, 3)
    A, B = P[:-1], np.roll(P[:-1], -1, axis=1)
    C, D = np.roll(P[1:], -1, axis=1), P[1:]
    n1, n2 = np.cross(B - A, C - A), np.cross(C - A, D - A)
    VN = np.zeros_like(P)
    VN[:-1] += n1 + n2 + np.roll(n1, 1, axis=1)
    VN[1:] += n2 + np.roll(n1 + n2, 1, axis=1)
    VN /= np.linalg.norm(VN, axis=2, keepdims=True)
    VA, VB, VC, VD = VN[:-1], np.roll(VN[:-1], -1, axis=1), np.roll(VN[1:], -1, axis=1), VN[1:]
    centres = np.array([np.asarray(r[0], np.float64) for r in rings])
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))])
    mean_r = np.array([0.5 * (r[3] + r[4]) for r in rings])
    k = np.arange(sides)
    s0 = mean_r[:, None] * (k * (2 * math.pi / sides))[None, :]
    s1 = mean_r[:, None] * ((k + 1) * (2 * math.pi / sides))[None, :]
    tA = np.stack([s0[:-1], np.repeat(along[:-1, None], sides, 1)], -1)
    tB = np.stack([s1[:-1], np.repeat(along[:-1, None], sides, 1)], -1)
    tC = np.stack([s1[1:], np.repeat(along[1:, None], sides, 1)], -1)
    tD = np.stack([s0[1:], np.repeat(along[1:, None], sides, 1)], -1)
    points = np.stack([A, B, C, A, C, D], axis=2).reshape(-1, 3)
    normals = np.stack([VA, VB, VC, VA, VC, VD], axis=2).reshape(-1, 3)
    st = np.stack([tA, tB, tC, tA, tC, tD], axis=2).reshape(-1, 2)
    parts = [Mesh(points, normals, st)]
    for on, flip in ((caps[0], True), (caps[1], False)):
        if not on:
            continue
        ring = P[0] if flip else P[-1]
        cen = centres[0] if flip else centres[-1]
        nxt = np.roll(ring, -1, axis=0)
        tri = np.stack([np.repeat(cen[None], sides, 0), nxt, ring] if flip else
                       [np.repeat(cen[None], sides, 0), ring, nxt], axis=1).reshape(-1, 3)
        parts.append(_flat_mesh(tri))
    return shapes.join(parts)


def _annulus(centre, a, b, inner, outer, sides: int, up: bool) -> Mesh:
    """The flat ring between the ellipses inner = (sa, sb) and outer round centre in the plane of a and b, facing
    a x b when up, else against it."""
    th = np.arange(sides) * (2 * math.pi / sides)
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    cen, a, b = (np.asarray(x, np.float64) for x in (centre, a, b))
    i = cen + inner[0] * c * a + inner[1] * s * b
    o = cen + outer[0] * c * a + outer[1] * s * b
    i1, o1 = np.roll(i, -1, axis=0), np.roll(o, -1, axis=0)
    tris = np.stack([i, o, o1, i, o1, i1] if up else [i, o1, o, i, i1, o1], axis=1).reshape(-1, 3)
    return _flat_mesh(tris)


def _tube(p0, p1, s0, s1, sides: int = LIMB_SIDES) -> Mesh:
    """A straight tapered elliptic tube from p0 to p1 with half sections s0 and s1 ((thick, wide): thick in the (u, z)
    plane at right angles to it, wide across), closed at both ends."""
    p0, p1 = np.asarray(p0, np.float64), np.asarray(p1, np.float64)
    d = _unit3(p1 - p0)
    t, w = _frame(d)
    return _loft([(p0, t, w, s0[0], s0[1]), (p1, t, w, s1[0], s1[1])], sides)


def _knob(p, d0, d1, semis) -> Mesh:
    """A rounded joint at p between segments of directions d0 and d1: an ellipsoid of half axes (thick, wide, thick)
    in the frame of their mean direction."""
    d = _unit3(np.asarray(d0, np.float64) + np.asarray(d1, np.float64))
    t, w = _frame(d)
    return _ellipsoid(p, np.column_stack([t, w, d]), (semis[0], semis[1], semis[0]), 10)


def _limb(joints3, semis, extend: float = 0.0) -> list[Mesh]:
    """A limb through three joints (hip, knee, ankle or shoulder, elbow, wrist): two tubes tapering by TAPER from
    semis (thick, wide) and a rounded middle joint; the last tube runs on extend metres past the last joint."""
    a, b, c = (np.asarray(p, np.float64) for p in joints3)
    s = [(semis[0] * f, semis[1] * f) for f in TAPER]
    end = c + extend * _unit3(c - b) if extend else c
    return [_tube(a, b, s[0], s[1]), _knob(b, _unit3(b - a), _unit3(c - b), s[1]), _tube(b, end, s[1], s[2])]


def _boot(a, b, thick: float, width: float) -> list[Mesh]:
    """A boot along the segment from its heel a to its toe b, inside the segment's box (thick at right angles to it in
    the (u, z) plane, width across): a sole SOLE thick on its lower side and a rounded upper over the whole sole; where
    the upper would reach under the floor (toes tucked under), it is made lower until it does not."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    L = float(np.linalg.norm(b - a))
    d = (b - a) / L
    n = _unit3(np.cross(d, _V))
    rot = np.column_stack([d, _V, n])
    sole = _placed(shapes.box(L, width, SOLE), rot, a + d * (L / 2) + n * (-thick / 2 + SOLE / 2))
    base = a + d * (L / 2) + n * (-thick / 2 + SOLE)
    height = thick - SOLE
    while True:
        upper = _placed(_scaled(_unit_dome(14, 5), (L / 2, width / 2 - 0.004, height)), rot, base)
        if upper.points[:, 2].min() >= 0.0:
            return [sole, upper]
        height *= 0.9


# ------------------------------------------------------------------------------------------- the trunk and head

def _trunk_keys(sizes: dict) -> list[tuple[float, float, float]]:
    """(t, su, sv): the trunk's sections, t from the hip joint along the trunk, su the half depth (front to back) and
    sv the half breadth: hips, waist (0.58 H), lower chest (0.66 H), chest (0.73 H), upper chest (0.79 H), shoulders,
    their slope and the neck's base (estimates)."""
    H, tD, tW = sizes["H"], sizes["tD"], sizes["tW"]
    s_ = H - CROWN_GAP
    hip = R["hip"] * s_
    sh = (R["shoulder"] - R["hip"]) * s_
    return [(0.0, max(0.44 * tD, sizes["legD"] / 2), max(0.44 * tW, sizes["legGap"] / 2 + sizes["legW"])),
            (0.58 * H - hip, 0.42 * tD, 0.41 * tW), (0.66 * H - hip, 0.47 * tD, 0.46 * tW),
            (0.73 * H - hip, 0.50 * tD, 0.50 * tW), (0.79 * H - hip, 0.48 * tD, 0.50 * tW),
            (sh, 0.42 * tD, 0.50 * tW), (sh + 0.025, 0.32 * tD, 0.36 * tW), (sh + 0.045, 0.20 * tD, 0.20 * tW)]


def _semis_at(keys, t: float) -> tuple[float, float]:
    for (t0, u0, v0), (t1, u1, v1) in zip(keys, keys[1:]):
        if t0 <= t <= t1:
            f = (t - t0) / (t1 - t0)
            return u0 + f * (u1 - u0), v0 + f * (v1 - v0)
    raise ValueError(f"t {t} outside the trunk")


class _Trunk:
    """The trunk frame: origin the pelvis joint, T the unit direction to the neck, V across, F = V x T the front."""

    def __init__(self, pelvis, neck):
        self.O = np.asarray(pelvis, np.float64)
        self.T = _unit3(np.asarray(neck, np.float64) - self.O)
        self.F = np.cross(_V, self.T)
        self.rot = np.column_stack([self.F, _V, self.T])

    def at(self, f: float, v: float, t: float) -> np.ndarray:
        return self.O + f * self.F + v * _V + t * self.T

    def rings(self, keys, ts, out: float = 0.0) -> list:
        return [(self.at(0.0, 0.0, t), self.F, _V, su + out, sv + out)
                for t in ts for su, sv in [_semis_at(keys, t)]]


def _between(keys, t0: float, t1: float) -> list[float]:
    return [t0] + [k[0] for k in keys if t0 < k[0] < t1] + [t1]


def _trunk_parts(model, trunk: _Trunk, sizes: dict, sp: dict) -> None:
    """Pelvis (trousers), torso (shirt), vest and bands along the trunk frame (module docstring)."""
    keys = _trunk_keys(sizes)
    H, s_ = sizes["H"], sizes["H"] - CROWN_GAP
    hip = R["hip"] * s_
    model.add(sp["trousers"], _loft(trunk.rings(keys, [k[0] for k in keys[:2]]), TRUNK_SIDES, (True, False)))
    model.add(sp["shirt"], _loft(trunk.rings(keys, [k[0] for k in keys[1:]]), TRUNK_SIDES, (False, True)))
    v0, top = max(0.0, VEST_FROM * H - hip), keys[5][0]
    ts = _between(keys, v0, top)
    model.add(sp["vest"], _loft(trunk.rings(keys, ts, VEST_OUT), TRUNK_SIDES, (False, False)))
    for t, up in ((v0, False), (top, True)):
        su, sv = _semis_at(keys, t)
        model.add(sp["vest"], _annulus(trunk.at(0, 0, t), trunk.F, _V, (su, sv), (su + VEST_OUT, sv + VEST_OUT),
                                       TRUNK_SIDES, up))
    for f in BAND_AT:
        d0 = f * H - hip
        model.add("worker_vest_band", _loft(trunk.rings(keys, _between(keys, d0, d0 + BAND), BAND_OUT), TRUNK_SIDES,
                                            (False, False)))
        for t, up in ((d0, False), (d0 + BAND, True)):
            su, sv = _semis_at(keys, t)
            model.add("worker_vest_band", _annulus(trunk.at(0, 0, t), trunk.F, _V, (su + VEST_OUT, sv + VEST_OUT),
                                                   (su + BAND_OUT, sv + BAND_OUT), TRUNK_SIDES, up))


def _head_parts(model, trunk: _Trunk, sizes: dict, sp: dict) -> None:
    """Neck, cranium, jaw, nose and ears (skin), the helmet shell and its front brim, in the trunk frame."""
    s_ = sizes["H"] - CROWN_GAP
    rh, rim, hh = sizes["rh"], sizes["rim"], sizes["hh"]
    hip = R["hip"] * s_
    t_sh, t_chin, t_crown = (R["shoulder"] * s_ - hip, R["chin"] * s_ - hip, s_ - hip)
    neck = [(trunk.at(-0.012, 0.0, t), trunk.F, _V, a, b) for t, a, b in
            ((t_sh - 0.02, 0.055, 0.060), (t_chin + 0.02, 0.048, 0.052))]
    model.add(sp["skin"], _loft(neck, LIMB_SIDES))
    c_h, c_j = 0.062 * s_, 0.035 * s_
    t_cc = t_crown - c_h                                   # the cranium's centre
    model.add(sp["skin"], _ellipsoid(trunk.at(0.0, 0.0, t_cc), trunk.rot, (rh, 0.8 * rh, c_h), 20))
    model.add(sp["skin"], _ellipsoid(trunk.at(0.25 * rh, 0.0, t_chin + c_j), trunk.rot, (0.68 * rh, 0.62 * rh, c_j),
                                     16))
    t_nose = NOSE * s_ - hip
    face = rh * math.sqrt(max(0.0, 1 - ((t_nose - t_cc) / c_h) ** 2))
    model.add(sp["skin"], _ellipsoid(trunk.at(face - 0.004, 0.0, t_nose), trunk.rot, (0.020, 0.011, 0.022), 8))
    t_ear = 0.930 * s_ - hip
    side_v = 0.8 * rh * math.sqrt(max(0.0, 1 - ((t_ear - t_cc) / c_h) ** 2))
    for sgn in (-1, 1):
        model.add(sp["skin"], _ellipsoid(trunk.at(-0.08 * rh, sgn * (side_v - 0.002), t_ear), trunk.rot,
                                         (0.030, 0.012, 0.031), 8))
    t_rim = t_crown + CROWN_GAP - hh
    a, c = rh + rim, hh
    step = math.pi / 2 / SHELL_ROWS
    prof = [(a * math.cos(k * step), c * math.sin(k * step)) for k in range(SHELL_ROWS)] + [(0.0, c), (0.0, c - SHELL)]
    prof += [((a - SHELL) * math.cos(k * step), (c - SHELL) * math.sin(k * step))
             for k in range(SHELL_ROWS - 1, -1, -1)] + [(a, 0.0)]
    model.add(sp["helmet"], _placed(shapes.lathe(prof, SHELL_SIDES), trunk.rot, trunk.at(0.0, 0.0, t_rim)))
    rb = (2 * (rh + rim) + 0.05) / 2                       # the browser's brim disc, centred 0.015 m ahead
    arc = [(0.015 + rb * math.cos(x), rb * math.sin(x)) for x in np.linspace(-math.pi / 2, math.pi / 2, 13)]
    model.add(sp["helmet"], _brim(arc, trunk, t_rim, t_rim + BRIM_T))


def _brim(poly, trunk: _Trunk, t0: float, t1: float) -> Mesh:
    """The prism of the convex polygon poly ((f, v), anticlockwise) from t0 to t1 along the trunk frame."""
    lo = [trunk.at(f, v, t0) for f, v in poly]
    hi = [trunk.at(f, v, t1) for f, v in poly]
    tris = []
    for i in range(1, len(poly) - 1):
        tris += [lo[0], lo[i + 1], lo[i], hi[0], hi[i], hi[i + 1]]
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        tris += [lo[i], lo[j], hi[j], lo[i], hi[j], hi[i]]
    return _flat_mesh(tris)


# ------------------------------------------------------------------------------------------- limbs, hands, objects

def _hand(wrist, d, sizes: dict) -> Mesh:
    """A mitten hand from the wrist along d: an ellipsoid (hand length along d, breadth aD - 0.01 in the (u, z) plane,
    HAND_T across)."""
    hand = R["hand"] * (sizes["H"] - CROWN_GAP)
    d = _unit3(d)
    t, w = _frame(d)
    centre = np.asarray(wrist, np.float64) + d * (hand / 2)
    return _ellipsoid(centre, np.column_stack([t, w, d]), ((sizes["aD"] - 0.01) / 2, HAND_T / 2, hand / 2), 12)


def _margin(points, bounds) -> float:
    umin, umax, vmin, vmax, zmin, zmax = bounds
    p = np.asarray(points, np.float64)
    return float(np.min(np.concatenate([p[:, 0] - umin, umax - p[:, 0], p[:, 1] - vmin, vmax - p[:, 1],
                                        p[:, 2] - zmin, zmax - p[:, 2]])))


def _load(plywood: bool, sizes: dict, bounds) -> list[tuple[str, Mesh]]:
    """The carried load against the chest, between the hands: from BAND_OUT + 3 mm before the bands' front to
    HAND_MARGIN inside the box's front, the hands' inner faces at its sides, LOAD_H high with its top at LOAD_TOP S;
    plywood_raw offcuts about PLY thick with PLY_GAP gaps, or a folded bag_kraft sack (an ellipsoid)."""
    s_ = sizes["H"] - CROWN_GAP
    u0 = (sizes["tD"] + 2 * BAND_OUT) / 2 + 0.003
    u1 = bounds[1] - HAND_MARGIN
    half = sizes["tW"] / 2 + sizes["aW"] / 2 + 0.012 - HAND_T / 2
    z1 = LOAD_TOP * s_
    z0 = z1 - LOAD_H
    if not plywood:
        centre = (0.5 * (u0 + u1), 0.0, 0.5 * (z0 + z1))
        return [("bag_kraft", _ellipsoid(centre, np.eye(3), ((u1 - u0) / 2, half, LOAD_H / 2), 16))]
    k = max(1, math.floor((u1 - u0 + PLY_GAP) / (PLY + PLY_GAP)))
    thick = (u1 - u0 - (k - 1) * PLY_GAP) / k
    sheets = [shapes.moved(shapes.box(thick, 2 * half, LOAD_H), np.eye(3),
                           (u0 + thick / 2 + i * (thick + PLY_GAP), 0.0, 0.5 * (z0 + z1))) for i in range(k)]
    return [("plywood_raw", shapes.join(sheets))]


def _tool(shovel: bool, centre) -> list[tuple[str, Mesh]]:
    """A tool upright beside the leg, held at the hand's centre: a shovel (blade BLADE from LIFT above the floor, its
    face across, and a timber handle up to 0.08 m above the hand) or a spirit level (LEVEL, its top 0.04 m above the
    hand's centre)."""
    cu, cv, cz = (float(x) for x in centre)
    if shovel:
        w, h, th = BLADE
        blade = shapes.moved(shapes.box(w, th, h), np.eye(3), (cu, cv, LIFT + h / 2))
        top = cz + 0.08
        handle = shapes.moved(shapes.cylinder(HANDLE_R, top - (LIFT + h), 10), np.eye(3), (cu, cv, LIFT + h))
        return [("steel_dark", blade), ("timber", handle)]
    length, depth, th = LEVEL
    top = cz + 0.04
    return [("steel_yellow", shapes.moved(shapes.box(depth, th, length), np.eye(3), (cu, cv, top - length / 2)))]


# ------------------------------------------------------------------------------------------- figures

class _Model:
    def __init__(self):
        self.parts: dict[str, list[Mesh]] = {}

    def add(self, key: str, mesh: Mesh) -> None:
        self.parts.setdefault(key, []).append(mesh)

    def done(self) -> list[ModelMesh]:
        return [ModelMesh(key, shapes.join(meshes)) for key, meshes in self.parts.items()]


def standing_arms(item: dict, side, scene_seed, clutter_seed, pose: str | None = None):
    """(pose, arms, held) of a standing worker: its pose (pose_of unless forced), each arm's (mode, angle) after the
    reductions of the module docstring, and the held object's [(key, mesh)]."""
    pose = pose or pose_of(item, scene_seed, clutter_seed)
    if pose not in STANDING_POSES:
        raise ValueError(f"no standing pose {pose!r}; the standing poses are {STANDING_POSES}")
    sizes, bounds = side.sizes, item_bounds(side)
    held_rng = model_rng(scene_seed, clutter_seed, item["id"], "held")
    first, second = held_rng(), held_rng()
    acting = "l" if second < 0.5 else "r"
    arms = _default_arms(pose, acting)
    held = _load(first < 0.5, sizes, bounds) if pose == "carrying" else []
    for lr in "lr":
        mode, angle = arms[lr]
        holds = pose == "tool" and lr == acting
        while True:
            j = standing_joints(pose, sizes, {**arms, lr: (mode, angle)})
            elbow, wrist = np.asarray(j[f"elbow_{lr}"]), np.asarray(j[f"wrist_{lr}"])
            d = _unit3(wrist - elbow)
            hand = _hand(wrist, d, sizes)
            extra = _tool(first < 0.5, wrist + d * (R["hand"] * (sizes["H"] - CROWN_GAP) / 2)) if holds else []
            pts = np.concatenate([hand.points] + [m.points for _, m in extra])
            if _margin(pts, bounds) >= HAND_MARGIN:
                break
            if angle <= 0.0:
                raise ValueError(f"worker {item['id']}: the {pose} pose's {lr} hand does not keep inside its box")
            angle = max(0.0, angle - ANGLE_STEP)
        arms[lr] = (mode, angle)
        if holds:
            held = extra
    return pose, arms, held


def _body(joints: dict, sizes: dict, sp: dict, boots: list, extend: dict) -> _Model:
    """Every part of a figure but the held object, from its joints: boots, legs, trunk, arms, hands, head, helmet."""
    model = _Model()
    for a, b, thick, width in boots:
        for mesh in _boot(a, b, thick, width):
            model.add("rubber", mesh)
    trunk = _Trunk(joints["pelvis"], joints["neck"])
    for lr in "lr":
        for mesh in _limb((joints[f"hip_{lr}"], joints[f"knee_{lr}"], joints[f"ankle_{lr}"]),
                          (sizes["legD"] / 2, sizes["legW"] / 2), extend[lr]):
            model.add(sp["trousers"], mesh)
    _trunk_parts(model, trunk, sizes, sp)
    arm_v = sizes["tW"] / 2 + sizes["aW"] / 2 + 0.012
    t_sh = (R["shoulder"] - R["hip"]) * (sizes["H"] - CROWN_GAP)
    for lr, sgn in (("l", 1), ("r", -1)):
        model.add(sp["shirt"], _ellipsoid(trunk.at(0.0, sgn * (arm_v - 0.01), t_sh), trunk.rot,
                                          (sizes["aD"] / 2, sizes["aW"] / 2 + 0.01, 0.6 * sizes["aW"]), 10))
        for mesh in _limb((joints[f"shoulder_{lr}"], joints[f"elbow_{lr}"], joints[f"wrist_{lr}"]),
                          (sizes["aD"] / 2, sizes["aW"] / 2)):
            model.add(sp["shirt"], mesh)
        wrist = np.asarray(joints[f"wrist_{lr}"])
        model.add(sp["skin"], _hand(wrist, wrist - np.asarray(joints[f"elbow_{lr}"]), sizes))
    _head_parts(model, trunk, sizes, sp)
    return model


def _down(joints: dict, lr: str) -> float:
    """0.03 m when the shank points down (its end then runs on into the boot), else 0."""
    d = _unit3(np.asarray(joints[f"ankle_{lr}"]) - np.asarray(joints[f"knee_{lr}"]))
    return 0.03 if d[2] < -0.9 else 0.0


def figure(item: dict, side, scene_seed, clutter_seed, pose: str | None = None) -> list[ModelMesh]:
    """The figure of a worker or worker_low item (module docstring)."""
    sizes, sp = side.sizes, side.spec
    boot_w, half = sizes["legW"] + 0.01, site_extra.BOOT / 2
    if item["kind"] == "worker":
        pose, arms, held = standing_arms(item, side, scene_seed, clutter_seed, pose)
        joints = standing_joints(pose, sizes, arms)
        boots = [((0.03 - 0.26 / 2, joints[f"ankle_{lr}"][1], half), (0.03 + 0.26 / 2, joints[f"ankle_{lr}"][1], half),
                  site_extra.BOOT, boot_w) for lr in "lr"]
    elif item["kind"] == "worker_low":
        if pose not in (None, item["subkind"]):
            raise ValueError(f"a {item['subkind']} worker takes no other pose ({pose!r})")
        joints = site_extra.low_pose_joints(item["subkind"], sizes)
        held = []
        boots = []
        for lr in "lr":
            if item["subkind"] == "kneeling" and lr == "r":
                boots.append((joints["ankle_r"], joints["toe_r"], site_extra.BOOT, boot_w))
            else:
                heel, toe = joints[f"heel_{lr}"], joints[f"toe_{lr}"]
                boots.append(((heel[0], heel[1], half), (toe[0], toe[1], half), site_extra.BOOT, boot_w))
    else:
        raise ValueError(f"no figure of the kind {item['kind']!r}")
    model = _body(joints, sizes, sp, boots, {lr: _down(joints, lr) for lr in "lr"})
    for key, mesh in held:
        model.add(key, mesh)
    return model.done()
