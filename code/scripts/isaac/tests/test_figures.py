"""M3 Task 8: human figures (figures.py), the browser's standing workers in four poses and the added bending and
kneeling workers, built in each item's own box."""
import collections
import copy
import math

import numpy as np

import clutter
import figures as F
import jsnum
import shapes
import site_extra
import site_models as M
import states
from conftest import CLUTTER_SCENE_SEED, clutter_scene
from test_shapes import areas
from test_site_models import CLUTTER, SEED, built, built_added, points_of, replay, world_excess

R = site_extra.RATIOS
TOP = 1 - 2 ** -32
HELD = {"carrying": ({"plywood_raw"}, {"bag_kraft"}), "tool": ({"steel_dark", "timber"}, {"steel_yellow"}),
        "idle": (set(),), "talking": (set(),)}


def stature(sizes) -> float:
    return sizes["H"] - site_extra.CROWN_GAP


def workers(n, seed0=0, world=False) -> list:
    return built("worker", n, seed0, world)


def tall_small_helmet(hh_draw, i=0) -> tuple:
    """The tallest browser worker with the smallest helmet: H 1.9 m, rh 0.095 m, rim 0.025 m, hh from hh_draw (0 for
    0.10 m, TOP for 0.13 m); the spec's five draws 0.5."""
    item, side = clutter.build_item("worker", replay([0.5] * 5 + [TOP] + [0.5] * 7 + [0.0, hh_draw, 0.0]), 0.0, 0.0,
                                    0.0, 0.0)
    assert side.sizes["H"] > 1.8999 and side.sizes["rh"] == 0.095 and side.sizes["rim"] == 0.025
    return {**item, "id": 6000 + i}, side, 0.0


def worn(side) -> set:
    sp = side.spec
    return {sp["trousers"], sp["shirt"], sp["vest"], "worker_vest_band", sp["skin"], sp["helmet"], "rubber"}


def keyed(models) -> dict:
    return {m.key: m.mesh.points for m in models}


def head_points(skin, sizes) -> np.ndarray:
    """The skin points of the head of a standing figure: at or above the chin, within the head's width and ears."""
    return skin[(skin[:, 2] >= R["chin"] * stature(sizes) - 1e-9) & (np.abs(skin[:, 1]) <= 0.8 * sizes["rh"] + 0.03)]


def margin(points, side) -> float:
    """The least distance of item-frame points to the faces of item_bounds(side), negative outside."""
    umin, umax, vmin, vmax, zmin, zmax = M.item_bounds(side)
    p = np.asarray(points, np.float64)
    return float(np.min(np.concatenate([p[:, 0] - umin, umax - p[:, 0], p[:, 1] - vmin, vmax - p[:, 1],
                                        p[:, 2] - zmin, zmax - p[:, 2]])))


def front_at(points, z) -> float:
    """The largest u of the points at v 0 in front (the rings' first points) at each height, interpolated at z."""
    q = points[(np.abs(points[:, 1]) < 1e-9) & (points[:, 0] > 0)]
    heights = np.unique(np.round(q[:, 2], 9))
    fronts = [q[np.abs(q[:, 2] - h) < 1e-9, 0].max() for h in heights]
    return float(np.interp(z, heights, fronts))


def components(mesh) -> list:
    """The connected parts of a mesh (triangles sharing a corner, by rounded position), as arrays of points."""
    p = np.round(np.asarray(mesh.points, np.float64), 9).reshape(-1, 3, 3)
    parent = list(range(len(p)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    first = {}
    for t, tri in enumerate(p):
        for corner in map(tuple, tri):
            if corner in first:
                parent[find(t)] = find(first[corner])
            else:
                first[corner] = t
    groups = collections.defaultdict(list)
    for t in range(len(p)):
        groups[find(t)].append(p[t])
    return [np.concatenate(g) for g in groups.values()]


def test_figures_inside_their_boxes():
    # 2000 browser workers (each standing pose forced in turn through pose, the tallest figure with the smallest
    # helmet among them: H 1.9 m, rh 0.095 m, rim 0.025 m) and 1000 worker_low items: box_excess <= 1e-9 in the item
    # frame, world float32 within 1e-4 m; in each standing pose the hand and held-object points lie at least 5 mm
    # inside the box
    cases = workers(1996) + [tall_small_helmet(TOP, i) for i in range(4)]
    for i, (item, side, zb) in enumerate(cases):
        pose = F.STANDING_POSES[i % 4]
        models = F.figure(item, side, SEED, CLUTTER, pose=pose)
        assert M.box_excess(points_of(models), side) <= 1e-9, pose
        by = keyed(models)
        skin = by[side.spec["skin"]]
        hands = skin[np.abs(skin[:, 1]) > side.sizes["tW"] / 2]
        assert len(hands) and margin(hands, side) >= 0.005 - 1e-12, pose
        held = [pts for key, pts in by.items() if key not in worn(side)]
        if pose in ("carrying", "tool"):
            assert held and margin(np.concatenate(held), side) >= 0.005 - 1e-12, pose
        else:
            assert not held
    for item, side, zb in workers(100, 70000, world=True) + built_added("worker_low", 100, 71000, world=True):
        models = F.figure(item, side, SEED, CLUTTER)
        world = np.concatenate([shapes.to_world(m.mesh, side, zb).points for m in models])
        assert world.dtype == np.float32 and world_excess(world, item, zb) <= 1e-4
    for item, side, zb in built_added("worker_low", 1000):
        assert M.box_excess(points_of(F.figure(item, side, SEED, CLUTTER)), side) <= 1e-9, item["subkind"]


def test_figure_reaches_the_top():
    # standing: the helmet's highest point is z1 within 1 mm; low poses span at least 90 % of their box in each axis
    for i, (item, side, zb) in enumerate(workers(400, 30000)):
        by = keyed(F.figure(item, side, SEED, CLUTTER, pose=F.STANDING_POSES[i % 4]))
        z1 = M.item_bounds(side)[5]
        assert abs(by[side.spec["helmet"]][:, 2].max() - z1) <= 1e-3
    for item, side, zb in built_added("worker_low", 400, 31000):
        p = points_of(F.figure(item, side, SEED, CLUTTER))
        b = M.item_bounds(side)
        for k in range(3):
            assert np.ptp(p[:, k]) >= 0.9 * (b[2 * k + 1] - b[2 * k]), (item["subkind"], k)


def test_helmet_fit():
    # the crown lies 0.030 to 0.040 m under z1 and inside the shell, and every head point above the shell's rim lies
    # inside the shell (its inner surface, polygon included)
    cases = workers(300, 40000) + [tall_small_helmet(d, i) for i, d in enumerate((0.0, 0.5, TOP))]
    k = math.cos(math.pi / F.SHELL_SIDES) * math.cos(math.pi / (4 * F.SHELL_ROWS))
    for item, side, zb in cases:
        s = side.sizes
        head = head_points(keyed(F.figure(item, side, SEED, CLUTTER, pose="idle"))[side.spec["skin"]], s)
        z1 = M.item_bounds(side)[5]
        assert 0.030 <= z1 - head[:, 2].max() <= 0.040
        rim = z1 - s["hh"]
        above = head[head[:, 2] > rim]
        a, c = k * (s["rh"] + s["rim"] - F.SHELL), k * (s["hh"] - F.SHELL)
        inside = (above[:, 0] / a) ** 2 + (above[:, 1] / a) ** 2 + ((above[:, 2] - rim) / c) ** 2
        assert len(above) and inside.max() <= 1


def test_figure_proportions():
    # in the idle pose the ankle, knee, hip, shoulder and chin heights equal Drillis and Contini's ratios of S within
    # 1 mm, the elbow and wrist within 5 mm
    for item, side, zb in workers(200, 50000) + [tall_small_helmet(TOP)]:
        s = side.sizes
        S = stature(s)
        j = F.standing_joints("idle", s)
        for name, tol in (("ankle", 1e-3), ("knee", 1e-3), ("hip", 1e-3), ("shoulder", 1e-3), ("elbow", 5e-3),
                          ("wrist", 5e-3)):
            for lr in "lr":
                assert abs(j[f"{name}_{lr}"][2] - R[name] * S) <= tol, name
        assert abs(j["chin"][2] - R["chin"] * S) <= 1e-3 and abs(j["crown"][2] - S) <= 1e-3


def test_figure_faces_its_torso():
    # the nose tip has the largest u of the head's points, and the toes point to +u
    for i, (item, side, zb) in enumerate(workers(200, 60000)):
        by = keyed(F.figure(item, side, SEED, CLUTTER, pose=F.STANDING_POSES[i % 4]))
        head = head_points(by[side.spec["skin"]], side.sizes)
        tip = head[np.argmax(head[:, 0])]
        assert abs(tip[1]) <= 0.012 and abs(tip[2] - F.NOSE * stature(side.sizes)) <= 0.03
        boots = by["rubber"]
        for sgn in (-1, 1):
            b = boots[boots[:, 1] * sgn > 0]
            assert b[:, 0].max() > -b[:, 0].min() + 0.03


def test_vest_bands():
    # standing figures: the worker_vest_band mesh holds two connected parts centred at 0.60 H + 0.025 and
    # 0.69 H + 0.025 above the floor, within 5 mm; low poses: the bands lie on the trunk at the same distances from the
    # hip joint as in the standing figure of the same sizes
    for i, (item, side, zb) in enumerate(workers(100, 70000)):
        band = {m.key: m.mesh for m in F.figure(item, side, SEED, CLUTTER, pose=F.STANDING_POSES[i % 4])}
        parts = components(band["worker_vest_band"])
        H = side.sizes["H"]
        assert len(parts) == 2
        centres = sorted(0.5 * (p[:, 2].min() + p[:, 2].max()) for p in parts)
        assert abs(centres[0] - (0.60 * H + 0.025)) <= 5e-3 and abs(centres[1] - (0.69 * H + 0.025)) <= 5e-3
        # each band stands at least 2 mm proud of the vest at its middle, at the front (v 0, the rings' first points)
        vest = band[side.spec["vest"]].points
        for p in parts:
            zc = 0.5 * (p[:, 2].min() + p[:, 2].max())
            assert front_at(p, zc) - front_at(vest, zc) >= 0.002
    for item, side, zb in built_added("worker_low", 100, 72000):
        s = side.sizes
        j = site_extra.low_pose_joints(item["subkind"], s)
        pelvis = np.array(j["pelvis"])
        axis = np.array(j["neck"]) - pelvis
        axis /= np.linalg.norm(axis)
        band = {m.key: m.mesh for m in F.figure(item, side, SEED, CLUTTER)}["worker_vest_band"]
        parts = sorted(components(band), key=lambda p: float(((p - pelvis) @ axis).mean()))
        assert len(parts) == 2
        for p, f in zip(parts, (0.60, 0.69)):
            d = (p - pelvis) @ axis
            d0 = f * s["H"] - R["hip"] * stature(s)
            assert abs(d.min() - d0) <= 1e-6 and abs(d.max() - (d0 + F.BAND)) <= 1e-6


def test_pose_draws():
    # over 400 workers every standing pose occurs at least 60 times; the pose comes from model_rng(..., "pose"), and
    # the layout and side data are equal before and after the figures are built
    counts = collections.Counter()
    for item, side, zb in workers(400, 90000):
        pose = F.pose_of(item, SEED, CLUTTER)
        assert pose == F.STANDING_POSES[jsnum.integer(M.model_rng(SEED, CLUTTER, item["id"], "pose"), 0, 4)]
        counts[pose] += 1
    assert set(counts) == set(F.STANDING_POSES) and min(counts.values()) >= 60
    for item, side, zb in built_added("worker_low", 50, 91000):
        assert F.pose_of(item, SEED, CLUTTER) == item["subkind"] and item["subkind"] in F.LOW_POSES
    scene = clutter_scene(1)
    eff = states.effective_for_draw(scene.elements, 2, ["stripping", "concrete"], [{"share": 0.5}, None],
                                    CLUTTER_SCENE_SEED)
    opts = {"seed": 4, "density": 3}
    before = clutter.clutter_layout(scene, eff, opts)
    added_before = site_extra.added_layout(scene, eff, before, opts)
    lay, added = copy.deepcopy(before), copy.deepcopy(added_before)
    n = {"worker": 0, "worker_low": 0}
    for layout in (lay, added):
        for it in layout.items:
            if it["kind"] in n:
                F.figure(it, layout.side[it["id"]], SEED, CLUTTER)
                n[it["kind"]] += 1
    assert n["worker"] > 0 and n["worker_low"] > 0
    assert lay == before and added == added_before
    assert clutter.clutter_layout(scene, eff, opts) == before


def test_figure_budget_and_mats():
    # at most 6000 triangles; one mesh per key; keys from the drawn trousers, shirt, vest, band, skin, helmet and
    # rubber mats and the held object's mats only
    seen = collections.Counter()
    cases = [(item, side, F.STANDING_POSES[i % 4]) for i, (item, side, zb) in enumerate(workers(400, 100000))]
    cases += [(item, side, None) for item, side, zb in built_added("worker_low", 200, 101000)]
    for item, side, pose in cases:
        models = F.figure(item, side, SEED, CLUTTER, pose=pose)
        keys = [m.key for m in models]
        assert len(keys) == len(set(keys)) and sum(len(m.mesh.points) // 3 for m in models) <= 6000
        assert worn(side) <= set(keys)
        held = set(keys) - worn(side)
        assert held in HELD[pose or "idle"], (pose, held)
        seen[(pose, frozenset(held))] += 1
        for m in models:
            assert areas(m.mesh).min() >= 1e-10 and np.allclose(np.linalg.norm(m.mesh.normals, axis=1), 1.0,
                                                                atol=1e-9)
    for pose in ("carrying", "tool"):
        assert all(seen[(pose, frozenset(h))] >= 20 for h in HELD[pose]), pose
