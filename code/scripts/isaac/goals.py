"""Robot goals from the BIM alone (M4 Task 5).

A storey's targets are its columns and walls that stand in the draw (states.state_of_element), as the data generator
chooses its target elements. Candidate views follow the generator's target-pose rule (distance U(1.5, 9.0) m, bearing
U(-pi, pi), the free disc world.ground_free(x, y, storey, 0.5), the camera turned to the target's centre), drawn from
the tour's own stream. A view's visibility is the share of croprule's silhouette samples (the two extreme footprint
corners as the camera sees them, at croprule.Z_LEVELS above the floor) whose rays from the camera reach the target's
own triangles first (raycast.first_hit); each sample sits 1 cm inside the footprint, towards its centre, so that a
ray aimed at it meets the target rather than grazing its edge. tours.py's pure functions (bim_score, jitter,
resolve_goal) are ported, and its readers are never called (they read real data).

Interface:
    targets(meshes, package: str, draw: dict, storey: int) -> list[dict]
        {id, role, state, obb, center (x, y), corners (4 plan corners), z0, z1} of the storey's columns and walls
        with an obb and a state, sorted by id (meshes is raycast.SceneMeshes of the same draw, whose triangles the
        target must own).
    candidate_views(world, target, storey, tour_seed, n=24) -> list[dict]
        {x, y, heading_deg, dist_m}: at most 400 tries of d = uniform(1.5, 9.0) and phi = uniform(-pi, pi) from
        mulberry32(seed_for(seed_for(tour_seed, 'goals'), target id)); the first n free views.
    visibility(meshes, view, target, camera_height) -> float
    bim_score(view, center) -> float; jitter(floor_index, k, col_index) -> tuple; resolve_goal(grid, best, jit)
        -> tuple: tours.py's (scripts/cmp728/tours.py, frozen), with the same constants.
    start_cell(grid, box, tour_seed) -> tuple[float, float, float]
        (x, y, psi): a plan-free cell centre of robot.OccupancyGrid grid inside box (x0, y0, x1, y1), the plan box of
        the storey's floor slabs, at index floor(u n) of the free cells in row-major order and psi = uniform(-pi, pi),
        both from mulberry32(seed_for(tour_seed, 'start')); ValueError when the box holds no free cell.
    goals_for_storey(world, grid, meshes, package, draw, storey, tour_seed, prof, n_targets=None) -> list[dict]
        {id, target, x, y, psi, source, view}: for each target the view with the least bim_score among its
        candidates, then jitter(storey, 0, index of the target) and resolve_goal in the grid (built with the
        profile's radius); targets whose goal does not resolve are left out; with n_targets, the first n of a
        mulberry32(seed_for(tour_seed, 'targets')) Fisher-Yates shuffle of the resolved goals, in shuffle order.

The module reads the scene package through scene_pkg (paths.check_allowed) and writes nothing.
"""
from __future__ import annotations

import math

import numpy as np

import jsnum
import raycast
import scene_pkg
import states

D_RANGE = (1.5, 9.0)                       # the generator's target-pose distance (datagen_math.js POSE)
POSE_TRIES = 400
POSE_CLEARANCE = 0.5                       # the generator's free disc (datagen_run.js)
INSET = 0.01                               # m: each silhouette sample moves this far into the footprint
# tours.py's constants
D_REF = 3.5
HALF_FOV_DEG = 44.5
VIS_WEIGHT = 2.0
JITTER_SEED = 20261128
JITTER_R = 0.3
JITTER_PSI_DEG = 10.0
GOAL_SNAP_M = 0.5


def _croprule():
    """croprule (frozen, scripts/cmp728, which paths puts on sys.path); it reads no file at import."""
    import croprule
    return croprule


def _uniform(rng, lo, hi) -> float:
    return lo + (hi - lo) * rng()


def _corners(obb) -> list[tuple[float, float]]:
    cx, cy, ux, uy, a, b = obb["cx"], obb["cy"], obb["ux"], obb["uy"], obb["a"], obb["b"]
    return [(cx + su * a * ux - sv * b * uy, cy + su * a * uy + sv * b * ux) for su, sv in
            ((1, 1), (-1, 1), (-1, -1), (1, -1))]


def targets(meshes, package: str, draw: dict, storey: int) -> list[dict]:
    """The storey's columns and walls with an obb and a state in the draw, sorted by id (module docstring)."""
    pkg = scene_pkg.load_scene(package)
    n = len(pkg.meta["storeys"])
    eff = states.effective_for_draw(pkg.elements, n, draw["requested"], draw["mixed"], draw["seeds"]["geometry"])
    out = []
    for el in pkg.elements:
        if el.role not in ("column", "wall") or el.storey != storey or not isinstance(el.obb, dict):
            continue
        state = states.state_of_element(el, eff)
        if state is None or el.id not in meshes.slices:
            continue
        o = el.obb
        out.append({"id": el.id, "role": el.role, "state": state, "obb": dict(o), "center": (o["cx"], o["cy"]),
                    "corners": _corners(o), "z0": el.z0, "z1": el.z1})
    return sorted(out, key=lambda t: t["id"])


def candidate_views(world, target, storey, tour_seed, n=24) -> list[dict]:
    """The first n free views of the target (module docstring)."""
    rng = jsnum.mulberry32(jsnum.seed_for(jsnum.seed_for(tour_seed, "goals"), target["id"]))
    cx, cy = target["center"]
    views = []
    for _ in range(POSE_TRIES):
        d = _uniform(rng, *D_RANGE)
        phi = _uniform(rng, -math.pi, math.pi)
        x, y = cx + d * math.cos(phi), cy + d * math.sin(phi)
        if not world.ground_free(x, y, storey, POSE_CLEARANCE):
            continue
        views.append({"x": x, "y": y, "heading_deg": math.degrees(math.atan2(cy - y, cx - x)), "dist_m": d})
        if len(views) == n:
            break
    return views


def visibility(meshes, view, target, camera_height) -> float:
    """The share of the silhouette samples whose rays reach the target's own triangles first (module docstring)."""
    cr = _croprule()
    storey = jsnum.at(meshes.storeys, _storey_of(meshes, target))
    floor = float(storey.get("floor_top", 0.0)) if isinstance(storey, dict) else 0.0
    cam = np.array([view["x"], view["y"], floor + camera_height])
    corners = np.asarray(target["corners"], float)
    center = np.asarray(target["center"], float)
    i_left, i_right = cr.silhouette_corners(cam[:2], corners, center)
    seen = total = 0
    for i in (i_left, i_right):
        toward = center - corners[i]
        length = float(np.hypot(*toward))
        corner = corners[i] + (toward / length * INSET if length > 0 else 0.0)
        for z in cr.Z_LEVELS:
            point = np.array([corner[0], corner[1], floor + float(z)])
            ray = point - cam
            dist = float(np.linalg.norm(ray))
            total += 1
            if dist <= 0:
                continue
            _, ident, _ = raycast.first_hit(meshes, cam, ray, dist + 0.05)
            seen += ident == target["id"]
    return seen / total if total else 0.0


def _storey_of(meshes, target) -> int:
    for el in meshes.elements:
        if el.id == target["id"]:
            return el.storey
    raise ValueError(f"no element {target['id']}")


def wrap_deg(a: float) -> float:
    """tours.py wrap_deg: degrees in [-180, 180)."""
    return (float(a) + 180.0) % 360.0 - 180.0


def bim_score(view: dict, center) -> float:
    """tours.py bim_score: |dist_m - 3.5| + |wrap(bearing to the centre - heading)| / 44.5 + 2 (1 - vis_frac)."""
    bearing = math.degrees(math.atan2(float(center[1]) - view["y"], float(center[0]) - view["x"]))
    return (abs(view["dist_m"] - D_REF) + abs(wrap_deg(bearing - view["heading_deg"])) / HALF_FOV_DEG
            + VIS_WEIGHT * (1.0 - view["vis_frac"]))


def jitter(floor_index: int, k: int, col_index: int) -> tuple[float, float, float]:
    """tours.py jitter: (dx, dy, dpsi_deg) from default_rng([20261128, floor index, k, column index])."""
    rng = np.random.default_rng([JITTER_SEED, int(floor_index), int(k), int(col_index)])
    r = JITTER_R * math.sqrt(float(rng.random()))
    th = float(rng.uniform(0.0, 2.0 * math.pi))
    dpsi = float(rng.uniform(-JITTER_PSI_DEG, JITTER_PSI_DEG))
    return r * math.cos(th), r * math.sin(th), dpsi


def resolve_goal(grid, best: dict, jit) -> tuple:
    """tours.py resolve_goal: the jittered goal, snapped within 0.5 m, the un-jittered one, or (None, 'unresolved')."""
    dx, dy, dpsi = jit
    xy = np.array([best["x"] + dx, best["y"] + dy], float)
    psi = math.radians(wrap_deg(best["heading_deg"] + dpsi))
    if grid.is_plannable(xy):
        return (float(xy[0]), float(xy[1]), psi), "jittered"
    q = grid.snap_to_free(xy, GOAL_SNAP_M)
    if q is not None:
        return (float(q[0]), float(q[1]), psi), "jittered_snapped"
    xy0 = np.array([best["x"], best["y"]], float)
    if grid.is_plannable(xy0):
        return (float(xy0[0]), float(xy0[1]), math.radians(wrap_deg(best["heading_deg"]))), "unjittered"
    return None, "unresolved"


def start_cell(grid, box, tour_seed) -> tuple[float, float, float]:
    """A seeded plan-free cell centre inside box and a heading (module docstring)."""
    x0, y0, x1, y1 = box
    free = np.argwhere(grid.plan_free)
    centres = grid.cell_to_world(free)
    inside = (centres[:, 0] >= x0) & (centres[:, 0] <= x1) & (centres[:, 1] >= y0) & (centres[:, 1] <= y1)
    centres = centres[inside]
    if not len(centres):
        raise ValueError(f"no plan-free cell inside {box}")
    rng = jsnum.mulberry32(jsnum.seed_for(tour_seed, "start"))
    i = min(len(centres) - 1, int(math.floor(rng() * len(centres))))
    psi = _uniform(rng, -math.pi, math.pi)
    return float(centres[i][0]), float(centres[i][1]), psi


def goals_for_storey(world, grid, meshes, package, draw, storey, tour_seed, prof, n_targets=None) -> list[dict]:
    """The resolved goal of each target of the storey, or n_targets of them (module docstring)."""
    found = []
    for index, target in enumerate(targets(meshes, package, draw, storey)):
        views = candidate_views(world, target, storey, tour_seed)
        if not views:
            continue
        for v in views:
            v["vis_frac"] = visibility(meshes, v, target, prof["camera_height"])
        best = min(views, key=lambda v: bim_score(v, target["center"]))
        pose, source = resolve_goal(grid, best, jitter(storey, 0, index))
        if pose is None:
            continue
        found.append({"id": f"t{target['id']}", "target": target["id"], "x": pose[0], "y": pose[1], "psi": pose[2],
                      "source": source, "view": best})
    if n_targets is None:
        return found
    rng = jsnum.mulberry32(jsnum.seed_for(tour_seed, "targets"))
    order = list(range(len(found)))
    for i in range(len(order) - 1, 0, -1):
        j = min(i, int(math.floor(rng() * (i + 1))))
        order[i], order[j] = order[j], order[i]
    return [found[i] for i in order[:n_targets]]
