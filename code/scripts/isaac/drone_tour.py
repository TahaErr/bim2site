"""Drone tours (M4 Task 6): a planner on a grid of free sphere centres, minimum-snap legs through its waypoints, the
limits on a 1 ms grid, the flat outputs (attitude, body rates and specific force), the ideal gimbal, repair and the
split into flights.

Every goal is a hover point. A tour is a list of legs from goal to goal; each leg starts and ends at rest, so the drone
is at rest at every stored pose and every flight starts and ends at a goal. Yaws are radians; the gimbal's pitch is in
degrees, positive up (the gimbal's sign), and camera_rotation takes radians.

Interface:
    FreeGrid(origin (3,), step, free (nx, ny, nz) bool): node (i, j, k) lies at origin + step * (i, j, k).
    free_grid(world, bounds, radius, step=0.5) -> FreeGrid
        bounds = ((x0, y0, z0), (x1, y1, z1)); a node is free when world.sphere_free(x, y, z, radius) holds.
    plan_waypoints(grid, world, start, goal, radius) -> (waypoints, path)
        26-connected A* with the three-dimensional octile heuristic between the free nodes next to start and goal;
        every edge of the returned path is checked with world.sphere_may_move (an edge that fails is blocked and A*
        runs again), then line-of-sight pruning with world.sphere_may_move keeps the farthest visible point from each
        kept one. Both lists start with start and end with goal; a start that sees the goal gives [start, goal].
    Leg(points (M + 1, 3), seg_times (M,), coeffs (M, 8, 3), yaw_knots (2, 2)); Leg.duration.
        Segment i is p_i(s) = sum_k coeffs[i, k] s^k with s = (t - t_i) / seg_times[i]; yaw_knots holds (time, yaw)
        at the start and the end, the end yaw unwrapped.
    min_snap_leg(points, yaw0, yaw1, times) -> Leg
        The septic spline through the points with continuous derivatives up to the sixth at interior waypoints and
        velocity, acceleration and jerk zero at both ends: the minimum-snap solution for the given times. Yaw is the
        cubic from yaw0 to yaw0 + wrap(yaw1 - yaw0) with zero rate at both ends.
    position(leg, t, n=0) -> (len(t), 3); yaw(leg, t, n=0) -> (len(t),)
        the n-th time derivative at the times t (clipped to the leg).
    allocate_times(points, prof) -> list[float]
        per segment the larger of the trapezoidal rest-to-rest times of its horizontal and vertical lengths under
        the profile's speed and acceleration limits, at least 0.1 s.
    scaled(leg, factor) -> Leg: every time times factor (the coefficients in normalised time stay).
    within_limits(leg, prof) -> bool
        on a 1 ms grid (both ends included): horizontal and vertical speed and acceleration, yaw rate, and for the
        'flat' attitude the tilt and thrust_per_weight_max.
    feasible(leg, prof, pitch_change_deg=0.0) -> Leg
        scaled(leg, 1.05 ** n) for the least n with within_limits and a duration of at least |pitch_change_deg| /
        gimbal_rate_deg; ValueError after 400 factors.
    first_blocked(leg, world, radius) -> int | None; path_free(leg, world, radius) -> bool
        world.sphere_free every 0.02 m of path length (both ends included); first_blocked gives the segment of the
        first sample that fails.
    repair(leg, path, world, prof, pitch_change_deg=0.0, max_rounds=20) -> Leg
        while the leg is not free, inserts the point of the A* path halfway (by index) between the two waypoints of
        the first blocked segment (their midpoint when they are neighbours on the path), solves again and reruns
        feasible; ValueError ('a leg could not be made free in <max_rounds> rounds').
    plan_leg(grid, world, start, goal, yaw0, yaw1, prof, pitch_change_deg=0.0) -> Leg
        plan_waypoints, min_snap_leg with allocate_times, feasible and repair, with the profile's radius.
    flat_state(leg, t, prof) -> dict {p, v, a, j, R, omega_b, f_b, yaw, yaw_rate}
        'flat': differential flatness with g = prof['gravity']; 'level': R = Rz(yaw), omega_b = (0, 0, yaw_rate),
        f_b = R^T (a + g e_z).
    camera_rotation(yaw, pitch_up) -> (3, 3): the ideal gimbal Rz(yaw) Ry(-pitch_up), roll 0, radians.
    gimbal_profile(leg, pitch0, pitch1, prof) -> callable(t) -> pitch in degrees
        both pitches clipped to gimbal_deg; the pitch moves at the constant rate |pitch1 - pitch0| / duration and
        reaches pitch1 at the leg's end; ValueError when that rate exceeds gimbal_rate_deg.
    split_flights(leg_times, flight_time_s) -> list[list[int]]
        consecutive legs grouped greedily, each group lasting at most flight_time_s; one group for None; ValueError
        for a leg longer than flight_time_s.

The module reads no file and imports neither pxr nor Isaac Sim.
"""
from __future__ import annotations

import heapq
import math
from typing import NamedTuple

import numpy as np

SCALE = 1.05
SCALE_ROUNDS = 400
GRID_DT = 0.001
PATH_STEP = 0.02
MIN_SEGMENT_S = 0.1
EDGE_ROUNDS = 400
_FACT = np.array([[math.factorial(k) / math.factorial(k - n) if k >= n else 0.0 for k in range(8)]
                  for n in range(8)])
_OFFSETS = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]
_LENGTHS = [math.sqrt(dx * dx + dy * dy + dz * dz) for dx, dy, dz in _OFFSETS]
_SQ2, _SQ3 = math.sqrt(2.0), math.sqrt(3.0)


class FreeGrid(NamedTuple):
    origin: np.ndarray
    step: float
    free: np.ndarray


class Leg(NamedTuple):
    points: np.ndarray
    seg_times: np.ndarray
    coeffs: np.ndarray
    yaw_knots: np.ndarray

    @property
    def duration(self) -> float:
        return float(np.cumsum(self.seg_times)[-1])


# ------------------------------------------------------------------------------------------------------ planner

def free_grid(world, bounds, radius, step=0.5) -> FreeGrid:
    """The free nodes of a box (module docstring)."""
    lo = np.asarray(bounds[0], float).reshape(3)
    hi = np.asarray(bounds[1], float).reshape(3)
    step = float(step)
    n = np.floor((hi - lo) / step + 1e-9).astype(int) + 1
    free = np.zeros(tuple(int(v) for v in n), bool)
    for i in range(n[0]):
        x = float(lo[0] + step * i)
        for j in range(n[1]):
            y = float(lo[1] + step * j)
            for k in range(n[2]):
                free[i, j, k] = bool(world.sphere_free(x, y, float(lo[2] + step * k), radius))
    return FreeGrid(lo, step, free)


def _node(grid: FreeGrid, c) -> tuple:
    return tuple(float(grid.origin[a] + grid.step * c[a]) for a in range(3))


def _inside(grid: FreeGrid, c) -> bool:
    return all(0 <= c[a] < grid.free.shape[a] for a in range(3))


def _attach(grid: FreeGrid, world, p, radius, outward: bool):
    """The nearest free node that the sphere reaches from p in a straight line (or reaches p from)."""
    base = np.floor((np.asarray(p, float) - grid.origin) / grid.step).astype(int)
    for reach in (2, 4, 8):
        cands = []
        for dx in range(-reach, reach + 2):
            for dy in range(-reach, reach + 2):
                for dz in range(-reach, reach + 2):
                    c = (int(base[0] + dx), int(base[1] + dy), int(base[2] + dz))
                    if _inside(grid, c) and grid.free[c]:
                        cands.append((math.dist(_node(grid, c), p), c))
        for _, c in sorted(cands):
            q = _node(grid, c)
            if world.sphere_may_move(*p, *q, radius) if outward else world.sphere_may_move(*q, *p, radius):
                return c
    raise ValueError(f"no free node of the grid next to {tuple(p)}")


def _astar(grid: FreeGrid, a, b, blocked):
    step = grid.step

    def h(c):
        d = sorted((abs(c[0] - b[0]), abs(c[1] - b[1]), abs(c[2] - b[2])), reverse=True)
        return step * (_SQ3 * d[2] + _SQ2 * (d[1] - d[2]) + (d[0] - d[1]))

    heap = [(h(a), 0.0, a)]
    best = {a: 0.0}
    parent = {a: None}
    closed = set()
    while heap:
        _, g, c = heapq.heappop(heap)
        if c in closed:
            continue
        if c == b:
            out = [c]
            while parent[out[-1]] is not None:
                out.append(parent[out[-1]])
            return out[::-1]
        closed.add(c)
        for (dx, dy, dz), length in zip(_OFFSETS, _LENGTHS):
            nb = (c[0] + dx, c[1] + dy, c[2] + dz)
            if not _inside(grid, nb) or not grid.free[nb] or nb in closed:
                continue
            if (min(c, nb), max(c, nb)) in blocked:
                continue
            ng = g + step * length
            if ng < best.get(nb, math.inf):
                best[nb] = ng
                parent[nb] = c
                heapq.heappush(heap, (ng + h(nb), ng, nb))
    return None


def plan_waypoints(grid: FreeGrid, world, start, goal, radius) -> tuple[list, list]:
    """The pruned waypoints and the A* path they came from (module docstring)."""
    s = tuple(float(v) for v in start)
    g = tuple(float(v) for v in goal)
    if world.sphere_may_move(*s, *g, radius):
        return [s, g], [s, g]
    n0 = _attach(grid, world, s, radius, True)
    n1 = _attach(grid, world, g, radius, False)
    blocked, checked = set(), {}
    for _ in range(EDGE_ROUNDS):
        cells = _astar(grid, n0, n1, blocked)
        if cells is None:
            raise ValueError("no path between start and goal in the grid")
        bad = None
        for u, v in zip(cells, cells[1:]):
            key = (min(u, v), max(u, v))
            if key not in checked:
                checked[key] = bool(world.sphere_may_move(*_node(grid, u), *_node(grid, v), radius))
            if not checked[key]:
                bad = key
                break
        if bad is None:
            break
        blocked.add(bad)
    else:
        raise ValueError(f"no free path after {EDGE_ROUNDS} blocked edges")
    path = [s]
    for p in [_node(grid, c) for c in cells] + [g]:
        if p != path[-1]:
            path.append(p)
    waypoints = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = i + 1
        while j + 1 < len(path) and world.sphere_may_move(*path[i], *path[j + 1], radius):
            j += 1
        waypoints.append(path[j])
        i = j
    return waypoints, path


# -------------------------------------------------------------------------------------------------- the polynomial

def min_snap_leg(points, yaw0, yaw1, times) -> Leg:
    """The minimum-snap septic spline through the points for the given times (module docstring)."""
    pts = np.asarray(points, float).reshape(-1, 3)
    t = np.asarray(times, float).reshape(-1)
    m = len(t)
    if m < 1 or len(pts) != m + 1:
        raise ValueError(f"{len(pts)} points need {len(pts) - 1} times, got {m}")
    if not np.all(t > 0):
        raise ValueError("every segment time must be positive")
    a = np.zeros((8 * m, 8 * m))
    b = np.zeros((8 * m, 3))
    r = 0
    for i in range(m):
        a[r, 8 * i] = 1.0
        b[r] = pts[i]
        a[r + 1, 8 * i:8 * i + 8] = 1.0
        b[r + 1] = pts[i + 1]
        r += 2
    for n in (1, 2, 3):
        a[r, n] = _FACT[n, n]
        a[r + 1, 8 * (m - 1):8 * m] = _FACT[n]
        r += 2
    for i in range(m - 1):
        ratio = t[i] / t[i + 1]
        for n in range(1, 7):
            scale = 1.0 / max(1.0, ratio ** n)
            a[r, 8 * i:8 * i + 8] = _FACT[n] * scale
            a[r, 8 * (i + 1) + n] -= _FACT[n, n] * ratio ** n * scale
            r += 1
    coeffs = np.linalg.solve(a, b).reshape(m, 8, 3)
    y0 = float(yaw0)
    y1 = y0 + math.remainder(float(yaw1) - y0, 2.0 * math.pi)
    duration = float(np.cumsum(t)[-1])
    return Leg(pts.copy(), t.copy(), coeffs, np.array([[0.0, y0], [duration, y1]]))


def _locate(leg: Leg, t):
    t = np.asarray(t, float).reshape(-1)
    ends = np.cumsum(leg.seg_times)
    starts = np.concatenate([[0.0], ends[:-1]])
    i = np.clip(np.searchsorted(ends, t, side="right"), 0, len(ends) - 1)
    s = np.clip((t - starts[i]) / leg.seg_times[i], 0.0, 1.0)
    return i, s


def position(leg: Leg, t, n=0) -> np.ndarray:
    """The n-th time derivative of the position at the times t, (len(t), 3)."""
    i, s = _locate(leg, t)
    powers = np.ones((len(s), 8))
    for k in range(1, 8 - n):
        powers[:, k] = powers[:, k - 1] * s
    out = np.zeros((len(s), 3))
    for k in range(n, 8):
        out += (_FACT[n, k] * powers[:, k - n])[:, None] * leg.coeffs[i, k]
    return out / (leg.seg_times[i] ** n)[:, None]


def yaw(leg: Leg, t, n=0) -> np.ndarray:
    """The n-th time derivative of the yaw at the times t."""
    t = np.asarray(t, float).reshape(-1)
    (_, y0), (dur, y1) = leg.yaw_knots
    d = y1 - y0
    tau = np.clip(t / dur, 0.0, 1.0)
    if n == 0:
        return y0 + d * (3.0 * tau * tau - 2.0 * tau ** 3)
    if n == 1:
        return d * (6.0 * tau - 6.0 * tau * tau) / dur
    if n == 2:
        return d * (6.0 - 12.0 * tau) / dur ** 2
    if n == 3:
        return np.full_like(tau, -12.0 * d / dur ** 3)
    return np.zeros_like(tau)


def _trapezoid(length, v_max, a_max) -> float:
    if length <= 0.0:
        return 0.0
    if length >= v_max * v_max / a_max:
        return length / v_max + v_max / a_max
    return 2.0 * math.sqrt(length / a_max)


def allocate_times(points, prof) -> list[float]:
    """Trapezoidal rest-to-rest times per segment (module docstring)."""
    pts = np.asarray(points, float).reshape(-1, 3)
    out = []
    for p, q in zip(pts[:-1], pts[1:]):
        d = q - p
        th = _trapezoid(math.hypot(d[0], d[1]), prof["v_h"], prof["a_h"])
        tv = _trapezoid(abs(d[2]), prof["v_v"], prof["a_v"])
        out.append(max(th, tv, MIN_SEGMENT_S))
    return out


def scaled(leg: Leg, factor: float) -> Leg:
    """The leg with every time multiplied by factor."""
    t = leg.seg_times * float(factor)
    knots = leg.yaw_knots.copy()
    knots[1, 0] = float(np.cumsum(t)[-1])
    return Leg(leg.points, t, leg.coeffs, knots)


def within_limits(leg: Leg, prof) -> bool:
    """The profile's limits on a 1 ms grid (module docstring)."""
    t = np.append(np.arange(0.0, leg.duration, GRID_DT), leg.duration)
    v = position(leg, t, 1)
    a = position(leg, t, 2)
    if np.hypot(v[:, 0], v[:, 1]).max() > prof["v_h"] or np.abs(v[:, 2]).max() > prof["v_v"]:
        return False
    if np.hypot(a[:, 0], a[:, 1]).max() > prof["a_h"] or np.abs(a[:, 2]).max() > prof["a_v"]:
        return False
    if np.abs(yaw(leg, t, 1)).max() > math.radians(prof["yaw_rate_deg"]):
        return False
    if prof["attitude"] == "flat":
        g = float(prof["gravity"])
        f = np.linalg.norm(a + np.array([0.0, 0.0, g]), axis=1)
        tilt = np.degrees(np.arccos(np.clip((a[:, 2] + g) / f, -1.0, 1.0)))
        if tilt.max() > prof["tilt_max_deg"] or (f / g).max() > prof["thrust_per_weight_max"]:
            return False
    return True


def feasible(leg: Leg, prof, pitch_change_deg=0.0) -> Leg:
    """The leg slowed by the least power of 1.05 that meets the limits and the gimbal's turn (module docstring)."""
    need = abs(float(pitch_change_deg)) / float(prof["gimbal_rate_deg"])
    for n in range(SCALE_ROUNDS + 1):
        cur = leg if n == 0 else scaled(leg, SCALE ** n)
        if cur.duration >= need and within_limits(cur, prof):
            return cur
    raise ValueError(f"the limits do not hold after {SCALE_ROUNDS} factors of {SCALE}")


# ----------------------------------------------------------------------------------------------- free path, repair

def _path_samples(leg: Leg):
    t = np.append(np.arange(0.0, leg.duration, GRID_DT), leg.duration)
    p = position(leg, t)
    step = np.linalg.norm(np.diff(p, axis=0), axis=1)
    keep = np.concatenate([[True], step > 0.0])
    s = np.concatenate([[0.0], np.cumsum(step)])[keep]
    p, t = p[keep], t[keep]
    if len(s) == 1:
        return p, t
    q = np.append(np.arange(0.0, s[-1], PATH_STEP), s[-1])
    pts = np.column_stack([np.interp(q, s, p[:, k]) for k in range(3)])
    return pts, np.interp(q, s, t)


def first_blocked(leg: Leg, world, radius):
    """The segment of the first sample along the path where the sphere is not free, or None."""
    pts, times = _path_samples(leg)
    for p, t in zip(pts, times):
        if not world.sphere_free(float(p[0]), float(p[1]), float(p[2]), radius):
            return int(_locate(leg, [t])[0][0])
    return None


def path_free(leg: Leg, world, radius) -> bool:
    """world.sphere_free every 0.02 m of path length."""
    return first_blocked(leg, world, radius) is None


def repair(leg: Leg, path, world, prof, pitch_change_deg=0.0, max_rounds=20) -> Leg:
    """Waypoints from the A* path until the leg is free (module docstring)."""
    radius = float(prof["radius"])
    path = [tuple(float(v) for v in p) for p in path]
    y0, y1 = float(leg.yaw_knots[0, 1]), float(leg.yaw_knots[1, 1])
    rounds = 0
    while True:
        seg = first_blocked(leg, world, radius)
        if seg is None:
            return leg
        if rounds >= max_rounds:
            raise ValueError(f"a leg could not be made free in {max_rounds} rounds")
        rounds += 1
        pts = [tuple(float(v) for v in p) for p in leg.points]
        index = {p: k for k, p in enumerate(path)}
        a, b = pts[seg], pts[seg + 1]
        if a not in index or b not in index:
            raise ValueError("a waypoint of the leg is not on the A* path")
        ia, ib = index[a], index[b]
        if ib - ia >= 2:
            mid = path[(ia + ib) // 2]
        else:
            mid = tuple(float(v) for v in (np.asarray(a) + np.asarray(b)) / 2.0)
            path.insert(ia + 1, mid)
        pts.insert(seg + 1, mid)
        leg = feasible(min_snap_leg(pts, y0, y1, allocate_times(pts, prof)), prof, pitch_change_deg)


def plan_leg(grid: FreeGrid, world, start, goal, yaw0, yaw1, prof, pitch_change_deg=0.0) -> Leg:
    """plan_waypoints, min_snap_leg, feasible and repair with the profile's radius."""
    radius = float(prof["radius"])
    waypoints, path = plan_waypoints(grid, world, start, goal, radius)
    leg = feasible(min_snap_leg(waypoints, yaw0, yaw1, allocate_times(waypoints, prof)), prof, pitch_change_deg)
    return repair(leg, path, world, prof, pitch_change_deg)


# ------------------------------------------------------------------------------------------------- flat outputs

def _rz(psi: float) -> np.ndarray:
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def flat_state(leg: Leg, t: float, prof) -> dict:
    """Position, its derivatives, attitude, body rates and specific force at t (module docstring)."""
    tt = [float(t)]
    p, v, a, j = (position(leg, tt, n)[0] for n in range(4))
    psi = float(yaw(leg, tt)[0])
    psi_d = float(yaw(leg, tt, 1)[0])
    g = float(prof["gravity"])
    acc = a + np.array([0.0, 0.0, g])
    if prof["attitude"] == "level":
        r = _rz(psi)
        omega = np.array([0.0, 0.0, psi_d])
        f_b = r.T @ acc
    else:
        f = float(np.linalg.norm(acc))
        zb = acc / f
        xc = np.array([math.cos(psi), math.sin(psi), 0.0])
        yc = np.array([-math.sin(psi), math.cos(psi), 0.0])
        yb = np.cross(zb, xc)
        yb = yb / np.linalg.norm(yb)
        xb = np.cross(yb, zb)
        r = np.column_stack([xb, yb, zb])
        h = (j - float(zb @ j) * zb) / f
        pr = -float(h @ yb)
        qr = float(h @ xb)
        rr = (psi_d * float(yc @ yb) + pr * float(xc @ zb)) / float(xc @ xb)
        omega = np.array([pr, qr, rr])
        f_b = np.array([0.0, 0.0, f])
    return {"p": p, "v": v, "a": a, "j": j, "R": r, "omega_b": omega, "f_b": f_b, "yaw": psi, "yaw_rate": psi_d}


def camera_rotation(yaw_: float, pitch_up: float) -> np.ndarray:
    """The ideal gimbal's camera rotation Rz(yaw) Ry(-pitch_up), radians, roll 0 whatever the body's tilt."""
    c, s = math.cos(pitch_up), math.sin(pitch_up)
    ry = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    return _rz(float(yaw_)) @ ry


def gimbal_profile(leg: Leg, pitch0, pitch1, prof):
    """The camera's pitch in degrees along the leg (module docstring)."""
    lo, hi = prof["gimbal_deg"]
    p0 = min(max(float(pitch0), lo), hi)
    p1 = min(max(float(pitch1), lo), hi)
    dur = leg.duration
    delta = p1 - p0
    if abs(delta) > float(prof["gimbal_rate_deg"]) * dur + 1e-9:
        raise ValueError(f"the gimbal cannot turn {abs(delta):.3f} deg in {dur:.3f} s")

    def pitch(t):
        tau = min(max(float(t) / dur, 0.0), 1.0) if dur > 0 else 1.0
        return p1 if tau >= 1.0 else p0 + delta * tau

    return pitch


def split_flights(leg_times, flight_time_s) -> list[list[int]]:
    """Consecutive legs grouped into flights of at most flight_time_s (module docstring)."""
    times = [float(x) for x in leg_times]
    if flight_time_s is None:
        return [list(range(len(times)))]
    limit = float(flight_time_s)
    groups, cur, total = [], [], 0.0
    for i, x in enumerate(times):
        if x > limit:
            raise ValueError(f"leg {i} lasts {x:.1f} s, longer than a flight of {limit:.1f} s")
        if cur and total + x > limit:
            groups.append(cur)
            cur, total = [], 0.0
        cur.append(i)
        total += x
    if cur:
        groups.append(cur)
    return groups
