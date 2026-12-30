"""M4 Task 6: drone tours (drone_tour.py): the planner on a grid of free sphere centres, minimum-snap legs through the
waypoints, the limits on a 1 ms grid, the flat outputs, the gimbal, repair and the split into flights."""
import math

import numpy as np
import pytest

import collision as C
import drone_tour as D
import profiles
from conftest import NEEDS_SCENE
from test_collision import DEFAULT_DRAW, PACKAGE

DEV = profiles.profile("drone", "device")
BRO = profiles.profile("drone", "browser")
PTS = [(0.0, 0.0, 1.5), (3.0, 1.0, 2.0), (5.0, 4.0, 1.5), (2.0, 6.0, 2.5)]


def leg_of(points=PTS, yaw0=0.0, yaw1=1.0, prof=DEV, pitch=0.0):
    return D.feasible(D.min_snap_leg(points, yaw0, yaw1, D.allocate_times(points, prof)), prof, pitch)


def grid_1ms(leg):
    return np.append(np.arange(0.0, leg.duration, 0.001), leg.duration)


def piece(leg, i, s, n):
    """The n-th time derivative of segment i at normalised time s, from the coefficients alone."""
    c = leg.coeffs[i]
    out = np.zeros(3)
    for k in range(n, 8):
        out += math.factorial(k) / math.factorial(k - n) * c[k] * s ** (k - n)
    return out / leg.seg_times[i] ** n


class BoxWorld:
    """A stand-in world with one axis-aligned box obstacle, for the planner's unit tests."""

    def __init__(self, lo, hi):
        self.lo, self.hi = np.array(lo, float), np.array(hi, float)

    def _dist(self, x, y, z):
        p = np.array([x, y, z], float)
        return float(np.linalg.norm(np.maximum(np.maximum(self.lo - p, p - self.hi), 0.0)))

    def sphere_free(self, x, y, z, r):
        return self._dist(x, y, z) > r

    def sphere_may_move(self, x0, y0, z0, x1, y1, z1, r):
        a, b = np.array([x0, y0, z0], float), np.array([x1, y1, z1], float)
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / 0.02)))
        return all(self.sphere_free(*(a + (b - a) * k / n), r) for k in range(n + 1))


def test_min_snap_interpolates_and_rests():
    times = [2.0, 3.0, 2.5]
    leg = D.min_snap_leg(PTS, 0.0, 1.0, times)
    assert leg.coeffs.shape == (3, 8, 3) and leg.coeffs.dtype == np.float64
    starts = np.concatenate([[0.0], np.cumsum(times)])
    assert leg.duration == starts[-1]
    got = D.position(leg, starts)
    assert np.abs(got - np.array(PTS)).max() <= 1e-9
    for n in (1, 2, 3):
        assert np.abs(D.position(leg, [0.0, leg.duration], n)).max() <= 1e-9
    for k in range(1, len(times)):
        for n in range(0, 7):
            left, right = piece(leg, k - 1, 1.0, n), piece(leg, k, 0.0, n)
            assert np.abs(left - right).max() <= 1e-7 * (1.0 + np.abs(left).max()), (k, n)


def snap_integral(coeffs, times):
    nodes, weights = np.polynomial.legendre.leggauss(8)
    s = 0.5 * (nodes + 1.0)
    total = 0.0
    for c, t in zip(coeffs, times):
        d4 = sum(k * (k - 1) * (k - 2) * (k - 3) * np.outer(s ** (k - 4), c[k]) for k in range(4, 8))
        total += 0.5 * float(np.sum(weights[:, None] * d4 * d4)) / t ** 7
    return total


def test_min_snap_is_minimal():
    times = [2.0, 3.0, 2.5]
    leg = D.min_snap_leg(PTS, 0.0, 1.0, times)
    m = len(times)
    rows = []                                    # constraints a perturbation must keep (one coordinate)

    def row(i, s, n, sign=1.0, t_scale=1.0):
        r = np.zeros(8 * m)
        for k in range(n, 8):
            r[8 * i + k] += sign * math.factorial(k) / math.factorial(k - n) * s ** (k - n) / t_scale ** n
        return r

    for i in range(m):
        rows += [row(i, 0.0, 0), row(i, 1.0, 0)]
    for n in (1, 2, 3):
        rows += [row(0, 0.0, n), row(m - 1, 1.0, n)]
    for i in range(1, m):
        for n in (1, 2, 3):
            rows.append(row(i - 1, 1.0, n, 1.0, times[i - 1]) - row(i, 0.0, n, 1.0, times[i]))
    a = np.array(rows)
    null = np.linalg.svd(a)[2][len(rows):]
    assert len(null) > 0
    base = snap_integral(leg.coeffs, times)
    rng = np.random.default_rng(3)
    for _ in range(5):
        delta = (null.T @ rng.normal(size=len(null))).reshape(m, 8)[:, :, None] * rng.normal(size=3)[None, None, :]
        bumped = snap_integral(leg.coeffs + 1e-3 * delta, times)
        assert bumped > base


def test_yaw_takes_the_short_way():
    leg = leg_of(yaw0=math.radians(170.0), yaw1=math.radians(-170.0))
    t = grid_1ms(leg)
    yaw = D.yaw(leg, t)
    assert abs((yaw[-1] - yaw[0]) - math.radians(20.0)) <= 1e-12
    assert np.abs(yaw - yaw[0]).max() <= math.radians(20.0) + 1e-12
    assert abs(D.yaw(leg, [0.0], 1)[0]) <= 1e-12 and abs(D.yaw(leg, [leg.duration], 1)[0]) <= 1e-12


def limits_hold(leg, prof):
    t = grid_1ms(leg)
    v, a = D.position(leg, t, 1), D.position(leg, t, 2)
    ok = (np.hypot(v[:, 0], v[:, 1]).max() <= prof["v_h"] + 1e-9 and np.abs(v[:, 2]).max() <= prof["v_v"] + 1e-9
          and np.hypot(a[:, 0], a[:, 1]).max() <= prof["a_h"] + 1e-9 and np.abs(a[:, 2]).max() <= prof["a_v"] + 1e-9
          and np.abs(D.yaw(leg, t, 1)).max() <= math.radians(prof["yaw_rate_deg"]) + 1e-9)
    if prof["attitude"] == "flat":
        g = prof["gravity"]
        f = np.linalg.norm(a + np.array([0.0, 0.0, g]), axis=1)
        tilt = np.degrees(np.arccos(np.clip((a[:, 2] + g) / f, -1.0, 1.0)))
        ok = ok and tilt.max() <= prof["tilt_max_deg"] + 1e-9 and (f / g).max() <= prof["thrust_per_weight_max"] + 1e-12
    return ok


def test_limits_hold_everywhere():
    for prof in (BRO, DEV):
        raw = D.min_snap_leg(PTS, 0.0, 2.5, D.allocate_times(PTS, prof))
        leg = D.feasible(raw, prof, 0.0)
        assert limits_hold(leg, prof)
        ratio = leg.seg_times / raw.seg_times
        assert np.allclose(ratio, ratio[0], rtol=0, atol=1e-12)
        n = round(math.log(ratio[0]) / math.log(1.05))
        assert abs(ratio[0] - 1.05 ** n) <= 1e-12 * ratio[0]
        if n > 0:                                # the smallest scale that holds
            assert not limits_hold(D.scaled(raw, 1.05 ** (n - 1)), prof)
        np.testing.assert_array_equal(leg.coeffs, raw.coeffs)
    short = [(0.0, 0.0, 2.0), (0.3, 0.0, 2.0)]
    leg = leg_of(short, pitch=120.0)
    assert leg.duration >= 120.0 / DEV["gimbal_rate_deg"]


def test_gimbal_reaches_goal_pitch():
    leg = leg_of(pitch=50.0)
    g = D.gimbal_profile(leg, -30.0, 20.0, DEV)
    t = grid_1ms(leg)
    p = np.array([g(x) for x in t])
    assert p[0] == -30.0 and p[-1] == 20.0
    assert np.abs(np.diff(p) / np.diff(t)).max() <= DEV["gimbal_rate_deg"] + 1e-9
    lo, hi = DEV["gimbal_deg"]
    clamped = D.gimbal_profile(leg_of(pitch=120.0), -120.0, 50.0, DEV)
    assert clamped(0.0) == lo and clamped(leg_of(pitch=120.0).duration) == hi
    with pytest.raises(ValueError):
        D.gimbal_profile(leg_of([(0.0, 0.0, 2.0), (0.3, 0.0, 2.0)]), -90.0, 30.0, DEV)


def rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_flat_attitude_signs():
    st = D.flat_state(leg_of(yaw0=0.7, yaw1=0.7), 0.0, DEV)
    assert np.abs(st["R"] - rz(0.7)).max() <= 1e-12
    leg = leg_of([(0.0, 0.0, 2.0), (6.0, 0.0, 2.0)], yaw0=0.0, yaw1=0.0)
    t = 0.2 * leg.duration
    st = D.flat_state(leg, t, DEV)
    assert st["a"][0] > 0.1 and st["R"][0, 2] > 0.0              # z_b leans towards +x
    g = np.array([0.0, 0.0, DEV["gravity"]])
    assert abs(np.linalg.norm(st["f_b"]) - np.linalg.norm(st["a"] + g)) <= 1e-12
    assert st["f_b"][0] == 0.0 and st["f_b"][1] == 0.0
    assert np.abs(st["R"].T @ st["R"] - np.eye(3)).max() <= 1e-12 and abs(np.linalg.det(st["R"]) - 1.0) <= 1e-12


def log_so3(r):
    c = min(1.0, max(-1.0, (np.trace(r) - 1.0) / 2.0))
    th = math.acos(c)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / 2.0
    return w if th < 1e-12 else w * th / math.sin(th)


def test_body_rates_match_finite_differences():
    leg = leg_of(yaw0=0.0, yaw1=2.0)
    h = 1e-5
    for frac in (0.1, 0.25, 0.4, 0.55, 0.7, 0.9):
        t = frac * leg.duration
        st = D.flat_state(leg, t, DEV)
        ra, rb = D.flat_state(leg, t - h, DEV)["R"], D.flat_state(leg, t + h, DEV)["R"]
        assert np.abs(st["omega_b"] - log_so3(ra.T @ rb) / (2 * h)).max() <= 1e-6, frac


def test_gimbal_holds_level():
    leg = leg_of(yaw0=0.3, yaw1=1.9)
    for frac in (0.1, 0.3, 0.5, 0.8):
        t = frac * leg.duration
        st = D.flat_state(leg, t, DEV)
        assert abs(st["R"][2, 2]) < 1.0                          # the body tilts here
        for pitch in (-80.0, -20.0, 0.0, 25.0):
            cam = D.camera_rotation(st["yaw"], math.radians(pitch))
            fwd, left = cam[:, 0], cam[:, 1]
            assert abs(math.degrees(math.asin(fwd[2])) - pitch) <= 1e-9
            assert abs(left[2]) <= 1e-12                         # no roll
            assert abs(math.atan2(fwd[1], fwd[0]) - math.atan2(math.sin(st["yaw"]), math.cos(st["yaw"]))) <= 1e-9


def test_browser_profile_level():
    leg = leg_of(prof=BRO, yaw0=0.2, yaw1=1.4)
    g = np.array([0.0, 0.0, 9.81])
    for frac in (0.0, 0.3, 0.6, 1.0):
        t = frac * leg.duration
        st = D.flat_state(leg, t, BRO)
        r = rz(st["yaw"])
        assert np.abs(st["R"] - r).max() <= 1e-12
        assert np.abs(st["omega_b"] - np.array([0.0, 0.0, D.yaw(leg, [t], 1)[0]])).max() <= 1e-12
        assert np.abs(st["f_b"] - r.T @ (st["a"] + g)).max() <= 1e-12


def test_flights_split():
    assert D.split_flights([100.0, 200.0, 300.0, 100.0], 550.0) == [[0, 1], [2, 3]]
    assert D.split_flights([100.0, 200.0, 300.0, 100.0], None) == [[0, 1, 2, 3]]
    assert D.split_flights([550.0, 550.0], 550.0) == [[0], [1]]
    with pytest.raises(ValueError):
        D.split_flights([100.0, 600.0], 550.0)


def l_case():
    """An L-shaped A* path around a box that fills the inside of the L, and the crafted leg that cuts the corner."""
    world = BoxWorld((-1.0, 0.8, 0.0), (3.2, 6.0, 4.0))
    s, c, e = (0.0, 0.0, 1.5), (4.0, 0.0, 1.5), (4.0, 4.0, 1.5)
    path = [(0.25 * k, 0.0, 1.5) for k in range(16)] + [(4.0, 0.25 * k, 1.5) for k in range(17)]
    assert path[0] == s and path[16] == c and path[-1] == e
    return world, path, s, e


def test_repair_bends_back():
    world, path, s, e = l_case()
    leg = D.feasible(D.min_snap_leg([s, e], 0.0, 0.0, D.allocate_times([s, e], DEV)), DEV, 0.0)
    assert not D.path_free(leg, world, DEV["radius"])
    fixed = D.repair(leg, path, world, DEV, 0.0)
    assert D.path_free(fixed, world, DEV["radius"]) and len(fixed.points) > 2
    assert {tuple(p) for p in fixed.points} <= set(path)
    assert limits_hold(fixed, DEV)
    with pytest.raises(ValueError, match="could not be made free in 0 rounds"):
        D.repair(leg, path, world, DEV, 0.0, max_rounds=0)


def test_planner_on_a_box():
    world, _, s, e = l_case()
    grid = D.free_grid(world, ((-2.0, -2.0, 0.5), (6.0, 8.0, 2.5)), DEV["radius"], 0.5)
    assert grid.free.dtype == bool and grid.free.shape == (17, 21, 5)
    waypoints, path = D.plan_waypoints(grid, world, s, e, DEV["radius"])
    assert waypoints[0] == s and waypoints[-1] == e and path[0] == s and path[-1] == e
    assert set(waypoints) <= set(path) and len(waypoints) >= 3
    for a, b in zip(path, path[1:]):
        assert world.sphere_may_move(*a, *b, DEV["radius"])
    for a, b in zip(waypoints, waypoints[1:]):
        assert world.sphere_may_move(*a, *b, DEV["radius"])
    leg = D.plan_leg(grid, world, s, e, 0.0, 1.0, DEV, 0.0)
    assert D.path_free(leg, world, DEV["radius"]) and limits_hold(leg, DEV)


def corner_case():
    """Two free points 3 m before and after the first obstacle met along a line through storey 1 (z = 1.8 m), with a
    box around them: the straight path is blocked, so the planner has to bend around the obstacle."""
    world = C.build_world(PACKAGE, DEFAULT_DRAW, "device")
    r, z = DEV["radius"], 1.8
    for y in np.arange(4.0, 60.0, 4.0):
        xs = np.arange(-4.0, 70.0, 0.5)
        free = [world.sphere_free(float(x), float(y), z, BRO["radius"]) for x in xs]
        if False not in free:
            continue
        k0 = free.index(False)
        k1 = k0 + free[k0:].index(True) if True in free[k0:] else None
        if k1 is None or k0 < 6 or k1 + 6 >= len(xs):
            continue
        start, goal = (float(xs[k0 - 6]), float(y), z), (float(xs[k1 + 6]), float(y), z)
        ends_free = world.sphere_free(*start, BRO["radius"]) and world.sphere_free(*goal, BRO["radius"])
        if ends_free and not world.sphere_may_move(*start, *goal, r):
            bounds = ((start[0] - 4.0, y - 4.0, z - 1.0), (goal[0] + 4.0, y + 4.0, z + 1.0))
            return start, goal, bounds
    raise AssertionError("no blocked line found")


@NEEDS_SCENE
def test_drone_path_stays_free():
    start, goal, bounds = corner_case()
    for kind in ("browser", "device"):
        prof = profiles.profile("drone", kind)
        world = C.build_world(PACKAGE, DEFAULT_DRAW, kind)
        assert world.sphere_free(*start, prof["radius"]) and world.sphere_free(*goal, prof["radius"])
        grid = D.free_grid(world, bounds, prof["radius"])
        leg = D.plan_leg(grid, world, start, goal, 0.0, -1.0, prof, 30.0)
        assert tuple(leg.points[0]) == start and tuple(leg.points[-1]) == goal and len(leg.points) >= 3
        assert not world.sphere_may_move(*start, *goal, prof["radius"])
        assert D.path_free(leg, world, prof["radius"]) and limits_hold(leg, prof)


@NEEDS_SCENE
def test_tour_repeats():
    start, goal, bounds = corner_case()
    world = C.build_world(PACKAGE, DEFAULT_DRAW, "device")
    legs = [D.plan_leg(D.free_grid(world, bounds, DEV["radius"]), world, start, goal, 0.0, -1.0, DEV, 30.0)
            for _ in range(2)]
    for name in ("points", "seg_times", "coeffs", "yaw_knots"):
        np.testing.assert_array_equal(getattr(legs[0], name), getattr(legs[1], name))
