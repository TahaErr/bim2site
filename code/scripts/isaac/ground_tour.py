"""The robot's tours: robot.py's tracker with a profile's limits, the device profile's ramped step, the pose at any time
and the wheel speeds (M4 Task 5).

run_ground_tour is robot.py's run_tour and _drive_leg (scripts/cmp728/robot.py, frozen, loaded through frozen.load)
with the profile's limits and lookahead in place of the module constants and the plant of the profile's step: 'hold'
holds each 0.05 s command and integrates the arc exactly, as robot.py does, so that the browser profile gives
robot.run_tour's arrays bit for bit; 'ramp' (the device profile) changes v and omega at constant accelerations within
each step, from the previous command to the new one, so that the acceleration stays bounded and the IMU sees every
change of speed. The tracker sets the commands every 0.05 s in both. The grid is robot.OccupancyGrid, whose methods
(snap_to_free, dijkstra, astar, path_cells, shortcut, clearance, obstacle_distance) and robot.plan_order and wrap are
used as they are.

Interface:
    run_ground_tour(grid, start: tuple, goals: list, seed: int, prof: dict) -> dict
        robot.run_tour's result (params, seed, start_raw, start, start_snap_m, start_plan_xy, start_collision, order,
        goals, trajectory, totals, script_sha256: robot.py's, whose tracker this is) and 'commands', float64 (S, 2): v
        and omega of each step. The trajectory's row 0 is the start at rest; row k is the pose at t = k * dt.
    ramp_pose(x, y, psi, v0, w0, v1, w1, dt) -> tuple[float, float, float]
        the pose after dt at constant accelerations (v1 - v0) / dt and (w1 - w0) / dt: the heading exact (not wrapped),
        x and y by composite Simpson over 32 sub-intervals.
    step_starts(commands, start: tuple, prof: dict) -> numpy.ndarray
        (S + 1, 3): the pose at the start of every step and at the end, x, y and the wrapped heading, as the tour
        integrates it.
    pose_at(commands, start: tuple, t: float, prof: dict, starts=None) -> dict
        {x, y, psi, v, w, a, alpha} at time t, exact for 'hold' and 'ramp' (starts: step_starts' result, to save the
        integration). A time within 1e-9 s of a boundary i * dt with 0 <= i < S is evaluated at the start of step i,
        with tau = 0, the pose that ends step i - 1 and the step's starting speeds (in 'ramp' the previous step's
        command, in 'hold' the step's own); a time within 1e-9 s of S * dt gives the end of the last step; any other
        time lies in step floor(t / dt) (kept within the steps) with tau = t - i * dt clipped to [0, dt]. a and alpha
        are the step's rates (v_i - v_{i-1}) / dt and (w_i - w_{i-1}) / dt in both plants. psi is wrapped to
        [-pi, pi).
    wheel_speeds(v, w, prof) -> tuple: ((v - w b / 2) / r, (v + w b / 2) / r) in rad/s, left then right, b the wheel
        separation times its multiplier (Clearpath's effective track); wheel_limit(prof) -> float: (v + w b / 2) / r
        from the controller's v and w. Both raise ValueError for a profile without wheel geometry (the browser's).

The module reads and writes no file (robot.py reads its own source when it is loaded); it imports numpy, frozen and
the standard library, and neither pxr nor Isaac Sim.
"""
from __future__ import annotations

import math

import numpy as np

import frozen

_ROBOT = None
SIMPSON_N = 32                                   # sub-intervals of ramp_pose's composite Simpson
BOUNDARY_EPS = 1e-9                              # s: a time this near a step boundary is that boundary


def robot():
    """The frozen robot.py, loaded once through frozen.load."""
    global _ROBOT
    if _ROBOT is None:
        _ROBOT = frozen.load("robot")
    return _ROBOT


class _Limits:
    """The profile's values that replace robot.py's module constants (the others stay robot.py's)."""

    def __init__(self, prof: dict):
        rb = robot()
        self.v_max = float(prof["v_max"])
        self.w_max = float(prof["w_max"])
        self.a_max = float(prof["a_max"])
        self.alpha_max = float(prof["alpha_max"])
        self.dt = float(prof["dt"])
        self.lookahead = float(prof["lookahead"])
        self.a_eff = 0.8 * self.a_max            # robot.py A_EFF = 0.8 * A_MAX
        self.al_eff = 0.8 * self.alpha_max       # robot.py AL_EFF = 0.8 * ALPHA_MAX
        self.step = prof["step"]
        if self.step not in ("hold", "ramp"):
            raise ValueError(f"the profile's step is 'hold' or 'ramp', not {self.step!r}")
        self.rb = rb


def _step_unicycle(x, y, psi, v, w, dt):
    """robot.py step_unicycle with dt given."""
    if abs(w) < 1e-9:
        return x + v * math.cos(psi) * dt, y + v * math.sin(psi) * dt, psi + w * dt
    p1 = psi + w * dt
    return x + v / w * (math.sin(p1) - math.sin(psi)), y - v / w * (math.cos(p1) - math.cos(psi)), p1


def ramp_pose(x, y, psi, v0, w0, v1, w1, dt) -> tuple[float, float, float]:
    """The pose after dt at constant accelerations from (v0, w0) to (v1, w1) (module docstring)."""
    a = (v1 - v0) / dt
    al = (w1 - w0) / dt
    h = dt / SIMPSON_N

    def fx(tau):
        p = psi + w0 * tau + 0.5 * al * tau * tau
        v = v0 + a * tau
        return v * math.cos(p), v * math.sin(p)

    sx, sy = fx(0.0)
    ex, ey = fx(dt)
    sx += ex
    sy += ey
    for j in range(1, SIMPSON_N):
        cx, cy = fx(j * h)
        f = 4.0 if j % 2 else 2.0
        sx += f * cx
        sy += f * cy
    return x + sx * h / 3.0, y + sy * h / 3.0, psi + w0 * dt + 0.5 * al * dt * dt


def _ramp_partial(x, y, psi, v0, w0, v1, w1, dt, tau):
    """The pose tau into a ramped step of length dt (the same integral over [0, tau])."""
    if tau <= 0:
        return x, y, psi
    a = (v1 - v0) / dt
    al = (w1 - w0) / dt
    h = tau / SIMPSON_N

    def fx(s):
        p = psi + w0 * s + 0.5 * al * s * s
        v = v0 + a * s
        return v * math.cos(p), v * math.sin(p)

    sx, sy = fx(0.0)
    ex, ey = fx(tau)
    sx += ex
    sy += ey
    for j in range(1, SIMPSON_N):
        cx, cy = fx(j * h)
        f = 4.0 if j % 2 else 2.0
        sx += f * cx
        sy += f * cy
    return x + sx * h / 3.0, y + sy * h / 3.0, psi + w0 * tau + 0.5 * al * tau * tau


class _Path:
    """robot.py _Path with the profile's v_max."""

    def __init__(self, W, lim: _Limits):
        rb = lim.rb
        self.W = np.asarray(W, float)
        seg = np.diff(self.W, axis=0)
        self.seglen = np.hypot(*seg.T)
        self.S = np.r_[0.0, np.cumsum(self.seglen)]
        self.length = float(self.S[-1])
        m = len(self.W)
        self.turn = np.zeros(m)
        for k in range(1, m - 1):
            a1 = math.atan2(seg[k - 1, 1], seg[k - 1, 0])
            a2 = math.atan2(seg[k, 1], seg[k, 0])
            self.turn[k] = abs(rb.wrap(a2 - a1))
        self.corner = self.turn > math.radians(rb.LOOKPAST_DEG)
        self.corner[-1] = True
        frac = np.clip(1.0 - np.degrees(self.turn) / rb.CORNER_STOP_DEG, 0.0, 1.0)
        self.vc = np.where(np.degrees(self.turn) > rb.CORNER_STOP_DEG, 0.0, lim.v_max * frac)
        self.vc[-1] = 0.0
        self.corner_idx = np.nonzero(self.corner)[0]

    def point_at(self, s):
        s = min(max(s, 0.0), self.length)
        k = int(np.searchsorted(self.S, s, side="right")) - 1
        k = min(max(k, 0), len(self.seglen) - 1)
        if self.seglen[k] <= 0:
            return self.W[k + 1].copy()
        t = (s - self.S[k]) / self.seglen[k]
        return self.W[k] + t * (self.W[k + 1] - self.W[k])


def _limit_commands(lim: _Limits, v_des, w_des, v_prev, w_prev):
    v = min(max(v_des, v_prev - lim.a_max * lim.dt), v_prev + lim.a_max * lim.dt)
    v = min(max(v, 0.0), lim.v_max)
    w = min(max(w_des, w_prev - lim.alpha_max * lim.dt), w_prev + lim.alpha_max * lim.dt)
    w = min(max(w, -lim.w_max), lim.w_max)
    return v, w


def _turn_rate(lim: _Limits, e):
    a = abs(e)
    return math.copysign(min(lim.w_max, math.sqrt(2 * lim.al_eff * a), lim.rb.KP_TURN * a), e)


def _drive_leg(lim: _Limits, grid, st, W, goal_xy, goal_psi, t_limit, log):
    """robot.py _drive_leg with the profile's limits and plant (module docstring)."""
    rb = lim.rb
    path = _Path(W, lim)
    k = 1
    phase = "track" if path.length > 0 and math.hypot(goal_xy[0] - st["x"], goal_xy[1] - st["y"]) > rb.ARRIVE_R \
        else "turn"
    rotating = False
    t0 = st["t"]
    n_coll = 0
    min_clear = math.inf
    m = len(path.W)
    while True:
        x, y, psi = st["x"], st["y"], st["psi"]
        p = np.array([x, y])
        d_goal = math.hypot(goal_xy[0] - x, goal_xy[1] - y)
        if phase == "turn" and d_goal > 0.8 * rb.CAPTURE_POS and abs(st["v"]) < 1e-12:
            path, k, phase, rotating = _Path(np.array([p, goal_xy]), lim), 1, "track", False
            m = len(path.W)
        if phase == "track":
            while True:
                a, b = path.W[k - 1], path.W[k]
                ab = b - a
                L2 = float(ab @ ab)
                tt = 1.0 if L2 == 0 else min(max(float((p - a) @ ab) / L2, 0.0), 1.0)
                s_proj = path.S[k - 1] + tt * path.seglen[k - 1]
                if k < m - 1 and (tt >= 1.0 or (path.corner[k] and math.hypot(*(p - b)) <= rb.SWITCH_R)):
                    k += 1
                    continue
                break
            if d_goal <= rb.ARRIVE_R:
                phase = "turn"
        if phase == "track":
            nxt = path.corner_idx[path.corner_idx >= k]
            kc = int(nxt[0])
            s_t = min(s_proj + lim.lookahead, path.S[kc])
            target = path.point_at(s_t)
            if kc == m - 1 and np.hypot(*(target - p)) < 1e-6:
                target = np.asarray(goal_xy, float)
            ld = float(np.hypot(*(target - p)))
            alpha = rb.wrap(math.atan2(target[1] - y, target[0] - x) - psi) if ld > 1e-9 else 0.0
            if abs(alpha) > math.radians(rb.ROT_ENTER_DEG) or (st["v"] <= rb.V_MIN + 1e-9
                                                                and abs(alpha) > math.radians(rb.ROT_EXIT_DEG)):
                rotating = True
            elif abs(alpha) < math.radians(rb.ROT_EXIT_DEG):
                rotating = False
            if rotating:
                v_des, w_des = 0.0, _turn_rate(lim, alpha)
                v, w = _limit_commands(lim, v_des, w_des, st["v"], st["w"])
            else:
                s_c = path.S[nxt] - s_proj
                s_c[-1] = max(s_c[-1], d_goal)
                off = np.where(nxt == m - 1, rb.ARRIVE_R / 2, rb.SWITCH_R)
                prof = np.sqrt(path.vc[nxt] ** 2 + 2 * lim.a_eff * np.maximum(s_c - off, 0.0))
                v_des = min(lim.v_max, float(prof.min()))
                v_des = max(v_des, rb.V_MIN)
                kappa = 2.0 * math.sin(alpha) / max(ld, 1e-6)
                if abs(kappa) > 1e-9:
                    v_des = min(v_des, lim.w_max / abs(kappa))
                v, _ = _limit_commands(lim, v_des, 0.0, st["v"], st["w"])
                w_des = v * kappa
                _, w = _limit_commands(lim, v, w_des, st["v"], st["w"])
        else:
            e = rb.wrap(goal_psi - psi)
            v, w = _limit_commands(lim, 0.0, _turn_rate(lim, e), st["v"], st["w"])
        if lim.step == "hold":
            nx, ny, npsi = _step_unicycle(x, y, psi, v, w, lim.dt)
        else:
            nx, ny, npsi = ramp_pose(x, y, psi, st["v"], st["w"], v, w, lim.dt)
        st["k"] += 1
        st.update(x=nx, y=ny, psi=float(rb.wrap(npsi)), v=v, w=w, t=st["k"] * lim.dt)
        for key, val in (("t", st["t"]), ("x", nx), ("y", ny), ("psi", st["psi"]), ("v", v), ("omega", w)):
            log[key].append(val)
        if float(grid.clearance((nx, ny))) <= grid.radius + 0.12:
            dd = grid.obstacle_distance((nx, ny))
            min_clear = min(min_clear, dd)
            if dd < grid.radius:
                n_coll += 1
        d_goal = math.hypot(goal_xy[0] - nx, goal_xy[1] - ny)
        e = abs(rb.wrap(goal_psi - st["psi"]))
        if (phase == "turn" and d_goal <= rb.CAPTURE_POS and math.degrees(e) <= rb.CAPTURE_HEAD_DEG and v == 0.0
                and abs(w) <= rb.CAPTURE_OMEGA):
            return "captured", n_coll, min_clear, (nx, ny, st["psi"])
        if st["t"] - t0 > t_limit:
            return "timeout", n_coll, min_clear, None


def run_ground_tour(grid, start: tuple, goals: list, seed: int, prof: dict) -> dict:
    """robot.py run_tour (snap_m 0) with the profile's limits and plant, and the commands (module docstring)."""
    lim = _Limits(prof)
    rb = lim.rb
    snap_m = 0.0
    G = rb._norm_goals(goals)
    rng = np.random.default_rng(seed)
    noise = np.column_stack([rng.normal(0.0, rb.NOISE_XY, len(G)), rng.normal(0.0, rb.NOISE_XY, len(G)),
                             rng.normal(0.0, rb.NOISE_PSI_DEG, len(G))]) if G else np.zeros((0, 3))
    x0, y0, p0 = (float(v) for v in start)
    res = {g["id"]: {"id": g["id"], "goal_pose": [g["x"], g["y"], g["psi"]], "goal_used": None,
                     "status": "unreachable", "reason": None, "reached_pose": None, "noise": None,
                     "localized_pose": None, "path_length": None, "path_xy": None, "time": None, "t_start": None,
                     "t_end": None, "traj_slice": None, "collisions": 0, "min_clearance": None} for g in G}
    if len(res) != len(G):
        raise ValueError("goal ids must be unique")
    r0 = max(float(snap_m), 0.5)
    s_xy = grid.snap_to_free((x0, y0), r0)
    if s_xy is None:
        raise ValueError("start pose has no plan-free cell within %.2f m" % r0)
    start_raw = [x0, y0, float(rb.wrap(p0))]
    start_snap_m = float(math.hypot(s_xy[0] - x0, s_xy[1] - y0))
    x0, y0 = float(s_xy[0]), float(s_xy[1])
    start_coll = bool(grid.obstacle_distance((x0, y0)) < grid.radius)
    used = []
    for gi, g in enumerate(G):
        xy = np.array([g["x"], g["y"]])
        q = xy if grid.is_plannable(xy) else None
        if q is None:
            res[g["id"]]["reason"] = "goal not plannable (clearance <= %.2f m%s)" % (grid.thr, "")
            continue
        res[g["id"]]["goal_used"] = [float(q[0]), float(q[1]), g["psi"]]
        used.append((gi, q))
    cells = [tuple(grid.world_to_cell(s_xy))] + [tuple(grid.world_to_cell(q)) for _, q in used]
    D, PRED = grid.dijkstra(cells)
    _, node = grid.free_graph()
    nid = np.array([node[r, c] for r, c in cells])
    Dm = D[:, nid]
    Dm = np.minimum(Dm, Dm.T)
    reach = np.isfinite(Dm[0])
    for j, (gi, _) in enumerate(used, start=1):
        if not reach[j]:
            res[G[gi]["id"]]["reason"] = "no path from the start"
    order = rb.plan_order(Dm, reach) if len(used) else [0]

    st = {"x": x0, "y": y0, "psi": float(rb.wrap(p0)), "v": 0.0, "w": 0.0, "t": 0.0, "k": 0}
    log = {"t": [0.0], "x": [x0], "y": [y0], "psi": [st["psi"]], "v": [0.0], "omega": [0.0]}
    prev = 0
    prev_status = "start"
    for j in order[1:]:
        gi, q = used[j - 1]
        g = G[gi]
        r = res[g["id"]]
        cur = np.array([st["x"], st["y"]])
        if prev == 0:
            cur_cell = cells[0]
        else:
            snapped = grid.snap_to_free(cur, r0)
            cur_cell = None if snapped is None else tuple(int(v) for v in grid.world_to_cell(snapped))
        cl = None
        if cur_cell is not None and prev is not None and cur_cell == cells[prev]:
            cl = grid.path_cells(PRED[prev], cells[prev], cells[j])
        if cl is None and cur_cell is not None:
            cl, _ = grid.astar(cur_cell, cells[j])
        if cl is None:
            why = ("no plan-free cell within %.2f m of the robot's position" % r0 if cur_cell is None
                   else "no path from the robot's position")
            r["status"], r["reason"] = "unreachable", why + (" after a timeout" if prev_status == "timeout" else "")
            continue
        pts = np.vstack([cur[None], grid.cell_to_world(np.array(cl)), q[None]])
        W = grid.shortcut(pts)
        L = float(np.hypot(*np.diff(W, axis=0).T).sum())
        i0 = len(log["t"]) - 1
        t_start = st["t"]
        status, ncoll, mclr, cap = _drive_leg(lim, grid, st, W, q, g["psi"],
                                              rb.T_BASE + rb.T_PER_NOMINAL * L / lim.v_max, log)
        r.update(status=status, path_length=L, path_xy=W.tolist(), time=st["t"] - t_start, t_start=t_start,
                 t_end=st["t"], traj_slice=[i0, len(log["t"]) - 1], collisions=int(ncoll),
                 min_clearance=None if not np.isfinite(mclr) else float(mclr),
                 reached_pose=[st["x"], st["y"], st["psi"]])
        if status == "captured":
            dx, dy, dp = (float(v) for v in noise[gi])
            r["noise"] = {"dx": dx, "dy": dy, "dpsi_deg": dp}
            r["localized_pose"] = [cap[0] + dx, cap[1] + dy, float(rb.wrap(cap[2] + math.radians(dp)))]
            r["reason"] = None
        else:
            r["reason"] = "time limit %.1f s exceeded" % (rb.T_BASE + rb.T_PER_NOMINAL * L / lim.v_max)
        prev = j if status == "captured" else None
        prev_status = status

    traj = {k: np.asarray(v, float) for k, v in log.items()}
    per = [res[g["id"]] for g in G]
    return {"params": {"res": grid.res, "radius": grid.radius, "margin": grid.margin, "v_max": lim.v_max,
                       "w_max": lim.w_max, "a_max": lim.a_max, "alpha_max": lim.alpha_max, "dt": lim.dt,
                       "lookahead": lim.lookahead, "capture_pos": rb.CAPTURE_POS,
                       "capture_head_deg": rb.CAPTURE_HEAD_DEG, "noise_xy": rb.NOISE_XY,
                       "noise_psi_deg": rb.NOISE_PSI_DEG, "snap_m": snap_m,
                       "t_limit": "%g + %g * L / v_max" % (rb.T_BASE, rb.T_PER_NOMINAL)},
            "seed": int(seed), "start_raw": start_raw, "start": [x0, y0, float(rb.wrap(p0))],
            "start_snap_m": start_snap_m, "start_plan_xy": [x0, y0], "start_collision": start_coll,
            "order": [G[used[j - 1][0]]["id"] for j in order[1:]],
            "goals": per, "trajectory": traj,
            "totals": {"n_goals": len(G), "captured": sum(r["status"] == "captured" for r in per),
                       "timeout": sum(r["status"] == "timeout" for r in per),
                       "unreachable": sum(r["status"] == "unreachable" for r in per),
                       "collisions": int(start_coll) + int(sum(r["collisions"] for r in per)),
                       "time": float(traj["t"][-1]),
                       "distance": float(np.hypot(np.diff(traj["x"]), np.diff(traj["y"])).sum())},
            "script_sha256": rb.SCRIPT_SHA256,
            "commands": np.column_stack([traj["v"][1:], traj["omega"][1:]]).astype(np.float64).reshape(-1, 2)}


# ------------------------------------------------------------------------------------------------ the exact form

def step_starts(commands, start: tuple, prof: dict) -> np.ndarray:
    """The pose (x, y, wrapped psi) at the start of every step and at the end, (S + 1, 3) (module docstring)."""
    lim = _Limits(prof)
    rb = lim.rb
    cmd = np.asarray(commands, float).reshape(-1, 2)
    out = np.empty((len(cmd) + 1, 3))
    x, y, psi = (float(v) for v in start)
    psi = float(rb.wrap(psi))
    out[0] = (x, y, psi)
    v_prev = w_prev = 0.0
    for i, (v, w) in enumerate(cmd):
        v, w = float(v), float(w)
        if lim.step == "hold":
            x, y, p = _step_unicycle(x, y, psi, v, w, lim.dt)
        else:
            x, y, p = ramp_pose(x, y, psi, v_prev, w_prev, v, w, lim.dt)
        psi = float(rb.wrap(p))
        out[i + 1] = (x, y, psi)
        v_prev, w_prev = v, w
    return out


def pose_at(commands, start: tuple, t: float, prof: dict, starts=None) -> dict:
    """The pose and speeds at time t (module docstring)."""
    lim = _Limits(prof)
    rb = lim.rb
    cmd = np.asarray(commands, float).reshape(-1, 2)
    n = len(cmd)
    if starts is None:
        starts = step_starts(cmd, start, prof)
    dt = lim.dt
    t = float(t)
    if n == 0:
        x, y, psi = starts[0]
        return {"x": float(x), "y": float(y), "psi": float(psi), "v": 0.0, "w": 0.0, "a": 0.0, "alpha": 0.0}
    i = int(round(t / dt))
    if abs(t - i * dt) <= BOUNDARY_EPS and 0 <= i <= n:
        if i == n:                                       # the end of the last step
            x, y, psi = starts[n]
            v, w = float(cmd[n - 1, 0]), float(cmd[n - 1, 1])
            vp, wp = (float(cmd[n - 2, 0]), float(cmd[n - 2, 1])) if n > 1 else (0.0, 0.0)
            return {"x": float(x), "y": float(y), "psi": float(psi), "v": v, "w": w, "a": (v - vp) / dt,
                    "alpha": (w - wp) / dt}
        tau = 0.0
    else:
        i = min(max(int(math.floor(t / dt)), 0), n - 1)
        tau = min(max(t - i * dt, 0.0), dt)
    v1, w1 = float(cmd[i, 0]), float(cmd[i, 1])
    v0, w0 = (float(cmd[i - 1, 0]), float(cmd[i - 1, 1])) if i > 0 else (0.0, 0.0)
    a, al = (v1 - v0) / dt, (w1 - w0) / dt
    x, y, psi = (float(v) for v in starts[i])
    if tau == 0.0:
        v, w = (v1, w1) if lim.step == "hold" else (v0, w0)
        return {"x": x, "y": y, "psi": psi, "v": v, "w": w, "a": a, "alpha": al}
    if lim.step == "hold":
        nx, ny, p = _step_unicycle(x, y, psi, v1, w1, tau)
        v, w = v1, w1
    else:
        nx, ny, p = _ramp_partial(x, y, psi, v0, w0, v1, w1, dt, tau)
        v, w = v0 + a * tau, w0 + al * tau
    return {"x": nx, "y": ny, "psi": float(rb.wrap(p)), "v": v, "w": w, "a": a, "alpha": al}


def _track(prof: dict) -> tuple[float, float]:
    wheel = prof.get("wheel")
    if not isinstance(wheel, dict):
        raise ValueError(f"the {prof.get('kind')!r} profile has no wheel geometry")
    return wheel["separation"] * wheel["multiplier"], wheel["radius"]


def wheel_speeds(v, w, prof: dict) -> tuple:
    """((v - w b / 2) / r, (v + w b / 2) / r): the left and right wheel speeds in rad/s (module docstring)."""
    b, r = _track(prof)
    return (v - w * b / 2) / r, (v + w * b / 2) / r


def wheel_limit(prof: dict) -> float:
    """(v + w b / 2) / r from the controller's v and w: the largest wheel speed the controller allows."""
    b, r = _track(prof)
    c = prof["controller"]
    return (c["v"] + c["w"] * b / 2) / r
