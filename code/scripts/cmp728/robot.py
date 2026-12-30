"""CMP 728: model-based kinematic inspection robot (protocol D3; CONTRACTS v2 'Robot').

The robot is a differential-drive base with unicycle kinematics. It plans on a 0.10 m occupancy grid of the BIM free
space, tracks the plan with pure pursuit, turns in place to the capture heading and takes its image at the pose it
actually reaches. Motion is model based; nothing here is learned. The only random quantity is the localization noise
used later for crop placement, drawn from numpy.random.default_rng(seed); everything else is deterministic.

Public API (all lengths in metres, angles in radians unless a name ends in _deg):
    OccupancyGrid(obstacles, boundary, res=0.10, pad=0.5, radius=0.30, margin=0.05)
    OccupancyGrid.world_to_cell(xy) / cell_to_world(rc) / in_bounds(rc) / clearance(xy) / obstacle_distance(xy)
    OccupancyGrid.is_collision(xy) / is_plannable(xy) / snap_to_free(xy, max_dist) / free_graph() / dijkstra(sources)
    OccupancyGrid.visible(p, q)
    OccupancyGrid.astar(start, goal) / path_cells(pred_row, src, dst) / shortcut(points) / plan_path(p0, p1)
    step_unicycle(x, y, psi, v, w, dt=0.05) / limit_commands(v_des, w_des, v_prev, w_prev) / plan_order(D, reachable)
    run_tour(grid, start_pose, goals, seed, snap_m=0.0) -> dict
    plot_tour(grid, result, png_path, title=None)
    to_jsonable(obj)

Decisions (where the contract and the protocol are silent; each is the simplest choice that keeps the robot safe and
the numbers explainable):

Grid
- Rows index y and columns index x. origin = the lower-left corner of cell (0, 0), floored to a multiple of res below
  boundary.min - pad; the pad (0.5 m) lies outside the boundary and is therefore occupied, so the distance transform
  never sees the grid edge as free space.
- Rasterization is exact on cell squares with shapely 2: a cell is occupied when its square is not covered by the
  boundary polygon, or when its square shares interior area with an obstacle polygon (intersects and not merely
  touches). So every cell an obstacle overlaps is marked, and an obstacle thinner than a cell cannot vanish; a cell
  that only touches an obstacle along a grid line is not marked. Invalid polygons are repaired with make_valid.
- Obstacle distance of a cell centre = EDT(cell centre -> nearest occupied cell centre) * res - res/2, i.e. the
  distance to the near edge of the nearest occupied cell. It is exact along the grid axes and never smaller than the
  exact distance to the occupied squares (at most (sqrt 2 - 1)/2 * res = 0.021 m larger towards a cell corner).
  Planning cells need obstacle distance > radius + margin = 0.35 m. For any point the field is bilinearly interpolated
  between cell centres (clearance()).
- Collision check (every trajectory row, the start row 0 included): the exact distance from the robot centre to the
  union of occupied cell squares (un-inflated grid) is computed in a window around the robot when the
  distance-transform field says the robot is within grid.radius + 0.12 m of an occupied cell; a collision is a row
  whose exact distance is < grid.radius (0.30 m by default; the radius passed to OccupancyGrid is used everywhere, in
  planning and in this count). The field is within 0.1 m of the exact distance, so the screen never hides a
  collision.

Graph search
- 8-connected free-cell graph with edge lengths res and res*sqrt(2); a diagonal move needs both side cells free
  (no corner cutting). Built once as a scipy.sparse CSR matrix; scipy.sparse.csgraph.dijkstra with predecessors gives a
  whole tour's distance matrix in one multi-source call. astar() is a plain heapq A* on the same graph with the octile
  heuristic (admissible and consistent), used for single queries and checked against dijkstra in the tests.
- Line-of-sight shortcutting (greedy string pulling): from an anchor point, the path is extended while the straight
  segment to the next point keeps clearance > 0.35 m at samples every 0.025 m; consecutive points are always accepted
  (so a start pose inside the inflation band still works).
- A leg's polyline is [actual robot position, cell centres of the dijkstra path, goal position], then shortcut.

Kinematics
- State (x, y, psi), commands (v, omega) held constant over each step of dt = 0.05 s (zero-order hold). Integration is
  the exact arc of the unicycle under constant (v, omega): x += v/omega (sin(psi + omega dt) - sin psi),
  y -= v/omega (cos(psi + omega dt) - cos psi), psi += omega dt (straight line when |omega| < 1e-9). So the pose is
  the exact solution of x' = v cos psi, y' = v sin psi, psi' = omega for the logged commands.
- Limits: 0 <= v <= 0.5 (forward only; the robot never reverses), |omega| <= 1.0, |dv| <= 0.5 dt, |domega| <= 2.0 dt
  per step. Desired commands are first rate limited, then clipped; both keep the limits exactly.
- The command state (v, omega) carries over between legs; it is never reset, so the limits hold across the tour.

Tracking (pure pursuit, lookahead 0.6 m)
- The lookahead point is 0.6 m ahead along the path of the robot's projection, but it never passes the next 'corner'
  vertex (turn > 5 deg); smaller kinks are looked past. A corner is switched when the robot is within 0.05 m of it or
  its projection has reached it.
- Every corner (turn > 5 deg) is a full stop: the robot slows to the 0.05 m/s floor at the corner, turns in place
  onto the next segment, and only then drives on (CORNER_STOP_DEG = LOOKPAST_DEG = 5 deg). So pure pursuit only rolls
  through kinks of 5 deg or less. Reason (review of 2026-11-28): with rolling corners up to 30 deg, the pursuit arc
  swung up to about 0.19 m off the polyline - to the outside of 20-30 deg corners, and between close corners turning
  opposite ways, where omega needs 0.8-1 s to reverse under the 2 rad/s^2 limit while v keeps rising - and
  shortest paths hug the 0.35 m inflation edge, so the 0.05 m margin was all the slack there was; random maps with
  rotated and thin obstacles collided. Stopping at every corner cost about 1-4 % of simulated time and gave zero
  collisions on the reviewer's 190 random maps (minimum exact clearance 0.316 m) and 48 jittered real tours
  (0.323 m). This is an empirical result, not a proof: the robot stays within about 0.05 m of the polyline at a
  corner and closely tracks straight segments, but no formal bound on the tracking error is claimed.
- Speed: v_des = min(0.5, min over the remaining corners j of sqrt(v_j^2 + 2 a_eff max(s_j - 0.05, 0))), with s_j the
  path distance to corner j, a_eff = 0.8 * 0.5 m/s^2 (headroom for the discrete rate limit), and corner speed v_j = 0
  (every corner and the goal are stop points; the formula v_j = 0.5 * (1 - turn_j / CORNER_STOP_DEG) for turns up to
  CORNER_STOP_DEG is kept so the constant can be studied, but with CORNER_STOP_DEG = 5 deg it is 0 at every corner).
  A floor of 0.05 m/s avoids creeping. Curvature: v <= omega_max / |kappa| with kappa = 2 sin(alpha) / L_d. This is
  'speed reduced near the goal and in sharp turns'.
- Turn in place when |alpha| > 45 deg (alpha = bearing of the lookahead point minus heading), or when |alpha| > 5 deg
  while the robot is (nearly) at rest (v <= 0.05 m/s: leg starts, stop corners), until |alpha| < 5 deg (hysteresis).
  Aligning before moving off matters: a pure-pursuit arc started with a large heading error bulges to one side of
  the segment, and at a leg start that side is unrelated to where the obstacles are. Turn rate:
  omega_des = sign(e) min(omega_max, sqrt(2 * 0.8 * domega_max |e|), 2.0 |e|), a stopping profile that cannot
  overshoot under the angular acceleration limit.
- Arrival: translation ends when the goal is within 0.05 m; then the robot turns in place to the goal heading.
- Capture: position error <= 0.10 m, heading error <= 2 deg, v == 0 and |omega| <= 0.02 rad/s (settled). The capture
  pose is the true pose at that step.
- Time limit per leg: 30 s + 4 * path_length / v_max; exceeding it gives status 'timeout' and the next leg starts from
  wherever the robot is.

Tour
- Start: when the start position is not plannable (inside an obstacle, outside the boundary or inside the inflation
  band), the robot is PLACED at the nearest plan-free cell centre within r0 = max(snap_m, 0.5) m: trajectory row 0 is
  that position, with the given heading, and the result records start_raw, start (the pose used) and start_snap_m
  (0.0 when the start was plannable). Reason: a start pose taken from real data (e.g. the walk's first camera
  position) can fall inside a BIM opening or outside the slab outline; a robot cannot start inside an obstacle, and
  driving out of one would log collisions that are artefacts of the input. No plan-free cell within r0 -> ValueError.
- Every leg replans from the robot's actual position: the first leg starts at the placed start cell; a later leg
  uses the dijkstra predecessor row when the robot stands in the previous goal's cell, and otherwise A* from the
  nearest plan-free cell within r0 (the polyline still begins at the actual position). If that fails the goal is
  'unreachable' with a reason that says whether the previous leg had timed out.
- A goal is 'unreachable' when its position is not plannable (clearance <= 0.35 m and no snap, or no free cell within
  snap_m) or when no path exists from the start cell. Unreachable goals are skipped.
- Order: greedy nearest neighbour on graph path lengths from the start, then 2-opt on the open tour (start fixed, end
  free) until no move improves the length by more than 1e-9 m.
- Localization noise: one (dx, dy, dpsi) triple per goal, drawn up front in the INPUT order of the goals from
  default_rng(seed) (dx, dy ~ N(0, 0.05 m), dpsi ~ N(0, 0.2 deg)), so a goal's noise does not depend on the visiting
  order or on other goals' status. It is recorded for captured goals only (null otherwise), with the localized pose
  = reached pose + noise.

Trajectory: row 0 is the start state at t = 0 with v = omega = 0; row k >= 1 holds the pose at t_k and the command
(v, omega) applied over [t_{k-1}, t_k].
"""
from __future__ import annotations

import hashlib
import heapq
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---------------------------------------------------------------------------------------------------- parameters
RES = 0.10
RADIUS = 0.30
MARGIN = 0.05
V_MAX = 0.5
W_MAX = 1.0
A_MAX = 0.5
ALPHA_MAX = 2.0
DT = 0.05
LOOKAHEAD = 0.6
CAPTURE_POS = 0.10
CAPTURE_HEAD_DEG = 2.0
CAPTURE_OMEGA = 0.02      # settled: also caps the residual heading error near 0.6 deg
NOISE_XY = 0.05
NOISE_PSI_DEG = 0.2

ARRIVE_R = 0.05          # translation done when the goal is this close
SWITCH_R = 0.05          # a corner vertex is passed when the robot is this close
LOOKPAST_DEG = 5.0       # kinks up to this angle are looked past
CORNER_STOP_DEG = LOOKPAST_DEG   # corners sharper than this are full stops (= every corner; see docstring)
ROT_ENTER_DEG = 45.0     # turn in place above this bearing error
ROT_EXIT_DEG = 5.0       # ... until below this one
V_MIN = 0.05             # speed floor while translating
A_EFF = 0.8 * A_MAX      # deceleration used in speed profiles
AL_EFF = 0.8 * ALPHA_MAX
KP_TURN = 2.0            # rad/s per rad
LOS_STEP = 0.025         # line-of-sight sample spacing
T_BASE = 30.0            # leg time limit = T_BASE + T_PER_NOMINAL * length / V_MAX
T_PER_NOMINAL = 4.0


def sha256_file(path: str) -> str:
    """sha256 of a file (used to record the writing script in every result)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


SCRIPT_SHA256 = sha256_file(os.path.abspath(__file__))


def wrap(a):
    """Wrap an angle (or array) to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi if np.ndim(a) else (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------------------------------------------- grid
class OccupancyGrid:
    """Occupancy grid of the free space (see the module docstring for every rule).

    Attributes: res, origin (2,) = world xy of the lower-left corner of cell (0, 0), shape (rows, cols), occ (bool,
    True = occupied, un-inflated), dist (float, obstacle distance of each cell centre in m), plan_free (bool,
    dist > radius + margin), radius, margin, thr = radius + margin.
    """

    def __init__(self, obstacles, boundary, res=RES, pad=0.5, radius=RADIUS, margin=MARGIN):
        import shapely
        from scipy.ndimage import distance_transform_edt

        self.res = float(res)
        self.radius = float(radius)
        self.margin = float(margin)
        self.thr = self.radius + self.margin
        bnd = np.asarray(boundary, float)
        lo = np.floor((bnd.min(0) - pad) / self.res) * self.res
        hi = bnd.max(0) + pad
        cols, rows = (np.ceil((hi - lo) / self.res).astype(int))
        self.origin = lo
        self.shape = (int(rows), int(cols))
        self.occ = np.zeros(self.shape, bool)

        xs = lo[0] + np.arange(cols) * self.res
        ys = lo[1] + np.arange(rows) * self.res
        X0, Y0 = np.meshgrid(xs, ys)                     # rows = y, cols = x
        boxes = shapely.box(X0.ravel(), Y0.ravel(), X0.ravel() + self.res, Y0.ravel() + self.res)
        bpoly = shapely.make_valid(shapely.Polygon(bnd))
        shapely.prepare(bpoly)
        self.occ |= ~shapely.covered_by(boxes, bpoly).reshape(self.shape)
        for ob in obstacles:
            ob = np.asarray(ob, float)
            if len(ob) < 3:
                raise ValueError("obstacle polygon needs >= 3 vertices")
            poly = shapely.make_valid(shapely.Polygon(ob))
            c0, r0 = np.floor((ob.min(0) - lo) / self.res).astype(int) - 1
            c1, r1 = np.floor((ob.max(0) - lo) / self.res).astype(int) + 2
            r0, c0 = max(r0, 0), max(c0, 0)
            r1, c1 = min(r1, rows), min(c1, cols)
            if r0 >= r1 or c0 >= c1:
                continue
            sub = boxes.reshape(self.shape)[r0:r1, c0:c1]
            shapely.prepare(poly)
            hit = shapely.intersects(sub, poly) & ~shapely.touches(sub, poly)
            self.occ[r0:r1, c0:c1] |= hit
        edt = distance_transform_edt(~self.occ)
        self.dist = edt * self.res - self.res / 2.0
        self.plan_free = self.dist > self.thr
        self._graph = None
        self._node = None

    # ----- transforms
    def world_to_cell(self, xy):
        """World xy (2,) or (N, 2) -> integer (row, col) (same leading shape)."""
        xy = np.asarray(xy, float)
        c = np.floor((xy[..., 0] - self.origin[0]) / self.res).astype(int)
        r = np.floor((xy[..., 1] - self.origin[1]) / self.res).astype(int)
        return np.stack([r, c], -1)

    def cell_to_world(self, rc):
        """(row, col) (2,) or (N, 2) -> world xy of the cell centre."""
        rc = np.asarray(rc)
        x = self.origin[0] + (rc[..., 1] + 0.5) * self.res
        y = self.origin[1] + (rc[..., 0] + 0.5) * self.res
        return np.stack([x, y], -1)

    def in_bounds(self, rc):
        rc = np.asarray(rc)
        return (rc[..., 0] >= 0) & (rc[..., 1] >= 0) & (rc[..., 0] < self.shape[0]) & (rc[..., 1] < self.shape[1])

    # ----- distance fields
    def clearance(self, xy):
        """Bilinear interpolation of the cell-centre obstacle distance field at world xy ((2,) or (N, 2))."""
        xy = np.asarray(xy, float)
        u = np.clip((xy[..., 0] - self.origin[0]) / self.res - 0.5, 0, self.shape[1] - 1.000001)
        v = np.clip((xy[..., 1] - self.origin[1]) / self.res - 0.5, 0, self.shape[0] - 1.000001)
        c0 = np.floor(u).astype(int)
        r0 = np.floor(v).astype(int)
        fu, fv = u - c0, v - r0
        d = self.dist
        return ((1 - fv) * ((1 - fu) * d[r0, c0] + fu * d[r0, c0 + 1])
                + fv * ((1 - fu) * d[r0 + 1, c0] + fu * d[r0 + 1, c0 + 1]))

    def obstacle_distance(self, xy):
        """Exact distance from world point xy to the union of occupied cell squares, searched in a window of
        w = ceil(radius / res) + 2 cells around xy's cell; when the window holds no occupied cell the lower bound
        w * res is returned (so the value is exact below w * res = 0.5 m and a valid lower bound above)."""
        x, y = float(xy[0]), float(xy[1])
        w = int(math.ceil(self.radius / self.res)) + 2
        r, c = int(math.floor((y - self.origin[1]) / self.res)), int(math.floor((x - self.origin[0]) / self.res))
        r0, r1 = max(r - w, 0), min(r + w + 1, self.shape[0])
        c0, c1 = max(c - w, 0), min(c + w + 1, self.shape[1])
        if r0 >= r1 or c0 >= c1:
            return 0.0
        sub = self.occ[r0:r1, c0:c1]
        if not sub.any():
            return w * self.res          # lower bound: every occupied cell is outside the window
        rr, cc = np.nonzero(sub)
        cx = self.origin[0] + (cc + c0 + 0.5) * self.res
        cy = self.origin[1] + (rr + r0 + 0.5) * self.res
        dx = np.maximum(np.abs(x - cx) - self.res / 2, 0.0)
        dy = np.maximum(np.abs(y - cy) - self.res / 2, 0.0)
        return float(np.sqrt(dx * dx + dy * dy).min())

    def is_collision(self, xy):
        """True when the footprint disk (radius) overlaps an occupied cell of the un-inflated grid."""
        if not self.in_bounds(self.world_to_cell(xy)):
            return True
        if float(self.clearance(xy)) > self.radius + 0.12:
            return False
        return self.obstacle_distance(xy) < self.radius

    def is_plannable(self, xy):
        """A point the planner may use as an end point: inside the grid, its cell plan-free and clearance > thr."""
        rc = self.world_to_cell(xy)
        return bool(self.in_bounds(rc) and self.plan_free[rc[0], rc[1]] and float(self.clearance(xy)) > self.thr)

    def snap_to_free(self, xy, max_dist):
        """xy itself when plannable; otherwise the centre of the nearest plan-free cell within max_dist (Euclidean
        from xy to the cell centre; ties broken by row-major order); None when there is none."""
        xy = np.asarray(xy, float)
        if self.is_plannable(xy):
            return xy.copy()
        w = int(math.ceil(max_dist / self.res)) + 1
        r, c = self.world_to_cell(xy)
        r0, r1 = max(r - w, 0), min(r + w + 1, self.shape[0])
        c0, c1 = max(c - w, 0), min(c + w + 1, self.shape[1])
        if r0 >= r1 or c0 >= c1:
            return None
        rr, cc = np.nonzero(self.plan_free[r0:r1, c0:c1])
        if len(rr) == 0:
            return None
        P = self.cell_to_world(np.stack([rr + r0, cc + c0], -1))
        d = np.hypot(*(P - xy).T)
        k = int(np.argmin(d))
        return P[k].copy() if d[k] <= max_dist else None

    # ----- graph
    def free_graph(self):
        """(csr_matrix, node_index_grid). node_index_grid[r, c] = node id of a plan-free cell, -1 otherwise."""
        if self._graph is not None:
            return self._graph, self._node
        from scipy.sparse import coo_matrix
        F = self.plan_free
        node = -np.ones(self.shape, np.int64)
        node[F] = np.arange(int(F.sum()))
        rows, cols, w = [], [], []
        R, C = self.shape
        s2 = math.sqrt(2.0) * self.res
        for dr, dc, length in ((0, 1, self.res), (1, 0, self.res), (1, 1, s2), (1, -1, s2)):
            a = F[max(0, -dr):R - max(0, dr), max(0, -dc):C - max(0, dc)]
            ra, ca = np.nonzero(np.ones_like(a))
            ra, ca = ra + max(0, -dr), ca + max(0, -dc)
            rb, cb = ra + dr, ca + dc
            ok = F[ra, ca] & F[rb, cb]
            if dr and dc:                                # diagonal: both side cells must be free
                ok &= F[ra + dr, ca] & F[ra, ca + dc]
            rows.append(node[ra[ok], ca[ok]])
            cols.append(node[rb[ok], cb[ok]])
            w.append(np.full(int(ok.sum()), length))
        n = int(F.sum())
        r_ = np.concatenate(rows)
        c_ = np.concatenate(cols)
        w_ = np.concatenate(w)
        G = coo_matrix((np.concatenate([w_, w_]), (np.concatenate([r_, c_]), np.concatenate([c_, r_]))),
                       shape=(n, n)).tocsr()
        self._graph, self._node = G, node
        return G, node

    def dijkstra(self, sources):
        """Multi-source call: sources = list of (row, col) plan-free cells. Returns (dist (S, n), pred (S, n)) over
        node ids (scipy predecessors; -9999 = none)."""
        from scipy.sparse.csgraph import dijkstra
        G, node = self.free_graph()
        idx = [int(node[r, c]) for r, c in sources]
        if min(idx) < 0:
            raise ValueError("dijkstra source is not a plan-free cell")
        D, P = dijkstra(G, directed=True, indices=idx, return_predecessors=True)
        return np.atleast_2d(D), np.atleast_2d(P)

    def path_cells(self, pred_row, src, dst):
        """Walk a dijkstra predecessor row back from cell dst to cell src: list of (row, col), or None."""
        G, node = self.free_graph()
        s, d = int(node[src[0], src[1]]), int(node[dst[0], dst[1]])
        if s < 0 or d < 0:
            return None
        if not hasattr(self, "_rc_of"):
            self._rc_of = np.argwhere(self.plan_free)      # row-major order = node id order
        out = [d]
        while out[-1] != s:
            p = int(pred_row[out[-1]])
            if p < 0:
                return None
            out.append(p)
        return [tuple(int(v) for v in self._rc_of[k]) for k in out[::-1]]

    def astar(self, start, goal):
        """A* on the same 8-connected plan-free graph, octile heuristic, heapq. start, goal = (row, col).
        Returns (list of (row, col), length m) or (None, inf)."""
        F = self.plan_free
        R, C = self.shape
        s, g = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
        for p in (s, g):
            if not (0 <= p[0] < R and 0 <= p[1] < C and F[p]):
                return None, math.inf
        res, s2 = self.res, math.sqrt(2.0) * self.res
        k = s2 - 2 * res

        def h(p):
            dr, dc = abs(p[0] - g[0]), abs(p[1] - g[1])
            return res * (dr + dc) + k * min(dr, dc)

        gbest = {s: 0.0}
        parent = {s: None}
        closed = set()
        heap = [(h(s), 0.0, s)]
        nbrs = [(0, 1, res), (0, -1, res), (1, 0, res), (-1, 0, res),
                (1, 1, s2), (1, -1, s2), (-1, 1, s2), (-1, -1, s2)]
        while heap:
            f, gc, p = heapq.heappop(heap)
            if p in closed:
                continue
            if p == g:
                path = [p]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                return path[::-1], gc
            closed.add(p)
            r, c = p
            for dr, dc, L in nbrs:
                q = (r + dr, c + dc)
                if not (0 <= q[0] < R and 0 <= q[1] < C) or not F[q] or q in closed:
                    continue
                if dr and dc and not (F[r + dr, c] and F[r, c + dc]):
                    continue
                ng = gc + L
                if ng < gbest.get(q, math.inf) - 1e-12:
                    gbest[q] = ng
                    parent[q] = p
                    heapq.heappush(heap, (ng + h(q), ng, q))
        return None, math.inf

    # ----- shortcutting
    def visible(self, p, q):
        """Straight segment p -> q keeps clearance > thr at samples every LOS_STEP (both ends included)."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        n = int(math.ceil(np.hypot(*(q - p)) / LOS_STEP)) + 1
        t = np.linspace(0.0, 1.0, max(n, 2))[:, None]
        return bool((self.clearance(p + t * (q - p)) > self.thr).all())

    def shortcut(self, points):
        """Greedy line-of-sight string pulling of a polyline (N, 2) -> (M, 2); consecutive points always accepted."""
        P = np.asarray(points, float)
        if len(P) <= 2:
            return P.copy()
        out = [P[0]]
        a, i = 0, 1
        while i < len(P) - 1:
            if self.visible(P[a], P[i + 1]):
                i += 1
            else:
                out.append(P[i])
                a, i = i, i + 1
        out.append(P[-1])
        Q = np.array(out)
        keep = np.r_[True, np.hypot(*np.diff(Q, axis=0).T) > 1e-9]   # drop repeated points
        return Q[keep]

    def plan_path(self, p0, p1):
        """Single-query plan between world points (A*): returns (shortcut polyline, graph length) or (None, inf)."""
        a = self.snap_to_free(p0, 1.0)
        b = self.snap_to_free(p1, 1.0)
        if a is None or b is None:
            return None, math.inf
        cells, L = self.astar(tuple(self.world_to_cell(a)), tuple(self.world_to_cell(b)))
        if cells is None:
            return None, math.inf
        pts = np.vstack([np.asarray(p0, float)[None], self.cell_to_world(np.array(cells)), np.asarray(p1, float)[None]])
        return self.shortcut(pts), L


# ---------------------------------------------------------------------------------------------------- kinematics
def step_unicycle(x, y, psi, v, w, dt=DT):
    """Exact arc integration of the unicycle over one step with constant (v, w)."""
    if abs(w) < 1e-9:
        return x + v * math.cos(psi) * dt, y + v * math.sin(psi) * dt, psi + w * dt
    p1 = psi + w * dt
    return x + v / w * (math.sin(p1) - math.sin(psi)), y - v / w * (math.cos(p1) - math.cos(psi)), p1


def limit_commands(v_des, w_des, v_prev, w_prev, dt=DT):
    """Rate limit, then clip, so every kinematic limit holds exactly."""
    v = min(max(v_des, v_prev - A_MAX * dt), v_prev + A_MAX * dt)
    v = min(max(v, 0.0), V_MAX)
    w = min(max(w_des, w_prev - ALPHA_MAX * dt), w_prev + ALPHA_MAX * dt)
    w = min(max(w, -W_MAX), W_MAX)
    return v, w


def turn_rate(e):
    """Stopping-profile turn rate for heading error e (rad); cannot overshoot under the angular acceleration limit."""
    a = abs(e)
    return math.copysign(min(W_MAX, math.sqrt(2 * AL_EFF * a), KP_TURN * a), e)


class _Path:
    """Polyline helper for the tracker: vertices W, cumulative arclength S, turn angles, corner flags/speeds."""

    def __init__(self, W):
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
            self.turn[k] = abs(wrap(a2 - a1))
        self.corner = self.turn > math.radians(LOOKPAST_DEG)
        self.corner[-1] = True                            # the goal is a stop point
        frac = np.clip(1.0 - np.degrees(self.turn) / CORNER_STOP_DEG, 0.0, 1.0)
        self.vc = np.where(np.degrees(self.turn) > CORNER_STOP_DEG, 0.0, V_MAX * frac)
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


def _drive_leg(grid, st, W, goal_xy, goal_psi, t_limit, log):
    """Drive one leg: pure pursuit along polyline W, then turn in place to goal_psi. st = dict(x, y, psi, v, w, t, k = step
    count) is updated in place; log = dict of lists (t, x, y, psi, v, omega). Returns (status, collision_steps, min_clear,
    capture_pose or None)."""
    path = _Path(W)
    k = 1                        # current target vertex
    phase = "track" if path.length > 0 and math.hypot(goal_xy[0] - st["x"], goal_xy[1] - st["y"]) > ARRIVE_R \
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
        if phase == "turn" and d_goal > 0.8 * CAPTURE_POS and abs(st["v"]) < 1e-12:
            path, k, phase, rotating = _Path(np.array([p, goal_xy])), 1, "track", False
            m = len(path.W)
        if phase == "track":
            # --- projection onto the current segment and corner switching
            while True:
                a, b = path.W[k - 1], path.W[k]
                ab = b - a
                L2 = float(ab @ ab)
                tt = 1.0 if L2 == 0 else min(max(float((p - a) @ ab) / L2, 0.0), 1.0)
                s_proj = path.S[k - 1] + tt * path.seglen[k - 1]
                if k < m - 1 and (tt >= 1.0 or (path.corner[k] and math.hypot(*(p - b)) <= SWITCH_R)):
                    k += 1                       # vertex k passed: track the next segment
                    continue
                break
            if d_goal <= ARRIVE_R:
                phase = "turn"
        if phase == "track":
            nxt = path.corner_idx[path.corner_idx >= k]
            kc = int(nxt[0])
            s_t = min(s_proj + LOOKAHEAD, path.S[kc])
            target = path.point_at(s_t)
            if kc == m - 1 and np.hypot(*(target - p)) < 1e-6:
                target = np.asarray(goal_xy, float)
            ld = float(np.hypot(*(target - p)))
            alpha = wrap(math.atan2(target[1] - y, target[0] - x) - psi) if ld > 1e-9 else 0.0
            if abs(alpha) > math.radians(ROT_ENTER_DEG) or (st["v"] <= V_MIN + 1e-9
                                                             and abs(alpha) > math.radians(ROT_EXIT_DEG)):
                rotating = True          # large bearing error, or starting from (near) rest: align first
            elif abs(alpha) < math.radians(ROT_EXIT_DEG):
                rotating = False
            if rotating:
                v_des, w_des = 0.0, turn_rate(alpha)
                v, w = limit_commands(v_des, w_des, st["v"], st["w"])
            else:
                # distance still to go to each remaining corner; the goal uses the larger of path and straight
                # distance (a robot off the path is never slowed too late); stop points sit SWITCH_R (corners) or
                # ARRIVE_R / 2 (goal) before the vertex
                s_c = path.S[nxt] - s_proj
                s_c[-1] = max(s_c[-1], d_goal)
                off = np.where(nxt == m - 1, ARRIVE_R / 2, SWITCH_R)
                prof = np.sqrt(path.vc[nxt] ** 2 + 2 * A_EFF * np.maximum(s_c - off, 0.0))
                v_des = min(V_MAX, float(prof.min()))
                v_des = max(v_des, V_MIN)
                kappa = 2.0 * math.sin(alpha) / max(ld, 1e-6)
                if abs(kappa) > 1e-9:
                    v_des = min(v_des, W_MAX / abs(kappa))
                v, _ = limit_commands(v_des, 0.0, st["v"], st["w"])
                w_des = v * kappa
                _, w = limit_commands(v, w_des, st["v"], st["w"])
        else:
            e = wrap(goal_psi - psi)
            v, w = limit_commands(0.0, turn_rate(e), st["v"], st["w"])
        # --- integrate, log, collision check
        nx, ny, npsi = step_unicycle(x, y, psi, v, w)
        st["k"] += 1                     # time = step count * dt (no accumulated rounding)
        st.update(x=nx, y=ny, psi=float(wrap(npsi)), v=v, w=w, t=st["k"] * DT)
        for key, val in (("t", st["t"]), ("x", nx), ("y", ny), ("psi", st["psi"]), ("v", v), ("omega", w)):
            log[key].append(val)
        if float(grid.clearance((nx, ny))) <= grid.radius + 0.12:
            dd = grid.obstacle_distance((nx, ny))
            min_clear = min(min_clear, dd)
            if dd < grid.radius:
                n_coll += 1
        # --- capture / timeout
        d_goal = math.hypot(goal_xy[0] - nx, goal_xy[1] - ny)
        e = abs(wrap(goal_psi - st["psi"]))
        if (phase == "turn" and d_goal <= CAPTURE_POS and math.degrees(e) <= CAPTURE_HEAD_DEG and v == 0.0
                and abs(w) <= CAPTURE_OMEGA):
            return "captured", n_coll, min_clear, (nx, ny, st["psi"])
        if st["t"] - t0 > t_limit:
            return "timeout", n_coll, min_clear, None


# ---------------------------------------------------------------------------------------------------- tour
def _norm_goals(goals):
    out = []
    for i, g in enumerate(goals):
        if isinstance(g, dict):
            out.append({"id": str(g.get("id", i)), "x": float(g["x"]), "y": float(g["y"]), "psi": float(g["psi"])})
        else:
            out.append({"id": str(i), "x": float(g[0]), "y": float(g[1]), "psi": float(g[2])})
    return out


def _two_opt(order, D):
    """2-opt on an open tour; order[0] is the fixed start node. D = symmetric distance matrix over tour nodes."""
    t = list(order)
    n = len(t)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b = t[i - 1], t[i]
                c = t[j]
                old = D[a, b] + (D[c, t[j + 1]] if j + 1 < n else 0.0)
                new = D[a, c] + (D[b, t[j + 1]] if j + 1 < n else 0.0)
                if new < old - 1e-9:
                    t[i:j + 1] = t[i:j + 1][::-1]
                    improved = True
    return t


def plan_order(D, reachable):
    """Greedy nearest neighbour from node 0 (start) over reachable goal nodes 1..n, then 2-opt. Returns node list."""
    left = [i for i in range(1, D.shape[0]) if reachable[i]]
    order = [0]
    while left:
        cur = order[-1]
        j = min(left, key=lambda q: (D[cur, q], q))
        order.append(j)
        left.remove(j)
    return _two_opt(order, D)


def run_tour(grid: OccupancyGrid, start_pose, goals, seed: int, snap_m: float = 0.0) -> dict:
    """Plan and drive a whole inspection tour.

    start_pose = (x, y, psi). goals = list of dicts {id, x, y, psi} or (x, y, psi) tuples. snap_m > 0 lets a goal
    position that is not plannable move to the nearest plan-free cell centre within snap_m (the goal heading is kept);
    a start position that is not plannable is replaced by the nearest plan-free cell centre within r0 =
    max(snap_m, 0.5) m and the robot is placed there (module docstring, 'Tour'); ValueError when there is none.
    Returns a dict: params, seed, start_raw (the given pose), start (the pose used = trajectory row 0), start_snap_m,
    start_plan_xy (= start xy), start_collision (row 0 overlaps an occupied cell; always False after placement, kept
    so the count covers every row), order (goal ids in visiting order), goals (per goal in INPUT order: id,
    goal_pose, goal_used, status captured|timeout|unreachable, reason, reached_pose, noise, localized_pose,
    path_length, path_xy, time, t_start, t_end, traj_slice, collisions, min_clearance), trajectory (numpy arrays t,
    x, y, psi, v, omega), totals (collisions = start row + every leg's steps), script_sha256.
    """
    G = _norm_goals(goals)
    rng = np.random.default_rng(seed)
    noise = np.column_stack([rng.normal(0.0, NOISE_XY, len(G)), rng.normal(0.0, NOISE_XY, len(G)),
                             rng.normal(0.0, NOISE_PSI_DEG, len(G))]) if G else np.zeros((0, 3))
    x0, y0, p0 = (float(v) for v in start_pose)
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
    start_raw = [x0, y0, float(wrap(p0))]
    start_snap_m = float(math.hypot(s_xy[0] - x0, s_xy[1] - y0))
    x0, y0 = float(s_xy[0]), float(s_xy[1])          # the robot is placed at the plannable start (row 0)
    start_coll = bool(grid.obstacle_distance((x0, y0)) < grid.radius)
    # usable goals
    used = []
    for gi, g in enumerate(G):
        xy = np.array([g["x"], g["y"]])
        q = grid.snap_to_free(xy, snap_m) if snap_m > 0 else (xy if grid.is_plannable(xy) else None)
        if q is None:
            res[g["id"]]["reason"] = "goal not plannable (clearance <= %.2f m%s)" % (
                grid.thr, ", no free cell within %.2f m" % snap_m if snap_m > 0 else "")
            continue
        res[g["id"]]["goal_used"] = [float(q[0]), float(q[1]), g["psi"]]
        used.append((gi, q))
    cells = [tuple(grid.world_to_cell(s_xy))] + [tuple(grid.world_to_cell(q)) for _, q in used]
    D, PRED = grid.dijkstra(cells)
    _, node = grid.free_graph()
    nid = np.array([node[r, c] for r, c in cells])
    Dm = D[:, nid]
    Dm = np.minimum(Dm, Dm.T)                            # symmetric up to float noise
    reach = np.isfinite(Dm[0])
    for j, (gi, _) in enumerate(used, start=1):
        if not reach[j]:
            res[G[gi]["id"]]["reason"] = "no path from the start"
    order = plan_order(Dm, reach) if len(used) else [0]

    st = {"x": x0, "y": y0, "psi": float(wrap(p0)), "v": 0.0, "w": 0.0, "t": 0.0, "k": 0}
    log = {"t": [0.0], "x": [x0], "y": [y0], "psi": [st["psi"]], "v": [0.0], "omega": [0.0]}
    prev = 0                     # tour node whose cell the robot stands in (None after a timeout)
    prev_status = "start"
    for j in order[1:]:
        gi, q = used[j - 1]
        g = G[gi]
        r = res[g["id"]]
        cur = np.array([st["x"], st["y"]])
        if prev == 0:
            cur_cell = cells[0]                          # first leg: the robot stands at the placed start cell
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
        status, ncoll, mclr, cap = _drive_leg(grid, st, W, q, g["psi"], T_BASE + T_PER_NOMINAL * L / V_MAX, log)
        r.update(status=status, path_length=L, path_xy=W.tolist(), time=st["t"] - t_start, t_start=t_start,
                 t_end=st["t"], traj_slice=[i0, len(log["t"]) - 1], collisions=int(ncoll),
                 min_clearance=None if not np.isfinite(mclr) else float(mclr),
                 reached_pose=[st["x"], st["y"], st["psi"]])
        if status == "captured":
            dx, dy, dp = (float(v) for v in noise[gi])
            r["noise"] = {"dx": dx, "dy": dy, "dpsi_deg": dp}
            r["localized_pose"] = [cap[0] + dx, cap[1] + dy, float(wrap(cap[2] + math.radians(dp)))]
            r["reason"] = None
        else:
            r["reason"] = "time limit %.1f s exceeded" % (T_BASE + T_PER_NOMINAL * L / V_MAX)
        prev = j if status == "captured" else None
        prev_status = status

    traj = {k: np.asarray(v, float) for k, v in log.items()}
    per = [res[g["id"]] for g in G]
    return {"params": {"res": grid.res, "radius": grid.radius, "margin": grid.margin, "v_max": V_MAX, "w_max": W_MAX,
                       "a_max": A_MAX, "alpha_max": ALPHA_MAX, "dt": DT, "lookahead": LOOKAHEAD,
                       "capture_pos": CAPTURE_POS, "capture_head_deg": CAPTURE_HEAD_DEG,
                       "noise_xy": NOISE_XY, "noise_psi_deg": NOISE_PSI_DEG, "snap_m": snap_m,
                       "t_limit": "%g + %g * L / v_max" % (T_BASE, T_PER_NOMINAL)},
            "seed": int(seed), "start_raw": start_raw, "start": [x0, y0, float(wrap(p0))],
            "start_snap_m": start_snap_m, "start_plan_xy": [x0, y0], "start_collision": start_coll,
            "order": [G[used[j - 1][0]]["id"] for j in order[1:]],
            "goals": per, "trajectory": traj,
            "totals": {"n_goals": len(G), "captured": sum(r["status"] == "captured" for r in per),
                       "timeout": sum(r["status"] == "timeout" for r in per),
                       "unreachable": sum(r["status"] == "unreachable" for r in per),
                       "collisions": int(start_coll) + int(sum(r["collisions"] for r in per)),
                       "time": float(traj["t"][-1]),
                       "distance": float(np.hypot(np.diff(traj["x"]), np.diff(traj["y"])).sum())},
            "script_sha256": SCRIPT_SHA256}


def to_jsonable(obj):
    """Convert numpy arrays / scalars inside a result to plain Python for json.dump."""
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


# ---------------------------------------------------------------------------------------------------- plot
def plot_tour(grid: OccupancyGrid, result: dict, png_path: str, title: str | None = None, obstacles=None):
    """Save a PNG (matplotlib Agg, atomic write): occupied cells (dark), inflation band (light), planned paths
    (dashed), trajectory (blue), goal poses (orange arrows), capture poses (green arrows), unreachable or timed-out
    goals (red x), start used (red star) and, when it was moved, the raw start (hollow star, dotted link)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    img = np.zeros(grid.shape, np.uint8)
    img[~grid.plan_free] = 1
    img[grid.occ] = 2
    ext = [grid.origin[0], grid.origin[0] + grid.shape[1] * grid.res,
           grid.origin[1], grid.origin[1] + grid.shape[0] * grid.res]
    w = max(6.0, min(18.0, (ext[1] - ext[0]) / 3.0))
    h = max(4.0, w * (ext[3] - ext[2]) / (ext[1] - ext[0]) + 1.0)
    fig, ax = plt.subplots(figsize=(w, h))
    ax.imshow(img, origin="lower", extent=ext, cmap=ListedColormap(["#ffffff", "#f4d9a8", "#3a3a3a"]),
              vmin=0, vmax=2, interpolation="nearest")
    if obstacles is not None:
        for ob in obstacles:
            ob = np.asarray(ob)
            ax.plot(*np.vstack([ob, ob[:1]]).T, color="#c51b8a", lw=0.5)
    T = result["trajectory"]
    for r in result["goals"]:
        if r["path_xy"] is not None:
            P = np.asarray(r["path_xy"])
            ax.plot(P[:, 0], P[:, 1], "--", color="#7b3294", lw=0.8)
    ax.plot(T["x"], T["y"], "-", color="#2166ac", lw=1.0)
    al = 0.5
    for r in result["goals"]:
        gx, gy, gp = r["goal_pose"]
        ax.arrow(gx, gy, al * math.cos(gp), al * math.sin(gp), color="#e66101", width=0.03, head_width=0.18,
                 length_includes_head=True)
        if r["status"] == "captured":
            x, y, p = r["reached_pose"]
            ax.arrow(x, y, al * math.cos(p), al * math.sin(p), color="#1a9850", width=0.03, head_width=0.18,
                     length_includes_head=True)
        else:
            ax.plot(gx, gy, "x", color="#d7191c", ms=10, mew=2)
        ax.text(gx, gy + 0.25, r["id"], fontsize=6, ha="center")
    sx, sy, sp = result["start"]
    ax.plot(sx, sy, "*", color="#d7191c", ms=14)
    if result.get("start_snap_m", 0.0) > 0.0:          # the given start was moved: hollow star at the raw start
        rx, ry, _ = result["start_raw"]
        ax.plot(rx, ry, "*", mfc="none", mec="#d7191c", ms=14)
        ax.plot([rx, sx], [ry, sy], ":", color="#d7191c", lw=1.0)
    tot = result["totals"]
    ax.set_title((title + "\n" if title else "") + "captured %d, timeout %d, unreachable %d, collisions %d, "
                 "time %.0f s, distance %.1f m" % (tot["captured"], tot["timeout"], tot["unreachable"],
                                                   tot["collisions"], tot["time"], tot["distance"]), fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
    tmp = png_path + ".tmp"
    fig.savefig(tmp, dpi=130, bbox_inches="tight", format="png")
    plt.close(fig)
    os.replace(tmp, png_path)
    return png_path
