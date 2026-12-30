"""Drone autonomy episode core and gymnasium environments (plan Task 2).

Plan docs/superpowers/plans/2026-12-20-drone-autonomy.md (Task 2); protocol addendum C
docs/superpowers/specs/2026-12-20-lockin-protocol-addC.md (section 10). Built on dr_world.py (Task 1); every grid is a
robot.OccupancyGrid of scripts/cmp728/robot.py (imported, never edited).

Public API (plan frame metres):
    HEADINGS (8, 2), segment_free(grid, p, q)
    view_candidates(true, storey), reachable_views(true, storey) -> {column_id: bool}, oracle_steps(storey) -> int
    Episode(storey, budget_steps, true=None, scan_fn=None, flag_fallback=False, no_reverse=0): .pos, .views,
        .step_move(heading) -> parts, .stop(), .end(reason), .done,
        .metrics(), .open, .reachable, .online, .true, .start_parts, .last_parts, .trail, .view_log, .last_move
    heading_flags(ep) -> (8,) float32, trail_heading(trail) -> heading of the trail's last move or None,
        no_reverse_window(value) -> the no_reverse option as a count of moves
    go_to(ep, goal, grid_fn=None, max_moves=None) -> dict      (path follower with replanning, shared by policies)
    select_candidates(ep, k=16, exclude=()) -> list[dict]      (hybrid candidate targets)
    NavEnv (step level, end-to-end PPO), SelectEnv (decision level, hybrid PPO)

Rules from the plan's Global Constraints (constants below): 0.25 m steps on headings k * 45 deg; a step is refused
when its segment touches a cell that is not plan-free on the TRUE grid (counted, penalised, position unchanged);
360-beam 6 m scans on the true grid feed the online map; views follow dr_world.valid_view on the true grid; rewards
+1 first view of a column, +0.3 each further view, -0.01 per 0.25 m step, -0.5 per refused step, +2 once when every
column has 3 views or no further valid view is reachable; budget 4 x oracle_steps.

Choices the plan left to the builder (each listed in the task-2 report):
- Refusal check: every cell the segment from the drone to the step's end crosses or touches (dr_world's exact grid
  traversal, corner touches included) must be plan-free on the true grid. Consecutive traversal cells share an edge,
  so the drone never leaves the 8-connected plan-free component (robot.py's graph) of its start.
- A refused step costs -0.5 only (no 0.25 m was flown) and uses one step of the budget, so an agent that keeps
  bumping still ends. metrics: steps = budget used (moves + refused), path_m = 0.25 x moves.
- Views are taken at every pose the drone occupies, the start included. The start pose's reward parts are kept in
  Episode.start_parts and the environments add them to the first step's reward, so an episode's return is exactly the
  sum of the rule values. The +2 is paid once, on the transition that makes it true (at the start when nothing is
  reachable at all).
- "Reachable" and "no further valid view is reachable" are judged on the true grid at cell centres: a column's
  candidate viewpoints are the plan-free cells of the start's component whose centres are a valid view (distance
  1.0-4.0 m, line of sight exactly as dr_world.line_of_sight); a further view is possible while fewer than 3 views
  exist and some candidate keeps 1.0 m and 30 degrees from every earlier view. Episode.open[cid] holds this flag.
- The online map starts from the BIM prior (outline and columns, dr_world.bim_prior); walls, props and boxes are
  unknown until scanned.
- NavEnv vec: the 5 nearest columns (Euclidean) with fewer than 3 views; per column dx/20, dy/20 (plan axes, clipped
  to +-3), views/3, reachable flag = Episode.open (true-map flag, the same quantity the termination rule uses);
  padding slots (0, 0, 1, 0); last entry = share of columns finished (not open). Map: 64 x 64 cells of 0.25 m, rows =
  +y, cols = +x, centred on the drone; a coarse cell is occupied if any 0.10 m cell under it is occupied, else free if
  any is free, else unknown; outside the grid is occupied. Planes are 0/255 (SB3 image convention).
- NavEnv action 8 (stop) ends the episode (terminated); addendum C change 2: -1 per reachable column still
  without a view. Budget end and SelectEnv's "no candidates" end are
  truncations; "complete" and "stop" are terminations.
- Path follower (go_to, used by SelectEnv, and by greedy and oracle in Task 3): a cost-to-go field to the goal cell
  from scipy dijkstra on robot.py's graph of the planning grid (crop around drone and goal plus 6 m, full grid if
  needed); each move takes the heading whose step is free on the planning grid and whose end cell has the lowest
  cost-to-go, strictly below the current cell's; the field is recomputed whenever the planning grid changed so that
  the descent path from the drone's cell is no longer plan-free (unknown cells only turn occupied, so an unblocked
  descent path stays a shortest path: this equals replanning each move). Plan-free passages are often only 1-3 cells
  wide (props occupy about 2 x 2 cells and need 0.35 m to a cell centre), narrower than the 0.25 m step, so when no
  single step makes progress a breadth-first search over heading sequences (at most 6 steps, 3,000 poses, every step
  free on the planning grid) looks for the shortest sequence that ends in a cell of lower cost-to-go and flies it;
  the cost-to-go of the drone's cell strictly falls with every completed move or sequence, so a follow always ends.
  Status reached (within 0.25 m), blocked (no path, or no progress even on a fresh field), capped, or done (episode
  over). Headings refused at the drone's exact position are not tried again (Episode.refused_at).
- SelectEnv candidates: for the 12 nearest columns with fewer than 3 views, viewpoints at bearings every 30 deg and
  radii 1.5, 2.25, 3.0, 3.75 m, kept when plan-free and reachable on the online grid, more than 0.25 m from the
  drone, with line of sight on the online grid (unknown = free) and obeying the view rule against earlier views with
  a margin for the 0.25 m arrival tolerance (at least 1.25 m and 30 deg + asin(0.25 / radius) from each earlier
  view, so any pose within 0.25 m of the candidate keeps the distance and spacing rules); per column the candidate
  with the shortest online path and the one with the largest bearing gain; rows sorted by online path length, the
  first 16 kept. Features: online path length / 50 (dijkstra on the same graph as A*, so equal to the A* length),
  Euclidean / 50 (both clipped at 4), unknown share of the path cells, views / 3, bearing gain / 180 (180 deg without
  earlier views), finished flag (not Episode.open), remaining budget share, padding flag. A padding action falls back
  to row 0. A decision is capped at ceil(3 x path / 0.25) + 8 steps. A candidate reached without a new view of its
  column is not offered again in the episode; one whose decision made no move is not offered again until the drone
  moves; with no candidate left the episode ends (truncated).
- oracle_steps: per column the candidate viewpoint with the shortest true-graph path from the start; distances among
  start and viewpoints by robot.py dijkstra; order by robot.plan_order (nearest neighbour + 2-opt, open tour); steps =
  ceil(tour length / 0.25), at least 1.
"""
from __future__ import annotations

import collections
import hashlib
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts", "cmp728"))

import dr_world as W  # noqa: E402
import robot  # noqa: E402

import gymnasium as gym  # noqa: E402
from gymnasium import spaces  # noqa: E402

# ------------------------------------------------------------------------------------------------ Global Constraints
STEP_M = W.STEP_M                  # 0.25 m
N_HEADINGS = W.N_HEADINGS          # 8
R_VIEW_FIRST = 1.0
R_VIEW_MORE = 0.3
R_STEP = -0.01
R_REFUSED = -0.5
R_TERMINAL = 2.0
BUDGET_FACTOR = 4
_D = math.sqrt(0.5)
HEADINGS = np.array([[1.0, 0.0], [_D, _D], [0.0, 1.0], [-_D, _D], [-1.0, 0.0], [-_D, -_D], [0.0, -1.0], [_D, -_D]])

# ------------------------------------------------------------------------------------------------ builder choices
MAP_CELLS = 64
MAP_RES = 0.25                     # 16 x 16 m window
FINE_RES = 0.10                    # change 3f: 6.4 x 6.4 m window
MEM_EPS = 1e-9                     # memory features: cell index tolerance (poses are sums of 0.25 and 0.177 m steps)
MEM_GAIN = 32.0                    # value of a cell entered c times: min(255, round(MEM_GAIN * log2(1 + c)))
STALL_STEPS = 200                  # steps without a new first view at which the stall clock reaches 1
MEM_VEC = N_HEADINGS + 1           # last heading (one-hot), stall clock
POSE_TOL = 1e-6                    # strategy 5 window: same pose (poses of up to 32 moves apart differ by >= 5 mm)
N_NEAREST = 5
VEC_SCALE = 20.0
VEC_CLIP = 3.0
VEC_DIM = 4 * N_NEAREST + 1        # 21
N_CAND = 16
CAND_FEATS = 8
CAND_COLUMNS = 12
CAND_BEARINGS_DEG = np.arange(0.0, 360.0, 30.0)
CAND_RADII = (1.5, 2.25, 3.0, 3.75)
FEAT_SCALE_M = 50.0
FEAT_CLIP = 4.0
REACH_M = STEP_M
CROP_M = 6.0
MANOEUVRE_DEPTH = 6
MANOEUVRE_NODES = 3000
MANOEUVRE_KEY_M = 0.01
DECISION_FACTOR = 3.0
DECISION_EXTRA = 8
END_REASONS = ("complete", "stop", "budget", "no_candidates")
STOP_PENALTY = -1.0                # addendum C change 2: per reachable column without a view at a stop
METRIC_KEYS = ("columns_total", "columns_viewed", "views_per_column", "path_m", "steps", "refused", "unreachable",
               "success")

_CACHE: collections.OrderedDict = collections.OrderedDict()
_CACHE_MAX = 16                    # entries (candidates of one storey are a few MB)


def _cached(key, fn):
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    val = fn()
    _CACHE[key] = val
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return val


def _grid_key(grid) -> str:
    h = hashlib.sha1(np.ascontiguousarray(grid.occ).tobytes())
    h.update(np.asarray(grid.origin, float).tobytes())
    h.update(repr((tuple(grid.shape), float(grid.res), float(grid.thr))).encode())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ geometry helpers
def segment_free(grid, p, q) -> bool:
    """True when every cell the segment p -> q crosses or touches is inside the grid and plan-free."""
    R, C = grid.shape
    pf = grid.plan_free
    for r, c, _crossed in W._segment_cells(grid, p, q):
        if not (0 <= r < R and 0 <= c < C) or not pf[r, c]:
            return False
    return True


def _los_many(grid, P, q, own) -> np.ndarray:
    """dr_world.line_of_sight(grid, p, column) for many points p towards one column centre q, vectorised with the
    same arithmetic as dr_world._segment_cells. own = bool mask of the column's cells."""
    P = np.asarray(P, float).reshape(-1, 2)
    N = len(P)
    out = np.ones(N, bool)
    if N == 0:
        return out
    res = float(grid.res)
    R, C = grid.shape
    u0 = (P[:, 0] - grid.origin[0]) / res
    v0 = (P[:, 1] - grid.origin[1]) / res
    u1 = (float(q[0]) - grid.origin[0]) / res
    v1 = (float(q[1]) - grid.origin[1]) / res
    c = np.floor(u0)
    r = np.floor(v0)
    du, dv = u1 - u0, v1 - v0
    L = np.array([math.hypot(a, b) for a, b in zip(du.tolist(), dv.tolist())])
    zero = L == 0.0
    Ls = np.where(zero, 1.0, L)
    dx, dy = np.where(zero, 0.0, du / Ls), np.where(zero, 0.0, dv / Ls)
    with np.errstate(divide="ignore", invalid="ignore"):
        tdx = np.where(dx != 0, np.abs(1.0 / dx), np.inf)
        tdy = np.where(dy != 0, np.abs(1.0 / dy), np.inf)
        tx = np.where(dx != 0, np.where(dx > 0, (c + 1 - u0) / dx, (c - u0) / dx), np.inf)
        ty = np.where(dy != 0, np.where(dy > 0, (r + 1 - v0) / dy, (r - v0) / dy), np.inf)
    sc = np.where(dx > 0, 1, -1)
    sr = np.where(dy > 0, 1, -1)
    ci, ri = c.astype(np.int64), r.astype(np.int64)
    t = np.zeros(N)
    alive = np.ones(N, bool)
    occ = grid.occ
    while True:
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        rr, cc = ri[idx], ci[idx]
        inb = (rr >= 0) & (cc >= 0) & (rr < R) & (cc < C)
        if not inb.all():
            bad = idx[~inb]
            out[bad] = False
            alive[bad] = False
            idx, rr, cc = idx[inb], rr[inb], cc[inb]
        t_out = np.minimum(tx[idx], ty[idx])
        crossed = (t_out - t[idx]) * res >= W.ZERO_LEN
        hit = crossed & occ[rr, cc]
        if hit.any():
            out[idx[hit]] = own[rr[hit], cc[hit]]
            alive[idx[hit]] = False
            idx = idx[~hit]
        z = zero[idx]
        if z.any():
            alive[idx[z]] = False
            idx = idx[~z]
        if idx.size == 0:
            continue
        sx = tx[idx] < ty[idx]
        ix, iy = idx[sx], idx[~sx]
        t[ix] = tx[ix]
        ci[ix] += sc[ix]
        tx[ix] += tdx[ix]
        t[iy] = ty[iy]
        ri[iy] += sr[iy]
        ty[iy] += tdy[iy]
        alive[idx[t[idx] > L[idx]]] = False
    return out


def _own_mask(grid, poly) -> np.ndarray:
    m = np.zeros(tuple(grid.shape), bool)
    cells = W._poly_cells(grid, poly)
    if cells:
        rc = np.array(sorted(cells))
        m[rc[:, 0], rc[:, 1]] = True
    return m


def _start_xy(true, storey) -> np.ndarray:
    """The storey's start snapped to the nearest plan-free cell within 1 m (ValueError when there is none)."""
    s = W.snap_free(true, storey.start, W.SNAP_M)
    if s is None:
        raise ValueError("start has no plan-free cell within %.1f m" % W.SNAP_M)
    return s


def _component_mask(grid, s) -> np.ndarray:
    """Plan-free cells in the same component of robot.py's 8-connected graph as point s."""
    from scipy.sparse.csgraph import connected_components
    G, node = grid.free_graph()
    out = np.zeros(tuple(grid.shape), bool)
    r, c = grid.world_to_cell(np.asarray(s, float))
    if not grid.in_bounds((r, c)) or node[r, c] < 0:
        return out
    _n, lab = connected_components(G, directed=False)
    sel = node >= 0
    out[sel] = lab[node[sel]] == lab[node[r, c]]
    return out


def _prior(storey, true) -> np.ndarray:
    pr = _cached(("prior", W.storey_fingerprint(storey)), lambda: W.bim_prior(storey))
    if pr.shape != tuple(true.shape):
        raise ValueError("BIM prior and planning grid differ in shape")
    return pr


def view_candidates(true, storey) -> dict:
    """Per column id: candidate viewpoints = cell centres of plan-free cells in the start's component that are a valid
    first view (1.0-4.0 m from the column centre, clear line of sight on `true`). Values are dicts with xy (K, 2),
    rc (K, 2) int, bearing (K,) radians from the column centre, centre (2,). Cached; treat as read-only."""
    def build():
        s = _start_xy(true, storey)
        comp = _component_mask(true, s)
        res = float(true.res)
        out = {}
        for cid, poly in zip(storey.column_ids, storey.columns):
            poly = np.asarray(poly, float)
            cen = W.column_centre(poly)
            r0, c0 = true.world_to_cell(cen - W.VIEW_MAX_M) - 1
            r1, c1 = true.world_to_cell(cen + W.VIEW_MAX_M) + 2
            r0, c0 = max(int(r0), 0), max(int(c0), 0)
            r1, c1 = min(int(r1), true.shape[0]), min(int(c1), true.shape[1])
            empty = dict(xy=np.zeros((0, 2)), rc=np.zeros((0, 2), np.int64), bearing=np.zeros(0), centre=cen)
            if r0 >= r1 or c0 >= c1:
                out[cid] = empty
                continue
            RR, CC = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
            RR, CC = RR.ravel(), CC.ravel()
            P = np.stack([true.origin[0] + (CC + 0.5) * res, true.origin[1] + (RR + 0.5) * res], 1)
            d = np.hypot(P[:, 0] - cen[0], P[:, 1] - cen[1])
            m = (d >= W.VIEW_MIN_M) & (d <= W.VIEW_MAX_M) & comp[RR, CC]
            P, RR, CC = P[m], RR[m], CC[m]
            los = _los_many(true, P, cen, _own_mask(true, poly))
            P, RR, CC = P[los], RR[los], CC[los]
            out[cid] = dict(xy=P, rc=np.stack([RR, CC], 1).astype(np.int64),
                            bearing=np.arctan2(P[:, 1] - cen[1], P[:, 0] - cen[0]), centre=cen)
        return out
    return _cached(("cands", W.storey_fingerprint(storey), _grid_key(true)), build)


def reachable_views(true, storey) -> dict:
    """{column_id: True when some valid viewpoint of the column is reachable from the start on `true`}."""
    c = view_candidates(true, storey)
    return {cid: bool(len(c[cid]["xy"]) > 0) for cid in storey.column_ids}


def oracle_steps(storey) -> int:
    """Steps of the oracle tour on the true map: TSP (robot.plan_order) over each column's nearest valid viewpoint
    (shortest true-graph path from the start); ceil(length / 0.25), at least 1."""
    def build():
        true = W.true_grid(storey)
        cands = view_candidates(true, storey)
        s = _start_xy(true, storey)
        s_rc = tuple(int(v) for v in true.world_to_cell(s))
        _G, node = true.free_graph()
        D0, _ = true.dijkstra([s_rc])
        D0 = D0[0]
        vps = []
        for cid in storey.column_ids:
            rc = cands[cid]["rc"]
            if len(rc) == 0:
                continue
            dd = D0[node[rc[:, 0], rc[:, 1]]]
            j = int(np.argmin(dd))
            if np.isfinite(dd[j]):
                vps.append((int(rc[j, 0]), int(rc[j, 1])))
        if not vps:
            return 1
        cells = [s_rc] + vps
        D, _ = true.dijkstra(cells)
        nid = np.array([node[r, c] for r, c in cells])
        Dm = D[:, nid]
        Dm = np.minimum(Dm, Dm.T)
        order = robot.plan_order(Dm, np.isfinite(Dm[0]))
        L = float(sum(Dm[a, b] for a, b in zip(order[:-1], order[1:])))
        return max(1, int(math.ceil(L / STEP_M - 1e-9)))
    return _cached(("oracle", W.storey_fingerprint(storey)), build)


# ------------------------------------------------------------------------------------------------ episode
def _pos_key(p) -> tuple:
    return (round(float(p[0]), 9), round(float(p[1]), 9))


class Episode:
    """One flight on one storey (see the module docstring for the rules).

    pos (2,), views {column_id: list of (2,) poses}, open {column_id: further valid view reachable}, reachable
    {column_id: any valid viewpoint reachable}, online (dr_world.OnlineMap), true (true grid), steps (budget used),
    moves, refused, done, end_reason, completed (terminal bonus paid), trail (visited poses), view_log
    (column_id, x, y, step), start_parts / last_parts (reward parts of the start pose / of the last step_move).
    `true` may be given (another collision reference with the storey's geometry). scan_fn(xy) -> ranges (n_beams,),
    when given, is the range sensor of this episode instead of W.scan(true, xy) (Isaac plan 2026-12-21, Task 2:
    rays on Isaac Sim's triangles); None keeps W.scan, looked up at each scan.
    Strategy 5 (.superpowers/sdd/2026-12-21-drone-isaac-train/s5/BUILD.md), both off by default: flag_fallback and
    no_reverse switch on the rules of heading_flags of these names; no_reverse is a window of moves (no_reverse_window:
    False or 0 off, True = 1); last_move is the heading of the last successful move (a refused step leaves it as it
    is; None before the first move), kept whether or not a rule is on."""

    flag_fallback = False              # class defaults: an Episode pickled before strategy 5 reads as both rules off
    no_reverse = 0
    last_move = None

    def __init__(self, storey, budget_steps: int, true=None, scan_fn=None, flag_fallback: bool = False,
                 no_reverse=0):
        self.storey = storey
        self.true = W.true_grid(storey) if true is None else true
        self.scan_fn = scan_fn
        self.budget = int(budget_steps)
        self.start = _start_xy(self.true, storey)
        self.pos = self.start.copy()
        self.ids = list(storey.column_ids)
        self.polys = [np.asarray(c, float) for c in storey.columns]
        self.centres = np.array([W.column_centre(p) for p in self.polys], float).reshape(-1, 2)
        self.cands = view_candidates(self.true, storey)
        self.reachable = {cid: bool(len(self.cands[cid]["xy"]) > 0) for cid in self.ids}
        self.views = {cid: [] for cid in self.ids}
        self.open = dict(self.reachable)
        self.online = W.OnlineMap(self.true, prior_occ=_prior(storey, self.true))
        self._own = None
        self.steps = self.moves = self.refused = 0
        self.done = False
        self.end_reason = None
        self.completed = False
        self.reward_total = 0.0
        self.trail = [self.pos.copy()]
        self.view_log = []
        self.refused_at = {}
        self.flag_fallback = bool(flag_fallback)
        self.no_reverse = no_reverse_window(no_reverse)
        self.last_move = None
        parts = self._parts()
        self._sense(parts)
        self._finish(parts)
        self.start_parts = parts
        self.last_parts = parts
        if not self.done and self.budget <= 0:
            self.end("budget")
            parts["done"] = True

    # ----- bookkeeping
    @staticmethod
    def _parts() -> dict:
        return dict(view_first=0.0, view_more=0.0, step=0.0, refused=0.0, terminal=0.0, total=0.0, moved=False,
                    refused_step=False, new_views=[], done=False)

    def _finish(self, parts):
        parts["total"] = float(parts["view_first"] + parts["view_more"] + parts["step"] + parts["refused"]
                               + parts["terminal"])
        self.reward_total += parts["total"]
        parts["done"] = self.done

    def own_mask(self, i: int) -> np.ndarray:
        if self._own is None:
            self._own = [None] * len(self.ids)
        if self._own[i] is None:
            self._own[i] = _own_mask(self.true, self.polys[i])
        return self._own[i]

    def end(self, reason: str):
        if reason not in END_REASONS:
            raise ValueError(f"unknown end reason {reason!r}")
        if not self.done:
            self.done = True
            self.end_reason = reason

    def stop(self):
        self.end("stop")

    @property
    def terminated(self) -> bool:
        return bool(self.done and self.end_reason in ("complete", "stop"))

    @property
    def truncated(self) -> bool:
        return bool(self.done and self.end_reason in ("budget", "no_candidates"))

    # ----- views
    def _further(self, cid: str) -> bool:
        ev = self.views[cid]
        c = self.cands[cid]
        if len(ev) >= W.MAX_VIEWS or len(c["xy"]) == 0:
            return False
        m = np.ones(len(c["xy"]), bool)
        cen = c["centre"]
        for e in ev:
            m &= np.hypot(c["xy"][:, 0] - e[0], c["xy"][:, 1] - e[1]) >= W.VIEW_SEP_M
            be = math.atan2(e[1] - cen[1], e[0] - cen[0])
            m &= np.abs(np.degrees(robot.wrap(c["bearing"] - be))) >= W.VIEW_SEP_DEG
        return bool(m.any())

    def _sense(self, parts):
        ranges = W.scan(self.true, self.pos) if self.scan_fn is None else self.scan_fn(self.pos.copy())
        self.online.update(self.pos, ranges)
        if len(self.ids):
            d = np.hypot(self.centres[:, 0] - self.pos[0], self.centres[:, 1] - self.pos[1])
            for i in np.flatnonzero(d <= W.VIEW_MAX_M + 1e-6):
                cid = self.ids[i]
                ev = self.views[cid]
                if len(ev) >= W.MAX_VIEWS or not W.valid_view(self.true, self.pos, self.polys[i], ev):
                    continue
                ev.append(self.pos.copy())
                self.view_log.append((cid, float(self.pos[0]), float(self.pos[1]), self.steps))
                parts["new_views"].append(cid)
                if len(ev) == 1:
                    parts["view_first"] += R_VIEW_FIRST
                else:
                    parts["view_more"] += R_VIEW_MORE
                self.open[cid] = self._further(cid)
        if not self.done and not any(self.open.values()):
            parts["terminal"] = R_TERMINAL
            self.completed = True
            self.end("complete")

    # ----- motion
    def step_move(self, heading: int) -> dict:
        """One 0.25 m step on heading k * 45 deg (k in 0..7). Returns the reward parts."""
        k = int(heading)
        if not 0 <= k < N_HEADINGS:
            raise ValueError(f"heading must be in 0..{N_HEADINGS - 1}, got {heading}")
        parts = self._parts()
        if self.done:
            parts["done"] = True
            return parts
        self.steps += 1
        q = self.pos + STEP_M * HEADINGS[k]
        if segment_free(self.true, self.pos, q):
            self.pos = q
            self.moves += 1
            self.last_move = k
            self.trail.append(q.copy())
            parts["moved"] = True
            parts["step"] = R_STEP
            self._sense(parts)
        else:
            self.refused += 1
            parts["refused_step"] = True
            parts["refused"] = R_REFUSED
            self.refused_at.setdefault(_pos_key(self.pos), set()).add(k)
        if not self.done and self.steps >= self.budget:
            self.end("budget")
        self._finish(parts)
        self.last_parts = parts
        return parts

    def refused_here(self) -> set:
        return self.refused_at.get(_pos_key(self.pos), set())

    # ----- metrics
    def metrics(self) -> dict:
        n = len(self.ids)
        nv = [len(self.views[c]) for c in self.ids]
        reach = [c for c in self.ids if self.reachable[c]]
        return dict(columns_total=n, columns_viewed=int(sum(v > 0 for v in nv)),
                    views_per_column=float(sum(nv) / n) if n else 0.0, path_m=float(self.moves * STEP_M),
                    steps=int(self.steps), refused=int(self.refused), unreachable=int(n - len(reach)),
                    success=bool(all(len(self.views[c]) > 0 for c in reach)), moves=int(self.moves),
                    views_total=int(sum(nv)), columns_reachable=len(reach), budget=int(self.budget),
                    completed=bool(self.completed), end_reason=self.end_reason, done=bool(self.done),
                    reward_total=float(self.reward_total), known_frac=float(self.online.known_frac()))


def no_reverse_window(value) -> int:
    """The no_reverse option as a count of moves K >= 0: False and 0 off, True = 1 (the immediate back step, the
    first form of the rule), an int as it is. ValueError for anything else (a negative count, a float, a string)."""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)) and int(value) >= 0:
        return int(value)
    raise ValueError(f"no_reverse must be a count of moves (an int >= 0, or a bool), got {value!r}")


def trail_heading(trail):
    """Heading k of the last move of a trail (its last two poses differ by 0.25 m x HEADINGS[k]); None for a trail of
    one pose (no move yet), ValueError when the last two poses are no such step. Episode.last_move equals it."""
    if len(trail) < 2:
        return None
    d = (np.asarray(trail[-1], float) - np.asarray(trail[-2], float)) / STEP_M
    k = int(np.argmin(np.hypot(*(HEADINGS - d).T)))
    if not np.allclose(HEADINGS[k], d, atol=1e-6):
        raise ValueError(f"the trail's last two poses are no 0.25 m step on a heading: {d * STEP_M}")
    return k


# ------------------------------------------------------------------------------------------------ path follower
def _subgrid(G, r0, r1, c0, c1):
    """robot.OccupancyGrid view of a crop (only what free_graph reads)."""
    s = object.__new__(robot.OccupancyGrid)
    s.res, s.radius, s.margin, s.thr = G.res, G.radius, G.margin, G.thr
    s.origin = np.asarray(G.origin, float) + np.array([c0, r0], float) * G.res
    s.shape = (int(r1 - r0), int(c1 - c0))
    s.plan_free = G.plan_free[r0:r1, c0:c1]
    s.occ = G.occ[r0:r1, c0:c1]
    s.dist = G.dist[r0:r1, c0:c1]
    s._graph = None
    s._node = None
    return s


class _Field:
    """Cost-to-go (graph metres) to one goal cell on a planning grid; next hops from scipy's predecessors."""

    def __init__(self, G, goal_rc, r0, r1, c0, c1, D, pred, node):
        self.G = G
        self.goal_rc = goal_rc
        self.r0, self.r1, self.c0, self.c1 = r0, r1, c0, c1
        self.D, self.pred, self.node = D, pred, node
        self.rc_of = np.argwhere(node >= 0)

    @classmethod
    def build(cls, G, pos, goal):
        from scipy.sparse.csgraph import dijkstra
        R, C = G.shape
        pr, pc = (int(v) for v in G.world_to_cell(np.asarray(pos, float)))
        gr, gc = (int(v) for v in G.world_to_cell(np.asarray(goal, float)))
        for r, c in ((pr, pc), (gr, gc)):
            if not (0 <= r < R and 0 <= c < C) or not G.plan_free[r, c]:
                return None
        m = int(round(CROP_M / G.res))
        boxes = [(max(min(pr, gr) - m, 0), min(max(pr, gr) + m + 1, R), max(min(pc, gc) - m, 0),
                  min(max(pc, gc) + m + 1, C)), (0, R, 0, C)]
        for r0, r1, c0, c1 in boxes:
            sub = _subgrid(G, r0, r1, c0, c1)
            Gs, node = sub.free_graph()
            gn, pn = int(node[gr - r0, gc - c0]), int(node[pr - r0, pc - c0])
            D, pred = dijkstra(Gs, directed=True, indices=gn, return_predecessors=True)
            if np.isfinite(D[pn]):
                return cls(G, (gr, gc), r0, r1, c0, c1, D, pred, node)
            if (r0, r1, c0, c1) == (0, R, 0, C):
                break
        return None

    def value(self, r: int, c: int) -> float:
        rr, cc = r - self.r0, c - self.c0
        if not (0 <= rr < self.r1 - self.r0 and 0 <= cc < self.c1 - self.c0):
            return math.inf
        k = self.node[rr, cc]
        return float(self.D[k]) if k >= 0 else math.inf

    def valid(self, G, pos) -> bool:
        """The field still gives a shortest path from pos's cell on G (computed on G, or the descent path is free)."""
        r, c = (int(v) for v in G.world_to_cell(np.asarray(pos, float)))
        if not np.isfinite(self.value(r, c)):
            return False
        if G is self.G:
            return True
        if not G.plan_free[self.goal_rc]:
            return False
        k = int(self.node[r - self.r0, c - self.c0])
        goal = int(self.node[self.goal_rc[0] - self.r0, self.goal_rc[1] - self.c0])
        pf = G.plan_free
        for _ in range(len(self.rc_of) + 1):
            rr, cc = self.rc_of[k]
            if not pf[rr + self.r0, cc + self.c0]:
                return False
            if k == goal:
                return True
            k = int(self.pred[k])
            if k < 0:
                return False
        return False

    def value_at(self, G, xy) -> float:
        r, c = (int(v) for v in G.world_to_cell(xy))
        return self.value(r, c)

    def best_heading(self, G, pos, goal, excluded=()):
        d_now = self.value_at(G, pos)
        best, best_key = None, None
        for k in range(N_HEADINGS):
            if k in excluded:
                continue
            q = pos + STEP_M * HEADINGS[k]
            dq = self.value_at(G, q)
            if not dq < d_now - 1e-9:
                continue
            if not segment_free(G, pos, q):
                continue
            key = (dq, float(np.hypot(*(q - goal))), k)
            if best_key is None or key < best_key:
                best, best_key = k, key
        return best

    def manoeuvre(self, G, pos, goal, excluded=(), refused_at=None):
        """Shortest heading sequence (breadth first, at most MANOEUVRE_DEPTH steps, each step free on G) that ends
        in a cell of lower cost-to-go than pos's cell; ties by the lowest end value, then the end's distance to the
        goal, then heading order. None when there is none within the limits."""
        d_now = self.value_at(G, pos)
        seen = {(round(float(pos[0]) / MANOEUVRE_KEY_M), round(float(pos[1]) / MANOEUVRE_KEY_M))}
        frontier = [(np.asarray(pos, float), [])]
        for level in range(MANOEUVRE_DEPTH):
            nxt, found = [], None
            for p, seq in frontier:
                # fix of 21 Dec 2026 00:20: a heading refused at a later pose of the sequence is skipped there too
                skip = refused_at.get(_pos_key(p), ()) if (refused_at and level > 0) else ()
                for k in range(N_HEADINGS):
                    if (level == 0 and k in excluded) or k in skip:
                        continue
                    q = p + STEP_M * HEADINGS[k]
                    key = (round(float(q[0]) / MANOEUVRE_KEY_M), round(float(q[1]) / MANOEUVRE_KEY_M))
                    if key in seen:
                        continue
                    vq = self.value_at(G, q)
                    if not np.isfinite(vq) or not segment_free(G, p, q):
                        continue
                    seen.add(key)               # fix of 21 Dec 2026 01:35: only after the move is valid
                    if vq < d_now - 1e-9:
                        cand = (vq, float(np.hypot(*(q - goal))), seq + [k])
                        if found is None or cand[:2] < found[:2]:
                            found = cand
                    nxt.append((q, seq + [k]))
                if len(seen) > MANOEUVRE_NODES:
                    break
            if found is not None:
                return found[2]
            if not nxt or len(seen) > MANOEUVRE_NODES:
                return None
            frontier = nxt
        return None


ESCAPE_STEPS = 8                   # fix 23:50: at most this many escape steps per go_to call


def _escape_heading(G, ep, goal, target):
    """Escape heading from an unplannable drone cell (None when the cell is plannable or no heading helps): a heading
    whose 0.25 m end lies in a plan-free cell, nearest the goal first; otherwise one that strictly shortens the
    distance to target (a fixed plan-free cell chosen at the first escape of the go_to call). Headings refused here
    are skipped. Fix of 21 Dec 2026 01:35: the first version re-aimed at the nearest plan-free cell every step and
    could step over a band narrower than a step and back forever."""
    r, c = (int(v) for v in G.world_to_cell(ep.pos))
    if G.in_bounds((r, c)) and G.plan_free[r, c]:
        return None
    refused = ep.refused_here()
    land, closer = [], []
    d_now = float(np.hypot(*(ep.pos - target))) if target is not None else math.inf
    for k in range(N_HEADINGS):
        if k in refused:
            continue
        q = ep.pos + STEP_M * HEADINGS[k]
        qr, qc = (int(v) for v in G.world_to_cell(q))
        if G.in_bounds((qr, qc)) and G.plan_free[qr, qc]:
            land.append((float(np.hypot(*(q - goal))), k))
        elif target is not None:
            d = float(np.hypot(*(q - target)))
            if d < d_now - 1e-9:
                closer.append((d, float(np.hypot(*(q - goal))), k))
    if land:
        return min(land)[1]
    if closer:
        return min(closer)[2]
    return None


def go_to(ep: Episode, goal, grid_fn=None, max_moves: int | None = None, reach_m: float = REACH_M) -> dict:
    """Fly ep towards goal on the planning grid grid_fn() (default: the online map, unknown = free) with replanning
    (module docstring). Returns dict(status reached|blocked|capped|done, reward, moves, refused, steps, replans)."""
    grid_fn = ep.online.grid if grid_fn is None else grid_fn
    goal = np.asarray(goal, float)[:2]
    out = dict(status=None, reward=0.0, moves=0, refused=0, steps=0, replans=0, manoeuvres=0)

    def stop_reason():
        if ep.done:
            return "done"
        if float(np.hypot(*(ep.pos - goal))) <= reach_m:
            return "reached"
        if max_moves is not None and out["steps"] >= max_moves:
            return "capped"
        return None

    field, escapes, escape_target = None, 0, None
    while True:
        why = stop_reason()
        if why is not None:
            out["status"] = why
            break
        G = grid_fn()
        fresh = False
        if field is None or not field.valid(G, ep.pos):
            field = _Field.build(G, ep.pos, goal)
            out["replans"] += 1
            fresh = True
            if field is None and escapes < ESCAPE_STEPS:
                # fix of 20 Dec 2026 23:50 (twin test: every go_to from an unplannable drone cell was 'blocked' at
                # once): step towards a plan-free cell within W.SNAP_M (true-map checked), then replan
                if escape_target is None:
                    escape_target = W.snap_free(G, ep.pos)
                k = _escape_heading(G, ep, goal, escape_target)
                if k is not None:
                    escapes += 1
                    parts = ep.step_move(k)
                    out["reward"] += parts["total"]
                    out["steps"] += 1
                    out["moves"] += int(parts["moved"])
                    out["refused"] += int(parts["refused_step"])
                    continue
            if field is None:
                out["status"] = "blocked"
                break
        k = field.best_heading(G, ep.pos, goal, ep.refused_here())
        seq = [k] if k is not None else field.manoeuvre(G, ep.pos, goal, ep.refused_here(), ep.refused_at)
        if seq is None:
            if not fresh:
                field = None
                continue
            out["status"] = "blocked"
            break
        out["manoeuvres"] += int(len(seq) > 1)
        for k in seq:
            parts = ep.step_move(k)
            out["reward"] += parts["total"]
            out["steps"] += 1
            out["moves"] += int(parts["moved"])
            out["refused"] += int(parts["refused_step"])
            if parts["refused_step"] or stop_reason() is not None:
                break
    return out


# ------------------------------------------------------------------------------------------------ candidates
def select_candidates(ep: Episode, k: int = N_CAND, exclude=()) -> list:
    """Up to k candidate targets (module docstring), sorted by online path length. Each is a dict: cid, col (index),
    xy (2,), length (online graph m), euclid, unknown (share of path cells unknown), views, gain_deg, finished,
    key (for exclusion)."""
    from scipy.sparse.csgraph import dijkstra
    if ep.done or not ep.ids:
        return []
    G = ep.online.grid()
    Gg, node = G.free_graph()
    pr, pc = (int(v) for v in G.world_to_cell(ep.pos))
    sn = int(node[pr, pc]) if G.in_bounds((pr, pc)) else -1
    if sn < 0:
        # fix of 20 Dec 2026 23:40 (twin test: 'no_candidates' when a scan put an obstacle within 0.30 m of the
        # drone): search from the nearest plan-free cell within W.SNAP_M instead of giving up
        snap = W.snap_free(G, ep.pos)
        if snap is not None:
            pr, pc = (int(v) for v in G.world_to_cell(snap))
            sn = int(node[pr, pc]) if G.in_bounds((pr, pc)) else -1
    if sn < 0:
        return []
    D, pred = dijkstra(Gg, directed=True, indices=sn, return_predecessors=True)
    open_cols = [i for i, cid in enumerate(ep.ids) if len(ep.views[cid]) < W.MAX_VIEWS]
    dcol = np.hypot(ep.centres[:, 0] - ep.pos[0], ep.centres[:, 1] - ep.pos[1])
    # fix of 20 Dec 2026 23:30 (twin test, hybrid ended 'no_candidates' with 23 reachable columns left): the
    # CAND_COLUMNS slots go to the nearest open columns that still yield a candidate, so the loop below walks the
    # open columns by distance and stops once CAND_COLUMNS of them have contributed
    open_cols = sorted(open_cols, key=lambda i: (dcol[i], i))
    ang = np.radians(CAND_BEARINGS_DEG)
    ring = np.array([[r * math.cos(a), r * math.sin(a)] for r in CAND_RADII for a in ang])
    # margins so that a pose within REACH_M of the candidate still keeps the view rule against earlier views
    ring_sep_deg = np.array([W.VIEW_SEP_DEG + math.degrees(math.asin(min(1.0, REACH_M / r)))
                             for r in CAND_RADII for _a in ang])
    R, C = G.shape
    excl = set(exclude)
    pool, used = [], 0
    for i in open_cols:
        cid = ep.ids[i]
        cen = ep.centres[i]
        ev = ep.views[cid]
        P = cen[None, :] + ring
        rc = G.world_to_cell(P)
        inb = (rc[:, 0] >= 0) & (rc[:, 1] >= 0) & (rc[:, 0] < R) & (rc[:, 1] < C)
        P, rc, sep_deg = P[inb], rc[inb], ring_sep_deg[inb]
        ok = G.plan_free[rc[:, 0], rc[:, 1]]
        P, rc, sep_deg = P[ok], rc[ok], sep_deg[ok]
        nid = node[rc[:, 0], rc[:, 1]]
        dd = D[nid]
        ok = np.isfinite(dd) & (np.hypot(P[:, 0] - ep.pos[0], P[:, 1] - ep.pos[1]) > REACH_M)
        b = np.arctan2(P[:, 1] - cen[1], P[:, 0] - cen[0])
        gain = np.full(len(P), 180.0)
        for e in ev:
            ok &= np.hypot(P[:, 0] - e[0], P[:, 1] - e[1]) >= W.VIEW_SEP_M + REACH_M
            g = np.abs(np.degrees(robot.wrap(b - math.atan2(e[1] - cen[1], e[0] - cen[0]))))
            ok &= g >= sep_deg
            gain = np.minimum(gain, g)
        if excl:
            ok &= np.array([(cid, _pos_key(p)) not in excl for p in P], bool)
        if not ok.any():
            continue
        P, rc, nid, dd, gain = P[ok], rc[ok], nid[ok], dd[ok], gain[ok]
        los = _los_many(G, P, cen, ep.own_mask(i))
        if not los.any():
            continue
        P, rc, nid, dd, gain = P[los], rc[los], nid[los], dd[los], gain[los]
        picks = [int(np.argmin(dd))]
        j = int(np.lexsort((dd, -gain))[0])
        if j != picks[0]:
            picks.append(j)
        for j in picks:
            pool.append(dict(cid=cid, col=i, xy=P[j].copy(), node=int(nid[j]), length=float(dd[j]),
                             euclid=float(np.hypot(*(P[j] - ep.pos))), views=len(ev), gain_deg=float(gain[j]),
                             finished=not ep.open[cid], key=(cid, _pos_key(P[j]))))
        used += 1
        if used >= CAND_COLUMNS:
            break
    pool.sort(key=lambda c: (c["length"], c["col"], c["xy"][0], c["xy"][1]))
    pool = pool[:k]
    rc_of = np.argwhere(G.plan_free)
    unk = ep.online.state == W.UNKNOWN
    for c in pool:
        j, n_cells, n_unk = c["node"], 0, 0
        for _ in range(len(rc_of) + 1):
            r, cc = rc_of[j]
            n_cells += 1
            n_unk += int(unk[r, cc])
            if j == sn:
                break
            j = int(pred[j])
            if j < 0:
                break
        c["unknown"] = float(n_unk / n_cells) if n_cells else 0.0
    return pool


def candidate_features(ep: Episode, cands: list, k: int = N_CAND) -> np.ndarray:
    """(k, 8) float32 rows: path / 50, euclid / 50, unknown share, views / 3, gain / 180, finished, remaining budget
    share, padding flag."""
    out = np.zeros((k, CAND_FEATS), np.float32)
    rem = float(max(ep.budget - ep.steps, 0) / ep.budget) if ep.budget > 0 else 0.0
    for i, c in enumerate(cands[:k]):
        out[i] = (min(c["length"] / FEAT_SCALE_M, FEAT_CLIP), min(c["euclid"] / FEAT_SCALE_M, FEAT_CLIP),
                  c["unknown"], c["views"] / W.MAX_VIEWS, c["gain_deg"] / 180.0, float(c["finished"]), rem, 0.0)
    out[len(cands[:k]):, CAND_FEATS - 1] = 1.0
    return out


# ------------------------------------------------------------------------------------------------ observations
def local_map(state, origin, res, pos, n: int = MAP_CELLS, cell: float = MAP_RES) -> np.ndarray:
    """(3, n, n) uint8 planes occupied / free / unknown (0 or 255) of an n x n window of `cell` m centred on pos."""
    pos = np.asarray(pos, float)
    origin = np.asarray(origin, float)
    e = pos[None, :] - n * cell / 2.0 + np.arange(n + 1)[:, None] * cell
    lo = np.floor((e[:-1] - origin) / res).astype(np.int64)
    hi = np.floor((e[1:] - origin) / res - 1e-9).astype(np.int64)
    off = np.arange(int(math.ceil(cell / res)) + 1)
    ci = np.minimum(lo[:, 0, None] + off, hi[:, 0, None])
    ri = np.minimum(lo[:, 1, None] + off, hi[:, 1, None])
    R, C = state.shape
    vr = (ri >= 0) & (ri < R)
    vc = (ci >= 0) & (ci < C)
    S = state[np.clip(ri, 0, R - 1)[:, :, None, None], np.clip(ci, 0, C - 1)[None, None, :, :]]
    S = np.where(vr[:, :, None, None] & vc[None, None, :, :], S, W.OCC)
    m = S.max(axis=(1, 3))
    return (np.stack([m == W.OCC, m == W.FREE, m == W.UNKNOWN]).astype(np.uint8) * 255)


def nav_vector(ep: Episode) -> np.ndarray:
    """(21,) float32: 5 nearest columns with fewer than 3 views (dx/20, dy/20, views/3, reachable flag), then the
    share of columns finished."""
    v = np.zeros(VEC_DIM, np.float32)
    n = len(ep.ids)
    cand = [i for i, cid in enumerate(ep.ids) if len(ep.views[cid]) < W.MAX_VIEWS]
    if cand:
        d = np.hypot(ep.centres[:, 0] - ep.pos[0], ep.centres[:, 1] - ep.pos[1])
        cand = sorted(cand, key=lambda i: (d[i], i))
    for s in range(N_NEAREST):
        if s < len(cand):
            i = cand[s]
            cid = ep.ids[i]
            dx, dy = (ep.centres[i] - ep.pos) / VEC_SCALE
            v[4 * s:4 * s + 4] = (np.clip(dx, -VEC_CLIP, VEC_CLIP), np.clip(dy, -VEC_CLIP, VEC_CLIP),
                                  len(ep.views[cid]) / W.MAX_VIEWS, 1.0 if ep.open[cid] else 0.0)
        else:
            v[4 * s:4 * s + 4] = (0.0, 0.0, 1.0, 0.0)
    v[-1] = float(sum(not ep.open[c] for c in ep.ids) / n) if n else 1.0
    return v


_COUNT_VALUE = np.array([min(255, int(round(MEM_GAIN * math.log2(1 + c)))) for c in range(256)], np.uint8)


class _Memory:
    """Memory features of one episode (NavEnv's memory_features), kept up to date from the poses and views added since
    the last update, so a step costs the same at every point of a flight.
    Visit counts: a world cell is (floor(x / 0.25), floor(y / 0.25)) with the tolerance MEM_EPS, as the revisit term of
    dr_isaac_tune.RevisitNavEnv; every pose of the trail, the start included, is one entry of its cell. A refused step
    adds no pose, so it adds no entry. The value of a cell entered c times is _COUNT_VALUE[c] (255 from c = 247 on).
    window(): the values on local_map's 64 x 64 window. The world cells do not line up with the window's cells, so each
    window cell shows the world cell that its centre lies in (nearest-cell sampling). Both grids have 0.25 m cells, so
    this is one block of 64 x 64 world cells: every world cell of the block is shown once, moved by at most half a cell
    (0.125 m) per axis, and the drone's own cell is at index 31 or 32.
    last: heading of the last move action, refused ones included (None before the first).
    stall(): min(1, steps since the last first view of a reachable column / STALL_STEPS); the steps since the start when
    there was none."""

    def __init__(self, ep: Episode):
        self.ep = ep
        g = ep.true
        hi = np.asarray(g.origin, float) + np.array([g.shape[1], g.shape[0]], float) * float(g.res)
        pad = MAP_CELLS // 2 + 2
        x0, y0 = self.cell(g.origin)
        x1, y1 = self.cell(hi)
        self.x0, self.y0 = x0 - pad, y0 - pad
        self.count = np.zeros((y1 - y0 + 1 + 2 * pad, x1 - x0 + 1 + 2 * pad), np.int32)
        self.value = np.zeros(self.count.shape, np.uint8)
        self.last = None
        self.first_step = 0
        self._viewed = set()
        self._n_trail = self._n_log = 0
        self.update()

    @staticmethod
    def cell(xy) -> tuple:
        return (math.floor(float(xy[0]) / MAP_RES + MEM_EPS), math.floor(float(xy[1]) / MAP_RES + MEM_EPS))

    def update(self) -> None:
        ep = self.ep
        for p in ep.trail[self._n_trail:]:
            x, y = self.cell(p)
            rc = (y - self.y0, x - self.x0)
            self.count[rc] += 1
            self.value[rc] = _COUNT_VALUE[min(int(self.count[rc]), len(_COUNT_VALUE) - 1)]
        self._n_trail = len(ep.trail)
        for cid, _x, _y, step in ep.view_log[self._n_log:]:
            if cid not in self._viewed:
                self._viewed.add(cid)
                if ep.reachable[cid]:
                    self.first_step = int(step)
        self._n_log = len(ep.view_log)

    def window(self) -> np.ndarray:
        """(1, 64, 64) uint8, rows y and columns x as local_map."""
        half = MAP_CELLS // 2
        x, y = self.cell(np.asarray(self.ep.pos, float) + MAP_RES / 2.0)
        r, c = y - half - self.y0, x - half - self.x0
        return self.value[None, r:r + MAP_CELLS, c:c + MAP_CELLS]

    def stall(self) -> float:
        return min(1.0, (self.ep.steps - self.first_step) / STALL_STEPS)

    def vector(self) -> np.ndarray:
        """(9,) float32: last heading (one-hot, zeros before the first move action), stall clock."""
        v = np.zeros(MEM_VEC, np.float32)
        if self.last is not None:
            v[self.last] = 1.0
        v[-1] = self.stall()
        return v


# ------------------------------------------------------------------------------------------------ environments
class _BaseEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, storey=None, levels=W.LEVELS, seed_range=(0, 1000), budget_factor: int = BUDGET_FACTOR,
                 storey_fn=None):
        super().__init__()
        self.fixed_storey = storey
        self.levels = tuple(levels)
        self.seed_range = (int(seed_range[0]), int(seed_range[1]))
        self.budget_factor = int(budget_factor)
        self.storey_fn = storey_fn
        self.ep = None
        self._pending = 0.0

    def _draw(self):
        if self.fixed_storey is not None:
            return self.fixed_storey
        if self.storey_fn is not None:
            return self.storey_fn(self.np_random)
        last = None
        for _ in range(10):
            seed = int(self.np_random.integers(self.seed_range[0], self.seed_range[1]))
            level = self.levels[int(self.np_random.integers(len(self.levels)))]
            try:
                return W.make_storey(seed, level)
            except RuntimeError as exc:          # no valid storey for this seed: draw another
                last = exc
        raise RuntimeError(f"no valid storey drawn: {last}")

    def _start(self, seed, options):
        super().reset(seed=seed)
        options = options or {}
        st = options.get("storey") or self._draw()
        budget = options.get("budget")
        if budget is None:
            budget = self.budget_factor * oracle_steps(st)
        # Isaac plan 2026-12-21, Task 2: options["episode_kwargs"] (true, scan_fn) go to the Episode; none by default
        self.ep = Episode(st, int(budget), **self._episode_options(), **(options.get("episode_kwargs") or {}))
        self._pending = float(self.ep.start_parts["total"])
        return dict(storey_seed=int(st.seed), level=str(st.level), budget=int(budget),
                    start_views=list(self.ep.start_parts["new_views"]))

    def _episode_options(self) -> dict:
        """Options of every Episode of this environment (NavEnv: strategy 5's heading-flag rules); none here."""
        return {}

    def _take_pending(self) -> float:
        p, self._pending = self._pending, 0.0
        return p

    def _flags(self):
        return bool(self.ep.terminated), bool(self.ep.truncated)


def heading_flags(ep: Episode) -> np.ndarray:
    """(8,) float32: 1 when the 0.25 m step on heading k is free on the online map (unknown = free) and was not
    refused at this pose, else 0 (addendum C change 3). Strategy 5 adds two rules, each only when the Episode has it
    on (both off by default; .superpowers/sdd/2026-12-21-drone-isaac-train/s5/BUILD.md):
    - flag_fallback (rule A of diag5/stall.md): when no heading is free on the online map, 1 for every heading not
      refused at this pose, so the mask never allows a refused heading while an untried one is left;
    - no_reverse = K moves (diag5/pockets.md; window added by the review fix, s5/FIX.md), after every other rule: a
      flagged heading whose step ends on the pose before one of the last K moves (Episode.trail[-2] back to
      trail[-K - 1]) is set to 0 while another flagged heading ends on none of these poses; when every flagged heading
      ends on one, only those ending on the pose left longest ago (counted from its last visit) stay 1. K = 1 (True)
      is the first rule: the heading opposite to the last successful move is 0 when another heading is 1. So the drone
      reverses only where that is its only flagged heading, closes a loop of 2 to K + 1 moves only where every flagged
      heading ends on a pose of the window, and leaves a dead end one pose wide the way it came.
    The flags are part of NavEnv's observation and drive the e2e_mask policies' mask, so both follow the rules."""
    G = ep.online.grid()
    refused = ep.refused_here()
    out = np.zeros(N_HEADINGS, np.float32)
    for k in range(N_HEADINGS):
        if k not in refused and segment_free(G, ep.pos, ep.pos + STEP_M * HEADINGS[k]):
            out[k] = 1.0
    if ep.flag_fallback and not out.any():
        for k in range(N_HEADINGS):
            if k not in refused:
                out[k] = 1.0
    window = int(ep.no_reverse)
    if window > 0 and len(ep.trail) > 1 and out.sum() > 1.0:
        recent = np.asarray(ep.trail[-2:-window - 2:-1], float)          # the pose left 1, 2, ... K moves ago
        age = np.full(N_HEADINGS, window + 1)                            # K + 1: on none of them
        for k in np.flatnonzero(out):
            q = ep.pos + STEP_M * HEADINGS[k]
            hit = np.flatnonzero(np.max(np.abs(recent - q), axis=1) < POSE_TOL)
            if len(hit):
                age[k] = int(hit[0]) + 1                                 # the last visit counts
        on = out == 1.0
        out = (on & (age == age[on].max())).astype(np.float32)
    return out


class _Potential:
    """Geodesic metres on the true map from a pose to the nearest viewpoint still worth a view (addendum C change 3):
    candidate cells of reachable columns without a view; once every reachable column has one, candidate cells of open
    columns that keep the separation rule against their earlier views. Fields are cached per view count."""

    def __init__(self, ep: Episode):
        self.ep = ep
        self.cache = {}

    def _targets(self) -> np.ndarray:
        ep = self.ep
        first = [cid for cid in ep.ids if ep.reachable[cid] and not ep.views[cid]]
        rows = []
        if first:
            for cid in first:
                rows.append(ep.cands[cid]["rc"])
        else:
            for cid in ep.ids:
                ev = ep.views[cid]
                if not ep.reachable[cid] or not ep.open[cid] or len(ev) >= W.MAX_VIEWS:
                    continue
                c = ep.cands[cid]
                ok = np.ones(len(c["xy"]), bool)
                for e in ev:
                    ok &= np.hypot(c["xy"][:, 0] - e[0], c["xy"][:, 1] - e[1]) >= W.VIEW_SEP_M
                    b = math.atan2(e[1] - c["centre"][1], e[0] - c["centre"][0])
                    ok &= np.abs(np.degrees(robot.wrap(c["bearing"] - b))) >= W.VIEW_SEP_DEG
                rows.append(c["rc"][ok])
        rows = [r for r in rows if len(r)]
        return np.concatenate(rows) if rows else np.zeros((0, 2), np.int64)

    def field(self):
        ep = self.ep
        key = tuple(len(ep.views[cid]) for cid in ep.ids)
        if key not in self.cache:
            from scipy.sparse.csgraph import dijkstra
            Gg, node = ep.true.free_graph()
            rc = self._targets()
            nid = node[rc[:, 0], rc[:, 1]] if len(rc) else np.zeros(0, np.int64)
            nid = np.unique(nid[nid >= 0])
            D = dijkstra(Gg, directed=True, indices=nid, min_only=True) if len(nid) else None
            self.cache = {key: (D, node)}
        return self.cache[key]

    def metres(self) -> float:
        D, node = self.field()
        if D is None:
            return 0.0
        ep = self.ep
        r, c = (int(v) for v in ep.true.world_to_cell(ep.pos))
        k = int(node[r, c]) if ep.true.in_bounds((r, c)) else -1
        if k < 0:
            snap = W.snap_free(ep.true, ep.pos)
            if snap is None:
                return math.nan
            r, c = (int(v) for v in ep.true.world_to_cell(snap))
            k = int(node[r, c])
        d = float(D[k]) if k >= 0 else math.inf
        return d if math.isfinite(d) else math.nan


def extra_map_channels(ep: Episode, n: int = MAP_CELLS, cell: float = MAP_RES) -> np.ndarray:
    """(2, n, n) uint8 planes on local_map's window (rows y, columns x): cells 1.0-4.0 m from a column with fewer than
    3 views (BIM positions and the drone's own views only), and cells the drone has passed (addendum C change 3)."""
    lo = np.asarray(ep.pos, float) - n * cell / 2.0
    ctr = lo[None, :] + (np.arange(n)[:, None] + 0.5) * cell          # (n, 2): x centres, y centres
    ring = np.zeros((n, n), bool)
    for i, cid in enumerate(ep.ids):
        if len(ep.views[cid]) >= W.MAX_VIEWS:
            continue
        dx = ctr[:, 0][None, :] - ep.centres[i, 0]
        dy = ctr[:, 1][:, None] - ep.centres[i, 1]
        d = np.hypot(dx, dy)
        ring |= (d >= W.VIEW_MIN_M) & (d <= W.VIEW_MAX_M)
    trail = np.zeros((n, n), bool)
    if ep.trail:
        T = np.asarray(ep.trail, float)
        ij = np.floor((T - lo[None, :]) / cell).astype(np.int64)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < n) & (ij[:, 1] >= 0) & (ij[:, 1] < n)
        trail[ij[ok, 1], ij[ok, 0]] = True
    return np.stack([ring, trail]).astype(np.uint8) * 255


class NavEnv(_BaseEnv):
    """Step-level environment for the end-to-end policy: obs {map (3, 64, 64) uint8, vec (21,) float32}, action
    Discrete(9) = 8 headings + stop. Options of addendum C change 3 (defaults keep the first arm unchanged):
    shaping > 0 adds shaping_gamma x potential(s') - potential(s), potential = -shaping x (geodesic metres to the
    nearest viewpoint still worth a view + shaping_count_m x reachable columns without a view); no term on the step
    that ends the episode unless shaping_on_end; heading_flags appends heading_flags() to vec (and the e2e_mask policy
    masks blocked headings with them); stop_action False drops the stop action (the episode ends at completion or at
    the budget); refused_penalty replaces the learner's -0.5 on a refused step; extra_channels adds
    extra_map_channels(); time_feature appends the share of the budget left; fine_channels adds the online map at
    0.1 m in a 6.4 m window (change 3f). memory_features (default off, observations then unchanged) adds the drone's
    memory of its own flight (_Memory): the visit counts of 0.25 m world cells as the last map channel, and the last
    heading (8) and the stall clock (1) as the last entries of vec. ep.reward_total stays the protocol's.
    flag_fallback and no_reverse (strategy 5, default off: spaces, observations and rewards then unchanged) go to every
    Episode of the environment and switch on heading_flags' rules of these names (no_reverse: a window of K moves,
    no_reverse_window); spaces stay the same either way."""

    def __init__(self, storey=None, levels=W.LEVELS, seed_range=(0, 1000), budget_factor: int = BUDGET_FACTOR,
                 storey_fn=None, shaping: float = 0.0, heading_flags: bool = False, stop_action: bool = True,
                 refused_penalty=None, shaping_count_m: float = 0.0, shaping_gamma: float = 1.0,
                 shaping_on_end: bool = False, extra_channels: bool = False, time_feature: bool = False,
                 fine_channels: bool = False, memory_features: bool = False, flag_fallback: bool = False,
                 no_reverse=0):
        super().__init__(storey, levels, seed_range, budget_factor, storey_fn)
        self.shaping = float(shaping)
        self.heading_flags = bool(heading_flags)
        self.stop_action = bool(stop_action)
        self.refused_penalty = None if refused_penalty is None else float(refused_penalty)
        self.shaping_count_m = float(shaping_count_m)
        self.shaping_gamma = float(shaping_gamma)
        self.shaping_on_end = bool(shaping_on_end)
        self.extra_channels = bool(extra_channels)
        self.time_feature = bool(time_feature)
        self.fine_channels = bool(fine_channels)
        self.memory_features = bool(memory_features)
        self.flag_fallback = bool(flag_fallback)
        self.no_reverse = no_reverse_window(no_reverse)
        dim = (VEC_DIM + (N_HEADINGS if self.heading_flags else 0) + (1 if self.time_feature else 0)
               + (MEM_VEC if self.memory_features else 0))
        ch = (3 + (2 if self.extra_channels else 0) + (3 if self.fine_channels else 0)
              + (1 if self.memory_features else 0))
        self.observation_space = spaces.Dict({
            "map": spaces.Box(0, 255, (ch, MAP_CELLS, MAP_CELLS), np.uint8),
            "vec": spaces.Box(-VEC_CLIP, VEC_CLIP, (dim,), np.float32)})
        self.action_space = spaces.Discrete(N_HEADINGS + (1 if self.stop_action else 0))
        self._pot = None
        self._phi = 0.0
        self._mem = None

    def _episode_options(self) -> dict:
        return {"flag_fallback": self.flag_fallback, "no_reverse": self.no_reverse}

    def _obs(self):
        ep = self.ep
        if self._mem is not None:
            self._mem.update()
        parts = [nav_vector(ep)]
        if self.heading_flags:
            parts.append(heading_flags(ep))
        if self.time_feature:
            parts.append(np.array([1.0 - ep.steps / max(ep.budget, 1)], np.float32))
        if self._mem is not None:
            parts.append(self._mem.vector())
        vec = np.concatenate(parts).astype(np.float32) if len(parts) > 1 else parts[0]
        m = local_map(ep.online.state, ep.true.origin, float(ep.true.res), ep.pos)
        if self.extra_channels:
            m = np.concatenate([m, extra_map_channels(ep)])
        if self.fine_channels:
            # change 3f: the same online map at 0.1 m, a 6.4 m window (passages between props show cell by cell)
            m = np.concatenate([m, local_map(ep.online.state, ep.true.origin, float(ep.true.res), ep.pos,
                                             cell=FINE_RES)])
        if self._mem is not None:
            m = np.concatenate([m, self._mem.window()])
        return {"map": m, "vec": vec}

    def potential(self) -> float:
        """-shaping x (geodesic metres to the nearest viewpoint still worth a view + shaping_count_m x reachable
        columns without a view); 0 without shaping."""
        if self.shaping <= 0.0:
            return 0.0
        if self._pot is None or self._pot.ep is not self.ep:
            self._pot = _Potential(self.ep)
        m = self._pot.metres()
        if math.isnan(m):
            return self._phi
        n = sum(1 for c in self.ep.ids if self.ep.reachable[c] and not self.ep.views[c])
        return -self.shaping * (m + self.shaping_count_m * n)

    def reset(self, *, seed=None, options=None):
        info = self._start(seed, options)
        self._pot = None
        self._phi = self.potential()
        self._mem = _Memory(self.ep) if self.memory_features else None
        return self._obs(), info

    def step(self, action):
        a = int(action)
        ep = self.ep
        reward = self._take_pending()
        parts = None
        if not ep.done:
            if self.stop_action and a == N_HEADINGS:
                # addendum C change 2 (user, 20 Dec 2026 22:00): a stop before every reachable column has a valid
                # view costs STOP_PENALTY per reachable column still without one (the free stop let PPO learn to stop)
                missing = sum(1 for c in ep.ids if ep.reachable[c] and not ep.views[c])
                pen = STOP_PENALTY * missing
                ep.reward_total += pen
                reward += pen
                ep.stop()
            else:
                if not 0 <= a < N_HEADINGS:
                    raise ValueError(f"action must be in 0..{self.action_space.n - 1}, got {a}")
                parts = ep.step_move(a)
                if self._mem is not None:
                    self._mem.last = a
                reward += parts["total"]
                if parts["refused_step"] and self.refused_penalty is not None:
                    reward += self.refused_penalty - R_REFUSED
                if self.shaping > 0.0 and (self.shaping_on_end or not ep.done):
                    phi = self.potential()
                    reward += self.shaping_gamma * phi - self._phi
                    self._phi = phi
        term, trunc = self._flags()
        info = {"moved": bool(parts["moved"]) if parts else False,
                "refused": bool(parts["refused_step"]) if parts else False,
                "new_views": list(parts["new_views"]) if parts else []}
        if ep.done:
            info["metrics"] = ep.metrics()
        return self._obs(), float(reward), term, trunc, info


class SelectEnv(_BaseEnv):
    """Decision-level environment for the hybrid policy: obs (16, 8) float32 candidate features, action
    Discrete(16); a step flies to the chosen candidate with go_to on the online map."""

    def __init__(self, storey=None, levels=W.LEVELS, seed_range=(0, 1000), budget_factor: int = BUDGET_FACTOR,
                 storey_fn=None):
        super().__init__(storey, levels, seed_range, budget_factor, storey_fn)
        self.observation_space = spaces.Box(0.0, FEAT_CLIP, (N_CAND, CAND_FEATS), np.float32)
        self.action_space = spaces.Discrete(N_CAND)
        self.cands = []
        self._dead = set()
        self._spent = set()

    def _obs(self):
        ep = self.ep
        self.cands = select_candidates(ep, N_CAND, self._dead | self._spent) if not ep.done else []
        if not ep.done and not self.cands:
            ep.end("no_candidates")
        return candidate_features(ep, self.cands)

    def reset(self, *, seed=None, options=None):
        info = self._start(seed, options)
        self._dead = set()
        self._spent = set()
        return self._obs(), info

    def step(self, action):
        ep = self.ep
        reward = self._take_pending()
        info = {"fallback": False, "status": None, "moves": 0}
        if not ep.done and self.cands:
            a = int(action)
            if a >= len(self.cands):
                a = 0
                info["fallback"] = True
            c = self.cands[a]
            cap = int(math.ceil(DECISION_FACTOR * c["length"] / STEP_M)) + DECISION_EXTRA
            n_views = len(ep.views[c["cid"]])
            res = go_to(ep, c["xy"], max_moves=cap)
            reward += res["reward"]
            info.update(status=res["status"], moves=res["moves"], target=c["cid"])
            if res["status"] == "reached" and len(ep.views[c["cid"]]) == n_views:
                self._spent.add(c["key"])         # reached without a view of its column: not offered again
            if res["moves"] == 0:
                self._dead.add(c["key"])
            else:
                self._dead = set()
        obs = self._obs()
        term, trunc = self._flags()
        if ep.done:
            info["metrics"] = ep.metrics()
        return obs, float(reward), term, trunc, info
