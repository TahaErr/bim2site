"""Drone autonomy policies (plan Task 3): oracle, greedy, hybrid and end-to-end runners on one storey.

Plan docs/superpowers/plans/2026-12-20-drone-autonomy.md (Task 3); protocol addendum C
docs/superpowers/specs/2026-12-20-lockin-protocol-addC.md (section 10) and its change 1 (one training seed). Built on
dr_world.py (Task 1) and dr_env.py (Task 2), imported and never edited.

Public API (plan frame metres):
    run_oracle(storey, budget=None) -> dict
    run_greedy(storey, budget=None) -> dict
    run_hybrid(storey, model, budget=None, deterministic=True) -> dict
    run_e2e(storey, model, budget=None, deterministic=True) -> dict
    run_policy(policy, storey, model=None, budget=None, deterministic=True) -> dict
    greedy_choice(obs) -> int, result_of(ep, policy, **extra) -> dict
    Every runner also takes episode_kwargs=None: extra keyword arguments of the dr_env.Episode it flies (Isaac plan
    2026-12-21, Task 2: true and scan_fn); None flies the plain Episode as before.

Every runner flies one dr_env.Episode on the storey's true grid (W.true_grid, so dr_twin's TwinWorld can put its
reference map there) with the budget 4 x dr_env.oracle_steps unless one is given, and returns Episode.metrics() plus
policy, decisions, path ([x, y] per pose, start first), views ({column id: [[x, y], ...]}), view_log ([column id,
x, y, step]) and the lock fields of LOCK_KEYS (fix round, below); plain Python types only.

Lock fields (fix round of the task-3 review). NavEnv's observation does not change after a refused step (no move, so
no scan, the same map patch and the same goal vector), so a deterministic end-to-end policy that is refused once
repeats the refused heading until the budget ends. Every runner therefore records each budget step (watch_steps wraps
the Episode's step_move on the instance; dr_env is not edited) and reports:
- trailing_refused: refused steps at the end of the episode since its last move (all at the final pose);
- repeat_refused: refused steps on a heading already refused at that pose earlier in the episode;
- stuck: the episode ended by the budget and its last step repeated a heading refused before in that final run of
  refused steps (so at least 2 trailing refused steps). For a deterministic end-to-end policy any refusal before the
  last step makes stuck True and trailing_refused equal to refused.
SelectEnv policies (greedy, hybrid) cannot lock this way: a decision without a move marks its target dead, which
changes the next observation, and go_to never repeats a heading refused at the drone's pose.

Choices the plan left to the builder (each listed in the task-3 report):
- Greedy (baseline) and hybrid share dr_env.SelectEnv: the same 16 candidate targets, the same online-map path
  follower (go_to with replanning) and the same guards (a target reached without a new view of its column is not
  offered again; one whose decision made no move is skipped until the drone moves). Only the choice differs. Greedy
  takes the first row whose column is not finished (rows are sorted by online path length, so this is the nearest
  unfinished column's shortest-path viewpoint); when every real row is finished it takes row 0. "Finished" is
  dr_env's flag (Episode.open, judged on the true map), the same flag the hybrid sees as a feature and the end-to-end
  policy sees as its reachable flag, so no policy has information the others lack.
- Hybrid and end-to-end act with the model's deterministic action (stable-baselines3 predict(deterministic=True)),
  the convention of stable-baselines3's evaluate_policy; deterministic=False samples instead. A deterministic
  end-to-end lock is reported by the lock fields; whether the held-out end-to-end arm stays deterministic or samples
  is the user's decision before Task 5 (task-3 report, Fix round).
- Oracle (upper bound, true map known, motion planned on the true grid): the column order is the TSP tour of
  dr_env.oracle_steps (robot.plan_order over the start and each column's nearest valid viewpoint by true-graph path).
  In that order it flies to each column and keeps taking views of it until the column is finished; each target is
  the column's candidate viewpoint (dr_env.view_candidates) with the shortest true-graph path from the drone among
  those that keep the view rule against earlier views with a margin for the 0.25 m arrival tolerance (1.25-3.75 m
  from the centre, 1.25 m and 30 deg + asin(0.25 / d) from each earlier view), else among those that keep it
  without the margin. A target reached without a new view of its column is not tried again. After the tour, columns
  still open are served nearest first; with no target left the episode ends (no_candidates).
- Every loop ends: each decision either uses budget steps or removes a target for good; a loop guard raises
  RuntimeError (never a silent hang) if that ever failed.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts", "cmp728"))

import dr_env as E  # noqa: E402
import dr_world as W  # noqa: E402
import robot  # noqa: E402

IL_ARMS = ("e2e_bc", "e2e_dagger", "e2e_il")      # 21 Dec 2026: imitation then RL (dr_il.py, synthesis A7)
LATER = ("e2e_mask_long", "e2e_mask_ms")             # changes 3e and 3f
POLICIES = ("oracle", "greedy", "hybrid", "e2e", "e2e_shaped", "e2e_mask", "hybrid_res") + IL_ARMS + LATER
LEARNED = ("hybrid", "e2e", "e2e_shaped", "e2e_mask", "hybrid_res") + IL_ARMS + LATER
PREREG = ("oracle", "greedy", "hybrid", "e2e")       # the pre-registered arms (the eval default)
# NavEnv settings of each end-to-end arm (addendum C change 3: shaped arm with heading flags)
E2E_ENV = {"e2e": {}, "e2e_shaped": {"shaping": 0.1, "heading_flags": True},
           "e2e_mask": dict(shaping=0.1, heading_flags=True, stop_action=False, refused_penalty=-0.05,
                            shaping_count_m=8.0, shaping_gamma=0.995, shaping_on_end=True, extra_channels=True,
                            time_feature=True)}
E2E_ENV.update({arm: dict(E2E_ENV["e2e_mask"]) for arm in IL_ARMS})   # the IL arms fly e2e_mask's settings
E2E_ENV["e2e_mask_long"] = dict(E2E_ENV["e2e_mask"])                  # change 3e: e2e_mask continued
E2E_ENV["e2e_mask_ms"] = dict(E2E_ENV["e2e_mask"], fine_channels=True)  # change 3f: plus a 0.1 m map window
# Change 5, amendment 2 (21 Dec 2026): visit counts, last heading and stall clock; trained in Isaac Sim only. It is a
# profile for run_e2e and no name in POLICIES or LEARNED, because dr_isaac nav flies the 40 held-out storey-draws with
# every name listed there. A tuned model reaches them only through the one-shot tool dr_isaac_heldout (e2e_isaac_ft).
E2E_ENV["e2e_mask_mem"] = dict(E2E_ENV["e2e_mask_long"], memory_features=True)
# Strategy 5 (.superpowers/sdd/2026-12-21-drone-isaac-train/s5/BUILD.md): e2e_mask_mem plus two heading-flag rules of
# dr_env.heading_flags, rule A of diag5/stall.md (flag_fallback) and no return to the poses of the last NR_WINDOW
# moves while another flagged heading goes elsewhere (no_reverse, diag5/pockets.md; the review fix s5/FIX.md widened
# it from the immediate back step, which left loops of period 4 and 6). Same spaces, so an e2e_mask_mem model flies
# it as it is; out of POLICIES and LEARNED for the same reason as e2e_mask_mem.
NR_WINDOW = 8
E2E_ENV["e2e_mask_mem_nr"] = dict(E2E_ENV["e2e_mask_mem"], flag_fallback=True, no_reverse=NR_WINDOW)
LOCK_KEYS = ("trailing_refused", "repeat_refused", "stuck")    # fix round: lock fields of every result
FEAT_FINISHED = 5                  # dr_env.candidate_features column of the finished flag
FEAT_PADDING = 7                   # ... and of the padding flag
ORACLE_LIMIT_FACTOR = 2.0          # first dijkstra pass bounded at factor * (nearest column + 4 m) + extra
ORACLE_LIMIT_EXTRA = 2.0
GUARD_PER_STEP = 600               # loop guard: decisions per budget step (a pose has at most 12 x 48 candidates)


# ------------------------------------------------------------------------------------------------ results
def result_of(ep, policy: str, **extra) -> dict:
    """Episode.metrics() plus policy, path, views and view_log (plain Python types), then extra."""
    out = ep.metrics()
    out["policy"] = str(policy)
    out["path"] = [[float(p[0]), float(p[1])] for p in ep.trail]
    out["views"] = {cid: [[float(p[0]), float(p[1])] for p in ep.views[cid]] for cid in ep.ids}
    out["view_log"] = [[str(c), float(x), float(y), int(s)] for c, x, y, s in ep.view_log]
    out.update(extra)
    return out


def watch_steps(ep) -> list:
    """Record every budget step of ep from now on: (heading, moved, repeat), repeat = refused on a heading already
    refused at that pose. Wraps ep.step_move on the instance (dr_env's class is untouched); returns the live list."""
    log = []
    inner = ep.step_move

    def step_move(heading):
        k = int(heading)
        seen = k in ep.refused_here()
        parts = inner(heading)
        if parts["moved"] or parts["refused_step"]:
            log.append((k, bool(parts["moved"]), bool(parts["refused_step"]) and seen))
        return parts

    ep.step_move = step_move
    return log


def lock_fields(ep, log) -> dict:
    """trailing_refused, repeat_refused and stuck (module docstring) of an episode watched from its start."""
    if len(log) != ep.steps:
        raise RuntimeError(f"step log has {len(log)} entries for {ep.steps} budget steps (a step bypassed it)")
    tail = []
    for k, moved, _rep in reversed(log):
        if moved:
            break
        tail.append(k)
    tail.reverse()
    stuck = ep.end_reason == "budget" and len(tail) >= 2 and tail[-1] in tail[:-1]
    return {"trailing_refused": len(tail), "repeat_refused": int(sum(r for _k, _m, r in log)), "stuck": bool(stuck)}


def _budget(storey, budget) -> int:
    return int(E.BUDGET_FACTOR * E.oracle_steps(storey)) if budget is None else int(budget)


def _action(model, obs, deterministic: bool) -> int:
    a, _state = model.predict(obs, deterministic=deterministic)
    return int(np.asarray(a).reshape(-1)[0])


# ------------------------------------------------------------------------------------------------ greedy and hybrid
def greedy_choice(obs) -> int:
    """First candidate row (sorted by online path) whose column is not finished; row 0 when there is none."""
    obs = np.asarray(obs)
    for i in range(obs.shape[0]):
        if obs[i, FEAT_PADDING] < 0.5 and obs[i, FEAT_FINISHED] < 0.5:
            return i
    return 0


def _select_run(storey, choose, policy: str, budget, episode_kwargs=None, **extra) -> dict:
    env = E.SelectEnv(storey=storey)
    opts = {"storey": storey}
    if budget is not None:
        opts["budget"] = int(budget)
    if episode_kwargs:
        opts["episode_kwargs"] = dict(episode_kwargs)
    obs, _info = env.reset(options=opts)
    log = watch_steps(env.ep)
    guard = GUARD_PER_STEP * (env.ep.budget + 1)
    n = 0
    while not env.ep.done:
        obs, _r, _term, _trunc, _info = env.step(int(choose(obs)))
        n += 1
        if n > guard:
            raise RuntimeError(f"{policy}: {n} decisions without the episode ending (loop guard)")
    return result_of(env.ep, policy, decisions=n, **lock_fields(env.ep, log), **extra)


def run_greedy(storey, budget=None, episode_kwargs=None) -> dict:
    """Baseline: nearest unfinished column's viewpoint on the online map (module docstring)."""
    return _select_run(storey, greedy_choice, "greedy", budget, episode_kwargs)


def run_hybrid(storey, model, budget=None, deterministic: bool = True, episode_kwargs=None) -> dict:
    """Hybrid: the PPO selector (MlpPolicy on SelectEnv's (16, 8) features) picks each target; go_to flies it."""
    return _select_run(storey, lambda obs: _action(model, obs, deterministic), "hybrid", budget, episode_kwargs,
                       deterministic=bool(deterministic))


# ------------------------------------------------------------------------------------------------ end-to-end
def run_e2e(storey, model, budget=None, deterministic: bool = True, arm: str = "e2e", episode_kwargs=None) -> dict:
    """End-to-end: the PPO policy (MultiInputPolicy on NavEnv's map patch and goal vector) gives every step; arm picks
    the NavEnv settings (E2E_ENV) and names the result."""
    env = E.NavEnv(storey=storey, **E2E_ENV[arm])
    opts = {"storey": storey}
    if budget is not None:
        opts["budget"] = int(budget)
    if episode_kwargs:
        opts["episode_kwargs"] = dict(episode_kwargs)
    obs, _info = env.reset(options=opts)
    log = watch_steps(env.ep)
    guard = env.ep.budget + 2
    n = 0
    while not env.ep.done:
        obs, _r, _term, _trunc, _info = env.step(_action(model, obs, deterministic))
        n += 1
        if n > guard:
            raise RuntimeError(f"e2e: {n} steps without the episode ending (loop guard)")
    return result_of(env.ep, arm, decisions=n, **lock_fields(env.ep, log), deterministic=bool(deterministic))


# ------------------------------------------------------------------------------------------------ oracle
def _oracle_order(ep) -> list:
    """Column indices in the TSP order of dr_env.oracle_steps (start + each column's nearest viewpoint)."""
    true = ep.true
    _G, node = true.free_graph()
    s_rc = tuple(int(v) for v in true.world_to_cell(ep.pos))
    D0 = true.dijkstra([s_rc])[0][0]
    vps, cols = [], []
    for j, cid in enumerate(ep.ids):
        rc = ep.cands[cid]["rc"]
        if len(rc) == 0:
            continue
        dd = D0[node[rc[:, 0], rc[:, 1]]]
        k = int(np.argmin(dd))
        if np.isfinite(dd[k]):
            vps.append((int(rc[k, 0]), int(rc[k, 1])))
            cols.append(j)
    if not vps:
        return []
    cells = [s_rc] + vps
    D, _ = true.dijkstra(cells)
    nid = np.array([node[r, c] for r, c in cells])
    Dm = D[:, nid]
    Dm = np.minimum(Dm, Dm.T)
    order = robot.plan_order(Dm, np.isfinite(Dm[0]))
    return [cols[k - 1] for k in order[1:]]


def _spacing_mask(xy, bearing, centre, earlier, margin: bool) -> np.ndarray:
    """Candidates that keep the view rule against the earlier views (with the arrival margin when margin)."""
    m = np.ones(len(xy), bool)
    if margin:
        d = np.hypot(xy[:, 0] - centre[0], xy[:, 1] - centre[1])
        m &= (d >= W.VIEW_MIN_M + E.REACH_M) & (d <= W.VIEW_MAX_M - E.REACH_M)
        sep_deg = W.VIEW_SEP_DEG + np.degrees(np.arcsin(np.minimum(1.0, E.REACH_M / np.maximum(d, 1e-9))))
        sep_m = W.VIEW_SEP_M + E.REACH_M
    else:
        sep_deg, sep_m = W.VIEW_SEP_DEG, W.VIEW_SEP_M
    for e in earlier:
        m &= np.hypot(xy[:, 0] - e[0], xy[:, 1] - e[1]) >= sep_m
        be = math.atan2(e[1] - centre[1], e[0] - centre[0])
        m &= np.abs(np.degrees(robot.wrap(bearing - be))) >= sep_deg
    return m


def _oracle_target(ep, cols, spent):
    """(column index, xy, (cid, node id), true-graph metres) of the next target among cols, or None."""
    from scipy.sparse.csgraph import dijkstra
    if not cols:
        return None
    true = ep.true
    G, node = true.free_graph()
    r, c = (int(v) for v in true.world_to_cell(ep.pos))
    if not true.in_bounds((r, c)) or node[r, c] < 0:
        return None
    dmin = min(float(np.hypot(*(ep.centres[j] - ep.pos))) for j in cols)
    lim = ORACLE_LIMIT_FACTOR * (dmin + W.VIEW_MAX_M) + ORACLE_LIMIT_EXTRA
    for limit in (lim, np.inf):
        D = dijkstra(G, directed=True, indices=int(node[r, c]), limit=limit)
        best = None
        for j in cols:
            cid = ep.ids[j]
            cand = ep.cands[cid]
            xy, rc, b = cand["xy"], cand["rc"], cand["bearing"]
            if len(xy) == 0:
                continue
            nid = node[rc[:, 0], rc[:, 1]]
            dd = D[nid]
            base = np.isfinite(dd) & (np.hypot(xy[:, 0] - ep.pos[0], xy[:, 1] - ep.pos[1]) > E.REACH_M)
            if spent.get(cid):
                base &= ~np.isin(nid, np.fromiter(spent[cid], np.int64))
            m = base
            for margin in (True, False):
                m = base & _spacing_mask(xy, b, cand["centre"], ep.views[cid], margin)
                if m.any():
                    break
            if not m.any():
                continue
            idx = np.flatnonzero(m)
            k = int(idx[np.argmin(dd[idx])])
            key = (float(dd[k]), j, k)
            if best is None or key < best[0]:
                best = (key, j, xy[k].copy(), (cid, int(nid[k])), float(dd[k]))
        if best is not None:
            return best[1:]
    return None


def run_oracle(storey, budget=None, episode_kwargs=None) -> dict:
    """Upper bound: true map known, TSP column order, motion planned on the true grid (module docstring)."""
    ep = E.Episode(storey, _budget(storey, budget), **(episode_kwargs or {}))
    log = watch_steps(ep)
    true = ep.true

    def grid_fn():
        return true

    spent = {}
    targets = 0
    guard = GUARD_PER_STEP * (ep.budget + 1) + 10 * sum(len(ep.cands[c]["xy"]) for c in ep.ids)
    for i in _oracle_order(ep) + [None]:
        while not ep.done:
            if i is not None:
                if not ep.open[ep.ids[i]]:
                    break
                cols = [i]
            else:
                cols = [j for j, cid in enumerate(ep.ids) if ep.open[cid]]
            t = _oracle_target(ep, cols, spent)
            if t is None:
                break
            _j, xy, (cid, nid), dist = t
            n0 = len(ep.views[cid])
            cap = int(math.ceil(E.DECISION_FACTOR * dist / E.STEP_M)) + E.DECISION_EXTRA
            E.go_to(ep, xy, grid_fn=grid_fn, max_moves=cap)
            targets += 1
            if len(ep.views[cid]) == n0:
                spent.setdefault(cid, set()).add(nid)
            if targets > guard:
                raise RuntimeError(f"oracle: {targets} targets without the episode ending (loop guard)")
        if ep.done:
            break
    if not ep.done:
        ep.end("no_candidates")
    return result_of(ep, "oracle", decisions=targets, **lock_fields(ep, log))


# ------------------------------------------------------------------------------------------------ dispatch
def run_policy(policy: str, storey, model=None, budget=None, deterministic: bool = True,
               episode_kwargs=None) -> dict:
    if policy == "oracle":
        return run_oracle(storey, budget, episode_kwargs)
    if policy == "greedy":
        return run_greedy(storey, budget, episode_kwargs)
    if policy not in LEARNED:
        raise ValueError(f"policy must be one of {POLICIES}, got {policy!r}")
    if model is None:
        raise ValueError(f"policy {policy} needs a model")
    if episode_kwargs:
        return runner(policy)(storey, model, budget, deterministic, episode_kwargs=episode_kwargs)
    return runner(policy)(storey, model, budget, deterministic)


def runner(policy: str):
    """fn(storey, model, budget, deterministic, episode_kwargs=None) of a learned policy."""
    if policy in ("hybrid", "hybrid_res"):
        return run_hybrid
    if policy in E2E_ENV:
        return lambda storey, model, budget=None, deterministic=True, episode_kwargs=None: run_e2e(
            storey, model, budget, deterministic, arm=policy, episode_kwargs=episode_kwargs)
    raise ValueError(f"policy must be one of {LEARNED}, got {policy!r}")
