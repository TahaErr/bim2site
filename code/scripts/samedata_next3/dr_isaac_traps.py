"""Trap-state resets for the tuning attempts of dr_isaac_tune.py (config object "traps", attempt a4_traps).

The deterministic policy ends most flights in a 2-cycle, and PPO, which trains on sampled rollouts, hardly ever visits
those states. With traps on, a share of the training episodes starts inside or just before a trap of the deterministic
policy. Validation and test flights do not change: they always start at the storey's start.

Public API:
    find_cycle(keys), CycleWatch, trap_of(keys, last_first, missing, finished, budget_end)
    trap_flight(model, rec, obs, in_steps) -> (row, snapshots), build_library(model_path, pairs, obs, in_steps, out_dir,
        steps, workers) -> document
    library_index(doc) -> {key: trap}, read_library(path)
    TrapNavEnv (dr_isaac_tune.RevisitNavEnv with trap starts), make_env, make_keeper(cfg, out, venv, workers, progress)
    make_train_log(progress), start_term(settings), note(settings, summary)

Rules:
- Flight: one deterministic flight per training storey-draw with the attempt's observation profile
  (dr_policies.E2E_ENV, shaping off, which the observation does not show). Any other storey-draw is refused before a
  flight. Poses are compared after every budget step, so a refused step repeats a pose.
- Cycle: the poses from step s on repeat with a period of at most PERIOD_MAX = 20 for at least CYCLE_MOVES = 100
  steps; the smallest period counts and s is the trap step. The flight ends AFTER_STEPS = 150 steps after the
  detection (later when in_steps needs more). A flight that leaves its cycle before that flies on (counted in
  left_cycles, which therefore covers only the steps flown).
- Cut: "cut" marks a flight ended that way before its budget end. coverage_at_cut is the coverage where the flight
  ended. For a cut flight it is a lower bound and not the policy's deterministic coverage, so it is not comparable with
  a validation figure: a cycle need not last to the budget end. With memory inputs (e2e_mask_mem) the visit counts and
  the budget go on changing the observation, and the policy often leaves the cycle hundreds of steps after the cut.
- Stall: no cycle, the budget ended with a reachable column without a view and at least STALL_STEPS = 200 steps after
  the last first view; the trap step is the step of that view. Other flights have no trap: "finished" (complete),
  "all_viewed" (every reachable column has a view; the flight is stopped there), "no_trap" (still finding columns at
  the budget end).
- Library: <attempt>/traps/traps_<steps>.json, one row per storey-draw (status, trap step, coverage at the trap and at
  the cut, the actions from the start to trap step + in_steps), and traps_<steps>/<key>.snap. A .snap holds the poses
  of the stored sequence and pickles of the Episode at every SNAP_EVERY = 50 steps of the hand-over region. The storey,
  true grid, candidates and sensor are left out of the pickles by reference (persistent ids) and the planning grid is
  computed again from the map, so a snapshot takes a few tens of kB. Each file is written once.
- Reset: on a storey-draw with a trap, with probability share, the episode starts at a uniform step between BEFORE =
  60 steps before the trap step and in_steps after it (within the stored sequence). The last snapshot before that step
  is restored and the remaining stored actions (fewer than 50, except in a test without snapshots) are real Episode
  steps with the real sensor. Restoring gives exactly the state of a replay from the start (tests). The pose is
  checked against the flight's. Replayed steps are not returned by the environment, so PPO sees no reward or
  transition of them. The potential, the memory features and the revisit cells are those of the flight at that step.
  The used budget stays used. The Episode carries strategy 5's heading-flag rules and its last successful move
  (pickled with it, or set again by the replayed steps): a snapshot whose rules differ from the environment's, or
  whose last move differs from the one its trail shows (dr_env.trail_heading), is refused.
- Cap: a trap episode ends after learn_steps environment steps as a truncation (stable-baselines3 bootstraps it like
  the budget end), or at the budget end or completion when that comes first.
- Counts of a trap episode: first_views_after_start = reachable columns that got their first view while learning. It
  includes those that following the stored flight into the trap finds. first_views_beyond_flight = reachable columns
  viewed at its end beyond the number the library's flight had viewed where it ended (and beyond those viewed at the
  hand-over); 0 for an episode that only follows the flight and stays in the trap. This one measures the gain.
- Training statistics: with traps on, the curve has a flag "trap" per episode (1 = trap episode) and the means of the
  updates (episodes, r_mean, l_mean, viewed_share, refused_mean) are over the other episodes only, so they compare with
  attempts without traps. Trap episodes have their own fields (trap_episodes, trap_r_mean, trap_l_mean,
  trap_viewed_share, whose viewed columns include those of the replayed part).
- Refresh: with refresh > 0 the library is built again from the current policy at the first rollout start at or after
  every multiple of refresh steps, by a new CPU pool; its time counts in the training time. If a refresh fails, the
  library in use stays and the error is recorded; a failure of the first build fails the attempt.
"""
from __future__ import annotations

import collections
import copy
import io
import json
import math
import os
import pickle
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dr_isaac_tune as TU  # noqa: E402
import dr_env as E  # noqa: E402
import dr_isaac_train as D  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_train as T  # noqa: E402

FORMAT = "drone-isaac-traps/1"
PERIOD_MAX = 20
CYCLE_MOVES = 100
AFTER_STEPS = 150
STALL_STEPS = E.STALL_STEPS        # 200, the stall clock's full scale
BEFORE = 60
SNAP_EVERY = 50
WORKERS = 14
CAP = "trap_cap"                   # end reason of a trap episode at its learning cap
COVERAGE_TERM = ("coverage_at_cut is the coverage where a library flight ended; for a cut flight (n_cut of them, ended "
                 "after the cycle was detected, before the budget end) it is a lower bound, not the policy's "
                 "deterministic coverage; left_cycles covers only the steps flown")
_SHARED = ("storey", "true", "cands", "scan_fn")     # Episode attributes that belong to the storey record


# ------------------------------------------------------------------------------------------------ detection
class CycleWatch:
    """Cycle detection over a growing pose list: add(key) after every step; found() = (start step, period) of the cycle
    the trail is in now (module docstring), or None."""

    def __init__(self, period_max: int = PERIOD_MAX, moves: int = CYCLE_MOVES):
        self.moves = int(moves)
        self.keys = []
        self.run = [0] * (int(period_max) + 1)

    def add(self, key) -> None:
        keys = self.keys
        n = len(keys)
        for p in range(1, len(self.run)):
            self.run[p] = self.run[p] + 1 if n >= p and keys[n - p] == key else 0
        keys.append(key)

    def found(self):
        last = len(self.keys) - 1
        for p in range(1, len(self.run)):
            if self.run[p] and self.run[p] + p - 1 >= self.moves:
                return last - self.run[p] - p + 1, p
        return None


def find_cycle(keys):
    """(start step, period) of the cycle that the pose list ends in, or None."""
    w = CycleWatch()
    for k in keys:
        w.add(k)
    return w.found()


def trap_of(keys, last_first: int, missing: int, finished: bool, budget_end: bool, cycle=None) -> dict:
    """{status, trap_step, period} of a flight: keys = its poses (index = step), last_first = step of the last first
    view of a reachable column, missing = reachable columns without a view, cycle = found() when it is known already."""
    none = {"trap_step": None, "period": None}
    if finished:
        return dict(none, status="finished")
    if not missing:
        return dict(none, status="all_viewed")
    cycle = find_cycle(keys) if cycle is None else cycle
    if cycle is not None:
        return {"status": "cycle", "trap_step": int(cycle[0]), "period": int(cycle[1])}
    if budget_end and len(keys) - 1 - int(last_first) >= STALL_STEPS:
        return {"status": "stall", "trap_step": int(last_first), "period": None}
    return dict(none, status="no_trap")


# ------------------------------------------------------------------------------------------------ snapshots
def freeze(ep: E.Episode) -> bytes:
    """A compressed pickle of an Episode without its storey record's objects (module docstring)."""
    shared = {id(getattr(ep, k)): k for k in _SHARED if getattr(ep, k) is not None}
    grid = ep.online._grid

    class Pickler(pickle.Pickler):
        def persistent_id(self, obj):
            if grid is not None and obj is grid:
                return "none"                        # computed again from the map when it is asked for
            return shared.get(id(obj))
    buf = io.BytesIO()
    Pickler(buf, protocol=pickle.HIGHEST_PROTOCOL).dump(ep)
    return zlib.compress(buf.getvalue(), 1)


def thaw(data: bytes, like: E.Episode) -> E.Episode:
    """The Episode of freeze() on the storey record of `like` (a fresh Episode of the same storey-draw)."""
    class Unpickler(pickle.Unpickler):
        def persistent_load(self, pid):
            return None if pid == "none" else getattr(like, pid)
    return Unpickler(io.BytesIO(zlib.decompress(data))).load()


# ------------------------------------------------------------------------------------------------ library
def trap_flight(model, rec, obs: str, in_steps: int) -> tuple:
    """(row, snapshot document or None) of one deterministic flight (module docstring)."""
    t0 = time.time()
    env = E.NavEnv(storey=rec.storey, **dict(P.E2E_ENV[obs], shaping=0.0))
    o, _info = env.reset(options={"storey": rec.storey, "episode_kwargs": {"true": rec.true, "scan_fn": rec.scan}})
    ep = env.ep
    watch, poses, actions, snaps = CycleWatch(), [ep.pos.copy()], [], {}
    watch.add(_key(ep.pos))
    n_reach = sum(ep.reachable.values())
    left, held, cut = 0, None, False
    n_log, viewed, last_first = 0, set(), 0
    first_steps = []
    while True:
        for cid, _x, _y, step in ep.view_log[n_log:]:
            if cid not in viewed:
                viewed.add(cid)
                if ep.reachable[cid]:
                    last_first = int(step)
                    first_steps.append(last_first)
        n_log = len(ep.view_log)
        if ep.done or len(first_steps) == n_reach:
            break
        now = watch.found()
        if held is not None and (now is None or now[0] != held[0]):
            left, held = left + 1, None              # the flight left the cycle by itself
        if held is None and now is not None:
            held = (now[0], now[1], ep.steps)
        if held is not None and ep.steps >= max(held[2] + AFTER_STEPS, held[0] + int(in_steps)):
            cut = True
            break
        if ep.steps % SNAP_EVERY == 0:
            snaps[ep.steps] = freeze(ep)
        a = P._action(model, o, True)
        o, *_ = env.step(a)
        actions.append(a)
        poses.append(ep.pos.copy())
        watch.add(_key(ep.pos))
    n_first = len(first_steps)
    got = trap_of(watch.keys, last_first, n_reach - n_first, bool(ep.done and ep.end_reason == "complete"),
                  bool(ep.done and ep.end_reason == "budget"), None if held is None else held[:2])
    trap = got["trap_step"]
    row = {"key": rec.key, "draw": rec.draw, "storey": int(rec.storey_index), **got, "steps_flown": int(ep.steps),
           "budget": int(ep.budget), "columns_reachable": int(n_reach), "columns_viewed": int(n_first),
           "cut": cut, "coverage_at_cut": n_first / n_reach if n_reach else 1.0,
           "coverage_at_trap": None, "left_cycles": int(left),
           "refused": int(ep.refused), "sequence_steps": 0, "actions": None, "snapshots": None}
    doc = None
    if trap is not None:
        # the last stored step leaves at least one step of the budget
        n = min(trap + int(in_steps), int(ep.steps) - int(ep.done))
        lo = max(0, trap - BEFORE)
        base = lo // SNAP_EVERY * SNAP_EVERY
        doc = {"key": rec.key, "poses": np.array(poses[: n + 1]), "snaps": {s: b for s, b in snaps.items()
                                                                            if base <= s <= n}}
        row.update(sequence_steps=int(n), actions="".join(str(a) for a in actions[:n]),
                   coverage_at_trap=sum(s <= trap for s in first_steps) / n_reach)
    row["seconds"] = round(time.time() - t0, 2)
    return row, doc


def _key(pos) -> tuple:
    return (round(float(pos[0]), 3), round(float(pos[1]), 3))


_WORKER = {"path": None, "model": None}


def _init_worker() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"        # the training process may hold the GPU; the flights are on the CPU
    import torch
    torch.set_num_threads(1)


def _flight_task(job) -> dict:
    path, pair, obs, in_steps, snap_dir = job
    if _WORKER["path"] != path:
        _WORKER.update(path=path, model=D._load_model(path))
    row, doc = trap_flight(_WORKER["model"], D.cached_train_storey(*pair), obs, in_steps)
    if doc is not None:
        file = os.path.join(snap_dir, row["key"] + ".snap")
        T.write_new(file, pickle.dumps(doc, protocol=pickle.HIGHEST_PROTOCOL))
        row["snapshots"] = {"file": TU._posix(os.path.abspath(file)), "sha16": T.sha16(file),
                            "steps": sorted(doc["snaps"])}
    return row


def _train_only(keys) -> None:
    allowed = {D.pair_key(p) for p in D.split()["train"]}
    held = {D.pair_key(p) for p in D.held_out()}
    bad = [k for k in keys if k not in allowed or k in held]
    if bad:
        raise ValueError(f"{bad[0]} is not a training storey-draw; the trap library flies the training storey-draws "
                         f"only (refused before any flight)")


def build_library(model_path: str, pairs, obs: str, in_steps: int, out_dir: str, steps: int = 0,
                  workers: int = WORKERS, progress: bool = False) -> dict:
    """Fly the model at model_path on the training storey-draws pairs and write <out_dir>/traps_<steps>.json and its
    snapshot folder once (module docstring); returns the document as written. workers <= 1 flies in this process."""
    pairs = [(str(d), int(st)) for d, st in pairs]
    _train_only(D.pair_key(p) for p in pairs)
    if obs not in TU.OBS_PROFILES:
        raise ValueError(f"obs must be one of {TU.OBS_PROFILES}, got {obs!r}")
    path = os.path.join(out_dir, f"traps_{int(steps)}.json")
    snap_dir = path[:-len(".json")]
    if os.path.exists(path) or os.path.exists(snap_dir):
        raise FileExistsError(f"{path} exists; outputs are never overwritten")
    sha = T.sha16(model_path)
    os.makedirs(snap_dir)
    t0 = time.time()
    jobs = [(os.path.abspath(model_path), p, str(obs), int(in_steps), snap_dir) for p in pairs]
    n_proc = min(int(workers), len(jobs))
    if n_proc <= 1:
        rows = [_flight_task(j) for j in jobs]
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        ex = ProcessPoolExecutor(max_workers=n_proc, initializer=_init_worker,
                                 mp_context=multiprocessing.get_context("spawn"))
        try:
            rows = list(ex.map(_flight_task, jobs))
        finally:
            ex.shutdown(cancel_futures=True)
    traps = [r for r in rows if r["trap_step"] is not None]
    doc = {"format": FORMAT, "steps": int(steps),
           "model": {"file": TU._posix(os.path.abspath(model_path)), "sha16": sha},
           "obs": obs, "set": "train", "keys_sha16": D.list_sha16(pairs), "n_storey_draws": len(rows),
           "counts": dict(sorted(collections.Counter(r["status"] for r in rows).items())), "n_traps": len(traps),
           "rules": {"period_max": PERIOD_MAX, "cycle_moves": CYCLE_MOVES, "after_steps": AFTER_STEPS,
                     "stall_steps": STALL_STEPS, "before": BEFORE, "in_steps": int(in_steps),
                     "snapshot_every": SNAP_EVERY},
           "without_trap": {s: [r["key"] for r in rows if r["status"] == s]
                            for s in ("finished", "all_viewed", "no_trap")},
           "n_cut": sum(r["cut"] for r in rows), "coverage_term": COVERAGE_TERM,
           "coverage_at_cut": float(np.mean([r["coverage_at_cut"] for r in rows])),
           "coverage_at_trap": float(np.mean([r["coverage_at_trap"] for r in traps])) if traps else None,
           "trap_step": float(np.mean([r["trap_step"] for r in traps])) if traps else None,
           "workers": max(1, n_proc), "wall_s": round(time.time() - t0, 1),
           "written": time.strftime("%Y-%m-%d %H:%M:%S"), "flights": rows}
    raw = T.json_bytes(doc)
    T.write_new(path, raw)
    if progress:
        print(f"trap library at {int(steps)} steps: {doc['counts']}, coverage at the cut {doc['coverage_at_cut']:.3f} "
              f"(lower bound, {doc['n_cut']} flights cut), {doc['wall_s']} s with {doc['workers']} workers", flush=True)
    return dict(json.loads(raw), file=TU._posix(os.path.abspath(path)))


def read_library(path: str) -> dict:
    return dict(TU._read_json(path), file=TU._posix(os.path.abspath(path)))


def library_index(doc: dict) -> dict:
    """{storey-draw key: {trap_step, lo, hi, columns_viewed, actions, snapshots (file)}} of the storey-draws with a
    trap: what the training environments need. lo and hi bound the hand-over step, columns_viewed is the flight's
    number of reachable columns with a view where it ended. ValueError for a key outside the training storey-draws."""
    _train_only(r["key"] for r in doc["flights"])
    out = {}
    for r in doc["flights"]:
        if r["trap_step"] is None:
            continue
        lo = max(0, int(r["trap_step"]) - int(doc["rules"]["before"]))
        out[r["key"]] = {"trap_step": int(r["trap_step"]), "lo": lo, "hi": int(r["sequence_steps"]),
                         "columns_viewed": int(r["columns_viewed"]),
                         "actions": [int(c) for c in r["actions"]], "snapshots": r["snapshots"]["file"]}
    return out


# ------------------------------------------------------------------------------------------------ environment
class TrapNavEnv(TU.RevisitNavEnv):
    """dr_isaac_tune.RevisitNavEnv whose episodes on a storey-draw with a trap start, with probability share, at a
    hand-over step of the library's flight and end after learn_steps steps (module docstring). set_traps(index) gives or
    replaces the library (library_index form); without one every episode starts at the storey's start. The draw uses the
    environment's np_random after the storey draw. reset's info carries trap_start for a trap episode, its steps carry
    in_trap, and the last step of every episode carries "trap" (key, has_trap, start (None for an episode from the
    storey's start), learn_steps, first_views_after_start, first_views_beyond_flight (None without a trap start),
    views_after_start, end; module docstring)."""

    def __init__(self, source, share: float, learn_steps: int, **settings):
        super().__init__(source, **settings)
        if not 0.0 <= float(share) < 1.0:
            raise ValueError(f"share must be in [0, 1), got {share}")
        self.share, self.learn_steps = float(share), int(learn_steps)
        self.traps = {}
        self._start_step, self._learned, self._views0, self._has_trap = None, 0, (0, 0), False
        self._flight_views = 0                       # columns_viewed of the library's flight of a trap episode

    def set_traps(self, index: dict) -> None:
        self.traps = dict(index)

    def _views(self) -> tuple:
        ep = self.ep
        return (sum(1 for c in ep.ids if ep.reachable[c] and ep.views[c]), sum(len(v) for v in ep.views.values()))

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        t = None if self.record is None else self.traps.get(self.record.key)
        self._start_step, self._learned, self._has_trap = None, 0, t is not None
        if t is not None and self.np_random.random() < self.share:
            h = int(self.np_random.integers(t["lo"], t["hi"] + 1))
            if h > 0:
                self._hand_over(t, h)
                obs = self._obs()
            self._start_step, self._flight_views = h, int(t["columns_viewed"])
            info["trap_start"] = h
        self._views0 = self._views()
        return obs, info

    def _hand_over(self, t: dict, h: int) -> None:
        """Put the episode in the state of the library's flight after h steps."""
        ep, pose = self.ep, None
        if t["snapshots"] is not None:
            with open(t["snapshots"], "rb") as fh:
                doc = pickle.loads(fh.read())
            if doc["key"] != self.record.key:
                raise RuntimeError(f"{t['snapshots']} holds {doc['key']}, not {self.record.key}")
            pose = doc["poses"][h]
            before = [s for s in doc["snaps"] if s <= h]
            if before:
                ep = thaw(doc["snaps"][max(before)], ep)
                rules = (ep.flag_fallback, ep.no_reverse)
                if rules != (self.flag_fallback, self.no_reverse):
                    raise RuntimeError(f"{t['snapshots']}: the snapshot has the flag rules (flag_fallback, "
                                       f"no_reverse) {rules}, the environment "
                                       f"{(self.flag_fallback, self.no_reverse)}")
        for a in t["actions"][ep.steps:h]:
            ep.step_move(a)
        if ep.done or ep.steps != h or (pose is not None and not np.array_equal(ep.pos, pose)):
            raise RuntimeError(f"{self.record.key}: the replay to step {h} differs from the library's flight")
        if ep.last_move != E.trail_heading(ep.trail):
            raise RuntimeError(f"{self.record.key}: the last successful move {ep.last_move} at step {h} is not the "
                               f"trail's {E.trail_heading(ep.trail)} (a snapshot from before strategy 5?)")
        self.ep = ep
        self._pending = 0.0                          # the start pose's reward belongs to the replayed part
        self._pot = None
        self._phi = self.potential()
        if self._mem is not None:
            self._mem = E._Memory(ep)
            self._mem.last = int(t["actions"][h - 1])
        self._cell = self.cell_of(ep.trail[0])
        self._cells, self.revisits = {self._cell}, 0
        for p in ep.trail[1:]:
            self._enter(p)

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        self._learned += 1
        if self._start_step is not None:
            info["in_trap"] = True
            if not (term or trunc) and self._learned >= self.learn_steps:
                trunc = True
                info["metrics"] = dict(self.ep.metrics(), end_reason=CAP)
        if term or trunc:
            first, views = self._views()
            beyond = None if self._start_step is None else max(0, first - max(self._views0[0], self._flight_views))
            info["trap"] = {"key": None if self.record is None else self.record.key, "has_trap": self._has_trap,
                            "start": self._start_step, "learn_steps": self._learned,
                            "first_views_after_start": first - self._views0[0], "first_views_beyond_flight": beyond,
                            "views_after_start": views - self._views0[1], "end": info["metrics"]["end_reason"]}
        return obs, reward, term, trunc, info


def make_env(arm: str, rank: int = 0, env_kwargs=None, revisit=None, traps=None) -> TrapNavEnv:
    """One TrapNavEnv: dr_isaac_tune.make_env with the trap settings share and learn_steps."""
    kw = D._env_kwargs(arm, env_kwargs)
    kw["source"] = copy.copy(kw["source"])
    return TrapNavEnv(share=traps["share"], learn_steps=traps["learn_steps"], **kw,
                      **dict(TU.REVISIT_DEFAULTS, **(revisit or {})))


# ------------------------------------------------------------------------------------------------ training callback
def make_train_log(progress: bool):
    """dr_train's TrainLog callback with the trap episodes kept apart (module docstring, Training statistics). The means
    of both kinds are computed by TrainLog itself."""
    class TrapTrainLog(type(T._make_callback(False))):
        def __init__(self):
            super().__init__()
            self.curve["trap"] = []

        def _on_step(self) -> bool:
            for info in self.locals.get("infos") or []:
                if info.get("episode") is not None:
                    self.curve["trap"].append(int((info.get("trap") or {}).get("start") is not None))
            return super()._on_step()

        def _means(self, trap: bool) -> dict:
            """TrainLog's record of the rollout over one kind of episode, taken off self.updates again."""
            curve, a = self.curve, self._n_last
            self.curve = {k: [x for x, f in zip(v[a:], curve["trap"][a:]) if bool(f) == trap] for k, v in curve.items()}
            self._n_last = 0
            try:
                super()._on_rollout_end()
            finally:
                self.curve, self._n_last = curve, a
            return self.updates.pop()

        def _on_rollout_end(self) -> None:
            rec, own = self._means(False), self._means(True)
            rec.update({f"trap_{k}": own[k] for k in ("episodes", "r_mean", "l_mean", "viewed_share")})
            self._n_last = len(self.curve["r"])
            self.updates.append(rec)
            if progress:
                print(f"t={rec['t']} wall={rec['wall_s']}s episodes={rec['episodes']} r_mean={rec['r_mean']} "
                      f"viewed_share={rec['viewed_share']}; trap episodes={rec['trap_episodes']} "
                      f"r_mean={rec['trap_r_mean']} viewed_share={rec['trap_viewed_share']}", flush=True)

    return TrapTrainLog()


def make_keeper(cfg: dict, out: str, venv, workers: int = WORKERS, progress: bool = True):
    """SB3 callback of one attempt: build(model) flies the current policy and hands the library to the environments
    (called once before learn and at every refresh), the callback counts the trap episodes, and summary() is the "traps"
    object of train.json. The policies flown are <out>/traps/policy_<steps>.zip."""
    from stable_baselines3.common.callbacks import BaseCallback
    ts = dict(cfg["traps"])
    folder = os.path.join(out, "traps")

    class TrapKeeper(BaseCallback):
        def __init__(self):
            super().__init__(verbose=0)
            self.libraries, self.errors = [], []
            self.next = ts["refresh"] or math.inf
            self.steps = self.trap_steps = 0
            self.trap = {k: [] for k in ("t", "key", "start", "l", "r", "first_views_after_start",
                                         "first_views_beyond_flight", "views_after_start", "end")}
            self.normal_r, self.normal_viewed, self.normal_on_trap = [], [], 0

        def build(self, model) -> None:
            t0, n = time.time(), int(model.num_timesteps)
            os.makedirs(folder, exist_ok=True)
            buf = io.BytesIO()
            model.save(buf)
            path = os.path.join(folder, f"policy_{n}.zip")
            T.write_new(path, buf.getvalue())
            doc = build_library(path, D.split()["train"], cfg["obs"], ts["in_steps"], folder, n, workers, progress)
            venv.env_method("set_traps", library_index(doc))
            self.libraries.append({**{k: doc[k] for k in ("steps", "file", "model", "counts", "n_storey_draws",
                                                          "n_traps", "n_cut", "coverage_at_cut", "coverage_at_trap",
                                                          "trap_step", "workers")},
                                   "sha16": T.sha16(doc["file"]), "wall_s": round(time.time() - t0, 1)})

        def _on_rollout_start(self) -> None:
            if self.num_timesteps < self.next or self.num_timesteps >= int(cfg["total_steps"]):
                return
            while self.next <= self.num_timesteps:
                self.next += ts["refresh"]
            try:
                self.build(self.model)
            except Exception as exc:                 # the library in use stays; recorded in train.json
                self.errors.append({"steps": int(self.num_timesteps), "error": f"{type(exc).__name__}: {exc}"})
                print(f"trap library refresh at {self.num_timesteps} steps failed, the library in use stays: "
                      f"{self.errors[-1]['error']}", flush=True)

        def _on_step(self) -> bool:
            for info in self.locals.get("infos") or []:
                self.steps += 1
                self.trap_steps += int(bool(info.get("in_trap")))
                t = info.get("trap")
                if t is None:
                    continue
                r = float(info["episode"]["r"])
                if t["start"] is None:
                    m = info["metrics"]
                    self.normal_r.append(r)
                    if m["columns_total"]:
                        self.normal_viewed.append(m["columns_viewed"] / m["columns_total"])
                    self.normal_on_trap += int(t["has_trap"])
                    continue
                row = {"t": int(self.num_timesteps), "r": round(r, 4), "l": t["learn_steps"], **t}
                for k, v in self.trap.items():
                    v.append(row[k])
            return True

        def summary(self) -> dict:
            e, n = self.trap, len(self.trap["t"])
            on = n + self.normal_on_trap

            def share(k):
                return float(np.mean([v > 0 for v in e[k]])) if n else None
            return {"settings": ts, "before": BEFORE, "term": start_term(ts), "workers": int(workers),
                    "libraries": self.libraries, "coverage_term": COVERAGE_TERM,
                    "library_wall_s": round(sum(x["wall_s"] for x in self.libraries), 1), "refresh_errors": self.errors,
                    "steps": self.steps, "trap_steps": self.trap_steps,
                    "trap_step_share": self.trap_steps / self.steps if self.steps else None,
                    "episodes_ended": n + len(self.normal_r), "trap_episodes": n,
                    "trap_share_on_storeys_with_a_trap": n / on if on else None,
                    "trap_return_mean": float(np.mean(e["r"])) if n else None,
                    "trap_beyond_flight_share": share("first_views_beyond_flight"),
                    "trap_first_view_after_start_share": share("first_views_after_start"),
                    "trap_view_after_start_share": share("views_after_start"),
                    "other_return_mean": float(np.mean(self.normal_r)) if self.normal_r else None,
                    "other_viewed_share": float(np.mean(self.normal_viewed)) if self.normal_viewed else None,
                    "episodes": e}

    return TrapKeeper()


def start_term(settings: dict) -> str:
    """Where trap episodes start and where validation and test flights start (train.json, record notes, LOG.md)."""
    return (f"these training episodes start up to {BEFORE} steps before or up to {settings['in_steps']} steps inside a "
            f"trap of the policy's own deterministic flight; validation and test flights always start at the storey's "
            f"start")


def note(settings: dict, summary=None) -> str:
    """One line on an attempt's trap-state resets for LOG.md and the record notes: the settings, start_term and, with
    summary (TrapKeeper.summary), what was realised."""
    s = (f"trap-state resets: share {settings['share']:g} of the episodes on storey-draws with a trap, "
         f"{settings['learn_steps']} learning steps each, library refresh "
         f"{settings['refresh'] if settings['refresh'] else 'off'}; {start_term(settings)}")
    if summary:
        libs, n = summary["libraries"], summary["trap_episodes"]
        s += f"; realised: {len(libs)} libraries"
        if libs:
            s += (f" (storey-draws with a trap: {', '.join(str(x['n_traps']) for x in libs)} of "
                  f"{libs[-1]['n_storey_draws']})")
        s += f", {n} trap episodes, {100 * (summary['trap_step_share'] or 0.0):.0f} % of the training steps"
        if n:
            s += (f", more columns viewed than the library's flight in {summary['trap_beyond_flight_share']:.2f} of "
                  f"the trap episodes")
    return s
