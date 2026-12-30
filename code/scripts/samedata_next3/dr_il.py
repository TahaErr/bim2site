"""Imitation then RL for the end-to-end drone arm (research synthesis A7, demonstration-assisted; 21 Dec 2026).

Reported as IL+RL with BC-only (e2e_bc) and DAgger-only (e2e_dagger) rows next to the IL+RL arm (e2e_il). Everything
uses the e2e_mask observation and action settings (NavEnv(**dr_policies.E2E_ENV["e2e_mask"]): 8 headings, no stop,
heading flags at vec[21:29] used as the mask by dr_nets.MaskedMultiInputPolicy, 5 map channels, time feature last)
and the same network (dr_nets.POLICY_KWARGS).

    python -B scripts/samedata/dr_il.py dagger --rounds R --episodes E --workers W [--smoke]
        -> work/out/samedata/drone/models/e2e_bc_seed0.zip (after round 0), e2e_dagger_seed0.zip (after the last
           round), e2e_dagger_seed0_train.json (log); work/out/samedata/drone/il/e2e_dagger_seed0_round<i>.npz (data)
    python -B scripts/samedata/dr_train.py train --policy e2e_il --seed 0
        -> PPO from the e2e_dagger weights with a critic warm-up (dr_train.PROTOCOL["e2e_il"])

Public API:
    GreedyExpert().action(ep) -> int      (heading 0..7 of the greedy baseline at the episode's current state)
    collect(n_episodes, levels, seed_range, policy=None, beta=1.0, rng_seed=0, workers=1, ...) -> dict of arrays
    save_data(data, path), load_data(path), data_path(name)
    new_model(seed), save_model(model, path), actor_parameters(policy), critic_parameters(policy)
    bc_fit(model, data, epochs, lr, batch) -> dict, bc_eval(model, data) -> dict
    dagger(rounds, episodes_per_round, ...) -> dict (the JSON log as written)
    load_policy_weights(model, path), make_actor_warmup(steps)      (used by dr_train.train for e2e_il)

Choices left to the builder (each in the report of 21 Dec 2026):
- Episodes: episode i of a collect call draws its storey (seed in seed_range, below 1000; level) from
  numpy default_rng([rng_seed, i]) as dr_env does (a new draw when make_storey fails), then a torch seed for the
  policy's sampled actions (torch's generator is forked, so the caller's is untouched) and the per-step expert or
  policy draws; DAgger round r uses episodes r x E .. r x E + E - 1, so every round flies new storeys. Workers
  (spawned processes) change no number for expert-only rounds; a policy goes to them as SB3 zip bytes.
- Every visited state is labelled with the expert's heading at that state (DAgger labelling); the executed action is
  the expert's with probability beta, else the policy's sampled action. NavEnv episodes run to completion or the
  budget (max_steps cuts them for smoke runs).
- Behaviour cloning: Adam on the actor's parameters only (features extractor, which the critic shares, policy MLP,
  action head), cross-entropy of the masked policy's distribution (get_distribution, so the heading mask applies),
  shuffled minibatches from numpy default_rng(seed); a label masked by its own state's flags is an error. Defaults
  epochs BC_EPOCHS, lr BC_LR, batch BC_BATCH. Accuracy = argmax of the masked logits equals the label.
- DAgger: round 0 beta 1 (pure expert), round i beta 0.5 ** i; data of all rounds aggregated; each round's fit starts
  from the BC weights (round 0's fit); the policy that collects round i is round i - 1's fit. Saved zips are SB3 PPO
  models with the masked policy and e2e_il's PPO settings (PPO.load works without an environment).
- e2e_il warm start (dr_train.train): the dagger zip's policy weights are copied into the new PPO policy (optimizer
  state not copied); the actor parameters (as above) have requires_grad False until the first rollout end at or after
  actor_warmup steps, so the first PPO updates train only the critic.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts", "cmp728"))

import dr_env as E  # noqa: E402
import dr_nets as N  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_world as W  # noqa: E402

EXPERT_GUARD = 100_000             # decisions without a heading before the expert raises (never a silent hang)
ARM_ENV = "e2e_mask"               # NavEnv settings of every IL arm (dr_policies.E2E_ENV)
TRAIN_SEED_RANGE = (0, 1000)       # training storeys only
IL_DIR = os.path.join(REPO, "work", "out", "samedata", "drone", "il")
DATA_KEYS = ("map", "vec", "action")
MAP_CH = 5
VEC_LEN = E.VEC_DIM + E.N_HEADINGS + 1
BC_EPOCHS = 8
BC_LR = 3e-4
BC_BATCH = 256
EVAL_BATCH = 1024
SMOKE_MAX_STEPS = 32
DAGGER_NAME = "e2e_dagger"
BC_NAME = "e2e_bc"


# ------------------------------------------------------------------------------------------------ expert
class GreedyExpert:
    """Per-episode stateful expert that gives, step by step on a NavEnv episode, the heading the greedy baseline
    (dr_policies.run_greedy: SelectEnv + greedy_choice + dr_env.go_to) would fly next, without changing the episode.

    Target: the greedy choice, i.e. the first candidate of dr_env.select_candidates (sorted by online path) whose
    column is not finished, else row 0, with SelectEnv's exclusions (a candidate reached without a new view of its
    column is spent for the episode; one whose decision made no move is dead until the drone moves). The target is
    kept until it is reached (within dr_env.REACH_M), blocked or capped (SelectEnv.step's cap, ceil(3 x online path /
    0.25) + 8 steps counted from the decision's first step). Heading: go_to's next heading on the online map
    (dr_env._Field best_heading, else the first heading of manoeuvre's sequence, whose later headings follow on the
    next steps, else the escape heading), with go_to's replanning and escape state, so an episode flown with the
    expert's headings alone is go_to's flight.
    Mask: when the choice is masked by the heading flags (dr_env.heading_flags; none is masked when all are blocked),
    the allowed heading with the lowest cost-to-go value of the follower's field at its end (ties: end nearer the
    goal, then heading order; Euclidean distance to the goal alone when there is no field).
    DAgger: after a step that was not the expert's heading (another policy acted, or the mask changed the heading),
    the follower restarts from the drone's pose for the same target (fresh field and escape state, same cap count).
    With no candidate left (greedy would end the episode, 'no_candidates'; NavEnv flies on to its budget) the expert
    takes the allowed heading whose end is nearest the nearest open column's centre (counted in .idle)."""

    def __init__(self):
        self._ep = None

    def _reset(self, ep) -> None:
        self._ep = ep
        self.dead, self.spent = set(), set()
        self._dead_moves = None
        self.target = None
        self._gen = None
        self._rank = None
        self._snap = None
        self._last_refused = False
        self.decisions = self.resyncs = self.masked = self.idle = 0

    # ----- public
    def action(self, ep) -> int:
        """Heading 0..7 for ep's current state (the same answer when asked twice at one state)."""
        if ep is not self._ep:
            self._reset(ep)
        s = self._snap
        if s is not None and s["steps"] == ep.steps:
            return s["k"]
        if ep.done:
            allowed = np.flatnonzero(E.heading_flags(ep) > 0.5)
            return int(allowed[0]) if len(allowed) else 0
        if s is not None:
            followed = self._followed(ep, s)
            if not (followed and s["synced"]):
                self._gen = None
                self.resyncs += int(not followed)
            self._last_refused = ep.refused > s["refused"]
        flags = E.heading_flags(ep)
        k_gen = self._next(ep)
        k, synced = self._choose_allowed(ep, k_gen, flags)
        if not synced:
            self._gen = None
        self._snap = dict(steps=ep.steps, moves=ep.moves, refused=ep.refused, pos=ep.pos.copy(), k=int(k),
                          synced=bool(synced), refused_set=frozenset(ep.refused_here()))
        return int(k)

    # ----- step bookkeeping
    @staticmethod
    def _followed(ep, s) -> bool:
        """True when the one step since the snapshot flew (or was refused on) the heading the expert gave."""
        if ep.steps != s["steps"] + 1:
            return False
        k = s["k"]
        if ep.moves == s["moves"] + 1:
            return bool(np.array_equal(ep.pos, s["pos"] + E.STEP_M * E.HEADINGS[k]))
        if ep.refused == s["refused"] + 1:
            return bool(np.array_equal(ep.pos, s["pos"]) and k in ep.refused_here() and k not in s["refused_set"])
        return False

    # ----- decisions (SelectEnv with greedy_choice)
    def _new_target(self, ep) -> bool:
        if self.dead and ep.moves != self._dead_moves:
            self.dead = set()                     # SelectEnv: dead candidates come back once the drone moved
        cands = E.select_candidates(ep, E.N_CAND, self.dead | self.spent)
        if not cands:
            return False
        c = next((c for c in cands if not c["finished"]), cands[0])
        cap = int(math.ceil(E.DECISION_FACTOR * c["length"] / E.STEP_M)) + E.DECISION_EXTRA
        self.target = dict(cid=c["cid"], xy=np.asarray(c["xy"], float).copy(), key=c["key"], cap=cap,
                           start_steps=ep.steps, start_moves=ep.moves, n_views=len(ep.views[c["cid"]]))
        self.decisions += 1
        return True

    def _close(self, ep, status: str) -> None:
        t = self.target
        if status == "reached" and len(ep.views[t["cid"]]) == t["n_views"]:
            self.spent.add(t["key"])
        if ep.moves == t["start_moves"]:
            self.dead.add(t["key"])
            self._dead_moves = ep.moves
        else:
            self.dead = set()
        self.target = None
        self._gen = None
        self._rank = None

    def _next(self, ep):
        """go_to's next heading towards the current (or a new) target; None when no candidate is left."""
        for _ in range(EXPERT_GUARD):
            if self.target is None and not self._new_target(ep):
                return None
            if self._gen is None:
                self._gen = self._follow(ep, self.target)
            try:
                return int(next(self._gen))
            except StopIteration as stop:
                self._close(ep, stop.value)
        raise RuntimeError(f"GreedyExpert: {EXPERT_GUARD} decisions without a heading (loop guard)")

    @staticmethod
    def _stop_reason(ep, t):
        if ep.done:
            return "done"
        if float(np.hypot(*(ep.pos - t["xy"]))) <= E.REACH_M:
            return "reached"
        if ep.steps - t["start_steps"] >= t["cap"]:
            return "capped"
        return None

    def _follow(self, ep, t):
        """dr_env.go_to(ep, t['xy'], max_moves=cap) as a generator: yields each heading go_to would fly, reads the
        episode after the caller's step, returns go_to's status (reached, blocked, capped, done)."""
        goal = t["xy"]
        field, escapes, escape_target = None, 0, None
        while True:
            why = self._stop_reason(ep, t)
            if why is not None:
                return why
            G = ep.online.grid()
            fresh = False
            if field is None or not field.valid(G, ep.pos):
                field = E._Field.build(G, ep.pos, goal)
                fresh = True
                if field is None and escapes < E.ESCAPE_STEPS:
                    if escape_target is None:
                        escape_target = W.snap_free(G, ep.pos)
                    k = E._escape_heading(G, ep, goal, escape_target)
                    if k is not None:
                        escapes += 1
                        self._rank = None
                        yield k
                        continue
                if field is None:
                    return "blocked"
            k = field.best_heading(G, ep.pos, goal, ep.refused_here())
            seq = [k] if k is not None else field.manoeuvre(G, ep.pos, goal, ep.refused_here(), ep.refused_at)
            if seq is None:
                if not fresh:
                    field = None
                    continue
                return "blocked"
            for k in seq:
                self._rank = field
                yield k
                if self._last_refused or self._stop_reason(ep, t) is not None:
                    break

    # ----- mask
    def _choose_allowed(self, ep, k_gen, flags) -> tuple:
        """(heading, synced): the follower's heading when the mask allows it, else the fallback (module doc)."""
        allowed = [int(k) for k in np.flatnonzero(flags > 0.5)]
        if k_gen is not None and (not allowed or k_gen in allowed):
            return int(k_gen), True
        cand = allowed if allowed else list(range(E.N_HEADINGS))
        if k_gen is None:
            self.idle += 1
            open_i = [i for i, cid in enumerate(ep.ids) if ep.open[cid]]
            if not open_i:
                return cand[0], False
            d = np.hypot(ep.centres[open_i, 0] - ep.pos[0], ep.centres[open_i, 1] - ep.pos[1])
            aim = ep.centres[open_i[int(np.argmin(d))]]
            return min(cand, key=lambda k: (float(np.hypot(*(ep.pos + E.STEP_M * E.HEADINGS[k] - aim))), k)), False
        self.masked += 1
        goal = self.target["xy"]
        G = ep.online.grid()
        field = self._rank

        def key(k):
            q = ep.pos + E.STEP_M * E.HEADINGS[k]
            v = field.value_at(G, q) if field is not None else math.inf
            return (v, float(np.hypot(*(q - goal))), k)
        return min(cand, key=key), False


# ------------------------------------------------------------------------------------------------ data
def _check_range(seed_range) -> tuple:
    lo, hi = int(seed_range[0]), int(seed_range[1])
    if not (TRAIN_SEED_RANGE[0] <= lo < hi <= TRAIN_SEED_RANGE[1]):
        raise ValueError(f"training storeys only: seed_range must lie in [0, 1000), got {seed_range!r}")
    return lo, hi


def _allowed(vec, a: int) -> bool:
    flags = np.asarray(vec)[N.MASK_LO:N.MASK_HI] > 0.5
    return bool(flags[int(a)] or not flags.any())


def _draw_storey(rng, levels, seed_range):
    last = None
    for _ in range(10):
        seed = int(rng.integers(seed_range[0], seed_range[1]))
        level = levels[int(rng.integers(len(levels)))]
        try:
            return W.make_storey(seed, level)
        except RuntimeError as exc:              # no valid storey for this seed: draw another (as dr_env)
            last = exc
    raise RuntimeError(f"no valid storey drawn: {last}")


def _empty() -> dict:
    return {"map": np.zeros((0, MAP_CH, E.MAP_CELLS, E.MAP_CELLS), np.uint8),
            "vec": np.zeros((0, VEC_LEN), np.float32), "action": np.zeros(0, np.int64)}


def _policy_action(policy, obs) -> int:
    a, _state = policy.predict(obs, deterministic=False)
    return int(np.asarray(a).reshape(-1)[0])


def _episode(spec, policy) -> tuple:
    """One NavEnv (e2e_mask settings) episode of collect: (data dict, stats dict)."""
    import torch
    i, levels, seed_range, beta, rng_seed, max_steps = spec
    rng = np.random.default_rng([int(rng_seed), int(i)])
    st = _draw_storey(rng, levels, seed_range)
    torch_seed = int(rng.integers(2 ** 31 - 1))
    t0 = time.time()
    env = E.NavEnv(storey=st, **P.E2E_ENV[ARM_ENV])
    obs, _info = env.reset(options={"storey": st})
    ex = GreedyExpert()
    maps, vecs, acts = [], [], []
    n_exp = n_pol = n_agree = 0
    guard = env.ep.budget + 2
    fork = torch.random.fork_rng(devices=[]) if policy is not None else contextlib.nullcontext()
    with fork:
        if policy is not None:
            torch.manual_seed(torch_seed)
        while not env.ep.done and (max_steps is None or len(acts) < int(max_steps)):
            label = ex.action(env.ep)
            if not _allowed(obs["vec"], label):
                raise RuntimeError(f"expert heading {label} is masked at step {env.ep.steps} (bug)")
            maps.append(obs["map"])
            vecs.append(obs["vec"])
            acts.append(label)
            if policy is None or beta >= 1.0 or (beta > 0.0 and rng.random() < beta):
                a = label
                n_exp += 1
            else:
                a = _policy_action(policy, obs)
                n_pol += 1
                n_agree += int(a == label)
            obs, _r, _te, _tr, _info = env.step(a)
            if len(acts) > guard:
                raise RuntimeError(f"collect: {len(acts)} steps without the episode ending (loop guard)")
    m = env.ep.metrics()
    n = len(acts)
    data = _empty() if n == 0 else {"map": np.stack(maps).astype(np.uint8), "vec": np.stack(vecs).astype(np.float32),
                                    "action": np.asarray(acts, np.int64)}
    stat = {"episode": int(i), "storey_seed": int(st.seed), "level": str(st.level), "budget": int(env.ep.budget),
            "samples": n, "steps": int(m["steps"]), "moves": int(m["moves"]), "refused": int(m["refused"]),
            "columns_viewed": int(m["columns_viewed"]), "columns_reachable": int(m["columns_reachable"]),
            "columns_total": int(m["columns_total"]), "path_m": float(m["path_m"]), "done": bool(m["done"]),
            "end_reason": m["end_reason"], "success": bool(m["success"]), "expert_steps": n_exp, "policy_steps": n_pol,
            "expert_share": float(n_exp / n) if n else None, "policy_agree": float(n_agree / n_pol) if n_pol else None,
            "decisions": int(ex.decisions), "masked": int(ex.masked), "resyncs": int(ex.resyncs),
            "idle": int(ex.idle), "seconds": round(time.time() - t0, 2)}
    return data, stat


def _policy_blob(policy):
    """What a spawned worker needs to rebuild the policy: None, ('path', zip), ('sb3', zip bytes) or ('obj', obj)."""
    if policy is None:
        return None
    if isinstance(policy, str):
        return ("path", policy)
    if hasattr(policy, "save") and hasattr(policy, "policy"):
        buf = io.BytesIO()
        policy.save(buf)
        return ("sb3", buf.getvalue())
    return ("obj", policy)


def _policy_from_blob(blob):
    if blob is None:
        return None
    kind, val = blob
    if kind in ("path", "sb3"):
        from stable_baselines3 import PPO
        return PPO.load(val if kind == "path" else io.BytesIO(val), device="cpu")
    return val


_WORKER = {"policy": None}


def _init_worker(blob) -> None:
    import torch
    torch.set_num_threads(1)
    _WORKER["policy"] = _policy_from_blob(blob)


def _worker_episode(spec) -> tuple:
    return _episode(spec, _WORKER["policy"])


def collect(n_episodes: int, levels=W.LEVELS, seed_range=TRAIN_SEED_RANGE, policy=None, beta: float = 1.0,
            rng_seed: int = 0, workers: int = 1, max_steps=None, stats=None, first_episode: int = 0) -> dict:
    """States visited in n_episodes NavEnv (e2e_mask) episodes on training storeys, acting with the expert with
    probability beta and otherwise with policy (SB3 model, zip path or any object with predict; sampled actions),
    each labelled with GreedyExpert's heading at that state. Returns {map (N, 5, 64, 64) uint8, vec (N, 30) float32,
    action (N,) int64} in episode order; per-episode stats are appended to the list `stats` when given."""
    lo, hi = _check_range(seed_range)
    levels = tuple(levels)
    for v in levels:
        if v not in W.LEVELS:
            raise ValueError(f"unknown level {v!r}")
    beta = float(beta)
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must be in [0, 1], got {beta}")
    if policy is None and beta < 1.0:
        raise ValueError("beta < 1 needs a policy")
    acting = policy if beta < 1.0 else None
    specs = [(int(first_episode) + j, levels, (lo, hi), beta, int(rng_seed), max_steps) for j in range(int(n_episodes))]
    if int(workers) <= 1 or len(specs) <= 1:
        pol = _policy_from_blob(("path", acting)) if isinstance(acting, str) else acting
        results = [_episode(s, pol) for s in specs]
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        ex = ProcessPoolExecutor(max_workers=int(workers), mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=(_policy_blob(acting),))
        try:
            results = list(ex.map(_worker_episode, specs))
        finally:
            ex.shutdown()
    if stats is not None:
        stats.extend(r[1] for r in results)
    parts = [r[0] for r in results if len(r[0]["action"])]
    if not parts:
        return _empty()
    return {k: np.concatenate([p[k] for p in parts]) for k in DATA_KEYS}


def data_path(name: str, data_dir=None) -> str:
    return os.path.join(IL_DIR if data_dir is None else data_dir, f"{name}.npz")


def save_data(data: dict, path: str) -> str:
    """Compressed .npz of map, vec and action, written once ('xb'; FileExistsError when the file exists). Returns
    the first 16 hex digits of the file's sha256."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: np.asarray(data[k]) for k in DATA_KEYS})
    raw = buf.getvalue()
    with open(path, "xb") as fh:
        fh.write(raw)
    return hashlib.sha256(raw).hexdigest()[:16]


def load_data(path: str) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in DATA_KEYS}


# ------------------------------------------------------------------------------------------------ models
def new_model(seed: int = 0, device: str = "cpu"):
    """Untrained SB3 PPO with the masked policy, dr_nets.POLICY_KWARGS and e2e_il's PPO settings on a NavEnv
    (e2e_mask settings; never reset here)."""
    import dr_train as T
    from stable_baselines3 import PPO
    cfg = T.PROTOCOL["e2e_il"]
    kw = dict(T.PPO_KW, **cfg["ppo"])
    env = E.NavEnv(**P.E2E_ENV[ARM_ENV])
    return PPO(cfg["policy"], env, seed=int(seed), device=device, verbose=0, policy_kwargs=cfg["policy_kwargs"], **kw)


def save_model(model, path: str) -> str:
    """SB3 zip of model written once ('xb'); returns the first 16 hex digits of its sha256."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    buf = io.BytesIO()
    model.save(buf)
    raw = buf.getvalue()
    with open(path, "xb") as fh:
        fh.write(raw)
    return hashlib.sha256(raw).hexdigest()[:16]


def _unique(mods) -> list:
    out, seen = [], set()
    for m in mods:
        for p in m.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


def actor_parameters(policy) -> list:
    """Parameters of the actor: features extractor (shared with the critic), policy MLP branch, action head."""
    return _unique([policy.pi_features_extractor, policy.mlp_extractor.policy_net, policy.action_net])


def critic_parameters(policy) -> list:
    """Parameters only the critic uses: value MLP branch and value head."""
    return _unique([policy.mlp_extractor.value_net, policy.value_net])


def load_policy_weights(model, path: str, device: str = "cpu") -> None:
    """Copy the policy weights of the SB3 zip at path into model's policy (same architecture; optimizer untouched)."""
    from stable_baselines3 import PPO
    src = PPO.load(path, device=device)
    model.policy.load_state_dict(src.policy.state_dict())


def make_actor_warmup(warmup_steps: int):
    """SB3 callback: actor parameters frozen (requires_grad False) from the start of training until the first rollout
    end at or after warmup_steps environment steps, so the PPO updates before then train the critic only.
    .unfrozen_at = num_timesteps at the unfreeze (None while frozen)."""
    from stable_baselines3.common.callbacks import BaseCallback

    class ActorWarmup(BaseCallback):
        def __init__(self, steps: int):
            super().__init__(verbose=0)
            self.steps = int(steps)
            self.unfrozen_at = None
            self._params = []

        def _set(self, flag: bool) -> None:
            for p in self._params:
                p.requires_grad_(flag)

        def _on_training_start(self) -> None:
            self._params = actor_parameters(self.model.policy)
            if self.steps > 0:
                self._set(False)
            else:
                self.unfrozen_at = int(self.num_timesteps)

        def _on_rollout_end(self) -> None:
            if self.unfrozen_at is None and self.num_timesteps >= self.steps:
                self._set(True)
                self.unfrozen_at = int(self.num_timesteps)

        def _on_step(self) -> bool:
            return True

        def _on_training_end(self) -> None:
            self._set(True)                  # the saved policy is a plain trainable policy

    return ActorWarmup(warmup_steps)


# ------------------------------------------------------------------------------------------------ behaviour cloning
def _masked_labels(data) -> np.ndarray:
    flags = np.asarray(data["vec"])[:, N.MASK_LO:N.MASK_HI] > 0.5
    a = np.asarray(data["action"], np.int64)
    return ~(flags[np.arange(len(a)), a] | ~flags.any(axis=1))


def _batch(data, idx, device) -> dict:
    import torch
    return {"map": torch.as_tensor(np.asarray(data["map"][idx]), device=device),
            "vec": torch.as_tensor(np.asarray(data["vec"][idx], np.float32), device=device)}


def _check_data(data) -> np.ndarray:
    a = np.asarray(data["action"], np.int64)
    if len(a) == 0:
        raise ValueError("no samples")
    if a.min() < 0 or a.max() >= E.N_HEADINGS:
        raise ValueError("labels must be headings 0..7")
    bad = _masked_labels(data)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} labels are masked by their own state's heading flags")
    return a


def bc_eval(model, data, batch: int = EVAL_BATCH) -> dict:
    """Accuracy (argmax of the masked logits equals the label) and mean cross-entropy of model on data."""
    import torch
    a = _check_data(data)
    pol = model.policy
    pol.set_training_mode(False)
    tot, hit = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(a), int(batch)):
            idx = np.arange(s, min(s + int(batch), len(a)))
            act = torch.as_tensor(a[idx], device=pol.device)
            dist = pol.get_distribution(_batch(data, idx, pol.device))
            tot += float(-dist.log_prob(act).sum())
            hit += int((dist.distribution.logits.argmax(dim=1) == act).sum())
    return {"acc": hit / len(a), "loss": tot / len(a), "n": int(len(a))}


def bc_fit(model, data, epochs: int = BC_EPOCHS, lr: float = BC_LR, batch: int = BC_BATCH, seed=0) -> dict:
    """Behaviour cloning of model's actor on data (module docstring). Returns the final train accuracy and loss
    (bc_eval after the last epoch), the per-epoch running values (history) and the settings."""
    import torch
    a = _check_data(data)
    n = len(a)
    pol = model.policy
    opt = torch.optim.Adam(actor_parameters(pol), lr=float(lr))
    rng = np.random.default_rng(seed)
    hist = []
    pol.set_training_mode(True)
    try:
        for e in range(int(epochs)):
            order = rng.permutation(n)
            tot, hit = 0.0, 0
            for s in range(0, n, int(batch)):
                idx = np.sort(order[s:s + int(batch)])
                act = torch.as_tensor(a[idx], device=pol.device)
                dist = pol.get_distribution(_batch(data, idx, pol.device))
                loss = -dist.log_prob(act).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += float(loss.detach()) * len(idx)
                hit += int((dist.distribution.logits.argmax(dim=1) == act).sum())
            hist.append({"epoch": e + 1, "loss": tot / n, "acc": hit / n})
    finally:
        pol.set_training_mode(False)
    final = bc_eval(model, data)
    return {"acc": final["acc"], "loss": final["loss"], "history": hist, "n": int(n), "epochs": int(epochs),
            "lr": float(lr), "batch": int(batch)}


# ------------------------------------------------------------------------------------------------ DAgger
def dagger(rounds: int, episodes_per_round: int, levels=W.LEVELS, seed_range=TRAIN_SEED_RANGE,
           epochs: int = BC_EPOCHS, lr: float = BC_LR, batch: int = BC_BATCH, workers: int = 1, seed: int = 0,
           out_dir=None, data_dir=None, max_steps=None, progress: bool = False) -> dict:
    """BC on the greedy expert, then DAgger (module docstring). Writes, once each, e2e_bc_seed<S>.zip after round 0,
    e2e_dagger_seed<S>.zip after the last round and e2e_dagger_seed<S>_train.json into out_dir (default the models
    folder), and e2e_dagger_seed<S>_round<i>.npz into data_dir (default work/out/samedata/drone/il). Every output is
    checked before any episode; returns the log as written."""
    import dr_train as T
    rounds, episodes = int(rounds), int(episodes_per_round)
    if rounds < 1 or episodes < 1:
        raise ValueError("rounds and episodes_per_round must be at least 1")
    lo, hi = _check_range(seed_range)
    levels = tuple(levels)
    out_dir = T.MODELS if out_dir is None else out_dir
    data_dir = IL_DIR if data_dir is None else data_dir
    bc_path = T.model_paths(BC_NAME, seed, out_dir)[0]
    dag_path, log_path = T.model_paths(DAGGER_NAME, seed, out_dir)
    dpaths = [data_path(f"{DAGGER_NAME}_seed{int(seed)}_round{i}", data_dir) for i in range(rounds)]
    for p in [bc_path, dag_path, log_path] + dpaths:
        if os.path.exists(p):
            raise FileExistsError(f"{p} exists; outputs are never overwritten")
    t0 = time.time()
    model = new_model(seed)
    agg, bc_state, recs, data_recs, models = None, None, [], [], {}
    betas = [1.0 if i == 0 else 0.5 ** i for i in range(rounds)]
    for i, beta in enumerate(betas):
        tr = time.time()
        stats = []
        d = collect(episodes, levels, (lo, hi), policy=None if i == 0 else model, beta=beta, rng_seed=seed,
                    workers=workers, max_steps=max_steps, stats=stats, first_episode=i * episodes)
        sha = save_data(d, dpaths[i])
        data_recs.append({"round": i, "path": dpaths[i].replace("\\", "/"), "sha16": sha,
                          "samples": int(len(d["action"]))})
        before = bc_eval(model, d) if i > 0 and len(d["action"]) else None
        agg = d if agg is None else {k: np.concatenate([agg[k], d[k]]) for k in DATA_KEYS}
        if i > 0:
            model.policy.load_state_dict(bc_state)
        fit = bc_fit(model, agg, epochs, lr, batch, seed=[int(seed), i])
        if i == 0:
            bc_state = copy.deepcopy(model.policy.state_dict())
            models[BC_NAME] = {"path": bc_path.replace("\\", "/"), "sha16": save_model(model, bc_path)}
        n_s = int(len(d["action"]))
        n_e = sum(s["expert_steps"] for s in stats)
        n_p = sum(s["policy_steps"] for s in stats)
        agree = sum((s["policy_agree"] or 0.0) * s["policy_steps"] for s in stats)
        recs.append({"round": i, "beta": beta, "episodes": episodes, "first_episode": i * episodes,
                     "samples": n_s, "samples_total": int(len(agg["action"])),
                     "expert_share": float(n_e / n_s) if n_s else None,
                     "policy_agree": float(agree / n_p) if n_p else None,
                     "new_data_before_fit": before, "fit": fit, "episode_stats": stats,
                     "wall_s": round(time.time() - tr, 1)})
        if progress:
            print(f"round {i}: beta {beta:.4g}, {n_s} new samples ({len(agg['action'])} total), fit acc "
                  f"{fit['acc']:.3f} loss {fit['loss']:.3f}, {time.time() - t0:.0f} s", flush=True)
    models[DAGGER_NAME] = {"path": dag_path.replace("\\", "/"), "sha16": save_model(model, dag_path)}
    log = {"format": "drone-il/1", "method": "BC on GreedyExpert, then DAgger (research synthesis A7)",
           "seed": int(seed), "rounds": recs, "data": data_recs, "models": models,
           "settings": {"rounds": rounds, "episodes_per_round": episodes, "betas": betas, "levels": list(levels),
                        "seed_range": [lo, hi], "epochs": int(epochs), "lr": float(lr), "batch": int(batch),
                        "workers": int(workers), "max_steps": max_steps, "env": dict(P.E2E_ENV[ARM_ENV]),
                        "policy_class": N.MaskedMultiInputPolicy.__name__,
                        "features_extractor": N.POLICY_KWARGS["features_extractor_class"].__name__,
                        "net_arch": N.POLICY_KWARGS["net_arch"], "ppo_in_zip": T._ppo_params(model),
                        "refit": "each round from the BC weights on all data so far",
                        "policy_actions": "sampled (deterministic=False)"},
           "wall_s": round(time.time() - t0, 1), "versions": T._versions(), "code_sha16": T.code_hashes()}
    raw = T.json_bytes(log)
    T.write_new(log_path, raw)
    return json.loads(raw)


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Drone autonomy: BC and DAgger on the greedy expert (IL arms)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dagger", help="BC (round 0) then DAgger rounds; saves e2e_bc and e2e_dagger")
    d.add_argument("--rounds", type=int, required=True, help="rounds including round 0 (pure expert)")
    d.add_argument("--episodes", type=int, required=True, help="episodes per round")
    d.add_argument("--workers", type=int, default=1)
    d.add_argument("--smoke", action="store_true",
                   help=f"1 epoch, episodes cut at {SMOKE_MAX_STEPS} steps, low level; output in il/smoke_<time>")
    d.add_argument("--epochs", type=int, default=None, help=f"BC epochs per round (default {BC_EPOCHS})")
    d.add_argument("--lr", type=float, default=BC_LR)
    d.add_argument("--batch", type=int, default=BC_BATCH)
    d.add_argument("--levels", default=None, help="comma list (default all three levels)")
    d.add_argument("--max-steps", type=int, default=None, help="cut each episode after this many steps")
    d.add_argument("--out-dir", default=None, help="models and log (default work/out/samedata/drone/models)")
    d.add_argument("--data-dir", default=None, help="npz data (default work/out/samedata/drone/il)")
    args = ap.parse_args(argv)
    import dr_train as T
    levels = None if args.levels is None else tuple(v.strip() for v in args.levels.split(",") if v.strip())
    if args.smoke:
        out_dir = args.out_dir or os.path.join(IL_DIR, "smoke_" + time.strftime("%Y%m%d_%H%M%S"))
        if T._same_dir(out_dir, T.MODELS):
            raise SystemExit("--smoke never writes into the models folder; give another --out-dir")
        data_dir = args.data_dir or out_dir
        epochs = 1 if args.epochs is None else args.epochs
        max_steps = SMOKE_MAX_STEPS if args.max_steps is None else args.max_steps
        levels = ("low",) if levels is None else levels
    else:
        out_dir, data_dir = args.out_dir, args.data_dir
        epochs = BC_EPOCHS if args.epochs is None else args.epochs
        max_steps = args.max_steps
        levels = W.LEVELS if levels is None else levels
    try:
        log = dagger(args.rounds, args.episodes, levels=levels, epochs=epochs, lr=args.lr, batch=args.batch,
                     workers=args.workers, out_dir=out_dir, data_dir=data_dir, max_steps=max_steps, progress=True)
    except FileExistsError as exc:
        raise SystemExit(str(exc))
    last = (log.get("rounds") or [{}])[-1]
    print(f"dr_il dagger: {len(log.get('rounds') or [])} rounds, {last.get('samples_total')} samples, last fit "
          f"{(last.get('fit') or {}).get('acc')} -> {T.MODELS if out_dir is None else out_dir}")


if __name__ == "__main__":
    main()
