"""Drone autonomy training and evaluation CLI (plan Task 3).

Plan docs/superpowers/plans/2026-12-20-drone-autonomy.md (Task 3); protocol addendum C
docs/superpowers/specs/2026-12-20-lockin-protocol-addC.md (section 10) with change 1
docs/superpowers/specs/2026-12-20-lockin-protocol-addC-change1.md (one training seed, 0, per learned policy).

    python -B scripts/samedata/dr_train.py train --policy hybrid|e2e --seed 0
        -> work/out/samedata/drone/models/<policy>_seed<S>.zip and <policy>_seed<S>_train.json
    python -B scripts/samedata/dr_train.py eval --out NAME [--workers N]
        -> work/out/samedata/drone/NAME.json (per policy, seed, level and held-out storey the metrics; summary)

Protocol values (addendum C): PPO of stable-baselines3 with its defaults except n_steps 1024 and batch 256;
end-to-end MultiInputPolicy on dr_env.NavEnv, 2,000,000 environment steps with 8 parallel environments; hybrid
MlpPolicy on dr_env.SelectEnv, 100,000 decisions; training storeys are procedural seeds below 1000 at the three
density levels; held-out storeys seeds 1000-1049 per level, the same for every policy; paired differences per
held-out storey (hybrid - greedy, e2e - greedy, hybrid - e2e) in columns viewed and path length, mean and 95 %
bootstrap over storeys (2,000 resamples, seed 0). Outputs are written once ("xb"); the protocol folder takes only
protocol settings (other step counts, environment counts or seeds need --out-dir elsewhere).

Choices the plan left to the builder (each listed in the task-3 report):
- Hybrid trains with 4 parallel environments (the plan fixes 8 only for the end-to-end policy): with n_steps 1024
  that gives 25 PPO iterations in 100,000 decisions instead of 13 with 8.
- Parallel environments are stable-baselines3 SubprocVecEnv (spawn), wrapped in VecMonitor; PPO(seed=S) seeds the
  network and environment k with S + k. Training runs on the CPU (the plan: GPU not needed).
- Training storeys: the environment draws a seed in [0, 1000) and a level as dr_env does. The end-to-end policy
  keeps a drawn storey for further episodes until episodes on it have used E2E_REUSE_STEPS = 500 environment steps
  (a reset on a kept storey costs about 0.01 s against about 1 s for a new one, while a step costs about 5 ms; so
  short early episodes, for instance a stop after a few steps, do not spend the training time on resets, and
  episodes of 500 steps or more each get a new storey). The hybrid draws a new storey every episode.
- Train log: per episode (time step, return, length, columns viewed, columns, refused steps, end reason) and per PPO
  iteration (time step, wall time, episodes, mean return and length, viewed share, refused, train losses).
- Evaluation: every policy flies each held-out storey once (learned policies with deterministic actions, see
  dr_policies); rows are written per policy, seed, level and storey; the summary gives per policy, seed and level
  the mean and SD over storeys, and the paired differences of addendum C per level. Workers (spawned processes) do
  not change any number: every episode is deterministic.
- Fix round (task-3 review): rows and the summary carry dr_policies.LOCK_KEYS (trailing_refused, repeat_refused,
  stuck; the group mean of stuck is the share of locked episodes), so a deterministic end-to-end lock shows in the
  numbers. With --stochastic each learned episode first seeds torch with sample_seed(policy, seed, level, storey
  seed), recorded in the row, so sampled runs are reproducible and workers still change no number. Which end-to-end
  arm is the main one (deterministic with locks reported, or sampled) is the user's decision before Task 5.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import io
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts", "cmp728"))
sys.path.insert(0, os.path.join(REPO, "scripts", "isaac"))

import dr_env as E  # noqa: E402
import dr_nets as N  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_residual as R  # noqa: E402
import dr_world as W  # noqa: E402

# ------------------------------------------------------------------------------------------------ protocol
E2E_REUSE_STEPS = 500
PROTOCOL = {
    "e2e": {"steps": 2_000_000, "n_envs": 8, "policy": "MultiInputPolicy", "env": "NavEnv",
            "reuse_steps": E2E_REUSE_STEPS},
    "hybrid": {"steps": 20_000, "n_envs": 4, "policy": "MlpPolicy", "env": "SelectEnv", "reuse_steps": 0},
    # addendum C change 3 (21 Dec 2026): potential-based shaping 0.1 per geodesic metre, heading flags, entropy 0.01
    "e2e_shaped": {"steps": 3_000_000, "n_envs": 10, "policy": "MultiInputPolicy", "env": "NavEnv",
                   "reuse_steps": E2E_REUSE_STEPS, "ppo": {"ent_coef": 0.01}},
    # second new arm (research workflow of 21 Dec 2026): heading masking, count-corrected discounted shaping, no stop,
    # refused backstop -0.05, ring and trail channels, time left, small 3 x 3 encoder
    "e2e_mask": {"steps": 4_000_000, "n_envs": 8, "policy": N.MaskedMultiInputPolicy, "env": "NavEnv",
                 "reuse_steps": E2E_REUSE_STEPS, "policy_kwargs": N.POLICY_KWARGS,
                 "ppo": {"gamma": 0.995, "gae_lambda": 0.95, "ent_coef": 0.01, "n_epochs": 4, "n_steps": 512,
                         "batch_size": 1024}},
    # change 3c: hybrid selector starting at the greedy choice (greedy prior + zero-initialised residual head)
    "hybrid_res": {"steps": 60_000, "n_envs": 5, "policy": R.ResidualSelectorPolicy, "env": "SelectEnv",
                   "reuse_steps": 0, "policy_kwargs": R.POLICY_KWARGS,
                   "ppo": {"n_steps": 256, "batch_size": 256, "learning_rate": 1e-4, "ent_coef": 0.0}},
    # 21 Dec 2026, imitation then RL (dr_il.py, research synthesis A7): e2e_mask's environment and network, PPO from
    # the e2e_dagger weights ("init", models/e2e_dagger_seed<S>.zip) with the actor frozen for the first
    # "actor_warmup" steps (critic warm-up)
    "e2e_il": {"steps": 1_500_000, "n_envs": 8, "policy": N.MaskedMultiInputPolicy, "env": "NavEnv",
               "reuse_steps": E2E_REUSE_STEPS, "policy_kwargs": N.POLICY_KWARGS,
               "ppo": {"gamma": 0.995, "gae_lambda": 0.95, "ent_coef": 0.003, "n_epochs": 4, "n_steps": 512,
                       "batch_size": 1024, "learning_rate": 1e-4, "clip_range": 0.1},
               "init": "e2e_dagger", "actor_warmup": 100_000},
    # change 3e (21 Dec 2026): e2e_mask continued from its 4,000,000-step weights (actor and critic), 4,000,000 more
    # steps with 16 environments, levels drawn low 0.2, mid 0.3, high 0.5 (high density was the weakest on validation)
    "e2e_mask_long": {"steps": 4_000_000, "n_envs": 16, "policy": N.MaskedMultiInputPolicy, "env": "NavEnv",
                      "reuse_steps": E2E_REUSE_STEPS, "policy_kwargs": N.POLICY_KWARGS,
                      "ppo": {"gamma": 0.995, "gae_lambda": 0.95, "ent_coef": 0.01, "n_epochs": 4, "n_steps": 512,
                              "batch_size": 1024},
                      "init": "e2e_mask", "actor_warmup": 0, "level_weights": (0.2, 0.3, 0.5)},
    # change 3f (21 Dec 2026): e2e_mask with a second, 0.1 m map window (fine_channels), from scratch, 5,000,000 steps,
    # 16 environments, levels low 0.2, mid 0.3, high 0.5 (high density failed in tight passages on validation)
    "e2e_mask_ms": {"steps": 5_000_000, "n_envs": 16, "policy": N.MaskedMultiInputPolicy, "env": "NavEnv",
                    "reuse_steps": E2E_REUSE_STEPS, "policy_kwargs": N.POLICY_KWARGS,
                    "ppo": {"gamma": 0.995, "gae_lambda": 0.95, "ent_coef": 0.01, "n_epochs": 4, "n_steps": 512,
                            "batch_size": 1024},
                    "level_weights": (0.2, 0.3, 0.5)},
}
PPO_KW = {"n_steps": 1024, "batch_size": 256}
TRAIN_SEEDS = (0,)                 # addendum C change 1
TRAIN_SEED_RANGE = (0, 1000)
EVAL_STOREYS = range(1000, 1050)
N_BOOT = 2000
BOOT_SEED = 0
COMPARISONS = (("hybrid", "greedy"), ("e2e", "greedy"), ("hybrid", "e2e"))
PAIRED_METRICS = ("columns_viewed", "path_m")
ROW_KEYS = tuple(E.METRIC_KEYS) + ("moves", "views_total", "columns_reachable", "budget", "completed", "end_reason",
                                   "done", "reward_total", "known_frac", "decisions") + tuple(P.LOCK_KEYS)
SUMMARY_KEYS = tuple(E.METRIC_KEYS) + ("moves", "views_total", "completed", "reward_total") + tuple(P.LOCK_KEYS)
PROTOCOL_REF = ("docs/superpowers/specs/2026-12-20-lockin-protocol-addC.md (sha256 b89d3140a901) + "
                "2026-12-20-lockin-protocol-addC-change1.md")
CODE = ("dr_world.py", "dr_env.py", "dr_policies.py", "dr_train.py", "dr_nets.py", "dr_residual.py", "dr_il.py")
DRONE = os.path.join(REPO, "work", "out", "samedata", "drone")
MODELS = os.path.join(DRONE, "models")
PLAIN = re.compile(r"[A-Za-z0-9_-]+")


# ------------------------------------------------------------------------------------------------ small helpers
def sha16(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def code_hashes() -> dict:
    return {n: sha16(os.path.join(HERE, n)) for n in CODE}


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    return x


def json_bytes(obj) -> bytes:
    return (json.dumps(_jsonable(obj), indent=1, allow_nan=False) + "\n").encode("utf-8")


def write_new(path: str, data: bytes) -> None:
    with open(path, "xb") as fh:
        fh.write(data)


def log_line(text: str) -> None:
    import paths
    paths.log_line(text)


def parse_ints(text: str) -> list:
    """'1000-1049' (inclusive) or '5,7,9' (or a mix) -> list of ints."""
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(-?\d+)-(-?\d+)", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if b < a:
                raise ValueError(f"empty range {part!r}")
            out += list(range(a, b + 1))
        else:
            out.append(int(part))
    return out


def _same_dir(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _versions() -> dict:
    import gymnasium
    import stable_baselines3
    import torch
    return {"stable_baselines3": stable_baselines3.__version__, "gymnasium": gymnasium.__version__,
            "torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0]}


# ------------------------------------------------------------------------------------------------ environments
class RepeatStoreys:
    """storey_fn for dr_env's environments: draws (seed in seed_range, level) with the environment's np_random in the
    order dr_env uses, and keeps the drawn storey for later episodes until `used` (environment steps flown on it,
    counted by the environment) reaches reuse_steps; reuse_steps 0 draws a new storey every episode. Picklable."""

    def __init__(self, levels=W.LEVELS, seed_range=TRAIN_SEED_RANGE, reuse_steps: int = 0, level_weights=None):
        self.levels = tuple(levels)
        self.seed_range = (int(seed_range[0]), int(seed_range[1]))
        self.reuse_steps = max(0, int(reuse_steps))
        # change 3e: optional level weights (None keeps the uniform draw and its random number order)
        self.level_weights = None if level_weights is None else tuple(float(w) for w in level_weights)
        if self.level_weights is not None and (len(self.level_weights) != len(self.levels)
                                               or abs(sum(self.level_weights) - 1.0) > 1e-9):
            raise ValueError("level_weights must give one weight per level and sum to 1")
        self.used = 0
        self._st = None

    def __call__(self, rng):
        if self._st is None or self.used >= self.reuse_steps:
            last = None
            for _ in range(10):
                seed = int(rng.integers(self.seed_range[0], self.seed_range[1]))
                if self.level_weights is None:
                    level = self.levels[int(rng.integers(len(self.levels)))]
                else:
                    level = self.levels[int(np.searchsorted(np.cumsum(self.level_weights), rng.random(),
                                                            side="right").clip(0, len(self.levels) - 1))]
                try:
                    self._st = W.make_storey(seed, level)
                    break
                except RuntimeError as exc:        # no valid storey for this seed: draw another
                    last = exc
            else:
                raise RuntimeError(f"no valid storey drawn: {last}")
            self.used = 0
        return self._st

    def describe(self) -> dict:
        return {"levels": list(self.levels), "seed_range": list(self.seed_range), "reuse_steps": self.reuse_steps,
                "level_weights": None if self.level_weights is None else list(self.level_weights)}


def _env_kwargs(policy: str, env_kwargs) -> dict:
    kw = dict(P.E2E_ENV.get(policy, {}))
    kw.update(env_kwargs or {})
    if kw.get("storey") is None and kw.get("storey_fn") is None:
        kw["storey_fn"] = RepeatStoreys(W.LEVELS, TRAIN_SEED_RANGE, PROTOCOL[policy]["reuse_steps"],
                                        PROTOCOL[policy].get("level_weights"))
    return kw


class _CountSteps:
    """Mixin: step() adds one to the environment's RepeatStoreys' used count (storey_fn_ref), then steps."""

    storey_fn_ref = None

    def step(self, action):
        if self.storey_fn_ref is not None:
            self.storey_fn_ref.used += 1
        return super().step(action)


class TrainNavEnv(_CountSteps, E.NavEnv):
    """dr_env.NavEnv counting steps for its RepeatStoreys (training only)."""


class TrainSelectEnv(_CountSteps, E.SelectEnv):
    """dr_env.SelectEnv counting steps for its RepeatStoreys (training only)."""


_TRAIN_ENVS = {"NavEnv": TrainNavEnv, "SelectEnv": TrainSelectEnv}


def make_env(policy: str, rank: int = 0, env_kwargs=None):
    """One training environment: NavEnv (e2e) or SelectEnv (hybrid), counting steps for its RepeatStoreys. rank is
    unused (seeding is the VecEnv's)."""
    if policy not in PROTOCOL:
        raise ValueError(f"policy must be one of {tuple(PROTOCOL)}, got {policy!r}")
    kw = _env_kwargs(policy, env_kwargs)
    env = _TRAIN_ENVS[PROTOCOL[policy]["env"]](**kw)
    fn = kw.get("storey_fn")
    env.storey_fn_ref = fn if isinstance(fn, RepeatStoreys) else None
    return env


def make_vec(policy: str, n_envs: int, vec: str = "subproc", env_kwargs=None):
    """VecMonitor over n_envs environments in subprocesses (spawn) or in this process (vec='dummy')."""
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
    fns = [functools.partial(make_env, policy, i, env_kwargs) for i in range(int(n_envs))]
    if vec == "subproc":
        venv = SubprocVecEnv(fns, start_method="spawn")
    elif vec == "dummy":
        venv = DummyVecEnv(fns)
    else:
        raise ValueError(f"vec must be subproc or dummy, got {vec!r}")
    return VecMonitor(venv)


def _describe_env(policy: str, env_kwargs) -> dict:
    kw = _env_kwargs(policy, env_kwargs)
    out = {"class": PROTOCOL[policy]["env"], "budget_factor": int(kw.get("budget_factor", E.BUDGET_FACTOR))}
    if kw.get("storey") is not None:
        st = kw["storey"]
        out["storey"] = {"fingerprint": W.storey_fingerprint(st), "level": st.level, "seed": int(st.seed)}
    fn = kw.get("storey_fn")
    if fn is not None:
        out["storey_fn"] = fn.describe() if hasattr(fn, "describe") else repr(fn)
    return out


# ------------------------------------------------------------------------------------------------ training
def _make_callback(progress: bool):
    from stable_baselines3.common.callbacks import BaseCallback

    class TrainLog(BaseCallback):
        def __init__(self):
            super().__init__(verbose=0)
            self.t0 = time.time()
            self.curve = {"t": [], "r": [], "l": [], "viewed": [], "columns": [], "refused": [], "end": []}
            self.updates = []
            self._n_last = 0

        def _on_step(self) -> bool:
            for info in self.locals.get("infos") or []:
                ep = info.get("episode")
                if ep is None:
                    continue
                m = info.get("metrics") or {}
                c = self.curve
                c["t"].append(int(self.num_timesteps))
                c["r"].append(round(float(ep["r"]), 4))
                c["l"].append(int(ep["l"]))
                c["viewed"].append(m.get("columns_viewed"))
                c["columns"].append(m.get("columns_total"))
                c["refused"].append(m.get("refused"))
                c["end"].append(m.get("end_reason"))
            return True

        def _train_stats(self) -> dict:
            return {k[6:]: float(v) for k, v in self.logger.name_to_value.items() if k.startswith("train/")}

        def _on_rollout_start(self) -> None:
            if self.updates and "train" not in self.updates[-1]:
                tv = self._train_stats()
                if tv:
                    self.updates[-1]["train"] = tv

        def _on_rollout_end(self) -> None:
            c, a = self.curve, self._n_last
            r, ln = c["r"][a:], c["l"][a:]
            share = [v / n for v, n in zip(c["viewed"][a:], c["columns"][a:]) if v is not None and n]
            ref = [v for v in c["refused"][a:] if v is not None]
            rec = {"t": int(self.num_timesteps), "wall_s": round(time.time() - self.t0, 1), "episodes": len(r),
                   "r_mean": float(np.mean(r)) if r else None, "l_mean": float(np.mean(ln)) if ln else None,
                   "viewed_share": float(np.mean(share)) if share else None,
                   "refused_mean": float(np.mean(ref)) if ref else None}
            self._n_last = len(c["r"])
            self.updates.append(rec)
            if progress:
                print(f"t={rec['t']} wall={rec['wall_s']}s episodes={rec['episodes']} r_mean={rec['r_mean']} "
                      f"viewed_share={rec['viewed_share']}", flush=True)

        def _on_training_end(self) -> None:
            self._on_rollout_start()

    return TrainLog()


def _ppo_params(model) -> dict:
    cr = model.clip_range(1.0) if callable(model.clip_range) else model.clip_range
    lr = model.learning_rate(1.0) if callable(model.learning_rate) else model.learning_rate
    return {"n_steps": int(model.n_steps), "batch_size": int(model.batch_size), "n_epochs": int(model.n_epochs),
            "gamma": float(model.gamma), "gae_lambda": float(model.gae_lambda), "clip_range": float(cr),
            "learning_rate": float(lr), "ent_coef": float(model.ent_coef), "vf_coef": float(model.vf_coef),
            "max_grad_norm": float(model.max_grad_norm), "normalize_advantage": bool(model.normalize_advantage),
            "n_params": int(sum(p.numel() for p in model.policy.parameters()))}


def model_paths(policy: str, seed: int, out_dir: str = MODELS) -> tuple:
    return (os.path.join(out_dir, f"{policy}_seed{int(seed)}.zip"),
            os.path.join(out_dir, f"{policy}_seed{int(seed)}_train.json"))


def train(policy: str, seed: int, out_dir: str = MODELS, total_steps=None, n_envs=None, vec=None, env_kwargs=None,
          device: str = "cpu", progress: bool = True, checkpoint_every=None, init_path=None,
          actor_warmup=None) -> dict:
    """PPO training of one learned policy; writes <policy>_seed<S>.zip and <policy>_seed<S>_train.json once into
    out_dir and returns the train log (as written). None values take the protocol settings. An arm with "init"
    (e2e_il) starts from the policy weights of <init>_seed<S>.zip in out_dir (or init_path) and keeps its actor frozen
    until actor_warmup steps (protocol "actor_warmup" by default; dr_il.make_actor_warmup)."""
    if policy not in PROTOCOL:
        raise ValueError(f"policy must be one of {tuple(PROTOCOL)}, got {policy!r}")
    cfg = PROTOCOL[policy]
    total = int(cfg["steps"] if total_steps is None else total_steps)
    n_envs = int(cfg["n_envs"] if n_envs is None else n_envs)
    vec = ("subproc" if n_envs > 1 else "dummy") if vec is None else vec
    model_path, log_path = model_paths(policy, seed, out_dir)
    for p in (model_path, log_path):
        if os.path.exists(p):
            raise FileExistsError(f"{p} exists; outputs are never overwritten")
    init, warm = None, None
    if cfg.get("init"):
        init = model_paths(cfg["init"], seed, out_dir)[0] if init_path is None else init_path
        if not os.path.exists(init):
            raise FileNotFoundError(f"{init}: the {policy} arm starts from the {cfg['init']} model")
        warm = int(cfg.get("actor_warmup", 0) if actor_warmup is None else actor_warmup)
    from stable_baselines3 import PPO
    os.makedirs(out_dir, exist_ok=True)
    venv = make_vec(policy, n_envs, vec, env_kwargs)
    try:
        kw = dict(PPO_KW, **cfg.get("ppo", {}))
        if cfg.get("policy_kwargs") is not None:
            kw["policy_kwargs"] = cfg["policy_kwargs"]
        model = PPO(cfg["policy"], venv, seed=int(seed), device=device, verbose=0, **kw)
        cb = _make_callback(progress)
        cbs = cb
        extra = []
        warm_cb = None
        if init is not None:
            import dr_il
            dr_il.load_policy_weights(model, init, device=device)
            warm_cb = dr_il.make_actor_warmup(warm)
            extra.append(warm_cb)
        if checkpoint_every:
            # 21 Dec 2026: checkpoints <out_dir>/checkpoints/<policy>_seed<S>_<steps>_steps.zip (names never repeat)
            from stable_baselines3.common.callbacks import CheckpointCallback
            ck_dir = os.path.join(out_dir, "checkpoints")
            for name in os.listdir(ck_dir) if os.path.isdir(ck_dir) else ():
                if name.startswith(f"{policy}_seed{int(seed)}_"):
                    raise FileExistsError(f"{os.path.join(ck_dir, name)} exists; outputs are never overwritten")
            extra.append(CheckpointCallback(save_freq=max(int(checkpoint_every) // n_envs, 1), save_path=ck_dir,
                                            name_prefix=f"{policy}_seed{int(seed)}"))
        if extra:
            from stable_baselines3.common.callbacks import CallbackList
            cbs = CallbackList([cb] + extra)
        t0 = time.time()
        model.learn(total_timesteps=total, callback=cbs, progress_bar=False)
        wall = time.time() - t0
        buf = io.BytesIO()
        model.save(buf)
        data = buf.getvalue()
        ppo = _ppo_params(model)
        steps = int(model.num_timesteps)
    finally:
        venv.close()
    write_new(model_path, data)
    log = {"format": "drone-train/1", "policy": policy, "seed": int(seed), "protocol": PROTOCOL_REF,
           "protocol_settings": bool(total == cfg["steps"] and n_envs == cfg["n_envs"] and env_kwargs is None
                                     and init_path is None and actor_warmup is None),
           "steps": steps, "steps_requested": total, "n_envs": n_envs, "vec": vec, "device": device,
           "policy_class": getattr(cfg["policy"], "__name__", cfg["policy"]), "ppo": ppo,
           "env": _describe_env(policy, env_kwargs),
           "wall_s": round(wall, 1), "curve": cb.curve, "updates": cb.updates,
           "model": model_path.replace("\\", "/"), "model_sha16": hashlib.sha256(data).hexdigest()[:16],
           "versions": _versions(), "code_sha16": code_hashes()}
    if init is not None:
        log["init"] = {"from": cfg["init"], "model": init.replace("\\", "/"), "sha16": sha16(init),
                       "actor_warmup": warm, "unfrozen_at": warm_cb.unfrozen_at}
    raw = json_bytes(log)
    write_new(log_path, raw)
    return json.loads(raw)


# ------------------------------------------------------------------------------------------------ evaluation
def sample_seed(policy: str, seed, level: str, storey_seed: int) -> int:
    """Torch seed of one learned episode with sampled actions (--stochastic): the first 32 bits of
    sha256('policy|seed|level|storey_seed'), the same in every run and worker."""
    key = f"{policy}|{seed}|{level}|{int(storey_seed)}".encode("utf-8")
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def eval_row(res: dict, policy: str, seed, level: str, storey_seed: int, fingerprint: str, seconds: float,
             sample_seed=None) -> dict:
    """One evaluation row: identity (sample_seed None unless the learned policy sampled its actions), then the
    metrics of ROW_KEYS (None when the result lacks one)."""
    row = {"policy": str(policy), "seed": None if seed is None else int(seed), "level": str(level),
           "storey_seed": int(storey_seed), "fingerprint": str(fingerprint),
           "sample_seed": None if sample_seed is None else int(sample_seed)}
    for k in ROW_KEYS:
        row[k] = _jsonable(res.get(k))
    row["seconds"] = round(float(seconds), 2)
    return row


def arms_of(policies, seeds) -> list:
    out = []
    for p in policies:
        if p not in P.POLICIES:
            raise ValueError(f"policy must be one of {P.POLICIES}, got {p!r}")
        out += [(p, None)] if p not in P.LEARNED else [(p, int(s)) for s in seeds]
    return out


_WORKER = {"in_worker": False, "models_dir": MODELS, "deterministic": True, "models": {}, "storey": None}


def _init_worker(models_dir: str, deterministic: bool) -> None:
    _WORKER.update(in_worker=True, models_dir=models_dir, deterministic=bool(deterministic), models={}, storey=None)


def _model(state: dict, policy: str, seed: int):
    key = (policy, int(seed))
    if key not in state["models"]:
        from stable_baselines3 import PPO
        if state["in_worker"]:
            import torch
            torch.set_num_threads(1)
        state["models"][key] = PPO.load(model_paths(policy, seed, state["models_dir"])[0], device="cpu")
    return state["models"][key]


def _storey_of(state: dict, spec):
    if isinstance(spec, W.Storey):
        return spec
    seed, level = int(spec[0]), str(spec[1])
    if state["storey"] is None or state["storey"][0] != (seed, level):
        state["storey"] = ((seed, level), W.make_storey(seed, level))
    return state["storey"][1]


def _eval_task(state: dict, task) -> dict:
    spec, policy, seed = task
    st = _storey_of(state, spec)
    model = _model(state, policy, seed) if policy in P.LEARNED else None
    ss = None
    if model is not None and not state["deterministic"]:
        import torch
        ss = sample_seed(policy, seed, st.level, st.seed)
        torch.manual_seed(ss)                     # sampled actions draw from torch's generator (SB3 predict)
    t0 = time.time()
    res = P.run_policy(policy, st, model, deterministic=state["deterministic"])
    return eval_row(res, policy, seed, st.level, st.seed, W.storey_fingerprint(st), time.time() - t0,
                    sample_seed=ss)


def _worker_task(task) -> dict:
    return _eval_task(_WORKER, task)


def evaluate(policies, storeys, seeds=TRAIN_SEEDS, models_dir: str = MODELS, workers: int = 1,
             deterministic: bool = True, progress: bool = False) -> list:
    """Rows for every storey (a Storey or (seed, level)) x arm (oracle and greedy once, learned policies per seed),
    storey-major in the given order. Missing models raise FileNotFoundError before any episode."""
    arms = arms_of(policies, seeds)
    for p, s in arms:
        if p in P.LEARNED and not os.path.exists(model_paths(p, s, models_dir)[0]):
            raise FileNotFoundError(model_paths(p, s, models_dir)[0])
    tasks = [(spec, p, s) for spec in storeys for p, s in arms]
    rows = []
    t0 = time.time()
    if int(workers) <= 1:
        state = {"in_worker": False, "models_dir": models_dir, "deterministic": bool(deterministic), "models": {},
                 "storey": None}
        it = (_eval_task(state, t) for t in tasks)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        ex = ProcessPoolExecutor(max_workers=int(workers), mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=(models_dir, bool(deterministic)))
        it = ex.map(_worker_task, tasks, chunksize=max(1, len(arms)))
    try:
        for r in it:
            rows.append(r)
            if progress and (len(rows) % max(1, len(arms)) == 0 or len(rows) == len(tasks)):
                print(f"{len(rows)}/{len(tasks)} rows, {time.time() - t0:.0f} s", flush=True)
    finally:
        if int(workers) > 1:
            ex.shutdown()
    return rows


def bootstrap_ci(d, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple:
    """(mean, 2.5 %, 97.5 %) of the mean of d over n_boot resamples of its entries (numpy default_rng(seed))."""
    d = np.asarray(d, float)
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    m = d[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def _order(seq, v) -> int:
    return seq.index(v) if v in seq else len(seq)


def summarize(rows, n_boot: int = N_BOOT, boot_seed: int = BOOT_SEED) -> dict:
    """groups: per policy, seed and level n, mean and SD (over storeys) of SUMMARY_KEYS; paired: per comparison of
    COMPARISONS, seed and level the paired differences a - b in PAIRED_METRICS over common storeys (mean, 95 %
    bootstrap). Zero views give zero means; no ratio is formed, so nothing divides by zero."""
    groups = {}
    for r in rows:
        groups.setdefault((r["policy"], r["seed"], r["level"]), []).append(r)

    def gkey(k):
        return (_order(P.POLICIES, k[0]), str(k[0]), -1 if k[1] is None else k[1], _order(W.LEVELS, k[2]), str(k[2]))
    out_g = []
    for k in sorted(groups, key=gkey):
        rs = groups[k]
        mean, sd = {}, {}
        for m in SUMMARY_KEYS:
            v = [float(r[m]) for r in rs if r.get(m) is not None]
            mean[m] = float(np.mean(v)) if v else None
            sd[m] = (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) if v else None
        out_g.append({"policy": k[0], "seed": k[1], "level": k[2], "n": len(rs), "mean": mean, "sd": sd})
    levels = sorted({k[2] for k in groups}, key=lambda v: (_order(W.LEVELS, v), str(v)))
    paired = []
    for a, b in COMPARISONS:
        a_seeds = sorted({k[1] for k in groups if k[0] == a}, key=lambda s: -1 if s is None else s)
        for sa in a_seeds:
            sb = sa if b in P.LEARNED else None
            for lev in levels:
                A = {r["storey_seed"]: r for r in groups.get((a, sa, lev), [])}
                B = {r["storey_seed"]: r for r in groups.get((b, sb, lev), [])}
                common = sorted(set(A) & set(B))
                if not common:
                    continue
                for m in PAIRED_METRICS:
                    d = [float(A[s][m]) - float(B[s][m]) for s in common]
                    mu, lo, hi = bootstrap_ci(d, n_boot, boot_seed)
                    paired.append({"a": a, "a_seed": sa, "b": b, "b_seed": sb, "level": lev, "metric": m,
                                   "n": len(common), "mean": mu, "ci95": [lo, hi]})
    return {"groups": out_g, "paired": paired, "n_boot": int(n_boot), "boot_seed": int(boot_seed),
            "comparisons": [list(c) for c in COMPARISONS], "paired_metrics": list(PAIRED_METRICS)}


# ------------------------------------------------------------------------------------------------ CLI
def cmd_train(args) -> None:
    cfg = PROTOCOL[args.policy]
    out_dir = MODELS if args.out_dir is None else args.out_dir
    if _same_dir(out_dir, MODELS):
        bad = []
        if args.steps is not None and args.steps != cfg["steps"]:
            bad.append(f"--steps {args.steps} (protocol {cfg['steps']})")
        if args.n_envs is not None and args.n_envs != cfg["n_envs"]:
            bad.append(f"--n-envs {args.n_envs} (protocol {cfg['n_envs']})")
        if args.seed not in TRAIN_SEEDS:
            bad.append(f"--seed {args.seed} (protocol seeds {list(TRAIN_SEEDS)})")
        if bad:
            raise SystemExit("the models folder takes only protocol settings: " + ", ".join(bad)
                             + "; give --out-dir elsewhere")
    try:
        log = train(args.policy, args.seed, out_dir=out_dir, total_steps=args.steps, n_envs=args.n_envs,
                    vec=args.vec, device=args.device, progress=True, checkpoint_every=args.checkpoint_every)
    except FileExistsError as exc:
        raise SystemExit(str(exc))
    last = (log.get("updates") or [{}])[-1]
    msg = (f"dr_train train {args.policy} seed {args.seed}: {log.get('steps')} steps in {log.get('wall_s')} s, "
           f"last iteration mean return {last.get('r_mean')}, viewed share {last.get('viewed_share')} -> "
           f"{model_paths(args.policy, args.seed, out_dir)[0]}")
    print(msg)
    if _same_dir(out_dir, MODELS):
        log_line(msg)


def cmd_eval(args) -> None:
    if not PLAIN.fullmatch(args.out):
        raise SystemExit(f"--out must be a plain name, got {args.out!r}")
    out_dir = DRONE if args.out_dir is None else args.out_dir
    out_path = os.path.join(out_dir, args.out + ".json")
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; outputs are never overwritten")
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    levels = [v.strip() for v in args.levels.split(",") if v.strip()]
    for v in levels:
        if v not in W.LEVELS:
            raise SystemExit(f"unknown level {v!r}")
    seeds = parse_ints(args.seeds)
    storey_seeds = parse_ints(args.storeys)
    try:
        arms = arms_of(policies, seeds)
    except ValueError as exc:
        raise SystemExit(str(exc))
    models_dir = MODELS if args.models is None else args.models
    models = {}
    for p, s in arms:
        if p in P.LEARNED:
            mp = model_paths(p, s, models_dir)[0]
            if not os.path.exists(mp):
                raise SystemExit(f"no model {mp}")
            models[f"{p}_seed{s}"] = {"path": mp.replace("\\", "/"), "sha16": sha16(mp)}
    specs = [(s, v) for v in levels for s in storey_seeds]
    t0 = time.time()
    rows = evaluate(policies, specs, seeds=seeds, models_dir=models_dir, workers=args.workers,
                    deterministic=not args.stochastic, progress=True)
    doc = {"format": "drone-eval/1", "protocol": PROTOCOL_REF, "policies": policies, "seeds": seeds,
           "levels": levels, "storey_seeds": storey_seeds, "held_out": bool(all(s >= 1000 for s in storey_seeds)),
           "deterministic": not args.stochastic, "budget_factor": E.BUDGET_FACTOR, "models": models,
           "metric_keys": list(E.METRIC_KEYS), "row_keys": list(ROW_KEYS), "rows": rows, "summary": summarize(rows),
           "workers": int(args.workers), "seconds": round(time.time() - t0, 1), "code_sha16": code_hashes()}
    os.makedirs(out_dir, exist_ok=True)
    write_new(out_path, json_bytes(doc))
    msg = (f"dr_train eval {args.out}: {len(rows)} rows ({', '.join(policies)}; seeds {seeds}; levels "
           f"{', '.join(levels)}; storeys {storey_seeds[0]}-{storey_seeds[-1]}) -> {out_path}")
    print(msg)
    if _same_dir(out_dir, DRONE):
        log_line(msg)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Drone autonomy: PPO training and held-out evaluation (plan Task 3)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train one learned policy")
    t.add_argument("--policy", choices=tuple(PROTOCOL), required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--steps", type=int, default=None, help="environment steps (protocol value by default)")
    t.add_argument("--n-envs", type=int, default=None, help="parallel environments (protocol value by default)")
    t.add_argument("--vec", choices=("subproc", "dummy"), default=None)
    t.add_argument("--out-dir", default=None, help="default work/out/samedata/drone/models")
    t.add_argument("--device", default="cpu")
    t.add_argument("--checkpoint-every", type=int, default=None, help="save a checkpoint every N steps")
    e = sub.add_parser("eval", help="evaluate policies on held-out storeys")
    e.add_argument("--out", required=True, help="output name: <out-dir>/<out>.json")
    e.add_argument("--policies", default=",".join(P.PREREG))
    e.add_argument("--seeds", default=",".join(str(s) for s in TRAIN_SEEDS))
    e.add_argument("--levels", default=",".join(W.LEVELS))
    e.add_argument("--storeys", default=f"{EVAL_STOREYS[0]}-{EVAL_STOREYS[-1]}")
    e.add_argument("--models", default=None, help="default work/out/samedata/drone/models")
    e.add_argument("--out-dir", default=None, help="default work/out/samedata/drone")
    e.add_argument("--workers", type=int, default=1)
    e.add_argument("--stochastic", action="store_true", help="sample the learned policies' actions")
    args = ap.parse_args(argv)
    if args.cmd == "train":
        cmd_train(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
