"""Tuning harness for drone RL on Isaac Sim storey-draws (addendum C change 5, amendment 2).

Plan .superpowers/sdd/2026-12-21-drone-isaac-train/tuning_plan.md; pre-registration docs/superpowers/specs/
2026-12-21-lockin-protocol-addC-change5.md, amendment 2 (user, 21 Dec 2026 14:26 and 14:33): attempts are tuned until a
checkpoint reaches a mean deterministic coverage of reachable columns of at least 0.90 on the 24 validation
storey-draws, every attempt is recorded, and the 40 held-out storey-draws are never used to choose anything (they are
flown once, later, by dr_isaac nav, not here).

Built on dr_isaac_train (imported, never edited; so are dr_isaac, dr_policies, dr_train, dr_env, dr_nets and dr_il):
its split and held-out guard, storey records and per-process cache, flight-plane sensor, IsaacNavEnv, make_vec, the
evaluation row builder (_eval_one) and model loader. Hooks it lacks are added here: a storey source subclass for the
planar mixture, the PPO set-up with overrides and schedules, and a temporary wrapper of dr_policies.run_e2e inside the
evaluating process (as dr_isaac.run_episode wraps dr_policies.watch_steps) for another observation profile and for the
refusal record.

Public API:
    TUNING_OUT, SMOKE_OUT, TARGET = 0.90, GPU_LOCK, GPU_CHECK, A1_ID = "a1_ft4m", A1_BEST, PLACEHOLDERS,
        OBS_PROFILES, INIT_MODELS, EXPANSIONS, REVISIT_KEYS, REVISIT_DEFAULTS
    validate_config(cfg) -> normalised config (ValueError listing every problem); load_config(path);
        resolve_init(raw) (ValueError for a placeholder init)
    schedule_value(spec, step), lr_function(spec, total), make_schedule_callback(cfg) (.trace)
    PlanarRecord (dr_isaac_train.TrainStorey flying the planar grid scan), MixedStoreys (dr_isaac_train.IsaacStoreys
        with a planar share), training_source(cfg), env_kwargs_of(cfg), code_hashes()
    RevisitNavEnv (dr_isaac_train.IsaacNavEnv with the training-only revisit term), make_env, make_vec
    load_expanded_weights(model, expansion, device) -> {parameter: [source inputs, inputs]}
    check_device(device); run_attempt(cfg, root, device, vec, threads, progress) -> train log;
        attempt_models(attempt, root)
    evaluate_model(model, pairs, arm, obs, deterministic, workers, budget, progress) -> rows
    validate_attempt(attempt, workers, root, limit, budget, progress) -> {"reached", "first_reaching", "best", ...}
    import_protocol_run(attempt, arm, seed, steps, models_dir, root, partial) -> import document
    read_record(root), select_model(rows), record_table(rows), write_table(root)
    queue(config_path, workers, words, device, root, lock, ...) -> validate_attempt's result
    CLI: python -B scripts/samedata/dr_isaac_tune.py run | validate | import-protocol-run | table | queue (--help)

Attempt config (a JSON object; unknown keys refused, values range-checked before any work):
    id (plain, at most 24 characters), base_arm (dr_isaac_train.PROTOCOL), total_steps, seed: required.
    init: "e2e_mask_long", "e2e_mask_ms", null or a .zip path (relative to the repo); default the base arm's. The
        ranked plan's placeholders A1_BEST and BEST_SO_FAR are refused (the CLI's resolve-init step and
        validate_config): the controller replaces them by a model path first.
    n_envs: default the base arm's (16). checkpoint_every: a multiple of n_envs, at most total_steps; default 500,000
        when total_steps reaches it, else none. actor_warmup: default the base arm's with init weights, else 0.
    ppo {PPO_RANGES}: overrides of the base arm's PPO settings (SB3 defaults for the rest).
    ent_schedule, lr_schedule {kind linear | exponential, start, end, from_step, to_step}: the start value up to
        from_step, the end value from to_step, linear or geometric in between; exclusive with ppo ent_coef or
        learning_rate.
    obs: an observation profile, dr_policies.E2E_ENV of e2e_mask_long (default), e2e_mask_ms (0.1 m window),
        e2e_mask_mem (memory features) or e2e_mask_mem_nr (strategy 5: e2e_mask_mem plus the heading-flag rules
        flag_fallback and no_reverse, same spaces, so an e2e_mask_mem model loads as it is); the init weights must fit
        its spaces, or for e2e_mask_mem and e2e_mask_mem_nr those of e2e_mask_long (see Expansion). The rules belong to
        the profile, not to env. env {ENV_RANGES}: reward options of dr_env.NavEnv only (spaces stay those of
        obs), plus revisit_penalty in [-1, 0] (default 0, off) and revisit_cell_m in (0, 2] (default 0.25) for
        RevisitNavEnv's training-only term (normalised config: "revisit"; "env" keeps the NavEnv settings only).
    mixture {planar_share in [0, 1), planar_levels, planar_level_weights, planar_seed_range within the planar
        training seeds 0 to 999}: default share 0 (the Isaac training storey-draws only). notes: text.
    traps {share in [0, 1), required; in_steps in [0, 400], default 200; learn_steps in [100, 2000], default 600;
        refresh steps, 0 (never, default) or at least one rollout}: trap-state resets (dr_isaac_traps); absent (the
        default) or share 0 is off.

Rules and builder choices:
- Training storey-draws: always the 96 of dr_isaac_train.split()["train"]; the validation and test storey-draws can
  never enter a training source (MixedStoreys keeps IsaacStoreys' held-out refusal). With planar share s, each storey
  draw is a planar procedural storey with probability s (dr_train.RepeatStoreys' seed and level draw, level weights,
  training seeds only), else a uniform Isaac training storey-draw; share 0 draws exactly as IsaacStoreys. A planar
  storey flies the planar grid scan on its true grid (equal to a plain NavEnv episode on it). The share counts storey
  draws, not steps (planar episodes are shorter).
- Schedules: the entropy coefficient is set on the model by a callback at the start and before every PPO update (end
  of each rollout) from the step count; the learning rate is a function of SB3's progress (step = (1 - progress) x
  total_steps) built from plain numbers only, so a saved model loads where this module is not importable.
- run_attempt writes <root>/<id>/config.json (normalised config) first, then train.json (config, PPO settings as run,
  schedule trace, environment and source, split sha16s, protocol doc sha16, code hashes, versions, wall time, curve,
  checkpoints and final model with sha16 and steps), final.zip and checkpoints/ckpt_<steps>_steps.zip, each once. An
  existing id is refused before anything is built; a failed run writes failed.json (with the checkpoints saved so
  far) and a record row (model "failed"), so every attempt is in the tuning record. One LOG.md line per run, with the
  device asked for and str(model.device). A cuda device that torch cannot see is refused before anything is written.
- Expansion (e2e_mask_mem or e2e_mask_mem_nr from an e2e_mask_long model): every weight is copied and the first
  layers get zero columns for the new map channel and vec entries (dr_nets.expand_state), so the attempt starts with
  exactly the source's action distribution and value; the optimizer is fresh, as for every init. config.json
  ("init_expansion") and train.json (init "expansion") hold the source file, its sha16 and the input sizes.
- Revisit term (tuning_plan_attempts.md rank 1): with revisit_penalty < 0 the harness's make_vec builds RevisitNavEnv
  (else dr_isaac_train.make_vec and IsaacNavEnv, unchanged): a move that ends in a world cell of revisit_cell_m
  entered earlier in the episode, other than the cell just left, adds the penalty to the training reward only. The
  observation and spaces are unchanged and validation flies without the term; train.json counts moves and penalised
  moves.
- Trap-state resets (traps, dr_isaac_traps): before training the attempt's model flies every training storey-draw
  deterministically on the CPU (run_attempt's trap_workers, CLI --trap-workers), and a share of the training episodes on
  storey-draws with a trap starts in or just before it (TrapNavEnv). The library, its policy and its snapshots are in
  <id>/traps/; train.json ("traps") holds the libraries and the counts of the trap episodes, and the record rows get a
  "notes" text, shown below the table of record.md, which says where the training episodes and the validation flights
  start. The training curve flags the trap episodes ("trap") and the means of the updates leave them out. A failed run
  keeps the counts so far in failed.json ("traps") and in its record rows. Without traps nothing of this module changes.
- validate_attempt flies every checkpoint and the final model on the validation storey-draws (all 24, or the first
  --limit in a smoke folder only), deterministic and sampled (dr_train.sample_seed of the base arm, so every attempt
  shares the sampled seeds), through dr_isaac_train._eval_one (the cached storey records and their sensor), one file
  per model and mode in <id>/val/, written once (an existing file is read, not flown again). Refused steps: a flight
  with refused steps is replayed with a grid-fed online map beside the sensor-fed one (dr_isaac's rule:
  refused_sensor_mismatch = refused steps free on the sensor-fed map and not on the grid-fed one); the replay must
  repeat the flight, else the counts are None. Rows go to <root>/record.jsonl (append-only, one row per model, an
  attempt once per limit) and the table <root>/record.md is regenerated from it (the one rewritten file, a view).
  The rows of an evaluation-only attempt (dr_isaac_reprofile, config evaluation_only) carry its config's note,
  evaluation_only and user_ruling. Such an attempt flies a trained attempt's models with another observation profile,
  an evaluation method changed after the results were known, so its rows count for the stop rule and the selection
  only with the user's ruling (config user_ruling, written by dr_isaac_reprofile make --ruling before any flight;
  s5/FIX.md). Without it they are recorded and listed, never "reached".
  The stop rule: a model with all 24 storey-draws, flown with the protocol budget (budget None; another budget is
  refused in the main tuning folder and never full), and mean deterministic coverage >= 0.90 - 1e-9 (float
  rounding), not of an evaluation-only attempt without the user's ruling. A failed or interrupted attempt
  (failed.json) has the checkpoints it saved flown; its rows are marked partial and count for the stop rule and for
  the selection if the user stops (select_model).
- import_protocol_run reads attempt 1 (dr_isaac_train's protocol run in isaac_train/models: train log, final model and
  checkpoints <arm>_seed<S>_<steps>_steps.zip) into <root>/<id>/ as config.json and import.json (paths and sha16s,
  nothing copied, nothing written in the protocol folder). With partial=True (CLI --partial) an interrupted run is
  imported without its train log: the checkpoints that exist, marked partial.
- queue checks that a cuda device is visible to the training step, waits until the GPU lock folder is gone, runs
  gpu_check (retry every 120 s while it refuses), takes the lock (mkdir, owner.txt), trains in a child process
  without CUDA_VISIBLE_DEVICES=-1, releases the lock (only its own) and then validates on the CPU in its own process
  (CUDA_VISIBLE_DEVICES kept).
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import dr_isaac_train as D  # noqa: E402  (also puts scripts/cmp728 and scripts/isaac on sys.path)
import dr_env as E  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_train as T  # noqa: E402
import dr_world as W  # noqa: E402

# ------------------------------------------------------------------------------------------------ settings
TUNING_OUT = os.path.join(D.OUT, "tuning")
SMOKE_OUT = os.path.join(D.OUT, "tune_smoke")
TARGET = 0.90                      # amendment 2: mean deterministic validation coverage of reachable columns
TARGET_TOL = 1e-9                  # float rounding only ("at least 0.90")
FULL_VAL_N = D.VAL_N               # 24
A1_ID = "a1_ft4m"
A1_STEPS = 4_000_000               # amendment 2: attempt 1 is e2e_isaac_ft at 4,000,000 steps
A1_BEST = "A1_BEST"                # tuning_plan_attempts.md: attempt 1's selected model, filled in by the controller
PLACEHOLDERS = (A1_BEST, "BEST_SO_FAR")
GPU_LOCK = os.path.join(REPO, "work", "out", "gpu.lock")
GPU_CHECK = os.path.join(REPO, ".superpowers", "sdd", "2026-12-08-isaac-m3-site-content", "task-18-check",
                         "gpu_check.py")
CONFIG_FORMAT = "drone-isaac-tune-config/1"
TRAIN_FORMAT = "drone-isaac-tune-train/1"
EVAL_FORMAT = "drone-isaac-tune-eval/1"
RECORD_FORMAT = "drone-isaac-tune-record/1"
IMPORT_FORMAT = "drone-isaac-tune-import/1"
FAILED_FORMAT = "drone-isaac-tune-failed/1"
ID_MAX = 24
OBS_PROFILES = ("e2e_mask_long", "e2e_mask_ms", "e2e_mask_mem", "e2e_mask_mem_nr")
INIT_MODELS = {name: T.model_paths(name, 0)[0] for name in ("e2e_mask_long", "e2e_mask_ms")}
# obs profile: the smaller profile whose models can be expanded to it
EXPANSIONS = {"e2e_mask_mem": "e2e_mask_long", "e2e_mask_mem_nr": "e2e_mask_long"}
PPO_DEFAULTS = {"learning_rate": 3e-4, "clip_range": 0.2, "vf_coef": 0.5, "max_grad_norm": 0.5}   # SB3 PPO's
# key: (type, low, high, low open, high open)
PPO_RANGES = {"learning_rate": (float, 0.0, 1e-2, True, False), "n_steps": (int, 16, 8192, False, False),
              "batch_size": (int, 16, 65536, False, False), "n_epochs": (int, 1, 50, False, False),
              "clip_range": (float, 0.0, 1.0, True, True), "gamma": (float, 0.0, 1.0, True, False),
              "gae_lambda": (float, 0.0, 1.0, True, False), "ent_coef": (float, 0.0, 1.0, False, False),
              "vf_coef": (float, 0.0, 10.0, True, False), "max_grad_norm": (float, 0.0, 100.0, True, False)}
ENV_RANGES = {"shaping": (float, 0.0, 10.0, False, False), "shaping_count_m": (float, 0.0, 100.0, False, False),
              "shaping_gamma": (float, 0.0, 1.0, True, False), "refused_penalty": (float, -10.0, 0.0, False, False),
              "shaping_on_end": (bool,), "revisit_penalty": (float, -1.0, 0.0, False, False),
              "revisit_cell_m": (float, 0.0, 2.0, True, False)}
REVISIT_KEYS = ("revisit_penalty", "revisit_cell_m")    # RevisitNavEnv's training-only term, not NavEnv settings
REVISIT_DEFAULTS = {"revisit_penalty": 0.0, "revisit_cell_m": 0.25}
CELL_EPS = 1e-9                    # cell index tolerance: poses are sums of 0.25 m and 0.177 m steps
SCHEDULE_KEYS = ("kind", "start", "end", "from_step", "to_step")
SCHEDULE_RANGES = {"ent_schedule": (0.0, 1.0, False), "lr_schedule": (0.0, 1e-2, True)}   # low, high, low open
CONFIG_KEYS = ("id", "base_arm", "init", "total_steps", "seed", "n_envs", "checkpoint_every", "actor_warmup", "ppo",
               "ent_schedule", "lr_schedule", "obs", "env", "mixture", "traps", "notes")
REQUIRED = ("id", "base_arm", "total_steps", "seed")
TRAP_RANGES = {"share": (float, 0.0, 1.0, False, True), "in_steps": (int, 0, 400, False, False),
               "learn_steps": (int, 100, 2000, False, False), "refresh": (int, 0, 100_000_000, False, False)}
TRAP_DEFAULTS = {"in_steps": 200, "learn_steps": 600, "refresh": 0}
TRAP_WORKERS = 14                  # CPU processes of the trap library's flights (the environments wait meanwhile)
MIXTURE_KEYS = ("planar_share", "planar_levels", "planar_level_weights", "planar_seed_range")
N_ENVS_MAX = 32
TOTAL_MAX = 100_000_000
CHECKPOINT_DEFAULT = 500_000
REPLAY_KEYS = ("columns_viewed", "views_total", "path_m", "steps", "moves", "refused", "end_reason")
_CKPT = re.compile(r"ckpt_(\d+)_steps\.zip")


def _posix(path) -> str:
    return None if path is None else str(path).replace("\\", "/")


def _read_json(path: str):
    with open(path, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


def _log_line(text: str) -> None:
    """One LOG.md line through scripts/isaac/paths.log_line (the only writer of LOG.md)."""
    sys.path.insert(0, os.path.join(REPO, "scripts", "isaac"))
    import paths
    paths.log_line(text)


def _below_normal() -> None:
    """BelowNormal priority on Windows (spawned workers inherit it), as lowprio.py."""
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)


def code_hashes() -> dict:
    return dict(D.code_hashes(), **{n: T.sha16(os.path.join(HERE, n)) for n in ("dr_isaac_tune.py",
                                                                                "dr_isaac_traps.py")})


# ------------------------------------------------------------------------------------------------ config
def _num(pr: list, name: str, v, spec):
    """v checked against spec (type, low, high, low open, high open) or (bool,); a problem appended when it fails."""
    typ = spec[0]
    if typ is bool:
        if not isinstance(v, bool):
            pr.append(f"{name} must be true or false, got {v!r}")
            return None
        return v
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (typ is int and not isinstance(v, int)):
        pr.append(f"{name} must be {'an integer' if typ is int else 'a number'}, got {v!r}")
        return None
    lo, hi, lo_open, hi_open = spec[1:]
    if not math.isfinite(v) or v < lo or v > hi or (lo_open and v == lo) or (hi_open and v == hi):
        pr.append(f"{name} must be in {'(' if lo_open else '['}{lo}, {hi}{')' if hi_open else ']'}, got {v!r}")
        return None
    return typ(v)


def _object(pr: list, name: str, v, allowed) -> dict:
    if not isinstance(v, dict):
        pr.append(f"{name} must be an object, got {v!r}")
        return {}
    for k in v:
        if k not in allowed:
            pr.append(f"unknown key {name}.{k}")
    return {k: x for k, x in v.items() if k in allowed}


def _schedule(pr: list, name: str, spec, total):
    if spec is None:
        return None
    if not isinstance(spec, dict):
        pr.append(f"{name} must be an object or null, got {spec!r}")
        return None
    _object(pr, name, spec, SCHEDULE_KEYS)
    missing = [k for k in SCHEDULE_KEYS if k not in spec]
    for k in missing:
        pr.append(f"missing key {name}.{k}")
    if missing:
        return None
    kind = spec["kind"]
    if kind not in ("linear", "exponential"):
        pr.append(f"{name}.kind must be linear or exponential, got {kind!r}")
    lo, hi, lo_open = SCHEDULE_RANGES[name]
    start = _num(pr, f"{name}.start", spec["start"], (float, lo, hi, lo_open, False))
    end = _num(pr, f"{name}.end", spec["end"], (float, lo, hi, lo_open, False))
    a = _num(pr, f"{name}.from_step", spec["from_step"], (int, 0, TOTAL_MAX, False, False))
    b = _num(pr, f"{name}.to_step", spec["to_step"], (int, 0, TOTAL_MAX, False, False))
    if a is not None and b is not None and a >= b:
        pr.append(f"{name}.from_step must be below to_step, got {a} and {b}")
    if b is not None and total is not None and b > total:
        pr.append(f"{name}.to_step must be at most total_steps {total}, got {b}")
    if kind == "exponential" and ((start is not None and start <= 0.0) or (end is not None and end <= 0.0)):
        pr.append(f"{name}: an exponential schedule needs start and end above 0")
    return {"kind": kind, "start": start, "end": end, "from_step": a, "to_step": b}


@functools.lru_cache(maxsize=8)
def _profile_spaces(obs: str) -> tuple:
    env = E.NavEnv(storey=None, **P.E2E_ENV[obs])
    return (tuple(env.observation_space["map"].shape), tuple(env.observation_space["vec"].shape),
            int(env.action_space.n))


@functools.lru_cache(maxsize=8)
def _zip_spaces(path: str, mtime: float) -> tuple:
    """(map shape, vec shape, actions) of an SB3 zip, read from its data record (no weights, no schedules)."""
    import zipfile
    from stable_baselines3.common.save_util import json_to_data
    skip = {"learning_rate": 0.0, "lr_schedule": None, "clip_range": None, "clip_range_vf": None}
    with zipfile.ZipFile(path) as z:
        data = json_to_data(z.read("data").decode("utf-8"), custom_objects=skip)
    ob = data["observation_space"]
    return tuple(ob["map"].shape), tuple(ob["vec"].shape), int(data["action_space"].n)


def _placeholder(raw) -> str:
    return (f"init {raw} is a placeholder of the ranked plan, not a model: the controller writes the selected model's "
            f"path into the config first ({A1_BEST}: attempt 1's selected model, after {A1_ID}'s validation); "
            f"refused before any work")


def resolve_init(raw):
    """The CLI's resolve-init step: the raw config unchanged, ValueError when its init is a placeholder (A1_BEST,
    BEST_SO_FAR) that the controller has not yet replaced by a model path."""
    if isinstance(raw, dict) and isinstance(raw.get("init"), str) and raw["init"] in PLACEHOLDERS:
        raise ValueError(_placeholder(raw["init"]))
    return raw


def _resolve_init(pr: list, raw, obs):
    """(name or None, absolute path or None, expansion or None) of the init weights; problems for a placeholder, a
    missing file or other spaces. expansion: the record of an init of the smaller profile of EXPANSIONS."""
    if raw is None:
        return None, None, None
    if isinstance(raw, str) and raw in PLACEHOLDERS:
        pr.append(_placeholder(raw))
        return None, None, None
    if not isinstance(raw, str) or not raw:
        pr.append(f"init must be e2e_mask_long, e2e_mask_ms, null or a .zip path, got {raw!r}")
        return None, None, None
    path = INIT_MODELS[raw] if raw in INIT_MODELS else os.path.normpath(raw if os.path.isabs(raw)
                                                                        else os.path.join(REPO, raw))
    name = next((n for n, p in INIT_MODELS.items() if T._same_dir(p, path)), None)
    if not (os.path.isfile(path) and path.lower().endswith(".zip")):
        pr.append(f"init {raw}: no such model file (.zip) at {_posix(path)}")
        return name, path, None
    if obs is not None:
        try:
            got = _zip_spaces(path, os.path.getmtime(path))
        except Exception as exc:                 # an unreadable zip is a config problem, reported with the others
            pr.append(f"init {raw}: cannot read its spaces ({type(exc).__name__}: {exc})")
            return name, path, None
        want = _profile_spaces(obs)
        small = EXPANSIONS.get(obs)
        if got != want and small is not None and got == _profile_spaces(small):
            return name, path, {"from_obs": small, "to_obs": obs, "file": _posix(path), "sha16": T.sha16(path),
                                "map_channels": [got[0][0], want[0][0]], "vec_entries": [got[1][0], want[1][0]],
                                "rule": "all weights copied, zero columns for the new inputs (dr_nets.expand_state)"}
        if got != want:
            pr.append(f"init {name or _posix(path)} has observation and action spaces {got}, unlike the obs profile "
                      f"{obs} {want}; its weights cannot be loaded")
    return name, path, None


def validate_config(cfg) -> dict:
    """The normalised attempt config (module docstring): every resolved value, the overrides as given, the effective
    NavEnv settings. ValueError listing every problem (unknown or missing keys, values out of range, conflicts,
    missing or unfitting init weights) before any work."""
    if not isinstance(cfg, dict):
        raise ValueError(f"an attempt config must be a JSON object (a mapping), got {type(cfg).__name__}")
    pr = []
    for k in cfg:
        if k not in CONFIG_KEYS:
            pr.append(f"unknown key {k}")
    for k in REQUIRED:
        if k not in cfg:
            pr.append(f"missing key {k}")
    aid = cfg.get("id")
    if "id" in cfg and not (isinstance(aid, str) and T.PLAIN.fullmatch(aid) and len(aid) <= ID_MAX):
        pr.append(f"id must be a plain name (letters, digits, _ and -) of at most {ID_MAX} characters, got {aid!r}")
    arm = cfg.get("base_arm")
    if "base_arm" in cfg and arm not in D.PROTOCOL:
        pr.append(f"base_arm must be one of {D.ARMS}, got {arm!r}")
        arm = None
    base = D.PROTOCOL.get(arm) if arm is not None else None
    total = _num(pr, "total_steps", cfg["total_steps"], (int, 1, TOTAL_MAX, False, False)) \
        if "total_steps" in cfg else None
    seed = _num(pr, "seed", cfg["seed"], (int, 0, 2 ** 31 - 1, False, False)) if "seed" in cfg else None
    n_envs = cfg.get("n_envs", base["n_envs"] if base else 16)
    n_envs = _num(pr, "n_envs", n_envs, (int, 1, N_ENVS_MAX, False, False))
    # PPO settings: SB3 defaults, dr_train.PPO_KW, the base arm's, then the overrides
    ppo_over = {}
    for k, v in _object(pr, "ppo", cfg.get("ppo", {}), PPO_RANGES).items():
        got = _num(pr, f"ppo.{k}", v, PPO_RANGES[k])
        if got is not None:
            ppo_over[k] = got
    ppo = _base_ppo(arm if base else "e2e_isaac_ft")
    ppo.update(ppo_over)
    ppo = {k: PPO_RANGES[k][0](ppo[k]) for k in PPO_RANGES}
    if n_envs is not None:
        rollout = ppo["n_steps"] * n_envs
        if ppo["batch_size"] > rollout or rollout % ppo["batch_size"]:
            pr.append(f"ppo.batch_size {ppo['batch_size']} must divide the rollout n_steps x n_envs = {rollout}")
        if total is not None and total < rollout:
            pr.append(f"total_steps {total} must be at least one rollout (n_steps x n_envs = {rollout})")
    sched = {name: _schedule(pr, name, cfg.get(name), total) for name in ("ent_schedule", "lr_schedule")}
    if cfg.get("ent_schedule") is not None and "ent_coef" in ppo_over:
        pr.append("ppo.ent_coef and ent_schedule exclude each other; give one of them")
    if cfg.get("lr_schedule") is not None and "learning_rate" in ppo_over:
        pr.append("ppo.learning_rate and lr_schedule exclude each other; give one of them")
    for name, key in (("ent_schedule", "ent_coef"), ("lr_schedule", "learning_rate")):
        if sched[name] is not None and sched[name]["start"] is not None:
            ppo[key] = float(sched[name]["start"])          # the start value; the schedule drives it from there
    obs = cfg.get("obs", D.BASE_ARM)
    if obs not in OBS_PROFILES:
        pr.append(f"obs must be one of {OBS_PROFILES} (observation profiles of dr_policies.E2E_ENV), got {obs!r}")
        obs = None
    env_over = {}
    for k, v in _object(pr, "env", cfg.get("env", {}), ENV_RANGES).items():
        got = _num(pr, f"env.{k}", v, ENV_RANGES[k])
        if got is not None:
            env_over[k] = got
    nav_over = {k: v for k, v in env_over.items() if k not in REVISIT_KEYS}
    env = None if obs is None else dict(P.E2E_ENV[obs], **nav_over)
    revisit = dict(REVISIT_DEFAULTS, **{k: v for k, v in env_over.items() if k in REVISIT_KEYS})
    raw_init = cfg["init"] if "init" in cfg else (base["init"] if base else None)
    init_name, init_path, expansion = _resolve_init(pr, raw_init, obs)
    warm_default = (base["actor_warmup"] if base else 0) if init_path else 0
    warm = _num(pr, "actor_warmup", cfg.get("actor_warmup", warm_default), (int, 0, TOTAL_MAX, False, False))
    if warm is not None and total is not None and warm > total:
        pr.append(f"actor_warmup {warm} must be at most total_steps {total}")
    if warm and init_path is None:
        pr.append("actor_warmup needs init weights (it freezes a loaded actor while the critic warms up)")
    if "checkpoint_every" in cfg:
        ce = cfg["checkpoint_every"]
    else:
        ce = CHECKPOINT_DEFAULT if total is not None and total >= CHECKPOINT_DEFAULT else None
    if ce is not None:
        ce = _num(pr, "checkpoint_every", ce, (int, 1, TOTAL_MAX, False, False))
        if ce is not None and n_envs and ce % n_envs:
            pr.append(f"checkpoint_every {ce} must be a multiple of n_envs {n_envs} (exact checkpoint steps)")
        if ce is not None and total is not None and ce > total:
            pr.append(f"checkpoint_every {ce} must be at most total_steps {total}")
    mix = _mixture(pr, cfg.get("mixture", {}))
    traps = _traps(pr, cfg.get("traps"), None if n_envs is None else ppo["n_steps"] * n_envs)
    notes = cfg.get("notes", "")
    if not isinstance(notes, str):
        pr.append(f"notes must be text, got {notes!r}")
    if pr:
        raise ValueError("attempt config refused: " + "; ".join(pr))
    return {"format": CONFIG_FORMAT, "id": aid, "base_arm": arm, "init": _posix(init_path), "init_name": init_name,
            "init_expansion": expansion,
            "total_steps": total, "seed": seed, "n_envs": n_envs, "checkpoint_every": ce, "actor_warmup": warm,
            "ppo": ppo, "ppo_overrides": ppo_over, "ent_schedule": sched["ent_schedule"],
            "lr_schedule": sched["lr_schedule"], "obs": obs, "env": env, "env_overrides": env_over,
            "revisit": revisit, "mixture": mix, "traps": traps, "notes": notes}


def _traps(pr: list, raw, rollout):
    """The trap-state reset settings with their defaults, or None when the config has none."""
    if raw is None:
        return None
    given = _object(pr, "traps", raw, TRAP_RANGES)
    if isinstance(raw, dict) and "share" not in raw:
        pr.append("missing key traps.share")
    out = {k: _num(pr, f"traps.{k}", v, TRAP_RANGES[k]) for k, v in dict(TRAP_DEFAULTS, **given).items()}
    if out["refresh"] and rollout is not None and out["refresh"] < rollout:
        pr.append(f"traps.refresh must be 0 or at least one rollout ({rollout} steps), got {out['refresh']}")
    return {k: out.get(k) for k in TRAP_RANGES}


def _base_ppo(arm: str) -> dict:
    """PPO settings of a base arm: SB3 defaults, dr_train.PPO_KW, then dr_isaac_train.PROTOCOL[arm]["ppo"]."""
    merged = dict(PPO_DEFAULTS)
    merged.update(T.PPO_KW)
    merged.update(D.PROTOCOL[arm]["ppo"])
    return {k: PPO_RANGES[k][0](merged[k]) for k in PPO_RANGES}


def _mixture(pr: list, raw) -> dict:
    m = _object(pr, "mixture", raw, MIXTURE_KEYS)
    share = _num(pr, "mixture.planar_share", m.get("planar_share", 0.0), (float, 0.0, 1.0, False, True))
    levels = m.get("planar_levels", list(W.LEVELS))
    ok_levels = (isinstance(levels, list) and levels and len(set(levels)) == len(levels)
                 and all(isinstance(v, str) and v in W.LEVELS for v in levels))
    if not ok_levels:
        pr.append(f"mixture.planar_levels must be a non-empty list of distinct levels of {W.LEVELS}, got {levels!r}")
        levels = list(W.LEVELS)
    default_w = list(T.PROTOCOL[D.BASE_ARM]["level_weights"]) if list(levels) == list(W.LEVELS) else None
    weights = m.get("planar_level_weights", default_w)
    if weights is not None:
        good = (isinstance(weights, list) and len(weights) == len(levels)
                and all(isinstance(w, (int, float)) and not isinstance(w, bool) and w >= 0.0 for w in weights)
                and abs(sum(weights) - 1.0) <= 1e-9)
        if not good:
            pr.append(f"mixture.planar_level_weights must give one weight >= 0 per planar level and sum to 1, got "
                      f"{weights!r}")
            weights = None
        else:
            weights = [float(w) for w in weights]
    rng = m.get("planar_seed_range", list(T.TRAIN_SEED_RANGE))
    lo, hi = T.TRAIN_SEED_RANGE
    if not (isinstance(rng, list) and len(rng) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in rng)
            and lo <= rng[0] < rng[1] <= hi):
        pr.append(f"mixture.planar_seed_range must lie within the planar training seeds [{lo}, {hi}) (the "
                  f"held-out and validation storeys are 1000 and above), got {rng!r}")
        rng = [lo, hi]
    return {"planar_share": share, "planar_levels": list(levels), "planar_level_weights": weights,
            "planar_seed_range": [int(rng[0]), int(rng[1])]}


def load_config(path: str) -> dict:
    with open(path, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


# ------------------------------------------------------------------------------------------------ schedules
def schedule_value(spec: dict, step) -> float:
    """The schedule's value at an environment step: start up to from_step, end from to_step, linear or geometric
    (exponential) in between."""
    a, b, start, end = int(spec["from_step"]), int(spec["to_step"]), float(spec["start"]), float(spec["end"])
    if step <= a:
        return start
    if step >= b:
        return end
    f = (float(step) - a) / (b - a)
    return start + f * (end - start) if spec["kind"] == "linear" else start * (end / start) ** f


def lr_function(spec: dict, total: int):
    """SB3 learning-rate schedule (a function of progress_remaining, 1 at the start and 0 at total steps) giving
    schedule_value(spec, (1 - progress) x total); a closure over plain numbers (cloudpickle saves it by value)."""
    kind, start, end = str(spec["kind"]), float(spec["start"]), float(spec["end"])
    a, b, n = int(spec["from_step"]), int(spec["to_step"]), int(total)

    def learning_rate(progress_remaining):
        step = (1.0 - float(progress_remaining)) * n
        if step <= a:
            return start
        if step >= b:
            return end
        f = (step - a) / (b - a)
        return start + f * (end - start) if kind == "linear" else start * (end / start) ** f
    return learning_rate


def make_schedule_callback(cfg: dict):
    """SB3 callback: sets model.ent_coef from the entropy schedule at the training start and at each rollout end
    (before the PPO update that uses it); .trace lists per update {t, ent_coef, learning_rate} as used."""
    from stable_baselines3.common.callbacks import BaseCallback
    ent, lr, lr0 = cfg["ent_schedule"], cfg["lr_schedule"], float(cfg["ppo"]["learning_rate"])

    class ScheduleCallback(BaseCallback):
        def __init__(self):
            super().__init__(verbose=0)
            self.trace = []

        def _apply(self) -> None:
            if ent is not None:
                self.model.ent_coef = float(schedule_value(ent, int(self.model.num_timesteps)))

        def _on_training_start(self) -> None:
            self._apply()

        def _on_rollout_end(self) -> None:
            self._apply()
            t = int(self.model.num_timesteps)
            self.trace.append({"t": t, "ent_coef": float(self.model.ent_coef),
                               "learning_rate": float(schedule_value(lr, t)) if lr is not None else lr0})

        def _on_step(self) -> bool:
            return True

    return ScheduleCallback()


# ------------------------------------------------------------------------------------------------ storey source
class PlanarRecord(D.TrainStorey):
    """A planar procedural storey as a storey record: its own true grid and the planar grid scan (dr_world.scan), so
    an IsaacNavEnv episode on it equals a plain NavEnv episode."""

    def scan(self, xy) -> np.ndarray:
        return W.scan(self.true, xy)

    @classmethod
    def of(cls, storey) -> "PlanarRecord":
        return cls(key=f"planar_{storey.level}_{int(storey.seed)}", draw=None, storey_index=-1, floor_top=0.0,
                   storey=storey, true=W.true_grid(storey), section=None)


class MixedStoreys(D.IsaacStoreys):
    """IsaacStoreys (held-out refusal, uniform draw, reuse count) plus a planar share: each new draw is a planar
    procedural storey (seed in planar_seed_range, a level of planar_levels with planar_level_weights or uniform, as
    dr_train.RepeatStoreys) with probability planar_share, else an Isaac storey-draw of keys. planar_share 0 draws
    exactly as IsaacStoreys (no extra random number). Picklable."""

    def __init__(self, keys, reuse_steps: int = D.REUSE_STEPS, loader=None, held=None, planar_share: float = 0.0,
                 planar_levels=W.LEVELS, planar_level_weights=None, planar_seed_range=T.TRAIN_SEED_RANGE):
        super().__init__(keys, reuse_steps, loader, held)
        share = float(planar_share)
        if not 0.0 <= share < 1.0:
            raise ValueError(f"planar_share must be in [0, 1), got {planar_share}")
        lo, hi = (int(v) for v in planar_seed_range)
        if not T.TRAIN_SEED_RANGE[0] <= lo < hi <= T.TRAIN_SEED_RANGE[1]:
            raise ValueError(f"planar_seed_range {planar_seed_range} must lie within the planar training seeds "
                             f"{list(T.TRAIN_SEED_RANGE)}")
        levels = tuple(planar_levels)
        if not levels or any(v not in W.LEVELS for v in levels):
            raise ValueError(f"planar_levels must be levels of {W.LEVELS}, got {levels}")
        weights = None if planar_level_weights is None else tuple(float(w) for w in planar_level_weights)
        if weights is not None and (len(weights) != len(levels) or min(weights) < 0.0
                                    or abs(sum(weights) - 1.0) > 1e-9):
            raise ValueError("planar_level_weights must give one weight >= 0 per level and sum to 1")
        self.planar_share, self.planar_levels, self.planar_level_weights = share, levels, weights
        self.planar_seed_range = (lo, hi)

    def _planar(self, rng) -> PlanarRecord:
        last = None
        for _ in range(10):
            seed = int(rng.integers(self.planar_seed_range[0], self.planar_seed_range[1]))
            if self.planar_level_weights is None:
                level = self.planar_levels[int(rng.integers(len(self.planar_levels)))]
            else:
                level = self.planar_levels[int(np.searchsorted(np.cumsum(self.planar_level_weights), rng.random(),
                                                               side="right").clip(0, len(self.planar_levels) - 1))]
            try:
                return PlanarRecord.of(W.make_storey(seed, level))
            except RuntimeError as exc:              # no valid storey for this seed: draw another
                last = exc
        raise RuntimeError(f"no valid planar storey drawn: {last}")

    def __call__(self, rng):
        if self._rec is None or self.used >= self.reuse_steps:
            if self.planar_share > 0.0 and rng.random() < self.planar_share:
                self._rec = self._planar(rng)
            else:
                d, st = self.keys[int(rng.integers(len(self.keys)))]
                self._rec = (D.cached_train_storey if self.loader is None else self.loader)(d, st)
            self.used = 0
        return self._rec

    def describe(self) -> dict:
        out = {"class": "MixedStoreys"}
        out.update(super().describe())
        out.update(planar_share=self.planar_share, planar_levels=list(self.planar_levels),
                   planar_level_weights=None if self.planar_level_weights is None else list(self.planar_level_weights),
                   planar_seed_range=list(self.planar_seed_range))
        return out


def training_source(cfg: dict) -> MixedStoreys:
    """The training source of an attempt: the 96 training storey-draws of dr_isaac_train.split() with the config's
    planar mixture and the base arm's reuse steps."""
    m = cfg["mixture"]
    w = m["planar_level_weights"]
    return MixedStoreys(D.split()["train"], D.PROTOCOL[cfg["base_arm"]]["reuse_steps"], None, None,
                        m["planar_share"], tuple(m["planar_levels"]), None if w is None else tuple(w),
                        tuple(m["planar_seed_range"]))


def env_kwargs_of(cfg: dict) -> dict:
    """dr_isaac_train.make_vec's env_kwargs: the effective NavEnv settings and the training source."""
    return dict(cfg["env"], source=training_source(cfg))


# ------------------------------------------------------------------------------------------------ revisit term
class RevisitNavEnv(D.IsaacNavEnv):
    """dr_isaac_train.IsaacNavEnv plus a training-only revisit term (tuning_plan_attempts.md, rank 1): a move that ends
    in a world cell (floor(x / revisit_cell_m), floor(y / revisit_cell_m)) entered earlier in the episode, other than
    the cell just left, adds revisit_penalty (in [-1, 0]) to the step's reward. The start cell counts as entered; a
    refused step stays put and a move within the cell just left enters nothing, so neither costs. Observation, spaces,
    episode and ep.reward_total are IsaacNavEnv's (validation flies dr_policies.run_e2e, which never sees the term);
    step info carries revisit (bool), and revisits counts the penalised moves of the episode."""

    def __init__(self, source, revisit_penalty: float = 0.0, revisit_cell_m: float = 0.25,
                 budget_factor: int = E.BUDGET_FACTOR, **settings):
        pr = []
        pen = _num(pr, "revisit_penalty", revisit_penalty, ENV_RANGES["revisit_penalty"])
        cell = _num(pr, "revisit_cell_m", revisit_cell_m, ENV_RANGES["revisit_cell_m"])
        if pr:
            raise ValueError("; ".join(pr))
        super().__init__(source, budget_factor=budget_factor, **settings)
        self.revisit_penalty, self.revisit_cell_m = float(pen), float(cell)
        self._cells, self._cell, self.revisits = set(), None, 0

    def cell_of(self, xy) -> tuple:
        c = self.revisit_cell_m
        return (math.floor(float(xy[0]) / c + CELL_EPS), math.floor(float(xy[1]) / c + CELL_EPS))

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._cell = self.cell_of(self.ep.pos)
        self._cells, self.revisits = {self._cell}, 0
        return obs, info

    def _enter(self, xy) -> bool:
        """Book a move that ended at xy; True when it is penalised."""
        cell = self.cell_of(xy)
        hit = cell != self._cell and cell in self._cells
        self.revisits += int(hit)
        self._cells.add(cell)
        self._cell = cell
        return hit

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        hit = bool(info.get("moved")) and self._enter(self.ep.pos)
        if hit:
            reward = float(reward) + self.revisit_penalty
        info["revisit"] = hit
        return obs, float(reward), term, trunc, info


def make_env(arm: str, rank: int = 0, env_kwargs=None, revisit=None) -> RevisitNavEnv:
    """One RevisitNavEnv (dr_isaac_train.make_env with the revisit settings; its own copy of the source)."""
    kw = D._env_kwargs(arm, env_kwargs)
    kw["source"] = copy.copy(kw["source"])
    return RevisitNavEnv(**kw, **dict(REVISIT_DEFAULTS, **(revisit or {})))


def make_vec(arm: str, n_envs: int, vec: str = "subproc", env_kwargs=None, revisit=None, traps=None):
    """The harness's training VecEnv: dr_isaac_train.make_vec (IsaacNavEnv, unchanged) when the revisit term is off
    (revisit None or penalty 0), else a VecMonitor over n_envs RevisitNavEnv in subprocesses (spawn) or in this process
    (vec 'dummy'), built as dr_isaac_train.make_vec builds its environments. With traps (the config's object, share
    above 0) the environments are dr_isaac_traps.TrapNavEnv (the revisit term as given), still without a library."""
    on = bool(traps and traps.get("share"))
    if not on and (not revisit or not revisit.get("revisit_penalty")):
        return D.make_vec(arm, n_envs, vec, env_kwargs)
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
    kw = D._env_kwargs(arm, env_kwargs)
    rv = {k: float(dict(REVISIT_DEFAULTS, **(revisit or {}))[k]) for k in REVISIT_KEYS}
    if on:
        import dr_isaac_traps
        fns = [functools.partial(dr_isaac_traps.make_env, arm, i, kw, rv, traps) for i in range(int(n_envs))]
    else:
        fns = [functools.partial(make_env, arm, i, kw, rv) for i in range(int(n_envs))]
    if vec == "subproc":
        venv = SubprocVecEnv(fns, start_method="spawn")
    elif vec == "dummy":
        venv = DummyVecEnv(fns)
    else:
        raise ValueError(f"vec must be subproc or dummy, got {vec!r}")
    return VecMonitor(venv)


def _revisit_counter():
    """SB3 callback counting moves and penalised moves (step infos of RevisitNavEnv) over the training run."""
    from stable_baselines3.common.callbacks import BaseCallback

    class RevisitCount(BaseCallback):
        def __init__(self):
            super().__init__(verbose=0)
            self.moves = self.penalised = 0

        def _on_step(self) -> bool:
            for info in self.locals.get("infos") or []:
                self.moves += int(bool(info.get("moved")))
                self.penalised += int(bool(info.get("revisit")))
            return True

    return RevisitCount()


def check_device(device) -> str:
    """The device string; ValueError when it asks for cuda and torch in this process sees no GPU (for example under
    CUDA_VISIBLE_DEVICES=-1), so a cuda run never falls back to the CPU unnoticed."""
    dev = str(device)
    if dev.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise ValueError(f"device {dev} refused: torch.cuda.is_available() is False in this process "
                             f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}); nothing written")
    return dev


# ------------------------------------------------------------------------------------------------ training
def attempt_dir(attempt: str, root=None) -> str:
    if not (isinstance(attempt, str) and T.PLAIN.fullmatch(attempt)):
        raise ValueError(f"attempt id must be plain, got {attempt!r}")
    return os.path.join(TUNING_OUT if root is None else root, attempt)


def _trap_note(cfg: dict, summary=None) -> dict:
    """{"notes": text} on the trap-state resets of an attempt (dr_isaac_traps.note), {} without them."""
    if not (cfg.get("traps") or {}).get("share"):
        return {}
    import dr_isaac_traps
    return {"notes": dr_isaac_traps.note(cfg["traps"], summary)}


def _row_note(cfg: dict, summary=None) -> dict:
    """{"notes": text} of a validation record row: the config's own note for an evaluation-only attempt
    (dr_isaac_reprofile), else _trap_note."""
    if cfg.get("evaluation_only"):
        return {"notes": str(cfg.get("notes") or "evaluation only, no training")}
    return _trap_note(cfg, summary)


def _overrides(cfg: dict, traps=None) -> str:
    parts = []
    for key in ("ppo_overrides", "env_overrides"):
        if cfg.get(key):
            parts.append(f"{key.split('_')[0]} {json.dumps(cfg[key], sort_keys=True)}")
    for key in ("ent_schedule", "lr_schedule"):
        s = cfg.get(key)
        if s:
            parts.append(f"{key} {s['kind']} {s['start']:g} to {s['end']:g} over {s['from_step']}-{s['to_step']}")
    if cfg.get("mixture", {}).get("planar_share"):
        parts.append(f"planar share {cfg['mixture']['planar_share']:g}")
    parts += _trap_note(cfg, traps).values()
    return "; ".join(parts) if parts else "none"


def _checkpoints(ck_dir: str) -> list:
    found = []
    for name in os.listdir(ck_dir) if os.path.isdir(ck_dir) else ():
        m = _CKPT.fullmatch(name)
        if m:
            found.append((int(m.group(1)), name))
    return [{"name": f"ckpt_{s}", "path": _posix(os.path.join(ck_dir, n)), "sha16": T.sha16(os.path.join(ck_dir, n)),
             "steps": s} for s, n in sorted(found)]


def run_attempt(config: dict, root=None, device: str = "cpu", vec=None, threads=None, progress: bool = True,
                trap_workers: int = TRAP_WORKERS) -> dict:
    """Train one attempt (module docstring) into <root>/<id>/ and return the train log as written. trap_workers: the
    CPU processes of the trap library's flights (used with traps only; 1 flies in this process).
    ValueError for a refused config or a cuda device that torch cannot see (check_device), FileExistsError for an
    existing id and FileNotFoundError without the pre-registration, all before anything is written or built; any later
    failure writes failed.json (with the checkpoints saved so far, which validate_attempt can fly), a record row and a
    LOG.md line, then propagates."""
    cfg = validate_config(config)
    device = check_device(device)
    out = attempt_dir(cfg["id"], root)
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists: attempt ids are never reused (outputs are never overwritten)")
    if not os.path.isfile(D.PROTOCOL_DOC):
        raise FileNotFoundError(f"{D.PROTOCOL_DOC}: the pre-registration (addendum C change 5) must exist before any "
                                f"training")
    vec = ("subproc" if cfg["n_envs"] > 1 else "dummy") if vec is None else vec
    if vec not in ("subproc", "dummy"):
        raise ValueError(f"vec must be subproc or dummy, got {vec!r}")
    os.makedirs(out)
    T.write_new(os.path.join(out, "config.json"), T.json_bytes(cfg))
    t0 = time.time()
    held = {}                                        # _train puts the trap keeper here: its counts survive a failure
    try:
        log = _train(cfg, out, device, vec, threads, progress, trap_workers, held)
    except BaseException as exc:
        try:
            saved = _checkpoints(os.path.join(out, "checkpoints"))
        except OSError:                              # listed again from disk at validation (validate_attempt)
            saved = None
        doc = {"format": FAILED_FORMAT, "attempt": cfg["id"], "config": cfg, "error": f"{type(exc).__name__}: {exc}",
               "traceback": traceback.format_exc(), "wall_s": round(time.time() - t0, 1), "device": device,
               "checkpoints": saved, "failed": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha16": code_hashes()}
        if "keeper" in held:
            doc["traps"] = held["keeper"].summary()
        T.write_new(os.path.join(out, "failed.json"), T.json_bytes(doc))
        _append_record(os.path.dirname(out), [{
            "format": RECORD_FORMAT, "attempt": cfg["id"], "model": "failed", "steps": None, "n_val": 0,
            "full": False, "limit": None, "budget": None, "det_coverage": None, "sampled_coverage": None,
            "reached": False, "failed": True, "error": doc["error"], "train_wall_s": doc["wall_s"], "eval_s": None,
            "base_arm": cfg["base_arm"], "init": cfg["init_name"] or cfg["init"], "total_steps": cfg["total_steps"],
            "seed": cfg["seed"], "imported": False, "config_sha16": T.sha16(os.path.join(out, "config.json")),
            "recorded": doc["failed"], **_trap_note(cfg, doc.get("traps"))}])
        write_table(os.path.dirname(out))
        _log_line(f"dr_isaac_tune run {cfg['id']} FAILED after {doc['wall_s']} s: {doc['error']} -> "
                  f"{_posix(out)}/failed.json")
        raise
    grown = f" expanded to {cfg['obs']}" if cfg["init_expansion"] else ""
    _log_line(f"dr_isaac_tune run {cfg['id']} (base {cfg['base_arm']}, init {cfg['init_name'] or cfg['init']}{grown}, "
              f"seed {cfg['seed']}): {log['steps']} steps in {log['wall_s']} s ({cfg['n_envs']} envs, device {device}, "
              f"model on {log['device_used']}); overrides {_overrides(cfg, log.get('traps'))}; "
              f"{len(log['models'])} models -> {_posix(out)}")
    return log


def load_expanded_weights(model, expansion: dict, device: str = "cpu") -> dict:
    """Load the weights of the smaller profile's model expansion["file"] into model's policy with zero columns for the
    new inputs (dr_nets.expand_state; the optimizer is untouched); returns {parameter: [source inputs, inputs]}.
    ValueError when the file is not the one of the config any more."""
    import dr_nets
    from stable_baselines3 import PPO
    sha = T.sha16(expansion["file"])
    if sha != expansion["sha16"]:
        raise ValueError(f"init {expansion['file']} has sha16 {sha}, not {expansion['sha16']} of the config")
    src = PPO.load(expansion["file"], device=device)
    state, grown = dr_nets.expand_state(src.policy.state_dict(), model.policy.state_dict())
    model.policy.load_state_dict(state)
    return grown


def _train(cfg: dict, out: str, device: str, vec: str, threads, progress: bool,
           trap_workers: int = TRAP_WORKERS, held=None) -> dict:
    import dr_il
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
    base = D.PROTOCOL[cfg["base_arm"]]
    if threads:
        torch.set_num_threads(int(threads))
    sp = D.split()
    kw = env_kwargs_of(cfg)
    ppo = dict(cfg["ppo"])
    if cfg["lr_schedule"] is not None:
        ppo["learning_rate"] = lr_function(cfg["lr_schedule"], cfg["total_steps"])
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    rv = dict(REVISIT_DEFAULTS, **(cfg.get("revisit") or {}))
    on = bool(rv["revisit_penalty"])
    traps = cfg.get("traps") if (cfg.get("traps") or {}).get("share") else None
    more = {} if traps is None else {"traps": traps}
    if traps is not None:
        import dr_isaac_traps
    venv = make_vec(cfg["base_arm"], cfg["n_envs"], vec, kw, rv if on else None, **more)
    ck_dir = os.path.join(out, "checkpoints")
    try:
        model = PPO(base["policy"], venv, seed=int(cfg["seed"]), device=device, verbose=0,
                    policy_kwargs=base["policy_kwargs"], **ppo)
        device_used = str(model.device)
        expansion = cfg["init_expansion"]
        if expansion is not None:
            expansion = dict(expansion, parameters=load_expanded_weights(model, expansion, device))
        elif cfg["init"] is not None:
            dr_il.load_policy_weights(model, cfg["init"], device=device)
        cb = T._make_callback(progress) if traps is None else dr_isaac_traps.make_train_log(progress)
        warm_cb = dr_il.make_actor_warmup(int(cfg["actor_warmup"]))
        sched = make_schedule_callback(cfg)
        counter = _revisit_counter() if on else None
        cbs = [cb, warm_cb, sched] + ([counter] if on else [])
        if cfg["checkpoint_every"]:
            cbs.append(CheckpointCallback(save_freq=int(cfg["checkpoint_every"]) // int(cfg["n_envs"]),
                                          save_path=ck_dir, name_prefix="ckpt"))
        t0 = time.time()
        if traps is not None:                        # the first library, before the environments' first reset
            keeper = dr_isaac_traps.make_keeper(cfg, out, venv, trap_workers, progress)
            cbs.append(keeper)
            if held is not None:
                held["keeper"] = keeper
            keeper.build(model)
        model.learn(total_timesteps=int(cfg["total_steps"]), callback=CallbackList(cbs), progress_bar=False)
        wall = time.time() - t0
        buf = io.BytesIO()
        model.save(buf)
        data = buf.getvalue()
        params = T._ppo_params(model)
        steps = int(model.num_timesteps)
    finally:
        venv.close()
    final = os.path.join(out, "final.zip")
    T.write_new(final, data)
    models = _checkpoints(ck_dir) + [{"name": "final", "path": _posix(final),
                                      "sha16": hashlib.sha256(data).hexdigest()[:16], "steps": steps}]
    log = {"format": TRAIN_FORMAT, "attempt": cfg["id"], "config": cfg, "base_arm": cfg["base_arm"],
           "protocol": D.PROTOCOL_REF, "amendment": 2, "protocol_doc_sha16": T.sha16(D.PROTOCOL_DOC),
           "steps": steps, "steps_requested": int(cfg["total_steps"]), "n_envs": int(cfg["n_envs"]), "vec": vec,
           "device": device, "device_used": device_used, "threads": None if not threads else int(threads),
           "policy_class": base["policy"].__name__, "ppo": params, "schedule_trace": sched.trace,
           "env": {"class": "TrapNavEnv" if traps else "RevisitNavEnv" if on else "IsaacNavEnv", "obs": cfg["obs"],
                   "settings": cfg["env"],
                   "budget_factor": E.BUDGET_FACTOR, "sensor": D.SENSOR_NAME, "source": kw["source"].describe(),
                   "revisit": None if not on else dict(rv, term="training reward only; validation flies without it",
                                                       moves=counter.moves, penalised_moves=counter.penalised)},
           "split_sha16": sp["sha16"], "split_counts": sp.get("counts"), "started": started,
           "wall_s": round(wall, 1), "steps_per_s": round(steps / wall, 1) if wall > 0 else None,
           "curve": cb.curve, "updates": cb.updates,
           "init": {"name": cfg["init_name"], "model": cfg["init"],
                    "sha16": None if cfg["init"] is None else T.sha16(cfg["init"]), "expansion": expansion,
                    "actor_warmup": int(cfg["actor_warmup"]), "unfrozen_at": warm_cb.unfrozen_at},
           "models": models, "model_sha16": models[-1]["sha16"], "versions": T._versions(),
           "code_sha16": code_hashes()}
    if traps is not None:
        log["traps"] = keeper.summary()
    raw = T.json_bytes(log)
    T.write_new(os.path.join(out, "train.json"), raw)
    return json.loads(raw)


def _attempt_doc(attempt: str, root=None) -> dict:
    """train.json or import.json of an attempt; for a failed or interrupted attempt (failed.json, no train.json) the
    failed document with models = its checkpoints (as listed at the failure, else as found on disk) and partial True."""
    d = attempt_dir(attempt, root)
    for name in ("train.json", "import.json"):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return _read_json(p)
    p = os.path.join(d, "failed.json")
    if os.path.isfile(p):
        doc = _read_json(p)
        models = doc.get("checkpoints")
        if models is None:                       # a failed.json without the list (earlier module): the files on disk
            models = _checkpoints(os.path.join(d, "checkpoints"))
        return dict(doc, models=models, partial=True)
    raise FileNotFoundError(f"{d}: no train.json, import.json or failed.json (the attempt has not finished training)")


def attempt_models(attempt: str, root=None) -> list:
    """[{name, path, sha16, steps}] of an attempt's checkpoints (step order) and final model (checkpoints only for a
    failed or interrupted attempt)."""
    return _attempt_doc(attempt, root)["models"]


# ------------------------------------------------------------------------------------------------ evaluation
@contextlib.contextmanager
def _flown_as(obs: str, attribute: bool = False):
    """Within the block, dr_policies.run_e2e flies the obs profile's NavEnv settings (dr_isaac_train._eval_one asks
    for e2e_mask_long's) and, with attribute, records every refused step as (free on the sensor-fed online map, free
    on a grid-fed online map fed with dr_world.scan on the true grid at the same poses), as dr_isaac.run_episode.
    Yields {"refusals": [...]}; restores dr_policies on exit."""
    rec = {"refusals": []}
    if obs == D.BASE_ARM and not attribute:
        yield rec
        return
    orig_run, orig_watch = P.run_e2e, P.watch_steps

    def run_e2e(storey, model, budget=None, deterministic=True, arm="e2e", episode_kwargs=None):
        ek = dict(episode_kwargs or {})
        if attribute:
            true = W.true_grid(storey) if ek.get("true") is None else ek["true"]
            scan = ek.get("scan_fn")
            grid_online = W.OnlineMap(true, prior_occ=E._prior(storey, true))

            def sense(xy):
                m = W.scan(true, xy) if scan is None else scan(xy)
                grid_online.update(xy, W.scan(true, xy))
                return m

            def watch(ep):
                log = orig_watch(ep)
                inner = ep.step_move

                def step_move(heading):
                    k, pos = int(heading), ep.pos.copy()
                    parts = inner(heading)
                    if parts["refused_step"]:          # a refused step neither moves nor scans
                        q = pos + E.STEP_M * E.HEADINGS[k]
                        rec["refusals"].append((bool(E.segment_free(ep.online.grid(), pos, q)),
                                                bool(E.segment_free(grid_online.grid(), pos, q))))
                    return parts
                ep.step_move = step_move
                return log
            ek["true"], ek["scan_fn"] = true, sense
            P.watch_steps = watch
        try:
            res = orig_run(storey, model, budget, deterministic, arm=obs, episode_kwargs=ek or None)
        finally:
            P.watch_steps = orig_watch
        if attribute and len(rec["refusals"]) != int(res["refused"]):
            raise RuntimeError(f"{len(rec['refusals'])} refusal records for {res['refused']} refused steps")
        return res
    P.run_e2e = run_e2e
    try:
        yield rec
    finally:
        P.run_e2e = orig_run


def _eval_task(model, args: tuple, task: tuple) -> dict:
    """One flight by dr_isaac_train._eval_one (row in its form) with the obs profile, plus the refusal attribution:
    refused_online_free, refused_grid_online_free, refused_sensor_mismatch and refused_attribution (a flight with
    refused steps is replayed with the grid-fed map; counts None when the replay differs). args = (arm, seed,
    deterministic, budget, level, obs); task = (index, draw, storey)."""
    arm, seed, det, budget, level, obs = args
    with _flown_as(obs):
        row = D._eval_one(model, arm, seed, det, budget, level, task)
    att = {"refused_online_free": 0, "refused_grid_online_free": 0, "refused_sensor_mismatch": 0,
           "refused_attribution": "no refused step"}
    if int(row.get("refused") or 0) > 0:
        with _flown_as(obs, attribute=True) as rec:
            again = D._eval_one(model, arm, seed, det, budget, level, task)
        if all(again.get(k) == row.get(k) for k in REPLAY_KEYS):
            ref = rec["refusals"]
            att = {"refused_online_free": int(sum(a for a, _g in ref)),
                   "refused_grid_online_free": int(sum(g for _a, g in ref)),
                   "refused_sensor_mismatch": int(sum(a and not g for a, g in ref)),
                   "refused_attribution": "replay with a grid-fed online map (dr_isaac's rule)"}
        else:
            att = {"refused_online_free": None, "refused_grid_online_free": None, "refused_sensor_mismatch": None,
                   "refused_attribution": "the replay differed from the flight; not attributed"}
    row.update(att)
    return row


_WORKER = {"path": None, "model": None}


def _init_worker() -> None:
    import torch
    torch.set_num_threads(1)


def _worker_task(job) -> dict:
    path, args, task = job
    if _WORKER["path"] != path:
        _WORKER.update(path=path, model=D._load_model(path))
    return _eval_task(_WORKER["model"], args, task)


def _run_jobs(jobs: list, workers: int, progress: bool):
    """Rows of jobs (model or model path, args, task), in order: in this process, or in `workers` spawned processes
    that keep their storey-draw cache across models."""
    t0 = time.time()
    if int(workers) <= 1 or len(jobs) <= 1:
        cur = {"path": None, "model": None}
        for i, (model, args, task) in enumerate(jobs):
            if not isinstance(model, str):
                m = model
            else:
                if cur["path"] != model:
                    cur.update(path=model, model=D._load_model(model))
                m = cur["model"]
            yield _eval_task(m, args, task)
            if progress:
                print(f"{i + 1}/{len(jobs)} flights, {time.time() - t0:.0f} s", flush=True)
        return
    if any(not isinstance(j[0], str) for j in jobs):
        raise ValueError("workers > 1 need model paths")
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    ex = ProcessPoolExecutor(max_workers=min(int(workers), len(jobs)), initializer=_init_worker,
                             mp_context=multiprocessing.get_context("spawn"))
    try:
        for i, r in enumerate(ex.map(_worker_task, jobs)):
            yield r
            if progress:
                print(f"{i + 1}/{len(jobs)} flights, {time.time() - t0:.0f} s", flush=True)
    finally:
        ex.shutdown(cancel_futures=True)


def _guard(pairs) -> list:
    pairs = [(str(d), int(st)) for d, st in pairs]
    hs = set(D.held_out())
    bad = [p for p in pairs if p in hs]
    if bad:
        raise ValueError(f"{D.pair_key(bad[0])} is one of the 40 test storey-draws (held out); evaluation refused "
                         f"before any flight")
    return pairs


def evaluate_model(model, pairs, arm: str, obs: str, deterministic: bool = True, workers: int = 1, budget=None,
                   progress: bool = False) -> list:
    """Rows of one flight per storey-draw of pairs (storey_seed = index), _eval_task's form. model is an SB3 model or
    the path of one (a path when workers > 1); ValueError naming a held-out storey-draw before any flight."""
    pairs = _guard(pairs)
    if obs not in OBS_PROFILES:
        raise ValueError(f"obs must be one of {OBS_PROFILES}, got {obs!r}")
    args = (str(arm), 0, bool(deterministic), budget, D.LEVEL_VAL, str(obs))
    return list(_run_jobs([(model, args, (i, d, st)) for i, (d, st) in enumerate(pairs)], workers, progress))


def _share(rows, key: str):
    v = [bool(r[key]) for r in rows if r.get(key) is not None]
    return float(np.mean(v)) if v else None


def _eval_doc(attempt, m, arm, obs, det, pairs, sp, rows, limit, budget, workers) -> dict:
    mism = [r.get("refused_sensor_mismatch") for r in rows]
    return {"format": EVAL_FORMAT, "protocol": D.PROTOCOL_REF, "amendment": 2, "attempt": attempt,
            "model": {"name": m["name"], "path": m["path"], "sha16": m["sha16"], "steps": int(m["steps"])},
            "arm": arm, "obs": obs, "settings": P.E2E_ENV[obs], "seed": 0, "set": "val",
            "set_sha16": (sp.get("sha16") or {}).get("val"), "pairs": [D.pair_key(p) for p in pairs],
            "pairs_sha16": D.list_sha16(pairs), "limit": limit, "deterministic": bool(det),
            "budget_factor": E.BUDGET_FACTOR, "budget": budget, "sensor": D.SENSOR_NAME, "rows": rows,
            "coverage": D._coverage(rows), "success_share": _share(rows, "success"),
            "refused_total": int(sum(int(r["refused"]) for r in rows)),
            "refused_sensor_mismatch_total": None if None in mism else int(sum(mism)),
            "summary": T.summarize(rows), "workers": int(workers),
            "flight_s": round(float(sum(float(r.get("seconds") or 0.0) for r in rows)), 1),
            "written": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha16": code_hashes()}


def _record_row(attempt, cfg, info, m, dd, sd, n_val, limit, budget, cfg_path) -> dict:
    """One record row. full (it counts for the stop rule and the selection): all 24 validation storey-draws, no limit
    and the protocol budget (budget None). partial: the model comes from an attempt that failed or was interrupted
    (its rows count all the same). evaluation_only and user_ruling: an evaluation-only attempt (dr_isaac_reprofile)
    counts, and can be reached, only with the user's ruling in its config (_counts; s5/FIX.md)."""
    full = bool(limit is None and budget is None and n_val == FULL_VAL_N)
    det = dd["coverage"]
    ev, ruling = bool(cfg.get("evaluation_only")), (cfg.get("user_ruling") or None)
    counted = ruling is not None or not ev
    return {"format": RECORD_FORMAT, "attempt": attempt, "model": m["name"], "steps": int(m["steps"]),
            "n_val": int(n_val), "full": full, "partial": bool(info.get("partial")), "limit": limit, "budget": budget,
            "det_coverage": det, "sampled_coverage": sd["coverage"], "det_success": dd["success_share"],
            "sampled_success": sd["success_share"], "det_refused": dd["refused_total"],
            "sampled_refused": sd["refused_total"], "det_refused_sensor_mismatch": dd["refused_sensor_mismatch_total"],
            "sampled_refused_sensor_mismatch": sd["refused_sensor_mismatch_total"],
            "reached": bool(full and counted and det is not None and det >= TARGET - TARGET_TOL),
            "evaluation_only": ev, "user_ruling": ruling,
            "train_wall_s": info.get("wall_s"), "eval_s": round(float(dd["flight_s"]) + float(sd["flight_s"]), 1),
            "base_arm": cfg.get("base_arm"), "init": cfg.get("init_name") or cfg.get("init"),
            "total_steps": cfg.get("total_steps"), "seed": cfg.get("seed"), "imported": bool(cfg.get("imported")),
            "config_sha16": T.sha16(cfg_path), "model_sha16": m["sha16"],
            "recorded": time.strftime("%Y-%m-%d %H:%M:%S"), **_row_note(cfg, info.get("traps"))}


def validate_attempt(attempt: str, workers: int = 4, root=None, limit=None, budget=None,
                     progress: bool = True) -> dict:
    """Fly every checkpoint and the final model of an attempt on the validation storey-draws, deterministic and
    sampled (module docstring); append the attempt's rows to <root>/record.jsonl, regenerate <root>/record.md, add
    one LOG.md line and return {attempt, limit, n_val, reached, first_reaching, best, partial, rows, record, table}.
    A failed or interrupted attempt (failed.json, or an import made with partial=True) has its checkpoints flown and
    its rows marked partial. ValueError for a limit or a budget other than the protocol's in the main tuning folder
    (smoke only), an attempt already recorded with this limit (its "failed" row aside), an attempt without any model,
    a model file changed since it was listed or a held-out storey-draw, before any flight."""
    root = TUNING_OUT if root is None else root
    if limit is not None and T._same_dir(root, TUNING_OUT):
        raise ValueError("--limit is for the smoke only: a partial validation never enters the main tuning record; "
                         "give --root of the smoke folder")
    if budget is not None and T._same_dir(root, TUNING_OUT):
        raise ValueError(f"budget {budget} is for the smoke only: the stop rule counts validations flown with the "
                         f"protocol budget (budget None, {E.BUDGET_FACTOR} x oracle steps); give --root of the smoke "
                         f"folder")
    if limit is not None and int(limit) < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    limit = None if limit is None else int(limit)
    d = attempt_dir(attempt, root)
    cfg_path = os.path.join(d, "config.json")
    cfg = _read_json(cfg_path)
    info = _attempt_doc(attempt, root)
    models = info["models"]
    partial = bool(info.get("partial"))
    if not models:
        raise ValueError(f"{_posix(d)}: no checkpoint to validate (the attempt stopped before its first checkpoint)")
    rec_path = os.path.join(root, "record.jsonl")
    if any(r.get("attempt") == attempt and r.get("limit") == limit and not r.get("failed") for r in read_record(root)):
        raise ValueError(f"attempt {attempt} (limit {limit}) is already recorded in {_posix(rec_path)}; rows are "
                         f"appended once")
    for m in models:
        if not os.path.isfile(m["path"]) or T.sha16(m["path"]) != m["sha16"]:
            raise ValueError(f"{m['path']}: missing or changed since training (sha16 {m['sha16']} recorded)")
    sp = D.split()
    pairs = _guard(list(sp["val"])[: limit])
    arm, obs = cfg["base_arm"], cfg.get("obs", D.BASE_ARM)
    tag = "" if limit is None else f"_first{limit}"
    val_dir = os.path.join(d, "val")
    docs, todo = {}, []
    for m in models:
        for det in (True, False):
            path = os.path.join(val_dir, f"{m['name']}_{'det' if det else 'samp'}{tag}.json")
            if os.path.exists(path):                  # written once: read, check it is this model and set, reuse
                doc = _read_json(path)
                same = (doc["model"]["sha16"] == m["sha16"] and doc["deterministic"] is det
                        and doc["pairs"] == [D.pair_key(p) for p in pairs] and doc["budget"] == budget)
                if not same:
                    raise ValueError(f"{path} exists for another model, mode, storey list or budget")
                docs[(m["name"], det)] = doc
            else:
                todo.append((m, det, path))
    jobs = []
    for m, det, _path in todo:
        args = (arm, 0, det, budget, D.LEVEL_VAL, obs)
        jobs += [(m["path"], args, (i, dr, st)) for i, (dr, st) in enumerate(pairs)]
    if todo:
        os.makedirs(val_dir, exist_ok=True)
    it = _run_jobs(jobs, workers, False)
    t0 = time.time()
    for k, (m, det, path) in enumerate(todo):
        rows = [next(it) for _ in pairs]
        doc = _eval_doc(attempt, m, arm, obs, det, pairs, sp, rows, limit, budget, workers)
        raw = T.json_bytes(doc)
        T.write_new(path, raw)
        docs[(m["name"], det)] = json.loads(raw)
        if progress:
            print(f"{attempt} {m['name']} {'det' if det else 'samp'}: coverage {_f(doc['coverage'], '.3f')}, "
                  f"refused {doc['refused_total']} ({k + 1}/{len(todo)}, {time.time() - t0:.0f} s)", flush=True)
    it.close()
    rows = [_record_row(attempt, cfg, info, m, docs[(m["name"], True)], docs[(m["name"], False)], len(pairs), limit,
                        budget, cfg_path) for m in models]
    _append_record(root, rows)                       # an attempt and limit once (checked above)
    md = write_table(root)
    best, first = _best(rows), _first_reaching(rows)
    ev = ("" if not cfg.get("evaluation_only") else "; evaluation only, counted by the user's ruling"
          if cfg.get("user_ruling") else "; evaluation only, not counted without the user's ruling")
    _log_line(f"dr_isaac_tune validate {attempt}: {len(models)} models on {len(pairs)} validation storey-draws "
              f"(deterministic and sampled{'' if limit is None else f', smoke limit {limit}'}"
              f"{'' if budget is None else f', budget {budget}'}"
              f"{'; partial: the attempt failed or was interrupted' if partial else ''}{ev}); best deterministic "
              f"coverage {_f(best['det_coverage'], '.3f')} ({best['model']}), target {TARGET:.2f} "
              f"{'reached by ' + first['model'] if first else 'not reached'} -> {_posix(rec_path)}")
    return {"attempt": attempt, "limit": limit, "n_val": len(pairs), "reached": first is not None,
            "first_reaching": first, "best": best, "partial": partial, "rows": rows, "record": _posix(rec_path),
            "table": _posix(md)}


def _best(rows: list) -> dict:
    """The row with the highest deterministic coverage; ties go to more steps, then to the later row (a final model
    after the checkpoint of the same step count)."""
    return max(enumerate(rows), key=lambda ir: (-1.0 if ir[1].get("det_coverage") is None else ir[1]["det_coverage"],
                                                ir[1].get("steps") or 0, ir[0]))[1]


def _first_reaching(rows: list):
    """The earliest row at the target (fewest steps, then the earlier row), None when no row is."""
    hit = [(r.get("steps") or 0, i, r) for i, r in enumerate(rows) if r.get("reached")]
    return min(hit, key=lambda t: (t[0], t[1]))[2] if hit else None


# ------------------------------------------------------------------------------------------------ import
def _protocol_checkpoints(models_dir: str, arm: str, seed: int) -> list:
    """[{name, path, sha16, steps}] of a protocol run's checkpoints <arm>_seed<S>_<steps>_steps.zip, step order."""
    ck_dir = os.path.join(models_dir, "checkpoints")
    pat = re.compile(rf"{re.escape(arm)}_seed{int(seed)}_(\d+)_steps\.zip")
    cks = sorted((int(m.group(1)), n) for n in (os.listdir(ck_dir) if os.path.isdir(ck_dir) else ())
                 for m in [pat.fullmatch(n)] if m)
    return [{"name": f"ckpt_{s}", "path": _posix(os.path.join(ck_dir, n)), "sha16": T.sha16(os.path.join(ck_dir, n)),
             "steps": s} for s, n in cks]


def _zip_steps(path: str) -> int:
    """num_timesteps of an SB3 zip, read from its data record (plain JSON for an integer)."""
    import zipfile
    with zipfile.ZipFile(path) as z:
        return int(json.loads(z.read("data").decode("utf-8"))["num_timesteps"])


def import_protocol_run(attempt: str = A1_ID, arm: str = "e2e_isaac_ft", seed: int = 0, steps: int = A1_STEPS,
                        models_dir=None, root=None, partial: bool = False) -> dict:
    """Record dr_isaac_train's protocol run (CLI train into isaac_train/models) as an attempt: <root>/<id>/config.json
    and import.json with the train log's path and sha16, the checkpoints (step order) and the final model with sha16
    and steps. Nothing is retrained, copied or written in models_dir. FileNotFoundError when the run has not finished
    (no train log or final model), ValueError for another format, arm, seed or step count, FileExistsError for an
    existing id; all before anything is written. partial=True (CLI --partial, an explicit flag) imports an interrupted
    run without its train log: the checkpoints that exist (and a final model written without its log, steps from its
    data record), settings from dr_isaac_train.PROTOCOL, total_steps the stated count (one of the arm's
    steps_allowed); import.json and config.json say partial, and the validation rows are marked partial."""
    out = attempt_dir(attempt, root)
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists: attempt ids are never reused")
    models_dir = D.MODELS_OUT if models_dir is None else models_dir
    model_path, log_path = D.model_paths(arm, seed, models_dir)
    if partial:
        return _import_partial(attempt, arm, seed, steps, models_dir, out, model_path, log_path)
    if not (os.path.isfile(log_path) and os.path.isfile(model_path)):
        raise FileNotFoundError(f"{_posix(log_path)}: the protocol run has not finished (no train log or final "
                                f"model); nothing imported (an interrupted run: import its checkpoints with "
                                f"partial=True, CLI --partial)")
    log = _read_json(log_path)
    bad = []
    if log.get("format") != D.TRAIN_FORMAT:
        bad.append(f"format {log.get('format')!r}, not {D.TRAIN_FORMAT}")
    if log.get("arm") != arm or int(log.get("seed", -1)) != int(seed):
        bad.append(f"arm {log.get('arm')!r} seed {log.get('seed')!r}, not {arm} seed {seed}")
    if log.get("steps_chosen") != int(steps):
        bad.append(f"steps_chosen {log.get('steps_chosen')}, not {int(steps)} (amendment 2's attempt 1)")
    if bad:
        raise ValueError(f"{_posix(log_path)}: " + "; ".join(bad))
    models = _protocol_checkpoints(models_dir, arm, seed)
    every = models[0]["steps"] if models else None
    models.append({"name": "final", "path": _posix(model_path), "sha16": T.sha16(model_path),
                   "steps": int(log["steps"])})
    init = log.get("init") or {}
    ip = init.get("model")
    ipath = None if ip is None else os.path.normpath(ip if os.path.isabs(ip) else os.path.join(REPO, ip))
    cfg = {"format": CONFIG_FORMAT, "id": attempt, "imported": True, "base_arm": arm, "init": _posix(ipath),
           "init_name": None if ipath is None else next((n for n, p in INIT_MODELS.items() if T._same_dir(p, ipath)),
                                                        None),
           "total_steps": int(log["steps_chosen"]), "seed": int(seed), "n_envs": log.get("n_envs"),
           "checkpoint_every": every, "actor_warmup": init.get("actor_warmup"), "ppo": log.get("ppo"),
           "ppo_overrides": {}, "ent_schedule": None, "lr_schedule": None, "obs": D.BASE_ARM,
           "env": (log.get("env") or {}).get("settings", D.ENV_SETTINGS), "env_overrides": {},
           "mixture": {"planar_share": 0.0}, "device": log.get("device"),
           "notes": "attempt 1 of amendment 2: the dr_isaac_train protocol run (imported, not retrained); "
                    "checkpoint_every inferred from the first checkpoint"}
    doc = {"format": IMPORT_FORMAT, "attempt": attempt, "source": "dr_isaac_train protocol run (CLI train)",
           "partial": False, "arm": arm, "seed": int(seed),
           "train_log": {"path": _posix(log_path), "sha16": T.sha16(log_path)},
           "steps_chosen": int(log["steps_chosen"]), "steps": int(log["steps"]), "wall_s": log.get("wall_s"),
           "device": log.get("device"), "n_envs": log.get("n_envs"),
           "protocol_doc_sha16": log.get("protocol_doc_sha16"), "split_sha16": log.get("split_sha16"),
           "run_code_sha16": log.get("code_sha16"), "unfrozen_at": init.get("unfrozen_at"), "models": models,
           "imported": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha16": code_hashes()}
    os.makedirs(out)
    T.write_new(os.path.join(out, "config.json"), T.json_bytes(cfg))
    raw = T.json_bytes(doc)
    T.write_new(os.path.join(out, "import.json"), raw)
    _log_line(f"dr_isaac_tune import {attempt}: {arm} seed {seed} ({log['steps_chosen']} steps chosen, {log['steps']} "
              f"run, wall {log.get('wall_s')} s), {len(models) - 1} checkpoints and the final model from "
              f"{_posix(models_dir)} -> {_posix(out)}")
    return json.loads(raw)


def _import_partial(attempt, arm, seed, steps, models_dir, out, model_path, log_path) -> dict:
    """import_protocol_run(partial=True): see there."""
    if os.path.isfile(log_path):
        raise ValueError(f"{_posix(log_path)}: the run has its train log (it finished); import it without partial")
    if arm not in D.PROTOCOL:
        raise ValueError(f"arm must be one of {D.ARMS}, got {arm!r}")
    base = D.PROTOCOL[arm]
    if int(steps) not in base["steps_allowed"]:
        raise ValueError(f"steps {steps}: a protocol run of {arm} is started with one of {list(base['steps_allowed'])} "
                         f"steps (state the count it was started with)")
    models = _protocol_checkpoints(models_dir, arm, seed)
    every = models[0]["steps"] if models else None
    if os.path.isfile(model_path):               # written just before the train log: steps from its data record
        models.append({"name": "final", "path": _posix(model_path), "sha16": T.sha16(model_path),
                       "steps": _zip_steps(model_path)})
    if not models:
        raise FileNotFoundError(f"{_posix(models_dir)}: no checkpoint or final model of {arm} seed {seed}; nothing "
                                f"imported")
    ipath = base["init"]
    cfg = {"format": CONFIG_FORMAT, "id": attempt, "imported": True, "partial": True, "base_arm": arm,
           "init": _posix(ipath),
           "init_name": None if ipath is None else next((n for n, p in INIT_MODELS.items() if T._same_dir(p, ipath)),
                                                        None),
           "total_steps": int(steps), "seed": int(seed), "n_envs": int(base["n_envs"]), "checkpoint_every": every,
           "actor_warmup": int(base["actor_warmup"]), "ppo": _base_ppo(arm), "ppo_overrides": {},
           "ent_schedule": None, "lr_schedule": None, "obs": D.BASE_ARM, "env": dict(D.ENV_SETTINGS),
           "env_overrides": {}, "revisit": dict(REVISIT_DEFAULTS), "mixture": {"planar_share": 0.0}, "device": None,
           "notes": "interrupted dr_isaac_train protocol run imported without its train log (partial): settings from "
                    "dr_isaac_train.PROTOCOL, total_steps as stated, checkpoint_every inferred from the first "
                    "checkpoint"}
    doc = {"format": IMPORT_FORMAT, "attempt": attempt,
           "source": "dr_isaac_train protocol run (CLI train), interrupted: imported without its train log",
           "partial": True, "arm": arm, "seed": int(seed), "train_log": None, "steps_chosen": None,
           "steps_stated": int(steps), "steps": max(int(m["steps"]) for m in models), "wall_s": None, "device": None,
           "n_envs": int(base["n_envs"]), "protocol_doc_sha16": None, "split_sha16": None, "run_code_sha16": None,
           "unfrozen_at": None, "models": models, "imported": time.strftime("%Y-%m-%d %H:%M:%S"),
           "code_sha16": code_hashes()}
    os.makedirs(out)
    T.write_new(os.path.join(out, "config.json"), T.json_bytes(cfg))
    raw = T.json_bytes(doc)
    T.write_new(os.path.join(out, "import.json"), raw)
    _log_line(f"dr_isaac_tune import {attempt} (partial: interrupted run, no train log): {arm} seed {seed}, "
              f"{len(models)} models ({', '.join(m['name'] for m in models)}) from {_posix(models_dir)} -> "
              f"{_posix(out)}")
    return json.loads(raw)


# ------------------------------------------------------------------------------------------------ record and table
def _append_record(root: str, rows: list) -> None:
    """Append rows to <root>/record.jsonl (append-only, one JSON object per line, LF)."""
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "record.jsonl"), "ab") as fh:
        for r in rows:
            fh.write((json.dumps(T._jsonable(r), allow_nan=False) + "\n").encode("utf-8"))


def read_record(root=None) -> list:
    path = os.path.join(TUNING_OUT if root is None else root, "record.jsonl")
    if not os.path.isfile(path):
        return []
    with open(path, "rb") as fh:
        return [json.loads(x) for x in fh.read().decode("utf-8").splitlines() if x.strip()]


def _f(v, fmt: str) -> str:
    return "n/a" if v is None else format(v, fmt)


def _pair(a, b, fmt: str) -> str:
    return f"{_f(a, fmt)}/{_f(b, fmt)}"


def _validated(r: dict) -> bool:
    """A full validation row: all 24 storey-draws with the protocol budget and a deterministic coverage."""
    return bool(r.get("full") and r.get("budget") is None and r.get("det_coverage") is not None)


def _counts(r: dict) -> bool:
    """A row that counts for the stop rule and the selection: a full validation (_validated) and, for an
    evaluation-only attempt (dr_isaac_reprofile), the user's ruling (row user_ruling; s5/FIX.md)."""
    return _validated(r) and (not r.get("evaluation_only") or bool(r.get("user_ruling")))


def select_model(rows: list):
    """Amendment 2's selection over tuning record rows (record order): {"rule": "first at the target", "row"} for the
    first counting row at the target, else {"rule": "user stop", "row"}: the counting row with the highest
    deterministic coverage (ties to the later row), the model selected if the user stops now. Rows marked partial
    (a failed or interrupted attempt) count; smoke rows (limit), other budgets, failed-run rows and rows of an
    evaluation-only attempt without the user's ruling do not (_counts). None without a counting row."""
    ok = [(i, r) for i, r in enumerate(rows) if _counts(r)]
    if not ok:
        return None
    hit = next((r for _i, r in ok if r["det_coverage"] >= TARGET - TARGET_TOL), None)
    if hit is not None:
        return {"rule": "first at the target", "row": hit}
    return {"rule": "user stop", "row": max(ok, key=lambda ir: (ir[1]["det_coverage"], ir[0]))[1]}


def _name(r: dict) -> str:
    tags = ["partial"] if r.get("partial") else []
    if r.get("evaluation_only"):
        tags.append("eval only, " + ("user ruling" if r.get("user_ruling") else "not counted"))
    return f"{r['model']} ({', '.join(tags)})" if tags else str(r["model"])


def record_table(rows: list) -> str:
    """The tuning record as a Markdown page (no timestamp, so it is a pure view of the rows)."""
    attempts = list(dict.fromkeys(r["attempt"] for r in rows))
    full = list(dict.fromkeys(r["attempt"] for r in rows if r.get("full")))
    sel = select_model(rows)
    first = sel["row"] if sel is not None and sel["rule"] == "first at the target" else None
    head = ("none" if first is None else f"{first['attempt']} {first['model']} ({first['steps']:,} steps, "
            f"det {first['det_coverage']:.3f})")
    if sel is None:
        pick = "Selection: none yet (no model validated on all 24 storey-draws with the protocol budget)."
    elif first is not None:
        pick = f"Selection (first at the target): {first['attempt']} {_name(first)}, det {first['det_coverage']:.3f}."
    else:
        s = sel["row"]
        pick = f"Selection if the user stops now: {s['attempt']} {_name(s)}, det {s['det_coverage']:.3f}."
    out = ["# Isaac RL tuning record (addendum C change 5, amendment 2)", "",
           "Target: mean deterministic coverage of reachable columns of at least 0.90 on the 24 validation",
           "storey-draws; the first model at the target stops the tuning. Every validated model of every attempt is",
           "listed; failed runs are in LOG.md and their failed.json. Rows with fewer than 24 storey-draws (smoke runs)",
           "or another step budget do not count for the stop rule. (partial) marks a checkpoint of an attempt that",
           "failed or was interrupted; it counts. If the user stops, the selection is the counting model with the",
           "highest deterministic coverage (ties to the later row). After many attempts the validation figure is",
           "optimistic; the held-out test is the unbiased estimate. (eval only, not counted) marks the models of",
           "another attempt flown with another observation profile (dr_isaac_reprofile, an evaluation-only attempt);",
           "they count only with the user's ruling (eval only, user ruling).", "",
           f"Attempts: {len(attempts)} (fully validated: {len(full)}). Models: {len(rows)}. "
           f"First model at the target: {head}.", "", pick, "",
           "| attempt | model | steps | det cov | samp cov | success | refused | sensor refused | train h | "
           "eval min | n |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        tw = r.get("train_wall_s")
        ev = r.get("eval_s")
        cells = [r["attempt"], _name(r), _f(r.get("steps"), ","), _f(r.get("det_coverage"), ".3f"),
                 _f(r.get("sampled_coverage"), ".3f"), _pair(r.get("det_success"), r.get("sampled_success"), ".2f"),
                 _pair(r.get("det_refused"), r.get("sampled_refused"), "d"),
                 _pair(r.get("det_refused_sensor_mismatch"), r.get("sampled_refused_sensor_mismatch"), "d"),
                 _f(None if tw is None else tw / 3600.0, ".2f"), _f(None if ev is None else ev / 60.0, ".1f"),
                 str(r["n_val"])]
        out.append("| " + " | ".join(cells) + " |")
    out += ["", "success, refused and sensor refused: deterministic/sampled. sensor refused: refused steps free on the",
            "sensor-fed online map and not on a grid-fed one (dr_isaac's attribution). train h: training wall time of",
            "the attempt. eval min: flight compute time of both modes for the model.", ""]
    notes = {r["attempt"]: r["notes"] for r in rows if r.get("notes")}
    if notes:
        out += ["Notes:", ""] + [f"- {a}: {text}." for a, text in notes.items()] + [""]
    return "\n".join(out)


def write_table(root=None) -> str:
    """Regenerate <root>/record.md from record.jsonl (the one file that is rewritten: a view of the record)."""
    root = TUNING_OUT if root is None else root
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, "record.md")
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "xb") as fh:
        fh.write(record_table(read_record(root)).encode("utf-8"))
    os.replace(tmp, path)
    return path


# ------------------------------------------------------------------------------------------------ GPU queue
def _gpu_check(words: str) -> bool:
    r = subprocess.run([sys.executable, "-B", GPU_CHECK, words], cwd=REPO,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return r.returncode == 0


def _release(lock: str, token: str) -> None:
    owner = os.path.join(lock, "owner.txt")
    try:
        with open(owner, "rb") as fh:
            mine = fh.read().decode("utf-8") == token
    except FileNotFoundError:
        mine = False
    if not mine:
        print(f"the lock {lock} is not this queue's (owner.txt differs or is gone); left in place", flush=True)
        return
    os.remove(owner)
    os.rmdir(lock)


def _train_env(env) -> dict:
    """The training step's environment: env without CUDA_VISIBLE_DEVICES when it hides every GPU ("-1", any value
    starting with "-", or blank); any other value is kept."""
    out = dict(env)
    v = out.get("CUDA_VISIBLE_DEVICES")
    if v is not None and (not v.strip() or v.strip().startswith("-")):
        del out["CUDA_VISIBLE_DEVICES"]
    return out


def _child_cuda_available(env) -> bool:
    """torch.cuda.is_available() in a fresh process with environment env (as the training step will see it)."""
    code = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 3)"
    return subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, env=dict(env)).returncode == 0


def _failed_after_kill(attempt: str, root, code: int, device: str) -> None:
    """A training child that died before its own except block (hard kill, driver reset) left config.json and maybe
    checkpoints but no train.json, import.json or failed.json: write failed.json (checkpoints on disk) and a LOG.md
    line, so validate_attempt can fly them (round 2 review). Nothing is written when any of the three exists."""
    d = attempt_dir(attempt, root)
    if not os.path.isfile(os.path.join(d, "config.json")):
        return
    if any(os.path.exists(os.path.join(d, n)) for n in ("train.json", "import.json", "failed.json")):
        return
    cfg = _read_json(os.path.join(d, "config.json"))
    saved = _checkpoints(os.path.join(d, "checkpoints"))
    doc = {"format": FAILED_FORMAT, "attempt": attempt, "config": cfg,
           "error": f"the training child exited with code {code} without writing failed.json (hard kill)",
           "traceback": None, "wall_s": None, "device": device, "checkpoints": saved,
           "failed": time.strftime("%Y-%m-%d %H:%M:%S"), "code_sha16": code_hashes()}
    T.write_new(os.path.join(d, "failed.json"), T.json_bytes(doc))
    _log_line(f"dr_isaac_tune run {attempt} killed (child exit code {code}); failed.json written by the queue with "
              f"{len(saved)} checkpoints -> {_posix(d)}/failed.json")


def _run_child(config_path: str, raw: dict, root=None, device: str = "cuda", threads=None, progress: bool = True,
               runner=None) -> dict:
    """The queue's training step: `dr_isaac_tune.py run` in a child process whose environment is _train_env(os.environ)
    (this process keeps CUDA_VISIBLE_DEVICES for the CPU validation); RuntimeError when it exits non-zero (a failed
    run has written failed.json and its record row); returns the attempt's train log."""
    runner = subprocess.run if runner is None else runner
    cmd = [sys.executable, "-B", os.path.abspath(__file__), "run", "--config", os.path.abspath(config_path),
           "--device", str(device)]
    if root is not None:
        cmd += ["--root", os.path.abspath(root)]
    if threads:
        cmd += ["--threads", str(int(threads))]
    r = runner(cmd, cwd=REPO, env=_train_env(os.environ))
    if r.returncode != 0:
        _failed_after_kill(raw["id"], root, r.returncode, device)
        raise RuntimeError(f"the training step exited with code {r.returncode}: {' '.join(cmd[3:])}")
    return _attempt_doc(raw["id"], root)


def queue(config_path: str, workers: int = 4, words=None, device: str = "cuda", root=None, lock: str = GPU_LOCK,
          poll_s: float = 60, retry_s: float = 120, threads=None, sleep=time.sleep, gpu_check=None, run=None,
          validate=None, cuda_check=None) -> dict:
    """Resolve and validate the config, check that a cuda device is visible to the training step (cuda_check(env) on
    _train_env(os.environ); ValueError otherwise), wait until the GPU lock folder is gone, run gpu_check "<words>"
    (again every retry_s seconds while it refuses), take the lock (mkdir, owner.txt), train (by default _run_child:
    a child process without CUDA_VISIBLE_DEVICES=-1), release the lock (also after a failure), then validate on the
    CPU in this process (CUDA_VISIBLE_DEVICES kept); returns the validation result. The config, the placeholder init,
    the attempt id and the device are checked before any wait, lock or folder."""
    raw = resolve_init(load_config(config_path))
    cfg = validate_config(raw)
    out = attempt_dir(cfg["id"], root)
    if os.path.exists(out):
        raise FileExistsError(f"{out} exists: attempt ids are never reused")
    if str(device).startswith("cuda"):
        cuda_check = _child_cuda_available if cuda_check is None else cuda_check
        if not cuda_check(_train_env(os.environ)):
            raise ValueError(f"device {device} refused: torch sees no GPU in the training step's environment "
                             f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r} here, removed there "
                             f"when it hides every GPU); nothing locked")
    words = f"Isaac RL tuning {cfg['id']}" if words is None else str(words)
    gpu_check = _gpu_check if gpu_check is None else gpu_check
    run = functools.partial(_run_child, config_path) if run is None else run
    validate = validate_attempt if validate is None else validate
    os.makedirs(os.path.dirname(os.path.abspath(lock)), exist_ok=True)
    while True:
        while os.path.exists(lock):
            sleep(poll_s)
        if not gpu_check(words):
            sleep(retry_s)
            continue
        try:
            os.mkdir(lock)
        except FileExistsError:                       # another job took it between the check and the mkdir
            continue
        break
    token = f"{words} {time.strftime('%Y-%m-%d %H:%M:%S')} pid {os.getpid()}\n"
    try:
        T.write_new(os.path.join(lock, "owner.txt"), token.encode("utf-8"))
        run(raw, root=root, device=device, threads=threads, progress=True)
    finally:
        _release(lock, token)
    return validate(cfg["id"], workers=workers, root=root)


# ------------------------------------------------------------------------------------------------ CLI
def _print_result(res: dict) -> None:
    for r in res["rows"]:
        print(f"{r['attempt']} {r['model']} ({r['steps']} steps): det {_f(r['det_coverage'], '.3f')}, sampled "
              f"{_f(r['sampled_coverage'], '.3f')}, refused {r['det_refused']}/{r['sampled_refused']}")
    print(f"target {TARGET:.2f} {'reached' if res['reached'] else 'not reached'}; record {res['record']}, table "
          f"{res['table']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Tuning attempts of drone RL on Isaac storey-draws (change 5, "
                                             "amendment 2)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="train one attempt from a config file")
    r.add_argument("--config", required=True)
    r.add_argument("--root", default=None, help="default work/out/samedata/drone/isaac_train/tuning")
    r.add_argument("--device", default="cpu")
    r.add_argument("--vec", choices=("subproc", "dummy"), default=None)
    r.add_argument("--threads", type=int, default=None, help="torch threads of the learner")
    r.add_argument("--trap-workers", type=int, default=TRAP_WORKERS,
                   help="CPU processes of the trap library's flights (configs with traps only)")
    v = sub.add_parser("validate", help="fly every checkpoint and the final model on the validation storey-draws")
    v.add_argument("--attempt", required=True)
    v.add_argument("--workers", type=int, default=4)
    v.add_argument("--limit", type=int, default=None, help="smoke only: the first N validation storey-draws")
    v.add_argument("--root", default=None)
    i = sub.add_parser("import-protocol-run", help="record dr_isaac_train's protocol run (attempt 1) as an attempt")
    i.add_argument("--id", required=True, help=f"attempt id ({A1_ID} for attempt 1)")
    i.add_argument("--arm", default="e2e_isaac_ft", choices=D.ARMS)
    i.add_argument("--steps", type=int, default=A1_STEPS, help="the step count the run must have chosen")
    i.add_argument("--models-dir", default=None, help="default work/out/samedata/drone/isaac_train/models")
    i.add_argument("--root", default=None)
    i.add_argument("--partial", action="store_true",
                   help="the run was interrupted: import the checkpoints that exist, without the train log")
    t = sub.add_parser("table", help="regenerate record.md from record.jsonl")
    t.add_argument("--root", default=None)
    q = sub.add_parser("queue", help="wait for the GPU lock, gpu_check, train on the GPU, release, validate on the CPU")
    q.add_argument("--config", required=True)
    q.add_argument("--workers", type=int, default=4)
    q.add_argument("--words", default=None, help='gpu_check words (default "Isaac RL tuning <id>")')
    q.add_argument("--device", default="cuda")
    q.add_argument("--threads", type=int, default=None)
    q.add_argument("--root", default=None)
    q.add_argument("--lock", default=GPU_LOCK)
    args = ap.parse_args(argv)
    if args.cmd in ("run", "validate", "import-protocol-run", "queue"):
        _below_normal()
    try:
        if args.cmd == "run":
            log = run_attempt(resolve_init(load_config(args.config)), root=args.root, device=args.device,
                              vec=args.vec, threads=args.threads, progress=True, trap_workers=args.trap_workers)
            print(f"dr_isaac_tune run {log['attempt']}: {log['steps']} steps in {log['wall_s']} s, "
                  f"{len(log['models'])} models -> {_posix(attempt_dir(log['attempt'], args.root))}")
        elif args.cmd == "validate":
            _print_result(validate_attempt(args.attempt, workers=args.workers, root=args.root, limit=args.limit))
        elif args.cmd == "import-protocol-run":
            doc = import_protocol_run(args.id, arm=args.arm, steps=args.steps, models_dir=args.models_dir,
                                      root=args.root, partial=args.partial)
            print(f"dr_isaac_tune import {args.id}: {len(doc['models'])} models (wall {doc['wall_s']} s"
                  f"{', partial' if doc['partial'] else ''})")
        elif args.cmd == "table":
            print(_posix(write_table(args.root)))
        else:
            _print_result(queue(args.config, workers=args.workers, words=args.words, device=args.device,
                                root=args.root, lock=args.lock, threads=args.threads))
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    # run through the importable module, so that spawned workers get its classes and functions by reference
    import dr_isaac_tune
    dr_isaac_tune.main()
