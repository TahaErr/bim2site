"""Drone RL training on Isaac Sim storey-draws: Isaac Sim's own scene triangles in the fast kinematic loop.

Brief .superpowers/sdd/2026-12-21-drone-isaac-train/brief.md (user request of 21 Dec 2026, Isaac Sim training code in
parallel to the Isaac test of addendum C change 4); pre-registration docs/superpowers/specs/
2026-12-21-lockin-protocol-addC-change5.md (PROTOCOL_DOC; training refuses to start without it). No Isaac Sim app in
the loop: a storey-draw is exported by dr_isaac.load_storey (collision prisms of the flight plane as the true grid,
the drawn triangles for the sensor), the drone flies dr_env's kinematic episode, and the range sensor is the
flight-plane cross-section of the drawn triangles, equal to dr_isaac.mesh_scan within 1e-9 m at poses not on the line
of a drawn face (see Rules). scripts/isaac and scripts/cmp728
are imported, never edited; dr_isaac, dr_env, dr_policies and dr_train are imported and not edited (their code
hashes are recorded by the running Isaac test, so even additive edits would mark its episodes as mixed code).

Public API (plan frame = the scene's world x and y in metres):
    ARMS, BASE_ARM = "e2e_mask_long", ENV_SETTINGS (dr_policies.E2E_ENV[BASE_ARM]), PROTOCOL {arm: settings}
    VAL_N = 24, VAL_SEED = 1, LEVEL_VAL = "isaac_val", SENSOR_TOL_M = 1e-9, OUT, MODELS_OUT, PROTOCOL_DOC
    TEST_SHA16 = "262f60b6f050d900" (change 5's test hash); protocol_settings(arm, total, n_envs, ...) -> bool
    pair_key(pair) -> "<draw>_s<storey>"; list_sha16(pairs) -> sha256 of the keys, one per line (LF), first 16 hex
    held_out() -> the 40 test storey-draws dr_isaac.select_storeys(40, 0), cached per process; ValueError naming both
        hashes when their list_sha16 is not TEST_SHA16
    split(val_n=24, seed=1) -> {"test", "val", "train", "sha16", "val_n", "seed", "counts"}
    section_segments(tri, z) -> (M, 6) cross-section segments [px, py, qx, qy, nx, ny] of triangles at height z
    Section (segments, outline, area, z), Section.of(segments, outline, z)
    fast_scan(section, xy, n_beams=360, max_range=6.0) -> ranges in dr_world.scan's beam order
    TrainStorey (key, draw, storey_index, floor_top, storey, true, section; .scan(xy)); train_storey_of(isaac_storey)
    load_train_storey(draw, storey), cached_train_storey(draw, storey) (per-process LRU of CACHE_MAX records)
    IsaacStoreys(keys, reuse_steps=500, loader=None, held=None) - storey source; IsaacNavEnv(source, ...)
    make_env(arm, rank, env_kwargs), make_vec(arm, n_envs, vec, env_kwargs), model_paths(arm, seed, out_dir)
    train(arm, seed, ...) -> train log; evaluate(model, pairs, arm, ...) -> rows; eval_run(...) -> eval document
    speed(...) -> measured steps per second
    CLI: python -B scripts/samedata/dr_isaac_train.py split | train | eval | speed (main's --help)

Rules (brief requirements 1 to 6):
- Split: the 40 test storey-draws (dr_isaac.select_storeys(40, 0)) are held out completely. load_train_storey,
  cached_train_storey, IsaacStoreys and evaluate refuse any of them (ValueError naming it) before anything is loaded or
  flown. held_out() first checks that list against change 5's test hash TEST_SHA16 and refuses a mismatch (ValueError
  naming both hashes), so split, every load and every flight refuse too. Of the other 120 formwork_deck storey-draws,
  VAL_N = 24 form the validation set and 96 the training set. All 160 storey-draws are draws of 4 storeys (2 to 5) of
  one building sharing one slab plan (same building, new prop layouts); the test took 10 per storey, so the pool has
  no storey 2 draw (storeys 3, 4, 5: 20, 40, 60).
- Sensor: fast_scan equals dr_isaac.mesh_scan (raycast.first_hit on the drawn triangles at floor_top + 1.5 m, outline
  contact, max_range; zeros for a pose not strictly inside the outline) within SENSOR_TOL_M on every beam for poses
  not on the line of a drawn face (tests: 3 storey-draws x 40 poses, measured about 1e-13 m; poses moved 1e-6 or
  1e-4 m off face lines; equal greedy flights). At a pose on such a line both sensors are ill-conditioned on the beam
  along it (the reference itself rounds) and can differ there (c065_d07_s4: 4 of 300 constructed poses, one beam
  each, up to 0.75 m; the fix round of the report).
- Environment: dr_env.NavEnv with ENV_SETTINGS (the e2e_mask_long arm's observation and action spaces, rewards,
  shaping, masking flags and time feature), the Episode on the storey's true grid (the collision prisms, IsaacStorey.
  true) with the record's sensor; budget 4 x dr_env.oracle_steps as in every test.

Builder choices (each in the report):
- Validation set: per storey, VAL_N times the storey's share of the pool (largest remainder; 4, 8 and 12), the first
  of numpy.random.default_rng([VAL_SEED, storey]).permutation of the storey's pool in key order; lists sorted by key.
  VAL_SEED 1 keeps the draw apart from select_storeys' default_rng([0, storey]) streams.
- Section: a triangle that crosses the plane (some corner below or on it and some above or on it, not all on it)
  gives the segment between its two plane points (corners on the plane and strict edge crossings; there are at most
  two); a segment of zero length (a corner touching the plane) is dropped. nx, ny are the horizontal coefficients of
  Moller and Trumbore's determinant for a horizontal ray (det = dx nx + dy ny), so a beam meets a segment exactly when
  first_hit would meet its triangle: |det| > 1e-12, t > 1e-12, the crossing inside the segment (ends included).
- fast_scan culls the segments farther than the longest beam (outline distance capped at max_range), tests each
  remaining segment against the beams of the angle it subtends plus one beam either side, and keeps per beam the
  nearest hit not beyond the outline distance; beam directions are math.cos and math.sin of dr_world.beam_angles, as
  mesh_scan's are.
- TrainStorey keeps the exported dr_world.Storey (with its true-grid cache), the true grid and the section, and drops
  the scene meshes (an IsaacStorey with meshes takes about 0.7 GB in a worker); cached_train_storey keeps the last
  CACHE_MAX = 24 records per process (a load takes 1.2 to 2.3 s).
- IsaacStoreys draws a training storey-draw uniformly with the environment's np_random and keeps it for further
  episodes until REUSE_STEPS = 500 environment steps were flown on it (dr_train.E2E_REUSE_STEPS; Isaac episodes are
  about 2,000 to 2,600 steps, so in practice every episode draws anew). No planar storey and no other Isaac storey
  state is mixed in (change 5).
- Arms (change 5): e2e_isaac_ft starts from e2e_mask_long_seed0.zip (policy weights, fresh optimizer) with the actor
  frozen for the first 100,000 steps (critic warm-up, dr_il.make_actor_warmup, as the e2e_il arm), 2,000,000 or
  4,000,000 steps (the user's pick before the run; steps_allowed, 2,000,000 when none is given); e2e_isaac_scratch
  starts from random weights, 8,000,000 steps; both 16 environments and e2e_mask_long's PPO settings. Nothing is
  registered in dr_policies or dr_train (see above); evaluate flies dr_policies.run_e2e with the e2e_mask_long settings
  and names the rows by the arm.
- Training writes <arm>_seed<S>.zip and <arm>_seed<S>_train.json once (MODELS_OUT takes protocol settings only, as
  dr_train: a step count in the arm's steps_allowed, the arm's n_envs and actor warm-up, a training seed; the log
  records steps_chosen and steps_allowed); checkpoints go to <out_dir>/checkpoints, names never repeat. The CLI writes
  a LOG.md line only for runs in MODELS_OUT.
- Evaluation (validation and training storey-draws only): every storey-draw once, deterministic unless sampled; a
  sampled episode seeds torch with dr_train.sample_seed(arm, seed, level, index); rows in dr_train.eval_row form plus
  key, draw and storey; coverage = mean over storey-draws of columns viewed / reachable (dr_score's coverage).
"""
from __future__ import annotations

import argparse
import collections
import copy
import functools
import hashlib
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts", "cmp728"))
sys.path.insert(0, os.path.join(REPO, "scripts", "isaac"))

import dr_env as E  # noqa: E402
import dr_isaac as I  # noqa: E402
import dr_policies as P  # noqa: E402
import dr_train as T  # noqa: E402
import dr_world as W  # noqa: E402

import gymnasium as gym  # noqa: E402

# ------------------------------------------------------------------------------------------------ protocol
BASE_ARM = "e2e_mask_long"
ENV_SETTINGS = dict(P.E2E_ENV[BASE_ARM])
REUSE_STEPS = T.E2E_REUSE_STEPS
_BASE = T.PROTOCOL[BASE_ARM]
PROTOCOL = {
    # change 5: fine-tune of the best planar model (e2e_mask_long) on the Isaac training storey-draws; the user picks
    # 2,000,000 or 4,000,000 steps before the run (steps_allowed; "steps" is the count used when none is given)
    "e2e_isaac_ft": {"steps": 2_000_000, "steps_allowed": (2_000_000, 4_000_000), "n_envs": 16,
                     "policy": _BASE["policy"], "policy_kwargs": _BASE["policy_kwargs"], "ppo": dict(_BASE["ppo"]),
                     "reuse_steps": REUSE_STEPS, "init": T.model_paths(BASE_ARM, 0)[0], "actor_warmup": 100_000},
    # change 5, optional: the same network from random weights
    "e2e_isaac_scratch": {"steps": 8_000_000, "steps_allowed": (8_000_000,), "n_envs": 16, "policy": _BASE["policy"],
                          "policy_kwargs": _BASE["policy_kwargs"], "ppo": dict(_BASE["ppo"]),
                          "reuse_steps": REUSE_STEPS, "init": None, "actor_warmup": 0},
}
ARMS = tuple(PROTOCOL)
VAL_N = 24
VAL_SEED = 1
LEVEL_VAL = "isaac_val"
SENSOR_TOL_M = 1e-9
SENSOR_NAME = ("flight-plane section of the drawn triangles (= dr_isaac.mesh_scan within 1e-9 m at poses not on the "
               "line of a drawn face)")
# change 5's test hash, list_sha16 of dr_isaac.select_storeys(40, 0); a test ties it to the doc
TEST_SHA16 = "262f60b6f050d900"
MT_EPS = 1e-12                     # raycast._EPS: Moller-Trumbore's determinant and distance thresholds
CACHE_MAX = 24
OUT = os.path.join(T.DRONE, "isaac_train")
MODELS_OUT = os.path.join(OUT, "models")
PROTOCOL_DOC = os.path.join(REPO, "docs", "superpowers", "specs", "2026-12-21-lockin-protocol-addC-change5.md")
PROTOCOL_REF = "docs/superpowers/specs/2026-12-21-lockin-protocol-addC-change5.md"
TRAIN_FORMAT = "drone-isaac-train/1"
EVAL_FORMAT = "drone-isaac-train-eval/1"
_EDGES = ((0, 1), (1, 2), (2, 0))


def code_hashes() -> dict:
    return dict(T.code_hashes(), **{"dr_isaac.py": T.sha16(os.path.join(HERE, "dr_isaac.py")),
                                    "dr_isaac_train.py": T.sha16(os.path.abspath(__file__))})


def _posix(path: str) -> str:
    return str(path).replace("\\", "/")


# ------------------------------------------------------------------------------------------------ split
def pair_key(pair) -> str:
    d, st = pair
    return f"{d}_s{int(st)}"


def list_sha16(pairs) -> str:
    """First 16 hex of sha256 over the keys "<draw>_s<storey>", one per line, each ended by LF (UTF-8)."""
    return hashlib.sha256("".join(pair_key(p) + "\n" for p in pairs).encode("utf-8")).hexdigest()[:16]


@functools.lru_cache(maxsize=1)
def held_out() -> tuple:
    """The 40 test storey-draws of addendum C change 4, dr_isaac.select_storeys(40, 0), as (draw, storey) pairs.
    ValueError naming both hashes when their list_sha16 is not change 5's test hash TEST_SHA16 (nothing is cached
    then, and every load, split and flight that asks for the held-out list refuses before it starts)."""
    pairs = tuple((str(d), int(st)) for d, st in I.select_storeys(I.N_STOREYS, I.SEED))
    got = list_sha16(pairs)
    if got != TEST_SHA16:
        raise ValueError(f"the held-out list dr_isaac.select_storeys({I.N_STOREYS}, {I.SEED}) has sha16 {got}, not "
                         f"the pre-registered test hash {TEST_SHA16} of change 5; refused before any load or flight")
    return pairs


def _quota(sizes: dict, n: int) -> dict:
    total = sum(sizes.values())
    raw = {k: n * v / total for k, v in sizes.items()}
    out = {k: int(math.floor(r)) for k, r in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[:n - sum(out.values())]:
        out[k] += 1
    return out


def split(val_n: int = VAL_N, seed: int = VAL_SEED) -> dict:
    """The test storey-draws (held_out, in select_storeys order) and the validation and training storey-draws of the
    other formwork_deck storey-draws (module docstring), with list_sha16 of each list and per-storey counts."""
    test = list(held_out())
    held = set(test)
    pool = [(str(d), int(st)) for d, st in I.formwork_deck_storeys() if (d, st) not in held]
    by = collections.defaultdict(list)
    for p in sorted(pool):
        by[p[1]].append(p)
    if not 0 < int(val_n) < len(pool):
        raise ValueError(f"val_n must be 1 to {len(pool) - 1}, got {val_n}")
    quota = _quota({k: len(v) for k, v in by.items()}, int(val_n))
    val = []
    for k in sorted(by):
        perm = np.random.default_rng([int(seed), int(k)]).permutation(len(by[k]))
        val += [by[k][i] for i in perm[:quota[k]]]
    val = sorted(val)
    vs = set(val)
    train = sorted(p for p in pool if p not in vs)
    counts = {name: dict(sorted(collections.Counter(st for _, st in lst).items()))
              for name, lst in (("test", test), ("val", val), ("train", train))}
    return {"test": test, "val": val, "train": train, "val_n": int(val_n), "seed": int(seed), "counts": counts,
            "sha16": {"test": list_sha16(test), "val": list_sha16(val), "train": list_sha16(train)}}


def _refuse_held_out(draw, storey) -> None:
    if (str(draw), int(storey)) in set(held_out()):
        raise ValueError(f"storey-draw {draw} storey {int(storey)} is one of the 40 test storey-draws (held out); "
                         f"refused, it is never loaded for training or validation")


# ------------------------------------------------------------------------------------------------ sensor
def section_segments(tri, z: float) -> np.ndarray:
    """(M, 6) segments [px, py, qx, qy, nx, ny] where the triangles (T, 3, 3) cross the plane at height z (module
    docstring); empty (0, 6) when none does."""
    tri = np.asarray(tri, float).reshape(-1, 3, 3)
    d = tri[:, :, 2] - float(z)
    keep = (d.min(1) <= 0.0) & (d.max(1) >= 0.0) & (d != 0.0).any(1)
    tr, dd = tri[keep], d[keep]
    pts = np.full((len(tr), 6, 2), np.nan)
    for k, (i, j) in enumerate(_EDGES):
        on = dd[:, i] == 0.0
        pts[on, k] = tr[on, i, :2]
        cr = dd[:, i] * dd[:, j] < 0.0
        f = dd[cr, i] / (dd[cr, i] - dd[cr, j])
        pts[cr, 3 + k] = tr[cr, i, :2] + f[:, None] * (tr[cr, j, :2] - tr[cr, i, :2])
    ok = ~np.isnan(pts[:, :, 0])
    cnt = ok.sum(1)
    if (cnt > 2).any():
        raise RuntimeError("a triangle gave more than two plane points")
    sel = cnt == 2
    order = np.argsort(~ok[sel], axis=1, kind="stable")[:, :2]
    two = np.take_along_axis(pts[sel], order[:, :, None], axis=1)
    e1 = tr[sel, 1] - tr[sel, 0]
    e2 = tr[sel, 2] - tr[sel, 0]
    nx = e1[:, 2] * e2[:, 1] - e1[:, 1] * e2[:, 2]
    ny = e1[:, 0] * e2[:, 2] - e1[:, 2] * e2[:, 0]
    seg = np.column_stack([two[:, 0, 0], two[:, 0, 1], two[:, 1, 0], two[:, 1, 1], nx, ny]).reshape(-1, 6)
    return np.ascontiguousarray(seg[(seg[:, 0] != seg[:, 2]) | (seg[:, 1] != seg[:, 3])])


@dataclass(eq=False)
class Section:
    """The flight plane of one storey-draw: segments (M, 6), outline (K, 2), area (prepared shapely polygon of the
    outline) and z (the flight height)."""

    segments: np.ndarray
    outline: np.ndarray
    area: object
    z: float

    @classmethod
    def of(cls, segments, outline, z: float) -> "Section":
        import shapely
        ol = np.asarray(outline, float)[:, :2]
        area = shapely.Polygon(ol)
        shapely.prepare(area)
        return cls(np.ascontiguousarray(np.asarray(segments, float).reshape(-1, 6)), ol, area, float(z))


@functools.lru_cache(maxsize=8)
def _dirs(n: int) -> tuple:
    ang = W.beam_angles(n)
    return ang, np.array([math.cos(a) for a in ang]), np.array([math.sin(a) for a in ang])


def fast_scan(sec: Section, xy, n_beams: int = W.N_BEAMS, max_range: float = W.MAX_RANGE) -> np.ndarray:
    """Ranges (n_beams,) in m on the section, in dr_world.scan's beam order: the nearest of the first segment hit,
    the beam's first contact with the outline and max_range; zeros when xy is not strictly inside the outline. Equal
    to dr_isaac.mesh_scan on the same storey-draw within SENSOR_TOL_M when xy is not on the line of a drawn face; on
    such a line both are ill-conditioned on the beam along it and can differ (module docstring)."""
    import shapely
    xy = np.asarray(xy, float)[:2]
    n = int(n_beams)
    ang, cs, sn = _dirs(n)
    if not bool(shapely.contains_xy(sec.area, float(xy[0]), float(xy[1]))):
        return np.zeros(n)
    out = np.minimum(I.outline_ranges(sec.outline, xy, ang), float(max_range))
    S = sec.segments
    if not len(S):
        return out
    lim = float(out.max())
    px, py = S[:, 0] - xy[0], S[:, 1] - xy[1]
    ex, ey = S[:, 2] - S[:, 0], S[:, 3] - S[:, 1]
    tt = np.clip(-(px * ex + py * ey) / (ex * ex + ey * ey), 0.0, 1.0)
    cx, cy = px + tt * ex, py + tt * ey
    near = np.flatnonzero(cx * cx + cy * cy <= lim * lim)
    if not len(near):
        return out
    px, py, ex, ey = px[near], py[near], ex[near], ey[near]
    nx, ny = S[near, 4], S[near, 5]
    a0 = np.arctan2(py, px)
    da = np.remainder(np.arctan2(py + ey, px + ex) - a0 + np.pi, 2.0 * np.pi) - np.pi
    step = 2.0 * np.pi / n
    k0 = np.floor((a0 + np.minimum(da, 0.0)) / step).astype(np.int64) - 1
    k1 = np.ceil((a0 + np.maximum(da, 0.0)) / step).astype(np.int64) + 1
    cnt = np.minimum(k1 - k0 + 1, n)
    seg = np.repeat(np.arange(len(near)), cnt)
    off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    k = (k0[seg] + off) % n
    dx, dy = cs[k], sn[k]
    wx, wy, sx, sy = px[seg], py[seg], ex[seg], ey[seg]
    den = dx * sy - dy * sx
    det = dx * nx[seg] + dy * ny[seg]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (wx * sy - wy * sx) / den
        u = (wx * dy - wy * dx) / den
    ok = (np.abs(det) > MT_EPS) & (den != 0.0) & (t > MT_EPS) & (u >= 0.0) & (u <= 1.0)
    hit = np.full(n, np.inf)
    np.minimum.at(hit, k[ok], t[ok])
    return np.minimum(out, hit)


# ------------------------------------------------------------------------------------------------ storeys
@dataclass(eq=False)
class TrainStorey:
    """One storey-draw for training and validation: key "<draw>_s<storey>", the exported dr_world.Storey (its grid
    cache holds true), the true grid (collision prisms of the flight plane) and the flight-plane Section."""

    key: str
    draw: str
    storey_index: int
    floor_top: float
    storey: W.Storey
    true: object
    section: Section | None

    def scan(self, xy) -> np.ndarray:
        return fast_scan(self.section, xy)


def train_storey_of(s) -> TrainStorey:
    """The TrainStorey of a dr_isaac.IsaacStorey (same storey and true grid objects; the meshes are not kept)."""
    z = float(s.floor_top) + I.FLIGHT_H_M
    sec = Section.of(section_segments(s.meshes.tri, z), s.storey.outline, z)
    return TrainStorey(key=s.key, draw=s.draw, storey_index=int(s.storey_index), floor_top=float(s.floor_top),
                       storey=s.storey, true=s.true, section=sec)


def load_train_storey(draw: str, storey: int) -> TrainStorey:
    """dr_isaac.load_storey(draw, storey) as a TrainStorey; ValueError naming it for a held-out storey-draw, before
    anything is loaded."""
    _refuse_held_out(draw, storey)
    return train_storey_of(I.load_storey(str(draw), int(storey)))


_STOREYS: collections.OrderedDict = collections.OrderedDict()


def cached_train_storey(draw: str, storey: int) -> TrainStorey:
    """load_train_storey through a per-process LRU of CACHE_MAX records (held-out storey-draws refused first)."""
    _refuse_held_out(draw, storey)
    key = (str(draw), int(storey))
    if key in _STOREYS:
        _STOREYS.move_to_end(key)
        return _STOREYS[key]
    rec = load_train_storey(*key)
    _STOREYS[key] = rec
    while len(_STOREYS) > CACHE_MAX:
        _STOREYS.popitem(last=False)
    return rec


class IsaacStoreys:
    """Storey source of IsaacNavEnv: draws one of keys uniformly with the environment's np_random and keeps it until
    `used` (environment steps flown on it, counted by the environment) reaches reuse_steps; reuse_steps 0 draws every
    episode. loader(draw, storey) -> TrainStorey (None: cached_train_storey, looked up at each load). ValueError for
    an empty list or a held-out storey-draw (held: the held-out pairs, held_out() when None). Picklable."""

    def __init__(self, keys, reuse_steps: int = REUSE_STEPS, loader=None, held=None):
        self.keys = [(str(d), int(st)) for d, st in keys]
        if not self.keys:
            raise ValueError("the storey list is empty")
        hs = set(held_out() if held is None else ((str(d), int(st)) for d, st in held))
        bad = [k for k in self.keys if k in hs]
        if bad:
            raise ValueError(f"{pair_key(bad[0])} is one of the 40 test storey-draws (held out); refused")
        self.reuse_steps = max(0, int(reuse_steps))
        self.loader = loader
        self.used = 0
        self._rec = None

    def __call__(self, rng) -> TrainStorey:
        if self._rec is None or self.used >= self.reuse_steps:
            d, st = self.keys[int(rng.integers(len(self.keys)))]
            self._rec = (cached_train_storey if self.loader is None else self.loader)(d, st)
            self.used = 0
        return self._rec

    def describe(self) -> dict:
        return {"n_keys": len(self.keys), "keys_sha16": list_sha16(self.keys), "reuse_steps": self.reuse_steps,
                "loader": "cached_train_storey" if self.loader is None else repr(self.loader)}


class IsaacNavEnv(E.NavEnv):
    """dr_env.NavEnv with ENV_SETTINGS on storey-draws of a source: each reset without an explicit storey draws a
    TrainStorey (seeding np_random first when a seed is given) and flies the Episode on its true grid with its
    sensor; each step adds one to source.used. reset's info carries the storey-draw's key."""

    def __init__(self, source, budget_factor: int = E.BUDGET_FACTOR, **settings):
        kw = dict(ENV_SETTINGS)
        kw.update(settings)
        super().__init__(storey=None, budget_factor=budget_factor, **kw)
        self.source = source
        self.record = None

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        self.record = None
        if options.get("storey") is None:
            gym.Env.reset(self, seed=seed)
            seed = None
            self.record = self.source(self.np_random)
            options["storey"] = self.record.storey
            options["episode_kwargs"] = {"true": self.record.true, "scan_fn": self.record.scan}
        obs, info = super().reset(seed=seed, options=options)
        if self.record is not None:
            info["key"] = self.record.key
        return obs, info

    def step(self, action):
        self.source.used += 1
        return super().step(action)


def _env_kwargs(arm: str, env_kwargs) -> dict:
    if arm not in PROTOCOL:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    kw = dict(env_kwargs or {})
    if kw.get("source") is None:
        kw["source"] = IsaacStoreys(split()["train"], PROTOCOL[arm]["reuse_steps"])
    return kw


def make_env(arm: str, rank: int = 0, env_kwargs=None) -> IsaacNavEnv:
    """One training environment (rank unused; seeding is the VecEnv's). Each environment gets its own copy of the
    source (its own reuse count and current storey-draw)."""
    kw = _env_kwargs(arm, env_kwargs)
    kw["source"] = copy.copy(kw["source"])
    return IsaacNavEnv(**kw)


def make_vec(arm: str, n_envs: int, vec: str = "subproc", env_kwargs=None):
    """VecMonitor over n_envs IsaacNavEnv in subprocesses (spawn) or in this process (vec 'dummy'); the source is built
    here (the training list), so workers only load the storey-draws they draw."""
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
    kw = _env_kwargs(arm, env_kwargs)
    fns = [functools.partial(make_env, arm, i, kw) for i in range(int(n_envs))]
    if vec == "subproc":
        venv = SubprocVecEnv(fns, start_method="spawn")
    elif vec == "dummy":
        venv = DummyVecEnv(fns)
    else:
        raise ValueError(f"vec must be subproc or dummy, got {vec!r}")
    return VecMonitor(venv)


# ------------------------------------------------------------------------------------------------ training
def model_paths(arm: str, seed: int, out_dir=None) -> tuple:
    return T.model_paths(arm, seed, MODELS_OUT if out_dir is None else out_dir)


def protocol_settings(arm: str, total: int, n_envs: int, env_kwargs=None, init_path=None, actor_warmup=None) -> bool:
    """True when a run of arm uses change 5's settings: a step count in the arm's steps_allowed, the arm's n_envs, the
    default environment source, the arm's init model and its actor warm-up."""
    cfg = PROTOCOL[arm]
    return bool(int(total) in cfg["steps_allowed"] and int(n_envs) == cfg["n_envs"] and env_kwargs is None
                and init_path is None and actor_warmup is None)


def train(arm: str, seed: int, out_dir=None, total_steps=None, n_envs=None, vec=None, env_kwargs=None,
          device: str = "cpu", progress: bool = True, checkpoint_every=None, init_path=None, actor_warmup=None,
          threads=None) -> dict:
    """PPO training of one change 5 arm on the Isaac training storey-draws; writes <arm>_seed<S>.zip and
    <arm>_seed<S>_train.json once into out_dir (MODELS_OUT by default) and returns the log as written. None values take
    the protocol settings. FileNotFoundError when the pre-registration PROTOCOL_DOC or the init model is missing,
    FileExistsError for an existing output or checkpoint name, both before anything is built."""
    if arm not in PROTOCOL:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    if not os.path.isfile(PROTOCOL_DOC):
        raise FileNotFoundError(f"{PROTOCOL_DOC}: the pre-registration (addendum C change 5) must exist before any "
                                f"training")
    cfg = PROTOCOL[arm]
    out_dir = MODELS_OUT if out_dir is None else out_dir
    total = int(cfg["steps"] if total_steps is None else total_steps)
    n_envs = int(cfg["n_envs"] if n_envs is None else n_envs)
    vec = ("subproc" if n_envs > 1 else "dummy") if vec is None else vec
    model_path, log_path = model_paths(arm, seed, out_dir)
    for p in (model_path, log_path):
        if os.path.exists(p):
            raise FileExistsError(f"{p} exists; outputs are never overwritten")
    init = cfg["init"] if init_path is None else init_path
    warm = int(cfg["actor_warmup"] if actor_warmup is None else actor_warmup)
    if init is not None and not os.path.isfile(init):
        raise FileNotFoundError(f"{init}: the {arm} arm starts from this model")
    ck_dir = os.path.join(out_dir, "checkpoints")
    if checkpoint_every:
        for name in os.listdir(ck_dir) if os.path.isdir(ck_dir) else ():
            if name.startswith(f"{arm}_seed{int(seed)}_"):
                raise FileExistsError(f"{os.path.join(ck_dir, name)} exists; outputs are never overwritten")
    sp = split()
    kw = _env_kwargs(arm, env_kwargs)
    import dr_il
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
    if threads:
        torch.set_num_threads(int(threads))
    os.makedirs(out_dir, exist_ok=True)
    venv = make_vec(arm, n_envs, vec, kw)
    try:
        model = PPO(cfg["policy"], venv, seed=int(seed), device=device, verbose=0, policy_kwargs=cfg["policy_kwargs"],
                    **dict(T.PPO_KW, **cfg["ppo"]))
        if init is not None:
            dr_il.load_policy_weights(model, init, device=device)
        cb = T._make_callback(progress)
        warm_cb = dr_il.make_actor_warmup(warm)
        cbs = [cb, warm_cb]
        if checkpoint_every:
            cbs.append(CheckpointCallback(save_freq=max(int(checkpoint_every) // n_envs, 1), save_path=ck_dir,
                                          name_prefix=f"{arm}_seed{int(seed)}"))
        t0 = time.time()
        model.learn(total_timesteps=total, callback=CallbackList(cbs), progress_bar=False)
        wall = time.time() - t0
        buf = io.BytesIO()
        model.save(buf)
        data = buf.getvalue()
        ppo = T._ppo_params(model)
        steps = int(model.num_timesteps)
    finally:
        venv.close()
    T.write_new(model_path, data)
    log = {"format": TRAIN_FORMAT, "arm": arm, "policy": arm, "seed": int(seed), "protocol": PROTOCOL_REF,
           "protocol_doc_sha16": T.sha16(PROTOCOL_DOC),
           "protocol_settings": protocol_settings(arm, total, n_envs, env_kwargs, init_path, actor_warmup),
           "steps_chosen": total, "steps_allowed": list(cfg["steps_allowed"]),
           "steps": steps, "steps_requested": total, "n_envs": n_envs, "vec": vec, "device": device,
           "threads": None if not threads else int(threads), "policy_class": cfg["policy"].__name__, "ppo": ppo,
           "env": {"class": "IsaacNavEnv", "base_arm": BASE_ARM, "settings": ENV_SETTINGS,
                   "budget_factor": E.BUDGET_FACTOR, "sensor": SENSOR_NAME, "source": kw["source"].describe()},
           "split_sha16": sp["sha16"], "split_counts": sp["counts"], "wall_s": round(wall, 1),
           "steps_per_s": round(steps / wall, 1) if wall > 0 else None, "curve": cb.curve, "updates": cb.updates,
           "model": _posix(model_path), "model_sha16": hashlib.sha256(data).hexdigest()[:16],
           "init": {"model": None if init is None else _posix(init), "sha16": None if init is None else T.sha16(init),
                    "actor_warmup": warm, "unfrozen_at": warm_cb.unfrozen_at},
           "versions": T._versions(), "code_sha16": code_hashes()}
    raw = T.json_bytes(log)
    T.write_new(log_path, raw)
    return json.loads(raw)


# ------------------------------------------------------------------------------------------------ evaluation
def _load_model(path: str):
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


def _eval_one(model, arm: str, seed: int, deterministic: bool, budget, level: str, task) -> dict:
    i, draw, st = task
    rec = cached_train_storey(draw, st)
    ss = None
    if not deterministic:
        import torch
        ss = T.sample_seed(arm, seed, level, i)
        torch.manual_seed(ss)                    # sampled actions draw from torch's generator (SB3 predict)
    t0 = time.time()
    res = P.run_e2e(rec.storey, model, budget, deterministic, arm=BASE_ARM,
                    episode_kwargs={"true": rec.true, "scan_fn": rec.scan})
    res["policy"] = arm
    row = T.eval_row(res, arm, seed, level, i, W.storey_fingerprint(rec.storey), time.time() - t0, sample_seed=ss)
    row.update(key=rec.key, draw=str(draw), storey=int(st))
    return row


_EVAL = {"model": None, "path": None, "args": None}


def _init_eval_worker(path: str, args: tuple) -> None:
    import torch
    torch.set_num_threads(1)
    _EVAL.update(model=_load_model(path), path=path, args=args)


def _eval_worker_task(task) -> dict:
    return _eval_one(_EVAL["model"], *_EVAL["args"], task)


def evaluate(model, pairs, arm: str, seed: int = 0, deterministic: bool = True, workers: int = 1, budget=None,
             level: str = LEVEL_VAL, progress: bool = False) -> list:
    """Rows (dr_train.eval_row plus key, draw, storey) of one flight per storey-draw of pairs, in order (storey_seed =
    index). model is an SB3 model or the path of one (a path when workers > 1). ValueError naming a held-out
    storey-draw before any flight."""
    pairs = [(str(d), int(st)) for d, st in pairs]
    hs = set(held_out())
    bad = [p for p in pairs if p in hs]
    if bad:
        raise ValueError(f"{pair_key(bad[0])} is one of the 40 test storey-draws (held out); evaluation refused before "
                         f"any flight (the test is flown by dr_isaac nav)")
    tasks = [(i, d, st) for i, (d, st) in enumerate(pairs)]
    args = (arm, int(seed), bool(deterministic), budget, level)
    rows, t0 = [], time.time()
    if int(workers) <= 1 or len(tasks) <= 1:
        m = _load_model(model) if isinstance(model, str) else model
        for t in tasks:
            rows.append(_eval_one(m, *args, t))
            if progress:
                print(f"{len(rows)}/{len(tasks)} storey-draws, {time.time() - t0:.0f} s", flush=True)
        return rows
    if not isinstance(model, str):
        raise ValueError("workers > 1 need the model's path")
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    ex = ProcessPoolExecutor(max_workers=int(workers), mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_eval_worker, initargs=(model, args))
    try:
        for r in ex.map(_eval_worker_task, tasks):
            rows.append(r)
            if progress:
                print(f"{len(rows)}/{len(tasks)} storey-draws, {time.time() - t0:.0f} s", flush=True)
    finally:
        ex.shutdown()
    return rows


def _coverage(rows) -> float | None:
    v = [r["columns_viewed"] / r["columns_reachable"] for r in rows if r.get("columns_reachable")]
    return float(np.mean(v)) if v else None


def eval_run(model_path: str, name: str, set_name: str = "val", first=None, arm=None, seed: int = 0,
             deterministic: bool = True, workers: int = 1, out_dir=None, budget=None, progress: bool = False) -> dict:
    """evaluate on the validation (or training) storey-draws of split() (the first `first` of them when given),
    written once to <out_dir>/<name>.json (OUT by default); returns the document as written."""
    if not T.PLAIN.fullmatch(str(name)):
        raise ValueError(f"name must be plain, got {name!r}")
    if set_name not in ("val", "train"):
        raise ValueError("only the validation or training storey-draws are flown here; the 40 test storey-draws are "
                         "flown by dr_isaac nav")
    if arm not in ARMS + (BASE_ARM,):
        raise ValueError(f"arm must be one of {ARMS + (BASE_ARM,)}, got {arm!r}")
    out_dir = OUT if out_dir is None else out_dir
    path = os.path.join(out_dir, f"{name}.json")
    if os.path.exists(path):
        raise FileExistsError(f"{path} exists; outputs are never overwritten")
    sp = split()
    pairs = list(sp[set_name])[: (None if first is None else int(first))]
    t0 = time.time()
    model = model_path if int(workers) > 1 else _load_model(model_path)
    rows = evaluate(model, pairs, arm, seed, deterministic, workers, budget, progress=progress)
    doc = {"format": EVAL_FORMAT, "protocol": PROTOCOL_REF, "arm": arm, "seed": int(seed),
           "model": {"path": _posix(model_path), "sha16": T.sha16(model_path)}, "set": set_name,
           "set_sha16": (sp.get("sha16") or {}).get(set_name), "pairs": [pair_key(p) for p in pairs],
           "pairs_sha16": list_sha16(pairs), "deterministic": bool(deterministic), "budget_factor": E.BUDGET_FACTOR,
           "budget": budget, "sensor": SENSOR_NAME, "settings": ENV_SETTINGS, "rows": rows,
           "coverage": _coverage(rows), "refused_total": int(sum(int(r["refused"]) for r in rows)),
           "summary": T.summarize(rows), "workers": int(workers), "seconds": round(time.time() - t0, 1),
           "code_sha16": code_hashes()}
    raw = T.json_bytes(doc)
    os.makedirs(out_dir, exist_ok=True)
    T.write_new(path, raw)
    return json.loads(raw)


# ------------------------------------------------------------------------------------------------ speed
def _step_loop(env_step, obs, model, n: int) -> tuple:
    t_env = t_pred = 0.0
    for _ in range(int(n)):
        t0 = time.time()
        a, _s = model.predict(obs, deterministic=False)
        t1 = time.time()
        obs = env_step(a)
        t2 = time.time()
        t_pred += t1 - t0
        t_env += t2 - t1
    return obs, t_env, t_pred


def speed(n_envs: int = 4, steps: int = 1000, arm: str = "e2e_isaac_ft", planar: bool = True) -> dict:
    """Environment steps per second with the init model's sampled actions (storey loads and the first reset
    excluded): one IsaacNavEnv in this process, n_envs in subprocesses, and (planar) one planar e2e_mask_long training
    environment for reference."""
    import torch
    torch.set_num_threads(1)
    model = _load_model(PROTOCOL["e2e_isaac_ft"]["init"])
    out = {"steps": int(steps), "n_envs": int(n_envs)}

    def single(env):
        obs, _ = env.reset(seed=0)

        def st(a):
            o, _r, term, trunc, _i = env.step(int(np.asarray(a).reshape(-1)[0]))
            return env.reset()[0] if (term or trunc) else o
        _o, te, tp = _step_loop(st, obs, model, steps)
        return {"env_steps_per_s": round(steps / te, 1), "with_predict_steps_per_s": round(steps / (te + tp), 1)}
    out["isaac_single"] = single(make_env(arm))
    if planar:
        out["planar_single"] = single(T.make_env(BASE_ARM))
    venv = make_vec(arm, n_envs, "subproc")
    try:
        obs = venv.reset()
        _o, te, tp = _step_loop(lambda a: venv.step(a)[0], obs, model, steps)
        out["isaac_vec"] = {"env_steps_per_s": round(steps * n_envs / te, 1),
                            "with_predict_steps_per_s": round(steps * n_envs / (te + tp), 1)}
    finally:
        venv.close()
    return out


# ------------------------------------------------------------------------------------------------ CLI
def _cmd_train(args) -> None:
    cfg = PROTOCOL[args.arm]
    out_dir = MODELS_OUT if args.out_dir is None else args.out_dir
    protocol_dir = T._same_dir(out_dir, MODELS_OUT)
    if protocol_dir:
        bad = []
        if args.steps is not None and args.steps not in cfg["steps_allowed"]:
            bad.append(f"--steps {args.steps} (protocol {' or '.join(str(v) for v in cfg['steps_allowed'])})")
        if args.n_envs is not None and args.n_envs != cfg["n_envs"]:
            bad.append(f"--n-envs {args.n_envs} (protocol {cfg['n_envs']})")
        if args.seed not in T.TRAIN_SEEDS:
            bad.append(f"--seed {args.seed} (protocol seeds {list(T.TRAIN_SEEDS)})")
        if args.actor_warmup is not None:
            bad.append(f"--actor-warmup {args.actor_warmup} (protocol {cfg['actor_warmup']})")
        if bad:
            raise SystemExit("the models folder takes only protocol settings: " + ", ".join(bad)
                             + "; give --out-dir elsewhere")
    try:
        log = train(args.arm, args.seed, out_dir=out_dir, total_steps=args.steps, n_envs=args.n_envs, vec=args.vec,
                    device=args.device, progress=True, checkpoint_every=args.checkpoint_every,
                    actor_warmup=args.actor_warmup, threads=args.threads)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc))
    last = (log.get("updates") or [{}])[-1]
    msg = (f"dr_isaac_train train {args.arm} seed {args.seed} (steps chosen {log.get('steps_chosen')}): "
           f"{log['steps']} steps in {log['wall_s']} s "
           f"({log['steps_per_s']} steps/s, {log['n_envs']} envs, {log['device']}), last iteration mean return "
           f"{last.get('r_mean')}, viewed share {last.get('viewed_share')} -> "
           f"{_posix(model_paths(args.arm, args.seed, out_dir)[0])}")
    print(msg)
    if protocol_dir:
        T.log_line(msg)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Drone RL training on Isaac Sim storey-draws (addendum C change 5)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="print the split (test, validation, training) with its sha16 hashes")
    s.add_argument("--write", default=None, help="also write it as JSON to this new file")
    t = sub.add_parser("train", help="train one change 5 arm")
    t.add_argument("--arm", choices=ARMS, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--steps", type=int, default=None,
                   help="protocol: e2e_isaac_ft 2000000 (default) or 4000000, e2e_isaac_scratch 8000000")
    t.add_argument("--n-envs", type=int, default=None)
    t.add_argument("--vec", choices=("subproc", "dummy"), default=None)
    t.add_argument("--out-dir", default=None, help="default work/out/samedata/drone/isaac_train/models")
    t.add_argument("--device", default="cpu")
    t.add_argument("--checkpoint-every", type=int, default=None)
    t.add_argument("--actor-warmup", type=int, default=None)
    t.add_argument("--threads", type=int, default=None, help="torch threads of the learner")
    e = sub.add_parser("eval", help="fly a model on the validation (or training) storey-draws")
    e.add_argument("--model", required=True)
    e.add_argument("--out", required=True, help="output name: <out-dir>/<out>.json")
    e.add_argument("--arm", required=True, choices=ARMS + (BASE_ARM,))
    e.add_argument("--set", default="val", choices=("val", "train"))
    e.add_argument("--first", type=int, default=None)
    e.add_argument("--stochastic", action="store_true")
    e.add_argument("--workers", type=int, default=1)
    e.add_argument("--out-dir", default=None, help="default work/out/samedata/drone/isaac_train")
    p = sub.add_parser("speed", help="measure environment steps per second")
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--write", default=None, help="also write the result as JSON to this new file")
    args = ap.parse_args(argv)
    if args.cmd == "split":
        sp = split()
        doc = {k: ([pair_key(x) for x in v] if k in ("test", "val", "train") else v) for k, v in sp.items()}
        raw = T.json_bytes(doc)
        if args.write:
            T.write_new(args.write, raw)
        sys.stdout.write(raw.decode("utf-8"))
    elif args.cmd == "train":
        _cmd_train(args)
    elif args.cmd == "eval":
        try:
            doc = eval_run(args.model, args.out, args.set, args.first, args.arm, 0, not args.stochastic,
                           args.workers, args.out_dir, progress=True)
        except (FileExistsError, ValueError) as exc:
            raise SystemExit(str(exc))
        print(f"dr_isaac_train eval {args.out}: {args.arm} on {len(doc['pairs'])} {args.set} storey-draws "
              f"({'deterministic' if doc['deterministic'] else 'sampled'}), coverage {doc['coverage']:.3f}, refused "
              f"{doc['refused_total']}, {doc['seconds']} s")
    else:
        out = speed(args.n_envs, args.steps)
        raw = T.json_bytes(out)
        if args.write:
            T.write_new(args.write, raw)
        sys.stdout.write(raw.decode("utf-8"))


if __name__ == "__main__":
    # run through the importable module, so that spawned workers get its classes and functions by reference
    import dr_isaac_train
    dr_isaac_train.main()
