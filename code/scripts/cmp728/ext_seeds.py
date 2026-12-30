"""ext_seeds.py -- CMP 728 study E3 (protocol Section 27, D56): the training-seed variance of the three heads.

NEW file, written 2026-11-29 for the strengthening programme of protocol Section 27 (D54-D61). It is frozen by its
sha256 in a later protocol section before its first run (D61). Every subcommand refuses to start unless
--confirm-sha256 equals the sha256 of this file.

Question (D56)
  The registered heads have seeds 0, 1 and 2 per arm (D8), and the Kat_1 intervals cover column sampling only (D46:
  "training-seed variance is not in the intervals"). How far does a head's Kat_1 not-concrete share move with the
  training seed, and do the arm orderings hold across seeds? Seeds 3 to 9 are added for plain, appearance and
  clutter: the same frozen features, the same code and the same hyperparameters (D8), so each arm has 10 seeds.
  Seeds 0-2 stay the registered models, and their frozen predictions are used as they are. Every Kat_1 result is
  EXPLORATORY: the Kat_1 labels are known (all concrete, D40), so this is post hoc and never a test of H1 or H2.

Training (subcommand train)
  Seeds 3..9 of every arm, with train_head.py's own train() (imported read-only): the same fit(), hyperparameters,
  determinism settings (CPU, one thread, seeded torch / numpy / random, a seeded shuffle generator) and checkpoint
  rule (best simulator-validation macro-F1, earliest on ties). How train_head's out_root redirects its outputs
  (read from train_head.py, frozen sha256 bdee8afe...):
    - train(arm, seed, out_root=R, data=D) writes R/models/<arm>_seed<k>.pt and .json (atomic: .tmp, then
      os.replace), and reads its freeze registry from R/preds/<variant>/index.json (frozen_models);
    - with summary=False it does not call write_sim_summary (which would write R/models/sim_summary.json, and
      lists seeds 0-2 only);
    - its inputs come from D when D is given; otherwise from R/features/sim_<arm>.npz and R/sim/<arm>/manifest.csv,
      which do not exist under ext_seeds/. That is why the CLI form 'train_head.py train --arm A --seed K
      --out-root ext_seeds/' cannot be used: it would look for its features under ext_seeds/. This script therefore
      loads the registered features and manifests with train_head.load_arm (read-only) and passes them as D;
    - its split check reads R/sim/poses.csv when it exists. With R = ext_seeds/ it does not exist, so the .json
      record's split_check names no poses file. This script runs train_head.check_splits over the three
      registered arms and the registered sim/poses.csv before any training, as train-all did (D7: one split map).
  Here R = work/out/cmp728/ext_seeds/ (check-determinism: ext_seeds/repro_seed0/), so nothing is written into
  work/out/cmp728/models/, preds/ or preds_sim/. Every step also snapshots those three folders (names, sizes,
  mtimes) and refuses if they changed while it ran.
  A model whose .pt and .json already exist is kept when its record matches its inputs (its own .pt sha256, the
  registered feature and manifest sha256, train_head.py's sha256, the hyperparameters, arm and seed) and refused
  otherwise; nothing is ever retrained over an existing model. Then ext_seeds/models.sha256 and train_record.json.

Predictions (subcommand predict)
  The 21 new heads on the registered real features of BOTH floors and both variants (features/real_{noise,zero}.npz,
  every row of real/crops_manifest.csv of the variant, in manifest order, through train_head._real_inputs, which
  checks every crop sha256), and on the validation split of every arm's simulator features (the cross-arm matrix).
  The registered CSV format (train_head.predictions_csv: crop_id, model, seed, pred, p_starter_bars, p_formwork,
  p_concrete; pred = argmax, lowest index on ties; '%.9g'). Inference runs with the process's default torch thread
  count, as the registered predict-all did (a separate process; train() sets one thread).
    ext_seeds/preds/<variant>/<arm>_seed<k>.csv and index.json (train_head's index keys, no time stamp)
    ext_seeds/preds_sim/<arm>_seed<k>__on_<test_arm>.csv and matrix.json
  Subcommand hash then writes ext_seeds/preds.sha256 over every one of these files, before any analysis; it
  refuses when a prediction file is missing or an unexpected file lies in those folders. The Kat_2 rows are written
  and hashed, and never parsed or used: each such line is skipped after its crop id (the text before the first
  comma) is read, and whole files are only hashed (D31 (c), Section 27).

Determinism check (subcommand check-determinism; a reported fact, never a gate)
  Seed 0 of each arm is retrained into ext_seeds/repro_seed0/ with the same call, its real (both floors, both
  variants) and simulator-validation predictions are written there and hashed (repro_seed0/models.sha256,
  preds.sha256) before any comparison, and then compared with the registered models/<arm>_seed0.pt (sha256, every
  tensor, the training curve) and the registered predictions (whole-file sha256). When a real-prediction file
  differs, the finer comparison (prediction disagreements, largest probability difference) covers its Kat_1 rows
  only. Output: ext_seeds/repro_seed0/determinism.json. The step succeeds whatever the comparison shows.

Analysis (subcommand analyse; D56)
  Kat_1 only. The Kat_1 crops of a variant are taken from real/crops_manifest.csv (floor == Kat_1) before anything
  else; each prediction CSV is then read line by line, and a line whose crop_id (the text before its first comma) is
  not one of them is skipped unparsed (it must be a crop of the variant, else the file is refused). Scored crops and
  columns follow the frozen scorer (score.py read-only: read_manifest, read_tours, check_tours, split_by_status,
  read_labels, evaluate on floors [Kat_1]); every scored Kat_1 column must carry the user's label concrete (D40).
  Before any prediction content is read, every file is checked: the registered inputs against freeze/*.sha256 (and
  tours_score.json against D27), the new predictions and models against ext_seeds/preds.sha256 and models.sha256.
  analyse refuses to start until check-determinism has written ext_seeds/repro_seed0/determinism.json: that record
  is part of the write-once analysis (its content is not a gate).
  - Not-concrete share of a run (arm, seed) = 1 - r, r = the share of its scored Kat_1 crops predicted concrete
    (Section 27; D42 (c1): the false-alarm share). The frozen scorer's macro-F1 of the run equals 2r / (1 + r): an
    internal consistency identity, recorded per run. With one class present it holds by algebra (the counts come
    from the same runs and columns as score.evaluate's), so it is not an independent verification. The registered
    seeds 0-2 are checked against an independent file (the cross-check below); the shares of seeds 3-9 are verified
    only by the independent recomputation of D61.
  - Per arm, over seeds 0-9: every seed's share (exact), the median, minimum, maximum and range (D56).
  - E3-a (D56): over the 10 x 10 pairs (a, c) of an appearance seed a and a clutter seed c, the share of pairs in
    which appearance has the strictly lower not-concrete share (a tie is not lower). E3-a holds iff the share is
    >= 9/10 (exact).
  - E3-b (D56, 'the same is done for plain against clutter'): read in the direction of the registered seed means
    (D45: clutter 0.380 below plain 0.604), as E3-a's direction is (appearance 0.064 below clutter), and fixed before
    the first run: the share of the 100 pairs (plain seed, clutter seed), seeds 0-9 each, in which clutter has the
    strictly lower Kat_1 not-concrete share; holds iff >= 9/10 (exact). The literal substitution (plain lower than
    clutter) is reported next to it as E3-b_literal_reading, with its own verdict. The analysis checks that the
    registered three-seed means are ordered as this reading assumes and records the result.
  - The noise variant is primary; zero is the sensitivity analysis (the same outcomes and rules).
  - Descriptive additions (never tests): the 10-seed, 3-seed (registered) and 7-seed (new) means with 95% intervals
    over the frozen scorer's column resamples (score.bootstrap_column_draws, B = 10000, seed 0, columns sorted by
    (floor, column_id), a drawn column brings all its crops, a model's draw is the mean over its seeds); paired
    differences of the 10-seed means on the same draws; the seed SD next to the median column-bootstrap SD of a
    single seed; where the registered seed triple {0, 1, 2} lies among all 120 seed triples, and how often a
    three-seed study would order the arms as E3-a / E3-b do; the per-seed predicted classes; the simulator-validation
    macro-F1 per seed (own arm and the 10-seed cross-arm matrix) and its Spearman correlation with the Kat_1 share.
  - Cross-check: the registered seeds' three-seed values (per-seed shares, mean and interval) must equal
    analysis/final_kat1_summary.json (D45, final_kat1_summary.py) within 1e-12, or the analysis stops.
  Outputs: work/out/cmp728/analysis/ext_seeds.json and ext_seeds.md.

Write-once outputs
  Every output except the run-all logs and stamps is written once: an existing file with identical bytes is kept,
  other bytes are refused (SystemExit), so a rerun is idempotent and no output is replaced. The sha256 lists are
  compared by their entries (their header line carries the time they were first written). The intermediate files
  (models, prediction CSVs and indexes, the sha256 lists, train_record.json, determinism.json) carry input hashes
  and train_head.py's sha256, not this file's, so a rerun after a change of this file that leaves them byte-identical
  reuses them; this file's sha256 is recorded by run-all in the stamps and in the analysis files.

CLI (each step refuses unless --confirm-sha256 equals this file's sha256; CPU only: CUDA_VISIBLE_DEVICES=-1 is set
  at import, before torch)
  python -B scripts/cmp728/ext_seeds.py train             --confirm-sha256 HEX
  python -B scripts/cmp728/ext_seeds.py predict           --confirm-sha256 HEX
  python -B scripts/cmp728/ext_seeds.py hash              --confirm-sha256 HEX
  python -B scripts/cmp728/ext_seeds.py check-determinism --confirm-sha256 HEX
  python -B scripts/cmp728/ext_seeds.py analyse           --confirm-sha256 HEX
  python -B scripts/cmp728/ext_seeds.py run-all           --confirm-sha256 HEX
  run-all checks every frozen input first, then runs the five steps in that order, each in its own process (as
  train-all and predict-all ran), with stamps in work/out/cmp728/logs/ext_seeds.stamps and each step's output in
  ext_seeds/logs/<step>.log; it stops at the first step that fails. Hidden flags --reg-root, --ext-root and
  --tours-sha256 point every step at another tree (used by the tests on synthetic data only); run-all stamps them.
  A value other than the default is refused unless the environment variable EXT_SEEDS_SYNTHETIC_TEST is '1' (the
  tests set it), so the registered run can use only the default roots and the D27 hash. Every entry point (the CLI,
  run_all and each step) also refuses, before writing anything, an --ext-root that overlaps the registered tree:
  the registered root itself, a folder above it, one of its registered folders, or any place inside it other than
  its own ext_seeds/ folder.

Privacy: no image is opened; only features, predictions and counts are used. Nothing derived from the content of a
Kat_2 prediction is computed or shown: Kat_2 rows enter whole-file sha256 values only (the sha256 lists, and the
whole-file byte-identity bits of check-determinism, which cover both floors). The stdout of every step carries
Kat_1 aggregates and those whole-file identity bits at most.
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # the anaconda libiomp5 clash, as in train_head.py
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"               # CPU only (protocol rule 7); set before torch is imported

import argparse
import csv
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import train_head as T  # noqa: E402  (frozen; imported read-only)
import score as S  # noqa: E402  (frozen; imported read-only; importing it reads nothing)
import torch  # noqa: E402  (already imported by train_head)

SCRIPT = os.path.abspath(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REG_DEFAULT = os.path.join(ROOT, "work", "out", "cmp728")
REG_PREFIX = "work/out/cmp728/"                        # recorded paths of the registered tree (freeze/*.sha256)
STUDY = "ext_seeds"
ARMS = ("plain", "appearance", "clutter")
VARIANTS = ("noise", "zero")
PRIMARY, SENSITIVITY = "noise", "zero"
REG_SEEDS = (0, 1, 2)                                  # the registered models (D8), never retrained here
NEW_SEEDS = (3, 4, 5, 6, 7, 8, 9)                      # D56
ALL_SEEDS = REG_SEEDS + NEW_SEEDS
REPRO_SEED = 0
FLOOR = "Kat_1"
RULE_MIN = Fraction(9, 10)
RULES = {"E3-a": ("appearance", "clutter"),           # (arm expected lower, arm expected higher)
         "E3-b": ("clutter", "plain")}
E3B_LITERAL = ("plain", "clutter")
RULE_ROLES_MD = {"E3-a": "rule",                       # markdown table text (no rule codes there)
                 "E3-b": "rule, in the direction of the registered seed means",
                 "E3-b_literal_reading": "literal reading of the plain-against-clutter rule, reported next to it"}
TOURS_SHA256 = "34ef45d3d1556d01305d3c598e642ab090fb20aecc4504c33e11ab1c5c19aabe"    # protocol D27
B, BOOT_SEED = S.BOOT_B, S.BOOT_SEED                   # 10000, 0 (Section 27)
CROSS_CHECK_TOL = 1e-12
STEPS = ("train", "predict", "hash", "check-determinism", "analyse")
PRED_NAMES = tuple(S.CLASSES) + ("no_valid_prediction",)
DEFAULT_THREADS = torch.get_num_threads()              # the process default, before train() sets one thread
FREEZE_FILES = {"code": "step1_code.sha256", "sim": "step2_sim.sha256", "features": "step2b_features.sha256",
                "models": "step3_models.sha256", "real": "step4_real.sha256", "preds": "step5_preds.sha256",
                "labels": "user_labels_kat1.sha256"}
CODE_FILES = ("scripts/cmp728/train_head.py", "scripts/cmp728/score.py", "scripts/cmp728/site_geom.py",
              "scripts/cmp728/croprule.py", "work/out/q7/k2acc/register/sheet_k13.json")
REC_SIM = (REG_PREFIX + "sim/poses.csv",) + tuple(REG_PREFIX + f"sim/{a}/manifest.csv" for a in ARMS)
REC_FEATURES = tuple(REG_PREFIX + f"features/sim_{a}.npz" for a in ARMS) + \
    tuple(REG_PREFIX + f"features/real_{v}.npz" for v in VARIANTS)
REC_MODELS = tuple(REG_PREFIX + f"models/{a}_seed{s}.{e}" for a in ARMS for s in REG_SEEDS for e in ("pt", "json"))
REC_REAL = (REG_PREFIX + "real/crops_manifest.csv",)
REC_PREDS = tuple(REG_PREFIX + f"preds/{v}/{a}_seed{s}.csv" for v in VARIANTS for a in ARMS for s in REG_SEEDS) + \
    (REG_PREFIX + "preds_sim/matrix.json",)
REC_LABELS = (REG_PREFIX + "labels/user_kat1/user_labels_pass1.json",)
GUARDED = ("models", "preds", "preds_sim")             # registered folders no step may change
REG_DIRS = GUARDED + ("freeze", "features", "sim", "real", "labels", "analysis", "logs")   # --ext-root never in these
SYNTHETIC_ENV = "EXT_SEEDS_SYNTHETIC_TEST"             # '1' (tests only): non-default hidden flags are accepted

assert tuple(T.ARMS) == ARMS == tuple(S.ARMS) and tuple(T.CLASSES) == tuple(S.CLASSES)
assert tuple(T.VARIANTS) == VARIANTS == tuple(S.VARIANTS) and tuple(T.SEEDS) == REG_SEEDS
assert tuple(T.PRED_COLUMNS) == tuple(S.PRED_FIELDS)


# ------------------------------------------------------------------------------------------------ paths
@dataclass(frozen=True)
class Paths:
    reg: str                                           # the registered course tree (work/out/cmp728)
    ext: str                                           # this study's tree (work/out/cmp728/ext_seeds)
    tours_sha256: str = TOURS_SHA256

    def r(self, *parts: str) -> str:
        return os.path.join(self.reg, *parts)

    def e(self, *parts: str) -> str:
        return os.path.join(self.ext, *parts)

    @property
    def freeze(self) -> str:
        return self.r("freeze")

    @property
    def repro(self) -> str:
        return self.e("repro_seed0")

    @property
    def analysis_json(self) -> str:
        return self.r("analysis", "ext_seeds.json")

    @property
    def analysis_md(self) -> str:
        return self.r("analysis", "ext_seeds.md")

    @property
    def final_summary(self) -> str:
        return self.r("analysis", "final_kat1_summary.json")

    @property
    def stamps(self) -> str:
        return self.r("logs", f"{STUDY}.stamps")

    @property
    def step_logs(self) -> str:
        return self.e("logs")

    @property
    def manifest(self) -> str:
        return self.r("real", "crops_manifest.csv")

    @property
    def tours(self) -> str:
        return self.r("real", "tours_score.json")

    @property
    def labels(self) -> str:
        return self.r("labels", "user_kat1", "user_labels_pass1.json")


def make_paths(reg: str | None = None, ext: str | None = None, tours_sha256: str | None = None) -> Paths:
    reg = os.path.abspath(reg or REG_DEFAULT)
    return Paths(reg, os.path.abspath(ext or os.path.join(reg, STUDY)), (tours_sha256 or TOURS_SHA256).strip().lower())


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _inside(child: str, parent: str) -> bool:
    """Whether the normalised path `child` is `parent` or lies below it (False on different drives)."""
    try:
        return os.path.commonpath([child, parent]) == parent
    except ValueError:
        return False


def check_roots(paths: Paths) -> None:
    """Refuse, before anything is written, an --ext-root that overlaps the registered tree: the registered root itself
    or a folder above it, one of its registered folders (REG_DIRS) or a folder inside one, or any other place inside
    the registered tree than its own ext_seeds/ folder. The default (<reg>/ext_seeds) passes."""
    ext, reg = _norm(paths.ext), _norm(paths.reg)
    if _inside(reg, ext):
        raise SystemExit(f"refused: --ext-root {rel(paths.ext)} overlaps the registered tree {rel(paths.reg)} (it is "
                         f"the registered root or a folder above it); nothing was run")
    hit = [d for d in REG_DIRS if _inside(ext, _norm(paths.r(d)))]
    if hit:
        raise SystemExit(f"refused: --ext-root {rel(paths.ext)} overlaps the registered tree (it lies in its "
                         f"registered folder {hit[0]}/); nothing was run")
    if _inside(ext, reg) and not _inside(ext, _norm(paths.r(STUDY))):
        raise SystemExit(f"refused: --ext-root {rel(paths.ext)} overlaps the registered tree (inside it, only its own "
                         f"{STUDY}/ folder is allowed); nothing was run")


def nondefault_flags(reg_root: str | None, ext_root: str | None, tours_sha256: str | None) -> list[str]:
    """The hidden flags given with a value other than the default (the registered tree, its ext_seeds/ folder and
    the D27 hash of tours_score.json)."""
    out = []
    if reg_root is not None and _norm(reg_root) != _norm(REG_DEFAULT):
        out.append("--reg-root")
    if ext_root is not None and _norm(ext_root) != _norm(os.path.join(REG_DEFAULT, STUDY)):
        out.append("--ext-root")
    if tours_sha256 is not None and tours_sha256.strip().lower() != TOURS_SHA256:
        out.append("--tours-sha256")
    return out


# ------------------------------------------------------------------------------------------------ small helpers
def say(*parts) -> None:
    print(*parts, flush=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    return T.sha256_file(path)


def script_sha256() -> str:
    return sha256_file(SCRIPT)


def rel(path: str) -> str:
    """Project-relative path with forward slashes (absolute, with forward slashes, outside the project)."""
    p = os.path.abspath(path)
    try:
        r = os.path.relpath(p, ROOT)
    except ValueError:
        return p.replace("\\", "/")
    return p.replace("\\", "/") if r.startswith("..") else r.replace("\\", "/")


def resolve_listed(recorded: str) -> str:
    """A path as this script writes it into its own sha256 lists (rel()) back to a file path."""
    return recorded if os.path.isabs(recorded) else os.path.join(ROOT, *recorded.split("/"))


def registered_path(paths: Paths, recorded: str) -> str:
    """A path of a registered freeze record ('work/out/cmp728/...' or a code path) in the tree of `paths`."""
    if recorded.startswith(REG_PREFIX):
        return os.path.join(paths.reg, *recorded[len(REG_PREFIX):].split("/"))
    return os.path.join(ROOT, *recorded.split("/"))


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %z")


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _atomic_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def write_once(path: str, data: bytes) -> str:
    """Write `data` atomically; an existing file with identical bytes is kept, other bytes are refused."""
    if os.path.exists(path):
        with open(path, "rb") as f:
            old = f.read()
        if old == data:
            return "kept"
        raise SystemExit(f"refused: {rel(path)} exists with other content (write-once output); nothing was "
                         f"replaced (move it aside and record why before a rerun)")
    _atomic_bytes(path, data)
    return "written"


def exact(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}"


def fnum(x) -> float | None:
    return None if x is None else float(x)


def versions() -> dict:
    return {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0]}


# ------------------------------------------------------------------------------------------------ sha256 lists
def read_sha_list(path: str) -> list[tuple[str, str]]:
    """(sha256, recorded path) per line of a sha256sum-style list ('<hex> *<path>'); '#' lines are comments."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            sha, _, name = line.partition(" ")
            name = name.strip()
            name = name[1:] if name.startswith("*") else name
            if not re.fullmatch(r"[0-9a-fA-F]{64}", sha) or not name:
                raise SystemExit(f"refused: {rel(path)}: malformed line {line!r}")
            out.append((sha.lower(), name))
    return out


def write_sha_list(path: str, header: str, files: list[str]) -> list[tuple[str, str]]:
    """Hash `files` into a sha256 list (write-once by its entries: an existing list with the same entries in the
    same order is kept, with its first-written header; other entries are refused)."""
    entries = [(sha256_file(p), rel(p)) for p in files]
    if os.path.exists(path):
        if read_sha_list(path) == entries:
            return entries
        raise SystemExit(f"refused: {rel(path)} exists with other entries (write-once freeze record); the files "
                         f"it lists changed or differ from this run; nothing was replaced")
    text = f"# {header}, written {now()}\n" + "".join(f"{s} *{p}\n" for s, p in entries)
    _atomic_bytes(path, text.encode("utf-8"))
    return entries


def verify_sha_list(path: str, expected_files: list[str] | None = None) -> dict[str, str]:
    """Re-hash every file of one of this script's sha256 lists; SystemExit on a difference. With expected_files,
    the list must name exactly those files (in any order)."""
    if not os.path.isfile(path):
        raise SystemExit(f"refused: {rel(path)} is missing (run the step that writes it first)")
    entries = read_sha_list(path)
    if expected_files is not None:
        want = sorted(rel(p) for p in expected_files)
        if sorted(p for _, p in entries) != want:
            raise SystemExit(f"refused: {rel(path)} does not list exactly the expected files")
    bad = [p for s, p in entries if not os.path.isfile(resolve_listed(p)) or sha256_file(resolve_listed(p)) != s]
    if bad:
        raise SystemExit(f"refused: files differ from {rel(path)} (changed after hashing?): {bad[:5]}")
    return {p: s for s, p in entries}


# ------------------------------------------------------------------------------------------------ frozen inputs
def check_frozen(paths: Paths, name: str, recorded: tuple[str, ...]) -> dict[str, str]:
    """Re-hash the named paths of one registered freeze record; SystemExit when one is absent or differs."""
    rec_path = os.path.join(paths.freeze, FREEZE_FILES[name])
    if not os.path.isfile(rec_path):
        raise SystemExit(f"refused: the freeze record {rel(rec_path)} is missing")
    rec = dict((p, s) for s, p in read_sha_list(rec_path))
    absent = [p for p in recorded if p not in rec]
    if absent:
        raise SystemExit(f"refused: {FREEZE_FILES[name]} does not record {absent}")
    bad = [p for p in recorded if not os.path.isfile(registered_path(paths, p))
           or sha256_file(registered_path(paths, p)) != rec[p]]
    if bad:
        raise SystemExit(f"refused: frozen inputs changed or missing ({FREEZE_FILES[name]}): {bad}")
    return {p: rec[p] for p in recorded}


def check_registered_sim_preds(paths: Paths) -> dict[str, str]:
    """The registered simulator prediction CSVs against preds_sim/matrix.json (itself in step5_preds)."""
    cells = read_json(paths.r("preds_sim", "matrix.json"))["cells"]
    out = {}
    for arm in ARMS:
        for seed in REG_SEEDS:
            for test_arm in ARMS:
                hit = [c for c in cells if c["train_arm"] == arm and int(c["seed"]) == seed
                       and c["test_arm"] == test_arm]
                path = paths.r("preds_sim", f"{arm}_seed{seed}__on_{test_arm}.csv")
                if len(hit) != 1 or not os.path.isfile(path) or sha256_file(path) != hit[0]["csv_sha256"]:
                    raise SystemExit(f"refused: {rel(path)} is missing or differs from preds_sim/matrix.json")
                out[REG_PREFIX + "preds_sim/" + os.path.basename(path)] = hit[0]["csv_sha256"]
    return out


def preflight(paths: Paths) -> dict[str, str]:
    """Every registered input of the study, against its freeze record; SystemExit on any difference."""
    out: dict[str, str] = {}
    out.update(check_frozen(paths, "code", CODE_FILES))
    out.update(check_frozen(paths, "sim", REC_SIM))
    out.update(check_frozen(paths, "features", REC_FEATURES))
    out.update(check_frozen(paths, "models", REC_MODELS))
    out.update(check_frozen(paths, "real", REC_REAL))
    out.update(check_frozen(paths, "preds", REC_PREDS))
    out.update(check_frozen(paths, "labels", REC_LABELS))
    out.update(check_registered_sim_preds(paths))
    if not os.path.isfile(paths.tours) or sha256_file(paths.tours) != paths.tours_sha256:
        raise SystemExit(f"refused: {rel(paths.tours)} is missing or differs from its recorded sha256 (D27)")
    out[REG_PREFIX + "real/tours_score.json"] = paths.tours_sha256
    if T.script_sha256() != out["scripts/cmp728/train_head.py"]:
        raise SystemExit("refused: the imported train_head module is not the frozen file")
    if sha256_file(str(S.SCRIPT)) != out["scripts/cmp728/score.py"]:
        raise SystemExit("refused: the imported score module is not the frozen file")
    return out


def snapshot(paths: Paths) -> dict[str, tuple[int, int]]:
    """{path: (size, mtime_ns)} of every file under the registered models/, preds/ and preds_sim/."""
    snap = {}
    for d in GUARDED:
        for dirpath, _, filenames in os.walk(paths.r(d)):
            for fn in filenames:
                p = os.path.join(dirpath, fn)
                st = os.stat(p)
                snap[os.path.relpath(p, paths.reg).replace("\\", "/")] = (st.st_size, st.st_mtime_ns)
    return snap


def check_snapshot(paths: Paths, before: dict, what: str) -> None:
    after = snapshot(paths)
    if after != before:
        added = sorted(set(after) - set(before))
        removed = sorted(set(before) - set(after))
        changed = sorted(k for k in set(before) & set(after) if before[k] != after[k])
        raise SystemExit(f"refused: the registered folders {GUARDED} changed during {what}: added {added[:5]}, "
                         f"removed {removed[:5]}, changed {changed[:5]}")


# ------------------------------------------------------------------------------------------------ data and models
def load_sim(paths: Paths, frozen: dict[str, str]) -> tuple[dict, dict]:
    """The registered simulator features and manifests of all three arms (train_head.load_arm), cross-checked as
    train-all did (train_head.check_splits with the registered sim/poses.csv) and against the freeze records."""
    datas = {a: T.load_arm(a, paths.r("features"), paths.r("sim")) for a in ARMS}
    split = T.check_splits(datas, paths.r("sim"))
    for a, d in datas.items():
        if d["feat_sha256"] != frozen[REG_PREFIX + f"features/sim_{a}.npz"] \
                or d["manifest_sha256"] != frozen[REG_PREFIX + f"sim/{a}/manifest.csv"]:
            raise SystemExit(f"refused: the {a} simulator features or manifest differ from their freeze records")
    if split.get("poses_sha256") != frozen[REG_PREFIX + "sim/poses.csv"]:
        raise SystemExit("refused: the split check did not use the frozen sim/poses.csv")
    return datas, split


def model_problems(pt: str, js: str, arm: str, seed: int, frozen: dict[str, str]) -> list[str]:
    """Why an existing model does not match the inputs it must have been trained on ([] when it does)."""
    if not (os.path.isfile(pt) and os.path.isfile(js)):
        return ["its .pt or .json is missing"]
    rec = read_json(js)
    out = []
    if sha256_file(pt) != rec.get("model", {}).get("sha256"):
        out.append("the .pt differs from its .json record")
    if rec.get("arm") != arm or rec.get("seed") != seed:
        out.append(f"the record is of {rec.get('arm')} seed {rec.get('seed')}")
    if rec.get("features", {}).get("sha256") != frozen[REG_PREFIX + f"features/sim_{arm}.npz"]:
        out.append("it was trained on other features than the frozen ones")
    if rec.get("manifest", {}).get("sha256") != frozen[REG_PREFIX + f"sim/{arm}/manifest.csv"]:
        out.append("it was trained with another manifest than the frozen one")
    if rec.get("script_sha256") != frozen["scripts/cmp728/train_head.py"]:
        out.append("it was trained by another train_head.py than the frozen one")
    if rec.get("hyperparameters") != json.loads(json.dumps(T.HP)):
        out.append("its hyperparameters are not train_head.HP (D8)")
    return out


def ensure_model(root: str, arm: str, seed: int, data: dict, frozen: dict[str, str], log=say) -> str:
    """Train <arm> seed <seed> into root/models/ with train_head.train (registered data passed in, no summary),
    unless a matching model is there already; an existing model that does not match is refused, never replaced."""
    pt, js = T.model_paths(root, arm, seed)
    if os.path.isfile(pt) and os.path.isfile(js):
        problems = model_problems(pt, js, arm, seed, frozen)
        if problems:
            raise SystemExit(f"refused: {rel(pt)} exists but {'; '.join(problems)}; nothing was replaced")
        log(f"[train] {arm}_seed{seed}: exists and matches its inputs; kept")
        return "kept"
    T.train(arm, seed, out_root=root, data=data, overwrite=False, summary=False, log=log)
    problems = model_problems(pt, js, arm, seed, frozen)
    if problems:
        raise SystemExit(f"refused: the new model {rel(pt)}: {'; '.join(problems)}")
    return "trained"


def model_files(root: str, seeds) -> list[str]:
    out = []
    for arm in ARMS:
        for seed in seeds:
            out.extend(T.model_paths(root, arm, seed))
    return out


def load_models(root: str, seeds, frozen: dict[str, str]) -> dict:
    """{(arm, seed): (pt path, model, record)} of root/models/, each checked against its inputs."""
    models = {}
    for arm in ARMS:
        for seed in seeds:
            pt, js = T.model_paths(root, arm, seed)
            problems = model_problems(pt, js, arm, seed, frozen)
            if problems:
                raise SystemExit(f"refused: {rel(pt)}: {'; '.join(problems)}")
            model, blob = T.load_head(pt)
            if blob.get("arm") != arm or int(blob.get("seed", -1)) != seed:
                raise SystemExit(f"refused: {rel(pt)} holds {blob.get('arm')} seed {blob.get('seed')}")
            models[(arm, seed)] = (pt, model, read_json(js))
    return models


def train_models(paths: Paths, root: str, seeds, frozen: dict[str, str], log=say) -> dict:
    """ensure_model for every arm and seed, after the registered-data cross-checks; returns the training record."""
    datas, split = load_sim(paths, frozen)
    done = {}
    for arm in ARMS:
        for seed in seeds:
            done[f"{arm}_seed{seed}"] = ensure_model(root, arm, seed, datas[arm], frozen, log)
    models = {}
    for arm in ARMS:
        for seed in seeds:
            pt, js = T.model_paths(root, arm, seed)
            rec = read_json(js)
            models[f"{arm}_seed{seed}"] = {"pt": rel(pt), "pt_sha256": sha256_file(pt), "json": rel(js),
                                           "json_sha256": sha256_file(js), "best_epoch": rec["best_epoch"],
                                           "val_macro_f1": rec["val_macro_f1"]}
    record = {"study": "E3, protocol Section 27 D56 (ext_seeds.py)",
              "what": "heads trained with train_head.train(arm, seed, out_root=<this tree>, data=<registered "
                      "features and manifest>, overwrite=False, summary=False)",
              "train_head_sha256": frozen["scripts/cmp728/train_head.py"], "seeds": list(seeds),
              "inputs": {p: frozen[p] for p in REC_SIM + REC_FEATURES[:len(ARMS)]},
              "split_check": split, "hyperparameters": T.HP, "train_threads": T.TRAIN_THREADS,
              "versions": versions(), "models": models}
    return {"record": record, "actions": done}


# ------------------------------------------------------------------------------------------------ predictions
def pred_files(root: str, seeds) -> list[str]:
    """Every prediction file the predict step writes under root."""
    out = []
    for v in VARIANTS:
        out.extend(os.path.join(root, "preds", v, f"{a}_seed{s}.csv") for a in ARMS for s in seeds)
        out.append(os.path.join(root, "preds", v, "index.json"))
    out.extend(os.path.join(root, "preds_sim", f"{a}_seed{s}__on_{t}.csv") for a in ARMS for s in seeds for t in ARMS)
    out.append(os.path.join(root, "preds_sim", "matrix.json"))
    return out


def predict_into(paths: Paths, root: str, models: dict, frozen: dict[str, str], datas: dict | None = None,
                 log=say) -> dict:
    """Real predictions (both variants, every manifest row: both floors) and simulator-validation predictions (every
    arm's val split) of `models`, written once under root/preds/ and root/preds_sim/ in the registered format."""
    torch.set_num_threads(DEFAULT_THREADS)            # inference as in the registered predict-all process
    model_info = {f"{a}_seed{s}": {"path": rel(pt), "sha256": rec["model"]["sha256"]}
                  for (a, s), (pt, _, rec) in models.items()}
    train_features = {f"{a}_seed{s}": {k: rec["features"][k] for k in ("path", "sha256", "meta")}
                      for (a, s), (_, _, rec) in models.items()}
    out = {"real": {}, "sim": None}
    for v in VARIANTS:
        crop_ids, X, feat_path, man_path, meta = T._real_inputs(paths.reg, v)
        feat_sha, man_sha = sha256_file(feat_path), sha256_file(man_path)
        if feat_sha != frozen[REG_PREFIX + f"features/real_{v}.npz"] or man_sha != frozen[REC_REAL[0]]:
            raise SystemExit(f"refused: the real {v} features or the crops manifest differ from their freeze records")
        ext = T.extractor_of(meta, feat_path)
        files = {}
        for (arm, seed), (pt, model, rec) in sorted(models.items(), key=lambda kv: kv[0]):
            T._same_extractor(rec["features"]["extractor"], ext, f"{arm}_seed{seed} vs {rel(feat_path)}")
            data = T.predictions_csv(crop_ids, arm, seed, T.predict_proba(model, X))
            path = os.path.join(root, "preds", v, f"{arm}_seed{seed}.csv")
            write_once(path, data)
            files[os.path.basename(path)] = sha256_bytes(data)
        index = {"variant": v, "n_crops": len(crop_ids), "files_sha256": files, "models": model_info,
                 "features": {"path": rel(feat_path), "sha256": feat_sha, "meta": meta},
                 "train_features": train_features, "manifest": {"path": rel(man_path), "sha256": man_sha},
                 "train_head_sha256": frozen["scripts/cmp728/train_head.py"], "torch_threads": DEFAULT_THREADS,
                 "note": "E3 (protocol D56) predictions on every crop of the variant (both floors), written and "
                         "hashed before any analysis; ext_seeds.py never parses or uses their Kat_2 rows: each such "
                         "line is skipped after its crop id (the text before the first comma) is read, and whole "
                         "files are only hashed"}
        write_once(os.path.join(root, "preds", v, "index.json"), json_bytes(index))
        out["real"][v] = {"n_crops": len(crop_ids), "n_files": len(files)}
        log(f"[predict] real {v}: {len(crop_ids)} crops (both floors) x {len(files)} models -> {rel(root)}")
    if datas is None:
        datas, split = load_sim(paths, frozen)
    else:
        split = T.check_splits(datas, paths.r("sim"))
    cells = []
    for (arm, seed), (pt, model, rec) in sorted(models.items(), key=lambda kv: kv[0]):
        own = datas[arm]
        if rec["features"]["sha256"] != own["feat_sha256"] or rec["manifest"]["sha256"] != own["manifest_sha256"]:
            raise SystemExit(f"refused: {arm}_seed{seed} was trained on other {arm} files than the frozen ones")
        for test_arm in ARMS:
            d = datas[test_arm]
            T._same_extractor(rec["features"]["extractor"], d["extractor"], f"{arm}_seed{seed} vs sim_{test_arm}")
            va = d["split"] == "val"
            probs = T.predict_proba(model, d["X"][va])
            data = T.predictions_csv(d["ids"][va], arm, seed, probs)
            path = os.path.join(root, "preds_sim", f"{arm}_seed{seed}__on_{test_arm}.csv")
            write_once(path, data)
            f1, per = T.macro_f1(d["y"][va], probs.argmax(1))
            cells.append({"train_arm": arm, "seed": seed, "test_arm": test_arm, "macro_f1": f1,
                          "f1_per_class": dict(zip(S.CLASSES, per)), "csv": rel(path),
                          "csv_sha256": sha256_bytes(data)})
    means = {}
    for arm in ARMS:
        for test_arm in ARMS:
            vals = [c["macro_f1"] for c in cells if c["train_arm"] == arm and c["test_arm"] == test_arm]
            if vals:
                means[f"{arm}__on_{test_arm}"] = float(np.mean(vals))
    inputs = {t: {"features": {"path": rel(d["feat_path"]), "sha256": d["feat_sha256"]},
                  "manifest": {"path": rel(d["manifest_path"]), "sha256": d["manifest_sha256"]},
                  "n_val": int((d["split"] == "val").sum())} for t, d in datas.items()}
    matrix = {"cells": cells, "seed_means": means, "seeds": sorted({s for _, s in models}), "inputs": inputs,
              "models": model_info, "split_check": split, "train_head_sha256": frozen["scripts/cmp728/train_head.py"],
              "torch_threads": DEFAULT_THREADS}
    write_once(os.path.join(root, "preds_sim", "matrix.json"), json_bytes(matrix))
    out["sim"] = {"n_cells": len(cells)}
    log(f"[predict] simulator validation: {len(cells)} cells -> {rel(os.path.join(root, 'preds_sim'))}")
    return out


def hash_predictions(root: str, seeds, header: str) -> list[tuple[str, str]]:
    """Hash every prediction file under root into root/preds.sha256 (write-once); refuse a missing or extra file."""
    files = pred_files(root, seeds)
    missing = [rel(p) for p in files if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"refused: prediction files missing (run predict first): {missing[:5]}")
    want = {os.path.normcase(os.path.abspath(p)) for p in files}
    extra = []
    for top in (os.path.join(root, "preds"), os.path.join(root, "preds_sim")):
        for dirpath, _, filenames in os.walk(top):
            extra += [rel(os.path.join(dirpath, f)) for f in filenames
                      if os.path.normcase(os.path.abspath(os.path.join(dirpath, f))) not in want]
    if extra:
        raise SystemExit(f"refused: unexpected files among the predictions (the hash must cover every prediction "
                         f"file): {extra[:5]}")
    return write_sha_list(os.path.join(root, "preds.sha256"), header, files)


# ------------------------------------------------------------------------------------------------ Kat_1 reading
def read_kat1_predictions(path: str, keep_ids: set[str], variant_ids: set[str], model: str, seed: int
                          ) -> dict[str, tuple[str, tuple[float, float, float]]]:
    """{crop_id: (pred, probabilities)} for the rows of a registered-format prediction CSV whose crop_id is in
    keep_ids (the Kat_1 crops of the variant, from the manifest).

    Every other line is skipped after reading its crop_id only (the text before its first comma), so a row of
    another floor is never parsed or used; its crop_id must be a crop of the variant (variant_ids), else the file is
    refused. Every keep_id must appear exactly once, with the file's model and seed, three probabilities and a pred
    equal to their argmax (train_head.predictions_csv)."""
    out: dict[str, tuple[str, tuple[float, float, float]]] = {}
    with open(path, encoding="utf-8", newline="") as f:
        header = f.readline().rstrip("\r\n").lstrip("\ufeff")
        if header != ",".join(T.PRED_COLUMNS):
            raise SystemExit(f"refused: {rel(path)}: header {header!r} is not the registered prediction format")
        for n, line in enumerate(f, start=2):
            line = line.rstrip("\r\n")
            cid = line.split(",", 1)[0]
            if cid not in keep_ids:
                if cid not in variant_ids:
                    raise SystemExit(f"refused: {rel(path)}: line {n} names no crop of this variant")
                continue
            row = next(csv.reader([line]))
            if len(row) != len(T.PRED_COLUMNS) or row[1] != model or row[2] != str(seed):
                raise SystemExit(f"refused: {rel(path)}: line {n} is not a {model} seed {seed} row of 7 fields")
            if cid in out:
                raise SystemExit(f"refused: {rel(path)}: crop {cid} appears twice")
            try:
                probs = (float(row[4]), float(row[5]), float(row[6]))
            except ValueError:
                raise SystemExit(f"refused: {rel(path)}: line {n}: probabilities do not parse") from None
            if row[3] != S.CLASSES[int(np.argmax(probs))]:
                raise SystemExit(f"refused: {rel(path)}: line {n}: pred is not the argmax of its probabilities")
            out[cid] = (row[3], probs)
    if set(out) != keep_ids:
        raise SystemExit(f"refused: {rel(path)} lacks {len(keep_ids - set(out))} of the {len(keep_ids)} Kat_1 crops")
    return out


def read_full_csv(path: str) -> dict[str, tuple[str, tuple[float, float, float]]]:
    """Every row of a simulator prediction CSV (simulator data only)."""
    with open(path, encoding="utf-8", newline="") as f:
        return {r["crop_id"]: (r["pred"], (float(r["p_starter_bars"]), float(r["p_formwork"]),
                                           float(r["p_concrete"]))) for r in csv.DictReader(f)}


# ------------------------------------------------------------------------------------------------ statistics
def pair_counts(lower: list[Fraction], higher: list[Fraction]) -> dict:
    """Over every pair (i, j) of lower[i] and higher[j]: how often lower[i] < higher[j] (strictly), ==, >."""
    n = len(lower) * len(higher)
    if n == 0:
        raise ValueError("pair_counts needs two non-empty lists")
    lt = sum(1 for a in lower for b in higher if a < b)
    eq = sum(1 for a in lower for b in higher if a == b)
    share = Fraction(lt, n)
    return {"n_pairs": n, "n_lower": lt, "n_tie": eq, "n_higher": n - lt - eq, "share": float(share),
            "share_exact": exact(share)}


def rule_verdict(share_exact: str, threshold: Fraction = RULE_MIN) -> str:
    return "holds" if Fraction(share_exact) >= threshold else "does not hold"


def ranks(values) -> list[float]:
    """Ranks 1..n, ties get their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(x, y) -> float | None:
    """Spearman's rho (Pearson correlation of average ranks); None when a variable is constant."""
    rx, ry = np.array(ranks(list(x)), dtype=float), np.array(ranks(list(y)), dtype=float)
    if len(rx) < 2 or rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def median_exact(values: list[Fraction]) -> Fraction:
    v = sorted(values)
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


def spread(values: list[Fraction], seeds) -> dict:
    lo, hi = min(values), max(values)
    med = median_exact(values)
    mean = sum(values, Fraction(0)) / len(values)
    return {"n_seeds": len(values), "median": float(med), "median_exact": exact(med), "min": float(lo),
            "min_exact": exact(lo), "max": float(hi), "max_exact": exact(hi), "range": float(hi - lo),
            "range_exact": exact(hi - lo), "mean": float(mean), "mean_exact": exact(mean),
            "sd": statistics.stdev([float(x) for x in values]) if len(values) > 1 else None,
            "seeds_at_min": [s for s, x in zip(seeds, values) if x == lo],
            "seeds_at_max": [s for s, x in zip(seeds, values) if x == hi]}


def snap(d: np.ndarray) -> np.ndarray:
    return np.where(np.abs(d) < S.SNAP, 0.0, d)


# ------------------------------------------------------------------------------------------------ analysis
def pred_path(paths: Paths, variant: str, arm: str, seed: int) -> str:
    if seed in REG_SEEDS:
        return paths.r("preds", variant, f"{arm}_seed{seed}.csv")
    return paths.e("preds", variant, f"{arm}_seed{seed}.csv")


def analyse_variant(paths: Paths, variant: str, crops_all, table, expected, labels, inputs: dict) -> dict:
    """The D56 outcomes of one variant on Kat_1 (see the module docstring)."""
    variant_crops = S.select_variant(crops_all, variant)
    variant_ids = {c.crop_id for c in variant_crops}
    kat1 = [c for c in variant_crops if c.floor == FLOOR]                  # the Kat_1 filter, before anything else
    keep_ids = {c.crop_id for c in kat1}
    scored, excluded = S.split_by_status(kat1, table, [FLOOR], expected)
    runs = {}
    for arm in ARMS:
        for seed in ALL_SEEDS:
            path = pred_path(paths, variant, arm, seed)
            rows = read_kat1_predictions(path, keep_ids, variant_ids, arm, seed)
            runs[(arm, seed)] = {cid: r[0] for cid, r in rows.items()}
            inputs[rel(path)] = sha256_file(path)
    ev = S.evaluate(scored, labels.by_column, runs, [FLOOR], b=1, seed=BOOT_SEED, known_ids=keep_ids)
    cols = ev.columns
    if not cols:
        raise SystemExit(f"refused: no scored {FLOOR} column in the {variant} variant")
    if any(k[0] != FLOOR for k in cols) or any(labels.by_column[k] != "concrete" for k in cols):
        raise SystemExit("refused: E3 assumes that every scored Kat_1 column carries the label concrete (D40)")
    total = np.array([len(ev.column_crops[k]) for k in cols], dtype=np.float64)
    weights = np.empty((B, len(cols)), dtype=np.float64)
    for i, idx in enumerate(S.bootstrap_column_draws(len(cols), B, BOOT_SEED)):
        weights[i] = np.bincount(idx, minlength=len(cols))
    w_total = weights @ total
    nc, r_draws, per_run = {}, {}, {}
    for key in sorted(runs):
        counts = np.zeros((len(cols), S.K + 1), dtype=np.int64)
        for j, k in enumerate(cols):
            for cid in ev.column_crops[k]:
                raw = runs[key].get(cid)
                counts[j, S.NO_PRED if raw is None else S.pred_index(raw)] += 1
        n_scored, n_conc = int(counts.sum()), int(counts[:, S.CONCRETE].sum())
        r = Fraction(n_conc, n_scored)
        f1 = ev.runs[key]["macro_f1"]
        r_draws[key] = (weights @ counts[:, S.CONCRETE].astype(np.float64)) / w_total
        nc[key] = 1 - r
        per_run[key] = {"registered": key[1] in REG_SEEDS, "predictions": rel(pred_path(paths, variant, *key)),
                        "n_scored_crops": n_scored, "n_not_concrete": n_scored - n_conc,
                        "not_concrete_share": float(1 - r), "not_concrete_share_exact": exact(1 - r),
                        "predicted_counts": {name: int(counts[:, c].sum()) for c, name in enumerate(PRED_NAMES)},
                        "scorer_macro_f1": fnum(f1),
                        # an internal consistency identity: with one class present, the scorer's macro-F1 is
                        # 2r / (1 + r) by algebra over these same counts, so this flag is not a verification
                        "check_2r_over_1_plus_r_equals_scorer_macro_f1": f1 is not None and 2 * r / (1 + r) == f1,
                        "column_bootstrap_sd": float(np.std(1.0 - r_draws[key], ddof=1))}
    if not all(v["check_2r_over_1_plus_r_equals_scorer_macro_f1"] for v in per_run.values()):
        raise SystemExit("refused: a run's not-concrete share does not match the frozen scorer's macro-F1 (the "
                         "internal consistency identity 2r / (1 + r) fails)")

    def seed_mean(arm: str, seeds) -> tuple[Fraction, np.ndarray]:
        r_mean = sum((1 - nc[(arm, s)] for s in seeds), Fraction(0)) / len(seeds)
        draws = np.mean([r_draws[(arm, s)] for s in seeds], axis=0)      # as final_kat1_summary.py
        return 1 - r_mean, 1.0 - draws

    arms_out, means10, values = {}, {}, {}
    for arm in ARMS:
        vals = [nc[(arm, s)] for s in ALL_SEEDS]
        values[arm] = vals
        m10, d10 = seed_mean(arm, ALL_SEEDS)
        m3, d3 = seed_mean(arm, REG_SEEDS)
        m7, d7 = seed_mean(arm, NEW_SEEDS)
        means10[arm] = (m10, d10)
        triples = {c: sum((nc[(arm, s)] for s in c), Fraction(0)) / 3 for c in combinations(ALL_SEEDS, 3)}
        reg_t = triples[REG_SEEDS]
        t_vals = list(triples.values())
        n_lt, n_eq = sum(1 for x in t_vals if x < reg_t), sum(1 for x in t_vals if x == reg_t)
        arms_out[arm] = {
            "per_seed": {str(s): per_run[(arm, s)] for s in ALL_SEEDS},
            "summary_seeds_0_9": spread(vals, ALL_SEEDS),
            "summary_registered_seeds_0_2": spread([nc[(arm, s)] for s in REG_SEEDS], REG_SEEDS),
            "summary_new_seeds_3_9": spread([nc[(arm, s)] for s in NEW_SEEDS], NEW_SEEDS),
            "descriptive": {
                "ten_seed_mean": float(m10), "ten_seed_mean_exact": exact(m10),
                "ten_seed_mean_ci95": S.percentile_interval(d10),
                "registered_three_seed_mean": float(m3), "registered_three_seed_mean_ci95": S.percentile_interval(d3),
                "new_seven_seed_mean": float(m7), "new_seven_seed_mean_ci95": S.percentile_interval(d7),
                "seed_sd": statistics.stdev([float(x) for x in vals]),
                "median_column_bootstrap_sd_of_one_seed": float(np.median(
                    [per_run[(arm, s)]["column_bootstrap_sd"] for s in ALL_SEEDS])),
                "seed_triples": {"n": len(t_vals), "min": float(min(t_vals)), "max": float(max(t_vals)),
                                 "median": float(median_exact(t_vals)), "registered_triple_mean": float(reg_t),
                                 "n_triples_below_registered": n_lt, "n_triples_equal_registered": n_eq,
                                 "registered_mid_rank_share": (n_lt + n_eq / 2) / len(t_vals)},
                "predicted_counts_summed_over_seeds_0_9": {name: sum(per_run[(arm, s)]["predicted_counts"][name]
                                                                     for s in ALL_SEEDS) for name in PRED_NAMES}}}
    pairs = {}
    for x, y in (("appearance", "clutter"), ("clutter", "plain"), ("appearance", "plain")):
        pairs[f"{x}_vs_{y}"] = {f"{x}_lower": pair_counts(values[x], values[y]),
                                f"{y}_lower": pair_counts(values[y], values[x])}
    rules = {}
    for name, (lo, hi) in list(RULES.items()) + [("E3-b_literal_reading", E3B_LITERAL)]:
        pc = pair_counts(values[lo], values[hi])
        t_lo = [sum((nc[(lo, s)] for s in c), Fraction(0)) / 3 for c in combinations(ALL_SEEDS, 3)]
        t_hi = [sum((nc[(hi, s)] for s in c), Fraction(0)) / 3 for c in combinations(ALL_SEEDS, 3)]
        rules[name] = {"statement": f"share of the {pc['n_pairs']} seed pairs ({lo} seed, {hi} seed), seeds 0-9 each, "
                                    f"in which {lo} has the strictly lower {FLOOR} not-concrete share",
                       "lower_arm": lo, "higher_arm": hi, "threshold": exact(RULE_MIN), **pc,
                       "verdict": rule_verdict(pc["share_exact"]),
                       "descriptive_three_seed_studies": pair_counts(t_lo, t_hi)}
    rules["E3-b"]["reading"] = ("'the same is done for plain against clutter' read in the direction of the registered "
                                "seed means (clutter below plain), as E3-a's direction (appearance below clutter) is; "
                                "fixed before the first run")
    rules["E3-b_literal_reading"]["reading"] = ("the literal substitution of plain for appearance in E3-a (plain "
                                                "below clutter); reported next to E3-b, not the primary reading")
    reg_means = {a: seed_mean(a, REG_SEEDS)[0] for a in ARMS}
    direction = {name: bool(reg_means[lo] < reg_means[hi]) for name, (lo, hi) in RULES.items()}
    diffs = {}
    for a, b in (("appearance", "clutter"), ("clutter", "plain"), ("appearance", "plain")):
        d = snap(means10[a][1] - means10[b][1])
        val = means10[a][0] - means10[b][0]
        diffs[f"{a}-{b}"] = {"value": float(val), "value_exact": exact(val), "ci95": S.percentile_interval(d),
                             "share_draws_le_0": float(np.mean(d <= 0))}
    return {"role": "primary" if variant == PRIMARY else "sensitivity",
            "n_scored_columns": len(cols), "n_scored_crops_per_run": int(total.sum()),
            "excluded_crops_by_tour_status": excluded[FLOOR],
            "arms": arms_out, "pairs_seeds_0_9": pairs, "rules": rules,
            "registered_seed_means_order_as_rules_assume": direction,
            "descriptive_paired_differences_ten_seed_means": diffs,
            "_registered_three_seed": {a: {"mean": float(seed_mean(a, REG_SEEDS)[0]),
                                           "ci95": S.percentile_interval(seed_mean(a, REG_SEEDS)[1]),
                                           "per_seed": {str(s): float(nc[(a, s)]) for s in REG_SEEDS}}
                                       for a in ARMS}}


def cross_check_final_summary(paths: Paths, per_variant: dict, inputs: dict) -> dict:
    """The registered seeds' values of this analysis against analysis/final_kat1_summary.json (D45)."""
    if not os.path.isfile(paths.final_summary):
        raise SystemExit(f"refused: {rel(paths.final_summary)} is missing (the registered-seed cross-check needs it)")
    doc = read_json(paths.final_summary)
    inputs[rel(paths.final_summary)] = sha256_file(paths.final_summary)
    worst, rows = 0.0, {}
    for v, res in per_variant.items():
        for arm, mine in res["_registered_three_seed"].items():
            ref = doc["sets"][f"registered_{v}"]["models"][arm]
            pairs = [(mine["mean"], ref["false_alarm_share"])] + list(zip(mine["ci95"], ref["false_alarm_share_ci95"]))
            if sorted(mine["per_seed"]) != sorted(ref["false_alarm_share_per_seed"]):
                raise SystemExit(f"refused: final_kat1_summary.json has other seeds for {arm} ({v})")
            pairs += [(mine["per_seed"][s], ref["false_alarm_share_per_seed"][s]) for s in mine["per_seed"]]
            diff = max(abs(a - b) for a, b in pairs)
            rows[f"{v}/{arm}"] = diff
            worst = max(worst, diff)
    if worst > CROSS_CHECK_TOL:
        raise SystemExit(f"refused: the registered seeds' values differ from final_kat1_summary.json by {worst:.3g}")
    return {"file": rel(paths.final_summary), "max_abs_difference": worst, "tolerance": CROSS_CHECK_TOL,
            "per_variant_arm": rows, "result": "equal within tolerance"}


def simulator_section(paths: Paths, per_variant: dict, inputs: dict) -> dict:
    """Own-arm validation macro-F1 per seed, the 10-seed cross-arm matrix, and its link with the Kat_1 share."""
    reg_cells = read_json(paths.r("preds_sim", "matrix.json"))["cells"]
    ext_cells = read_json(paths.e("preds_sim", "matrix.json"))["cells"]
    cells = [c for c in reg_cells if int(c["seed"]) in REG_SEEDS] + \
        [c for c in ext_cells if int(c["seed"]) in NEW_SEEDS]
    own, matrix, link = {}, {}, {}
    for arm in ARMS:
        per = {}
        for seed in ALL_SEEDS:
            js = T.model_paths(paths.reg if seed in REG_SEEDS else paths.ext, arm, seed)[1]
            rec = read_json(js)
            inputs[rel(js)] = sha256_file(js)
            cell = [c for c in cells if c["train_arm"] == arm and int(c["seed"]) == seed and c["test_arm"] == arm]
            if len(cell) != 1:
                raise SystemExit(f"refused: no single simulator cell for {arm} seed {seed}")
            per[str(seed)] = {"val_macro_f1": rec["val_macro_f1"], "best_epoch": rec["best_epoch"],
                              "matrix_cell_minus_record": cell[0]["macro_f1"] - rec["val_macro_f1"]}
        f1s = [per[str(s)]["val_macro_f1"] for s in ALL_SEEDS]
        own[arm] = {"per_seed": per, "median": float(np.median(f1s)), "min": min(f1s), "max": max(f1s),
                    "mean": float(np.mean(f1s))}
        for v, res in per_variant.items():
            shares = [res["arms"][arm]["per_seed"][str(s)]["not_concrete_share"] for s in ALL_SEEDS]
            link.setdefault(v, {})[arm] = spearman(f1s, shares)
    for arm in ARMS:
        for test_arm in ARMS:
            vals = [c["macro_f1"] for c in cells if c["train_arm"] == arm and c["test_arm"] == test_arm]
            if len(vals) != len(ALL_SEEDS):
                raise SystemExit(f"refused: the simulator matrix lacks seeds for {arm} on {test_arm}")
            matrix[f"{arm}__on_{test_arm}"] = {"mean": float(np.mean(vals)), "min": min(vals), "max": max(vals)}
    inputs[rel(paths.r("preds_sim", "matrix.json"))] = sha256_file(paths.r("preds_sim", "matrix.json"))
    inputs[rel(paths.e("preds_sim", "matrix.json"))] = sha256_file(paths.e("preds_sim", "matrix.json"))
    return {"own_arm_val_macro_f1": own, "cross_arm_matrix_ten_seeds": matrix,
            "descriptive_spearman_val_macro_f1_vs_kat1_not_concrete_share": link,
            "note": "simulator validation: each arm's own held-out poses (D7, 3,000 crops); descriptive only"}


def determinism_section(paths: Paths, inputs: dict) -> dict:
    """The determinism record of check-determinism (analyse refuses to start without it)."""
    path = os.path.join(paths.repro, "determinism.json")
    doc = read_json(path)
    inputs[rel(path)] = sha256_file(path)
    keys = ("training_bit_reproducible", "real_predictions_byte_identical", "sim_predictions_byte_identical",
            "versions", "registered_versions", "torch_threads_predict")
    return {"status": "run", "record": rel(path), **{k: doc.get(k) for k in keys},
            "per_arm_pt_bytes_identical": {a: doc["per_arm"][a]["model"]["pt_bytes_identical"] for a in ARMS}}


def render_md(res: dict) -> str:
    L = ["# E3: training-seed variance of the heads (protocol Section 27, D56)", "",
         "EXPLORATORY. Post hoc with respect to the Kat_1 labels (all concrete, D40); Kat_1 only; never a test of H1 "
         "or H2. The not-concrete share of a run is 1 - r, the share of its scored Kat_1 crops not predicted "
         "concrete (the false-alarm share, D42 c1). Seeds 0-2 are the registered models (frozen predictions); seeds "
         "3-9 were trained for E3 with the same code, features and hyperparameters (D8).", ""]
    for v in VARIANTS:
        r = res["variants"][v]
        L += [f"## {v} ({r['role']}): {r['n_scored_columns']} columns, {r['n_scored_crops_per_run']} crops per run", "",
              "| arm | median | min | max | range | 10-seed mean [95% CI] | seeds 0-2 mean | seeds 3-9 mean |",
              "|---|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            a = r["arms"][arm]
            s, d = a["summary_seeds_0_9"], a["descriptive"]
            ci = d["ten_seed_mean_ci95"]
            L.append(f"| {arm} | {s['median']:.3f} | {s['min']:.3f} | {s['max']:.3f} | {s['range']:.3f} | "
                     f"{d['ten_seed_mean']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {d['registered_three_seed_mean']:.3f} | "
                     f"{d['new_seven_seed_mean']:.3f} |")
        L += [""]
        for arm in ARMS:
            per = r["arms"][arm]["per_seed"]
            L.append(f"- {arm}, per seed 0-9: " + ", ".join(f"{per[str(s)]['not_concrete_share']:.3f}"
                                                              for s in ALL_SEEDS))
        L += ["", "| comparison over the seed pairs | role | share of pairs with the first arm strictly lower | ties "
              "| verdict (at least 9/10) |", "|---|---|---|---|---|"]
        for name, rule in r["rules"].items():          # no rule code in the table text; the names follow it
            L.append(f"| {rule['lower_arm']} lower than {rule['higher_arm']} | {RULE_ROLES_MD[name]} | "
                     f"{rule['share']:.2f} ({rule['n_lower']}/{rule['n_pairs']}) | {rule['n_tie']} | "
                     f"{rule['verdict']} |")
        L += ["", "- The rows are, in this order, the rules " + ", ".join(r["rules"]) + " of the JSON file.", ""]
    det = res["determinism"]
    L += ["## Determinism of training (a reported fact, not a gate)", "",
          f"- seed 0 retrained: .pt bytes identical to the registered models: {det['training_bit_reproducible']}; "
          f"real predictions byte-identical: {det['real_predictions_byte_identical']}; simulator predictions "
          f"byte-identical: {det['sim_predictions_byte_identical']}."]
    L += ["", "## Notes", ""] + [f"- {x}" for x in res["readings"]] + [""]
    return "\n".join(L)


def analyse(paths: Paths, log=say) -> dict:
    """The analysis step (see the module docstring); writes the analysis JSON and MD once."""
    check_roots(paths)
    frozen = preflight(paths)
    if not os.path.isfile(os.path.join(paths.repro, "determinism.json")):
        raise SystemExit("refused: run check-determinism before analyse (its record is part of the write-once "
                         "analysis; its content is not a gate)")
    before = snapshot(paths)
    listed_models = verify_sha_list(paths.e("models.sha256"), model_files(paths.ext, NEW_SEEDS))
    listed_preds = verify_sha_list(paths.e("preds.sha256"), pred_files(paths.ext, NEW_SEEDS))
    inputs: dict[str, str] = {rel(paths.e("models.sha256")): sha256_file(paths.e("models.sha256")),
                              rel(paths.e("preds.sha256")): sha256_file(paths.e("preds.sha256"))}
    log_rows: list = []
    crops_all, _ = S.read_manifest(paths.manifest, "manifest", log_rows)
    expected = S.expected_columns([FLOOR], log_rows)
    table = S.check_tours(S.read_tours(paths.tours, log_rows), [FLOOR], expected)
    labels = S.read_labels(paths.labels, 1, log_rows)
    if labels.labeler != "user" or labels.development_only:
        raise SystemExit("refused: E3 uses the user's course labels only (D40)")
    for row in log_rows:
        inputs.setdefault(row["path"], row["sha256"])
    per_variant = {v: analyse_variant(paths, v, crops_all, table, expected, labels, inputs) for v in VARIANTS}
    cross = cross_check_final_summary(paths, per_variant, inputs)
    sim = simulator_section(paths, per_variant, inputs)
    det = determinism_section(paths, inputs)
    for res in per_variant.values():
        res.pop("_registered_three_seed")
    prim = per_variant[PRIMARY]["rules"]
    result = {
        "what": "E3 (protocol Section 27, D56): training-seed variance of the three simulator-trained heads on "
                "Kat_1; EXPLORATORY (post hoc with respect to the known Kat_1 labels); never a test of H1 or H2",
        "script": rel(SCRIPT), "script_sha256": script_sha256(),
        "train_head_sha256": frozen["scripts/cmp728/train_head.py"], "score_sha256": frozen["scripts/cmp728/score.py"],
        "settings": {"floor": FLOOR, "primary_variant": PRIMARY, "sensitivity_variant": SENSITIVITY,
                     "registered_seeds": list(REG_SEEDS), "new_seeds": list(NEW_SEEDS),
                     "rule_threshold": exact(RULE_MIN), "bootstrap": {"b": B, "seed": BOOT_SEED,
                                                                      "draws": "score.bootstrap_column_draws"}},
        "definitions": {
            "not_concrete_share": "1 - r, r = the share of a run's scored Kat_1 crops predicted concrete (Section 27; "
                                  "D42 c1: with every Kat_1 label concrete it is the false-alarm share); the frozen "
                                  "scorer's macro-F1 of the run equals 2r / (1 + r), an internal consistency identity "
                                  "recorded per run",
            "check_2r_over_1_plus_r_equals_scorer_macro_f1": "an internal consistency identity, not a verification: "
                                                             "with one class present it holds by algebra, because the "
                                                             "counts come from the same runs and scored columns as "
                                                             "the scorer's; the independent checks are the "
                                                             "cross-check of seeds 0-2 against "
                                                             "final_kat1_summary.json and the recomputation of D61",
            "pairs": "every pair (i, j) of a seed i of the first arm and a seed j of the second, seeds 0-9 each "
                     "(100 pairs); 'lower' is strict, so a tie is not lower; the 9/10 threshold is compared exactly "
                     "as a fraction",
            "E3-a": "holds iff the share of pairs (appearance seed, clutter seed) with appearance lower is >= 9/10",
            "E3-b": "holds iff the share of the 100 pairs (plain seed, clutter seed), seeds 0-9 each, in which clutter "
                    "has the strictly lower Kat_1 not-concrete share is >= 9/10 (the reading of 'the same is done for "
                    "plain against clutter' in the direction of the registered seed means, as for E3-a, fixed before "
                    "the first run); the literal substitution (plain lower) is reported as E3-b_literal_reading"},
        "verdicts_primary": {k: prim[k]["verdict"] for k in prim},
        "variants": per_variant,
        "simulator": sim,
        "determinism": det,
        "cross_check_registered_seeds": cross,
        "new_models": {p: s for p, s in listed_models.items()},
        "new_predictions_hashed_in": rel(paths.e("preds.sha256")),
        "n_new_prediction_files": len(listed_preds),
        "kat2": "the new prediction files hold every crop of each variant (both floors); they were written and "
                "hashed before this analysis, and their Kat_2 rows were never parsed or used: each such line is "
                "skipped after its crop id (the text before the first comma) is read, and whole files are only "
                "hashed (D31 c)",
        "readings": [
            "One class is present on Kat_1 (concrete), so a share ranks false 'not concrete' answers on finished "
            "columns only; it says nothing about telling formwork from concrete (D46).",
            f"The intervals cover column sampling over n = {per_variant[PRIMARY]['n_scored_columns']} columns of one "
            f"floor and day; the crops of a column are views of one element. The seed distribution is reported next "
            f"to them, not inside them.",
            "The seed variance here is initialisation, shuffle and dropout variance with fixed data and features "
            "(the same simulator samples, split and frozen features; no augmentation, D8).",
            "Seeds 0-2 are the registered models; E3 adds seeds and changes no registered result.",
            "Seeds 3-9's shares are verified only by the independent recomputation of D61.",
            "E3-b's direction (clutter below plain, the order of the registered seed means) is a reading of D56, "
            "fixed before the first run (see definitions); the literal reading (plain below clutter) is reported "
            "next to it."],
        "inputs": [{"path": p, "sha256": s} for p, s in sorted(inputs.items())],
    }
    write_once(paths.analysis_json, json_bytes(result))
    write_once(paths.analysis_md, render_md(result).encode("utf-8"))
    check_snapshot(paths, before, "analyse")
    log(f"[analyse] wrote {rel(paths.analysis_json)} and {rel(paths.analysis_md)}; primary ({PRIMARY}) verdicts: "
        + ", ".join(f"{k} {v}" for k, v in result["verdicts_primary"].items()))
    return result


# ------------------------------------------------------------------------------------------------ steps
def step_train(paths: Paths, log=say) -> dict:
    check_roots(paths)
    frozen = preflight(paths)
    before = snapshot(paths)
    out = train_models(paths, paths.ext, NEW_SEEDS, frozen, log)
    write_sha_list(paths.e("models.sha256"), "E3 (protocol D56) heads, seeds 3-9, trained with train_head.train",
                   model_files(paths.ext, NEW_SEEDS))
    write_once(paths.e("train_record.json"), json_bytes(out["record"]))
    check_snapshot(paths, before, "train")
    log(f"[train] {sum(1 for x in out['actions'].values() if x == 'trained')} trained, "
        f"{sum(1 for x in out['actions'].values() if x == 'kept')} kept -> {rel(paths.e('models'))}")
    return out


def step_predict(paths: Paths, log=say) -> dict:
    check_roots(paths)
    frozen = preflight(paths)
    before = snapshot(paths)
    verify_sha_list(paths.e("models.sha256"), model_files(paths.ext, NEW_SEEDS))
    models = load_models(paths.ext, NEW_SEEDS, frozen)
    out = predict_into(paths, paths.ext, models, frozen, log=log)
    check_snapshot(paths, before, "predict")
    return out


def step_hash(paths: Paths, log=say) -> list:
    check_roots(paths)
    before = snapshot(paths)
    verify_sha_list(paths.e("models.sha256"), model_files(paths.ext, NEW_SEEDS))
    entries = hash_predictions(paths.ext, NEW_SEEDS, "E3 (protocol D56) predictions of seeds 3-9 (real: both "
                                                     "floors and variants; simulator validation), before any analysis")
    check_snapshot(paths, before, "hash")
    log(f"[hash] {len(entries)} prediction files in {rel(paths.e('preds.sha256'))}")
    return entries


def compare_models(paths: Paths, arm: str) -> dict:
    reg_pt, reg_js = T.model_paths(paths.reg, arm, REPRO_SEED)
    rep_pt, rep_js = T.model_paths(paths.repro, arm, REPRO_SEED)
    a, b = sha256_file(reg_pt), sha256_file(rep_pt)
    sd1, sd2 = T.load_head(reg_pt)[1]["state_dict"], T.load_head(rep_pt)[1]["state_dict"]
    same_keys = set(sd1) == set(sd2) and all(sd1[k].shape == sd2[k].shape for k in sd1)
    equal = same_keys and all(torch.equal(sd1[k], sd2[k]) for k in sd1)
    max_diff = max(float((sd1[k].double() - sd2[k].double()).abs().max()) for k in sd1) if same_keys else None
    r1, r2 = read_json(reg_js), read_json(rep_js)
    fields = ("best_epoch", "val_macro_f1", "curve", "class_counts", "class_weights", "hyperparameters")
    return {"registered_pt": rel(reg_pt), "registered_pt_sha256": a, "repro_pt": rel(rep_pt), "repro_pt_sha256": b,
            "pt_bytes_identical": a == b, "state_dict_identical": equal, "state_dict_max_abs_diff": max_diff,
            "record_fields_identical": {k: r1.get(k) == r2.get(k) for k in fields},
            "best_epoch": {"registered": r1.get("best_epoch"), "repro": r2.get("best_epoch")},
            "val_macro_f1": {"registered": r1.get("val_macro_f1"), "repro": r2.get("val_macro_f1")}}


def compare_real(paths: Paths, arm: str, variant: str, keep_ids: set, variant_ids: set) -> dict:
    reg = paths.r("preds", variant, f"{arm}_seed{REPRO_SEED}.csv")
    rep = os.path.join(paths.repro, "preds", variant, f"{arm}_seed{REPRO_SEED}.csv")
    a, b = sha256_file(reg), sha256_file(rep)
    out = {"registered": rel(reg), "repro": rel(rep), "bytes_identical": a == b}
    if a != b:                                       # the finer comparison covers the Kat_1 rows only
        ra = read_kat1_predictions(reg, keep_ids, variant_ids, arm, REPRO_SEED)
        rb = read_kat1_predictions(rep, keep_ids, variant_ids, arm, REPRO_SEED)
        out["kat1_rows_compared"] = len(ra)
        out["kat1_pred_disagreements"] = sum(1 for c in ra if ra[c][0] != rb[c][0])
        out["kat1_max_abs_probability_diff"] = max(abs(x - y) for c in ra for x, y in zip(ra[c][1], rb[c][1]))
    return out


def compare_sim(paths: Paths, arm: str, test_arm: str) -> dict:
    name = f"{arm}_seed{REPRO_SEED}__on_{test_arm}.csv"
    reg, rep = paths.r("preds_sim", name), os.path.join(paths.repro, "preds_sim", name)
    a, b = sha256_file(reg), sha256_file(rep)
    out = {"bytes_identical": a == b}
    if a != b:
        ra, rb = read_full_csv(reg), read_full_csv(rep)
        if set(ra) != set(rb):
            out["same_rows"] = False
            return out
        out["pred_disagreements"] = sum(1 for c in ra if ra[c][0] != rb[c][0])
        out["max_abs_probability_diff"] = max(abs(x - y) for c in ra for x, y in zip(ra[c][1], rb[c][1]))
    return out


def step_check_determinism(paths: Paths, log=say) -> dict:
    """Retrain seed 0 into ext_seeds/repro_seed0/, predict, hash, compare with the registered files. Never a gate."""
    check_roots(paths)
    frozen = preflight(paths)
    before = snapshot(paths)
    root = paths.repro
    datas, split = load_sim(paths, frozen)
    for arm in ARMS:
        ensure_model(root, arm, REPRO_SEED, datas[arm], frozen, log)
    write_sha_list(os.path.join(root, "models.sha256"), "E3 determinism check: seed 0 retrained with "
                   "train_head.train", model_files(root, (REPRO_SEED,)))
    models = load_models(root, (REPRO_SEED,), frozen)
    predict_into(paths, root, models, frozen, datas=datas, log=log)
    hash_predictions(root, (REPRO_SEED,), "E3 determinism check: predictions of the retrained seed 0 (real: both "
                                          "floors and variants; simulator validation), before any comparison")
    crops_all, _ = S.read_manifest(paths.manifest, "manifest")
    per_arm = {}
    for arm in ARMS:
        real = {}
        for v in VARIANTS:
            vc = S.select_variant(crops_all, v)
            real[v] = compare_real(paths, arm, v, {c.crop_id for c in vc if c.floor == FLOOR},
                                   {c.crop_id for c in vc})
        per_arm[arm] = {"model": compare_models(paths, arm), "real": real,
                        "sim": {t: compare_sim(paths, arm, t) for t in ARMS}}
    reg_versions = {a: read_json(T.model_paths(paths.reg, a, REPRO_SEED)[1]).get("versions") for a in ARMS}
    doc = {"what": "E3 determinism check (protocol D56 task): seed 0 of every arm retrained with train_head.train "
                   "and compared with the registered model and predictions; a reported fact, not a gate",
           "train_head_sha256": frozen["scripts/cmp728/train_head.py"],
           "training_bit_reproducible": all(p["model"]["pt_bytes_identical"] for p in per_arm.values()),
           "state_dicts_identical": all(p["model"]["state_dict_identical"] for p in per_arm.values()),
           "real_predictions_byte_identical": all(r["bytes_identical"] for p in per_arm.values()
                                                  for r in p["real"].values()),
           "sim_predictions_byte_identical": all(r["bytes_identical"] for p in per_arm.values()
                                                 for r in p["sim"].values()),
           "per_arm": per_arm, "versions": versions(), "registered_versions": reg_versions,
           "torch_threads_train": T.TRAIN_THREADS, "torch_threads_predict": DEFAULT_THREADS,
           "note": "whole-file sha256 comparisons cover both floors; any finer comparison of real predictions covers "
                   "the Kat_1 rows only"}
    write_once(os.path.join(root, "determinism.json"), json_bytes(doc))
    check_snapshot(paths, before, "check-determinism")
    log(f"[check-determinism] training bit-reproducible: {doc['training_bit_reproducible']}; real predictions "
        f"byte-identical: {doc['real_predictions_byte_identical']}; simulator predictions byte-identical: "
        f"{doc['sim_predictions_byte_identical']} (a reported fact, not a gate)")
    return doc


def step_analyse(paths: Paths, log=say) -> dict:
    return analyse(paths, log)


STEP_FUNCS = {"train": step_train, "predict": step_predict, "hash": step_hash,
              "check-determinism": step_check_determinism, "analyse": step_analyse}


# ------------------------------------------------------------------------------------------------ run-all
def stamp(paths: Paths, line: str) -> None:
    os.makedirs(os.path.dirname(paths.stamps), exist_ok=True)
    with open(paths.stamps, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def confirmed(confirm: str | None, own: str) -> bool:
    c = str(confirm or "").strip().lower()
    return bool(re.fullmatch(r"[0-9a-f]{64}", c)) and c == own


def run_all(paths: Paths, confirm: str) -> int:
    """Every step in order, each in its own process; refuses unless `confirm` is this file's sha256."""
    try:
        check_roots(paths)
    except SystemExit as e:
        say(e.code)
        return 2
    own = script_sha256()
    if not confirmed(confirm, own):
        say(f"refused: --confirm-sha256 does not equal the sha256 of {rel(SCRIPT)}; nothing was run")
        return 2
    try:
        frozen = preflight(paths)
        if not os.path.isfile(paths.final_summary):
            raise SystemExit(f"refused: {rel(paths.final_summary)} is missing (the analysis cross-check needs it)")
    except SystemExit as e:
        say(e)
        return 3
    stamp(paths, f"# {STUDY} run-all (protocol Section 27, D56, study E3), started {now()}")
    stamp(paths, f"{own} *{rel(SCRIPT)}")
    stamp(paths, f"roots reg={rel(paths.reg)} ext={rel(paths.ext)} tours_sha256={paths.tours_sha256} "
                 f"{SYNTHETIC_ENV}={os.environ.get(SYNTHETIC_ENV, 'unset')}")
    for p, s in sorted(frozen.items()):
        stamp(paths, f"{s} *{p}")
    stamp(paths, f"begin {now()}")
    os.makedirs(paths.step_logs, exist_ok=True)
    for step in STEPS:
        log_path = os.path.join(paths.step_logs, f"{step}.log")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", KMP_DUPLICATE_LIB_OK="TRUE", CUDA_VISIBLE_DEVICES="-1")
        cmd = [sys.executable, "-B", SCRIPT, step, "--confirm-sha256", own, "--reg-root", paths.reg,
               "--ext-root", paths.ext, "--tours-sha256", paths.tours_sha256]
        with open(log_path, "ab") as lf:
            lf.write(f"=== {step} {now()}\n".encode("utf-8"))
            lf.flush()
            rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
        stamp(paths, f"{step} exit={rc} {now()}")
        if rc != 0:
            stamp(paths, f"STOP {step} failed (see {rel(log_path)})")
            return rc
    stamp(paths, f"end {now()}")
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--confirm-sha256", required=True,
                        help="the sha256 of this file (its frozen version); anything else is refused")
    common.add_argument("--reg-root", default=None, help=argparse.SUPPRESS)
    common.add_argument("--ext-root", default=None, help=argparse.SUPPRESS)
    common.add_argument("--tours-sha256", default=None, help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in STEPS + ("run-all",):
        sub.add_parser(name, parents=[common])
    a = ap.parse_args(argv)
    flagged = nondefault_flags(a.reg_root, a.ext_root, a.tours_sha256)
    if flagged and os.environ.get(SYNTHETIC_ENV) != "1":
        say(f"refused: {', '.join(flagged)} with a value other than the default is accepted only in the synthetic "
            f"tests ({SYNTHETIC_ENV}=1); the registered run uses the default roots and the D27 hash; nothing was run")
        return 2
    paths = make_paths(a.reg_root, a.ext_root, a.tours_sha256)
    try:
        check_roots(paths)
    except SystemExit as e:
        say(e.code)
        return 2
    if a.cmd == "run-all":
        return run_all(paths, a.confirm_sha256)
    if not confirmed(a.confirm_sha256, script_sha256()):
        say(f"refused: --confirm-sha256 does not equal the sha256 of {rel(SCRIPT)}; nothing was run")
        return 2
    try:
        STEP_FUNCS[a.cmd](paths)
    except SystemExit as e:
        if isinstance(e.code, str):
            say(e.code)
            return 3
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
