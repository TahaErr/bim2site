"""posthoc_kat1.py -- CMP 728: studies E4, E5 and E7 of the strengthening programme (protocol Section 27: D57, D58,
D60), computed from the frozen Kat_1 predictions.

EXPLORATORY, POST HOC (Section 27). The Kat_1 labels are the user's labels, all concrete (D40), and they were known
when these studies were designed, so every result here is exploratory. Nothing here tests H1 or H2 or changes a
registered result. No model, feature extractor or VLM is run and no image is opened: the studies read only frozen
prediction CSVs (preds/<variant>/, preds_restricted/<variant>/), the crops manifest, the tours file, the user's Kat_1
labels, the element footprints of the frozen sheet and, for E7, the element boxes that the context experiment writes
(context_ablation.py 'boxes', geometry only). Kat_2 is never used: the crops are the scored Kat_1 crops built by
score.py's own readers (floors [Kat_1]); prediction rows of other crops are skipped without reading their values;
score.py's readers parse the manifest and tour metadata of both floors, as the scorer does; no Kat_2 label or
prediction is read.

Common rules (Section 27)
  Crops and columns: score.py's readers (manifest, tours_score.json, the user's labels; scored = captured), as the
    scorer and final_kat1_summary.py build them: 50 columns sorted by (floor, column_id), 150 crops per variant (one
    per column and tour), every column labelled concrete (else the run refuses).
  'Not concrete' share = 1 - r: the share of a model's scored Kat_1 answers that are not concrete (an invalid answer
    is not concrete). With every label concrete, every such answer is a false alarm.
  Seeds: plain, appearance and clutter 0, 1, 2 (the registered heads); the VLM 0. A model's value is the mean over its
    seeds (exact fractions).
  Intervals: score.bootstrap_column_draws(50, B = 10000, seed 0). A drawn column brings all its crops, as often as it
    is drawn; a run's draw value is its statistic on the drawn columns; a model's draw value is the mean over its
    seeds. The same draws serve every study, model, rule and variant, so every difference is paired.
    95% interval: score.percentile_interval; a draw difference within score.SNAP (1e-12) of 0 is set to 0.
  Variants: noise (primary) and zero (sensitivity), always analysed separately.

E4, multi-view fusion (D57; descriptive)
  1. Decision rules. 'registered': a crop's answer is its frozen pred in preds/<variant>, and the fusion rules use its
     frozen probability vector p. 'restricted' (D29, the registered secondary analysis): the answer is the pred of
     preds_restricted/<variant> (argmax of p_formwork, p_concrete, ties to formwork), and the fusion rules use the
     frozen p_formwork and p_concrete, as D29 does (the restricted file carries the same probabilities; checked). The
     VLM's answers are its frozen answers under both rules (preds_restricted holds a copy, D29); its p_* columns are
     one-hot answer indicators, not probabilities, so only the majority vote applies to it.
  2. Column decisions, per column and run, from the column's scored crops (one per tour), in exact rational arithmetic
     on the parsed probability values. The ties of every rule are counted.
     majority        the most frequent crop answer. An invalid or missing answer is a vote for 'no state' (as in
                     score.py's floor progress). A tie is resolved to concrete if concrete is among the tied options,
                     otherwise to the tied class with the lowest index ('no state' last).
     mean_prob       registered: the class with the largest column sum of p (the argmax of the mean probabilities),
                     the lowest index on a tie. Restricted: formwork iff the column sum of p_formwork is >= the column
                     sum of p_concrete (D29's argmax and its tie to formwork), else concrete. A tie: more than one of
                     the competing classes attains the maximum.
     most_confident  the answer of the crop with the largest confidence: max(p) (registered) or
                     max(p_formwork, p_concrete) (restricted: the raw values D29 compares). If several crops share
                     that maximum and their answers differ, the majority rule's tie resolution among their answers
                     decides (a tie). Byte-identical crops (the same view chosen in two tours, zero variant) share
                     their answer, so they never make a tie.
     Unregistered extras of the restricted rule (descriptive): mean_prob_renormalised and most_confident_renormalised,
     the same two rules on the posterior renormalised over formwork and concrete, (0, p_formwork / s, p_concrete / s),
     s = p_formwork + p_concrete ((0, 1/2, 1/2) when s = 0; E5's posterior at eps = 0), so every view weighs the
     same; ties to formwork, counted.
  3. Outcomes per variant, rule and model: the single-view (crop-level) not-concrete share; per fusion rule the
     column-level not-concrete share (the share of the 50 columns whose decision is not concrete) and the paired
     difference column-level minus single-view, with intervals and the shares of draws <= 0 and >= 0; the decisions
     summed over seeds; the ties.
  4. Descriptive aids, not registered: (a) the majority vote's column-level share with every tie counted as not
     concrete (rule 2 is the favourable end); (b) the share of columns whose crop answers are unanimous; (c) an
     independence benchmark: the majority vote's column-level share expected if every crop answer were an independent
     draw from the run's pooled crop answer distribution (exact enumeration over each column's crop count); (d) the
     distinct frames and distinct crop images per column (label- and prediction-free; the tours often choose the same
     view, D16).

E5, a soft phase prior (D58; descriptive)
  1. p'(c) is proportional to p(c) pi(c), with pi(starter_bars) = eps and pi(formwork) = pi(concrete) = (1 - eps) / 2,
     for eps in {1/3, 1/10, 3/100, 1/100, 1/1000, 0}. The decision is the argmax of p', the lowest index on a tie,
     decided in exact rational arithmetic on the frozen probability values (p(c) w(c) is compared, with
     w = (2 eps, 1 - eps, 1 - eps), proportional to pi). At eps = 0 starter_bars has prior 0 and is never chosen: the
     decision is the argmax of (p_formwork, p_concrete), ties to formwork, exactly the restricted rule.
  2. Checks before any outcome (the run refuses otherwise): for every scored Kat_1 crop and head run, eps = 1/3
     reproduces the frozen pred of preds/<variant>, eps = 0 the pred of preds_restricted/<variant>, the renormalised
     posterior's argmax (ties to formwork) equals that pred too, and the two files carry equal probabilities; the
     restricted set holds the VLM's answers unchanged.
  3. Outcomes per arm and eps: the not-concrete share (seed mean, interval), the answers summed over seeds and the
     paired difference to eps = 1/3 (the registered decision). The VLM has no probabilities and is skipped.
  4. Descriptive aid, not registered: for every registered starter_bars answer, eps* = m / (2 p_starter_bars + m),
     m = max(p_formwork, p_concrete), the smallest prior weight at which the answer stays starter_bars (a crop is
     answered starter_bars at prior eps > 0 iff eps >= eps*); its quantiles per arm, pooled over seeds.

E7, an observational check of the context hypothesis (D60; rule E7-a)
  1. Per Kat_1 crop: the width share = the element box's width in crop pixels (box_crop x1 - x0 of the context
     experiment's boxes file: croprule's item box of the P0 rule; a noise crop's box follows its noisy pose, D51, D62)
     divided by the crop width (576). The boxes are pinned to the frozen context experiment: the file's record
     (<boxes>.json, which context_ablation.py's boxes step writes next to it) must exist and name set 'real', the
     variant, the CSV's sha256 and the script_sha256 that work/out/cmp728/freeze/ctx_ablation_code.sha256 records for
     scripts/cmp728/context_ablation.py; the run refuses while that freeze record does not exist. The file must hold
     exactly the variant's scored Kat_1 crops, each with the manifest's window, sha256, tour and column, a 3:4 window,
     a box_crop equal to box_frame mapped through the window (1e-6 px) and lying inside the crop horizontally; else
     the run refuses. run-all stamps the boxes and their records, and the analysis refuses bytes that differ from the
     stamps. The element type is the letter of the sheet_k13 key after the floor code in column_id: 'S' column
     (is_wall 0) or 'C' wall (is_wall 1). S9021@42, the one S key with a wall-shaped footprint (0.25 x 1.85 m),
     therefore counts as a column.
  2. Model, per arm (the registered heads' unrestricted answers): logit P(starter_bars) = b0 + b1 width_share +
     b2 is_wall, maximum likelihood, pooled over the three seeds (a crop is a binomial observation of its 3 seed
     answers), fitted with numpy by Newton-Raphson with step halving (stop when no step component exceeds
     1e-10 (1 + max |b|); at most 200 iterations). A fit whose linear predictor exceeds 40 in absolute value is
     'separated' (the maximum-likelihood estimate does not exist); a sample without variation in the answers or with
     a rank-deficient design is not estimable.
  3. Intervals: the column-clustered bootstrap on the common draws. Draw i refits the model with every crop weighted
     by the number of times its column is drawn (the same estimate as fitting the resampled data), started from the
     full-sample estimate. The converged-draws interval leaves out the draws whose fit does not converge (separated,
     not converged, no variation, rank deficient), and they are counted.
  4. E7-a holds for an arm iff b1 < 0 and the conservative upper end is below 0: the 97.5th percentile of b1 over all
     B draws (score.percentile_interval's rule, numpy's linear interpolation) with every draw without a converged fit
     set to +infinity. The converged-draws interval and the number of excluded draws are reported next to it. A
     full-sample fit that does not converge is 'not evaluable'. E7-a is the rule for plain and clutter on the noise
     variant, whose boxes follow the noisy pose (D51, D62); appearance and the zero variant (the sensitivity reading
     and the clean geometric check) are reported with the same reading. Also reported: the odds ratio per +0.1 of
     width share, the type coefficient, and (descriptive) the width share by type, the starter_bars share by type and
     the correlation of width share with the type.
  5. Not registered, descriptive: the same fit, intervals and reading with a geometric type, is_wall = 1 iff the
     element's sheet footprint (site_geom.elements(), the frozen sheet_k13.json) has long side / short side >= 4 (the
     sides of its minimum-area bounding rectangle).

Checks and inputs
  Before any computation the frozen inputs are re-hashed against their records: score.py, site_geom.py, croprule.py
  and sheet_k13.json (step1_code), crops_manifest.csv (step4_real), tours_score.json (D27), the user's labels
  (user_labels_kat1), preds/<variant>/ (step5_preds), preds_restricted/<variant>/ (after_fact_kat1), the registered
  Kat_1 summary analysis/final_kat1_summary.json (FINAL_SUMMARY_SHA256 below) and scripts/cmp728/context_ablation.py
  (freeze/ctx_ablation_code.sha256); the bytes every reader parses are hashed again and must match. The boxes are
  pinned through their record (E7 rule 1); their sha256 and their record's go into the result.
  Anchor to the registered results: E4's single-view shares must equal analysis/final_kat1_summary.json (D45) for
  every variant, decision set and model (share and per-seed shares exactly, answers summed over seeds exactly, the
  interval within 1e-9 on the same draws); the run refuses otherwise. The registered run refuses an absent or changed
  summary; only a run on other paths (tests) may record an absent summary as not checked.
Outputs
  work/out/cmp728/analysis/posthoc_kat1.json and .md (written once: identical bytes are kept, other bytes refused; no
  time stamp inside) and work/out/cmp728/logs/posthoc_kat1.stamps (run-all). Aggregates only: no per-column or
  per-crop table and no column id.

CLI (CPU only; nothing here uses a GPU)
  python -B scripts/cmp728/posthoc_kat1.py preflight [--boxes TEMPLATE]
      re-hashes the frozen inputs (with the summary anchor and context_ablation.py against its freeze record) and
      checks the boxes files and their records against the manifest; reads no prediction
  python -B scripts/cmp728/posthoc_kat1.py run-all --confirm-sha256 HEX [--boxes TEMPLATE]
      refuses unless HEX is this file's sha256; then the frozen-input check, E4, E5 and E7 on both variants, the
      outputs and the stamps
  TEMPLATE is the boxes CSV path with '{variant}' (default work/out/cmp728/ctx_ablation/boxes/real_{variant}.csv,
  the path that context_ablation.py's boxes step writes); a relative path is read from the project root.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import croprule  # noqa: E402  (frozen; imported read-only, importing reads nothing)
import score as S  # noqa: E402  (the frozen scorer, imported read-only; importing reads nothing)
import site_geom  # noqa: E402  (frozen; imported read-only, importing reads nothing)

SCRIPT = os.path.abspath(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
P = os.path.join(ROOT, "work", "out", "cmp728")
FREEZE = os.path.join(P, "freeze")
MANIFEST = os.path.join(P, "real", "crops_manifest.csv")
TOURS = os.path.join(P, "real", "tours_score.json")
TOURS_SHA256 = "34ef45d3d1556d01305d3c598e642ab090fb20aecc4504c33e11ab1c5c19aabe"      # protocol D27
USER_LABELS = os.path.join(P, "labels", "user_kat1", "user_labels_pass1.json")
PREDS = os.path.join(P, "preds")
PREDS_RESTRICTED = os.path.join(P, "preds_restricted")
BOXES = os.path.join(P, "ctx_ablation", "boxes", "real_{variant}.csv")
FINAL_SUMMARY = os.path.join(P, "analysis", "final_kat1_summary.json")
FINAL_SUMMARY_SHA256 = "33778d175f383218f55ccf41e9b33eaec7359338129de96b6fef1cac72c5ec41"  # the D45 anchor, pinned
CTX_SCRIPT = "scripts/cmp728/context_ablation.py"
CTX_RECORD = os.path.join(FREEZE, "ctx_ablation_code.sha256")     # written at the context experiment's code freeze
SHEET = os.path.join(ROOT, croprule.SHEET)            # sheet_k13.json (frozen, step1_code): the element footprints
OUT_JSON = os.path.join(P, "analysis", "posthoc_kat1.json")
STAMPS = os.path.join(P, "logs", "posthoc_kat1.stamps")

CLASSES = tuple(S.CLASSES)
if CLASSES != ("starter_bars", "formwork", "concrete"):
    raise SystemExit("refused: score.CLASSES is not the contract order")
SB, FW, CO = 0, 1, 2
NO_PRED = S.NO_PRED                                   # 3: a missing or invalid answer, a vote for 'no state'
OPTIONS = CLASSES + ("no_state",)
ARMS = ("plain", "appearance", "clutter")
SEEDS = (0, 1, 2)
VLM = S.VLM
MODELS = ARMS + (VLM,)
MODEL_SEEDS = {**{a: SEEDS for a in ARMS}, VLM: (0,)}
VARIANTS = ("noise", "zero")
PRIMARY = "noise"
FLOOR = "Kat_1"
FLOOR_CODE = site_geom.FLOORS[FLOOR]["code"]          # '1d'
RULES = ("registered", "restricted")
FUSIONS = ("majority", "mean_prob", "most_confident")                         # D57, both decision rules
EXTRA_FUSIONS = ("mean_prob_renormalised", "most_confident_renormalised")     # restricted rule only; not registered
EXTRA_STATUS = ("not registered, descriptive: the rule on the posterior renormalised over formwork and concrete, so "
                "every view weighs the same")
ONE_THIRD = Fraction(1, 3)
EPS_GRID = (ONE_THIRD, Fraction(1, 10), Fraction(3, 100), Fraction(1, 100), Fraction(1, 1000), Fraction(0))
E7_RULE_ARMS = ("plain", "clutter")
COEFS = ("intercept", "width_share", "is_wall")
ETA_SEPARATION = 40.0
NEWTON_TOL = 1e-10
NEWTON_MAX_ITER = 200
INTERVAL_HI = float(S.INTERVAL[1])                    # 97.5: the upper end of score.percentile_interval
WALL_RATIO = 4.0                                      # E7 rule 5 (not registered): long / short >= 4 means wall
WALL_RATIO_GUARD = 1e-6
PROB_FIELDS = ("p_starter_bars", "p_formwork", "p_concrete")
PROB_SUM_TOL = 1e-4
OUT_W, OUT_H = (int(v) for v in croprule.OUT_WH)      # 576 x 768
BOX_TOL_PX = 1e-6
BOX_REQUIRED = ("id", "set", "variant_or_arm", "window", "box_frame", "box_crop", "orig_sha256", "floor", "tour",
                "column_id")
MAX_ENUM_CROPS = 8
FREEZE_FILES = {"code": "step1_code.sha256", "real": "step4_real.sha256", "labels": "user_labels_kat1.sha256",
                "preds": "step5_preds.sha256", "restricted": "after_fact_kat1.sha256"}
CODE_FILES = ("scripts/cmp728/score.py", "scripts/cmp728/site_geom.py", "scripts/cmp728/croprule.py",
              "work/out/q7/k2acc/register/sheet_k13.json")


# ------------------------------------------------------------------------------------------------ small helpers
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: str) -> str:
    """Project-relative path with forward slashes (absolute when outside the project)."""
    p = os.path.abspath(path)
    try:
        r = os.path.relpath(p, ROOT)
    except ValueError:
        return p.replace("\\", "/")
    return p.replace("\\", "/") if r.startswith("..") else r.replace("\\", "/")


def _norm(path: str) -> str:
    p = path if os.path.isabs(path) else os.path.join(ROOT, path)
    return os.path.normcase(os.path.normpath(os.path.abspath(p)))


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %z")


def frac_text(f: Fraction) -> str:
    return "%d/%d" % (f.numerator, f.denominator)


def eps_key(eps: Fraction) -> str:
    """The E5 key of a prior weight: '1/3', '1/10', ..., '0'."""
    return "0" if eps == 0 else frac_text(eps)


def boxes_record_path(csv_path: str) -> str:
    """The record that context_ablation.py's boxes step writes next to a boxes CSV (<name>.json)."""
    return os.path.splitext(csv_path)[0] + ".json"


@dataclass(frozen=True)
class Paths:
    """Every input and output location (the defaults are the registered ones; tests pass a sandbox)."""
    manifest: str = MANIFEST
    tours: str = TOURS
    labels: str = USER_LABELS
    preds: str = PREDS
    preds_restricted: str = PREDS_RESTRICTED
    boxes: str = BOXES                                # template with '{variant}'
    boxes_record: str = CTX_RECORD                    # the freeze record that pins context_ablation.py (E7 rule 1)
    final_summary: str = FINAL_SUMMARY                # the registered Kat_1 summary (D45), the anchor of E4
    out_json: str = OUT_JSON
    stamps: str = STAMPS
    n_columns: int = 50
    n_crops: int = 150

    @property
    def out_md(self) -> str:
        return os.path.splitext(self.out_json)[0] + ".md"

    def boxes_for(self, variant: str) -> str:
        if "{variant}" not in self.boxes:
            raise SystemExit("refused: the boxes path must be a template with '{variant}', got %r" % self.boxes)
        return self.boxes.replace("{variant}", variant)


# ------------------------------------------------------------------------------------------------ freeze records
def read_record(path: str) -> dict[str, str]:
    """{project-relative path: sha256} of a freeze record ('<sha> *<path>' lines; '#' lines are comments)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            sha, _, p = line.partition(" ")
            out[p.strip().lstrip("*").replace("\\", "/").removeprefix("./")] = sha.lower()
    return out


def freeze_record(name: str) -> dict[str, str]:
    """{project-relative path: sha256} of one freeze/<file>.sha256."""
    return read_record(os.path.join(FREEZE, FREEZE_FILES[name]))


def boxes_code_sha256(record: str = CTX_RECORD) -> str:
    """The sha256 that the freeze record of the context experiment's code gives scripts/cmp728/context_ablation.py:
    E7's boxes must have been written by that version (E7 rule 1). SystemExit while the record does not exist."""
    if not os.path.isfile(record):
        raise SystemExit("refused: E7's element boxes are pinned to the frozen context-experiment code, but its freeze "
                         "record %s does not exist yet (it is written at that code freeze). After the freeze, "
                         "regenerate the boxes with the frozen code ('python -B %s boxes --set real --variant noise', "
                         "then '--variant zero'); nothing was computed" % (rel(record), CTX_SCRIPT))
    sha = read_record(record).get(CTX_SCRIPT)
    if sha is None or not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise SystemExit("refused: %s does not record a sha256 for %s" % (rel(record), CTX_SCRIPT))
    return sha


def pred_files(folder: str, variant: str) -> list[tuple[str, int, str]]:
    """(model, seed, path) of every prediction file the studies read in one variant folder."""
    return [(m, s, os.path.join(folder, variant, "%s_seed%d.csv" % (m, s))) for m in MODELS for s in MODEL_SEEDS[m]]


def frozen_inputs(boxes_code: bool = True) -> dict[str, str]:
    """{project-relative path: registered sha256} of every frozen input (the registered paths). With boxes_code,
    scripts/cmp728/context_ablation.py against freeze/ctx_ablation_code.sha256 (E7; SystemExit while that record does
    not exist)."""
    records = {name: freeze_record(name) for name in FREEZE_FILES}
    want: dict[str, str] = {}

    def take(record: str, path: str) -> None:
        key = rel(path) if os.path.isabs(path) else path
        if key not in records[record]:
            raise SystemExit("refused: %s does not record %s" % (FREEZE_FILES[record], key))
        want[key] = records[record][key]

    for p in CODE_FILES:
        take("code", p)
    take("real", MANIFEST)
    take("labels", USER_LABELS)
    want[rel(TOURS)] = TOURS_SHA256
    want[rel(FINAL_SUMMARY)] = FINAL_SUMMARY_SHA256
    for v in VARIANTS:
        for _, _, path in pred_files(PREDS, v):
            take("preds", path)
        for _, _, path in pred_files(PREDS_RESTRICTED, v):
            take("restricted", path)
    if boxes_code:
        want[CTX_SCRIPT] = boxes_code_sha256(CTX_RECORD)
    return want


def check_frozen(boxes_code: bool = True) -> dict[str, str]:
    """Re-hash every frozen input against its record; SystemExit on any difference."""
    want = frozen_inputs(boxes_code)
    bad = [p for p, h in sorted(want.items())
           if not os.path.isfile(os.path.join(ROOT, p)) or sha256_file(os.path.join(ROOT, p)) != h]
    if bad:
        raise SystemExit("refused: frozen inputs changed or missing: %s" % bad)
    return want


def check_log(log: list, frozen: dict[str, str] | None) -> list[dict]:
    """The inputs read ({path, sha256}, sorted). A file read twice must carry one hash; with `frozen`, every frozen file
    that was parsed must carry its registered hash."""
    seen: dict[str, tuple[str, str]] = {}
    for rec in log:
        key = _norm(rec["path"])
        if key in seen and seen[key][1] != rec["sha256"]:
            raise SystemExit("refused: %s changed while it was being read" % rec["path"])
        seen.setdefault(key, (rec["path"], rec["sha256"]))
    if frozen is not None:
        want = {_norm(p): h for p, h in frozen.items()}
        bad = [path for key, (path, sha) in seen.items() if key in want and want[key] != sha]
        if bad:
            raise SystemExit("refused: the parsed bytes of %s differ from their freeze records" % bad)
    return [{"path": path, "sha256": sha} for path, sha in sorted(seen.values())]


# ------------------------------------------------------------------------------------------------ reading inputs
@dataclass
class Run:
    model: str
    seed: int
    path: str
    sha256: str
    pred: dict                                        # crop id -> pred as written (scored Kat_1 crops only)
    prob: dict | None                                 # crop id -> (p_starter_bars, p_formwork, p_concrete); heads


@dataclass
class VariantData:
    variant: str
    columns: list                                     # [(floor, column_id)] sorted: the bootstrap's unit order
    column_crops: dict                                # column -> [crop ids] in manifest order
    crop_column: dict                                 # crop id -> column
    rows: dict                                        # crop id -> manifest row (stripped strings)
    registered: dict                                  # (model, seed) -> Run of preds/<variant>
    restricted: dict                                  # (model, seed) -> Run of preds_restricted/<variant>
    is_wall: dict                                     # crop id -> 0 (S key) or 1 (C key): the registered type
    is_wall_geom: dict                                # crop id -> 0 or 1 by footprint (E7 rule 5, not registered)
    width_share: dict | None                          # crop id -> element box width / crop width (E7)
    boxes_info: dict | None
    excluded_by_status: dict


def element_key(column_id: str) -> str:
    """The sheet_k13 key of a Kat_1 column id ('<floor code>_<key>')."""
    prefix = FLOOR_CODE + "_"
    if not column_id.startswith(prefix):
        raise SystemExit("refused: column id %r does not start with %r" % (column_id, prefix))
    return column_id[len(prefix):]


def element_type(column_id: str) -> str:
    """'S' (column) or 'C' (wall): the first letter of the sheet_k13 key after the floor code (E7 rule 1)."""
    kind = element_key(column_id)[:1]
    if kind not in ("S", "C"):
        raise SystemExit("refused: column id %r is neither an S column nor a C wall" % column_id)
    return kind


def footprint_ratio(corners) -> float:
    """Long side / short side of the minimum-area bounding rectangle of a footprint polygon (E7 rule 5): for a
    rectangular footprint these are its own sides, whatever the corner order."""
    c = np.asarray(corners, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 2 or c.shape[0] < 3 or not np.all(np.isfinite(c)):
        raise ValueError("a footprint needs at least three finite (x, y) corners")
    best = None
    for i in range(c.shape[0]):
        d = c[(i + 1) % c.shape[0]] - c[i]
        length = math.hypot(float(d[0]), float(d[1]))
        if length <= 0:
            continue
        u = d / length
        a, b = c @ u, c @ np.array([-u[1], u[0]])
        ea, eb = float(a.max() - a.min()), float(b.max() - b.min())
        if best is None or ea * eb < best[0]:
            best = (ea * eb, ea, eb)
    if best is None or min(best[1], best[2]) <= 0:
        raise ValueError("a degenerate footprint")
    return max(best[1], best[2]) / min(best[1], best[2])


def geometric_types(column_ids, log: list) -> dict:
    """{column id: 'S' or 'C'} by footprint (E7 rule 5, not registered): 'C' (wall) iff long / short >= WALL_RATIO.
    The footprints come from site_geom.elements() (croprule's reader of the frozen sheet_k13.json, the reader that
    score.py's column list uses); the sheet's bytes are logged."""
    data = Path(SHEET).read_bytes()
    log.append({"role": "element_footprints", "path": rel(SHEET), "sha256": sha256_bytes(data), "bytes": len(data)})
    elements = site_geom.elements()
    if sha256_file(SHEET) != sha256_bytes(data):
        raise SystemExit("refused: %s changed while it was being read" % rel(SHEET))
    out = {}
    for cid in column_ids:
        key = element_key(cid)
        if key not in elements:
            raise SystemExit("refused: column id %r is not a sheet_k13 element" % cid)
        r = footprint_ratio(elements[key]["corners"])
        if abs(r - WALL_RATIO) < WALL_RATIO_GUARD:
            raise SystemExit("refused: a footprint ratio lies within %g of %g, too close to call" % (WALL_RATIO_GUARD,
                                                                                                   WALL_RATIO))
        out[cid] = "C" if r >= WALL_RATIO else "S"
    return out


def kat1_columns(paths: Paths, variant: str, log: list) -> tuple[list, dict, dict]:
    """(columns sorted by (floor, column_id), {column: crop ids}, excluded crops by status) of the scored Kat_1 crops of
    a variant, built with score.py's own readers; every column must be labelled concrete by the user."""
    floors = [FLOOR]
    expected = S.expected_columns(floors, log)
    all_crops, _ = S.read_manifest(Path(paths.manifest), "manifest", log)
    vcrops = S.select_variant(all_crops, variant)
    labels = S.read_labels(Path(paths.labels), 1, log)
    if labels.labeler != "user" or labels.development_only:
        raise SystemExit("refused: the labels must be the user's course labels (labeler 'user')")
    table = S.check_tours(S.read_tours(Path(paths.tours), log), floors, expected)
    crops, excluded = S.split_by_status(vcrops, table, floors, expected)
    ev = S.evaluate(crops, labels.by_column, {}, floors, b=1, seed=S.BOOT_SEED,
                    known_ids={c.crop_id for c in vcrops})
    cols = list(ev.columns)
    colcrops = {c: list(ev.column_crops[c]) for c in cols}
    n_crops = sum(len(v) for v in colcrops.values())
    if len(cols) != paths.n_columns or n_crops != paths.n_crops:
        raise SystemExit("refused: %d scored columns and %d crops on %s (%s), expected %d and %d"
                         % (len(cols), n_crops, FLOOR, variant, paths.n_columns, paths.n_crops))
    if cols != sorted(cols) or any(c[0] != FLOOR for c in cols):
        raise SystemExit("refused: the scored columns are not the sorted %s columns" % FLOOR)
    if any(labels.by_column[c] != "concrete" for c in cols):
        raise SystemExit("refused: these studies assume every scored %s column is labelled concrete" % FLOOR)
    return cols, colcrops, excluded


def manifest_rows(path: str, ids: set, log: list) -> dict:
    """{crop id: row} of the given crops; the CSV reader parses every row, and the other rows are not kept."""
    data = Path(path).read_bytes()
    log.append({"role": "manifest_rows", "path": rel(path), "sha256": sha256_bytes(data), "bytes": len(data)})
    rows = {}
    for r in csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")):
        cid = (r.get("crop_id") or "").strip()
        if cid in ids:
            rows[cid] = {k.strip(): (v or "").strip() for k, v in r.items() if k is not None}
    if set(rows) != set(ids):
        raise SystemExit("refused: the manifest lacks %d scored crops" % len(set(ids) - set(rows)))
    return rows


def read_run(path: str, model: str, seed: int, keep: set, with_probs: bool, log: list) -> Run:
    """One prediction CSV, reduced to the crops in `keep`; rows of any other crop are skipped without reading their
    values."""
    if not os.path.isfile(path):
        raise SystemExit("refused: %s is missing" % rel(path))
    data = Path(path).read_bytes()
    sha = sha256_bytes(data)
    log.append({"role": "predictions", "path": rel(path), "sha256": sha, "bytes": len(data)})
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    header = [h.strip() for h in (reader.fieldnames or [])]
    need = ["crop_id", "model", "seed", "pred"] + (list(PROB_FIELDS) if with_probs else [])
    missing = [c for c in need if c not in header]
    if missing or len(set(header)) != len(header):
        raise SystemExit("refused: %s: missing columns %s or a repeated column" % (rel(path), missing))
    reader.fieldnames = header
    pred: dict[str, str] = {}
    prob: dict[str, tuple] = {}
    for row in reader:
        cid = (row.get("crop_id") or "").strip()
        if cid not in keep:
            continue                                  # another floor or variant: its values are never read
        if cid in pred:
            raise SystemExit("refused: %s: crop %s appears twice" % (rel(path), cid))
        if (row.get("model") or "").strip() != model or (row.get("seed") or "").strip() != str(seed):
            raise SystemExit("refused: %s: model/seed of crop %s differ from %s seed %d" % (rel(path), cid, model,
                                                                                          seed))
        pred[cid] = (row.get("pred") or "").strip()
        if with_probs:
            try:
                p = tuple(float(row[f]) for f in PROB_FIELDS)
            except (TypeError, ValueError):
                raise SystemExit("refused: %s: crop %s has a non-numeric probability" % (rel(path), cid)) from None
            if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in p) or abs(sum(p) - 1.0) > PROB_SUM_TOL:
                raise SystemExit("refused: %s: the probabilities of crop %s are not a distribution" % (rel(path), cid))
            if S.pred_index(pred[cid]) == NO_PRED:
                raise SystemExit("refused: %s: a head's answer must be a class (crop %s)" % (rel(path), cid))
            prob[cid] = p
    absent = sorted(set(keep) - set(pred))
    if absent:
        raise SystemExit("refused: %s lacks %d scored crops (e.g. %s)" % (rel(path), len(absent), absent[0]))
    return Run(model, seed, rel(path), sha, pred, prob if with_probs else None)


def _ints(text: str, n: int, what: str) -> list[int]:
    parts = text.split()
    if len(parts) != n:
        raise SystemExit("refused: %s must hold %d numbers, got %r" % (what, n, text))
    return [int(v) for v in parts]


def _floats(text: str, n: int, what: str) -> list[float]:
    parts = text.split()
    if len(parts) != n:
        raise SystemExit("refused: %s must hold %d numbers, got %r" % (what, n, text))
    vals = [float(v) for v in parts]
    if not all(math.isfinite(v) for v in vals):
        raise SystemExit("refused: %s holds a non-finite number" % what)
    return vals


CARRY_TEXT = ("offset", "note", "definition")


def _carry(obj: dict) -> dict:
    """The aggregates of a carried record: numbers (a non-finite one becomes None), booleans, nested objects and the
    short texts named in CARRY_TEXT; lists (per-crop data) and any text naming a column id are dropped."""
    out = {}
    for k, v in obj.items():
        k = str(k)
        if re.search(r"[12]d_", k):
            continue                                  # a key naming a column or crop id: per-element data
        if isinstance(v, dict):
            out[k] = _carry(v)
        elif v is None or isinstance(v, bool):
            out[k] = v
        elif isinstance(v, (int, float)):
            out[k] = v if math.isfinite(v) else None
        elif isinstance(v, str) and k in CARRY_TEXT and not re.search(r"[12]d_", v):
            out[k] = v
    return out


def box_widths(data: bytes, path: str, variant: str, rows: dict) -> dict:
    """{crop id: width share} of the bytes of a boxes CSV, after the geometry checks of E7 rule 1 against the manifest
    rows of the variant's scored crops (SystemExit on any difference)."""
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    header = [h.strip() for h in (reader.fieldnames or [])]
    missing = [c for c in BOX_REQUIRED if c not in header]
    if missing or len(set(header)) != len(header):
        raise SystemExit("refused: %s: missing columns %s or a repeated column" % (rel(path), missing))
    reader.fieldnames = header
    width: dict[str, float] = {}
    for i, raw in enumerate(reader, start=1):
        r = {k: (v or "").strip() for k, v in raw.items() if k is not None}
        cid = r["id"]
        where = "%s: data row %d" % (rel(path), i)
        if cid not in rows:
            raise SystemExit("refused: %s (%s) is not a scored %s crop of the %s variant" % (where, cid, FLOOR,
                                                                                           variant))
        if cid in width:
            raise SystemExit("refused: %s: crop %s appears twice" % (where, cid))
        m = rows[cid]
        same = (r["set"], r["variant_or_arm"], r["floor"], r["tour"], r["column_id"], r["orig_sha256"].lower()) == \
            ("real", variant, m["floor"], m["tour"], m["column_id"], m["sha256"].lower())
        if not same:
            raise SystemExit("refused: %s: set, variant, floor, tour, column or crop sha256 differ from the manifest"
                             % where)
        win = _ints(r["window"], 4, where + " window")
        if win != [int(m[k]) for k in ("x0", "y0", "x1", "y1")]:
            raise SystemExit("refused: %s: the window differs from the manifest's" % where)
        if win[2] <= win[0] or win[3] <= win[1] or (win[2] - win[0]) * OUT_H != (win[3] - win[1]) * OUT_W:
            raise SystemExit("refused: %s: the window is not %d:%d" % (where, OUT_W, OUT_H))
        bf = _floats(r["box_frame"], 4, where + " box_frame")
        bc = _floats(r["box_crop"], 4, where + " box_crop")
        sx, sy = OUT_W / float(win[2] - win[0]), OUT_H / float(win[3] - win[1])
        mapped = [(bf[0] - win[0]) * sx, (bf[1] - win[1]) * sy, (bf[2] - win[0]) * sx, (bf[3] - win[1]) * sy]
        if max(abs(a - b) for a, b in zip(mapped, bc)) > BOX_TOL_PX:
            raise SystemExit("refused: %s: box_crop is not box_frame mapped through the window" % where)
        if bc[0] < -BOX_TOL_PX or bc[2] > OUT_W + BOX_TOL_PX or not bc[2] > bc[0]:
            raise SystemExit("refused: %s: the box does not lie inside the crop horizontally" % where)
        width[cid] = (bc[2] - bc[0]) / OUT_W
    if set(width) != set(rows):
        raise SystemExit("refused: %s lacks %d scored crops" % (rel(path), len(set(rows) - set(width))))
    return width


def read_boxes(path: str, variant: str, rows: dict, log: list, script_sha256: str,
               expect: tuple | None = None) -> tuple[dict, dict]:
    """({crop id: width share}, provenance) from the context experiment's boxes file of one variant (E7 rule 1). Its
    record (boxes_record_path) must exist and name set 'real', this variant, the CSV's sha256 and `script_sha256`,
    the frozen context_ablation.py; `expect` = (CSV sha256, record sha256) as run-all stamped them, which the bytes
    read must equal. SystemExit otherwise."""
    if not os.path.isfile(path):
        raise SystemExit("refused: E7 needs the element boxes %s, which are missing; they are written by "
                         "'python -B %s boxes --set real --variant %s' (the frozen version; another location can be "
                         "given with --boxes)" % (rel(path), CTX_SCRIPT, variant))
    data = Path(path).read_bytes()
    sha = sha256_bytes(data)
    log.append({"role": "boxes:%s" % variant, "path": rel(path), "sha256": sha, "bytes": len(data)})
    side = boxes_record_path(path)
    if not os.path.isfile(side):
        raise SystemExit("refused: %s has no record %s; E7 needs the record that context_ablation.py's boxes step "
                         "writes next to the boxes" % (rel(path), rel(side)))
    side_data = Path(side).read_bytes()
    side_sha = sha256_bytes(side_data)
    log.append({"role": "boxes_record:%s" % variant, "path": rel(side), "sha256": side_sha, "bytes": len(side_data)})
    if expect is not None and (sha, side_sha) != tuple(expect):
        raise SystemExit("refused: the %s boxes %s or their record differ from the bytes that run-all stamped"
                         % (variant, rel(path)))
    try:
        doc = json.loads(side_data.decode("utf-8"))
    except ValueError:
        raise SystemExit("refused: %s is not a JSON record" % rel(side)) from None
    if not isinstance(doc, dict) or doc.get("set") != "real" or doc.get("key") != variant:
        raise SystemExit("refused: %s does not describe set 'real', key %r" % (rel(side), variant))
    if doc.get("csv_sha256") != sha:
        raise SystemExit("refused: %s does not match its own record %s" % (rel(path), rel(side)))
    if doc.get("script_sha256") != script_sha256:
        raise SystemExit("refused: %s names context_ablation.py sha256 %r, not the frozen %s; regenerate the boxes "
                         "with the frozen code ('python -B %s boxes --set real --variant %s')"
                         % (rel(side), doc.get("script_sha256"), script_sha256, CTX_SCRIPT, variant))
    width = box_widths(data, path, variant, rows)
    summary = doc.get("summary")
    offset = summary.get("true_box_offset") if isinstance(summary, dict) else None
    info = {"path": rel(path), "sha256": sha, "n_rows": len(width), "record": rel(side), "record_sha256": side_sha,
            "written_by": {"script": doc.get("script"), "script_sha256": doc.get("script_sha256")},
            "script_sha256_equals_frozen": True,
            "box_offset": _carry(offset) if isinstance(offset, dict) else None}
    return width, info


def load_variant(paths: Paths, variant: str, log: list, need_boxes: bool = True, script_sha256: str | None = None,
                 expect_boxes: dict | None = None) -> VariantData:
    """Everything the studies need for one variant (Kat_1 only). script_sha256: the frozen context_ablation.py
    (default: from paths.boxes_record); expect_boxes: {variant: (CSV sha256, record sha256)} stamped by run-all."""
    cols, colcrops, excluded = kat1_columns(paths, variant, log)
    crop_column = {cid: c for c in cols for cid in colcrops[c]}
    ids = set(crop_column)
    rows = manifest_rows(paths.manifest, ids, log)
    for cid, c in crop_column.items():
        if (rows[cid]["floor"], rows[cid]["column_id"], rows[cid]["variant"]) != (c[0], c[1], variant):
            raise SystemExit("refused: manifest row %s disagrees with the scorer's column" % cid)
    registered, restricted = {}, {}
    for model, seed, path in pred_files(paths.preds, variant):
        registered[(model, seed)] = read_run(path, model, seed, ids, model in ARMS, log)
    for model, seed, path in pred_files(paths.preds_restricted, variant):
        restricted[(model, seed)] = read_run(path, model, seed, ids, model in ARMS, log)
    is_wall = {cid: int(element_type(rows[cid]["column_id"]) == "C") for cid in ids}
    geo = geometric_types(sorted({c[1] for c in cols}), log)
    is_wall_geom = {cid: int(geo[crop_column[cid][1]] == "C") for cid in ids}
    width, info = None, None
    if need_boxes:
        if script_sha256 is None:
            script_sha256 = boxes_code_sha256(paths.boxes_record)
        expect = None
        if expect_boxes is not None:
            if variant not in expect_boxes:
                raise SystemExit("refused: run-all stamped no boxes for the %s variant" % variant)
            expect = expect_boxes[variant]
        width, info = read_boxes(paths.boxes_for(variant), variant, rows, log, script_sha256, expect)
    return VariantData(variant, cols, colcrops, crop_column, rows, registered, restricted, is_wall, is_wall_geom,
                       width, info, excluded)


# ------------------------------------------------------------------------------------------------ bootstrap
def bootstrap_weights(n_columns: int, b: int = S.BOOT_B, seed: int = S.BOOT_SEED) -> np.ndarray:
    """(b, n) times each column is drawn, from score.bootstrap_column_draws."""
    W = np.empty((b, n_columns), dtype=np.float64)
    for i, idx in enumerate(S.bootstrap_column_draws(n_columns, b, seed)):
        W[i] = np.bincount(idx, minlength=n_columns)
    return W


def seed_share(nums: list, dens: list, W: np.ndarray) -> dict:
    """Seed mean of the runs' shares sum(num) / sum(den) (per-column integer counts): the exact point, the exact
    per-run values and the (B,) draws (mean over runs of (W @ num) / (W @ den))."""
    per = [Fraction(int(np.sum(n)), int(np.sum(d))) for n, d in zip(nums, dens)]
    point = sum(per, Fraction(0)) / len(per)
    draws = np.mean(np.vstack([(W @ np.asarray(n, np.float64)) / (W @ np.asarray(d, np.float64))
                               for n, d in zip(nums, dens)]), axis=0)
    return {"point": point, "per_run": per, "draws": draws}


def paired(a: dict, b: dict) -> dict:
    """a - b on the same draws."""
    d = a["draws"] - b["draws"]
    d = np.where(np.abs(d) < S.SNAP, 0.0, d)
    return {"point": a["point"] - b["point"], "ci95": S.percentile_interval(d),
            "share_draws_le_0": float(np.mean(d <= 0)), "share_draws_ge_0": float(np.mean(d >= 0))}


def share_out(sh: dict, seeds) -> dict:
    return {"share": float(sh["point"]), "exact": frac_text(sh["point"]), "ci95": S.percentile_interval(sh["draws"]),
            "per_seed": {str(s): float(v) for s, v in zip(seeds, sh["per_run"])}}


def diff_out(d: dict) -> dict:
    return {"difference": float(d["point"]), "exact": frac_text(d["point"]), "ci95": [float(v) for v in d["ci95"]],
            "share_draws_le_0": d["share_draws_le_0"], "share_draws_ge_0": d["share_draws_ge_0"]}


# ------------------------------------------------------------------------------------------------ E4 core
def majority(answers) -> tuple[int, bool]:
    """(decision, tie) of a column's crop answers (class indices; NO_PRED = 'no state'): E4 rule 2."""
    answers = [int(a) for a in answers]
    if not answers:
        raise ValueError("a column needs at least one crop answer")
    if any(a < 0 or a > NO_PRED for a in answers):
        raise ValueError("answers must be class indices 0..2 or NO_PRED")
    counts = Counter(answers)
    top = max(counts.values())
    tied = sorted(a for a, c in counts.items() if c == top)
    if len(tied) == 1:
        return tied[0], False
    return (CO if CO in tied else tied[0]), True


def exact_probs(p) -> tuple:
    """The exact rational values of a probability vector (floats are converted exactly)."""
    return tuple(v if isinstance(v, Fraction) else Fraction(float(v)) for v in p)


def renormalised(p) -> tuple:
    """E5's posterior at eps = 0, exactly: (0, p_formwork / s, p_concrete / s), s = p_formwork + p_concrete, and
    (0, 1/2, 1/2) when s = 0 (the posterior of E4's unregistered extras)."""
    q = exact_probs(p)
    s = q[FW] + q[CO]
    if s > 0:
        return (Fraction(0), q[FW] / s, q[CO] / s)
    return (Fraction(0), Fraction(1, 2), Fraction(1, 2))


def mean_decision(rows, classes=(SB, FW, CO)) -> tuple[int, bool]:
    """(decision, tie) of the mean-probability rule (E4 rule 2): among `classes`, the class with the largest column sum
    of the crops' values `rows` (exact; the mean has the same argmax), the lowest index on a tie; tie = more than one
    of `classes` attains the maximum. classes (FW, CO) is D29's restricted argmax, ties to formwork."""
    q = [exact_probs(r) for r in rows]
    if not q:
        raise ValueError("a column needs at least one crop")
    sums = {c: sum((x[c] for x in q), Fraction(0)) for c in classes}
    top = max(sums.values())
    tied = sorted(c for c in classes if sums[c] == top)
    return tied[0], len(tied) > 1


def most_confident(conf, answers) -> tuple[int, bool]:
    """(decision, tie): the answer of the crop with the largest confidence (one value per crop, compared exactly); if
    several crops share it and their answers differ, majority's tie resolution among those answers (E4 rule 2)."""
    c = [v if isinstance(v, Fraction) else Fraction(float(v)) for v in conf]
    if not c or len(c) != len(answers):
        raise ValueError("one confidence per crop answer")
    top = max(c)
    tied = sorted({int(answers[i]) for i in range(len(c)) if c[i] == top})
    if len(tied) == 1:
        return tied[0], False
    return (CO if CO in tied else tied[0]), True


def column_decisions(probs, answers, rule: str) -> dict:
    """{fusion: (decision, tie)} of the probability-based rules for one column (E4 rules 1-2): `probs` are the frozen
    probabilities of its crops and `answers` their answers under `rule` (class indices). The restricted rule adds the
    unregistered renormalised extras."""
    q = [exact_probs(p) for p in probs]
    if not q or len(q) != len(answers):
        raise ValueError("one probability vector per crop answer")
    if rule == "registered":
        return {"mean_prob": mean_decision(q), "most_confident": most_confident([max(x) for x in q], answers)}
    if rule == "restricted":
        rn = [renormalised(x) for x in q]
        return {"mean_prob": mean_decision(q, (FW, CO)),
                "most_confident": most_confident([max(x[FW], x[CO]) for x in q], answers),
                "mean_prob_renormalised": mean_decision(rn, (FW, CO)),
                "most_confident_renormalised": most_confident([max(x[FW], x[CO]) for x in rn], answers)}
    raise ValueError("unknown rule %r" % rule)


def fusions_for(model: str, rule: str) -> tuple:
    """The fusion rules of a model under a decision rule (the VLM has no probabilities: majority only)."""
    if model not in ARMS:
        return ("majority",)
    return FUSIONS + (EXTRA_FUSIONS if rule == "restricted" else ())


def independence_benchmark(answer_counts, crops_per_column) -> Fraction:
    """E4 aid (c): the expected column-level not-concrete share of the majority vote when every crop answer is an
    independent draw from the pooled answer distribution `answer_counts` ({option index: count}), exact."""
    total = sum(answer_counts.values())
    if total <= 0:
        raise ValueError("no answers")
    pi = [Fraction(int(answer_counts.get(o, 0)), int(total)) for o in range(NO_PRED + 1)]
    cache: dict[int, Fraction] = {}
    acc = Fraction(0)
    for m in crops_per_column:
        if m not in cache:
            if not 1 <= m <= MAX_ENUM_CROPS:
                raise SystemExit("refused: %d crops in a column (the benchmark enumerates at most %d)"
                                 % (m, MAX_ENUM_CROPS))
            s = Fraction(0)
            for combo in itertools.product(range(NO_PRED + 1), repeat=m):
                pr = Fraction(1)
                for a in combo:
                    pr *= pi[a]
                if pr and majority(combo)[0] != CO:
                    s += pr
            cache[m] = s
        acc += cache[m]
    return acc / len(crops_per_column)


def e4_model(data: VariantData, W: np.ndarray, model: str, rule: str) -> dict:
    """E4 outcomes of one model under one decision rule (one variant)."""
    seeds = MODEL_SEEDS[model]
    runs = data.registered if rule == "registered" else data.restricted
    has_probs = model in ARMS
    fusions = fusions_for(model, rule)
    cols = data.columns
    n = len(cols)
    sizes = [len(data.column_crops[c]) for c in cols]
    single_num, single_den, pess = [], [], []
    ind = {f: [] for f in fusions}
    ties = {f: [] for f in fusions}
    decisions = {f: Counter() for f in fusions}
    unanimous, bench = [], []
    for s in seeds:
        run = runs[(model, s)]
        nc, nn, pe = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
        col_nc = {f: np.zeros(n, np.int64) for f in fusions}
        tie_n = dict.fromkeys(fusions, 0)
        pooled: Counter = Counter()
        n_unanimous = 0
        for j, col in enumerate(cols):
            ids = data.column_crops[col]
            a = [S.pred_index(run.pred[cid]) for cid in ids]
            pooled.update(a)
            nc[j], nn[j] = sum(x != CO for x in a), len(a)
            dec = {"majority": majority(a)}
            if has_probs:
                dec.update(column_decisions([run.prob[cid] for cid in ids], a, rule))
            for f in fusions:
                d, tie = dec[f]
                col_nc[f][j] = d != CO
                decisions[f][d] += 1
                tie_n[f] += tie
            pe[j] = (dec["majority"][0] != CO) or dec["majority"][1]
            n_unanimous += len(set(a)) == 1
        single_num.append(nc)
        single_den.append(nn)
        pess.append(pe)
        for f in fusions:
            ind[f].append(col_nc[f])
            ties[f].append(tie_n[f])
        unanimous.append(Fraction(n_unanimous, n))
        bench.append(independence_benchmark(pooled, sizes))
    ones = [np.ones(n, np.int64) for _ in seeds]
    single = seed_share(single_num, single_den, W)
    out = {"seeds": list(seeds), "single_view": share_out(single, seeds), "fusion": {}}
    for f in fusions:
        sh = seed_share(ind[f], ones, W)
        rec = {"registered": f in FUSIONS}
        if f in EXTRA_FUSIONS:
            rec["status"] = EXTRA_STATUS
        rec.update({"column_level": share_out(sh, seeds), "minus_single_view": diff_out(paired(sh, single)),
                    "decisions_summed_over_seeds": {OPTIONS[o]: int(decisions[f][o]) for o in range(NO_PRED + 1)},
                    "ties": {"summed_over_seeds": int(sum(ties[f])),
                             "per_seed": {str(s): int(v) for s, v in zip(seeds, ties[f])}}})
        if f == "majority":
            rec["ties_counted_not_concrete"] = share_out(seed_share(pess, ones, W), seeds)
            rec["unanimous_columns_share"] = float(sum(unanimous, Fraction(0)) / len(seeds))
            rec["independence_benchmark"] = float(sum(bench, Fraction(0)) / len(seeds))
        out["fusion"][f] = rec
    return out


def e4_variant(data: VariantData, W: np.ndarray) -> dict:
    return {rule: {model: e4_model(data, W, model, rule) for model in MODELS} for rule in RULES}


SUMMARY_COUNTS = CLASSES + ("no_valid_prediction",)
CI_TOL = 1e-9


def check_against_summary(path: str, datas: dict, e4: dict, b: int, log: list, required: bool = False,
                          expect_sha256: str | None = None) -> dict:
    """E4's single-view shares must equal the registered Kat_1 summary (D45, final_kat1_summary.py) for every variant,
    decision set and model: the share and the per-seed shares exactly, the answers summed over seeds exactly, and the
    interval within CI_TOL when both use the same number of draws (the same draws, so only rounding differs). With
    `required` an absent file refuses the run (else it is recorded as not checked); with `expect_sha256` the parsed
    bytes must carry that hash. Any difference refuses the run."""
    if not os.path.isfile(path):
        if required:
            raise SystemExit("refused: the registered Kat_1 summary %s, the anchor of E4's single views, is missing"
                             % rel(path))
        return {"status": "not available", "path": rel(path), "required": False}
    data = Path(path).read_bytes()
    sha = sha256_bytes(data)
    log.append({"role": "final_kat1_summary", "path": rel(path), "sha256": sha, "bytes": len(data)})
    if expect_sha256 is not None and sha != expect_sha256:
        raise SystemExit("refused: %s has sha256 %s, not the registered %s" % (rel(path), sha, expect_sha256))
    doc = json.loads(data.decode("utf-8"))
    same_draws = int(doc.get("bootstrap", {}).get("b", -1)) == b and int(doc["bootstrap"].get("seed", -1)) == \
        S.BOOT_SEED
    n = 0
    for v in VARIANTS:
        d = datas[v]
        for rule in RULES:
            sec = doc["sets"]["%s_%s" % (rule, v)]
            if int(sec["n_scored_crops"]) != len(d.crop_column) or int(sec["n_scored_columns"]) != len(d.columns):
                raise SystemExit("refused: %s (%s, %s) scores other crops" % (rel(path), rule, v))
            runs = d.registered if rule == "registered" else d.restricted
            for model in MODELS:
                rec = sec["models"][model]
                mine = e4[v][rule][model]["single_view"]
                seeds = MODEL_SEEDS[model]
                counts = Counter(S.pred_index(runs[(model, s)].pred[cid]) for s in seeds for cid in d.crop_column)
                got = {name: int(counts[i]) for i, name in enumerate(SUMMARY_COUNTS)}
                want = {name: int(rec["predicted_counts_summed_over_seeds"][name]) for name in SUMMARY_COUNTS}
                ok = mine["share"] == float(rec["false_alarm_share"]) and got == want and all(
                    mine["per_seed"][str(s)] == float(rec["false_alarm_share_per_seed"][str(s)]) for s in seeds)
                if same_draws:
                    ok = ok and max(abs(x - y) for x, y in zip(mine["ci95"], rec["false_alarm_share_ci95"])) <= CI_TOL
                if not ok:
                    raise SystemExit("refused: the single-view answers of %s (%s decision, %s) differ from %s"
                                     % (model, rule, v, rel(path)))
                n += 1
    return {"status": "equal", "path": rel(path), "sha256": sha, "sha256_registered": expect_sha256,
            "required": bool(required), "model_sets_compared": n, "intervals_compared": bool(same_draws)}


# ------------------------------------------------------------------------------------------------ E5 core
def prior_decision(p, eps) -> int:
    """E5 rule 1: the argmax of p(c) pi(c) with pi = (eps, (1 - eps) / 2, (1 - eps) / 2), lowest index on a tie,
    exactly; at eps = 0 the argmax of (p_formwork, p_concrete), ties to formwork. eps: a Fraction or an int in
    [0, 1) (a float is refused, because 0.1 is not 1/10)."""
    if isinstance(eps, bool) or not isinstance(eps, (Fraction, int)):
        raise TypeError("eps must be a Fraction or an int, got %r" % (eps,))
    eps = Fraction(eps)
    if not 0 <= eps < 1:
        raise ValueError("eps must lie in [0, 1)")
    q = exact_probs(p)
    if eps == 0:
        return FW if q[FW] >= q[CO] else CO
    w = (2 * eps, 1 - eps, 1 - eps)
    scores = [q[c] * w[c] for c in range(3)]
    best = SB
    for c in (FW, CO):
        if scores[c] > scores[best]:
            best = c
    return best


def eps_star(p) -> Fraction:
    """E5 aid: m / (2 p_starter_bars + m), m = max(p_formwork, p_concrete): the crop is answered starter_bars at prior
    eps in (0, 1) iff eps >= eps_star."""
    q = exact_probs(p)
    m = max(q[FW], q[CO])
    den = 2 * q[SB] + m
    if den <= 0:
        raise ValueError("a probability vector cannot be all zero")
    return m / den


def reproduction_checks(data: VariantData) -> dict:
    """E5 check 2, the basis of E4 rule 1 (SystemExit on any difference). Returns booleans and counts only."""
    out = {}
    ids = list(data.crop_column)
    for arm in ARMS:
        n = 0
        for s in SEEDS:
            reg, res = data.registered[(arm, s)], data.restricted[(arm, s)]
            for cid in ids:
                if reg.prob[cid] != res.prob[cid]:
                    raise SystemExit("refused: %s seed %d: the restricted file's probabilities differ" % (arm, s))
                q = exact_probs(reg.prob[cid])
                if prior_decision(q, ONE_THIRD) != S.pred_index(reg.pred[cid]):
                    raise SystemExit("refused: %s seed %d: eps = 1/3 does not reproduce the registered answers"
                                     % (arm, s))
                answer = S.pred_index(res.pred[cid])
                if prior_decision(q, 0) != answer or mean_decision([renormalised(q)], (FW, CO))[0] != answer:
                    raise SystemExit("refused: %s seed %d: eps = 0 does not reproduce the restricted answers"
                                     % (arm, s))
                n += 1
        out[arm] = {"eps_1/3_reproduces_registered_answers": True, "eps_0_reproduces_restricted_answers": True,
                    "restricted_posterior_argmax_reproduces_restricted_answers": True,
                    "restricted_probabilities_equal_registered": True, "crop_answers_compared": n}
    vreg, vres = data.registered[(VLM, 0)], data.restricted[(VLM, 0)]
    if any(vreg.pred[cid] != vres.pred[cid] for cid in ids):
        raise SystemExit("refused: the restricted set must hold the VLM's answers unchanged (D29)")
    out[VLM] = {"restricted_answers_equal_registered": True, "files_identical": vreg.sha256 == vres.sha256,
                "crop_answers_compared": len(ids)}
    return out


def quantile_summary(values) -> dict:
    v = np.asarray([float(x) for x in values], dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    q = np.percentile(v, [10, 25, 50, 75, 90])
    return {"n": int(v.size), "min": float(v.min()), "p10": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
            "p75": float(q[3]), "p90": float(q[4]), "max": float(v.max())}


def e5_variant(data: VariantData, W: np.ndarray) -> dict:
    """E5 outcomes of every arm (one variant); reproduction_checks must have passed."""
    cols = data.columns
    n = len(cols)
    out = {}
    for arm in ARMS:
        exact = [{cid: exact_probs(data.registered[(arm, s)].prob[cid]) for cid in data.crop_column} for s in SEEDS]
        shares, by_eps = {}, {}
        for eps in EPS_GRID:
            nums, dens, counts = [], [], Counter()
            for ex in exact:
                nc, nn = np.zeros(n, np.int64), np.zeros(n, np.int64)
                for j, col in enumerate(cols):
                    for cid in data.column_crops[col]:
                        d = prior_decision(ex[cid], eps)
                        counts[d] += 1
                        nc[j] += d != CO
                        nn[j] += 1
                nums.append(nc)
                dens.append(nn)
            shares[eps] = seed_share(nums, dens, W)
            by_eps[eps_key(eps)] = {"eps": float(eps), "not_concrete": share_out(shares[eps], SEEDS),
                                    "answers_summed_over_seeds": {CLASSES[c]: int(counts[c]) for c in range(3)}}
        for eps in EPS_GRID:
            by_eps[eps_key(eps)]["minus_registered"] = diff_out(paired(shares[eps], shares[ONE_THIRD]))
        stars = [eps_star(ex[cid]) for s, ex in zip(SEEDS, exact) for cid in data.crop_column
                 if S.pred_index(data.registered[(arm, s)].pred[cid]) == SB]
        out[arm] = {"by_eps": by_eps, "eps_star_of_registered_starter_bars_answers": quantile_summary(stars)}
    return out


# ------------------------------------------------------------------------------------------------ E7 core
@dataclass
class Fit:
    status: str               # converged | separated | not_converged | no_variation | rank_deficient | no_data
    beta: np.ndarray | None
    iterations: int
    loglik: float | None


def _expit(eta: np.ndarray) -> np.ndarray:
    out = np.empty_like(eta, dtype=np.float64)
    pos = eta >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
    e = np.exp(eta[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def _loglik(eta: np.ndarray, k: np.ndarray, m: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * (-k * np.logaddexp(0.0, -eta) - (m - k) * np.logaddexp(0.0, eta))))


def fit_logistic(X, k, m, w=None, beta0=None, tol: float = NEWTON_TOL, max_iter: int = NEWTON_MAX_ITER,
                 eta_max: float = ETA_SEPARATION) -> Fit:
    """Maximum-likelihood binomial logistic regression (E7 rule 2): k successes of m trials per row, row weights w
    (a weight n is the row taken n times), Newton-Raphson with step halving from beta0 (default 0)."""
    X = np.asarray(X, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    w = np.ones(k.shape[0]) if w is None else np.asarray(w, dtype=np.float64)
    if X.ndim != 2 or k.shape != (X.shape[0],) or m.shape != k.shape or w.shape != k.shape:
        raise ValueError("X must be (n, p) and k, m, w of shape (n,)")
    if not all(np.all(np.isfinite(a)) for a in (X, k, m, w)):
        raise ValueError("non-finite input")
    if np.any(k < 0) or np.any(k > m) or np.any(w < 0):
        raise ValueError("need 0 <= k <= m and w >= 0")
    use = (w > 0) & (m > 0)
    if not use.any():
        return Fit("no_data", None, 0, None)
    Xu, ku, mu, wu = X[use], k[use], m[use], w[use]
    sk, sm = float(np.sum(wu * ku)), float(np.sum(wu * mu))
    if sk <= 0 or sk >= sm:
        return Fit("no_variation", None, 0, None)
    if np.linalg.matrix_rank(Xu) < X.shape[1]:
        return Fit("rank_deficient", None, 0, None)
    beta = np.zeros(X.shape[1]) if beta0 is None else np.array(beta0, dtype=np.float64)
    eta = Xu @ beta
    ll = _loglik(eta, ku, mu, wu)
    for it in range(1, max_iter + 1):
        p = _expit(eta)
        g = Xu.T @ (wu * (ku - mu * p))
        h = wu * mu * p * (1.0 - p)
        H = Xu.T @ (Xu * h[:, None])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return Fit("separated", beta, it, ll)
        if not np.all(np.isfinite(step)):
            return Fit("separated", beta, it, ll)
        t, accepted = 1.0, False
        while t >= 2.0 ** -30:
            nb = beta + t * step
            neta = Xu @ nb
            nll = _loglik(neta, ku, mu, wu)
            if nll >= ll - 1e-12 * max(1.0, abs(ll)):    # no decrease beyond rounding
                accepted = True
                break
            t *= 0.5
        if not accepted:                                  # no step along the Newton direction helps
            # at the optimum only if the gradient is ~0 AND the Newton step is tiny; a quasi-separated sample keeps a
            # large step towards infinity and is therefore not converged (re-review of 2026-11-29)
            at_optimum = (np.max(np.abs(g)) <= 1e-8 * max(1.0, sm)
                          and np.max(np.abs(step)) <= 1e-6 * (1.0 + np.max(np.abs(beta))))
            return Fit("converged" if at_optimum else "not_converged", beta, it, ll)
        beta, eta, ll = nb, neta, nll
        if np.max(np.abs(eta)) > eta_max:
            return Fit("separated", beta, it, ll)
        if np.max(np.abs(step)) <= tol * (1.0 + np.max(np.abs(beta))):    # the full Newton step: quadratic regime
            return Fit("converged", beta, it, ll)
    return Fit("not_converged", beta, max_iter, ll)


def bootstrap_logistic(X, k, m, col_index, W: np.ndarray, beta0=None) -> tuple[np.ndarray, Counter]:
    """(B, p) coefficients (NaN rows where the fit did not converge) and the status counts: draw i weights every row
    by W[i] of its column (E7 rule 3)."""
    col_index = np.asarray(col_index, dtype=np.int64)
    out = np.full((W.shape[0], np.asarray(X).shape[1]), np.nan)
    status: Counter = Counter()
    for i in range(W.shape[0]):
        f = fit_logistic(X, k, m, W[i][col_index], beta0=beta0)
        status[f.status] += 1
        if f.status == "converged":
            out[i] = f.beta
    return out, status


def conservative_upper(values, used, q: float = INTERVAL_HI) -> float:
    """E7 rule 4: the q-th percentile over all draws with every draw not `used` (no converged fit) set to +infinity,
    by score.percentile_interval's rule (numpy's linear interpolation); +inf when an order statistic it needs is such
    a draw. With every draw used it is score.percentile_interval's upper end."""
    v = np.asarray(values, dtype=np.float64)
    u = np.asarray(used, dtype=bool)
    if v.ndim != 1 or v.shape != u.shape or v.size == 0:
        raise ValueError("values and used must be (B,) arrays with B > 0")
    if not np.all(np.isfinite(v[u])):
        raise ValueError("a used draw must be finite")
    if u.all():
        return float(S.percentile_interval(v)[1]) if q == INTERVAL_HI else float(np.percentile(v, q))
    d = np.where(u, v, np.inf)
    s = np.sort(d)
    h = (d.size - 1) * (q / 100.0)                    # numpy's virtual index of the 'linear' method
    lo = int(math.floor(h))
    hi = min(lo + 1, d.size - 1)
    if not math.isfinite(s[lo]):
        return math.inf
    if h == lo:
        return float(s[lo])
    if not math.isfinite(s[hi]):
        return math.inf
    return float(np.percentile(d, q))                 # both neighbours finite: the same arithmetic as numpy's


def e7a_reading(estimate, ci, upper_all, role: str, n_excluded: int) -> dict:
    """E7-a (rule 4): holds iff estimate < 0 and the upper end over all draws (non-converged draws at +infinity) is
    below 0; ci is the converged-draws interval, reported next to it."""
    infinite = upper_all is not None and math.isinf(upper_all)
    base = {"rule": "E7-a", "role": role,
            "decided_on": "the estimate and the upper end over all draws, a draw without a converged fit counted as "
                          "+infinity",
            "upper_end_all_draws": None if (upper_all is None or infinite) else float(upper_all),
            "upper_end_all_draws_infinite": bool(infinite), "ci95_converged_draws": ci,
            "bootstrap_draws_excluded": int(n_excluded)}
    if estimate is None:
        return {**base, "verdict": "not evaluable", "estimate_below_0": None, "upper_end_all_draws_below_0": None,
                "ci95_converged_upper_below_0": None}
    below = bool(estimate < 0)
    upper = upper_all is not None and bool(upper_all < 0)
    return {**base, "verdict": "holds" if below and upper else "does not hold", "estimate_below_0": below,
            "upper_end_all_draws_below_0": upper,
            "ci95_converged_upper_below_0": None if ci is None else bool(ci[1] < 0)}


def _stats(x) -> dict | None:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return None
    return {"n": int(x.size), "min": float(x.min()), "median": float(np.median(x)), "mean": float(x.mean()),
            "max": float(x.max())}


def _type_design(x: np.ndarray, t: np.ndarray) -> dict:
    corr = float(np.corrcoef(x, t)[0, 1]) if np.std(x) > 0 and np.std(t) > 0 else None
    return {"crops_by_type": {"S": int(np.sum(t == 0)), "C": int(np.sum(t == 1))},
            "width_share_by_type": {"S": _stats(x[t == 0]), "C": _stats(x[t == 1])},
            "corr_width_share_is_wall": corr}


def e7_arm(X: np.ndarray, t: np.ndarray, k: np.ndarray, m: np.ndarray, col_index: np.ndarray, W: np.ndarray,
           role: str) -> dict:
    """E7 rules 2-4 for one arm and one type definition: the fit, the bootstrap, the reading and descriptives."""
    fit = fit_logistic(X, k, m)
    ok = fit.status == "converged"
    draws, status = bootstrap_logistic(X, k, m, col_index, W, fit.beta if ok else None)
    used = ~np.isnan(draws[:, 0])
    n_excluded = int(W.shape[0] - used.sum())
    coef = {}
    for j, name in enumerate(COEFS):
        coef[name] = {"estimate": float(fit.beta[j]) if ok else None,
                      "ci95_converged_draws": S.percentile_interval(draws[used, j]) if used.any() else None}
    upper = conservative_upper(draws[:, 1], used)
    coef["width_share"]["upper_end_all_draws"] = None if math.isinf(upper) else upper
    coef["width_share"]["upper_end_all_draws_infinite"] = bool(math.isinf(upper))
    odds = {"estimate": float(math.exp(0.1 * fit.beta[1])) if ok else None,
            "ci95_converged_draws": S.percentile_interval(np.exp(0.1 * draws[used, 1])) if used.any() else None}
    reading = e7a_reading(coef["width_share"]["estimate"], coef["width_share"]["ci95_converged_draws"], upper, role,
                          n_excluded)
    by_type = {}
    for name, sel in (("S", t == 0), ("C", t == 1)):
        tot = float(np.sum(m[sel]))
        by_type[name] = float(np.sum(k[sel]) / tot) if tot else None
    return {"n_seed_answers": int(np.sum(m)), "starter_bars_answers": int(np.sum(k)),
            "fit": {"status": fit.status, "iterations": fit.iterations},
            "coefficients": coef, "odds_ratio_per_0.1_width_share": odds,
            "bootstrap": {"n_draws": int(W.shape[0]), "n_used": int(used.sum()), "n_excluded": n_excluded,
                          "status_counts": {s: int(c) for s, c in sorted(status.items())}},
            "E7-a": reading, "starter_bars_share_by_type": by_type}


def e7_variant(data: VariantData, W: np.ndarray) -> dict:
    """E7 per arm (one variant): the registered fit (type = sheet key letter) with its clustered-bootstrap intervals
    and E7-a reading, and the same with the geometric type (rule 5, not registered)."""
    if data.width_share is None:
        raise SystemExit("refused: E7 needs the element boxes")
    cols = data.columns
    index = {c: j for j, c in enumerate(cols)}
    ids = [cid for c in cols for cid in data.column_crops[c]]
    col_index = np.array([index[data.crop_column[cid]] for cid in ids], dtype=np.int64)
    x = np.array([data.width_share[cid] for cid in ids], dtype=np.float64)
    t_key = np.array([data.is_wall[cid] for cid in ids], dtype=np.float64)
    t_geo = np.array([data.is_wall_geom[cid] for cid in ids], dtype=np.float64)
    m = np.full(len(ids), float(len(SEEDS)))
    if data.variant == PRIMARY:
        boxes_note = ("noise: width shares come from the noisy-pose boxes (D51, D62): each box follows its crop's "
                      "noisy pose, as the robot's would; the zero variant is the clean geometric check")
    else:
        boxes_note = ("zero: width shares come from the zero-noise boxes (the element's true box); the sensitivity "
                      "reading and the clean geometric check")
    out = {"design": {"n_crops": len(ids), "n_columns": len(cols),
                      "type": "the sheet key letter (registered): 'S' column, 'C' wall; an S key with a wall-shaped "
                              "footprint counts as a column",
                      **_type_design(x, t_key), "boxes": boxes_note,
                      "box_offset": (data.boxes_info or {}).get("box_offset")},
           "arms": {},
           "geometric_type": {"status": "not registered, descriptive",
                              "type": "the footprint: long side / short side >= 4 (the sides of the minimum-area "
                                      "bounding rectangle of the sheet footprint) means wall",
                              "design": _type_design(x, t_geo),
                              "n_crops_type_differs_from_key_letter": int(np.sum(t_key != t_geo)),
                              "arms": {}}}
    Xk = np.column_stack([np.ones(len(ids)), x, t_key])
    Xg = np.column_stack([np.ones(len(ids)), x, t_geo])
    for arm in ARMS:
        k = np.array([sum(S.pred_index(data.registered[(arm, s)].pred[cid]) == SB for s in SEEDS) for cid in ids],
                     dtype=np.float64)
        if data.variant == PRIMARY:
            role = "rule (noise variant)" if arm in E7_RULE_ARMS else "reported (not a rule for this arm)"
        else:
            role = "sensitivity (zero variant)"
        out["arms"][arm] = e7_arm(Xk, t_key, k, m, col_index, W, role)
        out["geometric_type"]["arms"][arm] = e7_arm(Xg, t_geo, k, m, col_index, W,
                                                    "descriptive extra (geometric type; not registered)")
    return out


# ------------------------------------------------------------------------------------------------ assembly
def data_summary(data: VariantData) -> dict:
    """Label- and prediction-free facts of one variant's scored crops (E4 aid d; E7's types)."""
    cols = data.columns
    crops = Counter(len(data.column_crops[c]) for c in cols)
    frames = Counter(len({data.rows[cid]["frame"] for cid in data.column_crops[c]}) for c in cols)
    images = Counter(len({data.rows[cid]["sha256"].lower() for cid in data.column_crops[c]}) for c in cols)
    types = Counter(element_type(c[1]) for c in cols)
    geo = {c: data.is_wall_geom[data.column_crops[c][0]] for c in cols}
    return {"floor": FLOOR, "n_columns": len(cols), "n_crops": sum(len(data.column_crops[c]) for c in cols),
            "crops_per_column": {str(k): v for k, v in sorted(crops.items())},
            "distinct_frames_per_column": {str(k): v for k, v in sorted(frames.items())},
            "distinct_crop_images_per_column": {str(k): v for k, v in sorted(images.items())},
            "columns_by_type": {"S": types["S"], "C": types["C"]},
            "columns_by_footprint_type": {"S": sum(1 for c in cols if not geo[c]), "C": sum(1 for c in cols if geo[c])},
            "columns_key_letter_and_footprint_differ": sum(1 for c in cols if (element_type(c[1]) == "C") != geo[c]),
            "excluded_crops_by_tour_status": data.excluded_by_status}


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Fraction):
        return {"value": float(obj), "exact": frac_text(obj)}
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        obj = float(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("a non-finite number in the result")
    return obj


DESIGN = {
    "E4": "Per column and run, decisions from the column's crops (one per tour), exact, with the ties of every rule "
          "counted: the majority vote (an invalid answer votes 'no state'; a tie goes to concrete if concrete is "
          "tied, else to the lowest tied class), the mean-probability rule and the most-confident-crop rule. "
          "Registered decision: the frozen answers; mean_prob is the class with the largest column sum of p (lowest "
          "index on a tie); most_confident is the answer of the crop with the largest max(p). Restricted decision "
          "(D29 literally): the preds_restricted answers; mean_prob is formwork iff the column sum of p_formwork is "
          ">= that of p_concrete (ties to formwork), else concrete; most_confident is the restricted answer of the "
          "crop with the largest raw max(p_formwork, p_concrete). A crop tie between different answers is resolved "
          "like a majority tie. Not registered (restricted decision only): mean_prob_renormalised and "
          "most_confident_renormalised, the same rules on the posterior renormalised over formwork and concrete. VLM: "
          "majority vote only. Column-level not-concrete share against the single-view share. Descriptive.",
    "E5": "p'(c) proportional to p(c) pi(c), pi(starter_bars) = eps, pi(formwork) = pi(concrete) = (1 - eps) / 2; "
          "argmax of p', lowest index on a tie, exact. eps = 1/3 is the registered decision and eps = 0 the "
          "restricted one (both checked crop by crop). Heads only. Descriptive.",
    "E7": "logit P(starter_bars answer) = b0 + b1 width_share + b2 is_wall, pooled over the three seeds, maximum "
          "likelihood (numpy Newton-Raphson); column-clustered bootstrap on the common draws. E7-a holds for an arm "
          "iff b1 < 0 and the upper end over all B draws (the 97.5th percentile, a draw without a converged fit "
          "counted as +infinity) is below 0; the converged-draws interval and the number of excluded draws are "
          "reported next to it. The rule for plain and clutter on the noise variant, whose boxes follow the noisy "
          "pose (D51, D62); the zero variant is the sensitivity reading. The type is the sheet key letter; the same "
          "fit with a geometric type (footprint long / short >= 4 means wall) is not registered and descriptive. "
          "The boxes are pinned to the frozen context_ablation.py through their record.",
}


def assemble(datas: dict, W: np.ndarray, e4: dict, e5: dict, e7: dict, checks: dict, inputs: list,
             frozen_checked: int | None, provenance: dict) -> dict:
    """The analysis document (no I/O)."""
    readings = {"status": "registered rule E7-a (noise variant: plain and clutter), decided on the estimate and the "
                          "upper end over all draws; appearance and the zero variant are reported",
                "E7-a": {}, "E7_geometric_type_descriptive": {}}
    for arm in ARMS:
        readings["E7-a"][arm] = {v: e7[v]["arms"][arm]["E7-a"]["verdict"] for v in VARIANTS}
        readings["E7_geometric_type_descriptive"][arm] = {
            v: e7[v]["geometric_type"]["arms"][arm]["E7-a"]["verdict"] for v in VARIANTS}
    result = {
        "what": "Post hoc studies on the frozen Kat_1 predictions: multi-view fusion (E4, D57), a soft phase prior "
                "(E5, D58) and an observational geometry check of the context hypothesis (E7, D60); protocol "
                "Section 27.",
        "status": "EXPLORATORY, POST HOC: the Kat_1 labels (the user's, all concrete) were known when these studies "
                  "were designed. E4 and E5 are descriptive; E7-a is an observational reading. None tests H1 or H2 "
                  "or changes a registered result.",
        "script": rel(SCRIPT), "script_sha256": sha256_file(SCRIPT),
        "labels": {"source": "user Kat_1 pass-1 labels", "classes_present": ["concrete"],
                   "meaning": "every answer other than concrete is a false alarm"},
        "scope": {"floor": FLOOR,
                  "kat_2": "not used: prediction rows of other crops are skipped without reading their values; "
                           "score.py's readers parse the manifest and tour metadata of both floors, as the scorer "
                           "does; no Kat_2 label or prediction is read",
                  "models": {"heads": list(ARMS), "seeds": list(SEEDS), "vlm": VLM},
                  "variants": {"noise": "primary", "zero": "sensitivity"}},
        "bootstrap": {"b": int(W.shape[0]), "seed": S.BOOT_SEED, "draws": "score.bootstrap_column_draws",
                      "unit": "column (a drawn column brings all its crops)",
                      "n_columns": int(W.shape[1]), "interval": "score.percentile_interval (2.5, 97.5)",
                      "model_value": "mean over the model's seeds", "pairing": "the same draws for every study, "
                                                                               "model, rule and variant"},
        "design": DESIGN,
        "data": {v: data_summary(datas[v]) for v in VARIANTS},
        "E4": e4, "E5": e5, "E7": e7, "readings": readings, "checks": checks,
        "boxes": {v: datas[v].boxes_info for v in VARIANTS},
        "boxes_code": provenance,
        "frozen_inputs_verified": frozen_checked,
        "inputs": inputs,
    }
    return _json_safe(result)


# ------------------------------------------------------------------------------------------------ markdown
NAMES = {"plain": "plain", "appearance": "appearance", "clutter": "clutter", VLM: "VLM"}
VARIANT_TITLE = {"noise": "with localiser noise (primary)", "zero": "without pose noise (sensitivity)"}
RULE_TITLE = {"registered": "registered decision (three classes)",
              "restricted": "decision restricted to formwork and concrete"}


def _f3(x) -> str:
    return "n/a" if x is None else "%.3f" % x


def _ci(ci) -> str:
    return "n/a" if ci is None else "[%.3f, %.3f]" % (ci[0], ci[1])


def _cell(sh: dict) -> str:
    return "%s %s" % (_f3(sh["share"]), _ci(sh["ci95"]))


def _dcell(d: dict) -> str:
    return "%+.3f %s" % (d["difference"], _ci(d["ci95"]))


def _dist(d: dict) -> str:
    """{'1': 24, '2': 20, '3': 6} -> '1 in 24 columns, 2 in 20, 3 in 6'."""
    parts = ["%s in %s" % (k, v) for k, v in d.items()]
    return (parts[0] + " columns" + "".join(", " + p for p in parts[1:])) if parts else "none"


def _est(c: dict, fmt: str) -> str:
    return "n/a" if c["estimate"] is None else "%s %s" % (fmt % c["estimate"], _ci(c["ci95_converged_draws"]))


def _upper(rd: dict) -> str:
    if rd.get("upper_end_all_draws_infinite"):
        return "+inf"
    return "n/a" if rd.get("upper_end_all_draws") is None else "%+.3f" % rd["upper_end_all_draws"]


def _offset_text(off) -> str:
    """The context experiment's box offset of the noise variant, as its boxes record reports it."""
    if not isinstance(off, dict):
        return "the boxes record reports no offset"
    e = off.get("edge_offset_px") if isinstance(off.get("edge_offset_px"), dict) else {}
    n, a, h, d = off.get("n"), e.get("n_any_edge_above_dilation"), e.get("n_horizontal_edge_above_dilation"), \
        e.get("dilation_px")

    def count(x) -> bool:
        return isinstance(x, int) and not isinstance(x, bool)

    if count(n) and count(a) and isinstance(d, (int, float)) and not isinstance(d, bool):
        text = ("in %d of %d crops an edge of that box lies more than the %.2f px dilation from the same edge of the "
                "element's zero-noise box" % (a, n, d))
        if count(h):
            text += " (a left or right edge, which sets the width, in %d)" % h
        return text + ", as the context experiment's boxes record reports"
    return "the boxes record reports no offset count"


def render_md(res: dict) -> str:
    """A short English summary (no column id, no per-column table)."""
    b = res["bootstrap"]
    L = ["# Post hoc Kat_1 studies: multi-view fusion, a soft phase prior and a geometry check", "",
         "Exploratory and post hoc. These studies use only the frozen predictions on the Kat_1 test crops. Every "
         "Kat_1 column carries the user label concrete, so every answer other than concrete is a false alarm; the "
         "labels were known when the studies were designed, and no registered hypothesis is tested here. Values "
         "are means over the training seeds (three per head, one for the VLM). Brackets are 95%% percentile "
         "intervals over %s resamples of the %d columns (a column brings all its crops), paired across rules "
         "and conditions." % ("{:,}".format(b["b"]), b["n_columns"]), ""]
    L += ["## Data", ""]
    for v in VARIANTS:
        d = res["data"][v]
        L.append("- %s: %d elements (%d columns, %d walls), %d crops. Crops per element: %s. Distinct frames per "
                 "element: %s. Distinct crop images per element: %s."
                 % (VARIANT_TITLE[v].split(" (")[0].capitalize(), d["n_columns"], d["columns_by_type"]["S"],
                    d["columns_by_type"]["C"], d["n_crops"], _dist(d["crops_per_column"]),
                    _dist(d["distinct_frames_per_column"]), _dist(d["distinct_crop_images_per_column"])))
    L += ["", "## Multi-view fusion (E4, descriptive)", "",
          "The robot sees each column once per tour. Each column gets one decision from its views: the majority of "
          "the answers (a tie goes to concrete when concrete is among the tied answers, else to the lowest tied "
          "class), the class with the highest mean probability (a tie goes to the lowest class), or the answer of the "
          "most confident view. Under the restricted decision the rules use the restricted answers and the frozen "
          "formwork and concrete probabilities, as the restricted decision does: formwork wins the mean rule when its "
          "summed probability is at least that of concrete, and the most confident view is the one with the largest "
          "formwork or concrete probability. The tables give the share of columns decided 'not concrete' next to the "
          "single-view share of crops answered 'not concrete', and the ties of each rule. The VLM gives no "
          "probabilities, so only its majority vote is shown.", ""]
    for v in VARIANTS:
        for rule in RULES:
            t = res["E4"][v][rule]
            L += ["### %s, %s" % (VARIANT_TITLE[v].capitalize(), RULE_TITLE[rule]), "",
                  "| model | single view | majority | mean probability | most confident view |",
                  "|---|---|---|---|---|"]
            for model in MODELS:
                r = t[model]
                fu = r["fusion"]
                cells = [_cell(r["single_view"])] + [_cell(fu[f]["column_level"]) if f in fu else "n/a"
                                                     for f in FUSIONS]
                L.append("| %s | %s |" % (NAMES[model], " | ".join(cells)))
            L += ["", "| model | majority minus single view | mean probability minus single view | most confident "
                      "minus single view | majority ties | mean-probability ties | most-confident ties |",
                  "|---|---|---|---|---|---|---|"]
            for model in MODELS:
                fu = t[model]["fusion"]
                cells = [_dcell(fu[f]["minus_single_view"]) if f in fu else "n/a" for f in FUSIONS]
                ties = [str(fu[f]["ties"]["summed_over_seeds"]) if f in fu else "n/a" for f in FUSIONS]
                L.append("| %s | %s | %s |" % (NAMES[model], " | ".join(cells), " | ".join(ties)))
            if rule == "restricted":
                L += ["", "Not registered (descriptive): the same two rules on the probabilities renormalised over "
                          "formwork and concrete, so that every view weighs the same.", "",
                      "| model | mean probability, renormalised | most confident view, renormalised | mean "
                      "probability, renormalised, minus single view | most confident, renormalised, minus single "
                      "view | mean-probability ties | most-confident ties |", "|---|---|---|---|---|---|---|"]
                for model in ARMS:
                    fu = t[model]["fusion"]
                    L.append("| %s | %s | %s | %s | %s | %d | %d |" % (
                        NAMES[model], _cell(fu[EXTRA_FUSIONS[0]]["column_level"]),
                        _cell(fu[EXTRA_FUSIONS[1]]["column_level"]), _dcell(fu[EXTRA_FUSIONS[0]]["minus_single_view"]),
                        _dcell(fu[EXTRA_FUSIONS[1]]["minus_single_view"]),
                        fu[EXTRA_FUSIONS[0]]["ties"]["summed_over_seeds"],
                        fu[EXTRA_FUSIONS[1]]["ties"]["summed_over_seeds"]))
            L += ["", "Descriptive aids for the majority vote: with every tie counted as not concrete; the share of "
                      "columns whose answers are unanimous; and the share expected if the views were independent "
                      "draws with the same answer distribution.", "",
                  "| model | ties counted not concrete | unanimous columns | independence benchmark |",
                  "|---|---|---|---|"]
            for model in MODELS:
                mj = t[model]["fusion"]["majority"]
                L.append("| %s | %s | %s | %s |" % (NAMES[model], _cell(mj["ties_counted_not_concrete"]),
                                                    _f3(mj["unanimous_columns_share"]),
                                                    _f3(mj["independence_benchmark"])))
            L.append("")
    L += ["## A soft phase prior (E5, descriptive)", "",
          "Each head's probabilities are reweighted by a prior that gives starter bars the weight eps and splits "
          "the rest equally between formwork and concrete. eps = 1/3 is the registered decision and eps = 0 the "
          "restricted one; both were checked to reproduce the frozen answers crop by crop. The cells give the share "
          "of crops answered 'not concrete'.", ""]
    eps_keys = list(res["E5"][PRIMARY][ARMS[0]]["by_eps"].keys())
    for v in VARIANTS:
        L += ["### %s" % VARIANT_TITLE[v].capitalize(), "",
              "| model | " + " | ".join("eps = %s" % k for k in eps_keys) + " |",
              "|---|" + "---|" * len(eps_keys)]
        for arm in ARMS:
            be = res["E5"][v][arm]["by_eps"]
            L.append("| %s | %s |" % (arm, " | ".join(_cell(be[k]["not_concrete"]) for k in eps_keys)))
        L.append("")
        for arm in ARMS:
            es = res["E5"][v][arm]["eps_star_of_registered_starter_bars_answers"]
            if es.get("n"):
                L.append("- %s: %d starter-bar answers (summed over seeds); the smallest prior weight at which an "
                         "answer stays starter bars has median %.2e (10th to 90th percentile %.2e to %.2e)."
                         % (arm, es["n"], es["median"], es["p10"], es["p90"]))
            else:
                L.append("- %s: no starter-bar answers." % arm)
        L.append("")
    L += ["## Geometry check of the context hypothesis (E7)", "",
          "For every crop, the element box's width as a share of the crop width and the element type (column or "
          "wall, from the letter of the element's sheet key). Per head, the starter-bar answers of its three seeds "
          "are modelled by logistic regression on both. The width rule (E7-a) holds when the width coefficient is "
          "negative and the upper end of its 95% interval lies below 0 (narrower elements leave more surroundings in "
          "the crop). Intervals resample columns. The rule is decided on the upper end over all resamples, with a "
          "resample whose refit does not converge counted as +infinity; the interval over the converged resamples "
          "and the number of resamples without a fit are given next to it. It is read with localiser noise for "
          "plain and clutter; the other rows are reported.", ""]
    for v in VARIANTS:
        e7v = res["E7"][v]
        d = e7v["design"]
        ws = d["width_share_by_type"]
        L += ["### %s" % VARIANT_TITLE[v].capitalize(), "",
              "- Width share: columns median %s (range %s to %s), walls median %s (range %s to %s); correlation of "
              "width share with being a wall %s." % (
                  _f3(ws["S"]["median"] if ws["S"] else None), _f3(ws["S"]["min"] if ws["S"] else None),
                  _f3(ws["S"]["max"] if ws["S"] else None), _f3(ws["C"]["median"] if ws["C"] else None),
                  _f3(ws["C"]["min"] if ws["C"] else None), _f3(ws["C"]["max"] if ws["C"] else None),
                  _f3(d["corr_width_share_is_wall"])), "",
              "| model | role | starter-bar answers | width coefficient [converged resamples] | upper end, all "
              "resamples | resamples without a fit | odds ratio per +0.1 width share | wall coefficient | starter-bar "
              "share, columns / walls | verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            a = e7v["arms"][arm]
            c = a["coefficients"]
            rd = a["E7-a"]
            L.append("| %s | %s | %d of %d | %s | %s | %d | %s | %s | %s / %s | %s |" % (
                arm, rd["role"], a["starter_bars_answers"], a["n_seed_answers"],
                _est(c["width_share"], "%+.2f"), _upper(rd), rd["bootstrap_draws_excluded"],
                _est(a["odds_ratio_per_0.1_width_share"], "%.3f"), _est(c["is_wall"], "%+.2f"),
                _f3(a["starter_bars_share_by_type"]["S"]), _f3(a["starter_bars_share_by_type"]["C"]), rd["verdict"]))
        g = e7v["geometric_type"]
        L += ["", "Not registered (descriptive): the same fit with the element type from the footprint (a long side "
                  "at least 4 times the short side means wall); %d of the %d crops change type."
              % (g["n_crops_type_differs_from_key_letter"], d["n_crops"]), "",
              "| model | width coefficient [converged resamples] | upper end, all resamples | resamples without a fit "
              "| wall coefficient | width reading |", "|---|---|---|---|---|---|"]
        for arm in ARMS:
            a = g["arms"][arm]
            c = a["coefficients"]
            rd = a["E7-a"]
            L.append("| %s | %s | %s | %d | %s | %s |" % (arm, _est(c["width_share"], "%+.2f"), _upper(rd),
                                                          rd["bootstrap_draws_excluded"], _est(c["is_wall"], "%+.2f"),
                                                          rd["verdict"]))
        L.append("")
    dn = res["data"][PRIMARY]
    L += ["## Limits", "",
          "- Post hoc and exploratory: one floor, one day, one class present. Intervals cover column sampling only; "
          "the heads' training seeds are averaged, not resampled.",
          "- The tours often choose the same view of a column, so its views are repeated measures, not independent "
          "ones; without pose noise, crops of the same frame are identical.",
          "- The majority vote gives ties to concrete when concrete is tied, the favourable end; the share with "
          "every tie counted as not concrete is given next to it. The mean-probability rule gives a tie to the lowest "
          "class (under the restricted decision to formwork, as the restricted decision does), and a most-confident "
          "tie between different answers is resolved like a majority tie; the ties of every rule are counted.",
          "- With localiser noise the width shares come from boxes that follow each crop's noisy pose, as the "
          "robot's would: %s. The readings without pose noise use the element's true box: they are the sensitivity "
          "reading and the clean geometric check." % _offset_text(res["boxes"][PRIMARY].get("box_offset")),
          "- The element type is the letter of the element's sheet key, so an S-keyed element with a wall-shaped "
          "footprint counts as a column; the key letter and the footprint disagree for %d of the %d elements. The "
          "fit with the type from the footprint is a descriptive extra." % (
              dn["columns_key_letter_and_footprint_differ"], dn["n_columns"]),
          "- E7 is observational: width share and element type are not assigned at random and are correlated with "
          "each other and with distance and viewpoint.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ analysis
def write_new_or_same(items: list[tuple[str, bytes]]) -> list[str]:
    """Write once: identical existing bytes are kept, other existing bytes are refused (before anything is written)."""
    for path, data in items:
        if os.path.exists(path) and sha256_file(path) != sha256_bytes(data):
            raise SystemExit("refused: %s exists with other content; this study never replaces its outputs"
                             % rel(path))
    done = []
    for path, data in items:
        if os.path.exists(path):
            done.append("kept")
            continue
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
        done.append("written")
    return done


def analyse(paths: Paths = Paths(), verify_frozen: bool = True, b: int = S.BOOT_B, write: bool = True,
            expect_boxes: dict | None = None, expect_boxes_code: str | None = None) -> dict:
    """E4, E5 and E7 on both variants; writes paths.out_json and its .md (once) when `write`. expect_boxes
    ({variant: (CSV sha256, record sha256)}) and expect_boxes_code (the context_ablation.py sha256) are run-all's
    stamps: the bytes read must equal them."""
    frozen = None
    if verify_frozen:
        if replace(paths, boxes=BOXES, out_json=OUT_JSON, stamps=STAMPS) != Paths():
            raise SystemExit("refused: the frozen-input check applies to the registered input paths only")
        frozen = check_frozen()
    script_sha = boxes_code_sha256(paths.boxes_record)
    if frozen is not None and frozen.get(CTX_SCRIPT) != script_sha:
        raise SystemExit("refused: %s changed while it was being read" % rel(paths.boxes_record))
    if expect_boxes_code is not None and script_sha != expect_boxes_code:
        raise SystemExit("refused: %s names another context_ablation.py than run-all stamped" % rel(paths.boxes_record))
    log: list = []
    datas = {v: load_variant(paths, v, log, script_sha256=script_sha, expect_boxes=expect_boxes) for v in VARIANTS}
    if datas["noise"].columns != datas["zero"].columns:
        raise SystemExit("refused: the two variants score different columns")
    inputs = check_log(log, frozen)
    checks = {"reproduction": {v: reproduction_checks(datas[v]) for v in VARIANTS},
              "every_scored_column_labelled_concrete": True,
              "boxes_match_manifest": {v: datas[v].boxes_info["n_rows"] for v in VARIANTS},
              "boxes_written_by_frozen_context_ablation": {v: datas[v].boxes_info["script_sha256_equals_frozen"]
                                                           for v in VARIANTS},
              "boxes_equal_run_all_stamps": None if expect_boxes is None else True}
    W = bootstrap_weights(len(datas[PRIMARY].columns), b, S.BOOT_SEED)
    e4 = {v: e4_variant(datas[v], W) for v in VARIANTS}
    checks["registered_kat1_summary"] = check_against_summary(
        paths.final_summary, datas, e4, b, log, required=verify_frozen,
        expect_sha256=FINAL_SUMMARY_SHA256 if verify_frozen else None)
    inputs = check_log(log, frozen)
    e5 = {v: e5_variant(datas[v], W) for v in VARIANTS}
    e7 = {v: e7_variant(datas[v], W) for v in VARIANTS}
    provenance = {"record": rel(paths.boxes_record), "script": CTX_SCRIPT, "script_sha256": script_sha}
    result = assemble(datas, W, e4, e5, e7, checks, inputs, len(frozen) if frozen is not None else None, provenance)
    if write:
        body = (json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        md = render_md(result).encode("utf-8")
        status = write_new_or_same([(paths.out_json, body), (paths.out_md, md)])
        print("[analyse] %s %s, %s %s" % (status[0], rel(paths.out_json), status[1], rel(paths.out_md)))
    return result


def preflight(paths: Paths = Paths()) -> int:
    """The frozen inputs and the boxes files with their records, without reading any prediction; prints only counts
    and hashes."""
    frozen = check_frozen()
    script_sha = boxes_code_sha256(paths.boxes_record)
    log: list = []
    for v in VARIANTS:
        cols, colcrops, _ = kat1_columns(paths, v, log)
        ids = {cid for c in cols for cid in colcrops[c]}
        rows = manifest_rows(paths.manifest, ids, log)
        _, info = read_boxes(paths.boxes_for(v), v, rows, log, script_sha)
        print("[preflight] %s: %d columns, %d crops; boxes %s match the manifest (sha256 %s) and their record names "
              "the frozen context_ablation.py" % (v, len(cols), len(ids), info["path"], info["sha256"]))
    check_log(log, frozen)
    print("[preflight] %d frozen inputs match their records (the Kat_1 summary anchor and context_ablation.py "
          "included)" % len(frozen))
    return 0


# ------------------------------------------------------------------------------------------------ run-all
def _stamp(path: str, line: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_all(confirm: str, paths: Paths = Paths(), verify_frozen: bool = True, b: int = S.BOOT_B) -> int:
    """The whole study; refuses unless `confirm` is this file's sha256. Stamps go to paths.stamps."""
    own = sha256_file(SCRIPT)
    c = str(confirm).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", c) or c != own:
        print("refused: --confirm-sha256 does not equal the sha256 of %s; nothing was run" % rel(SCRIPT))
        return 2
    try:
        frozen = check_frozen() if verify_frozen else {}
        ctx_sha = boxes_code_sha256(paths.boxes_record)
        record_sha = sha256_file(paths.boxes_record)
        anchor = sha256_file(paths.final_summary) if os.path.isfile(paths.final_summary) else None
        if verify_frozen and anchor != FINAL_SUMMARY_SHA256:
            raise SystemExit("refused: the registered Kat_1 summary %s is missing or changed"
                             % rel(paths.final_summary))
        boxes = []
        for v in VARIANTS:
            bp = paths.boxes_for(v)
            side = boxes_record_path(bp)
            for p in (bp, side):
                if not os.path.isfile(p):
                    raise SystemExit("refused: E7 needs %s, which is missing (written by 'python -B %s boxes --set "
                                     "real --variant %s' with the frozen code)" % (rel(p), CTX_SCRIPT, v))
            boxes.append((v, bp, sha256_file(bp), side, sha256_file(side)))
    except SystemExit as e:
        print(e)
        return 3
    _stamp(paths.stamps, "# posthoc_kat1 run-all (E4, E5, E7; protocol Section 27), started %s" % _now())
    _stamp(paths.stamps, "%s *%s" % (own, rel(SCRIPT)))
    summary_key = _norm(rel(FINAL_SUMMARY))
    for p, h in sorted(frozen.items()):
        if _norm(p) != summary_key:
            _stamp(paths.stamps, "%s *%s" % (h, p))
    _stamp(paths.stamps, "# anchor of E4's single views: the registered Kat_1 summary (registered sha256 %s)"
           % FINAL_SUMMARY_SHA256)
    _stamp(paths.stamps, ("%s *%s" % (anchor, rel(paths.final_summary))) if anchor else
           "# anchor absent: not checked (a run on other paths only)")
    _stamp(paths.stamps, "# freeze record of the context experiment's code; the boxes must name context_ablation.py "
                         "sha256 %s" % ctx_sha)
    _stamp(paths.stamps, "%s *%s" % (record_sha, rel(paths.boxes_record)))
    for v, bp, h, side, hs in boxes:
        _stamp(paths.stamps, "# element boxes, %s variant, and their record (context_ablation.py boxes step)" % v)
        _stamp(paths.stamps, "%s *%s" % (h, rel(bp)))
        _stamp(paths.stamps, "%s *%s" % (hs, rel(side)))
    _stamp(paths.stamps, "begin %s" % _now())
    try:
        analyse(paths, verify_frozen=verify_frozen, b=b, write=True,
                expect_boxes={v: (h, hs) for v, _, h, _, hs in boxes}, expect_boxes_code=ctx_sha)
    except (SystemExit, Exception) as e:              # noqa: BLE001  (any failure is stamped, then reported)
        text = str(e).splitlines()[0][:300] if str(e) else type(e).__name__
        _stamp(paths.stamps, "STOP analyse failed (%s): %s %s" % (type(e).__name__, text, _now()))
        print("run-all stopped: %s: %s" % (type(e).__name__, e))
        return 4
    _stamp(paths.stamps, "analyse exit=0 %s" % _now())
    for out in (paths.out_json, paths.out_md):
        _stamp(paths.stamps, "%s *%s" % (sha256_file(out), rel(out)))
    _stamp(paths.stamps, "end %s" % _now())
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"         # CPU only (protocol rule 7); nothing here uses a GPU
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pf = sub.add_parser("preflight", help="check the frozen inputs and the boxes; reads no prediction")
    pf.add_argument("--boxes", default=BOXES, help="boxes CSV path with '{variant}'")
    ra = sub.add_parser("run-all", help="the whole study; refuses unless --confirm-sha256 is this file's sha256")
    ra.add_argument("--confirm-sha256", required=True)
    ra.add_argument("--boxes", default=BOXES, help="boxes CSV path with '{variant}'")
    a = ap.parse_args(argv)
    if "{variant}" not in a.boxes:
        print("refused: --boxes must contain '{variant}'; nothing was run")
        return 2
    boxes = a.boxes if os.path.isabs(a.boxes) else os.path.join(ROOT, a.boxes)
    paths = replace(Paths(), boxes=boxes)
    if a.cmd == "run-all":
        return run_all(a.confirm_sha256, paths)
    return preflight(paths)


if __name__ == "__main__":
    sys.exit(main())
