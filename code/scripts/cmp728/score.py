"""score.py -- CMP 728: the frozen scorer of the real-crop test (primary metric, H1, H2 and the secondary metrics).

NEW file, written 2026-11-28; revised the same day after a review (variant selection, development labels, floor
progress with invalid answers, coverage against the sheet_k13 column list, tour status of scored crops, floors Kat_1
and Kat_2 only, twin fidelity on shared viewpoints, no per-column labels in the output, the constant baseline). It is
meant to be frozen by its sha256 before it first sees real labels (protocol.md, rule 5), so every rule is fixed here
and none is left to the caller. It was tested on synthetic data only (scripts/cmp728/test_score.py). It reads a
manifest, predictions, labels, tour logs, a simulator summary and the sheet_k13 column list; it never opens an image
or a video. Contract: scripts/cmp728/CONTRACTS.md (v2). Only numpy and the standard library are used (PyYAML only for a
YAML config), plus scripts/cmp728/site_geom.py for the column list.

Inputs. "Defined here" marks a format the contract does not give; this is this module's reading, and the module that
writes such a file must follow it (or be given a converter that does not touch labels).
  --variant         required: "noise" (the primary test, D5) or "zero" (the zero-noise sensitivity analysis declared
                    in D5). The two are scored separately, never pooled.
  --manifest        real crops manifest CSV (contract v2; one file holds both variants). Required columns: crop_id,
                    variant, floor, tour, column_id; the other contract columns are not needed and their absence is
                    only a warning. crop_id is unique, variant is noise or zero, and crop_id starts with
                    '<variant>_' (contract: '<variant>_<floor code>_<key>_tour<k>'); floor is Kat_1 or Kat_2.
                    Only the rows of the chosen variant are scored; a manifest without such a row is an error.
                    On an evaluated floor, column_id must be a floor-column id of the sheet_k13 list (below).
  --preds-dir       folder of prediction CSVs <model>_seed<k>.csv (contract), i.e. preds/<variant>/. Used columns:
                    crop_id, model, seed, pred; model and seed must equal the file name's, crop_id is unique per file.
                    pred is a class name, or a class index 0/1/2 in the contract's fixed order; any other value
                    (empty, 'invalid', an extra label, another spelling) is an invalid prediction. A file holding a
                    crop id of the other variant (by its manifest row or its '<other variant>_' prefix) is an error.
                    Other .csv names are ignored with a warning. constant_concrete_seed0.csv (D10) need not exist:
                    when it is absent the scorer builds that run itself ('concrete' for every crop of the variant)
                    and says so; when it exists, every row must predict concrete.
  --labels          labels JSON, pass 1 (contract): {"labeler": "user", "pass": 1, "items": [{"floor",
                    "column_id", "label", "time"}]}. A labeler other than "user" is accepted only when the file says
                    "development_only": true (the PhD's agent labels of D11, written by dev_labels.py); the whole
                    result is then marked "DEVELOPMENT, agent labels (not the course test)". Without that flag the
                    labeler must be "user" (protocol rule 4). pass must be 1 (2 for --labels-pass2); both passes
                    must be development files or both not. A label outside the three classes and the two extra
                    values is an error; other item keys (e.g. crop_counts) are ignored. A column labelled more than
                    once: the item with the latest time counts (file order breaks ties and decides when the times
                    cannot be parsed or compared); duplicates and conflicts are counted.
  --tours           (defined here) {"items": [{"floor", "tour", "column_id", "status"}, ...]} or
                    {"tours": [{"floor", "tour", "columns": [{"column_id", "status"}, ...]}, ...]}: per floor and
                    tour seed, the floor's columns with status captured, timeout, unreachable or not_accepted. Other
                    keys are ignored. The same (floor, tour, column) twice is an error, a floor other than Kat_1 or
                    Kat_2 is an error, and on an evaluated floor a column id outside the sheet_k13 list is an error.
                    A sheet_k13 column a tour does not list counts as not captured in that tour (warned).
  --sim-summary     (defined here) {"items": [{"arm", "seed", "macro_f1"}, ...]}: each arm and seed's macro-F1 on
                    its held-out simulator crops, in [0, 1]. Numbers are read as written (decimal, exact).
  --config          (optional, defined here) JSON, or YAML if the name ends in .yaml/.yml, with the keys
                    bootstrap_b, bootstrap_seed, floors, under "score" if that key exists, else at the top level.
                    --bootstrap-b, --bootstrap-seed and --floors override it. A given config must state every
                    setting no flag gives (a misnamed key fails instead of falling back). Without a config the
                    defaults are B = 10000, seed 0, floors Kat_1, Kat_2 (the registered real test, D1). Floors must be
                    distinct names from Kat_1, Kat_2: Kat_3 has no accepted registration and is refused.
  --twin-preds-dir  (optional, defined here) prediction CSVs on twin renders, named and formatted like --preds-dir.
                    Their crop_ids are looked up in --twin-manifest if given (its rows of the chosen variant when it
                    has a variant column; required columns crop_id, floor, tour, column_id), else in --manifest (one
                    twin render per real crop, keyed by the same crop_id; then the twin viewpoints are the scored real
                    crops that have a prediction in at least one twin file).
  Column list: the floor-column ids '<floor code>_<key>' of the 51 sheet_k13 targets per floor (CONTRACTS 'Names';
  keys from site_geom.elements(), codes from site_geom.FLOORS), 102 for Kat_1 and Kat_2; the sha256 of sheet_k13.json,
  site_geom.py and croprule.py are logged with the inputs.
  Tour values and JSON keys are compared as text (the JSON integer 0 is "0"), floors and column ids exactly.

Scored crops
  A crop of the chosen variant on an evaluated floor is scored only when its (floor, tour, column) has status captured
  in the tours file: the metric is defined on the frame of each accepted viewpoint. A crop whose status is timeout,
  unreachable or not_accepted is excluded from every metric and counted per status (a warning; the robot gives no
  pose to such a column, so such a crop means an upstream error). A crop whose (floor, tour) the tours file omits, or
  whose column its tour does not list, is an error: the tours file then does not describe the crops.

Primary metric
  A column is (floor, column_id). On the evaluated floors, a column with scored crops is scored when its pass-1 label
  is one of the three classes; mixed_unclear and not_a_column columns are excluded and counted, columns without a
  pass-1 label are counted as unlabeled, and labelled columns without crops are counted. Every crop of a scored
  column, from every tour, is scored against that column's label. A scored crop with no prediction, or an invalid one
  (the VLM's 'invalid'), is an error: it counts against the recall of its true class and as a positive for no class
  (and is counted). Per class F1 = 2 TP / (2 TP + FP + FN) over the pooled crops (all evaluated floors and tours);
  macro-F1 is its mean over the classes present, i.e. the labels of the scored columns. A prediction of an absent
  class stays an error (an FN of the crop's true class; the absent class's own FPs are reported); the absent class is
  not averaged in. This equals sklearn's f1_score(y_true, y_pred, labels=<present classes>, average="macro",
  zero_division=0). It is computed per run (model, seed); a model's value is the mean over its seeds.
  Pre-registered seeds: 0, 1, 2 for plain, appearance and clutter, 0 for vlm_qwen25vl7b and constant_concrete. A model
  lacking one is reported as incomplete (mean over the seeds it has) and every hypothesis that needs it is not
  evaluable. Other files are scored and reported as extra runs, outside every mean. Point values, and the point rules
  of H1 and H2, use exact rational arithmetic, so a boundary case (a gap of exactly 0.20, a tie) is decided exactly.

Uncertainty
  Percentile bootstrap over the scored columns of all evaluated floors together (not stratified by floor or class;
  the columns sorted by floor, then column_id): draw i resamples n columns with
  replacement by one rng.integers(0, n, n) call on numpy.random.default_rng(seed), so draw i is the same for every B;
  a drawn column brings all of its crops, as often as it is drawn. Every run is scored on the same draws, so
  differences between models are paired. Inside a draw, macro-F1 averages the classes present in that draw (the
  statistic is the same function of the resampled data). A model's draw value is the mean over its seeds of its runs'
  draw values. 95% interval: numpy.percentile(draws, [2.5, 97.5]) (linear interpolation). Paired differences
  clutter-plain, clutter-vlm, appearance-plain, clutter-appearance: the point difference of the seed means, its
  interval and the share of draws <= 0. A draw difference within 1e-12 of 0 is set to 0 (float noise).

Hypotheses (verdict "holds", "does not hold" or "not evaluable", always with the numbers or the reason; each entry
names the label source, so a development verdict cannot pass for the course test)
  H1 (pre-registered): plain's real macro-F1 is at least 0.20 below its held-out simulator macro-F1. Point rule on the
     seed means: holds iff mean_sim - mean_real >= 0.20, exactly. Also the gap's 95% interval with the sim mean held
     fixed (mean_sim - each draw of plain's real mean). Needs plain's three seeds in the predictions and in the sim
     summary, and scored columns.
  H2: clutter's seed mean exceeds both plain's and the VLM's (strictly, exactly), and the 95% intervals of
     clutter-plain and clutter-vlm both lie above zero (lower end > 0). Needs those three models complete.

Secondary metrics
  twin fidelity: not evaluable unless twin predictions are given. Twin fidelity is defined at the same viewpoints, so
     both sides are restricted to the shared viewpoints (floor, tour, column) of the scored real crops and the twin
     crops; on them, per model: the real macro-F1, the twin macro-F1 (same labels, floors, B, seed and draw rule) and
     real - twin with its paired interval and share of draws <= 0. The real score over all real columns is given as
     context only.
  floor progress error, per run, floor and tour: covered usable columns = columns with status captured and a usable
     pass-1 label. A covered column without a crop in that floor and tour is dropped and counted (this does not
     depend on the model). Every other covered column counts in both shares. Its reported state is the majority vote
     of its crops' predictions in that tour, where a missing or invalid prediction is a vote for "no state"; a tie
     splits the column equally among the tied options. The column's reported concrete weight is the share of
     concrete in that outcome: 1 for concrete, 0 for another class or for "no state" (an invalid answer is never
     reported as concrete, and abstaining is not rewarded by dropping the column), 1/2 for a concrete/formwork tie.
     Columns with no valid prediction at all are counted. error = |mean reported concrete weight - share of concrete
     among the true labels of the same columns|. Mean over the tours with a covered column, per run and floor; then
     mean over the model's seeds; "all floors" is the mean over floors.
  coverage, per floor and tour: share of the floor's sheet_k13 columns (51 per floor) with status captured; a column
     the tour does not list counts as not captured. Mean over tours per floor; "all floors" is the mean over floors.
     It does not depend on the model.
  Also: per run, per-class precision, recall, F1, support and confusion matrix; per model the confusion matrix
  summed over seeds and as seed means (rows: true class; columns: predicted class, then "no valid prediction") and
  per-class metrics pooled and as seed means; pass-1 vs pass-2 agreement (raw agreement and Cohen's kappa) over the
  columns of the evaluated floors labelled in both passes, over all five label values and over the columns both
  passes call a class, with the 5x5 table; excluded, unlabeled and crop-less column counts. The per-column table
  lists floor, column_id and the number of scored crops only, never a label (D11: course labels of the sealed K2LAB
  Kat_2 columns must not reach Claude column by column).

Outputs
  --out <name>.json: the result, with the sha256 of this file and of every input file read; and <name>.md beside it,
  a short markdown summary. Both are atomic writes (<path>.tmp, then os.replace). Nothing else is written.

API
  read_manifest(path, role, log, require_variant=True) -> (list[Crop], warnings)
  read_predictions(folder, role, log) -> ({(model, seed): PredRun}, warnings)
  read_labels(path, expected_pass, log) -> Labels
  read_tours(path, log) -> [(floor, tour, column_id, status)]
  read_sim_summary(path, log) -> {(arm, seed): Fraction}
  read_config(path, log) -> dict;  resolve_settings(config, bootstrap_b=, bootstrap_seed=, floors=) -> dict
      `log` is an optional list; each reader appends {role, path, sha256, bytes} of the bytes it parsed.
  expected_columns(floors, log) -> {floor: sorted floor-column ids}   (sheet_k13 via site_geom)
  select_variant(crops, variant) -> list[Crop];  check_variant_predictions(runs, all_crops, variant, role)
  check_tours(records, floors, expected) -> {(floor, tour): {column_id: status}}
  split_by_status(crops, table, floors, expected) -> (scored crops, {status: n excluded})
  pred_index(value) -> int;  confusion(true_idx, pred_idx) -> (3, 4) int array
  macro_f1(conf) -> Fraction | None;  macro_f1_batch(confs) -> float array;  class_metrics(conf, present) -> dict
  bootstrap_column_draws(n_columns, b, seed) -> iterator of index arrays
  bootstrap_macro_f1(column_class, counts_by_run, b, seed) -> {run: (b,) draws}
  percentile_interval(draws) -> [lo, hi]
  evaluate(crops, labels, runs, floors, b, seed, known_ids=None) -> Evaluation   (no I/O; the primary metric's core)
  summarize_models(evaluation, expected) -> ModelScores
  paired_differences(model_scores, pairs) -> dict
  hypothesis_h1(model_scores, sim) -> dict;  hypothesis_h2(model_scores, differences) -> dict
  tour_status_table(records, floors) -> {(floor, tour): {column_id: status}}
  floor_progress(table, labels, crops_by_ftc, preds) -> {(floor, tour): record}
  progress_summary(table, labels, crops, runs, model_scores, floors) -> dict
  coverage_summary(table, floors, expected) -> dict
  twin_fidelity(real_crops, labels, real_runs, floors, b, seed, twin_crops=, twin_runs=, real_all=, paths=) -> dict
  cohen_kappa(a, b, categories) -> dict;  label_agreement(pass1, pass2, floors) -> dict
  score(manifest, preds_dir, labels, tours, sim_summary, *, variant, labels_pass2, twin_preds_dir, twin_manifest,
        config, bootstrap_b, bootstrap_seed, floors) -> result dict
  render_markdown(result) -> str;  write_outputs(result, out_json) -> (json_path, md_path);  main(argv) -> int

CLI
  python -B scripts/cmp728/score.py --variant noise|zero --manifest M --preds-dir D --labels L [--labels-pass2 L2]
      --tours T --sim-summary S --out O.json [--config C] [--bootstrap-b B] [--bootstrap-seed SEED]
      [--floors F [F ...]] [--twin-preds-dir TD [--twin-manifest TM]]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np

SCRIPT = Path(__file__).resolve()
HERE = SCRIPT.parent
ROOT = SCRIPT.parents[2]                                  # project root: <root>/scripts/cmp728/score.py
if str(HERE) not in sys.path:                             # the shared modules (site_geom, croprule), as site_geom does
    sys.path.insert(0, str(HERE))
SHEET = "work/out/q7/k2acc/register/sheet_k13.json"       # the 51 targets (CONTRACTS 'Names'); read by croprule

CLASSES = ("starter_bars", "formwork", "concrete")       # index order fixed by CONTRACTS.md
K = len(CLASSES)
NO_PRED = K                                               # confusion column of a missing or invalid prediction
CONCRETE = CLASSES.index("concrete")
EXTRA_LABELS = ("mixed_unclear", "not_a_column")
LABEL_VALUES = CLASSES + EXTRA_LABELS
FLOORS = ("Kat_1", "Kat_2")                              # the registered real test (D1); Kat_3 is sim only
VARIANTS = ("noise", "zero")                              # D5: noise is the primary test, zero the sensitivity one
VARIANT_ROLE = {"noise": "primary test (localizer noise, D5)",
                "zero": "sensitivity analysis (zero pose noise, pre-declared in D5)"}
STATUSES = ("captured", "timeout", "unreachable", "not_accepted")
DEV_TAG = "DEVELOPMENT, agent labels (not the course test)"
COURSE_TAG = "course test, user labels"
ARMS = ("plain", "appearance", "clutter")
VLM = "vlm_qwen25vl7b"
CONSTANT = "constant_concrete"
EXPECTED_SEEDS: dict[str, tuple[int, ...]] = {"plain": (0, 1, 2), "appearance": (0, 1, 2), "clutter": (0, 1, 2),
                                              VLM: (0,), CONSTANT: (0,)}
DIFFERENCES = (("clutter", "plain"), ("clutter", VLM), ("appearance", "plain"), ("clutter", "appearance"))
H1_MIN_GAP = Fraction(1, 5)
TOUR_SEEDS = (0, 1, 2)                                    # CONTRACTS 'Names'
BOOT_B = 10000
BOOT_SEED = 0
BOOT_CHUNK = 500                                          # draws per block (bounds memory; results do not depend on it)
INTERVAL = (2.5, 97.5)
SNAP = 1e-12
CONFIG_KEYS = ("bootstrap_b", "bootstrap_seed", "floors")
MANIFEST_FIELDS = ("crop_id", "variant", "floor", "tour", "column_id", "view_item", "frame", "frame_path",
                   "noise_dx", "noise_dy", "noise_dpsi_deg", "x0", "y0", "x1", "y1", "crop_path", "sha256")  # v2
MANIFEST_REQUIRED = ("crop_id", "variant", "floor", "tour", "column_id")
TWIN_MANIFEST_REQUIRED = ("crop_id", "floor", "tour", "column_id")   # a twin manifest may lack the variant column
PRED_FIELDS = ("crop_id", "model", "seed", "pred", "p_starter_bars", "p_formwork", "p_concrete")
PRED_REQUIRED = ("crop_id", "model", "seed", "pred")
PRED_FILE = re.compile(r"^(?P<model>.+)_seed(?P<seed>[0-9]+)\.csv$")
_PRED_INDEX = {**{name: i for i, name in enumerate(CLASSES)}, **{str(i): i for i in range(K)}}

ColumnKey = tuple[str, str]                               # (floor, column_id)
RunKey = tuple[str, int]                                  # (model, seed)


@dataclass(frozen=True)
class Crop:
    crop_id: str
    floor: str
    tour: str
    column_id: str
    variant: str = ""                                     # "" only for a twin manifest without a variant column


@dataclass(frozen=True)
class Labels:
    by_column: dict[ColumnKey, str]                       # (floor, column_id) -> label
    n_items: int
    n_duplicate_items: int
    n_conflicting_columns: int
    labeler: str = "user"
    development_only: bool = False                        # True: agent labels for development scoring (D11)


@dataclass(frozen=True)
class PredRun:
    model: str
    seed: int
    path: Path | None
    preds: dict[str, str]                                 # crop_id -> pred as written


@dataclass
class Evaluation:
    columns: list[ColumnKey]                              # scored columns, sorted: the bootstrap's unit order
    column_class: np.ndarray                              # (n,) class index of each scored column
    column_crops: dict[ColumnKey, list[str]]              # crop ids of every column with crops on the floors
    present: list[int]                                    # class indices present among the scored columns
    data: dict                                            # counts (JSON-ready)
    runs: dict[RunKey, dict]                              # per run: counts, "confusion" (3x4), "macro_f1" (Fraction)
    draws: dict[RunKey, np.ndarray]                       # per run: (B,) bootstrap macro-F1


@dataclass
class ModelScores:
    table: dict[str, dict]                                # JSON-ready entry per model
    draws: dict[str, np.ndarray]                          # evaluated models: (B,) draws of the seed mean
    exact: dict[str, Fraction]                            # evaluated models: exact seed-mean macro-F1
    seed_exact: dict[str, dict[int, Fraction]]            # evaluated models: exact macro-F1 per seed used


# ------------------------------------------------------------------------------------------------ reading inputs
def _display_path(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def _read_text(path: Path, role: str, log: list | None) -> str:
    """The file's text (UTF-8, BOM dropped); its sha256 is logged from the very bytes that are parsed."""
    data = Path(path).read_bytes()
    if log is not None:
        log.append({"role": role, "path": _display_path(path), "sha256": hashlib.sha256(data).hexdigest(),
                    "bytes": len(data)})
    return data.decode("utf-8-sig")


def _csv_rows(text: str, required: Sequence[str], expected: Sequence[str], where: Path
              ) -> tuple[list[dict[str, str]], list[str]]:
    """Rows as {column: stripped text}, and the expected columns that are absent. A missing required column raises."""
    reader = csv.DictReader(io.StringIO(text, newline=""))
    header = [h.strip() for h in (reader.fieldnames or [])]
    if len(set(header)) != len(header):
        raise ValueError(f"{where}: repeated column names in the header")
    missing = [c for c in required if c not in header]
    if missing:
        raise ValueError(f"{where}: missing columns {missing}")
    reader.fieldnames = header
    rows = [{k: (v or "").strip() for k, v in row.items() if k is not None} for row in reader]
    return rows, [c for c in expected if c not in header]


def _key_text(value, what: str, where: str) -> str:
    """A key from JSON (floor, tour, column id) as text: a non-empty string, or an integer in decimal."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{where}: {what} must be a string or an integer, got {value!r}")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{where}: empty {what}")
    return text


def read_manifest(path: Path, role: str = "manifest", log: list | None = None, require_variant: bool = True
                  ) -> tuple[list[Crop], list[str]]:
    """The crops manifest (every variant): one Crop per row.

    crop_id is unique; crop_id, variant, floor, tour, column_id are non-empty; variant is noise or zero and crop_id
    starts with '<variant>_' (CONTRACTS v2), so a row cannot claim one variant and carry another's id. With
    require_variant=False (a twin manifest) the variant column may be absent; when present it is checked the same way.
    """
    path = Path(path)
    required = MANIFEST_REQUIRED if require_variant else TWIN_MANIFEST_REQUIRED
    rows, absent = _csv_rows(_read_text(path, role, log), required, MANIFEST_FIELDS, path)
    has_variant = "variant" not in absent                 # always True when it is required (else _csv_rows raised)
    crops: list[Crop] = []
    seen: set[str] = set()
    for i, row in enumerate(rows, start=1):
        if not all(row[k] for k in required):
            raise ValueError(f"{path}: data row {i}: empty {'/'.join(required)}")
        variant = row.get("variant", "") if has_variant else ""
        if has_variant:
            if variant not in VARIANTS:
                raise ValueError(f"{path}: data row {i}: variant must be one of {VARIANTS}, got {variant!r}")
            if not row["crop_id"].startswith(f"{variant}_"):
                raise ValueError(f"{path}: data row {i}: crop_id {row['crop_id']!r} does not start with "
                                 f"'{variant}_' (its variant)")
        if row["crop_id"] in seen:
            raise ValueError(f"{path}: crop_id {row['crop_id']!r} appears twice")
        seen.add(row["crop_id"])
        crops.append(Crop(row["crop_id"], row["floor"], row["tour"], row["column_id"], variant))
    notes = [f"{role}: {path.name} lacks the contract columns {absent} (not needed for scoring)"] if absent else []
    return crops, notes


def read_predictions(folder: Path, role: str = "predictions", log: list | None = None
                     ) -> tuple[dict[RunKey, PredRun], list[str]]:
    """Every <model>_seed<k>.csv in the folder, in name order. Other .csv files are ignored with a note."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"{folder}: not a folder")
    runs: dict[RunKey, PredRun] = {}
    notes: list[str] = []
    for path in sorted(folder.iterdir(), key=lambda p: p.name):
        if not path.is_file() or path.suffix.lower() != ".csv":
            continue
        match = PRED_FILE.match(path.name)
        if match is None:
            notes.append(f"{role}: ignored {path.name} (not <model>_seed<k>.csv)")
            continue
        model, seed = match["model"], int(match["seed"])
        if (model, seed) in runs:
            raise ValueError(f"{path}: a second file for {model} seed {seed}")
        rows, absent = _csv_rows(_read_text(path, f"{role}:{path.name}", log), PRED_REQUIRED, PRED_FIELDS, path)
        preds: dict[str, str] = {}
        for i, row in enumerate(rows, start=1):
            seed_text = row["seed"]
            if row["model"] != model or not seed_text.isdigit() or int(seed_text) != seed:
                raise ValueError(f"{path}: data row {i}: model/seed {row['model']!r}/{seed_text!r} do not match "
                                 f"the file name ({model!r}, {seed})")
            if not row["crop_id"]:
                raise ValueError(f"{path}: data row {i}: empty crop_id")
            if row["crop_id"] in preds:
                raise ValueError(f"{path}: crop_id {row['crop_id']!r} appears twice")
            preds[row["crop_id"]] = row["pred"]
        runs[(model, seed)] = PredRun(model, seed, path, preds)
        if absent:
            notes.append(f"{role}: {path.name} lacks the contract columns {absent} (not needed for scoring)")
    return runs, notes


def _latest(items: list[dict]) -> dict:
    """The item with the latest time (the later one in file order on a tie); the last one if times do not compare."""
    try:
        times = [datetime.fromisoformat(str(item["time"])) for item in items]
        return items[max(range(len(items)), key=lambda j: (times[j], j))]
    except (KeyError, TypeError, ValueError):
        return items[-1]


def read_labels(path: Path, expected_pass: int = 1, log: list | None = None) -> Labels:
    """A labels file of the given pass (see the module docstring for the checks and for duplicates).

    Decision (D11, D12 step 6): the PhD's agent labels are scored with this same frozen file for development, so a
    labeler other than "user" is accepted, but only from a file that declares "development_only": true; the flag is
    carried into the result, which is then marked development everywhere. Without the flag the labeler must be
    "user" (protocol rule 4). The flag must be a JSON boolean when present.
    """
    path = Path(path)
    doc = json.loads(_read_text(path, f"labels_pass{expected_pass}", log))
    if not isinstance(doc, dict) or not isinstance(doc.get("items"), list):
        raise ValueError(f"{path}: expected an object with an 'items' list")
    development = doc.get("development_only", False)
    if not isinstance(development, bool):
        raise ValueError(f"{path}: development_only must be true or false, got {development!r}")
    labeler = doc.get("labeler")
    if not isinstance(labeler, str) or not labeler.strip():
        raise ValueError(f"{path}: labeler must be a non-empty string, got {labeler!r}")
    if labeler != "user" and not development:
        raise ValueError(f"{path}: labeler must be 'user' (protocol rule 4), got {labeler!r}; agent labels are "
                         f"accepted only from a file marked \"development_only\": true")
    if str(doc.get("pass")) != str(expected_pass):
        raise ValueError(f"{path}: expected a pass-{expected_pass} file, got pass {doc.get('pass')!r}")
    groups: dict[ColumnKey, list[dict]] = defaultdict(list)
    for i, item in enumerate(doc["items"]):
        where = f"{path}: items[{i}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where}: not an object")
        key = (_key_text(item.get("floor"), "floor", where), _key_text(item.get("column_id"), "column_id", where))
        if item.get("label") not in LABEL_VALUES:
            raise ValueError(f"{where}: unknown label {item.get('label')!r}")
        groups[key].append(item)
    by_column: dict[ColumnKey, str] = {}
    n_duplicates = n_conflicts = 0
    for key in sorted(groups):
        items = groups[key]
        n_duplicates += len(items) - 1
        n_conflicts += len({item["label"] for item in items}) > 1
        by_column[key] = _latest(items)["label"]
    return Labels(by_column, len(doc["items"]), n_duplicates, n_conflicts, labeler, development)


def read_tours(path: Path, log: list | None = None) -> list[tuple[str, str, str, str]]:
    """Tour status records (floor, tour, column_id, status), from the flat or the nested form."""
    path = Path(path)
    doc = json.loads(_read_text(path, "tours", log))
    if not isinstance(doc, dict) or (("items" in doc) == ("tours" in doc)):
        raise ValueError(f"{path}: expected an object with either an 'items' list or a 'tours' list")
    records: list[tuple[str, str, str, object]] = []
    if "items" in doc:
        if not isinstance(doc["items"], list):
            raise ValueError(f"{path}: 'items' must be a list")
        for i, item in enumerate(doc["items"]):
            where = f"{path}: items[{i}]"
            if not isinstance(item, dict):
                raise ValueError(f"{where}: not an object")
            records.append((_key_text(item.get("floor"), "floor", where), _key_text(item.get("tour"), "tour", where),
                            _key_text(item.get("column_id"), "column_id", where), item.get("status")))
    else:
        if not isinstance(doc["tours"], list):
            raise ValueError(f"{path}: 'tours' must be a list")
        for i, tour in enumerate(doc["tours"]):
            where = f"{path}: tours[{i}]"
            if not isinstance(tour, dict) or not isinstance(tour.get("columns"), list):
                raise ValueError(f"{where}: expected an object with a 'columns' list")
            floor = _key_text(tour.get("floor"), "floor", where)
            tour_id = _key_text(tour.get("tour"), "tour", where)
            for j, col in enumerate(tour["columns"]):
                if not isinstance(col, dict):
                    raise ValueError(f"{where}.columns[{j}]: not an object")
                records.append((floor, tour_id, _key_text(col.get("column_id"), "column_id", f"{where}.columns[{j}]"),
                                col.get("status")))
    seen: set[tuple[str, str, str]] = set()
    for floor, tour_id, col, status in records:
        if status not in STATUSES:
            raise ValueError(f"{path}: {floor} tour {tour_id} column {col}: unknown status {status!r}")
        if (floor, tour_id, col) in seen:
            raise ValueError(f"{path}: {floor} tour {tour_id} column {col} is listed twice")
        seen.add((floor, tour_id, col))
    return [(f, t, c, str(s)) for f, t, c, s in records]


def read_sim_summary(path: Path, log: list | None = None) -> dict[RunKey, Fraction]:
    """{(arm, seed): held-out simulator macro-F1}, exactly as written in the JSON."""
    path = Path(path)
    doc = json.loads(_read_text(path, "sim_summary", log), parse_float=Decimal)
    if not isinstance(doc, dict) or not isinstance(doc.get("items"), list):
        raise ValueError(f"{path}: expected an object with an 'items' list")
    out: dict[RunKey, Fraction] = {}
    for i, item in enumerate(doc["items"]):
        where = f"{path}: items[{i}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where}: not an object")
        arm, seed, value = item.get("arm"), item.get("seed"), item.get("macro_f1")
        if not isinstance(arm, str) or not arm:
            raise ValueError(f"{where}: arm must be a non-empty string")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"{where}: seed must be an integer")
        if isinstance(value, bool) or not isinstance(value, (int, Decimal)):
            raise ValueError(f"{where}: macro_f1 must be a number")
        try:
            frac = Fraction(value)
        except (ValueError, OverflowError):
            raise ValueError(f"{where}: macro_f1 must be finite") from None
        if not 0 <= frac <= 1:
            raise ValueError(f"{where}: macro_f1 must lie in [0, 1]")
        if (arm, seed) in out:
            raise ValueError(f"{where}: {arm} seed {seed} appears twice")
        out[(arm, seed)] = frac
    return out


def read_config(path: Path, log: list | None = None) -> dict:
    """The scorer settings of a JSON or YAML config: the CONFIG_KEYS under "score", else at the top level."""
    path = Path(path)
    text = _read_text(path, "config", log)
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml                                       # PyYAML; needed only for a YAML config
        doc = yaml.safe_load(text)
    else:
        doc = json.loads(text)
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: expected a mapping")
    section = doc["score"] if "score" in doc else doc
    if not isinstance(section, dict):
        raise ValueError(f"{path}: 'score' must be a mapping")
    return {k: section[k] for k in CONFIG_KEYS if k in section}


def resolve_settings(config: Mapping | None = None, *, bootstrap_b: int | None = None,
                     bootstrap_seed: int | None = None, floors: Sequence[str] | None = None) -> dict:
    """Each setting from its explicit argument, else the config, else (only when no config is given) the default.

    A config that is given must state every setting an argument does not, so a config whose keys are misnamed or
    misplaced fails instead of silently falling back to the defaults. "source" records where each value came from.
    """
    explicit = {"bootstrap_b": bootstrap_b, "bootstrap_seed": bootstrap_seed, "floors": floors}
    defaults = {"bootstrap_b": BOOT_B, "bootstrap_seed": BOOT_SEED, "floors": list(FLOORS)}
    values, source = {}, {}
    for key in CONFIG_KEYS:
        if explicit[key] is not None:
            values[key], source[key] = explicit[key], "argument"
        elif config is not None and key in config:
            values[key], source[key] = config[key], "config"
        elif config is not None:
            raise ValueError(f"the config does not give {key} (at the top level or under 'score'), nor does an "
                             f"argument")
        else:
            values[key], source[key] = defaults[key], "default"
    b, seed, chosen = values["bootstrap_b"], values["bootstrap_seed"], values["floors"]
    if isinstance(b, bool) or not isinstance(b, int) or b < 1:
        raise ValueError(f"bootstrap_b must be an integer >= 1, got {b!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"bootstrap_seed must be an integer >= 0, got {seed!r}")
    if isinstance(chosen, str) or not isinstance(chosen, (list, tuple)):
        raise ValueError(f"floors must be a list of floor names, got {chosen!r}")
    chosen = list(chosen)
    if not chosen or any(f not in FLOORS for f in chosen) or len(set(chosen)) != len(chosen):
        raise ValueError(f"floors must be distinct names from {FLOORS} (Kat_3 has no accepted registration, D1), "
                         f"got {chosen!r}")
    return {"bootstrap_b": b, "bootstrap_seed": seed, "floors": chosen, "source": source}


# ------------------------------------------------------------------------------------------------ checking inputs
def expected_columns(floors: Sequence[str], log: list | None = None) -> dict[str, list[str]]:
    """{floor: sorted floor-column ids '<floor code>_<key>'} of the 51 sheet_k13 targets (CONTRACTS 'Names', D1).

    Keys come from site_geom.elements() (croprule's col_keys rule), floor codes from site_geom.FLOORS. The sha256 of
    sheet_k13.json and of the two code files that turn it into ids are logged with the inputs.
    """
    import site_geom                                      # imported here so that importing score.py reads nothing
    for role, path in (("column_list", ROOT / SHEET), ("code:site_geom.py", HERE / "site_geom.py"),
                       ("code:croprule.py", HERE / "croprule.py")):
        _read_text(path, role, log)
    keys = sorted(site_geom.elements())
    return {f: sorted(f"{site_geom.FLOORS[f]['code']}_{k}" for k in keys) for f in floors}


def select_variant(crops: Sequence[Crop], variant: str) -> list[Crop]:
    """The crops of one variant (noise = the primary test, zero = the D5 sensitivity analysis), in manifest order."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    return [c for c in crops if c.variant == variant]


def check_variant_predictions(runs: Mapping[RunKey, "PredRun"], all_crops: Sequence[Crop], variant: str,
                              role: str) -> None:
    """Refuse a prediction file that holds a crop id of the other variant (its manifest row or its prefix).

    A folder of the wrong variant would otherwise score every crop as missing, silently.
    """
    others = {c.crop_id for c in all_crops if c.variant and c.variant != variant}
    prefixes = tuple(f"{v}_" for v in VARIANTS if v != variant)
    for (model, seed), run in sorted(runs.items()):
        bad = sorted(i for i in run.preds if i in others or i.startswith(prefixes))
        if bad:
            raise ValueError(f"{role}: {model} seed {seed} holds {len(bad)} crop ids of another variant than "
                             f"{variant!r} (e.g. {bad[0]!r}); give the folder preds/{variant}/")


def check_tours(records: Sequence[tuple[str, str, str, str]], floors: Sequence[str],
                expected: Mapping[str, Sequence[str]]) -> dict[tuple[str, str], dict[str, str]]:
    """The status table of the evaluated floors, after checking the records against the column list.

    A floor other than Kat_1/Kat_2 is an error (e.g. a PhD floor code '1d'), and so is a listed column id of an
    evaluated floor that is not one of its sheet_k13 floor-column ids (e.g. a bare key).
    """
    unknown_floors = sorted({f for f, _, _, _ in records if f not in FLOORS})
    if unknown_floors:
        raise ValueError(f"tours: unknown floor names {unknown_floors} (expected names from {FLOORS})")
    table = tour_status_table(records, floors)
    for (floor, tour), status in table.items():
        allowed = set(expected[floor])
        unknown = sorted(c for c in status if c not in allowed)
        if unknown:
            raise ValueError(f"tours: {floor} tour {tour} lists {len(unknown)} column ids that are not floor-columns "
                             f"of sheet_k13 (e.g. {unknown[0]!r}; expected ids like {sorted(allowed)[0]!r})")
    return table


def split_by_status(crops: Sequence[Crop], table: Mapping[tuple[str, str], Mapping[str, str]],
                    floors: Sequence[str], expected: Mapping[str, Sequence[str]]
                    ) -> tuple[list[Crop], dict[str, dict[str, int]]]:
    """The crops to score (status captured), and the excluded ones counted per floor and status.

    Decision: the metric is defined on the frame of each accepted viewpoint, so a crop of a column that was not
    captured in its tour is excluded and counted (it means an upstream error, but excluding it gives the numbers a
    corrected pipeline would give, without any model-dependent choice). Structural mismatches are errors: a crop on a
    floor other than Kat_1/Kat_2, a crop whose column id is not a sheet_k13 floor-column, a crop whose (floor, tour)
    the tours file omits, or a crop whose column its tour does not list. Crops of floors not evaluated are skipped.
    """
    scored: list[Crop] = []
    excluded = {f: dict.fromkeys(STATUSES[1:], 0) for f in floors}
    for crop in crops:
        if crop.floor not in FLOORS:
            raise ValueError(f"manifest: crop {crop.crop_id!r} has the unknown floor {crop.floor!r} (expected "
                             f"names from {FLOORS})")
        if crop.floor not in floors:
            continue
        if crop.column_id not in expected[crop.floor]:
            raise ValueError(f"manifest: crop {crop.crop_id!r} has column id {crop.column_id!r}, not a floor-column "
                             f"of sheet_k13 on {crop.floor}")
        status = table.get((crop.floor, crop.tour))
        if status is None:
            raise ValueError(f"tours: crop {crop.crop_id!r} is of {crop.floor} tour {crop.tour}, which the tours "
                             f"file does not list")
        if crop.column_id not in status:
            raise ValueError(f"tours: crop {crop.crop_id!r} is of column {crop.column_id}, which {crop.floor} tour "
                             f"{crop.tour} does not list")
        if status[crop.column_id] == "captured":
            scored.append(crop)
        else:
            excluded[crop.floor][status[crop.column_id]] += 1
    return scored, excluded


def constant_run(crops: Sequence[Crop]) -> dict[str, str]:
    """D10's baseline: 'concrete' for every crop (built by the scorer when no file gives it; no module writes one)."""
    return {c.crop_id: "concrete" for c in crops}


# ------------------------------------------------------------------------------------------------ metrics
def pred_index(value: str) -> int:
    """Class index of a written prediction (a class name or "0"/"1"/"2"); NO_PRED for anything else."""
    return _PRED_INDEX.get(str(value).strip(), NO_PRED)


def confusion(true_idx: Sequence[int], pred_idx: Sequence[int]) -> np.ndarray:
    """(3, 4) counts: rows the true class, columns the predicted class and then NO_PRED."""
    t = np.asarray(true_idx, dtype=np.int64)
    p = np.asarray(pred_idx, dtype=np.int64)
    if t.shape != p.shape or (t.size and (t.min() < 0 or t.max() >= K or p.min() < 0 or p.max() > NO_PRED)):
        raise ValueError("true indices must lie in 0..2 and predicted ones in 0..3, with equal lengths")
    conf = np.zeros((K, K + 1), dtype=np.int64)
    np.add.at(conf, (t, p), 1)
    return conf


def macro_f1(conf: np.ndarray) -> Fraction | None:
    """Exact macro-F1 of a (3, 4) confusion matrix over the classes with support; None if there is none."""
    conf = np.asarray(conf)
    present = [c for c in range(K) if conf[c].sum() > 0]
    if not present:
        return None
    total = sum((Fraction(2 * int(conf[c, c]), int(conf[c].sum()) + int(conf[:, c].sum())) for c in present),
                Fraction(0))
    return total / len(present)


def macro_f1_batch(conf: np.ndarray) -> np.ndarray:
    """Float macro-F1 of a stack (..., 3, 4) of confusion matrices, each over its own present classes (NaN if none)."""
    conf = np.asarray(conf, dtype=np.float64)
    tp = np.diagonal(conf[..., :K], axis1=-2, axis2=-1)
    support = conf.sum(axis=-1)                           # TP + FN
    predicted = conf[..., :K].sum(axis=-2)                # TP + FP
    present = support > 0
    f1 = np.divide(2.0 * tp, support + predicted, out=np.zeros(tp.shape), where=present)
    n_present = present.sum(axis=-1)
    return np.divide(f1.sum(axis=-1), n_present, out=np.full(n_present.shape, np.nan), where=n_present > 0)


def _ratio(a: int, b: int) -> float | None:
    return None if b == 0 else a / b


def class_metrics(conf: np.ndarray, present: Sequence[int]) -> dict[str, dict]:
    """Per class: support, predicted, TP, precision, recall, F1 (None when undefined), averaged (in the macro mean)."""
    conf = np.asarray(conf)
    out = {}
    for c, name in enumerate(CLASSES):
        tp, support, predicted = int(conf[c, c]), int(conf[c].sum()), int(conf[:, c].sum())
        out[name] = {"support": support, "predicted": predicted, "tp": tp, "precision": _ratio(tp, predicted),
                     "recall": _ratio(tp, support), "f1": _ratio(2 * tp, support + predicted),
                     "averaged": c in present}
    return out


def bootstrap_column_draws(n_columns: int, b: int, seed: int) -> Iterator[np.ndarray]:
    """The b resamples: each n_columns column indices drawn with replacement. Draw i depends on (n_columns, seed, i)."""
    if n_columns < 1:
        raise ValueError("the bootstrap needs at least one column")
    rng = np.random.default_rng(seed)
    for _ in range(b):
        yield rng.integers(0, n_columns, size=n_columns)


def bootstrap_macro_f1(column_class: np.ndarray, counts_by_run: Mapping, b: int, seed: int) -> dict:
    """Bootstrap macro-F1 draws of every run on the same column resamples.

    column_class: (n,) class index per column. counts_by_run: {run: (n, 4) counts of each column's crop predictions
    (classes, then NO_PRED)}. Returns {run: (b,) float array}.
    """
    column_class = np.asarray(column_class, dtype=np.int64)
    n = len(column_class)
    onehot = np.eye(K)[column_class]                      # (n, 3)
    design = {key: (onehot[:, :, None] * np.asarray(counts, dtype=np.float64)[:, None, :]).reshape(n, K * (K + 1))
              for key, counts in counts_by_run.items()}
    out = {key: np.empty(b, dtype=np.float64) for key in design}
    if not design:
        return out
    draws = bootstrap_column_draws(n, b, seed)
    done = 0
    while done < b:
        m = min(BOOT_CHUNK, b - done)
        weights = np.empty((m, n), dtype=np.float64)      # how often each column is drawn (exact small integers)
        for i in range(m):
            weights[i] = np.bincount(next(draws), minlength=n)
        for key, a in design.items():
            out[key][done:done + m] = macro_f1_batch((weights @ a).reshape(m, K, K + 1))
        done += m
    return out


def percentile_interval(draws: np.ndarray) -> list[float]:
    lo, hi = np.percentile(np.asarray(draws, dtype=np.float64), INTERVAL)
    return [float(lo), float(hi)]


def _snap(d: np.ndarray) -> np.ndarray:
    return np.where(np.abs(d) < SNAP, 0.0, d)


# ------------------------------------------------------------------------------------------------ primary metric
def _data_summary(n_manifest: int, labels: Mapping[ColumnKey, str], column_crops: Mapping[ColumnKey, list[str]],
                  columns: Sequence[ColumnKey], floors: Sequence[str]) -> dict:
    per_floor = {f: {"scored_columns": 0, "scored_crops": 0, "excluded_columns": dict.fromkeys(EXTRA_LABELS, 0),
                     "excluded_crops": dict.fromkeys(EXTRA_LABELS, 0), "unlabeled_columns": 0, "unlabeled_crops": 0}
                 for f in floors}
    for key in sorted(column_crops):
        n, label, pf = len(column_crops[key]), labels.get(key), per_floor[key[0]]
        if label in CLASSES:
            pf["scored_columns"] += 1
            pf["scored_crops"] += n
        elif label is None:
            pf["unlabeled_columns"] += 1
            pf["unlabeled_crops"] += n
        else:
            pf["excluded_columns"][label] += 1
            pf["excluded_crops"][label] += n
    without_crops = dict.fromkeys(LABEL_VALUES, 0)
    for key, label in labels.items():
        if key[0] in per_floor and key not in column_crops:
            without_crops[label] += 1
    class_columns, class_crops = dict.fromkeys(CLASSES, 0), dict.fromkeys(CLASSES, 0)
    for key in columns:
        class_columns[labels[key]] += 1
        class_crops[labels[key]] += len(column_crops[key])
    return {
        "n_manifest_crops": n_manifest,
        "n_crops_on_evaluated_floors": sum(len(v) for v in column_crops.values()),
        "n_scored_columns": len(columns),
        "n_scored_crops": sum(class_crops.values()),
        "classes_present": [c for c in CLASSES if class_columns[c] > 0],
        "scored_columns_per_class": class_columns,
        "scored_crops_per_class": class_crops,
        "excluded_columns": {x: sum(pf["excluded_columns"][x] for pf in per_floor.values()) for x in EXTRA_LABELS},
        "excluded_crops": {x: sum(pf["excluded_crops"][x] for pf in per_floor.values()) for x in EXTRA_LABELS},
        "unlabeled_columns": sum(pf["unlabeled_columns"] for pf in per_floor.values()),
        "unlabeled_crops": sum(pf["unlabeled_crops"] for pf in per_floor.values()),
        "labeled_columns_without_crops": without_crops,
        "per_floor": per_floor,
        # floor, column id and number of scored crops; never the label (D11: no column-level course labels)
        "scored_column_table": [[f, c, len(column_crops[(f, c)])] for f, c in columns],
    }


def evaluate(crops: Sequence[Crop], labels: Mapping[ColumnKey, str], runs: Mapping[RunKey, Mapping[str, str]],
             floors: Sequence[str], b: int = BOOT_B, seed: int = BOOT_SEED,
             known_ids: set[str] | None = None) -> Evaluation:
    """The primary metric of every run: confusion, exact macro-F1 and bootstrap draws (see the module docstring).

    labels: pass-1 {(floor, column_id): label}; runs: {(model, seed): {crop_id: pred as written}}. crops are the crops
    to score; known_ids (default: their ids) are the manifest ids a prediction may name without being counted as
    "not in the manifest" (e.g. crops excluded by their tour status).
    """
    floor_set = set(floors)
    column_crops: dict[ColumnKey, list[str]] = defaultdict(list)
    for crop in crops:
        if crop.floor in floor_set:
            column_crops[(crop.floor, crop.column_id)].append(crop.crop_id)
    column_crops = dict(column_crops)
    columns = sorted(k for k in column_crops if labels.get(k) in CLASSES)
    column_class = np.array([CLASSES.index(labels[k]) for k in columns], dtype=np.int64)
    present = sorted(set(column_class.tolist()))
    manifest_ids = {crop.crop_id for crop in crops} if known_ids is None else set(known_ids)
    run_out: dict[RunKey, dict] = {}
    counts_by_run: dict[RunKey, np.ndarray] = {}
    for key in sorted(runs):
        preds = runs[key]
        counts = np.zeros((len(columns), K + 1), dtype=np.int64)
        n_missing = n_invalid = 0
        for j, col in enumerate(columns):
            for crop_id in column_crops[col]:
                raw = preds.get(crop_id)
                p = NO_PRED if raw is None else pred_index(raw)
                n_missing += raw is None
                n_invalid += raw is not None and p == NO_PRED
                counts[j, p] += 1
        conf = np.zeros((K, K + 1), dtype=np.int64)
        np.add.at(conf, column_class, counts)
        run_out[key] = {"n_predictions": len(preds), "n_scored_crops": int(counts.sum()), "n_missing": n_missing,
                        "n_invalid": n_invalid, "n_not_in_manifest": len(set(preds) - manifest_ids),
                        "confusion": conf, "macro_f1": macro_f1(conf)}
        counts_by_run[key] = counts
    draws = bootstrap_macro_f1(column_class, counts_by_run, b, seed) if columns else {}
    data = _data_summary(len(crops), labels, column_crops, columns, floors)
    return Evaluation(columns, column_class, column_crops, present, data, run_out, draws)


def _seed_mean_class_metrics(per_seed: list[dict]) -> dict:
    out = {}
    for name in CLASSES:
        rows = [m[name] for m in per_seed]
        rec = {"support": rows[0]["support"], "averaged": rows[0]["averaged"],
               "predicted": sum(r["predicted"] for r in rows) / len(rows)}
        for metric in ("precision", "recall", "f1"):
            values = [r[metric] for r in rows]
            rec[metric] = None if any(v is None for v in values) else sum(values) / len(values)
        out[name] = rec
    return out


def summarize_models(ev: Evaluation, expected: Mapping[str, Sequence[int]] = EXPECTED_SEEDS) -> ModelScores:
    """Per model: the seed mean (exact and float), its interval, per-seed values and intervals, confusion matrices."""
    found: dict[str, list[int]] = defaultdict(list)
    for model, seed in ev.runs:
        found[model].append(seed)
    names = list(expected) + sorted(m for m in found if m not in expected)
    ms = ModelScores({}, {}, {}, {})
    for name in names:
        have = sorted(found.get(name, []))
        if name in expected:
            seeds = [s for s in expected[name] if s in have]
            missing = [s for s in expected[name] if s not in have]
            extra = [s for s in have if s not in expected[name]]
        else:
            seeds, missing, extra = have, [], []
        entry: dict = {"pre_registered": name in expected, "seeds": seeds, "missing_seeds": missing,
                       "extra_seeds": extra, "complete": bool(seeds) and not missing}
        ms.table[name] = entry
        if not seeds:
            entry.update(status="not evaluable", reason="no prediction file for a pre-registered seed")
            continue
        values = [ev.runs[(name, s)]["macro_f1"] for s in seeds]
        if any(v is None for v in values):
            entry.update(status="not evaluable", reason="no scored column on the evaluated floors")
            continue
        mean = sum(values, Fraction(0)) / len(values)
        draws = np.mean(np.stack([ev.draws[(name, s)] for s in seeds]), axis=0)
        conf_sum = np.sum([ev.runs[(name, s)]["confusion"] for s in seeds], axis=0)
        entry.update(
            status="evaluated", macro_f1=float(mean), macro_f1_exact=str(mean), ci95=percentile_interval(draws),
            per_seed={str(s): float(v) for s, v in zip(seeds, values)},
            per_seed_ci95={str(s): percentile_interval(ev.draws[(name, s)]) for s in seeds},
            confusion_sum=conf_sum.tolist(), confusion_seed_mean=(conf_sum / len(seeds)).tolist(),
            per_class_pooled=class_metrics(conf_sum, ev.present),
            per_class_seed_mean=_seed_mean_class_metrics(
                [class_metrics(ev.runs[(name, s)]["confusion"], ev.present) for s in seeds]))
        ms.draws[name], ms.exact[name] = draws, mean
        ms.seed_exact[name] = dict(zip(seeds, values))
    return ms


def paired_differences(ms: ModelScores, pairs: Sequence[tuple[str, str]] = DIFFERENCES) -> dict:
    """Paired bootstrap differences a - b of seed means: point value, 95% interval, share of draws <= 0."""
    out = {}
    for a, b in pairs:
        name = f"{a}-{b}"
        lacking = [m for m in (a, b) if m not in ms.exact]
        if lacking:
            out[name] = {"status": "not evaluable", "reason": f"not evaluated: {', '.join(lacking)}"}
            continue
        d = _snap(ms.draws[a] - ms.draws[b])
        value = ms.exact[a] - ms.exact[b]
        out[name] = {"status": "evaluated", "complete": ms.table[a]["complete"] and ms.table[b]["complete"],
                     "value": float(value), "value_exact": str(value), "ci95": percentile_interval(d),
                     "share_draws_le_0": float(np.mean(d <= 0))}
    return out


def _incomplete(ms: ModelScores, names: Sequence[str]) -> list[str]:
    return [m for m in names if m not in ms.exact or not ms.table[m]["complete"]]


def hypothesis_h1(ms: ModelScores, sim: Mapping[RunKey, Fraction]) -> dict:
    """H1: mean_sim(plain) - mean_real(plain) >= 0.20 (exact point rule), with the gap's interval, sim held fixed."""
    seeds = EXPECTED_SEEDS["plain"]
    out: dict = {"rule": "holds iff the seed-mean held-out simulator macro-F1 of plain minus its seed-mean real "
                         "macro-F1 is >= 0.20 (point rule, exact)", "min_gap": float(H1_MIN_GAP)}
    if _incomplete(ms, ["plain"]):
        entry = ms.table.get("plain", {})
        reason = entry.get("reason") or f"plain lacks the pre-registered seeds {entry.get('missing_seeds')}"
        return {**out, "verdict": "not evaluable", "reason": f"real predictions: {reason}"}
    missing = [s for s in seeds if ("plain", s) not in sim]
    if missing:
        return {**out, "verdict": "not evaluable", "reason": f"the sim summary lacks plain seeds {missing}"}
    sim_mean = sum((sim[("plain", s)] for s in seeds), Fraction(0)) / len(seeds)
    real_mean = ms.exact["plain"]
    gap = sim_mean - real_mean
    per_seed = {str(s): {"sim": float(sim[("plain", s)]), "real": float(ms.seed_exact["plain"][s]),
                         "gap": float(sim[("plain", s)] - ms.seed_exact["plain"][s])} for s in seeds}
    return {**out, "verdict": "holds" if gap >= H1_MIN_GAP else "does not hold", "gap": float(gap),
            "gap_exact": str(gap), "gap_ci95_sim_fixed": percentile_interval(float(sim_mean) - ms.draws["plain"]),
            "sim_macro_f1_mean": float(sim_mean), "real_macro_f1_mean": float(real_mean),
            "real_macro_f1_ci95": ms.table["plain"]["ci95"], "per_seed": per_seed}


def hypothesis_h2(ms: ModelScores, differences: Mapping[str, dict]) -> dict:
    """H2: clutter > plain and clutter > VLM (exact seed means) and both differences' 95% intervals above zero."""
    out: dict = {"rule": "holds iff clutter's seed-mean macro-F1 exceeds plain's and the VLM's and the 95% "
                         "intervals of clutter-plain and clutter-vlm both lie above zero"}
    lacking = _incomplete(ms, ["clutter", "plain", VLM])
    if lacking:
        return {**out, "verdict": "not evaluable", "reason": f"not complete: {', '.join(lacking)}"}
    cp, cv = differences["clutter-plain"], differences[f"clutter-{VLM}"]
    point = ms.exact["clutter"] > ms.exact["plain"] and ms.exact["clutter"] > ms.exact[VLM]
    interval = cp["ci95"][0] > 0 and cv["ci95"][0] > 0
    return {**out, "verdict": "holds" if point and interval else "does not hold", "point_rule_met": point,
            "interval_rule_met": interval, "clutter": ms.table["clutter"]["macro_f1"],
            "plain": ms.table["plain"]["macro_f1"], "vlm": ms.table[VLM]["macro_f1"],
            "clutter-plain": {k: cp[k] for k in ("value", "ci95", "share_draws_le_0")},
            "clutter-vlm": {k: cv[k] for k in ("value", "ci95", "share_draws_le_0")}}


def sim_to_real(ms: ModelScores, sim: Mapping[RunKey, Fraction]) -> dict:
    """Per arm: seed means of the held-out simulator and the real macro-F1 and their gap (points; H1 uses plain)."""
    out = {}
    for arm in ARMS:
        seeds = EXPECTED_SEEDS[arm]
        if arm not in ms.exact or not all((arm, s) in sim for s in seeds):
            out[arm] = None
            continue
        sim_mean = sum((sim[(arm, s)] for s in seeds), Fraction(0)) / len(seeds)
        out[arm] = {"sim": float(sim_mean), "real": float(ms.exact[arm]), "gap": float(sim_mean - ms.exact[arm]),
                    "real_complete": ms.table[arm]["complete"]}
    return out


# ------------------------------------------------------------------------------------------------ secondary metrics
def tour_status_table(records: Sequence[tuple[str, str, str, str]], floors: Sequence[str]
                      ) -> dict[tuple[str, str], dict[str, str]]:
    """{(floor, tour): {column_id: status}} for the evaluated floors."""
    table: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for floor, tour, col, status in records:
        if floor in floors:
            table[(floor, tour)][col] = status
    return {k: dict(sorted(v.items())) for k, v in sorted(table.items())}


def floor_progress(table: Mapping[tuple[str, str], Mapping[str, str]], labels: Mapping[ColumnKey, str],
                   crops_by_ftc: Mapping[tuple[str, str, str], Sequence[str]], preds: Mapping[str, str]
                   ) -> dict[tuple[str, str], dict]:
    """Floor progress error of one run per (floor, tour); crops_by_ftc: {(floor, tour, column_id): crop ids}.

    Decision (D9, the spec: an invalid answer is wrong and a positive for no class): a covered column whose crops
    have only missing or invalid predictions stays in both shares with reported concrete weight 0, so abstaining is
    never better than answering. A missing or invalid prediction is a vote for "no state" (NO_PRED) in the column's
    majority vote; a tie splits the column equally among the tied options. Only a covered column without any crop
    in that tour is dropped (counted; it does not depend on the model).
    """
    out = {}
    for (floor, tour), status in table.items():
        covered = [c for c, s in status.items() if s == "captured" and labels.get((floor, c)) in CLASSES]
        reported: list[Fraction] = []
        true: list[Fraction] = []
        no_crops = no_pred = 0
        for col in covered:
            ids = crops_by_ftc.get((floor, tour, col), [])
            if not ids:
                no_crops += 1
                continue
            votes = Counter(pred_index(preds[i]) if i in preds else NO_PRED for i in ids)
            no_pred += all(p == NO_PRED for p in votes)
            top = max(votes.values())
            winners = [k for k, v in votes.items() if v == top]
            reported.append(Fraction(1, len(winners)) if CONCRETE in winners else Fraction(0))
            true.append(Fraction(int(labels[(floor, col)] == "concrete")))
        rec: dict = {"n_captured_usable": len(covered), "n_columns": len(reported), "n_without_crops": no_crops,
                     "n_without_valid_prediction": no_pred, "reported_concrete_share": None,
                     "true_concrete_share": None, "error": None}
        if reported:
            rs, ts = sum(reported) / len(reported), sum(true) / len(true)
            rec.update(reported_concrete_share=float(rs), true_concrete_share=float(ts), error=float(abs(rs - ts)))
        out[(floor, tour)] = rec
    return out


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def progress_summary(table: Mapping[tuple[str, str], Mapping[str, str]], labels: Mapping[ColumnKey, str],
                     crops: Sequence[Crop], runs: Mapping[RunKey, Mapping[str, str]], ms: ModelScores,
                     floors: Sequence[str]) -> dict:
    """Per evaluated model: floor progress error per floor (mean over tours, then seeds), all floors, per seed."""
    crops_by_ftc: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for crop in crops:
        crops_by_ftc[(crop.floor, crop.tour, crop.column_id)].append(crop.crop_id)
    out = {}
    for name, entry in ms.table.items():
        if entry.get("status") != "evaluated":
            continue
        seed_floor: dict[str, list[float]] = {f: [] for f in floors}
        per_seed = {}
        for s in entry["seeds"]:
            per_tour = floor_progress(table, labels, crops_by_ftc, runs[(name, s)])
            nested: dict[str, dict] = {f: {} for f in floors}
            for (floor, tour), rec in per_tour.items():
                nested[floor][tour] = rec
            for f in floors:
                value = _mean([r["error"] for r in nested[f].values() if r["error"] is not None])
                if value is not None:
                    seed_floor[f].append(value)
            per_seed[str(s)] = nested
        per_floor = {f: _mean(seed_floor[f]) for f in floors}
        out[name] = {"per_floor": per_floor, "all_floors": _mean([v for v in per_floor.values() if v is not None]),
                     "complete": entry["complete"], "per_seed": per_seed}
    return {"status": "evaluated" if out else "not evaluable", "models": out}


def coverage_summary(table: Mapping[tuple[str, str], Mapping[str, str]], floors: Sequence[str],
                     expected: Mapping[str, Sequence[str]]) -> dict:
    """Coverage per floor and tour: share of the floor's sheet_k13 columns captured; mean over tours and floors.

    Decision: the denominator is the floor's column list (51 sheet_k13 targets, D1), not whatever the tours file
    lists, so a file that lists only the captured columns cannot give coverage 1. A listed id outside the list is an
    error (check_tours); a column of the list that the tour does not list counts as not captured ("not_listed").
    """
    per_floor = {}
    for f in floors:
        allowed = list(expected[f])
        tours = {}
        for (floor, tour), status in table.items():
            if floor == f:
                counts = Counter(status.get(c, "not_listed") for c in allowed)
                tours[tour] = {"n_columns": len(allowed),
                               "status_counts": {s: counts.get(s, 0) for s in STATUSES + ("not_listed",)},
                               "coverage": counts.get("captured", 0) / len(allowed)}
        per_floor[f] = {"per_tour": tours, "mean_over_tours": _mean([r["coverage"] for r in tours.values()])}
    floor_means = [r["mean_over_tours"] for r in per_floor.values() if r["mean_over_tours"] is not None]
    return {"status": "evaluated" if floor_means else "not evaluable", "per_floor": per_floor,
            "all_floors": _mean(floor_means)}


def _tour_notes(table: Mapping[tuple[str, str], Mapping[str, str]], floors: Sequence[str],
                expected: Mapping[str, Sequence[str]]) -> list[str]:
    """Warnings about the tours file that do not stop the scoring (errors are raised by check_tours/split_by_status)."""
    notes = []
    for f in floors:
        tours = sorted(t for (floor, t) in table if floor == f)
        if not tours:
            notes.append(f"tours: no tour is listed for {f}")
            continue
        if tours != sorted(str(s) for s in TOUR_SEEDS):
            notes.append(f"tours: {f} lists the tours {tours}, not the pre-registered tour seeds "
                         f"{list(TOUR_SEEDS)}")
        for t in tours:
            missing = [c for c in expected[f] if c not in table[(f, t)]]
            if missing:
                notes.append(f"tours: {f} tour {t} does not list {len(missing)} of the {len(expected[f])} sheet_k13 "
                             f"columns (counted as not captured)")
    return notes


def cohen_kappa(a: Sequence[str], b: Sequence[str], categories: Sequence[str]) -> dict:
    """Raw agreement and Cohen's kappa of two labelings of the same items (kappa None if expected agreement is 1)."""
    if len(a) != len(b):
        raise ValueError("the two labelings must have the same length")
    unknown = (set(a) | set(b)) - set(categories)
    if unknown:
        raise ValueError(f"values outside the categories: {sorted(unknown)}")
    n = len(a)
    if n == 0:
        return {"n": 0, "raw_agreement": None, "expected_agreement": None, "kappa": None}
    po = Fraction(sum(x == y for x, y in zip(a, b)), n)
    ca, cb = Counter(a), Counter(b)
    pe = Fraction(sum(ca[c] * cb[c] for c in categories), n * n)
    kappa = None if pe == 1 else (po - pe) / (1 - pe)
    return {"n": n, "raw_agreement": float(po), "expected_agreement": float(pe),
            "kappa": None if kappa is None else float(kappa)}


def label_agreement(pass1: Labels, pass2: Labels | None, floors: Sequence[str]) -> dict:
    """Pass 1 vs pass 2 over the columns of the evaluated floors labelled in both passes."""
    if pass2 is None:
        return {"status": "not evaluable", "reason": "no pass-2 labels given"}
    k1 = {k for k in pass1.by_column if k[0] in floors}
    k2 = {k for k in pass2.by_column if k[0] in floors}
    both = sorted(k1 & k2)
    if not both:
        return {"status": "not evaluable", "reason": "no column of the evaluated floors is labelled in both passes",
                "n_only_pass1": len(k1), "n_only_pass2": len(k2)}
    a = [pass1.by_column[k] for k in both]
    b = [pass2.by_column[k] for k in both]
    classes = [(x, y) for x, y in zip(a, b) if x in CLASSES and y in CLASSES]
    table = [[sum(x == r and y == c for x, y in zip(a, b)) for c in LABEL_VALUES] for r in LABEL_VALUES]
    return {"status": "evaluated", "n_columns": len(both), "n_only_pass1": len(k1 - k2), "n_only_pass2": len(k2 - k1),
            "all_label_values": cohen_kappa(a, b, LABEL_VALUES),
            "classes_only": cohen_kappa([x for x, _ in classes], [y for _, y in classes], CLASSES),
            "table": {"rows_pass1": list(LABEL_VALUES), "columns_pass2": list(LABEL_VALUES), "counts": table},
            "n_changed_usability": sum((x in CLASSES) != (y in CLASSES) for x, y in zip(a, b))}


# ------------------------------------------------------------------------------------------------ assembling
def _runs_table(ev: Evaluation, paths: Mapping[RunKey, Path | None]) -> dict:
    out = {}
    for (model, seed), r in sorted(ev.runs.items()):
        exact = r["macro_f1"]
        out[f"{model}_seed{seed}"] = {
            "model": model, "seed": seed,
            "file": None if paths.get((model, seed)) is None else _display_path(paths[(model, seed)]),
            **{k: r[k] for k in ("n_predictions", "n_scored_crops", "n_missing", "n_invalid", "n_not_in_manifest")},
            "macro_f1": None if exact is None else float(exact), "macro_f1_exact": None if exact is None else str(exact),
            "ci95": percentile_interval(ev.draws[(model, seed)]) if (model, seed) in ev.draws else None,
            "per_class": class_metrics(r["confusion"], ev.present), "confusion": r["confusion"].tolist()}
    return out


def _run_warnings(ev: Evaluation, ms: ModelScores, role: str) -> list[str]:
    out = []
    for name, entry in ms.table.items():
        if not entry["pre_registered"]:
            out.append(f"{role}: {name} is not a pre-registered model; scored as an extra, in no hypothesis")
        if entry["missing_seeds"]:
            out.append(f"{role}: no file for {name} seed(s) {entry['missing_seeds']}")
        if entry["extra_seeds"]:
            out.append(f"{role}: {name} seed(s) {entry['extra_seeds']} are not pre-registered; scored, not averaged")
    for (model, seed), r in sorted(ev.runs.items()):
        for field, text in (("n_missing", "scored crops have no prediction (counted as errors)"),
                            ("n_invalid", "scored crops have an invalid prediction (counted as errors)"),
                            ("n_not_in_manifest", "predictions are of crop ids not in the manifest (ignored)")):
            if r[field]:
                out.append(f"{role}: {model} seed {seed}: {r[field]} {text}")
    return out


def _viewpoint(crop: Crop) -> tuple[str, str, str]:
    return crop.floor, crop.tour, crop.column_id


def twin_fidelity(real_crops: Sequence[Crop], labels: Mapping[ColumnKey, str],
                  real_runs: Mapping[RunKey, Mapping[str, str]], floors: Sequence[str], b: int, seed: int, *,
                  twin_crops: Sequence[Crop] | None = None, twin_runs: Mapping[RunKey, Mapping[str, str]] | None = None,
                  real_all: ModelScores | None = None, paths: Mapping[RunKey, Path | None] | None = None,
                  twin_known_ids: set[str] | None = None) -> dict:
    """Twin fidelity at the same viewpoints: real and twin macro-F1 on the shared viewpoints, and real - twin.

    Decision: the proposal defines twin fidelity at the same viewpoints, so both sides are restricted to the
    viewpoints (floor, tour, column) that the scored real crops and the twin crops share, and each side is evaluated
    there with the same labels, floors, B, seed and draw rule. Both then score the same sorted columns, so the
    bootstrap draws are the same column resamples and real - twin is paired. real_all (the real scores over all real
    columns) is reported as context only. twin_known_ids (default: the twin crops' ids) are the ids a twin
    prediction may name without being counted as "not in the manifest".
    """
    if twin_crops is None or twin_runs is None:
        return {"status": "not evaluable", "reason": "no twin predictions given"}
    real_vp = {_viewpoint(c) for c in real_crops if c.floor in floors}
    twin_vp = {_viewpoint(c) for c in twin_crops if c.floor in floors}
    shared = real_vp & twin_vp
    counts = {"n_real_viewpoints": len(real_vp), "n_twin_viewpoints": len(twin_vp), "n_shared_viewpoints": len(shared)}
    if not any(any(c.crop_id in run for c in twin_crops) for run in twin_runs.values()):
        return {"status": "not evaluable", "viewpoints": counts,
                "reason": "the twin predictions match no twin crop (are their crop ids in the manifest used?)"}
    r_ev = evaluate([c for c in real_crops if _viewpoint(c) in shared], labels, real_runs, floors, b, seed,
                    known_ids={c.crop_id for c in real_crops})
    t_ev = evaluate([c for c in twin_crops if _viewpoint(c) in shared], labels, twin_runs, floors, b, seed,
                    known_ids={c.crop_id for c in twin_crops} if twin_known_ids is None else twin_known_ids)
    if not t_ev.columns:
        return {"status": "not evaluable", "viewpoints": counts,
                "reason": "no scored column among the viewpoints shared by the real and the twin crops"}
    if r_ev.columns != t_ev.columns:                      # cannot happen: same labels, same viewpoints
        raise AssertionError("twin and real shared evaluations score different columns")
    r_ms, t_ms = summarize_models(r_ev), summarize_models(t_ev)
    real_minus_twin = {}
    for name in t_ms.exact:
        if name not in r_ms.exact:
            continue
        value = r_ms.exact[name] - t_ms.exact[name]
        d = _snap(r_ms.draws[name] - t_ms.draws[name])
        real_minus_twin[name] = {
            "value": float(value), "value_exact": str(value), "ci95": percentile_interval(d),
            "share_draws_le_0": float(np.mean(d <= 0)),
            "real_on_shared": float(r_ms.exact[name]), "real_on_shared_ci95": r_ms.table[name]["ci95"],
            "twin_on_shared": float(t_ms.exact[name]), "twin_on_shared_ci95": t_ms.table[name]["ci95"],
            "real_all_columns_context": (float(real_all.exact[name]) if real_all is not None
                                         and name in real_all.exact else None),
            "real_seeds": r_ms.table[name]["seeds"], "twin_seeds": t_ms.table[name]["seeds"],
            "complete": r_ms.table[name]["complete"] and t_ms.table[name]["complete"]}
    return {"status": "evaluated", "viewpoints": counts,
            "data": {k: t_ev.data[k] for k in ("n_scored_columns", "n_scored_crops", "classes_present")},
            "runs": {k: {f: v[f] for f in ("n_scored_crops", "n_missing", "n_invalid", "macro_f1", "ci95")}
                     for k, v in _runs_table(t_ev, paths or {}).items()},
            "models": t_ms.table, "real_minus_twin": real_minus_twin,
            "warnings": _run_warnings(t_ev, t_ms, "twin_predictions")}          # moved to the result's warnings


def _label_info(lab: Labels) -> dict:
    return {"labeler": lab.labeler, "development_only": lab.development_only, "n_items": lab.n_items,
            "n_columns": len(lab.by_column), "n_duplicate_items": lab.n_duplicate_items,
            "n_conflicting_columns": lab.n_conflicting_columns}


def score(manifest: Path | str, preds_dir: Path | str, labels: Path | str, tours: Path | str,
          sim_summary: Path | str, *, variant: str, labels_pass2: Path | str | None = None,
          twin_preds_dir: Path | str | None = None, twin_manifest: Path | str | None = None,
          config: Path | str | None = None, bootstrap_b: int | None = None, bootstrap_seed: int | None = None,
          floors: Sequence[str] | None = None) -> dict:
    """Read every input, score one variant, and return the JSON-ready result (nothing is written)."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if twin_manifest is not None and twin_preds_dir is None:
        raise ValueError("a twin manifest needs twin predictions")
    log: list[dict] = []
    warnings: list[str] = []
    cfg = read_config(Path(config), log) if config is not None else None
    settings = resolve_settings(cfg, bootstrap_b=bootstrap_b, bootstrap_seed=bootstrap_seed, floors=floors)
    b, seed, fl = settings["bootstrap_b"], settings["bootstrap_seed"], settings["floors"]
    expected = expected_columns(fl, log)

    all_crops, notes = read_manifest(Path(manifest), "manifest", log)
    warnings += notes
    variant_crops = select_variant(all_crops, variant)
    if not variant_crops:
        raise ValueError(f"manifest: no crop of variant {variant!r}")
    lab1 = read_labels(Path(labels), 1, log)
    lab2 = read_labels(Path(labels_pass2), 2, log) if labels_pass2 is not None else None
    if lab2 is not None and lab2.development_only != lab1.development_only:
        raise ValueError("labels: pass 1 and pass 2 must both be development files or both course (user) files")
    development = lab1.development_only
    tag = DEV_TAG if development else COURSE_TAG
    runs, notes = read_predictions(Path(preds_dir), "predictions", log)
    warnings += notes
    check_variant_predictions(runs, all_crops, variant, "predictions")
    tour_records = read_tours(Path(tours), log)
    sim = read_sim_summary(Path(sim_summary), log)

    table = check_tours(tour_records, fl, expected)
    crops, excluded = split_by_status(variant_crops, table, fl, expected)
    known = {c.crop_id for c in variant_crops}
    if (CONSTANT, 0) in runs:
        wrong = [i for i, p in runs[(CONSTANT, 0)].preds.items() if pred_index(p) != CONCRETE]
        if wrong:
            raise ValueError(f"predictions: {CONSTANT}_seed0.csv predicts something other than concrete for "
                             f"{len(wrong)} crops (e.g. {wrong[0]!r}); D10 is 'always concrete'")
        constant_source = "file"
    else:
        runs[(CONSTANT, 0)] = PredRun(CONSTANT, 0, None, constant_run(variant_crops))
        constant_source = "built by the scorer"
        warnings.append(f"predictions: no {CONSTANT}_seed0.csv; the scorer built D10's run ('concrete' for each of "
                        f"the {len(variant_crops)} {variant} crops)")
    preds = {k: r.preds for k, r in runs.items()}
    ev = evaluate(crops, lab1.by_column, preds, fl, b, seed, known_ids=known)
    ms = summarize_models(ev)
    diffs = paired_differences(ms)
    warnings += _run_warnings(ev, ms, "predictions") + _tour_notes(table, fl, expected)
    for f in fl:
        n_excl = sum(excluded[f].values())
        if n_excl:
            warnings.append(f"tours: {n_excl} {variant} crops on {f} are of columns not captured in their tour "
                            f"({excluded[f]}); excluded from every metric")
        if not any(c.floor == f for c in variant_crops):
            warnings.append(f"manifest: no {variant} crop on {f}")
    if ev.data["unlabeled_columns"]:
        warnings.append(f"labels: {ev.data['unlabeled_columns']} columns with crops have no pass-1 label (excluded)")
    for name, lab in (("pass 1", lab1), ("pass 2", lab2)):
        if lab is None:
            continue
        if lab.n_conflicting_columns:
            warnings.append(f"labels: {name}: {lab.n_conflicting_columns} columns carry conflicting labels "
                            f"(latest counts)")
        n_unknown = sum(f in fl and c not in expected[f] for f, c in lab.by_column)
        if n_unknown:
            warnings.append(f"labels: {name}: {n_unknown} labelled columns of the evaluated floors are not "
                            f"floor-columns of sheet_k13 (never matched)")

    twin = twin_fidelity(crops, lab1.by_column, preds, fl, b, seed)
    if twin_preds_dir is not None:
        twin_runs, notes = read_predictions(Path(twin_preds_dir), "twin_predictions", log)
        warnings += notes
        if twin_manifest is not None:
            twin_all, notes = read_manifest(Path(twin_manifest), "twin_manifest", log, require_variant=False)
            warnings += notes
            twin_crops = [c for c in twin_all if not c.variant or c.variant == variant]
            check_variant_predictions(twin_runs, twin_all, variant, "twin_predictions")
        else:
            check_variant_predictions(twin_runs, all_crops, variant, "twin_predictions")
            twin_crops = [c for c in crops if any(c.crop_id in r.preds for r in twin_runs.values())]
            if len(twin_crops) < len(crops):
                warnings.append(f"twin_predictions: {len(crops) - len(twin_crops)} scored real crops have no twin "
                                f"prediction in any file; twin fidelity uses the {len(twin_crops)} that have one")
        twin_known = ({c.crop_id for c in twin_crops} if twin_manifest is not None
                      else {c.crop_id for c in variant_crops})
        twin_preds = {k: r.preds for k, r in twin_runs.items()}
        twin = twin_fidelity(crops, lab1.by_column, preds, fl, b, seed, twin_crops=twin_crops,
                             twin_runs=twin_preds, real_all=ms, paths={k: r.path for k, r in twin_runs.items()},
                             twin_known_ids=twin_known)
        warnings += twin.pop("warnings", [])

    labels_info = {"pass1": _label_info(lab1)}
    if lab2 is not None:
        labels_info["pass2"] = _label_info(lab2)
    h1, h2 = hypothesis_h1(ms, sim), hypothesis_h2(ms, diffs)
    for h in (h1, h2):
        h["labels"] = tag
        h["variant"] = variant
    excluded_total = {s: sum(excluded[f][s] for f in fl) for s in STATUSES[1:]}
    return {
        "what": (f"{DEV_TAG}: " if development else "")
                + "CMP 728 real-crop test: scores of the frozen scorer scripts/cmp728/score.py",
        "development_only": development,
        "label_source": {"labeler": lab1.labeler, "development_only": development, "tag": tag,
                         "pass2_labeler": None if lab2 is None else lab2.labeler},
        "variant": variant,
        "script": _display_path(SCRIPT),
        "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "inputs": log,
        "settings": {**settings, "variant": variant, "variant_role": VARIANT_ROLE[variant],
                     "interval_percentiles": list(INTERVAL), "percentile_method": "linear",
                     "classes": list(CLASSES), "confusion_columns": list(CLASSES) + ["no_valid_prediction"],
                     "expected_seeds": {m: list(s) for m, s in EXPECTED_SEEDS.items()},
                     "h1_min_gap": float(H1_MIN_GAP), "difference_snap": SNAP,
                     "column_list": {"source": SHEET, "n_per_floor": {f: len(expected[f]) for f in fl}},
                     "constant_concrete": constant_source,
                     "scored_crops": "crops of the variant whose (floor, tour, column) status is captured"},
        "data": {**ev.data, "labels": labels_info,
                 "manifest": {"n_rows": len(all_crops), "n_rows_of_variant": len(variant_crops),
                              "n_rows_of_other_variant": len(all_crops) - len(variant_crops),
                              "n_excluded_not_captured": excluded_total,
                              "n_excluded_not_captured_per_floor": excluded}},
        "runs": _runs_table(ev, {k: r.path for k, r in runs.items()}),
        "models": ms.table,
        "differences": diffs,
        "hypotheses": {"H1": h1, "H2": h2},
        "sim_to_real": sim_to_real(ms, sim),
        "secondary": {"twin_fidelity": twin,
                      "floor_progress_error": progress_summary(table, lab1.by_column, crops, preds, ms, fl),
                      "coverage": coverage_summary(table, fl, expected)},
        "agreement": label_agreement(lab1, lab2, fl),
        "warnings": warnings,
    }


# ------------------------------------------------------------------------------------------------ writing
def _f3(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _ci(ci: Sequence[float] | None) -> str:
    return "n/a" if ci is None else f"{ci[0]:.3f} to {ci[1]:.3f}"


def render_markdown(result: dict) -> str:
    """A short markdown summary of a result."""
    s, d = result["settings"], result["data"]
    excluded = ", ".join(f"{k} {v}" for k, v in d["excluded_columns"].items())
    dev = result["development_only"]
    prefix = f"{DEV_TAG}: " if dev else ""
    tag = "[development] " if dev else ""
    lines = [f"# {prefix}CMP 728 real-crop test: scores, variant {s['variant']}", "",
             f"Labels: {result['label_source']['tag']} (labeler {result['label_source']['labeler']}). Variant "
             f"{s['variant']}: {s['variant_role']}.",
             f"Scorer scripts/cmp728/score.py, sha256 `{result['script_sha256'][:16]}`. Floors: "
             f"{', '.join(s['floors'])}. Percentile bootstrap over columns, B = {s['bootstrap_b']}, seed "
             f"{s['bootstrap_seed']}; 95% intervals.",
             f"Scored {d['n_scored_columns']} columns, {d['n_scored_crops']} crops; classes averaged: "
             f"{', '.join(d['classes_present']) or 'none'}. Excluded columns: {excluded}; unlabeled columns: "
             f"{d['unlabeled_columns']}; crops excluded as not captured: "
             f"{sum(d['manifest']['n_excluded_not_captured'].values())}.", "",
             "| model | seeds | macro-F1 (seed mean) | 95% interval | per seed |", "|---|---|---|---|---|"]
    for name, m in result["models"].items():
        if m["status"] != "evaluated":
            lines.append(f"| {name} | none | not evaluable | n/a | {m['reason']} |")
            continue
        flag = "" if m["complete"] else " (incomplete)"
        lines.append(f"| {name}{flag} | {', '.join(map(str, m['seeds']))} | {_f3(m['macro_f1'])} | {_ci(m['ci95'])} "
                     f"| {', '.join(_f3(v) for v in m['per_seed'].values())} |")
    lines += ["", "| paired difference | value | 95% interval | share of draws <= 0 |", "|---|---|---|---|"]
    for name, x in result["differences"].items():
        if x["status"] != "evaluated":
            lines.append(f"| {name} | not evaluable | n/a | {x['reason']} |")
        else:
            lines.append(f"| {name} | {_f3(x['value'])} | {_ci(x['ci95'])} | {_f3(x['share_draws_le_0'])} |")
    h1, h2 = result["hypotheses"]["H1"], result["hypotheses"]["H2"]
    h1_text = h1.get("reason") or (f"gap {_f3(h1['gap'])} = sim {_f3(h1['sim_macro_f1_mean'])} - real "
                                   f"{_f3(h1['real_macro_f1_mean'])}; gap interval (sim fixed) "
                                   f"{_ci(h1['gap_ci95_sim_fixed'])}")
    h2_text = h2.get("reason") or (f"clutter {_f3(h2['clutter'])}, plain {_f3(h2['plain'])}, VLM {_f3(h2['vlm'])}; "
                                   f"clutter-plain {_ci(h2['clutter-plain']['ci95'])}, clutter-VLM "
                                   f"{_ci(h2['clutter-vlm']['ci95'])}")
    lines += ["", "| hypothesis | verdict | numbers |", "|---|---|---|",
              f"| {tag}H1: plain sim - real >= 0.20 | {h1['verdict']} | {h1_text} |",
              f"| {tag}H2: clutter > plain and > VLM, intervals > 0 | {h2['verdict']} | {h2_text} |"]
    sec = result["secondary"]
    prog = sec["floor_progress_error"]["models"]
    cov = sec["coverage"]["per_floor"]
    header = ["floor", "coverage"] + [f"progress error: {m}" for m in prog]
    lines += ["", "| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for f in s["floors"] + ["all floors"]:
        c = sec["coverage"]["all_floors"] if f == "all floors" else cov[f]["mean_over_tours"]
        errs = [p["all_floors"] if f == "all floors" else p["per_floor"][f] for p in prog.values()]
        lines.append("| " + " | ".join([f, _f3(c)] + [_f3(e) for e in errs]) + " |")
    twin = sec["twin_fidelity"]
    if twin["status"] == "evaluated":
        twin_text = "; ".join(f"{n} real {_f3(r['real_on_shared'])}, twin {_f3(r['twin_on_shared'])}, real - twin "
                              f"{_f3(r['value'])} ({_ci(r['ci95'])})" for n, r in twin["real_minus_twin"].items())
        lines += ["", f"Twin fidelity on {twin['viewpoints']['n_shared_viewpoints']} shared viewpoints: "
                      f"{twin_text or 'no model on both sides'}."]
    else:
        lines += ["", f"Twin fidelity: not evaluable ({twin['reason']})."]
    ag = result["agreement"]
    if ag["status"] == "evaluated":
        al, co = ag["all_label_values"], ag["classes_only"]
        lines.append(f"Pass 1 vs pass 2 over {ag['n_columns']} columns: raw agreement {_f3(al['raw_agreement'])}, "
                     f"kappa {_f3(al['kappa'])} (five values); classes only: {_f3(co['raw_agreement'])}, kappa "
                     f"{_f3(co['kappa'])} over {co['n']} columns.")
    else:
        lines.append(f"Pass 1 vs pass 2: not evaluable ({ag['reason']}).")
    lines.append(f"Warnings: {len(result['warnings'])} (listed in the JSON).")
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_outputs(result: dict, out_json: Path | str) -> tuple[Path, Path]:
    """Write <out>.md, then <out>.json (which records the markdown's sha256), each atomically."""
    out_json = Path(out_json)
    if out_json.suffix.lower() != ".json":
        raise ValueError(f"--out must name a .json file, got {out_json}")
    md_path = out_json.with_suffix(".md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    md = render_markdown(result)
    full = {**result, "markdown": {"path": _display_path(md_path),
                                   "sha256": hashlib.sha256(md.encode("utf-8")).hexdigest()}}
    text = json.dumps(full, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    _atomic_write(md_path, md)
    _atomic_write(out_json, text)
    return out_json, md_path


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CMP 728 frozen scorer of the real-crop test (see the module docstring).")
    p.add_argument("--variant", required=True, choices=VARIANTS,
                   help="noise = the primary test; zero = the D5 sensitivity analysis")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--preds-dir", required=True, type=Path)
    p.add_argument("--labels", required=True, type=Path,
                   help="pass-1 labels JSON (user labels; agent labels only from a development_only file)")
    p.add_argument("--labels-pass2", type=Path)
    p.add_argument("--tours", required=True, type=Path)
    p.add_argument("--sim-summary", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="result .json; the .md is written beside it")
    p.add_argument("--config", type=Path, help="JSON or YAML with bootstrap_b, bootstrap_seed, floors")
    p.add_argument("--bootstrap-b", type=int)
    p.add_argument("--bootstrap-seed", type=int)
    p.add_argument("--floors", nargs="+")
    p.add_argument("--twin-preds-dir", type=Path)
    p.add_argument("--twin-manifest", type=Path)
    args = p.parse_args(argv)
    if args.twin_manifest is not None and args.twin_preds_dir is None:
        p.error("--twin-manifest needs --twin-preds-dir")
    if args.out.suffix.lower() != ".json":
        p.error("--out must name a .json file")
    try:
        result = score(args.manifest, args.preds_dir, args.labels, args.tours, args.sim_summary,
                       variant=args.variant, labels_pass2=args.labels_pass2, twin_preds_dir=args.twin_preds_dir,
                       twin_manifest=args.twin_manifest, config=args.config, bootstrap_b=args.bootstrap_b,
                       bootstrap_seed=args.bootstrap_seed, floors=args.floors)
    except (ValueError, OSError) as exc:
        print(f"score.py: error: {exc}", file=sys.stderr)
        return 2
    json_path, md_path = write_outputs(result, args.out)
    print(f"wrote {json_path} and {md_path}" + (f" ({DEV_TAG})" if result["development_only"] else ""))
    for name, h in result["hypotheses"].items():
        print(f"{name}: {h['verdict']}" + (f" ({h['reason']})" if "reason" in h else ""))
    if result["warnings"]:
        print(f"{len(result['warnings'])} warnings (listed in the JSON)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
