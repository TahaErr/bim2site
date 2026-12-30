"""noise_sweep.py -- CMP 728 study E1 (protocol Section 27, D54): the localisation dose-response on Kat_1.

NEW file, written 2026-11-29 before any E1 output exists, and revised the same day after the independent review (one
major and eight minor issues, all addressed before the freeze). Protocol D61: an agent writes the code and its tests,
an independent reviewer checks them, and the code is frozen by sha256 in a later protocol section before its first run
on real crops (only 'cut --k 0' and 'cut --k 1', the byte-identity reproductions of the registered crops, may run
before).
EXPLORATORY and post hoc: the Kat_1 labels are known (all 50 columns concrete, D40), so no Kat_1 result here tests H1
or H2. Nobody views a crop or a frame: code reads their bytes only to cut, hash and compare them, and only counts,
hashes and geometry leave the pipeline. Kat_2 is not touched: no Kat_2 crop is cut, and the Kat_2 rows of the
registered files are dropped as the files are read (they are hashed whole only to check their freeze records).

Question (D54): how much localiser error can the perception tolerate before inspection fails, and through which
failure?

Design (D54)
  Levels k in {0, 1, 2, 4, 8}. For each of the 150 Kat_1 rows of the registered 'noise' variant of
  work/out/cmp728/real/crops_manifest.csv (50 columns x 3 tours), the crop is re-cut from the same frame through
  real_frames.recut with the offsets k x (noise_dx, noise_dy, noise_dpsi_deg) of that row: x, y ~ N(0, 0.05 k m) and
  heading ~ N(0, 0.2 k deg), with common random numbers across the levels (the same draws, scaled). The image stays the
  real frame taken at the true pose; only the crop placement follows the perturbed pose, as in the registered noise
  variant (D5). k = 0 must reproduce the registered 'zero' crop of the same (floor, tour, column) byte for byte, and
  k = 1 the registered 'noise' crop; 'cut' refuses otherwise, before anything is written.
  Models: the registered heads (3 arms x seeds 0-2, freeze/step3_models.sha256), the restricted decision (argmax over
  p_formwork, p_concrete, as restrict_classes.py; D29) and the VLM (qwen2.5vl:7b through vlm_baseline.py, cached by
  crop sha256). Outcomes per level and model: the not-concrete share (1 - r, D42 c1) and the starter_bars share.
  Rules E1-a, E1-b and the descriptive geometry relation: see 'analyse' below.

Subcommands (CLI at the end of this docstring)
  cut --k K       K in 0, 1, 2, 4, 8 or 'all'. First, the inputs that place the windows (views.json, the R0 poses and
                  sfm.json cameras of both floors, sheet_k13, W6 items.json and p0_common.py, as
                  real_frames._inputs_sha256 hashes them) must equal the registered cut's record: the inputs_sha256 of
                  real/crops_manifest.provenance.json, at its top level and in each of its writes, and that record
                  must describe the frozen manifest. For each row: real_frames.view_by_item(view_item); the D5 2 px
                  zero-noise window gate (real_frames.window_error, as write_crops); test_column and near_sealed must
                  be false; real_frames.assert_not_sealed before the frame is read; the frame's sha256 must equal the
                  registered cut's record; frames are decoded once each with real_frames.read_frame (cv2.imread, as
                  write_crops); real_frames.recut(view, k dx, k dy, k dpsi, img=frame), which re-checks the sealed
                  key and refuses bytes equal to a sealed crop's sha1. Output: noise_sweep/crops/k<K>/<crop_id>.jpg
                  and noise_sweep/manifest_k<K>.csv with the columns crop_id, floor, tour, column_id, k, dx, dy,
                  dpsi_deg, window, sha256, path, true_box_share (registered manifest order), plus
                  manifest_k<K>.provenance.json (code and input hashes, the placement inputs, frames, per-row view,
                  registered crop ids, zero-noise box, scale, grey share).
  features --k K  K in 2, 4, 8 or 'all' (= 2, 4, 8): features.py (frozen DINOv2, GPU) on manifest_k<K>.csv, pinned to
                  the settings of the registered real features: set name noise_sweep_k<K>, --device cuda (no other
                  device is offered), --precision fp32, --batch-size 64 (features.py's default, used for the
                  registered sets) and its own cache folder noise_sweep/features/cache/<the cache tag of features.py>
                  (the shared feature cache is never written). Output noise_sweep/features/k<K>.npz (+ .json).
                  Before it starts: this interpreter's torch version must be that of the registered
                  features/real_noise.npz, and vlm_baseline.gpu_check must list no other GPU compute job (D61: one GPU
                  job at a time). That check allows only ksdeui.exe (a desktop UI, Section 19 note) plus any
                  --gpu-allow name, and it refuses an Ollama process (class 'ollama') and Ollama 0.40's runner
                  llama-server.exe (D25), since the VLM is a GPU job: free the GPU with 'ollama stop qwen2.5vl:7b'
                  first. After the run, the file's meta must show device cuda, TF32 off, fp32, the versions (torch,
                  numpy, python), the features.py sha256 and the extractor (checkpoint, hub code, preprocessing,
                  feature, dim) of features/real_noise.npz (refused, exit 3, otherwise). k0 and k1 reuse the
                  registered features/real_zero.npz and real_noise.npz (freeze/step2b_features.sha256), rows matched
                  by (floor, tour, column) through the registered crop id, with the feature row's image sha256 equal
                  to the sweep crop's.
  predict --k K   K in 0, 1, 2, 4, 8 or 'all'. The registered heads through train_head's own loading and inference
                  (load_head, predict_proba, predictions_csv, extractor_of, _same_extractor; imported, never copied),
                  each .pt checked against its .json record and freeze/step3_models.sha256; an extractor mismatch is
                  a refusal (exit 3). Output noise_sweep/preds/k<K>/<arm>_seed<k>.csv (train_head's CSV bytes), the
                  restricted decision in preds/k<K>/restricted/ (restrict_classes.py's rule on the CSV text: pred =
                  formwork if p_formwork >= p_concrete else concrete, the probability text kept; the VLM file copied
                  unchanged), and preds/k<K>/index.json. The VLM files of k0 and k1 are the registered answers
                  (preds/zero, preds/noise) re-keyed by (floor, tour, column). Built-in check, run on k0 and k1
                  whatever levels are asked and before anything is written: the predictions equal the registered
                  preds/zero and preds/noise CSVs and the restricted ones preds_restricted/zero and /noise on every
                  Kat_1 row (pred equal, probabilities within 1e-6).
  vlm --k K       K in 2, 4, 8 or 'all' (= 2, 4, 8): vlm_baseline.py, unchanged (Ollama, temperature 0, its own GPU
                  guard before every call, cache by (model digest, prompt sha256, crop sha256)), on an adapter manifest
                  noise_sweep/vlm/k<K>/manifest_vlm.csv (variant 'noise', crop_id 'noise_' + the sweep crop id, as
                  vlm_baseline.py requires) with --out-root noise_sweep/vlm/k<K> (a fresh cache per level) and
                  --gpu-allow llama-server.exe --gpu-allow ksdeui.exe (protocol Sections 7 and 19). The k0 / k1 VLM
                  answers are the registered ones, so a new level must come from the same model and runtime. The
                  reference is the registered noise run as recorded in work/out/cmp728/package/env/environment.json
                  (D62; its sha256 is checked, and its entry for vlm/run_noise.json must carry the sha256 of that log's
                  line in freeze/vlm_preds.sha256; the log itself is never opened, its counts pool both floors):
                  qwen2.5vl:7b with digest 5ced39df... (D62), Ollama 0.40.16 (D62), and the prompt and config sha256
                  of the frozen vlm_baseline.py. Before the child starts, the local server's /api/version and its
                  /api/tags digest must equal the reference (vlm_baseline's own client: local hosts only, no proxy).
                  After it, its run log noise_sweep/vlm/k<K>/vlm/run_noise.json must show a model_digest starting with
                  the reference digest, Ollama 0.40.16, the reference prompt and config sha256, the frozen
                  vlm_baseline.py, every answer behind its CSV made by that Ollama version and script, the GPU guard
                  on, no --limit, 150 rows, and the CSV and adapter manifest it names. Otherwise the level is refused
                  (exit 3) and nothing is re-keyed. Then its CSV is re-keyed into preds/k<K>/ and
                  preds/k<K>/restricted/, and the runtime (model, digest, version, prompt and config sha256) is
                  written to the frozen record noise_sweep/vlm/k<K>/runtime_check.json and copied into
                  preds/k<K>/index.json. Run it only when no other GPU compute job runs (D61).
  vlm-control     Optional, label-free and descriptive, after the freeze: the 150 k1 crops (byte copies of the
                  registered noise crops) asked again in a fresh cache noise_sweep/vlm/k1_control, with the adapter,
                  child and runtime checks of 'vlm'. Answers: noise_sweep/preds/k1_control/vlm_qwen25vl7b_seed0.csv
                  (frozen) and noise_sweep/vlm/k1_control/runtime_check.json. Their agreement with the registered
                  answers (the VLM's run-to-run floor at k = 1) is written to noise_sweep/vlm/k1_control/control.json
                  and reported by 'analyse'.
  features-control
                  Optional and descriptive, after the freeze (GPU): features.py on manifest_k1.csv with the pinned
                  command and checks of 'features' (set noise_sweep_k1_control, a fresh cache
                  noise_sweep/features/cache_k1_control/), into noise_sweep/features/k1_control.npz, and the
                  registered heads applied to it, into noise_sweep/preds/k1_control/ (+ restricted/). Reported (in
                  noise_sweep/features/k1_control_report.json and by 'analyse'): the largest |feature difference|
                  against the matched rows of the registered features/real_noise.npz and the number of head decisions
                  that differ from k1 (expected 0). This is the extraction-run floor, so that k2 - k1 differences can
                  be attributed to the crop placement.
  analyse         D54's outcomes, rules and descriptive geometry relation -> work/out/cmp728/analysis/noise_sweep.json
                  and .md (an older version is moved aside to <name>.replaced.<time>).
  run-all --confirm-sha256 HEX [--with-vlm] [--with-analyse]
                  cut (all levels), features (2, 4, 8), predict (all) and vlm (2, 4, 8; only with --with-vlm). It
                  stops before 'analyse' unless --with-analyse is given: the orchestrator first copies
                  noise_sweep/freeze.sha256 to work/out/cmp728/freeze/noise_sweep.sha256 (Section 27: hashed in a
                  freeze file before any analysis), then runs 'analyse --confirm-sha256 HEX'.
  Guards: every subcommand except 'cut --k 0' / 'cut --k 1' needs --confirm-sha256 equal to this script's sha256, the
  value of its freeze record (refused, exit 3, otherwise; the refusal does not print the expected value). A level 2, 4
  or 8 is cut only after k0 and k1 passed their byte-identity checks in the same output root (their manifests frozen
  there). Every subcommand first checks the frozen code it uses against freeze/step1_code.sha256 (real_frames,
  croprule, site_geom, score, train_head, features, vlm_baseline) and restrict_classes.py against D29's sha256. Every
  subcommand given --confirm-sha256, except 'analyse', and run-all also refuse when the output folder holds a record
  (a manifest provenance with its history, a level's index.json, a control report) written by another version of this
  script: outputs written before the freeze are moved aside first, so every E1 output comes from the frozen sha256.
  Stamps (one line per step with its exit code, plus sha256 lines at the start of run-all) go to
  work/out/cmp728/logs/noise_sweep.stamps.

Decisions (the protocol is silent on these; each is stated here)
  - Scope: Kat_1 only (D54 names the 150 Kat_1 crops per level); a Kat_2 row is never cut, and the Section 27 rule
    'predictions for both floors' has no Kat_2 crop to apply to in E1.
  - Offsets: k x draw + 0.0. The levels are powers of two, so the products are exact in binary floating point: k = 1
    gives the registered draw bit for bit and k = 0 gives +0.0. The draws are checked against tours.json (the robot's
    record of the same noise) and the zero rows must carry 0.0.
  - true_box_share (geometry only): the element's zero-noise silhouette box (croprule.natural_window(L, R)['box'] of
    real_frames.project at zero noise, frame pixels) is first clipped to the frame [0, 1920] x [0, 1080], and the
    outcome is the share of the clipped box's area inside the k window [x0, x1) x [y0, y1). The clipping is a reading
    of D54's 'share of the true element box': a part of the box outside the frame is in no crop at any level. By
    construction of the P0 window (margins of at least 48 px) the share is exactly 1 at k = 0; the tests check it.
  - E1-b reading: the extra not-concrete answers of a head arm are its (crop, seed) answers that are concrete at k = 1
    and not concrete at k = 8, paired by crop and seed and pooled over the arm's 3 seeds; their starter_bars share is
    the count answered starter_bars at k = 8 over their count (exact). E1-b holds iff that pooled share is at least
    exactly 4/5 for every head arm. Reported next to it (descriptive): the seed-mean share (the mean of the per-seed
    shares; None if a seed has no extra answer) and a pooled-ratio interval over the column-bootstrap draws that have
    at least one extra answer (not the Section 27 seed-mean interval).
  - VLM reference: see 'vlm' above. 'analyse' marks the VLM of a level 2, 4 or 8 'not evaluable' (its answers are not
    used) when its frozen runtime record is missing, differs from the reference, or disagrees with another level's.
  - Manifest: floats as repr() (exact round trip), the window as compact JSON [x0,y0,x1,y1], paths repo-relative with
    forward slashes; crop_id 'k<K>_<column_id>_tour<t>' (column_id = '<floor code>_<key>').
  - Freeze list: noise_sweep/freeze.sha256 (lines '<sha256> *<path>', append-only) gets every manifest, feature file,
    prediction CSV, VLM CSV, adapter manifest and VLM runtime record this script writes, when it writes it. A listed
    path whose new bytes differ is refused (the old file is never replaced), and so is an existing unlisted file with
    other bytes. 'analyse' reads only listed files whose hash still matches. The orchestrator copies the list to
    work/out/cmp728/freeze/noise_sweep.sha256 before 'analyse'; when that copy exists, 'analyse' refuses, before any
    value is computed, every study file it reads that the copy does not list with its current sha256, and it records
    the copy (or that it was absent).
  - Paths: everything written lies under work/out/cmp728/noise_sweep/ (checked), except the analysis files and the
    stamps. Registered crops, features and predictions are only read.
  - Missing levels: 'analyse' reports a level or model that was not run as 'not run', and a rule that needs it as
    'not evaluable'. A prediction file that lacks a crop is an error (no silent drop).

analyse (D54; Section 27 rules for intervals)
  Scored set: score.py's own readers (manifest, user labels, tours_score.json, sheet_k13 columns) select the Kat_1
  noise crops with status captured on labelled columns; every label must be concrete (else refused); 50 columns x 3
  tours. Per level, model, seed and decision: counts per column of the predicted class (score.pred_index; an invalid
  answer counts as not concrete). Shares: not concrete = 1 - concrete / crops, starter_bars = starter_bars / crops,
  exact fractions for the point values; a model's value is the mean over its seeds. Intervals: B = 10000 column
  resamples of score.bootstrap_column_draws(50, B, 0), the columns sorted by (floor, column_id); a drawn column brings
  its 3 crops; a run's draw value is a ratio of sums over the drawn crops, a model's draw the mean over its seeds; 95%
  interval score.percentile_interval. Every level, model and decision uses the same draws, so differences are paired.
  Paired differences k - 1 and k - 0: point value (exact), 95% interval, share of draws <= 0 (a draw difference within
  1e-12 of 0 is set to 0, as score.py does).
  E1-a (registered decision; plain, appearance, clutter, vlm_qwen25vl7b): holds for a model iff its not-concrete share
    at k = 8 exceeds that at k = 1 (exact seed means) and the 95% interval of the paired difference k8 - k1 lies above 0
    (lower end > 0). 'not evaluable' if a seed or a level is missing, or (VLM) its runtime record is not the
    reference's. The same rule on the restricted decision is reported as a descriptive reading only.
  E1-b (registered decision; head arms): the pooled reading of 'Decisions' above. An arm below 4/5 makes it 'does not
    hold'; otherwise it is 'not evaluable' if an arm has no extra answer or lacks data. Reported with it: per-seed
    shares, the seed-mean share, the pooled-ratio interval (descriptive), the reverse transitions and the net reading
    (SB8 - SB1) / (NC8 - NC1); the VLM's statistics are descriptive only.
  Descriptive geometry relation: per level, the offsets' size, true_box_share (mean, median, p10, min, shares below 1,
    0.9 and 0.5), the window's IoU with the k = 0 window, the box centre's offset from the window centre (in window
    widths and heights), the window size ratio to k = 0 and the grey share, next to every model's not-concrete share;
    and the not-concrete share in bins of true_box_share pooled over the levels (crop-levels are not independent).
  Controls (descriptive, when run): the VLM k1 control's agreement with the registered answers, and the features k1
    control's largest feature difference and changed head decisions against k1.
  Built-in checks: the manifests' offsets equal k x the registered draws; true_box_share recomputed from the geometry
  equals the manifest's; the k0 / k1 predictions equal the registered ones on every Kat_1 crop (the compared registered
  files and their sha256 are listed with the inputs); when analysis/final_kat1_summary.json exists, the k1 (k0)
  per-seed not-concrete shares and the seed-mean intervals equal its registered_noise (registered_zero) and
  restricted_noise (restricted_zero) values within 1e-12 (the same scorer draws and column order).

CLI
  python -B scripts/cmp728/noise_sweep.py cut --k 0|1|2|4|8|all [--confirm-sha256 HEX]
  python -B scripts/cmp728/noise_sweep.py features --k 2|4|8|all --confirm-sha256 HEX [--num-workers 8]
      [--gpu-allow NAME ...]
  python -B scripts/cmp728/noise_sweep.py predict --k 0|1|2|4|8|all --confirm-sha256 HEX
  python -B scripts/cmp728/noise_sweep.py vlm --k 2|4|8|all --confirm-sha256 HEX [--host URL] [--gpu-allow NAME ...]
  python -B scripts/cmp728/noise_sweep.py vlm-control --confirm-sha256 HEX [--host URL] [--gpu-allow NAME ...]
  python -B scripts/cmp728/noise_sweep.py features-control --confirm-sha256 HEX [--num-workers 8] [--gpu-allow NAME ...]
  python -B scripts/cmp728/noise_sweep.py analyse --confirm-sha256 HEX
  python -B scripts/cmp728/noise_sweep.py run-all --confirm-sha256 HEX [--with-vlm] [--with-analyse]
      [--gpu-allow NAME ...]
  --gpu-allow adds a process file name to the allowed ones of the GPU check before features.py (ksdeui.exe is always
  allowed there) and of vlm_baseline.py's own guard (llama-server.exe and ksdeui.exe are always allowed there).
  Order after the freeze: run-all [--with-vlm]; optionally vlm --k all, vlm-control and features-control (stop the
  VLM with 'ollama stop qwen2.5vl:7b' before any features step); copy the freeze list; analyse.
  Exit codes: 0 done, 1 error (traceback printed), 2 bad arguments (argparse), 3 refused by a guard or a check.
  Run with PYTHONIOENCODING=utf-8 python -B. The script hides CUDA from itself (CUDA_VISIBLE_DEVICES=-1: cut,
  predict and analyse are CPU work) and gives the features.py child the CUDA_VISIBLE_DEVICES it was started with, so
  'features', 'features-control' and 'run-all' must be started with the GPU visible (features.py --device cuda fails
  otherwise, and the run stops there with exit 1).
"""
from __future__ import annotations

import os

_START_CUDA_VISIBLE_DEVICES = os.environ.get("CUDA_VISIBLE_DEVICES")    # restored for the features.py child only
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")                   # the PhD scripts' libiomp5 fix

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections import defaultdict  # noqa: E402
from fractions import Fraction  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import croprule  # noqa: E402
import real_frames as RF  # noqa: E402
import score as S  # noqa: E402  (frozen scorer, imported read-only; importing it reads nothing)

ROOT = RF.ROOT
OUT = os.path.join(ROOT, "work", "out", "cmp728")
SWEEP = os.path.join(OUT, "noise_sweep")
SCRIPT = os.path.abspath(__file__)

LEVELS = (0, 1, 2, 4, 8)
NEW_LEVELS = (2, 4, 8)                     # levels whose features and VLM answers are new
REUSED = {0: "zero", 1: "noise"}           # level -> the registered variant it must reproduce
FLOOR, FLOOR_CODE = "Kat_1", "1d"
TOURS = ("0", "1", "2")
N_COLUMNS, N_CROPS = 50, 150
ARMS = ("plain", "appearance", "clutter")
HEAD_SEEDS = (0, 1, 2)
VLM = "vlm_qwen25vl7b"
VLM_SEEDS = (0,)
MODELS = ARMS + (VLM,)
MODEL_SEEDS = {**{a: HEAD_SEEDS for a in ARMS}, VLM: VLM_SEEDS}
VLM_FILE = f"{VLM}_seed0.csv"
DECISIONS = ("registered", "restricted")
CLASSES = S.CLASSES
SB, FW, CONC = (CLASSES.index(c) for c in ("starter_bars", "formwork", "concrete"))
NO_PRED = S.NO_PRED
B, BOOT_SEED = S.BOOT_B, S.BOOT_SEED
PROB_TOL = 1e-6
CROSS_TOL = 1e-12
E1B_MIN = Fraction(4, 5)
FRAME_WH = (croprule.FRAME_W, croprule.FRAME_H)
MANIFEST_COLUMNS = ["crop_id", "floor", "tour", "column_id", "k", "dx", "dy", "dpsi_deg", "window", "sha256", "path",
                    "true_box_share"]
PRED_COLUMNS = ["crop_id", "model", "seed", "pred", "p_starter_bars", "p_formwork", "p_concrete"]
PROB_COLUMNS = tuple(PRED_COLUMNS[4:])
VLM_PREFIX = "noise_"
VLM_MANIFEST_COLUMNS = ["crop_id", "variant", "floor", "tour", "column_id", "crop_path", "sha256"]
VLM_GPU_ALLOW = ("llama-server.exe", "ksdeui.exe")  # vlm_baseline.py's guard: Ollama 0.40's runner (D25), a desktop UI
FEATURES_GPU_ALLOW = ("ksdeui.exe",)                 # before features.py: the VLM's runner is a GPU job there (D61)
VLM_RUNTIME_KEYS = ("model", "model_digest", "ollama_version", "prompt_sha256", "config_sha256")
FEATURES_BATCH = 64                                  # features.py's default, used for the registered real sets
CONTROL = "k1_control"                               # the optional k1 controls (vlm-control, features-control)
CONTROL_SET = f"noise_sweep_{CONTROL}"
SHARE_BINS = ((1.0, 1.0, "1"), (0.9, 1.0, "[0.9, 1)"), (0.75, 0.9, "[0.75, 0.9)"), (0.5, 0.75, "[0.5, 0.75)"),
              (0.0, 0.5, "[0, 0.5)"))

REG_MANIFEST = os.path.join(OUT, "real", "crops_manifest.csv")
REG_PROVENANCE = os.path.join(OUT, "real", "crops_manifest.provenance.json")
TOURS_JSON = os.path.join(OUT, "real", "tours.json")
TOURS_SCORE = os.path.join(OUT, "real", "tours_score.json")
USER_LABELS = os.path.join(OUT, "labels", "user_kat1", "user_labels_pass1.json")
FREEZE_DIR = os.path.join(OUT, "freeze")
FEATURES_DIR = os.path.join(OUT, "features")
PREDS_DIR = os.path.join(OUT, "preds")
PREDS_RESTRICTED_DIR = os.path.join(OUT, "preds_restricted")
FINAL_SUMMARY = os.path.join(OUT, "analysis", "final_kat1_summary.json")
ANALYSIS_JSON = os.path.join(OUT, "analysis", "noise_sweep.json")
ANALYSIS_MD = os.path.join(OUT, "analysis", "noise_sweep.md")
STAMPS = os.path.join(OUT, "logs", "noise_sweep.stamps")
ENV_JSON = os.path.join(OUT, "package", "env", "environment.json")
REG_VLM_LOG = os.path.join(OUT, "vlm", "run_noise.json")          # never opened here: its counts pool both floors
EXTERNAL_FREEZE = os.path.join(FREEZE_DIR, "noise_sweep.sha256")   # the orchestrator's copy of the study's list
FEATURES_PY = os.path.join(HERE, "features.py")
VLM_PY = os.path.join(HERE, "vlm_baseline.py")
RESTRICT_PY = os.path.join(HERE, "restrict_classes.py")

FROZEN_CODE = ("real_frames.py", "croprule.py", "site_geom.py", "score.py", "train_head.py", "features.py",
               "vlm_baseline.py")
RESTRICT_SHA256 = "8f733aa132a8414d14c9f7ce58d9e68d9b4e1c2e4e2b48ab66060f4c90eba24f"     # protocol D29
TOURS_SCORE_SHA256 = "34ef45d3d1556d01305d3c598e642ab090fb20aecc4504c33e11ab1c5c19aabe"  # protocol D27
ENV_JSON_SHA256 = "ff411170a5c870b8c0ca6e0f3b78eeccc9578ab884e853ccf336695c156ac7a5"     # protocol D62 (ff411170...)
OLLAMA_VERSION = "0.40.16"                                                                # protocol D62
VLM_DIGEST_PREFIX = "5ced39df"                                                            # protocol D62


class Refused(RuntimeError):
    """A guard or a built-in check refused (exit code 3); nothing that the check protects was written."""


# ----------------------------------------------------------------------------------------------- helpers
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def script_sha256() -> str:
    return sha256_file(SCRIPT)


def rel(path: str) -> str:
    """Repo-relative path with forward slashes (absolute, with forward slashes, outside the project)."""
    p = os.path.abspath(path)
    try:
        r = os.path.relpath(p, ROOT)
    except ValueError:
        return p.replace("\\", "/")
    return p.replace("\\", "/") if r.startswith("..") else r.replace("\\", "/")


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def atomic_write_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def csv_bytes(rows, columns) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def parse_csv(data: bytes, columns=None, where: str = "csv") -> list[dict]:
    rd = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if columns is not None and rd.fieldnames != list(columns):
        raise ValueError(f"{where}: columns {rd.fieldnames}, expected {list(columns)}")
    return list(rd)


def side_path(path: str, tag: str = "replaced") -> str:
    """<path>.<tag>.<YYYYmmddTHHMMSS>[.n], not yet existing (the vlm_baseline.py convention)."""
    base = f"{path}.{tag}.{time.strftime('%Y%m%dT%H%M%S')}"
    cand, n = base, 1
    while os.path.exists(cand):
        cand, n = f"{base}.{n}", n + 1
    return cand


def stamp(text: str, path: str | None = None) -> None:
    """Append '<text> <YYYY-mm-dd HH:MM:SS>' to the stamps file (the project's stamps format)."""
    path = path or STAMPS
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{text} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")


def _inside(path: str, folder: str) -> bool:
    p, f = os.path.normcase(os.path.abspath(path)), os.path.normcase(os.path.abspath(folder))
    try:
        return os.path.commonpath([p, f]) == f
    except ValueError:
        return False


def check_root(root: str) -> str:
    """The output root, absolute; it must lie under work/out/cmp728/noise_sweep/ (so a registered crop, feature or
    prediction can never be written)."""
    root = os.path.abspath(root)
    if not _inside(root, SWEEP):
        raise Refused(f"output root {root} is not under {rel(SWEEP)}")
    return root


def crops_dir(k: int, root: str = SWEEP) -> str:
    return os.path.join(root, "crops", f"k{k}")


def manifest_path(k: int, root: str = SWEEP) -> str:
    return os.path.join(root, f"manifest_k{k}.csv")


def provenance_path(k: int, root: str = SWEEP) -> str:
    return os.path.join(root, f"manifest_k{k}.provenance.json")


def features_path(k: int, root: str = SWEEP) -> str:
    return os.path.join(root, "features", f"k{k}.npz")


def preds_dir(k: int, root: str = SWEEP, decision: str = "registered") -> str:
    d = os.path.join(root, "preds", f"k{k}")
    return d if decision == "registered" else os.path.join(d, "restricted")


def vlm_root(k, root: str = SWEEP) -> str:
    """noise_sweep/vlm/k<K> of a level, or noise_sweep/vlm/k1_control for k = CONTROL."""
    return os.path.join(root, "vlm", CONTROL if k == CONTROL else f"k{int(k)}")


def runtime_path(k, root: str = SWEEP) -> str:
    """The frozen VLM runtime record of a level (2, 4, 8) or of the k1 control."""
    return os.path.join(vlm_root(k, root), "runtime_check.json")


def control_preds_dir(root: str = SWEEP, decision: str = "registered") -> str:
    d = os.path.join(root, "preds", CONTROL)
    return d if decision == "registered" else os.path.join(d, "restricted")


def control_features_path(root: str = SWEEP) -> str:
    return os.path.join(root, "features", f"{CONTROL}.npz")


def control_report_path(kind: str, root: str = SWEEP) -> str:
    """The report of the VLM ('vlm') or the features ('features') k1 control (not frozen; 'analyse' recomputes it)."""
    if kind == "vlm":
        return os.path.join(vlm_root(CONTROL, root), "control.json")
    return os.path.join(root, "features", f"{CONTROL}_report.json")


def sweep_crop_id(k: int, column_id: str, tour) -> str:
    return f"k{int(k)}_{column_id}_tour{int(tour)}"


def row_key(row: dict) -> tuple[str, str, str]:
    """(floor, tour as text, column_id) of a manifest row."""
    return (row["floor"], str(int(row["tour"])), row["column_id"])


# ----------------------------------------------------------------------------------------------- freeze records
def read_sha256_list(path: str) -> dict[str, str]:
    """{repo-relative path: sha256} of a sha256 list ('<sha256> *<path>' lines; comment lines skipped)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            h, p = line.split(None, 1)
            out[p.strip().lstrip("*").replace("\\", "/")] = h.strip().lower()
    return out


def read_freeze(name: str, folder: str | None = None) -> dict[str, str]:
    """{repo-relative path: sha256} of work/out/cmp728/freeze/<name>.sha256 (comment lines skipped)."""
    return read_sha256_list(os.path.join(folder or FREEZE_DIR, f"{name}.sha256"))


def verify_frozen(path: str, freeze_name: str) -> str:
    """sha256 of a registered file, refused unless it equals its line in freeze/<freeze_name>.sha256."""
    want = read_freeze(freeze_name).get(rel(path))
    got = sha256_file(path)
    if want is None:
        raise Refused(f"{rel(path)} has no line in freeze/{freeze_name}.sha256")
    if got != want:
        raise Refused(f"{rel(path)} differs from freeze/{freeze_name}.sha256")
    return got


def code_guard() -> dict[str, str]:
    """sha256 of the frozen code this script imports or calls, refused unless equal to freeze/step1_code.sha256
    (restrict_classes.py, whose rule is mirrored here, against D29's sha256)."""
    fz = read_freeze("step1_code")
    out = {}
    for name in FROZEN_CODE:
        p = os.path.join(HERE, name)
        h = sha256_file(p)
        if fz.get(rel(p)) != h:
            raise Refused(f"{rel(p)} is not the frozen version (freeze/step1_code.sha256)")
        out[rel(p)] = h
    h = sha256_file(RESTRICT_PY)
    if h != RESTRICT_SHA256:
        raise Refused(f"{rel(RESTRICT_PY)} is not the D29 version")
    out[rel(RESTRICT_PY)] = h
    for mod in (RF, croprule, S):
        if os.path.normcase(os.path.abspath(mod.__file__)) != os.path.normcase(os.path.join(HERE, os.path.basename(
                mod.__file__))):
            raise Refused(f"module {mod.__name__} was not imported from {rel(HERE)}")
    return out


def confirm(hex_value: str | None) -> str:
    """The run guard: refused unless hex_value equals this script's sha256 (the value of its freeze record; the
    refusal does not print the expected value)."""
    have = script_sha256()
    if not hex_value or hex_value.strip().lower() != have:
        raise Refused(f"--confirm-sha256 {hex_value!r} is not the sha256 of {rel(SCRIPT)} as it is now; take the value "
                      f"from its freeze record")
    return have


class FreezeList:
    """noise_sweep/freeze.sha256: append-only '<sha256> *<repo path>' lines of everything this study writes."""

    HEADER = ("# noise_sweep (study E1, protocol D54): append-only sha256 list of its manifests, features and "
              "predictions; a listed path whose bytes change is refused\n")

    def __init__(self, root: str = SWEEP):
        self.path = os.path.join(root, "freeze.sha256")

    def entries(self) -> dict[str, str]:
        out = {}
        if not os.path.exists(self.path):
            return out
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                h, p = line.split(None, 1)
                p = p.strip().lstrip("*")
                if p in out and out[p] != h:
                    raise Refused(f"{rel(self.path)} lists {p} twice with different hashes")
                out[p] = h
        return out

    def check(self, path: str, sha: str) -> str:
        """'listed' (same hash) or 'new'; refused if the path is listed with another hash."""
        have = self.entries().get(rel(path))
        if have is None:
            return "new"
        if have != sha:
            raise Refused(f"{rel(path)} is frozen in {rel(self.path)} with other bytes; refusing to replace it")
        return "listed"

    def verify(self, path: str, data: bytes | None = None) -> str:
        """sha256 of a file that must be listed with that hash (refused otherwise)."""
        sha = sha256_bytes(data) if data is not None else sha256_file(path)
        if self.entries().get(rel(path)) != sha:
            raise Refused(f"{rel(path)} is not in {rel(self.path)} with its current sha256")
        return sha

    def add(self, paths, note: str) -> list[str]:
        """Append the paths not yet listed (a listed path must still match); returns the added ones."""
        have = self.entries()
        new = []
        for p in paths:
            sha = sha256_file(p)
            r = rel(p)
            if r in have:
                if have[r] != sha:
                    raise Refused(f"{r} changed after it was frozen in {rel(self.path)}")
                continue
            new.append((r, sha))
            have[r] = sha
        if new:
            old = self.HEADER.encode("utf-8")
            if os.path.exists(self.path):
                with open(self.path, "rb") as f:
                    old = f.read()
            text = f"# {note}, {time.strftime('%Y-%m-%d %H:%M:%S %z')}\n" + "".join(f"{h} *{r}\n" for r, h in new)
            atomic_write_bytes(self.path, old + text.encode("utf-8"))
        return [r for r, _ in new]


def write_guarded(planned, fl: FreezeList) -> list[str]:
    """Write [(path, bytes)] after checking all of them: a path frozen with other bytes, or an existing file with other
    bytes, is refused before anything is written; identical files are left untouched. Returns the paths written."""
    for path, data in planned:
        fl.check(path, sha256_bytes(data))
        if os.path.exists(path):
            with open(path, "rb") as f:
                if f.read() != data:
                    raise Refused(f"{rel(path)} exists with other bytes; refusing to replace it")
    written = []
    for path, data in planned:
        if not os.path.exists(path):
            atomic_write_bytes(path, data)
            written.append(rel(path))
    return written


def output_writers(root: str = SWEEP) -> dict[str, list[str]]:
    """{repo path: sorted script sha256 values} of the records under root that name their writer: every manifest
    provenance (its latest writer and its history), every preds/<level>/index.json (its latest and earlier writers)
    and the two control reports."""
    out: dict[str, list[str]] = {}
    if not os.path.isdir(root):
        return out
    paths = [os.path.join(root, n) for n in sorted(os.listdir(root))
             if n.startswith("manifest_k") and n.endswith(".provenance.json")]
    pd = os.path.join(root, "preds")
    if os.path.isdir(pd):
        paths += [os.path.join(pd, n, "index.json") for n in sorted(os.listdir(pd))]
    paths += [control_report_path("vlm", root), control_report_path("features", root)]
    for p in paths:
        if not os.path.isfile(p):
            continue
        with open(p, encoding="utf-8") as f:
            doc = json.load(f)
        shas = {doc.get("script_sha256")} | {h.get("script_sha256") for h in doc.get("history", [])}
        shas |= set(doc.get("earlier_script_sha256", []))
        out[rel(p)] = sorted(str(s) for s in shas)
    return out


def prefreeze_guard(root: str = SWEEP) -> None:
    """Refused when a record under root names another writer than this script as it is now: outputs written before
    the freeze (or by another version) must be moved aside first, so that every E1 output comes from one sha256."""
    have = script_sha256()
    bad = [p for p, shas in output_writers(root).items() if shas != [have]]
    if bad:
        raise Refused(f"{len(bad)} record(s) under {rel(root)} were written by another version of {rel(SCRIPT)}, "
                      f"e.g. {bad[:3]}; move that folder aside first (and record the move in the protocol)")


# ----------------------------------------------------------------------------------------------- registered inputs
def load_registered(manifest: str = REG_MANIFEST, verify: bool = True) -> dict:
    """The Kat_1 rows of the registered crops manifest: one item per (floor, tour, column) with its 'noise' and 'zero'
    rows, in the manifest order of the noise rows. Kat_2 rows are dropped as they are read. Checks: the manifest's
    sha256 (freeze/step4_real.sha256), the contract columns, 150 noise rows on 50 columns x 3 tours, each with a zero
    partner of the same view and frame and zero noise."""
    with open(manifest, "rb") as f:
        data = f.read()
    sha = sha256_bytes(data)
    if verify:
        want = read_freeze("step4_real").get(rel(manifest))
        if want != sha:
            raise Refused(f"{rel(manifest)} differs from freeze/step4_real.sha256")
    rd = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
    if rd.fieldnames != RF.MANIFEST_COLUMNS:
        raise ValueError(f"{rel(manifest)}: columns {rd.fieldnames}, expected {RF.MANIFEST_COLUMNS}")
    noise, zero = [], {}
    for r in rd:
        if r["floor"] != FLOOR:
            continue                                            # Kat_2 rows are never kept
        key = row_key(r)
        if r["variant"] == "noise":
            noise.append(dict(r))
        elif r["variant"] == "zero":
            if key in zero:
                raise ValueError(f"two zero rows for {key}")
            zero[key] = dict(r)
        else:
            raise ValueError(f"unknown variant {r['variant']!r}")
    items, seen = [], set()
    for r in noise:
        key = row_key(r)
        if key in seen:
            raise ValueError(f"two noise rows for {key}")
        seen.add(key)
        z = zero.get(key)
        if z is None:
            raise ValueError(f"no zero row for {key}")
        for c in ("view_item", "frame", "frame_path"):
            if z[c] != r[c]:
                raise ValueError(f"{key}: the zero row's {c} differs from the noise row's")
        if any(float(z[c]) != 0.0 for c in ("noise_dx", "noise_dy", "noise_dpsi_deg")):
            raise ValueError(f"{key}: the zero row has nonzero noise")
        if not r["column_id"].startswith(FLOOR_CODE + "_") or key[1] not in TOURS:
            raise ValueError(f"{key}: not a Kat_1 column id or tour")
        items.append({"key": key, "noise": r, "zero": z})
    cols = defaultdict(set)
    for f_, t_, c_ in seen:
        cols[c_].add(t_)
    if (len(items) != N_CROPS or len(zero) != N_CROPS or len(cols) != N_COLUMNS
            or any(v != set(TOURS) for v in cols.values())):
        raise ValueError(f"expected {N_CROPS} Kat_1 crops per variant on {N_COLUMNS} columns x 3 tours, got "
                         f"{len(items)} noise / {len(zero)} zero rows on {len(cols)} columns")
    return {"items": items, "manifest": rel(manifest), "manifest_sha256": sha}


def check_tours_json(reg: dict, path: str = TOURS_JSON, verify: bool = True) -> dict:
    """The registered noise draws, views and frames of the Kat_1 rows equal the robot's record in tours.json."""
    with open(path, "rb") as f:
        data = f.read()
    sha = sha256_bytes(data)
    if verify and read_freeze("step4_real").get(rel(path)) != sha:
        raise Refused(f"{rel(path)} differs from freeze/step4_real.sha256")
    tours = json.loads(data.decode("utf-8"))["floors"][FLOOR]["tours"]
    for it in reg["items"]:
        _, tour, col = it["key"]
        r = it["noise"]
        c = tours[f"tour{tour}"]["columns"][col]
        if c.get("status") != "captured" or c.get("view_item") != r["view_item"] or c.get("frame") != r["frame"]:
            raise ValueError(f"{it['key']}: tours.json disagrees with the manifest (status, view or frame)")
        nz = c["noise"]
        if (float(nz["dx"]), float(nz["dy"]), float(nz["dpsi_deg"])) != registered_draws(r):
            raise ValueError(f"{it['key']}: the manifest's noise is not tours.json's draw")
    return {"path": rel(path), "sha256": sha, "rows_matched": len(reg["items"])}


def registered_draws(noise_row: dict) -> tuple[float, float, float]:
    return tuple(float(noise_row[c]) for c in ("noise_dx", "noise_dy", "noise_dpsi_deg"))


def registered_provenance(path: str = REG_PROVENANCE) -> dict:
    """The registered cut's provenance (real_frames.write_crops), real/crops_manifest.provenance.json."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def registered_frames(path: str = REG_PROVENANCE) -> dict[str, str]:
    """{repo-relative frame path: sha256} recorded by the registered cut (real_frames.write_crops provenance)."""
    return dict(registered_provenance(path)["frames_sha256"])


def check_placement_inputs(reg_prov: dict, reg: dict) -> dict:
    """The inputs that place a crop window (real_frames._inputs_sha256: views.json, the R0 poses and sfm.json cameras
    of both floors, sheet_k13, W6 items.json, p0_common.py) must equal the registered cut's record, at the top level
    of its provenance and in each of its writes, and that record must describe the frozen manifest. Returns the
    inputs' sha256 (geometry inputs only; no image is read)."""
    if reg_prov.get("manifest_sha256") != reg["manifest_sha256"]:
        raise Refused(f"{rel(REG_PROVENANCE)} does not describe the frozen {rel(REG_MANIFEST)}")
    have = RF._inputs_sha256()
    for want in [reg_prov.get("inputs_sha256")] + [w.get("inputs_sha256") for w in reg_prov.get("writes", [])]:
        if want != have:
            want = want or {}
            diff = sorted(p for p in set(want) | set(have) if want.get(p) != have.get(p))
            raise Refused(f"the inputs that place the crop windows differ from the registered cut's record: {diff}")
    return have


# ----------------------------------------------------------------------------------------------- levels, offsets
def parse_levels(text: str, all_levels=LEVELS) -> tuple[int, ...]:
    """'all' -> all_levels; otherwise one level written as a plain integer in LEVELS ('02', '2.0', '3' refused)."""
    t = str(text).strip().lower()
    if t == "all":
        return tuple(all_levels)
    try:
        k = int(t)
    except ValueError:
        raise ValueError(f"--k must be one of {LEVELS} or 'all', got {text!r}") from None
    if str(k) != t or k not in LEVELS:
        raise ValueError(f"--k must be one of {LEVELS} or 'all', got {text!r}")
    return (k,)


def scaled_offsets(k: int, dx: float, dy: float, dpsi_deg: float) -> tuple[float, float, float]:
    """k x the registered draw (+0.0, so that k = 0 gives +0.0 and never -0.0). Exact for k in LEVELS (powers of
    two)."""
    if isinstance(k, bool) or not isinstance(k, int) or k not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}, got {k!r}")
    out = []
    for v in (dx, dy, dpsi_deg):
        v = float(v)
        if not math.isfinite(v):
            raise ValueError(f"a draw is not finite: {v!r}")
        out.append(k * v + 0.0)
    return tuple(out)


# ----------------------------------------------------------------------------------------------- geometry
def box_share(box, window, frame_wh=FRAME_WH) -> float:
    """Share of the box's area, clipped to the frame [0, W] x [0, H], that lies inside the window [x0, x1) x [y0, y1)
    (continuous pixel coordinates). ValueError for an empty clipped box or window."""
    bx0, by0, bx1, by1 = (float(v) for v in box)
    W, H = float(frame_wh[0]), float(frame_wh[1])
    cx0, cy0, cx1, cy1 = max(bx0, 0.0), max(by0, 0.0), min(bx1, W), min(by1, H)
    area = max(cx1 - cx0, 0.0) * max(cy1 - cy0, 0.0)
    if not (math.isfinite(area) and area > 0.0):
        raise ValueError(f"the box {box} has no area inside the frame")
    wx0, wy0, wx1, wy1 = (float(v) for v in window)
    if not (wx1 > wx0 and wy1 > wy0):
        raise ValueError(f"empty window {window}")
    ix = max(min(cx1, wx1) - max(cx0, wx0), 0.0)
    iy = max(min(cy1, wy1) - max(cy0, wy0), 0.0)
    return (ix * iy) / area


def zero_box(view_row: dict) -> tuple[list[float], list[int]]:
    """(the element's zero-noise silhouette box [x0, y0, x1, y1] in frame pixels, the zero-noise window): real_frames
    .project at zero noise and croprule.natural_window's 'box' (= croprule.item_box). Geometry only."""
    L, R, win = RF.project(view_row)
    box = [float(v) for v in croprule.natural_window(L, R)["box"]]
    return box, [int(v) for v in win]


def window_iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = (float(v) for v in a)
    bx0, by0, bx1, by1 = (float(v) for v in b)
    ix = max(min(ax1, bx1) - max(ax0, bx0), 0.0)
    iy = max(min(ay1, by1) - max(ay0, by0), 0.0)
    inter = ix * iy
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def clipped_box(box, frame_wh=FRAME_WH) -> list[float]:
    return [max(float(box[0]), 0.0), max(float(box[1]), 0.0), min(float(box[2]), float(frame_wh[0])),
            min(float(box[3]), float(frame_wh[1]))]


def grey_share(window, frame_wh=FRAME_WH) -> float:
    """Share of a window outside the frame (the grey padding of croprule.cut), from the window alone."""
    x0, y0, x1, y1 = (int(v) for v in window)
    ix = max(min(x1, frame_wh[0]) - max(x0, 0), 0)
    iy = max(min(y1, frame_wh[1]) - max(y0, 0), 0)
    return 1.0 - (ix * iy) / float((x1 - x0) * (y1 - y0))


# ----------------------------------------------------------------------------------------------- cut
def check_identity(k: int, jobs: list[dict], results: list[dict]) -> dict:
    """k = 0 / 1: every crop's JPEG bytes equal the registered zero / noise crop file of the same (floor, tour,
    column), whose bytes must hash to its manifest sha256, and the window equals the registered one."""
    variant = REUSED[k]
    bad = []
    for j, res in zip(jobs, results):
        ref = j["item"][variant]
        with open(os.path.join(ROOT, ref["crop_path"]), "rb") as f:
            ref_bytes = f.read()
        if sha256_bytes(ref_bytes) != ref["sha256"]:
            bad.append(f"{ref['crop_id']}: the registered file differs from its manifest sha256")
        elif res["jpeg"] != ref_bytes:
            bad.append(f"{j['crop_id']}: bytes differ from {ref['crop_id']}")
        if res["window"] != [int(ref[c]) for c in ("x0", "y0", "x1", "y1")]:
            bad.append(f"{j['crop_id']}: window differs from {ref['crop_id']}")
    if bad:
        raise Refused(f"k={k}: {len(bad)} check(s) failed against the registered {variant!r} crops, e.g. {bad[:3]}; "
                      f"nothing was written")
    return {"reference_variant": variant, "n_rows": len(jobs), "n_byte_identical": len(jobs),
            "n_window_identical": len(jobs)}


def cut_level(k: int, root: str = SWEEP, reg: dict | None = None, log=print) -> dict:
    """Cut level k (see the module docstring): every check runs, and every crop is cut and compared, before anything
    is written. Returns a summary."""
    if k not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    root = check_root(root)
    code = code_guard()
    if k not in REUSED:                       # the k0 / k1 byte-identity checks gate every new level
        entries = FreezeList(root).entries()
        for k0 in sorted(REUSED):
            m = manifest_path(k0, root)
            if rel(m) not in entries or not os.path.exists(m) or sha256_file(m) != entries[rel(m)]:
                raise Refused(f"cut k{k0} first: its byte-identity check against the registered "
                              f"{REUSED[k0]!r} crops gates level {k}")
    tours_check = None
    if reg is None:
        reg = load_registered()
        tours_check = check_tours_json(reg)
    reg_prov = registered_provenance()
    placement = check_placement_inputs(reg_prov, reg)          # before any frame is read
    frames_reg = dict(reg_prov["frames_sha256"])
    jobs = []
    for it in reg["items"]:
        r = it["noise"]
        v = RF.view_by_item(r["view_item"])
        if v["floor"] != FLOOR_CODE or v["frame"] != r["frame"] or f"{v['floor']}_{v['key']}" != r["column_id"]:
            raise ValueError(f"{r['crop_id']}: the views.json row does not match the manifest row")
        try:
            if bool(v.get("test_column")) or RF.near_sealed(v):
                raise Refused(f"{r['crop_id']}: flagged test_column or near_sealed")
            RF.assert_not_sealed(v["floor"], v["frame"], v["key"])
        except SystemExit as e:                                   # real_frames' sealed-crop guards exit
            raise Refused(f"{r['crop_id']}: {e}") from None
        werr = RF.window_error(v)
        if werr > RF.WINDOW_TOL_PX:
            raise Refused(f"{r['crop_id']}: D5 gate, the zero-noise window is {werr} px from views.json")
        draws = registered_draws(r)
        jobs.append({"item": it, "view": v, "draws": draws, "offsets": scaled_offsets(k, *draws),
                     "crop_id": sweep_crop_id(k, r["column_id"], it["key"][1])})
    ids = [j["crop_id"] for j in jobs]
    if len(set(ids)) != len(ids):
        raise ValueError("crop ids repeat")
    results: list[dict | None] = [None] * len(jobs)
    frames = {}
    cur, img = None, None
    for i in sorted(range(len(jobs)), key=lambda i: jobs[i]["view"]["frame"]):
        j = jobs[i]
        v = j["view"]
        if v["frame"] != cur:
            fp = RF.frame_path(v["floor"], v["frame"])
            fsha = sha256_file(fp)
            if frames_reg.get(RF.rel(fp)) != fsha:
                raise Refused(f"frame {RF.rel(fp)} differs from the registered cut's record")
            frames[RF.rel(fp)] = fsha
            img = RF.read_frame(v["floor"], v["frame"])
            cur = v["frame"]
        try:
            c = RF.recut(v, *j["offsets"], img=img)
        except SystemExit as e:                                   # a cut equal to a sealed crop's bytes
            raise Refused(f"{j['crop_id']}: {e}") from None
        box0, win0 = zero_box(v)
        results[i] = {"jpeg": c["jpeg_bytes"], "sha256": c["sha256"], "window": [int(x) for x in c["window"]],
                      "scale": float(c["scale"]), "grey_share": float(c["grey_share"]), "box_zero": box0,
                      "window_zero": win0, "true_box_share": box_share(box0, c["window"])}
        del c
    img = None
    identity = check_identity(k, jobs, results) if k in REUSED else None

    cdir = crops_dir(k, root)
    rows, planned = [], []
    for j, res in zip(jobs, results):
        floor, tour, col = j["item"]["key"]
        cpath = os.path.join(cdir, j["crop_id"] + ".jpg")
        dx, dy, dpsi = j["offsets"]
        rows.append({"crop_id": j["crop_id"], "floor": floor, "tour": tour, "column_id": col, "k": str(k),
                     "dx": repr(dx), "dy": repr(dy), "dpsi_deg": repr(dpsi),
                     "window": json.dumps(res["window"], separators=(",", ":")), "sha256": res["sha256"],
                     "path": rel(cpath), "true_box_share": repr(res["true_box_share"])})
        planned.append((cpath, res["jpeg"]))
    man_bytes = csv_bytes(rows, MANIFEST_COLUMNS)
    man = manifest_path(k, root)
    fl = FreezeList(root)
    written = write_guarded(planned + [(man, man_bytes)], fl)
    for cpath, data in planned:
        if sha256_file(cpath) != sha256_bytes(data):
            raise IOError(f"{rel(cpath)} does not hash to its manifest sha256")
    prov_path = provenance_path(k, root)
    history = []
    if os.path.exists(prov_path):
        with open(prov_path, encoding="utf-8") as f:
            old = json.load(f)
        history = old.get("history", []) + [{k_: old.get(k_) for k_ in ("written", "script_sha256",
                                                                          "manifest_sha256")}]
    prov = {"study": "E1, protocol D54", "k": k, "written": now(), "script": rel(SCRIPT),
            "script_sha256": script_sha256(), "code_sha256": code,
            "inputs_sha256": {rel(REG_MANIFEST): reg["manifest_sha256"], rel(REG_PROVENANCE):
                              sha256_file(REG_PROVENANCE), rel(TOURS_JSON): sha256_file(TOURS_JSON),
                              rel(RF.VIEWS_PATH): sha256_file(RF.VIEWS_PATH)},
            "placement_inputs_sha256": placement,
            "placement_inputs_check": "equal to the registered cut's inputs_sha256 (real/crops_manifest.provenance.json"
                                      ", top level and every write)",
            "tours_json_check": tours_check,
            "offset_rule": "k x (noise_dx, noise_dy, noise_dpsi_deg) of the registered noise row, + 0.0",
            "manifest": rel(man), "manifest_sha256": sha256_bytes(man_bytes), "n_rows": len(rows),
            "identity_check": identity, "files_written_now": len(written),
            "frames_sha256": dict(sorted(frames.items())),
            "rows": [{"crop_id": j["crop_id"], "view_item": j["item"]["noise"]["view_item"],
                      "frame": j["item"]["noise"]["frame"], "registered_noise_crop_id": j["item"]["noise"]["crop_id"],
                      "registered_zero_crop_id": j["item"]["zero"]["crop_id"], "draws": list(j["draws"]),
                      "box_zero": res["box_zero"], "window_zero": res["window_zero"], "scale": res["scale"],
                      "grey_share": res["grey_share"]} for j, res in zip(jobs, results)],
            "history": history}
    atomic_write_bytes(prov_path, json_bytes(prov))
    fl.add([man], f"cut k{k}")
    shares = [res["true_box_share"] for res in results]
    summary = {"k": k, "n_rows": len(rows), "manifest": rel(man), "manifest_sha256": sha256_bytes(man_bytes),
               "files_written_now": len(written), "identity_check": identity,
               "true_box_share_min": min(shares), "true_box_share_mean": float(np.mean(shares))}
    log(f"[cut] k{k}: {len(rows)} crops, {len(written)} files written now, identity "
        f"{'n/a' if identity is None else 'ok'}; true_box_share mean {summary['true_box_share_mean']:.4f}, "
        f"min {summary['true_box_share_min']:.4f}")
    return summary


def read_sweep_manifest(k: int, root: str = SWEEP, fl: FreezeList | None = None) -> list[dict]:
    """The rows of manifest_k<K>.csv (listed in the freeze list when fl is given): 150 rows, unique ids and keys, the
    level's k."""
    p = manifest_path(k, root)
    with open(p, "rb") as f:
        data = f.read()
    if fl is not None:
        fl.verify(p, data)
    rows = parse_csv(data, MANIFEST_COLUMNS, rel(p))
    if len(rows) != N_CROPS or len({r["crop_id"] for r in rows}) != N_CROPS or len({row_key(r) for r in rows}) != \
            N_CROPS or any(r["k"] != str(k) or r["floor"] != FLOOR for r in rows):
        raise ValueError(f"{rel(p)}: expected {N_CROPS} unique Kat_1 rows of level {k}")
    return rows


# ----------------------------------------------------------------------------------------------- features
def child_env(cuda: bool) -> dict:
    """The environment of a child process: UTF-8 output; CUDA_VISIBLE_DEVICES as this script was started with when
    cuda is True (features.py), else as now (hidden)."""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    if cuda:
        if _START_CUDA_VISIBLE_DEVICES is None:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = _START_CUDA_VISIBLE_DEVICES
    return env


def gpu_precheck(allow=FEATURES_GPU_ALLOW) -> dict:
    """Before features.py: vlm_baseline.gpu_check with the features allow list (ksdeui.exe plus any --gpu-allow
    name), refused when a listed compute process blocks or is Ollama (D61: one GPU job at a time; the VLM is a GPU
    job, and Ollama 0.40's runner llama-server.exe is not allowed here). Free the GPU with 'ollama stop
    qwen2.5vl:7b' first. A failing nvidia-smi refuses too."""
    import vlm_baseline as VB
    # the VLM's runner is never allowed before features.py, even if named with --gpu-allow (re-review 2026-11-29)
    allow = tuple(a for a in allow if str(a).strip().lower() != "llama-server.exe")
    chk = VB.gpu_check("nvidia-smi", allow)
    if chk.get("error"):
        raise Refused(f"GPU check failed: {chk['error']}")
    blocking = [p for p in chk.get("processes", []) if p.get("class") in ("block", "ollama")]
    if blocking or not chk.get("ok"):
        raise Refused("GPU check refused: another GPU compute job is listed (stop the VLM with 'ollama stop "
                      "qwen2.5vl:7b' first): " + ", ".join(f"{p.get('pid')} {p.get('name')}"
                                                            for p in (blocking or chk.get("blocking", []))))
    return chk


def npz_meta(path: str) -> dict | None:
    """The features.py meta of a feature file, read alone (no feature row is loaded)."""
    with np.load(path) as z:
        return json.loads(str(z["meta"])) if "meta" in z.files else None


def registered_feature_meta(features_dir: str = FEATURES_DIR, verify: bool = True) -> dict:
    """The meta of the registered features/real_noise.npz (freeze/step2b_features.sha256), read alone: the settings
    every feature file computed by this study must share."""
    p = os.path.join(features_dir, "real_noise.npz")
    if verify:
        verify_frozen(p, "step2b_features")
    meta = npz_meta(p)
    if not meta or meta.get("set") != "real_noise":
        raise Refused(f"{rel(p)}: not the registered real_noise set")
    return meta


def check_features(path: str, set_name: str, man_path: str, rows: list[dict], ref: dict) -> dict:
    """A feature file computed by this study matches its manifest and the settings of the registered real features
    (ref, the meta of features/real_noise.npz): set name, list sha256, ids and image sha256 in manifest order, no
    off-size image, (150, 768) finite features; device cuda, TF32 off, fp32, the same versions (torch, numpy,
    python), the same features.py sha256 and the same extractor (train_head.extractor_of: checkpoint, hub code,
    preprocessing, feature, dim). Returns its meta; Refused otherwise."""
    import train_head as TH
    where = rel(path)
    ids, feats, shas, meta = TH._load_npz(path)
    if meta is None:
        raise Refused(f"{where}: no features.py meta")
    if meta.get("set") != set_name or meta.get("list_sha256") != sha256_file(man_path):
        raise Refused(f"{where}: set name or list sha256 does not match {rel(man_path)}")
    if int(meta.get("off_size", -1)) != 0 or meta.get("precision") != "fp32" or feats.shape != (N_CROPS, 768):
        raise Refused(f"{where}: off-size images, precision or shape not as expected")
    if meta.get("device") != "cuda" or meta.get("tf32") is not False:
        raise Refused(f"{where}: device {meta.get('device')!r}, tf32 {meta.get('tf32')!r}; the registered real "
                      f"features were computed on cuda with TF32 off")
    have, want = meta.get("versions") or {}, ref.get("versions") or {}
    if have != want:
        raise Refused(f"{where}: versions differ from the registered real features in "
                      f"{sorted(x for x in set(have) | set(want) if have.get(x) != want.get(x))}")
    if (meta.get("sha256") or {}).get("script") != (ref.get("sha256") or {}).get("script"):
        raise Refused(f"{where}: not computed by the features.py of the registered real features")
    try:
        TH._same_extractor(TH.extractor_of(ref, "features/real_noise.npz"), TH.extractor_of(meta, where),
                           f"{where} vs the registered real features")
    except ValueError as e:
        raise Refused(str(e)) from None
    if list(ids) != [r["crop_id"] for r in rows] or list(shas) != [r["sha256"] for r in rows]:
        raise Refused(f"{where}: ids or image sha256 differ from {rel(man_path)}")
    if not np.isfinite(feats).all():
        raise Refused(f"{where}: non-finite features")
    return meta


def check_feature_file(k: int, root: str = SWEEP, ref: dict | None = None) -> dict:
    """check_features for a level's own file noise_sweep/features/k<K>.npz (k in 2, 4, 8); returns its meta."""
    return check_features(features_path(k, root), f"noise_sweep_k{k}", manifest_path(k, root),
                          read_sweep_manifest(k, root), ref if ref is not None else registered_feature_meta())


def run_features(set_name: str, man: str, out: str, cache_root: str, rows: list[dict], num_workers: int = 8,
                 log=print, runner=subprocess.run, gpu_allow=FEATURES_GPU_ALLOW) -> dict:
    """features.py with the pinned command of the module docstring (cuda, fp32, batch 64, its own cache under
    cache_root), after the torch-version and GPU pre-checks; the output checked by check_features. Returns
    {meta, gpu_check, cache}."""
    ref = registered_feature_meta()
    import torch                                                 # the child runs this same interpreter
    if torch.__version__ != (ref.get("versions") or {}).get("torch"):
        raise Refused(f"torch {torch.__version__} is not the version of the registered real features; nothing was run")
    chk = gpu_precheck(gpu_allow)
    import features as F                                        # frozen; imported here for its cache tag only
    cache = os.path.join(cache_root, F.cache_tag("fp32", "cuda"))
    cmd = [sys.executable, "-B", FEATURES_PY, "--set", set_name, "--list", man, "--ids-col", "crop_id",
           "--path-col", "path", "--out", out, "--device", "cuda", "--batch-size", str(FEATURES_BATCH),
           "--num-workers", str(int(num_workers)), "--precision", "fp32", "--cache-dir", cache]
    log(f"[features] {set_name}: " + " ".join(rel(c) if os.path.isabs(c) else c for c in cmd[1:]))
    r = runner(cmd, cwd=ROOT, env=child_env(cuda=True))
    if r.returncode != 0:
        raise RuntimeError(f"features.py exited {r.returncode} on {set_name}")
    meta = check_features(out, set_name, man, rows, ref)
    return {"meta": meta, "gpu_check": chk, "cache": rel(cache)}


def features_level(k: int, root: str = SWEEP, num_workers: int = 8, log=print, runner=subprocess.run,
                   gpu_allow=FEATURES_GPU_ALLOW) -> dict:
    """features.py on manifest_k<K>.csv (k in 2, 4, 8), pinned to the registered real features' settings; k0 / k1
    reuse the registered feature files (checked only)."""
    root = check_root(root)
    if k in REUSED:
        p = os.path.join(FEATURES_DIR, f"real_{REUSED[k]}.npz")
        sha = verify_frozen(p, "step2b_features")
        log(f"[features] k{k}: reuses the registered {rel(p)} (sha256 {sha[:12]}...); nothing to compute")
        return {"k": k, "reused": rel(p), "sha256": sha}
    if k not in NEW_LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    fl = FreezeList(root)
    rows = read_sweep_manifest(k, root, fl)
    out = features_path(k, root)
    have = fl.entries().get(rel(out))
    if have is not None:
        if not os.path.exists(out) or sha256_file(out) != have:
            raise Refused(f"{rel(out)} is frozen but missing or changed")
        check_feature_file(k, root)
        log(f"[features] k{k}: {rel(out)} already frozen; nothing to compute")
        return {"k": k, "features": rel(out), "sha256": have, "skipped": True}
    res = run_features(f"noise_sweep_k{k}", manifest_path(k, root), out, os.path.join(root, "features", "cache"),
                       rows, num_workers, log, runner, gpu_allow)
    fl.add([out], f"features k{k}")
    return {"k": k, "features": rel(out), "sha256": sha256_file(out), "gpu_check": res["gpu_check"]}


def feature_difference(path: str, rows: list[dict], reg: dict, features_dir: str = FEATURES_DIR,
                       verify: bool = True) -> dict:
    """Differences between the features of a k1 control file and the matched rows of the registered
    features/real_noise.npz (Kat_1 rows only, matched by (floor, tour, column) and image sha256): the largest and the
    mean |difference|, the largest relative L2 distance per row, and the number of identical rows."""
    import train_head as TH
    ids, X, shas, _ = TH._load_npz(path)
    if list(ids) != [r["crop_id"] for r in rows] or list(shas) != [r["sha256"] for r in rows]:
        raise Refused(f"{rel(path)}: ids or image sha256 differ from the k1 manifest")
    Xr, info = level_features(1, rows, reg, verify=verify, features_dir=features_dir)
    a, b = X.astype(np.float64), Xr.astype(np.float64)
    d = np.abs(a - b)
    rl2 = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
    return {"compared_with": info["path"], "n_rows": len(rows), "max_abs_diff": float(d.max()),
            "mean_abs_diff": float(d.mean()), "max_relative_l2": float(rl2.max()),
            "n_rows_identical": int(np.sum(np.all(X == Xr, axis=1)))}


def features_control(root: str = SWEEP, num_workers: int = 8, log=print, runner=subprocess.run,
                     gpu_allow=FEATURES_GPU_ALLOW, models: dict | None = None, reg: dict | None = None,
                     features_dir: str = FEATURES_DIR, verify: bool = True) -> dict:
    """Optional, descriptive (module docstring): features.py on the k1 crops in a fresh cache (the pinned command),
    then the registered heads on those features, into preds/k1_control/ (+ restricted/); a report of the feature
    difference against the matched registered real_noise rows and, when the k1 predictions exist, of the head
    decisions that differ from them."""
    import train_head as TH
    root = check_root(root)
    fl = FreezeList(root)
    man = manifest_path(1, root)
    rows = read_sweep_manifest(1, root, fl)
    out = control_features_path(root)
    have = fl.entries().get(rel(out))
    gchk = None
    if have is None:
        gchk = run_features(CONTROL_SET, man, out, os.path.join(root, "features", f"cache_{CONTROL}"), rows,
                            num_workers, log, runner, gpu_allow)["gpu_check"]
        fl.add([out], "features control k1")
    elif not os.path.exists(out) or sha256_file(out) != have:
        raise Refused(f"{rel(out)} is frozen but missing or changed")
    meta = check_features(out, CONTROL_SET, man, rows, registered_feature_meta(features_dir, verify))
    try:
        ext = TH.extractor_of(meta, rel(out))
    except ValueError as e:
        raise Refused(str(e)) from None
    ids, X, _, _ = TH._load_npz(out)
    models = models if models is not None else load_models()
    files = {}
    for (arm, seed) in sorted(models, key=lambda t: (ARMS.index(t[0]), t[1])):
        m = models[(arm, seed)]
        try:
            TH._same_extractor(m["rec"]["features"]["extractor"], ext, f"{arm}_seed{seed} vs {rel(out)}")
        except ValueError as e:
            raise Refused(str(e)) from None
        files[f"{arm}_seed{seed}.csv"] = TH.predictions_csv(list(ids), arm, seed, TH.predict_proba(m["model"], X))
    planned = [(os.path.join(control_preds_dir(root), n), b) for n, b in files.items()]
    planned += [(os.path.join(control_preds_dir(root, "restricted"), n), restrict_csv_bytes(b))
                for n, b in files.items()]
    written = write_guarded(planned, fl)
    fl.add([p for p, _ in planned], "features control k1: head predictions")
    reg = reg if reg is not None else load_registered()
    report = features_control_report(root, fl, reg, features_dir, verify)
    report = {"study": "E1, protocol D54", "written": now(), "script": rel(SCRIPT), "script_sha256": script_sha256(),
              "gpu_check": gchk, "files_written_now": len(written), **report}
    atomic_write_bytes(control_report_path("features", root), json_bytes(report))
    fd = report["feature_difference"]
    log(f"[features-control] {len(planned)} CSVs ({len(written)} written now); largest |feature difference| "
        f"{fd['max_abs_diff']:.3g} on {fd['n_rows']} rows; decisions changed against k1: "
        f"{report.get('n_decisions_changed', 'k1 not yet predicted')}")
    return report


# ----------------------------------------------------------------------------------------------- predict
def load_models(out_root: str = OUT, verify: bool = True) -> dict:
    """{(arm, seed): {model, rec, path, sha256}} of the registered heads, via train_head.model_paths and load_head;
    each .pt must equal its .json record, and with verify both must equal freeze/step3_models.sha256."""
    import train_head as TH
    fz = read_freeze("step3_models") if verify else {}
    out = {}
    for arm in ARMS:
        for seed in HEAD_SEEDS:
            pt, js = TH.model_paths(out_root, arm, seed)
            sha = sha256_file(pt)
            with open(js, encoding="utf-8") as f:
                rec = json.load(f)
            if rec["model"]["sha256"] != sha:
                raise Refused(f"{rel(pt)}: sha256 differs from its record {rel(js)}")
            if verify and (fz.get(rel(pt)) != sha or fz.get(rel(js)) != sha256_file(js)):
                raise Refused(f"{rel(pt)} or its .json differs from freeze/step3_models.sha256")
            if "extractor" not in rec.get("features", {}):
                raise Refused(f"{rel(js)}: no training extractor recorded")
            model, _ = TH.load_head(pt)
            out[(arm, seed)] = {"model": model, "rec": rec, "path": rel(pt), "sha256": sha}
    return out


def level_features(k: int, rows: list[dict], reg: dict, root: str = SWEEP, fl: FreezeList | None = None,
                   verify: bool = True, features_dir: str = FEATURES_DIR) -> tuple[np.ndarray, dict]:
    """(features in manifest order, info) of a level: k0 / k1 from the registered real_zero / real_noise sets (rows
    matched by (floor, tour, column) through the registered crop id; the feature row's image sha256 must equal the
    sweep crop's), k2 / k4 / k8 from the level's own feature file."""
    import train_head as TH
    if k in REUSED:
        variant = REUSED[k]
        p = os.path.join(features_dir, f"real_{variant}.npz")
        if verify:
            verify_frozen(p, "step2b_features")
        ids, feats, shas, meta = TH._load_npz(p)
        if meta is None or meta.get("set") != f"real_{variant}":
            raise Refused(f"{rel(p)}: not the registered real_{variant} set")
        pos = {s: i for i, s in enumerate(ids)}
        reg_id = {it["key"]: it[variant]["crop_id"] for it in reg["items"]}
        idx = []
        for r in rows:
            i = pos.get(reg_id[row_key(r)])
            if i is None or shas[i] != r["sha256"]:
                raise Refused(f"{r['crop_id']}: no registered feature row with its image sha256")
            idx.append(i)
        X = feats[np.array(idx, dtype=np.int64)]
    else:
        p = features_path(k, root)
        if fl is not None:
            fl.verify(p)
        meta = check_feature_file(k, root, registered_feature_meta(features_dir, verify))
        _, X, _, _ = TH._load_npz(p)
    try:
        extractor = TH.extractor_of(meta, rel(p))
    except ValueError as e:
        raise Refused(str(e)) from None
    info = {"path": rel(p), "sha256": sha256_file(p), "set": meta.get("set"), "device": meta.get("device"),
            "precision": meta.get("precision"), "extractor": extractor}
    return X, info


def restrict_csv_bytes(raw: bytes) -> bytes:
    """restrict_classes.py's rule on a prediction CSV: pred = formwork if p_formwork >= p_concrete else concrete
    (ties to formwork, the lower index), the other columns' text kept."""
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(PRED_COLUMNS)
    for r in rows:
        pf, pc = float(r["p_formwork"]), float(r["p_concrete"])
        pred = "formwork" if pf >= pc else "concrete"
        w.writerow([r["crop_id"], r["model"], r["seed"], pred, r["p_starter_bars"], r["p_formwork"], r["p_concrete"]])
    return buf.getvalue().encode("utf-8")


def rekey_csv(rows_by_key: dict, man_rows: list[dict], where: str) -> bytes:
    """Prediction rows (any crop ids) re-keyed to the sweep crop ids, in manifest order; other columns' text kept."""
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(PRED_COLUMNS)
    for m in man_rows:
        r = rows_by_key.get(row_key(m))
        if r is None:
            raise ValueError(f"{where}: no prediction for {m['crop_id']}")
        w.writerow([m["crop_id"]] + [r[c] for c in PRED_COLUMNS[1:]])
    return buf.getvalue().encode("utf-8")


def registered_kat1_rows(path: str, ids_to_key: dict) -> dict:
    """{(floor, tour, column): row} of a registered prediction CSV, Kat_1 rows only (others dropped as read)."""
    out = {}
    with open(path, "rb") as f:
        rows = parse_csv(f.read(), None, rel(path))
    for r in rows:
        key = ids_to_key.get(r["crop_id"])
        if key is None:
            continue                                             # a Kat_2 row: never kept
        if key in out:
            raise ValueError(f"{rel(path)}: {r['crop_id']} twice")
        out[key] = r
    if len(out) != len(ids_to_key):
        raise ValueError(f"{rel(path)}: {len(out)} of {len(ids_to_key)} Kat_1 rows")
    return out


def vlm_from_registered(k: int, man_rows: list[dict], reg: dict, verify: bool = True,
                        preds_root: str = PREDS_DIR) -> bytes:
    """The registered VLM answers of the variant that level k reproduces, re-keyed to the level's crop ids."""
    variant = REUSED[k]
    p = os.path.join(preds_root, variant, VLM_FILE)
    if verify:
        verify_frozen(p, "step5_preds")
        verify_frozen(p, "vlm_preds")
    rows = registered_kat1_rows(p, {it[variant]["crop_id"]: it["key"] for it in reg["items"]})
    if any(r["model"] != VLM or r["seed"] != "0" for r in rows.values()):
        raise ValueError(f"{rel(p)}: not the VLM seed-0 file")
    return rekey_csv(rows, man_rows, rel(p))


def predict_level(k: int, models: dict, reg: dict, root: str = SWEEP, fl: FreezeList | None = None,
                  verify: bool = True, features_dir: str = FEATURES_DIR, preds_root: str = PREDS_DIR) -> dict:
    """In memory: the heads' CSVs (train_head's bytes), the restricted ones and, for k0 / k1, the registered VLM
    answers re-keyed. Nothing is written."""
    import train_head as TH
    rows = read_sweep_manifest(k, root, fl)
    X, finfo = level_features(k, rows, reg, root, fl, verify, features_dir)
    ids = [r["crop_id"] for r in rows]
    files = {}
    for (arm, seed) in sorted(models, key=lambda t: (ARMS.index(t[0]), t[1])):
        m = models[(arm, seed)]
        try:
            TH._same_extractor(m["rec"]["features"]["extractor"], finfo["extractor"],
                               f"{arm}_seed{seed} vs {finfo['path']}")
        except ValueError as e:                                  # an extractor mismatch is a guard refusal
            raise Refused(str(e)) from None
        files[f"{arm}_seed{seed}.csv"] = TH.predictions_csv(ids, arm, seed, TH.predict_proba(m["model"], X))
    restricted = {name: restrict_csv_bytes(data) for name, data in files.items()}
    if k in REUSED:
        vb = vlm_from_registered(k, rows, reg, verify, preds_root)
        files[VLM_FILE] = vb
        restricted[VLM_FILE] = vb
    return {"k": k, "rows": rows, "files": files, "restricted": restricted, "features": finfo}


def compare_predictions(mine_csv: bytes, ref_rows: dict, man_rows: list[dict], tol: float = PROB_TOL) -> dict:
    """Compare a CSV of the sweep with registered rows {(floor, tour, column): row}: model, seed and pred equal,
    probabilities within tol. Returns {n, n_bad, max_abs_diff, examples}."""
    mine = {r["crop_id"]: r for r in parse_csv(mine_csv, PRED_COLUMNS)}
    n_bad, max_d, ex = 0, 0.0, []
    for m in man_rows:
        a, b = mine.get(m["crop_id"]), ref_rows.get(row_key(m))
        if a is None or b is None:
            n_bad += 1
            ex.append(f"{m['crop_id']}: missing")
            continue
        ok = a["model"] == b["model"] and a["seed"] == b["seed"] and a["pred"] == b["pred"]
        for c in ("p_starter_bars", "p_formwork", "p_concrete"):
            d = abs(float(a[c]) - float(b[c]))
            max_d = max(max_d, d)
            ok = ok and d <= tol
        if not ok:
            n_bad += 1
            if len(ex) < 3:
                ex.append(f"{m['crop_id']}: differs")
    return {"n": len(man_rows), "n_bad": n_bad, "max_abs_prob_diff": max_d, "examples": ex}


def check_reproduction(level_out: dict, reg: dict, verify: bool = True, preds_root: str = PREDS_DIR,
                       restricted_root: str = PREDS_RESTRICTED_DIR) -> dict:
    """k0 / k1: every CSV equals the registered one of its variant on every Kat_1 row (registered decision against
    preds/<variant>, restricted against preds_restricted/<variant>); refused otherwise."""
    k = level_out["k"]
    variant = REUSED[k]
    ids_to_key = {it[variant]["crop_id"]: it["key"] for it in reg["items"]}
    report, bad = {"reference_variant": variant, "files": {}}, []
    for decision, folder, freeze_name in (("registered", preds_root, "step5_preds"),
                                          ("restricted", restricted_root, "after_fact_kat1")):
        files = level_out["files"] if decision == "registered" else level_out["restricted"]
        for name, data in sorted(files.items()):
            ref_path = os.path.join(folder, variant, name)
            if verify:
                verify_frozen(ref_path, freeze_name)
            res = compare_predictions(data, registered_kat1_rows(ref_path, ids_to_key), level_out["rows"])
            report["files"][f"{decision}/{name}"] = {"reference": rel(ref_path), **{x: res[x] for x in
                                                     ("n", "n_bad", "max_abs_prob_diff")}}
            if res["n_bad"]:
                bad.append(f"{decision}/{name}: {res['n_bad']} rows differ, e.g. {res['examples']}")
    if bad:
        raise Refused(f"k={k}: the predictions do not reproduce the registered {variant!r} ones: {bad[:3]}")
    report["max_abs_prob_diff"] = max(v["max_abs_prob_diff"] for v in report["files"].values())
    report["tolerance"] = PROB_TOL
    return report


def write_index(k: int, root: str, updates: dict) -> dict:
    """preds/k<K>/index.json: the sha256 of every CSV in the level's folders plus the given records (merged)."""
    p = os.path.join(preds_dir(k, root), "index.json")
    doc = {}
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            doc = json.load(f)
    earlier = set(doc.get("earlier_script_sha256", []))             # every writer stays on record
    if doc.get("script_sha256"):
        earlier.add(doc["script_sha256"])
    doc["earlier_script_sha256"] = sorted(earlier)
    doc.update(updates)
    for decision in DECISIONS:
        d = preds_dir(k, root, decision)
        doc[f"{decision}_files_sha256"] = ({n: sha256_file(os.path.join(d, n)) for n in sorted(os.listdir(d))
                                            if n.endswith(".csv")} if os.path.isdir(d) else {})
    doc.update({"study": "E1, protocol D54", "k": k, "n_crops": N_CROPS, "script_sha256": script_sha256(),
                "written": now()})
    atomic_write_bytes(p, json_bytes(doc))
    return doc


def write_level_predictions(level_out: dict, models: dict, check: dict | None, root: str, fl: FreezeList,
                            log=print) -> dict:
    k = level_out["k"]
    planned = [(os.path.join(preds_dir(k, root), n), b) for n, b in level_out["files"].items()]
    planned += [(os.path.join(preds_dir(k, root, "restricted"), n), b) for n, b in level_out["restricted"].items()]
    written = write_guarded(planned, fl)
    finfo = dict(level_out["features"])
    finfo.pop("extractor", None)
    write_index(k, root, {"manifest": {"path": rel(manifest_path(k, root)),
                                       "sha256": sha256_file(manifest_path(k, root))},
                          "features": finfo,
                          "models": {f"{a}_seed{s}": {"path": m["path"], "sha256": m["sha256"]}
                                     for (a, s), m in sorted(models.items())},
                          "reproduction_check": check})
    fl.add([p for p, _ in planned], f"predict k{k}")
    log(f"[predict] k{k}: {len(planned)} CSVs ({len(written)} written now)"
        + ("" if check is None else f"; reproduces the registered {check['reference_variant']} predictions "
                                    f"(max |dp| {check['max_abs_prob_diff']:.2e})"))
    return {"k": k, "n_csv": len(planned), "written_now": len(written)}


def predict(levels, root: str = SWEEP, log=print) -> dict:
    """Predict the given levels; k0 and k1 are always computed and checked first, and nothing is written unless both
    reproduce the registered predictions."""
    root = check_root(root)
    reg = load_registered()
    fl = FreezeList(root)
    models = load_models()
    outs = {k: predict_level(k, models, reg, root, fl) for k in sorted(set(levels) | set(REUSED))}
    checks = {k: check_reproduction(outs[k], reg) for k in sorted(REUSED)}
    return {k: write_level_predictions(outs[k], models, checks.get(k), root, fl, log) for k in levels}


# ----------------------------------------------------------------------------------------------- vlm
def vlm_reference(path: str = ENV_JSON, want_sha256: str = ENV_JSON_SHA256) -> dict:
    """The runtime of the registered VLM noise run, whose Kat_1 answers are levels k0 / k1 (re-keyed), from the
    environment record package/env/environment.json (D62; its sha256 must be want_sha256): the entry of
    work/out/cmp728/vlm/run_noise.json, whose recorded sha256 must equal that log's line in freeze/vlm_preds.sha256
    (the log itself is never opened: its counts pool both floors). The entry must show model qwen2.5vl:7b, a digest
    starting with D62's 5ced39df, Ollama 0.40.16 (D62), variant noise, and the prompt sha256, config sha256 and
    script sha256 of the frozen vlm_baseline.py. Returns {model, model_digest, ollama_version, prompt_sha256,
    config_sha256}; Refused otherwise."""
    import vlm_baseline as VB
    with open(path, "rb") as f:
        data = f.read()
    if sha256_bytes(data) != want_sha256:
        raise Refused(f"{rel(path)} is not the registered environment record (its sha256 differs)")
    try:
        runs = [r for r in json.loads(data.decode("utf-8"))["ollama_vlm"]["runs"] if r.get("file") == rel(REG_VLM_LOG)]
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise Refused(f"{rel(path)}: no VLM run records ({type(e).__name__})") from None
    if len(runs) != 1:
        raise Refused(f"{rel(path)}: {len(runs)} records of {rel(REG_VLM_LOG)}, expected 1")
    run = runs[0]
    if run.get("sha256") != read_freeze("vlm_preds").get(rel(REG_VLM_LOG)):
        raise Refused(f"{rel(path)}: its record of {rel(REG_VLM_LOG)} is not the frozen log (freeze/vlm_preds.sha256)")
    ref = {x: run.get(x) for x in VLM_RUNTIME_KEYS}
    ok = {"model": ref["model"] == VB.MODEL, "variant": run.get("variant") == "noise",
          "model_digest": str(ref["model_digest"] or "").startswith(VLM_DIGEST_PREFIX),
          "ollama_version": ref["ollama_version"] == OLLAMA_VERSION,
          "prompt_sha256": ref["prompt_sha256"] == VB.PROMPT_SHA256,
          "config_sha256": ref["config_sha256"] == VB.CONFIG_SHA256,
          "script_sha256": run.get("script_sha256") == VB.SCRIPT_SHA256}
    bad = [x for x, v in ok.items() if not v]
    if bad:
        raise Refused(f"{rel(path)}: the registered VLM run record is not as registered in {bad}")
    return ref


def vlm_precheck(ref: dict, host: str | None = None, client=None) -> dict:
    """Before any VLM call: the local Ollama server's version (/api/version) and the model digest (/api/tags), read
    with vlm_baseline's own client (local hosts only, no proxy), must equal the reference; Refused otherwise, so no
    crop is asked under another runtime."""
    import vlm_baseline as VB
    try:
        c = client if client is not None else VB.OllamaClient(host or VB.DEFAULT_HOST)
        version, digest = c.version(), c.model_digest(VB.MODEL)
    except (VB.TransportError, VB.RefusedError) as e:
        raise Refused(f"the Ollama server could not be checked before the VLM run: {e}") from None
    if version != ref["ollama_version"] or not str(digest or "").startswith(ref["model_digest"]):
        raise Refused(f"the Ollama server runs version {version!r} with {VB.MODEL} digest {str(digest)[:12]!r}..., "
                      f"not the registered Ollama {ref['ollama_version']} and digest {ref['model_digest'][:12]}...; "
                      f"nothing was asked")
    return {"ollama_version": version, "model_digest": digest}


def check_vlm_run_log(log_path: str, ref: dict, csv_path: str, adapter_path: str, n_rows: int) -> dict:
    """vlm_baseline.py's run log of a sweep run must show the reference runtime: the model, a model_digest starting
    with the reference's, the Ollama version and the prompt and config sha256 of the reference, the frozen
    vlm_baseline.py, every answer behind its CSV made by that Ollama version and script (csv_provenance), the GPU
    guard on, no --limit, variant noise, n_rows rows, and the CSV and adapter manifest given. Returns the runtime;
    Refused otherwise (the caller then re-keys nothing). The log is read by code only; nothing of it is printed."""
    import vlm_baseline as VB
    if not os.path.exists(log_path):
        raise Refused(f"{rel(log_path)} does not exist")
    with open(log_path, encoding="utf-8") as f:
        lg = json.load(f)
    digest = str(lg.get("model_digest") or "")
    prov = lg.get("csv_provenance") or {}
    gpu = lg.get("gpu_check") or {}
    ok = {"model": lg.get("model") == ref["model"], "model_digest": digest.startswith(ref["model_digest"]),
          "ollama_version": lg.get("ollama_version") == ref["ollama_version"],
          "prompt_sha256": lg.get("prompt_sha256") == ref["prompt_sha256"],
          "config_sha256": lg.get("config_sha256") == ref["config_sha256"],
          "script_sha256": lg.get("script_sha256") == VB.SCRIPT_SHA256,
          "csv_provenance.ollama_version": set(prov.get("ollama_version") or {}) == {ref["ollama_version"]},
          "csv_provenance.script_sha256": set(prov.get("script_sha256") or {}) == {VB.SCRIPT_SHA256},
          "gpu_check": gpu.get("reason") != "--force-gpu-check-off", "limit": lg.get("limit") == 0,
          "variant": lg.get("variant") == "noise", "rows": (lg.get("counts") or {}).get("rows") == n_rows,
          "preds_csv_sha256": os.path.exists(csv_path) and lg.get("preds_csv_sha256") == sha256_file(csv_path),
          "manifest_sha256": lg.get("manifest_sha256") == sha256_file(adapter_path)}
    bad = [x for x, v in ok.items() if not v]
    if bad:
        raise Refused(f"{rel(log_path)}: the VLM run does not match the registered runtime in {bad}; nothing was "
                      f"re-keyed")
    counts = lg.get("counts") or {}
    return {"model": lg["model"], "model_digest": digest, "ollama_version": lg["ollama_version"],
            "prompt_sha256": lg["prompt_sha256"], "config_sha256": lg["config_sha256"],
            "vlm_baseline_sha256": lg["script_sha256"],
            "asked": {"called": counts.get("called"), "from_cache": counts.get("from_cache")}}


def run_vlm(rows: list[dict], vroot: str, fl: FreezeList, ref: dict, note: str, host: str | None = None,
            gpu_allow=VLM_GPU_ALLOW, log=print, runner=subprocess.run, client=None) -> dict:
    """vlm_baseline.py on an adapter manifest of the given sweep rows (variant 'noise', crop ids 'noise_' + the sweep
    id) with --out-root vroot (its own cache vroot/vlm/calls.jsonl): the server pre-check before it, the run-log check
    after it (Refused otherwise, before anything is re-keyed). Returns the answers keyed by (floor, tour, column),
    the runtime and the paths."""
    pre = vlm_precheck(ref, host, client)
    adapter = [{"crop_id": VLM_PREFIX + r["crop_id"], "variant": "noise", "floor": r["floor"], "tour": r["tour"],
                "column_id": r["column_id"], "crop_path": r["path"], "sha256": r["sha256"]} for r in rows]
    apath = os.path.join(vroot, "manifest_vlm.csv")
    write_guarded([(apath, csv_bytes(adapter, VLM_MANIFEST_COLUMNS))], fl)
    fl.add([apath], f"vlm adapter manifest {note}")
    cmd = [sys.executable, "-B", VLM_PY, "--manifest", apath, "--variant", "noise", "--out-root", vroot]
    if host:
        cmd += ["--host", host]
    for g in gpu_allow:
        cmd += ["--gpu-allow", g]
    log(f"[vlm] {note}: " + " ".join(rel(c) if os.path.isabs(c) else c for c in cmd[1:]))
    r = runner(cmd, cwd=ROOT, env=child_env(cuda=False))
    if r.returncode == 3:
        raise Refused(f"vlm_baseline.py refused {note} (exit 3: host, model, GPU or freeze guard)")
    if r.returncode != 0:
        raise RuntimeError(f"vlm_baseline.py exited {r.returncode} on {note}")
    out_csv = os.path.join(vroot, "preds", "noise", VLM_FILE)
    log_path = os.path.join(vroot, "vlm", "run_noise.json")
    runtime = check_vlm_run_log(log_path, ref, out_csv, apath, len(rows))
    with open(out_csv, "rb") as f:
        got = parse_csv(f.read(), PRED_COLUMNS, rel(out_csv))
    by_id = {r["crop_id"]: r for r in rows}
    rows_by_key = {}
    for g in got:
        if not g["crop_id"].startswith(VLM_PREFIX) or g["model"] != VLM or g["seed"] != "0":
            raise ValueError(f"{rel(out_csv)}: unexpected row {g['crop_id']}")
        m = by_id.get(g["crop_id"][len(VLM_PREFIX):])
        if m is None or row_key(m) in rows_by_key:
            raise ValueError(f"{rel(out_csv)}: unknown or repeated crop {g['crop_id']}")
        rows_by_key[row_key(m)] = g
    if len(rows_by_key) != len(rows):
        raise ValueError(f"{rel(out_csv)}: {len(rows_by_key)} of {len(rows)} crops answered")
    return {"rows_by_key": rows_by_key, "out_csv": out_csv, "log_path": log_path, "adapter": apath,
            "runtime": runtime, "precheck": pre, "n": len(got)}


def runtime_record(level, res: dict, ref: dict, data: bytes) -> dict:
    """The frozen runtime record of a VLM run of the study: only fields that a resumed run reproduces."""
    return {"study": "E1, protocol D54", "level": level,
            "runtime": {x: res["runtime"][x] for x in VLM_RUNTIME_KEYS},
            "vlm_baseline_sha256": res["runtime"]["vlm_baseline_sha256"],
            "reference": {"source": rel(ENV_JSON), "source_sha256": ENV_JSON_SHA256,
                          "registered_run_log": rel(REG_VLM_LOG), **ref},
            "vlm_baseline_csv": rel(res["out_csv"]), "vlm_baseline_csv_sha256": sha256_file(res["out_csv"]),
            "adapter_manifest": rel(res["adapter"]), "adapter_manifest_sha256": sha256_file(res["adapter"]),
            "rekeyed_csv_sha256": sha256_bytes(data)}


def vlm_level(k: int, root: str = SWEEP, host: str | None = None, gpu_allow=VLM_GPU_ALLOW, log=print,
              runner=subprocess.run, client=None) -> dict:
    """vlm_baseline.py on level k (2, 4, 8) through an adapter manifest, under the runtime checks of the module
    docstring; its CSV re-keyed into preds/k<K>/ (+ restricted/), its runtime frozen in vlm/k<K>/runtime_check.json
    and copied into preds/k<K>/index.json."""
    root = check_root(root)
    if k in REUSED:
        log(f"[vlm] k{k}: the registered VLM answers are reused ('predict' writes them)")
        return {"k": k, "reused": f"preds/{REUSED[k]}/{VLM_FILE}"}
    if k not in NEW_LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    fl = FreezeList(root)
    rows = read_sweep_manifest(k, root, fl)
    ref = vlm_reference()
    res = run_vlm(rows, vlm_root(k, root), fl, ref, f"k{k}", host, gpu_allow, log, runner, client)
    data = rekey_csv(res["rows_by_key"], rows, rel(res["out_csv"]))
    rpath = runtime_path(k, root)
    planned = [(os.path.join(preds_dir(k, root), VLM_FILE), data),
               (os.path.join(preds_dir(k, root, "restricted"), VLM_FILE), data),
               (rpath, json_bytes(runtime_record(k, res, ref, data)))]
    written = write_guarded(planned, fl)
    write_index(k, root, {"vlm": {"vlm_baseline_csv": rel(res["out_csv"]),
                                  "vlm_baseline_csv_sha256": sha256_file(res["out_csv"]),
                                  "run_log": rel(res["log_path"]), "run_log_sha256": sha256_file(res["log_path"]),
                                  "adapter_manifest": rel(res["adapter"]),
                                  "adapter_manifest_sha256": sha256_file(res["adapter"]),
                                  "runtime_check": rel(rpath), "runtime_check_sha256": sha256_file(rpath),
                                  **{x: res["runtime"][x] for x in VLM_RUNTIME_KEYS}}})
    fl.add([res["out_csv"]] + [p for p, _ in planned], f"vlm k{k}")
    log(f"[vlm] k{k}: {res['n']} answers re-keyed ({len(written)} files written now); runtime as registered "
        f"(Ollama {res['runtime']['ollama_version']}, digest {res['runtime']['model_digest'][:12]}...)")
    return {"k": k, "n": res["n"], "written_now": len(written), "runtime": res["runtime"]}


def answer_agreement(ref: dict, new: dict) -> dict:
    """Label-free agreement of two answer sets on the same crops {key: pred}: counts, share and the cross-table
    (reference answer -> new answer; score.py's classes, then 'invalid' for any answer that is not a class)."""
    if set(ref) != set(new):
        raise ValueError("the two answer sets cover different crops")
    names = list(CLASSES) + ["invalid"]
    cross = {a: {b: 0 for b in names} for a in names}
    agree = 0
    for x in sorted(ref):
        a, b = names[S.pred_index(ref[x])], names[S.pred_index(new[x])]
        cross[a][b] += 1
        agree += a == b
    return {"n": len(ref), "n_agree": agree, "share_agree": agree / len(ref) if ref else None,
            "reference_x_new": cross}


def vlm_control(root: str = SWEEP, host: str | None = None, gpu_allow=VLM_GPU_ALLOW, log=print,
                runner=subprocess.run, client=None, reg: dict | None = None, verify: bool = True,
                preds_root: str = PREDS_DIR) -> dict:
    """Optional, label-free, descriptive (module docstring): the k1 crops asked again in a fresh cache
    noise_sweep/vlm/k1_control under the checks of 'vlm'; the answers frozen in preds/k1_control/, the runtime in
    vlm/k1_control/runtime_check.json, and the agreement with the registered answers in vlm/k1_control/control.json."""
    root = check_root(root)
    fl = FreezeList(root)
    rows = read_sweep_manifest(1, root, fl)
    reg = reg if reg is not None else load_registered()
    ref = vlm_reference()
    vroot = vlm_root(CONTROL, root)
    fresh = not os.path.exists(os.path.join(vroot, "vlm", "calls.jsonl"))
    res = run_vlm(rows, vroot, fl, ref, CONTROL, host, gpu_allow, log, runner, client)
    data = rekey_csv(res["rows_by_key"], rows, rel(res["out_csv"]))
    rpath = runtime_path(CONTROL, root)
    planned = [(os.path.join(control_preds_dir(root), VLM_FILE), data),
               (rpath, json_bytes(runtime_record(CONTROL, res, ref, data)))]
    written = write_guarded(planned, fl)
    fl.add([res["out_csv"]] + [p for p, _ in planned], "vlm control k1")
    rep = vlm_control_report(root, fl, reg, verify, preds_root)
    report = {"study": "E1, protocol D54", "written": now(), "script": rel(SCRIPT), "script_sha256": script_sha256(),
              "cache": rel(os.path.join(vroot, "vlm", "calls.jsonl")), "cache_was_new_at_start": fresh,
              "asked": res["runtime"]["asked"], "files_written_now": len(written), **rep}
    atomic_write_bytes(control_report_path("vlm", root), json_bytes(report))
    ag = rep["agreement_with_registered"]
    log(f"[vlm-control] {len(rows)} crops asked again: " + (f"{ag['n_agree']} answers equal the registered ones"
                                                            if isinstance(ag, dict) else str(ag)))
    return report


# ----------------------------------------------------------------------------------------------- analyse: core
def bootstrap_weights(n: int, b: int = B, seed: int = BOOT_SEED) -> np.ndarray:
    """(b, n) draw counts of every column from score.bootstrap_column_draws (the scorer's own resamples)."""
    W = np.empty((b, n), dtype=np.float64)
    for i, idx in enumerate(S.bootstrap_column_draws(n, b, seed)):
        W[i] = np.bincount(idx, minlength=n)
    return W


def column_counts(preds: dict, column_keys: list[list[tuple]]) -> np.ndarray:
    """(n, 4) counts of each column's crop predictions: classes in score.py's order, then 'no valid prediction'. A
    crop without a prediction is an error."""
    counts = np.zeros((len(column_keys), S.K + 1), dtype=np.int64)
    for j, keys in enumerate(column_keys):
        for key in keys:
            if key not in preds:
                raise ValueError(f"no prediction for {key}")
            counts[j, S.pred_index(preds[key])] += 1
    return counts


def ratio_draws(W: np.ndarray, num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Draw values sum(num over the drawn columns) / sum(den over them); NaN where the denominator is 0."""
    a = W @ np.asarray(num, dtype=np.float64)
    d = W @ np.asarray(den, dtype=np.float64)
    out = np.full(a.shape, np.nan)
    np.divide(a, d, out=out, where=d > 0)
    return out


def run_outcomes(counts: np.ndarray, W: np.ndarray) -> dict:
    """One run: exact not-concrete and starter_bars shares, their draws, the predicted-class counts."""
    total = counts.sum(axis=1)
    nc = total - counts[:, CONC]
    n = int(total.sum())
    return {"n": n, "nc": Fraction(int(nc.sum()), n), "sb": Fraction(int(counts[:, SB].sum()), n),
            "nc_draws": ratio_draws(W, nc, total), "sb_draws": ratio_draws(W, counts[:, SB], total),
            "pred_counts": {name: int(counts[:, c].sum()) for c, name in enumerate(list(CLASSES) +
                                                                                    ["no_valid_prediction"])}}


def model_outcomes(runs: dict) -> dict:
    """A model over its seeds: exact seed means and the draws of the seed mean."""
    seeds = sorted(runs)
    nc = sum((runs[s]["nc"] for s in seeds), Fraction(0)) / len(seeds)
    sb = sum((runs[s]["sb"] for s in seeds), Fraction(0)) / len(seeds)
    return {"seeds": seeds, "nc": nc, "sb": sb,
            "nc_draws": np.mean([runs[s]["nc_draws"] for s in seeds], axis=0),
            "sb_draws": np.mean([runs[s]["sb_draws"] for s in seeds], axis=0),
            "per_seed_nc": {str(s): runs[s]["nc"] for s in seeds},
            "per_seed_sb": {str(s): runs[s]["sb"] for s in seeds},
            "pred_counts": {c: sum(runs[s]["pred_counts"][c] for s in seeds) for c in runs[seeds[0]]["pred_counts"]},
            "n_per_seed": runs[seeds[0]]["n"]}


def snap(d: np.ndarray) -> np.ndarray:
    return np.where(np.abs(d) < S.SNAP, 0.0, d)


def paired_difference(a_exact: Fraction, a_draws: np.ndarray, b_exact: Fraction, b_draws: np.ndarray) -> dict:
    """a - b on the same draws: exact point value, 95% interval, share of draws <= 0 (score.py's convention)."""
    d = snap(np.asarray(a_draws) - np.asarray(b_draws))
    value = a_exact - b_exact
    return {"value": float(value), "value_exact": str(value), "ci95": S.percentile_interval(d),
            "share_draws_le_0": float(np.mean(d <= 0))}


def e1a_verdict(diff: dict) -> dict:
    """E1-a for one model from its k8 - k1 paired difference: holds iff the exact point value is > 0 and the 95%
    interval's lower end is > 0."""
    point = Fraction(diff["value_exact"]) > 0
    interval = diff["ci95"][0] > 0
    return {"verdict": "holds" if point and interval else "does not hold", "point_rule_met": point,
            "interval_rule_met": interval, "k8_minus_k1": diff}


def transitions(p_ref: dict, p_new: dict, column_keys: list[list[tuple]]) -> dict:
    """Per column (n,) counts of the crop answers that change between two levels (one run): new_nc = concrete at the
    reference level and not concrete at the new one, new_sb = of those, starter_bars at the new one; back = not
    concrete at the reference and concrete at the new one; other = not concrete at both with another class."""
    n = len(column_keys)
    out = {x: np.zeros(n, dtype=np.int64) for x in ("new_nc", "new_sb", "back", "other")}
    for j, keys in enumerate(column_keys):
        for key in keys:
            a, b = S.pred_index(p_ref[key]), S.pred_index(p_new[key])
            if a == CONC and b != CONC:
                out["new_nc"][j] += 1
                out["new_sb"][j] += b == SB
            elif a != CONC and b == CONC:
                out["back"][j] += 1
            elif a != CONC and b != CONC and a != b:
                out["other"][j] += 1
    return out


E1B_DEFINITIONS = {
    "extra_not_concrete": "the (crop, seed) answers that are concrete at k = 1 and not concrete at k = 8, paired by "
                          "crop and seed and pooled over the arm's seeds",
    "starter_bars_share": "the registered reading, which decides E1-b: the extra not-concrete answers answered "
                          "starter_bars at k = 8 over their count, both pooled over the arm's seeds (exact); E1-b "
                          "holds iff it is at least exactly 4/5 for every head arm",
    "starter_bars_share_seed_mean": "descriptive: the mean over the arm's seeds of the per-seed shares (exact); None "
                                    "when a seed has no extra answer",
    "pooled_share_ci95_descriptive": "descriptive pooled-ratio interval: on each column-bootstrap draw (the scorer's "
                                     "draws, B = 10000, seed 0) the starter_bars count over the extra not-concrete "
                                     "count, both summed over the drawn columns and the arm's seeds; only the draws "
                                     "with at least one extra answer are used (n_draws_without_extra_answers are "
                                     "left out); not the Section 27 seed-mean interval",
    "net_reading": "descriptive: (SB8 - SB1) / (NC8 - NC1), the change of the starter_bars count over the change of "
                   "the not-concrete count from k = 1 to k = 8, pooled over the arm's seeds"}


def e1b_arm(per_seed: dict, W: np.ndarray, per_seed_counts: dict | None = None) -> dict:
    """E1-b statistics of one head arm from {seed: transitions(k1 -> k8)}, pooled over its seeds (the registered
    reading), with the seed-mean share and the pooled-ratio interval (descriptive; E1B_DEFINITIONS);
    per_seed_counts ({seed: (counts k1, counts k8)}) adds the net reading (SB8 - SB1) / (NC8 - NC1)."""
    seeds = sorted(per_seed)
    tot = {x: sum(per_seed[s][x] for s in seeds) for x in ("new_nc", "new_sb", "back", "other")}
    n_new, n_sb = int(tot["new_nc"].sum()), int(tot["new_sb"].sum())
    share = Fraction(n_sb, n_new) if n_new else None
    seed_share = {s: (Fraction(int(per_seed[s]["new_sb"].sum()), int(per_seed[s]["new_nc"].sum()))
                      if per_seed[s]["new_nc"].sum() else None) for s in seeds}
    seed_mean = (sum(seed_share.values(), Fraction(0)) / len(seeds)
                 if seeds and all(v is not None for v in seed_share.values()) else None)
    draws = ratio_draws(W, tot["new_sb"], tot["new_nc"])
    finite = draws[np.isfinite(draws)]
    out = {"seeds": seeds, "extra_not_concrete": n_new, "of_which_starter_bars": n_sb,
           "starter_bars_share": None if share is None else float(share),
           "starter_bars_share_exact": None if share is None else str(share),
           "starter_bars_share_seed_mean": None if seed_mean is None else float(seed_mean),
           "starter_bars_share_seed_mean_exact": None if seed_mean is None else str(seed_mean),
           "pooled_share_ci95_descriptive": S.percentile_interval(finite) if len(finite) else None,
           "n_draws_without_extra_answers": int(len(draws) - len(finite)),
           "per_seed": {str(s): {"extra_not_concrete": int(per_seed[s]["new_nc"].sum()),
                                 "of_which_starter_bars": int(per_seed[s]["new_sb"].sum()),
                                 "starter_bars_share": None if seed_share[s] is None else float(seed_share[s]),
                                 "starter_bars_share_exact": None if seed_share[s] is None else str(seed_share[s])}
                        for s in seeds},
           "back_to_concrete": int(tot["back"].sum()), "not_concrete_class_changed": int(tot["other"].sum())}
    if per_seed_counts is not None:
        nc1 = sum(int((c1.sum(axis=1) - c1[:, CONC]).sum()) for c1, _ in per_seed_counts.values())
        nc8 = sum(int((c8.sum(axis=1) - c8[:, CONC]).sum()) for _, c8 in per_seed_counts.values())
        sb1 = sum(int(c1[:, SB].sum()) for c1, _ in per_seed_counts.values())
        sb8 = sum(int(c8[:, SB].sum()) for _, c8 in per_seed_counts.values())
        out["net_reading"] = {"not_concrete_k1": nc1, "not_concrete_k8": nc8, "starter_bars_k1": sb1,
                              "starter_bars_k8": sb8,
                              "ratio": float(Fraction(sb8 - sb1, nc8 - nc1)) if nc8 != nc1 else None}
    return out


def e1b_verdict(arms: dict) -> dict:
    """E1-b over the head arms: holds iff every arm's pooled starter_bars share is >= 0.8 (exact). An arm below 0.8
    decides 'does not hold' even when another arm has no share; otherwise a missing share makes it 'not evaluable'."""
    have = {a: arms[a] for a in ARMS if arms.get(a) is not None and arms[a]["starter_bars_share_exact"] is not None}
    low = [a for a in ARMS if a in have and Fraction(have[a]["starter_bars_share_exact"]) < E1B_MIN]
    if low:
        return {"verdict": "does not hold", "arms_below_0.8": low,
                "arms_without_share": [a for a in ARMS if a not in have]}
    missing = [a for a in ARMS if arms.get(a) is None]
    if missing:
        return {"verdict": "not evaluable", "reason": f"no k1 / k8 data for {missing}", "arms_below_0.8": []}
    none = [a for a in ARMS if a not in have]
    if none:
        return {"verdict": "not evaluable", "reason": f"no extra not-concrete answer at k = 8 for {none}",
                "arms_below_0.8": []}
    return {"verdict": "holds", "arms_below_0.8": []}


def describe(values) -> dict:
    v = np.asarray(list(values), dtype=np.float64)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
            "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)), "min": float(v.min()),
            "max": float(v.max())}


# ----------------------------------------------------------------------------------------------- analyse
def _scored_columns(reg: dict, slog: list) -> tuple[list, list, dict]:
    """(columns sorted by (floor, column_id), their crop keys sorted by tour, data notes) from score.py's readers."""
    expected = S.expected_columns([FLOOR], slog)
    all_crops, _ = S.read_manifest(REG_MANIFEST, "manifest", slog)
    noise = S.select_variant(all_crops, "noise")
    labels = S.read_labels(USER_LABELS, 1, slog)
    table = S.check_tours(S.read_tours(TOURS_SCORE, slog), [FLOOR], expected)
    crops, excluded = S.split_by_status(noise, table, [FLOOR], expected)
    colmap = defaultdict(list)
    for c in crops:
        if c.floor == FLOOR:
            colmap[(c.floor, c.column_id)].append((c.floor, c.tour, c.column_id))
    columns = sorted(k for k in colmap if labels.by_column.get(k) in S.CLASSES)
    if len(columns) != N_COLUMNS or any(labels.by_column[k] != "concrete" for k in columns):
        raise Refused(f"expected {N_COLUMNS} scored Kat_1 columns, all labelled concrete")
    keys = [sorted(colmap[c], key=lambda t: t[1]) for c in columns]
    if any([t for _, t, _ in ks] != list(TOURS) for ks in keys):
        raise Refused("every scored column must have one crop per tour 0, 1, 2")
    if {x for ks in keys for x in ks} != {it["key"] for it in reg["items"]}:
        raise Refused("the scored crops are not the registered Kat_1 noise crops")
    notes = {"n_columns": len(columns), "n_crops": sum(len(ks) for ks in keys), "excluded_by_status": excluded,
             "labels": {"labeler": labels.labeler, "n_items": labels.n_items, "all_scored_concrete": True}}
    return columns, keys, notes


def _load_level(k: int, root: str, fl: FreezeList, reg: dict) -> dict | None:
    """A level's manifest rows, the predictions {decision: {(model, seed): {key: pred}}} of the files that exist, and
    the checks of the manifest against the registered draws and the geometry."""
    if not os.path.exists(manifest_path(k, root)):
        return None
    rows = read_sweep_manifest(k, root, fl)
    by_key = {it["key"]: it for it in reg["items"]}
    if {row_key(r) for r in rows} != set(by_key):
        raise Refused(f"level {k}: the manifest's crops are not the registered Kat_1 noise crops")
    id_to_key = {r["crop_id"]: row_key(r) for r in rows}
    geo = {}
    for r in rows:
        it = by_key[row_key(r)]
        want = scaled_offsets(k, *registered_draws(it["noise"]))
        if (float(r["dx"]), float(r["dy"]), float(r["dpsi_deg"])) != want:
            raise Refused(f"{r['crop_id']}: offsets are not k x the registered draws")
        box0, win0 = zero_box(RF.view_by_item(it["noise"]["view_item"]))
        win = json.loads(r["window"])
        if repr(box_share(box0, win)) != r["true_box_share"]:
            raise Refused(f"{r['crop_id']}: true_box_share does not follow from the geometry")
        geo[row_key(r)] = {"dx": float(r["dx"]), "dy": float(r["dy"]), "dpsi": float(r["dpsi_deg"]),
                           "window": win, "box0": box0, "share": float(r["true_box_share"])}
    preds = {d: {} for d in DECISIONS}
    pred_rows = {d: {} for d in DECISIONS}
    files = {}
    for decision in DECISIONS:
        folder = preds_dir(k, root, decision)
        for model in MODELS:
            for seed in MODEL_SEEDS[model]:
                p = os.path.join(folder, f"{model}_seed{seed}.csv")
                if not os.path.exists(p):
                    continue
                out, files[rel(p)] = read_pred_file(p, fl, id_to_key, model, seed)
                pred_rows[decision][(model, seed)] = out
                preds[decision][(model, seed)] = {x: r["pred"] for x, r in out.items()}
    return {"rows": rows, "geo": geo, "preds": preds, "pred_rows": pred_rows, "files": files,
            "manifest_sha256": fl.verify(manifest_path(k, root))}


def read_pred_file(p: str, fl: FreezeList, id_to_key: dict, model: str, seed: int) -> tuple[dict, str]:
    """({(floor, tour, column): row}, sha256) of a prediction CSV of the study: listed in the freeze list with its
    current hash, the contract columns, one row per crop of the manifest (id_to_key), of the given model and seed."""
    with open(p, "rb") as f:
        data = f.read()
    sha = fl.verify(p, data)
    out = {}
    for r in parse_csv(data, PRED_COLUMNS, rel(p)):
        if r["model"] != model or r["seed"] != str(seed) or r["crop_id"] not in id_to_key:
            raise Refused(f"{rel(p)}: unexpected row {r['crop_id']}")
        out[id_to_key[r["crop_id"]]] = r
    if len(out) != N_CROPS:
        raise Refused(f"{rel(p)}: {len(out)} of {N_CROPS} crops")
    return out, sha


def _model_table(levels: dict, decision: str, keys: list, W: np.ndarray, excluded: dict | None = None) -> dict:
    """{model: {'per_level': {k: outcomes}, 'not_concrete_minus_k1' / '_k0': {k: paired difference}, '_exact': {k:
    model_outcomes of the levels with every seed}}} of one decision. excluded {(model, k): reason}: a level whose
    answers are not used ('not evaluable', e.g. a VLM runtime that is not the registered one)."""
    excluded = excluded or {}
    out = {}
    for model in MODELS:
        per, exact = {}, {}
        for k in LEVELS:
            if (model, k) in excluded:
                per[str(k)] = {"status": "not evaluable", "reason": excluded[(model, k)]}
                continue
            lv = levels.get(k)
            runs = {}
            if lv is not None:
                for s in MODEL_SEEDS[model]:
                    pr = lv["preds"][decision].get((model, s))
                    if pr is not None:
                        runs[s] = run_outcomes(column_counts(pr, keys), W)
            if not runs:
                per[str(k)] = {"status": "not run"}
                continue
            mo = model_outcomes(runs)
            missing = [s for s in MODEL_SEEDS[model] if s not in runs]
            per[str(k)] = {"status": "evaluated" if not missing else "incomplete", "seeds": mo["seeds"],
                           "missing_seeds": missing, "n_crops_per_seed": mo["n_per_seed"],
                           "not_concrete_share": float(mo["nc"]), "not_concrete_share_exact": str(mo["nc"]),
                           "not_concrete_ci95": S.percentile_interval(mo["nc_draws"]),
                           "not_concrete_per_seed": {s: float(v) for s, v in mo["per_seed_nc"].items()},
                           "starter_bars_share": float(mo["sb"]), "starter_bars_share_exact": str(mo["sb"]),
                           "starter_bars_ci95": S.percentile_interval(mo["sb_draws"]),
                           "starter_bars_per_seed": {s: float(v) for s, v in mo["per_seed_sb"].items()},
                           "predicted_counts_summed_over_seeds": mo["pred_counts"]}
            if not missing:
                exact[k] = mo
        diffs = {}
        for ref in (1, 0):
            dd = {}
            for k in LEVELS:
                if k == ref:
                    continue
                if k in exact and ref in exact:
                    dd[str(k)] = paired_difference(exact[k]["nc"], exact[k]["nc_draws"], exact[ref]["nc"],
                                                   exact[ref]["nc_draws"])
                    dd[str(k)]["starter_bars"] = paired_difference(exact[k]["sb"], exact[k]["sb_draws"],
                                                                   exact[ref]["sb"], exact[ref]["sb_draws"])
                else:
                    dd[str(k)] = {"status": "not evaluable", "reason": excluded.get((model, k)) or excluded.get(
                        (model, ref)) or "a level or a seed was not run"}
            diffs[f"not_concrete_minus_k{ref}"] = dd
        out[model] = {"per_level": per, **diffs, "_exact": exact}
    return out


def _cross_checks(levels: dict, tables: dict, keys: list, reg: dict) -> tuple[dict, list[dict]]:
    """k0 / k1 equal the registered predictions (Kat_1 rows), and the final_kat1_summary values (when present).
    Returns (the checks, [{path, sha256}] of every registered file compared, each verified against its freeze
    record)."""
    out, compared = {}, {}
    for k, variant in REUSED.items():
        lv = levels.get(k)
        if lv is None:
            out[f"k{k}_equals_registered_{variant}"] = "not run"
            continue
        ids_to_key = {it[variant]["crop_id"]: it["key"] for it in reg["items"]}
        n_files, bad, these = 0, [], []
        for decision, folder, freeze_name in (("registered", PREDS_DIR, "step5_preds"),
                                              ("restricted", PREDS_RESTRICTED_DIR, "after_fact_kat1")):
            for (model, seed), pr in lv["preds"][decision].items():
                ref_path = os.path.join(folder, variant, f"{model}_seed{seed}.csv")
                compared[rel(ref_path)] = verify_frozen(ref_path, freeze_name)
                these.append(rel(ref_path))
                ref = registered_kat1_rows(ref_path, ids_to_key)
                n_files += 1
                if any(ref[key]["pred"] != pr[key] for key in pr):
                    bad.append(f"{decision}/{model}_seed{seed}")
        if bad:
            raise Refused(f"k{k}: predictions differ from the registered {variant} ones: {bad[:3]}")
        out[f"k{k}_equals_registered_{variant}"] = {"files_compared": n_files,
                                                     "all_preds_equal": True if n_files else "no file compared",
                                                     "files": sorted(these)}
    if os.path.exists(FINAL_SUMMARY):
        compared[rel(FINAL_SUMMARY)] = sha256_file(FINAL_SUMMARY)
        with open(FINAL_SUMMARY, encoding="utf-8") as f:
            fs = json.load(f)
        res, bad = {}, []
        for k, variant in REUSED.items():
            for decision in DECISIONS:
                ref = fs["sets"].get(f"{decision}_{variant}", {}).get("models", {})
                for model in MODELS:
                    mo = tables[decision][model]["_exact"].get(k)
                    if mo is None or model not in ref:
                        continue
                    per = {s: float(v) for s, v in mo["per_seed_nc"].items()}
                    d_seed = max(abs(per[s] - ref[model]["false_alarm_share_per_seed"][s]) for s in per)
                    ci = S.percentile_interval(mo["nc_draws"])
                    d_ci = max(abs(a - b) for a, b in zip(ci, ref[model]["false_alarm_share_ci95"]))
                    res[f"k{k}/{decision}/{model}"] = {"max_abs_diff_per_seed": d_seed, "max_abs_diff_ci95": d_ci}
                    if d_seed > CROSS_TOL or d_ci > CROSS_TOL:
                        bad.append(f"k{k}/{decision}/{model}")
        if bad:
            raise Refused(f"the k0 / k1 shares differ from {rel(FINAL_SUMMARY)}: {bad[:3]}")
        out["final_kat1_summary"] = {"path": rel(FINAL_SUMMARY), "sha256": compared[rel(FINAL_SUMMARY)],
                                     "tolerance": CROSS_TOL, "compared": res}
    else:
        out["final_kat1_summary"] = "absent; not compared"
    return out, [{"path": p, "sha256": h} for p, h in sorted(compared.items())]


def _geometry(levels: dict, keys: list) -> dict:
    flat = [x for ks in keys for x in ks]
    out = {}
    g0 = levels.get(0)
    for k in LEVELS:
        lv = levels.get(k)
        if lv is None:
            out[str(k)] = {"status": "not run"}
            continue
        g = lv["geo"]
        rec = {"offset_xy_m": describe(math.hypot(g[x]["dx"], g[x]["dy"]) for x in flat),
               "offset_heading_deg": describe(abs(g[x]["dpsi"]) for x in flat),
               "true_box_share": describe(g[x]["share"] for x in flat),
               "share_true_box_below_1": float(np.mean([g[x]["share"] < 1.0 for x in flat])),
               "share_true_box_below_0.9": float(np.mean([g[x]["share"] < 0.9 for x in flat])),
               "share_true_box_below_0.5": float(np.mean([g[x]["share"] < 0.5 for x in flat]))}
        cx, cy = [], []
        for x in flat:
            wx0, wy0, wx1, wy1 = g[x]["window"]
            b = clipped_box(g[x]["box0"])
            cx.append(abs(0.5 * (b[0] + b[2]) - 0.5 * (wx0 + wx1)) / (wx1 - wx0))
            cy.append(abs(0.5 * (b[1] + b[3]) - 0.5 * (wy0 + wy1)) / (wy1 - wy0))
        rec["box_centre_offset_in_window_widths"] = describe(cx)
        rec["box_centre_offset_in_window_heights"] = describe(cy)
        rec["grey_share"] = describe(grey_share(g[x]["window"]) for x in flat)
        if g0 is not None:
            rec["window_iou_with_k0"] = describe(window_iou(g[x]["window"], g0["geo"][x]["window"]) for x in flat)
            rec["window_width_ratio_to_k0"] = describe(
                (g[x]["window"][2] - g[x]["window"][0]) / (g0["geo"][x]["window"][2] - g0["geo"][x]["window"][0])
                for x in flat)
        out[str(k)] = rec
    return out


def _relation(levels: dict, tables: dict, geometry: dict) -> dict:
    """The not-concrete share against the geometry outcome: per level, and in true_box_share bins pooled over the
    levels (seed means; crop-levels of one crop are not independent)."""
    per_level = {}
    for k in LEVELS:
        g = geometry[str(k)]
        if g.get("status") == "not run":
            continue
        per_level[str(k)] = {"true_box_share_mean": g["true_box_share"]["mean"],
                             "window_iou_with_k0_mean": g.get("window_iou_with_k0", {}).get("mean"),
                             "not_concrete_share": {f"{d}/{m}": tables[d][m]["per_level"][str(k)].get(
                                 "not_concrete_share") for d in DECISIONS for m in MODELS
                                 if not (d == "restricted" and m == VLM)}}
    bins = {}
    for lo, hi, name in SHARE_BINS:
        sel = []
        for k, lv in levels.items():
            if lv is None:
                continue
            for x, g in lv["geo"].items():
                s = g["share"]
                if (s == 1.0) if name == "1" else (lo <= s < hi):
                    sel.append((k, x))
        rec = {"n_crop_levels": len(sel), "levels": sorted({k for k, _ in sel}), "not_concrete_share": {},
               "n_crop_levels_per_model": {}}
        for d in DECISIONS:
            for m in MODELS:
                if d == "restricted" and m == VLM:
                    continue
                run_levels = {k for k, lv in levels.items() if lv is not None
                              and all((m, s) in lv["preds"][d] for s in MODEL_SEEDS[m])}
                sel_m = [(k, x) for k, x in sel if k in run_levels]
                vals = [np.mean([S.pred_index(levels[k]["preds"][d][(m, s)][x]) != CONC for k, x in sel_m])
                        for s in MODEL_SEEDS[m]] if sel_m else []
                rec["not_concrete_share"][f"{d}/{m}"] = float(np.mean(vals)) if vals else None
                rec["n_crop_levels_per_model"][f"{d}/{m}"] = len(sel_m)
        bins[name] = rec
    return {"per_level": per_level, "true_box_share_bins": bins,
            "note": "a model is pooled over the levels at which all its seeds were run"}


# ------------------------------------------------------------------------------------- analyse: runtime, controls
def runtime_status(rpath: str, ref: dict, csv_paths: list[str], fl: FreezeList) -> tuple[str | None, dict | None]:
    """(None, or the reason why the VLM answers it covers are not used; the record) of a frozen VLM runtime record:
    listed in the freeze list with its current hash, equal to the reference (a model digest starting with the
    reference's; model, Ollama version, prompt and config sha256 equal), and naming the re-keyed CSVs given."""
    if not os.path.exists(rpath):
        return f"no runtime record {rel(rpath)}", None
    with open(rpath, "rb") as f:
        data = f.read()
    fl.verify(rpath, data)
    rec = json.loads(data.decode("utf-8"))
    rt = rec.get("runtime") or {}
    bad = [x for x in VLM_RUNTIME_KEYS if x != "model_digest" and rt.get(x) != ref[x]]
    if not str(rt.get("model_digest") or "").startswith(ref["model_digest"]):
        bad.append("model_digest")
    if {sha256_file(p) for p in csv_paths} != {rec.get("rekeyed_csv_sha256")}:
        bad.append("rekeyed_csv_sha256")
    if bad:
        return f"its runtime record differs from the registered VLM run in {bad}", rec
    return None, rec


def _vlm_runtime(levels: dict, root: str, fl: FreezeList) -> tuple[dict, dict]:
    """The VLM's runtime at levels 2, 4 and 8 against the registered reference (vlm_reference): per level
    'evaluated', 'not run' (no VLM CSV) or 'not evaluable' (its runtime record is missing or differs from the
    reference, the reference record fails its check, or the levels' records disagree). The VLM answers of a 'not
    evaluable' level are dropped from levels. Returns (report, {(VLM, k): reason})."""
    try:
        ref, ref_error = vlm_reference(), None
    except Refused as e:
        ref, ref_error = None, str(e)
    per, excluded, evaluated = {}, {}, {}
    for k in NEW_LEVELS:
        lv = levels.get(k)
        csvs = [os.path.join(preds_dir(k, root, d), VLM_FILE) for d in DECISIONS
                if lv is not None and (VLM, 0) in lv["preds"][d]]
        if not csvs:
            per[str(k)] = {"status": "not run"}
            continue
        if ref is None:
            reason, rec = f"the registered reference record failed its check: {ref_error}", None
        else:
            reason, rec = runtime_status(runtime_path(k, root), ref, csvs, fl)
        if reason is None:
            evaluated[k] = rec["runtime"]
            per[str(k)] = {"status": "evaluated", "runtime_record": rel(runtime_path(k, root)), **rec["runtime"]}
        else:
            per[str(k)] = {"status": "not evaluable", "reason": reason}
            excluded[(VLM, k)] = reason
    if len({json.dumps(v, sort_keys=True) for v in evaluated.values()}) > 1:
        for k in evaluated:
            reason = "the runtime records of levels 2, 4 and 8 disagree with each other"
            per[str(k)] = {"status": "not evaluable", "reason": reason}
            excluded[(VLM, k)] = reason
    for (_, k) in excluded:
        for d in DECISIONS:
            levels[k]["preds"][d].pop((VLM, 0), None)
            levels[k]["pred_rows"][d].pop((VLM, 0), None)
    report = {"rule": "the VLM answers of a level 2, 4 or 8 are used only when its frozen runtime record shows the "
                      "registered VLM run's model, a model digest starting with its digest, its Ollama version and "
                      "its prompt and config sha256, and names the level's VLM CSV; otherwise that level's VLM is "
                      "'not evaluable' (k0 and k1 are the registered answers themselves)",
              "reference": ref if ref is not None else {"status": "check failed", "reason": ref_error},
              "reference_source": {"path": rel(ENV_JSON), "sha256": ENV_JSON_SHA256,
                                   "registered_run_log": rel(REG_VLM_LOG)},
              "per_level": per}
    return report, excluded


def vlm_control_report(root: str, fl: FreezeList, reg: dict, verify: bool = True, preds_root: str = PREDS_DIR):
    """The VLM k1 control from its frozen files: 'not run', or its runtime status against the reference and the
    label-free agreement of its answers with the registered answers of the same 150 crops (preds/noise, Kat_1 rows,
    re-keyed): the VLM's run-to-run floor at k = 1."""
    p = os.path.join(control_preds_dir(root), VLM_FILE)
    if not os.path.exists(p):
        return "not run"
    rows = read_sweep_manifest(1, root, fl)
    id_to_key = {r["crop_id"]: row_key(r) for r in rows}
    new, sha = read_pred_file(p, fl, id_to_key, VLM, 0)
    old = {id_to_key[r["crop_id"]]: r["pred"]
           for r in parse_csv(vlm_from_registered(1, rows, reg, verify, preds_root), PRED_COLUMNS)}
    try:
        why = runtime_status(runtime_path(CONTROL, root), vlm_reference(), [p], fl)[0]
    except Refused as e:
        why = f"the registered reference record failed its check: {e}"
    out = {"answers": rel(p), "answers_sha256": sha, "registered_answers": rel(os.path.join(preds_root, "noise",
                                                                                            VLM_FILE)),
           "runtime": {"status": "as registered"} if why is None else {"status": "not as registered", "reason": why}}
    out["agreement_with_registered"] = (answer_agreement(old, {x: r["pred"] for x, r in new.items()}) if why is None
                                        else f"not evaluable: {why}")
    return out


def features_control_report(root: str, fl: FreezeList, reg: dict, features_dir: str = FEATURES_DIR,
                            verify: bool = True):
    """The features k1 control from its frozen files: 'not run', or the feature difference against the matched
    registered real_noise rows and, when the k1 predictions exist, the head decisions of preds/k1_control/ that
    differ from those of preds/k1/ (registered and restricted decision; expected 0), with the largest |probability
    difference|."""
    path = control_features_path(root)
    if not os.path.exists(path):
        return "not run"
    fl.verify(path)
    rows = read_sweep_manifest(1, root, fl)
    id_to_key = {r["crop_id"]: row_key(r) for r in rows}
    out = {"features": rel(path), "features_sha256": sha256_file(path),
           "feature_difference": feature_difference(path, rows, reg, features_dir, verify)}
    heads, changed, k1_missing, control_missing = {}, {d: 0 for d in DECISIONS}, [], []
    for decision in DECISIONS:
        for arm in ARMS:
            for seed in HEAD_SEEDS:
                name = f"{arm}_seed{seed}.csv"
                a_path = os.path.join(control_preds_dir(root, decision), name)
                b_path = os.path.join(preds_dir(1, root, decision), name)
                if not os.path.exists(a_path):
                    control_missing.append(rel(a_path))
                    continue
                if not os.path.exists(b_path):
                    k1_missing.append(rel(b_path))
                    continue
                a = read_pred_file(a_path, fl, id_to_key, arm, seed)[0]
                b = read_pred_file(b_path, fl, id_to_key, arm, seed)[0]
                n = sum(a[x]["pred"] != b[x]["pred"] for x in a)
                changed[decision] += n
                heads[f"{decision}/{arm}_seed{seed}"] = {
                    "n": len(a), "n_decisions_changed": n,
                    "max_abs_prob_diff": max(abs(float(a[x][c]) - float(b[x][c])) for x in a for c in PROB_COLUMNS)}
    if control_missing:
        out["heads"] = (f"not evaluable: {len(control_missing)} head prediction files of the control are missing "
                        f"(rerun 'features-control')")
    elif k1_missing:
        out["heads"] = f"not evaluable: the k1 predictions are not written yet ({len(k1_missing)} files)"
    else:
        out["heads"] = heads
        out["n_decisions_changed"] = changed
    return out


def _study_files(root: str, fl: FreezeList, levels: dict) -> dict[str, str]:
    """{repo path: sha256} of every study file 'analyse' reads: the level manifests and prediction CSVs (verified as
    they were loaded) and the VLM runtime records and k1 control files that exist (verified now)."""
    files = {}
    for k, lv in levels.items():
        if lv is not None:
            files[rel(manifest_path(k, root))] = lv["manifest_sha256"]
            files.update(lv["files"])
    extra = [runtime_path(k, root) for k in NEW_LEVELS] + [runtime_path(CONTROL, root), control_features_path(root)]
    extra += [os.path.join(control_preds_dir(root, d), f"{m}_seed{s}.csv") for d in DECISIONS for m in MODELS
              for s in MODEL_SEEDS[m]]
    for p in extra:
        if os.path.exists(p):
            files[rel(p)] = fl.verify(p)
    return files


def _external_freeze(files: dict[str, str], path: str | None = None) -> dict:
    """The orchestrator's copy of the study's freeze list (work/out/cmp728/freeze/noise_sweep.sha256): when it exists,
    every study file read must be listed there with its current sha256 (Refused otherwise; called before any value
    is computed). Returns the record of the check, or that the copy was absent."""
    path = path or EXTERNAL_FREEZE
    if not os.path.exists(path):
        return {"path": rel(path), "status": "absent: the study's own freeze list was the only freeze record of its "
                                             "files when this analysis ran"}
    ext = read_sha256_list(path)
    missing = sorted(p for p, h in files.items() if ext.get(p) != h)
    if missing:
        raise Refused(f"{len(missing)} study file(s) are not in {rel(path)} with their current sha256, e.g. "
                      f"{missing[:3]}; copy the study's freeze list there first")
    return {"path": rel(path), "sha256": sha256_file(path), "n_files": len(files),
            "status": "every study file read is listed there with its current sha256"}


# ----------------------------------------------------------------------------------------------- analyse
READINGS = [
    "Every scored Kat_1 column is labelled concrete, so the not-concrete share is the false-alarm share 1 - r; the "
    "frozen macro-F1 of a run would be 2r / (1 + r).",
    "Only the crop placement follows the perturbed pose; the image is the real frame taken at the true pose, as in "
    "the registered noise variant. The study measures the perception's tolerance to crop placement error from the "
    "localiser, not a robot that drives to another place.",
    "The levels are paired: the same 150 crops, frames and noise draws scaled by k (common random numbers), and every "
    "level, model and decision is scored on the same column resamples.",
    "Levels 0 and 1 reuse the registered features and VLM answers; levels 2, 4 and 8 are new extraction and VLM runs. "
    "The k = 1 controls, when run, measure how much of a difference a new run makes by itself.",
    "Intervals cover column sampling only (50 columns of one floor on one day); the three crops of a column are views "
    "of the same element, and the training-seed variance is averaged, not in the intervals.",
    "Exploratory and post hoc: the Kat_1 labels were known before this study was designed."]


def analyse(root: str = SWEEP, out_json: str = ANALYSIS_JSON, out_md: str = ANALYSIS_MD, log=print) -> dict:
    root = check_root(root)
    code = code_guard()
    verify_frozen(USER_LABELS, "user_labels_kat1")
    if sha256_file(TOURS_SCORE) != TOURS_SCORE_SHA256:
        raise Refused(f"{rel(TOURS_SCORE)} is not the D27 file")
    fl = FreezeList(root)
    if not os.path.exists(fl.path):
        raise Refused(f"{rel(fl.path)} does not exist: nothing was frozen")
    reg = load_registered()
    slog: list = []
    columns, keys, notes = _scored_columns(reg, slog)
    levels = {k: _load_level(k, root, fl, reg) for k in LEVELS}
    study_files = _study_files(root, fl, levels)
    external = _external_freeze(study_files)                    # before any value is computed
    vlm_runtime, excluded = _vlm_runtime(levels, root, fl)
    W = bootstrap_weights(len(columns), B, BOOT_SEED)
    tables = {d: _model_table(levels, d, keys, W, excluded) for d in DECISIONS}
    checks, compared = _cross_checks(levels, tables, keys, reg)

    rules_a = {}
    for model in MODELS:
        d = tables["registered"][model]["not_concrete_minus_k1"]["8"]
        rules_a[model] = e1a_verdict(d) if "ci95" in d else {"verdict": "not evaluable", "reason": d["reason"]}
    rules_a_restricted = {}
    for model in ARMS:
        d = tables["restricted"][model]["not_concrete_minus_k1"]["8"]
        rules_a_restricted[model] = e1a_verdict(d) if "ci95" in d else {"verdict": "not evaluable",
                                                                       "reason": d["reason"]}
    arms_b = {}
    for arm in ARMS:
        l1, l8 = levels.get(1), levels.get(8)
        if l1 is None or l8 is None or any((arm, s) not in l1["preds"]["registered"] or
                                           (arm, s) not in l8["preds"]["registered"] for s in HEAD_SEEDS):
            arms_b[arm] = None
            continue
        per_seed = {s: transitions(l1["preds"]["registered"][(arm, s)], l8["preds"]["registered"][(arm, s)], keys)
                    for s in HEAD_SEEDS}
        counts = {s: (column_counts(l1["preds"]["registered"][(arm, s)], keys),
                      column_counts(l8["preds"]["registered"][(arm, s)], keys)) for s in HEAD_SEEDS}
        arms_b[arm] = e1b_arm(per_seed, W, counts)
    vlm_b = None
    if levels.get(1) and levels.get(8) and (VLM, 0) in levels[1]["preds"]["registered"] and \
            (VLM, 0) in levels[8]["preds"]["registered"]:
        vlm_b = e1b_arm({0: transitions(levels[1]["preds"]["registered"][(VLM, 0)],
                                        levels[8]["preds"]["registered"][(VLM, 0)], keys)}, W)
    geometry = _geometry(levels, keys)
    relation = _relation(levels, tables, geometry)
    tolerance = {"rule": "descriptive: the smallest level whose paired 95% interval of the not-concrete share minus "
                         "that of k = 1 (k = 0) lies above 0; None if no evaluated level does"}
    for d in DECISIONS:
        for m in MODELS:
            if d == "restricted" and m == VLM:
                continue
            rec = {}
            for ref in (1, 0):
                dd = tables[d][m][f"not_concrete_minus_k{ref}"]
                ks = [k for k in ("1", "2", "4", "8") if k in dd]
                rec[f"first_level_above_k{ref}"] = next((int(k) for k in ks if "ci95" in dd[k] and
                                                         dd[k]["ci95"][0] > 0), None)
                rec[f"levels_evaluated_against_k{ref}"] = [int(k) for k in ks if "ci95" in dd[k]]
            tolerance[f"{d}/{m}"] = rec
    for d in DECISIONS:
        for m in MODELS:
            tables[d][m].pop("_exact", None)
    tables["restricted"].pop(VLM, None)
    controls = {"vlm_k1": vlm_control_report(root, fl, reg), "features_k1": features_control_report(root, fl, reg)}

    inputs = {}
    for rec in slog:
        inputs.setdefault(rec["path"], rec["sha256"])
    inputs.update(study_files)
    inputs.update({c["path"]: c["sha256"] for c in compared})
    inputs[rel(ENV_JSON)] = sha256_file(ENV_JSON)
    if isinstance(controls["features_k1"], dict):
        p = os.path.join(FEATURES_DIR, "real_noise.npz")
        inputs[rel(p)] = sha256_file(p)
    result = {
        "study": "E1, the localisation dose-response (protocol Section 27, D54)",
        "status": "EXPLORATORY, post hoc: the Kat_1 labels are known (D40, all concrete); never a test of H1 or H2",
        "written": now(), "script": rel(SCRIPT), "script_sha256": script_sha256(), "code_sha256": code,
        "design": {
            "floor": FLOOR, "levels": list(LEVELS), "n_columns": notes["n_columns"],
            "n_crops_per_level": notes["n_crops"],
            "scope": "Kat_1 only: the study's crops are the 150 Kat_1 crops per level (D54); no Kat_2 crop is cut",
            "offsets": "k x (noise_dx, noise_dy, noise_dpsi_deg) of the registered noise row of each crop: x, y ~ "
                       "N(0, 0.05 k m), heading ~ N(0, 0.2 k deg), common random numbers across levels",
            "reference_levels": {"0": "reproduces the registered zero variant byte for byte",
                                 "1": "reproduces the registered noise variant byte for byte"},
            "models": {"heads": {a: list(HEAD_SEEDS) for a in ARMS}, VLM: list(VLM_SEEDS)},
            "decisions": {"registered": "argmax of the three classes (train_head.py); the VLM's answer",
                          "restricted": "argmax(p_formwork, p_concrete), ties to formwork (restrict_classes.py, "
                                        "D29); the VLM is copied unchanged and not repeated here"},
            "outcomes": {"not_concrete_share": "share of the scored crops not answered concrete (1 - r, D42 c1); an "
                                               "invalid answer counts as not concrete",
                         "starter_bars_share": "share of the scored crops answered starter_bars"},
            "bootstrap": {"b": B, "seed": BOOT_SEED, "draws": "score.bootstrap_column_draws",
                          "unit": "column (floor, column_id), sorted; a drawn column brings its 3 crops",
                          "model_draw": "mean over the model's seeds",
                          "pairing": "the same draws for every level, model and decision", "interval":
                          "score.percentile_interval (2.5, 97.5)"},
            "scored_set": notes},
        "outcomes": tables,
        "rules": {
            "E1-a": {"rule": "holds for a model iff its not-concrete share at k = 8 exceeds that at k = 1 (exact seed "
                             "means) and the paired 95% interval of k8 - k1 lies above 0 (registered decision; plain, "
                             "appearance, clutter and the VLM); the VLM is not evaluable when its k = 8 runtime "
                             "record is not that of the registered VLM run", "per_model": rules_a,
                     "restricted_decision_descriptive_only": rules_a_restricted},
            "E1-b": {"rule": "among the extra not-concrete answers of each head at k = 8 relative to k = 1 (the crop "
                             "answers, paired by crop and seed, that are concrete at k = 1 and not concrete at k = 8, "
                             "pooled over the arm's seeds), the share answered starter_bars; holds iff it is at least "
                             "exactly 4/5 for every head arm", "definitions": E1B_DEFINITIONS, "per_arm": arms_b,
                     **e1b_verdict(arms_b), "vlm_descriptive_only": vlm_b}},
        "geometry": {"definition": "true_box_share = share of the area of the element's zero-noise silhouette box "
                                   "(croprule.natural_window's box of real_frames.project at zero noise, frame "
                                   "pixels) that lies inside the k window [x0, x1) x [y0, y1). The box is first "
                                   "clipped to the frame [0, 1920] x [0, 1080]: a reading of D54's 'share of the true "
                                   "element box', since a part of the box outside the frame is in no crop at any "
                                   "level. Exactly 1 at k = 0 by the P0 window's construction; geometry only.",
                     "per_level": geometry},
        "descriptive": {"not_concrete_vs_geometry": relation, "tolerance": tolerance},
        "vlm_runtime": vlm_runtime,
        "controls": controls,
        "checks": checks,
        "readings": READINGS,
        "inputs": [{"path": p, "sha256": h} for p, h in sorted(inputs.items())],
        "freeze_list": {"path": rel(fl.path), "sha256": sha256_file(fl.path)},
        "external_freeze": external,
        "writers": output_writers(root),
    }
    for path, data in ((out_json, json_bytes(result)), (out_md, render_md(result).encode("utf-8"))):
        if os.path.exists(path):
            os.replace(path, side_path(path))
        atomic_write_bytes(path, data)
    log(f"[analyse] wrote {rel(out_json)} and {rel(out_md)}; E1-a "
        + ", ".join(f"{m} {v['verdict']}" for m, v in rules_a.items()) + f"; E1-b {result['rules']['E1-b']['verdict']}")
    return result


def _f(x, nd=3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ci(c) -> str:
    return "n/a" if not c else f"[{c[0]:.3f}, {c[1]:.3f}]"


def _cell(e: dict, key: str) -> str:
    """A table cell of one level: '<share> [<interval>]', or the status of a level that has no value."""
    if "ci95" in e:
        return f"{e['value']:+.3f} {_ci(e['ci95'])}"
    if e.get("status") in ("not run", "not evaluable"):
        return e["status"]
    if key + "_share" in e:
        return f"{_f(e[key + '_share'])} {_ci(e[key + '_ci95'])}"
    return "n/a"


def render_md(res: dict) -> str:
    """The analysis as markdown. No protocol decision code appears in it, and no rule code appears in a table."""
    ext = res["external_freeze"]
    L = ["# Localisation dose-response on Kat_1 (study E1)", "",
         "Exploratory and post hoc: the Kat_1 labels were known before this study was designed (all 50 columns are "
         "labelled concrete), so nothing here tests the registered hypotheses.", "",
         f"- Written {res['written']} by `{res['script']}` (sha256 `{res['script_sha256']}`).",
         f"- {res['design']['n_crops_per_level']} Kat_1 crops per level ({res['design']['n_columns']} columns x 3 "
         f"tours), offsets k x the registered noise draws, k in {res['design']['levels']}.",
         f"- Shares are seed means; intervals are 95% column-bootstrap intervals "
         f"(B = {res['design']['bootstrap']['b']}, seed {res['design']['bootstrap']['seed']}), paired across levels, "
         f"models and decisions.",
         f"- Freeze record of the study files: `{ext['path']}`, "
         + ("absent when this analysis ran." if "sha256" not in ext else
            f"sha256 `{ext['sha256']}`, every file read listed ({ext['n_files']} files)."), ""]
    for decision in DECISIONS:
        for what, key in (("Not-concrete share", "not_concrete"), ("Starter_bars share", "starter_bars")):
            if decision == "restricted" and key == "starter_bars":
                continue
            L += [f"## {what}, {decision} decision", "", "| model | " + " | ".join(f"k={k}" for k in LEVELS) + " |",
                  "|---|" + "---|" * len(LEVELS)]
            for model, t in res["outcomes"][decision].items():
                L.append(f"| {model} | " + " | ".join(_cell(t["per_level"][str(k)], key) for k in LEVELS) + " |")
            L.append("")
    L += ["## Paired differences of the not-concrete share against k = 1 (registered decision)", "",
          "| model | k=0 | k=2 | k=4 | k=8 |", "|---|---|---|---|---|"]
    for model, t in res["outcomes"]["registered"].items():
        L.append(f"| {model} | " + " | ".join(_cell(t["not_concrete_minus_k1"][k], "")
                                               for k in ("0", "2", "4", "8")) + " |")
    L += ["", "## Rules", "", f"E1-a: {res['rules']['E1-a']['rule']}.", ""]

    def a_line(model, v):
        d = v.get("k8_minus_k1")
        return (f"- {model}: **{v['verdict']}**" + ("" if d is None else
                                                   f" (k8 - k1 = {d['value']:+.3f} {_ci(d['ci95'])})")
                + ("" if "reason" not in v else f" ({v['reason']})"))
    L += [a_line(m, v) for m, v in res["rules"]["E1-a"]["per_model"].items()]
    L += ["", "The same rule on the restricted decision (a descriptive reading, not the registered rule):", ""]
    L += [a_line(m, v) for m, v in res["rules"]["E1-a"]["restricted_decision_descriptive_only"].items()]
    b = res["rules"]["E1-b"]
    L += ["", f"E1-b: {b['rule']}.", "", f"- verdict: **{b['verdict']}**" + (f" ({b['reason']})" if "reason" in b
                                                                             else "")
          + (f" (arms below 4/5: {', '.join(b['arms_below_0.8'])})" if b.get("arms_below_0.8") else "")]

    def b_line(arm, v):
        if v is None:
            return f"- {arm}: no data"
        return (f"- {arm}: {v['of_which_starter_bars']} of {v['extra_not_concrete']} extra not-concrete answers are "
                f"starter_bars (pooled share {_f(v['starter_bars_share'])}; seed-mean share "
                f"{_f(v.get('starter_bars_share_seed_mean'))}; pooled-ratio interval over the draws with at least one "
                f"extra answer {_ci(v['pooled_share_ci95_descriptive'])}); {v['back_to_concrete']} answers went back "
                f"to concrete")
    L += [b_line(a, v) for a, v in b["per_arm"].items()]
    L += [b_line(f"{VLM} (descriptive only)", b["vlm_descriptive_only"])]
    L += ["", "## VLM runtime at the new levels", ""]
    for k, v in res["vlm_runtime"]["per_level"].items():
        L.append(f"- k={k}: {v['status']}" + (f" (Ollama {v['ollama_version']}, model digest "
                                              f"{v['model_digest'][:12]}...)" if v["status"] == "evaluated" else "")
                 + (f" ({v['reason']})" if "reason" in v else ""))
    L += ["", "## Geometry (descriptive)", "",
          "| k | median offset xy (m) | median heading (deg) | true box share mean | min | share < 1 | "
          "window IoU with k=0 (mean) | box centre offset, window widths (median) |",
          "|---|---|---|---|---|---|---|---|"]
    for k, g in res["geometry"]["per_level"].items():
        if g.get("status") == "not run":
            L.append(f"| {k} | not run | | | | | | |")
            continue
        L.append(f"| {k} | {_f(g['offset_xy_m']['median'])} | {_f(g['offset_heading_deg']['median'])} | "
                 f"{_f(g['true_box_share']['mean'])} | {_f(g['true_box_share']['min'])} | "
                 f"{_f(g['share_true_box_below_1'])} | {_f(g.get('window_iou_with_k0', {}).get('mean'))} | "
                 f"{_f(g['box_centre_offset_in_window_widths']['median'])} |")
    L += ["", "The true box share is the share of the element's zero-noise box, clipped to the frame, that lies inside "
          "the crop window.", "",
          "Not-concrete share by true box share bin, pooled over levels (seed means; crop-levels are not "
          "independent):", "", "| bin | crop-levels | " + " | ".join(MODELS) + " |", "|---|---|" + "---|" * len(MODELS)]
    for name, rec in res["descriptive"]["not_concrete_vs_geometry"]["true_box_share_bins"].items():
        L.append(f"| {name} | {rec['n_crop_levels']} | " + " | ".join(
            _f(rec["not_concrete_share"].get(f"registered/{m}")) for m in MODELS) + " |")
    L += ["", "## Controls at k = 1 (descriptive)", ""]
    vc, fc = res["controls"]["vlm_k1"], res["controls"]["features_k1"]
    if isinstance(vc, dict) and isinstance(vc.get("agreement_with_registered"), dict):
        ag = vc["agreement_with_registered"]
        L.append(f"- VLM asked again in a fresh cache: {ag['n_agree']} of {ag['n']} answers equal the registered ones "
                 f"(share {_f(ag['share_agree'])}).")
    else:
        L.append(f"- VLM asked again: {vc if isinstance(vc, str) else vc['agreement_with_registered']}.")
    if isinstance(fc, dict):
        fd = fc["feature_difference"]
        L.append(f"- Features extracted again: largest absolute feature difference {fd['max_abs_diff']:.3g}, "
                 f"{fd['n_rows_identical']} of {fd['n_rows']} rows identical; head decisions changed against k = 1: "
                 + (", ".join(f"{d} {n}" for d, n in fc["n_decisions_changed"].items())
                    if "n_decisions_changed" in fc else str(fc["heads"])) + ".")
    else:
        L.append(f"- Features extracted again: {fc}.")
    L += ["", "## Readings", ""] + [f"- {x}" for x in res["readings"]]
    L += ["", "## Checks", ""]
    for name, v in res["checks"].items():
        if isinstance(v, dict) and "files_compared" in v:
            L.append(f"- {name.replace('_', ' ')}: {v['files_compared']} files compared, all equal: "
                     f"{v['all_preds_equal']}.")
        elif isinstance(v, dict) and "compared" in v:
            worst = max([max(x.values()) for x in v["compared"].values()] or [0.0])
            L.append(f"- the k = 0 and k = 1 values against `{v['path']}`: {len(v['compared'])} entries, largest "
                     f"difference {worst:.2e} (tolerance {v['tolerance']:.0e}).")
        else:
            L.append(f"- {name.replace('_', ' ')}: {v}.")
    L.append("")
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------- run-all, CLI
def run_all(confirm_hex: str | None, with_vlm: bool = False, with_analyse: bool = False, log=print,
            features_allow=FEATURES_GPU_ALLOW, vlm_allow=VLM_GPU_ALLOW) -> int:
    try:
        have = confirm(confirm_hex)
    except Refused as e:
        stamp("run-all refused (confirm-sha256 mismatch)")
        print("refused:", e, file=sys.stderr)
        return 3
    try:
        code = code_guard()
    except Refused as e:
        stamp("run-all refused (frozen code check)")
        print("refused:", e, file=sys.stderr)
        return 3
    try:
        prefreeze_guard()
    except Refused as e:
        stamp("run-all refused (the output folder holds records written by another script version)")
        print("refused:", e, file=sys.stderr)
        return 3
    lines = [f"{have} *{rel(SCRIPT)}"] + [f"{h} *{p}" for p, h in code.items()]
    for p in (REG_MANIFEST, TOURS_JSON, TOURS_SCORE, USER_LABELS):
        lines.append(f"{sha256_file(p)} *{rel(p)}")
    os.makedirs(os.path.dirname(STAMPS), exist_ok=True)
    with open(STAMPS, "a", encoding="utf-8", newline="\n") as f:
        f.write("".join(x + "\n" for x in lines))
    stamp("run-all begin" + (" --with-vlm" if with_vlm else "") + (" --with-analyse" if with_analyse else ""))
    steps = [("cut", lambda: [cut_level(k, log=log) for k in LEVELS]),
             ("features", lambda: [features_level(k, log=log, gpu_allow=features_allow) for k in NEW_LEVELS]),
             ("predict", lambda: predict(LEVELS, log=log))]
    if with_vlm:
        steps.append(("vlm", lambda: [vlm_level(k, log=log, gpu_allow=vlm_allow) for k in NEW_LEVELS]))
    if with_analyse:
        steps.append(("analyse", lambda: analyse(log=log)))
    for name, fn in steps:
        try:
            fn()
        except Refused as e:
            stamp(f"{name} exit=3")
            stamp(f"STOP {name} refused: {str(e)[:300]}")
            print("refused:", e, file=sys.stderr)
            return 3
        except Exception as e:                               # noqa: BLE001
            traceback.print_exc()
            stamp(f"{name} exit=1")
            stamp(f"STOP {name} failed: {type(e).__name__}: {str(e)[:300]}")
            return 1
        stamp(f"{name} exit=0")
    if not with_vlm:
        stamp("vlm skipped (no --with-vlm; the VLM levels 2, 4, 8 are reported as not run)")
    if not with_analyse:
        stamp(f"analyse not run (run-all stops before it: copy {rel(FreezeList().path)} to {rel(EXTERNAL_FREEZE)}, "
              f"then run analyse)")
    stamp("run-all end")
    return 0


def main(argv=None) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"                 # this process never uses CUDA (protocol rule 7)
    ap = argparse.ArgumentParser(description="CMP 728 study E1 (protocol D54): the localisation dose-response")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cut")
    c.add_argument("--k", required=True)
    f = sub.add_parser("features")
    f.add_argument("--k", default="all")
    fc = sub.add_parser("features-control")
    for s in (f, fc):
        s.add_argument("--num-workers", type=int, default=8)
    p = sub.add_parser("predict")
    p.add_argument("--k", default="all")
    v = sub.add_parser("vlm")
    v.add_argument("--k", default="all")
    vc = sub.add_parser("vlm-control")
    for s in (v, vc):
        s.add_argument("--host", default=None)
    an = sub.add_parser("analyse")
    r = sub.add_parser("run-all")
    r.add_argument("--with-vlm", action="store_true")
    r.add_argument("--with-analyse", action="store_true",
                   help="also run 'analyse' at the end (by default run-all stops before it)")
    for s in (c, f, fc, p, v, vc, an, r):
        s.add_argument("--confirm-sha256", default=None)
    for s in (f, fc, v, vc, r):
        s.add_argument("--gpu-allow", action="append", default=[],
                       help=f"an extra allowed GPU process file name, added to {list(FEATURES_GPU_ALLOW)} (before "
                            f"features.py) and to {list(VLM_GPU_ALLOW)} (vlm_baseline.py's guard)")
    a = ap.parse_args(argv)
    extra = tuple(getattr(a, "gpu_allow", []))
    f_allow = FEATURES_GPU_ALLOW + tuple(x for x in extra if x not in FEATURES_GPU_ALLOW)
    v_allow = VLM_GPU_ALLOW + tuple(x for x in extra if x not in VLM_GPU_ALLOW)
    if a.cmd == "run-all":
        return run_all(a.confirm_sha256, a.with_vlm, a.with_analyse, features_allow=f_allow, vlm_allow=v_allow)
    label = a.cmd + (f" --k {a.k}" if hasattr(a, "k") else "")
    try:
        levels = parse_levels(a.k, NEW_LEVELS if a.cmd in ("features", "vlm") else LEVELS) if hasattr(a, "k") else ()
    except ValueError as e:
        ap.error(str(e))
    try:
        confirmed = not (a.cmd == "cut" and set(levels) <= set(REUSED)) or bool(a.confirm_sha256)
        if confirmed:
            confirm(a.confirm_sha256)
        code_guard()
        if confirmed and a.cmd != "analyse":
            prefreeze_guard()
        if a.cmd == "cut":
            for k in levels:
                cut_level(k)
        elif a.cmd == "features":
            for k in levels:
                features_level(k, num_workers=a.num_workers, gpu_allow=f_allow)
        elif a.cmd == "features-control":
            features_control(num_workers=a.num_workers, gpu_allow=f_allow)
        elif a.cmd == "predict":
            predict(levels)
        elif a.cmd == "vlm":
            for k in levels:
                vlm_level(k, host=a.host, gpu_allow=v_allow)
        elif a.cmd == "vlm-control":
            vlm_control(host=a.host, gpu_allow=v_allow)
        elif a.cmd == "analyse":
            analyse()
    except Refused as e:
        print("refused:", e, file=sys.stderr)
        stamp(f"{label} exit=3")
        return 3
    except Exception:                                        # noqa: BLE001
        traceback.print_exc()
        stamp(f"{label} exit=1")
        return 1
    stamp(f"{label} exit=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
