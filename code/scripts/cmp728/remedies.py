"""remedies.py -- CMP 728: two remedies trained in the simulator (protocol Section 27, D55, study E2).

EXPLORATORY, POST HOC with respect to the Kat_1 labels (all concrete, D40). Question (D55): if the context shortcut of
D50 is real, does removing it from training remove the false answers without hurting the simulator accuracy? Every
model is trained with the frozen code and hyper-parameters of D8 (train_head.py, imported, never copied); features come
from the frozen extractor (features.py, imported); intervals come from the frozen scorer's draw rule (score.py).

Remedies (the protocol calls them R1 and R2; this file and its outputs call them 'tight' and 'swap')
  tight  every simulator crop of an arm, training and validation (30,000), is masked as elem_only_grey (D51): every
         pixel outside the element's box, dilated by 2 % of the crop width on each side, is set to grey 128. New
         heads (3 arms x 3 seeds) are trained on them, with checkpoint selection on the MASKED validation crops. At
         test time the registered real crops are masked the same way (both floors, both variants).
  swap   every simulator crop of an arm, training and validation, gets the context of a partner sample: the composite
         is the partner's crop with the target's DILATED box region pasted in at the target's own position. New heads
         (3 x 3) are trained on the composites, with checkpoint selection on the ORIGINAL validation crops
         (features/sim_<arm>.npz val rows). At test time the real crops are unchanged (features/real_<variant>.npz).

Subcommands (python -B scripts/cmp728/remedies.py <cmd> ...)
  make        --remedy tight|swap --arm A [--workers K]   the 30,000 masked crops or composites of one arm
              [--limit N --out-root DIR]                  preview: the first N samples per class, never into the
                                                          registered folder (for an eye check of simulator crops)
  real-masks  --variant noise|zero [--workers K]          tight-masked registered real crops of BOTH floors
  features    --remedy R --arm A | --real-tight --variant V [--device D] [--batch-size B] [--num-workers K]
              [--gpu-allow NAME ...]                      NAME: a desktop process the GPU check may allow (decision 7)
  repro       --arm A                                     the built-in reproduction check (train runs it too)
  train       --remedy R --arm A --seed K                 one head (K in 0, 1, 2)
  predict     --remedy R                                  real crops (both floors, both variants) and sim validation
  hash                                                    remedies/preds.sha256, before any analysis
  analyse                                                 the registered outcomes, on Kat_1 only
  run-all     --confirm-sha256 HEX [--gpu-allow NAME ...]  every step in order; refuses unless HEX is this file's
                                                          sha256; the --gpu-allow names go to the features steps
  Every subcommand except features hides the GPU (CUDA_VISIBLE_DEVICES=-1) before torch can start; run-all starts
  each step as its own process and lets only the features steps see the GPU.
  Guard: the steps that read real crops or write or read real-crop predictions (real-masks, features --real-tight,
  predict, analyse) refuse (exit 2, before anything is read) unless --expect-sha256 is given and equals this file's
  sha256 (run-all passes it to every step), so real crops are handled by the frozen code only. A given
  --expect-sha256 that differs from this file's sha256 refuses every subcommand.
  Box code freeze: every step that draws a box or a mask, builds or reads this study's features, trains, predicts or
  analyses (make, real-masks, features, train, predict, analyse, run-all) first checks that context_ablation.py (the
  imported box and mask code, D55's 'frozen sim box code of the context experiment') is the version recorded in
  work/out/cmp728/freeze/ctx_ablation_code.sha256, a sha256sum file written at the context experiment's code freeze,
  both as imported and on disk. It refuses (SystemExit) while that file is missing, does not record
  scripts/cmp728/context_ablation.py, or records another sha256.

Decisions (the protocol is silent on these; each is fixed here and tested in test_remedies.py)
  1. Samples. An arm's samples are its manifest rows (sim/<arm>/manifest.csv, frozen in step 2) joined with
     sim/poses.csv: 30,000 (27,000 train, 3,000 val, 10,000 per class), split and label equal in both files.
  2. Boxes, simulator. Every sample's box, training samples included, comes from context_ablation.sim_box: the same
     per-sample function the context experiment applies to its validation samples (projection of the sheet_k13 prism,
     z 0.20-3.20 m, with the window checked against poses.csv and sim_render.crop_window). Nothing of the box rule is
     re-implemented here, and context_ablation.py must be its frozen version (the box code freeze above).
  3. Boxes, real. context_ablation.real_box (the function that recomputes each crop's window through real_frames, from
     the crop's own pose, and refuses any difference from the manifest). It guards itself to Kat_1 through two module
     constants (REAL_FLOOR, REAL_FLOOR_CODE); for a Kat_2 row both are set to Kat_2's values for the duration of the
     call only (restored in a finally block, the calls run one at a time), and the floor's own map camera is passed.
     The function and its checks run unchanged. Kat_2 crops are read as bytes, masked, written and hashed; nothing
     about them is printed or summarised beyond row counts.
  4. Masks. tight: context_ablation.mask_image(img, 'elem_only_grey', box_px, dil_px). swap: the pixels taken from
     the partner are exactly those context_ablation.fill_region marks for 'elem_only_grey' (everything outside the
     target's dilated box raster); the dilated box raster comes from the target, at its own position. Both crops are
     576x768, so no resampling is involved. An empty dilated box is refused.
     Two properties come with this composite rule; the swap manifest.json records both ('partners'), and the analysis
     markdown states both under its limits. (a) Where the partner's own element box lies outside the target's dilated
     box, that part of the partner's element stays visible next to the target: per composite, the share of the
     pixels of the partner's element box (box_px of the partner's own context_ablation.sim_box record) outside the
     target's dilated box; recorded: its summary, the number of composites above 0 and above 1/4, and the number
     above 1/4 whose partner is of another class. (b) Every composite has a rectangular seam where the pasted box
     meets the partner's surroundings; in the appearance and clutter arms the two parts also differ in colour,
     brightness and noise (every sample draws its own palette, lighting and photometric settings). No test crop has
     either property.
  5. Partners, within each split. One numpy default_rng(20261130) deranges the arm's sorted training sample ids and
     then, continuing the same generator, its sorted validation sample ids: for each block perm =
     rng.permutation(n_block), redrawn until it has no fixed point (a uniform draw among the permutations without
     fixed points; the number of draws per block is recorded); the partner of a block's i-th id is its perm[i]-th
     id. Labels are not consulted, so partners cross classes; they never cross splits, so no validation crop lends
     its surroundings to a training composite and the validation crops used for checkpoint selection and for the
     cost reading stay held out by pose (D7, D8). The registered design says 'a seeded permutation (seed 20261130)
     within the same arm, regardless of class'; the within-split reading is registered in the freeze section. The
     three arms share their sample ids and splits, so they get the same pairs: test_remedies.py recomputes them
     independently and checks the draws {'train': 2, 'val': 3}, 10,067 of the 30,000 pairs within a class and none
     across splits.
  6. Files. Originals are read once, their sha256 must equal the manifest's, decoded with cv2.imdecode (BGR) and
     must be 576x768. Outputs are croprule.encode_jpeg(q=90). Manifest columns: sample_id, split, label, box (the
     dilated box raster, x0 y0 x1 y1, the kept or pasted rectangle), sha256, path, box_px (undilated raster),
     orig_path, orig_sha256; swap adds partner_id, partner_split, partner_label, partner_sha256. Real: crop_id,
     variant, floor, tour, column_id, box, sha256, path, box_px, orig_path, orig_sha256, in manifest order.
  7. Features. features.build_set on each manifest (ids sample_id or crop_id, path column 'path', no filter), with the
     precision and device of the original set (features/sim_<arm>.npz or real_<variant>.npz; it refuses rather than
     fall back to another device) and its own cache under features/remedies/cache/; an existing file is never
     rebuilt, only checked (ids, sha256, list hash, off_size 0, extractor equal to the original's).
     Before features.py builds a set on the GPU (an existing file is only checked and needs no GPU), the GPU must be
     otherwise idle (D61: GPU jobs one at a time, the VLM only on an otherwise idle GPU; rule 7). The check runs
     before torch is imported: vlm_baseline.gpu_check (imported, frozen; nvidia-smi --query-compute-apps: a
     python*/torchrun*/brush*/colmap*/... or unknown compute process blocks, known desktop processes and the names
     given with --gpu-allow do not), and here an Ollama process (file name ollama* or llama-server*, the VLM's
     server and model runner) always blocks. An Ollama name given with --gpu-allow is refused at once (free the GPU
     with 'ollama stop qwen2.5vl:7b' first), a failing nvidia-smi refuses too, and this process itself is ignored.
     Allowed names are logged and stamped by run-all (e.g. --gpu-allow ksdeui.exe, the desktop UI of the protocol's
     12:04:36 note).
  8. Training. The data dict that train_head.train accepts (ids, X, y, split, feature and manifest records) is
     assembled here, row by row in the order of the registered manifest: training rows from the remedy's training
     source, validation rows from its validation source (tight: masked, masked; swap: composites, registered
     original). train_head.train (the frozen D8 loop, selection on the 'val' rows of that dict) then trains and writes
     with out_root = remedies/models/<remedy> (files <out_root>/models/<arm>_seed<k>.pt/.json and sim_summary.json).
     Every row's feature sha256 must equal its source manifest's, labels and splits must equal the registered
     manifest's, the masked or composite crop must have been made from the registered crop (orig_sha256), a swap
     row's partner must be the permutation's (the partner map is required for a swap source), in the target's own
     split, and its bytes the registered crop's (partner_sha256 equal to the registered manifest's sha256 of that
     partner), the split map must equal poses.csv (train_head.check_splits), and the extractor of both sources must
     equal the registered one. A second record, remedies/models/<remedy>/sources/
     <arm>_seed<k>.json, names both feature sources (train_head's record names the training source only). An existing
     head is never replaced: the head is retrained into a temporary folder and kept only if its .pt bytes are equal.
  9. Built-in reproduction check (before any remedy head of an arm is trained): the same assembly with the
     REGISTERED features as both sources must equal train_head.load_arm's arrays exactly, and the same training call
     for seed 0 must reproduce the registered model's simulator-validation predictions (preds_sim/<arm>_seed0__on_
     <arm>.csv) byte for byte; the check passes on that equality only. If the new head's weights differ from the
     registered head's, a second run records whether train_head is deterministic on this CPU (a diagnostic only: the
     check then fails whatever it shows, so it never checks the data assembly alone). On a failure no head is
     trained. Before the code freeze all three arms reproduced byte for byte on this CPU (the implementer's and the
     reviewer's checks). Record: remedies/models/repro_check_<arm>.json (rewritten when this script, train_head.py
     or an input changes).
 10. Predictions. train_head.predict_proba / predictions_csv (the registered CSV format, model = the arm name, so the
     frozen score.py can read the folders as they are). Real crops: every row of the variant, both floors, in
     registered manifest order; the tight real features are verified in full before they are used, as the features
     step verifies them (ids and sha256 in manifest order, list hash, no filter, off_size 0, the extractor of the
     registered real set). Simulator validation: the selection rows (tight: masked; swap: original), in registered
     manifest order, in remedies/preds/<remedy>/sim_val/. 'hash' then writes remedies/preds.sha256 for every
     prediction file and index (54 CSVs, 2 indexes) and refuses while one is missing; run-all stamps the sha256 of
     remedies/preds.sha256 in logs/remedies.stamps as soon as 'hash' exits 0, before 'analyse' starts; 'analyse'
     refuses unless that file exists and every listed file still matches it.
 11. Analysis (Kat_1 only). The Kat_1 crop ids of a variant come from real/crops_manifest.csv (floor == Kat_1) before
     any prediction file is opened; the prediction readers skip every other row on its crop_id alone, without using
     any other field. Columns: score.py's own readers (manifest, tours_score.json, the user's Kat_1 labels, captured
     crops), 50 columns sorted by (floor, column_id), 150 crops, every label concrete (else it refuses). A run's
     not-concrete share = its crops not answered concrete / its crops (exact); a model's value = the mean over seeds
     0-2. Draws: score.bootstrap_column_draws(50, B = 10000, seed 0); a drawn column brings all its crops; a run's
     draw = (not-concrete answers of the drawn columns) / (their crops); a model's draw = the mean over its seeds; the
     same draws for every model and variant, so remedy - registered is paired. Interval: score.percentile_interval;
     a draw difference within score.SNAP of 0 is 0.
     E2-a (per remedy and arm): holds iff the remedy's share is below the registered heads' share (exact) and the
     upper end of the 95% interval of remedy - registered is below 0. Rule for plain and clutter; appearance is
     reported. Noise is the primary variant, zero the sensitivity reading.
     E2-b (per remedy and arm): holds iff the seed mean of the simulator validation macro-F1 (tight: masked
     validation crops; swap: original validation crops), exact, is at least 9/10. Each seed's macro-F1 recomputed
     from its CSV with train_head.macro_f1 must equal the training record's val_macro_f1 (the selection value), and
     that record must belong to the hashed head: its model sha256 must equal the .pt file's and the one that the
     hashed preds/<remedy>/index.json lists for that head (the sim_val CSVs and the index must still match
     remedies/preds.sha256).
     Cross-check: the registered heads' Kat_1 answers must equal analysis/final_kat1_summary.json.
     Geometry (descriptive, Kat_1 rows only, no pixel): every tight mask's box must equal context_ablation.real_box
     now; the share of the element's zero-noise box (context_ablation.real_true_box) outside the dilated box kept by
     the mask (context_ablation.true_box_offset) is reported per variant, because in the noise variant the box
     follows the crop's noisy pose (D51), so the kept region can miss part of the element. The markdown states that
     count next to the noise-variant readings (D62's practice for the same boxes) and again under its limits.
     Composites (descriptive, simulator only): the 'partners' block of each arm's swap manifest.json (decision 4),
     each tied to its manifest.csv by sha256 and made with the registered partner rule (seed 20261130, no pair
     across splits), is copied into the analysis and stated under the limits.
     E2-C1 and E2-C2 (two floors) are not computed: they wait for the user's Kat_2 labels; the JSON says how they
     will be scored ('kat2_confirmatory').
Outputs (no file of another step or script is ever written)
  work/out/cmp728/remedies/tight/<arm>/img/<sample_id>.jpg, manifest.csv, manifest.json
  work/out/cmp728/remedies/swap/<arm>/img/<sample_id>.jpg, manifest.csv, manifest.json
  work/out/cmp728/remedies/real_tight/<variant>/img/<crop_id>.jpg, manifest.csv, manifest.json
  work/out/cmp728/features/remedies/<tight|swap>_<arm>.npz/.json, real_tight_<variant>.npz/.json, cache/
  work/out/cmp728/remedies/models/<remedy>/models/<arm>_seed<k>.pt/.json, sim_summary.json (train_head.py),
      remedies/models/<remedy>/sources/<arm>_seed<k>.json, remedies/models/repro_check_<arm>.json
  work/out/cmp728/remedies/preds/<remedy>/<variant>/<arm>_seed<k>.csv, preds/<remedy>/sim_val/<arm>_seed<k>.csv,
      preds/<remedy>/index.json, remedies/preds.sha256
  work/out/cmp728/analysis/remedies.json/.md
  work/out/cmp728/logs/remedies.stamps (run-all), work/out/cmp728/remedies/logs/<step>.log (run-all)
  Write-once: an existing output with identical bytes is kept, other bytes are refused (SystemExit). Exceptions: the
  reproduction record (a check, rewritten), train_head's .json records and sim_summary.json (train_head's own rules;
  an existing head is kept as decision 8 says), the stamps and logs. Write-once files carry input hashes but not this
  script's sha256 (run-all stamps it, and the analysis records it); every mask manifest.json also records the sha256
  of context_ablation.py and of the course modules that drew its boxes.
Privacy: nobody views a real crop, masked or not; the code prints counts only. Kat_2: written and hashed, never
summarised or analysed.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
P = os.path.join(ROOT, "work", "out", "cmp728")
REM = os.path.join(P, "remedies")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import ntpath  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

if HERE not in sys.path:
    sys.path.insert(0, HERE)
import croprule  # noqa: E402
import context_ablation as CA  # noqa: E402  (the box and mask helpers; importing it reads nothing)

# context_ablation points numba's cache at its own folder; nothing here compiles a kernel (no rendering), but if
# anything ever did, it would land in this experiment's folder
os.environ["NUMBA_CACHE_DIR"] = os.path.join(REM, "numba_cache")

SCRIPT = os.path.abspath(__file__)
SIM = os.path.join(P, "sim")
FEAT = os.path.join(P, "features")
REM_FEAT = os.path.join(FEAT, "remedies")
FREEZE = os.path.join(P, "freeze")
MANIFEST = os.path.join(P, "real", "crops_manifest.csv")
TOURS = os.path.join(P, "real", "tours_score.json")
TOURS_SHA256 = "34ef45d3d1556d01305d3c598e642ab090fb20aecc4504c33e11ab1c5c19aabe"      # protocol D27
USER_LABELS = os.path.join(P, "labels", "user_kat1", "user_labels_pass1.json")
FINAL_SUMMARY = os.path.join(P, "analysis", "final_kat1_summary.json")
ANALYSIS_JSON = os.path.join(P, "analysis", "remedies.json")
ANALYSIS_MD = os.path.join(P, "analysis", "remedies.md")
STAMPS = os.path.join(P, "logs", "remedies.stamps")
CTX_CODE = "scripts/cmp728/context_ablation.py"
CTX_FREEZE_PATH = os.path.join(FREEZE, "ctx_ablation_code.sha256")   # written at the context experiment's code freeze

CLASSES = ("starter_bars", "formwork", "concrete")
ARMS = ("plain", "appearance", "clutter")
SEEDS = (0, 1, 2)
VARIANTS = ("noise", "zero")
REMEDIES = ("tight", "swap")
PROTOCOL_NAMES = {"R1": "tight", "R2": "swap"}
REMEDY_TEXT = {"tight": "tight masking", "swap": "context swap"}
SELECTION = {"tight": ("tight", "tight"), "swap": ("swap", "registered")}     # (training source, validation source)
SELECTION_TEXT = {"tight": "masked validation crops", "swap": "original validation crops"}
FLOOR_CODES = {"Kat_1": "1d", "Kat_2": "2d"}
KAT1 = "Kat_1"
MASK_MODE = "elem_only_grey"
JPEG_Q = 90
PARTNER_SEED = 20261130
PARTNER_BLOCKS = ("train", "val")                               # deranged in this order by one generator (decision 5)
QUARTER = 0.25                                                  # the partner-element threshold of decision 4 (a)
SEAM_TEXT = ("every composite has a rectangular seam where the target's pasted box meets the partner's surroundings; "
             "in the appearance and clutter arms the two parts also differ in colour, brightness and noise, because "
             "every simulator sample draws its own palette, lighting and photometric settings; no test crop has such "
             "a seam")
OLLAMA_PREFIXES = ("ollama", "llama-server")    # Ollama's server and helpers (vlm_baseline's rule), its runner (D25)
OUT_WH = tuple(int(v) for v in croprule.OUT_WH)                 # (576, 768) = (width, height)
FEAT_DIM = 768
N_SIM, N_SIM_PER_CLASS, N_TRAIN, N_VAL = 30000, 10000, 27000, 3000
N_REAL_PER_FLOOR = 150
N_KAT1_CROPS, N_KAT1_COLUMNS = 150, 50
E2B_MIN = Fraction(9, 10)
E2A_ARMS = ("plain", "clutter")
PRED_COLUMNS = ["crop_id", "model", "seed", "pred", "p_starter_bars", "p_formwork", "p_concrete"]
SIM_COLUMNS = ["sample_id", "split", "label", "box", "sha256", "path", "box_px", "orig_path", "orig_sha256"]
SWAP_COLUMNS = SIM_COLUMNS + ["partner_id", "partner_split", "partner_label", "partner_sha256"]
REAL_COLUMNS = ["crop_id", "variant", "floor", "tour", "column_id", "box", "sha256", "path", "box_px", "orig_path",
                "orig_sha256"]
SHARED_CODE = tuple("scripts/cmp728/%s" % m for m in ("croprule.py", "real_frames.py", "site_geom.py", "sim_render.py",
                                                       "features.py", "train_head.py", "score.py", "vlm_baseline.py"))
FREEZE_FILES = {"code": "step1_code.sha256", "sim": "step2_sim.sha256", "features": "step2b_features.sha256",
                "models": "step3_models.sha256", "real": "step4_real.sha256", "preds": "step5_preds.sha256",
                "labels": "user_labels_kat1.sha256"}


# ------------------------------------------------------------------------------------------------ small helpers
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


CA_SHA256 = sha256_file(CA.__file__)    # context_ablation.py as imported (check_ctx_code compares it with the freeze)


def rel(path: str) -> str:
    """Project-relative path with forward slashes (absolute when outside the project)."""
    p = os.path.abspath(path)
    try:
        r = os.path.relpath(p, ROOT)
    except ValueError:
        return p.replace("\\", "/")
    return p.replace("\\", "/") if r.startswith("..") else r.replace("\\", "/")


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def _atomic_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def write_new_or_same(path: str, data: bytes) -> str:
    """Write once: identical existing bytes are kept ('kept'); other existing bytes are refused (SystemExit)."""
    if os.path.exists(path):
        if sha256_file(path) == sha256_bytes(data):
            return "kept"
        raise SystemExit("refused: %s exists with other content; this experiment never replaces its outputs"
                         % rel(path))
    _atomic_bytes(path, data)
    return "written"


def _json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def _csv_bytes(rows, columns) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _frac(fr: Fraction) -> dict:
    return {"value": float(fr), "exact": "%d/%d" % (fr.numerator, fr.denominator)}


def _rect_area(r) -> int:
    return max(r[2] - r[0], 0) * max(r[3] - r[1], 0)


def _check(value, allowed, what):
    if value not in allowed:
        raise SystemExit("refused: %s must be one of %s, got %r" % (what, allowed, value))
    return value


def _npz_meta(path: str) -> dict:
    """The features.py meta of a feature file (only that member is read)."""
    with np.load(path) as z:
        if "meta" not in z.files:
            raise SystemExit("refused: %s has no features.py meta" % rel(path))
        return json.loads(str(z["meta"]))


def box_code_sha256(*modules: str) -> dict[str, str]:
    """sha256 of the code that draws the boxes and masks: context_ablation.py (not in the step-1 freeze but in
    freeze/ctx_ablation_code.sha256, checked by check_ctx_code; recorded with every mask manifest) and the named
    course modules."""
    out = {rel(CA.__file__): sha256_file(CA.__file__)}
    for m in modules:
        out[rel(os.path.join(HERE, m))] = sha256_file(os.path.join(HERE, m))
    return out


def _same_extractor(a: dict, b: dict, what: str) -> None:
    import train_head as TH
    try:
        TH._same_extractor(a, b, what)
    except ValueError as e:
        raise SystemExit("refused: %s" % e) from None


# ------------------------------------------------------------------------------------------------ freeze records
def freeze_record(name: str) -> dict[str, str]:
    """{repo-relative path: sha256} of one freeze/<file>.sha256 ('<sha> *<path>' lines; '#' lines are comments)."""
    out = {}
    with open(os.path.join(FREEZE, FREEZE_FILES[name]), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            sha, _, path = line.partition(" ")
            out[path.lstrip("*")] = sha.lower()
    return out


def check_frozen(name: str, paths=None) -> dict[str, str]:
    """Re-hash the listed paths (default: every line) of a freeze record; SystemExit on any difference."""
    rec = freeze_record(name)
    if paths is None:
        want = rec
    else:
        absent = [p for p in paths if p not in rec]
        if absent:
            raise SystemExit("refused: %s does not record %s" % (FREEZE_FILES[name], absent))
        want = {p: rec[p] for p in paths}
    bad = [p for p, s in want.items() if not os.path.isfile(_abs(p)) or sha256_file(_abs(p)) != s]
    if bad:
        raise SystemExit("refused: frozen inputs changed or missing (%s): %s" % (FREEZE_FILES[name], bad))
    return dict(want)


def sha256sum_record(path: str) -> dict[str, str]:
    """{repo-relative path: sha256} of a sha256sum-format file ('<sha256>  <path>' or '<sha256> *<path>'; relative
    or absolute paths, either slash; '#' lines are comments). A line of another form is refused."""
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2 or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
                raise SystemExit("refused: %s: the line %r is not '<sha256> <path>'" % (rel(path), line[:80]))
            p = parts[1].strip().lstrip("*").replace("\\", "/")
            out[rel(_abs(p))] = parts[0].lower()
    return out


def check_ctx_code() -> dict[str, str]:
    """context_ablation.py, whose box and mask helpers this study imports (D55 binds the tight remedy to 'the frozen
    sim box code of the context experiment'), must be the version that freeze/ctx_ablation_code.sha256 records, both
    as imported and on disk. SystemExit while that file is missing, does not record scripts/cmp728/context_ablation.py
    or records another sha256. Returns {path: sha256} of the code and of the freeze file."""
    path = CTX_FREEZE_PATH
    if rel(CA.__file__) != CTX_CODE:
        raise SystemExit("refused: context_ablation was imported from %s, not from %s" % (rel(CA.__file__), CTX_CODE))
    if not os.path.isfile(path):
        raise SystemExit("refused: %s is missing: %s (the box and mask code of this study) has no code freeze yet, "
                         "and this study runs only with its frozen version" % (rel(path), CTX_CODE))
    want = sha256sum_record(path).get(CTX_CODE)
    if want is None:
        raise SystemExit("refused: %s does not record %s" % (rel(path), CTX_CODE))
    now = sha256_file(CA.__file__)
    if CA_SHA256 != want or now != want:
        raise SystemExit("refused: %s (sha256 %s as imported, %s on disk) is not the version frozen in %s (%s); this "
                         "study uses the frozen box and mask code only" % (CTX_CODE, CA_SHA256[:12], now[:12],
                                                                           rel(path), want[:12]))
    return {CTX_CODE: want, rel(path): sha256_file(path)}


def check_shared_code() -> dict[str, str]:
    """The course modules this file imports must be their step-1 frozen versions, and context_ablation.py (newer than
    that freeze) the version of its own code freeze (check_ctx_code)."""
    out = check_frozen("code", SHARED_CODE)
    out.update(check_ctx_code())
    return out


def check_file_sha(path: str, sha: str, what: str) -> None:
    if not os.path.isfile(path) or sha256_file(path) != sha:
        raise SystemExit("refused: %s (%s) is missing or differs from its recorded sha256" % (rel(path), what))


def preds_sim_path(arm: str, seed: int) -> str:
    return os.path.join(P, "preds_sim", "%s_seed%d__on_%s.csv" % (arm, seed, arm))


def check_preds_sim(arm: str) -> dict[str, str]:
    """The frozen simulator prediction CSVs of an arm's own val split against preds_sim/matrix.json (in step 5)."""
    check_frozen("preds", ["work/out/cmp728/preds_sim/matrix.json"])
    cells = _read_json(os.path.join(P, "preds_sim", "matrix.json"))["cells"]
    out = {}
    for seed in SEEDS:
        path = preds_sim_path(arm, seed)
        cell = [c for c in cells if c["train_arm"] == arm and c["test_arm"] == arm and int(c["seed"]) == seed]
        if len(cell) != 1 or cell[0]["csv"] != rel(path):
            raise SystemExit("refused: preds_sim/matrix.json has no single cell for %s seed %d" % (arm, seed))
        check_file_sha(path, cell[0]["csv_sha256"], "frozen simulator predictions")
        out[rel(path)] = cell[0]["csv_sha256"]
    return out


def registered_pred_paths() -> list[str]:
    return ["work/out/cmp728/preds/%s/%s_seed%d.csv" % (v, a, s) for v in VARIANTS for a in ARMS for s in SEEDS]


def preflight() -> dict[str, str]:
    """Every frozen input of the study (run-all checks them all before its first step)."""
    out = {}
    out.update(check_shared_code())
    out.update(check_frozen("sim", ["work/out/cmp728/sim/poses.csv"] +
                            ["work/out/cmp728/sim/%s/manifest.csv" % a for a in ARMS]))
    out.update(check_frozen("features"))
    out.update(check_frozen("models"))
    out.update(check_frozen("real", ["work/out/cmp728/real/crops_manifest.csv"]))
    out.update(check_frozen("preds", registered_pred_paths()))
    for arm in ARMS:
        out.update(check_preds_sim(arm))
    out.update(check_frozen("labels", ["work/out/cmp728/labels/user_kat1/user_labels_pass1.json"]))
    check_file_sha(TOURS, TOURS_SHA256, "tours_score.json, protocol D27")
    out[rel(TOURS)] = TOURS_SHA256
    if not os.path.isfile(FINAL_SUMMARY):
        raise SystemExit("refused: %s is missing (the registered cross-check needs it)" % rel(FINAL_SUMMARY))
    out[rel(FINAL_SUMMARY)] = sha256_file(FINAL_SUMMARY)
    out[rel(CA.__file__)] = sha256_file(CA.__file__)
    return out


# ------------------------------------------------------------------------------------------------ simulator samples
def reg_manifest_path(arm: str) -> str:
    return os.path.join(SIM, arm, "manifest.csv")


def sim_rows(arm: str) -> list[dict]:
    """Every sample of an arm (decision 1): {'man': manifest row, 'pose': poses.csv row}, in sample_id order."""
    _check(arm, ARMS, "arm")
    poses = {r["sample_id"]: r for r in _read_csv(os.path.join(SIM, "poses.csv"))}
    out, seen = [], set()
    for r in _read_csv(reg_manifest_path(arm)):
        sid = r["sample_id"]
        p = poses.get(sid)
        if sid in seen or p is None or p["split"] != r["split"] or p["label"] != r["label"]:
            raise SystemExit("refused: %s: manifest and poses.csv disagree (or a repeated id)" % sid)
        seen.add(sid)
        out.append({"man": r, "pose": p})
    labels = Counter(it["man"]["label"] for it in out)
    splits = Counter(it["man"]["split"] for it in out)
    if len(out) != N_SIM or any(labels[c] != N_SIM_PER_CLASS for c in CLASSES) \
            or splits != Counter({"train": N_TRAIN, "val": N_VAL}):
        raise SystemExit("refused: %s has %d samples %s %s, expected %d (%d per class, %d train, %d val)"
                         % (arm, len(out), dict(labels), dict(splits), N_SIM, N_SIM_PER_CLASS, N_TRAIN, N_VAL))
    out.sort(key=lambda it: it["man"]["sample_id"])
    return out


def first_per_class(items: list[dict], limit: int) -> list[str]:
    """The sample ids of the first `limit` samples of every class, in the items' order (previews)."""
    seen, keep = Counter(), []
    for it in items:
        c = it["man"]["label"]
        if seen[c] < limit:
            keep.append(it["man"]["sample_id"])
            seen[c] += 1
    return keep


# ------------------------------------------------------------------------------------------------ partners
def derangement(n: int, seed: int = PARTNER_SEED, rng: np.random.Generator | None = None) -> tuple[np.ndarray, int]:
    """(perm, draws): rng.permutation(n), redrawn from the same generator until no perm[i] == i (decision 5); rng
    None: a new numpy default_rng(seed). Deterministic given (n, seed) or the generator's state; uniform among the
    permutations without fixed points."""
    if n < 2:
        raise SystemExit("refused: a permutation without fixed points needs at least 2 samples, got %d" % n)
    rng = np.random.default_rng(seed) if rng is None else rng
    idx = np.arange(n)
    draws = 0
    while True:
        draws += 1
        perm = rng.permutation(n)
        if not np.any(perm == idx):
            return perm, draws


def split_map(rows, id_col: str = "sample_id") -> dict[str, str]:
    """{sample id: split} of manifest rows; a repeated id is refused."""
    out = {}
    for r in rows:
        if r[id_col] in out:
            raise SystemExit("refused: sample %s repeats" % r[id_col])
        out[r[id_col]] = r["split"]
    return out


def partner_map(splits: dict, seed: int = PARTNER_SEED) -> tuple[dict[str, str], dict[str, int]]:
    """({sample_id: partner sample_id}, {split: permutation draws}) of one arm (decision 5). splits: {sample_id:
    'train' or 'val'} of every sample of the arm. One numpy default_rng(seed) deranges the sorted training ids, then
    the sorted validation ids, so no partner crosses a split; labels are never used. An empty block is skipped (0
    draws); a block of one sample is refused."""
    other = sorted({str(v) for v in splits.values()} - set(PARTNER_BLOCKS))
    if other:
        raise SystemExit("refused: unknown split %s (expected %s)" % (other, PARTNER_BLOCKS))
    rng = np.random.default_rng(seed)
    out, draws = {}, {}
    for block in PARTNER_BLOCKS:
        ids = sorted(k for k, v in splits.items() if v == block)
        if not ids:
            draws[block] = 0
            continue
        perm, draws[block] = derangement(len(ids), rng=rng)
        out.update({ids[i]: ids[int(perm[i])] for i in range(len(ids))})
    return out, draws


# ------------------------------------------------------------------------------------------------ pixels
def read_crop(path: str, sha: str) -> np.ndarray:
    """A 576x768 BGR crop decoded from bytes whose sha256 must equal `sha` (decision 6). Never shown or printed."""
    import cv2
    with open(_abs(path), "rb") as f:
        data = f.read()
    if sha256_bytes(data) != sha:
        raise SystemExit("refused: %s differs from its manifest sha256" % path)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape != (OUT_WH[1], OUT_WH[0], 3):
        raise SystemExit("refused: %s is not a %dx%d colour JPEG" % (path, OUT_WH[0], OUT_WH[1]))
    return img


def box_rects(rec: dict) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(box_px, dil_px) of a context_ablation box record; an empty dilated box is refused (decision 4)."""
    box_px, dil_px = CA._ints(rec["box_px"]), CA._ints(rec["dil_px"])
    if len(box_px) != 4 or len(dil_px) != 4 or _rect_area(dil_px) == 0:
        raise SystemExit("refused: %s has an empty element box" % rec["id"])
    return box_px, dil_px


def tight_image(img: np.ndarray, box_px, dil_px) -> np.ndarray:
    """The tight remedy's crop: context_ablation's elem_only_grey mask."""
    return CA.mask_image(img, MASK_MODE, box_px, dil_px)


def composite(target: np.ndarray, partner: np.ndarray, box_px, dil_px) -> np.ndarray:
    """The swap remedy's crop: the target inside its dilated box, the partner everywhere else (the pixels that
    context_ablation.fill_region marks for elem_only_grey)."""
    if target.shape != partner.shape:
        raise SystemExit("refused: the target and partner crops differ in size")
    fill = CA.fill_region(MASK_MODE, box_px, dil_px, target.shape)
    out = target.copy()
    out[fill] = partner[fill]
    return out


def partner_outside_share(partner_rec: dict, target_rec: dict) -> float | None:
    """Decision 4 (a): the share of the pixels of the partner's element box (box_px of the partner's own box record)
    that lie outside the target's dilated box, i.e. the part of the partner's element that stays visible in the
    composite; None when the partner's box has no pixel in the crop. Geometry only."""
    pb = CA._ints(partner_rec["box_px"])
    _, td = box_rects(target_rec)
    n = CA._area(pb) if len(pb) == 4 else 0
    if n == 0:
        return None
    return (n - CA._area(CA._intersect(pb, td))) / float(n)


def partner_element_summary(rows: list[dict], recs: dict) -> dict:
    """Decision 4 (a) over swap manifest rows: the summary of partner_outside_share, the number of composites above 0
    and above 1/4, and the number above 1/4 whose partner is of another class. recs: {sample_id: box record} of every
    target and partner of the rows."""
    shares, n_q, n_q_other, n_empty = [], 0, 0, 0
    for r in rows:
        prec = recs[r["partner_id"]]
        if prec["id"] != r["partner_id"] or prec["orig_sha256"] != r["partner_sha256"]:
            raise SystemExit("refused: the box record of partner %s names another crop" % r["partner_id"])
        s = partner_outside_share(prec, recs[r["sample_id"]])
        if s is None:
            n_empty += 1
            continue
        shares.append(s)
        if s > QUARTER:
            n_q += 1
            n_q_other += int(r["partner_label"] != r["label"])
    return {"definition": "share of the pixels of the partner's own element box (box_px of its context_ablation."
                          "sim_box record) outside the target's dilated box, so visible next to the target",
            "n": len(rows), "n_partner_box_without_pixels": n_empty,
            "share_outside_target_dilated_box": _stats(shares), "n_above_0": int(sum(v > 0 for v in shares)),
            "threshold": QUARTER, "n_above_threshold": n_q, "n_above_threshold_partner_of_another_class": n_q_other}


def _map_progress(fn, tasks: list, workers: int, what: str, log=print) -> list:
    out = []
    t0 = time.time()
    if workers > 1 and len(tasks) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(fn, tasks), 1):
                out.append(r)
                if i % 5000 == 0:
                    log("[%s] %d/%d in %.0f s" % (what, i, len(tasks), time.time() - t0))
    else:
        out = [fn(t) for t in tasks]
    return out


# ------------------------------------------------------------------------------------------------ make (simulator)
def make_core(remedy: str, targets: list[str], by_id: dict, recs: dict, partners: dict | None, out_root: str,
              workers: int = 8, log=print) -> list[dict]:
    """Write the crops of `targets` (sample ids, in order) and return their manifest rows. by_id: {sample_id: {'man':
    manifest row}} of every sample a partner may name; recs: {sample_id: context_ablation box record}; partners:
    {sample_id: partner id} (swap only)."""
    _check(remedy, REMEDIES, "remedy")
    img_dir = os.path.join(out_root, "img")
    tasks = []
    for sid in targets:
        m, rec = by_id[sid]["man"], recs[sid]
        if rec["id"] != sid or rec["orig_sha256"] != m["sha256"] or rec["orig_path"] != m["img"]:
            raise SystemExit("refused: the box record of %s names another crop" % sid)
        box_px, dil_px = box_rects(rec)
        p = None
        if remedy == "swap":
            psid = partners[sid]
            if psid == sid:
                raise SystemExit("refused: %s would be its own partner" % sid)
            p = by_id[psid]["man"]
        tasks.append((sid, m, p, box_px, dil_px, rec["box_px"]))

    def one(task):
        sid, m, p, box_px, dil_px, box_px_text = task
        img = read_crop(m["img"], m["sha256"])
        if p is None:
            out = tight_image(img, box_px, dil_px)
        else:
            out = composite(img, read_crop(p["img"], p["sha256"]), box_px, dil_px)
        jpg = croprule.encode_jpeg(out, JPEG_Q)
        path = os.path.join(img_dir, sid + ".jpg")
        write_new_or_same(path, jpg)
        row = {"sample_id": sid, "split": m["split"], "label": m["label"],
               "box": CA.mask_rect_text(MASK_MODE, box_px, dil_px), "sha256": sha256_bytes(jpg), "path": rel(path),
               "box_px": box_px_text, "orig_path": m["img"], "orig_sha256": m["sha256"]}
        if p is not None:
            row.update({"partner_id": p["sample_id"], "partner_split": p["split"], "partner_label": p["label"],
                        "partner_sha256": p["sha256"]})
        return row

    return _map_progress(one, tasks, workers, "make %s" % remedy, log)


def remedy_dir(remedy: str, arm: str) -> str:
    return os.path.join(REM, _check(remedy, REMEDIES, "remedy"), _check(arm, ARMS, "arm"))


def make_sim(remedy: str, arm: str, workers: int = 8, limit: int | None = None, out_root: str | None = None,
             log=print) -> dict:
    """The masked crops (tight) or composites (swap) of every sample of an arm, written once, with their manifest.
    limit: a preview of the first `limit` samples per class into out_root (never the registered folder)."""
    reg_root = remedy_dir(remedy, arm)
    if limit is not None:
        if limit < 1 or out_root is None or os.path.abspath(out_root) == os.path.abspath(reg_root):
            raise SystemExit("refused: --limit writes a preview and needs an --out-root other than %s"
                             % rel(reg_root))
    elif out_root is not None and os.path.abspath(out_root) != os.path.abspath(reg_root):
        raise SystemExit("refused: --out-root is for previews (--limit) only")
    out_root = out_root or reg_root
    check_shared_code()
    inputs = check_frozen("sim", ["work/out/cmp728/sim/poses.csv", "work/out/cmp728/sim/%s/manifest.csv" % arm])
    sheet = os.path.join(ROOT, croprule.SHEET)
    inputs[rel(sheet)] = sha256_file(sheet)
    items = sim_rows(arm)
    by_id = {it["man"]["sample_id"]: it for it in items}
    partners, draws = (partner_map({k: v["man"]["split"] for k, v in by_id.items()}) if remedy == "swap"
                       else (None, None))
    targets = list(by_id) if limit is None else first_per_class(items, limit)
    need = targets if partners is None else sorted(set(targets) | {partners[t] for t in targets})
    S = CA._sim_render()
    elements = croprule.load_elements()
    t0 = time.time()
    recs = {sid: CA.sim_box(by_id[sid], arm, elements, S) for sid in need}     # every target and partner, once
    log("[make] %s %s: %d boxes (every window equal to poses.csv and sim_render.crop_window) in %.1f s"
        % (remedy, arm, len(recs), time.time() - t0))
    rows = make_core(remedy, targets, by_id, recs, partners, out_root, workers, log)
    cols = SWAP_COLUMNS if remedy == "swap" else SIM_COLUMNS
    data = _csv_bytes(rows, cols)
    man = os.path.join(out_root, "manifest.csv")
    st = write_new_or_same(man, data)
    prov = {"what": "%s crops of the remedy study (simulator, arm %s)" % (REMEDY_TEXT[remedy], arm),
            "remedy": remedy, "arm": arm, "n": len(rows), "preview_limit_per_class": limit,
            "n_per_split": dict(sorted(Counter(r["split"] for r in rows).items())),
            "n_per_class": dict(sorted(Counter(r["label"] for r in rows).items())),
            "manifest": rel(man), "manifest_sha256": sha256_bytes(data), "inputs_sha256": inputs,
            "code_sha256": box_code_sha256("croprule.py", "sim_render.py", "site_geom.py"),
            "settings": {"mask": MASK_MODE, "grey": CA.GREY, "dilate_frac_of_crop_width": CA.DILATE_FRAC,
                         "raster": "cover rule (context_ablation.raster)", "box": "context_ablation.sim_box",
                         "jpeg_quality": JPEG_Q, "encoder": "croprule.encode_jpeg", "decoder": "cv2.imdecode BGR"}}
    if remedy == "swap":
        prov["partners"] = {"seed": PARTNER_SEED,
                            "rule": "within each split: one numpy default_rng(seed) deranges the sorted training "
                                    "sample ids of the arm, then its sorted validation sample ids (permutation(n) of "
                                    "the block, redrawn until no fixed point); labels are not used",
                            "n_permutation_draws": draws,
                            "n_same_class": sum(r["partner_label"] == r["label"] for r in rows),
                            "n_other_split": sum(r["partner_split"] != r["split"] for r in rows),
                            "partner_element_visible": partner_element_summary(rows, recs),
                            "seam": SEAM_TEXT}
    write_new_or_same(os.path.join(out_root, "manifest.json"), _json_bytes(prov))
    log("[make] %s %s: %d crops (manifest %s) in %.1f s; wrote %s" % (remedy, arm, len(rows), st, time.time() - t0,
                                                                       rel(out_root)))
    return prov


# ------------------------------------------------------------------------------------------------ real masks
def real_rows_all(variant: str) -> list[dict]:
    """Every row of one variant of the real manifest, both floors, in manifest order (150 per floor, else exit)."""
    _check(variant, VARIANTS, "variant")
    rows = [r for r in _read_csv(MANIFEST) if r["variant"] == variant]
    per = Counter(r["floor"] for r in rows)
    if per != Counter({f: N_REAL_PER_FLOOR for f in FLOOR_CODES}) or len({r["crop_id"] for r in rows}) != len(rows):
        raise SystemExit("refused: variant %s has %s rows, expected %d distinct per floor"
                         % (variant, dict(per), N_REAL_PER_FLOOR))
    return rows


@contextlib.contextmanager
def _ca_floor(floor: str):
    """context_ablation.real_box's floor constants set to `floor` for one call (decision 3); always restored."""
    code = FLOOR_CODES[_check(floor, tuple(FLOOR_CODES), "floor")]
    old = (CA.REAL_FLOOR, CA.REAL_FLOOR_CODE)
    CA.REAL_FLOOR, CA.REAL_FLOOR_CODE = floor, code
    try:
        yield code
    finally:
        CA.REAL_FLOOR, CA.REAL_FLOOR_CODE = old


def real_box_any_floor(row: dict, RF, cams: dict) -> dict:
    """context_ablation.real_box of a manifest row of either floor (geometry only; no pixel is read)."""
    with _ca_floor(row["floor"]) as code:
        return CA.real_box(row, RF, cams[code])


def real_core(rows: list[dict], recs: list[dict], out_root: str, workers: int = 8, log=print) -> list[dict]:
    """The tight-masked crops of the given real rows (written once); returns their manifest rows (decision 6)."""
    if len(rows) != len(recs):
        raise SystemExit("refused: rows and box records differ in number")
    tasks = []
    for r, rec in zip(rows, recs):
        if rec["id"] != r["crop_id"] or rec["orig_sha256"] != r["sha256"] or rec["orig_path"] != r["crop_path"]:
            raise SystemExit("refused: the box record of %s names another crop" % r["crop_id"])
        tasks.append((r, rec, box_rects(rec)))

    def one(task):
        r, rec, (box_px, dil_px) = task
        jpg = croprule.encode_jpeg(tight_image(read_crop(r["crop_path"], r["sha256"]), box_px, dil_px), JPEG_Q)
        path = os.path.join(out_root, "img", r["crop_id"] + ".jpg")
        write_new_or_same(path, jpg)
        return {"crop_id": r["crop_id"], "variant": r["variant"], "floor": r["floor"], "tour": r["tour"],
                "column_id": r["column_id"], "box": CA.mask_rect_text(MASK_MODE, box_px, dil_px),
                "sha256": sha256_bytes(jpg), "path": rel(path), "box_px": rec["box_px"], "orig_path": r["crop_path"],
                "orig_sha256": r["sha256"]}

    return _map_progress(one, tasks, workers, "real-masks", log)


def make_real_tight(variant: str, workers: int = 8, log=print) -> dict:
    """The tight masks of the registered real crops of one variant, both floors (Kat_2 written and hashed only)."""
    check_shared_code()
    inputs = check_frozen("real", ["work/out/cmp728/real/crops_manifest.csv"])
    rows = real_rows_all(variant)
    RF = CA._real_frames()
    cams = {code: croprule.load_camera(code) for code in FLOOR_CODES.values()}
    for path in (RF.VIEWS_PATH, os.path.join(ROOT, croprule.SHEET)):
        inputs[rel(path)] = sha256_file(path)
    for code in FLOOR_CODES.values():
        for path in (os.path.join(ROOT, croprule.POSES[code]), os.path.join(ROOT, croprule.SFM[code])):
            inputs[rel(path)] = sha256_file(path)
    t0 = time.time()
    recs = [real_box_any_floor(r, RF, cams) for r in rows]          # one at a time (decision 3)
    out_root = os.path.join(REM, "real_tight", variant)
    out = real_core(rows, recs, out_root, workers, log)
    data = _csv_bytes(out, REAL_COLUMNS)
    man = os.path.join(out_root, "manifest.csv")
    st = write_new_or_same(man, data)
    prov = {"what": "tight-masked registered real crops of the remedy study (both floors; nobody views them; the "
                    "Kat_2 rows are written and hashed only)", "variant": variant, "n": len(out),
            "n_per_floor": dict(sorted(Counter(r["floor"] for r in out).items())), "manifest": rel(man),
            "manifest_sha256": sha256_bytes(data), "inputs_sha256": inputs,
            "code_sha256": box_code_sha256("croprule.py", "real_frames.py", "site_geom.py"),
            "settings": {"mask": MASK_MODE, "grey": CA.GREY, "dilate_frac_of_crop_width": CA.DILATE_FRAC,
                         "box": "context_ablation.real_box (each window recomputed from the crop's own pose and "
                                "equal to the manifest)", "jpeg_quality": JPEG_Q, "encoder": "croprule.encode_jpeg",
                         "decoder": "cv2.imdecode BGR"}}
    write_new_or_same(os.path.join(out_root, "manifest.json"), _json_bytes(prov))
    log("[real-masks] %s: %d crops (%s per floor), every window equal to the manifest (manifest %s) in %.1f s"
        % (variant, len(out), N_REAL_PER_FLOOR, st, time.time() - t0))
    return prov


# ------------------------------------------------------------------------------------------------ features
def feature_paths(kind: str, key: str) -> dict:
    """Name, manifest, ids column, output and original features of a feature set of this study (decision 7)."""
    if kind in REMEDIES:
        _check(key, ARMS, "arm")
        return {"name": "remedies_%s_%s" % (kind, key), "manifest": os.path.join(REM, kind, key, "manifest.csv"),
                "ids_col": "sample_id", "out": os.path.join(REM_FEAT, "%s_%s.npz" % (kind, key)),
                "orig": os.path.join(FEAT, "sim_%s.npz" % key)}
    if kind == "real_tight":
        _check(key, VARIANTS, "variant")
        return {"name": "remedies_real_tight_%s" % key,
                "manifest": os.path.join(REM, "real_tight", key, "manifest.csv"), "ids_col": "crop_id",
                "out": os.path.join(REM_FEAT, "real_tight_%s.npz" % key),
                "orig": os.path.join(FEAT, "real_%s.npz" % key)}
    raise SystemExit("refused: unknown feature set kind %r" % kind)


def verify_features(path: str, rows: list[dict], ids_col: str, man_sha: str, ext_ref: dict) -> dict:
    """A feature file must hold the manifest's rows in order, with its sha256, list hash, no filter, off_size 0 and
    the reference extractor (SystemExit otherwise)."""
    import train_head as TH
    ids, X, shas, meta = TH._load_npz(path)
    if not meta or meta.get("list_sha256") != man_sha or meta.get("filters") != {} or meta.get("off_size") != 0 \
            or list(ids) != [r[ids_col] for r in rows] or list(shas) != [r["sha256"] for r in rows]:
        raise SystemExit("refused: %s does not match its manifest (an older features file?)" % rel(path))
    if X.shape != (len(rows), FEAT_DIM) or not np.isfinite(X).all():
        raise SystemExit("refused: %s holds features of shape %s or non-finite values" % (rel(path), X.shape))
    try:
        ext = TH.extractor_of(meta, path)
    except ValueError as e:
        raise SystemExit("refused: %s" % e) from None
    _same_extractor(ext_ref, ext, "%s vs its original set" % rel(path))
    return {"path": rel(path), "sha256": sha256_file(path), "n": int(len(ids)), "device": meta.get("device")}


def features_core(name: str, man: str, ids_col: str, out: str, ext_ref: dict, precision: str, device: str,
                  cache_dir: str, build, batch_size: int = 64, num_workers: int = 8, log=print) -> dict:
    """Build a feature set once (build = features.build_set) and check it; an existing file is only checked."""
    if not os.path.isfile(man):
        raise SystemExit("refused: %s is missing; run the step that writes it first" % rel(man))
    rows = _read_csv(man)
    man_sha = sha256_file(man)
    status = "kept"
    if not os.path.exists(out):
        build(name, man, ids_col=ids_col, path_col="path", filters={}, out_path=out, device=device,
              batch_size=batch_size, num_workers=num_workers, precision=precision, cache_dir=cache_dir)
        status = "written"
    info = verify_features(out, rows, ids_col, man_sha, ext_ref)
    info["status"] = status
    log("[features] %s: %d rows (%s)" % (name, info["n"], status))
    return info


def is_ollama_name(name) -> bool:
    """True for the file name (or path) of an Ollama process: ollama* (as vlm_baseline recognises Ollama) or its model
    runner llama-server* (protocol D25)."""
    return ntpath.basename(str(name).strip().lower().replace("/", "\\")).startswith(OLLAMA_PREFIXES)


def refuse_ollama_allow(allow) -> None:
    """An Ollama name given with --gpu-allow is refused at once (decision 7): the VLM is a GPU job."""
    bad = [str(a) for a in allow if is_ollama_name(a)]
    if bad:
        raise SystemExit("refused: --gpu-allow names an Ollama process (%s); the VLM may not share the GPU with "
                         "features.py (free it with 'ollama stop qwen2.5vl:7b' first); nothing was run"
                         % ", ".join(bad))


def gpu_idle_check(allow=(), base_check=None, own_pids=None) -> dict:
    """Decision 7: the GPU must be otherwise idle before features.py starts on it. base_check(allow) -> the result of
    vlm_baseline.gpu_check (default: that function, imported, with nvidia-smi); a process it classes 'block' or
    'ollama', or whose file name is an Ollama name, blocks here; the processes in own_pids (default: this one) are
    ignored. SystemExit on a block, a failing nvidia-smi or an Ollama name in `allow`; else the result, with file
    names only."""
    allow = [str(a) for a in allow]
    refuse_ollama_allow(allow)
    if base_check is None:
        import vlm_baseline as VB
        base = VB.gpu_check("nvidia-smi", allow)
    else:
        base = base_check(allow)
    if base.get("error"):
        raise SystemExit("refused: the GPU check failed (%s); features.py does not start" % base["error"])
    own = {str(os.getpid())} if own_pids is None else {str(p) for p in own_pids}
    procs, blocking = [], []
    for p in base.get("processes", []):
        exe = ntpath.basename(str(p.get("name", "")).strip().replace("/", "\\")).lower()
        if str(p.get("pid", "")).strip() in own:
            procs.append({"exe": exe, "class": "this process", "blocks": False})
            continue
        block = p.get("class") in ("block", "ollama") or is_ollama_name(exe)
        procs.append({"exe": exe, "class": p.get("class"), "blocks": bool(block)})
        if block:
            blocking.append("%s %s" % (str(p.get("pid", "")).strip(), exe))
    if blocking:
        raise SystemExit("refused: another GPU compute job is listed (%s); GPU jobs run one at a time and the VLM only "
                         "on an otherwise idle GPU, so features.py does not start (stop it, e.g. 'ollama stop "
                         "qwen2.5vl:7b', or name a desktop process with --gpu-allow)" % ", ".join(blocking))
    return {"ok": True, "time": _now(), "processes": procs, "allowed": sorted({a.lower() for a in allow}),
            "rule": "vlm_baseline.gpu_check; an Ollama process (ollama*, llama-server*) always blocks; this process "
                    "is ignored"}


def run_features(kind: str, key: str, device: str | None = None, batch_size: int = 64, num_workers: int = 8,
                 gpu_allow=(), gpu_base_check=None, log=print) -> dict:
    """features.py on one manifest of this study (GPU by default, as the original set; never overwrites). Before
    features.py starts on the GPU the GPU must be otherwise idle (decision 7; checked before torch is imported); an
    existing feature file is only checked and needs no GPU. gpu_base_check: tests only."""
    refuse_ollama_allow(gpu_allow)
    check_shared_code()
    fp = feature_paths(kind, key)
    check_frozen("features", [rel(fp["orig"])])
    orig_meta = _npz_meta(fp["orig"])
    device = device or orig_meta["device"]
    if not os.path.isfile(fp["manifest"]):
        raise SystemExit("refused: %s is missing; run the step that writes it first" % rel(fp["manifest"]))
    gpu = None
    if str(device).startswith("cuda") and not os.path.exists(fp["out"]):
        gpu = gpu_idle_check(gpu_allow, gpu_base_check)        # the last gate before features.py may use the GPU
        log("[features] GPU idle check: %d compute processes listed, none blocks (allowed by name: %s)"
            % (len(gpu["processes"]), ", ".join(gpu["allowed"]) or "none"))
    import torch
    import features as F
    import train_head as TH
    ext = TH.extractor_of(orig_meta, fp["orig"])
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("refused: device %s (that of %s) is not available; give --device cpu only with a recorded "
                         "reason" % (device, rel(fp["orig"])))
    cache_dir = os.path.join(REM_FEAT, "cache", F.cache_tag(orig_meta["precision"], device))
    info = features_core(fp["name"], fp["manifest"], fp["ids_col"], fp["out"], ext, orig_meta["precision"], device,
                         cache_dir, F.build_set, batch_size, num_workers, log)
    if gpu is not None:
        info["gpu_check"] = gpu
    return info


# ------------------------------------------------------------------------------------------------ training data
def source(kind: str, arm: str) -> dict:
    """A feature source of an arm: registered (features/sim_<arm>.npz with sim/<arm>/manifest.csv) or a remedy's."""
    _check(arm, ARMS, "arm")
    if kind == "registered":
        return {"kind": kind, "features": os.path.join(FEAT, "sim_%s.npz" % arm), "manifest": reg_manifest_path(arm)}
    fp = feature_paths(_check(kind, REMEDIES, "source kind"), arm)
    return {"kind": kind, "features": fp["out"], "manifest": fp["manifest"]}


def _load_source(src: dict) -> dict:
    import train_head as TH
    if not os.path.isfile(src["features"]) or not os.path.isfile(src["manifest"]):
        raise SystemExit("refused: the %s source is incomplete (%s, %s)" % (src["kind"], rel(src["features"]),
                                                                            rel(src["manifest"])))
    ids, X, shas, meta = TH._load_npz(src["features"])
    try:
        ext = TH.extractor_of(meta, src["features"])
    except ValueError as e:
        raise SystemExit("refused: %s" % e) from None
    pos = {}
    for i, s in enumerate(ids.tolist()):
        if s in pos:
            raise SystemExit("refused: %s repeats id %s" % (rel(src["features"]), s))
        pos[s] = i
    man = {}
    for r in _read_csv(src["manifest"]):
        if r["sample_id"] in man:
            raise SystemExit("refused: %s repeats sample %s" % (rel(src["manifest"]), r["sample_id"]))
        man[r["sample_id"]] = r
    return {"X": X, "shas": shas, "meta": meta, "ext": ext, "pos": pos, "man": man,
            "features_sha256": sha256_file(src["features"]), "manifest_sha256": sha256_file(src["manifest"])}


def assemble(arm: str, train_src: dict, val_src: dict, reg_manifest: str, partners: dict | None = None) -> dict:
    """The data dict of train_head.train (decision 8): rows in the order of the registered manifest, 'train' rows from
    train_src and 'val' rows from val_src, with every cross-check of decision 8 (SystemExit on any failure)."""
    loaded = {}

    def load(src):
        k = (os.path.abspath(src["features"]), os.path.abspath(src["manifest"]))
        if k not in loaded:
            loaded[k] = _load_source(src)
        return loaded[k]

    L = {"train": load(train_src), "val": load(val_src)}
    srcs = {"train": train_src, "val": val_src}
    _same_extractor(L["train"]["ext"], L["val"]["ext"], "training vs validation features of %s" % arm)
    if partners is None and "swap" in (train_src["kind"], val_src["kind"]):
        raise SystemExit("refused: a swap source of %s needs the partner map (decision 5)" % arm)
    reg_rows = _read_csv(reg_manifest)
    reg_sha = {r["sample_id"]: r["sha256"] for r in reg_rows}       # the partners' registered crops (decision 8)
    reg_split = {r["sample_id"]: r["split"] for r in reg_rows}
    ids, y, split = [], [], []
    take = {"train": ([], []), "val": ([], [])}
    seen = set()
    for r in reg_rows:
        sid, sp = r["sample_id"], r["split"]
        if sid in seen or sp not in ("train", "val") or r["label"] not in CLASSES:
            raise SystemExit("refused: %s: bad registered row %s" % (rel(reg_manifest), sid))
        seen.add(sid)
        src, S_ = srcs[sp], L[sp]
        m = S_["man"].get(sid)
        if m is None or m["split"] != sp or m["label"] != r["label"]:
            raise SystemExit("refused: %s: the %s source disagrees with the registered manifest" % (sid, src["kind"]))
        if src["kind"] != "registered":
            if m.get("orig_sha256") != r["sha256"]:
                raise SystemExit("refused: %s: the %s crop was not made from the registered crop" % (sid, src["kind"]))
            if src["kind"] == "swap":
                pid = m.get("partner_id")
                if pid not in reg_sha or pid == sid:
                    raise SystemExit("refused: %s: the swap crop names no registered partner" % sid)
                if pid != partners.get(sid):
                    raise SystemExit("refused: %s: the swap partner is not the registered permutation's" % sid)
                if m.get("partner_sha256") != reg_sha[pid]:
                    raise SystemExit("refused: %s: the swap partner's bytes (partner_sha256) are not the registered "
                                     "crop of %s" % (sid, pid))
                if reg_split[pid] != sp or m.get("partner_split") != sp:
                    raise SystemExit("refused: %s: the swap partner %s is not of the same split (decision 5)"
                                     % (sid, pid))
        j = S_["pos"].get(sid)
        if j is None or S_["shas"][j] != m["sha256"].lower():
            raise SystemExit("refused: %s: the %s features do not hold this crop" % (sid, src["kind"]))
        take[sp][0].append(len(ids))
        take[sp][1].append(j)
        ids.append(sid)
        y.append(CLASSES.index(r["label"]))
        split.append(sp)
    X = np.empty((len(ids), FEAT_DIM), dtype=np.float32)
    for sp, (rows_i, rows_j) in take.items():
        if rows_i:
            X[np.array(rows_i)] = L[sp]["X"][np.array(rows_j)]
    info = {sp: {"kind": srcs[sp]["kind"], "features": rel(srcs[sp]["features"]),
                 "features_sha256": L[sp]["features_sha256"], "manifest": rel(srcs[sp]["manifest"]),
                 "manifest_sha256": L[sp]["manifest_sha256"], "rows": len(take[sp][0])} for sp in ("train", "val")}
    return {"arm": arm, "ids": np.array(ids), "X": X, "y": np.array(y, dtype=np.int64), "split": np.array(split),
            "feat_path": train_src["features"], "feat_sha256": L["train"]["features_sha256"],
            "feat_meta": L["train"]["meta"], "extractor": L["train"]["ext"], "manifest_path": train_src["manifest"],
            "manifest_sha256": L["train"]["manifest_sha256"], "sources": info}


def remedy_data(remedy: str, arm: str) -> dict:
    """The training data of one remedy and arm (decision 8)."""
    tk, vk = SELECTION[_check(remedy, REMEDIES, "remedy")]
    partners = None
    if remedy == "swap":
        partners, _ = partner_map(split_map(_read_csv(reg_manifest_path(arm))))
    return assemble(arm, source(tk, arm), source(vk, arm), reg_manifest_path(arm), partners)


# ------------------------------------------------------------------------------------------------ training
def models_root(remedy: str) -> str:
    return os.path.join(REM, "models", _check(remedy, REMEDIES, "remedy"))


def _quiet(*_args, **_kw) -> None:
    return None


def _state_equal(a: dict, b: dict) -> bool:
    import torch
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def fit_into(out_root: str, arm: str, seed: int, data: dict, summary: bool = True, log=print) -> tuple[str, dict]:
    """train_head.train into out_root (decision 8). An existing head is retrained in a temporary folder and kept only
    if the new .pt bytes are equal (SystemExit otherwise): this study never replaces a head."""
    import train_head as TH
    pt, js = TH.model_paths(out_root, arm, seed)
    if os.path.exists(pt) or os.path.exists(js):
        if not (os.path.isfile(pt) and os.path.isfile(js)):
            raise SystemExit("refused: %s or its record is missing" % rel(pt))
        rec = _read_json(js)
        old = sha256_file(pt)
        if rec["model"]["sha256"] != old:
            raise SystemExit("refused: %s differs from its record" % rel(pt))
        with tempfile.TemporaryDirectory(prefix="remedies_fit_") as tmp:
            TH.train(arm, seed, out_root=tmp, data=data, summary=False, log=_quiet)
            new = sha256_file(TH.model_paths(tmp, arm, seed)[0])
        if new != old:
            raise SystemExit("refused: retraining %s gives other bytes than the existing head; this study never "
                             "replaces a head" % rel(pt))
        log("[train] %s: identical to the existing head; kept" % rel(pt))
        return "kept", rec
    return "written", TH.train(arm, seed, out_root=out_root, data=data, summary=summary, log=log)


def sources_path(remedy: str, arm: str, seed: int) -> str:
    return os.path.join(models_root(remedy), "sources", "%s_seed%d.json" % (arm, seed))


def train_one(remedy: str, arm: str, seed: int, log=print) -> dict:
    """One remedy head (D8 head, train_head.train), after the built-in reproduction check of its arm."""
    import train_head as TH
    _check(remedy, REMEDIES, "remedy")
    _check(arm, ARMS, "arm")
    _check(seed, SEEDS, "seed")
    check_shared_code()
    check_frozen("sim", ["work/out/cmp728/sim/poses.csv", "work/out/cmp728/sim/%s/manifest.csv" % arm])
    reg = source("registered", arm)
    check_frozen("features", [rel(reg["features"])])
    ensure_repro(arm, log)
    data = remedy_data(remedy, arm)
    try:
        split_check = TH.check_splits({arm: data}, SIM)
    except ValueError as e:
        raise SystemExit("refused: %s" % e) from None
    _same_extractor(TH.extractor_of(_npz_meta(reg["features"]), reg["features"]), data["extractor"],
                    "registered vs %s features of %s" % (remedy, arm))
    status, rec = fit_into(models_root(remedy), arm, seed, data, summary=True, log=log)
    pt, _ = TH.model_paths(models_root(remedy), arm, seed)
    side = {"what": "feature sources of a remedy head (train_head's own record names the training source only)",
            "remedy": remedy, "arm": arm, "seed": seed, "model": {"path": rel(pt), "sha256": sha256_file(pt)},
            "selection": SELECTION_TEXT[remedy], "train": data["sources"]["train"], "val": data["sources"]["val"],
            "split_check": split_check, "extractor_equals_registered": True,
            "train_head_sha256": sha256_file(TH.__file__)}
    write_new_or_same(sources_path(remedy, arm, seed), _json_bytes(side))
    log("[train] %s %s seed %d: best epoch %d, validation macro-F1 %.4f on the %s (%s)"
        % (remedy, arm, seed, rec["best_epoch"], rec["val_macro_f1"], SELECTION_TEXT[remedy], status))
    return side


# ------------------------------------------------------------------------------------------------ reproduction check
def repro_path(arm: str) -> str:
    return os.path.join(REM, "models", "repro_check_%s.json" % arm)


def _compare_pred_csv(a: bytes, b: bytes) -> tuple[int, float, int]:
    """(pred mismatches, largest probability difference, rows compared) of two prediction CSVs of the same ids."""
    ra = list(csv.DictReader(io.StringIO(a.decode("utf-8"))))
    rb = list(csv.DictReader(io.StringIO(b.decode("utf-8"))))
    if [r["crop_id"] for r in ra] != [r["crop_id"] for r in rb]:
        return -1, float("inf"), 0
    mism, dmax = 0, 0.0
    for x, z in zip(ra, rb):
        mism += x["pred"] != z["pred"]
        dmax = max(dmax, max(abs(float(x[k]) - float(z[k])) for k in PRED_COLUMNS[4:]))
    return mism, dmax, len(ra)


def repro_key(arm: str) -> dict:
    import train_head as TH
    return {"remedies_sha256": sha256_file(SCRIPT), "train_head_sha256": sha256_file(TH.__file__),
            "features_sha256": sha256_file(os.path.join(FEAT, "sim_%s.npz" % arm)),
            "manifest_sha256": sha256_file(reg_manifest_path(arm)),
            "model_sha256": sha256_file(TH.model_paths(TH.OUT, arm, 0)[0]),
            "preds_sim_sha256": sha256_file(preds_sim_path(arm, 0))}


def repro_check(arm: str, log=print) -> dict:
    """Decision 9: the study's assembly and training call on the REGISTERED features of an arm, seed 0."""
    import train_head as TH
    _check(arm, ARMS, "arm")
    reg = source("registered", arm)
    check_frozen("features", [rel(reg["features"])])
    check_frozen("sim", ["work/out/cmp728/sim/poses.csv", rel(reg["manifest"])])
    pt_reg, _ = TH.model_paths(TH.OUT, arm, 0)
    check_frozen("models", [rel(pt_reg)])
    check_preds_sim(arm)
    t0 = time.time()
    data = assemble(arm, reg, reg, reg["manifest"])
    ref = TH.load_arm(arm)
    data_equal = (data["ids"].tolist() == ref["ids"].tolist() and data["split"].tolist() == ref["split"].tolist()
                  and np.array_equal(data["y"], ref["y"]) and data["X"].dtype == ref["X"].dtype
                  and np.array_equal(data["X"], ref["X"]))
    if not data_equal:
        raise SystemExit("refused: the study's assembly of the registered %s features differs from "
                         "train_head.load_arm" % arm)
    va = data["split"] == "val"
    with open(pt_reg, "rb") as f:
        reg_bytes = f.read()
    _, blob_reg = TH.load_head(pt_reg)
    with open(preds_sim_path(arm, 0), "rb") as f:
        csv_ref = f.read()
    with tempfile.TemporaryDirectory(prefix="remedies_repro_") as tmp:
        TH.train(arm, 0, out_root=tmp, data=data, summary=False, log=_quiet)
        pt1 = TH.model_paths(tmp, arm, 0)[0]
        with open(pt1, "rb") as f:
            bytes1 = f.read()
        model1, blob1 = TH.load_head(pt1)
    csv1 = TH.predictions_csv(data["ids"][va], arm, 0, TH.predict_proba(model1, data["X"][va]))
    mism, dmax, n = _compare_pred_csv(csv1, csv_ref)
    weights_equal = _state_equal(blob1["state_dict"], blob_reg["state_dict"])
    if weights_equal:
        deterministic, how = True, "the new head equals the registered head trained earlier"
    else:
        with tempfile.TemporaryDirectory(prefix="remedies_repro2_") as tmp:
            TH.train(arm, 0, out_root=tmp, data=data, summary=False, log=_quiet)
            _, blob2 = TH.load_head(TH.model_paths(tmp, arm, 0)[0])
        deterministic = _state_equal(blob1["state_dict"], blob2["state_dict"])
        how = "two new runs with the same data and seed are %s" % ("identical" if deterministic else "not identical")
    csv_equal = csv1 == csv_ref
    passed = bool(csv_equal)                       # byte-identical predictions only (decision 9)
    rec = {"what": "built-in reproduction check of the remedy training code path (registered features, seed 0)",
           "arm": arm, "seed": 0, "data_equal_train_head_load_arm": True,
           "pt_bytes_equal_registered": bytes1 == reg_bytes, "weights_equal_registered": weights_equal,
           "preds_sim_csv_bytes_equal": csv_equal, "pred_mismatches": mism, "max_abs_prob_diff": dmax, "n_val": n,
           "best_epoch": int(blob1["best_epoch"]), "registered_best_epoch": int(blob_reg["best_epoch"]),
           "val_macro_f1": float(blob1["val_macro_f1"]), "registered_val_macro_f1": float(blob_reg["val_macro_f1"]),
           "train_head_deterministic_on_cpu": deterministic, "how_determinism_was_judged": how,
           "rule": "passed iff the predictions equal preds_sim/%s_seed0__on_%s.csv byte for byte; the determinism "
                   "reading is a diagnostic only" % (arm, arm), "passed": passed,
           "seconds": round(time.time() - t0, 1)}
    log("[repro] %s: predictions byte-identical %s, weights identical %s, deterministic %s -> %s"
        % (arm, csv_equal, weights_equal, deterministic, "passed" if passed else "FAILED"))
    return rec


def ensure_repro(arm: str, log=print) -> dict:
    """The reproduction record of an arm for the current code and inputs; runs the check when there is none."""
    path = repro_path(arm)
    key = repro_key(arm)
    if os.path.isfile(path):
        doc = _read_json(path)
        if doc.get("key") == key and doc.get("passed") is True:
            return doc
    doc = repro_check(arm, log)
    doc["key"] = key
    _atomic_bytes(path, _json_bytes(doc))
    if not doc["passed"]:
        raise SystemExit("refused: the reproduction check of %s failed (%s); no remedy head is trained"
                         % (arm, rel(path)))
    return doc


# ------------------------------------------------------------------------------------------------ predictions
def load_remedy_models(remedy: str) -> dict:
    """{(arm, seed): {'model', 'rec', 'sha256', 'path'}}; each .pt must equal its records (train_head and sources)."""
    import train_head as TH
    out = {}
    for arm in ARMS:
        for seed in SEEDS:
            pt, js = TH.model_paths(models_root(remedy), arm, seed)
            side = sources_path(remedy, arm, seed)
            if not (os.path.isfile(pt) and os.path.isfile(js) and os.path.isfile(side)):
                raise SystemExit("refused: the %s head %s seed %d is missing; run 'train' first" % (remedy, arm, seed))
            rec, src = _read_json(js), _read_json(side)
            sha = sha256_file(pt)
            if sha != rec["model"]["sha256"] or sha != src["model"]["sha256"]:
                raise SystemExit("refused: %s differs from its records" % rel(pt))
            model, _ = TH.load_head(pt)
            out[(arm, seed)] = {"model": model, "rec": rec, "sha256": sha, "path": rel(pt)}
    return out


def real_inputs(remedy: str, variant: str) -> tuple[list[str], np.ndarray, dict]:
    """(crop ids of every row of the variant, both floors, in registered manifest order; features; record)."""
    import train_head as TH
    check_frozen("real", ["work/out/cmp728/real/crops_manifest.csv"])
    if remedy == "swap":
        check_frozen("features", ["work/out/cmp728/features/real_%s.npz" % variant])
        ids, X, feat_path, man_path, meta = TH._real_inputs(P, variant)
        info = {"features": rel(feat_path), "features_sha256": sha256_file(feat_path), "manifest": rel(man_path),
                "manifest_sha256": sha256_file(man_path), "n": len(ids)}
        return list(ids), X, dict(info, extractor=TH.extractor_of(meta, feat_path))
    reg = real_rows_all(variant)
    fp = feature_paths("real_tight", variant)
    if not (os.path.isfile(fp["manifest"]) and os.path.isfile(fp["out"])):
        raise SystemExit("refused: %s or its features are missing; run real-masks and features first"
                         % rel(fp["manifest"]))
    tight = _read_csv(fp["manifest"])
    if [r["crop_id"] for r in tight] != [r["crop_id"] for r in reg] \
            or any(t["orig_sha256"] != r["sha256"] for t, r in zip(tight, reg)):
        raise SystemExit("refused: %s does not mask the registered crops in their order" % rel(fp["manifest"]))
    check_frozen("features", [rel(fp["orig"])])
    # the full check of the features step (list hash, no filter, off_size 0, extractor), before the features are used
    verify_features(fp["out"], tight, "crop_id", sha256_file(fp["manifest"]),
                    TH.extractor_of(_npz_meta(fp["orig"]), fp["orig"]))
    ids, X, shas, meta = TH._load_npz(fp["out"])
    if list(ids) != [r["crop_id"] for r in reg] or list(shas) != [t["sha256"] for t in tight]:
        raise SystemExit("refused: %s does not hold the masked crops of %s" % (rel(fp["out"]), rel(fp["manifest"])))
    info = {"features": rel(fp["out"]), "features_sha256": sha256_file(fp["out"]), "manifest": rel(fp["manifest"]),
            "manifest_sha256": sha256_file(fp["manifest"]), "n": len(ids)}
    return list(ids), X, dict(info, extractor=TH.extractor_of(meta, fp["out"]))


def pred_dir(remedy: str, folder: str) -> str:
    return os.path.join(REM, "preds", _check(remedy, REMEDIES, "remedy"), folder)


def run_predict(remedy: str, log=print) -> dict:
    """Every remedy head on the real crops of both variants (both floors) and on its simulator selection rows."""
    import train_head as TH
    _check(remedy, REMEDIES, "remedy")
    check_shared_code()
    models = load_remedy_models(remedy)
    files, feats = {}, {}
    for variant in VARIANTS:
        ids, X, info = real_inputs(remedy, variant)
        ext = info.pop("extractor")
        feats[variant] = info
        for (arm, seed), m in sorted(models.items()):
            _same_extractor(m["rec"]["features"]["extractor"], ext, "%s %s_seed%d vs %s" % (remedy, arm, seed,
                                                                                            info["features"]))
            data = TH.predictions_csv(ids, arm, seed, TH.predict_proba(m["model"], X))
            path = os.path.join(pred_dir(remedy, variant), "%s_seed%d.csv" % (arm, seed))
            write_new_or_same(path, data)
            files[rel(path)] = sha256_bytes(data)
    for arm in ARMS:
        data_arm = remedy_data(remedy, arm)
        va = data_arm["split"] == "val"
        ids, X = data_arm["ids"][va].tolist(), data_arm["X"][va]
        feats["sim_val_" + arm] = data_arm["sources"]["val"]
        for seed in SEEDS:
            m = models[(arm, seed)]
            _same_extractor(m["rec"]["features"]["extractor"], data_arm["extractor"], "%s %s_seed%d" % (remedy, arm,
                                                                                                       seed))
            data = TH.predictions_csv(ids, arm, seed, TH.predict_proba(m["model"], X))
            path = os.path.join(pred_dir(remedy, "sim_val"), "%s_seed%d.csv" % (arm, seed))
            write_new_or_same(path, data)
            files[rel(path)] = sha256_bytes(data)
    index = {"what": "predictions of the %s heads (registered CSV format; real rows of both floors in manifest "
                     "order, Kat_2 written and hashed only; sim_val = the selection rows: %s)"
                     % (REMEDY_TEXT[remedy], SELECTION_TEXT[remedy]),
             "remedy": remedy, "files_sha256": files, "inputs": feats,
             "models": {"%s_seed%d" % k: {"path": m["path"], "sha256": m["sha256"]} for k, m in sorted(models.items())},
             "train_head_sha256": sha256_file(TH.__file__)}
    write_new_or_same(pred_index_path(remedy), _json_bytes(index))
    log("[predict] %s: %d prediction files written or kept; nothing is summarised" % (remedy, len(files)))
    return index


# ------------------------------------------------------------------------------------------------ hash
def pred_index_path(remedy: str, rem: str | None = None) -> str:
    return os.path.join(rem or REM, "preds", _check(remedy, REMEDIES, "remedy"), "index.json")


def preds_sha_path(rem: str | None = None) -> str:
    """remedies/preds.sha256 (of `rem`, default: REM at call time)."""
    return os.path.join(rem or REM, "preds.sha256")


def expected_pred_files(rem: str | None = None) -> list[str]:
    """Every prediction CSV and index of both remedies under `rem` (default: REM at call time)."""
    rem = rem or REM
    out = []
    for remedy in REMEDIES:
        for folder in VARIANTS + ("sim_val",):
            out += [os.path.join(rem, "preds", remedy, folder, "%s_seed%d.csv" % (a, s)) for a in ARMS for s in SEEDS]
        out.append(os.path.join(rem, "preds", remedy, "index.json"))
    return out


def _listed_files(rem: str) -> list[str]:
    root = os.path.join(rem, "preds")
    out = []
    for dirpath, _, names in os.walk(root):
        out += [os.path.join(dirpath, n) for n in names]
    return out


def read_hash_file(path: str) -> dict[str, str]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                sha, _, p = line.partition(" ")
                out[p.lstrip("*")] = sha.lower()
    return out


def check_preds_sha(rem: str | None = None, path: str | None = None) -> dict[str, str]:
    """remedies/preds.sha256 must exist, list exactly the expected files, and every file must still match (rem
    default: REM at call time)."""
    rem = rem or REM
    path = path or preds_sha_path(rem)
    if not os.path.isfile(path):
        raise SystemExit("refused: %s is missing; run 'hash' before any analysis" % rel(path))
    rec = read_hash_file(path)
    want = sorted(rel(p) for p in expected_pred_files(rem))
    if sorted(rec) != want:
        raise SystemExit("refused: %s does not list exactly the expected prediction files" % rel(path))
    bad = [p for p, s in rec.items() if not os.path.isfile(_abs(p)) or sha256_file(_abs(p)) != s]
    if bad:
        raise SystemExit("refused: prediction files changed since %s: %s" % (rel(path), bad))
    return rec


def run_hash(rem: str | None = None, path: str | None = None, log=print) -> dict[str, str]:
    """Hash every prediction file and index of both remedies (refuses while one is missing or an extra file exists);
    an existing hash file is only checked (rem default: REM at call time)."""
    rem = rem or REM
    path = path or preds_sha_path(rem)
    want = expected_pred_files(rem)
    missing = [rel(p) for p in want if not os.path.isfile(p)]
    if missing:
        raise SystemExit("refused: %d prediction files are missing (e.g. %s); run 'predict' for both remedies"
                         % (len(missing), missing[0]))
    extra = sorted(set(os.path.abspath(p) for p in _listed_files(rem)) - set(os.path.abspath(p) for p in want))
    if extra:
        raise SystemExit("refused: unexpected files under %s: %s" % (rel(os.path.join(rem, "preds")),
                                                                    [rel(p) for p in extra[:3]]))
    if os.path.exists(path):
        rec = check_preds_sha(rem, path)
        log("[hash] %s kept (%d files, all unchanged)" % (rel(path), len(rec)))
        return rec
    lines = ["# remedy study predictions (both floors, both variants, simulator validation) and their indexes, "
             "written %s before any analysis" % _now()]
    rec = {}
    for p in sorted(want, key=rel):
        rec[rel(p)] = sha256_file(p)
        lines.append("%s *%s" % (rec[rel(p)], rel(p)))
    _atomic_bytes(path, ("\n".join(lines) + "\n").encode("utf-8"))
    log("[hash] wrote %s (%d files)" % (rel(path), len(rec)))
    return rec


# ------------------------------------------------------------------------------------------------ analysis: inputs
def _score():
    import score as S                              # the frozen scorer, imported read-only (importing reads nothing)
    return S


def kat1_crop_ids(variant: str, manifest: str = MANIFEST) -> list[str]:
    """The Kat_1 crop ids of a variant from the crops manifest, in manifest order (decision 11; 150, else exit)."""
    _check(variant, VARIANTS, "variant")
    ids = [r["crop_id"] for r in _read_csv(manifest) if r["variant"] == variant and r["floor"] == KAT1]
    if len(ids) != N_KAT1_CROPS or len(set(ids)) != N_KAT1_CROPS:
        raise SystemExit("refused: %d Kat_1 rows of variant %s, expected %d distinct" % (len(ids), variant,
                                                                                       N_KAT1_CROPS))
    return ids


def read_kat1_preds(path: str, model: str, seed: int, wanted) -> dict[str, str]:
    """{crop_id: pred} of the rows whose crop_id is in `wanted`. Every other row is skipped on its first field alone,
    before any other field is used (decision 11); a wanted row must be a valid row of this model and seed."""
    wanted = set(wanted)
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        if next(rd, None) != PRED_COLUMNS:
            raise SystemExit("refused: %s is not a contract prediction file" % rel(path))
        for row in rd:
            if not row or row[0] not in wanted:
                continue
            cid = row[0]
            if len(row) != len(PRED_COLUMNS) or row[1] != model or row[2] != str(seed) or cid in out \
                    or row[3] not in CLASSES:
                raise SystemExit("refused: %s: bad row %s" % (rel(path), cid))
            out[cid] = row[3]
    missing = wanted - set(out)
    if missing:
        raise SystemExit("refused: %s lacks %d of the wanted rows" % (rel(path), len(missing)))
    return out


def read_runs(folder: str, wanted) -> dict[tuple[str, int], dict[str, str]]:
    """{(arm, seed): {crop_id: pred}} of the nine heads in a prediction folder, wanted rows only."""
    return {(a, s): read_kat1_preds(os.path.join(folder, "%s_seed%d.csv" % (a, s)), a, s, wanted)
            for a in ARMS for s in SEEDS}


def kat1_columns(variant: str, log: list, manifest: str = MANIFEST, tours: str = TOURS,
                 labels_path: str = USER_LABELS) -> tuple[list, dict]:
    """(columns sorted by (floor, column_id), {column: crop ids}) of the scored Kat_1 crops, from score.py's readers;
    every label concrete, 50 columns and 150 crops (else SystemExit)."""
    S = _score()
    floors = [KAT1]
    expected = S.expected_columns(floors, log)
    all_crops, _ = S.read_manifest(Path(manifest), "manifest", log)
    vcrops = S.select_variant(all_crops, variant)
    labels = S.read_labels(Path(labels_path), 1, log)
    table = S.check_tours(S.read_tours(Path(tours), log), floors, expected)
    crops, _ = S.split_by_status(vcrops, table, floors, expected)
    ev = S.evaluate(crops, labels.by_column, {}, floors, b=1, seed=S.BOOT_SEED, known_ids={c.crop_id for c in vcrops})
    cols = list(ev.columns)
    n = sum(len(ev.column_crops[c]) for c in cols)
    if len(cols) != N_KAT1_COLUMNS or n != N_KAT1_CROPS:
        raise SystemExit("refused: %d columns / %d crops on Kat_1 (%s), expected %d / %d"
                         % (len(cols), n, variant, N_KAT1_COLUMNS, N_KAT1_CROPS))
    if any(labels.by_column[c] != "concrete" for c in cols) or cols != sorted(cols):
        raise SystemExit("refused: this analysis assumes every scored Kat_1 column is labelled concrete")
    return cols, {c: list(ev.column_crops[c]) for c in cols}


# ------------------------------------------------------------------------------------------------ analysis: core
def bootstrap_weights(n_columns: int, b: int | None = None, seed: int | None = None) -> np.ndarray:
    """(b, n) times each column is drawn, from score.bootstrap_column_draws."""
    S = _score()
    b = S.BOOT_B if b is None else b
    seed = S.BOOT_SEED if seed is None else seed
    W = np.empty((b, n_columns), dtype=np.float64)
    for i, idx in enumerate(S.bootstrap_column_draws(n_columns, b, seed)):
        W[i] = np.bincount(idx, minlength=n_columns)
    return W


def column_counts(columns, column_crops, preds: dict) -> tuple[np.ndarray, np.ndarray]:
    """(answers other than concrete, crops) per column of one run; SystemExit on a missing or non-class answer."""
    cnt, tot = [], []
    for c in columns:
        ids = column_crops[c]
        miss = [i for i in ids if i not in preds]
        if miss:
            raise SystemExit("refused: no prediction for %d crops" % len(miss))
        if any(preds[i] not in CLASSES for i in ids):
            raise SystemExit("refused: a prediction is not a class")
        cnt.append(sum(preds[i] != "concrete" for i in ids))
        tot.append(len(ids))
    return np.asarray(cnt, np.float64), np.asarray(tot, np.float64)


def model_share(columns, column_crops, runs: dict, arm: str, W: np.ndarray) -> dict:
    """An arm's not-concrete share: exact seed mean, per seed, (B,) draws (mean over seeds), answers summed over seeds.
    runs: {(arm, seed): {crop_id: pred}}; the seeds must be exactly 0, 1, 2."""
    seeds = sorted(s for (a, s) in runs if a == arm)
    if tuple(seeds) != SEEDS:
        raise SystemExit("refused: %s has seeds %s, expected %s" % (arm, seeds, SEEDS))
    per_seed, draws, counts = {}, [], Counter()
    tot = None
    for s in seeds:
        preds = runs[(arm, s)]
        cnt, tot = column_counts(columns, column_crops, preds)
        per_seed[s] = Fraction(int(cnt.sum()), int(tot.sum()))
        draws.append((W @ cnt) / (W @ tot))
        for c in columns:
            for i in column_crops[c]:
                counts[preds[i]] += 1
    point = sum(per_seed.values(), Fraction(0)) / len(seeds)
    return {"point": point, "per_seed": per_seed, "draws": np.mean(np.vstack(draws), axis=0),
            "counts": {c: int(counts[c]) for c in CLASSES}, "n_crops_per_seed": int(tot.sum())}


def paired(a: dict, b: dict) -> dict:
    """a - b on the same draws."""
    S = _score()
    d = a["draws"] - b["draws"]
    d = np.where(np.abs(d) < S.SNAP, 0.0, d)
    return {"point": a["point"] - b["point"], "ci95": S.percentile_interval(d),
            "share_draws_ge_0": float(np.mean(d >= 0)), "share_draws_le_0": float(np.mean(d <= 0))}


def e2a_reading(remedy_share: dict, registered_share: dict, diff: dict, arm: str) -> dict:
    """Lower than the registered heads (exact) with the upper end of the paired 95% interval below 0."""
    lower = remedy_share["point"] < registered_share["point"]
    below = diff["ci95"][1] < 0
    return {"verdict": "holds" if lower and below else "does not hold",
            "role": "rule" if arm in E2A_ARMS else "reported (not a rule for this arm)",
            "remedy_share": float(remedy_share["point"]), "registered_share": float(registered_share["point"]),
            "difference": float(diff["point"]), "difference_ci95": [float(v) for v in diff["ci95"]],
            "remedy_below_registered": bool(lower), "interval_below_zero": bool(below)}


def e2b_reading(f1_seed_mean: Fraction) -> dict:
    """The simulator validation macro-F1 seed mean (exact) at least 9/10."""
    return {"verdict": "holds" if f1_seed_mean >= E2B_MIN else "does not hold",
            "macro_f1_seed_mean": float(f1_seed_mean), "threshold": float(E2B_MIN)}


def macro_f1_exact(y_true, y_pred) -> Fraction:
    """Mean over the 3 classes of 2TP / (2TP + FP + FN) (0 when undefined), exact; train_head.macro_f1's rule."""
    t, p = np.asarray(y_true), np.asarray(y_pred)
    per = []
    for c in range(len(CLASSES)):
        tp = int(np.sum((t == c) & (p == c)))
        den = 2 * tp + int(np.sum((t != c) & (p == c))) + int(np.sum((t == c) & (p != c)))
        per.append(Fraction(2 * tp, den) if den else Fraction(0))
    return sum(per, Fraction(0)) / len(CLASSES)


def read_sim_preds(path: str, arm: str, seed: int, ids: list[str]) -> list[str]:
    """The predictions of a sim_val CSV, which must hold exactly `ids` in order."""
    rows = _read_csv(path)
    if not rows or list(rows[0].keys()) != PRED_COLUMNS or [r["crop_id"] for r in rows] != list(ids) \
            or any(r["model"] != arm or r["seed"] != str(seed) or r["pred"] not in CLASSES for r in rows):
        raise SystemExit("refused: %s does not hold the selection rows of %s seed %d" % (rel(path), arm, seed))
    return [r["pred"] for r in rows]


def _hashed_now(path: str, hashed: dict[str, str], what: str) -> None:
    """`path` must be listed in remedies/preds.sha256 (`hashed`, from check_preds_sha) and still match it."""
    want = hashed.get(rel(path))
    if want is None or not os.path.isfile(path) or sha256_file(path) != want:
        raise SystemExit("refused: %s (%s) is not listed in or differs from remedies/preds.sha256" % (rel(path), what))


def sim_validation(hashed: dict[str, str], log=print) -> dict:
    """Per remedy and arm: the validation macro-F1 per seed (exact and train_head's float), its seed mean, E2-b, and
    the check that each value equals the training record of the hashed head (decision 11); plus the registered
    heads' values for reference. hashed: {path: sha256} of remedies/preds.sha256 (check_preds_sha)."""
    import train_head as TH
    out = {"registered": {}}
    cells = _read_json(os.path.join(P, "preds_sim", "matrix.json"))["cells"]
    for arm in ARMS:
        check_preds_sim(arm)
        vals = {int(c["seed"]): float(c["macro_f1"]) for c in cells if c["train_arm"] == arm
                and c["test_arm"] == arm}
        out["registered"][arm] = {"selection_set": "original validation crops", "per_seed": {str(s): vals[s]
                                                                                           for s in SEEDS},
                                  "macro_f1_seed_mean": float(np.mean([vals[s] for s in SEEDS]))}
    for remedy in REMEDIES:
        out[remedy] = {}
        idx_path = pred_index_path(remedy)
        _hashed_now(idx_path, hashed, "the %s prediction index" % remedy)
        idx_models = _read_json(idx_path).get("models", {})
        for arm in ARMS:
            reg = [r for r in _read_csv(reg_manifest_path(arm)) if r["split"] == "val"]
            ids = [r["sample_id"] for r in reg]
            y = np.array([CLASSES.index(r["label"]) for r in reg])
            per_exact, per_float, equal = {}, {}, {}
            for seed in SEEDS:
                path = os.path.join(pred_dir(remedy, "sim_val"), "%s_seed%d.csv" % (arm, seed))
                _hashed_now(path, hashed, "simulator validation predictions")
                preds = read_sim_preds(path, arm, seed, ids)
                yhat = np.array([CLASSES.index(p) for p in preds])
                per_exact[seed] = macro_f1_exact(y, yhat)
                per_float[seed] = TH.macro_f1(y, yhat)[0]
                pt, js = TH.model_paths(models_root(remedy), arm, seed)
                if not (os.path.isfile(pt) and os.path.isfile(js)):
                    raise SystemExit("refused: the %s head %s seed %d or its record is missing" % (remedy, arm, seed))
                rec = _read_json(js)
                listed = idx_models.get("%s_seed%d" % (arm, seed)) or {}
                rec_sha = (rec.get("model") or {}).get("sha256")
                if not (rec_sha == sha256_file(pt) == listed.get("sha256")) or listed.get("path") != rel(pt):
                    raise SystemExit("refused: the training record of the %s head %s seed %d does not belong to the "
                                     "head that %s lists (model sha256 of the record, the .pt and the index differ)"
                                     % (remedy, arm, seed, rel(idx_path)))
                equal[seed] = per_float[seed] == rec["val_macro_f1"]
            if not all(equal.values()):
                raise SystemExit("refused: the %s %s validation predictions do not give the training record's "
                                 "macro-F1" % (remedy, arm))
            mean = sum(per_exact.values(), Fraction(0)) / len(SEEDS)
            out[remedy][arm] = {"selection_set": SELECTION_TEXT[remedy], "n_val": len(ids),
                                "per_seed": {str(s): float(v) for s, v in per_exact.items()},
                                "macro_f1_seed_mean": _frac(mean), "equals_training_record": True,
                                "records_belong_to_hashed_heads": True, "E2_b": e2b_reading(mean)}
    return out


def _stats(x) -> dict | None:
    x = np.asarray(x, float)
    if x.size == 0:
        return None
    return {"n": int(x.size), "min": float(x.min()), "median": float(np.median(x)), "mean": float(x.mean()),
            "p90": float(np.percentile(x, 90)), "max": float(x.max())}


def kat1_box_geometry(variant: str, man_rows: list[dict] | None = None) -> dict:
    """Geometry only, Kat_1 rows (decision 11): every tight mask's box equals context_ablation.real_box, and the share
    of the element's zero-noise box outside the dilated box the mask keeps. man_rows: the real_tight manifest rows
    (default: the written manifest)."""
    if man_rows is None:
        man_rows = _read_csv(feature_paths("real_tight", variant)["manifest"])
    man = {r["crop_id"]: r for r in man_rows}
    RF = CA._real_frames()
    cam = croprule.load_camera(FLOOR_CODES[KAT1])
    shares, n_outside_crop = [], 0
    rows = [r for r in real_rows_all(variant) if r["floor"] == KAT1]       # the Kat_1 rows, before anything else
    for r in rows:
        rec = CA.real_box(r, RF, cam)
        box_px, dil_px = box_rects(rec)
        m = man.get(r["crop_id"])
        if m is None or m["box"] != CA.mask_rect_text(MASK_MODE, box_px, dil_px) or m["box_px"] != rec["box_px"]:
            raise SystemExit("refused: the tight mask of %s used another box than context_ablation.real_box gives"
                             % r["crop_id"])
        off = CA.true_box_offset(rec, CA.real_true_box(r, RF, cam))
        if off["true_outside_dil_share"] == "":
            n_outside_crop += 1
        else:
            shares.append(float(off["true_outside_dil_share"]))
    return {"n": len(rows), "n_true_box_outside_crop": n_outside_crop,
            "n_some_true_box_outside_kept_region": int(sum(v > 0 for v in shares)),
            "true_box_share_outside_kept_region": _stats(shares),
            "definition": "share of the pixels of the element's zero-noise box (cover rule, clipped to the crop) that "
                          "lie outside the dilated box the tight mask keeps; that box follows the crop's own pose"}


def swap_composites() -> tuple[dict, dict[str, str]]:
    """({arm: the 'partners' block of the arm's swap manifest.json}, {path: sha256}) (decision 4; simulator geometry
    only). Each manifest.json must describe the full arm (no preview), carry the sha256 of its manifest.csv and
    record the registered partner rule (seed 20261130, no pair across splits)."""
    out, files = {}, {}
    for arm in ARMS:
        d = remedy_dir("swap", arm)
        mj, mc = os.path.join(d, "manifest.json"), os.path.join(d, "manifest.csv")
        if not (os.path.isfile(mj) and os.path.isfile(mc)):
            raise SystemExit("refused: %s or its manifest.json is missing; run 'make --remedy swap' first" % rel(mc))
        prov = _read_json(mj)
        man_sha = sha256_file(mc)
        if prov.get("remedy") != "swap" or prov.get("arm") != arm or prov.get("preview_limit_per_class") is not None \
                or prov.get("manifest_sha256") != man_sha or "partners" not in prov:
            raise SystemExit("refused: %s does not describe the full swap manifest %s" % (rel(mj), rel(mc)))
        if prov["partners"].get("seed") != PARTNER_SEED or prov["partners"].get("n_other_split") != 0:
            raise SystemExit("refused: %s was not made with the registered partner rule (seed %d, within each split)"
                             % (rel(mc), PARTNER_SEED))
        out[arm] = prov["partners"]
        files[rel(mj)] = sha256_file(mj)
        files[rel(mc)] = man_sha
    return out, files


def check_registered_against_summary(variant: str, shares: dict) -> dict:
    """The registered heads' Kat_1 answers (summed over seeds), shares and 95% intervals (the same draws, so equal up
    to float rounding, 1e-9) must equal final_kat1_summary.json."""
    S = _score()
    reg = _read_json(FINAL_SUMMARY)["sets"]["registered_%s" % variant]
    out = {}
    for arm in ARMS:
        want, sh = reg["models"][arm], shares[arm]
        counts = want["predicted_counts_summed_over_seeds"]
        ci = S.percentile_interval(sh["draws"])
        if any(int(counts[c]) != sh["counts"][c] for c in CLASSES) or int(counts.get("no_valid_prediction", 0)) \
                or int(reg["n_scored_crops"]) != N_KAT1_CROPS or float(sh["point"]) != want["false_alarm_share"] \
                or any(abs(a - b) > 1e-9 for a, b in zip(ci, want["false_alarm_share_ci95"])):
            raise SystemExit("refused: the registered %s answers of %s differ from %s" % (variant, arm,
                                                                                          rel(FINAL_SUMMARY)))
        out[arm] = True
    return out


def real_tables(columns, column_crops, runs_by_model: dict, W: np.ndarray) -> dict:
    """Shares of every model ('registered', 'tight', 'swap') and arm, and remedy - registered, with raw values."""
    shares = {m: {arm: model_share(columns, column_crops, runs, arm, W) for arm in ARMS}
              for m, runs in runs_by_model.items()}
    diffs = {r: {arm: paired(shares[r][arm], shares["registered"][arm]) for arm in ARMS} for r in REMEDIES}
    return {"shares": shares, "diffs": diffs}


def _share_out(sh: dict) -> dict:
    return {"share": float(sh["point"]), "exact": "%d/%d" % (sh["point"].numerator, sh["point"].denominator),
            "ci95": _score().percentile_interval(sh["draws"]),
            "per_seed": {str(s): float(v) for s, v in sh["per_seed"].items()},
            "answers_summed_over_seeds": sh["counts"], "crops_per_seed": sh["n_crops_per_seed"]}


def _diff_out(d: dict) -> dict:
    return {"difference": float(d["point"]), "exact": "%d/%d" % (d["point"].numerator, d["point"].denominator),
            "ci95": [float(v) for v in d["ci95"]], "share_draws_ge_0": d["share_draws_ge_0"],
            "share_draws_le_0": d["share_draws_le_0"]}


def readings(table: dict, status: str) -> dict:
    return {"status": status,
            "E2_a": {r: {arm: e2a_reading(table["shares"][r][arm], table["shares"]["registered"][arm],
                                          table["diffs"][r][arm], arm) for arm in ARMS} for r in REMEDIES}}


KAT2_NOTE = {
    "status": "not computed: it waits for the user's Kat_2 labels; nothing about Kat_2 is computed here",
    "E2_C1": {"remedy": "swap", "arm": "clutter",
              "comparison": "context-swap clutter heads minus registered clutter heads, macro-F1 on both floors",
              "holds_iff": "the seed-mean difference is above 0 and the lower end of its paired 95% interval is "
                           "above 0"},
    "E2_C2": {"remedy": "tight", "arm": "clutter",
              "comparison": "tight-masking clutter heads minus registered clutter heads, macro-F1 on both floors",
              "holds_iff": "the seed-mean difference is above 0 and the lower end of its paired 95% interval is "
                           "above 0"},
    "how": ["The frozen score.py (sha256 29301e55d9a903122eeff262bf2786d60da9977230364d2c690ec3ff8a0bba8b) with the "
            "user's labels of both floors, --floors Kat_1 Kat_2, --variant noise, --tours real/tours_score.json, "
            "B 10000 and seed 0.",
            "Registered heads: preds/noise/clutter_seed{0,1,2}.csv. Remedies: remedies/preds/swap/noise/ and "
            "remedies/preds/tight/noise/clutter_seed{0,1,2}.csv, the same CSV format and crop ids, hashed in "
            "remedies/preds.sha256 before any label of Kat_2 exists.",
            "score.py's column draws depend only on the number of scored columns and the seed, so the registered and "
            "remedy runs are scored on the same draws. The paired difference of the seed means and its 95% "
            "percentile interval are computed on those common draws with score.py's own functions (score.evaluate "
            "on both runs together, the remedy runs under another model name), never by re-implementing the metric.",
            "The noise variant decides; the zero variant is the sensitivity reading."]}


def assemble_doc(tables: dict, sim: dict, n_draws: int, checks: dict | None = None, inputs: dict | None = None,
                 geometry: dict | None = None, composites: dict | None = None) -> dict:
    """The analysis document from {variant: real_tables(...)}, sim_validation(), {variant: kat1_box_geometry()} and
    swap_composites() (no I/O)."""
    S = _score()
    real, diffs = {}, {}
    for variant, t in tables.items():
        real[variant] = {m: {arm: _share_out(t["shares"][m][arm]) for arm in ARMS} for m in t["shares"]}
        diffs[variant] = {r: {arm: _diff_out(t["diffs"][r][arm]) for arm in ARMS} for r in REMEDIES}
    primary = readings(tables["noise"], "registered (noise variant)")
    primary["E2_b"] = {r: {arm: sim[r][arm]["E2_b"] for arm in ARMS} for r in REMEDIES}
    sensitivity = {"zero": readings(tables["zero"], "sensitivity (zero variant)")} if "zero" in tables else {}
    return {"what": "EXPLORATORY, POST HOC study of two simulator-trained remedies for the heads' false answers on "
                    "Kat_1 (protocol Section 27). Every Kat_1 user label is concrete, so every answer other than "
                    "concrete is a false alarm.",
            "script": rel(SCRIPT), "script_sha256": sha256_file(SCRIPT), "protocol_names": PROTOCOL_NAMES,
            "remedies": {"tight": "every simulator crop masked outside the element's dilated box with grey 128 "
                                  "(training and validation); selection on the masked validation crops; the real "
                                  "crops masked the same way",
                         "swap": "every simulator crop given a partner sample's context (a seeded derangement within "
                                 "each split of the arm, regardless of class); selection on the original validation "
                                 "crops; the real crops unchanged"},
            "bootstrap": {"b": int(n_draws), "seed": S.BOOT_SEED, "draws": "score.bootstrap_column_draws",
                          "unit": "column (a drawn column brings its crops)", "n_columns": N_KAT1_COLUMNS,
                          "interval": "score.percentile_interval (2.5, 97.5)", "model_value": "mean over seeds 0-2",
                          "paired": "remedy minus registered heads of the same arm, on the same draws"},
            "simulator_validation": sim, "kat1_not_concrete_share": real, "paired_differences": diffs,
            "readings": {"primary": primary, "sensitivity": sensitivity}, "kat2_confirmatory": KAT2_NOTE,
            "tight_mask_geometry_kat1": geometry or {}, "swap_composites": composites or {}, "checks": checks or {},
            "scope": {"floors_analysed": [KAT1], "kat_2": "predictions written and hashed only, never read here",
                      "labels": "user Kat_1 labels (all concrete)", "vlm": "not part of this study"},
            "inputs": [{"path": p, "sha256": h} for p, h in sorted((inputs or {}).items())]}


def analyse(write: bool = True, log=print) -> dict:
    """The registered outcomes on Kat_1 (decision 11); writes analysis/remedies.json and .md once."""
    slog: list = []
    inputs = preflight()
    hashed = check_preds_sha()
    inputs.update(hashed)
    tables, checks = {}, {"preds_sha256_verified_files": len(hashed), "kat1_rows_from_manifest": {},
                          "registered_equal_final_kat1_summary": {}}
    W, cols0 = None, None
    for variant in VARIANTS:
        kat1 = kat1_crop_ids(variant)                  # before any prediction file is opened
        checks["kat1_rows_from_manifest"][variant] = len(kat1)
        cols, colcrops = kat1_columns(variant, slog)
        if sorted(i for c in cols for i in colcrops[c]) != sorted(kat1):
            raise SystemExit("refused: the scored Kat_1 crops of %s are not the manifest's Kat_1 rows" % variant)
        if cols0 is None:
            cols0, W = cols, bootstrap_weights(len(cols))
        elif cols != cols0:
            raise SystemExit("refused: the two variants score other Kat_1 columns")
        runs = {"registered": read_runs(os.path.join(P, "preds", variant), kat1)}
        for remedy in REMEDIES:
            runs[remedy] = read_runs(pred_dir(remedy, variant), kat1)
        tables[variant] = real_tables(cols, colcrops, runs, W)
        checks["registered_equal_final_kat1_summary"][variant] = check_registered_against_summary(
            variant, tables[variant]["shares"]["registered"])
    sim = sim_validation(hashed, log)
    geometry = {variant: kat1_box_geometry(variant) for variant in VARIANTS}
    checks["tight_masks_equal_real_box_kat1"] = {variant: geometry[variant]["n"] for variant in VARIANTS}
    composites, comp_files = swap_composites()
    inputs.update(comp_files)
    checks["reproduction"] = {}
    for arm in ARMS:
        if not os.path.isfile(repro_path(arm)):
            raise SystemExit("refused: %s is missing; the heads of %s were not trained by this script"
                             % (rel(repro_path(arm)), arm))
        doc = _read_json(repro_path(arm))
        checks["reproduction"][arm] = {k: doc.get(k) for k in ("passed", "train_head_deterministic_on_cpu",
                                                               "preds_sim_csv_bytes_equal",
                                                               "weights_equal_registered")}
    for rec in slog:
        inputs.setdefault(rec["path"], rec["sha256"])
    doc = assemble_doc(tables, sim, W.shape[0], checks, inputs, geometry, composites)
    if write:
        write_new_or_same(ANALYSIS_JSON, _json_bytes(doc))
        write_new_or_same(ANALYSIS_MD, render_md(doc).encode("utf-8"))
        log("[analyse] wrote %s and %s" % (rel(ANALYSIS_JSON), rel(ANALYSIS_MD)))
    return doc


# ------------------------------------------------------------------------------------------------ markdown
def _f3(x) -> str:
    return "n/a" if x is None else "%.3f" % x


def _ci(ci) -> str:
    return "n/a" if ci is None else "[%.3f, %.3f]" % (ci[0], ci[1])


def _offset_text(geo_all: dict | None) -> str:
    geo = (geo_all or {}).get("noise")
    if not geo or not geo.get("true_box_share_outside_kept_region"):
        return ""
    s = geo["true_box_share_outside_kept_region"]
    out = (": in %d of %d Kat_1 crops part of the element's noise-free box lies outside the region the mask keeps "
           "(median share %.3f, largest %.3f)" % (geo["n_some_true_box_outside_kept_region"], geo["n"], s["median"],
                                                  s["max"]))
    zero = (geo_all or {}).get("zero")
    if zero and zero.get("n_some_true_box_outside_kept_region") == 0 and zero.get("n_true_box_outside_crop") == 0:
        out += "; without noise no crop has such an offset"
    return out


def _noise_offset_line(geo_all: dict | None) -> str:
    """The line stated next to the noise-variant readings: how many Kat_1 tight masks miss part of the element."""
    geo = (geo_all or {}).get("noise")
    if not geo or "n_some_true_box_outside_kept_region" not in geo:
        return ""
    zero = (geo_all or {}).get("zero")
    clean = bool(zero) and zero.get("n_some_true_box_outside_kept_region") == 0 \
        and zero.get("n_true_box_outside_crop") == 0
    return ("- Tight masking with localizer noise: in %d of %d Kat_1 crops part of the element lies outside the region "
            "the mask keeps%s." % (geo["n_some_true_box_outside_kept_region"], geo["n"],
                                   " (none without noise)" if clean else ""))


def _count(n) -> str:
    return "{:,}".format(int(n))


def _partner_text(comp: dict | None) -> str:
    """The limits sentence on the partner elements that stay visible in the swap composites (decision 4 (a))."""
    head = ("- In context swap, the part of the partner's own element whose box lies outside the target's grown box "
            "stays visible next to the target")
    vis = [((comp or {}).get(arm) or {}).get("partner_element_visible") for arm in ARMS]
    if any(not v or not v.get("share_outside_target_dilated_box") for v in vis):
        return head + ", so an element of another class can appear in a composite."
    if all(v == vis[0] for v in vis):
        v, s = vis[0], vis[0]["share_outside_target_dilated_box"]
        return head + (": in %s of %s composites more than a quarter of the box of a partner element of another "
                       "class stays visible (share of the partner's box outside the target's: median %.3f, 90th "
                       "percentile %.3f)." % (_count(v["n_above_threshold_partner_of_another_class"]), _count(v["n"]),
                                              s["median"], s["p90"]))
    return head + ": more than a quarter of the box of a partner element of another class stays visible in %s." % (
        ", ".join("%s of %s %s composites" % (_count(v["n_above_threshold_partner_of_another_class"]), _count(v["n"]),
                                             arm) for v, arm in zip(vis, ARMS)))


def render_md(doc: dict) -> str:
    """A short English summary (no protocol codes, no column ids)."""
    names = {"registered": "registered heads", "tight": REMEDY_TEXT["tight"], "swap": REMEDY_TEXT["swap"]}
    L = ["# Two remedies trained in the simulator (exploratory, post hoc)", "",
         "Two sets of new heads were trained in the simulator with the registered recipe. Tight masking greys out "
         "everything outside the element's box (grown by 2% of the crop width) in every simulator crop and in the real "
         "test crops. Context swap gives every simulator crop the surroundings of another, randomly paired crop of "
         "the same arm and the same split (training or validation), whatever its class; the real test crops stay "
         "unchanged. Every Kat_1 column carries the user "
         "label concrete, so every other answer is a false alarm. Values are means over three training seeds; "
         "brackets are 95% percentile intervals over 10,000 resamples of the 50 columns (a column brings its three "
         "crops), paired with the registered heads of the same arm. This study is post hoc and tests no hypothesis.",
         ""]
    sim = doc["simulator_validation"]
    L += ["## Simulator validation macro-F1", "",
          "| model | registered heads (original crops) | tight masking (masked crops) "
          "| context swap (original crops) |",
          "|---|---|---|---|"]
    for arm in ARMS:
        cells = [_f3(sim["registered"][arm]["macro_f1_seed_mean"])]
        for r in REMEDIES:
            x = sim[r][arm]
            cells.append("%s (at least 0.90: %s)" % (_f3(x["macro_f1_seed_mean"]["value"]),
                                                     "yes" if x["E2_b"]["verdict"] == "holds" else "no"))
        L.append("| %s | %s |" % (arm, " | ".join(cells)))
    L.append("")

    def share_table(variant, title):
        t, d = doc["kat1_not_concrete_share"][variant], doc["paired_differences"][variant]
        out = ["## %s" % title, "", "| model | registered heads | tight masking | context swap |", "|---|---|---|---|"]
        for arm in ARMS:
            out.append("| %s | %s |" % (arm, " | ".join("%s %s" % (_f3(t[m][arm]["share"]), _ci(t[m][arm]["ci95"]))
                                                       for m in ("registered",) + REMEDIES)))
        out += ["", "| model | tight masking minus registered | context swap minus registered |", "|---|---|---|"]
        for arm in ARMS:
            out.append("| %s | %s |" % (arm, " | ".join("%+.3f %s" % (d[r][arm]["difference"], _ci(d[r][arm]["ci95"]))
                                                       for r in REMEDIES)))
        out.append("")
        if variant == "noise":                     # the offset next to every noise-variant reading (D62's practice)
            line = _noise_offset_line(doc.get("tight_mask_geometry_kat1"))
            if line:
                out += [line, ""]
        return out

    L += share_table("noise", "Share of Kat_1 crops not answered concrete (localizer noise)")
    pr = doc["readings"]["primary"]
    L += ["## Readings (localizer noise)", ""]
    for r in REMEDIES:
        for arm in ARMS:
            x = pr["E2_a"][r][arm]
            role = "" if x["role"] == "rule" else ", reported only"
            L.append("- %s lowers the false answers of %s%s (lower than the registered heads, interval below 0): %s "
                     "(%.3f against %.3f, difference %+.3f %s)." % (names[r].capitalize(), arm, role, x["verdict"],
                                                                    x["remedy_share"], x["registered_share"],
                                                                    x["difference"], _ci(x["difference_ci95"])))
    for r in REMEDIES:
        L.append("- %s keeps the simulator validation macro-F1 at 0.90 or more: %s." % (
            names[r].capitalize(), ", ".join("%s %s" % (arm, pr["E2_b"][r][arm]["verdict"]) for arm in ARMS)))
    if "zero" in doc["kat1_not_concrete_share"]:
        L += [""] + share_table("zero", "Sensitivity: no localizer noise")
        se = doc["readings"]["sensitivity"]["zero"]
        for r in REMEDIES:
            L.append("- %s, no localizer noise: %s." % (names[r].capitalize(), ", ".join(
                "%s %s" % (arm, se["E2_a"][r][arm]["verdict"]) for arm in ARMS)))
    L += ["", "## Still to come", "",
          "- The two-floor comparison (macro-F1 of the clutter heads of each remedy against the registered clutter "
          "heads, with the frozen scorer on both floors) waits for the user's labels of the second floor. Its "
          "predictions are already written and hashed; nothing about that floor was computed here.", "",
          "## Limits", "",
          "- Post hoc and exploratory; one floor, one day, one class present. Intervals cover column sampling only, "
          "not training seeds.",
          "- The element box spans the element between 0.20 and 3.20 m above the floor (the crop rule's box). With "
          "localizer noise the box follows the noisy pose, as the robot would, so it can miss part of the element"
          + _offset_text(doc.get("tight_mask_geometry_kat1")) + ".",
          "- The masked crops and the composites were decoded and encoded once more (JPEG quality 90).",
          "- Both remedies keep the whole grown box, so some of the element's own surroundings stays in every crop; "
          "most for the short starter bars, whose box spans the column height. Context swap partners are drawn "
          "across classes, within the training split and within the validation split.",
          _partner_text(doc.get("swap_composites")),
          "- Every context-swap composite has a rectangular seam where the pasted box meets the partner's "
          "surroundings; in the appearance and clutter arms the two parts also differ in colour, brightness and "
          "noise, because every simulator sample draws its own palette, lighting and photometric settings. No test "
          "crop has such a seam.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ run-all
def run_all_steps(gpu_allow=()) -> list[tuple[str, list[str], bool]]:
    """(name, arguments, may use the GPU) of every step of run-all, in order; the features steps get the
    --gpu-allow names."""
    allow = []
    for g in gpu_allow:
        allow += ["--gpu-allow", str(g)]
    steps = []
    for r in REMEDIES:
        for a in ARMS:
            steps.append(("make_%s_%s" % (r, a), ["make", "--remedy", r, "--arm", a], False))
    for v in VARIANTS:
        steps.append(("real_masks_%s" % v, ["real-masks", "--variant", v], False))
    for r in REMEDIES:
        for a in ARMS:
            steps.append(("features_%s_%s" % (r, a), ["features", "--remedy", r, "--arm", a] + allow, True))
    for v in VARIANTS:
        steps.append(("features_real_tight_%s" % v, ["features", "--real-tight", "--variant", v] + allow, True))
    for a in ARMS:
        steps.append(("repro_%s" % a, ["repro", "--arm", a], False))
    for r in REMEDIES:
        for a in ARMS:
            for s in SEEDS:
                steps.append(("train_%s_%s_seed%d" % (r, a, s), ["train", "--remedy", r, "--arm", a, "--seed",
                                                                 str(s)], False))
    for r in REMEDIES:
        steps.append(("predict_%s" % r, ["predict", "--remedy", r], False))
    steps.append(("hash", ["hash"], False))
    steps.append(("analyse", ["analyse"], False))
    return steps


def step_env(gpu: bool, base: dict | None = None) -> dict:
    """The environment of one run-all step: only a features step may see the GPU (CUDA_VISIBLE_DEVICES removed, also
    when run-all itself was started with -1); every other step gets CUDA_VISIBLE_DEVICES=-1."""
    env = dict(os.environ if base is None else base, PYTHONIOENCODING="utf-8", KMP_DUPLICATE_LIB_OK="TRUE")
    if gpu:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    return env


def _stamp(path: str, line: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_all(confirm: str, steps=None, stamps: str | None = None, logs: str | None = None, gpu_allow=(),
            preds_sha: str | None = None) -> int:
    """Every step in order, each as its own process; refuses unless `confirm` is this file's sha256. As soon as the
    step 'hash' exits 0, the sha256 of remedies/preds.sha256 is stamped, before the next step starts (decision 10).
    gpu_allow: the --gpu-allow names of the features steps (an Ollama name refuses at once). steps, stamps, logs and
    preds_sha are for tests only."""
    own = sha256_file(SCRIPT)
    c = str(confirm).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", c) or c != own:
        print("refused: --confirm-sha256 does not equal the sha256 of %s; nothing was run" % rel(SCRIPT))
        return 2
    gpu_allow = [str(g) for g in gpu_allow]
    try:
        refuse_ollama_allow(gpu_allow)
    except SystemExit as e:
        print(e)
        return 2
    try:
        frozen = preflight()
    except SystemExit as e:
        print(e)
        return 3
    stamps = stamps or STAMPS
    logs = logs or os.path.join(REM, "logs")
    preds_sha = preds_sha or preds_sha_path()
    _stamp(stamps, "# remedies run-all, started %s" % _now())
    _stamp(stamps, "%s *%s" % (own, rel(SCRIPT)))
    for path, sha in sorted(frozen.items()):
        _stamp(stamps, "%s *%s" % (sha, path))
    _stamp(stamps, "gpu-allow %s" % json.dumps(gpu_allow))
    _stamp(stamps, "begin %s" % _now())
    os.makedirs(logs, exist_ok=True)
    for name, args, gpu in (run_all_steps(gpu_allow) if steps is None else steps):
        with open(os.path.join(logs, name + ".log"), "ab") as lf:
            lf.write(("=== %s %s\n" % (name, _now())).encode("utf-8"))
            lf.flush()
            rc = subprocess.call([sys.executable, "-B", SCRIPT] + args + ["--expect-sha256", own], cwd=ROOT,
                                 env=step_env(gpu), stdout=lf, stderr=subprocess.STDOUT)
        _stamp(stamps, "%s exit=%d %s" % (name, rc, _now()))
        if rc != 0:
            _stamp(stamps, "STOP %s failed (see %s)" % (name, rel(os.path.join(logs, name + ".log"))))
            return rc
        if name == "hash":                         # the prediction hash file, stamped before any analysis
            if not os.path.isfile(preds_sha):
                _stamp(stamps, "STOP hash exited 0 but %s is missing" % rel(preds_sha))
                return 3
            _stamp(stamps, "%s *%s" % (sha256_file(preds_sha), rel(preds_sha)))
    _stamp(stamps, "end %s" % _now())
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--expect-sha256", default=None, help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", parents=[common])
    m.add_argument("--remedy", required=True, choices=REMEDIES)
    m.add_argument("--arm", required=True, choices=ARMS)
    m.add_argument("--workers", type=int, default=8)
    m.add_argument("--limit", type=int, default=None, help="preview: the first N samples per class (needs --out-root)")
    m.add_argument("--out-root", default=None, help="preview folder (with --limit only)")
    rm = sub.add_parser("real-masks", parents=[common])
    rm.add_argument("--variant", required=True, choices=VARIANTS)
    rm.add_argument("--workers", type=int, default=8)
    f = sub.add_parser("features", parents=[common])
    f.add_argument("--remedy", choices=REMEDIES)
    f.add_argument("--arm", choices=ARMS)
    f.add_argument("--real-tight", action="store_true")
    f.add_argument("--variant", choices=VARIANTS)
    f.add_argument("--device", default=None, help="default: the device of the original feature set")
    f.add_argument("--batch-size", type=int, default=64)
    f.add_argument("--num-workers", type=int, default=8)
    f.add_argument("--gpu-allow", action="append", default=[],
                   help="a desktop process file name the GPU check may allow (recorded); an Ollama name is refused")
    rp = sub.add_parser("repro", parents=[common])
    rp.add_argument("--arm", required=True, choices=ARMS)
    t = sub.add_parser("train", parents=[common])
    t.add_argument("--remedy", required=True, choices=REMEDIES)
    t.add_argument("--arm", required=True, choices=ARMS)
    t.add_argument("--seed", required=True, type=int, choices=SEEDS)
    pr = sub.add_parser("predict", parents=[common])
    pr.add_argument("--remedy", required=True, choices=REMEDIES)
    sub.add_parser("hash", parents=[common])
    sub.add_parser("analyse", parents=[common])
    pe = sub.add_parser("env-probe", parents=[common], help=argparse.SUPPRESS)
    pe.add_argument("--fail", action="store_true")
    r = sub.add_parser("run-all")
    r.add_argument("--confirm-sha256", required=True)
    r.add_argument("--gpu-allow", action="append", default=[], help="passed to every features step")
    a = ap.parse_args(argv)
    received = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")      # as the parent gave it (env-probe reports it)
    if a.cmd != "features":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"     # CPU only (protocol rule 7); before torch can start
    if a.cmd == "run-all":
        return run_all(a.confirm_sha256, gpu_allow=a.gpu_allow)
    if a.expect_sha256 is not None and a.expect_sha256.strip().lower() != sha256_file(SCRIPT):
        print("refused: %s changed during the run (sha256 differs from --expect-sha256)" % rel(SCRIPT))
        return 2
    guarded = a.cmd in ("real-masks", "predict", "analyse") or (a.cmd == "features" and a.real_tight)
    if guarded and a.expect_sha256 is None:
        print("refused: %s touches real crops or real-crop predictions and runs only with --expect-sha256 (run-all "
              "passes it); nothing was read" % a.cmd)
        return 2
    if a.cmd == "make":
        make_sim(a.remedy, a.arm, workers=a.workers, limit=a.limit, out_root=a.out_root)
    elif a.cmd == "real-masks":
        make_real_tight(a.variant, workers=a.workers)
    elif a.cmd == "features":
        refuse_ollama_allow(a.gpu_allow)
        if a.real_tight:
            if a.remedy or a.arm or not a.variant:
                raise SystemExit("refused: --real-tight needs --variant (and no --remedy or --arm)")
            run_features("real_tight", a.variant, a.device, a.batch_size, a.num_workers, gpu_allow=a.gpu_allow)
        else:
            if not (a.remedy and a.arm) or a.variant:
                raise SystemExit("refused: features needs --remedy and --arm, or --real-tight --variant")
            run_features(a.remedy, a.arm, a.device, a.batch_size, a.num_workers, gpu_allow=a.gpu_allow)
    elif a.cmd == "repro":
        ensure_repro(a.arm)
    elif a.cmd == "train":
        train_one(a.remedy, a.arm, a.seed)
    elif a.cmd == "predict":
        run_predict(a.remedy)
    elif a.cmd == "hash":
        run_hash()
    elif a.cmd == "analyse":
        analyse()
    elif a.cmd == "env-probe":                          # test helper: reads and writes nothing
        print("CUDA_VISIBLE_DEVICES=%s" % received)
        return 4 if a.fail else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
