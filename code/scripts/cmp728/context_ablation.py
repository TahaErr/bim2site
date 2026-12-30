"""context_ablation.py -- CMP 728: the context-masking mechanism experiment (protocol Section 26).

EXPLORATORY, POST HOC (Section 26): an inference-only mechanism analysis of the heads' false starter_bars answers on
Kat_1. It never tests H1 or H2 and changes no registered result. Nothing is retrained: the frozen DINOv2 extractor
(features.py) and the frozen heads (train_head.py, models frozen in freeze/step3_models.sha256) are only imported.

Question and design (Section 26)
  Every crop is shown to the frozen pipeline in three registered ways:
    orig       the crop unchanged (the frozen predictions are used as they are);
    elem_only  every pixel outside the element's box, dilated by 2 % of the crop width on each side, is filled;
    ctx_only   every pixel inside the element's box is filled.
  Fill 'grey' (128, the simulator's outside-frame value) is registered; fill 'blur' (Gaussian, sigma 16 px at
  576x768) is the secondary fill. The four masked modes are elem_only_grey, ctx_only_grey, elem_only_blur and
  ctx_only_blur. A fifth mode, reencode_only (decoded and encoded again, nothing filled), is a descriptive control of
  the encoding step that every masked crop goes through (decision 19); it is not a rule.
  Sets:
    real  the Kat_1 rows of work/out/cmp728/real/crops_manifest.csv of one variant: noise (primary) or zero
          (sensitivity), 150 crops of 50 columns, every column labelled concrete by the user. No Kat_2 value is
          used: rows are selected by the manifest's floor; the frozen readers (score.py's, and read_pred_rows here)
          parse whole files (the manifest, the frozen prediction CSVs) and discard their Kat_2 rows; the
          reproduction check loads the original feature files (features/real_<variant>.npz, both floors) whole and
          compares Kat_1 rows only.
    sim   the validation split (split == val) of one simulator arm: 3,000 crops, 1,000 per class. Each arm's crops
          are predicted by that arm's heads only.

Subcommands (python -B scripts/cmp728/context_ablation.py <cmd> ...)
  preflight                                   re-hashes every frozen input and prints their number; writes nothing
  boxes    --set real --variant noise|zero    geometry only, never reads a pixel
  boxes    --set sim --arm plain|appearance|clutter
  coverage --arm A [--limit N] [--workers K]  simulator diagnostic (label maps re-rendered, geometry only)
  masks    --set real --variant V | --set sim --arm A
  features --set real --variant V | --set sim --arm A [--device D] [--batch-size B] [--num-workers K]
  predict  --set real --variant V | --set sim --arm A
  analyse
  run-all  --confirm-sha256 HEX               every step above in order; refuses unless HEX is this file's sha256
  Guard (decision 21): masks, features and predict with --set real, and analyse, refuse (exit 2, before anything is
  read) unless --expect-sha256 is given and equals this file's sha256 (run-all passes it to every step), so real
  crops are masked, predicted and analysed by the frozen code only. A given --expect-sha256 that differs from this
  file's sha256 refuses every subcommand.
  Every subcommand except features hides the GPU (CUDA_VISIBLE_DEVICES=-1) before torch can start. features may use
  the GPU (by default the device the original features were computed on, and it refuses rather than falling back to
  another device); run-all starts each step as its own process and lets only the features steps see the GPU (it
  removes CUDA_VISIBLE_DEVICES for them, also when run-all itself was started with CUDA_VISIBLE_DEVICES=-1).

Element box (decisions; Section 26 fixes the box as croprule's item box of the P0 rule, mapped into crop pixels)
  1. Real crops. The crop's view is its views.json row (manifest view_item = views.json 'item', as real_frames.py
     reads it). real_frames.project(row, noise_dx, noise_dy, noise_dpsi_deg) is the very function that cut the crop:
     croprule.project_view from the frame's R0 pose (full-precision x, y, heading of the stored row; R0 pitch and
     roll), the floor's map camera (croprule.load_camera) and the sheet_k13 element (croprule.load_elements), plus the
     crop's own pose offsets, so a noise crop uses its noisy pose. The recomputed window must equal the manifest's
     x0, y0, x1, y1 exactly, or the step refuses. The box is croprule.natural_window(L, R)['box'] of the silhouette
     edges rounded to 2 decimals, exactly the edges the window was computed from (real_frames.window_of_edges).
 1b. Offset of the box in the noise variant (a diagnostic, reported next to every noise reading; the mask keeps the
     noisy pose of decision 1, as Section 26 registers). The element's true box is its zero-noise box:
     croprule.natural_window(L0, R0, width, height)['box'] of the edges of real_frames.project(view, 0, 0, 0) rounded
     to 2 decimals, mapped into the noise crop's own window with frame_to_crop. 'boxes --set real --variant noise'
     checks that it equals the box of the zero-variant crop of the same column and tour (the same view) and writes
     the columns true_box_crop, true_outside_box_share and true_outside_dil_share: the share of the true box's
     pixels (cover rule, clipped to the crop) outside the pixels of the box used for the mask, and outside the
     dilated box; empty when the true box has no pixel in the crop. Under elem_only that share of the true box is
     filled, under ctx_only it stays visible. The zero variant is cut from the zero-noise pose, so its box is the
     true box and it has no offset ('boxes --set real --variant zero' checks this as well).
  2. Simulator crops: projection (the other method Section 26 allows, the bounding box of a mask, was not chosen).
     The box is the same item box, from the sample's own camera in sim/poses.csv (x, y, psi, cam_h, pitch_deg,
     roll_deg; floats written with repr, so exact) and the target's sheet_k13 footprint, through
     croprule.silhouette_points with the virtual camera croprule.Camera(), exactly as sim_render.crop_window computes
     the window (no edge rounding there). The recomputed window must equal poses.csv's x0..y1 and
     sim_render.crop_window(target_key, camera), or the step refuses. Reasons: the rule is then identical for real and
     simulator crops, so the simulator controls (C1, C2) test the masking as it is applied to the real crops; a mask
     box does not exist for real crops, and it is undefined when clutter hides the whole target.
     Known properties, measured by 'boxes' and 'coverage' and reported: the box bounds the element's two silhouette
     edges (croprule's item box: the two footprint corners with the extreme bearings, sampled between z 0.20 and
     3.20 m), not the whole element. Its near corner can reach above or below it (in the simulator's validation
     crops a median of 6 px above and 5 px below, p90 18 and 17 px, at most 49 and 61 px, in pixel rows inside the
     crop; 'boxes --set sim' records the distribution as near_corner_rows_px, with the exact number of crops whose
     whole footprint leaves the rows of the dilated box: 1,033 of 3,000). Visible target pixels below 0.20 m (the
     foot of every element, a large share of short starter bars) and above 3.20 m (bars protruding above concrete
     without a slab) lie outside the box, and formwork parts outside the footprint (soldiers, clamps) stay with the
     surroundings: ctx_only leaves them visible, and elem_only fills them unless they lie within the dilation.
  3. Mapping: crop = frame window resized isotropically to 576x768 (croprule.cut; the renderer samples output pixel
     (i, j) at window point x0 + (j + 0.5) (x1 - x0) / 576). In corner-origin continuous pixel coordinates (pixel
     centres at +0.5, CONTRACTS 'Frames') a frame point u maps to (u - x0) * 576 / (x1 - x0), v likewise.
  4. Raster (cover rule): a pixel belongs to a rectangle when its area overlaps it, i.e. columns
     [floor(x0), ceil(x1)) and rows [floor(y0), ceil(y1)), clipped to the crop. Used for the box and the dilated box.
  5. Dilation: 0.02 x the crop width (11.52 px at 576) added on all four sides before rasterising.
Masks and encoding
  6. elem_only fills every pixel outside the dilated rectangle; ctx_only fills every pixel inside the undilated one;
     reencode_only fills nothing (its manifest 'box' is empty).
  7. grey: 128 in all three channels. blur: cv2.GaussianBlur of the whole decoded crop, sigma 16 * (width / 576) in
     both directions, kernel size derived by OpenCV from sigma (97 px at sigma 16), border BORDER_REFLECT_101; the
     filled pixels take the blurred values (so blur keeps the low frequencies of what it covers, by design).
  8. The original bytes are read once, their sha256 must equal the manifest's, they are decoded with cv2.imdecode
     (BGR) and must be 576x768. Output: croprule.encode_jpeg(q=90), the encoder of the original crops, for every set
     and mode (the appearance and clutter originals carry their own U{60..95} quality; masked crops are q90 as
     Section 26 states). Every masked crop is therefore also re-encoded once; reencode_only measures that step alone
     (decision 19).
Features and predictions (every mode: the four masked modes and reencode_only)
  9. features.build_set on each mode of the masked manifest (ids col 'id', path col 'path', filter mode=<mode>),
     precision and device of the original feature set (cuda unless --device says otherwise), its own cache under
     work/out/cmp728/features/ctx_ablation/cache/ (the shared cache is never written). The extractor settings must
     equal the heads' training extractor (train_head.extractor_of).
 10. train_head.load_head / predict_proba / predictions_csv (imported, not copied). Each model's .pt must equal its
     .json record and freeze/step3_models.sha256. Built-in check before any masked prediction: the ORIGINAL features
     (features/real_<variant>.npz Kat_1 rows; features/sim_<arm>.npz val rows) must reproduce the frozen prediction
     CSVs (preds/<variant>/<arm>_seed<k>.csv; preds_sim/<arm>_seed<k>__on_<arm>.csv) exactly in pred and within
     1e-6 in every probability, or the step refuses. Rows of the frozen files that are not Kat_1 rows are skipped by
     id and never compared.
Analysis (registered outcomes of Section 26, in the order given there)
 11. Kat_1 columns and crops come from score.py's own readers (manifest, tours_score.json, the user's labels, scored =
     captured), as the scorer and final_kat1_summary.py build them: 50 columns sorted by (floor, column_id), 150
     crops per variant, every label concrete (else the step refuses).
 12. A run's share = its crops answered starter_bars / its scored crops (exact). A model's value is the mean of its
     three seeds' shares (exact fractions). Draws: score.bootstrap_column_draws(50, B=10000, seed 0); a drawn column
     brings all its crops; a run's draw value is (sum of the drawn columns' starter_bars answers) / (their crops); a
     model's draw value is the mean over its seeds. The same draws serve every mode, arm and variant, so differences
     are paired. 95% interval: score.percentile_interval; a draw difference within score.SNAP (1e-12) of 0 is 0.
 13. M1 (per arm): holds iff the elem_only share is below the orig share (exact) and the upper end of the 95%
     interval of the paired difference elem_only - orig is below 0. Evaluated for plain and clutter; appearance is
     reported. If C1 fails for the arm, M1 is 'not interpretable' for it (the numbers are still reported).
 14. M2: holds iff the ctx_only share is above 1/2 (exact) for all three arms.
 15. C1 (per arm): the seed-mean recall of the simulator concrete val crops under elem_only must be >= 9/10.
 16. C2 (per arm): the seed-mean share of starter_bars answers on the simulator concrete and formwork val crops under
     ctx_only, pooled and per class, reported.
 17. Primary: noise variant, grey fill. Sensitivity readings (same rules, labelled sensitivity): zero variant and
     blur fill (C1 of the same fill decides interpretability). The orig real counts must equal
     analysis/final_kat1_summary.json (registered sets), or the step refuses.
 18. Before any prediction is read, check_preds_index verifies the prediction folder of every set: every file that
     index.json lists has its recorded sha256; the *_seed*.csv files of every mode folder are exactly the index's
     files of that folder, one per expected model; the index's masked manifest sha256 is the current masked
     manifest's; repro_check.json covers 150 (real) / 3,000 (sim) rows and 9 / 3 models, each with no pred mismatch
     and no probability difference above 1e-6. Otherwise the step refuses.
 19. Control (descriptive, not a rule): per arm, variant and fill, the paired difference reencode_only - orig of the
     starter_bars share (the same draws) is reported next to M1; on the simulator, the concrete recall and the
     starter_bars share of the concrete and formwork crops under reencode_only are reported next to C1 and C2.
 20. Geometry carried into the analysis: the boxes and coverage summaries that this very file wrote (their
     script_sha256 equals this file's); older ones are listed as ignored, not used. The noise variant's box offset
     (decision 1b) is carried as geometry.true_box_offset.
Run-all and the guard
 21. run-all runs every step as its own process with --expect-sha256; a failing coverage step (a diagnostic, which
     analyse uses only when its summary is present and was written by this file, decision 20) is stamped and
     skipped, and any other failing step stops the run. The CLI guard is described under Subcommands.
Outputs (no file of another step or script is ever written)
  work/out/cmp728/ctx_ablation/boxes/<set>_<key>.csv/.json         boxes (rewritten freely: geometry only)
  work/out/cmp728/ctx_ablation/boxes/sim_<arm>_coverage.csv/.json  coverage diagnostic (rewritten freely)
  work/out/cmp728/ctx_ablation/masked/<set>_<key>/<mode>/<id>.jpg, manifest.csv, manifest.json (every mode)
  work/out/cmp728/features/ctx_ablation/ctx_<set>_<key>_<mode>.npz/.json (features.py), cache/
  work/out/cmp728/ctx_ablation/preds/<set>_<key>/<mode>/<arm>_seed<k>.csv, index.json, repro_check.json
  work/out/cmp728/analysis/context_ablation.json/.md
  work/out/cmp728/logs/ctx_ablation.stamps (run-all), work/out/cmp728/ctx_ablation/logs/<step>.log (run-all)
  work/out/cmp728/ctx_ablation/numba_cache/ (sim_render's kernels; the shared dev cache is never written)
  Every output except boxes, coverage, logs and stamps is written once: an existing file with identical bytes is
  kept, an existing file with other bytes is refused (SystemExit), so a rerun is idempotent and a registered output
  is never replaced. No file this script writes carries a time stamp (the stamps and logs of run-all do, and so does
  the .json sidecar that features.py writes next to each features file). The write-once intermediate files
  (masked crops and manifests, features, predictions, their index and reproduction record) carry input hashes but
  not this script's sha256, so a rerun after a code change that leaves them byte-identical reuses them; the script's
  sha256 is recorded by run-all in the stamps, and in the boxes, coverage and analysis files.
Privacy: nobody views a real crop, masked or not; the code never prints pixel values, only counts and geometry.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
P = os.path.join(ROOT, "work", "out", "cmp728")
OUT = os.path.join(P, "ctx_ablation")
# sim_render compiles its numba kernels into this experiment's own folder (sim_render only sets a default)
os.environ["NUMBA_CACHE_DIR"] = os.path.join(OUT, "numba_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

if HERE not in sys.path:
    sys.path.insert(0, HERE)
import croprule  # noqa: E402

SCRIPT = os.path.abspath(__file__)
FEAT_OUT = os.path.join(P, "features", "ctx_ablation")
ANALYSIS_JSON = os.path.join(P, "analysis", "context_ablation.json")
ANALYSIS_MD = os.path.join(P, "analysis", "context_ablation.md")
STAMPS = os.path.join(P, "logs", "ctx_ablation.stamps")
MANIFEST = os.path.join(P, "real", "crops_manifest.csv")
TOURS = os.path.join(P, "real", "tours_score.json")
TOURS_SHA256 = "34ef45d3d1556d01305d3c598e642ab090fb20aecc4504c33e11ab1c5c19aabe"      # protocol D27
USER_LABELS = os.path.join(P, "labels", "user_kat1", "user_labels_pass1.json")
FINAL_SUMMARY = os.path.join(P, "analysis", "final_kat1_summary.json")
SIM = os.path.join(P, "sim")
FREEZE = os.path.join(P, "freeze")

CLASSES = ("starter_bars", "formwork", "concrete")
ARMS = ("plain", "appearance", "clutter")
SEEDS = (0, 1, 2)
VARIANTS = ("noise", "zero")
SETS = ("real", "sim")
REAL_FLOOR, REAL_FLOOR_CODE = "Kat_1", "1d"
N_REAL_CROPS, N_REAL_COLUMNS = 150, 50
N_SIM_VAL, N_SIM_VAL_PER_CLASS = 3000, 1000
OUT_WH = tuple(int(v) for v in croprule.OUT_WH)                 # (576, 768) = (width, height)
GREY = 128
DILATE_FRAC = 0.02
BLUR_SIGMA_REF, BLUR_REF_W = 16.0, 576
JPEG_Q = 90
FILLS = ("grey", "blur")
REGIONS = ("elem_only", "ctx_only")
MODES = ("elem_only_grey", "ctx_only_grey", "elem_only_blur", "ctx_only_blur")
MODE_PARTS = {m: tuple(m.rsplit("_", 1)) for m in MODES}           # mode -> (region, fill)
CONTROL_MODE = "reencode_only"                                     # decoded and encoded again, nothing filled
ALL_MODES = MODES + (CONTROL_MODE,)                                # the modes the masks, features, predict steps write
REPRO_TOL = 1e-6
M1_ARMS = ("plain", "clutter")
C1_MIN = Fraction(9, 10)
M2_MIN = Fraction(1, 2)
Z_LO, Z_HI = float(croprule.Z_LEVELS[0]), float(croprule.Z_LEVELS[-1])
CAM_KEYS = ("x", "y", "psi", "cam_h", "pitch_deg", "roll_deg")
SHARED_CODE = tuple("scripts/cmp728/%s" % m for m in ("croprule.py", "real_frames.py", "site_geom.py", "sim_render.py",
                                                       "sim_dataset.py", "features.py", "train_head.py", "score.py"))
FREEZE_FILES = {"code": "step1_code.sha256", "sim": "step2_sim.sha256", "features": "step2b_features.sha256",
                "models": "step3_models.sha256", "real": "step4_real.sha256", "preds": "step5_preds.sha256",
                "labels": "user_labels_kat1.sha256"}
BOX_COMMON = ["id", "set", "variant_or_arm", "window", "scale", "box_frame", "box_crop", "box_px", "dil_px",
              "box_area_share", "dil_area_share", "orig_path", "orig_sha256"]
BOX_EXTRA = {"real": ["floor", "tour", "column_id", "view_item", "frame", "noise_dx", "noise_dy", "noise_dpsi_deg"],
             "sim": ["label", "target_key", "index"]}
TRUE_BOX_COLUMNS = ["true_box_crop", "true_outside_box_share", "true_outside_dil_share"]    # noise variant only
GUARDED_REAL_CMDS = ("masks", "features", "predict")              # with --set real, and analyse: --expect-sha256
DIAGNOSTIC_STEPS = ("coverage",)                                   # run-all stamps and skips such a failing step
MASKED_COLUMNS = ["id", "set", "variant_or_arm", "mode", "path", "sha256", "box", "orig_path", "orig_sha256"]
COVERAGE_COLUMNS = ["id", "label", "target_key", "n_target_px", "in_box_px", "in_dil_px", "out_below_px",
                    "out_side_px", "out_above_px", "mask_bbox"]
VIS_FIELDS = ("solo_px", "vis_px", "vis_frac", "occluded_by", "clutter_tries", "static_vis_frac")


# ------------------------------------------------------------------------------------------------ small helpers
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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


def _fmt(v) -> str:
    return repr(float(v)) if isinstance(v, (float, np.floating)) else str(v)


def _nums(values, fmt=repr) -> str:
    return " ".join(fmt(v) for v in values)


def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(v) for v in text.split())


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(v) for v in text.split())


def _stats(x) -> dict | None:
    x = np.asarray(x, float)
    if x.size == 0:
        return None
    return {"n": int(x.size), "min": float(x.min()), "p10": float(np.percentile(x, 10)),
            "median": float(np.median(x)), "mean": float(x.mean()), "p90": float(np.percentile(x, 90)),
            "max": float(x.max())}


def _frac(fr: Fraction) -> dict:
    return {"value": float(fr), "exact": "%d/%d" % (fr.numerator, fr.denominator)}


def _tag(set_name: str, key: str) -> str:
    if set_name == "real" and key in VARIANTS or set_name == "sim" and key in ARMS:
        return "%s_%s" % (set_name, key)
    raise SystemExit("refused: set %r needs %s, got %r" % (set_name, "a variant" if set_name == "real" else "an arm",
                                                           key))


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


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


def check_shared_code() -> dict[str, str]:
    """The course modules this file imports must be their step-1 frozen versions."""
    return check_frozen("code", SHARED_CODE)


def check_file_sha(path: str, sha: str, what: str) -> None:
    if not os.path.isfile(path) or sha256_file(path) != sha:
        raise SystemExit("refused: %s (%s) is missing or differs from its recorded sha256" % (rel(path), what))


def preds_sim_path(arm: str, seed: int) -> str:
    return os.path.join(P, "preds_sim", "%s_seed%d__on_%s.csv" % (arm, seed, arm))


def check_preds_sim(arm: str) -> dict[str, str]:
    """The frozen simulator prediction CSVs of an arm against preds_sim/matrix.json (itself in step5)."""
    check_frozen("preds", ["work/out/cmp728/preds_sim/matrix.json"])
    with open(os.path.join(P, "preds_sim", "matrix.json"), encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    out = {}
    for seed in SEEDS:
        path = preds_sim_path(arm, seed)
        cell = [c for c in cells if c["train_arm"] == arm and c["test_arm"] == arm and int(c["seed"]) == seed]
        if len(cell) != 1 or cell[0]["csv"] != rel(path):
            raise SystemExit("refused: preds_sim/matrix.json has no single cell for %s seed %d" % (arm, seed))
        check_file_sha(path, cell[0]["csv_sha256"], "frozen simulator predictions")
        out[rel(path)] = cell[0]["csv_sha256"]
    return out


def preflight() -> dict[str, str]:
    """Every frozen input of the experiment (run-all checks them all before its first step)."""
    out = {}
    out.update(check_shared_code())
    out.update(check_frozen("sim", ["work/out/cmp728/sim/poses.csv"] +
                            ["work/out/cmp728/sim/%s/manifest.csv" % a for a in ARMS]))
    out.update(check_frozen("features"))
    out.update(check_frozen("models"))
    out.update(check_frozen("real", ["work/out/cmp728/real/crops_manifest.csv"]))
    out.update(check_frozen("preds", ["work/out/cmp728/preds/%s/%s_seed%d.csv" % (v, a, s)
                                      for v in VARIANTS for a in ARMS for s in SEEDS]))
    for arm in ARMS:
        out.update(check_preds_sim(arm))
    out.update(check_frozen("labels", ["work/out/cmp728/labels/user_kat1/user_labels_pass1.json"]))
    check_file_sha(TOURS, TOURS_SHA256, "tours_score.json, protocol D27")
    out[rel(TOURS)] = TOURS_SHA256
    if not os.path.isfile(FINAL_SUMMARY):
        raise SystemExit("refused: %s is missing (the orig cross-check needs it)" % rel(FINAL_SUMMARY))
    out[rel(FINAL_SUMMARY)] = sha256_file(FINAL_SUMMARY)
    return out


# ------------------------------------------------------------------------------------------------ box geometry
def frame_to_crop(box, window, out_wh=OUT_WH) -> list[float]:
    """A frame rectangle (x0, y0, x1, y1, corner-origin continuous pixels) in crop pixels (decision 3)."""
    x0, y0, x1, y1 = (float(v) for v in window)
    sx, sy = out_wh[0] / (x1 - x0), out_wh[1] / (y1 - y0)
    if abs(sx - sy) > 1e-9 * sx:
        raise ValueError("window %s is not %d:%d" % (list(window), out_wh[0], out_wh[1]))
    return [(float(box[0]) - x0) * sx, (float(box[1]) - y0) * sy, (float(box[2]) - x0) * sx,
            (float(box[3]) - y0) * sy]


def crop_to_frame(cbox, window, out_wh=OUT_WH) -> list[float]:
    """Inverse of frame_to_crop."""
    x0, y0, x1, y1 = (float(v) for v in window)
    sx, sy = out_wh[0] / (x1 - x0), out_wh[1] / (y1 - y0)
    return [float(cbox[0]) / sx + x0, float(cbox[1]) / sy + y0, float(cbox[2]) / sx + x0, float(cbox[3]) / sy + y0]


def dilate(cbox, out_wh=OUT_WH, frac=DILATE_FRAC) -> list[float]:
    """The box grown by frac x the crop width on all four sides (decision 5)."""
    d = frac * out_wh[0]
    return [cbox[0] - d, cbox[1] - d, cbox[2] + d, cbox[3] + d]


def raster(cbox, out_wh=OUT_WH) -> tuple[int, int, int, int]:
    """Pixel rectangle [x0, x1) x [y0, y1) of the pixels whose area overlaps cbox, clipped to the crop (decision 4);
    (0, 0, 0, 0) when nothing overlaps."""
    W, H = out_wh
    x0, y0 = max(int(math.floor(cbox[0])), 0), max(int(math.floor(cbox[1])), 0)
    x1, y1 = min(int(math.ceil(cbox[2])), W), min(int(math.ceil(cbox[3])), H)
    if x1 <= x0 or y1 <= y0:
        return (0, 0, 0, 0)
    return (x0, y0, x1, y1)


def _area(r) -> int:
    return max(r[2] - r[0], 0) * max(r[3] - r[1], 0)


def _intersect(a, b) -> tuple[int, int, int, int]:
    """The intersection of two pixel rectangles [x0, x1) x [y0, y1); (0, 0, 0, 0) when it is empty."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else (0, 0, 0, 0)


def box_record(rid: str, set_name: str, key: str, window, box_frame, orig_path: str, orig_sha256: str,
               out_wh=OUT_WH) -> dict:
    """One boxes-file row (strings): window, scale, frame box, crop box, the two pixel rectangles, area shares."""
    window = [int(v) for v in window]
    if (window[2] - window[0]) * out_wh[1] != (window[3] - window[1]) * out_wh[0]:
        raise SystemExit("refused: window %s of %s is not %d:%d" % (window, rid, out_wh[0], out_wh[1]))
    cbox = frame_to_crop(box_frame, window, out_wh)
    bpx, dpx = raster(cbox, out_wh), raster(dilate(cbox, out_wh), out_wh)
    n = float(out_wh[0] * out_wh[1])
    return {"id": rid, "set": set_name, "variant_or_arm": key, "window": _nums(window, str),
            "scale": repr(out_wh[0] / float(window[2] - window[0])), "box_frame": _nums(box_frame),
            "box_crop": _nums(cbox), "box_px": _nums(bpx, str), "dil_px": _nums(dpx, str),
            "box_area_share": repr(_area(bpx) / n), "dil_area_share": repr(_area(dpx) / n),
            "orig_path": orig_path, "orig_sha256": orig_sha256}


def _real_frames():
    import real_frames as RF                       # imports croprule and site_geom; reads nothing at import
    return RF


def real_rows(variant: str, manifest: str = MANIFEST) -> list[dict]:
    """The Kat_1 rows of one variant of the real manifest, in manifest order (exactly 150, else SystemExit)."""
    if variant not in VARIANTS:
        raise SystemExit("refused: variant must be one of %s" % (VARIANTS,))
    rows = [r for r in _read_csv(manifest) if r["variant"] == variant and r["floor"] == REAL_FLOOR]
    if len(rows) != N_REAL_CROPS or len({r["crop_id"] for r in rows}) != N_REAL_CROPS:
        raise SystemExit("refused: %d Kat_1 rows of variant %s, expected %d distinct" % (len(rows), variant,
                                                                                       N_REAL_CROPS))
    return rows


def real_box(row: dict, RF=None, cam=None) -> dict:
    """The box record of one real manifest row (decision 1). Geometry only: no pixel is read."""
    RF = RF or _real_frames()
    cam = cam or croprule.load_camera(REAL_FLOOR_CODE)
    if row["floor"] != REAL_FLOOR:
        raise SystemExit("refused: %s is not a Kat_1 row" % row["crop_id"])
    v = RF.view_by_item(row["view_item"])
    if v["floor"] != REAL_FLOOR_CODE or row["column_id"] != "%s_%s" % (v["floor"], v["key"]) \
            or row["frame"] != v["frame"]:
        raise SystemExit("refused: %s does not match its views.json row %s" % (row["crop_id"], row["view_item"]))
    dx, dy, dpsi = (float(row[k]) for k in ("noise_dx", "noise_dy", "noise_dpsi_deg"))
    if row["variant"] == "zero" and (dx, dy, dpsi) != (0.0, 0.0, 0.0):
        raise SystemExit("refused: zero-variant row %s carries pose noise" % row["crop_id"])
    L, R, win = RF.project(v, dx, dy, dpsi)
    man_win = [int(row[k]) for k in ("x0", "y0", "x1", "y1")]
    if [int(x) for x in win] != man_win:
        raise SystemExit("refused: the recomputed window of %s is %s, the manifest says %s"
                         % (row["crop_id"], [int(x) for x in win], man_win))
    Lr = np.round(np.asarray(L, float), RF.EDGE_DECIMALS)
    Rr = np.round(np.asarray(R, float), RF.EDGE_DECIMALS)
    nw = croprule.natural_window(Lr, Rr, cam.width, cam.height)
    if [int(x) for x in croprule.fixed_window(nw, croprule.ASPECT, cam.width, cam.height)] != man_win:
        raise SystemExit("refused: the window of the rounded edges of %s differs from the manifest" % row["crop_id"])
    rec = box_record(row["crop_id"], "real", row["variant"], man_win, [float(x) for x in nw["box"]],
                     row["crop_path"], row["sha256"])
    rec.update({k: row[k] for k in BOX_EXTRA["real"]})
    return rec


def real_true_box(row: dict, RF=None, cam=None) -> list[float]:
    """The element's true (zero-noise) box of a real manifest row in frame pixels (decision 1b):
    croprule.natural_window of the edges of real_frames.project(view, 0, 0, 0) rounded to 2 decimals. Geometry only:
    no pixel is read."""
    RF = RF or _real_frames()
    cam = cam or croprule.load_camera(REAL_FLOOR_CODE)
    v = RF.view_by_item(row["view_item"])
    if v["floor"] != REAL_FLOOR_CODE or row["column_id"] != "%s_%s" % (v["floor"], v["key"]) \
            or row["frame"] != v["frame"]:
        raise SystemExit("refused: %s does not match its views.json row %s" % (row["crop_id"], row["view_item"]))
    L0, R0, _ = RF.project(v, 0.0, 0.0, 0.0)
    nw = croprule.natural_window(np.round(np.asarray(L0, float), RF.EDGE_DECIMALS),
                                 np.round(np.asarray(R0, float), RF.EDGE_DECIMALS), cam.width, cam.height)
    return [float(x) for x in nw["box"]]


def true_box_offset(rec: dict, true_box_frame, out_wh=OUT_WH) -> dict:
    """The true-box columns of a boxes record (decision 1b; strings): the true box mapped into the record's own
    window, and the shares of its pixels (cover rule, clipped to the crop) that lie outside the record's box pixels
    and outside its dilated box pixels ('' when the true box has no pixel in the crop)."""
    tc = frame_to_crop(true_box_frame, _ints(rec["window"]), out_wh)
    tpx = raster(tc, out_wh)
    n = _area(tpx)
    out = {"true_box_crop": _nums(tc), "true_outside_box_share": "", "true_outside_dil_share": ""}
    if n:
        for col, r in (("true_outside_box_share", _ints(rec["box_px"])),
                       ("true_outside_dil_share", _ints(rec["dil_px"]))):
            out[col] = repr((n - _area(_intersect(tpx, r))) / float(n))
    return out


def _true_offset_summary(recs: list[dict]) -> dict:
    """Summary of the true-box columns of the noise variant (decision 1b), with the edge offsets in crop pixels."""
    box = [float(r["true_outside_box_share"]) for r in recs if r["true_outside_box_share"] != ""]
    dil = [float(r["true_outside_dil_share"]) for r in recs if r["true_outside_dil_share"] != ""]
    d = DILATE_FRAC * OUT_WH[0]
    edges = [[abs(a - b) for a, b in zip(_floats(r["true_box_crop"]), _floats(r["box_crop"]))] for r in recs]
    return {"n": len(recs), "n_true_box_outside_crop": len(recs) - len(box),
            "true_outside_box_share": _stats(box), "true_outside_dil_share": _stats(dil),
            "n_some_true_box_outside_box": sum(v > 0 for v in box),
            "n_some_true_box_outside_dilated_box": sum(v > 0 for v in dil),
            "definition": "share of the pixels of the element's zero-noise box (cover rule, clipped to the crop) that "
                          "lie outside the pixels of the box used for the mask, which follows the crop's own noisy "
                          "pose / outside the dilated box",
            "edge_offset_px": {"largest_of_the_four_edges": _stats([max(e) for e in edges]),
                               "largest_horizontal": _stats([max(e[0], e[2]) for e in edges]),
                               "n_any_edge_above_dilation": sum(max(e) > d for e in edges),
                               "n_horizontal_edge_above_dilation": sum(max(e[0], e[2]) > d for e in edges),
                               "dilation_px": d,
                               "definition": "absolute difference between an edge of the true box and the same edge "
                                             "of the used box, in crop pixels, unclipped, inward or outward"}}


def _sim_render():
    import sim_render as S                         # numba kernels compile lazily into NUMBA_CACHE_DIR (set above)
    return S


def _sim_modules():
    S = _sim_render()
    import sim_dataset as D                        # note: sets single-thread env defaults for this process
    return S, D


def sim_val_rows(arm: str) -> list[dict]:
    """The val rows of an arm's manifest joined with their poses.csv rows (keys 'man' and 'pose'), in sample_id order;
    exactly 3,000, 1,000 per class, with equal split and label in both files (else SystemExit)."""
    if arm not in ARMS:
        raise SystemExit("refused: arm must be one of %s" % (ARMS,))
    poses = {r["sample_id"]: r for r in _read_csv(os.path.join(SIM, "poses.csv"))}
    man = [r for r in _read_csv(os.path.join(SIM, arm, "manifest.csv")) if r["split"] == "val"]
    out = []
    for r in man:
        p = poses.get(r["sample_id"])
        if p is None or p["split"] != "val" or p["label"] != r["label"]:
            raise SystemExit("refused: %s: manifest and poses.csv disagree" % r["sample_id"])
        out.append({"man": r, "pose": p})
    counts = Counter(r["man"]["label"] for r in out)
    if len(out) != N_SIM_VAL or any(counts[c] != N_SIM_VAL_PER_CLASS for c in CLASSES) \
            or len({r["man"]["sample_id"] for r in out}) != N_SIM_VAL:
        raise SystemExit("refused: %s val split has %d rows %s, expected %d (%d per class)"
                         % (arm, len(out), dict(counts), N_SIM_VAL, N_SIM_VAL_PER_CLASS))
    out.sort(key=lambda r: r["man"]["sample_id"])
    return out


def sim_camera(pose_row: dict) -> dict:
    return {k: float(pose_row[k]) for k in CAM_KEYS}


def sim_box_frame(pose_row: dict, elements: dict):
    """(window, item box, L, R) of a simulator sample by projection (decision 2)."""
    cam = sim_camera(pose_row)
    e = elements[pose_row["target_key"]]
    R = croprule.cam_matrix(cam["psi"], math.radians(cam["pitch_deg"]), math.radians(cam["roll_deg"]))
    O = np.array([cam["x"], cam["y"], cam["cam_h"]])
    sp = croprule.silhouette_points(e["corners"], e["center"], O, R, croprule.Camera())
    if sp is None:
        raise SystemExit("refused: %s: silhouette behind the camera" % pose_row["sample_id"])
    L, Rr = sp
    win = [int(x) for x in croprule.window_of(L, Rr)]
    return win, [float(x) for x in croprule.natural_window(L, Rr)["box"]], L, Rr


def sim_box(item: dict, arm: str, elements: dict, S=None) -> dict:
    """The box record of one simulator val sample; the window must equal poses.csv and sim_render.crop_window."""
    p, m = item["pose"], item["man"]
    win, box, _, _ = sim_box_frame(p, elements)
    stored = [int(p[k]) for k in ("x0", "y0", "x1", "y1")]
    if win != stored:
        raise SystemExit("refused: %s: recomputed window %s, poses.csv %s" % (p["sample_id"], win, stored))
    if S is not None:
        cw = S.crop_window(p["target_key"], sim_camera(p))
        if cw is None or [int(x) for x in cw] != stored:
            raise SystemExit("refused: %s: sim_render.crop_window gives %s, poses.csv %s" % (p["sample_id"], cw,
                                                                                              stored))
    rec = box_record(m["sample_id"], "sim", arm, stored, box, m["img"], m["sha256"])
    rec.update({"label": m["label"], "target_key": p["target_key"], "index": p["index"]})
    return rec


def sim_prism_rows(pose_row: dict, elements: dict, window, out_wh=OUT_WH):
    """(r0, r1): the pixel rows [r0, r1) (cover rule, clipped to the crop) that the target's whole footprint prism
    (every footprint corner at z Z_LO and Z_HI) spans in a simulator crop, by projection with the virtual camera;
    None when a corner lies behind the camera or the prism misses the crop. The item box bounds the two silhouette
    edges only, so the near corner can reach beyond its rows (decision 2). Geometry only."""
    cam = sim_camera(pose_row)
    R = croprule.cam_matrix(cam["psi"], math.radians(cam["pitch_deg"]), math.radians(cam["roll_deg"]))
    O = np.array([cam["x"], cam["y"], cam["cam_h"]])
    K = np.asarray(elements[pose_row["target_key"]]["corners"], float)
    X = np.vstack([np.column_stack([K, np.full(len(K), z)]) for z in (Z_LO, Z_HI)])
    Xc = (X - O) @ R.T
    if (Xc[:, 2] <= 0.05).any():
        return None
    uv = croprule.Camera().project(Xc)
    r = raster(frame_to_crop([float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()),
                              float(uv[:, 1].max())], window, out_wh), out_wh)
    return (r[1], r[3]) if _area(r) else None


def near_corner_px(box_rec: dict, prism_rows) -> tuple[int, int] | None:
    """(above, below): the pixel rows by which the whole footprint prism (sim_prism_rows) reaches above the box's
    top row and below its bottom row (decision 2); None without prism rows."""
    if prism_rows is None:
        return None
    b = _ints(box_rec["box_px"])
    return b[1] - int(prism_rows[0]), int(prism_rows[1]) - b[3]


def _near_corner_summary(values: list) -> dict:
    """Summary of near_corner_px over a set's simulator boxes. n_beyond_dilation counts the crops whose reach above
    or below is more than the dilation in px; that is not the same as leaving the dilated box's pixel rows, which
    run_boxes counts exactly from the prism rows (n_outside_dilated_box_rows)."""
    ok = [v for v in values if v is not None]
    d = DILATE_FRAC * OUT_WH[0]
    return {"n": len(ok), "n_not_measured": len(values) - len(ok), "above_px": _stats([v[0] for v in ok]),
            "below_px": _stats([v[1] for v in ok]), "n_beyond_dilation": sum(max(v) > d for v in ok),
            "dilation_px": d,
            "definition": "pixel rows (cover rule, inside the crop) by which the target's whole footprint prism "
                          "(z %.2f-%.2f m, every corner) reaches above the box's top row and below its bottom row: "
                          "the near corner, which the item box of the two silhouette edges does not bound; "
                          "n_beyond_dilation: the crops in which one of the two reaches is more than dilation_px"
                          % (Z_LO, Z_HI)}


def boxes_path(set_name: str, key: str) -> str:
    return os.path.join(OUT, "boxes", _tag(set_name, key) + ".csv")


def _box_summary(recs: list[dict]) -> dict:
    top = sum(1 for r in recs if _floats(r["box_crop"])[1] < 0)
    bottom = sum(1 for r in recs if _floats(r["box_crop"])[3] > OUT_WH[1])
    return {"n": len(recs), "box_area_share": _stats([float(r["box_area_share"]) for r in recs]),
            "dil_area_share": _stats([float(r["dil_area_share"]) for r in recs]),
            "box_width_px": _stats([_ints(r["box_px"])[2] - _ints(r["box_px"])[0] for r in recs]),
            "box_height_px": _stats([_ints(r["box_px"])[3] - _ints(r["box_px"])[1] for r in recs]),
            "n_box_above_crop_top": top, "n_box_below_crop_bottom": bottom,
            "note": "a box that ends above the crop bottom leaves the element's foot (below z %.2f m) in the crop, "
                    "outside the box" % Z_LO}


def run_boxes(set_name: str, key: str) -> dict:
    """Compute and write the boxes of one set (rewritten each time: geometry only)."""
    tag = _tag(set_name, key)
    code = check_shared_code()
    extra = {}
    if set_name == "real":
        inputs = check_frozen("real", ["work/out/cmp728/real/crops_manifest.csv"])
        RF = _real_frames()
        cam = croprule.load_camera(REAL_FLOOR_CODE)
        rows = real_rows(key)
        recs = [real_box(r, RF, cam) for r in rows]
        cols = BOX_COMMON + BOX_EXTRA["real"]
        for path in (RF.VIEWS_PATH, os.path.join(ROOT, croprule.POSES[REAL_FLOOR_CODE]),
                     os.path.join(ROOT, croprule.SFM[REAL_FLOOR_CODE]), os.path.join(ROOT, croprule.SHEET)):
            inputs[rel(path)] = sha256_file(path)
        check = {"window_equals_manifest": len(recs)}
        if key == "noise":                       # decision 1b: the true (zero-noise) box in the noisy window
            zero = {(r["column_id"], r["tour"]): real_box(r, RF, cam) for r in real_rows("zero")}
            for r, rec in zip(rows, recs):
                tb = real_true_box(r, RF, cam)
                z = zero.get((r["column_id"], r["tour"]))
                if z is None or z["view_item"] != r["view_item"] or list(_floats(z["box_frame"])) != tb:
                    raise SystemExit("refused: the zero-noise box of %s differs from the box of the zero-variant crop "
                                     "of the same view" % r["crop_id"])
                rec.update(true_box_offset(rec, tb))
            cols = cols + TRUE_BOX_COLUMNS
            check["true_box_equals_zero_variant_box"] = len(recs)
            extra["true_box_offset"] = _true_offset_summary(recs)
        else:                                    # the zero variant: its box is the true box (no offset)
            if any(list(_floats(rec["box_frame"])) != real_true_box(r, RF, cam) for r, rec in zip(rows, recs)):
                raise SystemExit("refused: a zero-variant box differs from its zero-noise box")
            check["box_equals_zero_noise_box"] = len(recs)
            extra["true_box_offset"] = {"n": len(recs), "offset": "none",
                                        "note": "the zero variant is cut from the zero-noise pose, so its box is "
                                                "the true box"}
    else:
        inputs = check_frozen("sim", ["work/out/cmp728/sim/poses.csv", "work/out/cmp728/sim/%s/manifest.csv" % key])
        S = _sim_render()
        elements = croprule.load_elements()
        items = sim_val_rows(key)
        recs = [sim_box(it, key, elements, S) for it in items]
        cols = BOX_COMMON + BOX_EXTRA["sim"]
        inputs[rel(os.path.join(ROOT, croprule.SHEET))] = sha256_file(os.path.join(ROOT, croprule.SHEET))
        check = {"window_equals_poses_csv": len(recs), "window_equals_sim_render_crop_window": len(recs)}
        prs = [sim_prism_rows(it["pose"], elements, _ints(rec["window"])) for it, rec in zip(items, recs)]
        extra["near_corner_rows_px"] = _near_corner_summary([near_corner_px(rec, pr) for rec, pr in zip(recs, prs)])
        extra["near_corner_rows_px"]["n_outside_dilated_box_rows"] = sum(
            pr is not None and (pr[0] < _ints(rec["dil_px"])[1] or pr[1] > _ints(rec["dil_px"])[3])
            for rec, pr in zip(recs, prs))
        extra["near_corner_rows_px"]["definition"] += (
            "; n_outside_dilated_box_rows: the crops in which the prism's pixel rows leave the rows of the dilated "
            "box (dil_px), both inside the crop, counted exactly; the analysis markdown reports this count")
    data = _csv_bytes(recs, cols)
    path = boxes_path(set_name, key)
    _atomic_bytes(path, data)
    summary = {"what": "element boxes of the context-masking experiment (geometry only)", "set": set_name,
               "key": key, "csv": rel(path), "csv_sha256": sha256_bytes(data), "script": rel(SCRIPT),
               "script_sha256": sha256_file(SCRIPT), "code_sha256": code, "inputs_sha256": inputs, "checks": check,
               "settings": {"out_wh": list(OUT_WH), "dilate_frac": DILATE_FRAC, "raster": "cover rule",
                            "box": "croprule.natural_window(L, R)['box'], z %.2f-%.2f m" % (Z_LO, Z_HI)},
               "summary": dict(_box_summary(recs), **extra)}
    _atomic_bytes(os.path.splitext(path)[0] + ".json", _json_bytes(summary))
    print("[boxes] %s: %d boxes, every window equal to its source; wrote %s" % (tag, len(recs), rel(path)))
    return summary


def read_boxes(set_name: str, key: str) -> list[dict]:
    path = boxes_path(set_name, key)
    if not os.path.isfile(path):
        raise SystemExit("refused: %s is missing; run 'boxes' first" % rel(path))
    recs = _read_csv(path)
    n = N_REAL_CROPS if set_name == "real" else N_SIM_VAL
    if len(recs) != n or len({r["id"] for r in recs}) != n or any(r["variant_or_arm"] != key for r in recs):
        raise SystemExit("refused: %s does not hold %d distinct %s rows" % (rel(path), n, key))
    return recs


# ------------------------------------------------------------------------------------------------ coverage (sim)
def sim_target_map(index: int, arm: str):
    """Re-render the label maps of simulator sample `index` in `arm` (geometry only, as render_crop does) and return
    (pose dict of sample_dataset.sample_pose, target mask (H, W) bool, world z of every pixel (H, W), visibility
    fields as the manifest writes them)."""
    S, D = _sim_modules()
    p = D.sample_pose(int(index))
    cam, win, key = p["camera"], p["window"], p["target_key"]
    if arm == "plain":
        scene = p["plain_scene"]
    else:
        scene = S.build_prisms(p["static"], p["stages"], arm, D._restore(p["state"]), cam, key)
    W, H = OUT_WH
    has = arm == "clutter" or scene["clutter"]["n"] > 0 or scene["band"] is not None
    g = S._geometry_pass(scene, cam, win, W, H, with_clutter=has, redraw=(arm == "clutter"))
    kind = S._planes_of(g, scene, H, W)
    inst, _, _ = S._label_maps(kind, g, g["arrays"], g["band"], W, H)
    target = inst == scene["target_id"]
    with np.errstate(invalid="ignore"):
        zw = g["O"][2] + g["tbuf"] * g["dirs"][..., 2]
    solo, vis, frac, by, _, _ = g["vis"]
    fields = {"solo_px": int(solo), "vis_px": int(vis), "vis_frac": float(frac), "occluded_by": by,
              "clutter_tries": int(g["tries"]), "static_vis_frac": float(g["static_vis"])}
    return p, target, zw, fields


def coverage_one(task: dict) -> dict:
    """Coverage of one sample's visible target pixels by its box and dilated box; checks the reproduction against
    the arm manifest's visibility fields and poses.csv (SystemExit on any difference)."""
    p, target, zw, fields = sim_target_map(task["index"], task["arm"])
    if p["sample_id"] != task["id"] or [int(v) for v in p["window"]] != task["window"] \
            or p["target_key"] != task["target_key"] or p["label"] != task["label"] \
            or any(p["camera"][k] != task["camera"][k] for k in CAM_KEYS):
        raise SystemExit("refused: %s: the re-sampled pose differs from poses.csv" % task["id"])
    bad = [k for k in VIS_FIELDS if fields[k] != task["expect"][k]]
    if bad:
        raise SystemExit("refused: %s (%s): re-rendered %s differ from the manifest" % (task["id"], task["arm"], bad))
    b, d = task["box_px"], task["dil_px"]
    inb = np.zeros(target.shape, bool)
    inb[b[1]:b[3], b[0]:b[2]] = True
    ind = np.zeros(target.shape, bool)
    ind[d[1]:d[3], d[0]:d[2]] = True
    out = target & ~ind
    zo = zw[out]
    ys, xs = np.nonzero(target)
    return {"id": task["id"], "label": task["label"], "target_key": task["target_key"],
            "n_target_px": int(target.sum()), "in_box_px": int((target & inb).sum()),
            "in_dil_px": int((target & ind).sum()), "out_below_px": int((zo < Z_LO).sum()),
            "out_side_px": int(((zo >= Z_LO) & (zo <= Z_HI)).sum()), "out_above_px": int((zo > Z_HI).sum()),
            "mask_bbox": ("%d %d %d %d" % (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)) if xs.size else ""}


def _coverage_chunk(tasks: list[dict]) -> list[dict]:
    return [coverage_one(t) for t in tasks]


def coverage_tasks(arm: str, limit: int | None = None, boxes: dict | None = None) -> list[dict]:
    """Tasks of the val samples of an arm (all, or the first `limit` per class in sample_id order). boxes: {id: boxes
    record}; default the arm's boxes file."""
    items = sim_val_rows(arm)
    if boxes is None:
        boxes = {r["id"]: r for r in read_boxes("sim", arm)}
    if limit is not None:
        keep, seen = [], Counter()
        for it in items:
            if seen[it["man"]["label"]] < limit:
                keep.append(it)
                seen[it["man"]["label"]] += 1
        items = keep
    return [coverage_task(it, arm, boxes[it["man"]["sample_id"]]) for it in items]


def coverage_task(it: dict, arm: str, box_rec: dict) -> dict:
    """The coverage task of one val item (sim_val_rows) of an arm with its boxes record."""
    m, p = it["man"], it["pose"]
    if box_rec["id"] != m["sample_id"]:
        raise SystemExit("refused: box record %s given for %s" % (box_rec["id"], m["sample_id"]))
    expect = {"solo_px": int(m["solo_px"]), "vis_px": int(m["vis_px"]), "vis_frac": float(m["vis_frac"]),
              "occluded_by": m["occluded_by"], "clutter_tries": int(m["clutter_tries"]),
              "static_vis_frac": float(m["static_vis_frac"])}
    return {"index": int(p["index"]), "id": m["sample_id"], "arm": arm, "label": m["label"],
            "target_key": p["target_key"], "window": [int(p[k]) for k in ("x0", "y0", "x1", "y1")],
            "camera": sim_camera(p), "box_px": _ints(box_rec["box_px"]), "dil_px": _ints(box_rec["dil_px"]),
            "expect": expect}


def coverage_summary(rows: list[dict]) -> dict:
    out = {}
    for c in CLASSES:
        rr = [r for r in rows if r["label"] == c]
        vis = [r for r in rr if int(r["n_target_px"]) > 0]
        n = sum(int(r["n_target_px"]) for r in vis)
        outside = sum(int(r["n_target_px"]) - int(r["in_dil_px"]) for r in vis)
        share_box = [int(r["in_box_px"]) / int(r["n_target_px"]) for r in vis]
        share_dil = [int(r["in_dil_px"]) / int(r["n_target_px"]) for r in vis]
        out[c] = {"n_samples": len(rr), "n_no_visible_target": len(rr) - len(vis),
                  "pooled_share_in_box": (sum(int(r["in_box_px"]) for r in vis) / n) if n else None,
                  "pooled_share_in_dilated_box": (sum(int(r["in_dil_px"]) for r in vis) / n) if n else None,
                  "share_in_box": _stats(share_box), "share_in_dilated_box": _stats(share_dil),
                  "share_of_samples_with_dilated_coverage_ge_0.95":
                      (float(np.mean(np.asarray(share_dil) >= 0.95)) if share_dil else None),
                  "outside_dilated_box_split": {
                      "below_z_lo": (sum(int(r["out_below_px"]) for r in vis) / outside) if outside else None,
                      "between": (sum(int(r["out_side_px"]) for r in vis) / outside) if outside else None,
                      "above_z_hi": (sum(int(r["out_above_px"]) for r in vis) / outside) if outside else None}}
    return out


def run_coverage(arm: str, limit: int | None = None, workers: int = 1) -> dict:
    """Coverage diagnostic of one simulator arm (rewritten each time). workers > 1 uses a process pool (spawn);
    the first sample runs in this process first, so the numba kernels are compiled once into the cache."""
    code = check_shared_code()
    inputs = check_frozen("sim", ["work/out/cmp728/sim/poses.csv", "work/out/cmp728/sim/%s/manifest.csv" % arm])
    tasks = coverage_tasks(arm, limit)
    t0 = time.time()
    rows = [coverage_one(tasks[0])] if tasks else []
    rest = tasks[1:]
    if workers <= 1 or len(rest) < 2:
        rows += _coverage_chunk(rest)
    else:
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing as mp
        size = max(1, min(64, len(rest) // (4 * workers) or 1))
        chunks = [rest[i:i + size] for i in range(0, len(rest), size)]
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
            for part in ex.map(_coverage_chunk, chunks):
                rows += part
    path = os.path.join(OUT, "boxes", "sim_%s_coverage.csv" % arm)
    data = _csv_bytes(rows, COVERAGE_COLUMNS)
    _atomic_bytes(path, data)
    summary = {"what": "share of the visible simulator target pixels inside the element box and the dilated box "
                       "(label maps re-rendered, geometry only; diagnostic, not a registered outcome)",
               "arm": arm, "limit_per_class": limit, "n_samples": len(rows), "csv": rel(path),
               "csv_sha256": sha256_bytes(data), "boxes_csv_sha256": sha256_file(boxes_path("sim", arm)),
               "script_sha256": sha256_file(SCRIPT), "code_sha256": code, "inputs_sha256": inputs,
               "checks": {"reproduced_visibility_fields": list(VIS_FIELDS), "n_reproduced": len(rows)},
               "z_range_m": [Z_LO, Z_HI], "by_class": coverage_summary(rows)}
    _atomic_bytes(os.path.splitext(path)[0] + ".json", _json_bytes(summary))
    print("[coverage] %s: %d samples in %.1f s; wrote %s" % (arm, len(rows), time.time() - t0, rel(path)))
    return summary


# ------------------------------------------------------------------------------------------------ masks
def blur_image(img: np.ndarray) -> np.ndarray:
    """The blurred crop of the 'blur' fill (decision 7)."""
    import cv2
    sigma = BLUR_SIGMA_REF * img.shape[1] / float(BLUR_REF_W)
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)


def fill_region(mode: str, box_px, dil_px, shape) -> np.ndarray:
    """(H, W) bool: the pixels a mode fills (decision 6; none for reencode_only)."""
    H, W = shape[:2]
    sel = np.zeros((H, W), bool)
    if mode == CONTROL_MODE:
        return sel
    region, _ = MODE_PARTS[mode]
    if region == "elem_only":
        x0, y0, x1, y1 = dil_px
        sel[:] = True
        sel[y0:y1, x0:x1] = False
    else:
        x0, y0, x1, y1 = box_px
        sel[y0:y1, x0:x1] = True
    return sel


def mask_image(img: np.ndarray, mode: str, box_px, dil_px, blurred: np.ndarray | None = None) -> np.ndarray:
    """A masked copy of a BGR crop (an unchanged copy for reencode_only)."""
    if mode == CONTROL_MODE:
        return img.copy()
    _, fill = MODE_PARTS[mode]
    sel = fill_region(mode, box_px, dil_px, img.shape)
    out = img.copy()
    if fill == "grey":
        out[sel] = GREY
    else:
        if blurred is None:
            blurred = blur_image(img)
        out[sel] = blurred[sel]
    return out


def mask_rect_text(mode: str, box_px, dil_px) -> str:
    """The manifest 'box' value: the rectangle that defines the mode's mask (kept for elem_only, filled for
    ctx_only; empty for reencode_only, which fills nothing)."""
    if mode == CONTROL_MODE:
        return ""
    return _nums(dil_px if MODE_PARTS[mode][0] == "elem_only" else box_px, str)


def masked_one(rec: dict, set_name: str, key: str, out_root: str) -> list[dict]:
    """The crops of every mode (the four masked modes and reencode_only) of one boxes record, written once each;
    returns their manifest rows."""
    import cv2
    with open(_abs(rec["orig_path"]), "rb") as f:
        data = f.read()
    if sha256_bytes(data) != rec["orig_sha256"]:
        raise SystemExit("refused: %s differs from its manifest sha256" % rec["orig_path"])
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape != (OUT_WH[1], OUT_WH[0], 3):
        raise SystemExit("refused: %s is not a %dx%d colour JPEG" % (rec["orig_path"], OUT_WH[0], OUT_WH[1]))
    box_px, dil_px = _ints(rec["box_px"]), _ints(rec["dil_px"])
    blurred = blur_image(img)
    rows = []
    for mode in ALL_MODES:
        jpg = croprule.encode_jpeg(mask_image(img, mode, box_px, dil_px, blurred), JPEG_Q)
        path = os.path.join(out_root, mode, rec["id"] + ".jpg")
        write_new_or_same(path, jpg)
        rows.append({"id": rec["id"], "set": set_name, "variant_or_arm": key, "mode": mode, "path": rel(path),
                     "sha256": sha256_bytes(jpg), "box": mask_rect_text(mode, box_px, dil_px),
                     "orig_path": rec["orig_path"], "orig_sha256": rec["orig_sha256"]})
    return rows


def masked_dir(set_name: str, key: str) -> str:
    return os.path.join(OUT, "masked", _tag(set_name, key))


def run_masks(set_name: str, key: str, workers: int = 8, recs: list[dict] | None = None,
              out_root: str | None = None) -> dict:
    """Masked crops and their manifest for one set (written once). recs / out_root are for tests only."""
    tag = _tag(set_name, key)
    if recs is None:
        check_shared_code()
        if set_name == "real":
            check_frozen("real", ["work/out/cmp728/real/crops_manifest.csv"])
            src = {r["crop_id"]: (r["crop_path"], r["sha256"]) for r in real_rows(key)}
        else:
            check_frozen("sim", ["work/out/cmp728/sim/%s/manifest.csv" % key])
            src = {it["man"]["sample_id"]: (it["man"]["img"], it["man"]["sha256"]) for it in sim_val_rows(key)}
        recs = read_boxes(set_name, key)
        if {r["id"]: (r["orig_path"], r["orig_sha256"]) for r in recs} != src:
            raise SystemExit("refused: the boxes of %s do not name the frozen manifest's crops" % tag)
        boxes_sha = sha256_file(boxes_path(set_name, key))
    else:
        boxes_sha = None
    out_root = out_root or masked_dir(set_name, key)
    t0 = time.time()
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(lambda r: masked_one(r, set_name, key, out_root), recs))
    else:
        parts = [masked_one(r, set_name, key, out_root) for r in recs]
    rows = [row for m in ALL_MODES for part in parts for row in part if row["mode"] == m]
    data = _csv_bytes(rows, MASKED_COLUMNS)
    man = os.path.join(out_root, "manifest.csv")
    st = write_new_or_same(man, data)
    prov = {"what": "masked crops of the context-masking experiment", "set": set_name, "key": key,
            "manifest": rel(man), "manifest_sha256": sha256_bytes(data), "n_per_mode": len(recs),
            "modes": list(ALL_MODES), "control_mode": CONTROL_MODE, "boxes_csv_sha256": boxes_sha,
            "settings": {"grey": GREY, "dilate_frac": DILATE_FRAC, "blur_sigma_px": BLUR_SIGMA_REF,
                         "blur_reference_width": BLUR_REF_W, "blur_border": "BORDER_REFLECT_101",
                         "jpeg_quality": JPEG_Q, "encoder": "croprule.encode_jpeg", "decoder": "cv2.imdecode BGR",
                         "raster": "cover rule", "reencode_only": "decoded and encoded again, nothing filled"}}
    write_new_or_same(os.path.join(out_root, "manifest.json"), _json_bytes(prov))
    print("[masks] %s: %d crops x %d modes (manifest %s) in %.1f s" % (tag, len(recs), len(ALL_MODES), st,
                                                                         time.time() - t0))
    return prov


def read_masked(set_name: str, key: str, root: str | None = None) -> list[dict]:
    path = os.path.join(root or masked_dir(set_name, key), "manifest.csv")
    if not os.path.isfile(path):
        raise SystemExit("refused: %s is missing; run 'masks' first" % rel(path))
    return _read_csv(path)


# ------------------------------------------------------------------------------------------------ features
def orig_features_path(set_name: str, key: str) -> str:
    return os.path.join(P, "features", ("real_%s.npz" if set_name == "real" else "sim_%s.npz") % key)


def ctx_features_path(set_name: str, key: str, mode: str) -> str:
    return os.path.join(FEAT_OUT, "ctx_%s_%s.npz" % (_tag(set_name, key), mode))


def run_features(set_name: str, key: str, device: str | None = None, batch_size: int = 64,
                 num_workers: int = 8) -> dict:
    """DINOv2 features of every mode of a set (the masked modes and reencode_only; features.build_set; never
    overwrites a features file)."""
    import torch
    import features as F
    import train_head as TH
    tag = _tag(set_name, key)
    check_shared_code()
    orig = orig_features_path(set_name, key)
    check_frozen("features", [rel(orig)])
    _, _, _, orig_meta = F.load_set(orig)
    orig_ext = TH.extractor_of(orig_meta, orig)
    device = device or orig_meta["device"]
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("refused: device %s (that of %s) is not available; give --device cpu only with a recorded "
                         "reason" % (device, rel(orig)))
    man = os.path.join(masked_dir(set_name, key), "manifest.csv")
    rows = read_masked(set_name, key)
    man_sha = sha256_file(man)
    cache_dir = os.path.join(FEAT_OUT, "cache", F.cache_tag(orig_meta["precision"], device))
    out = {}
    for mode in ALL_MODES:
        want = [r for r in rows if r["mode"] == mode]
        path = ctx_features_path(set_name, key, mode)
        status = "kept"
        if not os.path.exists(path):
            F.build_set("ctx_%s_%s" % (tag, mode), man, ids_col="id", path_col="path", filters={"mode": mode},
                        out_path=path, device=device, batch_size=batch_size, num_workers=num_workers,
                        precision=orig_meta["precision"], cache_dir=cache_dir)
            status = "written"
        ids, _, shas, meta = F.load_set(path)
        if meta.get("list_sha256") != man_sha or meta.get("filters") != {"mode": mode} \
                or list(ids) != [r["id"] for r in want] or list(shas) != [r["sha256"] for r in want] \
                or meta.get("off_size") != 0:
            raise SystemExit("refused: %s does not match the masked manifest (an older features file?)" % rel(path))
        if TH.extractor_of(meta, path) != orig_ext:
            raise SystemExit("refused: %s was extracted with other settings than %s" % (rel(path), rel(orig)))
        out[mode] = {"path": rel(path), "sha256": sha256_file(path), "n": len(ids), "status": status,
                     "device": meta.get("device")}
        print("[features] %s %s: %d rows (%s)" % (tag, mode, len(ids), status))
    return out


# ------------------------------------------------------------------------------------------------ predictions
def load_models(arms) -> dict:
    """{(arm, seed): {'model', 'rec', 'sha256', 'path'}}; each .pt must equal its .json record and step 3."""
    import train_head as TH
    frozen = check_frozen("models")
    out = {}
    for arm in arms:
        for seed in SEEDS:
            pt, js = TH.model_paths(TH.OUT, arm, seed)
            with open(js, encoding="utf-8") as f:
                rec = json.load(f)
            sha = sha256_file(pt)
            if sha != rec["model"]["sha256"] or frozen.get(rel(pt)) != sha:
                raise SystemExit("refused: %s differs from its record or from freeze/step3_models.sha256" % rel(pt))
            model, _ = TH.load_head(pt)
            out[(arm, seed)] = {"model": model, "rec": rec, "sha256": sha, "path": rel(pt)}
    return out


def read_pred_rows(path: str, model: str, seed: int, wanted: set) -> dict:
    """{crop_id: (pred, (p_starter_bars, p_formwork, p_concrete))} of the rows whose id is in `wanted`. The whole
    file is parsed; the other rows (e.g. Kat_2 rows) are discarded, and none of their values is used."""
    rows = _read_csv(path)
    if not rows or list(rows[0].keys()) != ["crop_id", "model", "seed", "pred", "p_starter_bars", "p_formwork",
                                            "p_concrete"]:
        raise SystemExit("refused: %s is not a contract prediction file" % rel(path))
    out = {}
    for r in rows:
        cid = r["crop_id"]
        if cid not in wanted:
            continue
        if r["model"] != model or int(r["seed"]) != seed or cid in out:
            raise SystemExit("refused: %s: bad row %s" % (rel(path), cid))
        out[cid] = (r["pred"], tuple(float(r[k]) for k in ("p_starter_bars", "p_formwork", "p_concrete")))
    missing = wanted - set(out)
    if missing:
        raise SystemExit("refused: %s lacks %d of the wanted rows" % (rel(path), len(missing)))
    return out


def _orig_inputs(set_name: str, key: str):
    """(ids, manifest sha256 per id, original feature path, frozen prediction path function) of a set."""
    if set_name == "real":
        rows = real_rows(key)
        return ([r["crop_id"] for r in rows], [r["sha256"] for r in rows], orig_features_path("real", key),
                lambda arm, seed: os.path.join(P, "preds", key, "%s_seed%d.csv" % (arm, seed)))
    items = sim_val_rows(key)
    return ([it["man"]["sample_id"] for it in items], [it["man"]["sha256"] for it in items],
            orig_features_path("sim", key), preds_sim_path)


def repro_check(set_name: str, key: str, models: dict, limit: int | None = None) -> dict:
    """Built-in check (decision 10): the frozen heads on the ORIGINAL features must reproduce the frozen prediction
    CSVs, pred exactly and every probability within REPRO_TOL. SystemExit otherwise. limit: first N rows (tests).
    The original feature file is loaded whole (for the real set both floors); only the rows of the set's own ids
    (Kat_1) are selected, and no other row is used."""
    import train_head as TH
    tag = _tag(set_name, key)
    ids, shas, feat_path, pred_path = _orig_inputs(set_name, key)
    check_frozen("features", [rel(feat_path)])
    if set_name == "real":
        check_frozen("preds", ["work/out/cmp728/preds/%s/%s_seed%d.csv" % (key, a, s) for a in ARMS for s in SEEDS])
    else:
        check_preds_sim(key)
    if limit is not None:
        ids, shas = ids[:limit], shas[:limit]
    fid, feats, fsha, _ = TH._load_npz(feat_path)
    pos = {s: i for i, s in enumerate(fid.tolist())}
    if any(i not in pos for i in ids) or any(fsha[pos[i]] != s for i, s in zip(ids, shas)):
        raise SystemExit("refused: %s does not hold the manifest's crops" % rel(feat_path))
    X = feats[np.array([pos[i] for i in ids])]
    out = {"set": tag, "n_rows": len(ids), "features": rel(feat_path), "features_sha256": sha256_file(feat_path),
           "tolerance": REPRO_TOL, "models": {}}
    for (arm, seed), m in sorted(models.items()):
        if set_name == "sim" and arm != key:
            continue
        probs = TH.predict_proba(m["model"], X)
        path = pred_path(arm, seed)
        frozen = read_pred_rows(path, arm, seed, set(ids))
        mism, dmax = 0, 0.0
        for i, cid in enumerate(ids):
            fp, fprob = frozen[cid]
            mism += CLASSES[int(np.argmax(probs[i]))] != fp
            dmax = max(dmax, max(abs(float(probs[i][c]) - fprob[c]) for c in range(3)))
        out["models"]["%s_seed%d" % (arm, seed)] = {"pred_mismatches": int(mism), "max_abs_prob_diff": dmax,
                                                    "frozen_csv": rel(path), "frozen_sha256": sha256_file(path),
                                                    "model_sha256": m["sha256"]}
        if mism or dmax > REPRO_TOL:
            raise SystemExit("refused: %s %s_seed%d on the original features gives %d other preds and a largest "
                             "probability difference of %.3g against %s" % (tag, arm, seed, mism, dmax, rel(path)))
    return out


def preds_dir(set_name: str, key: str) -> str:
    return os.path.join(OUT, "preds", _tag(set_name, key))


def run_predict(set_name: str, key: str) -> dict:
    """The frozen heads on every mode of a set (the masked modes and reencode_only; after the reproduction check);
    CSVs written once."""
    import train_head as TH
    tag = _tag(set_name, key)
    check_shared_code()
    models = load_models(ARMS if set_name == "real" else (key,))
    repro = repro_check(set_name, key, models)
    rows = read_masked(set_name, key)
    files, feats = {}, {}
    for mode in ALL_MODES:
        want = [r for r in rows if r["mode"] == mode]
        path = ctx_features_path(set_name, key, mode)
        if not os.path.isfile(path):
            raise SystemExit("refused: %s is missing; run 'features' first" % rel(path))
        ids, X, shas, meta = TH._load_npz(path)
        if list(ids) != [r["id"] for r in want] or list(shas) != [r["sha256"] for r in want]:
            raise SystemExit("refused: %s does not match the masked manifest" % rel(path))
        ext = TH.extractor_of(meta, path)
        feats[mode] = {"path": rel(path), "sha256": sha256_file(path)}
        for (arm, seed), m in sorted(models.items()):
            TH._same_extractor(m["rec"]["features"]["extractor"], ext, "%s_seed%d vs %s" % (arm, seed, rel(path)))
            data = TH.predictions_csv(list(ids), arm, seed, TH.predict_proba(m["model"], X))
            out = os.path.join(preds_dir(set_name, key), mode, "%s_seed%d.csv" % (arm, seed))
            write_new_or_same(out, data)
            files[rel(out)] = sha256_bytes(data)
    index = {"what": "frozen heads on the masked crops of the context-masking experiment", "set": tag,
             "files_sha256": files, "features": feats,
             "models": {"%s_seed%d" % k: {"path": m["path"], "sha256": m["sha256"]} for k, m in sorted(models.items())},
             "masked_manifest_sha256": sha256_file(os.path.join(masked_dir(set_name, key), "manifest.csv")),
             "train_head_sha256": sha256_file(TH.__file__)}
    write_new_or_same(os.path.join(preds_dir(set_name, key), "repro_check.json"), _json_bytes(repro))
    write_new_or_same(os.path.join(preds_dir(set_name, key), "index.json"), _json_bytes(index))
    print("[predict] %s: %d files; reproduction check passed on %d rows" % (tag, len(files), repro["n_rows"]))
    return index


def _load_json_or_refuse(path: str, what: str):
    if not os.path.isfile(path):
        raise SystemExit("refused: %s (%s) is missing; run 'predict' first" % (rel(path), what))
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except ValueError:
        raise SystemExit("refused: %s (%s) is not valid JSON" % (rel(path), what))


def check_preds_index(set_name: str, key: str) -> dict:
    """The prediction folder of a set holds exactly what its predict step wrote and checked (decision 18): every file
    index.json lists has its recorded sha256; the *_seed*.csv files of every mode folder are exactly the index's files
    of that folder, one per expected model; the index's masked manifest sha256 is the current masked manifest's;
    repro_check.json covers 150 (real) / 3,000 (sim) rows and 9 / 3 models (the index's models too), each with no
    pred mismatch and no probability difference above REPRO_TOL. SystemExit otherwise. Returns what was checked."""
    import fnmatch
    tag = _tag(set_name, key)
    folder = preds_dir(set_name, key)
    index_path, repro_path = os.path.join(folder, "index.json"), os.path.join(folder, "repro_check.json")
    index = _load_json_or_refuse(index_path, "prediction index")
    repro = _load_json_or_refuse(repro_path, "reproduction record")
    names = sorted("%s_seed%d" % (a, s) for a in (ARMS if set_name == "real" else (key,)) for s in SEEDS)
    n_rows = N_REAL_CROPS if set_name == "real" else N_SIM_VAL
    files = index.get("files_sha256") if isinstance(index, dict) else None
    if not isinstance(files, dict) or index.get("set") != tag:
        raise SystemExit("refused: %s is not the prediction index of %s" % (rel(index_path), tag))
    bad = sorted(p for p, s in files.items() if not os.path.isfile(_abs(p)) or sha256_file(_abs(p)) != s)
    if bad:
        raise SystemExit("refused: %d prediction files of %s are missing or differ from index.json (e.g. %s)"
                         % (len(bad), tag, bad[0]))
    for mode in ALL_MODES:
        d = os.path.join(folder, mode)
        on_disk = sorted(rel(os.path.join(d, n)) for n in (os.listdir(d) if os.path.isdir(d) else [])
                         if fnmatch.fnmatch(n, "*_seed*.csv"))
        listed = sorted(p for p in files if p.rsplit("/", 1)[0] == rel(d))
        want = sorted(rel(os.path.join(d, n + ".csv")) for n in names)
        if on_disk != want or listed != want:
            raise SystemExit("refused: %s holds other prediction files than index.json lists, or not one per model "
                             "(%s)" % (rel(d), ", ".join(names)))
    if len(files) != len(ALL_MODES) * len(names):
        raise SystemExit("refused: %s lists files outside its mode folders" % rel(index_path))
    man = os.path.join(masked_dir(set_name, key), "manifest.csv")
    if not os.path.isfile(man) or index.get("masked_manifest_sha256") != sha256_file(man):
        raise SystemExit("refused: the predictions of %s were not made from the current masked manifest %s"
                         % (tag, rel(man)))
    if sorted(index.get("models") or {}) != names:
        raise SystemExit("refused: %s does not name the models %s" % (rel(index_path), names))
    models = repro.get("models") if isinstance(repro, dict) else None
    if not isinstance(models, dict) or repro.get("set") != tag or repro.get("n_rows") != n_rows \
            or sorted(models) != names:
        raise SystemExit("refused: %s does not cover %d rows and the models %s of %s"
                         % (rel(repro_path), n_rows, names, tag))

    def _ok(v) -> bool:
        mism, diff = v.get("pred_mismatches"), v.get("max_abs_prob_diff")
        return type(mism) is int and mism == 0 and type(diff) in (int, float) and diff <= REPRO_TOL

    worse = sorted(k for k, v in models.items() if not isinstance(v, dict) or not _ok(v))
    if worse:
        raise SystemExit("refused: %s records a failed reproduction for %s" % (rel(repro_path), worse))
    return {"index": rel(index_path), "index_sha256": sha256_file(index_path), "repro_check": rel(repro_path),
            "repro_check_sha256": sha256_file(repro_path), "n_files": len(files), "n_rows": n_rows,
            "models": names, "modes": list(ALL_MODES), "masked_manifest_sha256": index["masked_manifest_sha256"]}


# ------------------------------------------------------------------------------------------------ analysis core
def _score():
    import score as S                              # the frozen scorer, imported read-only (importing reads nothing)
    return S


def bootstrap_weights(n_columns: int, b: int | None = None, seed: int | None = None) -> np.ndarray:
    """(b, n) times each column is drawn, from score.bootstrap_column_draws (decision 12)."""
    S = _score()
    b = S.BOOT_B if b is None else b
    seed = S.BOOT_SEED if seed is None else seed
    W = np.empty((b, n_columns), dtype=np.float64)
    for i, idx in enumerate(S.bootstrap_column_draws(n_columns, b, seed)):
        W[i] = np.bincount(idx, minlength=n_columns)
    return W


def column_counts(columns, column_crops, preds: dict, cls: str):
    """(answers equal to cls, crops) per column of one run; SystemExit on a missing or non-class prediction."""
    cnt, tot = [], []
    for c in columns:
        ids = column_crops[c]
        miss = [i for i in ids if i not in preds]
        if miss:
            raise SystemExit("refused: no prediction for %d crops (e.g. %s)" % (len(miss), miss[0]))
        bad = [preds[i] for i in ids if preds[i] not in CLASSES]
        if bad:
            raise SystemExit("refused: prediction %r is not a class" % bad[0])
        cnt.append(sum(preds[i] == cls for i in ids))
        tot.append(len(ids))
    return np.asarray(cnt, np.float64), np.asarray(tot, np.float64)


def model_share(columns, column_crops, runs: dict, model: str, W: np.ndarray, cls: str = "starter_bars") -> dict:
    """A model's share of `cls` answers: exact seed mean, per-seed values, (B,) draws (mean over seeds) and the
    answer counts summed over seeds. runs: {(model, seed): {crop_id: pred}}; seeds must be exactly SEEDS."""
    seeds = sorted(s for (m, s) in runs if m == model)
    if tuple(seeds) != SEEDS:
        raise SystemExit("refused: %s has seeds %s, expected %s" % (model, seeds, SEEDS))
    per_seed, draws, counts = {}, [], Counter()
    for s in seeds:
        preds = runs[(model, s)]
        cnt, tot = column_counts(columns, column_crops, preds, cls)
        per_seed[s] = Fraction(int(cnt.sum()), int(tot.sum()))
        draws.append((W @ cnt) / (W @ tot))
        for c in columns:
            for i in column_crops[c]:
                counts[preds[i]] += 1
    point = sum(per_seed.values(), Fraction(0)) / len(seeds)
    return {"point": point, "per_seed": per_seed, "draws": np.mean(np.vstack(draws), axis=0),
            "counts": {c: int(counts[c]) for c in CLASSES}, "n_crops_per_seed": int(tot.sum())}


def paired(a: dict, b: dict) -> dict:
    """a - b on the same draws (decision 12)."""
    S = _score()
    d = a["draws"] - b["draws"]
    d = np.where(np.abs(d) < S.SNAP, 0.0, d)
    return {"point": a["point"] - b["point"], "ci95": S.percentile_interval(d),
            "share_draws_ge_0": float(np.mean(d >= 0)), "share_draws_le_0": float(np.mean(d <= 0))}


def m1_reading(orig: dict, elem: dict, diff: dict, c1_pass: bool | None) -> dict:
    """M1 for one arm (decision 13)."""
    lower = elem["point"] < orig["point"]
    below = diff["ci95"][1] < 0
    met = bool(lower and below)
    if c1_pass is False:
        verdict = "not interpretable"
    else:
        verdict = "holds" if met else "does not hold"
    return {"verdict": verdict, "criterion_met": met, "elem_only_below_orig": bool(lower),
            "interval_below_zero": bool(below), "c1_pass": c1_pass, "orig_share": float(orig["point"]),
            "elem_only_share": float(elem["point"]), "difference": float(elem["point"] - orig["point"]),
            "difference_ci95": [float(v) for v in diff["ci95"]]}


def m2_reading(ctx_by_arm: dict) -> dict:
    """M2 (decision 14): every arm's ctx_only share above 1/2."""
    above = {arm: bool(ctx_by_arm[arm]["point"] > M2_MIN) for arm in ARMS}
    return {"verdict": "holds" if all(above.values()) else "does not hold", "above_half": above,
            "ctx_only_share": {arm: float(ctx_by_arm[arm]["point"]) for arm in ARMS}}


def c1_pass(recall: Fraction) -> bool:
    return recall >= C1_MIN


def real_columns(variant: str, log: list):
    """(columns sorted by (floor, column_id), {column: crop ids}) of the scored Kat_1 crops of a variant, built with
    score.py's readers (decision 11)."""
    S = _score()
    floors = [REAL_FLOOR]
    expected = S.expected_columns(floors, log)
    all_crops, _ = S.read_manifest(Path(MANIFEST), "manifest", log)
    vcrops = S.select_variant(all_crops, variant)
    labels = S.read_labels(Path(USER_LABELS), 1, log)
    table = S.check_tours(S.read_tours(Path(TOURS), log), floors, expected)
    crops, _ = S.split_by_status(vcrops, table, floors, expected)
    ev = S.evaluate(crops, labels.by_column, {}, floors, b=1, seed=S.BOOT_SEED,
                    known_ids={c.crop_id for c in vcrops})
    cols = list(ev.columns)
    n_crops = sum(len(ev.column_crops[c]) for c in cols)
    if len(cols) != N_REAL_COLUMNS or n_crops != N_REAL_CROPS:
        raise SystemExit("refused: %d columns / %d crops on Kat_1 (%s), expected %d / %d"
                         % (len(cols), n_crops, variant, N_REAL_COLUMNS, N_REAL_CROPS))
    if any(labels.by_column[c] != "concrete" for c in cols) or cols != sorted(cols):
        raise SystemExit("refused: this analysis assumes every scored Kat_1 column is labelled concrete")
    return cols, {c: list(ev.column_crops[c]) for c in cols}


def _runs_of(folder: str, log: list, models=ARMS) -> dict:
    S = _score()
    if not os.path.isdir(folder):
        raise SystemExit("refused: %s is missing; run 'predict' first" % rel(folder))
    runs, _ = S.read_predictions(Path(folder), "predictions:" + rel(folder), log)
    return {k: r.preds for k, r in runs.items() if k[0] in models}


def _share_out(sh: dict) -> dict:
    return {"share": float(sh["point"]), "exact": "%d/%d" % (sh["point"].numerator, sh["point"].denominator),
            "ci95": _score().percentile_interval(sh["draws"]),
            "per_seed": {str(s): float(v) for s, v in sh["per_seed"].items()},
            "answers_summed_over_seeds": sh["counts"], "crops_per_seed": sh["n_crops_per_seed"]}


def _diff_out(d: dict) -> dict:
    return {"difference": float(d["point"]), "exact": "%d/%d" % (d["point"].numerator, d["point"].denominator),
            "ci95": d["ci95"], "share_draws_ge_0": d["share_draws_ge_0"], "share_draws_le_0": d["share_draws_le_0"]}


def real_table(columns, column_crops, runs_by_mode: dict, W: np.ndarray) -> dict:
    """Shares per arm and mode (orig, elem_only, ctx_only, and reencode_only when runs_by_mode holds it) and the
    paired differences (reencode_only - orig is the descriptive control of decision 19), with internal values kept
    under '_raw' for the readings."""
    table, raw = {}, {}
    for arm in ARMS:
        sh = {mode: model_share(columns, column_crops, runs, arm, W) for mode, runs in runs_by_mode.items()}
        diffs = {"elem_only_minus_orig": paired(sh["elem_only"], sh["orig"]),
                 "ctx_only_minus_orig": paired(sh["ctx_only"], sh["orig"]),
                 "ctx_only_minus_elem_only": paired(sh["ctx_only"], sh["elem_only"])}
        if CONTROL_MODE in sh:
            diffs[CONTROL_MODE + "_minus_orig"] = paired(sh[CONTROL_MODE], sh["orig"])
        raw[arm] = {"shares": sh, "diffs": diffs}
        table[arm] = {"starter_bars_share": {mode: _share_out(v) for mode, v in sh.items()},
                      "paired_differences": {k: _diff_out(v) for k, v in diffs.items()}}
    return {"arms": table, "_raw": raw}


def sim_share(ids, labels: dict, runs: dict, arm: str, true_classes, pred_class: str) -> dict:
    """Seed-mean share of crops of the given true classes answered pred_class (exact; per seed too)."""
    sel = [i for i in ids if labels[i] in true_classes]
    per_seed = {}
    for s in SEEDS:
        preds = runs.get((arm, s))
        if preds is None:
            raise SystemExit("refused: no %s seed %d predictions" % (arm, s))
        miss = [i for i in sel if i not in preds]
        if miss:
            raise SystemExit("refused: %s seed %d lacks %d simulator predictions" % (arm, s, len(miss)))
        per_seed[s] = Fraction(sum(preds[i] == pred_class for i in sel), len(sel))
    point = sum(per_seed.values(), Fraction(0)) / len(SEEDS)
    return {"point": point, "per_seed": per_seed, "n": len(sel)}


def _sim_out(x: dict) -> dict:
    return {"share": float(x["point"]), "exact": "%d/%d" % (x["point"].numerator, x["point"].denominator),
            "per_seed": {str(s): float(v) for s, v in x["per_seed"].items()}, "n_crops": x["n"]}


def read_orig_sim(arm: str, ids) -> dict:
    """{(arm, seed): {sample_id: pred}} from the frozen preds_sim CSVs of the arm's own val split."""
    check_preds_sim(arm)
    return {(arm, s): {k: v[0] for k, v in read_pred_rows(preds_sim_path(arm, s), arm, s, set(ids)).items()}
            for s in SEEDS}


def sim_tables(arm: str, log: list) -> dict:
    """C1, C2 and the answer distributions of one arm's val crops, per fill, plus orig for reference."""
    items = sim_val_rows(arm)
    ids = [it["man"]["sample_id"] for it in items]
    labels = {it["man"]["sample_id"]: it["man"]["label"] for it in items}
    runs = {"orig": read_orig_sim(arm, ids)}
    for mode in ALL_MODES:
        runs[mode] = _runs_of(os.path.join(preds_dir("sim", arm), mode), log, models=(arm,))
    return sim_from_runs(ids, labels, runs, arm)


def sim_from_runs(ids, labels: dict, runs: dict, arm: str) -> dict:
    """The simulator part of the analysis from {'orig' | mode: {(arm, seed): {id: pred}}} (no I/O); reencode_only,
    when given, is reported as a descriptive control (decision 19)."""
    dist = {mode: {t: {p: float(sim_share(ids, labels, r, arm, (t,), p)["point"]) for p in CLASSES}
                   for t in CLASSES} for mode, r in runs.items()}
    out = {"answer_shares_by_true_class": dist, "orig": {
        "concrete_recall": _sim_out(sim_share(ids, labels, runs["orig"], arm, ("concrete",), "concrete")),
        "starter_bars_share_concrete_formwork": _sim_out(
            sim_share(ids, labels, runs["orig"], arm, ("concrete", "formwork"), "starter_bars"))}}
    if CONTROL_MODE in runs:
        out[CONTROL_MODE] = {
            "role": "descriptive control, not a rule",
            "concrete_recall": _sim_out(sim_share(ids, labels, runs[CONTROL_MODE], arm, ("concrete",), "concrete")),
            "starter_bars_share_concrete_formwork": _sim_out(
                sim_share(ids, labels, runs[CONTROL_MODE], arm, ("concrete", "formwork"), "starter_bars"))}
    for fill in FILLS:
        rec = sim_share(ids, labels, runs["elem_only_" + fill], arm, ("concrete",), "concrete")
        c2 = {"pooled": sim_share(ids, labels, runs["ctx_only_" + fill], arm, ("concrete", "formwork"),
                                  "starter_bars")}
        for t in ("concrete", "formwork"):
            c2[t] = sim_share(ids, labels, runs["ctx_only_" + fill], arm, (t,), "starter_bars")
        out[fill] = {"c1_concrete_recall_elem_only": _sim_out(rec), "c1_pass": c1_pass(rec["point"]),
                     "c2_starter_bars_share_ctx_only": {k: _sim_out(v) for k, v in c2.items()}}
    return out


def readings(table: dict, c1: dict, label: str) -> dict:
    """M1 (plain, clutter; appearance reported) and M2 for one (variant, fill) table; next to each arm's M1, the
    reencode_only - orig control when the table holds it (decision 19; descriptive, never part of a verdict)."""
    raw = table["_raw"]
    m1 = {}
    for arm in ARMS:
        r = m1_reading(raw[arm]["shares"]["orig"], raw[arm]["shares"]["elem_only"],
                       raw[arm]["diffs"]["elem_only_minus_orig"], c1[arm])
        r["role"] = "rule" if arm in M1_ARMS else "reported (not a rule for this arm)"
        ctl = raw[arm]["diffs"].get(CONTROL_MODE + "_minus_orig")
        if ctl is not None:
            r["reencode_only_control"] = {"role": "descriptive control, not a rule",
                                          "reencode_only_share": float(raw[arm]["shares"][CONTROL_MODE]["point"]),
                                          "difference": float(ctl["point"]),
                                          "difference_ci95": [float(v) for v in ctl["ci95"]]}
        m1[arm] = r
    m2 = m2_reading({arm: raw[arm]["shares"]["ctx_only"] for arm in ARMS})
    return {"status": label, "M1": m1, "M2": m2}


def check_orig_against_summary(variant: str, shares: dict) -> dict:
    """The orig real answer counts (summed over seeds) must equal analysis/final_kat1_summary.json."""
    with open(FINAL_SUMMARY, encoding="utf-8") as f:
        doc = json.load(f)
    reg = doc["sets"]["registered_%s" % variant]
    out = {}
    for arm in ARMS:
        want = reg["models"][arm]["predicted_counts_summed_over_seeds"]
        got = shares[arm]["counts"]
        if any(int(want[c]) != got[c] for c in CLASSES) or int(want.get("no_valid_prediction", 0)) != 0 \
                or int(reg["n_scored_crops"]) != N_REAL_CROPS:
            raise SystemExit("refused: the orig %s answers of %s differ from %s" % (variant, arm,
                                                                                  rel(FINAL_SUMMARY)))
        out[arm] = True
    return out


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Fraction):
        return _frac(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _optional_json(path: str):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _offset_note(off) -> dict:
    """The noise variant's box offset (decision 1b) as it is reported next to every noise reading."""
    if not off or not off.get("true_outside_box_share") or not off.get("true_outside_dil_share"):
        return {"available": False, "see": "geometry.true_box_offset.real_noise"}
    return {"available": True, "see": "geometry.true_box_offset.real_noise", "n": off["n"],
            "true_outside_box_share_median": off["true_outside_box_share"]["median"],
            "true_outside_dil_share_median": off["true_outside_dil_share"]["median"],
            "true_outside_dil_share_max": off["true_outside_dil_share"]["max"],
            "n_some_true_box_outside_dilated_box": off["n_some_true_box_outside_dilated_box"]}


def assemble(raw_tables: dict, sim: dict, n_draws: int, geometry: dict | None = None, checks: dict | None = None,
             inputs: dict | None = None) -> dict:
    """The analysis document from the real tables {(variant, fill): real_table(...)} and the simulator tables
    {arm: sim_from_runs(...)} (no I/O): registered readings (noise, grey), sensitivity readings, all shares."""
    S = _score()
    real = {}
    for (variant, fill), t in raw_tables.items():
        real.setdefault(variant, {"n_columns": N_REAL_COLUMNS, "n_crops": N_REAL_CROPS})[fill] = t["arms"]
    c1 = {fill: {arm: sim[arm][fill]["c1_pass"] for arm in ARMS} for fill in FILLS}
    primary = readings(raw_tables[("noise", "grey")], c1["grey"], "registered (noise variant, grey fill)")
    primary["C1"] = {arm: {"concrete_recall_elem_only": sim[arm]["grey"]["c1_concrete_recall_elem_only"],
                           "pass": sim[arm]["grey"]["c1_pass"], "threshold": float(C1_MIN)} for arm in ARMS}
    primary["C2"] = {arm: sim[arm]["grey"]["c2_starter_bars_share_ctx_only"] for arm in ARMS}
    sensitivity = {}
    for variant, fill in (("zero", "grey"), ("noise", "blur"), ("zero", "blur")):
        sensitivity["%s_%s" % (variant, fill)] = readings(raw_tables[(variant, fill)], c1[fill],
                                                          "sensitivity (%s variant, %s fill)" % (variant, fill))
    note = _offset_note(((geometry or {}).get("true_box_offset") or {}).get("real_noise"))
    primary["box_offset"] = note                 # decision 1b: next to every noise reading
    for k, s in sensitivity.items():
        s["box_offset"] = note if k.startswith("noise_") else {
            "offset": "none", "note": "the zero variant is cut from the zero-noise pose, so its box is the true box"}
    result = {"what": "EXPLORATORY, POST HOC mechanism analysis of the heads' starter_bars answers on Kat_1 "
                      "(context masking; protocol Section 26). Inference only; it tests none of the registered "
                      "hypotheses and changes no registered result. Kat_1 user labels are all concrete, so every "
                      "starter_bars answer is a false alarm.",
              "script": rel(SCRIPT), "script_sha256": sha256_file(SCRIPT),
              "bootstrap": {"b": int(n_draws), "seed": S.BOOT_SEED, "draws": "score.bootstrap_column_draws",
                            "unit": "column (a drawn column brings its crops)", "n_columns": N_REAL_COLUMNS,
                            "interval": "score.percentile_interval (2.5, 97.5)", "model_value": "mean over seeds 0-2"},
              "settings": {"modes": ["orig", CONTROL_MODE, "elem_only", "ctx_only"],
                           "control": {CONTROL_MODE: "decoded and encoded again as JPEG q%d with nothing filled; "
                                                     "a descriptive control of the encoding step, not a rule; the "
                                                     "same predictions serve both fills" % JPEG_Q},
                           "fills": {"grey": GREY, "blur_sigma_px_at_576": BLUR_SIGMA_REF},
                           "dilate_frac_of_crop_width": DILATE_FRAC, "jpeg_quality": JPEG_Q,
                           "box": "croprule's item box of the two silhouette edges (z %.2f-%.2f m), mapped into crop "
                                  "pixels" % (Z_LO, Z_HI)},
              "primary": primary, "sensitivity": sensitivity, "real_shares": real, "simulator": sim,
              "geometry": geometry or {"boxes": {}, "coverage": {}}, "checks": checks or {},
              "scope": {"vlm": "not part of this experiment",
                        "kat_2": "no Kat_2 value is used: the frozen readers parse whole files (the crops manifest, "
                                 "the frozen prediction CSVs, the original feature files) and discard their Kat_2 "
                                 "rows",
                        "labels": "user Kat_1 labels"},
              "inputs": [{"path": p, "sha256": h} for p, h in sorted((inputs or {}).items())]}
    return _json_safe(result)


def analyse(write: bool = True) -> dict:
    """The registered outcomes (decisions 11-20); writes analysis/context_ablation.json and .md (once)."""
    log: list = []
    inputs = preflight()
    own = sha256_file(SCRIPT)
    folders = {}
    for set_name, keys in (("real", VARIANTS), ("sim", ARMS)):     # decision 18, before any prediction is read
        for key in keys:
            folders[_tag(set_name, key)] = check_preds_index(set_name, key)
    raw_tables, checks = {}, {"orig_counts_equal_final_kat1_summary": {}, "prediction_folders": folders}
    W = None
    for variant in VARIANTS:
        cols, colcrops = real_columns(variant, log)
        if W is None:
            W = bootstrap_weights(len(cols))
        orig = _runs_of(os.path.join(P, "preds", variant), log)
        control = _runs_of(os.path.join(preds_dir("real", variant), CONTROL_MODE), log)
        for fill in FILLS:
            runs = {"orig": orig, CONTROL_MODE: control,
                    "elem_only": _runs_of(os.path.join(preds_dir("real", variant), "elem_only_" + fill), log),
                    "ctx_only": _runs_of(os.path.join(preds_dir("real", variant), "ctx_only_" + fill), log)}
            raw_tables[(variant, fill)] = real_table(cols, colcrops, runs, W)
        checks["orig_counts_equal_final_kat1_summary"][variant] = check_orig_against_summary(
            variant, {arm: raw_tables[(variant, "grey")]["_raw"][arm]["shares"]["orig"] for arm in ARMS})
    sim = {arm: sim_tables(arm, log) for arm in ARMS}
    geometry = {"boxes": {}, "coverage": {}, "ignored_older_versions": []}
    geo_inputs = {}

    def current(path: str):                      # decision 20: only what this very file wrote
        doc = _optional_json(path)
        if doc is None:
            return None
        if doc.get("script_sha256") != own:
            geometry["ignored_older_versions"].append(rel(path))
            return None
        geo_inputs[rel(path)] = sha256_file(path)
        return doc

    for set_name, keys in (("real", VARIANTS), ("sim", ARMS)):
        for key in keys:
            doc = current(os.path.splitext(boxes_path(set_name, key))[0] + ".json")
            geometry["boxes"][_tag(set_name, key)] = doc["summary"] if doc else None
    for arm in ARMS:
        doc = current(os.path.join(OUT, "boxes", "sim_%s_coverage.json" % arm))
        geometry["coverage"][arm] = ({"n_samples": doc["n_samples"], "limit_per_class": doc["limit_per_class"],
                                      "by_class": doc["by_class"]} if doc else None)
    geometry["true_box_offset"] = {t: (geometry["boxes"][t] or {}).get("true_box_offset")
                                   for t in ("real_noise", "real_zero")}
    repro = {}
    for set_name, keys in (("real", VARIANTS), ("sim", ARMS)):
        for key in keys:
            doc = _optional_json(os.path.join(preds_dir(set_name, key), "repro_check.json"))
            if doc is None:
                raise SystemExit("refused: no reproduction record for %s; run 'predict' first" % _tag(set_name, key))
            repro[_tag(set_name, key)] = {k: {"pred_mismatches": v["pred_mismatches"],
                                              "max_abs_prob_diff": v["max_abs_prob_diff"]}
                                          for k, v in doc["models"].items()}
    checks["reproduction_of_frozen_predictions"] = repro
    seen = {}
    for rec in log:
        seen.setdefault(rec["path"], rec["sha256"])
    for k, v in inputs.items():
        seen.setdefault(k, v)
    for f in folders.values():
        seen.setdefault(f["index"], f["index_sha256"])
        seen.setdefault(f["repro_check"], f["repro_check_sha256"])
    for k, v in geo_inputs.items():
        seen.setdefault(k, v)
    result = assemble(raw_tables, sim, W.shape[0], geometry, checks, seen)
    if write:
        write_new_or_same(ANALYSIS_JSON, _json_bytes(result))
        write_new_or_same(ANALYSIS_MD, render_md(result).encode("utf-8"))
        print("[analyse] wrote %s and %s" % (rel(ANALYSIS_JSON), rel(ANALYSIS_MD)))
    return result


# ------------------------------------------------------------------------------------------------ markdown
def _f3(x) -> str:
    return "n/a" if x is None else "%.3f" % x


def _ci(ci) -> str:
    return "n/a" if ci is None else "[%.3f, %.3f]" % (ci[0], ci[1])


def _cell(s: dict) -> str:
    return "%s %s" % (_f3(s["share"]), _ci(s["ci95"]))


def _dcell(d) -> str:
    return "n/a" if d is None else "%+.3f %s" % (d["difference"], _ci(d["ci95"]))


def _pct(frac) -> str:
    return "%g%%" % (100.0 * float(frac))


def _near_corner(geo: dict):
    """The near-corner rows of the first simulator boxes summary that has them, with the exact count of crops whose
    whole footprint leaves the dilated box's rows (the poses are shared by the arms)."""
    for tag, b in geo.get("boxes", {}).items():
        near = (b or {}).get("near_corner_rows_px") if tag.startswith("sim_") else None
        if near and near.get("above_px") and near.get("below_px") and "n_outside_dilated_box_rows" in near:
            return near
    return None


def render_md(res: dict) -> str:
    """A short English summary of the analysis (no protocol or rule codes, no column ids). The number of resamples,
    the column count, the dilation and the JPEG quality are taken from the result."""
    boot, st, sim, geo = res["bootstrap"], res["settings"], res["simulator"], res["geometry"]
    L = ["# Context masking of the false starter-bar answers (exploratory, post hoc)", "",
         "The frozen simulator-trained heads saw every Kat_1 test crop four ways: unchanged, re-encoded only "
         "(decoded and saved again as JPEG quality %d with nothing filled, a control of the encoding step that every "
         "masked crop goes through), with only the element kept (everything outside its box, grown by %s of the "
         "crop width, filled) and with only the surroundings kept (the box filled). Nothing was retrained. Every "
         "Kat_1 column carries the user label concrete, so every starter-bar answer is a false alarm. Values are "
         "means over %d training seeds; brackets are 95%% percentile intervals over %s resamples of the %d columns "
         "(a drawn column brings all its crops), paired across the views. This analysis is post hoc: it explains "
         "errors, it tests no hypothesis."
         % (st["jpeg_quality"], _pct(st["dilate_frac_of_crop_width"]), len(SEEDS), "{:,}".format(int(boot["b"])),
            int(boot["n_columns"])), ""]

    def share_table(variant, fill, title):
        t = res["real_shares"][variant][fill]
        out = ["## %s" % title, "", "| model | unchanged | re-encoded only | element only | surroundings only |",
               "|---|---|---|---|---|"]
        for arm in ARMS:
            s = t[arm]["starter_bars_share"]
            ctl = s.get(CONTROL_MODE)
            out.append("| %s | %s | %s | %s | %s |" % (arm, _cell(s["orig"]), _cell(ctl) if ctl else "n/a",
                                                       _cell(s["elem_only"]), _cell(s["ctx_only"])))
        out += ["", "| model | re-encoded only minus unchanged | element only minus unchanged | surroundings only "
                    "minus unchanged |", "|---|---|---|---|"]
        for arm in ARMS:
            d = t[arm]["paired_differences"]
            out.append("| %s | %s | %s | %s |" % (arm, _dcell(d.get(CONTROL_MODE + "_minus_orig")),
                                                  _dcell(d["elem_only_minus_orig"]), _dcell(d["ctx_only_minus_orig"])))
        return out + [""]

    L += share_table("noise", "grey", "Share of starter-bar answers on the Kat_1 crops (localizer noise, grey fill)")
    pr = res["primary"]
    off = pr.get("box_offset") or {}
    if off.get("available"):
        offset = ("a median share of %.3f of the element's true (zero-noise) box lies outside the box and %.3f "
                  "outside the grown box, and %d of %d crops have some of it outside the grown box (at most %.3f)"
                  % (off["true_outside_box_share_median"], off["true_outside_dil_share_median"],
                     off["n_some_true_box_outside_dilated_box"], off["n"], off["true_outside_dil_share_max"]))
    else:
        offset = "its offset was not available to this summary"
    L += ["Box offset with localizer noise: the box follows the crop's noisy pose, as the robot's would, so it can "
          "be off the element: %s. The crops without noise have no such offset." % offset, ""]
    L += ["## Registered readings (localizer noise, grey fill)", "",
          "The surroundings drive the answers of a model when its starter-bar share is lower with the element only "
          "than unchanged and the 95% interval of the paired difference lies below 0. This is a rule for plain and "
          "clutter (appearance is reported), and it is not interpretable for a model whose simulator check of the "
          "fill fails. The surroundings alone read as starter bars when the share with the surroundings only is "
          "above 0.5 for all three models. The re-encoded-only difference is a descriptive control, not a rule.", ""]
    for arm in ARMS:
        m = pr["M1"][arm]
        c = m.get("reencode_only_control")
        L.append("- Surroundings drive the answers, %s%s: %s (unchanged %.3f, element only %.3f, difference %+.3f "
                 "%s; re-encoded only minus unchanged %s)."
                 % (arm, "" if arm in M1_ARMS else " (reported only)", m["verdict"], m["orig_share"],
                    m["elem_only_share"], m["difference"], _ci(m["difference_ci95"]),
                    "n/a" if c is None else "%+.3f %s" % (c["difference"], _ci(c["difference_ci95"]))))
    L.append("- Surroundings alone read as starter bars: %s (%s)."
             % (pr["M2"]["verdict"], ", ".join("%s %.3f" % (a, pr["M2"]["ctx_only_share"][a]) for a in ARMS)))
    for arm in ARMS:
        c = pr["C1"][arm]
        ctl = (sim[arm].get(CONTROL_MODE) or {}).get("concrete_recall")
        L.append("- The grey fill is not itself a starter-bar cue, %s: simulator concrete recall with the element "
                 "only %.3f, %s (threshold %.2f; unchanged %.3f, re-encoded only %s)."
                 % (arm, c["concrete_recall_elem_only"]["share"], "passes" if c["pass"] else "fails",
                    c["threshold"], sim[arm]["orig"]["concrete_recall"]["share"],
                    _f3(ctl["share"] if ctl else None)))
    for arm in ARMS:
        c = pr["C2"][arm]
        L.append("- Simulator concrete and formwork crops with the surroundings only, %s: starter-bar share %.3f "
                 "(concrete %.3f, formwork %.3f)." % (arm, c["pooled"]["share"], c["concrete"]["share"],
                                                      c["formwork"]["share"]))
    L += ["", "## Sensitivity: no localizer noise, and blur instead of grey", "",
          "The same rules. The readings with the blur fill use the blur fill's own simulator check (concrete recall "
          "with the element only, blur fill: %s). The rows with localizer noise carry the box offset given above; "
          "the rows without noise have none."
          % ", ".join("%s %.3f, %s" % (a, sim[a]["blur"]["c1_concrete_recall_elem_only"]["share"],
                                       "passes" if sim[a]["blur"]["c1_pass"] else "fails") for a in ARMS), "",
          "| setting | model | unchanged | re-encoded only | element only | surroundings only | surroundings drive "
          "the answers | surroundings alone read as starter bars |", "|---|---|---|---|---|---|---|---|"]
    for key, label in (("zero_grey", "no noise, grey"), ("noise_blur", "noise, blur"), ("zero_blur", "no noise, blur")):
        variant, fill = key.split("_")
        t = res["real_shares"][variant][fill]
        sens = res["sensitivity"][key]
        for arm in ARMS:
            s = t[arm]["starter_bars_share"]
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                label, arm, _f3(s["orig"]["share"]), _f3((s.get(CONTROL_MODE) or {}).get("share")),
                _f3(s["elem_only"]["share"]), _f3(s["ctx_only"]["share"]),
                sens["M1"][arm]["verdict"] + ("" if arm in M1_ARMS else " (reported only)"), sens["M2"]["verdict"]))
    names = {"real_noise": "Kat_1 crops with localizer noise", "real_zero": "Kat_1 crops without noise"}
    names.update({"sim_%s" % a: "Simulator %s validation crops" % a for a in ARMS})
    L += ["", "## Box geometry", ""]
    for tag, b in geo["boxes"].items():
        if b:
            L.append("- %s: median share of the crop inside the element box %.3f, inside the grown box %.3f "
                     "(%s crops)." % (names.get(tag, tag), b["box_area_share"]["median"],
                                      b["dil_area_share"]["median"], "{:,}".format(b["n"])))
    near = _near_corner(geo)
    if near:
        L.append("- Simulator validation crops: the element's whole footprint reaches a median of %g px above and %g "
                 "px below the box (pixel rows inside the crop; the near corner), and beyond the grown box in %s of "
                 "%s crops." % (near["above_px"]["median"], near["below_px"]["median"],
                                "{:,}".format(near["n_outside_dilated_box_rows"]), "{:,}".format(near["n"])))
    tbo = (geo.get("true_box_offset") or {}).get("real_noise")
    if tbo and tbo.get("true_outside_box_share") and tbo.get("true_outside_dil_share"):
        ob, od = tbo["true_outside_box_share"], tbo["true_outside_dil_share"]
        edge = tbo.get("edge_offset_px")
        L.append("- Kat_1 crops with localizer noise: share of the element's true (zero-noise) box outside the box, "
                 "median %.3f (largest %.3f); outside the grown box, median %.3f (largest %.3f; some of it in %d of %d "
                 "crops)%s." % (ob["median"], ob["max"], od["median"], od["max"],
                                tbo["n_some_true_box_outside_dilated_box"], tbo["n"],
                                "" if not edge else "; the left or right side of the true box lies more than the %g px "
                                "dilation from that side of the box, inward or outward, in %d crops" %
                                (edge["dilation_px"], edge["n_horizontal_edge_above_dilation"])))
    for arm, cov in geo["coverage"].items():
        if cov:
            parts = []
            for c in CLASSES:
                x = cov["by_class"][c]
                parts.append("%s: %s in the box, %s in the grown box, %d of %d crops with no visible target"
                             % (c.replace("_", " "), _f3(x["pooled_share_in_box"]),
                                _f3(x["pooled_share_in_dilated_box"]), x["n_no_visible_target"], x["n_samples"]))
            subset = "" if cov.get("limit_per_class") is None else \
                " (a subset: the first %d validation crops per class)" % int(cov["limit_per_class"])
            L.append("- Share of the visible target pixels, simulator %s%s: %s." % (arm, subset, "; ".join(parts)))
    near_txt = (" (in the simulator's validation crops a median of %g px above and %g px below, p90 %g and %g px, "
                "at most %g and %g px)"
                % (near["above_px"]["median"], near["below_px"]["median"], near["above_px"]["p90"],
                   near["below_px"]["p90"], near["above_px"]["max"], near["below_px"]["max"])) if near else ""
    L += ["", "## Limits", "",
          "- Post hoc and exploratory; one floor, one day, one class present. Intervals cover column sampling only, "
          "not training seeds.",
          "- The element box is the crop rule's box: it bounds the element's two silhouette edges between %.2f and "
          "%.2f m above the floor. The element's near corner can reach above or below it%s, its foot "
          "below %.2f m lies outside it, and formwork parts outside the footprint stay with the surroundings "
          "(visible with the surroundings only, filled with the element only unless they lie within the grown box)."
          % (Z_LO, Z_HI, near_txt, Z_LO),
          "- With localizer noise the box follows the crop's noisy pose, as the robot's would, so it can be off the "
          "element: %s. The crops without noise have no such offset (their box is the true box), so their readings "
          "are the clean geometric check." % offset,
          "- Masked crops were decoded and encoded once more (JPEG quality %d); unchanged crops were not. The "
          "re-encoded-only view measures that step alone." % st["jpeg_quality"], ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ run-all
def run_all_steps() -> list[tuple[str, list[str], bool]]:
    """(name, arguments, may use the GPU) of every step of run-all, in order."""
    steps = []
    for v in VARIANTS:
        steps.append(("boxes_real_%s" % v, ["boxes", "--set", "real", "--variant", v], False))
    for a in ARMS:
        steps.append(("boxes_sim_%s" % a, ["boxes", "--set", "sim", "--arm", a], False))
    for a in ARMS:
        steps.append(("coverage_sim_%s" % a, ["coverage", "--arm", a], False))
    for v in VARIANTS:
        steps.append(("masks_real_%s" % v, ["masks", "--set", "real", "--variant", v], False))
    for a in ARMS:
        steps.append(("masks_sim_%s" % a, ["masks", "--set", "sim", "--arm", a], False))
    for v in VARIANTS:
        steps.append(("features_real_%s" % v, ["features", "--set", "real", "--variant", v], True))
    for a in ARMS:
        steps.append(("features_sim_%s" % a, ["features", "--set", "sim", "--arm", a], True))
    for v in VARIANTS:
        steps.append(("predict_real_%s" % v, ["predict", "--set", "real", "--variant", v], False))
    for a in ARMS:
        steps.append(("predict_sim_%s" % a, ["predict", "--set", "sim", "--arm", a], False))
    steps.append(("analyse", ["analyse"], False))
    return steps


def _stamp(line: str) -> None:
    os.makedirs(os.path.dirname(STAMPS), exist_ok=True)
    with open(STAMPS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_all(confirm: str) -> int:
    """Every step in order, each as its own process; refuses unless `confirm` is this file's sha256. A failing
    coverage step (a diagnostic; analyse goes on without its summary, decision 20) is stamped and skipped; any other
    failing step stops the run."""
    own = sha256_file(SCRIPT)
    if not re.fullmatch(r"[0-9a-f]{64}", str(confirm).strip().lower()) or str(confirm).strip().lower() != own:
        print("refused: --confirm-sha256 does not equal the sha256 of %s; nothing was run" % rel(SCRIPT))
        return 2
    try:
        frozen = preflight()
    except SystemExit as e:
        print(e)
        return 3
    _stamp("# context_ablation run-all, started %s" % _now())
    _stamp("%s *%s" % (own, rel(SCRIPT)))
    for path, sha in sorted(frozen.items()):
        _stamp("%s *%s" % (sha, path))
    _stamp("begin %s" % _now())
    logs = os.path.join(OUT, "logs")
    os.makedirs(logs, exist_ok=True)
    for name, args, gpu in run_all_steps():
        env = dict(os.environ, PYTHONIOENCODING="utf-8", KMP_DUPLICATE_LIB_OK="TRUE")
        if gpu:
            env.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        with open(os.path.join(logs, name + ".log"), "ab") as lf:
            lf.write(("=== %s %s\n" % (name, _now())).encode("utf-8"))
            lf.flush()
            rc = subprocess.call([sys.executable, "-B", SCRIPT] + args + ["--expect-sha256", own], cwd=ROOT, env=env,
                                 stdout=lf, stderr=subprocess.STDOUT)
        _stamp("%s exit=%d %s" % (name, rc, _now()))
        if rc != 0 and args[0] in DIAGNOSTIC_STEPS:
            _stamp("SKIP %s failed; a diagnostic that analyse can go without, so the run goes on (see %s)"
                   % (name, rel(os.path.join(logs, name + ".log"))))
            continue
        if rc != 0:
            _stamp("STOP %s failed (see %s)" % (name, rel(os.path.join(logs, name + ".log"))))
            return rc
    _stamp("end %s" % _now())
    return 0


# ------------------------------------------------------------------------------------------------ CLI
def _set_key(args) -> tuple[str, str]:
    if args.set == "real":
        if not args.variant or args.arm:
            raise SystemExit("refused: --set real needs --variant (and no --arm)")
        return "real", args.variant
    if not args.arm or args.variant:
        raise SystemExit("refused: --set sim needs --arm (and no --variant)")
    return "sim", args.arm


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--expect-sha256", default=None, help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    setp = argparse.ArgumentParser(add_help=False)
    setp.add_argument("--set", required=True, choices=SETS)
    setp.add_argument("--variant", choices=VARIANTS)
    setp.add_argument("--arm", choices=ARMS)
    sub.add_parser("preflight", parents=[common])
    sub.add_parser("boxes", parents=[common, setp])
    c = sub.add_parser("coverage", parents=[common])
    c.add_argument("--arm", required=True, choices=ARMS)
    c.add_argument("--limit", type=int, default=None, help="first N val samples per class (default: all)")
    c.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 2)))
    m = sub.add_parser("masks", parents=[common, setp])
    m.add_argument("--workers", type=int, default=8)
    f = sub.add_parser("features", parents=[common, setp])
    f.add_argument("--device", default=None, help="default: the device of the original feature set")
    f.add_argument("--batch-size", type=int, default=64)
    f.add_argument("--num-workers", type=int, default=8)
    sub.add_parser("predict", parents=[common, setp])
    sub.add_parser("analyse", parents=[common])
    r = sub.add_parser("run-all")
    r.add_argument("--confirm-sha256", required=True)
    a = ap.parse_args(argv)
    if a.cmd != "features":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"     # CPU only (protocol rule 7); before torch can start
    if a.cmd == "run-all":
        return run_all(a.confirm_sha256)
    guarded = a.cmd == "analyse" or (a.cmd in GUARDED_REAL_CMDS and getattr(a, "set", None) == "real")
    if guarded and a.expect_sha256 is None:                        # decision 21, before anything is read
        print("refused: '%s' %sneeds --expect-sha256 equal to the sha256 of %s; nothing was read"
              % (a.cmd, "on the real crops " if a.cmd != "analyse" else "", rel(SCRIPT)))
        return 2
    if a.expect_sha256 is not None and a.expect_sha256.strip().lower() != sha256_file(SCRIPT):
        print("refused: --expect-sha256 is not the sha256 of %s (the file changed during the run, or another sha256 "
              "was given); nothing was read" % rel(SCRIPT))
        return 2
    if a.cmd == "preflight":
        print("[preflight] %d frozen inputs verified; nothing was written" % len(preflight()))
    elif a.cmd == "boxes":
        run_boxes(*_set_key(a))
    elif a.cmd == "coverage":
        run_coverage(a.arm, a.limit, a.workers)
    elif a.cmd == "masks":
        run_masks(*_set_key(a), workers=a.workers)
    elif a.cmd == "features":
        run_features(*_set_key(a), device=a.device, batch_size=a.batch_size, num_workers=a.num_workers)
    elif a.cmd == "predict":
        run_predict(*_set_key(a))
    elif a.cmd == "analyse":
        analyse()
    return 0


if __name__ == "__main__":
    sys.exit(main())
