"""test_posthoc_kat1.py -- CMP 728: tests of posthoc_kat1.py (E4, E5, E7; protocol Section 27). Plain asserts, no
test framework, CPU only.

Run: CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 python -B scripts/cmp728/test_posthoc_kat1.py

Synthetic data everywhere, except read-only checks on the registered inputs that compute no outcome:
- the frozen-input hashes (with the Kat_1 summary anchor) and the reproduction check on the frozen Kat_1 predictions
  (eps = 1/3 gives the registered answers and eps = 0 the restricted ones, crop by crop); it prints only that the
  check passed, how many crop answers it compared and for how many scored columns the key letter and the footprint
  disagree (label-free geometry);
- the footprint types of the frozen sheet (label-free geometry);
- the geometry check of the context experiment's real boxes files against the manifest (skipped while the boxes are
  absent) and the 'preflight' command, which must pass or refuse for a stated reason (the freeze record of the
  context experiment's code does not exist yet, or the boxes were not written by the frozen code); no width share is
  printed;
- the run-all guard with a wrong sha256 (it must refuse before reading anything).
No image is opened, nothing is written outside a temporary folder (removed at the end), and no Kat_2 value is read:
the synthetic sandbox puts unparseable 'poison' values in its Kat_2 rows to prove that they are skipped unread.
Covers:
- the shared modules are their frozen versions; the module's source names no sealed path and imports no model, image,
  network or extra statistics library; the frozen inputs include the Kat_1 summary anchor with its pinned sha256 and,
  once its freeze record exists, context_ablation.py (refused with a clear message before);
- the record helpers: what the result carries from a boxes record (counts and short notes; no list and no text
  naming a column) and the freeze-record reader (comments, separators, backslashes, a './' prefix, a bad sha256);
- E4: the majority rule and every tie case (concrete wins a tie only when it is tied; 'no state' votes); the mean and
  most-confident rules in exact arithmetic under both decisions (registered: lowest index on a tie; restricted, as
  D29 reads: summed p_formwork against summed p_concrete with ties to formwork, and the largest raw
  max(p_formwork, p_concrete)); the reviewer's three-view example where the literal and the renormalised readings
  differ; a column without any formwork or concrete probability; a difference below float resolution is not a tie;
  the ties of every rule counted; the renormalised extras; the exact independence benchmark against its closed form;
- E5: on float32 probabilities written as '%.9g' (as train_head.py writes them), with exact ties and zeros:
  eps = 1/3 equals the float32 argmax (first maximum) and eps = 0 equals restrict_classes.py's rule; the starter_bars
  answers are nested in eps; a non-starter_bars answer is always the formwork/concrete argmax; eps* is the exact
  threshold; floats and out-of-range eps are refused;
- E7: Newton-Raphson against a known synthetic model (within 4 standard errors; score equations; negative definite
  Hessian), binomial pooling equals the Bernoulli rows, weights equal duplicated rows (zero weight = row dropped),
  agreement with statsmodels' GLM (when importable, test only), the statuses no_data, no_variation,
  rank_deficient and separated (by type and by width), and a failed line search (converged only at a zero gradient);
  the conservative upper end over all draws (+inf for a draw without a fit) against numpy's percentile and its order
  statistics; the E7-a reading on it; footprint ratios and the geometric type (the frozen sheet: only one key
  disagrees with its footprint);
- bootstrap: the weights are score.bootstrap_column_draws; share draws equal a brute-force recomputation of the
  resampled crops; differences are paired draw by draw; a weighted refit equals the fit of the resampled rows;
- the three studies on a synthetic variant against brute-force recomputations (E4 shares, ties and every fusion rule
  including the extras; E5 at 1/3 and 0 against E4's single views; E7 with both types against direct fits and the
  reading against a recomputed conservative upper end), the reproduction check and its refusal of a tampered answer;
- an end-to-end sandbox (synthetic manifest, tours, labels, predictions, restricted predictions, boxes files with
  their records and a freeze record of the context code, with Kat_2 rows): the written JSON and markdown (no column
  id, no protocol code in any table line, the box-offset count carried into the limits), write-once outputs, Kat_2
  rows never read (poison, and identical results without them), the anchor to the registered Kat_1 summary (an
  independent re-implementation of final_kat1_summary.py's shares, intervals and counts must agree; a changed count,
  interval or sha256 is refused; an absent anchor is refused when required), the boxes refusals (geometry, a missing
  or inconsistent record, another context_ablation.py, a missing or incomplete freeze record of that code, bytes that
  differ from run-all's stamps), the frozen check on non-registered paths, run-all's sha256 guard, its refusals
  before any stamp, its stamps, and the stamps passed into the analysis (boxes rewritten after stamping are refused).
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # CPU only

import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections import Counter  # noqa: E402
from dataclasses import replace  # noqa: E402
from fractions import Fraction  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import posthoc_kat1 as PH  # noqa: E402
import score as S  # noqa: E402

CLASSES = PH.CLASSES
SB, FW, CO, NOP = PH.SB, PH.FW, PH.CO, PH.NO_PRED
TMP = None                                          # temporary folder of this run (set in main)
KAT1_S = ["1d_S9001", "1d_S9002", "1d_S9003", "1d_S9021@42"]       # S9021@42: an S key with a wall-shaped footprint
KAT1_C = ["1d_C78", "1d_C79", "1d_C80", "1d_C81"]
KAT2 = ["2d_S9001", "2d_C78", "2d_S9002"]
GEOM_WALLS = set(KAT1_C) | {"1d_S9021@42"}                          # the footprint types of the synthetic columns
SANDBOX_CTX_SHA = "c7" * 32                                         # the sandbox's 'frozen' context_ablation.py
NOISE_OFFSET = {"n": 24, "n_some_true_box_outside_dilated_box": 5,
                "edge_offset_px": {"n_any_edge_above_dilation": 7, "n_horizontal_edge_above_dilation": 4,
                                   "dilation_px": 11.52}}
BOX_HEADER = ["id", "set", "variant_or_arm", "window", "scale", "box_frame", "box_crop", "box_px", "dil_px",
              "box_area_share", "dil_area_share", "orig_path", "orig_sha256", "floor", "tour", "column_id",
              "view_item", "frame", "noise_dx", "noise_dy", "noise_dpsi_deg"]
POISON = ["POISON", "x", "x", "x"]
CODE_RE = re.compile(r"\b(D\d{1,3}|E\d(-[a-z])?)\b")                # protocol codes that table text must not carry


# ------------------------------------------------------------------------------------------------ helpers
def expect_exit(fn, *args, contains=None, **kw) -> str:
    try:
        fn(*args, **kw)
    except SystemExit as e:
        msg = str(e)
        if contains is not None:
            assert contains in msg, msg
        return msg
    raise AssertionError("expected SystemExit from %s" % getattr(fn, "__name__", fn))


def expect_error(exc, fn, *args, **kw) -> None:
    try:
        fn(*args, **kw)
    except exc:
        return
    raise AssertionError("expected %s from %s" % (exc.__name__, getattr(fn, "__name__", fn)))


def expit(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def written(p32) -> tuple:
    """A float32 probability vector as train_head.py writes it ('%.9g') and a reader parses it."""
    return tuple(float(format(float(v), ".9g")) for v in p32)


def softmax32(z) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    e = np.exp(z - z.max())
    return (e / e.sum()).astype(np.float32)


def restricted_answer(p) -> str:
    return "formwork" if p[FW] >= p[CO] else "concrete"


def write_csv(path, header, rows) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def write_json(path, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def write_text(path, text) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


# ------------------------------------------------------------------------------------------------ module and source
def test_frozen_and_source():
    code = PH.freeze_record("code")
    for p in PH.CODE_FILES:
        assert PH.sha256_file(os.path.join(PH.ROOT, p)) == code[p], p
    src = open(PH.SCRIPT, encoding="utf-8").read()
    for hint in ("CLOSED_KEYS", "closed_labels", "closed_scores", "KEY_DIR", "p2_student", "visit2",
                 "main_finding/closed", "devkat1", "label_source_kat1", "closed-page-1", "closed_page_2"):
        assert hint not in src, hint
    for imp in ("import torch", "import cv2", "import PIL", "from PIL", "imread", "imdecode", "ollama", "urllib",
                "import requests", "import subprocess", "import features", "import train_head",
                "import vlm_baseline", "import context_ablation", "import scipy", "import sklearn",
                "import statsmodels"):
        assert imp not in src, imp
    assert PH.CLASSES == ("starter_bars", "formwork", "concrete") and PH.NO_PRED == 3
    assert PH.FLOOR_CODE == "1d" and (PH.OUT_W, PH.OUT_H) == (576, 768)
    assert [PH.eps_key(e) for e in PH.EPS_GRID] == ["1/3", "1/10", "3/100", "1/100", "1/1000", "0"]
    assert PH.EPS_GRID[0] == Fraction(1, 3) and PH.EPS_GRID[-1] == 0
    assert (PH.Paths().n_columns, PH.Paths().n_crops) == (50, 150)
    default_boxes = PH.Paths().boxes_for("noise").replace("\\", "/")
    assert default_boxes.endswith("work/out/cmp728/ctx_ablation/boxes/real_noise.csv"), default_boxes
    assert PH.boxes_record_path(default_boxes).endswith("ctx_ablation/boxes/real_noise.json")
    assert PH.FUSIONS == ("majority", "mean_prob", "most_confident")
    assert PH.EXTRA_FUSIONS == ("mean_prob_renormalised", "most_confident_renormalised")
    assert PH.INTERVAL_HI == 97.5 and PH.WALL_RATIO == 4.0
    # the anchor and the context experiment's code are pinned
    assert PH.FINAL_SUMMARY_SHA256 == "33778d175f383218f55ccf41e9b33eaec7359338129de96b6fef1cac72c5ec41"
    assert PH.CTX_SCRIPT == "scripts/cmp728/context_ablation.py"
    assert PH.CTX_RECORD.replace("\\", "/").endswith("work/out/cmp728/freeze/ctx_ablation_code.sha256")
    assert PH.Paths().boxes_record == PH.CTX_RECORD and PH.Paths().final_summary == PH.FINAL_SUMMARY
    want = PH.frozen_inputs(boxes_code=False)
    assert want[PH.rel(PH.FINAL_SUMMARY)] == PH.FINAL_SUMMARY_SHA256 and PH.CTX_SCRIPT not in want
    assert len(want) == len(PH.CODE_FILES) + 4 + 2 * 2 * 10
    if os.path.isfile(PH.CTX_RECORD):
        full = PH.frozen_inputs()
        assert full[PH.CTX_SCRIPT] == PH.read_record(PH.CTX_RECORD)[PH.CTX_SCRIPT] and len(full) == len(want) + 1
    else:
        expect_exit(PH.frozen_inputs, contains="does not exist yet")
        expect_exit(PH.check_frozen, contains="does not exist yet")
        expect_exit(PH.boxes_code_sha256, contains="does not exist yet")


def test_record_helpers():
    # what the result carries from a boxes record: counts and short notes, never a list or a text naming a column
    rec = {"n": 150, "offset": "none", "note": "the zero variant is cut from the zero-noise pose",
           "definition": "an edge of 1d_S9001", "per_crop": [1, 2, 3], "bad": float("nan"), "flag": True,
           "label": "x", "edge_offset_px": {"n_any_edge_above_dilation": 49, "dilation_px": 11.52, "ids": ["1d_C78"]}}
    assert PH._carry(rec) == {"n": 150, "offset": "none", "note": "the zero variant is cut from the zero-noise pose",
                              "bad": None, "flag": True,
                              "edge_offset_px": {"n_any_edge_above_dilation": 49, "dilation_px": 11.52}}
    assert PH._carry({"1d_S9001": {"n": 1}, "n": 2}) == {"n": 2}    # a key naming a column id is dropped
    # freeze records: comments, '*' or two-space separators, backslashes and './' prefixes
    path = os.path.join(TMP, "records", "record.sha256")
    write_text(path, "# comment\n%s *scripts/cmp728/a.py\n%s  ./scripts/cmp728/b.py\n%s *scripts\\cmp728\\c.py\n"
               % ("A" * 64, "b" * 64, "c" * 64))
    assert PH.read_record(path) == {"scripts/cmp728/a.py": "a" * 64, "scripts/cmp728/b.py": "b" * 64,
                                    "scripts/cmp728/c.py": "c" * 64}
    write_text(path, "# the context experiment's code\n%s *%s\n" % ("d" * 64, PH.CTX_SCRIPT))
    assert PH.boxes_code_sha256(path) == "d" * 64
    write_text(path, "nothex *%s\n" % PH.CTX_SCRIPT)
    expect_exit(PH.boxes_code_sha256, path, contains="does not record")
    expect_exit(PH.boxes_code_sha256, os.path.join(TMP, "records", "absent.sha256"), contains="does not exist yet")


# ------------------------------------------------------------------------------------------------ E4 rules
def test_majority_and_ties():
    cases = [([CO, CO, CO], (CO, False)), ([SB, SB, CO], (SB, False)), ([CO, CO, SB], (CO, False)),
             ([SB, FW, CO], (CO, True)), ([SB, FW], (SB, True)), ([FW, NOP], (FW, True)),
             ([NOP, NOP, CO], (NOP, False)), ([NOP, CO], (CO, True)), ([NOP], (NOP, False)),
             ([SB, SB, FW, FW, CO], (SB, True)), ([SB, SB, CO, CO, FW], (CO, True)), ([FW, FW, FW], (FW, False)),
             ([FW, SB, SB], (SB, False)), ([NOP, SB, FW], (SB, True)), ([CO], (CO, False))]
    for answers, want in cases:
        assert PH.majority(answers) == want, (answers, PH.majority(answers), want)
        assert PH.majority(list(reversed(answers))) == want, answers
    expect_error(ValueError, PH.majority, [])
    expect_error(ValueError, PH.majority, [4])
    expect_error(ValueError, PH.majority, [-1])


def test_fusion_rules():
    F = Fraction
    # the registered mean-probability rule: exact column sums, the lowest index on a tie, the tie reported
    assert PH.mean_decision([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7], [0.2, 0.2, 0.6]]) == (CO, False)
    assert PH.mean_decision([[0.5, 0.5, 0.0]]) == (SB, True)
    assert PH.mean_decision([[0.1, 0.45, 0.45]]) == (FW, True)
    assert PH.mean_decision([[0.375, 0.375, 0.25]] * 3) == (SB, True)
    assert PH.mean_decision([[0.2, 0.3, 0.5], [0.4, 0.3, 0.3]]) == (CO, False)
    # exact sums: a difference below float resolution is not a tie
    rows = [(0.0, 0.5, 0.5), (1.0, 0.0, 1e-17)]
    assert 0.5 + 1e-17 == 0.5                                       # a float sum would call this a tie
    assert PH.mean_decision(rows, (FW, CO)) == (CO, False)
    # the restricted rules read D29 literally (the reviewer's three-view example)
    views = [(0.98, 0.019, 0.001), (0.10, 0.40, 0.50), (0.05, 0.30, 0.65)]
    answers = [FW if v[FW] >= v[CO] else CO for v in views]
    assert answers == [FW, CO, CO]
    dec = PH.column_decisions(views, answers, "restricted")
    assert dec["mean_prob"] == (CO, False)                          # summed 0.719 against 1.151
    assert dec["most_confident"] == (CO, False)                     # the view with p_concrete 0.65
    assert dec["mean_prob_renormalised"] == (FW, False)             # (0.95 + 0.444 + 0.316) / 3 = 0.57
    assert dec["most_confident_renormalised"] == (FW, False)        # 0.019 / 0.02 = 0.95
    assert set(dec) == set(PH.FUSIONS[1:] + PH.EXTRA_FUSIONS)
    reg = PH.column_decisions(views, [SB, CO, CO], "registered")
    assert reg == {"mean_prob": (CO, False), "most_confident": (SB, False)}
    # no formwork or concrete probability at all: the restricted mean ties to formwork (counted); argmax of
    # (0, 0, 0) would have said starter_bars
    zero = [(1.0, 0.0, 0.0)] * 3
    dec = PH.column_decisions(zero, [FW, FW, FW], "restricted")
    assert dec["mean_prob"] == (FW, True) and dec["mean_prob_renormalised"] == (FW, True)
    assert dec["most_confident"] == (FW, False) and dec["most_confident_renormalised"] == (FW, False)
    assert PH.mean_decision([(0.2, 0.4, 0.4)], (FW, CO)) == (FW, True)
    assert PH.mean_decision([(0.2, 0.5, 0.3), (0.1, 0.3, 0.6)], (FW, CO)) == (CO, False)
    # most-confident crop ties: equal answers are no tie; different answers follow the majority's tie rule
    assert PH.most_confident([0.9, 0.8], [SB, CO]) == (SB, False)
    assert PH.most_confident([0.7, 0.7], [CO, CO]) == (CO, False)
    assert PH.most_confident([0.7, 0.7], [SB, CO]) == (CO, True)
    assert PH.most_confident([0.7, 0.7], [SB, FW]) == (SB, True)
    assert PH.most_confident([0.7, 0.7, 0.6], [SB, FW, SB]) == (SB, True)
    assert PH.most_confident([F(1, 3), F(1, 3)], [FW, CO]) == (CO, True)
    for bad in (([0.5], [SB, CO]), ([], [])):
        expect_error(ValueError, PH.most_confident, *bad)
    expect_error(ValueError, PH.mean_decision, [])
    expect_error(ValueError, PH.column_decisions, views, answers, "other")
    expect_error(ValueError, PH.column_decisions, views, answers[:2], "restricted")
    # the renormalised posterior, exactly
    assert PH.renormalised((0.9, 0.05, 0.05)) == (0, F(1, 2), F(1, 2))
    assert PH.renormalised((1.0, 0.0, 0.0)) == (0, F(1, 2), F(1, 2))
    q = PH.exact_probs((0.2, 0.2, 0.6))
    assert PH.renormalised((0.2, 0.2, 0.6)) == (0, q[1] / (q[1] + q[2]), q[2] / (q[1] + q[2]))
    # the rules each model gets
    assert PH.fusions_for(PH.VLM, "restricted") == ("majority",) == PH.fusions_for(PH.VLM, "registered")
    assert PH.fusions_for("plain", "registered") == PH.FUSIONS
    assert PH.fusions_for("clutter", "restricted") == PH.FUSIONS + PH.EXTRA_FUSIONS
    # random columns: the restricted rules against a direct implementation on Fractions
    rng = np.random.default_rng(4)
    for _ in range(300):
        n = int(rng.integers(1, 4))
        ps = [written(softmax32(rng.normal(0, 2, 3))) for _ in range(n)]
        if rng.random() < 0.2:
            ps = [ps[0]] * n                                        # repeated views make ties
        ans = [FW if p[FW] >= p[CO] else CO for p in ps]
        d = PH.column_decisions(ps, ans, "restricted")
        fw = sum(F(p[FW]) for p in ps)
        co = sum(F(p[CO]) for p in ps)
        assert d["mean_prob"] == ((FW if fw >= co else CO), fw == co)
        conf = [max(F(p[FW]), F(p[CO])) for p in ps]
        top = [ans[i] for i in range(n) if conf[i] == max(conf)]
        want = top[0] if len(set(top)) == 1 else CO
        assert d["most_confident"] == (want, len(set(top)) > 1)


def closed_form_benchmark(pi) -> Fraction:
    """Three crops, majority with ties to concrete: not concrete iff no concrete answer, or exactly one and the other
    two agree."""
    pc = pi[CO]
    return (1 - pc) ** 3 + 3 * pc * sum(pi[o] ** 2 for o in range(4) if o != CO)


def test_independence_benchmark():
    rng = np.random.default_rng(3)
    for _ in range(20):
        counts = Counter({o: int(rng.integers(0, 9)) for o in range(4)})
        if sum(counts.values()) == 0:
            continue
        tot = sum(counts.values())
        pi = [Fraction(counts[o], tot) for o in range(4)]
        assert PH.independence_benchmark(counts, [3, 3, 3]) == closed_form_benchmark(pi)
    # one crop per column: the benchmark is the single-view not-concrete share
    counts = Counter({SB: 2, FW: 1, CO: 5, NOP: 2})
    assert PH.independence_benchmark(counts, [1, 1]) == Fraction(5, 10)
    # mixed column sizes: the mean over the columns
    two = PH.independence_benchmark(counts, [2])
    three = PH.independence_benchmark(counts, [3])
    assert PH.independence_benchmark(counts, [2, 3, 3]) == (two + 2 * three) / 3
    expect_error(ValueError, PH.independence_benchmark, Counter(), [3])
    expect_exit(PH.independence_benchmark, counts, [PH.MAX_ENUM_CROPS + 1])


# ------------------------------------------------------------------------------------------------ E5 rules
def test_prior_limits_and_eps_star():
    rng = np.random.default_rng(20261129)
    vecs = []
    for alpha in ([0.3, 0.3, 0.3], [1, 1, 1], [5, 1, 1], [1, 5, 5], [0.05, 0.05, 0.05]):
        vecs += list(rng.dirichlet(alpha, size=400))
    special = [(0.375, 0.375, 0.25), (0.25, 0.375, 0.375), (0.375, 0.25, 0.375), (1 / 3, 1 / 3, 1 / 3),
               (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.5, 0.25, 0.25), (0.0, 0.5, 0.5),
               (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.9, 0.06, 0.04)]
    vecs += [np.array(s) for s in special]
    n_sb = Counter()
    n_ties = 0
    for v in vecs:
        p32 = np.asarray(v, dtype=np.float32)
        p = written(p32)
        assert tuple(np.float32(x) for x in p) == tuple(p32)            # '%.9g' round-trips float32
        reg = int(np.argmax(p32))                                      # train_head: first maximum of the float32
        res = FW if p[FW] >= p[CO] else CO                             # restrict_classes.py
        n_ties += len(set(p32.tolist())) < 3
        assert PH.prior_decision(p, PH.ONE_THIRD) == reg
        assert PH.prior_decision(p, 0) == res
        assert PH.prior_decision(PH.exact_probs(p), PH.ONE_THIRD) == reg
        prev = None
        for eps in PH.EPS_GRID:
            d = PH.prior_decision(p, eps)
            if d != SB:
                assert d == res                  # equal priors on formwork and concrete
            if eps > 0:
                assert (d == SB) == (eps >= PH.eps_star(p))
            if prev is not None and prev != SB:
                assert d != SB                   # nested: an answer that left starter_bars does not come back
            prev = d
            n_sb[PH.eps_key(eps)] += d == SB
        for num in rng.integers(1, 10 ** 6, size=3):
            eps = Fraction(int(num), 10 ** 6)
            assert (PH.prior_decision(p, eps) == SB) == (eps >= PH.eps_star(p))
        assert (reg == SB) == (PH.eps_star(p) <= PH.ONE_THIRD)
    assert n_ties >= 8
    counts = [n_sb[PH.eps_key(e)] for e in PH.EPS_GRID]
    assert counts == sorted(counts, reverse=True) and counts[-1] == 0 and counts[0] > counts[3] > 0, counts
    p = (0.9, 0.06, 0.04)
    assert PH.eps_star(p) == Fraction(0.06) / (2 * Fraction(0.9) + Fraction(0.06))
    assert PH.prior_decision(p, Fraction(1, 10)) == SB and PH.prior_decision(p, Fraction(3, 100)) == FW
    assert PH.eps_star((1.0, 0.0, 0.0)) == 0 and PH.eps_star((0.0, 0.3, 0.7)) == 1
    for bad in (0.1, True, "1/3", None):
        expect_error(TypeError, PH.prior_decision, p, bad)
    for bad in (Fraction(1), Fraction(-1, 10), 1, Fraction(3, 2)):
        expect_error(ValueError, PH.prior_decision, p, bad)
    expect_error(ValueError, PH.eps_star, (0.0, 0.0, 0.0))


# ------------------------------------------------------------------------------------------------ E7 fit
def known_data(rng, n, beta, trials=3):
    x = rng.uniform(0.08, 0.36, n)
    t = (rng.random(n) < 0.48).astype(np.float64)
    X = np.column_stack([np.ones(n), x, t])
    m = np.full(n, float(trials))
    k = rng.binomial(trials, expit(X @ np.asarray(beta))).astype(np.float64)
    return X, k, m


def test_logistic_known_model():
    rng = np.random.default_rng(7)
    beta = np.array([1.2, -9.0, 0.8])
    X, k, m = known_data(rng, 6000, beta)
    f = PH.fit_logistic(X, k, m)
    assert f.status == "converged", f.status
    p = expit(X @ f.beta)
    g = X.T @ (k - m * p)
    assert np.max(np.abs(g)) < 1e-6, g
    H = X.T @ (X * (m * p * (1 - p))[:, None])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    assert np.all(np.abs(f.beta - beta) < 4 * se), (f.beta, beta, se)
    assert np.all(np.linalg.eigvalsh(H) > 0)
    # the binomial pooling of the three seeds equals the 3 Bernoulli rows of each crop
    n = X.shape[0]
    rows = np.repeat(np.arange(n), 3)
    yb = (np.arange(3)[None, :] < k[:, None]).astype(np.float64).ravel()
    fb = PH.fit_logistic(X[rows], yb, np.ones(3 * n))
    assert fb.status == "converged" and np.max(np.abs(fb.beta - f.beta)) < 1e-8
    # a warm start converges to the same estimate
    fw = PH.fit_logistic(X, k, m, beta0=f.beta + 0.3)
    assert fw.status == "converged" and np.max(np.abs(fw.beta - f.beta)) < 1e-8


def test_logistic_cross_check():
    try:
        import statsmodels.api as sm                  # an independent implementation, used by this test only
    except Exception:                                 # noqa: BLE001
        print("  statsmodels is not importable; the cross-check is skipped")
        return
    rng = np.random.default_rng(3)
    X, k, m = known_data(rng, 150, [0.5, -6.0, 0.6])
    w = rng.integers(1, 4, X.shape[0]).astype(np.float64)
    f = PH.fit_logistic(X, k, m, w)
    assert f.status == "converged"
    res = sm.GLM(np.column_stack([k, m - k]), X, family=sm.families.Binomial(), freq_weights=w).fit(
        tol=1e-13, maxiter=200)
    assert np.max(np.abs(np.asarray(res.params) - f.beta)) < 1e-7, (res.params, f.beta)


def test_logistic_weights():
    rng = np.random.default_rng(5)
    X, k, m = known_data(rng, 80, [0.3, -5.0, 0.5])
    w = rng.integers(0, 4, X.shape[0])
    f = PH.fit_logistic(X, k, m, w.astype(np.float64))
    rows = np.repeat(np.arange(X.shape[0]), w)
    g = PH.fit_logistic(X[rows], k[rows], m[rows])
    assert f.status == g.status == "converged"
    assert np.max(np.abs(f.beta - g.beta)) < 1e-9
    keep = w > 0
    h = PH.fit_logistic(X[keep], k[keep], m[keep], w[keep].astype(np.float64))
    assert np.max(np.abs(h.beta - f.beta)) < 1e-9


def test_logistic_statuses():
    n = 40
    x = np.linspace(0.1, 0.35, n)
    t = np.tile([0.0, 1.0], n // 2)
    X = np.column_stack([np.ones(n), x, t])
    m = np.full(n, 3.0)
    assert PH.fit_logistic(X, np.zeros(n), m).status == "no_variation"
    assert PH.fit_logistic(X, m.copy(), m).status == "no_variation"
    k = np.where(np.arange(n) % 3 == 0, 1.0, 0.0)
    assert PH.fit_logistic(np.column_stack([np.ones(n), x, np.zeros(n)]), k, m).status == "rank_deficient"
    assert PH.fit_logistic(X, k, m, np.zeros(n)).status == "no_data"
    k_type = np.where(t == 1, 0.0, np.where(np.arange(n) % 4 == 0, 2.0, 1.0))      # walls never; columns mixed
    f = PH.fit_logistic(X, k_type, m)
    assert f.status == "separated" and f.beta[2] < -10, (f.status, f.beta)
    k_width = np.where(x < 0.2, 3.0, 0.0)                                         # complete separation by width
    f = PH.fit_logistic(X, k_width, m)
    assert f.status == "separated" and f.beta[1] < 0, (f.status, f.beta)
    rng = np.random.default_rng(1)
    k_ok = rng.binomial(3, expit(1.0 - 6.0 * x + 0.5 * t)).astype(np.float64)
    f_ok = PH.fit_logistic(X, k_ok, m)
    assert f_ok.status == "converged"
    # a line search that finds no better point: converged only where the gradient vanishes
    real = PH._loglik
    calls = {"n": 0}

    def every_step_worse(eta, kk, mm, ww):                  # the start is scored truly, every trial point far worse
        calls["n"] += 1
        return real(eta, kk, mm, ww) - (0.0 if calls["n"] == 1 else 1e6)

    try:
        PH._loglik = every_step_worse
        assert PH.fit_logistic(X, k_ok, m).status == "not_converged"
        calls["n"] = 0
        assert PH.fit_logistic(X, k_ok, m, beta0=f_ok.beta).status == "converged"
    finally:
        PH._loglik = real
    expect_error(ValueError, PH.fit_logistic, X, m + 1, m)
    expect_error(ValueError, PH.fit_logistic, X, k, m, -np.ones(n))
    expect_error(ValueError, PH.fit_logistic, X[:, :2].ravel(), k, m)


def test_conservative_upper():
    rng = np.random.default_rng(2)
    v = rng.normal(-1.0, 0.3, 1000)
    used = np.ones(1000, bool)
    assert PH.conservative_upper(v, used) == S.percentile_interval(v)[1]          # nothing excluded: the same
    # B = 1000: the 97.5th percentile interpolates the order statistics 974 and 975 (0-based), so up to 24 excluded
    # draws leave it finite and 25 make it +inf
    order = np.argsort(v)
    for n_out, finite in ((1, True), (24, True), (25, False), (500, False), (1000, False)):
        u = np.ones(1000, bool)
        u[order[:n_out]] = False                     # the lowest draws excluded: the conservative end moves up
        got = PH.conservative_upper(v, u)
        if finite:
            d = np.where(u, v, np.inf)
            assert got == float(np.percentile(d, 97.5)), (n_out, got)
            s = np.sort(d)
            assert abs(got - (s[974] + (s[975] - s[974]) * (999 * 0.975 - 974))) < 1e-12
            assert got >= S.percentile_interval(v[u])[1]          # never below the converged-draws upper end
        else:
            assert got == math.inf, (n_out, got)
    # NaN at the excluded draws (as bootstrap_logistic leaves them) gives the same value
    u = np.ones(1000, bool)
    u[order[:10]] = False
    vn = v.copy()
    vn[~u] = np.nan
    assert PH.conservative_upper(vn, u) == PH.conservative_upper(v, u)
    # a percentile exactly on an order statistic (B = 201: virtual index 195): s[195], even when s[196] is +inf
    assert 200 * (97.5 / 100.0) == 195.0
    w = rng.normal(0, 1, 201)
    o = np.argsort(w)
    u = np.ones(201, bool)
    u[o[:5]] = False
    assert PH.conservative_upper(w, u) == float(np.sort(np.where(u, w, np.inf))[195])
    u[o[5]] = False
    assert PH.conservative_upper(w, u) == math.inf
    # the reviewer's case: separated draws with very negative b1 are not random; counted as +inf they can lift the
    # upper end above 0 although every converged draw is below 0
    b1 = np.concatenate([rng.normal(-3.0, 0.5, 9700), np.full(300, np.nan)])
    used = ~np.isnan(b1)
    assert S.percentile_interval(b1[used])[1] < 0 and PH.conservative_upper(b1, used) == math.inf
    expect_error(ValueError, PH.conservative_upper, v[:5], used[:4])
    expect_error(ValueError, PH.conservative_upper, np.array([np.nan, 1.0]), np.array([True, True]))
    expect_error(ValueError, PH.conservative_upper, np.array([]), np.array([], bool))


def test_e7a_reading():
    inf = math.inf
    assert PH.e7a_reading(-1.0, [-2.0, -0.1], -0.1, "rule", 0)["verdict"] == "holds"
    assert PH.e7a_reading(-1.0, [-2.0, 0.1], 0.1, "rule", 0)["verdict"] == "does not hold"
    assert PH.e7a_reading(0.5, [-0.2, 1.0], 1.0, "rule", 0)["verdict"] == "does not hold"
    assert PH.e7a_reading(-1.0, [-2.0, 0.0], 0.0, "rule", 0)["verdict"] == "does not hold"      # strictly below 0
    assert PH.e7a_reading(None, None, inf, "rule", 3)["verdict"] == "not evaluable"
    # the converged draws alone would pass; the excluded draws (at +infinity) lift the upper end above 0
    r = PH.e7a_reading(-1.0, [-2.0, -0.5], 0.3, "rule", 400)
    assert r["verdict"] == "does not hold" and r["ci95_converged_upper_below_0"] is True
    assert r["upper_end_all_draws_below_0"] is False and r["bootstrap_draws_excluded"] == 400
    r = PH.e7a_reading(-1.0, [-2.0, -0.5], inf, "rule", 9000)
    assert r["verdict"] == "does not hold" and r["upper_end_all_draws_infinite"] and r["upper_end_all_draws"] is None
    r = PH.e7a_reading(-1.0, [-2.0, -0.5], -0.4, "rule", 7)
    assert r["verdict"] == "holds" and r["bootstrap_draws_excluded"] == 7 and r["estimate_below_0"]
    assert r["upper_end_all_draws"] == -0.4 and r["ci95_converged_draws"] == [-2.0, -0.5]
    r = PH.e7a_reading(-1.0, None, inf, "rule", 10000)                            # every draw without a fit
    assert r["verdict"] == "does not hold" and r["ci95_converged_upper_below_0"] is None
    json.dumps(PH._json_safe(r), allow_nan=False)


def test_footprint_types():
    rect = np.array([[0, 0], [2, 0], [2, 0.5], [0, 0.5]], float)
    assert abs(PH.footprint_ratio(rect) - 4.0) < 1e-12
    assert abs(PH.footprint_ratio(rect[[0, 2, 1, 3]]) - 4.0) < 1e-12            # a crossing corner order
    th = 0.3
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    assert abs(PH.footprint_ratio(rect @ rot.T + [5.0, 7.0]) - 4.0) < 1e-9
    assert abs(PH.footprint_ratio([[0, 0], [1, 0], [1, 1], [0, 1]]) - 1.0) < 1e-12
    assert abs(PH.footprint_ratio([[1.55, 0.25], [0.0, 0.25], [0.0, 0.0], [1.55, 0.0]]) - 6.2) < 1e-9
    expect_error(ValueError, PH.footprint_ratio, [[0, 0], [1, 1]])
    expect_error(ValueError, PH.footprint_ratio, [[0, 0], [0, 0], [0, 0]])
    # the frozen sheet (label-free geometry): the key letter and the footprint agree for every element but one
    log: list = []
    ids = ["1d_" + key for key in sorted(PH.site_geom.elements())]
    geo = PH.geometric_types(ids, log)
    assert len(ids) == 51 and sum(geo[c] == "C" for c in ids) == 26
    assert sorted(c for c in ids if geo[c] != PH.element_type(c)) == ["1d_S9021@42"]
    sheet = "work/out/q7/k2acc/register/sheet_k13.json"
    assert log[0]["path"] == sheet and log[0]["sha256"] == PH.freeze_record("code")[sheet]
    expect_exit(PH.geometric_types, ["1d_S9999"], [], contains="not a sheet_k13 element")
    expect_exit(PH.geometric_types, ["2d_S9001"], [], contains="does not start with")
    real = PH.site_geom.elements
    try:                                                                         # a footprint at the threshold
        PH.site_geom.elements = lambda: {"S9": {"corners": rect}}
        expect_exit(PH.geometric_types, ["1d_S9"], [], contains="too close")
    finally:
        PH.site_geom.elements = real


# ------------------------------------------------------------------------------------------------ bootstrap
def test_bootstrap_pairing():
    n, B = 7, 60
    W = PH.bootstrap_weights(n, B, 0)
    for i, idx in enumerate(S.bootstrap_column_draws(n, B, 0)):
        assert np.array_equal(W[i], np.bincount(idx, minlength=n))
    assert np.array_equal(PH.bootstrap_weights(n, 10, 0), W[:10])                # draw i does not depend on B
    rng = np.random.default_rng(1)
    sizes = rng.integers(1, 4, n)
    runs = [[rng.integers(0, 4, s) for s in sizes] for _ in range(3)]
    nums = [np.array([int(np.sum(a != CO)) for a in ans]) for ans in runs]
    dens = [np.array([len(a) for a in ans]) for ans in runs]
    sh = PH.seed_share(nums, dens, W)
    colv = [np.array([int(PH.majority(a.tolist())[0] != CO) for a in ans]) for ans in runs]
    ones = [np.ones(n, np.int64) for _ in runs]
    sc = PH.seed_share(colv, ones, W)
    for i, idx in enumerate(S.bootstrap_column_draws(n, B, 0)):
        crop_vals = [np.mean(np.array([x for j in idx for x in ans[j]]) != CO) for ans in runs]
        col_vals = [np.mean([PH.majority(ans[j].tolist())[0] != CO for j in idx]) for ans in runs]
        assert abs(sh["draws"][i] - np.mean(crop_vals)) < 1e-12
        assert abs(sc["draws"][i] - np.mean(col_vals)) < 1e-12
    assert sh["point"] == sum((Fraction(int(a.sum()), int(b.sum())) for a, b in zip(nums, dens)), Fraction(0)) / 3
    d = PH.paired(sc, sh)
    diffs = sc["draws"] - sh["draws"]
    diffs = np.where(np.abs(diffs) < S.SNAP, 0.0, diffs)
    assert d["ci95"] == S.percentile_interval(diffs) and d["point"] == sc["point"] - sh["point"]
    assert d["share_draws_le_0"] == float(np.mean(diffs <= 0)) and d["share_draws_ge_0"] == float(np.mean(diffs >= 0))
    z = PH.paired(sh, sh)
    assert z["ci95"] == [0.0, 0.0] and z["point"] == 0 and z["share_draws_le_0"] == 1.0
    # E7: a weighted refit equals the fit of the explicitly resampled rows
    nc, per = 30, 3
    X, k, m = known_data(np.random.default_rng(9), nc * per, [0.8, -7.0, 0.6])
    col_index = np.repeat(np.arange(nc), per)
    W30 = PH.bootstrap_weights(nc, 4, 0)
    draws, status = PH.bootstrap_logistic(X, k, m, col_index, W30)
    assert sum(status.values()) == 4
    for i, idx in enumerate(S.bootstrap_column_draws(nc, 4, 0)):
        rows = np.concatenate([np.flatnonzero(col_index == j) for j in idx])
        f = PH.fit_logistic(X[rows], k[rows], m[rows])
        if f.status == "converged":
            assert np.max(np.abs(draws[i] - f.beta)) < 1e-8
        else:
            assert np.all(np.isnan(draws[i]))


# ------------------------------------------------------------------------------------------------ synthetic world
def make_world(seed: int = 5, drop_kat2: bool = False) -> dict:
    """A small synthetic Kat_1 (8 columns x 3 tours) plus Kat_2 rows, both variants; the same seed gives the same
    Kat_1 content whatever drop_kat2 says (it only changes what is written)."""
    rng = np.random.default_rng(seed)
    cols1 = KAT1_S + KAT1_C
    allcols = cols1 + KAT2
    base = {(cid, fr): {"ws": float(rng.uniform(0.10, 0.36)), "x0": int(rng.integers(300, 1200)),
                        "y0": int(rng.integers(-60, 1))} for cid in allcols for fr in range(2)}
    choice = {(cid, t): int(rng.integers(0, 2)) for cid in allcols for t in range(3)}
    crops = []
    for variant in PH.VARIANTS:
        for floor, cols in (("Kat_1", cols1), ("Kat_2", KAT2)):
            for t in range(3):
                for cid in cols:
                    fr = choice[(cid, t)]
                    b = base[(cid, fr)]
                    zero = variant == "zero"
                    dx = 0 if zero else int(rng.integers(-6, 7))
                    ws = b["ws"] if zero else b["ws"] * float(rng.uniform(0.98, 1.02))
                    crop_id = "%s_%s_tour%d" % (variant, cid, t)
                    image = ("zero", cid, fr) if zero else (variant, crop_id)
                    crops.append({"crop_id": crop_id, "variant": variant, "floor": floor, "tour": str(t),
                                  "column_id": cid, "frame": "%s_f%d.jpg" % (cid, fr), "image": image, "ws": ws,
                                  "window": (b["x0"] + dx, b["y0"], b["x0"] + dx + 639, b["y0"] + 852),
                                  "noise": (0.0, 0.0, 0.0) if zero else (0.01 * dx, -0.002 * dx, 0.003 * dx),
                                  "sha256": hashlib.sha256(repr(image).encode()).hexdigest()})
    bias = {"plain": (1.0, -11.0), "appearance": (-2.0, -4.0), "clutter": (0.0, -8.0)}
    probs = {}
    for c in crops:
        for arm in PH.ARMS:
            for s in PH.SEEDS:
                key = (c["image"], arm, s)
                if key in probs:
                    continue
                a, bw = bias[arm]
                z = [a + bw * (c["ws"] - 0.2) + rng.normal(0, 1.2), rng.normal(-1.0, 1.0), rng.normal(0.5, 1.0)]
                probs[key] = softmax32(z)
    # a few exact ties in written float32 values (registered: first maximum; restricted: formwork)
    k1 = [c for c in crops if c["floor"] == "Kat_1" and c["variant"] == "noise"]
    probs[(k1[0]["image"], "plain", 0)] = np.array([0.375, 0.375, 0.25], np.float32)
    probs[(k1[1]["image"], "clutter", 1)] = np.array([0.25, 0.375, 0.375], np.float32)
    probs[(k1[2]["image"], "appearance", 2)] = np.array([0.5, 0.25, 0.25], np.float32)
    # fusion cases (noise variant): the reviewer's three views (plain seed 0), a column without any formwork or
    # concrete probability (clutter seed 2) and an exact registered mean tie (appearance seed 1)
    by_view = {(c["column_id"], c["tour"]): c for c in k1}
    for t, p in enumerate([(0.98, 0.019, 0.001), (0.10, 0.40, 0.50), (0.05, 0.30, 0.65)]):
        probs[(by_view[("1d_S9002", str(t))]["image"], "plain", 0)] = np.array(p, np.float32)
    for t in range(3):
        probs[(by_view[("1d_C79", str(t))]["image"], "clutter", 2)] = np.array([1.0, 0.0, 0.0], np.float32)
        probs[(by_view[("1d_C80", str(t))]["image"], "appearance", 1)] = np.array([0.375, 0.375, 0.25], np.float32)
    vlm = {}
    for i, c in enumerate(crops):
        if c["image"] in vlm:
            continue
        r = rng.random()
        vlm[c["image"]] = "concrete" if r < 0.7 else ("formwork" if r < 0.85 else
                                                      ("starter_bars" if r < 0.95 else "invalid"))
    return {"crops": crops, "probs": probs, "vlm": vlm, "drop_kat2": drop_kat2}


def world_variant_data(world: dict, variant: str) -> PH.VariantData:
    """The VariantData the loader would build from the world's files (no I/O)."""
    crops = [c for c in world["crops"] if c["variant"] == variant and c["floor"] == "Kat_1"]
    cols = sorted({("Kat_1", c["column_id"]) for c in crops})
    colcrops = {col: [c["crop_id"] for c in crops if c["column_id"] == col[1]] for col in cols}
    crop_column = {cid: col for col in cols for cid in colcrops[col]}
    rows = {c["crop_id"]: {"floor": "Kat_1", "column_id": c["column_id"], "tour": c["tour"], "variant": variant,
                           "frame": c["frame"], "sha256": c["sha256"]} for c in crops}
    registered, restricted = {}, {}
    for arm in PH.ARMS:
        for s in PH.SEEDS:
            pr = {c["crop_id"]: written(world["probs"][(c["image"], arm, s)]) for c in crops}
            pred = {cid: CLASSES[int(np.argmax(world["probs"][(c["image"], arm, s)]))]
                    for c in crops for cid in [c["crop_id"]]}
            registered[(arm, s)] = PH.Run(arm, s, "synthetic", "0" * 64, pred, pr)
            restricted[(arm, s)] = PH.Run(arm, s, "synthetic", "1" * 64,
                                          {cid: restricted_answer(p) for cid, p in pr.items()}, dict(pr))
    vpred = {c["crop_id"]: world["vlm"][c["image"]] for c in crops}
    registered[(PH.VLM, 0)] = PH.Run(PH.VLM, 0, "synthetic", "2" * 64, vpred, None)
    restricted[(PH.VLM, 0)] = PH.Run(PH.VLM, 0, "synthetic", "2" * 64, dict(vpred), None)
    is_wall = {c["crop_id"]: int(c["column_id"].split("_", 1)[1][0] == "C") for c in crops}
    is_wall_geom = {c["crop_id"]: int(c["column_id"] in GEOM_WALLS) for c in crops}
    width = {c["crop_id"]: c["ws"] for c in crops}
    return PH.VariantData(variant, cols, colcrops, crop_column, rows, registered, restricted, is_wall, is_wall_geom,
                          width, {"path": "synthetic", "sha256": "", "n_rows": len(crops), "box_offset": None,
                                  "script_sha256_equals_frozen": True}, {"Kat_1": {}})


def brute_e4(data: PH.VariantData, model: str, rule: str) -> dict:
    """An independent recomputation of E4 (labels as strings, plain loops, exact sums)."""
    names = CLASSES + ("none",)
    seeds = PH.MODEL_SEEDS[model]
    runs = data.registered if rule == "registered" else data.restricted
    keys = ["majority", "pess", "mean_prob", "most_confident", "mean_prob_renormalised", "most_confident_renormalised"]
    out = {"single": [], **{k: [] for k in keys}}
    ties = Counter()

    def pick_mean(vals, cand):
        tot = {c: sum((v[c] for v in vals), Fraction(0)) for c in cand}
        win = [c for c in cand if tot[c] == max(tot.values())]
        return CLASSES[win[0]], len(win) > 1

    for s in seeds:
        run = runs[(model, s)]
        n_nc = n_all = 0
        col = Counter()
        for c in data.columns:
            ids = data.column_crops[c]
            lab = [run.pred[i] if run.pred[i] in CLASSES else "none" for i in ids]
            n_nc += sum(x != "concrete" for x in lab)
            n_all += len(lab)
            votes = Counter(lab)
            top = max(votes.values())
            win = sorted((x for x in votes if votes[x] == top), key=names.index)
            tie = len(win) > 1
            ties["majority"] += tie
            dec = win[0] if not tie else ("concrete" if "concrete" in win else win[0])
            col["majority"] += dec != "concrete"
            col["pess"] += dec != "concrete" or tie
            if run.prob is None:
                continue

            def pick_conf(conf):
                cands = sorted({lab[j] for j in range(len(ids)) if conf[j] == max(conf)}, key=names.index)
                return (cands[0] if len(cands) == 1 else ("concrete" if "concrete" in cands else cands[0])), \
                    len(cands) > 1

            P = [[Fraction(x) for x in run.prob[i]] for i in ids]
            if rule == "registered":
                got = {"mean_prob": pick_mean(P, [0, 1, 2]), "most_confident": pick_conf([max(p) for p in P])}
            else:
                R = [[Fraction(0), p[1] / (p[1] + p[2]), p[2] / (p[1] + p[2])] if p[1] + p[2] > 0
                     else [Fraction(0), Fraction(1, 2), Fraction(1, 2)] for p in P]
                got = {"mean_prob": pick_mean(P, [1, 2]), "most_confident": pick_conf([max(p[1], p[2]) for p in P]),
                       "mean_prob_renormalised": pick_mean(R, [1, 2]),
                       "most_confident_renormalised": pick_conf([max(r[1], r[2]) for r in R])}
            for f, (d, t) in got.items():
                col[f] += d != "concrete"
                ties[f] += t
        out["single"].append(Fraction(n_nc, n_all))
        for f in keys:
            out[f].append(Fraction(col[f], len(data.columns)))
    res = {k: sum(v, Fraction(0)) / len(seeds) for k, v in out.items()}
    res["ties"] = dict(ties)
    return res


def test_studies_on_synthetic_variant():
    world = make_world(seed=11)
    W = PH.bootstrap_weights(8, 300, 0)
    for variant in PH.VARIANTS:
        data = world_variant_data(world, variant)
        chk = PH.reproduction_checks(data)
        assert all(chk[a]["crop_answers_compared"] == 72 for a in PH.ARMS) and chk[PH.VLM]["files_identical"]
        e4 = PH.e4_variant(data, W)
        for rule in PH.RULES:
            for model in PH.MODELS:
                want = brute_e4(data, model, rule)
                got = e4[rule][model]
                assert got["single_view"]["exact"] == PH.frac_text(want["single"]), (variant, rule, model)
                assert got["fusion"]["majority"]["column_level"]["exact"] == PH.frac_text(want["majority"])
                assert got["fusion"]["majority"]["ties_counted_not_concrete"]["exact"] == PH.frac_text(want["pess"])
                assert tuple(got["fusion"]) == PH.fusions_for(model, rule)
                for f in PH.fusions_for(model, rule):
                    rec = got["fusion"][f]
                    assert rec["column_level"]["exact"] == PH.frac_text(want[f]), (variant, rule, model, f)
                    assert rec["ties"]["summed_over_seeds"] == want["ties"].get(f, 0), (variant, rule, model, f)
                    assert sum(rec["ties"]["per_seed"].values()) == rec["ties"]["summed_over_seeds"]
                    assert rec["registered"] == (f in PH.FUSIONS) and (("status" in rec) == (f in PH.EXTRA_FUSIONS))
                    assert sum(rec["decisions_summed_over_seeds"].values()) == 8 * len(PH.MODEL_SEEDS[model])
                if model not in PH.ARMS:
                    assert set(got["fusion"]) == {"majority"}
                diff = got["fusion"]["majority"]["minus_single_view"]
                assert abs(diff["difference"] - float(want["majority"] - want["single"])) < 1e-15
        if variant == "noise":                       # the injected fusion cases
            col = ("Kat_1", "1d_S9002")
            run = data.restricted[("plain", 0)]
            ids = data.column_crops[col]
            dec = PH.column_decisions([run.prob[i] for i in ids], [S.pred_index(run.pred[i]) for i in ids],
                                      "restricted")
            assert dec["mean_prob"] == (CO, False) and dec["mean_prob_renormalised"] == (FW, False)
            assert dec["most_confident"] == (CO, False) and dec["most_confident_renormalised"] == (FW, False)
            assert e4["restricted"]["clutter"]["fusion"]["mean_prob"]["ties"]["per_seed"]["2"] >= 1
            assert e4["restricted"]["clutter"]["fusion"]["mean_prob_renormalised"]["ties"]["per_seed"]["2"] >= 1
            assert e4["registered"]["appearance"]["fusion"]["mean_prob"]["ties"]["per_seed"]["1"] >= 1
        e5 = PH.e5_variant(data, W)
        for arm in PH.ARMS:
            be = e5[arm]["by_eps"]
            assert be["1/3"]["not_concrete"] == e4["registered"][arm]["single_view"]
            assert be["0"]["not_concrete"] == e4["restricted"][arm]["single_view"]
            assert be["1/3"]["minus_registered"]["ci95"] == [0.0, 0.0]
            want = Counter(data.registered[(arm, s)].pred[c] for s in PH.SEEDS for c in data.crop_column)
            assert be["1/3"]["answers_summed_over_seeds"] == {c: want.get(c, 0) for c in CLASSES}
            assert be["0"]["answers_summed_over_seeds"]["starter_bars"] == 0
            sb = [be[PH.eps_key(e)]["answers_summed_over_seeds"]["starter_bars"] for e in PH.EPS_GRID]
            assert sb == sorted(sb, reverse=True)
            assert e5[arm]["eps_star_of_registered_starter_bars_answers"]["n"] == sb[0]
        e7 = PH.e7_variant(data, W)
        ids = [i for c in data.columns for i in data.column_crops[c]]
        col_index = np.array([data.columns.index(data.crop_column[i]) for i in ids])
        xs = [data.width_share[i] for i in ids]
        X = np.column_stack([np.ones(len(ids)), xs, [data.is_wall[i] for i in ids]])
        Xg = np.column_stack([np.ones(len(ids)), xs, [int(data.rows[i]["column_id"] in GEOM_WALLS) for i in ids]])
        assert e7["geometric_type"]["n_crops_type_differs_from_key_letter"] == 3
        assert e7["design"]["crops_by_type"] == {"S": 12, "C": 12}
        assert e7["geometric_type"]["design"]["crops_by_type"] == {"S": 9, "C": 15}
        assert e7["geometric_type"]["status"].startswith("not registered")
        for arm in PH.ARMS:
            k = np.array([sum(data.registered[(arm, s)].pred[i] == "starter_bars" for s in PH.SEEDS) for i in ids],
                         dtype=np.float64)
            m = np.full(len(ids), 3.0)
            for block, design in ((e7["arms"][arm], X), (e7["geometric_type"]["arms"][arm], Xg)):
                f = PH.fit_logistic(design, k, m)
                assert block["fit"]["status"] == f.status and block["starter_bars_answers"] == int(k.sum())
                if f.status == "converged":
                    assert block["coefficients"]["width_share"]["estimate"] == float(f.beta[1])
                assert sum(block["bootstrap"]["status_counts"].values()) == 300
                assert block["bootstrap"]["n_used"] == block["bootstrap"]["status_counts"].get("converged", 0)
                assert block["bootstrap"]["n_used"] + block["bootstrap"]["n_excluded"] == 300
                start = f.beta if f.status == "converged" else None
                draws, _ = PH.bootstrap_logistic(design, k, m, col_index, W, start)
                used = ~np.isnan(draws[:, 0])
                upper = PH.conservative_upper(draws[:, 1], used)
                rd = block["E7-a"]
                assert rd["upper_end_all_draws_infinite"] == math.isinf(upper)
                if not math.isinf(upper):
                    assert rd["upper_end_all_draws"] == upper
                if f.status == "converged":
                    assert rd["verdict"] == ("holds" if f.beta[1] < 0 and upper < 0 else "does not hold")
                else:
                    assert rd["verdict"] == "not evaluable"
                assert rd["bootstrap_draws_excluded"] == int((~used).sum())
            role = e7["arms"][arm]["E7-a"]["role"]
            assert role.startswith("rule") if (variant == "noise" and arm in PH.E7_RULE_ARMS) else \
                not role.startswith("rule")
            assert e7["geometric_type"]["arms"][arm]["E7-a"]["role"].startswith("descriptive extra")
        assert e7["design"]["boxes"].startswith(variant + ": width shares come from the")
        # a tampered restricted answer or probability is refused
        run = data.restricted[("plain", 1)]
        cid = data.column_crops[data.columns[0]][0]
        keep = run.pred[cid]
        run.pred[cid] = "concrete" if keep == "formwork" else "formwork"
        expect_exit(PH.reproduction_checks, data, contains="eps = 0")
        run.pred[cid] = keep
        reg = data.registered[("clutter", 2)]
        keep = reg.pred[cid]
        reg.pred[cid] = "concrete" if keep != "concrete" else "formwork"
        expect_exit(PH.reproduction_checks, data, contains="eps = 1/3")
        reg.pred[cid] = keep
        PH.reproduction_checks(data)


# ------------------------------------------------------------------------------------------------ sandbox files
def write_world(world: dict, root: str) -> PH.Paths:
    """The world as files in the registered formats under `root`; Kat_2 prediction rows carry poison values."""
    crops = world["crops"]
    man = [[c["crop_id"], c["variant"], c["floor"], c["tour"], c["column_id"], "%s_%s" % (c["column_id"], c["frame"]),
            c["frame"], "frames/" + c["frame"], repr(c["noise"][0]), repr(c["noise"][1]), repr(c["noise"][2]),
            *[str(v) for v in c["window"]], "crops/%s.jpg" % c["crop_id"], c["sha256"]] for c in crops]
    write_csv(os.path.join(root, "real", "crops_manifest.csv"), list(S.MANIFEST_FIELDS), man)
    items = []
    for floor, cols, extra in (("Kat_1", KAT1_S + KAT1_C, "1d_C82"), ("Kat_2", KAT2, None)):
        for t in range(3):
            items += [{"floor": floor, "tour": str(t), "column_id": c, "status": "captured"} for c in cols]
            if extra:
                items.append({"floor": floor, "tour": str(t), "column_id": extra, "status": "unreachable"})
    write_json(os.path.join(root, "real", "tours_score.json"), {"items": items})
    write_json(os.path.join(root, "labels", "user_labels_pass1.json"), {
        "labeler": "user", "pass": 1, "items": [{"floor": "Kat_1", "column_id": c, "label": "concrete",
                                                 "time": "2026-11-28T20:26:42.314000+00:00"}
                                                for c in KAT1_S + KAT1_C]})
    record = os.path.join(root, "freeze", "ctx_ablation_code.sha256")
    write_text(record, "# sandbox record of the context experiment's code\n%s *%s\n" % (SANDBOX_CTX_SHA, PH.CTX_SCRIPT))
    for variant in PH.VARIANTS:
        vc = [c for c in crops if c["variant"] == variant]
        for arm in PH.ARMS:
            for s in PH.SEEDS:
                reg, res = [], []
                for c in vc:
                    if c["floor"] != "Kat_1":
                        if not world["drop_kat2"]:
                            reg.append([c["crop_id"], arm, s] + POISON)
                            res.append([c["crop_id"], arm, s] + POISON)
                        continue
                    p32 = world["probs"][(c["image"], arm, s)]
                    txt = [format(float(v), ".9g") for v in p32]
                    reg.append([c["crop_id"], arm, s, CLASSES[int(np.argmax(p32))]] + txt)
                    res.append([c["crop_id"], arm, s, restricted_answer([float(v) for v in txt])] + txt)
                name = "%s_seed%d.csv" % (arm, s)
                write_csv(os.path.join(root, "preds", variant, name), list(S.PRED_FIELDS), reg)
                write_csv(os.path.join(root, "preds_restricted", variant, name), list(S.PRED_FIELDS), res)
        rows = []
        for c in vc:
            if c["floor"] != "Kat_1":
                if not world["drop_kat2"]:
                    rows.append([c["crop_id"], PH.VLM, 0] + POISON)
                continue
            a = world["vlm"][c["image"]]
            onehot = ["1.0" if a == n else "0.0" for n in CLASSES]
            rows.append([c["crop_id"], PH.VLM, 0, a] + onehot)
        name = "%s_seed0.csv" % PH.VLM
        write_csv(os.path.join(root, "preds", variant, name), list(S.PRED_FIELDS), rows)
        shutil.copyfile(os.path.join(root, "preds", variant, name), os.path.join(root, "preds_restricted", variant,
                                                                                  name))
        write_boxes(os.path.join(root, "boxes", "real_%s.csv" % variant), [c for c in vc if c["floor"] == "Kat_1"],
                    variant)
    return PH.Paths(manifest=os.path.join(root, "real", "crops_manifest.csv"),
                    tours=os.path.join(root, "real", "tours_score.json"),
                    labels=os.path.join(root, "labels", "user_labels_pass1.json"),
                    preds=os.path.join(root, "preds"), preds_restricted=os.path.join(root, "preds_restricted"),
                    boxes=os.path.join(root, "boxes", "real_{variant}.csv"), boxes_record=record,
                    final_summary=os.path.join(root, "analysis", "final_kat1_summary.json"),
                    out_json=os.path.join(root, "out", "posthoc_kat1.json"),
                    stamps=os.path.join(root, "logs", "posthoc_kat1.stamps"), n_columns=8, n_crops=24)


def box_row(c: dict, variant: str, window=None, crop_shift: float = 0.0) -> list:
    win = window or c["window"]
    x0, y0, x1, y1 = c["window"]
    bf = [x0 + 150.0, y0 + 25.0, x0 + 150.0 + c["ws"] * (x1 - x0), y0 + 820.0]
    sx, sy = 576.0 / (x1 - x0), 768.0 / (y1 - y0)
    bc = [(bf[0] - x0) * sx + crop_shift, (bf[1] - y0) * sy, (bf[2] - x0) * sx + crop_shift, (bf[3] - y0) * sy]
    return [c["crop_id"], "real", variant, " ".join(str(v) for v in win), repr(sx), " ".join(repr(v) for v in bf),
            " ".join(repr(v) for v in bc), "0 0 1 1", "0 0 1 1", "0.2", "0.3", "crops/%s.jpg" % c["crop_id"],
            c["sha256"], c["floor"], c["tour"], c["column_id"], "%s_%s" % (c["column_id"], c["frame"]), c["frame"],
            repr(c["noise"][0]), repr(c["noise"][1]), repr(c["noise"][2])]


def write_box_record(csv_path: str, variant: str, set_name: str = "real", key: str | None = None,
                     script_sha256: str = SANDBOX_CTX_SHA) -> None:
    """The record that context_ablation.py's boxes step writes next to a boxes CSV (the fields the reader uses)."""
    offset = NOISE_OFFSET if variant == "noise" else {"n": 24, "offset": "none"}
    write_json(PH.boxes_record_path(csv_path), {
        "what": "element boxes of the context-masking experiment (sandbox)", "set": set_name,
        "key": variant if key is None else key, "csv": "boxes/real_%s.csv" % variant,
        "csv_sha256": PH.sha256_file(csv_path), "script": PH.CTX_SCRIPT, "script_sha256": script_sha256,
        "summary": {"n": 24, "true_box_offset": offset}})


def write_boxes(path: str, crops: list, variant: str, window=None, crop_shift: float = 0.0,
                extra: list | None = None, record: bool = True, **record_kw) -> None:
    rows = [box_row(c, variant, window if i == 0 else None, crop_shift if i == 0 else 0.0)
            for i, c in enumerate(crops)] + (extra or [])
    write_csv(path, BOX_HEADER, rows)
    side = PH.boxes_record_path(path)
    if record:
        write_box_record(path, variant, **record_kw)
    elif os.path.exists(side):
        os.remove(side)


def studies(res: dict) -> dict:
    out = {k: res[k] for k in ("data", "E4", "E5", "E7", "readings", "bootstrap", "design")}
    out["checks"] = {k: v for k, v in res["checks"].items() if k != "registered_kat1_summary"}
    return out


def synthetic_summary(world: dict, b: int) -> dict:
    """The fields of final_kat1_summary.json as final_kat1_summary.py computes them (r draws, then 1 - their mean),
    for the world's Kat_1 crops: an independent route to E4's single-view shares."""
    doc = {"bootstrap": {"b": b, "seed": 0}, "sets": {}}
    for v in PH.VARIANTS:
        data = world_variant_data(world, v)
        cols = data.columns
        total = np.array([len(data.column_crops[c]) for c in cols], dtype=np.float64)
        W = PH.bootstrap_weights(len(cols), b, 0)
        for rule in PH.RULES:
            runs = data.registered if rule == "registered" else data.restricted
            models = {}
            for model in PH.MODELS:
                seeds = PH.MODEL_SEEDS[model]
                r_exact, r_draws, counts, per = [], [], Counter(), {}
                for s in seeds:
                    run = runs[(model, s)]
                    conc = np.array([sum(run.pred[i] == "concrete" for i in data.column_crops[c]) for c in cols],
                                    dtype=np.float64)
                    r = Fraction(int(conc.sum()), int(total.sum()))
                    r_exact.append(r)
                    r_draws.append((W @ conc) / (W @ total))
                    per[str(s)] = float(1 - r)
                    for c in cols:
                        for i in data.column_crops[c]:
                            counts[run.pred[i] if run.pred[i] in CLASSES else "no_valid_prediction"] += 1
                r_mean = sum(r_exact, Fraction(0)) / len(seeds)
                models[model] = {"false_alarm_share": float(1 - r_mean),
                                 "false_alarm_share_ci95": S.percentile_interval(1.0 - np.mean(r_draws, axis=0)),
                                 "false_alarm_share_per_seed": per,
                                 "predicted_counts_summed_over_seeds": {n: counts.get(n, 0)
                                                                        for n in PH.SUMMARY_COUNTS}}
            doc["sets"]["%s_%s" % (rule, v)] = {"n_scored_crops": int(total.sum()), "n_scored_columns": len(cols),
                                                "models": models}
    return doc


def test_sandbox_end_to_end():
    root = os.path.join(TMP, "sandbox")
    world = make_world(seed=5)
    paths = write_world(world, root)
    res = PH.analyse(paths, verify_frozen=False, b=200)
    assert os.path.isfile(paths.out_json) and os.path.isfile(paths.out_md)
    with open(paths.out_json, encoding="utf-8") as f:
        text = f.read()
        assert json.loads(text) == json.loads(json.dumps(res))
    md = open(paths.out_md, encoding="utf-8").read()
    for cid in KAT1_S + KAT1_C + KAT2:
        assert cid.split("_", 1)[1] not in md, cid
        assert cid.split("_", 1)[1] not in text, cid
    assert "Kat_2" not in md and "POISON" not in md and re.search(r"\bnan\b", md, re.IGNORECASE) is None
    for line in md.splitlines():
        if line.startswith("|"):
            assert CODE_RE.search(line) is None, line                 # no protocol code in any table line
    assert "in 7 of 24 crops an edge of that box lies more than the 11.52 px dilation" in md
    assert "(a left or right edge, which sets the width, in 4)" in md
    assert "the key letter and the footprint disagree for 1 of the 8 elements" in md
    assert "3 of the 24 crops change type" in md and "mean probability, renormalised" in md
    assert "upper end, all resamples" in md and "mean-probability ties" in md
    d = res["data"]["noise"]
    assert (d["n_columns"], d["n_crops"], d["columns_by_type"]) == (8, 24, {"S": 4, "C": 4})
    assert d["columns_by_footprint_type"] == {"S": 3, "C": 5} and d["columns_key_letter_and_footprint_differ"] == 1
    assert d["crops_per_column"] == {"3": 8}
    zero = res["data"]["zero"]
    assert zero["distinct_crop_images_per_column"] == zero["distinct_frames_per_column"]
    assert res["data"]["noise"]["distinct_crop_images_per_column"] == {"3": 8}
    for v in PH.VARIANTS:
        for arm in PH.ARMS:
            assert res["checks"]["reproduction"][v][arm]["crop_answers_compared"] == 72
            assert res["E5"][v][arm]["by_eps"]["1/3"]["not_concrete"] == res["E4"][v]["registered"][arm]["single_view"]
            assert res["E5"][v][arm]["by_eps"]["0"]["not_concrete"] == res["E4"][v]["restricted"][arm]["single_view"]
            assert set(res["E4"][v]["restricted"][arm]["fusion"]) == set(PH.FUSIONS + PH.EXTRA_FUSIONS)
            assert set(res["E4"][v]["registered"][arm]["fusion"]) == set(PH.FUSIONS)
        assert res["checks"]["reproduction"][v][PH.VLM]["files_identical"] is True
        info = res["boxes"][v]
        assert info["n_rows"] == 24 and info["record"].endswith("boxes/real_%s.json" % v)
        assert info["written_by"]["script_sha256"] == SANDBOX_CTX_SHA and info["script_sha256_equals_frozen"]
        assert info["record_sha256"] == PH.sha256_file(PH.boxes_record_path(paths.boxes_for(v)))
    assert res["boxes"]["noise"]["box_offset"] == NOISE_OFFSET
    assert res["boxes"]["zero"]["box_offset"] == {"n": 24, "offset": "none"}
    assert res["E7"]["noise"]["design"]["box_offset"] == NOISE_OFFSET
    assert res["E7"]["noise"]["design"]["boxes"].startswith("noise: width shares come from the noisy-pose boxes")
    assert res["boxes_code"] == {"record": PH.rel(paths.boxes_record), "script": PH.CTX_SCRIPT,
                                 "script_sha256": SANDBOX_CTX_SHA}
    assert res["checks"]["boxes_written_by_frozen_context_ablation"] == {"noise": True, "zero": True}
    assert res["checks"]["boxes_equal_run_all_stamps"] is None
    assert res["bootstrap"]["b"] == 200 and res["bootstrap"]["n_columns"] == 8
    assert res["frozen_inputs_verified"] is None
    assert res["readings"]["E7-a"]["plain"]["noise"] in ("holds", "does not hold", "not evaluable")
    assert set(res["readings"]["E7_geometric_type_descriptive"]) == set(PH.ARMS)
    # the same studies from the in-memory builder (the loader adds nothing and drops nothing)
    W = PH.bootstrap_weights(8, 200, 0)
    for v in PH.VARIANTS:
        e4 = json.loads(json.dumps(PH._json_safe(PH.e4_variant(world_variant_data(world, v), W))))
        assert e4 == res["E4"][v], v
    # write-once: a rerun keeps identical bytes; other bytes are refused
    before = PH.sha256_file(paths.out_json)
    PH.analyse(paths, verify_frozen=False, b=200)
    assert PH.sha256_file(paths.out_json) == before
    with open(paths.out_md, "a", encoding="utf-8") as f:
        f.write("tampered\n")
    expect_exit(PH.analyse, paths, verify_frozen=False, b=200, contains="never replaces")
    assert PH.sha256_file(paths.out_json) == before
    os.remove(paths.out_md)
    PH.analyse(paths, verify_frozen=False, b=200)
    # Kat_2 rows are never read: poison in a kept row is refused, and the results equal those without Kat_2 rows
    reg = os.path.join(paths.preds, "noise", "plain_seed0.csv")
    expect_exit(PH.read_run, reg, "plain", 0, {"noise_2d_S9001_tour0"}, True, [], contains="non-numeric")
    expect_exit(PH.read_run, os.path.join(paths.preds, "noise", "%s_seed0.csv" % PH.VLM), PH.VLM, 0,
                {"noise_2d_S9001_tour0", "noise_1d_S9001_tour0", "missing_id"}, False, [], contains="lacks")
    root2 = os.path.join(TMP, "sandbox_without_kat2_predictions")
    paths2 = write_world(make_world(seed=5, drop_kat2=True), root2)
    res2 = PH.analyse(paths2, verify_frozen=False, b=200, write=False)
    assert studies(res2) == studies(res)
    assert not os.path.exists(paths2.out_json)
    # the anchor to the registered Kat_1 summary: absent (not checked off the registered paths, refused when
    # required), equal, then refusals
    assert res["checks"]["registered_kat1_summary"]["status"] == "not available"
    expect_exit(PH.check_against_summary, paths2.final_summary, {}, {}, 200, [], required=True, contains="is missing")
    summ = synthetic_summary(world, 200)
    write_json(paths2.final_summary, summ)
    chk = PH.analyse(paths2, verify_frozen=False, b=200, write=False)["checks"]["registered_kat1_summary"]
    assert chk["status"] == "equal" and chk["intervals_compared"] and chk["model_sets_compared"] == 16, chk
    assert chk["required"] is False and chk["sha256_registered"] is None
    log: list = []
    datas2 = {v: PH.load_variant(paths2, v, log) for v in PH.VARIANTS}
    e4_2 = {v: PH.e4_variant(datas2[v], PH.bootstrap_weights(8, 200, 0)) for v in PH.VARIANTS}
    sha = PH.sha256_file(paths2.final_summary)
    pinned = PH.check_against_summary(paths2.final_summary, datas2, e4_2, 200, [], required=True, expect_sha256=sha)
    assert pinned["status"] == "equal" and pinned["required"] is True and pinned["sha256_registered"] == sha
    expect_exit(PH.check_against_summary, paths2.final_summary, datas2, e4_2, 200, [], required=True,
                expect_sha256="0" * 64, contains="not the registered")
    assert PH.analyse(paths2, verify_frozen=False, b=50, write=False)["checks"]["registered_kat1_summary"][
        "intervals_compared"] is False
    bad_summ = json.loads(json.dumps(summ))
    bad_summ["sets"]["restricted_zero"]["models"]["clutter"]["predicted_counts_summed_over_seeds"]["formwork"] += 1
    write_json(paths2.final_summary, bad_summ)
    expect_exit(PH.analyse, paths2, verify_frozen=False, b=200, write=False, contains="differ from")
    bad_summ = json.loads(json.dumps(summ))
    lo, hi = bad_summ["sets"]["registered_noise"]["models"]["plain"]["false_alarm_share_ci95"]
    bad_summ["sets"]["registered_noise"]["models"]["plain"]["false_alarm_share_ci95"] = [lo, hi + 1e-6]
    write_json(paths2.final_summary, bad_summ)
    expect_exit(PH.analyse, paths2, verify_frozen=False, b=200, write=False, contains="differ from")
    assert PH.analyse(paths2, verify_frozen=False, b=50, write=False)["checks"]["registered_kat1_summary"][
        "status"] == "equal"                                                # other draws: the interval is not compared
    os.remove(paths2.final_summary)
    # reader refusals on kept rows
    bad = os.path.join(root, "bad_preds.csv")
    write_csv(bad, list(S.PRED_FIELDS), [["noise_1d_S9001_tour0", "plain", 0, "concrete", "0.1", "0.1", "0.8"],
                                         ["noise_1d_S9001_tour0", "plain", 0, "concrete", "0.1", "0.1", "0.8"]])
    expect_exit(PH.read_run, bad, "plain", 0, {"noise_1d_S9001_tour0"}, True, [], contains="twice")
    write_csv(bad, list(S.PRED_FIELDS), [["noise_1d_S9001_tour0", "clutter", 0, "concrete", "0.1", "0.1", "0.8"]])
    expect_exit(PH.read_run, bad, "plain", 0, {"noise_1d_S9001_tour0"}, True, [], contains="model/seed")
    write_csv(bad, list(S.PRED_FIELDS), [["noise_1d_S9001_tour0", "plain", 0, "concrete", "0.5", "0.5", "0.8"]])
    expect_exit(PH.read_run, bad, "plain", 0, {"noise_1d_S9001_tour0"}, True, [], contains="distribution")
    write_csv(bad, list(S.PRED_FIELDS), [["noise_1d_S9001_tour0", "plain", 0, "invalid", "0.1", "0.1", "0.8"]])
    expect_exit(PH.read_run, bad, "plain", 0, {"noise_1d_S9001_tour0"}, True, [], contains="must be a class")
    run = PH.read_run(bad, "plain", 0, {"noise_1d_S9001_tour0"}, False, [])
    assert run.pred == {"noise_1d_S9001_tour0": "invalid"} and run.prob is None        # the VLM path: answers only
    # boxes refusals: geometry
    k1 = [c for c in world["crops"] if c["variant"] == "noise" and c["floor"] == "Kat_1"]
    alt = os.path.join(root, "alt_boxes", "real_{variant}.csv")
    alt_noise = alt.replace("{variant}", "noise")
    alt_paths = replace(paths, boxes=alt, out_json=os.path.join(root, "alt_out", "x.json"))
    for v in PH.VARIANTS:
        vc = [c for c in world["crops"] if c["variant"] == v and c["floor"] == "Kat_1"]
        write_boxes(alt.replace("{variant}", v), vc, v)
    PH.analyse(alt_paths, verify_frozen=False, b=20, write=False)
    w = list(k1[0]["window"])
    write_boxes(alt_noise, k1, "noise", window=(w[0] + 1, w[1], w[2] + 1, w[3]))
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, contains="window")
    write_boxes(alt_noise, k1, "noise", crop_shift=0.01)
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, contains="mapped")
    write_boxes(alt_noise, k1[:-1], "noise")
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, contains="lacks")
    stray = box_row(dict(k1[0], crop_id="noise_2d_S9001_tour0"), "noise")
    write_boxes(alt_noise, k1, "noise", extra=[stray])
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, contains="not a scored")
    write_boxes(alt_noise, k1, "noise")
    changed = [box_row(c, "noise") for c in k1]
    changed[0][BOX_HEADER.index("box_area_share")] = "0.25"                # a column the reader does not check
    write_csv(alt_noise, BOX_HEADER, changed)                              # the CSV changes after its record
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, contains="own record")
    # boxes refusals: the record next to the boxes
    write_boxes(alt_noise, k1, "noise", record=False)
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, contains="has no record")
    write_boxes(alt_noise, k1, "noise", set_name="sim")
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, contains="does not describe")
    write_boxes(alt_noise, k1, "noise", key="zero")
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, contains="does not describe")
    write_boxes(alt_noise, k1, "noise", script_sha256="ab" * 32)
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, contains="not the frozen")
    write_text(PH.boxes_record_path(alt_noise), "not json")
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, contains="not a JSON record")
    write_boxes(alt_noise, k1, "noise")
    # boxes refusals: the freeze record of the context experiment's code
    expect_exit(PH.analyse, replace(alt_paths, boxes_record=os.path.join(root, "freeze", "absent.sha256")),
                verify_frozen=False, b=20, write=False, contains="does not exist yet")
    other = os.path.join(root, "freeze", "other.sha256")
    write_text(other, "%s *scripts/cmp728/other.py\n" % SANDBOX_CTX_SHA)
    expect_exit(PH.analyse, replace(alt_paths, boxes_record=other), verify_frozen=False, b=20, write=False,
                contains="does not record")
    # boxes refusals: run-all's stamps
    stamped = {v: (PH.sha256_file(alt.replace("{variant}", v)),
                   PH.sha256_file(PH.boxes_record_path(alt.replace("{variant}", v)))) for v in PH.VARIANTS}
    ok = PH.analyse(alt_paths, verify_frozen=False, b=20, write=False, expect_boxes=stamped,
                    expect_boxes_code=SANDBOX_CTX_SHA)
    assert ok["checks"]["boxes_equal_run_all_stamps"] is True
    off = dict(stamped, zero=(stamped["zero"][0], "0" * 64))
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, expect_boxes=off, contains="stamped")
    off = dict(stamped, noise=("0" * 64, stamped["noise"][1]))
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, expect_boxes=off, contains="stamped")
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False,
                expect_boxes={"noise": stamped["noise"]}, contains="stamped no boxes")
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, expect_boxes=stamped,
                expect_boxes_code="ab" * 32, contains="another context_ablation.py")
    os.remove(alt_noise)
    expect_exit(PH.analyse, alt_paths, verify_frozen=False, b=20, write=False, contains="context_ablation.py")
    expect_exit(PH.Paths(boxes="no_template.csv").boxes_for, "noise", contains="template")
    # the frozen-input check applies to the registered paths only
    expect_exit(PH.analyse, paths, verify_frozen=True, b=20, write=False, contains="registered input paths")
    # check_log
    expect_exit(PH.check_log, [{"path": "a.csv", "sha256": "1"}, {"path": "a.csv", "sha256": "2"}], None,
                contains="changed")
    expect_exit(PH.check_log, [{"path": "a.csv", "sha256": "1"}], {"a.csv": "2"}, contains="freeze records")
    assert PH.check_log([{"path": "a.csv", "sha256": "1"}, {"path": "a.csv", "sha256": "1"}], {"a.csv": "1"}) == \
        [{"path": "a.csv", "sha256": "1"}]
    # run-all (its own outputs: a run-all result records that the stamps were compared): the sha256 guard, then the
    # stamps
    ra = replace(paths, out_json=os.path.join(root, "run_all_out", "posthoc_kat1.json"))
    assert PH.run_all("0" * 64, ra, verify_frozen=False, b=200) == 2
    assert PH.run_all("not hex", ra, verify_frozen=False, b=200) == 2
    assert not os.path.exists(ra.stamps)
    own = PH.sha256_file(PH.SCRIPT)
    assert PH.run_all(own.upper(), ra, verify_frozen=False, b=200) == 0
    stamps = open(ra.stamps, encoding="utf-8").read().splitlines()
    assert stamps[0].startswith("# posthoc_kat1 run-all") and stamps[1] == "%s *%s" % (own, PH.rel(PH.SCRIPT))
    assert any(line.startswith("begin ") for line in stamps) and any(line.startswith("end ") for line in stamps)
    assert any(line.startswith("analyse exit=0") for line in stamps)
    assert "%s *%s" % (PH.sha256_file(ra.out_json), PH.rel(ra.out_json)) in stamps
    assert sum("element boxes" in line for line in stamps) == 2
    for v in PH.VARIANTS:
        bp = ra.boxes_for(v)
        assert "%s *%s" % (PH.sha256_file(bp), PH.rel(bp)) in stamps
        side = PH.boxes_record_path(bp)
        assert "%s *%s" % (PH.sha256_file(side), PH.rel(side)) in stamps
    assert "%s *%s" % (PH.sha256_file(ra.boxes_record), PH.rel(ra.boxes_record)) in stamps
    assert any(line.startswith("#") and SANDBOX_CTX_SHA in line for line in stamps)
    assert "# anchor absent: not checked (a run on other paths only)" in stamps
    with open(ra.out_json, encoding="utf-8") as f:
        ra_res = json.load(f)
    assert ra_res["checks"]["boxes_equal_run_all_stamps"] is True
    assert studies(ra_res)["E4"] == studies(json.loads(json.dumps(res)))["E4"]
    # refusals before any stamp: missing boxes, a missing record next to them, a missing freeze record of the code
    missing = replace(ra, boxes=os.path.join(root, "nowhere", "real_{variant}.csv"),
                      stamps=os.path.join(root, "logs", "other.stamps"))
    assert PH.run_all(own, missing, verify_frozen=False, b=20) == 3 and not os.path.exists(missing.stamps)
    norec = os.path.join(root, "norec", "real_{variant}.csv")
    for v in PH.VARIANTS:
        write_boxes(norec.replace("{variant}", v), [c for c in world["crops"] if c["variant"] == v and
                                                    c["floor"] == "Kat_1"], v, record=False)
    p_norec = replace(ra, boxes=norec, stamps=os.path.join(root, "logs", "norec.stamps"))
    assert PH.run_all(own, p_norec, verify_frozen=False, b=20) == 3 and not os.path.exists(p_norec.stamps)
    p_nocode = replace(ra, boxes_record=os.path.join(root, "freeze", "absent.sha256"),
                       stamps=os.path.join(root, "logs", "nocode.stamps"))
    assert PH.run_all(own, p_nocode, verify_frozen=False, b=20) == 3 and not os.path.exists(p_nocode.stamps)
    # run-all passes its stamps into the analysis: boxes rewritten after stamping (a valid file and record, other
    # bytes) are refused
    root3 = os.path.join(TMP, "sandbox_rewritten_boxes")
    paths3 = write_world(make_world(seed=5), root3)
    real_analyse = PH.analyse

    def rewrite_then_analyse(p, **kw):
        bp = p.boxes_for("noise")
        rows = [box_row(c, "noise") for c in k1]
        rows[0][BOX_HEADER.index("box_area_share")] = "0.25"
        write_csv(bp, BOX_HEADER, rows)
        write_box_record(bp, "noise")
        return real_analyse(p, **kw)

    try:
        PH.analyse = rewrite_then_analyse
        assert PH.run_all(own, paths3, verify_frozen=False, b=20) == 4
    finally:
        PH.analyse = real_analyse
    last = open(paths3.stamps, encoding="utf-8").read().splitlines()[-1]
    assert last.startswith("STOP analyse failed") and "stamped" in last, last
    assert not os.path.exists(paths3.out_json)
    PH.analyse(paths3, verify_frozen=False, b=20, write=False)            # the rewritten boxes are valid in themselves
    # write-once through run-all: identical bytes are kept, other bytes refused
    assert PH.run_all(own, ra, verify_frozen=False, b=200) == 0
    with open(ra.out_md, "a", encoding="utf-8") as f:
        f.write("tampered\n")
    assert PH.run_all(own, ra, verify_frozen=False, b=200) == 4
    assert open(ra.stamps, encoding="utf-8").read().splitlines()[-1].startswith("STOP analyse failed")


# ------------------------------------------------------------------------------------------------ registered inputs
def test_registered_reproduction_checks():
    """Frozen inputs and the eps = 1/3 / eps = 0 reproduction on the frozen Kat_1 predictions; no outcome."""
    frozen = PH.check_frozen(boxes_code=False)
    assert len(frozen) == len(PH.CODE_FILES) + 4 + 2 * 2 * 10
    assert frozen[PH.rel(PH.FINAL_SUMMARY)] == PH.FINAL_SUMMARY_SHA256
    for v in PH.VARIANTS:
        log: list = []
        data = PH.load_variant(PH.Paths(), v, log, need_boxes=False)
        PH.check_log(log, frozen)
        chk = PH.reproduction_checks(data)
        n = sum(chk[a]["crop_answers_compared"] for a in PH.ARMS)
        assert n == 3 * 3 * 150 and chk[PH.VLM]["restricted_answers_equal_registered"]
        assert all(chk[a]["eps_1/3_reproduces_registered_answers"] and chk[a]["eps_0_reproduces_restricted_answers"]
                   for a in PH.ARMS)
        assert len(data.columns) == 50 and len(data.crop_column) == 150
        assert all(r.path.startswith("work/out/cmp728/preds") for r in data.registered.values())
        differ = sum(1 for c in data.columns
                     if (PH.element_type(c[1]) == "C") != bool(data.is_wall_geom[data.column_crops[c][0]]))
        assert differ <= 1
        print("  %s: reproduction check passed (%d head crop answers compared); the key letter and the footprint "
              "disagree for %d of the %d columns" % (v, n, differ, len(data.columns)))


def test_registered_boxes_geometry():
    """The context experiment's real boxes against the manifest (geometry only), and preflight, which must pass or
    refuse for a stated reason. No width share is printed."""
    paths = PH.Paths()
    record = os.path.isfile(PH.CTX_RECORD)
    if not record:
        expect_exit(PH.preflight, paths, contains="does not exist yet")
        print("  the freeze record of the context experiment's code does not exist yet: preflight refuses, as it must")
    if not all(os.path.isfile(paths.boxes_for(v)) for v in PH.VARIANTS):
        print("  the boxes files are not there yet; the geometry check is skipped")
        return
    for v in PH.VARIANTS:
        log: list = []
        cols, colcrops, _ = PH.kat1_columns(paths, v, log)
        ids = {i for c in cols for i in colcrops[c]}
        rows = PH.manifest_rows(paths.manifest, ids, log)
        path = paths.boxes_for(v)
        with open(path, "rb") as f:
            width = PH.box_widths(f.read(), path, v, rows)
        assert len(width) == 150 and all(0.0 < w < 1.0 for w in width.values())
    print("  both real boxes files match the manifest (150 rows each)")
    if record:
        try:
            assert PH.preflight(paths) == 0
        except SystemExit as e:
            assert "not the frozen" in str(e), str(e)
            print("  the boxes on disk were written by another context_ablation.py than the frozen one: preflight "
                  "refuses, as it must (regenerate them before run-all)")


def test_cli_guards():
    """Only wrong sha256 values are given here: the registered run is never started by the tests."""
    def state():
        return tuple((os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else None)
                     for p in (PH.STAMPS, PH.OUT_JSON, PH.Paths().out_md))
    before = state()
    assert PH.main(["run-all", "--confirm-sha256", "0" * 64]) == 2
    assert PH.main(["run-all", "--confirm-sha256", "zz"]) == 2
    assert PH.main(["run-all", "--confirm-sha256", "0" * 64, "--boxes", "x_{variant}.csv"]) == 2
    assert PH.main(["run-all", "--confirm-sha256", "1" * 64, "--boxes", "no_template.csv"]) == 2
    assert state() == before, "a refused run must write nothing"


TESTS = [test_frozen_and_source, test_record_helpers, test_majority_and_ties, test_fusion_rules,
         test_independence_benchmark, test_prior_limits_and_eps_star, test_logistic_known_model,
         test_logistic_cross_check, test_logistic_weights, test_logistic_statuses, test_conservative_upper,
         test_e7a_reading, test_footprint_types, test_bootstrap_pairing, test_studies_on_synthetic_variant,
         test_sandbox_end_to_end, test_registered_reproduction_checks, test_registered_boxes_geometry,
         test_cli_guards]


def main() -> int:
    global TMP
    TMP = tempfile.mkdtemp(prefix="posthoc_kat1_test_")
    failed = []
    t0 = time.time()
    try:
        for fn in TESTS:
            t = time.time()
            try:
                fn()
                print("ok    %-40s %6.1f s" % (fn.__name__, time.time() - t))
            except (Exception, SystemExit) as e:          # noqa: BLE001
                failed.append(fn.__name__)
                print("FAIL  %s: %s" % (fn.__name__, (str(e) or type(e).__name__)[:400]))
                traceback.print_exc()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print("%d of %d tests passed in %.1f s%s" % (len(TESTS) - len(failed), len(TESTS), time.time() - t0,
                                                 "" if not failed else "; failed: " + ", ".join(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
