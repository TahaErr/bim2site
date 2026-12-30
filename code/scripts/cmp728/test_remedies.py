"""test_remedies.py -- CMP 728: tests of remedies.py (protocol Section 27, study E2). Plain asserts, no framework.

CPU only. Synthetic images, features and predictions, plus geometry-only checks and a handful of SIMULATOR samples.
No real crop, real frame or twin render is ever read, and features.py is never run (its builder is replaced by a
fake that writes a features-format file). No real-crop mask, feature, prediction or analysis is computed: the
sandboxed analysis reads synthetic remedy predictions and the registered predictions through the Kat_1 filter, and
checks structure and booleans only.

Run: CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 python -B scripts/cmp728/test_remedies.py [--sim-n K] [--no-repro]
     [--tmp DIR] [--report DIR]
  --tmp and --report move the temporary folder (removed at the end; it also holds numba's cache folder, which
  sim_render creates at import) and the report folder (contact sheets and a JSON report, kept) out of their defaults
  work/out/cmp728/remedies/test_tmp/ and test_report/.
Box code freeze: while work/out/cmp728/freeze/ctx_ablation_code.sha256 does not exist, the suite simulates it in the
temporary folder with the sha256 of the current context_ablation.py (test_report.json says which one was used);
once it exists, the real file is used, so the suite fails on a context_ablation.py that is not the frozen one.
Covers:
- the imported course modules are their frozen versions; this file and remedies.py name no sealed path; remedies.py
  re-implements nothing of the box rule (no box, window, dilation, raster or mask code of its own) and calls
  context_ablation's sim_box, real_box, mask_image and fill_region;
- the box code freeze: refused while the freeze file is missing (before anything is read or written), when it does
  not record context_ablation.py, records another sha256, or has a malformed line, and when the imported module
  differs from the file; accepted in both sha256sum line forms and with an absolute path;
- the partner permutation: seeded and repeatable, a bijection without fixed points within each split, one generator
  for both blocks, other seeds give other pairs, labels are never consulted, unknown splits and one-sample blocks
  refused; on the registered arms an independent recomputation, the draws {'train': 2, 'val': 3}, 10,067 pairs
  within a class and none across splits, the same pairs in every arm;
- the composite and the tight mask on synthetic images (target pixels inside the dilated box, partner pixels
  everywhere else, independent slicing check; grey 128 outside for tight; edge-clipped and full-height boxes; an
  empty box is refused); the partner-element share and its summary on synthetic records; the make step on
  synthetic crop files (manifest columns and order, bytes equal croprule.encode_jpeg of the expected image,
  idempotent rerun, refusal of changed outputs and of a wrong source sha256, refusal of a box record of another
  crop);
- a preview of the make step on a handful of simulator samples per class in every arm (--sim-n, default 2), with
  spies on context_ablation's helpers: boxes from sim_box (one per target and partner), masks from mask_image,
  composites from fill_region, every written crop equal to an independent recomputation, partners within the split,
  the manifest.json partner-element summary equal to a pixel-mask recomputation; contact sheets for the eye check
  (simulator only);
- the real box wrapper (geometry only, every pixel reader disabled): Kat_1 rows equal context_ablation.real_box,
  Kat_2 rows get their windows recomputed and checked by the same function, the module constants are restored,
  even after a refusal; the real masks core on synthetic crop files; the analysis' Kat_1 geometry block (boxes of
  the masks checked against real_box, the zero variant without offset), also with every pixel reader disabled;
- the features wiring with a fake builder (written once, kept on rerun; refusal of a stale manifest, another
  extractor, off-size images and a wrong row order); the GPU idle check on synthetic nvidia-smi process lists
  (vlm_baseline's classification: another GPU job blocks, Ollama always blocks, this process is ignored, a desktop
  UI only when named, an Ollama name in --gpu-allow refused before nvidia-smi is asked, a failing nvidia-smi
  refuses); the features step's gate order in a sandbox (Ollama name, missing manifest, busy GPU, idle GPU, an
  existing feature file needing no check), never reaching features.py;
- the training wrapper on a tiny synthetic feature set (training rows from the training source, validation rows
  from the validation source, the record's selection value equals the macro-F1 on the validation source, an
  existing head is kept when retraining gives the same bytes and refused otherwise, origin checks, and for a swap
  source: the partner map required, the permutation's partner, its bytes and its split);
- the tight real features at predict time in a sandbox (synthetic features of the registered crop ids): accepted
  when they match, refused on off-size images, a filter, another list hash, another extractor or a meta without
  the extractor;
- the Kat_1 filter (Kat_2 rows of a synthetic prediction file are skipped on their crop id even when every other
  field is garbage; a bad Kat_1 row or a missing one is refused) and the Kat_1 column builder on synthetic files;
- the rule logic on synthetic predictions: draws equal a brute-force recomputation over score.bootstrap_column_draws,
  paired differences, the 'lower with the interval below 0' rule at its boundaries, the 0.90 cost bound at its
  boundary, the exact macro-F1 against train_head.macro_f1; the analysis document and its markdown (no protocol
  codes, no column ids; the noise offset next to the noise readings; the partner-element and seam limits);
- the prediction hash file in a sandbox (written once, kept, refused while a file is missing or extra, tampering
  detected; the default folder follows remedies.REM at call time);
- analyse(write=False) end to end in a sandbox remedies folder (synthetic remedy predictions of both floors, the
  registered simulator-validation CSVs as stand-ins, dummy heads with records tied to a hashed index, swap
  manifests with a composite summary, real_tight manifests from context_ablation.real_box with every pixel reader
  disabled): refused before the hash file exists, then every check holds; the cost reading refuses a record of
  another head, a changed head, an index or CSV that is not the hashed one, and another selection value;
- the reproduction rule with fake training on a tiny set: it fails whenever the predictions are not byte-identical,
  deterministic or not; the built-in reproduction check on the registered features of one arm (plain, seed 0) on
  the CPU (skip with --no-repro);
- run-all refuses a wrong sha256 and an Ollama name in --gpu-allow and writes nothing; --expect-sha256 refuses; the
  steps that touch real crops or real-crop predictions refuse without --expect-sha256; only the features steps may
  see the GPU and get the --gpu-allow names (step_env, tested without starting a process); a dry run of harmless
  CPU steps (stamps and logs in a temporary folder) stamps the script, the frozen inputs and the allowed names,
  runs each step as its own process with the GPU hidden, stamps the sha256 of the prediction hash file right after
  the step 'hash' (and stops when that file is missing), and stops at the first failing step.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # CPU only, before torch can start
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from fractions import Fraction  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import remedies as R  # noqa: E402
import context_ablation as CA  # noqa: E402
import croprule  # noqa: E402

NUMBA_AT_IMPORT = os.environ.get("NUMBA_CACHE_DIR")   # as remedies.py set it (main() then moves it to TMP)
TMP = os.path.join(R.REM, "test_tmp")
REPORT = os.path.join(R.REM, "test_report")
SIM_N = 2
RUN_REPRO = True
REPORT_DATA: dict = {}
W_, H_ = R.OUT_WH
EXPECTED_DRAWS = {"train": 2, "val": 3}          # the registered arms' within-split derangements (decision 5)
EXPECTED_SAME_CLASS = 10067                      # of the 30,000 pairs


def expect_exit(fn, *a, **k) -> str:
    try:
        fn(*a, **k)
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected a refusal from %s" % getattr(fn, "__name__", fn))


def quiet(*_a, **_k):
    return None


def put(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def write_jpg(path: str, img: np.ndarray) -> str:
    data = croprule.encode_jpeg(img, 90)
    put(path, data)
    return R.sha256_bytes(data)


def decode(path: str) -> np.ndarray:
    import cv2
    with open(path, "rb") as f:
        return cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)


def synthetic_img(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(H_, W_, 3), dtype=np.uint8)


def rect_mask(text: str) -> np.ndarray:
    """A boolean crop mask of a pixel rectangle 'x0 y0 x1 y1' (independent of context_ablation)."""
    x0, y0, x1, y1 = (int(v) for v in text.split())
    m = np.zeros((H_, W_), bool)
    m[y0:y1, x0:x1] = True
    return m


class Spy:
    """Counts the calls of a context_ablation function while in place (restored by stop())."""

    def __init__(self, name: str):
        self.name, self.orig, self.calls = name, getattr(CA, name), 0

        def wrapped(*a, **k):
            self.calls += 1
            return self.orig(*a, **k)
        setattr(CA, name, wrapped)

    def stop(self):
        setattr(CA, self.name, self.orig)


class NoPixels:
    """Every pixel reader (cv2.imread, cv2.imdecode, real_frames.read_frame) raises while in place."""

    def __enter__(self):
        import cv2
        self.cv2, self.RF = cv2, CA._real_frames()
        self.saved = (cv2.imread, cv2.imdecode, self.RF.read_frame)

        def no_pixels(*_a, **_k):
            raise AssertionError("a pixel reader was called")
        cv2.imread = cv2.imdecode = self.RF.read_frame = no_pixels
        return self.RF

    def __exit__(self, *exc):
        self.cv2.imread, self.cv2.imdecode, self.RF.read_frame = self.saved
        return False


# ------------------------------------------------------------------------------------------------ guards
def test_frozen_and_source():
    R.check_shared_code()
    R.check_frozen("models")
    R.check_frozen("sim", ["work/out/cmp728/sim/poses.csv"])
    assert "scripts/cmp728/vlm_baseline.py" in R.SHARED_CODE              # imported for the GPU check
    src = open(R.SCRIPT, encoding="utf-8").read()
    for bad in ("CLOSED_KEYS", "closed_labels", "closed_scores", "KEY_DIR", "p2_student", "visit2", "sealed/",
                "devkat1", "label_source", "closed-page-1", "closed_page_2", "floor_states", "etiket_sayfasi", "vlm_twin"):
        assert bad not in src, bad
    for own in ("def natural_window", "def item_box", "def fixed_window", "def window_of", "def dilate",
                "def raster", "def frame_to_crop", "def fill_region", "def mask_image", "def _intersect",
                "silhouette_points(", "natural_window(", "fixed_window(", "window_of(", "project_view(",
                "DILATE_FRAC *", "* DILATE_FRAC", "GaussianBlur", "math.floor", "math.ceil"):
        assert own not in src, own
    for used in ("CA.sim_box(", "CA.real_box(", "CA.mask_image(", "CA.fill_region(", "CA.mask_rect_text(",
                 "CA._intersect(", "TH.train(", "TH.predictions_csv(", "TH.predict_proba(",
                 "S.bootstrap_column_draws(", "S.percentile_interval(", "croprule.encode_jpeg(", "VB.gpu_check(",
                 "ctx_ablation_code.sha256"):
        assert used in src, used
    assert "def fit(" not in src and "optimizer" not in src.lower() and "AdamW" not in src   # no training loop copy
    assert "or deterministic is False" not in src                       # the reproduction rule (decision 9)
    assert NUMBA_AT_IMPORT == os.path.join(R.REM, "numba_cache")        # remedies.py points numba at its folder
    assert os.environ.get("NUMBA_CACHE_DIR") == os.path.join(TMP, "numba_cache")   # the suite's own (main())


def test_ctx_code_pin():
    """freeze/ctx_ablation_code.sha256 (simulated in a sandbox): every refusal path, and both line forms. The steps
    are called with REM moved to the sandbox and every pixel reader disabled, so even a failing guard could neither
    read a pixel nor write into the project."""
    saved_path, saved_sha, saved_rem = R.CTX_FREEZE_PATH, R.CA_SHA256, R.REM
    root = os.path.join(TMP, "ctx_pin")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    own = R.sha256_file(CA.__file__)
    p = os.path.join(root, "ctx_ablation_code.sha256")

    def write(text):
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
    try:
        assert R.CA_SHA256 == own and R.rel(CA.__file__) == R.CTX_CODE
        R.CTX_FREEZE_PATH = os.path.join(root, "absent.sha256")
        msg = expect_exit(R.check_shared_code)
        assert "is missing" in msg and "context_ablation.py" in msg and "frozen" in msg
        R.REM = os.path.join(root, "rem")
        with NoPixels():
            prev = os.path.join(root, "preview")
            assert "is missing" in expect_exit(R.make_sim, "tight", "plain", 1, 1, prev)    # before anything is read
            assert "is missing" in expect_exit(R.make_real_tight, "zero", 1)
            assert "is missing" in expect_exit(R.train_one, "tight", "plain", 0)
            assert "is missing" in expect_exit(R.run_predict, "swap")
            assert "is missing" in expect_exit(R.run_features, "swap", "plain", log=quiet)
            assert "is missing" in expect_exit(R.preflight)
        assert not os.path.exists(prev) and not os.path.exists(R.REM)
        R.REM = saved_rem
        R.CTX_FREEZE_PATH = p
        write("%s *%s\n" % ("0" * 64, R.CTX_CODE))
        assert "is not the version frozen" in expect_exit(R.check_shared_code)
        write("%s *scripts/cmp728/other.py\n" % own)
        assert "does not record" in expect_exit(R.check_shared_code)
        write("%s *%s\nnot a sha256 line\n" % (own, R.CTX_CODE))
        assert "is not '<sha256> <path>'" in expect_exit(R.check_shared_code)
        root_fwd = R.ROOT.replace("\\", "/")
        for text in ("%s *" + R.CTX_CODE + "\n", "%s  " + R.CTX_CODE + "\n",
                     "# code freeze of the context experiment\n%s *" + root_fwd + "/" + R.CTX_CODE + "\n",
                     "%s  scripts\\cmp728\\context_ablation.py\n"):
            write(text % own.upper())
            out = R.check_shared_code()
            assert out[R.CTX_CODE] == own and out[R.rel(p)] == R.sha256_file(p)
        R.CA_SHA256 = "f" * 64                           # the module as imported differs from the file on disk
        assert "as imported" in expect_exit(R.check_shared_code)
    finally:
        R.CTX_FREEZE_PATH, R.CA_SHA256, R.REM = saved_path, saved_sha, saved_rem
        shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ permutation
def _independent_partners(splits: dict, seed: int) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    out, draws = {}, {}
    for sp in ("train", "val"):
        blk = sorted(k for k, v in splits.items() if v == sp)
        n = 0
        while True:
            n += 1
            p = rng.permutation(len(blk))
            if not np.any(p == np.arange(len(blk))):
                break
        out.update({blk[i]: blk[int(p[i])] for i in range(len(blk))})
        draws[sp] = n
    return out, draws


def test_permutation():
    for n in (2, 3, 5, 17, 100, 1000):
        p1, d1 = R.derangement(n, 7)
        p2, d2 = R.derangement(n, rng=np.random.default_rng(7))
        assert np.array_equal(p1, p2) and d1 == d2
        assert sorted(p1.tolist()) == list(range(n)) and not np.any(p1 == np.arange(n))
    assert expect_exit(R.derangement, 1)
    g = np.random.default_rng(7)                                         # one generator: the second block continues
    assert not np.array_equal(R.derangement(50, rng=g)[0], R.derangement(50, rng=g)[0])
    ids = ["s%05d" % i for i in range(300)]
    splits = {k: ("val" if i % 10 == 0 else "train") for i, k in enumerate(ids)}
    m1, d1 = R.partner_map(splits)
    m2, d2 = R.partner_map(dict(reversed(list(splits.items()))))       # the order given does not matter
    assert m1 == m2 and d1 == d2 and set(d1) == {"train", "val"}
    assert sorted(m1) == ids and sorted(m1.values()) == ids and all(m1[k] != k for k in ids)
    assert all(splits[m1[k]] == splits[k] for k in ids)                 # never across splits
    assert (m1, d1) == _independent_partners(splits, R.PARTNER_SEED)
    assert R.partner_map(splits, seed=R.PARTNER_SEED + 1)[0] != m1
    assert R.partner_map({k: "train" for k in ids})[1] == {"train": R.derangement(300)[1], "val": 0}
    assert "unknown split" in expect_exit(R.partner_map, dict(splits, s00001="test"))
    assert "at least 2" in expect_exit(R.partner_map, {"a": "train", "b": "train", "c": "val"})
    assert "repeats" in expect_exit(R.split_map, [{"sample_id": "a", "split": "train"},
                                                   {"sample_id": "a", "split": "val"}])
    # the registered arms: one derangement per split, labels never consulted (partner_map takes ids and splits only)
    rows = {a: R._read_csv(R.reg_manifest_path(a)) for a in R.ARMS}
    spl = {a: R.split_map(rows[a]) for a in R.ARMS}
    assert spl["plain"] == spl["appearance"] == spl["clutter"] and len(spl["plain"]) == R.N_SIM
    pm, draws = R.partner_map(spl["plain"])
    assert (pm, draws) == _independent_partners(spl["plain"], R.PARTNER_SEED)
    assert all(R.partner_map(spl[a]) == (pm, draws) for a in R.ARMS)
    assert draws == EXPECTED_DRAWS, draws
    lab = {r["sample_id"]: r["label"] for r in rows["plain"]}
    same = sum(lab[k] == lab[v] for k, v in pm.items())
    other_split = sum(spl["plain"][k] != spl["plain"][v] for k, v in pm.items())
    assert same == EXPECTED_SAME_CLASS and other_split == 0, (same, other_split)
    REPORT_DATA["partners"] = {"seed": R.PARTNER_SEED, "rule": "within each split", "permutation_draws": draws,
                               "n": R.N_SIM, "same_class_pairs": same, "pairs_across_splits": other_split}


# ------------------------------------------------------------------------------------------------ pixels
def test_composite_and_tight_synthetic():
    cases = [((100, 200, 300, 600), (88, 188, 312, 612)),          # inside
             ((0, -50, 120, 900), (0, 0, 132, 768)),               # clipped at the left, top and bottom
             ((500, 10, 576, 300), (488, 0, 576, 312)),            # clipped at the right
             ((0, 0, 576, 768), (0, 0, 576, 768))]                 # the whole crop
    for k, (box, dil) in enumerate(cases):
        box_px = CA.raster(box)
        dil_px = CA.raster(dil)
        t, p = synthetic_img(10 + k), synthetic_img(20 + k)
        out = R.composite(t, p, box_px, dil_px)
        x0, y0, x1, y1 = dil_px
        inside = np.zeros((H_, W_), bool)
        inside[y0:y1, x0:x1] = True
        assert np.array_equal(out[inside], t[inside]) and np.array_equal(out[~inside], p[~inside])
        ref = p.copy()
        ref[y0:y1, x0:x1] = t[y0:y1, x0:x1]                         # independent slicing
        assert np.array_equal(out, ref)
        tight = R.tight_image(t, box_px, dil_px)
        assert np.array_equal(tight, CA.mask_image(t, "elem_only_grey", box_px, dil_px))
        assert np.array_equal(tight[inside], t[inside]) and (tight[~inside] == 128).all()
        assert np.array_equal(t, synthetic_img(10 + k)) and np.array_equal(p, synthetic_img(20 + k))   # untouched
    assert expect_exit(R.composite, synthetic_img(1), synthetic_img(2)[:700], (0, 0, 10, 10), (0, 0, 20, 20))
    rec = {"id": "x", "box_px": "0 0 0 0", "dil_px": "5 5 5 9"}
    assert "empty element box" in expect_exit(R.box_rects, rec)
    # decision 4 (a): the share of the partner's element box outside the target's dilated box
    tgt = {"id": "t", "box_px": "100 100 200 300", "dil_px": "88 88 212 312"}
    for pbox, want in (("100 100 200 300", 0.0), ("300 100 400 300", 1.0), ("150 100 250 300", 0.38),
                       ("0 0 0 0", None)):
        got = R.partner_outside_share({"box_px": pbox}, tgt)
        if want is None:
            assert got is None
        else:
            m = rect_mask(pbox)
            assert math.isclose(got, want) and math.isclose(got, (m & ~rect_mask(tgt["dil_px"])).sum() / m.sum())
    recs = {"a": dict(tgt, id="a", orig_sha256="1" * 64),
            "b": {"id": "b", "box_px": "300 100 400 300", "dil_px": "288 88 412 312", "orig_sha256": "2" * 64},
            "c": {"id": "c", "box_px": "150 100 250 300", "dil_px": "138 88 262 312", "orig_sha256": "3" * 64}}
    rows = [{"sample_id": "a", "label": "concrete", "partner_id": "b", "partner_label": "formwork",
             "partner_sha256": "2" * 64},
            {"sample_id": "b", "label": "formwork", "partner_id": "c", "partner_label": "formwork",
             "partner_sha256": "3" * 64},
            {"sample_id": "c", "label": "formwork", "partner_id": "a", "partner_label": "concrete",
             "partner_sha256": "1" * 64}]
    s = R.partner_element_summary(rows, recs)
    assert s["n"] == 3 and s["n_above_0"] == 3 and s["n_above_threshold"] == 3
    assert s["n_above_threshold_partner_of_another_class"] == 2 and s["n_partner_box_without_pixels"] == 0
    assert math.isclose(s["share_outside_target_dilated_box"]["min"], 0.38)
    bad = [dict(r) for r in rows]
    bad[1]["partner_sha256"] = "9" * 64
    assert "names another crop" in expect_exit(R.partner_element_summary, bad, recs)


def _synthetic_sim_set(root: str, n_per_class: int = 2):
    """Synthetic 'registered' crops with a manifest-like by_id and box records (CA.box_record)."""
    by_id, recs, k = {}, {}, 0
    for c in R.CLASSES:
        for j in range(n_per_class):
            sid = "s%05d" % k
            path = os.path.join(root, "orig", sid + ".jpg")
            sha = write_jpg(path, synthetic_img(100 + k))
            man = {"sample_id": sid, "split": "train" if j else "val", "label": c, "img": R.rel(path), "sha256": sha}
            by_id[sid] = {"man": man}
            win = [100 + 3 * k, 50, 100 + 3 * k + 576, 50 + 768]
            box = [300.0 + k, 120.0, 420.5 + k, 900.0]
            recs[sid] = CA.box_record(sid, "sim", "plain", win, box, man["img"], sha)
            k += 1
    return by_id, recs


def test_make_core_synthetic_files():
    root = os.path.join(TMP, "make_synth")
    shutil.rmtree(root, ignore_errors=True)
    by_id, recs = _synthetic_sim_set(root)
    targets = sorted(by_id)
    partners, _ = R.partner_map({sid: by_id[sid]["man"]["split"] for sid in targets})
    for remedy in R.REMEDIES:
        out_root = os.path.join(root, remedy)
        rows = R.make_core(remedy, targets, by_id, recs, partners if remedy == "swap" else None, out_root, workers=3,
                           log=quiet)
        assert [r["sample_id"] for r in rows] == targets
        cols = R.SWAP_COLUMNS if remedy == "swap" else R.SIM_COLUMNS
        assert all(list(r.keys()) == cols for r in rows)
        for r in rows:
            sid = r["sample_id"]
            box_px, dil_px = R.box_rects(recs[sid])
            img = decode(R._abs(by_id[sid]["man"]["img"]))
            if remedy == "tight":
                want = CA.mask_image(img, "elem_only_grey", box_px, dil_px)
            else:
                pimg = decode(R._abs(by_id[partners[sid]]["man"]["img"]))
                want = pimg.copy()
                x0, y0, x1, y1 = dil_px
                want[y0:y1, x0:x1] = img[y0:y1, x0:x1]
                assert r["partner_id"] == partners[sid] and r["partner_label"] == by_id[partners[sid]]["man"]["label"]
                assert r["partner_split"] == r["split"] and r["partner_sha256"] == by_id[partners[sid]]["man"]["sha256"]
            data = croprule.encode_jpeg(want, 90)
            with open(R._abs(r["path"]), "rb") as f:
                assert f.read() == data
            assert r["sha256"] == R.sha256_bytes(data) and r["box"] == " ".join(map(str, dil_px))
            assert r["orig_sha256"] == by_id[sid]["man"]["sha256"] and r["box_px"] == recs[sid]["box_px"]
        rows2 = R.make_core(remedy, targets, by_id, recs, partners if remedy == "swap" else None, out_root,
                            workers=1, log=quiet)
        assert rows2 == rows                                         # rerun: every file kept
        if remedy == "swap":
            s = R.partner_element_summary(rows, recs)
            assert s["n"] == len(rows)
    # a changed output is refused; a wrong source sha256 is refused; a record of another crop is refused
    victim = os.path.join(root, "tight", "img", targets[0] + ".jpg")
    with open(victim, "ab") as f:
        f.write(b"x")
    assert "never replaces" in expect_exit(R.make_core, "tight", targets[:1], by_id, recs, None,
                                           os.path.join(root, "tight"), 1, quiet)
    bad = {k: {"man": dict(v["man"], sha256="0" * 64)} for k, v in by_id.items()}
    assert "names another crop" in expect_exit(R.make_core, "tight", targets[:1], bad, recs, None,
                                               os.path.join(root, "t2"), 1, quiet)
    recs_bad = dict(recs)
    recs_bad[targets[0]] = dict(recs[targets[0]], orig_sha256="0" * 64)
    by_bad = {targets[0]: {"man": dict(by_id[targets[0]]["man"], sha256="0" * 64)}}
    assert "differs from its manifest sha256" in expect_exit(R.make_core, "tight", targets[:1], by_bad, recs_bad,
                                                             None, os.path.join(root, "t3"), 1, quiet)
    selfp = {k: k for k in targets}
    assert "own partner" in expect_exit(R.make_core, "swap", targets, by_id, recs, selfp, os.path.join(root, "t4"),
                                        1, quiet)
    # a refusal inside a worker thread reaches the caller
    os.remove(R._abs(by_id[targets[-1]]["man"]["img"]))
    write_jpg(R._abs(by_id[targets[-1]]["man"]["img"]), synthetic_img(999))
    assert "differs from its manifest sha256" in expect_exit(R.make_core, "tight", targets, by_id, recs, None,
                                                             os.path.join(root, "t5"), 3, quiet)
    shutil.rmtree(root)


def _contact_sheet(rows_swap, rows_tight, by_arm_items, arm, path):
    import cv2
    tiles = []
    tight = {r["sample_id"]: r for r in rows_tight}
    for r in rows_swap:
        sid = r["sample_id"]
        orig = decode(R._abs(by_arm_items[sid]["man"]["img"]))
        x0, y0, x1, y1 = (int(v) for v in r["box"].split())
        boxed = orig.copy()
        cv2.rectangle(boxed, (x0, y0), (x1 - 1, y1 - 1), (0, 0, 255), 3)
        part = decode(R._abs(by_arm_items[r["partner_id"]]["man"]["img"]))
        row = [boxed, decode(R._abs(tight[sid]["path"])), part, decode(R._abs(r["path"]))]
        row = [cv2.resize(im, (192, 256), interpolation=cv2.INTER_AREA) for im in row]
        for im, text in zip(row, ("%s %s" % (sid, r["label"][:8]), "tight", "partner %s" % r["partner_label"][:8],
                                  "swap")):
            cv2.putText(im, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.hstack(row))
    sheet = np.vstack(tiles)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def test_make_preview_simulator():
    """make --limit on a handful of real SIMULATOR samples per class in every arm, with spies on the helpers."""
    spies = [Spy(n) for n in ("sim_box", "mask_image", "fill_region")]
    try:
        info = {}
        for arm in R.ARMS:
            items = R.sim_rows(arm)
            by_id = {it["man"]["sample_id"]: it for it in items}
            pm, draws = R.partner_map({k: v["man"]["split"] for k, v in by_id.items()})
            targets = R.first_per_class(items, SIM_N)
            rows, provs = {}, {}
            for remedy in R.REMEDIES:
                out_root = os.path.join(TMP, "preview", remedy, arm)
                before = [s.calls for s in spies]
                prov = R.make_sim(remedy, arm, workers=4, limit=SIM_N, out_root=out_root, log=quiet)
                calls = [s.calls - b for s, b in zip(spies, before)]
                n = SIM_N * len(R.CLASSES)
                assert prov["n"] == n and prov["preview_limit_per_class"] == SIM_N
                assert prov["code_sha256"]["scripts/cmp728/context_ablation.py"] == R.sha256_file(CA.__file__)
                # one sim_box per target (tight) or per target and partner (swap)
                need = set(targets) if remedy == "tight" else set(targets) | {pm[t] for t in targets}
                assert calls[0] == len(need), (calls, len(need))
                assert (calls[1] if remedy == "tight" else calls[2]) == n, calls
                rows[remedy] = R._read_csv(os.path.join(out_root, "manifest.csv"))
                provs[remedy] = prov
                if remedy == "swap":
                    assert prov["partners"]["n_permutation_draws"] == draws == EXPECTED_DRAWS
                    assert prov["partners"]["n_other_split"] == 0 and prov["partners"]["seam"] == R.SEAM_TEXT
                    assert all(r["partner_id"] == pm[r["sample_id"]] and r["partner_split"] == r["split"]
                               for r in rows[remedy])
            elements = croprule.load_elements()
            S = CA._sim_render()
            shares, other_q = [], 0
            for rt, rs in zip(rows["tight"], rows["swap"]):
                sid = rt["sample_id"]
                assert rs["sample_id"] == sid and rt["box"] == rs["box"]
                rec = CA.sim_box(by_id[sid], arm, elements, S)
                box_px, dil_px = R.box_rects(rec)
                assert rt["box"] == " ".join(map(str, dil_px)) and rt["box_px"] == rec["box_px"]
                img = decode(R._abs(by_id[sid]["man"]["img"]))
                with open(R._abs(rt["path"]), "rb") as f:
                    assert f.read() == croprule.encode_jpeg(CA.mask_image(img, "elem_only_grey", box_px, dil_px), 90)
                part = decode(R._abs(by_id[rs["partner_id"]]["man"]["img"]))
                x0, y0, x1, y1 = dil_px
                want = part.copy()
                want[y0:y1, x0:x1] = img[y0:y1, x0:x1]
                with open(R._abs(rs["path"]), "rb") as f:
                    assert f.read() == croprule.encode_jpeg(want, 90)
                # decision 4 (a), recomputed with pixel masks from the partner's own box record
                pbox = rect_mask(CA.sim_box(by_id[rs["partner_id"]], arm, elements, S)["box_px"])
                share = float((pbox & ~rect_mask(rt["box"])).sum()) / pbox.sum()
                shares.append(share)
                other_q += int(share > 0.25 and rs["partner_label"] != rs["label"])
            vis = provs["swap"]["partners"]["partner_element_visible"]
            st = vis["share_outside_target_dilated_box"]
            assert vis["n"] == len(shares) and vis["n_partner_box_without_pixels"] == 0
            assert math.isclose(st["median"], float(np.median(shares)), abs_tol=1e-12)
            assert math.isclose(st["p90"], float(np.percentile(shares, 90)), abs_tol=1e-12)
            assert vis["n_above_0"] == sum(v > 0 for v in shares)
            assert vis["n_above_threshold"] == sum(v > 0.25 for v in shares)
            assert vis["n_above_threshold_partner_of_another_class"] == other_q
            sheet = os.path.join(REPORT, "contact_%s.jpg" % arm)
            _contact_sheet(rows["swap"], rows["tight"], by_id, arm, sheet)
            info[arm] = {"n": len(rows["swap"]), "contact_sheet": R.rel(sheet),
                         "box_area_share": [round(_box_share(r["box"]), 3) for r in rows["tight"]],
                         "partner_box_share_visible": [round(v, 3) for v in shares]}
        assert "--out-root" in expect_exit(R.make_sim, "tight", "plain", 1, 1, None)
        assert "--out-root" in expect_exit(R.make_sim, "tight", "plain", 1, 1, R.remedy_dir("tight", "plain"))
        assert "previews" in expect_exit(R.make_sim, "tight", "plain", 1, None, os.path.join(TMP, "x"))
        REPORT_DATA["preview"] = info
    finally:
        for s in spies:
            s.stop()


def _box_share(text: str) -> float:
    x0, y0, x1, y1 = (int(v) for v in text.split())
    return (x1 - x0) * (y1 - y0) / float(W_ * H_)


# ------------------------------------------------------------------------------------------------ real geometry
def test_real_box_wrapper_geometry():
    """Every real row of both variants and both floors through the wrapper, with every pixel reader disabled."""
    with NoPixels() as RF:
        cams = {c: croprule.load_camera(c) for c in R.FLOOR_CODES.values()}
        n = Counter()
        for variant in R.VARIANTS:
            rows = R.real_rows_all(variant)
            for r in rows:
                rec = R.real_box_any_floor(r, RF, cams)             # real_box itself checks the window
                assert (CA.REAL_FLOOR, CA.REAL_FLOOR_CODE) == ("Kat_1", "1d")
                assert rec["id"] == r["crop_id"] and rec["orig_sha256"] == r["sha256"]
                if r["floor"] == "Kat_1":
                    assert rec == CA.real_box(r, RF, cams["1d"])
                R.box_rects(rec)                                     # never empty
                n[r["floor"]] += 1
        assert n == Counter({"Kat_1": 300, "Kat_2": 300}), n
        kat2 = next(r for r in R.real_rows_all("noise") if r["floor"] == "Kat_2")
        assert "is not a Kat_1 row" in expect_exit(CA.real_box, kat2, RF, cams["2d"])   # the guard is real ...
        bad = dict(kat2, x0=str(int(kat2["x0"]) + 4))
        expect_exit(R.real_box_any_floor, bad, RF, cams)              # ... the check runs for Kat_2 too ...
        assert (CA.REAL_FLOOR, CA.REAL_FLOOR_CODE) == ("Kat_1", "1d")  # ... and the constants come back
        assert expect_exit(R.real_box_any_floor, dict(kat2, floor="Kat_3"), RF, cams)
        REPORT_DATA["real_boxes_checked"] = dict(n)


def _tight_manifest_kat1(variant: str, RF) -> list[dict]:
    """real_tight manifest rows of the Kat_1 rows of a variant, boxes from context_ablation.real_box (geometry only;
    no crop, no sha256 of a masked crop)."""
    cam = croprule.load_camera("1d")
    man = []
    for r in R.real_rows_all(variant):
        if r["floor"] != "Kat_1":
            continue                                                # the geometry block reads Kat_1 rows only
        rec = CA.real_box(r, RF, cam)
        box_px, dil_px = R.box_rects(rec)
        man.append({"crop_id": r["crop_id"], "variant": variant, "floor": r["floor"], "tour": r["tour"],
                    "column_id": r["column_id"], "box": CA.mask_rect_text("elem_only_grey", box_px, dil_px),
                    "sha256": "", "path": "", "box_px": rec["box_px"], "orig_path": r["crop_path"],
                    "orig_sha256": r["sha256"]})
    return man


def test_kat1_box_geometry():
    """The analysis' geometry block on manifests rebuilt from context_ablation.real_box (geometry only, Kat_1 rows,
    every pixel reader disabled): the mask boxes are checked, the zero variant has no offset."""
    with NoPixels() as RF:
        out = {}
        for variant in R.VARIANTS:
            man = _tight_manifest_kat1(variant, RF)
            geo = R.kat1_box_geometry(variant, man)
            assert geo["n"] == 150 and geo["n_true_box_outside_crop"] == 0
            out[variant] = geo["n_some_true_box_outside_kept_region"]
            bad = [dict(m) for m in man]
            bad[5]["box"] = "0 0 10 10"
            assert "another box" in expect_exit(R.kat1_box_geometry, variant, bad)
        assert out["zero"] == 0, out                              # zero-noise crops: the box is the true box
        REPORT_DATA["kat1_box_geometry_counts"] = {"n": 150, "crops_with_some_offset": out}


def test_real_core_synthetic():
    root = os.path.join(TMP, "real_synth")
    shutil.rmtree(root, ignore_errors=True)
    rows, recs = [], []
    for k, floor in enumerate(("Kat_1", "Kat_2", "Kat_1")):
        cid = "noise_%s_X%d_tour0" % (R.FLOOR_CODES[floor], k)
        path = os.path.join(root, "orig", cid + ".jpg")
        sha = write_jpg(path, synthetic_img(300 + k))
        rows.append({"crop_id": cid, "variant": "noise", "floor": floor, "tour": "0", "column_id": "c%d" % k,
                     "crop_path": R.rel(path), "sha256": sha})
        recs.append(CA.box_record(cid, "real", "noise", [10, 20, 586, 788], [200.0, 30.0, 300.0, 700.0], R.rel(path),
                                  sha))
    out = R.real_core(rows, recs, os.path.join(root, "out"), workers=2, log=quiet)
    assert [r["crop_id"] for r in out] == [r["crop_id"] for r in rows] and all(list(r) == R.REAL_COLUMNS for r in out)
    for r, src, rec in zip(out, rows, recs):
        box_px, dil_px = R.box_rects(rec)
        want = croprule.encode_jpeg(CA.mask_image(decode(R._abs(src["crop_path"])), "elem_only_grey", box_px, dil_px),
                                    90)
        with open(R._abs(r["path"]), "rb") as f:
            assert f.read() == want
    assert R.real_core(rows, recs, os.path.join(root, "out"), workers=1, log=quiet) == out
    assert "names another crop" in expect_exit(R.real_core, rows[:1], recs[1:2], os.path.join(root, "o2"), 1, quiet)
    shutil.rmtree(root)


# ------------------------------------------------------------------------------------------------ features (fake)
def _registered_meta() -> dict:
    return R._npz_meta(os.path.join(R.FEAT, "sim_plain.npz"))


def _write_feats(path, ids, X, shas, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, ids=np.array(ids, dtype=str), feats=np.asarray(X, np.float32), sha256=np.array(shas, dtype="<U64"),
             meta=np.array(json.dumps(meta, sort_keys=True)))


def test_features_core_fake_build():
    import train_head as TH
    root = os.path.join(TMP, "feat")
    shutil.rmtree(root, ignore_errors=True)
    meta0 = _registered_meta()
    ext = TH.extractor_of(meta0, "registered")
    man = os.path.join(root, "manifest.csv")
    rows = [{"sample_id": "s%d" % i, "split": "train", "label": "concrete", "box": "", "sha256": "%064x" % i,
             "path": "p%d" % i, "box_px": "", "orig_path": "", "orig_sha256": ""} for i in range(5)]
    put(man, R._csv_bytes(rows, R.SIM_COLUMNS))
    calls = []

    def fake_build(name, list_path, **kw):
        calls.append((name, list_path, kw))
        meta = dict(meta0, set=name, list_sha256=R.sha256_file(list_path), filters=kw["filters"], off_size=0,
                    device=kw["device"], precision=kw["precision"])
        _write_feats(kw["out_path"], [r["sample_id"] for r in rows], np.ones((5, 768)), [r["sha256"] for r in rows],
                     meta)
    out = os.path.join(root, "f.npz")
    info = R.features_core("remedies_tight_plain", man, "sample_id", out, ext, "fp32", "cuda", root, fake_build,
                           log=quiet)
    assert info["status"] == "written" and info["n"] == 5 and len(calls) == 1
    kw = calls[0][2]
    assert kw["ids_col"] == "sample_id" and kw["path_col"] == "path" and kw["filters"] == {} \
        and kw["precision"] == "fp32" and kw["device"] == "cuda" and kw["cache_dir"] == root
    info = R.features_core("remedies_tight_plain", man, "sample_id", out, ext, "fp32", "cuda", root, fake_build,
                           log=quiet)
    assert info["status"] == "kept" and len(calls) == 1                  # never rebuilt
    ext_other = dict(ext, precision="bf16")
    assert "extractor settings differ" in expect_exit(R.features_core, "n", man, "sample_id", out, ext_other, "fp32",
                                                      "cuda", root, fake_build, log=quiet)
    rows2 = list(reversed(rows))
    put(man, R._csv_bytes(rows2, R.SIM_COLUMNS))
    assert "does not match its manifest" in expect_exit(R.features_core, "n", man, "sample_id", out, ext, "fp32",
                                                        "cuda", root, fake_build, log=quiet)
    os.remove(out)
    put(man, R._csv_bytes(rows, R.SIM_COLUMNS))

    def fake_off(name, list_path, **kw):
        fake_build(name, list_path, **kw)
        ids, X, shas, meta = TH._load_npz(kw["out_path"])
        _write_feats(kw["out_path"], ids, X, shas, dict(meta, off_size=2))
    assert "does not match its manifest" in expect_exit(R.features_core, "n", man, "sample_id", out, ext, "fp32",
                                                        "cuda", root, fake_off, log=quiet)
    assert "is missing" in expect_exit(R.features_core, "n", os.path.join(root, "none.csv"), "sample_id", out, ext,
                                       "fp32", "cuda", root, fake_build, log=quiet)
    assert R.feature_paths("tight", "plain")["out"] == os.path.join(R.REM_FEAT, "tight_plain.npz")
    assert R.feature_paths("real_tight", "zero")["orig"] == os.path.join(R.FEAT, "real_zero.npz")
    assert R.feature_paths("swap", "clutter")["manifest"] == os.path.join(R.REM, "swap", "clutter", "manifest.csv")
    shutil.rmtree(root)


# ------------------------------------------------------------------------------------------------ GPU check
DESKTOP = ("1200, C:\\Windows\\explorer.exe, N/A\n"
           "1300, C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe, N/A\n")


def _fake_gpu(text: str, calls: list):
    """A stand-in for vlm_baseline.gpu_check on a synthetic nvidia-smi process list, classified by vlm_baseline's
    own (frozen) rule; nvidia-smi is never run."""
    import vlm_baseline as VB

    def check(allow):
        calls.append(list(allow))
        procs = VB.parse_compute_apps(text)
        for p in procs:
            p["class"] = VB.classify_process(p["name"], allow)
        blocking = [p for p in procs if p["class"] == "block"]
        return {"ok": not blocking, "processes": procs, "blocking": blocking, "error": None}
    return check


def test_gpu_idle_check():
    calls = []
    ok = R.gpu_idle_check((), _fake_gpu(DESKTOP, calls), own_pids=())
    assert ok["ok"] and len(ok["processes"]) == 2 and not any(p["blocks"] for p in ok["processes"])
    assert all("\\" not in p["exe"] for p in ok["processes"])                     # file names only
    busy = DESKTOP + "4321, C:\\Python313\\python.exe, 2000 MiB\n"
    assert "another GPU compute job" in expect_exit(R.gpu_idle_check, (), _fake_gpu(busy, calls), ())
    me = DESKTOP + "%d, C:\\Python313\\python.exe, 2000 MiB\n" % os.getpid()
    assert R.gpu_idle_check((), _fake_gpu(me, calls))["processes"][-1]["class"] == "this process"
    oll = DESKTOP + "777, C:\\Users\\u\\AppData\\Local\\Programs\\Ollama\\ollama.exe, 5000 MiB\n"
    assert _fake_gpu(oll, calls)(())["ok"] is True                               # vlm_baseline lets Ollama pass ...
    assert "another GPU compute job" in expect_exit(R.gpu_idle_check, (), _fake_gpu(oll, calls), ())   # ... not here
    run = DESKTOP + "778, C:\\Users\\u\\AppData\\Local\\Programs\\Ollama\\lib\\ollama\\llama-server.exe, 5000 MiB\n"
    assert "another GPU compute job" in expect_exit(R.gpu_idle_check, (), _fake_gpu(run, calls), ())
    ks = DESKTOP + "990, C:\\Program Files (x86)\\Kaspersky Lab\\Kaspersky VPN 5.27\\ksdeui.exe, N/A\n"
    assert "another GPU compute job" in expect_exit(R.gpu_idle_check, (), _fake_gpu(ks, calls), ())
    assert R.gpu_idle_check(["ksdeui.exe"], _fake_gpu(ks, calls), ())["allowed"] == ["ksdeui.exe"]
    n = len(calls)
    for name in ("ollama.exe", "llama-server.exe", "Ollama App.exe", "C:\\x\\ollama_llama_server.exe"):
        assert "Ollama" in expect_exit(R.gpu_idle_check, ["ksdeui.exe", name], _fake_gpu(DESKTOP, calls), ())
    assert len(calls) == n                                                       # refused before nvidia-smi
    fail = {"ok": False, "processes": [], "blocking": [], "error": "nvidia-smi exit 9"}
    assert "GPU check failed" in expect_exit(R.gpu_idle_check, (), lambda allow: fail, ())
    assert R.is_ollama_name("C:/x/Ollama/llama-server.exe") and not R.is_ollama_name("C:\\ollama\\python.exe")


def test_run_features_gpu_gate():
    """The features step's gates in a sandbox (REM and REM_FEAT moved), in order; features.py is never reached."""
    sb = os.path.join(TMP, "feat_gpu")
    shutil.rmtree(sb, ignore_errors=True)
    saved = (R.REM, R.REM_FEAT)
    R.REM, R.REM_FEAT = os.path.join(sb, "rem"), os.path.join(sb, "feat")
    calls = []

    def run(gpu_text, allow=()):
        return expect_exit(R.run_features, "tight", "plain", gpu_allow=allow,
                           gpu_base_check=_fake_gpu(gpu_text, calls), log=quiet)
    try:
        assert "Ollama" in run(DESKTOP, ["llama-server.exe"])
        assert not calls and not os.path.exists(sb)                  # refused at once, nothing read or written
        assert "is missing" in run(DESKTOP) and not calls            # no manifest: refused before the GPU check
        fp = R.feature_paths("tight", "plain")
        put(fp["manifest"], R._csv_bytes([], R.SIM_COLUMNS))
        assert "another GPU compute job" in run(DESKTOP + "4321, C:\\Python313\\python.exe, 2000 MiB\n")
        assert len(calls) == 1
        assert "is not available" in run(DESKTOP) and len(calls) == 2   # idle: then the device check (CPU-only test)
        _write_feats(fp["out"], [], np.zeros((0, 768)), [], {})        # an existing file needs no GPU check
        assert "is not available" in run(DESKTOP + "4321, C:\\Python313\\python.exe, 2000 MiB\n")
        assert len(calls) == 2
    finally:
        R.REM, R.REM_FEAT = saved
        shutil.rmtree(sb, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ training wrapper
def _tiny_sets(root: str, meta0: dict):
    """A registered-like source and a remedy-like source over the same 90 samples (60 train, 30 val)."""
    rng = np.random.default_rng(5)
    reg_rows, rem_rows, ids, y = [], [], [], []
    k = 0
    for c in range(3):
        for j in range(30):
            sid = "s%05d" % k
            split = "val" if j < 10 else "train"
            ids.append(sid)
            y.append(c)
            reg_rows.append({"sample_id": sid, "split": split, "label": R.CLASSES[c], "sha256": "%064x" % (k + 1)})
            rem_rows.append({"sample_id": sid, "split": split, "label": R.CLASSES[c], "box": "0 0 1 1",
                             "sha256": "%064x" % (k + 1000), "path": "x", "box_px": "0 0 1 1", "orig_path": "x",
                             "orig_sha256": "%064x" % (k + 1)})
            k += 1
    y = np.array(y)
    centers = rng.normal(0, 1, size=(3, 768)).astype(np.float32)
    X_reg = (centers[y] + rng.normal(0, 0.8, size=(len(y), 768))).astype(np.float32)
    X_rem = (centers[y] * 0.5 + rng.normal(0, 0.8, size=(len(y), 768))).astype(np.float32)
    os.makedirs(root, exist_ok=True)
    reg_man, rem_man = os.path.join(root, "reg.csv"), os.path.join(root, "rem.csv")
    put(reg_man, R._csv_bytes(reg_rows, ["sample_id", "split", "label", "sha256"]))
    put(rem_man, R._csv_bytes(rem_rows, R.SIM_COLUMNS))
    perm = rng.permutation(len(ids))                                       # feature files in another row order
    reg_f, rem_f = os.path.join(root, "reg.npz"), os.path.join(root, "rem.npz")
    _write_feats(reg_f, [ids[i] for i in perm], X_reg[perm], [reg_rows[i]["sha256"] for i in perm], meta0)
    _write_feats(rem_f, ids, X_rem, [r["sha256"] for r in rem_rows], meta0)
    return ({"kind": "registered", "features": reg_f, "manifest": reg_man},
            {"kind": "tight", "features": rem_f, "manifest": rem_man}, reg_man, X_reg, X_rem, y, ids, rem_rows)


def test_assemble_and_fit_synthetic():
    import train_head as TH
    root = os.path.join(TMP, "fit")
    shutil.rmtree(root, ignore_errors=True)
    meta0 = _registered_meta()
    reg, rem, reg_man, X_reg, X_rem, y, ids, rem_rows = _tiny_sets(root, meta0)
    data = R.assemble("plain", rem, reg, reg_man)                          # train: remedy rows; val: registered rows
    tr, va = data["split"] == "train", data["split"] == "val"
    assert data["ids"].tolist() == ids and np.array_equal(data["y"], y)
    assert np.array_equal(data["X"][tr], X_rem[tr]) and np.array_equal(data["X"][va], X_reg[va])
    assert data["sources"]["train"]["rows"] == 60 and data["sources"]["val"]["rows"] == 30
    assert data["feat_path"] == rem["features"] and data["manifest_path"] == rem["manifest"]
    out_root = os.path.join(root, "models_root")
    status, rec = R.fit_into(out_root, "plain", 0, data, summary=True, log=quiet)
    assert status == "written"
    pt, js = TH.model_paths(out_root, "plain", 0)
    model, blob = TH.load_head(pt)
    f1_val = TH.macro_f1(y[va], TH.predict_proba(model, X_reg[va]).argmax(1))[0]
    assert rec["val_macro_f1"] == f1_val == blob["val_macro_f1"]           # selection on the validation source
    assert rec["features"]["path"] == R.rel(rem["features"])
    assert os.path.isfile(os.path.join(out_root, "models", "sim_summary.json"))
    sha = R.sha256_file(pt)
    status, _ = R.fit_into(out_root, "plain", 0, data, log=quiet)
    assert status == "kept" and R.sha256_file(pt) == sha
    data2 = dict(data, X=data["X"] + np.float32(0.01))
    assert "never replaces a head" in expect_exit(R.fit_into, out_root, "plain", 0, data2, True, quiet)
    assert R.sha256_file(pt) == sha
    # both sources registered: every row from the registered features
    d_reg = R.assemble("plain", reg, reg, reg_man)
    assert np.array_equal(d_reg["X"], X_reg)
    # cross-checks on rows taken from the remedy source (training rows here; validation rows come from the
    # registered source): origin of a remedy crop, the partner of a swap crop, feature sha256, labels, extractor
    assert all(rem_rows[i]["split"] == "train" for i in (12, 15, 20, 40))
    bad_rows = [dict(r) for r in rem_rows]
    bad_rows[15]["orig_sha256"] = "f" * 64
    bad_man = os.path.join(root, "bad.csv")
    put(bad_man, R._csv_bytes(bad_rows, R.SIM_COLUMNS))
    assert "not made from the registered crop" in expect_exit(R.assemble, "plain", dict(rem, manifest=bad_man), reg,
                                                              reg_man)
    splits = {r["sample_id"]: r["split"] for r in rem_rows}
    lab = {r["sample_id"]: r["label"] for r in rem_rows}
    reg_sha = {r["sample_id"]: r["orig_sha256"] for r in rem_rows}         # the registered crops' sha256
    good, _ = R.partner_map(splits)
    swap_man = os.path.join(root, "swap.csv")
    swap = {"kind": "swap", "features": rem["features"], "manifest": swap_man}

    def write_swap(pmap, edit=None):
        rows = [dict(r, partner_id=pmap[r["sample_id"]], partner_split=splits[pmap[r["sample_id"]]],
                     partner_label=lab[pmap[r["sample_id"]]], partner_sha256=reg_sha[pmap[r["sample_id"]]])
                for r in rem_rows]
        if edit:
            edit(rows)
        put(swap_man, R._csv_bytes(rows, R.SWAP_COLUMNS))
    write_swap(good)
    R.assemble("plain", swap, reg, reg_man, good)
    assert "partner map" in expect_exit(R.assemble, "plain", swap, reg, reg_man)     # a swap source needs the map
    other_train = next(k for k in ids if splits[k] == "train" and k not in (ids[12], good[ids[12]]))
    wrong = dict(good, **{ids[12]: other_train})
    assert "permutation" in expect_exit(R.assemble, "plain", swap, reg, reg_man, wrong)
    wrong_val = dict(good, **{ids[0]: ids[5]})                            # a validation row: from the registered source
    R.assemble("plain", swap, reg, reg_man, wrong_val)
    write_swap(good, lambda rows: rows[15].update(partner_sha256="d" * 64))     # the partner's bytes
    assert "partner's bytes" in expect_exit(R.assemble, "plain", swap, reg, reg_man, good)
    write_swap(good, lambda rows: rows[15].update(partner_id=""))
    assert "no registered partner" in expect_exit(R.assemble, "plain", swap, reg, reg_man, good)
    val_id = next(k for k in ids if splits[k] == "val")
    cross = dict(good, **{ids[12]: val_id})                               # a pairing across the splits
    write_swap(cross)
    assert "same split" in expect_exit(R.assemble, "plain", swap, reg, reg_man, cross)
    sha_rows = [dict(r) for r in rem_rows]
    sha_rows[40]["sha256"] = "e" * 64
    put(bad_man, R._csv_bytes(sha_rows, R.SIM_COLUMNS))
    assert "do not hold this crop" in expect_exit(R.assemble, "plain", dict(rem, manifest=bad_man), reg, reg_man)
    lab_rows = [dict(r) for r in rem_rows]
    lab_rows[20]["label"] = "formwork" if lab_rows[20]["label"] != "formwork" else "concrete"
    put(bad_man, R._csv_bytes(lab_rows, R.SIM_COLUMNS))
    assert "disagrees" in expect_exit(R.assemble, "plain", dict(rem, manifest=bad_man), reg, reg_man)
    other = os.path.join(root, "other.npz")
    ids_o, X_o, sh_o, _ = TH._load_npz(rem["features"])
    _write_feats(other, ids_o, X_o, sh_o, dict(meta0, precision="bf16"))
    assert "extractor settings differ" in expect_exit(R.assemble, "plain", dict(rem, features=other), reg, reg_man)
    shutil.rmtree(root)


def test_real_inputs_tight_sandbox():
    """real_inputs('tight') on SYNTHETIC features of the registered crop ids in a sandbox (REM, REM_FEAT moved): the
    features step's full check runs before the features are used. No real crop, feature or prediction is read."""
    import train_head as TH
    sb = os.path.join(TMP, "real_inputs")
    shutil.rmtree(sb, ignore_errors=True)
    saved = (R.REM, R.REM_FEAT)
    R.REM, R.REM_FEAT = os.path.join(sb, "rem"), os.path.join(sb, "feat")
    try:
        variant = "zero"
        reg = R.real_rows_all(variant)                   # ids and sha256 of the registered rows, both floors
        fp = R.feature_paths("real_tight", variant)
        assert "are missing" in expect_exit(R.real_inputs, "tight", variant)
        rows = [{"crop_id": r["crop_id"], "variant": variant, "floor": r["floor"], "tour": r["tour"],
                 "column_id": r["column_id"], "box": "0 0 576 768", "sha256": "%064x" % (i + 11), "path": "x",
                 "box_px": "0 0 576 768", "orig_path": r["crop_path"], "orig_sha256": r["sha256"]}
                for i, r in enumerate(reg)]
        put(fp["manifest"], R._csv_bytes(rows, R.REAL_COLUMNS))
        meta0 = R._npz_meta(fp["orig"])                 # the registered real set's meta only (no feature row)
        good = dict(meta0, set=fp["name"], list_sha256=R.sha256_file(fp["manifest"]), filters={}, off_size=0)
        X = np.random.default_rng(9).normal(size=(len(rows), 768)).astype(np.float32)       # synthetic
        ids, shas = [r["crop_id"] for r in rows], [r["sha256"] for r in rows]
        _write_feats(fp["out"], ids, X, shas, good)
        got_ids, got_X, info = R.real_inputs("tight", variant)
        assert got_ids == ids and np.array_equal(got_X, X) and info["n"] == len(rows)
        assert info["extractor"] == TH.extractor_of(meta0, "registered")
        for bad in ({"off_size": 3}, {"filters": {"floor": "Kat_1"}}, {"list_sha256": "0" * 64},
                    {"precision": "bf16"}):
            _write_feats(fp["out"], ids, X, shas, dict(good, **bad))
            assert "refused" in expect_exit(R.real_inputs, "tight", variant), bad
        _write_feats(fp["out"], ids, X, shas, {k: v for k, v in good.items() if k != "sha256"})
        assert "lacks" in expect_exit(R.real_inputs, "tight", variant)         # no extractor hashes in the meta
        _write_feats(fp["out"], ids, X, shas, good)
        rows_bad = [dict(r) for r in rows]
        rows_bad[3]["orig_sha256"] = "0" * 64
        put(fp["manifest"], R._csv_bytes(rows_bad, R.REAL_COLUMNS))
        assert "does not mask the registered crops" in expect_exit(R.real_inputs, "tight", variant)
    finally:
        R.REM, R.REM_FEAT = saved
        shutil.rmtree(sb, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ Kat_1 filter
def test_kat1_filter():
    root = os.path.join(TMP, "filter")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    man = os.path.join(root, "m.csv")
    mrows = []
    for v in R.VARIANTS:
        for fl in ("Kat_1", "Kat_2"):
            for i in range(150):
                mrows.append({"crop_id": "%s_%s_K%03d_tour0" % (v, R.FLOOR_CODES[fl], i), "variant": v, "floor": fl})
    put(man, R._csv_bytes(mrows, ["crop_id", "variant", "floor"]))
    kat1 = R.kat1_crop_ids("noise", man)
    assert kat1 == [r["crop_id"] for r in mrows if r["variant"] == "noise" and r["floor"] == "Kat_1"]
    assert all("_1d_" in c for c in kat1)
    pred = os.path.join(root, "plain_seed0.csv")
    lines = [",".join(R.PRED_COLUMNS)]
    for r in mrows:
        if r["variant"] != "noise":
            continue
        if r["floor"] == "Kat_1":
            lines.append("%s,plain,0,concrete,0.1,0.2,0.7" % r["crop_id"])
        else:                                                   # garbage in every field but the crop id
            lines.append("%s,NOT_A_MODEL,x,not_a_class,nan,oops" % r["crop_id"])
    with open(pred, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines) + "\n")
    got = R.read_kat1_preds(pred, "plain", 0, kat1)
    assert sorted(got) == sorted(kat1) and set(got.values()) == {"concrete"}
    assert "bad row" in expect_exit(R.read_kat1_preds, pred, "clutter", 0, kat1)
    lines_bad = list(lines)
    lines_bad[1] = lines_bad[1].replace("concrete", "rubble")
    with open(pred, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines_bad) + "\n")
    assert "bad row" in expect_exit(R.read_kat1_preds, pred, "plain", 0, kat1)
    with open(pred, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines[:-200]) + "\n")
    assert "lacks" in expect_exit(R.read_kat1_preds, pred, "plain", 0, kat1)
    with open(pred, "w", encoding="utf-8", newline="") as f:
        f.write("crop_id,pred\n")
    assert "not a contract prediction file" in expect_exit(R.read_kat1_preds, pred, "plain", 0, kat1)
    short = [r for r in mrows if not (r["variant"] == "noise" and r["floor"] == "Kat_1" and r["crop_id"].endswith(
        "K000_tour0"))]
    put(man, R._csv_bytes(short, ["crop_id", "variant", "floor"]))
    assert "expected 150" in expect_exit(R.kat1_crop_ids, "noise", man)
    shutil.rmtree(root)


def test_kat1_columns_synthetic():
    import site_geom
    root = os.path.join(TMP, "cols")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    keys = sorted(site_geom.elements())
    assert len(keys) == 51
    used = keys[:50]
    rows, items = [], []
    for v in R.VARIANTS:
        for fl, code in R.FLOOR_CODES.items():
            for k in used:
                for t in range(3):
                    rows.append({"crop_id": "%s_%s_%s_tour%d" % (v, code, k, t), "variant": v, "floor": fl,
                                 "tour": str(t), "column_id": "%s_%s" % (code, k)})
    man = os.path.join(root, "m.csv")
    put(man, R._csv_bytes(rows, ["crop_id", "variant", "floor", "tour", "column_id"]))
    for fl, code in R.FLOOR_CODES.items():
        for t in range(3):
            for k in keys:
                items.append({"floor": fl, "tour": t, "column_id": "%s_%s" % (code, k),
                              "status": "captured" if k in used else "unreachable"})
    tours = os.path.join(root, "t.json")
    with open(tours, "w", encoding="utf-8") as f:
        json.dump({"items": items}, f)
    lab = {"labeler": "user", "pass": 1, "items": [{"floor": "Kat_1", "column_id": "1d_%s" % k, "label": "concrete",
                                                     "time": "2026-11-28T20:00:00"} for k in used]}
    labels = os.path.join(root, "l.json")
    with open(labels, "w", encoding="utf-8") as f:
        json.dump(lab, f)
    for v in R.VARIANTS:
        cols, cc = R.kat1_columns(v, [], man, tours, labels)
        assert cols == sorted(("Kat_1", "1d_%s" % k) for k in used)
        assert all(len(cc[c]) == 3 and all(i.startswith(v + "_1d_") for i in cc[c]) for c in cols)
    lab["items"][7]["label"] = "formwork"
    with open(labels, "w", encoding="utf-8") as f:
        json.dump(lab, f)
    assert "labelled concrete" in expect_exit(R.kat1_columns, "noise", [], man, tours, labels)
    shutil.rmtree(root)


# ------------------------------------------------------------------------------------------------ rules
def _synthetic_runs(columns, column_crops, rate: dict, seed: int) -> dict:
    """{(arm, seed): {crop: pred}} with roughly rate[arm] answers other than concrete."""
    rng = np.random.default_rng(seed)
    runs = {}
    for arm in R.ARMS:
        for s in R.SEEDS:
            preds = {}
            for c in columns:
                for i in column_crops[c]:
                    u = rng.random()
                    preds[i] = "concrete" if u >= rate[arm] else ("starter_bars" if u < 0.8 * rate[arm] else
                                                                  "formwork")
            runs[(arm, s)] = preds
    return runs


def test_rules_synthetic():
    import score as S
    import train_head as TH
    cols = [("Kat_1", "1d_C%02d" % i) for i in range(50)]
    cc = {c: ["%s_t%d" % (c[1], t) for t in range(3)] for c in cols}
    B = 300
    W = R.bootstrap_weights(len(cols), B, 0)
    draws = list(S.bootstrap_column_draws(len(cols), B, 0))
    reg = _synthetic_runs(cols, cc, {"plain": 0.6, "appearance": 0.07, "clutter": 0.38}, 1)
    rem = _synthetic_runs(cols, cc, {"plain": 0.2, "appearance": 0.06, "clutter": 0.37}, 2)
    t = R.real_tables(cols, cc, {"registered": reg, "tight": rem, "swap": reg}, W)
    for arm in R.ARMS:
        sh = t["shares"]["registered"][arm]
        exact = sum((Fraction(sum(reg[(arm, s)][i] != "concrete" for c in cols for i in cc[c]), 150) for s in R.SEEDS),
                    Fraction(0)) / 3
        assert sh["point"] == exact
        for b in (0, 7, B - 1):                                           # brute force over the drawn columns
            vals = []
            for s in R.SEEDS:
                drawn = [cols[j] for j in draws[b]]
                n_bad = sum(reg[(arm, s)][i] != "concrete" for c in drawn for i in cc[c])
                vals.append(n_bad / (3.0 * len(drawn)))
            assert math.isclose(sh["draws"][b], float(np.mean(vals)), rel_tol=0, abs_tol=1e-12)
        d = t["diffs"]["tight"][arm]
        assert np.allclose(np.percentile(t["shares"]["tight"][arm]["draws"] - sh["draws"], [2.5, 97.5]), d["ci95"])
        assert d["point"] == t["shares"]["tight"][arm]["point"] - sh["point"]
        assert t["diffs"]["swap"][arm]["point"] == 0 and t["diffs"]["swap"][arm]["ci95"] == [0.0, 0.0]
    rd = R.readings(t, "test")
    assert rd["E2_a"]["tight"]["plain"]["verdict"] == "holds" and rd["E2_a"]["tight"]["plain"]["role"] == "rule"
    assert rd["E2_a"]["swap"]["plain"]["verdict"] == "does not hold"      # equal: not lower
    assert rd["E2_a"]["tight"]["appearance"]["role"].startswith("reported")
    # boundaries of the rule
    a = {"point": Fraction(1, 3)}
    b = {"point": Fraction(1, 2)}
    assert R.e2a_reading(a, b, {"point": a["point"] - b["point"], "ci95": [-0.3, -1e-9]}, "plain")["verdict"] == "holds"
    assert R.e2a_reading(a, b, {"point": a["point"] - b["point"], "ci95": [-0.3, 0.0]}, "plain")["verdict"] \
        == "does not hold"
    assert R.e2a_reading(b, b, {"point": Fraction(0), "ci95": [-0.3, -0.1]}, "clutter")["verdict"] == "does not hold"
    assert R.e2b_reading(Fraction(9, 10))["verdict"] == "holds"
    assert R.e2b_reading(Fraction(9, 10) - Fraction(1, 10 ** 9))["verdict"] == "does not hold"
    rng = np.random.default_rng(3)
    for _ in range(50):
        yt, yp = rng.integers(0, 3, 40), rng.integers(0, 3, 40)
        if rng.random() < 0.3:
            yp[:] = 2                                                     # classes never predicted
        assert math.isclose(float(R.macro_f1_exact(yt, yp)), TH.macro_f1(yt, yp)[0], rel_tol=0, abs_tol=1e-15)
    # refusals: missing or non-class predictions, wrong seeds
    broken = dict(reg)
    broken[("plain", 0)] = dict(reg[("plain", 0)])
    del broken[("plain", 0)][cc[cols[0]][0]]
    assert "no prediction" in expect_exit(R.model_share, cols, cc, broken, "plain", W)
    broken[("plain", 0)][cc[cols[0]][0]] = "invalid"
    assert "not a class" in expect_exit(R.model_share, cols, cc, broken, "plain", W)
    assert "seeds" in expect_exit(R.model_share, cols, cc, {k: v for k, v in reg.items() if k[1] != 2}, "plain", W)
    REPORT_DATA["rules_synthetic"] = {"tight_plain_difference": float(t["diffs"]["tight"]["plain"]["point"]),
                                      "tight_plain_ci95": t["diffs"]["tight"]["plain"]["ci95"]}


def test_registered_cross_check_synthetic():
    """check_registered_against_summary on a synthetic summary built the way final_kat1_summary.py builds it
    (1 - the concrete share, the interval of 1 - the mean concrete draws)."""
    import score as S
    cols = [("Kat_1", "1d_C%02d" % i) for i in range(50)]
    cc = {c: ["%s_t%d" % (c[1], t) for t in range(3)] for c in cols}
    W = R.bootstrap_weights(len(cols), 400, 0)
    reg = _synthetic_runs(cols, cc, {"plain": 0.6, "appearance": 0.07, "clutter": 0.38}, 4)
    shares = {a: R.model_share(cols, cc, reg, a, W) for a in R.ARMS}
    total = np.array([3.0] * len(cols))
    models = {}
    for a in R.ARMS:
        r_draws, counts, r_exact = [], Counter(), []
        for s in R.SEEDS:
            conc = np.array([sum(reg[(a, s)][i] == "concrete" for i in cc[c]) for c in cols], float)
            r_draws.append((W @ conc) / (W @ total))
            r_exact.append(Fraction(int(conc.sum()), 150))
            counts.update(reg[(a, s)][i] for c in cols for i in cc[c])
        r_mean = sum(r_exact, Fraction(0)) / 3
        models[a] = {"false_alarm_share": float(1 - r_mean),
                     "false_alarm_share_ci95": S.percentile_interval(1.0 - np.mean(r_draws, axis=0)),
                     "predicted_counts_summed_over_seeds": dict({c: counts[c] for c in R.CLASSES},
                                                                no_valid_prediction=0)}
    path = os.path.join(TMP, "summary.json")
    saved = R.FINAL_SUMMARY
    R.FINAL_SUMMARY = path
    try:
        def write(ms):
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"sets": {"registered_noise": {"n_scored_crops": 150, "models": ms}}}, f)
        write(models)
        assert R.check_registered_against_summary("noise", shares) == {a: True for a in R.ARMS}
        bad = json.loads(json.dumps(models))
        bad["clutter"]["predicted_counts_summed_over_seeds"]["formwork"] += 1
        write(bad)
        assert "differ" in expect_exit(R.check_registered_against_summary, "noise", shares)
        bad = json.loads(json.dumps(models))
        bad["plain"]["false_alarm_share_ci95"][1] += 1e-6
        write(bad)
        assert "differ" in expect_exit(R.check_registered_against_summary, "noise", shares)
    finally:
        R.FINAL_SUMMARY = saved
        os.remove(path)


def _composite_block(n_other: int = 1234) -> dict:
    return {"seed": R.PARTNER_SEED, "n_permutation_draws": dict(EXPECTED_DRAWS), "n_other_split": 0,
            "partner_element_visible": {"n": 30000, "n_partner_box_without_pixels": 0,
                                        "share_outside_target_dilated_box": {"n": 30000, "min": 0.0, "median": 0.084,
                                                                             "mean": 0.138, "p90": 0.377,
                                                                             "max": 0.708},
                                        "n_above_0": 20650, "threshold": 0.25, "n_above_threshold": 7186,
                                        "n_above_threshold_partner_of_another_class": n_other},
            "seam": R.SEAM_TEXT}


CODE_RE = r"\b(D\d+|E\d(-\w+)?|R\d|M\d|C\d|H\d)\b"


def test_doc_and_markdown():
    cols = [("Kat_1", "1d_C%02d" % i) for i in range(50)]
    cc = {c: ["%s_t%d" % (c[1], t) for t in range(3)] for c in cols}
    W = R.bootstrap_weights(len(cols), 200, 0)
    tables = {}
    for k, v in enumerate(R.VARIANTS):
        reg = _synthetic_runs(cols, cc, {"plain": 0.6, "appearance": 0.07, "clutter": 0.38}, 10 + k)
        rt = _synthetic_runs(cols, cc, {"plain": 0.1, "appearance": 0.05, "clutter": 0.1}, 20 + k)
        rs = _synthetic_runs(cols, cc, {"plain": 0.5, "appearance": 0.07, "clutter": 0.2}, 30 + k)
        tables[v] = R.real_tables(cols, cc, {"registered": reg, "tight": rt, "swap": rs}, W)
    sim = {"registered": {a: {"selection_set": "original validation crops", "per_seed": {"0": 0.9},
                              "macro_f1_seed_mean": 0.95} for a in R.ARMS}}
    for r in R.REMEDIES:
        sim[r] = {}
        for a, f1 in zip(R.ARMS, (Fraction(19, 20), Fraction(9, 10), Fraction(89, 100))):
            sim[r][a] = {"selection_set": R.SELECTION_TEXT[r], "n_val": 3000, "per_seed": {"0": float(f1)},
                         "macro_f1_seed_mean": R._frac(f1), "equals_training_record": True, "E2_b": R.e2b_reading(f1)}
    geo = {"noise": {"n": 150, "n_true_box_outside_crop": 0, "n_some_true_box_outside_kept_region": 40,
                     "true_box_share_outside_kept_region": {"n": 150, "min": 0.0, "median": 0.01, "mean": 0.03,
                                                            "p90": 0.1, "max": 0.3}},
           "zero": {"n": 150, "n_true_box_outside_crop": 0, "n_some_true_box_outside_kept_region": 0,
                    "true_box_share_outside_kept_region": {"n": 150, "min": 0.0, "median": 0.0, "mean": 0.0,
                                                           "p90": 0.0, "max": 0.0}}}
    comp = {a: _composite_block() for a in R.ARMS}
    doc = R.assemble_doc(tables, sim, W.shape[0], {"x": 1}, {"a/b": "0" * 64}, geo, comp)
    text = json.dumps(doc)                                               # JSON-serialisable
    assert doc["tight_mask_geometry_kat1"] == geo and doc["swap_composites"] == comp
    assert doc["readings"]["primary"]["E2_b"]["tight"]["clutter"]["verdict"] == "does not hold"
    assert doc["readings"]["primary"]["E2_b"]["swap"]["appearance"]["verdict"] == "holds"
    assert set(doc["readings"]["sensitivity"]) == {"zero"} and "kat2_confirmatory" in doc
    assert "E2_C1" in doc["kat2_confirmatory"] and "not computed" in doc["kat2_confirmatory"]["status"]
    assert "within each split" in doc["remedies"]["swap"]
    for key_free in ("D55", "D51", "E2-a", "E2-b", "E2-C1"):
        assert key_free not in text, key_free                           # codes appear as JSON keys only
    md = R.render_md(doc)
    assert not re.search(CODE_RE, md), re.findall(r"\b(?:D\d+|E\d|R\d|M\d|C\d|H\d)\b", md)
    assert "1d_" not in md and "Kat_2" not in md and "tight masking" in md and "context swap" in md
    assert "in 40 of 150 Kat_1 crops" in md and "without noise no crop has such an offset" in md
    noise_line = ("- Tight masking with localizer noise: in 40 of 150 Kat_1 crops part of the element lies outside "
                  "the region the mask keeps (none without noise).")
    assert md.count(noise_line) == 1
    assert md.index("## Share of Kat_1 crops not answered concrete (localizer noise)") < md.index(noise_line) \
        < md.index("## Readings (localizer noise)") < md.index("## Sensitivity: no localizer noise")
    assert "the same arm and the same split (training or validation)" in md
    assert "within the training split and within the validation split" in md
    assert ("in 1,234 of 30,000 composites more than a quarter of the box of a partner element of another class "
            "stays visible (share of the partner's box outside the target's: median 0.084, 90th percentile 0.377)"
            in md)
    assert "rectangular seam" in md and "No test crop has such a seam." in md
    limits = md[md.index("## Limits"):]
    assert "partner element" in limits and "rectangular seam" in limits
    # per arm when the arms' blocks differ; a sentence without numbers when there is no block
    md2 = R.render_md(R.assemble_doc(tables, sim, W.shape[0], {}, {}, geo, dict(comp, clutter=_composite_block(7))))
    assert "7 of 30,000 clutter composites" in md2 and not re.search(CODE_RE, md2)
    md3 = R.render_md(R.assemble_doc(tables, sim, W.shape[0], {}, {}, geo))
    assert "so an element of another class can appear in a composite." in md3 and not re.search(CODE_RE, md3)
    md4 = R.render_md(R.assemble_doc(tables, sim, W.shape[0], {}, {}, None, comp))
    assert "Tight masking with localizer noise" not in md4                # no geometry block, no line
    REPORT_DATA["markdown_lines"] = md.count("\n")


# ------------------------------------------------------------------------------------------------ hash
def test_hash_sandbox():
    rem = os.path.join(TMP, "hash_rem")
    shutil.rmtree(rem, ignore_errors=True)
    files = R.expected_pred_files(rem)
    assert len(files) == 2 * (3 * 9) + 2
    for i, p in enumerate(files[:-1]):
        put(p, ("file %d\n" % i).encode())
    out = os.path.join(rem, "preds.sha256")
    assert "missing" in expect_exit(R.run_hash, rem, out, quiet)
    assert not os.path.exists(out)
    put(files[-1], b"{}\n")
    extra = os.path.join(rem, "preds", "tight", "noise", "stray.csv")
    put(extra, b"x\n")
    assert "unexpected files" in expect_exit(R.run_hash, rem, out, quiet)
    os.remove(extra)
    rec = R.run_hash(rem, out, quiet)
    assert len(rec) == len(files)
    with open(out, encoding="utf-8") as f:
        first = f.read()
    assert first.startswith("# ") and "before any analysis" in first.splitlines()[0]
    assert R.check_preds_sha(rem, out) == rec
    assert R.run_hash(rem, out, quiet) == rec                            # kept
    with open(out, encoding="utf-8") as f:
        assert f.read() == first
    saved = R.REM                                                        # the defaults follow REM at call time
    R.REM = rem
    try:
        assert R.expected_pred_files() == files and R.preds_sha_path() == out
        assert R.check_preds_sha() == rec and R.run_hash(log=quiet) == rec
        assert R.pred_index_path("swap") == os.path.join(rem, "preds", "swap", "index.json")
    finally:
        R.REM = saved
    assert R.expected_pred_files()[0].startswith(R.REM)
    with open(files[3], "a", encoding="utf-8") as f:
        f.write("tampered\n")
    assert "changed since" in expect_exit(R.check_preds_sha, rem, out)
    assert "changed since" in expect_exit(R.run_hash, rem, out, quiet)
    assert "is missing" in expect_exit(R.check_preds_sha, rem, os.path.join(rem, "none.sha256"))
    shutil.rmtree(rem)


def test_read_sim_preds():
    root = os.path.join(TMP, "simp")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    import train_head as TH
    ids = ["s1", "s2", "s3"]
    probs = np.array([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1], [0.2, 0.5, 0.3]], np.float32)
    path = os.path.join(root, "plain_seed1.csv")
    put(path, TH.predictions_csv(ids, "plain", 1, probs))
    assert R.read_sim_preds(path, "plain", 1, ids) == ["concrete", "starter_bars", "formwork"]
    assert expect_exit(R.read_sim_preds, path, "plain", 1, ["s2", "s1", "s3"])
    assert expect_exit(R.read_sim_preds, path, "plain", 0, ids)
    shutil.rmtree(root)


# ------------------------------------------------------------------------------------------------ analysis (sandbox)
def test_analyse_sandbox():
    """analyse(write=False) end to end with the frozen registered inputs and a SANDBOX remedies folder: SYNTHETIC
    remedy predictions of both floors (seeded random; no real-crop or Kat_2 information), the registered
    simulator-validation CSVs as stand-ins for the remedy sim_val files (simulator data), dummy heads whose records
    carry the registered val_macro_f1 and are tied to a hashed index, reproduction records, swap manifests with a
    composite summary, and real_tight manifests of the Kat_1 rows whose boxes come from context_ablation.real_box.
    Every pixel reader is disabled. Only structure and booleans are checked and recorded; nothing is printed."""
    import train_head as TH
    sb = os.path.join(TMP, "analyse_sandbox")
    shutil.rmtree(sb, ignore_errors=True)
    os.makedirs(sb)
    saved = R.REM
    R.REM = sb
    try:
        with NoPixels() as RF:
            rng = np.random.default_rng(12345)
            for remedy in R.REMEDIES:
                for variant in R.VARIANTS:
                    ids = [r["crop_id"] for r in R.real_rows_all(variant)]      # both floors, manifest order
                    for arm in R.ARMS:
                        for seed in R.SEEDS:
                            probs = rng.dirichlet([1.0, 1.0, 6.0], size=len(ids)).astype(np.float32)
                            put(os.path.join(R.pred_dir(remedy, variant), "%s_seed%d.csv" % (arm, seed)),
                                TH.predictions_csv(ids, arm, seed, probs))
                models = {}
                for arm in R.ARMS:
                    for seed in R.SEEDS:
                        with open(R.preds_sim_path(arm, seed), "rb") as f:
                            put(os.path.join(R.pred_dir(remedy, "sim_val"), "%s_seed%d.csv" % (arm, seed)), f.read())
                        pt, js = TH.model_paths(R.models_root(remedy), arm, seed)
                        blob = ("synthetic head %s %s %d\n" % (remedy, arm, seed)).encode()
                        put(pt, blob)
                        reg_rec = R._read_json(TH.model_paths(TH.OUT, arm, seed)[1])
                        entry = {"path": R.rel(pt), "sha256": R.sha256_bytes(blob)}
                        put(js, R._json_bytes({"val_macro_f1": reg_rec["val_macro_f1"], "model": entry}))
                        models["%s_seed%d" % (arm, seed)] = entry
                put(R.pred_index_path(remedy), R._json_bytes({"remedy": remedy, "models": models}))
            for arm in R.ARMS:
                put(R.repro_path(arm), R._json_bytes({"passed": True, "train_head_deterministic_on_cpu": True,
                                                      "preds_sim_csv_bytes_equal": True,
                                                      "weights_equal_registered": True}))
                data = R._csv_bytes([], R.SWAP_COLUMNS)                      # a synthetic (empty) swap manifest
                put(os.path.join(R.remedy_dir("swap", arm), "manifest.csv"), data)
                put(os.path.join(R.remedy_dir("swap", arm), "manifest.json"), R._json_bytes(
                    {"remedy": "swap", "arm": arm, "preview_limit_per_class": None,
                     "manifest_sha256": R.sha256_bytes(data), "partners": _composite_block()}))
            for variant in R.VARIANTS:
                put(R.feature_paths("real_tight", variant)["manifest"],
                    R._csv_bytes(_tight_manifest_kat1(variant, RF), R.REAL_COLUMNS))
            assert "run 'hash' before any analysis" in expect_exit(R.analyse, False, quiet)
            rec = R.run_hash(log=quiet)                                      # the default folder follows R.REM
            assert len(rec) == 56 and os.path.isfile(os.path.join(sb, "preds.sha256"))
            doc = R.analyse(write=False, log=quiet)
            ck = doc["checks"]
            assert ck["preds_sha256_verified_files"] == 56
            assert ck["kat1_rows_from_manifest"] == {"noise": 150, "zero": 150}
            assert ck["registered_equal_final_kat1_summary"] == {v: {a: True for a in R.ARMS} for v in R.VARIANTS}
            assert ck["tight_masks_equal_real_box_kat1"] == {"noise": 150, "zero": 150}
            assert all(ck["reproduction"][a]["passed"] is True for a in R.ARMS)
            sv = doc["simulator_validation"]
            assert all(sv[r][a]["equals_training_record"] and sv[r][a]["records_belong_to_hashed_heads"]
                       and sv[r][a]["n_val"] == 3000 for r in R.REMEDIES for a in R.ARMS)
            assert doc["swap_composites"] == {a: _composite_block() for a in R.ARMS}
            inputs = {i["path"] for i in doc["inputs"]}
            assert R.rel(os.path.join(R.remedy_dir("swap", "plain"), "manifest.json")) in inputs
            assert R.rel(R.CTX_FREEZE_PATH) in inputs and R.CTX_CODE in inputs
            pr = doc["readings"]["primary"]
            assert set(pr["E2_a"]) == set(R.REMEDIES) and all(set(pr["E2_a"][r]) == set(R.ARMS) for r in R.REMEDIES)
            assert all(pr["E2_a"][r]["appearance"]["role"].startswith("reported") for r in R.REMEDIES)
            assert set(doc["readings"]["sensitivity"]) == {"zero"}
            assert (doc["bootstrap"]["b"], doc["bootstrap"]["seed"], doc["bootstrap"]["n_columns"]) == (10000, 0, 50)
            geo = doc["tight_mask_geometry_kat1"]
            assert geo["noise"]["n"] == geo["zero"]["n"] == 150
            assert geo["zero"]["n_some_true_box_outside_kept_region"] == 0
            md = R.render_md(doc)
            assert not re.search(CODE_RE, md) and "Kat_2" not in md and not re.search(r"\b[12]d_[A-Z]", md)
            assert "- Tight masking with localizer noise: in %d of 150 Kat_1 crops" % (
                geo["noise"]["n_some_true_box_outside_kept_region"]) in md
            assert "of 30,000 composites more than a quarter" in md and "rectangular seam" in md
            # the cost reading: records tied to the hashed heads (fast: sim_validation alone)
            hashed = R.check_preds_sha()
            assert R.sim_validation(hashed, quiet)["swap"]["clutter"]["records_belong_to_hashed_heads"]
            pt, js = TH.model_paths(R.models_root("tight"), "plain", 1)
            with open(js, "rb") as f:
                js_good = f.read()
            with open(pt, "rb") as f:
                pt_good = f.read()
            put(js, R._json_bytes(dict(json.loads(js_good), model={"path": R.rel(pt), "sha256": "0" * 64})))
            assert "does not belong" in expect_exit(R.sim_validation, hashed, quiet)    # a record of another head
            put(js, js_good)
            put(pt, pt_good + b"x")
            assert "does not belong" in expect_exit(R.sim_validation, hashed, quiet)    # the head changed
            put(pt, pt_good)
            put(js, R._json_bytes(dict(json.loads(js_good), val_macro_f1=0.5)))
            assert "training record's macro-F1" in expect_exit(R.sim_validation, hashed, quiet)
            put(js, js_good)
            idx = R.pred_index_path("swap")
            with open(idx, "rb") as f:
                idx_good = f.read()
            put(idx, idx_good + b" ")
            assert "preds.sha256" in expect_exit(R.sim_validation, hashed, quiet)       # not the hashed index
            put(idx, idx_good)
            sv_csv = os.path.join(R.pred_dir("tight", "sim_val"), "appearance_seed2.csv")
            with open(sv_csv, "rb") as f:
                sv_good = f.read()
            put(sv_csv, sv_good + b"\n")
            assert "preds.sha256" in expect_exit(R.sim_validation, hashed, quiet)       # not the hashed CSV
            put(sv_csv, sv_good)
            assert R.sim_validation(hashed, quiet)["tight"]["plain"]["equals_training_record"]
            # the composite summaries: a manifest.json of another manifest, or of a preview, is refused
            mj = os.path.join(R.remedy_dir("swap", "appearance"), "manifest.json")
            with open(mj, "rb") as f:
                mj_good = f.read()
            put(mj, R._json_bytes(dict(json.loads(mj_good), manifest_sha256="0" * 64)))
            assert "does not describe" in expect_exit(R.swap_composites)
            put(mj, R._json_bytes(dict(json.loads(mj_good), preview_limit_per_class=2)))
            assert "does not describe" in expect_exit(R.swap_composites)
            put(mj, R._json_bytes(dict(json.loads(mj_good), partners=dict(_composite_block(), n_other_split=5))))
            assert "registered partner rule" in expect_exit(R.swap_composites)        # partners across the splits
            put(mj, mj_good)
            assert R.swap_composites()[0] == doc["swap_composites"]
        REPORT_DATA["analyse_sandbox"] = {
            "hashed_files": len(rec), "checks_hold": True, "kat1_rows": ck["kat1_rows_from_manifest"],
            "registered_equal_final_kat1_summary": True, "records_belong_to_hashed_heads": True,
            "kat1_tight_masks_with_some_offset": {v: geo[v]["n_some_true_box_outside_kept_region"]
                                                  for v in R.VARIANTS},
            "markdown_without_codes_or_kat2": True}
    finally:
        R.REM = saved
        shutil.rmtree(sb, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ reproduction
def test_repro_rule_fake():
    """Decision 9: the check passes on byte-identical predictions only. train_head.train, load_arm and the assembly
    are replaced by fakes on a tiny synthetic set (the registered head and CSV are only read): a head that does not
    reproduce the registered predictions fails the check, whether training is deterministic or not."""
    import torch
    import train_head as TH
    saved = (R.assemble, TH.load_arm, TH.train)
    state = torch.random.get_rng_state()
    rng = np.random.default_rng(4)
    tiny = {"ids": np.array(["f%04d" % i for i in range(30)]),
            "split": np.array(["val" if i % 3 == 0 else "train" for i in range(30)]),
            "y": np.array([i % 3 for i in range(30)], dtype=np.int64),
            "X": rng.normal(size=(30, 768)).astype(np.float32)}

    def fake_train(fixed: bool):
        def train(arm, seed, *, out_root, data=None, summary=True, log=print, **_k):
            if fixed:
                torch.manual_seed(1234)
            hp = {k: TH.HP[k] for k in ("in_dim", "hidden", "n_classes", "dropout")}
            model = TH.MLPHead(hp["in_dim"], hp["hidden"], hp["n_classes"], hp["dropout"])
            blob = {"format": "cmp728_head_v1", "arch": hp, "classes": list(TH.CLASSES), "arm": arm, "seed": int(seed),
                    "best_epoch": 1, "val_macro_f1": 0.5, "state_dict": model.state_dict()}
            pt, _ = TH.model_paths(out_root, arm, seed)
            os.makedirs(os.path.dirname(pt), exist_ok=True)
            torch.save(blob, pt)
            return {}
        return train
    try:
        R.assemble = lambda *a, **k: dict(tiny)
        TH.load_arm = lambda *a, **k: dict(tiny)
        for fixed in (True, False):
            TH.train = fake_train(fixed)
            rec = R.repro_check("plain", log=quiet)
            assert rec["preds_sim_csv_bytes_equal"] is False and rec["weights_equal_registered"] is False
            assert rec["train_head_deterministic_on_cpu"] is fixed
            assert rec["passed"] is False, rec                     # also when training is not deterministic
    finally:
        R.assemble, TH.load_arm, TH.train = saved
        torch.random.set_rng_state(state)


def test_repro_check_plain():
    if not RUN_REPRO:
        print("    (reproduction check skipped: --no-repro)")
        return
    t0 = time.time()
    rec = R.repro_check("plain", log=quiet)
    assert rec["data_equal_train_head_load_arm"] is True
    assert rec["passed"] is True and rec["preds_sim_csv_bytes_equal"] is True, rec
    REPORT_DATA["repro_plain_seed0"] = {k: rec[k] for k in (
        "pt_bytes_equal_registered", "weights_equal_registered", "preds_sim_csv_bytes_equal", "pred_mismatches",
        "max_abs_prob_diff", "best_epoch", "registered_best_epoch", "val_macro_f1", "registered_val_macro_f1",
        "train_head_deterministic_on_cpu", "how_determinism_was_judged", "passed")}
    REPORT_DATA["repro_plain_seed0"]["seconds"] = round(time.time() - t0, 1)
    print("    reproduction (plain, seed 0): predictions byte-identical %s, weights identical %s, deterministic %s"
          % (rec["preds_sim_csv_bytes_equal"], rec["weights_equal_registered"],
             rec["train_head_deterministic_on_cpu"]))


# ------------------------------------------------------------------------------------------------ run-all
def test_run_all_guards():
    before = R.sha256_file(R.STAMPS) if os.path.exists(R.STAMPS) else None
    assert R.main(["run-all", "--confirm-sha256", "0" * 64]) == 2
    assert R.main(["run-all", "--confirm-sha256", "not-a-hash"]) == 2
    assert R.main(["run-all", "--confirm-sha256", "0" * 64, "--gpu-allow", "ksdeui.exe"]) == 2
    assert (R.sha256_file(R.STAMPS) if os.path.exists(R.STAMPS) else None) == before
    assert R.main(["analyse", "--expect-sha256", "0" * 64]) == 2
    for argv in (["real-masks", "--variant", "noise"], ["features", "--real-tight", "--variant", "zero"],
                 ["predict", "--remedy", "tight"], ["analyse"]):
        assert R.main(argv) == 2, argv                               # real crops: only with --expect-sha256
    own = R.sha256_file(R.SCRIPT)
    assert expect_exit(R.main, ["features", "--real-tight", "--remedy", "tight", "--variant", "noise",
                                "--expect-sha256", own])
    assert expect_exit(R.main, ["features", "--remedy", "tight"])
    assert "Ollama" in expect_exit(R.main, ["features", "--remedy", "tight", "--arm", "plain", "--gpu-allow",
                                            "ollama.exe"])
    assert "Ollama" in expect_exit(R.main, ["features", "--real-tight", "--variant", "zero", "--gpu-allow",
                                            "llama-server.exe", "--expect-sha256", own])
    root = os.path.join(TMP, "runall_guard")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    st, lg = os.path.join(root, "s.stamps"), os.path.join(root, "logs")
    assert R.run_all(own, steps=[("never", ["env-probe"], False)], stamps=st, logs=lg,
                     gpu_allow=["ksdeui.exe", "Ollama App.exe"]) == 2
    assert not os.path.exists(st) and not os.path.exists(lg)            # nothing stamped, nothing run
    shutil.rmtree(root)
    steps = R.run_all_steps()
    gpu = [n for n, _, g in steps if g]
    assert gpu == ["features_%s_%s" % (r, a) for r in R.REMEDIES for a in R.ARMS] + \
        ["features_real_tight_noise", "features_real_tight_zero"]
    assert all(a[0] == "features" for n, a, g in steps if g) and all(a[0] != "features" for n, a, g in steps if not g)
    order = [n.split("_")[0] for n, _, _ in steps]
    rank = ["make", "real", "features", "repro", "train", "predict", "hash", "analyse"]
    assert order == sorted(order, key=rank.index)
    assert len(steps) == 6 + 2 + 8 + 3 + 18 + 2 + 1 + 1
    assert steps[-2][0] == "hash" and steps[-1][0] == "analyse"
    steps_g = R.run_all_steps(["ksdeui.exe"])                          # the allowed names go to the features steps
    assert [(n, g) for n, _, g in steps_g] == [(n, g) for n, _, g in steps]
    assert all(a1 == (a0 + ["--gpu-allow", "ksdeui.exe"] if g else a0)
               for (_, a0, g), (_, a1, _) in zip(steps, steps_g))
    base = {"CUDA_VISIBLE_DEVICES": "-1", "PATH": "x"}                    # run-all started with the GPU hidden
    g, c = R.step_env(True, base), R.step_env(False, {"PATH": "x"})
    assert "CUDA_VISIBLE_DEVICES" not in g and g["PATH"] == "x" and c["CUDA_VISIBLE_DEVICES"] == "-1"
    assert base["CUDA_VISIBLE_DEVICES"] == "-1"                           # the caller's environment is untouched


def test_run_all_dry():
    root = os.path.join(TMP, "runall")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    stamps, logs = os.path.join(root, "remedies.stamps"), os.path.join(root, "logs")
    pre = os.path.join(root, "preds.sha256")
    put(pre, b"# synthetic prediction hash file\n")
    # every step of the dry run is a CPU step (no test process may see the GPU); step_env's GPU branch is tested in
    # test_run_all_guards without starting a process
    steps = [("probe_cpu", ["env-probe"], False), ("hash", ["env-probe"], False), ("probe_cpu2", ["env-probe"], False),
             ("probe_fail", ["env-probe", "--fail"], False), ("never", ["env-probe"], False)]
    rc = R.run_all(R.sha256_file(R.SCRIPT).upper(), steps=steps, stamps=stamps, logs=logs, gpu_allow=["ksdeui.exe"],
                   preds_sha=pre)
    assert rc == 4, rc
    with open(stamps, encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert lines[0].startswith("# remedies run-all")
    assert lines[1] == "%s *scripts/cmp728/remedies.py" % R.sha256_file(R.SCRIPT)
    assert any(ln.endswith("*work/out/cmp728/models/plain_seed0.pt") for ln in lines)
    assert any(ln.endswith("*scripts/cmp728/context_ablation.py") for ln in lines)
    assert any(ln.endswith("*%s" % R.rel(R.CTX_FREEZE_PATH)) for ln in lines)
    assert 'gpu-allow ["ksdeui.exe"]' in lines
    assert any(ln.startswith("probe_cpu exit=0 ") for ln in lines) and any(ln.startswith("probe_cpu2 exit=0 ")
                                                                           for ln in lines)
    i = next(k for k, ln in enumerate(lines) if ln.startswith("hash exit=0 "))
    assert lines[i + 1] == "%s *%s" % (R.sha256_file(pre), R.rel(pre))      # stamped before the next step
    assert lines[i + 2].startswith("probe_cpu2 exit=0 ")
    assert lines[-1].startswith("STOP probe_fail failed") and not any(ln.startswith("never ") for ln in lines)
    for name in ("probe_cpu", "hash", "probe_cpu2", "probe_fail"):
        with open(os.path.join(logs, name + ".log"), encoding="utf-8") as f:
            assert "CUDA_VISIBLE_DEVICES=-1" in f.read()                 # each step its own process, GPU hidden
    assert not os.path.exists(os.path.join(logs, "never.log"))
    # 'hash' exits 0 but no hash file exists: stop before the next step
    os.remove(pre)
    stamps2, logs2 = os.path.join(root, "second.stamps"), os.path.join(root, "logs2")
    rc = R.run_all(R.sha256_file(R.SCRIPT), steps=[("hash", ["env-probe"], False), ("after", ["env-probe"], False)],
                   stamps=stamps2, logs=logs2, preds_sha=pre)
    assert rc == 3, rc
    with open(stamps2, encoding="utf-8") as f:
        lines2 = f.read().splitlines()
    assert lines2[-1].startswith("STOP hash exited 0 but") and not any(ln.startswith("after ") for ln in lines2)
    assert 'gpu-allow []' in lines2
    shutil.rmtree(root)


def _simulate_ctx_freeze() -> str:
    """The box code freeze file: the real one when it exists, else a simulated one in TMP (the current sha256)."""
    if os.path.isfile(R.CTX_FREEZE_PATH):
        return "the real freeze file %s" % R.rel(R.CTX_FREEZE_PATH)
    sim = os.path.join(TMP, "freeze", "ctx_ablation_code.sha256")
    put(sim, ("%s *%s\n" % (R.sha256_file(CA.__file__), R.CTX_CODE)).encode("utf-8"))
    R.CTX_FREEZE_PATH = sim
    print("    (%s does not exist yet: simulated in the test folder with the current context_ablation.py)"
          % R.rel(os.path.join(R.FREEZE, "ctx_ablation_code.sha256")))
    return "simulated in the test folder (the freeze file does not exist yet)"


def main():
    global SIM_N, RUN_REPRO, TMP, REPORT
    args = sys.argv[1:]
    if "--sim-n" in args:
        SIM_N = int(args[args.index("--sim-n") + 1])
    if "--tmp" in args:
        TMP = os.path.abspath(args[args.index("--tmp") + 1])
    if "--report" in args:
        REPORT = os.path.abspath(args[args.index("--report") + 1])
    RUN_REPRO = "--no-repro" not in args
    for keep in (R.ROOT, R.P, R.REM, os.path.join(R.REM, "test_report")):
        if os.path.abspath(keep).lower().startswith(TMP.lower().rstrip("\\/") + os.sep) \
                or os.path.abspath(keep).lower() == TMP.lower().rstrip("\\/"):
            raise SystemExit("refused: --tmp %s would remove %s" % (TMP, keep))
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP, exist_ok=True)
    # sim_render (imported by the preview test) creates numba's cache folder at import: keep it in TMP, so the suite
    # touches nothing in the project but its report folder
    os.environ["NUMBA_CACHE_DIR"] = os.path.join(TMP, "numba_cache")
    saved_ctx = R.CTX_FREEZE_PATH
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    try:
        REPORT_DATA["context_ablation_freeze"] = _simulate_ctx_freeze()
        for fn in tests:
            t0 = time.time()
            fn()
            print("ok  %-42s %.1f s" % (fn.__name__, time.time() - t0))
    finally:
        R.CTX_FREEZE_PATH = saved_ctx
        shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(REPORT, exist_ok=True)
    REPORT_DATA["script_sha256"] = R.sha256_file(R.SCRIPT)
    REPORT_DATA["test_sha256"] = R.sha256_file(os.path.abspath(__file__))
    REPORT_DATA["context_ablation_sha256"] = R.sha256_file(CA.__file__)
    REPORT_DATA["sim_n_per_class"] = SIM_N
    with open(os.path.join(REPORT, "test_report.json"), "w", encoding="utf-8") as f:
        json.dump(REPORT_DATA, f, indent=1)
    print("all %d tests passed" % len(tests))


if __name__ == "__main__":
    main()
