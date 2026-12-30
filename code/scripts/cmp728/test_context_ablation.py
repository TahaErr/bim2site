"""test_context_ablation.py -- CMP 728: tests of context_ablation.py (protocol Section 26). Plain asserts, no test
framework. CPU only. Synthetic images and predictions plus geometry-only checks: no real crop, real frame or twin
render is ever read, and no real-crop mask, feature or new real prediction is computed. One test runs the analysis
end to end on copies of the frozen ORIGINAL predictions (Kat_1 rows only) in a sandbox and prints nothing of it.

Run: CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 python -B scripts/cmp728/test_context_ablation.py [--sim-n K]
Covers:
- the imported course modules and the heads are their frozen versions; the module's source names no sealed path; its
  docstring names the original feature files among the files read whole;
- box mapping: frame -> crop -> frame round trip; a synthetic bright rectangle cut by croprule.cut lands on the mapped
  box within one pixel (enlarged, shrunk and unscaled windows, windows past the frame edges);
- raster cover rule and dilation; the four masks and the reencode_only control on synthetic images (filled pixels
  exactly 128 or exactly the blurred crop, every other pixel untouched, nothing filled by the control; the documented
  blur kernel); the masks step on synthetic crop files (manifest order and rectangles for every mode, bytes equal
  croprule.encode_jpeg of the masked image, idempotent rerun, refusal of changed output bytes and of a wrong source
  sha256);
- the true-box offset of a boxes record on synthetic boxes (shares counted by hand);
- real geometry: every Kat_1 row of both variants (300) recomputes its manifest window exactly through the function
  that cut it, with every pixel reader disabled; boxes lie inside their windows horizontally; zero rows carry no
  noise; the noise offsets move the windows away from the zero-noise views.json windows; the true (zero-noise) box of
  every noise row equals the box of the zero-variant crop of the same view, maps back to the frame, and its shares
  outside the box and the dilated box equal an independent pixel count; the zero variant has no offset;
- simulator box method on a handful of validation samples per class (--sim-n, default 2): windows equal poses.csv and
  sim_render.crop_window; the renderer's own ray caster puts the element prism (z 0.20-3.20 m) on the box's columns
  within one pixel and around its rows, and on the near-corner rows of sim_prism_rows within two pixels; the
  re-rendered label maps reproduce every manifest visibility field in all three arms; the plain render reproduces the
  stored JPEG byte for byte; the share of the visible target pixels inside the box and the grown box is measured and
  reported (not asserted: see the module docstring, decision 2); a contact sheet with the boxes and the target outline
  on the simulator crops is written for the eye check;
- the near corner over all 3,000 simulator validation poses (geometry only): the median, p90 and maximum above and
  below and the exact count of crops whose whole footprint leaves the grown box's rows are the figures the module
  docstring quotes, the exact count equals a row-mask recount and never exceeds the reach count; on synthetic
  records in a sandbox the boxes step counts exactly against the grown box's rows (a footprint 12 rows above and
  below a box whose grown box starts 12 rows out is not counted, one row more is), next to the reach count;
- bootstrap and rules on synthetic predictions: draws equal a brute-force recomputation over
  score.bootstrap_column_draws; differences are paired draw by draw; M1 (point and interval, C1 gate), M2 (strictly
  above 1/2) and C1 (>= 0.90) boundaries; missing or non-class predictions are refused; the Kat_1 column builder on a
  synthetic manifest, tours and labels; the orig cross-check against a synthetic summary; the assembled document
  (the reencode_only control next to M1 and C1, the box offset next to every noise reading, the Kat_2 scope naming
  the crops manifest, the prediction CSVs and the original feature files) and its markdown (no protocol or rule
  codes, no column ids, the number of resamples and columns from the result, the blur check, the coverage subset,
  the offset and near-corner lines with the exact count and the median, p90 and maximum, no near-corner line from a
  summary without the exact count, the appearance marker in the sensitivity table);
- the prediction-folder check: a valid sandbox folder passes; a changed, missing or extra prediction file, another
  masked manifest, another row count, another model count, a prediction mismatch or a probability difference above
  the tolerance are refused;
- the analysis end to end in a sandbox: every mode folder holds the Kat_1 rows of the frozen predictions and the val
  rows of preds_sim, with minimal index and reproduction records; it runs, the orig cross-check passes, every masked
  and control difference is exactly 0 with interval [0, 0], the orig shares (and one interval) equal a brute-force
  recomputation, older geometry files are ignored, and the markdown carries no rule code;
- the reproduction check on the first original feature rows (CPU; Kat_1 ids only), and its refusal of tampered rows;
- the masks -> features -> predict wiring in a sandbox on two SYNTHETIC crops (features.build_set on CPU, the frozen
  plain heads, the reproduction check limited to the first 8 original simulator rows): every written prediction file
  equals the heads applied to the written features, reruns keep every file, the real output folders are untouched;
- the CLI guard: masks, features and predict with --set real, and analyse, refuse with exit 2 before anything is read
  unless --expect-sha256 equals the script's sha256; the simulator steps need no sha256; preflight writes nothing;
- run-all refuses a wrong sha256 and writes nothing; --expect-sha256 refuses a changed script; only the features
  steps may see the GPU; with the right sha256 (dry run in a sandbox: preflight, a coverage step that fails before
  it reads anything, a features step, a predict step; stamps and logs in a temporary folder) it stamps the script and
  the frozen inputs, runs each step as its own process, stamps and skips the failing coverage diagnostic, and stops
  at the first other failing step (the features step, which is given no GPU and refuses before reading any masked
  crop); the real output folders (features, masked, preds, boxes, logs, stamps, analysis files) are untouched.
Temporary files go to work/out/cmp728/ctx_ablation/test_tmp/ and are removed. The simulator contact sheet and a JSON
report are kept in work/out/cmp728/ctx_ablation/test_report/.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # CPU only, before torch can start

import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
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

import context_ablation as CA  # noqa: E402
import croprule  # noqa: E402

TMP = os.path.join(CA.OUT, "test_tmp")
REPORT = os.path.join(CA.OUT, "test_report")
SIM_N = 2
REPORT_DATA: dict = {}
# the experiment's real outputs, captured before any test redirects CA.OUT / CA.FEAT_OUT / CA.STAMPS
GUARDED_DIRS = [CA.FEAT_OUT] + [os.path.join(CA.OUT, d) for d in ("masked", "preds", "boxes", "logs")]
GUARDED_FILES = [CA.STAMPS, CA.ANALYSIS_JSON, CA.ANALYSIS_MD]
CODE_RE = re.compile(r"\b[MC][12]\b")


def expect_exit(fn, *a, **k) -> str:
    try:
        fn(*a, **k)
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected a refusal from %s" % getattr(fn, "__name__", fn))


def real_outputs_listing() -> dict:
    """{path: (size, mtime_ns)} of every file in the experiment's real output folders (features, masked, preds,
    boxes, logs) and of its stamps and analysis files; a sandboxed test must leave it unchanged."""
    out = {}
    for d in GUARDED_DIRS:
        for base, _, names in os.walk(d):
            for n in names:
                st = os.stat(os.path.join(base, n))
                out[os.path.join(base, n)] = (st.st_size, st.st_mtime_ns)
    for p in GUARDED_FILES:
        if os.path.exists(p):
            st = os.stat(p)
            out[p] = (st.st_size, st.st_mtime_ns)
    return out


# ------------------------------------------------------------------------------------------------ guards
def test_frozen_and_source():
    CA.check_shared_code()
    CA.check_frozen("models")
    CA.check_frozen("real", ["work/out/cmp728/real/crops_manifest.csv"])
    src = open(CA.SCRIPT, encoding="utf-8").read()
    for bad in ("CLOSED_KEYS", "closed_labels", "closed_scores", "KEY_DIR", "p2_student", "visit2", "sealed/",
                "devkat1", "label_source", "closed-page-1", "closed_page_2", "floor_states", "etiket_sayfasi"):
        assert bad not in src, bad
    assert CA.ALL_MODES == CA.MODES + ("reencode_only",) and CA.CONTROL_MODE not in CA.MODE_PARTS
    doc = " ".join(CA.__doc__.split())
    assert "parse whole files (the manifest, the frozen prediction CSVs) and discard their Kat_2 rows; the " \
           "reproduction check loads the original feature files (features/real_<variant>.npz, both floors) whole " \
           "and compares Kat_1 rows only." in doc


# ------------------------------------------------------------------------------------------------ geometry
def test_box_mapping_round_trip_and_cut():
    rng = np.random.default_rng(1)
    for _ in range(500):
        k = int(rng.integers(30, 420))
        x0, y0 = int(rng.integers(-400, 1900)), int(rng.integers(-400, 1000))
        win = [x0, y0, x0 + 3 * k, y0 + 4 * k]
        a = np.sort(rng.uniform(x0, x0 + 3 * k, 2))
        b = np.sort(rng.uniform(y0 - 50, y0 + 4 * k + 50, 2))
        box = [a[0], b[0], a[1], b[1]]
        c = CA.frame_to_crop(box, win)
        assert np.allclose(CA.crop_to_frame(c, win), box, rtol=0, atol=1e-8)
        s = 576.0 / (3 * k)
        assert math.isclose(c[2] - c[0], (box[2] - box[0]) * s, rel_tol=1e-9)
        assert math.isclose(c[3] - c[1], (box[3] - box[1]) * s, rel_tol=1e-9)
        assert math.isclose(c[0], (box[0] - x0) * s, rel_tol=0, abs_tol=1e-9)
    try:
        CA.frame_to_crop([0, 0, 1, 1], [0, 0, 300, 300])
        raise AssertionError("a window that is not 3:4 was accepted")
    except ValueError:
        pass
    cases = [([700, 100, 1000, 500], [760, 150, 830, 430]),        # enlarged (INTER_CUBIC), s = 1.92
             ([300, 0, 1200, 1200], [600, 200, 800, 1000]),        # shrunk (INTER_AREA), past the frame bottom
             ([1500, -200, 2100, 600], [1700, 100, 1850, 500]),    # past the right and top edges
             ([10, 300, 586, 1068], [100, 400, 300, 900])]         # unscaled
    for win, rect in cases:
        frame = np.zeros((croprule.FRAME_H, croprule.FRAME_W, 3), np.uint8)
        frame[rect[1]:rect[3], rect[0]:rect[2]] = 255
        crop, _, _ = croprule.cut(frame, win)
        c = CA.frame_to_crop(rect, win)
        bright = crop[..., 1] > 191                     # the grey padding (128) is not bright
        ys = slice(int(math.ceil(c[1])) + 3, int(math.floor(c[3])) - 3)
        xs = slice(int(math.ceil(c[0])) + 3, int(math.floor(c[2])) - 3)
        cols = np.nonzero(bright[ys].any(axis=0))[0]
        rows = np.nonzero(bright[:, xs].any(axis=1))[0]
        assert abs(cols[0] - c[0]) <= 1.0 and abs(cols[-1] + 1 - c[2]) <= 1.0, (win, rect, c, cols[0], cols[-1])
        assert abs(rows[0] - c[1]) <= 1.0 and abs(rows[-1] + 1 - c[3]) <= 1.0, (win, rect, c, rows[0], rows[-1])
        r = CA.raster(c)
        assert abs(r[0] - cols[0]) <= 1 and abs(r[2] - (cols[-1] + 1)) <= 1
        assert abs(r[1] - rows[0]) <= 1 and abs(r[3] - (rows[-1] + 1)) <= 1


def test_raster_dilation_and_masks():
    import cv2
    assert CA.raster([10.2, 20.0, 30.0, 40.7]) == (10, 20, 30, 41)
    assert CA.raster([10.0, 20.0, 30.0, 40.0]) == (10, 20, 30, 40)
    assert CA.raster([-5.5, -3.0, 600.0, 800.0]) == (0, 0, 576, 768)
    assert CA.raster([580.0, 10.0, 600.0, 20.0]) == (0, 0, 0, 0)
    assert CA.raster([100.0, 800.0, 200.0, 900.0]) == (0, 0, 0, 0)
    assert np.allclose(CA.dilate([100.0, 120.0, 200.0, 300.0]), [88.48, 108.48, 211.52, 311.52], rtol=0, atol=1e-9)
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, (768, 576, 3), dtype=np.uint8)
    blurred = CA.blur_image(img)
    assert (blurred == cv2.GaussianBlur(img, (97, 97), 16, sigmaY=16, borderType=cv2.BORDER_REFLECT_101)).all()
    yy, xx = np.mgrid[0:768, 0:576]

    def cover(r):                                       # independent cover rule (pixel area overlaps the rectangle)
        return (xx + 1 > r[0]) & (xx < r[2]) & (yy + 1 > r[1]) & (yy < r[3])

    for cb in ([200.3, 150.7, 380.2, 600.9], [-20.0, 400.0, 100.0, 900.0], [0.0, 0.0, 576.0, 768.0],
               [700.0, 10.0, 800.0, 20.0], [288.0, 384.0, 288.5, 384.5]):
        box_px, dil_px = CA.raster(cb), CA.raster(CA.dilate(cb))
        for mode in CA.MODES:
            region, fill = CA.MODE_PARTS[mode]
            sel = ~cover(CA.dilate(cb)) if region == "elem_only" else cover(cb)
            assert (CA.fill_region(mode, box_px, dil_px, img.shape) == sel).all(), (cb, mode)
            out = CA.mask_image(img, mode, box_px, dil_px, blurred)
            assert (out[~sel] == img[~sel]).all()
            if fill == "grey":
                assert (out[sel] == CA.GREY).all()
            else:
                assert (out[sel] == blurred[sel]).all()
            assert (CA.mask_image(img, mode, box_px, dil_px) == out).all()      # blur computed on demand
            dec = cv2.imdecode(np.frombuffer(croprule.encode_jpeg(out, CA.JPEG_Q), np.uint8), cv2.IMREAD_COLOR)
            assert dec.shape == (768, 576, 3)
        assert CA.mask_rect_text("elem_only_grey", box_px, dil_px) == " ".join(map(str, dil_px))
        assert CA.mask_rect_text("ctx_only_blur", box_px, dil_px) == " ".join(map(str, box_px))
        # the control: nothing is filled, the copy is the crop itself (and a copy, not the same array)
        assert not CA.fill_region(CA.CONTROL_MODE, box_px, dil_px, img.shape).any()
        ctl = CA.mask_image(img, CA.CONTROL_MODE, box_px, dil_px, blurred)
        assert (ctl == img).all() and ctl is not img
        assert CA.mask_rect_text(CA.CONTROL_MODE, box_px, dil_px) == ""
    assert CA.MODE_PARTS == {"elem_only_grey": ("elem_only", "grey"), "ctx_only_grey": ("ctx_only", "grey"),
                             "elem_only_blur": ("elem_only", "blur"), "ctx_only_blur": ("ctx_only", "blur")}


def test_masks_pipeline_synthetic():
    import cv2
    root = os.path.join(TMP, "masks")
    shutil.rmtree(root, ignore_errors=True)
    src = os.path.join(root, "src")
    os.makedirs(src)
    rng = np.random.default_rng(3)
    recs = []
    for i in range(3):
        img = rng.integers(0, 256, (768, 576, 3), dtype=np.uint8)
        img[200:500, 150:420] = (40 * i, 120, 200)
        jpg = croprule.encode_jpeg(img, 90)
        p = os.path.join(src, "t%d.jpg" % i)
        with open(p, "wb") as f:
            f.write(jpg)
        cb = [100.0 + 10 * i, 50.5, 300.25, 700.0]
        recs.append({"id": "t%d" % i, "orig_path": p, "orig_sha256": CA.sha256_bytes(jpg),
                     "box_px": " ".join(map(str, CA.raster(cb))),
                     "dil_px": " ".join(map(str, CA.raster(CA.dilate(cb))))})
    out_root = os.path.join(root, "out")
    prov = CA.run_masks("sim", "plain", workers=2, recs=recs, out_root=out_root)
    assert prov["modes"] == list(CA.ALL_MODES) and prov["control_mode"] == "reencode_only"
    rows = CA.read_masked("sim", "plain", root=out_root)
    assert [(r["mode"], r["id"]) for r in rows] == [(m, "t%d" % i) for m in CA.ALL_MODES for i in range(3)]
    for r in rows:
        with open(CA._abs(r["path"]), "rb") as f:
            data = f.read()
        assert CA.sha256_bytes(data) == r["sha256"] and r["set"] == "sim" and r["variant_or_arm"] == "plain"
        rec = recs[int(r["id"][1:])]
        bp, dp = CA._ints(rec["box_px"]), CA._ints(rec["dil_px"])
        assert r["box"] == CA.mask_rect_text(r["mode"], bp, dp) and r["orig_sha256"] == rec["orig_sha256"]
        with open(rec["orig_path"], "rb") as f:
            orig = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
        assert data == croprule.encode_jpeg(CA.mask_image(orig, r["mode"], bp, dp), 90)
        if r["mode"] == CA.CONTROL_MODE:                 # decoded and encoded again, nothing filled
            assert data == croprule.encode_jpeg(orig, 90) and r["box"] == ""
    man = os.path.join(out_root, "manifest.csv")
    sha = CA.sha256_file(man)
    CA.run_masks("sim", "plain", workers=1, recs=recs, out_root=out_root)            # idempotent rerun
    assert CA.sha256_file(man) == sha
    victim = CA._abs(rows[0]["path"])
    with open(victim, "wb") as f:
        f.write(b"other bytes")
    assert "never replaces" in expect_exit(CA.run_masks, "sim", "plain", workers=1, recs=recs, out_root=out_root)
    bad = [dict(recs[0], orig_sha256="0" * 64)]
    expect_exit(CA.run_masks, "sim", "plain", workers=1, recs=bad, out_root=os.path.join(root, "out2"))
    shutil.rmtree(root)


def test_true_box_offset_synthetic():
    def rec_of(window, box_frame):
        return CA.box_record("x", "real", "noise", window, box_frame, "p", "0" * 64)

    rec = rec_of([0, 0, 576, 768], [100.0, 100.0, 200.0, 300.0])     # scale 1: crop = frame
    assert rec["box_px"] == "100 100 200 300" and rec["dil_px"] == "88 88 212 312"
    same = CA.true_box_offset(rec, [100.0, 100.0, 200.0, 300.0])
    assert same == {"true_box_crop": rec["box_crop"], "true_outside_box_share": "0.0", "true_outside_dil_share": "0.0"}
    t = CA.true_box_offset(rec, [120.0, 100.0, 220.0, 300.0])         # 20 px to the right
    assert CA._floats(t["true_box_crop"]) == (120.0, 100.0, 220.0, 300.0)
    assert float(t["true_outside_box_share"]) == 20 * 200 / (100 * 200)          # columns 200-219
    assert float(t["true_outside_dil_share"]) == 8 * 200 / (100 * 200)           # columns 212-219
    t = CA.true_box_offset(rec, [95.0, 90.0, 195.0, 290.0])           # 5 px left, 10 px up: inside the dilation
    assert float(t["true_outside_dil_share"]) == 0.0
    assert float(t["true_outside_box_share"]) == (100 * 200 - 95 * 190) / (100 * 200)
    t = CA.true_box_offset(rec, [700.0, 100.0, 800.0, 300.0])         # no pixel in the crop
    assert t["true_outside_box_share"] == "" and t["true_outside_dil_share"] == ""
    rec2 = rec_of([-288, 0, 864, 1536], [100.0, 100.0, 200.0, 300.0])   # scale 0.5, window offset
    t = CA.true_box_offset(rec2, [100.0, 100.0, 200.0, 300.0])
    assert t["true_outside_box_share"] == "0.0" and t["true_box_crop"] == rec2["box_crop"]
    summ = CA._true_offset_summary([dict(rec, **CA.true_box_offset(rec, b)) for b in
                                    ([100.0, 100.0, 200.0, 300.0], [120.0, 100.0, 220.0, 300.0],
                                     [700.0, 100.0, 800.0, 300.0])])
    assert summ["n"] == 3 and summ["n_true_box_outside_crop"] == 1 and summ["true_outside_box_share"]["n"] == 2
    assert summ["n_some_true_box_outside_box"] == 1 and summ["n_some_true_box_outside_dilated_box"] == 1
    assert summ["edge_offset_px"]["n_horizontal_edge_above_dilation"] == 2       # 20 px and 600 px
    assert CA._intersect((0, 0, 10, 10), (10, 0, 20, 10)) == (0, 0, 0, 0)
    assert CA._intersect((0, 0, 10, 10), (5, 5, 20, 20)) == (5, 5, 10, 10)


def test_real_windows_geometry():
    import cv2
    RF = CA._real_frames()

    def boom(*a, **k):
        raise AssertionError("a pixel reader was called during a geometry step")

    saved = (RF.read_frame, cv2.imread, cv2.imdecode)
    RF.read_frame, cv2.imread, cv2.imdecode = boom, boom, boom
    yy, xx = np.mgrid[0:768, 0:576]

    def mask(r):                                        # a pixel rectangle as a boolean image
        return (xx >= r[0]) & (xx < r[2]) & (yy >= r[1]) & (yy < r[3])

    try:
        cam = croprule.load_camera(CA.REAL_FLOOR_CODE)
        summary, moved, rows, recs = {}, 0, {}, {}
        for v in CA.VARIANTS:
            rows[v] = CA.real_rows(v)
            assert len(rows[v]) == 150 and all(r["floor"] == "Kat_1" and r["crop_id"].startswith(v + "_1d_")
                                               for r in rows[v])
            recs[v] = [CA.real_box(r, RF, cam) for r in rows[v]]
            for r, rec in zip(rows[v], recs[v]):
                win = CA._ints(rec["window"])
                bf, bc = CA._floats(rec["box_frame"]), CA._floats(rec["box_crop"])
                bp, dp = CA._ints(rec["box_px"]), CA._ints(rec["dil_px"])
                assert win == tuple(int(r[k]) for k in ("x0", "y0", "x1", "y1"))
                assert win[0] < bf[0] < bf[2] < win[2] and 0 < bc[0] < bc[2] < 576
                assert dp[0] <= bp[0] < bp[2] <= dp[2] and dp[1] <= bp[1] < bp[3] <= dp[3]
                assert rec["orig_path"] == r["crop_path"] and rec["orig_sha256"] == r["sha256"]
                if v == "zero":
                    assert (float(r["noise_dx"]), float(r["noise_dy"]), float(r["noise_dpsi_deg"])) == (0, 0, 0)
                else:
                    moved += list(win) != list(RF.view_by_item(r["view_item"])["window"])
            summary[v] = CA._box_summary(recs[v])
        assert moved > 0, "the noise offsets never moved a window"
        # the true (zero-noise) box: the zero-variant box of the same view; its shares by an independent count
        zero = {(r["column_id"], r["tour"]): rec for r, rec in zip(rows["zero"], recs["zero"])}
        noise_true = []
        for r, rec in zip(rows["noise"], recs["noise"]):
            tb = CA.real_true_box(r, RF, cam)
            z = zero[(r["column_id"], r["tour"])]
            assert z["view_item"] == r["view_item"] and list(CA._floats(z["box_frame"])) == tb
            t = CA.true_box_offset(rec, tb)
            assert np.allclose(CA.crop_to_frame(CA._floats(t["true_box_crop"]), CA._ints(rec["window"])), tb,
                               rtol=0, atol=1e-6)
            tm = mask(CA.raster(CA._floats(t["true_box_crop"])))
            n = int(tm.sum())
            assert n > 0
            ob = int((tm & ~mask(CA._ints(rec["box_px"]))).sum()) / n
            od = int((tm & ~mask(CA._ints(rec["dil_px"]))).sum()) / n
            assert math.isclose(float(t["true_outside_box_share"]), ob, rel_tol=0, abs_tol=1e-12)
            assert math.isclose(float(t["true_outside_dil_share"]), od, rel_tol=0, abs_tol=1e-12)
            assert 0.0 <= od <= ob <= 1.0
            noise_true.append(dict(rec, **t))
        for r, rec in zip(rows["zero"], recs["zero"]):                    # the zero variant has no offset
            t = CA.true_box_offset(rec, CA.real_true_box(r, RF, cam))
            assert t["true_box_crop"] == rec["box_crop"] and t["true_outside_box_share"] == "0.0" \
                and t["true_outside_dil_share"] == "0.0"
        offset = CA._true_offset_summary(noise_true)
        assert offset["n"] == 150 and offset["n_true_box_outside_crop"] == 0
        bad = dict(CA.real_rows("noise")[0])
        bad["x1"] = str(int(bad["x1"]) + 3)
        assert "recomputed window" in expect_exit(CA.real_box, bad, RF, cam)
        assert "does not match" in expect_exit(CA.real_true_box, dict(bad, frame="other.jpg"), RF, cam)
    finally:
        RF.read_frame, cv2.imread, cv2.imdecode = saved
    REPORT_DATA["real_boxes"] = {"summary": summary, "noise_windows_moved_from_zero_noise_view": moved,
                                 "noise_true_box_offset": offset}
    print("  real boxes: median share of the crop inside the box %.3f (noise) / %.3f (zero); %d noise windows "
          "moved by the pose noise" % (summary["noise"]["box_area_share"]["median"],
                                      summary["zero"]["box_area_share"]["median"], moved))
    print("  noise true-box offset: median share outside the box %.3f, outside the grown box %.3f; %d of 150 crops "
          "with some of it outside the grown box; %d with a horizontal edge offset above the dilation"
          % (offset["true_outside_box_share"]["median"], offset["true_outside_dil_share"]["median"],
             offset["n_some_true_box_outside_dilated_box"],
             offset["edge_offset_px"]["n_horizontal_edge_above_dilation"]))


def prism_mask(S, cam, window, corners, z0=CA.Z_LO, z1=CA.Z_HI):
    """Pixels whose centre ray hits the footprint prism z0..z1, by sim_render's own ray caster."""
    pl = S._PrismList()
    pl.add(S._ccw(corners), z0, z1, 0, S.P_CONCRETE, S.M_CONC)
    arr = pl.finalize()
    R, O = S._cam(cam)
    W, H = CA.OUT_WH
    dirs, inframe = S._rays(R, window, W, H)
    tb, pb, fb = S._buffers(H, W)
    S._cast_set(arr, O, R, window, W, H, dirs, inframe, tb, pb, fb, 0)
    return pb >= 0


def test_sim_box_method():
    import cv2
    S, D = CA._sim_modules()
    elements = croprule.load_elements()
    items = {arm: {it["man"]["sample_id"]: it for it in CA.sim_val_rows(arm)} for arm in CA.ARMS}
    picks, seen = [], Counter()
    for sid in sorted(items["plain"]):
        it = items["plain"][sid]
        if seen[it["man"]["label"]] < SIM_N:
            picks.append(it)
            seen[it["man"]["label"]] += 1
    cov = {arm: {c: [] for c in CA.CLASSES} for arm in CA.ARMS}
    tiles, near = [], []
    for it in picks:
        sid, pose = it["man"]["sample_id"], it["pose"]
        rec = CA.sim_box(it, "plain", elements, S)
        win = list(CA._ints(rec["window"]))
        bf, bp = CA._floats(rec["box_frame"]), CA._ints(rec["box_px"])
        for arm in ("appearance", "clutter"):              # the same pose: the same box in every arm
            other = CA.sim_box(items[arm][sid], arm, elements, S)
            assert all(other[k] == rec[k] for k in ("window", "box_frame", "box_crop", "box_px", "dil_px"))
        pm = prism_mask(S, CA.sim_camera(pose), win, elements[pose["target_key"]]["corners"])
        cols, rows = np.nonzero(pm.any(axis=0))[0], np.nonzero(pm.any(axis=1))[0]
        if bf[1] >= 0 and bf[3] <= croprule.FRAME_H:       # every silhouette sample inside the frame rows
            assert abs(int(cols[0]) - bp[0]) <= 1 and abs(int(cols[-1]) + 1 - bp[2]) <= 1, (sid, cols[[0, -1]], bp)
        assert rows[0] <= bp[1] + 1 and rows[-1] + 1 >= bp[3] - 1, (sid, rows[[0, -1]], bp)
        # the near corner: the whole prism's rows by projection against the ray caster, where they lie in the frame
        pr = CA.sim_prism_rows(pose, elements, win)
        nc = CA.near_corner_px(rec, pr)
        assert pr is not None and nc[0] >= 0 and nc[1] >= 0, (sid, pr, nc)
        fy = CA.crop_to_frame([0.0, float(pr[0]), 1.0, float(pr[1])], win)
        if fy[1] >= 1.0:
            assert abs(int(rows[0]) - pr[0]) <= 2, (sid, rows[0], pr)
        if fy[3] <= croprule.FRAME_H - 1.0:
            assert abs(int(rows[-1]) + 1 - pr[1]) <= 2, (sid, rows[-1], pr)
        near.append([int(nc[0]), int(nc[1])])
        p = D.sample_pose(int(pose["index"]))
        o = S.render_crop(p["plain_scene"], p["camera"], p["window"], "plain", D._restore(p["state"]),
                          p["target_key"])
        assert hashlib.sha256(S.encode_crop(o)).hexdigest() == items["plain"][sid]["man"]["sha256"], sid
        for arm in CA.ARMS:
            res = CA.coverage_one(CA.coverage_task(items[arm][sid], arm, rec))
            n = res["n_target_px"]
            assert res["in_box_px"] <= res["in_dil_px"] <= n
            assert res["out_below_px"] + res["out_side_px"] + res["out_above_px"] == n - res["in_dil_px"]
            cov[arm][it["man"]["label"]].append(res)
            _, tm, _, _ = CA.sim_target_map(int(pose["index"]), arm)
            assert int(tm.sum()) == n
            img = cv2.imread(os.path.join(CA.ROOT, items[arm][sid]["man"]["img"]))   # a simulator render
            edge = tm & ~cv2.erode(tm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            img[edge] = (255, 0, 255)
            b, d = bp, CA._ints(rec["dil_px"])
            cv2.rectangle(img, (b[0], b[1]), (b[2] - 1, b[3] - 1), (0, 0, 255), 2)
            cv2.rectangle(img, (d[0], d[1]), (d[2] - 1, d[3] - 1), (0, 255, 0), 1)
            img = cv2.resize(img, (192, 256), interpolation=cv2.INTER_AREA)
            cv2.putText(img, "%s %s %s" % (sid, it["man"]["label"][:7], arm[:5]), (3, 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (255, 255, 255), 1)
            tiles.append(img)
    summ = CA._near_corner_summary([tuple(v) for v in near] + [None])
    assert summ["n"] == len(near) and summ["n_not_measured"] == 1
    report = {}
    for arm in CA.ARMS:
        report[arm] = {}
        for c in CA.CLASSES:
            rr = [r for r in cov[arm][c] if r["n_target_px"] > 0]
            n = sum(r["n_target_px"] for r in rr)
            report[arm][c] = {"samples": len(cov[arm][c]), "no_visible_target": len(cov[arm][c]) - len(rr),
                              "share_in_box": (sum(r["in_box_px"] for r in rr) / n) if n else None,
                              "share_in_dilated_box": (sum(r["in_dil_px"] for r in rr) / n) if n else None}
            low = report[arm][c]["share_in_dilated_box"]
            print("  coverage %-10s %-12s in box %s, in grown box %s%s" % (
                arm, c, "%.3f" % report[arm][c]["share_in_box"] if n else "n/a", "%.3f" % low if n else "n/a",
                "   (below 0.95)" if n and low < 0.95 else ""))
    print("  near corner (rows above, below the box): %s" % near)
    os.makedirs(REPORT, exist_ok=True)
    per_row = 6
    while len(tiles) % per_row:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)])
    cv2.imwrite(os.path.join(REPORT, "sim_box_sheet.jpg"), sheet)
    REPORT_DATA["sim_box_method"] = {"samples": [it["man"]["sample_id"] for it in picks], "coverage": report,
                                     "near_corner_rows_above_below": near,
                                     "sheet": CA.rel(os.path.join(REPORT, "sim_box_sheet.jpg")),
                                     "sheet_legend": "red: element box; green: grown box; magenta: outline of the "
                                                     "visible target"}


def test_near_corner_figures():
    """The near-corner figures of the module docstring (decision 2) are the boxes step's own measurement over all
    3,000 simulator validation poses (the arms share the poses; run_boxes in a sandbox): median, p90 and maximum above
    and below, and the exact count of crops whose whole footprint leaves the grown box's rows, which a row-mask
    recount confirms and which never exceeds the reach count. Geometry only: no image is read."""
    root = os.path.join(TMP, "near_all")
    shutil.rmtree(root, ignore_errors=True)
    before = real_outputs_listing()
    saved = CA.OUT
    CA.OUT = os.path.join(root, "ctx")
    try:
        near = CA.run_boxes("sim", "plain")["summary"]["near_corner_rows_px"]
        recs = CA.read_boxes("sim", "plain")
    finally:
        CA.OUT = saved
        shutil.rmtree(root, ignore_errors=True)
    assert real_outputs_listing() == before
    assert near["n"] == 3000 and near["n_not_measured"] == 0, near
    elements = croprule.load_elements()
    poses = {it["man"]["sample_id"]: it["pose"] for it in CA.sim_val_rows("plain")}
    prs = [CA.sim_prism_rows(poses[r["id"]], elements, CA._ints(r["window"])) for r in recs]
    exact = 0
    for rec, pr in zip(recs, prs):                       # rows as boolean masks: prism rows outside the grown box's
        d = CA._ints(rec["dil_px"])
        prism, grown = np.zeros(CA.OUT_WH[1], bool), np.zeros(CA.OUT_WH[1], bool)
        prism[pr[0]:pr[1]] = True
        grown[d[1]:d[3]] = True
        exact += bool((prism & ~grown).any())
    reach = sum(max(v) > CA.DILATE_FRAC * CA.OUT_WH[0] for v in (CA.near_corner_px(r, p) for r, p in zip(recs, prs)))
    assert near["n_outside_dilated_box_rows"] == exact and near["n_beyond_dilation"] == reach, (near, exact, reach)
    assert exact <= reach, (exact, reach)
    got = tuple(near[k][s] for s in ("median", "p90", "max") for k in ("above_px", "below_px"))
    doc = " ".join(CA.__doc__.split())
    quoted = "a median of %g px above and %g px below, p90 %g and %g px, at most %g and %g px" % got
    assert quoted in doc and "a few pixels" not in doc, quoted
    assert "leaves the rows of the dilated box: %s of %s)" % ("{:,}".format(exact), "{:,}".format(near["n"])) in doc
    REPORT_DATA["near_corner_all_val_poses"] = {"n": near["n"], "above_px": near["above_px"],
                                                "below_px": near["below_px"], "n_outside_dilated_box_rows": exact,
                                                "n_beyond_dilation": reach}
    print("  near corner over %d val poses: %s; %d crops leave the grown box's rows (reach above the dilation: %d)"
          % (near["n"], quoted, exact, reach))


def test_near_corner_exact_count():
    """run_boxes' simulator near-corner count is exact against the grown box's pixel rows, next to the reach count:
    on synthetic records in a sandbox (scale 1, box rows 100-299, grown box rows 88-311), a footprint 12 rows above
    and below stays inside the grown box's rows although both reaches exceed the 11.52 px dilation; one more row
    above or below is counted; an unmeasured footprint is left out. Nothing outside the sandbox is written."""
    root = os.path.join(TMP, "near")
    shutil.rmtree(root, ignore_errors=True)
    before = real_outputs_listing()
    rec = CA.box_record("s0", "sim", "plain", [0, 0, 576, 768], [100.0, 100.0, 200.0, 300.0], "p", "0" * 64)
    assert rec["box_px"] == "100 100 200 300" and rec["dil_px"] == "88 88 212 312"
    prisms = [(88, 312),            # 12 rows above and below: reaches above the dilation, inside the grown box's rows
              (87, 300),            # 13 rows above: outside
              (100, 313),           # 13 rows below: outside
              (95, 305),            # 5 rows above and below: inside
              None]                 # not measured
    items = [{"pose": {"k": k}, "man": {}} for k in range(len(prisms))]
    saved = (CA.OUT, CA.sim_val_rows, CA.sim_box, CA.sim_prism_rows)
    CA.OUT = os.path.join(root, "ctx")
    CA.sim_val_rows = lambda arm: items
    CA.sim_box = lambda it, arm, elements, S=None: dict(rec, id="s%d" % it["pose"]["k"], label="concrete",
                                                        target_key="t", index=str(it["pose"]["k"]))
    CA.sim_prism_rows = lambda pose, elements, window, out_wh=CA.OUT_WH: prisms[pose["k"]]
    try:
        near = CA.run_boxes("sim", "plain")["summary"]["near_corner_rows_px"]
        with open(os.path.join(CA.OUT, "boxes", "sim_plain.json"), encoding="utf-8") as f:
            written = json.load(f)["summary"]["near_corner_rows_px"]
    finally:
        CA.OUT, CA.sim_val_rows, CA.sim_box, CA.sim_prism_rows = saved
        shutil.rmtree(root, ignore_errors=True)
    assert near == written
    assert near["n"] == 4 and near["n_not_measured"] == 1 and math.isclose(near["dilation_px"], 11.52)
    assert near["n_beyond_dilation"] == 3 and near["n_outside_dilated_box_rows"] == 2, near
    assert "n_beyond_dilation" in near["definition"] and "n_outside_dilated_box_rows" in near["definition"]
    assert real_outputs_listing() == before


# ------------------------------------------------------------------------------------------------ analysis logic
def synthetic_real(seed: int, p: dict, n_cols: int = 50):
    """Columns, their crops and {mode: {(arm, seed): {crop_id: pred}}} with starter_bars probability p[mode][arm]
    (the reencode_only control only when p holds it; it is drawn last, so the other modes stay as they were)."""
    rng = np.random.default_rng(seed)
    cols = [("Kat_1", "1d_C%02d" % i) for i in range(n_cols)]
    crops = {c: ["noise_%s_tour%d" % (c[1], t) for t in range(1 + i % 3)] for i, c in enumerate(cols)}
    runs = {}
    for mode in [m for m in ("orig", "elem_only", "ctx_only", CA.CONTROL_MODE) if m in p]:
        runs[mode] = {(arm, s): {cid: ("starter_bars" if rng.random() < p[mode][arm] else
                                       ("formwork" if rng.random() < 0.1 else "concrete"))
                                 for c in cols for cid in crops[c]}
                      for arm in CA.ARMS for s in CA.SEEDS}
    return cols, crops, runs


def test_bootstrap_pairing_and_rules():
    S = CA._score()
    p = {"orig": {"plain": 0.6, "appearance": 0.07, "clutter": 0.4},
         "elem_only": {"plain": 0.1, "appearance": 0.05, "clutter": 0.4},
         "ctx_only": {"plain": 0.9, "appearance": 0.7, "clutter": 0.8}}
    cols, crops, runs = synthetic_real(4, p, n_cols=12)
    B = 400
    W = CA.bootstrap_weights(len(cols), b=B, seed=5)
    assert (W == CA.bootstrap_weights(len(cols), b=B, seed=5)).all() and (W.sum(axis=1) == len(cols)).all()
    sh = {m: CA.model_share(cols, crops, runs[m], "plain", W) for m in runs}
    draws = list(S.bootstrap_column_draws(len(cols), B, 5))
    for m in runs:
        per = []
        for s in CA.SEEDS:
            pr = runs[m][("plain", s)]
            cnt = [sum(pr[i] == "starter_bars" for i in crops[c]) for c in cols]
            tot = [len(crops[c]) for c in cols]
            assert sh[m]["per_seed"][s] == Fraction(sum(cnt), sum(tot))
            per.append([sum(cnt[j] for j in idx) / sum(tot[j] for j in idx) for idx in draws])
        assert np.allclose(sh[m]["draws"], np.mean(per, axis=0), rtol=0, atol=1e-12)
        assert sh[m]["point"] == sum(sh[m]["per_seed"].values(), Fraction(0)) / 3
    d = CA.paired(sh["elem_only"], sh["orig"])
    raw = sh["elem_only"]["draws"] - sh["orig"]["draws"]
    assert d["ci95"] == S.percentile_interval(np.where(np.abs(raw) < S.SNAP, 0.0, raw))
    assert d["point"] == sh["elem_only"]["point"] - sh["orig"]["point"]
    assert math.isclose(d["share_draws_ge_0"], float(np.mean(raw >= 0)), abs_tol=1e-12)
    # rules, at their boundaries
    half = {"point": Fraction(1, 2)}
    quarter = {"point": Fraction(1, 4)}
    r = CA.m1_reading(half, quarter, {"ci95": [-0.3, -0.1]}, True)
    assert r["verdict"] == "holds" and r["difference"] == -0.25 and r["difference_ci95"] == [-0.3, -0.1]
    assert CA.m1_reading(half, quarter, {"ci95": [-0.3, 0.0]}, True)["verdict"] == "does not hold"
    assert CA.m1_reading(half, half, {"ci95": [-0.3, -0.1]}, True)["verdict"] == "does not hold"
    assert CA.m1_reading(half, quarter, {"ci95": [-0.3, -0.1]}, False)["verdict"] == "not interpretable"
    assert CA.m1_reading(half, quarter, {"ci95": [-0.3, -0.1]}, None)["verdict"] == "holds"
    above = {a: {"point": Fraction(51, 100)} for a in CA.ARMS}
    assert CA.m2_reading(above)["verdict"] == "holds"
    assert CA.m2_reading(dict(above, appearance={"point": Fraction(1, 2)}))["verdict"] == "does not hold"
    assert CA.c1_pass(Fraction(9, 10)) and not CA.c1_pass(Fraction(899, 1000))
    # missing and non-class predictions are refused
    broken = {k: dict(v) for k, v in runs["orig"].items()}
    del broken[("plain", 1)][crops[cols[0]][0]]
    expect_exit(CA.model_share, cols, crops, broken, "plain", W)
    broken = {k: dict(v) for k, v in runs["orig"].items()}
    broken[("plain", 2)][crops[cols[1]][0]] = "invalid"
    expect_exit(CA.model_share, cols, crops, broken, "plain", W)
    expect_exit(CA.model_share, cols, crops, {k: v for k, v in runs["orig"].items() if k[1] != 2}, "plain", W)


def synthetic_sim(arm: str, recall: float, ctx_sb: float, seed: int):
    rng = np.random.default_rng(seed)
    ids = ["s%05d" % i for i in range(300)]
    labels = {i: CA.CLASSES[k % 3] for k, i in enumerate(ids)}
    runs = {}
    for mode in ("orig",) + CA.ALL_MODES:
        r = {}
        for s in CA.SEEDS:
            pr = {}
            for i in ids:
                if mode.startswith("elem_only") and labels[i] == "concrete":
                    pr[i] = "concrete" if rng.random() < recall else "starter_bars"
                elif mode.startswith("ctx_only") and labels[i] != "starter_bars":
                    pr[i] = "starter_bars" if rng.random() < ctx_sb else labels[i]
                else:
                    pr[i] = labels[i]
            r[(arm, s)] = pr
        runs[mode] = r
    return ids, labels, runs


def fake_geometry() -> dict:
    """A geometry block as analyse() carries it, with distinctive numbers for the markdown checks."""
    tbo = {"n": 150, "n_true_box_outside_crop": 0, "true_outside_box_share": {"median": 0.0421, "max": 0.2083},
           "true_outside_dil_share": {"median": 0.0001, "max": 0.1456}, "n_some_true_box_outside_box": 139,
           "n_some_true_box_outside_dilated_box": 35,
           "edge_offset_px": {"n_horizontal_edge_above_dilation": 49, "dilation_px": 11.52}}
    by_class = {c: {"n_samples": 100, "n_no_visible_target": 0, "pooled_share_in_box": 0.8,
                    "pooled_share_in_dilated_box": 0.9} for c in CA.CLASSES}
    near = {"n": 3000, "n_not_measured": 0, "above_px": {"median": 6.0, "p90": 18.0, "max": 49.0},
            "below_px": {"median": 5.0, "p90": 17.0, "max": 61.0}, "n_beyond_dilation": 1088,
            "n_outside_dilated_box_rows": 1033, "dilation_px": 11.52}
    return {"boxes": {"real_noise": {"n": 150, "box_area_share": {"median": 0.27}, "dil_area_share": {"median": 0.31},
                                     "true_box_offset": tbo},
                      "real_zero": None,
                      "sim_plain": {"n": 3000, "box_area_share": {"median": 0.2}, "dil_area_share": {"median": 0.25},
                                    "near_corner_rows_px": near}},
            "coverage": {"plain": {"n_samples": 300, "limit_per_class": 100, "by_class": by_class},
                         "appearance": {"n_samples": 3000, "limit_per_class": None, "by_class": by_class},
                         "clutter": None},
            "true_box_offset": {"real_noise": tbo, "real_zero": {"n": 150, "offset": "none"}},
            "ignored_older_versions": []}


def test_assemble_and_markdown():
    p = {"orig": {"plain": 0.6, "appearance": 0.07, "clutter": 0.4},
         "elem_only": {"plain": 0.05, "appearance": 0.05, "clutter": 0.38},
         "ctx_only": {"plain": 0.9, "appearance": 0.7, "clutter": 0.8},
         CA.CONTROL_MODE: {"plain": 0.58, "appearance": 0.08, "clutter": 0.41}}
    cols, crops, runs = synthetic_real(6, p)
    W = CA.bootstrap_weights(len(cols), b=1000, seed=0)
    raw = {(v, f): CA.real_table(cols, crops, runs, W) for v in CA.VARIANTS for f in CA.FILLS}
    sim = {}
    for k, (arm, recall) in enumerate((("plain", 0.97), ("appearance", 0.95), ("clutter", 0.6))):
        ids, labels, sruns = synthetic_sim(arm, recall, 0.3, 10 + k)
        sim[arm] = CA.sim_from_runs(ids, labels, sruns, arm)
    assert sim["plain"]["grey"]["c1_pass"] and not sim["clutter"]["grey"]["c1_pass"]
    assert sim["plain"]["reencode_only"]["role"] == "descriptive control, not a rule"
    assert sim["plain"]["reencode_only"]["concrete_recall"]["exact"] == "1/1"       # the control equals the labels
    assert set(sim["plain"]["answer_shares_by_true_class"]) == {"orig"} | set(CA.ALL_MODES)
    exact = sum(Fraction(sum(sruns[("orig")][("clutter", s)][i] == "concrete" for i in ids if labels[i] == "concrete"),
                         100) for s in CA.SEEDS) / 3
    assert exact == 1                                  # orig answers equal the labels in this synthetic set
    res = CA.assemble(raw, sim, W.shape[0])
    pr = res["primary"]
    assert pr["M1"]["plain"]["verdict"] == "holds"
    assert pr["M1"]["clutter"]["verdict"] == "not interpretable"          # C1 fails for clutter
    assert pr["M1"]["clutter"]["c1_pass"] is False and pr["M1"]["appearance"]["role"].startswith("reported")
    assert pr["M2"]["verdict"] == "holds"
    # the control sits next to M1 and is the paired difference of the table; it never enters a verdict
    t = res["real_shares"]["noise"]["grey"]["plain"]
    ctl = pr["M1"]["plain"]["reencode_only_control"]
    assert ctl["role"] == "descriptive control, not a rule"
    assert ctl["difference"] == t["paired_differences"]["reencode_only_minus_orig"]["difference"]
    assert ctl["difference_ci95"] == t["paired_differences"]["reencode_only_minus_orig"]["ci95"]
    assert ctl["reencode_only_share"] == t["starter_bars_share"]["reencode_only"]["share"]
    raw_noctl = {(v, f): CA.real_table(cols, crops, {m: r for m, r in runs.items() if m != CA.CONTROL_MODE}, W)
                 for v in CA.VARIANTS for f in CA.FILLS}
    res_noctl = CA.assemble(raw_noctl, sim, W.shape[0])
    assert all(res_noctl["primary"]["M1"][a]["verdict"] == pr["M1"][a]["verdict"] for a in CA.ARMS)
    assert "reencode_only_control" not in res_noctl["primary"]["M1"]["plain"]
    assert set(res["sensitivity"]) == {"zero_grey", "noise_blur", "zero_blur"}
    assert pr["box_offset"] == {"available": False, "see": "geometry.true_box_offset.real_noise"}
    assert res["sensitivity"]["zero_grey"]["box_offset"]["offset"] == "none"
    assert "_raw" not in json.dumps(res)
    s = res["real_shares"]["noise"]["grey"]["plain"]["starter_bars_share"]["orig"]
    assert set(s) == {"share", "exact", "ci95", "per_seed", "answers_summed_over_seeds", "crops_per_seed"}
    assert "H1" not in res["what"] and "Kat_2" in res["scope"]["kat_2"]
    assert "parse whole files (the crops manifest, the frozen prediction CSVs, the original feature files) and " \
           "discard their Kat_2 rows" in res["scope"]["kat_2"]
    md = CA.render_md(res)

    def sensitivity_cells(text):                        # the 9 rows of the sensitivity table, as cells
        rows = [ln for ln in text.splitlines()
                if ln.startswith(("| no noise, grey |", "| noise, blur |", "| no noise, blur |"))]
        assert len(rows) == 9, rows
        return [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in rows]

    for cells in sensitivity_cells(md):                 # appearance is reported, not a rule: marked in every row
        assert len(cells) == 8 and cells[6].endswith(" (reported only)") == (cells[1] == "appearance"), cells
        assert cells[6].replace(" (reported only)", "") in ("holds", "does not hold", "not interpretable"), cells
    assert not CODE_RE.search(md), CODE_RE.search(md)
    assert not re.search(r"\bD\d{1,2}\b", md) and "1d_" not in md and "S90" not in md and "P0" not in md
    for head in ("## Share of starter-bar answers", "## Registered readings", "## Sensitivity", "## Limits"):
        assert head in md, head
    assert "1,000 resamples of the 50 columns" in md and "10,000" not in md          # from the result
    assert "surroundings drive the answers" in md and "surroundings alone read as starter bars" in md
    assert "blur fill's own simulator check" in md and "re-encoded only" in md
    assert "its offset was not available" in md and "can reach above or below it, its foot" in md
    assert "a few pixels" not in md and "beyond the grown box in" not in md          # no geometry: no near-corner line
    json.dumps(res)                                     # JSON-ready
    # with a geometry block: offset next to the noise readings, near corner, coverage subset
    res_g = CA.assemble(raw, sim, W.shape[0], geometry=fake_geometry())
    assert res_g["primary"]["box_offset"]["available"] and res_g["primary"]["box_offset"]["n"] == 150
    assert res_g["sensitivity"]["noise_blur"]["box_offset"] == res_g["primary"]["box_offset"]
    md_g = CA.render_md(res_g)
    assert not CODE_RE.search(md_g) and not re.search(r"\bD\d{1,2}\b", md_g)
    assert "a median share of 0.042 of the element's true (zero-noise) box lies outside the box and 0.000 outside " \
           "the grown box, and 35 of 150 crops have some of it outside the grown box (at most 0.146)" in md_g
    assert "reaches a median of 6 px above and 5 px below the box" in md_g
    assert "beyond the grown box in 1,033 of 3,000 crops" in md_g and "1,088" not in md_g     # the exact count
    assert "can reach above or below it (in the simulator's validation crops a median of 6 px above and 5 px below, " \
           "p90 18 and 17 px, at most 49 and 61 px), its foot" in md_g and "a few pixels" not in md_g
    for cells in sensitivity_cells(md_g):
        assert cells[6].endswith(" (reported only)") == (cells[1] == "appearance"), cells
    g_old = fake_geometry()                             # a summary without the exact count: no near-corner figures
    del g_old["boxes"]["sim_plain"]["near_corner_rows_px"]["n_outside_dilated_box_rows"]
    md_old = CA.render_md(CA.assemble(raw, sim, W.shape[0], geometry=g_old))
    assert "beyond the grown box in" not in md_old and "can reach above or below it, its foot" in md_old
    assert "more than the 11.52 px dilation from that side of the box, inward or outward, in 49 crops" in md_g
    assert "- Simulator plain validation crops: median share" in md_g
    assert "simulator plain (a subset: the first 100 validation crops per class)" in md_g
    assert "simulator appearance:" in md_g and "simulator clutter" not in md_g
    assert md_g.count("The crops without noise have no such offset") == 2
    p2 = dict(p, ctx_only={"plain": 0.9, "appearance": 0.2, "clutter": 0.8})
    cols, crops, runs = synthetic_real(7, p2)
    raw2 = {(v, f): CA.real_table(cols, crops, runs, W) for v in CA.VARIANTS for f in CA.FILLS}
    assert CA.assemble(raw2, sim, W.shape[0])["primary"]["M2"]["verdict"] == "does not hold"


def test_real_columns_and_orig_check_synthetic():
    S = CA._score()
    root = os.path.join(TMP, "columns")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    keys = sorted(k for k in S.expected_columns(["Kat_1"])["Kat_1"])[:50]
    man, tours, items = [], [], []
    for v in CA.VARIANTS:
        for col in keys:
            for t in range(3):
                man.append({"crop_id": "%s_%s_tour%d" % (v, col, t), "variant": v, "floor": "Kat_1", "tour": t,
                            "column_id": col})
    for t in range(3):
        for col in S.expected_columns(["Kat_1"])["Kat_1"]:
            tours.append({"floor": "Kat_1", "tour": str(t), "column_id": col,
                          "status": "captured" if col in keys else "unreachable"})
    for col in keys:
        items.append({"floor": "Kat_1", "column_id": col, "label": "concrete", "time": "2026-01-01T00:00:00"})
    paths = {"MANIFEST": os.path.join(root, "m.csv"), "TOURS": os.path.join(root, "t.json"),
             "USER_LABELS": os.path.join(root, "l.json"), "FINAL_SUMMARY": os.path.join(root, "s.json")}
    with open(paths["MANIFEST"], "wb") as f:
        f.write(CA._csv_bytes(man, ["crop_id", "variant", "floor", "tour", "column_id"]))
    with open(paths["TOURS"], "w", encoding="utf-8") as f:
        json.dump({"items": tours}, f)
    with open(paths["USER_LABELS"], "w", encoding="utf-8") as f:
        json.dump({"labeler": "user", "pass": 1, "items": items}, f)
    saved = {k: getattr(CA, k) for k in paths}
    try:
        for k, v in paths.items():
            setattr(CA, k, v)
        log = []
        cols, crops = CA.real_columns("noise", log)
        assert cols == sorted(("Kat_1", c) for c in keys) and all(len(crops[c]) == 3 for c in cols)
        assert all(i.startswith("noise_") for c in cols for i in crops[c])
        W = CA.bootstrap_weights(len(cols), b=50, seed=0)
        runs = {(a, s): {i: ("starter_bars" if (sum(map(ord, i)) + s) % 3 == 0 else "concrete")
                         for c in cols for i in crops[c]} for a in CA.ARMS for s in CA.SEEDS}
        shares = {a: CA.model_share(cols, crops, runs, a, W) for a in CA.ARMS}
        doc = {"sets": {"registered_noise": {"n_scored_crops": 150, "models": {
            a: {"predicted_counts_summed_over_seeds": dict(shares[a]["counts"], no_valid_prediction=0)}
            for a in CA.ARMS}}}}
        with open(paths["FINAL_SUMMARY"], "w", encoding="utf-8") as f:
            json.dump(doc, f)
        assert CA.check_orig_against_summary("noise", shares) == {a: True for a in CA.ARMS}
        doc["sets"]["registered_noise"]["models"]["clutter"]["predicted_counts_summed_over_seeds"]["concrete"] += 1
        with open(paths["FINAL_SUMMARY"], "w", encoding="utf-8") as f:
            json.dump(doc, f)
        expect_exit(CA.check_orig_against_summary, "noise", shares)
        with open(paths["USER_LABELS"], "w", encoding="utf-8") as f:
            json.dump({"labeler": "user", "pass": 1, "items": [dict(items[0], label="formwork")] + items[1:]}, f)
        assert "labelled concrete" in expect_exit(CA.real_columns, "noise", [])
    finally:
        for k, v in saved.items():
            setattr(CA, k, v)
    shutil.rmtree(root)


# ------------------------------------------------------------------------------------------------ prediction folders
def kept_rows_csv(src: str, keep: set) -> bytes:
    """The header and the rows of a frozen prediction CSV whose crop_id is in `keep`, as text. The other rows (e.g.
    Kat_2 rows) are parsed by the CSV reader and discarded on their id; none of their values is used."""
    with open(src, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(rows[0])
    kept = [r for r in rows[1:] if r and r[0] in keep]
    assert len(kept) == len(keep) and rows[0][0] == "crop_id", src
    w.writerows(kept)
    return buf.getvalue().encode("utf-8")


def write_pred_folder(set_name: str, key: str, data: dict, n_rows: int) -> dict:
    """In the current CA.OUT (a sandbox): a masked manifest and, as run_predict lays them out, every mode folder with
    data[(model, seed)] as <model>_seed<k>.csv, index.json and a minimal repro_check.json. Returns the index."""
    tag = CA._tag(set_name, key)
    man = os.path.join(CA.masked_dir(set_name, key), "manifest.csv")
    os.makedirs(os.path.dirname(man), exist_ok=True)
    with open(man, "wb") as f:
        f.write(("id,mode\nsandbox,%s\n" % tag).encode("utf-8"))
    folder = CA.preds_dir(set_name, key)
    files = {}
    for mode in CA.ALL_MODES:
        os.makedirs(os.path.join(folder, mode), exist_ok=True)
        for (model, seed), d in sorted(data.items()):
            out = os.path.join(folder, mode, "%s_seed%d.csv" % (model, seed))
            with open(out, "wb") as f:
                f.write(d)
            files[CA.rel(out)] = CA.sha256_bytes(d)
    frozen = CA.freeze_record("models")
    names = ["%s_seed%d" % k for k in sorted(data)]
    index = {"what": "sandbox", "set": tag, "files_sha256": files,
             "models": {n: {"path": "work/out/cmp728/models/%s.pt" % n,
                            "sha256": frozen["work/out/cmp728/models/%s.pt" % n]} for n in names},
             "masked_manifest_sha256": CA.sha256_file(man)}
    repro = {"set": tag, "n_rows": n_rows, "tolerance": CA.REPRO_TOL,
             "models": {n: {"pred_mismatches": 0, "max_abs_prob_diff": 0.0} for n in names}}
    for name, doc in (("index.json", index), ("repro_check.json", repro)):
        with open(os.path.join(folder, name), "wb") as f:
            f.write(CA._json_bytes(doc))
    return index


def test_check_preds_index():
    root = os.path.join(TMP, "index")
    shutil.rmtree(root, ignore_errors=True)
    before = real_outputs_listing()
    saved = CA.OUT
    CA.OUT = os.path.join(root, "ctx")
    try:
        cases = (("real", "noise", [(a, s) for a in CA.ARMS for s in CA.SEEDS], 150),
                 ("sim", "clutter", [("clutter", s) for s in CA.SEEDS], 3000))
        for set_name, key, runs, n_rows in cases:
            data = {k: ("crop_id,model,seed,pred\nx,%s,%d,concrete\n" % k).encode("utf-8") for k in runs}

            def fresh():
                shutil.rmtree(os.path.join(CA.OUT, "preds"), ignore_errors=True)
                shutil.rmtree(os.path.join(CA.OUT, "masked"), ignore_errors=True)
                return write_pred_folder(set_name, key, data, n_rows)

            fresh()
            ok = CA.check_preds_index(set_name, key)
            assert ok["n_files"] == len(CA.ALL_MODES) * len(runs) and ok["n_rows"] == n_rows
            assert ok["models"] == sorted("%s_seed%d" % k for k in runs)
            folder = CA.preds_dir(set_name, key)
            first = os.path.join(folder, "elem_only_grey", "%s_seed0.csv" % runs[0][0])
            with open(os.path.join(folder, "ctx_only_blur", "notes.csv"), "w", encoding="utf-8") as f:
                f.write("not a prediction file\n")                          # not *_seed*.csv: allowed
            CA.check_preds_index(set_name, key)

            def refused(change, needle):
                fresh()
                change()
                msg = expect_exit(CA.check_preds_index, set_name, key)
                assert needle in msg, (needle, msg)

            def edit_json(name, fn):
                def change():
                    p = os.path.join(folder, name)
                    with open(p, encoding="utf-8") as f:
                        doc = json.load(f)
                    fn(doc)
                    with open(p, "wb") as f:
                        f.write(CA._json_bytes(doc))
                return change

            def write(path, data_=b"other bytes"):
                def change():
                    with open(path, "wb") as f:
                        f.write(data_)
                return change

            refused(write(first), "differ from index.json")
            refused(lambda: os.remove(first), "missing or differ")
            refused(write(os.path.join(folder, "reencode_only", "vlm_seed0.csv")), "other prediction files")
            refused(write(os.path.join(CA.masked_dir(set_name, key), "manifest.csv")), "current masked manifest")
            refused(edit_json("repro_check.json", lambda d: d.update(n_rows=n_rows - 1)), "does not cover")
            refused(edit_json("repro_check.json", lambda d: d["models"].pop(sorted(d["models"])[0])),
                    "does not cover")
            refused(edit_json("index.json", lambda d: d["models"].pop(sorted(d["models"])[-1])), "does not name")
            refused(edit_json("repro_check.json",
                              lambda d: d["models"][sorted(d["models"])[0]].update(pred_mismatches=1)),
                    "failed reproduction")
            refused(edit_json("repro_check.json",
                              lambda d: d["models"][sorted(d["models"])[0]].update(max_abs_prob_diff=2e-6)),
                    "failed reproduction")
            refused(edit_json("index.json", lambda d: d.update(set="sim_plain" if set_name == "real" else "real_zero")),
                    "is not the prediction index")
            refused(lambda: os.remove(os.path.join(folder, "repro_check.json")), "is missing")

            def stray_entry():                                  # a listed, intact file outside the mode folders
                p = os.path.join(folder, "extra", "plain_seed0.csv")
                os.makedirs(os.path.dirname(p), exist_ok=True)
                write(p, b"x")()
                edit_json("index.json", lambda d: d["files_sha256"].update({CA.rel(p): CA.sha256_bytes(b"x")}))()

            refused(stray_entry, "outside its mode folders")
    finally:
        CA.OUT = saved
        shutil.rmtree(root, ignore_errors=True)
    assert real_outputs_listing() == before


def test_analyse_end_to_end_sandbox():
    """analyse(write=False) in a sandbox whose every mode folder holds the frozen ORIGINAL predictions (the Kat_1 rows
    of preds/<variant>/, the val rows of preds_sim/), with minimal index and reproduction records: it runs, the orig
    cross-check passes, every masked and control difference is exactly 0 with interval [0, 0], and the orig shares
    equal a brute-force recomputation. Nothing of the result is printed; nothing outside the sandbox is written."""
    S = CA._score()
    root = os.path.join(TMP, "analyse")
    shutil.rmtree(root, ignore_errors=True)
    before = real_outputs_listing()
    saved = CA.OUT
    CA.OUT = os.path.join(root, "ctx")
    try:
        kat1 = {}
        for v in CA.VARIANTS:
            kat1[v] = CA.real_rows(v)
            keep = {r["crop_id"] for r in kat1[v]}
            data = {(a, s): kept_rows_csv(os.path.join(CA.P, "preds", v, "%s_seed%d.csv" % (a, s)), keep)
                    for a in CA.ARMS for s in CA.SEEDS}
            write_pred_folder("real", v, data, 150)
        for arm in CA.ARMS:
            keep = {it["man"]["sample_id"] for it in CA.sim_val_rows(arm)}
            data = {(arm, s): kept_rows_csv(CA.preds_sim_path(arm, s), keep) for s in CA.SEEDS}
            write_pred_folder("sim", arm, data, 3000)
        for v in CA.VARIANTS:                                       # geometry of this very script, in the sandbox
            CA.run_boxes("real", v)
        old = os.path.join(CA.OUT, "boxes", "sim_plain_coverage.json")
        with open(old, "wb") as f:                                  # a coverage summary of another script version
            f.write(CA._json_bytes({"script_sha256": "0" * 64, "n_samples": 1, "limit_per_class": 1,
                                    "by_class": {}}))
        res = CA.analyse(write=False)
    finally:
        CA.OUT = saved
    try:
        chk = res["checks"]
        assert chk["orig_counts_equal_final_kat1_summary"] == {v: {a: True for a in CA.ARMS} for v in CA.VARIANTS}
        assert sorted(chk["prediction_folders"]) == ["real_noise", "real_zero", "sim_appearance", "sim_clutter",
                                                     "sim_plain"]
        assert all(f["n_files"] == (45 if t.startswith("real") else 15) for t, f in chk["prediction_folders"].items())
        for v in CA.VARIANTS:
            for fill in CA.FILLS:
                for arm in CA.ARMS:
                    t = res["real_shares"][v][fill][arm]
                    assert set(t["starter_bars_share"]) == {"orig", "reencode_only", "elem_only", "ctx_only"}
                    for k, d in t["paired_differences"].items():
                        assert d["difference"] == 0.0 and d["exact"] == "0/1" and d["ci95"] == [0.0, 0.0], (v, k)
                    so = t["starter_bars_share"]["orig"]
                    assert all(t["starter_bars_share"][m]["exact"] == so["exact"] for m in t["starter_bars_share"])
        # the orig shares by brute force: the Kat_1 rows of the frozen CSVs, read here with the csv module
        for v in CA.VARIANTS:
            ids = [r["crop_id"] for r in kat1[v]]
            for arm in CA.ARMS:
                per = []
                for s in CA.SEEDS:
                    with open(os.path.join(CA.P, "preds", v, "%s_seed%d.csv" % (arm, s)), encoding="utf-8",
                              newline="") as f:
                        pred = {r["crop_id"]: r["pred"] for r in csv.DictReader(f) if r["crop_id"] in set(ids)}
                    per.append(Fraction(sum(pred[i] == "starter_bars" for i in ids), len(ids)))
                want = sum(per, Fraction(0)) / 3
                got = res["real_shares"][v]["grey"][arm]["starter_bars_share"]["orig"]
                assert got["exact"] == "%d/%d" % (want.numerator, want.denominator) and got["share"] == float(want)
                assert got["per_seed"] == {str(s): float(x) for s, x in zip(CA.SEEDS, per)}
                assert got["crops_per_seed"] == 150
                if v == "noise" and arm == "plain":                  # and one interval, draw by draw
                    cols = sorted({r["column_id"] for r in kat1[v]})
                    cnt, tot = [], []
                    for s in CA.SEEDS:
                        with open(os.path.join(CA.P, "preds", v, "%s_seed%d.csv" % (arm, s)), encoding="utf-8",
                                  newline="") as f:
                            pred = {r["crop_id"]: r["pred"] for r in csv.DictReader(f) if r["crop_id"] in set(ids)}
                        cnt.append([sum(pred[r["crop_id"]] == "starter_bars" for r in kat1[v] if r["column_id"] == c)
                                    for c in cols])
                        tot.append([sum(1 for r in kat1[v] if r["column_id"] == c) for c in cols])
                    draws = [np.mean([sum(cnt[k][j] for j in idx) / sum(tot[k][j] for j in idx) for k in range(3)])
                             for idx in S.bootstrap_column_draws(len(cols), S.BOOT_B, S.BOOT_SEED)]
                    assert len(cols) == 50 and np.allclose(got["ci95"], S.percentile_interval(np.asarray(draws)),
                                                           rtol=0, atol=1e-12)
        for arm in CA.ARMS:                                          # the simulator: every mode equals orig
            sim = res["simulator"][arm]
            assert all(d == sim["answer_shares_by_true_class"]["orig"]
                       for d in sim["answer_shares_by_true_class"].values())
            assert sim["grey"]["c1_concrete_recall_elem_only"]["exact"] == sim["orig"]["concrete_recall"]["exact"]
            assert sim["reencode_only"]["concrete_recall"]["exact"] == sim["orig"]["concrete_recall"]["exact"]
        geo = res["geometry"]
        assert geo["true_box_offset"]["real_noise"]["n"] == 150 and geo["true_box_offset"]["real_zero"]["offset"] \
            == "none"
        assert geo["coverage"]["plain"] is None and any(p.endswith("sim_plain_coverage.json")
                                                        for p in geo["ignored_older_versions"])
        assert res["primary"]["box_offset"]["available"]
        assert res["bootstrap"]["b"] == 10000 and res["bootstrap"]["n_columns"] == 50
        md = CA.render_md(res)
        assert not CODE_RE.search(md) and not re.search(r"\bD\d{1,2}\b", md) and "1d_" not in md
        assert "10,000 resamples of the 50 columns" in md
        assert any(i["path"].endswith("index.json") for i in res["inputs"])
        json.dumps(res)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    assert real_outputs_listing() == before


# ------------------------------------------------------------------------------------------------ predictions
def test_features_predict_wiring_sandbox():
    """masks -> features (features.build_set on CPU) -> predict on two SYNTHETIC crops in a sandbox; the
    reproduction check runs on the first 8 original simulator rows only."""
    import train_head as TH
    root = os.path.join(TMP, "sandbox")
    shutil.rmtree(root, ignore_errors=True)
    before = real_outputs_listing()
    saved = (CA.OUT, CA.FEAT_OUT, CA.repro_check)
    orig_repro = CA.repro_check
    CA.OUT, CA.FEAT_OUT = os.path.join(root, "ctx"), os.path.join(root, "feat")
    CA.repro_check = lambda s, k, m, limit=None: orig_repro(s, k, m, limit=8)
    try:
        src = os.path.join(root, "src")
        os.makedirs(src)
        yy, xx = np.mgrid[0:768, 0:576]
        recs = []
        for i in range(2):
            img = np.dstack([(xx * 255 // 575), (yy * 255 // 767), np.full_like(xx, 60 + 90 * i)]).astype(np.uint8)
            img[150:650, 220:360] = (90, 90, 95)
            jpg = croprule.encode_jpeg(img, 90)
            p = os.path.join(src, "s9%04d.jpg" % i)
            with open(p, "wb") as f:
                f.write(jpg)
            cb = [220.0, 150.0, 360.0, 650.0]
            recs.append({"id": "s9%04d" % i, "orig_path": p, "orig_sha256": CA.sha256_bytes(jpg),
                         "box_px": " ".join(map(str, CA.raster(cb))),
                         "dil_px": " ".join(map(str, CA.raster(CA.dilate(cb))))})
        CA.run_masks("sim", "plain", workers=1, recs=recs, out_root=CA.masked_dir("sim", "plain"))
        out = CA.run_features("sim", "plain", device="cpu", batch_size=8, num_workers=0)
        assert sorted(out) == sorted(CA.ALL_MODES) and all(v["n"] == 2 and v["status"] == "written"
                                                           for v in out.values())
        assert all(v["status"] == "kept" for v in CA.run_features("sim", "plain", device="cpu", batch_size=8,
                                                                  num_workers=0).values())
        idx = CA.run_predict("sim", "plain")
        assert len(idx["files_sha256"]) == len(CA.ALL_MODES) * len(CA.SEEDS)
        for mode in CA.ALL_MODES:
            ids, X, _, meta = TH._load_npz(CA.ctx_features_path("sim", "plain", mode))
            assert list(ids) == ["s90000", "s90001"] and meta["set"] == "ctx_sim_plain_%s" % mode
            for s in CA.SEEDS:
                model, _ = TH.load_head(os.path.join(CA.P, "models", "plain_seed%d.pt" % s))
                want = TH.predictions_csv(list(ids), "plain", s, TH.predict_proba(model, X))
                with open(os.path.join(CA.preds_dir("sim", "plain"), mode, "plain_seed%d.csv" % s), "rb") as f:
                    assert f.read() == want
        CA.run_predict("sim", "plain")                                  # idempotent
        with open(os.path.join(CA.preds_dir("sim", "plain"), "repro_check.json"), encoding="utf-8") as f:
            rc = json.load(f)
        assert rc["n_rows"] == 8 and all(v["pred_mismatches"] == 0 for v in rc["models"].values())
        # the folder check accepts exactly this layout once the record covers the full split
        assert "does not cover" in expect_exit(CA.check_preds_index, "sim", "plain")
        rc["n_rows"] = CA.N_SIM_VAL
        with open(os.path.join(CA.preds_dir("sim", "plain"), "repro_check.json"), "wb") as f:
            f.write(CA._json_bytes(rc))
        assert CA.check_preds_index("sim", "plain")["n_files"] == len(CA.ALL_MODES) * len(CA.SEEDS)
    finally:
        CA.OUT, CA.FEAT_OUT, CA.repro_check = saved
        shutil.rmtree(root, ignore_errors=True)
    assert real_outputs_listing() == before


def test_repro_check_few_rows():
    import train_head as TH
    models = CA.load_models(CA.ARMS)
    r = CA.repro_check("real", "noise", models, limit=10)
    assert r["n_rows"] == 10 and len(r["models"]) == 9
    assert all(v["pred_mismatches"] == 0 and v["max_abs_prob_diff"] <= CA.REPRO_TOL for v in r["models"].values())
    ids = CA._orig_inputs("real", "noise")[0]
    assert len(ids) == 150 and all(i.startswith("noise_1d_") for i in ids)
    worst = max(v["max_abs_prob_diff"] for v in r["models"].values())
    for arm in CA.ARMS:
        rs = CA.repro_check("sim", arm, {k: v for k, v in models.items() if k[0] == arm}, limit=10)
        assert len(rs["models"]) == 3 and all(v["pred_mismatches"] == 0 for v in rs["models"].values())
        worst = max(worst, max(v["max_abs_prob_diff"] for v in rs["models"].values()))
    orig_load = TH._load_npz

    def tampered(path):
        fid, feats, shas, meta = orig_load(path)
        feats = feats.copy()
        pos = {s: i for i, s in enumerate(fid.tolist())}
        for i in ids[:10]:
            feats[pos[i]] = -feats[pos[i]]
        return fid, feats, shas, meta

    TH._load_npz = tampered
    try:
        assert "refused" in expect_exit(CA.repro_check, "real", "noise", models, limit=10)
    finally:
        TH._load_npz = orig_load
    REPORT_DATA["repro_check_first_10_rows"] = {"largest_abs_prob_diff": worst}
    print("  reproduction of the frozen predictions on the first 10 rows: largest probability difference %.3g"
          % worst)


# ------------------------------------------------------------------------------------------------ CLI and run-all
def test_real_steps_need_expect_sha256():
    """masks, features and predict with --set real, and analyse, refuse (exit 2) before anything is read unless
    --expect-sha256 equals the script's sha256; the simulator steps run without it."""
    before = real_outputs_listing()
    readers = ("run_masks", "run_features", "run_predict", "analyse", "run_boxes", "run_coverage", "preflight",
               "real_rows", "sim_val_rows", "read_boxes", "read_masked", "check_frozen", "check_shared_code",
               "_read_csv", "check_preds_index")
    saved = {n: getattr(CA, n) for n in readers}
    own = CA.sha256_file(CA.SCRIPT)
    calls = []

    def boom(name):
        def f(*a, **k):
            raise AssertionError("%s was called before the guard refused" % name)
        return f

    def recorder(name):
        def f(*a, **k):
            calls.append((name,) + a)
        return f

    try:
        for n in readers:
            setattr(CA, n, boom(n))
        guarded = (["masks", "--set", "real", "--variant", "noise"], ["features", "--set", "real", "--variant", "zero"],
                   ["predict", "--set", "real", "--variant", "noise"], ["analyse"])
        for argv in guarded:
            assert CA.main(argv) == 2, argv
            assert CA.main(argv + ["--expect-sha256", "0" * 64]) == 2, argv
            assert CA.main(argv + ["--expect-sha256", "not-a-hash"]) == 2, argv
        for n in ("run_masks", "run_features", "run_predict", "analyse"):
            setattr(CA, n, recorder(n))
        for argv in guarded:                                        # the right sha256 (any case) lets them run
            assert CA.main(argv + ["--expect-sha256", own.upper()]) == 0, argv
        for argv in (["masks", "--set", "sim", "--arm", "plain"], ["features", "--set", "sim", "--arm", "clutter"],
                     ["predict", "--set", "sim", "--arm", "appearance"]):
            assert CA.main(argv) == 0, argv
    finally:
        for n, f in saved.items():
            setattr(CA, n, f)
    assert [c[:3] for c in calls] == [("run_masks", "real", "noise"), ("run_features", "real", "zero"),
                                      ("run_predict", "real", "noise"), ("analyse",), ("run_masks", "sim", "plain"),
                                      ("run_features", "sim", "clutter"), ("run_predict", "sim", "appearance")]
    assert real_outputs_listing() == before


def test_run_all_guards():
    before = real_outputs_listing()
    assert CA.main(["run-all", "--confirm-sha256", "0" * 64]) == 2
    assert CA.main(["run-all", "--confirm-sha256", "not-a-hash"]) == 2
    assert CA.main(["analyse", "--expect-sha256", "0" * 64]) == 2
    assert CA.main(["preflight", "--expect-sha256", "0" * 64]) == 2
    assert CA.main(["preflight"]) == 0 and CA.main(["preflight", "--expect-sha256", CA.sha256_file(CA.SCRIPT)]) == 0
    assert len(CA.preflight()) > 40
    expect_exit(CA.main, ["boxes", "--set", "real", "--arm", "plain"])
    expect_exit(CA.main, ["boxes", "--set", "sim", "--variant", "noise"])
    steps = CA.run_all_steps()
    assert [n for n, _, gpu in steps if gpu] == ["features_real_noise", "features_real_zero", "features_sim_plain",
                                                 "features_sim_appearance", "features_sim_clutter"]
    order = [n.split("_")[0] for n, _, _ in steps]
    assert order == sorted(order, key=["boxes", "coverage", "masks", "features", "predict", "analyse"].index)
    assert len(steps) == 2 + 3 + 3 + 5 + 5 + 5 + 1
    assert [a[0] for _, a, _ in steps if a[0] in CA.DIAGNOSTIC_STEPS] == ["coverage"] * 3
    assert real_outputs_listing() == before


def test_run_all_dry():
    """run-all with the right sha256 in a sandbox, with four steps: preflight (writes nothing), a coverage step that
    fails in its argument parser before it reads anything (a diagnostic: stamped and skipped), a features step that is
    given no GPU, so it refuses before it reads any masked crop and stops the run, and a predict step that never
    starts. Stamps and logs go to a temporary folder; the real output folders are untouched."""
    root = os.path.join(TMP, "runall")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    before = real_outputs_listing()
    saved = (CA.STAMPS, CA.OUT, CA.run_all_steps)
    CA.STAMPS, CA.OUT = os.path.join(root, "ctx_ablation.stamps"), root
    CA.run_all_steps = lambda: [
        ("preflight", ["preflight"], False),
        ("coverage_sim_plain", ["coverage", "--arm", "plain", "--limit", "not-a-number"], False),
        ("features_real_noise", ["features", "--set", "real", "--variant", "noise"], False),
        ("predict_real_noise", ["predict", "--set", "real", "--variant", "noise"], False)]
    try:
        rc = CA.main(["run-all", "--confirm-sha256", CA.sha256_file(CA.SCRIPT).upper()])
    finally:
        stamps_path = CA.STAMPS
        CA.STAMPS, CA.OUT, CA.run_all_steps = saved
    assert rc not in (0, 2, 3), rc
    with open(stamps_path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    assert lines[0].startswith("# context_ablation run-all")
    assert lines[1] == "%s *scripts/cmp728/context_ablation.py" % CA.sha256_file(CA.SCRIPT)
    assert any(ln.endswith("*work/out/cmp728/models/plain_seed0.pt") for ln in lines)
    assert any(ln.startswith("begin ") for ln in lines)
    assert any(ln.startswith("preflight exit=0 ") for ln in lines)
    cov = [ln for ln in lines if ln.startswith("coverage_sim_plain exit=")]
    assert len(cov) == 1 and not cov[0].startswith("coverage_sim_plain exit=0 "), cov
    assert any(ln.startswith("SKIP coverage_sim_plain failed") for ln in lines)
    assert any(ln.startswith("features_real_noise exit=%d " % rc) for ln in lines)
    assert lines[-1].startswith("STOP features_real_noise failed") and not any(ln.startswith("end ") for ln in lines)
    assert not any(ln.startswith("predict_real_noise") for ln in lines)
    with open(os.path.join(root, "logs", "preflight.log"), encoding="utf-8", errors="replace") as f:
        assert "frozen inputs verified; nothing was written" in f.read()
    with open(os.path.join(root, "logs", "features_real_noise.log"), encoding="utf-8", errors="replace") as f:
        assert "is not available" in f.read()
    assert sorted(os.listdir(os.path.join(root, "logs"))) == ["coverage_sim_plain.log", "features_real_noise.log",
                                                              "preflight.log"]
    assert sorted(os.listdir(root)) == ["ctx_ablation.stamps", "logs"]
    shutil.rmtree(root)
    assert real_outputs_listing() == before


def main():
    global SIM_N
    if "--sim-n" in sys.argv:
        SIM_N = int(sys.argv[sys.argv.index("--sim-n") + 1])
    os.makedirs(TMP, exist_ok=True)
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    try:
        for fn in tests:
            t0 = time.time()
            fn()
            print("ok  %-45s %.1f s" % (fn.__name__, time.time() - t0))
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(REPORT, exist_ok=True)
    REPORT_DATA["script_sha256"] = CA.sha256_file(CA.SCRIPT)
    REPORT_DATA["test_sha256"] = CA.sha256_file(os.path.abspath(__file__))
    REPORT_DATA["sim_n_per_class"] = SIM_N
    with open(os.path.join(REPORT, "test_report.json"), "w", encoding="utf-8") as f:
        json.dump(REPORT_DATA, f, indent=1)
    print("all %d tests passed" % len(tests))


if __name__ == "__main__":
    main()
