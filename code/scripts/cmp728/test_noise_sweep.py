"""test_noise_sweep.py -- CMP 728: tests of noise_sweep.py (study E1, protocol D54). Plain asserts, no test framework,
CPU only (CUDA_VISIBLE_DEVICES=-1), no image is ever viewed: frames and crops are read as bytes by code only. No test
runs features.py, Ollama or the GPU (fake child processes and a fake Ollama client stand in), no test applies a head
to real features, and no level >= 2 is ever cut.

Run: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/test_noise_sweep.py [--skip-real]
Covers:
- guards: the frozen code hashes; --confirm-sha256 (wrong or missing values are refused, exit 3, and nothing runs);
  the output root must lie under work/out/cmp728/noise_sweep/; level parsing; no --device option; run-all's step
  order, its stop before 'analyse' unless --with-analyse, its stamps and its stop on a refusal (every step stubbed);
  the guard against records written by another script version (run-all and confirmed subcommands, not analyse); a
  level 2, 4 or 8 is refused before any frame is read unless the k0 and k1 manifests are frozen in the same root, and
  then still refused when the inputs that place the windows differ from the registered cut's record; real_frames'
  sealed-crop guards (synthetic sealed sets) stop a cut as a refusal;
- offset scaling: k x draw is exact for k in 0, 1, 2, 4, 8 (k = 1 bit for bit, k = 0 gives +0.0), common random
  numbers, invalid levels and non-finite draws refused; on the registered rows the draws equal tours.json's;
- true_box_share on synthetic boxes (inside, half, disjoint, clipped by the frame, degenerate) and, on random synthetic
  silhouettes, exactly 1 for the P0 window of croprule (the k = 0 property);
- the byte-identity check on synthetic files, and on the real frames (unless --skip-real): 'cut' at k = 0 and k = 1
  into a temporary root reproduces the registered zero / noise crops byte for byte; manifest integrity; the placement
  inputs recorded and equal to the registered cut's; a rerun writes nothing; a tampered cut, a frozen manifest with
  another hash or changed placement inputs are refused before anything is written;
- the freeze list and the guarded writer; the restricted rule; the reproduction check and its 1e-6 tolerance on
  synthetic registered files; the registered heads load and their hashes match (applied to synthetic features only);
- the k = 2 prediction path on a synthetic feature file (9 head CSVs, 9 restricted ones, manifest order, the freeze
  list, the index); the feature checks (device cuda, TF32 off, versions, features.py, extractor) and the extractor
  refusal of predict_level;
- the GPU check before features.py (Ollama and its runner block there, ksdeui.exe passes, a failing nvidia-smi
  refuses) with a fake gpu_check; the features step and the features k1 control with fake children (pinned command,
  fresh caches, refusals, the feature difference and the changed decisions of the report);
- the VLM reference record (the environment file's hash and content), the server pre-check, the run-log checks, the
  frozen runtime record and the index copy with a fake child and a fake client; the VLM k1 control's agreement with
  (synthetic) registered answers; the analysis marks a VLM level with a missing or different runtime record 'not
  evaluable';
- the bootstrap pairing and the E1-a / E1-b rule logic on synthetic predictions, including the boundary share 4/5,
  the seed-mean share and the pooled-ratio interval; _load_level's refusals (offsets not k x draw, an altered
  true_box_share); an end-to-end 'analyse' on synthetic sweep files keyed to the registered Kat_1 crops (synthetic
  predictions, zero-noise windows, cross-checks stubbed), with the external freeze copy absent, complete and
  incomplete, and markdown free of decision codes; a second one with shifted synthetic windows whose true_box_share
  bins and per-bin not-concrete shares are checked against a hand count; the cross-checks' list of compared files.
Temporary files go to work/out/cmp728/noise_sweep/_test_tmp_<pid>/ and are removed.
"""
from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import sys
import time
from collections import defaultdict

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import croprule  # noqa: E402
import noise_sweep as NS  # noqa: E402
import real_frames as RF  # noqa: E402
import score as S  # noqa: E402

TMP = os.path.join(NS.SWEEP, f"_test_tmp_{os.getpid()}")
SKIP_REAL = False
_REG = None


def reg():
    global _REG
    if _REG is None:
        _REG = NS.load_registered()
    return _REG


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*a, **k)


def tmpdir(name):
    p = os.path.join(TMP, name)
    if os.path.exists(p):
        shutil.rmtree(p)
    os.makedirs(p)
    return p


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def bits(x: float) -> bytes:
    return struct.pack("<d", x)


def wb(path, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)


def rb(path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def no_cut(*a, **k):
    raise AssertionError("a test reached a frame read or a cut it must never reach")


def scored_keys():
    """The registered Kat_1 crop keys grouped by column, columns sorted by (floor, column_id), tours sorted."""
    cols = defaultdict(list)
    for it in reg()["items"]:
        cols[(it["key"][0], it["key"][2])].append(it["key"])
    return [sorted(cols[c], key=lambda t: t[1]) for c in sorted(cols)]


# ----------------------------------------------------------------------------------------------- guards
def test_guards_and_levels():
    code = NS.code_guard()
    assert set(code) == {f"scripts/cmp728/{n}" for n in NS.FROZEN_CODE + ("restrict_classes.py",)}
    assert raises(NS.Refused, NS.confirm, None) and raises(NS.Refused, NS.confirm, "00" * 32)
    assert NS.confirm(NS.script_sha256().upper()) == NS.script_sha256()
    assert raises(NS.Refused, NS.check_root, os.path.join(NS.OUT, "real"))
    assert raises(NS.Refused, NS.check_root, os.path.join(NS.OUT, "noise_sweep_other"))
    assert NS.check_root(os.path.join(NS.SWEEP, "x")) == os.path.join(NS.SWEEP, "x")
    assert NS.parse_levels("all") == NS.LEVELS and NS.parse_levels("all", NS.NEW_LEVELS) == (2, 4, 8)
    assert NS.parse_levels("4") == (4,)
    for bad in ("3", "02", "2.0", "-1", "16", "x", ""):
        assert raises(ValueError, NS.parse_levels, bad), bad
    # the CLI refuses registered work without the confirmed sha256, and run-all refuses before any step
    st = os.path.join(tmpdir("guards"), "stamps.txt")
    argvs = (["predict", "--k", "all"], ["cut", "--k", "2"], ["cut", "--k", "all"], ["analyse"],
             ["features", "--k", "8"], ["vlm", "--k", "2"], ["predict", "--k", "0", "--confirm-sha256", "ab"],
             ["vlm-control"], ["features-control"], ["features-control", "--confirm-sha256", "00" * 32],
             ["run-all", "--confirm-sha256", "00" * 32], ["run-all"])
    with patched(NS, "STAMPS", st):
        for argv in argvs:
            assert quiet(NS.main, argv) == 3, argv
        lines = open(st, encoding="utf-8").read().splitlines()
    assert len(lines) == len(argvs) and all(("exit=3" in x) or ("refused" in x) for x in lines), lines
    assert raises(SystemExit, quiet, NS.main, ["sha256"])                       # no such subcommand
    # the device is not an option any more (features.py always runs on cuda)
    assert raises(SystemExit, quiet, NS.main, ["features", "--k", "2", "--device", "cpu"])
    assert raises(SystemExit, quiet, NS.main, ["features", "--k", "2", "--batch-size", "32"])


def stub_steps(calls):
    return {"cut_level": lambda k, log=print: calls.append(("cut", k)),
            "features_level": lambda k, log=print, gpu_allow=(): calls.append(("features", k, tuple(gpu_allow))),
            "predict": lambda levels, log=print: calls.append(("predict", tuple(levels))),
            "vlm_level": lambda k, log=print, gpu_allow=(): calls.append(("vlm", k, tuple(gpu_allow))),
            "analyse": lambda log=print: calls.append(("analyse",)),
            "prefreeze_guard": lambda root=None: calls.append(("guard",))}


def test_run_all_with_stubs():
    st = os.path.join(tmpdir("runall"), "stamps.txt")
    calls = []

    def boom(*a, **k):
        raise NS.Refused("stub refusal")
    with contextlib.ExitStack() as es:
        es.enter_context(patched(NS, "STAMPS", st))
        for name, fn in stub_steps(calls).items():
            es.enter_context(patched(NS, name, fn))
        sha = NS.script_sha256()
        # by default run-all stops before 'analyse'
        assert quiet(NS.main, ["run-all", "--confirm-sha256", sha, "--gpu-allow", "foo.exe"]) == 0
        assert calls == ([("guard",)] + [("cut", k) for k in NS.LEVELS]
                         + [("features", k, NS.FEATURES_GPU_ALLOW + ("foo.exe",)) for k in NS.NEW_LEVELS]
                         + [("predict", NS.LEVELS)])
        lines = open(st, encoding="utf-8").read().splitlines()
        assert lines[0].startswith(sha + " *scripts/cmp728/noise_sweep.py")
        tail = [x.rsplit(" ", 2)[0] for x in lines if not x[:64].isalnum() or " *" not in x]
        assert tail == ["run-all begin", "cut exit=0", "features exit=0", "predict exit=0",
                        "vlm skipped (no --with-vlm; the VLM levels 2, 4, 8 are reported as not run)",
                        f"analyse not run (run-all stops before it: copy {NS.rel(NS.FreezeList().path)} to "
                        f"{NS.rel(NS.EXTERNAL_FREEZE)}, then run analyse)", "run-all end"], tail
        calls.clear()
        assert quiet(NS.main, ["run-all", "--confirm-sha256", sha, "--with-vlm", "--with-analyse"]) == 0
        assert [c[0] for c in calls] == (["guard"] + ["cut"] * 5 + ["features"] * 3 + ["predict"] + ["vlm"] * 3
                                         + ["analyse"])
        assert all(c[2] == NS.VLM_GPU_ALLOW for c in calls if c[0] == "vlm")
        lines = open(st, encoding="utf-8").read().splitlines()
        assert lines[-7].startswith("run-all begin --with-vlm --with-analyse ")
        assert [x.rsplit(" ", 2)[0] for x in lines[-6:]] == ["cut exit=0", "features exit=0", "predict exit=0",
                                                             "vlm exit=0", "analyse exit=0", "run-all end"]
        calls.clear()
        with patched(NS, "predict", boom):
            assert quiet(NS.run_all, sha, True, True) == 3
        assert [c[0] for c in calls] == ["guard"] + ["cut"] * 5 + ["features"] * 3        # stopped at predict
        last = open(st, encoding="utf-8").read().splitlines()[-2:]
        assert last[0].startswith("predict exit=3") and last[1].startswith("STOP predict refused: stub refusal")
        # records written by another script version stop run-all before any step
        calls.clear()
        with patched(NS, "prefreeze_guard", boom):
            assert quiet(NS.run_all, sha, True, True) == 3
        assert calls == []
        assert open(st, encoding="utf-8").read().splitlines()[-1].startswith("run-all refused (the output folder")


def test_cli_controls_and_prefreeze():
    st = os.path.join(tmpdir("cli"), "stamps.txt")
    sha = NS.script_sha256()
    calls = []

    def refuse(root=None):
        raise NS.Refused("old outputs")
    with contextlib.ExitStack() as es:
        es.enter_context(patched(NS, "STAMPS", st))
        for name, fn in stub_steps(calls).items():
            es.enter_context(patched(NS, name, fn))
        es.enter_context(patched(NS, "vlm_control", lambda **kw: calls.append(("vlm-control", kw))))
        es.enter_context(patched(NS, "features_control", lambda **kw: calls.append(("features-control", kw))))
        assert quiet(NS.main, ["vlm-control", "--confirm-sha256", sha, "--gpu-allow", "foo.exe"]) == 0
        assert quiet(NS.main, ["features-control", "--confirm-sha256", sha, "--num-workers", "2"]) == 0
        assert calls[0] == ("guard",) and calls[1] == ("vlm-control", {"host": None, "gpu_allow": NS.VLM_GPU_ALLOW
                                                                       + ("foo.exe",)})
        assert calls[2] == ("guard",) and calls[3] == ("features-control", {"num_workers": 2,
                                                                            "gpu_allow": NS.FEATURES_GPU_ALLOW})
        calls.clear()
        # the guard against records of another script version: confirmed subcommands only, never 'analyse'
        with patched(NS, "prefreeze_guard", refuse):
            for argv in (["cut", "--k", "0", "--confirm-sha256", sha], ["predict", "--k", "all", "--confirm-sha256",
                                                                         sha], ["vlm", "--k", "2", "--confirm-sha256",
                                                                                sha], ["vlm-control",
                                                                                       "--confirm-sha256", sha]):
                assert quiet(NS.main, argv) == 3, argv
            assert calls == []
            assert quiet(NS.main, ["analyse", "--confirm-sha256", sha]) == 0
            assert quiet(NS.main, ["cut", "--k", "1"]) == 0               # the allowed pre-freeze reproduction
        assert calls == [("analyse",), ("cut", 1)]


def test_prefreeze_guard():
    root = tmpdir("prefreeze")
    NS.prefreeze_guard(root)                                                    # nothing written: passes
    assert NS.output_writers(os.path.join(root, "absent")) == {}
    sha = NS.script_sha256()
    prov, idx = NS.provenance_path(0, root), os.path.join(NS.preds_dir(2, root), "index.json")
    wb(prov, json.dumps({"script_sha256": sha, "history": [{"script_sha256": sha}]}).encode("utf-8"))
    os.makedirs(os.path.dirname(idx))
    NS.write_index(2, root, {"x": 1})
    NS.write_index(2, root, {"y": 2})                                           # every writer stays on record
    doc = json.load(open(idx, encoding="utf-8"))
    assert doc["earlier_script_sha256"] == [sha] and doc["x"] == 1 and doc["y"] == 2
    NS.prefreeze_guard(root)
    assert NS.output_writers(root) == {NS.rel(prov): [sha], NS.rel(idx): [sha]}
    other = "ab" * 32
    for path, doc in ((prov, {"script_sha256": sha, "history": [{"script_sha256": other}]}),
                      (prov, {"script_sha256": other}),
                      (idx, {"script_sha256": sha, "earlier_script_sha256": [other]}),
                      (NS.control_report_path("vlm", root), {"script_sha256": other}),
                      (NS.control_report_path("features", root), {"script_sha256": other})):
        old = rb(path) if os.path.exists(path) else None
        os.makedirs(os.path.dirname(path), exist_ok=True)
        wb(path, json.dumps(doc).encode("utf-8"))
        assert raises(NS.Refused, NS.prefreeze_guard, root), path
        if old is None:
            os.remove(path)
        else:
            wb(path, old)
    NS.prefreeze_guard(root)


# ----------------------------------------------------------------------------------------------- offsets
def test_offset_scaling():
    rng = np.random.default_rng(7)
    draws = np.column_stack([rng.normal(0, 0.05, 500), rng.normal(0, 0.05, 500), rng.normal(0, 0.2, 500)])
    draws[0] = (-0.0, -1e-300, 0.0)
    for d in draws:
        for k in NS.LEVELS:
            o = NS.scaled_offsets(k, *d)
            for a, b in zip(o, d):
                assert a == k * float(b)
                if k:
                    assert a / k == float(b)                     # exact: powers of two
                else:
                    assert bits(a) == bits(0.0)                  # +0.0, never -0.0
        assert all(bits(a) == bits(float(b) + 0.0) for a, b in zip(NS.scaled_offsets(1, *d), d))
        signs = {k: tuple(math.copysign(1, x) for x in NS.scaled_offsets(k, *d)) for k in (1, 2, 4, 8)}
        assert len(set(signs.values())) == 1                     # common random numbers: one draw, scaled
    for k in (3, -1, True, 2.0, "2", None):
        assert raises(ValueError, NS.scaled_offsets, k, 0.1, 0.1, 0.1), k
    assert raises(ValueError, NS.scaled_offsets, 2, float("nan"), 0.0, 0.0)
    assert raises(ValueError, NS.scaled_offsets, 2, 0.0, float("inf"), 0.0)
    r = reg()
    assert len(r["items"]) == NS.N_CROPS and len({it["key"][2] for it in r["items"]}) == NS.N_COLUMNS
    chk = NS.check_tours_json(r)
    assert chk["rows_matched"] == NS.N_CROPS
    for it in r["items"]:
        d = NS.registered_draws(it["noise"])
        assert NS.scaled_offsets(1, *d) == d
        assert all(float(it["zero"][c]) == 0.0 for c in ("noise_dx", "noise_dy", "noise_dpsi_deg"))
        assert NS.sweep_crop_id(8, it["key"][2], it["key"][1]) == f"k8_{it['key'][2]}_tour{it['key'][1]}"


# ----------------------------------------------------------------------------------------------- geometry
def test_box_share_synthetic():
    W, H = NS.FRAME_WH
    assert NS.box_share([100, 100, 200, 300], [0, 0, 600, 800]) == 1.0
    assert NS.box_share([100, 100, 200, 300], [150, 0, 600, 800]) == 0.5
    assert NS.box_share([100, 100, 200, 300], [100, 200, 200, 300]) == 0.5
    assert NS.box_share([100, 100, 200, 300], [300, 0, 900, 800]) == 0.0
    assert NS.box_share([100, 100, 200, 300], [200, 100, 300, 300]) == 0.0      # touching edge: no area
    # the box is clipped to the frame first: the part above the image counts in no window
    assert NS.box_share([100, -200, 200, 200], [0, 0, 300, 400]) == 1.0
    assert NS.box_share([100, -200, 200, 200], [0, 100, 300, 400]) == 0.5
    assert NS.box_share([W - 50, 500, W + 50, 700], [W - 50, 0, W + 500, H]) == 1.0
    assert abs(NS.box_share([0, 0, 100, 100], [50, 50, 400, 400]) - 0.25) < 1e-15
    assert raises(ValueError, NS.box_share, [-300, 0, -100, 100], [0, 0, 10, 10])   # outside the frame
    assert raises(ValueError, NS.box_share, [10, 10, 10, 50], [0, 0, 100, 100])     # degenerate
    assert raises(ValueError, NS.box_share, [10, 10, 20, 50], [5, 5, 5, 100])       # empty window
    assert NS.window_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert abs(NS.window_iou([0, 0, 10, 10], [5, 0, 15, 10]) - 1 / 3) < 1e-15
    assert NS.window_iou([0, 0, 10, 10], [20, 0, 30, 10]) == 0.0
    assert NS.grey_share([0, 0, 600, 800]) == 0.0 and NS.grey_share([-300, 0, 300, 800]) == 0.5
    assert abs(NS.grey_share([W - 100, H - 100, W + 100, H + 100]) - 0.75) < 1e-15
    # k = 0 property: on random synthetic silhouettes the P0 window (croprule) contains the clipped box exactly
    rng = np.random.default_rng(20261129)
    for _ in range(3000):
        cx, w = rng.uniform(-100, W + 100), rng.uniform(5, 500)
        top, bot = rng.uniform(-600, 600), rng.uniform(400, 1800)
        if bot <= top + 20:
            continue
        z = np.linspace(0, 1, 12)
        L = np.column_stack([cx - w / 2 + rng.normal(0, 3, 12), top + (bot - top) * z])
        R = np.column_stack([cx + w / 2 + rng.normal(0, 3, 12), top + (bot - top) * z])
        box = croprule.natural_window(L, R)["box"]
        if NS.clipped_box(box)[2] <= NS.clipped_box(box)[0] or NS.clipped_box(box)[3] <= NS.clipped_box(box)[1]:
            continue
        win = RF.window_of_edges(L, R)
        assert NS.box_share(box, win) == 1.0, (box, win)


def test_identity_check_synthetic():
    d = tmpdir("identity")
    jobs, results = [], []
    for i in range(3):
        data = f"crop {i}".encode()
        p = os.path.join(d, f"ref{i}.jpg")
        wb(p, data)
        ref = {"crop_id": f"zero_x{i}", "crop_path": NS.rel(p), "sha256": hashlib.sha256(data).hexdigest(),
               "x0": "1", "y0": "2", "x1": "301", "y1": "402"}
        jobs.append({"item": {"zero": ref, "noise": ref}, "crop_id": f"k0_x{i}"})
        results.append({"jpeg": data, "window": [1, 2, 301, 402]})
    assert NS.check_identity(0, jobs, results)["n_byte_identical"] == 3
    assert NS.check_identity(1, jobs, results)["reference_variant"] == "noise"
    bad = [dict(r) for r in results]
    bad[1]["jpeg"] = b"crop 1 changed"
    assert raises(NS.Refused, NS.check_identity, 0, jobs, bad)
    bad = [dict(r) for r in results]
    bad[2]["window"] = [1, 2, 301, 403]
    assert raises(NS.Refused, NS.check_identity, 1, jobs, bad)
    wb(os.path.join(d, "ref0.jpg"), b"changed on disk")
    assert raises(NS.Refused, NS.check_identity, 0, jobs, results)


def test_placement_inputs():
    r = reg()
    prov = NS.registered_provenance()
    have = NS.check_placement_inputs(prov, r)
    assert have == prov["inputs_sha256"] and len(have) == 8
    assert all(w["inputs_sha256"] == have for w in prov["writes"])
    assert raises(NS.Refused, NS.check_placement_inputs, dict(prov, manifest_sha256="0" * 64), r)
    p0 = sorted(have)[0]
    bad = copy.deepcopy(prov)
    bad["writes"][-1]["inputs_sha256"][p0] = "0" * 64                   # one write of the record disagrees
    assert raises(NS.Refused, NS.check_placement_inputs, bad, r)
    with patched(RF, "_inputs_sha256", lambda: dict(have, **{p0: "1" * 64})):
        assert raises(NS.Refused, NS.check_placement_inputs, prov, r)


def test_cut_k0_k1_real():
    if SKIP_REAL:
        print("    (skipped: --skip-real)")
        return
    root = tmpdir("cut_real")
    r = reg()
    by_key = {it["key"]: it for it in r["items"]}
    placement = NS.registered_provenance()["inputs_sha256"]
    for k in (0, 1):
        s = quiet(NS.cut_level, k, root=root)
        assert s["identity_check"]["n_byte_identical"] == NS.N_CROPS and s["files_written_now"] == NS.N_CROPS + 1
        rows = NS.read_sweep_manifest(k, root, NS.FreezeList(root))
        with open(NS.manifest_path(k, root), encoding="utf-8", newline="") as f:
            assert next(csv.reader(f)) == NS.MANIFEST_COLUMNS
        assert [NS.row_key(x) for x in rows] == [it["key"] for it in r["items"]]      # registered order
        variant = NS.REUSED[k]
        for x in rows:
            it = by_key[NS.row_key(x)]
            ref = it[variant]
            p = os.path.join(NS.ROOT, x["path"])
            assert NS._inside(p, NS.crops_dir(k, root)) and os.path.basename(p) == x["crop_id"] + ".jpg"
            assert x["crop_id"] == NS.sweep_crop_id(k, x["column_id"], x["tour"])
            assert NS.sha256_file(p) == x["sha256"] == ref["sha256"]
            assert open(p, "rb").read() == open(os.path.join(NS.ROOT, ref["crop_path"]), "rb").read()
            assert json.loads(x["window"]) == [int(ref[c]) for c in ("x0", "y0", "x1", "y1")]
            want = NS.scaled_offsets(k, *NS.registered_draws(it["noise"]))
            assert (float(x["dx"]), float(x["dy"]), float(x["dpsi_deg"])) == want and x["k"] == str(k)
            share = float(x["true_box_share"])
            assert 0.0 <= share <= 1.0 and (k != 0 or share == 1.0)
        prov = json.load(open(NS.provenance_path(k, root), encoding="utf-8"))
        assert prov["identity_check"]["n_byte_identical"] == NS.N_CROPS and len(prov["rows"]) == NS.N_CROPS
        assert prov["placement_inputs_sha256"] == placement and prov["script_sha256"] == NS.script_sha256()
        win_by_id = {x["crop_id"]: json.loads(x["window"]) for x in rows}
        for pr in prov["rows"]:                                  # croprule.cut's grey share, from the window alone
            assert NS.grey_share(win_by_id[pr["crop_id"]]) == pr["grey_share"]
            assert k != 0 or pr["window_zero"] == win_by_id[pr["crop_id"]]
        assert prov["tours_json_check"]["rows_matched"] == NS.N_CROPS
        assert prov["manifest_sha256"] == NS.sha256_file(NS.manifest_path(k, root))
    fl = NS.FreezeList(root)
    assert set(fl.entries()) == {NS.rel(NS.manifest_path(k, root)) for k in (0, 1)}
    NS.prefreeze_guard(root)                                     # every record by this script
    # a rerun is a no-op
    s = quiet(NS.cut_level, 0, root=root)
    assert s["files_written_now"] == 0
    # a frozen manifest with another hash is refused before anything is written
    text = rb(fl.path).decode("utf-8")
    m0 = NS.rel(NS.manifest_path(0, root))
    good = fl.entries()[m0]
    wb(fl.path, text.replace(good, "0" * 64).encode("utf-8"))
    shutil.rmtree(NS.crops_dir(0, root))
    assert raises(NS.Refused, quiet, NS.cut_level, 0, root)
    assert not os.path.exists(NS.crops_dir(0, root))
    wb(fl.path, text.encode("utf-8"))
    # a cut whose bytes differ from the registered crop is refused, and nothing is written
    root2 = tmpdir("cut_tamper")
    small = {"items": r["items"][:4], "manifest": r["manifest"], "manifest_sha256": r["manifest_sha256"]}
    real_recut, target = RF.recut, r["items"][2]["noise"]["view_item"]

    def tampered(row, *a, **kw):
        out = real_recut(row, *a, **kw)
        if row["item"] == target:
            j = bytearray(out["jpeg_bytes"])
            j[-3] ^= 0x01
            out = dict(out, jpeg_bytes=bytes(j), sha256=hashlib.sha256(bytes(j)).hexdigest())
        return out
    with patched(RF, "recut", tampered):
        for k in (0, 1):
            assert raises(NS.Refused, quiet, NS.cut_level, k, root2, small)
    assert os.listdir(root2) == []
    # changed placement inputs are refused before any frame is read
    root3 = tmpdir("cut_inputs")
    p0 = sorted(placement)[0]
    with patched(RF, "_inputs_sha256", lambda: dict(placement, **{p0: "0" * 64})), \
            patched(RF, "read_frame", no_cut), patched(RF, "recut", no_cut):
        assert raises(NS.Refused, quiet, NS.cut_level, 0, root3, small)
    assert os.listdir(root3) == []


def test_new_levels_gated_by_k0_k1():
    """A level 2, 4 or 8 is refused unless the k0 and k1 manifests (whose cut passed the byte-identity check) are
    frozen in the same root; the refusal comes before any frame is read. With both gates open (synthetic manifests),
    changed placement inputs still refuse it before any frame is read. No level >= 2 is ever cut here."""
    root = tmpdir("gate")
    reads = []
    with patched(RF, "read_frame", lambda *a: reads.append(a)), patched(RF, "recut", lambda *a, **k: reads.append(a)):
        for k in NS.NEW_LEVELS:
            assert raises(NS.Refused, quiet, NS.cut_level, k, root)
        # a k0 manifest alone (here a synthetic one) is not enough, and a changed one is refused too
        synth_manifest(0, root)
        assert raises(NS.Refused, quiet, NS.cut_level, 2, root)
        synth_manifest(1, root)
        wb(NS.manifest_path(1, root), rb(NS.manifest_path(1, root)) + b"\n")
        assert raises(NS.Refused, quiet, NS.cut_level, 4, root)
    assert reads == [] and not os.path.exists(os.path.join(root, "crops"))
    root = tmpdir("gate_open")
    synth_manifest(0, root)
    synth_manifest(1, root)
    have = NS.registered_provenance()["inputs_sha256"]
    p0 = sorted(have)[-1]
    with patched(RF, "_inputs_sha256", lambda: dict(have, **{p0: "0" * 64})), \
            patched(RF, "read_frame", no_cut), patched(RF, "recut", no_cut):
        for k in NS.NEW_LEVELS:
            assert raises(NS.Refused, quiet, NS.cut_level, k, root)
    assert not os.path.exists(os.path.join(root, "crops"))


def test_sealed_guards():
    """real_frames' sealed-crop guards stop a cut (as Refused): a sealed key before the frame is read, and a cut whose
    JPEG sha1 equals a sealed crop's after encoding. Nothing is written."""
    if SKIP_REAL:
        print("    (skipped: --skip-real)")
        return
    r = reg()
    small = {"items": r["items"][:3], "manifest": r["manifest"], "manifest_sha256": r["manifest_sha256"]}
    v = RF.view_by_item(small["items"][1]["noise"]["view_item"])
    root = tmpdir("sealed")
    reads = []
    real_read = RF.read_frame

    # synthetic sealed sets (the real ones are never touched here): one registered Kat_1 key, then one crop's sha1
    def refusal(*a):
        try:
            quiet(NS.cut_level, *a)
        except NS.Refused as e:
            return str(e)
        return None
    with patched(RF, "sealed_test_crops", lambda: (frozenset({(v["floor"], v["frame"], v["key"])}), frozenset())), \
            patched(RF, "read_frame", lambda *a: reads.append(a) or real_read(*a)):
        msg = refusal(0, root, small)
    assert msg and "sealed W6 test crops" in msg and small["items"][1]["noise"]["crop_id"] in msg
    assert reads == [] and os.listdir(root) == []                # refused before any frame was read
    ref = small["items"][2]["zero"]
    sha1 = hashlib.sha1(rb(os.path.join(NS.ROOT, ref["crop_path"]))).hexdigest()
    with patched(RF, "sealed_test_crops", lambda: (frozenset(), frozenset({sha1}))):
        msg = refusal(0, root, small)
    assert msg and "byte-identical to one of the PhD's sealed" in msg
    assert os.listdir(root) == []


# ----------------------------------------------------------------------------------------------- freeze, writers
def test_freeze_list_and_writer():
    d = tmpdir("freeze")
    root = d
    fl = NS.FreezeList(root)
    a, b = os.path.join(d, "a.csv"), os.path.join(d, "b.csv")
    assert NS.write_guarded([(a, b"one\n"), (b, b"two\n")], fl) == [NS.rel(a), NS.rel(b)]
    assert fl.add([a, b], "test") == [NS.rel(a), NS.rel(b)] and fl.add([a], "again") == []
    assert fl.verify(a) == hashlib.sha256(b"one\n").hexdigest() and fl.check(a, fl.verify(a)) == "listed"
    assert NS.write_guarded([(a, b"one\n")], fl) == []                            # identical: untouched
    assert raises(NS.Refused, NS.write_guarded, [(a, b"ONE\n")], fl)             # frozen with other bytes
    c = os.path.join(d, "c.csv")
    wb(c, b"unlisted\n")
    assert raises(NS.Refused, NS.write_guarded, [(c, b"other\n"), (os.path.join(d, "d.csv"), b"x")], fl)
    assert not os.path.exists(os.path.join(d, "d.csv"))                        # checked before any write
    wb(a, b"tampered\n")
    assert raises(NS.Refused, fl.verify, a) and raises(NS.Refused, fl.add, [a], "x")
    lines = [x for x in open(fl.path, encoding="utf-8") if not x.startswith("#")]
    assert len(lines) == 2 and all(x.split()[1].startswith("*") for x in lines)
    assert NS.read_sha256_list(fl.path) == {NS.rel(a): hashlib.sha256(b"one\n").hexdigest(),
                                            NS.rel(b): hashlib.sha256(b"two\n").hexdigest()}
    # manifest reader: columns, size, level and the freeze record
    m = NS.manifest_path(2, root)
    rows = [{c: "" for c in NS.MANIFEST_COLUMNS} for _ in range(3)]
    wb(m, NS.csv_bytes(rows, NS.MANIFEST_COLUMNS))
    assert raises(ValueError, NS.read_sweep_manifest, 2, root)
    wb(m, b"crop_id,floor\nx,Kat_1\n")
    assert raises(ValueError, NS.read_sweep_manifest, 2, root)


def test_restrict_rule():
    raw = ("crop_id,model,seed,pred,p_starter_bars,p_formwork,p_concrete\n"
           "a,plain,0,starter_bars,0.8,0.1,0.1\n"            # tie -> formwork (lower index)
           "b,plain,0,starter_bars,0.7,0.1,0.2\n"
           "c,plain,0,formwork,0.1,0.6,0.3\n"
           "d,plain,0,concrete,0.1,0.2,0.7\n"
           "e,plain,0,starter_bars,0.9,0.050000001,0.05\n").encode()
    out = NS.parse_csv(NS.restrict_csv_bytes(raw), NS.PRED_COLUMNS)
    assert [r["pred"] for r in out] == ["formwork", "concrete", "formwork", "concrete", "formwork"]
    assert [r["p_formwork"] for r in out] == ["0.1", "0.1", "0.6", "0.2", "0.050000001"]   # text kept
    # on the Kat_1 rows of the registered preds/noise, the rule gives the registered preds_restricted/noise rows
    r = reg()
    ids_to_key = {it["noise"]["crop_id"]: it["key"] for it in r["items"]}
    for arm in NS.ARMS:
        for seed in NS.HEAD_SEEDS:
            name = f"{arm}_seed{seed}.csv"
            src = NS.registered_kat1_rows(os.path.join(NS.PREDS_DIR, "noise", name), ids_to_key)
            ref = NS.registered_kat1_rows(os.path.join(NS.PREDS_RESTRICTED_DIR, "noise", name), ids_to_key)
            kat1 = NS.csv_bytes([src[it["key"]] for it in r["items"]], NS.PRED_COLUMNS)
            mine = {x["crop_id"]: x for x in NS.parse_csv(NS.restrict_csv_bytes(kat1), NS.PRED_COLUMNS)}
            for it in r["items"]:
                assert mine[it["noise"]["crop_id"]] == dict(ref[it["key"]]), (name, it["key"])


# ----------------------------------------------------------------------------------------------- predict pieces
def synth_reg(n_cols=50):
    items = []
    for c in range(n_cols):
        for t in NS.TOURS:
            col = f"1d_X{c:03d}"
            items.append({"key": ("Kat_1", t, col), "noise": {"crop_id": f"noise_{col}_tour{t}"},
                          "zero": {"crop_id": f"zero_{col}_tour{t}"}})
    return {"items": items}


def pred_csv(rows):
    return NS.csv_bytes(rows, NS.PRED_COLUMNS)


def test_reproduction_check_synthetic():
    d = tmpdir("repro")
    sr = synth_reg()
    rng = np.random.default_rng(3)
    man_rows = [{"crop_id": NS.sweep_crop_id(1, it["key"][2], it["key"][1]), "floor": "Kat_1", "tour": it["key"][1],
                 "column_id": it["key"][2]} for it in sr["items"]]
    p = rng.dirichlet(np.ones(3), len(man_rows)).astype(np.float32)
    ids = [m["crop_id"] for m in man_rows]
    import train_head as TH
    mine = TH.predictions_csv(ids, "plain", 0, p)
    reg_rows = NS.parse_csv(TH.predictions_csv([it["noise"]["crop_id"] for it in sr["items"]], "plain", 0, p))
    kat2 = [{"crop_id": "noise_2d_S9001_tour0", "model": "plain", "seed": "0", "pred": "concrete",
             "p_starter_bars": "0", "p_formwork": "0", "p_concrete": "1"}]            # never read as Kat_1
    for folder, data in (("preds", pred_csv(reg_rows + kat2)), ("preds_restricted",
                                                              NS.restrict_csv_bytes(pred_csv(reg_rows + kat2)))):
        os.makedirs(os.path.join(d, folder, "noise"))
        wb(os.path.join(d, folder, "noise", "plain_seed0.csv"), data)
    lo = {"k": 1, "rows": man_rows, "files": {"plain_seed0.csv": mine},
          "restricted": {"plain_seed0.csv": NS.restrict_csv_bytes(mine)}}
    rep = NS.check_reproduction(lo, sr, False, os.path.join(d, "preds"), os.path.join(d, "preds_restricted"))
    assert rep["max_abs_prob_diff"] == 0.0 and len(rep["files"]) == 2
    # within / beyond the 1e-6 tolerance; a different pred
    for delta, ok in ((4e-7, True), (3e-6, False)):
        q = p.astype(np.float64).copy()
        q[5, 0] += delta
        rows = NS.parse_csv(TH.predictions_csv(ids, "plain", 0, q))
        res = NS.compare_predictions(pred_csv(rows), {it["key"]: r for it, r in zip(sr["items"], reg_rows)},
                                     man_rows)
        assert (res["n_bad"] == 0) == ok, (delta, res)
    tampered = [dict(r) for r in reg_rows]
    tampered[7]["pred"] = "formwork" if tampered[7]["pred"] != "formwork" else "concrete"
    wb(os.path.join(d, "preds", "noise", "plain_seed0.csv"), pred_csv(tampered))
    assert raises(NS.Refused, NS.check_reproduction, lo, sr, False, os.path.join(d, "preds"),
                  os.path.join(d, "preds_restricted"))
    assert raises(ValueError, NS.registered_kat1_rows, os.path.join(d, "preds", "noise", "plain_seed0.csv"),
                  {"noise_missing_tour0": ("Kat_1", "0", "1d_missing")})


def test_registered_heads_load():
    import torch
    import train_head as TH
    models = NS.load_models()
    assert sorted(models) == sorted((a, s) for a in NS.ARMS for s in NS.HEAD_SEEDS)
    fz = NS.read_freeze("step3_models")
    X = np.random.default_rng(0).normal(0, 1, (7, 768)).astype(np.float32)        # synthetic features only
    for (arm, seed), m in models.items():
        assert fz[m["path"]] == m["sha256"]
        probs = TH.predict_proba(m["model"], X)
        assert probs.shape == (7, 3) and np.allclose(probs.sum(1), 1, atol=1e-5)
        rows = NS.parse_csv(TH.predictions_csv([f"s{i}" for i in range(7)], arm, seed, probs), NS.PRED_COLUMNS)
        assert all(r["pred"] == NS.CLASSES[int(np.argmax(p))] for r, p in zip(rows, probs))
    assert torch.cuda.is_available() is False


def synth_manifest(k, root, windows_zero=True, mutate=None, shift_px=40):
    """A level manifest keyed to the registered Kat_1 crops (no crop file): offsets k x the registered draws, the
    zero-noise window (geometry only; windows_zero=False shifts it right by shift_px x k px) and its true_box_share
    (= 1 for the zero-noise window); mutate(rows) may alter the rows before they are written and frozen."""
    rows = []
    for it in reg()["items"]:
        _, tour, col = it["key"]
        cid = NS.sweep_crop_id(k, col, tour)
        box0, win0 = NS.zero_box(RF.view_by_item(it["noise"]["view_item"]))
        win = list(win0) if windows_zero else [win0[0] + shift_px * k, win0[1], win0[2] + shift_px * k, win0[3]]
        dx, dy, dpsi = NS.scaled_offsets(k, *NS.registered_draws(it["noise"]))
        rows.append({"crop_id": cid, "floor": "Kat_1", "tour": tour, "column_id": col, "k": str(k), "dx": repr(dx),
                     "dy": repr(dy), "dpsi_deg": repr(dpsi), "window": json.dumps(win, separators=(",", ":")),
                     "sha256": hashlib.sha256(cid.encode()).hexdigest(),
                     "path": NS.rel(os.path.join(NS.crops_dir(k, root), cid + ".jpg")),
                     "true_box_share": repr(NS.box_share(box0, win))})
    if mutate is not None:
        mutate(rows)
    p = NS.manifest_path(k, root)
    NS.atomic_write_bytes(p, NS.csv_bytes(rows, NS.MANIFEST_COLUMNS))
    NS.FreezeList(root).add([p], f"synthetic manifest k{k}")
    return rows


def synth_feature_file(path, rows, X, meta_edit=None, set_name=None):
    """A features.py-like .npz for the given manifest rows: the registered real_noise meta (read alone) with the set,
    list and list sha256 of the manifest, then meta_edit(meta)."""
    meta = copy.deepcopy(NS.registered_feature_meta())
    man = os.path.join(NS.ROOT, os.path.dirname(rows[0]["path"]), "..", "..",
                       f"manifest_k{rows[0]['k']}.csv") if set_name is None else None
    meta.update({"n": len(rows)})
    if set_name is None:
        meta.update({"set": f"noise_sweep_k{rows[0]['k']}", "list": NS.rel(man), "list_sha256": NS.sha256_file(man)})
    else:
        meta["set"] = set_name
    if meta_edit is not None:
        meta_edit(meta)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, ids=np.array([r["crop_id"] for r in rows]), sha256=np.array([r["sha256"] for r in rows]),
             feats=X, meta=np.array(json.dumps(meta, sort_keys=True)))
    return meta


def test_predict_level_k2_synthetic():
    """The k >= 2 path of 'predict' on a synthetic level-2 feature file (never predict(), which applies the heads to
    the registered real features): 9 head CSVs and 9 restricted ones in manifest order, the restricted rule, the
    freeze list and the index; an extractor mismatch is a refusal."""
    import train_head as TH
    root = tmpdir("predict_k2")
    rows = synth_manifest(2, root)
    fl = NS.FreezeList(root)
    X = np.random.default_rng(11).normal(0, 1, (NS.N_CROPS, 768)).astype(np.float32)
    fpath = NS.features_path(2, root)
    synth_feature_file(fpath, rows, X)
    fl.add([fpath], "synthetic features k2")
    models = NS.load_models()
    lo = NS.predict_level(2, models, reg(), root, fl)
    names = sorted(f"{a}_seed{s}.csv" for a in NS.ARMS for s in NS.HEAD_SEEDS)
    assert sorted(lo["files"]) == names and sorted(lo["restricted"]) == names          # no VLM file at k = 2
    ids = [r["crop_id"] for r in rows]
    for (arm, seed), m in models.items():
        name = f"{arm}_seed{seed}.csv"
        assert lo["files"][name] == TH.predictions_csv(ids, arm, seed, TH.predict_proba(m["model"], X))
        got = NS.parse_csv(lo["files"][name], NS.PRED_COLUMNS)
        res = NS.parse_csv(lo["restricted"][name], NS.PRED_COLUMNS)
        assert [g["crop_id"] for g in got] == ids == [x["crop_id"] for x in res]       # manifest order
        for g, x in zip(got, res):
            want = "formwork" if float(g["p_formwork"]) >= float(g["p_concrete"]) else "concrete"
            assert x["pred"] == want and [x[c] for c in NS.PROB_COLUMNS] == [g[c] for c in NS.PROB_COLUMNS]
    assert lo["features"]["set"] == "noise_sweep_k2" and lo["features"]["device"] == "cuda"
    out = NS.write_level_predictions(lo, models, None, root, fl, log=lambda *a: None)
    assert out == {"k": 2, "n_csv": 18, "written_now": 18}
    entries = fl.entries()
    for decision in NS.DECISIONS:
        for name in names:
            p = os.path.join(NS.preds_dir(2, root, decision), name)
            assert entries[NS.rel(p)] == NS.sha256_file(p)
    idx = json.load(open(os.path.join(NS.preds_dir(2, root), "index.json"), encoding="utf-8"))
    assert sorted(idx["registered_files_sha256"]) == names and sorted(idx["restricted_files_sha256"]) == names
    assert idx["features"]["path"] == NS.rel(fpath) and len(idx["models"]) == 9 and idx["reproduction_check"] is None
    assert idx["script_sha256"] == NS.script_sha256()
    assert NS.write_level_predictions(lo, models, None, root, fl, log=lambda *a: None)["written_now"] == 0
    # a head whose recorded training extractor differs from the level's features: a guard refusal, not a crash
    m = models[("plain", 0)]
    rec = copy.deepcopy(m["rec"])
    rec["features"]["extractor"]["checkpoint_sha256"] = "0" * 64
    assert raises(NS.Refused, NS.predict_level, 2, {("plain", 0): dict(m, rec=rec)}, reg(), root, fl)


def test_feature_file_checks():
    """check_features: the settings of the registered real features are required (device cuda, TF32 off, fp32, the
    versions, features.py and the extractor), and the ids / image sha256 must follow the manifest."""
    root = tmpdir("featcheck")
    rows = synth_manifest(8, root)
    X = np.zeros((NS.N_CROPS, 768), np.float32)
    p = NS.features_path(8, root)
    synth_feature_file(p, rows, X)
    assert NS.check_feature_file(8, root)["set"] == "noise_sweep_k8"
    edits = {"device": lambda m: m.update(device="cpu"), "tf32": lambda m: m.update(tf32=True),
             "precision": lambda m: m.update(precision="bf16"), "off_size": lambda m: m.update(off_size=2),
             "torch": lambda m: m["versions"].update(torch="0.0"), "numpy": lambda m: m["versions"].update(numpy="0"),
             "script": lambda m: m["sha256"].update(script="0" * 64),
             "checkpoint": lambda m: m["sha256"].update(checkpoint="0" * 64),
             "preprocess": lambda m: m["preprocess"].update(version="p1"), "set": lambda m: m.update(set="other"),
             "list": lambda m: m.update(list_sha256="0" * 64), "no extractor": lambda m: m.pop("feature")}
    for name, edit in edits.items():
        synth_feature_file(p, rows, X, edit)
        assert raises(NS.Refused, NS.check_feature_file, 8, root), name
    synth_feature_file(p, rows[::-1], X)                                   # rows out of manifest order
    assert raises(NS.Refused, NS.check_feature_file, 8, root)
    synth_feature_file(p, rows, np.full((NS.N_CROPS, 768), np.nan, np.float32))
    assert raises(NS.Refused, NS.check_feature_file, 8, root)


# ----------------------------------------------------------------------------------------------- GPU check
def fake_gpu_check(names):
    import vlm_baseline as VB

    def chk(nvidia_smi="nvidia-smi", allow=()):
        ps = [{"pid": str(100 + i), "name": n, "used_memory": "10 MiB", "class": VB.classify_process(n, allow)}
              for i, n in enumerate(names)]
        blocking = [p for p in ps if p["class"] == "block"]
        return {"ok": not blocking, "processes": ps, "blocking": blocking, "error": None}
    return chk


def test_gpu_precheck_rules():
    import vlm_baseline as VB
    desk = [r"C:\Windows\explorer.exe", r"C:\Program Files (x86)\Kaspersky Lab\Kaspersky VPN 5.27\ksdeui.exe"]
    runner = r"C:\Users\x\AppData\Local\Programs\Ollama\lib\ollama\llama-server.exe"
    with patched(VB, "gpu_check", fake_gpu_check(desk)):
        assert NS.gpu_precheck(NS.FEATURES_GPU_ALLOW)["ok"]
    for bad in (runner, r"C:\Users\x\AppData\Local\Programs\Ollama\ollama.exe", r"C:\x\envs\a\python.exe",
                r"D:\tools\other_gpu_job.exe"):
        with patched(VB, "gpu_check", fake_gpu_check(desk + [bad])):
            assert raises(NS.Refused, NS.gpu_precheck, NS.FEATURES_GPU_ALLOW), bad
    # vlm_baseline's own guard lets the runner pass with the VLM allow list; the features check never does
    assert VB.classify_process(runner, NS.VLM_GPU_ALLOW) == "desktop"
    assert VB.classify_process(runner, NS.FEATURES_GPU_ALLOW) == "block"
    assert "llama-server.exe" not in NS.FEATURES_GPU_ALLOW and "llama-server.exe" in NS.VLM_GPU_ALLOW
    # an Ollama process blocks the features check even when its name is given as allowed
    with patched(VB, "gpu_check", fake_gpu_check([r"C:\x\Ollama\ollama.exe"])):
        assert raises(NS.Refused, NS.gpu_precheck, NS.FEATURES_GPU_ALLOW + ("ollama.exe",))
    with patched(VB, "gpu_check", lambda *a, **k: {"ok": False, "processes": [], "blocking": [],
                                                   "error": "nvidia-smi failed: OSError"}):
        assert raises(NS.Refused, NS.gpu_precheck)


# ----------------------------------------------------------------------------------------------- features step
def fake_features_child(seen, meta_edit=None, X=None):
    ref = NS.registered_feature_meta()

    def run(cmd, cwd=None, env=None):
        seen["cmd"], seen["env"] = cmd, env
        seen["n"] = seen.get("n", 0) + 1
        a = {cmd[i]: cmd[i + 1] for i in range(2, len(cmd) - 1) if cmd[i].startswith("--")}
        man = NS.parse_csv(rb(a["--list"]), NS.MANIFEST_COLUMNS)
        meta = copy.deepcopy(ref)
        meta.update({"set": a["--set"], "list": NS.rel(a["--list"]), "list_sha256": NS.sha256_file(a["--list"]),
                     "device": a["--device"], "n": len(man), "cache_dir": NS.rel(a["--cache-dir"])})
        if meta_edit is not None:
            meta_edit(meta)
        os.makedirs(os.path.dirname(a["--out"]), exist_ok=True)
        feats = np.zeros((len(man), 768), np.float32) if X is None else X
        np.savez(a["--out"], ids=np.array([r["crop_id"] for r in man]), sha256=np.array([r["sha256"] for r in man]),
                 feats=feats, meta=np.array(json.dumps(meta, sort_keys=True)))
        return type("R", (), {"returncode": 0})()
    return run


def test_features_step_with_fake_child():
    root = tmpdir("features")
    rows = synth_manifest(4, root)
    seen, allows = {}, []

    def gpu_stub(allow=NS.FEATURES_GPU_ALLOW):
        allows.append(tuple(allow))
        return {"ok": True, "stub": True}
    with patched(NS, "gpu_precheck", gpu_stub):
        s = quiet(NS.features_level, 4, root=root, runner=fake_features_child(seen))
        assert s["features"] == NS.rel(NS.features_path(4, root)) and allows == [NS.FEATURES_GPU_ALLOW]
        a = seen["cmd"]
        assert a[a.index("--set") + 1] == "noise_sweep_k4" and a[a.index("--device") + 1] == "cuda"
        assert a[a.index("--batch-size") + 1] == "64" and a[a.index("--precision") + 1] == "fp32"
        assert a[a.index("--path-col") + 1] == "path" and a[a.index("--ids-col") + 1] == "crop_id"
        assert NS._inside(a[a.index("--cache-dir") + 1], os.path.join(root, "features", "cache"))
        assert seen["env"].get("CUDA_VISIBLE_DEVICES") == NS._START_CUDA_VISIBLE_DEVICES
        NS.FreezeList(root).verify(NS.features_path(4, root))
        assert quiet(NS.features_level, 4, root=root, runner=None)["skipped"]       # frozen: not rerun
        assert NS.check_feature_file(4, root)["set"] == "noise_sweep_k4"
        # a run whose meta is not the registered settings is refused and nothing is frozen
        synth_manifest(8, root)
        for edit in (lambda m: m.update(device="cpu"), lambda m: m.update(tf32=True),
                     lambda m: m["versions"].update(torch="0.0"), lambda m: m["sha256"].update(checkpoint="0" * 64)):
            assert raises(NS.Refused, quiet, NS.features_level, 8, root, 8, print, fake_features_child(seen, edit))
            assert NS.rel(NS.features_path(8, root)) not in NS.FreezeList(root).entries()
        # another torch in this interpreter is refused before the child runs
        n0 = seen["n"]
        alt = copy.deepcopy(NS.registered_feature_meta())
        alt["versions"]["torch"] = "0.0"
        with patched(NS, "registered_feature_meta", lambda *a, **k: alt):
            assert raises(NS.Refused, quiet, NS.features_level, 8, root, 8, print, fake_features_child(seen))
        assert seen["n"] == n0
    assert quiet(NS.features_level, 0, root=root)["reused"].endswith("real_zero.npz")
    assert len(rows) == NS.N_CROPS


def test_features_control_with_fake_child():
    """The features k1 control (fresh cache, pinned command) with a fake child and a synthetic stand-in for the
    registered real_noise features: the feature difference and the changed head decisions of its report."""
    import train_head as TH
    r = reg()
    root = tmpdir("featctl")
    rows1 = synth_manifest(1, root)
    fl = NS.FreezeList(root)
    X = np.random.default_rng(23).normal(0, 1, (NS.N_CROPS, 768)).astype(np.float32)
    fd = tmpdir("featctl_registered")
    synth_feature_file(os.path.join(fd, "real_noise.npz"),
                       [dict(x, crop_id=it["noise"]["crop_id"]) for x, it in zip(rows1, r["items"])], X,
                       set_name="real_noise")
    models = NS.load_models()
    ids = [x["crop_id"] for x in rows1]
    planned = []
    for (arm, seed), m in sorted(models.items()):
        data = TH.predictions_csv(ids, arm, seed, TH.predict_proba(m["model"], X))
        if (arm, seed) == ("plain", 0):                     # one changed answer in the k1 file: the report counts it
            pr = NS.parse_csv(data, NS.PRED_COLUMNS)
            pr[3]["pred"] = next(c for c in NS.CLASSES if c != pr[3]["pred"])
            data = NS.csv_bytes(pr, NS.PRED_COLUMNS)
        planned.append((os.path.join(NS.preds_dir(1, root), f"{arm}_seed{seed}.csv"), data))
        planned.append((os.path.join(NS.preds_dir(1, root, "restricted"), f"{arm}_seed{seed}.csv"),
                        NS.restrict_csv_bytes(data)))
    NS.write_guarded(planned, fl)
    fl.add([p for p, _ in planned], "synthetic k1 predictions")
    Xc = X.copy()
    Xc[[5, 9, 11], 0] += np.float32(1e-6)
    seen = {}
    with patched(NS, "gpu_precheck", lambda allow=NS.FEATURES_GPU_ALLOW: {"ok": True, "stub": True}):
        rep = quiet(NS.features_control, root, runner=fake_features_child(seen, X=Xc), models=models, reg=r,
                    features_dir=fd, verify=False)
        a = seen["cmd"]
        assert a[a.index("--set") + 1] == NS.CONTROL_SET and a[a.index("--device") + 1] == "cuda"
        assert NS._inside(a[a.index("--cache-dir") + 1], os.path.join(root, "features", "cache_k1_control"))
        assert a[a.index("--list") + 1] == NS.manifest_path(1, root)
        fd_ = rep["feature_difference"]
        assert 0 < fd_["max_abs_diff"] < 1e-5 and fd_["n_rows_identical"] == NS.N_CROPS - 3 and fd_["n_rows"] == 150
        assert rep["n_decisions_changed"] == {"registered": 1, "restricted": 0}, rep["n_decisions_changed"]
        assert rep["heads"]["registered/plain_seed0"]["n_decisions_changed"] == 1 and len(rep["heads"]) == 18
        assert rep["files_written_now"] == 18 and rep["script_sha256"] == NS.script_sha256()
        for decision in NS.DECISIONS:
            for (arm, seed) in models:
                NS.FreezeList(root).verify(os.path.join(NS.control_preds_dir(root, decision), f"{arm}_seed{seed}.csv"))
        NS.FreezeList(root).verify(NS.control_features_path(root))
        assert json.load(open(NS.control_report_path("features", root), encoding="utf-8"))["n_decisions_changed"] == \
            rep["n_decisions_changed"]
        again = quiet(NS.features_control, root, runner=None, models=models, reg=r, features_dir=fd, verify=False)
        assert again["files_written_now"] == 0 and again["n_decisions_changed"] == rep["n_decisions_changed"]
    same = NS.features_control_report(root, NS.FreezeList(root), r, fd, False)
    assert same["n_decisions_changed"] == rep["n_decisions_changed"] and same["feature_difference"] == fd_


# ----------------------------------------------------------------------------------------------- VLM
class FakeOllama:
    def __init__(self, version, digest):
        self.v, self.d, self.n = version, digest, 0

    def version(self):
        self.n += 1
        return self.v

    def model_digest(self, model):
        return self.d


def one_hot(pred):
    return {c: ("1.0" if pred == n else "0.0") for c, n in zip(NS.PROB_COLUMNS, NS.CLASSES)}


def fake_vlm_child(answer, seen=None, log_edit=None, returncode=0):
    """A stand-in for vlm_baseline.py: answers the adapter manifest with answer(i, row) and writes a run log of the
    registered runtime (then log_edit(log))."""
    import vlm_baseline as VB
    ref = NS.vlm_reference()

    def run(cmd, cwd=None, env=None):
        if seen is not None:
            seen.update(cmd=cmd, env=env, n=seen.get("n", 0) + 1)
        if returncode:
            return type("R", (), {"returncode": returncode})()
        man, out_root = cmd[cmd.index("--manifest") + 1], cmd[cmd.index("--out-root") + 1]
        ad = NS.parse_csv(rb(man), NS.VLM_MANIFEST_COLUMNS)
        assert all(x["crop_id"].startswith("noise_k") and x["variant"] == "noise" for x in ad)
        data = pred_csv([{"crop_id": x["crop_id"], "model": NS.VLM, "seed": "0", "pred": answer(i, x),
                          **one_hot(answer(i, x))} for i, x in enumerate(ad)])
        NS.atomic_write_bytes(os.path.join(out_root, "preds", "noise", NS.VLM_FILE), data)
        v = ref["ollama_version"]
        log = {"script_sha256": VB.SCRIPT_SHA256, "manifest_sha256": NS.sha256_file(man), "variant": "noise",
               "limit": 0, "ollama_version": v, "model": VB.MODEL, "model_digest": ref["model_digest"],
               "prompt_sha256": VB.PROMPT_SHA256, "config_sha256": VB.CONFIG_SHA256,
               "gpu_check": {"ok": True, "processes": [], "blocking": [], "error": None},
               "counts": {"rows": len(ad), "called": len(ad), "from_cache": 0},
               "csv_provenance": {"ollama_version": {v: len(ad)}, "script_sha256": {VB.SCRIPT_SHA256: len(ad)}},
               "preds_csv_sha256": hashlib.sha256(data).hexdigest()}
        if log_edit is not None:
            log_edit(log)
        NS.atomic_write_bytes(os.path.join(out_root, "vlm", "run_noise.json"), NS.json_bytes(log))
        return type("R", (), {"returncode": 0})()
    return run


def test_vlm_reference():
    import vlm_baseline as VB
    ref = NS.vlm_reference()
    assert set(ref) == set(NS.VLM_RUNTIME_KEYS) and ref["model"] == VB.MODEL
    assert ref["model_digest"].startswith(NS.VLM_DIGEST_PREFIX) and len(ref["model_digest"]) == 64
    assert ref["ollama_version"] == NS.OLLAMA_VERSION
    assert ref["prompt_sha256"] == VB.PROMPT_SHA256 and ref["config_sha256"] == VB.CONFIG_SHA256
    assert NS.sha256_file(NS.ENV_JSON) == NS.ENV_JSON_SHA256
    d = tmpdir("vlmref")
    p = os.path.join(d, "environment.json")
    wb(p, rb(NS.ENV_JSON))
    assert NS.vlm_reference(p) == ref                                   # an exact copy passes
    wb(p, rb(NS.ENV_JSON) + b" ")
    assert raises(NS.Refused, NS.vlm_reference, p)                      # another file
    doc = json.loads(rb(NS.ENV_JSON).decode("utf-8"))
    for field, value in (("model_digest", "0" * 64), ("ollama_version", "0.41.0"), ("prompt_sha256", "1" * 64),
                         ("config_sha256", "2" * 64), ("sha256", "3" * 64), ("model", "other:7b"),
                         ("variant", "zero"), ("script_sha256", "4" * 64), ("file", "elsewhere.json")):
        alt = copy.deepcopy(doc)
        for run in alt["ollama_vlm"]["runs"]:
            if run["file"] == NS.rel(NS.REG_VLM_LOG):
                run[field] = value
        data = json.dumps(alt).encode("utf-8")
        wb(p, data)
        assert raises(NS.Refused, NS.vlm_reference, p, hashlib.sha256(data).hexdigest()), field
    # the server pre-check
    assert NS.vlm_precheck(ref, client=FakeOllama(ref["ollama_version"], ref["model_digest"]))["model_digest"] == \
        ref["model_digest"]
    for v, dg in (("0.41.0", ref["model_digest"]), (ref["ollama_version"], "0" * 64), (ref["ollama_version"], None)):
        assert raises(NS.Refused, NS.vlm_precheck, ref, None, FakeOllama(v, dg)), (v, dg)


def test_vlm_level_with_fake_child():
    import vlm_baseline as VB
    ref = NS.vlm_reference()
    good = FakeOllama(ref["ollama_version"], ref["model_digest"])
    root = tmpdir("vlm")
    rows = synth_manifest(2, root)
    seen = {}
    s = quiet(NS.vlm_level, 2, root=root, runner=fake_vlm_child(
        lambda i, x: "concrete" if i % 5 else "formwork", seen), client=good)
    assert s["n"] == NS.N_CROPS and s["written_now"] == 3 and good.n == 1
    cmd = seen["cmd"]
    assert cmd[cmd.index("--variant") + 1] == "noise"
    assert cmd[cmd.index("--out-root") + 1] == NS.vlm_root(2, root)
    assert [cmd[i + 1] for i, c in enumerate(cmd) if c == "--gpu-allow"] == list(NS.VLM_GPU_ALLOW)
    assert seen["env"]["CUDA_VISIBLE_DEVICES"] == "-1"
    got = NS.parse_csv(rb(os.path.join(NS.preds_dir(2, root), NS.VLM_FILE)), NS.PRED_COLUMNS)
    assert [g["crop_id"] for g in got] == [r["crop_id"] for r in rows]
    assert sum(g["pred"] == "formwork" for g in got) == 30
    assert rb(os.path.join(NS.preds_dir(2, root, "restricted"), NS.VLM_FILE)) == \
        rb(os.path.join(NS.preds_dir(2, root), NS.VLM_FILE))
    fl = NS.FreezeList(root)
    for p in (os.path.join(NS.preds_dir(2, root), NS.VLM_FILE), os.path.join(NS.preds_dir(2, root, "restricted"),
                                                                            NS.VLM_FILE),
              os.path.join(NS.vlm_root(2, root), "preds", "noise", NS.VLM_FILE),
              os.path.join(NS.vlm_root(2, root), "manifest_vlm.csv"), NS.runtime_path(2, root)):
        fl.verify(p)
    rec = json.load(open(NS.runtime_path(2, root), encoding="utf-8"))
    assert rec["runtime"] == {x: ref[x] for x in NS.VLM_RUNTIME_KEYS} and rec["vlm_baseline_sha256"] == VB.SCRIPT_SHA256
    assert rec["rekeyed_csv_sha256"] == NS.sha256_file(os.path.join(NS.preds_dir(2, root), NS.VLM_FILE))
    idx = json.load(open(os.path.join(NS.preds_dir(2, root), "index.json"), encoding="utf-8"))
    assert NS.VLM_FILE in idx["registered_files_sha256"] and idx["vlm"]["adapter_manifest"].endswith("manifest_vlm.csv")
    assert all(idx["vlm"][x] == ref[x] for x in NS.VLM_RUNTIME_KEYS)                # the runtime copied
    assert idx["vlm"]["runtime_check"] == NS.rel(NS.runtime_path(2, root))
    # a rerun (every answer as before) writes nothing new
    assert quiet(NS.vlm_level, 2, root=root, runner=fake_vlm_child(lambda i, x: "concrete" if i % 5 else "formwork"),
                 client=good)["written_now"] == 0
    # refusals on level 4: nothing is re-keyed, no runtime record is written
    synth_manifest(4, root)
    n0 = seen["n"]
    assert raises(NS.Refused, quiet, NS.vlm_level, 4, root, None, NS.VLM_GPU_ALLOW, print,
                  fake_vlm_child(lambda i, x: "concrete", seen), FakeOllama("0.41.0", ref["model_digest"]))
    assert seen["n"] == n0 and not os.path.exists(NS.vlm_root(4, root))           # the server check came first
    edits = {"model_digest": lambda lg: lg.update(model_digest="0" * 64),
             "ollama_version": lambda lg: lg.update(ollama_version="0.41.0"),
             "prompt": lambda lg: lg.update(prompt_sha256="0" * 64),
             "config": lambda lg: lg.update(config_sha256="0" * 64),
             "script": lambda lg: lg.update(script_sha256="0" * 64),
             "answers of another version": lambda lg: lg["csv_provenance"]["ollama_version"].update({"0.39.0": 1}),
             "answers of another script": lambda lg: lg["csv_provenance"]["script_sha256"].update({"0" * 64: 1}),
             "gpu guard off": lambda lg: lg.update(gpu_check={"skipped": True, "reason": "--force-gpu-check-off"}),
             "limit": lambda lg: lg.update(limit=5), "csv": lambda lg: lg.update(preds_csv_sha256="0" * 64),
             "rows": lambda lg: lg["counts"].update(rows=149),
             "manifest": lambda lg: lg.update(manifest_sha256="0" * 64),
             "variant": lambda lg: lg.update(variant="zero"), "model": lambda lg: lg.update(model="other:7b")}
    for name, edit in edits.items():
        assert raises(NS.Refused, quiet, NS.vlm_level, 4, root, None, NS.VLM_GPU_ALLOW, print,
                      fake_vlm_child(lambda i, x: "concrete", seen, edit), good), name
    assert raises(NS.Refused, quiet, NS.vlm_level, 4, root, None, NS.VLM_GPU_ALLOW, print,
                  fake_vlm_child(lambda i, x: "concrete", seen, returncode=3), good)
    assert not os.path.exists(NS.preds_dir(4, root)) and not os.path.exists(NS.runtime_path(4, root))
    assert quiet(NS.vlm_level, 1, root=root)["reused"] == "preds/noise/" + NS.VLM_FILE


def synth_registered_vlm(folder, answers):
    """A synthetic stand-in for the registered preds/noise VLM file: the registered Kat_1 noise crop ids with the
    given answers {key: pred}, plus one row of another floor (dropped as read)."""
    out = [{"crop_id": it["noise"]["crop_id"], "model": NS.VLM, "seed": "0", "pred": answers[it["key"]],
            **one_hot(answers[it["key"]])} for it in reg()["items"]]
    out.append({"crop_id": "noise_2d_X999_tour0", "model": NS.VLM, "seed": "0", "pred": "concrete",
                **one_hot("concrete")})
    os.makedirs(os.path.join(folder, "noise"), exist_ok=True)
    wb(os.path.join(folder, "noise", NS.VLM_FILE), pred_csv(out))


def test_vlm_control_with_fake_child():
    ref = NS.vlm_reference()
    r = reg()
    root = tmpdir("vlmctl")
    rows1 = synth_manifest(1, root)
    keys = [it["key"] for it in r["items"]]
    registered = {x: ("formwork" if i % 10 == 0 else "concrete") for i, x in enumerate(keys)}
    pr = tmpdir("vlmctl_registered")
    synth_registered_vlm(pr, registered)
    by_id = {x["crop_id"]: NS.row_key(x) for x in rows1}

    def answer(i, x):                                    # three answers differ from the registered ones
        key = by_id[x["crop_id"][len(NS.VLM_PREFIX):]]
        flip = keys.index(key) in (1, 2, 10)
        return ("formwork" if registered[key] == "concrete" else "concrete") if flip else registered[key]
    seen = {}
    rep = quiet(NS.vlm_control, root, runner=fake_vlm_child(answer, seen),
                client=FakeOllama(ref["ollama_version"], ref["model_digest"]), reg=r, verify=False, preds_root=pr)
    assert seen["cmd"][seen["cmd"].index("--out-root") + 1] == NS.vlm_root(NS.CONTROL, root)
    assert rep["cache_was_new_at_start"] is True and rep["runtime"] == {"status": "as registered"}
    ag = rep["agreement_with_registered"]
    assert (ag["n"], ag["n_agree"]) == (150, 147) and abs(ag["share_agree"] - 147 / 150) < 1e-15
    cross = ag["reference_x_new"]
    assert cross["concrete"]["formwork"] == 2 and cross["formwork"]["concrete"] == 1
    assert cross["formwork"]["formwork"] == 14 and cross["concrete"]["concrete"] == 133
    fl = NS.FreezeList(root)
    for p in (os.path.join(NS.control_preds_dir(root), NS.VLM_FILE), NS.runtime_path(NS.CONTROL, root),
              os.path.join(NS.vlm_root(NS.CONTROL, root), "manifest_vlm.csv")):
        fl.verify(p)
    assert json.load(open(NS.control_report_path("vlm", root), encoding="utf-8"))["agreement_with_registered"] == ag
    assert NS.vlm_control_report(root, fl, r, False, pr)["agreement_with_registered"] == ag
    assert NS.answer_agreement({"a": "concrete", "b": "x"}, {"a": "concrete", "b": "invalid"})["n_agree"] == 2
    assert raises(ValueError, NS.answer_agreement, {"a": "concrete"}, {"b": "concrete"})


def write_synth_runtime(root, k, ref, **override):
    """A frozen VLM runtime record for level k (or the control) naming the level's VLM CSV."""
    import vlm_baseline as VB
    csv_path = os.path.join(NS.control_preds_dir(root) if k == NS.CONTROL else NS.preds_dir(k, root), NS.VLM_FILE)
    rt = dict({x: ref[x] for x in NS.VLM_RUNTIME_KEYS}, **override)
    rec = {"study": "E1", "level": k, "runtime": rt, "vlm_baseline_sha256": VB.SCRIPT_SHA256,
           "rekeyed_csv_sha256": NS.sha256_file(csv_path)}
    p = NS.runtime_path(k, root)
    NS.write_guarded([(p, NS.json_bytes(rec))], NS.FreezeList(root))
    NS.FreezeList(root).add([p], "synthetic runtime record")


def test_vlm_runtime_in_analysis():
    ref = NS.vlm_reference()
    root = tmpdir("vlmrt")
    keys_all = [it["key"] for it in reg()["items"]]
    for k in NS.LEVELS:
        rows = synth_manifest(k, root)
        if k in NS.NEW_LEVELS:
            write_synth_preds(root, k, NS.VLM, 0, {x: "concrete" for x in keys_all}, rows)
    write_synth_runtime(root, 2, ref)                                     # as registered
    write_synth_runtime(root, 4, ref, model_digest="0" * 64)              # another model digest
    fl = NS.FreezeList(root)                                              # k8: no runtime record
    levels = {k: NS._load_level(k, root, fl, reg()) for k in NS.LEVELS}
    rep, excluded = NS._vlm_runtime(levels, root, fl)
    per = rep["per_level"]
    assert per["2"]["status"] == "evaluated" and per["2"]["model_digest"] == ref["model_digest"]
    assert per["4"]["status"] == "not evaluable" and "model_digest" in per["4"]["reason"]
    assert per["8"]["status"] == "not evaluable" and "no runtime record" in per["8"]["reason"]
    assert set(excluded) == {(NS.VLM, 4), (NS.VLM, 8)} and rep["reference"] == ref
    assert (NS.VLM, 0) in levels[2]["preds"]["registered"] and (NS.VLM, 0) not in levels[4]["preds"]["registered"]
    assert (NS.VLM, 0) not in levels[8]["preds"]["restricted"]
    W = NS.bootstrap_weights(NS.N_COLUMNS)
    t = NS._model_table(levels, "registered", scored_keys(), W, excluded)[NS.VLM]
    assert t["per_level"]["4"] == {"status": "not evaluable", "reason": excluded[(NS.VLM, 4)]}
    assert t["per_level"]["2"]["status"] == "evaluated" and t["per_level"]["1"]["status"] == "not run"
    assert t["not_concrete_minus_k1"]["8"]["reason"] == excluded[(NS.VLM, 8)]
    # a failing reference record makes every run level 'not evaluable'
    levels = {k: NS._load_level(k, root, fl, reg()) for k in NS.LEVELS}

    def broken(*a, **k):
        raise NS.Refused("the reference record is broken")
    with patched(NS, "vlm_reference", broken):
        rep, excluded = NS._vlm_runtime(levels, root, fl)
    assert all(v["status"] == "not evaluable" for v in rep["per_level"].values()) and len(excluded) == 3
    # a runtime record that is not frozen is refused
    p = NS.runtime_path(2, root)
    wb(p, rb(p) + b" ")
    levels = {k: NS._load_level(k, root, fl, reg()) for k in NS.LEVELS}
    assert raises(NS.Refused, NS._vlm_runtime, levels, root, fl)


# ----------------------------------------------------------------------------------------------- analysis core
def synth_keys(n=50):
    return [[("Kat_1", t, f"1d_X{c:03d}") for t in NS.TOURS] for c in range(n)]


def pattern(keys, rule):
    """{key: pred} from rule(u) with one uniform u per crop, fixed across levels (nested answers)."""
    rng = np.random.default_rng(99)
    u = {x: rng.uniform() for ks in keys for x in ks}
    return {x: rule(u[x]) for x in u}


def test_bootstrap_pairing():
    keys = synth_keys()
    W = NS.bootstrap_weights(50, NS.B, NS.BOOT_SEED)
    assert W.shape == (NS.B, 50) and np.all(W.sum(1) == 50)
    draws = NS.S.bootstrap_column_draws(50, NS.B, NS.BOOT_SEED)
    for i in range(5):
        assert np.array_equal(W[i], np.bincount(next(draws), minlength=50))
    p1 = pattern(keys, lambda u: "starter_bars" if u < 0.2 else "concrete")
    p8 = pattern(keys, lambda u: "starter_bars" if u < 0.6 else "concrete")
    c1, c8 = NS.column_counts(p1, keys), NS.column_counts(p8, keys)
    assert c1.sum() == 150 and c1.shape == (50, 4)
    r1, r8 = NS.run_outcomes(c1, W), NS.run_outcomes(c8, W)
    # a draw value is the ratio of sums over the drawn columns (a drawn column brings its 3 crops)
    idx = np.repeat(np.arange(50), W[3].astype(int))
    nc = (c1.sum(1) - c1[:, NS.CONC])[idx].sum() / c1.sum(1)[idx].sum()
    assert abs(r1["nc_draws"][3] - nc) < 1e-15
    d = NS.paired_difference(r8["nc"], r8["nc_draws"], r1["nc"], r1["nc_draws"])
    diffs = NS.snap(r8["nc_draws"] - r1["nc_draws"])
    assert d["ci95"] == S.percentile_interval(diffs) and d["share_draws_le_0"] == float(np.mean(diffs <= 0))
    assert NS.Fraction(d["value_exact"]) == r8["nc"] - r1["nc"]
    # an invalid answer is not concrete and not starter_bars; a missing one is an error
    q = dict(p1)
    q[keys[0][0]] = "invalid"
    cq = NS.column_counts(q, keys)
    assert cq[0, NS.NO_PRED] == 1 and cq[:, NS.SB].sum() == c1[:, NS.SB].sum() - (p1[keys[0][0]] == "starter_bars")
    del q[keys[1][1]]
    assert raises(ValueError, NS.column_counts, q, keys)
    # seed means: exact mean of the seeds, draws = mean of the seed draws
    mo = NS.model_outcomes({0: r1, 1: r8})
    assert mo["nc"] == (r1["nc"] + r8["nc"]) / 2 and np.allclose(mo["nc_draws"], (r1["nc_draws"] + r8["nc_draws"]) / 2)


def test_e1a_rule():
    keys = synth_keys()
    W = NS.bootstrap_weights(50, NS.B, NS.BOOT_SEED)

    def verdict(rule1, rule8):
        r1 = NS.run_outcomes(NS.column_counts(pattern(keys, rule1), keys), W)
        r8 = NS.run_outcomes(NS.column_counts(pattern(keys, rule8), keys), W)
        return NS.e1a_verdict(NS.paired_difference(r8["nc"], r8["nc_draws"], r1["nc"], r1["nc_draws"]))
    v = verdict(lambda u: "starter_bars" if u < 0.1 else "concrete", lambda u: "starter_bars" if u < 0.6 else
                "concrete")
    assert v["verdict"] == "holds" and v["point_rule_met"] and v["interval_rule_met"]
    same = lambda u: "starter_bars" if u < 0.3 else "concrete"                       # noqa: E731
    v = verdict(same, same)
    assert v["verdict"] == "does not hold" and not v["point_rule_met"] and v["k8_minus_k1"]["ci95"] == [0.0, 0.0]
    v = verdict(lambda u: "concrete" if u < 0.9 else "formwork", same)
    assert v["verdict"] == "holds"                                                   # any not-concrete class counts
    # a decrease does not hold
    assert verdict(same, lambda u: "concrete")["verdict"] == "does not hold"
    # an increase confined to 2 of 50 columns: point > 0, but the interval reaches 0
    p1 = {x: "concrete" for ks in keys for x in ks}
    p8 = dict(p1)
    for x in keys[3] + keys[17]:
        p8[x] = "starter_bars"
    r1, r8 = NS.run_outcomes(NS.column_counts(p1, keys), W), NS.run_outcomes(NS.column_counts(p8, keys), W)
    v = NS.e1a_verdict(NS.paired_difference(r8["nc"], r8["nc_draws"], r1["nc"], r1["nc_draws"]))
    assert v["point_rule_met"] and not v["interval_rule_met"] and v["verdict"] == "does not hold"
    assert v["k8_minus_k1"]["ci95"][0] == 0.0


def test_e1b_rule():
    keys = synth_keys()
    W = NS.bootstrap_weights(50, NS.B, NS.BOOT_SEED)
    conc = {x: "concrete" for ks in keys for x in ks}
    flat = [x for ks in keys for x in ks]

    def arm_with(n_sb, n_fw, seeds=(0, 1, 2)):
        """n_sb / n_fw: one value for every seed, or one per seed."""
        per, cnt = {}, {}
        for i, s in enumerate(seeds):
            a = n_sb[i] if isinstance(n_sb, tuple) else n_sb
            b = n_fw[i] if isinstance(n_fw, tuple) else n_fw
            p8 = dict(conc)
            for x in flat[:a]:
                p8[x] = "starter_bars"
            for x in flat[a:a + b]:
                p8[x] = "formwork"
            per[s] = NS.transitions(conc, p8, keys)
            cnt[s] = (NS.column_counts(conc, keys), NS.column_counts(p8, keys))
        return NS.e1b_arm(per, W, cnt)
    a = arm_with(8, 2)
    assert a["extra_not_concrete"] == 30 and a["of_which_starter_bars"] == 24 and a["starter_bars_share_exact"] == "4/5"
    assert a["net_reading"]["ratio"] == 0.8 and a["per_seed"]["1"]["starter_bars_share"] == 0.8
    assert a["starter_bars_share_seed_mean_exact"] == "4/5"                 # equal seeds: seed mean = pooled share
    b, c, none = arm_with(10, 0), arm_with(7, 3), arm_with(0, 0)
    assert NS.e1b_verdict({"plain": a, "appearance": b, "clutter": a})["verdict"] == "holds"     # 4/5 is enough
    v = NS.e1b_verdict({"plain": a, "appearance": b, "clutter": c})
    assert v["verdict"] == "does not hold" and v["arms_below_0.8"] == ["clutter"]
    v = NS.e1b_verdict({"plain": a, "appearance": none, "clutter": b})
    assert v["verdict"] == "not evaluable" and none["starter_bars_share"] is None
    assert NS.e1b_verdict({"plain": c, "appearance": none, "clutter": b})["verdict"] == "does not hold"
    assert NS.e1b_verdict({"plain": a, "appearance": None, "clutter": b})["verdict"] == "not evaluable"
    # unequal seeds: the pooled share (the registered reading) and the seed-mean share differ
    u = arm_with((1, 3, 8), (0, 6, 2))                       # per seed 1/1, 3/9, 8/10
    assert u["starter_bars_share_exact"] == "3/5" and u["starter_bars_share_seed_mean_exact"] == "32/45"
    assert u["per_seed"]["1"]["starter_bars_share_exact"] == "1/3"
    assert NS.e1b_verdict({"plain": u, "appearance": b, "clutter": b})["verdict"] == "does not hold"
    w = arm_with((0, 8, 8), (0, 2, 2))                       # seed 0 has no extra answer
    assert w["starter_bars_share_exact"] == "4/5" and w["starter_bars_share_seed_mean"] is None
    assert w["per_seed"]["0"]["starter_bars_share"] is None
    assert NS.e1b_verdict({"plain": w, "appearance": b, "clutter": b})["verdict"] == "holds"     # the pooled reading
    # transitions: back to concrete and class changes among not-concrete answers are counted, not 'extra'
    p1 = dict(conc)
    p1[keys[0][0]], p1[keys[0][1]], p1[keys[0][2]] = "starter_bars", "formwork", "starter_bars"
    p8 = dict(conc)
    p8[keys[0][1]], p8[keys[0][2]], p8[keys[1][0]] = "starter_bars", "starter_bars", "invalid"
    t = NS.transitions(p1, p8, keys)
    assert (t["back"].sum(), t["other"].sum(), t["new_nc"].sum(), t["new_sb"].sum()) == (1, 1, 1, 0)
    # the pooled-ratio interval uses the same draws; draws without extra answers are left out
    assert a["pooled_share_ci95_descriptive"] is not None and none["pooled_share_ci95_descriptive"] is None
    assert none["n_draws_without_extra_answers"] == NS.B and "share_ci95_descriptive" not in a
    assert set(NS.E1B_DEFINITIONS) >= {"starter_bars_share", "starter_bars_share_seed_mean",
                                       "pooled_share_ci95_descriptive"}


def test_load_level_refusals():
    """_load_level refuses a frozen manifest whose offsets are not k x the registered draws, and one whose
    true_box_share does not follow from the geometry; an unchanged one loads."""
    r = reg()

    def bump_dx(rows):
        rows[5]["dx"] = repr(float(rows[5]["dx"]) + 1e-9)

    def bump_share(rows):
        rows[7]["true_box_share"] = repr(float(rows[7]["true_box_share"]) - 1e-6)

    def bump_window(rows):
        w = json.loads(rows[9]["window"])
        rows[9]["window"] = json.dumps([w[0] + 600, w[1], w[2] + 600, w[3]], separators=(",", ":"))
    for name, mutate in (("dx", bump_dx), ("share", bump_share), ("window", bump_window)):
        root = tmpdir(f"loadlevel_{name}")
        synth_manifest(2, root, mutate=mutate)
        assert raises(NS.Refused, NS._load_level, 2, root, NS.FreezeList(root), r), name
    root = tmpdir("loadlevel_ok")
    synth_manifest(2, root)
    lv = NS._load_level(2, root, NS.FreezeList(root), r)
    assert lv["preds"] == {"registered": {}, "restricted": {}} and len(lv["geo"]) == NS.N_CROPS
    assert NS._load_level(4, root, NS.FreezeList(root), r) is None                 # a level not cut


def probs_of(pred):
    return {"starter_bars": ("0.8", "0.05", "0.15"), "formwork": ("0.1", "0.8", "0.1"),
            "concrete": ("0.1", "0.1", "0.8"), "invalid": ("0.0", "0.0", "0.0")}[pred]


def write_synth_preds(root, k, model, seed, preds, rows):
    out = []
    for r in rows:
        p = preds[NS.row_key(r)]
        out.append(dict(zip(NS.PRED_COLUMNS, [r["crop_id"], model, str(seed), p, *probs_of(p)])))
    data = pred_csv(out)
    paths = [(os.path.join(NS.preds_dir(k, root), f"{model}_seed{seed}.csv"), data),
             (os.path.join(NS.preds_dir(k, root, "restricted"), f"{model}_seed{seed}.csv"),
              data if model == NS.VLM else NS.restrict_csv_bytes(data))]
    NS.write_guarded(paths, NS.FreezeList(root))
    NS.FreezeList(root).add([p for p, _ in paths], "synthetic predictions")


@contextlib.contextmanager
def analysis_env(external):
    """The analysis with the k0 / k1 cross-checks stubbed (synthetic predictions) and the external freeze copy at a
    test path."""
    with patched(NS, "_cross_checks", lambda *a, **kw: ({"stubbed": True}, [])), \
            patched(NS, "EXTERNAL_FREEZE", external):
        yield


def test_analyse_end_to_end_synthetic():
    root = tmpdir("analyse")
    keys_all = [it["key"] for it in reg()["items"]]
    rng = np.random.default_rng(5)
    u = {x: rng.uniform() for x in keys_all}
    level_sb = {0: 0.1, 1: 0.1, 2: 0.3, 4: 0.5, 8: 0.8}
    ref = NS.vlm_reference()

    def plain(k, x):
        return "starter_bars" if u[x] < level_sb[k] else "concrete"

    def clutter(k, x):
        if k == 8 and 0.1 <= u[x] < 0.45:
            return "formwork"
        return plain(k, x)

    def appearance(k, x):
        return "starter_bars" if u[x] < 0.05 else "concrete"

    def vlm(k, x):
        return "formwork" if (k >= 4 and u[x] > 0.9) else "concrete"
    rules = {"plain": plain, "appearance": appearance, "clutter": clutter, NS.VLM: vlm}
    for k in NS.LEVELS:
        rows = synth_manifest(k, root)
        for model, fn in rules.items():
            if model == NS.VLM and k == 4:
                continue                                         # the VLM 'not run' at k = 4
            for s in NS.MODEL_SEEDS[model]:
                write_synth_preds(root, k, model, s, {x: fn(k, x) for x in keys_all}, rows)
    for k in (2, 8):
        write_synth_runtime(root, k, ref)
    out_json, out_md = os.path.join(root, "a.json"), os.path.join(root, "a.md")
    ext = os.path.join(root, "external", "noise_sweep.sha256")
    with analysis_env(ext):
        res = quiet(NS.analyse, root, out_json, out_md)
    doc = json.load(open(out_json, encoding="utf-8"))
    assert doc["rules"]["E1-a"]["per_model"]["plain"]["verdict"] == "holds"
    assert doc["rules"]["E1-a"]["per_model"]["clutter"]["verdict"] == "holds"
    assert doc["rules"]["E1-a"]["per_model"]["appearance"]["verdict"] == "does not hold"
    assert doc["rules"]["E1-a"]["per_model"][NS.VLM]["verdict"] in ("holds", "does not hold")
    e1b = doc["rules"]["E1-b"]
    assert e1b["per_arm"]["plain"]["starter_bars_share"] == 1.0
    assert e1b["per_arm"]["plain"]["starter_bars_share_seed_mean"] == 1.0
    assert e1b["per_arm"]["plain"]["pooled_share_ci95_descriptive"] == [1.0, 1.0]
    assert e1b["per_arm"]["appearance"]["extra_not_concrete"] == 0
    assert e1b["per_arm"]["clutter"]["starter_bars_share"] < 0.8 and e1b["verdict"] == "does not hold"
    assert e1b["definitions"] == NS.E1B_DEFINITIONS
    n1 = sum(plain(1, x) != "concrete" for x in keys_all) / 150
    n8 = sum(plain(8, x) != "concrete" for x in keys_all) / 150
    t = doc["outcomes"]["registered"]["plain"]
    assert abs(t["per_level"]["1"]["not_concrete_share"] - n1) < 1e-12
    assert abs(t["not_concrete_minus_k1"]["8"]["value"] - (n8 - n1)) < 1e-12
    assert doc["outcomes"]["restricted"]["plain"]["per_level"]["8"]["not_concrete_share"] == 0.0
    assert doc["outcomes"]["registered"][NS.VLM]["per_level"]["4"]["status"] == "not run"
    assert "not evaluable" in str(doc["outcomes"]["registered"][NS.VLM]["not_concrete_minus_k1"]["4"])
    assert NS.VLM not in doc["outcomes"]["restricted"]
    vr = doc["vlm_runtime"]["per_level"]
    assert vr["2"]["status"] == vr["8"]["status"] == "evaluated" and vr["4"]["status"] == "not run"
    g = doc["geometry"]["per_level"]
    assert all(g[str(k)]["true_box_share"]["min"] == 1.0 and g[str(k)]["window_iou_with_k0"]["min"] == 1.0
               for k in NS.LEVELS)
    assert abs(g["8"]["offset_xy_m"]["median"] - 8 * g["1"]["offset_xy_m"]["median"]) < 1e-12
    assert "clipped to the frame" in doc["geometry"]["definition"]
    assert doc["design"]["scored_set"]["n_columns"] == 50 and doc["design"]["n_crops_per_level"] == 150
    assert doc["descriptive"]["not_concrete_vs_geometry"]["true_box_share_bins"]["1"]["n_crop_levels"] == 750
    assert doc["descriptive"]["tolerance"]["registered/plain"]["first_level_above_k1"] == 2
    assert doc["controls"] == {"vlm_k1": "not run", "features_k1": "not run"}
    assert doc["external_freeze"]["status"].startswith("absent")
    assert doc["writers"] == {}                                          # synthetic files carry no writer record
    inputs = {x["path"] for x in doc["inputs"]}
    assert NS.rel(NS.runtime_path(8, root)) in inputs and NS.rel(NS.ENV_JSON) in inputs
    md = open(out_md, encoding="utf-8").read()
    assert "E1-a" in md and "| plain |" in md and "not run" in md and "pooled-ratio interval" in md
    assert "(arms below 4/5: clutter)" in md
    assert not re.search(r"\bD\d+\b", md), re.findall(r"\bD\d+\b", md)          # no protocol decision code
    assert not any(re.search(r"E1-[ab]|\bD\d+\b", line) for line in md.splitlines() if line.startswith("|"))
    assert res["freeze_list"]["sha256"] == NS.sha256_file(NS.FreezeList(root).path)
    # the external freeze copy: complete -> recorded; a study file missing from it -> refused
    os.makedirs(os.path.dirname(ext))
    shutil.copyfile(NS.FreezeList(root).path, ext)
    with analysis_env(ext):
        doc2 = quiet(NS.analyse, root, out_json, out_md)
    assert doc2["external_freeze"]["sha256"] == NS.sha256_file(ext) and doc2["external_freeze"]["n_files"] > 0
    lines = rb(ext).decode("utf-8").splitlines(keepends=True)
    wb(ext, "".join(x for x in lines if NS.rel(NS.runtime_path(2, root)) not in x).encode("utf-8"))
    with analysis_env(ext):
        assert raises(NS.Refused, quiet, NS.analyse, root, out_json, out_md)
    os.remove(ext)
    # a prediction file that is not frozen is refused; an old analysis is kept aside on rewrite
    p = os.path.join(NS.preds_dir(2, root), "plain_seed0.csv")
    data = open(p, "rb").read()
    wb(p, data.replace(b"concrete", b"formwork", 1))
    with analysis_env(ext):
        assert raises(NS.Refused, quiet, NS.analyse, root, out_json, out_md)
    wb(p, data)
    with analysis_env(ext):
        quiet(NS.analyse, root, out_json, out_md)
    assert any(n.startswith("a.json.replaced.") for n in os.listdir(root))


def test_geometry_bins_synthetic():
    """With synthetic windows shifted right by 40 k px, true_box_share falls below 1; the bins of the descriptive
    relation and their not-concrete shares equal a hand count."""
    root = tmpdir("bins")
    keys_all = [it["key"] for it in reg()["items"]]
    rng = np.random.default_rng(17)
    u = {x: rng.uniform() for x in keys_all}
    rules = {"plain": lambda k, x: "starter_bars" if u[x] < 0.1 + 0.08 * k else "concrete",
             "appearance": lambda k, x: "concrete",
             "clutter": lambda k, x: "formwork" if u[x] > 0.95 - 0.05 * k else "concrete"}
    shares = {}
    for k in NS.LEVELS:
        rows = synth_manifest(k, root, windows_zero=False)
        for r in rows:
            shares[(k, NS.row_key(r))] = float(r["true_box_share"])
        for model, fn in rules.items():
            for s in NS.HEAD_SEEDS:
                write_synth_preds(root, k, model, s, {x: fn(k, x) for x in keys_all}, rows)
    out_json, out_md = os.path.join(root, "a.json"), os.path.join(root, "a.md")
    with analysis_env(os.path.join(root, "absent.sha256")):
        quiet(NS.analyse, root, out_json, out_md)
    doc = json.load(open(out_json, encoding="utf-8"))
    bins = doc["descriptive"]["not_concrete_vs_geometry"]["true_box_share_bins"]

    def bin_of(s):
        if s == 1.0:
            return "1"
        return next(name for lo, hi, name in NS.SHARE_BINS[1:] if lo <= s < hi)
    hand = {name: [] for *_, name in NS.SHARE_BINS}
    for (k, x), s in shares.items():
        hand[bin_of(s)].append((k, x))
    assert sum(len(v) for v in hand.values()) == 750 and len([n for n, v in hand.items() if v]) >= 3, \
        {n: len(v) for n, v in hand.items()}
    for name, sel in hand.items():
        rec = bins[name]
        assert rec["n_crop_levels"] == len(sel) and rec["levels"] == sorted({k for k, _ in sel}), name
        for model, fn in rules.items():
            want = sum(fn(k, x) != "concrete" for k, x in sel) / len(sel) if sel else None
            got = rec["not_concrete_share"][f"registered/{model}"]
            assert (got is None and want is None) or abs(got - want) < 1e-12, (name, model, got, want)
            assert rec["n_crop_levels_per_model"][f"registered/{model}"] == len(sel)
    g = doc["geometry"]["per_level"]
    for k in NS.LEVELS:
        sh = [shares[(k, x)] for x in keys_all]
        assert abs(g[str(k)]["true_box_share"]["mean"] - float(np.mean(sh))) < 1e-12
        assert g[str(k)]["true_box_share"]["min"] == min(sh)
        for cut in (1.0, 0.9, 0.5):
            key = "share_true_box_below_1" if cut == 1.0 else f"share_true_box_below_{cut}"
            assert g[str(k)][key] == float(np.mean([s < cut for s in sh])), (k, cut)
    assert g["0"]["window_iou_with_k0"]["min"] == 1.0 and g["8"]["window_iou_with_k0"]["max"] < 1.0
    assert g["8"]["share_true_box_below_1"] > 0 and g["0"]["share_true_box_below_1"] == 0.0


def test_cross_check_with_final_summary_synthetic():
    keys = synth_keys()
    W = NS.bootstrap_weights(50, NS.B, NS.BOOT_SEED)
    p = pattern(keys, lambda u: "starter_bars" if u < 0.4 else "concrete")
    runs = {s: NS.run_outcomes(NS.column_counts(p, keys), W) for s in NS.HEAD_SEEDS}
    mo = NS.model_outcomes(runs)
    tables = {d: {m: {"_exact": {}} for m in NS.MODELS} for d in NS.DECISIONS}
    tables["registered"]["plain"]["_exact"][1] = mo
    good = {"sets": {"registered_noise": {"models": {"plain": {
        "false_alarm_share_per_seed": {str(s): float(mo["nc"]) for s in NS.HEAD_SEEDS},
        "false_alarm_share_ci95": S.percentile_interval(mo["nc_draws"])}}}}}
    d = tmpdir("cross")
    fs = os.path.join(d, "final_kat1_summary.json")
    levels = {k: None for k in NS.LEVELS}
    with patched(NS, "FINAL_SUMMARY", fs):
        wb(fs, json.dumps(good).encode("utf-8"))
        out, files = NS._cross_checks(levels, tables, keys, synth_reg())
        assert out["final_kat1_summary"]["compared"]["k1/registered/plain"]["max_abs_diff_ci95"] == 0.0
        assert out["k0_equals_registered_zero"] == "not run"
        assert files == [{"path": NS.rel(fs), "sha256": NS.sha256_file(fs)}]
        good["sets"]["registered_noise"]["models"]["plain"]["false_alarm_share_ci95"][0] += 1e-9
        wb(fs, json.dumps(good).encode("utf-8"))
        assert raises(NS.Refused, NS._cross_checks, levels, tables, keys, synth_reg())
    # the registered files compared at k1 are listed with their sha256 (synthetic registered folders)
    sr = synth_reg()
    preds = {it["key"]: ("starter_bars" if i % 7 == 0 else "concrete") for i, it in enumerate(sr["items"])}
    rows = [dict(zip(NS.PRED_COLUMNS, [it["noise"]["crop_id"], "plain", "0", preds[it["key"]],
                                        *probs_of(preds[it["key"]])])) for it in sr["items"]]
    for folder in ("preds", "preds_restricted"):
        os.makedirs(os.path.join(d, folder, "noise"))
        wb(os.path.join(d, folder, "noise", "plain_seed0.csv"), pred_csv(rows))
    levels = {k: None for k in NS.LEVELS}
    levels[1] = {"preds": {dd: {("plain", 0): dict(preds)} for dd in NS.DECISIONS}}
    with patched(NS, "PREDS_DIR", os.path.join(d, "preds")), \
            patched(NS, "PREDS_RESTRICTED_DIR", os.path.join(d, "preds_restricted")), \
            patched(NS, "verify_frozen", lambda path, name: NS.sha256_file(path)), \
            patched(NS, "FINAL_SUMMARY", os.path.join(d, "absent.json")):
        out, files = NS._cross_checks(levels, tables, keys, sr)
        want = sorted(NS.rel(os.path.join(d, f, "noise", "plain_seed0.csv")) for f in ("preds", "preds_restricted"))
        assert out["k1_equals_registered_noise"]["files"] == want and out["final_kat1_summary"].startswith("absent")
        assert files == [{"path": x, "sha256": NS.sha256_file(os.path.join(NS.ROOT, x))} for x in want]
        levels[1]["preds"]["registered"][("plain", 0)][sr["items"][3]["key"]] = "formwork"
        assert raises(NS.Refused, NS._cross_checks, levels, tables, keys, sr)


def main():
    global SKIP_REAL
    SKIP_REAL = "--skip-real" in sys.argv
    os.makedirs(TMP, exist_ok=True)
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    try:
        for fn in tests:
            t0 = time.time()
            fn()
            print("ok  %-45s %.1f s" % (fn.__name__, time.time() - t0))
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
        try:
            os.rmdir(NS.SWEEP)                                   # only if the tests created it and left it empty
        except OSError:
            pass
    print("all %d tests passed" % len(tests))


if __name__ == "__main__":
    main()
