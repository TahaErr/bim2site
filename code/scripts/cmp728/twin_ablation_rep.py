"""twin_ablation_rep.py -- CMP 728: the registered replicate 'v1f_s2' of the ablation twin v1f (protocol D38, Section 20).

NEW file, written 2026-11-28 for the replicate registered in work/out/cmp728/protocol.md Section 20 (D38) before any v1f
result existed. v1f_s2 is v1f (D36) with one change: the 600,000-point draw uses numpy default_rng(20261129) instead of
default_rng(20261128). twin_ablation.py (frozen, D37, sha256 66fda947...) is imported and NOT changed, nor are
twin_clean.py and twin_prep.py (D34); every command refuses to run if one of the three differs from its recorded
sha256. Nobody views an image: frames are copied and hashed by code only; no pixel is decoded here.

How twin_ablation's logic is reused (none of it is re-implemented)
  'prep' and 'verify' run twin_ablation.prep's and twin_ablation.verify's OWN code objects (types.FunctionType over the
  unchanged __code__) with a COPY of twin_ablation's module globals in which exactly these names are rebound:
    V1F_ROOT        -> the replicate root DIR: DIR/data_<fc>/ and the holdout byte copy DIR/holdout_<fc>.txt
    TC              -> twin_clean itself, except subsample_ids, which draws with numpy default_rng(--seed) (same rule:
                       np.sort(rng.choice(sorted surviving ids, 600000, replace=False)))           [prep only]
    SEED            -> --seed (used only in prep.json's method text)                                  [prep only]
    guard_write, write_text, write_bytes
                    -> the same writers, allowed only inside DIR; the v1 (twin/), v2 (twin_v2/) and v1f (twin_v1f/)
                       folders are refused whatever DIR is                                            [prep only]
    check_frozen    -> twin_ablation.check_frozen (twin_clean.py, twin_prep.py against D34) plus twin_ablation.py
                       against D37; prep.json's imported_sha256 therefore lists all three
    __file__        -> this script: prep.json's script / script_sha256 name this script, and verify checks them
  twin_ablation's own namespace is never touched (checked after every call). Every filter, the subsample rule apart
  from its seed, the file formats, the write order, the frame copy, the identity checks against twin_v2, the holdout
  byte copy and every check of 'verify' are therefore twin_ablation's own code. With --seed 20261128 'prep' must
  reproduce twin_v1f/data_<fc>/ byte for byte (cameras.txt, images.txt, points3D.txt, points_source.npz): the
  equivalence proof of D38.
  After that code has written prep.json (last), one key is added and prep.json is written again (still last):
  'replicate' = the seed, the hash of the surviving id set, the hash of the drawn ids, and the overlap of this draw
  with the seed-20261128 draw from the same survivors (by construction the v1f written set when the survivors are
  v1f's). 'verify' runs twin_ablation.verify's code and then checks that block (seed, drawn ids, survivor count,
  root, and seed 20261129 on the registered root).

Roots: 'prep' writes only below work/out/cmp728/twin_v1f_s2 (the registered replicate; --seed must be 20261129 there)
or below the scratch folder work/out/cmp728/dev/twin_v1f_s2_build/ (any seed; e.g. the equivalence check). Any other
root, and every path inside twin/, twin_v2/ or twin_v1f/, is refused.

'compare' (exploratory, writes work/out/cmp728/dev/twin_v1f_s2_build/compare_<fc>.json): the written sets of v1, v2,
v1f and v1f_s2 by original point3D id (v1's ids by twin_prep.make's rule with seed 20261128, checked against v1's
points3D.txt, as twin_ablation.compare does), the expected v1f / v1f_s2 overlap of two independent draws, the
survivor-level fields of the two prep.json (must be equal: same survivors by construction), and the per-view frustum
coverage of v1f, v1f_s2 and v2 over v1 with twin_ablation's definition (twin_ablation.in_frustum_counts: pinhole fx, fy,
cx, cy, z > 0, 0 <= u < 1920, 0 <= v < 1080; the floor's test views of selection.csv and every 10th kept frame).
Cross-check (default on): twin_ablation.compare's own code is run with V1F_ROOT = twin_v1f and with V1F_ROOT = DIR
(output files in the scratch folder) and its per-view counts and overlaps must equal the ones computed here.

CLI
  python -B scripts/cmp728/twin_ablation_rep.py prep --floor 1d|2d --seed N --root DIR
  python -B scripts/cmp728/twin_ablation_rep.py verify --floor 1d|2d --root DIR
  python -B scripts/cmp728/twin_ablation_rep.py compare --floor 1d|2d --root DIR [--out FILE] [--no-crosscheck]
Every self-check raises on violation; 'verify' exits 1 on any problem and writes nothing.
"""
from __future__ import annotations

import argparse
import dis
import hashlib
import itertools
import json
import os
import re
import sys
import time
import types

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # CPU only; nothing here uses a GPU
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import twin_ablation as TA  # noqa: E402  (frozen, D37; imported, never changed)
import twin_clean as TC  # noqa: E402     (frozen, D34)
import twin_prep as TP  # noqa: E402      (unchanged)

ME = os.path.abspath(__file__)
FROZEN_ABLATION_SHA256 = "66fda947bd73b7afc1eac708be8541b7032d4314f1eaceaadf411126a211be52"   # protocol D37
V1F_SEED = TC.SEED                                # 20261128, the v1f draw (twin_prep.make's default)
REPLICATE_SEED = 20261129                         # protocol D38
V1F_S2_ROOT = os.path.join(TC.OUT, "twin_v1f_s2")
SCRATCH = os.path.join(TC.OUT, "dev", "twin_v1f_s2_build")
PROTECTED = (TC.V1_ROOT, TC.V2_ROOT, TA.V1F_ROOT)  # twin/, twin_v2/, twin_v1f/
FLOORS = TC.FLOORS
CLOUDS = ("v1", "v2", "v1f", "v1f_s2")
REBIND_PREP = ("V1F_ROOT", "TC", "SEED", "guard_write", "write_text", "write_bytes", "check_frozen", "__file__")
REBIND_VERIFY = ("V1F_ROOT", "check_frozen", "__file__")
REBIND_COMPARE = ("V1F_ROOT", "SCRATCH", "guard_write", "write_text")
CODE_NOTE = (
    "twin_ablation.prep's own code object (twin_ablation.py unchanged, sha256 %s) run by twin_ablation_rep.py with a "
    "copy of twin_ablation's globals in which only V1F_ROOT (-> the replicate root), TC.subsample_ids and SEED (-> the "
    "seed of the draw), guard_write / write_text / write_bytes (-> writes only inside the replicate root), "
    "check_frozen (-> also twin_ablation.py) and __file__ (-> twin_ablation_rep.py) are rebound; filters, formats, "
    "copies and identity checks are twin_ablation's" % FROZEN_ABLATION_SHA256)
# prep.json fields that depend on the surviving set only (equal for v1f and v1f_s2 by construction)
SURVIVOR_KEYS = ("floor", "design", "source", "v2_data", "n_images_source", "n_images_kept", "n_holdout_requested",
                 "n_holdout_found", "n_points", "camera", "camera_model_source", "pose_check_median_px", "pose_check_n",
                 "residual_note", "residual_limitations", "holdout_file", "status_counts",
                 "failures_independent_among_ge2_distinct_images", "folded_angle_would_change_decision",
                 "filter_effect_by_track_type", "stats_surviving", "selfchecks", "inputs_sha256")
DRAW_COUNTS = ("written_with_a_heldout_element",)   # the only draw-dependent entry of prep.json's 'counts'


# ----------------------------------------------------------------------------------------------------- utilities
def same_path(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def sha_ids(ids):
    """sha256 of a sorted id array as little-endian int64 bytes."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(ids, np.int64), dtype="<i8").tobytes()).hexdigest()


def check_frozen():
    """twin_clean.py and twin_prep.py against D34 (twin_ablation.check_frozen) and twin_ablation.py against D37."""
    got = dict(TA.check_frozen())
    sha = TC.sha256_file(os.path.abspath(TA.__file__))
    if sha != FROZEN_ABLATION_SHA256:
        raise SystemExit("twin_ablation.py differs from its D37 sha256: %s" % sha)
    got["twin_ablation.py"] = sha
    return got


def check_root(root, seed=None):
    """The replicate root: exactly work/out/cmp728/twin_v1f_s2 (seed 20261129 only) or a folder inside the scratch
    folder (any seed). Everything else is refused, the v1, v2 and v1f twin folders first."""
    r = TC.resolve(root)
    for d in PROTECTED:
        if TC.inside(r, d) or TC.inside(d, r):
            raise SystemExit("refusing root %s: it is or contains the twin folder %s" % (r, TC.rel(d)))
    if same_path(r, V1F_S2_ROOT):
        if seed is not None and seed != REPLICATE_SEED:
            raise SystemExit("the registered replicate root %s takes --seed %d only (protocol D38), not %d"
                             % (TC.rel(V1F_S2_ROOT), REPLICATE_SEED, seed))
    elif not TC.inside(r, SCRATCH):
        raise SystemExit("refusing root %s: only %s or a folder inside %s" % (r, TC.rel(V1F_S2_ROOT), TC.rel(SCRATCH)))
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise SystemExit("--seed must be a non-negative integer: %r" % (seed,))
    return r


class Writers:
    """twin_ablation's guard_write / write_text / write_bytes with the replicate root as the default allowed folder."""

    def __init__(self, root):
        self.root = root

    def guard_write(self, path, allowed=None):
        allowed = self.root if allowed is None else allowed
        for d in PROTECTED:
            if TC.inside(path, d):
                raise SystemExit("refusing to write inside the twin folder %s: %s" % (TC.rel(d), path))
        if not (same_path(allowed, V1F_S2_ROOT) or TC.inside(allowed, SCRATCH)):
            raise SystemExit("refusing to write: %s is not a replicate folder" % allowed)
        if not TC.inside(path, allowed):
            raise SystemExit("refusing to write outside %s: %s" % (TC.rel(allowed), path))

    def write_text(self, path, text, allowed=None):
        self.guard_write(path, allowed)
        TC.write_text(path, text)

    def write_bytes(self, path, data, allowed=None):
        self.guard_write(path, allowed)
        TC.write_bytes(path, data)


class SeededTwinClean:
    """twin_clean as the rebound code sees it: every attribute is twin_clean's own, except subsample_ids, which applies
    twin_clean.subsample_ids' rule with the replicate seed and records its input (the surviving ids) and output."""

    def __init__(self, seed):
        self.seed = seed
        self.calls = []

    def __getattr__(self, name):
        return getattr(TC, name)

    def subsample_ids(self, ids, max_points=TC.MAX_POINTS, seed=None):
        if seed is not None:
            raise AssertionError("the replicate draw takes its seed from --seed only")
        out = TC.subsample_ids(ids, max_points, self.seed)
        self.calls.append((np.array(sorted(int(i) for i in ids), np.int64), out))
        return out


def code_globals(code):
    """Global names a code object (and the code objects nested in it) loads."""
    names = set()
    for ins in dis.get_instructions(code):
        if ins.opname in ("LOAD_GLOBAL", "STORE_GLOBAL", "DELETE_GLOBAL", "LOAD_NAME"):
            names.add(ins.argval)
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            names |= code_globals(c)
    return names


def ta_function(fn, **rebind):
    """twin_ablation's function `fn` with its own code object and a COPY of twin_ablation's globals in which exactly
    the names of `rebind` are replaced. Every rebound name must be a global that fn's code loads."""
    if getattr(fn, "__module__", None) != TA.__name__:
        raise AssertionError("not a twin_ablation function: %r" % fn)
    used = code_globals(fn.__code__)
    if not set(rebind) <= used:
        raise AssertionError("%s does not load %s" % (fn.__name__, sorted(set(rebind) - used)))
    g = dict(vars(TA))
    g.update(rebind)
    f = types.FunctionType(fn.__code__, g, fn.__name__, fn.__defaults__, fn.__closure__)
    f.__kwdefaults__ = fn.__kwdefaults__
    if f.__code__ is not fn.__code__:
        raise AssertionError("the code object was not reused")
    return f


def ta_namespace_ids():
    return {k: id(v) for k, v in vars(TA).items()}, id(TC.subsample_ids)


def check_ta_untouched(before):
    if ta_namespace_ids() != before:
        raise AssertionError("twin_ablation's or twin_clean's namespace changed")


# ------------------------------------------------------------------------------------------------------------ prep
def prep(fc, seed, root):
    t0 = time.time()
    check_frozen()
    root = check_root(root, seed)
    tc = SeededTwinClean(seed)
    w = Writers(root)
    before = ta_namespace_ids()
    run = ta_function(TA.prep, V1F_ROOT=root, TC=tc, SEED=seed, guard_write=w.guard_write, write_text=w.write_text,
                      write_bytes=w.write_bytes, check_frozen=check_frozen, __file__=ME)
    info = run(fc)
    check_ta_untouched(before)
    if len(tc.calls) != 1:
        raise AssertionError("the subsample ran %d times" % len(tc.calls))
    surv, drawn = tc.calls[0]
    out = os.path.join(root, "data_%s" % fc)
    pj = os.path.join(out, "prep.json")
    src = TA.load_npz(os.path.join(out, "points_source.npz"))
    if not np.array_equal(src["point3D_id"], drawn):
        raise AssertionError("points_source.npz does not hold the drawn ids")
    if info["counts"]["after_angle_ge_2deg"] != surv.size or info["n_points"] != drawn.size:
        raise AssertionError("the survivor or point count differs from prep.json")
    if TA.read_text(pj) != json.dumps(info, indent=1):           # text mode, universal newlines
        raise AssertionError("prep.json does not hold the returned record")
    d0 = TC.subsample_ids(surv)                          # the seed-20261128 draw (v1f's) from the same survivors
    common = np.intersect1d(drawn, d0)
    info["replicate"] = {
        "registered": "protocol D38 (Section 20): replicate v1f_s2 of the ablation v1f (D36); identical to v1f except "
                      "for the seed of the 600,000-point draw",
        "seed_of_the_600000_point_draw": int(seed), "v1f_seed": int(V1F_SEED), "registered_replicate_seed": REPLICATE_SEED,
        "root": TC.rel(root), "data": TC.rel(out),
        "code": CODE_NOTE, "rebound_globals": list(REBIND_PREP),
        "twin_ablation_sha256": FROZEN_ABLATION_SHA256,
        "survivors": {"n": int(surv.size), "sha256_of_sorted_ids_int64": sha_ids(surv)},
        "drawn": {"n": int(drawn.size), "sha256_of_sorted_ids_int64": sha_ids(drawn)},
        "seed_20261128_draw_from_the_same_survivors": {
            "note": "twin_clean.subsample_ids with its default seed 20261128 over the same surviving ids: v1f's rule, "
                    "so it is v1f's written set whenever the survivors are v1f's",
            "sha256_of_sorted_ids_int64": sha_ids(d0), "n_common_with_this_draw": int(common.size),
            "share_of_this_draw": float(common.size / drawn.size),
            "expected_n_common_if_independent": float(drawn.size * d0.size / surv.size)},
        "equals_the_seed_20261128_draw": bool(np.array_equal(drawn, d0)),
        "note": "comparison_with_v2_written_set.contrast_disclosure and residual_note are twin_ablation's v1f texts "
                "(their 'default_rng(20261128)' names the v1f draw); this folder's draw seed is "
                "seed_of_the_600000_point_draw, also named in method.subsample",
        "timing_s": time.time() - t0}
    w.write_text(pj, json.dumps(info, indent=1))
    print(json.dumps({"replicate": info["replicate"]}, indent=1))
    return info


# ---------------------------------------------------------------------------------------------------------- verify
def replicate_problems(fc, root, d):
    problems = []
    pj = os.path.join(d, "prep.json")
    with open(pj, encoding="utf-8") as f:
        info = json.load(f)
    rb = info.get("replicate")
    if not isinstance(rb, dict):
        return ["prep.json has no 'replicate' block"], None
    seed = rb.get("seed_of_the_600000_point_draw")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        problems.append("the replicate block names no seed: %r" % (seed,))
        seed = None
    m = re.search(r"default_rng\((\d+)\)", str(info.get("method", {}).get("subsample", "")))
    if seed is not None and (not m or int(m.group(1)) != seed):
        problems.append("prep.json's method text names another seed than the replicate block")
    if same_path(root, V1F_S2_ROOT) and seed != REPLICATE_SEED:
        problems.append("the registered replicate root holds a draw with seed %r, not %d" % (seed, REPLICATE_SEED))
    if rb.get("root") != TC.rel(root) or rb.get("data") != TC.rel(d) or info.get("out") != TC.rel(d):
        problems.append("prep.json was written for %r / %r, checked as %r" % (rb.get("data"), info.get("out"), TC.rel(d)))
    if rb.get("twin_ablation_sha256") != FROZEN_ABLATION_SHA256:
        problems.append("the replicate block records twin_ablation.py %r" % rb.get("twin_ablation_sha256"))
    if seed is not None and rb.get("equals_the_seed_20261128_draw") != (seed == V1F_SEED):
        problems.append("equals_the_seed_20261128_draw is %r for seed %d" % (rb.get("equals_the_seed_20261128_draw"), seed))
    surv = rb.get("survivors", {})
    if surv.get("n") != info.get("counts", {}).get("after_angle_ge_2deg"):
        problems.append("the replicate block's survivor count differs from prep.json's counts")
    npz = os.path.join(d, "points_source.npz")
    if os.path.isfile(npz):
        try:
            ids = TA.load_npz(npz)["point3D_id"]
            if sha_ids(ids) != rb.get("drawn", {}).get("sha256_of_sorted_ids_int64") or ids.size != rb.get("drawn", {}).get("n"):
                problems.append("points_source.npz does not hold the drawn ids recorded in the replicate block")
        except Exception as e:                       # noqa: BLE001
            problems.append("points_source.npz unreadable: %r" % (e,))
    else:
        problems.append("points_source.npz is missing")
    return problems, rb


def verify(fc, root, data_dir=None, v2_dir=None, check_v2=True):
    """twin_ablation.verify's own checks on DIR/data_<fc> (against its prep.json and the v2 folder; this script and the
    imported scripts unchanged), then the replicate block. data_dir / v2_dir / check_v2 exist for the synthetic test.
    Writes nothing; SystemExit(1) on any problem."""
    check_frozen()
    root = check_root(root)
    d = TC.resolve(data_dir) if data_dir else os.path.join(root, "data_%s" % fc)
    before = ta_namespace_ids()
    run = ta_function(TA.verify, V1F_ROOT=root, check_frozen=check_frozen, __file__=ME)
    res = run(fc, data_dir, v2_dir, check_v2)         # prints twin_ablation's verify record; SystemExit(1) on problems
    check_ta_untouched(before)
    problems, rb = replicate_problems(fc, root, d)
    out = {"verify_replicate": TC.rel(d), "floor": fc, "ok": not problems, "problems": problems,
           "seed": (rb or {}).get("seed_of_the_600000_point_draw"), "ablation_verify_ok": res["ok"],
           "script_sha256": TC.sha256_file(ME)}
    print(json.dumps(out, indent=1))
    if problems:
        raise SystemExit(1)
    return dict(res, replicate=out)


# --------------------------------------------------------------------------------------------------------- compare
def survivor_identity(a, b):
    """Which survivor-level fields two prep.json records (v1f's and a replicate's) share. The holdout copy's path is
    the only folder-dependent part of identity_with_v2 and is compared by its sha256 instead."""
    same = {k: a.get(k) == b.get(k) for k in SURVIVOR_KEYS}

    def ident(x):
        x = json.loads(json.dumps(x.get("identity_with_v2", {})))
        x.get("holdout", {}).pop("file", None)
        return x
    same["identity_with_v2_except_the_holdout_copy_path"] = ident(a) == ident(b)
    same["holdout_copy.sha256"] = a.get("holdout_copy", {}).get("sha256") == b.get("holdout_copy", {}).get("sha256")
    same["counts_except_draw"] = sorted(a.get("counts", {})) == sorted(b.get("counts", {})) and all(
        a["counts"][k] == b["counts"][k] for k in a.get("counts", {}) if k not in DRAW_COUNTS)
    same["images.sha256_of_name_hash_list"] = a.get("images", {}).get("sha256_of_name_hash_list") == \
        b.get("images", {}).get("sha256_of_name_hash_list")
    for f in TA.COPIED_FROM_V2:
        same["outputs_sha256." + f] = a.get("outputs_sha256", {}).get(f) == b.get("outputs_sha256", {}).get(f)
    return same


def compare(fc, root, out_json=None, crosscheck=True):
    """Exploratory: written-set overlaps of v1, v2, v1f and v1f_s2, survivor identity of v1f and v1f_s2, and the
    per-view frustum coverage over v1 with twin_ablation.compare's definition."""
    t0 = time.time()
    check_frozen()
    root = check_root(root)
    w = Writers(SCRATCH)
    out_json = TC.resolve(out_json) if out_json else os.path.join(SCRATCH, "compare_%s.json" % fc)
    w.guard_write(out_json)
    rec = TP.load(fc)
    cam = next(iter(rec.cameras.values()))
    fx, fy, cx, cy = [float(v) for v in list(cam.params)[:4]]
    if (int(cam.width), int(cam.height)) != TA.FRUSTUM_WH:
        raise AssertionError("the camera is not 1920x1080")
    by_name = {im.name: im for im in rec.images.values()}
    roots = {"v1": TC.V1_ROOT, "v2": TC.V2_ROOT, "v1f": TA.V1F_ROOT, "v1f_s2": root}
    data = {k: os.path.join(r, "data_%s" % fc) for k, r in roots.items()}
    paths = {k: os.path.join(d, "sparse", "0", "points3D.txt") for k, d in data.items()}
    pts = {k: TA.read_points3d(p) for k, p in paths.items()}
    # original ids: v1 by twin_prep.make's rule (seed 20261128, checked against v1's text), the others from their npz
    all_pids = np.array(sorted(rec.points3D.keys()), np.int64)
    v1_ids = TC.subsample_ids(all_pids)
    if v1_ids.size != pts["v1"].shape[0]:
        raise AssertionError("v1 holds %d points, the rule gives %d" % (pts["v1"].shape[0], v1_ids.size))
    v1_xyz = np.array([rec.points3D[int(i)].xyz for i in v1_ids], np.float64)
    v1_txt = TC.points3d_text(v1_xyz, np.zeros((v1_ids.size, 3), np.uint8), np.zeros(v1_ids.size))
    got = [" ".join(l.split()[1:4]) for l in TA.read_text(paths["v1"]).splitlines()[1:]]
    want = [" ".join(l.split()[1:4]) for l in v1_txt.splitlines()[1:]]
    if got != want:
        raise AssertionError("v1's points3D.txt positions do not match twin_prep.make's rule on the model")
    src = {k: TA.load_npz(os.path.join(data[k], "points_source.npz")) for k in ("v2", "v1f", "v1f_s2")}
    ids = {"v1": v1_ids}
    for k in ("v2", "v1f", "v1f_s2"):
        ids[k] = src[k]["point3D_id"]
        if ids[k].size != pts[k].shape[0]:
            raise AssertionError("%s: points_source.npz and points3D.txt differ in size" % k)
    pj = {}
    for k in ("v1f", "v1f_s2"):
        with open(os.path.join(data[k], "prep.json"), encoding="utf-8") as f:
            pj[k] = json.load(f)
    # 1. same survivors: every survivor-level field of the two prep.json is equal
    a, b = pj["v1f"], pj["v1f_s2"]
    same = survivor_identity(a, b)
    rb = b.get("replicate", {})
    v1f_d0 = rb.get("seed_20261128_draw_from_the_same_survivors", {}).get("sha256_of_sorted_ids_int64")
    same["seed_20261128_draw_of_the_replicate_survivors_is_the_v1f_written_set"] = v1f_d0 == sha_ids(ids["v1f"])
    if not all(same.values()):
        raise AssertionError("v1f and v1f_s2 differ in survivor-level fields: %s" % sorted(k for k, v in same.items() if not v))
    n_surv = int(b["counts"]["after_angle_ge_2deg"])
    # 2. overlap by original point3D id
    pairs = {"%s_and_%s" % (p, q): int(np.intersect1d(ids[p], ids[q]).size) for p, q in itertools.combinations(CLOUDS, 2)}
    all4 = ids["v1"]
    for k in CLOUDS[1:]:
        all4 = np.intersect1d(all4, ids[k])
    c, i1, i2 = np.intersect1d(ids["v1f"], ids["v1f_s2"], return_indices=True)
    c1, j1, j2 = np.intersect1d(ids["v1"], ids["v1f_s2"], return_indices=True)
    overlap = {
        "n": {k: int(v.size) for k, v in ids.items()}, "pairs": pairs, "all_four": int(all4.size),
        "v1f_s2_only": int(np.setdiff1d(ids["v1f_s2"], np.union1d(np.union1d(ids["v1"], ids["v2"]), ids["v1f"])).size),
        "v1f_and_v1f_s2": {
            "n_survivors_both": n_surv, "n_common": int(c.size), "share_of_v1f_s2": float(c.size / ids["v1f_s2"].size),
            "expected_n_common_if_the_draws_are_independent": float(ids["v1f"].size * ids["v1f_s2"].size / n_surv),
            "common_same_xyz_rgb_error_text": bool(np.array_equal(pts["v1f"][i1, 1:8], pts["v1f_s2"][i2, 1:8]))},
        "v1_v1f_s2_common_same_xyz_rgb_text": bool(np.array_equal(pts["v1"][j1, 1:7], pts["v1f_s2"][j2, 1:7])),
        "share_written_with_a_heldout_element": {k: float(src[k]["had_heldout_element"].mean()) for k in ("v1f", "v1f_s2")},
        "share_v2_written_with_a_lost_heldout_element": float(src["v2"]["lost_heldout_element"].mean()),
        "comparison_with_v2_written_set": {
            k: {kk: pj[k]["comparison_with_v2_written_set"][kk]
                for kk in ("n_common", "n_v2_written_passing_the_v1f_filters", "n_v2_written_passing_the_v1f_filters_not_drawn",
                           "expected_n_common_if_the_v1f_draw_were_independent_of_v2")} for k in ("v1f", "v1f_s2")}}
    # 3. frustum coverage per view (twin_ablation.compare's definition)
    sel = sorted(TC.read_selection()[fc])
    kept = TA.images_txt_names(TA.read_text(os.path.join(data["v1f_s2"], "sparse", "0", "images.txt")))
    if kept != TA.images_txt_names(TA.read_text(os.path.join(data["v1f"], "sparse", "0", "images.txt"))):
        raise AssertionError("v1f and v1f_s2 list different kept frames")
    views = {"test_views": sel, "every_10th_kept_frame": kept[::10]}
    cov = {}
    for vk, vnames in views.items():
        rows = []
        for name in vnames:
            R, t = TP.cam_from_world(by_name[name])
            rows.append({k: TA.in_frustum_counts(pts[k][:, 1:4], R, t, fx, fy, cx, cy) for k in CLOUDS})
        n = {k: np.array([r[k] for r in rows], np.float64) for k in CLOUDS}
        ent = {"n_views": len(rows), "n_views_without_v1_points": int((n["v1"] == 0).sum()),
               "v1_points_in_frustum": TC.summ(n["v1"])}
        with np.errstate(divide="ignore", invalid="ignore"):
            for k in ("v1f", "v1f_s2", "v2"):
                ent["%s_over_v1" % k] = TC.summ(np.where(n["v1"] > 0, n[k] / n["v1"], np.nan))
                ent["%s_points_in_frustum" % k] = TC.summ(n[k])
            ent["v1f_s2_over_v1f"] = TC.summ(np.where(n["v1f"] > 0, n["v1f_s2"] / n["v1f"], np.nan))
            d = np.where(n["v1"] > 0, (n["v1f_s2"] - n["v1f"]) / n["v1"], np.nan)
            ent["abs_v1f_s2_minus_v1f_over_v1"] = TC.summ(np.abs(d))
        ent["per_view"] = [dict(r, frame=nm) for r, nm in zip(rows, vnames)]
        cov[vk] = ent
    # 4. cross-check with twin_ablation.compare's own code (V1F_ROOT = twin_v1f, then = the replicate root)
    cross = {}
    if crosscheck:
        for label, r in (("v1f", TA.V1F_ROOT), ("v1f_s2", root)):
            o = os.path.join(SCRATCH, "ablation_compare_%s_%s.json" % (label, fc))
            before = ta_namespace_ids()
            run = ta_function(TA.compare, V1F_ROOT=r, SCRATCH=SCRATCH, guard_write=w.guard_write, write_text=w.write_text)
            res, _ = TA.quiet(run, fc, o)
            check_ta_untouched(before)
            ok = True
            for vk in views:
                pa, pb = res["coverage"][vk]["per_view"], cov[vk]["per_view"]
                ok &= len(pa) == len(pb) and all(x["frame"] == y["frame"] and x["v1"] == y["v1"] and x["v2"] == y["v2"]
                                                  and x["v1f"] == y[label] for x, y in zip(pa, pb))
            ov = res["overlap_by_original_point3D_id"]
            ok &= (ov["v1_and_v2"] == pairs["v1_and_v2"] and ov["v1_and_v1f"] == pairs["v1_and_%s" % label]
                   and ov["v2_and_v1f"] == pairs["v2_and_%s" % label] and ov["n"]["v1f"] == ids[label].size)
            if not ok:
                raise AssertionError("twin_ablation.compare's code gives other numbers for %s" % label)
            cross[label] = {"file": TC.rel(o), "per_view_counts_and_overlaps_equal": True,
                            "medians_over_v1": {vk: res["coverage"][vk]["v1f_over_v1"]["median"] for vk in views}}
    info = {"floor": fc, "note": "EXPLORATORY (D38 reporting aid); numbers only, no image viewed",
            "definition": "share of a cloud's points inside a view's frustum over v1's: twin_ablation.in_frustum_counts "
                          "(pinhole fx, fy, cx, cy of the model camera, z > 0, 0 <= u < 1920, 0 <= v < 1080); test views "
                          "= the floor's frames in selection.csv; every 10th kept frame = images.txt[::10]",
            "clouds": {k: TC.rel(p) for k, p in paths.items()},
            "clouds_sha256": {k: TC.sha256_file(p) for k, p in paths.items()},
            "survivors_identical_v1f_v1f_s2": dict(same, n_survivors=n_surv),
            "seeds": {"v1f": V1F_SEED, "v1f_s2": rb.get("seed_of_the_600000_point_draw")},
            "overlap_by_original_point3D_id": overlap, "coverage": cov,
            "crosscheck_twin_ablation_compare": cross or "not run (--no-crosscheck)",
            "script_sha256": TC.sha256_file(ME), "imported_sha256": check_frozen(), "timing_s": time.time() - t0}
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    w.write_text(out_json, json.dumps(info, indent=1))
    brief = {vk: {k: (ent["%s_over_v1" % k] or {}).get("median") for k in ("v1f", "v1f_s2", "v2")}
             for vk, ent in cov.items()}
    print(json.dumps({"floor": fc, "overlap": {k: overlap[k] for k in ("n", "pairs", "all_four", "v1f_and_v1f_s2")},
                      "median_coverage_over_v1": brief, "out": TC.rel(out_json), "timing_s": info["timing_s"]}, indent=1))
    return info


# ------------------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description="CMP 728 replicate v1f_s2 of the ablation twin v1f, protocol D38")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep", help="DIR/data_<fc>/ exactly as twin_ablation.py prep writes twin_v1f/data_<fc>/, with "
                                    "the 600,000-point draw seeded by --seed")
    p.add_argument("--floor", choices=FLOORS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--root", required=True, help="work/out/cmp728/twin_v1f_s2 (seed 20261129) or a folder inside "
                                                 "work/out/cmp728/dev/twin_v1f_s2_build")
    v = sub.add_parser("verify", help="twin_ablation.py verify's checks on DIR/data_<fc>, then the replicate block "
                                      "(exit 1 on any problem)")
    v.add_argument("--floor", choices=FLOORS, required=True)
    v.add_argument("--root", required=True)
    c = sub.add_parser("compare", help="overlap and frustum coverage of v1, v2, v1f, v1f_s2 (exploratory)")
    c.add_argument("--floor", choices=FLOORS, required=True)
    c.add_argument("--root", required=True)
    c.add_argument("--out", help="output JSON (default work/out/cmp728/dev/twin_v1f_s2_build/compare_<fc>.json)")
    c.add_argument("--no-crosscheck", action="store_true", help="skip the rerun of twin_ablation.compare's code")
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        prep(a.floor, a.seed, a.root)
    elif a.cmd == "verify":
        verify(a.floor, a.root)
    else:
        compare(a.floor, a.root, a.out, crosscheck=not a.no_crosscheck)


if __name__ == "__main__":
    main()
