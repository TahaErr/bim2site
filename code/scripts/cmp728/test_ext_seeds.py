"""test_ext_seeds.py -- tests of scripts/cmp728/ext_seeds.py (study E3, protocol D56) on synthetic data only.

Run:  PYTHONIOENCODING=utf-8 python -B scripts/cmp728/test_ext_seeds.py [--keep]
Exits 0 when every test passes, 1 otherwise. Plain asserts.

What is real: the frozen code (train_head.py, score.py, site_geom.py, croprule.py), the step-1 code freeze record
(copied into the synthetic tree so that the code check runs unchanged) and the sheet_k13 column list (read by
score.py). Everything else is synthetic: a miniature registered tree (simulator features and manifests, real
features and a crops manifest of two floors and two variants, tours, user-style labels, freeze records and a
final_kat1_summary.json computed here independently) in a temporary folder outside the project, removed at the end
unless --keep. The 'registered' seeds 0-2 of the synthetic tree are trained and predicted by train_head.py itself.
No image is opened, nothing real is trained, predicted or analysed, and no test writes into the project: the CLI
guard test runs the real CLI with a wrong --confirm-sha256 (and with refused hidden flags) and checks that it refuses
before writing anything; it compares only this study's own outputs (the ext_seeds/ folder, its stamps file and its
two analysis files) before and after, never the shared logs/ folder that other studies write to.
CPU only: CUDA_VISIBLE_DEVICES=-1 is set before torch is imported (protocol rule 7). The CLI calls on synthetic trees
set EXT_SEEDS_SYNTHETIC_TEST=1 in their own environment only (ext_seeds.py accepts non-default hidden flags only
then); some calls leave it out on purpose, to check the refusal.

Covered: out-root redirection (nothing lands in the registered models/, preds/ or preds_sim/; the new models are
train_head's own), the Kat_1 filter (rows of the other floor are never parsed: unparseable and plausible-but-different
Kat_2 rows change nothing), the pair-share rule (strict, ties not lower, the exact 9/10 boundary), the freeze and
write-once guards, the --ext-root overlap check (the registered root, a folder above it, a registered folder, any
place in the registered tree other than ext_seeds/: refused by the CLI, run_all and every step before anything is
written), the hidden-flag gate, the refusal of an analyse before check-determinism (nothing written), the
determinism check as a reported fact (a deliberately altered registered file is reported, not fatal), the
cross-check against final_kat1_summary.json, the markdown tables (no protocol or rule codes in their text), and
run-all through the CLI (guard, preflight refusal, stamps, every step in its own process).
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU-only test (rule 7); set before torch is imported below

import contextlib
import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ext_seeds as E  # noqa: E402
import score as S  # noqa: E402
import train_head as T  # noqa: E402
import torch  # noqa: E402

REAL_STEP1 = os.path.join(E.REG_DEFAULT, "freeze", "step1_code.sha256")
QUIET = lambda *a, **k: None  # noqa: E731
KEYS = ("S9001", "S9002", "S9003", "S9004")      # four columns per floor (sheet_k13 floor-column keys)
UNREACHABLE = "S9005"                            # listed by the tours, never captured, no crop (like C101)
TOURS = ("0", "1", "2")
FLOORS = (("Kat_1", "1d"), ("Kat_2", "2d"))
N_TRAIN_PER, N_VAL_PER, DIM = 20, 10, 768
KEEP = "--keep" in sys.argv
BASE = tempfile.mkdtemp(prefix="test_ext_seeds_")


# ------------------------------------------------------------------------------------------------ helpers
def sha_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def tree_hashes(top: str) -> dict:
    out = {}
    for dirpath, _, files in os.walk(top):
        for fn in files:
            p = os.path.join(dirpath, fn)
            out[os.path.relpath(p, top)] = sha_file(p)
    return out


def write_csv(path: str, header, rows) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def fake_meta(set_name: str) -> dict:
    """A features.py-shaped meta with the keys train_head.extractor_of reads (fixed fake hashes)."""
    return {"set": set_name, "dim": DIM, "precision": "fp32",
            "sha256": {"script": "5" * 64, "checkpoint": "c" * 64, "hub:hubconf.py": "a" * 64},
            "preprocess": {"version": "p2", "resize_wh": [392, 518], "filter": "PIL BICUBIC",
                           "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            "feature": "concat(x_norm_clstoken, mean(x_norm_patchtokens))"}


def write_npz(path: str, ids, X, shas, meta: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        np.savez(f, ids=np.array(ids), feats=np.asarray(X, np.float32), sha256=np.array(shas, dtype="<U64"),
                 meta=np.array(json.dumps(meta, sort_keys=True)))


def kat2_ids_in(text: str) -> bool:
    """Whether a Kat_2 crop id or floor-column id of the synthetic tree occurs in a text."""
    return any(s in text for s in ("noise_2d_", "zero_2d_", "2d_S90"))


def expect_exit(fn, *a, contains: str = "", **k) -> str:
    try:
        fn(*a, **k)
    except SystemExit as e:
        msg = str(e.code)
        assert contains in msg, f"SystemExit without {contains!r}: {msg}"
        return msg
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not refuse")


def own_outputs_state(paths: E.Paths) -> dict:
    """(exists, sha256 if a file) of this study's own outputs: the ext_seeds/ folder, its stamps and analysis files."""
    return {p: (os.path.exists(p), sha_file(p) if os.path.isfile(p) else None)
            for p in (paths.ext, paths.stamps, paths.analysis_json, paths.analysis_md)}


def kat1_ids(reg: str, variant: str) -> dict:
    """{crop_id: column_id} of the Kat_1 crops of a variant in a synthetic crops manifest."""
    with open(os.path.join(reg, "real", "crops_manifest.csv"), newline="", encoding="utf-8") as f:
        return {r["crop_id"]: r["column_id"] for r in csv.DictReader(f)
                if r["variant"] == variant and r["floor"] == "Kat_1"}


def kat1_share(path: str, ids: dict) -> Fraction:
    """Independent reading: the not-concrete share over the Kat_1 rows of a clean prediction CSV."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["crop_id"] in ids]
    assert len(rows) == len(ids)
    return Fraction(sum(1 for r in rows if r["pred"] != "concrete"), len(rows))


def independent_summary(reg: str, ext_root: str | None = None) -> dict:
    """final_kat1_summary.json's registered-seed fields, computed here without ext_seeds.py (clean files only)."""
    sets = {}
    for v in E.VARIANTS:
        ids = kat1_ids(reg, v)
        cols = sorted(set(ids.values()))
        tot = np.array([sum(1 for c in ids.values() if c == k) for k in cols], dtype=float)
        W = np.array([np.bincount(d, minlength=len(cols)) for d in S.bootstrap_column_draws(len(cols), E.B,
                                                                                             E.BOOT_SEED)], float)
        models = {}
        for arm in E.ARMS:
            shares, r_draws = {}, []
            for s in E.REG_SEEDS:
                path = os.path.join(reg, "preds", v, f"{arm}_seed{s}.csv")
                with open(path, newline="", encoding="utf-8") as f:
                    rows = {r["crop_id"]: r["pred"] for r in csv.DictReader(f) if r["crop_id"] in ids}
                conc = np.array([sum(1 for cid, c in ids.items() if c == k and rows[cid] == "concrete")
                                 for k in cols], dtype=float)
                shares[str(s)] = 1 - Fraction(int(conc.sum()), int(tot.sum()))
                r_draws.append((W @ conc) / (W @ tot))
            nc = 1.0 - np.mean(r_draws, axis=0)
            models[arm] = {"false_alarm_share": float(sum(shares.values(), Fraction(0)) / 3),
                           "false_alarm_share_ci95": [float(x) for x in np.percentile(nc, [2.5, 97.5])],
                           "false_alarm_share_per_seed": {k: float(x) for k, x in shares.items()}}
        sets[f"registered_{v}"] = {"models": models}
    return {"what": "synthetic stand-in for analysis/final_kat1_summary.json (test only)", "sets": sets}


def freeze_line(reg: str, relpath: str) -> str:
    return f"{sha_file(os.path.join(reg, *relpath.split('/')))} *{E.REG_PREFIX}{relpath}\n"


def write_freeze(reg: str) -> None:
    fz = os.path.join(reg, "freeze")
    os.makedirs(fz, exist_ok=True)
    shutil.copyfile(REAL_STEP1, os.path.join(fz, "step1_code.sha256"))      # real code, real record (read-only)
    groups = {
        "step2_sim.sha256": ["sim/poses.csv"] + [f"sim/{a}/manifest.csv" for a in E.ARMS],
        "step2b_features.sha256": [f"features/sim_{a}.npz" for a in E.ARMS] + [f"features/real_{v}.npz"
                                                                              for v in E.VARIANTS],
        "step3_models.sha256": [f"models/{a}_seed{s}.{x}" for a in E.ARMS for s in E.REG_SEEDS for x in ("pt", "json")]
        + ["models/sim_summary.json"],
        "step4_real.sha256": ["real/crops_manifest.csv"],
        "step5_preds.sha256": [f"preds/{v}/{a}_seed{s}.csv" for v in E.VARIANTS for a in E.ARMS for s in E.REG_SEEDS]
        + [f"preds/{v}/index.json" for v in E.VARIANTS] + ["preds_sim/matrix.json"],
        "user_labels_kat1.sha256": ["labels/user_kat1/user_labels_pass1.json"]}
    for name, files in groups.items():
        with open(os.path.join(fz, name), "w", encoding="utf-8") as f:
            f.write(f"# synthetic {name} (test_ext_seeds.py)\n" + "".join(freeze_line(reg, p) for p in files))


def rewrite_lines(path: str, fn) -> None:
    """Apply fn(line_without_newline) -> new line to every data line of a CSV (header kept)."""
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")
    out = [lines[0]] + [fn(x) if x else x for x in lines[1:]]
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(out))


def build_tree(name: str, alter: bool) -> tuple[E.Paths, dict]:
    """A synthetic registered tree; returns its Paths and the expected Kat_1 shares of the registered seeds.

    alter=True then changes the registered files before their freeze records are written, as a test of the reader:
    plain seed 0 (noise) gets one Kat_1 probability nudged (same argmax), plain seed 1 (noise) gets unparseable Kat_2
    rows, plain seed 2 (noise) gets plausible Kat_2 rows that all say starter_bars."""
    reg = os.path.join(BASE, name, "reg")
    rng = np.random.default_rng(20261129)
    means = np.random.default_rng(123).normal(0, 1, (3, DIM)).astype(np.float32) * 0.15
    ids, y, split = [], [], []
    for sp, n_per in (("train", N_TRAIN_PER), ("val", N_VAL_PER)):
        for c in range(3):
            for _ in range(n_per):
                ids.append(f"p{len(ids):05d}")
                y.append(c)
                split.append(sp)
    y = np.array(y)
    write_csv(os.path.join(reg, "sim", "poses.csv"), ["sample_id", "split"], zip(ids, split))
    for k, arm in enumerate(E.ARMS):
        X = means[y] + np.random.default_rng(100 + k).normal(0, 1, (len(ids), DIM)).astype(np.float32)
        shas = [hashlib.sha256(f"{arm}/{i}".encode()).hexdigest() for i in ids]
        write_npz(os.path.join(reg, "features", f"sim_{arm}.npz"), ids, X, shas, fake_meta(f"sim_{arm}"))
        write_csv(os.path.join(reg, "sim", arm, "manifest.csv"), ["sample_id", "split", "label", "sha256"],
                  [(i, sp, T.CLASSES[c], h) for i, sp, c, h in zip(ids, split, y, shas)])
    rows = []
    for v in E.VARIANTS:
        vids, vsha = [], []
        for t in TOURS:
            for floor, code in FLOORS:                  # floors interleaved: Kat_2 rows sit between Kat_1 rows
                for key in KEYS:
                    cid = f"{v}_{code}_{key}_tour{t}"
                    h = hashlib.sha256(cid.encode()).hexdigest()
                    vids.append(cid)
                    vsha.append(h)
                    rows.append([cid, v, floor, t, f"{code}_{key}", f"{code}_{key}_t0", "f.jpg", "work/frames/x.jpg",
                                 0.0, 0.0, 0.0, 0, 0, 576, 768, f"work/out/cmp728/real/crops/{v}/{cid}.jpg", h])
        mix = rng.integers(0, 2, len(vids))
        X = (0.6 * means[2] + 0.4 * means[mix] + rng.normal(0, 1, (len(vids), DIM))).astype(np.float32)
        perm = rng.permutation(len(vids))
        write_npz(os.path.join(reg, "features", f"real_{v}.npz"), np.array(vids)[perm], X[perm],
                  np.array(vsha)[perm], fake_meta(f"real_{v}"))
    write_csv(os.path.join(reg, "real", "crops_manifest.csv"), list(S.MANIFEST_FIELDS), rows)
    items = [{"floor": floor, "tour": t, "column_id": f"{code}_{key}", "status": "captured"}
             for floor, code in FLOORS for t in TOURS for key in KEYS]
    items += [{"floor": floor, "tour": t, "column_id": f"{code}_{UNREACHABLE}", "status": "unreachable"}
              for floor, code in FLOORS for t in TOURS]
    write_json(os.path.join(reg, "real", "tours_score.json"), {"items": items, "source": "synthetic"})
    write_json(os.path.join(reg, "labels", "user_kat1", "user_labels_pass1.json"),
               {"labeler": "user", "pass": 1, "complete": True,
                "items": [{"floor": "Kat_1", "column_id": f"1d_{k}", "label": "concrete",
                           "time": "2026-11-28T20:26:42.314Z"} for k in KEYS]})
    for arm in E.ARMS:                                  # the synthetic 'registered' heads, by train_head itself
        for seed in E.REG_SEEDS:
            T.train(arm, seed, out_root=reg, log=QUIET)
    torch.set_num_threads(E.DEFAULT_THREADS)            # predict as a fresh process would (train() set one thread)
    T.predict_all(out_root=reg, log=QUIET)
    expected = {}
    for v in E.VARIANTS:
        ids1 = kat1_ids(reg, v)
        for arm in E.ARMS:
            for s in E.REG_SEEDS:
                expected[(v, arm, s)] = kat1_share(os.path.join(reg, "preds", v, f"{arm}_seed{s}.csv"), ids1)
    write_json(os.path.join(reg, "analysis", "final_kat1_summary.json"), independent_summary(reg))
    if alter:
        p0 = os.path.join(reg, "preds", "noise", "plain_seed0.csv")
        done = []

        def nudge(line):
            f = line.split(",")
            if done or "_1d_" not in f[0]:
                return line
            p = [float(x) for x in f[4:]]
            j = int(np.argmax(p))
            p[j] = p[j] * (1 + 1e-6) if p[j] < 0.5 else p[j] * (1 - 1e-7)
            assert int(np.argmax(p)) == j
            done.append(f[0])
            return ",".join(f[:4] + [format(x, ".9g") for x in p])
        rewrite_lines(p0, nudge)
        assert done
        rewrite_lines(os.path.join(reg, "preds", "noise", "plain_seed1.csv"),
                      lambda x: x if "_2d_" not in x.split(",")[0] else x.split(",")[0] + ',BOOM,"unterminated,xx')
        rewrite_lines(os.path.join(reg, "preds", "noise", "plain_seed2.csv"),
                      lambda x: x if "_2d_" not in x.split(",")[0] else
                      ",".join(x.split(",")[:3] + ["starter_bars", "0.9", "0.05", "0.05"]))
        for s in E.REG_SEEDS:                           # the Kat_1 rows, and so the shares, are unchanged
            assert kat1_share_lines(os.path.join(reg, "preds", "noise", f"plain_seed{s}.csv"),
                                    kat1_ids(reg, "noise")) == expected[("noise", "plain", s)]
    write_freeze(reg)
    return E.make_paths(reg, None, sha_file(os.path.join(reg, "real", "tours_score.json"))), expected


def kat1_share_lines(path: str, ids: dict) -> Fraction:
    """Like kat1_share, but reads line by line (works on files whose other-floor rows are unparseable)."""
    with open(path, encoding="utf-8") as f:
        next(f)
        preds = [line.split(",")[3] for line in f if line.split(",", 1)[0] in ids]
    assert len(preds) == len(ids)
    return Fraction(sum(1 for p in preds if p != "concrete"), len(preds))


# ------------------------------------------------------------------------------------------------ unit tests
def test_pair_share_rule():
    F = Fraction
    pc = E.pair_counts([F(0), F(1, 10)], [F(1, 10), F(2, 10)])
    assert (pc["n_pairs"], pc["n_lower"], pc["n_tie"], pc["n_higher"]) == (4, 3, 1, 0), pc
    assert pc["share_exact"] == "3/4"
    # exactly 90 of 100 pairs lower: holds (>= 9/10, exact)
    pc = E.pair_counts([F(0)] * 9 + [F(5)], [F(1)] * 10)
    assert (pc["n_lower"], pc["n_tie"], pc["n_higher"]) == (90, 0, 10) and pc["share_exact"] == "9/10"
    assert E.rule_verdict(pc["share_exact"]) == "holds"
    # 89 lower: does not hold
    pc = E.pair_counts([F(0)] * 9 + [F(5)], [F(1)] * 9 + [F(0)])
    assert pc["n_lower"] == 81 and E.rule_verdict(pc["share_exact"]) == "does not hold", pc
    assert E.rule_verdict("89/100") == "does not hold" and E.rule_verdict("1/1") == "holds"
    # ties are not lower: 80 lower + 10 ties -> 0.8, does not hold
    pc = E.pair_counts([F(0)] * 8 + [F(1), F(5)], [F(1)] * 10)
    assert (pc["n_lower"], pc["n_tie"], pc["n_higher"]) == (80, 10, 10) and E.rule_verdict(pc["share_exact"]) == \
        "does not hold"
    # all equal: no pair lower in either direction
    pc = E.pair_counts([F(1, 3)] * 10, [F(1, 3)] * 10)
    assert pc["n_tie"] == 100 and pc["share"] == 0.0
    # the order of the arguments is the direction
    a, c = [F(k, 150) for k in range(10)], [F(k + 5, 150) for k in range(10)]
    assert E.pair_counts(a, c)["n_lower"] + E.pair_counts(c, a)["n_lower"] + E.pair_counts(a, c)["n_tie"] == 100
    try:
        E.pair_counts([], [F(1)])
    except ValueError:
        pass
    else:
        raise AssertionError("empty lists accepted")
    # helpers
    assert E.median_exact([F(1), F(3), F(2), F(4)]) == F(5, 2) and E.median_exact([F(1), F(9), F(2)]) == F(2)
    assert E.ranks([3, 1, 3, 2]) == [3.5, 1.0, 3.5, 2.0]
    assert abs(E.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(E.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12 and E.spearman([1, 1, 1], [1, 2, 3]) is None
    sp = E.spread([F(1, 10), F(3, 10), F(2, 10)], (0, 1, 2))
    assert sp["median_exact"] == "1/5" and sp["range_exact"] == "1/5" and sp["seeds_at_max"] == [1]
    # the registered rule directions
    assert E.RULES == {"E3-a": ("appearance", "clutter"), "E3-b": ("clutter", "plain")}
    assert E.E3B_LITERAL == ("plain", "clutter") and E.RULE_MIN == F(9, 10)
    assert set(E.RULE_ROLES_MD) == set(E.RULES) | {"E3-b_literal_reading"}
    assert not any(re.search(r"\bD\d+|\bE\d-|_literal_", x) for x in E.RULE_ROLES_MD.values())
    print("    strict pair shares, ties not lower, exact 9/10 boundary, directions as declared")


def test_kat1_reader_never_parses_other_rows():
    d = os.path.join(BASE, "reader")
    os.makedirs(d, exist_ok=True)
    keep = {"noise_1d_S9001_tour0", "noise_1d_S9002_tour0"}
    variant = keep | {"noise_2d_S9001_tour0", "noise_2d_S9002_tour0"}
    head = ",".join(T.PRED_COLUMNS)
    good1 = "noise_1d_S9001_tour0,plain,3,concrete,0.1,0.2,0.7"
    good2 = "noise_1d_S9002_tour0,plain,3,starter_bars,0.8,0.1,0.1"
    garbage = ['noise_2d_S9001_tour0,BOOM,"unterminated,xx', "noise_2d_S9002_tour0"]

    def write(lines, name="p.csv"):
        p = os.path.join(d, name)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write("\n".join(lines) + "\n")
        return p
    out = E.read_kat1_predictions(write([head, garbage[0], good1, garbage[1], good2]), keep, variant, "plain", 3)
    assert set(out) == keep and out["noise_1d_S9001_tour0"] == ("concrete", (0.1, 0.2, 0.7))
    assert out["noise_1d_S9002_tour0"][0] == "starter_bars"
    # refusals: a row of no crop of the variant, a missing / repeated Kat_1 row, wrong model or seed, pred not the
    # argmax, unparseable Kat_1 probabilities, another header
    expect_exit(E.read_kat1_predictions, write([head, good1, good2, "zero_1d_S9001_tour0,plain,3,concrete,0,0,1"]),
                keep, variant, "plain", 3, contains="no crop of this variant")
    expect_exit(E.read_kat1_predictions, write([head, good1]), keep, variant, "plain", 3, contains="lacks 1")
    expect_exit(E.read_kat1_predictions, write([head, good1, good1, good2]), keep, variant, "plain", 3,
                contains="twice")
    expect_exit(E.read_kat1_predictions, write([head, good1, good2]), keep, variant, "clutter", 3,
                contains="not a clutter seed 3 row")
    expect_exit(E.read_kat1_predictions, write([head, good1, good2]), keep, variant, "plain", 4, contains="seed 4")
    expect_exit(E.read_kat1_predictions, write([head, good1.replace("concrete", "formwork"), good2]), keep, variant,
                "plain", 3, contains="argmax")
    expect_exit(E.read_kat1_predictions, write([head, good1.replace("0.7", "x"), good2]), keep, variant, "plain", 3,
                contains="do not parse")
    expect_exit(E.read_kat1_predictions, write(["crop_id,pred", good1, good2]), keep, variant, "plain", 3,
                contains="header")
    print("    other-floor rows skipped unparsed (garbage included); Kat_1 rows checked strictly")


def test_write_once_and_sha_lists():
    d = os.path.join(BASE, "once")
    p = os.path.join(d, "a.bin")
    assert E.write_once(p, b"x") == "written" and E.write_once(p, b"x") == "kept"
    expect_exit(E.write_once, p, b"y", contains="write-once")
    with open(p, "rb") as f:
        assert f.read() == b"x"
    q = os.path.join(d, "b.bin")
    E.write_once(q, b"z")
    lst = os.path.join(d, "list.sha256")
    e1 = E.write_sha_list(lst, "test list", [p, q])
    with open(lst, "rb") as f:
        first = f.read()
    assert E.write_sha_list(lst, "another header", [p, q]) == e1
    with open(lst, "rb") as f:
        assert f.read() == first, "an identical list was rewritten"
    assert set(E.verify_sha_list(lst, [q, p]).values()) == {sha_file(p), sha_file(q)}
    expect_exit(E.verify_sha_list, lst, [p], contains="exactly")
    with open(q, "wb") as f:
        f.write(b"changed")
    expect_exit(E.verify_sha_list, lst, contains="differ")
    expect_exit(E.write_sha_list, lst, "test list", [p, q], contains="other entries")
    print("    write-once files and sha256 lists: identical kept, different refused, tampering detected")


def test_check_roots():
    """An --ext-root that overlaps the registered tree is refused by check_roots, run_all and every step before
    anything is touched (path arithmetic only: the trees here do not exist and must still not exist afterwards)."""
    top = os.path.join(BASE, "roots")
    reg = os.path.join(top, "reg")
    for ext in (None, os.path.join(reg, E.STUDY), os.path.join(reg, E.STUDY, "sub"), os.path.join(top, "elsewhere")):
        E.check_roots(E.make_paths(reg, ext))           # the default, the study's own folder, a tree outside
    bad = [reg, top, BASE, os.path.join(reg, "models"), os.path.join(reg, "preds", "noise"),
           os.path.join(reg, "preds_sim"), os.path.join(reg, "freeze"), os.path.join(reg, "features"),
           os.path.join(reg, "sim", "x"), os.path.join(reg, "real"), os.path.join(reg, "labels"),
           os.path.join(reg, "analysis"), os.path.join(reg, "logs", "x"), os.path.join(reg, "other_folder"),
           os.path.join(reg, E.STUDY + "_x")]
    if os.name == "nt":
        bad.append(reg.upper())                         # Windows paths compare case-insensitively
    for ext in bad:
        p = E.make_paths(reg, ext)
        expect_exit(E.check_roots, p, contains="overlaps the registered tree")
        for fn in (E.step_train, E.step_predict, E.step_hash, E.step_check_determinism, E.analyse):
            expect_exit(fn, p, log=QUIET, contains="overlaps the registered tree")
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            rc = E.run_all(p, "0" * 64)
        assert rc == 2 and "overlaps the registered tree" in buf.getvalue(), (ext, rc, buf.getvalue())
    assert not os.path.exists(top), "a refused root check created files"
    # the hidden-flag gate: which flags differ from the defaults (the CLI refuses those without the test variable)
    assert E.nondefault_flags(None, None, None) == []
    assert E.nondefault_flags(E.REG_DEFAULT, os.path.join(E.REG_DEFAULT, E.STUDY), " " + E.TOURS_SHA256.upper()) == []
    assert E.nondefault_flags(reg, None, None) == ["--reg-root"]
    assert E.nondefault_flags(None, os.path.join(reg, E.STUDY), None) == ["--ext-root"]
    assert E.nondefault_flags(None, None, "0" * 64) == ["--tours-sha256"]
    assert E.make_paths(reg, None, E.TOURS_SHA256.upper()).tours_sha256 == E.TOURS_SHA256
    print("    overlapping --ext-root refused everywhere before any write; the default and outside trees pass")


# ------------------------------------------------------------------------------------------------ pipeline
def test_pipeline_synthetic():
    paths, expected = build_tree("pipeline", alter=True)
    reg = paths.reg
    guarded = {d: tree_hashes(os.path.join(reg, d)) for d in E.GUARDED}
    q = QUIET

    # --- an --ext-root overlapping the registered tree is refused before anything is written (the review's case:
    # ext root = registered root, which used to add 42 model files and 21 CSVs before the snapshot guard refused)
    whole = tree_hashes(reg)
    for ext in (reg, os.path.join(reg, "models"), os.path.join(reg, "preds"), os.path.join(reg, "analysis")):
        bad = E.make_paths(reg, ext, paths.tours_sha256)
        for fn in (E.step_train, E.step_predict, E.step_hash, E.step_check_determinism, E.analyse):
            expect_exit(fn, bad, log=q, contains="overlaps the registered tree")
    assert tree_hashes(reg) == whole, "an overlapping --ext-root changed the registered tree"
    assert not os.path.exists(paths.ext)

    # --- train: out-root redirection
    E.step_train(paths, log=q)
    assert {d: tree_hashes(os.path.join(reg, d)) for d in E.GUARDED} == guarded, "registered folders changed"
    names = sorted(os.listdir(paths.e("models")))
    want = sorted(f"{a}_seed{s}.{x}" for a in E.ARMS for s in E.NEW_SEEDS for x in ("pt", "json"))
    assert names == want, names                      # no sim_summary.json, nothing else
    for a in E.ARMS:
        for s in E.NEW_SEEDS:
            pt, js = T.model_paths(paths.ext, a, s)
            rec = json.load(open(js, encoding="utf-8"))
            assert rec["model"]["sha256"] == sha_file(pt) and rec["arm"] == a and rec["seed"] == s
            assert rec["features"]["path"] == E.rel(os.path.join(reg, "features", f"sim_{a}.npz"))
            assert rec["manifest"]["path"] == E.rel(os.path.join(reg, "sim", a, "manifest.csv"))
            assert rec["hyperparameters"] == json.loads(json.dumps(T.HP)) and len(rec["curve"]) == T.HP["epochs"]
            assert rec["script_sha256"] == T.script_sha256() and rec["class_counts"]["train"] == \
                {c: N_TRAIN_PER for c in T.CLASSES}
            blob = torch.load(pt, map_location="cpu", weights_only=True)
            assert blob["format"] == "cmp728_head_v1" and blob["seed"] == s and blob["arm"] == a
    assert not os.path.exists(paths.e("preds")) and not os.path.exists(paths.e("sim"))
    assert not os.path.exists(paths.e("features"))
    tr = json.load(open(paths.e("train_record.json"), encoding="utf-8"))
    assert tr["split_check"]["poses_sha256"] == sha_file(os.path.join(reg, "sim", "poses.csv"))
    models_before = tree_hashes(paths.e("models"))
    mt = {n: os.stat(os.path.join(paths.e("models"), n)).st_mtime_ns for n in names}
    E.step_train(paths, log=q)                       # idempotent: every model kept, nothing retrained
    assert tree_hashes(paths.e("models")) == models_before
    assert {n: os.stat(os.path.join(paths.e("models"), n)).st_mtime_ns for n in names} == mt
    # seeds differ (they are not copies of one model)
    assert len({sha_file(T.model_paths(paths.ext, "plain", s)[0]) for s in E.NEW_SEEDS}) == len(E.NEW_SEEDS)

    # an existing model that does not match its inputs is refused, never replaced
    js = T.model_paths(paths.ext, "plain", 3)[1]
    keep = open(js, "rb").read()
    rec = json.loads(keep)
    rec["hyperparameters"]["lr"] = 0.5
    open(js, "w", encoding="utf-8").write(json.dumps(rec))
    expect_exit(E.step_train, paths, log=q, contains="hyperparameters")
    open(js, "wb").write(keep)

    # --- predict, hash
    E.step_predict(paths, log=q)
    E.step_hash(paths, log=q)
    assert {d: tree_hashes(os.path.join(reg, d)) for d in E.GUARDED} == guarded
    for v in E.VARIANTS:
        n_rows = sum(1 for _ in open(os.path.join(reg, "real", "crops_manifest.csv"), encoding="utf-8")) - 1
        for a in E.ARMS:
            for s in E.NEW_SEEDS:
                with open(paths.e("preds", v, f"{a}_seed{s}.csv"), newline="", encoding="utf-8") as f:
                    rows = list(csv.reader(f))
                assert tuple(rows[0]) == T.PRED_COLUMNS
                assert len(rows) - 1 == n_rows // 2      # every crop of the variant: both floors
                assert {r[0].split("_")[1] for r in rows[1:]} == {"1d", "2d"}
        runs, notes = S.read_predictions(paths.e("preds", v))   # the frozen scorer reads the folder
        assert sorted(runs) == sorted((a, s) for a in E.ARMS for s in E.NEW_SEEDS) and not notes, notes
    listed = E.read_sha_list(paths.e("preds.sha256"))
    assert sorted(p for _, p in listed) == sorted(E.rel(p) for p in E.pred_files(paths.ext, E.NEW_SEEDS))
    cells = json.load(open(paths.e("preds_sim", "matrix.json"), encoding="utf-8"))["cells"]
    assert len(cells) == len(E.ARMS) ** 2 * len(E.NEW_SEEDS)
    for c in cells:                                  # the own-arm cell equals the training record's val macro-F1
        if c["train_arm"] == c["test_arm"]:
            rec = json.load(open(T.model_paths(paths.ext, c["train_arm"], c["seed"])[1], encoding="utf-8"))
            assert abs(c["macro_f1"] - rec["val_macro_f1"]) < 1e-12
    pred_hashes = tree_hashes(paths.e("preds"))
    E.step_predict(paths, log=q)                     # idempotent
    E.step_hash(paths, log=q)
    assert tree_hashes(paths.e("preds")) == pred_hashes and E.read_sha_list(paths.e("preds.sha256")) == listed
    stray = paths.e("preds", "noise", "stray.csv")   # an unexpected file is refused by the hash step
    open(stray, "w").write("x")
    expect_exit(E.hash_predictions, paths.ext, E.NEW_SEEDS, "x", contains="unexpected")
    os.remove(stray)
    for v in E.VARIANTS:                             # the index note does not claim that Kat_2 lines are unread
        note = json.load(open(paths.e("preds", v, "index.json"), encoding="utf-8"))["note"]
        assert "never parses or uses their Kat_2 rows" in note and "never read" not in note, note

    # --- a premature analyse (before check-determinism) is refused and writes nothing
    analysis_before = tree_hashes(os.path.join(reg, "analysis"))
    ext_before = tree_hashes(paths.ext)
    expect_exit(E.analyse, paths, log=q, contains="run check-determinism before analyse")
    assert not os.path.exists(paths.analysis_json) and not os.path.exists(paths.analysis_md)
    assert tree_hashes(os.path.join(reg, "analysis")) == analysis_before and tree_hashes(paths.ext) == ext_before
    assert not os.path.exists(paths.repro)
    rc, out = _cli(["analyse", "--confirm-sha256", E.script_sha256(), "--reg-root", reg,
                    "--tours-sha256", paths.tours_sha256])
    assert rc == 3 and "run check-determinism before analyse" in out, (rc, out[-500:])
    assert not os.path.exists(paths.analysis_json) and not os.path.exists(paths.analysis_md)
    assert tree_hashes(os.path.join(reg, "analysis")) == analysis_before and tree_hashes(paths.ext) == ext_before

    # --- determinism: a reported fact, not a gate (plain seed 0 noise was altered on purpose)
    det = E.step_check_determinism(paths, log=q)
    assert {d: tree_hashes(os.path.join(reg, d)) for d in E.GUARDED} == guarded
    assert det["training_bit_reproducible"] is True and det["state_dicts_identical"] is True
    assert det["real_predictions_byte_identical"] is False and det["sim_predictions_byte_identical"] is True
    pr = det["per_arm"]["plain"]["real"]
    assert pr["noise"]["bytes_identical"] is False and pr["zero"]["bytes_identical"] is True
    assert pr["noise"]["kat1_pred_disagreements"] == 0 and 0 < pr["noise"]["kat1_max_abs_probability_diff"] < 1e-5
    assert pr["noise"]["kat1_rows_compared"] == len(KEYS) * len(TOURS)
    assert all(det["per_arm"][a]["real"][v]["bytes_identical"] for a in ("appearance", "clutter") for v in E.VARIANTS)
    assert all(det["per_arm"][a]["model"]["record_fields_identical"]["curve"] for a in E.ARMS)
    assert os.path.isfile(os.path.join(paths.repro, "preds.sha256"))
    assert os.path.isfile(os.path.join(paths.repro, "models.sha256"))
    det_bytes = open(os.path.join(paths.repro, "determinism.json"), "rb").read()
    E.step_check_determinism(paths, log=q)           # idempotent
    assert open(os.path.join(paths.repro, "determinism.json"), "rb").read() == det_bytes

    # --- analyse
    res = E.step_analyse(paths, log=q)
    assert {d: tree_hashes(os.path.join(reg, d)) for d in E.GUARDED} == guarded
    text = open(paths.analysis_json, encoding="utf-8").read()
    assert not kat2_ids_in(text), "a Kat_2 crop or column id reached the analysis"
    assert not kat2_ids_in(open(os.path.join(paths.repro, "determinism.json"), encoding="utf-8").read())
    for v in E.VARIANTS:
        ids1 = kat1_ids(reg, v)
        r = res["variants"][v]
        assert r["n_scored_columns"] == len(KEYS) and r["n_scored_crops_per_run"] == len(KEYS) * len(TOURS)
        shares = {}
        for a in E.ARMS:
            for s in E.ALL_SEEDS:
                want = expected[(v, a, s)] if s in E.REG_SEEDS else kat1_share(paths.e("preds", v, f"{a}_seed{s}.csv"),
                                                                                ids1)
                got = r["arms"][a]["per_seed"][str(s)]
                assert Fraction(got["not_concrete_share_exact"]) == want, (v, a, s, got, want)
                assert got["check_2r_over_1_plus_r_equals_scorer_macro_f1"] is True
                assert sum(got["predicted_counts"].values()) == len(ids1)
                shares[(a, s)] = want
        for a in E.ARMS:
            vals = [shares[(a, s)] for s in E.ALL_SEEDS]
            sm = r["arms"][a]["summary_seeds_0_9"]
            assert Fraction(sm["min_exact"]) == min(vals) and Fraction(sm["max_exact"]) == max(vals)
            srt = sorted(vals)
            assert Fraction(sm["median_exact"]) == (srt[4] + srt[5]) / 2
            assert Fraction(r["arms"][a]["descriptive"]["ten_seed_mean_exact"]) == sum(vals, Fraction(0)) / 10
            lo, hi = r["arms"][a]["descriptive"]["ten_seed_mean_ci95"]
            assert 0 <= lo <= float(sum(vals, Fraction(0)) / 10) <= hi <= 1
        for name, (lo_arm, hi_arm) in list(E.RULES.items()) + [("E3-b_literal_reading", E.E3B_LITERAL)]:
            n_lower = sum(1 for i in E.ALL_SEEDS for j in E.ALL_SEEDS if shares[(lo_arm, i)] < shares[(hi_arm, j)])
            rule = r["rules"][name]
            assert rule["n_lower"] == n_lower and rule["n_pairs"] == 100, (name, rule, n_lower)
            assert rule["verdict"] == ("holds" if Fraction(n_lower, 100) >= Fraction(9, 10) else "does not hold")
    assert res["verdicts_primary"] == {k: res["variants"]["noise"]["rules"][k]["verdict"]
                                       for k in ("E3-a", "E3-b", "E3-b_literal_reading")}
    assert res["cross_check_registered_seeds"]["result"] == "equal within tolerance"
    assert res["cross_check_registered_seeds"]["max_abs_difference"] <= 1e-12
    assert res["determinism"]["training_bit_reproducible"] is True
    assert res["script_sha256"] == E.script_sha256()
    assert len(res["simulator"]["own_arm_val_macro_f1"]["plain"]["per_seed"]) == 10
    a_bytes, m_bytes = open(paths.analysis_json, "rb").read(), open(paths.analysis_md, "rb").read()
    E.step_analyse(paths, log=q)                     # idempotent: identical bytes kept
    assert open(paths.analysis_json, "rb").read() == a_bytes and open(paths.analysis_md, "rb").read() == m_bytes
    md = m_bytes.decode("utf-8")
    assert "EXPLORATORY" in md and "E3-a" in md and not kat2_ids_in(md)
    tables = [x for x in md.splitlines() if x.startswith("|")]
    assert len(tables) == len(E.VARIANTS) * ((2 + len(E.ARMS)) + (2 + 3)), tables
    coded = [x for x in tables if re.search(r"\bD\d+|\bE\d-|_literal_|\bH[12]\b|\bSection \d|\brule \d", x)]
    assert not coded, f"protocol or rule codes in the markdown table text: {coded}"
    rule_rows = [x for x in tables if " lower than " in x]
    assert len(rule_rows) == len(E.VARIANTS) * 3, rule_rows
    for i, v in enumerate(E.VARIANTS):               # the rule rows, in the order of the JSON rule names
        rules_v = res["variants"][v]["rules"]
        assert list(rules_v) == ["E3-a", "E3-b", "E3-b_literal_reading"]
        rows = rule_rows[3 * i: 3 * i + 3]
        assert rows[0].startswith("| appearance lower than clutter | rule |"), rows
        assert rows[1].startswith("| clutter lower than plain | rule, in the direction of the registered seed means |")
        assert rows[2].startswith("| plain lower than clutter | literal reading of the plain-against-clutter rule")
        for row, name in zip(rows, rules_v):
            rule = rules_v[name]
            assert row.endswith(f"| {rule['share']:.2f} ({rule['n_lower']}/{rule['n_pairs']}) | {rule['n_tie']} | "
                                f"{rule['verdict']} |"), (row, name)
    assert md.count("- The rows are, in this order, the rules E3-a, E3-b, E3-b_literal_reading of the JSON file.") \
        == len(E.VARIANTS)
    # the wording fixes: the Kat_2 text, the identity flag, the seed 3-9 verification and the variance reading
    assert "never parsed or used" in res["kat2"] and "never read" not in res["kat2"]
    assert "internal consistency identity" in res["definitions"]["not_concrete_share"]
    assert "not a verification" in res["definitions"]["check_2r_over_1_plus_r_equals_scorer_macro_f1"]
    assert "Seeds 3-9's shares are verified only by the independent recomputation of D61." in res["readings"]
    assert any(x.startswith("The seed variance here is initialisation, shuffle and dropout variance")
               for x in res["readings"])
    assert res["determinism"]["status"] == "run"

    # --- guards: a prediction changed after hashing; a cross-check mismatch; a frozen input changed
    victim = paths.e("preds", "noise", "clutter_seed5.csv")
    orig = open(victim, "rb").read()
    open(victim, "wb").write(orig.replace(b"\n", b"\r\n", 1))
    expect_exit(E.analyse, paths, log=q, contains="preds.sha256")
    open(victim, "wb").write(orig)
    fs = paths.final_summary
    orig = open(fs, "rb").read()
    doc = json.loads(orig)
    doc["sets"]["registered_zero"]["models"]["clutter"]["false_alarm_share"] += 1e-6
    open(fs, "w", encoding="utf-8").write(json.dumps(doc))
    expect_exit(E.analyse, paths, log=q, contains="final_kat1_summary")
    open(fs, "wb").write(orig)
    lab = paths.labels
    orig = open(lab, "rb").read()
    open(lab, "wb").write(orig + b" ")
    expect_exit(E.analyse, paths, log=q, contains="user_labels_kat1.sha256")
    open(lab, "wb").write(orig)
    expect_exit(E.analyse, E.make_paths(reg, None, "0" * 64), log=q, contains="D27")
    assert {d: tree_hashes(os.path.join(reg, d)) for d in E.GUARDED} == guarded
    print(f"    redirection, both floors written, Kat_1-only analysis (unparseable and plausible Kat_2 rows ignored), "
          f"determinism reported not gated, guards; noise verdicts {res['verdicts_primary']}")


def test_snapshot_guard():
    """check_snapshot refuses when a file under the registered models/, preds/ or preds_sim/ appears or changes."""
    reg = os.path.join(BASE, "snap", "reg")
    for d in E.GUARDED:
        os.makedirs(os.path.join(reg, d), exist_ok=True)
    open(os.path.join(reg, "preds", "a.csv"), "w").write("x")
    paths = E.make_paths(reg)
    before = E.snapshot(paths)
    E.check_snapshot(paths, before, "nothing")
    open(os.path.join(reg, "models", "new.pt"), "w").write("x")
    expect_exit(E.check_snapshot, paths, before, "a test", contains="new.pt")
    os.remove(os.path.join(reg, "models", "new.pt"))
    open(os.path.join(reg, "preds", "a.csv"), "w").write("xy")
    expect_exit(E.check_snapshot, paths, before, "a test", contains="a.csv")
    print("    the registered-folder snapshot detects new and changed files")


# ------------------------------------------------------------------------------------------------ CLI
def _cli(args, timeout=900, synthetic=True):
    """Run the CLI in its own process; synthetic=True sets EXT_SEEDS_SYNTHETIC_TEST=1 in that process's environment
    only (run_all's children inherit it), so non-default hidden flags are accepted there."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", KMP_DUPLICATE_LIB_OK="TRUE", CUDA_VISIBLE_DEVICES="-1")
    env.pop(E.SYNTHETIC_ENV, None)
    if synthetic:
        env[E.SYNTHETIC_ENV] = "1"
    p = subprocess.run([sys.executable, "-B", E.SCRIPT] + args, cwd=E.ROOT, env=env, capture_output=True,
                       text=True, encoding="utf-8", timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def test_cli_guard_real_tree():
    """With a wrong --confirm-sha256, a non-default hidden flag without the test variable, or an --ext-root that
    overlaps the registered tree, every entry point refuses before writing anything into the real tree. Only this
    study's own outputs are compared before and after (not the shared logs/ folder)."""
    real = E.make_paths()
    own = own_outputs_state(real)
    for cmd in ("run-all",) + E.STEPS:
        rc, out = _cli([cmd, "--confirm-sha256", "0" * 64])
        assert rc == 2 and "refused" in out and "does not equal the sha256" in out, (cmd, rc, out[-500:])
    rc, out = _cli(["run-all", "--confirm-sha256", "not-a-hash"])
    assert rc == 2 and "refused" in out
    rc, out = _cli(["analyse"])
    assert rc == 2 and "confirm-sha256" in out       # argparse: the flag is required
    # the default values given explicitly (as run-all passes them to its steps) pass the flag gate without the test
    # variable; the --confirm-sha256 guard refuses next
    defaults = ["--reg-root", real.reg, "--ext-root", real.ext, "--tours-sha256", E.TOURS_SHA256.upper()]
    for cmd in ("run-all", "train"):
        rc, out = _cli([cmd, "--confirm-sha256", "0" * 64] + defaults, synthetic=False)
        assert rc == 2 and "does not equal the sha256" in out, (cmd, rc, out[-500:])
    # any other value is refused without the test variable, before the --confirm-sha256 guard (a wrong sha256 here,
    # so that nothing could run on the real tree even if the gate failed; the right one is tried on a synthetic tree)
    other = os.path.join(BASE, "not_registered")
    for flags, name in ((["--reg-root", other], "--reg-root"), (["--ext-root", other], "--ext-root"),
                        (["--tours-sha256", "0" * 64], "--tours-sha256")):
        for cmd in ("run-all", "train"):
            rc, out = _cli([cmd, "--confirm-sha256", "0" * 64] + flags, synthetic=False)
            assert rc == 2 and "synthetic tests" in out and name in out, (cmd, flags, rc, out[-500:])
    # an --ext-root that overlaps the real registered tree is refused even with the test variable
    for cmd in ("run-all",) + E.STEPS:
        rc, out = _cli([cmd, "--confirm-sha256", "0" * 64, "--ext-root", real.reg])
        assert rc == 2 and "overlaps the registered tree" in out, (cmd, rc, out[-500:])
    for ext in (os.path.dirname(real.reg), real.r("models"), real.r("preds", "x"), real.r("other_folder")):
        rc, out = _cli(["run-all", "--confirm-sha256", "0" * 64, "--ext-root", ext])
        assert rc == 2 and "overlaps the registered tree" in out, (ext, rc, out[-500:])
    assert own_outputs_state(real) == own, "the CLI guard test changed this study's outputs in the real tree"
    assert not os.path.exists(other)
    print("    run-all and every step refuse a wrong or missing --confirm-sha256, a non-default hidden flag without "
          "the test variable and an overlapping --ext-root; nothing written")


def test_run_all_cli_synthetic():
    paths, _ = build_tree("runall", alter=False)
    own = E.script_sha256()
    roots = ["--reg-root", paths.reg, "--tours-sha256", paths.tours_sha256]
    rc, out = _cli(["run-all", "--confirm-sha256", "f" * 64] + roots)
    assert rc == 2 and not os.path.exists(paths.stamps), out[-300:]
    rc, out = _cli(["run-all", "--confirm-sha256", own, "--reg-root", paths.reg, "--tours-sha256", "0" * 64])
    assert rc == 3 and "D27" in out and not os.path.exists(paths.stamps), out[-300:]
    assert not os.path.exists(paths.ext)
    # the right sha256 but non-default roots without the test variable: refused by the flag gate, nothing written
    whole = tree_hashes(paths.reg)
    for cmd in ("run-all", "train"):
        rc, out = _cli([cmd, "--confirm-sha256", own] + roots, synthetic=False)
        assert rc == 2 and "synthetic tests" in out and "--reg-root" in out, (cmd, rc, out[-300:])
    # an --ext-root equal to the registered root (the review's case): refused before anything, with the variable
    for cmd in ("run-all", "train", "predict"):
        rc, out = _cli([cmd, "--confirm-sha256", own] + roots + ["--ext-root", paths.reg])
        assert rc == 2 and "overlaps the registered tree" in out, (cmd, rc, out[-300:])
    assert tree_hashes(paths.reg) == whole and not os.path.exists(paths.stamps) and not os.path.exists(paths.ext)
    rc, out = _cli(["run-all", "--confirm-sha256", own] + roots)
    logs = {s: open(os.path.join(paths.step_logs, f"{s}.log"), encoding="utf-8").read()
            for s in E.STEPS if os.path.exists(os.path.join(paths.step_logs, f"{s}.log"))}
    assert rc == 0, (out[-1500:], {k: v[-1500:] for k, v in logs.items()})
    stamps = open(paths.stamps, encoding="utf-8").read().splitlines()
    assert stamps[0].startswith(f"# {E.STUDY} run-all") and stamps[1] == f"{own} *{E.rel(E.SCRIPT)}"
    assert stamps[2].startswith("roots reg=") and stamps[2].endswith(f" {E.SYNTHETIC_ENV}=1"), stamps[2]
    assert any(x.startswith("begin ") for x in stamps) and stamps[-1].startswith("end ")
    for s in E.STEPS:
        assert any(x.startswith(f"{s} exit=0 ") for x in stamps), s
        assert s in logs
    assert any(x.endswith("*scripts/cmp728/train_head.py") for x in stamps)
    res = json.load(open(paths.analysis_json, encoding="utf-8"))
    assert res["determinism"]["training_bit_reproducible"] is True
    assert res["cross_check_registered_seeds"]["result"] == "equal within tolerance"
    assert not kat2_ids_in(open(paths.analysis_json, encoding="utf-8").read())
    print(f"    run-all through the CLI: guard, preflight refusal, five steps in their own processes, stamps; "
          f"noise verdicts {res['verdicts_primary']}")


TESTS = [test_pair_share_rule, test_kat1_reader_never_parses_other_rows, test_write_once_and_sha_lists,
         test_check_roots, test_snapshot_guard, test_pipeline_synthetic, test_cli_guard_real_tree,
         test_run_all_cli_synthetic]


def main() -> int:
    failed = 0
    print(f"test_ext_seeds.py: temporary tree {BASE}")
    try:
        for t in TESTS:
            try:
                t()
                print(f"PASS {t.__name__}")
            except (Exception, SystemExit):
                failed += 1
                print(f"FAIL {t.__name__}")
                traceback.print_exc()
    finally:
        if not KEEP:
            shutil.rmtree(BASE, ignore_errors=True)
    print(f"{len(TESTS) - failed} of {len(TESTS)} tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
