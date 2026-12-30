"""test_score.py -- tests of scripts/cmp728/score.py on synthetic data only. Plain asserts; no pytest needed.

Run (CPU only):  CUDA_VISIBLE_DEVICES=-1 python -B scripts/cmp728/test_score.py
Exits 0 when every test passes, 1 otherwise.

No real label, crop, image or video is read: every input is made here. Files go to throwaway folders under
work/out/cmp728/dev/, each removed when its test ends. sklearn is used only here, as an independent reference for
macro-F1 and Cohen's kappa.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import tempfile
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEV = ROOT / "work" / "out" / "cmp728" / "dev"
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402

C = S.CLASSES
SB, FW, CO = C
QUALITY = {"plain": 0.45, "appearance": 0.75, "clutter": 0.97, S.VLM: 0.5}   # share of crops predicted right


# ------------------------------------------------------------------------------------------------ helpers
def raises(exc: type[BaseException], fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def crops_of(spec) -> list:
    """spec rows (floor, tour, column_id, n_crops) -> Crops with ids <floor>-t<tour>-<column>-<i>."""
    return [S.Crop(f"{f}-t{t}-{c}-{i}", f, str(t), c) for f, t, c, n in spec for i in range(n)]


# the real sheet_k13 floor-column ids (plan geometry only: no label, image or prediction is read)
EXPECTED = S.expected_columns(list(S.FLOORS))


def synthetic_site(floors=S.FLOORS, n_columns=14, tours=(0, 1, 2), seed=5, variant="noise", timeout_crops=False):
    """Synthetic labels (with excluded values), tour statuses and crops on the real floor-column ids; nothing real.

    Every tour lists all 51 sheet_k13 columns of the floor; the first n_columns (sorted) carry a synthetic label and
    get 1-3 crops in each tour where they are captured (also where they time out, if timeout_crops).
    """
    rng = np.random.default_rng(seed)
    cycle = [SB, FW, CO, "mixed_unclear", CO, FW, SB, "not_a_column", CO, FW, SB, CO, FW, CO]
    labels, crops, status = {}, [], []
    for f in floors:
        for j, col in enumerate(EXPECTED[f]):
            labelled = j < n_columns
            if labelled:
                labels[(f, col)] = cycle[j % len(cycle)]
            for t in tours:
                st = "captured" if rng.random() < 0.8 else ("timeout", "unreachable", "not_accepted")[int(rng.integers(3))]
                status.append((f, str(t), col, st))
                if labelled and (st == "captured" or (timeout_crops and st == "timeout")):
                    n = int(rng.integers(1, 4))
                    crops += [S.Crop(f"{variant}_{col}_tour{t}_{i}", f, str(t), col, variant) for i in range(n)]
    return crops, labels, status


def as_variant(crops, variant):
    """The same crops under another variant (crop ids re-prefixed)."""
    return [S.Crop(variant + c.crop_id[c.crop_id.index("_"):], c.floor, c.tour, c.column_id, variant) for c in crops]


def planted(crops, labels, p_correct: float, seed: int) -> dict:
    """Predictions right with probability p_correct; a wrong one is one of the two other classes."""
    rng = np.random.default_rng(seed)
    out = {}
    for c in crops:
        lab = labels.get((c.floor, c.column_id))
        truth = C.index(lab) if lab in C else int(rng.integers(3))
        right = rng.random() < p_correct
        other = (truth + 1 + int(rng.integers(2))) % 3
        out[c.crop_id] = C[truth] if right else C[other]
    return out


def planted_runs(crops, labels, quality=QUALITY, base=100) -> dict:
    runs = {}
    for i, (model, p) in enumerate(quality.items()):
        for s in S.EXPECTED_SEEDS[model]:
            runs[(model, s)] = planted(crops, labels, p, seed=base + 10 * i + s)
    runs[(S.CONSTANT, 0)] = {c.crop_id: CO for c in crops}
    return runs


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=1), encoding="utf-8")


def write_manifest(path: Path, crops) -> None:
    """A CONTRACTS v2 manifest (all 17 columns; the ones the scorer does not use hold dummies)."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(S.MANIFEST_FIELDS)
        for i, c in enumerate(crops):
            w.writerow([c.crop_id, c.variant or "noise", c.floor, c.tour, c.column_id, i, f"frame{i:05d}",
                        f"frames/frame{i:05d}.jpg", 0.01, -0.02, 0.1, 10, 20, 110, 220,
                        f"crops/{c.variant}/{c.crop_id}.jpg", "0" * 64])


def write_preds(folder: Path, runs) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for (model, seed), preds in runs.items():
        with open(folder / f"{model}_seed{seed}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(S.PRED_FIELDS)
            for crop_id, p in preds.items():
                w.writerow([crop_id, model, seed, p] + [f"{float(p == k):.1f}" for k in C])


def labels_doc(labels, pass_no=1) -> dict:
    items = [{"floor": f, "column_id": c, "label": lab, "time": f"2026-12-01T10:{i // 60 % 60:02d}:{i % 60:02d}+03:00"}
             for i, ((f, c), lab) in enumerate(sorted(labels.items()))]
    return {"labeler": "user", "pass": pass_no, "items": items}


def tours_doc(status) -> dict:
    groups: dict = {}
    for f, t, c, st in status:
        groups.setdefault((f, t), []).append({"column_id": c, "status": st})
    return {"tours": [{"floor": f, "tour": int(t), "columns": cols} for (f, t), cols in sorted(groups.items())]}


def sim_doc(values) -> dict:
    return {"items": [{"arm": a, "seed": s, "macro_f1": v} for (a, s), v in values.items()]}


def write_inputs(folder: Path, crops, labels, runs, status, sim, *, labels2=None, twin_runs=None, config=None) -> dict:
    paths = {"manifest": folder / "crops_manifest.csv", "preds": folder / "preds", "labels": folder / "labels.json",
             "tours": folder / "tours.json", "sim": folder / "sim_summary.json"}
    write_manifest(paths["manifest"], crops)
    write_preds(paths["preds"], runs)
    write_json(paths["labels"], labels_doc(labels, 1))
    write_json(paths["tours"], tours_doc(status))
    write_json(paths["sim"], sim_doc(sim))
    if labels2 is not None:
        paths["labels2"] = folder / "labels_pass2.json"
        write_json(paths["labels2"], labels_doc(labels2, 2))
    if twin_runs is not None:
        paths["twin"] = folder / "twin_preds"
        write_preds(paths["twin"], twin_runs)
    if config is not None:
        paths["config"] = folder / "config.json"
        write_json(paths["config"], config)
    return paths


def cli_args(paths: dict, out: Path, variant: str = "noise") -> list[str]:
    argv = ["--variant", variant, "--manifest", str(paths["manifest"]), "--preds-dir", str(paths["preds"]), "--labels", str(paths["labels"]),
            "--tours", str(paths["tours"]), "--sim-summary", str(paths["sim"]), "--out", str(out)]
    for key, flag in (("labels2", "--labels-pass2"), ("twin", "--twin-preds-dir"), ("config", "--config")):
        if key in paths:
            argv += [flag, str(paths[key])]
    return argv


def run_cli(argv: list[str]) -> int:
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return S.main(argv)


def scratch() -> tempfile.TemporaryDirectory:
    return tempfile.TemporaryDirectory(prefix="test_score_", dir=DEV, ignore_cleanup_errors=True)


# ------------------------------------------------------------------------------------------------ metric tests
def test_macro_f1_hand_example():
    # two crops per class; one starter_bars crop is called formwork and one concrete crop starter_bars
    true = [0, 0, 1, 1, 2, 2]
    pred = [0, 1, 1, 1, 2, 0]
    conf = S.confusion(true, pred)
    assert conf.tolist() == [[1, 1, 0, 0], [0, 2, 0, 0], [1, 0, 1, 0]]
    # F1 = 2TP / (2TP + FP + FN): starter_bars 2/4, formwork 4/5, concrete 2/3; mean (1/2 + 4/5 + 2/3) / 3 = 59/90
    assert S.macro_f1(conf) == Fraction(59, 90)
    assert abs(float(S.macro_f1_batch(conf)) - 59 / 90) < 1e-15
    assert abs(59 / 90 - f1_score(true, pred, average="macro")) < 1e-12
    m = S.class_metrics(conf, [0, 1, 2])
    assert (m[SB]["precision"], m[SB]["recall"], m[SB]["f1"]) == (0.5, 0.5, 0.5)
    assert (m[FW]["precision"], m[FW]["recall"], m[FW]["f1"]) == (2 / 3, 1.0, 0.8)
    assert (m[CO]["precision"], m[CO]["recall"], m[CO]["support"]) == (1.0, 0.5, 2)
    # the same example through evaluate(): one column per class with two crops each
    crops = crops_of([("Kat_1", 0, "A", 2), ("Kat_1", 0, "B", 2), ("Kat_1", 0, "C", 2)])
    labels = {("Kat_1", "A"): SB, ("Kat_1", "B"): FW, ("Kat_1", "C"): CO}
    preds = dict(zip([c.crop_id for c in crops], [SB, FW, FW, FW, CO, SB]))
    ev = S.evaluate(crops, labels, {("plain", 0): preds}, ["Kat_1"], b=10, seed=0)
    assert ev.runs[("plain", 0)]["macro_f1"] == Fraction(59, 90)
    assert ev.runs[("plain", 0)]["confusion"].tolist() == conf.tolist()
    assert raises(ValueError, S.confusion, [3], [0]) and raises(ValueError, S.confusion, [0], [-1])


def test_absent_class_not_averaged():
    # the labels hold formwork and concrete only; two crops are predicted as the absent class starter_bars
    true = [1, 1, 1, 2, 2, 2, 2]
    pred = [1, 0, 1, 2, 2, 0, 1]
    conf = S.confusion(true, pred)
    # formwork: TP 2, FP 1, FN 1 -> 4/6; concrete: TP 2, FP 0, FN 2 -> 4/6; starter_bars not averaged in
    assert S.macro_f1(conf) == Fraction(2, 3)
    assert abs(2 / 3 - f1_score(true, pred, labels=[1, 2], average="macro", zero_division=0)) < 1e-12
    assert f1_score(true, pred, average="macro", zero_division=0) < 0.5        # averaging it in would lower it
    m = S.class_metrics(conf, [1, 2])
    assert not m[SB]["averaged"] and m[FW]["averaged"] and m[CO]["averaged"]
    assert (m[SB]["support"], m[SB]["predicted"], m[SB]["recall"], m[SB]["precision"]) == (0, 2, None, 0.0)
    # through evaluate(): the present classes are the labels of the scored columns, here and in every draw
    crops = crops_of([("Kat_2", 0, "F1", 2), ("Kat_2", 1, "F2", 1), ("Kat_2", 0, "K1", 2), ("Kat_2", 2, "K2", 2)])
    labels = {("Kat_2", "F1"): FW, ("Kat_2", "F2"): FW, ("Kat_2", "K1"): CO, ("Kat_2", "K2"): CO}
    preds = dict(zip([c.crop_id for c in crops], [FW, SB, FW, CO, CO, SB, FW]))
    ev = S.evaluate(crops, labels, {("plain", 0): preds}, ["Kat_2"], b=300, seed=0)
    assert ev.data["classes_present"] == [FW, CO] and ev.present == [1, 2]
    assert ev.runs[("plain", 0)]["macro_f1"] == Fraction(2, 3)


def test_missing_and_invalid_predictions_are_errors():
    crops = crops_of([("Kat_1", 0, "A", 3), ("Kat_1", 1, "B", 3)])
    labels = {("Kat_1", "A"): FW, ("Kat_1", "B"): CO}
    ids = [c.crop_id for c in crops]
    preds = {ids[0]: "formwork", ids[1]: "1", ids[2]: "Formwork", ids[3]: "concrete", ids[4]: "mixed_unclear",
             "ghost": "concrete"}                                            # ids[5] has no prediction
    ev = S.evaluate(crops, labels, {("plain", 0): preds}, ["Kat_1"], b=50, seed=0)
    r = ev.runs[("plain", 0)]
    assert (r["n_missing"], r["n_invalid"], r["n_not_in_manifest"], r["n_scored_crops"]) == (1, 2, 1, 6)
    assert r["confusion"].tolist() == [[0, 0, 0, 0], [0, 2, 0, 1], [0, 0, 1, 2]]
    # formwork: TP 2, FN 1 -> 4/5; concrete: TP 1, FN 2 -> 2/4; mean 13/20 (an error, never a positive)
    assert r["macro_f1"] == Fraction(13, 20)
    ref = f1_score([1, 1, 1, 2, 2, 2], [1, 1, -1, 2, -1, -1], labels=[1, 2], average="macro", zero_division=0)
    assert abs(13 / 20 - ref) < 1e-12
    assert S.pred_index("2") == 2 and S.pred_index(" concrete ") == 2 and S.pred_index("") == S.NO_PRED
    assert S.pred_index("Concrete") == S.NO_PRED and S.pred_index("3") == S.NO_PRED


def test_perfect_model_gives_one_with_interval_one():
    crops, labels, _ = synthetic_site()
    perfect = {c.crop_id: labels[(c.floor, c.column_id)] if labels[(c.floor, c.column_id)] in C else SB
               for c in crops}                                              # wrong on excluded crops: not scored
    runs = {("plain", s): perfect for s in (0, 1, 2)}
    ev = S.evaluate(crops, labels, runs, ["Kat_1", "Kat_2"], b=2000, seed=0)
    plain = S.summarize_models(ev).table["plain"]
    assert plain["macro_f1"] == 1.0 and plain["macro_f1_exact"] == "1" and plain["ci95"] == [1.0, 1.0]
    assert plain["per_seed"] == {"0": 1.0, "1": 1.0, "2": 1.0} and plain["complete"]
    assert all(np.all(ev.draws[("plain", s)] == 1.0) for s in (0, 1, 2))
    assert all(v == [1.0, 1.0] for v in plain["per_seed_ci95"].values())


def test_constant_model():
    spec = ([("Kat_1", 0, f"S{i}", 2) for i in range(2)] + [("Kat_1", 1, f"F{i}", 2) for i in range(3)]
            + [("Kat_1", 2, f"K{i}", 2) for i in range(5)])
    labels = {("Kat_1", c): {"S": SB, "F": FW, "K": CO}[c[0]] for _, _, c, _ in spec}
    crops = crops_of(spec)
    const = {c.crop_id: CO for c in crops}
    ev = S.evaluate(crops, labels, {(S.CONSTANT, 0): const}, ["Kat_1"], b=1000, seed=4)
    # concrete: TP 10, FP 10, FN 0 -> 20/30 = 2/3; starter_bars and formwork 0 -> macro-F1 (2/3) / 3 = 2/9
    assert ev.runs[(S.CONSTANT, 0)]["macro_f1"] == Fraction(2, 9)
    y_true = [C.index(labels[(c.floor, c.column_id)]) for c in crops]
    assert abs(2 / 9 - f1_score(y_true, [2] * len(y_true), average="macro", zero_division=0)) < 1e-12
    # every draw has the closed form F1_concrete / (number of classes drawn), with 2 crops per column
    for j, idx in enumerate(S.bootstrap_column_draws(len(ev.columns), 1000, 4)):
        drawn = Counter_of(ev.column_class[idx])
        n_c, n_other = 2 * drawn.get(2, 0), 2 * (len(idx) - drawn.get(2, 0))
        f1_c = 2 * n_c / (2 * n_c + n_other) if n_c else 0.0
        assert abs(ev.draws[(S.CONSTANT, 0)][j] - f1_c / len(drawn)) < 1e-12


def Counter_of(values) -> dict:
    out: dict = {}
    for v in np.asarray(values).tolist():
        out[v] = out.get(v, 0) + 1
    return out


def test_bootstrap_equals_explicit_resampling():
    crops, labels, _ = synthetic_site(n_columns=10, seed=9)
    runs = planted_runs(crops, labels)
    bad = dict(runs[("plain", 1)])
    ids = sorted(bad)
    del bad[ids[0]]
    bad[ids[1]] = "rebar"
    runs[("plain", 1)] = bad                                                # a missing and an invalid prediction
    b, seed = 60, 3
    ev = S.evaluate(crops, labels, runs, ["Kat_1", "Kat_2"], b=b, seed=seed)
    for j, idx in enumerate(S.bootstrap_column_draws(len(ev.columns), b, seed)):
        for key, preds in runs.items():
            y_true, y_pred = [], []
            for i in idx:                                                   # a drawn column brings all its crops
                col = ev.columns[i]
                for crop_id in ev.column_crops[col]:
                    y_true.append(C.index(labels[col]))
                    y_pred.append(S.pred_index(preds[crop_id]) if crop_id in preds else S.NO_PRED)
            ref = f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0)
            assert abs(ev.draws[key][j] - ref) < 1e-12, (key, j)


def test_bootstrap_determinism():
    crops, labels, _ = synthetic_site(seed=21)
    runs = planted_runs(crops, labels)
    floors = ["Kat_1", "Kat_2"]
    a = S.evaluate(crops, labels, runs, floors, b=400, seed=0)
    b = S.evaluate(crops, labels, runs, floors, b=400, seed=0)
    c = S.evaluate(crops, labels, runs, floors, b=400, seed=1)
    d = S.evaluate(crops, labels, runs, floors, b=1300, seed=0)           # crosses the 500-draw blocks
    e = S.evaluate(list(reversed(crops)), labels, dict(reversed(list(runs.items()))), floors, b=400, seed=0)
    for key in runs:
        assert np.array_equal(a.draws[key], b.draws[key])
        assert np.array_equal(a.draws[key], d.draws[key][:400])            # draw i does not depend on B
        assert np.array_equal(a.draws[key], e.draws[key])                  # nor on the input order
    assert any(not np.array_equal(a.draws[k], c.draws[k]) for k in runs)
    assert S.summarize_models(a).table == S.summarize_models(b).table
    assert S.summarize_models(a).table != S.summarize_models(c).table


def test_planted_effect_paired_differences_and_h2():
    crops, labels, _ = synthetic_site(floors=S.FLOORS, seed=31)
    runs = planted_runs(crops, labels)
    runs.update({("appearance", s): runs[("plain", s)] for s in (0, 1, 2)})  # appearance = plain, crop by crop
    ev = S.evaluate(crops, labels, runs, list(S.FLOORS), b=3000, seed=0)
    ms = S.summarize_models(ev)
    diffs = S.paired_differences(ms)
    assert list(diffs) == ["clutter-plain", f"clutter-{S.VLM}", "appearance-plain", "clutter-appearance"]
    # every model's values against sklearn, run by run: per seed, and the plain mean over the seeds
    for name, entry in ms.table.items():
        per_seed = []
        for s in entry["seeds"]:
            y_true, y_pred = [], []
            for col in ev.columns:
                for crop_id in ev.column_crops[col]:
                    y_true.append(C.index(labels[col]))
                    y_pred.append(C.index(runs[(name, s)][crop_id]))
            per_seed.append(f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0))
            assert abs(entry["per_seed"][str(s)] - per_seed[-1]) < 1e-12
            assert entry["per_seed_ci95"][str(s)] == [float(np.percentile(ev.draws[(name, s)], q)) for q in (2.5, 97.5)]
        assert abs(entry["macro_f1"] - sum(per_seed) / len(per_seed)) < 1e-12
        assert np.allclose(ms.draws[name], np.mean([ev.draws[(name, s)] for s in entry["seeds"]], axis=0), atol=0)
        assert entry["ci95"] == [float(np.percentile(ms.draws[name], q)) for q in (2.5, 97.5)]
        confs = [ev.runs[(name, s)]["confusion"] for s in entry["seeds"]]
        assert entry["confusion_sum"] == sum(confs).tolist()
        assert entry["confusion_seed_mean"] == (sum(confs) / len(confs)).tolist()
        assert sum(map(sum, entry["confusion_sum"])) == len(entry["seeds"]) * ev.data["n_scored_crops"]
    assert S.percentile_interval(np.arange(101.0)) == [2.5, 97.5]            # linear interpolation
    assert S.percentile_interval(np.array([1.0, 0.0])) == [0.025, 0.975]
    cp, cv = diffs["clutter-plain"], diffs[f"clutter-{S.VLM}"]
    assert cp["value"] > 0.3 and cp["ci95"][0] > 0 and cp["share_draws_le_0"] == 0.0 and cp["complete"]
    assert cv["ci95"][0] > 0 and cv["share_draws_le_0"] == 0.0
    assert cp["value_exact"] == str(ms.exact["clutter"] - ms.exact["plain"])
    # identical predictions give a difference of exactly 0 in every draw: the same columns in every model's draw
    ap = diffs["appearance-plain"]
    assert ap["value"] == 0.0 and ap["ci95"] == [0.0, 0.0] and ap["share_draws_le_0"] == 1.0
    h2 = S.hypothesis_h2(ms, diffs)
    assert h2["verdict"] == "holds" and h2["point_rule_met"] and h2["interval_rule_met"]
    # the planted effect reversed: plain clearly better than clutter
    swapped = dict(runs)
    for s in (0, 1, 2):
        swapped[("plain", s)], swapped[("clutter", s)] = runs[("clutter", s)], runs[("plain", s)]
    ms2 = S.summarize_models(S.evaluate(crops, labels, swapped, list(S.FLOORS), b=3000, seed=0))
    d2 = S.paired_differences(ms2)
    assert d2["clutter-plain"]["ci95"][1] < 0 and d2["clutter-plain"]["share_draws_le_0"] == 1.0
    assert S.hypothesis_h2(ms2, d2)["verdict"] == "does not hold"
    # clutter better than plain but not than the VLM: the point rule fails
    vlm_best = dict(runs)
    vlm_best[(S.VLM, 0)] = {c.crop_id: labels[(c.floor, c.column_id)] if labels[(c.floor, c.column_id)] in C else SB
                            for c in crops}
    ms3 = S.summarize_models(S.evaluate(crops, labels, vlm_best, list(S.FLOORS), b=500, seed=0))
    h = S.hypothesis_h2(ms3, S.paired_differences(ms3))
    assert h["verdict"] == "does not hold" and not h["point_rule_met"]


def test_h2_needs_intervals_strictly_above_zero():
    # clutter = plain except one column that clutter gets right: the difference is > 0 in every draw that holds the
    # column and exactly 0 in the ~37% that do not, so the interval's lower end is exactly 0: H2 does not hold
    crops, labels, _ = synthetic_site(floors=S.FLOORS, seed=71)
    runs = planted_runs(crops, labels, quality={"plain": 0.6, "appearance": 0.6, "clutter": 0.6, S.VLM: 0.3})
    floors = list(S.FLOORS)
    ev0 = S.evaluate(crops, labels, runs, floors, b=10, seed=0)
    plain0 = runs[("plain", 0)]
    target = next(col for col in ev0.columns
                  if any(plain0[i] != labels[col] for i in ev0.column_crops[col]))
    for s in (0, 1, 2):
        fixed = dict(runs[("plain", s)])
        for i in ev0.column_crops[target]:
            fixed[i] = labels[target]
        runs[("clutter", s)] = fixed
    ms = S.summarize_models(S.evaluate(crops, labels, runs, floors, b=4000, seed=0))
    diffs = S.paired_differences(ms)
    cp = diffs["clutter-plain"]
    assert cp["value"] > 0 and cp["ci95"][0] == 0.0 and 0.2 < cp["share_draws_le_0"] < 0.5
    h2 = S.hypothesis_h2(ms, diffs)
    assert h2["point_rule_met"] and not h2["interval_rule_met"] and h2["verdict"] == "does not hold"


def test_float_noise_in_differences_is_zero():
    # 0.1 + 0.2 and 0.3 are equal in exact arithmetic but differ by 5.6e-17 in floats: such a draw counts as 0
    table = {m: {"complete": True} for m in ("clutter", "plain")}
    draws = {"clutter": np.array([0.1 + 0.2, 0.3, 0.7]), "plain": np.array([0.3, 0.3, 0.7])}
    ms = S.ModelScores(table, draws, {"clutter": Fraction(3, 10), "plain": Fraction(3, 10)}, {})
    d = S.paired_differences(ms, [("clutter", "plain")])["clutter-plain"]
    assert (0.1 + 0.2) - 0.3 > 0 and d["share_draws_le_0"] == 1.0 and d["ci95"] == [0.0, 0.0] and d["value"] == 0.0
    assert S.paired_differences(ms, [("clutter", S.VLM)])[f"clutter-{S.VLM}"]["status"] == "not evaluable"


def test_excluded_labels_and_counts():
    spec = [("Kat_1", 0, "A", 2), ("Kat_1", 0, "B", 3), ("Kat_1", 1, "M", 4), ("Kat_1", 1, "N", 1),
            ("Kat_1", 1, "U", 2), ("Kat_2", 0, "A", 2), ("Kat_3", 0, "Z", 5)]
    labels = {("Kat_1", "A"): FW, ("Kat_1", "B"): CO, ("Kat_1", "M"): "mixed_unclear", ("Kat_1", "N"): "not_a_column",
              ("Kat_2", "A"): SB, ("Kat_2", "Q"): CO, ("Kat_3", "Z"): FW}
    # U has crops but no label; Kat_2 Q has a label but no crop; Kat_3 is not evaluated
    crops = crops_of(spec)
    preds = {}
    for c in crops:
        lab = labels.get((c.floor, c.column_id))
        scored = c.floor != "Kat_3" and lab in C
        preds[c.crop_id] = lab if scored else CO if lab != CO else SB         # wrong wherever it is not scored
    ev = S.evaluate(crops, labels, {("plain", 0): preds}, ["Kat_1", "Kat_2"], b=200, seed=0)
    d = ev.data
    assert ev.columns == [("Kat_1", "A"), ("Kat_1", "B"), ("Kat_2", "A")]
    assert (d["n_scored_columns"], d["n_scored_crops"]) == (3, 7)
    assert d["excluded_columns"] == {"mixed_unclear": 1, "not_a_column": 1}
    assert d["excluded_crops"] == {"mixed_unclear": 4, "not_a_column": 1}
    assert (d["unlabeled_columns"], d["unlabeled_crops"]) == (1, 2)
    assert d["labeled_columns_without_crops"] == {SB: 0, FW: 0, CO: 1, "mixed_unclear": 0, "not_a_column": 0}
    assert (d["n_manifest_crops"], d["n_crops_on_evaluated_floors"]) == (19, 14)
    assert d["classes_present"] == [SB, FW, CO]
    assert d["per_floor"]["Kat_1"]["scored_columns"] == 2 and d["per_floor"]["Kat_2"]["scored_crops"] == 2
    assert "Kat_3" not in d["per_floor"]
    assert ev.runs[("plain", 0)]["macro_f1"] == 1 and ev.runs[("plain", 0)]["n_scored_crops"] == 7
    assert d["scored_column_table"] == [["Kat_1", "A", 2], ["Kat_1", "B", 3], ["Kat_2", "A", 2]]   # no labels


def test_cohen_kappa_known_example():
    # 50 items: yes/yes 20, yes/no 5, no/yes 10, no/no 15: po = 0.7, pe = 0.5*0.6 + 0.5*0.4 = 0.5, kappa = 0.4
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    k = S.cohen_kappa(a, b, ["yes", "no"])
    assert k["n"] == 50 and abs(k["raw_agreement"] - 0.7) < 1e-15 and abs(k["expected_agreement"] - 0.5) < 1e-15
    assert abs(k["kappa"] - 0.4) < 1e-15 and abs(k["kappa"] - cohen_kappa_score(a, b)) < 1e-12
    rng = np.random.default_rng(2)
    x = [C[i] for i in rng.integers(0, 3, 40)]
    y = [v if rng.random() < 0.7 else C[int(rng.integers(3))] for v in x]
    assert abs(S.cohen_kappa(x, y, C)["kappa"] - cohen_kappa_score(x, y)) < 1e-12
    k = S.cohen_kappa([CO] * 4, [CO] * 4, C)                                # one class only: kappa undefined
    assert k["kappa"] is None and k["raw_agreement"] == 1.0
    assert S.cohen_kappa([], [], C)["kappa"] is None
    assert raises(ValueError, S.cohen_kappa, ["x"], ["y"], ["x"]) and raises(ValueError, S.cohen_kappa, ["x"], [], ["x"])
    # two passes: only the columns of the evaluated floors labelled in both count
    p1 = S.Labels({("Kat_1", "A"): CO, ("Kat_1", "B"): FW, ("Kat_1", "C"): "mixed_unclear", ("Kat_1", "D"): SB,
                   ("Kat_3", "E"): CO}, 5, 0, 0)
    p2 = S.Labels({("Kat_1", "A"): CO, ("Kat_1", "B"): CO, ("Kat_1", "C"): FW, ("Kat_1", "F"): SB,
                   ("Kat_3", "E"): FW}, 5, 0, 0)
    ag = S.label_agreement(p1, p2, ["Kat_1", "Kat_2"])
    assert (ag["n_columns"], ag["n_only_pass1"], ag["n_only_pass2"], ag["n_changed_usability"]) == (3, 1, 1, 1)
    a5, b5 = [CO, FW, "mixed_unclear"], [CO, CO, FW]
    assert abs(ag["all_label_values"]["raw_agreement"] - 1 / 3) < 1e-15
    assert abs(ag["all_label_values"]["kappa"] - cohen_kappa_score(a5, b5, labels=list(S.LABEL_VALUES))) < 1e-12
    assert ag["classes_only"]["n"] == 2 and ag["classes_only"]["raw_agreement"] == 0.5
    assert ag["table"]["counts"][S.LABEL_VALUES.index("mixed_unclear")][S.LABEL_VALUES.index(FW)] == 1
    assert S.label_agreement(p1, None, ["Kat_1"])["status"] == "not evaluable"


def test_h1_exact_boundary_and_verdicts():
    # plain gets formwork crops right and calls concrete crops starter_bars (absent from the labels):
    # F1 formwork 1, F1 concrete 0, so macro-F1 is exactly 1/2 for every seed
    spec = [("Kat_1", 0, f"F{i}", 2) for i in range(4)] + [("Kat_1", 0, f"K{i}", 2) for i in range(4)]
    labels = {("Kat_1", c): FW if c[0] == "F" else CO for _, _, c, _ in spec}
    crops = crops_of(spec)
    half = {c.crop_id: FW if c.column_id[0] == "F" else SB for c in crops}
    runs = {("plain", s): half for s in (0, 1, 2)}
    ms = S.summarize_models(S.evaluate(crops, labels, runs, ["Kat_1"], b=500, seed=0))
    assert ms.exact["plain"] == Fraction(1, 2)
    sim = {("plain", s): Fraction(Decimal("0.7")) for s in (0, 1, 2)}
    assert 0.7 - 0.5 < 0.2                                                   # in floats the gap falls just short
    h1 = S.hypothesis_h1(ms, sim)
    assert h1["verdict"] == "holds" and h1["gap_exact"] == "1/5" and h1["sim_macro_f1_mean"] == 0.7
    rlo, rhi = ms.table["plain"]["ci95"]
    lo, hi = h1["gap_ci95_sim_fixed"]
    assert abs(lo - (0.7 - rhi)) < 1e-12 and abs(hi - (0.7 - rlo)) < 1e-12
    assert h1["per_seed"]["1"] == {"sim": 0.7, "real": 0.5, "gap": 0.2}
    assert S.hypothesis_h1(ms, {k: Fraction(69, 100) for k in sim})["verdict"] == "does not hold"
    h = S.hypothesis_h1(ms, {k: v for k, v in sim.items() if k[1] != 2})
    assert h["verdict"] == "not evaluable" and "[2]" in h["reason"]
    ms_missing = S.summarize_models(S.evaluate(crops, labels, {k: v for k, v in runs.items() if k[1] != 1},
                                               ["Kat_1"], b=100, seed=0))
    h = S.hypothesis_h1(ms_missing, sim)
    assert h["verdict"] == "not evaluable" and "[1]" in h["reason"]
    assert ms_missing.table["plain"]["seeds"] == [0, 2] and not ms_missing.table["plain"]["complete"]


def test_floor_progress_error_and_coverage():
    # Kat_1: A concrete, B formwork, C concrete, D mixed_unclear, E starter_bars, F formwork; Kat_2: X, Y
    labels = {("Kat_1", "A"): CO, ("Kat_1", "B"): FW, ("Kat_1", "C"): CO, ("Kat_1", "D"): "mixed_unclear",
              ("Kat_1", "E"): SB, ("Kat_1", "F"): FW, ("Kat_2", "X"): CO, ("Kat_2", "Y"): FW}
    records = [("Kat_1", "0", "A", "captured"), ("Kat_1", "0", "B", "captured"), ("Kat_1", "0", "C", "timeout"),
               ("Kat_1", "0", "D", "captured"), ("Kat_1", "0", "E", "captured"), ("Kat_1", "0", "F", "captured"),
               ("Kat_1", "1", "A", "captured"), ("Kat_1", "1", "B", "unreachable"), ("Kat_1", "1", "C", "captured"),
               ("Kat_1", "1", "D", "not_accepted"), ("Kat_1", "1", "E", "captured"), ("Kat_1", "1", "F", "captured"),
               ("Kat_2", "0", "X", "unreachable"), ("Kat_2", "0", "Y", "timeout"), ("Kat_3", "0", "Z", "captured")]
    seed0 = {("Kat_1", 0, "A"): [CO, CO], ("Kat_1", 0, "B"): [CO, FW], ("Kat_1", 0, "C"): [CO],
             ("Kat_1", 0, "D"): [CO], ("Kat_1", 0, "E"): [CO], ("Kat_1", 0, "F"): [None],
             ("Kat_1", 1, "A"): [FW], ("Kat_1", 1, "C"): [CO, FW, FW], ("Kat_2", 0, "Y"): [FW]}
    crops, p0, p1 = [], {}, {}
    for (f, t, c), preds in seed0.items():
        for i, p in enumerate(preds):
            crop = S.Crop(f"{f}-{t}-{c}-{i}", f, str(t), c)
            crops.append(crop)
            if p is not None:
                p0[crop.crop_id] = p
            p1[crop.crop_id] = labels[(f, c)] if labels[(f, c)] in C else SB  # seed 1 is right everywhere
    floors = ["Kat_1", "Kat_2"]
    table = S.tour_status_table(records, floors)
    assert list(table) == [("Kat_1", "0"), ("Kat_1", "1"), ("Kat_2", "0")]
    crops_by_ftc: dict = {}
    for crop in crops:
        crops_by_ftc.setdefault((crop.floor, crop.tour, crop.column_id), []).append(crop.crop_id)
    fp = S.floor_progress(table, labels, crops_by_ftc, p0)
    # tour 0: covered usable A, B, E, F; F has no valid prediction and stays in with concrete weight 0 (abstaining is
    # not rewarded); reported concrete A 1, B 1/2 (tie), E 1, F 0 -> 5/8; true concrete A only -> 1/4; error 3/8.
    # C (timeout) and D (mixed_unclear) do not count.
    t0 = fp[("Kat_1", "0")]
    assert (t0["n_captured_usable"], t0["n_columns"], t0["n_without_crops"], t0["n_without_valid_prediction"]) \
        == (4, 4, 0, 1)
    assert t0["reported_concrete_share"] == 5 / 8 and t0["true_concrete_share"] == 1 / 4
    assert t0["error"] == 3 / 8
    # tour 1: covered usable A, C, E, F; E and F have no crop; A reports formwork, C formwork (2 to 1) -> 0 vs 1
    t1 = fp[("Kat_1", "1")]
    assert (t1["n_captured_usable"], t1["n_columns"], t1["n_without_crops"], t1["error"]) == (4, 2, 2, 1.0)
    assert fp[("Kat_2", "0")]["error"] is None and fp[("Kat_2", "0")]["n_captured_usable"] == 0
    ev = S.evaluate(crops, labels, {("plain", 0): p0, ("plain", 1): p1}, floors, b=100, seed=0)
    ms = S.summarize_models(ev)
    ps = S.progress_summary(table, labels, crops, {("plain", 0): p0, ("plain", 1): p1}, ms, floors)
    plain = ps["models"]["plain"]
    # seed 0: (3/8 + 1) / 2 = 11/16 on Kat_1; seed 1: 0; mean over seeds 11/32. Kat_2 has no covered column.
    assert plain["per_floor"] == {"Kat_1": 11 / 32, "Kat_2": None} and plain["all_floors"] == 11 / 32
    assert plain["per_seed"]["0"]["Kat_1"]["0"]["error"] == 0.375 and plain["per_seed"]["1"]["Kat_1"]["1"]["error"] == 0
    assert not plain["complete"]
    # coverage over the floor's column list (here 8 columns on Kat_1, G and H listed by no tour; 2 on Kat_2)
    expected = {"Kat_1": ["A", "B", "C", "D", "E", "F", "G", "H"], "Kat_2": ["X", "Y"]}
    cov = S.coverage_summary(table, floors, expected)
    # Kat_1: tour 0 has 5 of 8 captured, tour 1 4 of 8 -> 9/16; Kat_2: 0 of 2; all floors (9/16 + 0) / 2
    assert cov["per_floor"]["Kat_1"]["per_tour"]["0"]["coverage"] == 5 / 8
    assert cov["per_floor"]["Kat_1"]["per_tour"]["1"]["status_counts"] == {
        "captured": 4, "timeout": 0, "unreachable": 1, "not_accepted": 1, "not_listed": 2}
    assert cov["per_floor"]["Kat_1"]["mean_over_tours"] == 9 / 16
    assert cov["per_floor"]["Kat_2"]["mean_over_tours"] == 0.0 and cov["all_floors"] == 9 / 32
    assert "Kat_3" not in cov["per_floor"]
    notes = S._tour_notes(table, floors, expected)
    assert sum("does not list 2 of the 8" in n for n in notes) == 2 and any("not the pre-registered" in n for n in notes)


def test_twin_fidelity():
    crops, labels, _ = synthetic_site(seed=61)
    runs = planted_runs(crops, labels)
    floors, b = list(S.FLOORS), 500
    ev = S.evaluate(crops, labels, runs, floors, b=b, seed=0)
    ms = S.summarize_models(ev)
    assert S.twin_fidelity(crops, labels, runs, floors, b, 0)["status"] == "not evaluable"
    # twin keyed by the real crop ids with the same predictions: real - twin is 0 in every (paired) draw
    tw = S.twin_fidelity(crops, labels, runs, floors, b, 0, twin_crops=crops, twin_runs=runs, real_all=ms)
    assert tw["status"] == "evaluated" and len(tw["real_minus_twin"]) == 5
    assert tw["viewpoints"]["n_shared_viewpoints"] == tw["viewpoints"]["n_real_viewpoints"]
    assert all(r["value"] == 0.0 and r["ci95"] == [0.0, 0.0] and r["share_draws_le_0"] == 1.0
               for r in tw["real_minus_twin"].values())
    assert tw["real_minus_twin"]["plain"]["real_on_shared"] == float(ms.exact["plain"])
    # the review's case: a twin of Kat_1 only, identical predictions at its viewpoints -> real - twin is exactly 0
    # (before, real over Kat_1 + Kat_2 was compared with the twin over Kat_1 alone)
    k1 = [c for c in crops if c.floor == "Kat_1"]
    tc = [S.Crop("tw-" + c.crop_id, c.floor, c.tour, c.column_id) for c in k1]
    tr = {k: {"tw-" + c.crop_id: v[c.crop_id] for c in k1} for k, v in runs.items()}
    tw1 = S.twin_fidelity(crops, labels, runs, floors, b, 0, twin_crops=tc, twin_runs=tr, real_all=ms)
    assert all(r["value"] == 0.0 and r["ci95"] == [0.0, 0.0] for r in tw1["real_minus_twin"].values())
    rk1 = S.summarize_models(S.evaluate(k1, labels, runs, floors, b=b, seed=0))
    assert tw1["real_minus_twin"]["plain"]["real_on_shared"] == float(rk1.exact["plain"])
    assert tw1["real_minus_twin"]["plain"]["real_all_columns_context"] == float(ms.exact["plain"])
    # other twin predictions on a subset (one column left out): paired, equal to an independent evaluation there
    first = EXPECTED["Kat_1"][0]
    sub = [c for c in crops if c.column_id != first]
    tc2 = [S.Crop("tw-" + c.crop_id, c.floor, c.tour, c.column_id) for c in sub]
    tr2 = {k: {"tw-" + cid: p for cid, p in v.items()} for k, v in planted_runs(crops, labels, base=900).items()}
    tw2 = S.twin_fidelity(crops, labels, runs, floors, b, 0, twin_crops=tc2, twin_runs=tr2, real_all=ms)
    r_ms = S.summarize_models(S.evaluate(sub, labels, runs, floors, b=b, seed=0))
    t_ms = S.summarize_models(S.evaluate(tc2, labels, tr2, floors, b=b, seed=0))
    r = tw2["real_minus_twin"]["plain"]
    assert r["value_exact"] == str(r_ms.exact["plain"] - t_ms.exact["plain"])
    d = r_ms.draws["plain"] - t_ms.draws["plain"]
    assert r["ci95"] == S.percentile_interval(np.where(np.abs(d) < S.SNAP, 0.0, d))
    assert tw2["viewpoints"]["n_shared_viewpoints"] < tw2["viewpoints"]["n_real_viewpoints"]
    # twin predictions whose crop ids the twin crops do not know: not evaluable
    tw3 = S.twin_fidelity(crops, labels, runs, floors, b, 0, twin_crops=crops, twin_runs=tr2)
    assert tw3["status"] == "not evaluable"


# ------------------------------------------------------------------------------------------------ file tests
def test_label_file_rules():
    with scratch() as tmp:
        p = Path(tmp) / "labels.json"
        items = [{"floor": "Kat_1", "column_id": "A", "label": CO, "time": "2026-12-01T10:05:00+03:00"},
                 {"floor": "Kat_1", "column_id": "A", "label": FW, "time": "2026-12-01T10:01:00+03:00"},
                 {"floor": "Kat_1", "column_id": 7, "label": "not_a_column", "time": "2026-12-01T10:02:00+03:00"},
                 {"floor": "Kat_1", "column_id": "B", "label": FW, "time": "2026-12-01T10:03:00+03:00"},
                 {"floor": "Kat_1", "column_id": "B", "label": FW, "time": "2026-12-01T10:04:00+03:00"}]
        doc = {"labeler": "user", "pass": 1, "items": items}
        write_json(p, doc)
        log: list = []
        lab = S.read_labels(p, 1, log)
        # the latest time counts (here the first item in file order); an integer column id is read as text
        assert lab.by_column == {("Kat_1", "A"): CO, ("Kat_1", "7"): "not_a_column", ("Kat_1", "B"): FW}
        assert (lab.n_items, lab.n_duplicate_items, lab.n_conflicting_columns) == (5, 2, 1)
        assert log == [{"role": "labels_pass1", "path": log[0]["path"], "sha256": sha256(p), "bytes": p.stat().st_size}]
        # times that cannot be compared: the later item in file order counts
        write_json(p, {**doc, "items": [{**items[0], "time": "soon"}, {**items[1], "time": "later"}]})
        assert S.read_labels(p, 1).by_column == {("Kat_1", "A"): FW}
        for bad in ({**doc, "labeler": "claude"}, {**doc, "pass": 2}, {k: v for k, v in doc.items() if k != "pass"},
                    {**doc, "items": items + [{"floor": "Kat_1", "column_id": "C", "label": "slab", "time": "x"}]},
                    {**doc, "items": items + [{"floor": "Kat_1", "column_id": None, "label": CO, "time": "x"}]},
                    {"labeler": "user", "pass": 1}):
            write_json(p, bad)
            assert raises(ValueError, S.read_labels, p, 1), bad
        write_json(p, {**doc, "pass": 2})
        assert S.read_labels(p, 2).by_column[("Kat_1", "A")] == CO


def test_prediction_manifest_tours_sim_and_config_files():
    with scratch() as tmp:
        tmp = Path(tmp)
        folder = tmp / "preds"
        write_preds(folder, {(S.VLM, 0): {"a": CO, "b": "2"}, ("plain", 1): {"a": FW}})
        (folder / "notes.csv").write_text("x\n1\n", encoding="utf-8")
        (folder / "raw_answers.jsonl").write_text("{}\n", encoding="utf-8")
        runs, notes = S.read_predictions(folder)
        assert sorted(runs) == [("plain", 1), (S.VLM, 0)] and runs[(S.VLM, 0)].preds == {"a": CO, "b": "2"}
        assert len(notes) == 1 and "notes.csv" in notes[0]
        bad = folder / "clutter_seed0.csv"
        for text in ("crop_id,model,seed,pred\na,plain,0,concrete\n",            # model is not the file's
                     "crop_id,model,seed,pred\na,clutter,1,concrete\n",          # seed is not the file's
                     "crop_id,model,seed,pred\na,clutter,0,concrete\na,clutter,0,formwork\n",   # crop twice
                     "crop_id,model,pred\na,clutter,concrete\n"):                # no seed column
            bad.write_text(text, encoding="utf-8")
            assert raises(ValueError, S.read_predictions, folder), text
        bad.write_text("crop_id,model,seed,pred\na,clutter,0,concrete\n", encoding="utf-8")
        runs, notes = S.read_predictions(folder)
        assert runs[("clutter", 0)].preds == {"a": CO} and any("lacks the contract columns" in n for n in notes)
        m = tmp / "m.csv"
        m.write_bytes("﻿crop_id,variant,floor,tour,column_id\r\nnoise_c1,noise,Kat_1,0,A\r\n"
                      "zero_c1,zero,Kat_1,0,A\r\n".encode("utf-8"))                       # BOM and CRLF
        crops, notes = S.read_manifest(m)
        assert crops == [S.Crop("noise_c1", "Kat_1", "0", "A", "noise"), S.Crop("zero_c1", "Kat_1", "0", "A", "zero")]
        assert len(notes) == 1 and S.select_variant(crops, "zero") == crops[1:]
        assert raises(ValueError, S.select_variant, crops, "both")
        H = "crop_id,variant,floor,tour,column_id\n"
        for text in (H + "noise_c1,noise,Kat_1,0,A\nnoise_c1,noise,Kat_1,1,A\n",   # crop_id twice
                     "crop_id,floor,tour,column_id\nc1,Kat_1,0,A\n",                  # v1: no variant column
                     H + "noise_c1,noise,Kat_1,,A\n",                                # empty tour
                     H + "noise_c1,,Kat_1,0,A\n",                                    # empty variant
                     H + "both_c1,both,Kat_1,0,A\n",                                 # unknown variant
                     H + "zero_c1,noise,Kat_1,0,A\n",                                # id of the other variant
                     H + "c1,noise,Kat_1,0,A\n"):                                    # id without its prefix
            m.write_text(text, encoding="utf-8")
            assert raises(ValueError, S.read_manifest, m), text
        # a twin manifest may lack the variant column; when it has one, it is checked the same way
        m.write_text("crop_id,floor,tour,column_id\ntw1,Kat_1,0,A\n", encoding="utf-8")
        assert S.read_manifest(m, require_variant=False)[0] == [S.Crop("tw1", "Kat_1", "0", "A", "")]
        m.write_text(H + "tw1,noise,Kat_1,0,A\n", encoding="utf-8")
        assert raises(ValueError, S.read_manifest, m, require_variant=False)
        # tours: the flat and the nested forms give the same records
        t = tmp / "tours.json"
        flat = {"items": [{"floor": "Kat_1", "tour": 0, "column_id": "A", "status": "captured", "pose": [1, 2]},
                          {"floor": "Kat_1", "tour": 0, "column_id": "B", "status": "timeout"}]}
        write_json(t, flat)
        rec = S.read_tours(t)
        write_json(t, {"tours": [{"floor": "Kat_1", "tour": "0", "columns": [{"column_id": "A", "status": "captured"},
                                                                              {"column_id": "B", "status": "timeout"}]}]})
        assert S.read_tours(t) == rec == [("Kat_1", "0", "A", "captured"), ("Kat_1", "0", "B", "timeout")]
        for bad_doc in ({"items": flat["items"] + [{**flat["items"][0], "status": "done"}]},
                        {"items": flat["items"] + [flat["items"][0]]}, {**flat, "tours": []}, {"other": 1}):
            write_json(t, bad_doc)
            assert raises(ValueError, S.read_tours, t), bad_doc
        # sim summary: decimals exactly as written
        s = tmp / "sim.json"
        s.write_text('{"items": [{"arm": "plain", "seed": 0, "macro_f1": 0.7}, '
                     '{"arm": "plain", "seed": 1, "macro_f1": 1}]}', encoding="utf-8")
        assert S.read_sim_summary(s) == {("plain", 0): Fraction(7, 10), ("plain", 1): Fraction(1)}
        for text in ('{"items": [{"arm": "plain", "seed": 0, "macro_f1": 1.2}]}',
                     '{"items": [{"arm": "plain", "seed": 0, "macro_f1": NaN}]}',
                     '{"items": [{"arm": "plain", "seed": "0", "macro_f1": 0.5}]}',
                     '{"items": [{"arm": "plain", "seed": 0, "macro_f1": 0.5}, {"arm": "plain", "seed": 0, '
                     '"macro_f1": 0.6}]}'):
            s.write_text(text, encoding="utf-8")
            assert raises(ValueError, S.read_sim_summary, s), text
        # config: JSON or YAML, the "score" section or the top level; explicit arguments win
        cj = tmp / "c.json"
        write_json(cj, {"score": {"bootstrap_b": 123, "floors": ["Kat_2"], "other": 5}, "seeds": [0]})
        cfg = S.read_config(cj)
        assert cfg == {"bootstrap_b": 123, "floors": ["Kat_2"]}
        assert raises(ValueError, S.resolve_settings, cfg)                     # bootstrap_seed is given nowhere
        assert S.resolve_settings(cfg, bootstrap_seed=4) == {
            "bootstrap_b": 123, "bootstrap_seed": 4, "floors": ["Kat_2"],
            "source": {"bootstrap_b": "config", "bootstrap_seed": "argument", "floors": "config"}}
        assert S.resolve_settings(cfg, bootstrap_b=7, bootstrap_seed=0)["bootstrap_b"] == 7
        write_json(cj, {"scoring": {"bootstrap_b": 10000, "bootstrap_seed": 0, "floors": ["Kat_1"]}})  # misplaced
        assert S.read_config(cj) == {} and raises(ValueError, S.resolve_settings, S.read_config(cj))
        write_json(cj, {"bootstrap_b": 10000, "bootstrap_seed": 0, "floors": ["Kat_1"], "other": {}})  # top level
        assert S.resolve_settings(S.read_config(cj))["floors"] == ["Kat_1"]
        assert S.resolve_settings() == {"bootstrap_b": 10000, "bootstrap_seed": 0, "floors": ["Kat_1", "Kat_2"],
                                        "source": dict.fromkeys(S.CONFIG_KEYS, "default")}
        assert S.FLOORS == ("Kat_1", "Kat_2")                                   # D1: the registered real test
        try:
            import yaml  # noqa: F401
        except ImportError:
            pass
        else:
            cy = tmp / "c.yaml"
            cy.write_text("score:\n  bootstrap_b: 10000\n  bootstrap_seed: 0\n  floors: [Kat_1, Kat_3]\n",
                          encoding="utf-8")
            assert S.read_config(cy) == {"bootstrap_b": 10000, "bootstrap_seed": 0, "floors": ["Kat_1", "Kat_3"]}
        for kwargs in ({"floors": ["Kat_4"]}, {"floors": ["Kat_3"]}, {"floors": ["Kat_1", "Kat_3"]},
                       {"floors": ["Kat_1", "Kat_1"]}, {"floors": "Kat_1"}, {"floors": []},
                       {"bootstrap_b": 0}, {"bootstrap_b": True}, {"bootstrap_seed": -1}, {"bootstrap_b": 2.0}):
            assert raises(ValueError, S.resolve_settings, None, **kwargs), kwargs


def test_cli_end_to_end():
    crops, labels, status = synthetic_site(seed=41)
    runs = planted_runs(crops, labels)
    labels2 = dict(labels)
    for key in sorted(labels)[::5]:
        labels2[key] = "mixed_unclear" if labels[key] in C else CO
    twin_runs = planted_runs(crops, labels, quality={"plain": 0.6, "appearance": 0.8, "clutter": 0.9, S.VLM: 0.55},
                             base=500)
    sim = {(arm, s): 0.9 + 0.01 * s for arm in S.ARMS for s in (0, 1, 2)}
    floors = ["Kat_1", "Kat_2"]
    config = {"score": {"bootstrap_b": 2000, "bootstrap_seed": 0, "floors": floors}}
    with scratch() as tmp:
        tmp = Path(tmp)
        paths = write_inputs(tmp, crops, labels, runs, status, sim, labels2=labels2, twin_runs=twin_runs,
                             config=config)
        out = tmp / "result" / "score.json"
        argv = cli_args(paths, out)
        assert run_cli(argv) == 0
        res = json.loads(out.read_text(encoding="utf-8"))
        md_path = out.with_suffix(".md")
        md = md_path.read_text(encoding="utf-8")
        assert sorted(p.name for p in out.parent.iterdir()) == ["score.json", "score.md"]       # no .tmp left
        assert res["script_sha256"] == sha256(HERE / "score.py") and res["script"] == "scripts/cmp728/score.py"
        assert res["markdown"]["sha256"] == sha256(md_path) and b"\r\n" not in out.read_bytes()
        files = ([paths[k] for k in ("config", "manifest", "labels", "labels2", "tours", "sim")]
                 + sorted(paths["preds"].glob("*.csv")) + sorted(paths["twin"].glob("*.csv")))
        files += [ROOT / S.SHEET, HERE / "site_geom.py", HERE / "croprule.py"]
        logged = {(ROOT / i["path"]).resolve(): i["sha256"] for i in res["inputs"]}
        assert len(res["inputs"]) == len(files) == 6 + 11 + 11 + 3
        assert res["variant"] == res["settings"]["variant"] == "noise" and not res["development_only"]
        assert res["label_source"] == {"labeler": "user", "development_only": False, "tag": S.COURSE_TAG,
                                       "pass2_labeler": "user"}
        assert res["settings"]["column_list"]["n_per_floor"] == {"Kat_1": 51, "Kat_2": 51}
        assert res["settings"]["constant_concrete"] == "file"
        assert res["hypotheses"]["H1"]["labels"] == S.COURSE_TAG and "DEVELOPMENT" not in md
        assert all(logged[f.resolve()] == sha256(f) for f in files)
        assert res["settings"]["bootstrap_b"] == 2000 and res["settings"]["floors"] == floors
        assert res["settings"]["source"] == dict.fromkeys(S.CONFIG_KEYS, "config")
        # the numbers equal the in-memory API's on the same data
        ev = S.evaluate(crops, labels, runs, floors, b=2000, seed=0)
        ms = S.summarize_models(ev)
        for name, exact in ms.exact.items():
            m = res["models"][name]
            assert m["macro_f1_exact"] == str(exact) and m["ci95"] == ms.table[name]["ci95"] and m["complete"]
        assert set(res["runs"]) == {f"{m}_seed{s}" for m, s in runs}
        assert res["runs"]["plain_seed0"]["file"].endswith("preds/plain_seed0.csv")
        assert res["hypotheses"]["H1"]["verdict"] == "holds" and res["hypotheses"]["H2"]["verdict"] == "holds"
        assert res["sim_to_real"]["clutter"]["gap"] < res["sim_to_real"]["plain"]["gap"]
        assert "Kat_3" not in res["data"]["per_floor"] and res["data"]["labels"]["pass1"]["n_items"] == len(labels)
        assert res["data"]["excluded_columns"] == {"mixed_unclear": 2, "not_a_column": 2}
        # twin fidelity: keyed by the real crop ids, so paired with the real test
        tw = res["secondary"]["twin_fidelity"]
        assert tw["status"] == "evaluated"
        assert tw["viewpoints"]["n_shared_viewpoints"] == tw["viewpoints"]["n_real_viewpoints"]
        tev = S.evaluate(crops, labels, twin_runs, floors, b=2000, seed=0)
        tms = S.summarize_models(tev)
        assert tw["real_minus_twin"]["plain"]["value_exact"] == str(ms.exact["plain"] - tms.exact["plain"])
        assert tw["real_minus_twin"]["clutter"]["ci95"][0] > 0                   # 0.97 real vs 0.9 twin
        # agreement equals sklearn's kappa on the same columns
        keys = sorted(k for k in labels if k[0] in floors)
        a, b = [labels[k] for k in keys], [labels2[k] for k in keys]
        ag = res["agreement"]
        assert ag["status"] == "evaluated" and ag["n_columns"] == len(keys)
        assert abs(ag["all_label_values"]["kappa"] - cohen_kappa_score(a, b, labels=list(S.LABEL_VALUES))) < 1e-12
        # coverage equals a direct computation from the synthetic statuses (every tour lists the 51 columns)
        per_tour: dict = {}
        for f, t, _, st in status:
            if f in floors:
                per_tour.setdefault((f, t), []).append(st == "captured")
        assert all(len(v) == 51 for v in per_tour.values())
        means = [np.mean([np.mean(v) for (ff, _), v in per_tour.items() if ff == f]) for f in floors]
        assert abs(res["secondary"]["coverage"]["all_floors"] - float(np.mean(means))) < 1e-12
        prog = res["secondary"]["floor_progress_error"]["models"]
        assert set(prog) == set(ms.exact) and all(0 <= prog[m]["all_floors"] <= 1 for m in prog)
        assert prog["clutter"]["all_floors"] < prog[S.CONSTANT]["all_floors"]
        # the markdown is short and carries the tables
        assert len(md.splitlines()) <= 40 and "| model |" in md and "| hypothesis |" in md
        assert "| H1: plain sim - real >= 0.20 | holds |" in md and "Twin fidelity on " in md
        assert md.startswith("# CMP 728 real-crop test: scores, variant noise")
        # a second run writes the same result, apart from the time stamp
        md_before = md_path.read_bytes()
        assert run_cli(argv) == 0
        res2 = json.loads(out.read_text(encoding="utf-8"))
        assert md_path.read_bytes() == md_before
        res.pop("written_at")
        res2.pop("written_at")
        assert res == res2
        # a twin manifest of its own: crop ids that are not the real ones, the same columns -> still paired
        tm = tmp / "twin_manifest.csv"
        write_manifest(tm, [S.Crop("noise_tw-" + c.crop_id, c.floor, c.tour, c.column_id, "noise") for c in crops])
        tdir = tmp / "twin_preds_own"
        write_preds(tdir, {k: {"noise_tw-" + cid: p for cid, p in v.items()} for k, v in twin_runs.items()})
        out2 = tmp / "result" / "score_twin.json"
        argv2 = [x if x != str(paths["twin"]) else str(tdir) for x in cli_args(paths, out2)] + ["--twin-manifest", str(tm)]
        assert run_cli(argv2) == 0
        res3 = json.loads(out2.read_text(encoding="utf-8"))
        assert res3["secondary"]["twin_fidelity"]["real_minus_twin"] == tw["real_minus_twin"]
        assert any(i["role"] == "twin_manifest" for i in res3["inputs"])


def test_cli_defaults_and_not_evaluable():
    crops, labels, status = synthetic_site(floors=("Kat_1",), n_columns=8, seed=51)
    assert len(EXPECTED["Kat_1"]) == len(EXPECTED["Kat_2"]) == 51
    runs = planted_runs(crops, labels)
    del runs[(S.VLM, 0)]
    sim = {("plain", 0): 0.9, ("plain", 1): 0.9}                             # plain seed 2 is missing
    with scratch() as tmp:
        tmp = Path(tmp)
        paths = write_inputs(tmp, crops, labels, runs, status, sim)
        out = tmp / "s.json"
        t0 = time.perf_counter()
        assert run_cli(cli_args(paths, out)) == 0                            # defaults: B = 10000, seed 0
        assert time.perf_counter() - t0 < 60
        res = json.loads(out.read_text(encoding="utf-8"))
        assert res["settings"]["bootstrap_b"] == 10000 and res["settings"]["bootstrap_seed"] == 0
        assert res["settings"]["floors"] == ["Kat_1", "Kat_2"]
        h1, h2 = res["hypotheses"]["H1"], res["hypotheses"]["H2"]
        assert h1["verdict"] == "not evaluable" and "[2]" in h1["reason"]
        assert h2["verdict"] == "not evaluable" and S.VLM in h2["reason"]
        assert res["models"][S.VLM]["status"] == "not evaluable"
        assert res["differences"][f"clutter-{S.VLM}"]["status"] == "not evaluable"
        assert res["differences"]["clutter-plain"]["status"] == "evaluated"
        assert res["secondary"]["twin_fidelity"]["status"] == "not evaluable"
        assert res["agreement"]["status"] == "not evaluable"
        assert any("no noise crop on Kat_2" in w for w in res["warnings"])
        assert any(f"no file for {S.VLM}" in w for w in res["warnings"])
        assert any("no tour is listed for Kat_2" in w for w in res["warnings"])
        assert "Kat_3" not in res["data"]["per_floor"] and "Kat_3" not in json.dumps(res["secondary"])
        md = out.with_suffix(".md").read_text(encoding="utf-8")
        assert "not evaluable" in md and len(md.splitlines()) <= 40
        # every label excluded: nothing is scored or evaluable, and the result is still written
        write_json(paths["labels"], labels_doc({k: "mixed_unclear" for k in labels}))
        assert run_cli(cli_args(paths, out) + ["--bootstrap-b", "50"]) == 0
        res = json.loads(out.read_text(encoding="utf-8"))
        assert res["data"]["n_scored_columns"] == 0 and res["data"]["classes_present"] == []
        assert res["settings"]["source"] == {"bootstrap_b": "argument", "bootstrap_seed": "default", "floors": "default"}
        assert all(m["status"] == "not evaluable" for m in res["models"].values())
        assert res["hypotheses"]["H1"]["verdict"] == res["hypotheses"]["H2"]["verdict"] == "not evaluable"
        assert res["secondary"]["floor_progress_error"]["status"] == "not evaluable"
        # bad input: a clean error (exit code 2) and nothing written
        write_json(paths["labels"], {**labels_doc(labels), "labeler": "agent"})
        never = tmp / "never.json"
        assert run_cli(cli_args(paths, never)) == 2 and not never.exists() and not never.with_suffix(".md").exists()
        assert raises(SystemExit, run_cli, cli_args(paths, tmp / "x.txt"))
        assert raises(SystemExit, run_cli, cli_args(paths, never) + ["--twin-manifest", str(paths["manifest"])])


# ------------------------------------------------------------------------------------------------ review tests
def score_of(paths, *, variant="noise", b=200, **kwargs):
    """S.score on the files of write_inputs (B small for speed)."""
    return S.score(paths["manifest"], kwargs.pop("preds", paths["preds"]), kwargs.pop("labels", paths["labels"]),
                   paths["tours"], paths["sim"], variant=variant, bootstrap_b=b, **kwargs)


def test_two_variant_manifest_scores_one_variant():
    # the review's case: one v2 manifest holds both variants, but preds/<variant>/ holds only one variant's crops
    noise, labels, status = synthetic_site(seed=81)
    zero = as_variant(noise, "zero")
    perfect = {c.crop_id: labels[(c.floor, c.column_id)] if labels[(c.floor, c.column_id)] in C else SB for c in noise}
    runs_noise = {("plain", s): perfect for s in (0, 1, 2)}
    runs_zero = planted_runs(zero, labels, base=300)
    sim = {("plain", s): 0.9 for s in (0, 1, 2)}
    floors = list(S.FLOORS)
    with scratch() as tmp:
        tmp = Path(tmp)
        paths = write_inputs(tmp, noise + zero, labels, runs_noise, status, sim)
        write_preds(tmp / "preds_zero", runs_zero)
        res = score_of(paths)
        r = res["runs"]["plain_seed0"]
        assert r["macro_f1"] == 1.0 and r["n_missing"] == 0 and r["n_not_in_manifest"] == 0
        assert r["n_scored_crops"] == res["data"]["n_scored_crops"] and res["models"]["plain"]["ci95"] == [1.0, 1.0]
        h1 = res["hypotheses"]["H1"]                                           # sim 0.9 - real 1.0: no gap
        assert h1["verdict"] == "does not hold" and h1["gap_exact"] == "-1/10" and h1["variant"] == "noise"
        assert res["data"]["manifest"]["n_rows_of_other_variant"] == len(zero)
        assert not any("lacks the contract columns" in w for w in res["warnings"])
        # preds/zero scores the zero rows, exactly as the in-memory API on the zero crops
        rz = score_of(paths, variant="zero", preds=tmp / "preds_zero")
        ms = S.summarize_models(S.evaluate(zero, labels, runs_zero, floors, b=200, seed=0))
        assert set(ms.exact) == {"plain", "appearance", "clutter", S.VLM, S.CONSTANT}
        for name, exact in ms.exact.items():
            assert rz["models"][name]["macro_f1_exact"] == str(exact) and rz["models"][name]["ci95"] == ms.table[name]["ci95"]
        assert rz["settings"]["variant_role"].startswith("sensitivity")
        assert S.render_markdown(rz).startswith("# CMP 728 real-crop test: scores, variant zero")
        # the wrong folder for the variant is refused (it would score every crop as missing)
        assert raises(ValueError, score_of, paths, variant="zero")
        assert raises(ValueError, score_of, paths, variant="noise", preds=tmp / "preds_zero")
        assert run_cli(cli_args(paths, tmp / "x.json", "zero")) == 2 and not (tmp / "x.json").exists()
        assert raises(SystemExit, run_cli, cli_args(paths, tmp / "y.json")[2:])     # --variant is required
        assert raises(SystemExit, run_cli, cli_args(paths, tmp / "y.json", "both"))
        assert raises(ValueError, score_of, paths, variant="both")
        # a twin keyed by the real crop ids (no twin manifest) with the same perfect predictions
        write_preds(tmp / "twin", runs_noise)
        tw = score_of(paths, twin_preds_dir=tmp / "twin")["secondary"]["twin_fidelity"]
        assert tw["models"]["plain"]["macro_f1"] == 1.0 and tw["real_minus_twin"]["plain"]["value"] == 0.0
        assert tw["viewpoints"]["n_shared_viewpoints"] == tw["viewpoints"]["n_real_viewpoints"]
        write_preds(tmp / "twin_zero", {("plain", 0): {c.crop_id: CO for c in zero}})
        assert raises(ValueError, score_of, paths, twin_preds_dir=tmp / "twin_zero")
        # a manifest without a row of the chosen variant
        write_manifest(paths["manifest"], noise)
        assert raises(ValueError, score_of, paths, variant="zero", preds=tmp / "preds_zero")


def test_development_labels():
    crops, labels, status = synthetic_site(seed=91)
    runs = planted_runs(crops, labels)
    sim = {(a, s): 0.9 for a in S.ARMS for s in (0, 1, 2)}
    with scratch() as tmp:
        tmp = Path(tmp)
        paths = write_inputs(tmp, crops, labels, runs, status, sim)
        # the layout of dev_labels.py: labeler agent_t3_majority, development_only, crop_counts per item
        items = [{"floor": f, "column_id": c, "time": "2026-11-28T00:00:00+03:00",
                  "crop_counts": {lab: 3} if lab in C else {CO: 1, FW: 2}, "label": lab}
                 for (f, c), lab in sorted(labels.items())]
        mixed = [i["column_id"] for i in items if i["floor"] == "Kat_2" and i["label"] == FW]
        meta = {"labeler": "agent_t3_majority", "pass": 1, "development_only": True, "source": "synthetic",
                "source_sha256": "0" * 64, "script_sha256": "0" * 64, "rule": "synthetic", "n_columns": len(items),
                "mixed_columns": mixed}
        dev, nomixed = tmp / "dev_agent_labels.json", tmp / "dev_agent_labels_nomixed.json"
        write_json(dev, dict(meta, items=items))
        write_json(nomixed, dict(meta, items=[dict(i, label="mixed_unclear") if i["column_id"] in mixed else i
                                              for i in items]))
        out = tmp / "dev.json"
        argv = cli_args(paths, out)
        argv[argv.index("--labels") + 1] = str(dev)
        assert run_cli(argv + ["--bootstrap-b", "300"]) == 0
        res = json.loads(out.read_text(encoding="utf-8"))
        md = out.with_suffix(".md").read_text(encoding="utf-8")
        assert res["development_only"] is True and res["what"].startswith(S.DEV_TAG)
        assert res["label_source"] == {"labeler": "agent_t3_majority", "development_only": True, "tag": S.DEV_TAG,
                                       "pass2_labeler": None}
        assert res["data"]["labels"]["pass1"]["labeler"] == "agent_t3_majority"
        assert res["hypotheses"]["H1"]["labels"] == res["hypotheses"]["H2"]["labels"] == S.DEV_TAG
        assert md.startswith(f"# {S.DEV_TAG}: CMP 728") and "| [development] H1:" in md and "| [development] H2:" in md
        # the same numbers as with the same labels from the user: only the marking differs
        user = score_of(paths, b=300)
        assert user["models"] == res["models"] and not user["development_only"]
        # the nomixed file excludes the mixed columns
        nm = score_of(paths, labels=nomixed, b=300)
        assert nm["development_only"] and nm["data"]["excluded_columns"]["mixed_unclear"] == (
            user["data"]["excluded_columns"]["mixed_unclear"] + len(mixed))
        # refusals: an agent labeler without the flag, a flag that is not a boolean, mixed passes
        bad = tmp / "bad.json"
        for doc in ({**meta, "development_only": False, "items": items},
                    {k: v for k, v in dict(meta, items=items).items() if k != "development_only"},
                    {**meta, "development_only": "true", "items": items}, {**meta, "labeler": "", "items": items}):
            write_json(bad, doc)
            assert raises(ValueError, S.read_labels, bad, 1), doc
        user2, dev2 = tmp / "user_pass2.json", tmp / "dev_pass2.json"
        write_json(user2, labels_doc(labels, 2))
        write_json(dev2, dict(meta, items=items, **{"pass": 2}))
        assert raises(ValueError, score_of, paths, labels=dev, labels_pass2=user2)
        assert raises(ValueError, score_of, paths, labels_pass2=dev2)
        both = score_of(paths, labels=dev, labels_pass2=dev2)
        assert both["agreement"]["all_label_values"]["kappa"] == 1.0 and both["development_only"]


def test_floor_progress_abstaining_is_not_rewarded():
    # the review's example: 10 covered columns, 8 concrete and 2 formwork; 6 concrete columns answered wrongly,
    # 'invalid' or not at all: all three give error |2/10 - 8/10| = 0.6 (before, abstaining gave 0.0)
    labels = {**{("Kat_1", f"K{i}"): CO for i in range(8)}, **{("Kat_1", f"F{i}"): FW for i in range(2)}}
    table = {("Kat_1", "0"): {c: "captured" for _, c in sorted(labels)}}
    by_ftc = {("Kat_1", "0", c): [f"x_{c}"] for _, c in labels}
    right = {f"x_{c}": lab for (_, c), lab in labels.items()}
    for answer in (FW, "invalid", None):
        preds = dict(right)
        for i in range(6):
            if answer is None:
                del preds[f"x_K{i}"]
            else:
                preds[f"x_K{i}"] = answer
        rec = S.floor_progress(table, labels, by_ftc, preds)[("Kat_1", "0")]
        assert rec["error"] == 0.6 and rec["n_columns"] == 10 and rec["reported_concrete_share"] == 0.2, answer
        assert rec["n_without_valid_prediction"] == (0 if answer == FW else 6)
    # a missing or invalid prediction is a vote for "no state": invalid vs concrete is a tie -> concrete weight 1/2
    by2 = {**by_ftc, ("Kat_1", "0", "K0"): ["x_K0", "y_K0"]}
    rec = S.floor_progress(table, labels, by2, {**right, "y_K0": "invalid"})[("Kat_1", "0")]
    assert rec["reported_concrete_share"] == 0.75 and rec["error"] == 0.05 and rec["n_without_valid_prediction"] == 0
    # a covered column without a crop is dropped (model-independent) and counted
    rec = S.floor_progress(table, labels, {k: v for k, v in by_ftc.items() if k[2] != "F0"}, right)[("Kat_1", "0")]
    assert rec["n_without_crops"] == 1 and rec["n_columns"] == 9 and rec["error"] == 0.0


def test_tours_against_the_column_list_and_status():
    k1, k2 = EXPECTED["Kat_1"], EXPECTED["Kat_2"]
    assert k1[0].startswith("1d_") and k2[0].startswith("2d_") and "2d_S9021@23" in k2 and "1d_S9021@42" in k1
    ok = [("Kat_1", "0", c, "captured") for c in k1]
    table = S.check_tours(ok + [("Kat_2", "0", "S9001", "captured")], ["Kat_1"], EXPECTED)   # Kat_2 not evaluated
    assert list(table) == [("Kat_1", "0")]
    for bad in (ok + [("Kat_1", "1", "S9001", "captured")],                  # a bare key, not '1d_S9001'
                ok + [("Kat_1", "1", "2d_S9001", "captured")],               # a Kat_2 id on Kat_1
                ok + [("1d", "1", "1d_S9001", "captured")],                  # a PhD floor code
                ok + [("Kat_3", "0", "3d_S9001", "captured")]):              # Kat_3 is not a real-test floor
        assert raises(ValueError, S.check_tours, bad, ["Kat_1", "Kat_2"], EXPECTED), bad[-1]
    # coverage counts the floor's 51 columns, not the listed ones: a file listing only 5 captured columns gives 5/51
    only5 = S.check_tours([("Kat_1", "0", c, "captured") for c in k1[:5]], ["Kat_1"], EXPECTED)
    cov = S.coverage_summary(only5, ["Kat_1"], EXPECTED)
    assert cov["per_floor"]["Kat_1"]["per_tour"]["0"]["coverage"] == 5 / 51
    assert cov["per_floor"]["Kat_1"]["per_tour"]["0"]["status_counts"]["not_listed"] == 46
    # crops of columns that timed out: excluded from every metric and counted
    crops, labels, status = synthetic_site(seed=17, timeout_crops=True)
    runs = planted_runs(crops, labels)
    st = {(f, t, c): s for f, t, c, s in status}
    captured = [c for c in crops if st[(c.floor, c.tour, c.column_id)] == "captured"]
    n_timeout = len(crops) - len(captured)
    assert n_timeout > 0
    sim = {("plain", s): 0.9 for s in (0, 1, 2)}
    with scratch() as tmp:
        tmp = Path(tmp)
        paths = write_inputs(tmp, crops, labels, runs, status, sim)
        res = score_of(paths)
        assert sum(res["data"]["manifest"]["n_excluded_not_captured"].values()) == n_timeout
        assert res["data"]["manifest"]["n_excluded_not_captured"]["timeout"] == n_timeout
        assert any("not captured in their tour" in w for w in res["warnings"])
        ms = S.summarize_models(S.evaluate(captured, labels, runs, list(S.FLOORS), b=200, seed=0))
        assert all(res["models"][m]["macro_f1_exact"] == str(v) for m, v in ms.exact.items())
        assert all(r["n_not_in_manifest"] == 0 for r in res["runs"].values())
        # structural mismatches are errors
        for edit in (lambda rows: [r for r in rows if r[1] != "2"],                      # a tour is missing
                     lambda rows: [r for r in rows if (r[0], r[1], r[2]) != (captured[0].floor, captured[0].tour,
                                                                             captured[0].column_id)]):  # a column
            write_json(paths["tours"], tours_doc(edit(status)))
            assert raises(ValueError, score_of, paths)
        write_json(paths["tours"], tours_doc(status))
        for bad_crop in (S.Crop("noise_x1", "1d", "0", k1[0], "noise"), S.Crop("noise_x2", "Kat_1", "0", "S9001", "noise"),
                         S.Crop("noise_x3", "Kat_3", "0", k1[0], "noise")):
            write_manifest(paths["manifest"], crops + [bad_crop])
            assert raises(ValueError, score_of, paths), bad_crop
        # an evaluated floor with crops and no tour
        write_manifest(paths["manifest"], crops)
        write_json(paths["tours"], tours_doc([r for r in status if r[0] == "Kat_1"]))
        assert raises(ValueError, score_of, paths)
        assert score_of(paths, floors=["Kat_1"])["settings"]["floors"] == ["Kat_1"]       # Kat_2 not evaluated


def test_constant_baseline_and_no_labels_in_output():
    crops, labels, status = synthetic_site(seed=23)
    runs = planted_runs(crops, labels)
    del runs[(S.CONSTANT, 0)]
    sim = {("plain", s): 0.9 for s in (0, 1, 2)}
    with scratch() as tmp:
        tmp = Path(tmp)
        paths = write_inputs(tmp, crops, labels, runs, status, sim)
        res = score_of(paths)
        assert res["settings"]["constant_concrete"] == "built by the scorer"
        assert res["runs"][f"{S.CONSTANT}_seed0"]["file"] is None
        m = res["models"][S.CONSTANT]
        ref = S.evaluate(crops, labels, {(S.CONSTANT, 0): S.constant_run(crops)}, list(S.FLOORS), b=200, seed=0)
        assert m["complete"] and m["macro_f1_exact"] == str(ref.runs[(S.CONSTANT, 0)]["macro_f1"])
        assert any("built D10's run" in w for w in res["warnings"])
        # a constant file that is not constant is refused
        bad = dict(S.constant_run(crops))
        bad[crops[0].crop_id] = FW
        write_preds(paths["preds"], {(S.CONSTANT, 0): bad})
        assert raises(ValueError, score_of, paths)
        write_preds(paths["preds"], {(S.CONSTANT, 0): {c.crop_id: "2" for c in crops}})   # index 2 is concrete
        assert score_of(paths)["settings"]["constant_concrete"] == "file"
        # D11: the per-column table carries no label
        table = res["data"]["scored_column_table"]
        assert table and all(len(row) == 3 and not set(map(str, row)) & set(S.LABEL_VALUES) for row in table)


# ------------------------------------------------------------------------------------------------ runner
def main() -> int:
    if not __debug__:
        print("run without -O: the tests are plain asserts")
        return 1
    DEV.mkdir(parents=True, exist_ok=True)
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failed = 0
    start = time.perf_counter()
    for name, fn in tests:
        t = time.perf_counter()
        try:
            fn()
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
        else:
            print(f"ok   {name} ({time.perf_counter() - t:.1f} s)")
    print(f"{len(tests) - failed} passed, {failed} failed, {time.perf_counter() - start:.1f} s")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
