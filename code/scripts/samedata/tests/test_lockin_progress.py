"""Tests of scripts/samedata/lockin_progress.py (lock-in protocol v1, Section 3), on synthetic inputs only.

CPU, seconds. Files are written only under pytest's tmp_path; no real crop, label or map is read.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import lockin_progress as LP  # noqa: E402

DOK, KAL, FIL = LP.CLASSES


# ----------------------------------------------------------------------------------------------- rules
def test_truth_majority_tie_and_left_out_labels():
    rows = [{"code": c, "element": e} for c, e in (("c1", "e1"), ("c2", "e1"), ("c3", "e1"), ("c4", "e2"),
                                                    ("c5", "e2"), ("c6", "e3"), ("c7", "e3"), ("c8", "e4"),
                                                    ("c9", "e4"))]
    lab = {"c1": DOK, "c2": DOK, "c3": KAL, "c4": KAL, "c5": FIL, "c6": "belirsiz", "c7": "hatali", "c8": FIL,
           "c9": "belirsiz"}
    truth, crops, info = LP.element_truth(rows, lab)
    assert truth == {"e1": DOK, "e4": FIL}
    assert crops["e4"] == ["c8"]                       # the belirsiz crop is no part of the element
    assert info["tied_elements"] == ["e2"] and info["unlabelled_elements"] == ["e3"]
    assert (info["elements_in_rows"], info["with_scored_crops"], info["kept"], info["scored_crops"]) == (4, 3, 2, 6)


def test_prediction_is_argmax_of_mean_not_a_vote():
    crops = {"e1": ["a", "b", "c"], "e2": ["d", "e"], "e3": ["f"], "e4": ["g", "h"]}
    probs = {"a": [0.9, 0.1, 0.0], "b": [0.4, 0.6, 0.0], "c": [0.4, 0.6, 0.0],    # vote kalipta, mean dokulmus
             "e": [0.0, 0.0, 1.0],                                               # d missing
             "f": [0.0, 0.0, 0.0],                                               # no answer
             "g": [1.0, 0.0, 0.0], "h": [0.0, 1.0, 0.0]}                         # a tie in the mean
    pred, cnt, tied = LP.element_pred(crops, probs, ["e1", "e2", "e3", "e4"])
    assert pred == {"e1": DOK, "e2": FIL, "e3": None, "e4": None}         # a tie gives no prediction (R4)
    assert cnt == {"pred_ties": 1, "no_prediction": 1, "crops_missing": 2}
    assert tied == {"e4": [DOK, KAL]}


def test_one_hot_elements_tie_is_wrong_not_the_first_class():
    oh = {k: [float(k == c) for c in LP.CLASSES] for k in LP.CLASSES}
    crops = {"e1": ["a1", "a2"], "e2": ["b1", "b2", "b3"], "e3": ["c1", "c2", "c3", "c4"], "e4": ["d1"]}
    probs = {"a1": oh[DOK], "a2": oh[KAL],                                  # 1-1: tie
             "b1": oh[DOK], "b2": oh[KAL], "b3": oh[KAL],                   # 1-2: kalipta
             "c1": oh[DOK], "c2": oh[DOK], "c3": oh[FIL], "c4": oh[FIL],    # 2-2: tie
             "d1": oh[FIL]}
    truth = {"e1": DOK, "e2": KAL, "e3": FIL, "e4": FIL}
    els = ["e1", "e2", "e3", "e4"]
    pred, cnt, tied = LP.element_pred(crops, probs, els)
    assert pred == {"e1": None, "e2": KAL, "e3": None, "e4": FIL}
    assert tied == {"e1": [DOK, KAL], "e3": [DOK, FIL]} and cnt["pred_ties"] == 2 and cnt["no_prediction"] == 0
    assert LP.tie_counts(truth, tied) == {"ties_first_class_correct": 1, "ties_truth_among_tied": 2}
    r = LP.progress(truth, pred, els)
    assert r["accuracy"] == 0.5 and r["pred_counts"] == {DOK: 0, KAL: 1, FIL: 1}   # tied elements add no share
    assert r["abs_diff_pp"] == {DOK: 25.0, KAL: 0.0, FIL: 25.0}
    assert r["progress_error_pp"] == round(50 / 3, 3)
    # a single-class storey: a tie counts wrong whatever the class order (the old rule scored all-dokulmus ties right)
    pred1, _, tied1 = LP.element_pred({"x": ["a1", "a2"]}, probs, ["x"])
    assert LP.progress({"x": DOK}, pred1, ["x"])["accuracy"] == 0.0
    assert LP.tie_counts({"x": DOK}, tied1)["ties_first_class_correct"] == 1


def test_pred_crops_all_uses_every_crop_and_no_label():
    rows = [{"code": c, "element": e} for c, e in (("c1", "e1"), ("c2", "e1"), ("c3", "e1"), ("c4", "e2"))]
    lab = {"c1": DOK, "c2": "hatali", "c4": "belirsiz"}                   # c3 has no answer at all
    truth, scored, info = LP.element_truth(rows, lab)
    assert truth == {"e1": DOK} and scored == {"e1": ["c1"]}
    assert LP.prediction_crops(rows, scored, "scored") == {"e1": ["c1"]}
    every = LP.prediction_crops(rows, {}, "all")                           # no label and no scored crop needed
    assert every == {"e1": ["c1", "c2", "c3"], "e2": ["c4"]}
    probs = {"c1": [0.6, 0.4, 0.0], "c2": [0.0, 1.0, 0.0], "c3": [0.0, 1.0, 0.0], "c4": [0.0, 0.0, 1.0]}
    p_scored = LP.element_pred(LP.prediction_crops(rows, scored, "scored"), probs, ["e1"])[0]
    p_all = LP.element_pred(every, probs, ["e1"])[0]
    assert p_scored == {"e1": DOK} and p_all == {"e1": KAL}                # mean (0.2, 0.8, 0) over all three crops
    with pytest.raises(ValueError):
        LP.prediction_crops(rows, scored, "hatali_out")


def test_progress_error_and_accuracy_by_hand():
    truth = {"a": DOK, "b": DOK, "c": KAL, "d": FIL}
    pred = {"a": DOK, "b": KAL, "c": KAL, "d": None}
    r = LP.progress(truth, pred, ["a", "b", "c", "d"])
    assert r["true_shares"] == {DOK: 0.5, KAL: 0.25, FIL: 0.25}
    assert r["pred_shares"] == {DOK: 0.25, KAL: 0.5, FIL: 0.0}       # the element without a prediction adds nothing
    assert r["abs_diff_pp"] == {DOK: 25.0, KAL: 25.0, FIL: 25.0}
    assert r["progress_error_pp"] == 25.0 and r["accuracy"] == 0.5 and r["correct"] == 2 and r["_err"] == 25.0
    assert LP.progress(truth, {}, [])["accuracy"] is None


def test_errors_can_cancel_in_shares_but_not_in_accuracy():
    truth = {"a": DOK, "b": KAL}
    r = LP.progress(truth, {"a": KAL, "b": DOK}, ["a", "b"])
    assert r["progress_error_pp"] == 0.0 and r["accuracy"] == 0.0


def test_bootstrap_is_seeded_and_brackets_the_estimate():
    d1, d2 = LP.boot_draws([5, 4]), LP.boot_draws([5, 4])
    assert all(np.array_equal(a, b) for a, b in zip(d1, d2)) and d1[0].shape == (LP.BOOT, 5)
    truth = {e: c for e, c in zip("abcde", (DOK, DOK, KAL, FIL, KAL))}
    pred = {"a": DOK, "b": KAL, "c": KAL, "d": FIL, "e": DOK}
    T, P = LP.onehots(truth, pred, list("abcde"))
    acc, err = LP.boot_stats(T, P, d1[0])
    r = LP.progress(truth, pred, list("abcde"))
    lo, hi = LP.ci(acc)
    assert lo <= r["accuracy"] <= hi
    T2, P2 = LP.onehots(truth, truth, list("abcde"))
    acc2, err2 = LP.boot_stats(T2, P2, d1[0])
    assert LP.ci(acc2) == [1.0, 1.0] and LP.ci(err2) == [0.0, 0.0]


def test_pooled_is_the_mean_of_storeys_and_needs_every_storey():
    per = {"t1": {"accuracy": 0.5, "progress_error_pp": 10.0, "n_elements": 10, "correct": 5},
           "t2": {"accuracy": 1.0, "progress_error_pp": 0.0, "n_elements": 30, "correct": 30}}
    p = LP.pooled(per, ["t1", "t2"], {})
    assert p["accuracy"] == 0.75 and p["progress_error_pp"] == 5.0
    assert p["accuracy_element_weighted"] == 0.875 and "accuracy_ci_boot" not in p
    assert LP.pooled({"t1": per["t1"]}, ["t1", "t2"], {}) is None
    exact = {t: {"accuracy": round(k / n, 4), "progress_error_pp": 0.0, "n_elements": n, "correct": k}
             for t, k, n in (("a", 38, 39), ("b", 33, 34), ("c", 46, 46))}
    assert LP.pooled(exact, ["a", "b", "c"], {})["accuracy"] == 0.9816    # not the mean of rounded values, 0.9817


def test_best_of_family_tie_breaks():
    def m(arm, acc, err, var="window", src="scorer"):
        return {"variant": var, "family": "dino", "arm": arm, "source": src,
                "pooled": {"accuracy": acc, "progress_error_pp": err}}
    models = [m("browser", 0.8, 5.0), m("sim25d", 0.8, 5.0), m("isaac_even", 0.8, 4.0), m("isaac_single", 0.9, 9.0,
              var="mask"), m("isaac_varied", 0.95, 1.0, src="extra")]
    assert LP.best_of_family(models, "dino")["arm"] == "isaac_even"
    models[2]["pooled"]["progress_error_pp"] = 5.0
    assert LP.best_of_family(models, "dino")["arm"] == "sim25d"      # arm order breaks the last tie
    assert LP.best_of_family(models, "jepa") is None


def test_user_text_has_no_codes():
    assert LP.arm_tr("isaac_varied_nosite") == "Isaac Sim, çeşitli ışık, şantiye öğeleri yok"
    assert LP.arm_tr("sim25d") == "2,5-B" and LP.arm_tr("browser_nosite") == "Tarayıcı, şantiye öğeleri yok"
    assert LP.tr_num(3.25, 1) in ("3,2", "3,3")
    for s in list(LP.FAMILY_TR.values()) + list(LP.CLASS_TR.values()):
        assert "\u2013" not in s and "\u2014" not in s


# ----------------------------------------------------------------------------------------------- files, end to end
def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(json.dumps(obj).encode("utf-8"))


def _fake_root(tmp_path):
    root = tmp_path / "realtest"
    for k, t in enumerate(("t1", "t2")):
        rows = [{"code": f"{t}c{i}", "element": f"{t}e{i // 2}"} for i in range(6)]
        _write(str(root / t / "rows.json"), {"storey": k + 1, "plan": "P", "rows": rows})
        labs = [DOK, DOK, KAL, KAL, FIL, "hatali"]
        lines = [json.dumps({"code": f"{t}c0", "label": FIL})]             # replaced by the later answer
        lines += [json.dumps({"code": f"{t}c{i}", "label": v}) for i, v in enumerate(labs)]
        with open(root / t / "answers.jsonl", "wb") as fh:
            fh.write(("\n".join(lines) + "\n").encode("utf-8"))
        crop_class = (DOK, DOK, KAL, KAL, FIL, FIL)
        good = {f"{t}c{i}": [float(k == crop_class[i]) for k in LP.CLASSES] for i in range(6)}
        bad = {c: [1.0, 0.0, 0.0] for c in good}
        _write(str(root / t / "pred3_dino.json"), {"classes": list(LP.CLASSES), "pred": {"sim25d": good,
                                                                                    "browser": bad}})
        _write(str(root / f"{t}_mask" / "pred3_dino_mask.json"), {"classes": list(LP.CLASSES),
                                                                 "pred": {"sim25d": bad}})
        if t == "t1":                                                        # an extra file on one storey only
            _write(str(root / t / "pred3_zs_qwen.json"), {"pred": {"qwen": good}})
        _write(str(root / f"{t}_mask" / "pred3_zs_qwen_mask.json"), {"classes": list(LP.CLASSES),
                                                                    "pred": {"qwen": good}})
    return root


def test_main_end_to_end_and_no_overwrite(tmp_path):
    root = _fake_root(tmp_path)
    out = tmp_path / "lockin"
    args = ["--tests", "t1,t2", "--root", str(root), "--out-dir", str(out), "--no-maps", "--no-log", "--extra"]
    assert LP.main(args) == 0
    js = json.load(open(out / "progress_s123.json", encoding="utf-8"))
    assert js["storeys"]["t1"]["kept"] == 3 and js["storeys"]["t1"]["truth"] == [DOK, KAL, FIL]
    assert js["storeys"]["t1"]["scored_crops"] == 5
    by = {m["id"]: m for m in js["models"]}
    assert by["window/dino/sim25d"]["pooled"]["accuracy"] == 1.0
    assert by["window/dino/sim25d"]["pooled"]["progress_error_pp"] == 0.0
    assert all(not k.startswith("_") for m in js["models"] for v in m["per_storey"].values() for k in v)
    b = by["window/dino/browser"]
    assert b["pooled"]["accuracy"] == round(1 / 3, 4)
    assert b["per_storey"]["t1"]["progress_error_pp"] == round(100 * (2 / 3 + 1 / 3 + 1 / 3) / 3, 3)
    assert by["window/constant/always_kalipta"]["pooled"]["accuracy"] == round(1 / 3, 4)
    assert by["window/zs_qwen/qwen"]["pooled"] is None                     # one storey only
    assert by["window/zs_qwen/qwen"]["flags"]                               # no 'classes' in the file
    assert by["mask/zs_qwen/qwen"]["pooled"]["accuracy"] == 1.0             # the _mask suffix is stripped
    assert js["best_window_arm_per_family"]["dino"] == "window/dino/sim25d"
    assert js["best_window_arm_per_family"]["vlm"] is None
    raw = open(out / "progress_s123.json", "rb").read()
    assert b"\r" not in raw
    with pytest.raises(SystemExit):
        LP.main(args)


def test_without_extra_only_scorer_files_and_constants(tmp_path):
    root = _fake_root(tmp_path)
    out = tmp_path / "lockin"
    LP.main(["--tests", "t1,t2", "--root", str(root), "--out-dir", str(out), "--no-maps", "--no-log"])
    js = json.load(open(out / "progress_s123.json", encoding="utf-8"))
    assert {m["source"] for m in js["models"]} == {"scorer", "baseline"}
    assert len(js["models"]) == 2 + 1 + 3


def test_main_pred_crops_and_tie_fields_end_to_end(tmp_path):
    root = _fake_root(tmp_path)
    oh = {k: [float(k == c) for c in LP.CLASSES] for k in LP.CLASSES}
    for t in ("t1", "t2"):
        # element e2 = c4 (filiz) + c5 (hatali); the hatali crop pulls the mean over all crops to kalipta
        jp = {f"{t}c{i}": v for i, v in enumerate((oh[DOK], oh[DOK], oh[KAL], oh[KAL], [0.0, 0.4, 0.6],
                                                   [0.0, 1.0, 0.0]))}
        _write(str(root / t / "pred3_jepa.json"), {"classes": list(LP.CLASSES), "pred": {"browser": jp}})
        # one-hot model: e0 splits 1-1 (a tie, truth dokulmus); the hatali crop has no answer
        zs = {f"{t}c{i}": v for i, v in enumerate((oh[DOK], oh[KAL], oh[KAL], oh[KAL], oh[FIL], [0.0] * 3))}
        _write(str(root / t / "pred3_zs.json"), {"classes": list(LP.CLASSES), "pred": {"q7": zs}})
    out = tmp_path / "lockin"
    base = ["--tests", "t1,t2", "--root", str(root), "--out-dir", str(out), "--no-maps", "--no-log", "--extra"]
    LP.main(base)
    LP.main(base + ["--pred-crops", "all", "--out", "progress_all"])
    sc = json.load(open(out / "progress_s123.json", encoding="utf-8"))
    al = json.load(open(out / "progress_all.json", encoding="utf-8"))
    assert (sc["pred_crops"], al["pred_crops"], sc["format"]) == ("scored", "all", "lockin-progress/2")
    assert sc["storeys"]["t1"]["pred_crops_used"] == 5 and al["storeys"]["t1"]["pred_crops_used"] == 6
    assert sc["storeys"]["t1"]["truth"] == al["storeys"]["t1"]["truth"]      # the truth does not move
    s_by, a_by = ({m["id"]: m for m in js["models"]} for js in (sc, al))
    assert s_by["window/jepa/browser"]["pooled"]["accuracy"] == 1.0
    assert a_by["window/jepa/browser"]["pooled"]["accuracy"] == round(2 / 3, 4)
    for by in (s_by, a_by):
        q = by["window/zs/q7"]
        assert q["pooled"]["accuracy"] == round(2 / 3, 4)                    # the tie counts wrong
        assert q["pooled"]["accuracy_ties_to_first"] == 1.0                  # the old rule would score it right
        assert q["pooled"]["pred_ties_total"] == 2 and q["pooled"]["ties_first_class_correct_total"] == 2
        assert q["per_storey"]["t1"]["pred"][0] is None and q["per_storey"]["t1"]["pred_counts"][DOK] == 0
    assert s_by["window/zs/q7"]["per_storey"]["t1"]["crops_missing"] == 0
    assert a_by["window/zs/q7"]["per_storey"]["t1"]["crops_missing"] == 1      # the hatali crop, all-zero


def test_classes_mismatch_is_refused(tmp_path):
    root = _fake_root(tmp_path)
    _write(str(root / "t2" / "pred3_jepa.json"), {"classes": [KAL, DOK, FIL], "pred": {"sim25d": {}}})
    with pytest.raises(SystemExit):
        LP.discover(str(root), ["t1", "t2"], False)


# ----------------------------------------------------------------------------------------------- maps
class _Grid:
    def __init__(self):
        self.origin, self.res, self.shape = np.array([0.0, 0.0]), 0.1, (60, 100)
        self.occ = np.zeros(self.shape, bool)
        self.occ[:5], self.occ[-5:], self.occ[:, :5], self.occ[:, -5:] = True, True, True, True


def _square(x, y, s=0.5):
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], float)


def test_render_map_pixels(tmp_path):
    geo = {"grid": _Grid(), "els": {"e1": _square(2, 2), "e2": _square(5, 2), "e3": _square(8, 4),
                                    "e4": _square(2, 4.5)}}
    truth = {"e1": DOK, "e2": KAL}
    t_png = LP.render_map(geo, truth, None, ["e3"], "1. kat", "deneme")
    ok_png = LP.render_map(geo, truth, {"e1": DOK, "e2": KAL}, ["e3"], "1. kat", "deneme")
    bad_png = LP.render_map(geo, truth, {"e1": DOK, "e2": FIL}, ["e3"], "1. kat", "deneme")
    t, ok, bad = LP.png_stats(t_png), LP.png_stats(ok_png), LP.png_stats(bad_png)
    assert t_png[:8] == b"\x89PNG\r\n\x1a\n"
    assert t["black"] == 0                                  # no cross, no cross in the legend
    assert ok["black"] > 0 and bad["black"] > ok["black"]   # the legend's cross, then the wrong element's cross
    assert bad[FIL] > ok[FIL] and bad[KAL] < ok[KAL]        # the fill follows the prediction
    assert t[DOK] > 0 and t[KAL] > 0
    none = LP.png_stats(LP.render_map(geo, truth, {"e1": DOK, "e2": None}, ["e3"], "1. kat", "deneme"))
    assert none["black"] > ok["black"] and none[KAL] < ok[KAL]  # a tied element: white fill and a cross
    LP.write_bytes(str(tmp_path / "m" / "a.png"), t_png)
    with pytest.raises(FileExistsError):
        LP.write_bytes(str(tmp_path / "m" / "a.png"), t_png)
