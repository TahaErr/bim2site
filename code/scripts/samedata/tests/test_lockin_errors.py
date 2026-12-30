"""Tests of scripts/samedata/lockin_errors.py (lock-in addendum A, Section 8), on synthetic inputs only.

CPU, seconds. Files are written only under pytest's tmp_path; no real crop, label, registration or image is read.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import lockin_errors as LE  # noqa: E402
import realtest_score3 as S  # noqa: E402

DOK, KAL, FIL = LE.CLASSES


# ----------------------------------------------------------------------------------------------- covariates
def test_element_kind_from_ifc_class_and_section():
    assert LE.element_kind("IfcWallStandardCase", "Basic Wall:25") == "wall"
    assert LE.element_kind("IfcColumn", "M_Rectangular Column:180x30") == "wall"      # 6 > 4
    assert LE.element_kind("IfcColumn", "M_Rectangular Column:80x40") == "column"
    assert LE.element_kind("IfcColumn", "M_Rectangular Column:60x60") == "column"
    assert LE.element_kind("IfcColumn", "M_Rectangular Column:100x25") == "column"    # exactly 4: still a column
    assert LE.element_kind("IfcColumn", "M_Rectangular Column:25x101") == "wall"      # order of the sides is free
    with pytest.raises(SystemExit):
        LE.element_kind("IfcBeam", "B:30x60")
    with pytest.raises(SystemExit):
        LE.element_kind("IfcColumn", "Round Column:D50")


def test_geometry_by_hand():
    wh = (1920, 1080)
    win = [-120, -100, 480, 700]                     # 600 x 800 = 480,000; inside the frame 480 x 700 = 336,000
    box = [100.0, -50.0, 300.0, 1200.0]              # reaches above and below the frame
    g = LE.geometry(box, win, wh)
    assert g["clip_share"] == pytest.approx(1 - 336000 / 480000)
    assert g["box_height_px"] == pytest.approx(1080.0)
    assert g["box_height_px_unclipped"] == pytest.approx(1250.0)
    # box inside the clipped window: x 100-300, y 0-700 -> 200 x 700
    assert g["box_share"] == pytest.approx(200 * 700 / 336000)
    # box inside the unclipped window: x 100-300, y -50-700 -> 200 x 750
    assert g["box_share_unclipped"] == pytest.approx(200 * 750 / 480000)
    g0 = LE.geometry([10, 10, 20, 50], [0, 0, 30, 40], wh)
    assert g0["clip_share"] == 0.0 and g0["box_height_px"] == 40.0
    with pytest.raises(SystemExit):
        LE.geometry([0, 0, 1, 1], [-50, -50, -10, -10], wh)


def test_quartile_bins_ties_edges_and_empty_bins():
    x = [0.0] * 6 + [1, 2, 3, 4, 5, 6]                         # quartiles 0, 0.5, 3.25
    idx, edges = LE.quartile_bins(x)
    assert edges == pytest.approx([0.0, 0.5, 3.25])
    assert idx.tolist() == [0] * 6 + [1, 1, 1, 2, 2, 2]        # the bin (0, 0.5] is empty and dropped
    y = np.arange(1, 9, dtype=float)                           # quartiles 2.75, 4.5, 6.25
    idx, edges = LE.quartile_bins(y)
    assert edges == pytest.approx([2.75, 4.5, 6.25])
    assert idx.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    z = np.array([1.0, 2.0, 2.0, 2.0, 2.0, 3.0])               # all quartiles 2.0: values at the edge go low
    idx, edges = LE.quartile_bins(z)
    assert edges == [2.0] and idx.tolist() == [0, 0, 0, 0, 0, 1]
    c = np.array([5.0] * 8)                                    # constant: one bin, the empty one is dropped
    idx, _ = LE.quartile_bins(c)
    assert idx.tolist() == [0] * 8


def test_boot_mean_ci_is_seeded_and_brackets_the_mean():
    v = np.r_[np.zeros(30), np.ones(10)]
    a, b = LE.boot_mean_ci(v, 500), LE.boot_mean_ci(v, 500)
    assert a == b and a[0] < 0.25 < a[1]
    assert LE.boot_mean_ci(np.zeros(5), 100) == [0.0, 0.0]


def test_labels_are_turkish_without_codes():
    assert LE.bin_label("distance_m", 1.53, 3.14) == "1,5-3,1"
    assert LE.bin_label("clip_share", 0.0, 0.0) == "0"
    assert LE.bin_label("box_share", 0.123, 0.456) == "12-46"
    assert LE.level_label("storey", 2) == "2. kat" and LE.level_label("kind", "wall") == "Perde"
    assert LE.level_label("true_class", KAL) == "Kalıpta"


# ----------------------------------------------------------------------------------------------- errors
def _models(rows):
    return [{"variant": "window", "family": "dino", "arm": a, "balanced_accuracy": b, "accuracy": c, "macro_f1": d,
             "n": 10} for a, b, c, d in rows] + [{"variant": "mask", "family": "dino", "arm": "browser",
                                                  "balanced_accuracy": 1.0, "accuracy": 1.0, "macro_f1": 1.0}]


def test_best_arm_tie_breaks():
    m = _models([("sim25d", 0.9, 0.8, 0.7), ("browser", 0.9, 0.85, 0.6), ("isaac_even", 0.8, 0.99, 0.99)])
    assert LE.best_arm(m, "dino")["arm"] == "browser"           # equal balanced accuracy: higher accuracy
    m = _models([("browser", 0.9, 0.8, 0.7), ("sim25d", 0.9, 0.8, 0.75)])
    assert LE.best_arm(m, "dino")["arm"] == "sim25d"            # then macro F1
    m = _models([("browser", 0.9, 0.8, 0.7), ("sim25d", 0.9, 0.8, 0.7)])
    assert LE.best_arm(m, "dino")["arm"] == "sim25d"            # then the arm order (sim25d first)
    with pytest.raises(SystemExit):
        LE.best_arm(m, "vlm")


# ----------------------------------------------------------------------------------------------- regression
def _newton(X, y, C=1.0, it=60):
    """Penalised logistic regression by Newton steps; intercept not penalised (sklearn's lbfgs objective)."""
    X1 = np.c_[np.ones(len(X)), X]
    th = np.zeros(X1.shape[1])
    pen = np.r_[0.0, np.ones(X.shape[1])]
    for _ in range(it):
        p = 1 / (1 + np.exp(-X1 @ th))
        g = C * X1.T @ (p - y) + pen * th
        H = C * (X1 * (p * (1 - p))[:, None]).T @ X1 + np.diag(pen)
        th = th - np.linalg.solve(H, g)
    return th


def test_logit_matches_a_hand_newton_solver():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((200, 4))
    y = (rng.random(200) < 1 / (1 + np.exp(-(-1.0 + 1.5 * X[:, 0] - 0.7 * X[:, 2])))).astype(int)
    b0, coef, it = LE.fit_logit(X, y)
    th = _newton(X, y)
    assert b0 == pytest.approx(th[0], abs=1e-4)
    assert coef == pytest.approx(th[1:], abs=1e-4)
    assert it < LE.MAX_ITER


def _crop(i, storey, kind, cls, rng):
    return {"test": f"t{storey}", "code": f"c{i}", "storey": storey, "kind": kind, "true_class": cls,
            "distance_m": float(rng.uniform(1.5, 12)), "box_height_px": float(rng.uniform(100, 1080)),
            "box_share": float(rng.uniform(0.05, 0.6)), "clip_share": float(rng.choice([0.0, 0.0, 0.2, 0.4]))}


def test_design_standardise_and_constant_column():
    rng = np.random.default_rng(0)
    crops = [_crop(i, 1 + i % 3, "wall" if i % 4 == 0 else "column", (DOK, KAL, FIL)[i % 3], rng) for i in range(30)]
    X, names, z = LE.design(crops)
    assert names == ["distance_m", "box_height_px", "box_share", "clip_share", "wall", "storey_2", "storey_3"]
    assert z == [True] * 5 + [False] * 2
    Xs, mean, sd, const = LE.standardise(X, z)
    assert np.allclose(Xs[:, :5].mean(0), 0) and np.allclose(Xs[:, :5].std(0), 1) and const == []
    assert np.array_equal(Xs[:, 5:], X[:, 5:])                      # storey indicators stay 0/1
    X2, names2, _ = LE.design(crops, with_kalipta=True)
    assert names2[5] == "kalipta" and X2[:, 5].sum() == 10
    for c in crops:
        c["clip_share"] = 0.0
    Xs, _, _, const = LE.standardise(LE.design(crops)[0], z)
    assert const == [3] and np.all(Xs[:, 3] == 0)


def test_regression_bootstrap_is_shared_and_reported():
    rng = np.random.default_rng(1)
    crops = [_crop(i, 1 + i % 3, "wall" if i % 3 == 0 else "column", (DOK, KAL, FIL)[i % 3], rng)
             for i in range(150)]
    d = np.array([c["distance_m"] for c in crops])
    a = {"dino": (rng.random(150) < 1 / (1 + np.exp(-(d - 9)))).astype(int),
         "jepa": (rng.random(150) < 0.3).astype(int), "vlm": np.zeros(150, int)}
    a["vlm"][:2] = 1                                                 # 2 errors: many resamples have none
    idx = np.random.default_rng(0).integers(0, 150, (120, 150))
    r = LE.regression(crops, a, False, idx)
    dino = r["per_family"]["dino"]
    assert dino["coefficients"]["distance_m"]["coef"] > 0
    assert dino["coefficients"]["distance_m"]["ci_excludes_0"]
    assert dino["boot_used"] + dino["boot_skipped_one_outcome"] == 120
    c = dino["coefficients"]["distance_m"]
    assert c["ci"][0] <= c["coef"] <= c["ci"][1]
    assert c["coef_per_unit"] == pytest.approx(c["coef"] / r["standardisation"]["distance_m"]["sd"], rel=1e-3)
    assert r["per_family"]["vlm"]["boot_skipped_one_outcome"] > 0
    assert r["features"][-2:] == ["storey_2", "storey_3"]
    a["vlm"][:] = 0
    assert LE.regression(crops, a, False, idx)["per_family"]["vlm"]["fit"] is None


# ----------------------------------------------------------------------------------------------- registration
def test_compare_registration_tolerances():
    crops = [{"test": "t1", "code": "c1", "distance_m": 3.21, "_box": [10.0, 20.0, 30.0, 40.0],
              "_window": [0, 0, 60, 80], "ifc_class": "IfcColumn", "type": "M_Rectangular Column:80x40"}]
    good = {("t1", "c1"): {"distance_m": 3.2149, "box": [10.04, 19.96, 30.0, 40.0], "window": [0, 0, 60, 80],
                           "ifc_class": "IfcColumn", "type": "M_Rectangular Column:80x40", "status": "ok"}}
    r = LE.compare_registration(crops, good)
    assert r["ran"] and r["windows_equal"] == 1 and r["max_box_diff_px"] == pytest.approx(0.04)
    for key, val in (("distance_m", 3.22), ("box", [10.1, 20, 30, 40]), ("window", [1, 0, 61, 80]),
                     ("type", "Basic Wall:25"), ("box", None)):
        bad = {k: dict(v) for k, v in good.items()}
        bad[("t1", "c1")][key] = val
        with pytest.raises(SystemExit):
            LE.compare_registration(crops, bad)
    with pytest.raises(SystemExit):
        LE.compare_registration(crops, {})


# ----------------------------------------------------------------------------------------------- end to end
def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(json.dumps(obj).encode("utf-8"))


def _fake_root(tmp_path, n=40):
    """Three storeys of n crops; labels as on the real test (1: dokulmus, 2: dokulmus/kalipta, 3: filiz) plus a
    few hatali; ten arms per family whose answers are wrong more often far away."""
    rng = np.random.default_rng(7)
    root = tmp_path / "realtest"
    truth = {}
    for s in (1, 2, 3):
        t = f"t{s}"
        rows, lines = [], []
        for i in range(n):
            code = f"T{s}{i:03d}"
            kind = rng.integers(0, 3)
            typ = ("M_Rectangular Column:80x40", "M_Rectangular Column:180x30", "Basic Wall:25")[kind]
            cls = "IfcWallStandardCase" if kind == 2 else "IfcColumn"
            x0 = float(rng.uniform(-200, 1700))
            w = float(rng.uniform(150, 600))
            win = [int(x0), 0, int(x0 + w), int(w * 4 / 3)]
            box = [x0 + w / 3, 50.0, x0 + 2 * w / 3, float(rng.uniform(300, 1200))]
            r = {"code": code, "storey": s, "clip": "clipA", "frame": f"f_{i}.jpg", "element": f"e{s}{i % 7}",
                 "type": typ, "class": cls, "distance_m": round(float(rng.uniform(1.5, 12)), 2),
                 "box": [round(v, 1) for v in box], "window": win, "frame_wh": [1920, 1080], "path": "x"}
            if s == 3:
                r["box_column"], r["box"] = r["box"], [1.0, 2.0, 3.0, 4.0]
            rows.append(r)
            lab = (DOK if s == 1 else FIL if s == 3 else (DOK if i % 3 == 0 else KAL))
            if i % 10 == 9:
                lab = "hatali"
            lines.append(json.dumps({"code": code, "label": FIL}))         # replaced by the later answer
            lines.append(json.dumps({"code": code, "label": lab}))
            truth[(t, code)] = (lab, r["distance_m"])
        _write(str(root / t / "rows.json"), {"storey": s, "plan": "P", "registration": "_x", "rows": rows})
        with open(root / t / "answers.jsonl", "wb") as fh:
            fh.write(("\n".join(lines) + "\n").encode("utf-8"))
    for f, base in (("dino", 0.1), ("jepa", 0.3), ("vlm", 0.05)):
        for s in (1, 2, 3):
            t = f"t{s}"
            pred = {}
            for k, arm in enumerate(LE.ARMS):
                pc = {}
                for (tt, code), (lab, d) in truth.items():
                    if tt != t:
                        continue
                    y = LE.CLASSES.index(lab) if lab in LE.CLASSES else 0
                    pw = base + 0.03 * k + 0.04 * (d - 6)
                    yy = (y + 1) % 3 if rng.random() < pw else y
                    v = [0.1, 0.1, 0.1]
                    v[yy] = 0.8
                    pc[code] = v
                pred[arm] = pc
            _write(str(root / t / f"pred3_{f}.json"), {"family": f, "variant": "window",
                                                       "classes": list(LE.CLASSES), "pred": pred})
    return root, truth


def _scores(root, monkeypatch, tmp_path):
    monkeypatch.setattr(S, "TEST", str(root))
    res = S.score(["t1", "t2", "t3"])
    p = tmp_path / "scores3.json"
    _write(str(p), res)
    return p, res


def _args(root, sp, out, boot="40"):
    return ["--tests", "t1,t2,t3", "--root", str(root), "--scores", str(sp), "--out-dir", str(out), "--no-log",
            "--no-reg-check", "--boot", boot]


def test_main_end_to_end_and_no_overwrite(tmp_path, monkeypatch):
    root, truth = _fake_root(tmp_path)
    sp, res = _scores(root, monkeypatch, tmp_path)
    out = tmp_path / "lockin"
    assert LE.main(_args(root, sp, out)) == 0
    raw = open(out / "errors_s123.json", "rb").read()
    assert b"\r" not in raw
    js = json.loads(raw.decode("utf-8"))
    n = sum(1 for lab, _ in truth.values() if lab in LE.CLASSES)
    assert js["crops"]["analysed"] == n == res["scored_crops"] and len(js["per_crop"]) == n
    assert all(e["equal"] for e in js["scorer_check"]) and len(js["scorer_check"]) == 30
    for f in LE.FAMILIES:
        win = [m for m in res["models"] if m["variant"] == "window" and m["family"] == f]
        top = max(m["balanced_accuracy"] for m in win)
        assert js["best_arm_per_family"][f]["balanced_accuracy"] == top
        wrong = sum(e["wrong_best"][f] for e in js["per_crop"])
        bm = [m for m in win if m["arm"] == js["best_arm_per_family"][f]["arm"]][0]
        assert wrong == n - round(bm["accuracy"] * n)
        assert js["overall"]["a"][f]["wrong"] == wrong
        tot = sum(e["arms_wrong_of_10"][f] for e in js["per_crop"])
        assert js["overall"]["b"][f]["mean_share"] == round(tot / (10 * n), 4)
    s3 = [e for e in js["per_crop"] if e["test"] == "t3"]
    assert all(e["box_used"] == "box_column" for e in s3)
    assert {e["kind"] for e in js["per_crop"]} == {"column", "wall"}
    for cov in LE.CONTINUOUS + LE.CATEGORICAL + LE.DESCRIPTIVE:
        bins = js["bins"][cov]["bins"]
        assert sum(b["n"] for b in bins) == n
        for f in LE.FAMILIES:
            assert sum(b["a"][f]["wrong"] for b in bins) == js["overall"]["a"][f]["wrong"]
            for b in bins:
                assert b["a"][f]["wilson"] == S.wilson(b["a"][f]["wrong"], b["n"])
    assert [b["label"] for b in js["bins"]["storey"]["bins"]] == ["1. kat", "2. kat", "3. kat"]
    assert len(js["bins"]["distance_m"]["bins"]) == 4
    reg = js["regression"]["main"]["per_family"]["jepa"]
    assert set(reg["coefficients"]) == {"distance_m", "box_height_px", "box_share", "clip_share", "wall",
                                        "storey_2", "storey_3"}
    assert reg["boot_used"] + reg["boot_skipped_one_outcome"] == 40
    assert "kalipta" in js["regression"]["with_kalipta"]["features"]
    assert js["registration_check"]["ran"] is False
    png = open(out / "errors_fig" / "error_rates.png", "rb").read()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    px = js["figure"]["pixels"]
    assert px["width"] > 1500 and all(px[f] > 50 for f in LE.FAMILIES)
    with pytest.raises(SystemExit):
        LE.main(_args(root, sp, out))


def test_scores_that_do_not_match_the_predictions_are_refused(tmp_path, monkeypatch):
    root, _ = _fake_root(tmp_path, n=20)
    sp, res = _scores(root, monkeypatch, tmp_path)
    m = [m for m in res["models"] if m["variant"] == "window" and m["family"] == "jepa"][3]
    m["balanced_accuracy"] = round(m["balanced_accuracy"] + 0.01, 4)
    bad = tmp_path / "scores_bad.json"
    _write(str(bad), res)
    with pytest.raises(SystemExit, match="differ from the scores file"):
        LE.main(_args(root, bad, tmp_path / "out1", "10"))
    res2 = json.load(open(sp, encoding="utf-8"))
    res2["scored_crops"] += 1
    bad2 = tmp_path / "scores_bad2.json"
    _write(str(bad2), res2)
    with pytest.raises(SystemExit, match="scored crops"):
        LE.main(_args(root, bad2, tmp_path / "out2", "10"))
    assert not (tmp_path / "out1" / "errors_s123.json").exists()


def test_figure_text_has_no_codes_or_dashes():
    best = {f: {"arm": a} for f, a in zip(LE.FAMILIES, ("isaac_even", "isaac_varied_nosite", "sim25d"))}
    tx = LE.figure_texts(best, 521)
    flat = [tx["title"], tx["subtitle"], tx["note"], tx["ylabel"]] + list(tx["legend"].values()) \
        + list(tx["panels"].values())
    flat += [LE.level_label("kind", k) for k in ("column", "wall")] + [LE.level_label("true_class", c)
                                                                      for c in LE.CLASSES]
    for s in flat:
        assert "\u2013" not in s and "\u2014" not in s
        for bad in ("bim", "Kat_", "S2K", "T1", "T2", "T3", "_nosite", "isaac_", "pred3"):
            assert bad not in s, (bad, s)
    assert tx["legend"]["jepa"] == "V-JEPA 2 başlığı (Isaac Sim, çeşitli ışık, şantiye öğeleri yok)"
    assert tx["legend"]["vlm"] == "Qwen2.5-VL-3B, LoRA (2,5-B)"
