"""Automatic error analysis from crop geometry on the second site's real test (lock-in addendum A, Section 8).

Addendum docs/superpowers/specs/2026-12-20-lockin-protocol-addA.md, Section 8, written before any of its results:
crops = the 600 crops of the 11 Nov test with a scored label (window variant); covariates from rows.json and the
registration: camera distance to the element (m), box height in pixels, box share of the window area, the share of the
P0 window outside the frame (clipping), element kind (column or wall, from the IFC class and type), storey and true
class. Errors per crop: (a) wrong or right for the best arm of each family by pooled balanced accuracy in
scores3_s123.json (window, seed 0); (b) the share of the ten arms of the family that are wrong. Analysis: error rate
per covariate bin (quartiles for continuous covariates) with Wilson 95 % intervals; a logistic regression of (a) on the
standardised covariates plus storey indicators (L2, C = 1.0), coefficients with a 2,000-resample crop bootstrap,
seed 0. Descriptive only: no claim of cause.

  python -B scripts/samedata/lockin_errors.py   -> lockin/errors_s123.json and lockin/errors_fig/error_rates.png

CPU only; it reads JSON files and no image. The frozen scorer realtest_score3.py is imported read-only (labels_of,
wilson, metrics, CLASSES, FAMILIES), as are lockin_progress.py (names, Turkish labels) and lockin_posenoise.py (box
geometry, the registered pose of a test row, the test selection's projection). Nothing is overwritten.

Rulings (where Section 8 is silent; each is fixed here before any result of this analysis)
E1  Crops: the rows of each storey's rows.json (window variant) whose last answer (realtest_score3.labels_of) is
    dokulmus, kalipta or filiz. belirsiz and hatali crops are left out, as in the scorer (521 of the 600 here).
E2  Distance: rows.json distance_m, the test selection's plan distance (m) from the registered camera centre to the
    centre of the element's footprint (realtest_loc.targets). It is recomputed from the registration (E10).
E3  Box: the element's (column or wall) silhouette box in rows.json, 'box'; on a storey where 'box' is the starter
    bars, 'box_column', so every storey uses the box the window was cut around. Box height = its height in pixels
    clipped to the frame (the element pixels the crop holds). The unclipped height is kept per crop.
E4  Box share = area(box clipped to the window clipped to the frame) / area(window clipped to the frame): the share
    of the crop that the element's box covers (the crop is the window clipped to the frame). The unclipped share,
    area(box within window) / area(window), is kept per crop.
E5  Clipping = 1 - area(window within the frame) / area(window), on the P0 window as stored (unclipped).
E6  Element kind: wall when the IFC class is IfcWallStandardCase, or when it is IfcColumn with a rectangular section
    whose long side is more than 4 times the short side (type 'M_Rectangular Column:AxB'; EN 1992-1-1, 5.3.1(7));
    otherwise column. On this test one section type is a wall and two are columns (the Turkish TBDY 2018 wall rule,
    length at least 6 times the thickness, gives the same split). Any other class or an unparsed type is refused.
    The IFC class alone is reported as a descriptive bin table.
E7  Best arm per family: the window arm with the highest pooled balanced accuracy in scores3_s123.json (seed 0);
    ties go to the higher accuracy, then the higher macro F1, then the arm order of lockin_progress.ARMS. A crop is
    wrong when the argmax of the arm's probabilities (numpy argmax, the scorer's rule) differs from the label.
    Every window arm's pooled accuracy, balanced accuracy and macro F1 are recomputed from the prediction files with
    the scorer's metrics and must equal the file, else the run is refused.
E8  Share of the ten arms wrong (b): the number of the family's ten window arms whose argmax is wrong, over 10. All
    ten arms must have an answer on every crop.
E9  Bins: continuous covariates are cut at their quartiles over the analysed crops (numpy linear quantiles); a value
    equal to an edge goes to the lower bin, equal edges merge bins (many windows are not clipped at all), an empty bin
    is dropped. Categorical covariates: one bin per level present. Per bin and family: the error rate of (a) with the
    scorer's Wilson 95 % interval; the mean share of (b) with a Wilson interval on the arm-crop pairs (it treats the
    ten arms as independent trials and is therefore too narrow) and a crop bootstrap percentile interval (2,000
    resamples of the bin's crops, seed 0).
E10 Registration check (the covariates' source): for every analysed crop, the registered pose of its frame
    (lockin_posenoise.storey_ctx and pose_of: the first tag whose trajectory holds the frame) gives the plan distance,
    and lockin_posenoise.element_view (the test selection's calls) gives the element's box and window. The distance
    must equal rows.json to 0.006 m (stored to 0.01 m), the window exactly and the box to 0.051 px (stored to 0.1 px),
    and the plan element's IFC class and type must equal the row's; else the run is refused.
E11 Regression (main): wrong (a) per family on the z-scored distance, box height, box share, clipping and wall
    indicator (mean and population SD over the analysed crops; a constant column is set to 0 and flagged), plus 0/1
    indicators of the second and later storeys (the first storey is the reference). sklearn LogisticRegression, L2,
    C = 1.0, lbfgs (intercept not penalised), tol 1e-8, max_iter 10,000. Coefficients are log odds per SD (per unit
    given too). 95 % percentile intervals from 2,000 crop resamples (seed 0; the same draws for every family and both
    models; standardisation fixed at the full-sample values; a resample with one outcome only is skipped and counted).
    The true class is left out of the main model: on this test it is fixed by the storey on 1. kat (dokulmus) and
    3. kat (filiz), so it would copy the storey indicators (the class counts per storey are in the output). A
    secondary model adds the z-scored kalipta indicator, the part of the true class the storey does not fix.
E12 Outputs are refused when they exist ('xb'). The JSON records the sha256 (16 hex) of this script, the scorer, the
    imported modules and every input file, and per crop the covariates and errors. The figure shows (a) only: one
    panel per covariate, one line (continuous) or marker set (categorical) per family's best arm, Wilson intervals as
    bars; categorical palette slots 1-3 of the dataviz reference (validated on all pairs) plus marker shapes; Turkish
    text without IDs, codes, clip or test-set names. Claude never views it: it is checked by pixel counts only.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import realtest_score3 as S  # noqa: E402  (frozen scorer; read-only)
import lockin_progress as LP  # noqa: E402  (read-only)
import lockin_posenoise as LPN  # noqa: E402  (read-only)

TEST = S.TEST
OUT = os.path.join(REPO, "work", "out", "samedata", "lockin")
SCORES = os.path.join(TEST, "scores3_s123.json")
PROTOCOL = "docs/superpowers/specs/2026-12-20-lockin-protocol-addA.md, Section 8 (addendum A to v1)"
CLASSES = tuple(S.CLASSES)
FAMILIES = tuple(S.FAMILIES)
ARMS = LP.ARMS
BOOT, SEED, C_L2, MAX_ITER, TOL = 2000, 0, 1.0, 10000, 1e-8
WALL_RATIO = 4.0
DIST_TOL, BOX_TOL = 0.006, 0.051
CONTINUOUS = ("distance_m", "box_height_px", "box_share", "clip_share")
CATEGORICAL = ("kind", "storey", "true_class")
DESCRIPTIVE = ("ifc_class",)
REG_Z = CONTINUOUS + ("wall",)
COV_TR = {"distance_m": "Kameranın öğeye uzaklığı (m)", "box_height_px": "Öğe kutusunun yüksekliği (piksel)",
          "box_share": "Kutunun görüntü alanındaki payı (%)", "clip_share": "Pencerenin çerçeve dışında kalan payı (%)",
          "kind": "Öğe türü", "storey": "Kat", "true_class": "Gerçek sınıf (kullanıcının etiketi)",
          "ifc_class": "IFC sınıfı"}
KIND_TR = {"column": "Kolon", "wall": "Perde"}
FAM_COLOUR = {"dino": "#257de0", "jepa": "#f47230", "vlm": "#00b894"}
FAM_MARKER = {"dino": "o", "jepa": "s", "vlm": "^"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TYPE_RE = re.compile(r":\s*(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?)\s*$")


def sha16(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def rel(path: str) -> str:
    return os.path.relpath(path, REPO).replace("\\", "/")


def load_json(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ----------------------------------------------------------------------------------------------- covariates
def element_kind(ifc_class: str, type_name: str) -> str:
    """E6: 'wall' or 'column' from the IFC class and the type's section."""
    if ifc_class == "IfcWallStandardCase":
        return "wall"
    if ifc_class != "IfcColumn":
        raise SystemExit(f"IFC class {ifc_class!r}: neither IfcColumn nor IfcWallStandardCase")
    m = TYPE_RE.search(str(type_name))
    if not m:
        raise SystemExit(f"column type {type_name!r}: no section AxB found")
    a, b = float(m.group(1)), float(m.group(2))
    if min(a, b) <= 0:
        raise SystemExit(f"column type {type_name!r}: a section side is zero")
    return "wall" if max(a, b) > WALL_RATIO * min(a, b) else "column"


def geometry(box, window, wh) -> dict:
    """E3-E5 for one crop: box height (clipped and not), box share of the crop (clipped and not), clipping."""
    W, H = float(wh[0]), float(wh[1])
    frame = [0.0, 0.0, W, H]
    win = [float(v) for v in window]
    b = [float(v) for v in box]
    wc = LPN.inter(win, frame)
    a_win, a_wc = LPN.area(win), LPN.area(wc)
    if a_win <= 0 or a_wc <= 0:
        raise SystemExit(f"window {window} holds no pixel of the frame")
    return {"box_height_px": max(min(b[3], H) - max(b[1], 0.0), 0.0),
            "box_height_px_unclipped": b[3] - b[1],
            "box_share": LPN.area(LPN.inter(b, wc)) / a_wc,
            "box_share_unclipped": LPN.area(LPN.inter(b, win)) / a_win,
            "clip_share": 1.0 - a_wc / a_win}


def load_crops(root: str, tests: list) -> tuple:
    """E1-E6: the analysed crops in test and row order, the class counts per storey and the input hashes."""
    crops, counts, inputs = [], {}, {}
    for t in tests:
        d = os.path.join(root, t)
        head = load_json(os.path.join(d, "rows.json"))
        lab = S.labels_of(d)
        inputs[rel(os.path.join(d, "rows.json"))] = sha16(os.path.join(d, "rows.json"))
        inputs[rel(os.path.join(d, "answers.jsonl"))] = sha16(os.path.join(d, "answers.jsonl"))
        storey = int(head["storey"])
        n_rows = len(head["rows"])
        kept = 0
        for r in head["rows"]:
            y = lab.get(r["code"])
            if y not in CLASSES:
                continue
            kept += 1
            box = r.get("box_column", r["box"])
            g = geometry(box, r["window"], r["frame_wh"])
            crops.append({"test": t, "storey": storey, "code": r["code"], "element": r["element"],
                          "clip": r["clip"], "frame": r["frame"], "ifc_class": r["class"], "type": r["type"],
                          "kind": element_kind(r["class"], r["type"]), "true_class": y,
                          "distance_m": float(r["distance_m"]), **g, "box_used": "box_column" if "box_column" in r
                          else "box", "_box": [float(v) for v in box], "_window": [int(v) for v in r["window"]]})
        lc = {k: sum(v == k for v in lab.values()) for k in CLASSES + ("belirsiz", "hatali", "hatalı")}
        counts[t] = {"storey": storey, "rows": n_rows, "analysed": kept, "labels": lc,
                     "classes_analysed": {c: sum(1 for x in crops if x["test"] == t and x["true_class"] == c)
                                          for c in CLASSES}}
    codes = [(c["test"], c["code"]) for c in crops]
    if len(set(codes)) != len(codes):
        raise SystemExit("a crop code repeats within a storey")
    return crops, counts, inputs


# ----------------------------------------------------------------------------------------------- registration
def registration_values(tests: list) -> dict:
    """E10: {(test, code): {distance_m, box, window, ifc_class, type}} from the registered pose of each row's frame."""
    out = {}
    for t in tests:
        head, views = LPN.storey_ctx(t)
        for r in head["rows"]:
            tg, pose, h, cam, els, e = LPN.pose_of(views, r)
            K = np.asarray(e["corners"], float)
            d = float(np.hypot(*(K.mean(0) - np.array([pose["x"], pose["y"]]))))
            v = LPN.element_view(pose, h, cam, e, r["frame_wh"])
            out[(t, r["code"])] = {"distance_m": d, "box": v.get("box"), "window": v.get("window"),
                                   "ifc_class": e["class"], "type": e["type"], "status": v["status"]}
    return out


def compare_registration(crops: list, reg: dict) -> dict:
    """E10: refuse unless every analysed crop's distance, box, window, class and type match its registration."""
    dd, db, bad = [], [], []
    for c in crops:
        v = reg.get((c["test"], c["code"]))
        if v is None or v["box"] is None or v["window"] is None:
            bad.append(f"{c['test']}/{c['code']}: no registered view")
            continue
        dd.append(abs(v["distance_m"] - c["distance_m"]))
        db.append(float(np.max(np.abs(np.asarray(v["box"], float) - np.asarray(c["_box"], float)))))
        if dd[-1] > DIST_TOL:
            bad.append(f"{c['test']}/{c['code']}: distance {v['distance_m']:.4f} against {c['distance_m']}")
        if db[-1] > BOX_TOL:
            bad.append(f"{c['test']}/{c['code']}: box differs by {db[-1]:.3f} px")
        if [int(x) for x in v["window"]] != c["_window"]:
            bad.append(f"{c['test']}/{c['code']}: window {v['window']} against {c['_window']}")
        if v["ifc_class"] != c["ifc_class"] or v["type"] != c["type"]:
            bad.append(f"{c['test']}/{c['code']}: IFC class or type differs from the plan element")
    if bad:
        raise SystemExit("registration check failed: " + "; ".join(bad[:10]) + (" ..." if len(bad) > 10 else ""))
    return {"ran": True, "crops": len(crops), "max_distance_diff_m": round(max(dd), 5) if dd else None,
            "max_box_diff_px": round(max(db), 4) if db else None, "windows_equal": len(crops),
            "tolerances": {"distance_m": DIST_TOL, "box_px": BOX_TOL, "window": "exact"}}


# ----------------------------------------------------------------------------------------------- errors
def load_predictions(root: str, tests: list, inputs: dict) -> dict:
    """{family: {arm: {(test, code): probabilities}}} from the scorer's window files pred3_<family>.json."""
    pred = {}
    for f in FAMILIES:
        for t in tests:
            p = os.path.join(root, t, f"pred3_{f}.json")
            if not os.path.exists(p):
                raise SystemExit(f"{p} missing")
            js = load_json(p)
            if tuple(js["classes"]) != CLASSES:
                raise SystemExit(f"{p}: classes {js['classes']} differ from {CLASSES}")
            inputs[rel(p)] = sha16(p)
            for arm, pc in js["pred"].items():
                for code, v in pc.items():
                    pred.setdefault(f, {}).setdefault(arm, {})[(t, code)] = v
    return pred


def arm_answers(crops: list, probs: dict) -> np.ndarray:
    """Argmax class index per crop (E7); refused when a crop has no answer."""
    out = []
    for c in crops:
        v = probs.get((c["test"], c["code"]))
        if v is None or not np.any(np.asarray(v, float) > 0):
            raise SystemExit(f"{c['test']}/{c['code']}: no answer")
        out.append(int(np.argmax(v)))
    return np.array(out, int)


def best_arm(models: list, family: str) -> dict:
    """E7: highest pooled balanced accuracy among the window arms; then accuracy, macro F1, arm order."""
    cand = [m for m in models if m["variant"] == "window" and m["family"] == family]
    if not cand:
        raise SystemExit(f"no window arm of {family} in the scores file")
    rank = {a: i for i, a in enumerate(ARMS)}
    return min(cand, key=lambda m: (-m["balanced_accuracy"], -m["accuracy"], -m["macro_f1"],
                                    rank.get(m["arm"], len(ARMS)), m["arm"]))


def errors(crops: list, pred: dict, scores: dict) -> tuple:
    """(a) wrong per crop for each family's best arm, (b) share of the ten arms wrong, and the scorer check (E7, E8)."""
    y = np.array([CLASSES.index(c["true_class"]) for c in crops], int)
    models = [m for m in scores["models"] if m["variant"] == "window"]
    check, a, b, best = [], {}, {}, {}
    for f in FAMILIES:
        arms = [m["arm"] for m in models if m["family"] == f]
        if sorted(arms) != sorted(ARMS) or sorted(pred.get(f, {})) != sorted(ARMS):
            raise SystemExit(f"{f}: the ten window arms are needed in the scores and the prediction files")
        wrong = {}
        for m in (m for m in models if m["family"] == f):
            p = arm_answers(crops, pred[f][m["arm"]])
            r = S.metrics(y, p)
            same = (r["n"] == m["n"] and r["accuracy"] == m["accuracy"]
                    and r["balanced_accuracy"] == m["balanced_accuracy"] and r["macro_f1"] == m["macro_f1"])
            check.append({"family": f, "arm": m["arm"], "n": r["n"], "accuracy": r["accuracy"],
                          "balanced_accuracy": r["balanced_accuracy"], "macro_f1": r["macro_f1"], "equal": same})
            if not same:
                raise SystemExit(f"{f} {m['arm']}: recomputed {r['n']}, {r['accuracy']}, {r['balanced_accuracy']}, "
                                 f"{r['macro_f1']} differ from the scores file")
            wrong[m["arm"]] = (p != y).astype(int)
        bm = best_arm(models, f)
        best[f] = {"arm": bm["arm"], "balanced_accuracy": bm["balanced_accuracy"],
                   "balanced_accuracy_ci": bm.get("balanced_accuracy_ci"), "accuracy": bm["accuracy"],
                   "macro_f1": bm["macro_f1"], "n": bm["n"],
                   "ranking": [[m["arm"], m["balanced_accuracy"], m["accuracy"], m["macro_f1"]]
                               for m in sorted((m for m in models if m["family"] == f),
                                               key=lambda m: -m["balanced_accuracy"])]}
        a[f] = wrong[bm["arm"]]
        b[f] = np.sum([wrong[arm] for arm in ARMS], axis=0)
    return a, b, best, check


# ----------------------------------------------------------------------------------------------- bins
def quartile_bins(x) -> tuple:
    """E9: (bin index per value, edges used). Edges = the quartiles; a value at an edge goes to the lower bin; equal
    edges merge; empty bins are dropped and the rest renumbered in order."""
    x = np.asarray(x, float)
    edges = sorted(set(float(e) for e in np.quantile(x, [0.25, 0.5, 0.75])))
    raw = np.searchsorted(np.asarray(edges), x, side="left")
    used = sorted(set(raw.tolist()))
    remap = {u: i for i, u in enumerate(used)}
    return np.array([remap[v] for v in raw.tolist()], int), edges


def boot_mean_ci(v, boot: int = BOOT, seed: int = SEED) -> list:
    """Percentile 95 % interval of a mean from `boot` resamples of v (fresh default_rng(seed))."""
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (boot, len(v)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def fmt_value(cov: str, v: float) -> str:
    if cov == "distance_m":
        return LP.tr_num(v, 1)
    if cov == "box_height_px":
        return f"{v:.0f}"
    return f"{100 * v:.0f}"


def bin_label(cov: str, lo: float, hi: float) -> str:
    a, b = fmt_value(cov, lo), fmt_value(cov, hi)
    return a if a == b else f"{a}-{b}"


def level_label(cov: str, level) -> str:
    if cov == "kind":
        return KIND_TR[level]
    if cov == "storey":
        return f"{level}. kat"
    if cov == "true_class":
        return LP.CLASS_TR[level]
    return str(level)


def bins_of(crops: list, cov: str) -> list:
    """[(label, level description, index array)] for one covariate (E9)."""
    if cov in CONTINUOUS:
        x = np.array([c[cov] for c in crops], float)
        idx, edges = quartile_bins(x)
        out = []
        for k in range(idx.max() + 1):
            sel = np.flatnonzero(idx == k)
            lo, hi = float(x[sel].min()), float(x[sel].max())
            out.append((bin_label(cov, lo, hi), {"lo": round(lo, 6), "hi": round(hi, 6), "edges": edges}, sel))
        return out
    order = {"kind": ["column", "wall"], "true_class": list(CLASSES)}.get(cov)
    vals = [c[cov] for c in crops]
    levels = [v for v in order if v in vals] if order else sorted(set(vals))
    return [(level_label(cov, v), {"level": v}, np.flatnonzero(np.array([x == v for x in vals]))) for v in levels]


def rate_entry(w: np.ndarray) -> dict:
    k, n = int(w.sum()), int(len(w))
    return {"n": n, "wrong": k, "rate": round(k / n, 4), "wilson": S.wilson(k, n)}


def share_entry(k10: np.ndarray, boot: int) -> dict:
    tot, n = int(k10.sum()), int(len(k10))
    return {"n": n, "mean_share": round(tot / (10 * n), 4), "wilson_arm_crop": S.wilson(tot, 10 * n),
            "boot_ci": boot_mean_ci(k10 / 10.0, boot)}


def bin_table(crops: list, a: dict, b: dict, boot: int) -> dict:
    out = {}
    for cov in CONTINUOUS + CATEGORICAL + DESCRIPTIVE:
        rows = []
        for label, desc, sel in bins_of(crops, cov):
            rows.append({"label": label, **desc, "n": int(len(sel)),
                         "a": {f: rate_entry(a[f][sel]) for f in FAMILIES},
                         "b": {f: share_entry(b[f][sel], boot) for f in FAMILIES}})
        spread = {}
        for f in FAMILIES:
            hi = max(rows, key=lambda r: r["a"][f]["rate"])
            lo = min(rows, key=lambda r: r["a"][f]["rate"])
            spread[f] = {"highest": [hi["label"], hi["a"][f]["rate"], hi["a"][f]["wilson"]],
                         "lowest": [lo["label"], lo["a"][f]["rate"], lo["a"][f]["wilson"]],
                         "intervals_disjoint": bool(hi["a"][f]["wilson"][0] > lo["a"][f]["wilson"][1])}
        out[cov] = {"label_tr": COV_TR[cov], "kind": "continuous" if cov in CONTINUOUS else "categorical",
                    "role": "descriptive, beyond Section 8" if cov in DESCRIPTIVE else "Section 8",
                    "bins": rows, "spread_a": spread}
    return out


def summary_of(x) -> dict:
    x = np.asarray(x, float)
    q = np.quantile(x, [0.25, 0.5, 0.75])
    return {"min": round(float(x.min()), 4), "q1": round(float(q[0]), 4), "median": round(float(q[1]), 4),
            "q3": round(float(q[2]), 4), "max": round(float(x.max()), 4), "mean": round(float(x.mean()), 4),
            "sd": round(float(x.std()), 4)}


# ----------------------------------------------------------------------------------------------- regression
def design(crops: list, with_kalipta: bool = False) -> tuple:
    """(raw matrix, names, z flags): E11's z-scored covariates, then the storey indicators (first storey is the
    reference)."""
    cols, names, z = [], [], []
    for k in REG_Z:
        cols.append([float(c["kind"] == "wall") if k == "wall" else float(c[k]) for c in crops])
        names.append(k)
        z.append(True)
    if with_kalipta:
        cols.append([float(c["true_class"] == "kalipta") for c in crops])
        names.append("kalipta")
        z.append(True)
    storeys = sorted({c["storey"] for c in crops})
    for s in storeys[1:]:
        cols.append([float(c["storey"] == s) for c in crops])
        names.append(f"storey_{s}")
        z.append(False)
    return np.array(cols, float).T, names, z


def standardise(X: np.ndarray, z: list) -> tuple:
    """Z-score the flagged columns (population SD); a constant column becomes 0 and is flagged."""
    X = X.copy()
    mean, sd, const = [], [], []
    for j, flag in enumerate(z):
        m, s = float(X[:, j].mean()), float(X[:, j].std())
        if flag:
            if s > 0:
                X[:, j] = (X[:, j] - m) / s
            else:
                X[:, j] = 0.0
                const.append(j)
        mean.append(m)
        sd.append(s)
    return X, mean, sd, const


def fit_logit(X: np.ndarray, y: np.ndarray) -> tuple:
    """(intercept, coefficients, iterations) of the L2 logistic regression of E11."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=C_L2, penalty="l2", solver="lbfgs", max_iter=MAX_ITER, tol=TOL)
    m.fit(X, y)
    return float(m.intercept_[0]), m.coef_[0].astype(float), int(m.n_iter_[0])


def regression(crops: list, a: dict, with_kalipta: bool, idx: np.ndarray) -> dict:
    Xr, names, z = design(crops, with_kalipta)
    X, mean, sd, const = standardise(Xr, z)
    res = {"features": names, "z_scored": dict(zip(names, z)),
           "standardisation": {n: {"mean": round(mean[j], 6), "sd": round(sd[j], 6)} for j, n in enumerate(names)
                               if z[j]},
           "constant_columns": [names[j] for j in const], "per_family": {}}
    for f in FAMILIES:
        y = np.asarray(a[f], int)
        if y.min() == y.max():
            res["per_family"][f] = {"n": int(len(y)), "wrong": int(y.sum()), "fit": None,
                                    "note": "one outcome only: no fit"}
            continue
        b0, coef, it = fit_logit(X, y)
        draws, skipped, slow = [], 0, int(it >= MAX_ITER)
        for row in idx:
            yy = y[row]
            if yy.min() == yy.max():
                skipped += 1
                continue
            bb, cc, ii = fit_logit(X[row], yy)
            slow += int(ii >= MAX_ITER)
            draws.append(np.r_[bb, cc])
        D = np.array(draws)
        lo, hi = np.percentile(D, 2.5, axis=0), np.percentile(D, 97.5, axis=0)
        coefs = {}
        for j, n in enumerate(names):
            e = {"coef": round(float(coef[j]), 4), "ci": [round(float(lo[j + 1]), 4), round(float(hi[j + 1]), 4)],
                 "odds_ratio": round(math.exp(coef[j]), 4),
                 "odds_ratio_ci": [round(math.exp(lo[j + 1]), 4), round(math.exp(hi[j + 1]), 4)],
                 "ci_excludes_0": bool(lo[j + 1] > 0 or hi[j + 1] < 0),
                 "boot_share_positive": round(float(np.mean(D[:, j + 1] > 0)), 4)}
            if z[j] and sd[j] > 0:
                e["coef_per_unit"] = round(float(coef[j] / sd[j]), 6)
                e["unit"] = {"distance_m": "m", "box_height_px": "px", "box_share": "share (0-1)",
                             "clip_share": "share (0-1)", "wall": "wall against column",
                             "kalipta": "kalipta against other classes"}[n]
            coefs[n] = e
        res["per_family"][f] = {"n": int(len(y)), "wrong": int(y.sum()), "intercept": round(b0, 4),
                                "intercept_ci": [round(float(lo[0]), 4), round(float(hi[0]), 4)],
                                "coefficients": coefs, "iterations": it, "boot_used": int(len(D)),
                                "boot_skipped_one_outcome": skipped, "fits_at_max_iter": slow}
    return res


# ----------------------------------------------------------------------------------------------- figure
def figure_texts(best: dict, n: int) -> dict:
    """All user-facing text of the figure (Turkish; no IDs, codes, clip or test-set names)."""
    return {"title": "Hata oranı, görüntü geometrisine, öğeye ve kata göre",
            "subtitle": (f"Gerçek test, kullanıcının dökülmüş, kalıpta ya da filiz dediği {n} görüntü. Her ailenin "
                         "dengeli doğrulukta en iyi kolu. Çubuklar: %95 Wilson aralığı. Sürekli değişkenler "
                         "çeyreklere bölündü; eşit sınırlar birleşir."),
            "note": "Betimleyicidir: neden sonuç ilişkisi iddia edilmez.",
            "ylabel": "Hata oranı (%)",
            "legend": {f: f"{LP.FAMILY_TR[f]} ({LP.arm_tr(best[f]['arm'])})" for f in FAMILIES},
            "panels": {cov: COV_TR[cov] for cov in CONTINUOUS + CATEGORICAL}}


def render_figure(table: dict, best: dict, n: int) -> tuple:
    """(PNG bytes, texts) of the error-rate figure (E12)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tx = figure_texts(best, n)
    covs = CONTINUOUS + CATEGORICAL
    top = max(r["a"][f]["wilson"][1] for cov in covs for r in table[cov]["bins"] for f in FAMILIES)
    ymax = min(100.0, 100.0 * top * 1.08 + 1.0)
    fig, axes = plt.subplots(2, 4, figsize=(17.0, 9.2), sharey=True)
    off = {"dino": -0.16, "jepa": 0.0, "vlm": 0.16}
    for ax, cov in zip(axes.flat, covs):
        rows = table[cov]["bins"]
        xs = np.arange(len(rows), dtype=float)
        for f in FAMILIES:
            r = np.array([100.0 * b["a"][f]["rate"] for b in rows])
            lo = np.array([100.0 * max(b["a"][f]["wilson"][0], 0.0) for b in rows])
            hi = np.array([100.0 * b["a"][f]["wilson"][1] for b in rows])
            ax.errorbar(xs + off[f], r, yerr=[np.maximum(r - lo, 0), np.maximum(hi - r, 0)], color=FAM_COLOUR[f],
                        marker=FAM_MARKER[f], markersize=7, markeredgecolor="white", markeredgewidth=1.0,
                        linestyle="-" if cov in CONTINUOUS else "none", linewidth=2.0, elinewidth=1.2, capsize=3,
                        label=tx["legend"][f], zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{b['label']}\nn={b['n']}" for b in rows], fontsize=8.5, color=INK2)
        ax.set_xlim(-0.5, len(rows) - 0.5)
        ax.set_ylim(0, ymax)
        ax.set_title(tx["panels"][cov], fontsize=10.5, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(axis="y", colors=INK2, labelsize=8.5)
        ax.tick_params(axis="x", length=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#b3b3b3")
    for ax in axes[:, 0]:
        ax.set_ylabel(tx["ylabel"], color=INK, fontsize=10)
    leg_ax = axes.flat[len(covs)]
    leg_ax.axis("off")
    h, lab = axes.flat[0].get_legend_handles_labels()
    leg = leg_ax.legend(h, lab, loc="upper left", frameon=False, fontsize=9.5, title="Aile (en iyi kol)",
                        title_fontsize=10, borderaxespad=0.0)
    for t in leg.get_texts():
        t.set_color(INK)
    leg.get_title().set_color(INK)
    leg_ax.text(0.0, 0.30, tx["note"], fontsize=9, color=INK2, transform=leg_ax.transAxes, wrap=True)
    fig.suptitle(tx["title"], fontsize=13, color=INK, x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.945, tx["subtitle"], fontsize=9.5, color=INK2, ha="left", va="top", wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    buf = io.BytesIO()
    fig.savefig(buf, dpi=150, format="png", facecolor="white")
    plt.close(fig)
    return buf.getvalue(), tx


def png_stats(data: bytes, tol: float = 0.06) -> dict:
    """Pixel counts near each family colour (no viewing)."""
    import matplotlib.colors as mc
    import matplotlib.image as mi
    img = mi.imread(io.BytesIO(data), format="png")[..., :3].astype(float)
    out = {"height": int(img.shape[0]), "width": int(img.shape[1])}
    for f in FAMILIES:
        out[f] = int((np.abs(img - np.array(mc.to_rgb(FAM_COLOUR[f]))).max(-1) <= tol).sum())
    out["white"] = int((img.min(-1) >= 0.99).sum())
    return out


def write_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(data)


# ----------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tests", default="bim_s1,bim_s2,bim_s3", help="comma-separated test folders under realtest/")
    ap.add_argument("--scores", default=SCORES, help="the frozen scorer's output (window, seed 0)")
    ap.add_argument("--out", default="errors_s123", help="output stem under lockin/ (no overwrite)")
    ap.add_argument("--fig-dir", default="errors_fig", help="figure folder under lockin/ (no overwrite)")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--no-reg-check", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--boot", type=int, default=BOOT, help=argparse.SUPPRESS)
    ap.add_argument("--root", default=TEST, help=argparse.SUPPRESS)
    ap.add_argument("--out-dir", default=OUT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    tests = a.tests.split(",")
    path = os.path.join(a.out_dir, a.out + ".json")
    fig_dir = os.path.join(a.out_dir, a.fig_dir)
    fig_path = os.path.join(fig_dir, "error_rates.png")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    if os.path.exists(fig_path):
        raise SystemExit(f"{fig_path} exists")
    t0 = time.time()
    crops, counts, inputs = load_crops(a.root, tests)
    scores = load_json(a.scores)
    inputs[rel(a.scores)] = sha16(a.scores)
    if [s for s in scores["tests"]] != tests:
        raise SystemExit(f"scores file tests {scores['tests']} differ from {tests}")
    if scores["scored_crops"] != len(crops):
        raise SystemExit(f"scores file has {scores['scored_crops']} scored crops, here {len(crops)}")
    reg = ({"ran": False, "note": "switched off (synthetic tests only)"} if a.no_reg_check
           else compare_registration(crops, registration_values(tests)))
    pred = load_predictions(a.root, tests, inputs)
    err_a, err_b, best, check = errors(crops, pred, scores)
    table = bin_table(crops, err_a, err_b, a.boot)
    idx = np.random.default_rng(SEED).integers(0, len(crops), (a.boot, len(crops)))
    reg_main = regression(crops, err_a, False, idx)
    reg_kal = regression(crops, err_a, True, idx)
    png, texts = render_figure(table, best, len(crops))
    write_bytes(fig_path, png)
    per_crop = []
    for i, c in enumerate(crops):
        e = {k: v for k, v in c.items() if not k.startswith("_")}
        for k in ("box_height_px", "box_height_px_unclipped", "box_share", "box_share_unclipped", "clip_share"):
            e[k] = round(float(e[k]), 6)
        e["wrong_best"] = {f: int(err_a[f][i]) for f in FAMILIES}
        e["arms_wrong_of_10"] = {f: int(err_b[f][i]) for f in FAMILIES}
        per_crop.append(e)
    out = {"format": "lockin-errors/1", "protocol": PROTOCOL, "tests": tests, "classes": CLASSES,
           "rulings": "see the docstring of scripts/samedata/lockin_errors.py (E1-E12)",
           "descriptive_only": "no claim of cause (Section 8)",
           "script_sha16": sha16(os.path.abspath(__file__)), "scorer_sha16": sha16(S.__file__),
           "modules_sha16": {rel(LP.__file__): sha16(LP.__file__), rel(LPN.__file__): sha16(LPN.__file__)},
           "inputs_sha16": inputs, "crops": {"analysed": len(crops), "per_storey": counts},
           "registration_check": reg, "scorer_check": check, "best_arm_per_family": best,
           "overall": {"a": {f: rate_entry(err_a[f]) for f in FAMILIES},
                       "b": {f: share_entry(err_b[f], a.boot) for f in FAMILIES}},
           "covariate_summary": {k: summary_of([c[k] for c in crops]) for k in CONTINUOUS},
           "kind_counts": {k: sum(c["kind"] == k for c in crops) for k in ("column", "wall")},
           "type_kinds": sorted({(c["ifc_class"], c["type"], c["kind"]) for c in crops}),
           "bins": table,
           "bootstrap": {"resamples": a.boot, "seed": SEED, "unit": "crop",
                         "bins_b": "within the bin, fresh default_rng(0) per bin",
                         "regression": "one (resamples, crops) index array from default_rng(0), shared"},
           "regression": {"model": f"sklearn LogisticRegression, L2, C = {C_L2}, lbfgs, tol {TOL}, max_iter {MAX_ITER}"
                                   ", intercept not penalised", "outcome": "wrong (a) of the family's best arm",
                          "main": reg_main, "with_kalipta": reg_kal},
           "figure": {"path": rel(fig_path), "pixels": png_stats(png), "texts": texts},
           "per_crop": per_crop, "seconds": round(time.time() - t0, 1)}
    write_bytes(path, (json.dumps(out, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"{len(crops)} crops, best arms " + ", ".join(f"{f} {best[f]['arm']}" for f in FAMILIES)
          + f", {out['seconds']} s; {path}")
    if not a.no_log:
        sys.path.insert(0, os.path.join(REPO, "scripts", "isaac"))
        import paths
        paths.log_line(f"lockin_errors (addendum A, Section 8): {len(crops)} crops of {','.join(tests)}, best arms "
                       + ", ".join(f"{f} {best[f]['arm']}" for f in FAMILIES)
                       + f", bins + L2 logit with {a.boot} crop resamples -> {rel(path)} and {rel(fig_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
