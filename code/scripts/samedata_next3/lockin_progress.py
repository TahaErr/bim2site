"""Floor progress error and plan maps on the second site's real test (lock-in protocol v1, Section 3).

Protocol docs/superpowers/specs/2026-12-20-lockin-protocol.md, Section 3, written before these results: element truth
= majority of the user's labels over the element's crops (tie: dropped); element prediction = argmax of the mean
class probabilities over its crops; class shares per storey; floor progress error = mean over the three classes of
|predicted share - true share| in percentage points; element accuracy; per model; storeys pooled by mean. Plan maps
per storey: plan outlines, each element's true class as outline colour, predicted class as fill, wrong elements
marked; no IDs. 18 Nov after the user's labels, same rule.

  python -B scripts/samedata/lockin_progress.py            -> lockin/progress_s123.json and lockin/plan_maps/*.png
  python -B scripts/samedata/lockin_progress.py --extra    also every other pred3_*.json of the test folders
  python -B scripts/samedata/lockin_progress.py --pred-crops all --extra --out progress_s123_allcrops --no-maps
  python -B scripts/samedata/lockin_progress.py --tests bim18_s2,bim18_s3 --out progress_1811 --maps plan_maps_1811

CPU only. The frozen scorer scripts/samedata/realtest_score3.py is imported read-only (labels_of, wilson, CLASSES,
VARIANTS, FAMILIES). Nothing is overwritten. Claude never views a crop or a map; the maps are checked by pixel counts.

Rulings (where the protocol is silent; each is the choice a careful reviewer would want):
R1  Labels: each crop's last answer in <test>/answers.jsonl (realtest_score3.labels_of). Only dokulmus, kalipta and
    filiz count for the truth; a crop labelled belirsiz or hatali is no part of any element's truth (and, with
    --pred-crops scored, of no prediction either; see R2).
R2  Prediction crops, option --pred-crops (added on 20 Dec after review). 'scored' (the default and the first run's
    headline): an element's prediction averages the crops that carry its truth, those with a scored label
    (precedent: robot_tours.load_storey). 'all': it averages every crop of the element in rows.json, whatever its
    label or whether it has one; no label enters the prediction, as in a deployed system, which cannot know the
    annotator's hatali or belirsiz flags. The truth is the scored-label majority under both, and the same elements
    are kept. Section 3 says "over its crops" without "scored", so 'all' is the literal reading of that sentence;
    'scored' follows the scope line (belirsiz and hatali left out) and the precedent. The default is not swapped
    after the results: the main session or the user picks the headline. An element with no scored crop is
    unlabelled (no truth, drawn grey) under both.
R3  Majority tie (two or more classes share the top count): the element is dropped (protocol), counted and drawn grey.
R4  A tie in the mean probabilities (two or more classes within 1e-9 of the top; rule changed on 20 Dec after review)
    gives no prediction: as in R5, the element counts as wrong and adds to no predicted share. Giving the tie to the
    first class (numpy argmax) would make the class order a result, because 1. kat is all dokulmus and 3. kat all
    filiz; this matters for one-hot models (a zero-shot VLM, whose crops of one element can split 1-1 or 2-2).
    Reported per storey and summed in the pooled block: pred_ties, ties_first_class_correct (tied elements that the
    first-class rule would have counted correct), ties_truth_among_tied, and accuracy_ties_to_first (the element
    accuracy under the first-class rule), so both readings can be compared.
R5  A crop missing from a model's file, or with an all-zero vector (no answer), is left out of the mean. An element
    with no answered crop has no prediction: it counts as wrong and adds to no predicted share, so the predicted
    shares sum to less than 1 and the progress error shows it (counts: crops_missing, no_prediction).
R6  Shares are taken over the storey's kept elements (truth not tied); the predicted shares use the same elements.
R7  Pooled = the unweighted mean of the per-storey values (protocol). A model is pooled only when it has predictions
    on every given storey. The element-weighted totals are given next to it, never as the headline.
R8  Uncertainty (descriptive, not in the protocol): 95 % percentile intervals from 2,000 resamples of the elements
    within each storey (seed 0, the same draws for every model, so models can be compared pairwise), for the
    per-storey and pooled accuracy and progress error; plus the scorer's Wilson interval for per-storey accuracy.
R9  Models: the frozen scorer's files pred3_<family>[_<variant>].json (families dino, jepa, vlm; variants window,
    tight and mask; tight is reported because its files exist and the scorer reads them), every arm in each file;
    the three constant answers of protocol Section 1 (always dokulmus, always kalipta, always filiz); with --extra,
    every other pred3_*.json in <test> or <test>_<variant>, named by its file stem (a _<variant> suffix is stripped).
    A file whose 'classes' differ from (dokulmus, kalipta, filiz) is refused; an extra file without 'classes' is
    read in that order and flagged.
R10 Maps: the best model of each family is the arm with the highest pooled element accuracy among the ten seed-0 arms
    of the window variant (the main variant, the only one with all three families); ties go to the lower pooled
    progress error, then to the arm order below. Choosing on the test makes the maps illustrations only: they rank
    nothing, and the JSON holds every model.
R11 Map geometry: robot_tours.load_storey(test) gives the occupancy grid (element footprints and the walked area,
    the cells within 1.5 m of the registered camera track); the element footprints come from the same source
    (realtest_loc.load_view on the storey's plan and registration, as load_storey does). Each scored element is its
    footprint grown by 0.15 m (fill: predicted class) inside a ring to 0.45 m (outline: true class), so that a
    0.25 m wall stays visible; a wrong element gets a black cross over its ring; dropped or unlabelled test elements
    are grey; plan elements outside the test are thin grey outlines. Colours: slots 1-3 of the dataviz reference
    palette, validated on all pairs for colour-blind readers (dokulmus blue, kalipta orange, filiz aqua). Turkish
    text; no element IDs, crop codes, frame or test-set names; storeys as '1. kat'.
R12 Outputs are refused when they exist; PNGs are rendered to memory and written with 'xb'. The JSON records the
    sha256 (16 hex) of every input file and of this script, and per map the pixel counts near each class colour and
    near pure black (only the crosses and the legend's cross are pure black; text is #333333).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import realtest_score3 as S  # noqa: E402  (frozen; read-only)

TEST = S.TEST
OUT = os.path.join(REPO, "work", "out", "samedata", "lockin")
PROTOCOL = "docs/superpowers/specs/2026-12-20-lockin-protocol.md, Section 3 (v1)"
CLASSES = S.CLASSES
VARIANTS = S.VARIANTS
FAMILIES = S.FAMILIES
ARMS = ("sim25d", "sim25d_nosite", "browser", "browser_nosite", "isaac_varied", "isaac_varied_nosite",
        "isaac_single", "isaac_single_nosite", "isaac_even", "isaac_even_nosite")
BOOT, SEED = 2000, 0
TIE_TOL = 1e-9
PRED_CROPS = ("scored", "all")
FILL_PAD, RING_PAD = 0.15, 0.45
COLOURS = {"dokulmus": "#257de0", "kalipta": "#f47230", "filiz": "#00b894"}
GREY_RING, GREY_FILL, PLAN_EDGE, OUTSIDE, TEXT = "#9e9e9e", "#dcdcdc", "#8c8c8c", "#ececec", "#333333"
CLASS_TR = {"dokulmus": "Dökülmüş", "kalipta": "Kalıpta", "filiz": "Filiz"}
FAMILY_TR = {"dino": "DINOv2 başlığı", "jepa": "V-JEPA 2 başlığı", "vlm": "Qwen2.5-VL-3B, LoRA"}
SIM_TR = {"isaac_varied": "Isaac Sim, çeşitli ışık", "isaac_even": "Isaac Sim, eşit ışık",
          "isaac_single": "Isaac Sim, tek ışık", "browser": "Tarayıcı", "sim25d": "2,5-B"}


def arm_tr(arm: str) -> str:
    base = arm[:-len("_nosite")] if arm.endswith("_nosite") else arm
    return SIM_TR.get(base, base) + (", şantiye öğeleri yok" if arm.endswith("_nosite") else "")


def tr_num(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def sha16(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------- the protocol's rules
def element_truth(rows: list, lab: dict) -> tuple:
    """rows: [{code, element}]; lab: code -> label. Returns (truth {element: class}, crops {element: [codes]}, info)."""
    crops, every = {}, set()
    for r in rows:
        every.add(r["element"])
        if lab.get(r["code"]) in CLASSES:
            crops.setdefault(r["element"], []).append(r["code"])
    truth, tied = {}, []
    for e in sorted(crops):
        cnt = [sum(lab[c] == k for c in crops[e]) for k in CLASSES]
        top = max(cnt)
        if cnt.count(top) > 1:
            tied.append(e)
            continue
        truth[e] = CLASSES[cnt.index(top)]
    info = {"elements_in_rows": len(every), "with_scored_crops": len(crops), "tied": len(tied), "kept": len(truth),
            "unlabelled": len(every) - len(crops), "scored_crops": sum(len(v) for v in crops.values()),
            "tied_elements": tied, "unlabelled_elements": sorted(every - set(crops))}
    return truth, crops, info


def prediction_crops(rows: list, scored: dict, mode: str) -> dict:
    """R2: {element: [codes]} whose probabilities make each element's prediction. 'scored' = the crops with a scored
    label (the truth's crops, from element_truth); 'all' = every crop of the element in rows.json, chosen without
    any label (the argument scored is not used)."""
    if mode == "scored":
        return {e: list(v) for e, v in scored.items()}
    if mode != "all":
        raise ValueError(f"pred_crops {mode!r}: use one of {PRED_CROPS}")
    out = {}
    for r in rows:
        out.setdefault(r["element"], []).append(r["code"])
    return out


def element_pred(crops: dict, probs: dict, elements: list) -> tuple:
    """Argmax of the mean class probabilities over each element's answered crops (R4, R5).
    Returns (pred {element: class or None}, counts {pred_ties, no_prediction, crops_missing},
    tied {element: [the tied classes in class order]}). A tied mean gives None (R4)."""
    pred, tied, none, missing = {}, {}, 0, 0
    for e in elements:
        P = []
        for c in crops[e]:
            v = probs.get(c)
            if v is None or not np.any(np.asarray(v, float) > 0):
                missing += 1
                continue
            P.append(np.asarray(v, float))
        if not P:
            pred[e] = None
            none += 1
            continue
        m = np.mean(P, axis=0)
        top = [CLASSES[i] for i in np.flatnonzero(np.abs(m - m.max()) <= TIE_TOL)]
        if len(top) > 1:
            pred[e], tied[e] = None, top
            continue
        pred[e] = top[0]
    return pred, {"pred_ties": len(tied), "no_prediction": none, "crops_missing": missing}, tied


def tie_counts(truth: dict, tied: dict) -> dict:
    """R4: how the tied elements would have fared under the first-class rule, and whether the truth was tied."""
    return {"ties_first_class_correct": int(sum(v[0] == truth[e] for e, v in tied.items())),
            "ties_truth_among_tied": int(sum(truth[e] in v for e, v in tied.items()))}


def onehots(truth: dict, pred: dict, elements: list) -> tuple:
    T = np.array([[truth[e] == k for k in CLASSES] for e in elements], float).reshape(-1, len(CLASSES))
    P = np.array([[pred.get(e) == k for k in CLASSES] for e in elements], float).reshape(-1, len(CLASSES))
    return T, P


def progress(truth: dict, pred: dict, elements: list) -> dict:
    """Class shares, floor progress error (pp) and element accuracy over the given (kept) elements (R6)."""
    n = len(elements)
    if n == 0:
        return {"n_elements": 0, "correct": 0, "accuracy": None, "progress_error_pp": None}
    T, P = onehots(truth, pred, elements)
    ts, ps = T.mean(0), P.mean(0)
    diff = 100.0 * np.abs(ps - ts)
    k = int(sum(pred.get(e) == truth[e] for e in elements))
    return {"n_elements": n, "correct": k, "accuracy": round(k / n, 4), "accuracy_ci_wilson": S.wilson(k, n),
            "true_shares": {c: round(float(v), 4) for c, v in zip(CLASSES, ts)},
            "pred_counts": {c: int(v) for c, v in zip(CLASSES, P.sum(0))},
            "pred_shares": {c: round(float(v), 4) for c, v in zip(CLASSES, ps)},
            "abs_diff_pp": {c: round(float(v), 2) for c, v in zip(CLASSES, diff)},
            "progress_error_pp": round(float(diff.mean()), 3), "_err": float(diff.mean())}


def boot_draws(sizes: list, boot: int = BOOT, seed: int = SEED) -> list:
    """One (boot, n) index array per storey, drawn in storey order from one generator (R8)."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, (boot, n)) if n else None for n in sizes]


def boot_stats(T: np.ndarray, P: np.ndarray, idx) -> tuple:
    """Per resample: element accuracy and progress error (pp) of one storey."""
    if idx is None:
        return None, None
    ok = (T * P).sum(1)
    acc = ok[idx].mean(1)
    err = 100.0 * np.abs(P[idx].mean(1) - T[idx].mean(1)).mean(-1)
    return acc, err


def ci(v) -> list | None:
    if v is None:
        return None
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def pooled(per: dict, tests: list, boots: dict) -> dict | None:
    """Unweighted mean of the storeys (R7), from the unrounded storey values; None unless every storey has one."""
    vals = [per.get(t) for t in tests]
    if any(v is None or v.get("accuracy") is None for v in vals):
        return None
    out = {"accuracy": round(float(np.mean([v["correct"] / v["n_elements"] for v in vals])), 4),
           "progress_error_pp": round(float(np.mean([v.get("_err", v["progress_error_pp"]) for v in vals])), 3),
           "n_elements_total": int(sum(v["n_elements"] for v in vals)),
           "correct_total": int(sum(v["correct"] for v in vals))}
    out["accuracy_element_weighted"] = round(out["correct_total"] / out["n_elements_total"], 4)
    for k in ("pred_ties", "ties_first_class_correct", "ties_truth_among_tied", "no_prediction"):
        out[k + "_total"] = int(sum(v.get(k, 0) for v in vals))
    out["accuracy_ties_to_first"] = round(float(np.mean(
        [(v["correct"] + v.get("ties_first_class_correct", 0)) / v["n_elements"] for v in vals])), 4)
    if all(boots.get(t, (None, None))[0] is not None for t in tests):
        out["accuracy_ci_boot"] = ci(np.mean([boots[t][0] for t in tests], axis=0))
        out["progress_error_ci_boot"] = ci(np.mean([boots[t][1] for t in tests], axis=0))
    return out


def best_of_family(models: list, family: str) -> dict | None:
    """R10: highest pooled accuracy among the window-variant arms of a family; then lower error; then arm order."""
    cand = [m for m in models if m["variant"] == "window" and m["family"] == family and m["source"] == "scorer"
            and m["pooled"] is not None]
    if not cand:
        return None
    rank = {a: i for i, a in enumerate(ARMS)}
    return min(cand, key=lambda m: (-m["pooled"]["accuracy"], m["pooled"]["progress_error_pp"],
                                    rank.get(m["arm"], len(ARMS)), m["arm"]))


# ------------------------------------------------------------------------------------------------- model files
def _load_pred(path: str, extra: bool) -> tuple:
    js = json.load(open(path, encoding="utf-8"))
    flag = None
    if "classes" in js:
        if tuple(js["classes"]) != CLASSES:
            raise SystemExit(f"{path}: classes {js['classes']} differ from {CLASSES}")
    elif extra:
        flag = "classes missing: read as dokulmus, kalipta, filiz"
    else:
        raise SystemExit(f"{path}: no 'classes'")
    return js["pred"], flag


def discover(root: str, tests: list, extra: bool) -> dict:
    """{(variant, name, source): {"files": {test: path}, "pred": {test: {arm: {code: probs}}}, "flags": [...]}} (R9)."""
    found = {}
    std = set()
    for var in VARIANTS:
        for fam in FAMILIES:
            for t in tests:
                d = os.path.join(root, t if var == "window" else f"{t}_{var}")
                name = f"pred3_{fam}" + ("" if var == "window" else f"_{var}") + ".json"
                std.add((d, name))
                p = os.path.join(d, name)
                if os.path.exists(p):
                    pred, flag = _load_pred(p, False)
                    g = found.setdefault((var, fam, "scorer"), {"files": {}, "pred": {}, "flags": []})
                    g["files"][t], g["pred"][t] = p, pred
    if extra:
        for t in tests:
            for var in VARIANTS:
                d = os.path.join(root, t if var == "window" else f"{t}_{var}")
                if not os.path.isdir(d):
                    continue
                for name in sorted(os.listdir(d)):
                    if not (name.startswith("pred3_") and name.endswith(".json")) or (d, name) in std:
                        continue
                    stem = name[len("pred3_"):-len(".json")]
                    if var != "window" and stem.endswith("_" + var):
                        stem = stem[:-len(var) - 1]
                    pred, flag = _load_pred(os.path.join(d, name), True)
                    g = found.setdefault((var, stem, "extra"), {"files": {}, "pred": {}, "flags": []})
                    g["files"][t], g["pred"][t] = os.path.join(d, name), pred
                    if flag:
                        g["flags"].append(f"{t}: {flag}")
    return found


def constant_models(codes_of: dict) -> dict:
    """The three constant answers of protocol Section 1, one-hot on every crop."""
    pred = {t: {f"always_{c}": {code: [float(k == c) for k in CLASSES] for code in codes}
                for c in CLASSES} for t, codes in codes_of.items()}
    return {("window", "constant", "baseline"): {"files": {}, "pred": pred, "flags": []}}


# ---------------------------------------------------------------------------------------------------- scoring
def evaluate(root: str, tests: list, extra: bool, pred_crops: str = "scored") -> dict:
    storeys, inputs = {}, {}
    for t in tests:
        d = os.path.join(root, t)
        head = json.load(open(os.path.join(d, "rows.json"), encoding="utf-8"))
        lab = S.labels_of(d)
        truth, crops, info = element_truth(head["rows"], lab)
        order = sorted(truth)
        pcrops = prediction_crops(head["rows"], crops, pred_crops)
        storeys[t] = {"test": t, "storey": head.get("storey"), "plan": head.get("plan"), **info,
                      "pred_crops": pred_crops, "pred_crops_used": int(sum(len(pcrops[e]) for e in order)),
                      "true_counts": {c: sum(v == c for v in truth.values()) for c in CLASSES},
                      "element_order": order, "truth": [truth[e] for e in order],
                      "_truth": truth, "_crops": pcrops, "_codes": [r["code"] for r in head["rows"]]}
        storeys[t]["true_shares"] = {c: round(storeys[t]["true_counts"][c] / len(order), 4) if order else None
                                     for c in CLASSES}
        inputs[os.path.relpath(os.path.join(d, "rows.json"), REPO).replace("\\", "/")] = sha16(
            os.path.join(d, "rows.json"))
        inputs[os.path.relpath(os.path.join(d, "answers.jsonl"), REPO).replace("\\", "/")] = sha16(
            os.path.join(d, "answers.jsonl"))
    groups = discover(root, tests, extra)
    groups.update(constant_models({t: storeys[t]["_codes"] for t in tests}))
    draws = boot_draws([len(storeys[t]["element_order"]) for t in tests])
    models = []
    for (var, name, source), g in sorted(groups.items()):
        for p in g["files"].values():
            inputs[os.path.relpath(p, REPO).replace("\\", "/")] = sha16(p)
        arms = sorted({a for t in g["pred"] for a in g["pred"][t]},
                      key=lambda a: (ARMS.index(a) if a in ARMS else len(ARMS), a))
        for arm in arms:
            per, boots = {}, {}
            for i, t in enumerate(tests):
                if arm not in g["pred"].get(t, {}):
                    continue
                st = storeys[t]
                order = st["element_order"]
                pred, cnt, tied = element_pred(st["_crops"], g["pred"][t][arm], order)
                res = progress(st["_truth"], pred, order)
                T, P = onehots(st["_truth"], pred, order)
                acc_b, err_b = boot_stats(T, P, draws[i])
                boots[t] = (acc_b, err_b)
                tc = tie_counts(st["_truth"], tied)
                res.update({"accuracy_ci_boot": ci(acc_b), "progress_error_ci_boot": ci(err_b), **cnt, **tc,
                            "accuracy_ties_to_first": (round((res["correct"] + tc["ties_first_class_correct"])
                                                             / res["n_elements"], 4) if order else None),
                            "tied": {e: v for e, v in tied.items()},
                            "pred": [pred[e] for e in order]})
                per[t] = res
            fam = name if source != "extra" else name.split("_")[0]
            models.append({"id": f"{var}/{name}/{arm}", "variant": var, "family": fam, "name": name, "arm": arm,
                           "source": source, "flags": g["flags"],
                           "files": {t: os.path.relpath(p, REPO).replace("\\", "/") for t, p in g["files"].items()},
                           "per_storey": per, "pooled": pooled(per, tests, boots)})
            for v in per.values():
                v.pop("_err", None)
    return {"storeys": storeys, "models": models, "inputs": inputs}


# ------------------------------------------------------------------------------------------------------- maps
def plan_geometry(test: str) -> dict:
    """The occupancy grid of robot_tours.load_storey and the plan's element footprints from the same source (R11)."""
    import realtest_loc as RL
    import robot_tours as RT
    St = RT.load_storey(test)
    head = json.load(open(os.path.join(TEST, test, "rows.json"), encoding="utf-8"))
    els = None
    for clip in sorted({r["clip"] for r in head["rows"]}):
        for tg in St["tags"]:
            if os.path.exists(RL.reg_path(clip, St["plan"], tg)):
                els = RL.load_view(clip, St["plan"], tg)[2]
                break
        if els is not None:
            break
    if els is None:
        raise SystemExit(f"{test}: no registration found for the plan")
    return {"grid": St["grid"], "els": {e["guid"]: np.asarray(e["corners"], float) for e in els},
            "storey": str(head["storey"])}


def _poly_patch(geom, **kw):
    from matplotlib.patches import Polygon as MPoly
    geoms = getattr(geom, "geoms", [geom])
    return [MPoly(np.asarray(g.exterior.coords), closed=True, **kw) for g in geoms if not g.is_empty]


def render_map(geo: dict, truth: dict, pred: dict | None, grey: list, title: str, subtitle: str) -> bytes:
    """One plan map as PNG bytes. pred None = the truth map (fill = truth, no crosses)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.patches import Polygon as MPoly
    from shapely.geometry import Polygon
    grid = geo["grid"]
    ext = [grid.origin[0], grid.origin[0] + grid.shape[1] * grid.res,
           grid.origin[1], grid.origin[1] + grid.shape[0] * grid.res]
    rings = {e: Polygon(geo["els"][e]).buffer(RING_PAD, join_style=2) for e in list(truth) + list(grey)
             if e in geo["els"]}
    lo = np.min([[ext[0], ext[2]]] + [[r.bounds[0], r.bounds[1]] for r in rings.values()], axis=0) - 0.5
    hi = np.max([[ext[1], ext[3]]] + [[r.bounds[2], r.bounds[3]] for r in rings.values()], axis=0) + 0.5
    w = 13.0
    h = w * (hi[1] - lo[1]) / (hi[0] - lo[0]) + 2.6
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_facecolor(OUTSIDE)
    img = np.ones(grid.shape + (3,))
    img[grid.occ] = to_rgb(OUTSIDE)
    ax.imshow(img, origin="lower", extent=ext, interpolation="nearest", zorder=0)
    for e, K in geo["els"].items():
        if e not in rings:
            ax.add_patch(MPoly(K, closed=True, fill=False, edgecolor=PLAN_EDGE, lw=0.7, zorder=1))
    for e in grey:
        if e in rings:
            for p in _poly_patch(rings[e], facecolor=GREY_RING, edgecolor="white", lw=0.8, zorder=2):
                ax.add_patch(p)
            for p in _poly_patch(Polygon(geo["els"][e]).buffer(FILL_PAD, join_style=2), facecolor=GREY_FILL,
                                 edgecolor="white", lw=0.8, zorder=3):
                ax.add_patch(p)
    for e, c in truth.items():
        if e not in rings:
            continue
        fill = c if pred is None else pred.get(e)
        for p in _poly_patch(rings[e], facecolor=COLOURS[c], edgecolor="white", lw=0.8, zorder=2):
            ax.add_patch(p)
        for p in _poly_patch(Polygon(geo["els"][e]).buffer(FILL_PAD, join_style=2),
                             facecolor=COLOURS[fill] if fill else "white", edgecolor="white", lw=0.8, zorder=3):
            ax.add_patch(p)
        if pred is not None and fill != c:
            x0, y0, x1, y1 = rings[e].bounds
            ax.plot([x0, x1], [y0, y1], color="#000000", lw=1.8, zorder=4, solid_capstyle="butt")
            ax.plot([x0, x1], [y1, y0], color="#000000", lw=1.8, zorder=4, solid_capstyle="butt")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", color=TEXT)
    ax.set_ylabel("y (m)", color=TEXT)
    ax.tick_params(colors=TEXT, labelsize=8)
    for s in ax.spines.values():
        s.set_color("#8c8c8c")
    ax.set_title(title + "\n" + subtitle, fontsize=11, color=TEXT)
    hand = [Patch(facecolor=COLOURS[c], edgecolor="white", label=CLASS_TR[c]) for c in CLASSES]
    if pred is not None:
        hand.append(Line2D([], [], color="#000000", marker="x", linestyle="none", markersize=9, mew=1.8,
                           label="Yanlış tahmin"))
        if any(pred.get(e) is None for e in truth):
            hand.append(Patch(facecolor="white", edgecolor=TEXT,
                              label="İç dolgu beyaz: tahmin yok (yanlış sayılır)"))
    hand += [Patch(facecolor=GREY_RING, edgecolor="white", label="Değerlendirme dışı öğe (eşit oy ya da etiketsiz)"),
             Patch(facecolor="white", edgecolor=PLAN_EDGE, label="Testte olmayan öğe"),
             Patch(facecolor="white", edgecolor="#8c8c8c", label="Yürünen alan"),
             Patch(facecolor=OUTSIDE, edgecolor="#8c8c8c", label="Yürünen alanın dışı")]
    head = ("Dış halka: kullanıcının etiketi (öğenin görüntülerinde çoğunluk). İç dolgu: modelin tahmini."
            if pred is not None else "Renk: kullanıcının etiketi (öğenin görüntülerinde çoğunluk).")
    leg = ax.legend(handles=hand, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=4, fontsize=8.5,
                    frameon=False, title=head, title_fontsize=9)
    for tx in leg.get_texts():
        tx.set_color(TEXT)
    leg.get_title().set_color(TEXT)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=150, bbox_inches="tight", format="png", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def png_stats(data: bytes, tol: float = 0.06) -> dict:
    """Pixel counts near each class colour, near pure black and grey levels (R12); no viewing."""
    import matplotlib.colors as mc
    import matplotlib.image as mi
    a = mi.imread(io.BytesIO(data), format="png")[..., :3].astype(float)
    out = {"height": int(a.shape[0]), "width": int(a.shape[1])}
    for c in CLASSES:
        out[c] = int((np.abs(a - np.array(mc.to_rgb(COLOURS[c]))).max(-1) <= tol).sum())
    out["black"] = int((a.max(-1) <= 0.08).sum())
    out["white"] = int((a.min(-1) >= 0.99).sum())
    return out


def write_bytes(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(data)


def make_maps(res: dict, tests: list, maps_dir: str) -> list:
    best = {f: best_of_family(res["models"], f) for f in FAMILIES}
    out = []
    for t in tests:
        st = res["storeys"][t]
        geo = plan_geometry(t)
        missing = [e for e in st["element_order"] + st["tied_elements"] + st["unlabelled_elements"]
                   if e not in geo["els"]]
        grey = st["tied_elements"] + st["unlabelled_elements"]
        truth = st["_truth"]
        k = st["storey"]
        tc = st["true_counts"]
        jobs = [("gercek", None, f"{k}. kat, kullanıcının etiketleri",
                 f"{len(truth)} öğe: dökülmüş {tc['dokulmus']}, kalıpta {tc['kalipta']}, filiz {tc['filiz']}; "
                 f"değerlendirme dışı {len(grey)}", None)]
        for f in FAMILIES:
            m = best[f]
            if m is None or t not in m["per_storey"]:
                continue
            ps = m["per_storey"][t]
            pred = dict(zip(st["element_order"], ps["pred"]))
            how = "; tahmin öğenin bütün görüntülerinden" if st["pred_crops"] == "all" else ""
            jobs.append((f, pred, f"{k}. kat, {FAMILY_TR[f]}, {arm_tr(m['arm'])}",
                         f"öğe doğruluğu %{ps['accuracy'] * 100:.0f} ({ps['correct']}/{ps['n_elements']}), "
                         f"kat ilerleme hatası {tr_num(ps['progress_error_pp'])} puan "
                         f"(ailenin {len(tests)} katlık ortalamasında en iyi kolu{how})", m["id"]))
        for tag, pred, title, sub, mid in jobs:
            data = render_map(geo, truth, pred, grey, title, sub)
            path = os.path.join(maps_dir, f"kat{k}_{tag}.png")
            write_bytes(path, data)
            wrong = 0 if pred is None else sum(pred.get(e) != c for e, c in truth.items())
            nopred = 0 if pred is None else sum(pred.get(e) is None for e in truth)
            out.append({"test": t, "storey": k, "map": tag, "model": mid,
                        "path": os.path.relpath(path, REPO).replace("\\", "/"), "wrong_elements": wrong,
                        "elements_without_prediction": nopred,
                        "elements_without_footprint": len(missing), "pixels": png_stats(data)})
            print(f"map {os.path.basename(path)}: {out[-1]['pixels']}", flush=True)
    return out


# ------------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tests", default="bim_s1,bim_s2,bim_s3", help="comma-separated test folders under realtest/")
    ap.add_argument("--out", default="progress_s123", help="output stem under lockin/ (no overwrite)")
    ap.add_argument("--maps", default="plan_maps", help="map folder under lockin/ (no overwrite)")
    ap.add_argument("--extra", action="store_true", help="also every other pred3_*.json of the test folders")
    ap.add_argument("--pred-crops", choices=PRED_CROPS, default="scored",
                    help="crops averaged for an element's prediction: scored (default) or all (R2)")
    ap.add_argument("--no-maps", action="store_true")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--root", default=TEST, help=argparse.SUPPRESS)
    ap.add_argument("--out-dir", default=OUT, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    tests = a.tests.split(",")
    path = os.path.join(a.out_dir, a.out + ".json")
    maps_dir = os.path.join(a.out_dir, a.maps)
    if os.path.exists(path):
        raise SystemExit(f"{path} exists")
    if not a.no_maps and os.path.exists(maps_dir) and os.listdir(maps_dir):
        raise SystemExit(f"{maps_dir} exists and is not empty")
    t0 = time.time()
    res = evaluate(a.root, tests, a.extra, a.pred_crops)
    maps = [] if a.no_maps else make_maps(res, tests, maps_dir)
    best = {f: (m["id"] if m else None) for f in FAMILIES for m in [best_of_family(res["models"], f)]}
    storeys = {t: {k: v for k, v in st.items() if not k.startswith("_")} for t, st in res["storeys"].items()}
    summary = sorted([[m["id"], m["pooled"]["accuracy"], m["pooled"]["progress_error_pp"]]
                      for m in res["models"] if m["pooled"]], key=lambda r: r[0])
    out = {"format": "lockin-progress/2", "protocol": PROTOCOL, "tests": tests, "classes": CLASSES,
           "extra": a.extra, "pred_crops": a.pred_crops, "tie_rule": "tied mean = no prediction, counted wrong (R4)",
           "bootstrap": {"resamples": BOOT, "seed": SEED, "unit": "element within storey"},
           "rulings": "see the docstring of scripts/samedata/lockin_progress.py (R1-R12)",
           "script_sha16": sha16(os.path.abspath(__file__)), "scorer_sha16": sha16(S.__file__),
           "inputs_sha16": res["inputs"], "storeys": storeys, "best_window_arm_per_family": best,
           "summary_pooled": summary, "models": res["models"], "maps": maps,
           "seconds": round(time.time() - t0, 1)}
    write_bytes(path, (json.dumps(out, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"{len(res['models'])} models on {len(tests)} storeys (prediction crops: {a.pred_crops}), "
          f"{len(maps)} maps, {out['seconds']} s; {path}")
    if not a.no_log:
        sys.path.insert(0, os.path.join(REPO, "scripts", "isaac"))
        import paths
        paths.log_line(f"lockin_progress (protocol 20 Dec, Section 3; prediction crops {a.pred_crops}, tie = no "
                       f"prediction): {len(res['models'])} models on {','.join(tests)}, {len(maps)} plan maps -> "
                       f"{os.path.relpath(path, REPO).replace(chr(92), '/')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
