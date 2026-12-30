"""Recompute the result tables of the CMP 728 final report from the stored predictions and flight logs.

Run:  python reproduce_tables.py            (numpy only; matplotlib is used for the figure if it is installed)
      python reproduce_tables.py --no-figure

Input   data/      reduced tables: anonymous element ids, storey letters, true state, answers, flight rows
        expected/  the stored values, each with the name of the project file it was copied from
Output  results/   results.json, comparison.csv, one CSV file per table, tables.md with all tables, and the figure

Every number is compared with the stored one. A value that was stored with full precision must agree within 1e-9, a
value that was stored rounded must agree within 5e-4. The exit code is 0 only if every compared value passes.
No image, no building model and no GPU is needed. Nothing is trained, rendered or flown.

The first-site tables need data/first_site/labels.csv. A copy without this file skips them, says so, and marks their
stored values with SKIP in results/comparison.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA, EXPECTED, RESULTS = HERE / "data", HERE / "expected", HERE / "results"
VALUES = {}                                             # value name -> number; the names are those of expected/*.json
LABELS1 = "first_site/labels.csv"                       # a copy without it skips the first-site tables


def read_csv(name):
    with open(DATA / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def interval(draws):
    """95 % percentile interval (linear percentiles), as in every original scorer."""
    lo, hi = np.percentile(np.asarray(draws, float), (2.5, 97.5))
    return float(lo), float(hi)


def put(name, value):
    if name in VALUES:
        raise KeyError(f"value {name} was computed twice")
    VALUES[name] = value


def put_interval(name, value, draws, low="ci_low", high="ci_high", point="value"):
    lo, hi = interval(draws)
    put(f"{name}/{point}", float(value))
    put(f"{name}/{low}", lo)
    put(f"{name}/{high}", hi)


# ---------------------------------------------------------------------------------------------------- first site
STATES1 = ("starter_bars", "formwork", "concrete")      # class order of the first-site scorer
CONDITIONS = (("plain", (0, 1, 2)), ("appearance", (0, 1, 2)), ("clutter", (0, 1, 2)), ("vlm_qwen25vl7b", (0,)),
              ("constant_concrete", (0,)))
PAIRS1 = (("clutter", "plain"), ("clutter", "vlm_qwen25vl7b"), ("appearance", "plain"), ("clutter", "appearance"),
          ("appearance", "vlm_qwen25vl7b"))             # the last pair was added after scoring
B1, SEED1 = 10_000, 0


def macro_f1(conf):
    """Macro-F1 of confusion matrices (..., 3, 3), true state in rows, averaged over the states that have elements."""
    conf = np.asarray(conf, float)
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    support, answered = conf.sum(-1), conf.sum(-2)
    present = support > 0
    f1 = np.divide(2 * tp, support + answered, out=np.zeros(tp.shape), where=present)
    return f1.sum(-1) / present.sum(-1)


def element_weights(n, b, seed):
    """How often each of n elements is drawn in each of b resamples (one call of the generator per resample)."""
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n, size=n), minlength=n) for _ in range(b)]).astype(float)


def first_site(variant):
    labels = read_csv(LABELS1)                          # already in the order of the original bootstrap
    ix = {r["element"]: i for i, r in enumerate(labels)}
    y = np.array([STATES1.index(r["state"]) for r in labels])
    storey = np.array([r["storey"] for r in labels])
    n = len(labels)
    counts = {}                                         # (condition, seed) -> answers per element (n, 3)
    by_tour = {}                                        # (condition, seed) -> answer per element and tour (n, 3)
    for r in read_csv(f"first_site/predictions_{variant}.csv"):
        key = (r["condition"], int(r["seed"]))
        a = STATES1.index(r["answer"])
        counts.setdefault(key, np.zeros((n, 3)))[ix[r["element"]], a] += 1
        by_tour.setdefault(key, np.full((n, 3), -1))[ix[r["element"]], int(r["tour"])] = a
    concrete = STATES1.index("concrete")
    counts[("constant_concrete", 0)] = np.tile(3 * np.eye(3)[concrete], (n, 1))
    by_tour[("constant_concrete", 0)] = np.full((n, 3), concrete)
    assert all((t >= 0).all() for t in by_tour.values())    # every element has one crop in each of the three tours

    truth = np.eye(3)[y]
    weights = element_weights(n, B1, SEED1)
    f1, draws, conf = {}, {}, {}
    for key, c in counts.items():
        design = (truth[:, :, None] * c[:, None, :]).reshape(n, 9)
        conf[key] = design.sum(0).reshape(3, 3)
        f1[key] = float(macro_f1(conf[key]))
        draws[key] = macro_f1((weights @ design).reshape(B1, 3, 3))

    render = {(r["condition"], int(r["seed"])): float(r["macro_f1"])
              for r in read_csv("first_site/heldout_render_scores.csv")}
    mean, mean_draws, rows, failures, recalls = {}, {}, [], [], []
    for name, seeds in CONDITIONS:
        base = f"first_site/{variant}/{name}"
        mean[name] = float(np.mean([f1[(name, s)] for s in seeds]))
        mean_draws[name] = np.mean([draws[(name, s)] for s in seeds], axis=0)
        put_interval(base, mean[name], mean_draws[name], point="macro_f1")
        for s in seeds:
            put_interval(base, f1[(name, s)], draws[(name, s)], f"seed{s}_ci_low", f"seed{s}_ci_high", f"seed{s}")
        sd = float(np.std([f1[(name, s)] for s in seeds], ddof=1)) if len(seeds) > 1 else None
        if sd is not None:
            put(f"{base}/seed_sd", sd)
        # floor progress error: |share of elements answered concrete - true share|, per storey and tour, then the
        # mean over tours, seeds and storeys
        per_storey = {}
        for st in ("A", "B"):
            m = storey == st
            err = [abs(np.mean(by_tour[(name, s)][m, t] == concrete) - np.mean(y[m] == concrete))
                   for s in seeds for t in range(3)]
            per_storey[st] = float(np.mean(err))
            put(f"{base}/progress_error_{st}", per_storey[st])
        progress = float(np.mean(list(per_storey.values())))
        put(f"{base}/progress_error", progress)
        # failure counts over all seeds
        c = sum(conf[(name, s)] for s in seeds)
        total = int(c.sum())
        kinds = {"false_starter_bars": int(c[1, 0] + c[2, 0]), "false_formwork": int(c[2, 1]),
                 "missed_formwork": int(c[1, 2])}
        kinds = {"wrong": sum(kinds.values()), **kinds}
        put(f"{base}/failures/answers", total)
        for k, v in kinds.items():
            put(f"{base}/failures/{k}", v)
            put(f"{base}/failures/{k}_share", v / total)
        recall = {x: float(c[i, i] / c[i].sum()) for i, x in enumerate(STATES1) if c[i].sum()}
        for k, v in recall.items():
            put(f"{base}/recall_{k}", v)
        recalls.append([name] + [f"{recall[k]:.3f}" for k in ("formwork", "concrete")])
        failures.append([name, total] + [f"{v} ({100 * v / total:.1f} %)" for v in kinds.values()])
        heldout = None
        if (name, 0) in render:
            heldout = float(np.mean([render[(name, s)] for s in seeds]))
            put(f"{base}/heldout_renders", heldout)
            put(f"{base}/render_minus_real", heldout - mean[name])
        lo, hi = interval(mean_draws[name])
        rows.append([name, "" if heldout is None else f"{heldout:.3f}", f"{mean[name]:.3f}", f"{lo:.3f}", f"{hi:.3f}",
                     " ".join(f"{f1[(name, s)]:.3f}" for s in seeds), "" if sd is None else f"{sd:.3f}",
                     f"{progress:.3f}"])
    diffs = []
    for a, b in PAIRS1:
        d = mean_draws[a] - mean_draws[b]
        d = np.where(np.abs(d) < 1e-12, 0.0, d)
        put_interval(f"first_site/{variant}/difference/{a} - {b}", mean[a] - mean[b], d)
        diffs.append([f"{a} minus {b}", f"{mean[a] - mean[b]:+.3f}"] + [f"{v:+.3f}" for v in interval(d)])
    sim = float(np.mean([render[("plain", s)] for s in (0, 1, 2)]))      # held fixed in the interval
    put_interval(f"first_site/{variant}/H1_gap", sim - mean["plain"], sim - mean_draws["plain"])
    diffs.append(["H1: plain on held-out renders minus plain on real crops", f"{sim - mean['plain']:+.3f}"]
                 + [f"{v:+.3f}" for v in interval(sim - mean_draws["plain"])])
    note = "noise variant (primary)" if variant == "noise" else "zero-noise variant (sensitivity check)"
    write_table(f"first_site_{variant}", f"First site, {note}: macro-F1 on 294 real crops of 98 elements",
                ["condition", "held-out renders", "macro-F1", "95 % low", "95 % high", "seeds", "seed SD",
                 "floor progress error"], rows,
                f"Interval: bootstrap over elements, {B1:,} draws, default_rng({SEED1}). It does not cover training "
                "seeds.")
    write_table(f"first_site_{variant}_differences", f"First site, {note}: paired differences in macro-F1",
                ["difference", "value", "95 % low", "95 % high"], diffs)
    write_table(f"first_site_{variant}_failures", f"First site, {note}: wrong answers by type, all seeds together",
                ["condition", "answers", "wrong", "false starter bars", "false formwork", "missed formwork"], failures,
                "False formwork is concrete read as formwork. Missed formwork is formwork read as concrete.")
    write_table(f"first_site_{variant}_recall", f"First site, {note}: recall of each true state, all seeds together",
                ["condition", "formwork", "concrete"], recalls, "No element of this test shows starter bars.")


def first_site_more(variant):
    """Two more first-site tables: each storey alone, and answers restricted to formwork and concrete.

    One storey alone: the elements of that storey are resampled with a fresh generator, as in the original run on one
    storey. Restricted: the larger of the two probabilities decides (a tie gives formwork); the vision-language model
    has no probabilities, so its answers stay as they are."""
    labels = read_csv(LABELS1)
    ix = {r["element"]: i for i, r in enumerate(labels)}
    truth = np.eye(3)[[STATES1.index(r["state"]) for r in labels]]
    storey, n = np.array([r["storey"] for r in labels]), len(labels)
    counts = {"free": {}, "restricted": {}}
    for r in read_csv(f"first_site/predictions_{variant}.csv"):
        a = STATES1.index(r["answer"])
        b = a if r["condition"].startswith("vlm") else (1 if float(r["p_formwork"]) >= float(r["p_concrete"]) else 2)
        for rule, x in (("free", a), ("restricted", b)):
            counts[rule].setdefault((r["condition"], int(r["seed"])), np.zeros((n, 3)))[ix[r["element"]], x] += 1
    for c in counts.values():
        c[("constant_concrete", 0)] = np.tile([0.0, 0.0, 3.0], (n, 1))

    def score(rule, keep, base, draws_of):
        weights, out = element_weights(int(keep.sum()), B1, SEED1), []
        for name, seeds in CONDITIONS:
            f1, dr = [], []
            for s in seeds:
                design = (truth[keep][:, :, None] * counts[rule][(name, s)][keep][:, None, :]).reshape(-1, 9)
                f1.append(float(macro_f1(design.sum(0).reshape(3, 3))))
                dr.append(macro_f1((weights @ design).reshape(B1, 3, 3)))
            draws_of[name] = (float(np.mean(f1)), np.mean(dr, axis=0))
            put_interval(f"{base}/{name}", *draws_of[name], point="macro_f1")
            lo, hi = interval(draws_of[name][1])
            out.append([name, f"{np.mean(f1):.3f}", f"{lo:.3f}", f"{hi:.3f}"])
        return out

    note = "noise variant (primary)" if variant == "noise" else "zero-noise variant (sensitivity check)"
    head = ["condition", "macro-F1", "95 % low", "95 % high"]
    rows = []
    for st, words in (("A", "lower storey, 50 elements"), ("B", "upper storey, 48 elements")):
        rows += [[words] + r for r in score("free", storey == st, f"first_site/{variant}/storey_{st}", {})]
    write_table(f"first_site_{variant}_storeys", f"First site, {note}: macro-F1 of each storey alone",
                ["storey"] + head, rows, "The lower storey shows only concrete, so its value measures false alarms.")
    draws = {}
    rows = score("restricted", np.ones(n, bool), f"first_site/{variant}/restricted", draws)
    for a, b in PAIRS1:
        d = draws[a][1] - draws[b][1]
        put_interval(f"first_site/{variant}/restricted/difference/{a} - {b}", draws[a][0] - draws[b][0], d)
        rows.append([f"{a} minus {b}", f"{draws[a][0] - draws[b][0]:+.3f}"] + [f"{x:+.3f}" for x in interval(d)])
    write_table(f"first_site_{variant}_restricted", f"First site, {note}: only formwork and concrete allowed", head,
                rows,
                "A second reading, designed after development results. It does not replace the main result.")


# --------------------------------------------------------------------------------------------------- second site
STATES2 = ("concrete", "formwork", "starter_bars")
B2, SEED2 = 2_000, 0
MIXED = "S2"                                            # the only storey with two states on 11 November
MAJORITY = {"11nov": {"S1": 0, "S2": 1, "S3": 2}, "18nov": {"S2": 0, "S3": 1}}
READERS = (("dinov2_head", "DINOv2 heads"), ("vjepa2_head", "V-JEPA 2 heads"),
           ("qwen25vl7b_zeroshot", "Qwen2.5-VL-7B, zero-shot"), ("qwen25vl3b_tuned", "Qwen2.5-VL-3B, tuned"),
           ("qwen3vl8b_zeroshot", "Qwen3-VL-8B, zero-shot"), ("qwen3vl4b_zeroshot", "Qwen3-VL-4B, zero-shot"),
           ("qwen3vl4b_tuned", "Qwen3-VL-4B, tuned"))
ITEMS = ("", "_nosite")
SIMULATORS = {"2.5-d": [f"sim25d{i}" for i in ITEMS], "browser": [f"browser{i}" for i in ITEMS],
              "isaac": [f"isaac_{light}{i}" for light in ("varied", "single", "even") for i in ITEMS]}
PAIRS_SIM = (("isaac", "2.5-d"), ("isaac", "browser"), ("browser", "2.5-d"))
PAIRS2 = (("qwen3vl4b_tuned", "qwen3vl4b_zeroshot"), ("qwen3vl4b_tuned", "qwen3vl8b_zeroshot"),
          ("qwen3vl4b_tuned", "qwen25vl3b_tuned"))


class Visit:
    """The crops of one visit and the element resamples that all readers share."""

    def __init__(self, visit):
        crops = read_csv(f"second_site/crops_{visit}.csv")
        self.crop_ix = {r["crop"]: i for i, r in enumerate(crops)}
        self.y = np.array([STATES2.index(r["state"]) for r in crops])
        self.elements = sorted({r["element"] for r in crops})
        e = {k: i for i, k in enumerate(self.elements)}
        self.element = np.array([e[r["element"]] for r in crops])
        self.storey = np.array([k.split("-")[0] for k in self.elements])
        self.storeys = list(dict.fromkeys(r["storey"] for r in crops))
        n = len(self.elements)
        self.true = np.zeros((n, 3))
        np.add.at(self.true, (self.element, self.y), 1)
        rng = np.random.default_rng(SEED2)
        self.weights = np.zeros((B2 + 1, n))
        self.weights[0] = 1                             # row 0 is the point value, rows 1.. are the resamples
        for s in self.storeys:                          # elements are drawn within their storey
            i = np.flatnonzero(self.storey == s)
            for b, d in enumerate(rng.integers(0, len(i), (B2, len(i)))):
                self.weights[b + 1, i] = np.bincount(d, minlength=len(i))

    def score(self, answers, metric, storey=None):
        """Point value and resamples of one reader: balanced accuracy ("ba") or accuracy ("acc")."""
        right = np.zeros_like(self.true)
        np.add.at(right, (self.element, self.y), (answers == self.y).astype(float))
        w = self.weights if storey is None else self.weights * (self.storey == storey)
        n, k = w @ self.true, w @ right
        if metric == "acc":
            return k.sum(1) / n.sum(1)
        return np.nanmean(np.divide(k, n, out=np.full(k.shape, np.nan), where=n > 0), axis=1)

    def element_scores(self, probabilities):
        """Element accuracy and progress error (percentage points), both averaged over the storeys.

        True state of an element: the majority of its crops (a tie drops the element). Answer: the largest mean
        probability over its crops. Progress error: mean over the three states of |answered - true share|."""
        n = len(self.elements)
        total = np.zeros((n, 3))
        np.add.at(total, self.element, probabilities)
        p = total / self.true.sum(1, keepdims=True)
        top = np.abs(p - p.max(1, keepdims=True)) <= 1e-9
        answer = np.where(top.sum(1) == 1, top.argmax(1), -1)
        majority = self.true == self.true.max(1, keepdims=True)
        truth, keep = majority.argmax(1), majority.sum(1) == 1
        acc, err = [], []
        for s in self.storeys:
            m = keep & (self.storey == s)
            acc.append(np.mean(answer[m] == truth[m]))
            err.append(np.mean([abs(np.mean(answer[m] == c) - np.mean(truth[m] == c)) for c in range(3)]))
        return float(np.mean(acc)), 100 * float(np.mean(err))


def second_site(visit):
    v = Visit(visit)
    main = "ba" if visit == "11nov" else "acc"          # 18 November has only two starter-bar crops
    title = "11 November" if visit == "11nov" else "18 November"
    summary = {}
    for crop_type in ("window", "mask"):
        answers, probs = {}, {}
        n = len(v.y)
        for r in read_csv(f"second_site/predictions_{visit}_{crop_type}.csv"):
            key = (r["reader"], r["training_set"], int(r["seed"]))
            i = v.crop_ix[r["crop"]]
            answers.setdefault(key, np.full(n, -1))[i] = STATES2.index(r["answer"])
            probs.setdefault(key, np.zeros((n, 3)))[i] = [float(r[f"p_{s}"]) for s in STATES2]
        assert all((a >= 0).all() for a in answers.values())
        S = {m: {k: v.score(a, m) for k, a in answers.items()} for m in ("ba", "acc")}
        mixed = {k: v.score(a, "ba", MIXED) for k, a in answers.items()} if visit == "11nov" else {}
        E = {k: v.element_scores(p) for k, p in probs.items()}
        rows = []
        for reader, label in READERS:
            # the 3B model has ten sets at seed 0 only, so its main row uses the one set that has every seed
            keys = [k for k in answers if k[0] == reader and (reader != "qwen25vl3b_tuned" or k[1] == "isaac_varied")]
            base = f"second_site/{visit}/{crop_type}/{reader}"
            ba, acc = (np.mean([S[m][k] for k in keys], axis=0) for m in ("ba", "acc"))
            put_interval(base, ba[0], ba[1:], "ba_ci_low", "ba_ci_high", "balanced_accuracy")
            put_interval(base, acc[0], acc[1:], "acc_ci_low", "acc_ci_high", "accuracy")
            el_acc, el_err = (float(np.mean([E[k][j] for k in keys])) for j in (0, 1))
            put(f"{base}/element_accuracy", el_acc)
            put(f"{base}/progress_error_pp", el_err)
            seeds = sorted({k[2] for k in keys})
            per_seed = {m: [float(np.mean([S[m][k][0] for k in keys if k[2] == s])) for s in seeds] for m in S}
            if len(seeds) > 1:
                for m in S:
                    for s, x in zip(seeds, per_seed[m]):
                        put(f"{base}/{m}_seed{s}", x)
                    put(f"{base}/{m}_seed_sd", float(np.std(per_seed[m], ddof=1)))
            mixed_value = None
            if mixed:
                mixed_value = float(np.mean([mixed[k][0] for k in keys]))
                put(f"{base}/ba_mixed_storey", mixed_value)
                if len(seeds) > 1:
                    for s in seeds:
                        put(f"{base}/ba_mixed_storey_seed{s}",
                            float(np.mean([mixed[k][0] for k in keys if k[2] == s])))
            value, draws = (ba[0], ba[1:]) if main == "ba" else (acc[0], acc[1:])
            lo, hi = interval(draws)
            summary[(crop_type, reader)] = (label, float(value), lo, hi, per_seed[main], mixed_value)
            rows.append([label, len(keys), f"{value:.3f}", f"{lo:.3f}", f"{hi:.3f}",
                         " ".join(f"{x:.3f}" for x in per_seed[main]) if len(seeds) > 1 else
                         "one run" if "zero-shot" in label else "seed 0 only",
                         f"{np.std(per_seed[main], ddof=1):.3f}" if len(seeds) > 1 else "",
                         "" if mixed_value is None else f"{mixed_value:.3f}", f"{el_acc:.3f}", f"{el_err:.1f}"])
        if crop_type == "window":
            storey_of_crop = v.storey[v.element]
            a = np.array([MAJORITY[visit][s] for s in storey_of_crop])
            base = f"second_site/{visit}/reference/storey_majority"
            ba, acc = v.score(a, "ba"), v.score(a, "acc")
            put_interval(base, ba[0], ba[1:], "ba_ci_low", "ba_ci_high", "balanced_accuracy")
            put(f"{base}/accuracy", float(acc[0]))
            el_acc, el_err = v.element_scores(np.eye(3)[a])
            put(f"{base}/element_accuracy", el_acc)
            put(f"{base}/progress_error_pp", el_err)
            m = None
            if visit == "11nov":
                m = float(v.score(a, "ba", MIXED)[0])
                put(f"{base}/ba_mixed_storey", m)
            value, draws = (ba[0], ba[1:]) if main == "ba" else (acc[0], acc[1:])
            lo, hi = interval(draws)
            summary["reference"] = float(value)
            rows.append(["Storey majority (reference, uses the labels)", "", f"{value:.3f}", f"{lo:.3f}", f"{hi:.3f}",
                         "", "", "" if m is None else f"{m:.3f}", f"{el_acc:.3f}", f"{el_err:.1f}"])
        write_table(f"second_site_{visit}_{crop_type}",
                    f"Second site, {title}, {crop_type} crops: {len(v.y)} crops, {len(v.elements)} elements",
                    ["reader", "models", "balanced accuracy" if main == "ba" else "accuracy", "95 % low", "95 % high",
                     "seeds", "seed SD", "balanced accuracy, mixed storey", "element accuracy", "progress error (pp)"],
                    rows, f"Interval: bootstrap over elements within each storey, {B2:,} draws, default_rng({SEED2}).")

        # reader differences
        rows = []
        for a, b in PAIRS2:
            for scope, table in (("", S[main]), ("_mixed_storey", mixed)):
                if not table:
                    continue
                pick = lambda r: np.mean([x for k, x in table.items() if k[0] == r
                                          and (r != "qwen25vl3b_tuned" or k[1] == "isaac_varied")], axis=0)
                d = pick(a) - pick(b)
                put_interval(f"second_site/{visit}/{crop_type}/difference/{a} - {b}/{main}{scope}", d[0], d[1:])
                rows.append([f"{a} minus {b}", "mixed storey" if scope else "all storeys", f"{d[0]:+.3f}"]
                            + [f"{x:+.3f}" for x in interval(d[1:])])
        write_table(f"second_site_{visit}_{crop_type}_differences",
                    f"Second site, {title}, {crop_type} crops: paired differences in "
                    + ("balanced accuracy" if main == "ba" else "accuracy"),
                    ["difference", "storeys", "value", "95 % low", "95 % high"], rows)

        # error rate of each true state in each storey, mean over the models of a reader (counted after scoring)
        rows = []
        for st in v.storeys:
            for c, state in enumerate(STATES2):
                m = (v.storey[v.element] == st) & (v.y == c)
                if not m.any():
                    continue
                for reader, label in READERS:
                    keys = [k for k in answers
                            if k[0] == reader and (reader != "qwen25vl3b_tuned" or k[1] == "isaac_varied")]
                    x = float(np.mean([np.mean(answers[k][m] != c) for k in keys]))
                    put(f"second_site/{visit}/{crop_type}/{reader}/error_{st}_{state}", x)
                    rows.append([st, state, int(m.sum()), label, len(keys), f"{100 * x:.1f}"])
        write_table(f"second_site_{visit}_{crop_type}_errors",
                    f"Second site, {title}, {crop_type} crops: wrong answers by storey and true state",
                    ["storey", "true state", "crops", "reader", "models", "wrong (%)"], rows,
                    "S2 is the mixed storey of 11 November. Counted after scoring." if visit == "11nov" else
                    "Counted after scoring.")

        # simulator differences: mean over the training sets of a simulator, then over the seeds with all ten sets
        rows = []
        for reader in ("dinov2_head", "vjepa2_head", "qwen25vl3b_tuned"):
            seeds = [s for s in (0, 1, 2) if all((reader, t, s) in answers for g in SIMULATORS.values() for t in g)]
            for metric, scope, table in ((main, "", S[main]), ("ba", "_mixed_storey", mixed)):
                if not table:
                    continue
                g = {name: np.array([np.mean([table[(reader, t, s)] for t in sets], axis=0) for s in seeds])
                     for name, sets in SIMULATORS.items()}
                for a, b in PAIRS_SIM:
                    d = g[a].mean(0) - g[b].mean(0)
                    base = f"second_site/{visit}/{crop_type}/simulator_difference/{reader}/{a} - {b}/{metric}{scope}"
                    put_interval(base, d[0], d[1:])
                    per = (g[a] - g[b])[:, 0]
                    for i, x in enumerate(per):
                        put(f"{base}/seed{i}", float(x))
                    rows.append([reader, f"{a} minus {b}", "mixed storey" if scope else "all storeys", f"{d[0]:+.3f}"]
                                + [f"{x:+.3f}" for x in interval(d[1:])] + [" ".join(f"{x:+.3f}" for x in per)])
        write_table(f"second_site_{visit}_{crop_type}_simulators",
                    f"Second site, {title}, {crop_type} crops: differences between the simulators",
                    ["reader", "difference", "storeys", "value", "95 % low", "95 % high", "seeds"], rows,
                    "Mean over the training sets of each simulator (2.5-D: 2, browser: 2, Isaac Sim: 6). Post hoc.")

        # every training set
        if crop_type == "window":
            rows = []
            for reader in ("dinov2_head", "vjepa2_head", "qwen25vl3b_tuned"):
                for t in sum(SIMULATORS.values(), []):
                    per = {s: float(S[main][(reader, t, s)][0]) for s in (0, 1, 2) if (reader, t, s) in answers}
                    for s, x in per.items():
                        put(f"second_site/{visit}/window/{reader}/{t}/{main}_seed{s}", x)
                    x = list(per.values())
                    rows.append([reader, t, f"{np.mean(x):.3f}", f"{np.std(x, ddof=1):.3f}" if len(x) > 1 else "",
                                 " ".join(f"{q:.3f}" for q in x)])
            write_table(f"second_site_{visit}_training_sets",
                        f"Second site, {title}, window crops: every training set",
                        ["reader", "training set", "balanced accuracy" if main == "ba" else "accuracy", "seed SD",
                         "seeds"], rows)
    return summary


# ------------------------------------------------------------------------------------------------------- flights
B3, SEED3 = 2_000, 0
METRICS3 = ("coverage", "path_m", "refused", "success")


def flight_value(row, metric):
    if metric == "coverage":
        return int(row["columns_viewed"]) / int(row["columns_reachable"])
    return float(row[metric])


def mean_draws3(values):
    values = np.asarray(values, float)
    idx = np.random.default_rng(SEED3).integers(0, len(values), size=(B3, len(values)))
    return values[idx].mean(axis=1)


SAME_SCENE = "H36"                                      # its true map and start equal those of six training scenes


def flights_heldout():
    rows = read_csv("flights/heldout40.csv")            # scenes H01 to H40 are in the order of their names
    for mode, policies, pairs in (
            ("deterministic", ("learned", "greedy", "hybrid", "oracle", "learned_before_isaac"),
             (("learned", "greedy"), ("learned", "hybrid"), ("hybrid", "greedy"))),
            ("sampled", ("learned", "hybrid", "learned_before_isaac"), (("learned", "hybrid"),))):
        table, out, diffs, note = {}, [], [], ""
        for p in policies:
            r = sorted((x for x in rows if x["mode"] == mode and x["policy"] == p), key=lambda x: x["scene"])
            assert len(r) == 40
            table[p] = r
            base = f"flights/heldout40/{mode}/{p}"
            m = {q: float(np.mean([flight_value(x, q) for x in r])) for q in METRICS3 + ("steps",)}
            for q, x in m.items():
                put(f"{base}/{q}", x)
            cov = [flight_value(x, "coverage") for x in r]
            put(f"{base}/coverage_sd", float(np.std(cov, ddof=1)))
            done = sum(int(x["success"]) for x in r)
            put(f"{base}/complete_flights", done)
            lo, hi = interval(mean_draws3(cov))
            put(f"{base}/coverage_ci_low", lo)
            put(f"{base}/coverage_ci_high", hi)
            out.append([p, f"{m['coverage']:.3f}", f"{lo:.3f}", f"{hi:.3f}", f"{done} of 40", f"{m['path_m']:.1f}",
                        f"{m['refused']:.1f}"])
        if mode == "deterministic":
            x = float(np.mean([flight_value(r, "coverage") for r in table["learned"] if r["scene"] != SAME_SCENE]))
            put(f"flights/heldout40/{mode}/learned/coverage_without_{SAME_SCENE}", x)
            note = (f" Scene {SAME_SCENE} has the same true map and start as six training scenes; without it the "
                    f"learned policy covers {x:.3f}.")
        for a, b in pairs:                              # the stored score file pairs the scenes in their test order
            ra, rb = (sorted(table[p], key=lambda x: int(x["scene_number"])) for p in (a, b))
            assert [x["scene"] for x in ra] == [x["scene"] for x in rb]
            for q in METRICS3 + ("columns_viewed",):
                d = np.array([flight_value(x, q) - flight_value(z, q) for x, z in zip(ra, rb)])
                put_interval(f"flights/heldout40/{mode}/difference/{a} - {b}/{q}", d.mean(), mean_draws3(d))
                if q != "columns_viewed":
                    diffs.append([f"{a} minus {b}", q, f"{d.mean():+.3f}"]
                                 + [f"{x:+.3f}" for x in interval(mean_draws3(d))])
        write_table(f"flights_heldout40_{mode}", f"40 held-out scenes, {mode} actions, one flight per scene",
                    ["policy", "coverage", "95 % low", "95 % high", "complete flights", "path (m)",
                     "refused steps per flight"], out,
                    f"Interval: bootstrap over scenes sorted by name, {B3:,} draws, default_rng({SEED3}).{note}")
        write_table(f"flights_heldout40_{mode}_differences", f"40 held-out scenes, {mode} actions: paired differences",
                    ["difference", "metric", "value", "95 % low", "95 % high"], diffs)


def flights_random():
    levels = ("low", "mid", "high")
    table, out = {}, []
    for r in read_csv("flights/random150.csv"):
        table.setdefault(r["policy"], {})[(int(r["storey_seed"]), r["prop_density"])] = r
    for p in ("learned", "learned_rules_off", "learned_before_rules", "learned_before_isaac", "greedy", "hybrid",
              "oracle"):
        assert len(table[p]) == 150
        row = [p]
        for lv in levels + ("pooled",):
            sel = [r for (s, k), r in table[p].items() if lv in (k, "pooled")]
            m = {q: float(np.mean([flight_value(x, q) for x in sel])) for q in ("coverage", "path_m", "success")}
            for q, x in m.items():
                put(f"flights/random150/{p}/{lv}/{q}", x)
            row.append(f"{m['coverage']:.3f}")
        out.append(row + [f"{round(150 * m['success'])} of 150"])
    diffs, density = [], {}
    seeds = sorted({s for s, _ in table["learned"]})
    idx = np.random.default_rng(SEED3).integers(0, len(seeds), size=(B3, len(seeds)))    # one draw for all densities
    for b in ("greedy", "learned_rules_off", "learned_before_rules"):
        D = np.array([[flight_value(table["learned"][(s, lv)], "coverage") - flight_value(table[b][(s, lv)], "coverage")
                       for lv in levels] for s in seeds])
        for j, lv in enumerate(levels + ("pooled",)):
            x = D.mean() if lv == "pooled" else D[:, j].mean()
            d = D[idx].mean(axis=(1, 2)) if lv == "pooled" else D[:, j][idx].mean(axis=1)
            put_interval(f"flights/random150/difference/learned - {b}/{lv}", x, d)
            diffs.append([f"learned minus {b}", lv, f"{x:+.3f}"] + [f"{q:+.3f}" for q in interval(d)])
            if b == "greedy":
                density[lv] = interval(1 + d)           # greedy covers every column, so this is learned's own interval
    write_table("flights_random150", "150 random storeys: coverage by prop density, deterministic actions",
                ["policy", "low", "mid", "high", "pooled", "complete flights"], out,
                "Prop spacing: low 1.4 to 1.6 m, mid 1.1 to 1.4 m, high 0.9 to 1.1 m.")
    write_table("flights_random150_differences", "150 random storeys: paired differences in coverage",
                ["difference", "prop density", "value", "95 % low", "95 % high"], diffs,
                f"Interval: bootstrap over the 50 floor plans, {B3:,} draws, default_rng({SEED3}).")

    # the learned policy with sampled actions, flown three times on the same storeys (three seeds of the action draws)
    rows, out = read_csv("flights/random150_sampled.csv"), []
    assert len(rows) == 450
    for lv in levels + ("pooled",):
        sel = {i: [r for r in rows if int(r["action_seed"]) == i and lv in (r["prop_density"], "pooled")]
               for i in (0, 1, 2)}
        base = f"flights/random150_sampled/learned/{lv}"
        m = {q: [float(np.mean([flight_value(x, q) for x in sel[i]])) for i in sel] for q in
             ("coverage", "path_m", "success")}
        for i, x in enumerate(m["coverage"]):
            put(f"{base}/coverage_action_seed{i}", x)
        put(f"{base}/coverage_sd", float(np.std(m["coverage"], ddof=1)))
        for q, x in m.items():
            put(f"{base}/{q}", float(np.mean(x)))
        out.append([lv, f"{np.mean(m['coverage']):.3f}", " ".join(f"{x:.3f}" for x in m["coverage"]),
                    f"{np.std(m['coverage'], ddof=1):.3f}", f"{np.mean(m['path_m']):.1f}",
                    f"{100 * np.mean(m['success']):.1f}"])
    write_table("flights_random150_sampled", "150 random storeys: the learned policy with sampled actions",
                ["prop density", "coverage", "seeds of the action draws", "SD", "path (m)", "complete flights (%)"],
                out)
    return density


# -------------------------------------------------------------------------------------------- output, comparison
TABLES = []


def write_table(name, title, head, rows, note=""):
    with open(RESULTS / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)
    md = [f"### {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    TABLES.append("\n".join(md + (["", note] if note else [])) + "\n")


def compare(first):
    """PASS or FAIL for every expected value; returns (passed, failed, skipped)."""
    lines, passed, failed, skipped = [], 0, 0, 0
    for name in ("first_site", "second_site", "flights"):
        doc = json.loads((EXPECTED / f"{name}.json").read_text(encoding="utf-8"))
        for e in doc["values"]:
            tol = doc["tolerance_full"] if e["stored"] == "full" else doc["tolerance_rounded"]
            if name == "first_site" and not first:
                skipped += 1
                lines.append(["SKIP", e["id"], e["value"], "", "", tol, e["source"], e["key"]])
                continue
            got = VALUES.get(e["id"])
            ok = got is not None and abs(got - e["value"]) <= tol
            passed, failed = passed + ok, failed + (not ok)
            lines.append(["PASS" if ok else "FAIL", e["id"], e["value"], "" if got is None else got,
                          "" if got is None else f"{abs(got - e['value']):.2e}", tol, e["source"], e["key"]])
            print(f"{'PASS' if ok else 'FAIL'}  {e['id']}  stored {e['value']:.6g}  "
                  + ("not computed" if got is None else f"computed {got:.6g}"))
    with open(RESULTS / "comparison.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["verdict", "value", "stored", "computed", "difference", "tolerance", "source file", "source key"])
        w.writerows(lines)
    return passed, failed, skipped


def figure(second, first):
    """Accuracy on the two sites, or on the second site alone (then under another name). Returns the name of the
    files without the ending, or None if matplotlib is not installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    name = "figure_accuracy" if first else "figure_accuracy_second_site"
    sim, zero, coded = "#0072B2", "#D55E00", "#5b6470"
    fig, axes = plt.subplots(1, 2 if first else 1, figsize=(9.5 if first else 5.2, 3.4), squeeze=False)
    a, b = axes[0][0], axes[0][-1]
    names = (("plain", "Plain", sim), ("appearance", "Appearance", sim), ("clutter", "Clutter", sim),
             ("vlm_qwen25vl7b", "Qwen2.5-VL-7B, zero-shot", zero), ("constant_concrete", "Always concrete", coded))
    for i, (k, label, col) in enumerate(names[::-1] if first else ()):
        g = lambda q: VALUES.get(f"first_site/noise/{k}/{q}")
        a.plot([g("ci_low"), g("ci_high")], [i, i], color=col, lw=2)
        a.plot(g("macro_f1"), i, "o", color=col, ms=7)
        if g("seed1") is not None:
            a.plot([g(f"seed{s}") for s in range(3)], [i - 0.25] * 3, "o", color=col, ms=3, alpha=0.6)
        if g("heldout_renders") is not None:
            a.plot(g("heldout_renders"), i, "D", mfc="white", mec=col, ms=5)
    if first:
        a.set_yticks(range(len(names)), [x[1] for x in names[::-1]])
        a.set_xlabel("Macro-F1, first site\n(diamond: held-out renders)")
    order = [r for r, _ in READERS][::-1]
    for i, r in enumerate(order):
        label, value, lo, hi, seeds, mixed = second[("window", r)]
        col = zero if "zero-shot" in label else sim
        b.plot([lo, hi], [i, i], color=col, lw=2)
        b.plot(value, i, "o", color=col, ms=7)
        b.plot(mixed, i, "s", mfc="white", mec=col, ms=5)
        if len(seeds) > 1:
            b.plot(seeds, [i - 0.25] * len(seeds), "o", color=col, ms=3, alpha=0.6)
    b.axvline(second["reference"], color="#1f2630", lw=0.8, ls="--")
    b.set_yticks(range(len(order)), [second[("window", r)][0] for r in order])
    b.set_xlabel("Balanced accuracy, second site\n(square: mixed storey)")
    for ax in axes[0]:
        ax.grid(axis="x", color="#d9dde3", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(RESULTS / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-figure", action="store_true", help="do not draw the figure")
    args = ap.parse_args()
    start = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)
    first = (DATA / LABELS1).exists()
    for variant in ("noise", "zero") if first else ():
        first_site(variant)
        first_site_more(variant)
    second = second_site("11nov")
    second_site("18nov")
    flights_heldout()
    flights_random()
    drawn = None if args.no_figure else figure(second, first)
    passed, failed, skipped = compare(first)
    missing = "" if first else (f"First site: data/{LABELS1} is not in this copy, so its tables were not recomputed "
                                f"and {skipped} stored values were not compared.")
    head = "# Recomputed tables\n\n" + (missing + "\n\n" if missing else "")
    (RESULTS / "tables.md").write_bytes((head + "\n".join(TABLES)).encode("utf-8"))
    seconds = time.perf_counter() - start
    doc = {"passed": passed, "failed": failed, "skipped": skipped, "seconds": round(seconds, 1),
           "numpy": np.__version__, "values": VALUES}
    (RESULTS / "results.json").write_bytes((json.dumps(doc, indent=1) + "\n").encode("utf-8"))
    print(f"\n{passed} values PASS, {failed} values FAIL, {len(VALUES)} values computed, {seconds:.1f} s")
    if missing:
        print(missing)
    print("Tables: results/tables.md")
    print("Figure: " + (f"results/{drawn}.pdf and .png" if drawn else "not drawn"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
