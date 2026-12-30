"""final_kat2_summary.py -- CMP 728: one table of the two-floor course test and of its Kat_2-alone runs, copied from
the frozen scorer's outputs (protocol Section 37, D101 (d)).

COURSE TEST, user labels. It COPIES numbers from the JSON files that run_final_kat2.sh has the frozen score.py write,
and from analysis/kat2_confirmatory.json; it never recomputes a metric. The markdown rounds the copied values to three
decimals for display only.

Read, for each variant v in noise (the primary test) and zero (the sensitivity analysis), from --scores-dir:
  final_kat12_<v>.json                  both floors, the registered analysis (D101 (d) 1-2), with the v1 twin
                                        secondary and, when the retest export exists, the pass-1 / pass-2 agreement
  final_kat12_restricted_<v>.json       both floors, the registered secondary analysis (D30): the restricted decision
  final_kat12_twin_<tw>_<v>.json        both floors, twin fidelity of tw in v2 (registered next to v1, Section 17),
                                        v1f and v1f_s2 (descriptive) (D101 (d) 4)
  final_kat2_<v>.json, final_kat2_restricted_<v>.json, final_kat2_twin_<tw>_<v>.json
                                        Kat_2 alone, descriptive (D101 (d) 7): the same analyses, twins included
and --confirmatory (E2-C1 and E2-C2, D101 (d) 6).
Checks (each refuses with exit 1; nothing is written): every file exists and is a result of the frozen scorer (sha256
29301e55...) with course (user) labels, the expected variant and floors (Kat_1 Kat_2, or Kat_2 alone), B 10000 and
seed 0, and a pass-1 labels input with the sha256 of --labels; the pass-1 / pass-2 agreement (label-only) is the same
in both variants; the confirmatory file was written with the same scorer and labels, and its registered clutter seed
mean (exact) equals the registered two-floor file's for each variant; the outputs do not exist (never overwritten).

Copied per analysis: per model the status, seeds, completeness, the macro-F1 seed mean (float and exact) with its 95%
interval, the per-seed values and intervals, per-class precision, recall and F1 (pooled over seeds and as seed means)
and the confusion matrices (summed over seeds and as seed means) exactly as the scorer gives them; the paired
differences; H1 and H2 as the scorer states them; sim_to_real; the floor progress error (per floor and all floors);
coverage; twin fidelity; the agreement; the scorer's data counts (no per-column table) and its warnings.
Twin limitations (D32 (c), Section 16): next to every twin number (the twin tables, and per analysis with a twin) the
summary states which of Section 13's twin limitations apply to that twin version: item 3 (one Kat_2 training frame at
exactly 1.00 s from a selected test frame not held out) to v1 only; item 4 (the initial point cloud from the full SfM
model, held-out frames included) to v1, v1f and v1f_s2; v2 removes both (Section 17, D33). The residual limitation of
Section 17 (D35 (e): intrinsics, poses and track linkage from the full SfM) holds for every twin.
Not copied: the development agent labels' scores on Kat_2 (scores/devkat2_<v>.json) and the label-source comparison
(analysis/label_source_kat2.json). They describe labels that a language model made for the doctoral work and
are not part of the reported results (D42 c3, D48, D101 (f)); the summary names them only.
What marks them (not_copied.markers): the frozen scorer writes
no show_to_user field, so the devkat2 files are marked by development_only true and the DEVELOPMENT label tag; the
label-source file carries show_to_user false.

    python -B scripts/cmp728/final_kat2_summary.py --scores-dir work/out/cmp728/scores \
        --confirmatory work/out/cmp728/analysis/kat2_confirmatory.json \
        --labels work/out/cmp728/labels/user_kat12/user_labels_pass1.json \
        --out work/out/cmp728/analysis/final_kat2_summary.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

SCRIPT = Path(__file__).resolve()
HERE = SCRIPT.parent
ROOT = HERE.parents[1]

FROZEN_SCORER_SHA256 = "29301e55d9a903122eeff262bf2786d60da9977230364d2c690ec3ff8a0bba8b"
B, SEED = 10000, 0
VARIANTS = ("noise", "zero")
VARIANT_ROLE = {"noise": "primary test (localizer noise)", "zero": "sensitivity analysis (zero pose noise)"}
TWO, KAT2 = ["Kat_1", "Kat_2"], ["Kat_2"]
FILES = {                                                  # analysis key -> (file pattern, floors)
    "two_floors_registered": ("final_kat12_{v}.json", TWO),
    "two_floors_restricted": ("final_kat12_restricted_{v}.json", TWO),
    "two_floors_twin_v2": ("final_kat12_twin_v2_{v}.json", TWO),
    "two_floors_twin_v1f": ("final_kat12_twin_v1f_{v}.json", TWO),
    "two_floors_twin_v1f_s2": ("final_kat12_twin_v1f_s2_{v}.json", TWO),
    "kat2_registered": ("final_kat2_{v}.json", KAT2),
    "kat2_restricted": ("final_kat2_restricted_{v}.json", KAT2),
    "kat2_twin_v2": ("final_kat2_twin_v2_{v}.json", KAT2),
    "kat2_twin_v1f": ("final_kat2_twin_v1f_{v}.json", KAT2),
    "kat2_twin_v1f_s2": ("final_kat2_twin_v1f_s2_{v}.json", KAT2),
}
ROLES = {"two_floors_registered": "registered (D101 (d) 1-2, 5): primary for noise, sensitivity for zero",
         "two_floors_restricted": "registered secondary (D30): the decision restricted to formwork / concrete",
         "kat2_registered": "descriptive (D101 (d) 7): the registered analysis on Kat_2 alone",
         "kat2_restricted": "descriptive (D101 (d) 7): the restricted decision on Kat_2 alone",
         "kat2_twins": "descriptive (D101 (d) 7): twin fidelity of v1, v2, v1f and v1f_s2 on Kat_2 alone"}
TWINS = {"v1": ("two_floors_registered", "registered secondary (as in the Kat_1 runs)"),
         "v2": ("two_floors_twin_v2", "registered to be reported next to v1 (Section 17)"),
         "v1f": ("two_floors_twin_v1f", "descriptive (D101 (d) 4)"),
         "v1f_s2": ("two_floors_twin_v1f_s2", "descriptive (D101 (d) 4)")}
TWINS_KAT2 = {"v1": ("kat2_registered", "descriptive (D101 (d) 7)"),
              "v2": ("kat2_twin_v2", "descriptive (D101 (d) 7)"),
              "v1f": ("kat2_twin_v1f", "descriptive (D101 (d) 7)"),
              "v1f_s2": ("kat2_twin_v1f_s2", "descriptive (D101 (d) 7)")}
TWIN_OF = {key: tw for table in (TWINS, TWINS_KAT2) for tw, (key, _) in table.items()}    # analysis key -> twin
# Section 13 items 3 and 4, reported next to every twin number (D32 (c)); which twin versions they apply to: D33 (v2
# removes both), D36 (v1f: the v2 training sets, the original SfM cloud), D38 (v1f_s2: v1f with another draw seed).
TWIN_ITEM_3 = ("Section 13 item 3: one Kat_2 training frame (name removed) lies exactly 1.00 s from a "
               "selected test frame and was not held out (floating-point rounding in the v1 holdout); Section 13 notes "
               "that this test frame has no gated twin row")
TWIN_ITEM_4 = ("Section 13 item 4: the initial point cloud comes from the full SfM model, whose point positions and "
               "colours were estimated with all registered frames, held-out ones included; the twin's PSNR and "
               "twin-fidelity numbers are therefore, if anything, optimistic")
TWIN_EXACT_HOLDOUT = "item 3 does not apply: trained on the v2 training sets, with the exact holdout (D36)"
TWIN_V2_RESIDUAL = ("items 3 and 4 do not apply: v2 holds the frame of item 3 out and re-triangulates its initial "
                    "cloud from the kept frames only (D33); the residual limitation of every twin remains (Section 17, "
                    "D35 (e)): the shared intrinsics, the kept frames' poses and the track linkage come from the "
                    "original SfM, which used all frames, held-out ones included")
TWIN_LIMITATIONS = {
    "v1": {"section_13_items": [3, 4], "text": [TWIN_ITEM_3, TWIN_ITEM_4]},
    "v2": {"section_13_items": [], "text": [TWIN_V2_RESIDUAL]},
    "v1f": {"section_13_items": [4], "text": [TWIN_ITEM_4, TWIN_EXACT_HOLDOUT]},
    "v1f_s2": {"section_13_items": [4],
               "text": [TWIN_ITEM_4, TWIN_EXACT_HOLDOUT + "; v1f_s2 is v1f with another seed of the 600,000-point draw "
                                                          "(D38)"]},
}
TWIN_SHORT = {"v1": "items 3, 4", "v2": "neither (residual, Section 17)", "v1f": "item 4", "v1f_s2": "item 4"}
MODEL_KEYS = ("status", "reason", "pre_registered", "seeds", "missing_seeds", "extra_seeds", "complete", "macro_f1",
              "macro_f1_exact", "ci95", "per_seed", "per_seed_ci95", "per_class_pooled", "per_class_seed_mean",
              "confusion_sum", "confusion_seed_mean")
DATA_KEYS = ("n_manifest_crops", "n_crops_on_evaluated_floors", "n_scored_columns", "n_scored_crops",
             "classes_present", "scored_columns_per_class", "scored_crops_per_class", "excluded_columns",
             "excluded_crops", "unlabeled_columns", "unlabeled_crops", "labeled_columns_without_crops", "per_floor",
             "labels", "manifest")
TWIN_KEYS = ("status", "reason", "viewpoints", "data", "real_minus_twin", "models")
NOT_COPIED = {"devkat2": "scores/devkat2_noise.json, scores/devkat2_zero.json (development agent labels on Kat_2)",
              "label_source": "analysis/label_source_kat2.json (agent labels against the user's labels on Kat_2)",
              "why": "they describe machine labels of the doctoral work, not reported results (D42 c3, D48, D101 (f))",
              "markers": "the frozen scorer writes no show_to_user field: scores/devkat2_<v>.json carry development_only "
                         "true and the label tag 'DEVELOPMENT, agent labels (not the course test)' (label_source.tag); "
                         "analysis/label_source_kat2.json carries show_to_user false"}
NOTES = [
    "Ground truth (D100): the course Kat_2 labels are not independent of the PhD's K2LAB labels; the same person "
    "labelled the same floor's columns for the sealed K2LAB test on 26 October 2026 (46 of the course's Kat_2 columns "
    "are K2LAB columns). They are the user's own answers, given on a page with no prediction or score. The Kat_1 "
    "labels' reading (D41) also applies to the Kat_1 half of the two-floor test.",
    "H1 and H2 keep their definitions and are evaluated over both floors (D101 (d) 5). The Kat_1-only result of "
    "Section 25 stays as reported; neither result replaces the other (D31 (c)).",
    "The restricted decision is the registered secondary analysis (D30). Its H1 and H2 fields are secondary readings "
    "only; the H1 and H2 verdicts are those of the registered analysis (as in D44).",
    "The Kat_2-alone results are descriptive (D101 (d) 7).",
    "macro-F1 is the frozen scorer's: the mean of the per-class F1 over the classes present among the scored columns; "
    "an invalid or missing answer is an error of the true class (score.py). The classes present are copied per "
    "analysis (data.classes_present).",
    "Twin numbers (D32 (c), Section 16): the twin limitations of Section 13 are stated next to every twin number (the "
    "twin tables' limitations, and twin_limitations per analysis). Item 3: one Kat_2 training frame at exactly 1.00 s "
    "from a selected test frame was not held out; it applies to v1 only. Item 4: the initial point cloud comes from the "
    "full SfM model, held-out frames included, so the twin numbers are, if anything, optimistic; it applies to v1, v1f "
    "and v1f_s2. v2 removes both (Section 17, D33); the residual limitation of every twin, v2 included, is that the "
    "intrinsics, the kept frames' poses and the track linkage come from the original SfM, which used all frames "
    "(Section 17, D35 (e)). Sections 17-23 give what v2, v1f and v1f_s2 change and their readings.",
    "The intervals are 95% percentile intervals of the scorer's column bootstrap (B 10000, seed 0); they cover column "
    "sampling only, not training-seed variance (as in D46).",
]


class Refused(Exception):
    """A check failed; nothing is written."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rel(path: Path | str) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def load(path: Path) -> tuple[dict, str]:
    try:
        data = Path(path).read_bytes()
    except OSError:
        raise Refused(f"{path} is missing or cannot be read") from None
    try:
        return json.loads(data.decode("utf-8")), sha256_bytes(data)
    except ValueError:
        raise Refused(f"{path} is not a UTF-8 JSON file") from None


def input_sha(doc: dict, role: str) -> str | None:
    for entry in doc.get("inputs") or []:
        if entry.get("role") == role:
            return entry.get("sha256")
    return None


def check_score_doc(doc: dict, path: Path, variant: str, floors: list[str], labels_sha: str) -> None:
    problems = []
    if doc.get("script_sha256") != FROZEN_SCORER_SHA256:
        problems.append("not written by the frozen scorer")
    if doc.get("development_only") is not False or (doc.get("label_source") or {}).get("labeler") != "user":
        problems.append("not a course (user-label) result")
    st = doc.get("settings") or {}
    if doc.get("variant") != variant or st.get("variant") != variant:
        problems.append(f"not variant {variant}")
    if st.get("floors") != floors:
        problems.append(f"floors {st.get('floors')} instead of {floors}")
    if st.get("bootstrap_b") != B or st.get("bootstrap_seed") != SEED:
        problems.append("B or the bootstrap seed is not 10000 / 0")
    if input_sha(doc, "labels_pass1") != labels_sha:
        problems.append("scored with another pass-1 labels file than --labels")
    if problems:
        raise Refused(f"{path}: " + "; ".join(problems))


def twin_copy(tf: dict) -> dict:
    return {k: tf[k] for k in TWIN_KEYS if k in tf}


def analysis_copy(doc: dict, path: Path, digest: str, key: str) -> dict:
    """The scorer's numbers of one result file, copied (no per-column table), with the twin limitations of its twin."""
    sec = doc["secondary"]
    fpe = sec["floor_progress_error"]
    tw = TWIN_OF.get(key)
    return {
        "file": {"path": rel(path), "sha256": digest, "written_at": doc.get("written_at")},
        "floors": doc["settings"]["floors"], "variant": doc["variant"], "variant_role": doc["settings"]["variant_role"],
        "label_tag": doc["label_source"]["tag"],
        "data": {k: doc["data"][k] for k in DATA_KEYS if k in doc["data"]},
        "confusion_columns": doc["settings"]["confusion_columns"],
        "models": {name: {k: m[k] for k in MODEL_KEYS if k in m} for name, m in doc["models"].items()},
        "differences": doc["differences"],
        "hypotheses": doc["hypotheses"],
        "sim_to_real": doc.get("sim_to_real"),
        "floor_progress_error": {"status": fpe.get("status"),
                                 "models": {name: {k: rec[k] for k in ("per_floor", "all_floors", "complete") if k in rec}
                                            for name, rec in (fpe.get("models") or {}).items()}},
        "coverage": sec.get("coverage"),
        "twin_fidelity": twin_copy(sec["twin_fidelity"]),
        "twin_version": tw,
        "twin_limitations": TWIN_LIMITATIONS[tw] if tw else None,
        "agreement": doc.get("agreement"),
        "warnings": doc.get("warnings"),
    }


def macro_table(sets: dict) -> dict:
    """Per model: macro-F1 (seed mean), exact, interval, per seed and completeness of every analysis and variant."""
    out: dict = {}
    for key, per_variant in sets.items():
        for variant, a in per_variant.items():
            for name, m in a["models"].items():
                cell = {k: m.get(k) for k in ("status", "complete", "macro_f1", "macro_f1_exact", "ci95", "per_seed")}
                out.setdefault(name, {}).setdefault(key, {})[variant] = cell
    return out


def confirmatory_copy(doc: dict, path: Path, digest: str, labels_sha: str, registered: dict) -> dict:
    problems = []
    if (doc.get("scorer") or {}).get("sha256") != FROZEN_SCORER_SHA256:
        problems.append("not scored by the frozen scorer")
    if (doc.get("labels") or {}).get("sha256") != labels_sha:
        problems.append("made with another labels file than --labels")
    st = doc.get("settings") or {}
    if st.get("floors") != TWO or st.get("bootstrap_b") != B or st.get("bootstrap_seed") != SEED:
        problems.append("its floors, B or seed differ")
    for variant in VARIANTS:
        theirs = (((doc.get("variants") or {}).get(variant) or {}).get("models") or {}).get("clutter") or {}
        mine = registered[variant]["models"].get("clutter") or {}
        if theirs.get("macro_f1_exact") != mine.get("macro_f1_exact"):
            problems.append(f"its registered clutter seed mean ({variant}) is not the registered two-floor file's")
    if problems:
        raise Refused(f"{path}: " + "; ".join(problems))
    variants = {}
    for variant in VARIANTS:
        v = doc["variants"][variant]
        variants[variant] = {
            "role": v.get("role"),
            "data": {k: v["data"].get(k) for k in ("n_scored_columns", "n_scored_crops", "classes_present")},
            "models": {name: {k: m.get(k) for k in ("status", "complete", "macro_f1", "macro_f1_exact", "ci95",
                                                     "per_seed")} for name, m in v["models"].items()},
            "readings": v["readings"]}
    return {"file": {"path": rel(path), "sha256": digest, "written_at": doc.get("written_at")},
            "rule": doc.get("rule"), "comparisons": doc.get("comparisons"), "readings": doc.get("readings"),
            "variants": variants, "cross_checks": doc.get("cross_checks"), "warnings": doc.get("warnings")}


def build(scores_dir: Path, confirmatory: Path, labels: Path) -> dict:
    try:
        labels_sha = sha256_bytes(Path(labels).read_bytes())
    except OSError:
        raise Refused(f"{labels} cannot be read") from None
    sets: dict = {key: {} for key in FILES}
    files: dict = {}
    pass2: dict = {}
    for variant in VARIANTS:
        for key, (pattern, floors) in FILES.items():
            path = Path(scores_dir) / pattern.format(v=variant)
            doc, digest = load(path)
            check_score_doc(doc, path, variant, floors, labels_sha)
            sets[key][variant] = analysis_copy(doc, path, digest, key)
            files[f"{key}_{variant}"] = {"path": rel(path), "sha256": digest}
            if key == "two_floors_registered":
                pass2[variant] = input_sha(doc, "labels_pass2")
    ag = {v: sets["two_floors_registered"][v]["agreement"] for v in VARIANTS}
    if ag["noise"] != ag["zero"] or pass2["noise"] != pass2["zero"]:
        raise Refused("the pass-1 / pass-2 agreement (or its pass-2 file) differs between the noise and zero runs")
    conf_doc, conf_sha = load(Path(confirmatory))
    conf = confirmatory_copy(conf_doc, Path(confirmatory), conf_sha, labels_sha, sets["two_floors_registered"])
    files["confirmatory"] = {"path": rel(confirmatory), "sha256": conf_sha}

    def twin_table(table: dict) -> dict:
        return {v: {tw: {"role": role, "file": sets[key][v]["file"]["path"], **sets[key][v]["twin_fidelity"],
                         "limitations": TWIN_LIMITATIONS[tw]}
                    for tw, (key, role) in table.items()} for v in VARIANTS}
    return {
        "what": "CMP 728 course test on both floors (Kat_1 + Kat_2) with the user's labels, and its Kat_2-alone runs: "
                "numbers COPIED from the frozen scorer's outputs and from the confirmatory analysis (protocol Section "
                "37, D101 (d)); nothing is recomputed here",
        "script": rel(SCRIPT), "script_sha256": sha256_bytes(SCRIPT.read_bytes()),
        "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "labels": {"path": rel(labels), "sha256": labels_sha, "pass2_sha256": pass2["noise"]},
        "scorer_sha256": FROZEN_SCORER_SHA256, "bootstrap": {"b": B, "seed": SEED},
        "variants": VARIANT_ROLE, "roles": ROLES,
        "macro_f1": macro_table({k: sets[k] for k in ("two_floors_registered", "two_floors_restricted",
                                                     "kat2_registered", "kat2_restricted")}),
        "hypotheses": {"registered_two_floors": {v: sets["two_floors_registered"][v]["hypotheses"] for v in VARIANTS},
                       "restricted_two_floors_secondary_reading": {v: sets["two_floors_restricted"][v]["hypotheses"]
                                                                  for v in VARIANTS},
                       "kat2_alone_descriptive": {v: sets["kat2_registered"][v]["hypotheses"] for v in VARIANTS}},
        "agreement": {"source": "final_kat12_noise.json (label-only; equal in the zero run)", **(ag["noise"] or {})},
        "twin_fidelity_two_floors": twin_table(TWINS),
        "twin_fidelity_kat2": twin_table(TWINS_KAT2),
        "twin_limitations": TWIN_LIMITATIONS,
        "confirmatory": conf,
        "analyses": {k: sets[k] for k in ("two_floors_registered", "two_floors_restricted", "kat2_registered",
                                          "kat2_restricted")},
        "twin_files": {k: sets[k] for k in ("two_floors_twin_v2", "two_floors_twin_v1f", "two_floors_twin_v1f_s2",
                                            "kat2_twin_v2", "kat2_twin_v1f", "kat2_twin_v1f_s2")},
        "not_copied": NOT_COPIED,
        "notes": NOTES,
        "score_files": files,
    }


def _f3(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _s3(x) -> str:
    return "n/a" if x is None else f"{x:+.3f}"


def _ci(ci) -> str:
    return "n/a" if not ci else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def _cell(m: dict | None) -> str:
    if not m:
        return "n/a"
    if m.get("status") != "evaluated":
        return "not evaluable"
    return f"{_f3(m['macro_f1'])} {_ci(m['ci95'])}" + ("" if m.get("complete") else " (incomplete)")


def render_markdown(doc: dict) -> str:
    A = doc["analyses"]
    L = ["# CMP 728 course test on both floors (Kat_1 + Kat_2), user labels: summary", "",
         "Numbers copied from the frozen scorer's outputs (score.py `" + doc["scorer_sha256"][:16] + "`, B = 10000, "
         "seed 0, 95% percentile intervals over columns); nothing is recomputed. Noise is the primary test, zero the "
         "sensitivity analysis.", ""]
    for key, title in (("two_floors_registered", "both floors"), ("kat2_registered", "Kat_2 alone, descriptive")):
        d = A[key]["noise"]["data"]
        L.append(f"Scored ({title}, noise): {d['n_scored_columns']} columns, {d['n_scored_crops']} crops; classes "
                 f"averaged: {', '.join(d['classes_present']) or 'none'}.")
    L += ["", "## Macro-F1 (seed mean [95% interval])", "",
          "| model | both floors, noise | both floors, zero | Kat_2 alone, noise | Kat_2 alone, zero |",
          "|---|---|---|---|---|"]
    for name, row in doc["macro_f1"].items():
        reg, k2 = row.get("two_floors_registered", {}), row.get("kat2_registered", {})
        L.append(f"| {name} | {_cell(reg.get('noise'))} | {_cell(reg.get('zero'))} | {_cell(k2.get('noise'))} | "
                 f"{_cell(k2.get('zero'))} |")
    L += ["", "## H1 and H2 (as the scorer states them)", "", "| analysis | variant | H1 | H2 |", "|---|---|---|---|"]
    for key, title in (("registered_two_floors", "both floors (registered)"),
                       ("restricted_two_floors_secondary_reading", "both floors, restricted (secondary reading)"),
                       ("kat2_alone_descriptive", "Kat_2 alone (descriptive)")):
        for v in VARIANTS:
            h = doc["hypotheses"][key][v]
            h1, h2 = h["H1"], h["H2"]
            h1t = h1["verdict"] + (f" (gap {_f3(h1.get('gap'))} {_ci(h1.get('gap_ci95_sim_fixed'))})"
                                   if "gap" in h1 else f" ({h1.get('reason')})")
            h2t = h2["verdict"] + (f" (point rule {h2.get('point_rule_met')}, interval rule "
                                   f"{h2.get('interval_rule_met')})" if "point_rule_met" in h2
                                   else f" ({h2.get('reason')})")
            L.append(f"| {title} | {v} | {h1t} | {h2t} |")
    L += ["", "## Paired differences (seed means)", "",
          "| analysis | variant | difference | value | 95% interval | share of draws <= 0 |", "|---|---|---|---|---|---|"]
    for key, title in (("two_floors_registered", "both floors"), ("kat2_registered", "Kat_2 alone")):
        for v in VARIANTS:
            for name, x in A[key][v]["differences"].items():
                if x.get("status") != "evaluated":
                    L.append(f"| {title} | {v} | {name} | not evaluable | n/a | {x.get('reason')} |")
                else:
                    L.append(f"| {title} | {v} | {name} | {_s3(x['value'])} | {_ci(x['ci95'])} | "
                             f"{_f3(x['share_draws_le_0'])} |")
    L += ["", "## Registered secondary: the restricted decision (D30)", "",
          "| model | both floors, noise | both floors, zero | Kat_2 alone, noise | Kat_2 alone, zero |",
          "|---|---|---|---|---|"]
    for name, row in doc["macro_f1"].items():
        rs, k2 = row.get("two_floors_restricted", {}), row.get("kat2_restricted", {})
        L.append(f"| {name} | {_cell(rs.get('noise'))} | {_cell(rs.get('zero'))} | {_cell(k2.get('noise'))} | "
                 f"{_cell(k2.get('zero'))} |")
    twin_models = ("plain", "appearance", "clutter", "vlm_qwen25vl7b")
    for key, title in (("twin_fidelity_two_floors", "Twin fidelity on both floors"),
                       ("twin_fidelity_kat2", "Twin fidelity on Kat_2 alone (descriptive)")):
        L += ["", f"## {title}: real - twin on the shared viewpoints", "",
              "| twin | role | variant | viewpoints | " + " | ".join(twin_models) + " | Section 13 limitations |",
              "|---|---|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            for tw, t in doc[key][v].items():
                if t.get("status") != "evaluated":
                    L.append(f"| {tw} | {t['role']} | {v} | n/a | not evaluable: {t.get('reason')} | | | | "
                             f"{TWIN_SHORT[tw]} |")
                    continue
                rmt = t.get("real_minus_twin") or {}
                vals = [f"{_s3(rmt[m]['value'])} {_ci(rmt[m]['ci95'])}" if m in rmt else "n/a" for m in twin_models]
                L.append(f"| {tw} | {t['role']} | {v} | {t['viewpoints']['n_shared_viewpoints']} | " + " | ".join(vals)
                         + f" | {TWIN_SHORT[tw]} |")
    L += ["", "Twin limitations (D32 (c); Section 13 items 3 and 4), per twin version:", ""]
    for tw, lim in doc["twin_limitations"].items():
        L.append(f"- {tw}: " + "; ".join(lim["text"]) + ".")
    ag = doc["agreement"]
    L += ["", "## Pass-1 / pass-2 agreement (label-only)", ""]
    if ag.get("status") == "evaluated":
        al, co = ag["all_label_values"], ag["classes_only"]
        L.append(f"Over {ag['n_columns']} columns labelled in both passes: raw agreement {_f3(al['raw_agreement'])}, "
                 f"kappa {_f3(al['kappa'])} (five values); classes only: {_f3(co['raw_agreement'])}, kappa "
                 f"{_f3(co['kappa'])} over {co['n']} columns.")
    else:
        L.append(f"Not evaluable: {ag.get('reason')}.")
    c = doc["confirmatory"]
    L += ["", "## Confirmatory E2-C1 and E2-C2 (D55; noise decides, zero is the sensitivity reading)", "",
          f"Rule: {c.get('rule')}.", "", "| comparison | variant | difference | 95% interval | verdict |",
          "|---|---|---|---|---|"]
    for v in VARIANTS:
        for cid, r in c["variants"][v]["readings"].items():
            L.append(f"| {cid.replace('_', '-')} ({r.get('remedy')} - registered) | {v} | {_s3(r.get('difference'))} | "
                     f"{_ci(r.get('ci95'))} | {r['verdict']} |")
    L += ["", "## Per-class F1, pooled over seeds (both floors, noise)", "",
          "| model | starter_bars | formwork | concrete |", "|---|---|---|---|"]
    for name, m in A["two_floors_registered"]["noise"]["models"].items():
        pc = m.get("per_class_pooled")
        if not pc:
            continue
        cells = [(_f3(pc[k]["f1"]) + ("" if pc[k]["averaged"] else " (absent)")) for k in
                 ("starter_bars", "formwork", "concrete")]
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    cols = A["two_floors_registered"]["noise"]["confusion_columns"]
    L += ["", "## Confusion matrices summed over seeds (both floors, noise; rows: true class)", ""]
    for name, m in A["two_floors_registered"]["noise"]["models"].items():
        if not m.get("confusion_sum"):
            continue
        L += [f"{name}:", "", "| true \\ predicted | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for cls, row in zip(("starter_bars", "formwork", "concrete"), m["confusion_sum"]):
            L.append(f"| {cls} | " + " | ".join(str(x) for x in row) + " |")
        L.append("")
    L += ["## Notes", ""] + [f"- {n}" for n in doc["notes"]]
    L += [f"- Not copied here: {doc['not_copied']['devkat2']}; {doc['not_copied']['label_source']}. "
          f"Why: {doc['not_copied']['why']}. Markers: {doc['not_copied']['markers']}."]
    return "\n".join(L) + "\n"


def create_new(path: Path, data: bytes) -> None:
    """Create `path` with `data`; an existing file is never replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except FileExistsError:
        raise Refused(f"{path} exists; it is never overwritten") from None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Copy the two-floor course test's numbers from the frozen scorer's "
                                             "outputs into one table (D101 (d)).")
    ap.add_argument("--scores-dir", required=True, type=Path)
    ap.add_argument("--confirmatory", required=True, type=Path, help="analysis/kat2_confirmatory.json")
    ap.add_argument("--labels", required=True, type=Path, help="the merged pass-1 labels every score file must use")
    ap.add_argument("--out", required=True, type=Path, help="the summary .json; the .md is written beside it")
    args = ap.parse_args(argv)
    out_json = Path(args.out)
    out_md = out_json.with_suffix(".md")
    try:
        if out_json.suffix.lower() != ".json":
            raise Refused(f"--out must name a .json file, got {out_json}")
        for p in (out_json, out_md):
            if p.exists():
                raise Refused(f"{p} exists; it is never overwritten")
        doc = build(args.scores_dir, args.confirmatory, args.labels)
        md = render_markdown(doc).encode("utf-8")
        full = {**doc, "markdown": {"path": rel(out_md), "sha256": sha256_bytes(md)}}
        text = (json.dumps(full, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        create_new(out_md, md)
        create_new(out_json, text)
    except Refused as exc:
        print(f"final_kat2_summary.py: refused: {exc}", file=sys.stderr)
        return 1
    print(f"final_kat2_summary.py: wrote {rel(out_json)} and {rel(out_md)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
