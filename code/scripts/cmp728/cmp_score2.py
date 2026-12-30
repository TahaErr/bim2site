"""cmp_score2.py -- CMP 728: scoring of the comparison study, second round (protocol Section 56, D124; D121 (f), (g)).

COURSE TEST, user labels. It imports the frozen first-round scorer cmp_score.py and the frozen score.py and reuses
their functions; nothing of the metric or of the freeze check is re-implemented here.

What it does
  - Per variant (noise decides, zero = sensitivity) and floor set (both floors, Kat_2 alone, Kat_1 alone): ONE
    score.evaluate call over all runs (B 10000, seed 0), so every difference is paired over the same column draws.
    A model's value is the mean over its seeds (score.summarize_models).
  - Sections:
      1. full       registered (D121 (g), D124 (a) 1): the round-1 models with seeds 0-2 of the five heads, D121 (g)'s
                    pairs and the primary verdict on the 3-seed means: "substitute" iff the lower end of the 95%
                    interval of cmp2_twin - cmp2_real (noise, both floors) is above -0.05.
                    The VLM fine-tune's seeds 1 and 2 are exploratory (D124 (b) 6), so this section's VLM pairs stay on
                    seed 0; the 3-seed value is in section 4.
      2. vlm_cv     registered secondary (D124 (a) 2): cmp2_vlm3b_twin - cmp2_vlm3b_real.
      3. hp         registered robustness check (D124 (a) 3): D121 (g)'s pairs with each new head replaced by its _hp
                    version; the chosen settings are read from cmp/r2/search_*.json.
      4. exploratory (D124 (b)), never tests: the learning curve (cmp3_*), cmp2_realtwin - cmp2_real, and the VLM
                    fine-tune with 3 seeds against the base and the 7B model ("not run" when cmp_r2_vlmseeds is
                    absent: seed 0 alone is section 1's reading and is not repeated here).
      5. restricted decision (D30), descriptive: Part 1 heads, their _hp versions and the VLM, scored in a separate
                    call with the registered preds_restricted/ runs.

Order of reading (the freeze first)
  1. Refuses if an output exists, if score.py is not the frozen scorer, or if the merged labels file is missing.
  2. cmp_score.verify_predictions: the registered lists and the round-1 lists, as round 1 did.
  3. The round-2 lists cmp_r2_seeds, cmp_r2_realtwin, cmp_r2_curve, cmp_r2_search (required) and cmp_r2_vlmcv,
     cmp_r2_vlmseeds (optional; if absent their models are "not run"). A list that exists must hold every file of
     its models; each file's sha256 must equal its entry. A line that is no expected file is a warning, never opened.
  4. Only then is anything parsed (cmp_score.load_runs, from private byte copies of the verified files).
Outputs: <root>/work/out/cmp728/scores/cmp_round2.json and cmp_round2.md, both created new. Printed: the primary
verdict, the number of warnings and the output paths only (no label, no count by label, no confusion matrix).

    python -B scripts/cmp728/cmp_score2.py
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

SCRIPT = Path(__file__).resolve()
HERE = SCRIPT.parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import cmp_score as M  # noqa: E402  (frozen; the first round's scorer)
import score as S  # noqa: E402  (frozen; the same module object cmp_score imported)

Refused, verdict = M.Refused, M.verdict
W, B, SEED, VARIANTS = M.W, M.B, M.SEED, M.VARIANTS
MARGIN, PRIMARY, RULE = M.MARGIN, M.PRIMARY, M.RULE
VLM7B, CONSTANT = M.VLM7B, M.CONSTANT
PART1, PART2 = M.PART1, M.PART2
HEADS = PART1 + PART2
SEEDS3 = (0, 1, 2)
HP_MODELS = tuple(m + "_hp" for m in HEADS)
HP1 = tuple(m + "_hp" for m in PART1)
KS = ("04", "08", "16", "32", "all")
CURVE = {c: tuple(f"cmp3_{c}_k{k}" for k in KS) for c in ("real", "simreal")}
CURVE_MODELS = CURVE["real"] + CURVE["simreal"]
REALTWIN = "cmp2_realtwin"
VLMCV = ("cmp2_vlm3b_real", "cmp2_vlm3b_twin")
VLM_FT, VLM_BASE = M.VLMS
SEED0_REGISTERED = (VLM_FT,)        # its seeds 1 and 2 are exploratory (D124 (b) 6): registered pairs stay on seed 0
VLMSEEDS_LIST = "cmp_r2_vlmseeds.sha256"
OUT_NAME = "cmp_round2.json"

# list name: (models, seeds, models that also have the restricted decision)
R2_LISTS = {"cmp_r2_seeds.sha256": (HEADS, (1, 2), PART1),
            "cmp_r2_realtwin.sha256": ((REALTWIN,), SEEDS3, ()),
            "cmp_r2_curve.sha256": (CURVE_MODELS, SEEDS3, ()),
            "cmp_r2_search.sha256": (HP_MODELS, SEEDS3, HP1),
            "cmp_r2_vlmcv.sha256": (VLMCV, (0,), ()),
            VLMSEEDS_LIST: ((VLM_FT,), (1, 2), (VLM_FT,))}
R2_OPTIONAL = ("cmp_r2_vlmcv.sha256", VLMSEEDS_LIST)


def hp_pairs(pairs) -> tuple:
    """D124 (a) 3: each pair with every new head replaced by its _hp version; pairs without a new head are dropped."""
    def hp(m: str) -> str:
        return m + "_hp" if m in HEADS else m
    return tuple((hp(a), hp(b)) for a, b in pairs if a in HEADS or b in HEADS)


FULL_PAIRS = M.PAIRS
VLMCV_PAIRS = (("cmp2_vlm3b_twin", "cmp2_vlm3b_real"),)
HP_PAIRS = hp_pairs(FULL_PAIRS)
EXPLORATORY_PAIRS = (*zip(CURVE["simreal"], CURVE["real"]), (REALTWIN, "cmp2_real"), (VLM_FT, VLM_BASE),
                     (VLM_FT, VLM7B))
# section: (pairs, True = the registered seeds of SEED0_REGISTERED)
SECTIONS = {"full": (FULL_PAIRS, True), "vlm_cv": (VLMCV_PAIRS, False), "hp": (HP_PAIRS, False),
            "exploratory": (EXPLORATORY_PAIRS, False)}
# section: models read there with seeds 0-2 only; with fewer expected seeds their pairs are "not run"
NEEDS_SEEDS3 = {"exploratory": SEED0_REGISTERED}
FULL_MODELS = M.ARMS + (VLM7B, CONSTANT) + HEADS + M.VLMS
ALL_MODELS = FULL_MODELS + VLMCV + HP_MODELS + (REALTWIN,) + CURVE_MODELS
RESTRICTED_MODELS = M.RESTRICTED_MODELS + HP1
RESTRICTED_PAIRS = M.RESTRICTED_PAIRS + tuple(p for p in HP_PAIRS if set(p) <= set(RESTRICTED_MODELS))
STATUS = {"full": "registered (D121 (g), D124 (a) 1)", "vlm_cv": "registered secondary (D124 (a) 2)",
          "hp": "registered robustness check (D124 (a) 3)", "exploratory": "exploratory (D124 (b)); never tests",
          "restricted": "descriptive (D30)"}
VLM_NOTE = {True: "In the full study the VLM fine-tune is read on seed 0, as registered; its seeds 1 and 2 are "
                  "exploratory.",
            False: f"{VLMSEEDS_LIST} is absent: the VLM fine-tune has seed 0 only (the registered reading of the full "
                   "study), and its 3-seed exploratory reading is \"not run\"."}
NOTES = M.NOTES[1:] + (
    "The five DINOv2 heads have seeds 0-2; a model's value is the mean over its seeds. The one-seed values of the "
    "first round stay as reported (D122).",
    "cmp2_vlm3b_real, cmp2_vlm3b_twin and cmp1_vlm3b_base have one seed.",
    "The hp models are a robustness check; the exploratory section holds no test (D124 (b)).",
)


def has_vlmseeds(lists: dict) -> bool:
    return lists.get(VLMSEEDS_LIST, "missing") != "missing"


def expected_seeds(lists: dict) -> dict:
    """{model: seeds}; the VLM fine-tune has seeds 0-2 only when the vlmseeds list exists."""
    vlm_seeds = SEEDS3 if has_vlmseeds(lists) else (0,)
    return {**M.REGISTERED, CONSTANT: (0,), **{m: SEEDS3 for m in HEADS}, VLM_FT: vlm_seeds, VLM_BASE: (0,),
            **{m: (0,) for m in VLMCV}, **{m: SEEDS3 for m in HP_MODELS}, REALTWIN: SEEDS3,
            **{m: SEEDS3 for m in CURVE_MODELS}}


def verify_round2(root: Path, files: dict, lists: dict, warnings: list[str]) -> None:
    """Step 3 of the docstring: adds the verified round-2 files to `files` and the lists' records to `lists`."""
    freeze = root / W / "freeze"
    for name, (models, seeds, restricted) in R2_LISTS.items():
        if not (freeze / name).exists():
            if name in R2_OPTIONAL:
                lists[name] = "missing"
                continue
            raise Refused(f"the freeze list {name} is missing; the predictions are scored only after their hash")
        entries = M.read_hash_list(freeze / name)
        lists[name] = {"path": f"{W}/freeze/{name}", "sha256": M.sha256_bytes((freeze / name).read_bytes())}
        want = {f"{W}/{M.CMP_FOLDER[kind]}/{variant}/{model}_seed{seed}.csv": (kind, variant, model, seed)
                for kind, ms in (("main", models), ("restricted", restricted))
                for variant in VARIANTS for model in ms for seed in seeds}
        for key in entries:
            if key not in want:
                warnings.append(f"{name}: {key} is not an expected prediction file of this list; not opened")
        for key, ident in want.items():
            if key not in entries:
                raise Refused(f"{name} lists no {key}")
            if ident in files:
                raise Refused(f"{name}: a second file for {ident[2]} seed {ident[3]} ({ident[0]}, {ident[1]})")
            files[ident] = M.verified_file(root, key, entries[key], name)


def read_search(root: Path, warnings: list[str]) -> list[dict]:
    """The chosen settings of cmp/r2/search_*.json (validation records of cmp_train2 search; no label in them)."""
    out = []
    for path in sorted((root / W / "cmp" / "r2").glob("search_*.json")):
        data = path.read_bytes()
        rec = {"path": f"{W}/cmp/r2/{path.name}", "sha256": M.sha256_bytes(data), "chosen": None}
        try:
            doc = json.loads(data.decode("utf-8-sig"))
        except ValueError:
            doc = None
        if isinstance(doc, dict):
            rec["chosen"] = next((doc[k] for k in ("choice", "chosen", "best", "selected") if k in doc), None)
        if rec["chosen"] is None:
            warnings.append(f"{rec['path']}: no chosen setting found (keys choice, chosen, best, selected)")
        out.append(rec)
    if not out:
        warnings.append(f"no search record {W}/cmp/r2/search_*.json was found; the chosen settings are not shown")
    return out


def score_sets(vcrops, runs: dict, labels: dict, records, expected_cols, expected: dict, models, sections: dict,
               where: str, warnings: list[str]) -> dict:
    """cmp_score.score_sets with the expected seeds passed in and the differences grouped by section."""
    have = {m for m, _ in runs}
    exp = {m: expected[m] for m in models if m in have}
    exp0 = {**exp, **{m: (0,) for m in SEED0_REGISTERED if m in exp}}
    out = {}
    for name, floors in M.FLOOR_SETS.items():
        try:
            table = S.check_tours(records, floors, expected_cols)
            crops, excluded = S.split_by_status(vcrops, table, floors, expected_cols)
        except ValueError as exc:
            raise Refused(f"score.py refuses the manifest against the tours: {exc}") from None
        ev = S.evaluate(crops, labels, runs, floors, B, SEED, known_ids={c.crop_id for c in vcrops})
        ms = S.summarize_models(ev, exp)
        ms0 = ms if exp0 == exp else S.summarize_models(ev, exp0)
        differences = {}
        for section, (pairs, registered) in sections.items():
            short = {m for m in NEEDS_SEEDS3.get(section, ()) if tuple(exp.get(m, SEEDS3)) != SEEDS3}
            diffs = S.paired_differences(ms0 if registered else ms,
                                         [p for p in pairs if p[0] in have and p[1] in have and not short & set(p)])
            differences[section] = {f"{a}-{b}": diffs.get(f"{a}-{b}", {"status": "not run"}) for a, b in pairs}
        for (model, seed), r in sorted(ev.runs.items()):
            for field in ("n_missing", "n_invalid", "n_not_in_manifest"):
                if r[field]:
                    warnings.append(f"{where}, {name}: {model} seed {seed}: {field} = {r[field]}")
        data = {k: v for k, v in ev.data.items() if k != "scored_column_table"}
        data["scored_column_table_sha256"] = M.sha256_bytes(json.dumps(ev.data["scored_column_table"]).encode("utf-8"))
        data["n_excluded_not_captured_per_floor"] = excluded
        out[name] = {"floors": floors, "role": M.SET_TEXT[name], "data": data,
                     "models": {m: dict(ms.table[m]) if m in have else {"status": "not run"} for m in models},
                     "registered_seed0": {m: dict(ms0.table[m]) for m in SEED0_REGISTERED
                                          if ms0 is not ms and m in models},
                     "differences": differences, "runs": M.runs_table(ev)}
    return out


def learning_curve(sets: dict) -> list[dict]:
    """Rows k; real and simreal seed means on both floors and on Kat_2."""
    return [{"k": k.lstrip("0"), **{c: {fs: sets[fs]["models"][f"cmp3_{c}_k{k}"].get("macro_f1")
                                        for fs in ("both", "kat2")} for c in CURVE}} for k in KS]


def build(root: Path) -> dict:
    """Every step of the docstring; returns the result document (nothing written)."""
    root = Path(root).resolve()
    out_json = root / W / "scores" / OUT_NAME
    for p in (out_json, out_json.with_suffix(".md")):
        if p.exists():
            raise Refused(f"{p} exists; this analysis is never overwritten")
    scorer = Path(S.__file__).resolve()
    scorer_sha = M.sha256_bytes(scorer.read_bytes())
    listed = M.read_hash_list(root / W / "freeze" / M.STEP1_LIST).get(M.SCORER_KEY)
    if scorer_sha != M.FROZEN_SCORER_SHA256 or listed != scorer_sha:
        raise Refused(f"the imported score.py ({scorer}) is not the frozen scorer of {M.STEP1_LIST}")
    labels_path = root / W / "labels" / "user_kat12" / "user_labels_pass1.json"
    if not labels_path.is_file():
        raise Refused(f"{labels_path} is missing; run the registered kit (run_final_kat2.sh) first")
    files, lists, warnings = M.verify_predictions(root)
    verify_round2(root, files, lists, warnings)
    expected = expected_seeds(lists)
    search = read_search(root, warnings)

    log: list[dict] = []
    both = M.FLOOR_SETS["both"]
    try:
        expected_cols = S.expected_columns(both, log)
        all_crops, notes = S.read_manifest(root / W / "real" / "crops_manifest.csv", "manifest", log)
        lab = S.read_labels(labels_path, 1, log)
        records = S.read_tours(root / W / "real" / "tours_score.json", log)
    except (ValueError, OSError) as exc:
        raise Refused(f"score.py refuses an input: {exc}") from None
    warnings += notes
    if lab.development_only or lab.labeler != "user":
        raise Refused("the labels are not the user's course labels (labeler 'user', not development_only)")
    if [f for f in both if not any(k[0] == f for k in lab.by_column)]:
        raise Refused("the labels do not hold both floors; this study is scored on both floors")

    variants = {}
    for variant in VARIANTS:
        vcrops = S.select_variant(all_crops, variant)
        if not vcrops:
            raise Refused(f"the manifest has no crop of variant {variant!r}")
        runs, notes = M.load_runs(files, "main", variant, all_crops)
        warnings += notes
        runs[(CONSTANT, 0)] = S.constant_run(vcrops)
        rruns, notes = M.load_runs(files, "restricted", variant, all_crops)
        warnings += notes
        sets = score_sets(vcrops, runs, lab.by_column, records, expected_cols, expected, ALL_MODELS, SECTIONS,
                          variant, warnings)
        variants[variant] = {
            "variant": variant, "role": M.ROLE[variant], "floor_sets": sets, "learning_curve": learning_curve(sets),
            "restricted": {"what": "D30's restricted decision (formwork or concrete); descriptive only",
                           "floor_sets": score_sets(vcrops, rruns, lab.by_column, records, expected_cols, expected,
                                                    RESTRICTED_MODELS, {"restricted": (RESTRICTED_PAIRS, False)},
                                                    f"{variant} restricted", warnings)}}

    def reading(variant: str) -> dict:
        fs = variants[variant]["floor_sets"]["both"]
        d = fs["differences"]["full"]["-".join(PRIMARY)]
        return {"comparison": "cmp2_twin - cmp2_real", "variant": variant, "floor_set": "both", "margin": MARGIN,
                "verdict": verdict(d), "difference": d.get("value"), "ci95": d.get("ci95"),
                "seeds": {m: fs["models"][m].get("seeds") for m in PRIMARY}, "complete": d.get("complete")}

    inputs = [{"role": e["role"], "path": e["path"], "sha256": e["sha256"]} for e in log]
    inputs += [{"role": f"predictions:{kind}:{variant}:{model}_seed{seed}", "path": f["key"], "sha256": f["sha256"],
                "list": f["list"]} for (kind, variant, model, seed), f in sorted(files.items())]
    return {
        "what": "Comparison study, second round (protocol Section 56, D124; D121 (f), (g)). Course test, user labels.",
        "rule": RULE + "; read on the means over seeds 0-2 (D124 (a) 1)",
        "primary": reading("noise"), "sensitivity_zero": reading("zero"),
        "models": {m: {"expected_seeds": list(expected[m])} for m in ALL_MODELS},
        "sections": {name: {"status": STATUS[name], "pairs": [f"{a} - {b}" for a, b in pairs]}
                     for name, (pairs, _) in {**SECTIONS, "restricted": (RESTRICTED_PAIRS, False)}.items()},
        "search": search,
        "script": "scripts/cmp728/cmp_score2.py", "script_sha256": M.sha256_bytes(SCRIPT.read_bytes()),
        "round1_script": {"path": "scripts/cmp728/cmp_score.py",
                          "sha256": M.sha256_bytes(Path(M.__file__).resolve().read_bytes())},
        "scorer": {"path": M.SCORER_KEY, "sha256": scorer_sha},
        "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "numpy": S.np.__version__},
        "settings": {"bootstrap_b": B, "bootstrap_seed": SEED, "variants": M.ROLE, "floor_sets": M.FLOOR_SETS,
                     "interval_percentiles": list(S.INTERVAL)},
        "labels": {"path": f"{W}/labels/user_kat12/user_labels_pass1.json",
                   "sha256": M.sha256_bytes(labels_path.read_bytes()), "labeler": lab.labeler,
                   "n_items": lab.n_items, "n_columns": len(lab.by_column)},
        "hash_lists": lists, "variants": variants, "notes": [*NOTES, VLM_NOTE[has_vlmseeds(lists)]],
        "inputs": inputs, "warnings": warnings,
    }


def _model_table(sets: dict, models, seed0: bool = False, not_run=()) -> list[str]:
    """seed0: the registered seed-0 reading where one exists; not_run: models shown as "not run" in this table."""
    lines = ["| model | seeds | both floors | Kat_2 alone | Kat_1 alone |", "|---|---|---|---|---|"]
    for m in models:
        def entry(fs: str) -> dict:
            if m in not_run:
                return {"status": "not run"}
            return (sets[fs].get("registered_seed0", {}) if seed0 else {}).get(m, sets[fs]["models"][m])
        e = entry("both")
        seeds = ", ".join(map(str, e.get("seeds", []))) or "-"
        if seed0 and m in sets["both"].get("registered_seed0", {}):
            seeds = "seed 0 (as registered)"
        lines.append(f"| {m} | {seeds} | {M._cell(e)} | {M._cell(entry('kat2'))} | {M._cell(entry('kat1'))} |")
    return lines


def _diff_table(sets: dict, section: str, only=None) -> list[str]:
    def keep(d: dict) -> dict:
        return {k: v for k, v in d.items() if only is None or k in only}
    return M._diff_table({fs: {"differences": keep(sets[fs]["differences"][section])} for fs in sets})


def _curve_table(rows: list[dict]) -> list[str]:
    lines = ["| k | real, both floors | simreal, both floors | real, Kat_2 | simreal, Kat_2 |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['k']} | {M._f3(r['real']['both'])} | {M._f3(r['simreal']['both'])} | "
                     f"{M._f3(r['real']['kat2'])} | {M._f3(r['simreal']['kat2'])} |")
    return lines


def render_markdown(doc: dict) -> str:
    p, z = doc["primary"], doc["sensitivity_zero"]
    curve_pairs = [f"{a}-{b}" for a, b in zip(CURVE["simreal"], CURVE["real"])]
    other_pairs = [f"{a}-{b}" for a, b in EXPLORATORY_PAIRS[len(KS):]]
    missing = [n for n in R2_OPTIONAL + M.OPTIONAL_LISTS if doc["hash_lists"].get(n) == "missing"]
    vlm3 = has_vlmseeds(doc["hash_lists"])
    absent = {n: "its models are \"not run\"." for n in missing}
    if not vlm3:
        absent[VLMSEEDS_LIST] = f"seeds 1 and 2 of {VLM_FT} are \"not run\", and so is its 3-seed reading in section 4."
    lines = ["# CMP 728: comparison study, second round (course test, user labels)", "",
             f"Protocol Section 56 (D124) on D121 (f), (g). Frozen scorer score.py `{doc['scorer']['sha256'][:16]}`; "
             f"B = {doc['settings']['bootstrap_b']}, seed {doc['settings']['bootstrap_seed']}; macro-F1 with 95% "
             f"percentile intervals over columns; every run of a table is scored on the same column draws (paired). "
             f"A model's value is the mean over its seeds. Cells: macro-F1 (95% interval).", ""]
    lines += [f"- {n} is absent: {text}" for n, text in absent.items()]
    lines += ["", "## Primary verdict (registered)", "", f"Rule: {doc['rule']}.", "",
              f"- Noise, both floors (decides): cmp2_twin - cmp2_real = {M._f3(p['difference'])}, 95% interval "
              f"{M._ci(p['ci95'])}: **{p['verdict']}** (means over seeds {p['seeds']['cmp2_twin']}).",
              f"- Zero, both floors (sensitivity): {M._f3(z['difference'])}, 95% interval {M._ci(z['ci95'])}: "
              f"{z['verdict']}."]
    for variant in VARIANTS:
        v = doc["variants"][variant]
        sets, rsets = v["floor_sets"], v["restricted"]["floor_sets"]
        d = sets["both"]["data"]
        lines += ["", f"## Variant {variant} ({v['role']})", "",
                  f"Scored on both floors: {d['n_scored_columns']} columns, {d['n_scored_crops']} crops.", "",
                  f"### 1. Full study: {STATUS['full']}", "", *_model_table(sets, FULL_MODELS, seed0=True), "",
                  "Paired differences (D121 (g)); cmp1_vlm3b_gercekci on seed 0, as registered:", "",
                  *_diff_table(sets, "full"), "",
                  f"### 2. VLM real against twin: {STATUS['vlm_cv']}", "", *_model_table(sets, VLMCV), "",
                  *_diff_table(sets, "vlm_cv"), "",
                  f"### 3. Hyperparameter-searched models: {STATUS['hp']}", "", *_model_table(sets, HP_MODELS), "",
                  *_diff_table(sets, "hp"), "",
                  "### 4. Exploratory (D124 (b)); never tests", "",
                  "The learning curve (seed means; k training columns; real = real crops, simreal = the same crops "
                  "plus gercekci-v2 rows):", "", *_curve_table(v["learning_curve"]), "",
                  *_model_table(sets, CURVE_MODELS), "", *_diff_table(sets, "exploratory", curve_pairs), "",
                  "Real and twin together, and the VLM fine-tune with all its seeds:" if vlm3 else
                  f"Real and twin together. The VLM fine-tune with its seeds 0-2 is \"not run\" ({VLMSEEDS_LIST} is "
                  "absent); its seed-0 reading is section 1's and is not repeated here:", "",
                  *_model_table(sets, (REALTWIN, "cmp2_real", VLM_FT, VLM_BASE, VLM7B),
                                not_run=() if vlm3 else (VLM_FT,)), "",
                  *_diff_table(sets, "exploratory", other_pairs), "",
                  f"### 5. Restricted decision: {STATUS['restricted']}", "", *_model_table(rsets, RESTRICTED_MODELS),
                  "", *_diff_table(rsets, "restricted")]
    lines += ["", "## Chosen settings of the hyperparameter search (section 3)", ""]
    lines += [f"- `{r['path']}`: {json.dumps(r['chosen'], sort_keys=True)}" for r in doc["search"]] or ["- not found"]
    lines += ["", "## Notes", ""] + [f"- {n}" for n in doc["notes"]]
    lines += ["", f"Per-class F1, confusion matrices and every input's sha256 are in the JSON. Warnings: "
                  f"{len(doc['warnings'])} (listed in the JSON)."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Scoring of the comparison study, second round (protocol D124).")
    ap.add_argument("--root", type=Path, default=ROOT, help="the project root (default: this script's project)")
    args = ap.parse_args(argv)
    try:
        doc = build(args.root)
        out_json = Path(args.root).resolve() / W / "scores" / OUT_NAME
        out_md = out_json.with_suffix(".md")
        md = render_markdown(doc).encode("utf-8")
        doc["markdown"] = {"path": f"{W}/scores/{out_md.name}", "sha256": M.sha256_bytes(md)}
        text = (json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        M.create_new(out_md, md)
        M.create_new(out_json, text)
    except Refused as exc:
        print(f"cmp_score2.py: refused: {exc}", file=sys.stderr)
        return 1
    print(f"cmp_score2.py: wrote {out_json} and {out_md}; warnings: {len(doc['warnings'])} (listed in the JSON)")
    print(f"primary (noise, both floors, seed means) cmp2_twin - cmp2_real: {doc['primary']['verdict']}; "
          f"zero: {doc['sensitivity_zero']['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
