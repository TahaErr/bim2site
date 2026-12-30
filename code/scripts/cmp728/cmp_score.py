"""cmp_score.py -- CMP 728: scoring of the comparison study, first round (protocol Section 53, D121 (f) and (g)).

COURSE TEST, user labels. It runs after the registered kit (work/out/cmp728/run_final_kat2.sh), in the same sitting
(D121 (e) 4). Every result of this round has one seed and is PRELIMINARY (D121).

What it does
  - Calls the frozen score.py's own functions (evaluate, summarize_models, paired_differences) with B 10000, seed 0,
    real/crops_manifest.csv, real/tours_score.json and the kit's merged labels of both floors
    (labels/user_kat12/user_labels_pass1.json). Nothing of the metric is re-implemented here.
  - Per variant (noise = primary, zero = sensitivity) and floor set (both floors = primary; Kat_2 alone and Kat_1
    alone = descriptive): ONE score.evaluate call over all runs, so every run is scored on the same column draws and
    every difference is paired. Expected seeds: registered arms 0-2, every other model 0.
  - Paired differences (D121 (g)): PAIRS below. Primary verdict (noise, both floors): "substitute" iff the lower end
    of the 95% interval of cmp2_twin - cmp2_real is above -0.05; otherwise "not shown".
  - Restricted decision (D30), descriptive only: the preds_cmp_restricted/ runs (Part 1 and the VLM) under their own
    model names, scored in a separate call together with the registered preds_restricted/<variant>/ runs.

Order of reading (the freeze first)
  1. Refuses if an output exists (never overwrites), if the imported score.py is not the frozen scorer (its sha256
     must equal FROZEN_SCORER_SHA256 and the entry of freeze/step1_code.sha256), or if the merged labels file is
     missing.
  2. Reads the hash lists: freeze/step5_preds.sha256 (registered predictions), after_fact_kat1.sha256 (registered
     restricted predictions), cmp_part1_preds.sha256, cmp_part2_preds.sha256 and cmp_vlm_preds.sha256 (the new ones).
     The VLM list may be missing; its models are then "not run". A Part 1 or Part 2 list must hold every file of its
     models (Part 1: the restricted decision too, D121 (f)); a VLM list that exists must give at least one run. A
     list line that is not a prediction file of this round, and a VLM model listed in one table only (cmp_vlm
     freezes the files that exist), is a warning.
  3. Reads the bytes of every prediction file it uses, once each, under the exact names the lists hold, and refuses
     unless each file's sha256 equals its list entry. A file no list names is never opened.
  4. Only then is anything parsed, with score.py's readers; the predictions from private temporary byte copies of the
     verified files. The sha256 that score.py logs for each parsed file must equal the verified one.
Outputs: <root>/work/out/cmp728/scores/cmp_round1.json and cmp_round1.md, both created new. Printed: the primary
verdict, the number of warnings and the output paths only (no label, no count by label, no confusion matrix).

    python -B scripts/cmp728/cmp_score.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

SCRIPT = Path(__file__).resolve()
HERE = SCRIPT.parent
ROOT = HERE.parents[1]                                    # project root: <root>/scripts/cmp728/cmp_score.py
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import score as S  # noqa: E402  (the frozen scorer, imported read-only; importing it reads nothing)

FROZEN_SCORER_SHA256 = "29301e55d9a903122eeff262bf2786d60da9977230364d2c690ec3ff8a0bba8b"
W = "work/out/cmp728"
SCORER_KEY = "scripts/cmp728/score.py"
B = 10000
SEED = 0
VARIANTS = ("noise", "zero")
ROLE = {"noise": "primary analysis", "zero": "sensitivity analysis"}
FLOOR_SETS = {"both": ["Kat_1", "Kat_2"], "kat2": ["Kat_2"], "kat1": ["Kat_1"]}
SET_TEXT = {"both": "both floors (primary)", "kat2": "Kat_2 alone (descriptive)", "kat1": "Kat_1 alone (descriptive)"}
ARMS = ("plain", "appearance", "clutter")
ARM_SEEDS = (0, 1, 2)
VLM7B = "vlm_qwen25vl7b"
CONSTANT = "constant_concrete"
PART1 = ("cmp1_gercekci", "cmp1_kat1mixed")
PART2 = ("cmp2_real", "cmp2_twin", "cmp2_mixed")
VLMS = ("cmp1_vlm3b_gercekci", "cmp1_vlm3b_base")
NEW_MODELS = PART1 + PART2 + VLMS
PRELIMINARY = "preliminary, one seed"
REGISTERED = {**{a: ARM_SEEDS for a in ARMS}, VLM7B: (0,)}            # the files of preds/<variant>/ (step5 list)
EXPECTED = {**REGISTERED, CONSTANT: (0,), **{m: (0,) for m in NEW_MODELS}}
PRIMARY = ("cmp2_twin", "cmp2_real")
MARGIN = -0.05
PAIRS = (PRIMARY, ("cmp2_mixed", "cmp2_real"), ("cmp2_mixed", "cmp2_twin"),
         ("cmp1_gercekci", "plain"), ("cmp1_gercekci", "appearance"), ("cmp1_gercekci", "clutter"),
         ("cmp1_kat1mixed", "cmp1_gercekci"),
         ("cmp1_vlm3b_gercekci", "cmp1_vlm3b_base"), ("cmp1_vlm3b_gercekci", VLM7B))
RESTRICTED_MODELS = ARMS + (VLM7B,) + PART1 + VLMS
RESTRICTED_PAIRS = tuple(p for p in PAIRS if p[0] in RESTRICTED_MODELS and p[1] in RESTRICTED_MODELS)
RULE = ("the twin counts as a substitute for real training data iff the lower end of the paired 95% interval of "
        "cmp2_twin - cmp2_real (macro-F1, noise variant, both floors) is above -0.05; otherwise not shown")
STEP1_LIST, STEP5_LIST, RESTRICTED_LIST = "step1_code.sha256", "step5_preds.sha256", "after_fact_kat1.sha256"
CMP_LISTS = {"cmp_part1_preds.sha256": PART1, "cmp_part2_preds.sha256": PART2, "cmp_vlm_preds.sha256": VLMS}
CMP_FOLDER = {"main": "preds_cmp", "restricted": "preds_cmp_restricted"}
REQUIRED_KINDS = {"cmp_part1_preds.sha256": ("main", "restricted"), "cmp_part2_preds.sha256": ("main",)}
OPTIONAL_LISTS = ("cmp_vlm_preds.sha256",)
CMP_FILE = re.compile(r"^work/out/cmp728/(?P<kind>preds_cmp|preds_cmp_restricted)/(?P<variant>noise|zero)/"
                      r"(?P<model>[^/]+)_seed(?P<seed>[0-9]+)\.csv$")
NOTES = (
    "Every new model (cmp1_*, cmp2_*) has one seed; its result is preliminary (D121).",
    "The Kat_2 labels are not independent of the PhD's (D100, D103 (d)).",
    "Kat_1's labels hold one class (D42).",
    "A column's label covers all its views, though the user labelled it from at most three frames.",
    "The real and simulator windows of a view differ by up to 16 px (median 1).",
    "gercekci-v2 differs from the replay sets in its poses, its storeys (Level 2-5) and its inclusion rule.",
    "cmp2_mixed keeps fewer rows than cmp2_real and cmp2_twin.",
    "A training view may come from the same frame as a test crop of another column.",
    "Views near the PhD's sealed crops are not excluded (they cannot be found without opening a sealed path).",
    "Each floor alone, the zero variant and the restricted decision are descriptive; only D121 (g)'s pairs are tests.",
)


class Refused(Exception):
    """A check failed; nothing is written."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_hash_list(path: Path) -> dict[str, str]:
    """{path as written: sha256} of a sha256sum file ('#' lines and blank lines skipped; CRLF accepted)."""
    try:
        text = Path(path).read_bytes().decode("utf-8-sig")
    except OSError as exc:
        raise Refused(f"hash list {path} cannot be read ({exc.__class__.__name__})") from None
    out: dict[str, str] = {}
    for n, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, sep, name = line.partition(" ")
        digest = digest.lower()
        if not sep or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise Refused(f"{path}: line {n} is not a sha256sum line")
        name = name[1:] if name[:1] in ("*", " ") else name
        if not name or name in out:
            raise Refused(f"{path}: line {n} names no file, or a file listed twice")
        out[name] = digest
    if not out:
        raise Refused(f"{path}: no sha256sum line")
    return out


def verified_file(root: Path, key: str, listed: str, list_name: str) -> dict:
    """The bytes of one listed file, refused unless their sha256 equals the list entry."""
    try:
        data = (root / key).read_bytes()
    except OSError as exc:
        raise Refused(f"{key} (listed in {list_name}) cannot be read ({exc.__class__.__name__})") from None
    digest = sha256_bytes(data)
    if digest != listed:
        raise Refused(f"{key} differs from its entry in {list_name}")
    return {"key": key, "sha256": digest, "bytes": data, "list": list_name}


def verify_predictions(root: Path) -> tuple[dict, dict, list[str]]:
    """Steps 2 and 3 of the docstring, before anything is parsed.

    Returns ({(kind, variant, model, seed): file}, {list name: {"path", "sha256"} or "missing"}, warnings), with kind
    "main" (preds/ and preds_cmp/) or "restricted" (preds_restricted/ and preds_cmp_restricted/).
    """
    freeze = root / W / "freeze"
    files: dict = {}
    record: dict = {}
    warnings: list[str] = []

    def note(name: str) -> None:
        record[name] = {"path": f"{W}/freeze/{name}", "sha256": sha256_bytes((freeze / name).read_bytes())}

    for name, folder, kind in ((STEP5_LIST, "preds", "main"), (RESTRICTED_LIST, "preds_restricted", "restricted")):
        entries = read_hash_list(freeze / name)
        note(name)
        for variant in VARIANTS:
            for model, seeds in REGISTERED.items():
                for seed in seeds:
                    key = f"{W}/{folder}/{variant}/{model}_seed{seed}.csv"
                    if key not in entries:
                        raise Refused(f"{key} is not listed in {name}")
                    files[(kind, variant, model, seed)] = verified_file(root, key, entries[key], name)
    for name, models in CMP_LISTS.items():
        if not (freeze / name).exists():
            if name in OPTIONAL_LISTS:
                record[name] = "missing"
                continue
            raise Refused(f"the freeze list {name} is missing; the predictions are scored only after their hash")
        entries = read_hash_list(freeze / name)
        note(name)
        for key, listed in entries.items():
            m = CMP_FILE.match(key.replace("\\", "/"))
            if m is None:
                warnings.append(f"{name}: {key} is not a prediction file of this round "
                                f"({W}/preds_cmp[_restricted]/<variant>/<model>_seed0.csv); not opened")
                continue
            model, seed = m["model"], int(m["seed"])
            if model not in models or seed != 0:
                warnings.append(f"{name}: {key} is not a run of this round ({', '.join(models)}, seed 0); not opened")
                continue
            kind = "main" if m["kind"] == "preds_cmp" else "restricted"
            if (kind, m["variant"], model, seed) in files:
                raise Refused(f"{name}: a second file for {model} seed {seed} ({kind}, {m['variant']})")
            files[(kind, m["variant"], model, seed)] = verified_file(root, key, listed, name)
    for name, models in CMP_LISTS.items():
        if record[name] == "missing":
            continue
        held = {(kind, variant, model): (kind, variant, model, 0) in files
                for kind in CMP_FOLDER for variant in VARIANTS for model in models}
        for kind in REQUIRED_KINDS.get(name, ()):         # Part 1 (both tables, D121 (f)) and Part 2: every file
            for variant in VARIANTS:
                for model in models:
                    if not held[(kind, variant, model)]:
                        raise Refused(f"{name} lists no {W}/{CMP_FOLDER[kind]}/{variant}/{model}_seed0.csv")
        if name not in REQUIRED_KINDS:                    # the VLM list: the files that existed at its freeze
            if not any(held.values()):
                raise Refused(f"the freeze list {name} exists but lists no prediction file of {', '.join(models)}")
            for variant in VARIANTS:
                for model in models:
                    there = [kind for kind in CMP_FOLDER if held[(kind, variant, model)]]
                    if len(there) == 1:
                        lacks = "restricted" if there == ["main"] else "main"
                        warnings.append(f"{name}: {model} ({variant}) is listed in the {there[0]} table only; it is "
                                        f"\"not run\" in the {lacks} table ({W}/{CMP_FOLDER[lacks]}/{variant}/"
                                        f"{model}_seed0.csv is not listed)")
    return files, record, warnings


def load_runs(files: dict, kind: str, variant: str, all_crops) -> tuple[dict, list[str]]:
    """{(model, seed): {crop_id: pred}} of the verified files of a kind and variant, read by score.read_predictions
    from byte copies in a private temporary folder."""
    mine = {(model, seed): f for (k, v, model, seed), f in files.items() if (k, v) == (kind, variant)}
    role = f"predictions:{kind}:{variant}"
    with tempfile.TemporaryDirectory(prefix="cmp_score_") as tmp:
        for (model, seed), f in mine.items():
            (Path(tmp) / f"{model}_seed{seed}.csv").write_bytes(f["bytes"])
        log: list[dict] = []
        try:
            got, notes = S.read_predictions(Path(tmp), role, log)
            S.check_variant_predictions(got, all_crops, variant, role)
        except ValueError as exc:
            raise Refused(f"score.py refuses the {kind} {variant} predictions: {str(exc).replace(tmp, '<copy>')}"
                          ) from None
    if set(got) != set(mine):
        raise Refused(f"the {kind} {variant} copies do not give exactly the verified runs")
    logged = {entry["role"].rsplit(":", 1)[1]: entry["sha256"] for entry in log}
    for (model, seed), f in mine.items():
        if logged.get(f"{model}_seed{seed}.csv") != f["sha256"]:
            raise Refused(f"score.py did not parse the verified bytes of {model} seed {seed} ({kind}, {variant})")
    return {key: dict(run.preds) for key, run in got.items()}, notes


def verdict(difference: dict | None) -> str:
    """D121 (g): "substitute" iff the lower end of the 95% interval is above -0.05 (strictly); else "not shown"."""
    if not difference or difference.get("status") != "evaluated":
        return "not evaluable"
    return "substitute" if difference["ci95"][0] > MARGIN else "not shown"


def runs_table(ev) -> dict:
    """Per run: the scorer's counts, macro-F1, per-class metrics and confusion matrix (score.evaluate's output)."""
    out = {}
    for (model, seed), r in sorted(ev.runs.items()):
        exact = r["macro_f1"]
        out[f"{model}_seed{seed}"] = {
            "model": model, "seed": seed,
            **{k: r[k] for k in ("n_predictions", "n_scored_crops", "n_missing", "n_invalid", "n_not_in_manifest")},
            "macro_f1": None if exact is None else float(exact), "macro_f1_exact": None if exact is None else str(exact),
            "ci95": S.percentile_interval(ev.draws[(model, seed)]) if (model, seed) in ev.draws else None,
            "per_class": S.class_metrics(r["confusion"], ev.present), "confusion": r["confusion"].tolist()}
    return out


def score_sets(vcrops, runs: dict, labels: dict, records, expected_cols, models, pairs, where: str,
               warnings: list[str]) -> dict:
    """One score.evaluate call over all `runs` for each floor set; models without a run are "not run"."""
    have = {m for m, _ in runs}
    expected = {m: EXPECTED[m] for m in models if m in have}
    out = {}
    for name, floors in FLOOR_SETS.items():
        try:
            table = S.check_tours(records, floors, expected_cols)
            crops, excluded = S.split_by_status(vcrops, table, floors, expected_cols)
        except ValueError as exc:
            raise Refused(f"score.py refuses the manifest against the tours: {exc}") from None
        ev = S.evaluate(crops, labels, runs, floors, B, SEED, known_ids={c.crop_id for c in vcrops})
        ms = S.summarize_models(ev, expected)
        diffs = S.paired_differences(ms, [p for p in pairs if p[0] in have and p[1] in have])
        table_out = {}
        for m in models:
            entry = dict(ms.table[m]) if m in have else {"status": "not run"}
            if m in NEW_MODELS:
                entry["note"] = PRELIMINARY
            table_out[m] = entry
        differences = {f"{a}-{b}": diffs.get(f"{a}-{b}", {"status": "not run"}) for a, b in pairs}
        for (model, seed), r in sorted(ev.runs.items()):
            for field in ("n_missing", "n_invalid", "n_not_in_manifest"):
                if r[field]:
                    warnings.append(f"{where}, {name}: {model} seed {seed}: {field} = {r[field]}")
        data = {k: v for k, v in ev.data.items() if k != "scored_column_table"}
        data["scored_column_table_sha256"] = sha256_bytes(json.dumps(ev.data["scored_column_table"]).encode("utf-8"))
        data["n_excluded_not_captured_per_floor"] = excluded
        out[name] = {"floors": floors, "role": SET_TEXT[name], "data": data, "models": table_out,
                     "differences": differences, "runs": runs_table(ev)}
    return out


def build(root: Path) -> dict:
    """Every step of the docstring; returns the result document (nothing written)."""
    root = Path(root).resolve()
    out_json = root / W / "scores" / "cmp_round1.json"
    for p in (out_json, out_json.with_suffix(".md")):
        if p.exists():
            raise Refused(f"{p} exists; this analysis is never overwritten")
    scorer = Path(S.__file__).resolve()
    scorer_sha = sha256_bytes(scorer.read_bytes())
    listed = read_hash_list(root / W / "freeze" / STEP1_LIST).get(SCORER_KEY)
    if scorer_sha != FROZEN_SCORER_SHA256 or listed != scorer_sha:
        raise Refused(f"the imported score.py ({scorer}) is not the frozen scorer of {STEP1_LIST}")
    labels_path = root / W / "labels" / "user_kat12" / "user_labels_pass1.json"
    if not labels_path.is_file():
        raise Refused(f"{labels_path} is missing; run the registered kit (run_final_kat2.sh) first")
    files, lists, warnings = verify_predictions(root)

    log: list[dict] = []
    both = FLOOR_SETS["both"]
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
        runs, notes = load_runs(files, "main", variant, all_crops)
        warnings += notes
        runs[(CONSTANT, 0)] = S.constant_run(vcrops)      # D10's baseline, built as score.py builds it
        rruns, notes = load_runs(files, "restricted", variant, all_crops)
        warnings += notes
        variants[variant] = {
            "variant": variant, "role": ROLE[variant],
            "floor_sets": score_sets(vcrops, runs, lab.by_column, records, expected_cols, tuple(EXPECTED), PAIRS,
                                     variant, warnings),
            "restricted": {"what": "D30's restricted decision (formwork or concrete); descriptive only",
                           "floor_sets": score_sets(vcrops, rruns, lab.by_column, records, expected_cols,
                                                    RESTRICTED_MODELS, RESTRICTED_PAIRS, f"{variant} restricted",
                                                    warnings)}}

    def reading(variant: str) -> dict:
        d = variants[variant]["floor_sets"]["both"]["differences"]["-".join(PRIMARY)]
        return {"comparison": "cmp2_twin - cmp2_real", "variant": variant, "floor_set": "both", "margin": MARGIN,
                "verdict": verdict(d), "difference": d.get("value"), "ci95": d.get("ci95"), "note": PRELIMINARY}

    inputs = [{"role": e["role"], "path": e["path"], "sha256": e["sha256"]} for e in log]
    inputs += [{"role": f"predictions:{kind}:{variant}:{model}_seed{seed}", "path": f["key"], "sha256": f["sha256"],
                "list": f["list"]} for (kind, variant, model, seed), f in sorted(files.items())]
    return {
        "what": "Comparison study, first round (protocol Section 53, D121 (f), (g)). Course test, user labels. "
                "PRELIMINARY: every new model has one seed.",
        "rule": RULE, "primary": reading("noise"), "sensitivity_zero": reading("zero"),
        "models": {m: {"expected_seeds": list(EXPECTED[m]), "new": m in NEW_MODELS,
                       **({"note": PRELIMINARY} if m in NEW_MODELS else {})} for m in EXPECTED},
        "pairs": [f"{a} - {b}" for a, b in PAIRS],
        "script": "scripts/cmp728/cmp_score.py", "script_sha256": sha256_bytes(SCRIPT.read_bytes()),
        "scorer": {"path": SCORER_KEY, "sha256": scorer_sha},
        "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "numpy": S.np.__version__},
        "settings": {"bootstrap_b": B, "bootstrap_seed": SEED, "variants": ROLE, "floor_sets": FLOOR_SETS,
                     "interval_percentiles": list(S.INTERVAL),
                     "functions": "score.expected_columns, read_manifest, read_labels, read_tours, check_tours, "
                                  "select_variant, split_by_status, read_predictions, check_variant_predictions, "
                                  "constant_run, evaluate, summarize_models, paired_differences, class_metrics, "
                                  "percentile_interval"},
        "labels": {"path": f"{W}/labels/user_kat12/user_labels_pass1.json",
                   "sha256": sha256_bytes(labels_path.read_bytes()), "labeler": lab.labeler,
                   "n_items": lab.n_items, "n_columns": len(lab.by_column)},
        "hash_lists": lists, "variants": variants, "notes": list(NOTES), "inputs": inputs, "warnings": warnings,
    }


def _f3(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _ci(ci) -> str:
    return "n/a" if not ci else f"{ci[0]:.3f} to {ci[1]:.3f}"


def _cell(entry: dict) -> str:
    if entry.get("status") != "evaluated":
        return entry.get("status", "n/a")
    return f"{_f3(entry['macro_f1'])} ({_ci(entry['ci95'])})"


def _model_table(sets: dict) -> list[str]:
    lines = ["| model | seeds | both floors | Kat_2 alone | Kat_1 alone | note |", "|---|---|---|---|---|---|"]
    for m, entry in sets["both"]["models"].items():
        seeds = ", ".join(map(str, entry.get("seeds", []))) or "-"
        lines.append(f"| {m} | {seeds} | {_cell(entry)} | {_cell(sets['kat2']['models'][m])} | "
                     f"{_cell(sets['kat1']['models'][m])} | {entry.get('note', 'registered')} |")
    return lines


def _diff_table(sets: dict) -> list[str]:
    lines = ["| difference | both floors | 95% interval | share of draws <= 0 | Kat_2 alone | Kat_1 alone |",
             "|---|---|---|---|---|---|"]

    def short(d: dict) -> str:
        return d["status"] if d.get("status") != "evaluated" else f"{d['value']:+.3f} ({_ci(d['ci95'])})"

    for name, d in sets["both"]["differences"].items():
        a, b = name.split("-", 1)
        if d.get("status") == "evaluated":
            mid = f"{d['value']:+.3f} | {_ci(d['ci95'])} | {_f3(d['share_draws_le_0'])}"
        else:
            mid = f"{d['status']} | n/a | n/a"
        lines.append(f"| {a} - {b} | {mid} | {short(sets['kat2']['differences'][name])} | "
                     f"{short(sets['kat1']['differences'][name])} |")
    return lines


def render_markdown(doc: dict) -> str:
    p, z = doc["primary"], doc["sensitivity_zero"]
    lines = ["# CMP 728: comparison study, first round (course test, user labels) -- PRELIMINARY", "",
             f"Protocol Section 53 (D121). Frozen scorer score.py `{doc['scorer']['sha256'][:16]}`; B = "
             f"{doc['settings']['bootstrap_b']}, seed {doc['settings']['bootstrap_seed']}; macro-F1 with 95% percentile "
             f"intervals over columns; every run of a table is scored on the same column draws (paired). Every new "
             f"model (cmp1_*, cmp2_*) is marked \"{PRELIMINARY}\".", "",
             "## Primary verdict", "", f"Rule: {RULE}.", "",
             f"- Noise, both floors (decides): cmp2_twin - cmp2_real = {_f3(p['difference'])}, 95% interval "
             f"{_ci(p['ci95'])}: **{p['verdict']}** ({PRELIMINARY}).",
             f"- Zero, both floors (sensitivity): {_f3(z['difference'])}, 95% interval {_ci(z['ci95'])}: "
             f"{z['verdict']}."]
    for variant in VARIANTS:
        v = doc["variants"][variant]
        d = v["floor_sets"]["both"]["data"]
        lines += ["", f"## Variant {variant} ({v['role']})", "",
                  f"Scored on both floors: {d['n_scored_columns']} columns, {d['n_scored_crops']} crops. Cells: "
                  f"macro-F1 (95% interval).", "", *_model_table(v["floor_sets"]), "",
                  "Paired differences (D121 (g)):", "", *_diff_table(v["floor_sets"]), "",
                  "Restricted decision (D30; descriptive only):", "", *_model_table(v["restricted"]["floor_sets"]), "",
                  *_diff_table(v["restricted"]["floor_sets"])]
    lines += ["", "## Notes", ""] + [f"- {n}" for n in doc["notes"]]
    lines += ["", f"Per-class F1, confusion matrices and every input's sha256 are in the JSON. Warnings: "
                  f"{len(doc['warnings'])} (listed in the JSON)."]
    return "\n".join(lines) + "\n"


def create_new(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "xb") as f:
            f.write(data)
    except FileExistsError:
        raise Refused(f"{path} exists; this analysis is never overwritten") from None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Scoring of the comparison study, first round (protocol D121).")
    ap.add_argument("--root", type=Path, default=ROOT, help="the project root (default: this script's project)")
    args = ap.parse_args(argv)
    try:
        doc = build(args.root)
        out_json = Path(args.root).resolve() / W / "scores" / "cmp_round1.json"
        out_md = out_json.with_suffix(".md")
        md = render_markdown(doc).encode("utf-8")
        doc["markdown"] = {"path": f"{W}/scores/cmp_round1.md", "sha256": sha256_bytes(md)}
        text = (json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        create_new(out_md, md)
        create_new(out_json, text)
    except Refused as exc:
        print(f"cmp_score.py: refused: {exc}", file=sys.stderr)
        return 1
    print(f"cmp_score.py: wrote {out_json} and {out_md}; warnings: {len(doc['warnings'])} (listed in the JSON)")
    print(f"primary (noise, both floors) cmp2_twin - cmp2_real: {doc['primary']['verdict']} ({PRELIMINARY}); "
          f"zero: {doc['sensitivity_zero']['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
