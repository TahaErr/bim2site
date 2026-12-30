"""kat2_confirmatory.py -- CMP 728: the confirmatory comparisons E2-C1 and E2-C2 on both floors.

COURSE TEST, user labels. Registered before any Kat_2 label existed: protocol Section 27, D55 (written 2026-11-29
00:59:12), and remedies.py KAT2_NOTE (remedies.py sha256 0f7880b7..., freeze/remedies_code.sha256). The handling is
fixed in Section 37, D101 (d) 6: "exactly as registered in remedies.py KAT2_NOTE, by a small script that calls
score.py's own functions."

The registered comparisons (KAT2_NOTE)
  E2-C1  context-swap clutter heads minus registered clutter heads, macro-F1 on both floors;
  E2-C2  tight-masking clutter heads minus registered clutter heads, macro-F1 on both floors.
  Each holds iff the seed-mean difference is above 0 and the lower end of its paired 95% interval is above 0.
  The noise variant decides; the zero variant is the sensitivity reading.

How (KAT2_NOTE 'how', followed literally)
  - The frozen score.py (sha256 29301e55...; any other scorer is refused) with the user's labels of both floors (the
    one pass-1 file written by merge_user_labels.py), floors Kat_1 and Kat_2, the tours file real/tours_score.json,
    B 10000 and seed 0. Floors, B and seed are fixed here; no flag changes them.
  - Registered heads: preds/<variant>/clutter_seed{0,1,2}.csv. Remedies: remedies/preds/swap/<variant>/ and
    remedies/preds/tight/<variant>/clutter_seed{0,1,2}.csv (the registered CSV format and crop ids, model "clutter").
  - The nine runs of a variant are scored TOGETHER by one score.evaluate call, the remedy runs under other model names
    (registered: clutter; remedies: clutter_swap and clutter_tight). score.py's column draws depend only on the number
    of scored columns and the seed, so all nine runs are scored on the same draws. score.summarize_models gives each
    model's exact seed mean and its draws (the mean over seeds 0-2 of its runs' draws); score.paired_differences gives
    the paired difference of the seed means (exact), its 95% percentile interval and the share of draws <= 0. Nothing
    of the metric is re-implemented here.
  - Verdict per comparison and variant: "holds" iff the exact seed-mean difference (remedy minus registered) is > 0
    and the lower end of its 95% interval is > 0 (both strict, as for H2); "does not hold" otherwise; "not evaluable"
    when a model lacks one of the seeds 0-2 or no column is scored.

Order of reading (the freeze first; D101 (e): the strengthening studies' other Kat_2 predictions stay unopened)
  1. Refuses if an output exists (never overwrites), or if the imported score.py is not the frozen scorer.
  2. Reads three hash lists: <freeze>/step5_preds.sha256, <remedies>/preds.sha256 and its copy
     <freeze>/remedies_preds.sha256 (D84 (b)). The entries (path, sha256) of the last two must be identical.
  3. Reads the bytes of the 18 prediction files it uses (three sources x seeds 0-2 x two variants), once each, and
     refuses unless each file's sha256 equals its entry in every list that must hold it: step5 for the registered
     heads, both remedy lists for the remedy heads (paths as the lists write them, relative to --root). No other
     prediction file is opened: the remedies' plain and appearance heads are never read.
  4. Only then is anything parsed: the manifest, the labels and the tours with score.py's readers, and the predictions
     with score.read_predictions, from a private temporary folder that holds byte copies of the verified files of one
     source only (so no other file of the prediction folders is parsed). The sha256 that score.py logs for each parsed
     file must equal the verified one. The temporary copies are removed when the variant is done.
Labels: score.read_labels (pass 1); the file must be the user's course labels (labeler "user", not development_only)
and hold labels on both floors.
Cross-check (optional, --check-score VARIANT=PATH; run_final_kat2.sh gives both variants): the frozen scorer's own
two-floor run of that variant (scores/final_kat12_<variant>.json) must have been made by the same scorer from the same
labels, manifest, tours and registered clutter prediction files, with floors Kat_1 Kat_2, B 10000 and seed 0, and the
registered clutter heads here must reproduce its clutter entry exactly (exact seed mean, seeds, interval, per-seed
values and intervals) on the same scored columns. Any difference refuses: the confirmatory runs would then not share
the registered run's columns and draws.
Outputs: --out <name>.json and <name>.md beside it, each created new and never overwritten. The JSON records the
sha256 of this script, of score.py and of every input read, and the markdown's sha256. Printed: the verdicts and the
output paths. Contract: scripts/cmp728/CONTRACTS.md. Only numpy (through score.py) and the standard library are used.

    python -B scripts/cmp728/kat2_confirmatory.py --root . --manifest work/out/cmp728/real/crops_manifest.csv \
        --tours work/out/cmp728/real/tours_score.json \
        --labels work/out/cmp728/labels/user_kat12/user_labels_pass1.json \
        --preds-dir work/out/cmp728/preds --remedies-dir work/out/cmp728/remedies --freeze-dir work/out/cmp728/freeze \
        --check-score noise=work/out/cmp728/scores/final_kat12_noise.json \
        --check-score zero=work/out/cmp728/scores/final_kat12_zero.json \
        --out work/out/cmp728/analysis/kat2_confirmatory.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from datetime import datetime
from pathlib import Path

SCRIPT = Path(__file__).resolve()
HERE = SCRIPT.parent
ROOT = HERE.parents[1]                                    # project root: <root>/scripts/cmp728/kat2_confirmatory.py
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import score as S  # noqa: E402  (the frozen scorer, imported read-only; importing it reads nothing)

FROZEN_SCORER_SHA256 = "29301e55d9a903122eeff262bf2786d60da9977230364d2c690ec3ff8a0bba8b"
REGISTRATION = {"protocol": "Section 27, D55 (E2-C1, E2-C2); Section 37, D101 (d) 6",
                "remedies_py_kat2_note": "scripts/cmp728/remedies.py KAT2_NOTE (remedies.py sha256 "
                                         "0f7880b70410ee52895c8a6128d846b7a808a5c1461e7272d422dd70e1d34c6c, "
                                         "freeze/remedies_code.sha256)"}
FLOORS = ["Kat_1", "Kat_2"]
B = 10000
SEED = 0
VARIANTS = ("noise", "zero")
ROLE = {"noise": "the primary variant, decides", "zero": "sensitivity reading"}
ARM = "clutter"
SEEDS = (0, 1, 2)
REGISTERED = "clutter"
MODELS = {"clutter": "registered", "clutter_swap": "swap", "clutter_tight": "tight"}    # model name -> source
SOURCE_TEXT = {"registered": "registered clutter heads, preds/<variant>/clutter_seed{0,1,2}.csv",
               "swap": "context-swap clutter heads (R2), remedies/preds/swap/<variant>/clutter_seed{0,1,2}.csv",
               "tight": "tight-masking clutter heads (R1), remedies/preds/tight/<variant>/clutter_seed{0,1,2}.csv"}
COMPARISONS = {"E2_C1": "clutter_swap", "E2_C2": "clutter_tight"}
EXPECTED = {m: SEEDS for m in MODELS}
PAIRS = tuple((m, REGISTERED) for m in COMPARISONS.values())
RULE = ("holds iff the seed-mean difference (remedy minus registered clutter heads, macro-F1 on both floors) is above "
        "0 and the lower end of its paired 95% interval is above 0")
STEP5_LIST = "step5_preds.sha256"
REMEDY_LIST = "preds.sha256"                              # in --remedies-dir
REMEDY_FREEZE_LIST = "remedies_preds.sha256"              # in --freeze-dir
D100_NOTE = ("D100: the course Kat_2 labels are not independent of the PhD's K2LAB labels; the same person labelled "
             "the same floor's columns for the sealed K2LAB test on 26 October 2026 (46 of the course's Kat_2 "
             "columns are K2LAB columns). They are the user's own answers, given on a page with no prediction or "
             "score.")


class Refused(Exception):
    """A check failed; nothing is written."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    return sha256_bytes(Path(path).read_bytes())


def rel(path: Path | str, root: Path | None = None) -> str:
    """The path relative to `root` (default: the project root) when it lies under it, else the absolute path."""
    p = Path(path).resolve()
    try:
        return p.relative_to(Path(root or ROOT).resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def read_hash_list(path: Path | str) -> dict[str, str]:
    """{path as written: sha256} of a sha256sum file ('#' lines and blank lines skipped; CRLF accepted)."""
    path = Path(path)
    try:
        text = path.read_bytes().decode("utf-8-sig")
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
        if name[:1] in ("*", " "):
            name = name[1:]
        if not name:
            raise Refused(f"{path}: line {n} names no file")
        if name in out:
            raise Refused(f"{path}: {name} is listed twice")
        out[name] = digest
    if not out:
        raise Refused(f"{path}: no sha256sum line")
    return out


def pred_file(model: str, variant: str, seed: int, preds_dir: Path, remedies_dir: Path) -> Path:
    source = MODELS[model]
    folder = preds_dir / variant if source == "registered" else remedies_dir / "preds" / source / variant
    return folder / f"{ARM}_seed{seed}.csv"


def verify_predictions(root: Path, preds_dir: Path, remedies_dir: Path, freeze_dir: Path) -> tuple[dict, dict]:
    """Read and hash-check the 18 prediction files before anything is parsed (steps 2 and 3 of the docstring).

    Returns ({(variant, model, seed): {"path", "key", "sha256", "bytes"}}, {list name: {"path", "sha256"}}).
    """
    lists_paths = {"step5": freeze_dir / STEP5_LIST, "remedies": remedies_dir / REMEDY_LIST,
                   "remedies_freeze_copy": freeze_dir / REMEDY_FREEZE_LIST}
    lists = {name: read_hash_list(p) for name, p in lists_paths.items()}
    if lists["remedies"] != lists["remedies_freeze_copy"]:
        raise Refused(f"{lists_paths['remedies_freeze_copy']} does not list exactly the entries of "
                      f"{lists_paths['remedies']}")
    need = {"registered": ("step5",), "swap": ("remedies", "remedies_freeze_copy"),
            "tight": ("remedies", "remedies_freeze_copy")}
    root = root.resolve()
    out = {}
    for variant in VARIANTS:
        for model, source in MODELS.items():
            for seed in SEEDS:
                path = pred_file(model, variant, seed, preds_dir, remedies_dir)
                try:
                    key = path.resolve().relative_to(root).as_posix()
                except ValueError:
                    raise Refused(f"{path} is not under --root {root}, so the hash lists cannot name it") from None
                try:
                    data = path.read_bytes()
                except OSError as exc:
                    raise Refused(f"{key} cannot be read ({exc.__class__.__name__})") from None
                digest = sha256_bytes(data)
                for name in need[source]:
                    listed = lists[name].get(key)
                    if listed is None:
                        raise Refused(f"{key} is not listed in {lists_paths[name]}")
                    if listed != digest:
                        raise Refused(f"{key} differs from its entry in {lists_paths[name]}")
                out[(variant, model, seed)] = {"path": path, "key": key, "sha256": digest, "bytes": data}
    record = {name: {"path": rel(p, root), "sha256": sha256_file(p)} for name, p in lists_paths.items()}
    return out, record


def load_runs(variant: str, verified: dict, all_crops) -> tuple[dict, list[str]]:
    """{(model, seed): {crop_id: pred}} of the nine runs of a variant, read by score.read_predictions from byte copies
    of the verified files (one private folder per source), and the reader's notes."""
    runs: dict = {}
    notes: list[str] = []
    with tempfile.TemporaryDirectory(prefix="kat2_confirmatory_") as tmp:
        for model in MODELS:
            folder = Path(tmp) / variant / model
            folder.mkdir(parents=True)
            for seed in SEEDS:
                (folder / f"{ARM}_seed{seed}.csv").write_bytes(verified[(variant, model, seed)]["bytes"])
            log: list[dict] = []
            role = f"predictions:{model}:{variant}"
            try:
                got, got_notes = S.read_predictions(folder, role, log)
                S.check_variant_predictions(got, all_crops, variant, role)
            except ValueError as exc:
                raise Refused(f"score.py refuses the {MODELS[model]} {variant} predictions: "
                              f"{str(exc).replace(str(folder), '<copy>')}") from None
            if sorted(got) != [(ARM, s) for s in SEEDS]:
                raise Refused(f"the {MODELS[model]} {variant} copies do not give exactly {ARM} seeds {list(SEEDS)}")
            logged = {entry["role"].rsplit(":", 1)[1]: entry["sha256"] for entry in log}
            for seed in SEEDS:
                if logged.get(f"{ARM}_seed{seed}.csv") != verified[(variant, model, seed)]["sha256"]:
                    raise Refused(f"score.py did not parse the verified bytes of {model} seed {seed} ({variant})")
            notes += [n.replace(role, f"{MODELS[model]} {variant}") for n in got_notes]
            for (_, seed), run in got.items():
                runs[(model, seed)] = dict(run.preds)
    return runs, notes


def reading(ms, diffs: dict, model: str, variant: str) -> dict:
    """The registered rule for one comparison and variant (see the module docstring)."""
    name = f"{model}-{REGISTERED}"
    out = {"comparison": f"{model} minus {REGISTERED} (seed means of macro-F1)", "remedy_model": model,
           "remedy": MODELS[model], "variant": variant, "role": ROLE[variant], "rule": RULE}
    d = diffs[name]
    if d.get("status") != "evaluated":
        return {**out, "verdict": "not evaluable", "reason": d.get("reason")}
    lacking = [m for m in (model, REGISTERED) if not ms.table[m]["complete"]]
    if lacking:
        return {**out, "verdict": "not evaluable",
                "reason": f"not complete (a seed of 0-2 is missing): {', '.join(lacking)}"}
    point = ms.exact[model] - ms.exact[REGISTERED]
    if str(point) != d["value_exact"]:                    # cannot happen: the same exact seed means
        raise AssertionError("the exact difference differs from score.paired_differences'")
    point_rule = point > 0
    interval_rule = d["ci95"][0] > 0
    return {**out, "verdict": "holds" if point_rule and interval_rule else "does not hold",
            "difference": d["value"], "difference_exact": d["value_exact"], "ci95": d["ci95"],
            "share_draws_le_0": d["share_draws_le_0"], "point_rule_met": bool(point_rule),
            "interval_rule_met": bool(interval_rule),
            "remedy_macro_f1": ms.table[model]["macro_f1"], "remedy_macro_f1_ci95": ms.table[model]["ci95"],
            "registered_macro_f1": ms.table[REGISTERED]["macro_f1"],
            "registered_macro_f1_ci95": ms.table[REGISTERED]["ci95"]}


def runs_table(ev) -> dict:
    """Per run: the scorer's counts, exact macro-F1 and confusion matrix (copied from score.evaluate's output)."""
    out = {}
    for (model, seed), r in sorted(ev.runs.items()):
        exact = r["macro_f1"]
        out[f"{model}_seed{seed}"] = {
            "model": model, "seed": seed, "source": MODELS[model],
            **{k: r[k] for k in ("n_predictions", "n_scored_crops", "n_missing", "n_invalid", "n_not_in_manifest")},
            "macro_f1": None if exact is None else float(exact), "macro_f1_exact": None if exact is None else str(exact),
            "ci95": S.percentile_interval(ev.draws[(model, seed)]) if (model, seed) in ev.draws else None,
            "confusion": r["confusion"].tolist()}
    return out


def run_warnings(ev) -> list[str]:
    out = []
    for (model, seed), r in sorted(ev.runs.items()):
        for field, text in (("n_missing", "scored crops have no prediction (counted as errors)"),
                            ("n_invalid", "scored crops have an invalid prediction (counted as errors)"),
                            ("n_not_in_manifest", "predictions are of crop ids not in the manifest (ignored)")):
            if r[field]:
                out.append(f"{model} seed {seed}: {r[field]} {text}")
    if ev.data["unlabeled_columns"]:
        out.append(f"labels: {ev.data['unlabeled_columns']} columns with crops have no pass-1 label (excluded)")
    return out


def cross_check(variant: str, path: Path, ev, ms, shas: dict, verified: dict, root: Path) -> dict:
    """The registered clutter heads here must reproduce the frozen scorer's own two-floor run of the variant."""
    try:
        doc = json.loads(Path(path).read_bytes().decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused(f"--check-score {variant}: {path} cannot be read as JSON ({exc.__class__.__name__})") from None
    problems = []
    if doc.get("script_sha256") != FROZEN_SCORER_SHA256:
        problems.append("it was not written by the frozen scorer")
    if doc.get("variant") != variant:
        problems.append(f"its variant is {doc.get('variant')!r}")
    if doc.get("development_only") is not False or (doc.get("label_source") or {}).get("labeler") != "user":
        problems.append("it is not a course (user-label) result")
    st = doc.get("settings") or {}
    if st.get("floors") != FLOORS or st.get("bootstrap_b") != B or st.get("bootstrap_seed") != SEED:
        problems.append("its floors, B or seed differ")
    roles = {e.get("role"): e.get("sha256") for e in doc.get("inputs") or []}
    for role, want in (("labels_pass1", shas["labels"]), ("manifest", shas["manifest"]), ("tours", shas["tours"])):
        if roles.get(role) != want:
            problems.append(f"its {role} input is another file")
    for seed in SEEDS:
        if roles.get(f"predictions:{ARM}_seed{seed}.csv") != verified[(variant, REGISTERED, seed)]["sha256"]:
            problems.append(f"its {ARM} seed {seed} predictions are another file")
    theirs, mine = (doc.get("models") or {}).get(REGISTERED) or {}, ms.table[REGISTERED]
    compared = ("status", "seeds", "complete", "macro_f1_exact", "macro_f1", "ci95", "per_seed", "per_seed_ci95")
    for key in compared:
        if theirs.get(key) != mine.get(key):
            problems.append(f"clutter {key} differs")
    if (doc.get("data") or {}).get("scored_column_table") != ev.data["scored_column_table"]:
        problems.append("its scored columns differ")
    if problems:
        raise Refused(f"--check-score {variant}: {rel(path, root)}: " + "; ".join(problems))
    return {"path": rel(path, root), "sha256": sha256_file(path), "equal": True,
            "compared": [f"models.clutter.{k}" for k in compared] + ["data.scored_column_table", "inputs (labels, "
                                                                     "manifest, tours, clutter predictions)",
                                                                     "settings (floors, B, seed)", "script_sha256"]}


def _f3(x) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _signed(x) -> str:
    return "n/a" if x is None else f"{x:+.3f}"


def _ci(ci) -> str:
    return "n/a" if not ci else f"{ci[0]:.3f} to {ci[1]:.3f}"


def render_markdown(doc: dict) -> str:
    lines = ["# CMP 728: confirmatory comparisons E2-C1 and E2-C2 on both floors (course test, user labels)", "",
             f"Registered in protocol Section 27 (D55) and in remedies.py KAT2_NOTE before any Kat_2 label existed; "
             f"handling fixed in Section 37 (D101 (d) 6). Frozen scorer score.py `{doc['scorer']['sha256'][:16]}`; "
             f"floors {', '.join(doc['settings']['floors'])}; B = {doc['settings']['bootstrap_b']}, seed "
             f"{doc['settings']['bootstrap_seed']}; 95% percentile intervals over columns, every run on the same "
             f"column draws (paired). The noise variant decides; the zero variant is the sensitivity reading.", "",
             f"Rule: {RULE}.", "",
             "| comparison | variant | remedy macro-F1 | registered macro-F1 | difference | 95% interval | share of draws "
             "<= 0 | verdict |", "|---|---|---|---|---|---|---|---|"]
    for variant in VARIANTS:
        for cid in COMPARISONS:
            r = doc["variants"][variant]["readings"][cid]
            label = f"{cid.replace('_', '-')} ({r['remedy']} - registered)"
            if r["verdict"] == "not evaluable":
                lines.append(f"| {label} | {variant} ({r['role']}) | n/a | n/a | n/a | n/a | n/a | not evaluable: "
                             f"{r['reason']} |")
                continue
            lines.append(f"| {label} | {variant} ({r['role']}) | {_f3(r['remedy_macro_f1'])} "
                         f"({_ci(r['remedy_macro_f1_ci95'])}) | {_f3(r['registered_macro_f1'])} "
                         f"({_ci(r['registered_macro_f1_ci95'])}) | {_signed(r['difference'])} | {_ci(r['ci95'])} | "
                         f"{_f3(r['share_draws_le_0'])} | {r['verdict']} |")
    rd = doc["readings"]
    lines += ["", f"Reading (noise decides): E2-C1 {rd['E2_C1']}; E2-C2 {rd['E2_C2']}. Sensitivity (zero): E2-C1 "
                  f"{rd['sensitivity_zero']['E2_C1']}; E2-C2 {rd['sensitivity_zero']['E2_C2']}."]
    for variant in VARIANTS:
        d = doc["variants"][variant]["data"]
        lines.append(f"Scored ({variant}): {d['n_scored_columns']} columns, {d['n_scored_crops']} crops; classes "
                     f"averaged: {', '.join(d['classes_present']) or 'none'}.")
    lines += [f"Labels: {doc['labels']['path']} (sha256 `{doc['labels']['sha256'][:16]}`). Warnings: "
              f"{len(doc['warnings'])} (listed in the JSON).", "", f"Ground truth note. {D100_NOTE}"]
    return "\n".join(lines) + "\n"


def create_new(path: Path, data: bytes) -> None:
    """Create `path` with `data`; an existing file is never replaced (hard link of a temporary file, else 'x')."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        f = open(tmp, "xb")
    except FileExistsError:
        raise Refused(f"the temporary file {tmp} exists (a stopped earlier run?); remove it first") from None
    with f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise Refused(f"{path} appeared meanwhile; it is never overwritten") from None
        except OSError:
            try:
                with open(path, "xb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
            except FileExistsError:
                raise Refused(f"{path} appeared meanwhile; it is never overwritten") from None
    finally:
        tmp.unlink()


def parse_checks(values: list[str] | None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for value in values or []:
        variant, sep, path = value.partition("=")
        if not sep or variant not in VARIANTS or not path:
            raise Refused(f"--check-score must be VARIANT=PATH with VARIANT in {VARIANTS}, got {value!r}")
        if variant in out:
            raise Refused(f"--check-score {variant} is given twice")
        out[variant] = Path(path)
    return out


def confirm(args) -> dict:
    """Every step of the docstring; returns the result document (nothing written)."""
    out_json = Path(args.out)
    if out_json.suffix.lower() != ".json":
        raise Refused(f"--out must name a .json file, got {out_json}")
    out_md = out_json.with_suffix(".md")
    for p in (out_json, out_md):
        if p.exists():
            raise Refused(f"{p} exists; this analysis is never overwritten")
    checks = parse_checks(args.check_score)
    scorer = Path(S.__file__).resolve()
    scorer_sha = sha256_file(scorer)
    if scorer_sha != FROZEN_SCORER_SHA256:
        raise Refused(f"the imported score.py ({scorer}) is not the frozen scorer (sha256 {scorer_sha[:16]}...)")
    if (S.BOOT_B, S.BOOT_SEED) != (B, SEED):              # cannot happen with the frozen scorer
        raise AssertionError("the frozen scorer's defaults are not B 10000 and seed 0")
    root = Path(args.root).resolve()
    verified, lists = verify_predictions(root, Path(args.preds_dir), Path(args.remedies_dir), Path(args.freeze_dir))

    log: list[dict] = []
    warnings: list[str] = []
    try:
        expected = S.expected_columns(FLOORS, log)
        all_crops, notes = S.read_manifest(Path(args.manifest), "manifest", log)
        warnings += notes
        lab = S.read_labels(Path(args.labels), 1, log)
        table = S.check_tours(S.read_tours(Path(args.tours), log), FLOORS, expected)
    except ValueError as exc:
        raise Refused(f"score.py refuses an input: {exc}") from None
    if lab.development_only or lab.labeler != "user":
        raise Refused("the labels are not the user's course labels (labeler 'user', not development_only)")
    missing_floors = [f for f in FLOORS if not any(k[0] == f for k in lab.by_column)]
    if missing_floors:
        raise Refused(f"the labels hold no column of {missing_floors}; E2-C1 and E2-C2 are scored on both floors")
    shas = {"labels": sha256_file(args.labels), "manifest": sha256_file(args.manifest),
            "tours": sha256_file(args.tours)}

    variants, cross = {}, {}
    for variant in VARIANTS:
        vcrops = S.select_variant(all_crops, variant)
        if not vcrops:
            raise Refused(f"the manifest has no crop of variant {variant!r}")
        try:
            crops, excluded = S.split_by_status(vcrops, table, FLOORS, expected)
        except ValueError as exc:
            raise Refused(f"score.py refuses the manifest against the tours: {exc}") from None
        runs, notes = load_runs(variant, verified, all_crops)
        warnings += notes
        ev = S.evaluate(crops, lab.by_column, runs, FLOORS, B, SEED, known_ids={c.crop_id for c in vcrops})
        ms = S.summarize_models(ev, EXPECTED)
        diffs = S.paired_differences(ms, PAIRS)
        warnings += [f"{variant}: {w}" for w in run_warnings(ev)]
        for f in FLOORS:
            if sum(excluded[f].values()):
                warnings.append(f"{variant}: {sum(excluded[f].values())} crops on {f} are of columns not captured in "
                                f"their tour ({excluded[f]}); excluded from every metric")
        if variant in checks:
            cross[variant] = cross_check(variant, checks[variant], ev, ms, shas, verified, root)
        data = {k: v for k, v in ev.data.items() if k != "scored_column_table"}
        data["scored_column_table_sha256"] = sha256_bytes(json.dumps(ev.data["scored_column_table"]).encode("utf-8"))
        data["n_excluded_not_captured_per_floor"] = excluded
        variants[variant] = {
            "variant": variant, "role": ROLE[variant], "data": data,
            "models": {m: ms.table[m] for m in MODELS},
            "differences": diffs,
            "readings": {cid: reading(ms, diffs, model, variant) for cid, model in COMPARISONS.items()},
            "runs": runs_table(ev)}

    inputs = [{"role": e["role"], "path": e["path"], "sha256": e["sha256"]} for e in log]
    inputs += [{"role": f"predictions:{model}:{variant}:seed{seed}", "path": v["key"], "sha256": v["sha256"]}
               for (variant, model, seed), v in sorted(verified.items())]
    readings = {cid: variants["noise"]["readings"][cid]["verdict"] for cid in COMPARISONS}
    readings["sensitivity_zero"] = {cid: variants["zero"]["readings"][cid]["verdict"] for cid in COMPARISONS}
    readings["noise_and_zero_agree"] = all(readings[c] == readings["sensitivity_zero"][c] for c in COMPARISONS)
    return {
        "what": "CONFIRMATORY E2-C1 and E2-C2 on both floors (protocol Section 27, D55; remedies.py KAT2_NOTE; Section "
                "37, D101 (d) 6). Course test, user labels.",
        "registration": REGISTRATION, "rule": RULE,
        "comparisons": {cid: {"remedy_model": m, "remedy": MODELS[m], "registered_model": REGISTERED}
                        for cid, m in COMPARISONS.items()},
        "models": {m: SOURCE_TEXT[src] for m, src in MODELS.items()},
        "script": rel(SCRIPT), "script_sha256": sha256_file(SCRIPT),
        "scorer": {"path": rel(scorer), "sha256": scorer_sha},
        "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "numpy": S.np.__version__},
        "settings": {"floors": FLOORS, "bootstrap_b": B, "bootstrap_seed": SEED, "variants": ROLE,
                     "interval_percentiles": list(S.INTERVAL), "difference_snap": S.SNAP,
                     "scored_crops": "crops of the variant whose (floor, tour, column) status is captured (score.py)",
                     "functions": "score.expected_columns, read_manifest, read_labels, read_tours, check_tours, "
                                  "select_variant, split_by_status, read_predictions, check_variant_predictions, "
                                  "evaluate, summarize_models, paired_differences, percentile_interval"},
        "labels": {"path": rel(args.labels, root), "sha256": shas["labels"], "labeler": lab.labeler,
                   "development_only": lab.development_only, "n_items": lab.n_items, "n_columns": len(lab.by_column),
                   "n_duplicate_items": lab.n_duplicate_items, "n_conflicting_columns": lab.n_conflicting_columns},
        "hash_lists": lists,
        "readings": readings,
        "variants": variants,
        "cross_checks": cross or {"status": "not requested"},
        "ground_truth_note": D100_NOTE,
        "inputs": inputs,
        "warnings": warnings,
    }


def write_outputs(doc: dict, out_json: Path) -> tuple[Path, Path]:
    out_md = out_json.with_suffix(".md")
    md = render_markdown(doc).encode("utf-8")
    full = {**doc, "markdown": {"path": rel(out_md), "sha256": sha256_bytes(md)}}
    text = (json.dumps(full, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    create_new(out_md, md)
    create_new(out_json, text)
    return out_json, out_md


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Confirmatory E2-C1 and E2-C2 on both floors with the frozen scorer "
                                             "(protocol D55, D101 (d) 6).")
    ap.add_argument("--root", type=Path, default=ROOT,
                    help="the folder the hash lists' paths are relative to (default: the project root)")
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--tours", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path, help="the user's pass-1 labels of both floors (merged)")
    ap.add_argument("--preds-dir", required=True, type=Path, help="the registered predictions, preds/")
    ap.add_argument("--remedies-dir", required=True, type=Path, help="the remedy study folder, remedies/")
    ap.add_argument("--freeze-dir", required=True, type=Path, help="the freeze folder, freeze/")
    ap.add_argument("--check-score", action="append", metavar="VARIANT=PATH",
                    help="the frozen scorer's two-floor run of VARIANT, which the registered clutter must reproduce")
    ap.add_argument("--out", required=True, type=Path, help="the result .json; the .md is written beside it")
    args = ap.parse_args(argv)
    try:
        doc = confirm(args)
        json_path, md_path = write_outputs(doc, Path(args.out))
    except Refused as exc:
        print(f"kat2_confirmatory.py: refused: {exc}", file=sys.stderr)
        return 1
    print(f"kat2_confirmatory.py: wrote {rel(json_path)} and {rel(md_path)}")
    rd = doc["readings"]
    print(f"E2-C1: {rd['E2_C1']}; E2-C2: {rd['E2_C2']} (noise, decides); zero: E2-C1 {rd['sensitivity_zero']['E2_C1']}, "
          f"E2-C2 {rd['sensitivity_zero']['E2_C2']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
