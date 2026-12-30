"""cmp_score3.py -- CMP 728 comparison study, exploratory addition (protocol D126, Section 58): scoring of the
simulator-pretrained, real-fine-tuned heads (cmp3_ft_k00 ... cmp3_ft_kall) beside the learning curve of D124 (b) 4
(cmp3_real_k*, cmp3_simreal_k*). Decided after the Kat_2 results were seen: exploratory, descriptive, never a test.

NEW file, written 2026-12-01. The frozen score.py does all the scoring (its own functions, B 10000, seed 0) and the
frozen cmp_score.py gives the hash-list reader, the file verification and the prediction loader; neither is edited.

Steps
  1. Refuse if scores/cmp_round3_ft.json or .md exists (never overwritten).
  2. The imported score.py must be the frozen scorer (cmp_score.FROZEN_SCORER_SHA256 and freeze/step1_code.sha256).
  3. Every prediction file is checked against its freeze list before it is parsed: cmp3_ft_* against
     freeze/cmp_r3_ft.sha256, cmp3_real_* and cmp3_simreal_* against freeze/cmp_r2_curve.sha256; seeds 0-2 of every
     model, both variants (96 files). A missing list, a missing line or other bytes is a refusal.
  4. Labels labels/user_kat12/user_labels_pass1.json (the kit's merged labels), real/crops_manifest.csv and
     real/tours_score.json are read by score.py's readers.
  5. Per variant (noise, zero) and floor set (both, Kat_2, Kat_1): one score.evaluate call over all 48 runs, then
     summarize_models (seeds 0-2 expected for every model) and paired_differences for each k of 04, 08, 16, 32, all:
     ft - real and ft - simreal. cmp3_ft_k00 is compared with nothing.
  6. Writes work/out/cmp728/scores/cmp_round3_ft.json and .md. The files hold macro-F1 values, intervals and
     differences; no confusion matrix and no count by label is written or printed.

Run: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/cmp_score3.py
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
import score as S  # noqa: E402  (the frozen scorer, imported read-only)
import cmp_score as M  # noqa: E402  (frozen round-1 scoring script; its helpers are reused)

Refused = M.Refused
W = M.W
B = 10000
SEED = 0
SEEDS = (0, 1, 2)
VARIANTS = M.VARIANTS
FLOOR_SETS = M.FLOOR_SETS
KS = ("04", "08", "16", "32", "all")
FT_MODELS = ("cmp3_ft_k00",) + tuple(f"cmp3_ft_k{k}" for k in KS)
CURVE_MODELS = tuple(f"cmp3_{c}_k{k}" for c in ("real", "simreal") for k in KS)
MODELS = FT_MODELS + CURVE_MODELS
PAIRS = tuple((f"cmp3_ft_k{k}", f"cmp3_{c}_k{k}") for k in KS for c in ("real", "simreal"))
LISTS = {"cmp_r3_ft.sha256": FT_MODELS, "cmp_r2_curve.sha256": CURVE_MODELS}
OUT_NAME = "cmp_round3_ft.json"
MODEL_KEYS = ("status", "reason", "seeds", "missing_seeds", "extra_seeds", "complete", "macro_f1", "macro_f1_exact",
              "ci95", "per_seed", "per_seed_ci95")
NOTES = (
    "Exploratory (protocol D126): this addition was decided after the Kat_2 results were seen; nothing here is a test.",
    "cmp3_ft_k00 is the stage 1 head (simulator rows only, no real row); it is compared with nothing.",
    "cmp3_ft_k<k>: the stage 1 head of the same seed fine-tuned on the real rows of the k columns that D124 (b) 4 "
    "drew; cmp3_real_k<k> trains on those rows alone and cmp3_simreal_k<k> on those rows and the simulator rows "
    "together, in one stage.",
    "Every value is a mean over seeds 0-2; every run of a table is scored on the same column draws (paired).",
)


def verify(root: Path) -> tuple[dict, dict]:
    """({("main", variant, model, seed): verified file}, {list name: record}); each file against its own list."""
    freeze = root / W / "freeze"
    files, lists = {}, {}
    for name, models in LISTS.items():
        if not (freeze / name).exists():
            raise Refused(f"the freeze list {name} is missing; the predictions are scored only after their hash")
        entries = M.read_hash_list(freeze / name)
        lists[name] = {"path": f"{W}/freeze/{name}", "sha256": M.sha256_bytes((freeze / name).read_bytes())}
        for variant in VARIANTS:
            for model in models:
                for seed in SEEDS:
                    key = f"{W}/preds_cmp/{variant}/{model}_seed{seed}.csv"
                    if key not in entries:
                        raise Refused(f"{name} lists no {key}")
                    files[("main", variant, model, seed)] = M.verified_file(root, key, entries[key], name)
    return files, lists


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
    files, lists = verify(root)

    log: list[dict] = []
    warnings: list[str] = []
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

    expected = {m: SEEDS for m in MODELS}
    variants = {}
    for variant in VARIANTS:
        vcrops = S.select_variant(all_crops, variant)
        if not vcrops:
            raise Refused(f"the manifest has no crop of variant {variant!r}")
        runs, notes = M.load_runs(files, "main", variant, all_crops)
        warnings += notes
        if set(runs) != {(m, s) for m in MODELS for s in SEEDS}:
            raise Refused(f"the {variant} runs are not seeds 0-2 of the 16 models")
        variants[variant] = {}
        for name, floors in FLOOR_SETS.items():
            try:
                table = S.check_tours(records, floors, expected_cols)
                crops, _ = S.split_by_status(vcrops, table, floors, expected_cols)
            except ValueError as exc:
                raise Refused(f"score.py refuses the manifest against the tours: {exc}") from None
            ev = S.evaluate(crops, lab.by_column, runs, floors, B, SEED, known_ids={c.crop_id for c in vcrops})
            ms = S.summarize_models(ev, expected)
            diffs = S.paired_differences(ms, list(PAIRS))
            for (model, seed), r in sorted(ev.runs.items()):
                for field in ("n_missing", "n_invalid", "n_not_in_manifest"):
                    if r[field]:
                        warnings.append(f"{variant}, {name}: {model} seed {seed}: {field} = {r[field]}")
            variants[variant][name] = {
                "floors": floors, "role": M.SET_TEXT[name], "n_scored_columns": ev.data["n_scored_columns"],
                "n_scored_crops": ev.data["n_scored_crops"],
                "models": {m: {k: ms.table[m][k] for k in MODEL_KEYS if k in ms.table[m]} for m in MODELS},
                "differences": {f"{a}-{b}": diffs[f"{a}-{b}"] for a, b in PAIRS}}

    return {
        "what": "Comparison study, simulator pretraining with real fine-tuning (protocol Section 58, D126). "
                "Course test, user labels. Exploratory, descriptive only.",
        "models": list(MODELS), "pairs": [f"{a} - {b}" for a, b in PAIRS],
        "script": "scripts/cmp728/cmp_score3.py", "script_sha256": M.sha256_bytes(SCRIPT.read_bytes()),
        "scorer": {"path": M.SCORER_KEY, "sha256": scorer_sha},
        "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "numpy": S.np.__version__},
        "settings": {"bootstrap_b": B, "bootstrap_seed": SEED, "floor_sets": FLOOR_SETS, "variants": list(VARIANTS),
                     "seeds": list(SEEDS)},
        "labels": {"path": f"{W}/labels/user_kat12/user_labels_pass1.json",
                   "sha256": M.sha256_bytes(labels_path.read_bytes()), "labeler": lab.labeler},
        "hash_lists": lists, "variants": variants, "notes": list(NOTES),
        "inputs": {"read_by_scorer": [{"role": e["role"], "path": e["path"], "sha256": e["sha256"]} for e in log],
                   "predictions": [{"path": f["key"], "sha256": f["sha256"], "list": f["list"]}
                                   for _, f in sorted(files.items())]},
        "warnings": warnings,
    }


def _diff(d: dict) -> str:
    return d["status"] if d.get("status") != "evaluated" else f"{d['value']:+.3f} ({M._ci(d['ci95'])})"


def render_markdown(doc: dict) -> str:
    s = doc["settings"]
    lines = ["# CMP 728: simulator pretraining with real fine-tuning (course test, user labels) -- exploratory", "",
             f"Protocol Section 58 (D126). Frozen scorer score.py `{doc['scorer']['sha256'][:16]}`; B = "
             f"{s['bootstrap_b']}, seed {s['bootstrap_seed']}; macro-F1 with 95% percentile intervals over columns; "
             f"means over seeds 0-2; every run of a table is scored on the same column draws (paired)."]
    for variant in s["variants"]:
        sets = doc["variants"][variant]
        both = sets["both"]
        lines += ["", f"## Variant {variant} ({M.ROLE[variant]})", "",
                  f"Scored on both floors: {both['n_scored_columns']} columns, {both['n_scored_crops']} crops. "
                  f"Cells: macro-F1 (95% interval).", "",
                  "| model | seeds | both floors | Kat_2 alone | Kat_1 alone |", "|---|---|---|---|---|"]
        for m, entry in both["models"].items():
            seeds = ", ".join(map(str, entry.get("seeds", []))) or "-"
            lines.append(f"| {m} | {seeds} | {M._cell(entry)} | {M._cell(sets['kat2']['models'][m])} | "
                         f"{M._cell(sets['kat1']['models'][m])} |")
        lines += ["", "Paired differences, descriptive. Cells: difference (95% interval).", "",
                  "| difference | both floors | Kat_2 alone | Kat_1 alone | share of draws <= 0 (both floors) |",
                  "|---|---|---|---|---|"]
        for name, d in both["differences"].items():
            a, b = name.split("-", 1)
            lines.append(f"| {a} - {b} | {_diff(d)} | {_diff(sets['kat2']['differences'][name])} | "
                         f"{_diff(sets['kat1']['differences'][name])} | {M._f3(d.get('share_draws_le_0'))} |")
    lines += ["", "## Notes", ""] + [f"- {n}" for n in doc["notes"]]
    lines += ["", f"Per-seed values and every input's sha256 are in the JSON. Warnings: {len(doc['warnings'])} "
                  f"(listed in the JSON)."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Scoring of the fine-tuning addition of the comparison study (D126).")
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
        print(f"cmp_score3.py: refused: {exc}", file=sys.stderr)
        return 1
    print(f"cmp_score3.py: wrote {out_json} and {out_md}; warnings: {len(doc['warnings'])} (listed in the JSON)")
    for variant in VARIANTS:
        e = doc["variants"][variant]["both"]
        print(f"{variant}, both floors, macro-F1: "
              + ", ".join(f"{m[5:]} {M._f3(e['models'][m].get('macro_f1'))}" for m in MODELS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
