"""final_kat1_summary.py -- CMP 728: descriptive additions to the Kat_1 final test (protocol Section 24, D42 (c1)).

POST HOC, DESCRIPTIVE. Declared before the first scoring with the user's labels; never a hypothesis test.
Every scored Kat_1 column carries the user's label 'concrete', so the frozen macro-F1 of a run is its concrete F1,
2r / (1 + r), where r is the share of the run's scored crops predicted concrete (score.py: the mean over the classes
present among the scored columns; any other prediction, or an invalid one, is a false negative of concrete).

Per prediction set (the registered one, preds/<variant>, and the registered secondary one, preds_restricted/<variant>),
variant and model this file reports:
  - r and the false-alarm share 1 - r: per seed (exact) and as the seed mean, with a 95% percentile interval over the
    frozen scorer's own column resamples (score.bootstrap_column_draws with B = 10000 and seed 0, the same draws and
    the same pairing as the scorer; a draw value of a model is the mean over its seeds);
  - the predicted classes of the false alarms: crop counts summed over seeds and per seed;
  - a check, for every run, that 2r / (1 + r) equals the scorer's exact macro-F1;
  - copies of the registered results from the scorer's output files (macro-F1 with its interval, H1, H2, the paired
    differences, the floor progress error, coverage, twin fidelity of every twin version), so one file holds the table.
It reads the manifest, tours, labels and prediction CSVs through score.py's own readers and never opens an image.

    python -B scripts/cmp728/final_kat1_summary.py --out work/out/cmp728/analysis/final_kat1_summary.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402  (the frozen scorer, imported read-only; importing it reads nothing)

P = ROOT / "work" / "out" / "cmp728"
UL = P / "labels" / "user_kat1" / "user_labels_pass1.json"
MANIFEST = P / "real" / "crops_manifest.csv"
TOURS = P / "real" / "tours_score.json"
SCORES = P / "scores"
FLOORS = ["Kat_1"]
B, SEED = S.BOOT_B, S.BOOT_SEED
SETS = {"registered": "preds", "restricted": "preds_restricted"}
SCORE_FILE = {"registered": "final_kat1_{v}.json", "restricted": "final_kat1_restricted_{v}.json"}
TWINS = {"v1": "final_kat1_{v}.json", "v2": "final_kat1_twin_v2_{v}.json", "v1f": "final_kat1_twin_v1f_{v}.json",
         "v1f_s2": "final_kat1_twin_v1f_s2_{v}.json"}
PRED_NAMES = list(S.CLASSES) + ["no_valid_prediction"]


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return Path(path).resolve().relative_to(ROOT).as_posix()


def one_set(variant: str, pred_dir: Path, score_doc: dict, log: list) -> dict:
    expected = S.expected_columns(FLOORS, log)
    all_crops, _ = S.read_manifest(MANIFEST, "manifest", log)
    variant_crops = S.select_variant(all_crops, variant)
    labels = S.read_labels(UL, 1, log)
    runs, _ = S.read_predictions(pred_dir, "predictions", log)
    preds = {k: r.preds for k, r in runs.items()}
    if (S.CONSTANT, 0) not in preds:                        # as the scorer does (D10)
        preds[(S.CONSTANT, 0)] = S.constant_run(variant_crops)
    table = S.check_tours(S.read_tours(TOURS, log), FLOORS, expected)
    crops, _ = S.split_by_status(variant_crops, table, FLOORS, expected)
    ev = S.evaluate(crops, labels.by_column, preds, FLOORS, b=1, seed=SEED, known_ids={c.crop_id for c in variant_crops})
    cols = ev.columns
    if not cols or any(labels.by_column[k] != "concrete" for k in cols):
        raise SystemExit("this summary assumes every scored column is labelled concrete; it is not")
    total = np.array([len(ev.column_crops[k]) for k in cols], dtype=np.float64)
    weights = np.empty((B, len(cols)), dtype=np.float64)
    for i, idx in enumerate(S.bootstrap_column_draws(len(cols), B, SEED)):
        weights[i] = np.bincount(idx, minlength=len(cols))
    w_total = weights @ total
    run_out, r_draws = {}, {}
    for key in sorted(preds):
        counts = np.zeros((len(cols), S.K + 1), dtype=np.int64)
        for j, k in enumerate(cols):
            for cid in ev.column_crops[k]:
                raw = preds[key].get(cid)
                counts[j, S.NO_PRED if raw is None else S.pred_index(raw)] += 1
        conc = counts[:, S.CONCRETE].astype(np.float64)
        r = Fraction(int(counts[:, S.CONCRETE].sum()), int(counts.sum()))
        f1 = ev.runs[key]["macro_f1"]
        run_out[key] = {"r_exact": r, "f1_check": 2 * r / (1 + r) == f1, "f1_exact": f1,
                        "pred_counts": {n: int(counts[:, c].sum()) for c, n in enumerate(PRED_NAMES)}}
        r_draws[key] = (weights @ conc) / w_total
    models = {}
    for name in S.EXPECTED_SEEDS:
        seeds = sorted(s for m, s in run_out if m == name)
        if not seeds:
            continue
        r_mean = sum(run_out[(name, s)]["r_exact"] for s in seeds) / len(seeds)
        draws = np.mean([r_draws[(name, s)] for s in seeds], axis=0)
        summed = {n: sum(run_out[(name, s)]["pred_counts"][n] for s in seeds) for n in PRED_NAMES}
        reg = score_doc["models"][name]
        models[name] = {
            "seeds": seeds,
            "n_scored_crops_per_seed": int(total.sum()),
            "share_predicted_concrete": float(r_mean),
            "false_alarm_share": float(1 - r_mean),
            "false_alarm_share_ci95": S.percentile_interval(1.0 - draws),
            "false_alarm_share_per_seed": {str(s): float(1 - run_out[(name, s)]["r_exact"]) for s in seeds},
            "predicted_counts_summed_over_seeds": summed,
            "predicted_counts_per_seed": {str(s): run_out[(name, s)]["pred_counts"] for s in seeds},
            "check_2r_over_1_plus_r_equals_scorer_macro_f1": all(run_out[(name, s)]["f1_check"] for s in seeds),
            "registered_macro_f1": reg.get("macro_f1"),
            "registered_macro_f1_ci95": reg.get("ci95"),
            "registered_macro_f1_per_seed": reg.get("per_seed"),
        }
    fpe = score_doc["secondary"]["floor_progress_error"]
    for name, rec in fpe.get("models", {}).items():
        if name in models:
            # with every true label concrete, the error is the share of covered columns not reported concrete
            models[name]["column_level_not_concrete_share"] = rec.get("all_floors")
    return {"variant": variant, "predictions": rel(pred_dir), "n_scored_columns": len(cols),
            "n_scored_crops": int(total.sum()), "classes_present": score_doc["data"]["classes_present"],
            "models": models, "differences": score_doc["differences"], "hypotheses": score_doc["hypotheses"],
            "sim_to_real": score_doc.get("sim_to_real"), "coverage": score_doc["secondary"].get("coverage")}


def twin_rows(variant: str) -> dict:
    out = {}
    for tw, pattern in TWINS.items():
        path = SCORES / pattern.format(v=variant)
        doc = json.loads(path.read_text(encoding="utf-8"))
        tf = doc["secondary"]["twin_fidelity"]
        out[tw] = {"file": rel(path), "status": tf.get("status"), "viewpoints": tf.get("viewpoints"),
                   "real_minus_twin": tf.get("real_minus_twin"), "models": tf.get("models")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Descriptive additions to the CMP 728 Kat_1 final test (D42 c1).")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    log: list = []
    result = {"what": "POST HOC, DESCRIPTIVE additions to the Kat_1 final test (protocol Section 24, D42 c1); "
                      "course test, user labels; never a hypothesis test",
              "script": rel(Path(__file__)), "script_sha256": sha(Path(__file__)), "labels": rel(UL),
              "labels_sha256": sha(UL), "bootstrap": {"b": B, "seed": SEED, "draws": "score.bootstrap_column_draws"},
              "sets": {}, "twin_fidelity": {}, "score_files": {}}
    for v in S.VARIANTS:
        for set_name, folder in SETS.items():
            path = SCORES / SCORE_FILE[set_name].format(v=v)
            doc = json.loads(path.read_text(encoding="utf-8"))
            if doc.get("development_only") or doc["label_source"]["labeler"] != "user":
                raise SystemExit(f"{path}: not a course (user-label) result")
            result["score_files"][f"{set_name}_{v}"] = {"path": rel(path), "sha256": sha(path)}
            result["sets"][f"{set_name}_{v}"] = one_set(v, P / folder / v, doc, log)
        result["twin_fidelity"][v] = twin_rows(v)
    seen = {}
    for rec in log:
        seen.setdefault(rec["path"], rec["sha256"])
    result["inputs"] = [{"path": p, "sha256": h} for p, h in sorted(seen.items())]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
