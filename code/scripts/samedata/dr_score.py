"""Addendum C comparisons on the held-out drone evaluation (protocol section 10).

Reads work/out/samedata/drone/<name>.json (dr_train eval) and writes <name>_score.json (never overwritten): per policy
and density level the mean and SD of each metric plus the coverage share (columns viewed / reachable columns); per
held-out storey the paired differences hybrid - greedy, e2e - greedy and hybrid - e2e in columns viewed and path length
(pre-registered), mean and 95 % percentile bootstrap over storeys (2,000 resamples, seed 0), per level and pooled.
Refused steps, coverage share and success get the same treatment, marked as added after the protocol.

CLI: python -B scripts/samedata/dr_score.py [--name eval_heldout]
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DRONE = os.path.join(ROOT, "work", "out", "samedata", "drone")
N_BOOT = 2000
BOOT_SEED = 0
PAIRS = (("hybrid", "greedy"), ("e2e", "greedy"), ("hybrid", "e2e"))
PREREG = ("columns_viewed", "path_m")
ADDED = ("coverage", "refused", "success")
METRICS = ("columns_total", "columns_reachable", "columns_viewed", "coverage", "views_per_column", "path_m", "steps",
           "refused", "unreachable", "success", "completed")


def _value(row, key):
    if key == "coverage":
        reach = row.get("columns_reachable") or 0
        return float(row["columns_viewed"]) / reach if reach else float("nan")
    return float(row[key])


def group_means(rows) -> dict:
    """{(policy, level): {metric: mean, metric + '_sd': SD, 'n': count}}; level 'all' pools the levels."""
    out = {}
    keys = sorted({(r["policy"], r["level"]) for r in rows}) + sorted({(r["policy"], "all") for r in rows})
    for pol, lvl in keys:
        sel = [r for r in rows if r["policy"] == pol and (lvl == "all" or r["level"] == lvl)]
        g = {"n": len(sel)}
        for m in METRICS:
            if all(m in r or m == "coverage" for r in sel):
                v = np.array([_value(r, m) for r in sel], float)
                g[m] = float(np.nanmean(v))
                g[m + "_sd"] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0
        out[(pol, lvl)] = g
    return out


def paired(rows, a: str, b: str, metric: str, level=None) -> dict:
    """Paired difference a - b per (level, storey_seed); mean and 95 % percentile bootstrap (seeded)."""
    def table(pol):
        return {(r["level"], r["storey_seed"]): _value(r, metric) for r in rows
                if r["policy"] == pol and (level is None or r["level"] == level)}
    ta, tb = table(a), table(b)
    keys = sorted(set(ta) & set(tb))
    d = np.array([ta[k] - tb[k] for k in keys], float)
    if not len(d):
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    boots = d[idx].mean(axis=1)
    return {"n": int(len(d)), "mean": float(d.mean()), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5)), "a_better_share": float(np.mean(d > 0)),
            "equal_share": float(np.mean(d == 0))}


def score(rows) -> dict:
    levels = sorted({r["level"] for r in rows}, key=["low", "mid", "high"].index) + ["all"]
    comps = []
    for a, b in PAIRS:
        for metric in PREREG + ADDED:
            for lvl in levels:
                res = paired(rows, a, b, metric, None if lvl == "all" else lvl)
                comps.append(dict(a=a, b=b, metric=metric, level=lvl, prereg=metric in PREREG, **res))
    groups = [dict(policy=p, level=l, **g) for (p, l), g in group_means(rows).items()]
    return {"groups": groups, "comparisons": comps}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="eval_heldout")
    args = ap.parse_args(argv)
    src = os.path.join(DRONE, args.name + ".json")
    with open(src, "rb") as f:
        data = json.loads(f.read().decode("utf-8"))
    out = score(data["rows"])
    out.update(format="drone-eval-score/1", source=src, n_boot=N_BOOT, boot_seed=BOOT_SEED,
               eval_code_sha16=data.get("code_sha16"), models=data.get("models"))
    dst = os.path.join(DRONE, args.name + "_score.json")
    with open(dst, "xb") as f:
        f.write((json.dumps(out, indent=1) + "\n").encode("utf-8"))
    print("dr_score:", len(out["comparisons"]), "comparisons ->", dst)


if __name__ == "__main__":
    sys.exit(main())
