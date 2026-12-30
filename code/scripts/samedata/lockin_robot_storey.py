"""Per-storey robot tour metrics and the realised re-inspection share (night 20 Dec 2026; robot tours protocol v1
asks for per-storey metrics, which robot_tours.py tours pools away). Re-runs the same deterministic tours as
robot_tours.py cmd_tours (its Storey class, load_storey, simfit and seeds; robot_tours.py is imported, not edited) for
the main operating points R@0, H@0, Q@0, R@sim and Q@sim, and keeps each storey's element accuracy, views per element
and the share of elements re-viewed. Before writing, the pooled accuracy of every operating point must equal the
tours file's value (to 1e-4), else nothing is written. Also the realised share of own-arm simulator crops whose
first-view confidence lies below the simulator threshold (the protocol's budget is about 20 %).

  python -B scripts/samedata/lockin_robot_storey.py --tests bim_s1,bim_s2,bim_s3 --out robot_storey_sim
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "work", "out", "samedata", "lockin")


def share_below(P: np.ndarray, tau: float) -> float:
    """Share of rows whose top probability is strictly below tau (the tour's re-inspection test)."""
    return float((np.asarray(P).max(1) < tau).mean())


def split(sizes: list, values: list) -> list:
    if sum(sizes) != len(values):
        raise ValueError(f"sizes {sizes} do not cover {len(values)} values")
    out, k = [], 0
    for n in sizes:
        out.append(list(values[k:k + n]))
        k += n
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tests", default="bim_s1,bim_s2,bim_s3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = os.path.join(OUT, a.out + ".json")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    import robot_tours as RT
    import arm_train as A
    tests = a.tests.split(",")
    tours_path = os.path.join(RT.OUT, f"tours_{'_'.join(tests)}_sim.json")
    tours = json.load(open(tours_path, encoding="utf-8"))["models"]
    simfit = json.load(open(os.path.join(RT.OUT, "simfit.json"), encoding="utf-8"))["fits"]
    storeys = [RT.Storey(RT.load_storey(t)) for t in tests]
    sizes = [len(st.els) for st in storeys]
    res, checks = {}, []
    for fam in RT.FAMILIES:
        for arm in A.ARMS:
            key = f"{fam}/{arm}"
            fit = simfit.get(key)
            tau = fit["tau"]
            rows = json.load(open(os.path.join(RT.OUT, "simval", arm, "rows.json"), encoding="utf-8"))["rows"]
            pred = json.load(open(os.path.join(RT.OUT, "simval", arm, f"pred3_{fam}.json"),
                                  encoding="utf-8"))["pred"][arm]
            P = np.array([pred[r["code"]] for r in rows])
            entry = {"tau_sim": tau, "sim_share_below_tau": round(share_below(P, tau), 4), "ops": {}}
            for pol in ("R", "H", "Q"):
                taus = (0.0, tau)
                acc = {t: [] for t in taus}
                per = {t: [] for t in taus}
                views = {t: [] for t in taus}
                rev = {t: [] for t in taus}
                for seed in (RT.SEEDS if pol == "R" else (0,)):
                    for start in (0, 1, 2):
                        runs = [st.run(st.S["preds"][fam][arm], pol, seed, start, fit, taus) for st in storeys]
                        for t in taus:
                            cor = [c for r in runs for c in r[t]["correct"]]
                            acc[t].append(float(np.mean(cor)))
                            per[t].append([float(np.mean(c)) for c in split(sizes, cor)])
                            views[t].append([r[t]["views"] for r in runs])
                for t in taus:
                    lab = f"{pol}@{t:g}" if t == 0.0 else f"{pol}@sim"
                    file_key = f"{pol}@{t:g}"
                    pooled = round(float(np.mean(acc[t])), 4)
                    want = tours[key]["summary"][file_key]["accuracy"]
                    checks.append((key, lab, pooled, want))
                    pv = np.mean(np.array(views[t]), axis=0)
                    entry["ops"][lab] = {"accuracy": pooled,
                                         "accuracy_per_storey": np.mean(np.array(per[t]), axis=0).round(4).tolist(),
                                         "views_per_element_per_storey": pv.round(3).tolist()}
            res[key] = entry
    bad = [c for c in checks if abs(c[2] - c[3]) > 1e-4]
    if bad:
        raise SystemExit(f"pooled accuracy does not reproduce the tours file: {bad[:5]}")
    fam_rows = {}
    for fam in RT.FAMILIES:
        keys = [k for k in res if k.startswith(fam + "/")]
        for op in ("R@0", "H@0", "Q@0", "R@sim", "Q@sim"):
            M = np.array([res[k]["ops"][op]["accuracy_per_storey"] for k in keys])
            fam_rows[f"{fam} {op}"] = {"mean_per_storey": M.mean(0).round(4).tolist(), "n_arms": len(keys)}
        fam_rows[f"{fam} sim share below tau"] = {
            "mean": round(float(np.mean([res[k]["sim_share_below_tau"] for k in keys])), 4),
            "min": round(float(np.min([res[k]["sim_share_below_tau"] for k in keys])), 4),
            "max": round(float(np.max([res[k]["sim_share_below_tau"] for k in keys])), 4)}
    doc = {"format": "lockin-robot-storey/1", "tours_file": os.path.relpath(tours_path, ROOT).replace(os.sep, "/"),
           "tests": tests, "elements_per_storey": sizes, "check": f"{len(checks)} pooled values reproduced",
           "family_means": fam_rows, "models": res}
    with open(out, "xb") as fh:
        fh.write((json.dumps(doc, indent=1) + "\n").encode("utf-8"))
    for k, v in fam_rows.items():
        print(k, v)
    print(f"{len(res)} models, {len(checks)} pooled values reproduced; {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
