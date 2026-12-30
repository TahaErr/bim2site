"""twin_compare.py -- CMP 728: v1 / v1f / v1f_s2 / v2 twins side by side, with the decision rule of protocol D38.

NEW file, written 2026-11-28 by the orchestrator BEFORE any v1f or v1f_s2 result existed (v1 and v2 results existed).
EXPLORATORY / secondary: twin numbers never change a primary result. Numbers only; no image is opened.
Twins (protocol Sections 13, 17-20):
  v1      the first twins: original SfM cloud, float holdout (work/out/cmp728/twin, analysis/twin_diag.json,
          scores/dev_<v>_<lab>.json, analysis/twin_feature_gap.json)
  v1f     exact holdout, original cloud filtered on all observations (2 px, 2 deg), draw seed 20261128
  v1f_s2  as v1f with draw seed 20261129 (the replicate that measures draw variation)
  v2      exact holdout, cloud re-triangulated from kept observations only, same filters, seed 20261128
Metrics per floor (twin_diag outputs): median frame PSNR at the robot's test views (1920x1080), the share of test
frames >= 20 dB, the median PSNR on Brush's eval split. Per model (score outputs, noise variant, all columns): the
twin-fidelity value real - twin and the twin macro-F1 on the shared viewpoints. Feature gap: median paired cosine.
Decision rule (D38, registered before any v1f result): with r = |v1f - v1f_s2| (draw variation) for a metric,
  v2 - v1f is called an effect of the held-out information iff |v2 - v1f| > r;
  v1f - v1 is called an effect of filtering (+ the one-frame holdout fix) iff |v1f - v1| > r.
Note: the twin-fidelity values are computed on each twin's own gated viewpoints, which differ between twins; the
rule is applied to them as registered, and the viewpoint counts are reported next to them.
Output: work/out/cmp728/analysis/twin_compare.json
CLI: python -B scripts/cmp728/twin_compare.py
"""
from __future__ import annotations

import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
C = os.path.join(ROOT, "work", "out", "cmp728")
TWINS = {
    "v1": {"diag": "analysis/twin_diag.json", "score": "scores/dev_noise_all.json", "gap": "analysis/twin_feature_gap.json",
           "eval": "twin/twin_eval.json"},
    "v1f": {"diag": "analysis/twin_v1f_diag.json", "score": "scores/twin_v1f_dev_noise_all.json",
            "gap": "analysis/twin_v1f_feature_gap.json", "eval": "twin_v1f/twin_eval.json"},
    "v1f_s2": {"diag": "analysis/twin_v1f_s2_diag.json", "score": "scores/twin_v1f_s2_dev_noise_all.json",
               "gap": "analysis/twin_v1f_s2_feature_gap.json", "eval": "twin_v1f_s2/twin_eval.json"},
    "v2": {"diag": "analysis/twin_v2_diag.json", "score": "scores/twin_v2_dev_noise_all.json",
           "gap": "analysis/twin_v2_feature_gap.json", "eval": "twin_v2/twin_eval.json"},
}
MODELS = ("plain", "appearance", "clutter", "vlm_qwen25vl7b")


def load(rel):
    p = os.path.join(C, rel)
    with open(p, encoding="utf-8") as f:
        return json.load(f), hashlib.sha256(open(p, "rb").read()).hexdigest()


def metrics(tw):
    m, shas = {}, {}
    d, shas["diag"] = load(TWINS[tw]["diag"])
    for fc in ("1d", "2d"):
        f = d["floors"][fc]
        m["%s.test_psnr_median" % fc] = f["test_view_psnr_db"]["median"]
        m["%s.test_share_pass_20db" % fc] = f["test_share_pass_20db"]
        m["%s.eval_split_psnr_median" % fc] = f["eval_split_psnr_db"]["median"]
    s, shas["score"] = load(TWINS[tw]["score"])
    if not (s["development_only"] and s["what"].startswith("DEVELOPMENT")):
        raise SystemExit("%s is not a development score" % TWINS[tw]["score"])
    tf = s["secondary"]["twin_fidelity"]
    m["n_shared_viewpoints"] = tf["viewpoints"]["n_shared_viewpoints"]
    for mod in MODELS:
        e = tf["real_minus_twin"][mod]
        m["%s.real_minus_twin" % mod] = e["value"]
        m["%s.twin_on_shared" % mod] = e["twin_on_shared"]
    g, shas["gap"] = load(TWINS[tw]["gap"])
    m["paired_cos_median"] = g["paired_cos_real_twin"]["median"]
    return m, shas


def main():
    res = {"note": "EXPLORATORY; decision rule of protocol D38", "twins": {}, "inputs_sha256": {}}
    for tw in TWINS:
        res["twins"][tw], res["inputs_sha256"][tw] = metrics(tw)
    M = res["twins"]
    rows = {}
    for k in M["v1"]:
        if k == "n_shared_viewpoints":
            continue
        r = abs(M["v1f"][k] - M["v1f_s2"][k])
        d_leak = M["v2"][k] - M["v1f"][k]
        d_filt = M["v1f"][k] - M["v1"][k]
        rows[k] = {"v1": M["v1"][k], "v1f": M["v1f"][k], "v1f_s2": M["v1f_s2"][k], "v2": M["v2"][k],
                   "draw_variation": r, "v2_minus_v1f": d_leak, "v1f_minus_v1": d_filt, "v2_minus_v1": M["v2"][k] - M["v1"][k],
                   "held_out_information_effect": abs(d_leak) > r, "filtering_effect": abs(d_filt) > r}
    res["contrasts"] = rows
    res["viewpoints"] = {tw: M[tw]["n_shared_viewpoints"] for tw in M}
    res["script_sha256"] = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    out = os.path.join(C, "analysis", "twin_compare.json")
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    os.replace(out + ".tmp", out)
    for k, v in rows.items():
        print("%-34s v1 %8.4f v1f %8.4f s2 %8.4f v2 %8.4f | draw %.4f | v2-v1f %+.4f %s | v1f-v1 %+.4f %s" % (
            k, v["v1"], v["v1f"], v["v1f_s2"], v["v2"], v["draw_variation"], v["v2_minus_v1f"],
            "EFFECT" if v["held_out_information_effect"] else "within", v["v1f_minus_v1"],
            "EFFECT" if v["filtering_effect"] else "within"))
    print("viewpoints", res["viewpoints"])


if __name__ == "__main__":
    main()
