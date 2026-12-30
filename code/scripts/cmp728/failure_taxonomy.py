"""failure_taxonomy.py -- CMP 728: a failure taxonomy of the whole pipeline, computed from the result files.

DESCRIPTIVE and POST HOC. It reads frozen result files and writes one table in three forms. It tests no hypothesis,
changes no registered result, opens no image and imports no project module.

Stages and the scope of what each may use (the project's standing rules):
  1. Robot and navigation: label-free statistics of the six tours on both floors (real/tours.json,
     real/tours_score.json, analysis/robot_stats.json).
  2. Perception: Kat_1 only, with the user's blind labels (analysis/final_kat1_summary.json, scores/final_kat1_*.json).
     Nothing derived from Kat_2 predictions or labels is computed or shown. One development value is quoted, pooled
     over both floors on the agent labels: plain's H1 gap under the restricted decision
     (scores/posthoc_restricted_noise_all.json); no per-floor development number and no development value of the
     constant baseline is read.
  3. Twins: label-free PSNR on both floors (analysis/twin_*diag.json, analysis/twin_compare.json); twin fidelity on
     Kat_1 with the user's labels (scores/final_kat1*.json).
  4. Simulator: sim/dataset.json, the simulator audit files verify/sim_audit/audit_tables.json and pixel_probe.json,
     preds_sim/matrix.json, one line of scripts/cmp728/sim_render.py, and statements of protocol.md (Sections 6, 13).
  5. Evaluation design: the Kat_1 score file, the answer times of the user's label export (the label values are not
     used), the absence of a pass-2 file, and statements of protocol.md (Sections 24, 25).

Provenance. Every number in the outputs is read from a file or derived from numbers read from files. For each value
the JSON output records the source path and its JSON key as a JSON Pointer (RFC 6901); a derived value records the
key pattern and the derivation; a statement of protocol.md records the line, the section and the quoted text (the
protocol is append-only, so the line numbers of earlier sections do not move); a code fact records the line of the
code. Only the files named in this script are opened, each by its explicit path: no directory is listed or globbed.

Outputs (UTF-8, written atomically):
  work/out/cmp728/analysis/failure_taxonomy.json   rows, values with sources, cross-checks, discrepancies, inputs
  work/out/cmp728/package/tables/failure_taxonomy.md    one table per stage, full wording
  work/out/cmp728/package/tables/failure_taxonomy.tex   one booktabs/tabularx table at page width, short wording
The .tex needs \\usepackage{booktabs,tabularx,array}; it is a table* float, so it spans the page in a two-column
document and is an ordinary table in a one-column one.

CLI:  PYTHONIOENCODING=utf-8 python -B scripts/cmp728/failure_taxonomy.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CMP = "work/out/cmp728"

# ---- inputs, each opened by its explicit path ------------------------------------------------------------------
TOURS = f"{CMP}/real/tours.json"
TOURS_SCORE = f"{CMP}/real/tours_score.json"
ROBOT = f"{CMP}/analysis/robot_stats.json"
SUMMARY = f"{CMP}/analysis/final_kat1_summary.json"
FINAL = {"noise": f"{CMP}/scores/final_kat1_noise.json", "zero": f"{CMP}/scores/final_kat1_zero.json"}
RESTRICTED = {"noise": f"{CMP}/scores/final_kat1_restricted_noise.json",
              "zero": f"{CMP}/scores/final_kat1_restricted_zero.json"}
TWINS = ("v1", "v2", "v1f", "v1f_s2")
TWIN_SCORE = {("v1", v): FINAL[v] for v in ("noise", "zero")}
TWIN_SCORE.update({(t, v): f"{CMP}/scores/final_kat1_twin_{t}_{v}.json" for t in TWINS[1:] for v in ("noise", "zero")})
DIAG = {"v1": f"{CMP}/analysis/twin_diag.json", "v2": f"{CMP}/analysis/twin_v2_diag.json",
        "v1f": f"{CMP}/analysis/twin_v1f_diag.json", "v1f_s2": f"{CMP}/analysis/twin_v1f_s2_diag.json"}
COMPARE = f"{CMP}/analysis/twin_compare.json"
DEV_RESTRICTED = f"{CMP}/scores/posthoc_restricted_noise_all.json"
SIM_DATASET = f"{CMP}/sim/dataset.json"
AUDIT_TABLES = f"{CMP}/verify/sim_audit/audit_tables.json"
PIXEL_PROBE = f"{CMP}/verify/sim_audit/pixel_probe.json"
SIM_MATRIX = f"{CMP}/preds_sim/matrix.json"
SIM_RENDER = "scripts/cmp728/sim_render.py"
LABELS = f"{CMP}/labels/user_kat1/user_labels_pass1.json"
LABELS_PASS2 = f"{CMP}/labels/user_kat1/user_labels_pass2.json"      # existence only
PROTOCOL = f"{CMP}/protocol.md"

OUT_JSON = f"{CMP}/analysis/failure_taxonomy.json"
OUT_MD = f"{CMP}/package/tables/failure_taxonomy.md"
OUT_TEX = f"{CMP}/package/tables/failure_taxonomy.tex"

FLOORS = ("Kat_1", "Kat_2")
FLOOR_CODE = {"Kat_1": "1d", "Kat_2": "2d"}
HEADS = ("plain", "appearance", "clutter")
VLM = "vlm_qwen25vl7b"
CONST = "constant_concrete"
MODEL_NAME = {"plain": "plain", "appearance": "appearance", "clutter": "clutter", VLM: "VLM", CONST: "constant"}
CLASSES = ("starter_bars", "formwork", "concrete")
GATE_DB = 20                     # the twin gate, protocol D13 (quoted below); also the 'pass_20db' key names
STAGES = [
    ("robot", "Robot and navigation"),
    ("perception", "Perception on Kat_1"),
    ("twin", "Gaussian-splatting twins"),
    ("simulator", "Simulator"),
    ("evaluation", "Evaluation design"),
]
STAGE_LOWER = {"robot": "robot and navigation", "perception": "perception on Kat_1",
               "twin": "Gaussian-splatting twins", "simulator": "simulator", "evaluation": "evaluation design"}
MINUS = "\u2212"
DASH = "\u2013"


# ---- reading with provenance -------------------------------------------------------------------------------------
class Sources:
    def __init__(self) -> None:
        self._json: dict[str, object] = {}
        self.inputs: dict[str, str] = {}

    def _read(self, rel: str) -> bytes:
        data = (ROOT / rel).read_bytes()
        self.inputs[rel] = hashlib.sha256(data).hexdigest()
        return data

    def json(self, rel: str):
        if rel not in self._json:
            self._json[rel] = json.loads(self._read(rel).decode("utf-8"))
        return self._json[rel]

    def text(self, rel: str) -> str:
        return self._read(rel).decode("utf-8")

    def get(self, rel: str, keys):
        obj = self.json(rel)
        for k in keys:
            obj = obj[k]
        return obj


SRC = Sources()


def pointer(keys) -> str:
    return "".join("/" + str(k).replace("~", "~0").replace("/", "~1") for k in keys)


class TextFile:
    """A text file (protocol.md or a script) searched for exact one-line quotes."""

    def __init__(self, rel: str, section_prefix: str | None = None) -> None:
        self.rel = rel
        self.lines = SRC.text(rel).splitlines()
        self.section = []
        cur = None
        for ln in self.lines:
            if section_prefix and ln.startswith(section_prefix):
                cur = ln[len("## "):].split(" (written")[0]
            self.section.append(cur)

    def find(self, quote: str) -> tuple[int, str | None, int]:
        hits = [i for i, ln in enumerate(self.lines) if quote in ln]
        if not hits:
            raise SystemExit(f"{self.rel}: quote not found: {quote!r}")
        return hits[0] + 1, self.section[hits[0]], len(hits)


class Row:
    def __init__(self, rid: str, stage: str, failure: str) -> None:
        self.rid = rid
        self.d: dict = {"id": rid, "stage": stage, "failure_type": failure, "values": []}

    def put(self, name, value, path, key, *, derivation=None, denominator=None, unit=None):
        src = {"path": path, "key": key}
        if derivation:
            src["derivation"] = derivation
        rec = {"name": name, "value": value}
        if denominator is not None:
            rec["denominator"] = denominator
        if unit:
            rec["unit"] = unit
        rec["source"] = src
        self.d["values"].append(rec)
        return value

    def take(self, name, path, keys, **kw):
        return self.put(name, SRC.get(path, keys), path, pointer(keys), **kw)

    def quote(self, name, textfile: TextFile, quote: str, value=None):
        line, section, n = textfile.find(quote)
        src = {"path": textfile.rel, "line": line, "quote": quote, "occurrences": n}
        if section:
            src["section"] = section
        self.d["values"].append({"name": name, "value": value, "source": src})
        return value

    def text(self, *, definition, measured, models, evidence, consequence, mitigation,
             definition_short=None, measured_short=None, models_short=None, consequence_short=None,
             mitigation_short=None, evidence_short=None):
        self.d.update({
            "definition": definition, "measured": measured, "models_affected": models, "evidence": evidence,
            "consequence": consequence, "mitigation": mitigation,
            "short": {"definition": definition_short or definition, "measured": measured_short or measured,
                      "models_affected": models_short or models, "consequence": consequence_short or consequence,
                      "mitigation": mitigation_short or mitigation, "evidence": evidence_short},
        })
        return self


CHECKS: list[dict] = []
DISCREPANCIES: list[dict] = []


def check(name: str, ok: bool, detail: str) -> None:
    CHECKS.append({"check": name, "ok": bool(ok), "detail": detail})
    if not ok:
        raise SystemExit(f"cross-check failed: {name}: {detail}")


# ---- number formatting -------------------------------------------------------------------------------------------
def f(x, d=3) -> str:
    return f"{x:.{d}f}".replace("-", MINUS)


def fs(x, d=3) -> str:
    return f"{x:+.{d}f}".replace("-", MINUS)


def pc(x, d=1) -> str:
    return f"{100 * x:.{d}f}%"


def n(x) -> str:
    return f"{int(x):,}"


def span(lo, hi, fmt) -> str:
    a, b = fmt(lo), fmt(hi)
    return a if a == b else f"{a}{DASH}{b}"


def pc_span(lo, hi, d=1) -> str:
    a, b = f"{100 * lo:.{d}f}", f"{100 * hi:.{d}f}"
    return f"{a}%" if a == b else f"{a}{DASH}{b}%"


def signed_span(lo, hi, d=3) -> str:
    a, b = fs(lo, d), fs(hi, d)
    return a if a == b else f"{a} to {b}"


def rel_display(path: str) -> str:
    return path[len(CMP) + 1:] if path.startswith(CMP + "/") else path


# ---- 1. robot and navigation -------------------------------------------------------------------------------------
def robot_rows() -> list[Row]:
    T = SRC.json(TOURS)
    rows = []

    # 1a. targets not captured: unreachable, timeout, not accepted; coverage
    r = Row("robot_not_captured", "robot", "Target not captured")
    band = r.take("candidate distance band (m)", TOURS, ["params", "dist_band_m"])
    acc_pos = r.take("acceptance position (m)", TOURS, ["params", "accept_pos_m"])
    acc_head = r.take("acceptance heading (deg)", TOURS, ["params", "accept_head_deg"])
    nap = r.take("not_accepted possible with these parameters", TOURS, ["acceptance_bound", "not_accepted_possible"])
    bpos = r.take("worst reached-to-best-candidate distance (m)", TOURS, ["acceptance_bound", "max_pos_to_best_m"])
    bhead = r.take("worst reached-to-best-candidate heading (deg)", TOURS,
                   ["acceptance_bound", "max_head_to_best_deg"])
    tours, n_targets, cov, status_tot = [], set(), [], {}
    goals = robot_unreach = robot_timeout = 0
    unreach_reason, unreach_elem = set(), set()
    t_limit = None
    for fl in FLOORS:
        for tn in sorted(T["floors"][fl]["tours"]):
            base = ["floors", fl, "tours", tn]
            sc = r.take(f"{fl} {tn} status counts", TOURS, base + ["totals", "status_counts"])
            nt = r.take(f"{fl} {tn} targets", TOURS, base + ["totals", "n_columns"])
            goals += r.take(f"{fl} {tn} goals sent to the robot", TOURS, base + ["totals", "n_goals_sent"])
            robot_unreach += r.take(f"{fl} {tn} goals the planner found unreachable", TOURS,
                                    base + ["totals", "robot_unreachable"])
            robot_timeout += r.take(f"{fl} {tn} goals timed out", TOURS, base + ["totals", "robot_timeout"])
            cov.append(r.take(f"{fl} {tn} coverage (accepted / targets)", TOURS,
                              base + ["coverage", "accepted_over_targets"]))
            tl = r.take(f"{fl} {tn} time limit per leg", TOURS, base + ["robot_params", "t_limit"])
            t_limit = tl if t_limit in (None, tl) else "varies"
            for k, v in sc.items():
                status_tot[k] = status_tot.get(k, 0) + v
            n_targets.add(nt)
            for key, c in T["floors"][fl]["tours"][tn]["columns"].items():
                if c["status"] == "unreachable":
                    r.put(f"{fl} {tn} unreachable target: reason", c["reason"], TOURS,
                          pointer(base + ["columns", key, "reason"]))
                    unreach_reason.add(c["reason"])
                    unreach_elem.add(key.split("_", 1)[1])
            tours.append((fl, tn, sc))
    check("one target count per tour", len(n_targets) == 1, f"targets per tour {sorted(n_targets)}")
    n_t = n_targets.pop()
    tours_per_floor = {len(T["floors"][fl]["tours"]) for fl in FLOORS}
    check("same number of tours on each floor", len(tours_per_floor) == 1, str(tours_per_floor))
    tpf = tours_per_floor.pop()
    t_limit_txt = t_limit.replace(" * ", " ").replace(" / ", "/")
    per_tour_unreach = {t[2]["unreachable"] for t in tours}
    check("same unreachable count in every tour", len(per_tour_unreach) == 1, str(per_tour_unreach))
    n_unreach = per_tour_unreach.pop()
    items = SRC.json(TOURS_SCORE)["items"]
    ts_counts: dict[str, int] = {}
    for it in items:
        ts_counts[it["status"]] = ts_counts.get(it["status"], 0) + 1
    r.put("status counts over all items", ts_counts, TOURS_SCORE, "/items/*/status",
          derivation="count of items by status")
    check("tours_score.json reproduces the status counts of tours.json",
          all(ts_counts.get(k, 0) == v for k, v in status_tot.items()), f"{ts_counts} vs {status_tot}")
    summ = r.take("summary status counts", TOURS, ["summary", "status_counts"])
    check("tours.json summary equals the per-tour sums", summ == status_tot, f"{summ} vs {status_tot}")
    captured = status_tot["captured"]
    n_tours = len(tours)
    cov_lo, cov_hi = min(cov), max(cov)
    r.put("coverage, minimum over tours", cov_lo, TOURS, "/floors/*/tours/*/coverage/accepted_over_targets",
          derivation="min over the 6 tours")
    reason = sorted(unreach_reason)
    check("one reason for every unreachable target", len(reason) == 1, str(reason))
    same = "always the same element" if len(unreach_elem) == 1 else f"{len(unreach_elem)} elements"
    lo, hi = (f"{x:g}" for x in band)
    d = dict(lo=lo, hi=hi, nt=n_t, nu=n_unreach, ntour=n_tours, goals=goals, cap=captured, pos=f"{acc_pos:g}",
             head=f"{acc_head:g}", bpos=f"{bpos:g}", bhead=f"{bhead:g}", cov=f(cov_lo), ncap=n_t - n_unreach)
    check("acceptance cannot fail by design", nap is False, f"not_accepted_possible = {nap}")
    r.text(
        definition=(f"Per floor and tour, a target whose status is not 'captured': 'unreachable' (no recorded frame "
                    f"at {lo}{DASH}{hi} m, so it is never sent; a goal that cannot be planned; or a planner failure), "
                    f"'timeout' (goal not reached within {t_limit_txt} seconds, L the planned leg length) or 'not "
                    f"accepted' (no recorded view within {d['pos']} m and {d['head']}\u00b0 of the reached pose)."),
        definition_short=f"Unreachable, timeout, or no view within {d['pos']} m, {d['head']}\u00b0.",
        measured=(f"Unreachable: {d['nu']}/{d['nt']} targets in each of the {d['ntour']} tours ({tpf} per floor), "
                  f"{same}, reason '{reason[0]}'; the planner failed on {robot_unreach}/{goals} goals sent. "
                  f"Timeouts {robot_timeout}/{goals} goals. Not accepted {status_tot['not_accepted']}/{captured} "
                  f"captures; acceptance cannot fail with these parameters (reached pose at most {d['bpos']} m and "
                  f"{d['bhead']}\u00b0 from the best view). Coverage {d['ncap']}/{d['nt']} = {d['cov']} in every "
                  f"tour."),
        measured_short=(f"Coverage {d['ncap']}/{d['nt']} in each of {d['ntour']} tours (one target has no frame at "
                        f"{lo}{DASH}{hi} m); timeouts {robot_timeout}/{goals}; not accepted "
                        f"{status_tot['not_accepted']}/{captured} (by design)."),
        models="all models (they share the views)", models_short="all",
        evidence=[TOURS, TOURS_SCORE], evidence_short=["tours.json"],
        consequence=("One element is never tested on either floor: coverage is capped by the recorded walk, not by "
                     "the planner. Full acceptance is a property of the design, not a result of the robot, and no "
                     "recovery behaviour is exercised."),
        consequence_short="One element never tested; acceptance not exercised.",
        mitigation=("Record a view of that element on the next site walk; stress-test acceptance with larger "
                    "localisation noise or tighter thresholds."),
        mitigation_short="View it on the next walk; stress tests.",
    )
    rows.append(r)

    # 1b. kinematic limits, collisions, clearance
    r = Row("robot_kinematics", "robot", "Kinematic limit or collision")
    L = {k: r.take(f"limit {k}", ROBOT, ["limits", k]) for k in ("v_max", "omega_max", "a_max", "alpha_max", "dt",
                                                                 "radius")}
    viol = r.take("limit violations, all tours", ROBOT, ["all", "violations"])
    coll = r.take("collisions, all tours", ROBOT, ["all", "collisions"])
    clr = r.take("minimum clearance (m), all tours", ROBOT, ["all", "min_clearance_m"])
    path = r.take("driven path (m), all tours", ROBOT, ["all", "path_m"])
    dur = r.take("simulated time (s), all tours", ROBOT, ["all", "duration_s"])
    R = SRC.json(ROBOT)["tours"]
    steps = sum(r.take(f"{t} steps", ROBOT, ["tours", t, "steps"]) for t in sorted(R))
    argmin = min(R, key=lambda t: R[t]["min_clearance_m"])
    check("overall minimum clearance equals the minimum over tours",
          abs(min(R[t]["min_clearance_m"] for t in R) - clr) < 1e-12, argmin)
    per_tour_viol = sum(sum(R[t]["violations"].values()) for t in R)
    r.put("limit violations summed over tours and limits", per_tour_viol, ROBOT, "/tours/*/violations/*",
          derivation="sum")
    check("per-tour violations add up to the overall count", per_tour_viol == viol, f"{per_tour_viol} vs {viol}")
    fc, k = argmin.split("_tour")
    where = f"{dict((v, k2) for k2, v in FLOOR_CODE.items())[fc]}, tour {k}"
    margin_mm = round((clr - L["radius"]) * 1000)
    r.put("clearance margin over the footprint radius (mm)", margin_mm, ROBOT,
          "/all/min_clearance_m - /limits/radius", derivation="(min clearance - radius) x 1000, rounded")
    r.quote("map limitation", PROTO, "the robot plans in the as-planned BIM and does not know the as-built clutter")
    r.text(
        definition=(f"At any {L['dt']:g} s step: speed above {L['v_max']:g} m/s, turn rate above "
                    f"{L['omega_max']:g} rad/s, acceleration above {L['a_max']:g} m/s\u00b2 or angular acceleration "
                    f"above {L['alpha_max']:g} rad/s\u00b2; a collision is a distance below the {L['radius']:.2f} m "
                    f"footprint radius to a BIM obstacle."),
        definition_short=f"Limit exceeded; clearance < {L['radius']:.2f} m.",
        measured=(f"Limit violations {viol} and collisions {coll} over {n(steps)} logged steps in {len(R)} tours "
                  f"({n(round(path))} m, {n(round(dur))} s); minimum clearance {f(clr, 4)} m ({where}), "
                  f"{margin_mm} mm above the radius."),
        measured_short=(f"Violations {viol}, collisions {coll} over {n(steps)} steps in {len(R)} tours; minimum "
                        f"clearance {f(clr)} m."),
        models="all models", models_short="all",
        evidence=[ROBOT],
        consequence=(f"The motion obeys the kinematic model. Clearance is measured against the as-planned BIM only, "
                     f"so as-built clutter is not represented; the {margin_mm} mm margin is empirical, not a bound."),
        consequence_short="Obeys the model; as-built clutter is not in the map.",
        mitigation=("Add as-built obstacles (for example from the SfM point cloud) to the occupancy grid, re-check "
                    "clearance against them, and run random-obstacle stress tests."),
        mitigation_short="Add as-built obstacles to the map.",
    )
    rows.append(r)

    # 1c. offset between the reached pose and the recorded frame used as the test image
    r = Row("robot_image_pose_offset", "robot", "Image pose offset")
    pos, head, per_floor = [], [], {}
    for fl in FLOORS:
        pf = []
        for tn, tour in sorted(T["floors"][fl]["tours"].items()):
            for key, c in tour["columns"].items():
                if c["status"] == "captured":
                    pf.append(c["pos_diff_m"])
                    head.append(c["head_diff_deg"])
        per_floor[fl] = statistics.median(pf)
        pos += pf
    pat = "/floors/*/tours/*/columns/*/pos_diff_m"
    der = "over the captured columns of all six tours"
    med = r.put("position offset, median (m)", statistics.median(pos), TOURS, pat, derivation="median " + der,
                denominator=len(pos))
    mean = r.put("position offset, mean (m)", statistics.fmean(pos), TOURS, pat, derivation="mean " + der)
    mx = r.put("position offset, maximum (m)", max(pos), TOURS, pat, derivation="max " + der)
    for fl in FLOORS:
        r.put(f"position offset, median on {fl} (m)", per_floor[fl], TOURS, f"/floors/{fl}/tours/*/columns/*"
              "/pos_diff_m", derivation="median over the captured columns of the floor's three tours")
    hmed = r.put("heading offset, median (deg)", statistics.median(head), TOURS,
                 "/floors/*/tours/*/columns/*/head_diff_deg", derivation="median " + der)
    hmx = r.put("heading offset, maximum (deg)", max(head), TOURS, "/floors/*/tours/*/columns/*/head_diff_deg",
                derivation="max " + der)
    r.quote("protocol statement of the offset", PROTO, "median 0.17 m and 4.8 deg, at most")
    if f"{med:.2f}" != "0.17":
        DISCREPANCIES.append({
            "item": "median position offset between the reached pose and the test frame",
            "protocol": "Section 23 (line found in failure_taxonomy.json, robot_image_pose_offset): 'median 0.17 m'",
            "file": (f"{TOURS}: median {med:.4f} m over {len(pos)} captures (mean {mean:.4f} m; Kat_1 median "
                     f"{per_floor['Kat_1']:.4f} m, Kat_2 {per_floor['Kat_2']:.4f} m)"),
            "reading": "the file's median rounds to 0.16 m; 0.17 m matches the mean or the Kat_1 median",
            "used_here": "the file's values",
        })
    r.text(
        definition=("Distance between the pose the robot reached and the recorded walk frame used as its test image "
                    "(among the target's candidate views, the one minimising position offset + heading offset / 50)."),
        definition_short="Reached pose to the frame used as its image.",
        measured=(f"Position: median {f(med)} m (mean {f(mean)} m), maximum {f(mx)} m over {len(pos)} captures "
                  f"(median Kat_1 {f(per_floor['Kat_1'])} m, Kat_2 {f(per_floor['Kat_2'])} m). Heading: median "
                  f"{f(hmed, 1)}\u00b0, maximum {f(hmx, 1)}\u00b0."),
        measured_short=(f"Median {f(med)} m, max {f(mx)} m; heading median {f(hmed, 1)}\u00b0, max "
                        f"{f(hmx, 1)}\u00b0 ({len(pos)} captures)."),
        models="all models", models_short="all",
        evidence=[TOURS],
        consequence=("The image is the nearest recorded frame, not one taken at the reached pose; the offline test "
                     "approximates what the robot would see."),
        consequence_short="Image is the nearest walk frame, not the robot's view.",
        mitigation=("Render the exact reached pose with a twin that passes the PSNR gate, or record denser walks; "
                    "report the offset next to every result."),
        mitigation_short="Render reached poses with a gated twin.",
    )
    rows.append(r)
    return rows


# ---- 2. perception on Kat_1 --------------------------------------------------------------------------------------
def counts(r: Row, setname: str, model: str) -> dict:
    base = ["sets", setname, "models", model]
    seeds = r.take(f"{setname} {model} seeds", SUMMARY, base + ["seeds"])
    per = r.take(f"{setname} {model} crops per seed", SUMMARY, base + ["n_scored_crops_per_seed"])
    tot = r.take(f"{setname} {model} predicted classes summed over seeds", SUMMARY,
                 base + ["predicted_counts_summed_over_seeds"])
    ps = r.take(f"{setname} {model} predicted classes per seed", SUMMARY, base + ["predicted_counts_per_seed"])
    denom = per * len(seeds)
    check(f"{setname} {model}: predicted counts add up", sum(tot.values()) == denom, f"{tot} vs {denom}")
    return {"seeds": seeds, "per": per, "n": denom, "tot": tot,
            "ps": [ps[str(s)] for s in seeds]}


def perception_rows() -> list[Row]:
    rows = []
    # 2a. phase-infeasible answers
    r = Row("perception_phase_infeasible", "perception", "Phase-infeasible state")
    C = {(v, m): counts(r, f"registered_{v}", m) for v in ("noise", "zero") for m in HEADS + (VLM, CONST)}
    sb = {k: c["tot"]["starter_bars"] for k, c in C.items()}
    head_err = sum(C[("noise", m)]["n"] - C[("noise", m)]["tot"]["concrete"] for m in HEADS)
    head_sb = sum(sb[("noise", m)] for m in HEADS)
    r.put("heads' wrong answers (noise)", head_err, SUMMARY,
          "/sets/registered_noise/models/{plain,appearance,clutter}/predicted_counts_summed_over_seeds",
          derivation="sum over the heads of (answers - concrete answers)")
    r.put("heads' starter-bars answers (noise)", head_sb, SUMMARY,
          "/sets/registered_noise/models/{plain,appearance,clutter}/predicted_counts_summed_over_seeds/starter_bars",
          derivation="sum over the heads")
    h1 = r.take("plain's H1 gap (noise)", FINAL["noise"], ["hypotheses", "H1", "gap"])
    ca = r.take("clutter - appearance macro-F1 (noise)", FINAL["noise"], ["differences", "clutter-appearance", "value"])
    r.quote("starter bars declared not visible on the test floors", PROTO,
            "concrete, so starter bars are tested in simulation only")
    r.quote("protocol's count", PROTO, "Of the heads' 472 wrong crop answers (noise), 468 are starter_bars.")
    check("468 of 472 as in the protocol", (head_sb, head_err) == (468, 472), f"{head_sb} of {head_err}")

    def seeds_of(v, m, cls):
        return ", ".join(str(p[cls]) for p in C[(v, m)]["ps"])

    nh = C[("noise", "plain")]["n"]
    nv = C[("noise", VLM)]["n"]
    per_seed = C[("noise", "plain")]["per"]
    n_seeds = len(C[("noise", "plain")]["seeds"])
    check("every head has the same answers per seed and seeds",
          all((C[("noise", m)]["per"], len(C[("noise", m)]["seeds"])) == (per_seed, n_seeds) for m in HEADS), "")
    order = sorted(HEADS, key=lambda m: -sb[("noise", m)])
    full = "; ".join(f"{m} {sb[('noise', m)]}/{C[('noise', m)]['n']} (per seed {seeds_of('noise', m, 'starter_bars')}"
                     f" of {C[('noise', m)]['per']})" for m in order)
    short = ", ".join(f"{m} {sb[('noise', m)]}/{nh} (" + "/".join(str(p["starter_bars"]) for p in C[("noise", m)]["ps"])
                      + ")" for m in order)
    zero = ", ".join(f"{m} {sb[('zero', m)]}" for m in order)
    spread = {m: [p["starter_bars"] for p in C[("noise", m)]["ps"]] for m in HEADS}
    widest = max(HEADS, key=lambda m: max(spread[m]) - min(spread[m]))
    r.text(
        definition=("A 'starter bars' answer on a column the user labelled concrete; starter bars were declared not "
                    "visible on this floor before any prediction existed."),
        definition_short="'Starter bars' on a column labelled concrete.",
        measured=(f"Of {nh} answers per head ({per_seed} crops × {n_seeds} seeds): {full}; VLM "
                  f"{sb[('noise', VLM)]}/{nv}, constant "
                  f"{sb[('noise', CONST)]}/{C[('noise', CONST)]['n']}. {head_sb} of the heads' {head_err} wrong "
                  f"answers are starter bars. Zero-noise crops: {zero}."),
        measured_short=f"{short}, VLM {sb[('noise', VLM)]}/{nv}: {head_sb} of the heads' {head_err} errors.",
        models="the three simulator-trained heads (not the VLM or the constant)", models_short="heads",
        evidence=[SUMMARY, FINAL["noise"]], evidence_short=["final_kat1_summary.json"],
        consequence=(f"The dominant error: it makes up nearly all of plain's H1 gap ({f(h1)}) and of the clutter "
                     f"{MINUS} appearance difference ({f(ca)}); the seed spread is large ({widest} "
                     f"{min(spread[widest])}{DASH}{max(spread[widest])} per seed)."),
        consequence_short=f"Nearly all of plain's gap ({f(h1)}); seed spread large.",
        mitigation=("Use the floor's possible states from the BIM schedule at decision time (the registered "
                    "secondary analysis); test the context-shortcut hypothesis with the registered context-masking "
                    "experiment."),
        mitigation_short="Phase prior; context-masking test.",
    )
    rows.append(r)

    # 2b. wrong feasible state
    r = Row("perception_wrong_feasible", "perception", "Wrong feasible state")
    C2 = {(v, m): counts(r, f"registered_{v}", m) for v in ("noise", "zero") for m in HEADS + (VLM,)}
    fw = {k: c["tot"]["formwork"] for k, c in C2.items()}

    def fw_seeds(v, m):
        return ", ".join(str(p["formwork"]) for p in C2[(v, m)]["ps"])

    zero_nonzero = [m for m in HEADS + (VLM,) if fw[("zero", m)]]
    zero_txt = ", ".join(f"{MODEL_NAME[m]} {fw[('zero', m)]}/{C2[('zero', m)]['n']}"
                         + (f" ({fw_seeds('zero', m)})" if len(C2[('zero', m)]['seeds']) > 1 else "")
                         for m in zero_nonzero)
    zero_short = ", ".join(f"{MODEL_NAME[m]} {fw[('zero', m)]}" for m in zero_nonzero)
    zeros = [m for m in HEADS if fw[("noise", m)] == 0]
    r.text(
        definition="A 'formwork' answer on a column the user labelled concrete.",
        definition_short="'Formwork' on a column labelled concrete.",
        measured=(f"plain {fw[('noise', 'plain')]}/{C2[('noise', 'plain')]['n']} (per seed "
                  f"{fw_seeds('noise', 'plain')}), appearance {fw[('noise', 'appearance')]}/"
                  f"{C2[('noise', 'appearance')]['n']}, clutter {fw[('noise', 'clutter')]}/"
                  f"{C2[('noise', 'clutter')]['n']}, VLM {fw[('noise', VLM)]}/{C2[('noise', VLM)]['n']}. "
                  f"Zero-noise crops: {zero_txt}."),
        measured_short=(f"plain {fw[('noise', 'plain')]}/{C2[('noise', 'plain')]['n']} "
                        f"({fw_seeds('noise', 'plain').replace(', ', '/')}); {', '.join(zeros)} "
                        f"0/{C2[('noise', 'clutter')]['n']}; VLM {fw[('noise', VLM)]}/{C2[('noise', VLM)]['n']} "
                        f"[zero: {zero_short}]."),
        models="plain and the VLM", models_short="plain, VLM",
        evidence=[SUMMARY],
        consequence=("Rare on this floor; with no formwork column, neither formwork recall nor confusions on "
                     "formwork columns can be measured."),
        consequence_short="Rare; formwork recall not measurable.",
        mitigation="A test floor or site visit whose labels include formwork columns.",
        mitigation_short="Test where labels include formwork.",
    )
    rows.append(r)

    # 2c. invalid or missing answers
    r = Row("perception_invalid_missing", "perception", "Invalid or missing answer")
    tot_bad, n_runs, per_run, n_head_runs = 0, set(), set(), set()
    for v in ("noise", "zero"):
        runs = SRC.get(FINAL[v], ["runs"])
        n_runs.add(len(runs))
        n_head_runs.add(sum(SRC.get(FINAL[v], ["runs", k, "model"]) in HEADS for k in runs))
        for run in sorted(runs):
            for k in ("n_missing", "n_invalid"):
                tot_bad += r.take(f"{v} {run} {k}", FINAL[v], ["runs", run, k])
            per_run.add(r.take(f"{v} {run} scored crops", FINAL[v], ["runs", run, "n_scored_crops"]))
    check("same number of runs in both variants", len(n_runs) == 1 and len(n_head_runs) == 1, f"{n_runs} {n_head_runs}")
    check("same scored crops in every run", len(per_run) == 1, str(per_run))
    nr, pr, nhr = n_runs.pop(), per_run.pop(), n_head_runs.pop()
    r.text(
        definition="A scored crop with no prediction, or with an answer outside the three classes (scored as wrong).",
        definition_short="No answer, or one outside the classes.",
        measured=(f"{tot_bad} in total: 0/{pr} in each of the {nr} runs ({nhr} head runs, the VLM, the constant), in "
                  f"both variants."),
        measured_short=f"0/{pr} in each of the {nr} runs, both variants.",
        models="none", models_short="none",
        evidence=[FINAL["noise"], FINAL["zero"]], evidence_short=["final_kat1_*.json"],
        consequence="None observed; the scorer's rule that an abstention counts as a 'no state' vote is not exercised.",
        consequence_short="None; abstention rule not exercised.",
        mitigation="Keep reporting the count with every result.",
        mitigation_short="Keep reporting the count.",
    )
    check("no invalid or missing answer", tot_bad == 0, str(tot_bad))
    rows.append(r)

    # 2d. what the restricted decision leaves
    r = Row("perception_restricted_residual", "perception", "Residual after restriction")
    CR = {(v, m): counts(r, f"restricted_{v}", m) for v in ("noise", "zero") for m in HEADS + (VLM,)}
    left = {k: c["n"] - c["tot"]["concrete"] for k, c in CR.items()}
    sbr = {k: c["tot"]["starter_bars"] for k, c in CR.items()}
    check("no starter-bars answer after the restriction", sum(sbr.values()) == 0, str(sbr))
    h1_reg = r.take("plain's H1 gap, registered analysis (noise)", FINAL["noise"], ["hypotheses", "H1", "gap"])
    h1r = {v: r.take(f"plain's H1 gap, restricted ({v})", RESTRICTED[v], ["hypotheses", "H1", "gap"])
           for v in ("noise", "zero")}
    dev = SRC.json(DEV_RESTRICTED)
    check("the development file is development-only and pooled over both floors",
          dev.get("development_only") is True and dev["settings"]["floors"] == list(FLOORS),
          f"{dev.get('development_only')} {dev['settings']['floors']}")
    dev_gap = r.take("plain's H1 gap, restricted, development (both floors pooled, agent labels)", DEV_RESTRICTED,
                     ["hypotheses", "H1", "gap"])
    r.quote("origin of the rule", PROTO, "The rule was designed after the development results showed the heads'")
    r.quote("development reading", PROTO, "the same restriction left plain's gap at 0.355")
    pseeds = ", ".join(str(p["formwork"]) for p in CR[("noise", "plain")]["ps"])
    zseeds = ", ".join(str(p["formwork"]) for p in CR[("zero", "plain")]["ps"])
    none_left = [m for m in HEADS if left[("noise", m)] == 0]
    r.text(
        definition=("A non-concrete answer left when the decision is restricted to the two states possible on this "
                    "floor, formwork and concrete (registered secondary analysis, designed after the development "
                    "results)."),
        definition_short="Non-concrete answer, two-state decision.",
        measured=(f"plain {left[('noise', 'plain')]}/{CR[('noise', 'plain')]['n']}, all formwork (per seed {pseeds});"
                  f" {' and '.join(none_left)} 0/{CR[('noise', 'clutter')]['n']}; VLM {left[('noise', VLM)]}/"
                  f"{CR[('noise', VLM)]['n']} (unchanged). Zero-noise crops: plain {left[('zero', 'plain')]}/"
                  f"{CR[('zero', 'plain')]['n']} ({zseeds}). Plain's H1 gap: {f(h1_reg)} in the registered analysis, "
                  f"{f(h1r['noise'])} in this secondary reading."),
        measured_short=(f"plain {left[('noise', 'plain')]}/{CR[('noise', 'plain')]['n']}, all formwork "
                        f"({pseeds.replace(', ', '/')}); {', '.join(none_left)} 0/{CR[('noise', 'clutter')]['n']}; VLM "
                        f"{left[('noise', VLM)]}/{CR[('noise', VLM)]['n']} [zero: plain {left[('zero', 'plain')]}]; "
                        f"plain's gap {f(h1_reg)} \u2192 {f(h1r['noise'])}."),
        models="plain and the VLM", models_short="plain, VLM",
        evidence=[SUMMARY, RESTRICTED["noise"], RESTRICTED["zero"], DEV_RESTRICTED],
        evidence_short=["final_kat1_summary.json", "posthoc_restricted_*"],
        consequence=(f"On this one-class floor the restriction removes every starter-bars answer, but it cannot show "
                     f"whether the phase prior suffices when formwork is present: in development (both floors "
                     f"pooled, agent labels) plain's gap stays {f(dev_gap)} under the same restriction."),
        consequence_short=f"Untested with formwork; development (pooled): gap {f(dev_gap)}.",
        mitigation=("Evaluate the restricted decision on a floor whose labels include formwork; keep it a secondary, "
                    "data-informed analysis."),
        mitigation_short="Re-test with formwork labels; keep secondary.",
    )
    rows.append(r)
    return rows


# ---- 3. twins ----------------------------------------------------------------------------------------------------
def twin_rows() -> list[Row]:
    rows = []
    # 3a. frames failing the PSNR gate
    r = Row("twin_gate_failures", "twin", "Frame below the PSNR gate")
    r.quote("gate", PROTO, f"- Gate: PSNR >= {GATE_DB} dB on held-out frames.")
    fails, shares, n_frames = {}, {}, {}
    for t in TWINS:
        for fl in FLOORS:
            fc = FLOOR_CODE[fl]
            nf = r.take(f"{t} {fl} test frames", DIAG[t], ["floors", fc, "n_test_frames"])
            sh = r.take(f"{t} {fl} share of test frames >= {GATE_DB} dB", DIAG[t],
                        ["floors", fc, f"test_share_pass_{GATE_DB}db"])
            npass = round(sh * nf)
            check(f"{t} {fl}: share x frames is an integer", abs(sh * nf - npass) < 1e-6, f"{sh} x {nf}")
            fails[(t, fl)] = r.put(f"{t} {fl} frames below {GATE_DB} dB", nf - npass, DIAG[t],
                                   pointer(["floors", fc, "n_test_frames"]) + " - round("
                                   + pointer(["floors", fc, f"test_share_pass_{GATE_DB}db"]) + " x n)",
                                   derivation="frames minus passing frames", denominator=nf)
            shares[(t, fl)] = sh
            n_frames[fl] = nf
    rest = TWINS[1:]

    def fl_txt(fl, short=False):
        orig = fails[("v1", fl)]
        others = [fails[(t, fl)] for t in rest]
        nf = n_frames[fl]
        if min(others) <= orig <= max(others):
            return f"{fl} {span(min(others), max(others), str)}/{nf} (all four twins)"
        return (f"{fl} {orig}/{nf} (original twin), {span(min(others), max(others), str)}/{nf} "
                f"({'others' if short else 'the three rebuilt twins'})")

    lo1, hi1 = min(shares[(t, 'Kat_1')] for t in TWINS), max(shares[(t, 'Kat_1')] for t in TWINS)
    lo2, hi2 = min(shares[(t, 'Kat_2')] for t in TWINS), max(shares[(t, 'Kat_2')] for t in TWINS)
    r.text(
        definition=(f"A robot-selected held-out test frame whose twin render has a full-frame PSNR below {GATE_DB} dB;"
                    f" no twin crop is made for it."),
        definition_short=f"Test frame whose twin render is below {GATE_DB} dB.",
        measured=f"Frames below {GATE_DB} dB: {fl_txt('Kat_1')}; {fl_txt('Kat_2')}.",
        measured_short=f"{fl_txt('Kat_1', True)}; {fl_txt('Kat_2', True)}.".replace(" twins)", ")"),
        models="every model's twin-fidelity value", models_short="all (twin)",
        evidence=[DIAG[t] for t in TWINS],
        consequence=(f"Twin-based evaluation covers {pc_span(lo1, hi1, 0)} of the Kat_1 test frames and "
                     f"{pc_span(lo2, hi2, 0)} of the Kat_2 ones."),
        consequence_short=f"Twins cover {pc_span(lo1, hi1, 0)} of Kat_1, {pc_span(lo2, hi2, 0)} of Kat_2 frames.",
        mitigation=("Capture more frames around the inspection viewpoints; train longer or with a stronger "
                    "Gaussian-splatting trainer; report the gate share with every twin number."),
        mitigation_short="Denser capture near viewpoints.",
    )
    rows.append(r)

    # 3b. interpolation-to-robot-viewpoint drop at matched resolution
    r = Row("twin_viewpoint_extrapolation", "twin", "Viewpoint extrapolation")
    drop, near = {}, {}
    for t in TWINS:
        for fl in FLOORS:
            fc = FLOOR_CODE[fl]
            ev = r.take(f"{t} {fl} eval-split median PSNR (dB)", DIAG[t], ["floors", fc, "eval_split_psnr_db", "median"])
            te = r.take(f"{t} {fl} test-view median PSNR at 1280x720 (dB)", DIAG[t],
                        ["floors", fc, "test_view_psnr_db_at_eval_size_1280x720", "median"])
            drop[(t, fl)] = r.put(f"{t} {fl} drop (dB)", ev - te, DIAG[t],
                                  pointer(["floors", fc, "eval_split_psnr_db", "median"]) + " - "
                                  + pointer(["floors", fc, "test_view_psnr_db_at_eval_size_1280x720", "median"]),
                                  derivation="difference", unit="dB")
    for fl in FLOORS:
        fc = FLOOR_CODE[fl]
        for kind in ("eval", "test"):
            near[(fl, kind, "dist")] = r.take(f"v1 {fl} {kind} views: nearest training camera, median (SfM units)",
                                              DIAG["v1"], ["floors", fc, f"{kind}_nearest_train_dist_sfm", "median"])
            near[(fl, kind, "dt")] = r.take(f"v1 {fl} {kind} views: nearest training frame in time, median (s)",
                                            DIAG["v1"], ["floors", fc, f"{kind}_nearest_train_dt_s", "median"])
    r.quote("protocol range", PROTO, "matched-resolution extrapolation range of 5.5-6.2 dB")
    lo, hi = min(drop.values()), max(drop.values())
    check("matched-resolution range rounds to the protocol's 5.5-6.2 dB",
          (f"{lo:.1f}", f"{hi:.1f}") == ("5.5", "6.2"), f"{lo:.3f}-{hi:.3f}")
    r.text(
        definition=("Median PSNR on the trainer's own evaluation split (interpolation views) minus the median PSNR at "
                    "the robot's held-out test views, both rendered at 1280\u00d7720."),
        definition_short="PSNR drop, interpolation to robot views.",
        measured=(f"Original twin: {f(drop[('v1', 'Kat_1')], 2)} dB (Kat_1), {f(drop[('v1', 'Kat_2')], 2)} dB "
                  f"(Kat_2); {span(lo, hi, lambda x: f(x, 2))} dB over the four twins and two floors. The test views "
                  f"lie farther from the nearest training camera (median {f(near[('Kat_1', 'test', 'dist')])} vs "
                  f"{f(near[('Kat_1', 'eval', 'dist')])} SfM units on Kat_1, {f(near[('Kat_2', 'test', 'dist')])} vs "
                  f"{f(near[('Kat_2', 'eval', 'dist')])} on Kat_2) and in time ({f(near[('Kat_1', 'test', 'dt')], 2)}"
                  f" vs {f(near[('Kat_1', 'eval', 'dt')], 2)} s; {f(near[('Kat_2', 'test', 'dt')], 2)} vs "
                  f"{f(near[('Kat_2', 'eval', 'dt')], 2)} s)."),
        measured_short=(f"{f(drop[('v1', 'Kat_1')], 2)} / {f(drop[('v1', 'Kat_2')], 2)} dB (original twin, Kat_1 / "
                        f"Kat_2); {span(lo, hi, lambda x: f(x, 2))} dB over the four twins."),
        models="every model's twin-fidelity value", models_short="all (twin)",
        evidence=[DIAG[t] for t in TWINS],
        consequence="The trainer's interpolation PSNR overstates twin quality at the robot's viewpoints.",
        consequence_short="Interpolation PSNR overstates twin quality.",
        mitigation="Judge twins only at held-out robot viewpoints; add training views around them.",
        mitigation_short="Judge twins at held-out robot views.",
    )
    rows.append(r)

    # 3c. real viewpoints without a twin crop (Kat_1)
    r = Row("twin_missing_viewpoints", "twin", "Viewpoint without a twin crop")
    miss, nreal = {}, set()
    for t in TWINS:
        for v in ("noise", "zero"):
            p = TWIN_SCORE[(t, v)]
            nr = r.take(f"{t} {v} real viewpoints", p, ["secondary", "twin_fidelity", "viewpoints",
                                                        "n_real_viewpoints"])
            ns = r.take(f"{t} {v} shared viewpoints", p, ["secondary", "twin_fidelity", "viewpoints",
                                                          "n_shared_viewpoints"])
            miss[(t, v)] = nr - ns
            nreal.add(nr)
    check("same real viewpoints in every twin file", len(nreal) == 1, str(nreal))
    check("same counts in both variants", all(miss[(t, "noise")] == miss[(t, "zero")] for t in TWINS), str(miss))
    nrv = nreal.pop()
    others = [miss[(t, "noise")] for t in TWINS[1:]]
    r.text(
        definition="A Kat_1 real test crop (floor, tour, column) with no gated twin crop, so it drops out of twin fidelity.",
        definition_short="Kat_1 real crop with no gated twin crop.",
        measured=(f"{miss[('v1', 'noise')]}/{nrv} (original twin); {span(min(others), max(others), str)}/{nrv} (the "
                  f"three rebuilt twins); the same in both variants."),
        measured_short=(f"{miss[('v1', 'noise')]}/{nrv} (original twin); {span(min(others), max(others), str)}/{nrv} "
                        f"(others)."),
        models="every model's twin-fidelity value", models_short="all (twin)",
        evidence=[TWIN_SCORE[(t, "noise")] for t in TWINS],
        consequence=(f"Twin fidelity rests on a non-random subset of viewpoints ({nrv - miss[('v1', 'noise')]} for the "
                     f"original twin), the better-reconstructed ones."),
        consequence_short="Fidelity on a non-random, better-built subset.",
        mitigation="Report the viewpoint count next to every fidelity value.",
        mitigation_short="Report counts with fidelity.",
    )
    rows.append(r)

    # 3d. sign of the twin bias per model
    r = Row("twin_bias_sign", "twin", "Twin bias")
    val = {}
    for t in TWINS:
        for v in ("noise", "zero"):
            for m in HEADS + (VLM,):
                val[(t, v, m)] = r.take(f"{t} {v} {m} real - twin macro-F1", TWIN_SCORE[(t, v)],
                                        ["secondary", "twin_fidelity", "real_minus_twin", m, "value"])

    def sign(x):
        return "neg" if x < 0 else ("pos" if x > 0 else "zero")

    def desc(v, m):
        xs = [val[(t, v, m)] for t in TWINS]
        s = {sign(x) for x in xs}
        return xs, (s.pop() if len(s) == 1 else "mixed")

    parts, sparts, zero_same = [], [], []
    for m in ("plain", "clutter", VLM, "appearance"):
        xs, s = desc("noise", m)
        rng_txt = signed_span(min(xs), max(xs))
        lab = {"neg": "negative in 4/4 twins", "pos": "positive in 4/4 twins", "mixed": "mixed sign",
               "zero": "zero"}[s]
        parts.append(f"{MODEL_NAME[m]} {rng_txt} ({lab})")
        sparts.append(f"{MODEL_NAME[m]} {rng_txt}" + {"neg": " (4/4 < 0)", "pos": " (4/4 > 0)", "mixed": "",
                                                       "zero": ""}[s])
        zxs, zs = desc("zero", m)
        if s in ("neg", "pos") and zs == s:
            zero_same.append("the VLM" if m == VLM else MODEL_NAME[m])
        r.put(f"noise {m}: sign over the four twins", s, TWIN_SCORE[("v1", "noise")],
              f"/secondary/twin_fidelity/real_minus_twin/{m}/value in the four twin score files",
              derivation="sign of each value")
    r.text(
        definition="Sign of real minus twin macro-F1 on the shared Kat_1 viewpoints, per model (negative: the twin crop scores higher).",
        definition_short=f"Sign of real {MINUS} twin macro-F1, shared Kat_1 views.",
        measured=(f"Localiser-noise crops, four twins: {'; '.join(parts)}. The zero-noise crops give the same sign "
                  f"for {', '.join(zero_same[:-1]) + ' and ' + zero_same[-1] if len(zero_same) > 1 else zero_same[0]}."),
        measured_short="; ".join(sparts) + ".",
        models="the heads and the VLM", models_short="heads, VLM",
        evidence=[TWIN_SCORE[(t, v)] for t in TWINS for v in ("noise", "zero")],
        consequence=("The twin makes the simulator-trained heads look better and the VLM worse, so it cannot stand in "
                     "for the real test or rank the models."),
        consequence_short="Flatters the heads, penalises the VLM.",
        mitigation="Use twins for per-model fidelity only; never rank models on twin crops.",
        mitigation_short="Fidelity only; never rank on twins.",
    )
    rows.append(r)

    # 3e. leakage through the SfM initialisation
    r = Row("twin_init_leakage", "twin", "Initialisation leakage")
    lk = {}
    for fl in FLOORS:
        k = f"{FLOOR_CODE[fl]}.test_psnr_median"
        lk[(fl, "eff")] = r.take(f"{fl} clean minus filtered twin, median test-view PSNR (dB)", COMPARE,
                                 ["contrasts", k, "v2_minus_v1f"])
        lk[(fl, "draw")] = r.take(f"{fl} draw variation (dB)", COMPARE, ["contrasts", k, "draw_variation"])
    r.quote("protocol reading", PROTO, "The leakage of held-out information through the SfM initialisation is real but small")
    r.text(
        definition=("Median test-view PSNR of the clean twin (initial cloud without held-out observations) minus the "
                    "filtered twin built from the full SfM cloud, against the draw variation between two point draws."),
        definition_short="Clean minus full-cloud twin, median test PSNR.",
        measured=(f"Kat_1 {fs(lk[('Kat_1', 'eff')], 2)} dB (draw variation {f(lk[('Kat_1', 'draw')], 2)} dB); "
                  f"Kat_2 {fs(lk[('Kat_2', 'eff')], 2)} dB ({f(lk[('Kat_2', 'draw')], 2)} dB)."),
        measured_short=(f"Kat_1 {fs(lk[('Kat_1', 'eff')], 2)} dB (draw variation {f(lk[('Kat_1', 'draw')], 2)}); "
                        f"Kat_2 {fs(lk[('Kat_2', 'eff')], 2)} dB ({f(lk[('Kat_2', 'draw')], 2)})."),
        models="every model's twin-fidelity value", models_short="all (twin)",
        evidence=[COMPARE],
        consequence=("Real but small, about the size of the draw variation (one replicate pair): the original twin's "
                     "numbers are slightly optimistic."),
        consequence_short="Small; original twin slightly optimistic.",
        mitigation="Treat the clean twin as the reference; add replicate draws to estimate the variation.",
        mitigation_short="Clean twin as reference; more draws.",
    )
    rows.append(r)
    return rows


# ---- 4. simulator ------------------------------------------------------------------------------------------------
def simulator_rows() -> list[Row]:
    rows = []
    ns = SRC.get(SIM_DATASET, ["n"])
    arms = list(SRC.get(SIM_DATASET, ["arms"]))

    # 4a. strongly coloured procedural background
    r = Row("sim_background", "simulator", "Strongly coloured background")
    r.put("poses per arm", ns, SIM_DATASET, "/n")
    r.put("arms", arms, SIM_DATASET, "/arms", derivation="keys")
    code = TextFile(SIM_RENDER)
    r.quote("background in the non-plain branch of the renderer", code, "bg = SR.procedural_background(H, W, rng)")
    r.quote("plain branch (flat background)", code, "img[kind == K_SKY] = PLAIN_BACKGROUND")
    r.quote("protocol statement", PROTO, "procedural_background fills the sky and the distant ground with strongly coloured")
    noslab = r.take("poses with no slab above", AUDIT_TABLES, ["slab_above_values", "0"], denominator=ns)
    rendered = ns * (len(arms) - 1)
    r.text(
        definition=("Sky and distant ground filled with strongly coloured procedural patterns (appearance and clutter "
                    "arms; the plain arm uses one flat background colour)."),
        definition_short="Sky and far ground in vivid patterns.",
        measured=(f"Every appearance and clutter render: {n(rendered)} of {n(ns * len(arms))}; {n(noslab)} of "
                  f"{n(ns)} poses have no slab above, so open sky is visible."),
        measured_short=f"All {n(rendered)} appearance and clutter renders; open sky in {n(noslab)}/{n(ns)} poses.",
        models="appearance and clutter heads", models_short="appearance, clutter",
        evidence=[SIM_RENDER, AUDIT_TABLES, PROTOCOL], evidence_short=["sim_render.py"],
        consequence=("Context unlike site photographs; a candidate cue behind the starter-bars answers (not yet "
                     "tested)."),
        consequence_short="Unlike site photos; a candidate cue (untested).",
        mitigation="Site-like or neutral backgrounds as a controlled ablation arm.",
        mitigation_short="Background ablation arm.",
    )
    rows.append(r)

    # 4b. very dark samples
    r = Row("sim_dark_samples", "simulator", "Very dark sample")
    npc = r.take("audit sample per class and arm", PIXEL_PROBE, ["n_per_class"])
    sh = {}
    for arm in ("plain", "appearance", "clutter"):
        for c in CLASSES:
            for k in ("share_image_luma_below_30", "share_silhouette_luma_below_12"):
                sh[(arm, c, k)] = r.take(f"{arm} {c} {k}", PIXEL_PROBE, [arm, "per_class", c, k], denominator=npc)
    r.quote("protocol, before the audit", PROTO, "In about 6 % of appearance-arm samples, mostly starter bars")
    r.quote("protocol, after the audit", PROTO, "1-3 % of the appearance and clutter samples are very dark.")
    DISCREPANCIES.append({
        "item": "share of very dark simulator samples",
        "protocol": ("Section 6 (D23 ii): 'about 6 % of appearance-arm samples, mostly starter bars, the target falls "
                     "below luma 12'; Section 13 item 9: '1-3 % of the appearance and clutter samples are very dark'"),
        "file": (f"{PIXEL_PROBE}: appearance starter bars silhouette luma < 12 = "
                 f"{sh[('appearance', 'starter_bars', 'share_silhouette_luma_below_12')]:.3f}, image luma < 30 = "
                 f"{sh[('appearance', 'starter_bars', 'share_image_luma_below_30')]:.3f} (1,000 per class)"),
        "reading": ("the audit does not reproduce the earlier 6 % statement (for starter bars its silhouette "
                    "quadrilateral includes background); it agrees with the later 1-3 %"),
        "used_here": "the audit values",
    })

    def rng_arm(arm, k):
        xs = [sh[(arm, c, k)] for c in CLASSES]
        return pc_span(min(xs), max(xs)), xs

    a_img, _ = rng_arm("appearance", "share_image_luma_below_30")
    a_sil, a_sil_x = rng_arm("appearance", "share_silhouette_luma_below_12")
    c_img, _ = rng_arm("clutter", "share_image_luma_below_30")
    c_sil, _ = rng_arm("clutter", "share_silhouette_luma_below_12")
    plain_all = max(sh[("plain", c, k)] for c in CLASSES for k in ("share_image_luma_below_30",
                                                                   "share_silhouette_luma_below_12"))
    img_all = [sh[(a, c, "share_image_luma_below_30")] for a in ("appearance", "clutter") for c in CLASSES]
    sil_all = {(a, c): sh[(a, c, "share_silhouette_luma_below_12")] for a in ("appearance", "clutter")
               for c in CLASSES}
    top = max(sil_all, key=sil_all.get)
    sb_sil = max(sil_all[(a, "starter_bars")] for a in ("appearance", "clutter"))
    r.text(
        definition=(f"Image mean luma below 30, or mean luma below 12 inside the target's silhouette (audit sample of "
                    f"{n(npc)} per class and arm)."),
        definition_short="Image luma < 30 or target luma < 12.",
        measured=(f"Appearance: image {a_img}, silhouette {a_sil} per class; clutter: image {c_img}, silhouette "
                  f"{c_sil}; plain {pc(plain_all, 0)}. Highest for {top[1].replace('_', ' ')} "
                  f"({pc(sil_all[top])}, {top[0]})."),
        measured_short=(f"Of {n(npc)} per class and arm: image {pc_span(min(img_all), max(img_all))}, target up to "
                        f"{pc(sil_all[top])} ({top[1].replace('_', ' ')}) in appearance and clutter; plain "
                        f"{pc(plain_all, 0)}."),
        models="appearance and clutter heads", models_short="appearance, clutter",
        evidence=[PIXEL_PROBE],
        consequence="A few training targets are nearly invisible and act as label noise.",
        consequence_short="Nearly invisible targets: label noise.",
        mitigation="Clamp the exposure or reject samples whose target is dark.",
        mitigation_short="Exposure floor or rejection.",
    )
    check("no dark starter-bars silhouettes in the audit", sb_sil == 0.0, str(sb_sil))
    rows.append(r)

    # 4c. physically impossible scenes
    r = Row("sim_impossible_scenes", "simulator", "Physically impossible scene")
    tab = {c: r.take(f"{c} samples with a slab above", AUDIT_TABLES, ["chi2_slab_above", "table", "1", c])
           for c in CLASSES}
    tot = {c: r.take(f"{c} samples", AUDIT_TABLES, ["label_values", c]) for c in CLASSES}
    share = {c: r.take(f"{c} share with a slab above", SIM_DATASET, ["slab_above_share_by_class", c]) for c in CLASSES}
    check("audit counts match dataset.json shares", all(abs(tab[c] / tot[c] - share[c]) < 1e-4 for c in CLASSES),
          f"{tab} {tot} {share}")
    r.quote("protocol statement", PROTO, "Physically impossible scenes therefore occur, such as starter")
    r.text(
        definition=("Starter bars or formwork under a cast slab above; the slab is drawn independently of the class, "
                    "so that open sky is not a class cue."),
        definition_short="Starter bars or formwork under a cast slab.",
        measured=(f"Starter bars {n(tab['starter_bars'])}/{n(tot['starter_bars'])} samples; formwork "
                  f"{n(tab['formwork'])}/{n(tot['formwork'])} (concrete {n(tab['concrete'])}/{n(tot['concrete'])}, "
                  f"which is possible)."),
        measured_short=(f"Starter bars {n(tab['starter_bars'])}/{n(tot['starter_bars'])}; formwork "
                        f"{n(tab['formwork'])}/{n(tot['formwork'])} samples."),
        models="all three heads", models_short="heads",
        evidence=[AUDIT_TABLES, SIM_DATASET, PROTOCOL], evidence_short=["audit_tables.json"],
        consequence=("By design the slab carries no class cue, but the heads train on states that cannot occur on "
                     "site and learn no phase prior."),
        consequence_short="Impossible states trained; no phase prior.",
        mitigation="A phase-consistent arm as an ablation; supply the phase prior at decision time.",
        mitigation_short="Phase-consistent ablation arm.",
    )
    rows.append(r)

    # 4d. clutter crops without clutter
    r = Row("sim_clutter_without_clutter", "simulator", "Clutter crop without clutter")
    dup = r.take("image-hash duplicate groups across the arms", AUDIT_TABLES, ["img_sha_dup_groups_across_all_arms"])
    rows_n = r.take("poses", AUDIT_TABLES, ["poses_rows"])
    r.quote("protocol statement", PROTO, "In 1,021 of 30,000 samples (3.4 %), the clutter crop contains no clutter")
    check("audit count equals the protocol's 1,021", dup == 1021, str(dup))
    r.text(
        definition="A clutter-arm crop that is byte-identical to its appearance-arm crop (no clutter drawn in view).",
        definition_short="Identical to its appearance crop.",
        measured=f"{n(dup)}/{n(rows_n)} ({pc(dup / rows_n)}).",
        models="clutter head", models_short="clutter",
        evidence=[AUDIT_TABLES, PROTOCOL], evidence_short=["audit_tables.json"],
        consequence="Slightly dilutes the contrast between the clutter and appearance arms.",
        consequence_short="Slightly dilutes the arm contrast.",
        mitigation="Require at least one visible clutter item per clutter sample, or report the share.",
        mitigation_short="Require visible clutter.",
    )
    rows.append(r)

    # 4e. plain arm's global-statistics shortcut
    r = Row("sim_plain_shortcut", "simulator", "Global-statistics shortcut")
    acc = {a: r.take(f"{a} probe accuracy (6 global numbers, 5-fold)", PIXEL_PROBE,
                     [a, "probe_6_global_features_cv_acc"]) for a in ("plain", "appearance", "clutter")}
    ncls = len(SRC.get(PIXEL_PROBE, ["plain", "per_class"]))
    sm = {a: r.take(f"plain head on {a} validation crops, seed-mean macro-F1", SIM_MATRIX,
                    ["seed_means", f"plain__on_{a}"]) for a in ("plain", "appearance", "clutter")}
    r.quote("protocol statement", PROTO, "In the plain arm, six global image statistics predict the class at 94.6 %")
    r.text(
        definition=("A 5-fold gradient-boosting probe on 6 global numbers (mean B, G, R; luma s.d.; mean luma in the "
                    "target silhouette; grey-padding share) predicts the class."),
        definition_short="6 global image numbers predict the class.",
        measured=(f"Accuracy: plain {pc(acc['plain'])}, appearance {pc(acc['appearance'])}, clutter "
                  f"{pc(acc['clutter'])} (chance {pc(1 / ncls)}). The plain head scores {f(sm['plain'])} on its own "
                  f"arm but {f(sm['appearance'])} and {f(sm['clutter'])} on appearance and clutter crops."),
        measured_short=(f"Probe: plain {pc(acc['plain'])}, appearance {pc(acc['appearance'])}, clutter "
                        f"{pc(acc['clutter'])} (chance {pc(1 / ncls)}). Plain head: {f(sm['plain'])} own arm, "
                        f"{f(sm['appearance'])} / {f(sm['clutter'])} others."),
        models="plain head", models_short="plain",
        evidence=[PIXEL_PROBE, SIM_MATRIX],
        consequence=("Plain's simulator score is near ceiling partly through flat material colours, which inflates "
                     "the simulator term of H1."),
        consequence_short="H1's simulator term inflated for plain.",
        mitigation="Read H1 with this in mind; report the cross-arm simulator scores next to it.",
        mitigation_short="Report cross-arm scores with H1.",
    )
    rows.append(r)

    # 4f. undeclared protruding bars on concrete without a slab above
    r = Row("sim_bars_on_concrete", "simulator", "Undeclared bars on concrete")
    nb = r.take("concrete samples with no slab above", AUDIT_TABLES, ["chi2_slab_above", "table", "0", "concrete"])
    nc = r.take("concrete samples", AUDIT_TABLES, ["label_values", "concrete"])
    r.quote("protocol statement", PROTO, "When no slab is above, a concrete element ends at U(2.6, 3.2) m and carries 8-16 protruding bars")
    r.text(
        definition=("A concrete target with no slab above ends below the soffit and carries 8" + DASH + "16 protruding "
                    "bars; the design text does not declare this."),
        definition_short="No-slab concrete carries 8" + DASH + "16 bars.",
        measured=f"{n(nb)}/{n(nc)} concrete samples.",
        models="all three heads", models_short="heads",
        evidence=[AUDIT_TABLES, PROTOCOL], evidence_short=["audit_tables.json"],
        consequence="Bars appear in two classes; the effect on the starter-bars answers is untested.",
        consequence_short="Bars in two classes; effect untested.",
        mitigation="Declare the property; ablate it in a future arm.",
        mitigation_short="Declare; ablate in a future arm.",
    )
    rows.append(r)
    return rows


# ---- 5. evaluation design ----------------------------------------------------------------------------------------
def evaluation_rows() -> list[Row]:
    rows = []
    F = FINAL["noise"]
    # 5a. one-class test
    r = Row("eval_one_class", "evaluation", "One-class test")
    present = r.take("classes present among the scored columns", F, ["data", "classes_present"])
    per_cls = r.take("scored columns per class", F, ["data", "scored_columns_per_class"])
    ncol = r.take("scored columns", F, ["data", "n_scored_columns"])
    mf = {m: r.take(f"{m} macro-F1", F, ["models", m, "macro_f1"]) for m in HEADS + (VLM, CONST)}
    check("constant at or above every model", all(mf[CONST] >= mf[m] for m in mf), str(mf))
    r.quote("protocol reading", PROTO, "the whole gap here comes from false 'not concrete' answers")
    only = present[0] if len(present) == 1 else None
    r.text(
        definition="Every scored Kat_1 column carries the same user label.",
        definition_short="All scored columns share one label.",
        measured=(f"{per_cls[only]}/{ncol} columns {only} ({per_cls['formwork']} formwork, {per_cls['starter_bars']} "
                  f"starter bars); the constant 'concrete' baseline scores {f(mf[CONST])}, at or above every model "
                  f"(best model: VLM {f(mf[VLM])})."),
        measured_short=(f"{per_cls[only]}/{ncol} columns {only}; the constant scores {f(mf[CONST])}, at or above "
                        f"every model."),
        models="all models", models_short="all",
        evidence=[F],
        consequence=("Macro-F1 reduces to 2r/(1+r), with r the share answered concrete: the test ranks false 'not "
                     "concrete' answers and cannot measure formwork-versus-concrete discrimination."),
        consequence_short="Ranks false 'not concrete' answers only.",
        mitigation="Score a floor whose labels include formwork; keep the constant baseline in every table.",
        mitigation_short="A floor with formwork labels.",
    )
    check("one class present", only == "concrete", str(present))
    rows.append(r)

    # 5b. no retest pass
    r = Row("eval_no_retest", "evaluation", "No retest pass")
    ag = {v: r.take(f"pass-1/pass-2 agreement ({v})", FINAL[v], ["agreement", "status"]) for v in ("noise", "zero")}
    why = r.take("reason", F, ["agreement", "reason"])
    p2 = r.take("pass-2 labeler", F, ["label_source", "pass2_labeler"])
    exists = (ROOT / LABELS_PASS2).exists()
    r.put("pass-2 label file exists", exists, LABELS_PASS2, "(file existence)")
    r.quote("protocol statement", PROTO, "No retest pass was exported (there is no user_labels_pass2.json).")
    check("no pass-2 file", (not exists) and p2 is None and set(ag.values()) == {"not evaluable"}, f"{ag} {p2} {exists}")
    r.text(
        definition="A second blind labelling pass by the same labeller, for test" + DASH + "retest agreement.",
        definition_short="No second blind labelling pass.",
        measured=f"0 pass-2 label files; the scorer's pass-1/pass-2 agreement is '{ag['noise']}' ({why}).",
        measured_short=f"0 pass-2 files; agreement '{ag['noise']}'.",
        models="all models", models_short="all",
        evidence=[F, FINAL["zero"]], evidence_short=["final_kat1_*.json"],
        consequence="The reliability of the ground truth is unknown.",
        consequence_short="Label reliability unknown.",
        mitigation="A second blind pass in a new random order, or a second labeller.",
        mitigation_short="Second blind pass, new order.",
    )
    rows.append(r)

    # 5c. labelling pace (answer times only; the label values are not used)
    r = Row("eval_label_pace", "evaluation", "Labelling pace")
    L = SRC.json(LABELS)
    r.take("labeler", LABELS, ["labeler"])
    r.take("pass", LABELS, ["pass"])
    times = sorted(dt.datetime.fromisoformat(it["time"].replace("Z", "+00:00")) for it in L["items"])
    gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    nans = r.put("answers", len(times), LABELS, "/items", derivation="count")
    tspan = r.put("first to last answer (s)", (times[-1] - times[0]).total_seconds(), LABELS, "/items/*/time",
                  derivation="max - min")
    gmed = r.put("median gap (s)", statistics.median(gaps), LABELS, "/items/*/time",
                 derivation="median of consecutive gaps after sorting", denominator=len(gaps))
    gmin = r.put("minimum gap (s)", min(gaps), LABELS, "/items/*/time", derivation="min of consecutive gaps")
    gmax = r.put("maximum gap (s)", max(gaps), LABELS, "/items/*/time", derivation="max of consecutive gaps")
    glong = r.put("gaps above 2 s", sum(g > 2 for g in gaps), LABELS, "/items/*/time",
                  derivation="count of consecutive gaps > 2 s", denominator=len(gaps))
    r.quote("protocol statement", PROTO, "47.4 s for 50 columns. The median gap is 0.65 s (min 0.33 s, max 9.17 s); 2 of the 49 gaps exceed 2 s.")
    r.quote("protocol reading", PROTO, "suggest that the answers rest on the user's knowledge of Kat_1's state on the walk day")
    check("pace equals the protocol's numbers",
          (f"{tspan:.1f}", f"{gmed:.2f}", f"{gmin:.2f}", f"{gmax:.2f}", glong, nans) ==
          ("47.4", "0.65", "0.33", "9.17", 2, 50), f"{tspan} {gmed} {gmin} {gmax} {glong} {nans}")
    r.text(
        definition="Time between consecutive answers in the label page's export.",
        definition_short="Gaps between consecutive answers.",
        measured=(f"{nans} answers in {f(tspan, 1)} s; median gap {f(gmed, 2)} s (minimum {f(gmin, 2)} s, maximum "
                  f"{f(gmax, 2)} s); {glong}/{len(gaps)} gaps above 2 s."),
        measured_short=(f"{nans} answers in {f(tspan, 1)} s; median gap {f(gmed, 2)} s ({f(gmin, 2)}{DASH}"
                        f"{f(gmax, 2)} s); {glong}/{len(gaps)} gaps > 2 s."),
        models="all models", models_short="all",
        evidence=[LABELS],
        consequence=("The answers may rest on the labeller's knowledge of the floor's state on the walk day more than "
                     "on each screen (an interpretation, not a measurement)."),
        consequence_short="May rest on prior knowledge of the floor.",
        mitigation="In the next pass, enforce a minimum viewing time and log the dwell time per screen.",
        mitigation_short="Minimum viewing time; log dwell time.",
    )
    rows.append(r)

    # 5d. small, dependent sample
    r = Row("eval_dependent_sample", "evaluation", "Small, dependent sample")
    nc = r.take("scored columns", F, ["data", "n_scored_columns"])
    ncr = r.take("scored crops", F, ["data", "n_scored_crops"])
    nfr = r.take("distinct frames behind the Kat_1 captures", TOURS, ["summary", "distinct_frames_per_floor", "Kat_1"])
    fa = {m: r.take(f"{m} false-alarm share per seed", SUMMARY,
                    ["sets", "registered_noise", "models", m, "false_alarm_share_per_seed"]) for m in HEADS}
    r.quote("protocol statement", PROTO, "The intervals cover column sampling only (n = 50, one floor, one day).")
    widest = max(HEADS, key=lambda m: max(fa[m].values()) - min(fa[m].values()))
    seeds_txt = ", ".join(f(fa[widest][s]) for s in sorted(fa[widest]))
    r.text(
        definition="The independent units behind the reported intervals.",
        definition_short="Independent units behind the intervals.",
        measured=(f"{nc} columns on one floor and one day; {ncr} crops from {nfr} distinct frames (the three tours "
                  f"often reuse a view); {widest}'s false-alarm share per seed {seeds_txt}."),
        measured_short=(f"{nc} columns, one floor, one day; {ncr} crops from {nfr} frames; {widest} false alarms per "
                        f"seed {seeds_txt}."),
        models="all models", models_short="all",
        evidence=[F, TOURS, SUMMARY, PROTOCOL], evidence_short=["tours.json", "final_kat1_summary.json"],
        consequence="The intervals cover column resampling only; training-seed and day-to-day variation are not in them.",
        consequence_short="Intervals miss seed and day-to-day variation.",
        mitigation="More floors and site visits; report per-seed results; resample seeds as well as columns.",
        mitigation_short="More visits; per-seed reporting.",
    )
    rows.append(r)
    return rows


# ---- writers -----------------------------------------------------------------------------------------------------
def md_cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def md_evidence(paths) -> str:
    return "<br>".join(f"`{rel_display(p)}`" for p in paths)


def write_md(rows, meta) -> str:
    out = ["# Failure taxonomy of the sim-to-real inspection pipeline", ""]
    out.append(f"Generated by `scripts/cmp728/failure_taxonomy.py` on {meta['written_at']} from the result files. "
               "Every number is traced to its file and JSON key in `work/out/cmp728/analysis/failure_taxonomy.json`. "
               "Descriptive and post hoc: nothing here tests a hypothesis or changes a registered result.")
    out.append("")
    out.append(meta["scope_md"])
    out.append("")
    head = ("| Failure type | Operational definition | Measured (count / denominator) | Models affected | Evidence | "
            "Consequence | Mitigation or next step |")
    for i, (sid, title) in enumerate(STAGES, 1):
        out += [f"## {i}. {title}", "", meta["stage_scope"][sid], "", head, "|---|---|---|---|---|---|---|"]
        for r in rows:
            if r.d["stage"] != sid:
                continue
            d = r.d
            out.append("| " + " | ".join(md_cell(x) for x in (
                f"**{d['failure_type']}**", d["definition"], d["measured"], d["models_affected"],
                md_evidence(d["evidence"]), d["consequence"], d["mitigation"])) + " |")
        out.append("")
    out.append("## Sources")
    out.append("")
    out.append("Paths are relative to `work/out/cmp728/` unless they start with `scripts/`. The JSON file lists every "
               "value with its JSON Pointer, or its key pattern and derivation, or its protocol line.")
    out.append("")
    for r in rows:
        files = []
        for v in r.d["values"]:
            p = v["source"]["path"]
            if p not in files:
                files.append(p)
        out.append(f"- {r.d['failure_type']}: " + ", ".join(f"`{rel_display(p)}`" for p in files))
    out.append("")
    return "\n".join(out)


TEX_MAP = {"\u2013": "--", "\u2014": "---", MINUS: "$-$", "\u00b1": "$\\pm$", "\u00d7": "$\\times$",
           "\u2264": "$\\leq$", "\u2265": "$\\geq$", "\u00b0": "$^{\\circ}$", "\u00b2": "$^{2}$",
           "\u2192": "$\\rightarrow$", "\u2248": "$\\approx$", "<": "$<$", ">": "$>$", "|": "$|$"}


def tex_escape(s: str) -> str:
    out = []
    for ch in s:
        if ch in "&%$#_{}":
            out.append("\\" + ch)
        elif ch == "\\":
            out.append("\\textbackslash{}")
        elif ch == "~":
            out.append("\\textasciitilde{}")
        elif ch == "^":
            out.append("\\textasciicircum{}")
        elif ch in TEX_MAP:
            out.append(TEX_MAP[ch])
        elif ord(ch) > 127:
            raise SystemExit(f"no LaTeX mapping for {ch!r} in {s!r}")
        else:
            out.append(ch)
    t = "".join(out)
    t = re.sub(r"(^|[\s(\[/])'", r"\1`", t)          # opening single quotes
    t = re.sub(r"(\d) (m|s|dB|mm)\b", r"\1~\2", t)     # keep a number with its unit
    return t


def tex_file(name: str) -> str:
    """An evidence name in the .tex: the file's base name without '.json' (the caption says so)."""
    base = name.rsplit("/", 1)[-1]
    if base.endswith(".json"):
        base = base[:-len(".json")]
    return "\\texttt{" + tex_escape(base).replace("\\_", "\\_\\allowbreak{}") + "}"


# The .tex is one table in TEX_PARTS floats (one float per tuple of stages), each fitting a page.
TEX_PARTS = [("robot", "perception", "twin"), ("simulator", "evaluation")]
TEX_COLS = ("3.3cm", "1.9cm", "2.6cm", "2.4cm")   # widths of all columns but 'Measured' (which takes the rest)


def write_tex(rows, meta) -> str:
    L = [
        "% Failure taxonomy of the CMP 728 pipeline.",
        f"% Generated by scripts/cmp728/failure_taxonomy.py on {meta['written_at']}; do not edit by hand.",
        "% Every number is traced in work/out/cmp728/analysis/failure_taxonomy.json; the full wording is in",
        "% failure_taxonomy.md. Needs \\usepackage{booktabs,tabularx,array}. Each part is a table* float of page",
        "% width (it spans both columns in a two-column layout and is an ordinary table in a one-column one).",
    ]
    nparts = len(TEX_PARTS)
    for pi, part in enumerate(TEX_PARTS, 1):
        names = ", ".join(STAGE_LOWER[s] for s in part)
        if nparts == 1:
            cap = tex_escape(meta["caption"])
        elif pi == 1:
            cap = tex_escape(meta["caption"] + f" Part {pi} of {nparts}: {names}.")
        else:
            cap = (tex_escape(f"Failure taxonomy (continued), part {pi} of {nparts}: {names}. Conventions as in ")
                   + "Table~\\ref{tab:failure-taxonomy}.")
        label = "tab:failure-taxonomy" if pi == 1 else f"tab:failure-taxonomy-{pi}"
        L += [
            "\\begin{table*}[!tbp]",
            "\\centering",
            "\\caption{" + cap + "}",
            "\\label{" + label + "}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{2.5pt}",
            "\\begin{tabularx}{\\textwidth}{@{}"
            ">{\\raggedright\\arraybackslash}p{" + TEX_COLS[0] + "}"
            ">{\\raggedright\\arraybackslash}X"
            ">{\\raggedright\\arraybackslash}p{" + TEX_COLS[1] + "}"
            ">{\\raggedright\\arraybackslash}p{" + TEX_COLS[2] + "}"
            ">{\\raggedright\\arraybackslash}p{" + TEX_COLS[3] + "}@{}}",
            "\\toprule",
            "\\textbf{Failure type.} Operational definition & Measured (count/denominator) & Models affected; "
            "evidence & Consequence & Mitigation or next step\\\\",
        ]
        for i, sid in enumerate(part):
            L.append("\\midrule")
            L.append("\\multicolumn{5}{@{}l}{\\textbf{" + tex_escape(dict(STAGES)[sid]) + "} \\textit{("
                     + tex_escape(meta["stage_scope_short"][sid]) + ")}}\\\\[1pt]")
            for r in rows:
                if r.d["stage"] != sid:
                    continue
                d, s = r.d, r.d["short"]
                ev = ", ".join(tex_file(p) for p in s["evidence"])
                cells = ["\\textbf{" + tex_escape(d["failure_type"]) + ".} " + tex_escape(s["definition"]),
                         tex_escape(s["measured"]),
                         "\\textit{" + tex_escape(s["models_affected"]) + "}\\par\\tiny " + ev,
                         tex_escape(s["consequence"]), tex_escape(s["mitigation"])]
                L.append(" & ".join(cells) + "\\\\[1pt]")
        L += ["\\bottomrule", "\\end{tabularx}", "\\end{table*}", ""]
    return "\n".join(L)


def tex_evidence_short(rows):
    """Short evidence names for the .tex: a family of twin or score files is shown as one pattern."""
    for r in rows:
        if r.d["short"].get("evidence"):
            continue
        names = list(dict.fromkeys(p.rsplit("/", 1)[-1] for p in r.d["evidence"]))
        if len(names) > 2 and all(re.fullmatch(r"twin(_v\w+)?_diag\.json", x) for x in names):
            names = ["twin_*diag.json"]
        elif len(names) > 2 and all(x.startswith("final_kat1") for x in names):
            names = ["final_kat1_*.json"]
        r.d["short"]["evidence"] = names


def atomic_write(rel: str, text: str) -> None:
    path = ROOT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def forbidden_text(text: str, what: str) -> None:
    for pat, why in ((r"\bD\d{1,2}\b", "protocol decision code"), (r"\b[12]d_[CS]\d", "column id"),
                     (r"\bS\d{4}\b", "column id"), (r"\bC\d\d\b", "column id")):
        m = re.search(pat, text)
        if m:
            raise SystemExit(f"{what}: {why} {m.group(0)!r} in table text")


PROTO: TextFile


def main() -> None:
    global PROTO
    PROTO = TextFile(PROTOCOL, section_prefix="## Section ")
    rows = robot_rows() + perception_rows() + twin_rows() + simulator_rows() + evaluation_rows()
    tex_evidence_short(rows)
    s = SRC.json(SUMMARY)["sets"]["registered_noise"]
    ncols, ncrops = s["n_scored_columns"], s["n_scored_crops"]
    nseeds = len(s["models"]["plain"]["seeds"])
    ntours = len(SRC.json(TOURS)["floors"]["Kat_1"]["tours"])
    npose = SRC.get(SIM_DATASET, ["n"])
    written = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    meta = {
        "written_at": written,
        "scope_md": (f"**Scope.** Robot, tour and twin-PSNR statistics are label-free and cover both floors (Kat_1 "
                     f"and Kat_2, {ntours} tours each). Perception counts use the user's blind labels on Kat_1 only: "
                     f"{ncols} columns × {ntours} tours = {ncrops} crops per run; each simulator-trained head has "
                     f"{nseeds} seeds, so {ncrops * nseeds} answers per head. Values are for the localiser-noise "
                     f"crops (the primary variant); zero-noise values are marked. The one development value quoted "
                     f"is pooled over both floors on the agent labels."),
        "stage_scope": {
            "robot": f"Label-free; both floors, {ntours} tours each.",
            "perception": f"User's blind labels; {ncrops} crops per run, {ncrops * nseeds} answers per head over "
                          f"{nseeds} seeds; localiser-noise crops unless marked.",
            "twin": "PSNR is label-free (both floors); twin fidelity uses the user's Kat_1 labels.",
            "simulator": f"Training data: {n(npose)} poses rendered in each of three arms.",
            "evaluation": "The Kat_1 course test.",
        },
        "stage_scope_short": {
            "robot": f"label-free; both floors, {ntours} tours each",
            "perception": f"user labels; {ncrops} crops per run, {ncrops * nseeds} answers per head",
            "twin": "PSNR label-free on both floors; fidelity on Kat_1",
            "simulator": f"{n(npose)} poses per arm",
            "evaluation": "the Kat_1 course test",
        },
        "caption": (f"Failure taxonomy of the pipeline, by stage. Robot, tour and twin-PSNR statistics are label-free "
                    f"and cover both floors; perception counts use the user's blind labels on Kat_1 ({ncrops} crops "
                    f"per run; each simulator-trained head has {nseeds} seeds). Localiser-noise crops; zero-noise "
                    f"values, where given, in brackets; per-seed counts in parentheses. Evidence names are files "
                    f"under work/out/cmp728/ ('.json' omitted); failure_taxonomy.md gives the full wording."),
    }
    md = write_md(rows, meta)
    tex = write_tex(rows, meta)
    for text, what in ((tex, "tex"), (md.split("## Sources")[0], "md")):
        forbidden_text(text, what)
    doc = {
        "what": ("Failure taxonomy of the CMP 728 pipeline (robot and navigation, perception on Kat_1, twins, "
                 "simulator, evaluation design). DESCRIPTIVE, POST HOC; no hypothesis test."),
        "script": "scripts/cmp728/failure_taxonomy.py",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "written_at": written,
        "scope": {
            "robot_and_twin_psnr": "label-free; both floors",
            "perception_and_twin_fidelity": "Kat_1 only, the user's blind labels; nothing derived from Kat_2 "
                                            "predictions or labels",
            "development_values": "one pooled value (plain's H1 gap under the restricted decision, both floors, "
                                  "agent labels); no per-floor development number; no development value of the "
                                  "constant baseline",
            "source_key_format": "JSON Pointer (RFC 6901); '*' in a pattern means every key at that level",
            "protocol_locator": "line (1-based), section and the quoted text; protocol.md is append-only",
        },
        "stages": [{"id": sid, "title": title, "scope": meta["stage_scope"][sid]} for sid, title in STAGES],
        "rows": [r.d for r in rows],
        "cross_checks": CHECKS,
        "discrepancies": DISCREPANCIES,
        "outputs": [OUT_JSON, OUT_MD, OUT_TEX],
        "inputs": [{"path": p, "sha256": h} for p, h in sorted(SRC.inputs.items())],
        "not_read": "label_source_kat1.json, devkat1_* score files, any Kat_2 label file, any image",
    }
    atomic_write(OUT_JSON, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    atomic_write(OUT_MD, md)
    atomic_write(OUT_TEX, tex)
    print(f"rows {len(rows)}; values {sum(len(r.d['values']) for r in rows)}; checks {len(CHECKS)} ok; "
          f"discrepancies {len(DISCREPANCIES)}; inputs {len(SRC.inputs)}")
    for p in (OUT_JSON, OUT_MD, OUT_TEX):
        print("wrote", p)


if __name__ == "__main__":
    sys.exit(main())
