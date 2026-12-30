"""course_figures.py -- CMP 728: figures and tables for the progress report (course package).

NEW file, written 2026-11-29 by a build agent of the course-package workflow. It reads frozen outputs only. It never
opens a real image, a real crop, a twin render, a label file or anything held back, and it computes nothing from Kat_2
predictions or labels (Kat_2 enters only through label-free statistics: robot tours, coverage and twin PSNR).

Inputs (all under work/out/cmp728/; sha256 of each is written to figures/provenance.json):
  scores/final_kat1_{noise,zero}.json, final_kat1_restricted_{noise,zero}.json,
  scores/final_kat1_twin_{v2,v1f,v1f_s2}_{noise,zero}.json   the frozen scorer's course-test outputs (Kat_1, user labels)
  analysis/final_kat1_summary.json                              descriptive 'not concrete' shares (post hoc, declared)
  analysis/twin_diag.json, twin_v2_diag.json, twin_v1f_diag.json, twin_v1f_s2_diag.json   label-free frame PSNR
  analysis/twin_compare.json      only its label-free PSNR fields, as a cross-check of the four diagnostics
  analysis/robot_stats.json, real/tours.json, real/traj_1d_tour{0,1,2}.npz                label-free robot facts
  real/crops_manifest.csv (Kat_1 rows) and preds/noise/<model>_seed<k>.csv (Kat_1 rows)   per-element answers (F5)
  sim/<arm>/manifest.csv and six pose-matched validation crops per arm                     simulator renders (F6)
  site geometry through scripts/cmp728/site_geom.py (imported read-only)

Outputs (work/out/cmp728/package/):
  figures/<name>.png (300 dpi) and figures/<name>.pdf for
    kat1_results, kat1_not_concrete, twin_fidelity, twin_psnr, kat1_inspection_map, sim_samples;
  figures/data/<name>.csv (the plotted numbers, the table view of each figure), figures/captions.md,
  figures/provenance.json;
  tables/results_kat1.{md,tex}, tables/twins.{md,tex}, tables/robot.{md,tex}  (the .tex files need booktabs).

Colour (dataviz skill, reference palette, light mode, checked with its validator scripts/validate_palette.js against
the white figure surface #ffffff):
  models   plain #2a78d6, appearance #eb6834, clutter #1baf7a, VLM #eda100 (slots 1-4, fixed order, the same in every
           figure); adjacent pairs PASS (worst CVD dE 9.1, normal-vision 22.9); contrast WARN for aqua (2.82) and
           yellow (2.17) -> relief: direct labels and the table files. The constant baseline is a grey reference.
           Model colours are used for nothing else.
  classes  starter bars #e34948, formwork #6250d6, no valid answer #e87ba4: adjacent PASS; contrast WARN magenta.
  tours    #008300, #6250d6, #e87ba4: all pairs PASS (lines cross; worst CVD dE 17.6); contrast WARN magenta.
  sequential (F5): the documented blue ramp, steps 250 -> 700 (ordinal check of the anchors 250/400/550/700 PASS).
  ink #0b0b0b / #52514e / #898781, gridline #e1e0d9, axis #c3c2b7. Text is always in ink, never in a series colour.
Numbers in tables and labels use decimal half-up rounding.

CLI: CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 python -B scripts/cmp728/course_figures.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

C = ROOT / "work" / "out" / "cmp728"
SCORES, ANALYSIS, REAL, SIM, PREDS = C / "scores", C / "analysis", C / "real", C / "sim", C / "preds"
PKG = C / "package"
FIG, TAB = PKG / "figures", PKG / "tables"
FIGDATA = FIG / "data"

# ------------------------------------------------------------------------------------------------ palette and names
SURFACE, PLANE = "#ffffff", "#f9f9f7"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
MODELS = ["plain", "appearance", "clutter", "vlm_qwen25vl7b", "constant_concrete"]
HEADS = ["plain", "appearance", "clutter"]
COMPARED = ["plain", "appearance", "clutter", "vlm_qwen25vl7b"]
MODEL_SEEDS = {"plain": [0, 1, 2], "appearance": [0, 1, 2], "clutter": [0, 1, 2], "vlm_qwen25vl7b": [0]}
MODEL_COLOR = {"plain": "#2a78d6", "appearance": "#eb6834", "clutter": "#1baf7a", "vlm_qwen25vl7b": "#eda100",
               "constant_concrete": MUTED}
MODEL_NAME = {"plain": "Plain", "appearance": "Appearance", "clutter": "Clutter",
              "vlm_qwen25vl7b": "VLM (Qwen2.5-VL 7B)", "constant_concrete": "Constant 'concrete'"}
CLASSES = [("starter_bars", "Starter bars", "#e34948"), ("formwork", "Formwork", "#6250d6"),
           ("no_valid_prediction", "No valid answer", "#e87ba4")]
SIM_CLASSES = [("starter_bars", "Starter bars"), ("formwork", "Formwork"), ("concrete", "Concrete")]
ARMS = [("plain", "Plain"), ("appearance", "Appearance"), ("clutter", "Clutter")]
TOUR_COLOR = ["#008300", "#6250d6", "#e87ba4"]
TOUR_START = {"walk_start": "starts at the\nwalk's first pose", "farthest": "starts at the walk\npose farthest from it",
              "central": "starts at the walk pose\nnearest the slab centroid"}
START_SHORT = {"walk_start": "walk start", "farthest": "farthest pose", "central": "central pose"}
ACCENT = "#008300"          # robot viewpoint in the PSNR figure (accent against the grey interpolation series)
SEQ = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
TWINS = ["v1", "v2", "v1f", "v1f_s2"]
TWIN_SHORT = {"v1": "v1 · original", "v2": "v2 · clean holdout", "v1f": "v1f · ablation",
              "v1f_s2": "v1f-s2 · replicate"}
TWIN_DESC = {"v1": "original: initial point cloud from the SfM of all frames",
             "v2": "clean: exact holdout, cloud re-triangulated without the held-out frames",
             "v1f": "ablation: v2's holdout and filters, original (all-frame) cloud",
             "v1f_s2": "replicate of v1f with another random 600,000-point draw"}
TWIN_STATUS = {"v1": "registered secondary", "v2": "registered, reported next to v1", "v1f": "descriptive",
               "v1f_s2": "descriptive"}
TWIN_SCORE = {"v1": "final_kat1_{v}.json", "v2": "final_kat1_twin_v2_{v}.json", "v1f": "final_kat1_twin_v1f_{v}.json",
              "v1f_s2": "final_kat1_twin_v1f_s2_{v}.json"}
TWIN_DIAG = {"v1": "twin_diag.json", "v2": "twin_v2_diag.json", "v1f": "twin_v1f_diag.json",
             "v1f_s2": "twin_v1f_s2_diag.json"}
FLOOR_CODE = {"Kat_1": "1d", "Kat_2": "2d"}
MINUS = "−"

INPUTS: dict[str, str] = {}
OUTPUTS: list[Path] = []
WARNINGS: list[str] = []


# ------------------------------------------------------------------------------------------------ small helpers
def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(ROOT).as_posix()


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def track(p: Path) -> Path:
    INPUTS.setdefault(rel(p), sha(p))
    return p


def jload(p: Path) -> dict:
    return json.loads(track(p).read_text(encoding="utf-8"))


def q(x, nd: int = 3) -> str:
    """Decimal half-up rounding of a float (shortest repr first, so 0.0375 -> 0.038), as plain ASCII text."""
    d = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    s = format(d, "f")
    if s.startswith("-") and d == 0:
        s = s[1:]
    return s


def sgn(x, nd: int = 3) -> str:
    s = q(x, nd)
    return s if s.startswith("-") or Decimal(s) == 0 else "+" + s


def pct(x, nd: int = 1) -> str:
    return q(100.0 * float(x), nd) + "%"


def um(s: str) -> str:
    """ASCII minus -> Unicode minus (number text for figures and markdown)."""
    return s.replace("-", MINUS)


def tm(s: str) -> str:
    """ASCII minus -> LaTeX math minus (number text for .tex)."""
    return s.replace("-", "$-$")


def ci_txt(lo, hi, nd=3, signed=False) -> str:
    f = sgn if signed else q
    return "[%s, %s]" % (f(lo, nd), f(hi, nd))


def expect(name: str, got: float, want: float, tol: float = 5e-4):
    if abs(float(got) - float(want)) > tol:
        WARNINGS.append("%s: got %r, expected about %r" % (name, got, want))


def write_text(p: Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, p)
    OUTPUTS.append(p)


def write_csv(p: Path, header: list, rows: list):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, p)
    OUTPUTS.append(p)


def course_doc(p: Path) -> dict:
    """A course-test score file: user labels, not development-only, Kat_1 only."""
    d = jload(p)
    if d.get("development_only") or d["label_source"]["labeler"] != "user" or d["settings"]["floors"] != ["Kat_1"]:
        raise SystemExit("%s is not a Kat_1 course-test result" % rel(p))
    return d


# ------------------------------------------------------------------------------------------------ matplotlib setup
def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 8.0, "axes.titlesize": 8.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.titlecolor": INK, "axes.titlepad": 5.0, "axes.labelsize": 8.0, "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
        "xtick.labelsize": 7.5, "ytick.labelsize": 8.0, "xtick.color": INK2, "ytick.color": INK,
        "xtick.major.width": 0.6, "xtick.major.size": 2.5, "text.color": INK, "legend.frameon": False,
        "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    })
    return plt


def style_x(ax, grid=True):
    """One recessive x axis: hairline solid grid, baseline in the axis grey, no y spine."""
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.8)
    if grid:
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, colors=INK, pad=4)
    ax.tick_params(axis="x", colors=INK2)


def per_pt(ax):
    """Data units per typographic point along x and y for the axes' current limits and position."""
    fig = ax.figure
    pos = ax.get_position()
    w_pt = pos.width * fig.get_figwidth() * 72.0
    h_pt = pos.height * fig.get_figheight() * 72.0
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return abs(x1 - x0) / w_pt, abs(y1 - y0) / h_pt


def hbar(ax, y, x0, x1, h, color, round_end=True, r_pt=2.6, zorder=3):
    """Horizontal bar [x0, x1] x [y-h/2, y+h/2]; square at the baseline, the data end rounded (radius r_pt)."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    if x1 <= x0:
        return
    xp, yp = per_pt(ax)
    rx, ry = r_pt * xp, min(r_pt * yp, h / 2.0)
    b, t = y - h / 2.0, y + h / 2.0
    if not round_end or (x1 - x0) <= 1.2 * rx:
        verts = [(x0, b), (x1, b), (x1, t), (x0, t), (x0, b)]
        codes = [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.LINETO, MPath.CLOSEPOLY]
    else:
        verts = [(x0, b), (x1 - rx, b), (x1, b), (x1, b + ry), (x1, t - ry), (x1, t), (x1 - rx, t), (x0, t), (x0, b)]
        codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO, MPath.CURVE3, MPath.CURVE3,
                 MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", lw=0, zorder=zorder))


def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    png, pdf = FIG / (name + ".png"), FIG / (name + ".pdf")
    fig.savefig(png, dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.04, metadata={"Software": None})
    fig.savefig(pdf, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.04,
                metadata={"CreationDate": None, "Creator": None, "Producer": None})
    OUTPUTS.extend([png, pdf])
    import matplotlib.pyplot as plt
    plt.close(fig)


def fig_legend(fig, handles, labels, y, ncol, x=0.5, fontsize=7.5):
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(x, y), ncol=ncol, frameon=False,
               fontsize=fontsize, handlelength=2.0, columnspacing=1.8, handletextpad=0.6, borderaxespad=0.0)


# ------------------------------------------------------------------------------------------------ data
def load_all():
    D = {"score": {}, "restricted": {}, "twin": {}, "diag": {}}
    for v in ("noise", "zero"):
        D["score"][v] = course_doc(SCORES / ("final_kat1_%s.json" % v))
        D["restricted"][v] = course_doc(SCORES / ("final_kat1_restricted_%s.json" % v))
        D["twin"][v] = {tv: (D["score"][v] if tv == "v1" else course_doc(SCORES / TWIN_SCORE[tv].format(v=v)))
                        for tv in TWINS}
    D["summary"] = jload(ANALYSIS / "final_kat1_summary.json")
    D["diag"] = {tv: jload(ANALYSIS / TWIN_DIAG[tv]) for tv in TWINS}
    # twin_compare.json: only its label-free PSNR fields are read, as a cross-check of the diagnostics (its other
    # fields come from development scores and are not used here)
    tc = jload(ANALYSIS / "twin_compare.json")["twins"]
    for tv in TWINS:
        for fc in ("1d", "2d"):
            f = D["diag"][tv]["floors"][fc]
            expect("twin_compare %s %s eval median" % (tv, fc), tc[tv]["%s.eval_split_psnr_median" % fc],
                   f["eval_split_psnr_db"]["median"], 1e-9)
            expect("twin_compare %s %s test median" % (tv, fc), tc[tv]["%s.test_psnr_median" % fc],
                   f["test_view_psnr_db"]["median"], 1e-9)
            expect("twin_compare %s %s share >= 20 dB" % (tv, fc), tc[tv]["%s.test_share_pass_20db" % fc],
                   f["test_share_pass_20db"], 1e-12)
    D["robot"] = jload(ANALYSIS / "robot_stats.json")
    D["tours"] = jload(REAL / "tours.json")
    # sanity checks against the frozen facts quoted in the protocol (Section 25)
    m = D["score"]["noise"]["models"]
    for name, want in (("plain", 0.562), ("appearance", 0.967), ("clutter", 0.755), ("vlm_qwen25vl7b", 0.997),
                       ("constant_concrete", 1.000)):
        expect("noise macro-F1 %s" % name, m[name]["macro_f1"], want)
    h1 = D["score"]["noise"]["hypotheses"]["H1"]
    expect("H1 gap", h1["gap"], 0.426)
    if h1["verdict"] != "holds" or D["score"]["noise"]["hypotheses"]["H2"]["verdict"] != "does not hold":
        WARNINGS.append("registered verdicts differ from H1 holds / H2 does not hold")
    for v in ("noise", "zero"):
        for k in ("registered", "restricted"):
            s = D["summary"]["sets"]["%s_%s" % (k, v)]
            if s["variant"] != v or s["n_scored_columns"] != 50 or s["n_scored_crops"] != 150:
                WARNINGS.append("summary set %s_%s: unexpected shape" % (k, v))
            for name, rec in s["models"].items():
                if not rec["check_2r_over_1_plus_r_equals_scorer_macro_f1"]:
                    WARNINGS.append("summary %s_%s %s: 2r/(1+r) check false" % (k, v, name))
    return D


def kat1_element_answers(variant: str = "noise") -> dict:
    """{model: {column_id: [n_concrete, n_answers]}} over the Kat_1 crops of the variant (tours x seeds).
    Only Kat_1 rows are kept; a prediction row of another floor is skipped by its crop id before anything is read
    from it."""
    crops = {}
    with open(track(REAL / "crops_manifest.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["floor"] == "Kat_1" and r["variant"] == variant:
                crops[r["crop_id"]] = r["column_id"]
    if len(crops) != 150:
        raise SystemExit("expected 150 Kat_1 %s crops, found %d" % (variant, len(crops)))
    out = {}
    for m, seeds in MODEL_SEEDS.items():
        acc = {}
        for s in seeds:
            seen = set()
            with open(track(PREDS / variant / ("%s_seed%d.csv" % (m, s))), encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    cid = r["crop_id"]
                    if cid not in crops:
                        continue
                    if cid in seen:
                        raise SystemExit("duplicate prediction %s %s seed %d" % (cid, m, s))
                    seen.add(cid)
                    a = acc.setdefault(crops[cid], [0, 0])
                    a[0] += int(r["pred"] == "concrete")
                    a[1] += 1
            if seen != set(crops):
                raise SystemExit("%s seed %d: %d of 150 Kat_1 crops predicted" % (m, s, len(seen)))
        out[m] = acc
    return out


def sim_picks():
    """Per class the two lowest sample ids in the validation split with vis_frac >= 0.8 in all three arms."""
    man = {}
    for arm, _ in ARMS:
        with open(track(SIM / arm / "manifest.csv"), encoding="utf-8") as f:
            man[arm] = {r["sample_id"]: r for r in csv.DictReader(f)}
    ids = sorted(man["plain"])
    picks = {}
    for cls, _ in SIM_CLASSES:
        ok = []
        for i in ids:
            rows = [man[a][i] for a, _ in ARMS]
            if any(r["split"] != "val" or r["label"] != cls for r in rows):
                continue
            if all(float(r["vis_frac"]) >= 0.8 for r in rows):
                ok.append(i)
            if len(ok) == 2:
                break
        picks[cls] = ok
    return man, picks


# ------------------------------------------------------------------------------------------------ F1
def fig_kat1_results(plt, D):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter
    rows = MODELS
    n = len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), sharey=True)
    fig.subplots_adjust(left=0.175, right=0.985, top=0.86, bottom=0.27, wspace=0.07)
    data = []
    panels = [("noise", "Primary analysis: crops at the localizer's noisy pose"),
              ("zero", "Sensitivity analysis: zero pose noise")]
    for ax, (v, title) in zip(axes, panels):
        d = D["score"][v]
        style_x(ax)
        ax.set_xlim(0.27, 1.035)
        ax.set_ylim(-0.6, n - 1 + 1.05)
        for i, m in enumerate(rows):
            y = n - 1 - i
            e = d["models"][m]
            val, (lo, hi) = e["macro_f1"], e["ci95"]
            col = MODEL_COLOR[m]
            sim = d["sim_to_real"][m]["sim"] if m in HEADS else None
            if sim is not None:
                ax.plot([sim, sim], [y - 0.24, y + 0.24], color=MUTED, lw=1.4, solid_capstyle="butt", zorder=2)
            if hi > lo:
                ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="round", zorder=3)
            ax.plot([val], [y], "o", ms=6.5, mfc=col, mec=SURFACE, mew=1.3, zorder=4)
            ax.text(lo - 0.014, y, q(val), ha="right", va="center", fontsize=7.5, color=INK)
            data.append([v, m, q(val, 6), q(lo, 6), q(hi, 6), "" if sim is None else q(sim, 6)])
        h1 = d["hypotheses"]["H1"]
        real, simm = h1["real_macro_f1_mean"], h1["sim_macro_f1_mean"]
        yb = n - 1 + 0.50
        ax.plot([real, real, simm, simm], [yb - 0.13, yb, yb, yb - 0.13], color=INK2, lw=0.7, zorder=2)
        glo, ghi = h1["gap_ci95_sim_fixed"]
        ax.text(simm, yb + 0.08, "sim-to-real gap %s %s: H1 %s" % (q(h1["gap"]), ci_txt(glo, ghi), h1["verdict"]),
                ha="right", va="bottom", fontsize=7.2, color=INK2)
        ax.set_title(title)
        ax.xaxis.set_major_locator(FixedLocator([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "%.1f" % x))
        ax.set_xlabel("Macro-F1 on the 150 real Kat_1 crops (= concrete F1)")
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([MODEL_NAME[m] for m in reversed(rows)])
    handles = [Line2D([0], [0], color=INK2, lw=1.6, marker="o", ms=6, mfc=INK2, mec=SURFACE, mew=1.2),
               Line2D([0], [0], color=MUTED, lw=0, marker="|", ms=10, mew=1.4)]
    labels = ["Seed mean (VLM, constant: one run), 95% interval over the 50 columns",
              "Same head on held-out simulator crops (3-class macro-F1)"]
    fig_legend(fig, handles, labels, y=0.0, ncol=2)
    save(fig, "kat1_results")
    write_csv(FIGDATA / "kat1_results.csv", ["variant", "model", "macro_f1", "ci95_lo", "ci95_hi",
                                             "sim_validation_macro_f1"], data)


# ------------------------------------------------------------------------------------------------ F2
def not_concrete_rows(D, set_name):
    out = []
    S = D["summary"]["sets"][set_name]
    for m in MODELS:
        rec = S["models"][m]
        n_ans = rec["n_scored_crops_per_seed"] * len(rec["seeds"])
        cnt = rec["predicted_counts_summed_over_seeds"]
        shares = [cnt[k] / n_ans for k, _, _ in CLASSES]
        total = rec["false_alarm_share"]
        if abs(sum(shares) - total) > 1e-12:
            WARNINGS.append("%s %s: class shares do not sum to the false-alarm share" % (set_name, m))
        lo, hi = rec["false_alarm_share_ci95"]
        out.append({"model": m, "n_answers": n_ans, "counts": [cnt[k] for k, _, _ in CLASSES], "shares": shares,
                    "total": total, "lo": lo, "hi": hi, "per_seed": rec["false_alarm_share_per_seed"],
                    "concrete": cnt["concrete"]})
    return out


def fig_kat1_not_concrete(plt, D):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, FuncFormatter
    rows = MODELS
    n = len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    fig.subplots_adjust(left=0.175, right=0.975, top=0.88, bottom=0.27, wspace=0.09)
    sets = [("registered_noise", "Registered decision: three classes"),
            ("restricted_noise", "Restricted decision: formwork or concrete only")]
    data = []
    for ax, (sk, title) in zip(axes, sets):
        style_x(ax)
        ax.set_xlim(0.0, 0.86)
        ax.set_ylim(-0.6, n - 0.4)
        xp, _ = per_pt(ax)
        gap = 1.5 * xp                                     # the 2 px surface gap between stacked segments
        for i, r in enumerate(not_concrete_rows(D, sk)):
            y = n - 1 - i
            segs = [(s, col) for s, (_, _, col) in zip(r["shares"], CLASSES) if s > 0]
            x0 = 0.0
            for j, (s, col) in enumerate(segs):
                a = x0 + (gap / 2.0 if j > 0 else 0.0)
                b = x0 + s - (gap / 2.0 if j < len(segs) - 1 else 0.0)
                hbar(ax, y, a, b, 0.46, col, round_end=(j == len(segs) - 1))
                x0 += s
            if r["hi"] > r["lo"]:
                ax.plot([r["lo"], r["hi"]], [y, y], color=INK, lw=0.9, zorder=6, solid_capstyle="butt")
                for xe in (r["lo"], r["hi"]):
                    ax.plot([xe, xe], [y - 0.12, y + 0.12], color=INK, lw=0.9, zorder=6, solid_capstyle="butt")
            ax.text(max(r["hi"], r["total"]) + 0.016, y, pct(r["total"]), ha="left", va="center", fontsize=7.5,
                    color=INK)
            data.append([sk, r["model"], r["n_answers"]] + r["counts"] + [q(r["total"], 6), q(r["lo"], 6),
                                                                          q(r["hi"], 6)])
        ax.set_title(title)
        ax.xaxis.set_major_locator(FixedLocator([0.0, 0.2, 0.4, 0.6, 0.8]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "%d%%" % round(100 * x)))
        ax.set_xlabel("Share of crop answers that are not 'concrete'")
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([MODEL_NAME[m] for m in reversed(rows)])
    handles = [Patch(facecolor=col, edgecolor="none") for _, _, col in CLASSES]
    labels = [lab for _, lab, _ in CLASSES]
    labels[-1] += " (none occurred)"
    handles.append(Line2D([0], [0], color=INK, lw=0.9, marker="|", ms=6, mew=0.9))
    labels.append("95% interval of the total")
    fig_legend(fig, handles, labels, y=0.0, ncol=4)
    save(fig, "kat1_not_concrete")
    write_csv(FIGDATA / "kat1_not_concrete.csv",
              ["set", "model", "n_answers", "starter_bars", "formwork", "no_valid_answer", "share_not_concrete",
               "ci95_lo", "ci95_hi"], data)


# ------------------------------------------------------------------------------------------------ F3
def fig_twin_fidelity(plt, D):
    from matplotlib.ticker import FixedLocator, FuncFormatter
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.45), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.175, right=0.985, top=0.86, bottom=0.25, wspace=0.10)
    nt = len(TWINS)
    data = []
    for ax, m in zip(axes, COMPARED):
        style_x(ax)
        ax.set_xlim(-0.27, 0.27)
        ax.set_ylim(-0.6, nt - 0.4)
        ax.axvline(0.0, color=INK2, lw=0.8, zorder=1)
        col = MODEL_COLOR[m]
        for j, tv in enumerate(TWINS):
            tf = D["twin"]["noise"][tv]["secondary"]["twin_fidelity"]
            r = tf["real_minus_twin"][m]
            y = nt - 1 - j
            lo, hi = r["ci95"]
            if hi > lo:
                ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="round", zorder=3)
            ax.plot([r["value"]], [y], "o", ms=6, mfc=col, mec=SURFACE, mew=1.2, zorder=4)
            data.append([tv, m, tf["viewpoints"]["n_shared_viewpoints"], tf["data"]["n_scored_columns"],
                         q(r["value"], 6), q(lo, 6), q(hi, 6), q(r["real_on_shared"], 6), q(r["twin_on_shared"], 6)])
        ax.set_title(MODEL_NAME[m])
        ax.xaxis.set_major_locator(FixedLocator([-0.2, 0.0, 0.2]))
        ax.xaxis.set_minor_locator(FixedLocator([-0.1, 0.1]))
        ax.grid(axis="x", which="minor", color=GRID, lw=0.6)
        ax.tick_params(axis="x", which="minor", length=0)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if abs(x) < 1e-9 else um("%+.1f" % x)))
    labels = []
    for tv in TWINS:
        tf = D["twin"]["noise"][tv]["secondary"]["twin_fidelity"]
        labels.append("%s\n%d viewpoints" % (TWIN_SHORT[tv], tf["viewpoints"]["n_shared_viewpoints"]))
    axes[0].set_yticks(range(nt))
    axes[0].set_yticklabels(list(reversed(labels)), fontsize=7.6, linespacing=1.15)
    x_mid = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2.0
    fig.text(x_mid, 0.115, "Real − twin macro-F1 on the shared viewpoints (Kat_1, localizer noise; dot: seed "
                           "mean, VLM one run; line: 95% interval)", ha="center", va="center", fontsize=8.0,
             color=INK2)
    fig.text(x_mid, 0.035, "Below 0: the model scores higher on the twin render than on the real crop",
             ha="center", va="center", fontsize=7.5, color=INK2)
    save(fig, "twin_fidelity")
    write_csv(FIGDATA / "twin_fidelity.csv",
              ["twin", "model", "n_shared_viewpoints", "n_columns", "real_minus_twin", "ci95_lo", "ci95_hi",
               "real_on_shared", "twin_on_shared"], data)


# ------------------------------------------------------------------------------------------------ F4
def fig_twin_psnr(plt, D):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.175, right=0.985, top=0.865, bottom=0.33, wspace=0.07)
    nt = len(TWINS)
    data = []
    for ax, floor in zip(axes, ("Kat_1", "Kat_2")):
        fc = FLOOR_CODE[floor]
        style_x(ax)
        ax.set_xlim(12.5, 31.2)
        ax.set_ylim(-0.6, nt - 0.4)
        ne = nt_ = None
        for j, tv in enumerate(TWINS):
            f = D["diag"][tv]["floors"][fc]
            e, t = f["eval_split_psnr_db"], f["test_view_psnr_db_at_eval_size_1280x720"]
            ne, nt_ = e["n"], t["n"]
            y = nt - 1 - j
            ax.plot([e["p10"], e["p90"]], [y + 0.17] * 2, color=MUTED, lw=1.5, solid_capstyle="round", zorder=2)
            ax.plot([e["median"]], [y + 0.17], "o", ms=5.4, mfc=SURFACE, mec=MUTED, mew=1.5, zorder=3)
            ax.plot([t["p10"], t["p90"]], [y - 0.17] * 2, color=ACCENT, lw=1.5, solid_capstyle="round", zorder=2)
            ax.plot([t["median"]], [y - 0.17], "o", ms=6.6, mfc=ACCENT, mec=SURFACE, mew=1.2, zorder=3)
            drop = e["median"] - t["median"]
            ax.text(max(e["p90"], t["p90"]) + 0.35, y, um("-%s dB" % q(drop, 1)), ha="left", va="center",
                    fontsize=7.5, color=INK)
            for cond, s in (("interpolation", e), ("robot_viewpoint", t)):
                data.append([tv, floor, cond, s["n"], q(s["median"], 4), q(s["p10"], 4), q(s["p90"], 4)])
        ax.set_title("%s: %d interpolation, %d robot-viewpoint frames" % (floor, ne, nt_))
        ax.xaxis.set_major_locator(FixedLocator([14, 16, 18, 20, 22, 24, 26, 28, 30]))
        ax.set_xlabel(u"Frame PSNR of the twin render (dB, both at 1280×720)")
    axes[0].set_yticks(range(nt))
    axes[0].set_yticklabels([TWIN_SHORT[tv] for tv in reversed(TWINS)])
    handles = [Line2D([0], [0], color=MUTED, lw=1.5, marker="o", ms=5.4, mfc=SURFACE, mec=MUTED, mew=1.5),
               Line2D([0], [0], color=ACCENT, lw=1.5, marker="o", ms=6.6, mfc=ACCENT, mec=SURFACE, mew=1.2)]
    labels = ["Interpolation: held-out frames between training frames (every 20th)",
              "Robot viewpoint: the walk frames used as tour test views"]
    fig_legend(fig, handles, labels, y=0.065, ncol=2)
    fig.text(0.5, 0.0, u"Dot: median; line: 10th–90th percentile; label: median drop. Label-free (no prediction "
             u"or label used).", ha="center", va="bottom", fontsize=7.2, color=INK2)
    save(fig, "twin_psnr")
    write_csv(FIGDATA / "twin_psnr.csv", ["twin", "floor", "condition", "n_frames", "median_db", "p10_db", "p90_db"],
              data)


# ------------------------------------------------------------------------------------------------ F5
def fig_kat1_inspection_map(plt, D):
    import matplotlib.colors as mcolors
    from matplotlib.colorbar import ColorbarBase
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.patches import Polygon as MPoly
    import croprule
    import site_geom as G
    for p in ("scripts/cmp728/site_geom.py", croprule.SHEET, G.PLAN_K3, G.DECLARED_S4A):
        track(ROOT / p)
    slab = G.slab_outline("Kat_1")
    cores, holes = G.core_walls(), G.openings()
    els = G.elements()
    tours = D["tours"]["floors"]["Kat_1"]["tours"]
    tour_keys = sorted(tours, key=lambda k: tours[k]["tour"])
    unreachable = sorted({cid for t in tours.values() for cid, c in t["columns"].items() if c["status"] != "captured"})
    captured = sorted({cid for t in tours.values() for cid, c in t["columns"].items() if c["status"] == "captured"})
    if len(unreachable) != 1 or len(captured) != 50:
        WARNINGS.append("Kat_1 tours: %d unreachable, %d captured targets" % (len(unreachable), len(captured)))
    answers = kat1_element_answers("noise")
    reg = D["summary"]["sets"]["registered_noise"]["models"]
    for m in COMPARED:
        tot = [sum(a[0] for a in answers[m].values()), sum(a[1] for a in answers[m].values())]
        expect("F5 share concrete %s" % m, tot[0] / tot[1], reg[m]["share_predicted_concrete"], 1e-12)
        if set(answers[m]) != set(captured):
            WARNINGS.append("F5 %s: answered columns differ from the captured ones" % m)
    trajs = []
    for k in range(3):
        z = np.load(track(REAL / ("traj_1d_tour%d.npz" % k)), allow_pickle=False)
        trajs.append((np.asarray(z["x"], float), np.asarray(z["y"], float)))

    def key_of(cid):
        return cid.split("_", 1)[1]

    # frame: slab bounds plus a 0.6 m margin; every axes box gets exactly the data aspect
    xmin, ymin = slab.min(0) - 0.6
    xmax, ymax = slab.max(0) + 0.6
    asp = (xmax - xmin) / (ymax - ymin)
    W, H = 7.0, 7.62
    fig = plt.figure(figsize=(W, H))

    def add_ax(left, top, width, height):
        return fig.add_axes([left / W, (H - top - height) / H, width / W, height / H])

    def plan(ax, light):
        ax.add_patch(MPoly(slab, closed=True, fc=PLANE, ec=AXIS, lw=0.8, zorder=1))
        for p in cores + holes:
            ax.add_patch(MPoly(p, closed=True, fc=GRID, ec="none", zorder=2))
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()

    # (a) the plan with the three tours
    map_w = 5.05
    axm = add_ax(0.0, 0.30, map_w, map_w / asp)
    plan(axm, False)
    for k, e in els.items():
        axm.add_patch(MPoly(e["corners"], closed=True, fc=INK, ec=INK, lw=0.3, zorder=4))
    for k, (x, y) in enumerate(trajs):
        axm.plot(x, y, color=TOUR_COLOR[k], lw=1.1, alpha=0.92, solid_joinstyle="round", solid_capstyle="round",
                 zorder=3)
    for k, (x, y) in enumerate(trajs):
        axm.plot([x[0]], [y[0]], "o", ms=6.5, mfc=TOUR_COLOR[k], mec=SURFACE, mew=1.3, zorder=6)
    for cid in unreachable:
        cx, cy = els[key_of(cid)]["center"]
        axm.plot([cx], [cy], "o", ms=13, mfc="none", mec=INK2, mew=1.0, zorder=7)
        axm.annotate("Unreachable target:\nno recorded view 2–6 m away", xy=(cx + 0.55, cy - 0.2),
                     xytext=(19.3, 23.0), ha="left", va="center", fontsize=7.0, color=INK2,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6, shrinkA=1.0, shrinkB=0.0), zorder=8)
    sb_x0, sb_y = xmax - 11.2, ymin + 0.75                     # 10 m scale bar, bottom right (outside the slab)
    axm.plot([sb_x0, sb_x0 + 10.0], [sb_y, sb_y], color=INK, lw=1.2, solid_capstyle="butt", zorder=8)
    for xe in (sb_x0, sb_x0 + 10.0):
        axm.plot([xe, xe], [sb_y - 0.25, sb_y + 0.25], color=INK, lw=1.0, zorder=8)
    axm.text(sb_x0 + 5.0, sb_y + 0.45, "10 m", ha="center", va="bottom", fontsize=7.2, color=INK)
    fig.text(0.0, 1.0 - 0.10 / H, "(a) Robot tours on the Kat_1 plan (BIM geometry)", ha="left", va="center",
             fontsize=8.5, weight="semibold", color=INK)
    # legend for (a) in its own axes at the right
    axl = add_ax(map_w + 0.12, 0.30, W - map_w - 0.12, map_w / asp)
    axl.set_axis_off()
    rs = D["robot"]["tours"]
    handles, labels = [], []
    for k, tk in enumerate(tour_keys):
        t = tours[tk]
        st = rs["1d_tour%d" % t["tour"]]
        handles.append(Line2D([0], [0], color=TOUR_COLOR[k], lw=1.4, marker="o", ms=6, mfc=TOUR_COLOR[k],
                              mec=SURFACE, mew=1.2))
        labels.append("Tour %d %s\n%s m in %s min" % (k + 1, TOUR_START[t["start"]["name"]], q(st["path_m"], 1),
                                                      q(st["duration_s"] / 60.0, 1)))
    handles += [Patch(facecolor=INK, edgecolor="none"), Patch(facecolor=GRID, edgecolor="none"),
                Line2D([0], [0], lw=0, marker="o", ms=10, mfc="none", mec=INK2, mew=1.0)]
    labels += ["Inspection target\n(51 vertical elements)", "Core wall or slab opening", "Unreachable target"]
    from matplotlib.legend_handler import HandlerTuple
    handles.insert(3, tuple(Line2D([0], [0], lw=0, marker="o", ms=5.5, mfc=c, mec=SURFACE, mew=1.0)
                            for c in TOUR_COLOR))
    labels.insert(3, "Tour starts")
    axl.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=7.0,
               handlelength=1.8, labelspacing=0.85, borderaxespad=0.0,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})

    # (b) small multiples: share of crop answers 'concrete' per element
    top_b = 0.30 + map_w / asp + 0.30
    fig.text(0.0, 1.0 - (top_b - 0.02) / H,
             "(b) Share of each element's crop answers that are 'concrete' (the user labelled every inspected "
             "element concrete)", ha="left", va="center", fontsize=8.5, weight="semibold", color=INK)
    cmap = mcolors.LinearSegmentedColormap.from_list("seq_blue", SEQ)
    norm = mcolors.Normalize(0.0, 1.0)
    sm_w = (W - 0.16) / 2.0
    sm_h = sm_w / asp
    data = []
    for idx, m in enumerate(COMPARED):
        r_, c_ = divmod(idx, 2)
        top = top_b + 0.42 + r_ * (sm_h + 0.36)
        ax = add_ax(c_ * (sm_w + 0.16), top, sm_w, sm_h)
        plan(ax, True)
        xs, ys, cs = [], [], []
        for cid in captured:
            n_c, n_a = answers[m][cid]
            cx, cy = els[key_of(cid)]["center"]
            xs.append(cx)
            ys.append(cy)
            cs.append(cmap(norm(n_c / n_a)))
            data.append([m, key_of(cid), q(cx, 3), q(cy, 3), "inspected", n_c, n_a, q(n_c / n_a, 6)])
        ax.scatter(xs, ys, s=6.6 ** 2, c=cs, edgecolors=SURFACE, linewidths=0.8, zorder=5)
        for cid in unreachable:
            cx, cy = els[key_of(cid)]["center"]
            ax.scatter([cx], [cy], s=6.6 ** 2, facecolors="none", edgecolors=MUTED, linewidths=1.1, zorder=5)
            data.append([m, key_of(cid), q(cx, 3), q(cy, 3), "unreachable", 0, 0, ""])
        r_all = reg[m]["share_predicted_concrete"]
        ax.set_title("%s: %s of answers 'concrete'" % (MODEL_NAME[m], pct(r_all)), fontsize=8.0, loc="left",
                     pad=3.0)
    # colour bar and the unreachable key
    cb_top = top_b + 0.42 + 2 * sm_h + 0.36 + 0.06
    cax = add_ax(0.55, cb_top, 2.9, 0.10)
    cb = ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal", ticks=[0, 0.25, 0.5, 0.75, 1.0])
    cb.ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.2, color=INK2)
    cb.outline.set_edgecolor(AXIS)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(length=2.0, width=0.6, color=AXIS)
    cb.set_label("Share of the element's crop answers that are 'concrete'\n(heads: 3 tours × 3 seeds; VLM: 3 "
                 "tours; localizer-noise crops)", fontsize=7.2, color=INK2, labelpad=3)
    kax = add_ax(3.95, cb_top - 0.06, 3.0, 0.24)
    kax.set_axis_off()
    kax.legend([Line2D([0], [0], lw=0, marker="o", ms=6.6, mfc="none", mec=MUTED, mew=1.1)],
               ["Unreachable target (no crop, not scored)"], loc="center left", frameon=False, fontsize=7.2,
               handlelength=1.2, borderaxespad=0.0)
    save(fig, "kat1_inspection_map")
    write_csv(FIGDATA / "kat1_inspection_map.csv",
              ["model", "element", "x_m", "y_m", "status", "n_concrete_answers", "n_answers", "share_concrete"], data)


# ------------------------------------------------------------------------------------------------ F6
def fig_sim_samples(plt, man, picks):
    from PIL import Image
    img_w = 1.04
    img_h = img_w * 768.0 / 576.0
    left, col_gap, grp_gap, row_gap, head = 0.40, 0.045, 0.20, 0.07, 0.46
    W = left + 2 * (3 * img_w + 2 * col_gap) + grp_gap + 0.02
    H = head + 3 * img_h + 2 * row_gap + 0.03
    fig = plt.figure(figsize=(W, H))
    data = []
    for r, (cls, cls_name) in enumerate(SIM_CLASSES):
        top = head + r * (img_h + row_gap)
        fig.text(0.17 / W, 1.0 - (top + img_h / 2.0) / H, cls_name, rotation=90, ha="center", va="center",
                 fontsize=8.5, weight="semibold", color=INK)
        for s, sid in enumerate(picks[cls]):
            for a, (arm, arm_name) in enumerate(ARMS):
                row = man[arm][sid]
                p = ROOT / row["img"]
                if sha(p) != row["sha256"]:
                    raise SystemExit("sha256 mismatch: %s" % rel(p))
                track(p)
                x0 = left + s * (3 * img_w + 2 * col_gap + grp_gap) + a * (img_w + col_gap)
                ax = fig.add_axes([x0 / W, (H - top - img_h) / H, img_w / W, img_h / H])
                ax.imshow(np.asarray(Image.open(p).convert("RGB")), interpolation="lanczos")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color(AXIS)
                    sp.set_linewidth(0.5)
                if r == 0:
                    ax.set_title(arm_name, fontsize=8.0, weight="normal", color=INK, loc="center", pad=3.0)
                data.append([cls, s + 1, sid, arm, row["split"], row["label"], row["vis_frac"], row["occluded_by"]])
    for s in range(2):
        xc = left + s * (3 * img_w + 2 * col_gap + grp_gap) + (3 * img_w + 2 * col_gap) / 2.0
        fig.text(xc / W, 1.0 - 0.12 / H, "Pose-matched sample %d (one pose, three arms)" % (s + 1), ha="center",
                 va="center", fontsize=8.5, weight="semibold", color=INK)
        x0 = left + s * (3 * img_w + 2 * col_gap + grp_gap)
        fig.add_artist(plt.Line2D([x0 / W, (x0 + 3 * img_w + 2 * col_gap) / W], [1.0 - 0.22 / H] * 2, color=AXIS,
                                  lw=0.6))
    save(fig, "sim_samples")
    write_csv(FIGDATA / "sim_samples.csv", ["class", "sample", "sample_id", "arm", "split", "label", "vis_frac",
                                            "occluded_by"], data)


# ------------------------------------------------------------------------------------------------ tables
def md_table(header, rows):
    def cell(s):
        return str(s).replace("|", "\\|")
    out = ["| " + " | ".join(cell(h) for h in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(cell(c) for c in r) + " |")
    return "\n".join(out)


def tex_escape(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$", ">": r"$>$",
           "<": r"$<$"}
    s = "".join(rep.get(ch, ch) for ch in s)
    s = s.replace("'concrete'", "`concrete'").replace("'not concrete'", "`not concrete'")
    s = s.replace(MINUS, "$-$").replace("–", "--").replace("×", r"$\times$").replace("≥", r"$\geq$")
    s = s.replace("≤", r"$\leq$").replace("·", r"$\cdot$").replace("°", r"$^\circ$")
    s = s.replace("±", r"$\pm$").replace("—", "---")
    return s


def tex_table(caption, label, colspec, header_lines, body, notes, size=r"\footnotesize"):
    """A table float. The tabular is set in box 0 and scaled down to \\linewidth only when it is wider than the
    text (any template: one or two columns); it is never scaled up."""
    out = ["% Generated by scripts/cmp728/course_figures.py; needs \\usepackage{booktabs} and \\usepackage{graphicx}.",
           r"\begin{table}[tbp]", r"\centering", size, r"\setlength{\tabcolsep}{4pt}",
           r"\caption{%s}" % caption, r"\label{%s}" % label, r"\sbox0{\begin{tabular}{%s}" % colspec, r"\toprule"]
    out += header_lines
    out.append(r"\midrule")
    out += body
    out += [r"\bottomrule", r"\end{tabular}}%",
            r"\ifdim\wd0>\linewidth\resizebox{\linewidth}{!}{\usebox0}\else\usebox0\fi"]
    if notes:
        out.append(r"\par\smallskip\parbox{\linewidth}{\scriptsize %s}" % notes)
    out.append(r"\end{table}")
    return "\n".join(out)


def table_results(D):
    sc, rs, S = D["score"], D["restricted"], D["summary"]["sets"]
    # ---- A: macro-F1
    head_a = ["Model", "Seeds", "Registered, primary (noise)", "Per seed (noise)", "Registered, sensitivity (zero)",
              "Restricted decision (noise)", "Restricted decision (zero)"]
    rows_md, body_a = [], []
    for m in MODELS:
        cells, cis = [], []
        for doc in (sc["noise"], sc["zero"], rs["noise"], rs["zero"]):
            e = doc["models"][m]
            cells.append(q(e["macro_f1"]))
            cis.append(ci_txt(*e["ci95"]))
        seeds = sc["noise"]["models"][m]["seeds"]
        per = ", ".join(q(sc["noise"]["models"][m]["per_seed"][str(s)]) for s in seeds) if len(seeds) > 1 else "—"
        nseed = str(len(seeds)) if m != "constant_concrete" else "—"
        rows_md.append([MODEL_NAME[m], nseed, "%s %s" % (cells[0], cis[0]), per, "%s %s" % (cells[1], cis[1]),
                        "%s %s" % (cells[2], cis[2]), "%s %s" % (cells[3], cis[3])])
        body_a.append(r"%s & %s & %s & %s & %s & %s & %s \\" % (tex_escape(MODEL_NAME[m]), nseed.replace("—", "--"),
                      cells[0], per.replace("—", "--"), cells[1], cells[2], cells[3]))
        body_a.append(r" & & {\scriptsize %s} & & {\scriptsize %s} & {\scriptsize %s} & {\scriptsize %s} \\[2pt]"
                      % (cis[0], cis[1], cis[2], cis[3]))
    notes_a = ("Kat_1 course test with the user's labels: 50 scored columns and 150 crops per variant (one crop per "
               "column and tour; the 51st target was unreachable in all three tours). Every scored column is labelled "
               "concrete, so macro-F1 equals the concrete F1, 2r/(1+r), with r the share of crops answered 'concrete'; "
               "the constant 'concrete' baseline scores 1 by construction and is at or above every model. Values are "
               "seed means (heads: training seeds 0, 1, 2; VLM: one run at temperature 0) with 95% percentile "
               "intervals from a bootstrap over the 50 columns (B = 10,000, seed 0). The intervals cover column "
               "sampling only (one floor, one day); training-seed variance is not in them (see the per-seed values). "
               "Primary: crops cut at the localizer's noisy pose; sensitivity: zero pose noise. Restricted decision: "
               "the heads' answer limited to formwork or concrete, the states declared possible on these floors "
               "(registered secondary analysis, designed after the development results, registered before the "
               "user's labels existed); the VLM and the constant are unchanged.")
    # ---- B: hypotheses and paired differences
    def gap_cell(doc):
        h = doc["hypotheses"]["H1"]
        return q(h["gap"]), ci_txt(*h["gap_ci95_sim_fixed"])

    def diff_cell(doc, key):
        e = doc["differences"][key]
        return sgn(e["value"]), ci_txt(*e["ci95"], signed=True)

    docs_b = [sc["noise"], sc["zero"], rs["noise"], rs["zero"]]
    head_b = ["Quantity", "Registered, primary (noise)", "Registered, sensitivity (zero)",
              "Restricted, noise (secondary reading)", "Restricted, zero (secondary reading)"]
    lines_b = []
    lines_b.append(("Plain on held-out simulator crops (three-class macro-F1)",
                    [(q(d["hypotheses"]["H1"]["sim_macro_f1_mean"]), "") for d in docs_b]))
    lines_b.append(("Plain on real Kat_1 crops (macro-F1)",
                    [(q(d["models"]["plain"]["macro_f1"]), ci_txt(*d["models"]["plain"]["ci95"])) for d in docs_b]))
    lines_b.append((u"H1: plain's sim-to-real gap ≥ 0.20 (interval with the simulator term fixed)",
                    [gap_cell(d) for d in docs_b]))
    lines_b.append(("H1 verdict", [(sc["noise"]["hypotheses"]["H1"]["verdict"], ""),
                                   (sc["zero"]["hypotheses"]["H1"]["verdict"], ""),
                                   ("(%s)" % rs["noise"]["hypotheses"]["H1"]["verdict"], ""),
                                   ("(%s)" % rs["zero"]["hypotheses"]["H1"]["verdict"], "")]))
    lines_b.append((u"Clutter − plain", [diff_cell(d, "clutter-plain") for d in docs_b]))
    lines_b.append((u"Clutter − VLM", [diff_cell(d, "clutter-vlm_qwen25vl7b") for d in docs_b]))
    lines_b.append(("H2: clutter above plain and the VLM, both intervals above 0",
                    [(sc["noise"]["hypotheses"]["H2"]["verdict"], ""), (sc["zero"]["hypotheses"]["H2"]["verdict"], ""),
                     ("(%s)" % rs["noise"]["hypotheses"]["H2"]["verdict"], ""),
                     ("(%s)" % rs["zero"]["hypotheses"]["H2"]["verdict"], "")]))
    lines_b.append((u"Appearance − plain (outside H2)", [diff_cell(d, "appearance-plain") for d in docs_b]))
    lines_b.append((u"Clutter − appearance (outside H2)", [diff_cell(d, "clutter-appearance") for d in docs_b]))
    rows_b, body_b = [], []
    for name, cells in lines_b:
        rows_b.append([name] + [um(("%s %s" % c).strip()) for c in cells])
        body_b.append(r"%s & %s \\" % (tex_escape(name), " & ".join(tm(c[0]) for c in cells)))
        if any(c[1] for c in cells):
            body_b.append(r" & %s \\[2pt]" % " & ".join(r"{\scriptsize %s}" % tm(c[1]) if c[1] else "" for c in cells))
    notes_b = ("The verdicts are those of the registered analysis (primary and sensitivity). The restricted columns "
               "give the scorer's readings on the secondary prediction set only (in brackets where a verdict); they "
               "do not change the verdicts. "
               "H1 compares plain's three-class simulator macro-F1 with the one-class real value, so the whole real "
               "gap comes from false 'not concrete' answers; H2's paired differences compare false-alarm shares. "
               "Paired differences use the same column resamples for both models (95% percentile intervals, "
               "B = 10,000).")
    # ---- C: descriptive 'not concrete' answers
    head_c = ["Model", "Registered, noise: share [95%]", "Starter bars / formwork / no valid answer (noise)",
              "Registered, zero: share [95%]", "Restricted, noise: share [95%]", "Restricted, zero: share [95%]"]
    rows_c, body_c = [], []
    rn, rz = not_concrete_rows(D, "registered_noise"), not_concrete_rows(D, "registered_zero")
    xn, xz = not_concrete_rows(D, "restricted_noise"), not_concrete_rows(D, "restricted_zero")
    for a, b, c, d in zip(rn, rz, xn, xz):
        m = a["model"]

        def cell(r, extra=""):
            return pct(r["total"]), "[%s, %s]%s" % (q(100 * r["lo"], 1), q(100 * r["hi"], 1), extra)
        split = "%d / %d / %d of %d" % (a["counts"][0], a["counts"][1], a["counts"][2], a["n_answers"])
        cn, cz = cell(c, "; %d formwork" % c["counts"][1] if c["counts"][1] else ""), \
            cell(d, "; %d formwork" % d["counts"][1] if d["counts"][1] else "")
        an, az = cell(a), cell(b)
        rows_c.append([MODEL_NAME[m], "%s %s" % an, split, "%s %s" % az, "%s %s" % cn, "%s %s" % cz])
        cn_t, cz_t = cell(c), cell(d)                      # .tex: the formwork counts go to the note
        body_c.append(r"%s & %s & %s & %s & %s & %s \\" % (tex_escape(MODEL_NAME[m]), tex_escape(an[0]), split,
                      tex_escape(az[0]), tex_escape(cn_t[0]), tex_escape(cz_t[0])))
        body_c.append(r" & {\scriptsize %s} & & {\scriptsize %s} & {\scriptsize %s} & {\scriptsize %s} \\[2pt]"
                      % (tex_escape(an[1]), tex_escape(az[1]), tex_escape(cn_t[1]), tex_escape(cz_t[1])))
    heads_wrong = sum(sum(r["counts"]) for r in rn if r["model"] in HEADS)
    heads_sb = sum(r["counts"][0] for r in rn if r["model"] in HEADS)
    expect("heads' wrong answers", heads_wrong, 472, 0)
    expect("heads' starter_bars answers", heads_sb, 468, 0)
    fw = "; ".join("%s %d (zero %d)" % (MODEL_NAME[c["model"]], c["counts"][1], d["counts"][1])
                   for c, d in zip(xn, xz) if c["counts"][1] or d["counts"][1])
    notes_c = ("Descriptive and post hoc (declared before the first scoring with the user's labels); never a "
               "hypothesis test. Share of crop answers that are not 'concrete', which here are all false alarms, "
               "summed over seeds: 450 answers per head (150 crops × 3 seeds), 150 for the VLM and the constant. "
               "Interval: 95%% percentile interval over the scorer's own column resamples (B = 10,000, seed 0). Of "
               "the heads' %d wrong answers (noise), %d are starter bars. With one crop per column and tour, the "
               "floor-level progress error equals these shares. The restricted decision leaves only formwork "
               "answers (%s)." % (heads_wrong, heads_sb, fw))
    md = ["# Kat_1 course test: results tables", "",
          "Generated by `scripts/cmp728/course_figures.py` from the frozen scorer's outputs "
          "(`scores/final_kat1_*.json`) and the descriptive summary (`analysis/final_kat1_summary.json`). "
          "Course test with the user's labels, Kat_1 only. All numbers are observed in this project.", "",
          "## Table A. Macro-F1 per model (registered analyses and the restricted secondary analysis)", "",
          md_table(head_a, rows_md), "", notes_a, "",
          "## Table B. Registered hypotheses and paired differences", "",
          md_table(head_b, rows_b), "", notes_b, "",
          "## Table C. 'Not concrete' answers per model (descriptive)", "",
          md_table(head_c, rows_c), "", notes_c, ""]
    write_text(TAB / "results_kat1.md", um_safe("\n".join(md)))
    tex = [tex_table(r"Kat\_1 course test: macro-F1 per model, seed mean with 95\% column-bootstrap interval.",
                     "tab:kat1_results", "lcccccc",
                     [r" & & \multicolumn{3}{c}{Registered} & \multicolumn{2}{c}{Restricted decision} \\",
                      r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
                      r"Model & Seeds & Primary (noise) & Per seed (noise) & Sensitivity (zero) & Noise & Zero \\"],
                     body_a, tex_escape(notes_a)),
           "",
           tex_table(r"Kat\_1 course test: registered hypotheses and paired differences (95\% intervals).",
                     "tab:kat1_hypotheses", "p{4.6cm}cccc",
                     [r" & \multicolumn{2}{c}{Registered} & \multicolumn{2}{c}{Restricted (secondary reading)} \\",
                      r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
                      r"Quantity & Primary (noise) & Sensitivity (zero) & Noise & Zero \\"],
                     body_b, tex_escape(notes_b)),
           "",
           tex_table(r"Kat\_1 course test: share of crop answers that are not `concrete' (descriptive).",
                     "tab:kat1_not_concrete", "lccccc",
                     [r" & \multicolumn{3}{c}{Registered decision} & \multicolumn{2}{c}{Restricted decision} \\",
                      r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}",
                      r"Model & Noise & Starter bars / formwork / none & Zero & Noise & Zero \\"],
                     body_c, tex_escape(notes_c)), ""]
    write_text(TAB / "results_kat1.tex", "\n".join(tex))


def um_safe(text: str) -> str:
    """Unicode minus for negative numbers in markdown table cells only (a '-' directly before a digit that follows
    '[', a space, '(' or the cell start); hyphens in words and table rules are left alone."""
    import re
    return re.sub(r"(?<=[\[\s(,])-(?=\d)", MINUS, text)


def table_twins(D):
    head_a = ["Twin", "What changes", "Floor", "Training frames", "Interpolation median [p10, p90] (n)",
              "Robot viewpoint median [p10, p90] (n)", "Drop", "Robot viewpoint, native resolution: median; share "
              u"≥ 20 dB"]
    rows_a, body_a = [], []
    drops = []
    for tv in TWINS:
        for floor in ("Kat_1", "Kat_2"):
            f = D["diag"][tv]["floors"][FLOOR_CODE[floor]]
            e, t, tn = f["eval_split_psnr_db"], f["test_view_psnr_db_at_eval_size_1280x720"], f["test_view_psnr_db"]
            drop = e["median"] - t["median"]
            drops.append(drop)
            ecell = "%s [%s, %s] (%d)" % (q(e["median"], 2), q(e["p10"], 2), q(e["p90"], 2), e["n"])
            tcell = "%s [%s, %s] (%d)" % (q(t["median"], 2), q(t["p10"], 2), q(t["p90"], 2), t["n"])
            ncell = "%s; %s" % (q(tn["median"], 2), q(f["test_share_pass_20db"], 3))
            rows_a.append([TWIN_SHORT[tv] if floor == "Kat_1" else "", TWIN_DESC[tv] if floor == "Kat_1" else "",
                           floor, str(f["n_train_frames"]), ecell, tcell, um("-" + q(drop, 2)), ncell])
            body_a.append(r"%s & %s & %d & %s & %s & %s & %s \\" % (
                tex_escape(TWIN_SHORT[tv]) if floor == "Kat_1" else "", tex_escape(floor), f["n_train_frames"],
                "%s {\\scriptsize [%s, %s]}" % (q(e["median"], 2), q(e["p10"], 2), q(e["p90"], 2)),
                "%s {\\scriptsize [%s, %s]}" % (q(t["median"], 2), q(t["p10"], 2), q(t["p90"], 2)),
                "$-$" + q(drop, 2), "%s; %s" % (q(tn["median"], 2), q(f["test_share_pass_20db"], 3))))
        body_a[-1] += "[3pt]"
    notes_a = ("Label-free: frame PSNR of each twin's renders against the real frames, in dB. Interpolation: "
               "Brush's held-out evaluation frames (every 20th frame of the training walk; n = 73 on Kat_1, 100 on "
               "Kat_2). Robot viewpoint: the walk frames used as the tours' test views, held out of training with "
               u"every frame within ±1 s (n = 81, 80), rendered at the same 1280x720 resolution as the "
               "interpolation frames; the drop is the difference of the medians (%s to %s dB over the four twins and "
               "two floors). The last column gives the test views at the frame's own resolution, as registered: the "
               "median and the share of frames at or above 20 dB (the gate for twin crops). Gaussian-splatting "
               "twins trained with Brush v0.3.0 (30,000 steps, the same flags for every version)."
               % (q(min(drops), 1), q(max(drops), 1)))
    head_b = ["Variant", "Twin", "Status", "Shared viewpoints (columns)", "Plain", "Appearance", "Clutter", "VLM"]
    rows_b = []
    for v, vname in (("noise", "Primary (noise)"), ("zero", "Sensitivity (zero)")):
        for tv in TWINS:
            tf = D["twin"][v][tv]["secondary"]["twin_fidelity"]
            cells = []
            for m in COMPARED:
                r = tf["real_minus_twin"][m]
                cells.append((sgn(r["value"]), ci_txt(*r["ci95"], signed=True)))
            nv = "%d (%d)" % (tf["viewpoints"]["n_shared_viewpoints"], tf["data"]["n_scored_columns"])
            rows_b.append([vname if tv == "v1" else "", TWIN_SHORT[tv], TWIN_STATUS[tv], nv] +
                          [um("%s %s" % c) for c in cells])
    notes_b = ("Kat_1, the user's labels. Real minus twin macro-F1 of each model on the viewpoints where both a real "
               "crop and a twin crop that passes the 20 dB gate exist (out of 150 real viewpoints), with 95% "
               "column-bootstrap intervals (B = 10,000). Below 0, the model scores higher on the twin render than on "
               "the real crop. v1 is the registered secondary analysis, v2 was registered to be reported next to "
               "v1, and v1f and v1f-s2 are descriptive. These viewpoints are part of the development data, so this "
               "is not an independent replication of the development pattern.")
    md = ["# Digital twins: tables", "",
          "Generated by `scripts/cmp728/course_figures.py` from `analysis/twin_*diag.json` (label-free) and "
          "`scores/final_kat1_*.json` (twin fidelity, Kat_1, user labels).", "",
          "## Table T1. Twin quality: interpolation versus robot viewpoints (label-free, both floors)", "",
          md_table(head_a, rows_a), "", notes_a, "",
          "## Table T2. Twin fidelity on Kat_1: real minus twin macro-F1", "",
          md_table(head_b, rows_b), "", notes_b, ""]
    write_text(TAB / "twins.md", um_safe("\n".join(md)))
    versions = " ".join("%s: %s." % (TWIN_SHORT[tv].split(" ")[0], TWIN_DESC[tv]) for tv in TWINS)
    body_b_tex = []
    for v, vname in (("noise", "Primary analysis (localizer noise)"), ("zero", "Sensitivity analysis (zero noise)")):
        body_b_tex.append(r"\multicolumn{6}{l}{\emph{%s}} \\" % vname)
        for tv in TWINS:
            tf = D["twin"][v][tv]["secondary"]["twin_fidelity"]
            cells = [(sgn(tf["real_minus_twin"][m]["value"]), ci_txt(*tf["real_minus_twin"][m]["ci95"], signed=True))
                     for m in COMPARED]
            body_b_tex.append(r"%s & %d (%d) & %s \\" % (tex_escape(TWIN_SHORT[tv]),
                              tf["viewpoints"]["n_shared_viewpoints"], tf["data"]["n_scored_columns"],
                              " & ".join(tm(c[0]) for c in cells)))
            body_b_tex.append(r" & & %s \\[2pt]" % " & ".join(r"{\scriptsize %s}" % tm(c[1]) for c in cells))
    tex = [tex_table("Twin quality (label-free): median frame PSNR in dB with the 10th and 90th percentiles.",
                     "tab:twin_psnr", "llccccc",
                     [r"Twin & Floor & Training & Interpolation & Robot viewpoint & Drop & Robot view, native: \\",
                      r" & & frames & median [p10, p90] & median [p10, p90] & (dB) & median; share $\geq$ 20 dB \\"],
                     body_a, tex_escape(versions + " " + notes_a)),
           "",
           tex_table(r"Twin fidelity on Kat\_1: real minus twin macro-F1 (95\% intervals).", "tab:twin_fidelity",
                     "lcrrrr", [r"Twin & Viewpoints & Plain & Appearance & Clutter & VLM \\",
                                r" & (columns) & & & & \\"], body_b_tex, tex_escape(notes_b)), ""]
    write_text(TAB / "twins.tex", "\n".join(tex))


def table_robot(D):
    rs, tours = D["robot"], D["tours"]
    head = ["Floor", "Tour", "Start", "Path (m)", "Duration (s)", "Turning in place (% of time)",
            "Targets captured", "Coverage", "Kinematic violations", "Collisions", "Min. clearance (m)"]
    rows, body = [], []
    walk = {}
    for floor in ("Kat_1", "Kat_2"):
        fc = FLOOR_CODE[floor]
        T = tours["floors"][floor]["tours"]
        keys = sorted(T, key=lambda k: T[k]["tour"])
        tot_p = tot_t = 0.0
        tot_v = tot_c = 0
        caps, covs, clr = [], [], []
        pos, head_d = [], []
        for k in keys:
            t = T[k]
            st = rs["tours"]["%s_tour%d" % (fc, t["tour"])]
            viol = sum(st["violations"].values())
            cnt = t["totals"]["status_counts"]
            cov = t["coverage"]["accepted_over_targets"]
            tot_p += st["path_m"]
            tot_t += st["duration_s"]
            tot_v += viol
            tot_c += st["collisions"]
            caps.append(cnt["captured"])
            covs.append(cov)
            clr.append(st["min_clearance_m"])
            for c in t["columns"].values():
                if c["status"] == "captured":
                    pos.append(c["pos_diff_m"])
                    head_d.append(c["head_diff_deg"])
            start = START_SHORT[t["start"]["name"]]
            row = [floor, str(t["tour"] + 1), start, q(st["path_m"], 1), q(st["duration_s"], 1),
                   q(100 * st["share_time_turning_in_place"], 1), "%d of %d" % (cnt["captured"],
                                                                                 t["totals"]["n_columns"]),
                   q(cov, 3), str(viol), str(st["collisions"]), q(st["min_clearance_m"], 3)]
            rows.append(row)
            body.append(" & ".join(tex_escape(c) for c in row) + r" \\")
        walk[floor] = (pos, head_d)
        row = [floor, "all", "", q(tot_p, 1), q(tot_t, 1), "", "%d of %d" % (sum(caps), 3 * 51),
               q(float(np.mean(covs)), 3), str(tot_v), str(tot_c), q(min(clr), 3)]
        rows.append(["**%s**" % c if c else c for c in row])
        body.append(" & ".join(r"\textbf{%s}" % tex_escape(c) if c else "" for c in row) + r" \\[3pt]")
    al = rs["all"]
    lim = rs["limits"]
    gaps = [t["reintegration_gap_cmd_next"]["xy_m"] for t in rs["tours"].values()]
    head2 = ["Quantity", "Limit", "Observed over all six tours"]
    rows2 = [[u"|v| (m/s)", u"≤ %s" % q(lim["v_max"], 1), q(al["max_abs_v"], 3)],
             [u"|ω| (rad/s)", u"≤ %s" % q(lim["omega_max"], 1), q(al["max_abs_omega"], 3)],
             [u"|dv/dt| (m/s²)", u"≤ %s" % q(lim["a_max"], 1), q(al["max_abs_dv_dt"], 3)],
             [u"|dω/dt| (rad/s²)", u"≤ %s" % q(lim["alpha_max"], 1), q(al["max_abs_domega_dt"], 3)],
             ["Constraint violations (count)", "0", str(al["violations"])],
             ["Clearance, robot centre to nearest obstacle (m)", u"> %s (robot radius)" % q(lim["radius"], 2),
              "min %s" % q(al["min_clearance_m"], 3)],
             ["Collisions", "0", str(al["collisions"])],
             ["Pose re-integrated from the logged commands: largest gap (m)", "", "%.1e" % max(gaps)],
             ["Path length, total (m)", "", q(al["path_m"], 1)],
             ["Driving time, total (s)", "", q(al["duration_s"], 1)]]
    for floor in ("Kat_1", "Kat_2"):
        pos, hd = walk[floor]
        rows2.append(["%s: reached pose to the nearest recorded walk frame (test image), distance (m)" % floor, "",
                      "median %s, max %s" % (q(float(np.median(pos)), 2), q(max(pos), 2))])
        rows2.append(["%s: same, heading difference (degrees)" % floor, "",
                      "median %s, max %s" % (q(float(np.median(hd)), 1), q(max(hd), 1))])
    notes = ("Label-free. Unicycle robot (x' = v cos psi, y' = v sin psi, psi' = omega) with A* planning on a 0.1 m "
             "grid, line-of-sight shortcuts and pure pursuit, simulated at dt = %s s on the BIM plan of each floor. "
             "Each floor has 51 targets and three tours from fixed starts: walk start = the walk's first usable "
             "pose; farthest pose = the usable walk pose farthest from it; central pose = the usable walk pose "
             "nearest the slab centroid. One target has no recorded walk view 2-6 m away on either floor, so it is "
             "unreachable by design and every tour captures 50 of 51 (coverage 0.980). Turning in place: share of "
             "time with v = 0 and omega != 0. Clearance: distance from the robot centre to the nearest obstacle "
             "(robot radius 0.30 m). The real test image of a reached pose is the recorded walk frame nearest to it."
             % q(lim["dt"], 2))
    md = ["# Robot tours: table", "",
          "Generated by `scripts/cmp728/course_figures.py` from `analysis/robot_stats.json` and `real/tours.json` "
          "(label-free; both floors).", "",
          "## Table R1. Tours per floor", "", md_table(head, rows), "",
          "## Table R2. Kinematic limits and what the logged trajectories show", "", md_table(head2, rows2), "",
          notes, ""]
    write_text(TAB / "robot.md", "\n".join(md))
    body2 = []
    for r in rows2:
        body2.append(r"%s & %s & %s \\" % (tex_escape(r[0]).replace("|", r"$|$").replace("ω", r"$\omega$")
                                          .replace("²", r"$^2$"), tex_escape(r[1]), tex_escape(r[2])))
    tex = [tex_table("Robot tours per floor (label-free).", "tab:robot_tours", "lllrrrcccrc",
                     [r"Floor & Tour & Start & Path & Time & Turning & Captured & Coverage & Violations & "
                      r"Collisions & Clearance \\",
                      r" & & & (m) & (s) & (\%) & & & & & (m) \\"], body, tex_escape(notes),
                     size=r"\scriptsize"),
           "",
           tex_table("Kinematic limits and the logged trajectories (all six tours).", "tab:robot_limits",
                     "p{7.2cm}ll", [r"Quantity & Limit & Observed \\"], body2, ""), ""]
    write_text(TAB / "robot.tex", "\n".join(tex))


# ------------------------------------------------------------------------------------------------ captions
def write_captions(D, picks):
    sc = D["score"]["noise"]
    tf = {tv: D["twin"]["noise"][tv]["secondary"]["twin_fidelity"] for tv in TWINS}
    nv = [tf[tv]["viewpoints"]["n_shared_viewpoints"] for tv in TWINS]
    ncol = [tf[tv]["data"]["n_scored_columns"] for tv in TWINS]
    drops = [D["diag"][tv]["floors"][fc]["eval_split_psnr_db"]["median"] -
             D["diag"][tv]["floors"][fc]["test_view_psnr_db_at_eval_size_1280x720"]["median"]
             for tv in TWINS for fc in ("1d", "2d")]
    reg = D["summary"]["sets"]["registered_noise"]["models"]
    h1 = sc["hypotheses"]["H1"]
    rn = not_concrete_rows(D, "registered_noise")
    heads_wrong = sum(sum(r["counts"]) for r in rn if r["model"] in HEADS)
    heads_sb = sum(r["counts"][0] for r in rn if r["model"] in HEADS)
    vlm_invalid = reg["vlm_qwen25vl7b"]["predicted_counts_summed_over_seeds"]["no_valid_prediction"]
    inv_txt = ("no invalid answer" if vlm_invalid == 0 else
               "%d invalid answer%s" % (vlm_invalid, "" if vlm_invalid == 1 else "s"))
    lim = D["robot"]["limits"]
    txt = [
        "# Figure captions (progress report)", "",
        "Generated by `scripts/cmp728/course_figures.py`. Each figure exists as PNG (300 dpi) and PDF; the plotted "
        "numbers are in `data/<name>.csv`. Plain / Appearance / Clutter are the frozen DINOv2 ViT-S/14 features "
        "with an MLP head trained on the plain, appearance-randomized and appearance + clutter simulator arms "
        "(three training seeds each); the VLM is Qwen2.5-VL 7B, zero-shot, temperature 0. All numbers are observed "
        "in this project.", "",
        "## kat1_results", "",
        "Kat_1 course test with the user's labels: macro-F1 per model (dot: mean over training seeds; line: 95%% "
        "percentile interval from a bootstrap over the 50 columns, B = 10,000). Left: primary analysis, crops cut "
        "at the localizer's noisy pose; right: sensitivity analysis with zero pose noise. Every scored column is "
        "labelled concrete, so macro-F1 equals the concrete F1, 2r/(1+r), with r the share of crops answered "
        "'concrete'; the constant 'concrete' baseline scores 1 by construction and is at or above every model. "
        "Grey ticks: the same head on held-out simulator crops (three-class macro-F1). The bracket gives plain's "
        "sim-to-real gap, the registered hypothesis H1 (threshold 0.20): %s %s, so H1 holds; H2 (clutter above "
        "plain and the VLM) does not hold. The intervals cover column sampling only; training-seed variance is not "
        "in them." % (q(h1["gap"]), ci_txt(*h1["gap_ci95_sim_fixed"])), "",
        "## kat1_not_concrete", "",
        "Share of crop answers that are not 'concrete' per model on Kat_1 (localizer-noise crops), split by the "
        "class answered; every such answer is a false alarm, because the user labelled every scored column "
        "concrete. Line: 95%% interval of the total over the scorer's column resamples. Left: the registered "
        "three-class decision; right: the registered secondary analysis that limits the heads' decision to formwork "
        "or concrete (the VLM and the constant are unchanged). Descriptive and post hoc (declared before the first "
        "scoring with the user's labels). 450 answers per head (150 crops × 3 seeds), 150 for the VLM and the "
        "constant. Of the heads' %d wrong answers, %d are starter bars; the VLM gave %s."
        % (heads_wrong, heads_sb, inv_txt), "",
        "## twin_fidelity", "",
        "Twin fidelity on Kat_1: real minus twin macro-F1 of each model on the viewpoints where both a real crop "
        "and a twin crop passing the 20 dB gate exist (%d to %d of the 150 viewpoints, on %d to %d of the 50 "
        "columns), for the four Gaussian-splatting twin versions (localizer-noise crops; line: 95%% "
        "column-bootstrap interval). Below 0, the model scores higher on the twin render than on the real crop: "
        "the twins flatter plain and clutter and penalize the VLM, and leave appearance about unchanged. v1: the "
        "original twin (registered secondary analysis); v2: clean twin with an exact holdout and an initial point "
        "cloud re-triangulated without the held-out frames; v1f: ablation with v2's holdout and filters but the "
        "original point cloud; v1f-s2: v1f with another random 600,000-point draw. v1f and v1f-s2 are descriptive. "
        "The viewpoints are part of the development data, so this is not an independent replication."
        % (min(nv), max(nv), min(ncol), max(ncol)), "",
        "## twin_psnr", "",
        "Label-free twin quality on both floors: frame PSNR of each twin version's renders against the real "
        "frames (dot: median; line: 10th-90th percentile). Grey: interpolation frames (Brush's held-out evaluation "
        "frames, every 20th frame of the training walk); green: robot viewpoints (the walk frames used as the "
        "tours' test views, held out of training), both rendered at 1280x720. The median drop from interpolation "
        "to robot viewpoints is %s to %s dB in every twin and on both floors: extrapolation to new viewpoints, not "
        "the holdout variant, is the twins' main limitation." % (q(min(drops), 1), q(max(drops), 1)), "",
        "## kat1_inspection_map", "",
        "(a) The Kat_1 plan from the BIM: slab outline, the 51 inspection targets (vertical elements), core walls "
        "and slab openings, and the paths of the three simulated robot tours (unicycle model, A* planning and pure "
        "pursuit, |v| ≤ %s m/s, |ω| ≤ %s rad/s), each from a different fixed start (dots). One target "
        "has no recorded walk view 2-6 m away and is unreachable in every tour, so each tour captures 50 of 51 "
        "targets. (b) For each inspected element, the share of its crop answers that are 'concrete' (heads: 3 tours "
        "× 3 seeds = 9 answers; VLM: 3; localizer-noise crops). The user labelled all 50 inspected elements "
        "concrete, so darker is better; overall shares: plain %s, appearance %s, clutter %s, VLM %s. The constant "
        "baseline (all 100%%) is not drawn." % (q(lim["v_max"], 1), q(lim["omega_max"], 1),
                                               pct(reg["plain"]["share_predicted_concrete"]),
                                       pct(reg["appearance"]["share_predicted_concrete"]),
                                       pct(reg["clutter"]["share_predicted_concrete"]),
                                       pct(reg["vlm_qwen25vl7b"]["share_predicted_concrete"])), "",
        "## sim_samples", "",
        "Simulator validation crops (576x768), pose-matched: each group of three shows one sampled camera pose "
        "rendered in the plain, appearance-randomized and appearance + clutter arms. Rows: the three classes. The "
        "samples were chosen by a fixed rule: per class, the two lowest sample ids of the validation split whose "
        "target is at least 80% visible in all three arms.", "",
        "Selected sample ids (for reproduction, not for the caption): " +
        "; ".join("%s %s" % (cls, ", ".join(picks[cls])) for cls, _ in SIM_CLASSES) + ".", ""]
    write_text(FIG / "captions.md", "\n".join(txt))


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    plt = mpl()
    import matplotlib
    D = load_all()
    man, picks = sim_picks()
    fig_kat1_results(plt, D)
    fig_kat1_not_concrete(plt, D)
    fig_twin_fidelity(plt, D)
    fig_twin_psnr(plt, D)
    fig_kat1_inspection_map(plt, D)
    fig_sim_samples(plt, man, picks)
    table_results(D)
    table_twins(D)
    table_robot(D)
    write_captions(D, picks)
    prov = {"what": "CMP 728 course package: figures and tables for the progress report",
            "script": rel(Path(__file__)), "script_sha256": sha(Path(__file__)),
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "matplotlib": matplotlib.__version__},
            "sim_samples": picks,
            "inputs": [{"path": p, "sha256": h} for p, h in sorted(INPUTS.items())],
            "outputs": [{"path": rel(p), "sha256": sha(p)} for p in sorted(set(OUTPUTS))],
            "warnings": WARNINGS}
    write_text(FIG / "provenance.json", json.dumps(prov, indent=1, ensure_ascii=False) + "\n")
    for p in sorted(set(OUTPUTS)):
        print("wrote", rel(p))
    if WARNINGS:
        print("WARNINGS:")
        for w in WARNINGS:
            print("  -", w)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
