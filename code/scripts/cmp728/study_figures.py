"""study_figures.py -- CMP 728: figures and a failure-mechanism table for the exploratory studies of 2026-11-29.

NEW file, written 2026-11-29 by a build agent. It reads finished result files only, each named explicitly (it never
lists a folder), and it never opens an image, a crop, a label file, a prediction file or anything held back. Every
study drawn here is EXPLORATORY and post hoc on Kat_1 (the user's labels; every scored column is concrete). Nothing
here is derived from Kat_2 labels or predictions, and nothing tests a registered hypothesis.

Inputs (under work/out/cmp728/ unless stated; figures/study_provenance.json gives the sha256 of each and the JSON
Pointer, RFC 6901, of every number used in a figure, a caption or the table):
  analysis/context_ablation.json    context masking of the heads' starter-bar answers (protocol Section 26)
  analysis/noise_sweep.json         localisation dose-response
  analysis/remedies.json            two simulator-trained remedies (tight masking, context swap)
  analysis/ext_seeds.json           training-seed variance of the heads (seeds 0-9)
  analysis/posthoc_kat1.json        multi-view fusion, soft phase prior, geometry check
  analysis/final_kat1_summary.json  registered Kat_1 test: descriptive 'not concrete' shares
  scores/final_kat1_{noise,zero}.json  registered Kat_1 test: the frozen scorer's outputs
  scripts/cmp728/course_figures.py  imported read-only: the validated model colours, names and plot style

Outputs (work/out/cmp728/package/):
  figures/study_{context_masking,localisation,remedies,seeds,soft_prior,fusion}.{png,pdf}   (PNG at 300 dpi)
  figures/data/study_<name>.csv     the plotted numbers (the table view of each figure)
  figures/study_captions.md, figures/study_provenance.json
  tables/failure_mechanisms.{md,tex}   (the .tex needs booktabs, tabularx and array)

Colour (dataviz skill, reference palette, light mode; the model colours of course_figures.py, re-validated with the
skill's scripts/validate_palette.js against the white figure surface #ffffff):
  plain #2a78d6, appearance #eb6834, clutter #1baf7a, VLM #eda100 (slots 1-4, fixed order, the same in every
  figure); constant baseline and reference marks grey #898781. Adjacent pairs PASS (worst CVD dE 9.1, normal-vision
  22.9); the first three slots also PASS all pairs (worst CVD dE 9.2). Contrast WARN for aqua (2.82) and yellow
  (2.17) -> relief: every series is named in text (row labels, group headers or end labels) and every figure has
  its CSV. All four colours share one panel only in study_localisation (lines, adjacent check), where every line
  has an end label and the VLM also a diamond marker. Ink #0b0b0b / #52514e / #898781, gridline #e1e0d9, axis
  #c3c2b7; text is always in ink, never in a series colour. Numbers use decimal half-up rounding.

CLI: CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 python -B scripts/cmp728/study_figures.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import course_figures as CF  # noqa: E402  (read-only: palette, names, plot style)

C = ROOT / "work" / "out" / "cmp728"
SCORES, ANALYSIS = C / "scores", C / "analysis"
PKG = C / "package"
FIG, TAB = PKG / "figures", PKG / "tables"
FIGDATA = FIG / "data"

# ------------------------------------------------------------------------------------------------ palette and names
SURFACE, INK, INK2, MUTED, GRID, AXIS = CF.SURFACE, CF.INK, CF.INK2, CF.MUTED, CF.GRID, CF.AXIS
MODEL_COLOR = dict(CF.MODEL_COLOR)
MODEL_NAME = dict(CF.MODEL_NAME)
SHORT = {"plain": "Plain", "appearance": "Appearance", "clutter": "Clutter", "vlm_qwen25vl7b": "VLM"}
HEADS = ["plain", "appearance", "clutter"]
MODELS4 = ["plain", "appearance", "clutter", "vlm_qwen25vl7b"]
MINUS = "−"
EXPECTED_COLORS = {"plain": "#2a78d6", "appearance": "#eb6834", "clutter": "#1baf7a", "vlm_qwen25vl7b": "#eda100"}

INPUTS: dict[str, str] = {}
OUTPUTS: dict[str, list[Path]] = {}
WARNINGS: list[str] = []
CHECKS: list[dict] = []
_ACTIVE: list | None = None          # the value collector of the figure or table row being built


# ------------------------------------------------------------------------------------------------ small helpers
def rel(p) -> str:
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


def pointer(keys) -> str:
    """RFC 6901 JSON Pointer of a key path ('~' -> '~0', '/' -> '~1')."""
    return "".join("/" + str(k).replace("~", "~0").replace("/", "~1") for k in keys)


class Doc:
    """One result file, loaded once and hashed. v() returns a value and records (path, key, value) in the active
    collector; raw() reads without recording (structure only)."""

    def __init__(self, p: Path):
        self.path = rel(track(p))
        self.data = json.loads(p.read_text(encoding="utf-8"))

    def raw(self, *keys):
        d = self.data
        for k in keys:
            d = d[k] if isinstance(d, dict) else d[int(k)]
        return d

    def v(self, *keys):
        val = self.raw(*keys)
        if _ACTIVE is not None:
            key = pointer(keys)
            if not any(r["path"] == self.path and r["key"] == key for r in _ACTIVE):
                _ACTIVE.append({"path": self.path, "key": key, "value": val})
        return val

    def mf1(self, *keys):
        """A seed-mean macro-F1 that is stored either as a number or as {'value', 'exact'}."""
        x = self.raw(*keys)
        return self.v(*keys, "value") if isinstance(x, dict) else self.v(*keys)


def collect(store: list):
    global _ACTIVE
    _ACTIVE = store
    return store


def q(x, nd: int = 3) -> str:
    """Decimal half-up rounding of a float (shortest repr first), plain ASCII."""
    d = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    s = format(d, "f")
    if s.startswith("-") and d == 0:
        s = s[1:]
    return s


def um(s: str) -> str:
    return s.replace("-", MINUS)


def f3(x, nd: int = 3) -> str:
    return um(q(x, nd))


def fs(x, nd: int = 3) -> str:
    s = q(x, nd)
    return um(s if s.startswith("-") or Decimal(s) == 0 else "+" + s)


def fci(pair, nd: int = 3, signed: bool = False) -> str:
    f = fs if signed else f3
    return "[%s, %s]" % (f(pair[0], nd), f(pair[1], nd))


def expect(name: str, got, want, tol: float = 5.01e-4):
    if abs(float(got) - float(want)) > tol:
        WARNINGS.append("%s: got %r, expected about %r" % (name, got, want))


def check(name: str, ok: bool, detail: str = ""):
    CHECKS.append({"check": name, "ok": bool(ok), "detail": detail})
    if not ok:
        WARNINGS.append("check failed: %s %s" % (name, detail))


def write_text(p: Path, text: str, group: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, p)
    OUTPUTS.setdefault(group, []).append(p)


def write_csv(name: str, header: list, rows: list):
    p = FIGDATA / ("%s.csv" % name)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, p)
    OUTPUTS.setdefault(name, []).append(p)


def c6(x) -> str:
    """CSV number: 6 decimals, half-up, ASCII minus."""
    return "" if x is None else q(x, 6)


# ------------------------------------------------------------------------------------------------ plot helpers
def style_y(ax):
    """Vertical chart: hairline solid horizontal grid, baseline in the axis grey, no left spine."""
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, colors=INK2, pad=3)
    ax.tick_params(axis="x", colors=INK2)


def share_axis(ax, which: str, ticks=(0.0, 0.2, 0.4, 0.6, 0.8)):
    from matplotlib.ticker import FixedLocator, FuncFormatter
    a = ax.xaxis if which == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(list(ticks)))
    a.set_major_formatter(FuncFormatter(lambda x, _: "0" if abs(x) < 1e-12 else "%.1f" % x))


def hdot(ax, y, val, lo, hi, color, ms=5.8, lw=1.6, hollow=False, marker="o", z=3):
    """Horizontal interval line (round caps) and the dot with a surface ring (hollow: surface fill). Not clipped,
    so a value at the axis end (a share of 0) is drawn whole."""
    if hi - lo > 1e-12:
        ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="round", zorder=z, clip_on=False)
    ax.plot([val], [y], marker, ms=ms, mfc=SURFACE if hollow else color, mec=color if hollow else SURFACE,
            mew=1.2, zorder=z + 1, clip_on=False)


def vdot(ax, x, val, lo, hi, color, ms=5.8, marker="o"):
    """Vertical whisker and dot (vertical charts), not clipped."""
    if hi - lo > 1e-12:
        ax.plot([x, x], [lo, hi], color=color, lw=1.1, solid_capstyle="round", zorder=2, clip_on=False)
    ax.plot([x], [val], marker, ms=ms, mfc=color, mec=SURFACE, mew=1.1, zorder=4, clip_on=False)


def vlabel(ax, x, y, text, dx_pt=6.0, ha="left", size=7.2, color=INK):
    ax.annotate(text, (x, y), xytext=(dx_pt if ha == "left" else -dx_pt, 0), textcoords="offset points",
                ha=ha, va="center", fontsize=size, color=color, annotation_clip=False)


def group_layout(groups, header_h=1.0, gap=0.42):
    """groups: [(group key, [row keys])] top to bottom. Returns row y {(g, r): y}, header y {g: y}, (ymin, ymax)."""
    y = 0.0
    pos, head = {}, {}
    last = 0.0
    for gk, rows in groups:
        head[gk] = y
        y -= header_h
        for rk in rows:
            pos[(gk, rk)] = y
            last = y
            y -= 1.0
        y -= gap
    return pos, head, (last - 0.62, 0.5)


def group_header(fig, ax, y, text, color, x_fig=0.004):
    """Group name in the left label column: a dot in the series colour beside text in ink."""
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(fig.transFigure, ax.transData)
    ax.plot([x_fig + 0.0075], [y], "o", ms=5.4, mfc=color, mec=SURFACE, mew=1.0, transform=tr, clip_on=False,
            zorder=6)
    ax.text(x_fig + 0.019, y, text, transform=tr, ha="left", va="center", fontsize=8.0, weight="semibold",
            color=INK, clip_on=False)


def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    png, pdf = FIG / (name + ".png"), FIG / (name + ".pdf")
    fig.savefig(png, dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.04, metadata={"Software": None})
    fig.savefig(pdf, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.04,
                metadata={"CreationDate": None, "Creator": None, "Producer": None})
    OUTPUTS.setdefault(name, []).extend([png, pdf])
    import matplotlib.pyplot as plt
    plt.close(fig)


def bottom_legend(fig, handles, labels, y=0.0, ncol=2, fontsize=7.4):
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False,
               fontsize=fontsize, handlelength=2.0, columnspacing=1.8, handletextpad=0.6, borderaxespad=0.0)


def ci_handle(color=INK2, marker="o", hollow=False):
    from matplotlib.lines import Line2D
    return Line2D([0], [0], color=color, lw=1.6, marker=marker, ms=5.6, mfc=SURFACE if hollow else color,
                  mec=color if hollow else SURFACE, mew=1.2)


def tick_handle(color, lw=1.4):
    from matplotlib.lines import Line2D
    return Line2D([0], [0], color=color, lw=0, marker="|", ms=10, mew=lw)


# ------------------------------------------------------------------------------------------------ inputs
def load_all() -> dict:
    D = {"ctx": Doc(ANALYSIS / "context_ablation.json"),
         "sweep": Doc(ANALYSIS / "noise_sweep.json"),
         "rem": Doc(ANALYSIS / "remedies.json"),
         "seeds": Doc(ANALYSIS / "ext_seeds.json"),
         "post": Doc(ANALYSIS / "posthoc_kat1.json"),
         "summary": Doc(ANALYSIS / "final_kat1_summary.json"),
         "score": {v: Doc(SCORES / ("final_kat1_%s.json" % v)) for v in ("noise", "zero")}}
    track(HERE / "course_figures.py")
    for m, col in EXPECTED_COLORS.items():
        check("model colour %s is the validated one" % m, MODEL_COLOR[m].lower() == col, MODEL_COLOR[m])
    # scope guards: Kat_1 only, the user's labels, every scored column concrete
    for v, d in D["score"].items():
        ok = (d.raw("development_only") is False and d.raw("label_source", "labeler") == "user"
              and d.raw("settings", "floors") == ["Kat_1"] and d.raw("data", "classes_present") == ["concrete"])
        check("final_kat1_%s.json is the Kat_1 course test with the user's one-class labels" % v, ok)
    check("noise_sweep scope is Kat_1", D["sweep"].raw("design", "floor") == "Kat_1")
    check("remedies scope is Kat_1 only", D["rem"].raw("scope", "floors_analysed") == ["Kat_1"])
    check("posthoc_kat1 scope is Kat_1", D["post"].raw("scope", "floor") == "Kat_1")
    check("ext_seeds scope is Kat_1", D["seeds"].raw("settings", "floor") == "Kat_1")
    check("context_ablation uses the user's Kat_1 labels", D["ctx"].raw("scope", "labels") == "user Kat_1 labels")
    return D


# ------------------------------------------------------------------------------------------------ F1 context masking
MODES = [("orig", "Unchanged"), ("reencode_only", "Re-encoded only"), ("elem_only", "Element only"),
         ("ctx_only", "Surroundings only")]
EXP_CTX = {("noise", "plain"): (0.596, 0.598, 0.551, 0.402), ("noise", "appearance"): (0.064, 0.062, 0.002, 0.109),
           ("noise", "clutter"): (0.380, 0.376, 0.116, 0.531), ("zero", "plain"): (0.609, 0.609, 0.573, 0.438),
           ("zero", "appearance"): (0.060, 0.060, 0.018, 0.147), ("zero", "clutter"): (0.384, 0.384, 0.136, 0.567)}


def fig_context_masking(plt, D) -> str:
    vals = collect([])
    CA = D["ctx"]
    groups = [(a, [m for m, _ in MODES]) for a in HEADS]
    pos, head, (y0, y1) = group_layout(groups)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.25), sharey=True)
    fig.subplots_adjust(left=0.165, right=0.975, top=0.925, bottom=0.175, wspace=0.07)
    sim_ref = {a: CA.v("primary", "C2", a, "pooled", "share") for a in HEADS}
    for a, want in zip(HEADS, (0.022, 0.084, 0.137)):
        expect("simulator surroundings-only share %s" % a, sim_ref[a], want)
    panels = [("noise", "Localisation-noise crops (primary)"), ("zero", "Zero-noise crops (box = true element box)")]
    rows = []
    for ax, (v, title) in zip(axes, panels):
        CF.style_x(ax)
        ax.set_xlim(0.0, 0.86)
        ax.set_ylim(y0, y1)
        for a in HEADS:
            col = MODEL_COLOR[a]
            for i, (mk, _) in enumerate(MODES):
                y = pos[(a, mk)]
                base = ("real_shares", v, "grey", a, "starter_bars_share", mk)
                val = CA.v(*base, "share")
                lo, hi = CA.v(*base, "ci95")
                n = CA.v(*base, "crops_per_seed") * len(CA.v(*base, "per_seed"))
                expect("context %s %s %s" % (v, a, mk), val, EXP_CTX[(v, a)][i])
                if mk == "ctx_only":
                    ax.plot([sim_ref[a]] * 2, [y - 0.30, y + 0.30], color=MUTED, lw=1.5, solid_capstyle="butt",
                            zorder=2)
                hdot(ax, y, val, lo, hi, col)
                vlabel(ax, max(hi, val), y, f3(val))
                rows.append([v, a, mk, n, c6(val), c6(lo), c6(hi), c6(sim_ref[a]) if mk == "ctx_only" else ""])
        ax.set_title(title)
        share_axis(ax, "x")
        ax.set_xlabel("Share of crop answers 'starter bars'")
    ys = [pos[(a, mk)] for a in HEADS for mk, _ in MODES]
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([name for _ in HEADS for _, name in MODES], fontsize=7.6, color=INK2)
    axes[0].tick_params(axis="y", pad=8)
    for a in HEADS:
        group_header(fig, axes[0], head[a], MODEL_NAME[a], MODEL_COLOR[a])
    bottom_legend(fig, [ci_handle(), tick_handle(MUTED)],
                  ["Seed mean; line: 95% interval over the 50 columns",
                   "Simulator concrete and formwork crops, surroundings only"], y=0.0, ncol=2)
    save(fig, "study_context_masking")
    write_csv("study_context_masking",
              ["variant", "model", "view", "n_answers", "starter_bars_share", "ci95_lo", "ci95_hi",
               "simulator_surroundings_only_share"], rows)

    # caption numbers
    pd = {}
    for v in ("noise", "zero"):
        for a in HEADS:
            for k in ("elem_only_minus_orig", "ctx_only_minus_orig", "reencode_only_minus_orig"):
                b = ("real_shares", v, "grey", a, "paired_differences", k)
                pd[(v, a, k)] = (CA.v(*b, "difference"), CA.v(*b, "ci95"))
    re_max = max(abs(pd[("noise", a, "reencode_only_minus_orig")][0]) for a in HEADS)
    re_max0 = max(abs(pd[("zero", a, "reencode_only_minus_orig")][0]) for a in HEADS)
    c1 = [CA.v("primary", "C1", a, "concrete_recall_elem_only", "share") for a in HEADS]
    thr = CA.v("primary", "C1", "plain", "threshold")
    for a in HEADS:
        check("grey-fill simulator check passes for %s" % a, CA.v("primary", "C1", a, "pass") is True)
    off = ("primary", "box_offset")
    n_off, n_tot = CA.v(*off, "n_some_true_box_outside_dilated_box"), CA.v(*off, "n")
    med_out = CA.v(*off, "true_outside_box_share_median")
    med_out_dil = CA.v(*off, "true_outside_dil_share_median")
    sh = lambda v, a, m: CA.v("real_shares", v, "grey", a, "starter_bars_share", m, "share")  # noqa: E731
    cap = (
        "Context masking of the heads' false starter-bar answers on Kat_1 (exploratory, post hoc; inference only, "
        "nothing retrained). Every Kat_1 test crop was shown to the frozen simulator-trained heads in four views: "
        "unchanged; re-encoded only (decoded and saved again as JPEG quality 90, a control of the encoding step that "
        "every masked crop goes through); element only (everything outside the element's box, grown by 2%% of the "
        "crop width, filled grey); and surroundings only (the box filled grey). Every scored Kat_1 column is "
        "labelled concrete, so every starter-bar answer is a false alarm. Dot: mean over the three registered "
        "training seeds; line: 95%% percentile interval over 10,000 resamples of the 50 columns (seed 0; a drawn "
        "column brings its three crops; paired across views). Left: crops at the localiser's noisy pose, the "
        "primary reading; the box follows the noisy pose, as the robot's would, so it can be off the element: a "
        "median %s of the element's true box lies outside the box and %s outside the grown box, and %d of %d crops "
        "have some of it outside the grown box. Right: zero-noise crops, whose box is the true element box (the "
        "clean geometric check). Grey tick: the same head's "
        "starter-bar share on its own simulator concrete and formwork validation crops with only the surroundings "
        "kept. Keeping only the element lowers clutter's share from %s to %s (paired difference %s %s; without "
        "noise %s %s) but not plain's (%s %s; without noise %s %s). With only the surroundings, clutter answers "
        "starter bars on %s of the real crops but on %s of its simulator concrete and formwork crops; plain falls "
        "to %s. The grey fill is not itself a starter-bar cue: on the simulator concrete crops with the element "
        "only, concrete recall is %s, %s and %s (plain, appearance, clutter; threshold %s). Re-encoding alone "
        "changes a share by at most %s (zero noise %s)."
        % (f3(med_out), f3(med_out_dil), n_off, n_tot, f3(sh("noise", "clutter", "orig")),
           f3(sh("noise", "clutter", "elem_only")),
           fs(pd[("noise", "clutter", "elem_only_minus_orig")][0]),
           fci(pd[("noise", "clutter", "elem_only_minus_orig")][1], signed=True),
           fs(pd[("zero", "clutter", "elem_only_minus_orig")][0]),
           fci(pd[("zero", "clutter", "elem_only_minus_orig")][1], signed=True),
           fs(pd[("noise", "plain", "elem_only_minus_orig")][0]),
           fci(pd[("noise", "plain", "elem_only_minus_orig")][1], signed=True),
           fs(pd[("zero", "plain", "elem_only_minus_orig")][0]),
           fci(pd[("zero", "plain", "elem_only_minus_orig")][1], signed=True),
           f3(sh("noise", "clutter", "ctx_only")), f3(sim_ref["clutter"]), f3(sh("noise", "plain", "ctx_only")),
           f3(c1[0]), f3(c1[1]), f3(c1[2]), q(thr, 2), f3(re_max), f3(re_max0)))
    D["_fig_values"]["study_context_masking"] = vals
    return cap


# ------------------------------------------------------------------------------------------------ F2 localisation
EXP_SWEEP = {"plain": (0.618, 0.604, 0.616, 0.611, 0.609), "appearance": (0.060, 0.064, 0.064, 0.058, 0.080),
             "clutter": (0.384, 0.380, 0.402, 0.378, 0.404), "vlm_qwen25vl7b": (0.007, 0.007, 0.013, 0.040, 0.153)}


def fig_localisation(plt, D) -> str:
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory
    vals = collect([])
    NS = D["sweep"]
    levels = NS.v("design", "levels")
    check("dose levels are 0, 1, 2, 4, 8", levels == [0, 1, 2, 4, 8], str(levels))
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    fig.subplots_adjust(left=0.085, right=0.91, top=0.865, bottom=0.315)
    style_y(ax)
    xs = np.arange(len(levels), dtype=float)
    dodge = {"plain": -0.075, "appearance": -0.025, "clutter": 0.025, "vlm_qwen25vl7b": 0.075}
    marker = {"plain": "o", "appearance": "o", "clutter": "o", "vlm_qwen25vl7b": "D"}
    msz = {"plain": 5.8, "appearance": 5.8, "clutter": 5.8, "vlm_qwen25vl7b": 5.0}
    ax.set_xlim(-0.45, len(levels) - 1 + 0.45)
    ax.set_ylim(0.0, 0.80)
    rows = []
    geo = {}
    for k in levels:
        g = ("geometry", "per_level", str(k))
        geo[k] = (NS.v(*g, "offset_xy_m", "median"), NS.v(*g, "offset_heading_deg", "median"))
    for k, wx, wh in zip(levels, (0.0, 0.055, 0.109, 0.218, 0.437), (0.0, 0.138, 0.276, 0.552, 1.104)):
        expect("median offset k=%d" % k, geo[k][0], wx)
        expect("median heading k=%d" % k, geo[k][1], wh)
    ends = {}
    for m in MODELS4:
        col = MODEL_COLOR[m]
        ys, los, his = [], [], []
        for i, k in enumerate(levels):
            b = ("outcomes", "registered", m, "per_level", str(k))
            check("sweep %s k=%d evaluated" % (m, k), NS.v(*b, "status") == "evaluated")
            val = NS.v(*b, "not_concrete_share")
            lo, hi = NS.v(*b, "not_concrete_ci95")
            sb = NS.v(*b, "starter_bars_share")
            expect("sweep %s k=%d" % (m, k), val, EXP_SWEEP[m][i])
            ys.append(val)
            los.append(lo)
            his.append(hi)
            rows.append([k, q(geo[k][0], 6), q(geo[k][1], 6), m, len(NS.v(*b, "seeds")), NS.v(*b, "n_crops_per_seed"),
                         c6(val), c6(lo), c6(hi), c6(sb)])
        x = xs + dodge[m]
        ax.plot(x, ys, color=col, lw=1.5, solid_joinstyle="round", solid_capstyle="round", zorder=3)
        for xi, val, lo, hi in zip(x, ys, los, his):
            vdot(ax, xi, val, lo, hi, col, ms=msz[m], marker=marker[m])
        ends[m] = ys[-1]
    for m in MODELS4:          # one aligned column of end labels, right of every whisker
        ax.annotate("%s %s" % (SHORT[m], f3(ends[m])), (xs[-1] + 0.16, ends[m]), ha="left", va="center",
                    fontsize=7.4, color=INK, annotation_clip=False)
    ax.set_xticks(xs)
    ax.set_xticklabels(["k = %d" % k for k in levels], fontsize=7.6, color=INK)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for x, k in zip(xs, levels):
        ax.text(x, -0.125, "%s m" % q(geo[k][0], 3) if k else "0 m", transform=tr, ha="center", va="top",
                fontsize=7.0, color=INK2)
        ax.text(x, -0.205, u"%s°" % q(geo[k][1], 2) if k else u"0°", transform=tr, ha="center",
                va="top", fontsize=7.0, color=INK2)
    share_axis(ax, "y")
    ax.set_ylabel("Share of crop answers not 'concrete'", fontsize=7.8)
    fig.text((ax.get_position().x0 + ax.get_position().x1) / 2.0, 0.015,
             "Crop pose offset: k × the registered localisation noise draws (k = 0: zero-noise crops; "
             "k = 1: the registered noise crops)\nBelow each k: median position and heading offset of the crop pose",
             ha="center", va="bottom", fontsize=7.2, color=INK2, linespacing=1.35)
    handles = [Line2D([0], [0], color=MODEL_COLOR[m], lw=1.5, marker=marker[m], ms=msz[m], mfc=MODEL_COLOR[m],
                      mec=SURFACE, mew=1.1) for m in MODELS4]
    labels = ["Plain", "Appearance", "Clutter", "VLM (one run)"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=((ax.get_position().x0 + ax.get_position().x1)
                                                                     / 2.0, 1.0), ncol=4, frameon=False,
               fontsize=7.5, handlelength=2.2, columnspacing=2.0, handletextpad=0.6, borderaxespad=0.0)
    save(fig, "study_localisation")
    write_csv("study_localisation",
              ["k", "median_offset_xy_m", "median_offset_heading_deg", "model", "n_seeds", "n_crops_per_seed",
               "not_concrete_share", "ci95_lo", "ci95_hi", "starter_bars_share"], rows)

    # caption numbers
    r = ("rules", "E1-a", "per_model")
    dk = {m: (NS.v(*r, m, "k8_minus_k1", "value"), NS.v(*r, m, "k8_minus_k1", "ci95")) for m in MODELS4}
    for m in HEADS:
        lo, hi = dk[m][1]
        check("heads flat: %s k8-k1 interval contains 0" % m, lo <= 0.0 <= hi, fci(dk[m][1], signed=True))
    eb = {m: (NS.v("rules", "E1-b", "per_arm", m, "of_which_starter_bars"),
              NS.v("rules", "E1-b", "per_arm", m, "extra_not_concrete")) for m in HEADS}
    fw8 = NS.v("outcomes", "registered", "vlm_qwen25vl7b", "per_level", "8", "predicted_counts_summed_over_seeds",
               "formwork")
    fw1 = NS.v("outcomes", "registered", "vlm_qwen25vl7b", "per_level", "1", "predicted_counts_summed_over_seeds",
               "formwork")
    cut8 = NS.v("geometry", "per_level", "8", "share_true_box_below_1")
    rp = [NS.v("outcomes", "restricted", "plain", "per_level", str(k), "not_concrete_share") for k in (1, 8)]
    ra = [NS.v("outcomes", "restricted", a, "per_level", str(k), "not_concrete_share") for a in ("appearance",
                                                                                                    "clutter")
          for k in levels]
    check("restricted appearance and clutter stay at 0 at every level", max(ra) == 0.0)
    vrt = [NS.v("vlm_runtime", "per_level", str(k), "status") for k in (2, 4, 8)]
    check("VLM evaluated with the registered runtime at k = 2, 4, 8", all(s == "evaluated" for s in vrt), str(vrt))
    v1 = NS.v("outcomes", "registered", "vlm_qwen25vl7b", "per_level", "1", "not_concrete_share")
    v8 = NS.v("outcomes", "registered", "vlm_qwen25vl7b", "per_level", "8", "not_concrete_share")
    cap = (
        "Localisation dose-response on Kat_1 (exploratory, post hoc). The 150 Kat_1 crops were cut again from the "
        "same frames with the crop pose offset by k times the registered localisation noise draws (common random "
        "numbers across levels; k = 0 reproduces the zero-noise crops and k = 1 the registered noise crops byte for "
        "byte). Only the crop window moves: the image is the frame taken at the true pose. The levels are drawn "
        "evenly spaced (each step after k = 1 doubles the offset); below each k: the median position and heading "
        "offset of the crop pose. Dot: mean over three training seeds (heads) or one run "
        "(VLM, diamond); line: 95%% percentile interval over 10,000 resamples of the 50 columns (seed 0; paired "
        "across levels). Every scored column is labelled concrete, so every not-concrete answer is a false alarm. "
        "The heads are flat: k = 8 minus k = 1 is %s %s (plain), %s %s (appearance) and %s %s (clutter), and every "
        "extra not-concrete answer of a head at k = 8 is starter bars (%d of %d, %d of %d, %d of %d). The VLM rises "
        "from %s to %s (%s %s); at k = 8 it answers formwork on %d of 150 crops (%d at k = 1). Losing the element "
        "can explain only part of the rise: at k = 8 only %s of the crops cut off part of the element's true box. "
        "With the decision restricted to formwork or concrete, plain goes from %s at k = 1 to %s at k = 8, and "
        "appearance and clutter stay at 0 at every level."
        % (fs(dk["plain"][0]), fci(dk["plain"][1], signed=True), fs(dk["appearance"][0]),
           fci(dk["appearance"][1], signed=True), fs(dk["clutter"][0]), fci(dk["clutter"][1], signed=True),
           eb["plain"][0], eb["plain"][1], eb["appearance"][0], eb["appearance"][1], eb["clutter"][0],
           eb["clutter"][1], f3(v1), f3(v8), fs(dk["vlm_qwen25vl7b"][0]),
           fci(dk["vlm_qwen25vl7b"][1], signed=True), fw8, fw1, f3(cut8), f3(rp[0]), f3(rp[1])))
    D["_fig_values"]["study_localisation"] = vals
    return cap


# ------------------------------------------------------------------------------------------------ F3 remedies
REMEDIES = [("registered", "Registered heads"), ("tight", "Tight masking"), ("swap", "Context swap")]
EXP_REM = {"registered": (0.604, 0.064, 0.380), "tight": (0.636, 0.000, 0.047), "swap": (0.538, 0.427, 0.171)}
EXP_REM_F1 = {"registered": (0.988, 0.977, 0.957), "tight": (1.000, 0.997, 0.993), "swap": (0.941, 0.853, 0.817)}


def fig_remedies(plt, D) -> str:
    from matplotlib.ticker import FixedLocator, FuncFormatter
    vals = collect([])
    RM = D["rem"]
    groups = [(a, [r for r, _ in REMEDIES]) for a in HEADS]
    pos, head, (y0, y1) = group_layout(groups)
    fig = plt.figure(figsize=(7.0, 3.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.55, 1.0], wspace=0.06, left=0.165, right=0.975, top=0.905,
                          bottom=0.195)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax)
    CF.style_x(ax)
    CF.style_x(ax2)
    ax.set_xlim(0.0, 0.86)
    ax2.set_xlim(0.70, 1.012)
    ax.set_ylim(y0, y1)
    thr = RM.v("simulator_validation", "tight", "plain", "E2_b", "threshold")
    for r in ("tight", "swap"):
        for a in HEADS:
            check("cost threshold %s %s is %s" % (r, a, thr),
                  RM.v("simulator_validation", r, a, "E2_b", "threshold") == thr)
    ax2.axvline(thr, color=INK2, lw=0.9, zorder=1)
    ax2.annotate("threshold %s" % q(thr, 2), (thr, head["plain"]), xytext=(-4, 0), textcoords="offset points",
                 ha="right", va="center", fontsize=7.0, color=INK2, annotation_clip=False)
    rows = []
    for a in HEADS:
        col = MODEL_COLOR[a]
        for i, (r, _) in enumerate(REMEDIES):
            y = pos[(a, r)]
            b = ("kat1_not_concrete_share", "noise", r, a)
            val = RM.v(*b, "share")
            lo, hi = RM.v(*b, "ci95")
            expect("remedy %s %s" % (r, a), val, EXP_REM[r][HEADS.index(a)])
            hdot(ax, y, val, lo, hi, col)
            vlabel(ax, max(hi, val), y, f3(val))
            f1 = RM.mf1("simulator_validation", r, a, "macro_f1_seed_mean")
            sel = RM.v("simulator_validation", r, a, "selection_set")
            expect("remedy sim F1 %s %s" % (r, a), f1, EXP_REM_F1[r][HEADS.index(a)])
            ax2.plot([f1], [y], "o", ms=5.8, mfc=col, mec=SURFACE, mew=1.2, zorder=4, clip_on=False)
            ax2.text(0.706, y, f3(f1), ha="left", va="center", fontsize=7.2, color=INK)
            if r == "registered":
                d = dlo = dhi = None
            else:
                pb = ("paired_differences", "noise", r, a)
                d = RM.v(*pb, "difference")
                dlo, dhi = RM.v(*pb, "ci95")
            rows.append([a, r, RM.v(*b, "crops_per_seed") * len(RM.v(*b, "per_seed")), c6(val), c6(lo), c6(hi),
                         c6(d), c6(dlo), c6(dhi), c6(f1), sel])
    share_axis(ax, "x")
    ax.set_xlabel("Share of the Kat_1 crop answers not 'concrete'")
    ax.set_title("Kat_1, localisation-noise crops")
    ax2.xaxis.set_major_locator(FixedLocator([0.7, 0.8, 0.9, 1.0]))
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "%.1f" % x))
    ax2.set_xlabel("Macro-F1, three classes")
    ax2.set_title("Simulator validation")
    plt.setp(ax2.get_yticklabels(), visible=False)
    ys = [pos[(a, r)] for a in HEADS for r, _ in REMEDIES]
    ax.set_yticks(ys)
    ax.set_yticklabels([name for _ in HEADS for _, name in REMEDIES], fontsize=7.6, color=INK2)
    ax.tick_params(axis="y", pad=8)
    for a in HEADS:
        group_header(fig, ax, head[a], MODEL_NAME[a], MODEL_COLOR[a])
    bottom_legend(fig, [ci_handle()], ["Mean over 3 training seeds; line: 95% interval over the 50 columns"],
                  y=0.0, ncol=1)
    save(fig, "study_remedies")
    write_csv("study_remedies",
              ["arm", "heads", "n_answers", "not_concrete_share", "ci95_lo", "ci95_hi", "minus_registered",
               "diff_ci95_lo", "diff_ci95_hi", "simulator_validation_macro_f1", "simulator_validation_set"], rows)

    pdif = {(r, a): (RM.v("paired_differences", "noise", r, a, "difference"),
                     RM.v("paired_differences", "noise", r, a, "ci95")) for r in ("tight", "swap") for a in HEADS}
    nk = RM.v("tight_mask_geometry_kat1", "noise", "n_some_true_box_outside_kept_region")
    nn = RM.v("tight_mask_geometry_kat1", "noise", "n")
    nz = RM.v("tight_mask_geometry_kat1", "zero", "n_some_true_box_outside_kept_region")
    zt = RM.v("kat1_not_concrete_share", "zero", "tight", "clutter", "share")
    zd = (RM.v("paired_differences", "zero", "tight", "clutter", "difference"),
          RM.v("paired_differences", "zero", "tight", "clutter", "ci95"))
    tf1 = RM.mf1("simulator_validation", "tight", "clutter", "macro_f1_seed_mean")
    for r in ("tight", "swap"):
        lo, hi = pdif[(r, "plain")][1]
        check("%s does not lower plain's share (interval contains 0)" % r, lo <= 0.0 <= hi)
    cap = (
        "Two remedies trained in the simulator (exploratory, post hoc; new heads, three seeds each, with the "
        "registered recipe). Tight masking greys out everything outside the element's grown box in every simulator "
        "crop and in the real test crops. Context swap gives every simulator crop the surroundings of a randomly "
        "paired crop of the same arm and split, whatever its class, and leaves the test crops unchanged. Left: share "
        "of the 150 Kat_1 crops (localisation noise) not answered concrete; every scored column is labelled concrete, "
        "so these are false alarms. Dot: mean over three seeds; line: 95%% percentile interval over 10,000 resamples "
        "of the 50 columns (seed 0). Right: simulator validation macro-F1 of the same heads (registered heads and "
        "context swap on the original validation crops, tight masking on the masked ones); vertical line: the %s cost "
        "threshold. Differences from the registered heads of the same arm (paired resamples): tight masking %s %s "
        "(plain), %s %s (appearance), %s %s (clutter); context swap %s %s, %s %s, %s %s. Tight masking removes most "
        "of clutter's false answers and keeps its simulator validation macro-F1 at %s (zero-noise crops: %s, "
        "difference %s %s); context swap removes part of them, but its appearance and clutter heads fall below %s on "
        "the simulator and its appearance heads give many more false answers. Neither remedy lowers plain's share "
        "(both intervals contain 0). With localisation noise, part "
        "of the element lies outside the region the tight mask keeps in %d of %d crops (%d without noise). Every "
        "context-swap training composite has a pasted-box seam that no test crop has."
        % (q(thr, 2), fs(pdif[("tight", "plain")][0]), fci(pdif[("tight", "plain")][1], signed=True),
           fs(pdif[("tight", "appearance")][0]), fci(pdif[("tight", "appearance")][1], signed=True),
           fs(pdif[("tight", "clutter")][0]), fci(pdif[("tight", "clutter")][1], signed=True),
           fs(pdif[("swap", "plain")][0]), fci(pdif[("swap", "plain")][1], signed=True),
           fs(pdif[("swap", "appearance")][0]), fci(pdif[("swap", "appearance")][1], signed=True),
           fs(pdif[("swap", "clutter")][0]), fci(pdif[("swap", "clutter")][1], signed=True),
           f3(tf1), f3(zt), fs(zd[0]), fci(zd[1], signed=True), q(thr, 2), nk, nn, nz))
    D["_fig_values"]["study_remedies"] = vals
    return cap


# ------------------------------------------------------------------------------------------------ F4 seeds
EXP_SEEDS = {("noise", "plain"): (0.660, 0.487, 0.667, 0.707, 0.613, 0.613, 0.627, 0.647, 0.527, 0.720),
             ("noise", "appearance"): (0.060, 0.060, 0.073, 0.033, 0.027, 0.080, 0.053, 0.020, 0.040, 0.080),
             ("noise", "clutter"): (0.580, 0.267, 0.293, 0.467, 0.227, 0.320, 0.427, 0.280, 0.273, 0.373),
             ("zero", "plain"): (0.693, 0.513, 0.647, 0.700, 0.627, 0.627, 0.660, 0.667, 0.560, 0.733),
             ("zero", "appearance"): (0.053, 0.053, 0.073, 0.033, 0.020, 0.087, 0.040, 0.020, 0.040, 0.033),
             ("zero", "clutter"): (0.613, 0.247, 0.293, 0.473, 0.207, 0.267, 0.420, 0.233, 0.233, 0.373)}


def swarm_levels(xs, dx):
    """Greedy beeswarm: in value order, each dot takes the first level (0, +1, -1, +2, ...) where no dot of the
    same level lies closer than dx along x."""
    order = np.argsort(np.asarray(xs), kind="stable")
    placed, out = [], [0] * len(xs)
    for i in order:
        for lev in (0, 1, -1, 2, -2, 3, -3, 4, -4):
            if all(abs(xs[i] - px) >= dx for px, pl in placed if pl == lev):
                placed.append((xs[i], lev))
                out[i] = lev
                break
    return out


def fig_seeds(plt, D) -> str:
    from matplotlib.lines import Line2D
    vals = collect([])
    ES = D["seeds"]
    reg = ES.v("settings", "registered_seeds")
    new = ES.v("settings", "new_seeds")
    seeds = list(reg) + list(new)
    check("seeds are 0-2 registered and 3-9 new", reg == [0, 1, 2] and new == list(range(3, 10)))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.9, bottom=0.27, wspace=0.07)
    panels = [("noise", "Localisation-noise crops (primary)"), ("zero", "Zero-noise crops")]
    ypos = {a: float(len(HEADS) - 1 - i) for i, a in enumerate(HEADS)}
    # open marker: ring of width 1.2 pt around a 5.0 pt path, visible diameter 6.2 pt; filled marker: 7.3 pt path
    # with a 1.1 pt surface ring, visible coloured disc 6.2 pt as well (the ring keeps it clear of the mean ticks)
    ms, mew_open, ms_fill, mew_fill = 5.0, 1.2, 7.3, 1.1
    rows = []
    for ax, (v, title) in zip(axes, panels):
        CF.style_x(ax)
        ax.set_xlim(0.0, 0.86)
        ax.set_ylim(-0.62, len(HEADS) - 1 + 0.62)
    for ax, (v, title) in zip(axes, panels):
        xp, yp = CF.per_pt(ax)
        for a in HEADS:
            col = MODEL_COLOR[a]
            y = ypos[a]
            base = ("variants", v, "arms", a)
            xs, regf = [], []
            for s in seeds:
                ps = base + ("per_seed", str(s))
                xs.append(ES.v(*ps, "not_concrete_share"))
                regf.append(ES.v(*ps, "registered"))
                rows.append([v, a, "seed", s, "yes" if regf[-1] else "no", c6(xs[-1]), "", "",
                             ES.v(*ps, "n_not_concrete"), ES.v(*ps, "n_scored_crops")])
            check("registered flags %s %s" % (v, a), regf == [s in reg for s in seeds])
            for s, x in zip(seeds, xs):
                expect("seed %s %s %d" % (v, a, s), x, EXP_SEEDS[(v, a)][s])
            m10 = ES.v(*base, "descriptive", "ten_seed_mean")
            m10ci = ES.v(*base, "descriptive", "ten_seed_mean_ci95")
            m3 = ES.v(*base, "descriptive", "registered_three_seed_mean")
            m3ci = ES.v(*base, "descriptive", "registered_three_seed_mean_ci95")
            rows.append([v, a, "ten_seed_mean", "0-9", "", c6(m10), c6(m10ci[0]), c6(m10ci[1]), "", ""])
            rows.append([v, a, "registered_three_seed_mean", "0-2", "yes", c6(m3), c6(m3ci[0]), c6(m3ci[1]), "", ""])
            ax.plot([m10, m10], [y - 0.42, y + 0.42], color=INK, lw=1.3, solid_capstyle="butt", zorder=2)
            ax.plot([m3, m3], [y - 0.42, y + 0.42], color=MUTED, lw=1.3, solid_capstyle="butt", zorder=2)
            levs = swarm_levels(xs, (ms + mew_open + 1.4) * xp)
            dy = (ms + mew_open + 1.2) * yp
            for x, lev, rg in zip(xs, levs, regf):
                if rg:
                    ax.plot([x], [y + lev * dy], "o", ms=ms_fill, mfc=col, mec=SURFACE, mew=mew_fill, zorder=4,
                            clip_on=False)
                else:
                    ax.plot([x], [y + lev * dy], "o", ms=ms, mfc=SURFACE, mec=col, mew=mew_open, zorder=3,
                            clip_on=False)
        ax.set_title(title)
        share_axis(ax, "x")
        ax.set_xlabel("Share of the 150 Kat_1 crop answers not 'concrete'")
    axes[0].set_yticks([ypos[a] for a in HEADS])
    axes[0].set_yticklabels([MODEL_NAME[a] for a in HEADS], fontsize=7.8, color=INK)
    handles = [Line2D([0], [0], lw=0, marker="o", ms=ms_fill, mfc=INK2, mec=SURFACE, mew=mew_fill),
               Line2D([0], [0], lw=0, marker="o", ms=ms, mfc=SURFACE, mec=INK2, mew=mew_open),
               tick_handle(INK, 1.3), tick_handle(MUTED, 1.3)]
    labels = ["Registered seeds 0–2", "Seeds 3–9 (added)", "Mean of the 10 seeds",
              "Mean of seeds 0–2 (reported)"]
    bottom_legend(fig, handles, labels, y=0.0, ncol=4)
    save(fig, "study_seeds")
    write_csv("study_seeds", ["variant", "arm", "row", "seed", "registered", "not_concrete_share", "ci95_lo",
                              "ci95_hi", "n_not_concrete", "n_scored_crops"], rows)

    s = {}
    for a in HEADS:
        sm = ("variants", "noise", "arms", a, "summary_seeds_0_9")
        s[a] = (ES.v(*sm, "min"), ES.v(*sm, "max"), ES.v(*sm, "median"))
    worst = ES.v("variants", "noise", "arms", "clutter", "summary_seeds_0_9", "seeds_at_max")
    check("registered clutter seed 0 is the worst of ten", worst == [0], str(worst))
    cm3 = ES.v("variants", "noise", "arms", "clutter", "descriptive", "registered_three_seed_mean")
    cm10 = ES.v("variants", "noise", "arms", "clutter", "descriptive", "ten_seed_mean")
    cm10ci = ES.v("variants", "noise", "arms", "clutter", "descriptive", "ten_seed_mean_ci95")
    rl = {(v, r): (ES.v("variants", v, "rules", r, "n_lower"), ES.v("variants", v, "rules", r, "n_pairs"))
          for v in ("noise", "zero") for r in ("E3-a", "E3-b")}
    det = ES.v("determinism", "training_bit_reproducible")
    cap = (
        "Training-seed variance of the heads on Kat_1 (exploratory, post hoc). Each dot is one training seed's share "
        "of the 150 Kat_1 crops not answered concrete (every scored column is labelled concrete, so these are false "
        "alarms). Filled: the registered seeds 0-2; open: seeds 3-9, trained for this study with the same code, "
        "features and hyperparameters; dots with nearly equal values are stacked. Black tick: mean of the ten "
        "seeds; grey tick: mean of the registered seeds 0-2, the reported value. Left: localisation-noise crops "
        "(primary); right: zero-noise crops. Clutter's seeds range from %s to %s (median %s); its registered seed 0 "
        "is the worst of the ten, so the registered three-seed mean %s lies above the ten-seed mean %s %s (95%% "
        "column-bootstrap interval). Plain ranges from %s to %s and appearance from %s to %s. Over the 100 pairs of "
        "seeds, appearance is lower than clutter in %d and clutter lower than plain in %d (zero-noise crops: %d and "
        "%d). Training is %s on this CPU (seed 0 retrained gives identical weights). The registered intervals cover "
        "column sampling only; this seed spread is not in them."
        % (f3(s["clutter"][0]), f3(s["clutter"][1]), f3(s["clutter"][2]), f3(cm3), f3(cm10), fci(cm10ci),
           f3(s["plain"][0]), f3(s["plain"][1]), f3(s["appearance"][0]), f3(s["appearance"][1]),
           rl[("noise", "E3-a")][0], rl[("noise", "E3-b")][0], rl[("zero", "E3-a")][0], rl[("zero", "E3-b")][0],
           "bit-reproducible" if det else "not bit-reproducible"))
    for key, (n_low, n_pairs) in rl.items():
        check("seed pairs %s counted over 100 pairs" % (key,), n_pairs == 100)
    D["_fig_values"]["study_seeds"] = vals
    return cap


# ------------------------------------------------------------------------------------------------ F5 soft prior
EPS_KEYS = ["0", "1/1000", "1/100", "3/100", "1/10", "1/3"]
EXP_EPS = {"plain": (0.033, 0.111, 0.280, 0.380, 0.496, 0.604), "appearance": (0.000, 0.000, 0.009, 0.016, 0.031,
                                                                                0.064),
           "clutter": (0.000, 0.093, 0.149, 0.204, 0.264, 0.380)}


def fig_soft_prior(plt, D) -> str:
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    vals = collect([])
    PH = D["post"]
    fig = plt.figure(figsize=(7.0, 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.85, 5.0], wspace=0.05, left=0.085, right=0.895, top=0.865,
                          bottom=0.255)
    ax0 = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1], sharey=ax0)
    for a_ in (ax0, ax):
        style_y(a_)
    ax0.set_xlim(-0.8, 0.8)
    ax.set_xscale("log")
    ax.set_xlim(5.6e-4, 0.52)
    ax0.set_ylim(0.0, 0.80)
    dodge0 = {"plain": -0.32, "appearance": 0.0, "clutter": 0.32}
    dodge = {"plain": 0.915, "appearance": 1.0, "clutter": 1.093}
    rows = []
    ends = {}
    for a in HEADS:
        col = MODEL_COLOR[a]
        ex, ey, elo, ehi = [], [], [], []
        for i, ek in enumerate(EPS_KEYS):
            b = ("E5", "noise", a, "by_eps", ek)
            eps = PH.v(*b, "eps")
            val = PH.v(*b, "not_concrete", "share")
            lo, hi = PH.v(*b, "not_concrete", "ci95")
            sb = PH.v(*b, "answers_summed_over_seeds", "starter_bars")
            expect("soft prior %s eps=%s" % (a, ek), val, EXP_EPS[a][i])
            rows.append([a, ek, c6(eps), c6(val), c6(lo), c6(hi), sb])
            if ek == "0":
                vdot(ax0, dodge0[a], val, lo, hi, col)
            else:
                ex.append(eps * dodge[a])
                ey.append(val)
                elo.append(lo)
                ehi.append(hi)
        ax.plot(ex, ey, color=col, lw=1.5, solid_joinstyle="round", solid_capstyle="round", zorder=3)
        for x, val, lo, hi in zip(ex, ey, elo, ehi):
            vdot(ax, x, val, lo, hi, col)
        ends[a] = (ex[-1], ey[-1])
        check("eps = 1/3 equals the registered decision for %s" % a,
              PH.v("E5", "noise", a, "by_eps", "1/3", "minus_registered", "difference") == 0.0)
    for a in HEADS:
        ax.annotate("%s %s" % (SHORT[a], f3(ends[a][1])), ends[a], xytext=(9, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7.4, color=INK, annotation_clip=False)
    ax0.xaxis.set_major_locator(FixedLocator([0.0]))
    ax0.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0"))
    ticks = [0.001, 0.01, 0.03, 0.1, 1.0 / 3.0]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "1/3" if abs(x - 1.0 / 3.0) < 1e-9 else
                                               ("%g" % x)))
    for a_ in (ax0, ax):
        a_.tick_params(axis="x", labelsize=7.6, colors=INK)
    plt.setp(ax.get_yticklabels(), visible=False)
    share_axis(ax0, "y")
    ax0.set_ylabel("Share of crop answers not 'concrete'", fontsize=7.8)
    ax0.annotate("restricted\ndecision", (0.0, 0.0), xycoords=("data", "axes fraction"), xytext=(0, -17),
                 textcoords="offset points", ha="center", va="top", fontsize=6.9, color=INK2, linespacing=1.0)
    ax.annotate("registered\ndecision", (1.0 / 3.0, 0.0), xycoords=("data", "axes fraction"), xytext=(0, -17),
                textcoords="offset points", ha="center", va="top", fontsize=6.9, color=INK2, linespacing=1.0)
    kw = dict(marker=[(-1, -1.6), (1, 1.6)], markersize=6, linestyle="none", color=AXIS, mec=AXIS, mew=0.9,
              clip_on=False, zorder=6)
    ax0.plot([1.0], [0.0], transform=ax0.transAxes, **kw)
    ax.plot([0.0], [0.0], transform=ax.transAxes, **kw)
    xm = (ax0.get_position().x0 + ax.get_position().x1) / 2.0
    fig.text(xm, 0.02, "Prior weight of 'starter bars' (log scale); formwork and concrete share the rest equally",
             ha="center", va="bottom", fontsize=7.6, color=INK2)
    handles = [Line2D([0], [0], color=MODEL_COLOR[a], lw=1.5, marker="o", ms=5.8, mfc=MODEL_COLOR[a], mec=SURFACE,
                      mew=1.1) for a in HEADS]
    fig.legend(handles, [MODEL_NAME[a] for a in HEADS], loc="upper center", bbox_to_anchor=(xm, 1.0), ncol=3,
               frameon=False, fontsize=7.5, handlelength=2.2, columnspacing=2.0, handletextpad=0.6,
               borderaxespad=0.0)
    save(fig, "study_soft_prior")
    stars = {}
    for a in HEADS:
        es = ("E5", "noise", a, "eps_star_of_registered_starter_bars_answers")
        stars[a] = (PH.v(*es, "median"), PH.v(*es, "n"))
    for r in rows:
        r.append(c6(stars[r[0]][0]))
    write_csv("study_soft_prior", ["arm", "eps", "eps_value", "not_concrete_share", "ci95_lo", "ci95_hi",
                                   "starter_bars_answers_summed_over_seeds", "median_eps_star"], rows)

    g = lambda a, k: (PH.v("E5", "noise", a, "by_eps", k, "not_concrete", "share"),  # noqa: E731
                      PH.v("E5", "noise", a, "by_eps", k, "not_concrete", "ci95"))
    cap = (
        "A soft phase prior on the heads' probabilities (exploratory, post hoc; frozen probabilities only; "
        "localisation-noise crops). Each head's class probabilities are multiplied by a prior that gives starter "
        "bars the weight eps and splits the rest equally between formwork and concrete, and the largest product is "
        "the answer. eps = 1/3 is the registered decision; eps = 0 is the restricted decision (formwork or concrete "
        "only), drawn separately at the left. Dot: mean over three training seeds; line: 95%% percentile interval "
        "over 10,000 resamples of the 50 columns (seed 0). Every scored column is labelled concrete, so every "
        "not-concrete answer is a false alarm. The share falls only gradually with eps: at eps = 0.01 plain still "
        "answers not concrete on %s %s of the crops and clutter on %s %s; at eps = 0.001, on %s and %s. Half of the "
        "starter-bar answers survive down to eps = %s (plain, %d answers) and %s (clutter, %d answers); for "
        "appearance's %d answers the median is %s. The false answers are confident: only the hard constraint "
        "(eps = 0) removes them: plain %s %s, appearance %s, clutter %s."
        % (f3(g("plain", "1/100")[0]), fci(g("plain", "1/100")[1]), f3(g("clutter", "1/100")[0]),
           fci(g("clutter", "1/100")[1]), f3(g("plain", "1/1000")[0]), f3(g("clutter", "1/1000")[0]),
           f3(stars["plain"][0]), stars["plain"][1], f3(stars["clutter"][0]), stars["clutter"][1],
           stars["appearance"][1], f3(stars["appearance"][0]), f3(g("plain", "0")[0]), fci(g("plain", "0")[1]),
           f3(g("appearance", "0")[0]), f3(g("clutter", "0")[0])))
    D["_fig_values"]["study_soft_prior"] = vals
    return cap


# ------------------------------------------------------------------------------------------------ F6 fusion
RULES = [("single", "Single view (crops)"), ("majority", "Majority vote"), ("mean_prob", "Mean probability"),
         ("most_confident", "Most confident view")]
EXP_FUS = {"plain": (0.604, 0.607, 0.620, 0.613), "appearance": (0.064, 0.073, 0.053, 0.053),
           "clutter": (0.380, 0.380, 0.387, 0.393), "vlm_qwen25vl7b": (0.007, 0.000)}


def fig_fusion(plt, D) -> str:
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter
    vals = collect([])
    PH = D["post"]
    rules_of = {m: [r for r, _ in RULES] if m in HEADS else ["single", "majority"] for m in MODELS4}
    for m in MODELS4:
        have = sorted(PH.raw("E4", "noise", "registered", m, "fusion").keys())
        check("fusion rules of %s" % m, have == sorted(r for r in rules_of[m] if r != "single"), str(have))
    groups = [(m, rules_of[m]) for m in MODELS4]
    pos, head, (y0, y1) = group_layout(groups)
    fig = plt.figure(figsize=(7.0, 4.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.35, 1.0], wspace=0.06, left=0.185, right=0.925, top=0.93,
                          bottom=0.15)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharey=ax)
    CF.style_x(ax)
    CF.style_x(ax2)
    ax.set_xlim(0.0, 0.86)
    ax2.set_xlim(-0.055, 0.055)
    ax.set_ylim(y0, y1)
    ax2.axvline(0.0, color=INK2, lw=0.9, zorder=1)
    rows = []
    diffs = []
    rname = dict(RULES)
    for m in MODELS4:
        col = MODEL_COLOR[m]
        base = ("E4", "noise", "registered", m)
        for i, r in enumerate(rules_of[m]):
            y = pos[(m, r)]
            if r == "single":
                rec = base + ("single_view",)
                d = dci = None
                ties = unan = indep = None
            else:
                fb = base + ("fusion", r)
                check("fusion rule %s %s is registered" % (m, r), PH.v(*fb, "registered") is True)
                rec = fb + ("column_level",)
                d = PH.v(*fb, "minus_single_view", "difference")
                dci = PH.v(*fb, "minus_single_view", "ci95")
                ties = PH.v(*fb, "ties", "summed_over_seeds")
                unan = PH.v(*fb, "unanimous_columns_share") if r == "majority" else None
                indep = PH.v(*fb, "independence_benchmark") if r == "majority" else None
                diffs.append((m, r, d, dci))
            val = PH.v(*rec, "share")
            lo, hi = PH.v(*rec, "ci95")
            expect("fusion %s %s" % (m, r), val, EXP_FUS[m][i])
            if indep is not None:      # drawn under the observed dot, so a coinciding observed value stays visible
                ax.plot([indep], [y], "D", ms=5.6, mfc=SURFACE, mec=MUTED, mew=1.2, zorder=2.5, clip_on=False)
            hdot(ax, y, val, lo, hi, col)
            vlabel(ax, max(hi, val), y, f3(val))
            if d is not None:
                hdot(ax2, y, d, dci[0], dci[1], col, ms=5.4, lw=1.5)
                ax2.annotate(fs(d), (1.0, y), xycoords=("axes fraction", "data"), xytext=(5, 0),
                             textcoords="offset points", ha="left", va="center", fontsize=7.2, color=INK,
                             annotation_clip=False)
            rows.append([m, r, "crop" if r == "single" else "column", c6(val), c6(lo), c6(hi), c6(d),
                         c6(dci[0]) if dci else "", c6(dci[1]) if dci else "", "" if ties is None else ties,
                         c6(unan), c6(indep)])
    share_axis(ax, "x")
    ax.set_xlabel("Share not 'concrete': crops (single view) or columns (fused)")
    ax.set_title("Kat_1, localisation-noise crops, three-class decision")
    ax2.xaxis.set_major_locator(FixedLocator([-0.04, 0.0, 0.04]))
    ax2.xaxis.set_minor_locator(FixedLocator([-0.02, 0.02]))
    ax2.grid(axis="x", which="minor", color=GRID, lw=0.6)
    ax2.tick_params(axis="x", which="minor", length=0)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if abs(x) < 1e-12 else um("%+.2f" % x)))
    ax2.set_xlabel("Paired difference")
    ax2.set_title("Fused minus single view")
    plt.setp(ax2.get_yticklabels(), visible=False)
    ys = [pos[(m, r)] for m in MODELS4 for r in rules_of[m]]
    ax.set_yticks(ys)
    ax.set_yticklabels([rname[r] for m in MODELS4 for r in rules_of[m]], fontsize=7.6, color=INK2)
    ax.tick_params(axis="y", pad=8)
    for m in MODELS4:
        group_header(fig, ax, head[m], MODEL_NAME[m] + (" · one run" if m not in HEADS else ""),
                     MODEL_COLOR[m])
    handles = [ci_handle(), Line2D([0], [0], lw=0, marker="D", ms=5.0, mfc=SURFACE, mec=MUTED, mew=1.2)]
    labels = ["Seed mean (VLM: one run); line: 95% interval over the 50 columns",
              "Majority vote expected if the three views were independent"]
    bottom_legend(fig, handles, labels, y=0.0, ncol=2)
    save(fig, "study_fusion")
    write_csv("study_fusion", ["model", "rule", "unit", "not_concrete_share", "ci95_lo", "ci95_hi",
                               "minus_single_view", "diff_ci95_lo", "diff_ci95_hi", "ties_summed_over_seeds",
                               "unanimous_columns_share", "independence_benchmark"], rows)

    all_zero_in = all(dci[0] <= 0.0 <= dci[1] for _, _, _, dci in diffs)
    check("every fused-minus-single interval contains 0", all_zero_in)
    big = max(diffs, key=lambda t: abs(t[2]))
    ties = sum(r[9] for r in rows if r[9] != "")
    check("no fusion ties", ties == 0, str(ties))
    one = PH.v("data", "noise", "distinct_frames_per_column", "1")
    ncol = PH.v("data", "noise", "n_columns")
    un = {m: PH.v("E4", "noise", "registered", m, "fusion", "majority", "unanimous_columns_share") for m in MODELS4}
    am = PH.v("E4", "noise", "registered", "appearance", "fusion", "majority", "column_level", "share")
    amci = PH.v("E4", "noise", "registered", "appearance", "fusion", "majority", "column_level", "ci95")
    ab = PH.v("E4", "noise", "registered", "appearance", "fusion", "majority", "independence_benchmark")
    umin, umax = min(un.values()), max(un.values())
    cap = (
        "Multi-view fusion of the three views of each Kat_1 column, one per robot tour (exploratory, post hoc; "
        "frozen predictions only; localisation-noise crops; registered three-class decision). Left: share of crops "
        "(single view) or of columns (fused decision) not answered concrete; every scored column is labelled "
        "concrete, so these are false alarms. Dot: mean over three training seeds (VLM: one run); line: 95%% "
        "percentile interval over 10,000 resamples of the 50 columns (seed 0). Open diamond: the majority-vote share "
        "expected if the three views were independent draws with the same answer distribution. Right: fused minus "
        "single view on the same resamples. Every difference has an interval containing 0; the largest is %s %s "
        "(%s, %s). The views are near-duplicates: %d of the %d columns have a single distinct frame, and %s to %s "
        "of the columns get the same answer from all three views. Appearance's majority vote gives %s %s where "
        "independent views would give %s, so its errors are tied to columns, not to views. The VLM gives no "
        "probabilities, so only its majority vote is shown. A majority tie would go to concrete when concrete is "
        "tied; no rule had a tie."
        % (fs(big[2]), fci(big[3], signed=True), SHORT[big[0]].lower() if big[0] in HEADS else "VLM",
           rname[big[1]].lower(), one, ncol, f3(umin), f3(umax), f3(am), fci(amci), f3(ab)))
    D["_fig_values"]["study_fusion"] = vals
    return cap


# ------------------------------------------------------------------------------------------------ table
class Row:
    """One table row: every printed number is read from a result file and recorded with its path and pointer."""

    def __init__(self, mechanism: str):
        self.mechanism = mechanism
        self.values: list = collect([])
        self.cells: dict = {}

    def _printed(self, doc, keys, text):
        key = pointer(keys)
        for r in self.values:
            if r["path"] == doc.path and r["key"] == key:
                r.setdefault("printed", [])
                if text not in r["printed"]:
                    r["printed"].append(text)

    def n(self, doc, *keys, nd=3, signed=False):
        x = doc.v(*keys)
        t = fs(x, nd) if signed else f3(x, nd)
        self._printed(doc, keys, t)
        return t

    def i(self, doc, *keys, nd=3, signed=False):
        pair = doc.v(*keys)
        t = fci(pair, nd, signed)
        self._printed(doc, keys, t)
        return t

    def k(self, doc, *keys):
        """An integer count, printed as is."""
        x = doc.v(*keys)
        self._printed(doc, keys, str(x))
        return str(x)

    def ni(self, doc, *keys, nd=3, signed=False):
        """'value [lo, hi]' from a record with share/ci95 or difference/ci95 or value/ci95 fields."""
        rec = doc.raw(*keys)
        vk = "share" if "share" in rec else ("difference" if "difference" in rec else "value")
        return "%s %s" % (self.n(doc, *keys, vk, nd=nd, signed=signed), self.i(doc, *keys, "ci95", nd=nd,
                                                                              signed=signed))


def mechanism_rows(D) -> list:
    CA, NS, RM, ES, PH, SU = D["ctx"], D["sweep"], D["rem"], D["seeds"], D["post"], D["summary"]
    SN, SZ = D["score"]["noise"], D["score"]["zero"]
    rows = []

    # 1 ------------------------------------------------------------------ material-appearance gap of the plain arm
    R = Row("Material-appearance gap of the plain arm")
    g = ("real_shares", "noise", "grey", "plain")
    z = ("real_shares", "zero", "grey", "plain")
    R.cells = {
        "models": "Plain (all three registered seeds); far smaller in the appearance arm",
        "evidence": (
            "Context masking (localisation noise): plain's starter-bar share is %s unchanged and %s with the "
            "element only; difference %s; without noise %s and %s. Tight masking in training and test leaves its "
            "not-concrete share at %s."
            % (R.ni(CA, *g, "starter_bars_share", "orig"), R.ni(CA, *g, "starter_bars_share", "elem_only"),
               R.ni(CA, *g, "paired_differences", "elem_only_minus_orig", signed=True),
               R.n(CA, *z, "starter_bars_share", "orig", "share"),
               R.n(CA, *z, "starter_bars_share", "elem_only", "share"),
               R.ni(RM, "kat1_not_concrete_share", "noise", "tight", "plain"))),
        "removes": (
            "Largely removed by appearance randomisation in the simulator: the appearance arm's not-concrete share "
            "is %s against plain's %s. Restricting the decision to formwork or concrete lowers plain to %s."
            % ("%s %s" % (R.n(SU, "sets", "registered_noise", "models", "appearance", "false_alarm_share"),
                          R.i(SU, "sets", "registered_noise", "models", "appearance", "false_alarm_share_ci95")),
               "%s %s" % (R.n(SU, "sets", "registered_noise", "models", "plain", "false_alarm_share"),
                          R.i(SU, "sets", "registered_noise", "models", "plain", "false_alarm_share_ci95")),
               "%s %s" % (R.n(SU, "sets", "restricted_noise", "models", "plain", "false_alarm_share"),
                          R.i(SU, "sets", "restricted_noise", "models", "plain", "false_alarm_share_ci95")))),
        "not_shown": (
            "Which property of the real concrete surface triggers the answers: no study changed the element's "
            "surface, and the appearance arm randomises palette, lighting and photometric settings together."),
    }
    check("plain: element only does not lower the share (interval contains 0)",
          CA.raw(*g, "paired_differences", "elem_only_minus_orig", "ci95")[0] <= 0.0
          <= CA.raw(*g, "paired_differences", "elem_only_minus_orig", "ci95")[1])
    rows.append(R)

    # 2 ------------------------------------------------------------------ context shortcut of the clutter arm
    R = Row("Context shortcut of the clutter arm")
    g = ("real_shares", "noise", "grey", "clutter")
    z = ("real_shares", "zero", "grey", "clutter")
    R.cells = {
        "models": "Clutter; appearance shows a small drop with localisation noise only",
        "evidence": (
            "Context masking (localisation noise): clutter's starter-bar share falls from %s unchanged to %s with "
            "the element only; difference %s (without noise %s). With the surroundings only it is %s on the real "
            "crops but %s on the simulator's own concrete and formwork surroundings."
            % (R.ni(CA, *g, "starter_bars_share", "orig"), R.ni(CA, *g, "starter_bars_share", "elem_only"),
               R.ni(CA, *g, "paired_differences", "elem_only_minus_orig", signed=True),
               R.ni(CA, *z, "paired_differences", "elem_only_minus_orig", signed=True),
               R.ni(CA, *g, "starter_bars_share", "ctx_only"), R.n(CA, "primary", "C2", "clutter", "pooled", "share"))),
        "removes": (
            "Tight masking in training and test: %s (difference %s) at a simulator validation macro-F1 of %s. "
            "Context swap removes part of it, %s, but its simulator macro-F1 falls to %s (threshold %s)."
            % (R.ni(RM, "kat1_not_concrete_share", "noise", "tight", "clutter"),
               R.ni(RM, "paired_differences", "noise", "tight", "clutter", signed=True),
               R.n(RM, "simulator_validation", "tight", "clutter", "macro_f1_seed_mean", "value"),
               R.ni(RM, "kat1_not_concrete_share", "noise", "swap", "clutter"),
               R.n(RM, "simulator_validation", "swap", "clutter", "macro_f1_seed_mean", "value"),
               R.n(RM, "simulator_validation", "swap", "clutter", "E2_b", "threshold", nd=2))),
        "not_shown": (
            "What in the real surroundings is the trigger. Their amount seems not to be: narrower elements, which "
            "leave more surroundings, do not draw more starter-bar answers (observational geometry check, width "
            "coefficient %s). Another floor: the registered two-floor comparison of the remedies waits for its "
            "labels."
            % ("%s %s" % (R.n(PH, "E7", "noise", "arms", "clutter", "coefficients", "width_share", "estimate", nd=2,
                              signed=True),
                          R.i(PH, "E7", "noise", "arms", "clutter", "coefficients", "width_share",
                              "ci95_converged_draws", nd=2, signed=True)))),
    }
    check("clutter: element only lowers the share (interval below 0)",
          CA.raw(*g, "paired_differences", "elem_only_minus_orig", "ci95")[1] < 0.0)
    check("geometry check: clutter width coefficient positive", PH.raw("E7", "noise", "arms", "clutter",
                                                                       "coefficients", "width_share",
                                                                       "estimate") > 0.0)
    check("remedies Kat_2 comparison not computed", RM.raw("kat2_confirmatory", "status").startswith("not computed"))
    rows.append(R)

    # 3 ------------------------------------------------------------------ confident errors
    R = Row("Confident errors (a soft prior is not enough)")
    e = lambda a, k: ("E5", "noise", a, "by_eps", k, "not_concrete")  # noqa: E731
    R.cells = {
        "models": "Plain and clutter (also appearance's few starter-bar answers)",
        "evidence": (
            "Soft phase prior: with the prior weight of starter bars lowered from 1/3 to 0.01 the not-concrete "
            "share is still %s (plain) and %s (clutter); at 0.001, %s and %s. Half of the starter-bar answers "
            "survive down to a weight of %s (plain) and %s (clutter)."
            % (R.ni(PH, *e("plain", "1/100")), R.ni(PH, *e("clutter", "1/100")),
               R.n(PH, *e("plain", "1/1000"), "share"), R.n(PH, *e("clutter", "1/1000"), "share"),
               R.n(PH, "E5", "noise", "plain", "eps_star_of_registered_starter_bars_answers", "median"),
               R.n(PH, "E5", "noise", "clutter", "eps_star_of_registered_starter_bars_answers", "median"))),
        "removes": (
            "Only the hard constraint (weight 0, the restricted decision): plain %s, appearance %s, clutter %s."
            % (R.ni(PH, *e("plain", "0")), R.n(PH, *e("appearance", "0"), "share"),
               R.n(PH, *e("clutter", "0"), "share"))),
        "not_shown": (
            "What the hard constraint costs when a ruled-out state is present: no Kat_1 column has one, so its "
            "recall cannot be measured here."),
    }
    rows.append(R)

    # 4 ------------------------------------------------------------------ correlated views
    R = Row("Correlated views (fusion does not help)")
    fb = lambda m, r: ("E4", "noise", "registered", m, "fusion", r)  # noqa: E731
    pairs = [(m, r) for m in HEADS for r in ("majority", "mean_prob", "most_confident")] + [("vlm_qwen25vl7b",
                                                                                         "majority")]
    big = max(pairs, key=lambda t: abs(PH.raw(*fb(*t), "minus_single_view", "difference")))
    check("largest fusion difference is plain, mean probability", big == ("plain", "mean_prob"), str(big))
    for t in pairs:
        lo, hi = PH.v(*fb(*t), "minus_single_view", "ci95")
        check("fusion interval contains 0: %s %s" % t, lo <= 0.0 <= hi)
    R.cells = {
        "models": "All four models (the three heads and the VLM)",
        "evidence": (
            "Multi-view fusion (localisation noise): every fused-minus-single-view difference has a 95%% interval "
            "containing 0; the largest is %s (plain, mean probability). Appearance's majority vote gives %s where "
            "independent views would give %s. %s of %s columns have a single distinct frame; %s (clutter) to %s "
            "(VLM) of the columns are unanimous."
            % (R.ni(PH, *fb("plain", "mean_prob"), "minus_single_view", signed=True),
               R.ni(PH, *fb("appearance", "majority"), "column_level"),
               R.n(PH, *fb("appearance", "majority"), "independence_benchmark"),
               R.k(PH, "data", "noise", "distinct_frames_per_column", "1"), R.k(PH, "data", "noise", "n_columns"),
               R.n(PH, *fb("clutter", "majority"), "unanimous_columns_share"),
               R.n(PH, *fb("vlm_qwen25vl7b", "majority"), "unanimous_columns_share"))),
        "removes": "Not removed by any of the three rules (majority vote, mean probability, most confident view).",
        "not_shown": (
            "Whether fusion helps with independent views: a column's three views come from one recorded walk, and "
            "its errors repeat across them."),
    }
    un = [PH.raw(*fb(m, "majority"), "unanimous_columns_share") for m in MODELS4]
    check("clutter and VLM bound the unanimous shares", min(un) == un[2] and max(un) == un[3], str(un))
    rows.append(R)

    # 5 ------------------------------------------------------------------ VLM sensitivity to crop placement
    R = Row("VLM sensitivity to crop placement")
    o = lambda m, k: ("outcomes", "registered", m, "per_level", str(k))  # noqa: E731
    hd = [NS.raw("rules", "E1-a", "per_model", m, "k8_minus_k1", "value") for m in HEADS]
    lo_m = HEADS[int(np.argmin(hd))]
    hi_m = HEADS[int(np.argmax(hd))]
    for m in HEADS:
        lo, hi = NS.v("rules", "E1-a", "per_model", m, "k8_minus_k1", "ci95")
        check("heads flat: %s" % m, lo <= 0.0 <= hi)
    R.cells = {
        "models": "The VLM (one run); the three heads are flat",
        "evidence": (
            "Localisation dose-response: the VLM's not-concrete share rises from %s at k = 1 to %s at k = 8 (median "
            "offset %s m, %s°); difference %s. At k = 8 it answers formwork on %s of 150 crops (%s at k = 1). "
            "The heads' k = 8 minus k = 1 differences run from %s (%s) to %s (%s), every interval containing 0."
            % (R.n(NS, *o("vlm_qwen25vl7b", 1), "not_concrete_share") + " " +
               R.i(NS, *o("vlm_qwen25vl7b", 1), "not_concrete_ci95"),
               R.n(NS, *o("vlm_qwen25vl7b", 8), "not_concrete_share") + " " +
               R.i(NS, *o("vlm_qwen25vl7b", 8), "not_concrete_ci95"),
               R.n(NS, "geometry", "per_level", "8", "offset_xy_m", "median"),
               R.n(NS, "geometry", "per_level", "8", "offset_heading_deg", "median", nd=2),
               R.ni(NS, "rules", "E1-a", "per_model", "vlm_qwen25vl7b", "k8_minus_k1", signed=True),
               R.k(NS, *o("vlm_qwen25vl7b", 8), "predicted_counts_summed_over_seeds", "formwork"),
               R.k(NS, *o("vlm_qwen25vl7b", 1), "predicted_counts_summed_over_seeds", "formwork"),
               R.n(NS, "rules", "E1-a", "per_model", lo_m, "k8_minus_k1", "value", signed=True), lo_m,
               R.n(NS, "rules", "E1-a", "per_model", hi_m, "k8_minus_k1", "value", signed=True), hi_m)),
        "removes": (
            "Keeping the localisation error near the registered level: %s at k = 0 and %s at k = 1; %s at k = 2 "
            "(twice the registered noise)."
            % (R.n(NS, *o("vlm_qwen25vl7b", 0), "not_concrete_share"),
               R.n(NS, *o("vlm_qwen25vl7b", 1), "not_concrete_share"),
               R.n(NS, *o("vlm_qwen25vl7b", 2), "not_concrete_share") + " " +
               R.i(NS, *o("vlm_qwen25vl7b", 2), "not_concrete_ci95"))),
        "not_shown": (
            "Why the VLM changes its answer: at k = 8 only %s of the crops cut off part of the element's true box. "
            "Only the crop window moves (the image is the frame at the true pose); a robot driving to the wrong "
            "pose is not simulated."
            % R.n(NS, "geometry", "per_level", "8", "share_true_box_below_1")),
    }
    rows.append(R)

    # 6 ------------------------------------------------------------------ training-seed variance
    R = Row("Training-seed variance")
    a = lambda arm: ("variants", "noise", "arms", arm)  # noqa: E731
    R.cells = {
        "models": "The three heads, clutter most",
        "evidence": (
            "Seed variance (seeds 0–9, localisation noise): per-seed not-concrete share %s–%s for clutter "
            "(median %s), %s–%s for plain, %s–%s for appearance. Clutter's seed SD is %s, one seed's "
            "column-bootstrap SD %s. Its registered seed 0 (%s) is the worst of ten, so the registered three-seed "
            "mean %s lies above the ten-seed mean %s."
            % (R.n(ES, *a("clutter"), "summary_seeds_0_9", "min"), R.n(ES, *a("clutter"), "summary_seeds_0_9", "max"),
               R.n(ES, *a("clutter"), "summary_seeds_0_9", "median"),
               R.n(ES, *a("plain"), "summary_seeds_0_9", "min"), R.n(ES, *a("plain"), "summary_seeds_0_9", "max"),
               R.n(ES, *a("appearance"), "summary_seeds_0_9", "min"),
               R.n(ES, *a("appearance"), "summary_seeds_0_9", "max"),
               R.n(ES, *a("clutter"), "descriptive", "seed_sd"),
               R.n(ES, *a("clutter"), "descriptive", "median_column_bootstrap_sd_of_one_seed"),
               R.n(ES, *a("clutter"), "per_seed", "0", "not_concrete_share"),
               R.n(ES, *a("clutter"), "descriptive", "registered_three_seed_mean"),
               R.n(ES, *a("clutter"), "descriptive", "ten_seed_mean") + " " +
               R.i(ES, *a("clutter"), "descriptive", "ten_seed_mean_ci95"))),
        "removes": (
            "Not removed; more seeds only average it. The order of the arms is stable: appearance is lower than "
            "clutter in %s of %s seed pairs and clutter lower than plain in %s of %s."
            % (R.k(ES, "variants", "noise", "rules", "E3-a", "n_lower"),
               R.k(ES, "variants", "noise", "rules", "E3-a", "n_pairs"),
               R.k(ES, "variants", "noise", "rules", "E3-b", "n_lower"),
               R.k(ES, "variants", "noise", "rules", "E3-b", "n_pairs"))),
        "not_shown": (
            "The registered intervals cover column sampling only. The seeds vary initialisation, data order and "
            "dropout with the simulator data and features fixed, so variance from those is not measured."),
    }
    check("clutter seed 0 is the registered seed at the maximum",
          ES.raw(*a("clutter"), "summary_seeds_0_9", "seeds_at_max") == [0])
    rows.append(R)

    # 7 ------------------------------------------------------------------ the registered one-class limitation
    R = Row("The registered one-class limitation")
    R.cells = {
        "models": "All models; the test itself",
        "evidence": (
            "Registered Kat_1 test: all %s scored columns are labelled concrete (%s starter bars, %s formwork). The "
            "constant 'concrete' baseline scores macro-F1 %s, at or above every model (the VLM %s). Plain's "
            "sim-to-real gap, %s (zero noise %s), comes entirely from false 'not concrete' answers."
            % (R.k(SN, "data", "scored_columns_per_class", "concrete"),
               R.k(SN, "data", "scored_columns_per_class", "starter_bars"),
               R.k(SN, "data", "scored_columns_per_class", "formwork"),
               R.n(SN, "models", "constant_concrete", "macro_f1") + " " + R.i(SN, "models", "constant_concrete",
                                                                               "ci95"),
               R.n(SN, "models", "vlm_qwen25vl7b", "macro_f1") + " " + R.i(SN, "models", "vlm_qwen25vl7b", "ci95"),
               R.n(SN, "hypotheses", "H1", "gap") + " " + R.i(SN, "hypotheses", "H1", "gap_ci95_sim_fixed"),
               R.n(SZ, "hypotheses", "H1", "gap") + " " + R.i(SZ, "hypotheses", "H1", "gap_ci95_sim_fixed"))),
        "removes": "Only labels in which more than one state is present; no analysis of Kat_1 can remove it.",
        "not_shown": (
            "Whether any model tells formwork from concrete or recognises starter bars: the recall of those "
            "states cannot be measured on this floor."),
    }
    for v, d in (("noise", SN), ("zero", SZ)):
        cst = d.raw("models", "constant_concrete", "macro_f1")
        others = [d.raw("models", m, "macro_f1") for m in MODELS4]
        check("constant at or above every model (%s)" % v, all(cst >= x for x in others) and cst == 1.0)
        check("only concrete scored (%s)" % v, d.raw("data", "scored_columns_per_class") ==
              {"starter_bars": 0, "formwork": 0, "concrete": 50})
    rows.append(R)
    return rows


def tex_escape(s: str) -> str:
    s = CF.tex_escape(s)
    s = re.sub(r"(?<![A-Za-z0-9])'(?=[A-Za-z])", "`", s)
    return s.replace("–", "--").replace("°", r"$^\circ$")


def write_table(rows: list, D):
    head = ["Mechanism", "Models affected", "Evidence (study: key number [95% interval])", "What removes it",
            "What it does not show"]
    keys = ["models", "evidence", "removes", "not_shown"]

    def md_cell(s):
        return str(s).replace("|", "\\|")

    md = ["# Failure mechanisms behind the false 'not concrete' answers on Kat_1", "",
          "Generated by `scripts/cmp728/study_figures.py` from the result files of the exploratory studies of "
          "2026-11-29 (`analysis/context_ablation.json`, `noise_sweep.json`, `remedies.json`, `ext_seeds.json`, "
          "`posthoc_kat1.json`) and the registered Kat_1 test (`scores/final_kat1_noise.json`, "
          "`final_kat1_zero.json`, `analysis/final_kat1_summary.json`). Every number is read from those files; "
          "`figures/study_provenance.json` gives the file and JSON pointer of each.", "",
          "**Scope.** Kat_1 only, the user's labels: every one of the 50 scored columns is labelled concrete, so "
          "every answer other than concrete is a false alarm. The studies are exploratory and post hoc (the labels "
          "were known when they were designed) and test no registered hypothesis. A share is the share of the 150 "
          "Kat_1 crop answers (one crop per column and tour) that are not 'concrete' (or 'starter bars', where "
          "named), averaged over the three registered training seeds of a head; the VLM is one run. Brackets are "
          "95% percentile intervals over 10,000 resamples of the 50 columns (seed 0; a drawn column brings its "
          "three crops; differences are paired on the same resamples). Localisation noise: crops cut at the "
          "localiser's noisy pose (the primary reading); without noise: the zero-noise crops. k is the multiple of "
          "the registered localisation noise.", "",
          "| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        md.append("| **%s** | %s |" % (md_cell(r.mechanism), " | ".join(md_cell(r.cells[k]) for k in keys)))
    md += ["", "Study names: context masking (frozen heads shown the crop unchanged, with only the element, or with "
               "only its surroundings); localisation dose-response (crops re-cut at k = 0, 1, 2, 4, 8 times the "
               "registered noise); tight masking and context swap (remedies trained in the simulator); seed "
               "variance (seeds 3–9 added to the registered 0–2); multi-view fusion (majority vote, mean "
               "probability, most confident view over a column's three views); soft phase prior (starter bars' "
               "prior weight from 1/3, the registered decision, to 0, the restricted decision); geometry check "
               "(logistic regression of the starter-bar answers on the element's width share and type).", ""]
    write_text(TAB / "failure_mechanisms.md", um_safe("\n".join(md)), "failure_mechanisms")

    body = []
    for j, r in enumerate(rows):
        body.append(r"\textbf{%s} & %s \\" % (tex_escape(r.mechanism),
                                              " & ".join(tex_escape(r.cells[k]) for k in keys)))
        if j < len(rows) - 1:
            body.append(r"\addlinespace[3pt]")
    cap = (r"Failure mechanisms behind the false `not concrete' answers on Kat\_1 (exploratory, post hoc studies; "
           r"the user's labels, every scored column concrete). Shares are of the 150 Kat\_1 crop answers, means over "
           r"three training seeds (the VLM: one run); brackets are 95\% intervals over 10,000 resamples of the 50 "
           r"columns, paired for differences. Localisation noise: crops at the localiser's noisy pose; k: multiple "
           r"of the registered localisation noise. Every number is traced to its file and key in "
           r"figures/study\_provenance.json.")
    tex = ["% Failure mechanisms of the Kat_1 errors (exploratory studies of 2026-11-29).",
           "% Generated by scripts/cmp728/study_figures.py; do not edit by hand. Every number is traced in",
           "% work/out/cmp728/package/figures/study_provenance.json. Needs \\usepackage{booktabs,tabularx,array}.",
           "% A table* float of page width (both columns in a two-column layout, an ordinary table in one column).",
           r"\begin{table*}[!tbp]", r"\centering", r"\caption{%s}" % cap, r"\label{tab:failure-mechanisms}",
           r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.12}",
           r"\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}p{1.95cm}"
           r">{\raggedright\arraybackslash}p{1.65cm}>{\raggedright\arraybackslash}X"
           r">{\raggedright\arraybackslash}p{3.6cm}>{\raggedright\arraybackslash}p{3.6cm}@{}}",
           r"\toprule",
           r"Mechanism & Models affected & Evidence (study: key number [95\% interval]) & What removes it & "
           r"What it does not show \\",
           r"\midrule"] + body + [r"\bottomrule", r"\end{tabularx}", r"\end{table*}", ""]
    write_text(TAB / "failure_mechanisms.tex", "\n".join(tex), "failure_mechanisms")


def um_safe(text: str) -> str:
    """Unicode minus for a '-' directly before a digit after '[', a space, '(' or ','; hyphens in words stay."""
    return re.sub(r"(?<=[\[\s(,])-(?=\d)", MINUS, text)


# ------------------------------------------------------------------------------------------------ captions, main
def write_captions(caps: dict):
    txt = ["# Figure captions: exploratory studies of 2026-11-29 (Kat_1)", "",
           "Generated by `scripts/cmp728/study_figures.py`. Each figure exists as PNG (300 dpi) and PDF; the "
           "plotted numbers are in `data/<name>.csv`, and `study_provenance.json` gives the file and JSON pointer of "
           "every number. Plain / Appearance / Clutter are the frozen DINOv2 ViT-S/14 features with an MLP head "
           "trained on the plain, appearance-randomised and appearance + clutter simulator arms (registered seeds "
           "0-2); the VLM is Qwen2.5-VL 7B, zero-shot, one run. Every study here is exploratory and post hoc on "
           "Kat_1, with the user's labels (all 50 scored columns concrete); none tests a registered hypothesis. "
           "The intervals cover column sampling only (50 columns of one floor on one day); the three crops of a "
           "column are views of the same element.", ""]
    for name, cap in caps.items():
        txt += ["## %s" % name, "", cap, ""]
    write_text(FIG / "study_captions.md", um_safe("\n".join(txt)), "captions")


def main() -> int:
    plt = CF.mpl()
    import matplotlib
    D = load_all()
    D["_fig_values"] = {}
    caps = {}
    for name, fn in (("study_context_masking", fig_context_masking), ("study_localisation", fig_localisation),
                     ("study_remedies", fig_remedies), ("study_seeds", fig_seeds),
                     ("study_soft_prior", fig_soft_prior), ("study_fusion", fig_fusion)):
        caps[name] = fn(plt, D)
    collect([])
    rows = mechanism_rows(D)
    collect([])
    write_table(rows, D)
    write_captions(caps)

    def outs(group):
        return [{"path": rel(p), "sha256": sha(p)} for p in OUTPUTS.get(group, [])]

    prov = {
        "what": "CMP 728 course package: figures and a failure-mechanism table for the exploratory Kat_1 studies of "
                "2026-11-29 (context masking, localisation dose-response, remedies, seed variance, multi-view "
                "fusion, soft phase prior, geometry check) next to the registered Kat_1 test",
        "status": "EXPLORATORY, post hoc; Kat_1 only, the user's labels; nothing from Kat_2; no hypothesis test",
        "script": rel(Path(__file__)), "script_sha256": sha(Path(__file__)),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "matplotlib": matplotlib.__version__},
        "conventions": {
            "key": "RFC 6901 JSON Pointer into the file named by 'path' ('~1' stands for '/' inside a key)",
            "rounding": "decimal half-up; figure and table text 3 decimals unless stated, CSV 6 decimals",
            "palette": {m: MODEL_COLOR[m] for m in MODELS4} | {"constant_and_reference": MUTED},
        },
        "inputs": [{"path": p, "sha256": h} for p, h in sorted(INPUTS.items())],
        "figures": {name: {"outputs": outs(name), "caption": caps[name],
                           "values": D["_fig_values"][name]} for name in caps},
        "captions": outs("captions"),
        "tables": {"failure_mechanisms": {
            "outputs": outs("failure_mechanisms"),
            "rows": [{"mechanism": r.mechanism, "cells": r.cells, "values": r.values} for r in rows]}},
        "checks": CHECKS,
        "warnings": WARNINGS,
    }
    write_text(FIG / "study_provenance.json", json.dumps(prov, indent=1, ensure_ascii=False) + "\n", "provenance")
    for group in OUTPUTS.values():
        for p in group:
            print("wrote", rel(p))
    n_ok = sum(1 for c in CHECKS if c["ok"])
    print("checks: %d of %d pass" % (n_ok, len(CHECKS)))
    if WARNINGS:
        print("WARNINGS:")
        for w in WARNINGS:
            print("  -", w)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
