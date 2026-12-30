"""plot_results.py -- CMP 728: one dot-and-whisker chart of the development macro-F1 (primary variant, all columns).

NEW file, written 2026-11-28 by the orchestrator. Reads work/out/cmp728/scores/dev_noise_all.json (frozen scorer,
DEVELOPMENT labels) and posthoc_restricted_noise_all.json (post hoc, exploratory) and draws, per model, the seed-mean
macro-F1 with its 95 % column-bootstrap interval. Blue = the pre-registered decision rule; orange (hollow) = the post
hoc rule restricted to the states declared possible on the real floors (heads only; the VLM and the constant are
unchanged). The simulator-validation value of each head is a grey tick. Palette: slots 1-2 of the validated reference
palette (validator: all checks pass, light surface). Text in ink colours; one x axis; recessive grid.
Output: work/out/cmp728/report/sonuc_grafigi.png
CLI: python -B scripts/cmp728/plot_results.py
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
C = os.path.join(ROOT, "work", "out", "cmp728")
MODELS = [("plain", "Sade simülasyon"), ("appearance", "Görünüm rastgeleleştirme"), ("clutter", "Görünüm + dağınıklık"),
          ("vlm_qwen25vl7b", "Hazır dil modeli (Qwen2.5-VL 7B)")]
# The constant 'concrete' baseline is not drawn before the user's own labels exist: its two-class macro-F1 reveals
# the class share of the scored crops (verification 2026-11-28, report-claims issue 5).
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = json.load(open(os.path.join(C, "scores", "dev_noise_all.json"), encoding="utf-8"))
    ph = json.load(open(os.path.join(C, "scores", "posthoc_restricted_noise_all.json"), encoding="utf-8"))
    sims = json.load(open(os.path.join(C, "models", "sim_summary.json"), encoding="utf-8"))
    simm = {}
    for it in sims["items"]:
        simm.setdefault(it["arm"], []).append(it["macro_f1"])
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=150)
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    n = len(MODELS)
    for i, (m, name) in enumerate(MODELS):
        y = n - 1 - i
        e = d["models"][m]
        lo, hi = e["ci95"]
        ax.plot([lo, hi], [y + 0.12, y + 0.12], color=BLUE, lw=2, solid_capstyle="round", zorder=3)
        ax.plot([e["macro_f1"]], [y + 0.12], "o", ms=8, color=BLUE, mec=SURF, mew=2, zorder=4)
        ax.text(hi + 0.008, y + 0.12, ("%.3f" % e["macro_f1"]).replace(".", ","), va="center", fontsize=9, color=INK)
        if m in ("plain", "appearance", "clutter"):
            p = ph["models"][m]
            lo2, hi2 = p["ci95"]
            ax.plot([lo2, hi2], [y - 0.16, y - 0.16], color=ORANGE, lw=2, solid_capstyle="round", zorder=3)
            ax.plot([p["macro_f1"]], [y - 0.16], "o", ms=8, mfc=SURF, mec=ORANGE, mew=2, zorder=4)
            sv = sum(simm[m]) / len(simm[m])
            lab = ("%.3f" % p["macro_f1"]).replace(".", ",")
            if hi2 + 0.008 + 0.045 > sv:          # the label would touch the simulator tick: put it left of the line
                ax.text(lo2 - 0.008, y - 0.16, lab, va="center", ha="right", fontsize=9, color=INK2)
            else:
                ax.text(hi2 + 0.008, y - 0.16, lab, va="center", fontsize=9, color=INK2)
            ax.plot([sv, sv], [y - 0.32, y + 0.32], color=INK2, lw=1.5, zorder=2)
            if m == "plain":
                ax.text(sv, y + 0.40, "simülasyon\ndoğrulaması", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([name for _, name in reversed(MODELS)], fontsize=10, color=INK)
    ax.set_xlim(0.30, 1.02)
    ax.set_ylim(-0.6, n - 0.1)
    ax.set_xlabel("Makro-F1, gerçek kırpıntılar (geliştirme etiketleri; çizgi = %95 aralık)", fontsize=10, color=INK2)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=INK2, labelsize=9)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: ("%.1f" % v).replace(".", ",")))
    ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], color=BLUE, lw=2, marker="o", ms=7, mec=SURF, label="Ön kayıtlı karar kuralı"),
           Line2D([0], [0], color=ORANGE, lw=2, marker="o", ms=7, mfc=SURF, mec=ORANGE,
                  label="Sonradan: karar kalıp/beton ile sınırlı (keşif)"),
           Line2D([0], [0], color=INK2, lw=1.5, label="Aynı modelin simülasyon doğrulaması")]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.5, frameon=False)
    fig.tight_layout()
    dest = os.path.join(C, "report", "sonuc_grafigi.png")
    fig.savefig(dest, facecolor=SURF)
    print("wrote", os.path.relpath(dest, ROOT))


if __name__ == "__main__":
    main()
