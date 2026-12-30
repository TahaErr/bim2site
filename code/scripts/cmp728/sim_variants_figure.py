"""sim_variants_figure.py -- CMP 728: one simulator pose per class, from the registered arms to the newest variants.

NEW file, written 2026-11-29 after the strengthening studies, when the user asked to be shown an image from the
latest simulator. It is a descriptive figure: it tests nothing and changes no result.

It reads synthetic simulator renders only:
  work/out/cmp728/sim/<arm>/img/                 the registered simulator arms (plain, appearance, clutter)
  work/out/cmp728/remedies/tight/clutter/img/    the tight-mask variant of the clutter arm (remedies study)
  work/out/cmp728/remedies/swap/clutter/img/     the context-swap composites of the clutter arm (remedies study)
Every image path must lie in one of these folders before it is opened, and every image must match the sha256 of its
manifest row. The script never opens a real image or crop (also no masked real crop), a twin render, a label file,
a prediction on real crops, or anything held back.

Rows: the first sample of each class in the course figure sim_samples, i.e. the lowest validation sample id whose
target is at least 80 % visible in all three arms. The picks are re-derived by that rule and must equal
package/figures/data/sim_samples.csv.
Columns: plain, appearance, clutter, tight mask (clutter arm), context swap (clutter arm).
Under each panel: the answers of the heads evaluated on that very image, for their three training seeds.
  - plain, appearance, clutter: the registered heads of the arm, preds_sim/<arm>_seed<k>__on_<arm>.csv. Each CSV must
    match the sha256 recorded in preds_sim/matrix.json, which must match freeze/step5_preds.sha256.
  - tight mask: the tight-mask clutter heads on the masked validation crops,
    remedies/preds/tight/sim_val/clutter_seed<k>.csv. Each CSV must match remedies/preds.sha256 (whose own sha256
    was stamped in logs/remedies.stamps) and freeze/remedies_preds.sha256.
  - context swap: none. The swap heads are evaluated on the unmodified validation crops
    (remedies/preds/swap/index.json); the composite is a training-time image. Its panel names the class of the
    sample that gave the surroundings.

Outputs:
  work/out/cmp728/package/figures/sim_variants.png (300 dpi) and .pdf    English, for the report
  work/out/cmp728/report/sim_variants_tr.png (300 dpi)                   Turkish, for the user
  work/out/cmp728/package/figures/data/sim_variants.csv                  the table view of the figure
  work/out/cmp728/package/figures/sim_variants_caption.md
  work/out/cmp728/package/figures/sim_variants_provenance.json           sha256 of every input and output

Colours follow course_figures.py: ink #0b0b0b / #52514e, axis #c3c2b7; text is always in ink.

CLI: CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim_variants_figure.py
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import platform
import textwrap
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
C = ROOT / "work" / "out" / "cmp728"
SIM, REM, FREEZE = C / "sim", C / "remedies", C / "freeze"
FIG = C / "package" / "figures"
FIGDATA = FIG / "data"
REPORT = C / "report"

SURFACE = "#ffffff"
INK, INK2 = "#0b0b0b", "#52514e"
AXIS = "#c3c2b7"

CLASSES = ["starter_bars", "formwork", "concrete"]
ARMS = ["plain", "appearance", "clutter"]
SEEDS = [0, 1, 2]
COLUMNS = ["plain", "appearance", "clutter", "tight", "swap"]
ALLOWED_IMG_DIRS = {
    "plain": SIM / "plain" / "img", "appearance": SIM / "appearance" / "img", "clutter": SIM / "clutter" / "img",
    "tight": REM / "tight" / "clutter" / "img", "swap": REM / "swap" / "clutter" / "img"}
PRED_COLUMNS = ["crop_id", "model", "seed", "pred", "p_starter_bars", "p_formwork", "p_concrete"]
# sha256 of remedies/preds.sha256 as stamped in logs/remedies.stamps before the remedies analysis (protocol D79)
REMEDIES_PREDS_LIST_SHA256 = "8f135e79f847ffa54577173889837867e0b49d8e86e9c83ac3c6fd0a99cc5eef"

TEXT = {
    "en": {
        "class": {"starter_bars": "Starter bars", "formwork": "Formwork", "concrete": "Concrete"},
        "pred": {"starter_bars": "starter bars", "formwork": "formwork", "concrete": "concrete"},
        "noun": {"starter_bars": "starter-bar", "formwork": "formwork", "concrete": "concrete"},
        "col": {"plain": "Plain", "appearance": "Appearance", "clutter": "Clutter", "tight": "Tight mask",
                "swap": "Context swap"},
        "group_a": "The simulator (28 Nov): one pose, three arms",
        "group_b": "New variants (29 Nov), clutter arm",
        "head_all": "Head: {p} ({n}/3 seeds)",
        "head_mixed": "Head: {parts}",
        "swap": "Training image; surroundings\nfrom another {c} sample",
        "notes": [
            "Each row is one held-out validation pose; the row name is its true class. 'Head': the answer of the "
            "heads evaluated on this very image, over their three training seeds (the registered heads of the arm; "
            "for the tight mask, the heads trained and evaluated on masked crops).",
            "Tight mask: everything outside the element's BIM box, grown by 2 % of the crop width, is grey. Context "
            "swap: the element's grown box is pasted into the surroundings of another sample of the same arm and "
            "split; these heads are evaluated on unmodified crops, so the composite has no answer.",
            "All panels are synthetic renders of the BIM; no real site image.",
        ],
    },
    "tr": {
        "class": {"starter_bars": "Filiz", "formwork": "Kalıp", "concrete": "Beton"},
        "pred": {"starter_bars": "filiz", "formwork": "kalıp", "concrete": "beton"},
        "noun": {"starter_bars": "filiz", "formwork": "kalıp", "concrete": "beton"},
        "col": {"plain": "Sade", "appearance": "Görünüm", "clutter": "Dağınıklık", "tight": "Sıkı maske",
                "swap": "Çevre değiştirme"},
        "group_a": "Simülatör (28 Kasım): aynı poz, üç çeşitlendirme",
        "group_b": "Yeni çeşitlemeler (29 Kasım), dağınıklık",
        "head_all": "Model: {p} ({n}/3 tohum)",
        "head_mixed": "Model: {parts}",
        "swap": "Eğitim görüntüsü; çevre başka\nbir {c} örneğinden",
        "notes": [
            "Her satır, eğitimde kullanılmayan bir kamera pozu; satırın adı gerçek sınıfı. 'Model': bu görüntüyü "
            "değerlendiren modelin üç eğitim tohumundaki cevabı (o çeşitlendirmenin kayıtlı modeli; sıkı maskede, "
            "maskeli görüntülerle eğitilip sınanan model).",
            "Sıkı maske: BIM'den bilinen eleman kutusunun (görüntü genişliğinin %2'si kadar büyütülmüş) dışı griye "
            "boyanır. Çevre değiştirme: elemanın kutusu, aynı çeşitlendirme ve kümeden başka bir örneğin çevresine "
            "yapıştırılır; bu modeller değiştirilmemiş görüntülerde sınandığı için bileşik görüntünün cevabı yok.",
            "Hepsi BIM'den üretilmiş sentetik görüntüler; gerçek şantiye görüntüsü yok.",
        ],
    },
}

INPUTS: dict[str, str] = {}
CHECKS: list[str] = []


# ------------------------------------------------------------------------------------------------ helpers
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


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit("REFUSED: " + msg)


def read_csv(p: Path) -> list[dict]:
    with open(track(p), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def freeze_entries(list_path: Path) -> dict[str, str]:
    """{path relative to the project root: sha256} of a sha256sum-style list (header lines skipped)."""
    out = {}
    for line in track(list_path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64 and all(ch in "0123456789abcdef" for ch in parts[0]):
            out[parts[1].lstrip("*")] = parts[0]
    return out


# ------------------------------------------------------------------------------------------------ inputs
def load_sim_manifests() -> dict[str, dict[str, dict]]:
    step2 = freeze_entries(FREEZE / "step2_sim.sha256")
    man = {}
    for arm in ARMS:
        p = SIM / arm / "manifest.csv"
        require(step2.get(rel(p)) == sha(p), "%s does not match freeze/step2_sim.sha256" % rel(p))
        man[arm] = {r["sample_id"]: r for r in read_csv(p)}
    require(set(man["plain"]) == set(man["appearance"]) == set(man["clutter"]), "the arms do not share sample ids")
    CHECKS.append("the three simulator manifests match freeze/step2_sim.sha256 and share their sample ids")
    return man


def picks_by_rule(man: dict) -> dict[str, list[str]]:
    """Per class the two lowest validation sample ids with vis_frac >= 0.8 in all three arms (course_figures rule)."""
    picks = {}
    for cls in CLASSES:
        ok = []
        for i in sorted(man["plain"]):
            rows = [man[a][i] for a in ARMS]
            if any(r["split"] != "val" or r["label"] != cls for r in rows):
                continue
            if all(float(r["vis_frac"]) >= 0.8 for r in rows):
                ok.append(i)
            if len(ok) == 2:
                break
        picks[cls] = ok
    shown = read_csv(FIGDATA / "sim_samples.csv")
    for cls in CLASSES:
        want = [r["sample_id"] for r in shown if r["class"] == cls and r["arm"] == "plain"]
        require(want == picks[cls], "picks for %s differ from sim_samples.csv: %s vs %s" % (cls, picks[cls], want))
    CHECKS.append("the picks re-derived by the course_figures rule equal package/figures/data/sim_samples.csv")
    return picks


def load_remedy_manifest(remedy: str) -> dict[str, dict]:
    p = REM / remedy / "clutter" / "manifest.csv"
    side = C / "features" / "remedies" / ("%s_clutter.json" % remedy)
    require(sha(p) in track(side).read_text(encoding="utf-8"),
            "%s: its sha256 is not recorded in %s" % (rel(p), rel(side)))
    CHECKS.append("%s: sha256 recorded in %s (the features step of the remedies study)" % (rel(p), rel(side)))
    return {r["sample_id"]: r for r in read_csv(p)}


def registered_pred_files() -> dict[tuple[str, int], Path]:
    step5 = freeze_entries(FREEZE / "step5_preds.sha256")
    mpath = C / "preds_sim" / "matrix.json"
    require(step5.get(rel(mpath)) == sha(mpath), "preds_sim/matrix.json does not match freeze/step5_preds.sha256")
    matrix = json.loads(track(mpath).read_text(encoding="utf-8"))
    rec = {(c["train_arm"], int(c["seed"])): c for c in matrix["cells"] if c["train_arm"] == c["test_arm"]}
    out = {}
    for arm in ARMS:
        for s in SEEDS:
            cell = rec[(arm, s)]
            want = "work/out/cmp728/preds_sim/%s_seed%d__on_%s.csv" % (arm, s, arm)
            require(cell["csv"] == want, "matrix.json names %s, expected %s" % (cell["csv"], want))
            p = ROOT / want
            require(sha(p) == cell["csv_sha256"], "%s does not match preds_sim/matrix.json" % want)
            out[(arm, s)] = p
    CHECKS.append("the nine registered simulator-validation CSVs match preds_sim/matrix.json, which matches "
                  "freeze/step5_preds.sha256")
    return out


def tight_pred_files() -> dict[int, Path]:
    plist = REM / "preds.sha256"
    require(sha(plist) == REMEDIES_PREDS_LIST_SHA256, "remedies/preds.sha256 differs from its stamped sha256")
    a = freeze_entries(plist)
    b = freeze_entries(FREEZE / "remedies_preds.sha256")
    out = {}
    for s in SEEDS:
        p = REM / "preds" / "tight" / "sim_val" / ("clutter_seed%d.csv" % s)
        h = sha(p)
        require(a.get(rel(p)) == h and b.get(rel(p)) == h, "%s does not match the remedies prediction lists" % rel(p))
        out[s] = p
    for remedy, phrase in (("tight", "sim_val = the selection rows: masked validation crops"),
                           ("swap", "sim_val = the selection rows: original validation crops")):
        ip = REM / "preds" / remedy / "index.json"
        require(a.get(rel(ip)) == sha(ip), "%s does not match remedies/preds.sha256" % rel(ip))
        what = json.loads(track(ip).read_text(encoding="utf-8"))["what"]
        require(phrase in what, "%s does not say '%s'" % (rel(ip), phrase))
    CHECKS.append("remedies/preds.sha256 equals its stamped sha256; the three tight sim_val CSVs match it and "
                  "freeze/remedies_preds.sha256; the indexes say tight = masked and swap = original validation crops")
    return out


def read_preds(p: Path, model: str, seed: int, ids: list[str]) -> dict[str, dict]:
    rows = read_csv(p)
    require(bool(rows) and list(rows[0].keys()) == PRED_COLUMNS, "%s: unexpected columns" % rel(p))
    got: dict[str, dict] = {}
    for r in rows:
        if r["crop_id"] in ids:
            require(r["model"] == model and int(r["seed"]) == seed, "%s: wrong model or seed" % rel(p))
            require(r["crop_id"] not in got, "%s: duplicate %s" % (rel(p), r["crop_id"]))
            got[r["crop_id"]] = r
    require(set(got) == set(ids), "%s: missing %s" % (rel(p), sorted(set(ids) - set(got))))
    return got


def checked_image(column: str, rel_path: str, want_sha: str) -> Path:
    p = (ROOT / rel_path).resolve()
    require(p.parent == ALLOWED_IMG_DIRS[column].resolve(), "image outside the allowed folder: %s" % rel_path)
    require(p.suffix == ".jpg", "not a jpg: %s" % rel_path)
    got = sha(p)
    require(got == want_sha, "sha256 mismatch: %s" % rel_path)
    INPUTS.setdefault(rel(p), got)
    return p


# ------------------------------------------------------------------------------------------------ panels
def build() -> tuple[list[dict], dict[str, str]]:
    man = load_sim_manifests()
    picks = picks_by_rule(man)
    first = {cls: picks[cls][0] for cls in CLASSES}
    ids = [first[c] for c in CLASSES]
    tight, swap = load_remedy_manifest("tight"), load_remedy_manifest("swap")
    reg, tp = registered_pred_files(), tight_pred_files()
    preds = {(arm, s): read_preds(reg[(arm, s)], arm, s, ids) for arm in ARMS for s in SEEDS}
    preds.update({("tight", s): read_preds(tp[s], "clutter", s, ids) for s in SEEDS})
    panels = []
    for cls in CLASSES:
        sid = first[cls]
        for col in COLUMNS:
            partner, answers = None, None
            if col in ARMS:
                row = man[col][sid]
                require(row["split"] == "val" and row["label"] == cls, "%s %s: not a %s validation row" % (col, sid, cls))
                img = checked_image(col, row["img"], row["sha256"])
                answers = [preds[(col, s)][sid] for s in SEEDS]
                arm, variant, by = col, "registered", "registered %s heads, preds_sim/%s_seed<k>__on_%s.csv" % (
                    col, col, col)
            else:
                rr = (tight if col == "tight" else swap)[sid]
                base = man["clutter"][sid]
                require(rr["split"] == "val" and rr["label"] == cls, "%s %s: not a %s validation row" % (col, sid, cls))
                require(rr["orig_path"] == base["img"] and rr["orig_sha256"] == base["sha256"],
                        "%s %s: not derived from the clutter image of the same sample" % (col, sid))
                img = checked_image(col, rr["path"], rr["sha256"])
                arm, variant = "clutter", col
                if col == "tight":
                    answers = [preds[("tight", s)][sid] for s in SEEDS]
                    by = "tight-mask clutter heads, remedies/preds/tight/sim_val/clutter_seed<k>.csv"
                else:
                    pr = man["clutter"][rr["partner_id"]]
                    require(rr["partner_id"] != sid and rr["partner_split"] == pr["split"] == "val"
                            and rr["partner_label"] == pr["label"] and rr["partner_sha256"] == pr["sha256"],
                            "swap %s: partner record inconsistent with the clutter manifest" % sid)
                    partner = (rr["partner_id"], rr["partner_label"])
                    by = ""
            panels.append({"cls": cls, "sid": sid, "col": col, "arm": arm, "variant": variant, "img": img,
                           "answers": answers, "partner": partner, "by": by})
    CHECKS.append("every image lies in its allowed synthetic folder and matches its manifest sha256; the tight and "
                  "swap rows derive from the clutter image of the same sample; each swap partner is another "
                  "validation sample of the clutter arm, with the label and sha256 of the clutter manifest")
    return panels, first


def answer_text(p: dict, T: dict) -> str:
    if p["col"] == "swap":
        return T["swap"].format(c=T["noun"][p["partner"][1]])
    preds = [a["pred"] for a in p["answers"]]
    counts: dict[str, int] = {}
    for x in preds:
        counts[x] = counts.get(x, 0) + 1
    if len(counts) == 1:
        return T["head_all"].format(p=T["pred"][preds[0]], n=len(preds))
    parts = ", ".join("%s %d/3" % (T["pred"][k], v)
                      for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], CLASSES.index(kv[0]))))
    return T["head_mixed"].format(parts=parts)


# ------------------------------------------------------------------------------------------------ figure
def draw(panels: list[dict], lang: str, out_png: Path, out_pdf: Path | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
                         "font.size": 8.0, "figure.facecolor": SURFACE, "pdf.fonttype": 42})
    T = TEXT[lang]
    img_w = 1.06
    img_h = img_w * 768.0 / 576.0
    left, col_gap, grp_gap = 0.34, 0.05, 0.20
    head, ans_h, row_gap = 0.50, 0.30, 0.06
    W = left + 5 * img_w + 3 * col_gap + grp_gap + 0.03
    notes = [textwrap.fill(n, width=int((W - left) * 19.0)) for n in T["notes"]]
    line_h = 0.112
    foot = 0.10 + sum((n.count("\n") + 1) * line_h + 0.03 for n in notes)
    H = head + 3 * (img_h + ans_h) + 2 * row_gap + foot
    fig = plt.figure(figsize=(W, H))

    def x_of(i: int) -> float:
        if i < 3:
            return left + i * (img_w + col_gap)
        return left + 3 * img_w + 2 * col_gap + grp_gap + (i - 3) * (img_w + col_gap)

    for a, b, title in ((0, 3, T["group_a"]), (3, 5, T["group_b"])):
        x0, x1 = x_of(a), x_of(b - 1) + img_w
        fig.text((x0 + x1) / 2.0 / W, 1.0 - 0.12 / H, title, ha="center", va="center", fontsize=8.2,
                 weight="semibold", color=INK)
        fig.add_artist(Line2D([x0 / W, x1 / W], [1.0 - 0.22 / H] * 2, color=AXIS, lw=0.6))
    for r, cls in enumerate(CLASSES):
        top = head + r * (img_h + ans_h + row_gap)
        fig.text(0.15 / W, 1.0 - (top + img_h / 2.0) / H, T["class"][cls], rotation=90, ha="center", va="center",
                 fontsize=8.2, weight="semibold", color=INK)
        for i, col in enumerate(COLUMNS):
            pnl = next(p for p in panels if p["cls"] == cls and p["col"] == col)
            x0 = x_of(i)
            ax = fig.add_axes((x0 / W, (H - top - img_h) / H, img_w / W, img_h / H))
            ax.imshow(np.asarray(Image.open(pnl["img"]).convert("RGB")), interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(AXIS)
                sp.set_linewidth(0.5)
            if r == 0:
                ax.set_title(T["col"][col], fontsize=7.8, weight="normal", color=INK, loc="center", pad=3.0)
            fig.text((x0 + img_w / 2.0) / W, 1.0 - (top + img_h + 0.045) / H, answer_text(pnl, T), ha="center",
                     va="top", fontsize=6.4, color=INK2, linespacing=1.15)
    y = head + 3 * (img_h + ans_h) + 2 * row_gap + 0.04
    for n in notes:
        fig.text(left / W, 1.0 - y / H, n, ha="left", va="top", fontsize=6.2, color=INK2, linespacing=1.25)
        y += (n.count("\n") + 1) * line_h + 0.03
    fig.savefig(out_png, dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.04,
                metadata={"Software": None})
    if out_pdf is not None:
        fig.savefig(out_pdf, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.04,
                    metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ records
def table_rows(panels: list[dict]) -> list[list]:
    out = []
    for p in panels:
        preds = [a["pred"] for a in p["answers"]] if p["answers"] else ["", "", ""]
        ptrue = [a["p_" + p["cls"]] for a in p["answers"]] if p["answers"] else ["", "", ""]
        out.append([p["cls"], p["sid"], p["col"], p["arm"], p["variant"], "val", p["cls"], rel(p["img"]),
                    INPUTS[rel(p["img"])], p["by"], *preds, *ptrue,
                    p["partner"][0] if p["partner"] else "", p["partner"][1] if p["partner"] else ""])
    return out


CAPTION = """# sim_variants

Generated by `scripts/cmp728/sim_variants_figure.py` (descriptive; made on 29 Nov 2026 at the user's request).

One held-out simulator validation pose per class (rows; the first sample of each class in `sim_samples`), shown in
the three registered randomization arms (plain, appearance, appearance + clutter) and in the two variants of the
clutter arm that the remedies study built on 29 Nov 2026: the tight mask (everything outside the element's BIM box,
grown by 2 % of the crop width, set to grey 128, at training and test time) and the context swap (the element's grown
box pasted into the surroundings of another sample of the same arm and split, a training-time augmentation). Under
each panel: the answer of the heads evaluated on that very image over their three training seeds (the registered
heads of the arm; for the tight mask, the heads trained and evaluated on masked crops). The context-swap heads are
evaluated on the unmodified crops, so the composite carries no answer; its panel names the class of the sample that
gave the surroundings. All panels are synthetic renders of the BIM; no real site image is shown. The plotted values
are in `data/sim_variants.csv`; the sha256 of every input and output is in `sim_variants_provenance.json`.
"""


def main() -> None:
    import matplotlib
    import PIL
    panels, first = build()
    FIGDATA.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    en_png, en_pdf, tr_png = FIG / "sim_variants.png", FIG / "sim_variants.pdf", REPORT / "sim_variants_tr.png"
    draw(panels, "en", en_png, en_pdf)
    draw(panels, "tr", tr_png)
    data_csv = FIGDATA / "sim_variants.csv"
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["class", "sample_id", "column", "arm", "variant", "split", "label", "image", "image_sha256",
                "answered_by", "pred_seed0", "pred_seed1", "pred_seed2", "p_true_seed0", "p_true_seed1",
                "p_true_seed2", "partner_id", "partner_label"])
    w.writerows(table_rows(panels))
    data_csv.write_text(buf.getvalue(), encoding="utf-8", newline="")
    cap = FIG / "sim_variants_caption.md"
    cap.write_text(CAPTION, encoding="utf-8", newline="\n")
    outputs = {rel(p): sha(p) for p in (en_png, en_pdf, tr_png, data_csv, cap)}
    me = Path(__file__).resolve()
    prov = {
        "script": rel(me), "script_sha256": sha(me),
        "what": "one simulator validation pose per class in the three registered arms and the two remedy variants "
                "of the clutter arm, with the answers of the heads evaluated on each image (descriptive)",
        "picks": first,
        "checks": CHECKS,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__, "pillow": PIL.__version__},
        "inputs": dict(sorted(INPUTS.items())),
        "outputs": outputs,
    }
    pp = FIG / "sim_variants_provenance.json"
    pp.write_text(json.dumps(prov, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    for p in panels:
        print("%-12s %s %-10s %s" % (p["cls"], p["sid"], p["col"], answer_text(p, TEXT["en"]).replace("\n", " ")))
    for k, v in outputs.items():
        print(v, k)
    print(sha(pp), rel(pp))
    print("checks passed: %d" % len(CHECKS))


if __name__ == "__main__":
    main()
