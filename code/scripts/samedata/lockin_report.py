"""Turkish results page of the lock-in analyses (lock-in protocol v1), one self-contained HTML file for a phone.

Command (project root, CPU only; reads JSON and figure files, writes one HTML file and one LOG.md line):
  python -B scripts/samedata/lockin_report.py --out NAME [--summary FILE.html] [input flags]
  -> work/out/samedata/lockin/report/NAME.html (an existing file is refused, nothing is overwritten)

Inputs. Each flag takes a path (absolute or relative to the project root) or 'none' to leave the input out; without
the flag the newest matching file is used (R1). A missing input gives its section a plain "henüz yok" note.
  --scores        work/out/samedata/realtest/scores3_s123*.json      frozen scorer, trained models
  --baselines     work/out/samedata/lockin/baselines_s123*.json      zero-shot and constant answers (section 1)
  --seeds         work/out/samedata/lockin/seeds_s123*.json          extra seeds (section 2)
  --progress      work/out/samedata/lockin/progress_s123*.json       floor progress error (section 3)
  --maps-from     a progress JSON whose plan maps are shown (R7)
  --simreal       work/out/samedata/lockin/simreal_gap*.json         sim-real gap (section 4)
  --posenoise     work/out/samedata/lockin/posenoise_s123*.json      pose-noise scores (section 5)
  --geometry      work/out/samedata/lockin/posenoise/geometry_s123*.json (not *unclipped*)
  --geometry-unclipped  work/out/samedata/lockin/posenoise/geometry_s123_unclipped*.json
  --twins         work/out/samedata/lockin/twins_summary*.json       Gauss twins (section 6)
  --robot         work/out/samedata/lockin/robot_summary*.json       robot tours (section 7)
  --robot-drive   work/out/samedata/lockin/robot_drive*.json         drive confirmation
  --robot-fig     work/out/samedata/lockin/robot_fig (folder); --robot-figset SIDECAR.json; --fig-format png|svg
  --summary       hand-written HTML inserted verbatim as the "Özet" section (a placeholder without it)

Rulings:
  R1 Default input = the newest matching file (modification time, then name). The drive file and the figure set
     default to the newest one made from the same tours file as the robot summary (sha256); failing that, the
     newest one, with a note on the page.
  R2 Every visible string is Turkish and plain. Arms, families, classes, storeys, variants and operating points
     pass through fixed name tables; an unknown key gets a generic name ("diğer ..."), never the key itself.
  R3 Before writing, the page without its data URIs, with HTML entities decoded, is scanned for internal codes
     (clip, crop, frame and test-set names, arm keys, element IDs, operating-point keys) and for en and em dashes;
     the generated lines are scanned again raw, base64 included. A hit refuses the page and nothing is written.
     The hand-written summary is part of the first scan; an embedded SVG's text is scanned too.
  R4 Family rows are plain means over the arms present. Intervals are copied from the files; none is added.
  R5 Figures: PNG (default) or SVG as base64 data URIs, wrapped at 100 characters and cut again inside any run
     that matches an internal-code pattern by chance (URL parsers drop ASCII newlines), so a plain search of the
     raw file finds no code. MP4 files are not embedded; their path is printed when it holds no internal code.
  R6 Page lines are at most 120 characters, except inside the verbatim summary.
  R7 Plan maps come from the chosen progress file when it lists maps, else from the newest progress file that
     does; the page says which prediction reading (scored crops or all crops) drew them.
  R8 Numbers: decimal comma, rounded half up from the stored value; intervals are written "a ile b".
  R9 A file that cannot be read as JSON gives its section (or its part: maps, drive file, figure set, geometry)
     an "okunamadı" note; the page is still built. The extra-seed headline names the best model among those
     with two or more seeds (a one-seed model has no mean over seeds).
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import glob
import hashlib
import html
import json
import os
import re
import sys
import traceback
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
ISAAC = os.path.join(REPO, "scripts", "isaac")

CLASSES = ("dokulmus", "kalipta", "filiz")
CLASS_TR = {"dokulmus": "dökülmüş", "kalipta": "kalıpta", "filiz": "filiz"}
FAMILIES = ("dino", "jepa", "vlm")
FAMILY_TR = {"dino": "DINOv2", "jepa": "V-JEPA 2", "vlm": "Qwen2.5-VL-3B (ince ayarlı)"}
ZS_TR = {"qwen25vl7b": "Qwen2.5-VL-7B (sıfır atış)", "qwen3vl8b": "Qwen3-VL-8B (sıfır atış)"}
ZS_ORDER = ("qwen25vl7b", "qwen3vl8b")
SIM_TR = {"isaac_varied": "Isaac Sim, çeşitli ışık", "isaac_even": "Isaac Sim, eşit ışık",
          "isaac_single": "Isaac Sim, tek ışık", "browser": "Tarayıcı", "sim25d": "2,5-B"}
ARM_ORDER = ("isaac_varied", "isaac_varied_nosite", "isaac_even", "isaac_even_nosite", "isaac_single",
             "isaac_single_nosite", "browser", "browser_nosite", "sim25d", "sim25d_nosite")
VARIANTS = ("window", "tight", "mask")
VARIANT_TR = {"window": "tam pencere", "tight": "sıkı", "mask": "dolgulu"}
POLICY_TR = {"R": ("Rastgele ilk bakış", "rastgele ilk bakış"), "H": ("En yakın bakış", "en yakın bakış"),
             "Q": ("Öğrenilmiş bakış kalitesi", "öğrenilmiş bakış kalitesi")}
GAP_TR = {"fd_pca": "Fréchet uzaklığı (PCA-64)", "fd_pca_debiased": "Fréchet uzaklığı, yanlılığı düzeltilmiş",
          "fd_full": "Fréchet uzaklığı (tam uzay)", "kid": "KID", "auc": "Alan sınıflandırıcısı AUC",
          "auc_pca": "Alan sınıflandırıcısı AUC (PCA-64)", "nn_cosine": "En yakın simülasyon kesitine benzerlik"}
SPACE_TR = {"vitb14": "DINOv2 ViT-B/14, başlıkların gördüğü özellik",
            "vitb14_cls": "DINOv2 ViT-B/14, yalnız CLS", "vits14_cls": "DINOv2 ViT-S/14, CLS (protokolün yazdığı)"}
MONTHS = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım",
          "Aralık")
LEVELS = ((0.0, 0.0), (0.05, 0.5), (0.10, 1.0), (0.25, 2.5), (0.50, 5.0))
ROBOT_OPS = ("R@0", "H@0", "Q@0", "R@0.9", "R@1", "R@sim", "H@sim", "Q@sim")

SAMEDATA = os.path.join("work", "out", "samedata")
INPUTS = {   # key: (folder under the project root, glob pattern, name part that excludes a file)
    "scores": (os.path.join(SAMEDATA, "realtest"), "scores3_s123*.json", None),
    "baselines": (os.path.join(SAMEDATA, "lockin"), "baselines_s123*.json", None),
    "seeds": (os.path.join(SAMEDATA, "lockin"), "seeds_s123*.json", None),
    "progress": (os.path.join(SAMEDATA, "lockin"), "progress_s123*.json", None),
    "simreal": (os.path.join(SAMEDATA, "lockin"), "simreal_gap*.json", None),
    "posenoise": (os.path.join(SAMEDATA, "lockin"), "posenoise_s123*.json", None),
    "geometry": (os.path.join(SAMEDATA, "lockin", "posenoise"), "geometry_s123*.json", "unclipped"),
    "geometry_unclipped": (os.path.join(SAMEDATA, "lockin", "posenoise"), "geometry_s123_unclipped*.json", None),
    "twins": (os.path.join(SAMEDATA, "lockin"), "twins_summary*.json", None),
    "robot": (os.path.join(SAMEDATA, "lockin"), "robot_summary*.json", None),
    "robot_drive": (os.path.join(SAMEDATA, "lockin"), "robot_drive*.json", None),
}
FIG_DIR = os.path.join(SAMEDATA, "lockin", "robot_fig")
REPORT_DIR = os.path.join(SAMEDATA, "lockin", "report")

FORBIDDEN = (   # R3: (pattern, what it is)
    (r"S2K", "klip veya kare adı"), (r"T\d{4}", "kesit kodu"), (r"bim\d*_s", "test seti adı"),
    (r"isaac_", "kol anahtarı"), (r"_nosite", "kol anahtarı"), (r"sim25d", "kol anahtarı"),
    (r"\bbrowser\b", "kol anahtarı"), (r"[\u2013\u2014]", "uzun tire"), (r"Kat_", "kat kodu"),
    (r"pred3", "dosya kodu"), (r"\b[RHQ]@", "çalışma noktası kodu"), (r"qwen25vl7b|qwen3vl8b", "model kodu"),
    (r"\b(?:const|always)_", "sabit cevap kodu"), (r"\b(?:dokulmus|kalipta|hatali)\b", "sınıf kodu"),
    (r"vit[bs]14", "uzay kodu"), (r"(?<![0-9A-Za-z_$])[0-3][0-9A-Za-z_$]{21}(?![0-9A-Za-z_$])", "eleman kimliği"),
)
FORBIDDEN_ANY = re.compile("|".join(f"(?:{p})" for p, _ in FORBIDDEN))
DATA_URI = re.compile(r"data:[a-z+./-]+;base64,[A-Za-z0-9+/=\s]+")
B64_WIDTH, MAX_LINE = 100, 120

CSS = """:root{--bg:#f6f7f4;--fg:#1d2320;--mut:#5b655f;--line:#d5dad3;--acc:#2f6f5e;--card:#fff;--warn:#8a5a12;
--ok:#1e6b3a;--okbg:#dff1e4;--no:#9b1c1c;--nobg:#f8dede}
@media (prefers-color-scheme:dark){:root{--bg:#141816;--fg:#e4e8e3;--mut:#9aa59e;--line:#2d3530;--acc:#7cc4ae;
--card:#1b201d;--warn:#e0b25c;--ok:#9be3b0;--okbg:#173b24;--no:#f3a5a5;--nobg:#4a1c1c}}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);
font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}
main{max-width:960px;margin:0 auto;padding:16px 14px 48px}
h1{font-size:1.45rem;line-height:1.25;margin:.2em 0}h2{font-size:1.15rem;margin:1.8em 0 .5em;color:var(--acc)}
h3{font-size:1rem;margin:1.2em 0 .4em}p{margin:.6em 0;max-width:72ch}.sub{color:var(--mut);margin-top:0}
nav ol{padding-left:1.3em;margin:.4em 0}nav li{margin:.25em 0}a{color:var(--acc)}
.st{color:var(--mut);font-size:.88rem}
.key{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;margin:12px 0}
.key div{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.key b{display:block;font-size:1.35rem;font-variant-numeric:tabular-nums}.key span{color:var(--mut);font-size:.85rem}
.wrap{overflow-x:auto;-webkit-overflow-scrolling:touch;border:1px solid var(--line);border-radius:8px;
background:var(--card);margin:.6em 0}
table{border-collapse:collapse;width:100%;font-size:.86rem}
th,td{padding:6px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font-weight:600;color:var(--mut)}td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tbody tr:last-child td{border-bottom:0}
details{margin:.7em 0;border:1px solid var(--line);border-radius:8px;background:var(--card);padding:0 10px}
summary{cursor:pointer;padding:9px 0;font-weight:600}details[open]{padding-bottom:10px}
.yok{color:var(--warn);font-weight:600}.note{color:var(--mut);font-size:.9rem}
.ok,.no{display:inline-block;padding:1px 8px;border-radius:6px;font-weight:700;letter-spacing:.02em}
.ok{color:var(--ok);background:var(--okbg)}.no{color:var(--no);background:var(--nobg)}
figure{margin:.8em 0}figure img{display:block;width:100%;height:auto;border:1px solid var(--line);border-radius:6px;
background:#fff}figcaption{color:var(--mut);font-size:.86rem;margin-top:.3em}
code{font-size:.85em;word-break:break-all}section{scroll-margin-top:8px}"""


class Raw(str):
    """HTML built here from escaped parts; inserted as it is."""


class Missing(Exception):
    """An input that the section needs is not there."""


# ------------------------------------------------------------------------------------------- names and numbers
def arm_tr(arm) -> str:
    arm = str(arm)
    base = arm[:-len("_nosite")] if arm.endswith("_nosite") else arm
    if base not in SIM_TR:
        return "diğer simülasyon"
    return SIM_TR[base] + (", şantiye öğeleri yok" if arm.endswith("_nosite") else "")


def arm_key(arm) -> tuple:
    return (ARM_ORDER.index(arm) if arm in ARM_ORDER else len(ARM_ORDER), str(arm))


def fam_tr(fam) -> str:
    return FAMILY_TR.get(fam, "diğer model")


def var_tr(var) -> str:
    return VARIANT_TR.get(var, "diğer kesit türü")


def const_tr(arm) -> str:
    c = str(arm).split("_", 1)[-1]
    return "hep " + CLASS_TR[c] if c in CLASS_TR else "diğer sabit cevap"


def storey_tr(test, idx=None) -> str:
    m = re.fullmatch(r"bim(\d+)?_s(\d+)", str(test))
    if m:
        return f"{int(m[2])}. kat" + (", 18 Kasım" if m[1] == "18" else "")
    return f"{idx + 1}. kat" if idx is not None else "kat"


def num(x, nd: int = 3) -> str:
    """Decimal comma, half up, a no-break space between thousands from 10000 on (R8)."""
    if x is None or isinstance(x, bool):
        return "yok"
    try:
        d = x if isinstance(x, Decimal) else Decimal(str(x))
        if not d.is_finite():
            return "yok"
        s = str(d.quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))
    except (InvalidOperation, ValueError, TypeError):
        return "yok"
    neg = s.startswith("-")
    ip, _, fp = s.lstrip("-").partition(".")
    if neg and set(ip + fp) <= {"0"}:
        neg = False
    if len(ip) > 4:
        ip = f"{int(ip):,}".replace(",", "\u00a0")
    return ("-" if neg else "") + ip + ("," + fp if fp else "")


def num_g(x, nd: int = 4) -> str:
    """Like num, trailing zeros dropped (thresholds, sigma levels)."""
    s = num(x, nd)
    if "," in s:
        s = s.rstrip("0").rstrip(",")
    return s


def pct(x, nd: int = 1) -> str:
    if x is None or isinstance(x, bool):
        return "yok"
    try:
        return "%" + num(Decimal(str(x)) * 100, nd)
    except (InvalidOperation, ValueError):
        return "yok"


def ci(v, nd: int = 3) -> str:
    if not isinstance(v, (list, tuple)) or len(v) != 2 or v[0] is None or v[1] is None:
        return ""
    return f"{num(v[0], nd)} ile {num(v[1], nd)}"


def mean(v):
    v = [float(x) for x in v if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return sum(v) / len(v) if v else None


def fnum(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def turkish_date(t: dt.datetime) -> str:
    return f"{t.day} {MONTHS[t.month - 1]} {t.year}, saat {t:%H:%M}"


# ------------------------------------------------------------------------------------------------ HTML pieces
def esc(x) -> str:
    return x if isinstance(x, Raw) else html.escape(str(x), quote=True)


def para(text, cls: str | None = None) -> list:
    return [(f'<p class="{cls}">' if cls else "<p>") + esc(text) + "</p>"]


def missing(text: str = "Bu bölümün sonuç dosyası henüz yok.") -> list:
    return para(text, "yok")


def table(head, rows, num_from: int = 1) -> list:
    out = ['<div class="wrap"><table>', "<thead><tr>"] + [f"<th>{esc(h)}</th>" for h in head]
    out += ["</tr></thead>", "<tbody>"]
    for r in rows:
        out.append("<tr>")
        out += [f'<td class="num">{esc(c)}</td>' if i >= num_from else f"<td>{esc(c)}</td>" for i, c in enumerate(r)]
        out.append("</tr>")
    return out + ["</tbody></table></div>"]


def details(summary: str, lines: list, open_: bool = False) -> list:
    return ["<details open>" if open_ else "<details>", f"<summary>{esc(summary)}</summary>"] + lines + ["</details>"]


def cards(items) -> list:
    out = ['<div class="key">']
    out += [f"<div><b>{esc(v)}</b><span>{esc(label)}</span></div>" for v, label in items]
    return out + ["</div>"]


def badge(ok) -> Raw | str:
    if ok is None:
        return "yok"
    return Raw('<span class="ok">GEÇTİ</span>') if ok else Raw('<span class="no">GEÇMEDİ</span>')


def visible(text: str) -> str:
    return DATA_URI.sub("data:", text)


def scan(text: str) -> list:
    """[(what, snippet)] of every forbidden token in text (R3)."""
    hits = []
    for pat, what in FORBIDDEN:
        for m in re.finditer(pat, text):
            a, b = max(0, m.start() - 30), min(len(text), m.end() + 30)
            hits.append((what, text[a:b].replace("\n", " ")))
    return hits


def b64_lines(b64: str) -> list:
    """Base64 text in lines of at most B64_WIDTH characters, each line cut again inside every run that matches an
    internal-code pattern (random runs such as T1234 or S2K occur in image data), so that even a plain search of
    the raw file finds none (R5). Newlines inside a data URI are dropped by the URL parser."""
    out = []
    for i in range(0, len(b64), B64_WIDTH):
        stack = [b64[i:i + B64_WIDTH]]
        while stack:
            s = stack.pop()
            m = FORBIDDEN_ANY.search(s)
            if m is None:
                out.append(s)
            else:                                   # cut after the first character of the run; recheck both parts
                stack += [s[m.start() + 1:], s[:m.start() + 1]]
    return out


def svg_text(data: bytes) -> str:
    """The character data of an SVG (tags removed), as a browser would show it."""
    s = data.decode("utf-8", "replace")
    s = re.sub(r"<style.*?</style>", " ", s, flags=re.S)
    return html.unescape(re.sub(r"<[^>]*>", " ", s))


def figure(path: str, alt: str, caption: str, fmt: str = "png") -> list:
    if not os.path.isfile(path):
        return para(f"{caption}: şekil dosyası bulunamadı.", "note")
    data = open(path, "rb").read()
    if fmt == "svg":
        if data.lstrip()[:5] not in (b"<?xml", b"<svg ", b"<svg>", b"<!DOC"):
            return para(f"{caption}: şekil dosyası SVG değil.", "note")
        hits = scan(svg_text(data))
        if hits:
            return para(f"{caption}: şeklin metninde iç kod var, gösterilmedi.", "note")
        mime = "image/svg+xml"
    else:
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            return para(f"{caption}: şekil dosyası PNG değil.", "note")
        mime = "image/png"
    chunks = b64_lines(base64.b64encode(data).decode("ascii"))
    return (["<figure>", f'<img loading="lazy" alt="{esc(alt)}" src="data:{mime};base64,'] + chunks[:-1]
            + [chunks[-1] + '">' if chunks else '">', f"<figcaption>{esc(caption)}</figcaption>", "</figure>"])


def wrap_line(line: str, width: int = MAX_LINE) -> list:
    """Break a long line at spaces outside quoted attribute values (whitespace there is collapsible)."""
    if len(line) <= width:
        return [line]
    out, start, last, in_tag, quote = [], 0, -1, False, None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif in_tag and ch in "\"'":
            quote = ch
        elif ch == "<":
            in_tag = True
        elif ch == ">":
            in_tag = False
        elif ch == " " and i > start:
            last = i
        if i - start >= width and last > start:
            out.append(line[start:last])
            start, last = last + 1, -1
    out.append(line[start:])
    return out


# ------------------------------------------------------------------------------------------------- inputs
def newest(root: str, key: str) -> str | None:
    folder, pattern, exclude = INPUTS[key]
    files = [f for f in glob.glob(os.path.join(glob.escape(os.path.join(root, folder)), pattern))
             if os.path.isfile(f) and not (exclude and exclude in os.path.basename(f))]
    return max(files, key=lambda f: (os.path.getmtime(f), os.path.basename(f))) if files else None


def resolve(root: str, value: str | None, key: str) -> str | None:
    if value is None:
        return newest(root, key)
    if value.lower() in ("none", "yok"):
        return None
    path = value if os.path.isabs(value) else os.path.join(root, value)
    if not os.path.isfile(path):
        raise SystemExit(f"--{key.replace('_', '-')}: {path} does not exist")
    return path


def load(path: str | None):
    if path is None:
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_input(path: str | None, key: str, bad: set):
    """load(path), or None with key added to bad when the file cannot be read as JSON (R9)."""
    try:
        return load(path)
    except (OSError, ValueError) as e:
        print(f"  unreadable --{key.replace('_', '-')}: {os.path.basename(path)}: {e}", file=sys.stderr)
        bad.add(key)
        return None


def dget(d, *keys):
    """d[k1][k2]... or None when a level is missing or not a dict (a file of an unexpected layout)."""
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def sha16(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def rel_path(root: str, path: str) -> str:
    try:
        return os.path.relpath(path, root).replace("\\", "/")
    except ValueError:
        return path.replace("\\", "/")


# ---------------------------------------------------------------------------------------------- sections
def model_name(fam, arm, var=None) -> str:
    s = f"{fam_tr(fam)}, {arm_tr(arm)}"
    return s + (f", {var_tr(var)}" if var else "")


def sec_scores(js, ctx) -> tuple:
    if js is None:
        raise Missing
    models = [m for m in js.get("models", []) if isinstance(m, dict)]
    known = [m for m in models if m.get("family") in FAMILIES and m.get("variant") in VARIANTS]
    tests = list(js.get("tests") or [])
    lc = js.get("label_counts") or {}
    tot = {c: sum(int((lc.get(t) or {}).get(c) or 0) for t in lc) for c in CLASSES}
    out = para(f"{num(js.get('scored_crops'), 0)} kesit puanlandı: {tot['dokulmus']} dökülmüş, {tot['kalipta']} "
               f"kalıpta, {tot['filiz']} filiz. Hatalı ve belirsiz işaretli kesitler puana girmez. Her satır bir "
               "model ailesinin simülasyon kolları üzerinden özetidir.")
    best = max(known, key=lambda m: fnum(m.get("balanced_accuracy")) or -1.0, default=None)
    if best:
        out += cards([(num(best.get("balanced_accuracy")), "En iyi dengeli doğruluk"),
                      (num(js.get("scored_crops"), 0), "Puanlanan kesit"), ("0,333", "Şans düzeyi")])
    rows = []
    for fam in FAMILIES:
        for var in VARIANTS:
            sel = [m for m in known if m["family"] == fam and m["variant"] == var]
            b = [fnum(m.get("balanced_accuracy")) for m in sel]
            b = [x for x in b if x is not None]
            if sel:
                rows.append([f"{fam_tr(fam)}, {var_tr(var)}", num(len(sel), 0), num(mean(b)),
                             num(min(b) if b else None), num(max(b) if b else None)])
    out += table(["Model ailesi ve kesit türü", "Kol", "Dengeli doğruluk, ortalama", "En düşük", "En yüksek"], rows)
    if best:
        out += para(f"En iyi model: {model_name(best['family'], best.get('arm'), best['variant'])}. Dengeli doğruluk "
                    f"{num(best.get('balanced_accuracy'))} (yüzde 95 aralığı {ci(best.get('balanced_accuracy_ci'))}), "
                    f"doğruluk {num(best.get('accuracy'))} (aralık {ci(best.get('accuracy_ci'))}), makro F1 "
                    f"{num(best.get('macro_f1'))}.")
    if len(known) < len(models):
        out += para(f"Tanınmayan {len(models) - len(known)} model satırı gösterilmedi.", "note")
    full = []
    for var in VARIANTS:
        sel = sorted([m for m in known if m["variant"] == var],
                     key=lambda m: (FAMILIES.index(m["family"]), arm_key(m.get("arm"))))
        if not sel:
            continue
        full += [f"<h3>{esc(var_tr(var).capitalize())}</h3>"]
        full += table(["Model ailesi", "Simülasyon", "Doğruluk", "Aralık", "Dengeli doğruluk", "Aralık", "Makro F1"]
                      + [storey_tr(t, i) for i, t in enumerate(tests)],
                      [[fam_tr(m["family"]), arm_tr(m.get("arm")), num(m.get("accuracy")), ci(m.get("accuracy_ci")),
                        num(m.get("balanced_accuracy")), ci(m.get("balanced_accuracy_ci")), num(m.get("macro_f1"))]
                       + [num(((m.get("per_storey") or {}).get(t) or {}).get("accuracy")) for t in tests]
                       for m in sel], num_from=2)
    if full:
        full += para("Kat sütunları o kattaki doğruluktur. Aralıklar yüzde 95 aralığıdır: doğrulukta Wilson, dengeli "
                     "doğrulukta 2000 tekrarlı önyükleme.", "note")
        out += details(f"Tüm modeller ({len(known)})", full)
    return "veri var", out


def sec_baselines(js, ctx) -> tuple:
    if js is None:
        raise Missing
    tests = list(js.get("tests") or [])
    zs = sorted([m for m in js.get("zeroshot") or [] if isinstance(m, dict)],
                key=lambda m: (ZS_ORDER.index(m.get("arm")) if m.get("arm") in ZS_ORDER else 9,
                               VARIANTS.index(m.get("variant")) if m.get("variant") in VARIANTS else 9))
    const = sorted([m for m in js.get("constant") or [] if isinstance(m, dict)],
                   key=lambda m: CLASSES.index(m.get("arm", "")[6:]) if m.get("arm", "")[6:] in CLASSES else 9)
    out = para("Sıfır atış modellerine ilk şantiyedeki istek aynen soruldu; geçersiz cevap yanlış sayılır. Sabit "
               "cevaplar her kesite aynı sınıfı verir; üç sınıfta dengeli doğrulukları tanım gereği 0,333'tür.")
    status = "veri var"
    if not zs:
        out += missing("Sıfır atış sonuçları henüz yok.")
        status = "kısmen"
    rows = []
    for m in zs:
        name = ZS_TR.get(m.get("arm"), "diğer sıfır atış modeli") + ("" if m.get("complete", True) else " (eksik)")
        rows.append([name, var_tr(m.get("variant")), num(m.get("accuracy")), ci(m.get("accuracy_ci")),
                     num(m.get("balanced_accuracy")), ci(m.get("balanced_accuracy_ci")), num(m.get("macro_f1")),
                     num(m.get("n_invalid"), 0)])
    for m in const:
        rows.append([const_tr(m.get("arm")), "fark etmez", num(m.get("accuracy")), ci(m.get("accuracy_ci")),
                     num(m.get("balanced_accuracy")), ci(m.get("balanced_accuracy_ci")), num(m.get("macro_f1")),
                     num(m.get("n_invalid"), 0)])
    trained = [r for r in js.get("table") or [] if isinstance(r, dict) and r.get("kind") == "trained_seed0"
               and r.get("variant") == "window" and r.get("family") in FAMILIES]
    for fam in FAMILIES:
        sel = [r for r in trained if r["family"] == fam]
        if sel:
            rows.append([f"{fam_tr(fam)}, {len(sel)} kolun ortalaması", var_tr("window"),
                         num(mean(r.get("accuracy") for r in sel)), "",
                         num(mean(r.get("balanced_accuracy") for r in sel)), "",
                         num(mean(r.get("macro_f1") for r in sel)), ""])
    bt = max(trained, key=lambda r: fnum(r.get("balanced_accuracy")) or -1.0, default=None)
    if bt:
        rows.append([f"En iyi eğitilmiş model: {model_name(bt['family'], bt.get('arm'))}", var_tr("window"),
                     num(bt.get("accuracy")), "", num(bt.get("balanced_accuracy")),
                     ci(bt.get("balanced_accuracy_ci")), num(bt.get("macro_f1")), ""])
    if rows:
        out += table(["Model", "Kesit türü", "Doğruluk", "Aralık", "Dengeli doğruluk", "Aralık", "Makro F1",
                      "Geçersiz cevap"], rows, num_from=2)
    per = [[ZS_TR.get(m.get("arm"), "diğer sıfır atış modeli"), var_tr(m.get("variant"))]
           + [num(((m.get("per_storey") or {}).get(t) or {}).get("accuracy")) for t in tests] for m in zs]
    per += [[const_tr(m.get("arm")), "fark etmez"]
            + [num(((m.get("per_storey") or {}).get(t) or {}).get("accuracy")) for t in tests] for m in const]
    if per:
        sh = [storey_tr(t, i) for i, t in enumerate(tests)]
        out += details("Kat başına doğruluk", table(["Model", "Kesit türü"] + sh, per, num_from=2)
                       + para("1. kat yalnız dökülmüş, 3. kat yalnız filiz içerdiği için sabit cevapların kat "
                              "değerleri yanıltıcıdır; karşılaştırma üç kat birlikte yapılır.", "note"))
    return status, out


def sec_seeds(js, ctx) -> tuple:
    if js is None:
        raise Missing
    fams = js.get("families") or {}
    models = [m for m in js.get("models") or [] if isinstance(m, dict) and m.get("family") in FAMILIES]
    out = para("DINOv2 ve V-JEPA 2 başlıkları her tohumda yeni bir dengeli örneklemle yeniden eğitildi; dil "
               "modelinde Isaac Sim, çeşitli ışık kolu yeni tohumla yeniden eğitildi. Tablo, tohum başına aile "
               "ortalamasını (tam pencere, dengeli doğruluk), ortalamayı ve standart sapmayı verir.")
    rows, spear = [], []
    for fam in FAMILIES:
        f = fams.get(fam)
        if not isinstance(f, dict):
            continue
        ps = f.get("mean_balanced_accuracy_per_seed") or {}
        rows.append([fam_tr(fam), ", ".join(str(s) for s in f.get("seeds") or []), num(len(f.get("arms") or []), 0),
                     "; ".join(f"tohum {s}: {num(v)}" for s, v in ps.items()), num(f.get("mean")), num(f.get("sd"))])
        for k, v in (f.get("spearman_between_seeds") or {}).items():
            a, _, b = str(k).partition("-")
            spear.append(f"{fam_tr(fam)} tohum {a} ile {b}: {num(v, 2)}")
    if not rows and not models:
        raise Missing
    out += table(["Model ailesi", "Tohumlar", "Kol", "Tohum başına ortalama", "Ortalama", "Standart sapma"], rows,
                 num_from=2)
    multi = [m for m in models if len(m.get("seeds") or []) > 1]     # a one-seed model is no mean over seeds
    best = max(multi or models, key=lambda m: fnum((m.get("mean") or {}).get("balanced_accuracy")) or -1.0,
               default=None)
    if best:
        out += para(f"En yüksek ortalama: {model_name(best['family'], best.get('arm'))}, dengeli doğruluk "
                    f"{num(best['mean'].get('balanced_accuracy'))} (standart sapma "
                    f"{num((best.get('sd') or {}).get('balanced_accuracy'))}, {len(best.get('seeds') or [])} tohum).")
    if spear:
        out += para("Kolların sıralamasının tohumlar arasındaki uyumu (Spearman): " + "; ".join(spear) + ".")
    full = []
    for m in sorted(models, key=lambda m: (FAMILIES.index(m["family"]), arm_key(m.get("arm")))):
        mn, sd, ps = m.get("mean") or {}, m.get("sd") or {}, m.get("per_seed") or {}
        full.append([fam_tr(m["family"]), arm_tr(m.get("arm")), num(len(m.get("seeds") or []), 0),
                     num(mn.get("balanced_accuracy")), num(sd.get("balanced_accuracy")), num(mn.get("accuracy")),
                     num(mn.get("macro_f1")),
                     "; ".join(f"{s}: {num((v or {}).get('balanced_accuracy'))}" for s, v in ps.items())])
    if full:
        out += details(f"Tüm modeller ({len(full)})",
                       table(["Model ailesi", "Simülasyon", "Tohum", "Dengeli doğruluk", "Standart sapma",
                              "Doğruluk", "Makro F1", "Tohum başına dengeli doğruluk"], full, num_from=2))
    return "veri var", out


def progress_label(m) -> tuple | None:
    """(name, variant text, group) of a progress model, or None for one that is not shown."""
    fam, var, arm, name, src = m.get("family"), m.get("variant"), m.get("arm"), m.get("name"), m.get("source")
    if src == "scorer" and fam in FAMILIES and var in VARIANTS:
        return model_name(fam, arm), var_tr(var), "scorer"
    if fam == "constant" or (fam == "const" and src == "extra"):
        return const_tr(arm), "fark etmez", "const_" + str(fam)
    if fam == "zs" and arm in ZS_TR:
        return ZS_TR[arm], var_tr(var), "zs"
    s = re.fullmatch(r"(dino|jepa|vlm)_seed(\d+)", str(name))
    if s and src == "extra" and var in VARIANTS:
        return f"{model_name(s[1], arm)}, tohum {int(s[2])}", var_tr(var), "seed"
    return None


def sec_progress(js, ctx) -> tuple:
    if js is None:
        raise Missing
    st = js.get("storeys") or {}
    tests = list(js.get("tests") or st)
    reading = js.get("pred_crops")
    rtxt = {"scored": "elemanın puanlanan kesitlerindeki", "all": "elemanın tüm kesitlerindeki"}.get(
        reading, "elemanın kesitlerindeki")
    out = para("Elemanın gerçek durumu, kesitlerindeki etiketlerin çoğunluğudur. Model tahmini, " + rtxt + " sınıf "
               "olasılıkları ortalamasının en büyüğüdür. İlerleme hatası, kat içindeki üç sınıf payında tahmin ile "
               "gerçek arasındaki farkların ortalamasıdır (yüzde puanı). Katlar eşit ağırlıkla birleştirildi; "
               "aralıklar elemanlar üzerinden önyükleme ile hesaplandı.")
    parts = []
    for i, t in enumerate(tests):
        s = st.get(t) or {}
        tc = s.get("true_counts") or {}
        cls = ", ".join(f"{tc[c]} {CLASS_TR[c]}" for c in CLASSES if tc.get(c))
        parts.append(f"{storey_tr(t, i)} {num(s.get('kept'), 0)} eleman" + (f" ({cls})" if cls else ""))
    if parts:
        out += para("Eleman sayısı: " + "; ".join(parts) + ".")
    models = [m for m in js.get("models") or [] if isinstance(m, dict) and isinstance(m.get("pooled"), dict)]
    labelled = [(m, progress_label(m)) for m in models]
    labelled = [(m, lab) for m, lab in labelled if lab]
    groups = {lab[2] for _, lab in labelled}
    rows = []
    for var in VARIANTS:
        for fam in FAMILIES:
            sel = [m for m, lab in labelled if lab[2] == "scorer" and m["family"] == fam and m["variant"] == var]
            if sel:
                rows.append([f"{fam_tr(fam)}, {len(sel)} kolun ortalaması", var_tr(var),
                             num(mean(m["pooled"].get("accuracy") for m in sel)),
                             num(mean(m["pooled"].get("progress_error_pp") for m in sel), 1)])
    cgroup = "const_constant" if "const_constant" in groups else "const_const"

    def cls_key(ml):
        c = str(ml[0].get("arm")).split("_", 1)[-1]
        return (ml[1][2] == "zs", CLASSES.index(c) if c in CLASSES else 9, ml[1][0], ml[1][1])
    for m, lab in sorted(labelled, key=cls_key):
        if lab[2] in (cgroup, "zs"):
            p = m["pooled"]
            rows.append([lab[0], lab[1], num(p.get("accuracy")), num(p.get("progress_error_pp"), 1)])
    out += table(["Model", "Kesit türü", "Eleman doğruluğu", "İlerleme hatası (puan)"], rows, num_from=2)
    if "zs" not in groups:
        out += para("Sıfır atış modellerinin eleman sonuçları henüz yok.", "note")
    brow = []
    for fam, mid in (js.get("best_window_arm_per_family") or {}).items():
        m = next((x for x in models if x.get("id") == mid), None)
        if m is None or fam not in FAMILIES:
            continue
        p = m["pooled"]
        brow.append([fam_tr(fam), arm_tr(m.get("arm")), num(p.get("accuracy")), ci(p.get("accuracy_ci_boot")),
                     num(p.get("progress_error_pp"), 1), ci(p.get("progress_error_ci_boot"), 1)])
    if brow:
        out += ["<h3>Her ailenin en iyi kolu (tam pencere)</h3>"]
        out += table(["Model ailesi", "Simülasyon", "Eleman doğruluğu", "Aralık", "İlerleme hatası (puan)",
                      "Aralık"], brow, num_from=2)
        out += para("En iyi kol test üzerinde seçildi; haritalar yalnızca örnek içindir. 1. kat yalnız dökülmüş, "
                    "3. kat yalnız filiz içerdiği için bu iki katta ilerleme hatası doğruluğun sabit bir işlevidir; "
                    "asıl bilgiyi 2. kat verir.", "note")
    full = []
    order = {"scorer": 0, cgroup: 1, "zs": 2, "seed": 3}
    for m, lab in sorted(labelled, key=lambda ml: (order.get(ml[1][2], 9), VARIANTS.index(ml[0]["variant"])
                                                   if ml[0].get("variant") in VARIANTS else 9,
                                                   FAMILIES.index(ml[0]["family"]) if ml[0].get("family") in
                                                   FAMILIES else 9, arm_key(ml[0].get("arm")))):
        if lab[2] not in order:
            continue
        p, per = m["pooled"], m.get("per_storey") or {}
        full.append([lab[0], lab[1], num(p.get("accuracy")), ci(p.get("accuracy_ci_boot")),
                     num(p.get("progress_error_pp"), 1), ci(p.get("progress_error_ci_boot"), 1)]
                    + [num((per.get(t) or {}).get("accuracy")) for t in tests])
    if full:
        out += details(f"Tüm modeller ({len(full)})",
                       table(["Model", "Kesit türü", "Eleman doğruluğu", "Aralık", "İlerleme hatası (puan)",
                              "Aralık"] + [storey_tr(t, i) for i, t in enumerate(tests)], full, num_from=2)
                       + para("Kat sütunları o kattaki eleman doğruluğudur.", "note"))
    status = "veri var"
    out += maps_block(ctx)
    return status, out


def maps_block(ctx) -> list:
    js, path = ctx.get("maps_js"), ctx.get("maps_path")
    if js is None:
        return ["<h3>Plan haritaları</h3>"] + missing("Plan haritalarının dosyası okunamadı." if "maps" in ctx.get(
            "bad", ()) else "Plan haritaları henüz yok.")
    reading = {"scored": "puanlanan kesitlerle", "all": "tüm kesitlerle"}.get(js.get("pred_crops"), "")
    out = ["<h3>Plan haritaları</h3>"]
    out += para("Dış halka elemanın gerçek durumunu, iç dolgu modelin tahminini gösterir; çarpı yanlış elemandır. "
                f"Haritalar {reading} yapılan tahminlerle çizildi"
                + (" (yukarıdaki tablodan farklı okuma)." if js.get("pred_crops") != ctx.get("progress_reading")
                   else ".") + " Model haritaları her ailenin en iyi kolunu gösterir.")
    by = {}
    for mp in js.get("maps") or []:
        if isinstance(mp, dict) and isinstance(mp.get("storey"), int):
            by.setdefault(mp["storey"], []).append(mp)
    root = ctx["root"]
    for k in sorted(by):
        figs = []

        def map_key(x):
            return (x.get("map") != "gercek", FAMILIES.index(x["map"]) if x.get("map") in FAMILIES else 9)
        for mp in sorted(by[k], key=map_key):
            if mp.get("map") == "gercek":
                cap = f"{k}. kat: gerçek durum"
            elif mp.get("map") in FAMILIES:
                arm = str(mp.get("model") or "").split("/")[-1]
                cap = (f"{k}. kat: {fam_tr(mp['map'])}, {arm_tr(arm)}; yanlış eleman "
                       f"{num(mp.get('wrong_elements'), 0)}")
            else:
                continue
            p = mp.get("path") or ""
            figs += figure(p if os.path.isabs(p) else os.path.join(root, p), cap, cap, "png")
        out += details(f"{k}. kat haritaları ({len(by[k])})", figs)
    if path and path != ctx.get("progress_path"):
        out += para("Haritalar başka bir ilerleme dosyasından alındı.", "note")
    return out


def sec_simreal(js, ctx) -> tuple:
    if js is None:
        raise Missing
    spaces = js.get("spaces") or {}
    main = spaces.get("vitb14") or next((s for s in spaces.values() if isinstance(s, dict) and s.get("main")), None)
    out = para("Her simülasyon kolunun 1500 ayrılmış kesiti ile 600 gerçek kesit arasındaki fark DINOv2 "
               "özellikleriyle ölçüldü. Beklenen yön negatiftir: fark büyüdükçe gerçek testteki dengeli doğruluk "
               "düşmeli. On kol, beş koşulun şantiye öğeli ve öğesiz çiftleridir; bu yüzden testin gücü düşüktür.")

    def corr_table(block) -> list:
        tests, holm = block.get("tests") or {}, block.get("holm_p") or {}
        rows = []
        for g in ("fd_pca", "kid", "auc"):
            row = [GAP_TR[g]]
            for fam in FAMILIES:
                t = tests.get(f"{g}/{fam}") or {}
                if t.get("rho") is None:
                    row.append("sıra ilişkisi yok")
                else:
                    p = t.get("p_exact", t.get("p_perm"))
                    row.append(f"ρ {num(t['rho'], 2)}; p {num(p, 3)}; Holm p {num(holm.get(f'{g}/{fam}'), 3)}")
            rows.append(row)
        return table(["Fark ölçüsü"] + [fam_tr(f) for f in FAMILIES], rows)

    prim = js.get("primary")
    if isinstance(prim, dict):
        out += [f"<h3>{esc(SPACE_TR.get(prim.get('space'), 'Ana özellik uzayı'))}</h3>"]
        out += corr_table(prim)
        out += para("Hücreler, fark ölçüsü ile ailenin on koldaki dengeli doğruluğu arasındaki Spearman sıra "
                    "korelasyonunu, kesin permütasyon p değerini ve dokuz testlik Holm düzeltmesini verir.", "note")
    pps = js.get("primary_protocol_space")
    if isinstance(pps, dict) and not pps.get("missing"):
        out += [f"<h3>{esc(SPACE_TR.get(pps.get('space'), 'Protokolün özellik uzayı'))}</h3>"] + corr_table(pps)
    elif "vits14_cls" in (js.get("spaces_missing") or []) or (isinstance(pps, dict) and pps.get("missing")):
        out += para("Protokolün yazdığı ViT-S/14 uzayı bu dosyada yok.", "note")
    if isinstance(main, dict):
        arms = ((main.get("real_sets") or {}).get("all") or {}).get("arms") or {}
        sm = min(arms, key=lambda a: fnum((arms[a] or {}).get("fd_pca")) or float("inf"), default=None)
        if sm is not None:
            out += para(f"En küçük Fréchet uzaklığı: {arm_tr(sm)}, {num(arms[sm].get('fd_pca'), 2)} (yüzde 95 aralığı "
                        f"{ci(arms[sm].get('fd_pca_ci95'), 2)}).")
        rows = [[arm_tr(a), num(v.get("fd_pca"), 2), ci(v.get("fd_pca_ci95"), 2), num(v.get("fd_pca_debiased"), 2),
                 num(v.get("kid"), 4), num(v.get("auc"), 3), num(v.get("nn_cosine"), 3)]
                for a, v in sorted(arms.items(), key=lambda kv: arm_key(kv[0])) if isinstance(v, dict)]
        if rows:
            out += details("Kollara göre fark (ana uzay, 600 gerçek kesit)",
                           table(["Simülasyon", "Fréchet (PCA-64)", "Aralık", "Yanlılığı düzeltilmiş", "KID", "AUC",
                                  "Benzerlik"], rows)
                           + para("Fréchet aralığı yarı örneklemeyle bulundu. Benzerlik, gerçek kesitlerin en yakın "
                                  "simülasyon kesitine kosinüs benzerliğinin ortalamasıdır.", "note"))
        corr = ((main.get("real_sets") or {}).get("all") or {}).get("spearman_balanced_accuracy") or {}
        rows = []
        for g in ("fd_pca_debiased", "fd_full", "auc_pca", "nn_cosine"):
            if g in corr:
                rows.append([GAP_TR[g]] + [("sıra ilişkisi yok" if (corr[g].get(f) or {}).get("rho") is None else
                                            f"ρ {num(corr[g][f]['rho'], 2)}") for f in FAMILIES])
        pcl = (main.get("per_class") or {}).get("arms") or {}
        crow = [[arm_tr(a)] + [num(((v.get(c) or {}).get("fd_pca16")), 2) for c in CLASSES]
                + [num(v.get("mean_fd_pca16"), 2)] for a, v in sorted(pcl.items(), key=lambda kv: arm_key(kv[0]))
                if isinstance(v, dict)]
        extra = []
        if rows:
            extra += ["<h3>İkincil ölçüler</h3>"] + table(["Fark ölçüsü"] + [fam_tr(f) for f in FAMILIES], rows)
        if crow:
            extra += ["<h3>Sınıf başına Fréchet uzaklığı (PCA-16)</h3>"]
            extra += table(["Simülasyon"] + [CLASS_TR[c] for c in CLASSES] + ["Ortalama"], crow)
            extra += para("Gerçek sınıflar katlara bağlıdır; sınıf farkı kat farkıyla karışır.", "note")
        if extra:
            out += details("İkincil ölçüler ve sınıf başına fark", extra)
    return "veri var", out


def sec_posenoise(js, ctx) -> tuple:
    geo_js, unc = ctx.get("geometry_js"), ctx.get("geometry_unclipped_js")
    geo_bad = [k for k in ("geometry", "geometry_unclipped") if k in ctx.get("bad", ())]
    if js is None and geo_js is None and unc is None:
        if geo_bad:
            return "okunamadı", missing("Pencere geometrisi dosyası okunamadı; model sonuçları henüz yok.")
        raise Missing
    levels = [(lv.get("sigma_t_m"), lv.get("sigma_r_deg")) for lv in (js or {}).get("levels") or []] or list(LEVELS)
    head = ["Model"] + [f"Düzey {k} ({num_g(t, 2)} m, {num_g(r, 1)}°)" for k, (t, r) in enumerate(levels)]
    out = para("Her kesitin kayıtlı kamera konumu rastgele bozuldu, eleman kutusu yeniden izdüşürüldü ve pencere aynı "
               "kareden yeniden kesildi; etiket değişmez. Düzeyler artan konum ve açı gürültüsüdür (standart sapma).")
    status = "veri var"
    if js is None:
        out += missing("Model sonuçları henüz yok; aşağıda yalnız pencere geometrisi var.")
        status = "kısmen"
    else:
        tb = js.get("balanced_accuracy_by_level") or {}
        recs = [m for m in js.get("models") or [] if isinstance(m, dict)]
        rows = []
        for fam in FAMILIES:
            keys = sorted([k for k in tb if k.split("/")[0] == fam], key=lambda k: arm_key(k.split("/", 1)[-1]))
            if not keys:
                continue
            if len(keys) == 1:
                name = model_name(fam, keys[0].split("/", 1)[-1])
            else:
                name = f"{fam_tr(fam)}, {len(keys)} kolun ortalaması"
            rows.append([name] + [num(mean(tb[k][i] for k in keys if i < len(tb[k]))) for i in range(len(levels))])
        out += ["<h3>Dengeli doğruluk</h3>"] + table(head, rows)
        last = len(levels) - 1
        cand = [k for k in tb if k.split("/")[0] in FAMILIES and len(tb[k]) > last and tb[k][last] is not None]
        if cand:
            bk = max(cand, key=lambda k: tb[k][last])
            fam, arm = bk.split("/", 1)
            r = next((m for m in recs if m.get("family") == fam and m.get("arm") == arm and m.get("level") == last),
                     {})
            d = r.get("difference_to_level0") or {}
            out += para(f"En yüksek düzeyde en iyi model: {model_name(fam, arm)}, dengeli doğruluk "
                        f"{num(r.get('balanced_accuracy', tb[bk][last]))} (yüzde 95 aralığı "
                        f"{ci(r.get('balanced_accuracy_ci'))}); 0. düzeye göre fark {num(d.get('difference'))} "
                        f"(aralık {ci(d.get('ci'))}).")
        if js.get("missing_predictions"):
            out += para(f"Eksik tahmin dosyası: {len(js['missing_predictions'])}.", "note")
        full = []
        for k in sorted(tb, key=lambda k: (FAMILIES.index(k.split("/")[0]) if k.split("/")[0] in FAMILIES else 9,
                                           arm_key(k.split("/", 1)[-1]))):
            fam, arm = k.split("/", 1)
            if fam not in FAMILIES:
                continue
            r = next((m for m in recs if m.get("family") == fam and m.get("arm") == arm and m.get("level") == last),
                     {})
            full.append([model_name(fam, arm)] + [num(x) for x in tb[k]]
                        + [ci((r.get("difference_to_level0") or {}).get("ci"))])
        if full:
            out += details(f"Tüm modeller ({len(full)})",
                           table(head + [f"Düzey {last} ile 0 farkının aralığı"], full)
                           + para("Penceresi kalmayan kesit yanlış sayıldı.", "note"))
    geo = (js or {}).get("geometry") or (geo_js or {}).get("geometry") or {}
    grows = []
    if geo:
        g = [geo.get(str(k)) or {} for k in range(len(levels))]
        grows.append(["IoU 0,5 altı payı, kesildiği hâliyle"]
                     + [pct((x.get("all") or {}).get("share_iou_below_0.5")) for x in g])
    if unc:
        sh = ((unc.get("share_below_0.5_by_level") or {}).get("unclipped") or {}).get("all") or []
        grows.append(["IoU 0,5 altı payı, kırpılmamış pencere"]
                     + [pct(sh[k]) if k < len(sh) else "yok" for k in range(len(levels))])
    if geo:
        grows.append(["Ortanca IoU, kesildiği hâliyle"] + [num((x.get("all") or {}).get("iou_median")) for x in g])
        grows.append(["Penceresi kalmayan kesit"] + [num(sum(int(v or 0) for s, v in ((x.get("all") or {}).get(
            "status") or {}).items() if s != "ok"), 0) for x in g])
    if grows:
        out += ["<h3>Pencere geometrisi</h3>"] + table(["Ölçü"] + head[1:], grows)
        out += para("IoU, bozulmuş pencerenin özgün pencereyle örtüşmesidir. Kesildiği hâliyle: kare sınırına "
                    "kırpılmış pencereler (modelin gördüğü). Kırpılmamış: kare dışına taşan kısım dahil, ilk "
                    "şantiyenin okuması. Paylar 600 kesit üzerindendir.", "note")
    elif js is None:
        raise Missing
    if geo_bad:
        out += para("Pencere geometrisi dosyalarından biri okunamadı.", "note")
    return status, out


def sec_twins(js, ctx) -> tuple:
    if js is None:
        raise Missing
    bar = (js.get("bar") or {}).get("bar_db", 20.0)
    rows = []
    for r in sorted([r for r in js.get("storeys") or [] if isinstance(r, dict)], key=lambda r: r.get("storey") or 0):
        k = r.get("storey")
        rows.append([f"{k}. kat" if isinstance(k, int) else "kat", num(r.get("n_eval"), 0),
                     num(r.get("psnr_mean_db"), 2), num(r.get("psnr_median_db"), 2), num(r.get("ssim_mean"), 3),
                     pct(r.get("uncovered_share_mean")), badge(r.get("pass"))])
    out = para("Her katın yürüyüşünden bir Gauss ikizi eğitildi. Zaman sırasıyla her 8. kayıtlı kare eğitimden "
               f"ayrıldı ve ikizden yeniden çizildi. Eşik: her katın ortalama PSNR değeri en az {num_g(bar, 1)} dB.")
    ap = js.get("all_pass")
    mm = num(js.get("mean_of_storey_means_psnr_db"), 2)
    out += cards([(mm + " dB" if mm != "yok" else mm, "Kat ortalamalarının ortalaması"),
                  (("GEÇTİ" if ap else "GEÇMEDİ") if ap is not None else "yok", "Üç katta eşik")])
    out += table(["Kat", "Ayrılan kare", "Ortalama PSNR (dB)", "Ortanca PSNR (dB)", "SSIM", "Boş kalan piksel",
                  "Eşik"], rows)
    out += para("Eşik her kat için ayrı değerlendirilir; kat ortalamalarının ortalaması yalnız betimleyicidir. "
                "Ayrılan kareler zaman içinde ardışık olduğundan aralık verilmedi.", "note")
    return "veri var", out


def op_tr(op, lower: bool = False, tau_from_sim: bool = False, tau=None) -> str:
    m = re.fullmatch(r"([RHQ])@(.+)", str(op))
    if not m or m[1] not in POLICY_TR:
        return "diğer çalışma noktası"
    pol = POLICY_TR[m[1]][1 if lower else 0]
    if m[2] == "sim" or tau_from_sim:
        return pol + " (simülasyonda öğrenilen eşik" + (f" {num_g(tau)})" if tau is not None else ")")
    try:
        t = float(m[2])
    except ValueError:
        return pol
    return pol + (" (yeniden bakış yok)" if t == 0 else f" (eşik {num_g(t)})")


def contrast_tr(c) -> str:
    a, sep, b = str(c).partition(" - ")
    return f"{op_tr(a)} eksi {op_tr(b, lower=True)}" if sep else "diğer karşılaştırma"


def sec_robot(js, ctx) -> tuple:
    if js is None:
        raise Missing
    src = js.get("source") or {}
    out = para("Robot her katta plan üzerinde A* ile dolaşır ve her elemanın durumunu bildirir. Sayılar 3 başlangıç "
               "noktası ve tur tohumları üzerinden ortalamadır; aralıklar elemanlar üzerinden önyükleme ile "
               "hesaplandı. Yeniden bakış, birleşik güven eşiğin altındaysa elemana en çok 3 bakışa kadar yeniden "
               "bakmaktır.")
    sto = [s for s in js.get("storeys") or [] if isinstance(s, dict)]
    if sto:
        out += para("Katlar: " + "; ".join(f"{i + 1}. kat {num(s.get('elements'), 0)} eleman, "
                                           f"{num(s.get('views'), 0)} bakış" for i, s in enumerate(sto)) + ".")
    fo = [f for f in js.get("family_over_arms") or [] if isinstance(f, dict) and f.get("family") in FAMILIES]
    ops = [o for o in ROBOT_OPS if any(f.get("op_group") == o for f in fo)]
    rows = []
    for o in ops:
        sel = {f["family"]: f for f in fo if f.get("op_group") == o}
        cells = []
        for fam in FAMILIES:
            a = (sel.get(fam) or {}).get("accuracy") or {}
            cells.append(f"{num(a.get('mean'))} (ss {num(a.get('sd'))})" if a else "yok")

        def rng(key, nd):
            lo = [fnum((f.get(key) or {}).get("min")) for f in sel.values()]
            hi = [fnum((f.get(key) or {}).get("max")) for f in sel.values()]
            lo, hi = [x for x in lo if x is not None], [x for x in hi if x is not None]
            if not lo or not hi:
                return "yok"
            a, b = num(min(lo), nd), num(max(hi), nd)
            return a if a == b else f"{a} ile {b}"
        rows.append([op_tr(o)] + cells + [rng("views_per_element", 2), rng("length_m", 1)])
    if rows:
        out += ["<h3>Eleman doğruluğu, aile ortalaması</h3>"]
        out += table(["İlk bakış ve yeniden bakış"] + [fam_tr(f) for f in FAMILIES] + ["Bakış / eleman", "Yol (m)"],
                     rows)
        out += para("ss: kollar arası standart sapma. Bakış sayısı ve yol, tüm modellerin en düşüğü ile en "
                    "yükseğidir; yol üç katın toplamıdır.", "note")
    rr = [r for r in js.get("rows") or [] if isinstance(r, dict) and r.get("family") in FAMILIES]
    r0 = [r for r in rr if r.get("op") == "R@0"]
    best = max(r0, key=lambda r: fnum(r.get("accuracy")) or -1.0, default=None)
    if best:
        out += para(f"Rastgele ilk bakışta, yeniden bakış olmadan en iyi model: "
                    f"{model_name(best['family'], best.get('arm'))}, eleman doğruluğu {num(best.get('accuracy'))} "
                    f"(yüzde 95 aralığı {ci(best.get('accuracy_ci95'))}), makro F1 {num(best.get('macro_f1'))}.")
    pf = [p for p in js.get("paired_family_over_arms") or [] if isinstance(p, dict) and p.get("family") in FAMILIES]
    if pf:
        prow = [[contrast_tr(p.get("contrast_group")), fam_tr(p["family"]), num((p.get("diff") or {}).get("mean")),
                 f"{num(p.get('arms_ci_above_0'), 0)} / {num(p.get('n_arms'), 0)}",
                 f"{num(p.get('arms_ci_below_0'), 0)} / {num(p.get('n_arms'), 0)}"] for p in pf]
        out += ["<h3>Eşleştirilmiş farklar</h3>"]
        out += table(["Karşılaştırma", "Model ailesi", "Ortalama fark", "Aralığı sıfırın üstünde", "Aralığı sıfırın "
                      "altında"], prow, num_from=2)
        out += para("Son iki sütun, farkın yüzde 95 aralığı sıfırın tamamen üstünde ya da altında kalan kol "
                    "sayısıdır.", "note")
    out += drive_block(ctx, src)
    out += robot_figures(ctx, src)
    if rr:
        def row_op(r):
            sim = bool(r.get("tau_from_sim"))
            return op_tr(r.get("op"), tau_from_sim=sim, tau=r.get("tau") if sim else None)
        full = [[fam_tr(r["family"]), arm_tr(r.get("arm")), row_op(r),
                 num(r.get("accuracy")), ci(r.get("accuracy_ci95")), num(r.get("macro_f1")),
                 num(r.get("views_per_element"), 2), num(r.get("length_m"), 1)]
                for r in sorted(rr, key=lambda r: (FAMILIES.index(r["family"]), arm_key(r.get("arm")),
                                                   "RHQ".find(str(r.get("policy"))), fnum(r.get("tau")) or 0.0))]
        out += details(f"Tüm satırlar ({len(full)})",
                       table(["Model ailesi", "Simülasyon", "İlk bakış ve yeniden bakış", "Eleman doğruluğu",
                              "Aralık", "Makro F1", "Bakış / eleman", "Yol (m)"], full, num_from=3))
    return "veri var", out


def drive_block(ctx, src) -> list:
    dj = ctx.get("robot_drive_js")
    out = ["<h3>Sürüş denetimi</h3>"]
    if dj is None:
        return out + missing("Sürüş denetimi dosyası okunamadı." if "robot_drive" in ctx.get("bad", ())
                             else "Sürüş denetimi dosyası henüz yok.")
    t = dj.get("totals") or {}
    out += para(f"Tek tekerlekli araç modeli {num(t.get('tours'), 0)} turu sürdü; {num(t.get('confirmed'), 0)} tur "
                f"doğrulandı. Hedeflerin {num(t.get('captured_unique'), 0)} / {num(t.get('goals_unique'), 0)} "
                f"tanesine ulaşıldı; çarpışma {num(t.get('collisions_unique'), 0)}, zaman aşımı "
                f"{num(t.get('timeout_unique'), 0)}. Engellere en küçük açıklık {num(t.get('min_clearance_m'), 3)} m "
                "(robot yarıçapı 0,30 m).")
    if dj.get("tours_sha256") and src.get("sha256") and dj.get("tours_sha256") != src.get("sha256"):
        out += para("Bu sürüş dosyası başka bir tur dosyasından yapıldı; sayıları ayrı okuyun.", "note")
    return out


def robot_figures(ctx, src) -> list:
    sc, root = ctx.get("figset_js"), ctx["root"]
    out = ["<h3>Tur şekilleri ve videolar</h3>"]
    if sc is None:
        out += missing("Tur şekillerinin dosyası okunamadı." if "robot_figset" in ctx.get("bad", ())
                       else "Tur şekilleri henüz yok.")
    else:
        figs = []
        for i, s in enumerate([s for s in sc.get("storeys") or [] if isinstance(s, dict)]):
            fmt = ctx.get("fig_format", "png")
            files = [f for f in s.get("files") or [] if str(f).lower().endswith("." + fmt)]
            text = [str(x) for x in s.get("text") or []]
            cap = ". ".join(text) if text else f"{i + 1}. kat turu"
            cap = cap if cap.endswith((".", ")")) else cap + "."
            if not files:
                figs += para(f"{i + 1}. kat: {fmt.upper()} şekli yok.", "note")
                continue
            f = files[0]
            figs += figure(f if os.path.isabs(f) else os.path.join(root, f), f"{i + 1}. kat tur şekli", cap, fmt)
        out += details(f"Tur şekilleri ({len(sc.get('storeys') or [])})", figs)
        if sc.get("tours_sha256") and src.get("sha256") and sc.get("tours_sha256") != src.get("sha256"):
            out += para("Bu şekiller başka bir tur dosyasından çizildi.", "note")
    vids = []
    fig_dir = ctx.get("fig_dir")
    for side in sorted(glob.glob(os.path.join(glob.escape(fig_dir), "tour_*.json"))) if fig_dir else []:
        try:
            v = load(side)
        except (OSError, ValueError):
            continue
        f = v.get("file") or ""
        p = f if os.path.isabs(f) else os.path.join(root, f)
        if not str(f).lower().endswith(".mp4") or not os.path.isfile(p):
            continue
        sec = (v.get("video") or {}).get("seconds")
        k = re.match(r"(\d+)\. kat$", str(v.get("storey") or ""))
        label = f"{k[1]}. kat" if k else "kat"
        shown, folder = rel_path(root, p), rel_path(root, os.path.dirname(p))
        if not scan(shown):
            where = shown
        elif not scan(folder):
            where = f"{folder} klasöründe (dosya adı iç kod içerdiği için yazılmadı)"
        else:
            where = "dosya yolu iç kod içerdiği için yazılmadı"
        vids.append(f"{label}, {op_tr(str(v.get('policy')) + '@' + str(v.get('tau') or 0), lower=True)}, "
                    f"{num(sec, 0)} sn: {where}")
    if vids:
        out += para("Demo videoları sayfaya gömülmedi; dosyaları bilgisayarda açın:")
        out += ["<ul>"] + [f"<li><code>{esc(x)}</code></li>" for x in vids] + ["</ul>"]
    else:
        out += missing("Demo videoları henüz yok.")
    return out


SECTIONS = (   # (anchor, heading, builder, input key)
    ("egitilmis", "Gerçek test: eğitilmiş modeller", sec_scores, "scores"),
    ("baslangic", "Sıfır atış ve sabit cevaplar", sec_baselines, "baselines"),
    ("tohum", "Ek tohumlar", sec_seeds, "seeds"),
    ("ilerleme", "Kat ilerleme hatası ve plan haritaları", sec_progress, "progress"),
    ("fark", "Simülasyon ile gerçek arasındaki fark", sec_simreal, "simreal"),
    ("gurultu", "Konum gürültüsüne duyarlılık", sec_posenoise, "posenoise"),
    ("ikiz", "Gauss ikizleri", sec_twins, "twins"),
    ("robot", "Robot turları", sec_robot, "robot"),
)


# ------------------------------------------------------------------------------------------------ build
def pick_matching(root: str, key: str, value, want_sha) -> str | None:
    """R1 for the drive file: newest made from the same tours file as the summary, else newest."""
    if value is not None:
        return resolve(root, value, key)
    folder, pattern, _ = INPUTS[key]
    files = sorted(glob.glob(os.path.join(glob.escape(os.path.join(root, folder)), pattern)),
                   key=lambda f: (os.path.getmtime(f), os.path.basename(f)), reverse=True)
    if want_sha:
        for f in files:
            try:
                if dget(load(f), "tours_sha256") == want_sha:
                    return f
            except (OSError, ValueError):
                continue
    return files[0] if files else None


def pick_figset(fig_dir: str | None, value, root: str, want_sha) -> str | None:
    if value is not None:
        return resolve(root, value, "robot_figset") if value.lower() not in ("none", "yok") else None
    if not fig_dir or not os.path.isdir(fig_dir):
        return None
    files = []
    for f in glob.glob(os.path.join(glob.escape(fig_dir), "plan_*.json")):
        try:
            js = load(f)
        except (OSError, ValueError):
            continue
        if dget(js, "format") == "lockin-robotviz-figures/1":
            files.append((js.get("tours_sha256") == want_sha, os.path.getmtime(f), os.path.basename(f), f))
    return max(files)[3] if files else None


def pick_maps(root: str, value, progress_path, progress_js, bad: set) -> tuple:
    if value is not None:
        p = resolve(root, value, "progress")
        return p, load_input(p, "maps", bad)
    if dget(progress_js, "maps"):
        return progress_path, progress_js
    folder, pattern, _ = INPUTS["progress"]
    files = sorted(glob.glob(os.path.join(glob.escape(os.path.join(root, folder)), pattern)),
                   key=lambda f: (os.path.getmtime(f), os.path.basename(f)), reverse=True)
    for f in files:
        try:
            js = load(f)
        except (OSError, ValueError):
            continue
        if dget(js, "maps"):
            return f, js
    return None, None


def build(args, root: str = REPO, now: dt.datetime | None = None, say=print) -> dict:
    name = re.sub(r"\.html$", "", args.out or "")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise SystemExit("--out NAME: letters, digits, '_', '-' or '.' only")
    out_dir = os.path.join(root, REPORT_DIR)
    out_path = os.path.join(out_dir, name + ".html")
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists; outputs are never overwritten")
    paths, data, bad = {}, {}, set()
    for key in INPUTS:
        if key == "robot_drive":
            continue
        paths[key] = resolve(root, getattr(args, key, None), key)
        data[key] = load_input(paths[key], key, bad)
    want = dget(data.get("robot"), "source", "sha256")
    paths["robot_drive"] = pick_matching(root, "robot_drive", getattr(args, "robot_drive", None), want)
    data["robot_drive"] = load_input(paths["robot_drive"], "robot_drive", bad)
    fig_dir = args.robot_fig if getattr(args, "robot_fig", None) else FIG_DIR
    fig_dir = None if fig_dir.lower() in ("none", "yok") else (fig_dir if os.path.isabs(fig_dir)
                                                               else os.path.join(root, fig_dir))
    paths["robot_figset"] = pick_figset(fig_dir, getattr(args, "robot_figset", None), root, want)
    maps_path, maps_js = pick_maps(root, getattr(args, "maps_from", None), paths["progress"], data["progress"], bad)
    paths["maps"] = maps_path
    ctx = {"root": root, "geometry_js": data["geometry"], "geometry_unclipped_js": data["geometry_unclipped"],
           "robot_drive_js": data["robot_drive"], "fig_dir": fig_dir, "bad": bad,
           "figset_js": load_input(paths["robot_figset"], "robot_figset", bad),
           "fig_format": getattr(args, "fig_format", "png") or "png", "maps_js": maps_js, "maps_path": maps_path,
           "progress_path": paths["progress"], "progress_reading": dget(data["progress"], "pred_crops")}
    summary = None
    if getattr(args, "summary", None):
        sp = args.summary if os.path.isabs(args.summary) else os.path.join(root, args.summary)
        if not os.path.isfile(sp):
            raise SystemExit(f"--summary: {sp} does not exist")
        summary = open(sp, encoding="utf-8-sig").read()          # a byte order mark is dropped
        paths["summary"] = sp
    now = now or dt.datetime.now()
    status, bodies = {}, {}
    for anchor, title, fn, key in SECTIONS:
        try:
            if key in bad:
                st, lines = "okunamadı", para("Sonuç dosyası okunamadı (geçerli JSON değil); bölüm gösterilemedi.",
                                              "yok")
            else:
                st, lines = fn(data.get(key), ctx)
        except Missing:
            st, lines = "henüz yok", missing()
        except Exception:                              # a file of an unexpected layout must not stop the page
            traceback.print_exc()
            st, lines = "okunamadı", para("Dosya beklenen biçimde değil; bölüm gösterilemedi.", "yok")
        src = paths.get(key)
        if key == "posenoise" and src is None:          # geometry alone: date its file
            src = paths.get("geometry") or paths.get("geometry_unclipped")
        if src and st != "henüz yok":
            when = dt.datetime.fromtimestamp(os.path.getmtime(src))
            lines = lines + para(f"Sonuç dosyasının tarihi: {turkish_date(when)}.", "note")
        status[anchor], bodies[anchor] = st, lines
    head = ["<!DOCTYPE html>", '<html lang="tr">', "<head>", '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            '<meta name="color-scheme" content="light dark">', "<title>İkinci şantiye testi: ek analizler</title>",
            "<style>"] + CSS.split("\n") + ["</style>", "</head>", "<body>", "<main>"]
    top = ["<h1>İkinci şantiye testi: ek analizler</h1>"]
    top += para("11 Kasım ziyaretinin üç katı; etiketler sizin. Sayfa " + turkish_date(now) + " tarihinde sonuç "
                "dosyalarından üretildi. Ondalık ayırıcı virgüldür; aralıklar yüzde 95 aralığıdır. Eksik bir sonuç "
                "dosyası bölümünde \u201chenüz yok\u201d diye belirtilir.", "sub")
    nav = ["<nav>", "<ol>", '<li><a href="#ozet">Özet</a> <span class="st">'
           + ("elle yazıldı" if summary is not None else "henüz yok") + "</span></li>"]
    nav += [f'<li><a href="#{a}">{esc(t)}</a> <span class="st">{esc(status[a])}</span></li>'
            for a, t, _, _ in SECTIONS]
    nav += ["</ol>", "</nav>"]
    sum_lines = ['<section id="ozet">', "<h2>Özet</h2>"]
    gen_before = head + top + nav + sum_lines
    if summary is None:
        summary_block = para("Özet henüz yok; ana bulgular elle yazılıp bu bölüme eklenecek.", "yok")
    else:
        summary_block = None
    gen_after = ["</section>"]
    for anchor, title, _, _ in SECTIONS:
        gen_after += [f'<section id="{anchor}">', f"<h2>{esc(title)}</h2>"] + bodies[anchor] + ["</section>"]
    prov = ["<!-- kaynak dosyalar (sha256 ilk 16):"]
    for key, p in paths.items():
        if p:
            base = os.path.basename(p)
            prov.append(f"  {key.replace('_', '-')}: {base if not scan(base) else '(ad gizli)'} {sha16(p)}")
    prov.append("-->")
    gen_after += para("Şekiller sayfaya gömülüdür; videolar gömülmedi. Sayfa, sonuç dosyalarından otomatik "
                      "üretildi; hiçbir sayı elle girilmedi (Özet dışında).", "note")
    gen_after += prov + ["</main>", "</body>", "</html>"]
    lines = wrap_all(gen_before + (summary_block or []))
    if summary is not None:
        lines += summary.replace("\r\n", "\n").rstrip("\n").split("\n")
    lines += wrap_all(gen_after)
    page = "\n".join(lines) + "\n"
    # R3: the shown text (entities decoded, so &ndash; counts as a dash), then the raw generated lines with their
    # base64 (b64_lines keeps it free of code-like runs; this is a self-check)
    hits = (scan(html.unescape(visible(page)))
            or scan("\n".join(wrap_all(gen_before + (summary_block or []) + gen_after))))
    if hits:
        for what, snip in hits[:20]:
            say(f"  forbidden ({what}): ...{snip}...")
        raise SystemExit(f"refused: {len(hits)} internal code(s) or dash(es) would show; nothing written")
    gen_text = visible("\n".join(top + nav + gen_after))
    gen_text = re.sub(r"<!--.*?-->|<[^>]*>|Qwen2\.5|Qwen3", " ", gen_text, flags=re.S)
    dec = [m.group(0) for m in re.finditer(r"\d\.\d", gen_text)]
    long_gen = max((len(x) for x in wrap_all(gen_before + gen_after)), default=0)
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "xb") as fh:
        fh.write(page.encode("utf-8"))
    return {"path": out_path, "status": status, "inputs": paths, "bytes": len(page.encode("utf-8")),
            "max_generated_line": long_gen, "decimal_points": dec,
            "summary": "elle yazıldı" if summary is not None else "yer tutucu"}


def wrap_all(lines) -> list:
    out = []
    for ln in lines:
        out += wrap_line(ln)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="page name; written to work/out/samedata/lockin/report/NAME.html")
    ap.add_argument("--summary", help="hand-written HTML for the Özet section, inserted verbatim")
    for key in INPUTS:
        ap.add_argument("--" + key.replace("_", "-"), dest=key, help=f"{INPUTS[key][1]} (path or 'none')")
    ap.add_argument("--maps-from", dest="maps_from", help="progress JSON whose plan maps are shown")
    ap.add_argument("--robot-fig", dest="robot_fig", help="robot figure folder (or 'none')")
    ap.add_argument("--robot-figset", dest="robot_figset", help="figure sidecar plan_*.json in the figure folder")
    ap.add_argument("--fig-format", dest="fig_format", choices=("png", "svg"), default="png")
    ap.add_argument("--root", default=REPO, help=argparse.SUPPRESS)
    ap.add_argument("--no-log", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    res = build(a, root=os.path.abspath(a.root))
    for anchor, title, _, key in SECTIONS:
        p = res["inputs"].get(key)
        print(f"  {res['status'][anchor]:<10} {title}  [{os.path.basename(p) if p else '-'}]")
    print(f"  summary: {res['summary']}; {res['bytes']} bytes; longest generated line {res['max_generated_line']}")
    if res["decimal_points"]:
        print(f"  warning: decimal points in page text: {res['decimal_points'][:10]}")
    if res["max_generated_line"] > MAX_LINE:
        print(f"  warning: a generated line has {res['max_generated_line']} characters (no space to break at)")
    print(res["path"])
    if not a.no_log:
        if ISAAC not in sys.path:
            sys.path.insert(0, ISAAC)
        import paths
        paths.log_line("lockin_report: Turkish results page " + rel_path(REPO, res["path"]) + " ("
                       + ", ".join(f"{a_}: {s}" for a_, s in res["status"].items()) + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
