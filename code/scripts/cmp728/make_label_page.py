#!/usr/bin/env python
"""Build the blind labeling page for CMP 728 column states.

Usage (from the project root; Kat_1 only until the user's D11 decision on Kat_2 is written in the protocol):
    python -B scripts/cmp728/make_label_page.py --manifest work/out/cmp728/real/crops_manifest.csv \
        --floors Kat_1 --out work/out/cmp728/labels/label_page.html --seed 0

Input is the real crops manifest (CONTRACTS.md v2, 'Real crops'), the floors to label and a seed. Output is ONE
self-contained HTML file plus <out>.provenance.json next to it. Every crop is embedded as a base64 JPEG, so the page
opens from disk with no server. The generator reads only these manifest columns: crop_id, variant, floor, tour,
column_id, frame, crop_path, sha256 (and the crop files). No other column is read or embedded, so no model output can
reach the page, and the finished page is checked to contain no "pred" text in any letter case before it is written.

The page (all on-screen text in Turkish) shows one column per screen: up to four of its crops side by side,
the floor name, a counter "k / N", the column id in small type, five answer buttons (keys 1-5), "Geri al"
(key Z) and "Dışa aktar". Pass 1 shows every column once; "Tekrar turu" then shows a seeded subset again in a
new seeded order with no pass-1 answer on screen. Progress is kept in localStorage under a key that identifies
this exact page (see decision 8); every storage call is wrapped in try/catch, and without storage the page still
works and says so. "Dışa aktar" downloads user_labels_pass1.json and user_labels_pass2.json.

Decisions where CONTRACTS.md and the task are silent:
 1. Manifest: the eight columns above are required (all are in the CONTRACTS v2 header that real_frames.py
    writes); every other column is ignored. Each row is checked: variant in {zero, noise}; tour a non-negative
    integer; floor a site_geom.FLOORS name; column_id = '<floor code>_<key>' with that floor's code (so a row cannot
    carry a column onto the wrong floor); crop_id = '<variant>_<column_id>_tour<k>' (CONTRACTS); crop_id unique;
    sha256 empty or 64 hex digits.
 2. Floors (protocol D11): --floors is required and names site_geom.FLOORS floors; only their rows are used. Kat_2
    is refused unless --kat2-released is given, because 46 Kat_2 columns are the PhD's sealed K2LAB test columns
    and course Kat_2 labels wait for the user's decision. The manifest itself is never filtered on disk, so
    manifest_sha256 stays the hash of the frozen crops manifest; the floors are recorded in the page data, both
    exports, the storage key and the provenance file.
 3. Crops shown: one crop per distinct frame of the column (a frame is one real view; per D4 several tours often
    reach the same view, and the 'noise' and 'zero' crops of a tour come from the same frame). For each frame the
    'zero' crop (the exact frozen P0 window) is shown, or, when the frame has none, the 'noise' crop of the lowest
    tour (ties: crop_id). Frames are ordered by the first tour that reached them, then by frame name; at most 4 are
    shown (with 3 tours there are at most 3 frames, so the cap never drops a view). The variant shown is recorded
    per image in the page data and the provenance file.
 4. Image bytes: a crop that is already a JPEG (RGB or grey, no EXIF rotation) with its longest side <= 768 px is
    embedded byte for byte, so the page shows exactly the scored 576x768 q90 crop and the embedded sha256 equals the
    manifest's. Anything else (another format, a larger image, EXIF rotation, CMYK) is decoded (EXIF orientation
    applied, alpha flattened onto white), shrunk with Lanczos only if its longest side exceeds 768 px (never
    enlarged) and encoded as JPEG quality 90 (the contract's crop quality); its embedded sha256 is recorded.
 5. Guard word in base64: base64 text can spell "pred" by chance (about 1 crop in 7 at 576x768). Re-aligning the
    bytes with a JPEG comment gives only 3 alignments of the entropy-coded data, which would still fail for about
    1 crop in 350, i.e. often on a page of 150 crops. So instead every case-insensitive "pred" in the base64 text is
    broken as "p~red"; "~" is not a base64 character, and the page removes every "~" before it uses the text. The
    decoded bytes are always exactly the embedded bytes.
 6. Pass-1 order: numpy default_rng([seed, 1]) shuffles each floor; the r-th of a floor's n columns gets the
    sort key (r + u) / n with u ~ U(0, 1) from the same generator, and all columns are sorted by that key.
    Each floor is spread evenly over the whole sequence even when floor sizes differ (plain round robin
    would end with a long run of the largest floor). With one floor this is a plain shuffle.
 7. Pass 2: n2 = min(N, max(10, ceil(N / 5))) in integer arithmetic; the subset is the first n2 entries of a
    permutation drawn from default_rng([seed, 2]), a stream independent of pass 1. Columns among the last 5
    screens of pass 1 are moved (in drawn order) to the end of pass 2, so no column is asked again right after it
    was answered.
 8. Storage key: "cmp728_labels_v2_<manifest sha256[:16]>_<floors joined by '+'>_seed<seed>_<layout[:12]>", where
    layout is the sha256 of the JSON of the floors, the page's (floor, column_id) list and both orders. Two pages
    that differ in anything the stored answers refer to get different keys, so opening one never cleans away the
    other's answers (the page drops stored answers for columns it does not show).
 9. Undo ("Geri al", key Z) removes the latest answer of the running pass and shows that column again.
    Pass-1 answers are locked once "Tekrar turu" starts, so the retest cannot revise pass 1.
10. Export: one click starts both downloads (the second 0.8 s later; per-file buttons help when a browser
    blocks the second). Each file holds {"labeler": "user", "pass": p, "items": [...]} as in CONTRACTS.md,
    items in that pass's screen order, each with the ISO time (UTC) of its answer. Extra top-level keys
    record provenance: complete, n_columns_in_pass, seed, floors, manifest_sha256, script_sha256 (of this file,
    which wrote the page that writes the labels), sha256_checked and exported_at.
11. crop_path is read relative to --root (default: the project root) unless it is absolute. The manifest sha256 is
    the sha256 of the crop file and is checked before a crop is embedded; an empty one is refused (v2 always has
    one). --no-sha256-check skips both checks and is recorded as sha256_checked = false in the page data, both
    exports and the provenance file.
12. Provenance: <out>.provenance.json (atomic) holds the script and manifest sha256, the seed, floors, flags, the
    html sha256 and size, the screen orders as (floor, column_id) pairs, and for each embedded crop its crop_id,
    variant, tour, frame, manifest sha256, source sha256, embedded sha256 and how it was embedded.

The page is a pure function of the manifest bytes, the crop files, the seed, the floors and this script, so
building it twice gives identical bytes. Nothing here starts a server or opens a port.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))      # the way site_geom.py finds croprule
import site_geom  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_REL = "scripts/cmp728/make_label_page.py"

# The manifest columns this page reads (a subset of the CONTRACTS v2 'Real crops' header). Nothing else is read.
MANIFEST_COLUMNS = ("crop_id", "variant", "floor", "tour", "column_id", "frame", "crop_path", "sha256")
VARIANT_RANK = {"zero": 0, "noise": 1}   # which crop of a frame is shown: the zero-noise P0 window first
KAT2 = "Kat_2"                           # protocol D11: needs --kat2-released
MAX_CROPS = 4
LONGEST_SIDE = 768                       # contract crops are 576x768: they are embedded unchanged
JPEG_QUALITY = 90                        # only for crops that must be re-encoded (the contract's crop quality)
B64_BREAK = "~"                          # not a base64 character; the page removes it (decision 5)
RETEST_MIN = 10
RETEST_DIVISOR = 5        # 20 % of the columns, rounded up
RECENCY_GAP = 5           # columns of the last 5 pass-1 screens go to the end of pass 2
STORAGE_PREFIX = "cmp728_labels_v2"
FORBIDDEN_TEXT = "pred"   # must not occur anywhere in the page, in any letter case
_HEX64 = re.compile(r"[0-9a-f]{64}")
_TOUR = re.compile(r"[0-9]+")

# (keyboard key, stored label value, button text)
CHOICES: tuple[tuple[str, str, str], ...] = (
    ("1", "starter_bars", "Filiz"),
    ("2", "formwork", "Kalıp"),
    ("3", "concrete", "Beton"),
    ("4", "mixed_unclear", "Karışık / emin değilim"),
    ("5", "not_a_column", "Kolon değil / kutu yanlış"),
)
BLIND_NOTE = "Bu sayfada hiçbir model tahmini yok. Her kolonun durumunu görüntüye bakarak seçin."


@dataclass(frozen=True)
class Crop:
    """One manifest row, reduced to the fields the page needs."""
    crop_id: str
    variant: str
    floor: str
    tour: int
    column_id: str
    frame: str
    crop_path: str
    sha256: str


@dataclass(frozen=True)
class Column:
    """All manifest crops of one (floor, column_id)."""
    floor: str
    column_id: str
    crops: tuple[Crop, ...]


# ----------------------------------------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def script_sha256() -> str:
    """sha256 of this file as it is on disk."""
    return sha256_bytes(Path(__file__).resolve().read_bytes())


def natural_key(text: str) -> tuple:
    """Sort key that puts "C2" before "C10". Pair it with the raw text to break ties ("C01" vs "C1")."""
    parts = re.split(r"(\d+)", text)
    return tuple(int(p) if i % 2 else p for i, p in enumerate(parts))


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write <path>.tmp, then os.replace it onto <path>."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def provenance_path(out: Path | str) -> Path:
    """<out>.provenance.json, next to the page."""
    out = Path(out)
    return out.with_name(out.name + ".provenance.json")


# ----------------------------------------------------------------------------------------------------------
# Manifest and floors
# ----------------------------------------------------------------------------------------------------------

def parse_manifest(text: str, source: str = "manifest") -> list[Crop]:
    """Parse the crops manifest CSV text (decision 1). Columns other than MANIFEST_COLUMNS are never read."""
    reader = csv.DictReader(io.StringIO(text, newline=""))
    header = reader.fieldnames or []
    missing = [c for c in MANIFEST_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"{source}: manifest lacks columns {missing}")
    crops: list[Crop] = []
    seen: set[str] = set()
    for line_no, row in enumerate(reader, start=2):
        def field(name: str) -> str:
            return row.get(name) or ""
        where = f"{source}:{line_no}"
        crop_id, variant, floor = field("crop_id").strip(), field("variant").strip(), field("floor")
        tour, column_id, frame = field("tour").strip(), field("column_id"), field("frame").strip()
        crop_path, sha = field("crop_path").strip(), field("sha256").strip().lower()
        for name, value in (("crop_id", crop_id), ("floor", floor), ("column_id", column_id), ("frame", frame),
                            ("crop_path", crop_path)):
            if not value.strip():
                raise ValueError(f"{where}: {name} must not be empty")
        if variant not in VARIANT_RANK:
            raise ValueError(f"{where}: variant must be one of {sorted(VARIANT_RANK)}, got {variant!r}")
        if not _TOUR.fullmatch(tour):
            raise ValueError(f"{where}: tour must be a non-negative integer, got {tour!r}")
        if floor not in site_geom.FLOORS:
            raise ValueError(f"{where}: floor {floor!r} is not one of {list(site_geom.FLOORS)}")
        code = site_geom.FLOORS[floor]["code"]
        if not column_id.startswith(code + "_") or len(column_id) <= len(code) + 1:
            raise ValueError(f"{where}: column_id {column_id!r} does not start with the code {code!r}_ of {floor}")
        expected_id = f"{variant}_{column_id}_tour{int(tour)}"
        if crop_id != expected_id:
            raise ValueError(f"{where}: crop_id {crop_id!r} differs from the contract id {expected_id!r}")
        if crop_id in seen:
            raise ValueError(f"{where}: crop_id {crop_id!r} repeats")
        if sha and not _HEX64.fullmatch(sha):
            raise ValueError(f"{where}: sha256 must be 64 hex digits, got {sha!r}")
        seen.add(crop_id)
        crops.append(Crop(crop_id=crop_id, variant=variant, floor=floor, tour=int(tour),
                          column_id=column_id,     # floor and column_id are kept exactly as written: labels join on them
                          frame=frame, crop_path=crop_path, sha256=sha))
    if not crops:
        raise ValueError(f"{source}: manifest has no rows")
    return crops


def check_floors(floors: Sequence[str], kat2_released: bool = False) -> list[str]:
    """Validate the requested floors (decision 2) and return them in site_geom.FLOORS order."""
    floors = list(floors)
    if not floors:
        raise ValueError("at least one floor is needed (--floors)")
    unknown = [f for f in floors if f not in site_geom.FLOORS]
    if unknown:
        raise ValueError(f"unknown floors {unknown}; known: {list(site_geom.FLOORS)}")
    if len(set(floors)) != len(floors):
        raise ValueError(f"floors repeat: {floors}")
    if KAT2 in floors and not kat2_released:
        raise ValueError("Kat_2 needs --kat2-released: protocol D11 keeps course Kat_2 labels waiting for the "
                         "user's decision (46 Kat_2 columns are sealed K2LAB test columns)")
    return [f for f in site_geom.FLOORS if f in floors]


def filter_floors(crops: Sequence[Crop], floors: Sequence[str]) -> list[Crop]:
    """The crops of the requested floors; every requested floor must have at least one crop."""
    kept = [c for c in crops if c.floor in floors]
    empty = [f for f in floors if not any(c.floor == f for c in kept)]
    if empty:
        raise ValueError(f"the manifest has no crop of floors {empty}")
    return kept


def group_columns(crops: Sequence[Crop]) -> list[Column]:
    """Group crops by (floor, column_id), in natural (floor, column_id) order."""
    groups: dict[tuple[str, str], list[Crop]] = {}
    for crop in crops:
        groups.setdefault((crop.floor, crop.column_id), []).append(crop)
    keys = sorted(groups, key=lambda k: (natural_key(k[0]), k[0], natural_key(k[1]), k[1]))
    return [Column(floor, column_id, tuple(groups[(floor, column_id)])) for floor, column_id in keys]


def select_crops(crops: Sequence[Crop], k: int = MAX_CROPS) -> list[Crop]:
    """One crop per distinct frame (decision 3): 'zero' first, else the lowest-tour 'noise' crop; at most k."""
    by_frame: dict[str, list[Crop]] = {}
    for crop in crops:
        by_frame.setdefault(crop.frame, []).append(crop)
    chosen = []
    for frame, group in by_frame.items():
        pick = min(group, key=lambda c: (VARIANT_RANK[c.variant], c.tour, natural_key(c.crop_id), c.crop_id))
        first_tour = min(c.tour for c in group)
        chosen.append(((first_tour, natural_key(frame), frame), pick))
    chosen.sort(key=lambda t: t[0])
    return [pick for _, pick in chosen][:k]


# ----------------------------------------------------------------------------------------------------------
# Orders
# ----------------------------------------------------------------------------------------------------------

def pass1_order(columns: Sequence[Column], seed: int) -> list[int]:
    """Indices into `columns`: shuffled within each floor, floors spread evenly over the sequence."""
    rng = np.random.default_rng([seed, 1])
    floors = sorted({c.floor for c in columns}, key=lambda f: (natural_key(f), f))
    keyed: list[tuple[float, int, int]] = []
    for floor_rank, floor in enumerate(floors):
        members = [i for i, c in enumerate(columns) if c.floor == floor]
        n = len(members)
        perm = rng.permutation(n)
        jitter = rng.random(n)
        for r in range(n):
            keyed.append(((r + float(jitter[r])) / n, floor_rank, members[int(perm[r])]))
    keyed.sort()
    return [i for _, _, i in keyed]


def retest_size(n_columns: int) -> int:
    """Pass-2 size: 20 % of the columns rounded up, at least 10, never more than all of them."""
    if n_columns < 0:
        raise ValueError("n_columns must be >= 0")
    return min(n_columns, max(RETEST_MIN, -(-n_columns // RETEST_DIVISOR)))


def pass2_order(order1: Sequence[int], seed: int, gap: int = RECENCY_GAP) -> list[int]:
    """Seeded retest subset in a new seeded order; columns of the last `gap` pass-1 screens go last."""
    n = len(order1)
    rng = np.random.default_rng([seed, 2])
    drawn = [int(i) for i in rng.permutation(n)[:retest_size(n)]]
    recent = {int(i) for i in order1[-gap:]} if gap > 0 else set()
    return [i for i in drawn if i not in recent] + [i for i in drawn if i in recent]


# ----------------------------------------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------------------------------------

def load_rgb(raw: bytes) -> Image.Image:
    """Decode an image file, apply EXIF orientation, and return it as RGB (alpha flattened onto white)."""
    with Image.open(io.BytesIO(raw)) as opened:
        im = ImageOps.exif_transpose(opened)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            flat = Image.new("RGB", rgba.size, (255, 255, 255))
            flat.paste(rgba, mask=rgba.getchannel("A"))
            return flat
        return im.convert("RGB")


def shrink_longest(im: Image.Image, side: int = LONGEST_SIDE) -> Image.Image:
    """Resize (Lanczos) so that the longest side is `side` pixels, only when it is longer; never enlarge."""
    w, h = im.size
    if max(w, h) <= side:
        return im
    if w >= h:
        size = (side, max(1, (h * side + w // 2) // w))
    else:
        size = (max(1, (w * side + h // 2) // h), side)
    return im.resize(size, Image.Resampling.LANCZOS)


def embed_bytes(raw: bytes) -> tuple[bytes, int, int, str]:
    """The JPEG bytes to embed for a crop file (decision 4): (bytes, width, height, 'original' | 'reencoded')."""
    with Image.open(io.BytesIO(raw)) as im:
        fmt, mode, size = im.format, im.mode, im.size
        orientation = im.getexif().get(0x0112, 1)
    if fmt == "JPEG" and mode in ("RGB", "L") and max(size) <= LONGEST_SIDE and orientation == 1:
        return raw, size[0], size[1], "original"
    im = shrink_longest(load_rgb(raw))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue(), im.width, im.height, "reencoded"


def b64_for_page(data: bytes, forbidden: str = FORBIDDEN_TEXT) -> str:
    """Base64 text of `data` in which every case-insensitive `forbidden` is broken by B64_BREAK (decision 5)."""
    text = base64.b64encode(data).decode("ascii")
    pattern = re.compile("(" + re.escape(forbidden[0]) + ")(?=" + re.escape(forbidden[1:]) + ")", re.IGNORECASE)
    text = pattern.sub(lambda m: m.group(1) + B64_BREAK, text)
    if forbidden.lower() in text.lower():
        raise RuntimeError(f"could not break {forbidden!r} in the base64 text")
    return text


def b64_decode_page(text: str) -> bytes:
    """Inverse of b64_for_page, as the page does it: drop every B64_BREAK, then decode strictly."""
    return base64.b64decode(text.replace(B64_BREAK, ""), validate=True)


# ----------------------------------------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------------------------------------

PAGE_CSS = r"""
:root {
  color-scheme: light dark;
  --vh: 100vh;
  --bg: #f4f5f7;
  --fg: #16181d;
  --muted: #5a6170;
  --panel: #ffffff;
  --line: #d2d7df;
  --btn: #ffffff;
  --btn-hover: #eef1f7;
  --btn-down: #dfe6f3;
  --accent: #1d55d6;
  --accent-fg: #ffffff;
  --note-bg: #fff4d6;
  --note-fg: #3f3000;
  --note-line: #e9cf86;
  --kbd: #e6e9ef;
  --warn: #9a4a00;
}
@supports (height: 100dvh) { :root { --vh: 100dvh; } }
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #101216;
    --fg: #e8eaef;
    --muted: #9ba3b2;
    --panel: #191c22;
    --line: #333a45;
    --btn: #1d2128;
    --btn-hover: #262c35;
    --btn-down: #2f3743;
    --accent: #85a8ff;
    --accent-fg: #0b1430;
    --note-bg: #2b2410;
    --note-fg: #f3e2ab;
    --note-line: #5d4e1e;
    --kbd: #2a3039;
    --warn: #f3b35e;
  }
}
[hidden] { display: none !important; }
* { box-sizing: border-box; }
html, body { margin: 0; }
body {
  background: var(--bg);
  color: var(--fg);
  font: 16px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  -webkit-text-size-adjust: 100%;
}
.wrap { width: 100%; padding: 12px 16px 0; }
h1 { font-size: 1.2rem; margin: 0 0 6px; }
h2 { font-size: 1.2rem; margin: 0 0 8px; }
.note {
  margin: 0 0 6px; padding: 8px 12px; border: 1px solid var(--note-line); border-radius: 8px;
  background: var(--note-bg); color: var(--note-fg); font-weight: 600;
}
.help { margin: 0 0 10px; color: var(--muted); font-size: .9rem; }
.bar { height: 4px; margin: 0 0 10px; border-radius: 2px; background: var(--line); overflow: hidden; }
.bar > div { width: 0; height: 100%; background: var(--accent); }
.top { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 16px; }
.where { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 14px; }
.floor { font-size: 1.5rem; font-weight: 700; }
.pass { color: var(--muted); font-weight: 600; }
.count { font-weight: 700; font-variant-numeric: tabular-nums; }
.tools { display: flex; flex-wrap: wrap; gap: 8px; }
.msg {
  position: fixed; top: 12px; left: 50%; z-index: 30; transform: translateX(-50%); max-width: calc(100vw - 32px);
  margin: 0; padding: 10px 16px; border-radius: 10px; background: var(--fg); color: var(--bg); font-weight: 600;
  box-shadow: 0 4px 16px rgba(0, 0, 0, .25);
}
.msg:empty { display: none; }
.storage-warn {
  margin: 0 0 8px; padding: 8px 12px; border: 1px solid var(--warn); border-radius: 8px; color: var(--warn);
  font-weight: 600;
}
.crops {
  display: grid; gap: 8px; margin-top: 12px; justify-content: center;
  grid-template-columns: repeat(var(--n), minmax(0, 560px));
}
.crops[data-n="1"] { --n: 1; }
.crops[data-n="2"] { --n: 2; }
.crops[data-n="3"] { --n: 3; }
.crops[data-n="4"] { --n: 4; }
.crops img {
  display: block; width: 100%; height: calc(var(--vh) - 380px); min-height: 220px; object-fit: contain;
  background: var(--panel); border: 1px solid var(--line); border-radius: 8px; cursor: zoom-in;
}
.colid { margin: 6px 0 0; color: var(--muted); font-size: .8rem; }
.choices {
  position: sticky; bottom: 0; z-index: 2; display: grid; gap: 8px;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  padding: 8px 0 calc(8px + env(safe-area-inset-bottom, 0px)); background: var(--bg);
}
button {
  font: inherit; color: var(--fg); background: var(--btn); border: 1px solid var(--line); border-radius: 10px;
  min-height: 48px; padding: 8px 14px; cursor: pointer; touch-action: manipulation;
  -webkit-tap-highlight-color: transparent;
}
button:hover { background: var(--btn-hover); }
button:active { background: var(--btn-down); }
button:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
.choice {
  display: flex; align-items: center; justify-content: center; gap: 10px; min-height: 68px;
  font-size: 1.1rem; font-weight: 600; line-height: 1.2; text-align: center;
}
.primary {
  min-height: 56px; padding: 10px 22px; border-color: transparent; background: var(--accent);
  color: var(--accent-fg); font-weight: 700;
}
.primary:hover, .primary:active { background: var(--accent); filter: brightness(1.08); }
kbd {
  font: 700 .85rem/1.2 ui-monospace, Consolas, "Courier New", monospace; padding: 2px 7px;
  border: 1px solid var(--line); border-radius: 6px; background: var(--kbd); color: var(--fg);
}
code { font-family: ui-monospace, Consolas, "Courier New", monospace; font-size: .9em; }
.panel { margin: 8px 0 12px; padding: 16px; border: 1px solid var(--line); border-radius: 12px; background: var(--panel); }
.panel p { margin: 0 0 10px; max-width: 75ch; }
.foot { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 16px; padding: 8px 0 20px; color: var(--muted); font-size: .85rem; }
.warn { color: var(--warn); font-weight: 600; }
.link { min-height: 44px; padding: 0 4px; border: 0; background: none; color: var(--muted); text-decoration: underline; }
.link:hover, .link:active { background: none; color: var(--fg); }
.zoom {
  position: fixed; inset: 0; z-index: 10; display: flex; align-items: center; justify-content: center;
  background: rgba(0, 0, 0, .9); cursor: zoom-out;
}
.zoom img { width: 100vw; height: var(--vh); object-fit: contain; }
@media (max-width: 700px) {
  h1 { font-size: 1.05rem; }
  .note { font-size: .9rem; }
  body.started .help { display: none; }
  .floor { font-size: 1.3rem; }
  .tools kbd { display: none; }
  .crops[data-n="3"], .crops[data-n="4"] { --n: 2; }
  .crops img { height: calc((var(--vh) - 420px) / 2); min-height: 130px; }
  .crops[data-n="1"] img, .crops[data-n="2"] img { height: calc(var(--vh) - 420px); min-height: 220px; }
  .choices { grid-template-columns: repeat(6, minmax(0, 1fr)); }
  .choice { grid-column: span 2; min-height: 56px; gap: 6px; padding: 6px 8px; font-size: 1rem; }
  .choice:nth-child(n+4) { grid-column: span 3; }
}
"""

PAGE_SCRIPT = r"""
"use strict";

// Labeling logic only. It never touches the page, so it can also run outside a browser.
function makeLabeler(data, store) {
  const cols = data.columns;
  const orders = { 1: data.order1, 2: data.order2 };
  const values = data.choices.map((c) => c.value);
  let state = emptyState();
  let lastWriteOk = false;

  function emptyState() { return { v: 1, l1: {}, l2: {}, p2: false }; }
  function keyOf(i) { return JSON.stringify([cols[i].floor, cols[i].column_id]); }
  function book(p) { return p === 1 ? state.l1 : state.l2; }
  function firstOpen(p) {
    const o = orders[p], b = book(p);
    for (let j = 0; j < o.length; j++) { if (!b[keyOf(o[j])]) return j; }
    return o.length;
  }
  function complete(p) { return firstOpen(p) === orders[p].length; }
  function answered(p) { const b = book(p); return orders[p].filter((i) => b[keyOf(i)]).length; }

  // Keep only well-formed answers for the columns of this page.
  function clean(raw) {
    const st = emptyState();
    if (!raw || typeof raw !== "object") return st;
    for (const p of [1, 2]) {
      const src = raw["l" + p];
      if (!src || typeof src !== "object") continue;
      const dst = p === 1 ? st.l1 : st.l2;
      for (const i of orders[p]) {
        const k = keyOf(i), e = src[k];
        if (e && typeof e === "object" && values.includes(e.label) && typeof e.time === "string") {
          dst[k] = { label: e.label, time: e.time };
        }
      }
    }
    st.p2 = raw.p2 === true;
    return st;
  }
  function load() {
    let raw = null;
    const text = store.read();
    if (typeof text === "string" && text) {
      try { raw = JSON.parse(text); } catch (e) { raw = null; }
    }
    state = clean(raw);
    if (state.p2 && !complete(1)) state.p2 = false;
  }
  function save() { lastWriteOk = store.write(JSON.stringify(state)) === true; }

  function phase() {
    if (!state.p2) return complete(1) ? "between" : "p1";
    return complete(2) ? "done" : "p2";
  }
  function current() {
    const ph = phase();
    if (ph !== "p1" && ph !== "p2") return null;
    const p = ph === "p1" ? 1 : 2;
    const j = firstOpen(p);
    const c = cols[orders[p][j]];
    return { pass: p, position: j, total: orders[p].length, floor: c.floor, column_id: c.column_id, images: c.images };
  }
  function answer(value, timeIso) {
    const cur = current();
    if (!cur || !values.includes(value)) return false;
    book(cur.pass)[keyOf(orders[cur.pass][cur.position])] = { label: value, time: timeIso || new Date().toISOString() };
    save();
    return true;
  }
  // Undo removes the latest answer of the running pass. Pass 1 is locked once the retest has started.
  function undo() {
    const p = state.p2 ? 2 : 1;
    const j = firstOpen(p) - 1;
    if (j < 0) return false;
    delete book(p)[keyOf(orders[p][j])];
    save();
    return true;
  }
  function startRetest() {
    if (phase() !== "between") return false;
    state.p2 = true;
    save();
    return true;
  }
  function exportObject(p, nowIso) {
    const b = book(p), items = [];
    for (const i of orders[p]) {
      const e = b[keyOf(i)];
      if (e) items.push({ floor: cols[i].floor, column_id: cols[i].column_id, label: e.label, time: e.time });
    }
    return {
      labeler: "user",
      pass: p,
      items: items,
      complete: items.length === orders[p].length,
      n_columns_in_pass: orders[p].length,
      seed: data.seed,
      floors: data.floors,
      manifest_sha256: data.manifest_sha256,
      script_sha256: data.script_sha256,
      sha256_checked: data.sha256_checked,
      exported_at: nowIso || new Date().toISOString(),
    };
  }
  function reset() { state = emptyState(); save(); }
  function counts() {
    return { done1: answered(1), total1: orders[1].length, done2: answered(2), total2: orders[2].length };
  }

  load();
  save();
  return {
    phase, current, answer, undo, startRetest, exportObject, reset, counts,
    reload: load,
    storageOk: () => lastWriteOk,
  };
}

// Every storage call is wrapped: with storage blocked (private window, cleared site data) the page still works.
function browserStore(key) {
  return {
    read() { try { return window.localStorage.getItem(key); } catch (e) { return null; } },
    write(text) { try { window.localStorage.setItem(key, text); return true; } catch (e) { return false; } },
  };
}

function startUi(data) {
  const lab = makeLabeler(data, browserStore(data.storage_key));
  const byId = (id) => document.getElementById(id);
  const el = {
    labelScreen: byId("label-screen"), between: byId("between-screen"), done: byId("done-screen"),
    where: byId("where"), floor: byId("floor"), pass: byId("pass"), count: byId("count"),
    crops: byId("crops"), colid: byId("colid"), bar: byId("bar"), msg: byId("msg"),
    storage: byId("storage-status"), storageWarn: byId("storage-warn"), zoom: byId("zoom"), zoomImg: byId("zoom-img"),
    exportPanel: byId("export-panel"), exportInfo: byId("export-info"),
  };
  const keyToValue = new Map(data.choices.map((c) => [c.key, c.value]));
  let shownAt = 0;
  let dirty = false;
  let msgTimer = 0;

  function say(text) {
    el.msg.textContent = text;
    clearTimeout(msgTimer);
    if (text) msgTimer = setTimeout(() => { el.msg.textContent = ""; }, 5000);
  }
  function openZoom(src) { el.zoomImg.src = src; el.zoom.hidden = false; }
  function closeZoom() {
    if (el.zoom.hidden) return;
    el.zoom.hidden = true;
    el.zoomImg.removeAttribute("src");
  }

  function render() {
    const ph = lab.phase(), cur = lab.current(), n = lab.counts();
    el.labelScreen.hidden = !cur;
    el.where.hidden = !cur;
    el.between.hidden = ph !== "between";
    el.done.hidden = ph !== "done";
    el.bar.style.width = (100 * (n.done1 + n.done2) / (n.total1 + n.total2)).toFixed(2) + "%";
    while (el.crops.firstChild) el.crops.removeChild(el.crops.firstChild);
    if (cur) {
      el.floor.textContent = cur.floor.replace(/_/g, " ");
      el.pass.textContent = cur.pass === 1 ? "1. tur" : "Tekrar turu";
      el.count.textContent = (cur.position + 1) + " / " + cur.total;
      el.colid.textContent = cur.column_id;
      el.crops.setAttribute("data-n", String(Math.min(cur.images.length, 4)));
      cur.images.forEach((im, k) => {
        const img = document.createElement("img");
        img.src = "data:image/jpeg;base64," + im.b64.replace(/~/g, "");  // "~" only breaks a chance guard word
        img.width = im.w;
        img.height = im.h;
        img.alt = "Görüntü " + (k + 1) + " / " + cur.images.length;
        img.addEventListener("click", () => openZoom(img.src));
        el.crops.appendChild(img);
      });
      document.title = el.pass.textContent + " " + el.count.textContent + " · Kolon durumu etiketleme";
    } else {
      document.title = "Kolon durumu etiketleme";
    }
    const ok = lab.storageOk();
    el.storage.textContent = ok ? "İlerleme bu tarayıcıda kendiliğinden kaydediliyor." : "Tarayıcı kaydı kullanılamıyor.";
    el.storage.className = ok ? "" : "warn";
    el.storageWarn.hidden = ok;
    document.body.classList.toggle("started", n.done1 + n.done2 > 0);
    shownAt = Date.now();
  }

  function choose(value) {
    if (Date.now() - shownAt < 250) return;  // a double tap must not also answer the next column
    if (lab.answer(value)) { dirty = true; say(""); render(); }
  }
  function undo() {
    if (lab.undo()) { dirty = true; say("Son cevap geri alındı."); render(); return; }
    say(lab.phase() === "p2" ? "Tekrar turu başladı; 1. tur cevapları artık değiştirilemez." : "Geri alınacak cevap yok.");
  }
  function download(name, obj) {
    try {
      const blob = new Blob([JSON.stringify(obj, null, 2) + "\n"], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = name;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 10000);
      return true;
    } catch (e) {
      return false;
    }
  }
  function exportPass(p) { return download("user_labels_pass" + p + ".json", lab.exportObject(p)); }
  function exportAll() {
    const n = lab.counts();
    const ok = exportPass(1);
    setTimeout(() => exportPass(2), 800);
    dirty = false;
    el.exportInfo.textContent = (ok ? "İndirme başlatıldı: " : "İndirme başlatılamadı: ") +
      "user_labels_pass1.json (1. tur, " + n.done1 + " / " + n.total1 + " kolon) ve " +
      "user_labels_pass2.json (Tekrar turu, " + n.done2 + " / " + n.total2 + " kolon).";
    el.exportPanel.hidden = false;
  }

  document.querySelectorAll("button[data-value]").forEach((b) => {
    b.addEventListener("click", () => { b.blur(); choose(b.getAttribute("data-value")); });
  });
  byId("undo").addEventListener("click", undo);
  byId("export").addEventListener("click", exportAll);
  byId("export-done").addEventListener("click", exportAll);
  byId("export-1").addEventListener("click", () => exportPass(1));
  byId("export-2").addEventListener("click", () => exportPass(2));
  byId("export-close").addEventListener("click", () => { el.exportPanel.hidden = true; });
  byId("start-retest").addEventListener("click", () => {
    if (lab.startRetest()) { dirty = true; say(""); render(); window.scrollTo(0, 0); }
  });
  byId("reset").addEventListener("click", () => {
    if (window.confirm("Bu sayfadaki bütün cevaplar silinsin mi? Bu işlem geri alınamaz.")) {
      lab.reset();
      dirty = false;
      el.exportPanel.hidden = true;
      say("Bütün cevaplar silindi.");
      render();
    }
  });
  el.zoom.addEventListener("click", closeZoom);
  document.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
    const t = e.target;
    if (t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName || "")) return;
    if (e.key === "Escape") { closeZoom(); el.exportPanel.hidden = true; return; }
    const m = /^(?:Digit|Numpad)([1-5])$/.exec(e.code || "");
    const k = keyToValue.has(e.key) ? e.key : (m ? m[1] : "");
    if (k) { e.preventDefault(); closeZoom(); choose(keyToValue.get(k)); return; }
    if (e.key === "z" || e.key === "Z") { e.preventDefault(); closeZoom(); undo(); }
  });
  window.addEventListener("storage", (e) => {
    if (e.key === data.storage_key) { lab.reload(); render(); }
  });
  window.addEventListener("beforeunload", (e) => {
    if (dirty && !lab.storageOk()) { e.preventDefault(); e.returnValue = ""; }
  });
  render();
}

if (typeof document !== "undefined") {
  startUi(JSON.parse(document.getElementById("page-data").textContent));
}
"""

PAGE_TEMPLATE = r"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="light dark">
<title>Kolon durumu etiketleme</title>
<style>@@CSS@@</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Kolon durumu etiketleme</h1>
    <p class="note">@@BLIND_NOTE@@</p>
    <p class="help">Her ekranda bir kolon var. Seçmek için bir düğmeye dokunun ya da <kbd>1</kbd>–<kbd>5</kbd> tuşuna basın; <kbd>Z</kbd> son cevabı geri alır. Büyütmek için görüntüye dokunun. Önce @@N1@@ kolonun hepsi gelir, sonra @@N2@@ kolonluk kısa bir tekrar turu.</p>
    <p class="storage-warn" id="storage-warn" hidden>Tarayıcı kaydı kullanılamıyor: cevaplarınız bu tarayıcıda saklanmıyor. Sayfayı kapatmadan önce Dışa aktar ile indirin.</p>
  </header>
  <div class="bar" aria-hidden="true"><div id="bar"></div></div>
  <div class="top">
    <div class="where" id="where">
      <span class="floor" id="floor"></span>
      <span class="pass" id="pass"></span>
      <span class="count" id="count" aria-live="polite"></span>
    </div>
    <div class="tools">
      <button type="button" id="undo" aria-keyshortcuts="Z">← Geri al <kbd>Z</kbd></button>
      <button type="button" id="export">Dışa aktar</button>
    </div>
  </div>
  <p class="msg" id="msg" aria-live="polite"></p>
  <section class="panel" id="export-panel" hidden>
    <p id="export-info"></p>
    <p>Bir dosya inmediyse tek tek indirin:</p>
    <div class="tools">
      <button type="button" id="export-1">1. tur dosyası</button>
      <button type="button" id="export-2">Tekrar turu dosyası</button>
      <button type="button" id="export-close">Kapat</button>
    </div>
  </section>
  <main>
    <section id="label-screen" hidden>
      <div class="crops" id="crops" data-n="1"></div>
      <p class="colid">kolon <span id="colid"></span></p>
      <div class="choices">
@@BUTTONS@@
      </div>
    </section>
    <section class="panel" id="between-screen" hidden>
      <h2>1. tur bitti</h2>
      <p>@@N1@@ kolonun hepsine cevap verdiniz.</p>
      <p>Şimdi <strong>Tekrar turu</strong>: bu kolonlardan @@N2@@ tanesi yeni bir sırayla yeniden gelecek. 1. turdaki cevaplarınız gösterilmez; her birini yeniden, görüntüye bakarak seçin.</p>
      <p>Tekrar turu başlayınca 1. tur cevapları değiştirilemez. Son cevabı düzeltmek isterseniz önce <kbd>Z</kbd> tuşuna basın.</p>
      <button type="button" class="primary" id="start-retest">Tekrar turuna başla</button>
    </section>
    <section class="panel" id="done-screen" hidden>
      <h2>Bitti, teşekkürler</h2>
      <p>İki tur da tamam. Dışa aktar ile iki dosyayı indirin: <code>user_labels_pass1.json</code> ve <code>user_labels_pass2.json</code>.</p>
      <button type="button" class="primary" id="export-done">Dışa aktar</button>
    </section>
  </main>
  <footer class="foot">
    <span id="storage-status"></span>
    <button type="button" class="link" id="reset">Bütün cevapları sil</button>
  </footer>
</div>
<div class="zoom" id="zoom" hidden><img id="zoom-img" alt="Büyütülmüş görüntü"></div>
<noscript><p class="wrap">Bu sayfa JavaScript ile çalışır; lütfen JavaScript'i açın.</p></noscript>
<script id="page-data" type="application/json">@@DATA@@</script>
<script>
@@SCRIPT@@
</script>
</body>
</html>
"""


def _json_for_script(obj: object) -> str:
    """JSON that is safe inside a <script> element: <, > and & are written as \\u escapes."""
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return text.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def render_page(data: dict) -> str:
    """Fill the page template with the page data (columns, orders, provenance)."""
    buttons = "\n".join(
        f'        <button type="button" class="choice" data-value="{value}" aria-keyshortcuts="{key}">'
        f"<kbd>{key}</kbd><span>{html.escape(text)}</span></button>"
        for key, value, text in CHOICES
    )
    page = PAGE_TEMPLATE
    for token, value in (
        ("@@CSS@@", PAGE_CSS),
        ("@@BLIND_NOTE@@", html.escape(BLIND_NOTE)),
        ("@@BUTTONS@@", buttons),
        ("@@N1@@", str(len(data["order1"]))),
        ("@@N2@@", str(len(data["order2"]))),
        ("@@SCRIPT@@", PAGE_SCRIPT.strip("\n")),
        ("@@DATA@@", _json_for_script(data)),  # last, so text from the manifest is never scanned for tokens
    ):
        page = page.replace(token, value)
    return page


def assert_page_clean(page: str) -> None:
    """Refuse a page that contains the forbidden text in any letter case."""
    pos = page.lower().find(FORBIDDEN_TEXT)
    if pos >= 0:
        context = page[max(0, pos - 30):pos + 30]
        raise RuntimeError(f"page contains {FORBIDDEN_TEXT!r} at character {pos} (near {context!r}); not written")


def layout_sha256(floors: Sequence[str], columns: Sequence[Column], order1: Sequence[int],
                  order2: Sequence[int]) -> str:
    """sha256 of what the stored answers refer to: floors, the (floor, column_id) list and both orders."""
    text = json.dumps({"floors": list(floors), "columns": [[c.floor, c.column_id] for c in columns],
                       "order1": list(order1), "order2": list(order2)}, ensure_ascii=False, separators=(",", ":"))
    return sha256_bytes(text.encode("utf-8"))


def build_page(manifest_path: Path | str, seed: int, floors: Sequence[str], *, root: Path | str = PROJECT_ROOT,
               check_sha256: bool = True, kat2_released: bool = False) -> tuple[str, dict]:
    """Build the page. Returns (html_text, provenance without the html hash). Nothing is written."""
    if seed < 0:
        raise ValueError("seed must be >= 0")
    floors = check_floors(floors, kat2_released)
    manifest_path, root = Path(manifest_path), Path(root)
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = sha256_bytes(manifest_bytes)
    all_crops = parse_manifest(manifest_bytes.decode("utf-8-sig"), str(manifest_path))
    crops = filter_floors(all_crops, floors)
    columns = group_columns(crops)
    order1 = pass1_order(columns, seed)
    order2 = pass2_order(order1, seed)

    page_columns, image_records = [], []
    for col in columns:
        images = []
        for crop in select_crops(col.crops):
            path = Path(crop.crop_path)
            path = path if path.is_absolute() else root / path
            raw = path.read_bytes()
            source_sha = sha256_bytes(raw)
            if check_sha256:
                if not crop.sha256:
                    raise ValueError(f"crop {crop.crop_id}: the manifest sha256 is empty (CONTRACTS v2 always has "
                                     f"one; --no-sha256-check builds without the check)")
                if source_sha != crop.sha256:
                    raise ValueError(f"crop {crop.crop_id}: sha256 of {path} differs from the manifest "
                                     f"(--no-sha256-check builds without the check)")
            data, w, h, how = embed_bytes(raw)
            images.append({"b64": b64_for_page(data), "w": w, "h": h, "variant": crop.variant})
            image_records.append({
                "floor": crop.floor, "column_id": crop.column_id, "crop_id": crop.crop_id,
                "variant": crop.variant, "tour": crop.tour, "frame": crop.frame, "crop_path": crop.crop_path,
                "manifest_sha256": crop.sha256, "source_sha256": source_sha,
                "embedded_sha256": sha256_bytes(data), "embedding": how, "w": w, "h": h,
            })
        page_columns.append({"floor": col.floor, "column_id": col.column_id, "images": images})

    layout = layout_sha256(floors, columns, order1, order2)
    storage_key = f"{STORAGE_PREFIX}_{manifest_sha[:16]}_{'+'.join(floors)}_seed{seed}_{layout[:12]}"
    script_sha = script_sha256()
    data = {
        "version": 2,
        "storage_key": storage_key,
        "seed": seed,
        "floors": floors,
        "manifest_sha256": manifest_sha,
        "script_sha256": script_sha,
        "sha256_checked": check_sha256,
        "choices": [{"key": k, "value": v, "text": t} for k, v, t in CHOICES],
        "columns": page_columns,
        "order1": order1,
        "order2": order2,
    }
    page = render_page(data)
    assert_page_clean(page)

    per_floor = {f: sum(c.floor == f for c in columns) for f in floors}
    provenance = {
        "script": SCRIPT_REL,
        "script_sha256": script_sha,
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "seed": seed,
        "floors": floors,
        "kat2_released": kat2_released,
        "sha256_checked": check_sha256,
        "storage_key": storage_key,
        "layout_sha256": layout,
        "n_columns": len(columns),
        "n_retest": len(order2),
        "columns_per_floor": per_floor,
        "n_manifest_rows": len(all_crops),
        "n_manifest_rows_on_page_floors": len(crops),
        "n_images": len(image_records),
        "n_images_reencoded": sum(r["embedding"] != "original" for r in image_records),
        "order1": [[columns[i].floor, columns[i].column_id] for i in order1],
        "order2": [[columns[i].floor, columns[i].column_id] for i in order2],
        "images": image_records,
    }
    return page, provenance


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the blind column-state labeling page (one HTML file).")
    ap.add_argument("--manifest", required=True, type=Path, help="crops manifest CSV (CONTRACTS.md v2)")
    ap.add_argument("--out", required=True, type=Path, help="HTML file to write (plus <out>.provenance.json)")
    ap.add_argument("--floors", required=True, nargs="+", metavar="FLOOR",
                    help=f"floors to label, from {list(site_geom.FLOORS)} (Kat_1 until the D11 decision)")
    ap.add_argument("--kat2-released", action="store_true",
                    help="allow Kat_2; give it only once the user's D11 decision is written in the protocol")
    ap.add_argument("--seed", type=int, default=0, help="seed for the screen orders and the retest subset")
    ap.add_argument("--root", type=Path, default=PROJECT_ROOT,
                    help="base folder for relative crop_path values (default: the project root)")
    ap.add_argument("--no-sha256-check", action="store_true",
                    help="do not compare crop files with the manifest's sha256 column (recorded in the outputs)")
    args = ap.parse_args(argv)
    if args.seed < 0:
        ap.error("--seed must be >= 0")

    page, provenance = build_page(args.manifest, args.seed, args.floors, root=args.root,
                                  check_sha256=not args.no_sha256_check, kat2_released=args.kat2_released)
    payload = page.encode("utf-8")
    provenance.update(out=str(args.out), html_sha256=sha256_bytes(payload), html_bytes=len(payload))
    write_bytes_atomic(args.out, payload)
    prov_path = provenance_path(args.out)
    write_bytes_atomic(prov_path, (json.dumps(provenance, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    summary = {k: v for k, v in provenance.items() if k not in ("images", "order1", "order2")}
    summary["provenance"] = str(prov_path)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
