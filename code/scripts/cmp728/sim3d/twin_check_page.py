# -*- coding: utf-8 -*-
"""The user's visual check page for the real-walk twin (TWIN_DESIGN.md section 11).

build_page(twin_dir, mixed_dir, out_html, n_rows, n_crops, seed) writes one local, full-width Turkish page: one row
per picked frame with t_s and three images (Gercek / Ikiz / Karma), then the course-test crops of the same view (twin post/manifest.csv, variant zero, real_crop_id set). Every image is
embedded as a base64 JPEG data URI (640 px wide, q80), so the page is one file. This is the only module that opens
real images; it never prints image data. CLI: python -B twin_check_page.py <twin_dir> <mixed_dir> <out_html>
"""
import base64
import csv
import glob
import html
import json
import os
import random
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CROP_MANIFEST = os.path.join("work", "out", "cmp728", "real", "crops_manifest.csv")
FRAMES_DIR = os.path.join("work", "frames", "Kat_1d")
WIDTH = 640
QUALITY = 80


class CheckPageError(Exception):
    pass


def _data_uri(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise CheckPageError("Goruntu okunamadi: %s" % os.path.basename(path))
    h, w = img.shape[:2]
    if w != WIDTH:
        img = cv2.resize(img, (WIDTH, max(1, int(round(h * WIDTH / float(w))))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    if not ok:
        raise CheckPageError("JPEG kodlanamadi")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _spread(items, n):
    """n items evenly spread over the list (first and last included); all of them when fewer."""
    if n <= 0 or not items:
        return []
    if len(items) <= n:
        return list(items)
    idx = np.unique(np.round(np.linspace(0, len(items) - 1, n)).astype(int))
    return [items[i] for i in idx]


def _rows(twin_dir):
    out = []
    for p in glob.glob(os.path.join(twin_dir, "frames", "c000", "f*", "meta.json")):
        with open(p, encoding="utf-8") as f:
            meta = json.load(f)
        rep = meta.get("replay") or {}
        if "frame" not in rep or "t_s" not in rep:
            continue
        out.append({"row": int(rep["row"]), "frame": rep["frame"], "t_s": float(rep["t_s"]),
                    "floor": rep.get("floor"), "dir": os.path.dirname(p)})
    out.sort(key=lambda r: (r["t_s"], r["row"]))
    return out


def _read_manifest(path, what):
    if not os.path.isfile(path):
        raise CheckPageError("%s manifesti bulunamadı: %s" % (what, path))
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _crop_pairs(root, twin_dir, mixed_dir, seed):
    """The course-test views of the twin dataset: manifest rows with variant zero and a real_crop_id, sorted by t.
    Each is {frame, key, t, real, twin, mixed}; mixed is None when the mixed dataset has no crop of that view."""
    rows = _read_manifest(os.path.join(twin_dir, "post", "manifest.csv"), "İkiz kesit")
    real_rows = {r.get("crop_id"): r for r in _read_manifest(os.path.join(root, CROP_MANIFEST), "Gerçek kesit")}
    mixed_by = {}
    mp = os.path.join(mixed_dir, "post", "manifest.csv")
    if os.path.isfile(mp):
        with open(mp, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("variant") == "zero":
                    mixed_by[(r.get("frame"), r.get("key"))] = r
    rng = random.Random(seed)
    out = []
    for r in rows:
        if r.get("variant") != "zero" or not (r.get("real_crop_id") or "").strip():
            continue
        # a view used by several course tours carries their crop ids joined by ';' (the zero crops of one view are
        # the same window of the same frame), so the first id stands for all of them
        first_id = r["real_crop_id"].split(";")[0].strip()
        rc = real_rows.get(first_id)
        if rc is None:
            raise CheckPageError("Gerçek kesit satırı bulunamadı: %s" % r["real_crop_id"])
        mr = mixed_by.get((r.get("frame"), r.get("key")))
        mixed = os.path.join(mixed_dir, "post", *mr["crop"].split("/")) if mr and mr.get("crop") else None
        if mixed and not os.path.isfile(mixed):
            mixed = None
        try:
            t = float(r.get("t"))
        except (TypeError, ValueError):
            t = 0.0
        out.append({"frame": r["frame"], "key": r.get("key"), "t": t, "tie": rng.random(),
                    "real": os.path.join(root, *rc["crop_path"].split("/")),
                    "twin": os.path.join(twin_dir, "post", *r["crop"].split("/")), "mixed": mixed})
    if not out:
        raise CheckPageError("Manifestte ders testi görünümü (variant=zero ve real_crop_id dolu) bulunamadı.")
    out.sort(key=lambda c: (c["t"], c["tie"]))
    return out


def build_page(twin_dir, mixed_dir, out_html, n_rows=24, n_crops=24, seed=1, root=None):
    """Write the check page; returns {rows, crops, bytes}. root is the project root (default: this checkout)."""
    root = root or ROOT
    rows = _spread(_rows(twin_dir), n_rows)
    if not rows:
        raise CheckPageError("Ikiz klasorunde kare bulunamadi.")
    parts = []
    for r in rows:
        fname = "f%04d" % r["row"]
        real = os.path.join(root, FRAMES_DIR, r["frame"])
        twin = os.path.join(twin_dir, "frames", "c000", fname, "rgb.jpg")
        mixed = os.path.join(mixed_dir, "frames", "c000", fname, "rgb.jpg")
        cells = "".join(
            '<figure><img src="%s" alt="%s"><figcaption>%s</figcaption></figure>' % (_data_uri(p), cap, cap)
            for p, cap in ((real, "Gerçek"), (twin, "İkiz"), (mixed, "Karma")))
        parts.append('<section class="row"><h3>Satır %d &middot; t = %.2f sn &middot; %s</h3><div class="trio">%s'
                     "</div></section>" % (r["row"], r["t_s"], html.escape(os.path.basename(r["frame"])), cells))
    cparts = []
    for c in _spread(_crop_pairs(root, twin_dir, mixed_dir, seed), n_crops):
        figs = [(c["real"], "Gerçek"), (c["twin"], "İkiz")] + ([(c["mixed"], "Karma")] if c["mixed"] else [])
        cparts.append('<div class="pair" data-frame="%s" data-key="%s">%s</div>' % (
            html.escape(c["frame"], True), html.escape(c["key"] or "", True),
            "".join('<figure><img src="%s" alt="%s kesit"><figcaption>%s</figcaption></figure>'
                    % (_data_uri(p), cap, cap) for p, cap in figs)))
    doc = ("<!doctype html>\n<html lang=\"tr\"><head><meta charset=\"utf-8\"><title>İkiz kontrol sayfası</title>"
           "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><style>"
           "body{font-family:sans-serif;margin:0;padding:12px 16px;background:#fff;color:#111}"
           ".trio{display:flex;gap:8px;width:100%%}.trio figure{flex:1;margin:0}.trio img{width:100%%;height:auto}"
           ".crops{display:flex;flex-wrap:wrap;gap:12px}.pair{display:flex;gap:4px}.pair img{width:240px;height:auto}"
           "figure{margin:0}figcaption{text-align:center;font-size:14px}h3{margin:14px 0 4px}"
           "</style></head><body><h1>İkiz kontrol sayfası</h1>"
           "<p>%d kare ve %d kesit. Her satırda soldan sağa: Gerçek, İkiz, Karma; kesitlerde aynı görünüm.</p>%s"
           "<h2>Gerçek ve ikiz kesitler</h2><div class=\"crops\">%s</div></body></html>\n"
           % (len(rows), len(cparts), "\n".join(parts), "\n".join(cparts)))
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    with open(out_html, "w", encoding="utf-8", newline="") as f:
        f.write(doc)
    return {"rows": len(rows), "crops": len(cparts), "bytes": os.path.getsize(out_html)}


def main(argv):
    if len(argv) != 4:
        print("Kullanim: twin_check_page.py <ikiz_klasoru> <karma_klasoru> <cikis_html>")
        return 2
    res = build_page(argv[1], argv[2], argv[3])
    print("satir %d, kesit %d, bayt %d" % (res["rows"], res["crops"], res["bytes"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
