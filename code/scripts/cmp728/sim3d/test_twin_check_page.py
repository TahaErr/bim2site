"""Tests of the user's check page, twin_check_page.py. Synthetic images only, written by cv2 in a temp tree.

Run: PYTHONIOENCODING=utf-8 python -B scripts/cmp728/sim3d/test_twin_check_page.py   (also runs under pytest)
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import twin_check_page as P  # noqa: E402

N_FRAMES = 30


def _jpg(path, value, w=1920, h=1080):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = np.full((h, w, 3), value % 256, np.uint8)
    cv2.putText(img, str(value), (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 5)
    assert cv2.imwrite(path, img)


def _tree(root):
    for name, base in (("twin", 10), ("mixed", 100)):
        for r in range(N_FRAMES):
            d = os.path.join(root, name, "frames", "c000", "f%04d" % r)
            _jpg(os.path.join(d, "rgb.jpg"), base + r)
            meta = {"mode": "replay", "replay": {"table": "t", "row": r, "frame": "Kat_1d_%04d.jpg" % r,
                                                 "t_s": 2.5 * r, "floor": "Kat_1"}}
            with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f)
    for r in range(N_FRAMES):
        _jpg(os.path.join(root, "work", "frames", "Kat_1d", "Kat_1d_%04d.jpg" % r), 200 + r)
    rows = []
    os.makedirs(os.path.join(root, "work", "out", "cmp728", "real"))
    for i in range(12):
        p = "work/out/cmp728/real/crops/zero/z%d.jpg" % i
        _jpg(os.path.join(root, p), 30 + i, 576, 768)
        rows.append({"crop_id": "z%d" % i, "variant": "zero", "floor": "Kat_1", "crop_path": p})
    rows.append({"crop_id": "n0", "variant": "noise", "floor": "Kat_1", "crop_path": "missing.jpg"})
    with open(os.path.join(root, P.CROP_MANIFEST), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["crop_id", "variant", "floor", "crop_path"])
        w.writeheader()
        w.writerows(rows)
    # twin manifests: 8 paired zero views (frame 3*i, key k<i>), plus rows that must be ignored
    for name, base, have in (("twin", 50, range(8)), ("mixed", 150, (0, 2, 3, 7))):
        mrows = []
        for i in have:
            f_name = "Kat_1d_%04d.jpg" % (3 * i)
            crop = "crops/c000/f%04d_k%d.jpg" % (3 * i, i)
            _jpg(os.path.join(root, name, "post", crop), base + i, 576, 768)
            mrows.append({"row": 3 * i, "frame": f_name, "t": 2.5 * 3 * i, "key": "k%d" % i, "variant": "zero",
                          "real_crop_id": "z%d" % i, "crop": crop})
            ncrop = "crops/c000/f%04d_k%d_noise_tour1.jpg" % (3 * i, i)  # noise variant: bad image, must never be read
            with open(os.path.join(root, name, "post", ncrop), "wb") as fh:
                fh.write(b"not an image")
            mrows.append({"row": 3 * i, "frame": f_name, "t": 2.5 * 3 * i, "key": "k%d" % i, "variant": "noise",
                          "real_crop_id": "z%d" % (i + 4), "crop": ncrop})
        mrows.append({"row": 1, "frame": "Kat_1d_0001.jpg", "t": 2.5, "key": "kx", "variant": "zero",
                      "real_crop_id": "", "crop": "crops/c000/missing_nobody.jpg"})  # no course view
        with open(os.path.join(root, name, "post", "manifest.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, ["row", "frame", "t", "key", "variant", "real_crop_id", "crop"])
            w.writeheader()
            w.writerows(mrows)


def _px(uri):
    import base64
    raw = base64.b64decode(uri.split(",", 1)[1])
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return int(im[im.shape[0] // 2, im.shape[1] // 2, 0])


def _pairs(text):
    out = []
    for m in re.finditer(r'<div class="pair" data-frame="([^"]*)" data-key="([^"]*)">(.*?)</div>', text, re.S):
        out.append((m.group(1), m.group(2), re.findall(r'<img [^>]*src="([^"]*)"', m.group(3)),
                    re.findall(r"<figcaption>([^<]*)</figcaption>", m.group(3))))
    return out


def test_page_from_synthetic_images():
    root = tempfile.mkdtemp(prefix="twinpage_")
    try:
        _tree(root)
        out = os.path.join(root, "out", "kontrol.html")
        res = P.build_page(os.path.join(root, "twin"), os.path.join(root, "mixed"), out, n_rows=24, n_crops=6, seed=1,
                           root=root)
        assert res["rows"] == 24 and res["crops"] == 6, res
        text = open(out, encoding="utf-8").read()
        assert res["bytes"] == os.path.getsize(out)
        imgs = re.findall(r"<img [^>]*src=\"([^\"]*)\"", text)
        pairs = _pairs(text)
        assert len(pairs) == 6 and len(imgs) == 24 * 3 + sum(len(p[2]) for p in pairs), len(imgs)
        for frame, key, uris, caps in pairs:  # the SAME view on every side: real z<i>, twin 50+i, mixed 150+i
            i = int(key[1:])
            assert frame == "Kat_1d_%04d.jpg" % (3 * i)
            assert abs(_px(uris[0]) - (30 + i)) <= 3 and abs(_px(uris[1]) - (50 + i)) <= 3, (key, caps)
            assert caps[:2] == ["Gerçek", "İkiz"]
            if len(uris) == 3:
                assert caps[2] == "Karma" and i in (0, 2, 3, 7) and abs(_px(uris[2]) - (150 + i)) <= 3
            else:
                assert i not in (0, 2, 3, 7)
        ts = [int(p[1][1:]) for p in pairs]
        assert ts == sorted(ts) and ts[0] == 0 and ts[-1] == 7  # spread over t, first and last included
        assert all(s.startswith("data:image/jpeg;base64,") for s in imgs)
        for cap in ("Gerçek", "İkiz", "Karma"):
            assert text.count("<figcaption>%s</figcaption>" % cap) >= 24
        assert "t = 0.00" in text and "t = 72.50" in text  # first and last of the walk are included
        # downsized to 640 px wide
        import base64
        raw = base64.b64decode(imgs[0].split(",", 1)[1])
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        assert im.shape[1] == 640
        # fewer rows than asked -> all of them; deterministic output
        out2 = os.path.join(root, "out", "k2.html")
        P.build_page(os.path.join(root, "twin"), os.path.join(root, "mixed"), out2, n_rows=24, n_crops=6, seed=1,
                     root=root)
        assert open(out2, encoding="utf-8").read() == text
        res3 = P.build_page(os.path.join(root, "twin"), os.path.join(root, "mixed"), out2, n_rows=100, n_crops=100,
                            root=root)
        assert res3["rows"] == N_FRAMES and res3["crops"] == 8, res3  # noise rows and rows without a course view dropped
        assert len(_pairs(open(out2, encoding="utf-8").read())) == 8
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_missing_real_frame_raises():
    root = tempfile.mkdtemp(prefix="twinpage_")
    try:
        _tree(root)
        os.remove(os.path.join(root, "work", "frames", "Kat_1d", "Kat_1d_0000.jpg"))
        try:
            P.build_page(os.path.join(root, "twin"), os.path.join(root, "mixed"), os.path.join(root, "o.html"),
                         root=root)
        except P.CheckPageError:
            return
        raise AssertionError("expected CheckPageError")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _expect_error(root, text):
    try:
        P.build_page(os.path.join(root, "twin"), os.path.join(root, "mixed"), os.path.join(root, "o.html"), root=root)
    except P.CheckPageError as e:
        assert text in str(e), str(e)
        return
    raise AssertionError("expected CheckPageError")


def test_missing_manifest_raises_turkish():
    root = tempfile.mkdtemp(prefix="twinpage_")
    try:
        _tree(root)
        os.remove(os.path.join(root, "twin", "post", "manifest.csv"))
        _expect_error(root, "manifest")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_manifest_without_course_pairs_raises_turkish():
    root = tempfile.mkdtemp(prefix="twinpage_")
    try:
        _tree(root)
        p = os.path.join(root, "twin", "post", "manifest.csv")
        with open(p, encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f)]
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(r for r in rows if r["variant"] != "zero" or not r["real_crop_id"])
        _expect_error(root, "bulunamadı")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    fails = 0
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception as e:  # noqa: BLE001
            fails += 1
            print("FAIL", name, repr(e))
    print("%d/%d passed" % (len(tests) - fails, len(tests)))
    sys.exit(1 if fails else 0)
