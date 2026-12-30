"""Tests for make_label_page.py, on synthetic data only (no real site image is read or shown).

Run (CPU only, well under a minute):
    CUDA_VISIBLE_DEVICES=-1 python -B scripts/cmp728/test_label_page.py
pytest can also collect the test_* functions. No browser of any kind is used: the page's JavaScript is cut out
of the generated HTML and run by node, once against the bare logic (makeLabeler, browserStore) and once as the
whole script (startUi) against a small fake DOM built from the page's own markup. node is required; when it is
missing the two node tests FAIL (they never pass silently).

Decisions:
- The synthetic manifest is written with the CONTRACTS v2 'Real crops' header, which is asserted to equal the
  MANIFEST_COLUMNS literal of real_frames.py (read with ast, so real_frames is not imported).
- Every column has 1-3 tours; each tour has a 'noise' row and, for most tours, a 'zero' row of the same frame; some
  tours reach the frame of an earlier tour (D4). So the one-crop-per-frame rule and the zero-first rule are both
  exercised. Most crops are 576x768 JPEG q90 like the contract's; a few are PNG, grey, larger or smaller, so the
  re-encoding path is exercised too.
- Unique marker text is written into every manifest column the page must not read; the page must not contain it.

Everything this file writes stays under work/out/cmp728/dev/:
  label_page_synth/          synthetic crops, their manifest, and small manifests for the error cases
  label_page_demo.html       the demo page (Kat_1, seed 0), built through the CLI, plus its .provenance.json
  label_page_logic_check.js  the page script plus logic checks, run by node
  label_page_ui_check.js     the page script inside a fake DOM, run by node on label_page_ui_page.html
  label_page_ui_exports/     the two files the fake-DOM run downloaded, read back with score.read_labels
"""
from __future__ import annotations

import ast
import base64
import colorsys
import csv
import functools
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True  # never leave a __pycache__ next to the scripts

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_label_page as mlp  # noqa: E402

PROJECT_ROOT = mlp.PROJECT_ROOT
DEV = PROJECT_ROOT / "work" / "out" / "cmp728" / "dev"
SYNTH = DEV / "label_page_synth"
CROP_DIR = SYNTH / "crops"
MANIFEST = SYNTH / "crops_manifest.csv"
DEMO = DEV / "label_page_demo.html"
NODE_CHECK = DEV / "label_page_logic_check.js"
UI_CHECK = DEV / "label_page_ui_check.js"
UI_EXPORTS = DEV / "label_page_ui_exports"

# CONTRACTS.md v2, 'Real crops' (checked against real_frames.py below)
V2_HEADER = ("crop_id", "variant", "floor", "tour", "column_id", "view_item", "frame", "frame_path",
             "noise_dx", "noise_dy", "noise_dpsi_deg", "x0", "y0", "x1", "y1", "crop_path", "sha256")
FLOOR_SIZES = {"Kat_1": 30, "Kat_2": 26}   # Kat_1 alone: N = 30, retest 10; both floors: N = 56, retest 12
ONE = ["Kat_1"]
BOTH = ["Kat_1", "Kat_2"]
SPECIAL_KEY = "Ş-Ü1"                       # a non-ASCII key (last column of Kat_1)
MARK = "LEAKMARK"                          # written into every column the page must not read


# ----------------------------------------------------------------------------------------------------------
# Synthetic data
# ----------------------------------------------------------------------------------------------------------

def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(im: Image.Image, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _rgb(h: float, s: float, v: float) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return int(255 * r), int(255 * g), int(255 * b)


def synthetic_picture(size: tuple[int, int], floor_no: int, column_no: int, tour: int, variant: str) -> Image.Image:
    """A flat coloured picture with a dark bar standing in for a column; noise crops are shifted a little."""
    w, h = size
    hue = ((floor_no * 97 + column_no * 37 + tour * 11) % 360) / 360.0
    light, dark = _rgb(hue, 0.35, 0.92), _rgb(hue, 0.70, 0.40)
    im = Image.new("RGB", (w, h), light)
    draw = ImageDraw.Draw(im)
    dx = int(0.03 * w) if variant == "noise" else 0
    draw.rectangle((int(w * 0.35) + dx, int(h * 0.05), int(w * 0.65) + dx, int(h * 0.95)), fill=dark)
    for j in range(6):
        y = int(h * (0.1 + 0.13 * j))
        draw.line((0, y, w - 1, y), fill=dark, width=1)
    draw.text((4, 4), f"{floor_no}-{column_no}-{tour}-{variant}", fill=(0, 0, 0))
    return im


def with_guard_word(jpeg: bytes) -> bytes:
    """The same JPEG with a comment segment right after SOI whose bytes make the base64 text spell 'pred'."""
    payload = base64.b64decode("AApredAA")
    for pad in range(3):
        body = b"\x00" * pad + payload
        out = jpeg[:2] + b"\xff\xfe" + (len(body) + 2).to_bytes(2, "big") + body + jpeg[2:]
        if "pred" in base64.b64encode(out).decode("ascii"):
            return out
    raise AssertionError("could not place the guard word")


def synthetic_file(g: int, floor_no: int, column_no: int, tour: int, variant: str) -> tuple[str, bytes]:
    """(extension, bytes): mostly 576x768 JPEG q90 as in CONTRACTS; every few crops another kind."""
    if g % 7 == 3:                                        # base64 spells the guard word: embedded unchanged
        return "jpg", with_guard_word(_jpeg_bytes(synthetic_picture((576, 768), floor_no, column_no, tour, variant)))
    if g % 9 == 8:                                        # RGBA PNG: re-encoded, alpha flattened
        im = synthetic_picture((300, 400), floor_no, column_no, tour, variant).convert("RGBA")
        im.putalpha(Image.linear_gradient("L").resize(im.size))
        return "png", _png_bytes(im)
    if g % 11 == 10:                                      # larger JPEG: shrunk to 768 px
        return "jpg", _jpeg_bytes(synthetic_picture((900, 1200), floor_no, column_no, tour, variant))
    if g % 13 == 12:                                      # grey JPEG: embedded unchanged
        return "jpg", _jpeg_bytes(synthetic_picture((576, 768), floor_no, column_no, tour, variant).convert("L"))
    if g % 17 == 16:                                      # small PNG: re-encoded, never enlarged
        return "png", _png_bytes(synthetic_picture((90, 60), floor_no, column_no, tour, variant))
    return "jpg", _jpeg_bytes(synthetic_picture((576, 768), floor_no, column_no, tour, variant))


def _write_manifest(path: Path, rows: list[dict], header: tuple[str, ...] = V2_HEADER) -> Path:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(header), extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    mlp.write_bytes_atomic(path, buf.getvalue().encode("utf-8"))
    return path


@functools.lru_cache(maxsize=None)
def synthetic_rows() -> tuple[dict, ...]:
    """Write the synthetic crops (deterministic) and return their manifest rows (CONTRACTS v2 columns)."""
    rows: list[dict] = []
    g = 0
    for floor_no, (floor, n_cols) in enumerate(FLOOR_SIZES.items(), start=1):
        code = mlp.site_geom.FLOORS[floor]["code"]
        for column_no in range(1, n_cols + 1):
            key = SPECIAL_KEY if (floor == "Kat_1" and column_no == n_cols) else f"C{column_no:02d}"
            column_id = f"{code}_{key}"
            n_tours = 1 + (column_no * 5 + floor_no * 3) % 3           # 1 to 3 tours
            frame_of: list[str] = []
            for tour in range(n_tours):
                shared = tour > 0 and (column_no + tour) % 4 == 0      # this tour reached an earlier tour's view
                frame = frame_of[tour - 1] if shared else f"{MARK}F_{floor}_{column_no:03d}_{tour}.jpg"
                frame_of.append(frame)
                variants = ["noise"] if (column_no * 7 + tour) % 5 == 4 else ["noise", "zero"]
                for variant in variants:
                    crop_id = f"{variant}_{column_id}_tour{tour}"
                    ext, data = synthetic_file(g, floor_no, column_no, tour, variant)
                    path = CROP_DIR / variant / f"{crop_id}.{ext}"
                    mlp.write_bytes_atomic(path, data)
                    rows.append({
                        "crop_id": crop_id, "variant": variant, "floor": floor, "tour": str(tour),
                        "column_id": column_id, "view_item": f"{MARK}V{g}", "frame": frame,
                        "frame_path": f"{MARK}P/{frame}", "noise_dx": f"{MARK}1", "noise_dy": f"{MARK}2",
                        "noise_dpsi_deg": f"{MARK}3", "x0": f"{MARK}4", "y0": f"{MARK}5", "x1": f"{MARK}6",
                        "y1": f"{MARK}7", "crop_path": path.relative_to(PROJECT_ROOT).as_posix(),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    })
                    g += 1
    return tuple(rows)


@functools.lru_cache(maxsize=None)
def synthetic_manifest() -> Path:
    return _write_manifest(MANIFEST, list(synthetic_rows()))


@functools.lru_cache(maxsize=None)
def built_page(seed: int, floors: tuple[str, ...] = ("Kat_1",)) -> tuple[str, dict]:
    return mlp.build_page(synthetic_manifest(), seed, list(floors), kat2_released="Kat_2" in floors)


def rows_of(floors) -> list[dict]:
    return [r for r in synthetic_rows() if r["floor"] in floors]


def page_data(page: str) -> dict:
    m = re.search(r'<script id="page-data" type="application/json">(.*?)</script>', page, re.S)
    assert m, "page data block not found"
    return json.loads(m.group(1))


def page_skeleton(page: str) -> str:
    """The page without its data block (the base64 images)."""
    return re.sub(r'(<script id="page-data" type="application/json">).*?(</script>)', r"\1\2", page, flags=re.S)


def expect_error(exc_type: type, fn, *args, **kwargs) -> Exception:
    try:
        fn(*args, **kwargs)
    except exc_type as e:
        return e
    raise AssertionError(f"expected {exc_type.__name__}")


def node_path() -> str:
    node = shutil.which("node")
    assert node is not None, "node is not on PATH: the page's JavaScript cannot be checked (this test fails)"
    return node


# ----------------------------------------------------------------------------------------------------------
# Contract and pure functions
# ----------------------------------------------------------------------------------------------------------

def test_contract_header_matches_real_frames():
    tree = ast.parse((HERE / "real_frames.py").read_text(encoding="utf-8"))
    literal = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MANIFEST_COLUMNS"
                                                for t in node.targets):
            literal = ast.literal_eval(node.value)
    assert literal is not None, "real_frames.py has no MANIFEST_COLUMNS literal"
    assert tuple(literal) == V2_HEADER, literal
    assert set(mlp.MANIFEST_COLUMNS) <= set(V2_HEADER)
    header = MANIFEST.read_text(encoding="utf-8").splitlines()[0] if synthetic_manifest() else ""
    assert header == ",".join(V2_HEADER)


def test_retest_size_rule():
    expected = {0: 0, 1: 1, 5: 5, 9: 9, 10: 10, 11: 10, 30: 10, 49: 10, 50: 10, 51: 11, 55: 11, 56: 12,
                99: 20, 100: 20, 101: 21, 250: 50}
    for n, k in expected.items():
        assert mlp.retest_size(n) == k, (n, mlp.retest_size(n), k)
    for n in range(1, 400):
        k = mlp.retest_size(n)
        assert k == min(n, max(10, math.ceil(n / 5)))
        assert k <= n and k >= min(n, 10) and 5 * k >= n
    expect_error(ValueError, mlp.retest_size, -1)


def test_pass2_order_rules():
    for n in (1, 3, 7, 10, 12, 30, 37, 56, 120, 333):
        order1 = [int(i) for i in np.random.default_rng(n).permutation(n)]
        for seed in (0, 1, 2):
            o2 = mlp.pass2_order(order1, seed)
            assert len(o2) == mlp.retest_size(n)
            assert len(set(o2)) == len(o2) and set(o2) <= set(range(n))
            assert o2 == mlp.pass2_order(order1, seed)
            recent = set(order1[-mlp.RECENCY_GAP:])
            flags = [i in recent for i in o2]
            assert flags == sorted(flags), "recently answered columns must come last"
            # the subset depends only on (n, seed), not on the pass-1 order
            assert set(o2) == set(mlp.pass2_order(order1[::-1], seed))


def test_pass1_order_spreads_floors():
    crops = mlp.parse_manifest(synthetic_manifest().read_text(encoding="utf-8"))
    columns = mlp.group_columns(crops)
    n = len(columns)
    floors = sorted({c.floor for c in columns})
    assert floors == BOTH
    sizes = {f: sum(c.floor == f for c in columns) for f in floors}
    for seed in range(6):
        order = mlp.pass1_order(columns, seed)
        assert sorted(order) == list(range(n))
        assert order == mlp.pass1_order(columns, seed)
        seen = {f: 0 for f in floors}
        for m, i in enumerate(order, start=1):
            seen[columns[i].floor] += 1
            for f in floors:  # guaranteed by the (r + u) / n keys: within G * n_f / N + 1 of the fair share
                assert abs(seen[f] - m * sizes[f] / n) < len(floors) * sizes[f] / n + 1 + 1e-9, (seed, m, f)
    assert mlp.pass1_order(columns, 0) != mlp.pass1_order(columns, 1)
    one = mlp.group_columns(mlp.filter_floors(crops, ONE))
    assert sorted(mlp.pass1_order(one, 0)) == list(range(len(one)))


def test_select_crops_rule():
    def crop(variant, tour, frame):
        return mlp.Crop(f"{variant}_1d_C01_tour{tour}", variant, "Kat_1", tour, "1d_C01", frame, "x.jpg", "")
    ids = lambda cs: [c.crop_id for c in cs]  # noqa: E731
    # tours 0 and 2 reached frame fA, tour 1 frame fB; tour 2 has no zero crop for a frame of its own (fC)
    crops = [crop("noise", 0, "fA"), crop("zero", 0, "fA"), crop("noise", 1, "fB"), crop("zero", 1, "fB"),
             crop("noise", 2, "fA"), crop("zero", 2, "fA")]
    assert ids(mlp.select_crops(crops)) == ["zero_1d_C01_tour0", "zero_1d_C01_tour1"]
    # a frame with noise crops only shows the lowest tour's noise crop
    crops2 = [crop("noise", 2, "fC"), crop("noise", 1, "fC"), crop("zero", 0, "fA")]
    assert ids(mlp.select_crops(crops2)) == ["zero_1d_C01_tour0", "noise_1d_C01_tour1"]
    # frames ordered by first tour, then by frame name (natural order); the cap keeps the first k
    crops3 = [crop("zero", 1, "f10"), crop("zero", 1, "f9"), crop("zero", 0, "f50"), crop("zero", 3, "f1"),
              crop("zero", 2, "f2")]
    assert [c.frame for c in mlp.select_crops(crops3)] == ["f50", "f9", "f10", "f2"]
    assert [c.frame for c in mlp.select_crops(crops3, 2)] == ["f50", "f9"]
    for cs in (crops, crops2, crops3):
        frames = [c.frame for c in mlp.select_crops(cs, 99)]
        assert len(frames) == len(set(frames)) == len({c.frame for c in cs})


def test_image_embedding_rule():
    jpg = _jpeg_bytes(synthetic_picture((576, 768), 1, 2, 0, "zero"))
    data, w, h, how = mlp.embed_bytes(jpg)
    assert (data, w, h, how) == (jpg, 576, 768, "original"), "contract crops are embedded byte for byte"
    grey = _jpeg_bytes(synthetic_picture((576, 768), 1, 2, 0, "zero").convert("L"))
    assert mlp.embed_bytes(grey) == (grey, 576, 768, "original")
    big = _jpeg_bytes(synthetic_picture((900, 1200), 1, 2, 0, "zero"))
    data, w, h, how = mlp.embed_bytes(big)
    assert (w, h, how) == (576, 768, "reencoded") and Image.open(io.BytesIO(data)).size == (576, 768)
    small = _png_bytes(synthetic_picture((90, 60), 1, 2, 0, "zero"))
    data, w, h, how = mlp.embed_bytes(small)
    assert (w, h, how) == (90, 60, "reencoded"), "small crops are never enlarged"
    with Image.open(io.BytesIO(data)) as im:
        assert im.format == "JPEG" and im.size == (90, 60)
    rgba = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    assert mlp.load_rgb(_png_bytes(rgba)).getpixel((5, 5)) == (255, 255, 255)
    # the guard word in base64 is broken by "~" and the bytes come back exactly
    for word in ("pred", "PRED", "pReD"):
        raw = base64.b64decode("AA" + word + "AApredpred")
        text = mlp.b64_for_page(raw)
        assert "pred" not in text.lower() and mlp.b64_decode_page(text) == raw, text
    assert mlp.b64_for_page(jpg).replace("~", "") == base64.b64encode(jpg).decode("ascii")


def test_page_guard_refuses_forbidden_text():
    expect_error(RuntimeError, mlp.assert_page_clean, "<p>Model PRED here</p>")
    mlp.assert_page_clean("<p>tahmin yok</p>")


def test_manifest_errors():
    rows = [dict(r) for r in rows_of(ONE)[:3]]

    def bad(name: str, rows_: list[dict], header: tuple[str, ...] = V2_HEADER) -> Path:
        return _write_manifest(SYNTH / f"manifest_{name}.csv", rows_, header)

    for col in ("sha256", "frame", "variant", "crop_id"):
        path = bad(f"no_{col}", rows, tuple(c for c in V2_HEADER if c != col))
        assert col in str(expect_error(ValueError, mlp.build_page, path, 0, ONE))
    cases = {
        "variant": [dict(rows[0], variant="noisy")],
        "tour": [dict(rows[0], tour="-1")],
        "floor": [dict(rows[0], floor="Kat_3")],
        "code": [dict(rows[0], column_id="2d_C01", crop_id=f"{rows[0]['variant']}_2d_C01_tour0")],
        "crop_id": [dict(rows[0], crop_id="zero_1d_C99_tour0")],
        "duplicate": [rows[0], dict(rows[0])],
        "sha_format": [dict(rows[0], sha256="abc")],
        "empty_frame": [dict(rows[0], frame="")],
    }
    for name, rows_ in cases.items():
        expect_error(ValueError, mlp.build_page, bad(name, rows_), 0, ONE)

    empty_sha = bad("empty_sha", [dict(r, sha256="") for r in rows])
    assert "empty" in str(expect_error(ValueError, mlp.build_page, empty_sha, 0, ONE))
    page, prov = mlp.build_page(empty_sha, 0, ONE, check_sha256=False)
    assert page_data(page)["sha256_checked"] is False and prov["sha256_checked"] is False
    wrong_sha = bad("wrong_sha", [dict(r, sha256="0" * 64) for r in rows])
    assert "differs" in str(expect_error(ValueError, mlp.build_page, wrong_sha, 0, ONE))
    page, prov = mlp.build_page(wrong_sha, 0, ONE, check_sha256=False)
    assert prov["n_columns"] >= 1 and "pred" not in page.lower()

    missing = bad("missing_file", [dict(rows[0], crop_path="work/out/cmp728/dev/label_page_synth/none.jpg")])
    expect_error(FileNotFoundError, mlp.build_page, missing, 0, ONE)
    expect_error(ValueError, mlp.build_page, bad("empty", []), 0, ONE)
    # a column id that would put the guard word on the page is refused, not written
    pred_id = bad("guard_id", [dict(rows[0], column_id="1d_PRED1", crop_id=f"{rows[0]['variant']}_1d_PRED1_tour0")])
    expect_error(RuntimeError, mlp.build_page, pred_id, 0, ONE)


def test_floor_rules():
    m = synthetic_manifest()
    assert "Kat_2" in str(expect_error(ValueError, mlp.build_page, m, 0, BOTH))          # D11
    expect_error(ValueError, mlp.build_page, m, 0, ["Kat_2"])
    expect_error(ValueError, mlp.build_page, m, 0, ["Kat_3"])
    expect_error(ValueError, mlp.build_page, m, 0, [])
    expect_error(ValueError, mlp.build_page, m, 0, ["Kat_1", "Kat_1"])
    only1 = _write_manifest(SYNTH / "manifest_kat1_only.csv", rows_of(ONE)[:4])
    assert "no crop" in str(expect_error(ValueError, mlp.build_page, only1, 0, BOTH, kat2_released=True))

    page1, prov1 = built_page(0)
    page2, prov2 = built_page(0, tuple(BOTH))
    d1, d2 = page_data(page1), page_data(page2)
    assert d1["floors"] == ONE and d2["floors"] == BOTH and prov1["floors"] == ONE
    assert {c["floor"] for c in d1["columns"]} == {"Kat_1"} and len(d1["columns"]) == FLOOR_SIZES["Kat_1"]
    assert len(d2["columns"]) == sum(FLOOR_SIZES.values())
    assert d1["manifest_sha256"] == d2["manifest_sha256"], "the manifest is never filtered on disk"
    assert d1["storage_key"] != d2["storage_key"], "two pages of one manifest and seed must not share answers"
    assert "Kat_1_seed0" in d1["storage_key"] and "Kat_1+Kat_2_seed0" in d2["storage_key"]
    assert prov2["kat2_released"] is True and prov1["kat2_released"] is False


# ----------------------------------------------------------------------------------------------------------
# The built page
# ----------------------------------------------------------------------------------------------------------

def test_page_builds_and_is_self_contained():
    for floors, n, n2 in ((("Kat_1",), 30, 10), (tuple(BOTH), 56, 12)):
        page, prov = built_page(0, floors)
        assert page.startswith("<!doctype html>") and '<meta charset="utf-8">' in page
        assert prov["n_columns"] == n and prov["n_retest"] == n2
        skeleton = page_skeleton(page).lower()
        for bad in ("http://", "https://", "<link", "<script src", "<iframe", "@import",
                    "localhost", "8774", "fetch(", "xmlhttprequest", "websocket"):
            assert bad not in skeleton, bad
        assert not re.search(r"\burl\(", skeleton), "no CSS url() resources"  # createObjectURL( is fine
        data = page_data(page)
        assert set(data) == {"version", "storage_key", "seed", "floors", "manifest_sha256", "script_sha256",
                             "sha256_checked", "choices", "columns", "order1", "order2"}
        for col in data["columns"]:
            assert set(col) == {"floor", "column_id", "images"}
            for im in col["images"]:
                assert set(im) == {"b64", "w", "h", "variant"} and im["variant"] in ("zero", "noise")


def test_page_has_no_pred_and_no_unread_field():
    for seed, floors in ((0, ("Kat_1",)), (1, ("Kat_1",)), (0, tuple(BOTH))):
        page, _ = built_page(seed, floors)
        assert "pred" not in page.lower()
        assert MARK.lower() not in page.lower(), "a manifest column the page must not read reached it"


def test_page_ids_and_floors_match_manifest():
    for floors in (("Kat_1",), tuple(BOTH)):
        page, _ = built_page(0, floors)
        data = page_data(page)
        want = {(r["floor"], r["column_id"]) for r in rows_of(floors)}
        have = [(c["floor"], c["column_id"]) for c in data["columns"]]
        assert set(have) == want and len(have) == len(want)
        for floor, column_id in have:
            assert column_id.startswith(mlp.site_geom.FLOORS[floor]["code"] + "_")
    assert "1d_" + SPECIAL_KEY in built_page(0)[0]


def test_page_images():
    page, prov = built_page(0, tuple(BOTH))
    data = page_data(page)
    by_col: dict[tuple[str, str], list[dict]] = {}
    for r in synthetic_rows():
        by_col.setdefault((r["floor"], r["column_id"]), []).append(r)
    records = iter(prov["images"])
    n_shared = n_noise_only = n_reencoded = n_broken = 0
    for col in data["columns"]:
        rows = by_col[(col["floor"], col["column_id"])]
        frames: dict[str, list[dict]] = {}
        for r in rows:
            frames.setdefault(r["frame"], []).append(r)
        n_shared += len(frames) < len({r["tour"] for r in rows})
        assert len(col["images"]) == min(mlp.MAX_CROPS, len(frames)), "one image per distinct frame"
        shown_frames = []
        for im in col["images"]:
            rec = next(records)
            assert (rec["floor"], rec["column_id"], rec["variant"]) == (col["floor"], col["column_id"], im["variant"])
            group = frames[rec["frame"]]
            has_zero = any(r["variant"] == "zero" for r in group)
            assert rec["variant"] == ("zero" if has_zero else "noise")
            n_noise_only += not has_zero
            if not has_zero:
                assert rec["tour"] == min(int(r["tour"]) for r in group)
            shown_frames.append(rec["frame"])
            row = next(r for r in group if r["crop_id"] == rec["crop_id"])
            raw = (PROJECT_ROOT / row["crop_path"]).read_bytes()
            embedded = mlp.b64_decode_page(im["b64"])
            n_broken += mlp.B64_BREAK in im["b64"]
            assert hashlib.sha256(embedded).hexdigest() == rec["embedded_sha256"]
            assert rec["source_sha256"] == rec["manifest_sha256"] == row["sha256"]
            with Image.open(io.BytesIO(embedded)) as pic:
                assert pic.format == "JPEG" and pic.size == (im["w"], im["h"])
                assert max(pic.size) <= mlp.LONGEST_SIDE
            if rec["embedding"] == "original":
                assert embedded == raw, "an unchanged crop must be byte-identical to the scored crop"
            else:
                n_reencoded += 1
                with Image.open(io.BytesIO(raw)) as src:
                    assert src.format != "JPEG" or max(src.size) > mlp.LONGEST_SIDE
                    if max(src.size) <= mlp.LONGEST_SIDE:
                        assert pic.size == src.size, "never enlarged"
        assert len(set(shown_frames)) == len(shown_frames), "a frame is shown twice"
    assert next(records, None) is None
    assert n_shared > 0 and n_noise_only > 0 and n_reencoded > 0 and n_broken > 0, \
        (n_shared, n_noise_only, n_reencoded, n_broken)


def test_page_turkish_text():
    page, _ = built_page(0)
    for text in (mlp.BLIND_NOTE, "Filiz", "Kalıp", "Beton", "Karışık / emin değilim",
                 "Kolon değil / kutu yanlış", "Tekrar turu", "Dışa aktar", "Geri al",
                 "user_labels_pass1.json", "user_labels_pass2.json", 'lang="tr"',
                 "prefers-color-scheme: dark"):
        assert text in page, text
    assert page.index(mlp.BLIND_NOTE) < page.index('id="label-screen"'), "the note stands at the top"
    for key, value, _ in mlp.CHOICES:
        assert f'data-value="{value}" aria-keyshortcuts="{key}"' in page


def test_page_orders_and_retest_subset():
    for floors, n2 in ((("Kat_1",), 10), (tuple(BOTH), 12)):
        page, prov = built_page(0, floors)
        data = page_data(page)
        n = len(data["columns"])
        order1, order2 = data["order1"], data["order2"]
        assert sorted(order1) == list(range(n))
        assert len(order2) == mlp.retest_size(n) == n2
        assert len(set(order2)) == len(order2) and set(order2) <= set(range(n))
        assert order2 != [i for i in order1 if i in set(order2)], "pass 2 must use a new order"
        tail = set(order1[-mlp.RECENCY_GAP:])
        assert not any(i in tail for i in order2[:len(order2) - len(tail & set(order2))])
        cols = data["columns"]
        assert prov["order1"] == [[cols[i]["floor"], cols[i]["column_id"]] for i in order1]
        assert prov["order2"] == [[cols[i]["floor"], cols[i]["column_id"]] for i in order2]


def test_storage_key_and_guarded_storage_calls():
    page, _ = built_page(0)
    data = page_data(page)
    manifest_sha = hashlib.sha256(synthetic_manifest().read_bytes()).hexdigest()
    assert data["manifest_sha256"] == manifest_sha
    assert data["storage_key"].startswith(f"{mlp.STORAGE_PREFIX}_{manifest_sha[:16]}_Kat_1_seed0_")
    assert data["script_sha256"] == hashlib.sha256((HERE / "make_label_page.py").read_bytes()).hexdigest()
    lines = [ln for ln in page_skeleton(page).splitlines() if "localStorage" in ln]
    assert lines, "the page must keep progress in localStorage"
    for ln in lines:
        assert "try {" in ln and "catch" in ln, ln
    assert "sessionStorage" not in page and "indexedDB" not in page


def test_deterministic_given_seed():
    a, pa = built_page(0)
    b, pb = mlp.build_page(synthetic_manifest(), 0, ONE)  # a fresh build from the same files
    assert a == b and pa == pb
    c, _ = built_page(1)
    da, dc = page_data(a), page_data(c)
    assert da["columns"] == dc["columns"], "the seed must not change the crops"
    assert da["order1"] != dc["order1"] and da["order2"] != dc["order2"]
    assert da["storage_key"] != dc["storage_key"]


def test_cli_writes_page_and_provenance():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    base = [sys.executable, "-B", str(HERE / "make_label_page.py"), "--manifest", str(synthetic_manifest()),
            "--out", str(DEMO), "--seed", "0"]

    def run(extra):
        return subprocess.run(base + extra, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=240, env=env, cwd=str(PROJECT_ROOT))
    assert run([]).returncode == 2, "--floors is required"
    res = run(["--floors", "Kat_1", "Kat_2"])
    assert res.returncode != 0 and "kat2-released" in res.stderr, "Kat_2 is refused without --kat2-released"
    res = run(["--floors", "Kat_1"])
    assert res.returncode == 0, res.stderr
    summary = json.loads(res.stdout)
    page, prov = built_page(0)
    html_bytes = DEMO.read_bytes()
    assert html_bytes == page.encode("utf-8")
    saved = json.loads(mlp.provenance_path(DEMO).read_text(encoding="utf-8"))
    assert saved["html_sha256"] == summary["html_sha256"] == hashlib.sha256(html_bytes).hexdigest()
    assert saved["html_bytes"] == len(html_bytes)
    assert {k: saved[k] for k in prov} == json.loads(json.dumps(prov, ensure_ascii=False))
    assert saved["script_sha256"] == hashlib.sha256((HERE / "make_label_page.py").read_bytes()).hexdigest()
    assert saved["floors"] == ONE and saved["sha256_checked"] is True and summary["n_columns"] == 30
    assert not DEMO.with_name(DEMO.name + ".tmp").exists()
    assert not mlp.provenance_path(DEMO).with_name(mlp.provenance_path(DEMO).name + ".tmp").exists()


# ----------------------------------------------------------------------------------------------------------
# The page's JavaScript, in node (no browser)
# ----------------------------------------------------------------------------------------------------------

def _page_script(page: str) -> str:
    script = re.search(r"<script>\n(.*?)\n</script>", page, re.S)
    assert script, "page script not found"
    return script.group(1)


NODE_CHECKS = r"""
const assert = require("assert");
const N1 = DATA.order1.length, N2 = DATA.order2.length;
const VALUES = DATA.choices.map((c) => c.value);
const ISO = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$/;

function fullRun(store) {
  const lab = makeLabeler(DATA, store);
  assert.strictEqual(lab.phase(), "p1");
  assert.strictEqual(lab.undo(), false);
  let cur = lab.current();
  assert.deepStrictEqual(Object.keys(cur).sort(), ["column_id", "floor", "images", "pass", "position", "total"]);
  assert.deepStrictEqual([cur.pass, cur.position, cur.total], [1, 0, N1]);
  assert.strictEqual(cur.column_id, DATA.columns[DATA.order1[0]].column_id);
  assert.strictEqual(lab.answer("bogus"), false);
  for (let j = 0; j < N1; j++) {
    assert.strictEqual(lab.current().position, j);
    assert.ok(lab.answer(VALUES[j % VALUES.length]));
  }
  assert.strictEqual(lab.phase(), "between");
  assert.strictEqual(lab.current(), null);
  assert.strictEqual(lab.answer("concrete"), false);
  assert.ok(lab.undo());                              // back to the last pass-1 column
  assert.strictEqual(lab.phase(), "p1");
  assert.strictEqual(lab.current().position, N1 - 1);
  assert.ok(lab.answer("formwork"));
  assert.ok(lab.startRetest());
  assert.strictEqual(lab.phase(), "p2");
  assert.strictEqual(lab.undo(), false);              // pass 1 is locked during the retest
  cur = lab.current();
  assert.deepStrictEqual([cur.pass, cur.position, cur.total], [2, 0, N2]);
  assert.strictEqual(cur.column_id, DATA.columns[DATA.order2[0]].column_id);
  for (let j = 0; j < N2; j++) assert.ok(lab.answer(VALUES[(j + 2) % VALUES.length]));
  assert.strictEqual(lab.phase(), "done");
  assert.ok(lab.undo());
  assert.strictEqual(lab.phase(), "p2");
  assert.ok(lab.answer("not_a_column"));
  assert.strictEqual(lab.phase(), "done");
  return lab;
}

function checkExport(obj, pass, order, n) {
  assert.deepStrictEqual(Object.keys(obj).slice(0, 3), ["labeler", "pass", "items"]);
  assert.strictEqual(obj.labeler, "user");
  assert.strictEqual(obj.pass, pass);
  assert.strictEqual(obj.items.length, n);
  assert.strictEqual(obj.n_columns_in_pass, order.length);
  assert.strictEqual(obj.complete, n === order.length);
  assert.strictEqual(obj.manifest_sha256, DATA.manifest_sha256);
  assert.strictEqual(obj.script_sha256, DATA.script_sha256);
  assert.deepStrictEqual(obj.floors, DATA.floors);
  assert.strictEqual(obj.sha256_checked, DATA.sha256_checked);
  assert.ok(ISO.test(obj.exported_at));
  obj.items.forEach((it, j) => {
    assert.deepStrictEqual(Object.keys(it), ["floor", "column_id", "label", "time"]);
    const col = DATA.columns[order[j]];
    assert.strictEqual(it.floor, col.floor);
    assert.strictEqual(it.column_id, col.column_id);
    assert.ok(VALUES.includes(it.label));
    assert.ok(ISO.test(it.time));
  });
}

// 1. Storage that throws on every access: the wrapped calls swallow it and labeling still works.
globalThis.window = {};
Object.defineProperty(globalThis.window, "localStorage", { get() { throw new Error("SecurityError: blocked"); } });
const blocked = browserStore(DATA.storage_key);
assert.strictEqual(blocked.read(), null);
assert.strictEqual(blocked.write("x"), false);
const lab0 = fullRun(blocked);
assert.strictEqual(lab0.storageOk(), false);
checkExport(lab0.exportObject(1), 1, DATA.order1, N1);
checkExport(lab0.exportObject(2), 2, DATA.order2, N2);
assert.strictEqual(lab0.exportObject(1).items[N1 - 1].label, "formwork");
assert.strictEqual(lab0.exportObject(2).items[N2 - 1].label, "not_a_column");

// 2. Working storage behind the same browserStore code: progress survives a reload.
const box = new Map();
globalThis.window = { localStorage: { getItem: (k) => (box.has(k) ? box.get(k) : null),
                                      setItem: (k, v) => { box.set(k, String(v)); } } };
const store = browserStore(DATA.storage_key);
const lab1 = makeLabeler(DATA, store);
assert.strictEqual(lab1.storageOk(), true);
for (let j = 0; j < 3; j++) assert.ok(lab1.answer(VALUES[j]));
const lab2 = makeLabeler(DATA, store);
assert.strictEqual(lab2.current().position, 3);
assert.deepStrictEqual(lab2.exportObject(1).items.map((it) => it.label), VALUES.slice(0, 3));
checkExport(lab2.exportObject(2), 2, DATA.order2, 0);
lab2.reset();
assert.strictEqual(makeLabeler(DATA, store).current().position, 0);

// 3. A finished run reloads as finished, with the same answers.
const lab3 = fullRun(store);
const lab4 = makeLabeler(DATA, store);
assert.strictEqual(lab4.phase(), "done");
assert.deepStrictEqual(lab4.exportObject(1).items, lab3.exportObject(1).items);
assert.deepStrictEqual(lab4.exportObject(2).items, lab3.exportObject(2).items);

// 4. Broken or tampered storage never breaks the page.
box.set(DATA.storage_key, "{not json");
assert.strictEqual(makeLabeler(DATA, store).phase(), "p1");
box.set(DATA.storage_key, JSON.stringify({ v: 1, l1: {}, l2: {}, p2: true }));
assert.strictEqual(makeLabeler(DATA, store).phase(), "p1");   // no retest before pass 1 is complete
box.set(DATA.storage_key, JSON.stringify({ v: 1, l1: { x: { label: "concrete", time: "t" } }, l2: 5, p2: "yes" }));
assert.strictEqual(makeLabeler(DATA, store).counts().done1, 0);

// 5. A page with other floors uses another key, so this page's answers are never cleaned away by it.
assert.notStrictEqual(DATA.storage_key, OTHER_KEY);

console.log("JS logic checks passed");
"""


def test_page_logic_in_node():
    node = node_path()
    page, _ = built_page(0)
    other = page_data(built_page(0, tuple(BOTH))[0])["storage_key"]
    js = (_page_script(page) + "\nconst DATA = " + json.dumps(page_data(page)) + ";\nconst OTHER_KEY = "
          + json.dumps(other) + ";\n" + NODE_CHECKS)
    mlp.write_bytes_atomic(NODE_CHECK, js.encode("utf-8"))
    res = subprocess.run([node, str(NODE_CHECK)], capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=120, cwd=str(DEV))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "JS logic checks passed" in res.stdout


# The whole page script (startUi included) in node's vm against a fake DOM. Adapted from the reviewer's
# harness work/out/cmp728/dev/review/label_page/ui_harness.js. Element ids and their initial `hidden` state come
# from the static markup; Date.now is a controlled clock (for the 250 ms double-tap guard); timers are a manual
# queue; Blob, URL.createObjectURL and <a>.click() are recorded so the downloaded names and bodies can be checked.
# Usage: node label_page_ui_check.js <page.html> <export dir>
UI_CHECKS = r"""
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const assert = require("assert");

const page = fs.readFileSync(process.argv[2], "utf8");
const dataText = /<script id="page-data" type="application\/json">([\s\S]*?)<\/script>/.exec(page)[1];
const SCRIPT = /<script>\n([\s\S]*?)\n<\/script>/.exec(page)[1];
const DATA = JSON.parse(dataText);
const N1 = DATA.order1.length, N2 = DATA.order2.length;
const VALUES = DATA.choices.map((c) => c.value);
const NAMES = DATA.choices.map((c) => c.text);
const ISO = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$/;

const STATIC_IDS = [];
for (const m of page.replace(dataText, "").matchAll(/<([a-z0-9]+)\b([^>]*?)\bid="([^"]+)"([^>]*)>/g)) {
  STATIC_IDS.push({ tag: m[1], id: m[3], hidden: /(^|\s)hidden(\s|=|$)/.test(m[2] + " " + m[4]) });
}
const CHOICE_BUTTONS = [...page.matchAll(/<button type="button" class="choice" data-value="([^"]+)" aria-keyshortcuts="([^"]+)">/g)]
  .map((m) => ({ value: m[1], key: m[2] }));
assert.deepStrictEqual(CHOICE_BUTTONS.map((b) => b.key), ["1", "2", "3", "4", "5"]);

class FakeEl {
  constructor(tag, id) {
    this.tagName = tag.toUpperCase(); this.id = id || ""; this.hidden = false; this.textContent = "";
    this.className = ""; this.style = {}; this.attrs = {}; this.children = []; this.listeners = {};
    const set = new Set();
    this.classList = {
      toggle(c, on) { if (on === undefined) on = !set.has(c); if (on) set.add(c); else set.delete(c); return on; },
      contains(c) { return set.has(c); }, add(c) { set.add(c); }, remove(c) { set.delete(c); },
    };
  }
  get firstChild() { return this.children[0] || null; }
  appendChild(c) { this.children.push(c); return c; }
  removeChild(c) { const i = this.children.indexOf(c); if (i < 0) throw new Error("not a child"); this.children.splice(i, 1); return c; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; if (k === "src") delete this.src; }
  addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); }
  fire(type, ev) { for (const fn of this.listeners[type] || []) fn(ev || { target: this }); }
  blur() { this.blurs = (this.blurs || 0) + 1; }
  click() { if (this.onclickHook) this.onclickHook(this); this.fire("click", { target: this }); }
}

function makeEnv(storage) {
  const els = {}, docListeners = {}, winListeners = {}, downloads = [], blobs = new Map(), timers = [];
  const clock = { now: 1e12 };
  let timerSeq = 0;
  for (const s of STATIC_IDS) { const e = new FakeEl(s.tag, s.id); e.hidden = s.hidden; els[s.id] = e; }
  els["page-data"].textContent = dataText;
  const buttons = CHOICE_BUTTONS.map((b) => { const e = new FakeEl("button"); e.attrs["data-value"] = b.value; return e; });
  const body = new FakeEl("body");
  const missing = [];
  const document = {
    title: "", body,
    getElementById(id) { if (!(id in els)) { missing.push(id); return null; } return els[id]; },
    querySelectorAll(sel) { assert.strictEqual(sel, "button[data-value]"); return buttons; },
    createElement(tag) {
      const e = new FakeEl(tag);
      if (tag === "a") e.onclickHook = (a) => downloads.push({ name: a.download, href: a.href });
      return e;
    },
    addEventListener(type, fn) { (docListeners[type] = docListeners[type] || []).push(fn); },
  };
  const window = {
    addEventListener(type, fn) { (winListeners[type] = winListeners[type] || []).push(fn); },
    scrollTo() {}, confirmAnswer: false, confirm() { return window.confirmAnswer; },
  };
  if (storage === "blocked") {
    Object.defineProperty(window, "localStorage", { get() { throw new Error("SecurityError: blocked"); } });
  } else {
    window.localStorage = {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => { storage.set(k, String(v)); },
    };
  }
  class Blob { constructor(parts, opts) { this.parts = parts; this.type = opts && opts.type; } }
  let nUrl = 0;
  const URL = {
    createObjectURL(b) { const u = "blob:fake/" + (++nUrl); blobs.set(u, b); return u; },
    revokeObjectURL(u) { blobs.get(u).revoked = true; },
  };
  const ctx = vm.createContext({
    document, window, Blob, URL, console,
    setTimeout(fn, ms) { const t = { fn, ms, id: ++timerSeq }; timers.push(t); return t.id; },
    clearTimeout(id) { const t = timers.find((x) => x.id === id); if (t) t.fn = () => {}; },
  });
  vm.runInContext("Date.now = () => __clock.now;", Object.assign(ctx, { __clock: clock }));
  vm.runInContext(SCRIPT, ctx);
  assert.deepStrictEqual(missing, [], "ids used by the script but absent from the HTML");
  return {
    ctx, els, buttons, body, document, window, downloads, blobs, timers, clock, docListeners, winListeners,
    tick(ms) { clock.now += ms === undefined ? 300 : ms; },
    key(key, code, extra) {
      const ev = Object.assign({ key, code: code || "", ctrlKey: false, metaKey: false, altKey: false, repeat: false,
        target: body, prevented: false, preventDefault() { this.prevented = true; } }, extra || {});
      for (const fn of docListeners.keydown || []) fn(ev);
      return ev;
    },
    runTimers() {                                   // until empty: a timer may queue another (the second revoke)
      for (let guard = 0; timers.length && guard < 100; guard++) {
        const q = timers.splice(0); q.sort((a, b) => a.ms - b.ms).forEach((t) => t.fn());
      }
    },
    count() { return els.count.textContent; },
    allText() { return Object.values(els).filter((e) => e.id !== "page-data").map((e) => e.textContent).join(" | ") + " | " + document.title; },
  };
}

const results = [];
function check(name, fn) {
  try { fn(); results.push("PASS " + name); } catch (e) { results.push("FAIL " + name + ": " + (e && e.message)); }
}
const colAt = (order, j) => DATA.columns[order[j]];

// 1. full run
const box = new Map();
const A = makeEnv(box);
const pressed1 = [];
check("initial render of pass 1", () => {
  const c = colAt(DATA.order1, 0);
  assert.strictEqual(A.els["label-screen"].hidden, false);
  assert.strictEqual(A.els["between-screen"].hidden, true);
  assert.strictEqual(A.els["done-screen"].hidden, true);
  assert.strictEqual(A.els.floor.textContent, c.floor.replace(/_/g, " "));
  assert.strictEqual(A.els.pass.textContent, "1. tur");
  assert.strictEqual(A.count(), "1 / " + N1);
  assert.strictEqual(A.els.colid.textContent, c.column_id);
  assert.strictEqual(A.els.crops.children.length, c.images.length);
  assert.strictEqual(A.els.crops.getAttribute("data-n"), String(Math.min(4, c.images.length)));
  A.els.crops.children.forEach((img, k) => {
    assert.strictEqual(img.src, "data:image/jpeg;base64," + c.images[k].b64.replace(/~/g, ""));
    assert.ok(!img.src.includes("~"));
    assert.strictEqual(img.width, c.images[k].w); assert.strictEqual(img.height, c.images[k].h);
  });
  assert.strictEqual(A.els["storage-warn"].hidden, true);
  assert.strictEqual(A.els["storage-status"].textContent, "İlerleme bu tarayıcıda kendiliğinden kaydediliyor.");
  assert.ok(box.has(DATA.storage_key), "state saved under the storage key at start");
});
check("every image of every column becomes a clean data URI", () => {
  for (const c of DATA.columns) for (const im of c.images) {
    const b64 = im.b64.replace(/~/g, "");
    assert.ok(/^[A-Za-z0-9+/]+={0,2}$/.test(b64) && b64.length % 4 === 0);
    assert.ok(Buffer.from(b64, "base64").subarray(0, 2).equals(Buffer.from([0xff, 0xd8])), "JPEG SOI");
  }
});
check("key within 250 ms of a render is ignored (double-tap guard)", () => {
  A.key("1", "Digit1");
  assert.strictEqual(A.count(), "1 / " + N1);
});
check("auto-repeat and modifier keys are ignored", () => {
  A.tick(); A.key("1", "Digit1", { repeat: true }); A.key("1", "Digit1", { ctrlKey: true }); A.key("2", "Digit2", { altKey: true });
  assert.strictEqual(A.count(), "1 / " + N1);
});
check("keys 1, AZERTY 'é' (Digit2) and Numpad3 answer", () => {
  A.tick(); const ev = A.key("1", "Digit1"); pressed1.push("starter_bars");
  assert.ok(ev.prevented); assert.strictEqual(A.count(), "2 / " + N1);
  A.tick(); A.key("é", "Digit2"); pressed1.push("formwork");
  assert.strictEqual(A.count(), "3 / " + N1);
  A.tick(); A.key("3", "Numpad3"); pressed1.push("concrete");
  assert.strictEqual(A.count(), "4 / " + N1);
});
check("Z undoes the latest answer and shows that column again", () => {
  A.tick(); A.key("z", "KeyZ"); pressed1.pop();
  assert.strictEqual(A.count(), "3 / " + N1);
  assert.strictEqual(A.els.msg.textContent, "Son cevap geri alındı.");
  assert.strictEqual(A.els.colid.textContent, colAt(DATA.order1, 2).column_id);
  A.tick(); A.key("Z", "KeyZ", { shiftKey: true }); pressed1.pop();
  assert.strictEqual(A.count(), "2 / " + N1);
});
check("clicking an answer button answers (and blurs it); a click inside 250 ms is ignored", () => {
  const b4 = A.buttons[3];
  A.tick(); b4.click(); pressed1.push("mixed_unclear");
  assert.strictEqual(A.count(), "3 / " + N1); assert.ok(b4.blurs >= 1);
  b4.click();
  assert.strictEqual(A.count(), "3 / " + N1);
});
check("the 'Geri al' button undoes", () => {
  A.tick(); A.els.undo.click(); pressed1.pop();
  assert.strictEqual(A.count(), "2 / " + N1);
});
check("pass 1 to the end; then the between screen; keys do nothing there", () => {
  let nBroken = 0;
  for (let j = 1; j < N1; j++) {
    const c = colAt(DATA.order1, j);                // every screen shows its column's images as clean data URIs
    assert.strictEqual(A.els.colid.textContent, c.column_id);
    assert.strictEqual(A.els.crops.children.length, c.images.length);
    A.els.crops.children.forEach((img, k) => {
      assert.ok(!img.src.includes("~"), "a '~' reached an image source");
      assert.strictEqual(img.src, "data:image/jpeg;base64," + c.images[k].b64.split("~").join(""));
      nBroken += c.images[k].b64.includes("~");
    });
    A.tick(); const v = VALUES[j % 5]; A.key(String(j % 5 + 1), "Digit" + (j % 5 + 1)); pressed1.push(v);
  }
  assert.ok(nBroken > 0, "no screen had an image with a broken guard word");
  assert.strictEqual(pressed1.length, N1);
  assert.strictEqual(A.els["label-screen"].hidden, true);
  assert.strictEqual(A.els["between-screen"].hidden, false);
  assert.strictEqual(A.els.where.hidden, true);
  A.tick(); A.key("2", "Digit2");
  assert.strictEqual(JSON.parse(box.get(DATA.storage_key)).p2, false);
});
check("retest start; Z at its first screen cannot reach pass 1", () => {
  A.tick(); A.els["start-retest"].click();
  assert.strictEqual(A.els.pass.textContent, "Tekrar turu");
  assert.strictEqual(A.count(), "1 / " + N2);
  assert.strictEqual(A.els.colid.textContent, colAt(DATA.order2, 0).column_id);
  A.tick(); A.key("z", "KeyZ");
  assert.strictEqual(A.count(), "1 / " + N2);
  assert.strictEqual(A.els.msg.textContent, "Tekrar turu başladı; 1. tur cevapları artık değiştirilemez.");
});
check("no pass-1 answer is shown anywhere during pass 2", () => {
  A.els.msg.textContent = "";
  const t = A.allText();
  for (const s of VALUES.concat(NAMES)) assert.ok(!t.includes(s), "pass-2 screen shows " + s);
});
const pressed2 = [];
check("pass 2 to the end; done screen", () => {
  for (let j = 0; j < N2; j++) { A.tick(); A.key(String((j + 2) % 5 + 1), ""); pressed2.push(VALUES[(j + 2) % 5]); }
  assert.strictEqual(A.els["done-screen"].hidden, false);
  assert.strictEqual(A.els["label-screen"].hidden, true);
});
let exported = [];
check("export downloads user_labels_pass1.json now and user_labels_pass2.json after the timer", () => {
  A.els["export-done"].click();
  assert.deepStrictEqual(A.downloads.map((d) => d.name), ["user_labels_pass1.json"]);
  A.runTimers();
  assert.deepStrictEqual(A.downloads.map((d) => d.name), ["user_labels_pass1.json", "user_labels_pass2.json"]);
  assert.strictEqual(A.els["export-panel"].hidden, false);
  exported = A.downloads.map((d) => JSON.parse(A.blobs.get(d.href).parts.join("")));
  fs.mkdirSync(process.argv[3], { recursive: true });
  for (const d of A.downloads) {                    // the exact downloaded bytes, for score.read_labels
    const p = path.join(process.argv[3], d.name);
    fs.writeFileSync(p + ".tmp", A.blobs.get(d.href).parts.join(""));
    fs.renameSync(p + ".tmp", p);
  }
  assert.ok(A.downloads.every((d) => A.blobs.get(d.href).type === "application/json"));
  assert.ok(A.downloads.every((d) => A.blobs.get(d.href).revoked === true), "object URLs revoked");
});
check("exported files follow CONTRACTS.md (labeler, pass, items[floor, column_id, label, time])", () => {
  [[exported[0], 1, DATA.order1, pressed1], [exported[1], 2, DATA.order2, pressed2]].forEach(([o, p, order, pressed]) => {
    assert.deepStrictEqual(Object.keys(o).slice(0, 3), ["labeler", "pass", "items"]);
    assert.strictEqual(o.labeler, "user"); assert.strictEqual(o.pass, p); assert.strictEqual(typeof o.pass, "number");
    assert.strictEqual(o.items.length, order.length); assert.strictEqual(o.complete, true);
    o.items.forEach((it, j) => {
      assert.deepStrictEqual(Object.keys(it), ["floor", "column_id", "label", "time"]);
      assert.strictEqual(it.floor, colAt(order, j).floor);
      assert.strictEqual(it.column_id, colAt(order, j).column_id);
      assert.strictEqual(it.label, pressed[j]);
      assert.ok(ISO.test(it.time), it.time);
    });
    assert.strictEqual(o.manifest_sha256, DATA.manifest_sha256);
    assert.strictEqual(o.seed, DATA.seed);
    assert.deepStrictEqual(o.floors, DATA.floors);
    assert.strictEqual(o.sha256_checked, DATA.sha256_checked);
  });
});
check("the export body has no field beyond labels, ids and provenance", () => {
  assert.deepStrictEqual(Object.keys(exported[0]).sort(),
    ["complete", "exported_at", "floors", "items", "labeler", "manifest_sha256", "n_columns_in_pass", "pass",
     "script_sha256", "seed", "sha256_checked"]);
});

// 2. second tab, storage event
check("a second tab restores progress; a storage event updates the first tab", () => {
  const box2 = new Map();
  const T1 = makeEnv(box2);
  for (let j = 0; j < 3; j++) { T1.tick(); T1.key("3", "Digit3"); }
  const T2 = makeEnv(box2);
  assert.strictEqual(T2.count(), "4 / " + N1);
  for (let j = 0; j < 2; j++) { T2.tick(); T2.key("2", "Digit2"); }
  for (const fn of T1.winListeners.storage) fn({ key: "other_key" });
  assert.strictEqual(T1.count(), "4 / " + N1);
  for (const fn of T1.winListeners.storage) fn({ key: DATA.storage_key });
  assert.strictEqual(T1.count(), "6 / " + N1);
});

// 3. blocked storage
check("blocked storage: page still works, says so, and warns before closing with unsaved answers", () => {
  const B = makeEnv("blocked");
  assert.strictEqual(B.els["storage-warn"].hidden, false);
  assert.strictEqual(B.els["storage-status"].textContent, "Tarayıcı kaydı kullanılamıyor.");
  assert.strictEqual(B.els["storage-status"].className, "warn");
  B.tick(); B.key("1", "Digit1");
  assert.strictEqual(B.count(), "2 / " + N1);
  const ev = { prevented: false, preventDefault() { this.prevented = true; }, returnValue: undefined };
  for (const fn of B.winListeners.beforeunload) fn(ev);
  assert.strictEqual(ev.prevented, true);
  B.els.export.click(); B.runTimers();
  assert.deepStrictEqual(B.downloads.map((d) => d.name), ["user_labels_pass1.json", "user_labels_pass2.json"]);
  const ev2 = { prevented: false, preventDefault() { this.prevented = true; } };
  for (const fn of B.winListeners.beforeunload) fn(ev2);
  assert.strictEqual(ev2.prevented, false);
  const p2 = JSON.parse(B.blobs.get(B.downloads[1].href).parts.join(""));
  assert.strictEqual(p2.items.length, 0); assert.strictEqual(p2.complete, false);
});

// 4. reset, zoom, text fields
check("reset asks first; cancel keeps answers, OK clears them", () => {
  const R = makeEnv(new Map());
  R.tick(); R.key("1", "Digit1");
  R.window.confirmAnswer = false; R.els.reset.click();
  assert.strictEqual(R.count(), "2 / " + N1);
  R.window.confirmAnswer = true; R.els.reset.click();
  assert.strictEqual(R.count(), "1 / " + N1);
  assert.strictEqual(R.els.msg.textContent, "Bütün cevaplar silindi.");
});
check("zoom opens on an image click and closes on Escape or a click", () => {
  const Z = makeEnv(new Map());
  const img = Z.els.crops.children[0];
  img.fire("click");
  assert.strictEqual(Z.els.zoom.hidden, false); assert.strictEqual(Z.els["zoom-img"].src, img.src);
  Z.key("Escape", "Escape");
  assert.strictEqual(Z.els.zoom.hidden, true); assert.strictEqual(Z.els["zoom-img"].src, undefined);
  img.fire("click"); Z.els.zoom.click();
  assert.strictEqual(Z.els.zoom.hidden, true);
  img.fire("click"); Z.tick(); Z.key("3", "Digit3");
  assert.strictEqual(Z.els.zoom.hidden, true); assert.strictEqual(Z.count(), "2 / " + N1);
});
check("keys typed into a text field are ignored (guard on INPUT/TEXTAREA/SELECT)", () => {
  const I = makeEnv(new Map());
  I.tick(); I.key("1", "Digit1", { target: { tagName: "INPUT" } });
  assert.strictEqual(I.count(), "1 / " + N1);
});

console.log(results.join("\n"));
const failed = results.filter((r) => r.startsWith("FAIL")).length;
console.log(`${results.length - failed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
"""


def test_page_ui_in_node():
    node = node_path()
    page, _ = built_page(0)
    assert any(mlp.B64_BREAK in im["b64"] for c in page_data(page)["columns"] for im in c["images"]), \
        "the fake-DOM run must see an image whose base64 carried a broken guard word"
    page_file = DEV / "label_page_ui_page.html"
    mlp.write_bytes_atomic(page_file, page.encode("utf-8"))
    mlp.write_bytes_atomic(UI_CHECK, UI_CHECKS.encode("utf-8"))
    for name in ("user_labels_pass1.json", "user_labels_pass2.json"):
        (UI_EXPORTS / name).unlink(missing_ok=True)
    res = subprocess.run([node, str(UI_CHECK), str(page_file), str(UI_EXPORTS)], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=180, cwd=str(DEV))
    assert res.returncode == 0, res.stdout + res.stderr
    lines = res.stdout.strip().splitlines()
    assert lines[-1].endswith("passed, 0 failed") and int(lines[-1].split()[0]) >= 20, res.stdout
    # the downloaded files are accepted by the frozen scorer's reader
    import score  # noqa: E402  (scripts/cmp728 is on sys.path)
    data = page_data(page)
    want = {(c["floor"], c["column_id"]) for c in data["columns"]}
    for p, n in ((1, len(data["order1"])), (2, len(data["order2"]))):
        labels = score.read_labels(UI_EXPORTS / f"user_labels_pass{p}.json", expected_pass=p)
        assert labels.n_items == n and len(labels.by_column) == n and labels.n_duplicate_items == 0
        assert set(labels.by_column) <= want


def main() -> int:
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
