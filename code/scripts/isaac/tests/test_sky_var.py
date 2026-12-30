"""M5 Task 6: light and sky variety (sky_var.py).

The brief's six tests run on synthetic lat-long skies: look.dome_texture's gradient for a sun with a disc planted
on that sun (about 1e5 times the sky's median, as the downloaded skies' suns are), flat and CIE overcast gradients,
and two equal discs. The expected values come from the brief's rules (look.dome_texture's row and column rules, the
roll k = round((A_tex - az) W / 360), the author values) and from look's functions, never from sky_var itself.

Beyond the brief: CODE_FILES is the module's import closure and importing the module loads no USD or engine; prepare
writes the prepared image and its record under m5_folder("assets", "skies", name), records the hashes and the mean
radiance of what it wrote and never overwrites; draw_variety is seeded, keeps its ranges and the luminance of the sun's
colour, draws the sky factor log-uniform, picks among the clear skies within the tolerance and takes the nearest one
with the gap recorded when none lies within it; sample_sky reads the column rule bilinearly across the seam; main
prepares the skies of the download record.
"""
from __future__ import annotations

import hashlib
import json
import os

import cv2
import numpy as np
import pytest

import look
import m5_paths
import paths as P
import sky_var as S
from conftest import import_closure, loaded_on_import

W = 1024                                       # the synthetic skies: W x W / 2, look.dome_texture's layout
STEP = 360.0 / W                               # one column, in degrees of azimuth
DISC_DEG = 1.5                                 # the planted disc's angular radius
SUN_RGB = (2.0e4, 1.9e4, 1.75e4)               # the planted disc's radiance
LUMA = np.array([0.2126, 0.7152, 0.0722])      # BT.709 luminance weights


def grid(h, w):
    """(elevations (h,), azimuths (w,)) of the pixel centres by look.dome_texture's row and column rules."""
    return 90.0 - 180.0 * (np.arange(h) + 0.5) / h, 180.0 - 360.0 * (np.arange(w) + 0.5) / w


def angles(shape, el, az):
    """The angle in degrees between each pixel centre's direction and the direction (el, az), by the chord."""
    e, a = grid(*shape[:2])
    d = look.sun_direction(e[:, None], a[None, :])
    return np.degrees(2.0 * np.arcsin(np.linalg.norm(d - look.sun_direction(el, az), axis=-1) / 2.0))


def plant(img, el, az, radius_deg=DISC_DEG, rgb=SUN_RGB):
    """(a float32 copy of img with every pixel within radius_deg of (el, az) set to rgb, the disc's mask)."""
    mask = angles(img.shape, el, az) <= radius_deg
    out = np.array(img, dtype=np.float32, copy=True)
    out[mask] = rgb
    return out, mask


def clear_sky(el, az, width=W):
    """look.dome_texture of a sun at (el, az) with a disc planted on that sun."""
    return plant(look.dome_texture(el, az, width=width), el, az)[0]


def overcast_sky(width=W, zenith=0.8, tint=(1.0, 1.0, 1.0)):
    """The CIE overcast gradient zenith (1 + 2 sin el) / 3 above the horizon and 0.1 below it, times tint, float32."""
    e, _ = grid(width // 2, width)
    row = np.where(e > 0, zenith * (1.0 + 2.0 * np.sin(np.radians(e))) / 3.0, 0.1)
    return (np.repeat(row[:, None], width, axis=1)[..., None] * np.asarray(tint)).astype(np.float32)


def az_error(a, b):
    """|a - b| in degrees of azimuth, wrapped into [0, 180]."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def upper_mean(rgb):
    """The solid-angle mean of the BT.709 luminance over the pixels above the horizon (a pixel's solid angle is
    proportional to the cosine of its row's elevation)."""
    e, _ = grid(*rgb.shape[:2])
    up = e > 0
    weight = np.cos(np.radians(e[up]))
    return float(((np.asarray(rgb, np.float64)[up] @ LUMA).mean(axis=1) * weight).sum() / weight.sum())


def write_sky(path, rgb) -> str:
    """rgb as a new Radiance file at path (cv2 from BGR, as the downloaded skies decode); the path as a str."""
    ok, buf = cv2.imencode(".hdr", cv2.cvtColor(np.ascontiguousarray(rgb, np.float32), cv2.COLOR_RGB2BGR))
    assert ok
    with open(path, "xb") as f:
        f.write(buf.tobytes())
    return str(path)


def read_hdr(path) -> np.ndarray:
    """The float32 RGB image of the Radiance file at path."""
    with open(path, "rb") as f:
        bgr = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_UNCHANGED)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def file_sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@pytest.fixture
def roots(tmp_path, monkeypatch):
    """tmp_path, with paths.ISX_OUT and paths.OUT_DIR moved under it, so that m5_folder's places lie there."""
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    return tmp_path


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """{name: prepare's record} of three clear skies, their suns at about 20, 38 and 56 degrees, and two overcast
    skies, all 512 x 256, prepared under a temporary ISX_OUT."""
    base = tmp_path_factory.mktemp("skies")
    skies = {"clear20": clear_sky(20.0, -36.0, 512), "clear38": clear_sky(38.0, -36.0, 512),
             "clear56": clear_sky(56.0, 110.0, 512), "grey1": overcast_sky(512, 0.8),
             "grey2": overcast_sky(512, 1.3, (0.95, 1.0, 1.05))}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(P, "ISX_OUT", str(base / "isx"))
        return {name: S.prepare(write_sky(base / f"{name}_4k.hdr", sky), name) for name, sky in skies.items()}


# the brief's tests

@pytest.mark.parametrize("el, az", [(37.3, -61.7), (62.1, 151.4), (18.6, 179.93), (71.0, -178.2), (45.0, 0.17)])
def test_find_sun_on_a_disc(el, az):
    # the planted disc's centre within half a column in azimuth and in elevation; the last three discs reach across
    # the seam between the last column and the first
    sun = S.find_sun(clear_sky(el, az))
    assert abs(sun["el_deg"] - el) <= STEP / 2 and az_error(sun["az_deg"], az) <= STEP / 2
    # col and row are the centre's place by the inverse of the column and row rules
    assert 0.0 <= sun["col"] < W
    assert az_error(180.0 - 360.0 * (sun["col"] + 0.5) / W, sun["az_deg"]) <= 1e-9
    assert abs(90.0 - 180.0 * (sun["row"] + 0.5) / (W // 2) - sun["el_deg"]) <= 1e-9
    assert abs(sun["radius_px"] - DISC_DEG / STEP) <= 1.0
    assert (sun["width"], sun["height"]) == (W, W // 2)


def test_find_sun_on_overcast_and_two_spots(roots):
    # Review Focus 3: a sky with no sun disc is overcast; one with several bright spots is refused, never rolled on a
    # guessed azimuth, and the search record says why
    flat = np.full((W // 2, W, 3), 0.6, np.float32)
    for sky in (flat, overcast_sky()):
        assert S.find_sun(sky) is None
        search = S.sun_search(sky)
        assert search["sun"] is None and search["verdict"] == "overcast" and search["spots"] == 0
        assert "no pixel reaches" in search["reason"] and search["peak_contrast"] < S.SUN_CONTRAST
    two = plant(clear_sky(40.0, 30.0), 55.0, -120.0)[0]
    assert S.find_sun(two) is None
    search = S.sun_search(two)
    assert search["sun"] is None and search["verdict"] == "refused" and search["spots"] == 2
    assert "2 bright spots" in search["reason"]
    with pytest.raises(ValueError, match="2 bright spots"):
        S.prepare(write_sky(roots / "two_4k.hdr", two), "twospots")
    assert not os.path.lexists(m5_paths.m5_folder("assets", "skies", "twospots"))
    # the only bright spot below the horizon is no sun either: refused
    low = plant(flat, -20.0, 45.0)[0]
    assert S.find_sun(low) is None
    search = S.sun_search(low)
    assert search["verdict"] == "refused" and search["spots"] == 1 and "below the horizon" in search["reason"]
    # the flat sky is prepared as an overcast sky, unpainted, with the reason recorded
    record = S.prepare(write_sky(roots / "flat_4k.hdr", flat), "flat")
    assert record["kind"] == "overcast" and record["sun"] is None and record["painted"] is None
    assert "no pixel reaches" in record["search"]["reason"]
    assert np.array_equal(read_hdr(record["image"]["path"]), read_hdr(roots / "flat_4k.hdr"))


@pytest.mark.parametrize("el, az", [(33.7, -35.9), (24.0, 179.9)])
def test_paint_out_removes_the_disc(el, az):
    sky = clear_sky(el, az)
    before = sky.copy()
    out = S.paint_out(sky, S.find_sun(sky))
    a = angles(sky.shape, el, az)
    disc, ring = a <= DISC_DEG, (a > DISC_DEG + 2 * STEP) & (a <= DISC_DEG + 4 * STEP)
    assert np.all(out[disc] <= 1.5 * out[ring].mean(axis=0))           # each channel of each pixel inside the disc
    far = a > DISC_DEG + 3 * STEP
    assert np.array_equal(out[far], sky[far])                         # only the disc and its margin change
    assert S.find_sun(out) is None and S.sun_search(out)["spots"] == 0
    assert np.array_equal(sky, before) and out.shape == sky.shape


def test_roll_puts_the_sun_on_the_draw_azimuth():
    sky = clear_sky(33.7, -35.9)
    sun = S.find_sun(sky)
    for draw_az in (0.0, 90.0, 179.95, -179.95, 261.1, 359.9, -35.9, 720.5):
        rolled = S.roll(sky, sun["az_deg"], draw_az)
        k = round((sun["az_deg"] - draw_az) * W / 360.0) % W         # the brief's k, with A_tex the sun's azimuth
        assert np.array_equal(rolled, np.roll(sky, k, axis=1))
        found = S.find_sun(rolled)
        assert az_error(found["az_deg"], draw_az) <= 360.0 / W, draw_az
        assert abs(found["el_deg"] - sun["el_deg"]) <= 1e-9
    with pytest.raises(ValueError, match="never rolled"):
        S.roll(sky, None, 10.0)


def test_weather_is_independent_of_sun_height(prepared):
    records = list(prepared.values())
    for band, el in enumerate((25.0, 45.0, 65.0)):              # one sun height in each band, 2000 seeds each
        seeds = range(2000 * band, 2000 * band + 2000)
        weathers = [S.draw_variety(seed, el, 120.0, records)["weather"] for seed in seeds]
        share = weathers.count("overcast") / len(weathers)
        assert abs(share - 0.3) <= 0.03, (el, share)
    for seed in range(300):                                     # a draw's weather does not move with its sun's height
        assert len({S.draw_variety(seed, el, 120.0, records)["weather"] for el in (15.0, 45.0, 75.0)}) == 1


def test_layer_overrides_only_sun_and_sky(prepared, tmp_path):
    from pxr import Sdf, Usd, UsdGeom
    records = list(prepared.values())
    el, az = 47.0, 200.0
    drawn = [S.draw_variety(seed, el, az, records) for seed in range(100)]
    variety = next(v for v in drawn if v["weather"] == "clear")
    out = tmp_path / "layers" / "c000_d00" / "sky.usda"
    written = S.write_layer(str(out), variety)
    layer = Sdf.Layer.FindOrOpen(str(out))
    assert list(layer.subLayerPaths) == []
    specs = []
    layer.Traverse(Sdf.Path.absoluteRootPath, specs.append)
    assert {str(p) for p in specs if p.IsPrimPath()} == {"/World", "/World/Lights", look.SUN_PATH, look.SKY_PATH}
    assert {str(p) for p in specs if p.IsPropertyPath()} == {
        f"{look.SUN_PATH}.inputs:intensity", f"{look.SUN_PATH}.inputs:color", f"{look.SKY_PATH}.inputs:texture:file",
        f"{look.SKY_PATH}.inputs:intensity"}
    for path in ("/World", "/World/Lights", look.SUN_PATH, look.SKY_PATH):
        spec = layer.GetPrimAtPath(path)
        assert spec.specifier == Sdf.SpecifierOver and spec.typeName == ""
    sun, sky = layer.GetPrimAtPath(look.SUN_PATH), layer.GetPrimAtPath(look.SKY_PATH)
    sun_intensity = look.sun_intensity(el) * look.CALIBRATION["sun"] * variety["sun_factor"]
    assert sun.attributes["inputs:intensity"].default == pytest.approx(sun_intensity, rel=1e-6)
    colour = np.array(look.sun_colour(el)) * np.array(variety["colour"])
    assert np.allclose(np.array(sun.attributes["inputs:color"].default), colour, rtol=1e-6)
    record = prepared[variety["sky"]]
    dome = look.dome_texture(el, az, width=1024)               # M3's dome for the draw's sun, at its width
    scale = upper_mean(dome) * variety["sky_factor"] / upper_mean(read_hdr(record["image"]["path"]))
    assert variety["radiance_scale"] == pytest.approx(scale, rel=1e-9)
    assert sky.attributes["inputs:intensity"].default == pytest.approx(look.CALIBRATION["dome"] * scale, rel=1e-6)
    texture = sky.attributes["inputs:texture:file"].default.path
    assert texture == written["texture"]["path"] == P.posix(str(out)[:-5] + ".hdr")
    assert written["texture"]["sha256"] == file_sha256(texture) and written["layer"]["sha256"] == file_sha256(out)
    # the texture is the prepared sky rolled by the brief's k, which puts its sun on the draw's azimuth
    width = record["image"]["width"]
    k = round((record["sun"]["az_deg"] - az) * width / 360.0) % width
    assert variety["roll"] == k
    assert np.array_equal(read_hdr(texture), np.roll(read_hdr(record["image"]["path"]), k, axis=1))
    # over the stage's own lights the layer changes those four values and keeps the rest
    base = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(base, "/World")
    look.author_lights(base, el, az, "dome.hdr")
    base_path = str(tmp_path / "base.usda")
    base.GetRootLayer().Export(base_path)
    root = Sdf.Layer.CreateAnonymous()
    root.subLayerPaths.append(str(out))
    root.subLayerPaths.append(base_path)
    stage = Usd.Stage.Open(root)
    lit_sun, lit_sky = stage.GetPrimAtPath(look.SUN_PATH), stage.GetPrimAtPath(look.SKY_PATH)
    assert lit_sun.GetTypeName() == "DistantLight" and lit_sky.GetTypeName() == "DomeLight"
    assert lit_sun.GetAttribute("inputs:intensity").Get() == pytest.approx(sun_intensity, rel=1e-6)
    assert tuple(lit_sun.GetAttribute("xformOp:rotateXYZ").Get()) == pytest.approx(look.sun_rotate_xyz(el, az))
    assert lit_sky.GetAttribute("inputs:texture:file").Get().path == texture
    assert lit_sky.GetAttribute("inputs:intensity").Get() == pytest.approx(look.CALIBRATION["dome"] * scale, rel=1e-6)
    assert tuple(lit_sky.GetAttribute("xformOp:rotateXYZ").Get()) == (90.0, 0.0, 0.0)
    assert lit_sky.GetAttribute("inputs:texture:format").Get() == "latlong"
    # an overcast sky is never rolled; a layer is never overwritten
    grey = next(v for v in drawn if v["weather"] == "overcast")
    assert grey["roll"] == 0
    out2 = tmp_path / "layers" / "c000_d01" / "sky.usda"
    S.write_layer(str(out2), grey)
    assert np.array_equal(read_hdr(str(out2)[:-5] + ".hdr"), read_hdr(prepared[grey["sky"]]["image"]["path"]))
    with pytest.raises(FileExistsError, match="rename"):
        S.write_layer(str(out2), grey)


# beyond the brief

def test_author_values():
    assert (S.OVERCAST_SHARE, S.ELEVATION_TOL_DEG, S.SKY_FACTOR, S.SUN_FACTOR_CLEAR, S.SUN_FACTOR_OVERCAST,
            S.COLOUR_SHIFT) == (0.3, 10.0, (0.8, 1.25), (0.9, 1.1), (0.15, 0.35), 0.05)
    values = dict(S.AUTHOR_VALUES)
    assert "author" in values.pop("source")
    assert values == {"overcast_share": 0.3, "elevation_tol_deg": 10.0, "sky_factor": [0.8, 1.25],
                      "sky_factor_draw": "log-uniform", "sun_factor_clear": [0.9, 1.1],
                      "sun_factor_overcast": [0.15, 0.35], "colour_shift": 0.05}


def test_prepare_writes_the_image_and_its_record(roots):
    sky = clear_sky(33.7, -35.9)
    src = write_sky(roots / "sky_a_4k.hdr", sky)
    record = S.prepare(src, "sky_a")
    folder = m5_paths.m5_folder("assets", "skies", "sky_a")
    assert sorted(os.listdir(folder)) == ["sky.hdr", "sky.json"]
    with open(os.path.join(folder, "sky.json"), "rb") as f:
        data = f.read()
    assert b"\r" not in data and json.loads(data) == record
    image_path = os.path.join(folder, "sky.hdr")
    assert record["image"]["path"] == P.posix(image_path)
    assert record["sha256"] == record["image"]["sha256"] == file_sha256(image_path)
    assert record["source"] == {"path": P.posix(src), "sha256": file_sha256(src), "bytes": os.path.getsize(src)}
    assert record["kind"] == "clear" and record["search"]["verdict"] == "sun"
    assert abs(record["sun"]["el_deg"] - 33.7) <= STEP / 2 and az_error(record["sun"]["az_deg"], -35.9) <= STEP / 2
    image = read_hdr(image_path)
    assert (record["image"]["width"], record["image"]["height"]) == (W, W // 2)
    assert S.find_sun(image) is None and record["after"]["spots"] == 0      # the written image holds no sun
    assert record["mean_radiance"] == pytest.approx(upper_mean(image), rel=1e-9)
    assert record["source_mean_radiance"] == pytest.approx(upper_mean(read_hdr(src)), rel=1e-9)
    assert 0.0 < record["painted"]["removed_share"] < 1.0
    far = angles(image.shape, 33.7, -35.9) > DISC_DEG + 3 * STEP
    assert np.array_equal(image[far], read_hdr(src)[far])                   # elsewhere the source as Radiance holds it
    assert record["code"] == P.code_hashes(*S.CODE_FILES)
    # a prepared sky is never overwritten, and its name must be a plain name free of the refusal marks
    with pytest.raises(FileExistsError, match="rename"):
        S.prepare(src, "sky_a")
    for name in ("../escape", "realsky", "labels"):
        with pytest.raises(ValueError):
            S.prepare(src, name)
    assert S.load_record("sky_a") == record


def test_draw_variety_is_seeded_and_in_range(prepared):
    records = list(prepared.values())
    first = S.draw_variety(1300802063, 47.0, 261.1, records)
    assert first == S.draw_variety(1300802063, 47.0, 261.1, list(reversed(records)))
    assert first != S.draw_variety(705741734, 47.0, 261.1, records)
    json.dumps(first, allow_nan=False)                                     # a plain JSON record
    seen = [S.draw_variety(seed, 47.0, 261.1, records) for seed in range(2000)]
    base = np.array(look.sun_colour(47.0))
    dome = upper_mean(look.dome_texture(47.0, 261.1, width=1024))
    for v in seen:
        assert 0.8 <= v["sky_factor"] <= 1.25
        lo, hi = S.SUN_FACTOR_CLEAR if v["weather"] == "clear" else S.SUN_FACTOR_OVERCAST
        assert lo <= v["sun_factor"] <= hi
        t = v["colour_t"]
        assert -0.05 <= t <= 0.05
        assert np.allclose(np.array(v["colour"]) / v["colour"][1], (1 + t, 1.0, 1 - t), rtol=1e-12)
        assert LUMA @ (base * v["colour"]) == pytest.approx(LUMA @ base, rel=1e-12)    # the luminance is kept
        assert v["sun_colour"] == pytest.approx(list(base * v["colour"]), rel=1e-12)
        sun_intensity = look.sun_intensity(47.0) * look.CALIBRATION["sun"] * v["sun_factor"]
        assert v["sun_intensity"] == pytest.approx(sun_intensity, rel=1e-12)
        record = prepared[v["sky"]]
        assert v["radiance_scale"] == pytest.approx(dome * v["sky_factor"] / record["mean_radiance"], rel=1e-9)
        assert v["dome_intensity"] == pytest.approx(look.CALIBRATION["dome"] * v["radiance_scale"], rel=1e-12)
        assert v["values"] == S.AUTHOR_VALUES
    # the sky factor is log-uniform over (0.8, 1.25), whose logs lie symmetric about 0: half of the draws fall below 1,
    # where a uniform draw would put 0.444
    below = sum(v["sky_factor"] < 1.0 for v in seen) / len(seen)
    assert abs(below - 0.5) <= 0.03
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            S.draw_variety(1, bad, 10.0, records)
        with pytest.raises(ValueError):
            S.draw_variety(1, 40.0, bad, records)


def test_clear_sky_within_tolerance_or_nearest(prepared):
    records = list(prepared.values())

    def drawn(el, weather):
        return [v for v in (S.draw_variety(seed, el, 0.0, records) for seed in range(300)) if v["weather"] == weather]

    assert {v["sky"] for v in drawn(47.0, "clear")} == {"clear38", "clear56"}
    assert {v["sky"] for v in drawn(29.0, "clear")} == {"clear20", "clear38"}
    for v in drawn(47.0, "clear"):
        assert v["within_tolerance"] is True and v["elevation_gap"] <= 10.0
        assert v["elevation_gap"] == pytest.approx(abs(prepared[v["sky"]]["sun"]["el_deg"] - 47.0))
    far = drawn(80.0, "clear")                                  # none within 10 degrees: the nearest, its gap recorded
    assert {v["sky"] for v in far} == {"clear56"} and not any(v["within_tolerance"] for v in far)
    assert far[0]["elevation_gap"] == pytest.approx(80.0 - prepared["clear56"]["sun"]["el_deg"])
    grey = drawn(47.0, "overcast")
    assert {v["sky"] for v in grey} == {"grey1", "grey2"}
    assert all(v["roll"] == 0 and v["elevation_gap"] is None and v["within_tolerance"] is None for v in grey)
    clear_only = [r for r in records if r["kind"] == "clear"]
    with pytest.raises(ValueError, match="overcast"):
        S.draw_variety(grey[0]["draw"]["scene_seed"], 47.0, 0.0, clear_only)
    with pytest.raises(ValueError, match="twice"):
        S.draw_variety(1, 47.0, 0.0, records + records[:1])


def test_write_layer_refuses_what_it_cannot_trust(prepared, tmp_path, monkeypatch):
    # Review Focus 3 again: a roll off the roll rule, or any roll of an overcast sky, is refused, as are a sky image
    # whose bytes are not the recorded ones and a layer that is not an .usda; nothing is written
    records = list(prepared.values())
    drawn = [S.draw_variety(seed, 47.0, 200.0, records) for seed in range(100)]
    clear = next(v for v in drawn if v["weather"] == "clear")
    grey = next(v for v in drawn if v["weather"] == "overcast")
    cases = {"a.usdc": clear, "b.usda": {**clear, "roll": (clear["roll"] + 1) % 512}, "c.usda": {**grey, "roll": 3},
             "d.usda": {**clear, "sky_image": {**clear["sky_image"], "sha256": "0" * 64}}}
    for name, variety in cases.items():
        with pytest.raises(ValueError):
            S.write_layer(str(tmp_path / name), variety)
    assert os.listdir(tmp_path) == []
    # the column rule holds for the measured dome orientation only
    monkeypatch.setitem(look.CALIBRATION, "dome_flip", True)
    sky = clear_sky(30.0, 10.0, 256)
    for call in (lambda: S.roll(sky, 10.0, 20.0), lambda: S.sample_sky(sky, [[0.0, 1.0, 0.0]]),
                 lambda: S.write_layer(str(tmp_path / "e.usda"), clear)):
        with pytest.raises(ValueError, match="measured dome orientation"):
            call()
    assert os.listdir(tmp_path) == []


def test_sample_sky_reads_the_column_rule():
    tex = look.dome_texture(30.0, 75.0, width=256)
    h, w = tex.shape[:2]
    e, a = grid(h, w)
    i, j = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    dirs = 3.0 * look.sun_direction(e[i], a[j])                 # any length, as encode.pixel_directions gives them
    assert np.allclose(S.sample_sky(tex, dirs), tex, rtol=1e-6, atol=1e-9)
    for j0 in (10, w - 1):                                     # halfway between two columns, across the seam too
        mid = 180.0 - 360.0 * (j0 + 1.0) / w
        got = S.sample_sky(tex, look.sun_direction(e[40], mid))
        assert np.allclose(got, (tex[40, j0] + tex[40, (j0 + 1) % w]) / 2.0, rtol=1e-6)
    got = S.sample_sky(tex, look.sun_direction((e[40] + e[41]) / 2.0, a[7]))
    assert np.allclose(got, (tex[40, 7] + tex[41, 7]) / 2.0, rtol=1e-6)
    # beyond the first and the last row's centres the rows are held, not wrapped
    assert np.allclose(S.sample_sky(tex, look.sun_direction(89.9, a[7])), tex[0, 7], rtol=1e-6)
    assert np.allclose(S.sample_sky(tex, look.sun_direction(-89.9, a[7])), tex[h - 1, 7], rtol=1e-6)
    assert S.sample_sky(tex, dirs[:2, :3]).shape == (2, 3, 3)
    for bad in ([0.0, 0.0, 0.0], [np.nan, 0.0, 1.0]):
        with pytest.raises(ValueError):
            S.sample_sky(tex, np.array([bad]))


def test_code_files_are_the_import_closure():
    assert len(S.CODE_FILES) == len(set(S.CODE_FILES))
    assert set(S.CODE_FILES) == import_closure("sky_var.py") == {"sky_var.py", "jsnum.py", "look.py", "m5_paths.py",
                                                                 "paths.py"}


def test_no_usd_or_engine_on_import():
    assert loaded_on_import("sky_var", ["pxr", "omni", "isaacsim", "carb"]) == []


def test_main_prepares_the_downloaded_skies(roots, capsys):
    skies = {"sky_a": clear_sky(40.0, 20.0, 512), "sky_b": overcast_sky(512),
             "sky_c": plant(clear_sky(40.0, 20.0, 512), 60.0, -100.0)[0]}
    items = []
    for name, rgb in skies.items():
        path = write_sky(roots / f"{name}_4k.hdr", rgb)
        items.append({"kind": "skies", "name": name, "path": P.posix(path), "sha256": file_sha256(path)})
    items.append({"kind": "textures", "name": "not_a_sky", "path": "x", "sha256": "0" * 64})
    records = m5_paths.m5_folder("records")
    os.makedirs(records)
    with open(os.path.join(records, "downloads.json"), "x", encoding="utf-8") as f:
        json.dump({"format": "m5-downloads/1", "items": items}, f)
    assert S.main([]) == 1                                      # sky_c is refused
    out = capsys.readouterr().out
    assert "sky_a clear" in out and "sky_b overcast" in out and "sky_c refused" in out and "not_a_sky" not in out
    folder = m5_paths.m5_folder("assets", "skies")
    assert sorted(os.listdir(folder)) == ["sky_a", "sky_b"]
    with open(os.path.join(P.OUT_DIR, "LOG.md"), encoding="utf-8") as f:
        log = f.read()
    assert log.count("\n") == 1 and "sky_var" in log and "1 clear, 1 overcast and 1 refused" in log
    with pytest.raises(FileExistsError, match="rename"):        # outputs are never overwritten
        S.main([])
    assert S.main(["--names", "sky_c"]) == 1
    # a source whose bytes differ from the download record stops before anything is written
    items[2]["sha256"] = "0" * 64
    os.replace(os.path.join(records, "downloads.json"), os.path.join(records, "old.json"))
    with open(os.path.join(records, "downloads.json"), "x", encoding="utf-8") as f:
        json.dump({"format": "m5-downloads/1", "items": items}, f)
    with pytest.raises(ValueError, match="sha256"):
        S.main(["--names", "sky_c"])
