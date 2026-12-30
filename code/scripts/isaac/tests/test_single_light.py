"""M5 Task 23: the single-light layer (single_light.py), the single set of design 5.12 (1).

The single set equals the varied set but lights every frame of every draw by one fixed sky and one fixed sun: the
prepared clear sky kloofendal_43d_clear_puresky at the varied ranges' centre values (sky factor 1, sun factor 1,
colour shift 0), with the sun at the sky's elevation and at its azimuth plus 90 degrees, so that the sky's texture is
rolled a quarter turn (3072 of 4096 columns).

The tests run on a synthetic sky of that name and of the downloaded one's size (4096 x 2048), prepared by
sky_var.prepare under a temporary ISX_OUT: a gradient that brightens towards the sun's azimuth, a fixed noise (so that
no two rolls give the same image) and a sun disc planted at the recorded elevation 42.93 and azimuth -36.16. The
expected values come from the brief's rules and from look's functions, with the sun's elevation el and the azimuth az
(the sky's sun azimuth plus 90) read from the prepared sky's record: the rotateXYZ (90 - el, 0, az), the sun's
look.sun_intensity(el) x CALIBRATION["sun"] and look.sun_colour(el), the dome's CALIBRATION["dome"] x the mean radiance
of look.dome_texture(el, az) over the prepared image's, and the roll 3072 as a literal. None comes from single_light.

Beyond the brief: the fixed values are the centres of sky_var's ranges; the record has sky_var.write_layer's form with
a format of its own; write_layer refuses a variety other than the fixed one, a sky image whose bytes are not the
recorded ones, a layer that is not an .usda and a dome orientation other than the measured one, writing nothing;
variety refuses a missing or overcast sky; CODE_FILES is the import closure, and importing the module loads no USD or
engine.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import cv2
import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom

import look
import m5_paths
import paths as P
import single_light as L
import sky_var
from conftest import import_closure, loaded_on_import

SKY = "kloofendal_43d_clear_puresky"           # the brief's sky
W, H = 4096, 2048                              # the downloaded sky's size
SUN_EL, SUN_AZ = 42.93, -36.16                 # its recorded sun (recon note), planted on the synthetic sky
QUARTER = 3072                                 # the brief's roll: a quarter turn, 3072 of 4096 columns
DISC_DEG = 0.6                                 # the planted disc's angular radius, about the real one's
SUN_RGB = (3.0e4, 2.9e4, 2.7e4)                # the planted disc's radiance, about 5e4 times the sky's median
LUMA = np.array([0.2126, 0.7152, 0.0722])      # BT.709 luminance weights
SUN_ATTRS = {"xformOp:rotateXYZ", "inputs:intensity", "inputs:color"}
SKY_ATTRS = {"inputs:texture:file", "inputs:intensity"}


def grid(h, w):
    """(elevations (h,), azimuths (w,)) of the pixel centres by look.dome_texture's row and column rules."""
    return 90.0 - 180.0 * (np.arange(h) + 0.5) / h, 180.0 - 360.0 * (np.arange(w) + 0.5) / w


def plant(img, el, az, radius_deg=DISC_DEG, rgb=SUN_RGB):
    """A float32 copy of img with every pixel within radius_deg of the direction (el, az) set to rgb (the angle by
    the chord, in the rows that the disc can reach)."""
    e, a = grid(*img.shape[:2])
    rows = np.nonzero(np.abs(e - el) <= radius_deg + 1.0)[0]
    d = look.sun_direction(e[rows][:, None], a[None, :])
    angle = np.degrees(2.0 * np.arcsin(np.minimum(np.linalg.norm(d - look.sun_direction(el, az), axis=-1) / 2.0,
                                                  1.0)))
    out = np.array(img, dtype=np.float32, copy=True)
    block = out[rows]
    block[angle <= radius_deg] = rgb
    out[rows] = block
    return out


def source_sky() -> np.ndarray:
    """The synthetic downloaded sky (H x W, float32 RGB): above the horizon 0.35 + 0.45 sin el, brighter by up to 30 %
    towards the sun's azimuth, 0.12 below it, times a fixed noise of up to 5 % and a bluish tint, with the sun disc
    planted at (SUN_EL, SUN_AZ)."""
    e, a = grid(H, W)
    base = np.where(e > 0, 0.35 + 0.45 * np.sin(np.radians(np.clip(e, 0.0, 90.0))), 0.12).astype(np.float32)
    glow = (1.0 + 0.3 * np.cos(np.radians(a - SUN_AZ))).astype(np.float32)
    noise = 1.0 + 0.05 * np.random.default_rng(23).random((H, W), dtype=np.float32)
    lum = base[:, None] * glow[None, :] * noise
    return plant(lum[..., None] * np.array([0.8, 0.9, 1.0], np.float32), SUN_EL, SUN_AZ)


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


def upper_mean(rgb) -> float:
    """The solid-angle mean of the BT.709 luminance over the pixels above the horizon (a pixel's solid angle is
    proportional to the cosine of its row's elevation)."""
    e, _ = grid(*rgb.shape[:2])
    up = e > 0
    weight = np.cos(np.radians(e[up]))
    return float(((np.asarray(rgb, np.float64)[up] @ LUMA).mean(axis=1) * weight).sum() / weight.sum())


def az_error(a, b):
    """|a - b| in degrees of azimuth, wrapped into [0, 180]."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def fixed_sun(record) -> tuple:
    """The brief's sun of the single set: (the prepared sky's sun elevation, its sun azimuth plus 90 degrees)."""
    return record["sun"]["el_deg"], record["sun"]["az_deg"] + 90.0


def clear_variety(record, el, az) -> dict:
    """A varied draw's sky_var.draw_variety of the sky record alone, for the draw sun (el, az), from the first seed
    whose weather is clear (an overcast draw finds no overcast sky among the records)."""
    for seed in range(100):
        try:
            return sky_var.draw_variety(seed, el, az, [record])
        except ValueError:
            continue
    raise AssertionError("no clear draw among 100 seeds")


def base_stage(tmp_path, name, el, az) -> str:
    """An exported stage holding a draw stage's two lights (look.author_lights for its sun at (el, az), the dome
    reading dome.hdr beside it), as the inset stages hold them; its path."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    look.author_lights(stage, el, az, P.posix(tmp_path / "dome.hdr"))
    path = str(tmp_path / f"{name}.usda")
    assert stage.GetRootLayer().Export(path)
    return path


def composed(layer_path, base_path):
    """The stage of an anonymous root layer whose sublayers are, strongest first, the overlay and the base stage, as
    a colour pass's root layer composes them."""
    root = Sdf.Layer.CreateAnonymous(".usda")
    root.subLayerPaths = [P.posix(layer_path), P.posix(base_path)]
    return Usd.Stage.Open(root)


def layer_out(tmp_path, draw="c000_d00"):
    """The single layer's place for draw under tmp_path, as render_list.layer_paths lays the real ones out."""
    return tmp_path / "layers" / "single" / draw / "single.usda"


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """{"isx" (the temporary ISX_OUT), "source" (the synthetic downloaded sky), "record" (prepare's record of it)}:
    the synthetic sky prepared as SKY once for the module."""
    base = tmp_path_factory.mktemp("single")
    source = write_sky(base / f"{SKY}_4k.hdr", source_sky())
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(P, "ISX_OUT", str(base / "isx"))
        record = sky_var.prepare(source, SKY)
    return {"isx": str(base / "isx"), "source": source, "record": record}


@pytest.fixture
def roots(prepared, tmp_path, monkeypatch):
    """prepared, with paths.ISX_OUT moved to its root (where m5_folder finds the prepared sky) and paths.OUT_DIR
    under tmp_path."""
    monkeypatch.setattr(P, "ISX_OUT", prepared["isx"])
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    return prepared


# the brief's tests

def test_variety_is_the_same_for_every_draw(roots, tmp_path):
    record = roots["record"]
    el, az = fixed_sun(record)
    first = L.variety()
    assert first == L.variety()
    json.dumps(first, allow_nan=False)                              # a plain JSON record
    # sky_var.draw_variety's form: the same keys, those of its draw among them
    drawn = clear_variety(record, 61.0, 200.0)
    assert set(first) == set(drawn) and set(first["draw"]) == set(drawn["draw"])
    # the brief's values: the sky, its sun's elevation and azimuth plus 90 degrees, the varied ranges' centre values
    assert first["sky"] == SKY and first["weather"] == "clear" and first["sky_kind"] == "clear"
    assert (first["sky_factor"], first["sun_factor"], first["colour_t"]) == (1.0, 1.0, 0.0)
    assert first["colour"] == [1.0, 1.0, 1.0]
    assert first["draw"] == {"scene_seed": None, "elevation": el, "azimuth": az}
    assert abs(el - SUN_EL) <= 180.0 / H / 2 and abs(az - (SUN_AZ + 90.0)) <= 360.0 / W / 2   # 42.93 and 53.84
    assert first["seed"] is None and first["uniforms"] is None      # nothing is drawn, so no draw can change it
    assert (first["sky_elevation"], first["sky_azimuth"]) == (record["sun"]["el_deg"], record["sun"]["az_deg"])
    assert first["elevation_gap"] == 0.0 and first["within_tolerance"] is True
    assert first["roll"] == QUARTER
    assert first["sky_image"] == record["image"] and first["sky_mean_radiance"] == record["mean_radiance"]
    sun_intensity = look.sun_intensity(el) * look.CALIBRATION["sun"]
    assert first["sun_intensity"] == pytest.approx(sun_intensity, rel=1e-12)
    assert first["sun_colour"] == pytest.approx(list(look.sun_colour(el)), rel=1e-12)
    target = upper_mean(look.dome_texture(el, az, width=1024))     # M3's dome for the fixed sun, at its width
    scale = target / upper_mean(read_hdr(record["image"]["path"]))
    assert first["target_radiance"] == pytest.approx(target, rel=1e-9)
    assert first["radiance_scale"] == pytest.approx(scale, rel=1e-9)
    assert first["dome_intensity"] == pytest.approx(look.CALIBRATION["dome"] * scale, rel=1e-9)
    assert first["horizon_rgb"] == pytest.approx([c * scale for c in record["horizon_rgb"]], rel=1e-9)
    # every draw's layer carries that variety and that light; only the place of the texture differs
    records = [L.write_layer(str(layer_out(tmp_path, draw)), first) for draw in ("c000_d00", "c013_d04")]
    assert records[0]["variety"] == records[1]["variety"] == first
    sky_a, sky_b = (dict(r["authored"][look.SKY_PATH]) for r in records)
    assert sky_a.pop("inputs:texture:file") != sky_b.pop("inputs:texture:file") and sky_a == sky_b
    assert records[0]["authored"][look.SUN_PATH] == records[1]["authored"][look.SUN_PATH]
    assert records[0]["texture"]["sha256"] == records[1]["texture"]["sha256"]


def test_layer_authors_the_fixed_sun_direction(roots, tmp_path):
    record = roots["record"]
    el, az = fixed_sun(record)
    out = layer_out(tmp_path)
    written = L.write_layer(str(out), L.variety())
    sun_intensity = look.sun_intensity(el) * look.CALIBRATION["sun"]
    scale = upper_mean(look.dome_texture(el, az, width=1024)) / upper_mean(read_hdr(record["image"]["path"]))
    # the layer: the sun's rotateXYZ (90 - el, 0, az) as Float3, its intensity and colour, the dome's intensity
    layer = Sdf.Layer.FindOrOpen(str(out))
    sun, sky = layer.GetPrimAtPath(look.SUN_PATH), layer.GetPrimAtPath(look.SKY_PATH)
    rotate = sun.attributes["xformOp:rotateXYZ"]
    assert rotate.typeName == Sdf.ValueTypeNames.Float3
    assert tuple(rotate.default) == tuple(np.float32([90.0 - el, 0.0, az]))
    assert sun.attributes["inputs:intensity"].default == np.float32(sun_intensity)
    assert tuple(sun.attributes["inputs:color"].default) == tuple(np.float32(look.sun_colour(el)))
    assert sky.attributes["inputs:intensity"].default == pytest.approx(look.CALIBRATION["dome"] * scale, rel=1e-6)
    # the record says what the layer authors, the rotateXYZ among it, so that each stage open can prove the sun
    authored = written["authored"]
    assert set(authored) == {look.SUN_PATH, look.SKY_PATH}
    assert set(authored[look.SUN_PATH]) == SUN_ATTRS and set(authored[look.SKY_PATH]) == SKY_ATTRS
    assert authored[look.SUN_PATH]["xformOp:rotateXYZ"] == pytest.approx([90.0 - el, 0.0, az], rel=1e-12)
    assert authored[look.SUN_PATH]["inputs:intensity"] == pytest.approx(sun_intensity, rel=1e-12)
    assert authored[look.SUN_PATH]["inputs:color"] == pytest.approx(list(look.sun_colour(el)), rel=1e-12)
    assert authored[look.SKY_PATH]["inputs:intensity"] == pytest.approx(look.CALIBRATION["dome"] * scale, rel=1e-9)
    # over two draws' stages, whose own suns point elsewhere, the sun points at the fixed direction and keeps the rest
    for name, (draw_el, draw_az) in {"inset_a": (61.2, 200.5), "inset_b": (18.4, -120.0)}.items():
        stage = composed(out, base_stage(tmp_path, name, draw_el, draw_az))
        lit = stage.GetPrimAtPath(look.SUN_PATH)
        assert lit.GetTypeName() == "DistantLight"
        assert tuple(lit.GetAttribute("xformOp:rotateXYZ").Get()) == pytest.approx((90.0 - el, 0.0, az), abs=1e-4)
        to_world = UsdGeom.Xformable(lit).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        towards = np.array(to_world.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0)))      # a DistantLight's +Z, at the sun
        assert np.allclose(towards / np.linalg.norm(towards), look.sun_direction(el, az), atol=1e-6), name
        assert lit.GetAttribute("inputs:intensity").Get() == pytest.approx(sun_intensity, rel=1e-6)
        assert tuple(lit.GetAttribute("inputs:color").Get()) == pytest.approx(look.sun_colour(el), rel=1e-6)
        assert lit.GetAttribute("inputs:angle").Get() == pytest.approx(look.SUN_ANGLE_DEG)
        dome = stage.GetPrimAtPath(look.SKY_PATH)
        assert dome.GetTypeName() == "DomeLight"
        assert dome.GetAttribute("inputs:texture:file").Get().path == written["texture"]["path"]
        assert dome.GetAttribute("inputs:intensity").Get() == pytest.approx(look.CALIBRATION["dome"] * scale,
                                                                            rel=1e-6)
        assert tuple(dome.GetAttribute("xformOp:rotateXYZ").Get()) == (90.0, 0.0, 0.0)
        assert dome.GetAttribute("inputs:texture:format").Get() == "latlong"


def test_texture_rolled_a_quarter_turn(roots, tmp_path):
    record = roots["record"]
    el, az = fixed_sun(record)
    out = layer_out(tmp_path)
    written = L.write_layer(str(out), L.variety())
    texture = out.parent / "single.hdr"                            # beside the layer, as single.hdr
    assert written["texture"]["path"] == P.posix(texture)
    assert written["authored"][look.SKY_PATH]["inputs:texture:file"] == P.posix(texture)
    assert (written["texture"]["roll"], written["texture"]["width"], written["texture"]["height"]) == (3072, 4096,
                                                                                                        2048)
    assert written["texture"]["sha256"] == file_sha256(texture)
    assert written["texture"]["bytes"] == os.path.getsize(texture)
    prepared, rolled = read_hdr(record["image"]["path"]), read_hdr(texture)
    assert np.array_equal(rolled, np.roll(prepared, 3072, axis=1)) and not np.array_equal(rolled, prepared)
    # 3072 = round((A_tex - az) W / 360) mod W = round(-90 x 4096 / 360) mod 4096: rolled so, the downloaded sky has
    # its sun on the fixed azimuth
    sun = sky_var.find_sun(np.roll(read_hdr(roots["source"]), 3072, axis=1))
    assert az_error(sun["az_deg"], az) <= 1e-6 and abs(sun["el_deg"] - el) <= 1e-9


def test_layer_has_no_sublayers(roots, tmp_path):
    out = layer_out(tmp_path)
    L.write_layer(str(out), L.variety())
    data = out.read_bytes()
    assert data.startswith(b"#usda 1.0\n") and b"\r" not in data
    layer = Sdf.Layer.FindOrOpen(str(out))
    assert list(layer.subLayerPaths) == [] and layer.pseudoRoot.ListInfoKeys() == []
    specs = []
    layer.Traverse(Sdf.Path.absoluteRootPath, specs.append)
    prims = {str(p) for p in specs if p.IsPrimPath()}
    assert prims == {"/World", "/World/Lights", look.SUN_PATH, look.SKY_PATH}
    for path in prims:                                             # overs without a type: the stage keeps its lights
        spec = layer.GetPrimAtPath(path)
        assert spec.specifier == Sdf.SpecifierOver and spec.typeName == ""
    assert {str(p) for p in specs if p.IsPropertyPath()} == (
        {f"{look.SUN_PATH}.{name}" for name in SUN_ATTRS} | {f"{look.SKY_PATH}.{name}" for name in SKY_ATTRS})


def test_refuses_an_existing_layer(roots, tmp_path):
    variety = L.variety()
    out = layer_out(tmp_path)
    L.write_layer(str(out), variety)
    before = {name: (out.parent / name).read_bytes() for name in ("single.usda", "single.hdr")}
    with pytest.raises(FileExistsError, match="rename"):
        L.write_layer(str(out), variety)
    with pytest.raises(FileExistsError, match="rename"):           # before the variety is even looked at
        L.write_layer(str(out), {})
    assert {name: (out.parent / name).read_bytes() for name in os.listdir(out.parent)} == before
    # a texture left in a draw's folder stops its layer too, and nothing is written
    other = layer_out(tmp_path, "c001_d02")
    other.parent.mkdir(parents=True)
    (other.parent / "single.hdr").write_bytes(b"left over")
    with pytest.raises(FileExistsError, match=r"single\.hdr exists; rename"):
        L.write_layer(str(other), variety)
    assert os.listdir(other.parent) == ["single.hdr"] and (other.parent / "single.hdr").read_bytes() == b"left over"


# beyond the brief

def test_fixed_values_are_the_varied_centres():
    # design 5.12 (1): sky factor 1, sun factor 1 and no colour shift, the centres of the varied set's ranges (the
    # sky factor is drawn log-uniform, so its centre is the geometric mean of its bounds), and the sun a quarter turn
    # from the sky's own azimuth
    lo, hi = sky_var.SKY_FACTOR
    assert L.SKY_FACTOR == 1.0 and math.sqrt(lo * hi) == pytest.approx(1.0, rel=1e-12)
    assert L.SUN_FACTOR == 1.0 and sum(sky_var.SUN_FACTOR_CLEAR) / 2 == pytest.approx(1.0, rel=1e-12)
    assert L.COLOUR_T == 0.0 and sky_var.COLOUR_SHIFT > 0.0                 # the centre of [-0.05, 0.05]
    assert L.AZIMUTH_OFFSET_DEG == 90.0 and L.SKY == SKY


def test_record_is_in_sky_var_form(roots, tmp_path):
    record = roots["record"]
    out = layer_out(tmp_path)
    written = L.write_layer(str(out), L.variety())
    sky = sky_var.write_layer(str(tmp_path / "layers" / "varied" / "c000_d00" / "sky.usda"),
                              clear_variety(record, 61.0, 200.0))
    assert set(written) == set(sky)
    for key in ("layer", "texture", "versions"):
        assert set(written[key]) == set(sky[key]), key
    assert set(written["authored"]) == set(sky["authored"])
    assert set(written["authored"][look.SKY_PATH]) == set(sky["authored"][look.SKY_PATH])
    assert set(written["authored"][look.SUN_PATH]) == set(sky["authored"][look.SUN_PATH]) | {"xformOp:rotateXYZ"}
    assert written["format"] == L.LAYER_FORMAT != sky["format"]          # a reader tells the two apart
    assert written["variety"] == L.variety()
    assert written["layer"] == {"path": P.posix(out), "sha256": file_sha256(out), "bytes": os.path.getsize(out)}
    assert written["code"] == P.code_hashes(*L.CODE_FILES)
    assert json.loads(m5_paths.record_bytes(written)) == written         # a plain JSON record, as m5_layers writes


def test_write_layer_refuses_what_it_cannot_trust(roots, tmp_path, monkeypatch):
    record = roots["record"]
    variety = L.variety()
    el, az = fixed_sun(record)
    # a variety other than the fixed one (single_light.variety()'s) and a layer that is not an .usda: nothing written
    cases = {"another roll": {**variety, "roll": (variety["roll"] + 1) % W},
             "another sun": {**variety, "draw": {**variety["draw"], "azimuth": az + 1.0}},
             "another factor": {**variety, "sun_factor": 1.1},
             "a varied draw's": clear_variety(record, el, az)}
    for case, other in cases.items():
        with pytest.raises(ValueError, match="fixed"):
            L.write_layer(str(layer_out(tmp_path / "a")), other)
    with pytest.raises(ValueError, match="usda"):
        L.write_layer(str(layer_out(tmp_path / "a"))[:-1] + "c", variety)
    assert not (tmp_path / "a").exists()
    # the column rule holds for the measured dome orientation only
    with monkeypatch.context() as mp:
        mp.setitem(look.CALIBRATION, "dome_flip", True)
        with pytest.raises(ValueError, match="measured dome orientation"):
            L.write_layer(str(layer_out(tmp_path / "b")), variety)
    assert not (tmp_path / "b").exists()
    # a prepared image whose bytes are not the ones its record names: the record of another root names a changed copy
    with open(record["image"]["path"], "rb") as f:
        data = bytearray(f.read())
    data[-10] ^= 0xFF
    folder = tmp_path / "isx2" / "m5" / "assets" / "skies" / SKY
    folder.mkdir(parents=True)
    (folder / "sky.hdr").write_bytes(bytes(data))
    changed = {**record, "image": {**record["image"], "path": P.posix(folder / "sky.hdr")}}
    (folder / "sky.json").write_bytes(m5_paths.record_bytes(changed))
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx2"))
    with pytest.raises(ValueError, match="sha256"):
        L.write_layer(str(layer_out(tmp_path / "c")), L.variety())
    assert not (tmp_path / "c").exists()


def test_variety_needs_the_clear_sky(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    with pytest.raises(FileNotFoundError):                                # no prepared sky of that name
        L.variety()
    flat = np.full((256, 512, 3), 0.6, np.float32)                       # no sun disc: prepared as overcast
    sky_var.prepare(write_sky(tmp_path / "flat_4k.hdr", flat), SKY)
    with pytest.raises(ValueError, match="clear"):                        # a sky without its sun is never rolled
        L.variety()


def test_code_files_are_the_import_closure():
    assert len(L.CODE_FILES) == len(set(L.CODE_FILES))
    assert set(L.CODE_FILES) == import_closure("single_light.py") == {"single_light.py", "sky_var.py", "jsnum.py",
                                                                      "look.py", "m5_paths.py", "paths.py"}


def test_no_usd_or_engine_on_import():
    assert loaded_on_import("single_light", ["pxr", "omni", "isaacsim", "carb"]) == []
