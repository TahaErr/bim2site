"""M5 Task 7: the even-light set (even_light.py), the control set of design 5.7.

The even set renders the frames, stages, people and materials of the varied set under even white light without sun.
Its overlay layer (write_layer) sets the sun's intensity to 0 and points the sky dome at a uniform white Radiance image
(white_hdr, every texel 1.0) at the dome intensity look.CALIBRATION["dome"]. M2's look probe (run 3, check 4) measured
that an up-facing white plate reads k_dome x the texture's value x the dome's intensity, with k_dome 0.9515189220406842
(look.py's comment), so under the layer that plate reads the texture's value, 1.0. The layer holds those three opinions
and nothing else, and no sublayer, so that a root layer can compose it above a draw's other layers and its inset stage.
The post step paints the visible sky EVEN_SKY and exposes the frame at EVEN_SCALE.

The expected values are the brief's (1.0 and 0), M2's measured k_dome and ITU-R BT.2408's 38 %, written as literals;
none is read from even_light.
"""
from __future__ import annotations

import os
import re

import cv2
import numpy as np
import pytest
from pxr import Sdf, Usd, UsdLux

import even_light as E
import hlg_chain
import look
import look_probe_stage
import paths as P
from conftest import import_closure, loaded_on_import

K_DOME = 0.9515189220406842          # M2 look probe run 3, check 4: an up-facing white plate read k_dome x value x I
# plates that nothing blocks, by their facing (unit vectors are made in the test)
FACINGS = {"up": (0, 0, 1), "down": (0, 0, -1), "plus_x": (1, 0, 0), "minus_x": (-1, 0, 0), "plus_y": (0, 1, 0),
           "minus_y": (0, -1, 0), "tilted": (0.48, -0.36, 0.8)}
LIGHT_PRIMS = ("/World", "/World/Lights", "/World/Lights/Sky", "/World/Lights/Sun")


def decode(data: bytes) -> np.ndarray:
    """The float32 RGB image that Radiance bytes hold (cv2 decodes them as BGR)."""
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def hdr_of(image: np.ndarray) -> bytes:
    """The Radiance bytes of a float32 RGB image, as cv2 writes them from BGR."""
    ok, buf = cv2.imencode(".hdr", cv2.cvtColor(np.ascontiguousarray(image, np.float32), cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


def inset_lights(tmp_path) -> str:
    """An exported stage that holds an inset stage's two lights (look.author_lights for a sun at elevation 41.5 and
    azimuth 217, the dome reading dome.hdr beside it), as the draw stages hold them; its path."""
    base = Usd.Stage.CreateInMemory()
    look.author_lights(base, 41.5, 217.0, P.posix(tmp_path / "dome.hdr"))
    path = str(tmp_path / "inset.usda")
    assert base.GetRootLayer().Export(path)
    return path


def layer_specs(path) -> tuple:
    """(the layer at path, its prim specs as (path, specifier, typeName, info keys), sorted, {attribute path: its
    default}); AssertionError for a spec of another kind (a relationship, a variant)."""
    layer = Sdf.Layer.FindOrOpen(str(path))
    prims, opinions = [], {}

    def visit(spec_path):
        spec = layer.GetObjectAtPath(spec_path)
        if isinstance(spec, Sdf.PseudoRootSpec):                            # a PrimSpec too: the layer itself
            return
        if isinstance(spec, Sdf.AttributeSpec):
            opinions[str(spec_path)] = spec.default
        elif isinstance(spec, Sdf.PrimSpec):
            prims.append((str(spec_path), spec.specifier, str(spec.typeName), sorted(spec.ListInfoKeys())))
        else:
            raise AssertionError(f"{spec_path}: a {type(spec).__name__} in the even layer")

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return layer, sorted(prims), opinions


def test_white_hdr_reads_one():
    data = E.white_hdr()
    assert data[:2] == b"#?" and b"\n-Y 512 +X 1024\n" in data            # Radiance, 1024 x 512, row 0 at the top
    image = decode(data)
    assert image.dtype == np.float32 and image.shape == (512, 1024, 3)
    assert np.all(image == 1.0) and E.EVEN_SKY == 1.0                       # every texel 1.0, the painted sky's value
    assert E.white_hdr() == data and E.white_hdr(1024) == data              # the same bytes every time
    small = decode(E.white_hdr(64))
    assert small.shape == (32, 64, 3) and np.all(small == 1.0)
    # under a uniform dome an unblocked white plate reads the same whatever it faces: look_probe_stage.predict (a white
    # Lambertian plate alone under a dome of intensity 1 with this texture, by look.dome_texture's layout) gives 1.0
    for name, facing in FACINGS.items():
        unit = np.asarray(facing, np.float64) / np.linalg.norm(facing)
        assert np.abs(look_probe_stage.predict(image, unit) - 1.0).max() <= 1e-3, name


def test_even_layer_turns_the_sun_off(tmp_path):
    base_path = inset_lights(tmp_path)
    white = tmp_path / "white.hdr"
    white.write_bytes(E.white_hdr())
    out = tmp_path / "layers" / "even" / "c000_d06" / "even.usda"          # its folders do not exist yet
    record = E.write_layer(str(out), str(white))
    # the overlay: no sublayer, no layer metadata, overs without a type, and exactly three opinions
    layer, prims, opinions = layer_specs(out)
    assert list(layer.subLayerPaths) == [] and layer.pseudoRoot.ListInfoKeys() == []
    assert prims == [(path, Sdf.SpecifierOver, "", ["specifier"]) for path in LIGHT_PRIMS]
    assert sorted(opinions) == ["/World/Lights/Sky.inputs:intensity", "/World/Lights/Sky.inputs:texture:file",
                                "/World/Lights/Sun.inputs:intensity"]
    assert opinions["/World/Lights/Sun.inputs:intensity"] == 0.0
    assert opinions["/World/Lights/Sky.inputs:texture:file"] == Sdf.AssetPath(P.posix(white))
    assert opinions["/World/Lights/Sky.inputs:intensity"] == np.float32(1 / K_DOME)
    # composed above the inset stage (strongest first, as a colour pass's root layer composes it): the sun is off, the
    # dome reads the white file at 1 / k_dome, so an up-facing white plate reads k_dome x 1.0 x 1 / k_dome = 1.0
    root = Sdf.Layer.CreateAnonymous(".usda")
    root.subLayerPaths = [P.posix(out), P.posix(base_path)]
    stage = Usd.Stage.Open(root)
    sun, sky = stage.GetPrimAtPath(look.SUN_PATH), stage.GetPrimAtPath(look.SKY_PATH)
    assert sun.GetTypeName() == "DistantLight" and sky.GetTypeName() == "DomeLight"
    assert UsdLux.DistantLight(sun).GetIntensityAttr().Get() == 0.0
    dome = UsdLux.DomeLight(sky)
    assert dome.GetTextureFileAttr().Get().path == P.posix(white)
    assert abs(K_DOME * 1.0 * dome.GetIntensityAttr().Get() - 1.0) <= 1e-6
    # every other attribute of the two lights stays as the inset stage has it (colour, angle, rotation, format, ...)
    inset = Usd.Stage.Open(base_path)
    changed = {(look.SUN_PATH, "inputs:intensity"), (look.SKY_PATH, "inputs:intensity"),
               (look.SKY_PATH, "inputs:texture:file")}
    for path in (look.SUN_PATH, look.SKY_PATH):
        for attr in inset.GetPrimAtPath(path).GetAttributes():
            if (path, attr.GetName()) not in changed:
                assert stage.GetPrimAtPath(path).GetAttribute(attr.GetName()).Get() == attr.Get(), (path, attr)
    # the record names the layer and the white file with their sha256, the values and the code
    data = out.read_bytes()
    assert b"\r" not in data and data.startswith(b"#usda 1.0\n")
    assert record["layer"] == P.posix(out) and record["sha256"] == P.sha256(data)
    assert record["white_file"] == P.posix(white) and record["white_sha256"] == P.sha256(white.read_bytes())
    assert record["sun_intensity"] == 0.0 and abs(record["dome_intensity"] * K_DOME - 1.0) <= 1e-15
    assert record["even_scale"] == 1.0 and record["even_sky"] == 1.0
    assert record["calibration"] == look.calibration_record() and record["code"] == P.code_hashes(*E.CODE_FILES)
    assert P.json_bytes(record)                                             # plain JSON


# Beyond the brief


def test_even_layer_as_crate(tmp_path):
    # the layer's extension picks its format: .usdc gives crate with the same three opinions
    white = tmp_path / "white.hdr"
    white.write_bytes(E.white_hdr(16))
    out = tmp_path / "even.usdc"
    record = E.write_layer(str(out), str(white))
    assert out.read_bytes()[:8] == b"PXR-USDC" and record["sha256"] == P.sha256(out.read_bytes())
    _, prims, opinions = layer_specs(out)
    assert [p[0] for p in prims] == list(LIGHT_PRIMS) and len(opinions) == 3


def test_even_scale_puts_grey_at_the_key():
    # an unblocked surface of albedo 0.18 reads 0.18 x EVEN_SKY under the even dome; at EVEN_SCALE the HLG chain puts
    # it where it puts the meter's key, at 38 % of the signal (ITU-R BT.2408: sqrt(3 x 0.0477) = 0.378286)
    assert E.EVEN_SCALE == 1.0
    grey = hlg_chain.signal(np.full((1, 3), 0.18 * E.EVEN_SKY), E.EVEN_SCALE)
    assert np.abs(grey - 0.378286).max() <= 1e-6


@pytest.mark.parametrize("width", [0, 1, 3, -2, 1023, 2.0, True, "1024", None])
def test_white_hdr_refuses_bad_widths(width):
    with pytest.raises(ValueError, match="width"):
        E.white_hdr(width)


def _not_white(tmp_path) -> dict:
    """{case: a .hdr (or other) file that is not the uniform white dome} written into tmp_path/white_cases."""
    folder = tmp_path / "white_cases"
    folder.mkdir()
    one_texel = np.ones((8, 16, 3), np.float32)
    one_texel[3, 5, 1] = 0.5
    ok, png = cv2.imencode(".png", np.full((8, 16, 3), 255, np.uint8))
    assert ok
    cases = {"two colours": hdr_of(look_probe_stage.two_colour(16)), "one texel off": hdr_of(one_texel),
             "brighter": hdr_of(np.full((8, 16, 3), 2.0, np.float32)),
             "square": hdr_of(np.ones((8, 8, 3), np.float32)), "a PNG named .hdr": png.tobytes(),
             "not an image": b"#?RADIANCE\nnothing here\n"}
    made = {}
    for i, (case, data) in enumerate(cases.items()):
        made[case] = folder / f"case{i}.hdr"
        made[case].write_bytes(data)
    made["another extension"] = folder / "white.exr"
    made["another extension"].write_bytes(E.white_hdr(16))
    return made


def test_write_layer_refuses_a_dome_that_is_not_white(tmp_path):
    for case, path in _not_white(tmp_path).items():
        out = tmp_path / "layers" / f"{case}.usda"
        with pytest.raises(ValueError, match=re.escape(P.posix(path))):
            E.write_layer(str(out), str(path))
        assert not out.exists() and not (tmp_path / "layers").exists(), case     # nothing written
    with pytest.raises(FileNotFoundError):
        E.write_layer(str(tmp_path / "even.usda"), str(tmp_path / "missing.hdr"))
    assert not (tmp_path / "even.usda").exists()


def test_write_layer_never_overwrites(tmp_path):
    white = tmp_path / "white.hdr"
    white.write_bytes(E.white_hdr(16))
    out = tmp_path / "even.usda"
    E.write_layer(str(out), str(white))
    before = out.read_bytes()
    with pytest.raises(FileExistsError, match=re.escape(P.rename_text(P.posix(out)))):
        E.write_layer(str(out), str(white))
    assert out.read_bytes() == before


def test_write_layer_refuses_other_places_and_formats(tmp_path):
    white = tmp_path / "white.hdr"
    white.write_bytes(E.white_hdr(16))
    with pytest.raises(ValueError, match="even.json"):                   # not a USD layer's extension
        E.write_layer(str(tmp_path / "even.json"), str(white))
    outside = os.path.join(P.PROJECT, "scripts", "isaac", "no_such_folder", "even.usda")
    with pytest.raises(PermissionError):                                  # scripts/isaac is no place to write
        E.write_layer(outside, str(white))
    assert not os.path.exists(os.path.dirname(outside))
    assert sorted(os.listdir(tmp_path)) == ["white.hdr"]


def test_code_files_are_the_import_closure():
    assert len(E.CODE_FILES) == len(set(E.CODE_FILES))
    assert set(E.CODE_FILES) == import_closure("even_light.py") == {"even_light.py", "look.py", "jsnum.py", "paths.py"}


def test_import_needs_no_usd():
    # post_m5 imports the module for EVEN_SCALE and EVEN_SKY: importing it loads no pxr (write_layer imports it)
    assert loaded_on_import("even_light", ("pxr", "scene_usd", "isaacsim", "omni")) == []
