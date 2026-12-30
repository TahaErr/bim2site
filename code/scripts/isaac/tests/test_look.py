"""M2 Task 11: the look formulas (look.py): colour transfer, sun, sky, dome, fog, tone curve, plywood draw, materials
and lights.

The expected values come from the browser's code (scripts/cmp728/sim3d/web/app.js and materials.js and the vendored
three.js 0.170.0, all frozen) and from recon/look.md, which computed them. test_tone_map_matches_three reads the
vendored build three.module.js directly, as the plan's test does (paths.check_allowed refuses scripts/cmp728); the
other tests of this file read nothing there.
"""
import ast
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

import look
import parts
import paths as P
from conftest import ISAAC_DIR

THREE_MODULE = os.path.join(P.PROJECT, "scripts", "cmp728", "sim3d", "vendor", "node_modules", "three", "build",
                            "three.module.js")
# materials.js's metalness: the steel material 0.08 and the rebar material 0.12, every other material 0, as Task 10's
# textures.json records them (pinned here; no test reads D:/isaac/out)
METALNESS = {"steel": 0.08, "rebar": 0.12}
WHITE = (1.0, 1.0, 1.0)
# the texture set of each thing that MATERIALS covers (app.js materialFor, makeGround and buildParts)
MATERIAL_SETS = {"column": "concrete", "wall": "concrete", "beam": "beam", "slab": "slab", "stair": "beam",
                 "other": "beam", "ground": "soil", "film": "film", "raw": "raw", "kicker": "concrete",
                 "soldier": "timber", **{f"clamp_{k}": "steel" for k in range(5)}, "tie": "rebar", "bar": "rebar",
                 **{f"outer_{k}": "steel" for k in range(4)}, "inner": "steel", "base": "steel", "head": "steel"}
# recon/look.md's linear values of the browser's colours (sections 3 and 8), given there to 4 decimals; the check allows
# one unit of the last decimal
LINEAR = {0xf1efe9: (0.8796, 0.8632, 0.8149), 0x9a8b76: (0.3231, 0.2582, 0.1812),
          0x37383c: (0.0382, 0.0396, 0.0452), 0x7a3324: (0.1946, 0.0331, 0.0176),
          0x9c9fa3: (0.3325, 0.3467, 0.3663), 0xd1a91f: (0.6376, 0.3968, 0.0137),
          0x2b4f99: (0.0242, 0.0782, 0.3186), 0x1f4d9e: (0.0137, 0.0742, 0.3419),
          0xb3241c: (0.4508, 0.0176, 0.0116), 0x9ea3a8: (0.3419, 0.3663, 0.3916),
          0xdbb21f: (0.7084, 0.4452, 0.0137), 0xc4c8cc: (0.5520, 0.5776, 0.6038),
          0x8a8f94: (0.2542, 0.2747, 0.2961)}


def rotate_xyz(angles_deg) -> np.ndarray:
    """The 3 x 3 matrix, for column vectors, of USD's xformOp:rotateXYZ by the angles (degrees) about x, y and z: the
    x rotation first, then y, then z (Rz Ry Rx). test_author_lights checks this convention against usd-core."""
    x, y, z = np.radians(angles_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


def test_sun():
    assert np.allclose(look.sun_direction(30, 0), (0, -0.8660254, 0.5))
    assert np.allclose(look.sun_direction(30, 90), (0.8660254, 0, 0.5))
    for el, az in ((30, 0), (30, 90), (12.5, 217), (60, 300)):     # Rz(az) Rx(90 - el) turns +Z onto the sun
        assert np.allclose(rotate_xyz(look.sun_rotate_xyz(el, az)) @ (0, 0, 1), look.sun_direction(el, az))
    table = {0: ((1, 0.82, 0.62), 1.2), 5: (None, 1.4684), 10: ((1, 0.88, 0.7467), 1.7348),
             15: ((1, 0.94, 0.8733), 1.9972), 20: ((1, 1, 1), 2.2534), 30: (None, 2.74), 45: (None, 3.3779),
             46: (None, 3.4)}
    # each colour and intensity equals the table to 4 decimals
    for el, (colour, intensity) in table.items():
        if colour is not None:
            assert tuple(round(c, 4) for c in look.sun_colour(el)) == colour, el
        assert round(look.sun_intensity(el), 4) == intensity, el
    assert look.SUN_ANGLE_DEG == 0.53


def test_tone_map_matches_three():
    with open(THREE_MODULE, encoding="utf-8") as f:
        src = f.read()                                     # the frozen library, read directly by the test
    for c in ("0.59719", "0.35458", "0.04823", "0.0245786", "0.000090537", "0.983729", "0.4329510", "0.238081",
              "1.60475", "-0.53108", "-0.07367", "toneMappingExposure / 0.6", "0.41666", "0.0031308"):
        assert c in src
    assert look.tone_map(np.ones((1, 1, 3)), 0.6).tolist() == [[[206, 206, 206]]]
    assert look.tone_map(np.zeros((1, 1, 3)), 0.9).tolist() == [[[0, 0, 0]]]
    # beyond the plan's checks: look's matrices are three's, whose mat3 lists the columns of each matrix, so that a
    # swap inside a row (which a grey colour cannot show) fails here
    start = src.index("vec3 ACESFilmicToneMapping( vec3 color ) {")
    body = src[start:src.index("return saturate( color );", start)]
    matrices = {}
    for name, end in (("ACESInputMat", "ACESOutputMat"), ("ACESOutputMat", "color *= toneMappingExposure")):
        text = body[body.index(f"{name} = mat3("):body.index(end, body.index(f"{name} = mat3("))]
        matrices[name] = np.array([[float(v) for v in vec.split(",")] for vec in re.findall(r"vec3\(([^)]*)\)", text)])
    assert np.array_equal(matrices["ACESInputMat"].T, look.ACES_INPUT)
    assert np.array_equal(matrices["ACESOutputMat"].T, look.ACES_OUTPUT)


def test_fog():
    assert round(look.fog_factor(20.0), 4) == 0.0049 and round(look.fog_factor(100.0), 4) == 0.1153
    assert np.allclose(look.fog_colour(30), (0.617, 0.677, 0.734), atol=1e-3)


def test_plywood_draw():
    assert look.plywood_film(20261129, 0) is False and look.plywood_film(20261129, 1) is True
    assert look.plywood_film(20261129, 17) is True


def test_dome_columns(monkeypatch):
    # with a sun at (30, 90) the brightest column of the horizon row lies at page azimuth 90 under the column rule;
    # dome_flip reverses the columns; a row above the horizon carries sky x 0.6 / pi plus 0.22 x sky_radiance of its
    # direction, a row below it ground x 0.6 / pi plus the same; all values finite and >= 0
    monkeypatch.setitem(look.CALIBRATION, "dome_flip", False)
    width = 1024
    dome = look.dome_texture(30, 90)
    assert dome.dtype == np.float32 and dome.shape == (width // 2, width, 3)
    assert np.isfinite(dome).all() and (dome >= 0).all()
    azimuth = 180 - 360 * (np.arange(width) + 0.5) / width            # the column rule
    for row in (width // 4 - 1, width // 4):                         # the rows next to the horizon, above and below
        assert abs(azimuth[dome[row].sum(axis=1).argmax()] - 90) < 360 / width, row
    sun = look.sun_direction(30, 90)
    for row, colour in ((100, 0xf1efe9), (400, 0x9a8b76)):           # above the horizon sky, below it ground
        elevation = 90 - 180 * (row + 0.5) / (width // 2)
        directions = look.sun_direction(np.full(width, elevation), azimuth)
        expected = np.array(look.hex_linear(colour)) * 0.6 / np.pi + 0.22 * look.sky_radiance(directions, sun)
        assert np.allclose(dome[row], expected, rtol=1e-6, atol=0), row
    monkeypatch.setitem(look.CALIBRATION, "dome_flip", True)
    assert np.array_equal(look.dome_texture(30, 90), dome[:, ::-1])


def test_sky_radiance_shape():
    # finite and positive; brighter towards the sun than opposite it; symmetric about the sun's vertical plane; six
    # values pinned to today's port, which run 4 checked against the browser's interior sky
    elevations = np.linspace(-20, 90, 23)[:, None]
    offsets = np.linspace(0, 180, 19)[None, :]
    for el, az in ((30, 120), (5, 250), (60, 10)):
        sun = look.sun_direction(el, az)
        left = look.sky_radiance(look.sun_direction(elevations, az - offsets), sun)
        right = look.sky_radiance(look.sun_direction(elevations, az + offsets), sun)
        assert left.shape == (23, 19, 3)
        assert np.isfinite(left).all() and (left > 0).all()
        assert np.allclose(left, right, rtol=1e-7, atol=0)       # mirror images about the sun's vertical plane
        for e in (0, 15, 45, 80):
            toward = look.sky_radiance(look.sun_direction(e, az), sun)
            opposite = look.sky_radiance(look.sun_direction(e, az + 180), sun)
            assert (toward > opposite).all(), (el, az, e)
    pins = [((30, 120), (45, 120), (1.3529510779277025, 1.8759237728912397, 2.4495529988236346)),
            ((30, 120), (10, 300), (0.6958945735312375, 1.0647811732320578, 1.3786349247295706)),
            ((30, 120), (90, 0), (0.38006860167292944, 0.6369754049371196, 1.0043530743605336)),
            ((30, 120), (-30, 120), (1.805610090181824, 1.938230175171464, 1.9918760070751564)),
            ((5, 250), (0, 250), (5.56897927260318, 3.008456152391454, 2.0380590822362303)),
            ((60, 10), (20, 190), (0.7226797442815619, 1.183195891473822, 1.7221943206518615))]
    for sun, view, expected in pins:                  # (sun el, az), (view el, az), linear rgb
        got = look.sky_radiance(look.sun_direction(*view), look.sun_direction(*sun))
        assert np.allclose(got, expected, rtol=1e-9, atol=0), (sun, view)


def spec_paths(layer) -> list:
    """The paths of the prim specs of a USD layer, sorted."""
    found = []
    layer.Traverse(Sdf.Path.absoluteRootPath, lambda path: found.append(str(path)) if path.IsPrimPath() else None)
    return sorted(found)


def world_stage() -> Usd.Stage:
    """An in-memory stage with the /World Xform that the draw and probe stages have."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    return stage


def test_author_lights(monkeypatch):
    # usd-core: both lights carry usdluxVersion 2505 and normalize; the sun's rotation, intensity, colour and angle;
    # the dome's type, file, format, rotation and intensity follow CALIBRATION
    stage = world_stage()
    look.author_lights(stage, 12.5, 217, "dome.hdr")
    sun, sky = stage.GetPrimAtPath(look.SUN_PATH), stage.GetPrimAtPath(look.SKY_PATH)
    assert (look.LIGHTS_PATH, look.SUN_PATH, look.SKY_PATH) == ("/World/Lights", "/World/Lights/Sun",
                                                                "/World/Lights/Sky")
    assert stage.GetPrimAtPath(look.LIGHTS_PATH).GetTypeName() == "Xform"
    assert (sun.GetTypeName(), sky.GetTypeName()) == ("DistantLight", look.CALIBRATION["dome_type"])
    for prim in (sun, sky):
        version = prim.GetAttribute("omni:rtx:usdluxVersion")
        assert version.IsCustom() and version.GetTypeName() == Sdf.ValueTypeNames.Int and version.Get() == 2505
        assert prim.GetAttribute("inputs:normalize").Get() is True
        assert prim.HasAPI(UsdLux.ShadowAPI) and prim.GetAttribute("inputs:shadow:enable").Get() is True
        assert UsdGeom.Xformable(prim).GetXformOpOrderAttr().Get() == ["xformOp:rotateXYZ"]
    assert sun.GetAttribute("xformOp:rotateXYZ").Get() == Gf.Vec3f(look.sun_rotate_xyz(12.5, 217))
    to_sun = UsdGeom.Xformable(sun).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).TransformDir(Gf.Vec3d(0, 0, 1))
    assert np.allclose(to_sun, look.sun_direction(12.5, 217), atol=1e-6)        # the light's +Z points at the sun
    assert np.allclose(rotate_xyz(look.sun_rotate_xyz(12.5, 217)) @ (0, 0, 1), to_sun, atol=1e-6)   # USD's order
    assert sun.GetAttribute("inputs:intensity").Get() == pytest.approx(
        look.sun_intensity(12.5) * look.CALIBRATION["sun"], rel=1e-6)
    assert np.allclose(sun.GetAttribute("inputs:color").Get(), look.sun_colour(12.5))
    assert np.allclose(look.sun_colour(12.5), (1, 0.91, 0.81))                  # a warm sun, so the colour shows
    assert sun.GetAttribute("inputs:angle").Get() == pytest.approx(0.53)
    assert sky.GetAttribute("inputs:texture:file").Get() == Sdf.AssetPath("dome.hdr")
    assert sky.GetAttribute("inputs:texture:format").Get() == "latlong"
    assert sky.GetAttribute("xformOp:rotateXYZ").Get() == Gf.Vec3f(look.CALIBRATION["dome_rotate_xyz"])
    assert sky.GetAttribute("inputs:intensity").Get() == pytest.approx(look.CALIBRATION["dome"], rel=1e-6)
    # other calibrations: a DomeLight_1 with its pole along Z, and other rotations and intensities
    for name, value in (("dome_type", "DomeLight_1"), ("dome_rotate_xyz", (0.0, 90.0, 180.0)), ("dome", 2.5),
                        ("sun", 0.25)):
        monkeypatch.setitem(look.CALIBRATION, name, value)
    stage = world_stage()
    look.author_lights(stage, 30, 90, "D:/isaac/out/m2/dome.hdr")
    sun, sky = stage.GetPrimAtPath(look.SUN_PATH), stage.GetPrimAtPath(look.SKY_PATH)
    assert sky.GetTypeName() == "DomeLight_1" and sky.GetAttribute("poleAxis").Get() == "Z"
    assert sky.GetAttribute("inputs:texture:file").Get() == Sdf.AssetPath("D:/isaac/out/m2/dome.hdr")
    assert sky.GetAttribute("xformOp:rotateXYZ").Get() == Gf.Vec3f(0, 90, 180)
    assert sky.GetAttribute("inputs:intensity").Get() == 2.5
    assert sun.GetAttribute("inputs:intensity").Get() == pytest.approx(2.74 * 0.25, rel=1e-6)
    assert sun.GetAttribute("xformOp:rotateXYZ").Get() == Gf.Vec3f(60, 0, 90)


# Beyond the brief's list: the lights' options and the stage they write, the colour transfer, the constants, the
# materials and the import of pxr.

def test_author_lights_options_and_layers():
    # sun=False leaves the sun out and dome=False the dome; everything goes into the given stage's root layer (its
    # edit target), nothing into its session layer, and the in-memory stage stays anonymous (no Save, no Export)
    for sun, dome, lights in ((True, True, [look.SKY_PATH, look.SUN_PATH]), (True, False, [look.SUN_PATH]),
                              (False, True, [look.SKY_PATH]), (False, False, [])):
        stage = world_stage()
        look.author_lights(stage, 30, 90, "dome.hdr", sun=sun, dome=dome)
        assert sorted(str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)) == lights
        assert spec_paths(stage.GetRootLayer()) == ["/World", look.LIGHTS_PATH, *lights]
        assert spec_paths(stage.GetSessionLayer()) == [] and stage.GetRootLayer().anonymous


@pytest.mark.parametrize("first", [{"sun": True, "dome": True}, {"sun": True, "dome": False},
                                   {"sun": False, "dome": True}])
def test_author_lights_refuses_a_second_call(first):
    # one call per stage: when the sun or the dome exists already, author_lights refuses before it writes anything,
    # naming the path, whatever lights the second call asks for (M2 Task 12; a second call used to rewrite the sun's
    # intensity and then raise at AddRotateXYZOp)
    stage = world_stage()
    look.author_lights(stage, 30, 90, "dome.hdr", **first)
    before = (stage.GetRootLayer().ExportToString(), stage.GetSessionLayer().ExportToString())
    existing = look.SUN_PATH if first["sun"] else look.SKY_PATH
    for second in ({"sun": True, "dome": True}, {"sun": False, "dome": True}, {"sun": True, "dome": False}):
        with pytest.raises(ValueError, match=existing):
            look.author_lights(stage, 45, 120, "other.hdr", **second)
        assert (stage.GetRootLayer().ExportToString(), stage.GetSessionLayer().ExportToString()) == before
    empty = world_stage()                               # a stage with /World/Lights but no light is accepted
    UsdGeom.Xform.Define(empty, look.LIGHTS_PATH)
    look.author_lights(empty, 30, 90, "dome.hdr")
    assert empty.GetPrimAtPath(look.SUN_PATH).IsValid() and empty.GetPrimAtPath(look.SKY_PATH).IsValid()


def test_colour_transfer():
    # three's transfers: linear to sRGB 12.92 c at or below 0.0031308, else 1.055 c ** 0.41666 - 0.055; sRGB to
    # linear c x 0.0773993808 below 0.04045, else (c x 0.9478672986 + 0.0521327014) ** 2.4; numbers and arrays
    assert look.linear_to_srgb(0.0031308) == 12.92 * 0.0031308
    assert look.linear_to_srgb(0.0031309) == pytest.approx(1.055 * 0.0031309 ** 0.41666 - 0.055, rel=1e-12)
    assert look.linear_to_srgb(0.5) == pytest.approx(1.055 * 0.5 ** 0.41666 - 0.055, rel=1e-12)
    assert look.srgb_to_linear(0.04) == 0.04 * 0.0773993808
    assert look.srgb_to_linear(0.04045) == pytest.approx((0.04045 * 0.9478672986 + 0.0521327014) ** 2.4, rel=1e-12)
    assert look.srgb_to_linear(0.5) == pytest.approx((0.5 * 0.9478672986 + 0.0521327014) ** 2.4, rel=1e-12)
    values = np.array([[0.0, 0.002, 0.04], [0.2, 0.7, 1.0]])
    assert look.linear_to_srgb(values).shape == (2, 3) and look.srgb_to_linear(values).shape == (2, 3)
    assert np.allclose(look.srgb_to_linear(look.linear_to_srgb(values)), values, rtol=1e-4, atol=1e-7)
    # hex colours as three's Color(hex) holds them, against the recon's values to their 4 decimals
    for rgb_hex, linear in LINEAR.items():
        got = look.hex_linear(rgb_hex)
        assert isinstance(got, tuple) and np.allclose(got, linear, rtol=0, atol=1e-4), hex(rgb_hex)


def test_constants():
    assert look.HEMI == (0xf1efe9, 0x9a8b76, 0.6) and look.ENV_INTENSITY == 0.22
    assert look.SKY == {"turbidity": 5.5, "rayleigh": 1.4, "mie_coefficient": 0.004, "mie_directional_g": 0.82}
    assert look.CLAMP_COLORS == (0x37383c, 0x7a3324, 0x9c9fa3, 0xd1a91f, 0x2b4f99)
    assert look.PROP_COLORS == (0x1f4d9e, 0xb3241c, 0x9ea3a8, 0xdbb21f)
    assert (look.PROP_INNER, look.PROP_PLATE) == (0xc4c8cc, 0x8a8f94)
    # parts.py draws the colour indices into these palettes
    assert (len(look.CLAMP_COLORS), len(look.PROP_COLORS)) == (parts.CLAMP_COLOUR_COUNT, parts.PROP_COLOUR_COUNT)
    # the keys of the calibration, whose values Task 12's probe sets
    assert list(look.CALIBRATION) == ["sun", "dome", "dome_type", "dome_rotate_xyz", "dome_flip", "ground"]
    assert look.CALIBRATION["dome_type"] in ("DomeLight", "DomeLight_1")


def test_materials():
    # each thing's texture set; metalness 0.08 for steel, 0.12 for rebar and 0 for the rest; the colour multiplier is
    # the linear palette colour of a clamp or prop part and white for everything else
    colours = {**{f"clamp_{k}": c for k, c in enumerate(look.CLAMP_COLORS)},
               **{f"outer_{k}": c for k, c in enumerate(look.PROP_COLORS)},
               "inner": look.PROP_INNER, "base": look.PROP_PLATE, "head": look.PROP_PLATE}
    assert list(look.MATERIALS) == list(MATERIAL_SETS)
    for key, material in look.MATERIALS.items():
        assert material.set == MATERIAL_SETS[key], key
        assert material.metalness == METALNESS.get(material.set, 0), key
        assert material.colour == (look.hex_linear(colours[key]) if key in colours else WHITE), key
    # M2 Task 13: the white material of a texture set, as the base scene gives each set one
    for name in set(MATERIAL_SETS.values()):
        assert look.material(name) == look.Material(name, METALNESS.get(name, 0), WHITE), name
    assert look.material("steel", look.PROP_PLATE) == look.MATERIALS["head"]


def test_ground_primvars():
    # M2 Task 13: the one mapping from a ground setting (CALIBRATION["ground"], Task 12's check 5) to the bool primvar
    # that it sets true on the ground, shared by scene_usd.py and look_probe_stage.py; none for the ground as it is
    assert look.GROUND_PRIMVARS == {"as_is": None, "invisibleToSecondaryRays": "invisibleToSecondaryRays",
                                    "doNotCastShadows": "doNotCastShadows"}
    assert look.CALIBRATION["ground"] in look.GROUND_PRIMVARS


def test_calibration_record():
    # M2 Task 13: CALIBRATION as the manifests record it, its tuples as lists, so that a record read back from JSON
    # equals it; a new dict each time
    record = look.calibration_record()
    assert record == {**look.CALIBRATION, "dome_rotate_xyz": list(look.CALIBRATION["dome_rotate_xyz"])}
    assert list(record) == list(look.CALIBRATION) and record["dome_rotate_xyz"] == [90.0, 0.0, 0.0]
    assert json.loads(json.dumps(record)) == record
    record["sun"] = 0.0
    assert look.CALIBRATION["sun"] != 0.0 and look.calibration_record()["sun"] == look.CALIBRATION["sun"]


def module_level_imports(tree) -> set:
    """The first names of the modules that tree imports outside every function (module and class bodies, and the if
    and try blocks in them, included)."""
    found, todo = set(), list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
        todo.extend(ast.iter_child_nodes(node))
    return found


def imports_pxr(node) -> bool:
    """True when node, or a node inside it, imports pxr or one of its modules."""
    return any(isinstance(inner, ast.Import) and any(alias.name.split(".")[0] == "pxr" for alias in inner.names)
               or isinstance(inner, ast.ImportFrom) and (inner.module or "").split(".")[0] == "pxr"
               for inner in ast.walk(node))


def test_pxr_only_inside_author_lights():
    # look.py imports pxr only inside author_lights, so that encode can import look without USD: no module-level
    # import of pxr, the functions that import it are author_lights alone, and importing look in a fresh interpreter
    # loads no pxr
    tree = ast.parse(P.read_bytes(os.path.join(ISAAC_DIR, "look.py")))
    assert "pxr" not in module_level_imports(tree)
    functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    assert [node.name for node in functions if imports_pxr(node)] == ["author_lights"]
    code = "import sys; sys.path.insert(0, sys.argv[1]); import look; print('pxr' in sys.modules)"
    done = subprocess.run([sys.executable, "-B", "-c", code, ISAAC_DIR], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout == "False\n", done.stderr
