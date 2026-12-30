"""M2 Task 12: the look probe (probe_look, Isaac environment) and its stages (look_probe_stage, project environment), in
the project environment without Isaac.

The import test pins that importing probe_look loads no Isaac, USD, look or label module (they load inside the
functions that use them, after start()), and that CODE_FILES of both modules are their import closures. Beyond it, the
stage tests write the probe's stages from synthetic texture inputs into pytest's temp folder and read them back with
usd-core: the plates, their normals and labels, the views (the camera within 30 degrees of the normal of every plate
whose colour a check compares with a number), the lights, the dome textures and their predictions, the maps and the
ground settings. The probe's tests run its Isaac-free parts on synthetic arrays: the dome candidates, the plate
readings, the grain, the label comparison, the image positions of the test map's mark, the ramp's halves and the
shadow's far corner, and each check's rule.
"""
import json
import math
import os
import subprocess
import sys
import time
import types

import cv2
import numpy as np
import pytest

import camera as C
import isaac_app as A
import look
import look_probe_stage as LS
import paths as P
import probe_look as PL
import render_frames as RF
from conftest import ISAAC_DIR, import_closure, raise_

FORBIDDEN = ("carb", "draw_usd", "encode", "inset", "isaacsim", "labels", "look", "meshes", "omni", "parts", "pxr",
             "scene_usd", "states")


# the imports

def test_importing_probe_look_loads_no_isaac_usd_look_or_label_module():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import probe_look; print(sorted(name for name in "
            f"{FORBIDDEN!r} if name in sys.modules))")
    done = subprocess.run([sys.executable, "-B", "-c", code, ISAAC_DIR], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout == "[]\n", done.stderr


def test_code_files_cover_the_imports():
    import probe_look as PL
    for module, start in ((PL, "probe_look.py"), (LS, "look_probe_stage.py")):
        assert len(module.CODE_FILES) == len(set(module.CODE_FILES)) and set(module.CODE_FILES) == import_closure(start)


# the stages, written once from synthetic texture inputs

def write_textures(folder) -> str:
    """A synthetic Task 10 bake in folder: concrete_map.png and soil_map.png (8 x 8 sRGB, alpha 255) and a
    textures.json naming them with their sha256, tiles 2.4 and 6 m, colour space "sRGB"."""
    folder = str(folder).replace("\\", "/")
    os.makedirs(folder)
    sets = []
    for name, value, tile in (("concrete", 140, 2.4), ("soil", 90, 6.0)):
        rgba = np.full((8, 8, 4), 255, np.uint8)
        rgba[..., :3] = (value, value - 2, value - 9)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        with open(f"{folder}/{name}_map.png", "xb") as f:
            f.write(buf.tobytes())
        sets.append({"set": name, "seed": 1, "n": 8, "tile_m": tile,
                     "maps": {"map": {"png": f"{name}_map.png", "sha256_png": P.sha256(buf.tobytes()),
                                      "colour_space": "sRGB"}}})
    with open(f"{folder}/textures.json", "x", encoding="utf-8") as f:
        json.dump({"sets": sets}, f)
    return folder


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """(the manifest, the stage folder, the textures folder) of write_stages from synthetic textures."""
    root = tmp_path_factory.mktemp("look_stage")
    textures = write_textures(root / "textures")
    out = str(root / "look_stage").replace("\\", "/")
    return LS.write_stages(out, textures), out, textures


def usd_stage(path):
    from pxr import Usd
    stage = Usd.Stage.Open(path)
    assert stage is not None, path
    return stage


def test_the_folder_holds_the_stages_textures_and_manifest(written):
    manifest, out, _ = written
    names = sorted(os.listdir(out))
    assert names == sorted(["look.usda", "dome.usda", "ground_as_is.usda", "ground_invisible.usda",
                            "ground_noshadow.usda", "two_colour.hdr", "code.hdr", "code_reversed.hdr", "sky.hdr",
                            "test_map.png", "ramp_normal.png", "manifest.json"])
    for entry in list(manifest["stages"].values()) + list(manifest["textures"].values()):
        path = entry.get("usd", entry.get("path"))
        with open(path, "rb") as f:
            assert P.sha256(f.read()) == entry["sha256"], path
    with open(f"{out}/manifest.json", encoding="utf-8") as f:
        assert json.load(f) == json.loads(json.dumps(manifest))
    assert manifest["code_hashes"] == P.code_hashes(*LS.CODE_FILES)
    assert set(manifest["versions"]) == {"python", "numpy", "cv2", "usd"}
    assert manifest["ground_stages"] == {"as_is": "ground_as_is", "invisibleToSecondaryRays": "ground_invisible",
                                         "doNotCastShadows": "ground_noshadow"}


def test_refuses_an_existing_folder(tmp_path):
    out = tmp_path / "look_stage"
    out.mkdir()
    with pytest.raises(FileExistsError, match="rename"):
        LS.write_stages(str(out), str(tmp_path / "no_textures"))      # stops before it reads the textures
    assert os.listdir(out) == []


def test_each_stage_holds_its_plates_and_lights(written):
    from pxr import UsdGeom, UsdLux
    manifest, _, _ = written
    for name, entry in manifest["stages"].items():
        stage = usd_stage(entry["usd"])
        world = stage.GetPrimAtPath("/World")
        assert world.GetAttribute("cmp:sceneId").Get() == LS.SCENE_ID and stage.GetDefaultPrim() == world
        assert UsdGeom.GetStageUpAxis(stage) == "Z" and UsdGeom.GetStageMetersPerUnit(stage) == 1.0
        group = "ground" if name.startswith("ground") else name
        plates = sorted(p.GetName() for p in stage.GetPrimAtPath(LS.PLATES_PATH).GetChildren())
        assert plates == sorted(key for key, plate in LS.PLATES.items() if plate["stage"] == group)
        lights = sorted(str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI))
        assert lights == ([look.SKY_PATH, look.SUN_PATH] if name == "look" else [look.SKY_PATH])
        sky = stage.GetPrimAtPath(look.SKY_PATH)
        dome = "sky" if name == "look" else "two_colour"
        assert sky.GetAttribute("inputs:texture:file").Get().path == manifest["textures"][dome]["path"]
        assert sky.GetAttribute("inputs:intensity").Get() == pytest.approx(look.CALIBRATION["dome"])
        assert stage.GetPrimAtPath(LS.BOX_PATH).IsValid() is (name == "look")
        assert stage.GetPrimAtPath(LS.GROUND_PATH).IsValid() is (group == "ground")
    look_stage = usd_stage(manifest["stages"]["look"]["usd"])
    sun = look_stage.GetPrimAtPath(look.SUN_PATH)              # white and 3.4 at the stage's sun (50, 135)
    assert sun.GetAttribute("inputs:intensity").Get() == pytest.approx(3.4 * look.CALIBRATION["sun"])
    assert tuple(sun.GetAttribute("inputs:color").Get()) == (1.0, 1.0, 1.0)


def test_plates_face_their_normals_and_carry_labels_and_materials(written):
    from pxr import UsdShade
    manifest, _, _ = written
    for name, plate in LS.PLATES.items():
        stage = usd_stage(manifest["stages"][plate["stage"] if plate["stage"] != "ground" else "ground_as_is"]["usd"])
        prim = stage.GetPrimAtPath(f"{LS.PLATES_PATH}/{name}")
        points = np.array(prim.GetAttribute("points").Get(), dtype=np.float64)
        n = np.cross(points[1] - points[0], points[2] - points[1])
        n /= np.linalg.norm(n)
        assert np.allclose(n, LS.normal(plate)) and np.allclose(points, LS.corners(plate), atol=1e-6), name
        assert np.allclose(np.array(prim.GetAttribute("normals").Get()), [LS.normal(plate)] * 4)
        assert prim.GetAttribute("doubleSided").Get() is True
        assert prim.GetAttribute("semantics:labels:class").Get() == [plate["label"]]
        assert np.allclose(np.array(prim.GetAttribute("primvars:st").Get()), LS.st_values(plate))
        bound = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterialPath()
        assert str(bound) == f"{LS.LOOKS_PATH}/{plate['material']}"
    assert LS.PLATES["concrete"]["size"] == (4.8, 4.8) and LS.PLATES["concrete"]["st"] == "metres"


def test_the_box_has_outward_faces(written):
    manifest, _, _ = written
    stage = usd_stage(manifest["stages"]["look"]["usd"])
    prim = stage.GetPrimAtPath(LS.BOX_PATH)
    points = np.array(prim.GetAttribute("points").Get(), dtype=np.float64)
    indices = np.array(prim.GetAttribute("faceVertexIndices").Get()).reshape(6, 4)
    normals = np.array(prim.GetAttribute("normals").Get()).reshape(6, 4, 3)[:, 0]
    centre = points.mean(axis=0)
    for face, n in zip(indices, normals):
        a, b, c = points[face[:3]]
        assert np.allclose(np.cross(b - a, c - b) / np.linalg.norm(np.cross(b - a, c - b)), n)
        assert np.dot(points[face].mean(axis=0) - centre, n) > 0.49              # outward, half the 1 m size
    assert np.allclose(points[:, 2].min(), 0.0) and np.allclose(points[:, 2].max(), 1.0)
    assert prim.GetAttribute("semantics:labels:class").Get() == ["column"]
    base = points[:4, :2] - np.array(LS.BOX["centre"])
    assert np.allclose(np.degrees(np.arctan2(base[1, 1] - base[0, 1], base[1, 0] - base[0, 0])), LS.BOX_YAW_DEG)


COMPARED = ("white", "concrete", "up", "down", "plus_x", "minus_x", "plus_y", "minus_y", "ground_down", "ground_side")


def test_compared_views_keep_the_camera_within_30_degrees_of_the_normal(written):
    # checks 3 to 5 and the albedo part of check 6 compare these plates' colour with numbers: from every corner of the
    # plate (and so from every point of it) the camera lies within 30 degrees of the normal, and the whole plate is in
    # the image
    manifest, _, _ = written
    lens = C.usd_lens()
    for name in COMPARED + ("test_map", "ramp", "box", "textured"):
        view = manifest["views"][name]
        plate = LS.PLATES[view["plate"]]
        pose = view["pose"]
        position = np.array([pose["x"], pose["y"], pose["z"]])
        pixels = C.project_usd(C.usd_camera_matrix(pose), lens, LS.corners(plate))
        assert (pixels >= 0).all() and (pixels[:, 0] <= 1920).all() and (pixels[:, 1] <= 1080).all(), name
        if name in COMPARED:
            for corner in LS.corners(plate):
                to_camera = (position - corner) / np.linalg.norm(position - corner)
                assert math.degrees(math.acos(np.dot(to_camera, LS.normal(plate)))) < 30.0, name
    # the sun at the zenith lies on the normal of the white and the concrete plates
    for name in ("white", "concrete"):
        assert np.allclose(LS.normal(LS.PLATES[name]), look.sun_direction(90, 0), atol=1e-12)


def test_the_views_look_at_their_plates(written):
    manifest, _, _ = written
    lens = C.usd_lens()
    for name, view in manifest["views"].items():
        plate = LS.PLATES[view["plate"]]
        centre = C.project_usd(C.usd_camera_matrix(view["pose"]), lens, np.array([plate["centre"]]))[0]
        assert np.allclose(centre, (960.0, 540.0), atol=1e-6), name                  # the plate's centre in the middle
        assert view["stage"] == plate["stage"]


def test_dome_textures(written):
    manifest, _, _ = written
    files = {name: entry["path"] for name, entry in manifest["textures"].items()}
    raw = {name: cv2.imread(files[name], cv2.IMREAD_UNCHANGED) for name in ("two_colour", "code", "code_reversed",
                                                                          "sky")}
    two = cv2.cvtColor(raw["two_colour"], cv2.COLOR_BGR2RGB)
    assert two.shape == (512, 1024, 3) and two.dtype == np.float32
    assert (two[:256] == 1.0).all() and (two[256:] == 0.25).all()           # powers of two: exact in Radiance
    code = cv2.cvtColor(raw["code"], cv2.COLOR_BGR2RGB)
    azimuth = LS.column_azimuths()
    for facing, centre in LS.FACING_AZIMUTH.items():
        inside = np.abs((azimuth - centre + 180) % 360 - 180) < 45
        assert (code[:, inside] == LS.CODE[facing]).all() and inside.sum() == 256, facing
    assert np.array_equal(cv2.cvtColor(raw["code_reversed"], cv2.COLOR_BGR2RGB), code[:, ::-1])
    # the sky is look.dome_texture of the look stage's sun, written from RGB to BGR: read back as BGR and turned to
    # RGB, it equals the texture within Radiance's precision, and near the zenith blue exceeds red
    sky = cv2.cvtColor(raw["sky"], cv2.COLOR_BGR2RGB)
    expected = look.dome_texture(*LS.LOOK_SUN)
    assert np.allclose(sky, expected, rtol=1 / 64, atol=0)
    assert (sky[0, :, 2] > sky[0, :, 0]).all()


def test_code_predictions_follow_the_column_rule(written):
    # under the azimuth code each vertical plate sees its own quadrant with the weight sin 45 and each neighbour with
    # (1 - sin 45) / 2 of the cosine-weighted hemisphere (the plate's opposite quadrant not at all)
    manifest, _, _ = written
    assert LS.CODE == {"plus_x": 1.0, "minus_y": 2.0, "minus_x": 3.0, "plus_y": 4.0}
    code = manifest["predictions"]["code"]
    order = ("plus_x", "minus_y", "minus_x", "plus_y")                        # around the horizon, 90 degrees apart
    own, side = math.sin(math.radians(45)), (1 - math.sin(math.radians(45))) / 2
    for i, facing in enumerate(order):
        neighbours = LS.CODE[order[i - 1]] + LS.CODE[order[(i + 1) % 4]]
        assert code[facing] == pytest.approx([own * LS.CODE[facing] + side * neighbours] * 3, rel=5e-3), facing
    # a dome turned about its pole by a quarter turn, a half turn or three quarters, or mirrored (reversed columns)
    # with or without such a turn, makes at least one plate miss its prediction by a factor of at least 1.25, so such
    # a dome fails the 5 % test by far, the few per cent of RTX's grazing term included
    with open(manifest["textures"]["code"]["path"], "rb") as f:
        texture = LS.decode_hdr(f.read())
    quarter = texture.shape[1] // 4
    for turns in range(4):
        for mirrored in (False, True):
            if turns == 0 and not mirrored:
                continue
            seen = np.roll(texture[:, ::-1] if mirrored else texture, turns * quarter, axis=1)
            misses = [max(found / want, want / found) for found, want in
                      ((LS.predict(seen, manifest["plates"][f]["normal"])[0], code[f][0]) for f in order)]
            assert max(misses) >= 1.25, (turns, mirrored, misses)
    two = manifest["predictions"]["two_colour"]
    assert two["up"] == pytest.approx([1.0] * 3, rel=1e-3) and two["down"] == pytest.approx([0.25] * 3, rel=1e-3)
    assert two["plus_x"] == pytest.approx([0.625] * 3, rel=1e-3)


def test_maps(written):
    manifest, _, textures = written
    mark = cv2.cvtColor(cv2.imread(manifest["textures"]["test_map"]["path"]), cv2.COLOR_BGR2RGB)
    assert mark.shape == (256, 256, 3)
    assert (mark[:64, :64] == (255, 0, 0)).all() and (mark[64:] == 128).all() and (mark[:, 64:] == 128).all()
    ramp = cv2.cvtColor(cv2.imread(manifest["textures"]["ramp_map"]["path"]), cv2.COLOR_BGR2RGB)
    n = ramp.astype(np.float64) / 255 * 2 - 1
    assert (ramp == ramp[:1]).all() and (ramp[..., 0] == 128).all()        # every row the same, no lean along u
    assert (np.diff(ramp[0, :, 1].astype(int)) >= 0).all() and ramp[0, 0, 1] < 70 and ramp[0, -1, 1] > 185
    assert np.allclose(np.linalg.norm(n, axis=-1), 1.0, atol=0.01)
    # the concrete map's mean linear albedo, from the synthetic map's bytes
    assert manifest["concrete_albedo"] == [round(float(look.srgb_to_linear(v / 255)), 4) for v in (140, 138, 131)]
    assert manifest["maps"]["concrete"]["tile_m"] == 2.4 and manifest["maps"]["soil"]["tile_m"] == 6.0
    assert manifest["maps"]["concrete"]["png"] == f"{textures}/concrete_map.png"


def test_materials_are_free_of_specular_reflection(written):
    from pxr import UsdShade
    manifest, _, textures = written
    stage = usd_stage(manifest["stages"]["look"]["usd"])
    for name in ("white", "concrete", "test_map", "ramp"):
        surface = UsdShade.Shader(stage.GetPrimAtPath(f"{LS.LOOKS_PATH}/{name}/Surface"))
        assert surface.GetIdAttr().Get() == "UsdPreviewSurface"
        assert surface.GetInput("useSpecularWorkflow").Get() == 1 and surface.GetInput("roughness").Get() == 1.0
        assert tuple(surface.GetInput("specularColor").Get()) == (0.0, 0.0, 0.0)
    colour = UsdShade.Shader(stage.GetPrimAtPath(f"{LS.LOOKS_PATH}/concrete/Colour"))
    assert colour.GetInput("file").Get().path == f"{textures}/concrete_map.png"
    assert colour.GetInput("sourceColorSpace").Get() == "sRGB" and colour.GetInput("wrapS").Get() == "repeat"
    transform = UsdShade.Shader(stage.GetPrimAtPath(f"{LS.LOOKS_PATH}/concrete/Transform"))
    assert tuple(transform.GetInput("scale").Get()) == pytest.approx((1 / 2.4, 1 / 2.4))
    reader = UsdShade.Shader(stage.GetPrimAtPath(f"{LS.LOOKS_PATH}/concrete/Reader"))
    assert reader.GetInput("varname").Get() == "st"
    normal = UsdShade.Shader(stage.GetPrimAtPath(f"{LS.LOOKS_PATH}/ramp/Normal"))
    assert normal.GetInput("sourceColorSpace").Get() == "raw"
    assert tuple(normal.GetInput("scale").Get()) == (2, 2, 2, 1) and tuple(normal.GetInput("bias").Get()) == (-1, -1,
                                                                                                             -1, 0)
    surface = UsdShade.Shader(stage.GetPrimAtPath(f"{LS.LOOKS_PATH}/ramp/Surface"))
    source = surface.GetInput("normal").GetConnectedSources()[0][0]
    assert str(source.source.GetPath()) == f"{LS.LOOKS_PATH}/ramp/Normal" and source.sourceName == "rgb"
    assert tuple(surface.GetInput("diffuseColor").Get()) == (1.0, 1.0, 1.0)
    assert stage.GetPrimAtPath(LS.LOOKS_PATH).GetAttribute("semantics:labels:class").Get() is None
    ground = usd_stage(manifest["stages"]["ground_as_is"]["usd"])
    soil = UsdShade.Shader(ground.GetPrimAtPath(f"{LS.LOOKS_PATH}/soil/Transform"))
    assert tuple(soil.GetInput("scale").Get()) == pytest.approx((1 / 6, 1 / 6))


def test_ground_settings(written):
    manifest, _, _ = written
    # M2 Task 13: the settings and their primvars are look.GROUND_PRIMVARS, the mapping that the base scene shares
    assert LS.GROUND_SETTINGS == tuple(look.GROUND_PRIMVARS) == tuple(manifest["ground"]["settings"])
    for setting, name in manifest["ground_stages"].items():
        stage = usd_stage(manifest["stages"][name]["usd"])
        ground = stage.GetPrimAtPath(LS.GROUND_PATH)
        flags = {attr.GetName(): attr.Get() for attr in ground.GetAttributes()
                 if attr.GetName() in ("primvars:invisibleToSecondaryRays", "primvars:doNotCastShadows")}
        assert flags == ({} if setting == "as_is" else {f"primvars:{setting}": True}), setting
        assert ground.GetAttribute("semantics:labels:class").Get() == ["ground"]
        st = np.array(ground.GetAttribute("primvars:st").Get())
        points = np.array(ground.GetAttribute("points").Get())
        assert np.allclose(st, points[:, :2] + 350.0) and np.allclose(np.abs(points[:, :2]), 350.0)
        assert np.allclose(points[:, 2], 0.0)


# the probe: arguments, run folders and the plan

ISAAC ={"version": "6.2.0.0", "build": "6.2.0-rc.14+test"}


def test_the_arguments():
    assert PL.parse_args(["--checks", "1"]).checks == "1" and PL.parse_args(["--checks", "2-8"]).checks == "2-8"
    for argv in ([], ["--checks", "2"], ["--checks", "1", "--x"]):
        with pytest.raises(SystemExit) as stop:
            PL.parse_args(argv)
        assert stop.value.code == 2


def test_run_folder_counts_up(tmp_path):
    root = str(tmp_path / "probe")
    assert PL.run_folder(root) == f"{root}/look_run_1"
    os.makedirs(root)
    for name in ("look_run_1", "look_run_3.20261207-2200", "look_stage", "states_run_9", "look_run_x"):
        os.makedirs(os.path.join(root, name))
    assert PL.run_folder(root) == f"{root}/look_run_4"                   # a renamed run counts, no gap is filled
    assert (PL.PROBE_DIR, PL.MANIFEST) == ("D:/isaac/out/m2/probe", "D:/isaac/out/m2/probe/look_stage/manifest.json")


@pytest.mark.parametrize("chosen,words", [(None, "not set"),
                                          ({"option": "other", "rt_subframes": 1}, "names no option"),
                                          ({"option": "dlaa", "rt_subframes": 32}, "names no option")])
def test_checks_2_to_8_refuse_an_unset_or_unknown_rgb_product(monkeypatch, chosen, words):
    monkeypatch.setattr(A, "RGB_PRODUCT", chosen)
    with pytest.raises(SystemExit, match=words):
        PL.load_plan("2-8", "no manifest here")            # before the manifest is read
    monkeypatch.setattr(A, "RGB_PRODUCT", {"option": "realtime", "rt_subframes": 8})
    assert PL.chosen_rgb() == {"option": "realtime", "rt_subframes": 8, "settings": A.RGB_OPTIONS["realtime"]}


def test_load_plan(written, tmp_path, monkeypatch):
    manifest, out, _ = written
    monkeypatch.setattr(RF, "isaac_release", lambda: dict(ISAAC))
    plan = PL.load_plan("1", f"{out}/manifest.json", str(tmp_path / "probe"))
    assert plan["rgb"] is None and plan["isaac"] == ISAAC and plan["code"] == P.code_hashes(*PL.CODE_FILES)
    assert plan["folder"] == f"{tmp_path / 'probe'}/look_run_1"
    stage_files = {entry["usd"] for entry in manifest["stages"].values()}
    assert set(plan["inputs"]["files"]) & stage_files == {manifest["stages"]["look"]["usd"]}   # the look stage only
    monkeypatch.setattr(A, "RGB_PRODUCT", {"option": "dlaa", "rt_subframes": 8})
    plan = PL.load_plan("2-8", f"{out}/manifest.json", str(tmp_path / "probe"))
    assert stage_files <= set(plan["inputs"]["files"]) and plan["rgb"]["option"] == "dlaa"
    with pytest.raises(SystemExit, match="no manifest"):
        PL.load_plan("1", f"{out}/none.json", str(tmp_path))


def test_load_plan_refuses_a_changed_file(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "isaac_release", lambda: dict(ISAAC))
    out = str(tmp_path / "look_stage").replace("\\", "/")
    LS.write_stages(out, write_textures(tmp_path / "textures"))
    with open(f"{out}/look.usda", "ab") as f:                # the stage changed after its manifest was written
        f.write(b"\n")
    with pytest.raises(SystemExit, match="look.usda has the sha256"):
        PL.load_plan("1", f"{out}/manifest.json", str(tmp_path))
    with open(f"{out}/other.json", "x", encoding="utf-8") as f:
        json.dump({"scene_id": "e5127354c1703815"}, f)
    with pytest.raises(SystemExit, match="not a manifest of the look probe"):
        PL.load_plan("1", f"{out}/other.json", str(tmp_path))


# the dome candidates

def test_dome_candidates():
    rotations = PL.rotations_24()
    assert len(rotations) == 24 and rotations[0] == (0.0, 0.0, 0.0) and (90.0, 0.0, 0.0) in rotations
    matrices = [np.rint(PL.rotate_xyz(r)).astype(int) for r in rotations]
    assert len({m.tobytes() for m in matrices}) == 24                   # 24 distinct rotations
    assert all(np.allclose(PL.rotate_xyz(r), m, atol=1e-12) and round(np.linalg.det(m)) == 1
               for r, m in zip(rotations, matrices))
    candidates = PL.dome_candidates()
    assert len(candidates) == 100
    assert candidates[:4] == [("DomeLight", (90.0, 0.0, 0.0), False), ("DomeLight", (90.0, 0.0, 0.0), True),
                              ("DomeLight_1", (0.0, 0.0, 0.0), False), ("DomeLight_1", (0.0, 0.0, 0.0), True)]
    assert [c[0] for c in candidates[4:]] == ["DomeLight"] * 48 + ["DomeLight_1"] * 48
    assert [c[1] for c in candidates[4:52:2]] == rotations and [c[2] for c in candidates] == [False, True] * 50


def test_rotate_xyz_is_usds_order():
    # PL.rotate_xyz against usd-core's xformOp:rotateXYZ
    from pxr import Gf, Usd, UsdGeom
    stage = Usd.Stage.CreateInMemory()
    prim = UsdGeom.Xform.Define(stage, "/X")
    prim.AddRotateXYZOp().Set(Gf.Vec3f(30.0, 50.0, 70.0))
    usd = np.array(prim.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))[:3, :3].T     # rows to columns
    assert np.allclose(PL.rotate_xyz((30.0, 50.0, 70.0)), usd, atol=1e-6)


# synthetic captures: a label image of plates (ids through idToLabels) and HdrColor

def capture(shape, regions, background=0.0):
    """A capture as capture_products returns it, for the image shape (H, W): per (mask, prim path, rgb) of regions
    its pixels get the instance id of its position + 1 (idToLabels its path), the class "slab", a depth of 5 m and
    the HdrColor rgb; elsewhere id 0 ("BACKGROUND"), depth inf and HdrColor background."""
    inst = np.zeros(shape, np.uint32)
    depth = np.full(shape, np.inf, np.float32)
    hdr = np.zeros(shape + (4,), np.float16)
    hdr[..., :3] = background
    names = {"0": "BACKGROUND"}
    for i, (mask, path, rgb) in enumerate(regions, start=1):
        inst[mask], depth[mask] = i, 5.0
        hdr[mask, :3] = rgb
        hdr[mask, 3] = 1.0
        names[str(i)] = path
    sem = (np.where(inst > 0, 1, 0).astype(np.uint32), {"0": {"class": "BACKGROUND"}, "1": {"class": "slab"}})
    return {"rgba": np.zeros(shape + (4,), np.uint8), "sem": sem, "inst": (inst, names), "depth": depth, "hdr": hdr}


def plate_region(manifest, view, shape=(1080, 1920)):
    """The pixels of a view's plate in the image (its projected corners)."""
    plate = manifest["plates"][manifest["views"][view]["plate"]]
    return PL.convex_mask(shape, PL.project(manifest["views"][view]["pose"], plate["corners"])), plate


def test_masks_and_readings():
    mask = np.zeros((20, 30), bool)
    mask[5:15, 5:25] = True
    assert PL.erode(mask, 2).sum() == 6 * 16 and PL.dilate(mask, 2).sum() == 14 * 24
    assert PL.erode(np.ones((5, 5), bool), 1).sum() == 9                  # beyond the image counts as outside
    cap = capture((20, 30), [(mask, "/World/Plates/white", (0.5, 0.25, 1.0))])
    cap["hdr"][5, 5, :3] = 100.0                                         # an edge pixel: left out
    reading = PL.plate_reading(cap, "/World/Plates/white")
    assert reading == {"rgb": [0.5, 0.25, 1.0], "mean": pytest.approx(1.75 / 3), "pixels": 96}
    assert PL.plate_reading(cap, "/World/Plates/other") is None
    assert PL.stable({"mean": 1.0}, {"mean": 1.004}) and not PL.stable({"mean": 1.0}, {"mean": 1.006})
    assert PL.stable({"mean": 0.0}, {"mean": 0.0}) and not PL.stable(None, {"mean": 1.0})


def test_label_comparison_follows_idtolabels_not_raw_ids():
    mask = np.zeros((4, 6), bool)
    mask[:2, :3] = True
    first = capture((4, 6), [(mask, "/World/A", (1, 1, 1)), (~mask, "/World/B", (1, 1, 1))])
    again = capture((4, 6), [(~mask, "/World/B", (1, 1, 1)), (mask, "/World/A", (1, 1, 1))])   # ids swapped
    assert not np.array_equal(first["inst"][0], again["inst"][0])
    assert PL.labels_equal(again, first) == {"sem_differ": 0, "inst_differ": 0, "depth_differ": 0, "equal": True}
    moved = capture((4, 6), [(np.roll(mask, 1, axis=1), "/World/A", (1, 1, 1)),
                             (~np.roll(mask, 1, axis=1), "/World/B", (1, 1, 1))])
    moved["depth"][0, 0] = np.nextafter(np.float32(5.0), np.float32(9.0))
    found = PL.labels_equal(moved, first)
    assert (found["inst_differ"], found["depth_differ"], found["equal"]) == (4, 1, False)
    assert PL.differing(np.zeros(3, np.float32), np.zeros(4, np.float32)) == -1


def test_grain():
    mask = np.ones((2, 2), bool)
    hdr = np.full((2, 2, 4), 0.5, np.float16)
    reference = look.tone_map(np.full((4, 3), 0.5), PL.EXPOSURE)
    assert PL.grain(hdr, reference, mask) == 0.0
    hdr[0, 0, 0] = 0.6
    level = int(look.tone_map(np.array([[0.6, 0.5, 0.5]]), 0.9)[0, 0]) - int(reference[0, 0])
    assert level > 0 and PL.grain(hdr, reference, mask) == pytest.approx(level / 12)


def setting(n, grain, seconds, equal=True):
    return {"rt_subframes": n, "grain": grain, "seconds": seconds, "labels_equal": equal}


def test_the_rgb_option_rule():
    results = {"realtime": {"available": True, "settings": [setting(1, 9.0, 0.1), setting(8, 4.0, 0.5),
                                                            setting(32, 2.0, 2.0, equal=False)]},
               "dlaa": {"available": True, "settings": [setting(8, 3.0, 0.6)]},
               "pathtracing": {"available": True, "settings": [setting(1, 1.0, 31.0)]}}
    # the lowest grain among the settings with equal labels and at most 30 s per capture
    assert PL.choose(results) == {"option": "dlaa", "rt_subframes": 8, "grain": 3.0, "seconds": 0.6}
    results["pathtracing"]["settings"][0]["seconds"] = 29.0
    assert PL.choose(results)["option"] == "pathtracing"
    results["pathtracing"]["available"] = False
    assert PL.choose(results)["option"] == "dlaa"
    passed, detail = PL.check_options(results, {"captures": 64})
    assert passed and detail["choice"]["option"] == "dlaa"
    assert PL.check_options(results, None) == (False, {"reference": None, "options": results, "choice": None})
    for result in results.values():
        result["available"] = False
    assert PL.check_options(results, {"captures": 64})[0] is False


def test_path_tracing_counts_only_when_its_samples_take_time():
    base = {"available": True, "settings": [setting(1, 1.0, 3.0)], "reads": "PathTracing"}
    assert PL.pt_available({**base, "seconds_low": 1.0})["available"] is True
    assert PL.pt_available({**base, "seconds_low": 2.5})["available"] is False             # 1.2 times only
    assert PL.pt_available({**base, "reads": "RealTimePathTracing", "seconds_low": 1.0})["available"] is False
    assert PL.pt_available({"available": False, "reason": "x"}) == {"available": False, "reason": "x"}


def test_check_hdr():
    mask = np.zeros((40, 60), bool)
    mask[10:30, 10:40] = True
    cap = capture((40, 60), [(mask, "/World/Plates/concrete", (0.3, 0.2, 0.1))])
    passed, detail = PL.check_hdr(cap)
    assert passed and detail["dtype"] == "float16" and detail["shape"] == [40, 60, 4]
    assert detail["interior_max"] == 0.0 and detail["interior_pixels"] < detail["background_pixels"]
    cap["hdr"][9, 20, 0] = 0.25                          # next to the plate: an edge pixel, left out of the test
    assert PL.check_hdr(cap)[0] is True and PL.check_hdr(cap)[1]["background_max"] == 0.25
    # the maximum and mean of red, green and blue over the interior background and over all of it
    stats = PL.check_hdr(cap)[1]["stats"]
    assert stats == PL.background_stats(cap) and stats["interior"]["pixels"] == detail["interior_pixels"]
    assert stats["interior"]["max"] == [0.0, 0.0, 0.0] and stats["background"]["max"] == [0.25, 0.0, 0.0]
    assert stats["background"]["pixels"] == 40 * 60 - 20 * 30
    assert stats["background"]["mean"] == pytest.approx([0.25 / (40 * 60 - 20 * 30), 0.0, 0.0])
    whole = capture((40, 60), [(np.ones((40, 60), bool), "/World/Plates/concrete", (0.3, 0.2, 0.1))])
    assert PL.background_stats(whole)["background"] == {"pixels": 0, "max": None, "mean": None}
    cap["hdr"][2, 2, 1] = 0.001                          # inside the background
    passed, detail = PL.check_hdr(cap)
    assert not passed and detail["interior_nonzero"] == 1 and detail["interior_max"] == pytest.approx(0.001, rel=1e-3)
    cap["hdr"] = cap["hdr"].astype(np.float32)
    cap["hdr"][2, 2, 1] = 0.0
    assert PL.check_hdr(cap)[0] is False                  # not float16


def reading(value, rgb=None):
    rgb = [value] * 3 if rgb is None else rgb
    return {"rgb": rgb, "mean": float(np.mean(rgb)), "pixels": 100}


def test_check_sun_units():
    passed, detail = PL.check_sun_units(reading(1.0), reading(0.509))          # 1.8 % off a half
    assert passed and detail["k_sun"] == pytest.approx(math.pi / 3.4) and detail["ratio"] == pytest.approx(0.509)
    assert PL.check_sun_units(reading(1.0), reading(0.511))[0] is False         # 2.2 % off
    assert PL.check_sun_units(None, reading(0.5)) == (False, {"full": None, "half": reading(0.5), "k_sun": None})


def test_dome_tests():
    passed, k = PL.two_colour_test(reading(0.9), reading(0.9 * 0.25 * 1.04), 1.0)
    assert passed and k == pytest.approx(0.9)
    assert PL.two_colour_test(reading(0.9), reading(0.9 * 0.25 * 1.06), 1.0)[0] is False
    assert PL.two_colour_test(reading(0.6), reading(0.6), 1.0)[0] is False      # a pole on the horizon
    assert PL.two_colour_test(reading(2.0), reading(0.5), 2.0) == (True, 1.0)   # the stage's dome intensity divides
    predictions = {"plus_x": [1.0] * 3, "minus_x": [2.0] * 3}
    passed, shares = PL.code_test({"plus_x": reading(0.9), "minus_x": reading(1.8 * 1.049)}, predictions, 0.9, 1.0)
    assert passed and shares["plus_x"] == pytest.approx(1.0)
    passed, shares = PL.code_test({"plus_x": reading(1.8), "minus_x": reading(0.9)}, predictions, 0.9, 1.0)
    assert not passed and shares == {"plus_x": pytest.approx(2.0), "minus_x": pytest.approx(0.5)}


def test_check_ground():
    order = ("as_is", "invisibleToSecondaryRays", "doNotCastShadows")
    readings = {"as_is": {"ground_down": reading(0.1), "ground_side": reading(0.5)},
                "invisibleToSecondaryRays": {"ground_down": reading(0.25 * 0.9), "ground_side": reading(0.62 * 0.9)},
                "doNotCastShadows": {"ground_down": reading(0.25 * 0.9), "ground_side": reading(0.625 * 0.9)}}
    passed, detail = PL.check_ground(readings, 0.9, 1.0, order)
    assert passed and detail["setting"] == "invisibleToSecondaryRays"            # the first that passes
    # k_dome is the reading per unit of the dome's intensity (two_colour_test): stages written at a dome intensity of
    # 2 read twice as much, and check 5 expects that, as code_test does
    doubled = {setting: {view: reading(2 * value["mean"]) for view, value in views.items()}
               for setting, views in readings.items()}
    passed, detail = PL.check_ground(doubled, 0.9, 2.0, order)
    assert passed and detail["setting"] == "invisibleToSecondaryRays" and detail["dome_intensity"] == 2.0
    assert detail["shares"]["doNotCastShadows"] == pytest.approx({"ground_down": 1.0, "ground_side": 1.0})
    assert PL.check_ground(doubled, 0.9, 1.0, order)[0] is False                  # twice the expectation
    readings["invisibleToSecondaryRays"]["ground_side"] = reading(0.5)
    readings["doNotCastShadows"]["ground_down"] = reading(0.3)
    passed, detail = PL.check_ground(readings, 0.9, 1.0, order)
    assert not passed and detail["setting"] == "as_is" and detail["readings"] == readings
    assert detail["shares"]["as_is"]["ground_down"] == pytest.approx(0.1 / (0.9 * 0.25))


def test_check_albedo():
    k = 0.95
    unit = k * 3.4 / math.pi
    passed, detail = PL.check_albedo(reading(0, [0.2611 * unit, 0.2522 * unit * 1.049, 0.2269 * unit * 0.951]), k)
    assert passed and detail["albedo"][0] == pytest.approx(0.2611)
    assert PL.check_albedo(reading(0, [0.2611 * unit * 1.06, 0.2522 * unit, 0.2269 * unit]), k)[0] is False
    assert PL.check_albedo(None, k)[0] is False and PL.check_albedo(reading(1.0), None)[0] is False


# the texture conventions on synthetic images of the real views

def mark_capture(manifest, convention):
    """The test-map view with the red mark where convention puts it: (u range, v range) of the mark on the plate."""
    region, plate = plate_region(manifest, "test_map")
    pose = manifest["views"]["test_map"]["pose"]
    (u0, u1), (v0, v1) = convention
    mark = PL.convex_mask(region.shape, PL.project(pose, [PL.plate_point(plate, u, v)
                                                         for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]))
    cap = capture(region.shape, [(region, plate["path"], (0.2, 0.2, 0.2))])
    cap["hdr"][region & mark, :3] = (0.9, 0.0, 0.0)
    return cap, plate, pose


@pytest.mark.parametrize("convention,nearest", [(((0, 0.25), (0.75, 1)), "three"),
                                                (((0, 0.25), (0, 0.25)), "rows_at_v0"),
                                                (((0.75, 1), (0.75, 1)), "columns_mirrored"),
                                                (((0.75, 1), (0, 0.25)), "both")])
def test_mark_test(written, convention, nearest):
    manifest, _, _ = written
    cap, plate, pose = mark_capture(manifest, convention)
    passed, detail = PL.mark_test(cap, plate, pose, 64 / 256)
    assert detail["nearest"] == nearest and passed is (nearest == "three")
    assert detail["distances_px"][nearest] < 3.0                    # the mark's centroid where the convention puts it


@pytest.mark.parametrize("brighter", ["high_u", "low_u"])
def test_ramp_test(written, brighter):
    manifest, _, _ = written
    region, plate = plate_region(manifest, "ramp")
    pose = manifest["views"]["ramp"]["pose"]
    high = PL.convex_mask(region.shape, PL.project(pose, [PL.plate_point(plate, u, v)
                                                         for u, v in ((0.5, 0), (1, 0), (1, 1), (0.5, 1))]))
    cap = capture(region.shape, [(region, plate["path"], (0.1, 0.1, 0.1))])
    cap["hdr"][region & (high if brighter == "high_u" else ~high), :3] = 0.5
    passed, detail = PL.ramp_test(cap, plate, pose)
    assert detail["brighter"] == brighter and passed is (brighter == "high_u")


# the shadow's far corner on a synthetic image of the box view

def shadow_image(manifest, el, az, shift=(0.0, 0.0), width=4.0):
    """(luminance, plate mask, outline in pixels, far) of the box view with the shadow drawn where shadow_outline puts
    it, moved by shift pixels: lit 0.8, shadow 0.05, a linear penumbra of width pixels centred on each edge; the box's
    own silhouette is not plate."""
    view = manifest["views"]["box"]
    plate = manifest["plates"][view["plate"]]
    outline, far = PL.shadow_outline(manifest["box"]["corners"], el, az, 0.0)
    outline_px = PL.project(view["pose"], outline)
    drawn = outline_px + np.asarray(shift)
    h, w = 1080, 1920
    ys, xs = np.mgrid[0:h, 0:w]
    q = np.stack([xs + 0.5, ys + 0.5], axis=-1)
    centre = drawn.mean(axis=0)
    signed = np.full((h, w), -np.inf)
    for a, b in zip(drawn, np.roll(drawn, -1, axis=0)):
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array([-t[1], t[0]])
        if np.dot(n, (a + b) / 2 - centre) < 0:
            n = -n
        signed = np.maximum(signed, (q - a) @ n)
    shade = np.clip(0.5 + signed / width, 0.0, 1.0)
    luminance = 0.05 + (0.8 - 0.05) * shade
    plate_px = PL.convex_mask((h, w), PL.project(view["pose"], plate["corners"]))
    box_px = PL.project(view["pose"], manifest["box"]["corners"])
    box_px = box_px[PL.convex_hull(box_px)]
    mask = PL.erode(plate_px & ~PL.convex_mask((h, w), box_px), 2)
    return luminance, mask, outline_px, far


@pytest.mark.parametrize("sun", [(30.0, 0.0), (45.0, 90.0)])
def test_shadow_corner_is_found_where_it_lies(written, sun):
    manifest, _, _ = written
    luminance, mask, outline_px, far = shadow_image(manifest, *sun)
    measured, detail = PL.shadow_corner(luminance, mask, outline_px, far)
    assert detail["distance_px"] < 0.3 and min(detail["points"]) >= PL.EDGE_MIN_POINTS
    assert detail["lit"] == pytest.approx(0.8) and detail["dark"] == pytest.approx(0.05)
    luminance, mask, _, _ = shadow_image(manifest, *sun, shift=(3.0, 4.0))        # the shadow 5 px elsewhere
    _, detail = PL.shadow_corner(luminance, mask, outline_px, far)
    assert detail["distance_px"] == pytest.approx(5.0, abs=0.3)
    assert PL.check_shadows({"30,0": detail})[0] is False


def test_shadow_outline():
    corners = np.array(LS.box_corners())
    outline, far = PL.shadow_outline(corners, 30.0, 0.0, 0.0)
    d = look.sun_direction(30.0, 0.0)
    moved = corners[4:] - d * (1.0 / d[2])                            # the top corners along the sun onto z 0
    assert np.allclose(outline[:, 2], 0.0) and len(outline) == 6
    assert any(np.allclose(outline[far], top) for top in moved)
    assert outline[far][1] == pytest.approx(moved[:, 1].max())        # azimuth 0: the sun towards -y, the shadow +y
    outline, far = PL.shadow_outline(corners, 45.0, 90.0, 0.0)
    assert outline[far][0] == pytest.approx((corners[4:, 0] - 1.0).min())   # the sun towards +x, the shadow -x


def test_check_aa_and_json_safe():
    good = {A.AA_ATTR: "none", A.AA_LIMITED_OPS: False}
    assert PL.check_aa([good, good], None) == (True, {"captures": 2, "readings": {"'none'/False": 2}})
    assert PL.check_aa([], None)[0] is False and PL.check_aa([good], A.Refusal("x"))[0] is False
    assert PL.check_aa([good, {A.AA_ATTR: "dlss", A.AA_LIMITED_OPS: True}], None)[0] is False
    assert PL.json_safe({"a": [float("nan"), 1.0, (2, float("-inf"))]}) == {"a": ["nan", 1.0, [2, "-inf"]]}


# the session flow with stand-ins for Kit, Replicator and the render calls of isaac_app and render_frames

def read_only(array):
    """array, its writes refused from now on: a probe that wrote into a shared capture fails its test."""
    array.flags.writeable = False
    return array


@pytest.fixture(scope="module")
def frames():
    """The stand-in renderer's store, shared by the module's FakeKits: "masks" {view: its plate's mask} and "captures"
    {(view, rgb): the view's capture in that colour}, each made once per module instead of once per capture."""
    return {"masks": {}, "captures": {}}


class FakeKit:
    """Stand-ins for the Isaac side of probe_look.run, with a fake renderer: each capture shows the current view's
    plate (its projected corners) on a black background, in a colour that follows the lights the probe set. Under the
    sun at the zenith with the sky off the white plate reads K x intensity / pi and the concrete plate ALBEDO times
    that; the test map shows its mark where three's convention puts it and the ramp is brighter on its +v half; the
    box casts no shadow. The dome is right only as a DomeLight turned (90, 0, 0) without reversed columns, whose
    code readings are code_share times the predictions (1 unless a test changes it); every reading under the dome
    scales with the stages' dome intensity (the manifest's calibration); and only the ground setting
    invisibleToSecondaryRays and doNotCastShadows give the hemisphere's shares. events logs the opens, the products
    made and the releases, attached the options of the rgb products made, in order, and sky the intensities set on
    the sky. The masks and captures come from frames, the module's store (the frames fixture)."""
    K = 0.95
    SHAPE = (1080, 1920)

    def __init__(self, manifest, monkeypatch, frames):
        self.manifest, self.events, self.products = manifest, [], 0
        self.masks, self.captures = frames["masks"], frames["captures"]
        self.stage = self.view = self.option = None
        self.state = {}
        self.dome, self.code_share = float(manifest["calibration"]["dome"]), 1.0
        self.attached, self.sky = [], []
        for module, name in ((RF, "open_draw"), (RF, "release"), (RF, "pose_camera"), (A, "attach_rgb_product"),
                             (A, "set_fixed_exposure"), (A, "require_render_settings"), (A, "require_rgb_settings"),
                             (A, "capture_products"), (A, "capture"), (PL, "session_set"), (PL, "set_sun"),
                             (PL, "set_dome"), (PL, "attribute")):
            monkeypatch.setattr(module, name, getattr(self, name))
        monkeypatch.setattr(RF, "versions", lambda isaac: {"python": "3", "numpy": "2", "usd": "0.25.11",
                                                           "isaacsim": isaac["version"], "isaac_build": isaac["build"]})
        # path tracing at 64 samples takes four times the seconds of 16 samples; everything else 0.1 s
        monkeypatch.setattr(A, "seconds", lambda began: 0.4 if (self.option or {}).get("pt_spp") == 64 else 0.1)

    def open_draw(self, app, path, scene_id, first, opened, previous):
        assert scene_id == PL.SCENE_ID
        self.stage = next(name for name, entry in self.manifest["stages"].items() if entry["usd"] == path)
        self.state = {"sky": 1.0, "sun": (50.0, 135.0, 3.4), "dome": ("DomeLight", (90.0, 0.0, 0.0), "two_colour.hdr")}
        if previous is not None:
            self.events.append(("release", previous["render_product"].path))
        self.products += 1
        opened.update(stage=self.stage, camera=types.SimpleNamespace(GetPrim=lambda: "camera"),
                      render_product=types.SimpleNamespace(path=f"/Render/RP_{self.products}"), annotators={},
                      open_s=0.1, attach_s=0.1, warm_up_s=[0.1] * 3, after_reset={"/rtx/post/aa/op": 0})
        self.view = first["key"].split(":", 1)[1]
        self.events.append(("open", self.stage, self.view))
        return opened

    def release(self, product, annotators):
        self.events.append(("release", product.path))
        return 0.01

    def pose_camera(self, cam, record):
        self.view = record["key"].split(":", 1)[1]

    def attach_rgb_product(self, camera_path, option, label_product):
        assert camera_path == RF.CAMERA_PATH
        self.products += 1
        self.option = option
        self.attached.append(option)
        product = types.SimpleNamespace(path=f"/Render/RgbHdr_{self.products}")
        self.events.append(("rgb", option["render_mode"], option["aa_op"], option["pt_spp"]))
        return product, "hdr", {"label": str(label_product.path), "rgb": product.path}

    def set_fixed_exposure(self, prim):
        assert prim == "camera"

    def require_render_settings(self, product):
        return {"carb": {}, "render_product": {"path": product.path, A.AA_ATTR: "none", A.AA_LIMITED_OPS: False}}

    def require_rgb_settings(self, product, option):
        assert option is self.option
        return {"path": product.path, "render_product": {A.RENDER_MODE_ATTR: option["render_mode"]}, "camera": {}}

    def session_set(self, stage, path, values):
        if path == look.SKY_PATH:
            self.state["sky"] = values["inputs:intensity"]
            self.sky.append(values["inputs:intensity"])

    def set_sun(self, stage, el, az, intensity):
        self.state["sun"] = (el, az, intensity)

    def set_dome(self, stage, kind, rotation, texture):
        self.state["dome"] = (kind, tuple(rotation), os.path.basename(texture))

    def attribute(self, stage, path, name):
        if (path, name) == (look.SKY_PATH, "inputs:intensity"):
            return self.state["sky"]
        return "RealTimePathTracing"

    def capture(self, annotators, rt_subframes=1):
        cap = self.capture_products(annotators, None, rt_subframes, False)
        del cap["hdr"]
        return cap

    def capture_products(self, labels, hdr, rt_subframes, dlss_reset):
        view = self.manifest["views"][self.view]
        plate = self.manifest["plates"][view["plate"]]
        if self.view not in self.masks:
            self.masks[self.view] = read_only(PL.convex_mask(self.SHAPE, PL.project(view["pose"], plate["corners"])))
        mask = self.masks[self.view]
        key = (self.view, self.value())             # a view's capture follows from its colour alone
        if key not in self.captures:
            cap = capture(self.SHAPE, [(mask, plate["path"], key[1])])
            if self.view in ("test_map", "ramp"):
                # the mark at u 0 to 0.25 and v 0.75 to 1; the ramp's +v half at u 0.5 to 1
                (u0, u1), (v0, v1), rgb = (((0.0, 0.25), (0.75, 1.0), (0.9, 0.0, 0.0)) if self.view == "test_map"
                                           else ((0.5, 1.0), (0.0, 1.0), (0.5, 0.5, 0.5)))
                part = PL.convex_mask(self.SHAPE, PL.project(view["pose"], [PL.plate_point(plate, u, v) for u, v in (
                    (u0, v0), (u1, v0), (u1, v1), (u0, v1))]))
                cap["hdr"][mask & part, :3] = rgb
            for value in (cap["rgba"], cap["sem"][0], cap["inst"][0], cap["depth"], cap["hdr"]):
                read_only(value)
            self.captures[key] = cap
        return dict(self.captures[key])             # a new dict over the shared read-only arrays

    def value(self):
        el, az, intensity = self.state["sun"]
        sun = self.K * intensity / math.pi if el == 90.0 and self.state["sky"] == 0.0 else 0.3
        if self.view == "white":
            return (sun,) * 3
        if self.view == "concrete":
            return tuple(albedo * sun for albedo in PL.ALBEDO)
        if self.view in ("test_map", "ramp", "box", "textured"):
            return (0.1,) * 3
        kind, rotation, texture = self.state["dome"]
        right = (kind, rotation) == ("DomeLight", (90.0, 0.0, 0.0))
        if self.view in ("up", "down"):
            if not right or texture != "two_colour.hdr":
                return (0.5 * self.dome,) * 3
            return (self.K * self.dome * (1.0 if self.view == "up" else 0.25),) * 3
        if self.view in self.manifest["code"]:
            share = self.code_share if right and texture == "code.hdr" else 0.5
            predictions = self.manifest["predictions"]["code"][self.view]
            return tuple(self.K * self.dome * share * value for value in predictions)
        setting = next(key for key, name in self.manifest["ground_stages"].items() if name == self.stage)
        return (PL.GROUND_EXPECTED[self.view] * self.K * self.dome * (0.4 if setting == "as_is" else 1.0),) * 3


def stand_in_plan(written, tmp_path, monkeypatch, checks):
    manifest, out, _ = written
    monkeypatch.setattr(RF, "isaac_release", lambda: dict(ISAAC))
    plan = PL.load_plan(checks, f"{out}/manifest.json", str(tmp_path / "probe"))
    PL.make_run_folder(plan["folder"])
    return manifest, plan


def read_report(plan):
    with open(f"{plan['folder']}/report.json", encoding="utf-8") as f:
        return json.load(f)


def test_run_check_1_with_stand_ins(written, tmp_path, monkeypatch, capsys, frames):
    manifest, plan = stand_in_plan(written, tmp_path, monkeypatch, "1")
    kit = FakeKit(manifest, monkeypatch, frames)
    PL.run(None, plan, time.perf_counter())
    # the label product alone first, then one rgb product per option, each released before the next; path tracing
    # also at 16 samples
    rgb = [event for event in kit.events if event[0] in ("rgb", "release")]
    assert rgb == [("rgb", "RealTimePathTracing", "none", None), ("release", "/Render/RgbHdr_2"),
                   ("rgb", "RealTimePathTracing", "rtxaa", None), ("release", "/Render/RgbHdr_3"),
                   ("rgb", "PathTracing", "none", 64), ("release", "/Render/RgbHdr_4"),
                   ("rgb", "PathTracing", "none", 16), ("release", "/Render/RgbHdr_5")]
    report = read_report(plan)
    check = report["checks"]["1"]
    assert report["pass"] is True and report["checks_run"] == "1" and list(report["checks"]) == ["1"]
    assert check["reference"]["captures"] == 64 and check["label_reference"]["repeat_equal"] is True
    options = check["options"]
    assert [s["rt_subframes"] for s in options["realtime"]["settings"]] == [1, 8, 32]
    assert all(s["grain"] == 0.0 and s["labels_equal"] for o in options.values() for s in o["settings"])
    assert options["pathtracing"]["available"] is True and options["pathtracing"]["ratio"] == pytest.approx(4.0)
    # the choice is the setting of lowest grain among those whose labels stayed equal, at most MAX_CAPTURE_S per
    # capture; equal grains go to the first option by name and then to the fewest subframes
    eligible = [(s["grain"], name, s["rt_subframes"]) for name, o in options.items() if o.get("available")
                for s in o["settings"] if s["labels_equal"] and s["seconds"] <= PL.MAX_CAPTURE_S]
    choice = check["choice"]
    assert (choice["grain"], choice["option"], choice["rt_subframes"]) == min(eligible)
    assert choice["option"] in A.RGB_OPTIONS and report["rgb_product"] is None
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "PROBE PASS" and any(line.startswith("CHECK 1 PASS rgb options") for line in out)


def test_run_checks_2_to_8_with_stand_ins(written, tmp_path, monkeypatch, capsys, frames):
    monkeypatch.setattr(A, "RGB_PRODUCT", {"option": "dlaa", "rt_subframes": 8})
    manifest, plan = stand_in_plan(written, tmp_path, monkeypatch, "2-8")
    kit = FakeKit(manifest, monkeypatch, frames)
    with pytest.raises(A.Refusal, match="check 7 failed") as stop:
        PL.run(None, plan, time.perf_counter())
    assert stop.value.key is None
    report = read_report(plan)
    assert [(n, c["pass"]) for n, c in report["checks"].items()] == [
        ("2", True), ("3", True), ("4", True), ("5", True), ("6", True), ("7", False), ("8", True)]
    checks = report["checks"]
    assert checks["3"]["k_sun"] == pytest.approx(FakeKit.K, rel=1e-3) and checks["3"]["ratio"] == pytest.approx(0.5,
                                                                                                             rel=1e-3)
    assert checks["4"]["found"] == {"type": "DomeLight", "rotate_xyz": [90.0, 0.0, 0.0], "flip": False,
                                    "k_dome": pytest.approx(FakeKit.K, rel=1e-3)}
    assert checks["5"]["setting"] == "invisibleToSecondaryRays"
    assert checks["6"]["mark"]["nearest"] == "three" and checks["6"]["ramp"]["brighter"] == "high_u"
    assert checks["6"]["albedo"]["albedo"] == pytest.approx(list(PL.ALBEDO), rel=1e-3)
    assert checks["8"]["readings"] == {"'none'/False": checks["8"]["captures"]} and checks["8"]["captures"] > 20
    assert report["rgb_product"]["option"] == "dlaa" and report["stopped"] is None and report["error"] is None
    assert checks["5"]["provisional"] is False and checks["5"]["dome"] == checks["4"]["found"]
    # the stages in order, each open releasing the earlier open's rgb product and then its label product
    opens = [event[1:] for event in kit.events if event[0] == "open"]
    assert opens == [("look", "textured"), ("dome", "up"), ("ground_as_is", "ground_down"),
                     ("ground_invisible", "ground_down"), ("ground_noshadow", "ground_down")]
    assert [o["stage"] for o in report["opens"]] == ["look", "dome", "ground_as_is", "ground_invisible",
                                                     "ground_noshadow"]
    assert all(o["products"]["label"] != o["products"]["rgb"] for o in report["opens"])
    # check 2's diagnostics on its pose: the chosen product with the sky at 0 and then set back, a path-tracing
    # product with the denoiser off, a real-time product at 1 subframe, each released, and the chosen option again
    diagnostics = checks["2"]["diagnostics"]
    assert set(diagnostics) == {"dome_off", "release_chosen_s", "denoiser_off", "realtime", "restored"}
    assert kit.sky[:3] == [0.0, 1.0, 0.0]                   # the diagnostic, set back, then off for checks 3, 6, 7
    assert diagnostics["dome_off"]["sky_intensity"] == 1.0 and diagnostics["dome_off"]["sky_restored"] == 1.0
    chosen = kit.attached[0]
    assert chosen == A.RGB_OPTIONS["dlaa"] and kit.attached[3] is chosen
    assert kit.attached[1] == {**A.RGB_OPTIONS["pathtracing"], "pt_denoiser": False}
    assert kit.attached[2] is A.RGB_OPTIONS["realtime"]
    assert [event for event in kit.events if event[0] in ("rgb", "release")][:7] == [
        ("rgb", "RealTimePathTracing", "rtxaa", None), ("release", "/Render/RgbHdr_2"),
        ("rgb", "PathTracing", "none", 64), ("release", "/Render/RgbHdr_3"),
        ("rgb", "RealTimePathTracing", "none", None), ("release", "/Render/RgbHdr_4"),
        ("rgb", "RealTimePathTracing", "rtxaa", None)]
    for name, subframes in (("dome_off", 8), ("denoiser_off", 1), ("realtime", 1)):
        entry = diagnostics[name]
        assert entry["rt_subframes"] == subframes and len(entry["interior_max_each"]) == PL.DIAG_CAPTURES
        assert entry["last"]["interior"]["max"] == [0.0, 0.0, 0.0] and entry["last"]["background"]["pixels"] > 0
    assert diagnostics["restored"]["products"]["rgb"] == "/Render/RgbHdr_5"
    assert diagnostics["restored"]["rgb_reading"]["render_product"] == {A.RENDER_MODE_ATTR: "RealTimePathTracing"}
    assert checks["2"]["stats"]["interior"]["max"] == [0.0, 0.0, 0.0]
    out = capsys.readouterr().out
    assert "CHECK 7 FAIL sun direction" in out and "PROBE PASS" not in out


def test_check_5_runs_provisionally_with_the_first_two_colour_pass(written, tmp_path, monkeypatch, frames):
    # check 4 finds no candidate: the right orientation passes the two-colour test, but its code readings miss by 8 %;
    # check 5 then runs with that first two-colour pass, marked provisional. The stages' dome intensity is 2 here, so
    # check 5 must expect k_dome x 2 x the hemisphere's shares, as check 4 does
    monkeypatch.setattr(A, "RGB_PRODUCT", {"option": "realtime", "rt_subframes": 1})
    _, plan = stand_in_plan(written, tmp_path, monkeypatch, "2-8")
    plan["manifest"]["calibration"]["dome"] = 2.0          # as if the stages were written at a dome intensity of 2
    kit = FakeKit(plan["manifest"], monkeypatch, frames)
    kit.code_share = 0.92
    candidates = PL.dome_candidates()[:4]                  # the probe's first 4 candidates, to keep the test short
    monkeypatch.setattr(PL, "dome_candidates", lambda: candidates)
    with pytest.raises(A.Refusal, match="checks 4, 7 failed"):
        PL.run(None, plan, time.perf_counter())
    report = read_report(plan)
    four, five = report["checks"]["4"], report["checks"]["5"]
    assert four["pass"] is False and four["found"] is None and four["candidates_tried"] == 4
    # the stand-in's captures are float16, so readings and shares carry its rounding (a relative step of 2^-10)
    assert four["tried"][0]["shares"] == pytest.approx({facing: 0.92 for facing in LS.CODE}, rel=2e-3)
    assert four["first_two_colour_pass"] == {"candidate": 1, "type": "DomeLight", "rotate_xyz": [90.0, 0.0, 0.0],
                                             "flip": False, "k_dome": pytest.approx(FakeKit.K, rel=2e-3)}
    assert five["pass"] is True and five["provisional"] is True and five["dome"] == four["first_two_colour_pass"]
    assert five["setting"] == "invisibleToSecondaryRays" and five["dome_intensity"] == 2.0
    assert five["shares"]["invisibleToSecondaryRays"] == pytest.approx({"ground_down": 1.0, "ground_side": 1.0},
                                                                       rel=2e-3)
    assert [o["stage"] for o in report["opens"]][-3:] == ["ground_as_is", "ground_invisible", "ground_noshadow"]


def test_check_5_is_not_reached_without_a_two_colour_pass(written, tmp_path, monkeypatch, frames):
    monkeypatch.setattr(A, "RGB_PRODUCT", {"option": "realtime", "rt_subframes": 1})
    manifest, plan = stand_in_plan(written, tmp_path, monkeypatch, "2-8")
    kit = FakeKit(manifest, monkeypatch, frames)
    candidates = PL.dome_candidates()[2:4]                 # two DomeLight_1 candidates: no two-colour pass
    monkeypatch.setattr(PL, "dome_candidates", lambda: candidates)
    with pytest.raises(A.Refusal, match="checks 4, 5, 7 failed"):
        PL.run(None, plan, time.perf_counter())
    report = read_report(plan)
    assert report["checks"]["4"]["first_two_colour_pass"] is None
    assert report["checks"]["5"] == {"title": "ground", "pass": False, "reached": False,
                                     "reason": "check 4 found no dome candidate, and no candidate passed its "
                                               "two-colour test"}
    assert [event[1] for event in kit.events if event[0] == "open"] == ["look", "dome"]


def test_run_writes_the_report_when_an_error_stops_it(written, tmp_path, monkeypatch, frames):
    # an error after start() that is not a refusal: report.json keeps the checks reached and names the error, which
    # then passes on (run_session prints its traceback and ends with exit code 1)
    monkeypatch.setattr(A, "RGB_PRODUCT", {"option": "realtime", "rt_subframes": 1})
    manifest, plan = stand_in_plan(written, tmp_path, monkeypatch, "2-8")
    FakeKit(manifest, monkeypatch, frames)
    text = "/World/Lights/Sky: inputs:texture:file could not be set"
    monkeypatch.setattr(PL, "set_dome", lambda stage, kind, rotation, texture: raise_(RuntimeError(text)))
    with pytest.raises(RuntimeError, match="texture:file could not be set") as stop:
        PL.run(None, plan, time.perf_counter())
    assert type(stop.value) is RuntimeError
    report = read_report(plan)
    assert report["error"] == {"type": "RuntimeError", "text": text} and report["stopped"] is None
    assert [(n, c["pass"]) for n, c in report["checks"].items()] == [
        ("2", True), ("3", True), ("4", False), ("5", False), ("6", True), ("7", False), ("8", False)]
    assert all(report["checks"][n] == {"title": PL.TITLES[int(n)], "pass": False, "reached": False}
               for n in ("4", "5"))
    assert report["checks"]["3"]["k_sun"] == pytest.approx(FakeKit.K, rel=1e-3)        # the readings before it
    assert report["opens"][-1]["stage"] == "dome" and report["opens"][-1]["error"] == f"RuntimeError: {text}"


# check 1's handling of the rgb product's own failures, on stand-ins

def stand_in_check_1(written, tmp_path, monkeypatch, frames):
    """(kit, opened, the label reference, the concrete plate's mask, a reference of the textured view) for
    measure_option: the look stage opened on FakeKit without an rgb product, as run_check_1 opens it."""
    manifest, plan = stand_in_plan(written, tmp_path, monkeypatch, "1")
    kit = FakeKit(manifest, monkeypatch, frames)
    opened = PL.open_look_stage(None, plan, "look", "textured", None, None, [])
    labels = A.capture(opened["annotators"])
    mask = PL.prim_mask(labels["inst"], manifest["plates"]["concrete"]["path"])
    reference = {"mapped": look.tone_map(np.full((int(mask.sum()), 3), 0.1), PL.EXPOSURE), "record": {}}
    return kit, opened, labels, mask, reference


def rgb_events(kit):
    return [event for event in kit.events if event[0] in ("rgb", "release")]


def test_a_label_refusal_during_the_16_sample_timing_stops_the_probe(written, tmp_path, monkeypatch, frames):
    # the label product's anti-aliasing refused before a capture of path tracing's product at 16 samples is not the
    # rgb product's failure: it stops the probe with its STOP line, check 1 not reached, instead of making path tracing
    # unavailable
    monkeypatch.setattr(PL, "REFERENCE_CAPTURES", 4)       # fewer reference captures than the probe's 64: shorter
    manifest, plan = stand_in_plan(written, tmp_path, monkeypatch, "1")
    kit = FakeKit(manifest, monkeypatch, frames)
    reason = "render product /Render/RP_1: omni:rtx:post:aa:op reads 'dlss' and omni:rtx:post:aa:limitedOps reads True"

    def label_settings(product):
        if (kit.option or {}).get("pt_spp") == PL.PT_LOW_SPP:
            raise A.Refusal(reason)
        return kit.require_render_settings(product)
    monkeypatch.setattr(A, "require_render_settings", label_settings)
    with pytest.raises(A.Refusal) as stop:
        PL.run(None, plan, time.perf_counter())
    assert type(stop.value) is A.Refusal and stop.value.reason == reason and stop.value.key is None
    report = read_report(plan)
    assert report["checks"]["1"] == {"title": "rgb options", "pass": False, "reached": False}
    assert report["stopped"] == {"key": None, "reason": reason} and report["error"] is None
    assert rgb_events(kit)[-1] == ("rgb", "PathTracing", "none", PL.PT_LOW_SPP)       # stopped at its captures


def test_a_refused_reading_at_16_samples_makes_path_tracing_unavailable(written, tmp_path, monkeypatch, frames):
    kit, opened, labels, mask, reference = stand_in_check_1(written, tmp_path, monkeypatch, frames)
    option = A.RGB_OPTIONS["pathtracing"]
    readings = kit.require_rgb_settings

    def rgb_settings(product, chosen):
        if chosen["pt_spp"] == PL.PT_LOW_SPP:
            raise A.Refusal(f"rgb product {product.path}: omni:rtx:pt:samplesPerPixel reads 64, not 16")
        return readings(product, chosen)
    monkeypatch.setattr(A, "require_rgb_settings", rgb_settings)
    result, _ = PL.measure_option(opened, "pathtracing", option, labels, mask, reference, [])
    result = PL.pt_available(result)
    assert result["available"] is False and "samplesPerPixel reads 64" in result["reason"]
    assert result["reason"].startswith(f"its product at {PL.PT_LOW_SPP} samples read back other settings")
    assert rgb_events(kit) == [("rgb", "PathTracing", "none", 64), ("release", "/Render/RgbHdr_2"),
                               ("rgb", "PathTracing", "none", PL.PT_LOW_SPP), ("release", "/Render/RgbHdr_3")]
    assert "rgb" not in opened and "hdr_annotator" not in opened and opened["option"] is option


def test_an_attach_error_at_16_samples_makes_path_tracing_unavailable(written, tmp_path, monkeypatch, frames):
    kit, opened, labels, mask, reference = stand_in_check_1(written, tmp_path, monkeypatch, frames)
    option = A.RGB_OPTIONS["pathtracing"]
    attach = kit.attach_rgb_product

    def attach_rgb(camera_path, chosen, label_product):
        if chosen["pt_spp"] == PL.PT_LOW_SPP:
            raise RuntimeError("render product /Render/RgbHdr_3: omni:rtx:pt:samplesPerPixel could not be set to 16")
        return attach(camera_path, chosen, label_product)
    monkeypatch.setattr(A, "attach_rgb_product", attach_rgb)
    result, _ = PL.measure_option(opened, "pathtracing", option, labels, mask, reference, [])
    result = PL.pt_available(result)
    assert result["available"] is False and "could not be set to 16" in result["reason"]
    assert result["reason"].startswith(f"its product at {PL.PT_LOW_SPP} samples could not be made")
    assert rgb_events(kit) == [("rgb", "PathTracing", "none", 64), ("release", "/Render/RgbHdr_2")]
    assert "rgb" not in opened and "hdr_annotator" not in opened and opened["option"] is option


def test_a_product_made_before_a_failure_is_released(written, tmp_path, monkeypatch, frames):
    # the rgb product is made, then the camera's exposure cannot be set: the option is unavailable and its product is
    # released, not left rendering beside the next option's
    kit, opened, labels, mask, reference = stand_in_check_1(written, tmp_path, monkeypatch, frames)
    text = "camera /World/Cam: exposure:time could not be set to 1.0"
    monkeypatch.setattr(A, "set_fixed_exposure", lambda prim: raise_(RuntimeError(text)))
    result, kept = PL.measure_option(opened, "dlaa", A.RGB_OPTIONS["dlaa"], labels, mask, reference, [])
    assert result["available"] is False and result["reason"] == f"its rgb product could not be made: {text}"
    assert rgb_events(kit) == [("rgb", "RealTimePathTracing", "rtxaa", None), ("release", "/Render/RgbHdr_2")]
    assert "rgb" not in opened and "hdr_annotator" not in opened and kept is reference


def test_run_records_a_refusal_and_stops_with_it(written, tmp_path, monkeypatch, frames):
    monkeypatch.setattr(A, "RGB_PRODUCT", {"option": "realtime", "rt_subframes": 1})
    manifest, plan = stand_in_plan(written, tmp_path, monkeypatch, "2-8")
    kit = FakeKit(manifest, monkeypatch, frames)

    def refused(product, option):
        raise A.Refusal("rgb product /Render/RgbHdr_2: omni:rtx:rendermode reads 'x'")
    monkeypatch.setattr(A, "require_rgb_settings", refused)
    with pytest.raises(PL.RgbRefusal):
        PL.run(None, plan, time.perf_counter())
    report = read_report(plan)
    assert report["pass"] is False and "rendermode reads 'x'" in report["stopped"]["reason"]
    assert all(report["checks"][n] == {"title": PL.TITLES[int(n)], "pass": False, "reached": False}
               for n in ("2", "3", "4", "5", "6", "7"))
    assert report["checks"]["8"]["pass"] is False and kit.events[0] == ("open", "look", "textured")


def test_main_refuses_checks_2_to_8_without_an_rgb_product_before_start(monkeypatch, tmp_path):
    monkeypatch.setattr(A, "RGB_PRODUCT", None)
    monkeypatch.setattr(A, "run_session", lambda run, config=None: pytest.fail("Isaac Sim was started"))
    monkeypatch.setattr(sys, "argv", ["probe_look.py", "--checks", "2-8"])
    with pytest.raises(SystemExit, match="RGB_PRODUCT is not set"):
        PL.main(["--checks", "2-8"])
    assert sys.argv == ["probe_look.py"]                     # cut before anything else, as render_frames does


def test_make_run_folder_never_reuses_a_folder(tmp_path):
    folder = str(tmp_path / "look_run_1")
    PL.make_run_folder(folder)
    assert os.path.isdir(folder)
    with pytest.raises(FileExistsError, match="rename"):
        PL.make_run_folder(folder)
    PL.write_report(folder, {"a": 1})
    with pytest.raises(FileExistsError):
        PL.write_report(folder, {"a": 2})
