"""Task 8: the scene package as USD (scene_usd); M2 Task 13: its textured materials, the ground setting and the
M2 manifest."""
import hashlib
import importlib.metadata
import json
import os
import platform
import re

import numpy as np
import pytest
from pxr import Usd, UsdGeom, UsdShade, Sdf, Vt

import inset as I
import labels as L
import look
import paths as P
import scene_pkg as S
import scene_usd as U
from conftest import (COL_OBB, NEEDS_SCENE, TEXTURE_TILES, box_vertices, element_record, import_closure,
                      write_package, write_pbr_sets, write_texture_sets)

# the brief's bindings of the base scene: each element role's texture set (app.js materialFor)
BINDINGS = {"column": "concrete", "wall": "concrete", "beam": "beam", "slab": "slab", "stair": "beam", "other": "beam"}
GROUND_FLAGS = ("primvars:invisibleToSecondaryRays", "primvars:doNotCastShadows")    # Task 12's ground settings


def write_small_package(folder, **scene_over):
    """Write small_pkg's package into folder (write_package; scene_over replaces top-level keys): the column (element
    0, storey 1) and the slab (element 1, storey 2) of Task 3's test_load_scene_reads_elements over its 72 vertices,
    and a split slab's part, element_record(2, "slab", 2, 72, 0, 3.45, 3.6) with guid "g1#1"."""
    return write_package(folder, [element_record(0, "column", 1, 0, 36, 0.6, 3.6, obb=COL_OBB),
                                  element_record(1, "slab", 2, 36, 36, 3.45, 3.6),
                                  element_record(2, "slab", 2, 72, 0, 3.45, 3.6, guid="g1#1")],
                         np.concatenate([box_vertices(1, 1, .25, .15, .6, 3.6), box_vertices(5, 5, 5, 5, 3.45, 3.6)]),
                         **scene_over)


def authored(prim, leave_out):
    """{name: value} of prim's authored properties except the names in leave_out: an attribute gives (its value, its
    connections), a relationship its targets."""
    out = {}
    for prop in prim.GetAuthoredProperties():
        if prop.GetName() not in leave_out:
            is_attr = isinstance(prop, Usd.Attribute)
            out[prop.GetName()] = (prop.Get(), prop.GetConnections()) if is_attr else prop.GetTargets()
    return out


def write_roles_package(folder):
    """A package with one element of each role on storey 0, in this order: column, wall, beam, slab, stair and other,
    each a 0.6 x 0.4 x 1 m box (box_vertices) 2 m from the last along x, with an obb about its plan (none for the
    slab)."""
    records, boxes = [], []
    for i, role in enumerate(BINDINGS):
        obb = None if role == "slab" else {"cx": 2.0 * i, "cy": 0.0, "ux": 1.0, "uy": 0.0, "a": 0.3, "b": 0.2}
        records.append(element_record(i, role, 0, 36 * i, 36, 0.0, 1.0, obb=obb))
        boxes.append(box_vertices(2.0 * i, 0.0, 0.3, 0.2, 0.0, 1.0))
    return write_package(folder, records, np.concatenate(boxes))


def posix(path) -> str:
    """The absolute path with forward slashes, as the materials and the manifest name the texture files."""
    return os.path.abspath(path).replace("\\", "/")


def bound(stage, path) -> str:
    """The path of the material bound to the prim at path."""
    return str(UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()[0].GetPath())


def shader(stage, path) -> UsdShade.Shader:
    return UsdShade.Shader(stage.GetPrimAtPath(path))


def source(shader_, name) -> tuple:
    """(the path of the shader that the input name of shader_ connects to, the name of its output)."""
    found = shader_.GetInput(name).GetConnectedSources()[0][0]
    return str(found.source.GetPath()), found.sourceName


def edit_index(textures, change) -> None:
    """Apply change to the content of the textures.json at textures and write it back."""
    with open(textures, encoding="utf-8") as f:
        index = json.load(f)
    change(index)
    with open(textures, "w", encoding="utf-8") as f:
        json.dump(index, f)


@pytest.fixture
def small_pkg(tmp_path):
    """load_scene of write_small_package(tmp_path / "pkg")."""
    return S.load_scene(write_small_package(tmp_path / "pkg"))


@pytest.fixture
def textures(tmp_path):
    """The textures.json of write_texture_sets(tmp_path / "textures"): Task 10's sets with tiny maps."""
    return write_texture_sets(tmp_path / "textures")


@pytest.fixture
def pbr(tmp_path):
    """The pbr.json of write_pbr_sets(tmp_path / "pbr"): the realistic look's maps that the base reads, tiny."""
    return write_pbr_sets(tmp_path / "pbr")


@pytest.fixture
def small_usd(small_pkg, tmp_path, textures, pbr):
    """The manifest of write_scene_usd(small_pkg, tmp_path / "usd", textures, pbr)."""
    return U.write_scene_usd(small_pkg, str(tmp_path / "usd"), textures, pbr)


def test_stage_settings(small_usd):
    # fixtures: small_pkg = load_scene of a package with element_record(0, "column", 1, 0, 36, 0.6, 3.6, obb=COL_OBB),
    # element_record(1, "slab", 2, 36, 36, 3.45, 3.6) and a split-slab part element_record(2, "slab", 2, 72, 0, 3.45,
    # 3.6) with guid "g1#1", over the vertices of Task 3's test_load_scene_reads_elements;
    # small_usd = write_scene_usd(small_pkg, tmp folder)
    stage = Usd.Stage.Open(small_usd["usd"])
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0 and UsdGeom.GetStageUpAxis(stage) == "Z"
    assert str(stage.GetDefaultPrim().GetPath()) == "/World"

def test_element_mesh(small_usd, small_pkg):
    stage = Usd.Stage.Open(small_usd["usd"])         # held: a prim of a released stage is invalid
    prim = stage.GetPrimAtPath("/World/Building/Storey_1/E0000")
    mesh = UsdGeom.Mesh(prim)
    assert np.allclose(np.array(mesh.GetPointsAttr().Get()), I.inset_element(small_pkg, small_pkg.elements[0])[0], atol=1e-5)
    assert list(mesh.GetFaceVertexCountsAttr().Get()) == [3] * 12 and list(mesh.GetFaceVertexIndicesAttr().Get()) == list(range(36))
    assert mesh.GetNormalsInterpolation() == "faceVarying" and mesh.GetDoubleSidedAttr().Get() is True
    assert mesh.GetSubdivisionSchemeAttr().Get() == "none"
    assert prim.GetAttribute("cmp:id").Get() == 0 and prim.GetAttribute("cmp:role").Get() == "column"
    assert U.class_label(prim) == ["column"]
    assert "SemanticsLabelsAPI:class" in prim.GetMetadata("apiSchemas").GetAddedOrExplicitItems()

def test_zero_count_part_skipped(small_usd):
    assert small_usd["skipped"] == [2]

def test_ground_and_path_values(small_usd):
    stage = Usd.Stage.Open(small_usd["usd"])         # held: a prim of a released stage is invalid
    prim = stage.GetPrimAtPath(U.GROUND_PATH)
    pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get())
    assert np.allclose(pts[:, 2], -0.05) and np.isclose(np.ptp(pts[:, 0]), 700.0) and U.class_label(prim) == ["ground"]
    assert small_usd["path_value"][U.GROUND_PATH] == 0 and small_usd["path_value"]["/World/Building/Storey_1/E0000"] == 1

def test_manifest_records_inputs(small_usd, small_pkg):
    assert small_usd["scene_sha256"] == small_pkg.sha256 and small_usd["tie_step_m"] == 0.0002
    for key in ("usd", "usd_flat"):
        with open(small_usd[key], "rb") as f:
            assert small_usd[key + "_sha256"] == hashlib.sha256(f.read()).hexdigest()
    assert [e["inset_m"] for e in small_usd["elements"]] == [L.inset_of_role("column"), 0.0]

def test_flat_copy_has_original_points(small_usd, small_pkg):
    flat, inset = Usd.Stage.Open(small_usd["usd_flat"]), Usd.Stage.Open(small_usd["usd"])
    assert [str(p.GetPath()) for p in flat.Traverse()] == [str(p.GetPath()) for p in inset.Traverse()]
    mesh = UsdGeom.Mesh(flat.GetPrimAtPath("/World/Building/Storey_1/E0000"))
    assert np.allclose(np.array(mesh.GetPointsAttr().Get()), S.element_vertices(small_pkg, small_pkg.elements[0])[:, :3], atol=1e-5)
    assert U.class_label(mesh.GetPrim()) == ["column"] and mesh.GetPrim().GetAttribute("cmp:insetM").Get() == 0.0

@NEEDS_SCENE
def test_real_scene_usd(tmp_path, textures, pbr):
    man = U.write_scene_usd(S.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID)), str(tmp_path / "usd"), textures,
                            pbr)
    assert man["counts"]["elements"] == 934 and man["counts"]["triangles"] == 19484
    assert man["counts"]["by_class"] == {"slab": 7, "beam": 435, "column": 329, "wall": 40, "stair": 123}


def test_texture_colour_spaces(small_usd, textures):
    # M2 Task 13: one material per texture set; each reads its colour map as sRGB and its roughness and normal maps
    # raw, from the PNG files beside textures.json, and its UsdTransform2d scales st (metres) by 1 / the set's tile, in
    # both copies of the base scene
    folder = os.path.dirname(textures)
    with open(textures, encoding="utf-8") as f:
        sets = json.load(f)["sets"]
    assert {s["set"]: s["tile_m"] for s in sets} == TEXTURE_TILES          # every set of Task 10's bake
    for usd in (small_usd["usd"], small_usd["usd_flat"]):
        stage = Usd.Stage.Open(usd)
        assert [p.GetName() for p in stage.GetPrimAtPath(U.LOOKS_PATH).GetChildren()] == [
            *(s["set"] for s in sets), "slab_dirt_0", "slab_dirt_1", "slab_dirt_2"]   # M3 Task 11, late round 2
        for s in sets:
            path = U.material_path(s["set"])
            assert path == f"/World/Looks/{s['set']}"
            for name, kind, space in (("Colour", "map", "sRGB"), ("Rough", "rough", "raw"),
                                      ("Normal", "normal", "raw")):
                texture = shader(stage, f"{path}/{name}")
                assert texture.GetIdAttr().Get() == "UsdUVTexture", (usd, path, name)
                assert texture.GetInput("sourceColorSpace").Get() == space, (usd, path, name)
                assert texture.GetInput("file").Get().path == posix(os.path.join(folder, s["maps"][kind]["png"]))
            scale = shader(stage, f"{path}/Transform").GetInput("scale").Get()
            assert tuple(scale) == pytest.approx((1 / s["tile_m"], 1 / s["tile_m"]), rel=1e-7), (usd, path)


def test_base_bindings(tmp_path, textures, pbr, monkeypatch):
    # M2 Task 13: column and wall bodies bind concrete, beams beam, slabs slab, stairs and other elements beam, and
    # the ground soil; the ground's st is (x - cx + 350, y - cy + 350) in metres; it carries the primvar of
    # CALIBRATION["ground"] (invisibleToSecondaryRays since Task 12's run 3), and none for "as_is"; both copies alike
    pkg = S.load_scene(write_roles_package(tmp_path / "pkg"))
    assert look.CALIBRATION["ground"] == "invisibleToSecondaryRays"
    for setting, flags in (("invisibleToSecondaryRays", {"primvars:invisibleToSecondaryRays": True}), ("as_is", {}),
                           ("doNotCastShadows", {"primvars:doNotCastShadows": True})):
        monkeypatch.setitem(look.CALIBRATION, "ground", setting)
        man = U.write_scene_usd(pkg, str(tmp_path / setting), textures, pbr)
        assert man["calibration"]["ground"] == setting
        for usd in (man["usd"], man["usd_flat"]):
            stage = Usd.Stage.Open(usd)
            for el in pkg.elements:
                assert bound(stage, U.element_path(el)) == f"/World/Looks/{BINDINGS[el.role]}", (usd, el.role)
            ground = stage.GetPrimAtPath(U.GROUND_PATH)
            assert bound(stage, U.GROUND_PATH) == "/World/Looks/soil"
            st = UsdGeom.PrimvarsAPI(ground).GetPrimvar("st")
            assert st.GetInterpolation() == "faceVarying" and st.GetTypeName() == Sdf.ValueTypeNames.TexCoord2fArray
            pts = np.array(ground.GetAttribute("points").Get(), dtype=np.float64)
            uv = np.array(st.Get(), dtype=np.float64)
            assert np.allclose(uv, pts[:, :2] - man["ground"]["centre"] + 350.0, rtol=0, atol=1e-4)
            assert sorted({tuple(v) for v in uv.tolist()}) == [(0, 0), (0, 700), (700, 0), (700, 700)]
            found = {a.GetName(): a.Get() for a in ground.GetAttributes() if a.GetName() in GROUND_FLAGS}
            assert found == flags, (usd, setting)
            for name in flags:
                primvar = UsdGeom.PrimvarsAPI(ground).GetPrimvar(name.split(":", 1)[1])
                assert primvar.GetInterpolation() == "constant"
                assert primvar.GetTypeName() == Sdf.ValueTypeNames.Bool


# Beyond the brief's list: the rest of the USD content (world attributes, the material network, the element record,
# the storey Xforms, the ground quad and its height rule), the flat copy's other properties, the manifest file, the
# refusals of the textures and to overwrite, main, apply_class_label against the schema API, and every element of the
# real scene.

def test_world_attributes(small_usd, small_pkg):
    stage = Usd.Stage.Open(small_usd["usd"])
    world = stage.GetPrimAtPath("/World")
    assert world.GetAttribute("cmp:sceneId").Get() == small_pkg.scene_id == "pkg"
    assert world.GetAttribute("cmp:sceneSha256").Get() == small_pkg.sha256["scene.json"]
    assert stage.GetPrimAtPath(U.LOOKS_PATH).GetTypeName() == "Scope"


def test_material_network(small_usd, textures):
    # M2 Task 13: each material is a UsdPreviewSurface (metallic workflow) whose diffuseColor reads the colour map's
    # rgb at the scale (1, 1, 1, 1) of a white colour multiplier, roughness the roughness map's r channel, normal the
    # normal map mapped to -1 to 1, and metallic the set's metalness; st comes from the primvar st through the
    # transform; the maps repeat; nothing under /World/Looks, nor /World, carries a label
    stage = Usd.Stage.Open(small_usd["usd"])
    for name in TEXTURE_TILES:
        path = U.material_path(name)
        material = UsdShade.Material(stage.GetPrimAtPath(path))
        surface = material.ComputeSurfaceSource()[0]
        assert str(surface.GetPath()) == f"{path}/Surface" and surface.GetIdAttr().Get() == "UsdPreviewSurface"
        assert source(surface, "diffuseColor") == (f"{path}/Colour", "rgb")
        assert source(surface, "roughness") == (f"{path}/Rough", "r")
        assert source(surface, "normal") == (f"{path}/Normal", "rgb")
        assert surface.GetInput("metallic").Get() == pytest.approx({"steel": 0.08, "rebar": 0.12}.get(name, 0.0))
        assert not surface.GetInput("useSpecularWorkflow")                    # unauthored: the metallic workflow
        reader = shader(stage, f"{path}/Reader")
        assert reader.GetIdAttr().Get() == "UsdPrimvarReader_float2" and reader.GetInput("varname").Get() == "st"
        transform = shader(stage, f"{path}/Transform")
        assert transform.GetIdAttr().Get() == "UsdTransform2d"
        assert source(transform, "in") == (f"{path}/Reader", "result")
        for texture in ("Colour", "Rough", "Normal"):
            node = shader(stage, f"{path}/{texture}")
            assert source(node, "st") == (f"{path}/Transform", "result")
            assert (node.GetInput("wrapS").Get(), node.GetInput("wrapT").Get()) == ("repeat", "repeat")
        colour, normal = shader(stage, f"{path}/Colour"), shader(stage, f"{path}/Normal")
        assert tuple(colour.GetInput("scale").Get()) == (1, 1, 1, 1) and not colour.GetInput("bias")
        assert not shader(stage, f"{path}/Rough").GetInput("scale") and not shader(stage, f"{path}/Rough").GetInput(
            "bias")
        assert tuple(normal.GetInput("scale").Get()) == (2, 2, 2, 1)
        assert tuple(normal.GetInput("bias").Get()) == (-1, -1, -1, 0)
    for prim in [stage.GetPrimAtPath("/World"), *Usd.PrimRange(stage.GetPrimAtPath(U.LOOKS_PATH))]:
        assert U.class_label(prim) == [] and not any(name.startswith("SemanticsLabelsAPI")
                                                     for name in prim.GetAppliedSchemas()), prim.GetPath()


@pytest.mark.parametrize("change", ["colour map raw", "roughness map sRGB", "normal map sRGB", "a set missing",
                                    "a map missing", "a PNG changed", "a PNG missing", "tile 0", "not json"])
def test_textures_are_checked_before_anything_is_written(small_pkg, tmp_path, textures, pbr, change):
    # M2 Task 13: a textures.json whose maps do not have the colour spaces of the materials, that lacks a set that
    # look.MATERIALS names or a map of a set, whose PNG differs from its sha256_png or is missing, with a tile that is
    # not positive or that is not JSON stops write_scene_usd with ValueError (FileNotFoundError for the missing PNG)
    # before it writes
    folder = os.path.dirname(textures)
    if change == "colour map raw":
        edit_index(textures, lambda index: index["sets"][0]["maps"]["map"].update(colour_space="raw"))
    elif change == "roughness map sRGB":
        edit_index(textures, lambda index: index["sets"][3]["maps"]["rough"].update(colour_space="sRGB"))
    elif change == "normal map sRGB":
        edit_index(textures, lambda index: index["sets"][8]["maps"]["normal"].update(colour_space="sRGB"))
    elif change == "a set missing":
        edit_index(textures, lambda index: index["sets"].pop(6))                    # steel
    elif change == "a map missing":
        edit_index(textures, lambda index: index["sets"][2]["maps"].pop("normal"))
    elif change == "a PNG changed":
        with open(os.path.join(folder, "rebar_rough.png"), "ab") as f:
            f.write(b"\n")
    elif change == "a PNG missing":
        os.rename(os.path.join(folder, "soil_map.png"), os.path.join(folder, "soil_map.png.moved"))
    elif change == "tile 0":
        edit_index(textures, lambda index: index["sets"][1].update(tile_m=0))
    else:
        with open(textures, "w", encoding="utf-8") as f:
            f.write("{")
    with pytest.raises(FileNotFoundError if change == "a PNG missing" else ValueError):
        U.write_scene_usd(small_pkg, str(tmp_path / "usd"), textures, pbr)
    assert not os.path.exists(tmp_path / "usd")


def test_apply_ground_setting():
    # M2 Task 13: the primvar of each ground setting of look.GROUND_PRIMVARS (constant, bool, true), none for "as_is",
    # and a ValueError naming the settings for any other
    stage = Usd.Stage.CreateInMemory()
    for setting, flags in (("as_is", {}), ("invisibleToSecondaryRays", {"primvars:invisibleToSecondaryRays": True}),
                           ("doNotCastShadows", {"primvars:doNotCastShadows": True})):
        prim = stage.DefinePrim(f"/{setting}", "Mesh")
        U.apply_ground_setting(prim, setting)
        assert {a.GetName(): a.Get() for a in prim.GetAuthoredAttributes()} == flags, setting
    with pytest.raises(ValueError, match="invisibleToSecondaryRays"):
        U.apply_ground_setting(stage.DefinePrim("/other", "Mesh"), "invisible")
    assert stage.GetPrimAtPath("/other").GetAuthoredAttributes() == []

def test_code_files_cover_the_imports():
    # M2 Task 13: the manifest's code hashes scene_usd.py and every scripts/isaac module that it imports, directly or
    # through another module
    closure = import_closure("scene_usd.py")
    assert len(U.CODE_FILES) == len(set(U.CODE_FILES)) and set(U.CODE_FILES) == closure == {
        "scene_usd.py", "inset.py", "scene_pkg.py", "labels.py", "look.py", "jsnum.py", "paths.py"}

def test_element_prims_carry_the_package_record(small_usd, small_pkg):
    stage = Usd.Stage.Open(small_usd["usd"])
    storeys = stage.GetPrimAtPath("/World/Building").GetChildren()
    assert [(p.GetName(), p.GetTypeName()) for p in storeys] == [("Storey_1", "Xform"), ("Storey_2", "Xform")]
    assert [p.GetName() for p in storeys[1].GetChildren()] == ["E0001"]          # the split part gets no prim
    prim = stage.GetPrimAtPath("/World/Building/Storey_1/E0000")
    keys = ("id", "guid", "ifc", "role", "storey", "z0", "z1", "insetM")
    assert [prim.GetAttribute("cmp:" + k).Get() for k in keys] == [0, "g0", "IfcColumn", "column", 1, 0.6, 3.6, 0.0002]
    t = Sdf.ValueTypeNames
    assert [prim.GetAttribute("cmp:" + k).GetTypeName() for k in keys] == [t.Int, t.String, t.String, t.Token, t.Int,
                                                                           t.Double, t.Double, t.Double]
    mesh, rows = UsdGeom.Mesh(prim), S.element_vertices(small_pkg, small_pkg.elements[0])
    pts = np.array(mesh.GetPointsAttr().Get())
    assert np.array_equal(pts, I.inset_element(small_pkg, small_pkg.elements[0])[0].astype(np.float32))
    assert np.array_equal(np.array(mesh.GetExtentAttr().Get()), [pts.min(axis=0), pts.max(axis=0)])
    assert np.array_equal(np.array(mesh.GetNormalsAttr().Get()), rows[:, 3:6])
    st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    assert np.array_equal(np.array(st.Get()), rows[:, 6:8]) and st.GetInterpolation() == "faceVarying"
    assert st.GetTypeName() == t.TexCoord2fArray and mesh.GetOrientationAttr().Get() == "rightHanded"

def test_flat_copy_differs_only_in_points_extent_and_inset(small_usd, small_pkg):
    flat, inset = Usd.Stage.Open(small_usd["usd_flat"]), Usd.Stage.Open(small_usd["usd"])
    assert (UsdGeom.GetStageMetersPerUnit(flat), UsdGeom.GetStageUpAxis(flat), str(flat.GetDefaultPrim().GetPath())) \
        == (1.0, "Z", "/World")
    differ = ("points", "extent", "cmp:insetM")
    for prim in inset.Traverse():
        other = flat.GetPrimAtPath(prim.GetPath())
        assert (prim.GetTypeName(), prim.GetAppliedSchemas()) == (other.GetTypeName(), other.GetAppliedSchemas())
        assert authored(prim, differ) == authored(other, differ), prim.GetPath()
    path = "/World/Building/Storey_1/E0000"
    moved = (np.array(UsdGeom.Mesh(inset.GetPrimAtPath(path)).GetPointsAttr().Get(), float)
             - np.array(UsdGeom.Mesh(flat.GetPrimAtPath(path)).GetPointsAttr().Get(), float))
    normals = S.element_vertices(small_pkg, small_pkg.elements[0])[:, 3:6].astype(float)
    assert np.allclose(np.einsum("ij,ij->i", moved, normals), -L.inset_of_role("column"), rtol=0, atol=5e-7)
    for path in ("/World/Building/Storey_2/E0001", U.GROUND_PATH):          # a slab and the ground are not inset
        points = [stage.GetPrimAtPath(path).GetAttribute("points").Get() for stage in (inset, flat)]
        assert points[0] == points[1], path

def test_ground_quad(small_usd):
    stage = Usd.Stage.Open(small_usd["usd"])
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(U.GROUND_PATH))
    p = np.array(mesh.GetPointsAttr().Get(), float).reshape(2, 3, 3)
    assert list(mesh.GetFaceVertexCountsAttr().Get()) == [3, 3]
    assert list(mesh.GetFaceVertexIndicesAttr().Get()) == list(range(6))
    assert np.allclose(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2], 700.0 ** 2)   # counter-clockwise, +z
    assert sorted({tuple(xy) for xy in p.reshape(6, 3)[:, :2]}) == [(-345, -345), (-345, 355), (355, -345), (355, 355)]
    assert np.array_equal(np.array(mesh.GetNormalsAttr().Get()), np.tile(np.float32([0, 0, 1]), (6, 1)))
    assert mesh.GetNormalsInterpolation() == "faceVarying" and mesh.GetDoubleSidedAttr().Get() is True
    assert mesh.GetSubdivisionSchemeAttr().Get() == "none" and mesh.GetOrientationAttr().Get() == "rightHanded"

@pytest.mark.parametrize("storeys, z", [
    ([], -0.05),                                           # no storey record: 0 in place of floor_top
    ([{"index": 0}], -0.05),                               # no floor_top
    ([{"index": 0, "floor_top": None}], -0.05),            # null, as Number(null) || 0
    ([{"index": 0, "floor_top": 0.6}], -0.05),             # above the 0 level: min(0, 0.6) is 0
    ([{"index": 0, "floor_top": -3.0}], -3.05)])           # below it
def test_ground_height_follows_app_js(tmp_path, textures, pbr, storeys, z):
    man = U.write_scene_usd(S.load_scene(write_small_package(tmp_path / "pkg", storeys=storeys)), str(tmp_path / "usd"),
                            textures, pbr)
    stage = Usd.Stage.Open(man["usd"])
    pts = np.array(UsdGeom.Mesh(stage.GetPrimAtPath(U.GROUND_PATH)).GetPointsAttr().Get())
    assert man["ground"]["z"] == pytest.approx(z, rel=0, abs=1e-12)
    assert np.array_equal(pts[:, 2], np.full(6, z, np.float32))

def test_manifest_file_and_records(small_usd, tmp_path, textures):
    folder = tmp_path / "usd"
    assert sorted(os.listdir(folder)) == ["manifest.json", "scene.usdc", "scene_flat.usdc"]
    with open(folder / "manifest.json", encoding="utf-8") as f:
        assert json.load(f) == small_usd
    # M2 Task 13: the manifest key order, with the code hashes, textures.json, the calibration and the versions last
    assert list(small_usd) == ["scene_id", "scene_sha256", "usd", "usd_sha256", "usd_flat", "usd_flat_sha256",
                               "usd_version", "tie_step_m", "tiers", "elements", "skipped", "ground", "path_value",
                               "counts", "code", "textures", "pbr", "looks", "dirt_materials", "calibration",
                               "versions"]          # M3 Task 11: the looks' three (late round 2: no floor subsets)
    assert small_usd["code"] == P.code_hashes(*U.CODE_FILES)
    with open(textures, "rb") as f:
        assert small_usd["textures"] == {"path": posix(textures), "sha256": hashlib.sha256(f.read()).hexdigest()}
    assert small_usd["calibration"] == {key: list(value) if isinstance(value, tuple) else value
                                        for key, value in look.CALIBRATION.items()}
    assert small_usd["calibration"]["dome_rotate_xyz"] == [90.0, 0.0, 0.0]
    assert small_usd["versions"] == {"python": platform.python_version(), "numpy": np.__version__,
                                     "usd-core": importlib.metadata.version("usd-core")}
    assert os.path.isabs(small_usd["usd"]) and os.path.samefile(small_usd["usd"], folder / "scene.usdc")
    assert os.path.isabs(small_usd["usd_flat"]) and os.path.samefile(small_usd["usd_flat"], folder / "scene_flat.usdc")
    assert small_usd["scene_id"] == "pkg" and small_usd["tiers"] == L.TIE_TIER
    assert tuple(int(v) for v in small_usd["usd_version"].split(".")) == Usd.GetVersion()
    assert small_usd["elements"] == [
        {"id": 0, "path": "/World/Building/Storey_1/E0000", "role": "column", "class": "column", "storey": 1,
         "inset_m": 0.0002},
        {"id": 1, "path": "/World/Building/Storey_2/E0001", "role": "slab", "class": "slab", "storey": 2,
         "inset_m": 0.0}]
    assert small_usd["ground"] == {"path": "/World/Ground", "z": -0.05, "centre": [5.0, 5.0], "size": 700.0}
    assert small_usd["path_value"] == {"/World/Building/Storey_1/E0000": 1, "/World/Building/Storey_2/E0001": 2,
                                       "/World/Ground": 0}
    assert all(type(v) is int for v in small_usd["path_value"].values())
    assert small_usd["counts"] == {"elements": 2, "triangles": 24, "by_class": {"slab": 1, "column": 1},
                                   "materials": 12}       # late round 2: the texture sets and three dirt levels
    assert list(small_usd["counts"]["by_class"]) == ["slab", "column"]            # in class code order

def test_existing_outputs_are_never_overwritten(small_pkg, tmp_path, textures, pbr):
    folder = tmp_path / "usd"
    folder.mkdir()
    (folder / "manifest.json").write_bytes(b"old")
    with pytest.raises(FileExistsError):
        U.write_scene_usd(small_pkg, str(folder), textures, pbr)
    assert os.listdir(folder) == ["manifest.json"] and (folder / "manifest.json").read_bytes() == b"old"

def test_out_dir_outside_the_read_guard_is_refused_first(small_pkg, tmp_path, textures, pbr, monkeypatch):
    monkeypatch.setattr(P, "_PYTEST_ROOT", str(tmp_path / "elsewhere"))     # tmp_path is no longer a readable place
    with pytest.raises(PermissionError):
        U.write_scene_usd(small_pkg, str(tmp_path / "usd"), textures, pbr)
    assert not os.path.exists(tmp_path / "usd")

def test_a_readable_out_dir_that_is_not_writable_gets_nothing(small_pkg, tmp_path, textures, pbr, monkeypatch):
    # M2 Task 1: the folder and the USD files pass the write guard (until then the folder and both USD files were made
    # before write_new refused the manifest); M2 Task 13: before textures.json is read
    monkeypatch.setattr(P, "SCENES_DIR", str(tmp_path / "scenes"))         # a scene package's place: read, not written
    monkeypatch.setattr(P, "_PYTEST_ROOT", str(tmp_path / "elsewhere"))     # tmp_path is no longer a place to write
    out = tmp_path / "scenes" / P.SCENE_ID / "usd"
    assert P.check_allowed(str(out / "scene.usdc"))
    with pytest.raises(PermissionError, match="outside the places this tool may write"):
        U.write_scene_usd(small_pkg, str(out), textures, pbr)
    assert not os.path.exists(tmp_path / "scenes")

def test_a_file_made_after_the_check_is_not_overwritten(small_pkg, tmp_path, textures, pbr, monkeypatch):
    folder, build = tmp_path / "usd", U._stage

    def build_then_race(*args):                           # scene.usdc appears after write_scene_usd's check
        (folder / "scene.usdc").write_bytes(b"other")
        return build(*args)

    monkeypatch.setattr(U, "_stage", build_then_race)
    with pytest.raises(FileExistsError):                  # each file is created exclusively
        U.write_scene_usd(small_pkg, str(folder), textures, pbr)
    assert os.listdir(folder) == ["scene.usdc"] and (folder / "scene.usdc").read_bytes() == b"other"

def main_places(tmp_path, monkeypatch) -> str:
    """Point paths.SCENES_DIR, OUT_DIR (made, for LOG.md) and ISX_OUT at tmp_path, write the small package s1 into
    SCENES_DIR, the textures (write_texture_sets) into ISX_OUT/m2/textures and the realistic look's maps
    (write_pbr_sets) into ISX_OUT/m3/pbr, where main reads them; returns textures.json's path."""
    monkeypatch.setattr(P, "SCENES_DIR", str(tmp_path / "scenes"))
    monkeypatch.setattr(P, "OUT_DIR", str(tmp_path / "out"))
    monkeypatch.setattr(P, "ISX_OUT", str(tmp_path / "isx"))
    write_small_package(tmp_path / "scenes" / "s1")
    os.makedirs(tmp_path / "out")
    os.makedirs(tmp_path / "isx" / "m2")
    write_pbr_sets(tmp_path / "isx" / "m3" / "pbr")
    return write_texture_sets(tmp_path / "isx" / "m2" / "textures")

def test_main_writes_the_scene_folder_once(tmp_path, monkeypatch, capsys):
    # M2 Task 13, M3 Task 1: by default into ISX_OUT/m3/scene/<scene> with the textures of ISX_OUT/m2/textures
    textures = main_places(tmp_path, monkeypatch)
    (tmp_path / "isx" / "m3" / "scene" / "s0").mkdir(parents=True)
    with pytest.raises(FileExistsError):                  # the folder is checked first: package s0 does not exist
        U.main(["--scene", "s0"])
    with pytest.raises(SystemExit):                       # one folder name, no path
        U.main(["--scene", "../s1"])
    capsys.readouterr()
    U.main(["--scene", "s1"])
    line = capsys.readouterr().out
    folder = tmp_path / "isx" / "m3" / "scene" / "s1"
    man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert man["textures"]["path"] == posix(textures)
    assert line == (f"2 elements, 24 triangles, ground 2, 12 materials, usd {man['usd_sha256'][:16]}, "
                    f"flat {man['usd_flat_sha256'][:16]}\n")
    assert man["pbr"]["path"] == posix(tmp_path / "isx" / "m3" / "pbr" / "pbr.json")             # M3 Task 11
    log = (tmp_path / "out" / "LOG.md").read_text(encoding="utf-8").splitlines()
    assert len(log) == 1 and re.fullmatch(
        r"\d{4}-\d\d-\d\d \d\d:\d\d The base scene USD \(scene_usd\.py\) of the scene package s1 was written to "
        + re.escape(f"{posix(folder)} with 2 elements of 24 triangles, a ground of 2 triangles and 12 materials in "
                    f"two looks, the browser look from the texture sets of {posix(textures)} and the realistic look "
                    f"from {man['pbr']['path']}, and the ground carried the primvar "
                    f"invisibleToSecondaryRays. Its record is {posix(folder / 'manifest.json')}; the sha256 of "
                    f"scene.usdc began with {man['usd_sha256'][:16]} and that of scene_flat.usdc with "
                    f"{man['usd_flat_sha256'][:16]}."), log[0])
    before = {name: (folder / name).read_bytes() for name in os.listdir(folder)}
    with pytest.raises(FileExistsError) as err:
        U.main(["--scene", "s1"])
    assert str(err.value) == P.rename_text(posix(folder))
    assert {name: (folder / name).read_bytes() for name in os.listdir(folder)} == before
    assert (tmp_path / "out" / "LOG.md").read_text(encoding="utf-8").splitlines() == log
    assert not os.path.exists(tmp_path / "out" / "scenes")              # M1's place is left alone

def test_main_takes_out(tmp_path, monkeypatch, capsys):
    # M2 Task 13: --out names the folder (the brief's D:/isaac/out/m2/scene/<scene>); an existing one stops the run with
    # the rename instruction before anything is read; a ground setting of "as_is" is logged as no primvar
    main_places(tmp_path, monkeypatch)
    out = tmp_path / "isx" / "elsewhere" / "s1"
    U.main(["--scene", "s1", "--out", str(out)])
    assert sorted(os.listdir(out)) == ["manifest.json", "scene.usdc", "scene_flat.usdc"]
    with pytest.raises(FileExistsError) as err:
        U.main(["--scene", "s1", "--out", str(out)])
    assert str(err.value) == P.rename_text(posix(out))
    monkeypatch.setitem(look.CALIBRATION, "ground", "as_is")
    capsys.readouterr()
    U.main(["--scene", "s1", "--out", str(tmp_path / "isx" / "as_is")])
    log = (tmp_path / "out" / "LOG.md").read_text(encoding="utf-8").splitlines()
    assert len(log) == 2 and "and the ground carried no primvar." in log[1]

def test_apply_class_label_matches_the_schema_api():
    from pxr import UsdSemantics                          # the schema API, for comparison only
    stage = Usd.Stage.CreateInMemory()
    mine, ref = stage.DefinePrim("/A", "Mesh"), stage.DefinePrim("/B", "Mesh")
    U.apply_class_label(mine, "beam")
    UsdSemantics.LabelsAPI.Apply(ref, "class").CreateLabelsAttr().Set(["beam"])

    def spec_of(path):
        spec = stage.GetRootLayer().GetPrimAtPath(path)
        attr = spec.attributes["semantics:labels:class"]
        return spec.GetInfo("apiSchemas"), attr.typeName, attr.custom, attr.variability, attr.default

    assert spec_of("/A") == spec_of("/B") and spec_of("/A")[4] == Vt.TokenArray(["beam"])
    assert U.class_label(mine) == ["beam"] and type(U.class_label(mine)) is list       # a Vt.TokenArray equals a list
    assert U.class_label(stage.DefinePrim("/C", "Mesh")) == []
    with pytest.raises(ValueError):                       # not a class name of labels.CLASSES
        U.apply_class_label(stage.DefinePrim("/D", "Mesh"), "beams")

@NEEDS_SCENE
def test_real_scene_points_labels_and_records(tmp_path, textures, pbr):
    pkg = S.load_scene(os.path.join(P.SCENES_DIR, P.SCENE_ID))
    man = U.write_scene_usd(pkg, str(tmp_path / "usd"), textures, pbr)
    inset, flat = Usd.Stage.Open(man["usd"]), Usd.Stage.Open(man["usd_flat"])
    for el in pkg.elements:
        path = U.element_path(el)
        prim = inset.GetPrimAtPath(path)
        assert np.array_equal(np.array(prim.GetAttribute("points").Get()),
                              I.inset_element(pkg, el)[0].astype(np.float32)), el.id
        assert np.array_equal(np.array(flat.GetPrimAtPath(path).GetAttribute("points").Get()),
                              S.element_vertices(pkg, el)[:, :3]), el.id
        assert U.class_label(prim) == [L.class_of_role(el.role)], el.id
        assert bound(inset, path) == f"/World/Looks/{BINDINGS[el.role]}", el.id          # M2 Task 13
    assert [e["inset_m"] for e in man["elements"]] == [I.element_eps(el) for el in pkg.elements]
    assert all(e["inset_m"] == L.inset_of_role(e["role"]) for e in man["elements"])     # no cap binds in this scene
    assert man["ground"] == {"path": U.GROUND_PATH, "z": -0.05, "centre": [38.0, 32.5], "size": 700.0}
    slabs = [el for el in pkg.elements if el.role == "slab" and el.count]
    assert slabs and sorted(man["path_value"].values()) == list(range(935))       # late round 2: no subsets
    assert man["skipped"] == [] and "floor_subsets" not in man


# M3 Task 11: the looks (a variant set "look" on /World/Looks: "browser", M2's materials, the base's selection, and
# "realistic", Task 10's maps), whole slabs (late round 2) and the M3 manifest

DIRT = ("slab_dirt_0", "slab_dirt_1", "slab_dirt_2")
UNAUTHORED = ("opacity", "opacityThreshold", "displacement", "emissiveColor", "occlusion", "useSpecularWorkflow")


def network(stage, path) -> dict:
    """{prim path relative to path: {property: (value, connection paths relative to path)}} of every prim of the
    material at path as composed, its own outputs included."""
    out = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
        rel = str(prim.GetPath()).replace(path, "", 1)
        props = {}
        for attr in prim.GetAttributes():
            if not attr.HasAuthoredValue() and not attr.GetConnections():
                continue
            value = attr.Get()
            if isinstance(value, Sdf.AssetPath):
                value = value.path
            props[attr.GetName()] = (value, [str(c).replace(path, "", 1) for c in attr.GetConnections()])
        out[rel] = (prim.GetTypeName(), props)
    return out


def select(stage, value) -> None:
    """Select the look value in stage's session layer."""
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath(U.LOOKS_PATH).GetVariantSets().GetVariantSet(U.LOOK_SET).SetVariantSelection(value)


def realistic_of(index) -> list:
    """(material name, record key, wear) of every material of the realistic look: whole slabs at v0 (the clean
    trowelled slab), the other texture sets at v1, the dirt levels at v0 to v2 (late round 2)."""
    return ([(name, index["realistic"][name], "v0" if name == "slab" else "v1") for name in TEXTURE_TILES]
            + [(name, index["realistic"][name], f"v{k}") for k, name in enumerate(DIRT)])


def test_browser_look_equals_m2(small_usd, textures):
    # under the selection "browser" each base material's composed shader inputs, connections and file paths equal
    # those of define_material written outside a variant on a reference stage, and the dirt levels compose the slab
    # set's network
    loaded = U.load_textures(textures)
    ref = Usd.Stage.CreateInMemory()
    for name, texture_set in loaded["sets"].items():
        U.define_material(ref, U.material_path(name), texture_set, look.material(name))
    for usd in (small_usd["usd"], small_usd["usd_flat"]):
        stage = Usd.Stage.Open(usd)
        vset = stage.GetPrimAtPath(U.LOOKS_PATH).GetVariantSets().GetVariantSet(U.LOOK_SET)
        assert vset.GetVariantSelection() == "browser" and vset.GetVariantNames() == ["browser", "realistic"]
        for name in loaded["sets"]:
            assert network(stage, U.material_path(name)) == network(ref, U.material_path(name)), (usd, name)
        for name in DIRT:
            assert network(stage, U.material_path(name)) == network(ref, U.material_path("slab")), (usd, name)


def test_realistic_look(small_usd, pbr):
    # under "realistic": diffuseColor from the colour PNG (sRGB, scale 1), roughness, clearcoat, metallic and
    # clearcoatRoughness from the packed PNG's r, g, b and a (raw, the record's packed scale), normal from the normal
    # PNG (M2's scale and bias), st through the reader and 1 / tile, the record's ior and non-visual names on the
    # Material, no opacity, displacement, emissive colour or occlusion; whole slabs the trowelled record at v0, the
    # walls and columns the formed one (late round 2)
    index = U.load_pbr(pbr)
    assert index["realistic"]["slab"] == "slab_trowelled" and index["realistic"]["concrete"] == "concrete_aged"
    assert "slab_top" not in index["realistic"]
    for usd in (small_usd["usd"], small_usd["usd_flat"]):
        stage = Usd.Stage.Open(usd)
        select(stage, "realistic")
        for name, key, wear in realistic_of(index):
            path, rec = U.material_path(name), index["records"][key]
            family = rec["family"]
            material = UsdShade.Material(stage.GetPrimAtPath(path))
            surface = material.ComputeSurfaceSource()[0]
            assert str(surface.GetPath()) == f"{path}/Surface" and surface.GetIdAttr().Get() == "UsdPreviewSurface"
            for input_name, node, output in (("diffuseColor", "Colour", "rgb"), ("roughness", "Packed", "r"),
                                             ("clearcoat", "Packed", "g"), ("metallic", "Packed", "b"),
                                             ("clearcoatRoughness", "Packed", "a"), ("normal", "Normal", "rgb")):
                assert source(surface, input_name) == (f"{path}/{node}", output), (name, input_name)
            for node, map_name, kind, space in (("Colour", key, "colour", "sRGB"), ("Packed", family, "packed", "raw"),
                                                ("Normal", family, "normal", "raw")):
                texture = shader(stage, f"{path}/{node}")
                assert texture.GetInput("file").Get().path == index["maps"][(map_name, wear, kind)]["file"], name
                assert texture.GetInput("sourceColorSpace").Get() == space
                assert source(texture, "st") == (f"{path}/Transform", "result")
            assert tuple(shader(stage, f"{path}/Colour").GetInput("scale").Get()) == (1, 1, 1, 1)
            assert tuple(shader(stage, f"{path}/Packed").GetInput("scale").Get()) == pytest.approx(
                tuple(index["scales"][key][wear]), rel=1e-7)
            normal = shader(stage, f"{path}/Normal")
            assert tuple(normal.GetInput("scale").Get()) == (2, 2, 2, 1)
            assert tuple(normal.GetInput("bias").Get()) == (-1, -1, -1, 0)
            tile = index["maps"][(key, wear, "colour")]["tile_m"]
            assert tuple(shader(stage, f"{path}/Transform").GetInput("scale").Get()) == pytest.approx(
                (1 / tile, 1 / tile), rel=1e-7)
            assert surface.GetInput("ior").Get() == pytest.approx(rec["ior"], rel=1e-7)
            for missing in UNAUTHORED:
                assert not surface.GetInput(missing), (name, missing)
            prim = material.GetPrim()
            base, coating, attributes = rec["nonvisual"]
            assert prim.GetAttribute("omni:simready:nonvisual:base").Get() == base
            assert prim.GetAttribute("omni:simready:nonvisual:coating").Get() == coating
            assert list(prim.GetAttribute("omni:simready:nonvisual:attributes").Get()) == (attributes or ["none"])
            assert prim.GetAttribute("omni:simready:nonvisual:base").GetTypeName() == Sdf.ValueTypeNames.Token


def test_look_variant_across_layers(small_usd):
    # an in-memory root layer sublayering a written base adds a material inside /World/Looks's look variant; one
    # session-layer selection switches the base's and the added material, neither has an input outside a variant,
    # and the layer that look_edit wrote holds no "look" selection
    root = Sdf.Layer.CreateAnonymous()
    root.subLayerPaths.append(small_usd["usd"])
    stage = Usd.Stage.Open(root)
    colours = {"browser": (0.1, 0.2, 0.3), "realistic": (0.4, 0.5, 0.6)}
    for value, colour in colours.items():
        with U.look_edit(stage, U.LOOKS_PATH, value):
            U.define_flat(stage, "/World/Looks/added", colour, 0.5, 0.0)
    spec = root.GetPrimAtPath(U.LOOKS_PATH)
    assert spec is not None and U.LOOK_SET not in spec.variantSelections
    assert root.GetPrimAtPath("/World/Looks/added") is None                 # no spec outside the variants
    base = Sdf.Layer.FindOrOpen(small_usd["usd"])
    assert base.GetPrimAtPath("/World/Looks").variantSelections[U.LOOK_SET] == "browser"
    assert base.GetPrimAtPath("/World/Looks/concrete") is None
    assert base.GetPrimAtPath("/World/Looks/slab_dirt_0") is None
    vset = stage.GetPrimAtPath(U.LOOKS_PATH).GetVariantSets().GetVariantSet(U.LOOK_SET)
    assert vset.GetVariantSelection() == "browser"
    for value, colour in colours.items():
        select(stage, value)
        added = UsdShade.Material(stage.GetPrimAtPath("/World/Looks/added")).ComputeSurfaceSource()[0]
        assert tuple(added.GetInput("diffuseColor").Get()) == pytest.approx(colour)
        assert added.GetInput("roughness").Get() == 0.5 and added.GetInput("metallic").Get() == 0.0
        concrete = stage.GetPrimAtPath("/World/Looks/concrete")
        assert bool(concrete.GetChild("Rough")) == (value == "browser")
        assert bool(concrete.GetChild("Packed")) == (value == "realistic")
    with pytest.raises(ValueError):
        with U.look_edit(stage, U.LOOKS_PATH, "measured"):
            pass


def test_whole_slabs(small_usd, small_pkg):
    # late round 2: a slab mesh holds no GeomSubset (a live rebinding of one left whole slabs without labels in
    # Isaac Sim 6.2, Task 13) and binds /World/Looks/slab whole; nothing names the subset any more
    seen = 0
    for usd in (small_usd["usd"], small_usd["usd_flat"]):
        stage = Usd.Stage.Open(usd)
        for el in small_pkg.elements:
            if not el.count:
                continue
            prim = stage.GetPrimAtPath(U.element_path(el))
            assert not [child for child in prim.GetChildren() if child.IsA(UsdGeom.Subset)], el.id
            if el.role == "slab":
                assert bound(stage, U.element_path(el)) == "/World/Looks/slab" and U.class_label(prim) == ["slab"]
                seen += 1
    assert seen == 2
    assert not [name for name in ("FLOOR_SUBSET", "SLAB_TOP", "floor_faces") if hasattr(U, name)]
    assert not [path for path in small_usd["path_value"] if path.endswith("/floor_top")]


def test_base_m3_manifest(small_usd, textures, pbr):
    # fields, forward slashes, both index sha256 values, CODE_FILES equal to the import closure, and
    # import_closure("scene_usd.py") M2's set
    assert small_usd["looks"] == {"path": "/World/Looks", "set": "look", "values": ["browser", "realistic"],
                                  "default": "browser"}
    for key, index in (("textures", textures), ("pbr", pbr)):
        with open(index, "rb") as f:
            assert small_usd[key] == {"path": posix(index), "sha256": hashlib.sha256(f.read()).hexdigest()}
    assert small_usd["dirt_materials"] == [f"/World/Looks/{name}" for name in DIRT]
    assert "floor_subsets" not in small_usd

    def strings(value):
        if isinstance(value, dict):
            for k, v in value.items():
                yield k
                yield from strings(v)
        elif isinstance(value, list):
            for v in value:
                yield from strings(v)
        elif isinstance(value, str):
            yield value
    assert not [text for text in strings(small_usd) if "\\" in text]
    assert set(U.CODE_FILES) == import_closure("scene_usd.py") == {
        "scene_usd.py", "inset.py", "scene_pkg.py", "labels.py", "look.py", "jsnum.py", "paths.py"}


def rewrite(path, change) -> None:
    """Apply change to the JSON content of the file at path and write it back."""
    with open(path, encoding="utf-8") as f:
        index = json.load(f)
    change(index)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(index, f)


@pytest.mark.parametrize("change", ["a malformed set entry", "a repeated set", "a PNG changed"])
def test_load_textures_refusals(textures, change):
    # minor 220: a set entry that is no record and a set named twice are ValueErrors, as is a PNG that is not its
    # sha256
    if change == "a malformed set entry":
        rewrite(textures, lambda index: index["sets"].append(["concrete"]))
    elif change == "a repeated set":
        rewrite(textures, lambda index: index["sets"].append(dict(index["sets"][0])))
    else:
        with open(os.path.join(os.path.dirname(textures), "concrete_map.png"), "ab") as f:
            f.write(b"\n")
    with pytest.raises(ValueError):
        U.load_textures(textures)


@pytest.mark.parametrize("change", ["a malformed set entry", "a repeated set", "a PNG changed", "a code hash",
                                    "a module gone", "a colour map raw", "a packed map sRGB", "no records", "tile 0",
                                    "a wear level", "not json", "a needed map missing"])
def test_load_pbr_refusals(small_pkg, tmp_path, textures, pbr, change):
    # load_pbr refuses a set entry that is no record, a set named twice, a PNG that is not its sha256, a code hash
    # that is not today's file (or names no file), a colour space other than its kind's, a missing record table, a
    # tile that is not positive, an unknown wear level and a file that is not JSON; write_scene_usd also refuses a
    # bake that lacks a map the base reads; nothing is written
    folder = os.path.dirname(pbr)
    first = {"a colour map raw": "colour", "a packed map sRGB": "packed"}
    if change == "a malformed set entry":
        rewrite(pbr, lambda index: index["sets"].append("slab_v0_colour.png"))
    elif change == "a repeated set":
        rewrite(pbr, lambda index: index["sets"].append(dict(index["sets"][0])))
    elif change == "a PNG changed":
        with open(os.path.join(folder, "concrete_aged_v1_colour.png"), "ab") as f:
            f.write(b"\n")
    elif change == "a code hash":
        rewrite(pbr, lambda index: index["code"].update({"pbr.py": "0" * 16}))
    elif change == "a module gone":
        rewrite(pbr, lambda index: index["code"].update({"gone.py": "0" * 16}))
    elif change in first:
        def flip(index):
            entry = next(s for s in index["sets"] if s["kind"] == first[change])
            entry["colour_space"] = "raw" if first[change] == "colour" else "sRGB"
        rewrite(pbr, flip)
    elif change == "no records":
        rewrite(pbr, lambda index: index.pop("records"))
    elif change == "tile 0":
        rewrite(pbr, lambda index: index["sets"][0].update(tile_m=0))
    elif change == "a wear level":
        rewrite(pbr, lambda index: index["sets"][0].update(wear="v3"))
    elif change == "not json":
        with open(pbr, "w", encoding="utf-8") as f:
            f.write("{")
    else:
        rewrite(pbr, lambda index: index.update(sets=[s for s in index["sets"]
                                                      if (s["name"], s["wear"]) != ("slab", "v0")]))
    if change != "a needed map missing":
        with pytest.raises(ValueError):
            U.load_pbr(pbr)
    with pytest.raises(ValueError):
        U.write_scene_usd(small_pkg, str(tmp_path / "usd"), textures, pbr)
    assert not os.path.exists(tmp_path / "usd")
