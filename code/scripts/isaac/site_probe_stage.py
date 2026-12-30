"""The stage of the site content probe's material check (M3 Task 13), written in the project environment:

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/site_probe_stage.py

It writes OUT_DIR (or --out), D:/isaac/out/m3/probe/site_stage/, and stops with the rename instruction (paths.rename_text)
when the folder exists, before it reads or writes anything else; stage.usda by scene_usd.export_new and manifest.json
last by paths.write_new. Each record of RECORDS lies twice, as two flat square plates facing +z, labelled "slab"
(scene_usd.apply_class_label) and far apart: the realistic plate (scene_usd.define_pbr with the record's v0 maps and
packed scale from pbr.json, through scene_usd.load_pbr) and its twin, which reads the same colour map (sRGB, st in
metres through a UsdTransform2d of 1 / its tile) through a UsdPreviewSurface free of specular reflection
(useSpecularWorkflow 1, specularColor 0, roughness 1), as look_probe_stage.py's plates on which M2's light was
calibrated. A plate's side is the least whole number of its colour map's tiles that reaches MIN_PLATE_M, so that it
shows whole tiles and its mean colour is the map's. /World carries cmp:sceneId SCENE_ID; the lights are
look.author_lights' sun at SUN, the zenith, on every plate's normal, and no dome. Each plate and each twin has a view:
the camera VIEW_SCALE plate sides from its centre, VIEW_OFF_DEG off its normal (the mirror direction of the sun on the
normal), looking at the centre, so that the whole plate lies in the image.

write_probe_stage(out_dir, pbr_json) -> dict writes both files and returns the manifest: {"scene_id", "usd",
"usd_sha256", "pbr" {"path", "sha256"}, "sun" [elevation, azimuth], "plates" [{"record", "path", "twin_path",
"material", "twin_material", "colour_map", "tile_m", "size_m", "centre", "twin_centre", "colour_mean" (the v0 colour
map's mean_linear as pbr.json records it), "roughness", "ior", "packed_scale", "view" {"pose", "twin_pose" (camera.py's
poses), "off_mirror_deg", "distance"}}], "calibration", "code", "versions"}. FileExistsError with the rename
instruction when out_dir exists, scene_usd.load_pbr's refusals and a ValueError for a record, v0 map or packed scale
that pbr.json lacks, before anything is written. main(argv) takes --out and --pbr. The module imports pxr, numpy, look,
paths and scene_usd.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import math
import os
import platform

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

import look
import paths
import scene_usd

OUT_DIR = f"{paths.ISX_OUT}/m3/probe/site_stage"
PBR_JSON = f"{paths.ISX_OUT}/m3/pbr/pbr.json"
SCENE_ID = "site_probe"
# the trowelled slab, formed concrete, RAL 5005 paint, denim, the fluorescent cone orange and kraft
RECORDS = ("slab_trowelled", "concrete_aged", "paint_ral_5005", "denim", "cone_fl_orange", "kraft")
MIN_PLATE_M = 2.0                              # a plate's side is the least whole number of tiles reaching this
SPACING_M = 16.0                               # between plates, and between a plate and its twin
SUN = (90.0, 0.0)                              # the zenith: on every plate's normal
VIEW_OFF_DEG = 40.0                            # the camera off the mirror direction (within 30 to 45 deg)
VIEW_SCALE = 2.0                               # the camera's distance from a plate's centre, in plate sides
STAGE_NAME, MANIFEST_NAME = "stage.usda", "manifest.json"
PLATES_PATH, LOOKS_PATH = "/World/Plates", "/World/Looks"
# site_probe_stage.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("site_probe_stage.py", "look.py", "jsnum.py", "paths.py", "scene_usd.py", "inset.py", "labels.py",
              "scene_pkg.py")


def view_pose(position, forward) -> dict:
    """camera.py's pose of a camera at position looking along forward (yaw from x towards y, positive pitch looking
    down), as look_probe_stage.view_pose."""
    f = np.asarray(forward, dtype=np.float64) / np.linalg.norm(forward)
    x, y, z = (float(c) for c in position)
    return {"x": x, "y": y, "z": z, "yaw_deg": math.degrees(math.atan2(f[1], f[0])),
            "pitch_deg": math.degrees(math.asin(-f[2])), "roll_deg": 0.0}


def plate_size(tile: float) -> float:
    """The side of a plate whose colour map repeats every tile metres: the least whole number of tiles that reaches
    MIN_PLATE_M."""
    return tile * max(1, math.ceil(MIN_PLATE_M / tile - 1e-9))


def _plate_mesh(stage: Usd.Stage, path: str, centre, size: float, material: UsdShade.Material) -> None:
    """A flat square of side size at centre facing +z, counter-clockwise from above, normals and st (metres from its
    first corner) per vertex, doubleSided, the material bound and the class label "slab"."""
    t = Sdf.ValueTypeNames
    h = size / 2
    cx, cy = centre
    pts = np.array([(cx - h, cy - h, 0.0), (cx + h, cy - h, 0.0), (cx + h, cy + h, 0.0), (cx - h, cy + h, 0.0)],
                   dtype=np.float32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (4, 1))))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([pts.min(axis=0), pts.max(axis=0)])))
    st = np.array([(0.0, 0.0), (size, 0.0), (size, size), (0.0, size)], dtype=np.float32)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", t.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        Vt.Vec2fArray.FromNumpy(st))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    scene_usd.apply_class_label(mesh.GetPrim(), "slab")


def _twin(stage: Usd.Stage, path: str, colour_map: str, tile: float) -> UsdShade.Material:
    """The specular-free material at path that reads colour_map (sRGB) through st / tile."""
    t = Sdf.ValueTypeNames
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("useSpecularWorkflow", t.Int).Set(1)
    surface.CreateInput("specularColor", t.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    surface.CreateInput("roughness", t.Float).Set(1.0)
    reader = UsdShade.Shader.Define(stage, f"{path}/Reader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", t.String).Set("st")
    transform = UsdShade.Shader.Define(stage, f"{path}/Transform")
    transform.CreateIdAttr("UsdTransform2d")
    transform.CreateInput("in", t.Float2).ConnectToSource(reader.CreateOutput("result", t.Float2))
    transform.CreateInput("scale", t.Float2).Set(Gf.Vec2f(1.0 / tile, 1.0 / tile))
    colour = UsdShade.Shader.Define(stage, f"{path}/Colour")
    colour.CreateIdAttr("UsdUVTexture")
    colour.CreateInput("file", t.Asset).Set(Sdf.AssetPath(colour_map))
    colour.CreateInput("st", t.Float2).ConnectToSource(transform.CreateOutput("result", t.Float2))
    for wrap in ("wrapS", "wrapT"):
        colour.CreateInput(wrap, t.Token).Set("repeat")
    colour.CreateInput("sourceColorSpace", t.Token).Set("sRGB")
    surface.CreateInput("diffuseColor", t.Color3f).ConnectToSource(colour.CreateOutput("rgb", t.Float3))
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", t.Token))
    return material


def _view(centre, size: float) -> dict:
    """The pose of the camera VIEW_SCALE x size from centre (on the ground plane), VIEW_OFF_DEG off the +z normal
    towards -x, looking at centre."""
    off = math.radians(VIEW_OFF_DEG)
    direction = np.array([-math.sin(off), 0.0, math.cos(off)])
    return view_pose(np.array([centre[0], centre[1], 0.0]) + VIEW_SCALE * size * direction, -direction)


def write_probe_stage(out_dir: str, pbr_json: str) -> dict:
    """Write the probe stage and its manifest into the new folder out_dir (module docstring) and return the manifest."""
    folder = os.path.abspath(out_dir)
    stage_path, manifest_path = (os.path.join(folder, name) for name in (STAGE_NAME, MANIFEST_NAME))
    for path in (stage_path, manifest_path):
        paths.check_allowed(paths.check_writable(path))
    if os.path.lexists(out_dir):
        raise FileExistsError(paths.rename_text(out_dir))
    index = scene_usd.load_pbr(pbr_json)
    means = {(s.get("name"), s.get("wear"), s.get("kind")): s.get("mean_linear")
             for s in paths.read_json(pbr_json)["sets"]}
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, scene_usd.WORLD_PATH).GetPrim()
    stage.SetDefaultPrim(world)
    world.CreateAttribute("cmp:sceneId", Sdf.ValueTypeNames.String).Set(SCENE_ID)
    UsdGeom.Scope.Define(stage, LOOKS_PATH)
    UsdGeom.Xform.Define(stage, PLATES_PATH)
    plates = []
    for i, key in enumerate(RECORDS):
        record = index["records"].get(key)
        family = (record or {}).get("family")
        maps = {kind: index["maps"].get((name, "v0", kind))
                for kind, name in (("colour", key), ("packed", family), ("normal", family))}
        scale = (index["scales"].get(key) or {}).get("v0")
        if record is None or None in maps.values() or scale is None:
            raise ValueError(f"{pbr_json}: no record, v0 map or packed scale of {key!r}")
        tile = maps["colour"]["tile_m"]
        size = plate_size(tile)
        material = scene_usd.define_pbr(stage, f"{LOOKS_PATH}/{key}", record,
                                        {"colour": maps["colour"]["file"], "packed": maps["packed"]["file"],
                                         "normal": maps["normal"]["file"], "tile_m": tile}, tuple(scale))
        twin = _twin(stage, f"{LOOKS_PATH}/{key}_twin", maps["colour"]["file"], tile)
        centre, twin_centre = (i * SPACING_M, 0.0), (i * SPACING_M, SPACING_M)
        _plate_mesh(stage, f"{PLATES_PATH}/{key}", centre, size, material)
        _plate_mesh(stage, f"{PLATES_PATH}/{key}_twin", twin_centre, size, twin)
        plates.append({"record": key, "path": f"{PLATES_PATH}/{key}", "twin_path": f"{PLATES_PATH}/{key}_twin",
                       "material": f"{LOOKS_PATH}/{key}", "twin_material": f"{LOOKS_PATH}/{key}_twin",
                       "colour_map": maps["colour"]["file"], "tile_m": tile, "size_m": size,
                       "centre": list(centre), "twin_centre": list(twin_centre),
                       "colour_mean": means.get((key, "v0", "colour")), "roughness": record["roughness"],
                       "ior": record["ior"], "packed_scale": list(scale),
                       "view": {"pose": _view(centre, size), "twin_pose": _view(twin_centre, size),
                                "off_mirror_deg": VIEW_OFF_DEG, "distance": VIEW_SCALE * size}})
    look.author_lights(stage, SUN[0], SUN[1], "", sun=True, dome=False)
    paths.make_folder(folder)
    scene_usd.export_new(stage, stage_path)
    manifest = {"scene_id": SCENE_ID, "usd": paths.posix(stage_path),
                "usd_sha256": paths.sha256(paths.read_bytes(stage_path)),
                "pbr": {"path": index["path"], "sha256": index["sha256"]}, "sun": list(SUN), "plates": plates,
                "calibration": look.calibration_record(), "code": paths.code_hashes(*CODE_FILES),
                "versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "usd-core": importlib.metadata.version("usd-core")}}
    paths.write_new(manifest_path, paths.json_bytes(manifest))
    return manifest


def main(argv: list[str] | None = None) -> None:
    """Write the probe stage into --out (default OUT_DIR) from --pbr (default PBR_JSON) and print one line; SystemExit
    with the rename instruction when --out exists, before anything is read."""
    ap = argparse.ArgumentParser(description="Write the site content probe's stage of material plates.")
    ap.add_argument("--out", default=OUT_DIR, help="a new folder (default D:/isaac/out/m3/probe/site_stage)")
    ap.add_argument("--pbr", default=PBR_JSON, help="the realistic look's pbr.json")
    args = ap.parse_args(argv)
    if os.path.lexists(paths.check_writable(args.out)):
        raise SystemExit(paths.rename_text(args.out))
    manifest = write_probe_stage(args.out, args.pbr)
    print(f"wrote {len(manifest['plates'])} plates and their twins to {manifest['usd']}")


if __name__ == "__main__":
    main()
