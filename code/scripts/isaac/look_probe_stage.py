"""The stages of the look probe (M2 Task 12): small USD stages, dome textures and test maps for probe_look.py, written
in the project environment.

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/look_probe_stage.py

It writes OUT_DIR, D:/isaac/out/m2/probe/look_stage/, and stops with the rename instruction (paths.rename_text) when the
folder exists, before it reads or writes anything else. Every file is created new: the textures with paths.write_new,
the stages with scene_usd.export_new, and manifest.json last. The stages are never opened again here.

Every plate is a quad Mesh (doubleSided, normals and the primvar st per vertex) with a class label and a
UsdPreviewSurface free of specular reflection (useSpecularWorkflow 1, specularColor (0, 0, 0), roughness 1). A plate
lies in the plane of its axes u and v, which carry its st, and faces u x v; its corners run counter-clockwise seen from
that side. Each stage has /World (cmp:sceneId SCENE_ID, metersPerUnit 1, upAxis Z) and look.author_lights' lights:
- look.usda: the white plate, the concrete plate (the concrete colour map of Task 10's textures, st in metres through a
  UsdTransform2d of scale 1 / its tile, 2.4 m, on a plate of 2 x 2 tiles), the test-map plate (mark_map: grey with one
  red corner block at image row 0 and column 0), the ramp plate (white, with the normal map of ramp_map), and a 1 m
  box turned BOX_YAW_DEG on a white plate; all of them lie flat, facing +z, far apart. Its lights are the sun at
  LOOK_SUN and a dome with sky.hdr, look.dome_texture of that sun.
- dome.usda: an up-facing and a down-facing white plate and four vertical white plates facing +x, -x, +y and -y, apart
  and none in front of another; a dome with two_colour.hdr and no sun.
- ground_<setting>.usda for each ground setting of GROUND_SETTINGS: a GROUND_SIZE_M ground plane at z 0 with the soil
  colour map (st in metres, x + 350 and y + 350, through scale 1 / its tile) and the setting's primvar (none for
  "as_is"), a down-facing and a vertical white plate 2 m above it; a dome with two_colour.hdr and no sun.
The dome textures are float32 lat-long images, written as Radiance .hdr with cv2 after cv2.cvtColor from RGB to BGR
(row 0 at the top), as Task 13 writes dome.hdr: two_colour.hdr (TWO_COLOUR: the upper half 1.0, the lower half 0.25),
code.hdr (the azimuth code: four quadrants of CODE's values, each centred on a vertical plate's facing, by
look.dome_texture's column rule), code_reversed.hdr (the same columns reversed) and sky.hdr. Radiance's shared exponent
and 8-bit mantissas hold the values of two_colour.hdr, code.hdr and code_reversed.hdr exactly, and those of sky.hdr
to within a mantissa step.

views() gives each measurement's camera pose (camera.py's {x, y, z, yaw_deg, pitch_deg, roll_deg}) and its plate. The
views of the plates whose colour the probe compares with a number look along the plate's normal from its front, so the
camera stays within 30 degrees of the normal from every point of the plate; the sun lies on the normal of the white and
the concrete plates when the probe sets it at the zenith.

manifest.json holds the stages and textures with their sha256, the plates, the box, the ground, the views, the dome
values and the plate readings that look.dome_texture's column rule predicts under each dome texture (predict, from the
written files as decoded), the concrete map's mean linear albedo, the calibration the stages were written with, the code
hashes of CODE_FILES and the tool versions. The module imports pxr, cv2, numpy, look, paths and scene_usd (for its
label, ground setting and export helpers).
"""
from __future__ import annotations

import argparse
import math
import os
import platform

import cv2
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

import look
import paths
import scene_usd

OUT_DIR = f"{paths.ISX_OUT}/m2/probe/look_stage"
TEXTURES_DIR = f"{paths.ISX_OUT}/m2/textures"      # Task 10's bake: textures.json and the PNG maps
# look_probe_stage.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("look_probe_stage.py", "look.py", "jsnum.py", "paths.py", "scene_usd.py", "inset.py", "labels.py",
              "scene_pkg.py")
SCENE_ID = "look_probe"                         # /World's cmp:sceneId in every stage of the probe
LOOK_SUN = (50.0, 135.0)                        # the look stage's sun (elevation, azimuth): white, intensity 3.4
DOME_WIDTH = 1024                               # the dome textures: DOME_WIDTH x DOME_WIDTH / 2
TWO_COLOUR = (1.0, 0.25)                        # the two-colour dome: upper half, lower half
# the azimuth code: the value of the quadrant centred on each vertical plate's facing, and that facing's azimuth. The
# values differ by small steps: RTX's UsdPreviewSurface is not Lambertian at grazing angles, so a plate whose
# neighbour quadrant were much brighter than its own would take a visible part of its reading from that neighbour
CODE = {"plus_x": 1.0, "minus_y": 2.0, "minus_x": 3.0, "plus_y": 4.0}
FACING_AZIMUTH = {"plus_x": 90.0, "minus_y": 0.0, "minus_x": -90.0, "plus_y": 180.0}
MAP_N = 256                                     # the test map and the ramp map: MAP_N x MAP_N RGB
MARK_N = 64                                     # the test map's red block: rows and columns 0 to MARK_N - 1
GREY, RED = (128, 128, 128), (255, 0, 0)        # the test map's sRGB bytes
RAMP_TILT = 0.5                                 # the ramp's normals lean along v: -RAMP_TILT at u 0, +RAMP_TILT at u 1
BOX_YAW_DEG = 30.0                              # the box's turn about z, so that its shadow has one far corner
GROUND_SIZE_M = 700.0
GROUND_SETTINGS = tuple(look.GROUND_PRIMVARS)   # the ground settings, each with its primvar in look.GROUND_PRIMVARS
GROUND_STAGE = {"as_is": "ground_as_is", "invisibleToSecondaryRays": "ground_invisible",
                "doNotCastShadows": "ground_noshadow"}
STAGES = ("look", "dome", *GROUND_STAGE.values())
LOOKS_PATH, PLATES_PATH, BOX_PATH, GROUND_PATH = "/World/Looks", "/World/Plates", "/World/Box", "/World/Ground"
X, Y, Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
NX, NY = (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)
# the plates: the stage (or "ground" for every ground stage), the centre, the axes u and v (the plate faces u x v), the
# size along u and v (m), the material, the class label and the st mode ("unit": 0 to 1 along each axis; "metres")
PLATES = {
    "white": {"stage": "look", "centre": (0.0, 0.0, 0.0), "u": X, "v": Y, "size": (2.0, 2.0), "material": "white",
              "label": "slab", "st": "unit"},
    "concrete": {"stage": "look", "centre": (20.0, 0.0, 0.0), "u": X, "v": Y, "size": (4.8, 4.8),
                 "material": "concrete", "label": "slab", "st": "metres"},
    "test_map": {"stage": "look", "centre": (40.0, 0.0, 0.0), "u": X, "v": Y, "size": (2.0, 2.0),
                 "material": "test_map", "label": "slab", "st": "unit"},
    "ramp": {"stage": "look", "centre": (60.0, 0.0, 0.0), "u": X, "v": Y, "size": (2.0, 2.0), "material": "ramp",
             "label": "slab", "st": "unit"},
    "shadow": {"stage": "look", "centre": (0.0, 30.0, 0.0), "u": X, "v": Y, "size": (6.0, 6.0), "material": "white",
               "label": "slab", "st": "unit"},
    "up": {"stage": "dome", "centre": (0.0, 0.0, 0.0), "u": X, "v": Y, "size": (2.0, 2.0), "material": "white",
           "label": "slab", "st": "unit"},
    "down": {"stage": "dome", "centre": (30.0, 30.0, 0.0), "u": X, "v": NY, "size": (2.0, 2.0), "material": "white",
             "label": "slab", "st": "unit"},
    "plus_x": {"stage": "dome", "centre": (60.0, 0.0, 0.0), "u": Y, "v": Z, "size": (2.0, 2.0), "material": "white",
               "label": "wall", "st": "unit"},
    "minus_x": {"stage": "dome", "centre": (-60.0, 0.0, 0.0), "u": NY, "v": Z, "size": (2.0, 2.0),
                "material": "white", "label": "wall", "st": "unit"},
    "plus_y": {"stage": "dome", "centre": (0.0, 60.0, 0.0), "u": NX, "v": Z, "size": (2.0, 2.0), "material": "white",
               "label": "wall", "st": "unit"},
    "minus_y": {"stage": "dome", "centre": (0.0, -60.0, 0.0), "u": X, "v": Z, "size": (2.0, 2.0),
                "material": "white", "label": "wall", "st": "unit"},
    "ground_down": {"stage": "ground", "centre": (0.0, 0.0, 2.0), "u": X, "v": NY, "size": (1.0, 1.0),
                    "material": "white", "label": "slab", "st": "unit"},
    "ground_side": {"stage": "ground", "centre": (10.0, 0.0, 2.0), "u": Y, "v": Z, "size": (1.0, 1.0),
                    "material": "white", "label": "wall", "st": "unit"},
}
BOX = {"stage": "look", "centre": (0.0, 30.0), "z0": 0.0, "size": 1.0, "yaw_deg": BOX_YAW_DEG, "material": "white",
       "label": "column", "plate": "shadow"}
# each view: the plate it measures and the camera's distance from the plate's centre along its normal; "textured" is the
# oblique view of the concrete plate (checks 1 and 2), the others look along their plate's normal
VIEW_DISTANCE = {"white": 4.0, "concrete": 7.0, "test_map": 4.0, "ramp": 4.0, "box": 9.0, "up": 4.0, "down": 4.0,
                 "plus_x": 4.0, "minus_x": 4.0, "plus_y": 4.0, "minus_y": 4.0, "ground_down": 1.5,
                 "ground_side": 2.5}
VIEW_PLATE = {"box": "shadow"}                  # a view measures the plate of its own name unless named here
TEXTURED_POSE = {"x": 20.0, "y": -6.0, "z": 3.0, "yaw_deg": 90.0, "pitch_deg": math.degrees(math.atan2(3.0, 6.0)),
                 "roll_deg": 0.0}


def corners(plate: dict) -> np.ndarray:
    """The plate's four corners (4, 3), counter-clockwise seen from its front (the side of u x v): centre - u - v,
    centre + u - v, centre + u + v and centre - u + v, each axis scaled by half the plate's size along it."""
    centre, u, v = (np.asarray(plate[key], dtype=np.float64) for key in ("centre", "u", "v"))
    hu, hv = plate["size"][0] / 2, plate["size"][1] / 2
    return np.array([centre + su * hu * u + sv * hv * v for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def normal(plate: dict) -> np.ndarray:
    """The plate's normal, u x v."""
    return np.cross(plate["u"], plate["v"]).astype(np.float64)


def st_values(plate: dict) -> np.ndarray:
    """The st of the plate's corners in corners' order (4, 2): 0 and 1 along u and v ("unit"), or the plate's size in
    metres ("metres")."""
    scale = (1.0, 1.0) if plate["st"] == "unit" else plate["size"]
    return np.array([(0.0, 0.0), (scale[0], 0.0), (scale[0], scale[1]), (0.0, scale[1])])


def view_pose(position, forward) -> dict:
    """camera.py's pose of a camera at position looking along forward (yaw from x towards y, positive pitch looking
    down; croprule.cam_matrix's angles)."""
    f = np.asarray(forward, dtype=np.float64) / np.linalg.norm(forward)
    x, y, z = (float(c) for c in position)
    return {"x": x, "y": y, "z": z, "yaw_deg": math.degrees(math.atan2(f[1], f[0])),
            "pitch_deg": math.degrees(math.asin(-f[2])), "roll_deg": 0.0}


def views() -> dict:
    """{view: {"stage", "plate", "pose"}}: "textured", and for each view of VIEW_DISTANCE the camera at its distance on
    the normal of its plate (VIEW_PLATE, or the plate of its own name), looking at the plate's centre. A view of a
    "ground" plate belongs to every ground stage."""
    found = {"textured": {"stage": "look", "plate": "concrete", "pose": dict(TEXTURED_POSE)}}
    for name, distance in VIEW_DISTANCE.items():
        plate = PLATES[VIEW_PLATE.get(name, name)]
        n = normal(plate)
        found[name] = {"stage": plate["stage"], "plate": VIEW_PLATE.get(name, name),
                       "pose": view_pose(np.asarray(plate["centre"]) + distance * n, -n)}
    return found


def box_corners(box: dict = BOX) -> np.ndarray:
    """The box's eight corners (8, 3): the base square turned by yaw_deg about z, counter-clockwise from above, at z0,
    then the same square at z0 + size."""
    yaw = math.radians(box["yaw_deg"])
    h = box["size"] / 2
    u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    square = [np.asarray(box["centre"]) + a * h * u + b * h * v for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return np.array([(x, y, box["z0"] + dz) for dz in (0.0, box["size"]) for x, y in square])


# the dome textures and the maps

def column_azimuths(width: int = DOME_WIDTH) -> np.ndarray:
    """The azimuth (degrees) of each column under look.dome_texture's column rule: 180 - 360 (j + 0.5) / width."""
    return 180.0 - 360.0 * (np.arange(width) + 0.5) / width


def row_elevations(height: int) -> np.ndarray:
    """The elevation (degrees) of each row of a lat-long texture: 90 - 180 (i + 0.5) / height."""
    return 90.0 - 180.0 * (np.arange(height) + 0.5) / height


def two_colour(width: int = DOME_WIDTH) -> np.ndarray:
    """The two-colour dome (float32 RGB, width // 2 rows): TWO_COLOUR[0] in the upper half, TWO_COLOUR[1] below."""
    height = width // 2
    values = np.where(np.arange(height) < height // 2, TWO_COLOUR[0], TWO_COLOUR[1]).astype(np.float32)
    return np.ascontiguousarray(np.broadcast_to(values[:, None, None], (height, width, 3)))


def azimuth_code(width: int = DOME_WIDTH) -> np.ndarray:
    """The azimuth code (float32 RGB, width // 2 rows): every row holds, in each column, the CODE value of the facing
    whose azimuth lies within 45 degrees of the column's azimuth (column_azimuths)."""
    azimuth = column_azimuths(width)
    values = np.zeros(width, np.float32)
    for facing, centre in FACING_AZIMUTH.items():
        values[np.abs((azimuth - centre + 180.0) % 360.0 - 180.0) < 45.0] = CODE[facing]
    if not values.all():
        raise ValueError("a column of the azimuth code lies in no quadrant")
    return np.ascontiguousarray(np.broadcast_to(values[None, :, None], (width // 2, width, 3)))


def hdr_bytes(rgb: np.ndarray) -> bytes:
    """The Radiance .hdr bytes of a float32 RGB image (row 0 at the top), as cv2 writes them after cv2.cvtColor from
    RGB to BGR."""
    ok, buf = cv2.imencode(".hdr", cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.float32), cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("cv2.imencode('.hdr') failed")
    return buf.tobytes()


def decode_hdr(data: bytes) -> np.ndarray:
    """The float32 RGB image of .hdr bytes (cv2 decodes BGR)."""
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def png_bytes(rgb: np.ndarray) -> bytes:
    """The PNG bytes of an 8-bit RGB image (row 0 at the top), written by cv2 from BGR."""
    ok, buf = cv2.imencode(".png", cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("cv2.imencode('.png') failed")
    return buf.tobytes()


def mark_map() -> np.ndarray:
    """The asymmetric test map (MAP_N x MAP_N, uint8 RGB): GREY, with a RED block in rows and columns 0 to MARK_N - 1,
    the image's top-left corner."""
    image = np.empty((MAP_N, MAP_N, 3), np.uint8)
    image[:] = GREY
    image[:MARK_N, :MARK_N] = RED
    return image


def ramp_map() -> np.ndarray:
    """The ramp's normal map (MAP_N x MAP_N, uint8 RGB, read raw and mapped to -1 to 1): in column j, u = (j + 0.5) /
    MAP_N and the tangent-space normal (0, RAMP_TILT (2u - 1), its z), so that green grows once across the columns;
    every row is the same. Each channel is round(255 (n + 1) / 2)."""
    u = (np.arange(MAP_N) + 0.5) / MAP_N
    nv = RAMP_TILT * (2.0 * u - 1.0)
    n = np.stack([np.zeros(MAP_N), nv, np.sqrt(1.0 - nv * nv)], axis=-1)
    row = np.floor(255.0 * (n + 1.0) / 2.0 + 0.5).astype(np.uint8)
    return np.ascontiguousarray(np.broadcast_to(row[None, :, :], (MAP_N, MAP_N, 3)))


def predict(texture: np.ndarray, facing) -> np.ndarray:
    """The reading (RGB) of a white Lambertian plate facing the unit vector facing, alone under a dome of intensity 1
    with the lat-long texture texture (float RGB) laid out by look.dome_texture's row and column rules: the sum over the
    texels of their value x max(0, facing . direction) x their solid angle, divided by pi."""
    height, width = texture.shape[:2]
    elevation, azimuth = row_elevations(height), column_azimuths(width)
    directions = look.sun_direction(elevation[:, None], azimuth[None, :])
    solid = (np.cos(np.radians(elevation)) * (math.pi / height) * (2 * math.pi / width))[:, None]
    weight = np.maximum(directions @ np.asarray(facing, dtype=np.float64), 0.0) * solid / math.pi
    return np.einsum("ij,ijc->c", weight, np.asarray(texture, dtype=np.float64))


def mean_linear(png: bytes) -> list:
    """The mean linear RGB of an sRGB PNG's pixels (look.srgb_to_linear of each byte / 255), rounded to 4 decimals."""
    bgr = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    rgb = bgr[..., ::-1].astype(np.float64) / 255.0
    return [round(float(value), 4) for value in look.srgb_to_linear(rgb).reshape(-1, 3).mean(axis=0)]


# the stages

def _stage() -> Usd.Stage:
    """An in-memory stage with /World (defaultPrim, cmp:sceneId SCENE_ID), metersPerUnit 1, upAxis Z, the unlabelled
    scope /World/Looks and the Xform /World/Plates."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    world.CreateAttribute("cmp:sceneId", Sdf.ValueTypeNames.String).Set(SCENE_ID)
    UsdGeom.Scope.Define(stage, LOOKS_PATH)
    UsdGeom.Xform.Define(stage, PLATES_PATH)
    return stage


def _texture(stage: Usd.Stage, path: str, file: str, colour_space: str, st, scale=None, bias=None):
    """A UsdUVTexture shader at path reading file (wrap repeat, sourceColorSpace colour_space, its st connected to st,
    a shader output) with optional scale and bias (float4); returns the shader."""
    t = Sdf.ValueTypeNames
    texture = UsdShade.Shader.Define(stage, path)
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", t.Asset).Set(Sdf.AssetPath(file))
    texture.CreateInput("st", t.Float2).ConnectToSource(st)
    for wrap in ("wrapS", "wrapT"):
        texture.CreateInput(wrap, t.Token).Set("repeat")
    texture.CreateInput("sourceColorSpace", t.Token).Set(colour_space)
    if scale is not None:
        texture.CreateInput("scale", t.Float4).Set(Gf.Vec4f(*scale))
        texture.CreateInput("bias", t.Float4).Set(Gf.Vec4f(*bias))
    texture.CreateOutput("rgb", t.Float3)
    return texture


def _material(stage: Usd.Stage, name: str, colour_map: str | None = None, tile: float | None = None,
              normal_map: str | None = None) -> UsdShade.Material:
    """The material LOOKS_PATH/<name>: a UsdPreviewSurface free of specular reflection (useSpecularWorkflow 1,
    specularColor (0, 0, 0), roughness 1) whose diffuseColor is white, or reads colour_map (sourceColorSpace "sRGB")
    when given, and whose normal reads normal_map (raw, scale (2, 2, 2, 1), bias (-1, -1, -1, 0)) when given; the
    textures take st from a UsdPrimvarReader_float2 of "st", through a UsdTransform2d of scale 1 / tile when tile is
    given."""
    t = Sdf.ValueTypeNames
    path = f"{LOOKS_PATH}/{name}"
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, f"{path}/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("useSpecularWorkflow", t.Int).Set(1)
    surface.CreateInput("specularColor", t.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    surface.CreateInput("roughness", t.Float).Set(1.0)
    if colour_map is None and normal_map is None:
        surface.CreateInput("diffuseColor", t.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
    else:
        reader = UsdShade.Shader.Define(stage, f"{path}/Reader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", t.String).Set("st")
        st = reader.CreateOutput("result", t.Float2)
        if tile is not None:
            transform = UsdShade.Shader.Define(stage, f"{path}/Transform")
            transform.CreateIdAttr("UsdTransform2d")
            transform.CreateInput("in", t.Float2).ConnectToSource(st)
            transform.CreateInput("scale", t.Float2).Set(Gf.Vec2f(1.0 / tile, 1.0 / tile))
            st = transform.CreateOutput("result", t.Float2)
        if colour_map is None:
            surface.CreateInput("diffuseColor", t.Color3f).Set(Gf.Vec3f(1.0, 1.0, 1.0))
        else:
            colour = _texture(stage, f"{path}/Colour", colour_map, "sRGB", st)
            surface.CreateInput("diffuseColor", t.Color3f).ConnectToSource(colour.GetOutput("rgb"))
        if normal_map is not None:
            ramp = _texture(stage, f"{path}/Normal", normal_map, "raw", st, (2.0, 2.0, 2.0, 1.0),
                            (-1.0, -1.0, -1.0, 0.0))
            surface.CreateInput("normal", t.Normal3f).ConnectToSource(ramp.GetOutput("rgb"))
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", t.Token))
    return material


def _mesh(stage: Usd.Stage, path: str, points, counts, indices, normals, interpolation: str, material, label: str,
          st=None) -> UsdGeom.Mesh:
    """A doubleSided Mesh at path (rightHanded, no subdivision, its extent) with normals of interpolation, the primvar
    st per vertex when given, material bound and the class label (scene_usd.apply_class_label)."""
    t = Sdf.ValueTypeNames
    pts = np.asarray(points, dtype=np.float32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(list(counts)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(list(indices)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, dtype=np.float32)))
    mesh.SetNormalsInterpolation(interpolation)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([pts.min(axis=0), pts.max(axis=0)])))
    if st is not None:
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", t.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            Vt.Vec2fArray.FromNumpy(np.asarray(st, dtype=np.float32)))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    scene_usd.apply_class_label(mesh.GetPrim(), label)
    return mesh


def _plate(stage: Usd.Stage, name: str, materials: dict) -> None:
    """The plate PLATES[name] at PLATES_PATH/<name>: one quad of corners(), normal() per vertex and st_values()."""
    plate = PLATES[name]
    _mesh(stage, f"{PLATES_PATH}/{name}", corners(plate), [4], [0, 1, 2, 3], [normal(plate)] * 4,
          UsdGeom.Tokens.vertex, materials[plate["material"]], plate["label"], st_values(plate))


def _box(stage: Usd.Stage, materials: dict) -> None:
    """BOX at BOX_PATH: six quads of box_corners() with outward normals per face (faceVarying), counter-clockwise seen
    from outside."""
    points = box_corners()
    faces = [(0, 3, 2, 1), (4, 5, 6, 7)] + [(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)]
    normals = []
    for face in faces:
        a, b, c = points[face[0]], points[face[1]], points[face[2]]
        n = np.cross(b - a, c - b)
        normals += [n / np.linalg.norm(n)] * 4
    _mesh(stage, BOX_PATH, points, [4] * 6, [i for face in faces for i in face], normals, UsdGeom.Tokens.faceVarying,
          materials[BOX["material"]], BOX["label"])


def _ground(stage: Usd.Stage, material, setting: str) -> None:
    """The ground at GROUND_PATH: a GROUND_SIZE_M square at z 0 facing +z, labelled "ground", with st in metres (x +
    350 and y + 350 for the 700 m plane) and the primvar of the setting (scene_usd.apply_ground_setting: the constant
    bool primvar look.GROUND_PRIMVARS[setting] = True, none for "as_is"), as the base scene's ground carries it."""
    half = GROUND_SIZE_M / 2
    plane = {"centre": (0.0, 0.0, 0.0), "u": X, "v": Y, "size": (GROUND_SIZE_M, GROUND_SIZE_M), "st": "metres"}
    mesh = _mesh(stage, GROUND_PATH, corners(plane), [4], [0, 1, 2, 3], [Z] * 4, UsdGeom.Tokens.vertex, material,
                 "ground", corners(plane)[:, :2] + half)
    scene_usd.apply_ground_setting(mesh.GetPrim(), setting)


def _stages(files: dict, maps: dict) -> dict:
    """{stage name: in-memory stage} of STAGES (module docstring). files gives the absolute paths of the probe's own
    textures by name ("sky", "two_colour", "test_map", "ramp_map"), maps Task 10's {set: (colour map path, tile)} of
    "concrete" and "soil"."""
    stages = {}
    for name in STAGES:
        stage = _stage()
        materials = {"white": _material(stage, "white")}
        if name == "look":
            materials["concrete"] = _material(stage, "concrete", colour_map=maps["concrete"][0],
                                              tile=maps["concrete"][1])
            materials["test_map"] = _material(stage, "test_map", colour_map=files["test_map"])
            materials["ramp"] = _material(stage, "ramp", normal_map=files["ramp_map"])
            _box(stage, materials)
        if name.startswith("ground"):
            setting = next(key for key, value in GROUND_STAGE.items() if value == name)
            _ground(stage, _material(stage, "soil", colour_map=maps["soil"][0], tile=maps["soil"][1]), setting)
        for plate, record in PLATES.items():
            if record["stage"] == (name if not name.startswith("ground") else "ground"):
                _plate(stage, plate, materials)
        if name == "look":
            look.author_lights(stage, *LOOK_SUN, files["sky"])
        else:
            look.author_lights(stage, *LOOK_SUN, files["two_colour"], sun=False)
        stages[name] = stage
    return stages


def _maps(textures_dir: str) -> tuple:
    """({set: (colour map path, tile_m)} for "concrete" and "soil", {set: {"png", "sha256", "tile_m"}}, textures.json's
    sha256) from Task 10's textures.json in textures_dir; ValueError when a set is missing, its colour map is not
    "sRGB", or a PNG's sha256 is not the one that textures.json records."""
    index_path = f"{textures_dir}/textures.json"
    data = paths.read_bytes(index_path)
    index = paths.decode_json(data, index_path)
    sets = {entry["set"]: entry for entry in index["sets"]}
    found, record = {}, {}
    for name in ("concrete", "soil"):
        if name not in sets:
            raise ValueError(f"{index_path} has no texture set {name}")
        colour = sets[name]["maps"]["map"]
        png = f"{textures_dir}/{colour['png']}"
        digest = paths.sha256(paths.read_bytes(png))
        if colour["colour_space"] != "sRGB" or digest != colour["sha256_png"]:
            raise ValueError(f"{png}: not the sRGB colour map with the sha256 that {index_path} records")
        found[name] = (png, float(sets[name]["tile_m"]))
        record[name] = {"png": png, "sha256": digest, "tile_m": float(sets[name]["tile_m"])}
    return found, record, paths.sha256(data)


def write_stages(out_dir: str = OUT_DIR, textures_dir: str = TEXTURES_DIR) -> dict:
    """Write the probe's textures, stages and manifest.json (last) into the new folder out_dir and return the manifest
    (module docstring). FileExistsError with the rename instruction when out_dir exists, before anything is read or
    written; PermissionError for a place that paths.check_writable refuses."""
    out_dir = out_dir.replace("\\", "/").rstrip("/")
    if os.path.lexists(paths.check_writable(out_dir)):
        raise FileExistsError(f"{out_dir} exists; {paths.rename_text(out_dir)}")
    maps, map_record, index_sha256 = _maps(textures_dir)
    concrete_png = paths.read_bytes(maps["concrete"][0])
    images = {"two_colour": (hdr_bytes(two_colour()), "two_colour.hdr"),
              "code": (hdr_bytes(azimuth_code()), "code.hdr"),
              "code_reversed": (hdr_bytes(azimuth_code()[:, ::-1]), "code_reversed.hdr"),
              "sky": (hdr_bytes(look.dome_texture(*LOOK_SUN, width=DOME_WIDTH)), "sky.hdr"),
              "test_map": (png_bytes(mark_map()), "test_map.png"),
              "ramp_map": (png_bytes(ramp_map()), "ramp_normal.png")}
    files = {name: f"{out_dir}/{file_name}" for name, (_, file_name) in images.items()}
    paths.make_folder(out_dir)
    for name, (data, _) in images.items():
        paths.write_new(files[name], data)
    stages = _stages(files, maps)
    stage_files = {}
    for name, stage in stages.items():
        stage_files[name] = f"{out_dir}/{name}.usda"
        scene_usd.export_new(stage, stage_files[name])
    decoded = {name: decode_hdr(images[name][0]) for name in ("two_colour", "code", "code_reversed")}
    facings = {name: normal(PLATES[name]).tolist() for name in ("up", "down", *CODE)}
    manifest = {
        "scene_id": SCENE_ID,
        "stages": {name: {"usd": path, "sha256": paths.sha256(paths.read_bytes(path))}
                   for name, path in stage_files.items()},
        "ground_stages": dict(GROUND_STAGE),
        "textures": {name: {"path": files[name], "sha256": paths.sha256(images[name][0])} for name in images},
        "maps": map_record, "textures_json_sha256": index_sha256,
        "plates": {name: {**plate, "path": f"{PLATES_PATH}/{name}", "normal": normal(plate).tolist(),
                          "corners": corners(plate).tolist()} for name, plate in PLATES.items()},
        "box": {**BOX, "path": BOX_PATH, "corners": box_corners().tolist()},
        "ground": {"path": GROUND_PATH, "size": GROUND_SIZE_M, "z": 0.0, "settings": list(GROUND_SETTINGS)},
        "views": views(),
        "look_sun": {"elevation": LOOK_SUN[0], "azimuth": LOOK_SUN[1]},
        "test_map": {"map_n": MAP_N, "mark_n": MARK_N}, "ramp_map": {"map_n": MAP_N, "tilt": RAMP_TILT},
        "two_colour": list(TWO_COLOUR), "code": dict(CODE), "facing_azimuth": dict(FACING_AZIMUTH),
        "predictions": {texture: {name: predict(decoded[texture], facing).tolist() for name, facing in facings.items()}
                        for texture in ("two_colour", "code")},
        "concrete_albedo": mean_linear(concrete_png),
        "calibration": look.calibration_record(),
        "lights": {"sun": look.SUN_PATH, "sky": look.SKY_PATH, "usdlux_version": look.USDLUX_VERSION},
        "code_hashes": paths.code_hashes(*CODE_FILES),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__,
                     "usd": ".".join(str(part) for part in Usd.GetVersion())},
    }
    paths.write_new(f"{out_dir}/manifest.json", paths.json_bytes(manifest))
    return manifest


def main(argv: list[str] | None = None) -> None:
    """Write the stages into OUT_DIR (write_stages) and print a summary; no options."""
    argparse.ArgumentParser(description="Write the look probe's stages, dome textures and test maps into "
                                        "D:/isaac/out/m2/probe/look_stage/ (M2 Task 12).").parse_args(argv)
    manifest = write_stages()
    code = manifest["predictions"]["code"]
    print(f"wrote {len(manifest['stages'])} stages and {len(manifest['textures'])} textures into {OUT_DIR}")
    print("under the azimuth code the vertical plates should read "
          + ", ".join(f"{name} {code[name][0]:.4f}" for name in CODE) + " (red, in units of the dome's intensity)")


if __name__ == "__main__":
    main()
