"""The single-light set's overlay layer (M5 Task 23, design 5.12 (1)): one fixed sky and one fixed sun for every frame.

The single set equals the varied set in stage, material choices, people, S25 metering and HLG chain, but every frame of
every draw is lit by the same sky and sun (the user's decision of 13 December 2026): the prepared clear sky SKY, whose
sun sky_var.prepare found at elevation 42.93 and azimuth -36.16 degrees and painted out, at the varied ranges' centre
values, SKY_FACTOR 1 (the geometric centre of sky_var.SKY_FACTOR, which the varied set draws log-uniform), SUN_FACTOR 1
(the centre of sky_var.SUN_FACTOR_CLEAR) and COLOUR_T 0 (the centre of [-sky_var.COLOUR_SHIFT, sky_var.COLOUR_SHIFT]),
with the sun at the sky's own sun elevation el and at its sun azimuth plus AZIMUTH_OFFSET_DEG, az (53.84 for the
recorded -36.16). The quarter turn is the controller's ruling of that morning: the sky probe's rule 1 reads a white
plate under a rolled sky and refuses a roll of 0, and the user kept the probe's rules; a fixed azimuth is arbitrary
whatever its value. By sky_var's roll rule, k = round((A_tex - az) W / 360) modulo W with A_tex the sky's sun
azimuth, the texture is then rolled a quarter turn: 3072 of its 4096 columns.

variety() gives that light in sky_var.draw_variety's form, by draw_variety's rules at these values, from the prepared
sky's record (sky_var.load_record(SKY)), the same for every draw: nothing is drawn, so "seed" and "uniforms" are None
and "draw" holds no scene seed; "draw" {"elevation", "azimuth"} is the fixed sun, the "light" that a colour meta of the
single set names; "elevation_gap" is 0 and "within_tolerance" true, since the sun stands at the sky's own elevation;
"values" is VALUES.

write_layer(out_path, variety) writes the overlay layer as sky_var.write_layer writes the varied set's, an .usda without
sublayers, with one opinion more: overs of /World, look.LIGHTS_PATH, look.SUN_PATH and look.SKY_PATH, authoring the
sun's xformOp:rotateXYZ (Float3, look.sun_rotate_xyz(el, az), that is (90 - el, 0, az)), inputs:intensity and
inputs:color, and the dome's inputs:texture:file and inputs:intensity. A draw stage authors its sun's rotateXYZ for the
draw's own sun (look.author_lights), so the layer overrides the direction as well; the stage keeps everything else, the
sun's xformOpOrder and angle and the dome's rotateXYZ (90, 0, 0) and format among it. The texture is the prepared sky
rolled to az, written beside the layer as TEXTURE_NAME. The record has sky_var.write_layer's form, with the format
LAYER_FORMAT and the rotateXYZ among "authored", so that the read-back of every opened stage proves the fixed sun.

Checks. write_layer stops with the rename instruction (paths.rename_text) when the layer or its texture exists, before
anything is read. It refuses with a ValueError, before anything is written: an out_path that is not an .usda; a
variety that is not variety()'s, since the single light is fixed (another roll, sun, factor or sky is not the single
set's); a prepared image whose sha256 is not the one its record holds; a roll that does not put the sky's sun on az at
the image's width; and a dome orientation other than the measured one (sky_var.roll). variety() refuses with a
ValueError a prepared record that is not a clear sky with its sun, a mean radiance above 0, its image and its horizon
colour; a missing record raises FileNotFoundError (sky_var.load_record).

Interface:
    SKY = "kloofendal_43d_clear_puresky", AZIMUTH_OFFSET_DEG = 90.0, SKY_FACTOR = 1.0, SUN_FACTOR = 1.0,
        COLOUR_T = 0.0, VALUES, TEXTURE_NAME = "single.hdr", LAYER_FORMAT = "m5-single-layer/1", CODE_FILES.
    variety() -> dict: sky_var.draw_variety's keys (its docstring lists them) at the fixed values, a new dict each call.
    write_layer(out_path, variety) -> dict: {"format", "layer" {"path", "sha256", "bytes"}, "texture" {"path",
        "sha256", "bytes", "width", "height", "roll"}, "authored" {prim path: {attribute: value}}, "variety", "code",
        "versions"}.

Reads pass paths.check_allowed (sky_var.load_record, paths.read_bytes) and writes paths.check_writable
(paths.make_folder, paths.write_new); the layer is written as text, not saved. The module imports numpy, cv2, look,
paths and sky_var; pxr only inside write_layer, so that importing it loads no USD.
"""
from __future__ import annotations

import math
import os
import platform

import cv2
import numpy as np

import look
import paths
import sky_var

# single_light.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("single_light.py", "jsnum.py", "look.py", "m5_paths.py", "paths.py", "sky_var.py")

# design 5.12 (1): the single set's one sky and sun (the user's decision and the controller's ruling, 13 Dec 2026)
SKY = "kloofendal_43d_clear_puresky"   # the prepared clear sky (sky_var.prepare), its sun 42.93 degrees high
AZIMUTH_OFFSET_DEG = 90.0              # the sun's azimuth: the sky's sun azimuth plus a quarter turn
SKY_FACTOR = 1.0                       # the varied ranges' centre values: the sky factor's (log-uniform) centre,
SUN_FACTOR = 1.0                       # the clear sun factor's centre
COLOUR_T = 0.0                         # and the colour shift's centre
VALUES = {"sky": SKY, "azimuth_offset_deg": AZIMUTH_OFFSET_DEG, "sky_factor": SKY_FACTOR, "sun_factor": SUN_FACTOR,
          "colour_t": COLOUR_T,
          "source": "design 5.12 (1), the user's decision of 13 Dec 2026: one fixed clear sky and sun for every frame "
                    "at the varied ranges' centre values (sky_var.AUTHOR_VALUES), the sun at the sky's elevation and a "
                    "quarter turn from its azimuth (the controller's ruling of that morning)"}
TEXTURE_NAME = "single.hdr"            # the rolled sky texture, beside the layer
LAYER_FORMAT = "m5-single-layer/1"
LAYER_SUFFIX = ".usda"


def _number(value, what: str) -> float:
    """value as a float; ValueError naming what unless it is a finite number (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number, not {value!r}")
    return float(value)


def _sky_record() -> dict:
    """SKY's prepared record (sky_var.load_record) once it is a clear sky with its sun (finite elevation and azimuth),
    a mean radiance above 0, its image (path, sha256, width and height) and its horizon colour (three finite values of
    at least 0); ValueError naming what is missing otherwise."""
    record = sky_var.load_record(SKY)
    sun, image, horizon = record.get("sun"), record.get("image"), record.get("horizon_rgb")
    if record.get("kind") != "clear" or not isinstance(sun, dict):
        raise ValueError(f"the single set's sky {SKY} must be a clear sky with its sun, since a sky without a found "
                         f"sun is never rolled; its record holds the kind {record.get('kind')!r} and the sun {sun!r}")
    _number(sun.get("el_deg"), f"the sky {SKY}'s sun elevation")
    _number(sun.get("az_deg"), f"the sky {SKY}'s sun azimuth")
    if not _number(record.get("mean_radiance"), f"the sky {SKY}'s mean radiance") > 0.0:
        raise ValueError(f"the sky {SKY}'s mean radiance must lie above 0")
    size_ok = isinstance(image, dict) and all(isinstance(image.get(key), int) and not isinstance(image.get(key), bool)
                                              and image[key] > 0 for key in ("width", "height"))
    if not (size_ok and isinstance(image.get("path"), str) and isinstance(image.get("sha256"), str)):
        raise ValueError(f"the sky {SKY}'s record names no image with its path, sha256, width and height")
    if not (isinstance(horizon, list) and len(horizon) == 3
            and all(_number(v, f"the sky {SKY}'s horizon colour") >= 0.0 for v in horizon)):
        raise ValueError(f"the sky {SKY}'s horizon colour {horizon!r} is not three finite values of at least 0")
    return record


def _variety_of(record: dict) -> dict:
    """variety()'s dict for SKY's prepared record record (_sky_record's)."""
    el, sky_az = float(record["sun"]["el_deg"]), float(record["sun"]["az_deg"])
    az = sky_az + AZIMUTH_OFFSET_DEG
    gap = 0.0                                          # the sun stands at the sky's own sun elevation
    colour = sky_var.colour_multipliers(COLOUR_T, el)
    target = sky_var.dome_mean(el, az)
    scale = target * SKY_FACTOR / record["mean_radiance"]
    return {
        "sky": SKY, "weather": "clear", "sky_factor": SKY_FACTOR, "sun_factor": SUN_FACTOR, "colour": colour,
        "colour_t": COLOUR_T, "seed": None, "uniforms": None,
        "draw": {"scene_seed": None, "elevation": el, "azimuth": az},
        "sky_kind": record["kind"], "sky_image": dict(record["image"]), "sky_mean_radiance": record["mean_radiance"],
        "sky_elevation": el, "sky_azimuth": sky_az, "elevation_gap": gap,
        "within_tolerance": gap <= sky_var.ELEVATION_TOL_DEG,
        "roll": sky_var.roll_columns(sky_az, az, record["image"]["width"]),
        "target_radiance": target, "radiance_scale": scale, "dome_intensity": look.CALIBRATION["dome"] * scale,
        "horizon_rgb": [v * scale for v in record["horizon_rgb"]],
        "sun_intensity": look.sun_intensity(el) * look.CALIBRATION["sun"] * SUN_FACTOR,
        "sun_colour": [c * m for c, m in zip(look.sun_colour(el), colour)],
        "values": dict(VALUES),
    }


def variety() -> dict:
    """The single set's sky and sun in sky_var.draw_variety's form (its docstring lists the keys), the same for every
    draw (module docstring), from SKY's prepared record (sky_var.load_record): the sun at the sky's sun elevation el
    and at its sun azimuth plus AZIMUTH_OFFSET_DEG, az; "sky_factor" SKY_FACTOR, "sun_factor" SUN_FACTOR, "colour_t"
    COLOUR_T and "colour" sky_var.colour_multipliers(COLOUR_T, el), that is [1, 1, 1]; "seed" and "uniforms" None,
    since nothing is drawn; "draw" {"scene_seed": None, "elevation": el, "azimuth": az}; "elevation_gap" 0 and
    "within_tolerance" true; "roll" sky_var.roll_columns(the sky's sun azimuth, az, the image's width), a quarter turn;
    "target_radiance" (sky_var.dome_mean(el, az)), "radiance_scale", "dome_intensity", "horizon_rgb", "sun_intensity"
    and "sun_colour" by draw_variety's rules; "values" VALUES. A new dict each call. ValueError for a record that is
    not a clear sky with its sun, mean radiance, image and horizon colour; FileNotFoundError when SKY has no prepared
    record."""
    return _variety_of(_sky_record())


def _differ(given, fixed: dict) -> list:
    """The keys of fixed and of the dict given whose values differ or that one of the two lacks, sorted; every key of
    fixed when given is not a dict."""
    if not isinstance(given, dict):
        return sorted(fixed)
    return sorted(key for key in set(given) | set(fixed) if key not in given or key not in fixed
                  or given[key] != fixed[key])


def write_layer(out_path: str, variety: dict) -> dict:
    """Write the single set's overlay layer out_path (an .usda, as text, without sublayers) and its rolled sky texture
    TEXTURE_NAME beside it, both new, and return their record (module docstring). variety must be variety()'s, the
    fixed light. The texture is the prepared sky of variety["sky_image"] (read once, its sha256 checked) rolled by
    variety["roll"] columns (sky_var.roll), which puts the sky's sun on the fixed azimuth. The layer holds overs only,
    of /World, look.LIGHTS_PATH, look.SUN_PATH and look.SKY_PATH, and authors only xformOp:rotateXYZ (Float3,
    look.sun_rotate_xyz of variety["draw"]'s elevation and azimuth), inputs:intensity (Float) and inputs:color
    (Color3f) on the sun (variety's sun_intensity and sun_colour) and inputs:texture:file (Asset, the texture's
    absolute path) and inputs:intensity (Float, variety's dome_intensity) on the dome. Returns {"format", "layer"
    {"path", "sha256", "bytes"}, "texture" {"path", "sha256", "bytes", "width", "height", "roll"}, "authored" {prim
    path: {attribute: value}}, "variety", "code", "versions"}. FileExistsError with the rename instruction when the
    layer or the texture exists, before anything is read; ValueError, with nothing written, for an out_path that is
    not an .usda, a variety other than variety()'s, a sky image whose sha256 differs from the one recorded, a roll that
    does not follow the roll rule at the image's width and a dome orientation other than the measured one."""
    from pxr import Gf, Sdf, Usd

    out_path = os.path.abspath(out_path)
    if not out_path.endswith(LAYER_SUFFIX):
        raise ValueError(f"{out_path}: the single layer is written as an .usda")
    texture_path = os.path.join(os.path.dirname(out_path), TEXTURE_NAME)
    for path in (out_path, texture_path):
        paths.check_writable(path)
        if os.path.lexists(path):
            raise FileExistsError(f"{path} exists; {paths.rename_text(path)}")
    fixed = _variety_of(_sky_record())
    differ = _differ(variety, fixed)
    if differ:
        raise ValueError(f"the variety is not the single set's fixed light (single_light.variety()): its "
                         f"{paths.joined(differ)} differ")
    image = fixed["sky_image"]
    data = paths.read_bytes(image["path"])
    if paths.sha256(data) != image["sha256"]:
        raise ValueError(f"{image['path']}: its sha256 is not the one the sky's record holds")
    img = sky_var.decode_hdr(data, image["path"])
    h, w = img.shape[:2]
    el, az, sky_az = fixed["draw"]["elevation"], fixed["draw"]["azimuth"], fixed["sky_azimuth"]
    k = sky_var.roll_columns(sky_az, az, w)
    if k != fixed["roll"]:
        raise ValueError(f"the variety's roll {fixed['roll']} does not put the sky's sun on the fixed azimuth at the "
                         f"image's width {w} (the roll rule gives {k})")
    texture = sky_var.hdr_bytes(sky_var.roll(img, sky_az, az))
    authored = {look.SUN_PATH: {"xformOp:rotateXYZ": [float(v) for v in look.sun_rotate_xyz(el, az)],
                                "inputs:intensity": float(fixed["sun_intensity"]),
                                "inputs:color": [float(v) for v in fixed["sun_colour"]]},
                look.SKY_PATH: {"inputs:texture:file": paths.posix(texture_path),
                                "inputs:intensity": float(fixed["dome_intensity"])}}
    usd = {"xformOp:rotateXYZ": (Sdf.ValueTypeNames.Float3, lambda value: Gf.Vec3f(*value)),
           "inputs:intensity": (Sdf.ValueTypeNames.Float, float),
           "inputs:color": (Sdf.ValueTypeNames.Color3f, lambda value: Gf.Vec3f(*value)),
           "inputs:texture:file": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath)}
    layer = Sdf.Layer.CreateAnonymous("single.usda")
    for prim_path, attributes in authored.items():
        prim = Sdf.CreatePrimInLayer(layer, prim_path)                 # an over, with overs for its ancestors
        for name, value in attributes.items():
            type_name, convert = usd[name]
            Sdf.AttributeSpec(prim, name, type_name).default = convert(value)
    text = layer.ExportToString().encode("utf-8")
    paths.make_folder(os.path.dirname(out_path))
    paths.write_new(texture_path, texture)
    paths.write_new(out_path, text)
    return {"format": LAYER_FORMAT,
            "layer": {"path": paths.posix(out_path), "sha256": paths.sha256(text), "bytes": len(text)},
            "texture": {"path": paths.posix(texture_path), "sha256": paths.sha256(texture), "bytes": len(texture),
                        "width": w, "height": h, "roll": k},
            "authored": authored, "variety": fixed, "code": paths.code_hashes(*CODE_FILES),
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__,
                         "usd": ".".join(str(part) for part in Usd.GetVersion())}}
