"""The even-light control set (M5 Task 7, design 5.7): the frames of the varied set under even white light without sun.

A colour pass of the even set opens a root layer per draw (render_list.py) whose sublayers are, strongest first, this
module's overlay layer, the draw's material and people layers and its inset stage. The overlay layer (write_layer)
holds three opinions and no sublayer: the sun (look.SUN_PATH) at intensity 0, and the sky dome (look.SKY_PATH) reading
a uniform white Radiance image (white_hdr, every texel EVEN_SKY 1.0) at the intensity look.CALIBRATION["dome"]. M2's
look probe measured that an unblocked up-facing white plate reads k_dome x the texture's value x the dome's intensity,
and CALIBRATION["dome"] is 1 / k_dome, so that plate reads the texture's value, 1.0. Under a uniform dome every face
that nothing blocks reads the same whatever its facing, since the ground is invisible to secondary rays
(CALIBRATION["ground"]) and the dome's lower half lights the downward and vertical faces as its upper half lights the
upward ones; an unblocked face therefore reads its albedo x 1.0. Everything else of the two lights (the sun's colour,
angle and rotation, the dome's rotation and format) stays as the inset stage has it.

After capture, the post step paints the visible sky EVEN_SKY, the value that a white plate reads, leaves the fog out
and exposes the frame at EVEN_SCALE without a meter. EVEN_SCALE is the scale of hlg_chain.chain that puts an unblocked
surface of albedo 0.18, which reads 0.18 here, at the meter's key (hlg_chain.METER_KEY 0.18 lands at hlg_chain.E_KEY);
then the HLG chain follows as in the varied set.

Limit: the path tracer ignores the dome's shadow switch, so faces under slabs and in corners stay darker by the share
of the dome that they cannot see, as on an overcast day; only the sun's hard shadows and its direction-dependent
shading are gone.

Interface:
    EVEN_SCALE = 1.0, EVEN_SKY = 1.0, SUN_INTENSITY = 0.0, LAYER_SUFFIXES, CODE_FILES
    white_hdr(width=1024) -> bytes: the Radiance bytes of the white dome texture, width x width // 2 texels (row 0 at
        the top, as cv2 writes a lat-long image), every texel EVEN_SKY; ValueError unless width is an even whole number
        of at least 2.
    write_layer(out_path, white_file) -> dict: the overlay layer, written as the new file out_path (its extension,
        one of LAYER_SUFFIXES, picks the format; its folders are made), with the dome reading white_file, the absolute
        path with forward slashes; returns {"layer", "sha256" (of the written bytes), "white_file", "white_sha256",
        "sun_path", "sky_path", "sun_intensity", "dome_intensity", "even_scale", "even_sky", "calibration"
        (look.calibration_record()), "code" (paths.code_hashes(*CODE_FILES))}. Before anything is written it refuses:
        an out_path of another extension (ValueError), a place that paths.check_writable refuses (PermissionError), an
        existing out_path (FileExistsError with the rename instruction, paths.rename_text), and a white_file that is
        not a .hdr Radiance image of twice as many columns as rows whose every texel is EVEN_SKY (ValueError naming
        it; FileNotFoundError when it is missing).

The layer is written the way scene_usd.export_new writes a stage: the folder through paths.make_folder, the file
created exclusively through paths.check_writable, then filled by pxr's Export through paths.check_writable; the white
file and the written layer are read through paths.read_bytes (paths.check_allowed). The module imports cv2, numpy,
look and paths; pxr only inside write_layer, so that the post step can import EVEN_SCALE and EVEN_SKY without USD.
"""
from __future__ import annotations

import numbers
import os

import cv2
import numpy as np

import look
import paths

# even_light.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("even_light.py", "look.py", "jsnum.py", "paths.py")
EVEN_SCALE = 1.0                       # the even set's exposure, hlg_chain.chain's scale: fixed, no meter
EVEN_SKY = 1.0                         # the white dome's texel, a white plate's reading there, the painted sky
SUN_INTENSITY = 0.0                    # the sun's intensity in the even set: off
LAYER_SUFFIXES = (".usda", ".usdc", ".usd")    # the overlay layer's formats: text, crate, and crate under .usd


def white_hdr(width=1024) -> bytes:
    """The Radiance (.hdr) bytes of the white dome texture: width columns and width // 2 rows, every texel EVEN_SKY in
    each channel, as cv2 writes a float32 image (all channels equal, so RGB and BGR are the same image). ValueError
    unless width is an even whole number (not a bool) of at least 2."""
    if isinstance(width, bool) or not isinstance(width, numbers.Integral) or width < 2 or width % 2:
        raise ValueError(f"the white dome's width must be an even whole number of at least 2, not {width!r}")
    image = np.full((int(width) // 2, int(width), 3), EVEN_SKY, np.float32)
    ok, buf = cv2.imencode(".hdr", image)
    if not ok:
        raise RuntimeError("cv2.imencode('.hdr') failed")
    return buf.tobytes()


def _white_texture(white_file: str) -> tuple:
    """(white_file as an absolute path with forward slashes, the sha256 of its bytes) once its bytes, read through
    paths.read_bytes, hold a Radiance image (the '#?' magic) of twice as many columns as rows whose every texel is
    EVEN_SKY in each channel, under a .hdr name; ValueError naming the file otherwise."""
    shown = paths.posix(white_file)
    if os.path.splitext(white_file)[1].lower() != ".hdr":
        raise ValueError(f"{shown} is not a Radiance .hdr file, which the dome reads")
    data = paths.read_bytes(white_file)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED) if data[:2] == b"#?" else None
    if (image is None or image.dtype != np.float32 or image.ndim != 3 or image.shape[2] != 3
            or image.shape[1] != 2 * image.shape[0] or not np.all(image == EVEN_SKY)):
        raise ValueError(f"{shown} is not the white dome: a lat-long Radiance image (twice as many columns as rows) "
                         f"whose every texel is {EVEN_SKY}")
    return shown, paths.sha256(data)


def write_layer(out_path, white_file) -> dict:
    """Write the even set's overlay layer as the new file out_path and return its record (module docstring): overs of
    /World, /World/Lights, look.SUN_PATH with inputs:intensity SUN_INTENSITY, and look.SKY_PATH with
    inputs:texture:file the absolute white_file and inputs:intensity look.CALIBRATION["dome"]; no sublayer, no type,
    no other opinion. Every refusal comes before anything is written."""
    out_path, white_file = os.fspath(out_path), os.fspath(white_file)
    suffix = os.path.splitext(out_path)[1].lower()
    if suffix not in LAYER_SUFFIXES:
        raise ValueError(f"{out_path}: the even layer is a USD layer ({paths.joined(list(LAYER_SUFFIXES))})")
    if os.path.lexists(paths.check_writable(out_path)):
        raise FileExistsError(f"{paths.posix(out_path)} exists; {paths.rename_text(paths.posix(out_path))}")
    white, white_sha256 = _white_texture(white_file)
    from pxr import Sdf

    layer = Sdf.Layer.CreateAnonymous(suffix)
    opinions = {look.SUN_PATH: {"inputs:intensity": (Sdf.ValueTypeNames.Float, SUN_INTENSITY)},
                look.SKY_PATH: {"inputs:texture:file": (Sdf.ValueTypeNames.Asset, Sdf.AssetPath(white)),
                                "inputs:intensity": (Sdf.ValueTypeNames.Float, float(look.CALIBRATION["dome"]))}}
    for prim_path, attributes in opinions.items():
        prim = Sdf.CreatePrimInLayer(layer, prim_path)          # an over, with overs for its ancestors
        for name, (type_name, value) in attributes.items():
            Sdf.AttributeSpec(prim, name, type_name).default = value
    paths.make_folder(os.path.dirname(os.path.abspath(out_path)))
    with open(paths.check_writable(out_path), "xb"):
        pass
    if not layer.Export(paths.check_writable(out_path)):
        raise OSError(f"{out_path}: the USD export failed")
    data = paths.read_bytes(out_path)
    return {"layer": paths.posix(out_path), "sha256": paths.sha256(data), "white_file": white,
            "white_sha256": white_sha256, "sun_path": look.SUN_PATH, "sky_path": look.SKY_PATH,
            "sun_intensity": SUN_INTENSITY, "dome_intensity": look.CALIBRATION["dome"], "even_scale": EVEN_SCALE,
            "even_sky": EVEN_SKY, "calibration": look.calibration_record(), "code": paths.code_hashes(*CODE_FILES)}
