"""The 2.5-D copy's non-realistic look: the plain arm's flat style lit by the draw's sun (plan Task 4, spec 5.2).

shade(cast_out, sun_elevation, sun_azimuth) colours the class image of kernel25d.cast: one flat albedo per class,
Lambert light from look.sun_direction(sun_elevation, sun_azimuth) with a constant ambient term, sh = AMBIENT +
(1 - AMBIENT) max(n . sun, 0) on the labelled face's normal n, and a flat sky; no shadows, no textures, no camera
stage (no blur, noise or tone curve) and no exposure. Each colour channel is round(255 x albedo x sh), as the plain
arm writes it.

The albedos, the ambient term and the sky grey are copied from the plain arm of the 2.5-D simulator
(scripts/cmp728/sim_render.py, read only: PLAIN_ALBEDO of its decision 15, PLAIN_AMBIENT and PLAIN_BACKGROUND),
mapped to the browser's classes as CLASS_RGB notes; the classes without a part in the plain arm (ground, stair and
kicker) take the colours named there. Only the light differs: the plain arm's fixed light (azimuth 30, elevation 45
degrees) becomes the draw's sun, so that the three simulators share the sun.

Interface: AMBIENT, SKY_GREY, CLASS_RGB, palette() -> (256, 3) float64 albedos by class code (sky row 245 / 255),
shade(cast_out, sun_elevation, sun_azimuth) -> uint8 (h, w, 3) RGB, style_record() -> dict.
"""
from __future__ import annotations

import os
import sys

import numpy as np

_SAMEDATA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SAMEDATA not in sys.path:
    sys.path.append(_SAMEDATA)

import plan  # noqa: E402,F401  (it puts scripts/isaac on sys.path)
import labels  # noqa: E402
import look  # noqa: E402

# copied from scripts/cmp728/sim_render.py (read only): PLAIN_AMBIENT and PLAIN_BACKGROUND
AMBIENT = 0.6
SKY_GREY = 245
# the plain arm's PLAIN_ALBEDO (sim_render.py, decision 15) by browser class, sRGB 0..1
CLASS_RGB = {
    "ground": (0.50, 0.45, 0.38),      # no part in the plain arm (it draws no ground): a flat soil colour
    "slab": (0.55, 0.55, 0.55),        # P_FLOOR, the plain arm's slab under the camera
    "beam": (0.62, 0.62, 0.62),        # P_BEAM
    "column": (0.62, 0.62, 0.62),      # P_CONCRETE
    "wall": (0.62, 0.62, 0.62),        # P_CORE_WALL
    "stair": (0.62, 0.62, 0.62),       # no part in the plain arm: concrete, P_CONCRETE
    "panel": (0.45, 0.30, 0.18),       # P_PANEL
    "formwork": (0.62, 0.50, 0.30),    # P_SOLDIER (soldiers and clamps share the class)
    "rebar": (0.28, 0.22, 0.18),       # P_REBAR and P_TIE
    "prop": (0.20, 0.35, 0.65),        # P_PROP
    "kicker": (0.62, 0.62, 0.62),      # no part in the plain arm: concrete, P_CONCRETE
    "material": (0.55, 0.50, 0.45),    # P_MATERIAL_STACK
    "worker": (0.25, 0.25, 0.30),      # P_WORKER_BODY
}
if tuple(CLASS_RGB) != labels.CLASSES:
    raise ImportError("style25d.CLASS_RGB must name labels.CLASSES in their order")


def palette() -> np.ndarray:
    """(256, 3) float64 albedos by class code: CLASS_RGB, SKY_GREY / 255 for labels.SKY and every unused code."""
    pal = np.full((256, 3), SKY_GREY / 255.0)
    for code, name in enumerate(labels.CLASSES):
        pal[code] = CLASS_RGB[name]
    return pal


def shade(cast_out: dict, sun_elevation: float, sun_azimuth: float) -> np.ndarray:
    """The RGB image (uint8 (h, w, 3)) of cast_out's "cls" and "normal" in the flat style (module docstring): sky
    pixels (labels.SKY) SKY_GREY, every other pixel round(255 x albedo of its class x sh)."""
    cls = np.asarray(cast_out["cls"], np.uint8)
    normal = np.asarray(cast_out["normal"], np.float64)
    sun = np.asarray(look.sun_direction(float(sun_elevation), float(sun_azimuth)), np.float64)
    sh = AMBIENT + (1.0 - AMBIENT) * np.maximum(normal @ sun, 0.0)
    rgb = np.clip(np.rint(255.0 * palette()[cls] * sh[..., None]), 0, 255).astype(np.uint8)
    rgb[cls == labels.SKY] = SKY_GREY
    return rgb


def style_record() -> dict:
    """The style's numbers as the meta records hold them."""
    return {"name": "plain arm (scripts/cmp728/sim_render.py) lit by the draw's sun", "ambient": AMBIENT,
            "sky_grey": SKY_GREY, "class_rgb": {k: list(v) for k, v in CLASS_RGB.items()},
            "light": "Lambert from look.sun_direction(sun_elevation, sun_azimuth); no shadows, no exposure"}
