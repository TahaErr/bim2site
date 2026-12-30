"""The browser's look as formulas for Isaac Sim: colour transfer, sun, sky, dome, fog, tone curve, plywood draw,
materials and lights (M2 Task 11).

The browser (scripts/cmp728/sim3d/web/app.js and materials.js with the vendored three.js 0.170.0, all frozen) lights
its scene with one DirectionalLight (the sun), a HemisphereLight and an environment map baked from a copy of its Sky,
adds FogExp2, draws the Sky itself, and renders into a linear half-float target, which its OutputPass maps through
three's ACES Filmic curve at the frame's exposure and the sRGB transfer into 8-bit colours. This module holds those
rules as numbers and numpy arrays for M2's stages, probes and encoder.

srgb_to_linear is three's SRGBToLinear (the rule of its colours) and linear_to_srgb the sRGB transfer of its shaders
(sRGBTransferOETF); hex_linear gives a 0xRRGGBB colour as three's Color(hex) holds it, linear. Colours that three sets
with setRGB or setHSL are linear as given.

Directions are in scene axes, with x and y in plan and z up, as in M1's stages (upAxis Z). three's axes have y up, and a
scene point (x, y, z) is three's (x, z, -y) (app.js:4-5). An elevation el and an azimuth az in degrees name the
direction (cos el sin az, -cos el cos az, sin el) from the scene, with azimuth 0 towards -y and 90 towards +x.

sun_direction points from the scene to the sun as app.js updateSun (108-129) sets it. A UsdLux DistantLight emits along
its local -Z, and sun_rotate_xyz gives the xformOp:rotateXYZ (90 - el, 0, az), the rotation Rz(az) Rx(90 - el), which
turns its +Z onto the sun. sun_colour and sun_intensity are updateSun's, and SUN_ANGLE_DEG is the light's angular
diameter, UsdLux's default and the sun's.

HEMI is the HemisphereLight (sky colour, ground colour, intensity; app.js:93), ENV_INTENSITY the environment map's
intensity (127) and SKY the Sky's uniforms (87); updateSun sets the Sky's sunPosition to the sun's direction (111).
sky_radiance ports the vertex and fragment shaders of three's Sky (examples/jsm/objects/Sky.js) in three's axes and
returns the shader's colour before tone mapping, which the browser's composer renders into its linear target.
dome_texture is the lat-long texture of Isaac's dome light: the hemisphere's sky colour above the horizon and its
ground colour below, each times HEMI's intensity / pi, plus ENV_INTENSITY x sky_radiance. A dome whose radiance is the
sky colour x the intensity / pi above the horizon and the ground colour x the intensity / pi below gives an unoccluded
surface the irradiance of three's HemisphereLight with those colours and that intensity.

fog_colour and fog_factor are the FogExp2 of app.js:95 and 128. three mixes the fog colour into every pixel but the
sky's (a ShaderMaterial without fog) by the depth along the optical axis, before tone mapping. tone_map gives the
OutputPass's 8-bit colour of a linear colour at an exposure.

plywood_film is the browser's draw of film-faced or raw plywood for a host element (app.js:581 and 600). MATERIALS
gives each thing of the stages its texture set (Task 10's textures.json), its metalness and its linear colour
multiplier: the element roles and the ground, "film" and "raw" for the plywood of panels and deck, and draw_usd.py's
part meshes by name (clamp_<k>, outer_<k>, inner, base and head carry the palettes). material gives the material of a
texture set and a colour, white by default, as the base scene gives each texture set one.

CALIBRATION holds the light units, the dome's type, rotation and mirroring and the ground setting, which Task 12's
probe measured in Isaac (its run 3); calibration_record gives it as the manifests record it. GROUND_PRIMVARS maps each
ground setting to the bool primvar that it sets true on the ground, the one mapping that the base scene (scene_usd.py)
and the probe's ground stages (look_probe_stage.py) share. author_lights writes the sun and the dome of a draw into a
USD stage. pxr is imported inside author_lights only, so that a module can import look without USD. The module needs
numpy and jsnum.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

import jsnum

SUN_ANGLE_DEG = 0.53                           # the sun light's angular diameter (degrees)
HEMI = (0xf1efe9, 0x9a8b76, 0.6)               # HemisphereLight(sky colour, ground colour, intensity), app.js:93
ENV_INTENSITY = 0.22                           # scene.environmentIntensity, app.js:127
SKY = dict(turbidity=5.5, rayleigh=1.4, mie_coefficient=0.004, mie_directional_g=0.82)    # the Sky, app.js:87
FOG_DENSITY = 0.0035                           # FogExp2, app.js:95
CLAMP_COLORS = (0x37383c, 0x7a3324, 0x9c9fa3, 0xd1a91f, 0x2b4f99)   # app.js:559
PROP_COLORS = (0x1f4d9e, 0xb3241c, 0x9ea3a8, 0xdbb21f)             # the props' outer tubes, app.js:560
PROP_INNER = 0xc4c8cc                          # the props' inner tubes, app.js:668
PROP_PLATE = 0x8a8f94                          # the props' base and head plates, app.js:669-670
FILM_SHARE = 0.6                               # plywood is film-faced when its draw is below this, app.js:581
# Isaac's light units, the dome's type, rotation and mirroring and the ground setting, as Task 12's look probe measured
# them in its run 3 (probe_look.py --checks 2-8, D:/isaac/out/m2/probe/look_run_3/report.json, 7 Dec 2026)
CALIBRATION = {
    "sun": 1 / 1.0012619053476612,           # 1 / k_sun of run 3's check 3: the white plate facing the sun read
                                             # k_sun x intensity / pi
    "dome": 1 / 0.9515189220406842,          # 1 / k_dome of run 3's check 4: the up-facing white plate read k_dome x
                                             # the dome texture's value per unit of the dome's intensity
    "dome_type": "DomeLight",                # run 3's check 4: the first candidate that passed
    "dome_rotate_xyz": (90.0, 0.0, 0.0),     # run 3's check 4: that candidate's rotateXYZ
    "dome_flip": False,                      # run 3's check 4: that candidate's columns not reversed
    "ground": "invisibleToSecondaryRays",    # run 3's check 5: the first ground setting that passed
}
# the ground settings of Task 12's check 5, in the order it tried them, and the bool primvar that each one sets true on
# the ground (primvars:<name>, constant): none for the ground as it is
GROUND_PRIMVARS = {"as_is": None, "invisibleToSecondaryRays": "invisibleToSecondaryRays",
                   "doNotCastShadows": "doNotCastShadows"}
LIGHTS_PATH = "/World/Lights"
SUN_PATH = "/World/Lights/Sun"
SKY_PATH = "/World/Lights/Sky"
USDLUX_VERSION = 2505                          # omni:rtx:usdluxVersion: RTX honours inputs:normalize from 2505 on
# three's ACES Filmic matrices (tonemapping_pars_fragment) as rows; three's mat3 lists their columns
ACES_INPUT = np.array([[0.59719, 0.35458, 0.04823], [0.07600, 0.90834, 0.01566], [0.02840, 0.13383, 0.83777]])
ACES_OUTPUT = np.array([[1.60475, -0.53108, -0.07367], [-0.10208, 1.10813, -0.00605], [-0.00327, -0.07276, 1.07602]])

# the constants of Sky.js's shaders, as written there
_TOTAL_RAYLEIGH = np.array([5.804542996261093e-6, 1.3562911419845635e-5, 3.0265902468824876e-5])
_MIE_CONST = np.array([1.8399918514433978e14, 2.7798023919660528e14, 4.0790479543861094e14])
_CUTOFF_ANGLE = 1.6110731556870734             # pi / 1.95, the earth shadow's cut-off
_STEEPNESS = 1.5
_EE = 1000.0
_RAYLEIGH_ZENITH_LENGTH = 8.4e3
_MIE_ZENITH_LENGTH = 1.25e3
_SUN_ANGULAR_DIAMETER_COS = 0.999956676946448443553574619906976478926848692873900859324
_THREE_OVER_SIXTEENPI = 0.05968310365946075
_ONE_OVER_FOURPI = 0.07957747154594767


def srgb_to_linear(c):
    """three's SRGBToLinear of sRGB values c (a number or an array): c x 0.0773993808 below 0.04045, else
    (c x 0.9478672986 + 0.0521327014) ** 2.4."""
    c = np.asarray(c, dtype=np.float64)
    return np.where(c < 0.04045, c * 0.0773993808, (np.maximum(c, 0.04045) * 0.9478672986 + 0.0521327014) ** 2.4)[()]


def linear_to_srgb(c):
    """three's sRGB transfer of linear values c (a number or an array), sRGBTransferOETF of its shaders: 12.92 c at or
    below 0.0031308, else 1.055 c ** 0.41666 - 0.055."""
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 0.0031308) ** 0.41666 - 0.055)[()]


def hex_linear(rgb_hex: int) -> tuple:
    """The linear (r, g, b) of the sRGB colour 0xRRGGBB, as three's Color(hex) holds it: each byte / 255 through
    srgb_to_linear."""
    return tuple(float(srgb_to_linear(((rgb_hex >> shift) & 255) / 255)) for shift in (16, 8, 0))


def sun_direction(el_deg, az_deg) -> np.ndarray:
    """The unit vector from the scene towards elevation el_deg and azimuth az_deg (degrees; numbers, or arrays that
    broadcast, with the vector on a last axis of 3): (cos el sin az, -cos el cos az, sin el), as updateSun sets the
    sun's direction (three's setFromSphericalCoords(1, 90 - el, az) in scene axes)."""
    el, az = np.radians(el_deg), np.radians(az_deg)
    return np.stack(np.broadcast_arrays(np.cos(el) * np.sin(az), -np.cos(el) * np.cos(az), np.sin(el)), axis=-1)


def sun_rotate_xyz(el_deg, az_deg) -> tuple:
    """The xformOp:rotateXYZ (degrees) of a DistantLight, which emits along its local -Z, whose +Z then points at the
    sun: (90 - el, 0, az)."""
    return (float(90 - el_deg), 0.0, float(az_deg))


def sun_colour(el_deg) -> tuple:
    """The sun's linear colour at elevation el_deg (degrees), as updateSun sets it: (1, 1 - 0.18 w, 1 - 0.38 w) with
    w = clamp((20 - el) / 15, 0, 1), warmer below 20 degrees."""
    w = min(max((20 - el_deg) / 15, 0.0), 1.0)
    return (1.0, 1 - 0.18 * w, 1 - 0.38 * w)


def sun_intensity(el_deg) -> float:
    """The sun's intensity at elevation el_deg (degrees), as updateSun sets it: 1.2 + 2.2 clamp(1.4 sin el, 0, 1),
    3.4 from about 45.6 degrees up."""
    return 1.2 + 2.2 * min(max(math.sin(math.radians(el_deg)) * 1.4, 0.0), 1.0)


def _three_axes(v) -> np.ndarray:
    """Vectors (..., 3) in scene axes as three's axes: (x, z, -y)."""
    v = np.asarray(v, dtype=np.float64)
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], axis=-1)


def sky_radiance(dirs, sun_dir) -> np.ndarray:
    """The linear RGB (..., 3) of three's Sky with the uniforms SKY and up three's +y (scene +z) towards the directions
    dirs (..., 3), in scene axes and of any length, when its sunPosition is sun_dir, in scene axes (updateSun gives it
    the unit sun_direction). This is the colour of Sky.js's fragment shader before tone mapping, computed in float64
    from its vertex and fragment shaders line by line."""
    # vertex shader: the sun's terms
    sun_position = _three_axes(sun_dir)
    sun = sun_position / np.linalg.norm(sun_position)                  # vSunDirection
    zenith_cos = min(max(float(sun[1]), -1.0), 1.0)                   # sunIntensity(dot(vSunDirection, up))
    sun_e = _EE * max(0.0, 1.0 - math.exp(-((_CUTOFF_ANGLE - math.acos(zenith_cos)) / _STEEPNESS)))
    sunfade = 1.0 - min(max(1.0 - math.exp(sun_position[1] / 450000.0), 0.0), 1.0)
    beta_r = _TOTAL_RAYLEIGH * (SKY["rayleigh"] - (1.0 * (1.0 - sunfade)))
    beta_m = 0.434 * ((0.2 * SKY["turbidity"]) * 10e-18) * _MIE_CONST * SKY["mie_coefficient"]
    # fragment shader: each direction
    d = _three_axes(dirs)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    zenith_angle = np.arccos(np.clip(d[..., 1], 0.0, 1.0))           # max(0, dot(up, direction)); 1 bounds rounding
    inverse = 1.0 / (np.cos(zenith_angle) + 0.15 * (93.885 - zenith_angle * 180.0 / np.pi) ** -1.253)
    s_r = (_RAYLEIGH_ZENITH_LENGTH * inverse)[..., None]
    s_m = (_MIE_ZENITH_LENGTH * inverse)[..., None]
    fex = np.exp(-(beta_r * s_r + beta_m * s_m))                       # the extinction
    cos_theta = d @ sun
    r_phase = _THREE_OVER_SIXTEENPI * (1.0 + (cos_theta * 0.5 + 0.5) ** 2.0)
    g = SKY["mie_directional_g"]
    m_phase = _ONE_OVER_FOURPI * ((1.0 - g ** 2.0) * (1.0 / (1.0 - 2.0 * g * cos_theta + g ** 2.0) ** 1.5))
    ratio = (beta_r * r_phase[..., None] + beta_m * m_phase[..., None]) / (beta_r + beta_m)
    lin = (sun_e * ratio * (1.0 - fex)) ** 1.5
    weight = min(max((1.0 - float(sun[1])) ** 5.0, 0.0), 1.0)
    lin = lin * (1.0 * (1.0 - weight) + (sun_e * ratio * fex) ** 0.5 * weight)       # mix(1, ..., weight)
    edge0, edge1 = _SUN_ANGULAR_DIAMETER_COS, _SUN_ANGULAR_DIAMETER_COS + 0.00002
    t = np.clip((cos_theta - edge0) / (edge1 - edge0), 0.0, 1.0)
    sundisk = (t * t * (3.0 - 2.0 * t))[..., None]                      # smoothstep(edge0, edge1, cos_theta)
    l0 = 0.1 * fex + (sun_e * 19000.0 * fex) * sundisk
    tex_color = (lin + l0) * 0.04 + np.array([0.0, 0.0003, 0.00075])
    return tex_color ** (1.0 / (1.2 + (1.2 * sunfade)))


def dome_texture(el, az, width=1024) -> np.ndarray:
    """The dome light's lat-long texture (float32 RGB, width // 2 rows of width columns) for the sun at elevation el
    and azimuth az (degrees): HEMI's sky colour above the horizon and its ground colour below (and on it), each times
    HEMI's intensity / pi, plus ENV_INTENSITY x sky_radiance of the pixel's direction. Row i lies at elevation
    90 - 180 (i + 0.5) / height, so row 0 points towards +z. Column j lies at the lat-long longitude
    pi - 2 pi (j + 0.5) / width of a DomeLight, which with the pole along +z is the azimuth 180 - 360 (j + 0.5) / width;
    the columns are reversed when CALIBRATION["dome_flip"] is true."""
    height = width // 2
    elevation = 90.0 - 180.0 * (np.arange(height) + 0.5) / height
    azimuth = 180.0 - 360.0 * (np.arange(width) + 0.5) / width
    directions = sun_direction(elevation[:, None], azimuth[None, :])
    sky, ground = (np.array(hex_linear(colour)) * HEMI[2] / math.pi for colour in HEMI[:2])
    hemisphere = np.where((elevation > 0)[:, None, None], sky, ground)
    texture = (hemisphere + ENV_INTENSITY * sky_radiance(directions, sun_direction(el, az))).astype(np.float32)
    if CALIBRATION["dome_flip"]:
        texture = texture[:, ::-1]
    return np.ascontiguousarray(texture)


def fog_colour(el_deg) -> tuple:
    """The fog's linear colour at sun elevation el_deg (degrees), as updateSun sets it: three's
    Color.setHSL(0.58, 0.18, 0.55 + 0.25 sin el), whose values three takes as linear. setHSL's wrap of the hue and
    clamps of the saturation and lightness leave these values as they are."""
    h, s, lightness = 0.58, 0.18, 0.55 + 0.25 * math.sin(math.radians(el_deg))
    p = lightness * (1 + s) if lightness <= 0.5 else lightness + s - (lightness * s)
    q = (2 * lightness) - p
    return (_hue2rgb(q, p, h + 1 / 3), _hue2rgb(q, p, h), _hue2rgb(q, p, h - 1 / 3))


def _hue2rgb(p, q, t) -> float:
    """three's hue2rgb, the channel of setHSL at the hue t."""
    if t < 0:
        t += 1
    if t > 1:
        t -= 1
    if t < 1 / 6:
        return p + (q - p) * 6 * t
    if t < 1 / 2:
        return q
    if t < 2 / 3:
        return p + (q - p) * 6 * (2 / 3 - t)
    return p


def fog_factor(depth_m):
    """The fog's share of a pixel at depth_m metres along the optical axis (a number or an array): three's FogExp2,
    1 - exp(-(0.0035 depth) ** 2), as its fog shader computes it from the view depth."""
    depth = np.asarray(depth_m, dtype=np.float64)
    return (1.0 - np.exp(-FOG_DENSITY * FOG_DENSITY * depth * depth))[()]


def tone_map(hdr, exposure) -> np.ndarray:
    """The 8-bit sRGB colours (uint8, hdr's shape) of the linear colours hdr (..., 3) at the exposure, as the browser's
    OutputPass writes them into its 8-bit target with three 0.170.0's ACESFilmicToneMapping and sRGB transfer: the
    colour x exposure / 0.6, ACES_INPUT, RRTAndODTFit, ACES_OUTPUT, a clamp to [0, 1], linear_to_srgb, and x 255
    rounded to the nearest level (a half up), computed in float64."""
    c = np.asarray(hdr, dtype=np.float64) * (exposure / 0.6)
    c = c @ ACES_INPUT.T
    c = (c * (c + 0.0245786) - 0.000090537) / (c * (0.983729 * c + 0.4329510) + 0.238081)     # RRTAndODTFit
    c = np.clip(c @ ACES_OUTPUT.T, 0.0, 1.0)
    return np.floor(linear_to_srgb(c) * 255.0 + 0.5).astype(np.uint8)


def plywood_film(plywood_seed, host_id) -> bool:
    """True when the browser draws film-faced plywood for the host element host_id (a column's or wall's panels, a
    slab's or beam's deck) with the draw's plywood seed, and False for raw plywood:
    mulberry32(seed_for(plywood_seed, host_id))() < FILM_SHARE (app.js:581 and 600)."""
    return jsnum.mulberry32(jsnum.seed_for(plywood_seed, host_id))() < FILM_SHARE


class Material(NamedTuple):
    """A thing's material: the texture set of textures.json, the metalness and the linear colour multiplier (r, g, b),
    which multiplies the set's colour map as three's instance colours do."""
    set: str
    metalness: float
    colour: tuple


_METALNESS = {"steel": 0.08, "rebar": 0.12}    # materials.js: painted steel and rebar; every other material 0


def material(texture_set: str, rgb_hex: int | None = None) -> Material:
    """The material of texture_set with materials.js's metalness and the linear colour of rgb_hex, white if None."""
    colour = (1.0, 1.0, 1.0) if rgb_hex is None else hex_linear(rgb_hex)
    return Material(texture_set, _METALNESS.get(texture_set, 0.0), colour)


# app.js materialFor (column and wall bodies concrete, beams beam, slabs slab, stairs and other elements the stair
# material, which uses the beam set), makeGround (soil) and buildParts (plywood film or raw, kicker concrete, soldier
# timber, clamps steel x CLAMP_COLORS, ties and bars rebar, props steel x their colours)
MATERIALS = {
    "column": material("concrete"), "wall": material("concrete"), "beam": material("beam"),
    "slab": material("slab"), "stair": material("beam"), "other": material("beam"), "ground": material("soil"),
    "film": material("film"), "raw": material("raw"), "kicker": material("concrete"),
    "soldier": material("timber"),
    **{f"clamp_{k}": material("steel", rgb_hex) for k, rgb_hex in enumerate(CLAMP_COLORS)},
    "tie": material("rebar"), "bar": material("rebar"),
    **{f"outer_{k}": material("steel", rgb_hex) for k, rgb_hex in enumerate(PROP_COLORS)},
    "inner": material("steel", PROP_INNER), "base": material("steel", PROP_PLATE),
    "head": material("steel", PROP_PLATE),
}


def calibration_record() -> dict:
    """CALIBRATION as a JSON record holds it, a new dict in its key order: its tuples as lists, every other value as
    it is."""
    return {key: list(value) if isinstance(value, tuple) else value for key, value in CALIBRATION.items()}


def author_lights(stage, el, az, dome_file, sun=True, dome=True) -> None:
    """Write the lights of a draw with the sun at elevation el and azimuth az (degrees) into stage, a pxr Usd.Stage,
    at its edit target; the stage is neither saved nor exported. LIGHTS_PATH is an Xform. When sun is true, SUN_PATH
    is a DistantLight with intensity sun_intensity(el) x CALIBRATION["sun"], colour sun_colour(el), angle
    SUN_ANGLE_DEG and xformOp:rotateXYZ sun_rotate_xyz(el, az). When dome is true, SKY_PATH is a light of
    CALIBRATION["dome_type"] ("DomeLight", or "DomeLight_1" with poleAxis "Z") with inputs:texture:file dome_file,
    format latlong, xformOp:rotateXYZ CALIBRATION["dome_rotate_xyz"] and intensity CALIBRATION["dome"]. Each light
    has the custom Int omni:rtx:usdluxVersion USDLUX_VERSION, inputs:normalize true and UsdLux.ShadowAPI with
    inputs:shadow:enable true (it casts shadows). It writes the lights of a stage once: ValueError naming the path,
    before anything is written, when a prim exists at SUN_PATH or SKY_PATH already, whatever sun and dome ask for (a
    later change of a light, such as the probe's re-posed sun, sets the existing attributes instead). pxr is imported
    here only."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    for path in (SUN_PATH, SKY_PATH):
        if stage.GetPrimAtPath(path).IsValid():
            raise ValueError(f"{path} exists already: author_lights writes the lights of a stage once")

    def common(light, intensity, rotate_xyz) -> None:
        prim = light.GetPrim()
        prim.CreateAttribute("omni:rtx:usdluxVersion", Sdf.ValueTypeNames.Int, True).Set(USDLUX_VERSION)
        light.CreateNormalizeAttr(True)
        light.CreateIntensityAttr(float(intensity))
        UsdLux.ShadowAPI.Apply(prim).CreateShadowEnableAttr(True)
        UsdGeom.Xformable(prim).AddRotateXYZOp().Set(Gf.Vec3f(*rotate_xyz))

    UsdGeom.Xform.Define(stage, LIGHTS_PATH)
    if sun:
        light = UsdLux.DistantLight.Define(stage, SUN_PATH)
        common(light, sun_intensity(el) * CALIBRATION["sun"], sun_rotate_xyz(el, az))
        light.CreateColorAttr(Gf.Vec3f(*sun_colour(el)))
        light.CreateAngleAttr(SUN_ANGLE_DEG)
    if dome:
        kind = CALIBRATION["dome_type"]
        light = {"DomeLight": UsdLux.DomeLight, "DomeLight_1": UsdLux.DomeLight_1}[kind].Define(stage, SKY_PATH)
        common(light, CALIBRATION["dome"], CALIBRATION["dome_rotate_xyz"])
        if kind == "DomeLight_1":
            light.CreatePoleAxisAttr("Z")
        light.CreateTextureFileAttr(Sdf.AssetPath(dome_file))
        light.CreateTextureFormatAttr("latlong")
