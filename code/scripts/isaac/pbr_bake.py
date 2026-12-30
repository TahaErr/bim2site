"""The realistic look's texture bake (M3 Task 10): a colour map per pbr record and wear level, and a packed map (r
roughness, g clearcoat, b metallic, a clearcoat roughness) and a normal map per texture family and wear level, as PNG
files with their index pbr.json:

    PYTHONIOENCODING=utf-8 python -B scripts/isaac/pbr_bake.py --out D:/isaac/out/m3/pbr

A pure numpy bake (periodic value noise and fbm as materials.js draws them, so that every map tiles), separate from
textures.py, which stays the browser's byte-exact bake. bake_masks draws the masks of a family and wear level once,
from numpy.random.default_rng(seed_for(seed_for(PBR_SEED, family), wear)): the family's height pattern and the
coverage of dust, stains, paint chips (bare steel or rust) and damp patches (the wet level w in [0, 1]), and
slab_dirt's oil and cement paste; bake_colour lays them over the record's colours with the record's own texture noise
from default_rng(seed_for(seed_for(PBR_SEED, key), wear)); bake_packed and bake_normal read the same masks, so that
chips and damp patches meet in every map.

Wear levels: v0 the clean surface, whose linear mean is the record's colour; v1 adds dust (pbr.DUST, complete from a
coverage of DUST_FULL on, about 5 % of the area) and stains (darker by STAIN_DARK); v2 adds more dust (about 15 %),
paint chips to bare steel (BARE_STEEL, metallic 1) or rust and, for the porous families of materials that lie on the
floor (concrete, masonry, timber, plywood_raw, soil, sand, paper), damp patches of colour lerp(dry, wet_albedo(dry),
w) and roughness pbr.damp_roughness(r, w, porosity). slab_dirt, the floor dirt that whole slabs carry, soffits
included (the late round of 8 Dec), has no clean level: its v0, v1 and v2 lay dust and stains only, oil (OIL), cement
paste (the fresh concrete record) and dust, over about 10, 25 and 45 % of its record's colour, with no mud, no damp
patch and no film; its generic stains mask stays 0, its stains being the oil and the cement paste. No family has a
film, so every packed map's clearcoat and coat roughness are 0. The coverage fractions, the stain darkening, the oil
colour and every family's tile, size, porosity and amplitudes are estimates (COVERAGE, FAMILIES), listed in pbr.json and PARITY.md. A packed map's r holds a relative
roughness about 0.5, and packed_scale gives the UsdUVTexture scale that brings its mean to the record's roughness.
Normal maps follow materials.js's convention (Sobel of the height, n = (-dh/du, -dh/dv, 1), canvas rows down and v
up, so ny = +dy); no ambient occlusion is baked (RTX ignores occlusion and the path tracer occludes).

Files. Every map is encoded by cv2 with its channels turned as textures.png_bytes does (RGBA to BGRA), so that the
PNG's red, green, blue and alpha hold the array's channels 0 to 3; colour maps are sRGB (8 bit, the IEC 61966-2-1
curve), packed and normal maps raw. pbr.json = {"seed", "sets": [{"name" (the record key of a colour map, the family
of a packed or normal map), "wear", "kind" (colour, packed or normal), "png", "sha256_rgba", "sha256_png",
"colour_space", "tile_m", "n", "mean_linear" (the map's mean as the renderer reads it: linear for colour, raw values
for the others)}], "records" (pbr.RECORDS as dicts), "realistic" (pbr.REALISTIC), "scales" {key: {wear:
packed_scale}}, "coverage", "code" (the code hashes of this module's import closure), "versions"}, written last.
main stops with rename_text when --out exists, before anything is baked; every file is made new (paths.write_new).
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import platform
from typing import NamedTuple

import cv2
import numpy as np

import jsnum
import paths
import pbr

PBR_SEED = 20261208
WEAR = ("v0", "v1", "v2")                      # new, used, worn
# pbr_bake.py and every scripts/isaac module that it imports, directly or through another module
CODE_FILES = ("pbr_bake.py", "pbr.py", "paths.py", "jsnum.py", "clutter.py", "look.py", "parts.py", "site_extra.py",
              "states.py")
BARE_STEEL = (0.530, 0.513, 0.494)             # iron's F0 (Physically Based): the steel under a paint chip
OIL = (0.03, 0.03, 0.03)                       # an oil stain on the slab (an estimate)
STAIN_DARK = 0.65                              # a stain's colour, of the surface's (an estimate)
DUST_FULL = 0.9                                # the dust coverage from which the dust colour is complete
COVERAGE = {"dust": {"v1": 0.05, "v2": 0.15}, "stains": {"v1": 0.04, "v2": 0.08}, "chips": {"v2": 0.06},
            "damp": {"v2": 0.12}, "soiling": {"v0": 0.10, "v1": 0.25, "v2": 0.45},
            "soiling_split": {"oil": 0.3, "cement": 0.35, "dust": 0.35}, "oil": list(OIL),
            "stain_dark": STAIN_DARK}


class Family(NamedTuple):
    """A texture family: its tile (m) and size (px), whether it gets damp patches (porous) and with what porosity
    (Lagarde's 0 to 1), its metallic, its height pattern, the colour's and the roughness's relative variation with
    the pattern and the normal map's strength."""
    tile_m: float
    n: int
    porous: bool
    porosity: float
    metallic: float
    pattern: str
    colour_amp: float
    rough_amp: float
    strength: float


FAMILIES = {
    "concrete": Family(2.4, 1024, True, 0.8, 0.0, "formed", 0.10, 0.08, 0.55),
    "slab": Family(4.0, 1024, False, 0.6, 0.0, "trowel", 0.06, 0.12, 0.22),
    "slab_dirt": Family(12.0, 4096, False, 0.7, 0.0, "trowel", 0.06, 0.12, 0.22),
    "soil": Family(6.0, 1024, True, 1.0, 0.0, "soil", 0.18, 0.05, 0.9),
    "film": Family(2.5, 1024, False, 0.2, 0.0, "film", 0.05, 0.15, 0.5),
    "plywood_raw": Family(2.5, 1024, True, 0.6, 0.0, "grain", 0.12, 0.08, 0.8),
    "timber": Family(1.0, 1024, True, 0.6, 0.0, "grain", 0.18, 0.08, 0.7),
    "paint": Family(0.5, 512, False, 0.0, 0.0, "peel", 0.03, 0.10, 0.4),
    "galvanised_new": Family(0.5, 512, False, 0.0, 1.0, "spangle", 0.05, 0.15, 0.2),
    "galvanised_aged": Family(0.5, 512, False, 0.0, 0.0, "patina", 0.12, 0.10, 0.3),
    "aluminium": Family(0.5, 512, False, 0.0, 1.0, "brushed", 0.02, 0.20, 0.3),
    "rust": Family(0.5, 512, False, 0.0, 0.0, "rough", 0.25, 0.05, 1.4),
    "plastic": Family(0.5, 512, False, 0.0, 0.0, "smooth", 0.02, 0.10, 0.15),
    "rubber": Family(0.5, 512, False, 0.0, 0.0, "fine", 0.05, 0.05, 0.3),
    "fabric": Family(0.5, 512, False, 0.0, 0.0, "weave", 0.08, 0.05, 0.6),
    "skin": Family(0.5, 512, False, 0.0, 0.0, "pores", 0.04, 0.05, 0.15),
    "paper": Family(0.5, 512, True, 0.9, 0.0, "fibre", 0.03, 0.05, 0.2),
    "masonry": Family(1.0, 512, True, 0.9, 0.0, "porous", 0.10, 0.05, 0.8),
    "rubble": Family(1.0, 512, False, 0.0, 0.0, "rough", 0.15, 0.05, 1.0),
    "sand": Family(1.0, 512, True, 1.0, 0.0, "grains", 0.15, 0.03, 0.9),
}
KINDS = ("colour", "packed", "normal")
SPACES = {"colour": "sRGB", "packed": "raw", "normal": "raw"}
HEIGHT = 0.1                                   # the pattern's height per unit of its spread, in pixels (an estimate)


# ------------------------------------------------------------------------------------------- noise

def _axis(n: int, cells: int):
    """The lattice indices and smoothstep weights of n pixels over cells periodic cells."""
    x = (np.arange(n) + 0.5) * (cells / n)
    i0 = np.floor(x).astype(np.int64) % cells
    t = x - np.floor(x)
    return i0, (i0 + 1) % cells, (t * t * (3 - 2 * t)).astype(np.float32)


def _value_noise(rng, n: int, cy: int, cx: int) -> np.ndarray:
    """Periodic value noise of n x n pixels on a (cy, cx) lattice of uniform values (rows cy, columns cx)."""
    lattice = rng.random((cy, cx)).astype(np.float32)
    y0, y1, ty = _axis(n, cy)
    x0, x1, tx = _axis(n, cx)
    rows = lattice[y0] * (1 - ty)[:, None] + lattice[y1] * ty[:, None]
    return rows[:, x0] * (1 - tx)[None, :] + rows[:, x1] * tx[None, :]


def _fbm(rng, n: int, cy: int, cx: int, octaves: int, gain: float = 0.5) -> np.ndarray:
    """A periodic fbm of value noise: octaves of doubled lattices (up to n cells) with amplitudes gain^k, normalised
    to mean 0 and spread 1."""
    out = np.zeros((n, n), np.float32)
    amp = 1.0
    for k in range(octaves):
        out += amp * _value_noise(rng, n, min(n, cy * 2 ** k), min(n, cx * 2 ** k))
        amp *= gain
    return _norm(out)


def _norm(a: np.ndarray) -> np.ndarray:
    a = a - a.mean()
    s = float(a.std())
    return (a / s if s > 0 else a).astype(np.float32)


def _cover(field: np.ndarray, share: float, soft: float = 0.15) -> np.ndarray:
    """A soft coverage in [0, 1] over about share of the area: 0 below the field's (1 - share) quantile, rising to 1
    over soft of the field's spread above it."""
    t = float(np.quantile(field, 1 - share))
    return np.clip((field - t) / (soft * float(field.std())), 0.0, 1.0).astype(np.float32)


def _voronoi(rng, n: int, k: int) -> np.ndarray:
    """Periodic Voronoi cells of k random seeds, each cell a uniform value (a zinc spangle)."""
    seeds = rng.random((k, 2)) * n
    values = rng.random(k).astype(np.float32)
    out = np.empty((n, n), np.float32)
    xs = np.arange(n) + 0.5
    for r0 in range(0, n, 64):
        ys = np.arange(r0, min(n, r0 + 64)) + 0.5
        dy = np.abs(ys[:, None, None] - seeds[None, None, :, 1])
        dx = np.abs(xs[None, :, None] - seeds[None, None, :, 0])
        d = np.minimum(dy, n - dy) ** 2 + np.minimum(dx, n - dx) ** 2
        out[r0:r0 + len(ys)] = values[np.argmin(d, axis=2)]
    return out


def _pattern(rng, fam: Family) -> np.ndarray:
    """The family's height pattern (mean 0, spread 1), periodic."""
    n, p = fam.n, fam.pattern
    if p == "formed":
        h = _fbm(rng, n, 6, 6, 6, 0.55) - 2.0 * _cover(_value_noise(rng, n, n // 4, n // 4), 0.02, 0.3)
    elif p == "trowel":
        h = 0.6 * _fbm(rng, n, 3, 3, 5, 0.5) + 0.4 * _fbm(rng, n, 64, 4, 3, 0.5)
    elif p == "soil":
        h = _fbm(rng, n, 8, 8, 7, 0.6) + 0.8 * _cover(_fbm(rng, n, 32, 32, 3, 0.5), 0.2, 0.5)
    elif p == "film":
        h = 0.5 * _fbm(rng, n, 4, 4, 4, 0.5) + 0.5 * _grain(rng, n)
    elif p == "grain":
        h = _grain(rng, n)
    elif p == "peel":
        h = _fbm(rng, n, 48, 48, 2, 0.5)
    elif p == "spangle":
        h = _voronoi(rng, n, 90) + 0.2 * _fbm(rng, n, 64, 64, 2, 0.5)
    elif p == "patina":
        h = _fbm(rng, n, 6, 6, 6, 0.6)
    elif p == "brushed":
        h = _fbm(rng, n, 256, 2, 2, 0.5) + 0.2 * _fbm(rng, n, 4, 4, 3, 0.5)
    elif p == "rough":
        h = _fbm(rng, n, 8, 8, 7, 0.65) - 1.5 * _cover(_value_noise(rng, n, n // 8, n // 8), 0.03, 0.3)
    elif p == "smooth":
        h = _fbm(rng, n, 4, 4, 3, 0.5)
    elif p == "fine":
        h = _fbm(rng, n, 64, 64, 3, 0.5)
    elif p == "weave":
        x = 2 * np.pi * (np.arange(n) + 0.5) / 4.0
        h = (np.sin(x)[None, :] + np.sin(x)[:, None]).astype(np.float32) + 0.3 * _fbm(rng, n, 16, 16, 3, 0.5)
    elif p == "pores":
        h = 0.5 * _fbm(rng, n, 32, 32, 3, 0.5) - _cover(_value_noise(rng, n, n // 4, n // 4), 0.03, 0.3)
    elif p == "fibre":
        h = 0.4 * _fbm(rng, n, 128, 128, 2, 0.5) + 0.3 * _fbm(rng, n, 4, 4, 3, 0.5)
    elif p == "porous":
        h = _fbm(rng, n, 16, 16, 5, 0.55) - 1.5 * _cover(_value_noise(rng, n, n // 4, n // 4), 0.04, 0.3)
    elif p == "grains":
        h = _fbm(rng, n, 128, 128, 2, 0.6) + 0.3 * _fbm(rng, n, 4, 4, 3, 0.5)
    else:
        raise ValueError(f"no pattern {p!r}")
    return _norm(h)


def _grain(rng, n: int) -> np.ndarray:
    """Wood grain along u: 24 ring lines across v, warped by a slow fbm, with fine streaks along u."""
    warp = _fbm(rng, n, 2, 6, 4, 0.5)
    y = ((np.arange(n) + 0.5) / n)[:, None]
    rings = np.sin(2 * np.pi * (24 * y + 0.25 * warp))
    return (rings + 0.3 * _fbm(rng, n, 256, 8, 3, 0.5)).astype(np.float32)


# ------------------------------------------------------------------------------------------- masks and maps

def _rng(*labels) -> np.random.Generator:
    seed = PBR_SEED
    for label in labels:
        seed = jsnum.seed_for(seed, label)
    return np.random.default_rng(seed)


def _frozen(**arrays) -> dict:
    for a in arrays.values():
        a.setflags(write=False)
    return arrays


@functools.lru_cache(maxsize=8)
def bake_masks(family: str, wear: str) -> dict[str, np.ndarray]:
    """The masks of a family and wear level (module docstring), read-only arrays of n x n: pattern (the height,
    float), dust, stains and wet (coverage and wet level, float in [0, 1]), chips_steel and chips_rust (bool), and for
    slab_dirt oil and cement (float), its stains and wet staying 0."""
    fam, wear_i = FAMILIES[family], WEAR.index(wear)
    n = fam.n
    rng = _rng(family, wear)
    pattern = _pattern(rng, fam)
    zero, no = np.zeros((n, n), np.float32), np.zeros((n, n), bool)
    dust, stains, wet, chips_steel, chips_rust = zero, zero, zero, no, no
    extra = {}
    if family == "slab_dirt":
        share = COVERAGE["soiling"][wear]
        split = COVERAGE["soiling_split"]
        for name in ("oil", "cement"):
            extra[name] = _cover(_fbm(rng, n, 6, 6, 6, 0.6), share * split[name], 0.4)
        dust = _cover(_fbm(rng, n, 4, 4, 6, 0.6), share * split["dust"], 0.4)
    else:
        if wear_i >= 1:
            dust = _cover(_fbm(rng, n, 4, 4, 6, 0.6), COVERAGE["dust"][wear], 0.4)
            stains = _cover(_fbm(rng, n, 8, 8, 5, 0.55), COVERAGE["stains"][wear], 0.5)
        if wear_i == 2 and family == "paint":
            steel, rust = _value_noise(rng, n, 64, 64), _value_noise(rng, n, 64, 64)
            half = COVERAGE["chips"]["v2"] / 2
            chips_steel = steel >= np.quantile(steel, 1 - half)
            chips_rust = (rust >= np.quantile(rust, 1 - half)) & ~chips_steel
        if wear_i == 2 and fam.porous:
            wet = _cover(_fbm(rng, n, 3, 3, 5, 0.5), COVERAGE["damp"]["v2"], 0.8)
    return _frozen(pattern=pattern, dust=dust, stains=stains, wet=wet, chips_steel=chips_steel,
                   chips_rust=chips_rust, **extra)


def _lerp(colour: np.ndarray, to, weight: np.ndarray) -> np.ndarray:
    return colour + (np.asarray(to, np.float32) - colour) * weight[..., None]


def _dust_weight(cover: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, cover / DUST_FULL).astype(np.float32)


def bake_colour(key: str, wear: str, wet: bool = True, soil: bool = True) -> np.ndarray:
    """The colour map of record key at wear level wear, (n, n, 3) float32 linear in [0, 1] (module docstring); wet False
    leaves out damp patches, soil False slab_dirt's dust and stains."""
    rec = pbr.RECORDS[key]
    fam = FAMILIES[rec.family]
    m = bake_masks(rec.family, wear)
    c = np.asarray(rec.colour, np.float32)
    var = fam.colour_amp * m["pattern"] + 0.5 * fam.colour_amp * _fbm(_rng(key, wear), fam.n, 16, 16, 4, 0.5)
    var = var - var.mean()
    scale = 1.0
    if float(var.max()) > 0 and float(c.max()) > 0:
        scale = min(scale, (1.0 / float(c.max()) - 1.0) / float(var.max()))
    if float(var.min()) < 0:
        scale = min(scale, 0.9 / -float(var.min()))
    colour = c[None, None, :] * (1.0 + scale * var)[..., None]
    if rec.family == "slab_dirt":
        if soil:
            colour = _lerp(colour, OIL, m["oil"])
            colour = _lerp(colour, pbr.RECORDS["concrete_fresh"].colour, m["cement"])
            colour = _lerp(colour, pbr.DUST, _dust_weight(m["dust"]))
    else:
        colour = colour * (1.0 - (1.0 - STAIN_DARK) * m["stains"])[..., None]
        colour = _lerp(colour, pbr.DUST, _dust_weight(m["dust"]))
        colour[m["chips_steel"]] = BARE_STEEL
        colour[m["chips_rust"]] = pbr.RECORDS["rust"].colour
    if wet:
        colour = colour + (pbr.wet_albedo(colour) - colour) * m["wet"][..., None]
    return np.clip(colour, 0.0, 1.0).astype(np.float32)


@functools.lru_cache(maxsize=2)
def bake_packed(family: str, wear: str) -> np.ndarray:
    """The packed map of a family at wear level wear, (n, n, 4) float32: r relative roughness about 0.5 (dust rougher,
    damp patches by pbr.damp_roughness), g clearcoat (0: no family has a film), b metallic (the family's, lowered under
    dust; 1 on bare-steel chips, 0 on rust ones), a clearcoat roughness (0); read-only."""
    fam = FAMILIES[family]
    m = bake_masks(family, wear)
    dust = _dust_weight(m["dust"])
    r = np.clip(0.5 * (1.0 + fam.rough_amp * m["pattern"]), 0.05, 1.0)
    r = r + (np.minimum(1.0, 1.6 * r) - r) * dust
    r = np.where(m["chips_steel"] | m["chips_rust"], np.minimum(1.0, 1.4 * r), r)
    r = pbr.damp_roughness(r, m["wet"], fam.porosity)
    g = np.zeros(r.shape, np.float32)
    b = np.full(r.shape, fam.metallic, np.float32) * (1.0 - dust)
    b = np.where(m["chips_steel"], 1.0, np.where(m["chips_rust"], 0.0, b))
    a = np.zeros(r.shape, np.float32)
    out = np.stack([r, g, b, a], axis=-1).astype(np.float32)
    out.setflags(write=False)
    return out


@functools.lru_cache(maxsize=2)
def bake_normal(family: str, wear: str) -> np.ndarray:
    """The normal map of a family at wear level wear, (n, n, 3) float32 unit normals: the Sobel of the height (the
    pattern, chips 1.5 lower), flattened under dust; read-only."""
    fam = FAMILIES[family]
    m = bake_masks(family, wear)
    h = HEIGHT * np.where(m["chips_steel"] | m["chips_rust"], m["pattern"] - 1.5, m["pattern"])

    def at(dy, dx):
        return np.roll(h, (-dy, -dx), axis=(0, 1))
    dx = (at(-1, 1) + 2 * at(0, 1) + at(1, 1)) - (at(-1, -1) + 2 * at(0, -1) + at(1, -1))
    dy = (at(1, -1) + 2 * at(1, 0) + at(1, 1)) - (at(-1, -1) + 2 * at(-1, 0) + at(-1, 1))
    s = fam.strength * (1.0 - _dust_weight(m["dust"]))
    n = np.stack([-dx * s, dy * s, np.ones_like(h)], axis=-1)
    out = (n / np.linalg.norm(n, axis=-1, keepdims=True)).astype(np.float32)
    out.setflags(write=False)
    return out


@functools.lru_cache(maxsize=None)
def _mean_r(family: str, wear: str) -> float:
    """The mean of the packed map's r as its 8-bit PNG holds it."""
    return float(np.round(bake_packed(family, wear)[..., 0] * 255).mean(dtype=np.float64) / 255)


def packed_scale(key: str, wear: str) -> tuple:
    """The UsdUVTexture scale of the packed map of key's family at wear: r the record's roughness / the map's mean r,
    then g, b and a 1.0."""
    rec = pbr.RECORDS[key]
    return (rec.roughness / _mean_r(rec.family, wear), 1.0, 1.0, 1.0)


def _to_srgb(linear: np.ndarray) -> np.ndarray:
    c = np.clip(linear, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def _to_linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(srgb <= 0.04045, srgb / 12.92, np.power((srgb + 0.055) / 1.055, 2.4))


def rgba_of(kind: str, array: np.ndarray) -> np.ndarray:
    """The 8-bit RGBA of a baked map as its PNG holds it: a colour map in sRGB, a packed map as it is, a normal map as
    n / 2 + 1 / 2; alpha 255 where the map has three channels."""
    if kind == "colour":
        rgb = _to_srgb(array)
    elif kind == "packed":
        rgb = np.clip(array, 0.0, 1.0)
    elif kind == "normal":
        rgb = np.asarray(array) * 0.5 + 0.5
    else:
        raise ValueError(f"no map kind {kind!r}")
    q = np.round(np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)
    if q.shape[-1] == 3:
        q = np.concatenate([q, np.full(q.shape[:-1] + (1,), 255, np.uint8)], axis=-1)
    return np.ascontiguousarray(q)


def _png(rgba: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    if not ok:
        raise RuntimeError("cv2.imencode('.png') failed")
    return buf.tobytes()


def _mean_of(kind: str, rgba: np.ndarray) -> list:
    v = rgba.astype(np.float64) / 255
    if kind == "colour":
        return [round(float(x), 6) for x in _to_linear(v[..., :3]).reshape(-1, 3).mean(axis=0)]
    width = 4 if kind == "packed" else 3
    return [round(float(x), 6) for x in v[..., :width].reshape(-1, width).mean(axis=0)]


def write_bake(out_dir: str, families=None) -> dict:
    """Bake the maps of families (all FAMILIES by default) into the new folder out_dir, each PNG written as it is made
    and pbr.json last; return pbr.json's content (module docstring). FileExistsError when out_dir exists."""
    fams = tuple(FAMILIES) if families is None else tuple(families)
    unknown = [f for f in fams if f not in FAMILIES]
    if unknown:
        raise ValueError(f"no texture family {unknown}")
    if os.path.exists(paths.check_writable(out_dir)):
        raise FileExistsError(paths.rename_text(out_dir))
    out = paths.make_folder(out_dir)
    sets, scales = [], {}
    for family in (f for f in FAMILIES if f in fams):
        fam = FAMILIES[family]
        keys = [k for k, r in pbr.RECORDS.items() if r.family == family]
        for wear in WEAR:
            maps = [(key, "colour", bake_colour(key, wear)) for key in keys]
            maps += [(family, "packed", bake_packed(family, wear)), (family, "normal", bake_normal(family, wear))]
            for name, kind, array in maps:
                rgba = rgba_of(kind, array)
                png = _png(rgba)
                file_name = f"{name}_{wear}_{kind}.png"
                paths.write_new(os.path.join(out, file_name), png)
                sets.append({"name": name, "wear": wear, "kind": kind, "png": file_name,
                             "sha256_rgba": paths.sha256(rgba.tobytes()), "sha256_png": paths.sha256(png),
                             "colour_space": SPACES[kind], "tile_m": fam.tile_m, "n": fam.n,
                             "mean_linear": _mean_of(kind, rgba)})
            if family == "slab_dirt":              # its masks hold about 0.4 GB per wear level
                bake_masks.cache_clear()
        for key in keys:
            scales[key] = {wear: list(packed_scale(key, wear)) for wear in WEAR}
    index = {"seed": PBR_SEED, "sets": sets, "records": {k: r._asdict() for k, r in pbr.RECORDS.items()},
             "realistic": pbr.REALISTIC, "scales": scales, "coverage": COVERAGE,
             "code": paths.code_hashes(*CODE_FILES),
             "versions": {"python": platform.python_version(), "numpy": np.__version__, "cv2": cv2.__version__}}
    data = paths.json_bytes(index)
    paths.write_new(os.path.join(out, "pbr.json"), data)
    return json.loads(data.decode("utf-8"))


def main(argv: list[str] | None = None) -> None:
    """Bake into the new folder --out (the families of --families, all by default) and print "baked <maps> maps of
    <records> materials and <families> families"; SystemExit with the rename instruction when --out exists, before
    anything is baked."""
    ap = argparse.ArgumentParser(description="Bake the realistic look's colour, packed and normal maps as PNG files "
                                             "with their index pbr.json.")
    ap.add_argument("--out", required=True, help="a new folder, e.g. D:/isaac/out/m3/pbr")
    ap.add_argument("--families", nargs="+", help="bake only these families (all by default)")
    args = ap.parse_args(argv)
    if os.path.exists(paths.check_writable(args.out)):
        raise SystemExit(paths.rename_text(args.out))
    index = write_bake(args.out, args.families)
    names = {s["name"] for s in index["sets"] if s["kind"] == "colour"}
    families = {s["name"] for s in index["sets"] if s["kind"] != "colour"}
    print(f"baked {len(index['sets'])} maps of {len(names)} materials and {len(families)} families")


if __name__ == "__main__":
    main()
